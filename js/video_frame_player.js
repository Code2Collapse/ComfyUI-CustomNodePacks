import { installPreviewRestore } from "./c2c_preview_restore.js";
import { app } from "../../scripts/app.js";
import { vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./_widget_visibility.js";
import { relayoutNode } from "./_c2c_node_layout.js";
import { api } from "../../scripts/api.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { C } from './_c2c_theme.js';
import { ensureC2CKit } from "./_c2c_ui_kit.js";
import { canvasBackingScale, onZoomChange } from "./c2c_ui/nodes2.js";
import { emptyState } from "./c2c_ui/components.js";
import { framePixel, sampleCoord } from "./_vfp_pixel.js";
import { pixelQuery, formatFloat } from "./_vfp_pixel.js";
import { CHANNEL_LABELS, channelView, checkerPattern, holderHeight, nextChannelMode, normChannelMode }
    from "./_vfp_alpha.js";
import { FrameCache, DEFAULT_FRAME_BUDGET_BYTES, frameBytes, indexRuns } from "./c2c_ui/frame_cache.js";

/**
 * VideoFramePlayerMEC - frame scrubber + drag-crop + aspect-lock overlay.
 *
 *  - Scrubber: drag/click timeline to scrub; arrows = step frames; space = play.
 *  - Crop: when crop_enabled is true, a drag-rectangle is drawn on the
 *    preview. 4 corner + 4 edge handles resize; drag inside to move.
 *    Aspect-lock kicks in when aspect_ratio != 'free'.
 *  - All crop math is clamped to the preview rect so the rectangle CAN'T
 *    scroll outside the canvas border.
 *
 * UX inspiration (no code copied - clean-room implementation, see NOTICE.md):
 *   - Olm DragCrop by Olli Sorjonen (source-available, not OSS):
 *     https://github.com/o-l-l-i/ComfyUI-Olm-DragCrop
 *     popularised the in-node drag-rectangle crop UX. Its licence
 *     prohibits redistribution, so its code is NOT used here; this
 *     overlay is written independently using standard HTML5 canvas
 *     drag-handle patterns (8-handle hit-test, aspect-anchor opposite
 *     corner, dim overlay, rule-of-thirds guides).
 *   - WhatDreamsCost-ComfyUI 'Load Video UI' by Jonathan Watkins (GPL-3.0):
 *     https://github.com/WhatDreamsCost/WhatDreamsCost-ComfyUI
 *     inspired the trim/timeline+resize widget layout. No GPL source
 *     was copied (would be incompatible with this pack's MIT licence).
 */

const TL_H = 36;       // timeline bar height
const TICK_H = 6;
const HANDLE_R = 7;
const PLAY_BTN_W = 28;
const STATUS_H = 18;
const CROP_HANDLE_S = 8;       // crop handle hit size (half-edge)
const CROP_LINE_W = 1.5;
const TRIM_HANDLE_W = 6;       // trim marker hit width on timeline

const ASPECT_VALUES = {
    "free":     null,
    "original": null,    // dynamic -> srcW/srcH
    "1:1":      1.0,
    "4:3":      4.0 / 3.0,
    "3:4":      3.0 / 4.0,
    "16:9":     16.0 / 9.0,
    "9:16":     9.0 / 16.0,
    "2:1":      2.0,
    "21:9":     21.0 / 9.0,
    "custom":   null,    // dynamic -> custom_aspect_w/h
};

// L9.262: long clips arrive as ONE all-intra H.264 proxy (every frame a keyframe, so a seek lands on the exact
// frame). A hidden <video> is seeked to the middle of frame i and drawn to the player canvas; playback steps S.idx
// with the existing clock, and each step is a seek. Only the newest wanted frame is chased while a seek is in flight.
function releaseProxyVideo(S) {
    const v = S.video;
    S.video = null;
    S.videoReady = false;
    S.videoShown = -1;
    S.videoWant = -1;
    S.videoSeeking = false;
    S.videoError = false;
    if (!v) return;
    try { v.pause(); } catch (_e) { /* ignore */ }
    try { v.removeAttribute("src"); v.load(); } catch (_e) { /* ignore */ }
}

// L9.410 idea 2: decoded preview stills live in a FrameCache - a byte budget (DEFAULT_FRAME_BUDGET_BYTES = 1 GiB,
// so a 1080p 120-frame clip stays fully cached) with LRU eviction around the playhead. Unique still URLs are the
// cache slots (the capped-stills fallback repeats files); S.images[i] holds frame i's Image only while it is cached.
// Event-driven only: loads chain off onload, renders ask for the window around the playhead.
const STILL_PARALLEL = 6;

function freeStill(im) {
    if (!im) return;
    try { im.onload = null; im.onerror = null; im.src = ""; } catch (_e) { /* ignore */ }
}

function syncStillImages(S) {
    const fc = S.fcache, slot = S.stillSlot;
    if (!fc || !slot) return;
    const imgs = new Array(slot.length);
    for (let i = 0; i < slot.length; i++) {
        const im = fc.entries.get(slot[i]);
        if (im) imgs[i] = im;
    }
    S.images = imgs;
}

/** Free every decoded still. keepSource: keep the URL list so the next render refills (mute/bypass); otherwise the
 *  preview is gone (new run, node removed). */
function releaseStills(S, keepSource = false) {
    if (!S) return;
    const fc = S.fcache;
    if (fc) {
        S.stillGen = (S.stillGen || 0) + 1;              // in-flight loads of the old generation are dropped
        fc.clear((_i, im) => freeStill(im));
        for (const im of S.stillInflight?.values() || []) freeStill(im);
        S.stillInflight = new Map();
    }
    if (keepSource && fc) {
        S.images = new Array(S.stillSlot?.length || 0);  // "loading..." until refilled, not the empty state
    } else {
        S.fcache = null;
        S.stillURLs = null;
        S.stillSlot = null;
        S.images = [];
    }
}

function stillsPaused(node) {
    const m = node.mode;
    return m === 2 || m === 4;                           // muted / bypassed
}

function ensureStills(node) {
    const S = node._S, fc = S?.fcache;
    if (!fc || !S.stillSlot?.length || stillsPaused(node)) return;
    const center = S.stillSlot[Math.max(0, Math.min(S.stillSlot.length - 1, S.idx | 0))] ?? 0;
    fc.get(center);                                      // playhead = most recently used
    if (!S.stillInflight) S.stillInflight = new Map();
    for (const u of fc.wanted(center, (k) => S.stillInflight.has(k))) {
        if (S.stillInflight.size >= STILL_PARALLEL) break;
        loadStill(node, u);
    }
}

function scheduleStillRender(node) {
    const S = node._S;
    if (!S || S.stillRaf) return;
    S.stillRaf = requestAnimationFrame(() => {           // one-shot coalescer, not a loop
        S.stillRaf = 0;
        node._render?.();
        app.graph?.setDirtyCanvas(true);
    });
}

function loadStill(node, u) {
    const S = node._S, fc = S.fcache, gen = S.stillGen || 0;
    const im = new Image();
    S.stillInflight.set(u, im);
    const done = () => {
        if (node._S !== S || S.fcache !== fc || (S.stillGen || 0) !== gen) { freeStill(im); return; }
        S.stillInflight.delete(u);
        if (im.naturalWidth > 0 && !S.stillMeasured) {   // real decoded size replaces the estimate
            S.stillMeasured = true;
            fc.setFrameBytes(frameBytes(im.naturalWidth, im.naturalHeight));
            if (S.width > 0 && S.height > 0) {
                // the player widget's computeSize turns the width into the clip-aspect height
                node.setSize([Math.max(node.size[0], 360), node.size[1]]);
                node._fitPlayer?.();                     // A28: the height follows the clip's aspect
            }
        }
        fc.set(u, im);
        fc.evict(S.stillSlot[S.idx | 0] ?? 0, (_k, old) => freeStill(old));
        syncStillImages(S);
        scheduleStillRender(node);
        ensureStills(node);
    };
    im.onload = done;
    im.onerror = done;
    im.src = S.stillURLs[u];
}

/** Watch node.mode (LiteGraph has no mode-change hook): muting/bypassing frees the stills, un-muting refills. */
function watchStillMode(node) {
    if (node._vfpModeWatch) return;
    node._vfpModeWatch = true;
    // The frontend already defines `mode` as an accessor (Nodes 2.0 dims a muted node through it). WRAP that
    // accessor - never replace it: replacing it left a muted player undimmed in Nodes 2.0 (measured 2026-12-02).
    let desc = null;
    for (let o = node; o && !desc; o = Object.getPrototypeOf(o)) desc = Object.getOwnPropertyDescriptor(o, "mode") || null;
    const inner = desc && desc.get && desc.set ? desc : null;
    let m = node.mode;
    const read = (self) => (inner ? inner.get.call(self) : m);
    try {
        Object.defineProperty(node, "mode", {
            configurable: true, enumerable: true,
            get() { return read(this); },
            set(v) {
                const was = read(this);
                if (inner) inner.set.call(this, v); else m = v;
                if (was === v) return;
                if (v === 2 || v === 4) releaseStills(node._S, true);
                else if (was === 2 || was === 4) node._render?.();
            },
        });
    } catch (_e) { /* non-configurable in some build: the release on new runs / removal still holds */ }
}

function proxySeek(S, i) {
    const v = S.video;
    if (!v || !S.videoReady) return;
    S.videoWant = i;
    if (S.videoSeeking || S.videoShown === i) return;
    S.videoSeeking = true;
    S.videoTarget = i;
    const fps = Math.max(0.1, S.videoFps || S.fps || 24);
    const t = (i + 0.5) / fps;
    const dur = Number.isFinite(v.duration) ? v.duration : t;
    try {
        v.currentTime = Math.max(0, Math.min(t, Math.max(0, dur - 0.5 / fps)));
    } catch (_e) {
        S.videoSeeking = false;
    }
}

function attachProxyVideo(node, S, info, url) {
    const v = document.createElement("video");
    v.muted = true;
    v.preload = "auto";
    v.playsInline = true;
    S.video = v;
    S.videoFps = Number(info?.fps) || S.fps;
    S.videoReady = false;
    S.videoShown = -1;
    S.videoWant = -1;
    S.videoSeeking = false;
    S.videoError = false;
    const redraw = () => { node._render?.(); app.graph?.setDirtyCanvas?.(true); };
    v.addEventListener("loadeddata", () => {
        if (S.video !== v) return;
        S.videoReady = true;
        if (S.width > 0 && S.height > 0) {
            node.setSize([Math.max(node.size[0], 360), node.size[1]]);
            node._fitPlayer?.();                     // A28: the height follows the clip's aspect
        }
        proxySeek(S, S.idx);
        redraw();
    });
    v.addEventListener("seeked", () => {
        if (S.video !== v) return;
        S.videoSeeking = false;
        S.videoShown = S.videoTarget;
        if (S.videoWant >= 0 && S.videoWant !== S.videoShown) proxySeek(S, S.videoWant);
        redraw();
    });
    v.addEventListener("error", () => {
        if (S.video !== v) return;
        S.videoError = true;
        S.videoSeeking = false;
        redraw();
    });
    v.src = url;
    try { v.load(); } catch (_e) { /* ignore */ }
    redraw();
}

function getAspect(node, S) {
    const wAR = node.widgets?.find(w => w.name === "aspect_ratio");
    const ar = wAR?.value ?? "free";
    if (ar === "free") return null;
    if (ar === "original") {
        return (S.width > 0 && S.height > 0) ? S.width / S.height : null;
    }
    if (ar === "custom") {
        const cw = node.widgets?.find(w => w.name === "custom_aspect_w")?.value ?? 16;
        const ch = node.widgets?.find(w => w.name === "custom_aspect_h")?.value ?? 9;
        if (cw > 0 && ch > 0) return cw / ch;
        return null;
    }
    return ASPECT_VALUES[ar] ?? null;
}

function snapToAspect(cx, cy, cw, ch, aspect) {
    if (!aspect || aspect <= 0) return [cx, cy, cw, ch];
    const cur = cw / Math.max(ch, 1e-6);
    const centreX = cx + cw / 2;
    const centreY = cy + ch / 2;
    if (cur > aspect) cw = ch * aspect;
    else              ch = cw / aspect;
    cx = Math.max(0, Math.min(1 - cw, centreX - cw / 2));
    cy = Math.max(0, Math.min(1 - ch, centreY - ch / 2));
    return [cx, cy, cw, ch];
}

function clamp01Rect(cx, cy, cw, ch) {
    cw = Math.max(0.001, Math.min(1, cw));
    ch = Math.max(0.001, Math.min(1, ch));
    cx = Math.max(0, Math.min(1 - cw, cx));
    cy = Math.max(0, Math.min(1 - ch, cy));
    return [cx, cy, cw, ch];
}

app.registerExtension({
    name: "MEC.VideoFramePlayer",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "VideoFramePlayerMEC") return;

        const _created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            _created?.apply(this, arguments);
            const node = this;

            ensureC2CKit();
            const el = document.createElement("div");
            el.className = "c2ck";
            el.style.cssText =
                "position:relative;width:calc(100% - 12px);min-height:260px;margin:2px 6px 16px 6px;background:var(--c2c-bg2);pointer-events:auto;" +
                "border-radius:8px;overflow:hidden;border:1px solid var(--c2c-border);display:flex;flex-direction:column;color:var(--c2c-fg);";
            el.setAttribute("role", "group");
            el.setAttribute("aria-label",
                "Video frame player. Drag timeline to scrub. Drag rectangle to crop. " +
                "Arrow keys step frames, space toggles play.");

            // ── Header toolbar (Display Mode toggle + Crop button + status badge)
            const tb = document.createElement("div");
            tb.style.cssText =
                "display:flex;align-items:center;justify-content:space-between;" +
                "padding:6px 10px;background:var(--c2c-bg3);border-bottom:1px solid var(--c2c-border);" +
                "user-select:none;flex:0 0 auto;font:11px sans-serif;color:var(--c2c-fg);";

            // left side: Display Mode label + segmented toggle (Time | Frames)
            const left = document.createElement("div");
            left.style.cssText = "display:flex;align-items:center;gap:8px;";
            const dmLabel = document.createElement("span");
            dmLabel.textContent = "Display Mode";
            dmLabel.style.cssText = "color:var(--c2c-accentVivid);font-weight:600;font-size:11px;";
            left.appendChild(dmLabel);

            const seg = document.createElement("div");
            seg.style.cssText =
                "display:inline-flex;background:var(--c2c-panelDeep);border:1px solid var(--c2c-panelBgAlt);border-radius:4px;overflow:hidden;";
            const mkSeg = (txt, mode) => {
                const b = document.createElement("button");
                b.type = "button";
                b.textContent = txt;
                b.dataset.mode = mode;
                b.style.cssText =
                    "border:0;padding:3px 12px;font:600 11px sans-serif;cursor:pointer;" +
                    "background:transparent;color:var(--c2c-fg);outline:none;";
                b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); setDisplayMode(mode); };
                return b;
            };
            const segTime = mkSeg("Time", "time");
            const segFrames = mkSeg("Frames", "frames");
            seg.appendChild(segTime);
            seg.appendChild(segFrames);
            left.appendChild(seg);
            tb.appendChild(left);

            // right side: Crop toggle + Trimmed badge
            const right = document.createElement("div");
            right.style.cssText = "display:flex;align-items:center;gap:8px;";
            const cropBtn = document.createElement("button");
            cropBtn.type = "button";
            cropBtn.textContent = "Crop";
            cropBtn.className = "c2ck-btn";
            cropBtn.onclick = (e) => {
                e.preventDefault(); e.stopPropagation();
                const w = node.widgets?.find(w => w.name === "crop_enabled");
                if (!w) return;
                w.value = !w.value;
                try { w.callback?.(w.value); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); }
                refreshCropBtn();
                node._render();
                app.graph.setDirtyCanvas(true);
            };
            right.appendChild(cropBtn);

            // L9.404: channel view RGBA | RGB | A (client-only; shown only when the stills carry alpha)
            const chanBtn = document.createElement("button");
            chanBtn.type = "button";
            chanBtn.className = "c2ck-btn";
            chanBtn.title = "Channel view of the preview: RGBA (over a checkerboard) | RGB (alpha ignored) | A (alpha as grey)";
            chanBtn.style.display = "none";
            chanBtn.onclick = (e) => {
                e.preventDefault(); e.stopPropagation();
                S.chanMode = nextChannelMode(S.chanMode);
                chanBtn.textContent = CHANNEL_LABELS[S.chanMode];
                node._render();
            };
            node._chanBtn = chanBtn;
            right.appendChild(chanBtn);

            // Advanced ▾ — collapses all native widget rows so the player
            // view dominates ~80% of node height. Click again to expose.
            const advBtn = document.createElement("button");
            advBtn.type = "button";
            advBtn.textContent = "Settings ▾";
            advBtn.title = "Open / close every settings section (range, crop, resize, preview); the More bar opens one";
            advBtn.style.cssText =
                "border:1px solid var(--c2c-panelBgAlt);background:var(--c2c-panelDeep);color:var(--c2c-fg);" +
                "border-radius:4px;padding:3px 12px;font:600 11px sans-serif;cursor:pointer;outline:none;";
            advBtn.onclick = (e) => {
                e.preventDefault(); e.stopPropagation();
                node._toggleAdvanced?.();
            };
            right.appendChild(advBtn);
            node._advBtn = advBtn;

            const trimBadge = document.createElement("div");
            trimBadge.style.cssText =
                "background:var(--c2c-panelDeep);border:1px solid var(--c2c-panelBgAlt);border-radius:4px;" +
                "padding:3px 10px;font:600 11px sans-serif;color:var(--c2c-fg);";
            trimBadge.textContent = "Trimmed: 0";
            right.appendChild(trimBadge);
            tb.appendChild(right);

            el.appendChild(tb);

            const cvs = document.createElement("canvas");
            // L9.404 bug 5: absolute in its holder - the canvas's own height can no longer hold the node open
            cvs.style.cssText = "display:block;position:absolute;left:0;top:0;width:100%;height:100%;cursor:default;";
            cvs.setAttribute("tabindex", "0");
            // UI pass 2026-11-30: an unrun player was a blank box. The canvas sits in its own positioned holder (the
            // widget root's position belongs to the frontend) with the shared C2C empty state over it until frames
            // arrive (_render hides it once S.frameCount > 0); pointer-events none keeps the canvas live.
            const cvsHold = document.createElement("div");
            cvsHold.className = "c2c-ui";          // the shared component styles are scoped to a .c2c-ui root
            cvsHold.style.cssText = "position:relative;display:flex;flex-direction:column;flex:1 1 0;min-height:0;";
            cvsHold.appendChild(cvs);
            const emptyEl = emptyState({ title: "Video Frame Player",
                hint: "Connect frames and run once to scrub, trim and crop here." });
            emptyEl.style.cssText += ";position:absolute;inset:0;pointer-events:none;";
            cvsHold.appendChild(emptyEl);
            el.appendChild(cvsHold);
            node._emptyEl = emptyEl;
            node._cvsHold = cvsHold;
            // re-render when the node (and so the holder) resizes - event-driven, both renderers, no polling
            if (typeof ResizeObserver === "function") {
                let roRaf = 0;
                node._vfpRO = new ResizeObserver(() => {
                    if (roRaf) return;
                    roRaf = requestAnimationFrame(() => { roRaf = 0; node._render?.(); });
                });
                node._vfpRO.observe(cvsHold);
            }

            // displayMode persists via a hidden widget so it survives save/load.
            // white on accentVivid was 4.11:1; 85 % of it over black keeps the hue at 5.4:1 (L9.321, matrix D10)
            const SEG_ON = "color-mix(in srgb, var(--c2c-accentVivid) 85%, #000)";
            const setDisplayMode = (mode) => {
                S.displayMode = (mode === "time") ? "time" : "frames";
                segTime.style.background   = S.displayMode === "time"   ? SEG_ON : "transparent";
                segTime.style.color        = S.displayMode === "time"   ? "var(--c2c-white)" : "var(--c2c-fg)";
                segFrames.style.background = S.displayMode === "frames" ? SEG_ON : "transparent";
                segFrames.style.color      = S.displayMode === "frames" ? "var(--c2c-white)" : "var(--c2c-fg)";
                node._render?.();
            };
            const refreshCropBtn = () => {
                const w = node.widgets?.find(w => w.name === "crop_enabled");
                cropBtn.classList.toggle("on", !!w?.value);
            };
            const refreshTrimBadge = () => {
                const stride = Number(node.widgets?.find(w => w.name === "frame_stride")?.value ?? 1);
                const span = Math.max(0, S.trimEnd - S.trimStart + 1);
                const emit = Math.max(1, Math.ceil(span / Math.max(1, stride)));
                if (S.displayMode === "time") {
                    const sec = emit / Math.max(0.1, S.fps);
                    const m = Math.floor(sec / 60);
                    const s = Math.floor(sec - m * 60);
                    trimBadge.textContent = `Trimmed: ${m}:${String(s).padStart(2, "0")}`;
                } else {
                    trimBadge.textContent = `Trimmed: ${emit}`;
                }
            };
            node._refreshChrome = () => { refreshCropBtn(); refreshTrimBadge(); };

            const S = {
                cvs,
                ctx: cvs.getContext("2d"),
                el,
                images: [],
                frameCount: 0,
                idx: 0,
                width: 0,
                height: 0,
                playing: false,
                fps: 24,
                loopMode: "loop",
                _ppDir: 1,         // ping-pong direction
                trimStart: 0,
                trimEnd: 0,        // resolved later
                _rafId: null,
                _lastT: 0,
                drag: null,        // null | "tl" | "crop-move" | "crop-N/S/E/W/NE/NW/SE/SW"
                _dragStart: null,  // { mx, my, cx, cy, cw, ch }
                _hover: null,
                // current preview rect (px on canvas) updated each render
                preview: { x: 0, y: 0, w: 0, h: 0 },
                displayMode: "time",   // "time" | "frames"
            };
            node._S = S;
            // Apply default UI states once chrome has been wired up.
            setDisplayMode("time");
            refreshCropBtn();

            // CSS units (L9.282: the backing store is CSS x DPR x zoom; drawing and hit tests use CSS units)
            const canvasXY = (e) => {
                const r = cvs.getBoundingClientRect();
                return [
                    (e.clientX - r.left) * ((S.cssW || cvs.width) / (r.width || 1)),
                    (e.clientY - r.top) * ((S.cssH || cvs.height) / (r.height || 1)),
                ];
            };

            const setIdx = (i) => {
                if (S.frameCount <= 0) return;
                const lo = Math.max(0, S.trimStart | 0);
                const hi = Math.min(S.frameCount - 1, S.trimEnd | 0);
                S.idx = Math.max(lo, Math.min(hi, Math.round(i)));
                const w = node.widgets?.find((w) => w.name === "frame_index");
                if (w) {
                    w.value = S.idx;
                    if (w.callback) try { w.callback(S.idx); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); }
                }
                node._render();
                app.graph.setDirtyCanvas(true);
            };

            // trim widgets helpers
            const getTrim = () => {
                const fs = Number(node.widgets?.find(w => w.name === "frame_start")?.value ?? 0);
                let fe = Number(node.widgets?.find(w => w.name === "frame_end")?.value ?? -1);
                const total = Math.max(1, S.frameCount);
                const lo = Math.max(0, Math.min(total - 1, fs | 0));
                const hi = (fe < 0) ? (total - 1) : Math.max(lo, Math.min(total - 1, fe | 0));
                return [lo, hi];
            };
            const setTrim = (lo, hi) => {
                const total = Math.max(1, S.frameCount);
                lo = Math.max(0, Math.min(total - 1, lo | 0));
                hi = Math.max(lo, Math.min(total - 1, hi | 0));
                const wS = node.widgets?.find(w => w.name === "frame_start");
                const wE = node.widgets?.find(w => w.name === "frame_end");
                if (wS) { wS.value = lo; try { wS.callback?.(lo); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); } }
                if (wE) { wE.value = hi; try { wE.callback?.(hi); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); } }
                S.trimStart = lo;
                S.trimEnd = hi;
                if (S.idx < lo || S.idx > hi) setIdx(Math.max(lo, Math.min(hi, S.idx)));
            };
            node._setTrim = setTrim;

            // Read crop widgets (normalized [0..1])
            const getCropNorm = () => {
                const get = (n, def) => node.widgets?.find(w => w.name === n)?.value ?? def;
                return [
                    Number(get("crop_x", 0)),
                    Number(get("crop_y", 0)),
                    Number(get("crop_w", 1)),
                    Number(get("crop_h", 1)),
                ];
            };
            const setCropNorm = (cx, cy, cw, ch) => {
                [cx, cy, cw, ch] = clamp01Rect(cx, cy, cw, ch);
                const set = (n, v) => {
                    const w = node.widgets?.find(w => w.name === n);
                    if (!w) return;
                    w.value = +v.toFixed(4);
                    if (w.callback) try { w.callback(w.value); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); }
                };
                set("crop_x", cx); set("crop_y", cy);
                set("crop_w", cw); set("crop_h", ch);
            };
            const isCropEnabled = () =>
                !!(node.widgets?.find(w => w.name === "crop_enabled")?.value);
            const isCropLocked = () =>
                !!(node.widgets?.find(w => w.name === "crop_locked")?.value);

            node._setCropNorm = setCropNorm;
            node._getCropNorm = getCropNorm;
            node._isCropEnabled = () => isCropEnabled();
            node._isCropLocked = () => isCropLocked();

            // Crop pixel rect on canvas (intersects preview rect)
            const cropPxRect = () => {
                const p = S.preview;
                if (p.w <= 0 || p.h <= 0) return null;
                const [cx, cy, cw, ch] = getCropNorm();
                return {
                    x: p.x + cx * p.w,
                    y: p.y + cy * p.h,
                    w: cw * p.w,
                    h: ch * p.h,
                };
            };

            // Hit-test crop handles. Returns drag mode or null.
            const handleHit = (mx, my) => {
                if (!isCropEnabled() || isCropLocked()) return null;
                const cr = cropPxRect();
                if (!cr) return null;
                const hs = CROP_HANDLE_S;
                const corners = [
                    ["NW", cr.x,         cr.y],
                    ["NE", cr.x + cr.w,  cr.y],
                    ["SW", cr.x,         cr.y + cr.h],
                    ["SE", cr.x + cr.w,  cr.y + cr.h],
                ];
                for (const [k, hx, hy] of corners) {
                    if (Math.abs(mx - hx) <= hs && Math.abs(my - hy) <= hs)
                        return "crop-" + k;
                }
                const edges = [
                    ["N", cr.x + cr.w / 2, cr.y],
                    ["S", cr.x + cr.w / 2, cr.y + cr.h],
                    ["W", cr.x,            cr.y + cr.h / 2],
                    ["E", cr.x + cr.w,     cr.y + cr.h / 2],
                ];
                for (const [k, hx, hy] of edges) {
                    if (Math.abs(mx - hx) <= hs && Math.abs(my - hy) <= hs)
                        return "crop-" + k;
                }
                if (mx >= cr.x && mx <= cr.x + cr.w &&
                    my >= cr.y && my <= cr.y + cr.h) return "crop-move";
                return null;
            };

            // Update crop based on drag
            const applyCropDrag = (mode, mx, my) => {
                const ds = S._dragStart;
                if (!ds) return;
                const p = S.preview;
                if (p.w <= 0 || p.h <= 0) return;
                const dx = (mx - ds.mx) / p.w;
                const dy = (my - ds.my) / p.h;
                let [cx, cy, cw, ch] = [ds.cx, ds.cy, ds.cw, ds.ch];

                if (mode === "crop-move") {
                    cx = ds.cx + dx;
                    cy = ds.cy + dy;
                } else {
                    // edge / corner resize
                    let nx = cx, ny = cy, nx2 = cx + cw, ny2 = cy + ch;
                    if (mode.includes("W")) nx = ds.cx + dx;
                    if (mode.includes("E")) nx2 = ds.cx + ds.cw + dx;
                    if (mode.includes("N")) ny = ds.cy + dy;
                    if (mode.includes("S")) ny2 = ds.cy + ds.ch + dy;
                    if (nx2 < nx + 0.005) {
                        if (mode.includes("W")) nx = nx2 - 0.005;
                        else nx2 = nx + 0.005;
                    }
                    if (ny2 < ny + 0.005) {
                        if (mode.includes("N")) ny = ny2 - 0.005;
                        else ny2 = ny + 0.005;
                    }
                    cx = nx; cy = ny; cw = nx2 - nx; ch = ny2 - ny;

                    const aspect = getAspect(node, S);
                    if (aspect && aspect > 0 && mode !== "crop-move") {
                        // Anchor opposite corner for aspect snap
                        const ax = mode.includes("W") ? ds.cx + ds.cw : ds.cx;
                        const ay = mode.includes("N") ? ds.cy + ds.ch : ds.cy;
                        let aw = cw, ah = ch;
                        const cur = aw / Math.max(ah, 1e-6);
                        if (cur > aspect) aw = ah * aspect;
                        else              ah = aw / aspect;
                        let nx_  = mode.includes("W") ? ax - aw : ax;
                        let ny_  = mode.includes("N") ? ay - ah : ay;
                        cx = nx_; cy = ny_; cw = aw; ch = ah;
                    }
                }
                setCropNorm(cx, cy, cw, ch);
                node._render();
            };

            cvs.addEventListener("pointerdown", (e) => {
                cvs.focus();
                const [mx, my] = canvasXY(e);
                // L9.402: Alt+click anywhere on the picture (or a plain click where nothing else is hit, below)
                if (e.altKey && requestFloatPixel(mx, my)) return;
                // crop handle / drag inside crop
                const hit = handleHit(mx, my);
                if (hit) {
                    try { cvs.setPointerCapture(e.pointerId); } catch (_) {} // pointer may already be inactive
                    S.drag = hit;
                    const [cx, cy, cw, ch] = getCropNorm();
                    S._dragStart = { mx, my, cx, cy, cw, ch };
                    return;
                }
                const r = tlRect();
                // Play/pause
                if (mx >= r.playBtnX && mx <= r.playBtnX + r.playBtnW &&
                    my >= r.y && my <= r.y + r.h) {
                    S.playing = !S.playing;
                    if (S.playing) startPlay(); else stopPlay();
                    node._render();
                    return;
                }
                // Trim handles (priority over scrub)
                if (my >= r.y && my <= r.y + r.h && mx >= r.barX) {
                    const [lo, hi] = getTrim();
                    const t0 = S.frameCount > 1 ? lo / (S.frameCount - 1) : 0;
                    const t1 = S.frameCount > 1 ? hi / (S.frameCount - 1) : 1;
                    const x0 = r.barX + t0 * r.barW;
                    const x1 = r.barX + t1 * r.barW;
                    if (Math.abs(mx - x0) <= TRIM_HANDLE_W) {
                        try { cvs.setPointerCapture(e.pointerId); } catch (_) {}
                        S.drag = "trim-start"; return;
                    }
                    if (Math.abs(mx - x1) <= TRIM_HANDLE_W) {
                        try { cvs.setPointerCapture(e.pointerId); } catch (_) {}
                        S.drag = "trim-end"; return;
                    }
                }
                // Timeline scrub
                if (my >= r.y && my <= r.y + r.h && mx >= r.barX) {
                    try { cvs.setPointerCapture(e.pointerId); } catch (_) {} // pointer may already be inactive
                    S.drag = "tl";
                    const t = (mx - r.barX) / Math.max(1, r.barW);
                    setIdx(t * (S.frameCount - 1));
                    return;
                }
                requestFloatPixel(mx, my);
            });

            // L9.402: exact float value of the clicked source pixel, read from the frames the node ran on
            let floatReq = 0;
            const requestFloatPixel = (mx, my) => {
                const fp = framePixel(mx, my, S.preview, S.width, S.height);
                const q = fp && pixelQuery(S.pixelToken, S.idx, fp.x, fp.y);
                if (!q) return false;
                const ticket = ++floatReq, idx = S.idx;
                S.floatPx = { ...fp, idx, text: "reading…" };
                node._render();
                fetch(api.apiURL(q)).then((r) => r.json().then((j) => ({ ok: r.ok, j })))
                    .then(({ ok, j }) => {
                        if (ticket !== floatReq) return;     // a newer click won
                        S.floatPx = { ...fp, idx, text: ok ? `${formatFloat(j.value)}  (${j.dtype})` : String(j.error || "unavailable") };
                        node._render();
                    })
                    .catch((err) => {
                        if (ticket !== floatReq) return;
                        S.floatPx = { ...fp, idx, text: "unavailable" };
                        __c2cReport("video_frame_player", err);
                        node._render();
                    });
                return true;
            };

            let hoverRaf = 0;
            const _probe = document.createElement("canvas");
            _probe.width = _probe.height = 1;
            const _pg = _probe.getContext("2d", { willReadFrequently: true });
            const updateHoverPixel = (mx, my) => {
                const fp = framePixel(mx, my, S.preview, S.width, S.height);
                const prev = S.hoverPx;
                if (!fp) { if (prev) { S.hoverPx = null; node._render(); } return; }
                if (prev && prev.x === fp.x && prev.y === fp.y && prev.idx === S.idx) return;
                const src = S.video && S.video.readyState >= 2 ? S.video : S.images?.[S.idx];
                const natW = S.video && src === S.video ? src.videoWidth : src?.naturalWidth;
                const natH = S.video && src === S.video ? src.videoHeight : src?.naturalHeight;
                let rgb = null;
                if (src && natW > 0 && natH > 0) {
                    const sc = sampleCoord(fp.x, fp.y, S.width, S.height, natW, natH);
                    try {
                        _pg.clearRect(0, 0, 1, 1);
                        _pg.drawImage(src, sc.x, sc.y, 1, 1, 0, 0, 1, 1);
                        const d = _pg.getImageData(0, 0, 1, 1).data;
                        rgb = [d[0], d[1], d[2]];
                    } catch (_e) { rgb = null; }        // not readable: show the position only
                }
                S.hoverPx = { ...fp, rgb, idx: S.idx };
                if (!hoverRaf) hoverRaf = requestAnimationFrame(() => { hoverRaf = 0; node._render(); });
            };
            cvs.addEventListener("pointerleave", () => { if (S.hoverPx) { S.hoverPx = null; node._render(); } });

            cvs.addEventListener("pointermove", (e) => {
                const [mx, my] = canvasXY(e);
                if (S.drag === "tl") {
                    const r = tlRect();
                    const t = (mx - r.barX) / Math.max(1, r.barW);
                    setIdx(t * (S.frameCount - 1));
                    return;
                }
                if (S.drag === "trim-start" || S.drag === "trim-end") {
                    const r = tlRect();
                    const t = (mx - r.barX) / Math.max(1, r.barW);
                    const f = Math.max(0, Math.min(S.frameCount - 1, Math.round(t * (S.frameCount - 1))));
                    const [lo, hi] = getTrim();
                    if (S.drag === "trim-start") setTrim(Math.min(f, hi), hi);
                    else                          setTrim(lo, Math.max(f, lo));
                    node._render();
                    return;
                }
                if (S.drag && S.drag.startsWith("crop")) {
                    applyCropDrag(S.drag, mx, my);
                    return;
                }
                // L9.282 P2.5: pixel readout under the pointer (8-bit, from the preview that is drawn)
                updateHoverPixel(mx, my);
                // hover for cursor
                const hit = handleHit(mx, my);
                let cur = "default";
                if (isCropEnabled() && isCropLocked()) cur = "not-allowed";
                else if (hit === "crop-move") cur = "move";
                else if (hit) {
                    const m = hit.replace("crop-", "");
                    cur = ({
                        N: "ns-resize", S: "ns-resize", E: "ew-resize", W: "ew-resize",
                        NE: "nesw-resize", SW: "nesw-resize",
                        NW: "nwse-resize", SE: "nwse-resize",
                    })[m] || "default";
                } else {
                    // trim-handle hover
                    const r = tlRect();
                    if (my >= r.y && my <= r.y + r.h) {
                        const [lo, hi] = getTrim();
                        const t0 = S.frameCount > 1 ? lo / (S.frameCount - 1) : 0;
                        const t1 = S.frameCount > 1 ? hi / (S.frameCount - 1) : 1;
                        const x0 = r.barX + t0 * r.barW;
                        const x1 = r.barX + t1 * r.barW;
                        if (Math.abs(mx - x0) <= TRIM_HANDLE_W ||
                            Math.abs(mx - x1) <= TRIM_HANDLE_W) cur = "ew-resize";
                    }
                }
                cvs.style.cursor = cur;
            });

            const up = (e) => {
                S.drag = null;
                S._dragStart = null;
                try { cvs.releasePointerCapture(e.pointerId); } catch (__c2cErr) { __c2cReport("video_frame_player.releaseCapture", __c2cErr, { level: "info" }); } // expected when pointer already inactive
            };
            cvs.addEventListener("pointerup", up);
            cvs.addEventListener("pointercancel", up);

            // L9.462 (audit defect 7): the listener is on the focused player canvas, so keys typed into inputs never
            // reach it. A handled key is consumed (stopPropagation) so ComfyUI's window keybindings (R refresh,
            // Space, ...) do not fire too; modified keys (Ctrl+R, Ctrl+O, Alt+...) pass through untouched.
            cvs.addEventListener("keydown", (e) => {
                if (e.ctrlKey || e.metaKey || e.altKey) return;
                let handled = true;
                const step = e.shiftKey ? 10 : 1;
                if (e.key === "ArrowLeft")       setIdx(S.idx - step);
                else if (e.key === "ArrowRight") setIdx(S.idx + step);
                else if (e.key === "Home")       setIdx(S.trimStart);
                else if (e.key === "End")        setIdx(S.trimEnd);
                else if (e.key === " ") { S.playing = !S.playing; if (S.playing) startPlay(); else stopPlay(); }
                else if (e.key === "r" || e.key === "R") {
                    if (!isCropLocked()) setCropNorm(0, 0, 1, 1);
                }
                else if (e.key === "i" || e.key === "I") setTrim(S.idx, getTrim()[1]);  // mark IN
                else if (e.key === "o" || e.key === "O") setTrim(getTrim()[0], S.idx);  // mark OUT
                else handled = false;
                if (handled) { e.preventDefault(); e.stopPropagation(); node._render(); }
            });

            const tlRect = () => {
                const cw = S.cssW || cvs.width, ch = S.cssH || cvs.height;
                const pad = 16;
                const x = pad, y = ch - TL_H - 14;
                const w = cw - pad * 2, h = TL_H;
                return { x, y, w, h, playBtnX: x, playBtnW: PLAY_BTN_W,
                         barX: x + PLAY_BTN_W + 8, barW: w - PLAY_BTN_W - 8 };
            };
            node._tlRect = tlRect;
            try { node._vfpZoomOff?.(); } catch (_e) { /* ignore */ }
            node._vfpZoomOff = onZoomChange(() => node._render?.());   // redraw at the new backing scale

            const startPlay = () => {
                S._lastT = performance.now();
                S._ppDir = 1;
                const tick = (now) => {
                    if (!S.playing) return;
                    const dt = (now - S._lastT) / 1000;
                    const advance = dt * Math.max(0.1, S.fps);
                    if (advance >= 1) {
                        S._lastT = now;
                        const lo = S.trimStart | 0;
                        const hi = S.trimEnd | 0;
                        const span = Math.max(1, hi - lo + 1);
                        const inc = Math.floor(advance) * (S.loopMode === "ping-pong" ? S._ppDir : 1);
                        let next = S.idx + inc;
                        if (S.loopMode === "once") {
                            if (next > hi) { next = hi; S.playing = false; stopPlay(); }
                            else if (next < lo) next = lo;
                        } else if (S.loopMode === "ping-pong") {
                            if (next > hi) { next = hi - (next - hi); S._ppDir = -1; if (next < lo) next = lo; }
                            else if (next < lo) { next = lo + (lo - next); S._ppDir = 1; if (next > hi) next = hi; }
                        } else { // loop
                            if (next > hi) next = lo + ((next - lo) % span);
                            else if (next < lo) next = lo;
                        }
                        setIdx(next);
                    }
                    S._rafId = requestAnimationFrame(tick);
                };
                S._rafId = requestAnimationFrame(tick);
            };
            const stopPlay = () => {
                if (S._rafId) cancelAnimationFrame(S._rafId);
                S._rafId = null;
            };
            node._stopPlay = stopPlay;

            // A28 (ORDERS 29): the player's height follows the node's width (the clip's aspect once frames arrive, a
            // 520 x 720 shape before) - no locked node size. Which parameter rows show is declared in
            // nodes/video_frame_player.py and applied by js/_c2c_node_layout.js (sections Range / Player / Crop /
            // Resize / Preview under a "More" bar; the toolbar owns loop_mode and crop_locked), so the node grows
            // only by the rows a user opens, and shrinks back.
            // L9.493: the 21 output rows already take ~470 px above the player, so an uncapped frame area (720 px
            // at the default width, more for portrait clips) made the node ~1250 px tall - taller than a 1000 px
            // window at 100 % zoom. The frame area is capped at half the node's width (the canvas letterboxes the
            // clip into it); widening the node still grows the player.
            const frameCap = (width) => Math.max(240, Math.round((width - 32) * 0.5));
            const playerHeight = (w) => {
                const width = Math.max(200, w || node.size?.[0] || 520);
                const aspect = (S.width > 0 && S.height > 0) ? S.height / S.width : 9 / 16;
                const frameH = Math.min((width - 32) * aspect, frameCap(width));
                // +48 = breathing room; +36 = HTML toolbar bar (as before, now per width)
                return Math.round(frameH + TL_H + STATUS_H + 48 + 36);
            };
            const pw = node.addDOMWidget("video_player_view", "VFPLAYER", el, { serialize: false });
            pw.serialize = false;
            // LiteGraph's computeSize asks at the node's MINIMUM content width, core's arrange at the real one: a
            // width-derived height must use the node's width, or the two disagree and core grows the node (A28)
            pw.computeSize = (w) => [w, playerHeight(Math.max(w || 0, node.size?.[0] || 0))];
            node.setSize([Math.max(node.size?.[0] || 0, 520), node.size?.[1] || 480]);
            node._fitPlayer = () => {
                if (vueNodesActive()) { vueSyncNodeWidgets(node); vueFitNodeHeight(node); return; }
                const min = node.computeSize();
                node.setSize([Math.max(node.size[0], min[0]), node.computeSize()[1]]);
                node.setDirtyCanvas?.(true, true);
            };
            node._lockSize = () => node._fitPlayer();          // kept for callers; there is no lock any more

            // the toolbar's "More" button opens / closes every section at once (the bar's chips open one)
            const sectionNames = () => {
                const t = LiteGraph.registered_node_types?.[node.type]?.nodeData?.input || {};
                const out = new Set();
                for (const g of [t.required, t.optional]) {
                    for (const spec of Object.values(g || {})) if (spec?.[1]?.c2c_section) out.add(spec[1].c2c_section);
                }
                return [...out];
            };
            const paintAdv = () => {
                if (!node._advBtn) return;
                const open = (node.properties?.c2c_sections_open || []).length > 0;
                node._advBtn.textContent = open ? "Settings ▴" : "Settings ▾";
                node._advBtn.style.background = open ? "var(--c2c-accentVivid)" : "var(--c2c-panelDeep)";
                node._advBtn.style.borderColor = open ? "var(--c2c-accentVivid)" : "var(--c2c-panelBgAlt)";
                node._advBtn.style.color = open ? "var(--c2c-white)" : "var(--c2c-fg)";
            };
            node._toggleAdvanced = () => {
                const open = (node.properties?.c2c_sections_open || []).length > 0;
                node.properties = node.properties || {};
                node.properties.c2c_sections_open = open ? [] : sectionNames();
                relayoutNode(node);
                paintAdv();
            };
            requestAnimationFrame(paintAdv);

            // Re-render whenever a crop-related widget changes from the panel
            const watch = ["crop_enabled", "crop_locked", "aspect_ratio",
                           "custom_aspect_w", "custom_aspect_h",
                           "crop_x", "crop_y", "crop_w", "crop_h",
                           "frame_start", "frame_end", "frame_stride",
                           "playback_fps", "loop_mode",
                           // L9.173: the rotate / pad preview follows these
                           "rotate_degrees", "pad_left", "pad_top", "pad_right", "pad_bottom"];
            requestAnimationFrame(() => {
                for (const wn of watch) {
                    const w = node.widgets?.find(x => x.name === wn);
                    if (!w) continue;
                    const _cb = w.callback;
                    w.callback = function (v) {
                        try { _cb?.call(this, v); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); }
                        // When aspect_ratio changes, snap the current crop.
                        if (wn === "aspect_ratio" || wn === "custom_aspect_w" || wn === "custom_aspect_h") {
                            const a = getAspect(node, S);
                            const [cx, cy, cw, ch] = getCropNorm();
                            const [nx, ny, nw, nh] = snapToAspect(cx, cy, cw, ch, a);
                            setCropNorm(nx, ny, nw, nh);
                        }
                        if (wn === "playback_fps") S.fps = Math.max(0.1, Number(v) || 24);
                        if (wn === "loop_mode") S.loopMode = String(v || "loop");
                        if (wn === "frame_start" || wn === "frame_end") {
                            const [lo, hi] = getTrim();
                            S.trimStart = lo; S.trimEnd = hi;
                        }
                        if (wn === "crop_enabled") refreshCropBtn();
                        node._render?.();
                        app.graph.setDirtyCanvas(true);
                    };
                }
            });
        };

        const _exec = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (msg) {
            _exec?.apply(this, arguments);
            const S = this._S;
            if (!S || (!msg?.frames && !msg?.proxy?.length)) return;
            releaseProxyVideo(S);                        // L9.262: new output -> the previous proxy goes

            const frames = msg.frames || [];
            S.frameCount = msg.frame_count?.[0] ?? frames.length;
            S.idx = Math.max(0, Math.min(S.frameCount - 1, msg.current_index?.[0] ?? S.idx));
            S.width = msg.width?.[0] ?? 0;
            S.pixelToken = msg.pixel_token?.[0] ?? null;   // L9.402
            S.previewAlpha = !!msg.preview_alpha?.[0] && !msg.proxy?.length;   // L9.404
            S._chanCache = null;
            if (this._chanBtn) {
                this._chanBtn.style.display = S.previewAlpha ? "" : "none";
                this._chanBtn.textContent = CHANNEL_LABELS[normChannelMode(S.chanMode)];
            }
            S.floatPx = null;
            S.height = msg.height?.[0] ?? 0;
            S.trimStart = msg.frame_start?.[0] ?? 0;
            S.trimEnd = msg.frame_end?.[0] ?? (S.frameCount - 1);
            S.fps = Math.max(0.1, Number(msg.playback_fps?.[0] ?? 24));
            S.loopMode = String(msg.loop_mode?.[0] ?? "loop");

            // Sync server-snapped crop back to widgets
            if (typeof msg.crop_x?.[0] === "number") {
                this._setCropNorm?.(msg.crop_x[0], msg.crop_y[0], msg.crop_w[0], msg.crop_h[0]);
            }

            const mkURL = (info) =>
                api.apiURL(
                    `/view?filename=${encodeURIComponent(info.filename)}` +
                    `&type=${info.type}` +
                    `&subfolder=${encodeURIComponent(info.subfolder || "")}`
                );

            const node = this;
            if (msg.proxy?.length) {                     // L9.262: ONE all-intra proxy video instead of a still per frame
                releaseStills(S);
                attachProxyVideo(node, S, msg.proxy[0], mkURL(msg.proxy[0]));
                return;
            }
            releaseStills(S);                            // the preview changed: free the old run's frames
            const urls = [], slot = new Array(frames.length), byURL = new Map();
            for (let i = 0; i < frames.length; i++) {    // L9.262 capped-stills fallback repeats files: one slot each
                const url = mkURL(frames[i]);
                if (!byURL.has(url)) { byURL.set(url, urls.length); urls.push(url); }
                slot[i] = byURL.get(url);
            }
            // first estimate from preview_width x clip aspect; the first decoded still replaces it
            const pw = Number(node.widgets?.find((w) => w.name === "preview_width")?.value) || 480;
            const ph = S.width > 0 && S.height > 0 ? pw * S.height / S.width : pw * 9 / 16;
            S.stillURLs = urls;
            S.stillSlot = slot;
            S.stillMeasured = false;
            S.stillInflight = new Map();
            S.fcache = new FrameCache({ count: urls.length, bytesPerFrame: frameBytes(pw, ph),
                                        budgetBytes: DEFAULT_FRAME_BUDGET_BYTES });
            S.images = new Array(frames.length);
            watchStillMode(node);
            ensureStills(node);
            node._render();
        };
        installPreviewRestore(nodeType, { type: nodeData?.name });   // L9.282 P1.4: preview back after a tab switch

        nodeType.prototype._render = function () {
            const S = this._S;
            if (!S) return;
            if (this._emptyEl) this._emptyEl.style.display = S.frameCount > 0 ? "none" : "";
            // Guard: onNodeCreated calls setDisplayMode("time") BEFORE the
            // per-instance helpers (_tlRect, etc.) are wired up, which used
            // to throw "this._tlRect is not a function" and aborted the
            // entire onNodeCreated → the node appeared in the menu but
            // crashed on click. Skip the first render until init finishes;
            // the post-init render call at the bottom of onNodeCreated will
            // paint the first frame.
            if (typeof this._tlRect !== "function") return;
            const cvs = S.cvs, ctx = S.ctx;
            const cw = S.el.clientWidth || 480;
            // L9.404 bug 5: from the holder the node sizes, never the canvas's own last height (it only grew)
            const ch = holderHeight(this._cvsHold?.clientHeight || 0, S.el.clientHeight || 0, 36);
            // L9.282 P1.2 (canvas half): backing = CSS size x devicePixelRatio x graph zoom (capped), drawn in CSS units
            // through the transform - sharp on HiDPI and zoomed in. The CSS height is pinned to what the old 1:1 backing
            // gave, so the layout does not change.
            const sc = canvasBackingScale(cw, ch);
            const bw = Math.max(1, Math.round(cw * sc)), bh = Math.max(1, Math.round(ch * sc));
            if (cvs.width !== bw || cvs.height !== bh) {
                cvs.width = bw;
                cvs.height = bh;
            }
            S.cssW = cw; S.cssH = ch;
            ctx.setTransform(bw / cw, 0, 0, bh / ch, 0, 0);
            ctx.imageSmoothingQuality = "high";
            ctx.clearRect(0, 0, cw, ch);

            // The card-style background is now provided by the parent HTML
            // wrapper (`el`); the canvas itself paints over a transparent
            // surface. Refresh the toolbar badge first so trim duration is
            // always in sync with what we're about to draw.
            this._refreshChrome?.();

            const tl = this._tlRect();
            const statusBarH = STATUS_H + 6;
            const previewMaxH = tl.y - 12 - statusBarH - 8;
            const previewMaxW = cw - 32;
            const aspect = (S.height || 1) / (S.width || 1);
            let pw = previewMaxW, ph = pw * aspect;
            if (ph > previewMaxH) { ph = previewMaxH; pw = ph / aspect; }
            const px = (cw - pw) / 2;
            const py = statusBarH + 6;
            S.preview = { x: px, y: py, w: pw, h: ph };
            // nothing loaded: only the empty state, without a "0:00 / -1:59" line, an empty picture box and a dead timeline
            if (this._emptyEl && !(S.frameCount > 0)) return;

            // Preview frame (rounded inset backdrop)
            const roundRect = (x, y, w, h, r) => {
                ctx.beginPath();
                ctx.moveTo(x + r, y);
                ctx.lineTo(x + w - r, y);
                ctx.quadraticCurveTo(x + w, y, x + w, y + r);
                ctx.lineTo(x + w, y + h - r);
                ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
                ctx.lineTo(x + r, y + h);
                ctx.quadraticCurveTo(x, y + h, x, y + h - r);
                ctx.lineTo(x, y + r);
                ctx.quadraticCurveTo(x, y, x + r, y);
                ctx.closePath();
            };
            ctx.save();
            ctx.fillStyle = C.black;
            roundRect(px - 2, py - 2, pw + 4, ph + 4, 6);
            ctx.fill();
            ctx.restore();

            const vid = S.video;
            if (vid) proxySeek(S, S.idx);                // L9.262: the canvas shows the proxy frame of S.idx
            if (!vid) ensureStills(this);                // L9.410: keep the window around the playhead decoded
            const cur = vid ? null : S.images?.[S.idx];
            if (vid) {
                if (S.videoShown >= 0 && vid.readyState >= 2) {
                    ctx.drawImage(vid, px, py, pw, ph);
                } else {
                    ctx.fillStyle = C.overlay1;
                    ctx.font = "12px sans-serif";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "middle";
                    ctx.fillText(S.videoError ? "proxy video failed to load - re-queue the node" : "loading…",
                                 px + pw / 2, py + ph / 2);
                }
            } else if (cur && cur.complete && cur.naturalWidth > 0) {
                const mode = S.previewAlpha ? normChannelMode(S.chanMode) : "rgba";
                if (S.previewAlpha && mode === "rgba") {   // L9.404: checkerboard behind a still with alpha
                    ctx.save();
                    ctx.fillStyle = checkerPattern(ctx, C.surface2, C.surface0);
                    ctx.fillRect(px, py, pw, ph);
                    ctx.restore();
                }
                ctx.drawImage(S.previewAlpha ? channelView(S, cur, mode) : cur, px, py, pw, ph);
            } else if (!S.images || !S.images.length) {
                if (this._emptyEl) { /* the HTML empty state is showing */ } else {
                // L9.493: the HTML empty state (emptyEl) already says this; drawing both overlapped once the frame
                // area was capped. Nothing connected/queued yet → a helpful empty state (matches the
                // spline tracker) instead of a permanent "loading..." on a black
                // void, which read as broken. Literal hex — canvas-safe.
                ctx.textAlign = "center"; ctx.textBaseline = "middle";
                ctx.fillStyle = C.sub; ctx.font = "600 13px sans-serif";
                ctx.fillText("Connect a video or image batch, then Queue once", px + pw / 2, py + ph / 2 - 9);
                ctx.fillStyle = C.dim; ctx.font = "11px sans-serif";
                ctx.fillText("frames appear here to scrub, trim & crop", px + pw / 2, py + ph / 2 + 11);
                }
            } else {
                ctx.fillStyle = C.overlay1;
                ctx.font = "12px sans-serif";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText("loading…", px + pw / 2, py + ph / 2);
            }

            // Preview border
            ctx.save();
            ctx.strokeStyle = C.surface2Alt;
            ctx.lineWidth = 1;
            ctx.strokeRect(px + 0.5, py + 0.5, pw - 1, ph - 1);
            ctx.restore();

            // Crop overlay
            if (this._isCropEnabled?.()) {
                const [ncx, ncy, ncw, nch] = this._getCropNorm();
                const cr = {
                    x: px + ncx * pw, y: py + ncy * ph,
                    w: ncw * pw,       h: nch * ph,
                };
                // Dim outside crop
                ctx.save();
                ctx.fillStyle = "rgba(0,0,0,0.55)";
                // top
                ctx.fillRect(px, py, pw, cr.y - py);
                // bottom
                ctx.fillRect(px, cr.y + cr.h, pw, (py + ph) - (cr.y + cr.h));
                // left
                ctx.fillRect(px, cr.y, cr.x - px, cr.h);
                // right
                ctx.fillRect(cr.x + cr.w, cr.y, (px + pw) - (cr.x + cr.w), cr.h);
                ctx.restore();

                // Border
                ctx.save();
                ctx.strokeStyle = this._isCropLocked?.() ? C.peachVivid : C.cyanBright;
                ctx.lineWidth = CROP_LINE_W;
                if (this._isCropLocked?.()) ctx.setLineDash([6, 4]);
                ctx.strokeRect(cr.x + 0.5, cr.y + 0.5, cr.w - 1, cr.h - 1);
                ctx.setLineDash([]);

                // Rule-of-thirds guides
                ctx.strokeStyle = "rgba(91,255,255,0.35)";
                ctx.lineWidth = 1;
                for (let i = 1; i <= 2; i++) {
                    const tx = cr.x + (cr.w * i) / 3;
                    const ty = cr.y + (cr.h * i) / 3;
                    ctx.beginPath(); ctx.moveTo(tx, cr.y); ctx.lineTo(tx, cr.y + cr.h); ctx.stroke();
                    ctx.beginPath(); ctx.moveTo(cr.x, ty); ctx.lineTo(cr.x + cr.w, ty); ctx.stroke();
                }

                // Handles (suppressed when locked)
                if (!this._isCropLocked?.()) {
                    ctx.fillStyle = C.white;
                    ctx.strokeStyle = C.neutral920;
                    ctx.lineWidth = 1;
                    const drawHandle = (hx, hy) => {
                        ctx.fillRect(hx - CROP_HANDLE_S/2, hy - CROP_HANDLE_S/2, CROP_HANDLE_S, CROP_HANDLE_S);
                        ctx.strokeRect(hx - CROP_HANDLE_S/2 + 0.5, hy - CROP_HANDLE_S/2 + 0.5, CROP_HANDLE_S - 1, CROP_HANDLE_S - 1);
                    };
                    drawHandle(cr.x, cr.y);
                    drawHandle(cr.x + cr.w, cr.y);
                    drawHandle(cr.x, cr.y + cr.h);
                    drawHandle(cr.x + cr.w, cr.y + cr.h);
                    drawHandle(cr.x + cr.w / 2, cr.y);
                    drawHandle(cr.x + cr.w / 2, cr.y + cr.h);
                    drawHandle(cr.x, cr.y + cr.h / 2);
                    drawHandle(cr.x + cr.w, cr.y + cr.h / 2);
                }
                ctx.restore();

                // Crop dim text
                ctx.save();
                ctx.fillStyle = "rgba(0,0,0,0.6)";
                const cwPx = Math.round(ncw * (S.width || 0));
                const chPx = Math.round(nch * (S.height || 0));
                const txt = `${cwPx} x ${chPx}`;
                ctx.font = "11px sans-serif";
                const tw = ctx.measureText(txt).width + 8;
                ctx.fillRect(cr.x + 2, cr.y + 2, tw, 16);
                ctx.fillStyle = C.white;
                ctx.textAlign = "left";
                ctx.textBaseline = "top";
                ctx.fillText(txt, cr.x + 6, cr.y + 4);
                ctx.restore();
            }

            // L9.173: rotate / pad preview. The node turns the picture inside the crop window (or the whole frame)
            // by rotate_degrees, clockwise, sampling the whole source - so the source area that ends up in the
            // output is the window turned the OTHER way about its centre. Drawn dashed in source space; the
            // padding is listed in the label (it lies outside the source).
            {
                const gv = (n, d) => Number(this.widgets?.find(w => w.name === n)?.value ?? d) || 0;
                const deg = gv("rotate_degrees", 0);
                const pads = ["pad_left", "pad_top", "pad_right", "pad_bottom"].map(n => Math.max(0, gv(n, 0)));
                if (Math.abs(deg) > 1e-6 || pads.some(v => v > 0)) {
                    const [ncx, ncy, ncw, nch] = this._isCropEnabled?.() ? this._getCropNorm() : [0, 0, 1, 1];
                    const W = S.width || 1, H = S.height || 1;
                    const cx = (ncx + ncw / 2) * W, cy = (ncy + nch / 2) * H;
                    const hw = ncw * W / 2, hh = nch * H / 2;
                    const t = -deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);   // source = R(-deg) * out
                    const toCanvas = (dx, dy) => [px + (cx + c * dx - s * dy) / W * pw,
                                                  py + (cy + s * dx + c * dy) / H * ph];
                    ctx.save();
                    ctx.beginPath();
                    ctx.rect(px, py, pw, ph);
                    ctx.clip();
                    ctx.strokeStyle = C.peachVivid;
                    ctx.lineWidth = 1.5;
                    ctx.setLineDash([5, 4]);
                    ctx.beginPath();
                    [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]].forEach(([dx, dy], i) => {
                        const [x, y] = toCanvas(dx, dy);
                        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                    });
                    ctx.closePath();
                    ctx.stroke();
                    ctx.setLineDash([]);
                    // a tick on the output's top edge, so the turn direction reads at a glance
                    const [tx0, ty0] = toCanvas(0, -hh), [tx1, ty1] = toCanvas(0, -hh + Math.min(hw, hh) * 0.25);
                    ctx.beginPath(); ctx.moveTo(tx0, ty0); ctx.lineTo(tx1, ty1); ctx.stroke();
                    ctx.restore();
                    const label = `rot ${deg.toFixed(1)}°` +
                        (pads.some(v => v > 0) ? `  pad L${pads[0]} T${pads[1]} R${pads[2]} B${pads[3]}` : "");
                    ctx.save();
                    ctx.font = "11px sans-serif";
                    const lw = ctx.measureText(label).width + 8;
                    ctx.fillStyle = "rgba(0,0,0,0.6)";
                    ctx.fillRect(px + pw - lw - 4, py + ph - 20, lw, 16);
                    ctx.fillStyle = C.white;
                    ctx.textAlign = "left";
                    ctx.textBaseline = "top";
                    ctx.fillText(label, px + pw - lw, py + ph - 18);
                    ctx.restore();
                }
            }

            // L9.282 P2.5: the pixel under the pointer - frame position and the 8-bit value of the preview drawn
            if (S.hoverPx && S.hoverPx.idx === S.idx) {
                const hp = S.hoverPx;
                const t = `${hp.x}, ${hp.y}` + (hp.rgb ? `  ·  ${hp.rgb.join("  ")}` : "");
                ctx.save();
                ctx.font = "11px ui-monospace, Menlo, monospace";
                const tw = ctx.measureText(t).width + (hp.rgb ? 26 : 12);
                ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
                ctx.fillRect(px + 4, py + ph - 22, tw, 18);
                let tx = px + 10;
                if (hp.rgb) {
                    ctx.fillStyle = `rgb(${hp.rgb[0]}, ${hp.rgb[1]}, ${hp.rgb[2]})`;
                    ctx.fillRect(px + 9, py + ph - 18, 10, 10);
                    tx += 14;
                }
                ctx.fillStyle = "#e8e6f7";
                ctx.textBaseline = "middle";
                ctx.textAlign = "left";
                ctx.fillText(t, tx, py + ph - 13);
                ctx.restore();
            }

            // L9.402: the clicked pixel's exact float value (above the hover readout)
            if (S.floatPx && S.floatPx.idx === S.idx) {
                const fp = S.floatPx;
                const t = `${fp.x}, ${fp.y}  ·  ${fp.text}`;
                ctx.save();
                ctx.font = "11px ui-monospace, Menlo, monospace";
                ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
                ctx.fillRect(px + 4, py + ph - 42, ctx.measureText(t).width + 12, 18);
                ctx.fillStyle = "#e8e6f7";
                ctx.textBaseline = "middle";
                ctx.textAlign = "left";
                ctx.fillText(t, px + 10, py + ph - 33);
                ctx.restore();
            }

            // Status line (time-aware: shows "0:02 / 0:09" in time mode,
            // "Frame 1 / 50" in frames mode). Other metadata (resolution,
            // fps, loop, trim) is shown as a single muted line.
            ctx.save();
            const stride = Number(this.widgets?.find(w => w.name === "frame_stride")?.value ?? 1);
            const fmtTime = (sec) => {
                const m = Math.floor(sec / 60);
                const s = Math.floor(sec - m * 60);
                return `${m}:${String(s).padStart(2, "0")}`;
            };
            let primary;
            if (S.displayMode === "time") {
                const cur = S.idx / Math.max(0.1, S.fps);
                const tot = (S.frameCount - 1) / Math.max(0.1, S.fps);
                primary = `${fmtTime(cur)} / ${fmtTime(tot)}`;
            } else {
                primary = `Frame ${S.idx + 1} / ${S.frameCount}`;
            }
            const secondaryParts = [
                `${S.width}\u00d7${S.height}`,
                `${S.fps.toFixed(1)} fps`,
                S.loopMode,
                `trim ${S.trimStart}\u2013${S.trimEnd}` + (stride > 1 ? `/${stride}` : ""),
            ];
            ctx.font = "600 12px sans-serif";
            ctx.fillStyle = C.fg;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(primary, 12, 13);
            const primaryW = ctx.measureText(primary).width;
            ctx.font = "11px sans-serif";
            ctx.fillStyle = C.overlay1;
            ctx.fillText("\u00b7  " + secondaryParts.join("  \u00b7  "), 12 + primaryW + 8, 13);
            ctx.restore();

            // Timeline bar
            ctx.fillStyle = C.gray950;
            ctx.fillRect(tl.x, tl.y, tl.w, tl.h);

            // Play/pause button
            ctx.fillStyle = C.neutral900;
            ctx.fillRect(tl.playBtnX, tl.y, tl.playBtnW, tl.h);
            ctx.fillStyle = C.white;
            ctx.beginPath();
            const cxp = tl.playBtnX + tl.playBtnW / 2;
            const cyp = tl.y + tl.h / 2;
            if (S.playing) {
                ctx.fillRect(cxp - 6, cyp - 7, 4, 14);
                ctx.fillRect(cxp + 2, cyp - 7, 4, 14);
            } else {
                ctx.moveTo(cxp - 5, cyp - 7);
                ctx.lineTo(cxp + 7, cyp);
                ctx.lineTo(cxp - 5, cyp + 7);
                ctx.closePath();
                ctx.fill();
            }

            // Track
            const trackY = tl.y + tl.h / 2;
            ctx.strokeStyle = C.gray800;
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.moveTo(tl.barX, trackY);
            ctx.lineTo(tl.barX + tl.barW, trackY);
            ctx.stroke();

            // Ticks
            ctx.strokeStyle = C.gray700;
            ctx.lineWidth = 1;
            const tickEvery = S.frameCount <= 20 ? 1 : Math.max(1, Math.floor(S.frameCount / 20));
            for (let i = 0; i < S.frameCount; i += tickEvery) {
                const tx = tl.barX + (i / Math.max(1, S.frameCount - 1)) * tl.barW;
                ctx.beginPath();
                ctx.moveTo(tx, trackY - TICK_H / 2);
                ctx.lineTo(tx, trackY + TICK_H / 2);
                ctx.stroke();
            }

            // Progress fill
            const progT = S.frameCount > 1 ? S.idx / (S.frameCount - 1) : 0;
            ctx.strokeStyle = C.cyanBright;
            ctx.lineWidth = 4;
            ctx.beginPath();
            ctx.moveTo(tl.barX, trackY);
            ctx.lineTo(tl.barX + tl.barW * progT, trackY);
            ctx.stroke();

            // Handle
            const hxp = tl.barX + tl.barW * progT;
            ctx.beginPath();
            ctx.arc(hxp, trackY, HANDLE_R, 0, Math.PI * 2);
            ctx.fillStyle = C.white;
            ctx.fill();
            ctx.strokeStyle = C.cyanBright;
            ctx.lineWidth = 2;
            ctx.stroke();

            // Trim region overlay + markers
            if (S.frameCount > 0) {
                const t0 = S.frameCount > 1 ? S.trimStart / (S.frameCount - 1) : 0;
                const t1 = S.frameCount > 1 ? S.trimEnd / (S.frameCount - 1) : 1;
                const x0 = tl.barX + t0 * tl.barW;
                const x1 = tl.barX + t1 * tl.barW;
                // Dim outside trim
                ctx.save();
                ctx.fillStyle = "rgba(0,0,0,0.5)";
                if (x0 > tl.barX) ctx.fillRect(tl.barX, tl.y, x0 - tl.barX, tl.h);
                if (x1 < tl.barX + tl.barW) ctx.fillRect(x1, tl.y, (tl.barX + tl.barW) - x1, tl.h);
                // Trim band on track
                ctx.fillStyle = "rgba(120,220,120,0.18)";
                ctx.fillRect(x0, trackY - 6, x1 - x0, 12);
                // Start marker (green) + end marker (red)
                ctx.fillStyle = C.okBrightAlt;
                ctx.fillRect(x0 - 2, tl.y + 2, 3, tl.h - 4);
                ctx.fillStyle = C.dangerHotAlt;
                ctx.fillRect(x1 - 1, tl.y + 2, 3, tl.h - 4);
                // tiny grip dots
                ctx.fillStyle = C.white;
                ctx.fillRect(x0 - 1, tl.y + tl.h / 2 - 1, 1, 2);
                ctx.fillRect(x1, tl.y + tl.h / 2 - 1, 1, 2);
                // Stride visualisation
                const stride = Number(this.widgets?.find(w => w.name === "frame_stride")?.value ?? 1);
                if (stride > 1 && S.frameCount > 1) {
                    ctx.fillStyle = C.amberHotAlt;
                    for (let f = S.trimStart; f <= S.trimEnd; f += stride) {
                        const tx = tl.barX + (f / (S.frameCount - 1)) * tl.barW;
                        ctx.fillRect(tx - 0.5, trackY - 8, 1, 4);
                    }
                }
                ctx.restore();
            }
            // L9.410 idea 2: thin cache bar under the timeline - which preview frames are decoded right now
            if (!vid && S.fcache && S.images?.length > 0) {
                const n = S.images.length, by = tl.y + tl.h + 3;
                ctx.save();
                ctx.fillStyle = C.gray800;
                ctx.fillRect(tl.barX, by, tl.barW, 2);
                ctx.fillStyle = C.cyanBright;
                const have = [];
                for (let i = 0; i < n; i++) if (S.images[i]?.naturalWidth > 0) have.push(i);
                for (const [f0, f1] of indexRuns(have)) {
                    const x0 = tl.barX + (n > 1 ? f0 / n : 0) * tl.barW;
                    const x1 = tl.barX + (n > 1 ? (f1 + 1) / n : 1) * tl.barW;
                    ctx.fillRect(x0, by, Math.max(1, x1 - x0), 2);
                }
                ctx.restore();
            }
        };

        const _onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            try { this._stopPlay?.(); } catch (__c2cErr) { __c2cReport("video_frame_player", __c2cErr); }
            try { this._vfpZoomOff?.(); } catch (_e) { /* ignore */ }
            try { this._vfpRO?.disconnect(); this._S && (this._S._chanCache = null); } catch (_e) { /* ignore */ }
            try { if (this._S) releaseProxyVideo(this._S); } catch (_e) { /* ignore */ }
            try { if (this._S) releaseStills(this._S); } catch (_e) { /* ignore */ }
            _onRemoved?.apply(this, arguments);
        };
    },
});
