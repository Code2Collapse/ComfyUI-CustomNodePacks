/**
 * c2c_ui/timeline.js - the shared timeline + frame navigation (L9.390, A25 spec 3.2).
 *
 * Promoted from the matte viewer's scrub row (c2c_viewer/viewer.js) so every editor in every pack gets the same
 * control: step buttons, a slider, a frame / timecode box, and a ruler you can click or drag to scrub. Markers
 * (QC failures, keyframes, a pick frame) are painted on the ruler and reached with [ / ] or PageUp / PageDown.
 * Keys while the timeline has focus: Left / Right (Shift = 10), Home / End, [ / ].
 * L9.410: dragging on the ruler snaps (a few px) to markers and the clip edges; hold Shift to scrub freely.
 * The pure logic lives in media_core.js (Node-tested); this file is DOM only.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { button } from "./components.js";
import { canvasBackingScale } from "./nodes2.js";
import {
    frameAtX, markerFrames, markerRuns, navKey, parseFrameInput, rulerTicks, snapFrame, snapTargets, timecode, xOfFrame,
} from "./media_core.js";

const PAD = 4;           // px between the ruler edge and frame 0 / frame n-1 (matches the viewer's ruler)
const KIND_TOKEN = { danger: "--cu-danger", warn: "--cu-warn", ok: "--cu-ok", accent: "--cu-accent" };
const KIND_FALLBACK = { danger: "#f27a92", warn: "#f3d288", ok: "#7fe0ab", accent: "#b494ff" };

/** Literal canvas colours (var() in a canvas fillStyle paints black, so resolve through the computed style). */
function colours(root) {
    const cs = getComputedStyle(root);
    const get = (name, fallback) => (cs.getPropertyValue(name) || "").trim() || fallback;
    const out = { ink: get("--cu-ink", "#e8e6f7"), dim: get("--cu-ink-dim", "#9593c4") };
    for (const k of Object.keys(KIND_TOKEN)) out[k] = get(KIND_TOKEN[k], KIND_FALLBACK[k]);
    return out;
}

/**
 * @param {{
 *   frames?: number, fps?: number, frame?: number,
 *   markers?: Array<number|{frame?: number, start?: number, end?: number, kind?: string, label?: string}>,
 *   onSeek?: (frame: number) => void,
 *   paintExtra?: (g: CanvasRenderingContext2D, api: {xOf: (f: number) => number, cw: number, ch: number,
 *                 colours: object, frames: number}) => void,
 *   showTimecode?: boolean, label?: string,
 * }} [opts]
 * @returns {{el: HTMLElement, frame: number, frames: number, setFrames: Function, setFrame: Function,
 *            setMarkers: Function, repaint: Function, focus: Function}}
 */
export function timeline(opts = {}) {
    ensureStyles();
    const st = {
        n: Math.max(0, opts.frames | 0), fps: opts.fps > 0 ? opts.fps : 24, frame: Math.max(0, opts.frame | 0),
        markers: [], markerList: [], hover: -1,
    };

    const root = document.createElement("div");
    root.className = "c2c-ui-tl";
    root.tabIndex = 0;
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", opts.label || "Timeline");

    const row = document.createElement("div");
    row.className = "c2c-ui-tl__row";
    const prev = button("◀", { onClick: () => seek(st.frame - 1) });
    prev.classList.add("c2c-ui-tl__icon");
    prev.title = "Previous frame (←, Shift = 10)";
    const slider = document.createElement("input");
    slider.type = "range";
    slider.className = "c2c-ui-tl__slider";
    slider.min = "0";
    slider.step = "1";
    slider.setAttribute("aria-label", "Frame");
    const next = button("▶", { onClick: () => seek(st.frame + 1) });
    next.classList.add("c2c-ui-tl__icon");
    next.title = "Next frame (→, Shift = 10)";
    const box = document.createElement("input");
    box.type = "text";
    box.className = "c2c-ui-tl__frame";
    box.title = "Frame number or timecode (hh:mm:ss:ff); Enter to jump";
    box.setAttribute("aria-label", "Frame number");
    const tc = document.createElement("span");
    tc.className = "c2c-ui-tl__tc";
    tc.hidden = !opts.showTimecode;
    row.append(prev, slider, next, box, tc);

    const ruler = document.createElement("canvas");
    ruler.className = "c2c-ui-tl__ruler";
    ruler.title = "Click or drag to scrub (snaps to markers; Shift = free). [ and ] jump between markers.";
    root.append(row, ruler);

    // ── behaviour ───────────────────────────────────────────────────────────────────────────────────────────────
    function seek(f, { silent = false } = {}) {
        if (!st.n) return;
        const g = Math.min(st.n - 1, Math.max(0, Math.round(f)));
        const changed = g !== st.frame;
        st.frame = g;
        sync();
        if (changed && !silent) opts.onSeek?.(g);
    }

    function sync() {
        slider.max = String(Math.max(0, st.n - 1));
        slider.value = String(st.frame);
        slider.disabled = prev.disabled = next.disabled = box.disabled = !st.n;
        if (document.activeElement !== box) box.value = st.n ? String(st.frame) : "";
        tc.textContent = st.n ? timecode(st.frame, st.fps) : "";
        repaint();
    }

    slider.addEventListener("input", () => seek(Number(slider.value)));
    box.addEventListener("change", () => {
        const f = parseFrameInput(box.value, st.fps);
        if (f === null) { box.value = String(st.frame); return; }
        seek(f);
        box.value = String(st.frame);
    });
    box.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") box.blur(); });
    root.addEventListener("keydown", (e) => {
        if (e.target === box) return;
        const f = navKey(e.key, { frame: st.frame, n: st.n, shift: e.shiftKey, markers: st.markers });
        if (f === null) return;
        e.preventDefault();
        e.stopPropagation();          // keep the graph's own shortcuts (Home = fit view, arrows) out of it
        seek(f);
    });
    // the graph must not start a node drag or a canvas pan from inside the control
    for (const t of ["pointerdown", "mousedown", "dblclick", "contextmenu"]) root.addEventListener(t, (e) => e.stopPropagation());

    const xRange = () => [PAD, Math.max(PAD + 1, ruler.clientWidth - PAD)];
    const frameAt = (e) => {
        const r = ruler.getBoundingClientRect();
        const [x0, x1] = xRange();
        // the node may be zoomed: map the client offset back to CSS pixels of the ruler
        const k = r.width > 0 ? ruler.clientWidth / r.width : 1;
        const f = frameAtX((e.clientX - r.left) * k, x0, x1, st.n);
        if (!dragging || e.shiftKey || st.n < 2) return f;           // Shift = no snapping
        return snapFrame(f, snapTargets({ frames: st.n, markers: st.markers }), (x1 - x0) / (st.n - 1));
    };
    let dragging = false;
    ruler.addEventListener("pointerdown", (e) => {
        if (!st.n || e.button !== 0) return;
        dragging = true;           // set before frameAt(): the first click snaps too
        ruler.setPointerCapture?.(e.pointerId);
        root.focus({ preventScroll: true });
        seek(frameAt(e));
    });
    ruler.addEventListener("pointermove", (e) => {
        if (!st.n) return;
        const f = frameAt(e);
        if (dragging) { seek(f); return; }
        if (f !== st.hover) {
            st.hover = f;
            const m = st.markerList.find((x) => f >= x.start && f <= x.end && x.label);
            ruler.title = `Frame ${f}${st.fps ? ` · ${timecode(f, st.fps)}` : ""}${m ? ` · ${m.label}` : ""}`;
            repaint();
        }
    });
    const stop = () => { dragging = false; };
    ruler.addEventListener("pointerup", stop);
    ruler.addEventListener("pointercancel", stop);
    ruler.addEventListener("pointerleave", () => { if (!dragging && st.hover !== -1) { st.hover = -1; repaint(); } });

    // ── painting ────────────────────────────────────────────────────────────────────────────────────────────────
    let rafId = 0;
    function repaint() {
        if (rafId) return;
        rafId = requestAnimationFrame(() => { rafId = 0; paint(); });
    }

    function paint() {
        const cw = Math.max(1, ruler.clientWidth), ch = Math.max(1, ruler.clientHeight);
        const s = canvasBackingScale(cw, ch);
        const W = Math.max(1, Math.round(cw * s)), H = Math.max(1, Math.round(ch * s));
        if (ruler.width !== W || ruler.height !== H) { ruler.width = W; ruler.height = H; }
        const g = ruler.getContext("2d");
        if (!g) return;
        g.setTransform(s, 0, 0, s, 0, 0);
        g.clearRect(0, 0, cw, ch);
        if (!st.n) return;
        const C = colours(root);
        const [x0, x1] = xRange();
        const xOf = (f) => xOfFrame(f, x0, x1, st.n);
        opts.paintExtra?.(g, { xOf, cw, ch, colours: C, frames: st.n });
        for (const m of st.markerList) {                      // marker runs along the top edge
            g.fillStyle = C[m.kind] || C.accent;
            g.fillRect(xOf(m.start) - 1, 0, Math.max(2, xOf(m.end) - xOf(m.start) + 2), 3);
        }
        g.fillStyle = C.dim;
        g.font = "9px system-ui, sans-serif";
        g.textBaseline = "bottom";
        for (const t of rulerTicks(st.n, st.fps, x1 - x0)) {
            const x = xOf(t.frame);
            g.fillRect(Math.round(x), t.major ? 4 : 6, 1, t.major ? 4 : 2);
            if (t.label) g.fillText(t.label, Math.min(x + 2, cw - 24), ch);
        }
        if (st.hover >= 0 && st.hover !== st.frame) {
            g.globalAlpha = 0.45;
            g.fillStyle = C.ink;
            g.fillRect(Math.round(xOf(st.hover)) - 0.5, 0, 1, 10);
            g.globalAlpha = 1;
        }
        g.fillStyle = C.ink;                                  // the current frame
        g.fillRect(Math.round(xOf(st.frame)) - 1, 0, 2, 10);
    }

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => repaint()) : null;
    ro?.observe(ruler);

    // ── API ─────────────────────────────────────────────────────────────────────────────────────────────────────
    const api = {
        el: root,
        get frame() { return st.frame; },
        get frames() { return st.n; },
        /** New clip length (and fps); the current frame is clamped. Never fires onSeek. */
        setFrames(n, fps) {
            st.n = Math.max(0, n | 0);
            if (fps > 0) st.fps = fps;
            st.frame = st.n ? Math.min(st.n - 1, st.frame) : 0;
            api.setMarkers(st.raw || []);
        },
        /** Move the playhead; ``silent`` (default true) skips onSeek, for frames set by the owner of the timeline. */
        setFrame(f, { silent = true } = {}) { if (st.n) seek(f, { silent }); },
        /** Markers: frames, {frame} or {start, end} (inclusive), each with optional kind (danger/warn/ok/accent) + label. */
        setMarkers(list) {
            st.raw = list || [];
            st.markers = markerFrames(st.raw, st.n);
            st.markerList = [];
            for (const m of st.raw) {
                const one = markerFrames([m], st.n);
                for (const r of markerRuns(one)) st.markerList.push({ ...r, kind: m?.kind || "accent", label: m?.label || "" });
            }
            sync();
        },
        repaint,
        focus() { root.focus({ preventScroll: true }); },
        destroy() { try { ro?.disconnect(); } catch (_) { /* ignore */ } },
    };
    api.setMarkers(opts.markers || []);
    return api;
}
