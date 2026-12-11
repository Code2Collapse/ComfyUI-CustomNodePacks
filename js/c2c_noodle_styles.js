/**
 * c2c_noodle_styles.js — custom link ("noodle") rendering for ComfyUI.
 *
 * Patches `LGraphCanvas.prototype.renderLink` (every persisted link, classic AND Nodes 2.0: the
 * frontend draws links on the LiteGraph canvas in both modes) and wraps `drawConnections` once
 * per frame for frame bookkeeping, completion FX and particles.
 *
 * L9.424 wave 1 (owner 2026-12-03):
 *   - looks are drawn by c2c_noodle_looks.js on the shared c2c_noodle_engine.js primitives;
 *   - ONE scheduler (engine) animates only while something moves: the graph executing, a hovered
 *     or freshly selected link, a completion FX or live particles; it stops by itself, is off in
 *     the Lite tier and under prefers-reduced-motion. No idle repaints, no canvas blur;
 *   - setting values were renamed to generic ids (LEGACY_STYLE_ALIAS); saved old values are
 *     migrated on setup and still resolve if read before that;
 *   - new installs default to `nightcall-clean`; `nightcall-pack` colours a wire by its source
 *     node's pack accent (_c2c_brand.js stripeFor, read-only);
 *   - completion FX: `signal-sweep` (default) and `web-swing`.
 * L9.424 wave 2: all 45 looks are engine-built (no legacy renderer left), grouped by family in the
 * right-click menu; 8 completion FX in ONE system (the old full-screen celebration engine in
 * c2c_completion_fx.js is retired to a shim that forwards here); intensity + reduced-motion
 * settings; Path2D/LUT/gradient caches per link; looks drop to 2 passes while the canvas moves;
 * a deterministic capture hook `window.__c2cNoodleFX` (see CAPTURE_API below).
 */

import { app } from "../../scripts/app.js";
import { C } from "./_c2c_theme.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { getRuntime } from "./_c2c_runtime.js";
import { api } from "/scripts/api.js";
import { legacyCanvasMenu } from "./_c2c_compat.js";
import { stripeFor, packKey } from "./_c2c_brand.js";
import * as E from "./c2c_noodle_engine.js";
import {
    LOOKS, FX, fxInfo, PARTICLE_PALETTE, drawSelectedThread, drawCentreMarker, setSpriteFactory, liteSpec, drawLite,
} from "./c2c_noodle_looks.js";

const STYLES = E.STYLE_IDS;
const SETTING_ID = "mec.noodle.style";


// CRITICAL: Canvas2D CANNOT parse CSS var() — assigning "var(--x)" to
// fillStyle/strokeStyle silently leaves it BLACK (the historic black-confetti /
// black-dot bug). So every colour handed to the canvas MUST be a resolved
// literal. _safeColor() resolves var() → the computed hex (cached), with
// Catppuccin literal fallbacks if the var is unset.
const _C2C_FALLBACK = {
    "--c2c-red": "#f38ba8", "--c2c-blue": "#89b4fa", "--c2c-green": "#a6e3a1",
    "--c2c-mauve": "#cba6f7", "--c2c-yellow": "#f9e2af", "--c2c-peach": "#fab387",
    "--c2c-teal": "#94e2d5", "--c2c-lavender": "#b4befe",
};
const _cssCache = {};
function _safeColor(c) {
    if (!c || typeof c !== "string") return c || null;
    const m = c.match(/var\(\s*(--[a-z0-9-]+)/i);
    if (!m) return c;                       // already a literal
    const name = m[1];
    if (_cssCache[name]) return _cssCache[name];
    let v = "";
    try { v = getComputedStyle(document.documentElement).getPropertyValue(name).trim(); } catch (_) {}
    if (!v) { try { v = getComputedStyle(document.body).getPropertyValue(name).trim(); } catch (_) {} }
    if (!v) v = _C2C_FALLBACK[name] || "#b4befe";
    _cssCache[name] = v;
    return v;
}

// Catppuccin-keyed default link colors per type (RESOLVED to literal hex —
// canvas-safe; returning var() here rendered black links/glows/dots).
function _typeColor(linkType) {
    const t = (linkType || "").toUpperCase();
    if (t.includes("MODEL"))      return _safeColor("var(--c2c-red)");
    if (t.includes("IMAGE"))      return _safeColor("var(--c2c-blue)");
    if (t.includes("MASK"))       return _safeColor("var(--c2c-green)");
    if (t.includes("LATENT"))     return _safeColor("var(--c2c-mauve)");
    if (t.includes("CLIP"))       return _safeColor("var(--c2c-yellow)");
    if (t.includes("VAE"))        return _safeColor("var(--c2c-peach)");
    if (t.includes("CONDITION"))  return _safeColor("var(--c2c-teal)");
    return _safeColor("var(--c2c-lavender)");
}

// ── Pipe SHAPE (separate setting from the visual skin — any skin rides any
// shape). "auto" = dead-straight when the nodes are roughly aligned, gentle
// spline when offset (the Nuke read). angular/diag45 are piecewise polylines:
// skins that SAMPLE via _bezierAt follow them exactly; skins that stroke raw
// bezierCurveTo(cp1,cp2) render the rounded approximation of the same elbow.
const SHAPE_SETTING_ID = "mec.noodle.shape";
const SHAPES = ["auto", "spline", "straight", "angular", "rounded", "diag45", "arc", "s-curve"];
let _shapeCache = "auto";
function _refreshShapeCache() {
    try {
        const v = app.ui.settings.getSettingValue(SHAPE_SETTING_ID);
        _shapeCache = (v === undefined || v === null) ? "auto" : v;
    } catch (_) { _shapeCache = "auto"; }
}
function _currentShape() { return _shapeCache; }
const _lerp2 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
function _alignedStraight(a, b) {
    const dx = Math.abs(b[0] - a[0]), dy = Math.abs(b[1] - a[1]);
    return (dx >= dy ? dy : dx) <= 40;     // near-horizontal OR near-vertical
}
// Elbow/diag waypoints for the piecewise shapes.
function _shapeWaypoints(a, b, shape) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const horiz = Math.abs(dx) >= Math.abs(dy);
    if (shape === "angular") {
        return horiz
            ? [a, [a[0] + dx / 2, a[1]], [a[0] + dx / 2, b[1]], b]
            : [a, [a[0], a[1] + dy / 2], [b[0], a[1] + dy / 2], b];
    }
    // diag45 (Houdini): 45° run first, then straight to the target.
    const sx = Math.sign(dx) || 1, sy = Math.sign(dy) || 1;
    if (horiz) { const e = [a[0] + sx * Math.abs(dy), b[1]]; return [a, e, b]; }
    const e = [b[0], a[1] + sy * Math.abs(dx)]; return [a, e, b];
}
function _polyAt(t, pts) {
    let total = 0; const seg = [];
    for (let i = 0; i < pts.length - 1; i++) {
        const l = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
        seg.push(l); total += l;
    }
    if (total <= 0) return pts[0].slice();
    let d = t * total;
    for (let i = 0; i < seg.length; i++) {
        if (d <= seg[i] || i === seg.length - 1) {
            return _lerp2(pts[i], pts[i + 1], seg[i] ? d / seg[i] : 0);
        }
        d -= seg[i];
    }
    return pts[pts.length - 1].slice();
}

// Complete a path (pen already at `a`) along the CURRENT pipe shape.
// Piecewise shapes (angular/diag45) trace their exact waypoints — hard
// corners — while curved shapes use the bezier. Lets every skin that used
// to stroke a raw bezierCurveTo render the shape EXACTLY.
function _curveTo(ctx, cp1, cp2, a, b) {
    const sh = _currentShape();
    if (sh === "angular" || sh === "diag45") {
        const w = _shapeWaypoints(a, b, sh);
        for (let i = 1; i < w.length; i++) ctx.lineTo(w[i][0], w[i][1]);
        return;
    }
    ctx.bezierCurveTo(cp1[0], cp1[1], cp2[0], cp2[1], b[0], b[1]);
}

function _bezierPoints(a, b) {
    const shape = _currentShape();
    if (shape === "straight" || (shape === "auto" && _alignedStraight(a, b))) {
        return [_lerp2(a, b, 1 / 3), _lerp2(a, b, 2 / 3)];
    }
    if (shape === "rounded" || shape === "angular" || shape === "diag45") {
        // Elbow tangents (angular/diag45 sampled exactly in _bezierAt; raw
        // bezier consumers get the rounded approximation of the same elbow).
        const w = _shapeWaypoints(a, b, shape === "diag45" ? "diag45" : "angular");
        return [w[1].slice(), w[w.length - 2].slice()];
    }
    if (shape === "arc") {
        const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
        const n = [-(b[1] - a[1]) / len, (b[0] - a[0]) / len];
        const off = Math.min(len * 0.28, 120);
        const c1 = _lerp2(a, b, 0.25), c2 = _lerp2(a, b, 0.75);
        return [[c1[0] + n[0] * off, c1[1] + n[1] * off], [c2[0] + n[0] * off, c2[1] + n[1] * off]];
    }
    if (shape === "s-curve") {
        const dx = b[0] - a[0], dy = b[1] - a[1];
        if (Math.abs(dx) >= Math.abs(dy)) {
            const d = Math.max(30, Math.abs(dx) * 0.9) * (dx >= 0 ? 1 : -1);
            return [[a[0] + d, a[1]], [b[0] - d, b[1]]];
        }
        const d = Math.max(30, Math.abs(dy) * 0.9) * (dy >= 0 ? 1 : -1);
        return [[a[0], a[1] + d], [b[0], b[1] - d]];
    }
    // spline (and auto when offset) — the classic geometry-aware tangents.
    // Geometry-aware control points. The classic form (cp1 = a+right, cp2 =
    // b-left) only reads well for normal left→right flow; when the endpoints are
    // vertically stacked or the target sits to the LEFT (e.g. with floating
    // ports sliding the exit to a node's bottom/right edge), forcing horizontal
    // tangents makes the curve loop back on itself. So extend the tangents along
    // whichever axis actually dominates, sign following the direction to the
    // other endpoint. Normal forward (a left of b) wires are unchanged.
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const adx = Math.abs(dx), ady = Math.abs(dy);
    if (adx >= ady) {
        const d = Math.max(20, adx * 0.5) * (dx >= 0 ? 1 : -1);
        return [[a[0] + d, a[1]], [b[0] - d, b[1]]];
    }
    const d = Math.max(20, ady * 0.5) * (dy >= 0 ? 1 : -1);
    return [[a[0], a[1] + d], [b[0], b[1] - d]];
}
function _bezierAt(t, a, cp1, cp2, b) {
    const _sh = _currentShape();
    if (_sh === "angular" || _sh === "diag45") {
        return _polyAt(t, _shapeWaypoints(a, b, _sh));
    }
    const u = 1 - t;
    const x = u*u*u*a[0] + 3*u*u*t*cp1[0] + 3*u*t*t*cp2[0] + t*t*t*b[0];
    const y = u*u*u*a[1] + 3*u*u*t*cp1[1] + 3*u*t*t*cp2[1] + t*t*t*b[1];
    return [x, y];
}


// ════════════════ wave-1 glue: settings, scheduler, renderLink ════════════════════════════
// PERF: renderLink runs per link per frame; settings are cached and refreshed on change only.
let _styleCache = E.NEW_DEFAULT_STYLE;
function _refreshStyleCache() {
    try {
        _styleCache = E.migrateStyle(app.ui.settings.getSettingValue(SETTING_ID)) ?? E.NEW_DEFAULT_STYLE;
    } catch (_) { _styleCache = E.NEW_DEFAULT_STYLE; }
}
function _currentStyle() { return _styleCache; }

const FX_SETTING_ID = "mec.noodle.completion_fx";
let _fxCache = E.DEFAULT_FX;
function _refreshFxCache() {
    try { _fxCache = E.migrateFx(app.ui.settings.getSettingValue(FX_SETTING_ID)) ?? E.DEFAULT_FX; }
    catch (_) { _fxCache = E.DEFAULT_FX; }
}

/** Saved old ids -> new generic ids, written back once so the combo never shows a stale value. */
function _migrateSavedSettings() {
    const s = app.ui?.settings;
    if (!s) return;
    for (const [id, fn] of [[SETTING_ID, E.migrateStyle], [FX_SETTING_ID, E.migrateFx]]) {
        let raw;
        try { raw = s.getSettingValue(id); } catch (_) { continue; }
        const m = fn(raw);
        if (m && m !== raw) {
            try { s.setSettingValue(id, m); console.log(`[C2C.NoodleStyles] migrated ${id}: ${raw} -> ${m}`); }
            catch (e) { __c2cReport("c2c_noodle_styles.migrate", e); }
        }
    }
}

const RT = getRuntime();
const _pool = new E.ParticlePool(128);
const INTENSITY_SETTING_ID = "mec.noodle.intensity";
const REDUCED_SETTING_ID = "mec.noodle.reduced_motion";
let _reduced = false, _reducedMode = "system", _systemReduced = false;
function _applyReduced() { _reduced = _reducedMode === "on" || (_reducedMode === "system" && _systemReduced); }
const _sched = E.createNoodleScheduler({
    raf: (fn) => requestAnimationFrame(fn),
    now: () => performance.now(),
    // while the canvas moves the drag already redraws every frame: no extra animation redraws on top
    requestRedraw: () => { if (!_moving) RT.requestRedraw({ bg: true }); },
    isRunning: () => RT.runState.isRunning() && _styleCache !== "default",
    tier: () => RT.tier(),
    reducedMotion: () => _reduced,
    hidden: () => typeof document !== "undefined" && !!document.hidden,
    extraActive: () => _pool.count() > 0,
});

// executing node (for "this link is live" motion) + the set executed in this run (FX route)
let _execNode = null;
const _executed = new Set();
const _tail = (id) => (id === null || id === undefined ? "" : String(id).split(":").pop());
function _linkLive(link) {
    if (!_execNode || !link) return false;
    return String(link.origin_id) === _execNode || String(link.target_id) === _execNode;
}

// pack accent of a link's source node (nightcall-pack / crimson-neon), cached per graph
const _packCache = new WeakMap();
function _packAccent(canvas, link) {
    const graph = canvas?.graph;
    if (!graph || !link || link.origin_id === undefined || link.origin_id === null) return null;
    let m = _packCache.get(graph);
    if (!m) { m = new Map(); _packCache.set(graph, m); }
    if (m.has(link.origin_id)) return m.get(link.origin_id);
    let col = null;
    try {
        const mod = graph.getNodeById?.(link.origin_id)?.constructor?.nodeData?.python_module;
        if (typeof mod === "string" && mod.startsWith("custom_nodes.")) {
            const folder = mod.slice("custom_nodes.".length);
            const f = folder.toLowerCase().replace(/[^a-z0-9]/g, "");
            if (packKey(folder) !== "core" || f.includes("customnodepacks")) col = stripeFor(folder);
        }
    } catch (_) { col = null; }
    m.set(link.origin_id, col);
    return col;
}

// geometry: one trace, a Path2D and a lazily built arc-length LUT on the ACTIVE pipe shape, all
// cached PER LINK and rebuilt only when an end or the shape changes (drag perf: every look strokes
// the cached Path2D instead of re-tracing the curve once per pass).
const _linkCache = new WeakMap();
const _hasPath2D = typeof Path2D === "function";
function _geom(scale, a, b, link, lod) {
    const shape = _currentShape();
    const a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
    let e = link ? _linkCache.get(link) : null;
    if (!e || e.a0 !== a0 || e.a1 !== a1 || e.b0 !== b0 || e.b1 !== b1 || e.shape !== shape) {
        e = { a0, a1, b0, b1, shape, cp: null, L: null, path: null, mid: null, mem: {} };
        if (link) _linkCache.set(link, e);
    }
    const A = [a0, a1], B = [b0, b1];
    const cps = () => e.cp || (e.cp = _bezierPoints(A, B));
    const trace = (ctx) => { const [cp1, cp2] = cps(); ctx.moveTo(a0, a1); _curveTo(ctx, cp1, cp2, A, B); };
    if (_hasPath2D) {
        if (!e.path) { const p = new Path2D(); trace(p); e.path = p; }
        trace.path = e.path;
    }
    return {
        id: link?.id ?? (((a0 * 31 + b1 * 17) | 0) >>> 0),
        a: A, b: B, scale, lod, trace, mem: e.mem,
        lut() {
            if (!e.L) { const [cp1, cp2] = cps(); e.L = E.buildArcLut((t) => _bezierAt(t, A, cp1, cp2, B), 24); }
            return e.L;
        },
        mid() {
            if (!e.mid) { const [cp1, cp2] = cps(); e.mid = _bezierAt(0.5, A, cp1, cp2, B); }
            return e.mid;
        },
    };
}

// ── completion FX (ONE system: mec.noodle.completion_fx) ────────────────────────────────────
let _fx = null;             // { id, info } of the FX playing now
let _capture = null;        // { id, t, info } - frozen frame for the capture hook
const _frame = [];          // links drawn this frame, recorded only while an FX runs / is captured
let _fxRecording = false;
function _pickFx(id) {
    if (id === "random") id = E.FX_BUILT[(Math.random() * E.FX_BUILT.length) | 0];
    return FX[id] ? id : E.DEFAULT_FX;
}
function _triggerFx(forceId) {
    const id = forceId || _fxCache;
    if (id === "off") return false;
    if (!_sched.startFx(1500)) return false;          // refused: lite tier / reduced motion / hidden
    _fx = { id: _pickFx(id), info: null };
    return true;
}
/** Links of the executed path (falls back to every visible link) with geometry for the FX. */
function _fxLinks(canvas) {
    let links = _frame;
    if (_executed.size) {
        const ran = links.filter((l) => _executed.has(_tail(l.originId)) || _executed.has(_tail(l.targetId)));
        if (ran.length) links = ran;
    }
    const scale = canvas.ds?.scale || 1;
    return links.map((l) => ({ ...l, color: l.color || "#b494ff", g: _geom(scale, l.a, l.b, null, false) }));
}
function _drawFx(ctx, canvas) {
    const run = _capture || (_fx && _sched.fxActive() ? _fx : null);
    if (!run) { _fx = null; return; }
    if (!run.info) {
        const links = _fxLinks(canvas);
        if (!links.length) return;
        run.info = fxInfo(links);
        if (run === _fx) _sched.setFxDuration(FX[run.id].dur(run.info));
    }
    const t = run === _capture ? run.t : _sched.fxElapsed();
    run.drawn = FX[run.id].draw(ctx, run.info, t, canvas.ds?.scale || 1);
}

/**
 * Capture hook (L9.424 wave 2) - window.__c2cNoodleFX:
 *   render(id, tMs)  freeze FX `id` at tMs on the live canvas (executed path of the last run, else
 *                    every visible link) and draw ONE frame now; repeat with other tMs for a strip.
 *                    -> { id, t, duration, drawn, links }  (drawn 0 = nothing at that instant)
 *   release()        leave capture mode (and redraw once).
 *   preview(id?)     play `id` (default: the setting) live once, as if a run had just finished.
 *                    -> false when refused (lite tier, reduced motion, hidden tab).
 *   ids / styles     the FX ids and style ids; state() -> { style, fx, playing, capture }.
 * The same chosen links stay frozen across render() calls with the same id, so frames line up.
 */
function _redrawNow() {
    const cv = app.canvas;
    if (!cv) return;
    cv.setDirty?.(true, true);
    cv.draw?.(true, true);          // one synchronous frame for the capture, never a loop
}
const CAPTURE_API = Object.freeze({
    ids: E.FX_BUILT,
    styles: STYLES,
    render(id, tMs) {
        const fid = FX[id] ? id : _pickFx(id);
        if (!_capture || _capture.id !== fid) _capture = { id: fid, t: 0, info: null };
        _capture.t = Math.max(0, +tMs || 0);
        _redrawNow();
        const info = _capture.info;
        return { id: fid, t: _capture.t, duration: info ? FX[fid].dur(info) : null,
            drawn: _capture.drawn ?? 0, links: info ? info.links.length : 0 };
    },
    release() { _capture = null; _redrawNow(); return true; },
    preview(id) { _capture = null; const ok = _triggerFx(id ? _pickFx(id) : _pickFx(_fxCache === "off" ? E.DEFAULT_FX : _fxCache)); _sched.kick(); return ok; },
    state: () => ({ style: _styleCache, fx: _fxCache, playing: _fx?.id ?? null, capture: _capture ? { id: _capture.id, t: _capture.t } : null }),
});
function _drawDefaultShaped(canvas, ctx, a, b, link, color, shape) {
    const effColor = _safeColor(color) || _typeColor(link?.type || "");
    ctx.save();
    ctx.strokeStyle = effColor;
    ctx.lineWidth = canvas.connections_width || 3;
    ctx.lineJoin = "round"; ctx.lineCap = "round";
    ctx.beginPath();
    if (shape === "angular" || shape === "diag45") {
        const pts = _shapeWaypoints(a, b, shape);
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    } else {
        const [c1, c2] = _bezierPoints(a, b);
        ctx.moveTo(a[0], a[1]);
        ctx.bezierCurveTo(c1[0], c1[1], c2[0], c2[1], b[0], b[1]);
    }
    ctx.stroke();
    ctx.restore();
    if (link) {
        const mid = _bezierAt(0.5, a, ..._bezierPoints(a, b), b);
        if (!link._pos) link._pos = new Float32Array(2);
        link._pos[0] = mid[0]; link._pos[1] = mid[1];
        drawCentreMarker(ctx, mid[0], mid[1], effColor);
    }
    return effColor;
}

let _reported = false;
let _moving = false;
const LITE_SCALE = 0.45;    // below this zoom every look draws its LITE pass (one batched stroke)
const _liteBatch = new Map();
let _liteWhileMoving = false;   // "colour|width" -> { col, w, path: Path2D } for this frame        // canvas pan / item drag in progress: looks drop to their 2-pass LOD
function _canvasMoving(cv) {
    const s = cv.state;
    // names verified in the installed frontend bundle (comfyui_frontend_package 1.59.6):
    // `dragging_canvas` getter -> state.draggingCanvas, state.draggingItems, resizing_node.
    return !!(cv.dragging_canvas || cv.resizing_node
        || (s && (s.draggingCanvas || s.draggingItems)));
}
function _installRenderPatch() {
    if (!window.LGraphCanvas || typeof LGraphCanvas.prototype.renderLink !== "function") return;
    getRuntime().safePatch(LGraphCanvas.prototype, "renderLink", (orig) => function (ctx, a, b, link, skip_border, flow, color, start_dir, end_dir, options) {
        const callOrig = () => orig.call(this, ctx, a, b, link, skip_border, flow, color, start_dir, end_dir, options);
        // `options` is an OBJECT in current ComfyUI; DISABLED links render natively (dashed).
        if (options && typeof options === "object" && options.disabled) return callOrig();
        const rec = _fxRecording && link && _frame.length < 400
            ? { id: link.id, originId: link.origin_id, targetId: link.target_id, a: [a[0], a[1]], b: [b[0], b[1]], color: null }
            : null;
        if (rec) _frame.push(rec);
        const style = _styleCache;
        if (style === "default" || !LOOKS[style]) {
            const sh = _currentShape();
            if (sh === "spline" || (sh === "auto" && !_alignedStraight(a, b))) {
                const r = callOrig();
                if (rec) rec.color = _safeColor(color) || _typeColor(link?.type || "");
                return r;
            }
            try { const c = _drawDefaultShaped(this, ctx, a, b, link, color, sh); if (rec) rec.color = c; return; }
            catch (_) { return callOrig(); }
        }
        try {
            const effColor = _safeColor(color) || _typeColor(link?.type || "");
            if (rec) rec.color = effColor;
            const scale = this.ds?.scale || 1;
            if (_moving || scale < LITE_SCALE) {
                // LITE: one stroke per wire, batched per [colour, width] into one Path2D per frame
                const g = _geom(scale, a, b, link, true);
                const st = { color: effColor, pack: _PACK_STYLES.has(style) ? _packAccent(this, link) : null };
                if (g.trace.path) {
                    const [col, w] = liteSpec(style, st, scale);
                    const key = col + "|" + w;
                    let bp = _liteBatch.get(key);
                    if (!bp) { bp = { col, w, path: new Path2D() }; _liteBatch.set(key, bp); }
                    bp.path.addPath(g.trace.path);
                } else drawLite(ctx, style, g, st);
                if (link) { const mid = g.mid(); if (!link._pos) link._pos = new Float32Array(2);
                    link._pos[0] = mid[0]; link._pos[1] = mid[1]; }
                return;
            }
            const ovr = this.over_link_center;
            const hover = !!(link && ovr && (ovr === link || (ovr.id !== undefined && ovr.id === link.id)));
            const hl = this.highlighted_links;
            const selected = !!(link && hl && (hl instanceof Set ? hl.has(link.id) : hl[link.id]));
            const anim = !_moving && _sched.motionAllowed()
                && (_linkLive(link) || (hover && _sched.hoverLive(link.id)) || (selected && _sched.selectionLive()));
            const g = _geom(scale, a, b, link, false);
            const st = { color: effColor, pack: null, anim, hover, selected, t: performance.now(), pool: anim ? _pool : null };
            if (_PACK_STYLES.has(style)) st.pack = _packAccent(this, link);
            ctx.save(); ctx.lineCap = "round"; ctx.lineJoin = "round";
            LOOKS[style](ctx, g, st);
            if (selected) drawSelectedThread(ctx, g);
            ctx.restore();
            // link._pos = the native link-marker hit-test point (link menu keeps working on every style)
            if (link) {
                const mid = g.mid();
                if (!link._pos) link._pos = new Float32Array(2);
                link._pos[0] = mid[0]; link._pos[1] = mid[1];
                if (hover || selected) drawCentreMarker(ctx, mid[0], mid[1], effColor);
            }
        } catch (e) {
            if (!_reported) { _reported = true; __c2cReport("c2c_noodle_styles.render", e); }
            return callOrig();
        }
    }, { id: "noodlestyles.renderLink" });

    // once per frame: scheduler notes, particle step, FX + particles on top of the links
    let lastStep = performance.now();
    getRuntime().safePatch(LGraphCanvas.prototype, "drawConnections", (orig) => function (ctx) {
        const now = performance.now();
        _moving = _canvasMoving(this);
        if (_styleCache !== "default") {
            _sched.noteHover(this.over_link_center?.id ?? null);
            const hl = this.highlighted_links;
            let key = "";
            if (hl) key = hl instanceof Set ? [...hl].join(",") : Object.keys(hl).join(",");
            _sched.noteSelection(key);
        }
        _pool.step(now - lastStep); lastStep = now;
        _frame.length = 0;
        _fxRecording = !!_capture || (!!_fx && _sched.fxActive(now));
        _liteBatch.clear();
        const r = orig.apply(this, arguments);
        if (_liteBatch.size && _moving) _liteWhileMoving = true;
        if (_liteBatch.size) {
            ctx.save(); ctx.lineCap = "round"; ctx.lineJoin = "round";
            for (const bp of _liteBatch.values()) { ctx.strokeStyle = bp.col; ctx.lineWidth = bp.w; ctx.stroke(bp.path); }
            ctx.restore(); _liteBatch.clear();
        }
        try {
            // the FX itself draws on the FRONT canvas, above the nodes (_installFrontFx); here only
            // the particles of the looks, which belong to the wires
            if (_pool.count()) _pool.draw(ctx, PARTICLE_PALETTE);
            _installFrontFx(this);
        } catch (e) {
            if (!_reported) { _reported = true; __c2cReport("c2c_noodle_styles.fx", e); }
        }
        return r;
    }, { id: "noodlestyles.drawConnections" });
}
// Completion FX run ABOVE the nodes: drawn from the canvas' onDrawForeground (front canvas, graph
// transform applied, after nodes - frontend draw order verified in the 1.59.6 bundle). The links
// it follows are recorded by renderLink on the back canvas earlier in the same draw().
// Any onDrawForeground set by core or another extension is chained, never replaced. When one of them chains on top of
// us we are still called through it, so we stay where we are: going back on top used to forget the hooks below us and
// silenced them (L9.509: the align guides and core's selection border were gone after every page load).
const _fronts = new WeakMap();   // canvas -> { hook, via: outermost hook that reached ours, doubt }
function _makeFrontHook(cv, st, prev) {
  return function hook(ctx, visibleArea) {
    try { prev?.call(this, ctx, visibleArea); } catch (e) { __c2cReport("c2c_noodle_styles.front.prev", e); }
    if (st.hook !== hook) return;   // an older link of ours: pass-through only
    st.via = cv.onDrawForeground;
    // the last back-canvas frame was drawn LITE while moving: once the move ends, ask for ONE
    // back redraw so the full look returns (no loop - only on the moving -> still edge)
    if (_liteWhileMoving && !_canvasMoving(cv)) {
        _liteWhileMoving = false;
        try { RT.requestRedraw({ bg: true }); } catch (_) { cv.setDirty?.(true, true); }
    }
    try { if (_capture || (_fx && _sched.fxActive())) _drawFx(ctx, cv); }
    catch (e) { if (!_reported) { _reported = true; __c2cReport("c2c_noodle_styles.fx", e); } }
  };
}
function _installFrontFx(cv) {
    if (!cv) return;
    const cur = cv.onDrawForeground;
    let st = _fronts.get(cv);
    if (!st) _fronts.set(cv, st = { hook: null, via: null, doubt: null });
    else if (cur === st.hook || cur === st.via) return;
    else if (cur !== st.doubt) { st.doubt = cur; return; }   // new on top: one frame to see if it calls us
    st.doubt = null;
    cv.onDrawForeground = st.hook = _makeFrontHook(cv, st, typeof cur === "function" ? cur : null);
}
const _PACK_STYLES = new Set(["nightcall-pack", "crimson-neon", "type-gradient"]);

function _pick(label, cur, id, onPick) {
    return { content: `${id === cur ? "✓ " : "  "}${label}`, callback: () => onPick(id) };
}
function _canvasMenuItems(canvas) {
    const cvs = canvas || app.canvas;
    const cur = _currentStyle();
    const setStyle = (s) => {
        _styleCache = s;
        try { app.ui.settings.setSettingValue(SETTING_ID, s); } catch (__c2cErr) { __c2cReport("c2c_noodle_styles", __c2cErr); }
        cvs?.setDirty?.(true, true);
    };
    const styleMenu = [_pick("default (ComfyUI)", cur, "default", setStyle)];
    for (const [fam, ids] of Object.entries(E.STYLE_FAMILIES)) {
        styleMenu.push({ content: `${ids.includes(cur) ? "● " : "  "}${fam}`, has_submenu: true,
            submenu: { options: ids.map((s) => _pick(s, cur, s, setStyle)) } });
    }
    const curFx = _fxCache;
    const setFx = (f) => {
        _fxCache = f;
        try { app.ui.settings.setSettingValue(FX_SETTING_ID, f); } catch (__c2cErr) { __c2cReport("c2c_noodle_styles.fx", __c2cErr); }
        if (f !== "off") _triggerFx(f);
    };
    const curShape = _currentShape();
    return [
        null,
        { content: "🍝 Noodle Style", has_submenu: true, submenu: { options: styleMenu } },
        { content: "✨ Completion FX", has_submenu: true, submenu: { options: E.FX_IDS.map((f) => _pick(f, curFx, f, setFx)) } },
        ...(window.__C2C_FX?.menu ? [window.__C2C_FX.menu()] : []),
        {
            content: "〰 Pipe Shape",
            has_submenu: true,
            submenu: {
                options: SHAPES.map(sh => ({
                    content: `${sh === curShape ? "✓ " : "  "}${sh}`,
                    callback: () => {
                        _shapeCache = sh;
                        try { app.ui.settings.setSettingValue(SHAPE_SETTING_ID, sh); } catch (__c2cErr) { __c2cReport("c2c_noodle_styles.shape", __c2cErr); }
                        cvs?.setDirty?.(true, true);
                    },
                })),
            },
        },
        { content: "— also configurable in Settings → mec.noodle.style", disabled: true },
    ];
}

function _mergeCanvasMenuItems(opts, canvas) {
    opts.push(..._canvasMenuItems(canvas ?? this));
    return opts;
}

app.registerExtension({
    name: "C2C.NoodleStyles",
    settings: [
        {
            id: SETTING_ID,
            name: "Noodle style",
            tooltip:
                "Custom rendering for node links. `nightcall-clean` (default) is a crisp upgrade of the built-in " +
                "wire; `nightcall-pack` colours each wire by its source pack; `default` keeps ComfyUI's own. " +
                "Wires are static at rest and only move while running, hovered or just selected. " +
                "Also in the canvas right-click menu (🍝 Noodle Style).",
            type: "combo",
            options: STYLES,
            defaultValue: E.NEW_DEFAULT_STYLE,
            onChange: (v) => { _styleCache = E.migrateStyle(v) ?? E.NEW_DEFAULT_STYLE; },
        },
        {
            id: SHAPE_SETTING_ID,
            name: "Pipe shape",
            tooltip: "The PATH the wires take — independent of the visual style, any skin rides "
                   + "any shape. auto = dead straight when nodes are aligned, gentle curve when "
                   + "offset (Nuke-like). angular = 90° elbows, diag45 = Houdini diagonals, "
                   + "arc = circular bow, s-curve = deep ease.",
            type: "combo",
            options: SHAPES,
            defaultValue: "auto",
            onChange: (v) => { _shapeCache = (v === undefined || v === null) ? "auto" : v; try { app.graph?.setDirtyCanvas(true, true); } catch (_) {} },
        },
        {
            id: FX_SETTING_ID,
            name: "Noodle completion FX",
            tooltip:
                "The finish effect on the wires that ran (a full-screen effect, when chosen, plays instead): signal-sweep (light wave), web-swing (comic " +
                "acrobat swinging node to node), plasma-clash, warp-jump, comic-burst, cyber-cascade, ember-flare, " +
                "arcade-chomp; random picks one of these; pacman, coin, ring, star, invader = a small rider on every wire. Off in the Lite performance tier and under reduced motion.",
            type: "combo",
            options: E.FX_IDS,
            defaultValue: E.DEFAULT_FX,
            onChange: (v) => { _fxCache = E.migrateFx(v) ?? E.DEFAULT_FX; },
        },
        {
            id: INTENSITY_SETTING_ID,
            name: "Noodle intensity",
            tooltip: "Glow strength and particle budget of the noodle looks and completion FX: subtle (0.6x glow, " +
                "half the particles), normal, cinematic (1.35x glow, 1.5x particles).",
            type: "combo",
            options: Object.keys(E.INTENSITY),
            defaultValue: "normal",
            onChange: (v) => { E.setIntensity(v); try { app.graph?.setDirtyCanvas(true, true); } catch (_) {} },
        },
        {
            id: REDUCED_SETTING_ID,
            name: "Noodle motion",
            tooltip: "system = follow the operating system's reduce-motion setting; on = never animate wires or " +
                "play completion FX; off = animate even when the system asks for reduced motion.",
            type: "combo",
            options: ["system", "on", "off"],
            defaultValue: "system",
            onChange: (v) => { _reducedMode = ["system", "on", "off"].includes(v) ? v : "system"; _applyReduced(); },
        },
    ],
    getCanvasMenuItems(canvas) {
        return _canvasMenuItems(canvas);
    },
    async setup() {
        _migrateSavedSettings();
        _refreshStyleCache();
        _refreshShapeCache();
        _refreshFxCache();
        try { E.setIntensity(app.ui.settings.getSettingValue(INTENSITY_SETTING_ID)); } catch (_) { E.setIntensity("normal"); }
        try { const v = app.ui.settings.getSettingValue(REDUCED_SETTING_ID); _reducedMode = ["system", "on", "off"].includes(v) ? v : "system"; }
        catch (_) { _reducedMode = "system"; }
        try {
            const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
            if (mq) { _systemReduced = !!mq.matches; mq.addEventListener?.("change", (e) => { _systemReduced = !!e.matches; _applyReduced(); }); }
        } catch (_) { _systemReduced = false; }
        _applyReduced();
        try {
            setSpriteFactory((w, h) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; });
        } catch (_) { setSpriteFactory(null); }
        window.__c2cNoodleFX = CAPTURE_API;
        try {
            api.addEventListener("execution_start", () => { _executed.clear(); _execNode = null; });
            api.addEventListener("executing", (e) => {
                const d = e?.detail;
                const id = d && typeof d === "object" ? d.node ?? d.display_node : d;
                _execNode = id === null || id === undefined ? null : _tail(id);
                if (_execNode) _executed.add(_execNode);
            });
            api.addEventListener("execution_success", () => {
                _execNode = null;
                // a chosen full-screen scene (c2c_completion_fx.js) plays instead of the wires, never on top of them
                try { if (!window.__C2C_FX?.sceneActive?.()) _triggerFx(); } catch (_) {}
            });
            for (const ev of ["execution_error", "execution_interrupted"]) api.addEventListener(ev, () => { _execNode = null; });
        } catch (_) {}
        try { RT.runState.onRunState(() => _sched.kick()); } catch (_) {}
        try { document.addEventListener("visibilitychange", () => _sched.kick()); } catch (_) {}
        const tryInstall = () => {
            if (window.LGraphCanvas) {
                _installRenderPatch();
                _installFrontFx(app.canvas);
                legacyCanvasMenu("noodle_styles", _mergeCanvasMenuItems);
            } else {
                setTimeout(tryInstall, 100);
            }
        };
        tryInstall();
    },
});

// Expose to other modules (e.g. universal_reroute.js menu mirror) and to live checks.
export const NOODLE_STYLES = STYLES;
export const NOODLE_SETTING_ID = SETTING_ID;
export const NOODLE_SCHEDULER = _sched;
