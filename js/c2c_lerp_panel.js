// c2c_lerp_panel.js - curve panel for Number Lerp (C2C) / NumberLerpMEC (L9.282 UI pass, 2026-11-30).
//
// The node's widgets say "curve: smoothstep, t 0.5" but not what that MEANS. The panel draws the curve the node
// evaluates (a -> b, or the keyframes), marks where it is evaluated now and shows the two outputs (float, int).
// Curve chips switch `curve` in one click. Same rules as nodes/helpers/helpers.py NumberLerpMEC.lerp and
// _helper_features.ease / eval_keyframes / wrap_time (Python % and round-half-even) - tests/test_lerp_panel_mirror.py
// checks the mirror against the Python. serialize=false: nothing is saved by the panel. Both renderers.
import { app } from "../../scripts/app.js";

const NODE = "NumberLerpMEC";
const CURVES = ["linear", "smoothstep", "cosine", "hold"];
const PANEL_H = 150;

export function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (Math.abs(d - 0.5) < 1e-12) return f % 2 === 0 ? f : f + 1;
    return Math.round(x);
}
const pyMod = (a, n) => ((a % n) + n) % n;                    // Python's % (sign of the divisor)

export function ease(t, curve) {
    if (curve === "smoothstep") return t * t * (3 - 2 * t);
    if (curve === "cosine") return (1 - Math.cos(t * Math.PI)) * 0.5;
    if (curve === "hold") return t < 1 ? 0 : 1;
    return t;
}
export function parseKeyframes(text) {
    const keys = [];
    for (const tok of String(text || "").split(/[,;\n]/).map((s) => s.trim()).filter(Boolean)) {
        const i = tok.indexOf(":");
        if (i < 0) throw new Error(`keyframe '${tok}' must be 'position:value'`);
        const a = Number(tok.slice(0, i)), b = Number(tok.slice(i + 1));
        if (!Number.isFinite(a) || !Number.isFinite(b) || tok.slice(0, i).trim() === "" || tok.slice(i + 1).trim() === "")
            throw new Error(`keyframe '${tok}' must hold two numbers`);
        keys.push([a, b]);
    }
    return keys.sort((x, y) => x[0] - y[0]);
}
export function wrapTime(pos, period, loop) {
    if (period <= 0 || loop === "clamp") return pos;
    if (loop === "loop") return pyMod(pos, period);
    const k = pyMod(pos, 2 * period);
    return k <= period ? k : 2 * period - k;
}
export function evalKeyframes(keys, pos, curve) {
    if (pos <= keys[0][0]) return keys[0][1];
    if (pos >= keys[keys.length - 1][0]) return keys[keys.length - 1][1];
    for (let i = 0; i + 1 < keys.length; i++) {
        const [p0, v0] = keys[i], [p1, v1] = keys[i + 1];
        if (p0 <= pos && pos < p1) return v0 + (v1 - v0) * ease((pos - p0) / (p1 - p0), curve);
    }
    return keys[keys.length - 1][1];
}

/** Mirror of NumberLerpMEC.lerp. Returns {value, int, pos, keys, domain:[lo,hi]} or {error}. */
export function evaluate(v) {
    try {
        const keys = String(v.keyframes || "").trim() ? parseKeyframes(v.keyframes) : null;
        if (keys && !keys.length) return { error: "no keyframes" };
        const mode = v.time_mode || "normalised t";
        let pos;
        if (mode === "normalised t") pos = Math.max(0, Math.min(1, Number(v.t)));
        else if (mode === "frame" || mode === "seconds") {
            let period = Number(v.duration) || 0;
            if (period <= 0 && keys) period = keys[keys.length - 1][0];
            if (period <= 0 && !keys) return { error: `${mode} mode without keyframes needs duration above 0` };
            pos = wrapTime(Number(v.time) || 0, period, v.loop || "clamp");
            if (!keys) pos = Math.max(0, Math.min(1, pos / period));
        } else return { error: `unknown time_mode ${mode}` };
        const a = Number(v.a), b = Number(v.b);
        const f = (p) => (keys ? evalKeyframes(keys, p, v.curve) : a + (b - a) * ease(p, v.curve));
        const value = f(pos);
        const domain = keys ? [Math.min(keys[0][0], pos), Math.max(keys[keys.length - 1][0], pos)] : [0, 1];
        return { value, int: pyRound(value), pos, keys, domain, f };
    } catch (e) { return { error: String(e.message || e) }; }
}

const CSS = `
.c2c-lerp{box-sizing:border-box;display:flex;flex-direction:column;gap:5px;padding:4px 2px;
  font:11px system-ui,sans-serif;color:var(--c2c-fg,#d8dcf0)}
.c2c-lerp__chips{display:flex;gap:4px}
.c2c-lerp__chip{all:unset;cursor:pointer;padding:3px 8px;border-radius:6px;font:600 10px system-ui,sans-serif;
  background:var(--c2c-bg3,#0f1430);border:1px solid var(--c2c-border,#26305a)}
.c2c-lerp__chip:hover{border-color:var(--c2c-accent,#92c6fa)}
.c2c-lerp__chip[aria-pressed="true"]{border-color:var(--c2c-accent,#92c6fa);color:var(--c2c-accent,#92c6fa);
  background:color-mix(in srgb,var(--c2c-accent,#92c6fa) 14%,transparent)}
.c2c-lerp__chip:focus-visible{outline:2px solid var(--c2c-accent,#92c6fa);outline-offset:1px}
.c2c-lerp__cv{display:block;width:100%;height:96px;border-radius:8px;
  background:var(--c2c-bg2,#080b17);border:1px solid var(--c2c-border,#26305a)}
.c2c-lerp__read{font:600 11px ui-monospace,monospace;display:flex;justify-content:space-between}
`;
function ensureCss() {
    if (document.getElementById("c2c-lerp-css")) return;
    const s = document.createElement("style"); s.id = "c2c-lerp-css"; s.textContent = CSS; document.head.appendChild(s);
}
// canvas fillStyle cannot read var(--x) (paints black): resolve through computed style first.
function cssVar(el, name, fallback) {
    const v = getComputedStyle(el).getPropertyValue(name).trim();
    return v || fallback;
}
const fmt = (x) => (Math.abs(x) >= 1000 ? x.toFixed(1) : x.toFixed(3));

function attach(node) {
    if (node.__c2cLerp) return;
    ensureCss();
    const root = document.createElement("div"); root.className = "c2c-lerp";
    const chips = document.createElement("div"); chips.className = "c2c-lerp__chips";
    const chipEls = {};
    for (const c of CURVES) {
        const b = document.createElement("button");
        b.type = "button"; b.className = "c2c-lerp__chip"; b.textContent = c; b.title = `curve: ${c}`;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            const w = node.widgets?.find((x) => x.name === "curve");
            if (w && w.value !== c) { w.value = c; try { w.callback?.(c, app.canvas, node); } catch { /* */ } }
            node.setDirtyCanvas?.(true, true);
        });
        chipEls[c] = b; chips.appendChild(b);
    }
    const cv = document.createElement("canvas"); cv.className = "c2c-lerp__cv";
    const read = document.createElement("div"); read.className = "c2c-lerp__read";
    root.append(chips, cv, read);

    let raf = 0;
    const paint = () => {
        raf = 0;
        const v = Object.fromEntries((node.widgets || []).map((w) => [w.name, w.value]));
        for (const [c, el] of Object.entries(chipEls)) el.setAttribute("aria-pressed", String(c === v.curve));
        const r = evaluate(v);
        const dpr = window.devicePixelRatio || 1;
        const W = cv.clientWidth || 260, H = cv.clientHeight || 96;
        cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
        const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
        if (r.error) { read.textContent = r.error; return; }
        const accent = cssVar(root, "--c2c-accent", "#92c6fa"), fg = cssVar(root, "--c2c-fg", "#d8dcf0");
        const [lo, hi] = r.domain, span = hi - lo || 1, N = 120, pad = 8;
        const ys = []; for (let i = 0; i <= N; i++) ys.push(r.f(lo + span * i / N));
        let ymin = Math.min(...ys, r.value), ymax = Math.max(...ys, r.value);
        if (ymax - ymin < 1e-9) { ymin -= 0.5; ymax += 0.5; }
        const X = (p) => pad + (W - 2 * pad) * (p - lo) / span;
        const Y = (y) => H - pad - (H - 2 * pad) * (y - ymin) / (ymax - ymin);
        g.strokeStyle = fg; g.globalAlpha = 0.15; g.beginPath(); g.moveTo(pad, H - pad); g.lineTo(W - pad, H - pad); g.stroke();
        g.globalAlpha = 1; g.strokeStyle = accent; g.lineWidth = 1.6; g.beginPath();
        ys.forEach((y, i) => { const x = X(lo + span * i / N); if (i) g.lineTo(x, Y(y)); else g.moveTo(x, Y(y)); });
        g.stroke();
        if (r.keys) { g.fillStyle = fg; for (const [p, y] of r.keys) { g.beginPath(); g.arc(X(p), Y(y), 2.5, 0, 7); g.fill(); } }
        g.strokeStyle = fg; g.globalAlpha = 0.5; g.setLineDash([3, 3]); g.beginPath();
        g.moveTo(X(r.pos), pad); g.lineTo(X(r.pos), H - pad); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        g.fillStyle = accent; g.beginPath(); g.arc(X(r.pos), Y(r.value), 4, 0, 7); g.fill();
        read.innerHTML = "";
        const l = document.createElement("span"); l.textContent = `at ${fmt(r.pos)}${r.keys ? " (keys)" : ""}`;
        const rt = document.createElement("span"); rt.textContent = `float ${fmt(r.value)} · int ${r.int}`;
        read.append(l, rt);
    };
    const invalidate = () => { if (!raf) raf = requestAnimationFrame(paint); };

    const widget = node.addDOMWidget("c2c_lerp_panel", "div", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => PANEL_H, getHeight: () => PANEL_H });
    widget.serialize = false;
    widget.computeSize = (width) => [width, PANEL_H];
    for (const w of node.widgets || []) {
        if (w === widget) continue;
        const prev = w.callback;
        w.callback = function (...a) { const r = prev?.apply(this, a); invalidate(); return r; };
    }
    // L9.462 (audit defect 8): keep the observer and disconnect it (and any pending frame) when the node goes.
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(invalidate) : null;
    ro?.observe(cv);
    const prevRemoved = node.onRemoved;
    node.onRemoved = function () {
        try { ro?.disconnect(); } catch (_) { /* already gone */ }
        if (raf) { cancelAnimationFrame(raf); raf = 0; }
        return prevRemoved?.apply(this, arguments);
    };
    node.__c2cLerp = { invalidate };
    invalidate();
}

app.registerExtension({
    name: "C2C.LerpPanel",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            try { attach(this); } catch (e) { console.warn("[C2C.LerpPanel]", e); }
            return r;
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = configure?.apply(this, arguments);
            this.__c2cLerp?.invalidate();
            return r;
        };
    },
});
