// c2c_size_panel.js - visual panel for Size (C2C) / AspectPresetMEC (L9.282 UI pass, 2026-11-30).
//
// What the plain widget list could not show: the SHAPE you picked, the exact size the node will output and how many
// megapixels that is. The panel adds, under the existing widgets (which stay the source of truth and are what saves):
//   - ratio chips: one click sets `preset`;
//   - a live preview: the output rectangle to scale with "W x H . N.NN MP . ratio";
//   - size chips: common long edges for the current ratio; one click sets `base`.
// The size is computed here with the SAME rules as nodes/helpers/helpers.py AspectPresetMEC.pick (Python-style
// round-half-even, _snap down/up/nearest, Wan presets returned native, overscan, model_profile multiple), so the
// preview is the run result - tests/test_size_panel_mirror.mjs checks the mirror against the Python table.
// serialize=false: the panel saves nothing of its own; saved workflows are unchanged. Works in both renderers.
import { app } from "../../scripts/app.js";

const NODE = "AspectPresetMEC";
const CUSTOM = "Custom (width x height)";
export const PRESETS = {
    "1:1 square": [1, 1], "16:9 landscape": [16, 9], "9:16 portrait": [9, 16], "4:3 landscape": [4, 3],
    "3:4 portrait": [3, 4], "21:9 ultrawide": [21, 9], "2.39:1 cinema": [2.39, 1],
    "Wan 480p land": [832, 480], "Wan 480p port": [480, 832], "Wan 720p land": [1280, 720], "Wan 720p port": [720, 1280],
};
export const MODEL_MULTIPLE = {
    "SD 1.5 / SDXL (x64)": 64, "SD3 / Flux / Qwen Image (x16)": 16,
    "Wan 2.1 / 2.2, HunyuanVideo (x16)": 16, "LTX-Video (x32)": 32,
};
const LONG_EDGES = [512, 768, 1024, 1280, 1536, 2048];
const PANEL_H = 214;

/** Python's round(): half to even. */
export function pyRound(x) {
    const f = Math.floor(x), d = x - f;
    if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
    return Math.round(x);
}
export function snap(v, m, direction) {
    if (direction === "down") return Math.max(m, Math.floor(v / m) * m);
    if (direction === "up") return Math.max(m, Math.ceil(v / m) * m);
    return Math.max(m, pyRound(v / m) * m);
}

/** Mirror of AspectPresetMEC.pick for the preset / Custom paths. Returns {w, h} or {note} when it cannot know. */
export function computeSize(v) {
    if (String(v.profile || "").trim()) return { note: `profile "${String(v.profile).trim()}" - size on run` };
    const profM = MODEL_MULTIPLE[v.model_profile] || 0;
    const m = profM || Math.max(1, v.multiple | 0);
    const over = 1 + Math.max(0, Number(v.overscan_pct) || 0) / 100;
    const dir = v.direction || "down";
    let w, h;
    if (v.preset === CUSTOM) { w = v.width | 0; h = v.height | 0; }
    else if (PRESETS[v.preset]) {
        const [wr, hr] = PRESETS[v.preset];
        if (v.preset.startsWith("Wan")) {
            if (over === 1) return { w: wr, h: hr };
            const wm = profM || 16;
            return { w: snap(pyRound(wr * over), wm, dir), h: snap(pyRound(hr * over), wm, dir) };
        }
        const base = v.base | 0;
        if (wr >= hr) { w = base; h = pyRound(base * hr / wr); } else { h = base; w = pyRound(base * wr / hr); }
    } else return { note: "unknown preset" };
    if (over !== 1) { w = pyRound(w * over); h = pyRound(h * over); }
    return { w: snap(w, m, dir), h: snap(h, m, dir) };
}

function gcd(a, b) { while (b) [a, b] = [b, a % b]; return a; }
function ratioLabel(w, h) {
    const g = gcd(w, h) || 1, a = w / g, b = h / g;
    return a <= 50 && b <= 50 ? `${a}:${b}` : `${(w / h).toFixed(2)}:1`;
}

const CSS = `
.c2c-size{box-sizing:border-box;display:flex;flex-direction:column;gap:6px;padding:4px 2px;
  font:11px system-ui,sans-serif;color:var(--c2c-fg,#d8dcf0)}
.c2c-size__chips{display:flex;flex-wrap:wrap;gap:4px}
.c2c-size__chip{all:unset;cursor:pointer;padding:3px 7px;border-radius:6px;font:600 10px system-ui,sans-serif;
  background:var(--c2c-bg3,#0f1430);border:1px solid var(--c2c-border,#26305a);color:var(--c2c-fg,#d8dcf0)}
.c2c-size__chip:hover{border-color:var(--c2c-accent,#92c6fa)}
.c2c-size__chip[aria-pressed="true"]{border-color:var(--c2c-accent,#92c6fa);color:var(--c2c-accent,#92c6fa);
  background:color-mix(in srgb,var(--c2c-accent,#92c6fa) 14%,transparent)}
.c2c-size__chip:focus-visible{outline:2px solid var(--c2c-accent,#92c6fa);outline-offset:1px}
.c2c-size__stage{position:relative;height:96px;border-radius:8px;overflow:hidden;
  background:var(--c2c-bg2,#080b17);border:1px solid var(--c2c-border,#26305a)}
.c2c-size__rect{position:absolute;border:1.5px solid var(--c2c-accent,#92c6fa);border-radius:2px;
  background:color-mix(in srgb,var(--c2c-accent,#92c6fa) 10%,transparent)}
.c2c-size__read{position:absolute;left:8px;top:6px;font:700 12px ui-monospace,monospace}
.c2c-size__mp{position:absolute;right:8px;top:6px;font:600 11px ui-monospace,monospace;opacity:.85}
.c2c-size__label{font:600 9px system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;opacity:.6}
`;
function ensureCss() {
    if (document.getElementById("c2c-size-css")) return;
    const s = document.createElement("style"); s.id = "c2c-size-css"; s.textContent = CSS; document.head.appendChild(s);
}

function values(node) {
    const v = {};
    for (const w of node.widgets || []) v[w.name] = w.value;
    return v;
}
function setWidget(node, name, value) {
    const w = node.widgets?.find((x) => x.name === name);
    if (!w || w.value === value) return;
    w.value = value;
    try { w.callback?.(value, app.canvas, node); } catch { /* */ }
    node.setDirtyCanvas?.(true, true);
}

function chip(text, title, onClick) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "c2c-size__chip"; b.textContent = text; b.title = title;
    b.addEventListener("click", (e) => { e.stopPropagation(); onClick(); });
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    return b;
}

function attach(node) {
    if (node.__c2cSize) return;
    ensureCss();
    const root = document.createElement("div");
    root.className = "c2c-size";

    const ratioRow = document.createElement("div"); ratioRow.className = "c2c-size__chips";
    const ratioChips = {};
    for (const name of [...Object.keys(PRESETS), CUSTOM]) {
        const short = name === CUSTOM ? "Custom" : name.replace(/ (landscape|portrait|square|ultrawide|cinema)$/, "")
            .replace(" land", " L").replace(" port", " P");
        ratioChips[name] = chip(short, name, () => setWidget(node, "preset", name));
        ratioRow.appendChild(ratioChips[name]);
    }

    const stage = document.createElement("div"); stage.className = "c2c-size__stage";
    const rect = document.createElement("div"); rect.className = "c2c-size__rect";
    const read = document.createElement("div"); read.className = "c2c-size__read";
    const mp = document.createElement("div"); mp.className = "c2c-size__mp";
    stage.append(rect, read, mp);

    const sizeLabel = document.createElement("div"); sizeLabel.className = "c2c-size__label";
    const sizeRow = document.createElement("div"); sizeRow.className = "c2c-size__chips";
    const sizeChips = {};
    for (const e of LONG_EDGES) {
        sizeChips[e] = chip(String(e), `Long edge ${e} px`, () => setWidget(node, "base", e));
        sizeRow.appendChild(sizeChips[e]);
    }
    root.append(ratioRow, stage, sizeLabel, sizeRow);

    let raf = 0;
    const paint = () => {
        raf = 0;
        const v = values(node);
        for (const [n, el] of Object.entries(ratioChips)) el.setAttribute("aria-pressed", String(n === v.preset));
        const wan = String(v.preset || "").startsWith("Wan");
        const baseUsed = !wan && v.preset !== CUSTOM && !String(v.profile || "").trim();
        sizeRow.style.opacity = baseUsed ? "" : ".4";
        sizeLabel.textContent = baseUsed ? "Long edge" : (wan ? "Long edge (Wan presets are native sizes)" :
            "Long edge (not used by this preset)");
        for (const [e, el] of Object.entries(sizeChips)) el.setAttribute("aria-pressed", String(baseUsed && +e === (v.base | 0)));
        const r = computeSize(v);
        if (r.note) { read.textContent = r.note; mp.textContent = ""; rect.style.display = "none"; return; }
        rect.style.display = "";
        read.textContent = `${r.w} × ${r.h}`;
        mp.textContent = `${(r.w * r.h / 1e6).toFixed(2)} MP · ${ratioLabel(r.w, r.h)}`;
        const sw = stage.clientWidth || 260, sh = stage.clientHeight || 96, pad = 22;
        const k = Math.min((sw - 2 * pad) / r.w, (sh - pad - 8) / r.h);
        const rw = Math.max(6, r.w * k), rh = Math.max(6, r.h * k);
        Object.assign(rect.style, { width: `${rw}px`, height: `${rh}px`,
            left: `${(sw - rw) / 2}px`, top: `${pad + (sh - pad - 8 - rh) / 2}px` });
    };
    const invalidate = () => { if (!raf) raf = requestAnimationFrame(paint); };

    const widget = node.addDOMWidget("c2c_size_panel", "div", root, {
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
    ro?.observe(stage);
    const prevRemoved = node.onRemoved;
    node.onRemoved = function () {
        try { ro?.disconnect(); } catch (_) { /* already gone */ }
        if (raf) { cancelAnimationFrame(raf); raf = 0; }
        return prevRemoved?.apply(this, arguments);
    };
    node.__c2cSize = { invalidate };
    invalidate();
}

app.registerExtension({
    name: "C2C.SizePanel",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            try { attach(this); } catch (e) { console.warn("[C2C.SizePanel]", e); }
            return r;
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = configure?.apply(this, arguments);
            this.__c2cSize?.invalidate();
            return r;
        };
    },
});
