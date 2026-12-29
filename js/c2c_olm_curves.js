/**
 * Interactive Lone-Wolf Curve Editor Widget for OlmCurveEditorC2C ("Curve Editor Pro (Olm/C2C)").
 * Multi-channel (Master / R / G / B) monotonic Fritsch-Carlson cubic Hermite spline editor.
 * Click to add point, drag to sculpt, right-click / Alt+click to delete point.
 */
import { app } from "../../scripts/app.js";

const NODE_TYPE = "OlmCurveEditorC2C";
const CHANNELS = [
    { id: "master", label: "Master", color: "rgb(196, 155, 255)" },
    { id: "red",    label: "R",      color: "rgb(255, 75, 107)" },
    { id: "green",  label: "G",      color: "rgb(77, 227, 130)" },
    { id: "blue",   label: "B",      color: "rgb(91, 155, 255)" },
];
const DEFAULT_DATA = () => ({
    master: [[0, 0], [1, 1]],
    red:    [[0, 0], [1, 1]],
    green:  [[0, 0], [1, 1]],
    blue:   [[0, 0], [1, 1]],
});

function evalMonotonicSpline(points, xs) {
    const clean = [...points]
        .filter((p) => Array.isArray(p) && p.length >= 2)
        .map(([x, y]) => [Math.max(0, Math.min(1, Number(x) || 0)), Math.max(0, Math.min(1, Number(y) || 0))])
        .sort((a, b) => a[0] - b[0]);
    if (clean.length < 2) return xs.map((x) => x);
    const n = clean.length;
    const dx = [], dy = [], d = [];
    for (let i = 0; i < n - 1; i++) {
        dx.push(Math.max(1e-6, clean[i + 1][0] - clean[i][0]));
        dy.push(clean[i + 1][1] - clean[i][1]);
        d.push(dy[i] / dx[i]);
    }
    const m = new Array(n).fill(0);
    m[0] = d[0];
    m[n - 1] = d[n - 1];
    for (let i = 1; i < n - 1; i++) {
        m[i] = d[i - 1] * d[i] <= 0 ? 0 : 0.5 * (d[i - 1] + d[i]);
    }
    for (let i = 0; i < n - 1; i++) {
        if (Math.abs(d[i]) < 1e-6) { m[i] = 0; m[i + 1] = 0; continue; }
        const a = m[i] / d[i], b = m[i + 1] / d[i];
        const s = a * a + b * b;
        if (s > 9) { const tau = 3 / Math.sqrt(s); m[i] = tau * a * d[i]; m[i + 1] = tau * b * d[i]; }
    }
    return xs.map((x) => {
        if (x <= clean[0][0]) return clean[0][1];
        if (x >= clean[n - 1][0]) return clean[n - 1][1];
        let i = 0;
        while (i < n - 2 && clean[i + 1][0] < x) i++;
        const h = dx[i];
        const t = Math.max(0, Math.min(1, (x - clean[i][0]) / h));
        const t2 = t * t, t3 = t2 * t;
        const y = (2 * t3 - 3 * t2 + 1) * clean[i][1]
            + (t3 - 2 * t2 + t) * h * m[i]
            + (-2 * t3 + 3 * t2) * clean[i + 1][1]
            + (t3 - t2) * h * m[i + 1];
        return Math.max(0, Math.min(1, y));
    });
}

function attachCurveEditor(node) {
    if (node.__c2cOlmCurveAttached) return;
    node.__c2cOlmCurveAttached = true;

    const jsonW = node.widgets?.find((w) => w.name === "curves_json");
    const presetW = node.widgets?.find((w) => w.name === "preset");
    if (!jsonW) return;

    let activeCh = "master";
    let dragIdx = -1;

    const readData = () => {
        try {
            const parsed = JSON.parse(jsonW.value || "{}");
            const base = DEFAULT_DATA();
            for (const c of CHANNELS) {
                if (Array.isArray(parsed[c.id]) && parsed[c.id].length >= 2) base[c.id] = parsed[c.id];
            }
            return base;
        } catch (_e) { return DEFAULT_DATA(); }
    };
    const writeData = (data) => {
        jsonW.value = JSON.stringify(data);
        jsonW.callback?.(jsonW.value);
        if (presetW && presetW.value !== "Custom (from curve widget)") {
            presetW.value = "Custom (from curve widget)";
            presetW.callback?.(presetW.value);
        }
        node.setDirtyCanvas?.(true, true);
    };

    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:6px;border-radius:7px;"
        + "background:var(--cu-sunken);border:1px solid var(--cu-edge);box-sizing:border-box;width:100%;user-select:none;";

    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;align-items:center;gap:4px;flex-wrap:nowrap;";

    const chBtns = new Map();
    for (const c of CHANNELS) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = c.label;
        b.style.cssText = "border:1px solid var(--cu-edge);border-radius:4px;padding:2px 7px;font:600 11px ui-monospace,monospace;"
            + "cursor:pointer;background:var(--cu-raised);color:var(--cu-ink-soft);";
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => { e.stopPropagation(); activeCh = c.id; syncBar(); draw(); });
        bar.append(b);
        chBtns.set(c.id, b);
    }

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.textContent = "Reset";
    resetBtn.title = "Reset active channel (Shift+Click resets all channels)";
    resetBtn.style.cssText = "margin-left:auto;border:1px solid var(--cu-edge);border-radius:4px;padding:2px 7px;"
        + "font:600 11px ui-monospace,monospace;cursor:pointer;background:var(--cu-raised);color:var(--cu-ink-soft);";
    resetBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    resetBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const data = e.shiftKey ? DEFAULT_DATA() : readData();
        if (!e.shiftKey) data[activeCh] = [[0, 0], [1, 1]];
        writeData(data);
        draw();
    });
    bar.append(resetBtn);

    const canvas = document.createElement("canvas");
    canvas.width = 280;
    canvas.height = 180;
    canvas.style.cssText = "width:100%;height:180px;display:block;border-radius:5px;background:var(--cu-ground);"
        + "border:1px solid var(--cu-edge);cursor:crosshair;";

    const hint = document.createElement("div");
    hint.textContent = "Click: add · Drag: sculpt · Right-click: remove";
    hint.style.cssText = "font:11px ui-monospace,monospace;color:var(--cu-ink-dim);text-align:center;";

    wrap.append(bar, canvas, hint);

    const syncBar = () => {
        for (const c of CHANNELS) {
            const b = chBtns.get(c.id);
            const on = c.id === activeCh;
            b.style.borderColor = on ? c.color : "var(--cu-edge)";
            b.style.background = on ? `color-mix(in srgb, ${c.color} 16%, transparent)` : "var(--cu-raised)";
            b.style.color = on ? "var(--cu-on-accent)" : "var(--cu-ink-soft)";
        }
    };

    const draw = () => {
        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(180, Math.round(canvas.clientWidth || 280));
        const ch = 180;
        if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
            canvas.width = Math.round(cw * dpr);
            canvas.height = Math.round(ch * dpr);
        }
        const g = canvas.getContext("2d");
        g.save();
        g.scale(dpr, dpr);
        g.fillStyle = "rgb(7, 7, 13)";
        g.fillRect(0, 0, cw, ch);

        const pad = 10;
        const iw = cw - pad * 2, ih = ch - pad * 2;
        const toX = (u) => pad + u * iw;
        const toY = (v) => pad + (1 - v) * ih;

        // 4x4 grid + diagonal
        g.strokeStyle = "rgba(140,145,190,0.14)";
        g.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const f = i / 4;
            g.beginPath(); g.moveTo(toX(f), pad); g.lineTo(toX(f), pad + ih); g.stroke();
            g.beginPath(); g.moveTo(pad, toY(f)); g.lineTo(pad + iw, toY(f)); g.stroke();
        }
        g.setLineDash([4, 4]);
        g.strokeStyle = "rgba(180,185,225,0.22)";
        g.beginPath(); g.moveTo(toX(0), toY(0)); g.lineTo(toX(1), toY(1)); g.stroke();
        g.setLineDash([]);

        const data = readData();
        const xs = Array.from({ length: 129 }, (_, i) => i / 128);

        // Draw inactive channels faint first, active channel on top
        const order = [...CHANNELS.filter((c) => c.id !== activeCh), CHANNELS.find((c) => c.id === activeCh)];
        for (const c of order) {
            const pts = data[c.id];
            const ys = evalMonotonicSpline(pts, xs);
            const isAct = c.id === activeCh;
            g.strokeStyle = c.color;
            g.globalAlpha = isAct ? 1.0 : 0.28;
            g.lineWidth = isAct ? 2.2 : 1.2;
            g.beginPath();
            for (let i = 0; i < xs.length; i++) {
                const px = toX(xs[i]), py = toY(ys[i]);
                if (i === 0) g.moveTo(px, py); else g.lineTo(px, py);
            }
            g.stroke();

            if (isAct) {
                for (let i = 0; i < pts.length; i++) {
                    const px = toX(pts[i][0]), py = toY(pts[i][1]);
                    g.fillStyle = i === dragIdx ? "rgb(255, 255, 255)" : "rgb(11, 11, 19)";
                    g.strokeStyle = c.color;
                    g.lineWidth = 2;
                    g.beginPath();
                    g.arc(px, py, i === dragIdx ? 5.5 : 4.5, 0, Math.PI * 2);
                    g.fill();
                    g.stroke();
                }
            }
        }
        g.restore();
    };

    const uvFromEvent = (e) => {
        const r = canvas.getBoundingClientRect();
        const pad = 10;
        const u = (e.clientX - r.left - pad) / Math.max(1, r.width - pad * 2);
        const v = 1 - (e.clientY - r.top - pad) / Math.max(1, r.height - pad * 2);
        return [Math.max(0, Math.min(1, u)), Math.max(0, Math.min(1, v))];
    };

    const hitPoint = (pts, u, v) => {
        let best = -1, bestD = 0.055;
        for (let i = 0; i < pts.length; i++) {
            const d = Math.hypot(pts[i][0] - u, pts[i][1] - v);
            if (d < bestD) { bestD = d; best = i; }
        }
        return best;
    };

    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        const [u, v] = uvFromEvent(e);
        const data = readData();
        const pts = data[activeCh];
        const hit = hitPoint(pts, u, v);
        if (e.button === 2 || e.altKey) {
            if (hit > 0 && hit < pts.length - 1) {
                pts.splice(hit, 1);
                writeData(data);
                draw();
            }
            return;
        }
        if (hit >= 0) {
            dragIdx = hit;
        } else {
            pts.push([Number(u.toFixed(4)), Number(v.toFixed(4))]);
            pts.sort((a, b) => a[0] - b[0]);
            dragIdx = hitPoint(pts, u, v);
            writeData(data);
        }
        canvas.setPointerCapture?.(e.pointerId);
        draw();
    });
    canvas.addEventListener("pointermove", (e) => {
        if (dragIdx < 0) return;
        e.stopPropagation();
        const [u, v] = uvFromEvent(e);
        const data = readData();
        const pts = data[activeCh];
        if (dragIdx >= pts.length) { dragIdx = -1; return; }
        if (dragIdx === 0) {
            pts[0] = [0, Number(v.toFixed(4))];
        } else if (dragIdx === pts.length - 1) {
            pts[pts.length - 1] = [1, Number(v.toFixed(4))];
        } else {
            const minX = pts[dragIdx - 1][0] + 0.015;
            const maxX = pts[dragIdx + 1][0] - 0.015;
            pts[dragIdx] = [Number(Math.max(minX, Math.min(maxX, u)).toFixed(4)), Number(v.toFixed(4))];
        }
        writeData(data);
        draw();
    });
    const endDrag = () => { dragIdx = -1; draw(); };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    const w = node.addDOMWidget("c2c_olm_curves_ui", "div", wrap, { serialize: false, hideOnZoom: false });
    w.serialize = false;
    w.computeSize = (width) => [Math.max(260, width || 280), 232];
    syncBar();
    requestAnimationFrame(draw);
}

app.registerExtension({
    name: "C2C.OlmCurveEditor",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;
        const orig = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...a) {
            const r = orig?.apply(this, a);
            queueMicrotask(() => attachCurveEditor(this));
            return r;
        };
    },
});
