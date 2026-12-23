let __c2cLazyExtDef = null;
/**
 * c2c_studio_deck.js — Lone-Wolf Obsidian + Deep Violet Interactive Studio Deck
 * covering ALL remaining C2C / MEC / VFX / Olm / Pixaroma / Optical / Face / Mask nodes.
 *
 * Includes:
 *  - Live HTML5 Interactive Canvases:
 *      * OpticalLensDistortC2C (real-time barrel/pincushion + CA grid warp preview)
 *      * OpticalDefocusProC2C  (real-time anamorphic bokeh disc + draggable DoF focus plane)
 *      * FaceCropProC2C        (real-time framing aspect box + face oval + offset crosshair)
 *  - Full Interactive Prompt Library Manager:
 *      * PromptLibraryC2C      (searchable prompt list, + Add, Delete, Jump, Copy, Mode/Style pills)
 *  - Bespoke Tactile Studio Decks (segmented mode pills, 1-click VFX presets, toggles):
 *      * MaskCombineMEC, LatentMaskOpsC2C, VFXMergeProC2C, AlphaDespillEdgeProC2C
 *      * OlmImageAdjustC2C, OlmLUTProC2C, OlmHistogramScopeC2C
 *      * VFXCleanPlateProC2C, VFXBeautySkinPrepC2C, VFXElementReplacePrepC2C,
 *        VFXElementCompositeProC2C, VFXAnatomyAlignGuideC2C, VFXLookDevFinishC2C, FlowDiTProTunerC2C
 *      * ControlAOVC2C (live AOV pass matrix), PARDesqueezeMEC (anamorphic lens chips),
 *        ProPainterMEC, VideoStabilizerMEC, SegmentC2C, SectionalSplitMaskMEC, MECFaceFixer,
 *        FaceStitchProC2C
 *  - Universal Lone-Wolf Smart Pill Strip for any other C2C/MEC node without a custom DOM panel.
 *
 * License: Apache-2.0
 */

import { app } from "../../../scripts/app.js";
import { ensureStyles } from "../c2c_ui/theme.js";

const STYLE_ID = "c2c-studio-deck-v3";

function ensureDeckStyles() {
    ensureStyles();
    document.getElementById("c2c-studio-deck-v2")?.remove();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-dk{box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:5px;padding:6px 7px;
  border-radius:7px;background:#110e14;
  border:1px solid color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent,#e11d48)) 20%,rgba(255,255,255,.05));
  color:#f3eef0;font:11.5px/1.3 var(--cu-font-ui,system-ui,-apple-system,Segoe UI,sans-serif);user-select:none}
.c2c-dk *{box-sizing:border-box}
.c2c-dk__cap{flex:0 0 auto;font:600 9.5px/1 var(--cu-font-mono,ui-monospace,monospace);letter-spacing:.09em;text-transform:uppercase;
  color:#988f9c;padding:1px 1px 0}
.c2c-dk__row{flex:0 0 auto;display:flex;align-items:center;gap:4px;flex-wrap:wrap}
.c2c-dk__row--nowrap{flex-wrap:nowrap}
.c2c-dk__seg{flex:0 0 auto;display:flex;flex-wrap:wrap;gap:2px;padding:2px;border-radius:5px;
  background:#1c171e;border:1px solid rgba(255,255,255,.04);min-width:0}
.c2c-dk__seg button{flex:1 1 auto;min-width:44px;height:22px;padding:0 6px;border:none;border-radius:3px;
  background:transparent;color:#aea5b3;font:600 10px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  white-space:nowrap;transition:background .12s,color .12s}
.c2c-dk__seg button:hover{color:#fff;background:rgba(225,29,72,.2)}
.c2c-dk__seg button.is-on{background:#e11d48;color:#ffffff;font-weight:700}
.c2c-dk__chips{flex:0 0 auto;display:flex;flex-wrap:wrap;gap:4px}
.c2c-dk__chip{height:22px;padding:0 8px;border-radius:5px;border:1px solid rgba(255,255,255,.05);
  background:#1c171e;color:#c9c0cc;font:600 10px/1 var(--cu-font-mono,ui-monospace,monospace);
  cursor:pointer;display:inline-flex;align-items:center;gap:3px;transition:border-color .12s,background .12s,color .12s;white-space:nowrap}
.c2c-dk__chip:hover{border-color:rgba(225,29,72,.6);color:#fff;background:#271e26}
.c2c-dk__chip.is-on{border-color:rgba(255,42,75,.75);background:rgba(225,29,72,.28);color:#fff}
.c2c-dk__chip--danger{border-color:rgba(255,42,75,.42);background:rgba(255,42,75,.12);color:#ff8ea3}
.c2c-dk__chip--danger:hover{border-color:#ff2a4b;background:rgba(255,42,75,.28);color:#fff}
.c2c-dk__btn{height:22px;padding:0 8px;border-radius:5px;border:1px solid rgba(255,255,255,.06);background:#1f1921;
  color:#e8dfe3;font:600 10.5px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;white-space:nowrap;transition:all .12s}
.c2c-dk__btn:hover{border-color:rgba(225,29,72,.62);background:#2b2029;color:#fff}
.c2c-dk__btn--pri{border-color:rgba(225,29,72,.52);background:rgba(225,29,72,.24);color:#fff}
.c2c-dk__inp{flex:1 1 auto;min-width:0;height:23px;padding:0 7px;border-radius:5px;border:1px solid rgba(255,255,255,.05);
  background:#19141c;color:#f3eef0;font:11px/1 var(--cu-font-mono,monospace);outline:none;transition:border-color .12s}
.c2c-dk__inp:focus{border-color:#e11d48}
.c2c-dk__canvas{flex:0 0 auto;width:100%;height:118px;display:block;border-radius:6px;border:1px solid rgba(225,29,72,.25);
  background:#09070b;touch-action:none}
.c2c-dk__hud{flex:0 0 auto;display:flex;flex-wrap:wrap;gap:4px;font:600 9.5px/1.2 var(--cu-font-mono,monospace);color:#c2b8c6}
.c2c-dk__badge{padding:1px 6px;border-radius:4px;background:#1e1821;border:1px solid rgba(255,255,255,.07);color:#dfd6dc}
.c2c-dk__badge--v{border-color:rgba(225,29,72,.55);background:rgba(225,29,72,.2);color:#ffd6df}
.c2c-dk__list{display:flex;flex-direction:column;gap:3px;max-height:140px;overflow-y:auto;padding-right:2px}
.c2c-dk__item{display:flex;align-items:center;gap:5px;padding:4px 6px;border-radius:5px;
  border:1px solid transparent;background:#1a151d;cursor:pointer;transition:border-color .12s,background .12s}
.c2c-dk__item:hover{border-color:rgba(225,29,72,.48);background:#261d26}
.c2c-dk__item.is-on{border-color:rgba(255,42,75,.72);background:rgba(225,29,72,.24)}
.c2c-dk__item-idx{font:700 9.5px/1 var(--cu-font-mono,monospace);color:#ff4d6a;flex:none;min-width:18px}
.c2c-dk__item-txt{flex:1 1 auto;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
  font:10.5px/1.25 var(--cu-font-ui,system-ui,sans-serif);color:#f0e9ec}
.c2c-dk__item-del{border:none;background:transparent;color:#8e8291;cursor:pointer;padding:0 3px;font-size:11px}
.c2c-dk__item-del:hover{color:#ff2a4b}
`;
    document.head.appendChild(s);
}

const getW = (node, name) => node?.widgets?.find((w) => w?.name === name) ?? null;

function setW(node, name, val) {
    const w = getW(node, name);
    if (!w) return false;
    if (w.value === val) return false;
    w.value = val;
    try { w.callback?.(val, app.canvas, node); } catch (_e) { /* ignore */ }
    node.setDirtyCanvas?.(true, true);
    return true;
}

function numW(node, name, fallback = 0) {
    const v = Number(getW(node, name)?.value);
    return Number.isFinite(v) ? v : fallback;
}

function watchW(node, name, fn) {
    const w = getW(node, name);
    if (!w) return;
    w.__c2cDkWatchers ??= [];
    w.__c2cDkWatchers.push(fn);
    if (w.__c2cDkWrapped) return;
    w.__c2cDkWrapped = true;
    const orig = w.callback;
    w.callback = function (...args) {
        const r = orig?.apply(this, args);
        for (const cb of w.__c2cDkWatchers) {
            try { cb(this.value); } catch (_e) { /* ignore */ }
        }
        return r;
    };
}

function mkEl(tag, cls = "", text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}

function stopLeak(el) {
    el.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,input,select,textarea,canvas,.c2c-dk__item")) e.stopPropagation();
    });
    el.addEventListener("keydown", (e) => {
        if (e.target.closest("input,textarea")) e.stopPropagation();
    });
}

function mountDeck(node, id, root, minW, height) {
    stopLeak(root);
    let measuredH = height;
    const w = node.addDOMWidget(id, id, root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => measuredH,
        getMaxHeight: () => measuredH,
    });
    w.serialize = false;
    if (w.options) w.options.serialize = false;
    w.computeSize = (width) => [Math.max(minW, Number(width) || minW), measuredH];
    // AusBoss pinVuePanelHeight: Nodes 2.0 NEVER flex-stretches compact decks into empty black voids!
    w.computeLayoutSize = undefined;

    let fittedOnce = false;
    const isVue = () => Boolean(window.LiteGraph?.vueNodesMode || app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled"));
    const ensureSize = () => {
        if (app.configuringGraph || !node?.size) return;
        if ((app?.canvas?.ds?.scale ?? 1) < 0.5) return;
        const wantW = Math.max(minW, Number(node.size[0]) || 0);
        if (node.size[0] < wantW - 1) node.size[0] = wantW;
        if (isVue()) return; // In Nodes 2.0, card/Vue already sizes height cleanly without fighting setSize!
        const need = node.computeSize?.();
        const wantH = Math.max(Number(need?.[1]) || 0, 120);
        if (Math.abs((node.size[1] || 0) - wantH) > 16) {
            node.setSize?.([wantW, wantH]);
        }
    };
    const measure = () => {
        if (app.configuringGraph || (app?.canvas?.ds?.scale ?? 1) < 0.5) return;
        if (!root.isConnected || root.offsetParent === null || root.offsetWidth < 120) return;
        const sh = Math.ceil(root.scrollHeight || 0);
        if (sh > 14) {
            const next = sh + 12;
            const changed = Math.abs(next - measuredH) >= 4;
            if (changed) measuredH = next;
            if (changed || !fittedOnce) {
                fittedOnce = true;
                ensureSize();
                node.setDirtyCanvas?.(true, true);
            }
        }
    };
    // Size ONCE on initial mount — NO permanent ResizeObserver mutating node.size on canvas pan/zoom!
    requestAnimationFrame(measure);
    setTimeout(() => { if (!fittedOnce) measure(); }, 180);
    return w;
}

function registerDeckSync(node, fn) {
    if (!node || typeof fn !== "function") return;
    if (!node.__c2cDeckSyncers) node.__c2cDeckSyncers = [];
    node.__c2cDeckSyncers.push(fn);
}

function mkSegRow(node, widgetName, items, onAfter) {
    // items: [[value, label], ...]
    const seg = mkEl("div", "c2c-dk__seg");
    const btns = new Map();
    for (const [val, lbl] of items) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.title = String(val);
        b.onclick = () => { setW(node, widgetName, val); sync(); onAfter?.(val); };
        seg.appendChild(b);
        btns.set(val, b);
    }
    const sync = () => {
        const cur = getW(node, widgetName)?.value;
        for (const [val, b] of btns) b.classList.toggle("is-on", cur === val || String(cur) === String(val));
    };
    watchW(node, widgetName, () => { sync(); onAfter?.(getW(node, widgetName)?.value); });
    registerDeckSync(node, sync);
    sync();
    return { el: seg, sync };
}

function mkToggleChips(node, defs, onAfter) {
    // defs: [[widgetName, label], ...]
    const wrap = mkEl("div", "c2c-dk__chips");
    const btns = [];
    for (const [k, lbl] of defs) {
        const b = mkEl("button", "c2c-dk__chip", lbl);
        b.type = "button";
        b.onclick = () => { setW(node, k, !Boolean(getW(node, k)?.value)); sync(); onAfter?.(); };
        wrap.appendChild(b);
        btns.push([k, b]);
        watchW(node, k, () => { sync(); onAfter?.(); });
    }
    const sync = () => {
        for (const [k, b] of btns) b.classList.toggle("is-on", Boolean(getW(node, k)?.value));
    };
    registerDeckSync(node, sync);
    sync();
    return { el: wrap, sync };
}

function mkPresetChips(node, presets, onAfter) {
    // presets: [[label, { k: v, ... }, isDanger?], ...]
    const wrap = mkEl("div", "c2c-dk__chips");
    for (const [lbl, map, danger] of presets) {
        const b = mkEl("button", danger ? "c2c-dk__chip c2c-dk__chip--danger" : "c2c-dk__chip", lbl);
        b.type = "button";
        b.onclick = () => {
            for (const [k, v] of Object.entries(map)) setW(node, k, v);
            onAfter?.();
        };
        wrap.appendChild(b);
    }
    return wrap;
}

// ── 1. OpticalLensDistortC2C — Live Barrel/Pincushion + CA Grid Canvas ───────────────────────

function attachOpticalLensStudio(node) {
    if (node.__c2cLensStudio) return;
    node.__c2cLensStudio = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const canvas = mkEl("canvas", "c2c-dk__canvas");
    canvas.style.height = "122px";
    const hud = mkEl("div", "c2c-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 280));
        const H = Math.max(90, Math.round(r.height || 122));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#05040a";
        ctx.fillRect(0, 0, W, H);

        const inv = Boolean(getW(node, "invert_undistort")?.value) ? -1 : 1;
        const k1 = numW(node, "k1", 0) * inv;
        const k2 = numW(node, "k2", 0) * inv;
        const p1 = numW(node, "p1", 0) * inv;
        const p2 = numW(node, "p2", 0) * inv;
        const sc = Math.max(0.5, numW(node, "scale", 1.0));
        const ca = numW(node, "chromatic_aberration_px", 0);

        const proj = (nx, ny, caShift = 0) => {
            const x = nx / sc, y = ny / sc;
            const r2 = x * x + y * y;
            const rad = 1 + (k1 + caShift) * r2 + k2 * r2 * r2;
            const dx = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
            const dy = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
            return [W * 0.5 + dx * (W * 0.40), H * 0.5 + dy * (H * 0.40)];
        };

        const drawGrid = (stroke, shift, lw = 1) => {
            ctx.strokeStyle = stroke;
            ctx.lineWidth = lw;
            const N = 8, S = 20;
            for (let i = 0; i <= N; i++) {
                const u = -1 + (2 * i) / N;
                ctx.beginPath();
                for (let j = 0; j <= S; j++) {
                    const v = -1 + (2 * j) / S;
                    const [px, py] = proj(u, v, shift);
                    if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
                }
                ctx.stroke();
                ctx.beginPath();
                for (let j = 0; j <= S; j++) {
                    const v = -1 + (2 * j) / S;
                    const [px, py] = proj(v, u, shift);
                    if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
                }
                ctx.stroke();
            }
        };

        if (Math.abs(ca) > 0.05) {
            drawGrid("rgba(255,42,75,0.48)", ca * 0.015, 1);
            drawGrid("rgba(56,217,245,0.45)", -ca * 0.015, 1);
        }
        drawGrid("rgba(225,29,72,0.88)", 0, 1.2);

        hud.textContent = "";
        const kind = k1 > 0.02 ? "Pincushion" : k1 < -0.02 ? "Barrel" : "Rectilinear";
        hud.append(
            mkEl("span", "c2c-dk__badge c2c-dk__badge--v", `${kind} (${inv < 0 ? "Undistort" : "Distort"})`),
            mkEl("span", "c2c-dk__badge", `k1 ${numW(node, "k1", 0).toFixed(2)}`),
            mkEl("span", "c2c-dk__badge", `CA ${ca.toFixed(1)}px`),
        );
    };

    const presets = mkPresetChips(node, [
        ["Anamorphic", { k1: -0.18, k2: 0.04, chromatic_aberration_px: 1.5, scale: 1.04 }],
        ["Wide 24mm", { k1: -0.28, k2: 0.06, chromatic_aberration_px: 1.0, scale: 1.08 }],
        ["Fisheye", { k1: -0.65, k2: 0.15, chromatic_aberration_px: 2.5, scale: 1.15 }],
        ["Tele Pin", { k1: 0.16, k2: -0.02, chromatic_aberration_px: 0.5, scale: 0.96 }],
        ["↺ Flat", { k1: 0.0, k2: 0.0, p1: 0.0, p2: 0.0, scale: 1.0, chromatic_aberration_px: 0.0, invert_undistort: false }, true],
    ], draw);
    const togs = mkToggleChips(node, [["invert_undistort", "Invert Undistort"]], draw);

    root.append(canvas, presets, togs.el, hud);
    mountDeck(node, "c2c_lens_studio", root, 290, 210);
    for (const k of ["k1", "k2", "p1", "p2", "scale", "chromatic_aberration_px", "invert_undistort"]) {
        watchW(node, k, draw);
    }
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 2. OpticalDefocusProC2C — Live Anamorphic Bokeh + Draggable DoF Focus Plane Canvas ───────

function attachOpticalDefocusStudio(node) {
    if (node.__c2cDefocusStudio) return;
    node.__c2cDefocusStudio = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const canvas = mkEl("canvas", "c2c-dk__canvas");
    canvas.style.height = "116px";
    canvas.style.cursor = "ew-resize";
    canvas.title = "Drag horizontally to scrub Focus Depth";
    const hud = mkEl("div", "c2c-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 280));
        const H = Math.max(90, Math.round(r.height || 116));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#05040a";
        ctx.fillRect(0, 0, W, H);

        const rad = numW(node, "blur_radius", 8);
        const sq = Math.max(0.4, numW(node, "anamorphic_squeeze", 1.0));
        const bloom = numW(node, "specular_bloom", 0.25);
        const fd = Math.max(0, Math.min(1, numW(node, "focus_depth", 0.5)));
        const dof = Math.max(0, Math.min(1, numW(node, "dof_range", 0.15)));

        // Left: Bokeh Aperture Shape
        const bx = 54, by = H * 0.5;
        const br = Math.max(6, Math.min(34, rad * 0.9 + 6));
        const rx = br / Math.sqrt(sq), ry = br * Math.sqrt(sq);
        const g = ctx.createRadialGradient(bx, by, 1, bx, by, Math.max(rx, ry) * (1.2 + bloom * 0.5));
        g.addColorStop(0, `rgba(253,164,175,${0.34 + bloom * 0.28})`);
        g.addColorStop(0.75, "rgba(225,29,72,0.48)");
        g.addColorStop(1, "rgba(225,29,72,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.ellipse(bx, by, rx * 1.4, ry * 1.4, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = "#fda4af";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.ellipse(bx, by, rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();

        // Right: Interactive DoF Curve (Near -> Far)
        const gx0 = 112, gx1 = W - 12, gw = Math.max(40, gx1 - gx0);
        const gy0 = 14, gy1 = H - 20, gh = gy1 - gy0;
        // Sharp focus zone highlight
        const z0 = gx0 + Math.max(0, fd - dof * 0.5) * gw;
        const z1 = gx0 + Math.min(1, fd + dof * 0.5) * gw;
        ctx.fillStyle = "rgba(225,29,72,0.20)";
        ctx.fillRect(z0, gy0, Math.max(2, z1 - z0), gh);

        // CoC blur curve
        ctx.strokeStyle = "#fb7185";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        for (let i = 0; i <= 40; i++) {
            const t = i / 40;
            const dist = Math.max(0, Math.abs(t - fd) - dof * 0.5);
            const blurNorm = Math.min(1, dist * 2.2);
            const px = gx0 + t * gw;
            const py = gy1 - blurNorm * gh;
            if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Focus plane vertical line
        const fx = gx0 + fd * gw;
        ctx.strokeStyle = "#f5d0fe";
        ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.moveTo(fx, gy0); ctx.lineTo(fx, gy1); ctx.stroke();

        ctx.fillStyle = "#8a7db3";
        ctx.font = "600 9px ui-monospace,monospace";
        ctx.fillText("NEAR", gx0, H - 6);
        ctx.textAlign = "right";
        ctx.fillText("FAR", gx1, H - 6);
        ctx.textAlign = "left";

        hud.textContent = "";
        hud.append(
            mkEl("span", "c2c-dk__badge c2c-dk__badge--v", `Blur ${rad.toFixed(1)}px`),
            mkEl("span", "c2c-dk__badge", `Squeeze ${sq.toFixed(2)}×`),
            mkEl("span", "c2c-dk__badge", `Focus ${(fd * 100).toFixed(0)}%`),
            mkEl("span", "c2c-dk__badge", `DoF ±${(dof * 50).toFixed(0)}%`),
        );
    };

    let dragging = false;
    const scrubFocus = (ev) => {
        const r = canvas.getBoundingClientRect();
        const x = ev.clientX - r.left;
        const gx0 = 112, gw = Math.max(40, r.width - 12 - gx0);
        const t = Math.max(0, Math.min(1, (x - gx0) / gw));
        setW(node, "focus_depth", Number(t.toFixed(2)));
        draw();
    };
    canvas.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        dragging = true;
        canvas.setPointerCapture(ev.pointerId);
        scrubFocus(ev);
    });
    canvas.addEventListener("pointermove", (ev) => { if (dragging) { ev.stopPropagation(); scrubFocus(ev); } });
    const stopDrag = (ev) => { if (dragging) { dragging = false; try { canvas.releasePointerCapture(ev.pointerId); } catch (_e) { /* */ } } };
    canvas.addEventListener("pointerup", stopDrag);
    canvas.addEventListener("pointercancel", stopDrag);

    const presets = mkPresetChips(node, [
        ["Anamorphic 2×", { blur_radius: 14.0, anamorphic_squeeze: 1.85, specular_bloom: 0.65, dof_range: 0.12 }],
        ["50mm f/1.4", { blur_radius: 12.0, anamorphic_squeeze: 1.0, specular_bloom: 0.35, dof_range: 0.14 }],
        ["85mm Portrait", { blur_radius: 18.0, anamorphic_squeeze: 1.0, specular_bloom: 0.4, dof_range: 0.10 }],
        ["Subtle Rack", { blur_radius: 6.0, anamorphic_squeeze: 1.0, specular_bloom: 0.15, dof_range: 0.25 }],
    ], draw);

    root.append(canvas, presets, hud);
    mountDeck(node, "c2c_defocus_studio", root, 290, 186);
    for (const k of ["blur_radius", "anamorphic_squeeze", "specular_bloom", "focus_depth", "dof_range"]) {
        watchW(node, k, draw);
    }
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 3. FaceCropProC2C — Live Face-Framing Wireframe Canvas + Aspect/Res Studio ───────────────

const FACE_ASPECTS = [
    ["1:1 (Square)", "1:1", 1],
    ["4:5 (Editorial)", "4:5", 4 / 5],
    ["3:4 (Portrait)", "3:4", 3 / 4],
    ["9:16 (Portrait)", "9:16", 9 / 16],
    ["16:9 (Landscape)", "16:9", 16 / 9],
    ["2:3 (Photo)", "2:3", 2 / 3],
    ["2.39:1 (Scope)", "2.39", 2.39],
];

function attachFaceCropStudio(node) {
    if (node.__c2cFaceCropStudio) return;
    node.__c2cFaceCropStudio = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const canvas = mkEl("canvas", "c2c-dk__canvas");
    canvas.style.height = "108px";
    const hud = mkEl("div", "c2c-dk__hud");

    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(180, Math.round(r.width || 280));
        const H = Math.max(84, Math.round(r.height || 108));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#05040a";
        ctx.fillRect(0, 0, W, H);

        const arStr = String(getW(node, "aspect_ratio")?.value || "1:1 (Square)");
        const found = FACE_ASPECTS.find((a) => a[0] === arStr);
        let ratio = found ? found[2] : (numW(node, "custom_width", 1024) / Math.max(1, numW(node, "custom_height", 1024)));
        const fill = Math.max(0.15, Math.min(0.9, numW(node, "face_fill_ratio", 0.48)));
        const vOff = numW(node, "vertical_offset", -0.06);
        const hOff = numW(node, "horizontal_offset", 0.0);

        const pad = 12;
        const maxH = H - pad * 2, maxW = W - pad * 2;
        let fw = maxH * ratio, fh = maxH;
        if (fw > maxW) { fw = maxW; fh = maxW / ratio; }
        const fx = (W - fw) * 0.5, fy = (H - fh) * 0.5;

        // Crop frame
        ctx.fillStyle = "#141016";
        ctx.fillRect(fx, fy, fw, fh);
        ctx.strokeStyle = "#e11d48";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(fx + 0.5, fy + 0.5, fw - 1, fh - 1);

        // Rule of thirds
        ctx.strokeStyle = "rgba(225,29,72,0.24)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (const f of [1 / 3, 2 / 3]) {
            ctx.moveTo(fx + fw * f, fy); ctx.lineTo(fx + fw * f, fy + fh);
            ctx.moveTo(fx, fy + fh * f); ctx.lineTo(fx + fw, fy + fh * f);
        }
        ctx.stroke();

        // Face oval showing fill ratio + offset
        const faceH = fh * fill;
        const faceW = faceH * 0.74;
        const cx = fx + fw * (0.5 - hOff * 0.5);
        const cy = fy + fh * (0.5 + vOff * 0.5);
        ctx.fillStyle = "rgba(225,29,72,0.22)";
        ctx.strokeStyle = "#fda4af";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.ellipse(cx, cy, faceW * 0.5, faceH * 0.5, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        const sz = Math.round(numW(node, "target_size", 1024));
        hud.textContent = "";
        hud.append(
            mkEl("span", "c2c-dk__badge c2c-dk__badge--v", arStr.split(" ")[0]),
            mkEl("span", "c2c-dk__badge", `${sz}px`),
            mkEl("span", "c2c-dk__badge", `Fill ${(fill * 100).toFixed(0)}%`),
        );
    };

    const aspRow = mkSegRow(node, "aspect_ratio", FACE_ASPECTS.map(([v, l]) => [v, l]), draw);
    const resRow = mkPresetChips(node, [
        ["512", { target_size: 512 }],
        ["768", { target_size: 768 }],
        ["1024", { target_size: 1024 }],
        ["1536", { target_size: 1536 }],
        ["2048", { target_size: 2048 }],
    ], draw);
    const frameRow = mkPresetChips(node, [
        ["Tight Face", { face_fill_ratio: 0.65, vertical_offset: -0.02 }],
        ["Portrait+Hair", { face_fill_ratio: 0.48, vertical_offset: -0.06 }],
        ["Bust/Shoulders", { face_fill_ratio: 0.34, vertical_offset: -0.14 }],
        ["Wide Context", { face_fill_ratio: 0.24, vertical_offset: -0.10 }],
    ], draw);
    const togs = mkToggleChips(node, [["lock_union_box", "Lock Union Box"]], draw);

    root.append(canvas, aspRow.el, resRow, frameRow, togs.el, hud);
    mountDeck(node, "c2c_facecrop_studio", root, 310, 244);
    for (const k of ["aspect_ratio", "target_size", "custom_width", "custom_height", "face_fill_ratio", "vertical_offset", "horizontal_offset"]) {
        watchW(node, k, draw);
    }
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    setTimeout(draw, 40);
}

// ── 4. PromptLibraryC2C — Full Interactive Pixaroma-Beating Prompt Manager ───────────────────

function attachPromptLibraryStudio(node) {
    if (node.__c2cPromptLibStudio) return;
    node.__c2cPromptLibStudio = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const modeRow = mkSegRow(node, "mode", [
        ["batch_each (list)", "Batch All"],
        ["single_by_index", "Single"],
        ["random_pick", "Random"],
        ["join_all", "Join"],
    ]);

    const styleRow = mkEl("div", "c2c-dk__chips");
    const styleBtns = new Map();
    const styles = ["None", "Cinematic VFX Film", "Raw 35mm Photo", "Editorial Studio", "Dark Moody Noir", "Hyperreal Macro"];
    for (const st of styles) {
        const b = mkEl("button", "c2c-dk__chip", st.replace(" Film", "").replace(" Photo", ""));
        b.type = "button";
        b.onclick = () => { setW(node, "style_preset", st); renderList(); };
        styleRow.appendChild(b);
        styleBtns.set(st, b);
    }

    const addRow = mkEl("div", "c2c-dk__row c2c-dk__row--nowrap");
    const addInp = mkEl("input", "c2c-dk__inp");
    addInp.placeholder = "Add new prompt line…";
    const addBtn = mkEl("button", "c2c-dk__btn c2c-dk__btn--pri", "+ Add");
    addBtn.type = "button";
    const copyBtn = mkEl("button", "c2c-dk__btn", "Copy");
    copyBtn.type = "button";
    addRow.append(addInp, addBtn, copyBtn);

    const list = mkEl("div", "c2c-dk__list");

    const readLines = () => String(getW(node, "prompts_text")?.value || "")
        .split("\n").map((s) => s.trim()).filter((s) => s && !s.startsWith("#"));
    const writeLines = (arr) => setW(node, "prompts_text", arr.join("\n"));

    const renderList = () => {
        const curStyle = String(getW(node, "style_preset")?.value || "None");
        for (const [st, b] of styleBtns) b.classList.toggle("is-on", st === curStyle);
        const lines = readLines();
        const activeIdx = Math.max(0, Math.round(numW(node, "index", 0)));
        list.textContent = "";
        if (!lines.length) {
            list.appendChild(mkEl("div", "c2c-dk__cap", "No prompts yet — type above & click + Add"));
            return;
        }
        lines.forEach((txt, idx) => {
            const row = mkEl("div", "c2c-dk__item" + (idx === activeIdx ? " is-on" : ""));
            row.append(
                mkEl("span", "c2c-dk__item-idx", `#${idx}`),
                mkEl("span", "c2c-dk__item-txt", txt),
            );
            const del = mkEl("button", "c2c-dk__item-del", "✕");
            del.type = "button";
            del.onclick = (e) => {
                e.stopPropagation();
                lines.splice(idx, 1);
                writeLines(lines);
                renderList();
            };
            row.appendChild(del);
            row.onclick = () => {
                setW(node, "index", idx);
                setW(node, "mode", "single_by_index");
                modeRow.sync();
                renderList();
            };
            list.appendChild(row);
        });
    };

    const doAdd = () => {
        const txt = addInp.value.trim();
        if (!txt) return;
        const lines = readLines();
        lines.push(txt);
        writeLines(lines);
        addInp.value = "";
        setW(node, "index", lines.length - 1);
        renderList();
    };
    addBtn.onclick = doAdd;
    addInp.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); doAdd(); } });
    copyBtn.onclick = async () => {
        const lines = readLines();
        const idx = Math.min(lines.length - 1, Math.max(0, Math.round(numW(node, "index", 0))));
        if (lines[idx]) {
            try { await navigator.clipboard.writeText(lines[idx]); copyBtn.textContent = "Copied ✓"; setTimeout(() => { copyBtn.textContent = "Copy"; }, 1100); } catch (_e) { /* */ }
        }
    };

    root.append(modeRow.el, styleRow, addRow, list);
    mountDeck(node, "c2c_prompt_lib_studio", root, 320, 240);
    for (const k of ["prompts_text", "index", "style_preset", "mode"]) watchW(node, k, renderList);
    renderList();
}

// ── 5. ControlAOVC2C — Live Multi-Pass AOV Toggle Matrix ─────────────────────────────────────

function attachControlAOVStudio(node) {
    if (node.__c2cControlAOVStudio) return;
    node.__c2cControlAOVStudio = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const passes = [
        ["Depth", "depth_model", "da_v2", "off"],
        ["Normal", "normal_model", "sobel_from_depth", "off"],
        ["Pose", "pose_model", "dwpose", "off"],
        ["ID Matte", "id_matte_model", "classical_regions", "off"],
        ["Edge", "edge_model", "internal_canny", "off"],
    ];
    const row = mkEl("div", "c2c-dk__chips");
    const btns = [];
    for (const [lbl, k, onVal, offVal] of passes) {
        const b = mkEl("button", "c2c-dk__chip", lbl);
        b.type = "button";
        b.onclick = () => {
            const cur = String(getW(node, k)?.value || offVal);
            setW(node, k, cur === offVal ? onVal : offVal);
            sync();
        };
        row.appendChild(b);
        btns.push([k, offVal, b]);
        watchW(node, k, sync);
    }
    const extraTogs = mkToggleChips(node, [["run_canny", "Canny"], ["run_motion", "Motion"], ["depth_invert", "Inv Depth"]]);
    const resChips = mkPresetChips(node, [
        ["512", { preproc_resolution: 512 }],
        ["768", { preproc_resolution: 768 }],
        ["1024", { preproc_resolution: 1024 }],
        ["All Off", { depth_model: "off", normal_model: "off", pose_model: "off", id_matte_model: "off", edge_model: "off", run_canny: false, run_motion: false }, true],
    ], () => { sync(); extraTogs.sync(); });

    function sync() {
        for (const [k, offVal, b] of btns) b.classList.toggle("is-on", String(getW(node, k)?.value || offVal) !== offVal);
    }
    sync();

    root.append(mkEl("div", "c2c-dk__cap", "AOV Pass Matrix"), row, extraTogs.el, resChips);
    mountDeck(node, "c2c_control_aov_studio", root, 300, 118);
}

// ── 6. Declarative Studio Decks (20 High-Impact VFX / Mask / Color / Comp Nodes) ─────────────

function attachDeclarativeDeck(node, cfg) {
    if (node.__c2cDeckAttached) return;
    node.__c2cDeckAttached = true;
    ensureDeckStyles();

    const root = mkEl("div", "c2c-dk");
    const syncers = [];
    if (cfg.title) root.appendChild(mkEl("div", "c2c-dk__cap", cfg.title));
    for (const seg of (cfg.segs || [])) {
        const s = mkSegRow(node, seg.widget, seg.items, () => syncers.forEach((fn) => fn()));
        root.appendChild(s.el);
        syncers.push(s.sync);
    }
    if (cfg.presets?.length) {
        root.appendChild(mkPresetChips(node, cfg.presets, () => syncers.forEach((fn) => fn())));
    }
    if (cfg.toggles?.length) {
        const t = mkToggleChips(node, cfg.toggles, () => syncers.forEach((fn) => fn()));
        root.appendChild(t.el);
        syncers.push(t.sync);
    }
    if (typeof cfg.onSync === "function") {
        const runCustom = () => { try { cfg.onSync(node, root); } catch (_) {} };
        syncers.push(runCustom);
        registerDeckSync(node, runCustom);
        runCustom();
    }
    mountDeck(node, `c2c_dk_${cfg.id}`, root, cfg.minW || 280, cfg.height || 88);
}

const DECK_SPECS = {
    ColorMatchC2C: {
        id: "color_match", title: "VFX Lighting, Color, Histogram & STMap", minW: 400, height: 156,
        segs: [
            {
                widget: "method",
                items: [
                    ["hm_oklab_hdr", "32f OKLab"],
                    ["guided_relight", "Relight"],
                    ["zones_smh", "3-Zone SMH"],
                    ["uv_correspondence", "UV STMap"],
                    ["kept_edit_drift", "Edit Drift"],
                ],
            },
            {
                widget: "method",
                items: [
                    ["mkl", "MKL"],
                    ["reinhard_lab", "LAB"],
                    ["hm", "RGB HM"],
                    ["linear_gain_offset", "Linear"],
                ],
            },
        ],
        presets: [
            ["Skin Tone Lock", { method: "hm_oklab_hdr", luma_strength: 0.45, chroma_strength: 1.0, preserve_highlights: true, temporal_smooth: 0.35 }],
            ["Dir Relight", { method: "guided_relight", luma_strength: 1.0, chroma_strength: 0.35, spatial_radius_px: 48.0, preserve_highlights: true }],
            ["32f Film HM", { method: "hm_oklab_hdr", luma_strength: 1.0, chroma_strength: 1.0, preserve_highlights: true, clamp: false }],
            ["Edit Drift Undo", { method: "kept_edit_drift", luma_strength: 1.0, chroma_strength: 1.0, apply_to_mask_only: false }],
            ["Video Anti-Drift", { method: "zones_smh", reference_mode: "first_frame", temporal_smooth: 0.65, preserve_highlights: true }],
            ["UV STMap", { method: "uv_correspondence", luma_strength: 1.0, chroma_strength: 1.0, spatial_radius_px: 32.0 }],
        ],
        toggles: [
            ["apply_to_mask_only", "Mask Scope"],
            ["preserve_highlights", "Keep Hi"],
            ["clamp", "Clamp 0-1"],
        ],
    },
    KeepDetailC2C: {
        id: "keep_detail", title: "VFX Physical Pores & Skin Texture", minW: 380, height: 148,
        segs: [
            {
                widget: "mode",
                items: [
                    ["linear_ratio_luma", "Ratio Luma"],
                    ["linear_ratio_color", "Ratio Color"],
                    ["skin_texture_match", "Skin Texture"],
                ],
            },
            {
                widget: "mode",
                items: [
                    ["luma_highpass", "Luma HP"],
                    ["gaussian_highpass", "Gauss HP"],
                    ["wavelet_2band", "Wavelet"],
                ],
            },
        ],
        presets: [
            ["Zero-Halo Pores", { mode: "linear_ratio_luma", radius: 4.0, strength: 1.0, edge_safe: true, clamp: false }],
            ["Freckles+Color", { mode: "linear_ratio_color", radius: 4.0, strength: 0.9, edge_safe: true, clamp: false }],
            ["Skin Match (Vid)", { mode: "skin_texture_match", radius: 4.0, strength: 0.85, edge_safe: true, skin_temporal_smooth: true }],
            ["Fabric/Groom", { mode: "linear_ratio_luma", radius: 10.0, strength: 1.0, edge_safe: true }],
        ],
        toggles: [
            ["edge_safe", "Edge Safe"],
            ["linear_light", "Linear"],
            ["skin_temporal_smooth", "Skin Smooth"],
        ],
        onSync(node, root) {
            const isSkin = String(getW(node, "mode")?.value || "") === "skin_texture_match";
            const w = getW(node, "skin_temporal_smooth");
            if (w) {
                w.hidden = !isSkin;
                if (w.options) w.options.hidden = !isSkin;
            }
            const chip = Array.from(root.querySelectorAll(".c2c-dk__chip"))
                .find((el) => el.textContent === "Skin Smooth");
            if (chip) chip.style.display = isSkin ? "" : "none";
        },
    },
    MaskCombineMEC: {
        id: "mask_combine", title: "Boolean Mask Ops", minW: 310, height: 102,
        segs: [
            { widget: "operation", items: [["union (max)", "∪ Union"], ["add (clamped)", "+ Add"], ["subtract (first minus rest)", "− Sub"], ["intersect (min)", "∩ Int"]] },
            { widget: "operation", items: [["multiply", "× Mul"], ["screen", "◐ Scr"], ["difference", "Δ Diff"], ["average", "∅ Avg"]] },
        ],
        toggles: [["invert_result", "Invert Result"]],
    },
    LatentMaskOpsC2C: {
        id: "latent_mask", title: "Model Stride & Bead Protection", minW: 320, height: 112,
        segs: [
            { widget: "small_detail_mode", items: [["subtoken_hybrid (VFX comp)", "Sub-Token VFX"], ["any_pixel_lock (latent lock)", "Any-Px Lock"], ["area_mean (legacy)", "Area Mean"]] },
        ],
        presets: [
            ["H3 32px", { model_preset: "MiniMax H3 (32px, 1,4,4,4,4)", pooling_mode: "protect_priority" }],
            ["Wan 8px", { model_preset: "Wan 2.1 / 2.2 (8px, 4t)", pooling_mode: "protect_priority" }],
            ["Flux/Qwen", { model_preset: "Flux / SDXL / Qwen / SD3 (8px, 1t)", pooling_mode: "protect_priority" }],
            ["Beads Lock", { small_detail_mode: "subtoken_hybrid (VFX comp)", protect_threshold: 0.12, protect_strength: 1.0, auto_detect_holes: true }],
        ],
        toggles: [["auto_detect_holes", "Auto Holes"], ["fill_holes", "Fill Holes"], ["invert", "Invert"]],
    },
    VFXMergeProC2C: {
        id: "vfx_merge", title: "Nuke Merge Operations", minW: 310, height: 112,
        segs: [
            { widget: "operation", items: [["over", "Over"], ["plus", "Plus"], ["screen", "Screen"], ["multiply", "Mult"], ["minus", "Minus"]] },
        ],
        presets: [
            ["Mix 25%", { mix: 0.25 }], ["Mix 50%", { mix: 0.5 }], ["Mix 75%", { mix: 0.75 }], ["Mix 100%", { mix: 1.0 }],
            ["Rim Wrap", { edge_light_wrap: 0.3, light_wrap_radius_px: 18.0 }],
        ],
        toggles: [["fg_premultiplied", "Premult"], ["preserve_hdr", "HDR 32f"]],
    },
    AlphaDespillEdgeProC2C: {
        id: "despill", title: "Despill & Voronoi Edge Extend", minW: 310, height: 102,
        segs: [{ widget: "despill_mode", items: [["off", "Off"], ["green_screen", "Green"], ["blue_screen", "Blue"], ["red_spill", "Red"]] }],
        presets: [
            ["Hair Fine", { despill_strength: 0.85, edge_choke_px: 0, use_rust_voronoi_extend: true }],
            ["Heavy Spill", { despill_strength: 1.0, edge_choke_px: -1, use_rust_voronoi_extend: true }],
        ],
        toggles: [["use_rust_voronoi_extend", "Rust Voronoi"], ["premult_output", "Premult"]],
    },
    OlmImageAdjustC2C: {
        id: "olm_adjust", title: "Cinema Grade Presets", minW: 300, height: 86,
        presets: [
            ["Filmic", { contrast: 0.22, highlights: -0.15, shadows: 0.12, vibrance: 0.15 }],
            ["Lift Dark", { exposure_ev: 1.2, shadows: 0.35, gamma: 1.15 }],
            ["Warm Key", { temperature: 0.25, tint: 0.05, gain: 1.05 }],
            ["Cool Night", { temperature: -0.3, contrast: 0.2, blacks: -0.15 }],
            ["Bleach", { saturation: -0.45, contrast: 0.35 }],
            ["↺ Reset", { exposure_ev: 0, contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0, temperature: 0, tint: 0, vibrance: 0, saturation: 0, lift: 0, gamma: 1, gain: 1, sharpness: 0, strength: 1 }, true],
        ],
        toggles: [["preserve_hdr", "HDR 32f"]],
    },
    OlmLUTProC2C: {
        id: "olm_lut", title: "LUT Strength", minW: 270, height: 74,
        presets: [["25%", { strength: 0.25 }], ["50%", { strength: 0.5 }], ["75%", { strength: 0.75 }], ["100%", { strength: 1.0 }]],
        toggles: [["preserve_hdr", "HDR 32f"]],
    },
    OlmHistogramScopeC2C: {
        id: "olm_scope", title: "Scope View & Size", minW: 280, height: 76,
        segs: [{ widget: "scope_mode", items: [["histogram + parade", "Hist+Parade"], ["histogram only", "Histogram"], ["rgb parade only", "RGB Parade"]] }],
        presets: [["768×320", { scope_width: 768, scope_height: 320 }], ["1024×420", { scope_width: 1024, scope_height: 420 }]],
    },
    VFXCleanPlateProC2C: {
        id: "clean_plate", title: "Rust 32f Clean-Plate & 1-Click Mode", minW: 315, height: 132,
        segs: [
            { widget: "selection_mode", items: [["mask_or_click (auto)", "Auto"], ["sam_click_segment (1-click SAM3 -> flood fallback)", "SAM Click"], ["lab_click_flood (instant 1-click color region)", "Lab Flood"]] },
        ],
        presets: [
            ["Wire/Rig", { fill_mode: "nearest_pixel_patch (Rust 32f — wires/markers/blemishes)", mask_grow_px: 3, smooth_iters: 24, texture_strength: 0.7 }],
            ["Static Video BG", { fill_mode: "temporal_median_bg (video static/stabilized plate)", mask_grow_px: 5 }],
            ["Large Object", { fill_mode: "hybrid_telea_texture (large gaps)", mask_grow_px: 8, smooth_iters: 48, texture_strength: 0.8 }],
        ],
        toggles: [["preserve_hdr", "HDR 32f"]],
    },
    VFXBeautySkinPrepC2C: {
        id: "beauty_skin", title: "Rust 32f Beauty Presets", minW: 310, height: 90,
        presets: [
            ["Natural Pores", { freq_separation_sigma: 3.0, smooth_radius_px: 7, pore_preserve: 0.92, nearby_pixel_blend: 0.2 }],
            ["Hero De-Age", { freq_separation_sigma: 4.5, smooth_radius_px: 11, pore_preserve: 0.82, nearby_pixel_blend: 0.35, redness_reduce: 0.2 }],
            ["Editorial", { freq_separation_sigma: 5.5, smooth_radius_px: 13, pore_preserve: 0.72, nearby_pixel_blend: 0.45, micro_pore_sharpen: 0.2 }],
        ],
        toggles: [["protect_eyes_and_lips", "Protect Eyes/Lips"], ["preserve_hdr", "HDR 32f"]],
    },
    VFXElementReplacePrepC2C: {
        id: "elem_prep", title: "Replace Context & Framing", minW: 300, height: 84,
        segs: [{ widget: "aspect_mode", items: [["square_1_1", "1:1"], ["match_mask_aspect", "Mask AR"], ["match_plate_aspect", "Plate AR"]] }],
        presets: [
            ["Hero Face 1280", { target_size: 1280, context_scale: 2.6, ref_crop_mode: "auto_face" }],
            ["Tight Muzzle", { target_size: 1024, context_scale: 2.2, ref_crop_mode: "auto_face" }],
            ["3D/FX Prop", { target_size: 1280, context_scale: 3.0, ref_crop_mode: "use_ref_mask" }],
        ],
    },
    VFXElementCompositeProC2C: {
        id: "elem_comp", title: "Seamless VFX Composite Engine", minW: 320, height: 112,
        segs: [
            { widget: "feather_mode", items: [["inward_zero_bleed (Rust VFX)", "Rust Zero-Bleed"], ["outward_classic", "Classic Outward"]] },
            { widget: "register_mode", items: [["affine_ecc (zero-offset)", "ECC Affine"], ["translation_fft", "FFT Shift"], ["off", "Off"]] },
        ],
        presets: [
            ["Laplacian Hero", { blend_mode: "laplacian_pyramid (VFX seamless)", color_match: "outer_ring_lab (VFX zero-shift)", grain_match: 0.85 }],
            ["Poisson Relight", { blend_mode: "hybrid_poisson_laplacian (relight + pores)", color_match: "outer_ring_lab (VFX zero-shift)", lighting_preserve: 0.45 }],
        ],
    },
    VFXAnatomyAlignGuideC2C: {
        id: "anat_guide", title: "Anatomy & Creature Presets", minW: 310, height: 102,
        presets: [
            ["Simian/Hanuman", { region_preset: "simian_muzzle_nose (Hanuman / Ape / Wukong)", alignment_engine: "face68_tps (zero-offset pose lock)", pose_lock_strength: 0.65 }],
            ["Mouth+Jaw", { region_preset: "mouth_and_jaw", alignment_engine: "face68_tps (zero-offset pose lock)" }],
            ["Full Face", { region_preset: "full_face_keep_eyes", alignment_engine: "face68_tps (zero-offset pose lock)" }],
            ["3D/FX Prop", { region_preset: "universal_element (3D / FX / Prop)", alignment_engine: "mask_bbox_fit (3D / FX / Props / Non-Human)" }],
        ],
        toggles: [["protect_eyes_and_tilak", "Protect Eyes/Tilak"], ["flip_ref_horizontal", "Flip Ref H"]],
    },
    VFXLookDevFinishC2C: {
        id: "lookdev", title: "Hero Look-Dev Presets", minW: 300, height: 64,
        presets: [
            ["Creature SSS", { mtf_match_strength: 0.6, cavity_ao_strength: 0.28, specular_breakup: 0.18, sss_strength: 0.22, light_wrap_strength: 0.15 }],
            ["Subtle Human", { mtf_match_strength: 0.45, cavity_ao_strength: 0.12, specular_breakup: 0.1, sss_strength: 0.12, light_wrap_strength: 0.08 }],
            ["Crisp Dry", { mtf_match_strength: 0.75, cavity_ao_strength: 0.2, specular_breakup: 0.05, sss_strength: 0.0 }],
        ],
    },
    FlowDiTProTunerC2C: {
        id: "flow_dit", title: "Flow-DiT Guidance Presets", minW: 310, height: 90,
        presets: [
            ["Qwen 2.1", { preset: "Qwen 2.1 Distilled Edit (CFG 1.0 + DiffDiff + FreSca)" }],
            ["Non-Distill", { preset: "Non-Distilled Flow-DiT Edit (CFG 3.5 + Shift + Zero* + APG + FreSca)" }],
            ["Creature Hero", { preset: "Creature Look-Dev Hero Detail (CFG 3.5-4.5 + Zero* + APG + FreSca)" }],
        ],
        toggles: [["cfg_zero_star", "CFG-Zero*"], ["apg_enabled", "APG"]],
    },
    PARDesqueezeMEC: {
        id: "par_desq", title: "Cinema Anamorphic Lens PAR", minW: 300, height: 64,
        presets: [
            ["1.33×", { pixel_aspect: 1.3333 }], ["1.5×", { pixel_aspect: 1.5 }],
            ["1.6×", { pixel_aspect: 1.6 }], ["1.73× ARRI", { pixel_aspect: 1.7266 }],
            ["1.8×", { pixel_aspect: 1.8 }], ["2.0× Scope", { pixel_aspect: 2.0 }], ["1.0×", { pixel_aspect: 1.0 }],
        ],
    },
    ProPainterMEC: {
        id: "propainter", title: "ProPainter Mode & Quality", minW: 310, height: 96,
        segs: [
            { widget: "mode", items: [["remove", "Remove"], ["temporal", "Temporal"], ["stitch", "Stitch"], ["stitch_refine", "Refine"], ["flow", "Flow"]] },
            { widget: "remove_quality", items: [["fast", "Fast"], ["balanced", "Balanced"], ["quality", "Hero Quality"]] },
        ],
        toggles: [["use_half", "FP16"], ["blend_boundary", "Blend Edge"]],
    },
    VideoStabilizerMEC: {
        id: "vid_stab", title: "Stabilizer Preset & Framing", minW: 310, height: 102,
        segs: [
            { widget: "preset", items: [["handheld_light", "Light"], ["handheld_heavy", "Heavy"], ["vehicle", "Vehicle"], ["tripod_lock", "Tripod"], ["manual", "Manual"]] },
            { widget: "framing_mode", items: [["crop", "Crop"], ["crop_and_pad", "Crop+Pad"], ["expand", "Expand"]] },
        ],
        toggles: [["camera_lock", "Cam Lock"], ["horizon_lock", "Horizon Lock"]],
    },
    SegmentC2C: {
        id: "seg_c2c", title: "Segment Target & Video Mode", minW: 300, height: 102,
        segs: [
            { widget: "target", items: [["objects", "Objects"], ["face parts", "Face Parts"], ["clothes", "Clothes"]] },
            { widget: "video", items: [["track whole clip", "Track Clip"], ["per frame", "Per Frame"]] },
        ],
        toggles: [["refine", "Refine"], ["recover_lost", "Recover Lost"], ["invert", "Invert"]],
    },
    SectionalSplitMaskMEC: {
        id: "sec_split", title: "Latent Grid Presets", minW: 270, height: 62,
        presets: [
            ["H3 32px", { patch_stride: 32, latent_dilate: 16, comp_feather: 3.0 }],
            ["Wan/Flux 16px", { patch_stride: 16, latent_dilate: 8, comp_feather: 3.0 }],
            ["Fine 8px", { patch_stride: 8, latent_dilate: 4, comp_feather: 2.0 }],
        ],
    },
    MECFaceFixer: {
        id: "face_fixer", title: "Face Fixer Presets", minW: 300, height: 90,
        presets: [
            ["Subtle 0.25", { denoise: 0.25, crop_resolution: 768 }],
            ["Balanced 0.40", { denoise: 0.40, crop_resolution: 1024 }],
            ["Strong 0.55", { denoise: 0.55, crop_resolution: 1024 }],
        ],
        toggles: [["color_match", "Color Match"], ["lightness_rescue", "Light Rescue"], ["differential_diffusion", "DiffDiff"]],
    },
    FaceStitchProC2C: {
        id: "face_stitch", title: "Stitch Feather Presets", minW: 260, height: 62,
        presets: [
            ["Tight 8px", { feather_px: 8.0, blend_strength: 1.0 }],
            ["Smooth 16px", { feather_px: 16.0, blend_strength: 1.0 }],
            ["Wide 32px", { feather_px: 32.0, blend_strength: 1.0 }],
        ],
    },
    MaskCompositeAdvanced: {
        id: "mask_comp_adv", title: "Advanced Mask Composite", minW: 310, height: 102,
        segs: [
            { widget: "operation", items: [["union", "Union"], ["intersect", "Int"], ["subtract", "Sub"], ["xor", "XOR"]] },
            { widget: "operation", items: [["blend", "Blend"], ["min", "Min"], ["max", "Max"], ["difference", "Diff"]] },
        ],
        toggles: [["invert_a", "Inv A"], ["invert_b", "Inv B"]],
    },
    MaskMath: {
        id: "mask_math", title: "Mask Math Operator", minW: 310, height: 86,
        segs: [
            { widget: "operation", items: [["add_scalar", "+ Add"], ["multiply_scalar", "× Mul"], ["power", "Pow"], ["invert", "Invert"]] },
            { widget: "operation", items: [["clamp", "Clamp"], ["remap_range", "Remap"], ["quantize", "Quant"], ["threshold_hysteresis", "Hyst"]] },
        ],
    },
    MaskPreviewOverlay: {
        id: "mask_prev_ov", title: "Overlay Inspection Mode", minW: 310, height: 90,
        segs: [
            { widget: "display_mode", items: [["overlay", "Overlay"], ["mask_only", "Mask"], ["side_by_side", "A|B"], ["checkerboard", "Alpha"], ["edge_highlight", "Edge"]] },
        ],
        presets: [
            ["Violet", { overlay_color_r: 0.62, overlay_color_g: 0.36, overlay_color_b: 1.0, opacity: 0.45 }],
            ["Crimson", { overlay_color_r: 1.0, overlay_color_g: 0.16, overlay_color_b: 0.33, opacity: 0.45 }],
            ["Emerald", { overlay_color_r: 0.2, overlay_color_g: 0.9, overlay_color_b: 0.5, opacity: 0.4 }],
        ],
        toggles: [["show_bbox", "BBox"]],
    },
    MaskFailureExplainerMEC: {
        id: "mask_fail_exp", title: "Auto-Fix Preview Mode", minW: 310, height: 84,
        segs: [
            { widget: "preview_fix", items: [["none", "Off"], ["auto", "Auto"], ["fill_holes", "Holes"], ["remove_specks", "Specks"]] },
            { widget: "preview_fix", items: [["close_gaps", "Gaps"], ["smooth_edges", "Smooth"], ["dilate", "Dilate"], ["erode", "Erode"]] },
        ],
    },
    TilePlanMEC: {
        id: "tile_plan", title: "Tiled Planner & Blending", minW: 310, height: 112,
        segs: [
            { widget: "mode", items: [["tile size", "By Size"], ["tile count", "By Grid"]] },
            { widget: "blend", items: [["cosine", "Cosine"], ["linear", "Linear"], ["none", "None"]] },
        ],
        presets: [
            ["512", { tile_size: 512, overlap: 64 }],
            ["768", { tile_size: 768, overlap: 96 }],
            ["1024", { tile_size: 1024, overlap: 128 }],
            ["2×2", { mode: "tile count", rows: 2, cols: 2 }],
            ["3×3", { mode: "tile count", rows: 3, cols: 3 }],
        ],
        toggles: [["content_aware", "Content Aware"]],
    },
    ImageBatchSliceMEC: {
        id: "batch_slice", title: "Batch Frame Slice Mode", minW: 310, height: 84,
        segs: [
            { widget: "mode", items: [["range", "Range"], ["first frame", "First"], ["middle frame", "Mid"], ["last frame", "Last"]] },
            { widget: "mode", items: [["frame at index", "At Idx"], ["split at index", "Split Idx"], ["split at ratio", "Split %"], ["ranges", "Ranges"]] },
        ],
    },
    OpticalFlowMEC: {
        id: "opt_flow", title: "Optical Flow Engine", minW: 300, height: 64,
        segs: [
            { widget: "flow_backend", items: [
                ["auto (RAFT, else Lucas-Kanade)", "RAFT Auto"],
                ["classical DIS (OpenCV, no weights, approximate)", "DIS Fast"],
                ["classical Farneback (OpenCV, no weights, approximate)", "Farneback"],
            ] },
        ],
    },
    C2C_FreqEnergyCFG: {
        id: "freq_cfg", title: "Frequency & Energy CFG", minW: 300, height: 98,
        segs: [
            { widget: "band_split", items: [["gaussian", "Gaussian"], ["fft", "FFT Spectral"]] },
            { widget: "energy_mode", items: [["off", "Off"], ["global", "Global"], ["per_channel", "Per-Chan"]] },
        ],
        toggles: [["energy_robust", "Robust Energy"]],
    },
    FrequencyCombineMEC: {
        id: "freq_comb", title: "Frequency Recombine Mode", minW: 270, height: 78,
        segs: [{ widget: "mode", items: [["Divide", "Divide"], ["Subtract", "Subtract"]] }],
        toggles: [["linear", "Linear 32f"]],
    },
    IdentityLockMEC: {
        id: "id_lock", title: "Identity Drift Lock", minW: 280, height: 74,
        presets: [
            ["Subtle", { strength: 0.6, corrections: 1 }],
            ["Balanced", { strength: 1.0, corrections: 2 }],
            ["Hard Lock", { strength: 1.0, corrections: 4 }],
        ],
        toggles: [["want_drift_map", "Drift Map"], ["track_protect", "Track Protect"]],
    },
    SemanticSegmentMEC: {
        id: "sem_seg", title: "SegFormer Target", minW: 290, height: 84,
        segs: [{ widget: "model_name", items: [["segformer_clothes", "Clothes"], ["segformer_face", "Face Parts"]] }],
        toggles: [["invert", "Invert"], ["keep_model_loaded", "Keep VRAM"], ["allow_download", "Auto DL"], ["class_report", "Report"]],
    },
    LocateAnythingGroundingMEC: {
        id: "locate_ground", title: "Grounding Speed & Device", minW: 290, height: 96,
        segs: [
            { widget: "generation_mode", items: [["fast", "Fast"], ["hybrid", "Hybrid"], ["slow", "Accurate"]] },
            { widget: "device", items: [["cuda", "CUDA"], ["cpu", "CPU"]] },
        ],
        toggles: [["allow_download", "Auto Download"]],
    },
    ImageStatsProbeMEC: {
        id: "img_stats", title: "Scope & QA Checks", minW: 290, height: 84,
        segs: [{ widget: "scope", items: [["none", "Off"], ["histogram", "Hist"], ["waveform", "Wave"], ["rgb parade", "Parade"]] }],
        toggles: [["fail_on_corrupt", "Fail Corrupt"], ["temporal_check", "Temporal QA"]],
    },
    ConditionalSwitchMEC: {
        id: "cond_switch", title: "Switch Routing Source", minW: 290, height: 96,
        segs: [
            { widget: "source", items: [["condition", "Bool"], ["compare", "Compare"], ["index", "Index"]] },
            { widget: "compare_as", items: [["auto", "Auto"], ["number", "Num"], ["text", "Text"], ["boolean", "Bool"]] },
        ],
        toggles: [["condition", "Condition = True"]],
    },
    PARResqueezeMEC: {
        id: "par_resq", title: "Resqueeze Filter", minW: 270, height: 60,
        segs: [{ widget: "filter", items: [["bicubic", "Bicubic"], ["bilinear", "Bilinear"], ["area", "Area"], ["nearest", "Nearest"]] }],
    },
    AudioReverserMEC: {
        id: "audio_rev", title: "Audio Reverse Mode", minW: 270, height: 60,
        segs: [{ widget: "reverse_mode", items: [["reverse", "Raw Reverse"], ["grain_reverse (keeps note attacks)", "Grain Reverse"]] }],
    },
    VAEMergeMEC: {
        id: "vae_merge", title: "VAE Merge & Validation", minW: 300, height: 102,
        segs: [
            { widget: "device", items: [["auto", "Auto"], ["cuda", "CUDA"], ["cpu", "CPU"]] },
            { widget: "validation", items: [["off", "Off"], ["report", "Report"], ["block_on_regression", "Block Regress"]] },
        ],
        toggles: [["use_blocks", "Per-Block"], ["auto_alpha", "Auto Alpha"], ["dry_run", "Dry Run"]],
    },
    SAMModelLoaderMEC: {
        id: "sam_loader", title: "SAM Loader Precision & Device", minW: 300, height: 106,
        segs: [
            { widget: "model_type", items: [["auto", "Auto"], ["sam2.1", "SAM 2.1"], ["sam3", "SAM 3"]] },
            { widget: "dtype", items: [["float16", "FP16"], ["bfloat16", "BF16"], ["float32", "FP32"]] },
        ],
        toggles: [["offload_to_cpu", "CPU Offload"], ["allow_download", "Auto DL"]],
    },
    TextTemplateMEC: {
        id: "txt_tpl", title: "Template Engine", minW: 250, height: 58,
        segs: [{ widget: "engine", items: [["format", "Python Format"], ["extended", "Extended"]] }],
    },
    C2C_ClusterStatus: {
        id: "cluster_stat", title: "Cluster Target", minW: 300, height: 84,
        segs: [{ widget: "backend", items: [["all", "All"], ["local-selftest", "Local"], ["lan-workstation", "LAN"], ["aks-h100-pool", "H100"], ["runpod-pod", "RunPod"]] }],
        toggles: [["telemetry", "Live Telemetry"]],
    },
};

// ── 7. Universal Smart Pill Fallback for ANY remaining naked C2C / MEC node ──────────────────

function isC2CNode(nodeData) {
    const mod = String(nodeData?.python_module || "");
    const cat = String(nodeData?.category || "");
    const nm = String(nodeData?.name || "");
    if (/ObsidianImage|3d-Crazy-Exp/i.test(mod) || /^Obsidian|^C3D_/.test(nm)) return false;
    return /CustomNodePacks|MiniMax-H3-Suite/i.test(mod)
        || /^(C2C|MEC|🐺|Olm|VFX)/i.test(cat)
        || /(C2C|MEC)$/.test(nm);
}

const LAYOUT_ONLY_WIDGETS = new Set(["_c2c_layout_sections", "c2c_sections", "c2c-sections", "c2c_open_editor"]);
const BESPOKE_SUITE_OWNED = new Set([
    "LoadImageC2C", "SaveImageC2C", "ImageResizeC2C", "ImageCropRotatePadC2C",
    "MaskByTouchC2C", "MaskByNameC2C", "RealignToSourceC2C", "ImageToolboxC2C",
    "LaMaInpaintC2C", "EditLockC2C", "EditLockRestoreC2C", "ColorMatchC2C",
    "KeepDetailC2C", "ImageMaskEditorC2C", "LoadVideoC2C", "SaveVideoC2C",
    "VideoComparerC2C", "MaskOpsMEC",
]);

function attachUniversalSmartBar(node) {
    if (node.__c2cDeckAttached || node.__c2cSmartBar) return;
    const nt = node?.comfyClass || node?.type || "";
    if (BESPOKE_SUITE_OWNED.has(nt)) return;
    // Skip only if node already has a real studio DOM widget (ignore collapsible section-bar widgets)
    const hasStudioDom = (node.widgets || []).some((w) => {
        if (!w) return false;
        const n = String(w.name || "");
        if (LAYOUT_ONLY_WIDGETS.has(n)) return false;
        return w.type === "custom" || Boolean(w.element) || /^c2c_/i.test(n);
    });
    if (hasStudioDom) return;
    const ws = node.widgets || [];
    // Find first compact combo (2..5 short choices) OR up to 4 boolean toggles
    const primaryCombo = ws.find((w) =>
        w && !w.hidden && w.type === "combo" && Array.isArray(w.options?.values)
        && w.options.values.length >= 2 && w.options.values.length <= 5
        && w.options.values.every((v) => String(v).length <= 22)
    );
    const bools = ws.filter((w) => w && !w.hidden && w.type === "toggle").slice(0, 4);
    if (!primaryCombo && bools.length < 2) return;

    node.__c2cSmartBar = true;
    ensureDeckStyles();
    const root = mkEl("div", "c2c-dk");
    let h = 16;
    if (primaryCombo) {
        const items = primaryCombo.options.values.map((v) => [v, String(v).replace(/_/g, " ")]);
        const seg = mkSegRow(node, primaryCombo.name, items);
        root.appendChild(seg.el);
        h += 29;
    }
    if (bools.length) {
        const t = mkToggleChips(node, bools.map((w) => [w.name, String(w.name).replace(/_/g, " ")]));
        root.appendChild(t.el);
        h += 26;
    }
    mountDeck(node, "c2c_smart_bar", root, 250, h);
}

// ── Extension Registration ───────────────────────────────────────────────────────────────────

const BESPOKE = {
    OpticalLensDistortC2C: attachOpticalLensStudio,
    OpticalDefocusProC2C: attachOpticalDefocusStudio,
    FaceCropProC2C: attachFaceCropStudio,
    PromptLibraryC2C: attachPromptLibraryStudio,
    ControlAOVC2C: attachControlAOVStudio,
};

(__c2cLazyExtDef = {
    name: "C2C.StudioDeck",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (!name) return;
        const bespoke = BESPOKE[name];
        const deck = DECK_SPECS[name];
        const fallback = !bespoke && !deck && isC2CNode(nodeData);
        if (!bespoke && !deck && !fallback) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (bespoke) bespoke(this);
            else if (deck) attachDeclarativeDeck(this, deck);
            else if (fallback) queueMicrotask(() => attachUniversalSmartBar(this));
            return r;
        };

        // N7: re-sync all studio deck segment/toggle highlights after workflow load & widget_migration
        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure?.apply(this, arguments);
            const runSync = () => {
                for (const fn of (this.__c2cDeckSyncers || [])) {
                    try { fn(); } catch (_) {}
                }
            };
            runSync();
            setTimeout(runSync, 0);
            return r;
        };
    },
});
export const extensionDef = __c2cLazyExtDef;
