/**
 * MaskPlacementMEC — placement quad editor widget.
 *
 * Drag the alpha into place on the anchor frame with a real 4-corner quad:
 *   drag inside      move
 *   drag a corner    free perspective warp
 *   drag an edge mid uniform-ish scale on that axis
 *   drag the rotate  handle above the quad -> rotate about the centre
 *   Shift + corner   uniform scale about the centre (keeps the shape square-ish)
 *   R                reset to a centred quad
 *   F                fit the quad to the frame
 *
 * Writes `placement_json` = {"corners":[[x,y] TL,TR,BR,BL], "feather":px}
 * in ANCHOR-FRAME PIXEL coordinates — exactly what mask_placement.py parses.
 *
 * The backdrop comes from the node's own `ui.mp_preview` payload (queue once
 * to populate it), same transport as pose_gaze_viewer.
 */
import { app } from "../../scripts/app.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { ensureC2CKit } from "./_c2c_ui_kit.js";
import { C } from "./_c2c_theme.js";
import { openEditor, registerWindowEditor, addOpenEditorButton } from "./c2c_ui/editor.js";

const TARGET = "MaskPlacementMEC";
const HANDLE_R = 7;           // corner hit radius (screen px)
const ROT_OFFSET = 34;        // rotate handle distance above the top edge

// DOM uses var() for live theme; canvas reads C.* at draw time.
const COLOR = {
    line: "var(--c2c-blueAction)",
    corner: "var(--c2c-cyanBright)",
    mid: "var(--c2c-green)",
    rot: "var(--c2c-yellow)",
    text: "var(--c2c-fg)",
    sub: "var(--c2c-overlay1)",
    bg: "var(--c2c-bg2)",
};

// Canvas2D can't parse var() — resolve DOM-facing keys to literals once.
(() => {
    let cs; try { cs = getComputedStyle(document.documentElement); } catch (_) { return; }
    const FB = { "--c2c-blueAction": "rgb(91, 141, 239)", "--c2c-cyanBright": "rgb(127, 212, 242)", "--c2c-green": "rgb(166, 227, 161)",
        "--c2c-yellow": "rgb(249, 226, 175)", "--c2c-fg": "rgb(205, 214, 244)", "--c2c-overlay1": "rgb(127, 132, 156)", "--c2c-bg2": "rgb(24, 24, 37)" };
    for (const k in COLOR) {
        const m = String(COLOR[k]).match(/var\(\s*(--[a-z0-9-]+)\s*\)/i);
        if (!m) continue;
        COLOR[k] = ((cs.getPropertyValue(m[1]) || "").trim()) || FB[m[1]] || "rgb(205, 214, 244)";
    }
})();

function _clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

// Anchor-frame size + backdrop are shared by the on-node panel and the editor window (one per node).
function sharedOf(node) {
    return (node._mpShared ??= { srcW: 512, srcH: 512, bdImg: null, statusText: "", panels: new Set() });
}

/**
 * The quad editor panel. io.read() returns the placement JSON string, io.write(str) stores it; the on-node panel
 * writes the widget directly, the editor window writes a working copy that only reaches the widget on Save.
 */
function buildQuadPanel(node, io) {
    const sh = sharedOf(node);
    const wFeather = () => node.widgets?.find((w) => w.name === "feather_px");
    // A28: placement_json (the editor writes it) is hidden by js/_c2c_node_layout.js, the node's one visibility
    // owner (c2c_hidden in nodes/mask_placement.py); its value stays live and saved.

    const root = document.createElement("div");
    root.className = "c2ck-panel";
    root.style.cssText =
        "width:100%;height:100%;display:flex;flex-direction:column;gap:6px;" +
        "min-height:0;box-sizing:border-box;padding:6px;background:" + COLOR.bg + ";";

    // ── toolbar ──────────────────────────────────────────────────────
    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;gap:6px;align-items:center;flex:0 0 auto;flex-wrap:wrap;";
    const mkBtn = (label, title, fn) => {
        const b = document.createElement("button");
        b.className = "c2ck-btn";
        b.textContent = label;
        b.title = title;
        b.onclick = (e) => { e.preventDefault(); e.stopPropagation(); fn(); };
        bar.appendChild(b);
        return b;
    };
    mkBtn("Reset", "Reset the quad to a centred rectangle (R)", () => { resetQuad(); commit(); render(); });
    mkBtn("Fit", "Stretch the quad to the whole frame (F)", () => { fitQuad(); commit(); render(); });
    const status = document.createElement("span");
    status.className = "c2ck-pill";
    status.textContent = "queue once for the backdrop";
    bar.appendChild(status);
    root.appendChild(bar);

    // ── canvas ───────────────────────────────────────────────────────
    const stage = document.createElement("div");
    stage.style.cssText = "position:relative;flex:1 1 auto;min-height:120px;overflow:hidden;border-radius:5px;";
    const cvs = document.createElement("canvas");
    // L9.493 r2 (D5): absolute, so the canvas's pixel size never feeds back into the stage height. In-flow it
    // grew the stage on every ResizeObserver pass under Nodes 2.0 (panel 618 px in a 260 px slot, Open editor on top).
    cvs.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:crosshair;";
    stage.appendChild(cvs);
    root.appendChild(stage);
    const ctx = cvs.getContext("2d");

    // ── state ────────────────────────────────────────────────────────
    let srcW = sh.srcW, srcH = sh.srcH;   // anchor-frame pixel dims
    let bdImg = sh.bdImg;                 // backdrop Image
    let corners = null;               // [[x,y] x4] in SOURCE pixel coords
    let drag = null;                  // {kind:'move'|'corner'|'mid'|'rot', idx, ...}
    let hover = -1;
    let raf = 0;

    function resetQuad() {
        const w = srcW * 0.3, h = srcH * 0.3;
        const cx = srcW * 0.5, cy = srcH * 0.5;
        corners = [[cx - w, cy - h], [cx + w, cy - h], [cx + w, cy + h], [cx - w, cy + h]];
    }
    function fitQuad() {
        corners = [[0, 0], [srcW, 0], [srcW, srcH], [0, srcH]];
    }

    function load() {
        let ok = false;
        try {
            const raw = io.read();
            if (raw && String(raw).trim()) {
                const d = JSON.parse(raw);
                if (Array.isArray(d?.corners) && d.corners.length === 4) {
                    corners = d.corners.map((p) => [Number(p[0]) || 0, Number(p[1]) || 0]);
                    ok = true;
                }
            }
        } catch (_) { /* fall through to default */ }
        if (!ok) resetQuad();
    }

    function commit() {
        if (!corners) return;
        const payload = {
            corners: corners.map((p) => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]),
            feather: Number(wFeather()?.value ?? 6),
        };
        io.write(JSON.stringify(payload));
    }

    // ── coordinate mapping (source px <-> canvas px, letterboxed) ────
    let map = { ox: 0, oy: 0, s: 1 };
    function computeMap() {
        const cw = cvs.width, ch = cvs.height;
        const s = Math.min(cw / srcW, ch / srcH);
        map = { ox: (cw - srcW * s) / 2, oy: (ch - srcH * s) / 2, s };
    }
    const toScreen = (p) => [map.ox + p[0] * map.s, map.oy + p[1] * map.s];
    const toSource = (x, y) => [(x - map.ox) / map.s, (y - map.oy) / map.s];

    function evtCanvas(e) {
        const r = cvs.getBoundingClientRect();
        return [(e.clientX - r.left) * (cvs.width / r.width),
                (e.clientY - r.top) * (cvs.height / r.height)];
    }

    function centroid() {
        return [(corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) / 4,
                (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) / 4];
    }
    function midpoints() {
        return corners.map((p, i) => {
            const q = corners[(i + 1) % 4];
            return [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];
        });
    }
    function rotHandle() {
        const m = midpoints()[0];              // top edge midpoint
        const c = centroid();
        const dx = m[0] - c[0], dy = m[1] - c[1];
        const len = Math.hypot(dx, dy) || 1;
        const off = ROT_OFFSET / Math.max(map.s, 1e-3);
        return [m[0] + (dx / len) * off, m[1] + (dy / len) * off];
    }

    function pointInQuad(px, py) {
        let inside = false;
        for (let i = 0, j = 3; i < 4; j = i++) {
            const xi = corners[i][0], yi = corners[i][1];
            const xj = corners[j][0], yj = corners[j][1];
            if ((yi > py) !== (yj > py) &&
                px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi) inside = !inside;
        }
        return inside;
    }

    function hitTest(cx, cy) {
        const near = (sp) => Math.hypot(sp[0] - cx, sp[1] - cy) <= HANDLE_R + 2;
        const rh = toScreen(rotHandle());
        if (near(rh)) return { kind: "rot" };
        for (let i = 0; i < 4; i++) if (near(toScreen(corners[i]))) return { kind: "corner", idx: i };
        const mids = midpoints();
        for (let i = 0; i < 4; i++) if (near(toScreen(mids[i]))) return { kind: "mid", idx: i };
        const sp = toSource(cx, cy);
        if (pointInQuad(sp[0], sp[1])) return { kind: "move" };
        return null;
    }

    // ── pointer handling ─────────────────────────────────────────────
    cvs.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.stopPropagation(); e.preventDefault();
        const [cx, cy] = evtCanvas(e);
        const hit = hitTest(cx, cy);
        if (!hit) return;
        try { cvs.setPointerCapture(e.pointerId); } catch (_) {}
        drag = {
            ...hit,
            start: toSource(cx, cy),
            orig: corners.map((p) => [p[0], p[1]]),
            origC: centroid(),
        };
    });

    cvs.addEventListener("pointermove", (e) => {
        const [cx, cy] = evtCanvas(e);
        if (!drag) {
            const h = hitTest(cx, cy);
            const nh = h ? (h.kind === "move" ? 100 : (h.idx ?? 0)) : -1;
            cvs.style.cursor = !h ? "crosshair"
                : h.kind === "move" ? "grab"
                : h.kind === "rot" ? "alias" : "pointer";
            if (nh !== hover) { hover = nh; render(); }
            return;
        }
        e.stopPropagation(); e.preventDefault();
        const now = toSource(cx, cy);
        const dx = now[0] - drag.start[0], dy = now[1] - drag.start[1];

        if (drag.kind === "move") {
            corners = drag.orig.map((p) => [p[0] + dx, p[1] + dy]);
        } else if (drag.kind === "corner") {
            if (e.shiftKey) {
                // Uniform scale about the centre.
                const c = drag.origC;
                const d0 = Math.hypot(drag.orig[drag.idx][0] - c[0], drag.orig[drag.idx][1] - c[1]) || 1;
                const d1 = Math.hypot(now[0] - c[0], now[1] - c[1]);
                const k = _clamp(d1 / d0, 0.05, 20);
                corners = drag.orig.map((p) => [c[0] + (p[0] - c[0]) * k, c[1] + (p[1] - c[1]) * k]);
            } else {
                corners = drag.orig.map((p, i) => (i === drag.idx ? [p[0] + dx, p[1] + dy] : [p[0], p[1]]));
            }
        } else if (drag.kind === "mid") {
            // Move the two corners of that edge together.
            const a = drag.idx, b = (drag.idx + 1) % 4;
            corners = drag.orig.map((p, i) =>
                (i === a || i === b) ? [p[0] + dx, p[1] + dy] : [p[0], p[1]]);
        } else if (drag.kind === "rot") {
            const c = drag.origC;
            const a0 = Math.atan2(drag.start[1] - c[1], drag.start[0] - c[0]);
            const a1 = Math.atan2(now[1] - c[1], now[0] - c[0]);
            const t = a1 - a0, cs = Math.cos(t), sn = Math.sin(t);
            corners = drag.orig.map((p) => {
                const px = p[0] - c[0], py = p[1] - c[1];
                return [c[0] + px * cs - py * sn, c[1] + px * sn + py * cs];
            });
        }
        render();
    });

    const endDrag = (e) => {
        if (!drag) return;
        drag = null;
        try { cvs.releasePointerCapture(e.pointerId); } catch (_) {}
        commit();
        render();
    };
    cvs.addEventListener("pointerup", endDrag);
    cvs.addEventListener("pointercancel", endDrag);

    // L9.462 (audit defect 7): the listener sits on the focused editor canvas (tabIndex 0), so it never sees keys
    // typed into inputs. A handled key is consumed so ComfyUI's window keybindings (R = refresh node defs, F = fit
    // view) do not fire as well; modified keys (Ctrl+R, Alt+F, ...) are left alone.
    cvs.addEventListener("keydown", (e) => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        let handled = true;
        if (e.key === "r" || e.key === "R") { resetQuad(); commit(); render(); }
        else if (e.key === "f" || e.key === "F") { fitQuad(); commit(); render(); }
        else handled = false;
        if (handled) { e.preventDefault(); e.stopPropagation(); }
    });
    cvs.tabIndex = 0;

    // ── render ───────────────────────────────────────────────────────
    function render() {
        if (raf) return;
        raf = requestAnimationFrame(() => {
            raf = 0;
            try { draw(); } catch (err) { __c2cReport?.("MaskPlacement.render", err, "mask_placement_editor"); }
        });
    }

    function draw() {
        const r = stage.getBoundingClientRect();
        const w = Math.max(64, Math.floor(r.width)), h = Math.max(64, Math.floor(r.height));
        if (cvs.width !== w || cvs.height !== h) { cvs.width = w; cvs.height = h; }
        computeMap();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = COLOR.bg;
        ctx.fillRect(0, 0, w, h);

        // backdrop
        if (bdImg && bdImg.complete && bdImg.naturalWidth) {
            ctx.drawImage(bdImg, map.ox, map.oy, srcW * map.s, srcH * map.s);
        } else {
            // checkerboard empty state + hint
            const t = 16;
            for (let y = 0; y < h; y += t) {
                for (let x = 0; x < w; x += t) {
                    ctx.fillStyle = ((x / t + y / t) & 1) ? C.bg3 : C.bg2;
                    ctx.fillRect(x, y, t, t);
                }
            }
            ctx.fillStyle = COLOR.sub;
            ctx.font = "12px ui-sans-serif,system-ui";
            ctx.textAlign = "center";
            ctx.fillText("Queue once to load the anchor frame", w / 2, h / 2 - 8);
            ctx.fillText("then drag the quad to place your mask", w / 2, h / 2 + 10);
            ctx.textAlign = "left";
        }
        if (!corners) return;

        // quad
        const sp = corners.map(toScreen);
        ctx.beginPath();
        ctx.moveTo(sp[0][0], sp[0][1]);
        for (let i = 1; i < 4; i++) ctx.lineTo(sp[i][0], sp[i][1]);
        ctx.closePath();
        ctx.globalAlpha = 0.10;
        ctx.fillStyle = COLOR.line; ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = COLOR.line; ctx.lineWidth = 2; ctx.stroke();

        // rotate handle
        const rh = toScreen(rotHandle());
        const tm = toScreen(midpoints()[0]);
        ctx.globalAlpha = 0.55;
        ctx.strokeStyle = COLOR.line; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(tm[0], tm[1]); ctx.lineTo(rh[0], rh[1]); ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.beginPath(); ctx.arc(rh[0], rh[1], HANDLE_R - 1, 0, Math.PI * 2);
        ctx.fillStyle = COLOR.rot; ctx.fill();
        ctx.strokeStyle = "rgba(0,0,0,0.6)"; ctx.stroke();

        // edge midpoints
        ctx.fillStyle = COLOR.mid;
        for (const m of midpoints().map(toScreen)) {
            ctx.beginPath(); ctx.arc(m[0], m[1], HANDLE_R - 2, 0, Math.PI * 2); ctx.fill();
            ctx.strokeStyle = "rgba(0,0,0,0.6)"; ctx.lineWidth = 1; ctx.stroke();
        }
        // corners
        for (const p of sp) {
            ctx.beginPath(); ctx.arc(p[0], p[1], HANDLE_R, 0, Math.PI * 2);
            ctx.fillStyle = COLOR.corner; ctx.fill();
            ctx.strokeStyle = "rgba(0,0,0,0.65)"; ctx.lineWidth = 1.5; ctx.stroke();
        }
    }

    const ro = new ResizeObserver(() => render());
    ro.observe(stage);

    // ── L9.450 #13: Multi-Frame Re-Anchor Keyframes + Drift Timeline Strip ──────
    const wReanchor = () => node.widgets?.find((w) => w.name === "reanchor_keyframes_json");
    const wAnchorF = () => node.widgets?.find((w) => w.name === "anchor_frame");
    const driftBar = document.createElement("div");
    driftBar.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:4px 6px;border-top:1px solid var(--cu-edge);background:var(--cu-ground);font:500 11px/1.25 ui-monospace,monospace;color:var(--cu-ink-soft)";
    const kfRow = document.createElement("div");
    kfRow.style.cssText = "display:flex;align-items:center;gap:4px;flex-wrap:wrap";
    const kfLbl = document.createElement("span");
    kfLbl.textContent = "Re-anchor f:";
    kfLbl.style.color = "var(--cu-ink-dim)";
    const kfInput = document.createElement("input");
    kfInput.type = "number";
    kfInput.min = "0";
    kfInput.step = "1";
    kfInput.value = "10";
    kfInput.style.cssText = "width:48px;padding:1px 4px;border-radius:3px;border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink);font:600 11px ui-monospace,monospace";
    const kfAddBtn = document.createElement("button");
    kfAddBtn.type = "button";
    kfAddBtn.textContent = "+ Keyframe Quad";
    kfAddBtn.style.cssText = "padding:2px 6px;border-radius:4px;cursor:pointer;border:1px solid rgba(225, 29, 72,.55);background:rgba(225, 29, 72,.16);color:var(--cu-ink);font:600 11px ui-monospace,monospace";
    const kfNote = document.createElement("span");
    kfNote.style.cssText = "font-size:11px;color:var(--cu-series-4)";
    const kfChips = document.createElement("div");
    kfChips.style.cssText = "display:flex;align-items:center;gap:4px;flex-wrap:wrap";
    const driftCvs = document.createElement("canvas");
    driftCvs.style.cssText = "width:100%;height:30px;display:none;border-radius:4px;background:var(--cu-ground);border:1px solid var(--cu-edge)";
    kfRow.append(kfLbl, kfInput, kfAddBtn, kfNote);
    driftBar.append(kfRow, kfChips, driftCvs);
    root.appendChild(driftBar);
    for (const el of [kfInput, kfAddBtn]) el.addEventListener("pointerdown", (e) => e.stopPropagation());

    function readReanchors() {
        const raw = String(wReanchor()?.value || "").trim();
        if (!raw) return [];
        try {
            const arr = JSON.parse(raw);
            return Array.isArray(arr) ? arr.filter((x) => x && typeof x.frame === "number" && Array.isArray(x.corners) && x.corners.length === 4) : [];
        } catch (_) { return []; }
    }
    function writeReanchors(list) {
        const w = wReanchor();
        if (!w) return;
        const sorted = [...list].sort((a, b) => a.frame - b.frame);
        w.value = sorted.length ? JSON.stringify(sorted) : "";
        w.callback?.(w.value);
        node.graph?.setDirtyCanvas?.(true, true);
        renderDriftUI();
    }
    function renderDriftUI() {
        const list = readReanchors();
        kfChips.innerHTML = "";
        for (const item of list) {
            const chip = document.createElement("span");
            chip.style.cssText = "display:inline-flex;align-items:center;gap:3px;padding:1px 5px;border-radius:3px;border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink);cursor:pointer";
            chip.title = "Click to load this re-anchor quad onto the canvas";
            const t = document.createElement("span");
            t.textContent = `f${item.frame}`;
            t.onclick = (e) => {
                e.stopPropagation();
                corners = item.corners.map((p) => [Number(p[0]) || 0, Number(p[1]) || 0]);
                kfInput.value = String(item.frame);
                kfNote.textContent = `Loaded f${item.frame} quad`;
                render();
            };
            const x = document.createElement("button");
            x.type = "button";
            x.textContent = "×";
            x.style.cssText = "border:0;background:transparent;color:var(--cu-series-4);cursor:pointer;padding:0 2px;font-weight:700";
            x.onclick = (e) => {
                e.stopPropagation();
                writeReanchors(list.filter((k) => k.frame !== item.frame));
            };
            chip.append(t, x);
            kfChips.appendChild(chip);
        }
        const dr = sh.drift;
        if (dr && Array.isArray(dr.drift_est_px) && dr.drift_est_px.length) {
            driftCvs.style.display = "block";
            const W = Math.max(180, Math.round(driftCvs.getBoundingClientRect().width || 300));
            const H = 30;
            if (driftCvs.width !== W || driftCvs.height !== H) { driftCvs.width = W; driftCvs.height = H; }
            const dctx = driftCvs.getContext("2d");
            if (dctx) {
                dctx.clearRect(0, 0, W, H);
                const vals = dr.drift_est_px.map((v) => Number(v) || 0);
                const thr = Number(dr.threshold_px || 6);
                const peak = Math.max(thr * 1.4, ...vals, 1);
                const ty = H - 3 - (thr / peak) * (H - 6);
                dctx.strokeStyle = "rgba(255,190,92,0.5)";
                dctx.setLineDash([3, 3]);
                dctx.beginPath(); dctx.moveTo(0, ty); dctx.lineTo(W, ty); dctx.stroke();
                dctx.setLineDash([]);
                dctx.beginPath();
                vals.forEach((v, i) => {
                    const px = (i / Math.max(1, vals.length - 1)) * W;
                    const py = H - 3 - (v / peak) * (H - 6);
                    if (i === 0) dctx.moveTo(px, py); else dctx.lineTo(px, py);
                });
                dctx.strokeStyle = "rgb(155, 92, 255)"; dctx.lineWidth = 1.4; dctx.stroke();
                const samFrames = new Set();
                for (const sr of dr.sam_reprompts || dr.sam_reprompt || []) {
                    const sf = typeof sr === "object" ? Number(sr.frame) : Number(sr);
                    if (Number.isFinite(sf)) samFrames.add(sf);
                }
                for (const rf of dr.reanchored || []) {
                    const f = typeof rf === "object" ? Number(rf.frame) : Number(rf);
                    if (!Number.isFinite(f)) continue;
                    if (typeof rf === "object" && rf.sam) samFrames.add(f);
                    const px = (f / Math.max(1, vals.length - 1)) * W;
                    dctx.fillStyle = "rgb(192, 132, 252)"; dctx.fillRect(px - 1, 0, 2, H);
                }
                for (const sf of samFrames) {
                    const px = Math.max(4, Math.min(W - 4, (sf / Math.max(1, vals.length - 1)) * W));
                    dctx.fillStyle = "rgb(244, 63, 94)";
                    dctx.fillRect(px - 1, 0, 2, H);
                    dctx.beginPath();
                    dctx.moveTo(px, 2); dctx.lineTo(px + 4, 6); dctx.lineTo(px, 10); dctx.lineTo(px - 4, 6);
                    dctx.closePath();
                    dctx.fillStyle = "rgb(253, 164, 175)"; dctx.fill();
                    dctx.strokeStyle = "rgb(126, 34, 206)"; dctx.lineWidth = 1; dctx.stroke();
                }
                for (const ff of dr.reanchor_failed_frames || []) {
                    const f = typeof ff === "object" ? Number(ff.frame) : Number(ff);
                    if (!Number.isFinite(f)) continue;
                    const px = (f / Math.max(1, vals.length - 1)) * W;
                    dctx.fillStyle = "rgb(255, 42, 85)"; dctx.fillRect(px - 1.5, 0, 3, H);
                }
                for (const sf of dr.sam_failed || []) {
                    const f = typeof sf === "object" ? Number(sf.frame) : Number(sf);
                    if (!Number.isFinite(f)) continue;
                    const px = (f / Math.max(1, vals.length - 1)) * W;
                    dctx.fillStyle = "rgba(255, 42, 85, 0.7)"; dctx.fillRect(px - 1, H - 7, 2, 7);
                }
                if (samFrames.size) {
                    dctx.fillStyle = "rgb(255, 228, 233)";
                    dctx.font = "700 11px ui-monospace,monospace";
                    dctx.fillText(`SAM×${samFrames.size}`, 4, 9);
                }
            }
        } else {
            driftCvs.style.display = "none";
        }
    }
    kfAddBtn.onclick = (e) => {
        e.stopPropagation();
        const f = Math.max(0, Math.round(Number(kfInput.value) || 0));
        const anchor = Math.round(Number(wAnchorF()?.value ?? 0));
        if (f === anchor) {
            kfNote.textContent = `f${f} is anchor_frame (use main quad)`;
            return;
        }
        kfNote.textContent = "";
        const rounded = (corners || []).map((p) => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]);
        const next = readReanchors().filter((k) => k.frame !== f);
        next.push({ frame: f, corners: rounded });
        writeReanchors(next);
    };

    // Called when a run brings a new anchor frame / size (shared state already updated).
    function sync() {
        const sizeChanged = sh.srcW !== srcW || sh.srcH !== srcH;
        srcW = sh.srcW; srcH = sh.srcH; bdImg = sh.bdImg;
        if (sizeChanged) { const raw = io.read(); if (!raw || !String(raw).trim()) resetQuad(); }
        if (sh.statusText) { status.textContent = sh.statusText; status.className = "c2ck-pill on"; }
        renderDriftUI();
        render();
    }
    function destroy() {
        sh.panels.delete(api);
        try { ro.disconnect(); } catch (_) {}
        if (raf) cancelAnimationFrame(raf);
    }
    const api = { root, load, render, commit, sync, destroy, focus: () => { try { cvs.focus({ preventScroll: true }); } catch (_) {} } };
    sh.panels.add(api);
    load();
    renderDriftUI();
    if (sh.statusText) { status.textContent = sh.statusText; status.className = "c2ck-pill on"; }
    return api;
}

function installEditor(node) {
    if (node._mpEditor) return;
    ensureC2CKit();

    const wPlacement = node.widgets?.find((w) => w.name === "placement_json");
    // A28: placement_json (the editor writes it) is hidden by js/_c2c_node_layout.js, the node's one visibility
    // owner (c2c_hidden in nodes/mask_placement.py); its value stays live and saved.
    const panel = buildQuadPanel(node, {
        read: () => wPlacement?.value,
        write: (v) => {
            if (!wPlacement) return;
            wPlacement.value = v;
            // Mark the graph dirty so the value is serialized with the workflow.
            node.graph?.setDirtyCanvas(true, true);
        },
    });
    const root = panel.root;
    const { load, render, commit } = panel;

    node.addDOMWidget("mask_placement_editor", "canvas", root, {
        getValue: () => "",
        setValue: () => {},
        serialize: false,
        // toolbar + a usable stage; without it the node came out 288 tall and
        // the editor got 42px - only its toolbar showed
        getMinHeight: () => 260,
    });
    // Width and height each get their floor. (It used to enforce the height
    // only when the node was ALSO narrower than 380px, so a 423px-wide node
    // kept a height that left no room for the editor.)
    if (!node.size || node.size[0] < 380 || node.size[1] < 420) {
        node.size = [Math.max(node.size?.[0] || 0, 380), Math.max(node.size?.[1] || 0, 420)];
    }

    const origExec = node.onExecuted;
    node.onExecuted = function (out) {
        origExec?.apply(this, arguments);
        try {
            const sh = sharedOf(node);
            const sz = out?.mp_size?.[0];
            if (Array.isArray(sz) && sz.length === 2) {
                sh.srcW = Number(sz[0]) || sh.srcW;
                sh.srcH = Number(sz[1]) || sh.srcH;
            }
            const b64 = out?.mp_preview?.[0];
            if (b64) {
                const im = new Image();
                im.onload = () => { sh.bdImg = im; for (const p of sh.panels) p.sync(); };
                im.src = b64;
                sh.statusText = `anchor frame ${out?.mp_anchor?.[0] ?? 0} · ${sh.srcW}×${sh.srcH}`;
            }
            const driftPayload = out?.mp_drift?.[0];
            if (driftPayload && typeof driftPayload === "object") {
                sh.drift = driftPayload;
            } else if (typeof driftPayload === "string") {
                try { sh.drift = JSON.parse(driftPayload); } catch (_) { /* ignore */ }
            }
            for (const p of sh.panels) p.sync();
        } catch (err) {
            __c2cReport?.("MaskPlacement.onExecuted", err, "mask_placement_editor");
        }
        render();
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        origRemoved?.apply(this, arguments);
        panel.destroy();
    };

    // L9.18: no commit here. With an empty placement the default quad is built for a 512 x 512 placeholder frame
    // (the real size arrives with the first run); writing it made the backend place the matte off-frame on any other
    // size (a 160 x 120 clip got corners 102..410). Empty stays empty -> the backend centres the quad on the real
    // frame; the first real edit commits in real frame pixels.
    // L9.637: show drift_sam_reprompt + drift_sam_keyframe_near only when drift_monitor is "report + re-anchor"
    const syncDriftSamWidgets = () => {
        const dm = node.widgets?.find((w) => w?.name === "drift_monitor");
        const show = /re-anchor/i.test(String(dm?.value || ""));
        for (const wName of ["drift_sam_reprompt", "drift_sam_keyframe_near"]) {
            const w = node.widgets?.find((x) => x?.name === wName);
            if (!w) continue;
            if (!show) {
                if (!w.__mpSaved) w.__mpSaved = { computeSize: w.computeSize, computeLayoutSize: w.computeLayoutSize, draw: w.draw };
                w.hidden = true;
                w.options = w.options || {};
                w.options.hidden = true;
                w.computeSize = () => [0, -4];
                w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
                w.draw = () => {};
            } else if (w.__mpSaved) {
                w.hidden = false;
                if (w.options) w.options.hidden = false;
                if (w.__mpSaved.computeSize) w.computeSize = w.__mpSaved.computeSize;
                else delete w.computeSize;
                if (w.__mpSaved.computeLayoutSize) w.computeLayoutSize = w.__mpSaved.computeLayoutSize;
                else delete w.computeLayoutSize;
                if (w.__mpSaved.draw) w.draw = w.__mpSaved.draw;
                else delete w.draw;
                delete w.__mpSaved;
            } else {
                w.hidden = false;
                if (w.options) w.options.hidden = false;
            }
        }
        node.setDirtyCanvas?.(true, true);
    };
    const wDriftMon = node.widgets?.find((w) => w?.name === "drift_monitor");
    if (wDriftMon && !wDriftMon.__mpSamHooked) {
        wDriftMon.__mpSamHooked = true;
        const origDmCb = wDriftMon.callback;
        wDriftMon.callback = function (...args) {
            const r = origDmCb?.apply(this, args);
            syncDriftSamWidgets();
            return r;
        };
    }
    syncDriftSamWidgets();

    node._mpEditor = { load, render, commit, syncDriftSamWidgets };
    // L9.493 pilot: uniform "Open editor" button, appended LAST and serialize:false (saved values never shift).
    addOpenEditorButton(node);
    setTimeout(render, 50);
}

/** L9.493 window-type editor: a large copy of the panel on a working copy; Save writes placement_json once. */
function openPlacementWindow(node) {
    let working = node.widgets?.find((w) => w.name === "placement_json")?.value ?? "";
    let ed = null;
    const panel = buildQuadPanel(node, {
        read: () => working,
        write: (v) => { if (v !== working) { working = v; ed?.setDirty(true); } },
    });
    panel.root.style.height = "100%";
    ed = openEditor({
        node,
        pack: "cnp",
        title: node.title || "Mask Placement",
        centre: panel.root,
        hints: ["Drag inside: move", "Corner: warp (Shift = uniform scale)", "Edge dot: move edge", "Top dot: rotate",
            "R reset", "F fit", "Esc cancel"],
        onSave: (live) => {
            const w = live.widgets?.find((x) => x.name === "placement_json");
            if (!w) throw new Error("this node has no placement_json widget");
            w.value = working;   // a normal edit (fires the widget callback), same as the on-node panel
            live._mpEditor?.load(); live._mpEditor?.render();
        },
        onRestore: (live) => { live._mpEditor?.load(); live._mpEditor?.render(); },
        onClose: () => panel.destroy(),
    });
    ed.el.dataset.cuPack = "cnp";
    setTimeout(() => { panel.render(); panel.focus(); }, 30);
}
registerWindowEditor(TARGET, openPlacementWindow);

// Guard so a duplicate copy of this file in another pack can't double-register.
if (!(app.extensions || []).some((e) => e?.name === "C2C.MaskPlacementEditor")) {
    app.registerExtension({
        name: "C2C.MaskPlacementEditor",
        async beforeRegisterNodeDef(nodeType, nodeData) {
            if (nodeData.name !== TARGET) return;
            const orig = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (info) {
                orig?.apply(this, arguments);
                if (this._mpEditor) {
                    this._mpEditor.load();
                    this._mpEditor.syncDriftSamWidgets?.();
                    this._mpEditor.render();
                }
            };
        },
        async nodeCreated(node) {
            if (node.comfyClass !== TARGET) return;
            try { installEditor(node); }
            catch (err) { __c2cReport?.("MaskPlacement.install", err, "mask_placement_editor"); }
        },
    });
}
