let __c2cLazyExtDef = null;
/**
 * Interactive Lone-Wolf UI for Pixaroma Pro & OlmDragCropC2C nodes:
 *  - GroupSwitchDashboardC2C: Mute / Bypass / Enable / Solo canvas groups + saved Workflow Scene Presets
 *  - RichNoteC2C: Live rendered Markdown + interactive clickable Checklists + action links
 *  - OlmDragCropC2C: Interactive drag/resize crop box with corner handles & rule-of-thirds overlay
 */
import { app } from "../../../scripts/app.js";

const ACCENTS = {
    violet: "rgb(155, 92, 255)",
    crimson: "rgb(255, 56, 92)",
    emerald: "rgb(60, 214, 130)",
    amber: "rgb(245, 166, 35)",
    cyan: "rgb(56, 217, 245)",
};

function nodesInGroup(graph, group) {
    const out = [];
    const gx = group._pos?.[0] ?? group.pos?.[0] ?? 0;
    const gy = group._pos?.[1] ?? group.pos?.[1] ?? 0;
    const gw = group._size?.[0] ?? group.size?.[0] ?? 0;
    const gh = group._size?.[1] ?? group.size?.[1] ?? 0;
    for (const n of graph?._nodes || graph?.nodes || []) {
        if (!n || !n.pos) continue;
        const cx = n.pos[0] + (n.size?.[0] || 80) * 0.5;
        const cy = n.pos[1] + (n.size?.[1] || 40) * 0.5;
        if (cx >= gx && cx <= gx + gw && cy >= gy && cy <= gy + gh) out.push(n);
    }
    return out;
}

function setGroupMode(graph, group, mode) {
    for (const n of nodesInGroup(graph, group)) n.mode = mode; // 0=On, 2=Mute, 4=Bypass
    graph?.setDirtyCanvas?.(true, true);
}

function groupModeOf(graph, group) {
    const ns = nodesInGroup(graph, group);
    if (!ns.length) return 0;
    if (ns.every((n) => n.mode === 2)) return 2;
    if (ns.every((n) => n.mode === 4)) return 4;
    if (ns.every((n) => n.mode === 0)) return 0;
    return -1; // mixed
}

// ── 1. GroupSwitchDashboardC2C ───────────────────────────────────────────────────────────────

function mountGroupDashboard(node) {
    if (node.__c2cGroupDash) return;
    node.__c2cGroupDash = true;
    const scenesW = node.widgets?.find((w) => w.name === "scenes_json");

    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:7px;border-radius:7px;"
        + "background:var(--cu-sunken);border:1px solid var(--cu-edge);color:var(--cu-ink);font:11.5px system-ui,sans-serif;box-sizing:border-box;width:100%;";

    const top = document.createElement("div");
    top.style.cssText = "display:flex;align-items:center;gap:5px;";
    const mkBtn = (txt, tip, fn) => {
        const b = document.createElement("button");
        b.type = "button"; b.textContent = txt; b.title = tip;
        b.style.cssText = "border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink-soft);border-radius:4px;"
            + "padding:2px 7px;font:600 11px ui-monospace,monospace;cursor:pointer;";
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
        return b;
    };
    const scenesRow = document.createElement("div");
    scenesRow.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;";
    const list = document.createElement("div");
    list.style.cssText = "display:flex;flex-direction:column;gap:4px;max-height:220px;overflow-y:auto;";

    const readScenes = () => {
        try { return JSON.parse(scenesW?.value || "{}"); } catch (_e) { return {}; }
    };
    const writeScenes = (obj) => {
        if (!scenesW) return;
        scenesW.value = JSON.stringify(obj);
        scenesW.callback?.(scenesW.value);
    };

    const render = () => {
        const g = node.graph || app.graph;
        const groups = g?._groups || g?.groups || [];
        list.textContent = "";
        scenesRow.textContent = "";

        const scenes = readScenes();
        for (const [sname, map] of Object.entries(scenes)) {
            const chip = mkBtn(`★ ${sname}`, "Recall saved group state (Alt+Click to delete)", () => {
                for (const grp of groups) {
                    const m = map[grp.title];
                    if (m != null) setGroupMode(g, grp, m);
                }
                render();
            });
            chip.addEventListener("click", (e) => {
                if (e.altKey) {
                    e.stopImmediatePropagation();
                    delete scenes[sname];
                    writeScenes(scenes);
                    render();
                }
            }, true);
            chip.style.borderColor = "var(--cu-accent)";
            chip.style.background = "rgba(225, 29, 72,0.16)";
            scenesRow.append(chip);
        }

        if (!groups.length) {
            const empty = document.createElement("div");
            empty.textContent = "No groups in workflow yet. Add groups to control them here.";
            empty.style.cssText = "color:var(--cu-ink-dim);font:11px ui-monospace,monospace;padding:6px 2px;";
            list.append(empty);
            return;
        }
        for (const grp of groups) {
            const row = document.createElement("div");
            row.style.cssText = "display:flex;align-items:center;gap:5px;padding:4px 6px;border-radius:5px;"
                + "background:var(--cu-panel);border:1px solid var(--cu-edge);";
            const dot = document.createElement("span");
            dot.style.cssText = `width:8px;height:8px;border-radius:50%;flex:none;background:${grp.color || "var(--cu-accent)"};`;
            const name = document.createElement("span");
            name.textContent = grp.title || "Untitled Group";
            name.style.cssText = "flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:600;";
            const cur = groupModeOf(g, grp);
            const stateBtn = (label, mode, activeColor) => {
                const b = mkBtn(label, `Set group "${grp.title}" to ${label}`, () => { setGroupMode(g, grp, mode); render(); });
                if (cur === mode) { b.style.background = activeColor; b.style.color = "var(--cu-on-accent)"; b.style.borderColor = activeColor; }
                return b;
            };
            const solo = mkBtn("Solo", "Enable ONLY this group and bypass all other groups", () => {
                for (const other of groups) setGroupMode(g, other, other === grp ? 0 : 4);
                render();
            });
            row.append(dot, name, stateBtn("On", 0, "var(--cu-ok)"), stateBtn("Byp", 4, "var(--cu-accent)"), stateBtn("Mute", 2, "var(--cu-danger)"), solo);
            list.append(row);
        }
    };

    top.append(
        mkBtn("↻ Refresh", "Re-scan workflow groups", render),
        mkBtn("All On", "Enable every group", () => {
            const g = node.graph || app.graph;
            for (const grp of g?._groups || g?.groups || []) setGroupMode(g, grp, 0);
            render();
        }),
        mkBtn("+ Save Scene", "Save current group On/Mute/Bypass state as a named preset", () => {
            const name = window.prompt("Scene preset name (e.g. Mask Pass, H3 Render):", "Scene 1");
            if (!name || !name.trim()) return;
            const g = node.graph || app.graph;
            const snap = {};
            for (const grp of g?._groups || g?.groups || []) snap[grp.title || "Untitled"] = Math.max(0, groupModeOf(g, grp));
            const scenes = readScenes();
            scenes[name.trim()] = snap;
            writeScenes(scenes);
            render();
        }),
    );

    wrap.append(top, scenesRow, list);
    const w = node.addDOMWidget("c2c_group_dash_ui", "div", wrap, { serialize: false, hideOnZoom: false });
    w.serialize = false;
    w.computeSize = (width) => [Math.max(300, width || 320), 210];
    requestAnimationFrame(render);
}

// ── 2. RichNoteC2C ───────────────────────────────────────────────────────────────────────────

function mountRichNote(node) {
    if (node.__c2cRichNote) return;
    node.__c2cRichNote = true;
    const titleW = node.widgets?.find((w) => w.name === "title");
    const accentW = node.widgets?.find((w) => w.name === "accent");
    const mdW = node.widgets?.find((w) => w.name === "markdown");
    if (!mdW) return;

    let editing = false;
    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:8px;border-radius:7px;"
        + "background:var(--cu-sunken);border:1px solid var(--cu-edge);color:var(--cu-ink);font:12px/1.45 system-ui,sans-serif;box-sizing:border-box;width:100%;";

    const head = document.createElement("div");
    head.style.cssText = "display:flex;align-items:center;gap:6px;border-bottom:1px solid var(--cu-edge);padding-bottom:5px;";
    const titleEl = document.createElement("div");
    titleEl.style.cssText = "flex:1;font:700 13px system-ui,sans-serif;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.textContent = "Edit";
    toggleBtn.style.cssText = "border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink-soft);border-radius:4px;padding:1px 7px;font:600 11px ui-monospace,monospace;cursor:pointer;";
    head.append(titleEl, toggleBtn);

    const body = document.createElement("div");
    body.style.cssText = "display:flex;flex-direction:column;gap:4px;max-height:220px;overflow-y:auto;";
    const editor = document.createElement("textarea");
    editor.hidden = true;
    editor.style.cssText = "width:100%;height:150px;background:var(--cu-ground);color:var(--cu-ink);border:1px solid var(--cu-edge-strong);border-radius:5px;"
        + "padding:6px;font:11.5px/1.4 ui-monospace,monospace;resize:vertical;box-sizing:border-box;";
    editor.addEventListener("pointerdown", (e) => e.stopPropagation());
    editor.addEventListener("keydown", (e) => e.stopPropagation());
    editor.addEventListener("input", () => { mdW.value = editor.value; mdW.callback?.(editor.value); });

    const render = () => {
        const col = ACCENTS[accentW?.value] || ACCENTS.violet;
        wrap.style.borderLeft = `3px solid ${col}`;
        titleEl.textContent = titleW?.value || "Shot Notes";
        titleEl.style.color = col;
        body.hidden = editing;
        editor.hidden = !editing;
        toggleBtn.textContent = editing ? "Preview" : "Edit";
        if (editing) { editor.value = mdW.value || ""; return; }

        body.textContent = "";
        const lines = String(mdW.value || "").split("\n");
        lines.forEach((raw, lineIdx) => {
            const chk = /^\s*-\s*\[( |x|X)\]\s*(.*)$/.exec(raw);
            if (chk) {
                const done = chk[1].toLowerCase() === "x";
                const lbl = document.createElement("label");
                lbl.style.cssText = "display:flex;align-items:center;gap:6px;cursor:pointer;padding:1px 2px;";
                const cb = document.createElement("input");
                cb.type = "checkbox"; cb.checked = done;
                cb.addEventListener("pointerdown", (e) => e.stopPropagation());
                cb.addEventListener("change", () => {
                    lines[lineIdx] = `- [${cb.checked ? "x" : " "}] ${chk[2]}`;
                    mdW.value = lines.join("\n");
                    mdW.callback?.(mdW.value);
                    render();
                });
                const sp = document.createElement("span");
                sp.textContent = chk[2];
                if (done) { sp.style.textDecoration = "line-through"; sp.style.color = "var(--cu-ink-dim)"; }
                lbl.append(cb, sp);
                body.append(lbl);
                return;
            }
            const h = /^(#{1,3})\s+(.*)$/.exec(raw);
            if (h) {
                const hd = document.createElement("div");
                hd.textContent = h[2];
                hd.style.cssText = `font:700 ${h[1].length === 1 ? 14 : 12.5}px system-ui,sans-serif;color:var(--cu-on-accent);margin-top:3px;`;
                body.append(hd);
                return;
            }
            const p = document.createElement("div");
            p.textContent = raw;
            p.style.cssText = "color:var(--cu-ink-soft);white-space:pre-wrap;min-height:8px;";
            body.append(p);
        });
    };

    toggleBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    toggleBtn.addEventListener("click", (e) => { e.stopPropagation(); editing = !editing; render(); });
    wrap.append(head, body, editor);
    const w = node.addDOMWidget("c2c_rich_note_ui", "div", wrap, { serialize: false, hideOnZoom: false });
    w.serialize = false;
    w.computeSize = (width) => [Math.max(280, width || 300), 196];
    requestAnimationFrame(render);
}

// ── 3. OlmDragCropC2C ────────────────────────────────────────────────────────────────────────

function mountDragCrop(node) {
    if (node.__c2cDragCrop) return;
    node.__c2cDragCrop = true;
    const xW = node.widgets?.find((w) => w.name === "x_norm");
    const yW = node.widgets?.find((w) => w.name === "y_norm");
    const wW = node.widgets?.find((w) => w.name === "w_norm");
    const hW = node.widgets?.find((w) => w.name === "h_norm");
    if (!xW || !yW || !wW || !hW) return;

    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:5px;padding:6px;border-radius:7px;"
        + "background:var(--cu-sunken);border:1px solid var(--cu-edge);box-sizing:border-box;width:100%;user-select:none;";

    const canvas = document.createElement("canvas");
    canvas.width = 280; canvas.height = 170;
    canvas.style.cssText = "width:100%;height:170px;display:block;border-radius:5px;background:var(--cu-ground);border:1px solid var(--cu-edge);cursor:move;";

    const foot = document.createElement("div");
    foot.style.cssText = "display:flex;align-items:center;justify-content:space-between;font:600 11px ui-monospace,monospace;color:var(--cu-ink-soft);";
    const readout = document.createElement("span");
    const reset = document.createElement("button");
    reset.type = "button"; reset.textContent = "Full Frame";
    reset.style.cssText = "border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink-soft);border-radius:4px;padding:1px 6px;font:600 11px ui-monospace,monospace;cursor:pointer;";
    foot.append(readout, reset);
    wrap.append(canvas, foot);

    const getBox = () => ({
        x: Math.max(0, Math.min(0.98, Number(xW.value) || 0)),
        y: Math.max(0, Math.min(0.98, Number(yW.value) || 0)),
        w: Math.max(0.02, Math.min(1, Number(wW.value) || 0.8)),
        h: Math.max(0.02, Math.min(1, Number(hW.value) || 0.8)),
    });
    const setBox = (b) => {
        const nx = Math.max(0, Math.min(0.98, b.x));
        const ny = Math.max(0, Math.min(0.98, b.y));
        const nw = Math.max(0.02, Math.min(1 - nx, b.w));
        const nh = Math.max(0.02, Math.min(1 - ny, b.h));
        xW.value = Number(nx.toFixed(4)); yW.value = Number(ny.toFixed(4));
        wW.value = Number(nw.toFixed(4)); hW.value = Number(nh.toFixed(4));
        xW.callback?.(xW.value); yW.callback?.(yW.value); wW.callback?.(wW.value); hW.callback?.(hW.value);
        node.setDirtyCanvas?.(true, true);
        draw();
    };

    const draw = () => {
        const dpr = window.devicePixelRatio || 1;
        const cw = Math.max(180, Math.round(canvas.clientWidth || 280));
        const ch = 170;
        if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
            canvas.width = Math.round(cw * dpr); canvas.height = Math.round(ch * dpr);
        }
        const g = canvas.getContext("2d");
        g.save(); g.scale(dpr, dpr);
        g.fillStyle = "rgb(18, 18, 31)"; g.fillRect(0, 0, cw, ch);
        const b = getBox();
        const bx = b.x * cw, by = b.y * ch, bw = b.w * cw, bh = b.h * ch;
        // Dim outside
        g.fillStyle = "rgba(0,0,0,0.62)";
        g.fillRect(0, 0, cw, by);
        g.fillRect(0, by + bh, cw, ch - (by + bh));
        g.fillRect(0, by, bx, bh);
        g.fillRect(bx + bw, by, cw - (bx + bw), bh);
        // Rule of thirds
        g.strokeStyle = "rgba(225, 29, 72,0.32)"; g.lineWidth = 1;
        for (const f of [1 / 3, 2 / 3]) {
            g.beginPath(); g.moveTo(bx + bw * f, by); g.lineTo(bx + bw * f, by + bh); g.stroke();
            g.beginPath(); g.moveTo(bx, by + bh * f); g.lineTo(bx + bw, by + bh * f); g.stroke();
        }
        // Border + corner handles
        g.strokeStyle = "rgb(155, 92, 255)"; g.lineWidth = 2;
        g.strokeRect(bx, by, bw, bh);
        g.fillStyle = "rgb(255, 255, 255)";
        for (const [hx, hy] of [[bx, by], [bx + bw, by], [bx, by + bh], [bx + bw, by + bh]]) {
            g.fillRect(hx - 4, hy - 4, 8, 8);
        }
        g.restore();
        readout.textContent = `X:${Math.round(b.x * 100)}% Y:${Math.round(b.y * 100)}% · ${Math.round(b.w * 100)}%×${Math.round(b.h * 100)}%`;
    };

    let dragMode = null, startUV = null, startBox = null;
    const uv = (e) => {
        const r = canvas.getBoundingClientRect();
        return [Math.max(0, Math.min(1, (e.clientX - r.left) / Math.max(1, r.width))),
                Math.max(0, Math.min(1, (e.clientY - r.top) / Math.max(1, r.height)))];
    };
    canvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        const [u, v] = uv(e);
        const b = getBox();
        const corners = { tl: [b.x, b.y], tr: [b.x + b.w, b.y], bl: [b.x, b.y + b.h], br: [b.x + b.w, b.y + b.h] };
        dragMode = null;
        for (const [k, [cx, cy]] of Object.entries(corners)) {
            if (Math.hypot(u - cx, v - cy) < 0.08) { dragMode = k; break; }
        }
        if (!dragMode) dragMode = "move";
        startUV = [u, v]; startBox = b;
        canvas.setPointerCapture?.(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
        if (!dragMode || !startBox) return;
        e.stopPropagation();
        const [u, v] = uv(e);
        const du = u - startUV[0], dv = v - startUV[1];
        const b = { ...startBox };
        if (dragMode === "move") { b.x = Math.max(0, Math.min(1 - b.w, b.x + du)); b.y = Math.max(0, Math.min(1 - b.h, b.y + dv)); }
        else if (dragMode === "br") { b.w = Math.max(0.05, b.w + du); b.h = Math.max(0.05, b.h + dv); }
        else if (dragMode === "tl") { const nx = Math.min(b.x + b.w - 0.05, b.x + du); const ny = Math.min(b.y + b.h - 0.05, b.y + dv); b.w += b.x - nx; b.h += b.y - ny; b.x = nx; b.y = ny; }
        else if (dragMode === "tr") { const ny = Math.min(b.y + b.h - 0.05, b.y + dv); b.w = Math.max(0.05, b.w + du); b.h += b.y - ny; b.y = ny; }
        else if (dragMode === "bl") { const nx = Math.min(b.x + b.w - 0.05, b.x + du); b.w += b.x - nx; b.x = nx; b.h = Math.max(0.05, b.h + dv); }
        setBox(b);
    });
    const end = () => { dragMode = null; };
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);
    reset.addEventListener("pointerdown", (e) => e.stopPropagation());
    reset.addEventListener("click", (e) => { e.stopPropagation(); setBox({ x: 0, y: 0, w: 1, h: 1 }); });

    const w = node.addDOMWidget("c2c_drag_crop_ui", "div", wrap, { serialize: false, hideOnZoom: false });
    w.serialize = false;
    w.computeSize = (width) => [Math.max(260, width || 280), 210];
    requestAnimationFrame(draw);
}

(__c2cLazyExtDef = {
    name: "C2C.PixaromaAndDragCrop",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        const mounter = name === "GroupSwitchDashboardC2C" ? mountGroupDashboard
            : name === "RichNoteC2C" ? mountRichNote
            : name === "OlmDragCropC2C" ? mountDragCrop
            : null;
        if (!mounter) return;
        const orig = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...a) {
            const r = orig?.apply(this, a);
            queueMicrotask(() => mounter(this));
            return r;
        };
    },
});
export const extensionDef = __c2cLazyExtDef;
