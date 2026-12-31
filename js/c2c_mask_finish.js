/**
 * c2c_mask_finish.js — Universal Per-Node Mask Finish (Soft / Hard Binary / Core+Soft)
 *
 * Adds a compact clickable badge + right-click menu entry on EVERY node in ComfyUI that has
 * a MASK input or MASK output slot (CNP, MMX, WNE, core, KJNodes, SAM, VHS, etc.) — with
 * ZERO node height bloat and ZERO changes to INPUT_TYPES / saved widgets_values.
 *
 * State persists cleanly on `node.properties.c2c_mask_finish` (survives save/load & subgraphs):
 *   { mode: "pass_through"|"hard_binary"|"soft"|"core_hard_edge_soft",
 *     apply_to: "output"|"input"|"both", threshold: 0.5, expand_px: 0, feather_px: 0, invert: false }
 *
 * The interactive popover editor is lazy-loaded from js/lazy/c2c_mask_finish.mjs on first click.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { getRuntime } from "./_c2c_runtime.js";
import { legacyNodeMenu } from "./_c2c_compat.js";

const STYLE_ID = "c2c-mask-finish-v3";
const BADGE_FONT = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
const PROP_KEY = "c2c_mask_finish";

let _badgesPref = "all"; // "all" | "active" | "off"
const _badgeRects = new WeakMap();
const _activeBadgeNodes = new Set();
const _specCache = new WeakMap();
const _widthCache = new Map();
let _hoveredNodeId = null;
let _hookedCanvasEl = null;
let _lastActiveGraph = null;
let _popMod = null;
let _n20Raf = 0;
let _n20Timer = 0;

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    for (const oldId of ["c2c-mask-finish-v1", "c2c-mask-finish-v2", "c2c-mask-finish-v3"]) {
        document.getElementById(oldId)?.remove();
    }
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-mf-v2{position:absolute;top:-24px;left:8px;transform:none;z-index:24;height:20px;padding:0 8px;border-radius:5px;cursor:pointer;
  display:inline-flex;align-items:center;gap:4px;
  font:700 11px/1 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.03em;white-space:nowrap;
  border:1px solid rgba(225,29,72,.45);background:var(--cu-panel);color:var(--cu-ink);
  transition:border-color .12s,background .12s,color .12s}
.c2c-mf-v2:hover{border-color:var(--cu-danger);background:var(--cu-raised);color:var(--cu-on-accent)}
.c2c-mf-v2--hard{border-color:var(--cu-danger);background:color-mix(in srgb,var(--cu-danger) 16%,var(--cu-ground));color:var(--cu-ink)}
.c2c-mf-v2--soft{border-color:var(--cu-series-4);background:color-mix(in srgb,var(--cu-series-4) 14%,var(--cu-ground));color:var(--cu-ink)}
.c2c-mf-v2--core{border-color:var(--cu-accent);background:color-mix(in srgb,var(--cu-accent) 16%,var(--cu-ground));color:var(--cu-ink)}
`;
    document.head.appendChild(s);
}

function isSubgraphInstance(node) {
    return Boolean(node && (node.subgraph || (typeof node.isSubgraphNode === "function" && node.isSubgraphNode())));
}

export function nodeMaskSlots(node) {
    if (!node || isSubgraphInstance(node)) return { hasIn: false, hasOut: false };
    const hasIn = (node.inputs || []).some((i) => String(i?.type || "").toUpperCase() === "MASK");
    const hasOut = (node.outputs || []).some((o) => String(o?.type || "").toUpperCase() === "MASK");
    return { hasIn, hasOut };
}

export function readMaskFinish(node) {
    const slots = nodeMaskSlots(node);
    const defApply = slots.hasOut ? "output" : "input";
    const raw = node?.properties?.[PROP_KEY];
    if (!raw || typeof raw !== "object") {
        return {
            mode: "pass_through",
            apply_to: defApply,
            threshold: 0.5,
            expand_px: 0,
            feather_px: 0,
            invert: false,
            active: false,
        };
    }
    const rawMode = String(raw.mode || "pass_through");
    const mode = rawMode === "original"
        ? "pass_through"
        : (["pass_through", "hard_binary", "soft", "core_hard_edge_soft"].includes(rawMode)
            ? rawMode : "pass_through");
    if (mode === "pass_through") {
        return {
            mode: "pass_through",
            apply_to: defApply,
            threshold: 0.5,
            expand_px: 0,
            feather_px: 0,
            invert: false,
            active: false,
        };
    }
    const apply_to = ["output", "input", "both"].includes(raw.apply_to) ? raw.apply_to : defApply;
    const threshold = Math.max(0, Math.min(1, Number.isFinite(Number(raw.threshold)) ? Number(raw.threshold) : 0.5));
    const expand_px = Math.max(-64, Math.min(64, Math.round(Number(raw.expand_px) || 0)));
    const feather_px = Math.max(0, Math.min(64, Number.isFinite(Number(raw.feather_px)) ? Number(raw.feather_px) : 0));
    const invert = Boolean(raw.invert);
    return { mode, apply_to, threshold, expand_px, feather_px, invert, active: true };
}

export function writeMaskFinish(node, cfg) {
    if (!node) return;
    node.properties = node.properties || {};
    const rawMode = String(cfg?.mode || "pass_through");
    const mode = rawMode === "original" ? "pass_through" : rawMode;
    const expand = Math.round(Number(cfg?.expand_px) || 0);
    const feather = Number(cfg?.feather_px) || 0;
    const invert = Boolean(cfg?.invert);
    // "Original" (pass_through) ALWAYS removes the override completely so the node's own mask passes through untouched!
    if (mode === "pass_through") {
        delete node.properties[PROP_KEY];
    } else {
        const rawApply = String(cfg?.apply_to || "");
        const apply_to = ["output", "input", "both"].includes(rawApply)
            ? rawApply
            : (nodeMaskSlots(node).hasOut ? "output" : "input");
        node.properties[PROP_KEY] = {
            mode,
            apply_to,
            threshold: Number(Math.max(0, Math.min(1, Number(cfg?.threshold ?? 0.5))).toFixed(3)),
            expand_px: Math.max(-64, Math.min(64, expand)),
            feather_px: Number(Math.max(0, Math.min(64, feather)).toFixed(2)),
            invert,
        };
    }
    node.setDirtyCanvas?.(true, true);
    app.canvas?.setDirty?.(true, true);
    scheduleNodes20Sync();
}

function badgeSpecFor(node) {
    if (_badgesPref === "off" || !node) return null;
    const inLen = node.inputs ? node.inputs.length : 0;
    const outLen = node.outputs ? node.outputs.length : 0;
    const propRef = node.properties?.[PROP_KEY] ?? null;
    const cached = _specCache.get(node);
    if (
        cached &&
        cached.inLen === inLen &&
        cached.outLen === outLen &&
        cached.propRef === propRef &&
        cached.pref === _badgesPref
    ) {
        return cached.spec;
    }
    const slots = nodeMaskSlots(node);
    let spec = null;
    if (slots.hasIn || slots.hasOut) {
        const cfg = readMaskFinish(node);
        if (cfg.active || _badgesPref === "all") {
            if (!cfg.active) {
                spec = { text: "MASK: Original ▾", tone: "idle", cfg };
            } else {
                const parts = [];
                if (cfg.mode === "hard_binary") parts.push(`MASK: HARD ≥${cfg.threshold.toFixed(2)}`);
                else if (cfg.mode === "soft") parts.push(cfg.feather_px > 0 ? `MASK: SOFT ${cfg.feather_px}px` : "MASK: SOFT");
                else if (cfg.mode === "core_hard_edge_soft") parts.push(`MASK: CORE+${cfg.feather_px}px`);
                else parts.push("MASK");
                if (cfg.expand_px !== 0) parts.push(`${cfg.expand_px > 0 ? "+" : ""}${cfg.expand_px}px`);
                if (cfg.invert) parts.push("INV");
                const tone = cfg.mode === "hard_binary" ? "hard" : (cfg.mode === "core_hard_edge_soft" ? "core" : "soft");
                spec = { text: `${parts.join(" ")} ▾`, tone, cfg };
            }
        }
    }
    _specCache.set(node, { inLen, outLen, propRef, pref: _badgesPref, spec });
    return spec;
}

async function openEditor(node, clientX, clientY) {
    try {
        if (!_popMod) _popMod = await import("./lazy/c2c_mask_finish.mjs");
        _popMod.openMaskFinishPopover(node, clientX, clientY, {
            nodeMaskSlots,
            readMaskFinish,
            writeMaskFinish,
        });
    } catch (e) {
        console.error("[C2C.MaskFinish] failed to open popover", e);
    }
}

function closeEditor() {
    try { _popMod?.closeMaskFinishPopover?.(); } catch (_) { /* ignore */ }
}

function drawLiteGraphBadge(node, ctx) {
    if (!node || node.flags?.collapsed || window.LiteGraph?.vueNodesMode) {
        if (node && (_badgeRects.has(node) || _activeBadgeNodes.has(node))) {
            _badgeRects.delete(node);
            _activeBadgeNodes.delete(node);
        }
        return;
    }
    const scale = app.canvas?.ds?.scale ?? 1;
    if (scale < 0.42) return;
    const spec = badgeSpecFor(node);
    if (!spec) {
        if (_badgeRects.has(node)) { _badgeRects.delete(node); _activeBadgeNodes.delete(node); }
        return;
    }

    ctx.save();
    ctx.font = BADGE_FONT;
    let boxW = _widthCache.get(spec.text);
    if (boxW === undefined) {
        boxW = Math.ceil(ctx.measureText(spec.text).width) + 24;
        _widthCache.set(spec.text, boxW);
    }
    const titleH = window.LiteGraph?.NODE_TITLE_HEIGHT || 30;
    const boxH = 22;
    const nodeW = Number(node.size?.[0]) || 200;
    let badgesW = 0;
    if (Array.isArray(node.badges) && node.badges.length > 0) {
        ctx.font = "600 11px sans-serif";
        let measured = 0;
        for (const item of node.badges) {
            let b = item;
            if (typeof item === "function") {
                try { b = item(); } catch (_) { b = null; }
            }
            const t = typeof b?.text === "string" ? b.text : "";
            if (t) measured += Math.ceil(ctx.measureText(t).width) + 16;
        }
        badgesW = measured > 0 ? measured + Math.max(0, node.badges.length - 1) * 4 + 6 : 136;
        ctx.font = BADGE_FONT;
    }
    const x = 6;
    const collidesRightBadge = badgesW > 0 && (x + boxW + 6 > nodeW - badgesW);
    const y = collidesRightBadge ? (-titleH - 22 - boxH - 4) : (-titleH - boxH - 4);
    const isHover = _hoveredNodeId !== null && _hoveredNodeId === node.id;

    let fill = isHover ? "rgb(40, 21, 29)" : "rgb(21, 16, 22)";
    let stroke = isHover ? "rgb(255, 77, 106)" : "rgb(225, 29, 72)";
    let dot = "rgb(225, 29, 72)";
    let ink = isHover ? "rgb(255, 255, 255)" : "rgb(245, 230, 234)";
    if (spec.tone === "hard") {
        fill = isHover ? "rgb(59, 12, 28)" : "rgb(34, 10, 18)";
        stroke = "rgb(255, 42, 75)"; dot = "rgb(255, 42, 75)"; ink = "rgb(255, 194, 206)";
    } else if (spec.tone === "soft") {
        fill = isHover ? "rgb(45, 20, 34)" : "rgb(26, 14, 22)";
        stroke = "rgb(251, 113, 133)"; dot = "rgb(253, 164, 175)"; ink = "rgb(255, 228, 233)";
    } else if (spec.tone === "core") {
        fill = isHover ? "rgb(54, 17, 36)" : "rgb(33, 12, 23)";
        stroke = "rgb(244, 63, 94)"; dot = "rgb(244, 63, 94)"; ink = "rgb(255, 228, 233)";
    }

    // PERF: zero ctx.shadowBlur (software blur per node per frame stalls 200-node workflows)
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isHover ? 2 : 1.5;
    if (ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(x, y, boxW, boxH, 6);
        ctx.fill();
        ctx.stroke();
    } else {
        ctx.fillRect(x, y, boxW, boxH);
        ctx.strokeRect(x, y, boxW, boxH);
    }

    ctx.beginPath();
    ctx.arc(x + 9, y + boxH / 2, 3, 0, Math.PI * 2);
    ctx.fillStyle = dot;
    ctx.fill();

    ctx.fillStyle = ink;
    ctx.textBaseline = "middle";
    ctx.fillText(spec.text, x + 16, y + boxH / 2 + 0.5);
    ctx.restore();

    _badgeRects.set(node, { x, y, w: boxW, h: boxH });
    _activeBadgeNodes.add(node);
}

let _cachedRect = null;
let _cachedRectAt = 0;
function getCanvasRect(el) {
    const now = performance.now();
    if (!_cachedRect || now - _cachedRectAt > 500) {
        _cachedRect = el.getBoundingClientRect();
        _cachedRectAt = now;
    }
    return _cachedRect;
}

function hitBadgeAt(e, el, freshRect) {
    if (_badgesPref === "off" || !_activeBadgeNodes.size) return null;
    const c = app.canvas;
    const g = c?.graph;
    if (!c || !g) return null;
    let gx, gy;
    if (c.ds && typeof el.getBoundingClientRect === "function") {
        const br = freshRect ? el.getBoundingClientRect() : getCanvasRect(el);
        const sc = Number(c.ds.scale) || 1;
        if (sc < 0.42) return null;
        const ox = Number(c.ds.offset?.[0]) || 0;
        const oy = Number(c.ds.offset?.[1]) || 0;
        gx = (e.clientX - br.left) / sc - ox;
        gy = (e.clientY - br.top) / sc - oy;
    } else if (typeof c.convertEventToCanvasOffset === "function") {
        const pos = c.convertEventToCanvasOffset(e);
        if (!pos) return null;
        [gx, gy] = pos;
    } else {
        return null;
    }
    for (const n of _activeBadgeNodes) {
        if (n.graph !== g || n.flags?.collapsed || (Array.isArray(g._nodes) && !g._nodes.includes(n))) {
            if (!n.graph || n.flags?.collapsed || (n.graph === g && Array.isArray(g._nodes) && !g._nodes.includes(n))) {
                _badgeRects.delete(n);
                _activeBadgeNodes.delete(n);
            }
            continue;
        }
        const rect = _badgeRects.get(n);
        if (!rect) continue;
        const lx = gx - n.pos[0], ly = gy - n.pos[1];
        if (lx >= rect.x && lx <= rect.x + rect.w && ly >= rect.y && ly <= rect.y + rect.h) {
            return n;
        }
    }
    return null;
}

function attachCanvasPointerHook() {
    const el = app.canvas?.canvas;
    if (!el || _hookedCanvasEl === el) return;
    _hookedCanvasEl = el;
    window.addEventListener("resize", () => { _cachedRect = null; }, { passive: true });
    el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || window.LiteGraph?.vueNodesMode) return;
        const hit = hitBadgeAt(e, el, true);
        if (hit) {
            e.stopPropagation();
            e.preventDefault();
            openEditor(hit, e.clientX, e.clientY);
        }
    }, true);
    let hoverRaf = 0;
    let lastMoveEv = null;
    el.addEventListener("pointermove", (e) => {
        if (window.LiteGraph?.vueNodesMode || e.buttons !== 0) return;
        const c = app.canvas;
        if (!c || c.dragging_canvas || c.node_dragged || !_activeBadgeNodes.size) return;
        lastMoveEv = e;
        if (hoverRaf) return;
        hoverRaf = requestAnimationFrame(() => {
            hoverRaf = 0;
            const ev = lastMoveEv;
            lastMoveEv = null;
            if (!ev || ev.buttons !== 0) return;
            const hit = hitBadgeAt(ev, el, false);
            const nextId = hit ? hit.id : null;
            if (nextId !== _hoveredNodeId) {
                _hoveredNodeId = nextId;
                el.style.cursor = hit ? "pointer" : "";
                app.canvas?.setDirty?.(true, false);
            }
        });
    }, { capture: true, passive: true });
}

function syncAllNodes20Badges() {
    if (!window.LiteGraph?.vueNodesMode) return;
    ensureStyles();
    const activeIds = new Set();
    const g = app.canvas?.graph || app.graph;
    for (const node of g?._nodes || []) {
        const spec = badgeSpecFor(node);
        if (!spec) continue;
        const idStr = String(node.id);
        const host = document.querySelector(`[data-node-id="${CSS.escape(idStr)}"]`);
        if (!host) continue;
        activeIds.add(idStr);
        let btn = host.querySelector(":scope > .c2c-mf-v2");
        if (!btn) {
            btn = document.createElement("button");
            btn.type = "button";
            host.appendChild(btn);
        }
        btn.className = "c2c-mf-v2" + (spec.tone !== "idle" ? ` c2c-mf-v2--${spec.tone}` : "");
        btn.textContent = spec.text;
        btn.title = "C2C Mask Finish: click to switch Original / Hard Binary / Soft / Core+Soft";
        btn.onclick = (e) => {
            e.stopPropagation();
            openEditor(node, e.clientX, e.clientY);
        };
    }
    for (const old of document.querySelectorAll(".c2c-mf-v2")) {
        const hostId = old.parentElement?.getAttribute("data-node-id");
        if (!hostId || !activeIds.has(hostId)) old.remove();
    }
}

function scheduleNodes20Sync() {
    if (!window.LiteGraph?.vueNodesMode) return;
    if (!_n20Raf) {
        _n20Raf = requestAnimationFrame(() => {
            _n20Raf = 0;
            syncAllNodes20Badges();
        });
    }
    if (_n20Timer) clearTimeout(_n20Timer);
    _n20Timer = setTimeout(() => {
        _n20Timer = 0;
        syncAllNodes20Badges();
    }, 180);
}

function buildMaskFinishMenuItems(node) {
    const slots = nodeMaskSlots(node);
    if (!slots.hasIn && !slots.hasOut) return [];
    const cfg = readMaskFinish(node);
    const tag = cfg.active ? ` [${cfg.mode}]` : "";
    return [null, {
        content: `C2C Mask Finish (Soft / Hard Binary)...${tag}`,
        callback: (_v, _o, ev) => {
            const cx = ev?.clientX ?? Math.round(window.innerWidth / 2);
            const cy = ev?.clientY ?? Math.round(window.innerHeight / 2);
            openEditor(node, cx, cy);
        },
    }];
}

app.registerExtension({
    name: "C2C.MaskFinish",
    getNodeMenuItems(node) {
        return buildMaskFinishMenuItems(node);
    },
    settings: [
        {
            id: "c2c.maskFinish.badges",
            name: "Mask Finish badges on MASK nodes",
            category: ["C2C", "Mask Finish", "Badges"],
            type: "combo",
            defaultValue: "all",
            options: [
                { text: "Every node with a MASK slot (Recommended)", value: "all" },
                { text: "Active overrides only", value: "active" },
                { text: "Hidden (context menu only)", value: "off" },
            ],
            onChange(v) {
                _badgesPref = v || "all";
                app.canvas?.setDirty?.(true, true);
                scheduleNodes20Sync();
            },
        },
    ],
    setup() {
        try {
            const saved = app.extensionManager?.setting?.get?.("c2c.maskFinish.badges");
            if (saved) _badgesPref = saved;
        } catch (_) { /* ignore */ }

        const rt = getRuntime();
        if (window.LGraphCanvas?.prototype) {
            rt.safePatch(
                window.LGraphCanvas.prototype,
                "drawNode",
                (orig) => function (node, ctx) {
                    const r = orig.apply(this, arguments);
                    try { drawLiteGraphBadge(node, ctx); } catch (_) { /* never break canvas */ }
                    return r;
                },
                { id: "maskFinish.drawNode" },
            );
        }
        legacyNodeMenu("maskFinish", (opts, node) => {
            const extra = buildMaskFinishMenuItems(node);
            if (extra.length) opts.push(...extra);
            return opts;
        });

        attachCanvasPointerHook();
        setTimeout(() => attachCanvasPointerHook(), 500);
        setTimeout(() => attachCanvasPointerHook(), 1800);

        rt.onGraphChange?.(() => {
            const active = app.canvas?.graph || app.graph || null;
            if (active !== _lastActiveGraph) {
                _lastActiveGraph = active;
                _activeBadgeNodes.clear();
                _hoveredNodeId = null;
                closeEditor();
            }
            scheduleNodes20Sync();
        });
        scheduleNodes20Sync();
    },
    nodeCreated() {
        scheduleNodes20Sync();
    },
});
