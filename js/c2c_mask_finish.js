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

const STYLE_ID = "c2c-mask-finish-v2";
const BADGE_FONT = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";
const PROP_KEY = "c2c_mask_finish";

let _badgesPref = "all"; // "all" | "active" | "off"
const _badgeRects = new WeakMap();
const _widthCache = new Map();
let _hoveredNodeId = null;
let _canvasHooked = false;
let _lastActiveGraph = null;
let _popMod = null;

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const old = document.getElementById("c2c-mask-finish-v1");
    if (old) old.remove();
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-mf-v2{position:absolute;top:-27px;left:50%;transform:translateX(-50%);z-index:24;height:22px;padding:0 10px;border-radius:6px;cursor:pointer;
  display:inline-flex;align-items:center;gap:5px;
  font:700 11px/1 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.03em;white-space:nowrap;
  border:1.5px solid #7c4dff;background:rgba(16,11,30,.97);color:#e8dcff;
  box-shadow:0 2px 10px rgba(0,0,0,.6),0 0 10px rgba(155,92,255,.22);
  transition:border-color .12s,background .12s,color .12s,transform .1s}
.c2c-mf-v2:hover{border-color:#c084fc;background:rgba(36,20,66,.98);color:#fff;transform:translateX(-50%) translateY(-1px)}
.c2c-mf-v2--hard{border-color:#ff2a55;background:rgba(34,9,22,.98);color:#ffb0c0;box-shadow:0 2px 10px rgba(0,0,0,.65),0 0 12px rgba(255,42,85,.35)}
.c2c-mf-v2--soft{border-color:#a855f7;background:rgba(24,13,48,.98);color:#f0e0ff;box-shadow:0 2px 10px rgba(0,0,0,.65),0 0 12px rgba(168,85,247,.38)}
.c2c-mf-v2--core{border-color:#e879f9;background:rgba(32,12,46,.98);color:#fae0ff;box-shadow:0 2px 10px rgba(0,0,0,.65),0 0 12px rgba(232,121,249,.38)}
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
    const mode = ["pass_through", "hard_binary", "soft", "core_hard_edge_soft"].includes(raw.mode)
        ? raw.mode : "pass_through";
    const apply_to = ["output", "input", "both"].includes(raw.apply_to) ? raw.apply_to : defApply;
    const threshold = Math.max(0, Math.min(1, Number.isFinite(Number(raw.threshold)) ? Number(raw.threshold) : 0.5));
    const expand_px = Math.max(-64, Math.min(64, Math.round(Number(raw.expand_px) || 0)));
    const feather_px = Math.max(0, Math.min(64, Number.isFinite(Number(raw.feather_px)) ? Number(raw.feather_px) : 0));
    const invert = Boolean(raw.invert);
    const active = mode !== "pass_through" || invert || expand_px !== 0 || feather_px > 0;
    return { mode, apply_to, threshold, expand_px, feather_px, invert, active };
}

export function writeMaskFinish(node, cfg) {
    if (!node) return;
    node.properties = node.properties || {};
    const mode = cfg?.mode || "pass_through";
    const expand = Math.round(Number(cfg?.expand_px) || 0);
    const feather = Number(cfg?.feather_px) || 0;
    const invert = Boolean(cfg?.invert);
    if (mode === "pass_through" && !invert && expand === 0 && feather <= 0) {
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
    if (_badgesPref === "off") return null;
    const slots = nodeMaskSlots(node);
    if (!slots.hasIn && !slots.hasOut) return null;
    const cfg = readMaskFinish(node);
    if (!cfg.active && _badgesPref !== "all") return null;
    if (!cfg.active) {
        return { text: "MASK: Original ▾", tone: "idle", cfg };
    }
    const parts = [];
    if (cfg.mode === "hard_binary") parts.push(`MASK: HARD ≥${cfg.threshold.toFixed(2)}`);
    else if (cfg.mode === "soft") parts.push(cfg.feather_px > 0 ? `MASK: SOFT ${cfg.feather_px}px` : "MASK: SOFT");
    else if (cfg.mode === "core_hard_edge_soft") parts.push(`MASK: CORE+${cfg.feather_px}px`);
    else parts.push("MASK");
    if (cfg.expand_px !== 0) parts.push(`${cfg.expand_px > 0 ? "+" : ""}${cfg.expand_px}px`);
    if (cfg.invert) parts.push("INV");
    const tone = cfg.mode === "hard_binary" ? "hard" : (cfg.mode === "core_hard_edge_soft" ? "core" : "soft");
    return { text: `${parts.join(" ")} ▾`, tone, cfg };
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
    if (!node || window.LiteGraph?.vueNodesMode) return;
    const spec = badgeSpecFor(node);
    if (!spec) { _badgeRects.delete(node); return; }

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
    // Sit top-center above title bar: clearly legible & easy to click at any zoom, zero overlap with title or pack badges
    const x = Math.round((nodeW - boxW) / 2);
    const y = -titleH - boxH - 4;
    const isHover = _hoveredNodeId !== null && String(_hoveredNodeId) === String(node.id);

    let fill = isHover ? "rgba(34, 20, 62, 0.98)" : "rgba(16, 11, 30, 0.96)";
    let stroke = isHover ? "#c084fc" : "#7c4dff";
    let dot = "#9b5cff";
    let ink = isHover ? "#ffffff" : "#e8dcff";
    if (spec.tone === "hard") {
        fill = isHover ? "rgba(52, 12, 30, 0.98)" : "rgba(32, 9, 20, 0.97)";
        stroke = "#ff2a55"; dot = "#ff2a55"; ink = "#ffb8c7";
    } else if (spec.tone === "soft") {
        fill = isHover ? "rgba(38, 18, 74, 0.98)" : "rgba(24, 13, 48, 0.97)";
        stroke = "#a855f7"; dot = "#c084fc"; ink = "#f2e4ff";
    } else if (spec.tone === "core") {
        fill = isHover ? "rgba(48, 16, 68, 0.98)" : "rgba(32, 12, 46, 0.97)";
        stroke = "#e879f9"; dot = "#e879f9"; ink = "#fae2ff";
    }

    ctx.shadowColor = spec.tone === "hard" ? "rgba(255, 42, 85, 0.35)" : "rgba(155, 92, 255, 0.32)";
    ctx.shadowBlur = isHover ? 12 : 7;
    ctx.fillStyle = fill;
    ctx.strokeStyle = stroke;
    ctx.lineWidth = isHover ? 1.8 : 1.4;
    if (ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(x, y, boxW, boxH, 6);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.stroke();
    } else {
        ctx.fillRect(x, y, boxW, boxH);
        ctx.shadowBlur = 0;
        ctx.strokeRect(x, y, boxW, boxH);
    }

    // Accent dot
    ctx.beginPath();
    ctx.arc(x + 9, y + boxH / 2, 3, 0, Math.PI * 2);
    ctx.fillStyle = dot;
    ctx.fill();

    ctx.fillStyle = ink;
    ctx.textBaseline = "middle";
    ctx.fillText(spec.text, x + 16, y + boxH / 2 + 0.5);
    ctx.restore();

    _badgeRects.set(node, { x, y, w: boxW, h: boxH });
}

function hitBadgeAt(e, el) {
    const c = app.canvas;
    const g = c?.graph;
    if (!c || !g) return null;
    let gx, gy;
    if (c.ds && typeof el.getBoundingClientRect === "function") {
        const br = el.getBoundingClientRect();
        const sc = Number(c.ds.scale) || 1;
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
    for (const n of g._nodes || []) {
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
    if (_canvasHooked) return;
    const el = app.canvas?.canvas;
    if (!el) return;
    _canvasHooked = true;
    el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || window.LiteGraph?.vueNodesMode) return;
        const hit = hitBadgeAt(e, el);
        if (hit) {
            e.stopPropagation();
            e.preventDefault();
            openEditor(hit, e.clientX, e.clientY);
        }
    }, true);
    el.addEventListener("pointermove", (e) => {
        if (window.LiteGraph?.vueNodesMode) return;
        const hit = hitBadgeAt(e, el);
        const nextId = hit ? hit.id : null;
        if (nextId !== _hoveredNodeId) {
            _hoveredNodeId = nextId;
            el.style.cursor = hit ? "pointer" : "";
            app.canvas?.setDirty?.(true, false);
        }
    }, true);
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
    syncAllNodes20Badges();
    requestAnimationFrame(() => syncAllNodes20Badges());
    setTimeout(() => syncAllNodes20Badges(), 180);
}

app.registerExtension({
    name: "C2C.MaskFinish",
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
            rt.safePatch(
                window.LGraphCanvas.prototype,
                "getNodeMenuOptions",
                (orig) => function (node) {
                    const items = orig.apply(this, arguments) || [];
                    const slots = nodeMaskSlots(node);
                    if (slots.hasIn || slots.hasOut) {
                        const cfg = readMaskFinish(node);
                        const tag = cfg.active ? ` [${cfg.mode}]` : "";
                        items.push(null, {
                            content: `C2C Mask Finish (Soft / Hard Binary)...${tag}`,
                            callback: (_v, _o, ev) => {
                                const cx = ev?.clientX ?? Math.round(window.innerWidth / 2);
                                const cy = ev?.clientY ?? Math.round(window.innerHeight / 2);
                                openEditor(node, cx, cy);
                            },
                        });
                    }
                    return items;
                },
                { id: "maskFinish.nodeMenu" },
            );
        }

        attachCanvasPointerHook();
        setTimeout(() => attachCanvasPointerHook(), 500);
        setTimeout(() => attachCanvasPointerHook(), 1800);

        rt.onGraphChange?.(() => {
            const active = app.canvas?.graph || app.graph || null;
            if (active !== _lastActiveGraph) {
                _lastActiveGraph = active;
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
