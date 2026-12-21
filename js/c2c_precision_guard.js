/**
 * c2c_precision_guard.js — L9.605 Precision Guard Front-End (CONTRACT v1.1, S2).
 *
 * Lone-Wolf Obsidian + Deep Violet + Blood Crimson per-node precision badges,
 * interactive action popover, per-node override context menu (`node.properties.c2c_precision`),
 * settings sync with `POST /c2c/precision/config`, and reload hydration via `GET /c2c/precision/last`.
 *
 * Rules:
 *  - Never computes verdicts in JS and never polls the graph.
 *  - Never patches `queuePrompt` (backend reads `node.properties.c2c_precision` from workflow).
 *  - `c2c.precision.badges` is front-end only (never POSTed to `/c2c/precision/config`).
 *  - Supports LiteGraph canvas, Nodes 2.0 DOM, and subgraphs.
 *
 * License: Apache-2.0
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { getRuntime } from "./_c2c_runtime.js";

const DOC_BASE = "https://github.com/Code2Collapse/ComfyUI-CustomNodePacks/blob/main/docs/precision-guard.md";
const STYLE_ID = "c2c-precision-guard-v1";
const BADGE_FONT = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";

const CONFIG_FIELD_BY_SETTING = {
    "c2c.precision.mode": "mode",
    "c2c.precision.repairLevel": "repairLevel",
    "c2c.precision.hdrRescue": "hdrRescue",
    "c2c.precision.maxCostX": "maxCostX",
    "c2c.precision.lanczosFloat": "lanczosFloat",
    "c2c.precision.ioAdvisor": "ioAdvisor",
};

const REASON_TEXT = {
    not_allowlisted: "This node has no safe repair recipe.",
    condition: "Repair works only with other settings on this node.",
    input_8bit: "The source is 8-bit, so nothing is lost.",
    source_unknown: "The source bit depth is unknown, so this may be a real loss.",
    cost: (cfg) => `Repair would be more than ${cfg.maxCostX ?? 6}x slower.`,
    ram: "Not enough memory to repair.",
    vram: "Not enough memory to repair.",
    async: "This kind of node cannot be re-run safely.",
    list: "This kind of node cannot be re-run safely.",
    impure: "This kind of node cannot be re-run safely.",
    vetoed: "Repair was tried and failed its check; original output kept.",
    envelope: "Repair was tried and failed its check; original output kept.",
    mode: "This node is set to detect only.",
    hdr_not_supported: "No HDR repair for this node.",
    io_format: "This file format stores 8-bit / clips HDR.",
    error: "Guard error; original output kept (see log).",
};

// State
let _cfg = {
    installed: false,
    killed: false,
    repairAvailable: false,
    repairReason: null,
    lanczosFloatAvailable: false,
    classesAvailable: false,
    registryAvailable: false,
    mode: "off",
    repairLevel: "balanced",
    hdrRescue: true,
    maxCostX: 6,
    lanczosFloat: false,
    ioAdvisor: true,
    env_locked: [],
};
let _badgesPref = "warnings"; // "off" | "warnings" | "all"
const _records = new Map();   // display_node_id (string) -> latest node event
const _badgeRects = new WeakMap(); // node -> { x, y, w, h } in node-local coords
const _widthCache = new Map();
let _popover = null;

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-pg-pop{position:fixed;z-index:99999;min-width:280px;max-width:360px;padding:10px 12px;border-radius:8px;
  background:#090710;border:1px solid #35235c;box-shadow:0 12px 32px rgba(0,0,0,.72),0 0 18px rgba(155,92,255,.18);
  color:#ece7f8;font:12px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
.c2c-pg-pop--warn{border-color:rgba(255,42,85,.65);box-shadow:0 12px 32px rgba(0,0,0,.75),0 0 16px rgba(255,42,85,.2)}
.c2c-pg-pop__hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.c2c-pg-pop__tag{padding:2px 7px;border-radius:4px;font:700 10px/1.2 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.05em}
.c2c-pg-pop__tag--warn{background:rgba(255,42,85,.18);border:1px solid #ff2a55;color:#ff8ea5}
.c2c-pg-pop__tag--info{background:rgba(155,92,255,.2);border:1px solid #a855f7;color:#e9d5ff}
.c2c-pg-pop__cls{font:600 10.5px/1 ui-monospace,monospace;color:#9384ba;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.c2c-pg-pop__close{border:none;background:transparent;color:#8e80b5;font-size:14px;cursor:pointer;padding:0 2px}
.c2c-pg-pop__close:hover{color:#fff}
.c2c-pg-pop__msg{color:#f3eeff;margin-bottom:6px;font-size:12px}
.c2c-pg-pop__why{padding:6px 8px;border-radius:5px;background:#120d21;border:1px solid #2a1e47;
  color:#c8bce6;font-size:11px;margin-bottom:8px}
.c2c-pg-pop__meta{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;font:600 10px/1 ui-monospace,monospace;color:#a598c9}
.c2c-pg-pop__meta span{padding:2px 5px;border-radius:4px;background:#151026;border:1px solid #2b2049}
.c2c-pg-pop__acts{display:flex;flex-wrap:wrap;gap:5px}
.c2c-pg-btn{height:24px;padding:0 9px;border-radius:5px;border:1px solid #3c2966;background:#18102d;
  color:#e9dfff;font:600 11px/1 system-ui,sans-serif;cursor:pointer;transition:all .12s}
.c2c-pg-btn:hover{border-color:#a855f7;background:#261847;color:#fff}
.c2c-pg-btn--pri{border-color:#9b5cff;background:rgba(155,92,255,.26);color:#fff}
.c2c-pg-btn--muted{border-color:#2a2040;background:#100c1b;color:#a99cc9}
.c2c-pg-btn--danger{border-color:rgba(255,42,85,.5);background:rgba(255,42,85,.14);color:#ff8ca3}
.c2c-pg-btn--danger:hover{border-color:#ff2a55;background:rgba(255,42,85,.3);color:#fff}
.c2c-pg-v2{position:absolute;top:-18px;left:6px;z-index:20;height:16px;padding:0 6px;border-radius:4px;
  font:700 9.5px/15px ui-monospace,monospace;cursor:pointer;white-space:nowrap;pointer-events:auto}
.c2c-pg-v2--warn{background:#120710;border:1px solid #ff2a55;color:#ff8ba3}
.c2c-pg-v2--info{background:#0e091b;border:1px solid #a855f7;color:#e9d5ff}
`;
    document.head.appendChild(s);
}

function getSetting(id, fallback) {
    try {
        const v = app.extensionManager?.setting?.get?.(id);
        if (v !== undefined) return v;
    } catch (_e) { /* fall through */ }
    try {
        const v = app.ui?.settings?.getSettingValue?.(id, fallback);
        if (v !== undefined) return v;
    } catch (_e) { /* fall through */ }
    return fallback;
}

async function setSetting(id, value) {
    try {
        if (app.extensionManager?.setting?.set) {
            await app.extensionManager.setting.set(id, value);
            return;
        }
    } catch (_e) { /* fall through */ }
    try { app.ui?.settings?.setSettingValue?.(id, value); } catch (_e) { /* ignore */ }
}

function toast(severity, summary, detail) {
    try { app.extensionManager?.toast?.add?.({ severity, summary, detail, life: 6000 }); }
    catch (_e) { /* ignore */ }
}

// ── Badge Formatting (Contract v1.1 §4) ──────────────────────────────────────────────────────

function plainVerdictBadge(verdict, ev) {
    switch (verdict) {
        case "quantised":
            return ev?.severity === "info"
                ? { text: "8-bit (src 8-bit)", tone: "info" }
                : { text: "8-bit", tone: "warn" };
        case "clamped":
            return { text: "HDR clipped", tone: "warn" };
        case "quantised+clamped":
            return { text: "8-bit + HDR clipped", tone: "warn" };
        case "overshoot_clipped":
            return { text: "ringing clipped", tone: "info" };
        case "carrier":
            return { text: "bf16", tone: "info" };
        case "rescued": {
            const bits = ev?.rescue?.ceiling_bits;
            const b = Number.isFinite(Number(bits)) ? Math.round(Number(bits)) : "?";
            return { text: `rescued ~${b} bit`, tone: "info" };
        }
        case "rescue_failed":
            return { text: "rescue failed", tone: "warn" };
        case "io_8bit_reader":
            return { text: `reads 8-bit (src ${ev?.source?.bits ?? "?"}-bit)`, tone: "warn" };
        case "io_8bit_writer":
            return { text: "writes 8-bit", tone: ev?.severity === "warn" ? "warn" : "info" };
        case "io_hdr_clamp":
            return { text: "HDR clipped on save", tone: "warn" };
        case "fake_highbit":
            return { text: "fake 10-bit", tone: "warn" };
        case "ok":
        case "undetermined":
        case "by_design":
        default:
            return null;
    }
}

export function badgeForEvent(ev) {
    if (!ev || _badgesPref === "off") return null;
    const sev = ev.severity || "none";
    if (sev === "none") return null;
    if (_badgesPref === "warnings" && sev !== "warn") return null;
    if (ev.verdict === "rescue_skipped") {
        const pv = ev.plain_verdict;
        if (!pv || pv === "ok") return null;
        const base = plainVerdictBadge(pv, ev);
        if (!base) return null;
        return { text: `${base.text} (not rescued)`, tone: base.tone };
    }
    return plainVerdictBadge(ev.verdict, ev);
}

function reasonTextFor(code) {
    if (!code) return "";
    const entry = REASON_TEXT[code];
    if (typeof entry === "function") return entry(_cfg);
    return entry || `Reason: ${code}`;
}

function tooltipFor(ev, node) {
    const parts = [ev.message || ""];
    if (ev.rescue) {
        parts.push(`Rescue: ${ev.rescue.strategy || "?"} (~${ev.rescue.ceiling_bits ?? "?"}-bit, ${ev.rescue.cost_x ?? "?"}×)`);
    }
    if (ev.source?.kind === "unknown") parts.push("source depth unknown");
    const ov = node?.properties?.c2c_precision;
    if (ov && ov !== "inherit") parts.push(`override: ${ov}`);
    return parts.filter(Boolean).join(" · ");
}

// ── Graph Lookup Helpers (Top-Level + Subgraphs) ─────────────────────────────────────────────

function findNodeById(idStr) {
    const want = String(idStr);
    const root = app.graph;
    if (!root) return null;
    if (want.includes(":")) {
        const parts = want.split(":");
        let g = root;
        let cur = null;
        for (const p of parts) {
            cur = g?._nodes?.find((n) => String(n.id) === p) || g?.getNodeById?.(Number(p)) || null;
            if (!cur) return null;
            if (cur.subgraph) g = cur.subgraph;
        }
        return cur;
    }
    return root._nodes?.find((n) => String(n.id) === want) || root.getNodeById?.(Number(want)) || null;
}

function setNodeOverride(node, val) {
    if (!node) return;
    node.properties = node.properties || {};
    if (!val || val === "inherit") delete node.properties.c2c_precision;
    else node.properties.c2c_precision = val;
    node.graph?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    syncNodes20Badges();
}

function isInsideSubgraph(node) {
    return Boolean(node?.graph && app.graph && node.graph !== app.graph);
}

// ── Action Execution (Contract v1.1 §3 & §5.3) ───────────────────────────────────────────────

async function runAction(action, ev, targetNode) {
    if (!action?.kind) return;
    if (action.kind === "open_doc") {
        const anchor = encodeURIComponent(String(action.anchor || "limits")).replace(/%2D/gi, "-");
        window.open(`${DOC_BASE}#${anchor}`, "_blank", "noopener,noreferrer");
        return;
    }
    if (action.kind === "set_override") {
        const n = action.target_node_id ? findNodeById(action.target_node_id) : targetNode;
        setNodeOverride(n, action.value);
        toast("info", "Precision Guard", `Set node override to '${action.value}'. Applies on next run.`);
        return;
    }
    if (action.kind === "set_setting") {
        await setSetting(action.id, action.value);
        await pushConfigChange(action.id, action.value);
        toast("info", "Precision Guard", `Updated ${action.id} -> ${action.value}.`);
        return;
    }
    if (action.kind === "set_widget") {
        const n = action.target_node_id ? findNodeById(action.target_node_id) : targetNode;
        const w = n?.widgets?.find((x) => x?.name === action.widget);
        if (!w) {
            toast("warn", "Precision Guard", `Widget '${action.widget}' not found on node.`);
            return;
        }
        w.value = action.value;
        try { w.callback?.(action.value, app.canvas, n); } catch (_e) { /* */ }
        n.setDirtyCanvas?.(true, true);
        toast("success", "Precision Guard", `Set ${action.widget} = ${action.value}.`);
        return;
    }
    if (action.kind === "replace_node" && action.verified) {
        const oldN = action.target_node_id ? findNodeById(action.target_node_id) : targetNode;
        const g = oldN?.graph || app.graph;
        if (!oldN || !g || typeof window.LiteGraph?.createNode !== "function") return;
        const newN = window.LiteGraph.createNode(action.node);
        if (!newN) {
            toast("warn", "Precision Guard", `Node '${action.node}' is not registered.`);
            return;
        }
        newN.pos = [oldN.pos[0], oldN.pos[1]];
        g.add(newN);
        const unmapped = [];
        // Reconnect matching inputs
        for (const inp of oldN.inputs || []) {
            if (inp.link == null) continue;
            const link = g.links?.[inp.link];
            if (!link) continue;
            const src = g.getNodeById?.(link.origin_id);
            const dstIdx = (newN.inputs || []).findIndex((ni) => ni.name === inp.name || ni.type === inp.type);
            if (src && dstIdx >= 0) src.connect(link.origin_slot, newN, dstIdx);
            else unmapped.push(inp.name);
        }
        // Reconnect matching outputs
        for (let oi = 0; oi < (oldN.outputs || []).length; oi++) {
            const out = oldN.outputs[oi];
            const dstLinks = [...(out.links || [])];
            const newOi = (newN.outputs || []).findIndex((no) => no.name === out.name || no.type === out.type);
            if (newOi < 0) continue;
            for (const lid of dstLinks) {
                const link = g.links?.[lid];
                const dst = link ? g.getNodeById?.(link.target_id) : null;
                if (dst) newN.connect(newOi, dst, link.target_slot);
            }
        }
        g.remove(oldN);
        g.setDirtyCanvas?.(true, true);
        if (unmapped.length) {
            toast("info", "Precision Guard", `Replaced with ${action.display || action.node}. Unmapped inputs left unconnected: ${unmapped.join(", ")}`);
        } else {
            toast("success", "Precision Guard", `Replaced with ${action.display || action.node}.`);
        }
        return;
    }
    if (action.kind === "insert_after" && action.verified) {
        const srcN = action.target_node_id ? findNodeById(action.target_node_id) : targetNode;
        const g = srcN?.graph || app.graph;
        if (!srcN || !g || typeof window.LiteGraph?.createNode !== "function") return;
        const newN = window.LiteGraph.createNode(action.node);
        if (!newN) {
            toast("warn", "Precision Guard", `Node '${action.node}' is not registered.`);
            return;
        }
        newN.pos = [srcN.pos[0] + (srcN.size?.[0] || 220) + 40, srcN.pos[1]];
        g.add(newN);
        const imgOut = (srcN.outputs || []).findIndex((o) => String(o.type).toUpperCase() === "IMAGE");
        const imgIn = (newN.inputs || []).findIndex((i) => String(i.type).toUpperCase() === "IMAGE");
        if (imgOut >= 0 && imgIn >= 0) srcN.connect(imgOut, newN, imgIn);
        g.setDirtyCanvas?.(true, true);
        toast("success", "Precision Guard", `Added ${action.display || action.node} after node.`);
    }
}

// ── Popover UI (Contract v1.1 §5) ────────────────────────────────────────────────────────────

function closePopover() {
    if (_popover) { _popover.remove(); _popover = null; }
}

function openPopover(ev, node, clientX, clientY) {
    ensureStyles();
    closePopover();
    const badge = badgeForEvent(ev);
    const isWarn = (badge?.tone || ev.severity) === "warn";

    const pop = document.createElement("div");
    pop.className = `c2c-pg-pop${isWarn ? " c2c-pg-pop--warn" : ""}`;
    pop.addEventListener("pointerdown", (e) => e.stopPropagation());

    // Header
    const hdr = document.createElement("div");
    hdr.className = "c2c-pg-pop__hdr";
    const tag = document.createElement("span");
    tag.className = `c2c-pg-pop__tag ${isWarn ? "c2c-pg-pop__tag--warn" : "c2c-pg-pop__tag--info"}`;
    tag.textContent = badge?.text || ev.verdict || "precision";
    const cls = document.createElement("span");
    cls.className = "c2c-pg-pop__cls";
    cls.textContent = `${ev.class_type || "Node"} #${ev.display_node_id ?? ev.node_id}`;
    const xBtn = document.createElement("button");
    xBtn.type = "button";
    xBtn.className = "c2c-pg-pop__close";
    xBtn.textContent = "✕";
    xBtn.onclick = closePopover;
    hdr.append(tag, cls, xBtn);
    pop.appendChild(hdr);

    // 1. What happened
    const msg = document.createElement("div");
    msg.className = "c2c-pg-pop__msg";
    msg.textContent = ev.message || "Precision event detected.";
    pop.appendChild(msg);

    // Metadata chips
    const meta = document.createElement("div");
    meta.className = "c2c-pg-pop__meta";
    if (ev.in_grid && ev.out_grid) {
        const sp = document.createElement("span"); sp.textContent = `${ev.in_grid} → ${ev.out_grid}`; meta.appendChild(sp);
    }
    if (ev.source?.kind === "unknown") {
        const sp = document.createElement("span"); sp.textContent = "source depth unknown"; meta.appendChild(sp);
    } else if (ev.source?.bits) {
        const sp = document.createElement("span"); sp.textContent = `src ${ev.source.bits}-bit${ev.source.hdr ? " HDR" : ""}`; meta.appendChild(sp);
    }
    if (ev.rescue) {
        const sp = document.createElement("span");
        sp.textContent = `${ev.rescue.strategy} ~${ev.rescue.ceiling_bits}b (${ev.rescue.cost_x}×)`;
        meta.appendChild(sp);
    }
    const ov = node?.properties?.c2c_precision;
    if (ov && ov !== "inherit") {
        const sp = document.createElement("span"); sp.textContent = `override: ${ov}`; meta.appendChild(sp);
    }
    if (meta.childElementCount) pop.appendChild(meta);

    // 2. Why it was not fixed
    if (ev.reason) {
        const why = document.createElement("div");
        why.className = "c2c-pg-pop__why";
        why.textContent = reasonTextFor(ev.reason);
        pop.appendChild(why);
    }

    // 3. Actions
    const acts = document.createElement("div");
    acts.className = "c2c-pg-pop__acts";
    const list = Array.isArray(ev.actions) ? ev.actions : [];
    let addedAction = false;

    for (const a of list) {
        if ((a.kind === "replace_node" || a.kind === "insert_after") && !a.verified) continue;
        const b = document.createElement("button");
        b.type = "button";
        b.className = a.kind === "open_doc" ? "c2c-pg-btn c2c-pg-btn--muted" : "c2c-pg-btn c2c-pg-btn--pri";
        if (a.kind === "replace_node") b.textContent = `Replace with ${a.display || a.node}`;
        else if (a.kind === "set_widget") b.textContent = a.label || `Set ${a.widget} to ${a.value}`;
        else if (a.kind === "set_override") b.textContent = a.value === "repair" ? "Try repair on this node" : `Set node: ${a.value}`;
        else if (a.kind === "set_setting") b.textContent = `Enable ${String(a.id || "").split(".").pop()}`;
        else if (a.kind === "insert_after") b.textContent = `Add ${a.display || a.node} after`;
        else if (a.kind === "open_doc") b.textContent = "Learn more ↗";
        else continue;
        b.onclick = async () => { await runAction(a, ev, node); closePopover(); };
        acts.appendChild(b);
        addedAction = true;
    }

    if (isWarn && !addedAction) {
        const noFix = document.createElement("button");
        noFix.type = "button";
        noFix.className = "c2c-pg-btn c2c-pg-btn--muted";
        noFix.textContent = "No fix available · Docs ↗";
        noFix.onclick = () => { runAction({ kind: "open_doc", anchor: "limits" }, ev, node); closePopover(); };
        acts.appendChild(noFix);
    }

    if (isWarn) {
        // v1.1 rule 4: UI always adds "Stop checking this node" once on warn badges
        const stopBtn = document.createElement("button");
        stopBtn.type = "button";
        stopBtn.className = "c2c-pg-btn c2c-pg-btn--muted";
        stopBtn.textContent = "Stop checking this node";
        stopBtn.onclick = () => {
            setNodeOverride(node, "off");
            toast("info", "Precision Guard", "Node set to 'off'. Applies from next run.");
            closePopover();
        };
        acts.appendChild(stopBtn);

        // v1.1 rule 6: Only show "Ignore this node type" when classesAvailable === true (S3+)
        if (_cfg.classesAvailable && ev.class_type) {
            const ignBtn = document.createElement("button");
            ignBtn.type = "button";
            ignBtn.className = "c2c-pg-btn c2c-pg-btn--danger";
            ignBtn.textContent = "Ignore this node type";
            ignBtn.onclick = async () => {
                try {
                    const r = await api.fetchApi("/c2c/precision/classes", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ deny_add: [ev.class_type] }),
                    });
                    if (r.ok) toast("info", "Precision Guard", `Ignored '${ev.class_type}' for future runs.`);
                    else toast("warn", "Precision Guard", `Could not ignore type (HTTP ${r.status}).`);
                } catch (_e) { toast("warn", "Precision Guard", "Request failed."); }
                closePopover();
            };
            acts.appendChild(ignBtn);
        }
    }

    pop.appendChild(acts);
    document.body.appendChild(pop);

    // Clamp inside viewport
    const r = pop.getBoundingClientRect();
    const x = Math.max(8, Math.min(window.innerWidth - r.width - 8, (clientX || 200) + 8));
    const y = Math.max(8, Math.min(window.innerHeight - r.height - 8, (clientY || 160) + 8));
    pop.style.left = `${x}px`;
    pop.style.top = `${y}px`;
    _popover = pop;
}

document.addEventListener("pointerdown", (e) => {
    if (_popover && !_popover.contains(e.target)) closePopover();
}, true);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closePopover(); });

// ── Nodes 2.0 DOM Badges ─────────────────────────────────────────────────────────────────────

function syncNodes20Badges() {
    if (!window.LiteGraph?.vueNodesMode) return;
    ensureStyles();
    const activeIds = new Set();
    for (const [id, ev] of _records.entries()) {
        const badge = badgeForEvent(ev);
        if (!badge) continue;
        const el = document.querySelector(`[data-node-id="${CSS.escape(id)}"]`);
        if (!el) continue;
        activeIds.add(id);
        let btn = el.querySelector(":scope > .c2c-pg-v2");
        if (!btn) {
            btn = document.createElement("button");
            btn.type = "button";
            el.appendChild(btn);
        }
        const node = findNodeById(id);
        btn.className = `c2c-pg-v2 ${badge.tone === "warn" ? "c2c-pg-v2--warn" : "c2c-pg-v2--info"}`;
        btn.textContent = badge.text;
        btn.title = tooltipFor(ev, node);
        btn.onclick = (e) => {
            e.stopPropagation();
            openPopover(ev, node, e.clientX, e.clientY);
        };
    }
    for (const old of document.querySelectorAll(".c2c-pg-v2")) {
        const hostId = old.parentElement?.getAttribute("data-node-id");
        if (!hostId || !activeIds.has(hostId)) old.remove();
    }
}

// ── LiteGraph Canvas Badge Drawing & Click Hit-Test ──────────────────────────────────────────

function drawLiteGraphBadge(node, ctx) {
    if (!node || window.LiteGraph?.vueNodesMode) return;
    const ev = _records.get(String(node.id));
    if (!ev) { _badgeRects.delete(node); return; }
    const badge = badgeForEvent(ev);
    if (!badge) { _badgeRects.delete(node); return; }

    ctx.save();
    ctx.font = BADGE_FONT;
    let boxW = _widthCache.get(badge.text);
    if (boxW === undefined) {
        boxW = Math.ceil(ctx.measureText(badge.text).width) + 12;
        _widthCache.set(badge.text, boxW);
    }
    const boxH = 15;
    const x = 6;
    const y = -17;
    const isWarn = badge.tone === "warn";

    ctx.fillStyle = isWarn ? "rgba(18, 7, 16, 0.96)" : "rgba(14, 9, 27, 0.96)";
    ctx.strokeStyle = isWarn ? "#ff2a55" : "#a855f7";
    ctx.lineWidth = 1;
    if (ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(x, y, boxW, boxH, 4);
        ctx.fill();
        ctx.stroke();
    } else {
        ctx.fillRect(x, y, boxW, boxH);
        ctx.strokeRect(x, y, boxW, boxH);
    }
    ctx.fillStyle = isWarn ? "#ff8ba3" : "#e9d5ff";
    ctx.textBaseline = "middle";
    ctx.fillText(badge.text, x + 6, y + boxH / 2 + 0.5);
    ctx.restore();

    _badgeRects.set(node, { x, y, w: boxW, h: boxH, ev });
}

function patchCanvasAndContextMenu() {
    const rt = getRuntime();
    if (window.LGraphCanvas?.prototype) {
        rt.safePatch(window.LGraphCanvas.prototype, "drawNode", (orig) => function (node, ctx) {
            const r = orig.apply(this, arguments);
            try { drawLiteGraphBadge(node, ctx); } catch (_e) { /* never break canvas */ }
            return r;
        });

        rt.safePatch(window.LGraphCanvas.prototype, "processMouseDown", (orig) => function (e) {
            try {
                if (e && e.button === 0 && this.graph && !window.LiteGraph?.vueNodesMode) {
                    const gx = e.canvasX, gy = e.canvasY;
                    if (Number.isFinite(gx) && Number.isFinite(gy)) {
                        for (const n of this.graph._nodes || []) {
                            const rect = _badgeRects.get(n);
                            if (!rect) continue;
                            const lx = gx - n.pos[0], ly = gy - n.pos[1];
                            if (lx >= rect.x && lx <= rect.x + rect.w && ly >= rect.y && ly <= rect.y + rect.h) {
                                openPopover(rect.ev, n, e.clientX, e.clientY);
                                e.stopPropagation?.();
                                return true;
                            }
                        }
                    }
                }
            } catch (_err) { /* fall through */ }
            return orig.apply(this, arguments);
        });

        // Per-node override context menu (Contract v1.1 §6)
        rt.safePatch(window.LGraphCanvas.prototype, "getNodeMenuOptions", (orig) => function (node) {
            const opts = orig.apply(this, arguments) || [];
            if (!node) return opts;
            const cur = node.properties?.c2c_precision || "inherit";
            const inSub = isInsideSubgraph(node);
            const subNote = inSub ? " (applies to every subgraph instance)" : "";
            const mkOpt = (val, label) => ({
                content: `${cur === val ? "● " : "   "}${label}`,
                callback: () => setNodeOverride(node, val),
            });
            opts.push(null, {
                content: `Precision: ${cur}${inSub ? " [subgraph]" : ""}`,
                title: `Per-node Precision Guard override${subNote}`,
                has_submenu: true,
                submenu: {
                    options: [
                        mkOpt("inherit", "Inherit (global setting)"),
                        mkOpt("off", "Off (stop checking this node)"),
                        mkOpt("detect", "Detect only"),
                        mkOpt("repair", _cfg.repairAvailable ? "Repair" : "Repair (unavailable)"),
                    ],
                },
            });
            return opts;
        });
    }
}

// ── Backend Config Sync & /last Hydration ────────────────────────────────────────────────────

async function fetchConfig() {
    try {
        const r = await api.fetchApi("/c2c/precision/config");
        if (!r.ok) return;
        const data = await r.json();
        applyConfigSnapshot(data);
    } catch (_e) { /* server may be older */ }
}

function applyConfigSnapshot(data) {
    if (!data || typeof data !== "object") return;
    _cfg = { ..._cfg, ...data };
    applySettingLocks();
}

function applySettingLocks() {
    const locked = new Set(Array.isArray(_cfg.env_locked) ? _cfg.env_locked : []);
    const settingsObj = app.extensionManager?.setting?.settings;
    if (!settingsObj) return;
    for (const id of Object.keys(CONFIG_FIELD_BY_SETTING)) {
        const def = settingsObj[id];
        if (!def) continue;
        const isEnvLocked = locked.has(id);
        const repairBlocked = !_cfg.repairAvailable && (id === "c2c.precision.lanczosFloat");
        def.attrs = { ...(def.attrs || {}), disabled: isEnvLocked || repairBlocked };
        if (isEnvLocked) def.tooltip = "Set by environment variable";
        else if (repairBlocked && _cfg.repairReason) def.tooltip = _cfg.repairReason;
    }
}

async function pushConfigChange(settingId, value) {
    const field = CONFIG_FIELD_BY_SETTING[settingId];
    if (!field) return; // c2c.precision.badges is front-end only — NEVER POST
    if (Array.isArray(_cfg.env_locked) && _cfg.env_locked.includes(settingId)) {
        toast("warn", "Precision Guard", `${settingId} is set by environment variable.`);
        return;
    }
    try {
        const r = await api.fetchApi("/c2c/precision/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [field]: value }),
        });
        if (r.ok) {
            applyConfigSnapshot(await r.json());
        } else {
            const err = await r.json().catch(() => ({}));
            if (r.status === 409) toast("warn", "Precision Guard", `Locked by environment variable (${field}).`);
            else if (r.status === 400) toast("warn", "Precision Guard", err.error || `Invalid value for ${field}.`);
        }
    } catch (_e) { /* offline */ }
}

function hookSettingsChanges() {
    const settingsObj = app.extensionManager?.setting?.settings;
    if (!settingsObj) return;
    const allIds = [...Object.keys(CONFIG_FIELD_BY_SETTING), "c2c.precision.badges"];
    for (const id of allIds) {
        const def = settingsObj[id];
        if (!def || def.__c2cPgHooked) continue;
        def.__c2cPgHooked = true;
        const prev = def.onChange;
        def.onChange = function (newVal, oldVal) {
            const r = prev?.apply(this, arguments);
            if (id === "c2c.precision.badges") {
                _badgesPref = String(newVal || "warnings");
                app.graph?.setDirtyCanvas?.(true, true);
                syncNodes20Badges();
            } else if (newVal !== oldVal) {
                pushConfigChange(id, newVal);
            }
            return r;
        };
    }
}

async function hydrateFromLast() {
    try {
        const r = await api.fetchApi("/c2c/precision/last");
        if (!r.ok) return; // 404 before first run or 403 remote — ignore cleanly
        const data = await r.json();
        for (const rec of data?.records || []) {
            const key = String(rec?.display_node_id ?? rec?.node_id ?? "");
            if (key) _records.set(key, rec);
        }
        app.graph?.setDirtyCanvas?.(true, true);
        syncNodes20Badges();
    } catch (_e) { /* ignore */ }
}

// ── Extension Registration ───────────────────────────────────────────────────────────────────

app.registerExtension({
    name: "C2C.PrecisionGuard",
    async setup() {
        _badgesPref = String(getSetting("c2c.precision.badges", "warnings"));
        patchCanvasAndContextMenu();
        hookSettingsChanges();
        await fetchConfig();
        await hydrateFromLast();

        api.addEventListener("c2c.precision.node", (e) => {
            const ev = e?.detail;
            const key = String(ev?.display_node_id ?? ev?.node_id ?? "");
            if (!key) return;
            _records.set(key, ev);
            app.graph?.setDirtyCanvas?.(true, true);
            syncNodes20Badges();
        });

        api.addEventListener("c2c.precision.summary", () => {
            app.graph?.setDirtyCanvas?.(true, true);
            syncNodes20Badges();
        });

        api.addEventListener("c2c.precision.config", (e) => {
            if (e?.detail) applyConfigSnapshot(e.detail);
        });
    },
});
