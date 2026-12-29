/**
 * c2c_precision_guard.js — L9.605 Precision Guard Front-End (CONTRACT v1.1, S2 rev 2).
 *
 * Lone-Wolf Obsidian + Deep Violet + Blood Crimson per-node precision badges,
 * interactive action popover, per-node override context menu (`node.properties.c2c_precision`),
 * settings sync with `POST /c2c/precision/config`, and reload hydration via `GET /c2c/precision/last`.
 *
 * Rules:
 *  - Never computes verdicts in JS and never polls the graph.
 *  - Never patches `queuePrompt` (backend reads `node.properties.c2c_precision` from workflow).
 *  - `c2c.precision.badges` is front-end only (never POSTed to `/c2c/precision/config`).
 *  - Supports LiteGraph canvas, Nodes 2.0 DOM, and subgraphs (worst-severity per display key).
 *
 * License: Apache-2.0
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { getRuntime } from "./_c2c_runtime.js";

const DOC_BASE = "https://github.com/Code2Collapse/ComfyUI-CustomNodePacks/blob/main/docs/precision-guard.md";
const STYLE_ID = "c2c-precision-guard-v1";
const BADGE_FONT = "700 11px ui-monospace, SFMono-Regular, Menlo, monospace";

const CONFIG_FIELD_BY_SETTING = {
    "c2c.precision.mode": "mode",
    "c2c.precision.universal": "universal",
    "c2c.precision.repairLevel": "repairLevel",
    "c2c.precision.hdrRescue": "hdrRescue",
    "c2c.precision.maxCostX": "maxCostX",
    "c2c.precision.lanczosFloat": "lanczosFloat",
    "c2c.precision.ioAdvisor": "ioAdvisor",
};

const SEV_RANK = { none: 0, info: 1, warn: 2 };

const REASON_TEXT = {
    not_allowlisted: "This node has no safe repair recipe.",
    condition: "Repair works only with other settings on this node.",
    input_8bit: "The source is 8-bit, so nothing is lost.",
    input_generated: "The source is generated (not a high-bit file); you can still try repair on this node.",
    source_unknown: "The source bit depth is unknown, so this may be a real loss.",
    cost: (cfg) => `Repair would be more than ${cfg.maxCostX ?? 6}x slower.`,
    ram: "Not enough memory to repair.",
    vram: "Not enough memory to repair.",
    async: "This kind of node cannot be re-run safely.",
    list: "This kind of node cannot be re-run safely.",
    impure: "This kind of node cannot be re-run safely.",
    ui_output: "This node writes a UI preview/output and cannot be re-run safely.",
    carrier: "Output uses bf16 carrier precision.",
    vetoed: "This repair recipe failed its check earlier; original output kept.",
    envelope: "Repair was tried and failed its check; original output kept.",
    headroom: "Repair ran out of HDR headroom; original output kept.",
    shape: "Repair changed the output shape; original output kept.",
    pending: "Repair is pending.",
    mode: "This node is set to detect only.",
    hdr_rescue_off: "HDR rescue is turned off in Precision Guard settings.",
    hdr_not_supported: "No HDR repair for this node.",
    io_reader: "This loader reads the file as 8-bit, but the file holds more (10/12/16-bit or HDR).",
    io_feed: "The file format is high-bit, but the data sent to the encoder is 8-bit, so the extra bits are empty.",
    io_format: "This file format stores 8-bit / clips HDR.",
    slow: "Plain run exceeded 1.0 s, so universal repair skipped re-running it.",
    nondeterministic: "This node produced different outputs on identical input; never re-run.",
    side_effect: "A repair pass wrote a file or used the network; blocked from re-running.",
    no_gain: "Repair recovered too little sub-8-bit detail to justify re-running.",
    not_pointwise: "Node is not per-channel pointwise; fell back or skipped.",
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
    universal: true,
    repairLevel: "balanced",
    hdrRescue: true,
    maxCostX: 6,
    lanczosFloat: true,
    ioAdvisor: true,
    env_locked: [],
};
let _badgesPref = "warnings"; // "off" | "warnings" | "all"
let _syncingFromServer = false;

// Records stored PER root LGraph instance (WeakMap) so switching between already-open
// workflow tabs in fe 1.61+ never leaks Workflow A's badges onto Workflow B, AND switching
// back to Workflow A still shows A's badges without re-running!
const _graphStores = new WeakMap();
const _fallbackStore = { byDisplay: new Map(), byExecId: new Map() };

function rootGraphOf(g) {
    return g?.rootGraph || app.graph || g || null;
}

function storeFor(g) {
    const root = rootGraphOf(g);
    if (!root || typeof root !== "object") return _fallbackStore;
    let st = _graphStores.get(root);
    if (!st) {
        st = { byDisplay: new Map(), byExecId: new Map() };
        _graphStores.set(root, st);
    }
    return st;
}

const _badgeRects = new WeakMap(); // node -> { x, y, w, h, ev } in node-local coords
const _widthCache = new Map();
let _popover = null;
let _hookedCanvasEl = null;

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-pg-pop{position:fixed;z-index:99999;min-width:280px;max-width:360px;padding:10px 12px;border-radius:8px;
  background:var(--cu-ground);border:1px solid var(--cu-edge-strong);box-shadow:0 12px 32px rgba(0,0,0,.72),0 0 18px rgba(225, 29, 72,.18);
  color:var(--cu-ink);font:12px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
.c2c-pg-pop--warn{border-color:rgba(255,42,85,.65);box-shadow:0 12px 32px rgba(0,0,0,.75),0 0 16px rgba(255,42,85,.2)}
.c2c-pg-pop__hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.c2c-pg-pop__tag{padding:2px 7px;border-radius:4px;font:700 11px/1.2 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.05em}
.c2c-pg-pop__tag--warn{background:rgba(255,42,85,.18);border:1px solid var(--cu-danger);color:var(--cu-series-4)}
.c2c-pg-pop__tag--info{background:rgba(225, 29, 72,.2);border:1px solid var(--cu-accent);color:var(--cu-ink)}
.c2c-pg-pop__cls{font:600 11px/1 ui-monospace,monospace;color:var(--cu-ink-dim);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.c2c-pg-pop__close{border:none;background:transparent;color:var(--cu-ink-dim);font-size:14px;cursor:pointer;padding:0 2px}
.c2c-pg-pop__close:hover{color:var(--cu-on-accent)}
.c2c-pg-pop__msg{color:var(--cu-ink);margin-bottom:6px;font-size:12px}
.c2c-pg-pop__why{padding:6px 8px;border-radius:5px;background:var(--cu-panel);border:1px solid var(--cu-edge);
  color:var(--cu-ink-soft);font-size:11px;margin-bottom:8px}
.c2c-pg-pop__meta{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px;font:600 11px/1 ui-monospace,monospace;color:var(--cu-ink-soft)}
.c2c-pg-pop__meta>span{display:inline-flex;align-items:center;gap:4px;padding:2px 5px;border-radius:4px;background:var(--cu-raised);border:1px solid var(--cu-edge)}
.c2c-pg-pop__meta>span.c2c-pg-pop__cost--warn{border-color:rgba(245,194,107,.55);color:var(--cu-warn)}
.c2c-pg-pop__basis{display:inline-flex;align-items:center;gap:3px;padding:1px 4px;border-radius:3px;
  font:700 11px/1.1 ui-monospace,monospace;letter-spacing:.03em;text-transform:lowercase;
  background:rgba(225, 29, 72,.14);border:1px solid rgba(225, 29, 72,.35);color:var(--cu-ink-soft)}
.c2c-pg-pop__basis--learned{background:rgba(251, 113, 133,.26);border-color:var(--cu-accent);color:var(--cu-ink)}
.c2c-pg-pop__basis--prior{background:rgba(110,96,158,.18);border-color:var(--cu-edge-strong);color:var(--cu-ink-soft)}
.c2c-pg-pop__basis--static{background:rgba(255,255,255,.04);border-color:var(--cu-edge);color:var(--cu-ink-dim)}
.c2c-pg-pop__basis svg{width:9px;height:9px;flex:0 0 auto;display:block}
.c2c-pg-pop__acts{display:flex;flex-wrap:wrap;gap:5px}
.c2c-pg-btn{height:24px;padding:0 9px;border-radius:5px;border:1px solid var(--cu-edge-strong);background:var(--cu-raised);
  color:var(--cu-ink);font:600 11px/1 system-ui,sans-serif;cursor:pointer;transition:all .12s}
.c2c-pg-btn:hover{border-color:var(--cu-accent);background:var(--cu-panel);color:var(--cu-on-accent)}
.c2c-pg-btn--pri{border-color:var(--cu-accent);background:rgba(225, 29, 72,.26);color:var(--cu-on-accent)}
.c2c-pg-btn--muted{border-color:var(--cu-edge);background:var(--cu-sunken);color:var(--cu-ink-soft)}
.c2c-pg-btn--danger{border-color:rgba(255,42,85,.5);background:rgba(255,42,85,.14);color:var(--cu-series-4)}
.c2c-pg-btn--danger:hover{border-color:var(--cu-danger);background:rgba(255,42,85,.3);color:var(--cu-on-accent)}
.c2c-pg-v2{position:absolute;top:-19px;left:6px;z-index:20;height:16px;padding:0 6px;border-radius:4px;
  font:700 11px/15px ui-monospace,monospace;cursor:pointer;white-space:nowrap;pointer-events:auto}
.c2c-pg-v2--warn{background:var(--cu-ground);border:1px solid var(--cu-danger);color:var(--cu-series-4)}
.c2c-pg-v2--info{background:var(--cu-ground);border:1px solid var(--cu-accent);color:var(--cu-ink)}
.c2c-pg-uni-modal{position:fixed;inset:0;z-index:100020;background:rgba(4,3,9,.82);backdrop-filter:blur(6px);
  display:flex;align-items:center;justify-content:center;padding:18px}
.c2c-pg-uni-box{width:560px;max-width:94vw;max-height:80vh;display:flex;flex-direction:column;gap:8px;padding:12px 14px;
  border-radius:10px;background:var(--cu-sunken);border:1px solid var(--cu-edge-strong);box-shadow:0 20px 60px rgba(0,0,0,.85);
  color:var(--cu-ink);font:12px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
.c2c-pg-uni-list{display:flex;flex-direction:column;gap:4px;overflow-y:auto;max-height:54vh;padding-right:2px}
.c2c-pg-uni-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 8px;border-radius:6px;
  background:var(--cu-panel);border:1px solid rgba(225, 29, 72,.16)}
.c2c-pg-uni-name{font:600 11px/1.25 ui-monospace,monospace;color:var(--cu-ink);word-break:break-all}
.c2c-pg-uni-tags{display:flex;flex-wrap:wrap;gap:4px;margin-top:3px}
.c2c-pg-uni-chip{padding:1px 6px;border-radius:4px;font:700 11px/1.2 ui-monospace,monospace;background:var(--cu-raised);color:var(--cu-ink-soft)}
.c2c-pg-uni-chip--ok{background:rgba(110,201,155,.18);color:var(--cu-ok)}
.c2c-pg-uni-chip--warn{background:rgba(255,42,85,.18);color:var(--cu-series-4)}
.c2c-pg-uni-chip--muted{background:rgba(255,255,255,.06);color:var(--cu-ink-dim)}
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

// ── Record Storage & Worst-Severity Resolution ───────────────────────────────────────────────

function recordEvent(ev, targetGraph) {
    if (!ev) return null;
    const dispKey = String(ev.display_node_id ?? ev.node_id ?? "");
    const execKey = String(ev.node_id ?? dispKey);
    if (!dispKey) return null;
    const st = storeFor(targetGraph || app.graph);
    st.byExecId.set(execKey, ev);
    let bucket = st.byDisplay.get(dispKey);
    if (!bucket) { bucket = new Map(); st.byDisplay.set(dispKey, bucket); }
    bucket.set(execKey, ev);
    return dispKey;
}

function clearRecords(targetGraph) {
    const st = storeFor(targetGraph || app.graph);
    st.byDisplay.clear();
    st.byExecId.clear();
    closePopover();
    for (const old of document.querySelectorAll(".c2c-pg-v2")) old.remove();
}

function pickWorst(iterable) {
    let best = null;
    let bestRank = -1;
    for (const ev of iterable) {
        const r = SEV_RANK[ev?.severity || "none"] ?? 0;
        if (r > bestRank) { best = ev; bestRank = r; }
    }
    return best;
}

function isInsideSubgraph(node) {
    return Boolean(node?.graph && app.graph && node.graph !== app.graph);
}

function nodeClassOf(node) {
    return String(node?.comfyClass || node?.type || "");
}

function matchesNodeClass(ev, node) {
    if (!ev?.class_type || !node) return true;
    const cls = nodeClassOf(node);
    // For a subgraph host node, its class is a UUID / subgraph type, while inner ev.class_type is the inner node class.
    if (node.subgraph || String(ev.node_id || "").includes(":")) return true;
    return ev.class_type === cls;
}

function resolveEventForNode(node) {
    if (!node) return null;
    const st = storeFor(node.graph || app.graph);
    const idStr = String(node.id);
    if (isInsideSubgraph(node)) {
        // Inside a subgraph: match only execution records whose path ends with `:${idStr}` and class matches
        const cls = nodeClassOf(node);
        const matches = [];
        for (const [execId, ev] of st.byExecId.entries()) {
            if (!execId.includes(":")) continue;
            const last = execId.slice(execId.lastIndexOf(":") + 1);
            if (last === idStr && (!ev.class_type || ev.class_type === cls)) matches.push(ev);
        }
        return pickWorst(matches);
    }
    const bucket = st.byDisplay.get(idStr);
    if (!bucket || !bucket.size) return null;
    const worst = pickWorst(bucket.values());
    if (!worst || !matchesNodeClass(worst, node)) return null;
    return worst;
}

// ── Badge Formatting (Contract v1.1 §4) ──────────────────────────────────────────────────────

function plainVerdictBadge(verdict, ev) {
    switch (verdict) {
        case "quantised":
            if (ev?.severity === "info") {
                if (ev?.reason === "source_unknown" || ev?.source?.kind === "unknown") {
                    return { text: "8-bit (src ?)", tone: "info" };
                }
                return { text: "8-bit (src 8-bit)", tone: "info" };
            }
            return { text: "8-bit", tone: "warn" };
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
            const isUni = Boolean(ev?.rescue?.universal);
            if (isUni) {
                const txt = Number.isFinite(Number(bits)) ? `rescued ~${Math.round(Number(bits))}b · uni` : "rescued · universal";
                return { text: txt, tone: "info" };
            }
            const b = Number.isFinite(Number(bits)) ? Math.round(Number(bits)) : "?";
            return { text: `rescued ~${b} bit`, tone: "info" };
        }
        case "rescue_failed":
            return { text: "rescue failed", tone: "warn" };
        case "io_8bit_reader":
            return { text: ev?.source?.bits ? `8-bit reader (${ev.source.bits}b)` : "8-bit reader", tone: "warn" };
        case "io_8bit_writer":
            return { text: "8-bit save", tone: ev?.severity === "warn" ? "warn" : "info" };
        case "io_hdr_clamp":
            return { text: "HDR clipped on save", tone: "warn" };
        case "fake_highbit":
            return { text: "fake 10-bit", tone: ev?.severity === "warn" ? "warn" : "info" };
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
        const env = ev.rescue.envelope_check ? `, check: ${ev.rescue.envelope_check}` : "";
        const gateX = ev.rescue.cost_x_gate ?? ev.rescue.cost_x ?? "?";
        const basis = ev.rescue.cost_basis ? ` [${ev.rescue.cost_basis}]` : "";
        const meas = ev.rescue.cost_x_measured != null ? `, measured ${Number(ev.rescue.cost_x_measured).toFixed(1)}×` : "";
        const det = ev.rescue.cost_detect_ms != null ? ` (detect ${Number(ev.rescue.cost_detect_ms).toFixed(1)} ms)` : "";
        const ceil = ev.rescue.ceiling_bits != null ? `~${Math.round(Number(ev.rescue.ceiling_bits))}-bit, ` : "";
        parts.push(`Rescue: ${ev.rescue.strategy || "?"} (${ceil}${gateX}×${basis}${meas}${det}${env})`);
        if (ev.rescue.cost_note) parts.push(ev.rescue.cost_note);
    }
    if (ev.source?.kind === "unknown") parts.push("source depth unknown");
    const ov = node?.properties?.c2c_precision;
    if (ov && ov !== "inherit") parts.push(`override: ${ov}`);
    return parts.filter(Boolean).join(" · ");
}

// ── Graph Helpers (fe 1.53 Map-safe Links + Subgraphs) ───────────────────────────────────────

function getLinkObj(g, linkId) {
    if (!g || linkId == null) return null;
    if (typeof g.getLink === "function") return g.getLink(linkId) || null;
    if (g.links instanceof Map) return g.links.get(linkId) || null;
    return g.links?.[linkId] || null;
}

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

function markWorkflowChanged() {
    const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
    if (!tracker) return;
    if (typeof tracker.afterChange === "function" && typeof tracker.beforeChange === "function") {
        tracker.beforeChange();
        tracker.afterChange();
    } else if (typeof tracker.checkState === "function") {
        tracker.checkState();
    }
}

function setNodeOverride(node, val) {
    if (!node) return;
    node.properties = node.properties || {};
    if (!val || val === "inherit") delete node.properties.c2c_precision;
    else node.properties.c2c_precision = val;
    node.graph?.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    markWorkflowChanged();
    syncAllNodes20Badges();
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
        // Setting onChange hook already POSTs to /c2c/precision/config (no double-POST).
        await setSetting(action.id, action.value);
        toast("info", "Precision Guard", `Updated ${action.id} -> ${action.value}.`);
        return;
    }
    if (action.kind === "set_widget") {
        const n = action.target_node_id ? findNodeById(action.target_node_id) : targetNode;
        const wName = String(action.widget || "");
        // Resolve exact name first (V3 dynamic combos like "format.bit_depth"), then leaf fallback ("bit_depth")
        let w = n?.widgets?.find((x) => x?.name === wName);
        if (!w && wName.includes(".")) {
            const leaf = wName.split(".").pop();
            w = n?.widgets?.find((x) => x?.name === leaf);
        }
        if (!w) {
            toast("warn", "Precision Guard", `Widget '${wName}' not found on node.`);
            return;
        }
        let val = action.value;
        if (Array.isArray(w.options?.values) && !w.options.values.includes(val)) {
            const match = w.options.values.find((v) => String(v) === String(val));
            if (match !== undefined) val = match;
        }
        w.value = val;
        try { w.callback?.(val, app.canvas, n); } catch (_e) { /* */ }
        n.setDirtyCanvas?.(true, true);
        markWorkflowChanged();
        toast("success", "Precision Guard", `Set ${w.name} = ${val}.`);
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
        const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
        tracker?.beforeChange?.();
        try {
            newN.pos = [oldN.pos[0], oldN.pos[1]];
            g.add(newN);
            // Preserve matching widget values (e.g. filename_prefix) on replacement
            for (const ow of oldN.widgets || []) {
                if (!ow?.name || ow.serialize === false) continue;
                const nw = (newN.widgets || []).find((x) => x?.name === ow.name);
                if (!nw) continue;
                if (Array.isArray(nw.options?.values) && !nw.options.values.includes(ow.value)) continue;
                nw.value = ow.value;
                try { nw.callback?.(ow.value, app.canvas, newN); } catch (_e) { /* */ }
            }
            const unmapped = [];
            for (const inp of oldN.inputs || []) {
                if (inp.link == null) continue;
                const link = getLinkObj(g, inp.link);
                if (!link) continue;
                const src = g.getNodeById?.(link.origin_id);
                const dstIdx = (newN.inputs || []).findIndex((ni) => ni.name === inp.name);
                const resolvedDst = dstIdx >= 0 ? dstIdx : (newN.inputs || []).findIndex((ni) => ni.type === inp.type);
                if (src && resolvedDst >= 0) src.connect(link.origin_slot, newN, resolvedDst);
                else unmapped.push(inp.name);
            }
            // Collect outgoing links via graph links (avoid deprecated output.links mutation)
            const outLinks = [];
            const allLinks = g.links instanceof Map ? g.links.values() : Object.values(g.links || {});
            for (const link of allLinks) {
                if (link && link.origin_id === oldN.id) outLinks.push(link);
            }
            for (const link of outLinks) {
                const oldOut = oldN.outputs?.[link.origin_slot];
                const byName = oldOut ? (newN.outputs || []).findIndex((no) => no.name === oldOut.name) : -1;
                const newOi = byName >= 0 ? byName : (oldOut ? (newN.outputs || []).findIndex((no) => no.type === oldOut.type) : -1);
                const dst = g.getNodeById?.(link.target_id);
                if (newOi >= 0 && dst) newN.connect(newOi, dst, link.target_slot);
            }
            g.remove(oldN);
            g.setDirtyCanvas?.(true, true);
            if (unmapped.length) {
                toast("info", "Precision Guard", `Replaced with ${action.display || action.node}. Unmapped inputs: ${unmapped.join(", ")}`);
            } else {
                toast("success", "Precision Guard", `Replaced with ${action.display || action.node}.`);
            }
        } finally {
            tracker?.afterChange?.();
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
        const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
        tracker?.beforeChange?.();
        try {
            newN.pos = [srcN.pos[0] + (srcN.size?.[0] || 220) + 40, srcN.pos[1]];
            g.add(newN);
            const imgOut = (srcN.outputs || []).findIndex((o) => String(o.type).toUpperCase() === "IMAGE");
            const imgIn = (newN.inputs || []).findIndex((i) => String(i.type).toUpperCase() === "IMAGE");
            if (imgOut >= 0 && imgIn >= 0) srcN.connect(imgOut, newN, imgIn);
            g.setDirtyCanvas?.(true, true);
            toast("success", "Precision Guard", `Added ${action.display || action.node} after node.`);
        } finally {
            tracker?.afterChange?.();
        }
    }
}

// ── Popover UI (Contract v1.1 §5) ────────────────────────────────────────────────────────────

function closePopover() {
    if (_popover) { _popover.remove(); _popover = null; }
}

async function openUniversalModal() {
    ensureStyles();
    document.getElementById("c2c-pg-uni-modal")?.remove();
    const wrap = document.createElement("div");
    wrap.id = "c2c-pg-uni-modal";
    wrap.className = "c2c-pg-uni-modal";
    wrap.addEventListener("pointerdown", (e) => { if (e.target === wrap) wrap.remove(); });

    const box = document.createElement("div");
    box.className = "c2c-pg-uni-box";
    box.addEventListener("pointerdown", (e) => e.stopPropagation());

    const hdr = document.createElement("div");
    hdr.className = "c2c-pg-pop__hdr";
    const title = document.createElement("span");
    title.style.cssText = "font:700 13px/1.2 system-ui,sans-serif;color:var(--cu-ink)";
    title.textContent = "Universal 16-Bit Precision Classes";
    const hdrActs = document.createElement("div");
    hdrActs.style.cssText = "display:flex;gap:6px;align-items:center";
    const forgetAllBtn = document.createElement("button");
    forgetAllBtn.type = "button";
    forgetAllBtn.className = "c2c-pg-btn c2c-pg-btn--danger";
    forgetAllBtn.textContent = "Forget all";
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "c2c-pg-pop__close";
    closeBtn.textContent = "✕";
    closeBtn.onclick = () => wrap.remove();
    hdrActs.append(forgetAllBtn, closeBtn);
    hdr.append(title, hdrActs);

    const sub = document.createElement("div");
    sub.style.cssText = "font:11px/1.35 ui-monospace,monospace;color:var(--cu-ink-dim)";
    sub.textContent = "Loading universal repair registry…";

    const list = document.createElement("div");
    list.className = "c2c-pg-uni-list";
    box.append(hdr, sub, list);
    wrap.appendChild(box);
    document.body.appendChild(wrap);

    const renderData = (reg) => {
        const uni = reg?.universal || { classes: {}, excluded: {}, limits: {} };
        const classes = Object.entries(uni.classes || {});
        const excluded = Object.entries(uni.excluded || {});
        const lim = uni.limits || {};
        sub.textContent = `Learned: ${classes.length} · Excluded: ${excluded.length}`
            + (lim.pass0_max_s ? ` · pass0 ≤ ${lim.pass0_max_s}s · qualify ${lim.qualify_runs}×` : "");
        forgetAllBtn.disabled = classes.length === 0;
        list.textContent = "";

        if (!classes.length && !excluded.length) {
            const em = document.createElement("div");
            em.style.cssText = "padding:14px;text-align:center;color:var(--cu-ink-dim);font-size:11.5px";
            em.textContent = "No universal classes learned or excluded yet. Run a workflow in Repair mode with Universal enabled.";
            list.appendChild(em);
            return;
        }

        for (const [ct, st] of classes) {
            const row = document.createElement("div");
            row.className = "c2c-pg-uni-row";
            const left = document.createElement("div");
            const nm = document.createElement("div");
            nm.className = "c2c-pg-uni-name";
            nm.textContent = ct;
            const tags = document.createElement("div");
            tags.className = "c2c-pg-uni-tags";
            const addChip = (txt, mod = "") => {
                const c = document.createElement("span");
                c.className = `c2c-pg-uni-chip${mod ? ` c2c-pg-uni-chip--${mod}` : ""}`;
                c.textContent = txt;
                tags.appendChild(c);
            };
            for (const q of (st?.qualified || [])) addChip(`qualified ${q}`, "ok");
            for (const v of (st?.veto || [])) addChip(`vetoed ${v}`, "warn");
            for (const g of (st?.no_gain || [])) addChip(`no gain ${g}`, "muted");
            if (st?.nondeterministic) addChip("non-deterministic", "warn");
            if (st?.side_effect) addChip(`side effect: ${st.side_effect}`, "warn");
            if (!tags.childElementCount) addChip("qualifying", "");
            left.append(nm, tags);

            const fBtn = document.createElement("button");
            fBtn.type = "button";
            fBtn.className = "c2c-pg-btn c2c-pg-btn--muted";
            fBtn.textContent = "Forget";
            fBtn.onclick = async () => {
                try {
                    const r = await api.fetchApi("/c2c/precision/universal", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ forget: [ct] }),
                    });
                    if (r.ok) {
                        const j = await r.json();
                        renderData(j);
                        toast("info", "Precision Guard", `Forgot universal state for '${ct}'.`);
                    }
                } catch (_e) { /* ignore */ }
            };
            row.append(left, fBtn);
            list.appendChild(row);
        }

        for (const [ct, reason] of excluded) {
            const row = document.createElement("div");
            row.className = "c2c-pg-uni-row";
            row.style.opacity = "0.78";
            const left = document.createElement("div");
            const nm = document.createElement("div");
            nm.className = "c2c-pg-uni-name";
            nm.textContent = ct;
            const tags = document.createElement("div");
            tags.className = "c2c-pg-uni-tags";
            const c = document.createElement("span");
            c.className = "c2c-pg-uni-chip c2c-pg-uni-chip--muted";
            c.textContent = `excluded: ${reason}`;
            tags.appendChild(c);
            left.append(nm, tags);
            row.append(left);
            list.appendChild(row);
        }
    };

    forgetAllBtn.onclick = async () => {
        try {
            const r = await api.fetchApi("/c2c/precision/universal", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ forget: "all" }),
            });
            if (r.ok) {
                const j = await r.json();
                renderData(j);
                toast("info", "Precision Guard", `Forgot ${j.forgotten ?? 0} universal class state(s).`);
            }
        } catch (_e) { /* ignore */ }
    };

    try {
        const r = await api.fetchApi("/c2c/precision/registry");
        if (r.ok) renderData(await r.json());
        else sub.textContent = `Registry unavailable (HTTP ${r.status}).`;
    } catch (_e) {
        sub.textContent = "Failed to load registry.";
    }
}

function openPopover(ev, node, clientX, clientY) {
    ensureStyles();
    closePopover();
    const badge = badgeForEvent(ev);
    const isWarn = (badge?.tone || ev.severity) === "warn";

    const pop = document.createElement("div");
    pop.className = `c2c-pg-pop${isWarn ? " c2c-pg-pop--warn" : ""}`;
    pop.addEventListener("pointerdown", (e) => e.stopPropagation());

    const hdr = document.createElement("div");
    hdr.className = "c2c-pg-pop__hdr";
    const tag = document.createElement("span");
    tag.className = `c2c-pg-pop__tag ${isWarn ? "c2c-pg-pop__tag--warn" : "c2c-pg-pop__tag--info"}`;
    tag.textContent = badge?.text || ev.verdict || "precision";
    const cls = document.createElement("span");
    cls.className = "c2c-pg-pop__cls";
    cls.textContent = `${ev.class_type || "Node"} #${ev.node_id ?? ev.display_node_id}`;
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
        const srcTag = document.createElement("span");
        const isUni = Boolean(ev.rescue.universal);
        srcTag.textContent = isUni
            ? (ev.rescue.qualified ? "universal · qualified" : "universal · qualifying")
            : "allow-list";
        srcTag.style.borderColor = isUni ? "rgba(251, 113, 133,.55)" : "rgba(110,201,155,.45)";
        srcTag.style.color = isUni ? "var(--cu-ink)" : "var(--cu-ok)";
        meta.appendChild(srcTag);
        if (isUni && ev.rescue.gain != null && Number.isFinite(Number(ev.rescue.gain))) {
            const gSp = document.createElement("span");
            gSp.textContent = `gain ${(Number(ev.rescue.gain) * 100).toFixed(0)}%`;
            meta.appendChild(gSp);
        }
        const sp = document.createElement("span");
        if (ev.rescue.cost_note) {
            sp.className = "c2c-pg-pop__cost--warn";
            sp.title = ev.rescue.cost_detect_ms != null
                ? `${ev.rescue.cost_note} (detection: ${Number(ev.rescue.cost_detect_ms).toFixed(1)} ms)`
                : ev.rescue.cost_note;
        } else if (ev.rescue.cost_detect_ms != null) {
            sp.title = `Includes ${Number(ev.rescue.cost_detect_ms).toFixed(1)} ms detection time`;
        }
        const env = ev.rescue.envelope_check ? ` · ${ev.rescue.envelope_check}` : "";
        const gateX = ev.rescue.cost_x_gate ?? ev.rescue.cost_x;
        const meas = ev.rescue.cost_x_measured != null ? ` · measured ${Number(ev.rescue.cost_x_measured).toFixed(1)}×` : "";
        const ceil = ev.rescue.ceiling_bits != null ? ` ~${Math.round(Number(ev.rescue.ceiling_bits))}b` : "";
        const head = document.createTextNode(`${ev.rescue.strategy || "?"}${ceil} (${gateX}×`);
        sp.appendChild(head);
        const basis = ev.rescue.cost_basis;
        if (basis) {
            const bTag = document.createElement("span");
            const bMod = basis === "learned" ? "learned" : (basis === "device_prior" ? "prior" : "static");
            bTag.className = `c2c-pg-pop__basis c2c-pg-pop__basis--${bMod}`;
            const devHint = ev.rescue.device ? ` on ${ev.rescue.device}` : "";
            const basisDesc = basis === "learned"
                ? `Learned from prior repair timing${devHint}`
                : (basis === "device_prior" ? `Device prior estimate${devHint}` : "Static baseline estimate");
            bTag.title = ev.rescue.cost_note ? `${basisDesc} — ${ev.rescue.cost_note}` : basisDesc;
            if (basis === "learned") {
                bTag.innerHTML = `<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="6" cy="6" r="4.6"/><path d="M6 3.4V6l1.8 1.1"/></svg>`;
            }
            const lbl = document.createTextNode(basis === "device_prior" ? "device prior" : basis);
            bTag.appendChild(lbl);
            sp.appendChild(bTag);
        }
        sp.appendChild(document.createTextNode(`${meas}${env})`));
        meta.appendChild(sp);
    }
    const ov = node?.properties?.c2c_precision;
    if (ov && ov !== "inherit") {
        const sp = document.createElement("span"); sp.textContent = `override: ${ov}`; meta.appendChild(sp);
    }
    if (meta.childElementCount) pop.appendChild(meta);
    if (ev.rescue?.cost_note) {
        const cn = document.createElement("div");
        cn.style.cssText = "margin:4px 0 6px;padding:4px 7px;border-radius:5px;border:1px solid rgba(245,194,107,.55);background:rgba(245,194,107,.12);color:var(--cu-warn);font-size:11px;line-height:1.35";
        cn.textContent = ev.rescue.cost_note;
        pop.appendChild(cn);
    }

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
        else if (a.kind === "set_setting") {
            const leaf = String(a.id || "").split(".").pop();
            if (a.label) b.textContent = a.label;
            else if (leaf === "maxCostX") b.textContent = `Allow cost up to ${a.value}x`;
            else if (typeof a.value === "boolean") b.textContent = `${a.value ? "Enable" : "Disable"} ${leaf}`;
            else b.textContent = `Set ${leaf} to ${a.value}`;
        }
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
        // v1.1 rule 4 + review #6: target inner node when inside subgraph, else host node (ancestor fallback covers inner)
        const stopBtn = document.createElement("button");
        stopBtn.type = "button";
        stopBtn.className = "c2c-pg-btn c2c-pg-btn--muted";
        stopBtn.textContent = "Stop checking this node";
        stopBtn.onclick = () => {
            const target = (isInsideSubgraph(node) && ev.node_id) ? (findNodeById(ev.node_id) || node) : node;
            setNodeOverride(target, "off");
            toast("info", "Precision Guard", "Node set to 'off'. Applies from next run.");
            closePopover();
        };
        acts.appendChild(stopBtn);

        // v1.1 rule 6: Hide until S3 flips classesAvailable=true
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
                    else if (r.status === 403) toast("warn", "Precision Guard", "Local browser required to change Precision Guard settings.");
                    else {
                        const err = await r.json().catch(() => ({}));
                        toast("warn", "Precision Guard", err.error || `Could not ignore type (HTTP ${r.status}).`);
                    }
                } catch (_e) { toast("warn", "Precision Guard", "Request failed."); }
                closePopover();
            };
            acts.appendChild(ignBtn);
        }
    }

    if (_cfg.registryAvailable) {
        const uniBtn = document.createElement("button");
        uniBtn.type = "button";
        uniBtn.className = "c2c-pg-btn c2c-pg-btn--muted";
        uniBtn.textContent = "Universal classes…";
        uniBtn.onclick = () => { closePopover(); openUniversalModal(); };
        acts.appendChild(uniBtn);
    }

    pop.appendChild(acts);
    document.body.appendChild(pop);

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
document.addEventListener("wheel", () => closePopover(), { passive: true, capture: true });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closePopover(); });

// ── Nodes 2.0 DOM Badges (O(1) per-node update + full sync on reload/switch) ─────────────────

function syncSingleNode20Badge(dispKey) {
    if (!window.LiteGraph?.vueNodesMode) return;
    ensureStyles();
    const el = document.querySelector(`[data-node-id="${CSS.escape(dispKey)}"]`);
    if (!el) return;
    const node = app.canvas?.graph?._nodes?.find((n) => String(n.id) === dispKey) || findNodeById(dispKey);
    const st = storeFor(node?.graph || app.canvas?.graph || app.graph);
    const ev = node ? resolveEventForNode(node) : pickWorst((st.byDisplay.get(dispKey) || new Map()).values());
    const badge = badgeForEvent(ev);
    let btn = el.querySelector(":scope > .c2c-pg-v2");
    if (!badge) {
        btn?.remove();
        return;
    }
    if (!btn) {
        btn = document.createElement("button");
        btn.type = "button";
        el.appendChild(btn);
    }
    btn.className = `c2c-pg-v2 ${badge.tone === "warn" ? "c2c-pg-v2--warn" : "c2c-pg-v2--info"}`;
    btn.textContent = badge.text;
    btn.title = tooltipFor(ev, node);
    btn.onclick = (e) => {
        e.stopPropagation();
        openPopover(ev, node, e.clientX, e.clientY);
    };
}

function syncAllNodes20Badges() {
    if (!window.LiteGraph?.vueNodesMode) return;
    ensureStyles();
    const activeIds = new Set();
    const g = app.canvas?.graph || app.graph;
    for (const node of g?._nodes || []) {
        const key = String(node.id);
        const ev = resolveEventForNode(node);
        if (!ev) continue;
        const badge = badgeForEvent(ev);
        if (!badge) continue;
        activeIds.add(key);
        syncSingleNode20Badge(key);
    }
    for (const old of document.querySelectorAll(".c2c-pg-v2")) {
        const hostId = old.parentElement?.getAttribute("data-node-id");
        if (!hostId || !activeIds.has(hostId)) old.remove();
    }
}

// ── LiteGraph Canvas Badge Drawing & Capture-Phase Click Hit-Test ────────────────────────────

function drawLiteGraphBadge(node, ctx) {
    if (!node || window.LiteGraph?.vueNodesMode) return;
    const st = _graphStores.get(rootGraphOf(node.graph));
    if (!st || (!st.byDisplay.size && !st.byExecId.size)) return;
    const ev = resolveEventForNode(node);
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
    const titleH = window.LiteGraph?.NODE_TITLE_HEIGHT || 30;
    const boxH = 15;
    const x = 6;
    // Sit cleanly ABOVE the title bar so it never overlaps title text or the collapse button
    const y = -titleH - boxH - 3;
    const isWarn = badge.tone === "warn";

    ctx.fillStyle = isWarn ? "rgba(18, 7, 16, 0.96)" : "rgba(14, 9, 27, 0.96)";
    ctx.strokeStyle = isWarn ? "rgb(255, 42, 85)" : "rgb(244, 63, 94)";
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
    ctx.fillStyle = isWarn ? "rgb(255, 139, 163)" : "rgb(255, 228, 233)";
    ctx.textBaseline = "middle";
    ctx.fillText(badge.text, x + 6, y + boxH / 2 + 0.5);
    ctx.restore();

    _badgeRects.set(node, { x, y, w: boxW, h: boxH, ev });
}

function attachCanvasPointerHook() {
    const el = app.canvas?.canvas;
    if (!el || _hookedCanvasEl === el) return;
    _hookedCanvasEl = el;
    // Capture-phase pointerdown fires BEFORE LiteGraph's bound processMouseDown so clicking the badge
    // opens the popover instead of collapsing or dragging the node.
    el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || window.LiteGraph?.vueNodesMode) return;
        const c = app.canvas;
        const g = c?.graph;
        if (!c || !g) return;
        // R7: compute graph coords live from getBoundingClientRect() + ds so the very first click
        // after entering a subgraph on a fresh page never reads a stale convertEventToCanvasOffset cache.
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
            if (!pos) return;
            [gx, gy] = pos;
        } else {
            return;
        }
        for (const n of g._nodes || []) {
            const rect = _badgeRects.get(n);
            if (!rect) continue;
            const lx = gx - n.pos[0], ly = gy - n.pos[1];
            if (lx >= rect.x && lx <= rect.x + rect.w && ly >= rect.y && ly <= rect.y + rect.h) {
                e.stopPropagation();
                e.preventDefault();
                openPopover(rect.ev, n, e.clientX, e.clientY);
                return;
            }
        }
    }, true);
}

function scheduleNodes20Sync() {
    syncAllNodes20Badges();
    requestAnimationFrame(() => syncAllNodes20Badges());
    setTimeout(() => syncAllNodes20Badges(), 140);
    setTimeout(() => syncAllNodes20Badges(), 420);
}

let _initialConfigureDone = false;
let _lastActiveGraph = null;

function patchLiteGraphDraw() {
    const rt = getRuntime();
    if (window.LGraphCanvas?.prototype) {
        rt.safePatch(
            window.LGraphCanvas.prototype,
            "drawNode",
            (orig) => function (node, ctx) {
                const r = orig.apply(this, arguments);
                try { drawLiteGraphBadge(node, ctx); } catch (_e) { /* never break canvas */ }
                return r;
            },
            { id: "precision.drawNode" },
        );
        // Re-sync Nodes 2.0 badges after subgraph enter/exit (setGraph) once Vue finishes mounting
        rt.safePatch(
            window.LGraphCanvas.prototype,
            "setGraph",
            (orig) => function () {
                const r = orig.apply(this, arguments);
                _lastActiveGraph = app.canvas?.graph || app.graph || null;
                closePopover();
                scheduleNodes20Sync();
                return r;
            },
            { id: "precision.setGraph" },
        );
    }
    attachCanvasPointerHook();
    if (typeof rt.onGraphChange === "function") {
        rt.onGraphChange(() => {
            attachCanvasPointerHook();
            const cur = app.canvas?.graph || app.graph || null;
            // R7: rt.onGraphChange fires on debounced pointer/mutation ticks too (~250ms after
            // entering a subgraph). Only dismiss the popover when the active graph actually changed.
            if (cur !== _lastActiveGraph) {
                _lastActiveGraph = cur;
                closePopover();
            }
            scheduleNodes20Sync();
        });
    }
    // Re-sync Nodes 2.0 badges when switching between Classic and Nodes 2.0 renderers
    try {
        const vueSetting = app.extensionManager?.setting?.settings?.["Comfy.VueNodes.Enabled"];
        if (vueSetting && !vueSetting.__c2cPgVueHooked) {
            vueSetting.__c2cPgVueHooked = true;
            const prev = vueSetting.onChange;
            vueSetting.onChange = function () {
                const r = prev?.apply(this, arguments);
                scheduleNodes20Sync();
                return r;
            };
        }
    } catch (_e) { /* ignore */ }
    if (window.LGraph?.prototype) {
        rt.safePatch(
            window.LGraph.prototype,
            "configure",
            (orig) => function () {
                if (this === app.graph) clearRecords(this);
                const r = orig.apply(this, arguments);
                // Only hydrate /last on the initial page-reload configure; switching to another
                // workflow later must NOT re-show stale badges from a previous workflow's /last.
                if (this === app.graph) {
                    if (!_initialConfigureDone) {
                        _initialConfigureDone = true;
                        setTimeout(() => { hydrateFromLast(); scheduleNodes20Sync(); }, 150);
                    } else {
                        scheduleNodes20Sync();
                    }
                }
                return r;
            },
            { id: "precision.graphConfigure" },
        );
    }
}

// ── Backend Config Sync & /last Hydration ────────────────────────────────────────────────────

async function fetchConfig() {
    try {
        const r = await api.fetchApi("/c2c/precision/config");
        if (!r.ok) return;
        await applyConfigSnapshot(await r.json(), true);
    } catch (_e) { /* server may be older */ }
}

async function applyConfigSnapshot(data, mirrorToSettings = false) {
    if (!data || typeof data !== "object") return;
    _cfg = { ..._cfg, ...data };
    applySettingLocks();
    if (mirrorToSettings) {
        _syncingFromServer = true;
        try {
            for (const [id, field] of Object.entries(CONFIG_FIELD_BY_SETTING)) {
                if (field in data && getSetting(id) !== data[field]) {
                    await setSetting(id, data[field]);
                }
            }
        } finally {
            _syncingFromServer = false;
        }
    }
}

function applySettingLocks() {
    const locked = new Set(Array.isArray(_cfg.env_locked) ? _cfg.env_locked : []);
    const settingsObj = app.extensionManager?.setting?.settings;
    if (!settingsObj) return;
    for (const id of Object.keys(CONFIG_FIELD_BY_SETTING)) {
        const def = settingsObj[id];
        if (!def) continue;
        const isEnvLocked = locked.has(id);
        const lanczosBlocked = (id === "c2c.precision.lanczosFloat") && !_cfg.lanczosFloatAvailable;
        const repairLvlBlocked = (id === "c2c.precision.repairLevel") && !_cfg.repairAvailable;
        def.attrs = { ...(def.attrs || {}), disabled: isEnvLocked || lanczosBlocked || repairLvlBlocked };
        if (isEnvLocked) def.tooltip = "Set by environment variable";
        else if (lanczosBlocked && _cfg.lanczosFloatReason) def.tooltip = _cfg.lanczosFloatReason;
        else if (repairLvlBlocked && _cfg.repairReason) def.tooltip = _cfg.repairReason;
        // Drop "repair" option from c2c.precision.mode while !repairAvailable
        if (id === "c2c.precision.mode" && Array.isArray(def.options)) {
            def.options = _cfg.repairAvailable ? ["off", "detect", "repair"] : ["off", "detect"];
        }
    }
}

async function pushConfigChange(settingId, value) {
    if (_syncingFromServer) return;
    const field = CONFIG_FIELD_BY_SETTING[settingId];
    if (!field) return; // c2c.precision.badges is front-end only — NEVER POST
    const prevVal = _cfg[field];
    if (Array.isArray(_cfg.env_locked) && _cfg.env_locked.includes(settingId)) {
        toast("warn", "Precision Guard", `${settingId} is set by environment variable.`);
        if (prevVal !== undefined) {
            _syncingFromServer = true;
            try { await setSetting(settingId, prevVal); } finally { _syncingFromServer = false; }
        }
        return;
    }
    try {
        const r = await api.fetchApi("/c2c/precision/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ [field]: value }),
        });
        if (r.ok) {
            await applyConfigSnapshot(await r.json(), false);
        } else {
            const err = await r.json().catch(() => ({}));
            if (r.status === 403) {
                toast("warn", "Precision Guard", "Precision Guard settings can only be changed from a local browser.");
            } else if (r.status === 409) {
                toast("warn", "Precision Guard", `Locked by environment variable (${field}).`);
            } else if (r.status === 400) {
                toast("warn", "Precision Guard", err.error || `Invalid value for ${field}.`);
            }
            // Revert setting back to server truth on 400/403/409
            if (prevVal !== undefined) {
                _syncingFromServer = true;
                try { await setSetting(settingId, prevVal); } finally { _syncingFromServer = false; }
            }
        }
    } catch (_e) { /* offline */ }
}

function handleSettingChange(id, newVal, oldVal) {
    if (id === "c2c.precision.badges") {
        _badgesPref = String(newVal || "warnings");
        app.graph?.setDirtyCanvas?.(true, true);
        syncAllNodes20Badges();
    } else if (newVal !== oldVal && !_syncingFromServer) {
        pushConfigChange(id, newVal);
    }
}

function hookSettingsChanges() {
    const settingsObj = app.extensionManager?.setting?.settings;
    if (!settingsObj) return;
    const allIds = [...Object.keys(CONFIG_FIELD_BY_SETTING), "c2c.precision.badges"];
    for (const id of allIds) {
        const def = settingsObj[id];
        if (!def || def.__c2cPgHooked || typeof def.onChange === "function") continue;
        def.__c2cPgHooked = true;
        const prev = def.onChange;
        def.onChange = function (newVal, oldVal) {
            const r = prev?.apply(this, arguments);
            handleSettingChange(id, newVal, oldVal);
            return r;
        };
    }
}

async function hydrateFromLast() {
    try {
        const wfId = app.graph?.id;
        const qs = (typeof wfId === "string" && wfId && wfId.length <= 128)
            ? `?workflow_id=${encodeURIComponent(wfId)}`
            : "";
        const r = await api.fetchApi(`/c2c/precision/last${qs}`);
        if (!r.ok) return; // 404 before first run / different workflow, or 403 remote — ignore cleanly
        const data = await r.json();
        if (!data || data.last === null) return; // Contract v1.3.2: 200 {"last": null} means no run yet
        if (wfId && data?.workflow_id && String(data.workflow_id) !== String(wfId)) return;
        for (const rec of data?.records || []) recordEvent(rec, app.graph);
        app.graph?.setDirtyCanvas?.(true, true);
        syncAllNodes20Badges();
    } catch (_e) { /* ignore */ }
}

// ── Extension Registration (including native getNodeMenuItems hook) ──────────────────────────

// Register API listeners eagerly at module evaluation (before WebSocket boot events) so ComfyUI's
// api.js never logs "Unknown message type c2c.precision.config" during early startup (L9.02).
let _wsListenersBound = false;
function bindWsListenersOnce() {
    if (_wsListenersBound) return;
    _wsListenersBound = true;
    try {
        api.addEventListener("c2c.precision.node", (e) => {
            const ev = e?.detail;
            const dispKey = recordEvent(ev);
            if (!dispKey) return;
            if (ev?.late && _popover) closePopover();
            app.graph?.setDirtyCanvas?.(true, true);
            syncSingleNode20Badge(dispKey);
        });
        api.addEventListener("c2c.precision.summary", () => {
            app.graph?.setDirtyCanvas?.(true, true);
            syncAllNodes20Badges();
        });
        api.addEventListener("c2c.precision.config", (e) => {
            if (e?.detail) void applyConfigSnapshot(e.detail, true);
        });
    } catch (_e) { /* api may not be ready in unit-test shims */ }
}
bindWsListenersOnce();

app.registerExtension({
    name: "C2C.PrecisionGuard",

    settings: [
        {
            id: "c2c.precision.mode",
            name: "Precision guard",
            type: "combo",
            defaultValue: "off",
            options: ["off", "detect", "repair"],
            category: ["C2C", "Colour management", "Precision guard"],
            tooltip: "Checks every node with an image input and output for lost precision (8-bit snapping, clipped HDR) and badges it. off: no checks. detect: check only, never changes a pixel. repair (experimental): also re-runs listed nodes to recover lost bits, checked against the plain result. C2C_PRECISION=0 removes the guard entirely.",
            onChange: (v, prev) => handleSettingChange("c2c.precision.mode", v, prev),
        },
        {
            id: "c2c.precision.universal",
            name: "Precision guard: universal 16-bit repair (all packs)",
            type: "boolean",
            defaultValue: true,
            category: ["C2C", "Colour management", "Precision guard: universal 16-bit repair"],
            tooltip: "When mode is repair, automatically qualifies and repairs any deterministic node from any pack that snaps deep 16-bit/HDR images to 8 bits (skips output/save/preview/API/slow >1s/side-effect nodes; C2C_PRECISION_UNIVERSAL=0 disables).",
            onChange: (v, prev) => handleSettingChange("c2c.precision.universal", v, prev),
        },
        {
            id: "c2c.precision.repairLevel",
            name: "Precision guard: repair quality (slower = more bits)",
            type: "combo",
            defaultValue: "balanced",
            options: ["fast", "balanced", "max"],
            category: ["C2C", "Colour management", "Precision guard: repair quality"],
            tooltip: "How hard repair works (experimental, up to ~9x on GPU): fast = 1 run (bias fix), balanced = 4 runs (~10 bits), max = 16 runs (~11-12 bits).",
            onChange: (v, prev) => handleSettingChange("c2c.precision.repairLevel", v, prev),
        },
        {
            id: "c2c.precision.hdrRescue",
            name: "Precision guard: keep HDR (values above 1) where possible",
            type: "boolean",
            defaultValue: true,
            category: ["C2C", "Colour management", "Precision guard: keep HDR"],
            tooltip: "Lets repair keep values above 1 on nodes that clip HDR (Sharpen, Blend, Batch Uncrop).",
            onChange: (v, prev) => handleSettingChange("c2c.precision.hdrRescue", v, prev),
        },
        {
            id: "c2c.precision.maxCostX",
            name: "Precision guard: max run-time multiplier",
            type: "number",
            defaultValue: 6,
            attrs: { min: 1, max: 32, step: 1 },
            category: ["C2C", "Colour management", "Precision guard: max run-time multiplier"],
            tooltip: "Repair (experimental, up to ~9x on GPU) is skipped when it would make a node slower than this many times (predicted from measured costs).",
            onChange: (v, prev) => handleSettingChange("c2c.precision.maxCostX", v, prev),
        },
        {
            id: "c2c.precision.lanczosFloat",
            name: "Precision guard: float lanczos resize",
            type: "boolean",
            defaultValue: true,
            category: ["C2C", "Colour management", "Precision guard: float lanczos"],
            tooltip: "Replaces core's 8-bit lanczos resize with a 32-bit float one (on by default; C2C_PRECISION_LANCZOS=0 or C2C_PRECISION=0 disables it).",
            onChange: (v, prev) => handleSettingChange("c2c.precision.lanczosFloat", v, prev),
        },
        {
            id: "c2c.precision.ioAdvisor",
            name: "Precision guard: check loaders and savers",
            type: "boolean",
            defaultValue: true,
            category: ["C2C", "Colour management", "Precision guard: check loaders and savers"],
            tooltip: "Flags loaders and savers that read or write fewer bits than the source has.",
            onChange: (v, prev) => handleSettingChange("c2c.precision.ioAdvisor", v, prev),
        },
        {
            id: "c2c.precision.badges",
            name: "Precision guard: badges",
            type: "combo",
            defaultValue: "warnings",
            options: ["off", "warnings", "all"],
            category: ["C2C", "Colour management", "Precision guard: badges"],
            tooltip: "Which precision badges the canvas shows: warnings only (default), all, or none. The check itself always records.",
            onChange: (v, prev) => handleSettingChange("c2c.precision.badges", v, prev),
        },
    ],

    getNodeMenuItems(node) {
        if (!node) return [];
        const cur = node.properties?.c2c_precision || "inherit";
        const inSub = isInsideSubgraph(node);
        const mkOpt = (val, label, disabled = false) => ({
            content: `${cur === val ? "● " : "   "}${label}`,
            disabled,
            callback: disabled ? undefined : () => setNodeOverride(node, val),
        });
        return [
            null,
            {
                content: `Precision: ${cur}${inSub ? " (all subgraph instances)" : ""}`,
                has_submenu: true,
                submenu: {
                    options: [
                        mkOpt("inherit", "Inherit (global setting)"),
                        mkOpt("off", "Off (stop checking this node)"),
                        mkOpt("detect", "Detect only"),
                        mkOpt("repair", _cfg.repairAvailable ? "Repair" : "Repair (unavailable)", !_cfg.repairAvailable),
                    ],
                },
            },
        ];
    },

    async setup() {
        _badgesPref = String(getSetting("c2c.precision.badges", "warnings"));
        bindWsListenersOnce();

        patchLiteGraphDraw();
        hookSettingsChanges();
        await fetchConfig();
        await hydrateFromLast();
        // Re-sync once Vue Nodes 2.0 finishes initial DOM mount
        setTimeout(() => { attachCanvasPointerHook(); syncAllNodes20Badges(); }, 400);
    },
});
