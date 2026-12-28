/**
 * c2c_pack_legend_chip.js — opt-in OmniBar chip showing colour dots for C2C packs present in the current graph.
 * Setting: C2C › Appearance › Pack legend chip in OmniBar (c2c.ui.packLegendChip, default false).
 */
import { app } from "../../scripts/app.js";
import { stripeFor, packKey } from "./_c2c_brand.js";
import { c2cFolder } from "./c2c_widget_cards.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";

const SETTING_ID = "c2c.ui.packLegendChip";
const STYLE_ID = "c2c-pack-legend-css";
const RETRY_MS = 250;
const MAX_RETRIES = 40; // ~10s

const PACK_META = Object.freeze({
    core:                 { name: "CustomNodePacks",      short: "CNP" },
    nukemax:              { name: "NukeMax",              short: "Nuke" },
    ltxenhanced:          { name: "LTX Enhanced",         short: "LTX" },
    minimax:              { name: "MiniMax",              short: "MiniMax" },
    wannodeexperiments:   { name: "WanNodeExperiments",   short: "WNE" },
    wananimatepreprocess: { name: "WanAnimatePreprocess", short: "WanAnim" },
    wananimalpreprocess:  { name: "WanAnimalPreprocess",  short: "WanPet" },
    glm:                  { name: "GLM Image",            short: "GLM" },
    omniscale:            { name: "OmniScale",            short: "Omni" },
    h2vault:              { name: "H2Vault",              short: "H2V" },
    magi:                 { name: "MAGI2",                short: "MAGI" },
});

const CSS = `
.c2c-pack-legend {
    display: inline-flex; align-items: center; flex-wrap: wrap; gap: 6px;
    padding: 3px 8px; border-radius: 999px;
    background: var(--cu-sunken, #0a0b20); border: 1px solid var(--cu-edge, #2e2c61);
    color: var(--cu-ink-soft, #bab7db);
    font: 500 10.5px/1.15 var(--cu-font-ui, system-ui, -apple-system, sans-serif);
    cursor: default; user-select: none;
}
.c2c-pack-legend[hidden] { display: none; }
.c2c-pack-legend__item { display: inline-flex; align-items: center; gap: 4px; cursor: default; }
.c2c-pack-legend__dot { width: 7px; height: 7px; border-radius: 50%; flex: 0 0 auto; }
.c2c-pack-legend[data-mode="icon"] { gap: 4px; padding: 4px 7px; }
.c2c-pack-legend[data-mode="icon"] .c2c-pack-legend__label { display: none; }
`;

let _chipEl = null;
let _unregister = null;
let _retryTimer = null;
let _lastSig = null;

function ensureStyle() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

function getChipElement() {
    if (_chipEl) return _chipEl;
    const el = document.createElement("div");
    el.className = "c2c-pack-legend";
    el.dataset.mode = "full";
    el.setAttribute("role", "group");
    el.setAttribute("aria-label", "C2C packs in graph");
    el.hidden = true;
    return (_chipEl = el);
}

function collectPackCounts() {
    const counts = new Map();
    const reg = globalThis.LiteGraph?.registered_node_types;
    const scan = (list) => {
        if (!Array.isArray(list)) return;
        for (let i = 0; i < list.length; i++) {
            const n = list[i];
            const d = n?.constructor?.nodeData || (reg && n?.type ? reg[n.type]?.nodeData : null);
            const folder = d ? c2cFolder(d) : null;
            if (!folder) continue;
            const key = packKey(folder);
            const rec = counts.get(key);
            if (rec) rec.count++;
            else counts.set(key, { key, color: stripeFor(folder), count: 1 });
        }
    };
    const g = app?.graph;
    scan(g?._nodes);
    const sgs = g?.subgraphs;
    if (sgs && typeof sgs.values === "function") {
        for (const sg of sgs.values()) scan(sg?._nodes);
    }
    return counts;
}

function updateChip() {
    try {
        if (!_chipEl) return;
        const entries = [...collectPackCounts().values()].sort((a, b) => a.key.localeCompare(b.key));
        const sig = entries.map((e) => `${e.key}:${e.count}`).join(",");
        if (sig === _lastSig) return;
        _lastSig = sig;

        _chipEl.replaceChildren();
        if (!entries.length) {
            _chipEl.hidden = true;
            _chipEl.setAttribute("aria-label", "C2C packs in graph: none");
            return;
        }
        const parts = [];
        for (const e of entries) {
            const meta = PACK_META[e.key] || { name: e.key, short: e.key };
            parts.push(`${meta.name} (${e.count})`);
            const item = document.createElement("span");
            item.className = "c2c-pack-legend__item";
            item.title = `${meta.name}: ${e.count} ${e.count === 1 ? "node" : "nodes"}`;
            const dot = document.createElement("span");
            dot.className = "c2c-pack-legend__dot";
            dot.style.backgroundColor = e.color;
            const label = document.createElement("span");
            label.className = "c2c-pack-legend__label";
            label.textContent = meta.short;
            item.append(dot, label);
            _chipEl.appendChild(item);
        }
        _chipEl.hidden = false;
        _chipEl.setAttribute("aria-label", `C2C packs in graph: ${parts.join(", ")}`);
    } catch (err) { __c2cReport("c2c_pack_legend_chip:update", err); }
}

function onMode(mode) {
    try { if (_chipEl) _chipEl.dataset.mode = mode === "icon" ? "icon" : "full"; }
    catch (err) { __c2cReport("c2c_pack_legend_chip:onMode", err); }
}

function tryRegister() {
    try {
        const reg = window.C2COmniBar?.register;
        if (typeof reg !== "function") return false;
        ensureStyle();
        _unregister = reg({
            section: "stats",
            id: "pack-legend",
            order: 900,
            element: getChipElement(),
            update: updateChip,
            onMode,
        });
        updateChip();
        return true;
    } catch (err) {
        __c2cReport("c2c_pack_legend_chip:register", err);
        return true;
    }
}

function mount() {
    try {
        if (_unregister || _retryTimer) return;
        if (tryRegister()) return;
        let tries = 0;
        // c2c-allow-interval: boot wait for C2COmniBar
        _retryTimer = setInterval(() => {
            if (tryRegister() || ++tries >= MAX_RETRIES) {
                clearInterval(_retryTimer);
                _retryTimer = null;
            }
        }, RETRY_MS);
    } catch (err) { __c2cReport("c2c_pack_legend_chip:mount", err); }
}

function unmount() {
    try {
        if (_retryTimer) { clearInterval(_retryTimer); _retryTimer = null; }
        if (typeof _unregister === "function") _unregister();
        _unregister = null;
        _lastSig = null;
    } catch (err) { __c2cReport("c2c_pack_legend_chip:unmount", err); }
}

try {
    app.registerExtension({
        name: "C2C.PackLegendChip",
        settings: [{
            id: SETTING_ID,
            name: "C2C › Appearance › Pack legend chip in OmniBar",
            category: ["C2C", "Appearance", SETTING_ID],
            tooltip: "Show a compact colour-dot legend in the OmniBar Stats section for each C2C pack present in the current graph.",
            type: "boolean",
            defaultValue: false,
            onChange: (v) => { if (v === true) mount(); else unmount(); },
        }],
        setup() {
            try {
                if (app?.ui?.settings?.getSettingValue?.(SETTING_ID) === true) mount();
            } catch (err) { __c2cReport("c2c_pack_legend_chip:setup", err); }
        },
    });
} catch (err) { __c2cReport("c2c_pack_legend_chip:init", err); }
