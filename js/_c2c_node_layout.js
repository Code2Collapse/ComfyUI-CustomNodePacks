/**
 * A28 (ORDERS 29) node layout engine: Python declares which inputs show when, this one module applies it to every node
 * that declares it, in classic LiteGraph AND Nodes 2.0, also inside subgraphs. Contract: docs/audit/A28/README.md.
 *
 * Option keys on an input spec (V1 options dict / V3 extra_dict; core passes them to nodeData.input untouched):
 *   c2c_section          "Tracking"                  the input lives in a collapsible section, closed by default
 *   c2c_group            "Advanced"                  with c2c_section: the sections sit behind ONE button, "Advanced (n)"
 *                                                    plus ", k changed" when k of those n values are not the default
 *   c2c_show_if          {"face_finder": ["yunet"]}  shown only while EVERY listed widget matches its condition: a
 *                                                    list (one of), {"not": [...]}, {"gt"|"gte"|"lt"|"lte": n},
 *                                                    {"truthy": true|false} (js/_c2c_layout_rules.js matchValue)
 *   c2c_show_if_any      [{...}, {...}]              shown while ANY group (each an AND like c2c_show_if) matches
 *   c2c_hide_if_linked   ["face_mask"]               hidden while any listed input socket is connected
 *   c2c_show_if_linked   ["control_image"]           shown only while ANY listed input socket is connected
 *   c2c_hidden           true                        never shown (LEGACY / INTERNAL / DEAD), still saved and sent
 *   c2c_show_if_status   "model_missing"             shown only while GET /c2c/node_status?type=<type> says so;
 *                                                    a type without a status provider (404) never matches, an
 *                                                    unreachable / failing route shows the control (honest default)
 *
 * Visibility never changes execution: a hidden widget keeps its value, is saved and goes into the prompt. A widget
 * whose OWN socket is linked is never hidden (a wire nobody can see or undo).
 *
 * Hide = no space. Classic: `widget.hidden` (fe 1.53.10 LGraphNode.isWidgetVisible / getLayoutWidgets / computeSize
 * skip it) via the shared setWidgetVisible, which also hides a DOM widget's element. Nodes 2.0: `widget.hidden` is
 * `options.hidden` in the reactive widget store (BaseWidget.hidden -> _state.options.hidden), which
 * processedWidgetRenderModel.isWidgetVisible reads, so the row disappears; vueSyncNodeWidgets nudges the row rebuild.
 * Resize after every change: classic setSize([max(user width, computed min), computeSize()[1]]); Nodes 2.0
 * vueFitNodeHeight (the content height; Nodes 2.0 grows a node by itself but never shrinks it). No fixed heights.
 *
 * Sections, both renderers: a "More" bar (one non-serialised DOM widget, appended LAST so saved widget positions
 * never shift - fe 1.53 restores widgets_values by position) with one chip per section that holds a control the rules
 * currently show. Open sections per node in node.properties.c2c_sections_open (saved with the workflow). Inputs in our
 * sections must not carry core's "advanced" flag (Nodes 2.0 would fold them twice): a node type that combines the two
 * is the older pattern owned by js/c2c_mode_widgets.js / js/mask_visibility.js / js/motion_mask_tracker.js, and this
 * engine leaves it alone. Another per-node visibility owner can opt a type out:
 * globalThis.__c2cVisibilityOwners.add(type) - one visibility owner per node.
 *
 * Settings honoured: C2C > Canvas > Control sections (off = every section open, no bar) and core's
 * Comfy.Node.AlwaysShowAdvancedWidgets (on = every section open).
 *
 * API: relayoutNode(node) (re-evaluate + resize now), layoutRules(type), widgetShown(node, name).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./_widget_visibility.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { parseInputRule, ruleAllows, watchedBy } from "./_c2c_layout_rules.js";

const OWNER = "CNP";
const OTHER_ENGINE = "MiniMaxH3.NodeLayout";       // the same engine in the other pack

const ENGINE_VERSION = 6;          // raise it in BOTH packs when the engine changes
const BAR = "_c2c_layout_sections";
const PROP = "c2c_sections_open";
const SETTING = "c2c.sections.enabled";
const BAR_MARGIN = 4;
const CHIP_FONT = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
const CHIP_H = 22;                 // matches .c2c-section-chip (10px/1.3 + padding 2+2 + border 1+1 + slack)
const GAP = 4;
const PAD_Y = 5, PAD_X = 6;        // matches .c2c-sections-bar (padding: 4px 6px + border 1px)

const NOTICE_WIDGET = "_c2c_exec_notice";
const NOTICE_MARGIN = 4;
const NOTICE_SKIP_OWN_AIR = new Set(["MiniMaxH3_SubjectUncrop"]);

const RULES = new Map();           // node type -> { rules: Map(name -> rule), watch: Set, status: bool, group } | null
const LIVE = new Set();            // managed nodes currently in a graph (event-driven refresh only, never polled)
const NOTICE_LIVE = new Set();     // nodes currently showing an amber execution notice
const STATUS = new Map();          // node type -> { state: "pending" | "ok" | "failed", data }

globalThis.__c2cVisibilityOwners = globalThis.__c2cVisibilityOwners || new Set();

// ── spec ─────────────────────────────────────────────────────────────────────────────────────────────────────────

function parseRules(nodeData) {
    const input = nodeData?.input || {};
    const rules = new Map();
    let legacy = false;
    let group = null;                                        // one button for all sections of this type, or null
    for (const part of ["required", "optional"]) {
        for (const [name, spec] of Object.entries(input[part] || {})) {
            const o = Array.isArray(spec) && spec[1] && typeof spec[1] === "object" ? spec[1] : null;
            const r = parseInputRule(o);
            if (!r) continue;
            if (r.section && o.advanced) legacy = true;
            if (r.section && o.c2c_group) {
                group ??= String(o.c2c_group);
                r.def = o.default ?? (Array.isArray(spec[0]) ? spec[0][0] : undefined);
            }
            rules.set(name, r);
        }
    }
    if (!rules.size || legacy) return null;
    const watch = new Set();
    let status = false;
    for (const r of rules.values()) {
        for (const k of watchedBy(r)) watch.add(k);
        if (r.showIfStatus) status = true;
    }
    return { rules, watch, status, group };
}

export function layoutRules(type) {
    return RULES.get(type) || null;
}

function managed(node) {
    const spec = RULES.get(node?.type);
    return spec && !globalThis.__c2cVisibilityOwners.has(node.type) ? spec : null;
}

// ── state readers ────────────────────────────────────────────────────────────────────────────────────────────────

function setting(id) {
    try { return app.ui?.settings?.getSettingValue?.(id); } catch (_e) { return undefined; }
}

function sectionsOn() {
    return setting(SETTING) !== false && setting("Comfy.Node.AlwaysShowAdvancedWidgets") !== true;
}

function openSet(node) {
    const v = node.properties?.[PROP];
    return new Set(Array.isArray(v) ? v : []);
}

function widgetValue(node, name) {
    return node.widgets?.find((w) => w.name === name)?.value;
}

function socketLinked(node, name) {
    const i = node.inputs?.find((s) => s.name === name);
    return i != null && i.link != null;
}

function ownSocketLinked(node, w) {
    const i = node.inputs?.find((s) => s.widget?.name === w.name || s.__c2cOrigWidget?.name === w.name);
    return i != null && i.link != null;
}

function statusSays(type, key) {
    const s = STATUS.get(type);
    if (!s || s.state === "pending") return false;           // no flash while the first answer is on its way
    if (s.state === "none") return false;                    // no provider for this type: never matches
    if (s.state === "failed") return true;                   // unknown: show rather than hide a needed control
    return s.data?.[key] === true;
}

/** True when the rules (not the sections) want this input shown. */
function ruled(node, r) {
    return ruleAllows(r, { get: (k) => widgetValue(node, k), linked: (k) => socketLinked(node, k),
                           status: (k) => statusSays(node.type, k) });
}

/** Whether `name` is shown right now (rules + its section). */
export function widgetShown(node, name) {
    const spec = managed(node);
    const r = spec?.rules.get(name);
    if (!r) return true;
    return ruled(node, r) && (!r.section || !sectionsOn() || openSet(node).has(r.section));
}

// ── model status ─────────────────────────────────────────────────────────────────────────────────────────────────

function fetchStatus(type) {
    STATUS.set(type, { state: STATUS.get(type)?.state === "ok" ? "ok" : "pending", data: STATUS.get(type)?.data });
    api.fetchApi(`/c2c/node_status?type=${encodeURIComponent(type)}`)
        .then((r) => (r.status === 404 ? { none: true } : r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
        .then((j) => STATUS.set(type, j?.none ? { state: "none", data: null } : { state: "ok", data: j?.status || {} }))
        .catch(() => STATUS.set(type, { state: "failed", data: null }))
        .finally(() => { for (const n of LIVE) if (n.type === type) schedule(n); });
}

function ensureStatus(type) {
    if (!STATUS.has(type)) fetchStatus(type);
}

function refreshAllStatus() {
    const types = new Set([...LIVE].filter((n) => RULES.get(n.type)?.status).map((n) => n.type));
    for (const t of types) fetchStatus(t);
}

// ── section bar ──────────────────────────────────────────────────────────────────────────────────────────────────

let _measureCtx = null;
function textWidth(s) {
    try {
        _measureCtx = _measureCtx || document.createElement("canvas").getContext("2d");
        _measureCtx.font = CHIP_FONT;
        return _measureCtx.measureText(s).width;
    } catch (_e) { return s.length * 6; }
}

const pausedText = (c) => (c.paused ? " · Seed (paused)" : "");
const chipText = (c) => (c.group
    ? `${c.name} (${c.count})${c.changed ? `, ${c.changed} changed` : ""}${pausedText(c)} ${c.open ? "▾" : "▸"}`
    : `${c.name} ${c.count}${pausedText(c)} ${c.open ? "▾" : "▸"}`);
const grouped = (chips) => chips[0]?.group === true;       // the group button replaces the "More:" label

/** Content height of the bar at a node width: the same flex-wrap the element does, from measured text widths. */
function barHeight(node, width) {
    const chips = node.__c2cLayoutChips || [];
    if (!chips.length) return 0;
    const avail = Math.max(40, width - 2 * BAR_MARGIN - 2 * PAD_X);
    let rows = 1;
    let x = grouped(chips) ? 0 : Math.ceil(textWidth("More:")) + LABEL_PAD + GAP;
    for (const c of chips) {
        const w = Math.ceil(textWidth(chipText(c))) + 20;
        if (x > 0 && x + w > avail) { rows += 1; x = 0; }
        x += w + GAP;
    }
    const est = 2 * PAD_Y + rows * CHIP_H + (rows - 1) * GAP;
    const barEl = node.widgets?.find((x) => x.name === BAR)?.element;
    if (barEl && barEl.isConnected && barEl.clientWidth > 20) {
        // Measure strictly relative to barEl's own top edge via getBoundingClientRect (NEVER ch.offsetTop without
        // position:relative — ch.offsetParent was the outer DOM overlay, causing exponential height growth on tab switch!).
        const br = barEl.getBoundingClientRect();
        const scale = br.width > 0 ? br.width / barEl.clientWidth : 1;
        if (scale > 0.05) {
            let contentBottom = 0;
            for (const ch of barEl.children) {
                const cr = ch.getBoundingClientRect();
                const b = (cr.bottom - br.top) / scale;
                if (Number.isFinite(b) && b > contentBottom) contentBottom = b;
            }
            if (contentBottom > 0) {
                const measured = Math.ceil(contentBottom + PAD_Y + 2);
                if (measured > est && measured <= est + 120) return measured;
            }
        }
    }
    return est;
}

function ensureBar(node) {
    let w = node.widgets?.find((x) => x.name === BAR);
    if (w) return w;
    const root = document.createElement("div");
    root.className = "c2c-sections-bar c2c-layout-sections";
    Object.assign(root.style, { position: "relative", display: "flex", flexWrap: "wrap", gap: `${GAP}px`, alignItems: "center",
        alignContent: "flex-start", padding: `${PAD_Y}px ${PAD_X}px`, boxSizing: "border-box",
        font: CHIP_FONT, lineHeight: "16px", color: "var(--input-text, #ddd)" });
    w = node.addDOMWidget(BAR, "c2c-sections", root, { serialize: false, margin: BAR_MARGIN });
    w.serialize = false;                                     // serialiseWidgetValues checks w.serialize, not options
    w.computeSize = (width) => {
        const W = Math.max(width || 0, node.__c2cLayoutWidth || node.size?.[0] || 0);
        return [W, barHeight(node, W) + 2 * BAR_MARGIN];
    };
    return w;
}

// L9.321 (matrix R1): the label and the chips carry their own C2C ground. On a transparent bar they took core's text
// colour (#222 in the light palette) over the node body core recolours - 2.4:1 / 3.35:1, and no text colour at all
// reaches 4.5:1 on the light palette's classic node body (100,105,202).
const LABEL_PAD = 12;                                        // the label's horizontal padding, counted in barHeight
const LABEL_STYLE = { padding: "1px 6px", borderRadius: "10px", color: "var(--c2c-sub, #bab7db)",
    background: "var(--c2c-bg2, #0c0d23)" };

function drawBar(node, bar) {
    const root = bar.element;
    root.replaceChildren();
    const label = document.createElement("span");
    label.textContent = "More:";
    Object.assign(label.style, LABEL_STYLE);
    if (!grouped(node.__c2cLayoutChips)) root.append(label);
    for (const c of node.__c2cLayoutChips) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "c2c-section-chip";
        chip.dataset.section = c.name;
        chip.textContent = chipText(c);
        chip.title = c.paused ? "Hidden seeds do not change on Queue. Open this group to let it update."
            : c.group ? (c.open ? "Hide all of these controls" : "Show the other controls, by topic")
            : c.open ? `Hide the ${c.name} controls` : `Show the ${c.name} controls (${c.count})`;
        chip.setAttribute("aria-expanded", String(c.open));
        Object.assign(chip.style, { font: "inherit", lineHeight: "16px", cursor: "pointer", borderRadius: "10px",
            padding: "1px 8px", margin: "0", whiteSpace: "nowrap", border: "1px solid var(--c2c-surface2, #3b3a68)",
            color: "var(--c2c-fg, #e8e6f7)",
            background: c.open ? "color-mix(in srgb, var(--c2c-blue, #7ba3f8) 30%, var(--c2c-bg2, #0c0d23))"
                : "var(--c2c-surface0, #1d1e45)" });
        chip.addEventListener("pointerdown", (e) => e.stopPropagation());
        chip.addEventListener("click", (e) => {
            e.stopPropagation();
            toggleSection(node, c.name);
        });
        root.append(chip);
    }
}

export function toggleSection(node, name) {
    if (node) {
        delete node.__c2cSavedH;
        if (node.__c2cSavedHTimer) { clearTimeout(node.__c2cSavedHTimer); delete node.__c2cSavedHTimer; }
    }
    const now = openSet(node);
    const group = managed(node)?.group;
    if (group && name === group && now.size) now.clear();     // closing the group closes its sections
    else if (now.has(name)) now.delete(name); else now.add(name);
    node.properties = node.properties || {};
    node.properties[PROP] = [...now];
    relayoutNode(node);
}

// ── apply ────────────────────────────────────────────────────────────────────────────────────────────────────────

function show(w, want) {
    if (want === (w.__mec_hidden !== true)) return false;
    setWidgetVisible(w, want);
    for (const lw of w.linkedWidgets || []) setWidgetVisible(lw, want);   // a seed's control_after_generate
    return true;
}

function sameValue(a, b) {
    return typeof b === "number" ? Math.abs(Number(a) - b) < 1e-9 : a === b;
}

/** Re-evaluate every declared input of `node` and resize it. */
export function relayoutNode(node) {
    const spec = managed(node);
    if (!spec || !node.widgets) return;
    let beforeMin;
    if (!vueNodesActive() && typeof node.__c2cLayoutMinH === "number") {
        try {
            const w0 = node.size?.[0] || 0;
            node.__c2cLayoutWidth = w0 || undefined;
            beforeMin = node.computeSize()[1];
        } finally {
            node.__c2cLayoutWidth = undefined;
        }
    }
    if (spec.status) ensureStatus(node.type);
    const sectionsActive = sectionsOn();
    const open = openSet(node);
    const counts = new Map();
    const paused = new Set();                                // sections that hide a seed set to change (_c2c_hidden_seed.js)
    const pauses = globalThis.__c2cHiddenSeedExt === true;   // only said while that module runs on this page
    let changed = false, edited = 0;
    for (const w of node.widgets) {
        const r = spec.rules.get(w.name);
        if (!r) continue;
        let want = ruled(node, r);
        w.__c2cUnused = !want;                               // read by _c2c_hidden_seed.js
        if (want && r.section && sectionsActive) {
            counts.set(r.section, (counts.get(r.section) || 0) + 1);
            if (spec.group && r.def !== undefined && !sameValue(w.value, r.def)) edited += 1;
            want = open.has(r.section);
            const ctl = w.linkedWidgets?.find((x) => x.name === "control_after_generate");
            if (pauses && !want && ctl && ctl.value !== "fixed" && !ownSocketLinked(node, w)) paused.add(r.section);
        }
        if (ownSocketLinked(node, w)) want = true;
        changed = show(w, want) || changed;
    }
    let chips = [...counts].map(([name, count]) => ({ name, count, open: open.has(name), paused: paused.has(name) }));
    if (spec.group && chips.length) {
        // An open section keeps the group open, so a graph saved with the older section bar looks as it was left.
        const all = { name: spec.group, count: chips.reduce((n, c) => n + c.count, 0), changed: edited,
                      open: open.size > 0, group: true };
        all.paused = !all.open && paused.size > 0;           // open: the section that hides the seed says it
        chips = all.open ? [all, ...chips] : [all];
    }
    const sig = JSON.stringify(chips);
    // L9.456: a node with sectioned inputs always carries the (possibly hidden) bar. It used to exist only once a
    // chip had been shown, so a node saved in a mode with no chips came back WITHOUT it, and _c2c_brand's fit
    // (title width for nodes with no DOM widget) widened it on every reload (Mask Track in a subgraph: +34 px).
    const sectioned = sectionsActive && [...spec.rules.values()].some((r) => r.section);
    if (chips.length || sectioned || node.widgets.some((x) => x.name === BAR)) {
        const bar = ensureBar(node);
        if (sig !== node.__c2cLayoutSig) {
            node.__c2cLayoutChips = chips;
            node.__c2cLayoutSig = sig;
            drawBar(node, bar);
            changed = true;
        }
        changed = show(bar, chips.length > 0) || changed;
    }
    if (changed || !node.__c2cLayoutFitted) {
        // Flush any mounted widget card synchronously BEFORE fit() reads node.computeSize(),
        // so rows toggled by c2c_show_if are counted in card.state.height immediately (L9.556 / A28).
        if (node.__c2cCard && !node.__c2cCard.disposed) {
            try { node.__c2cCard.refresh?.(); } catch (_e) { /* cosmetic */ }
        }
        if (typeof node.__c2cOnRelayout === "function") {
            try { node.__c2cOnRelayout(); } catch (_e) { /* cosmetic */ }
        }
        fit(node, beforeMin);
    }
}

function fit(node, beforeMin) {
    node.__c2cLayoutFitted = true;
    if (vueNodesActive()) {
        vueSyncNodeWidgets(node);
        vueFitNodeHeight(node);
        return;
    }
    try {
        const curW = node.size?.[0] || 0;
        const curH = node.size?.[1] || 0;
        const min = node.computeSize();
        const width = Math.max(curW, min[0]);
        node.__c2cLayoutWidth = width;
        const minH = node.computeSize()[1];
        let h;
        if (typeof node.__c2cLayoutMinH === "number") {
            const refMin = typeof beforeMin === "number" ? beforeMin : node.__c2cLayoutMinH;
            const extra = Math.max(0, curH - refMin);
            h = minH + extra;
        } else if (node.__c2cLayoutConfigured) {
            h = Math.max(curH, minH);
        } else {
            h = minH;
        }
        node.__c2cLayoutMinH = minH;
        node.setSize([width, h]);
    } finally {
        node.__c2cLayoutWidth = undefined;
    }
    node.setDirtyCanvas?.(true, true);
}

function schedule(node) {
    if (!node || node.__c2cLayoutPending) return;
    node.__c2cLayoutPending = true;
    queueMicrotask(() => {
        node.__c2cLayoutPending = false;
        try { if (node.graph) relayoutNode(node); } catch (err) { __c2cReport("_c2c_node_layout", err); }
    });
}

function hookWidgets(node, spec) {
    for (const w of node.widgets || []) {
        const counted = spec.group && spec.rules.get(w.name)?.section;     // "k changed" follows an edit
        if (!(counted || spec.watch.has(w.name)) || w.__c2cLayoutHooked) continue;
        w.__c2cLayoutHooked = true;
        const cb = w.callback;
        w.callback = function (...a) {
            const r = cb?.apply(this, a);
            schedule(node);
            return r;
        };
    }
}

function attach(node) {
    const spec = managed(node);
    if (!spec) return;
    // L9.01 bug-zero leak: onNodeCreated defers attach to a microtask; a node removed before it runs (paste then
    // undo, a script that adds and removes) was put into LIVE after its onRemoved and kept forever (Mask Track
    // ~185 KB per node, measured). A node without a graph is not live; onAdded attaches it if it comes back.
    if (!node.graph) return;
    LIVE.add(node);
    hookWidgets(node, spec);
    schedule(node);
}

/**
 * CNP and the MiniMax Suite both ship this engine and the first one loaded runs the page. An older copy (no version, or
 * a lower one) lacks newer features such as the Advanced button, so a newer copy that loads second replaces it: the
 * browser evaluates every module before ComfyUI calls the first hook, and ComfyUI reads the hooks at call time, so
 * taking them off the older extension leaves exactly one engine. Not found (ComfyUI holds it back): stand down.
 */
function replaceOlderEngine() {
    if (!globalThis.__c2cNodeLayoutExt || (globalThis.__c2cNodeLayoutVersion || 1) >= ENGINE_VERSION) return;
    try {
        const old = app.extensions?.find?.((e) => e?.name === OTHER_ENGINE);
        if (!old) return;
        delete old.beforeRegisterNodeDef;
        delete old.setup;
        if (!old.beforeRegisterNodeDef) globalThis.__c2cNodeLayoutExt = false;
    } catch (err) { __c2cReport("_c2c_node_layout", err); }
}

function isNoticeNode(nodeData) {
    const name = String(nodeData?.name || "");
    const cat = String(nodeData?.category || "");
    if (/^(?:MiniMaxH3_|NG|C2C|VFX|Olm)/.test(name) || name.endsWith("C2C")) return true;
    return /^(?:MiniMax H3|C2C|Code2Collapse)/.test(cat);
}

function extractExecNotices(output, nodeType) {
    const chunks = [];
    for (const src of [output?.text, output?.ui?.text, output?.report]) {
        if (Array.isArray(src)) {
            for (const s of src) if (typeof s === "string" && s.trim()) chunks.push(s);
        } else if (typeof src === "string" && src.trim()) {
            chunks.push(src);
        }
    }
    if (!chunks.length) return [];
    const seen = new Set();
    const out = [];
    const skipOwnAir = NOTICE_SKIP_OWN_AIR.has(nodeType);
    for (const chunk of chunks) {
        for (const rawLine of chunk.split(/\r?\n/)) {
            const line = rawLine.trim();
            if (!line || /\breference only,\s*not applied\b/i.test(line)) continue;
            const matched =
                /^[^:\n]+:\s*(?:not applied|refused)\b/i.test(line) ||
                /\bframes\s+\d+-\d+:\s*(?:not applied|refused)\b/i.test(line) ||
                /\b(?:not applied|refused)\s*[-–—:]/i.test(line) ||
                /^WARNING\b[:\s-]/i.test(line);
            if (!matched) continue;
            if (skipOwnAir && /^(?:plate air|haze match|haze floor|motion blur):\s*not applied\b/i.test(line)) continue;
            if (!seen.has(line)) {
                seen.add(line);
                out.push(line);
            }
        }
    }
    return out;
}

function updateExecNotice(node, lines) {
    if (!node) return;
    let w = node.widgets?.find((x) => x.name === NOTICE_WIDGET);
    if (!lines || !lines.length) {
        NOTICE_LIVE.delete(node);
        if (!w) return;
        setWidgetVisible(node, w, false);
        if (w.element) {
            w.element.textContent = "";
            w.element.title = "";
        }
        if (managed(node)) {
            schedule(node);
        } else if (vueNodesActive()) {
            vueSyncNodeWidgets(node);
            vueFitNodeHeight(node);
        } else if (node.size && typeof node.computeSize === "function") {
            node.setSize?.([node.size[0], node.computeSize()[1]]);
            node.setDirtyCanvas?.(true, true);
        }
        return;
    }

    if (!w) {
        const root = document.createElement("div");
        root.className = "c2c-exec-notice";
        Object.assign(root.style, {
            boxSizing: "border-box",
            padding: "3px 7px",
            borderRadius: "4px",
            borderLeft: "2px solid var(--cu-warn, rgb(245, 194, 107))",
            background: "color-mix(in srgb, var(--cu-warn, rgb(245, 194, 107)) 12%, var(--cu-panel, rgb(24, 24, 34)))",
            color: "var(--cu-warn, rgb(245, 194, 107))",
            font: "500 11px/1.3 var(--cu-font-ui, system-ui, sans-serif)",
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
        });
        w = node.addDOMWidget(NOTICE_WIDGET, "c2c-notice", root, { serialize: false, margin: NOTICE_MARGIN });
        w.serialize = false;
        w.computeSize = (width) => [Math.max(width || 0, node.size?.[0] || 0), w.hidden ? 0 : 24 + 2 * NOTICE_MARGIN];
    }

    w.element.textContent = lines.length === 1 ? `⚠ ${lines[0]}` : `⚠ ${lines[0]} (+${lines.length - 1} more)`;
    w.element.title = lines.join("\n");
    setWidgetVisible(node, w, true);
    NOTICE_LIVE.add(node);

    if (managed(node)) {
        schedule(node);
    } else if (vueNodesActive()) {
        vueSyncNodeWidgets(node);
        vueFitNodeHeight(node);
    } else if (node.size && typeof node.computeSize === "function") {
        node.setSize?.([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
        node.setDirtyCanvas?.(true, true);
    }
}

replaceOlderEngine();
if (!globalThis.__c2cNodeLayoutExt) {
    globalThis.__c2cNodeLayoutExt = true;
    globalThis.__c2cNodeLayoutVersion = ENGINE_VERSION;
    globalThis.__c2cNodeLayoutOwner = OWNER;
    app.registerExtension({
        name: "C2C.NodeLayout",
        beforeRegisterNodeDef(nodeType, nodeData) {
            const spec = parseRules(nodeData);
            RULES.set(nodeData?.name, spec);
            const wantNotice = Boolean(spec) || isNoticeNode(nodeData);
            if (!wantNotice) return;
            const proto = nodeType.prototype;
            const wrap = (key, after) => {
                const orig = proto[key];
                proto[key] = function (...a) {
                    const r = orig?.apply(this, a);
                    try { after.call(this, ...a); } catch (err) { __c2cReport("_c2c_node_layout", err); }
                    return r;
                };
            };
            wrap("onExecuted", function (output) { updateExecNotice(this, extractExecNotices(output, this.type)); });
            wrap("onRemoved", function () { LIVE.delete(this); NOTICE_LIVE.delete(this); });
            if (!spec) return;
            wrap("onNodeCreated", function () { queueMicrotask(() => attach(this)); });
            wrap("onConfigure", function (info) {
                // the widget card mounts AFTER onConfigure, so its own hook never sees the saved height: keep it on the node
                const savedH = Number(info?.size?.[1]);
                if (savedH > 0) {
                    this.__c2cSavedH = savedH;
                    clearTimeout(this.__c2cSavedHTimer);
                    this.__c2cSavedHTimer = setTimeout(() => { delete this.__c2cSavedH; delete this.__c2cSavedHTimer; }, 2500);
                }
                this.__c2cLayoutConfigured = true;
                this.__c2cLayoutMinH = undefined;
                attach(this);
            });            // values are restored before onConfigure
            wrap("onAfterGraphConfigured", function () { attach(this); });
            wrap("onAdded", function () { attach(this); });                  // paste, convert to subgraph, undo
            wrap("onConnectionsChange", function () { if (managed(this)) schedule(this); });
            wrap("onResize", function () {
                // a width drag can re-wrap the bar: follow it once the drag frame is done (classic only)
                if (vueNodesActive() || !this.__c2cLayoutChips?.length) return;
                const bar = this.widgets?.find((x) => x.name === BAR);
                if (!bar || bar.hidden) return;
                const h = barHeight(this, this.size[0]);
                if (h === this.__c2cLayoutBarH) return;
                this.__c2cLayoutBarH = h;
                requestAnimationFrame(() => { this.__c2cLayoutFitted = false; schedule(this); });
            });
        },
        setup() {
            // a model download (or a missing-model error) changes what c2c_show_if_status shows
            api.addEventListener("execution_success", refreshAllStatus);
            api.addEventListener("execution_error", refreshAllStatus);
            api.addEventListener("execution_start", () => {
                for (const n of NOTICE_LIVE) {
                    if (!n.graph) { NOTICE_LIVE.delete(n); continue; }
                    updateExecNotice(n, []);
                }
                NOTICE_LIVE.clear();
            });
            // entering / leaving a subgraph mounts that graph's nodes (Nodes 2.0 re-measures them)
            const canvasEl = app.canvas?.canvas;
            canvasEl?.addEventListener?.("litegraph:set-graph", (e) => {
                const g = e?.detail?.newGraph;
                for (const n of LIVE) {
                    if (!n.graph) { LIVE.delete(n); continue; }
                    if (n.graph === g) { n.__c2cLayoutFitted = false; schedule(n); }
                }
            });
        },
    });
}
