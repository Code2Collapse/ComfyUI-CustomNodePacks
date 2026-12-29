/**
 * c2c_maskops_slots.js — L7.154 MaskOpsMEC I/O slot visibility, "+ Input / + Output" pickers,
 * and "Max quality" viewer preset.
 *
 * Reads `c2c_slots` from `/object_info` (`input.required.image[1].c2c_slots`) so the front end
 * never duplicates Python rules. Uses index-safe hiding (`_c2c_slot_visibility.js`).
 */
import { app } from "../../scripts/app.js";
import { computeRuleHidden, installSlotHiding } from "./_c2c_slot_visibility.js";
import { rememberSavedNodeHeight, vueFitNodeHeight, vueNodesActive } from "./_widget_visibility.js";

const NODE_ID = "MaskOpsMEC";
const SETTING_ID = "c2c.maskOps.showAllSockets";
const PIN_PROP = "c2c_pinned_slots";

function showAllEnabled() {
    try { return app.ui?.settings?.getSettingValue?.(SETTING_ID) === true; }
    catch (_e) { return false; }
}

function allMaskOpsNodes() {
    const out = [];
    const walk = (g) => {
        for (const n of g?._nodes || g?.nodes || []) {
            if (n?.comfyClass === NODE_ID || n?.type === NODE_ID) out.push(n);
            if (n?.subgraph) walk(n.subgraph);
        }
        for (const sg of g?.subgraphs?.values?.() || []) walk(sg);
    };
    walk(app.graph);
    walk(app.canvas?.graph);
    return [...new Set(out)];
}

function watchedWidgetNames(spec) {
    const names = new Set();
    const scan = (side) => {
        for (const r of Object.values(side || {})) {
            for (const key of ["auto", "reads"]) {
                for (const alt of r?.[key] || []) {
                    for (const k of Object.keys(alt || {})) names.add(k);
                }
            }
        }
    };
    scan(spec?.inputs);
    scan(spec?.outputs);
    return names;
}

function applyMaxQuality(node) {
    const setW = (name, val) => {
        const w = (node.widgets || []).find((x) => x?.name === name);
        if (!w) return;
        w.value = val;
        w.callback?.(val);
    };
    setW("precision", "fp32");
    setW("band_scale", 4);
    const tileW = (node.widgets || []).find((x) => x?.name === "matte_tile");
    if (tileW) {
        const vals = Array.isArray(tileW.options?.values) ? tileW.options.values : [];
        const best = vals.length ? vals[vals.length - 1] : 1536;
        setW("matte_tile", best);
    }
    node.setDirtyCanvas?.(true, true);
}

function ensurePins(node) {
    node.properties = node.properties || {};
    const p = node.properties[PIN_PROP];
    if (!p || typeof p !== "object") {
        node.properties[PIN_PROP] = { in: [], out: [] };
    } else {
        if (!Array.isArray(p.in)) p.in = [];
        if (!Array.isArray(p.out)) p.out = [];
    }
    return node.properties[PIN_PROP];
}

function openSlotPicker(node, spec, side, anchorEl) {
    if (typeof globalThis.__c2cCloseSlotPop === "function") globalThis.__c2cCloseSlotPop();
    const isIn = side === "in";
    const pop = document.createElement("div");
    pop.className = "c2c-combo-pop";
    pop.style.minWidth = "320px";
    pop.style.maxWidth = "440px";

    const head = document.createElement("div");
    head.className = "c2c-combo-pop__head";
    const search = document.createElement("input");
    search.type = "text";
    search.className = "c2c-combo-pop__search";
    search.placeholder = isIn ? "Filter input sockets…" : "Filter output sockets…";
    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "c2c-combo-pop__clear";
    resetBtn.textContent = "Reset pins";
    resetBtn.title = "Unpin optional sockets";
    head.append(search, resetBtn);

    const list = document.createElement("div");
    list.className = "c2c-combo-pop__list";
    pop.append(head, list);

    const renderList = () => {
        const res = computeRuleHidden(node, spec, { showAll: showAllEnabled() });
        const items = isIn ? res.itemsIn : res.itemsOut;
        const q = search.value.trim().toLowerCase();
        list.replaceChildren();
        const groups = new Map();
        for (const it of items) {
            if (q && !it.name.toLowerCase().includes(q) && !it.group.toLowerCase().includes(q)) continue;
            if (!groups.has(it.group)) groups.set(it.group, []);
            groups.get(it.group).push(it);
        }
        if (!groups.size) {
            const emp = document.createElement("div");
            emp.className = "c2c-combo-pop__empty";
            emp.textContent = "No matching sockets";
            list.append(emp);
            return;
        }
        for (const [grp, rows] of groups) {
            const hd = document.createElement("div");
            hd.className = "c2c-combo-pop__crumb";
            hd.textContent = grp;
            list.append(hd);
            for (const it of rows) {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "c2c-combo-pop__item" + (it.visible ? " is-selected" : "");
                if (!it.readsOk) btn.style.opacity = "0.55";
                const locked = it.linked || it.always;
                const tag = it.linked ? "⚡ wired" : it.always ? "always" : it.pinned ? "pinned" : it.autoOn ? "auto" : "hidden";
                const nameSpan = document.createElement("span");
                nameSpan.className = "c2c-combo-pop__name";
                nameSpan.textContent = it.name;
                const metaSpan = document.createElement("span");
                metaSpan.className = "c2c-combo-pop__dir";
                metaSpan.textContent = `${it.type} · ${tag}`;
                btn.append(nameSpan, metaSpan);
                if (it.readsHint) btn.title = it.readsHint;
                btn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    if (locked) return;
                    const pins = ensurePins(node);
                    const arr = isIn ? pins.in : pins.out;
                    const idx = arr.indexOf(it.name);
                    if (idx >= 0) arr.splice(idx, 1);
                    else arr.push(it.name);
                    node.__c2cMaskOpsSlotsRefresh?.();
                    renderList();
                });
                list.append(btn);
            }
        }
    };

    resetBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const pins = ensurePins(node);
        if (isIn) pins.in = []; else pins.out = [];
        node.__c2cMaskOpsSlotsRefresh?.();
        renderList();
    });
    search.addEventListener("input", renderList);

    const close = () => {
        if (globalThis.__c2cCloseSlotPop === close) globalThis.__c2cCloseSlotPop = null;
        window.removeEventListener("pointerdown", onOut, true);
        window.removeEventListener("keydown", onKey, true);
        pop.remove();
    };
    const onOut = (e) => { if (!pop.contains(e.target) && e.target !== anchorEl) close(); };
    const onKey = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
    globalThis.__c2cCloseSlotPop = close;

    document.body.append(pop);
    const r = anchorEl?.getBoundingClientRect?.() || { left: 200, bottom: 200 };
    pop.style.left = `${Math.max(8, Math.min(window.innerWidth - 360, r.left))}px`;
    pop.style.top = `${Math.max(8, Math.min(window.innerHeight - 360, r.bottom + 4))}px`;
    renderList();
    search.focus();
    window.addEventListener("pointerdown", onOut, true);
    window.addEventListener("keydown", onKey, true);
}

function mountButtons(node, spec) {
    const advRow = node.__c2cViewer?.advRow;
    if (!advRow || advRow.querySelector(".c2cv-slots-in")) return;
    advRow.style.gap = "3px";
    if (advRow.firstElementChild && !advRow.firstElementChild.textContent?.trim()) {
        advRow.firstElementChild.style.display = "none";
    }
    const mk = (cls, txt, tip, fn) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `c2c-ui-btn ${cls}`;
        b.textContent = txt;
        b.title = tip;
        b.style.padding = "1px 5px";
        b.style.fontSize = "11px";
        b.style.whiteSpace = "nowrap";
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => { e.stopPropagation(); fn(b); });
        return b;
    };
    const inBtn = mk("c2cv-slots-in", "+ In", "Show / hide optional input sockets", (b) => openSlotPicker(node, spec, "in", b));
    const outBtn = mk("c2cv-slots-out", "+ Out", "Show / hide optional output sockets", (b) => openSlotPicker(node, spec, "out", b));
    const maxBtn = mk("c2cv-maxq", "Max quality", "Set precision=fp32, band_scale=4, and largest matte_tile (measured 12–16% lower hair error)", () => applyMaxQuality(node));
    const advBtn = advRow.lastElementChild;
    if (advBtn) {
        advBtn.style.padding = "1px 5px";
        advBtn.style.fontSize = "11px";
        advBtn.style.whiteSpace = "nowrap";
        advRow.insertBefore(inBtn, advBtn);
        advRow.insertBefore(outBtn, advBtn);
        advRow.insertBefore(maxBtn, advBtn);
    }
    node.__c2cMaskOpsSlotBtns = { inBtn, outBtn };
}

app.registerExtension({
    name: "C2C.MaskOps.Slots",
    settings: [{
        id: SETTING_ID,
        name: "MaskOps: show all sockets",
        category: ["C2C", "MaskOps", SETTING_ID],
        tooltip: "Show every input and output socket on Mask + Matting instead of hiding unused ones.",
        type: "boolean",
        defaultValue: false,
        onChange: () => {
            for (const n of allMaskOpsNodes()) n.__c2cMaskOpsSlotsRefresh?.();
        },
    }],

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_ID) return;
        const spec = nodeData?.input?.required?.image?.[1]?.c2c_slots;
        if (!spec || typeof spec !== "object") return;
        const watched = watchedWidgetNames(spec);

        const setupNode = (node) => {
            const st = installSlotHiding(node, (n) => computeRuleHidden(n, spec, { showAll: showAllEnabled() }));
            const refresh = () => {
                if (!st) return;
                st.refresh();
                mountButtons(node, spec);
                const btns = node.__c2cMaskOpsSlotBtns;
                if (btns) {
                    btns.inBtn.textContent = st.hiddenIn.size ? `+ In (${st.hiddenIn.size})` : "In (all)";
                    btns.outBtn.textContent = st.hiddenOut.size ? `+ Out (${st.hiddenOut.size})` : "Out (all)";
                }
                if (vueNodesActive()) vueFitNodeHeight(node, node.__c2cFromWorkflow ? { healBloatedOnly: true } : undefined);
            };
            node.__c2cMaskOpsSlotsRefresh = refresh;
            node.__c2cMaskOpsUnpinAll = () => {
                const pins = ensurePins(node);
                pins.in = [];
                pins.out = [];
                refresh();
            };
            for (const w of node.widgets || []) {
                if (!watched.has(w.name) || w.__c2cSlotWatched) continue;
                w.__c2cSlotWatched = true;
                const prev = w.callback;
                w.callback = function (...a) {
                    const out = prev?.apply(this, a);
                    queueMicrotask(refresh);
                    return out;
                };
            }
            return refresh;
        };

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            const refresh = setupNode(this);
            queueMicrotask(refresh);
            return r;
        };

        const origCfg = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...a) {
            rememberSavedNodeHeight(this, a[0]);
            const r = origCfg?.apply(this, a);
            if (this.properties?.c2c_outputs_folded) {
                this.properties[PIN_PROP] = { in: [], out: [] };
                delete this.properties.c2c_outputs_folded;
            }
            this.__c2cFromWorkflow = true;
            const refresh = setupNode(this);
            queueMicrotask(refresh);
            return r;
        };

        const origConn = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (...a) {
            const r = origConn?.apply(this, a);
            queueMicrotask(() => this.__c2cMaskOpsSlotsRefresh?.());
            return r;
        };

        const origAdded = nodeType.prototype.onAdded;
        nodeType.prototype.onAdded = function (...a) {
            const r = origAdded?.apply(this, a);
            queueMicrotask(() => this.__c2cMaskOpsSlotsRefresh?.());
            return r;
        };

        const origMenu = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (_, options) {
            const r = origMenu?.apply(this, arguments);
            options?.push?.(
                { content: "MaskOps: + Input sockets…", callback: () => openSlotPicker(this, spec, "in", null) },
                { content: "MaskOps: + Output sockets…", callback: () => openSlotPicker(this, spec, "out", null) },
            );
            return r;
        };
    },
});
