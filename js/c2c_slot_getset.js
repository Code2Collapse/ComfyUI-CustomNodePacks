/**
 * c2c_slot_getset.js — fast wire ↔ Get/Set on slots.
 *
 * Adds two new interactions on LiteGraph slots:
 *
 *   • Double-click an OUTPUT slot:
 *       → spawns a kjnodes `SetNode` right next to it, connects the
 *         output into the SetNode input, and names the variable after
 *         the slot.  (Quick "register a variable here" gesture.)
 *
 *   • Double-click an INPUT slot:
 *       → spawns a kjnodes `GetNode` next to it, picks the most-recent
 *         matching SetNode variable (or creates one with the slot's
 *         name), and wires it into this input.
 *
 *   • Right-click a slot:
 *       → adds extra entries "Set Variable…" / "Get Variable…" beside
 *         LiteGraph's default slot menu (Disconnect Links, Remove…).
 *
 * Requires kjnodes' SetNode / GetNode (auto-detected).  If they are
 * missing, the extension stays inert.
 *
 * Apache-2.0 © Code2Collapse.
 */

import { app } from "../../scripts/app.js";
import { getRuntime } from "./_c2c_runtime.js";
import { DBL_SETTING_ID, DBL_OPTIONS, DBL_GETSET, DBL_DEFAULT, onDomSlotDoubleClick, slotDoubleClickMode } from "./_c2c_slot_dblclick.js";

const SETTING_ID = "c2c.slotGetSet.enabled";

function enabled() {
    try { return app.ui.settings.getSettingValue(SETTING_ID, true); }
    catch { return true; }
}

/** The graph on screen: inside a subgraph that is the subgraph, not the root graph. */
function curGraph() {
    return app.canvas?.graph || app.graph;
}

function hasKJSetGet() {
    return !!(LiteGraph?.registered_node_types?.["SetNode"]
           && LiteGraph?.registered_node_types?.["GetNode"]);
}

function suggestName(base, slotType) {
    const t = (slotType || "ANY").replace(/[^A-Za-z0-9]+/g, "");
    const b = String(base || "var").replace(/[^A-Za-z0-9_]+/g, "_");
    return `${b}_${t}`;
}

function getNodeVarWidget(n) {
    return (n?.widgets || []).find(w => w?.name === "Constant") || n?.widgets?.[0] || null;
}

function slotTypesCompatible(a, b) {
    if (!a || !b || a === "*" || b === "*") return true;
    const setA = new Set(String(a).split(",").map(s => s.trim().toUpperCase()).filter(Boolean));
    const listB = String(b).split(",").map(s => s.trim().toUpperCase()).filter(Boolean);
    return listB.some(t => setA.has(t));
}

function findSetByName(name) {
    const g = curGraph();
    if (!g) return null;
    for (const n of g._nodes || []) {
        if (n.type !== "SetNode") continue;
        const w = getNodeVarWidget(n);
        if (w && String(w.value) === String(name)) return n;
    }
    return null;
}

function listSetNames(matchType) {
    const out = [];
    for (const n of curGraph()?._nodes || []) {
        if (n.type !== "SetNode") continue;
        const w = getNodeVarWidget(n);
        if (!w) continue;
        const inType = n.inputs?.[0]?.type;
        const outType = n.outputs?.[0]?.type;
        const effectiveType = (inType && inType !== "*") ? inType : (outType || "*");
        if (matchType && !slotTypesCompatible(effectiveType, matchType)) continue;
        const val = String(w.value || "").trim();
        if (val && !out.includes(val)) out.push(val);
    }
    return out;
}

function spawnSetForOutput(srcNode, outSlot) {
    if (!hasKJSetGet()) return null;
    const out = srcNode.outputs?.[outSlot];
    if (!out) return null;
    const sn = LiteGraph.createNode("SetNode");
    const g = curGraph();
    g.add(sn);
    // Place a touch to the right of the source slot.
    const sp = srcNode.getConnectionPos(false, outSlot);
    sn.pos = [sp[0] + 30, sp[1] - 10];
    const w = getNodeVarWidget(sn);
    if (w) {
        const name = suggestName(out.name || srcNode.title || "var", out.type);
        w.value = name;
        w.callback?.(name);
    }
    try { srcNode.connect(outSlot, sn, 0); } catch (e) { console.warn(e); }
    g.setDirtyCanvas(true, true);
    return sn;
}

function findWidgetInputSlotIdx(node, name) {
    return (node?.inputs || []).findIndex(
        (inp) => inp && (inp.name === name || inp.widget?.name === name || inp.__c2cOrigWidget?.name === name)
    );
}

/** Expose ANY widget (even hidden behind a custom DOM / widget_card) as a visible, wireable socket in BOTH Classic & Nodes 2.0! */
function exposeWidgetSocket(node, name) {
    if (!node || !name) return -1;
    let idx = findWidgetInputSlotIdx(node, name);
    if (idx < 0) {
        const w = (node.widgets || []).find((x) => x?.name === name);
        const spec = node.constructor?.nodeData?.input?.required?.[name]
            || node.constructor?.nodeData?.input?.optional?.[name];
        const slotType = Array.isArray(spec)
            ? (Array.isArray(spec[0]) ? "COMBO" : String(spec[0] || "*"))
            : (w?.type === "number" ? "INT" : w?.type === "toggle" ? "BOOLEAN" : "STRING");
        try { node.addInput(name, slotType, { widget: { name } }); } catch (_e) { /* ignore */ }
        idx = findWidgetInputSlotIdx(node, name);
    }
    if (idx < 0) return -1;
    const slot = node.inputs[idx];
    if (slot.widget && !slot.__c2cOrigWidget) slot.__c2cOrigWidget = slot.widget;
    slot.widget = undefined;
    slot.__c2cExposed = true;
    delete slot.pos;
    node._widgetSlotsDirty = true;
    node.__c2cImageSuiteSync?.();
    node.setDirtyCanvas?.(true, true);
    curGraph()?.setDirtyCanvas?.(true, true);
    return idx;
}

function tuckWidgetSocket(node, name) {
    const idx = findWidgetInputSlotIdx(node, name);
    if (idx < 0) return false;
    const slot = node.inputs[idx];
    if (slot.link != null) return false; // keep linked sockets exposed
    if (slot.__c2cOrigWidget) {
        slot.widget = slot.__c2cOrigWidget;
        delete slot.__c2cExposed;
        delete slot.pos;
        node._widgetSlotsDirty = true;
        node.__c2cImageSuiteSync?.();
        node.setDirtyCanvas?.(true, true);
        curGraph()?.setDirtyCanvas?.(true, true);
        return true;
    }
    return false;
}

function listConnectableWidgets(node) {
    return (node?.widgets || []).filter((w) =>
        w && w.name && !w.name.startsWith("_") && !w.name.startsWith("$$")
        && w.serialize !== false && w.type !== "button"
        && !String(w.type || "").startsWith("c2c_")
        && !String(w.type || "").startsWith("mmx_")
    );
}

function spawnGetForInput(dstNode, inSlot) {
    if (!hasKJSetGet()) return null;
    const inp = dstNode.inputs?.[inSlot];
    if (!inp) return null;
    // If a matching Set exists, prefer it; otherwise allow spawning a blank GetNode wired in so user can pick/create!
    const names = listSetNames(inp.type);
    const gn = LiteGraph.createNode("GetNode");
    const g = curGraph();
    g.add(gn);
    const dp = dstNode.getConnectionPos(true, inSlot);
    gn.pos = [dp[0] - 180, dp[1] - 10];
    const w = getNodeVarWidget(gn);
    if (w && names.length) {
        const choice = names[names.length - 1];
        w.value = choice;
        w.callback?.(choice);
    } else if (!names.length && window.app?.extensionManager?.toast?.add) {
        app.extensionManager.toast.add({
            severity: "info",
            summary: "GetNode Created",
            detail: `No matching '${inp.type}' SetNode yet — select or create a SetNode to link it.`,
            life: 2500,
        });
    }
    try { gn.connect(0, dstNode, inSlot); } catch (e) { console.warn(e); }
    g.setDirtyCanvas(true, true);
    return gn;
}

// ── Slot hit-test ────────────────────────────────────────────────────
// Returns {node, slot, isInput} or null for the slot under canvas-local
// (graphspace) coords (x, y).
function slotUnder(x, y) {
    const nodes = curGraph()?._nodes || [];
    for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        if (!n.flags || n.flags.collapsed) continue;
        // Check inputs
        for (let s = 0; s < (n.inputs?.length || 0); s++) {
            const p = n.getConnectionPos(true, s);
            const dx = x - p[0], dy = y - p[1];
            if (dx*dx + dy*dy < 100) return { node: n, slot: s, isInput: true };
        }
        for (let s = 0; s < (n.outputs?.length || 0); s++) {
            const p = n.getConnectionPos(false, s);
            const dx = x - p[0], dy = y - p[1];
            if (dx*dx + dy*dy < 100) return { node: n, slot: s, isInput: false };
        }
    }
    return null;
}

app.registerExtension({
    name: "C2C.SlotGetSet",
    // ONE setting decides what a slot double-click does. Two features used to listen on the same
    // canvas at once (this one and the auto-connect predictor), so one double-click spawned a Get/Set
    // node AND inserted a predicted node (A9, 2026-10-08).
    settings: [{
        id: DBL_SETTING_ID,
        name: "Double-click a slot",
        tooltip: "What a double-click on a node's slot does.\n" +
            "Nothing: ComfyUI's own behaviour.\n" +
            "Get/Set variable: an output gets a SetNode named after the slot, an input a GetNode wired to " +
            "the most recent matching Set (needs KJNodes).\n" +
            "Suggest and connect a node (experimental): inserts the node the predictor expects next.",
        type: "combo",
        options: DBL_OPTIONS,
        defaultValue: DBL_DEFAULT,                   // owner 2026-10-12: suggest and connect (L7.85)
        category: ["c2c", "Productivity", "Slot double-click"],
    }],
    async setup() {
        // Hook double-click on canvas.
        const c = app.canvas;
        if (!c) return;
        const _origDbl = c.processMouseDouble || c.onMouseDoubleClick;
        // LGraphCanvas dblclick goes through ad-hoc handling; safer route:
        // attach native dblclick on the canvas element.
        const cvsEl = c.canvas;
        if (cvsEl && !cvsEl._c2c_getset_hooked) {
            cvsEl._c2c_getset_hooked = true;
            cvsEl.addEventListener("dblclick", (e) => {
                if (slotDoubleClickMode() !== DBL_GETSET || !hasKJSetGet()) return;
                // Screen -> graph is  graph = screen / scale - offset.  The old (screen - offset) / scale only
                // matched at 100% zoom: at any other zoom the double-click missed the slot or hit a neighbour (A9).
                const rect = cvsEl.getBoundingClientRect();
                const cx = (e.clientX - rect.left) / c.ds.scale - c.ds.offset[0];
                const cy = (e.clientY - rect.top) / c.ds.scale - c.ds.offset[1];
                const hit = slotUnder(cx, cy);
                if (!hit) return;
                // Don't fire if user is double-clicking to add a node (no slot under).
                e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
                if (hit.isInput) spawnGetForInput(hit.node, hit.slot);
                else             spawnSetForOutput(hit.node, hit.slot);
            }, true);  // capture
        }

        // Nodes 2.0: the slot is a DOM element, so the canvas listener above never sees it (L2.35).
        onDomSlotDoubleClick(({ node, isInput, slot }) => {
            if (slotDoubleClickMode() !== DBL_GETSET || !hasKJSetGet()) return false;
            if (isInput) spawnGetForInput(node, slot);
            else spawnSetForOutput(node, slot);
            return true;
        });

        // Augment per-node slot context menu + universal ALL-NODES widget Get/Set & socket exposure!
        const proto = window.LGraphNode?.prototype;
        if (proto) {
            getRuntime().safePatch(proto, "getSlotMenuOptions", (orig) => function (slot) {
                const items = orig ? orig.call(this, slot) || [] : [];
                if (!enabled() || !hasKJSetGet()) return items;
                const isInput  = slot?.input != null;
                const isOutput = slot?.output != null;
                const slotIdx  = (slot?.slot ?? slot?.index ?? -1);
                const node = this;
                if (isOutput && slotIdx >= 0) {
                    items.push(null);
                    items.push({
                        content: "⚡ Set Variable…",
                        callback: () => spawnSetForOutput(node, slotIdx),
                    });
                }
                if (isInput && slotIdx >= 0) {
                    items.push(null);
                    items.push({
                        content: "⚡ Get Variable…",
                        callback: () => spawnGetForInput(node, slotIdx),
                    });
                }
                return items;
            }, { id: "slotgetset.getSlotMenuOptions" });

            // Universal ALL-NODES right-click menu: wire GetNode to ANY widget (even hidden behind custom DOM!)
            // or expose/tuck any widget socket for manual GetNode / SetNode / wire connections.
            getRuntime().safePatch(proto, "getExtraMenuOptions", (orig) => function (_canvas, options) {
                const r = orig ? orig.apply(this, arguments) : undefined;
                if (!Array.isArray(options) || !enabled()) return r;
                if (this.type === "SetNode" || this.type === "GetNode" || this.type === "Reroute" || this.type === "Note") return r;
                const widgets = listConnectableWidgets(this);
                if (!widgets.length) return r;
                const node = this;
                const exposeItems = widgets.map((w) => {
                    const idx = findWidgetInputSlotIdx(node, w.name);
                    const slot = idx >= 0 ? node.inputs[idx] : null;
                    const isExposed = Boolean(slot && !slot.widget);
                    const isLinked = Boolean(slot && slot.link != null);
                    const mark = isLinked ? "⚡ " : isExposed ? "✓ " : "○ ";
                    return {
                        content: `${mark}${w.label || w.name}${isLinked ? " (linked)" : isExposed ? " (hide socket)" : ""}`,
                        callback: () => {
                            if (isExposed && !isLinked) tuckWidgetSocket(node, w.name);
                            else exposeWidgetSocket(node, w.name);
                        },
                    };
                });
                const subItems = [];
                if (hasKJSetGet()) {
                    subItems.push({
                        content: "⚡ Wire GetNode to Widget…",
                        submenu: {
                            options: widgets.map((w) => ({
                                content: `${w.label || w.name}`,
                                callback: () => {
                                    const idx = exposeWidgetSocket(node, w.name);
                                    if (idx >= 0) spawnGetForInput(node, idx);
                                },
                            })),
                        },
                    });
                }
                subItems.push({
                    content: "🔌 Expose / Hide Widget Socket (for Get/Set)…",
                    submenu: { options: exposeItems },
                });
                options.push(null, ...subItems);
                return r;
            }, { id: "slotgetset.getExtraMenuOptions" });

            // Lossless workflow serialization for any widget socket exposed via __c2cOrigWidget
            getRuntime().safePatch(proto, "onSerialize", (orig) => function (o) {
                const r = orig ? orig.apply(this, arguments) : undefined;
                if (Array.isArray(o?.inputs) && Array.isArray(this.inputs)) {
                    for (let i = 0; i < o.inputs.length; i++) {
                        const origW = this.inputs[i]?.__c2cOrigWidget;
                        if (origW && o.inputs[i] && !o.inputs[i].widget) {
                            o.inputs[i].widget = { ...origW };
                        }
                    }
                }
                return r;
            }, { id: "slotgetset.onSerialize" });
        }
        console.log("[C2C.SlotGetSet] ready. KJNodes present:", hasKJSetGet());
    },
});
