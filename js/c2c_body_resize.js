/**
 * c2c_body_resize.js - "Open editor" on Foot-Anchored Pose & Mask Scale (L9.513).
 * The window itself is js/body_resize_window.js; this file connects it to the node and to saving.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { reportFailure } from "./_c2c_report.js";
import { addOpenEditorButton, registerWindowEditor } from "./c2c_ui/editor.js";
import { openBodyResizeWindow } from "./body_resize_window.js";

const TYPE = "FootAnchoredPoseAndMaskScaleMEC";
const wOf = (node, name) => node.widgets?.find((w) => w.name === name);

/** While an edit is saved its Size replaces the scale widget: show that instead of two numbers that fight. */
function showState(node) {
    const on = !!String(wOf(node, "edit_json")?.value || "").trim();
    const scale = wOf(node, "scale"), b = wOf(node, "c2c_open_editor");
    if (scale && !!scale.disabled !== on) scale.disabled = on;
    if (b) b.label = on ? "Open editor (edit on)" : "Open editor";
    node.setDirtyCanvas?.(true, true);
}

/** L9.519: an old save can leave the new find value empty; empty means Auto (the Python default). */
function fixFind(node) {
    const f = wOf(node, "find");
    if (f && (f.value === "" || f.value == null)) f.value = "Auto";
}

/** After an automatic Run: what was used, and one chip per subject; a chip saves that choice (format 2, mask only). */
function showAuto(node, msg) {
    const raw = msg?.body_auto?.[0];
    if (!raw) return;
    let info;
    try { info = JSON.parse(raw); } catch (_) { return; }
    for (const w of [...(node.widgets || [])].filter((x) => x.name?.startsWith("c2c_auto_"))) {
        node.widgets.splice(node.widgets.indexOf(w), 1);
    }
    const st = node.addWidget("button", "c2c_auto_status", null, () => {});
    st.label = info.status || "";
    st.serialize = false;
    for (const chip of (info.chips || []).slice(0, 8)) {
        const on = chip.id === info.used?.id && chip.label === info.used?.label;
        const b = node.addWidget("button", `c2c_auto_chip_${chip.id}`, null, () => {
            const ej = wOf(node, "edit_json");
            if (!ej) return;
            ej.value = JSON.stringify({ v: 2, w: 1, h: 1, find: { use: "own", objects: [chip] }, order: [chip.id] });
            ej.callback?.(ej.value);
            showState(node);
        });
        b.label = on ? `[ ${chip.label} ] used` : `Use ${chip.label}`;
        b.serialize = false;
    }
    const sz = node.computeSize?.();
    if (sz) node.setSize?.([Math.max(node.size[0], sz[0]), sz[1]]);
    node.setDirtyCanvas?.(true, true);
}

function install(node) {
    if (node.__c2cBodyResize) return;
    node.__c2cBodyResize = true;
    addOpenEditorButton(node);
    const configure = node.onConfigure;
    node.onConfigure = function () { const r = configure?.apply(this, arguments); fixFind(this); showState(this); return r; };
    const executed = node.onExecuted;
    node.onExecuted = function (msg) { const r = executed?.apply(this, arguments); showAuto(this, msg); return r; };
    queueMicrotask(() => { fixFind(node); showState(node); });
}

registerWindowEditor(TYPE, (node) => openBodyResizeWindow(node, {
    editText: String(wOf(node, "edit_json")?.value || ""),
    scale: Number(wOf(node, "scale")?.value ?? 1),
    /** text = the edit as JSON, "" = no edit (the node goes back to its plain scale). */
    save(live, text) {
        const w = wOf(live, "edit_json");
        if (!w) throw new Error("this node has no edit_json field; update the pack and reload");
        w.value = text;
        w.callback?.(text);
        showState(live);
    },
    restored: showState,
}));

if (!(app.extensions || []).some((e) => e?.name === "C2C.BodyResize")) {
    app.registerExtension({
        name: "C2C.BodyResize",
        nodeCreated(node) {
            if (node.comfyClass !== TYPE) return;
            try { install(node); } catch (err) { reportFailure?.("BodyResize.install", err, "c2c_body_resize"); }
        },
    });
}
