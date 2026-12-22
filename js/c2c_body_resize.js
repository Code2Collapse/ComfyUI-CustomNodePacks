/**
 * c2c_body_resize.js - "Open editor" on Foot-Anchored Pose & Mask Scale (L9.513).
 * The window itself is js/body_resize_window.js; this file connects it to the node and to saving.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { reportFailure } from "./_c2c_report.js";
import { addOpenEditorButton, registerWindowEditor } from "./c2c_ui/editor.js";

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

function install(node) {
    if (node.__c2cBodyResize) return;
    node.__c2cBodyResize = true;
    addOpenEditorButton(node);
    const configure = node.onConfigure;
    node.onConfigure = function () { const r = configure?.apply(this, arguments); showState(this); return r; };
    queueMicrotask(() => showState(node));
}

registerWindowEditor(TYPE, async (node) => {
    const { openBodyResizeWindow } = await import("./lazy/body_resize_window.mjs");
    return openBodyResizeWindow(node, {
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
});
});

if (!(app.extensions || []).some((e) => e?.name === "C2C.BodyResize")) {
    app.registerExtension({
        name: "C2C.BodyResize",
        nodeCreated(node) {
            if (node.comfyClass !== TYPE) return;
            try { install(node); } catch (err) { reportFailure?.("BodyResize.install", err, "c2c_body_resize"); }
        },
    });
}
