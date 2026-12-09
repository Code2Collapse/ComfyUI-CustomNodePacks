/**
 * C2C.OpenEditor — opens the C2C window editor of the selected node (L9.493).
 *
 * Default key Alt+Shift+J (rebindable in Settings > Keybinding). Alt+Shift+E is the Bulk Value Editor
 * (c2c_bulk_edit.js) and Alt+Shift+O the omnibar, so they were not reused. Acts on the selection of the ACTIVE
 * graph (app.canvas.graph), so it works inside subgraphs. Never opens on its own; headless/API runs are unaffected.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { openWindowEditorFor } from "./c2c_ui/editor.js";

const NAME = "C2C.OpenEditorCommand";

function toast(detail) {
    try { app.extensionManager?.toast?.add?.({ severity: "warn", summary: "C2C editor", detail, life: 4000 }); }
    catch (_e) { /* ignore */ }
}

function selectedNode() {
    const canvas = app.canvas;
    const sel = Object.values(canvas?.selected_nodes || {});
    const graph = canvas?.graph;
    const inGraph = sel.filter((n) => !graph || n.graph === graph);
    const withEditor = inGraph.filter((n) => (globalThis.__C2C_WINDOW_EDITORS__ || new Map()).has(n.type ?? n.comfyClass));
    return withEditor[0] || inGraph[0] || null;
}

if (!(app.extensions || []).some((e) => e?.name === NAME)) {
    app.registerExtension({
        name: NAME,
        commands: [{
            id: "C2C.OpenEditor",
            label: "C2C: Open editor window for the selected node",
            function: () => {
                const why = openWindowEditorFor(selectedNode());
                if (why) toast(why);
            },
        }],
        keybindings: [{ combo: { key: "j", alt: true, shift: true }, commandId: "C2C.OpenEditor" }],
    });
}
