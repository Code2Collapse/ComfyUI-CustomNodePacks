/**
 * c2c_editor/hosts/sam_points.mjs - SAMMaskGeneratorMEC host of the C2C Canvas Editor (L9.462 slice 1).
 * Reads and writes ONLY the node's existing widgets, in the bf9e482 formats:
 *   points_json  [{x,y,label}] (2 decimals)       bbox_json  [x1,y1,x2,y2] (first positive box) or ""
 *   bboxes_json  [[x1,y1,x2,y2], ...] when 2+ positive boxes, else ""
 * Negative boxes: the backend has no input for them, so the window shows them disabled (tooltip) and never writes
 * them. The in-node editor is kept in step so both views agree after Save.
 *
 * License: Apache-2.0
 */

import { openCanvasEditor } from "../shell.mjs";
import { bboxWidgetValues, bboxesFromWidgets } from "../../points_bbox_editor.js";

const NAMES = ["points_json", "bbox_json", "bboxes_json"];
export const NEG_BOX_REASON = "Negative boxes are not saved: SAM Mask Generator has no negative-box input yet. "
    + "They stay only while this window is open.";

const widget = (node, n) => node.widgets?.find?.((w) => w && w.name === n);

/** the editor model from the in-node editor (keeps unsaved in-node state) or from the widgets */
export function readSamModel(node) {
    const ed = node._mecPointsEditor;
    if (ed) {
        return {
            points: ed.points.map((p) => ({ x: +p.x, y: +p.y, label: p.label === 0 ? 0 : 1 })),
            boxes: ed.bboxes.map((b) => [+b[0], +b[1], +b[2], +b[3], b[4] === 0 ? 0 : 1]),
        };
    }
    let points = [];
    try {
        const a = JSON.parse(widget(node, "points_json")?.value || "[]");
        if (Array.isArray(a)) points = a.map((p) => ({ x: +p.x, y: +p.y, label: p.label === 0 ? 0 : 1 }));
    } catch (_) { /* bad paste: start empty */ }
    return { points, boxes: bboxesFromWidgets(widget(node, "bbox_json")?.value, widget(node, "bboxes_json")?.value) };
}

/** write the model to the existing widgets (positive boxes only) and sync the in-node editor */
export function writeSamModel(node, model) {
    const round = (v) => +(+v).toFixed(2);
    const pos = model.boxes.filter((b) => b[4] !== 0).map((b) => [b[0], b[1], b[2], b[3], 1]);
    const bv = bboxWidgetValues(pos);
    const values = {
        points_json: JSON.stringify(model.points.map((p) => ({ x: round(p.x), y: round(p.y), label: p.label | 0 }))),
        bbox_json: bv.bbox_json,
        bboxes_json: bv.bboxes_json,
    };
    for (const n of NAMES) {
        const w = widget(node, n);
        if (!w || (w.value ?? "") === values[n]) continue;
        w.value = values[n];
        w.callback?.(w.value);
    }
    const ed = node._mecPointsEditor;
    if (ed) {
        ed.pushUndo?.();                                     // in-node Ctrl+Z can step back over the window's edit
        ed.points = model.points.map((p) => ({ x: p.x, y: p.y, label: p.label | 0, radius: ed.radius }));
        ed.bboxes = model.boxes.map((b) => [b[0], b[1], b[2], b[3], b[4] | 0]);
        node._mecPointsRender?.();
    }
    node.graph?.setDirtyCanvas?.(true, false);
}

export function openSamPointsEditor(node) {
    const ed = node._mecPointsEditor;
    const num = (n) => +widget(node, n)?.value || 0;
    const w = ed?.canvasW || num("width") || 512, h = ed?.canvasH || num("height") || 512;
    const opened = Object.fromEntries(NAMES.map((n) => [n, widget(node, n)?.value]));
    const openedInNode = ed ? JSON.stringify({ p: ed.points, b: ed.bboxes }) : null;
    return openCanvasEditor({
        node,
        title: "SAM Mask Generator - points & boxes",
        subtitle: `node #${node.id}`,
        tools: ["point", "box"],
        image: { src: ed?.refImg || null, w, h },
        model: readSamModel(node),
        boxDisabledReason: (b) => (b[4] === 0 ? NEG_BOX_REASON : null),
        help: "P points: left click positive, right click negative, drag to move. R boxes: drag to draw (right drag or "
            + "Alt = negative), drag a box or a handle to edit. Del removes the hovered item. Space or middle drag pans, "
            + "wheel zooms, F fits, 1 = 100 %. Enter saves, Esc cancels.",
        onCommit: (m) => writeSamModel(node, m),
        onCancel: () => {                                    // nothing is written live; put back anything that changed
            for (const n of NAMES) { const wd = widget(node, n); if (wd && wd.value !== opened[n]) wd.value = opened[n]; }
            if (ed && openedInNode != null) { ed.restore(openedInNode); node._mecPointsRender?.(); }
        },
    });
}
