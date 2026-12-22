/** editor_id generation, validation, duplicate detection on paste. */

import { app } from "../../../../scripts/app.js";
import { apiUrl, copyStore } from "./api.mjs";
import { reportFailure as __c2cReport } from "../../_c2c_report.js";

const ID_RE = /^[a-z0-9][a-z0-9-]{7,63}$/;

export function makeEditorId() {
    const raw = (crypto?.randomUUID?.() || _fallbackUuid()).toLowerCase();
    return raw.replace(/[^a-z0-9-]/g, "").slice(0, 36);
}

function _fallbackUuid() {
    return ([1e7] + -1e3 + -4e3 + -8e3 + -1e11).replace(/[018]/g, (c) =>
        (c ^ (crypto.getRandomValues(new Uint8Array(1))[0] & 15) >> (c / 4)).toString(16));
}

export function isValidEditorId(id) {
    return typeof id === "string" && ID_RE.test(id);
}

export function getEditorIdWidget(node) {
    return node.widgets?.find((w) => w.name === "editor_id");
}

export function ensureEditorId(node) {
    const w = getEditorIdWidget(node);
    if (!w) return "";
    if (!isValidEditorId(w.value)) {
        w.value = makeEditorId();
    }
    return w.value;
}

const SESSION = "video_session_id";                     // the video mode's keyframe store (js/video_mask_editor.js)

/** Every value of the widget `name` on the other nodes of the workflow: the main graph and every subgraph. */
export function collectIds(skipNode, name = "editor_id") {
    const ids = new Set();
    const seen = new Set();
    const graphs = [app.rootGraph ?? app.graph, skipNode?.graph];
    while (graphs.length) {
        const g = graphs.pop();
        if (!g || seen.has(g)) continue;
        seen.add(g);
        for (const n of g._nodes || g.nodes || []) {
            if (n?.subgraph) graphs.push(n.subgraph);
            if (!n || n === skipNode) continue;
            const v = n.widgets?.find((w) => w.name === name)?.value;
            if (typeof v === "string" && v) ids.add(v);
        }
    }
    return ids;
}

async function _copyVideoSession(from, to) {
    const q = `from=${encodeURIComponent(from)}&to=${encodeURIComponent(to)}`;
    const r = await fetch(apiUrl(`/mec/video_mask_editor/copy?${q}`), { method: "POST" });
    if (!r.ok) throw new Error(`video keyframes were not copied (${r.status})`);
}

/**
 * A pasted node gets its own stores (painted frames, video keyframes), filled with a copy of the original's, so
 * painting in the copy never changes the original.
 */
export async function dedupeOnConfigure(node) {
    const w = getEditorIdWidget(node);
    const s = node.widgets?.find((x) => x.name === SESSION);
    if (w && !isValidEditorId(w.value)) w.value = makeEditorId();
    if (!node.graph) return;
    // "Convert to Subgraph" builds the new node while the old one is still there: look once that is done
    await Promise.resolve();
    if (!node.graph) return;
    const jobs = [];
    for (const [widget, copy] of [[w, copyStore], [s, _copyVideoSession]]) {
        const old = widget?.value;
        if (typeof old !== "string" || !old || !collectIds(node, widget.name).has(old)) continue;
        widget.value = makeEditorId();
        jobs.push(copy(old, widget.value));
    }
    for (const r of await Promise.allSettled(jobs)) {
        if (r.status === "rejected") __c2cReport("image_mask_editor.copy_on_paste", r.reason);
    }
}
