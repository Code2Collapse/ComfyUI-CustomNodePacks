/**
 * L9.410 idea 5 - "Run this node (C2C)": pure prompt logic (no DOM, no app import; tested under Node).
 *
 * Core's "Queue Selected Output Nodes" (fe 1.59.6, nodeFilterUtil filterOutputNodes) only queues OUTPUT_NODE
 * nodes. This module takes the API prompt the frontend itself built (app.graphToPrompt().output, subgraph ids
 * like "12:3" included), keeps only the target and what feeds it, and adds a temporary preview output so the
 * server has something to execute. The user's graph is never touched.
 */

export const PREVIEW_PREFIX = "c2c_run_preview_";

/** True for an API-prompt link value: [sourceId, outputSlot]. */
export function isLink(v) {
    return Array.isArray(v) && v.length === 2 && typeof v[0] === "string" && Number.isInteger(v[1]);
}

/** Ids of `targets` plus every node they read from (transitively). Throws on a missing target. */
export function upstreamClosure(prompt, targets) {
    const keep = new Set();
    const stack = [];
    for (const t of targets) {
        if (!prompt || !Object.prototype.hasOwnProperty.call(prompt, t)) throw new Error(`node ${t} is not in the prompt`);
        stack.push(String(t));
    }
    while (stack.length) {
        const id = stack.pop();
        if (keep.has(id)) continue;
        const node = prompt[id];
        if (!node) continue;               // dangling link: let the server report it
        keep.add(id);
        for (const v of Object.values(node.inputs || {})) if (isLink(v) && !keep.has(v[0])) stack.push(v[0]);
    }
    return keep;
}

/** Shallow-copied prompt holding only `ids`. */
export function prunePrompt(prompt, ids) {
    const out = {};
    for (const id of ids) if (prompt[id]) out[id] = JSON.parse(JSON.stringify(prompt[id]));
    return out;
}

/** The first previewable output: {slot, kind: "IMAGE"|"MASK"} or null. `outputTypes` = node.outputs[].type. */
export function pickPreviewSlot(outputTypes) {
    const types = (outputTypes || []).map((t) => String(t || "").toUpperCase());
    for (const kind of ["IMAGE", "MASK"]) {
        const slot = types.indexOf(kind);
        if (slot >= 0) return { slot, kind };
    }
    return null;
}

/**
 * Build the prompt for "run this node".
 * @param prompt      app.graphToPrompt().output (not mutated)
 * @param targetIds   execution ids of the node ("5", or "12:3" inside a subgraph)
 * @param opts        {outputTypes: string[], isOutputNode: boolean}
 * @returns {prompt, targets, previewIds} or {error}
 */
export function buildRunNodePrompt(prompt, targetIds, opts = {}) {
    const ids = (targetIds || []).map(String).filter((id) => prompt && prompt[id]);
    if (!ids.length) return { error: "not-in-prompt" };
    const pruned = prunePrompt(prompt, upstreamClosure(prompt, ids));
    if (opts.isOutputNode) return { prompt: pruned, targets: ids, previewIds: [] };
    const pick = pickPreviewSlot(opts.outputTypes);
    if (!pick) return { error: "no-preview-output" };
    const previewIds = [];
    ids.forEach((id, i) => {
        const pid = `${PREVIEW_PREFIX}${i}`;
        let src = [id, pick.slot];
        if (pick.kind === "MASK") {
            const mid = `${PREVIEW_PREFIX}mask_${i}`;
            pruned[mid] = { class_type: "MaskToImage", inputs: { mask: src }, _meta: { title: "C2C run: mask" } };
            src = [mid, 0];
        }
        pruned[pid] = { class_type: "PreviewImage", inputs: { images: src }, _meta: { title: "C2C run: preview" } };
        previewIds.push(pid);
    });
    return { prompt: pruned, targets: previewIds, previewIds };
}

/**
 * Execution-id prefixes ("", "12:", "12:7:") of every place `graph` is instantiated under `rootGraph`.
 * Walks subgraph nodes (`node.subgraph`); one subgraph definition used twice yields two prefixes.
 */
export function subgraphPrefixes(rootGraph, graph, _prefix = "", _depth = 0) {
    if (graph === rootGraph && _depth === 0) return [""];
    const out = [];
    if (!rootGraph || _depth > 32) return out;
    for (const n of rootGraph._nodes || rootGraph.nodes || []) {
        const sg = n?.subgraph;
        if (!sg) continue;
        const p = `${_prefix}${n.id}:`;
        if (sg === graph) out.push(p);
        out.push(...subgraphPrefixes(sg, graph, p, _depth + 1));
    }
    return out;
}
