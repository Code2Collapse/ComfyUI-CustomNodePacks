/**
 * L9.410 idea 5 - node right-click "Run this node (C2C)": runs one node and only what feeds it.
 *
 * Non-compete: core "Queue Selected Output Nodes" (Comfy.QueueSelectedOutputNodes) only accepts OUTPUT_NODE
 * nodes. This entry covers the rest: it builds the API prompt with app.graphToPrompt() (subgraph ids "12:3" come
 * from the frontend itself), keeps the node's upstream closure, adds a temporary PreviewImage (MaskToImage first
 * for MASK) and queues it with api.queuePrompt. The user's graph is never changed; the preview shows in the
 * queue / assets panel. Seeds are not advanced (no afterQueued). Non-IMAGE/MASK nodes get an info toast.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { legacyNodeMenu } from "./_c2c_compat.js";
import { buildRunNodePrompt, subgraphPrefixes } from "./_c2c_run_node_core.js";

const LABEL = "Run this node (C2C)";

function _toast(severity, summary, detail) {
    try {
        app.extensionManager?.toast?.add({ severity, summary, detail, life: 5000 });
        return;
    } catch (_) { /* fall through */ }
    console.warn(`[C2C run node] ${summary}: ${detail}`);
}

async function runThisNode(node) {
    try {
        const graph = node.graph || app.canvas?.graph || app.graph;
        const prefixes = subgraphPrefixes(app.graph, graph);
        if (!prefixes.length) {
            _toast("warn", LABEL, "Could not locate this node's subgraph in the workflow. Open it from the root graph and retry.");
            return;
        }
        const ids = prefixes.map((p) => `${p}${node.id}`);
        const { output, workflow } = await app.graphToPrompt();
        const built = buildRunNodePrompt(output, ids, {
            outputTypes: (node.outputs || []).map((o) => o?.type),
            isOutputNode: !!node.constructor?.nodeData?.output_node,
        });
        if (built.error === "not-in-prompt") {
            _toast("info", LABEL, "This node is bypassed, muted or virtual (reroute/primitive), so it does not run. Un-bypass it (Ctrl+B) and retry.");
            return;
        }
        if (built.error === "no-preview-output") {
            _toast("info", LABEL, "Only nodes with an IMAGE or MASK output can be previewed. Connect a preview node to this output and use Queue Selected Output Nodes.");
            return;
        }
        await api.queuePrompt(0, { output: built.prompt, workflow }, { partialExecutionTargets: built.targets });
        _toast("success", LABEL, `Queued ${Object.keys(built.prompt).length} node(s)` +
            (ids.length > 1 ? ` for ${ids.length} instances of this subgraph.` : "."));
    } catch (e) {
        _toast("error", LABEL, String(e?.message || e).slice(0, 300));
    }
}

function _items(node) {
    if (!node) return [];
    return [null, { content: `▶ ${LABEL}`, callback: () => runThisNode(node) }];
}

function _merge(opts, node) {
    if (!Array.isArray(opts) || opts.some((o) => o && String(o.content || "").includes(LABEL))) return opts;
    opts.push(..._items(node));
    return opts;
}

app.registerExtension({
    name: "c2c.run_this_node",
    getNodeMenuItems(node) { return _items(node); },
    async setup() { legacyNodeMenu("run_this_node", _merge); },
});
