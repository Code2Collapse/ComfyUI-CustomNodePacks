/**
 * The exact frames an IMAGE input will receive: runs only what feeds that input, with a temporary preview at the end
 * (the prompt builder of "Run this node (C2C)"). The graph is not changed and seeds are not advanced.
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { buildRunNodePrompt, subgraphPrefixes } from "../_c2c_run_node_core.js";
import { originLink } from "./frame_finder.mjs";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Resolves to a frame source (see findUpstreamFrameSource); throws an Error with a readable message. */
export async function runInputFrames(node, inputName = "image") {
    const from = originLink(node, node.inputs?.find((i) => i.name === inputName));
    if (!from) throw new Error(`Nothing is connected to the ${inputName} input.`);
    const prefix = subgraphPrefixes(app.rootGraph ?? app.graph, from.node.graph)[0];
    const { output, workflow } = await app.graphToPrompt();
    const built = buildRunNodePrompt(output, [`${prefix ?? ""}${from.node.id}`], {
        outputTypes: (from.node.outputs || []).map((_, i) => (i === from.slot ? "IMAGE" : "")),   // this output only
    });
    if (built.error) throw new Error("The node that feeds this input is muted or bypassed, so it cannot run.");
    const res = await api.queuePrompt(0, { output: built.prompt, workflow }, { partialExecutionTargets: built.targets });
    const id = res?.prompt_id;
    if (!id) throw new Error("ComfyUI did not accept the run. See the error on the node.");
    for (;;) {
        await sleep(600);
        const r = await api.fetchApi(`/history/${id}`);
        const entry = r.ok ? (await r.json())[id] : null;
        if (!entry) {
            // deleted from the queue before it ran: it will never reach the history
            const q = await (await api.fetchApi("/queue")).json();
            const waiting = [...(q.queue_running || []), ...(q.queue_pending || [])].some((e) => e?.[1] === id);
            if (waiting || (await (await api.fetchApi(`/history/${id}`)).json())[id]) continue;
            throw new Error("The run was cancelled.");
        }
        const images = entry.outputs?.[built.previewIds[0]]?.images || [];
        if (!images.length) {
            const why = entry.status?.messages?.find((m) => m[0] === "execution_error")?.[1]?.exception_message;
            throw new Error(`The run stopped before it reached this input. ${why?.trim() || "See the error on the node."}`);
        }
        const urls = images.map((im) => api.apiURL(`/view?filename=${encodeURIComponent(im.filename)}` +
            `&subfolder=${encodeURIComponent(im.subfolder || "")}&type=${encodeURIComponent(im.type || "temp")}`));
        return { kind: "run", count: urls.length, width: 0, height: 0, url: (i) => urls[i], sampled: false, note: "" };
    }
}
