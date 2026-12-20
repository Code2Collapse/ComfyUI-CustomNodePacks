/**
 * C2C Fold Unused Outputs (AusBoss+ Canvas UX)
 * Right-click any node with 4+ outputs -> "C2C: Fold unused outputs" (or "Unfold all outputs").
 * Temporarily hides unlinked output slots to keep busy VFX nodes (like MaskOpsMEC) super clean;
 * state is non-destructive and restores all slots automatically on unfold or before workflow copy.
 */
import { app } from "../../scripts/app.js";

const PROP = "c2c_outputs_folded";
const STASH = "__c2cFoldedOutputs";

function foldUnused(node) {
    if (!node || !Array.isArray(node.outputs) || node.outputs.length < 2) return;
    if (node[STASH]) return;
    const saved = [];
    const kept = [];
    node.outputs.forEach((out, idx) => {
        const linked = Array.isArray(out?.links) && out.links.length > 0;
        saved.push({ idx, out });
        if (linked || idx === 0) kept.push({ idx, out });
    });
    if (kept.length === node.outputs.length) return;
    node[STASH] = saved;
    // Remap active link origin_slot indices safely
    const graph = node.graph || app.graph;
    const oldToNew = new Map();
    kept.forEach((k, newIdx) => oldToNew.set(k.idx, newIdx));
    node.outputs = kept.map((k) => k.out);
    for (const k of kept) {
        const newSlot = oldToNew.get(k.idx);
        for (const lid of k.out.links || []) {
            const lk = graph?.links?.get ? graph.links.get(lid) : graph?.links?.[lid];
            if (lk && lk.origin_id === node.id) lk.origin_slot = newSlot;
        }
    }
    node.properties = node.properties || {};
    node.properties[PROP] = true;
    const sz = node.computeSize?.();
    if (sz && node.size) node.setSize([node.size[0], Math.min(node.size[1], sz[1])]);
    node.setDirtyCanvas?.(true, true);
}

function unfoldAll(node) {
    const saved = node?.[STASH];
    if (!saved) return;
    const graph = node.graph || app.graph;
    node.outputs = saved.map((s) => s.out);
    saved.forEach((s, origIdx) => {
        for (const lid of s.out.links || []) {
            const lk = graph?.links?.get ? graph.links.get(lid) : graph?.links?.[lid];
            if (lk && lk.origin_id === node.id) lk.origin_slot = origIdx;
        }
    });
    delete node[STASH];
    if (node.properties) node.properties[PROP] = false;
    const sz = node.computeSize?.();
    if (sz && node.size) node.setSize([node.size[0], Math.max(node.size[1], sz[1])]);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "C2C.FoldOutputs",
    beforeRegisterNodeDef(nodeType) {
        const P = nodeType.prototype;
        if (P.__c2cFoldOutputsPatched) return;
        P.__c2cFoldOutputsPatched = true;
        const origMenu = P.getExtraMenuOptions;
        P.getExtraMenuOptions = function (_, options) {
            const r = origMenu?.apply(this, arguments);
            const total = this[STASH]?.length ?? this.outputs?.length ?? 0;
            if (total >= 4) {
                const isFolded = !!this[STASH];
                options.push(null, {
                    content: isFolded ? `C2C: Unfold all outputs (${total})` : `C2C: Fold unused outputs (${total})`,
                    callback: () => (isFolded ? unfoldAll(this) : foldUnused(this)),
                });
            }
            return r;
        };
        const origSer = P.serialize;
        if (typeof origSer === "function") {
            P.serialize = function () {
                const wasFolded = !!this[STASH];
                if (wasFolded) unfoldAll(this);
                try { return origSer.apply(this, arguments); }
                finally { if (wasFolded) foldUnused(this); }
            };
        }
    },
});
