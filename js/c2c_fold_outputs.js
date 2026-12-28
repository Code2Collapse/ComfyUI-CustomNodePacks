/**
 * C2C Fold Unused Outputs (AusBoss+ Canvas UX)
 * Right-click any node with 4+ outputs -> "C2C: Fold unused outputs" (or "Unfold all outputs").
 *
 * Uses index-safe slot hiding (`_c2c_slot_visibility.js`): NEVER splices `node.outputs` and NEVER
 * mutates `link.origin_slot`, so queued prompts, subgraphs, undo, and copy/paste always read the real
 * output indices.
 */
import { app } from "../../scripts/app.js";
import { computeFoldedOutputs, installSlotHiding } from "./_c2c_slot_visibility.js";

const PROP = "c2c_outputs_folded";

function applyFold(node) {
    if (!node || node.comfyClass === "MaskOpsMEC") return;
    const st = installSlotHiding(node, (n) => (
        n.properties?.[PROP] ? computeFoldedOutputs(n) : { hiddenIn: new Set(), hiddenOut: new Set() }
    ));
    st?.refresh();
    if (!node.properties?.[PROP]) return;
    const sz = node.computeSize?.();
    if (sz && node.size) node.setSize([node.size[0], Math.min(node.size[1], sz[1])]);
}

app.registerExtension({
    name: "C2C.FoldOutputs",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const P = nodeType.prototype;
        if (P.__c2cFoldOutputsPatched) return;
        P.__c2cFoldOutputsPatched = true;
        const isMaskOps = nodeData?.name === "MaskOpsMEC";

        const origMenu = P.getExtraMenuOptions;
        P.getExtraMenuOptions = function (_, options) {
            const r = origMenu?.apply(this, arguments);
            if (this.comfyClass === "MaskOpsMEC") {
                options?.push?.(null, {
                    content: "C2C: Unpin optional sockets",
                    callback: () => this.__c2cMaskOpsUnpinAll?.(),
                });
                return r;
            }
            const total = this.outputs?.length ?? 0;
            if (total >= 4) {
                const isFolded = !!this.properties?.[PROP];
                options?.push?.(null, {
                    content: isFolded ? `C2C: Unfold all outputs (${total})` : `C2C: Fold unused outputs (${total})`,
                    callback: () => {
                        this.properties = this.properties || {};
                        this.properties[PROP] = !isFolded;
                        applyFold(this);
                        if (isFolded) {
                            const sz = this.computeSize?.();
                            if (sz && this.size) this.setSize([this.size[0], Math.max(this.size[1], sz[1])]);
                        }
                    },
                });
            }
            return r;
        };

        if (isMaskOps) return;

        const origCfg = P.onConfigure;
        P.onConfigure = function (...a) {
            const r = origCfg?.apply(this, a);
            if (this.properties?.[PROP]) queueMicrotask(() => applyFold(this));
            return r;
        };

        const origConn = P.onConnectionsChange;
        P.onConnectionsChange = function (...a) {
            const r = origConn?.apply(this, a);
            if (this.properties?.[PROP]) queueMicrotask(() => applyFold(this));
            return r;
        };

        const origAdded = P.onAdded;
        P.onAdded = function (...a) {
            const r = origAdded?.apply(this, a);
            if (this.properties?.[PROP]) queueMicrotask(() => applyFold(this));
            return r;
        };
    },
});
