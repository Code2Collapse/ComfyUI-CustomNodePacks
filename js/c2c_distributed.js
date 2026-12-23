// C2C Distributed: show GPU inventory, sequence-parallel + L9.544 split-model offload plan on the node.
// Same report pattern as AV Handles: a DOM widget, last report kept in node.properties so a reopened workflow
// (or a cached rerun, which sends no new report) still shows it. Works in classic canvas and Nodes 2.0.
import { app } from "../../scripts/app.js";

const NODES = {
    C2CGPUInventory: { key: "c2c_dist_report", empty: "Run to list the GPUs and the multi-GPU modes this machine can run.", height: 240 },
    C2CSequenceParallel: { key: "c2c_dist_report", empty: "Run once to see the GPU plan (Ulysses x Ring + Split-model offload).", height: 150, splitPills: true },
    C2CParallelVAEDecode: { key: "c2c_dist_report", empty: "Run once to see the Parallel VAE Decode GPU split report.", height: 110 },
    C2CExpertPipeline: { key: "c2c_dist_report", empty: "Run once to see the Expert Pipeline GPU schedule.", height: 120 },
};

function paint(el, text) {
    const t = String(text || "");
    const err = /error|failed|mismatch|device-side|different devices/i.test(t);
    const warn = /\[no \]|not usable|nothing to split|unsupported|one gpu|left in place|pass-through|nothing moved|stayed on|stays on|could not move/i.test(t);
    const col = err
        ? "var(--c2c-danger, #ff2a4b)"
        : warn
            ? "var(--c2c-warn, #d9a962)"
            : "var(--c2c-mauve, #f43f5e)";
    el.style.borderLeft = `3px solid ${col}`;
}

const EMPTY_HEIGHT = 44;

function reportHeight(node, textEl, spec) {
    const pillsH = spec.splitPills ? 26 : 0;
    if (textEl.textContent === spec.empty) return Math.min(EMPTY_HEIGHT + pillsH, spec.height + pillsH);
    const lines = textEl.textContent.split(/\r?\n/).reduce((n, l) => n + Math.max(1, Math.ceil(l.length / 44)), 0);
    return Math.max(EMPTY_HEIGHT, Math.min(spec.height, lines * 15 + 14)) + pillsH;
}

function refit(node) {
    if (app.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled", false)) return;
    try { node.setSize([node.size[0], node.computeSize()[1]]); } catch { /* */ }
    node.setDirtyCanvas?.(true, true);
}

function makePill(label, tone = "dim") {
    const span = document.createElement("span");
    const styles = {
        violet: "border:1px solid rgba(251, 113, 133,.55);background:rgba(251, 113, 133,.14);color:#ddd6fe;",
        crimson: "border:1px solid rgba(255,42,75,.55);background:rgba(255,42,75,.14);color:#ffb3c1;",
        dim: "border:1px solid var(--c2c-border, #241b3b);background:var(--c2c-bg2, #05040a);color:var(--c2c-sub, #b4acc9);",
    };
    span.style.cssText = "display:inline-flex;align-items:center;padding:1px 6px;border-radius:4px;"
        + "font:600 10px/1.3 ui-monospace,monospace;white-space:nowrap;" + (styles[tone] || styles.dim);
    span.textContent = label;
    return span;
}

function updateSplitPills(node, pillsEl) {
    if (!pillsEl) return;
    const getW = (name) => (node.widgets || []).find((w) => w?.name === name)?.value;
    const isLinked = (name) => !!(node.inputs || []).find((i) => i?.name === name && i.link != null);
    const dit = String(getW("dit_device") ?? "default");
    const off = String(getW("split_offload") ?? "off");
    const aux = [];
    if (isLinked("vae")) aux.push("VAE");
    if (isLinked("clip")) aux.push("CLIP");
    if (isLinked("sam_model")) aux.push("SAM");

    pillsEl.textContent = "";
    pillsEl.appendChild(makePill(`DiT: ${dit}`, dit !== "default" ? "violet" : "dim"));
    const offActive = off !== "off";
    const auxTxt = aux.length ? ` (${aux.join("+")})` : "";
    pillsEl.appendChild(makePill(`Offload: ${off}${auxTxt}`, offActive ? "crimson" : "dim"));
}

function ensureReport(node, spec) {
    if (node.__c2cDistReport) return node.__c2cDistReport;
    const wrap = document.createElement("div");
    wrap.style.cssText = "display:flex;flex-direction:column;gap:4px;width:100%;box-sizing:border-box;";

    let pillsEl = null;
    if (spec.splitPills) {
        pillsEl = document.createElement("div");
        pillsEl.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;align-items:center;";
        wrap.appendChild(pillsEl);
        updateSplitPills(node, pillsEl);
        for (const wName of ["dit_device", "split_offload"]) {
            const w = (node.widgets || []).find((x) => x?.name === wName);
            if (w && !w.__c2cDistPillHooked) {
                w.__c2cDistPillHooked = true;
                const origCb = w.callback;
                w.callback = function () {
                    const r = origCb?.apply(this, arguments);
                    updateSplitPills(node, pillsEl);
                    return r;
                };
            }
        }
    }

    const textEl = document.createElement("div");
    textEl.style.cssText = "font:11px/1.35 ui-monospace,monospace;white-space:pre-wrap;overflow:auto;"
        + `max-height:${spec.height}px;padding:4px 6px;border-radius:4px;`
        + "background:var(--c2c-bg3, #030206);color:var(--c2c-fg, #ece9f6);";
    textEl.textContent = node.properties?.[spec.key] || spec.empty;
    paint(textEl, textEl.textContent);
    wrap.appendChild(textEl);

    node.addDOMWidget(spec.key, "report", wrap, {
        serialize: false,
        hideOnZoom: false,
        getHeight: () => reportHeight(node, textEl, spec),
    });
    const rec = { wrap, textEl, pillsEl };
    node.__c2cDistReport = rec;
    return rec;
}

app.registerExtension({
    name: "C2C.Distributed.Report",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const spec = NODES[nodeData.name];
        if (!spec || nodeType.prototype.__c2cDistHooked) return;
        nodeType.prototype.__c2cDistHooked = true;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            ensureReport(this, spec);
            return r;
        };
        const onConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = onConnectionsChange?.apply(this, arguments);
            if (this.__c2cDistReport?.pillsEl) updateSplitPills(this, this.__c2cDistReport.pillsEl);
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            const rec = ensureReport(this, spec);
            if (rec.pillsEl) updateSplitPills(this, rec.pillsEl);
            if (this.properties?.[spec.key]) {
                rec.textEl.textContent = this.properties[spec.key];
                paint(rec.textEl, rec.textEl.textContent);
                refit(this);
            }
            return r;
        };
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            const r = onExecuted?.apply(this, arguments);
            const text = message?.text;
            if (text == null) return r;
            const rec = ensureReport(this, spec);
            if (rec.pillsEl) updateSplitPills(this, rec.pillsEl);
            rec.textEl.textContent = Array.isArray(text) ? text.join("\n") : String(text);
            paint(rec.textEl, rec.textEl.textContent);
            this.properties = this.properties || {};
            this.properties[spec.key] = rec.textEl.textContent;
            refit(this);
            return r;
        };
    },
});
