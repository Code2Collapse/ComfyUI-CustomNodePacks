/**
 * c2c_latent_stats_ui.js — L9.422 Q2 UI for LatentStatsNormalizerC2C ("Latent Stats Normalizer (C2C)").
 *
 *  - Shows an amber `EXP` badge (experimental, default passthrough when strength=0).
 *  - Emphasises/labels the optional `reference` input socket only when `reference_mode === "reference_latent"`.
 *  - Renders a compact `frames_clamped` bar + `max_mean_drift before -> after` chip when executed
 *    (reads `ui.report` / `ui.text` or future `ui` payloads cleanly).
 *
 * Zero INPUT_TYPES mutation, non-serialized DOM widget, zero ctx.shadowBlur.
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";

const NODE_TYPE = "LatentStatsNormalizerC2C";
const STYLE_ID = "c2c-latent-stats-ui-v1";

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-lsn{display:flex;flex-direction:column;gap:5px;padding:6px 8px;border-radius:7px;box-sizing:border-box;
  background:var(--cu-panel);border:1px solid rgba(225,29,72,.26);color:var(--cu-ink);
  font:500 11px/1.35 var(--cu-font-ui,system-ui,sans-serif);width:100%}
.c2c-lsn__row{display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap}
.c2c-lsn__hdr{font:700 11px/1 var(--cu-font-mono,ui-monospace,monospace);letter-spacing:.06em;text-transform:uppercase;color:var(--cu-series-4)}
.c2c-lsn__pill{padding:2px 6px;border-radius:4px;font:700 11px/1.1 var(--cu-font-mono,ui-monospace,monospace);
  background:var(--cu-raised);color:var(--cu-ink)}
.c2c-lsn__pill--exp{background:rgba(245,194,107,.16);color:var(--cu-warn);border:1px solid rgba(245,194,107,.55)}
.c2c-lsn__pill--ok{background:rgba(110,201,155,.16);color:var(--cu-ok)}
.c2c-lsn__pill--ref{background:rgba(225,29,72,.26);color:var(--cu-ink)}
.c2c-lsn__bar{height:6px;border-radius:3px;background:var(--cu-sunken);overflow:hidden;width:100%}
.c2c-lsn__fill{height:100%;width:0%;background:var(--cu-accent);transition:width .15s ease}
.c2c-lsn__meta{font:500 11px/1.3 var(--cu-font-mono,ui-monospace,monospace);color:var(--cu-ink-soft)}
`;
    document.head.appendChild(s);
}

const getW = (node, name) => (node.widgets || []).find((w) => w && w.name === name) || null;

function attach(node) {
    if (node.__c2cLsnUI) return;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "c2c-lsn";
    root.addEventListener("pointerdown", (e) => e.stopPropagation());

    const row = document.createElement("div");
    row.className = "c2c-lsn__row";
    const hdr = document.createElement("span");
    hdr.className = "c2c-lsn__hdr";
    hdr.textContent = "Latent Drift Clamp";
    const pills = document.createElement("div");
    pills.style.display = "flex";
    pills.style.gap = "4px";
    const expPill = document.createElement("span");
    expPill.className = "c2c-lsn__pill c2c-lsn__pill--exp";
    expPill.textContent = "EXP";
    const modePill = document.createElement("span");
    modePill.className = "c2c-lsn__pill";
    modePill.textContent = "early_frames";
    pills.append(expPill, modePill);
    row.append(hdr, pills);

    const bar = document.createElement("div");
    bar.className = "c2c-lsn__bar";
    bar.style.display = "none";
    const fill = document.createElement("div");
    fill.className = "c2c-lsn__fill";
    bar.appendChild(fill);

    const meta = document.createElement("div");
    meta.className = "c2c-lsn__meta";
    meta.style.display = "none";

    root.append(row, bar, meta);

    const sync = () => {
        const mode = String(getW(node, "reference_mode")?.value || "early_frames");
        const isRef = mode === "reference_latent";
        const refIn = (node.inputs || []).find((i) => i && i.name === "reference");
        if (refIn) {
            refIn.label = isRef ? "reference (active)" : (refIn.link != null ? "reference (unused in early_frames)" : "reference (reference_latent only)");
            refIn.color_off = isRef ? "rgb(225, 29, 72)" : "rgb(47, 37, 45)";
            refIn.color_on = "rgb(255, 77, 106)";
        }
        const rfW = getW(node, "ref_frames");
        if (rfW) {
            rfW.disabled = isRef;
        }
        modePill.textContent = isRef ? "REF LATENT" : "EARLY FRAMES";
        modePill.className = "c2c-lsn__pill" + (isRef ? " c2c-lsn__pill--ref" : "");
        node.setDirtyCanvas?.(true, true);
    };

    const domW = node.addDOMWidget("c2c_lsn_hud", "div", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => (meta.style.display === "none" ? 36 : 68),
    });
    if (domW) domW.serialize = false;

    const rmW = getW(node, "reference_mode");
    if (rmW && !rmW.__c2cLsnHooked) {
        rmW.__c2cLsnHooked = true;
        const orig = rmW.callback;
        rmW.callback = function (...args) {
            const r = orig?.apply(this, args);
            sync();
            return r;
        };
    }

    node.__c2cLsnUI = {
        sync,
        onExecuted(out) {
            const raw = out?.report?.[0] ?? out?.text?.[0] ?? null;
            if (!raw) return;
            let j = null;
            try { j = typeof raw === "string" ? JSON.parse(raw) : raw; } catch (_) { return; }
            if (!j || typeof j !== "object") return;
            if (j.passthrough) {
                bar.style.display = "none";
                meta.style.display = "block";
                meta.textContent = "Passthrough (strength = 0)";
                return;
            }
            const frames = Math.max(1, Number(j.frames) || 1);
            const clamped = Math.max(0, Number(j.frames_clamped) || 0);
            const pct = Math.min(100, Math.round((clamped / frames) * 100));
            bar.style.display = "block";
            fill.style.width = `${pct}%`;
            const b = Number(j.max_mean_drift_before);
            const a = Number(j.max_mean_drift_after);
            const driftTxt = Number.isFinite(b) && Number.isFinite(a)
                ? ` · drift ${b.toFixed(3)} → ${a.toFixed(3)}`
                : "";
            meta.style.display = "block";
            meta.textContent = `Clamped ${clamped}/${frames} f (${pct}%)${driftTxt}`;
            node.setDirtyCanvas?.(true, true);
        },
    };
    sync();
}

app.registerExtension({
    name: "C2C.LatentStatsNormalizerUI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE) return;
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            attach(this);
            return r;
        };
        const origCfg = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origCfg?.apply(this, arguments);
            attach(this);
            this.__c2cLsnUI?.sync();
            return r;
        };
        const origExec = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (out) {
            const r = origExec?.apply(this, arguments);
            this.__c2cLsnUI?.onExecuted(out);
            return r;
        };
    },
});
