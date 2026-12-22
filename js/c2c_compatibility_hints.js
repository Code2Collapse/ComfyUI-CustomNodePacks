/**
 * mec_compatibility_hints.js — Phase 6: Connection Compatibility Hints
 *
 * While the user is dragging a link out of an output slot, all input slots
 * across the graph that accept the source type are highlighted with a pulsing
 * green ring. Incompatible slots get a faded red ring. Helps new users learn
 * the data-type system at a glance.
 *
 * Type matching uses LiteGraph's compatibility rules:
 *  - Exact string match (case-insensitive).
 *  - Wildcard "*" matches anything.
 *  - Comma-separated lists ("IMAGE,LATENT") match any.
 *
 * Setting:
 *   mec.compatibility_hints.enabled — bool (default true)
 */

import { app } from "../../scripts/app.js";
import { getRuntime } from "./_c2c_runtime.js";
// Lite mode: this is an AMBIENT extension (no node depends on it), so in lite
// mode it must never register at all — its rAF loops, timers and draw hooks are
// then never installed. See _c2c_lite.js.
import { LITE } from "./_c2c_lite.js";

let _enabled = true;

function _normalizeType(t) {
    if (t === null || t === undefined) return [];
    if (typeof t !== "string") {
        if (Array.isArray(t)) return t.map(s => String(s).toUpperCase().trim());
        return [String(t).toUpperCase().trim()];
    }
    return t.split(",").map(s => s.toUpperCase().trim()).filter(Boolean);
}

function _typesCompatible(srcType, dstType) {
    const a = _normalizeType(srcType);
    const b = _normalizeType(dstType);
    if (a.includes("*") || b.includes("*")) return true;
    for (const x of a) for (const y of b) {
        if (x === y) return true;
    }
    return false;
}

function _patchCanvas() {
    if (!LGraphCanvas || typeof LGraphCanvas.prototype.drawNode !== "function") return;

    getRuntime().safePatch(LGraphCanvas.prototype, "drawNode", (origDraw) => function (node, ctx) {
        const result = origDraw.call(this, node, ctx);

        if (!_enabled) return result;
        const ci = this.connecting_node ? this : null;
        // LiteGraph exposes the connection-in-progress through:
        //   this.connecting_node, this.connecting_output, this.connecting_slot
        // (older versions use connecting_pos / connecting_input).
        const src      = this.connecting_node;
        const srcOut   = this.connecting_output;
        if (!src || !srcOut || src === node) return result;

        const srcType = srcOut.type;
        const inputs = node.inputs || [];
        if (inputs.length === 0) return result;

        for (let i = 0; i < inputs.length; i++) {
            const inp = inputs[i];
            if (!inp) continue;
            const compatible = _typesCompatible(srcType, inp.type);

            // Compute slot position in node-local coords, then transform.
            const pos = node.getConnectionPos
                ? node.getConnectionPos(true, i)
                : [node.pos[0], node.pos[1] + 10 + i * LiteGraph.NODE_SLOT_HEIGHT];

            ctx.save();
            // ctx is already in graph coords; pos is graph-coords from getConnectionPos.
            // Convert to ctx-local by subtracting node origin (because drawNode
            // translated ctx to node).
            const localX = pos[0] - node.pos[0];
            const localY = pos[1] - node.pos[1];

            const radius = compatible ? 9 : 7;
            ctx.beginPath();
            ctx.arc(localX, localY, radius, 0, Math.PI * 2);
            ctx.lineWidth = 2;
            if (compatible) {
                const t = (Date.now() % 800) / 800;          // 0..1 pulse
                const alpha = 0.5 + 0.5 * Math.sin(t * Math.PI * 2);
                // PERF: outer soft ring instead of ctx.shadowBlur per slot per frame
                ctx.lineWidth = 4;
                ctx.strokeStyle = `rgba(166, 227, 161, ${(alpha * 0.28).toFixed(2)})`;
                ctx.stroke();
                ctx.lineWidth = 2;
                ctx.strokeStyle = `rgba(166, 227, 161, ${alpha.toFixed(2)})`;
            } else {
                ctx.strokeStyle = "rgba(243, 139, 168, 0.35)";
            }
            ctx.stroke();
            ctx.restore();
        }
        void ci;  // reserved for future
        return result;
    }, { id: "hints.drawNode" });
}

function _setupRedrawWhileConnecting() {
    // While a link drag is in progress we want continuous redraws so the pulse
    // animates. PERF: the old version reran requestAnimationFrame(tick) FOREVER
    // (a permanent 60fps loop even when idle — pure wasted CPU, and many such
    // always-on loops across extensions stack up to peg a core). Now the loop
    // exists ONLY during an actual link drag: a pointerdown starts it, and tick
    // self-terminates the moment the drag ends or the tab is hidden.
    let _running = false;
    const tick = () => {
        const canvas = app.canvas;
        if (document.hidden || !_enabled || !canvas ||
            !canvas.connecting_node || !canvas.connecting_output) {
            _running = false;          // stop — no rescheduling while idle
            return;
        }
        try { canvas.setDirty(true, true); } catch { /* swallow */ }
        requestAnimationFrame(tick);
    };
    const start = () => { if (!_running) { _running = true; requestAnimationFrame(tick); } };
    // A link drag can only begin on a pointer press; only then do we spin up.
    window.addEventListener("pointerdown", () => { if (_enabled) start(); }, true);
}

app.registerExtension({
    name: "C2C.CompatibilityHints",
    settings: [
        {
            id: "mec.compatibility_hints.enabled",
            name: "Compatibility Hints: highlight matching slots",
            tooltip: "Pulse green rings around input slots that accept the link being dragged.",
            type: "boolean",
            defaultValue: true,
            onChange: (v) => { _enabled = !!v; },
        },
    ],
    async setup() {
        try {
            _enabled = app.ui.settings.getSettingValue("mec.compatibility_hints.enabled", true);
        } catch { _enabled = true; }

        _patchCanvas();
        _setupRedrawWhileConnecting();
        console.log("[MEC.CompatibilityHints] Loaded — drag a link to see compatible slots glow.");
    },
});
