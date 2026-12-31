/**
 * C2C Live Run Timer & 1-Click Free VRAM Pill (AusBoss+ Canvas UX)
 * - Displays crisp elapsed/last execution time badge (e.g. "0.42s" / "⏱ 12.4s") above nodes during & after execution.
 * - Adds a subtle Lone-Wolf "Free VRAM" button to the ComfyUI menu bar to unload models & purge CUDA cache in 1 click.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SETTING = "c2c.canvas.runTimer";
const timings = new Map(); // nodeIdStr -> { start: number|null, lastMs: number|null }
let activeId = null;

function timerEnabled() {
    try { return app?.ui?.settings?.getSettingValue?.(SETTING) !== false; } catch (_e) { return true; }
}

function fmtMs(ms) {
    if (ms < 1000) return `${Math.round(ms)}ms`;
    if (ms < 60000) return `${(ms / 1000).toFixed(2)}s`;
    const m = Math.floor(ms / 60000);
    const s = ((ms % 60000) / 1000).toFixed(1);
    return `${m}m ${s}s`;
}

function finishActive() {
    if (!activeId) return;
    const t = timings.get(activeId);
    if (t && t.start != null) {
        t.lastMs = Math.max(1, performance.now() - t.start);
        t.start = null;
    }
    activeId = null;
}

function installEvents() {
    if (globalThis.__c2cRunTimerWired) return;
    globalThis.__c2cRunTimerWired = true;
    api.addEventListener("executing", (ev) => {
        finishActive();
        const raw = ev?.detail;
        const id = raw != null ? String(raw).split(":").pop() : null;
        if (id) {
            activeId = id;
            const prev = timings.get(id) || { start: null, lastMs: null };
            prev.start = performance.now();
            timings.set(id, prev);
        }
        app.canvas?.setDirty?.(true, false);
    });
    api.addEventListener("execution_error", () => { finishActive(); app.canvas?.setDirty?.(true, false); });
    api.addEventListener("execution_interrupted", () => { finishActive(); app.canvas?.setDirty?.(true, false); });
}

function mountFreeVramButton() {
    if (document.getElementById("c2c-free-vram-btn")) return;
    const host = document.querySelector(".comfyui-menu-right, .actionbar-container, .comfy-menu");
    if (!host) return;
    const btn = document.createElement("button");
    btn.id = "c2c-free-vram-btn";
    btn.type = "button";
    btn.textContent = "Free VRAM";
    btn.title = "Unload models and purge GPU VRAM & RAM cache (C2C)";
    btn.style.cssText = "border:1px solid rgba(225, 29, 72,0.45);background:rgba(18,16,32,0.92);color:var(--cu-ink);"
        + "border-radius:6px;padding:4px 9px;font:600 11px ui-monospace,monospace;cursor:pointer;margin:0 4px;"
        + "transition:border-color .12s,background .12s;";
    btn.addEventListener("pointerenter", () => { btn.style.borderColor = "var(--cu-accent)"; btn.style.background = "rgba(225, 29, 72,0.2)"; });
    btn.addEventListener("pointerleave", () => { btn.style.borderColor = "rgba(225, 29, 72,0.45)"; btn.style.background = "rgba(18,16,32,0.92)"; });
    btn.addEventListener("click", async () => {
        btn.disabled = true;
        const orig = btn.textContent;
        btn.textContent = "Freeing…";
        try {
            await api.fetchApi("/free", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ unload_models: true, free_memory: true }),
            });
            btn.textContent = "VRAM Freed ✓";
            app.extensionManager?.toast?.add?.({ severity: "success", summary: "C2C", detail: "Models unloaded & VRAM freed.", life: 2500 });
        } catch (err) {
            btn.textContent = "Failed";
            console.warn("[C2C Free VRAM]", err);
        } finally {
            setTimeout(() => { btn.textContent = orig; btn.disabled = false; }, 1400);
        }
    });
    host.prepend(btn);
}

app.registerExtension({
    name: "C2C.RunTimerAndVRAM",
    settings: [
        {
            id: SETTING,
            name: "C2C › Canvas › Per-node run timer badge",
            category: ["C2C", "Canvas", SETTING],
            tooltip: "Show live elapsed time and last execution duration above each node.",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        installEvents();
        mountFreeVramButton();
        setTimeout(mountFreeVramButton, 1500);
    },
    beforeRegisterNodeDef(nodeType) {
        const P = nodeType.prototype;
        if (P.__c2cRunTimerPatched) return;
        P.__c2cRunTimerPatched = true;
        const origDraw = P.onDrawForeground;
        P.onDrawForeground = function (ctx) {
            const r = origDraw?.apply(this, arguments);
            if (!timerEnabled() || this.flags?.collapsed) return r;
            const t = timings.get(String(this.id));
            if (!t) return r;
            const running = t.start != null;
            const ms = running ? (performance.now() - t.start) : t.lastMs;
            if (ms == null) return r;
            const text = running ? `⏱ ${fmtMs(ms)}` : fmtMs(ms);
            ctx.save();
            ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
            const tw = ctx.measureText(text).width + 10;
            const x = Math.max(4, (this.size?.[0] || 180) - tw - 6);
            const titleH = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
            const hasBadges = Array.isArray(this.badges) && this.badges.length > 0;
            const y = hasBadges ? (-titleH - 22 - 16) : (-titleH - 16);
            ctx.fillStyle = running ? "rgba(225, 29, 72, 0.9)" : "rgba(14, 14, 24, 0.86)";
            ctx.strokeStyle = running ? "rgb(212, 180, 255)" : "rgba(225, 29, 72, 0.4)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect?.(x, y, tw, 14, 4) ?? ctx.rect(x, y, tw, 14);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = running ? "rgb(255, 255, 255)" : "rgb(200, 201, 226)";
            ctx.fillText(text, x + 5, y + 10.5);
            ctx.restore();
            if (running) this.setDirtyCanvas?.(true, false);
            return r;
        };
    },
});
