/**
 * C2C Preset Hub — full-screen modal (lazy stub, L9.526).
 *
 * Registers command `c2c.presetHub.open`, OmniBar chip `preset-hub`, and
 * `window.__C2C_PRESET_HUB__` synchronously at boot; the modal UI lives in
 * js/lazy/c2c_preset_modal.mjs and loads on first open.
 */

import { app } from "../../scripts/app.js";
import { lazyModule } from "./_c2c_lazy.js";

let _mod = null;
const _load = () => lazyModule("./lazy/c2c_preset_modal.mjs").then((m) => (_mod = m));
const open = (optsArg = {}) => _load().then((m) => m.open(optsArg)).catch(() => {});
const close = () => { if (_mod) _mod.close(); };

window.__C2C_PRESET_HUB__ = { open, close };

app.registerExtension({
    name: "c2c.preset.hub",
    async setup() {
        try {
            app.extensionManager?.registerCommand?.({
                id: "c2c.presetHub.open",
                label: "C2C: Open Preset Hub",
                function: () => open({ tab: "lexica" }),
            });
        } catch (exc) {
            console.warn("[c2c.preset.hub] command registration failed:", exc);
        }
        // OmniBar AI-section shortcut chip (public register API).
        try {
            const chip = document.createElement("button");
            chip.textContent = "🔍 Presets";
            chip.title = "Open the C2C Preset Hub";
            chip.style.cssText = "background:var(--c2c-bg2);color:var(--c2c-fg);border:1px solid var(--c2c-border);border-radius:5px;padding:3px 8px;cursor:pointer;font-size:11px";
            chip.onclick = () => open({ tab: "lexica" });
            window.C2COmniBar?.register?.({
                section: "ai",
                id: "preset-hub",
                order: 60,
                element: chip,
                onMode: (mode) => { chip.textContent = mode === "icon" ? "🔍" : "🔍 Presets"; },
            });
        } catch (exc) {
            console.warn("[c2c.preset.hub] omnibar chip registration failed:", exc);
        }
    },
});
