/**
 * c2c_ai_settings.js — Settings & first-run wizard for the C2C AI spine (lazy stub, L9.526).
 *
 * Registers the hidden setting, command `C2C.AI.SetupWizard`, OmniTool `ai-settings`,
 * Ctrl+Alt+A right-dock shortcut, first-run toast check, and `window.__C2C_AI_SETTINGS__`
 * synchronously at boot; the wizard and settings UI live in js/lazy/c2c_ai_settings.mjs.
 */
import { app } from "../../scripts/app.js";
import { mountOmniTool } from "./lazy/c2c_omni_tool.mjs";
import { lazyModule } from "./_c2c_lazy.js";

const SETTING_FIRSTRUN = "c2c.ai.firstRunCompleted";

// Tiny GET helper for the first-run toast check so boot never imports the heavy body.
async function apiGet(url) {
    const r = await fetch(url, { method: "GET", headers: { "Content-Type": "application/json" } });
    const j = await r.json().catch(() => ({}));
    if (!j.success) throw new Error(j.message || `GET ${url} failed`);
    return j.data;
}

const _load = () => lazyModule("./lazy/c2c_ai_settings.mjs");
const runFirstRunWizard = () => _load().then((m) => m.runFirstRunWizard()).catch((exc) => {
    console.error("[c2c.ai] runFirstRunWizard failed:", exc);
});
const openRightDock = () => _load().then((m) => m.openRightDock()).catch((exc) => {
    console.error("[c2c.ai] openRightDock failed:", exc);
    return null;
});

// Global Ctrl+Alt+A keyboard toggle. Registered once at module load —
// guard with a flag so re-imports don't stack listeners.
if (!window.__C2C_AI_DOCK_HOTKEY__) {
    window.__C2C_AI_DOCK_HOTKEY__ = true;
    window.addEventListener("keydown", (ev) => {
        // Ignore when typing into a text field — the shortcut must not
        // steal characters from a prompt textarea.
        const t = ev.target;
        const tag = (t && t.tagName) || "";
        const editable =
            tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" ||
            (t && t.isContentEditable);
        if (editable) return;
        if (ev.ctrlKey && ev.altKey && !ev.shiftKey && !ev.metaKey &&
            (ev.key === "a" || ev.key === "A")) {
            ev.preventDefault();
            openRightDock();
        }
    }, true);
}

// ============================================================ registration
app.registerExtension({
    name: "c2c.ai.settings",
    settings: [
        { id: SETTING_FIRSTRUN, name: "C2C ▸ AI ▸ First-run completed",
          type: "hidden", defaultValue: false },
    ],
    // L9.15: the wizard is one command away (ComfyUI's command list / the C2C palette) instead of popping up
    commands: [{
        id: "C2C.AI.SetupWizard",
        label: "C2C AI: set up providers",
        icon: "pi pi-sparkles",
        function: () => runFirstRunWizard().catch(console.error),
    }],
    async setup() {
        // Moved OUT of the sidebar into OmniPill's "AI Assist" section.
        try {
            mountOmniTool({
                id: "ai-settings",
                title: "C2C AI Backends",
                label: "AI Setup",
                icon: "⚙️",
                section: "ai",
                order: 10,
                width: 560,
                height: 640,
                build: (body) => {
                    body.textContent = "Loading…";
                    _load()
                        .then((m) => m.buildSettingsView(body))
                        .catch(() => { body.textContent = "Failed to load C2C AI settings."; });
                },
            });
        } catch (exc) {
            console.warn("[c2c.ai.settings] OmniPill registration failed:", exc);
        }

        // First-run wizard — only if backends are empty AND user hasn't dismissed
        try {
            const cfg = await apiGet("/c2c/ai/config");
            const completed = app.ui?.settings?.getSettingValue(SETTING_FIRSTRUN, false);
            if (!completed && !cfg.first_run_completed) {
                // L9.15 (owner): the wizard used to open as a full-screen modal 1.5 s after EVERY fresh load until
                // dismissed, covering the canvas and the node under the cursor. Now: one non-blocking toast per
                // browser profile; the wizard runs from the command "C2C AI: set up providers" (or AI settings ->
                // Re-run wizard).
                let shown = false;
                try { shown = localStorage.getItem("c2c.ai.setupHintShown") === "1"; } catch { /* private mode */ }
                if (!shown) {
                    try { localStorage.setItem("c2c.ai.setupHintShown", "1"); } catch { /* best effort */ }
                    setTimeout(() => {
                        try {
                            app.extensionManager?.toast?.add?.({
                                severity: "info",
                                summary: "C2C AI is not set up",
                                detail: "To use the AI features, add a provider or a local model: run the command "
                                    + "\"C2C AI: set up providers\" (Ctrl+K in the C2C palette, or ComfyUI's "
                                    + "command list).",
                                life: 9000,
                            });
                        } catch { /* no toast service: stay quiet */ }
                    }, 1500);
                }
            }
        } catch (exc) {
            console.warn("[c2c.ai.settings] firstrun check failed:", exc);
        }
    },
});

// expose for other JS that wants to re-trigger the wizard or pop the dock
window.__C2C_AI_SETTINGS__ = { runFirstRunWizard, openRightDock };
