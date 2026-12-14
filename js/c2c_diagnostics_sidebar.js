// C2C Diagnostics — sidebar tab (lazy stub, L9.526).
//
// Registers the sidebar tab `mec.diagnostics` and the `c2c.mask_integrity`
// api listener synchronously at boot; the heavy tab renderers and settings
// UI live in js/lazy/c2c_diagnostics_sidebar.mjs and load on first open.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { lazyModule } from "./_c2c_lazy.js";

const MASK_EVENT = "c2c.mask_integrity";

// Clipboard tab — purely client-side history of payloads our clipboard
// has copied during this tab's lifetime (mec_clipboard.js writes here).
window.__MEC_CLIPBOARD_HISTORY__ = window.__MEC_CLIPBOARD_HISTORY__ || [];

let _mod = null;
function _load() {
    return lazyModule("./lazy/c2c_diagnostics_sidebar.mjs").then((m) => (_mod = m));
}

app.registerExtension({
    name: "C2C.DiagnosticsSidebar",
    async setup() {
        try {
            app.extensionManager?.registerSidebarTab?.({
                id: "mec.diagnostics",
                icon: "pi pi-shield",
                title: "C2C Diagnostics",
                tooltip: "Code2Collapse — diagnostics, statistics, clipboard history, integrity & error patterns",
                type: "custom",
                render(el) {
                    el.textContent = "Loading…";
                    _load()
                        .then((m) => m.mountSidebar(el))
                        .catch(() => { el.textContent = "Failed to load C2C Diagnostics."; });
                },
            });
            // L9.302: one listener for the life of the page; only invokes the
            // lazy body if it is already loaded or a Masks tab is open.
            api.addEventListener(MASK_EVENT, () => {
                if (_mod) {
                    _mod.onMaskReport();
                } else if (document.querySelector('[data-c2c-tab="mask"]')) {
                    _load().then((m) => m.onMaskReport()).catch(() => {});
                }
            });
            console.log("[MEC.diagnostics] sidebar registered (id=mec.diagnostics)");
        } catch (e) {
            console.warn("[MEC.diagnostics] sidebar register failed:", e);
        }
    },
});
