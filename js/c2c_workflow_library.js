/** L9.526 lazy stub — loads js/lib/c2c_workflow_library.mjs on first open. */
import { app } from "../../scripts/app.js";

let _modP = null;
const _load = () => (_modP || (_modP = import("./lazy/c2c_workflow_library.mjs")));
const _open = (...a) => _load().then((m) => m.open(...a));
const _close = (...a) => (_modP ? _modP.then((m) => m.close(...a)) : undefined);

app.registerExtension({
    name: "C2C.WorkflowLibrary",
    setup() {
        let tries = 0;
        const tryReg = () => {
            if (!window.C2COmniBar || typeof window.C2COmniBar.register !== "function") {
                if (++tries < 40) setTimeout(tryReg, 250);
                return;
            }
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "c2c-ob-btn";
            btn.textContent = "Library";
            btn.title = "Open C2C Workflow Library";
            btn.addEventListener("click", () => _open());
            window.C2COmniBar.register({ section: "tools", id: "c2c-workflow-library", order: 25, element: btn });
        };
        tryReg();
        window.__C2C_LIBRARY__ = { open: _open, close: _close };
    },
});
