/** L9.526 lazy stub — loads js/lib/c2c_workflow_diff.mjs on first open. */
import { app } from "../../scripts/app.js";

let _modP = null;
const _load = () => (_modP || (_modP = import("./lazy/c2c_workflow_diff.mjs")));
const _open = (...a) => _load().then((m) => m.open(...a));
const _close = (...a) => (_modP ? _modP.then((m) => m.close(...a)) : undefined);

function _buildSlot() {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "c2c-ob-btn";
    btn.textContent = "Diff";
    btn.title = "Compare workflows (C2C Workflow Diff)";
    btn.addEventListener("click", () => _open());
    return btn;
}

app.registerExtension({
    name: "C2C.WorkflowDiff",
    setup() {
        let tries = 0;
        const tryRegister = () => {
            if (!window.C2COmniBar) {
                if (++tries < 40) setTimeout(tryRegister, 200);
                return;
            }
            window.C2COmniBar.register({ section: "tools", id: "c2c-workflow-diff", order: 35, element: _buildSlot() });
        };
        tryRegister();
        window.C2CWorkflowDiff = { open: _open, close: _close };
    },
});
