/** L9.526 lazy stub — loads js/lib/c2c_ai_workflow_builder.mjs on first command/hotkey open. */
import { app } from "../../scripts/app.js";

const openBuilderDialog = (...a) => import("./lazy/c2c_ai_workflow_builder.mjs").then((m) => m.openBuilderDialog(...a));

app.registerExtension({
    name: "C2C.AIWorkflowBuilder",
    commands: [{
        id: "c2c.ai.buildWorkflow",
        label: "C2C: Build workflow from description (AI)",
        icon: "pi pi-sparkles",
        function: openBuilderDialog,
    }],
    keybindings: [{
        combo: { key: "b", ctrl: true, alt: true },
        commandId: "c2c.ai.buildWorkflow",
    }],
});

window.__c2cBuildWorkflow = openBuilderDialog;
