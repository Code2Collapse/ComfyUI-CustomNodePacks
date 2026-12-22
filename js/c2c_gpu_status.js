/** L9.526 lazy stub — loads js/lib/c2c_gpu_status.mjs on first open or software-renderer probe. */
import { app } from "../../scripts/app.js";

export const openGpuStatusDialog = (...a) => import("./lazy/c2c_gpu_status.mjs").then((m) => m.openGpuStatusDialog(...a));
export const onSoftwareProbeResult = (...a) => import("./lazy/c2c_gpu_status.mjs").then((m) => m.onSoftwareProbeResult(...a));

if (!(app.extensions || []).some((e) => e?.name === "C2C.GpuStatus")) {
    app.registerExtension({
        name: "C2C.GpuStatus",
        commands: [{
            id: "C2C.gpu.status",
            label: "C2C: GPU & performance status",
            function: () => openGpuStatusDialog(),
        }],
    });
}
