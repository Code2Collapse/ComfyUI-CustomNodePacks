/**
 * L9.631: Lazy stub for FluidShotEncoderMEC & FluidShotDecoderMEC speed-ramp UI.
 * Heavy curve canvas + telemetry panel lives in js/lazy/c2c_fluid_ramp_ui.mjs.
 */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";

const TARGETS = new Set(["FluidShotEncoderMEC", "FluidShotDecoderMEC"]);

registerLazyNodeExtension({
    name: "C2C.FluidShotRampUI",
    match: (nodeData) => TARGETS.has(nodeData?.name),
    load: () => import("./lazy/c2c_fluid_ramp_ui.mjs"),
});
