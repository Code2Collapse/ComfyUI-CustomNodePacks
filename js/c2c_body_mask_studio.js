/** L9.526 lazy stub — loads js/lib/c2c_body_mask_studio.mjs on first FootAnchoredPoseAndMaskScaleMEC node/open. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
export async function openBodyMaskStudio(node) { return (await import("./lazy/c2c_body_mask_studio.mjs")).openBodyMaskStudio(node); }
registerLazyNodeExtension({
    name: "C2C.BodyMaskStudio",
    match: (d) => d?.name === "FootAnchoredPoseAndMaskScaleMEC",
    load: () => import("./lazy/c2c_body_mask_studio.mjs"),
    menuStub: (node, options) => options.push({ content: "Open Body-Mask Studio (Prompt-Free Find & Track)", callback: () => openBodyMaskStudio(node) }),
});
