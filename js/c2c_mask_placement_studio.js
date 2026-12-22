/** L9.526 lazy stub — loads js/lib/c2c_mask_placement_studio.mjs on first MaskPlacementMEC node/open. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
export async function openMaskPlacementStudio(node) { return (await import("./lazy/c2c_mask_placement_studio.mjs")).openMaskPlacementStudio(node); }
registerLazyNodeExtension({
    name: "C2C.MaskPlacementMatchMove",
    match: (d) => d?.name === "MaskPlacementMEC",
    load: () => import("./lazy/c2c_mask_placement_studio.mjs"),
    menuStub: (node, options) => options.push({ content: "Open Match-Move & Animation Studio (1/2/4-Point)", callback: () => openMaskPlacementStudio(node) }),
});
