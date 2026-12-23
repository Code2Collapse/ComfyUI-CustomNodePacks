/** L9.526 lazy stub — loads js/lib/c2c_image_suite.mjs on first Image Suite node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
const TARGETS = new Set([
    "LoadImageC2C", "ImageCropRotatePadC2C", "ImageResizeC2C",
    "SaveImageC2C", "MaskByTouchC2C", "MaskByNameC2C",
    "RealignToSourceC2C", "ImageToolboxC2C", "LaMaInpaintC2C",
]);
// These bespoke Image Suite nodes own 100% of their widget layout (card disclosures + studio panels);
// register as visibility owners so _c2c_node_layout.js never injects a redundant "More: Advanced" bar.
globalThis.__c2cVisibilityOwners = globalThis.__c2cVisibilityOwners || new Set();
for (const t of TARGETS) globalThis.__c2cVisibilityOwners.add(t);
registerLazyNodeExtension({ name: "C2C.ImageSuite", match: (d) => TARGETS.has(d?.name), load: () => import("./lazy/c2c_image_suite.mjs") });
