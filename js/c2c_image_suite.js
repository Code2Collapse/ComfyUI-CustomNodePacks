/** L9.526 lazy stub — loads js/lib/c2c_image_suite.mjs on first Image Suite node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
const TARGETS = new Set([
    "LoadImageC2C", "ImageCropRotatePadC2C", "ImageResizeC2C",
    "SaveImageC2C", "MaskByTouchC2C", "MaskByNameC2C",
    "RealignToSourceC2C", "ImageToolboxC2C", "LaMaInpaintC2C",
]);
registerLazyNodeExtension({ name: "C2C.ImageSuite", match: (d) => TARGETS.has(d?.name), load: () => import("./lazy/c2c_image_suite.mjs") });
