/** L9.526 lazy stub — loads js/lib/c2c_pixaroma_pro.mjs on first Pixaroma/OlmDragCrop node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
const TARGETS = new Set(["GroupSwitchDashboardC2C", "RichNoteC2C", "OlmDragCropC2C"]);
registerLazyNodeExtension({ name: "C2C.PixaromaAndDragCrop", match: (d) => TARGETS.has(d?.name), load: () => import("./lazy/c2c_pixaroma_pro.mjs") });
