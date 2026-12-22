/** L9.526 lazy stub — loads js/lib/c2c_mask_studio_windows.mjs on first popout-eligible mask node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
const TARGETS = new Set(["PointsMaskEditor", "SplineMaskEditorMEC", "SplineMaskTrackerMEC", "SamMultiMaskPickerMEC", "MaskRefineMEC", "MaskTemporalMEC"]);
registerLazyNodeExtension({ name: "C2C.MaskStudioWindows", match: (d) => TARGETS.has(d?.name), load: () => import("./lazy/c2c_mask_studio_windows.mjs") });
