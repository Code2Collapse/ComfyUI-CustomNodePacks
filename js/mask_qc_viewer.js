/** L9.526 lazy stub — loads js/lib/mask_qc_viewer.mjs on first MaskRefineMEC / MaskTrackerMEC node. */
import { registerLazyNodeExtension } from "./lib/_lazy_node.mjs";
const TARGETS = new Set(["MaskRefineMEC", "MaskTrackerMEC"]);
registerLazyNodeExtension({ name: "C2C.MaskQCViewer", match: (d) => TARGETS.has(d?.name), load: () => import("./lib/mask_qc_viewer.mjs") });
