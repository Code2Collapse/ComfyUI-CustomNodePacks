/** L9.589 U1.8 lazy stub — loads js/lazy/c2c_refine_quick_clean.mjs on first MaskRefineMEC node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
registerLazyNodeExtension({
    name: "C2C.MaskRefineQuickClean",
    match: (d) => d?.name === "MaskRefineMEC",
    load: () => import("./lazy/c2c_refine_quick_clean.mjs"),
});
