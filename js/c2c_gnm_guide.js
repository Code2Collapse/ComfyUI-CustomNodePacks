/** L9.688 lazy stub — loads js/lazy/c2c_gnm_guide.mjs on first GNMFaceGuideC2C node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";

registerLazyNodeExtension({
    name: "C2C.GNMFaceGuide",
    match: (d) => d?.name === "GNMFaceGuideC2C",
    load: () => import("./lazy/c2c_gnm_guide.mjs"),
});
