/** L9.526 lazy stub — loads js/lib/c2c_facepoints_inspector.mjs on first FacepointsLandmarksC2C node/open. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
export async function openFacepointsInspector(node) { return (await import("./lazy/c2c_facepoints_inspector.mjs")).openFacepointsInspector(node); }
registerLazyNodeExtension({
    name: "C2C.FacepointsInspector",
    match: (d) => d?.name === "FacepointsLandmarksC2C",
    load: () => import("./lazy/c2c_facepoints_inspector.mjs"),
    menuStub: (node, options) => options.push({ content: "Open 620-pt Face Mesh Live Inspector", callback: () => openFacepointsInspector(node) }),
});
