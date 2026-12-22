/** L9.526 lazy stub — loads js/lib/face_landmarks_card.mjs on first FacepointsLandmarksC2C node. */
import { registerLazyNodeExtension } from "./lazy/_lazy_node.mjs";
registerLazyNodeExtension({ name: "C2C.FaceLandmarks.Card", match: (d) => d?.name === "FacepointsLandmarksC2C", load: () => import("./lazy/face_landmarks_card.mjs") });
