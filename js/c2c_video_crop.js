/**
 * L9.391 (2026-12-01): the crop overlay moved into the shared UI library (js/c2c_ui/crop.js) so every pack's editors
 * share one set of crop / transform handles. This path stays as a re-export for existing importers.
 */
export { attachCrop } from "./c2c_ui/crop.js";
