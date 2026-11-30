/**
 * L9.392 (2026-12-01): the A/B compare view moved into the shared UI library (js/c2c_ui/ab_view.js, geometry in
 * js/c2c_ui/compare_core.js) so every pack's editors can compare two sources the same way. Re-export for importers.
 */
export { AB_MODES, WIPE_SHAPES, attachABView } from "./c2c_ui/ab_view.js";
