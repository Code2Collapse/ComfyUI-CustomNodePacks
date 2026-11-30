/**
 * L9.390 (2026-12-01): the player / crop pure logic moved into the shared UI library (js/c2c_ui/media_core.js) so
 * every pack's editors share one timeline + crop core. This path stays as a re-export for existing importers.
 */
export * from "./c2c_ui/media_core.js";
