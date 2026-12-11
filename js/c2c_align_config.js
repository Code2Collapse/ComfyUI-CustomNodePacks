/**
 * c2c_align_config.js - the C2C Align options as plain data (no DOM, no ComfyUI): ids, defaults, what is active in a
 * given state, which card rows matter, and the one-word state the OmniPill shows. Used by c2c_align.js and
 * c2c_align_card.js (L9.509).
 *
 * License: Apache-2.0
 */

/** key -> [setting id, default]. Ids are persistence keys: append only. guides / snapPx / minGap are from 2026-09-28. */
export const OPTIONS = Object.freeze({
    enabled:      ["c2c.align.enabled", true],
    guides:       ["c2c.align.guides", false],
    snap:         ["c2c.align.snap", "guides"],
    equalSpacing: ["c2c.align.equalSpacing", true],
    snapPx:       ["c2c.align.snapPx", 8],
    gridSnap:     ["c2c.align.gridSnap", false],
    bypassKey:    ["c2c.align.bypassKey", "shift"],
    groups:       ["c2c.align.groups", true],
    minGap:       ["c2c.align.minGap", 30],
    shortcuts:    ["c2c.align.shortcuts", true],
    color:        ["c2c.align.color", "mauve"],
    thickness:    ["c2c.align.thickness", 1.5],
});

/** Newer frontends have smart guides of their own, on by default. While they are on, C2C leaves the drag to them: two
 *  snaps pull one node to two places. `cfg.coreGuides` holds that state; it is not an option of ours. */
export const CORE_GUIDES = Object.freeze({ id: "Comfy.Canvas.SmartGuides.Enabled", gridId: "pysssss.SnapToGrid" });

/** True when the frontend's own guides run. `read(id)` gives undefined on a frontend without them. The frontend
 *  switches its guides off itself while "Always snap to grid" is on. */
export function coreGuidesOn(read) {
    return read(CORE_GUIDES.id) === true && read(CORE_GUIDES.gridId) !== true;
}

/** The person asked for C2C lines or snapping, but the frontend's guides have the drag. */
export function standsBack(cfg) {
    return !!cfg.coreGuides && cfg.enabled && (cfg.guides || cfg.snap === "always");
}

export const SNAP_MODES = [
    { value: "guides", text: "With the guide lines (default)" },
    { value: "always", text: "Always, even when the lines are off" },
    { value: "never", text: "Never, only show the lines" },
];

/** Shift always pauses: while it is held ComfyUI snaps the drag to its own grid. Ctrl / Alt at the START of a drag
 *  mean select / duplicate in ComfyUI, so they count once the drag is running. */
export const BYPASS_KEYS = [
    { value: "shift", text: "Shift (default)" },
    { value: "ctrl", text: "Shift or Ctrl" },
    { value: "alt", text: "Shift or Alt" },
];

/** Values are keys of the C2C palette (_c2c_theme.js `C`), so a guide follows the chosen theme. */
export const GUIDE_COLORS = [
    { value: "mauve", text: "Theme accent (default)" },
    { value: "sky", text: "Sky" },
    { value: "green", text: "Green" },
    { value: "yellow", text: "Yellow" },
    { value: "pink", text: "Pink" },
    { value: "red", text: "Red" },
    { value: "fg", text: "Text colour" },
];

export const RANGES = Object.freeze({
    snapPx: { min: 1, max: 40, step: 1 },
    minGap: { min: 0, max: 300, step: 5 },
    thickness: { min: 0.5, max: 5, step: 0.5 },
});

export function defaults() {
    return Object.fromEntries(Object.entries(OPTIONS).map(([k, [, d]]) => [k, d]));
}

function oneOf(list, v, d) {
    return list.some((o) => o.value === v) ? v : d;
}

/** A usable value for any saved one (a bad or missing value falls back to the default, as before). */
export function clean(key, value) {
    const d = OPTIONS[key][1];
    if (typeof d === "boolean") return typeof value === "boolean" ? value : d;
    if (key === "snap") return oneOf(SNAP_MODES, value, d);
    if (key === "bypassKey") return oneOf(BYPASS_KEYS, value, d);
    if (key === "color") return oneOf(GUIDE_COLORS, value, d);
    const n = value === null || value === "" ? NaN : +value;
    if (!Number.isFinite(n)) return d;
    if (key === "minGap") return n >= 0 ? n : d;
    return n > 0 ? n : d;
}

export function snapActive(cfg) {
    return cfg.enabled && !cfg.coreGuides && (cfg.snap === "always" || (cfg.snap === "guides" && cfg.guides));
}

export function linesActive(cfg) {
    return cfg.enabled && !cfg.coreGuides && cfg.guides;
}

/** Only then does the feature listen to the pointer or draw on the canvas. */
export function dragActive(cfg) {
    return linesActive(cfg) || snapActive(cfg);
}

export function bypassHeld(cfg, e) {
    return !!(e.shiftKey || (cfg.bypassKey === "ctrl" && e.ctrlKey) || (cfg.bypassKey === "alt" && e.altKey));
}

/** The rows of the options card that do something in this state, in order. */
export function cardRows(cfg) {
    if (!cfg.enabled) return [];
    const rows = ["guides", "snap"];
    if (dragActive(cfg)) {
        rows.push("equalSpacing", "snapPx");
        if (snapActive(cfg)) rows.push("gridSnap", "bypassKey");
    }
    if (linesActive(cfg)) rows.push("color", "thickness");
    rows.push("shortcuts", "groups", "minGap");
    return rows;
}

/** One word for the OmniPill plus a full sentence for its tooltip and the toasts. */
export function stateText(cfg) {
    if (!cfg.enabled) return { word: "Off", text: "C2C Align is off: no guides, no snapping, no shortcuts." };
    const on = [];
    const core = standsBack(cfg) ? " ComfyUI's own smart guides are on, so they do the lines and the snapping while you drag." : "";
    if (linesActive(cfg)) on.push("guide lines");
    if (snapActive(cfg)) on.push("snapping");
    if (cfg.shortcuts) on.push("shortcuts");
    const word = linesActive(cfg) ? "Guides" : snapActive(cfg) ? "Snap" : cfg.shortcuts ? "Keys" : "Menu";
    return { word, text: on.length ? `On: ${on.join(", ")}.${core}` : `On: right-click menu only.${core}` };
}
