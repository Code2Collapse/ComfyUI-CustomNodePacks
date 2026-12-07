/**
 * c2c_editor/keys.mjs - the one keymap of the C2C Canvas Editor (audit spec 3.4). Pure. Keyed on e.code so the
 * letters work on non-Latin layouts. A host enables a subset of tools; a tool key it lacks resolves to
 * {action:"unavailable"} (the shell shows why) instead of falling through to ComfyUI.
 *
 * License: Apache-2.0
 */

export const TOOL_KEYS = { KeyW: "pick", KeyP: "point", KeyR: "box", KeyB: "brush", KeyE: "erase" };
export const TOOL_LABELS = { pick: "Pick (W)", point: "Points (P)", box: "Boxes (R)", brush: "Brush (B)", erase: "Erase (E)" };

/** @returns {{action: string, tool?: string}|null} */
export function resolveKey(e, enabledTools) {
    const mod = e.ctrlKey || e.metaKey;
    const c = e.code;
    if (mod && c === "KeyZ") return { action: e.shiftKey ? "redo" : "undo" };
    if (mod && c === "KeyY") return { action: "redo" };
    if (mod && (c === "Enter" || c === "KeyS")) return { action: "commit" };
    if (mod || e.altKey) return null;
    if (TOOL_KEYS[c]) {
        const tool = TOOL_KEYS[c];
        return enabledTools.has(tool) ? { action: "tool", tool } : { action: "unavailable", tool };
    }
    switch (c) {
        case "Delete": case "Backspace": return { action: "delete" };
        case "KeyF": return { action: "fit" };
        case "Digit1": case "Numpad1": return { action: "actual" };
        case "KeyX": return { action: "toggleSign" };
        case "Equal": case "NumpadAdd": return { action: "zoomIn" };
        case "Minus": case "NumpadSubtract": return { action: "zoomOut" };
        case "Space": return { action: "panHold" };
        case "Enter": case "NumpadEnter": return { action: "commit" };
        case "Escape": return { action: "escape" };
        default: return null;
    }
}
