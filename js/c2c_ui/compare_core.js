/**
 * c2c_ui/compare_core.js - pure geometry of the shared A/B compare view (L9.392; was inline in js/_c2c_ab_view.js).
 * No DOM: Node-tested. Unit coordinates: (0, 0) = top-left of the picture, (1, 1) = bottom-right; ``pos`` is the
 * wipe position in [0, 1].
 *
 * License: Apache-2.0
 */

export const AB_MODES = ["A", "B", "wipe", "difference", "onion", "flicker"];
export const WIPE_SHAPES = ["vertical", "horizontal", "diagonal"];

const clamp01 = (v) => Math.max(0, Math.min(1, v));

/** CSS clip-path that shows B on the far side of the wipe (right / below / lower-right). */
export function wipeClip(shape, pos) {
    const p = pos * 100;
    if (shape === "horizontal") return `inset(${p}% 0 0 0)`;
    // diagonal: the line runs from (2p, 0) to (2p - 1, 1)
    if (shape === "diagonal") return `polygon(${p * 2}% 0, 100% 0, 100% 100%, ${p * 2 - 100}% 100%)`;
    return `inset(0 0 0 ${p}%)`;
}

/** The wipe position under a pointer at unit (ux, uy). */
export function wipePosAt(shape, ux, uy) {
    if (shape === "horizontal") return clamp01(uy);
    if (shape === "diagonal") return clamp01((ux + uy) / 2);
    return clamp01(ux);
}

/** True when unit (ux, uy) is on B's side of the wipe. */
export function onBSide(shape, pos, ux, uy) {
    if (shape === "horizontal") return uy > pos;
    if (shape === "diagonal") return ux + uy > 2 * pos;
    return ux > pos;
}

/**
 * Zoom around a pointer: the picture point under (px, py) stays under it. Wheel ``deltaY`` > 0 zooms out. The zoom
 * stays in [1, 64]; back at 1 the pan resets. Returns the new {zoom, tx, ty}.
 */
export function zoomAt({ zoom, tx, ty }, px, py, deltaY) {
    const z = Math.max(1, Math.min(64, zoom * Math.exp(-deltaY * 0.0015)));
    if (z === 1) return { zoom: 1, tx: 0, ty: 0 };
    return { zoom: z, tx: px - (px - tx) * (z / zoom), ty: py - (py - ty) * (z / zoom) };
}

/** Arrow-key step of the wipe divider: 1 % (Shift = 10 %); null for other keys. Home / End = 0 / 1. */
export function wipeKey(shape, pos, key, shift = false) {
    const step = shift ? 0.1 : 0.01;
    const back = shape === "horizontal" ? ["ArrowUp"] : ["ArrowLeft", "ArrowUp"];
    const fwd = shape === "horizontal" ? ["ArrowDown"] : ["ArrowRight", "ArrowDown"];
    if (key === "Home") return 0;
    if (key === "End") return 1;
    if (back.includes(key)) return clamp01(pos - step);
    if (fwd.includes(key)) return clamp01(pos + step);
    return null;
}
