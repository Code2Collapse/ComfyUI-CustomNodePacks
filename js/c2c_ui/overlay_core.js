/**
 * c2c_ui/overlay_core.js - pure mask / hit-map logic shared by every editor that shows objects over a frame (L9.394,
 * A25 spec 3.2). Moved verbatim from js/c2c_viewer/core.js (which re-exports it). No DOM: Node-tested.
 *
 * License: Apache-2.0
 */

/** RGBA pixels (canvas ImageData.data) -> hit map. The mask lives in the alpha channel; a fully opaque image (a
 *  greyscale PNG) is read by its brightness instead. */
export function maskFromRGBA(data, w, h) {
    const n = w * h;
    const out = new Uint8Array(n);
    let opaque = true;
    for (let i = 0; i < n; i += 1) if (data[i * 4 + 3] !== 255) { opaque = false; break; }
    for (let i = 0; i < n; i += 1) {
        const v = opaque ? (data[i * 4] * 0.299 + data[i * 4 + 1] * 0.587 + data[i * 4 + 2] * 0.114) : data[i * 4 + 3];
        out[i] = v > 127 ? 1 : 0;
    }
    return out;
}

export function countOf(mask) {
    let c = 0;
    for (let i = 0; i < mask.length; i += 1) c += mask[i];
    return c;
}

/** |a AND b| / |b|: how much of b lies inside a (0 when b is empty or the sizes differ). */
export function containment(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let inter = 0, nb = 0;
    for (let i = 0; i < b.length; i += 1) {
        if (b[i]) { nb += 1; if (a[i]) inter += 1; }
    }
    return nb ? inter / nb : 0;
}

/** The object under a normalised point: the smallest one whose mask holds it (most specific), else null. */
export function hitTest(objects, x, y) {
    let best = null;
    for (const o of objects || []) {
        if (!o?.mask || !o.w || !o.h) continue;
        const px = Math.min(o.w - 1, Math.max(0, Math.floor(x * o.w)));
        const py = Math.min(o.h - 1, Math.max(0, Math.floor(y * o.h)));
        if (!o.mask[py * o.w + px]) continue;
        const area = o.count ?? countOf(o.mask);
        if (!best || area < best.area) best = { obj: o, area };
    }
    return best ? best.obj : null;
}

/** Share of the frame an object covers (0..1), for an object list's readout. */
export function coverage(o) {
    if (!o?.mask || !o.w || !o.h) return 0;
    return (o.count ?? countOf(o.mask)) / (o.w * o.h);
}
