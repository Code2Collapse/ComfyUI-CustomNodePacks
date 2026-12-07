/**
 * c2c_editor/vector_core.mjs - points and boxes for vector hosts (audit spec 3.3). Pure, image-pixel space.
 * points: [{x, y, label}] (label 1 positive, 0 negative); boxes: [[x1, y1, x2, y2, label]] normalised x1<x2, y1<y2.
 *
 * License: Apache-2.0
 */

export const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];

export function normBox(b) {
    return [Math.min(b[0], b[2]), Math.min(b[1], b[3]), Math.max(b[0], b[2]), Math.max(b[1], b[3]), b[4] ?? 1];
}

/** handle positions of a box, image px */
export function handlePoints(b) {
    const [x1, y1, x2, y2] = b; const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    return { nw: [x1, y1], n: [mx, y1], ne: [x2, y1], e: [x2, my], se: [x2, y2], s: [mx, y2], sw: [x1, y2], w: [x1, my] };
}

/** nearest point within r (image px), topmost first; -1 if none */
export function hitPoint(points, x, y, r) {
    let best = -1, bd = r * r;
    for (let i = points.length - 1; i >= 0; i--) {
        const d = (points[i].x - x) ** 2 + (points[i].y - y) ** 2;
        if (d <= bd) { bd = d; best = i; }
    }
    return best;
}

/** {idx, handle} for a handle within tol, else an edge/inside hit as handle "move"; null if nothing */
export function hitBox(boxes, x, y, tol) {
    for (let i = boxes.length - 1; i >= 0; i--) {
        const hp = handlePoints(boxes[i]);
        for (const h of HANDLES) if (Math.abs(hp[h][0] - x) <= tol && Math.abs(hp[h][1] - y) <= tol) return { idx: i, handle: h };
    }
    for (let i = boxes.length - 1; i >= 0; i--) {
        const [x1, y1, x2, y2] = boxes[i];
        if (x >= x1 - tol && x <= x2 + tol && y >= y1 - tol && y <= y2 + tol) return { idx: i, handle: "move" };
    }
    return null;
}

/** a box with `handle` dragged by (dx, dy) image px from `orig` */
export function dragBox(orig, handle, dx, dy) {
    let [x1, y1, x2, y2, l] = orig;
    if (handle === "move") return [x1 + dx, y1 + dy, x2 + dx, y2 + dy, l];
    if (handle.includes("w")) x1 += dx;
    if (handle.includes("e")) x2 += dx;
    if (handle.includes("n")) y1 += dy;
    if (handle.includes("s")) y2 += dy;
    return normBox([x1, y1, x2, y2, l]);
}

export const clampTo = (v, max) => Math.min(Math.max(0, v), max);
