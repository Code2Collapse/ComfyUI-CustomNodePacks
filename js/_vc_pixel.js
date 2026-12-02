/**
 * L9.409 (2026-12-02): Video Comparer per-pixel A/B float readout maths. Pure: Node-tested.
 * The comparer canvas stretches A and B over the whole picture (wipe / onion / diff family) or over one half each
 * (side_by_side), so a click at unit (u, v) of the canvas is the same relative point of both sources.
 * Reuses the Video Frame Player helpers (pixelQuery -> GET /c2c/vfp/pixel, formatFloat) and the shared wipe side test.
 *
 * License: Apache-2.0
 */
import { pixelQuery, formatFloat } from "./_vfp_pixel.js";
import { onBSide } from "./c2c_ui/compare_core.js";

export { pixelQuery, formatFloat };

/** Modes where the canvas shows A and B stretched over the whole picture. */
const FULL_FRAME = new Set(["wipe", "onion", "diff", "per_channel", "false_color", "bit_depth_crush"]);

const px = (t, n) => Math.min(n - 1, Math.max(0, Math.floor(t * n)));

/**
 * comparerPixel(mode, u, v, A, B, frame, wipePos) -> {a: {x, y, frame}|null, b: {...}|null, shown: "a"|"b"|null}
 * or null when the click is outside the picture / the mode has no pixel geometry.
 * u, v: unit canvas coordinates; A / B: {w, h, frames} of the source tensors (null when that side is not wired).
 * ``shown``: which side is under the pointer (wipe: by the divider; side_by_side: by the half).
 */
export function comparerPixel(mode, u, v, A, B, frame, wipePos = 0.5) {
    if (!(u >= 0 && u < 1 && v >= 0 && v < 1)) return null;
    let su = u, shown = null;
    if (mode === "side_by_side") {
        shown = u < 0.5 ? "a" : "b";
        su = u < 0.5 ? u * 2 : (u - 0.5) * 2;
    } else if (FULL_FRAME.has(mode)) {
        if (mode === "wipe") shown = onBSide("vertical", wipePos, u, v) ? "b" : "a";
    } else {
        return null;
    }
    const at = (S) => (S && S.w > 0 && S.h > 0 && S.frames > 0)
        ? { x: px(su, S.w), y: px(v, S.h), frame: Math.min(S.frames - 1, Math.max(0, frame | 0)) }
        : null;
    const a = at(A), b = at(B);
    return a || b ? { a, b, shown } : null;
}

/** Readout text: A, B and A-B (per channel, common channels only). */
export function readoutText(va, vb) {
    const lines = [];
    if (Array.isArray(va)) lines.push(`A  ${formatFloat(va)}`);
    if (Array.isArray(vb)) lines.push(`B  ${formatFloat(vb)}`);
    if (Array.isArray(va) && Array.isArray(vb)) {
        const n = Math.min(va.length, vb.length);
        lines.push(`A−B ${formatFloat(va.slice(0, n).map((x, i) => x - vb[i]))}`);
    }
    return lines.join("\n");
}

/** Rec.709 luma (0-255 or 0-1 in, same scale out) - matches nodes/video_comparer.py _luma. */
export const luma709 = (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

/**
 * per_channel live view, the server's 2 x 2 grid (nodes/video_comparer.py _mode_per_channel):
 * top-left |dR|, top-right |dG|, bottom-left |dB|, bottom-right |dLuma| (Rec.709), each x gain, grey.
 * pA / pB: RGBA bytes (w x h); out: RGBA bytes (w x h). Each quadrant shows the whole frame at half size.
 */
export function perChannelGrid(pA, pB, w, h, gain, out) {
    const hw = Math.max(1, w >> 1), hh = Math.max(1, h >> 1);
    for (let y = 0; y < h; y++) {
        const qy = y >= hh ? 1 : 0;
        const sy = Math.min(h - 1, Math.floor((y - qy * hh) * h / hh));
        for (let x = 0; x < w; x++) {
            const qx = x >= hw ? 1 : 0;
            const sx = Math.min(w - 1, Math.floor((x - qx * hw) * w / hw));
            const s = (sy * w + sx) * 4, q = qy * 2 + qx;
            const d = q < 3 ? Math.abs(pA[s + q] - pB[s + q])
                : Math.abs(luma709(pA[s], pA[s + 1], pA[s + 2]) - luma709(pB[s], pB[s + 1], pB[s + 2]));
            const v = Math.min(255, d * gain), o = (y * w + x) * 4;
            out[o] = out[o + 1] = out[o + 2] = v; out[o + 3] = 255;
        }
    }
    return out;
}
