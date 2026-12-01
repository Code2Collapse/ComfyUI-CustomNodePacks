/**
 * The node thumbnail's request size (L9.282 P3.3, 2026-12-01). It was a fixed 384 px: soft on a wide node or a
 * high-DPI screen, wasteful on a small one. Now: node CSS width x canvas zoom (at least 1) x devicePixelRatio,
 * rounded UP to a multiple of 128 (so resizing does not refetch every pixel) and kept in [256, 768].
 * Pure: Node-tested.
 */
export const THUMB_MIN = 256;
export const THUMB_MAX = 768;
export const THUMB_STEP = 128;

export function thumbMax(nodeWidthCss, zoom = 1, dpr = 1) {
    const w = Number(nodeWidthCss) > 0 ? Number(nodeWidthCss) : 384;
    const want = w * Math.max(1, Number(zoom) || 1) * Math.max(1, Number(dpr) || 1);
    const stepped = Math.ceil(want / THUMB_STEP) * THUMB_STEP;
    return Math.min(THUMB_MAX, Math.max(THUMB_MIN, stepped));
}
