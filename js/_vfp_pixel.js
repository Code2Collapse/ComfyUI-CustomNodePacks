/**
 * Video Frame Player pixel readout maths (L9.282 P2.5, 2026-12-01). Pure: Node-tested.
 * framePixel: a canvas point -> the source-frame pixel under it (null outside the picture).
 * sampleCoord: that frame pixel -> the pixel to read in the preview actually drawn (smaller than the frame).
 */
export function framePixel(mx, my, rect, W, H) {
    if (!rect || !(rect.w > 0) || !(rect.h > 0) || !(W > 0) || !(H > 0)) return null;
    const u = (mx - rect.x) / rect.w, v = (my - rect.y) / rect.h;
    if (u < 0 || v < 0 || u >= 1 || v >= 1) return null;
    return { x: Math.min(W - 1, Math.floor(u * W)), y: Math.min(H - 1, Math.floor(v * H)) };
}

export function sampleCoord(fx, fy, W, H, natW, natH) {
    return {
        x: Math.min(natW - 1, Math.max(0, Math.floor((fx + 0.5) / W * natW))),
        y: Math.min(natH - 1, Math.max(0, Math.floor((fy + 0.5) / H * natH))),
    };
}

/**
 * L9.402: exact float value on click (backend GET /c2c/vfp/pixel). pixelQuery: the query string, or null when the
 * request would be invalid (no token, a non-integer or negative coordinate). formatFloat: the readout text.
 */
export function pixelQuery(token, frame, x, y) {
    if (typeof token !== "string" || !/^[0-9a-f]{16}$/.test(token)) return null;
    for (const v of [frame, x, y]) if (!Number.isInteger(v) || v < 0) return null;
    return `/c2c/vfp/pixel?token=${token}&frame=${frame}&x=${x}&y=${y}`;
}

export function formatFloat(values) {
    if (!Array.isArray(values) || !values.length) return "";
    const tag = ["R", "G", "B", "A"];
    return values.slice(0, 4).map((v, i) => `${tag[i]} ${Number(v).toFixed(5)}`).join("  ");
}
