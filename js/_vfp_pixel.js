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
