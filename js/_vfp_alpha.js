// L9.404 / L9.282 P2.1b: alpha view for the Video Frame Player (client-only; no re-run).
// Pure helpers (channelPixels, nextChannelMode, holderHeight) are tested from node in tests/test_l9404_vfp_alpha.py.

export const CHANNEL_MODES = ["rgba", "rgb", "a"];
export const CHANNEL_LABELS = { rgba: "RGBA", rgb: "RGB", a: "A" };
export const CHECKER_PX = 8;

export function normChannelMode(m) {
    return CHANNEL_MODES.includes(m) ? m : "rgba";
}

export function nextChannelMode(m) {
    const i = CHANNEL_MODES.indexOf(normChannelMode(m));
    return CHANNEL_MODES[(i + 1) % CHANNEL_MODES.length];
}

/** In place on RGBA bytes: "rgb" -> alpha forced opaque; "a" -> alpha shown as opaque grey; "rgba" untouched. */
export function channelPixels(data, mode) {
    if (mode === "rgb") {
        for (let i = 3; i < data.length; i += 4) data[i] = 255;
    } else if (mode === "a") {
        for (let i = 0; i < data.length; i += 4) {
            const a = data[i + 3];
            data[i] = a; data[i + 1] = a; data[i + 2] = a; data[i + 3] = 255;
        }
    }
    return data;
}

/** Canvas CSS height from the holder the node sizes (bug 5: never from the canvas's own last height). */
export function holderHeight(holderH, elH, toolbarH) {
    if (holderH > 0) return Math.max(160, Math.round(holderH));
    if (elH > toolbarH) return Math.max(160, Math.round(elH - toolbarH));
    return 320;
}

let _pat = null;   // one 16x16 tile per document, built once
/** Cached 8 px checkerboard pattern in two theme colours (literal hex from C; never var() in canvas). */
export function checkerPattern(ctx, light, dark) {
    const key = light + "|" + dark;
    if (_pat && _pat.key === key) return _pat.pattern;
    const t = document.createElement("canvas");
    t.width = t.height = CHECKER_PX * 2;
    const g = t.getContext("2d");
    g.fillStyle = dark; g.fillRect(0, 0, t.width, t.height);
    g.fillStyle = light;
    g.fillRect(0, 0, CHECKER_PX, CHECKER_PX);
    g.fillRect(CHECKER_PX, CHECKER_PX, CHECKER_PX, CHECKER_PX);
    _pat = { key, pattern: ctx.createPattern(t, "repeat") };
    return _pat.pattern;
}

/** The still as the chosen channel view; one cached result (the image + mode last drawn). */
export function channelView(S, im, mode) {
    if (mode === "rgba") return im;
    const c = S._chanCache;
    if (c && c.im === im && c.mode === mode) return c.cvs;
    const cvs = c?.cvs || document.createElement("canvas");
    cvs.width = im.naturalWidth; cvs.height = im.naturalHeight;
    const g = cvs.getContext("2d", { willReadFrequently: true });
    g.clearRect(0, 0, cvs.width, cvs.height);
    g.drawImage(im, 0, 0);
    try {
        const d = g.getImageData(0, 0, cvs.width, cvs.height);
        channelPixels(d.data, mode);
        g.putImageData(d, 0, 0);
    } catch (_e) { return im; }   // tainted canvas: show the still as is
    S._chanCache = { im, mode, cvs };
    return cvs;
}
