/** Resolved theme colours for Canvas2D (never var() in fillStyle). */

const _FALLBACK = {
    bg: "rgb(30, 30, 46)",
    panel: "rgb(49, 50, 68)",
    border: "rgb(69, 71, 90)",
    text: "rgb(205, 214, 244)",
    sub: "rgb(147, 153, 178)",
    accent: "rgb(166, 227, 161)",
    accent2: "rgb(137, 180, 250)",
    warn: "rgb(250, 179, 135)",
    danger: "rgb(243, 139, 168)",
    white: "rgb(255, 255, 255)",
    black: "rgb(0, 0, 0)",
};

const _TOKEN = {
    bg: "--c2c-bg",
    panel: "--c2c-surface0",
    border: "--c2c-surface2",
    text: "--c2c-fg",
    sub: "--c2c-sub",
    accent: "--c2c-green",
    accent2: "--c2c-blue",
    warn: "--c2c-yellow",
    danger: "--c2c-red",
    white: "--c2c-white",
    black: "--c2c-black",
};

export const C = new Proxy(_FALLBACK, {
    get(target, key) {
        const tok = _TOKEN[key];
        if (tok) {
            try {
                const v = getComputedStyle(document.documentElement).getPropertyValue(tok).trim();
                if (v) return v;
            } catch (_) { /* ignore */ }
        }
        return target[key];
    },
});

export function hexToRgb(hex) {
    const s = String(hex || "").trim();
    const rgb = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(s);
    if (rgb) return { r: +rgb[1], g: +rgb[2], b: +rgb[3] };
    const h = s.replace("#", "");
    if (h.length < 6) return { r: 255, g: 255, b: 255 };
    return {
        r: parseInt(h.slice(0, 2), 16),
        g: parseInt(h.slice(2, 4), 16),
        b: parseInt(h.slice(4, 6), 16),
    };
}
