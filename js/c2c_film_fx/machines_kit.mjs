/** c2c_film_fx/machines_kit.mjs - painted smoke, clouds and per-pixel pictures for the machine scenes (L9.511). */
import { clamp, lerp, rng } from "./lib.mjs";

const N = new Float32Array(65536), _r = rng(41);
for (let i = 0; i < 65536; i++) N[i] = _r();
/** Smooth value noise 0..1; repeats every 256. */
export function noise(x, y) {
    const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi, u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
    const a = xi & 255, b = (xi + 1) & 255, c = (yi & 255) << 8, d = ((yi + 1) & 255) << 8, p = N[a | c], q = N[a | d];
    return p + (N[b | c] - p) * u + (q + (N[b | d] - q) * u - p - (N[b | c] - p) * u) * v;
}
export function fbm(x, y, o = 4) { let s = 0, a = 0.5; for (let i = 0; i < o; i++) { s += a * noise(x, y); x = x * 2.03 + 17.1; y = y * 2.03 + 9.7; a *= 0.5; } return s / (1 - a * 2); }
/** Round heaped shapes, as in a dust cloud. */
export function billow(x, y, o = 5) { let s = 0, a = 0.5; for (let i = 0; i < o; i++) { s += a * Math.abs(noise(x, y) * 2 - 1); x = x * 2.07 + 5.3; y = y * 2.07 + 31.9; a *= 0.5; } return s / (1 - a * 2) + 0.2; }
export const smooth = (a, b, v) => { const k = clamp((v - a) / (b - a)); return k * k * (3 - 2 * k); };
export const rgb = (h) => { const n = parseInt(h.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
/** Colour ramp 0..1 through hex colours. */
export function ramp(cols) { const c = cols.map(rgb), n = c.length - 1; return (k) => { k = clamp(k) * n; const i = Math.min(n - 1, k | 0), f = k - i; return [lerp(c[i][0], c[i + 1][0], f), lerp(c[i][1], c[i + 1][1], f), lerp(c[i][2], c[i + 1][2], f)]; }; }

/** A picture that outlives a resize; the stage frees it with its other sprites. */
export function keep(S, key, make) { let s = S.sprites.get(key); if (!s) { s = make(); S.sprites.set(key, s); } return s; }
/** Picture from a function: fn(x, y) -> [r, g, b, a 0..1] or null. */
export function pixels(w, h, fn) {
    const cv = document.createElement("canvas"); cv.width = w; cv.height = h;
    const c = cv.getContext("2d"), im = c.createImageData(w, h), d = im.data;
    for (let y = 0, i = 0; y < h; y++) for (let x = 0; x < w; x++, i += 4) { const p = fn(x, y); if (p) { d[i] = p[0]; d[i + 1] = p[1]; d[i + 2] = p[2]; d[i + 3] = p[3] * 255; } }
    c.putImageData(im, 0, 0); return cv;
}
/** One lump of smoke, lit from (lx, ly). Four shapes per palette. */
export function smokeSprite(S, name, cols, v = 0, lx = -0.5, ly = -0.8) {
    return keep(S, `smoke:${name}:${v}`, () => {
        const n = 96, H = new Float32Array(n * n), rp = ramp(cols);
        for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const u = x / 48 - 1, w = y / 48 - 1, r = Math.hypot(u, w); H[y * n + x] = r > 1 ? -1 : 0.86 - r + (billow(u * 1.5 + v * 7.3 + 20, w * 1.5 + v * 3.1 + 20, 4) - 0.6) * 1.15; }
        const sx = Math.round(lx * 7), sy = Math.round(ly * 7);
        return pixels(n, n, (x, y) => {
            const h = H[y * n + x], r = Math.hypot(x / 48 - 1, y / 48 - 1); if (h <= 0 || r > 1) return null;
            const X = clamp(x + sx, 0, n - 1), Y = clamp(y + sy, 0, n - 1), c = rp(0.46 + (h - Math.max(-0.1, H[Y * n + X])) * 1.25 - ((y / n) - 0.5) * 0.35);
            return [c[0], c[1], c[2], smooth(0, 0.42, h) * smooth(1, 0.72, r)];
        });
    });
}
export function smoke(S, c, name, cols, v, x, y, r, a, rot = 0, sq = 1) {
    if (a <= 0.01 || r <= 1) return;
    const o = c.globalAlpha; c.save(); c.globalAlpha = o * clamp(a); c.translate(x, y); c.scale(1, sq); c.rotate(rot); c.drawImage(smokeSprite(S, name, cols, v & 3), -r, -r, r * 2, r * 2); c.restore();
}
/** Jagged bolt as a list of polylines [pts, width]. Same seed, same bolt. */
export function bolt(x0, y0, x1, y1, seed, amp = 0.16, forks = 5) {
    const r = rng(seed), out = [];
    const run = (a, b, w, d) => {
        let p = [a, b]; let am = Math.hypot(b[0] - a[0], b[1] - a[1]) * amp;
        for (let k = 0; k < (d ? 4 : 6); k++) { const q = [p[0]]; for (let i = 1; i < p.length; i++) { q.push([(p[i - 1][0] + p[i][0]) / 2 + (r() - 0.5) * am, (p[i - 1][1] + p[i][1]) / 2 + (r() - 0.5) * am * 0.6], p[i]); } p = q; am *= 0.52; }
        out.push([p, w]);
        if (d < 2) for (let i = 0; i < (d ? 2 : forks); i++) { const s = p[(p.length * (0.12 + r() * 0.7)) | 0], g = Math.atan2(b[1] - a[1], b[0] - a[0]) + (r() - 0.5) * 1.7, L = Math.hypot(b[0] - a[0], b[1] - a[1]) * (0.16 + r() * 0.26); run(s, [s[0] + Math.cos(g) * L, s[1] + Math.sin(g) * L], w * 0.45, d + 1); }
    };
    run([x0, y0], [x1, y1], 1, 0); return out;
}
