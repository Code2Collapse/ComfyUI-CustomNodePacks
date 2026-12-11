/**
 * Liquid steel (Terminator 2): in a night steel mill drops of metal run together, a chrome man rises out of the pool,
 * his arm becomes a blade; the red eye of the machine skull beside the camera lights up and the blade cuts the title free.
 *
 * The metal is a real surface, not a drawing: limbs are added as soft round shapes to one height map, and every pixel
 * of it looks up a mirror picture of the mill by the direction it faces. Where two drops touch they flow together.
 */
import { TAU, clamp, ease, hash, keys, lerp, poly, rgba, seg } from "./lib.mjs";
import { fbm, keep, noise, pixels, ramp, smokeSprite, smooth } from "./machines_kit.mjs";

const HIT = 1780, FLOOR = 262, RED = "#ff1a1a";

/** Height map with soft joins. Units: q cells per unit, (0,0) at cell ox, oy. */
class Metal {
    constructor(w, h, q, ox, oy) {
        this.w = w; this.h = h; this.q = q; this.ox = ox; this.oy = oy;
        this.f = new Float32Array(w * h); this.r = new Float32Array(w * h); this.z = new Float32Array(w * h);
        this.cv = document.createElement("canvas"); this.cv.width = w; this.cv.height = h;
        this.c = this.cv.getContext("2d"); this.im = this.c.createImageData(w, h); this.px = new Uint32Array(this.im.data.buffer);
    }
    /** Only the part that was used last time is wiped and sent to the canvas again. */
    clear() {
        const { f, r, z, px, w } = this; this.old = this.x1 === undefined ? [0, 0, w - 1, this.h - 1] : [this.x0, this.y0, this.x1, this.y1];
        for (let y = this.old[1]; y <= this.old[3]; y++) { const a = y * w + this.old[0], b = y * w + this.old[2] + 1; f.fill(-99, a, b); r.fill(1, a, b); z.fill(0, a, b); px.fill(0, a, b); }
        this.x0 = this.w; this.x1 = 0; this.y0 = this.h; this.y1 = 0; }
    _box(x0, y0, x1, y1) {
        x0 = Math.max(1, Math.floor(x0)); y0 = Math.max(1, Math.floor(y0)); x1 = Math.min(this.w - 2, Math.ceil(x1)); y1 = Math.min(this.h - 2, Math.ceil(y1));
        this.x0 = Math.min(this.x0, x0); this.y0 = Math.min(this.y0, y0); this.x1 = Math.max(this.x1, x1); this.y1 = Math.max(this.y1, y1); return [x0, y0, x1, y1];
    }
    _add(i, g, R, k) {
        const a = this.f[i];
        if (a < -90) { this.f[i] = g; this.r[i] = R; return; }
        const h = clamp(0.5 + (0.5 * (g - a)) / k); this.f[i] = a + (g - a) * h + k * h * (1 - h); this.r[i] += (R - this.r[i]) * h;
    }
    /** Tapered limb. k = how far the join flows. */
    limb(ax, ay, ar, bx, by, br, k = 5) {
        const q = this.q; ax = ax * q + this.ox; ay = ay * q + this.oy; bx = bx * q + this.ox; by = by * q + this.oy; ar *= q; br *= q; k *= q;
        const m = Math.max(ar, br) + k * 2.2, [x0, y0, x1, y1] = this._box(Math.min(ax, bx) - m, Math.min(ay, by) - m, Math.max(ax, bx) + m, Math.max(ay, by) + m);
        const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy || 1e-6;
        for (let y = y0; y <= y1; y++) for (let x = x0, i = y * this.w + x0; x <= x1; x++, i++) {
            const t = clamp(((x - ax) * dx + (y - ay) * dy) / L), px = x - ax - dx * t, py = y - ay - dy * t, r = ar + (br - ar) * t, g = (r * r - px * px - py * py) / (2 * r);
            if (g > -k * 2) this._add(i, g, r, k);
        }
    }
    drop(cx, cy, rx, ry, k = 5) {
        const q = this.q; cx = cx * q + this.ox; cy = cy * q + this.oy; rx *= q; ry *= q; k *= q; if (rx < 0.5 || ry < 0.3) return;
        const [x0, y0, x1, y1] = this._box(cx - rx - k * 2, cy - ry - k * 2, cx + rx + k * 2, cy + ry + k * 2), r = Math.min(rx, ry);
        for (let y = y0; y <= y1; y++) for (let x = x0, i = y * this.w + x0; x <= x1; x++, i++) { const u = (x - cx) / rx, v = (y - cy) / ry, g = (r / 2) * (1 - u * u - v * v); if (g > -k * 2) this._add(i, g, r, k); }
    }
    raise() { const { f, r, z, w } = this; for (let y = this.y0; y <= this.y1; y++) for (let i = y * w + this.x0, e = y * w + this.x1; i <= e; i++) if (f[i] > 0) z[i] = Math.sqrt(2 * r[i] * f[i]); }
    soften() {
        const { f, z, w, r: o } = this;                                                       // r is free after raise()
        for (let y = Math.max(1, this.y0); y <= this.y1; y++) for (let i = y * w + Math.max(1, this.x0), e = y * w + this.x1; i <= e; i++) if (f[i] > 0) o[i] = (z[i] * 4 + z[i - 1] + z[i + 1] + z[i - w] + z[i + w]) * 0.125; else o[i] = 0;
        this.z = o; this.r = z;
    }
    /** Press (h < 0) or lift a soft oval on the finished surface. */
    bump(cx, cy, rx, ry, h, rot = 0) {
        const q = this.q; cx = cx * q + this.ox; cy = cy * q + this.oy; rx *= q; ry *= q; h *= q;
        const m = Math.max(rx, ry), ca = Math.cos(rot), sa = Math.sin(rot);
        for (let y = Math.max(1, cy - m | 0), y1 = Math.min(this.h - 2, cy + m); y <= y1; y++) for (let x = Math.max(1, cx - m | 0), x1 = Math.min(this.w - 2, cx + m); x <= x1; x++) {
            const i = y * this.w + x; if (this.f[i] <= 0) continue; const X = x - cx, Y = y - cy, u = (X * ca + Y * sa) / rx, v = (Y * ca - X * sa) / ry, g = 1 - u * u - v * v; if (g > 0) this.z[i] += h * g * g;
        }
    }
    /** Flatten a strip into two ground faces that meet in a sharp middle line. */
    ridge(ax, ay, bx, by, r, h) {
        const q = this.q; ax = ax * q + this.ox; ay = ay * q + this.oy; bx = bx * q + this.ox; by = by * q + this.oy; r *= q;
        const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1, m = r + 2;
        for (let y = Math.max(1, Math.min(ay, by) - m | 0), y1 = Math.min(this.h - 2, Math.max(ay, by) + m); y <= y1; y++) for (let x = Math.max(1, Math.min(ax, bx) - m | 0), x1 = Math.min(this.w - 2, Math.max(ax, bx) + m); x <= x1; x++) {
            const i = y * this.w + x, u = ((x - ax) * dx + (y - ay) * dy) / L / L; if (this.f[i] <= 0 || u < 0 || u > 1) continue; const v = Math.abs((x - ax) * dy - (y - ay) * dx) / L, w = r * (1 - u * 0.9) + 1, k = Math.min(1, u * 6, v < w ? 1 : 0);
            this.z[i] = lerp(this.z[i], h * (w - v) + 1.5, k);
        }
    }
    /** Colour the surface from a 256 x 256 mirror picture. wob = moving ripples. */
    shade(env, wob = 0, t = 0, steep = 1) {
        const { z, f, w, px } = this;
        for (let y = Math.max(1, this.y0); y <= this.y1; y++) for (let x = Math.max(1, this.x0), i = y * w + x; x <= this.x1; x++, i++) {
            const g = f[i]; if (g <= 0) continue;
            let nx = (z[i - 1] - z[i + 1]) * 0.5 * steep, ny = (z[i - w] - z[i + w]) * 0.5 * steep;
            if (wob > 0.01) { nx += (noise(x * 0.042, y * 0.034 + t * 0.0034) - 0.5) * wob; ny += (noise(x * 0.034 + 60, y * 0.05 - t * 0.0028) - 0.5) * wob; }
            const s = 127 / Math.sqrt(nx * nx + ny * ny + 1), c = env[((128 + ny * s) & 255) << 8 | ((128 + nx * s) & 255)], a = g > 1 ? 255 : (g * 255) | 0;
            px[i] = (c & 0xffffff) | (a << 24);
        }
        const o = this.old, x = Math.min(o[0], this.x0), y = Math.min(o[1], this.y0); this.c.putImageData(this.im, 0, 0, x, y, Math.max(o[2], this.x1) - x + 1, Math.max(o[3], this.y1) - y + 1);
    }
}

/** The mill as the metal sees it, by surface direction: cold lamps above, black middle, fire from the left and the floor. */
function mirror(kind) {
    const out = new Uint32Array(65536), sky = ramp(["#02060c", "#0b2033", "#2b6488", "#9fd6ee", "#f4fdff"]);
    for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
        let nx = (x - 128) / 127, ny = (y - 128) / 127, d = nx * nx + ny * ny; if (d > 1) { const s = 1 / Math.sqrt(d); nx *= s; ny *= s; d = 1; }
        const nz = Math.sqrt(1 - d), rx = 2 * nz * nx, ry = -2 * nz * ny, w = fbm(rx * 2.1 + 40, ry * 2.4 + 40, 3) - 0.5, e = ry + w * 0.34 + rx * 0.1;
        let v = 0.1 + 0.55 * smooth(-0.12, 0.2, e) * smooth(0.5, 0.2, e) + 0.95 * smooth(0.52, 0.62, e) * smooth(0.86, 0.74, e) + 0.16 * smooth(-0.95, -0.4, e) * smooth(-0.1, -0.35, e);
        v += 0.75 * smooth(0.62, 0.75, rx + w * 0.3) * smooth(0.99, 0.9, rx) + 0.35 * (1 - nz) ** 2;
        let c = sky(v); const fire = 0.95 * smooth(0.35, 0.85, -rx + w * 0.4) * smooth(-0.75, 0, e) + 0.5 * smooth(-0.2, -0.75, e) * smooth(0.6, -0.5, rx);
        c = [c[0] + 255 * fire, c[1] + 118 * fire * (0.6 + fire * 0.5), c[2] + 34 * fire];
        if (kind === "red") { const l = 0.85 * smooth(0.25, 1.05, -nx * 0.5 + 0.1 + (1 - nz) * 0.75) * (0.25 + v); c = [255 * l, 22 * l, 14 * l]; }
        if (kind === "skull") { const l = 0.5 + 0.3 * nz, b = sky(v * 1.05); c = [lerp(b[0], c[0], 0.22) * l, lerp(b[1], c[1], 0.22) * l, lerp(b[2], c[2], 0.22) * l]; }
        out[(y << 8) | x] = (clamp(c[2], 0, 255) << 16) | (clamp(c[1], 0, 255) << 8) | clamp(c[0], 0, 255);
    }
    return out;
}

/* The man: [from x, y, r, to x, y, r]; y counts up from the soles. */
const BODY = [
    [-35, 12, 12, -32, 36, 11.5], [35, 12, 12, 32, 36, 11.5], [-40, 6, 10, -33, 12, 13], [40, 6, 10, 33, 12, 13],
    [-32, 36, 11.5, -33, 108, 21], [32, 36, 11.5, 33, 108, 21], [-33, 108, 20, -31, 150, 19], [33, 108, 20, 31, 150, 19],
    [-31, 150, 20, -27, 258, 32], [31, 150, 20, 27, 258, 32], [-22, 284, 29, 22, 284, 29], [-14, 300, 29, -18, 352, 32], [14, 300, 29, 18, 352, 32],
    [-19, 352, 32, -34, 404, 37], [19, 352, 32, 34, 404, 37], [-38, 420, 27, 38, 420, 27], [-12, 452, 15, -58, 436, 17], [12, 452, 15, 58, 436, 17],
    [0, 436, 20, 0, 476, 17],
];
const tones = () => ["#05080d", "#101a24", "#24384a", "#4f7189", "#9fc3d6"];

function drawMan(S, M, t, rise, set) {
    const base = FLOOR, hot = 1 - set, k = lerp(17, 7, set), n = BODY.length;
    const still = t > 2300 ? Math.floor(t / 50) : 0; if (still && M.still === still) return; M.still = still; let blade = null; M.clear();
    const X = (x, y) => lerp(x * 0.25 + Math.sin(y * 0.021 + t * 0.0085) * 24 * hot, x, clamp(set * 1.5 - y / 1500)), Y = (y) => base - y * rise;
    // the pool and the drops that run into it
    const suck = seg(t, 700, 1500), pr = keys(t, [[0, 34], [420, 70], [760, 205, ease.inOut], [1500, 130], [2300, 92]]);
    M.drop(0, base + 4, pr, pr * 0.17 + 4, 9); M.drop(pr * 0.35, base + 9, pr * 0.72, pr * 0.12 + 3, 9); M.drop(-pr * 0.5, base + 1, pr * 0.66, pr * 0.1 + 3, 9);
    for (let i = 0; i < 24; i++) {
        const go = 120 + hash(i + 3) * 620, q = seg(t, go, go + 480, ease.in2); if (q >= 1) continue;
        const s = hash(i * 3) > 0.5 ? 1 : -1, x = s * (110 + hash(i) * 300), y = base - 34 + hash(i + 9) * 84, r = 5 + hash(i + 20) ** 2 * 15, a = t * 0.02 + i;
        M.drop(lerp(x, 0, q), lerp(y, base + 4, q), r * (1 + Math.sin(a) * 0.06 + q * (1 - q) * 3), r * (0.5 - Math.sin(a) * 0.04), 8);
    }
    if (rise > 0.02) {
        const fat = 1 + hot * 0.35 * (1 - suck * 0.4);
        for (let i = 0; i < n; i++) { const b = BODY[i]; M.limb(X(b[0], b[1]), Y(b[1]), b[2] * fat * Math.min(1, 0.4 + rise), X(b[3], b[4]), Y(b[4]), b[5] * fat * Math.min(1, 0.4 + rise), k); }
        const hx = X(0, 505), hy = Y(506), hr = Math.min(1, 0.45 + rise * 0.6);
        M.drop(hx, hy - 6, 25.5 * hr * (1 + hot * 0.2), 30 * hr, k); M.drop(hx, Y(487), 20 * hr, 23 * hr, k); M.limb(hx - 25 * hr, hy + 2, 3.4, hx - 24 * hr, hy + 11, 2.4, 2); M.limb(hx + 25 * hr, hy + 2, 3.4, hx + 24 * hr, hy + 11, 2.4, 2);
        const arm = clamp(set * 1.6 - 0.35), up = keys(t, [[1380, 0], [1640, 0.82, ease.inOut], [HIT, 1.06, ease.in3], [1980, 0.93], [3800, 0.74, ease.inOut]]);
        if (arm > 0) {
            const e1 = [lerp(60, 99, arm), lerp(400, 336, arm)], h1 = [lerp(60, 108, arm), lerp(390, 244, arm)];        // his left arm hangs, hand half closed
            M.drop(X(73, 426), Y(426), 26, 28, k); M.limb(X(76, 422), Y(422), 21, X(e1[0], e1[1]), Y(e1[1]), 16, k); M.limb(X(e1[0], e1[1]), Y(e1[1]), 17, X(h1[0], h1[1]), Y(h1[1]), 10, k);
            M.drop(X(h1[0] + 1, h1[1] - 16), Y(h1[1] - 16), 9.5, 17, 4); M.limb(X(h1[0] - 8, h1[1] - 10), Y(h1[1] - 10), 4, X(h1[0] - 10, h1[1] - 28), Y(h1[1] - 28), 3.2, 3);
            const a = lerp(1.42, 0.1, up), sx = -74, sy = 428, ex = sx - Math.cos(a) * 92, ey = sy - Math.sin(a) * 92 - 6, b = a - lerp(0, 0.1, up), len = lerp(60, 250, seg(t, 1430, HIT - 30, ease.in2)); // the other one becomes the blade
            M.drop(X(sx, sy), Y(sy), 26, 27, k); M.limb(X(sx, sy), Y(sy), 21, ex, Y(ey), 16, k);
            const tip = [ex - Math.cos(b) * len, ey - Math.sin(b) * len], m = [lerp(ex, tip[0], 0.2), lerp(ey, tip[1], 0.2)];
            M.limb(ex, Y(ey), 15.5, m[0], Y(m[1]), lerp(13, 25, up), 7); M.limb(m[0], Y(m[1]), lerp(13, 25, up), tip[0], Y(tip[1]), 1.6, 4); blade = [m, tip, up];
        }
    }
    M.raise(); if (blade && blade[2] > 0.3) M.ridge(blade[0][0], Y(blade[0][1]), blade[1][0], Y(blade[1][1]), 29, 0.5 * blade[2]);
    const d = seg(t, 1180, 1620) * Math.min(1, rise), b = (x, y, rx, ry, h, rot) => d > 0.02 && M.bump(X(x, y), Y(y), rx, ry, h * d, rot);
    for (const s of [-1, 1]) {
        b(s * 30, 414, 34, 26, 6, s * 0.2); b(s * 30, 392, 30, 8, -2.4, s * -0.12); b(s * 12, 368, 13, 11, 3); b(s * 12, 346, 13, 11, 3); b(s * 12, 323, 13, 12, 2.6); b(s * 33, 345, 10, 38, -3, s * 0.12);
        b(s * 30, 441, 34, 6, 2, s * -0.16); b(s * 24, 290, 24, 8, -2.2, s * 0.6); b(s * 31, 152, 14, 17, 3.4); b(s * 31, 131, 15, 8, -2); b(s * 30, 215, 9, 46, 4, s * 0.06); b(s * 33, 96, 9, 26, 3.4);
        b(s * 10.5, 513, 8.5, 5.2, -6.5, s * 0.12); b(s * 11, 520.5, 11, 3.6, 3.6, s * -0.12); b(s * 16, 501, 8, 5, 3.6, s * -0.4); b(s * 15, 489, 7, 10, -3);
    }
    b(0, 372, 6, 60, -3.4); b(0, 506, 4.2, 13, 5.5); b(0, 498.5, 6.5, 4, 5); b(0, 487, 10, 2.5, -3.4); b(0, 482.5, 7, 2.6, 2.4); b(0, 475, 7.5, 5, 3.5);
    M.soften(); M.shade(keep(S, "lm:env", () => ({ a: mirror(""), width: 0, height: 0 })).a, 0.12 + 2.3 * hot + 1.7 * Math.exp(-Math.max(0, t - HIT) / 160) * (t > HIT ? 1 : 0), t, 1);
}

/** The machine skull, seen from the front; worked out once, in a cold and in a red light. */
function skull(S) {
    return keep(S, "lm:skull", () => {
        const M = new Metal(440, 667, 1, 220, 313), L = (a, b, r, c, d, r2, k) => { for (const s of [-1, 1]) M.limb(s * a, b, r, s * c, d, r2, k); };
        M.clear(); M.drop(0, -128, 172, 168, 14); M.drop(0, -60, 158, 110, 14); L(0, 60, 74, 34, 92, 60, 16); L(96, 18, 34, 148, -20, 22, 12); L(134, 10, 20, 124, 96, 19, 8); L(124, 96, 21, 92, 208, 24, 6); L(92, 208, 25, 34, 246, 27, 8); L(0, 244, 30, 34, 246, 28, 8); L(0, 160, 50, 46, 160, 44, 12);
        M.raise(); const b = (x, y, rx, ry, h, r = 0) => { for (const s of [-1, 1]) M.bump(s * x, y, rx, ry, h, s * r); };
        b(74, -28, 66, 50, -120, 0.12); b(74, -28, 48, 36, -50, 0.1); b(70, -86, 84, 24, 30, 0.2); b(0, -86, 26, 34, -9); b(15, 62, 21, 44, -70, 0.35); b(10, 16, 10, 40, 12); b(92, 92, 34, 66, -60, 0.2); b(168, -70, 34, 80, -44); b(112, 22, 52, 20, 22, -0.25); b(40, 152, 62, 20, -20); b(0, 152, 40, 16, -20); b(60, -170, 60, 4, -6, 0.35); b(64, 210, 30, 12, -14, 0.5); b(0, 250, 30, 16, 8);
        const cv = document.createElement("canvas"); cv.width = 880; cv.height = 667; const c = cv.getContext("2d");
        for (const [i, kind] of [[0, "skull"], [1, "red"]]) {
            if (!i) M.soften(); M.shade(mirror(kind), 0, 0, 1); c.drawImage(M.cv, i * 440, 0); c.save(); c.beginPath(); c.rect(i * 440, 0, 440, 667); c.clip(); c.translate(i * 440 + 220, 313); c.globalCompositeOperation = "source-atop";
            for (const s of [-1, 1]) { const q = c.createRadialGradient(s * 74, -24, 8, s * 74, -24, 60); q.addColorStop(0, "#010204"); q.addColorStop(0.62, "rgba(1,2,5,.94)"); q.addColorStop(1, "rgba(1,2,5,0)"); c.fillStyle = q; c.fillRect(s * 74 - 70, -94, 140, 140); const n = c.createRadialGradient(s * 13, 66, 3, s * 13, 66, 28); n.addColorStop(0, "#010204"); n.addColorStop(1, "rgba(1,2,5,0)"); c.fillStyle = n; c.fillRect(s * 13 - 30, 30, 60, 70); }
            c.globalCompositeOperation = "source-over"; c.fillStyle = i ? "#120000" : "#04070b"; c.beginPath(); c.ellipse(0, 162, 92, 50, 0, 0, TAU); c.fill();
            for (const s of [-1, 1]) for (let j = 0; j < 5; j++) for (const up of [1, 0]) {                        // teeth, each with its own light edge
                const w = 18 - j * 1.7, x = s * (9.6 + j * 17.2 - j * j * 0.5), y0 = up ? 120 + j * j * 1.1 : 164 - j * 0.6, h = up ? 42 - j * 3 : 38 - j * 3.6, g = c.createLinearGradient(x - w / 2, 0, x + w / 2, 0), T = i ? ["#2a0202", "#ff5540", "#5c0808"] : ["#2b4252", "#d8eef6", "#3c586a"];
                g.addColorStop(0, s < 0 ? T[1] : T[0]); g.addColorStop(0.45, T[i ? 2 : 1]); g.addColorStop(1, T[0]); c.fillStyle = g; c.beginPath(); c.roundRect(x - w / 2 + 1, y0, w - 2, h, up ? [3, 3, 7, 7] : [7, 7, 3, 3]); c.fill();
            }
            for (const s of [-1, 1]) { c.lineCap = "butt"; for (const [w, col] of [[15, i ? "#1a0000" : "#060b10"], [10, i ? "#a01510" : "#5b7e92"], [3, i ? "#ff7a60" : "#d6f0fa"]]) { c.strokeStyle = col; c.lineWidth = w; c.beginPath(); c.moveTo(s * 124, 60); c.lineTo(s * 104, 176); c.stroke(); } }
            c.restore();
        }
        return cv;
    });
}

/** Painted once: the hall behind, far to near. */
function hall(S) {
    const W = S.w + 420, steel = S.bake("lm:hall", W, 900, (c) => {
        const X = W / 2, q = c.createLinearGradient(0, -450, 0, 240); q.addColorStop(0, "#03070d"); q.addColorStop(0.55, "#081b29"); q.addColorStop(1, "#103349"); c.fillStyle = q; c.fillRect(-X, -450, W, 900);
        S.puff(c, -X * 0.48, 60, 620, "#ff6a1c", 0.75, 420); S.puff(c, X * 0.15, -120, 560, "#3f93bd", 0.5, 420);
        for (let l = 0; l < 3; l++) {                                                                           // three rows of columns, beams, pipes
            const n = 17 - l * 4, col = ["#10293a", "#0a1a27", "#050d15"][l], ed = ["#2d6480", "#2a5b74", "#3a7896"][l];
            for (let i = 0; i < n; i++) {
                const x = -X + ((i + 0.5) / n) * W + (hash(i + l * 9) - 0.5) * 60, w = 20 + l * 17, fire = x < -X * 0.25; if (l === 2 && Math.abs(x) < 250) continue;
                c.fillStyle = col; c.fillRect(x - w / 2, -460, w, 700); c.fillStyle = fire ? "#c65a1e" : ed; c.globalAlpha = 0.75; c.fillRect(fire ? x - w / 2 : x + w / 2 - 2.5, -460, 2.5, 700); c.globalAlpha = 0.5; c.strokeStyle = ed; c.lineWidth = 1.5; c.beginPath();
                for (let y = -440; y < 220; y += w * 1.2) { c.moveTo(x - w * 0.3, y); c.lineTo(x + w * 0.3, y + w * 1.2); c.moveTo(x + w * 0.3, y); c.lineTo(x - w * 0.3, y + w * 1.2); } c.stroke(); c.globalAlpha = 1;
            }
            const y = -250 + l * 62 - (l === 2 ? 120 : 0); c.fillStyle = col; c.fillRect(-X, y, W, 18 + l * 9); c.fillStyle = ed; c.globalAlpha = 0.6; c.fillRect(-X, y, W, 2); c.globalAlpha = 0.45; c.strokeStyle = ed; c.lineWidth = 1.4; c.beginPath();
            if (l < 2) { c.moveTo(-X, y - 26); c.lineTo(X, y - 26); for (let x = -X; x < X; x += 34) { c.moveTo(x, y); c.lineTo(x, y - 26); } } c.stroke(); c.globalAlpha = 1;
            const h = c.createLinearGradient(0, -420, 0, 240); h.addColorStop(0, "rgba(20,60,84,0)"); h.addColorStop(1, "rgba(30,84,112,.26)"); c.fillStyle = h; c.fillRect(-X, -450, W, 700);
        }
        c.drawImage(pixels(260, 130, (x, y) => [1, 5, 10, 0.75 * smooth(0.35, 0.8, fbm(x * 0.045 + 3, y * 0.03 + 8, 5))]), -X, -450, W, 700);
        for (let i = 0; i < 5; i++) { const x = -X * 0.1 + i * 190, g = c.createLinearGradient(x, -450, x - 130, 230); g.addColorStop(0, "rgba(170,225,250,.17)"); g.addColorStop(1, "rgba(120,200,235,0)"); c.fillStyle = g; c.beginPath(); poly(c, [[x - 12, -450], [x + 30, -450], [x - 30, 240], [x - 210, 240]]); c.fill(); }   // cold light shafts
        c.save(); c.translate(-X * 0.62, -236); c.fillStyle = "#08090d"; c.beginPath(); poly(c, [[-96, -74], [96, -74], [70, 62], [-58, 62]]); c.fill(); c.strokeStyle = "#ff8a3a"; c.lineWidth = 4; c.beginPath(); c.moveTo(-96, -74); c.lineTo(-58, 62); c.lineTo(70, 62); c.stroke(); for (const s of [-1, 1]) { c.strokeStyle = "#10151c"; c.lineWidth = 11; c.beginPath(); c.moveTo(s * 90, -60); c.lineTo(s * 70, -260); c.stroke(); } c.fillStyle = "#ffd27a"; c.beginPath(); c.ellipse(0, -74, 94, 11, 0, 0, TAU); c.fill(); c.restore(); // the ladle
    }, 0.75);
    const floor = S.bake("lm:floor", W, 300, (c) => {
        const X = W / 2, q = c.createLinearGradient(0, -150, 0, 150); q.addColorStop(0, "#16384c"); q.addColorStop(0.2, "#091722"); q.addColorStop(1, "#02050a"); c.fillStyle = q; c.fillRect(-X, -150, W, 300);
        c.globalCompositeOperation = "lighter"; S.puff(c, -X * 0.6, -90, 560, "#ff6a1c", 0.75, 190); S.puff(c, -X * 0.585, -60, 90, "#ff9a4a", 0.8, 240);
        for (let i = 0; i < 190; i++) { const k = hash(i) ** 1.6, y = -146 + k * 290, x = (hash(i + 400) - 0.5) * W; c.globalAlpha = 0.1 + hash(i + 70) * 0.22; c.fillStyle = x < -X * 0.1 ? "#ff8a3c" : "#7cc6e6"; c.beginPath(); c.ellipse(x, y, 20 + k * 150, 0.8 + k * 3.4, 0, 0, TAU); c.fill(); }
        c.globalAlpha = 1; c.globalCompositeOperation = "source-over"; c.strokeStyle = "rgba(0,0,0,.5)"; c.lineWidth = 2; c.beginPath(); for (let i = -14; i <= 14; i++) { c.moveTo(i * 60, -150); c.lineTo(i * 330, 150); } for (const y of [-132, -104, -60, 20]) { c.moveTo(-X, y); c.lineTo(X, y); } c.stroke();
    }, 0.75);
    return [steel, floor, W];
}

/** Brushed steel letters, painted once. */
function plate(S, size) {
    const L = S.title(size, 2.2), W = Math.min(S.w, (L ? L.w : S.w * 0.84) + 120), H = size * 2;
    return [S.bake(`lm:title:${S.text}`, W, H, (c) => {
        const o = { size, track: 2.2, cap: "butt" }, w = size * 0.215;
        c.save(); c.translate(0, 7); S.word(c, { ...o, w: w + 13, col: "rgba(0,0,0,.75)" }); c.restore(); S.word(c, { ...o, w: w + 9, col: "#02060a" }); S.word(c, { ...o, w: w + 4, col: "#c9ecfa" });
        const h = size * 0.62, g = c.createLinearGradient(0, -h, 0, h); for (const [k, q] of [[0, "#e9f8ff"], [0.22, "#8fb3c6"], [0.44, "#39566a"], [0.5, "#0c1721"], [0.53, "#f5fdff"], [0.68, "#a8c7d6"], [0.86, "#587588"], [1, "#d2e6ee"]]) g.addColorStop(k, q);
        S.word(c, { ...o, w, col: g }); c.globalCompositeOperation = "source-atop"; for (let i = 0; i < 260; i++) { c.globalAlpha = 0.05 + hash(i) * 0.13; c.fillStyle = i % 2 ? "#ffffff" : "#03121c"; c.fillRect((hash(i + 5) - 0.5) * W, (hash(i + 9) - 0.5) * H, 40 + hash(i + 2) * 240, 1); }
    }), W, H];
}

export default {
    id: "film-liquid-steel", dur: 3800, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx, g } = S, hw = S.hw, after = t - HIT, on = after >= 0 ? 1 : 0, MX = -Math.min(90, hw * 0.1);
        const env = [hall(S), skull(S), plate(S, 96)]; smokeSprite(S, "steam", tones(), 0); smokeSprite(S, "steam", tones(), 1);
        const cam = { x: keys(t, [[0, -120], [900, -30, ease.out2], [HIT, 0], [3800, 26]]), y: keys(t, [[0, 118], [760, 96], [1500, -18, ease.inOut], [3800, -40]]), zoom: keys(t, [[0, 1.5], [760, 1.3], [1500, 1.04, ease.inOut], [HIT + 60, 1.13, ease.out3], [3800, 1.2]]), roll: keys(t, [[0, -0.02], [HIT, 0.012], [HIT + 60, -0.016], [3800, 0]]), shake: on * 13 * Math.exp(-after / 110) };
        const eye = on ? clamp(after / 70) * (0.82 + 0.18 * Math.exp(-after / 300)) : 0.1 * seg(t, 1300, 1500), [steel, floor, W] = env[0];
        S.cam(cam, 0.55, (c) => {
            c.drawImage(steel, 0, 0, steel.width, 2, -W / 2, -660, W, 200); c.drawImage(steel, -W / 2, -450 - 12, W, 900);
            const x = -W / 2 * 0.62 + 6, pour = (k, w, col) => { k.strokeStyle = col; k.lineWidth = w; k.lineCap = "butt"; k.beginPath(); k.moveTo(x + 58, -168); k.quadraticCurveTo(x + 84, -140, x + 86 + Math.sin(t * 0.02) * 1.5, 240); k.stroke(); };
            pour(c, 19, "#f2520a"); pour(c, 12, "#ffa03c"); pour(c, 5, "#fff3d6"); pour(g, 22, "#b83a04"); S.puff(g, x + 86, 226, 170, "#ff7a1e", 0.9, 80);
            c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 46; i++) { const p = (t * (0.0009 + hash(i) * 0.0008) + hash(i + 5)) % 1, a = (hash(i + 8) - 0.5) * 2; S.puff(c, x + 86 + a * 210 * p, 226 - Math.sin(p * Math.PI) * (70 + hash(i + 2) * 150), 5 * (1 - p) + 1.5, "#ffb04a", 1 - p); } c.restore();
            for (let i = 0; i < 7; i++) { const p = (t * 0.00012 + i / 7) % 1, o = c.globalAlpha; c.globalAlpha = 0.34 * Math.sin(p * Math.PI); c.drawImage(smokeSprite(S, "steam", tones(), i & 1), -W * 0.42 + i * W * 0.14, 130 - p * 330, 420, 330); c.globalAlpha = o; }
        });
        const M = keep(S, "lm:metal", () => { const m = new Metal(660, 490, 0.82, 370, 248), cv = m.cv; cv.m = m; return cv; }).m, u = 1 / M.q;
        const rise = keys(t, [[620, 0], [1330, 1.04, ease.inOut], [1500, 1]]), set = seg(t, 1000, 1560, ease.inOut);
        S.cam(cam, 1, (c) => {
            c.drawImage(floor, -W / 2, 205, W, 300); c.save(); c.translate(MX, 0);
            S.puff(c, 0, FLOOR + 14, 300, "#000205", 0.7, 44); drawMan(S, M, t, rise, set);
            const at = [-M.ox * u, -M.oy * u, M.w * u, M.h * u];
            c.save(); c.globalAlpha = 0.34; c.beginPath(); c.rect(-600, FLOOR + 3, 1200, 300); c.clip(); c.translate(0, FLOOR * 2 + 14); c.scale(1, -1); c.drawImage(M.cv, ...at); c.restore();
            c.drawImage(M.cv, ...at); g.save(); g.translate(MX, 0); g.globalAlpha = 0.3; g.drawImage(M.cv, ...at); g.restore();
            c.restore();
            for (let i = 0; i < 5; i++) { const p = (t * 0.00016 + i * 0.2) % 1, o = c.globalAlpha; c.globalAlpha = 0.26 * Math.sin(p * Math.PI); c.drawImage(smokeSprite(S, "steam", tones(), i & 1), -hw + i * hw * 0.42 - p * 90, 190 - p * 70, 520, 190); c.globalAlpha = o; }
        });
        S.bloom(0.9);
        if (on) {                                                                                               // the blade has passed: a bright line across the whole picture
            const k = Math.exp(-after / 130), y = FLOOR - 450; S.sparks({ t0: HIT, n: 70, x: MX - 250, y: -118, dir: -0.15, spread: 0.6, speed: [300, 1700], life: [220, 900], cols: ["#fff3cf", "#ffb04a", "#ff7a2a"], w: 3.4, seed: 5 });
            S.beam((c) => { const q = seg(after, 0, 110, ease.out3); c.moveTo(lerp(-hw, hw, q) * 1.1, y + 60 + 150 * q); c.lineTo(-hw * 1.1, y + 60); }, "#bfeaff", 5 * k, k);
        }
        S.cam({ ...cam, zoom: 1 + (cam.zoom - 1) * 1.6 }, 1, () => face(S, env[1], hw, t, eye, after));
        if (on) title(S, env[2], after, t, -175 * clamp((hw - 450) / 300), lerp(395, 222, clamp((hw - 450) / 300)));
        S.bloom(0.95); S.flash(on ? 0.34 * Math.exp(-after / 70) : 0, "#ffd9cf"); S.bars = seg(t, 0, 240, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.05;
    },
};

function face(S, cv, hw, t, eye, after) {
    const { ctx: c, g } = S, sc = 1.12, x = hw - Math.min(262, hw * 0.33) + keys(t, [[0, 210], [1100, 40, ease.out2], [3800, 10]]), y = 14, put = (i, a, k = c) => { k.globalAlpha = a; k.drawImage(cv, i * 440, 0, 440, 667, -220, -313, 440, 667); k.globalAlpha = 1; };
    c.save(); c.translate(x, y); c.scale(sc, sc); g.save(); g.translate(x, y); g.scale(sc, sc);
    S.puff(c, 0, 0, 420, "#000104", 0.8, 560); put(0, 1);
    if (eye > 0) { c.globalCompositeOperation = "lighter"; put(1, eye); c.globalCompositeOperation = "source-over"; }
    for (const s of [-1, 1]) {
        c.fillStyle = "#06090d"; c.beginPath(); c.arc(s * 74, -24, 27, 0, TAU); c.fill(); c.strokeStyle = "#4d6b7c"; c.lineWidth = 3; c.stroke(); c.strokeStyle = "#1b2a35"; c.lineWidth = 5; c.beginPath(); c.arc(s * 74, -24, 19, 0, TAU); c.stroke();
        S.both((k) => { k.save(); if (k === c) k.globalCompositeOperation = "lighter"; S.puff(k, s * 74, -24, 105, "#ff1208", eye * 0.5); S.puff(k, s * 74, -24, 36, RED, eye); S.puff(k, s * 74, -24, 11, "#ffd0b8", eye); k.restore(); });
    }
    c.restore(); g.restore();
    if (after >= 0) S.flare(x - 74 * sc, y - 24 * sc, 0.1 + 0.5 * Math.exp(-after / 260), RED, 0.7);
}

function title(S, [cv, w, h], after, t, x, y) {
    const c = S.ctx, k = seg(after, 60, 420, ease.out4), out = 1 - seg(t, 3560, 3790); if (k <= 0) return;
    const sl = -0.16, gap = lerp(90, 3.2, k), slide = (1 - k) * 240, hot = Math.exp(-Math.max(0, after - 160) / 650);
    c.save(); c.translate(x, y); S.puff(c, 0, 10, w * 0.62, "#000308", 0.75 * k * out, 130); c.globalAlpha = clamp(after / 140) * out;
    for (const s of [-1, 1]) {                                                                                  // cut along a slanted line; the halves slide home
        c.save(); c.translate(s * slide, s * gap * 0.5); c.beginPath(); c.moveTo(-w, -w * sl); c.lineTo(w, w * sl); c.lineTo(w, s * 400); c.lineTo(-w, s * 400); c.closePath(); c.clip(); c.drawImage(cv, -w / 2 + s * 3, -h / 2, w, h); c.restore();
    }
    const sh = seg(after, 700, 1500, ease.inOut); if (sh > 0 && sh < 1) { c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, lerp(-w / 2, w / 2, sh), 0, 130, "#bfeaff", 0.5 * Math.sin(sh * Math.PI), 70); c.restore(); }
    c.restore();
    S.both((q) => { q.save(); q.translate(x, y); q.globalAlpha = hot * out; q.globalCompositeOperation = "lighter"; q.strokeStyle = q === c ? "#ffc9a0" : RED; q.lineWidth = q === c ? 2.4 : 9; q.beginPath(); q.moveTo(-w * 0.52, -w * 0.52 * sl); q.lineTo(w * 0.52, w * 0.52 * sl); q.stroke(); q.restore(); });
    S.sparks({ t0: HIT + 60, n: 60, x: x + w * 0.45, y: y + w * 0.45 * sl, dir: -0.6, spread: 0.9, speed: [200, 1100], life: [200, 800], cols: ["#fff3cf", "#ffb04a"], w: 2.6, seed: 8 });
}
