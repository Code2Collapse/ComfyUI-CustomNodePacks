/** Voxel night: block hills under a square moon; a falling star block hits, the land ripples, and the blocks build the title. */
import { TAU, clamp, ease, hash, keys, lerp, seg } from "./lib.mjs";

const HIT = 1180, U = 34;
const iso = (x, y, z) => [(x - y) * U, (x + y) * U * 0.5 - z * U * 1.06];
const shade = (hex, k) => { const n = parseInt(hex.slice(1), 16), f = (v) => Math.round(clamp(v * k, 0, 255)); return `rgb(${f(n >> 16)},${f((n >> 8) & 255)},${f(n & 255)})`; };

/** One block: top, left and right faces. */
function cube(c, px, py, s, col, light = 1) {
    const a = s, b = s * 0.5, h = s * 1.06;
    c.fillStyle = shade(col, 1.12 * light); c.beginPath(); c.moveTo(px, py - h); c.lineTo(px + a, py - h + b); c.lineTo(px, py - h + 2 * b); c.lineTo(px - a, py - h + b); c.fill();
    c.fillStyle = shade(col, 0.72 * light); c.beginPath(); c.moveTo(px - a, py - h + b); c.lineTo(px, py - h + 2 * b); c.lineTo(px, py + 2 * b); c.lineTo(px - a, py + b); c.fill();
    c.fillStyle = shade(col, 0.42 * light); c.beginPath(); c.moveTo(px + a, py - h + b); c.lineTo(px, py - h + 2 * b); c.lineTo(px, py + 2 * b); c.lineTo(px + a, py + b); c.fill();
}
const height = (x, y) => Math.round(1.6 + Math.sin(x * 0.34 + 1) * 1.3 + Math.cos(y * 0.41) * 1.3 + Math.sin((x + y) * 0.19) * 1.4 - 2.3 * Math.exp(-(x * x + y * y) / 22));

export default {
    id: "film-voxel-night", dur: 3500, hit: HIT, hold: 70,
    draw(S, t) {
        const { ctx, g } = S, hw = S.hw, after = t - HIT, s = after / 1000;
        const cam = { x: keys(t, [[0, -90], [HIT, 0, ease.out2], [3500, 34]]), y: keys(t, [[0, 60], [HIT, 20], [2000, 60]]), zoom: keys(t, [[0, 1.06], [HIT + 40, 1.12, ease.in3], [1800, 1.0, ease.out3], [3500, 1.04]]), shake: after >= 0 ? 17 * Math.exp(-after / 120) : 0 };
        S.cam(cam, 0.1, (c) => {
            const q = c.createLinearGradient(0, -600, 0, 400); q.addColorStop(0, "#070a24"); q.addColorStop(0.6, "#1b2560"); q.addColorStop(1, "#3b5a9a"); c.fillStyle = q; c.fillRect(-hw - 120, -640, S.w + 240, 1300);
            for (let i = 0; i < 90; i++) { const z = 2 + Math.floor(hash(i + 9) * 3) * 1.6; c.globalAlpha = 0.35 + 0.55 * Math.abs(Math.sin(t * 0.0016 + i * 2)); c.fillStyle = "#e7f0ff"; c.fillRect(Math.round((hash(i) - 0.5) * S.w), Math.round(-520 + hash(i + 50) * 560), z, z); } c.globalAlpha = 1;
            S.puff(c, -470, -290, 300, "#a9c8ff", 0.6); c.fillStyle = "#eef4ff"; c.fillRect(-530, -350, 120, 120); c.fillStyle = "#c9d8f4"; for (const [x, y, w] of [[-512, -330, 26], [-460, -290, 34], [-500, -270, 18], [-446, -336, 16]]) c.fillRect(x, y, w, w);
            for (let i = 0; i < 6; i++) { const x = ((i * 430 + t * 0.02) % (S.w + 600)) - hw - 300, y = -330 + (i % 3) * 110; c.fillStyle = "rgba(190,210,255,0.16)"; c.fillRect(x, y, 230, 26); c.fillRect(x + 48, y - 24, 120, 26); c.fillRect(x + 90, y + 26, 170, 22); }
        });
        S.cam(cam, 0.4, (c) => { for (let i = 0; i < 30; i++) { const h = 60 + Math.round(hash(i + 3) * 5) * 30; c.fillStyle = i % 2 ? "#16224f" : "#1a2a5c"; c.fillRect(-hw - 260 + i * 80, 110 - h, 82, 600); } S.puff(c, 0, 150, hw * 1.3, "#5c86cf", 0.5, 90); });
        const ox = 0, oy = 250, R = 15, wave = after > 0 ? s * 19 : -9;
        S.cam(cam, 1, (c, gg) => {
            for (let d = -2 * R; d <= 2 * R; d++) for (let x = Math.max(-R, d - R); x <= Math.min(R, d + R); x++) {   // land, back to front
                const y = d - x, r = Math.hypot(x, y), z = height(x, y), p0 = iso(x, y, z);
                if (Math.abs(p0[0]) > hw + 160) continue;
                const w = after > 0 ? Math.max(0, 1 - Math.abs(r - wave) / 2.6) * 2.5 * Math.exp(-s * 1.1) : 0, p = iso(x, y, z + w), n = hash(x * 13 + y * 71);
                const crater = after > 0 && r < 2.4, glow = after > 0 ? Math.exp(-r / 3.2 - s * 0.9) : 0;
                const col = crater ? "#33405e" : z <= -1 ? "#2c6fb0" : n > 0.93 ? "#8ad06a" : z > 3 ? "#cfe0ee" : n > 0.5 ? "#3f9a55" : "#378a4c", L = 0.5 + 0.1 * clamp(z / 4) + w * 0.32 + glow * 0.5;
                for (let k = 2; k >= 0; k--) cube(c, ox + p[0], oy + p[1] + k * U * 1.06, U, k ? (k === 1 ? "#7a5a3c" : "#59606e") : col, L * (1 - k * 0.12));
                if (w > 0.5) { gg.globalAlpha = w * 0.16; gg.fillStyle = "#5fd8ff"; gg.beginPath(); gg.arc(ox + p[0], oy + p[1] - U * 0.5, U, 0, 7); gg.fill(); gg.globalAlpha = 1; }
                if (n > 0.965 && r > 6 && z > -1) { const h = 3; for (let k = 1; k <= h; k++) cube(c, ox + p[0], oy + p[1] - k * U * 0.8, U * 0.5, "#6b4a2e", 0.6); for (const [a, b, q] of [[-0.7, 0, 3], [0.7, 0, 3], [0, 0.3, 3], [0, 0, 4]]) cube(c, ox + p[0] + a * U, oy + p[1] - q * U * 0.95 + b * U, U * 0.82, "#2d7d52", 0.72 + w * 0.2); }
            }
            const hit = [ox + iso(0, 0, height(0, 0))[0], oy + iso(0, 0, height(0, 0))[1] - 30];
            if (after < 0) {                                        // the star block comes down
                const k = seg(t, 420, HIT, ease.in2), p = [lerp(620, hit[0], k), lerp(-760, hit[1], k)];
                for (let i = 1; i < 13; i++) { const q = Math.max(0, k - i * 0.03), x = lerp(620, hit[0], q), y = lerp(-760, hit[1], q), z = 30 * (1 - i / 14); S.both((m) => { m.globalAlpha = 0.6 * (1 - i / 13); m.fillStyle = i % 2 ? "#54e0ff" : "#b7f4ff"; m.fillRect(x - z / 2 + Math.sin(i * 4) * 9, y - z / 2, z, z); m.globalAlpha = 1; }); }
                S.both((m) => S.puff(m, p[0], p[1] - 20, 170, "#4fdcff", 0.9)); c.save(); cube(c, p[0], p[1], 34, "#9bf2ff", 1.1); c.restore();
            } else {
                for (let i = 0; i < 90 * S.I; i++) {                // thrown blocks
                    const a = hash(i) * TAU, v = 130 + hash(i + 20) * 620, L = 0.9 + hash(i + 4) * 0.7; if (s > L) continue;
                    const x = hit[0] + Math.cos(a) * v * s, y = hit[1] + Math.sin(a) * v * s * 0.45 - (620 + hash(i + 8) * 560) * s + 1150 * s * s; cube(c, x, y, (7 + hash(i + 3) * 13) * (1 - s / L * 0.6), ["#54e0ff", "#3f9a55", "#7a5a3c", "#9aa4b4"][i % 4], 1);
                }
                S.flare(hit[0], hit[1], 0.85 * Math.exp(-after / 170), "#5fdcff", 0.8); S.both((m) => S.puff(m, hit[0], hit[1], 260, "#36cfff", 0.7 * Math.exp(-s * 0.8)));
            }
        });
        S.bloom(0.9);
        if (t > 1400) S.cam({ ...cam, x: 0, y: 0 }, 0.3, (c) => title(S, c, t));
        S.flash(after >= 0 ? 0.34 * Math.exp(-after / 60) : 0, "#d4f6ff");
        S.grainA = 0.03; S.bars = 0;
    },
};

/** Turn the title into a grid of cells once, then fly one block to each cell. */
function cells(S) {
    if (S._vc?.text === S.text) return S._vc;
    const out = new Map(), big = S.title(100, 2.3), H = 7;
    if (big) for (const gl of big.glyphs) {                          // walk each letter stroke cell by cell: even, one block thick
        const ox = Math.round((gl.x + big.w / 2) / big.u);
        for (const l of gl.lines) for (let i = 1; i < l.length; i++) {
            const P = (p) => [ox + Math.round((p[0] - gl.x) / big.u), Math.round((p[1] + big.h / 2) / big.u)], [x0, y0] = P(l[i - 1]), [x1, y1] = P(l[i]), n = Math.max(Math.abs(x1 - x0), Math.abs(y1 - y0), 1);
            for (let j = 0; j <= n; j++) { const x = Math.round(lerp(x0, x1, j / n)), y = Math.round(lerp(y0, y1, j / n)); out.set(`${x},${y}`, [x, y]); }
        }
    }
    else {
        const c = document.createElement("canvas"), W = 110, q = (c.width = W, c.height = 14, c.getContext("2d", { willReadFrequently: true })); q.font = "bold 13px sans-serif"; q.textAlign = "center"; q.textBaseline = "middle"; q.fillText(S.text, W / 2, 7, W);
        const d = q.getImageData(0, 0, W, 14).data; for (let y = 0; y < 14; y++) for (let x = 0; x < W; x++) if (d[(y * W + x) * 4 + 3] > 120) out.set(`${x},${y}`, [x, y - 3]);
    }
    const all = [...out.values()], lo = Math.min(...all.map((p) => p[0])), hi = Math.max(...all.map((p) => p[0]));
    return (S._vc = { text: S.text, out: all, lo, hi, H });
}
function title(S, c, t) {
    const { out, lo, hi, H } = cells(S), n = hi - lo + 1, z = Math.min(26, (S.w * 0.84) / n), end = seg(t, 3150, 3480, ease.in2);
    const dk = seg(t, 1450, 1900) * (1 - end); for (let i = 0; i < 2; i++) S.puff(c, 0, -160, n * z * 0.78, "#03061a", 0.9 * dk, 250);
    out.sort((a, b) => a[1] - b[1] || b[0] - a[0]);
    for (const [x, y] of [...out].reverse()) {
        const i = x * 31 + y * 7, at = 1420 + (x - lo) / n * 420 + hash(i) * 160, k = seg(t, at, at + 340, ease.out3); if (k <= 0) continue;
        const tx = (x - lo - n / 2 + 0.5) * z, ty = -160 + (y - H / 2 + 0.5) * z, sx = tx * 0.4 + (hash(i + 2) - 0.5) * 500, px = lerp(sx, tx, k), py = lerp(360, ty, k) - Math.sin(k * Math.PI) * 90 + end * (200 + hash(i) * 900) * end;
        const pop = seg(t, at + 300, at + 460), w = z * 0.5 * (1 + 0.35 * Math.sin(pop * Math.PI)), col = ["#fff3c4", "#ffe59a", "#ffd569", "#ffc044", "#ffa532", "#f78b2a", "#e87426"][clamp(y, 0, 6)], L = 1 + 0.55 * Math.sin(pop * Math.PI);
        c.globalAlpha = 1 - end;                                     // front face, lit top and side: a solid block
        c.fillStyle = shade(col, 0.4); c.fillRect(px - w + 6, py - w + 6, w * 2, w * 2); c.fillStyle = shade(col, 1.0 * L); c.fillRect(px - w, py - w, w * 2, w * 2);
        c.fillStyle = shade(col, 1.35 * L); c.fillRect(px - w, py - w, w * 2, w * 0.45); c.fillStyle = shade(col, 0.75 * L); c.fillRect(px + w * 0.55, py - w, w * 0.45, w * 2); c.globalAlpha = 1;
    }
}
