/**
 * Neo slide (Akira): a long red bike drops out of the night expressway, its tail light drawing ribbons through the city,
 * turns broadside and slides to a stop in front of the camera - and a silent white dome opens over the towers behind it.
 * Cel look: flat tones, ink lines, hard shadow shapes. The bike, the rider and all stickers are drawn here.
 */
import { TAU, clamp, ease, hash, keys, lerp, poly, rgba, seg } from "./lib.mjs";
import { bolt, fbm, pixels, smoke, smokeSprite, smooth } from "./machines_kit.mjs";
import { bike, front } from "./machines_bike.mjs";

const HIT = 1560, HY = 18, F = 620, INK = "#0b0610", DUST = ["#140d26", "#3a2d58", "#7d6c98", "#c9bedb", "#fff6ee"];

/** Painted once: sky, the far city, the near towers. */
function city(S) {
    const W = S.hw * 2 + 360, X = W / 2;
    const far = S.bake("ns:far", W, 900, (c) => {
        const q = c.createLinearGradient(0, -450, 0, 90); for (const [k, v] of [[0, "#03040f"], [0.4, "#0a1230"], [0.72, "#173056"], [0.9, "#2f6a7c"], [1, "#e08a4c"]]) q.addColorStop(k, v); c.fillStyle = q; c.fillRect(-X, -450, W, 900);
        c.drawImage(pixels(240, 120, (x, y) => [150, 110, 140, 0.34 * smooth(0.48, 0.85, fbm(x * 0.03 + 9, y * 0.07 + 2, 5)) * (y / 120)]), -X, -450, W, 520);
        S.puff(c, 0, 60, 760, "#ff9a52", 0.55, 190);
        const row = (n, lo, hi, body, edge, dens, seed, mid) => {
            for (let i = 0; i < n; i++) {
                const x = -X + (i + hash(i + seed) * 0.7) * (W / n), w = (W / n) * (0.75 + hash(i * 3 + seed) * 0.9), cen = Math.exp(-(((x + w / 2) / (S.hw * 0.62)) ** 2)), h = lo + hash(i * 7 + seed) ** 1.6 * (hi - lo) * (mid ? 0.35 + cen : 1.25 - cen), y = 72 - h;
                const g = c.createLinearGradient(0, y, 0, 72); g.addColorStop(0, body[0]); g.addColorStop(1, body[1]); c.fillStyle = g; c.beginPath();
                const cut = (hash(i + seed + 2) * 4) | 0;
                if (cut === 0) poly(c, [[x, 72], [x, y + 18], [x + w * 0.4, y], [x + w, y], [x + w, 72]]); else if (cut === 1) poly(c, [[x, 72], [x, y + 30], [x + w * 0.22, y + 30], [x + w * 0.22, y], [x + w * 0.8, y], [x + w * 0.8, y + 46], [x + w, y + 46], [x + w, 72]]); else c.rect(x, y, w, h);
                c.fill(); c.fillStyle = edge; c.globalAlpha = 0.6; c.fillRect(x + w - 2, y + (cut === 1 ? 46 : 0), 2, h); c.globalAlpha = 1;
                const sx = 5 + hash(i + seed) * 3, sy = 6 + hash(i + seed + 1) * 4, hue = hash(i + seed + 5);
                for (let a = y + 12; a < 66; a += sy) {
                    if (hash(a * 3 + i) > 0.86) continue;
                    for (let b = x + 4; b < x + w - 5; b += sx) { const z = hash(a * 13.1 + b * 7.7 + seed); if (z > dens) { c.globalAlpha = 0.35 + ((z - dens) / (1 - dens)) * 0.65; c.fillStyle = z > 0.985 ? "#ffffff" : hue > 0.55 ? "#ffc878" : hue > 0.25 ? "#8fe6e0" : "#ff9a8a"; c.fillRect(b, a, sx * 0.55, sy * 0.45); } }
                }
                c.globalAlpha = 1; if (hash(i + seed + 8) > 0.72) { c.strokeStyle = body[0]; c.lineWidth = 2.5; c.beginPath(); c.moveTo(x + w * 0.5, y); c.lineTo(x + w * 0.5, y - 40); c.stroke(); c.fillStyle = "#ff3b30"; c.fillRect(x + w * 0.5 - 2, y - 43, 4, 4); }
            }
        };
        row(86, 60, 330, ["#1c3358", "#3f6a80"], "#5aa0ae", 0.7, 3, 1); row(52, 70, 400, ["#101c3c", "#274a66"], "#4fa3b8", 0.66, 50, 1);
        const h = c.createLinearGradient(0, -120, 0, 74); h.addColorStop(0, "rgba(60,130,150,0)"); h.addColorStop(1, "rgba(255,150,90,.42)"); c.fillStyle = h; c.fillRect(-X, -120, W, 194);
        row(26, 70, 470, ["#080c20", "#14263f"], "#3d8aa8", 0.62, 120, 0);
        for (let i = 0; i < 13; i++) {                                                                          // signs: abstract strokes, no real words
            const s = i % 2 ? 1 : -1, x = s * (S.hw * (0.34 + hash(i + 4) * 0.72)), y = -260 + hash(i + 14) * 230, w = 20 + hash(i) * 22, hh = 70 + hash(i + 7) * 90, col = ["#ff2d4a", "#22e0e8", "#ffd23e", "#ff5ad0"][i % 4];
            c.fillStyle = "#05060f"; c.fillRect(x - 3, y - 3, w + 6, hh + 6); S.puff(c, x + w / 2, y + hh / 2, hh * 1.1, col, 0.4); c.fillStyle = rgba(col, 0.26); c.fillRect(x, y, w, hh); c.strokeStyle = col; c.lineWidth = 2.4; c.strokeRect(x, y, w, hh); c.lineWidth = 3.4; c.beginPath();
            for (let j = 0; j < hh / 24 - 1; j++) { const a = y + 8 + j * 24, k = hash(i * 5 + j); c.moveTo(x + 5, a + 3); c.lineTo(x + w - 5, a + 3); c.moveTo(x + w * (0.3 + k * 0.4), a); c.lineTo(x + w * (0.3 + k * 0.4), a + 15); if (k > 0.4) { c.moveTo(x + 6, a + 15); c.lineTo(x + w - 6, a + 12); } }
            c.stroke();
        }
    }, 0.9);
    return [far, W];
}

/** Expressway: one picture for the still parts, moving marks are drawn over it. */
function road(S, W) {
    return S.bake("ns:road", W, 520, (c) => {
        const X = W / 2, q = c.createLinearGradient(0, -260, 0, 220); q.addColorStop(0, "#6b5a68"); q.addColorStop(0.06, "#34324c"); q.addColorStop(0.4, "#17182c"); q.addColorStop(1, "#090913"); c.fillStyle = q; c.fillRect(-X, -260, W, 520);
        c.globalCompositeOperation = "lighter"; for (let i = 0; i < 120; i++) { const x = (hash(i) - 0.5) * W * 0.9, k = hash(i + 9); S.puff(c, x * (0.4 + k * 0.6), -252 + k * 190, 10 + k * 34, ["#ff9a52", "#2fd6e0", "#ff3d55", "#ffd27a"][i & 3], 0.2, 30 + k * 130); }
        c.globalCompositeOperation = "source-over"; c.drawImage(pixels(300, 130, (x, y) => { const v = fbm(x * 0.4, y * 0.9, 4); return v > 0.5 ? [0, 0, 8, (v - 0.5) * 1.5] : [190, 190, 230, (0.5 - v) * 0.22]; }), -X, -260, W, 520);
    }, 0.6);
}

/** Screen path of the bike: [x, ground y, scale, broadside 0..1, roll]. */
const straight = (k) => k;
const RIDE = [[0, [64, HY + 10, 0.03, 0, 0]], [520, [150, HY + 40, 0.17, 0, 0.1], ease.in2], [760, [300, HY + 88, 0.36, 0, -0.1], ease.in2], [900, [330, HY + 120, 0.52, 0.5, -0.16], straight], [1010, [262, HY + 156, 0.7, 1, -0.13], straight], [HIT, [-20, 292, 1.12, 1, -0.02], ease.out3], [HIT + 130, [-30, 293, 1.13, 1, 0.022], ease.out2], [HIT + 330, [-30, 293, 1.13, 1, 0]], [3800, [-36, 294, 1.14, 1, 0]]];
const ride = (t) => keys(t, RIDE);

function ribbons(S, t, after) {
    const fade = 1 - seg(after, 500, 1900); if (fade <= 0) return;
    const N = 34, [x, y, z, w, roll] = ride(t), e = [x + (398 * Math.cos(roll) + 172 * Math.sin(roll)) * z * w, y + (398 * Math.sin(roll) * w - lerp(140, 172, w) * Math.cos(roll)) * z], a = [112, HY + 2], far = Math.min(S.hw * 1.12, e[0] + 560), pts = [];
    const b = [lerp(a[0], far * 0.8, w), lerp(a[1], HY + 14, w)], d = [lerp(a[0], far, w), lerp(a[1], e[1] - 14, w)];      // the line it has ridden: out of the city, wide to the right, back to the tail lamp
    for (let i = 0; i <= N; i++) { const k = i / N, q = 1 - k, f = (u) => q * q * q * a[u] + 3 * q * q * k * b[u] + 3 * q * k * k * d[u] + k * k * k * e[u]; pts.push([f(0), f(1), lerp(0.05, z, k ** 1.5)]); }
    for (const c of [S.ctx, S.g]) {
        c.save(); c.globalCompositeOperation = "lighter";
        for (const [off, w, col, a] of [[0, 15, "#ff1c24", 0.95], [0, 5, "#ffd9c4", 1], [20, 5, "#ff3a1c", 0.8], [-19, 4, "#ff2a5a", 0.7], [44, 3.4, "#ff8a3a", 0.6], [-42, 2.6, "#38d8ff", 0.55], [86, 5, "#38d8ff", 0.6], [112, 2.4, "#bdf6ff", 0.5]]) {
            c.fillStyle = col; c.globalAlpha = a * fade * (c === S.g ? 0.55 : 1); c.beginPath(); const up = [], dn = [];
            for (let i = 0; i <= N; i++) { const p = pts[i], y = p[1] + off * p[2], h = (w * p[2] + 0.5) * (c === S.g ? 1.8 : 1) * 0.5; up.push([p[0], y - h]); dn.push([p[0], y + h]); }
            poly(c, up.concat(dn.reverse())); c.fill();
        }
        c.restore();
    }
}

/** The dome: a clean white half-ball of light growing out of the city. */
function dome(S, c, after) {
    if (after < 0) return 0;
    const k = seg(after, 0, 1500, ease.out3), R = lerp(8, Math.min(430, S.hw * 0.55), k), x = 120, y = HY + 62;
    c.save(); c.beginPath(); c.rect(-S.hw - 200, -700, S.w + 400, 700 + HY + 56); c.clip();
    c.globalCompositeOperation = "lighter"; S.puff(c, x, y, R * 2.7, "#8fdcff", 0.75 * k + 0.2); c.globalCompositeOperation = "source-over";
    const q = c.createRadialGradient(x - R * 0.1, y - R * 0.3, R * 0.1, x, y, R); q.addColorStop(0, "#ffffff"); q.addColorStop(0.72, "#fbfeff"); q.addColorStop(0.93, "#cdeffb"); q.addColorStop(1, "#8fd4ee"); c.fillStyle = q; c.beginPath(); c.arc(x, y, R, 0, TAU); c.fill();
    c.strokeStyle = "#ffffff"; c.lineWidth = 3; c.stroke();
    for (let i = 0; i < 3; i++) { const a = seg(after, 80 + i * 220, 900 + i * 260, ease.out2); if (a > 0 && a < 1) { c.globalAlpha = (1 - a) * 0.7; c.lineWidth = 10 * (1 - a) + 1; c.strokeStyle = "#d9f7ff"; c.beginPath(); c.ellipse(x, y, R + a * 800, (R + a * 800) * 0.16, 0, 0, TAU); c.stroke(); } }
    c.restore(); S.puff(S.g, x, y - R * 0.3, R * 1.1, "#9fdcf5", 0.35); return k;
}

/** Nearest towers as black cut-outs against the light, and pieces of the city that lift into the air. */
function ruin(S, c, W, after, lit) {
    const row = S.bake("ns:cut", W, 260, (b) => {
        for (let i = 0; i < 34; i++) {
            const x = -W / 2 + (i + hash(i + 60) * 0.5) * (W / 34), w = (W / 34) * (0.5 + hash(i + 70) * 0.8), h = 26 + hash(i + 80) ** 2 * 150, y = 130 - h, mid = 120 - x, cut = (hash(i + 90) * 3) | 0;
            b.fillStyle = "#070915"; b.beginPath(); if (cut) b.rect(x, y, w, h); else poly(b, [[x, 130], [x, y + 16], [x + w * 0.45, y], [x + w, y + 6], [x + w, 130]]); b.fill();
            if (h > 90) { b.fillRect(x + w * 0.3, y - 34, 3, 36); b.fillRect(x + w * 0.16, y - 14, w * 0.4, 15); }
            b.fillStyle = "#c9f2ff"; b.globalAlpha = clamp(1.1 - Math.abs(mid) / 700); b.fillRect(mid > 0 ? x + w - 2.4 : x, y + 6, 2.4, h); b.fillRect(x, y, w, 1.6); b.globalAlpha = 1;
            for (let k = 0; k < 7; k++) if (hash(i * 9 + k) > 0.6) { b.fillStyle = "#ffbf74"; b.fillRect(x + 5 + hash(i + k) * (w - 12), y + 12 + k * 15, 4, 3); }
        }
    }, 0.9);
    c.globalAlpha = clamp(after / 120); c.drawImage(row, -W / 2, HY - 196, W, 250); c.globalAlpha = 1;
    const T = after / 1000;
    for (let i = 0; i < 64; i++) {
        const h = hash(i + 200), q = T - 0.12 - h * 0.35; if (q <= 0) continue;
        const a = -Math.PI * (0.06 + hash(i + 210) * 0.88), v = 250 + hash(i + 220) * 620, e = (1 - Math.exp(-q * 1.5)) / 1.5, x = 120 + Math.cos(a) * (120 + v * e), y = HY + 20 + Math.sin(a) * (60 + v * e * 0.8), r = 3 + hash(i + 230) ** 3 * 26, g = i + q * (hash(i + 240) - 0.5) * 3;
        const p = []; for (let k = 0; k < 5; k++) { const u = g + (k / 5) * TAU, d = r * (0.6 + hash(i * 5 + k) * 0.6); p.push([x + Math.cos(u) * d, y + Math.sin(u) * d * 0.8]); }
        c.fillStyle = r > 12 ? "#0a0c1a" : "#1a1c30"; c.beginPath(); poly(c, p); c.fill(); c.strokeStyle = "#d4f5ff"; c.lineWidth = 1 + r * 0.06; c.beginPath(); c.moveTo(p[0][0], p[0][1]); c.lineTo(p[1][0], p[1][1]); c.lineTo(p[2][0], p[2][1]); c.stroke();
    }
}

export default {
    id: "film-neo-slide", dur: 3800, hit: HIT, hold: 70,
    draw(S, t) {
        const { ctx } = S, after = t - HIT, on = after >= 0, [far, W] = city(S), rd = road(S, W), bk = bike(S), p = ride(t);
        for (let i = 0; i < 4; i++) smokeSprite(S, "ns", DUST, i);
        const cam = { x: keys(t, [[0, 60], [760, 120], [HIT, 0, ease.out2], [3800, -24]]), y: keys(t, [[0, -34], [760, 8], [HIT, 0]]), zoom: keys(t, [[0, 1.3], [760, 1.12], [HIT, 1, ease.out2], [HIT + 80, 1.045, ease.out3], [3800, 1.09]]), roll: keys(t, [[0, 0.03], [700, -0.055], [1150, 0.05], [HIT + 40, -0.012], [3800, 0]]), shake: on ? 9 * Math.exp(-after / 130) : t > 840 ? 2.5 : 0 };
        let lit = 0;
        S.cam(cam, 0.5, (c) => {
            c.drawImage(far, 0, 0, far.width, 2, -W / 2, -640, W, 192); c.drawImage(far, -W / 2, -450, W, 900); if (!on) searchLights(c, t);
            lit = dome(S, c, after); if (lit) ruin(S, c, W, after, lit);
        });
        S.cam(cam, 1, (c) => {
            c.drawImage(rd, -W / 2, HY - 2, W, 520);
            if (lit) { c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, 120, HY + 10, 820, "#bfeeff", 0.62 * lit, 250); c.globalAlpha = 0.16 * lit; c.fillStyle = "#9fdcf0"; c.fillRect(-W / 2, HY, W, 500); c.restore(); }
            lanes(S, c, t); skid(c, t);
        });
        S.cam(cam, 1, (c) => {
            ribbons(S, t, after); dust(S, c, t, 0, lit);
            const [x, y, s, w, roll] = p, al = clamp((s - 0.02) * 30);
            if (w < 1) front(c, x, y, s * 1.05 * (1 + w * 0.2), t);
            if (w > 0.02) {
                const put = (k) => { k.save(); k.translate(x, y); k.rotate(roll); k.scale(s * lerp(0.2, 1, w), s); k.drawImage(bk, -480, -380, 940, 420); k.restore(); };
                S.puff(c, x + 10 * s, y + 4, 430 * s, "#020108", 0.9, 34 * s);
                c.save(); c.globalAlpha = 0.2 * w; c.translate(0, y * 2 + 4); c.scale(1, -1); put(c); c.restore(); c.globalAlpha = w; put(c); c.globalAlpha = 1;
                if (lit > 0) { c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = 0.16 * lit; put(c); c.restore(); }
            }
            lamps(S, c, p, t, after, al); dust(S, c, t, 1, lit);
        });
        S.bloom(0.95); title(S, ctx, after, t);
        S.flash(on ? 0.36 * Math.exp(-after / 90) : 0, "#dff6ff"); S.bars = seg(t, 0, 240, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.055;
    },
};

function searchLights(c, t) {
    c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = 0.13; c.fillStyle = "#a8e6ff";
    for (let i = 0; i < 2; i++) { const a = -1.9 + i * 0.7 + Math.sin(t * 0.0011 + i * 2) * 0.25, x = i * 360 - 260; c.beginPath(); poly(c, [[x, 60], [x + Math.cos(a - 0.035) * 900, 60 + Math.sin(a - 0.035) * 900], [x + Math.cos(a + 0.035) * 900, 60 + Math.sin(a + 0.035) * 900]]); c.fill(); }
    c.restore();
}

/** Walls with a light line, lane marks and lamps, all running towards the camera. */
function lanes(S, c, t) {
    const P = (x, z) => [110 + (x * F) / z, HY + (1.5 * F) / z], run = keys(t, [[0, 0], [800, 46, ease.in2], [HIT, 74, ease.out3]]);
    for (const s of [-1, 1]) {
        const a = P(s * 9, 90), b = P(s * 9, 2); c.fillStyle = "#0a0e1e"; c.beginPath(); poly(c, [[a[0], HY - 4], [a[0], a[1]], [b[0], b[1] - 270], [s * 4000, b[1] - 270], [s * 4000, HY - 4]]); c.fill(); c.fillStyle = "#0d0c1c"; c.beginPath(); poly(c, [a, [a[0], a[1] - 6], [b[0], b[1] - 270], b]); c.fill();
        S.beam((k) => { k.moveTo(a[0], a[1] - 6); k.lineTo(b[0], b[1] - 270); }, s < 0 ? "#ffae5a" : "#39dcec", 2.2, 0.75);
    }
    c.fillStyle = "#d9d2c4"; c.globalAlpha = 0.6;
    for (let l = -1; l < 2; l += 2) for (let i = 0; i < 16; i++) { const z = 2 + (((i * 5 - run) % 80) + 80) % 80, e = Math.max(1.8, z - 1.6); if (z < 2.4) continue; c.beginPath(); poly(c, [P(l * 3 - 0.1, z), P(l * 3 + 0.1, z), P(l * 3 + 0.1, e), P(l * 3 - 0.1, e)]); c.fill(); }
    c.globalAlpha = 1;
    for (let i = 0; i < 12; i++) {
        const z = 3 + (((i * 8 - run * 1.3) % 96) + 96) % 96, s = i % 2 ? 1 : -1, b = P(s * 9.4, z), h = (6.4 * F) / z; if (z < 4) continue;
        c.strokeStyle = "#0b0a18"; c.lineWidth = (0.22 * F) / z; c.beginPath(); c.moveTo(b[0], b[1]); c.lineTo(b[0], b[1] - h); c.lineTo(b[0] - s * h * 0.3, b[1] - h * 1.04); c.stroke();
        S.both((k) => S.puff(k, b[0] - s * h * 0.3, b[1] - h * 1.03, 16 + (1.5 * F) / z, "#ffc27a", 0.95));
    }
}

function lamps(S, c, [x, y, s, w, roll], t, after, al) {
    const calm = 1 - 0.55 * seg(after, 0, 500);
    const ca = Math.cos(roll), sa = Math.sin(roll), at = (px, py) => [x + (px * ca - py * sa) * s, y + (px * sa + py * ca) * s], h = w < 0.5 ? [x, y - 130 * s] : at(-412, -130);
    for (const q of [c, S.g]) { q.save(); q.globalCompositeOperation = "lighter"; S.puff(q, h[0], h[1], 60 + 190 * s, "#bfeaff", 0.6 * al * calm); S.puff(q, h[0], h[1], 12 + 44 * s, "#ffffff", al); S.puff(q, h[0], h[1], 200 + 560 * s, "#9fdcff", 0.5 * al * calm, 5 + 7 * s); q.restore(); }
    if (w > 0.6) {
        const b = at(398, -172); S.both((q) => { q.save(); q.globalCompositeOperation = "lighter"; S.puff(q, b[0], b[1], 120 * s, "#ff1c24", 0.9 * w); S.puff(q, b[0], b[1], 28 * s, "#ffd0b0", w); q.restore(); });
        c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 4; i++) S.puff(c, h[0] - (90 + i * 120) * s, h[1] + (14 + i * 16) * s, (120 + i * 60) * s, "#bfeaff", 0.2 * w * calm, (44 + i * 26) * s); S.puff(c, h[0] - 260 * s, y + 4, 360 * s, "#bfeaff", 0.45 * w, 34 * s); c.restore();
    }
    if (t > 860 && after < 420) {                                                                               // blue arcs leap from the wheel hubs
        const a = clamp((420 - after) / 300) * clamp((t - 860) / 60), n = Math.floor(t / 66);
        for (const [i, hx, hy] of [[0, -300, -82], [1, 280, -86]]) for (let j = 0; j < 2; j++) {
            const o = at(hx, hy), e = at(hx + (hash(n + i * 9 + j) - 0.5) * 320, j ? -2 : hy - 130 * hash(n * 3 + i)), lines = bolt(o[0], o[1], e[0], e[1], n * 7 + i * 3 + j, 0.26, 2);
            S.both((q) => { q.save(); q.globalCompositeOperation = "lighter"; q.globalAlpha = a; q.strokeStyle = q === c ? "#dffaff" : "#2fa8ff"; for (const [pts, w2] of lines) { q.lineWidth = (q === c ? 2.6 : 7) * w2 + 0.6; q.beginPath(); poly(q, pts, false); q.stroke(); } q.restore(); });
        }
    }
    S.sparks({ t0: 1000, n: 46, x: 250, y: HY + 156, dir: -0.5, spread: 0.6, speed: [300, 1200], life: [260, 620], cols: ["#fff3cf", "#ffb04a"], w: 3, seed: 3 });
    S.sparks({ t0: HIT - 60, n: 46, x: 270, y: 296, dir: -0.45, spread: 0.5, speed: [300, 1300], life: [260, 800], cols: ["#fff3cf", "#8fe6ff"], w: 3.4, seed: 6 });
}

/** Black tyre marks in perspective, behind both wheels. */
function skid(c, t) {
    if (t < 940) return;
    const e = Math.min(t, HIT); c.save(); c.globalAlpha = 0.75 * (1 - seg(t, 2400, 3100)); c.fillStyle = "#04030a";
    for (const ox of [-300, 280]) {
        const a = [], b = []; for (let i = 0; i <= 16; i++) { const p = ride(lerp(930, e, i / 16)), x = p[0] + ox * p[2]; a.push([x - 18 * p[2], p[1] - 3]); b.push([x + 26 * p[2], p[1] + 5 * p[2]]); }
        c.beginPath(); poly(c, a.concat(b.reverse())); c.fill();
    }
    c.restore();
}

function dust(S, c, t, near, lit) {
    for (let i = 0; i < 64; i++) {
        const born = 880 + i * 11.5; if ((i % 3 === 0) !== !!near || t < born) continue;
        const a = (t - born) / 1000, p = ride(Math.min(born, HIT)), rear = i % 2, r = (40 + a * 190 * (1 + hash(i) * 0.5)) * p[2] * 1.15, A = 0.95 * clamp(a * 9) * clamp(1.25 - a * (near ? 1.1 : 0.55)); if (A <= 0) continue;
        const x = p[0] + (rear ? 300 : -280) * p[2] + a * 300 * (hash(i + 4) - 0.1) * p[2], y = p[1] - 14 * p[2] - a * 100 * hash(i + 8) * p[2] + (near ? 26 : 0);
        smoke(S, c, "ns", DUST, i, x, y, r, A * (near ? 0.5 : 0.92), i + a * 0.5, 0.72);
        if (lit > 0 && i % 4 === 1) { c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, x, y - r * 0.3, r, "#8fd4ee", 0.22 * lit * A); c.restore(); }
    }
}

/** Heavy red block letters, worn like printer's ink, with "finished" in two written signs beside them. */
function title(S, c, after, t) {
    const size = 112, L = S.title(size, 1.95), w = Math.min(S.w, (L ? L.w : S.w * 0.84) + 120), H = 230, cv = poster(S, size, w, H), k = seg(after, 260, 420, ease.out4);
    if (k <= 0) return;
    const out = 1 - seg(t, 3560, 3790), z = lerp(1.55, 1, k); c.save(); c.globalAlpha = k * out; c.translate(0, -232); c.scale(z, z); c.drawImage(cv, -w / 2, -H / 2, w, H); c.restore();
    const b = seg(after, 520, 700, ease.out3); if (b > 0) { c.save(); c.globalAlpha = b * out; c.translate(Math.min(S.hw - 70, w / 2 - 4), -116 + (1 - b) * 30); signs(c, 58); c.restore(); }
}
function poster(S, size, w, H) {
    return S.bake(`ns:title:${S.text}`, w, H, (c) => {
        const o = { size, track: 1.95, cap: "butt" }, lw = size * 0.25; c.save(); c.translate(8, 9); S.word(c, { ...o, w: lw + 9, col: INK }); c.restore(); S.word(c, { ...o, w: lw + 13, col: INK }); S.word(c, { ...o, w: lw + 6, col: "#fff4ea" });
        const g = c.createLinearGradient(0, -size * 0.6, 0, size * 0.6); g.addColorStop(0, "#ff2a22"); g.addColorStop(0.55, "#e00d18"); g.addColorStop(1, "#a3040f"); S.word(c, { ...o, w: lw, col: g });
        c.globalCompositeOperation = "source-atop"; c.drawImage(pixels(Math.round(w / 2), 115, (x, y) => { const v = fbm(x * 0.16, y * 0.34, 4); return v > 0.66 ? [70, 0, 8, (v - 0.66) * 3] : v < 0.3 ? [255, 120, 96, (0.3 - v) * 2.6] : null; }), -w / 2, -H / 2, w, H);
    });
}
/** Two written signs, "kan-ryo" = finished, as our own brush strokes. */
function signs(c, s) {
    const A = [[[5, 0], [5, 1.3]], [[0.6, 2.7], [0.6, 1.4], [9.4, 1.4], [9, 2.8]], [[2.6, 3.4], [7.4, 3.4]], [[0.9, 5.2], [9.1, 5.2]], [[4, 5.2], [3.7, 7.4], [0.9, 9.6]], [[6.1, 5.2], [6.1, 8.8], [9.2, 8.9], [9.4, 7.5]]], B = [[[1.4, 0.8], [8.4, 0.8], [5, 3.6]], [[5, 3.6], [5, 9], [3.2, 8.4]]], u = s / 10;
    for (const [lw, col] of [[u * 2.9, INK], [u * 1.35, "#fff4ea"]]) {
        c.strokeStyle = col; c.lineWidth = lw; c.lineCap = "square"; c.lineJoin = "miter";
        for (const [n, G] of [[0, A], [1, B]]) { c.beginPath(); for (const l of G) l.forEach((p, i) => (i ? c.lineTo((p[0] - 5) * u, p[1] * u + n * s * 1.16) : c.moveTo((p[0] - 5) * u, p[1] * u + n * s * 1.16))); c.stroke(); }
    }
}
