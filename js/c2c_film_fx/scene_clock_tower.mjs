/**
 * Clock tower (Back to the Future feel): a steel car races down a 1955 street to the courthouse. Lightning hits the clock,
 * runs down the wire and meets the hook on the car: a bang, the car is gone, two lines of fire stay on the road.
 *
 * World: metres, x across, y up, z down the street. The lens follows the car and rolls out after the bang.
 */
import { TAU, clamp, ease, hash, ik, keys, layout, lerp, limb, mix, rng, seg } from "./lib.mjs";
import { figure } from "./figure.mjs";

const HIT = 1540, STRIKE = 1240, F = 700, HY = 70, EYE = 1.75, TOWER = 124, WIRE = 67, CARX = 1.05;
const camZ = (t) => keys(t, [[0, -6], [HIT, 60, (k) => k ** 1.55], [2300, 67.5, ease.out3], [3850, 69.5, ease.out2]]);

export default {
    id: "film-clock-tower", dur: 3850, hit: HIT, hold: 90,
    draw(S, t) {
        const { ctx: c, g } = S, X = S.hw + 120, after = t - HIT, z0 = camZ(t), fire = after < 0 ? 0 : seg(after, 0, 160) * (1 - 0.35 * seg(after, 900, 2200));
        // one long light: the strike holds until the bang, then fades. The far flicker before it is soft cloud light only.
        const power = seg(t, 520, HIT, ease.in2), bolt = t < STRIKE ? 0 : t < HIT ? 1 : Math.exp(-after / 170), glow = Math.max(0.25 * Math.exp(-(((t - 330) / 130) ** 2)), bolt);
        const cam = { x: keys(t, [[0, -60], [HIT, 0], [3850, 26]]), y: keys(t, [[0, 24], [HIT, 0], [2500, -46, ease.out2], [3850, -56]]), roll: keys(t, [[0, 0.035], [800, -0.02], [HIT, 0.012], [3850, 0]]), zoom: keys(t, [[0, 1], [HIT, 1.06, ease.in2], [2300, 1, ease.out3]]), shake: after >= 0 ? 20 * Math.exp(-after / 170) : 1 + 4 * power };
        const P = (x, y, z) => { const d = Math.max(0.35, z - z0); return [(x * F) / d, HY - ((y - EYE) * F) / d]; };
        S.cam(cam, 0.5, () => sky(S, c, g, t, X, glow, bolt));
        S.cam(cam, 1, () => {
            tower(S, c, P, z0, glow, fire);
            road(S, c, P, z0, X, glow, fire, power * (after < 0 ? 1 : bolt));
            street(S, c, g, P, z0, glow, fire);
            wires(S, c, P, z0, t, bolt);
            doc(S, c, P, z0, t, after, fire, glow);
            if (after >= 0) trails(S, c, g, P, z0, t, after, fire);
            if (after < 110) car(S, c, g, P, z0, t, power, after);
            if (after >= 0) { bang(S, c, P, z0, after); if (after > 60) plate(S, c, after); }
        });
        S.bloom(1);
        title(S, t, after);
        S.flash(after >= 0 ? 0.3 * Math.exp(-after / 110) : 0.1 * seg(t, STRIKE, STRIKE + 40), "#d8ecff");
        S.bars = 0.4 * seg(t, 0, 260, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.035;
    },
};

const path = (c, pts) => { for (let i = 0; i < pts.length; i++) i ? c.lineTo(pts[i][0], pts[i][1]) : c.moveTo(pts[i][0], pts[i][1]); c.closePath(); };
const fillP = (c, pts, col) => { c.fillStyle = col; c.beginPath(); path(c, pts); c.fill(); };
const css = (a) => `rgb(${a[0] | 0},${a[1] | 0},${a[2] | 0})`;

/** A broken lightning line between two points; the same seed is the same shape. */
function jag(a, b, seed, amp, n = 4) {
    let p = [a, b]; const r = rng(seed);
    for (let k = 0; k < n; k++) {
        const q = [p[0]];
        for (let i = 1; i < p.length; i++) { const m = (r() - 0.5) * amp, dx = p[i][0] - p[i - 1][0], dy = p[i][1] - p[i - 1][1], L = Math.hypot(dx, dy) || 1; q.push([(p[i][0] + p[i - 1][0]) / 2 - (dy / L) * m, (p[i][1] + p[i - 1][1]) / 2 + (dx / L) * m], p[i]); }
        p = q; amp *= 0.52;
    }
    return p;
}
const trace = (p) => (k) => p.forEach((q, i) => (i ? k.lineTo(q[0], q[1]) : k.moveTo(q[0], q[1])));

function sky(S, c, g, t, X, glow, bolt) {
    const q = c.createLinearGradient(0, -520, 0, HY);
    q.addColorStop(0, css(mix([6, 9, 26], [40, 54, 110], glow))); q.addColorStop(0.6, css(mix([19, 27, 62], [92, 116, 190], glow))); q.addColorStop(1, css(mix([48, 56, 98], [150, 170, 224], glow)));
    c.fillStyle = q; c.fillRect(-X, -640, X * 2, 900);
    for (let i = 0; i < 46; i++) {                                // storm clouds: dark bellies, lit from inside by the strike
        const x = (hash(i) - 0.5) * 2500 + t * 0.02 * (1 + hash(i + 2)), y = -470 + 330 * hash(i + 5) ** 1.3, r = 150 + 210 * hash(i + 9), near = Math.max(0, 1 - Math.abs(x - 40) / 900);
        S.puff(c, x, y, r, i % 3 ? "#0a0e22" : "#141a38", 0.62, r * 0.42);
        S.puff(c, x + 30, y - r * 0.16, r * 0.8, "#8fa6ee", (0.3 + 0.4 * glow * near) * (0.5 + 0.5 * hash(i + 4)), r * 0.2);
    }
    if (bolt > 0.02) S.puff(g, 60, -420, 560, "#7f9dff", 0.5 * bolt, 200);
}

/** The courthouse, painted once by night and once in lightning light. 1 m = 16 units; the ground is at y = 205. */
function courthouse(c, lit) {
    const k = 16, y0 = (y) => 205 - y * k, R = (x, y, w, h, col) => { c.fillStyle = col; c.fillRect(x * k, y0(y + h), w * k, h * k); };
    const st = lit ? ["#f4f7ff", "#b9c6ea", "#7b8cc0", "#3f4c80"] : ["#8d93b4", "#5f6790", "#3d4570", "#1f2546"];
    const win = (x, y, w, h, on) => { R(x - 0.18, y - 0.18, w + 0.36, h + 0.5, st[0]); R(x, y, w, h, on ? "#ffcf7d" : lit ? "#5d6ea6" : "#141a36"); R(x + w / 2 - 0.05, y, 0.1, h, st[2]); R(x, y + h * 0.55, w, 0.1, st[2]); };
    for (const s of [-1, 1]) {                                    // wings
        const x = s < 0 ? -19 : 8; R(x, 0, 11, 9.6, st[1]); R(x, 0, 11, 1.4, st[2]); R(x - 0.3, 9.3, 11.6, 0.7, st[0]); R(x - 0.1, 10, 11.2, 0.5, st[1]);
        for (let i = 0; i < 4; i++) { win(x + 0.9 + i * 2.55, 2, 1.3, 2.5, hash(i + s * 3 + 9) > 0.6); win(x + 0.9 + i * 2.55, 5.8, 1.3, 2.3, hash(i + s * 7 + 20) > 0.7); }
    }
    R(-9, 0, 18, 10.6, st[2]); R(-8, 1.6, 16, 8.4, lit ? "#8292c8" : "#1a2042");                 // deep porch
    for (let i = 0; i < 3; i++) win(-5.9 + i * 5.1, 1.7, 1.7, 4, true);
    for (let i = 0; i < 6; i++) {                                  // round columns
        const x = -8.62 + i * 3.2, gr = c.createLinearGradient(x * k, 0, (x + 1.24) * k, 0); gr.addColorStop(0, st[2]); gr.addColorStop(0.35, st[0]); gr.addColorStop(0.6, st[0]); gr.addColorStop(1, st[3]);
        c.fillStyle = gr; c.fillRect(x * k, y0(9.2), 1.24 * k, 7.6 * k); R(x - 0.22, 9.1, 1.68, 0.5, st[0]); R(x - 0.2, 1.4, 1.64, 0.4, st[0]);
        c.fillStyle = "rgba(20,26,60,0.25)"; for (const q of [0.35, 0.62, 0.86]) c.fillRect((x + q) * k, y0(9), 1.2, 7.2 * k);
    }
    R(-9.4, 9.6, 18.8, 1.1, st[0]); R(-9.4, 9.6, 18.8, 0.25, st[2]); R(-9.1, 10.7, 18.2, 0.5, st[1]);
    for (let i = 0; i < 5; i++) R(-10.6 - i * 0.35, 1.25 - i * 0.3, 21.2 + i * 0.7, 0.3, i % 2 ? st[1] : st[0]);          // steps
    R(-6.4, 11.2, 12.8, 5.6, st[1]); R(-6.4, 11.2, 0.8, 5.6, st[0]); R(5.6, 11.2, 0.8, 5.6, st[2]); R(-6.8, 16.6, 13.6, 0.6, st[0]);      // clock storey
    const roof = (w, a, b, col) => { c.fillStyle = col; c.beginPath(); c.moveTo(-w * k, y0(a)); c.lineTo(0, y0(b)); c.lineTo(w * k, y0(a)); c.closePath(); c.fill(); };
    roof(7.4, 17.1, 20.9, st[0]); roof(6.6, 17.2, 20.5, st[1]); roof(5, 17.6, 19.9, st[2]);
    R(-0.35, 20.6, 0.7, 0.9, st[0]); R(-0.09, 21, 0.18, 2.8, lit ? "#ffffff" : "#767fa6");
    for (const s of [-1, 1]) {                                    // stone cats on the ledge
        c.save(); c.translate(s * 8.1 * k, y0(11.2)); c.scale(s, 1); c.fillStyle = st[0]; c.beginPath(); c.moveTo(-16, 0); c.quadraticCurveTo(-20, -22, -4, -24); c.quadraticCurveTo(-4, -40, 9, -38); c.quadraticCurveTo(20, -35, 16, -24); c.lineTo(13, -18); c.lineTo(15, 0); c.fill(); c.restore();
    }
    const cy = y0(14), r = 2.3 * k, disc = (q, col) => { c.fillStyle = col; c.beginPath(); c.arc(0, cy, q, 0, TAU); c.fill(); };       // clock: four minutes past ten
    disc(r + 8, st[3]); disc(r + 5, st[0]); const f = c.createRadialGradient(0, cy, 4, 0, cy, r); f.addColorStop(0, "#fffdf0"); f.addColorStop(1, lit ? "#f2f4ff" : "#f3d9a0"); disc(r, f);
    c.strokeStyle = "#1c1a24"; c.lineCap = "butt";
    for (let i = 0; i < 12; i++) { const a = (i / 12) * TAU; c.lineWidth = i % 3 ? 2.2 : 4; c.beginPath(); c.moveTo(Math.sin(a) * r * 0.76, cy - Math.cos(a) * r * 0.76); c.lineTo(Math.sin(a) * r * 0.94, cy - Math.cos(a) * r * 0.94); c.stroke(); }
    for (const [a, l, w] of [[((10 + 4 / 60) / 12) * TAU, 0.5, 4.6], [(4 / 60) * TAU, 0.78, 3.2]]) { c.lineWidth = w; c.beginPath(); c.moveTo(-Math.sin(a) * 5, cy + Math.cos(a) * 5); c.lineTo(Math.sin(a) * r * l, cy - Math.cos(a) * r * l); c.stroke(); }
}
function tower(S, c, P, z0, glow, fire) {
    const w = 660, h = 440, k = F / (TOWER - z0) / 16, p = P(0, 0, TOWER), y = p[1] - 205 * k;
    const put = (key, lit, a) => { if (a < 0.01) return; c.globalAlpha = a; c.drawImage(S.bake(key, w, h, (b) => courthouse(b, lit), 1.35), p[0] - (w / 2) * k, y - (h / 2) * k, w * k, h * k); c.globalAlpha = 1; };
    S.puff(c, p[0], p[1] - 120 * k, 420 * k, "#6d7fc4", 0.4 + 0.5 * glow, 300 * k);
    put("court", false, 1); put("courtLit", true, clamp(glow * 0.95));
    S.both((q) => S.puff(q, p[0], p[1] - 14 * 16 * k, 92 * k, "#ffdf9c", 0.4));
    if (fire) S.puff(c, p[0], p[1] - 30 * k, 330 * k, "#ff7a2a", 0.32 * fire, 150 * k);
    for (let i = 0; i < 12; i++) {                               // trees on the square
        const s = i % 2 ? 1 : -1, q = P(s * (12 + i * 1.9), 0, TOWER - 14 + hash(i) * 8), r = (F / (TOWER - 10 - z0)) * (3 + hash(i + 3) * 1.4);
        c.fillStyle = css(mix(mix([11, 17, 36], [44, 60, 104], glow * 0.7), [78, 42, 34], fire * 0.35));
        for (let j = 0; j < 4; j++) { c.beginPath(); c.ellipse(q[0] + (hash(i * 5 + j) - 0.5) * r, q[1] - r * (0.7 + 0.45 * hash(i * 3 + j)), r * 0.62, r * 0.56, 0, 0, TAU); c.fill(); }
    }
}

function road(S, c, P, z0, X, glow, fire, power) {
    const q = c.createLinearGradient(0, HY, 0, 560), a = mix([32, 38, 66], [104, 122, 178], glow * 0.8); q.addColorStop(0, css(a)); q.addColorStop(0.25, css(mix(a, [14, 16, 32], 0.55))); q.addColorStop(1, "#0b0c18"); c.fillStyle = q; c.fillRect(-X, HY, X * 2, 640);
    const n = z0 + 0.9, f = TOWER - 16;
    for (const s of [-1, 1]) {
        fillP(c, [P(s * 7.2, 0.14, f), P(s * 11, 0.14, f), P(s * 11, 0.14, n), P(s * 7.2, 0.14, n)], css(mix([50, 54, 82], [150, 164, 210], glow * 0.7)));
        fillP(c, [P(s * 7.2, 0.14, f), P(s * 7.2, 0, f), P(s * 7.2, 0, n), P(s * 7.2, 0.14, n)], "#151830");
    }
    c.fillStyle = css(mix([196, 188, 150], [255, 255, 255], glow * 0.5)); c.beginPath();
    for (let z = Math.floor(n / 4) * 4; z < f; z += 4) { if (z + 1.8 < n) continue; const z1 = Math.max(n, z); path(c, [P(-0.07, 0, z1), P(0.07, 0, z1), P(0.07, 0, z + 1.8), P(-0.07, 0, z + 1.8)]); }
    c.fill();
    c.save(); c.globalCompositeOperation = "lighter";              // wet road: long reflections of the clock, the shops and the fire
    S.puff(c, P(0, 0, TOWER)[0], HY + 120, 90, "#ffd58c", 0.4, 170);
    for (let i = 0; i < 12; i++) { const z = 6 + i * 9.4; if (z < z0 + 4) continue; const p = P((i % 2 ? 1 : -1) * 6.2, 0, z), k = F / (z - z0); S.puff(c, p[0], p[1], k * 1.3, i % 3 ? "#ffb056" : "#ff5a7e", 0.3, k * 2.2); }
    if (power > 0.1) { const p = P(CARX, 0, z0 + 11); S.puff(c, p[0], p[1], 520, "#58b8ff", 0.5 * power, 60); }
    if (fire) { S.puff(c, 110, HY + 210, 900, "#ff6a1c", 0.62 * fire, 230); for (const s of [-1, 1]) for (let i = 0; i < 6; i++) { const z = z0 + 1.8 + i * 1.5, p = P(CARX + s * 0.8, 0, z), k = F / (z - z0); S.puff(c, p[0], p[1] + k * 0.28, k * 0.6, "#ff8a30", 0.42 * fire, k * 0.42); } }
    c.restore();
}

const SHOPS = [];
for (let i = 0; i < 20; i++) SHOPS.push({ s: i % 2 ? 1 : -1, z: 2 + (i >> 1) * 10.4, h: 6.6 + 3.6 * hash(i + 2), col: [[96, 62, 60], [74, 78, 104], [112, 88, 72], [66, 84, 92], [104, 76, 94]][(hash(i + 5) * 5) | 0], awn: ["#b5353c", "#2f7f7a", "#d89a3a", "#3c5fa8"][(hash(i + 8) * 4) | 0], neon: ["#ff4f7a", "#4fe0ff", "#ffb43c", "#7dff9a"][(hash(i + 11) * 4) | 0], cinema: i === 14 });
function street(S, c, g, P, z0, glow, fire) {
    for (let i = SHOPS.length - 1; i >= 0; i--) {
        const b = SHOPS[i], x = b.s * 11, a = Math.max(b.z, z0 + 1.1), e = b.z + 10.1;
        if (e < z0 + 1.6) continue;
        const d = (a + e) / 2 - z0, fog = clamp(d / 130) * 0.65, k = F / d;
        const sh = (m) => css(mix(mix(b.col.map((v) => v * m * 0.62), [214, 224, 255], glow * 0.42 * m), mix([40, 48, 88], [255, 140, 70], fire * 0.4), fog));
        const U = (u) => Math.max(a, lerp(b.z, e, u)), Q = (lo, hi, z1, z2, off = 0) => [P(x - b.s * off, lo, z1), P(x - b.s * off, lo, z2), P(x - b.s * off, hi, z2), P(x - b.s * off, hi, z1)];
        if (b.z > z0 + 1.1) fillP(c, [P(x, 0, b.z), P(x + b.s * 14, 0, b.z), P(x + b.s * 14, b.h, b.z), P(x, b.h, b.z)], sh(0.6));   // end wall
        fillP(c, Q(0, b.h, a, e), sh(1)); bricks(c, P, x, b, a, e, z0, d, glow, fire); fillP(c, Q(b.h - 0.5, b.h + 0.2, a, e, 0.25), sh(1.5)); fillP(c, Q(3.5, 3.8, a, e, 0.1), sh(1.35));
        for (let j = 0; j < 4; j++) if (U((j + 0.7) / 4) > U((j + 0.3) / 4)) fillP(c, Q(4.6, 6.1, U((j + 0.3) / 4), U((j + 0.7) / 4)), hash(i * 7 + j) > 0.6 ? "#f2b765" : css(mix([18, 24, 48], [150, 176, 236], glow * 0.7)));
        if (U(0.92) > U(0.08) + 0.2) {                             // shop window, goods, awning
            const shop = Q(0.6, 2.9, U(0.08), U(0.92)), m = c.createLinearGradient(0, shop[2][1], 0, shop[1][1]); m.addColorStop(0, "#f7c87c"); m.addColorStop(0.5, "#b8702f"); m.addColorStop(1, "#4a2716"); fillP(c, shop, m); g.save(); g.globalAlpha = 0.16; fillP(g, shop, "#ff9a3c"); g.restore();
            c.strokeStyle = "rgba(40,22,20,0.85)"; c.lineWidth = Math.max(1, 60 / d); c.beginPath(); for (const u of [0.08, 0.36, 0.64, 0.92]) { c.moveTo(...P(x, 0.6, U(u))); c.lineTo(...P(x, 2.9, U(u))); } c.stroke();
            c.fillStyle = "rgba(38,18,16,0.8)"; for (let j = 0; j < 6; j++) { const z = U(0.15 + j * 0.135), p = P(x - b.s * 0.05, 0.6, z), q = F / (z - z0), h = q * (0.5 + 1.1 * hash(i * 3 + j)), w = q * 0.17; if (hash(i + j * 5) > 0.5) { c.beginPath(); c.moveTo(p[0] - w, p[1]); c.quadraticCurveTo(p[0] - w * 0.5, p[1] - h * 0.5, p[0] - w * 0.8, p[1] - h * 0.8); c.lineTo(p[0] + w * 0.8, p[1] - h * 0.8); c.quadraticCurveTo(p[0] + w * 0.5, p[1] - h * 0.5, p[0] + w, p[1]); c.fill(); } else c.fillRect(p[0] - w, p[1] - h * 0.5, w * 2, h * 0.5); }       // dresses and boxes
            const aw = (u, v) => [P(x, 3.4, U(u)), P(x, 3.4, U(v)), P(x - b.s * 1.5, 2.7, U(v)), P(x - b.s * 1.5, 2.7, U(u))];
            fillP(c, aw(0.04, 0.96), b.awn); c.globalAlpha = 0.5; c.fillStyle = "#f6ead0"; c.beginPath(); for (let j = 0; j < 5; j++) path(c, aw(0.04 + j * 0.184, 0.13 + j * 0.184)); c.fill(); c.globalAlpha = 1;
        }
        if (b.cinema) {                                            // cinema roof with bulbs
            const m = Q(3.5, 4.7, a, e, 2); fillP(c, m, "#e9cf9c"); g.save(); g.globalAlpha = 0.2; fillP(g, m, "#ffb860"); g.restore(); fillP(c, Q(4.7, 5, a, e, 2), "#b52d38"); fillP(c, Q(3.25, 3.5, a, e, 2), "#7c1f2c");
            letters(P, "CINEMA TONIGHT", (u, v) => [x - b.s * 2, 3.75 + v * 0.7, lerp(b.z + 0.8, e - 0.8, b.s < 0 ? u : 1 - u)], (q) => { c.strokeStyle = "#3a1a20"; c.lineWidth = clamp(k * 0.08, 0.8, 9); c.lineCap = "butt"; c.beginPath(); q(c); c.stroke(); }, a);
            for (let j = 0; j < 14; j++) { const p = P(x - b.s * 2, 3.25, lerp(a, e, j / 13)); S.puff(c, p[0], p[1], k * 0.2, "#ffd27a", 1); }
        } else if (b.z > z0 + 2) {                                 // neon sign on an arm
            const n = [[0.3, 4.2], [1.7, 4.2], [1.7, 6.4], [0.3, 6.4]].map(([u, y]) => P(x - b.s * u, y, b.z + 1)); fillP(c, n, "#12142a"); S.beam((q) => path(q, n), b.neon, clamp(k * 0.06, 0.8, 5), 0.9);
            if (k > 9) { const w = ["CAFE", "SODA", "BOOK", "TOYS", "SHOE"][(i * 3 + (i >> 2)) % 5], H = 2 / w.length; [...w].forEach((ch, j) => letters(P, ch, (u, v) => [x - b.s * (b.s < 0 ? 0.65 + u * 0.7 : 1.35 - u * 0.7), 6.3 - (j + 0.86) * H + v * H * 0.72, b.z + 1], (q) => S.beam(q, b.neon, clamp(k * 0.035, 0.7, 4), 1), 0)); }
        }
    }
    c.lineCap = "round";
    for (let z = 106; z > z0 + 2.5; z -= 14) for (const s of [-1, 1]) {            // globe lamps
        const d = z - z0, a = P(s * 7.9, 0.1, z), b = P(s * 7.9, 4.3, z), r = (F / d) * 0.26; c.strokeStyle = "#0b0e20"; c.lineWidth = (F / d) * 0.13; c.beginPath(); c.moveTo(...a); c.lineTo(...b); c.stroke();
        S.both((q) => S.puff(q, b[0], b[1] - r, r * 4.4, "#ffd9a0", 0.5)); c.fillStyle = "#fff6df"; c.beginPath(); c.arc(b[0], b[1] - r, r, 0, TAU); c.fill();
    }
}

/** Brick courses, a warm wash from the shop below and a cool one from the sky, so no wall is one flat colour. */
function bricks(c, P, x, b, a, e, z0, d, glow, fire) {
    const lo = P(x, 3.6, a), hi = P(x, b.h, a), q = [lo, P(x, 3.6, e), P(x, b.h, e), hi], g = c.createLinearGradient(0, lo[1], 0, hi[1]);
    g.addColorStop(0, `rgba(255,170,96,${(0.3 + 0.3 * fire).toFixed(3)})`); g.addColorStop(0.45, "rgba(60,50,90,0)"); g.addColorStop(1, `rgba(6,8,26,${(0.5 - 0.35 * glow).toFixed(3)})`); fillP(c, q, g);
    if (d > 44) return;
    c.save(); c.lineCap = "butt"; c.strokeStyle = "rgba(8,6,18,0.34)"; c.lineWidth = clamp(26 / d, 0.6, 2.2); c.beginPath();
    for (let y = 3.9; y < b.h - 0.5; y += 0.3) { c.moveTo(...P(x, y, a)); c.lineTo(...P(x, y, e)); }
    if (d < 26) for (let y = 3.9, r = 0; y < b.h - 0.8; y += 0.3, r++) for (let z = b.z + (r % 2) * 0.5; z < e; z += 1) if (z > a) { c.moveTo(...P(x, y, z)); c.lineTo(...P(x, y + 0.3, z)); }
    c.stroke(); c.restore();
}

/** Our letters on a board in the street: at(u, v) turns 0..1 across and up into a point in metres. */
function letters(P, text, at, draw, from) {
    const L = layout(text, 6, 1.4); if (!L) return;
    draw((q) => { for (const gl of L.glyphs) for (const l of gl.lines) { const pts = l.map((p) => at(p[0] / (text.length > 1 ? L.w : 4) + 0.5, 0.5 - p[1] / 6)); if (pts.some((p) => p[2] < from)) continue; pts.forEach((p, i) => (i ? q.lineTo(...P(...p)) : q.moveTo(...P(...p)))); } });
}

/** The wire: clock -> lamp post -> across the road at hook height. The strike lights it from the top down. */
function wires(S, c, P, z0, t, bolt) {
    const top = P(0, 23.6, TOWER), run = seg(t, STRIKE + 40, HIT), from = P(0, 16, TOWER);
    if (t > STRIKE - 10 && bolt > 0.02) {                          // the bolt from the cloud
        const s = Math.floor(t / 70) % 2, m = jag([S.w * 0.1, -560], top, 5 + s, 150, 5); S.beam(trace(m), "#8fb2ff", 7 * bolt + 1.5, bolt);
        for (let i = 0; i < 4; i++) { const p = m[6 + i * 6]; S.beam(trace(jag(p, [p[0] + (i % 2 ? 1 : -1) * (120 + 60 * i), p[1] + 90 + 24 * i], 30 + i + s, 60, 3)), "#8fb2ff", 2.2 * bolt, bolt * 0.8); }
        S.flare(top[0], top[1], 0.75 * bolt, "#a9c4ff", 0.5);
    }
    if (WIRE - z0 < 0.8) return;
    const pole = [P(7.6, 6.4, WIRE), P(-7.6, 6.4, WIRE)], line = [];
    for (let i = 0; i <= 10; i++) { const k = i / 10; line.push([lerp(from[0], pole[0][0], k), lerp(from[1], pole[0][1], k) + Math.sin(k * Math.PI) * 26]); }
    for (let i = 0; i <= 12; i++) { const u = i / 12; line.push(P(lerp(7.6, -7.6, u), 6.4 - 3.25 * (1 - (2 * u - 1) ** 2), WIRE)); }
    c.strokeStyle = "#05060f"; c.lineWidth = clamp(26 / (WIRE - z0), 1.4, 4); c.beginPath(); trace(line)(c); c.stroke();
    for (const s of [0, 1]) { const b = P(s ? -7.6 : 7.6, 0, WIRE); c.lineWidth = clamp(110 / (WIRE - z0), 2, 22); c.strokeStyle = "#0a0c1c"; c.beginPath(); c.moveTo(...b); c.lineTo(...pole[s]); c.stroke(); }
    if (run > 0 && bolt > 0.02) {
        const lit = line.slice(0, Math.max(2, Math.ceil(run * 17))), j = lit.flatMap((p, i) => (i ? jag(lit[i - 1], p, i * 3 + Math.floor(t / 40), 16, 2).slice(1) : [p])), e = lit[lit.length - 1];
        S.beam(trace(j), "#9fc4ff", 6 * bolt, bolt); S.flare(e[0], e[1], 0.5 * bolt, "#cfe2ff", 0.28);
    }
}

/** The steel car from behind. Car space: x across, y up, q metres ahead of the rear bumper. */
function car(S, c, g, P, z0, t, power, after) {
    const D = keys(t, [[0, 2.3], [600, 3.5, ease.out2], [HIT, 4.6, ease.inOut]]), gone = after >= 0 ? 1 - after / 110 : 1, far = after >= 0 ? (after / 110) ** 2 * 30 : 0, bob = Math.sin(t * 0.05) * 0.008, sx = CARX + Math.sin(t * 0.004) * 0.12 * (1 - power);
    const yaw = keys(t, [[0, -0.62], [420, -0.5], [1050, 0.06, ease.inOut], [HIT, -0.1, ease.inOut]]), ca = Math.cos(yaw), sa = Math.sin(yaw);       // it slides out of the bend, then runs straight
    const B = (x, y, q) => P(sx + x * ca + q * sa, y + bob, z0 + D + (q * ca - x * sa + Math.abs(sa) * 0.5) * (1 + far) + far), k = F / D, f = (pts, col) => fillP(c, pts.map((p) => B(...p)), col), both = (fn) => { fn(-1); fn(1); };
    const steel = (a, b, lo, hi) => { const m = c.createLinearGradient(0, B(0, lo, 0)[1], 0, B(0, hi, 0)[1]); m.addColorStop(0, a); m.addColorStop(1, b); return m; };
    c.save(); c.globalAlpha = clamp(gone);
    const floor = B(0, 0, 1.6); S.puff(c, floor[0], floor[1], k * 1.7, "#02030a", 0.95, k * 0.34);
    both((s) => f([[s * 0.93, 0.02, 0.1], [s * 0.66, 0.02, 0.1], [s * 0.66, 0.42, 0.1], [s * 0.93, 0.42, 0.1]], "#07080e"));            // rear tyres
    both((s) => {                                                  // the flank that faces us: steel panels, dark band, door with its window, wheels
        const u0 = B(s * 0.94, 0.5, 0)[0], u1 = B(s * 0.94, 0.5, 4.1)[0]; if ((u1 - u0) * s < 3) return;
        const w = s * 0.94, n = s * 0.9; f([[w, 0.28, 0], [w, 0.8, 0], [n, 0.74, 4.15], [n, 0.34, 4.15]], steel("#333a4c", "#b4bdcf", 0.3, 0.8)); f([[w, 0.5, 0], [w, 0.58, 0], [n, 0.56, 4.1], [n, 0.49, 4.1]], "#171a26"); f([[w, 0.2, 0.5], [w, 0.3, 0.4], [n, 0.34, 3.9], [n, 0.24, 3.8]], "#0a0c14");
        f([[w, 0.79, 0], [w, 0.79, 1.3], [s * 0.6, 1.13, 1.85], [s * 0.1, 1.1, 1.8], [s * 0.1, 0.8, 0.4]], "#59627a");                      // rear quarter
        f([[w, 0.79, 0.9], [s * 0.6, 1.13, 1.85], [s * 0.58, 1.14, 2.6], [n, 0.77, 3.3]], "#aab3c6"); f([[s * 0.9, 0.82, 1.45], [s * 0.66, 1.09, 1.95], [s * 0.64, 1.1, 2.5], [s * 0.88, 0.8, 3.05]], "#16203a"); f([[s * 0.88, 0.84, 1.9], [s * 0.67, 1.08, 2.05], [s * 0.66, 1.09, 2.2], [s * 0.87, 0.83, 2.2]], "#5c739e");
        c.strokeStyle = "#20263a"; c.lineWidth = k * 0.012; c.beginPath(); for (const q of [1.45, 2.95]) { c.moveTo(...B(w, 0.34, q)); c.lineTo(...B(w, 0.78, q)); } c.stroke();
        for (const q of [0.85, 3.3]) {
            const p = B(w, 0.35, q), r = Math.abs(B(w, 0.71, q)[1] - p[1]), v = Math.max(1, Math.abs(B(w, 0.35, q + 0.36)[0] - B(w, 0.35, q - 0.36)[0]) / 2), oval = (m, col) => { c.fillStyle = col; c.beginPath(); c.ellipse(p[0], p[1], v * m, r * m, 0, 0, TAU); c.fill(); };
            oval(1.14, "#0a0c14"); oval(0.98, "#05060a"); oval(0.66, "#9aa4b9"); oval(0.54, "#2a3042"); c.strokeStyle = "#c5cddc"; c.lineWidth = Math.max(1, r * 0.07); c.beginPath(); for (let i = 0; i < 5; i++) { const a = t * 0.03 + (i / 5) * TAU; c.moveTo(p[0], p[1]); c.lineTo(p[0] + Math.cos(a) * v * 0.58, p[1] + Math.sin(a) * r * 0.58); } c.stroke();
        }
    });
    // roof, pillars, slatted rear window
    f([[-0.56, 1.13, 1.8], [0.56, 1.13, 1.8], [0.52, 1.17, 2.7], [-0.52, 1.17, 2.7]], "#c3cad8");
    f([[-0.84, 0.8, 0.02], [0.84, 0.8, 0.02], [0.8, 0.92, 1], [-0.8, 0.92, 1]], steel("#8c95a8", "#d5dbe6", 0.8, 0.93)); f([[-0.66, 0.9, 0.95], [0.66, 0.9, 0.95], [0.54, 1.13, 1.85], [-0.54, 1.13, 1.85]], "#0c101c");
    for (let i = 0; i < 5; i++) { const u = i / 5, w = lerp(0.64, 0.53, u), y = 0.91 + u * 0.22, q = 0.96 + u * 0.88; f([[-w, y, q], [w, y, q], [w - 0.01, y + 0.025, q + 0.02], [-w + 0.01, y + 0.025, q + 0.02]], "#7f899e"); }
    // reactor can and the two big vents on the deck
    f([[-0.13, 0.86, 0.5], [0.13, 0.86, 0.5], [0.13, 1.18, 0.5], [-0.13, 1.18, 0.5]], steel("#8f97a6", "#f4f6fa", 0.86, 1.18)); { const p = B(0, 1.18, 0.5); c.fillStyle = "#eef1f6"; c.beginPath(); c.ellipse(p[0], p[1], k * 0.12, k * 0.055, 0, 0, TAU); c.fill(); }
    both((s) => {
        const a = 0.26, b = 0.76; f([[s * a, 0.82, 0.02], [s * b, 0.82, 0.02], [s * (b - 0.04), 1.2, 0.3], [s * (a + 0.03), 1.2, 0.3]], "#2a3042"); f([[s * (a + 0.03), 1.2, 0.3], [s * (b - 0.04), 1.2, 0.3], [s * (b - 0.04), 1.16, 0.95], [s * (a + 0.03), 1.16, 0.95]], "#78839a");
        for (let i = 0; i < 4; i++) { const u = 0.12 + i * 0.22, y = 0.82 + 0.38 * u, q = 0.02 + 0.28 * u; f([[s * (a + 0.05), y, q], [s * (b - 0.06), y, q], [s * (b - 0.07), y + 0.045, q + 0.03], [s * (a + 0.06), y + 0.045, q + 0.03]], css(mix([120, 132, 156], [150, 214, 255], power))); }
        c.strokeStyle = "#10131d"; c.lineWidth = k * 0.028; c.beginPath(); c.moveTo(...B(s * 0.2, 0.84, 0.3)); c.quadraticCurveTo(...B(s * 0.22, 1.16, 0.4), ...B(s * 0.12, 1.06, 0.48)); c.stroke();
    });
    // rear face: steel lip, black panel with square lamps, plate, bumper
    f([[-0.95, 0.74, 0], [0.95, 0.74, 0], [0.88, 0.83, 0.02], [-0.88, 0.83, 0.02]], "#e3e8f0"); f([[-0.95, 0.5, 0], [0.95, 0.5, 0], [0.95, 0.75, 0], [-0.95, 0.75, 0]], "#0b0d15");
    both((s) => {
        for (const [x0, x1, col] of [[0.66, 0.92, "#ff2a2a"], [0.5, 0.64, "#ff9a2e"], [0.34, 0.48, "#ff3434"]]) for (let i = 0; i < 2; i++) { const y = 0.535 + i * 0.1; f([[s * x0, y, -0.01], [s * x1, y, -0.01], [s * x1, y + 0.08, -0.01], [s * x0, y + 0.08, -0.01]], col); }
        const p = B(s * 0.72, 0.62, 0); S.both((q) => S.puff(q, p[0], p[1], k * 0.42, "#ff2638", 0.55, k * 0.22));
    });
    f([[-0.24, 0.54, -0.01], [0.24, 0.54, -0.01], [0.24, 0.71, -0.01], [-0.24, 0.71, -0.01]], "#f0a53a"); { const o = B(-0.24, 0.71, -0.01), u = B(0.24, 0.71, -0.01), v = B(-0.24, 0.54, -0.01); c.save(); c.transform((u[0] - o[0]) / 96, (u[1] - o[1]) / 96, (v[0] - o[0]) / 34, (v[1] - o[1]) / 34, o[0], o[1]); c.fillStyle = "#23356e"; c.font = "800 16px Arial, 'Liberation Sans', sans-serif"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText("OUTATIME", 48, 19); c.fillRect(34, 4, 28, 3); c.restore(); }
    f([[-0.97, 0.3, -0.04], [0.97, 0.3, -0.04], [0.97, 0.51, -0.04], [-0.97, 0.51, -0.04]], steel("#4a5164", "#aab3c5", 0.3, 0.5)); f([[-0.97, 0.4, -0.05], [0.97, 0.4, -0.05], [0.97, 0.43, -0.05], [-0.97, 0.43, -0.05]], "#262b3a"); f([[-0.86, 0.2, 0], [0.86, 0.2, 0], [0.92, 0.3, -0.03], [-0.92, 0.3, -0.03]], "#0a0b12");
    // hook pole
    c.strokeStyle = "#c9d2e2"; c.lineWidth = k * 0.03; c.beginPath(); c.moveTo(...B(-0.1, 0.92, 0.75)); c.lineTo(...B(-0.1, 3.02, 0.35)); c.quadraticCurveTo(...B(-0.1, 3.3, 0.35), ...B(-0.34, 3.2, 0.35)); c.stroke();
    // coils: cold blue bands that get brighter with speed
    const e = 0.25 + 0.75 * power;
    const near = yaw < 0.2 ? -1 : 1; S.beam((q) => { q.moveTo(...B(near * 0.96, 0.46, 3.9)); q.lineTo(...B(near * 0.98, 0.46, 0)); q.lineTo(...B(-near * 0.98, 0.46, -0.05)); }, "#48b4ff", k * 0.022 * e + 0.8, e);
    S.beam((q) => { for (const s of [-1, 1]) { q.moveTo(...B(s * 0.8, 0.84, 0)); q.lineTo(...B(s * 0.6, 1.2, 1.9)); } }, "#48b4ff", k * 0.016 * e + 0.6, e * 0.9);
    c.restore();
    if (t < 900) for (let i = 0; i < 16; i++) { const L = 420, u = ((t + hash(i) * L) % L) / L, p = B((i % 2 ? 0.8 : -0.8) - u * 1.1 * hash(i + 2), 0.1 + u * 0.5, -u * 1.2 * hash(i + 5)); S.puff(c, p[0], p[1], k * (0.16 + 0.5 * u), "#8d93b8", 0.3 * (1 - u) * (1 - seg(t, 450, 900)), k * (0.12 + 0.3 * u)); }   // tyre smoke
    if (power < 0.05) return;
    const n = B(0, 0.8, 4.6); S.both((q) => { S.puff(q, n[0], n[1], 150 + 260 * power, "#5cc0ff", 0.75 * power, 110 + 130 * power); S.puff(q, n[0], n[1], 70 * power, "#ffffff", 0.6 * power); });
    for (let i = 0; i < 5; i++) { const s = Math.floor(t / 55) * 7 + i, a = B((hash(s) - 0.5) * 1.8, 0.4 + hash(s + 1) * 0.8, hash(s + 2) * 2.5), b = B((hash(s + 3) - 0.5) * 3.4, 0.1 + hash(s + 4) * 2, 1 + hash(s + 5) * 2); if (hash(s + 6) < power) S.beam(trace(jag(a, b, s, 46, 3)), "#8fd0ff", 2.2, power); }
    for (let i = 0; i < 70 * S.I * power; i++) {                   // sparks that stream back past the lens
        const L = 240, u = ((t + hash(i) * L) % L) / L, s = i % 2 ? 1 : -1, x = s * (0.8 + u * 1.6 * hash(i + 4)), y = Math.max(0.02, 0.05 + (hash(i + 7) * 1.3 * u - 0.9 * u * u) * 1.2), q = -u * (D - 1.2) * hash(i + 9) ** 0.5, a = B(x, y, q), b = B(x * 0.97, y, q + 0.5);
        S.both((m) => { m.globalAlpha = (1 - u) * (m === g ? 0.7 : 1); m.strokeStyle = i % 3 ? "#ffd48a" : "#bfe6ff"; m.lineWidth = 2.4 * (1 - u) + 0.8; m.beginPath(); m.moveTo(...a); m.lineTo(...b); m.stroke(); m.globalAlpha = 1; });
    }
}

function bang(S, c, P, z0, after) {
    const p = P(CARX, 0.9, z0 + 7.5); S.flare(p[0], p[1], seg(after, -20, 40) * Math.exp(-after / 190), "#8fcaff", 0.95);
    for (let i = 0; i < 3; i++) { const r = seg(after, i * 60, 520 + i * 60, ease.out3); if (r > 0 && r < 1) S.beam((q) => q.ellipse(p[0], p[1], 40 + r * (620 - i * 130), 30 + r * (380 - i * 80), 0, 0, TAU), i ? "#78c2ff" : "#ffffff", 8 * (1 - r) + 0.6, (1 - r) * 0.8); }
    S.sparks({ t0: HIT, n: 90, x: p[0], y: p[1], speed: [300, 1700], grav: 1100, life: [300, 950], cols: ["#ffffff", "#9ad4ff", "#ffc56a"], seed: 4, w: 4, floor: 400 });
}

/** Two lines of fire from under the lens to the point where the car went. */
function trails(S, c, g, P, z0, t, after, fire) {
    const near = z0 + 1.05, reach = lerp(z0 + 2, WIRE + 24, seg(after, 0, 190, ease.out2)), list = [];
    for (let n = Math.ceil(near / 0.5); n * 0.5 < reach; n++) { const z = n * 0.5, d = z - z0; if ((d > 9 && n % 2) || (d > 18 && n % 4)) continue; for (const s of [-1, 1]) list.push([z, s, n * 2 + (s > 0 ? 1 : 0)]); }
    for (const s of [-1, 1]) { const x = CARX + s * 0.8, a = P(x - 0.13, 0, near), b = P(x + 0.13, 0, near), m = P(x, 0, reach); fillP(c, [a, b, m], "#ffb347"); g.save(); g.globalAlpha = 0.9; fillP(g, [[a[0] - 14, a[1]], [b[0] + 14, b[1]], m], "#ff7a1c"); g.restore(); }
    list.sort((a, b) => b[0] - a[0]);
    for (const layer of [0, 1, 2]) {                               // red body, orange, yellow core: each layer is one path
        const h1 = [1, 0.6, 0.28][layer], w1 = [1, 0.68, 0.36][layer], to = layer ? [c] : [c, g];
        c.fillStyle = ["#e2410e", "#ff8f1f", "#fff0a8"][layer]; c.globalAlpha = [0.72, 0.85, 0.95][layer]; for (const q of to) q.beginPath();
        for (const [z, s, id] of list) {
            const k = F / (z - z0), p = P(CARX + s * 0.8 + (hash(id + 50) - 0.5) * 0.26, 0, z), fl = 0.62 + 0.38 * Math.sin(t * 0.021 + id * 2.1) * Math.sin(t * 0.013 + id * 0.7), hh = k * (0.5 + 0.95 * hash(id) ** 1.5) * fl * fire * h1, w = k * 0.23 * w1, sw = (Math.sin(t * 0.012 + id * 1.3) * 0.12 + 0.05) * k;
            for (const q of to) { q.moveTo(p[0] - w, p[1] + w * 0.12); q.bezierCurveTo(p[0] - w * 1.1, p[1] - hh * 0.4, p[0] - w * 0.1 + sw * 0.4, p[1] - hh * 0.55, p[0] + sw, p[1] - hh); q.bezierCurveTo(p[0] + w * 0.5 + sw * 0.3, p[1] - hh * 0.55, p[0] + w * 1.2, p[1] - hh * 0.35, p[0] + w, p[1] + w * 0.12); q.quadraticCurveTo(p[0], p[1] + w * 0.4, p[0] - w, p[1] + w * 0.12); }
        }
        c.fill(); if (!layer) { g.fillStyle = "#ff6a14"; g.globalAlpha = 0.5; g.fill(); g.globalAlpha = 1; }
    }
    c.globalAlpha = 1;
    for (let i = 0; i < 40 * S.I; i++) { const L = 900, u = ((t + hash(i) * L) % L) / L, z = z0 + 2 + hash(i + 3) * 14, p = P(CARX + (i % 2 ? 0.8 : -0.8) + Math.sin(t * 0.003 + i) * 0.2, u * 2.6, z); S.puff(c, p[0], p[1], 3 + 26 / (z - z0), i % 3 ? "#ffb04a" : "#ffe08a", (1 - u) * fire); }   // embers
    for (let i = 0; i < 8; i++) { const z = z0 + 3 + i * 2.4, u = (t * 0.0006 + hash(i)) % 1, p = P(CARX + (i % 2 ? 0.8 : -0.8), 0.6 + u * 2.4, z), k = F / (z - z0); S.puff(c, p[0], p[1], k * (0.5 + u), "#5a4250", 0.2 * (1 - u) * fire); }
}

/** The plate that stays behind, spinning on its corner, then lying down. */
function plate(S, c, after) {
    const k = seg(after, 60, 1500, ease.out2), x = lerp(120, -190, k), hop = Math.abs(Math.cos(k * Math.PI * 3.5)) * (1 - k) * 170, y = 338 - hop, a = (1 - k) ** 1.5 * 26, flat = lerp(1, 0.42, seg(after, 900, 1500));
    c.save(); S.puff(c, x, 356, 110, "#04050c", 0.7 * (1 - hop / 260), 16); c.translate(x, y); c.rotate(-0.12 * k); c.scale(Math.max(0.12, Math.abs(Math.cos(a))), flat);
    c.fillStyle = "#e79b35"; c.strokeStyle = "#2b3a78"; c.lineWidth = 4; c.beginPath(); c.rect(-82, -40, 164, 80); c.fill(); c.stroke();
    c.fillStyle = "#24366f"; c.textAlign = "center"; c.textBaseline = "middle"; c.font = "800 28px Arial, 'Liberation Sans', sans-serif"; c.fillText("OUTATIME", 0, 8); c.fillRect(-30, -27, 60, 5); c.fillStyle = "rgba(255,180,90,0.25)"; c.fillRect(-82, -40, 164, 80); c.restore();
}

/** The inventor at the kerb: white hair, long coat; holds his head, then throws both arms up. */
function doc(S, c, P, z0, t, after, fire, glow) {
    const z = 74.7, d = z - z0; if (d < 1 || d > 60) return;
    const p = P(-2.75, 0, z), s = ((1.9 / 400) * F) / d, up = seg(after, 260, 620, ease.outBack), jump = after > 620 ? Math.abs(Math.sin((after - 620) * 0.006)) * 16 * Math.exp(-(after - 620) / 900) : 0;
    const rim = fire > 0.05 ? "#ff9c48" : glow > 0.3 ? "#e8f0ff" : "#7f93d8";
    const cloth = (n, f) => css(mix([1, 3, 5].map((i) => parseInt(n.slice(i, i + 2), 16)), [1, 3, 5].map((i) => parseInt(f.slice(i, i + 2), 16)), clamp(fire * 0.8 + glow * 0.3)));
    S.puff(c, p[0], p[1], 160 * s, "#04050c", 0.7, 28 * s);
    c.save(); c.translate(p[0], p[1] - jump * s); c.scale(s, s);
    const h = figure(c, { hip: [0, -206], lean: lerp(0.05, -0.07, up), hand: [lerp(62, 118, up), lerp(-350, -428, up)], hand2: [lerp(-58, -128, up), lerp(-348, -424, up)], foot: [26, 0], foot2: [-30, -2], head: -0.12 * up, hem: [lerp(8, -14, up), 24], wind: 0.5 + 0.4 * Math.sin(t * 0.008) },
        { body: cloth("#4a5878", "#9a5a3c"), limb: cloth("#8a90a8", "#c79a72"), back: cloth("#5a607c", "#94684c"), skin: cloth("#a98676", "#e0a274"), cloak: cloth("#5d6380", "#8f664c"), rim, d1: [4.6, -1.6], rim2: "#3d4674", d2: [-3, 0] }, 1);
    for (const [foot, col] of [[[-30, -2], cloth("#1c2036", "#3a2622")], [[26, 0], cloth("#262b45", "#4c302a")]]) { const j = ik([0, -206], foot, 104, 104, -1); c.fillStyle = col; c.beginPath(); limb(c, [0, -206], j.mid, 26, 17); limb(c, j.mid, j.end, 17, 11); limb(c, j.end, [j.end[0] + 29, j.end[1] + 4], 11, 7); c.fill(); }      // dark trousers, shoes
    const sw = Math.sin(t * 0.008) * 6 - 10 * up, coat = (col, dx) => { c.fillStyle = col; c.beginPath(); c.moveTo(-24 + dx, -330); c.quadraticCurveTo(-42 + dx, -318, -38 + dx, -290); c.quadraticCurveTo(-24 + dx, -240, -27 + dx, -212); c.quadraticCurveTo(-40 + dx, -150, -58 + sw + dx, -92); c.quadraticCurveTo(-20 + sw + dx, -78, 12 + sw * 0.6 + dx, -88); c.lineTo(8 + dx, -206); c.lineTo(22 + dx, -206); c.quadraticCurveTo(38 + dx, -150, 48 + sw * 0.4 + dx, -96); c.lineTo(34 + dx, -90); c.quadraticCurveTo(30 + dx, -170, 26 + dx, -212); c.quadraticCurveTo(26 + dx, -250, 36 + dx, -292); c.quadraticCurveTo(38 + dx, -320, 20 + dx, -330); c.lineTo(8 + dx, -268); c.closePath(); c.fill(); };
    coat(rim, 4); coat(cloth("#9aa0b8", "#c99b74"), 0); c.strokeStyle = cloth("#4a5070", "#6e4632"); c.lineWidth = 3.5; c.beginPath(); c.moveTo(-18, -328); c.lineTo(6, -262); c.lineTo(8, -206); c.moveTo(-27, -212); c.lineTo(24, -208); c.moveTo(-22, -180); c.lineTo(-14, -120); c.stroke();                                                    // coat, lapel, belt
    { const j = ik([h.chest[0] + 13, h.chest[1]], h.hand, 72, 74, 1); for (const [col, dx] of [[rim, 3], [cloth("#aab0c6", "#d8a880"), 0]]) { c.fillStyle = col; c.beginPath(); limb(c, [h.chest[0] + 13 + dx, h.chest[1]], [j.mid[0] + dx, j.mid[1]], 19, 15); limb(c, [j.mid[0] + dx, j.mid[1]], [lerp(j.mid[0], j.end[0], 0.8) + dx, lerp(j.mid[1], j.end[1], 0.8)], 15, 13); c.fill(); } }
    for (const [hd, f] of [[h.hand, 1], [[lerp(-58, -128, up), lerp(-348, -424, up)], -1]]) {                          // open hands, fingers spread when the arms go up
        c.strokeStyle = cloth("#b99684", "#eab084"); c.lineCap = "round"; for (let i = 0; i < 5; i++) { const a = -Math.PI / 2 + (i - 2) * lerp(0.14, 0.36, up) + f * 0.25; c.lineWidth = i === (f > 0 ? 0 : 4) ? 6 : 5; c.beginPath(); c.moveTo(hd[0], hd[1]); c.lineTo(hd[0] + Math.cos(a) * 21, hd[1] + Math.sin(a) * (i === 2 ? 24 : 20)); c.stroke(); }
    }
    const [hx, hy] = h.head; c.fillStyle = cloth("#c9cfe4", "#fff0d8"); c.beginPath();                              // wild hair
    for (let i = 0; i <= 22; i++) { const a = -0.35 - (i / 22) * 3.5, r = i % 2 ? 29 : 41 + 9 * hash(i), q = [hx - 3 + Math.cos(a) * r, hy - 3 + Math.sin(a) * r]; if (i) c.lineTo(...q); else c.moveTo(...q); }
    c.quadraticCurveTo(hx - 20, hy + 18, hx - 10, hy + 2); c.quadraticCurveTo(hx - 2, hy - 18, hx + 17, hy - 13); c.fill();
    c.fillStyle = rim; c.globalAlpha = 0.55; c.beginPath(); c.ellipse(hx + 14, hy + 2, 6, 15, 0, 0, TAU); c.fill(); c.globalAlpha = 1; c.strokeStyle = "#3a2c28"; c.lineWidth = 3; c.beginPath(); c.moveTo(hx + 9, hy - 7); c.lineTo(hx + 19, hy - 8); c.stroke();
    c.restore();
}

/** Slanted letters, yellow to red, steel-blue edge, with an arrow that points back. */
function title(S, t, after) {
    if (after < 300) return;
    const { ctx, g } = S, k = seg(after, 300, 620, ease.outExpo), out = 1 - seg(t, 3580, 3800), y = -318, o = { size: 96, track: 1.9, cap: "butt" }, L = S.title(o.size, o.track), W = (L?.w || S.w * 0.6) / 2;
    const at = (c) => { c.translate(lerp(S.w * 0.16, 0, k), lerp(y + 280, y, k)); const z = lerp(0.12, 1, k); c.scale(z, z); c.transform(1, -0.035, -0.2, 1, 0, 0); };
    const arrow = (c, w) => { const p = seg(after, 560, 900, ease.out3); if (p <= 0) return; const x1 = W + 20, x0 = lerp(x1, -W - 60, p); c.beginPath(); path(c, [[x1, 76 - w], [x0 + 34, 80 - w], [x0 + 40, 66 - w * 1.6], [x0 - w * 2, 84], [x0 + 40, 102 + w * 1.6], [x0 + 34, 88 + w], [x1, 84 + w]]); c.fill(); };
    ctx.save(); ctx.globalAlpha = out * clamp(k * 2); S.puff(ctx, 0, y, W * 1.5, "#050716", 0.8 * k, 150); at(ctx);
    ctx.save(); ctx.translate(8, 10); S.word(ctx, { ...o, w: 38, col: "#0a0c22" }); ctx.restore();
    for (const [w, col] of [[38, "#10173f"], [31, "#9fc3f2"], [25, "#8e1512"]]) S.word(ctx, { ...o, w, col });
    const m = ctx.createLinearGradient(0, -58, 0, 62); m.addColorStop(0, "#fff06a"); m.addColorStop(0.4, "#ffb52a"); m.addColorStop(0.75, "#ff5a1e"); m.addColorStop(1, "#d81e1a"); S.word(ctx, { ...o, w: 18, col: m });
    for (const [w, col] of [[8, "#10173f"], [4.5, "#9fc3f2"], [1, "#ff6a22"]]) { ctx.fillStyle = col; arrow(ctx, w); }
    ctx.restore();
    g.save(); g.globalAlpha = 0.2 * out * k; at(g); S.word(g, { ...o, w: 24, col: "#ff8a2a" }); g.restore(); S.bloom(0.7);
}
