/** Light grid: two racers of our own design leave solid light walls, three discs (red, blue, white) collide, a finish gate opens. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";

const HIT = 1490, BLUE = "#00d5ff", ORANGE = "#ff6a00", REDD = "#ff2e3d", F = 880, HY = -60;
const V = 0.033;                                                     // racer speed, metres per ms
const PA = [[-3.1, -13], [-3.1, 13.5], [4.2, 13.5], [4.2, 30], [-1.8, 30], [-1.8, 160]];
const PB = [[3.0, -15.5], [3.0, 8.6], [-4.4, 8.6], [-4.4, 24], [1.8, 24], [1.8, 160]];

/** Point, heading and travelled corners of a path after d metres. */
function along(P, d) {
    const done = [P[0]];
    for (let i = 1; i < P.length; i++) {
        const dx = P[i][0] - P[i - 1][0], dz = P[i][1] - P[i - 1][1], L = Math.hypot(dx, dz);
        if (d <= L) return { p: [P[i - 1][0] + (dx * d) / L, P[i - 1][1] + (dz * d) / L], h: [dx / L, dz / L], done, since: d, turn: i > 1 };
        d -= L; done.push(P[i]);
    }
    return { p: P[P.length - 1], h: [0, 1], done, since: 99, turn: false };
}

export default {
    id: "film-light-grid", dur: 3500, hit: HIT, hold: 65,
    draw(S, t) {
        const { ctx, g } = S, hw = S.hw, after = t - HIT;
        const cz = keys(t, [[0, -9], [650, -1.5, ease.out3], [1450, 4], [3500, 11, ease.out2]]), cy = keys(t, [[0, 5.2], [700, 1.75, ease.out3], [1250, 2.5], [1900, 2.7], [3500, 2.9]]);
        const cam = { roll: keys(t, [[0, 0.05], [560, -0.075], [980, 0.07], [1400, -0.02], [1750, 0]]), shake: after >= 0 ? 14 * Math.exp(-after / 110) : 0, zoom: keys(t, [[0, 1], [1400, 1.05], [HIT + 30, 1.12, ease.in3], [1900, 1]]) };
        const P = (x, y, z) => { const d = Math.max(0.4, z - cz); return [(x * F) / d, HY - ((y - cy) * F) / d, d]; };
        const power = 1 - seg(t, 3080, 3460);

        S.cam(cam, 1, () => {                                       // sky, far towers, horizon light
            const X = hw + 200, sky = ctx.createLinearGradient(0, -560, 0, HY);
            sky.addColorStop(0, "#01030a"); sky.addColorStop(0.7, "#041025"); sky.addColorStop(1, "#0a3350"); ctx.fillStyle = sky; ctx.fillRect(-X, -620, X * 2, 620 + HY + 2);
            ctx.fillStyle = "#01040b"; ctx.fillRect(-X, HY, X * 2, 700);
            for (let i = 0; i < 5; i++) S.puff(ctx, (i - 2) * 420 + Math.sin(t * 0.0004 + i) * 40, -330 + (i % 2) * 70, 420, "#0d3b63", 0.5, 70);
            ctx.drawImage(S.bake("towers", 2400, 300, (b) => {
                for (let i = 0; i < 46; i++) {
                    const h = 22 + hash(i) ** 2 * 190, w = 18 + hash(i + 70) * 44, x = -1180 + i * 52;
                    b.fillStyle = "#020913"; b.beginPath(); b.moveTo(x, 150); b.lineTo(x + 5, 150 - h); b.lineTo(x + w - 9, 150 - h - 8); b.lineTo(x + w, 150); b.fill();
                    b.strokeStyle = hash(i + 5) > 0.82 ? "#ff8a3c" : "#39c7ee"; b.globalAlpha = 0.5; b.lineWidth = 1.6; b.beginPath(); b.moveTo(x + w - 9, 150 - h - 8); b.lineTo(x + w, 150); b.stroke();
                    if (i % 3 === 0) { b.beginPath(); b.moveTo(x + w / 2, 150 - h * 0.8); b.lineTo(x + w / 2, 150 - h * 0.2); b.stroke(); }
                    b.globalAlpha = 1;
                }
            }), -1200, HY - 298, 2400, 300);
            const hl = 0.55 + (after >= 0 ? 0.9 * Math.exp(-after / 240) : 0);
            S.both((c) => { S.puff(c, 0, HY, hw * 1.25, "#2bc4f5", hl * power, 50 * (1 + (after >= 0 ? 2.2 * Math.exp(-after / 200) : 0))); });
            S.both((c) => S.puff(c, 0, HY, hw * 1.2, "#d8fbff", 0.8 * power, 5));
        });
        S.cam(cam, 1, () => {                                       // floor grid: rows fade with distance, power dies row by row at the end
            const rise = seg(t, 0, 520, ease.out3);
            for (const [c, a0, w0] of [[ctx, 0.85, 1], [g, 0.4, 1.5]]) {
                c.strokeStyle = "#1ba3d8";
                for (let i = Math.ceil(cz / 3); i < Math.ceil(cz / 3) + 34; i++) {
                    const [, y, d] = P(0, 0, i * 3); if (d < 0.7) continue;
                    const off = seg(t, 3060 + (34 - (i - cz / 3)) * 9, 3140 + (34 - (i - cz / 3)) * 9);
                    c.globalAlpha = clamp(a0 * rise * (1 - off) * (1.1 - d / 95) * (0.25 + 5 / (d + 4))); c.lineWidth = w0 * clamp(16 / d, 0.8, 5);
                    c.beginPath(); c.moveTo(-hw - 250, y); c.lineTo(hw + 250, y); c.stroke();
                }
                for (let x = -60; x <= 60; x += 3) {
                    const a = P(x, 0, cz + 1.1), m = P(x, 0, cz + 14), b = P(x, 0, cz + 92);
                    c.globalAlpha = a0 * rise * power * 0.5; c.lineWidth = w0 * 2.4; c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(m[0], m[1]); c.stroke();
                    c.globalAlpha = a0 * rise * power * 0.3; c.lineWidth = w0; c.beginPath(); c.moveTo(m[0], m[1]); c.lineTo(b[0], b[1]); c.stroke();
                }
                c.globalAlpha = 1;
            }
        });
        S.cam(cam, 1, () => {
            const A = along(PA, Math.max(0, t - 60) * V), B = along(PB, Math.max(0, t - 130) * V * 1.04);
            const wallA = 1 - seg(t, 1500, 2000) * 0.62;
            const list = [];
            for (const [q, col, core] of [[A, BLUE, "#e4fdff"], [B, ORANGE, "#fff0dd"]]) {
                const pts = [...q.done, q.p];
                for (let i = 1; i < pts.length; i++) list.push({ d: (pts[i][1] + pts[i - 1][1]) / 2, wall: [pts[i - 1], pts[i]], col, core });
                if (t < 2600) list.push({ d: q.p[1] - 0.6, bike: q, col, core });
            }
            list.sort((a, b) => b.d - a.d);
            for (const o of list) o.wall ? wall(S, P, cz, o, wallA * power) : racer(S, P, cz, o.bike, o.col, o.core, t);
        });
        if (t > 1060 && t < 2300) S.cam(cam, 1, () => discs(S, t));
        S.cam(cam, 1, () => gate(S, t, power));
        S.bloom(1.2);
        if (t > 1620) S.cam(cam, 1, () => title(S, t));
        for (let i = 0; i < 40 * S.I; i++) {                        // speed streaks while racing, slow dust after
            const a = hash(i) * TAU, r = 200 + ((t * (0.7 + hash(i + 4)) + hash(i + 8) * 900) % 900), k = 1 - seg(t, 1200, 1600);
            if (k <= 0) break;
            ctx.globalAlpha = 0.35 * k * seg(r, 200, 600); ctx.strokeStyle = i % 4 ? "#7fe6ff" : "#ffb27a"; ctx.lineWidth = 2; ctx.beginPath();
            ctx.moveTo(Math.cos(a) * r, HY + Math.sin(a) * r * 0.7); ctx.lineTo(Math.cos(a) * r * 1.14, HY + Math.sin(a) * r * 0.8); ctx.stroke(); ctx.globalAlpha = 1;
        }
        S.flash(after >= 0 ? 0.42 * Math.exp(-after / 65) : 0, "#d9fbff");
        S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** A solid sheet of light standing on the grid. */
function wall(S, P, cz, { wall: [a, b], col, core }, k) {
    const { ctx, g } = S, near = cz + 0.75;
    if (a[1] < near && b[1] < near) return;
    const clip = (p, q) => (p[1] >= near ? p : [lerp(p[0], q[0], (near - p[1]) / (q[1] - p[1])), near]);
    const A = clip(a, b), B = clip(b, a), H = 0.95;
    const a0 = P(A[0], 0, A[1]), a1 = P(A[0], H, A[1]), b0 = P(B[0], 0, B[1]), b1 = P(B[0], H, B[1]);
    const face = (c) => { c.beginPath(); c.moveTo(a0[0], a0[1]); c.lineTo(a1[0], a1[1]); c.lineTo(b1[0], b1[1]); c.lineTo(b0[0], b0[1]); c.closePath(); c.fill(); };
    const lg = ctx.createLinearGradient(0, Math.min(a1[1], b1[1]), 0, Math.max(a0[1], b0[1]));
    lg.addColorStop(0, rgba(col, 0.6 * k)); lg.addColorStop(0.3, rgba(col, 0.2 * k)); lg.addColorStop(1, rgba(col, 0.1 * k));
    ctx.fillStyle = lg; face(ctx);
    g.globalAlpha = 0.1 * k; g.fillStyle = col; face(g); g.globalAlpha = 1;
    const w = clamp(60 / Math.min(a1[2], b1[2]), 1.4, 9);
    S.beam((c) => { c.moveTo(a1[0], a1[1]); c.lineTo(b1[0], b1[1]); }, col, w, k, core);
    S.beam((c) => { c.moveTo(a0[0], a0[1]); c.lineTo(b0[0], b0[1]); }, col, w * 0.35, k * 0.6, core);
    for (let i = 1; i <= 4; i++) {                                  // the floor mirrors it, fading down
        const u = i * 0.16; ctx.strokeStyle = rgba(col, 0.2 * k * (1 - i / 5)); ctx.lineWidth = Math.max(a0[1] - a1[1], b0[1] - b1[1]) * 0.15; ctx.lineCap = "butt";
        ctx.beginPath(); ctx.moveTo(a0[0], a0[1] + (a0[1] - a1[1]) * u); ctx.lineTo(b0[0], b0[1] + (b0[1] - b1[1]) * u); ctx.stroke(); ctx.lineCap = "round";
    }
}

/** Our own low racer: a wedge body with a canopy between two light wheels, drawn in real perspective. */
function racer(S, P, cz, q, col, core, t) {
    const [hx, hz] = q.h, s = 1.5, lean = q.turn ? 0.5 * Math.exp(-q.since / 5) : 0;
    if (q.p[1] - cz < 1.6) return;
    const M = (a, u, w) => { const W = w + u * lean; return P(q.p[0] + (hx * a + hz * W) * s, u * s, q.p[1] + (hz * a - hx * W) * s); };
    const { ctx, g } = S, sc = F / Math.max(1, q.p[1] - cz);
    const near = hx !== 0 ? (hx > 0 ? 1 : -1) : q.p[0] > 0 ? -1 : 1;  // the side that faces the camera
    const shape = [[-1.55, 0.62], [-1.2, 0.98], [-0.55, 1.12], [-0.1, 1.42], [0.45, 1.36], [0.95, 0.98], [1.6, 0.62], [0.9, 0.36], [-0.95, 0.36]];
    const side = (w) => shape.map(([a, u]) => M(a, u, w));
    const draw = (c, pts) => { c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); };
    const ring = (a, w, r) => Array.from({ length: 22 }, (_, i) => M(a + Math.cos((i / 22) * TAU) * r, 0.66 + Math.sin((i / 22) * TAU) * r, w));
    S.puff(ctx, ...P(q.p[0], 0, q.p[1]).slice(0, 2), sc * 3, col, 0.5, sc * 0.45);
    for (const w of [-near, near]) {
        for (const a of [-1.15, 1.15]) {
            ctx.fillStyle = "#03080f"; draw(ctx, ring(a, w * 0.17, 0.66)); ctx.fill();
            if (w === near) S.beam((c) => { ring(a, w * 0.17, 0.54).forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); }, col, clamp(sc * 0.045, 1.6, 12), 1, core);
        }
        ctx.fillStyle = w === near ? "#12283e" : "#081422"; draw(ctx, side(w * 0.24)); ctx.fill();
    }
    const n = side(near * 0.24), far = side(-near * 0.24);
    ctx.fillStyle = "#274863"; for (let i = 0; i < 6; i++) { ctx.beginPath(); ctx.moveTo(n[i][0], n[i][1]); ctx.lineTo(n[i + 1][0], n[i + 1][1]); ctx.lineTo(far[i + 1][0], far[i + 1][1]); ctx.lineTo(far[i][0], far[i][1]); ctx.fill(); }
    ctx.strokeStyle = rgba(col, 0.95); ctx.lineWidth = clamp(sc * 0.02, 1.5, 6); draw(ctx, n); ctx.stroke();
    const body = [[-0.75, 1.0], [-0.5, 1.5], [0.15, 1.62], [0.7, 1.12], [0.3, 0.95]].map(([a, u]) => M(a, u, 0));        // rider, lying forward
    ctx.fillStyle = "#1b3853"; draw(ctx, body); ctx.fill(); ctx.stroke();
    const hd = M(0.42, 1.68, 0), hr = sc * 0.31; ctx.fillStyle = "#0a1826"; ctx.beginPath(); ctx.arc(hd[0], hd[1], hr, 0, TAU); ctx.fill(); ctx.stroke();
    S.beam((c) => { const a = M(-0.5, 1.46, 0), b = M(0.1, 1.5, 0); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); }, col, clamp(sc * 0.03, 1.2, 8), 1, core);
    S.beam((c) => { const a = M(-1.35, 0.74, near * 0.25), b = M(0.2, 0.86, near * 0.25), d = M(1.3, 0.66, near * 0.25); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.lineTo(d[0], d[1]); }, col, clamp(sc * 0.03, 1.2, 9), 1, core);
    const tail = M(-1.6, 0.66, 0); S.both((c) => S.puff(c, tail[0], tail[1], sc * 0.55, col, 0.9 + 0.1 * Math.sin(t * 0.07)));
}

function discs(S, t) {
    const { ctx, g } = S, after = t - HIT, C = [0, -150];
    const set = [[REDD, "#ff8d97", [-S.hw - 160, -300], [-260, 190]], ["#1f7bff", "#8fbcff", [S.hw + 160, -260], [280, 210]], ["#f2fbff", "#ffffff", [60, -760], [420, -420]]];
    if (after < 0) {
        const at = (k, a, m) => [(1 - k) ** 2 * a[0] + 2 * k * (1 - k) * m[0] + k * k * C[0], (1 - k) ** 2 * a[1] + 2 * k * (1 - k) * m[1] + k * k * C[1]];
        set.forEach(([col, core, a, m], i) => {
            const k = seg(t, 1060 + i * 40, HIT, (x) => x ** 1.5);
            for (const [c, w] of [[ctx, 16], [g, 30]]) {            // ribbon behind the disc
                for (let j = 0; j < 12; j++) { const k1 = Math.max(0, k - j * 0.028), k2 = Math.max(0, k - (j + 1) * 0.028), p = at(k1, a, m), q = at(k2, a, m); c.globalAlpha = 0.55 * (1 - j / 12); c.strokeStyle = col; c.lineWidth = w * (1 - j / 13); c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke(); }
                c.globalAlpha = 1;
            }
            const p = at(k, a, m), r = 62, tilt = 0.32 + 0.16 * Math.sin(t * 0.02 + i), an = -0.35 + i * 0.5;
            ctx.save(); ctx.translate(...p); ctx.rotate(an); ctx.fillStyle = "#050b14"; ctx.beginPath(); ctx.ellipse(0, 5, r, r * tilt, 0, 0, TAU); ctx.fill(); ctx.restore();
            S.beam((c) => { c.ellipse(p[0], p[1], r, r * tilt, an, 0, TAU); }, col, 8, 1, core);
            S.beam((c) => { c.ellipse(p[0], p[1], r * 0.45, r * 0.45 * tilt, an, 0, TAU); }, col, 3, 1, core);
        });
        return;
    }
    const ex = seg(after, 0, 620, ease.outExpo), fade = 1 - seg(after, 120, 620);
    S.beam((c) => c.ellipse(C[0], C[1], 60 + ex * 760, 16 + ex * 120, 0, 0, TAU), BLUE, 7 * fade + 1, fade);
    S.beam((c) => c.ellipse(C[0], C[1], 40 + ex * 430, 40 + ex * 430, 0, 0, TAU), ORANGE, 5 * fade + 1, fade * 0.8, "#ffe9d6");
    for (let i = 0; i < 110 * S.I; i++) {                           // glass shards that tumble and fall
        const a = hash(i) * TAU, v = 200 + hash(i + 40) * 1000, s = after / 1000, d = (v * (1 - Math.exp(-2.6 * s))) / 2.6, x = C[0] + Math.cos(a) * d, y = C[1] + Math.sin(a) * d * 0.8 + 420 * s * s, z = (6 + hash(i + 80) * 17) * (1 - s / 0.85);
        if (z <= 0) continue;
        const q = t * 0.012 * (hash(i + 3) - 0.5) * 3 + i, col = [REDD, "#2f86ff", "#f2fbff", "#6fe9ff"][i % 4];
        S.both((c) => { c.save(); c.translate(x, y); c.rotate(q); c.scale(1, Math.cos(q * 2)); c.globalAlpha = 0.9; c.fillStyle = col; c.beginPath(); c.moveTo(z, 0); c.lineTo(-z * 0.6, z * 0.5); c.lineTo(-z * 0.3, -z * 0.7); c.fill(); c.restore(); });
    }
    S.sparks({ t0: HIT, n: 90, x: C[0], y: C[1], speed: [300, 1900], cols: ["#ffffff", "#8df0ff", "#ffb27a"], life: [250, 800], grav: 500, seed: 9 });
    S.flare(C[0], C[1], 0.95 * Math.exp(-after / 130), "#7be9ff", 0.85);
}

/** The finish gate: two light pillars and an arch that grows out of the shock ring. */
function gate(S, t, power) {
    const k = seg(t, HIT + 70, HIT + 480, ease.outExpo); if (k <= 0) return;
    const R = Math.min(640, S.hw * 0.8), Y = 150, sw = Math.PI * k / 2;
    const fl = power < 1 ? (Math.sin(t * 0.09) > -0.2 ? power : power * 0.4) : 1;
    S.beam((c) => { c.ellipse(0, Y, R, 470, 0, -Math.PI / 2 - sw, -Math.PI / 2 + sw); }, BLUE, 9, fl, "#eafdff");
    S.beam((c) => { c.ellipse(0, Y, R - 34, 436, 0, -Math.PI / 2 - sw, -Math.PI / 2 + sw); }, ORANGE, 4, fl * 0.95, "#fff0dd");
    for (const s of [-1, 1]) S.puff(S.ctx, s * (R - 14), Y + 10, 240, "#1fc6f0", 0.5 * k * fl, 34);
    for (let i = 0; i <= 12; i++) {                                 // lamps run round the arch
        const a = -Math.PI / 2 + (i / 12 - 0.5) * Math.PI * 0.94, on = seg(t, HIT + 300 + Math.abs(i - 6) * 45, HIT + 360 + Math.abs(i - 6) * 45);
        S.both((c) => S.puff(c, Math.cos(a) * (R - 17), Y + Math.sin(a) * 453, 22, "#ffffff", on * fl * (0.6 + 0.4 * Math.sin(t * 0.008 - i))));
    }
}

function title(S, t) {
    const { ctx, g } = S, k = seg(t, 1650, 2050, ease.inOut), out = 1 - seg(t, 3160, 3420), dip = t > 2090 && t < 2135 ? 0.35 : 1, a = out * dip * seg(t, 1650, 1700);
    if (a <= 0) return;
    const o = { size: 128, track: 1.9, k, r: 0, cap: "round", join: "round" };
    ctx.save(); ctx.translate(0, -60);
    ctx.globalAlpha = a * 0.75; S.word(ctx, { ...o, w: 34, col: "#020a14" });
    ctx.globalAlpha = a; S.word(ctx, { ...o, w: 24, col: "#14b4e6" }); S.word(ctx, { ...o, w: 17, col: "#03101c" }); S.word(ctx, { ...o, w: 5.5, col: "#f4feff" });
    ctx.globalAlpha = a * 0.13; ctx.scale(1, -0.8); ctx.translate(0, -380); S.word(ctx, { ...o, w: 22, col: "#35d3ff" });
    ctx.restore();
    g.save(); g.translate(0, -60); g.globalAlpha = a * 0.6; S.word(g, { ...o, w: 22, col: "#00b4ea" }); g.restore();
    S.bloom(1);
}
