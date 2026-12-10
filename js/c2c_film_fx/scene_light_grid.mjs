/** Light grid: two helmeted riders on racers of our own design leave solid light walls, three discs (red, blue, white) collide, a finish gate opens and both riders stop under it. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";

const HIT = 1490, BLUE = "#00d5ff", ORANGE = "#ff6a00", REDD = "#ff2e3d", F = 880, HY = -60;
const STILL = HIT + 1010;                                            // both riders stand still from here
const V = 0.027;                                                     // racer speed, metres per ms
const PA = [[-2.9, -5.5], [-2.9, 13.5], [4.2, 13.5], [4.2, 30], [-1.8, 30], [-1.8, 160]];
const PB = [[2.9, -6.5], [2.9, 8.6], [-4.4, 8.6], [-4.4, 24], [1.8, 24], [1.8, 160]];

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
        const cz = keys(t, [[0, -10], [650, 0.5, ease.out3], [1450, 6.5], [3500, 10, ease.out2]]), cy = keys(t, [[0, 4.4], [600, 2.0, ease.out3], [1250, 2.7], [1900, 2.5]]);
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
                for (const [z0, z1, al, lw] of [[1.1, 14, 0.5, 2.4], [14, 92, 0.3, 1]]) {      // lengthways lines: near part, far part
                    c.globalAlpha = a0 * rise * power * al; c.lineWidth = w0 * lw; c.beginPath();
                    for (let x = -60; x <= 60; x += 3) { const p = P(x, 0, cz + z0), q = P(x, 0, cz + z1); c.moveTo(p[0], p[1]); c.lineTo(q[0], q[1]); }
                    c.stroke();
                }
                c.globalAlpha = 1;
            }
        });
        S.cam(cam, 1, () => {
            const A = along(PA, t * V), B = along(PB, t * V * 1.02);
            const wallA = 1 - seg(t, HIT, 2000);
            const list = [];
            if (wallA > 0.01) for (const [q, col, core] of [[A, BLUE, "#e4fdff"], [B, ORANGE, "#fff0dd"]]) {
                const pts = [...q.done, q.p];
                for (let i = 1; i < pts.length; i++) list.push({ d: (pts[i][1] + pts[i - 1][1]) / 2, wall: [pts[i - 1], pts[i]], col, core });
                if (t < HIT + 260) list.push({ d: q.p[1] - 0.6, bike: q, col, core });
            }
            list.sort((a, b) => b.d - a.d);
            for (const o of list) o.wall ? wall(S, P, cz, o, wallA * power) : racer(S, P, cz, o.bike, o.col, o.core, t);
        });
        if (after > 120) S.cam(cam, 1, () => {                      // hero shot: both riders stop under the gate
            const pair = (at) => {
                for (const i of [0, 1]) {
                    const q = arrive(at, cz, i), col = i ? ORANGE : BLUE, core = i ? "#fff0dd" : "#e4fdff", far = [q.p[0] + q.sg * 16, q.p[1] + 3.5];
                    wall(S, P, cz, { wall: [[q.p[0] - q.h[0] * 1.9, q.p[1] - q.h[1] * 1.9], far], col, core }, 0.8);
                    racer(S, P, cz, q, col, core, at, 0.34 * seg(at, HIT + 620, HIT + 1000, ease.inOut));
                }
            };
            if (t < STILL) return pair(t);
            const W = S.w + 80;                                     // parked: painted once, then only copied (picture and its light)
            const still = S.bake("pair", W, 1000, (k) => { S.ctx = k; S.g = S.bake("pairGlow", W, 1000, (q) => { q.globalCompositeOperation = "lighter"; }, 0.25).getContext("2d"); try { pair(STILL); } finally { S.ctx = ctx; S.g = g; } });
            for (const [c, im] of [[ctx, still], [g, S.baked.get("pairGlow")]]) { c.save(); c.globalAlpha = power; c.drawImage(im, -W / 2, -500, W, 1000); c.restore(); }
        });
        if (t > 1060 && t < 2300) S.cam(cam, 1, () => discs(S, t));
        S.cam(cam, 1, () => gate(S, t, power));
        if (t > 1620) S.cam(cam, 1, () => title(S, t));
        S.bloom(1.2);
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
    for (let i = 1; i <= 3; i++) {                                  // the floor mirrors it, fading down
        const u = i * 0.17; ctx.strokeStyle = rgba(col, 0.2 * k * (1 - i / 5)); ctx.lineWidth = Math.max(a0[1] - a1[1], b0[1] - b1[1]) * 0.15; ctx.lineCap = "butt";
        ctx.beginPath(); ctx.moveTo(a0[0], a0[1] + (a0[1] - a1[1]) * u); ctx.lineTo(b0[0], b0[1] + (b0[1] - b1[1]) * u); ctx.stroke(); ctx.lineCap = "round";
    }
}

/** Outline round a cloud of projected points: the silhouette of any solid shape, seen from anywhere. */
function hull(pts) {
    const s = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]), o = [];
    for (const list of [s, [...s].reverse()]) { const n = o.length; for (const p of list) { while (o.length >= n + 2 && (o[o.length - 1][0] - o[o.length - 2][0]) * (p[1] - o[o.length - 2][1]) - (o[o.length - 1][1] - o[o.length - 2][1]) * (p[0] - o[o.length - 2][0]) <= 0) o.pop(); o.push(p); } o.pop(); }
    return o;
}
const CHASSIS = [[-1.5, 0.66], [-1.3, 1.02], [-0.75, 1.1], [-0.25, 0.9], [0.35, 0.94], [0.72, 1.16], [1.12, 1.0], [1.55, 0.66], [0.9, 0.34], [-0.95, 0.34]];
const HELM = [[-0.17, 0.02], [-0.155, 0.12], [-0.08, 0.2], [0.04, 0.215], [0.14, 0.15], [0.185, 0.04], [0.195, -0.07], [0.13, -0.175], [-0.02, -0.17], [-0.13, -0.11]];

/**
 * Our own low racer with its rider, built from real 3D parts and drawn back to front: two thick light wheels, a wedge
 * chassis, and a suited rider (boots, legs, torso with a light ring on the back, arms on the bars, full-face helmet).
 * sit = 0 lies flat for speed, 1 sits up.
 */
function racer(S, P, cz, q, col, core, t, sit = 0) {
    if (q.p[1] - cz < 1.9) return;
    const { ctx, g } = S, [hx, hz] = q.h, s = 1.5, lean = q.lean ?? (q.turn ? 0.5 * Math.exp(-q.since / 5) : 0), cx = S.camX || 0;
    const M = (a, u, w) => { const W = w + u * lean; return P(q.p[0] + (hx * a + hz * W) * s, u * s, q.p[1] + (hz * a - hx * W) * s); };
    const vx = cx - q.p[0], vz = cz - q.p[1], vl = Math.hypot(vx, vz), front = (hx * vx + hz * vz) / vl, sideways = (hz * vx - hx * vz) / vl, near = sideways >= 0 ? 1 : -1;
    const sc = F / Math.max(1, q.p[1] - cz), fine = clamp(sc * 0.016, 1, 4.5), big = sc > 70, parts = [];
    const add = (a, u, w, fn) => parts.push([M(a, u, w)[2], fn]);
    const path = (c, pts) => { c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); };
    const soft = (c, pts) => { const n = pts.length, m = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; c.beginPath(); c.moveTo(...m(pts[n - 1], pts[0])); for (let i = 0; i < n; i++) c.quadraticCurveTo(pts[i][0], pts[i][1], ...m(pts[i], pts[(i + 1) % n])); c.closePath(); };
    const solid = (pts, top, low, edge = 0.5, way = path) => {      // dark body, light falls from above, coloured rim
        let y0 = 1e9, y1 = -1e9; for (const p of pts) { y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); }
        const lg = ctx.createLinearGradient(0, y0, 0, y1); lg.addColorStop(0, top); lg.addColorStop(1, low); ctx.fillStyle = lg; way(ctx, pts); ctx.fill();
        if (big) { g.globalCompositeOperation = "source-over"; g.fillStyle = "#000000"; path(g, pts); g.fill(); g.globalCompositeOperation = "lighter"; }   // a solid body hides the glow behind it
        if (edge) { ctx.strokeStyle = rgba(col, edge); ctx.lineWidth = fine; ctx.stroke(); }
    };
    const ball = (p, r, n = 10) => { const R = (r * s * F) / p[2]; return Array.from({ length: n }, (_, i) => [p[0] + Math.cos((i / n) * TAU) * R, p[1] + Math.sin((i / n) * TAU) * R]); };
    const bone = (a, ra, b, rb, top = "#34546f", low = "#0a1420", edge = 0.4) => solid(hull([...ball(M(...a), ra), ...ball(M(...b), rb)]), top, low, edge);
    const light = (pts, w, a = 1) => big && S.beam((c) => pts.forEach((p, i) => { const m = M(...p); i ? c.lineTo(m[0], m[1]) : c.moveTo(m[0], m[1]); }), col, clamp(sc * w, 1, 9), a, core);
    const mixJ = (a, b) => a.map((v, i) => lerp(v, b[i], sit));

    for (const a of [-1.12, 1.12]) add(a, 0.66, 0, () => {          // thick tyre, lit rim, dark hub
        const ring = (w, r) => Array.from({ length: 20 }, (_, i) => M(a + Math.cos((i / 20) * TAU) * r, 0.66 + Math.sin((i / 20) * TAU) * r, w));
        solid(hull([...ring(-0.19, 0.6), ...ring(0.19, 0.6), ...ring(0, 0.66)]), "#15293c", "#02060c", 0.35);
        const R = ring(near * 0.2, 0.5); S.beam((c) => { R.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); }, col, clamp(sc * 0.05 * (0.3 + Math.abs(sideways)), 1.2, 11), 1, core);
        solid(ring(near * 0.2, 0.34), "#0d1c2b", "#03080f", 0.5);
        const tread = []; for (let i = -5; i <= 5; i++) { const b = (front > 0 ? 0 : Math.PI) + i * 0.2; tread.push([a + Math.cos(b) * 0.665, 0.66 + Math.sin(b) * 0.665, 0]); } if (Math.abs(front) > 0.35) light(tread, 0.035, Math.abs(front));
    });
    add(0, 0.6, 0, () => {
        const side = (w) => CHASSIS.map(([a, u]) => M(a, u, w)), n = side(near * 0.2);
        solid(hull([...side(-0.2), ...n]), "#2a4a64", "#050b13", 0.45); solid(n, "#1e3a52", "#060d16", 0.7);
        light([[-1.38, 0.78, near * 0.21], [-0.5, 0.74, near * 0.21], [0.2, 0.62, near * 0.21], [0.95, 0.72, near * 0.21], [1.4, 0.7, near * 0.21]], 0.026);
        light([[0.6, 1.12, -0.12], [1.15, 0.97, 0], [0.6, 1.12, 0.12]], 0.022);
    });
    const hip = mixJ([-0.62, 1.2, 0], [-0.5, 1.22, 0]), sh = mixJ([0.06, 1.56, 0], [-0.24, 1.86, 0]), hd = mixJ([0.36, 1.76, 0], [-0.13, 2.22, 0]);
    for (const w of [-1, 1]) {
        const knee = [0.02, 1.0, w * 0.34], foot = [-0.52, 0.6, w * 0.3], elbow = mixJ([0.42, 1.24, w * 0.36], [0.14, 1.5, w * 0.36]), hand = [0.7, 1.2, w * 0.28], shoulder = [sh[0], sh[1] - 0.02, w * 0.22];
        add(-0.3, 0.9, w * 0.34, () => {
            bone([hip[0], hip[1], w * 0.14], 0.17, knee, 0.11); bone(knee, 0.105, foot, 0.075); bone([foot[0] - 0.06, foot[1] - 0.03, foot[2]], 0.075, [foot[0] + 0.2, foot[1] - 0.06, foot[2]], 0.055, "#4a6f8e");
            if (w === near || Math.abs(front) > 0.6) light([[hip[0] + 0.1, hip[1] + 0.07, w * 0.28], [knee[0], knee[1] + 0.05, w * 0.43]], 0.018);
        });
        add(0.4, 1.4, w * 0.36, () => {
            bone(shoulder, 0.125, elbow, 0.08); bone(elbow, 0.08, hand, 0.055); bone(hand, 0.065, [hand[0] + 0.05, hand[1], w * 0.2], 0.06, "#5a809f");
            if (w === near || Math.abs(front) > 0.6) { light([[lerp(shoulder[0], elbow[0], 0.25), lerp(shoulder[1], elbow[1], 0.25) + 0.05, w * 0.36], [elbow[0], elbow[1] + 0.04, w * 0.44], [hand[0], hand[1] + 0.04, w * 0.33]], 0.018); }
        });
    }
    add((hip[0] + sh[0]) / 2, 1.4, 0, () => {                       // torso: pelvis, ribs, shoulders in one hull, then panels
        const mid = [lerp(hip[0], sh[0], 0.55) - 0.05, lerp(hip[1], sh[1], 0.55) + 0.03];
        solid(hull([...ball(M(hip[0], hip[1], 0.1), 0.15), ...ball(M(hip[0], hip[1], -0.1), 0.15), ...ball(M(mid[0], mid[1], 0.1), 0.19), ...ball(M(mid[0], mid[1], -0.1), 0.19), ...ball(M(sh[0], sh[1], 0.2), 0.13), ...ball(M(sh[0], sh[1], -0.2), 0.13)]), "#406583", "#0a1522", 0.6);
        const nx = -(sh[1] - hip[1]), nu = sh[0] - hip[0], nl = Math.hypot(nx, nu), bx = nx / nl, bu = nu / nl, ux = nu / nl, uu = -nx / nl;
        if (front < 0.45) {                                         // light ring on the back
            const C = [mid[0] + bx * 0.2, mid[1] + bu * 0.2], R = (r) => Array.from({ length: 15 }, (_, i) => { const b = (i / 14) * TAU; return [C[0] + ux * Math.cos(b) * r, C[1] + uu * Math.cos(b) * r, Math.sin(b) * r]; });
            solid(R(0.17).map((p) => M(...p)), "#0b1a28", "#040a12", 0.6); light(R(0.13), 0.026);
        } else {
            light([[sh[0] + 0.12, sh[1] + 0.02, -0.16], [mid[0] + 0.2, mid[1] - 0.02, 0], [sh[0] + 0.12, sh[1] + 0.02, 0.16]], 0.022);
        }
    });
    add(hd[0], hd[1] + 0.3, 0, () => {                              // full-face helmet with a wrap-round visor
        bone([sh[0], sh[1] + 0.04, 0], 0.1, [hd[0] - 0.03, hd[1] - 0.1, 0], 0.085, "#1b3042", "#0a1420", 0);
        const tilt = lerp(-0.12, 0, sit), H = (a, u, w) => M(hd[0] + (a * Math.cos(tilt) - u * Math.sin(tilt)) * 1.12, hd[1] + (u * Math.cos(tilt) + a * Math.sin(tilt)) * 1.12, w * 1.12);
        const cloud = []; for (const [w, k] of [[-0.145, 0.72], [-0.09, 0.95], [0, 1], [0.09, 0.95], [0.145, 0.72]]) for (const [a, u] of HELM) cloud.push(H(a * k, u * k, w));
        solid(hull(cloud), "#4c7592", "#08121d", 0.85, soft);
        if (front < 0.3 && big) {                                   // seen from behind: neck guard and two vents
            solid(hull([H(-0.15, -0.02, -0.1), H(-0.15, -0.02, 0.1), H(-0.12, -0.13, -0.11), H(-0.12, -0.13, 0.11), H(-0.17, -0.05, 0)]), "#16293a", "#050b12", 0.5);
            ctx.strokeStyle = rgba(col, 0.6); ctx.lineWidth = fine; ctx.beginPath(); for (const w of [-0.07, 0.07]) { ctx.moveTo(...H(-0.09, 0.17, w).slice(0, 2)); ctx.lineTo(...H(-0.16, 0.05, w).slice(0, 2)); } ctx.stroke();
        }
        const jaw = []; for (const w of [-0.1, 0, 0.1]) for (const [a, u] of [[0.17, -0.055], [0.13, -0.165], [0.02, -0.15], [0.02, -0.07]]) jaw.push(H(a * (w ? 0.95 : 1), u, w)); if (front > -0.5) solid(hull(jaw), "#3c5e79", "#0a1522", 0.3);
        for (const w of [-near, near]) {
            if (0.75 * front + 0.66 * w * sideways < 0.05) continue;
            const V = hull([H(-0.02, 0.085, w * 0.14), H(-0.02, -0.02, w * 0.14), H(0.14, 0.11, w * 0.085), H(0.175, -0.05, w * 0.085), H(0.165, 0.115, 0), H(0.2, -0.055, 0)]);
            solid(V, "#16324a", "#02060b", 0.95); g.fillStyle = col; g.globalAlpha = 0.3; path(g, V); g.fill(); g.globalAlpha = 1;
            S.beam((c) => [[-0.01, 0.06, w * 0.142], [0.13, 0.085, w * 0.09], [0.17, 0.09, 0]].forEach((p, i) => { const m = H(...p); i ? c.lineTo(m[0], m[1]) : c.moveTo(m[0], m[1]); }), col, clamp(sc * 0.014, 1, 5), 0.95, core);
        }
        S.beam((c) => [[0.1, 0.19, 0], [0, 0.222, 0], [-0.09, 0.2, 0], [-0.165, 0.1, 0], [-0.17, 0, 0]].forEach((p, i) => { const m = H(...p); i ? c.lineTo(m[0], m[1]) : c.moveTo(m[0], m[1]); }), col, clamp(sc * 0.016, 1, 5), 0.9, core);
    });
    const fl = P(q.p[0], 0, q.p[1]); S.puff(ctx, fl[0], fl[1], sc * 3, col, 0.5, sc * 0.45); S.puff(ctx, fl[0], fl[1], sc * 2, "#000000", 0.7, sc * 0.16);
    parts.sort((a, b) => b[0] - a[0]); for (const p of parts) p[1]();
    const tail = M(-1.5, 0.75, 0); if (front < 0.5) S.both((c) => S.puff(c, tail[0], tail[1], sc * 0.34, col, 0.8 + 0.1 * Math.sin(t * 0.07)));
}

/** After the hit both riders slide in from the sides and stop in front of the gate, facing us. */
function arrive(t, cz, i) {
    const sg = i ? 1 : -1, k = seg(t, HIT + 120 + i * 70, HIT + 780 + i * 70, ease.out4), a = lerp(0.1, 0.6, k), h = [-sg * Math.cos(a), -Math.sin(a)];
    return { p: [sg * lerp(14, 4.1, k), cz + lerp(10, 8.2, k)], h, lean: sg * -0.42 * Math.sin(Math.PI * Math.min(1, k * 1.02)) * (1 - k * 0.6), k, sg };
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
    const o = { size: 112, track: 1.9, k, r: 0, cap: "round", join: "round" };
    const Y = -Math.min(500, S.w / 4.78) + 98;
    ctx.save(); ctx.translate(0, Y);
    ctx.globalAlpha = a * 0.75; S.word(ctx, { ...o, w: 34, col: "#020a14" });
    ctx.globalAlpha = a; S.word(ctx, { ...o, w: 24, col: "#14b4e6" }); S.word(ctx, { ...o, w: 17, col: "#03101c" }); S.word(ctx, { ...o, w: 5.5, col: "#f4feff" });
    ctx.restore();
    g.save(); g.translate(0, Y); g.globalAlpha = a * 0.6; S.word(g, { ...o, w: 22, col: "#00b4ea" }); g.restore();
}
