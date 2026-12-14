/**
 * Storm rig (Mad Max: Fury Road): an armoured tanker rig with raiders on swaying poles races along a burning orange
 * desert, a mile-high wall of dust rolls over them, the lightning hits, a chaser blows up and the rig spits fire.
 *
 * The rig is a real 3D model: convex parts in metres, turned, lit by the low sun and drawn back to front.
 * X = forward, Y = up, Z = towards the camera side.
 */
import { TAU, clamp, ease, hash, keys, lerp, limb, poly, seg } from "./lib.mjs";
import { bolt, fbm, keep, noise, pixels, rgb, smoke, smokeSprite } from "./machines_kit.mjs";

const WALL = [["#1c0804", "#3c1408", "#6e2a0e", "#a3481a", "#cf7030"], ["#34110a", "#6a260c", "#a84a14", "#dd7f30", "#ffb866"], ["#5c2410", "#a04816", "#d97a28", "#ffb35a", "#ffe2ac"]];
const HIT = 1640, HY = 66, SUN = [0.5, 0.74, -0.3];
const DUST = ["#5e1c06", "#a8410f", "#e07a24", "#ffb55a", "#ffe6b0"], DARK = ["#140604", "#3a1208", "#7a2c10", "#b8531c", "#f0a050"], FIRE = ["#3a0803", "#a81e04", "#ff5a08", "#ffb52a", "#fff6c8"];

/* ---- the storm ---- */
function storm(S) {
    const wall = keep(S, "sr:wall", () => {
        // heaped clouds of painted smoke, the far dark ones first, the near sunlit ones last; left and right edge join
        const w = 1100, h = 380, cv = document.createElement("canvas"); cv.width = w; cv.height = h; const c = cv.getContext("2d"), n = 330;
        const put = (name, cols, i, x, y, r, a, rot) => { for (const o of [-w, 0, w]) if (x + o + r > 0 && x + o - r < w) smoke(S, c, name, cols, i, x + o, y, r, a, rot, 0.92); };
        for (let i = 0; i < n; i++) {
            const k = i / n, x = hash(i + 1) * w, top = 34 + 26 * Math.sin(x * 0.0114) + 18 * Math.sin(x * 0.0286 + 1), y = lerp(top + 40, h + 16, clamp(k * 0.95 + (hash(i + 40) - 0.5) * 0.22)), r = lerp(82, 40, k) * (0.65 + hash(i + 80) * 0.8), lit = hash(i + 120) + k * 0.75;
            put(...(lit > 1.12 ? ["wallC", WALL[2]] : lit > 0.5 ? ["wallB", WALL[1]] : ["wallA", WALL[0]]), i, x, y, r, 0.96, (hash(i + 9) - 0.5) * 0.9);
        }
        const q = c.createLinearGradient(0, h * 0.5, 0, h); q.addColorStop(0, "rgba(255,168,84,0)"); q.addColorStop(1, "rgba(255,178,96,.6)"); c.globalCompositeOperation = "source-atop"; c.fillStyle = q; c.fillRect(0, 0, w, h);
        const u = c.createLinearGradient(0, 0, 0, h * 0.75); u.addColorStop(0, "rgba(24,8,6,.62)"); u.addColorStop(1, "rgba(24,8,6,0)"); c.fillStyle = u; c.fillRect(0, 0, w, h);
        return cv;
    });
    const sky = S.bake("sr:sky", 1000, 700, (c) => { const q = c.createLinearGradient(0, -350, 0, 350); for (const [k, v] of [[0, "#12343c"], [0.3, "#3f5f58"], [0.55, "#c98a48"], [0.78, "#ffb556"], [1, "#ff9430"]]) q.addColorStop(k, v); c.fillStyle = q; c.fillRect(-500, -350, 1000, 700); }, 0.2);
    const ground = keep(S, "sr:ground", () => pixels(400, 130, (x, y) => { const z = 1 / (y / 130 + 0.035), v = fbm((x - 200) * 0.011 * z + 90, z * 1.5 + 40, 4), k = y / 130, l = 0.62 + (v - 0.5) * 1.1 - k * 0.3; return [lerp(255, 206, k) * l + 24, lerp(150, 92, k) * l + 6, lerp(66, 34, k) * l, 1]; }));
    return [wall, sky, ground];
}

/* ---- model parts: { v: points, f: [[indices..., colour]], } ---- */
const box = (x0, x1, y0, y1, z0, z1, col, o = {}) => {                                                          // o: tx0/tx1/tz shrink the top
    const a = o.x0 ?? 0, b = o.x1 ?? 0, z = o.z ?? 0, v = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0 + a, y1, z0 + z], [x1 - b, y1, z0 + z], [x1 - b, y1, z1 - z], [x0 + a, y1, z1 - z]];
    return { v, f: [[3, 2, 6, 7], [1, 0, 4, 5], [2, 1, 5, 6], [0, 3, 7, 4], [7, 6, 5, 4], [0, 1, 2, 3]], col, ...o };
};
/** Round body along an axis: 0 = X, 1 = Y, 2 = Z. */
const tube = (ax, a, b, p, q, r, n, col, o = {}) => {
    const v = [], f = [], r2 = o.r2 ?? r; for (let i = 0; i < n; i++) { const g = (i / n) * TAU + 0.2, c = Math.cos(g), s = Math.sin(g); for (const [d, R] of [[a, r], [b, r2]]) v.push(ax === 0 ? [d, p + c * R, q + s * R] : ax === 1 ? [p + s * R, d, q + c * R] : [p + c * R, q + s * R, d]); }
    for (let i = 0; i < n; i++) { const j = (i + 1) % n; f.push([i * 2, j * 2, j * 2 + 1, i * 2 + 1]); } f.push([...Array(n).keys()].map((i) => (n - 1 - i) * 2), [...Array(n).keys()].map((i) => i * 2 + 1)); return { v, f, col, round: true, ...o };
};
const RUST = "#5e3626", STEEL = "#6b635e", BLACK = "#1c1718", SAND = "#8e6546", BONE = "#cdbb98", GLASS = "#3c6468";
function rigModel() {
    const P = []; const both = (f) => { for (const s of [-1, 1]) f(s); }, zz = (s, a, b) => (s > 0 ? [a, b] : [-b, -a]);
    // tractor
    P.push(box(-1.2, 8.3, 0.75, 1.15, -0.75, 0.75, BLACK)); P.push(box(3.9, 8.1, 1.15, 2.35, -0.82, 0.82, RUST, { z: 0.16, x1: 0.22, stripe: 1 })); P.push(box(8.0, 8.5, 0.95, 2.45, -0.95, 0.95, STEEL, { x1: 0.2, grille: 1 }));
    P.push(box(8.5, 9.7, 0.35, 1.15, -1.5, 1.5, "#4c4038", { x1: 1.0, z: 0.2, plow: 1 }));
    for (let i = 0; i < 6; i++) P.push(tube(0, 9.2, 10.5, 0.62 + (i % 2) * 0.24, -1.2 + i * 0.48, 0.1, 5, BONE, { r2: 0.01, spike: 1 }));
    P.push(box(1.5, 4.0, 1.15, 3.35, -1.2, 1.2, RUST, { z: 0.22, x1: 0.75, x0: 0.1, cab: 1 })); P.push(box(-0.5, 1.5, 1.15, 3.0, -1.15, 1.15, "#4c3229", { z: 0.2, x0: 0.5, cab: 2 })); P.push(box(1.5, 3.2, 3.35, 3.6, -0.9, 0.9, STEEL, { z: 0.12 }));
    both((s) => { const [a, b] = zz(s, 1.0, 1.55); P.push(box(5.6, 7.6, 1.25, 1.62, a, b, STEEL, { x0: 0.35, x1: 0.3 })); P.push(box(1.0, 4.4, 0.62, 0.9, a, b, "#4c4038")); P.push(tube(0, 1.4, 3.8, 0.75, s * 1.3, 0.34, 9, SAND)); });
    both((s) => { for (let i = 0; i < 4; i++) P.push(tube(1, 1.9, 4.15 + (i % 2) * 0.3, 1.25 - i * 0.36, s * 1.28, 0.1, 6, "#8d8078", { pipe: 1 })); });                                     // eight tall pipes
    for (const x of [5.0, 6.35]) { P.push(box(x - 0.42, x + 0.42, 2.3, 2.72, -0.42, 0.42, STEEL)); P.push(tube(2, -0.4, 0.4, x, 2.9, 0.28, 14, "#a09488")); both((s) => { for (let i = 0; i < 3; i++) P.push(tube(0, x - 0.36 + i * 0.28, x - 0.22 + i * 0.28, 1.95, s * 0.98, 0.17, 6, "#b0a294")); }); } // blown engines
    // tanker
    P.push(box(-12.2, -0.8, 0.95, 1.3, -0.8, 0.8, BLACK)); for (let i = 0; i < 7; i++) P.push(tube(0, -12.1 + i * 1.56, -10.6 + i * 1.56, 2.55, 0, 1.32, 18, i % 3 === 1 ? "#74452c" : i % 2 ? "#573124" : RUST, { seg: i }));
    for (let i = 0; i < 8; i++) P.push(tube(0, -12.16 + i * 1.56, -12.02 + i * 1.56, 2.55, 0, 1.42, 18, i === 7 ? BLACK : STEEL)); P.push(tube(0, -12.9, -12.1, 2.55, 0, 0.9, 18, STEEL, { r2: 1.32 }));
    both((s) => { for (let i = 0; i < 15; i++) P.push(tube(1, 3.55, 4.35 + hash(i) * 0.3, -11.8 + i * 0.75, s * 0.72, 0.08, 3, BONE, { r2: 0.005, spike: 1 })); P.push(tube(0, -12, -1.3, 1.35, s * 1.25, 0.16, 6, "#8d8078")); });
    P.push(box(-9.6, -7.4, 3.7, 4.75, -0.85, 0.85, "#4c3229", { z: 0.3, x0: 0.5, x1: 0.5, cab: 2 })); P.push(box(-4.6, -3.2, 3.75, 4.25, -0.6, 0.6, STEEL, { z: 0.1 })); P.push(tube(0, -3.6, -1.6, 4.2, 0, 0.09, 6, BLACK));                                        // turret pods
    both((s) => { const [a, b] = zz(s, 0.95, 1.5); for (const x of [6.6, 0.6, -0.95, -8.4, -10.0, -11.5]) P.push(tube(2, a, b, x, 0.72, x > 6 ? 0.74 : 0.72, 18, "#191413", { wheel: s })); });
    return P.map(finish);
}
/** A chase car: low body, big rear wheels, spikes, a long pole at the back. */
function carModel() {
    const P = [box(-2, 2.2, 0.6, 1.2, -0.85, 0.85, "#6a3a22", { x1: 0.5, z: 0.06 }), box(-1.1, 0.7, 1.2, 1.85, -0.75, 0.75, "#4e3022", { x0: 0.4, x1: 0.7, z: 0.16, cab: 1 }), box(0.8, 1.8, 1.2, 1.6, -0.35, 0.35, STEEL), box(-2.5, -1.9, 0.7, 1.0, -0.6, 0.6, BLACK)];
    for (let i = 0; i < 5; i++) P.push(tube(0, 2, 2.9, 0.8, -0.7 + i * 0.35, 0.07, 4, BONE, { r2: 0.005, spike: 1 }));
    for (const s of [-1, 1]) for (const [x, r] of [[1.5, 0.5], [-1.5, 0.68]]) P.push(tube(2, s > 0 ? 0.85 : -1.3, s > 0 ? 1.3 : -0.85, x, r, r, 18, "#191413", { wheel: s }));
    return P.map(finish);
}
function finish(p) {
    p.size = [0, 1, 2].map((k) => (Math.max(...p.v.map((q) => q[k])) - Math.min(...p.v.map((q) => q[k])))).sort((a, b) => a - b).slice(0, 2); p.rgb = rgb(p.col); p.c = [0, 1, 2].map((k) => p.v.reduce((a, q) => a + q[k], 0) / p.v.length);
    p.n = p.f.map((f) => { const [a, b, d] = [p.v[f[0]], p.v[f[1]], p.v[f[2]]], u = b.map((q, i) => q - a[i]), w = d.map((q, i) => q - a[i]), n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]], L = Math.hypot(...n) || 1, m = f.map((i) => p.v[i]), mid = [0, 1, 2].map((k) => m.reduce((e, q) => e + q[k], 0) / m.length), s = n.reduce((e, q, i) => e + q * (mid[i] - p.c[i]), 0) < 0 ? -1 : 1; return [...n.map((q) => (q / L) * s), ...mid]; });
    return p;
}
const RIG = rigModel(), CAR = carModel();

/** Camera that looks at the convoy: turn round Y, height, distance. */
function view(yaw, dist, height, look, F) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), eye = [look[0] + sy * dist, height, look[2] + cy * dist];
    const to = (p) => { const x = p[0] - eye[0], z = eye[2] - p[2]; const a = x * cy + z * sy, d = z * cy - x * sy; return [a, p[1] - height, d]; };
    return { eye, P(p) { const q = to(p), d = Math.max(0.5, q[2]); return [(q[0] * F) / d, HY - (q[1] * F) / d, q[2]]; }, F };
}

const turn = (t) => keys(t, [[0, 1.16], [900, 0.86, ease.inOut], [HIT, 0.46], [3900, 0.3, ease.out2]]);
const shot = (t) => view(turn(t), keys(t, [[0, 13], [900, 17], [HIT, 15.5, ease.inOut], [3900, 16.6]]), keys(t, [[0, 1.0], [HIT, 1.9], [3900, 2.5]]), [keys(t, [[0, 5.4], [HIT, -0.6], [3900, -2]]), 0, 0], 830);
const bump = (t, s) => Math.sin(t * 0.02 + s) * 0.05 + Math.abs(Math.sin(t * 0.013 + s * 2)) * 0.07;
const strike = (t) => clamp(Math.max(0, Math.exp(-((t - 560) ** 2) / 5200)) * 0.55 + (t >= HIT ? Math.exp(-(t - HIT) / 420) : 0));

/**
 * Models have many faces, so each one is painted into its own picture every 30 to 60 ms; in between, that picture is
 * moved, turned and scaled so that nose and tail stay exactly on their place. The camera is too slow to show the step.
 * at(t) = place [x, z], nose / tail = two points of the model, w x h = room for it, seed = its own bumps, late = phase.
 */
function moving(S, c, t, { key, parts, at, nose, tail, w, h, seed, haze, late = 0 }) {
    const cv = S.bake(key, w, h, () => {}), step = t < HIT + 600 ? 30 : 60, T = Math.max(0, Math.floor((t + late) / step) * step - late), ends = (u) => { const V = shot(u), [x, z] = at(u), y = bump(u, seed), p = (q) => V.P([x + q[0], y + q[1], z]); return [V, p(nose), p(tail), x, y, z]; };
    const [V0, a0, b0, x, y, z] = ends(T), [, a, b] = ends(t), mx = (a0[0] + b0[0]) / 2, my = (a0[1] + b0[1]) / 2; if (Math.min(a0[2], b0[2], a[2], b[2]) < 1.5) return;
    if (cv.at !== T) { const k = cv.getContext("2d"); k.save(); k.setTransform(1, 0, 0, 1, 0, 0); k.clearRect(0, 0, cv.width, cv.height); k.restore(); k.save(); k.translate(-mx, -my); model(k, V0, parts, x, y, z, T, strike(T), haze); k.restore(); cv.at = T; }
    const ux = a0[0] - b0[0], uy = a0[1] - b0[1], vx = a[0] - b[0], vy = a[1] - b[1], L = ux * ux + uy * uy || 1, p = (ux * vx + uy * vy) / L, q = (ux * vy - uy * vx) / L;
    c.save(); c.transform(p, q, -q, p, b[0] - p * b0[0] + q * b0[1], b[1] - q * b0[0] - p * b0[1]); c.drawImage(cv, mx - w / 2, my - h / 2, w, h); c.restore();
}
const NEAR = (t) => [keys(t, [[0, 15], [1500, -5.5, ease.inOut], [3900, -10.2]]), 5.6], CHASE = [(t) => [-6 + Math.sin(t * 0.001) * 1.5, -10], () => [9.5, -8.5]];
const car = { parts: CAR, nose: [2.2, 1], tail: [-2.2, 1] };

/** Draw a model at (ox, oy, oz). hot = extra light from fire or lightning, haze = how deep it sits in the dust. */
function model(c, V, parts, ox, oy, oz, t, hot, haze, pitch = 0) {
    const E = [V.eye[0] - ox, V.eye[1] - oy, V.eye[2] - oz], cp = Math.cos(pitch), sp = Math.sin(pitch), tr = (p) => [p[0] * cp - p[1] * sp + ox, p[1] * cp + p[0] * sp + oy, p[2] + oz];
    const list = parts.map((p) => [p, Math.hypot(p.c[0] - E[0], (p.c[1] - E[1]) * 0.6, p.c[2] - E[2]) + (p.wheel ? -0.3 : 0)]).sort((a, b) => b[1] - a[1]), HZ = [224, 122, 50];
    for (const [p] of list) {
        const s = p.v.map((q) => V.P(tr(q))); if (s.some((q) => q[2] < 0.6)) continue;
        const seen = p.n.map((n) => n[0] * (E[0] - n[3]) + n[1] * (E[1] - n[4]) + n[2] * (E[2] - n[5]) > 0), thin = p.round && !p.spike && !p.pipe && !p.wheel && p.seg === undefined && Math.max(...p.size) < 0.36, base = p.rgb.map((q, k) => lerp(thin ? q * [0.72, 0.58, 0.5][k] + hot * 110 : q * 0.55, HZ[k], haze)); c.fillStyle = `rgb(${base[0] | 0},${base[1] | 0},${base[2] | 0})`; c.beginPath(); p.f.forEach((f, i) => { if (seen[i]) poly(c, f.map((k) => s[k])); }); c.fill();   // one plain shape under the faces, so no gap shows between them
        if (thin) continue;
        for (let i = 0; i < p.f.length; i++) {
            const n = p.n[i]; if (!seen[i]) continue;
            const d = Math.max(0, n[0] * SUN[0] + n[1] * SUN[1] + n[2] * SUN[2]), up = 0.5 + n[1] * 0.5, rim = Math.max(0, n[0] * 0.35 + n[1] * 0.95) ** 3, low = clamp(n[4] / 2.4), h = haze + (1 - low) * 0.08, L = 0.2 + d * 0.95 + up * 0.22 + (p.round ? -0.12 * (i >= p.f.length - 2) : Math.max(0, n[0]) * 0.16);
            const col = p.rgb.map((q, k) => lerp(q * L * [1.2, 1.0, 0.9][k] + rim * [120, 66, 24][k] + hot * (0.3 + up * 0.7) * [150, 120, 100][k], HZ[k], clamp(h)));
            c.fillStyle = `rgb(${col[0] | 0},${col[1] | 0},${col[2] | 0})`; c.beginPath(); poly(c, p.f[i].map((k) => s[k])); c.fill();
            if (p.wheel && i === (p.wheel > 0 ? p.f.length - 1 : p.f.length - 2)) hub(c, V, p, tr, t, haze); else { if (!p.round && i < 5) worn(c, p, i, s, haze); detail(c, V, p, i, tr, haze); }
        }
    }
}
/** Sand packed along the lower edge, scratches and patches: no face stays one flat colour. */
function worn(c, p, i, s, haze) {
    const [a, b, d, e] = p.f[i].map((k) => s[k]), W = Math.hypot(b[0] - a[0], b[1] - a[1]), H = Math.hypot(e[0] - a[0], e[1] - a[1]); if (W * H < 500) return;
    const at = (u, v) => [lerp(lerp(a[0], b[0], u), lerp(e[0], d[0], u), v), lerp(lerp(a[1], b[1], u), lerp(e[1], d[1], u), v)], quad = (u0, u1, v0, v1) => { c.beginPath(); poly(c, [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]); c.fill(); };
    c.save(); const n = Math.min(5, 2 + (W * H) / 6000), r = p.c[0] * 7.3 + i * 3.1;
    for (let k = 0; k < n; k++) { const u = hash(r + k) * 0.86, v = hash(r + k + 20) * 0.8, w = 0.06 + hash(r + k + 40) * 0.2, h = 0.06 + hash(r + k + 60) * 0.3; c.globalAlpha = (0.14 + hash(k + r + 5) * 0.2) * (1 - haze); c.fillStyle = ["#120806", "#c98a56", "#2a1610", "#8f4a26"][k & 3]; quad(u, Math.min(1, u + w), v, Math.min(1, v + h)); }
    if (i < 4) { const g = c.createLinearGradient(...at(0.5, 0).slice(0, 2), ...at(0.5, 0.75).slice(0, 2)); g.addColorStop(0, "rgba(214,120,50,.42)"); g.addColorStop(1, "rgba(226,140,66,0)"); c.globalAlpha = 1 - haze; c.fillStyle = g; quad(0, 1, 0, 0.75); }
    c.globalAlpha = 0.5 * (1 - haze); c.strokeStyle = "#ffc07a"; c.lineWidth = 1.2; c.beginPath(); c.moveTo(...at(0, 1)); c.lineTo(...at(1, 1)); c.stroke(); c.restore();
}
const ink = (c, a, w, col = "#140806") => { c.globalAlpha = a; c.strokeStyle = col; c.lineWidth = w; };
function hub(c, V, p, tr, t, haze) {
    const z = p.wheel > 0 ? p.v[1][2] : p.v[0][2], m = V.P(tr([p.c[0], p.c[1], z])), r = Math.hypot(p.v[0][0] - p.c[0], p.v[0][1] - p.c[1]), e = V.P(tr([p.c[0] + r, p.c[1], z])), u = V.P(tr([p.c[0], p.c[1] + r, z])), rx = [e[0] - m[0], e[1] - m[1]], ry = [u[0] - m[0], u[1] - m[1]];
    c.save(); c.transform(rx[0], rx[1], ry[0], ry[1], m[0], m[1]); c.globalAlpha = 1 - haze * 0.8;
    c.fillStyle = "#17100e"; c.beginPath(); c.arc(0, 0, 1, 0, TAU); c.fill(); c.fillStyle = "#2c201b"; c.beginPath(); c.arc(0, 0, 0.9, 0, TAU); c.fill(); for (const [q, col] of [[0.68, "#3a2a20"], [0.6, "#a5744a"], [0.46, "#4e3626"], [0.2, "#c79a68"]]) { c.fillStyle = col; c.beginPath(); c.arc(0, 0, q, 0, TAU); c.fill(); }
    c.rotate(-t * 0.021); c.fillStyle = "#1a100c"; for (let i = 0; i < 6; i++) { const a = (i / 6) * TAU; c.beginPath(); c.arc(Math.cos(a) * 0.36, Math.sin(a) * 0.36, 0.085, 0, TAU); c.fill(); } c.restore();
}
/** Windows, grille, welded seams, rust runs: small marks on chosen faces. */
function detail(c, V, p, i, tr, haze) {
    const q = p.f[i].map((k) => p.v[k]), at = (u, v) => V.P(tr([0, 1, 2].map((k) => lerp(lerp(q[0][k], q[1][k], u), lerp(q[3][k], q[2][k], u), v)))), face = (a, b, d, e, col, al = 1) => { c.globalAlpha = al * (1 - haze); c.fillStyle = col; c.beginPath(); poly(c, [at(a, d), at(b, d), at(b, e), at(a, e)]); c.fill(); c.globalAlpha = 1; }, line = (u0, v0, u1, v1) => { const a = at(u0, v0), b = at(u1, v1); c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); };
    c.save();
    if (p.cab && i < 4) { const [a, b] = i < 2 ? [0.16, 0.8] : [0.08, 0.92]; face(a, b, 0.52, 0.9, "#0e0c0e"); face(a + 0.04, a + (b - a) * 0.5, 0.58, 0.88, GLASS, 0.9); face(a + 0.04, a + (b - a) * 0.3, 0.72, 0.88, "#ffb35a", 0.7); ink(c, 0.8 * (1 - haze), 2); for (let k = 1; k < 4; k++) line(a + ((b - a) * k) / 4, 0.5, a + ((b - a) * k) / 4, 0.92); line(0.02, 0.45, 0.98, 0.45); if (i < 2) line(0.5, 0, 0.5, 0.5); }
    if (p.grille && i === 2) { face(0.08, 0.92, 0.1, 0.9, "#120a08"); ink(c, 1 - haze, 2.4, "#c79a68"); for (let k = 0; k < 9; k++) line(0.12 + k * 0.095, 0.12, 0.12 + k * 0.095, 0.88); skullMark(c, at(0.5, 0.52), Math.abs(at(0, 0.5)[0] - at(1, 0.5)[0]) * 0.34, haze); }
    if (p.stripe && i < 2) { ink(c, 0.7 * (1 - haze), 2); for (let k = 1; k < 5; k++) line(k / 5, 0.06, k / 5, 0.94); face(0.04, 0.96, 0.62, 0.7, "#d9a25a", 0.7); for (let k = 0; k < 5; k++) face(0.06 + k * 0.19, 0.17 + k * 0.19, 0.18, 0.46, "#150a08", 0.75); }
    if (p.seg !== undefined && i < p.f.length - 2) { ink(c, 0.34 * (1 - haze), 1.4); line(0, 0, 0, 1); for (let k = 0; k < 2; k++) { const a = hash(p.seg * 17 + i * 5 + k); if (a > 0.45) face(0, 1, a * 0.8, a * 0.8 + 0.05 + a * 0.1, a > 0.75 ? "#2c130a" : "#c07a42", 0.35); } }
    if (p.plow && (i === 2 || i < 2)) { ink(c, 0.8 * (1 - haze), 2.4); for (let k = 1; k < 8; k++) line(k / 8, 0, k / 8, 1); }
    c.restore(); c.globalAlpha = 1;
}
/** Our own skull sign on the nose: horns of pipe, two dark eyes. */
function skullMark(c, [x, y], s, haze) {
    if (s < 5) return; c.save(); c.translate(x, y); c.scale(s / 20, s / 20); c.globalAlpha = 1 - haze; c.fillStyle = "#e0cba4"; c.strokeStyle = "#1a0c08"; c.lineWidth = 2; c.beginPath(); c.moveTo(-15, -6); c.quadraticCurveTo(-15, -20, 0, -20); c.quadraticCurveTo(15, -20, 15, -6); c.quadraticCurveTo(15, 3, 8, 6); c.lineTo(7, 16); c.lineTo(-7, 16); c.lineTo(-8, 6); c.quadraticCurveTo(-15, 3, -15, -6); c.fill(); c.stroke();
    c.fillStyle = "#1a0c08"; for (const k of [-1, 1]) { c.beginPath(); c.ellipse(k * 6.5, -4, 4.6, 5, 0, 0, TAU); c.fill(); } c.beginPath(); poly(c, [[0, 1], [3, 7], [-3, 7]]); c.fill(); for (let i = -2; i < 3; i++) c.fillRect(i * 3 - 0.5, 9, 1, 7); c.restore();
}

/** A raider on a swaying pole above a chase car. */
function poleMan(c, V, base, t, i, haze, k = 1, H = 5) {
    const b = V.P(base), sc = V.F / b[2], bend = Math.sin(t * 0.0042 + i * 2.1) * 1.5 * k, top = V.P([base[0] + bend * 0.7 - 0.6, base[1] + H, base[2] + bend]), mid = V.P([base[0] - 0.1 + bend * 0.12, base[1] + H * 0.55, base[2] + bend * 0.2]); if (b[2] < 2) return;
    const col = haze > 0.4 ? "#6a2a10" : "#1c0b07", lit = haze > 0.4 ? "#c8662a" : "#e8954a", s = sc * 1.0; c.save(); c.strokeStyle = col; c.lineWidth = Math.max(1.6, 0.1 * sc); c.beginPath(); c.moveTo(b[0], b[1]); c.quadraticCurveTo(mid[0], mid[1], top[0], top[1]); c.stroke();
    c.translate(top[0], top[1]); c.rotate(Math.atan2(top[0] - mid[0], mid[1] - top[1]) * 1.1); const m = (a, d, r, q) => limb(c, [a[0] * s, a[1] * s], [d[0] * s, d[1] * s], r * s, q * s), reach = Math.sin(t * 0.006 + i) * 0.15;
    for (const [dx, f] of [[-0.035, lit], [0, col]]) {                                                          // hooked by the knees, body leaning far out, one arm thrown up
        c.save(); c.translate(dx * s, dx * s); c.fillStyle = f; c.beginPath(); const hip = [0.28, 0.1], sh = [0.62, -0.42]; m(hip, [0.02, 0.42], 0.12, 0.085); m([0.02, 0.42], [-0.08, 0.92], 0.085, 0.05); m(hip, [0.14, 0.52], 0.12, 0.085); m([0.14, 0.52], [0.02, 0.98], 0.085, 0.05); m(hip, sh, 0.14, 0.19); m(sh, [0.36, -0.2], 0.085, 0.06); m([0.36, -0.2], [0.02, -0.08], 0.06, 0.045);
        m(sh, [0.94, -0.66 + reach], 0.085, 0.06); m([0.94, -0.66 + reach], [1.04, -1.04 + reach], 0.06, 0.045); m([1.04, -1.1 + reach], [1.04, -1.5 + reach], 0.03, 0.02); m(sh, [0.72, -0.62], 0.07, 0.06); c.moveTo(0.9 * s, -0.74 * s); c.ellipse(0.77 * s, -0.74 * s, 0.11 * s, 0.135 * s, 0.4, 0, TAU); c.fill(); c.restore();
    }
    c.restore();
}

/** Chalk-white raiders standing on the tanker, spears up; they duck when the blast comes. */
function crew(S, c, V, t, after) {
    for (const [i, x, f] of [[0, -10.6, 1], [1, -6.3, -1], [2, -2.5, 1]]) {
        const p = V.P([x, 3.82 + bump(t, 0), 0.25]), s = V.F / p[2], duck = after > 0 ? 0.34 * clamp(after / 90) * Math.exp(-Math.max(0, after - 260) / 260) : 0, sway = Math.sin(t * 0.007 + i * 2) * 0.07, up = after < 0 ? 0.5 + 0.5 * Math.sin(t * 0.005 + i * 1.7) : 1 - duck * 2;
        const hip = [-0.05, -0.92 + duck * 0.9], sh = [-0.16 + sway, -1.47 + duck * 1.1], head = [sh[0] + 0.05, sh[1] - 0.27], hand = [sh[0] + 0.42, sh[1] - 0.1 - 0.42 * up], m = (a, b, r, q) => limb(c, [a[0] * s, a[1] * s], [b[0] * s, b[1] * s], r * s, q * s);
        const kn = (fx) => [lerp(hip[0], fx, 0.55) + 0.16 + duck * 0.3, hip[1] * 0.5], elbow = [sh[0] + 0.32, sh[1] + 0.1 - 0.12 * up];
        c.save(); c.translate(p[0], p[1]); c.strokeStyle = "#2a1008"; c.lineWidth = Math.max(1.4, 0.05 * s); c.beginPath(); c.moveTo((hand[0] - 0.62) * s, (hand[1] + 0.34) * s); c.lineTo((hand[0] + 1.1) * s, (hand[1] - 0.6) * s); c.stroke();
        c.fillStyle = "#d9a064"; c.beginPath(); m([hand[0] + 0.95, hand[1] - 0.52], [hand[0] + 1.35, hand[1] - 0.74], 0.085, 0.01); c.fill();
        for (const [dx, skin, cloth] of [[-0.035, "#ffb45c", "#c8662a"], [0.01, "#cdb094", "#241009"]]) {
            c.fillStyle = cloth; c.beginPath(); for (const fx of [-0.3, 0.26]) { m([hip[0] + dx, hip[1]], [kn(fx)[0] + dx, kn(fx)[1]], 0.125, 0.085); m([kn(fx)[0] + dx, kn(fx)[1]], [fx + dx, 0], 0.085, 0.06); m([fx + dx, -0.02], [fx + 0.15 + dx, 0.01], 0.06, 0.045); } c.fill();
            c.fillStyle = skin; c.beginPath(); m([hip[0] + dx, hip[1] - 0.04], [sh[0] + dx, sh[1]], 0.12, 0.185); m([sh[0] + dx, sh[1] + 0.02], [elbow[0] + dx, elbow[1]], 0.08, 0.06); m([elbow[0] + dx, elbow[1]], [hand[0] + dx, hand[1]], 0.058, 0.045); m([sh[0] - 0.06 + dx, sh[1] + 0.02], [sh[0] - 0.3 + dx, sh[1] + 0.3], 0.075, 0.055); m([sh[0] - 0.3 + dx, sh[1] + 0.3], [hip[0] - 0.08 + dx, hip[1] - 0.02], 0.055, 0.04); m([sh[0] + dx, sh[1] - 0.06], [head[0] + dx, head[1] + 0.1], 0.065, 0.06); c.moveTo((head[0] + 0.12 + dx) * s, head[1] * s); c.ellipse((head[0] + dx) * s, head[1] * s, 0.115 * s, 0.145 * s, 0, 0, TAU); c.fill();
        }
        c.fillStyle = "#1a0a06"; c.beginPath(); c.ellipse((head[0] + 0.07) * s, (head[1] - 0.015) * s, 0.07 * s, 0.04 * s, 0, 0, TAU); c.fill(); c.lineWidth = Math.max(1, 0.035 * s); c.strokeStyle = "#1a0a06"; c.beginPath(); c.moveTo((sh[0] - 0.12) * s, (sh[1] - 0.04) * s); c.lineTo((hip[0] + 0.1) * s, (hip[1] - 0.06) * s); c.moveTo((hip[0] - 0.13) * s, hip[1] * s); c.lineTo((hip[0] + 0.13) * s, hip[1] * s); c.stroke();
        c.restore();
    }
}

/** The man with the flame guitar, high on the last wagon's wall of speakers. */
function guitarWagon(S, c, V, t, x, z, after) {
    const P = (a, b, d = 0) => V.P([x + a, b, z + d]), s = V.F / P(0, 0)[2], f = (pts, col) => { c.fillStyle = col; c.beginPath(); poly(c, pts); c.fill(); };
    f([P(-3, 0.8), P(3.4, 0.8), P(3.4, 1.8), P(-3, 1.8)], "#6b2c12"); f([P(-2.6, 1.8), P(1.6, 1.8), P(1.6, 5.4), P(-2.6, 5.4)], "#7a3516");
    for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) { const p = P(-2.05 + i * 1.04, 2.4 + j * 1.18); c.fillStyle = "#4a1c0c"; c.beginPath(); c.arc(p[0], p[1], 0.44 * s, 0, TAU); c.fill(); c.fillStyle = "#a04c20"; c.beginPath(); c.arc(p[0], p[1], 0.2 * s, 0, TAU); c.fill(); }
    for (const a of [-2, 2.4]) { const p = P(a, 0.7); c.fillStyle = "#4a1c0c"; c.beginPath(); c.arc(p[0], p[1], 0.75 * s, 0, TAU); c.fill(); }
    const g = P(2.6, 4.1 + Math.sin(t * 0.01) * 0.25), q = (a, b) => [g[0] + a * s, g[1] + b * s]; c.fillStyle = "#3a1208"; c.beginPath(); limb(c, q(0, 0.5), q(0.05, -0.3), 0.17 * s, 0.22 * s); limb(c, q(0, 0.5), q(0.35, 1.2), 0.14 * s, 0.08 * s); limb(c, q(0, 0.5), q(-0.3, 1.25), 0.14 * s, 0.08 * s); limb(c, q(0.05, -0.3), q(0.5, 0.05), 0.08 * s, 0.06 * s); c.ellipse(...q(0.12, -0.72), 0.14 * s, 0.18 * s, 0, 0, TAU); c.fill(); c.strokeStyle = "#e8954a"; c.lineWidth = 0.12 * s; c.beginPath(); c.moveTo(...q(-0.3, 0.4)); c.lineTo(...q(1.5, -0.35)); c.stroke();
    flame(S, c, q(1.5, -0.35), 0.35, (1.6 + 0.8 * noise(t * 0.01, 3) + (after > 0 ? 1.6 : 0)) * s, t, 3);
}

/** Jet of fire from a point: dir in radians, len in units. */
function flame(S, c, [x, y], dir, len, t, seed) {
    c.save(); c.globalCompositeOperation = "lighter"; const dx = Math.sin(dir), dy = -Math.cos(dir);
    for (let i = 0; i < 7; i++) { const p = (t * 0.0042 + i / 7 + seed * 0.37) % 1, w = (noise(t * 0.012 + i, seed) - 0.5) * len * 0.3 * p, px = x + dx * len * p + dy * w, py = y + dy * len * p - dx * w, r = len * (0.1 + 0.24 * Math.sin(Math.min(1, p * 1.25) * Math.PI)), a = (1 - p) ** 0.7; S.puff(c, px, py, r * 1.4, "#e03206", a * 0.8); S.puff(c, px, py, r * 0.8, "#ff4a10", a * 0.7); if (p < 0.5) S.puff(c, px, py, r * 0.5, "#ffb890", a * 0.7); S.puff(S.g, px, py, r * 1.2, "#b02804", a * 0.35); }
    c.restore();
}

function fireball(S, c, x, y, s, after) {
    if (after < 0 || after > 2300) return; const T = after / 1000;
    S.both((k) => { k.save(); k.globalCompositeOperation = "lighter"; S.puff(k, x, y - 40 * s, 520 * s * (0.5 + T), "#e8480c", 0.7 * Math.exp(-T * 1.7)); k.restore(); });
    for (let i = 0; i < 34; i++) { const a = hash(i) * TAU, v = 0.35 + hash(i + 9) * 0.65, e = 1 - Math.exp(-T * 3.6), px = x + Math.cos(a) * 190 * v * e * s, py = y - (70 + Math.sin(a) * 120 * v) * e * s - T * 110 * s * v, r = (30 + 105 * e * (0.5 + hash(i + 3) * 0.6)) * s, cool = clamp(T * 1.5 - hash(i + 5) * 0.55); if (cool < 1) smoke(S, c, "fire", FIRE, i, px, py, r, (1 - cool) * 1.0, a + T); if (cool > 0) smoke(S, c, "soot", DARK, i, px, py, r * 1.08, cool * clamp(1.9 - T * 0.85) * 0.9, a + T); }
    S.sparks({ t0: HIT, n: 60, x, y: y - 40 * s, dir: -Math.PI / 2, spread: 1.5, speed: [300, 1500], life: [400, 1300], cols: ["#fff3cf", "#ffb04a", "#ff6a1c"], w: 4, seed: 11, grav: 900 });
}

export default {
    id: "film-storm-rig", dur: 3900, hit: HIT, hold: 75,
    draw(S, t) {
        const { ctx, g } = S, hw = S.hw, after = t - HIT, on = after >= 0, [wall, sky, ground] = storm(S), fl = Math.max(0, Math.exp(-((t - 560) ** 2) / 5200)), glow = strike(t);       // one far flash, then the big one
        for (let i = 0; i < 4; i++) { smokeSprite(S, "dust", DUST, i); smokeSprite(S, "soot", DARK, i); smokeSprite(S, "fire", FIRE, i, 0.2, 0.8); } const cv = plate(S, 112);
        const run = t * 0.034, yaw = turn(t), V = shot(t);
        const cam = { roll: keys(t, [[0, -0.05], [900, 0.02], [HIT, -0.02], [HIT + 70, 0.028], [3900, 0.006]]), zoom: keys(t, [[0, 1.05], [HIT, 1], [HIT + 70, 1.07, ease.out3], [3900, 1.03]]), shake: on ? 4 + 17 * Math.exp(-after / 150) : 4, y: Math.sin(t * 0.021) * 3 };
        S.cam(cam, 1, (c) => {
            const X = hw + 130, sh = yaw * 380; c.drawImage(sky, -X, -640, X * 2, 640 + HY + 30);
            c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, -hw * 0.75 + sh * 0.3, HY - 110, 420, "#ffd98a", 0.9); S.puff(c, -hw * 0.75 + sh * 0.3, HY - 110, 74, "#fff6d8", 1); c.restore();
            for (const [k, al, y, h, v] of [[0.6, 0.9, -470, 560, 0.018], [1, 1, -350, 470, 0.034]]) { const w = k < 1 ? 1500 : 2100, o = -X - 120 + sh * k * 0.5 - t * v; c.globalAlpha = al; const a = o + (k < 1 ? -300 : 0); c.drawImage(wall, a, y, w, h); c.drawImage(wall, a + w - 1, y, w, h); c.globalAlpha = 1; }
            if (glow > 0.01) { c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, on ? hw * 0.36 : hw * 0.6, -210, 720, "#ff6a3a", glow * 0.6); S.puff(c, on ? hw * 0.36 : hw * 0.6, -230, 340, "#e8c8d0", glow * 0.45); c.restore(); }
            strikes(S, c, hw, t, after);
            c.drawImage(ground, -X, HY - 4, X * 2, 480); S.puff(c, 0, HY + 2, X * 1.5, "#ffb45c", 0.95, 52);
        });
        S.cam(cam, 1, (c) => {
            tracks(c, V, run);
            guitarWagon(S, c, V, t, -17, -17, after); wake(S, c, V, run, t, [-20, -17], 1.2, 9, 0.5);
            for (const s of [1, 2]) { const [x, z] = CHASE[s - 1](t); wake(S, c, V, run, t, [x - 2, z], 0.9, 12, s); shade(c, V, x - 2.2, x + 2.4, z); moving(S, c, t, { ...car, key: `sr:far${s}`, at: CHASE[s - 1], w: 640, h: 300, seed: s, haze: 0.5, late: s * 10 }); poleMan(c, V, [x - 1.7, 1.4, z], t, s, 0.5); }
            const bx = -9.5, bz = -6; if (after < 60) model(c, V, CAR, bx, bump(t, 5), bz, t, glow, 0.1); else if (after < 820) model(c, V, CAR, bx - after * 0.004, Math.max(0, (after / 1000) * 7.5 - 6.5 * (after / 1000) ** 2), bz, t, 0.6 * Math.exp(-after / 500), 0.1, after * 0.0042);
            const b = V.P([bx, 1.6, bz]); fireball(S, c, b[0], b[1], (V.F / b[2]) / 24, after);
            shade(c, V, -12.4, 9.4, 0); wake(S, c, V, run, t, [-13.2, -1], 2, 18, 3); moving(S, c, t, { key: "sr:rig", parts: RIG, at: () => [0, 0], nose: [9, 1.5], tail: [-12.5, 2.5], w: 1900, h: 860, seed: 0, haze: 0.02 }); crew(S, c, V, t, after); lampsOn(S, c, V);
            pipes(S, c, V, t, after);
            wake(S, c, V, run, t, [5.8, 1.6], 0.6, 8, 7); wake(S, c, V, run, t, [-1.5, 1.8], 0.7, 9, 8); wake(S, c, V, run, t, [-11.6, 1.9], 1.4, 15, 9);
            const [fx, fz] = NEAR(t); wake(S, c, V, run, t, [fx - 2, fz], 1, 14, 4); if (V.P([fx, 1, fz])[2] > 4) { shade(c, V, fx - 2.2, fx + 2.4, fz); moving(S, c, t, { ...car, key: "sr:near", at: NEAR, w: 1300, h: 760, seed: 8, haze: 0, late: 15 }); poleMan(c, V, [fx - 1.7, 1.4, fz], t, 6, 0, 1.1, 4); wake(S, c, V, run, t, [fx - 1.6, fz + 1.2], 0.8, 10, 12); }
        });
        S.cam({ ...cam, shake: 0 }, 1, (c) => near(S, c, hw, t));
        S.bloom(0.95); title(S, ctx, cv, after, t);
        S.flash(on ? 0.42 * Math.exp(-after / 85) : 0.1 * fl, "#ffe2c4"); S.bars = seg(t, 0, 240, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.06;
    },
};

function strikes(S, c, hw, t, after) {
    const draw = (x, y, x2, y2, seed, k, w) => { if (k < 0.02) return; const lines = bolt(x, y, x2, y2, seed, 0.2, 7); S.both((q) => { q.save(); q.globalCompositeOperation = "lighter"; q.globalAlpha = clamp(k); q.strokeStyle = q === c ? "#fff6f2" : "#c8687a"; for (const [p, a] of lines) { q.lineWidth = (q === c ? w : w * 2) * a + 0.5; q.beginPath(); poly(q, p, false); q.stroke(); } q.restore(); }); };
    draw(hw * 0.7, -430, hw * 0.52, HY - 60, 7, Math.exp(-((t - 560) ** 2) / 9000), 3.4);
    if (after >= 0) { draw(hw * 0.28, -470, hw * 0.44, HY - 8, 23, Math.exp(-after / 420), 5); draw(hw * 0.5, -450, hw * 0.86, HY - 30, 31, Math.exp(-after / 300) * 0.8, 4); draw(-hw * 0.2, -440, -hw * 0.36, HY - 70, 45, Math.exp(-after / 260) * 0.7, 3.4); }
}
/** Shadow on the sand; the sun stands behind the convoy, so it falls towards the camera. */
function shade(c, V, x0, x1, z) {
    for (const [g, a] of [[0.5, 0.28], [0, 0.5]]) { const p = [[x0 - g, z - 1.3], [x1 + g, z - 1.3], [x1 + g - 0.9, z + 2.1 + g], [x0 - g - 0.9, z + 2.1 + g]].map(([x, q]) => V.P([x, 0, q])); if (p.some((q) => q[2] < 2)) return; c.save(); c.globalAlpha = a; c.fillStyle = "#2a0c05"; c.beginPath(); poly(c, p); c.fill(); c.restore(); }
}
/** Ruts and stones that slide back under the convoy. */
function tracks(c, V, run) {
    c.save();
    for (let i = 0; i < 90; i++) { const x = 26 - (((i * 1.13 + run) % 70) + 70) % 70, z = (hash(i) - 0.45) * 34, a = V.P([x, 0, z]), b = V.P([x - 1.1 - hash(i + 4) * 2.4, 0, z]); if (a[2] < 2.5 || b[2] < 2.5) continue; c.globalAlpha = 0.16 + hash(i + 2) * 0.2; c.strokeStyle = i % 3 ? "#5a2108" : "#ffd08a"; c.lineWidth = clamp(70 / a[2], 0.8, 7); c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]); c.stroke(); }
    c.restore();
}
/** Rolling dust behind a wheel set; every lump is born at the wheel and stays on the ground while the rig drives on. */
function wake(S, c, V, run, t, [x, z], s, n, seed) {
    for (let i = n - 1; i >= 0; i--) {
        const p = ((t * 0.0011 + i / n + seed * 0.13) % 1 + 1) % 1, k = Math.floor(t * 0.0011 + i / n + seed * 0.13), h = hash(i * 7 + k * 13 + seed), q = V.P([x - p * (9 + 6 * s), 0.25 + p * (1.5 + h * 2) * s, z + (h - 0.5) * 2.6 * s * (0.4 + p)]); if (q[2] < 2.6) continue;
        const r = ((0.45 + p * 2.3) * s * V.F) / q[2]; smoke(S, c, "dust", DUST, i + k, q[0], q[1], Math.min(r, 420), 0.8 * clamp(p * 9) * (1 - p) ** 0.8 * clamp((q[2] - 2.6) / 4), h * 6 + p * 2, 0.82);
    }
}
function lampsOn(S, c, V) {
    for (const [x, y, z, r] of [[8.55, 1.7, 1.15, 1], [8.55, 1.7, -1.15, 1], [3.2, 3.7, 0.5, 0.7], [3.2, 3.7, -0.5, 0.7]]) { const p = V.P([x, y, z]), s = V.F / p[2]; c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, p[0], p[1], 1.5 * s * r, "#ff9a58", 0.7); S.puff(c, p[0], p[1], 0.34 * s * r, "#ffeede", 1); c.restore(); S.puff(S.g, p[0], p[1], 0.6 * s * r, "#d86a34", 0.7); }
}
function pipes(S, c, V, t, after) {
    const k = after < 0 ? 0.25 + 0.75 * Math.exp(-(((t - 900) / 190) ** 2)) : 0.5 + 1.3 * Math.exp(-after / 520);
    for (const s of [-1, 1]) for (let i = 0; i < 4; i += s < 0 ? 2 : 1) { const p = V.P([1.25 - i * 0.36, 4.2 + (i % 2) * 0.3, s * 1.28]); flame(S, c, p, -0.75, ((0.9 + 1.5 * k) * V.F) / p[2], t + i * 60, i + (s > 0 ? 4 : 0)); }
}
/** Sand that flies past the lens. */
function near(S, c, hw, t) {
    for (let i = 0; i < 4; i++) { const p = (t * (0.0011 + hash(i) * 0.0005) + hash(i + 3)) % 1, x = lerp(hw + 420, -hw - 420, p); smoke(S, c, "dust", DUST, i, x, 300 + hash(i + 8) * 120, 230 + hash(i) * 150, 0.4, i + p * 2, 0.6); }
    c.save(); c.strokeStyle = "#ffd9a0"; c.globalCompositeOperation = "lighter"; for (let i = 0; i < 70; i++) { const p = (t * (0.0016 + hash(i) * 0.0022) + hash(i + 31)) % 1, x = lerp(hw + 80, -hw - 160, p), y = -330 + hash(i + 12) * 680 + p * 40; c.globalAlpha = 0.16 + hash(i + 6) * 0.35; c.lineWidth = 1 + hash(i + 5) * 2.4; c.beginPath(); c.moveTo(x, y); c.lineTo(x + 26 + hash(i) * 70, y - 4); c.stroke(); } c.restore();
}

/** Cut from scrap plate: heavy, riveted, eaten by sand, the edges still glowing. */
function plate(S, size) {
    const L = S.title(size, 2.05), w = Math.min(S.w, (L ? L.w : S.w * 0.84) + 130), H = size * 2;
    return [S.bake(`sr:title:${S.text}`, w, H, (c) => {
        const o = { size, track: 2.05, cap: "butt" }, lw = size * 0.25; c.save(); c.translate(7, 10); S.word(c, { ...o, w: lw + 12, col: "rgba(20,5,2,.85)" }); c.restore(); S.word(c, { ...o, w: lw + 11, col: "#1a0704" }); S.word(c, { ...o, w: lw + 5, col: "#ffcf86" });
        const q = c.createLinearGradient(0, -size * 0.6, 0, size * 0.6); for (const [k, v] of [[0, "#e9b878"], [0.35, "#b06a38"], [0.7, "#6b3018"], [1, "#3a140a"]]) q.addColorStop(k, v); S.word(c, { ...o, w: lw, col: q }); c.globalCompositeOperation = "source-atop";
        c.drawImage(pixels(Math.round(w / 2), Math.round(H / 2), (x, y) => { const v = fbm(x * 0.07, y * 0.09 + 60, 5), k = noise(x * 0.55, y * 0.5); return v > 0.56 ? [30, 8, 3, (v - 0.56) * 5 + k * 0.1] : v < 0.4 ? [255, 190, 110, (0.4 - v) * 2.4] : k > 0.86 ? [20, 6, 2, 0.5] : null; }), -w / 2, -H / 2, w, H);
        c.strokeStyle = "rgba(18,5,2,.8)"; c.lineWidth = 2.2; for (let i = 0; i < 26; i++) { let x = (hash(i) - 0.5) * w, y = (hash(i + 40) - 0.5) * size * 1.1; c.beginPath(); c.moveTo(x, y); for (let j = 0; j < 4; j++) { x += (hash(i * 5 + j) - 0.5) * 34; y += (hash(i * 7 + j) - 0.3) * 22; c.lineTo(x, y); } c.stroke(); }
        if (L) for (const gl of L.glyphs) for (const l of gl.lines) for (const p of [l[0], l[l.length - 1]]) { c.fillStyle = "#1e0a05"; c.beginPath(); c.arc(p[0], p[1], 4.6, 0, TAU); c.fill(); c.fillStyle = "#e0a868"; c.beginPath(); c.arc(p[0] - 1, p[1] - 1, 2.6, 0, TAU); c.fill(); }
    }), w, H, size];
}
function title(S, c, [cv, w, H, size], after, t) {
    const k = seg(after, 180, 360, ease.out4); if (k <= 0) return; const out = 1 - seg(t, 3650, 3890), z = lerp(1.8, 1, k), y = -222, hot = Math.exp(-Math.max(0, after - 360) / 620), hit = after > 360 ? 7 * Math.exp(-(after - 360) / 80) : 0, dx = Math.sin(after * 0.13) * hit;
    c.save(); c.globalAlpha = k * out; S.puff(c, 0, y, w * 0.62, "#1a0603", 0.5, 150); c.translate(dx, y); c.scale(z, z); c.drawImage(cv, -w / 2, -H / 2, w, H); if (hot > 0.02) { c.globalCompositeOperation = "lighter"; c.globalAlpha = hot * 0.8 * out; S.word(c, { size, track: 2.05, cap: "butt", w: size * 0.25, col: "#ff3c0c" }); } c.restore();
    S.g.save(); S.g.translate(dx, y); S.g.globalAlpha = (0.12 + hot * 0.5) * out; S.word(S.g, { size, track: 2.05, cap: "butt", w: size * 0.22, col: "#e84408" }); S.g.restore(); S.bloom(0.8);
    S.sparks({ t0: HIT + 360, n: 60, x: 0, y: y + 40, dir: Math.PI / 2, spread: 1.5, speed: [200, 1500], life: [300, 900], cols: ["#fff3cf", "#ffb04a", "#ff6a1c"], w: 3, seed: 14 });
    for (let i = 0; i < 9; i++) { const q = (after - 300) / 1000 - i * 0.02; if (q > 0 && q < 1) smoke(S, c, "dust", DUST, i, (hash(i) - 0.5) * w + (i % 2 ? 1 : -1) * q * 160, y + 70 - q * 30, 50 + q * 150, 0.6 * (1 - q), i, 0.6); }
}
