/** Batman: rain over Gotham, the signal on the clouds, a dive from a gargoyle, and the landing on a tower with the cape open in the light. */
import { TAU, clamp, ease, hash, keys, lerp, limb, rgba, seg } from "./lib.mjs";
import { at, baker, bar, basis, boltPts, body, cloud, decal, egg, fbm, put, rgb, sculpt, sheet, smooth, titlePic } from "./hero_kit.mjs";

const HIT = 1960, GOLD = "#ffcf5a";
/** The bat mark, drawn from scratch: half width 1. */
export function bat(c, s = 1) {
    const R = [[0.05, -0.17], [0.085, -0.31], [0.125, -0.15]];
    for (const q of [1, -1]) {
        c.beginPath(); c.moveTo(0, -0.17 * s);
        for (const [x, y] of R) c.lineTo(q * x * s, y * s);
        const b = (...a) => c.bezierCurveTo(...a.map((v, i) => v * s * (i % 2 ? 1 : q)));
        b(0.17, -0.07, 0.3, -0.07, 0.34, -0.19); b(0.37, -0.28, 0.35, -0.37, 0.3, -0.43); b(0.62, -0.42, 0.95, -0.2, 1, 0.08); b(0.99, 0.19, 0.95, 0.28, 0.89, 0.36);
        b(0.87, 0.2, 0.75, 0.1, 0.63, 0.11); b(0.56, 0.12, 0.5, 0.18, 0.48, 0.27); b(0.42, 0.15, 0.29, 0.12, 0.21, 0.19); b(0.12, 0.26, 0.04, 0.36, 0, 0.52); c.lineTo(-q * 0.01 * s, 0.4 * s); c.lineTo(-q * 0.01 * s, -0.17 * s); c.fill();
    }
}
const M = { suit: 0, cowl: 1, skin: 2, glove: 1, boot: 1, trunk: 1, belt: 3, stone: 4, cape: 5, neck: 1, head: 1 };
const MATS = [{ col: "#2b3038", spec: 0.35, gloss: 18, sheen: 0.3, tex: 0.5, tf: 1.1 }, { col: "#0b0d12", spec: 0.6, gloss: 26, sheen: 0.5 }, { col: "#a97b62", spec: 0.16, gloss: 14 }, { col: "#b98a2a", spec: 0.9, gloss: 30, sheen: 0.4 }, { col: "#4c5057", spec: 0.75, gloss: 34, sheen: 0.5, tex: 1.1, tf: 0.5 }, { col: "#0c0e14", spec: 0.35, gloss: 12, sheen: 0.7, tex: 0.3, tf: 0.4 }];
const LIGHT = [{ d: [-0.5, -0.75, 0.55], col: "#8fb0dc", i: 0.75 }, { d: [0.75, -0.5, 0.1], col: "#ffc860", i: 4.2, rim: 1.9 }, { d: [-0.9, -0.2, 0.1], col: "#6f9be8", i: 2.4, rim: 2 }];
const AMB = ["#39465e", "#1a1410"];

function cowl(j, s) {
    const h = j.h, H = j.H, HT = { tag: "head", k: 4 * s }, o = [];
    for (const q of [-1, 1]) { o.push(bar(h(q * 17, 28, -2), h(q * 20.5, 71, -5), 8.5 * s, 1.3 * s, 1, HT)); o.push(bar(h(q * 4, 8, 29), h(q * 20, 14.5, 21), 3.6 * s, 3 * s, 1, HT)); }
    o.push(bar(h(0, -30, -10), j.c(0, 158, -8), 21 * s, 34 * s, 1, { tag: "neck", k: 8 * s }));
    return o;
}
const eyes = () => decal(120, 90, (c) => { for (const q of [-1, 1]) { c.save(); c.translate(60 + q * 25, 45); c.scale(q, 1); c.fillStyle = "#f3f7ff"; c.beginPath(); c.moveTo(-15, 8); c.quadraticCurveTo(2, 2, 18, -10); c.quadraticCurveTo(15, 12, -2, 13); c.quadraticCurveTo(-10, 13, -15, 8); c.fill(); c.restore(); } });
const mark = () => decal(220, 110, (c) => { c.translate(110, 55); c.fillStyle = "#08090c"; c.beginPath(); c.ellipse(0, 0, 109, 54, 0, 0, TAU); c.fill(); c.fillStyle = "#e9ab1c"; c.beginPath(); c.ellipse(0, 0, 103, 49, 0, 0, TAU); c.fill(); c.fillStyle = "#08090c"; bat(c, 92); });
function dress(p, s, o = {}) {
    const { prims, j } = body(p, M, s, { bulk: 1.12, neck: 1.35, noEars: true, gloveCut: 0.2, bootCut: 0.22, trunkCut: 0.16, ...o });
    prims.push(...cowl(j, s));
    for (const q of [["wrL", "elL"], ["wrR", "elR"]]) for (let i = 0; i < 3; i++) {     // blades on the gauntlets
        const a = j[q[1]], b = j[q[0]], m = [0, 1, 2].map((n) => lerp(a[n], b[n], 0.35 + i * 0.22)), up = [0, 1, 2].map((n) => a[n] - b[n]), l = Math.hypot(...up);
        prims.push(bar(m, [m[0] + (up[0] / l) * 12 * s, m[1] + (up[1] / l) * 12 * s + 19 * s, m[2]], 5 * s, 1 * s, 1, { tag: "x", k: 2 }));
    }
    const belt = [];
    for (let i = -3; i <= 3; i++) belt.push(egg(at(j.pel, j.P, i * 10.6, 27, 21 - i * i * 1.5, s), j.P, [i ? 5 * s : 8 * s, 6.5 * s, 5 * s], 3, { tag: "x", k: 1 }));
    prims.push(...belt);
    const local = {
        head: { o: j.head, B: j.H, s, fn: (x, y, z) => (z > 4 && y < -4.5 - Math.abs(x) * 0.12 + (Math.abs(x) < 6 ? 2.5 - Math.abs(x) * 0.4 : 0) && Math.abs(x) < 17 + (y + 10) * 0.12 && y > -40 ? 2 : 1) },
        pel: { o: j.pel, B: j.P, s, fn: (x, y, z, m) => (y > 20 && y < 33 ? 3 : m) }, torso: { o: j.pel, B: j.P, s, fn: (x, y, z, m) => (y > 21 && y < 33 ? 3 : m) },
    };
    const decals = [{ tag: "torso", o: j.c(0, 124, 0), B: j.C, s, w: 66, h: 34, img: mark() }, { tag: "head", o: j.h(0, 4.5, 0), B: j.H, s, w: 40, h: 26, img: eyes(), z: 17, glow: 0.5 }];
    return { prims, j, local, decals };
}
const POSES = {
    land: () => dress({ pel: [0, 26, 0], P: basis(0.14, 0.02, 0), C: basis(-0.04, 0.16, 0.02), H: basis(0.02, 0.2, 0), armL: [[-0.34, 0.92, 0.12], [-0.16, 0.95, 0.24]], armR: [[0.34, 0.92, 0.12], [0.16, 0.95, 0.24]], legL: [[-0.27, 0.94, 0.16], [-0.14, 0.97, -0.12], [-0.42, 0.3, 0.86]], legR: [[0.27, 0.94, 0.22], [0.1, 0.97, -0.16], [0.42, 0.3, 0.86]] }, 0.86, { bulk: 1.26, neck: 1.7 }),
    crouch: () => dress({ pel: [-62, 92, 0], P: basis(0.75, 0, 0.5), C: basis(0.75, 0.1, 0.62), H: basis(0.95, 0.12, 0.16), armL: [[0.2, 0.85, 0.5], [0.62, 0.75, 0.2]], armR: [[0.1, 0.8, 0.55], [0.55, 0.8, 0.25]], handR: "open", legL: [[0.8, -0.55, 0.0], [-0.35, 0.9, 0], [0.95, 0.15, 0.2]], legR: [[0.72, -0.38, 0.6], [-0.45, 0.9, 0.1], [0.9, 0.2, 0.4]] }, 0.92),
    dive: () => dress({ pel: [-50, -10, 0], P: basis(1.15, 0, 1.45), C: basis(1.05, 0, 1.5), H: basis(1.1, 0, 0.95), armL: [[-0.75, -0.3, 0.4], [-0.95, -0.2, 0.1]], armR: [[-0.8, 0.42, 0.5], [-0.95, 0.1, 0.1]], legL: [[-0.98, -0.1, -0.2], [-0.98, 0.14, 0], [-0.95, 0.2, 0]], legR: [[-0.9, 0.2, 0.3], [-0.93, -0.35, 0], [-0.95, -0.1, 0]] }, 0.8),
};
function paintPose(n) { return (c, cv) => { const d = POSES[n](); sculpt(c, cv, d.prims, { mats: MATS, lights: LIGHT, amb: AMB, local: d.local, decals: d.decals, expo: 1.25 }); }; }


/** Stone beast on the ledge. */
function paintStone(c, cv) {
    const P = [], B = basis(0.9, 0, 0.12), st = { tag: "stone", k: 16, skin: 2 }, sm = { tag: "stone", k: 7, skin: 1.2 };
    const g = (x, y, z) => at([-70, 250, 0], B, x, y, z, 1), hB = basis(0.95, 0.1, 0.16), h = (x, y, z) => at([96, 178, 120], hB, x, y, z, 1.3);
    const wing = (q, z) => { for (let i = 0; i < 5; i++) { const a = -2.5 - i * 0.26, r = 250 - i * 22, o = [-96, 208, z]; P.push(bar(o, [o[0] + Math.cos(a) * r, o[1] + Math.sin(a) * r, z - 40 * q], 15, 4, 4, { tag: "stone", k: 5, skin: 1 })); if (i) for (let n = 1; n < 6; n++) { const b = a + 0.13, e = r * (n / 6) * 0.92; P.push(egg([o[0] + Math.cos(b) * e, o[1] + Math.sin(b) * e, z - 6], basis(0, 0, b + Math.PI / 2), [e * 0.15 + 4, 30, 7], 4, { tag: "stone", k: 5, skin: 1 })); } } };
    wing(1, -90);
    P.push(egg(g(0, -50, -50), B, [84, 76, 120], 4, st), egg(g(0, 24, 60), B, [66, 64, 74], 4, st), bar(g(0, 34, 80), g(0, 60, 170), 50, 38, 4, st));
    for (let i = 0; i < 5; i++) P.push(bar(g(0, 92 - i * 14, 130 - i * 46), g(0, 122 - i * 12, 108 - i * 46), 15, 3, 4, sm));
    P.push(egg(h(0, 4, 0), hB, [34, 34, 42], 4, st), egg(h(0, -4, 40), hB, [22, 15, 32], 4, sm), bar(h(0, 12, 34), h(0, 3, 72), 11, 10, 4, sm), egg(h(0, -37, 26), hB, [19, 8, 36], 4, sm), bar(h(0, -34, 58), h(0, -46, 62), 9, 3, 4, sm));
    for (const q of [-1, 1]) {
        P.push(bar(h(q * 20, 28, -4), h(q * 34, 58, -26), 12, 8, 4, sm), bar(h(q * 34, 58, -26), h(q * 30, 84, -62), 8, 2, 4, sm), bar(h(q * 4, 17, 38), h(q * 28, 27, 14), 9, 7, 4, sm), egg(h(q * 14, 12, 30), hB, [6, 5, 7], 4, sm), egg(h(q * 25, -20, 10), hB, [11, 24, 22], 4, sm));
        for (const [x, z, n] of [[14, 60, 20], [15, 46, 11], [15, 34, 9]]) P.push(bar(h(q * x, -14, z), h(q * x, -14 - n, z + 2), 4.4, 1, 4, { tag: "stone", k: 2, skin: 0.6 })); P.push(bar(h(q * 13, -34, 50), h(q * 13, -18, 52), 4, 1, 4, { tag: "stone", k: 2, skin: 0.6 }));
        P.push(bar(h(q * 30, 10, -16), h(q * 60, 30, -40), 13, 3, 4, sm));
        P.push(bar(g(q * 58, -10, 60), g(q * 72, -100, 110), 36, 25, 4, st), bar(g(q * 72, -100, 110), g(q * 72, -128, 190), 25, 20, 4, st));
        for (let i = -1; i <= 1; i++) P.push(bar(g(q * 72 + i * 17, -118, 188), g(q * 72 + i * 20, -136, 222), 12, 8, 4, sm), bar(g(q * 72 + i * 20, -136, 222), g(q * 72 + i * 22, -166, 236), 7, 1.5, 4, sm));
    }
    for (const [y, r, x] of [[392, 34, 66], [446, 26, 40], [520, 62, 96]]) P.push(bar([-460, y, 30], [x, y, 60], r, r, 4, { ...st, k: 4 }));
    for (let i = 0; i < 5; i++) P.push(bar([-400 + i * 96, 408, 90], [-400 + i * 96, 440, 96], 15, 12, 4, sm));
    sculpt(c, cv, P, { mats: MATS, lights: LIGHT, amb: AMB, expo: 1.1 });
}
/** The top of the tower he lands on. */
function paintPerch(c, cv) {
    const P = [], st = { tag: "stone", k: 5, skin: 1.6 };
    for (const [y, r, x] of [[-150, 22, 300], [-108, 15, 268], [-70, 27, 286]]) P.push(bar([-x, y, 60], [x, y, 60], r, r, 4, st));
    for (const x of [-250, 250]) P.push(bar([x, -70, 70], [x, 260, 70], 44, 48, 4, st));
    for (let i = -3; i <= 3; i++) P.push(bar([i * 62, -40, 40], [i * 62, 260, 40], 25, 27, 4, st));
    for (let i = -4; i <= 4; i++) P.push(egg([i * 62, -110, 80], basis(0, 0, 0), [17, 13, 14], 4, { ...st, k: 3 }));
    sculpt(c, cv, P, { mats: MATS, lights: LIGHT, amb: AMB, expo: 0.8 });
    const g = c.createLinearGradient(-280, 0, 280, 0); g.addColorStop(0, "#1a2436"); g.addColorStop(0.5, "#0a0d15"); g.addColorStop(1, "#2a2214"); c.globalCompositeOperation = "destination-over"; c.fillStyle = g; c.fillRect(-270, -150, 540, 400);
}
export const sprites = { perch: [720, 480, paintPerch], stone: [860, 1000, paintStone], crouch: [420, 560, paintPose("crouch")], land: [620, 720, paintPose("land")], dive: [760, 420, paintPose("dive")] };
const pic = (S, n) => S.bake(`dk-${n}`, ...sprites[n]), J = {}, joints = (n) => (J[n] ??= POSES[n]().j);

const CLOTH = ["#020306", "#0a0e17", "#232f45", "#5d7699"];
/** Cape that hangs from the shoulders and blows back. a, b = front and back shoulder; h1, h2 = hem ends. */
function hang(c, a, b, h1, h2, t, wind = 1, cols = CLOTH) {
    const ed = [];
    sheet(c, (u, v) => {
        const w = v ** 1.15, x0 = lerp(a[0], b[0], u), y0 = lerp(a[1], b[1], u) - Math.sin(u * Math.PI) * 10, hx = lerp(h1[0], h2[0], u), hy = lerp(h1[1], h2[1], u) - Math.abs(Math.sin(u * Math.PI * 5)) ** 0.7 * -26 - 26;
        const f = Math.sin(u * Math.PI * 10 + v * 1.5 - t * 0.006), q = Math.sin(v * 5 - t * 0.009 + u * 3) * 16 * v * wind, p = [lerp(x0, hx, w) + q + f * 3 * v, lerp(y0, hy, v) + q * 0.5 + Math.sin(v * Math.PI) * -18 * (u), f * 15 * (0.25 + v)];
        if (v === 0 || u === 1) ed.push(p); return p;
    }, { nu: 44, nv: 8, cols, light: [-0.55, -0.35, 0.7] });
    return ed;
}
/** The open cape: a ribbed wing from hand to hand. o = 0 closed .. 1 open. */
function wings(S, o, t) {
    const span = lerp(70, 455, o), flap = Math.sin(t * 0.0045) * 0.06 + Math.sin(t * 0.011) * 0.015, top = [];
    const P = (u, v) => {
        const a = u * 2 - 1, q = Math.abs(a), rib = 5, sc = Math.abs(Math.sin(a * Math.PI * rib)) ** 0.75;
        const y0 = -84 - 78 * Math.sin(Math.min(1, q / 0.58) * Math.PI / 2) * o + (q > 0.58 ? ((q - 0.58) / 0.42) ** 1.7 * 120 * o : 0) - flap * 260 * q * q * o;
        const len = lerp(330, lerp(372, 190, q ** 1.5), o) - sc * lerp(14, 92, o) * (1 - q * 0.3);
        const x = Math.sign(a) * (q ** lerp(1, 0.93, o)) * span * (1 - v * lerp(-0.25, 0.1, o)), f = Math.cos(a * Math.PI * rib * 2);
        const p = [x + Math.sin(v * 4 + a * 9 - t * 0.01) * 4 * v, y0 + len * v + Math.sin(v * 3 - t * 0.012 + a * 4) * 5 * v, f * 11 * (0.15 + v) + q * 60]; if (v === 0) top.push(p); return p;
    };
    sheet(S.ctx, P, { nu: 72, nv: 7, cols: ["#010203", "#05070c", "#10161f", "#2c394e"], light: [-0.45, -0.5, 0.7], gain: 1.15, bias: -0.06 });
    S.both((c) => { c.strokeStyle = GOLD; c.globalAlpha = c === S.g ? 0.35 : 0.8; c.lineWidth = 2.2; c.beginPath(); top.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke(); c.globalAlpha = 1; });
}

/** The cape over the shoulders, in front of the arms: it opens at the neck and shows the chest. */
function mantle(S, o, t, j) {
    for (const q of [-1, 1]) {
        const sh = q < 0 ? j.shL : j.shR, nx = j.neck[0] + q * 13, ny = j.neck[1] - 12, ed = [];
        sheet(S.ctx, (u, v) => {
            const e = u ** 0.8, x0 = lerp(nx, sh[0] + q * 56, e), y0 = lerp(ny, sh[1] + 10, e ** 2.6) - Math.sin(e * Math.PI) * 5;       // neck, over the shoulder
            const sc = Math.abs(Math.sin(u * Math.PI * 2)) ** 0.75, x1 = lerp(nx + q * 46, sh[0] + q * lerp(56, 128, o), u), y1 = sh[1] + lerp(300, 356, Math.sin(u * 2.4)) - sc * 24;
            const p = [lerp(x0, x1, u < 0.02 ? v ** 0.8 : v ** lerp(0.8, 1.25, u)) + Math.sin(v * 4 + u * 5 - t * 0.008) * 4 * v, lerp(y0, y1, v), Math.cos(u * Math.PI * 5) * 9 * (0.2 + v) + Math.sin(u * Math.PI) * 26];
            if (v === 0) ed.push(p); return p;
        }, { nu: 40, nv: 12, cols: ["#010204", "#080b13", "#1b2536", "#56698a"], light: [q < 0 ? -0.5 : 0.4, -0.6, 0.65], gain: 1.1 });
        S.both((c) => { c.strokeStyle = q < 0 ? "#8fb0dc" : GOLD; c.globalAlpha = c === S.g ? 0.2 : 0.7; c.lineWidth = 2; c.beginPath(); ed.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke(); c.globalAlpha = 1; });
    }
}

/* ---- city ---- */
function tower(k, x, base, w, h, col, edge, seed, win) {
    const R = (n) => hash(seed * 17.3 + n), tiers = 2 + Math.floor(R(1) * 3); let y = base, cw = w, left = h;
    const block = (a, b, ww, hh) => { const g = k.createLinearGradient(a, 0, a + ww, 0); g.addColorStop(0, edge); g.addColorStop(0.1, col); g.addColorStop(0.75, col); g.addColorStop(1, "#05070c"); k.fillStyle = g; k.fillRect(a, b, ww, hh + 2); };
    for (let i = 0; i < tiers; i++) {
        const hh = i === tiers - 1 ? left : left * (0.45 + R(i + 3) * 0.2), a = x - cw / 2; y -= hh; left -= hh; block(a, y, cw, hh);
        const n = Math.max(2, Math.round(cw / 17)), st = cw / n;                         // buttress lines and tall windows
        k.fillStyle = "rgba(0,0,0,0.35)"; for (let m = 1; m < n; m++) k.fillRect(a + m * st - 1.5, y + 8, 3, hh);
        for (let m = 0; m < n; m++) for (let r = y + 16; r < y + hh - 8; r += 22) { const v = hash(seed * 7 + m * 13.1 + r * 0.37); if (v > 1 - win) { k.fillStyle = v > 1 - win * 0.18 ? "#bfe3ff" : v > 1 - win * 0.6 ? "#ffc56b" : "#b9702c"; k.globalAlpha = 0.5 + hash(v * 99) * 0.5; k.fillRect(a + m * st + st * 0.3, r, st * 0.4, 12); k.globalAlpha = 1; } }
        k.fillStyle = edge; k.fillRect(a - 4, y - 4, cw + 8, 5);
        for (const q of [0, 1]) { const px = a + q * cw; k.fillStyle = col; k.beginPath(); k.moveTo(px - 7, y); k.lineTo(px, y - 34 - R(i) * 20); k.lineTo(px + 7, y); k.fill(); }        // corner spires
        cw *= 0.58 + R(i + 8) * 0.2;
    }
    const g = k.createLinearGradient(x - cw / 2, 0, x + cw / 2, 0); g.addColorStop(0, edge); g.addColorStop(0.3, col); k.fillStyle = g;
    const s = 60 + R(20) * 120; k.beginPath(); k.moveTo(x - cw * 0.6, y); k.quadraticCurveTo(x - 4, y - s * 0.35, x, y - s); k.quadraticCurveTo(x + 4, y - s * 0.35, x + cw * 0.6, y); k.fill();
    k.strokeStyle = col; k.lineWidth = 3; k.beginPath(); k.moveTo(x, y - s + 10); k.lineTo(x, y - s - 46); k.stroke();
    if (R(30) > 0.5) { k.fillStyle = "#ff3b30"; k.beginPath(); k.arc(x, y - s - 46, 3.5, 0, 7); k.fill(); }
}
const SIG = [330, -165];
function world(S, cam, t, lit, hole) {
    const { ctx, g } = S, hw = S.hw;
    S.cam(cam, 0.25, (c) => {
        const W = S.w + 760, b = S.bake("dk-sky", W, 1200, (q, cv) => {
            const img = q.createImageData(cv.width, cv.height), D = img.data, sx = 1 / cv.height;
            for (let y = 0, i = 0; y < cv.height; y++) for (let x = 0; x < cv.width; x++, i += 4) {
                const u = x * sx * 3.4, v = y * sx * 5.6, w1 = fbm(u * 0.8, v * 0.8, 3, 3), n = fbm(u + w1 * 1.6, v + w1 * 1.2, 8, 5), n2 = fbm(u + w1 * 1.6 - 0.14, v + w1 * 1.2 - 0.2, 8, 5), l = clamp(0.36 + (n - n2) * 3.4 + (n - 0.5) * 1.3), h = y / cv.height;
                const wx = (x / cv.width - 0.5) * W - SIG[0], wy = (h - 0.5) * 1200 - SIG[1], s = Math.exp(-(wx * wx / 2.2 + wy * wy) / 62000), wm = smooth(0.45, 1, h) * 0.8;
                D[i] = 10 + l * 48 + s * l * 165 + wm * (28 + l * 52); D[i + 1] = 15 + l * 58 + s * l * 118 + wm * (15 + l * 26); D[i + 2] = 26 + l * 78 + s * l * 40 + wm * 6; D[i + 3] = 255;
            }
            q.putImageData(img, 0, 0);
        }, 0.32);
        c.drawImage(b, SIG[0] * 0.5 - W / 2, -600, W, 1200);
    });
    // the signal: light on the clouds with the mark cut out of it
    S.cam(cam, 0.25, (c, gl) => {
        const b = S.bake("dk-signal", 760, 520, (q, cv) => {
            const gr = q.createRadialGradient(0, 0, 40, 0, 0, 300); for (const [a, v] of [[0, 1], [0.8, 0.9], [0.9, 0.62], [1, 0]]) gr.addColorStop(a, `rgba(255,232,160,${v})`);
            q.save(); q.scale(1, 0.68); q.fillStyle = gr; q.beginPath(); q.arc(0, 0, 310, 0, TAU); q.fill(); q.restore();
            const im = q.getImageData(0, 0, cv.width, cv.height), D = im.data; for (let i = 0, p = 0; i < D.length; i += 4, p++) if (D[i + 3]) { const x = (p % cv.width) / cv.height, y = Math.floor(p / cv.width) / cv.height, n = fbm(x * 5 + fbm(x * 4, y * 4, 2, 3), y * 8, 8, 5); D[i + 3] *= clamp(0.42 + (n - 0.28) * 1.5); D[i + 2] *= 0.6 + n * 0.5; }
            q.putImageData(im, 0, 0);
        });
        const fl = 1 + Math.sin(t * 0.005) * 0.03;
        c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, ...SIG, 620, "#8a6a2a", 0.6 * fl, 430); c.globalAlpha = 0.92 * fl; put(c, b, 760, 520, ...SIG); c.restore();
        gl.globalAlpha = 0.3 * fl; put(gl, b, 760, 520, ...SIG); gl.globalAlpha = 1;
        if (hole > 0) { c.save(); c.translate(...SIG); c.globalAlpha = hole * 0.94; c.fillStyle = "#12131a"; bat(c, 236); c.restore(); }
    });
    if (lit > 0.01) S.cam(cam, 0.25, (c, gl) => {                                              // one lightning strike behind the towers
        c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, SIG[0] - 420, -200, 900, "#9fc4ff", lit * 0.8); c.restore();
        for (const [a, b, n, w] of [[[SIG[0] - 470, -560], [SIG[0] - 560, 300], 3, 5], [[SIG[0] - 505, -190], [SIG[0] - 760, 160], 9, 2.5], [[SIG[0] + 540, -560], [SIG[0] + 600, 240], 5, 3.6]]) { const p = boltPts(a, b, n); S.beam((q) => p.forEach((v, i) => (i ? q.lineTo(...v) : q.moveTo(...v))), "#a9ccff", w, clamp(lit * 1.3)); }
    });
    for (const [key, par, n, w, h, col, edge, win, fog, fa] of [["dk-a", 0.34, 24, 92, 330, "#1b2436", "#3a4a66", 0.3, "#4a4438", 0.62], ["dk-b", 0.5, 17, 130, 400, "#111827", "#2e3d58", 0.34, "#2c2a2c", 0.55], ["dk-c", 0.72, 12, 190, 400, "#080c15", "#23304a", 0.26, "#120f12", 0.4]]) {
        const W = S.w + 1320 * par + 120;
        S.cam(cam, par, (c) => {
            const b = S.bake(key, W, 1000, (k) => { for (let i = 0; i < n * 1.3; i++) { const r = hash(i * 3.1 + par * 90); tower(k, -W / 2 + (i + 0.5 + (r - 0.5) * 0.5) * (W / (n * 1.3)), 560, w * (0.7 + hash(i + par * 50) * 0.6), h * (0.55 + r * 0.95) + 150, col, edge, i + par * 100, win); } }, key === "dk-c" ? 1 : 0.8);
            c.drawImage(b, (1320 * par) / 2 - W / 2, -500 + (key === "dk-c" ? 130 : 20), W, 1000);
        });
        const h0 = ctx.createLinearGradient(0, -80, 0, 480); h0.addColorStop(0, rgba(fog, 0)); h0.addColorStop(1, rgba(fog, fa)); ctx.fillStyle = h0; ctx.fillRect(-hw, -80, S.w, 600);
        if (key === "dk-b") S.cam(cam, 0.25, (c) => {                                             // search beam rising from a far roof
            const x = SIG[0] + 330, y = SIG[1] + 560; c.save(); c.globalCompositeOperation = "lighter";
            const bm = S.bake("dk-beam", 1100, 1000, (q) => {
                const X = 330, Y = 560; q.filter = `blur(${Math.max(2, Math.round(9 * S.k * 0.5))}px)`;
                for (const [m, al] of [[1, 0.2], [0.8, 0.22], [0.5, 0.2]]) { const gr = q.createLinearGradient(X, Y, 0, 0); gr.addColorStop(0, `rgba(255,236,185,${al * 2.2})`); gr.addColorStop(0.45, `rgba(255,226,160,${al * 0.75})`); gr.addColorStop(1, `rgba(255,215,130,${al * 0.1})`); q.fillStyle = gr; q.beginPath(); q.moveTo(X - 9, Y); q.lineTo(-256 * m, -70 * m); q.lineTo(256 * m, 78 * m); q.lineTo(X + 9, Y); q.fill(); }
            }, 0.5);
            put(c, bm, 1100, 1000, ...SIG);
            S.puff(c, x, y - 6, 120, "#fff0c0", 0.9); c.restore();
        });
    }
    if (lit > 0.01) { ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = rgba("#6f8fc8", lit * 0.16); ctx.fillRect(-hw, -500, S.w, 1000); ctx.restore(); }
}
function rain(S, rt, n, len, sp, w, a, seed, slow) {
    const { ctx } = S, dx = -0.2; ctx.strokeStyle = rgba("#c9dcff", a); ctx.lineWidth = w; ctx.lineCap = "butt"; ctx.beginPath();
    const L = len * lerp(1, 0.3, slow);
    for (let i = 0; i < n; i++) { const v = sp * (0.8 + hash(i + seed) * 0.4), y = ((hash(i * 1.7 + seed) * 1200 + rt * v) % 1200) - 600, x = ((hash(i * 2.9 + seed) * (S.w + 300) + (y + 600) * dx + rt * 0.02 + S.w) % (S.w + 300)) - S.hw - 100; ctx.moveTo(x, y); ctx.lineTo(x + L * dx, y + L); }
    ctx.stroke(); ctx.lineCap = "round";
}

const title = (S) => titlePic(S, "dk-title", { size: 124, track: 1.75, w: 25, max: 0.78, deep: [0, 13, 13], side: ["#3a2a0c", "#060506"], edge: [[0, "#fff0b4"], [0.3, "#d79a26"], [0.55, "#6b4410"], [0.75, "#ffd56a"], [1, "#8a5a14"]], edgeW: 5.5, face: [[0, "#4d535e"], [0.42, "#15181f"], [0.5, "#05060a"], [1, "#262b35"]], wear: 0.3 });
const CAM0 = { x: 0, y: 0, zoom: 1, roll: 0, shake: 0 };
const B = baker([(S) => world(S, CAM0, 0, 0, 1), (S) => pic(S, "stone"), (S) => pic(S, "crouch"), (S) => pic(S, "dive"), (S) => pic(S, "land"), (S) => pic(S, "perch"), title, () => ["crouch", "land"].forEach(joints)]);

export default {
    id: "film-dark-knight", dur: 3900, hit: HIT, hold: 70, prepare: B.prepare,
    draw(S, t) {
        B.ready(S);
        const { ctx, hw } = S, after = t - HIT, jump = 900;
        const pan = keys(t, [[0, -60], [jump, 0, ease.inOut], [1500, 620, ease.in2], [HIT - 40, 1320, ease.out2], [3900, 1320]]);
        const cam = { x: pan, y: keys(t, [[0, 20], [jump, 0], [1480, 130], [HIT, -10, ease.out2], [3900, -30]]), zoom: keys(t, [[0, 1], [jump, 1.09], [1500, 1.02], [HIT, 1.12], [3900, 1.02]]), roll: keys(t, [[0, 0], [jump, 0.01], [1450, 0.07], [HIT, 0], [3900, 0]]), shake: after >= 0 ? 12 * Math.exp(-after / 120) : 0 };
        const lit = after > -50 ? Math.exp(-Math.max(0, after) / 210) * clamp((after + 50) / 40) : 0;
        world(S, cam, t, lit, 1 - seg(t, HIT - 160, HIT));
        S.bloom(0.8);                                                // the glow of the sky stays behind the figures
        const slow = seg(t, HIT, HIT + 160), rt = t < HIT ? t : HIT + after * 0.22;
        rain(S, rt, 150, 46, 1.5, 1.1, 0.2, 3, slow);
        // dive across the roofs
        if (t > jump + 90 && t < HIT - 10) {
            const p = keys(t, [[jump + 90, [-330, -190]], [jump + 300, [-70, -215], ease.out2], [1500, [215, 130], ease.in2], [1660, [190, 330], ease.out2], [HIT, [0, -20], ease.inOut]]), q = keys(t, [[jump + 90, -0.5], [jump + 280, 0.05], [1480, 1.05], [1680, 0.2], [HIT - 60, -1.45]]), sc = keys(t, [[jump + 90, 1.25], [1500, 1.12], [HIT, 0.84]]);
            for (const gh of [2, 1, 0]) { ctx.save(); ctx.globalAlpha = gh ? 0.16 / gh : 1; ctx.translate(p[0] - Math.cos(q) * gh * 26, p[1] - Math.sin(q) * gh * 26); ctx.rotate(q); ctx.scale(sc, sc); if (!gh) put(ctx, pic(S, "dive"), 760, 420); hang(ctx, [112, 0], [96, -50], [-250, 60], [-330, -110], t * 2.4, 1.5); ctx.restore(); }
        }
        // the ledge, close to us
        if (pan < 1100) S.cam({ ...cam, x: pan * 1.35 }, 1, (c) => {
            const o = [-hw + 350, 78], cr = t > jump - 190 ? keys(t, [[jump - 190, 0], [jump - 40, 22], [jump + 90, -70, ease.in2]]) : Math.sin(t * 0.003) * 2;
            put(c, pic(S, "stone"), 860, 1000, ...o);
            const a = 1 - seg(t, jump + 60, jump + 120);
            if (a > 0) {
                const j = joints("crouch"), q = t > jump ? (t - jump) * 0.5 : 0, X = o[0] - 60 + q, Y = o[1] - 76 + cr; c.save(); c.globalAlpha = a; c.translate(X, Y); c.scale(1.28, 1.28);
                put(c, pic(S, "crouch"), 420, 560);
                const s0 = j.c(16, 172, 16), s1 = [j.shL[0] - 26, j.shL[1] - 6]; hang(c, [s0[0] + 2, s0[1] + 6], s1, [s0[0] - 92, s0[1] + 292], [s1[0] - 260, s1[1] + 200 + Math.sin(t * 0.004) * 16], t, 1.2);
                c.restore();
            }
            c.fillStyle = "rgba(200,220,255,0.35)"; for (let i = 0; i < 26; i++) { const k = (t * 0.005 + hash(i)) % 1, x = o[0] - 400 + hash(i + 4) * 460, y = o[1] + 362 + hash(i + 8) * 30; c.globalAlpha = (1 - k) * 0.8; c.beginPath(); c.ellipse(x, y - k * 12, 2 + k * 9, 1 + k * 2, 0, 0, 7); c.fill(); } c.globalAlpha = 1;
        });
        // the cape snaps open in front of the light
        if (t >= HIT - 90) {
            const o = ease.outBack(seg(t, HIT - 60, HIT + 170)), sc = keys(t, [[HIT - 90, 0.8], [HIT + 200, 1.0, ease.out3], [3900, 1.06, (k) => k]]), y = keys(t, [[HIT - 90, 40], [HIT + 160, -96, ease.out3], [3900, -112]]) + Math.sin(after * 0.0022) * 7;
            for (const c of [ctx, S.g]) { c.save(); c.globalAlpha = seg(t, HIT - 90, HIT - 30); c.translate(0, y); c.rotate(Math.sin(after * 0.0016) * 0.025); c.scale(sc, sc); }
            const j = joints("land"); S.both((c) => { c.save(); c.translate(0, 0); }); wings(S, clamp(o, 0, 1.15), t); S.both((c) => c.restore());
            put(ctx, pic(S, "perch"), 720, 480, 0, 428 + 260 * (1 - seg(t, HIT - 90, HIT + 60, ease.out3)));
            put(ctx, pic(S, "land"), 620, 720); mantle(S, clamp(o, 0, 1.1), t, j);
            const h = j.h; S.both((c) => { for (const q of [-1, 1]) S.puff(c, ...h(q * 8.5, 3, 24).slice(0, 2), 9, "#eaf3ff", 0.75, 5); });
            ctx.restore(); S.g.restore();
        }
        rain(S, rt, 110, 90, 2.3, 1.9, 0.26, 40, slow); rain(S, rt, 34, 170, 3.4, 3.4, 0.13, 90, slow);
        S.bloom(0.75);
        const k = seg(t, 2330, 2480, ease.in3);
        if (k > 0) {
            const hitT = t - 2480, z = lerp(1.9, 1, k) + (hitT > 0 ? 0.035 * Math.exp(-hitT / 90) * Math.cos(hitT / 22) : 0);
            const b = title(S);
            ctx.save(); ctx.globalAlpha = k; const sh = ctx.createLinearGradient(0, 180, 0, 500); sh.addColorStop(0, "rgba(3,4,8,0)"); sh.addColorStop(0.6, "rgba(3,4,8,0.72)"); sh.addColorStop(1, "rgba(3,4,8,0.85)"); ctx.fillStyle = sh; ctx.fillRect(-hw, 180, S.w, 320);
            ctx.translate(0, 345); ctx.scale(z, z); put(ctx, b, S.w * 0.96, 124 * 2.6); ctx.restore();
            S.sparks({ t0: 2480, n: 46, x: 0, y: 392, speed: [200, 1300], dir: -Math.PI / 2, spread: 1.45, cols: ["#ffe2a0", GOLD, "#bcd4ff"], seed: 4, w: 2.6, life: [250, 620] });
        }
        S.flash(after >= 0 ? 0.3 * Math.exp(-after / 80) : 0, "#cfe0ff"); S.bars = 0; S.grainA = 0.05;
    },
};
