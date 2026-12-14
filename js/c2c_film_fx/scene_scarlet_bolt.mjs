/** The Flash: a red and gold bolt tears down a wet street, time stops with the rain hanging in the air, then he breaks through. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { at, baker, bar, basis, body, boltPts, cloud, decal, egg, fbm, put, sculpt, smooth, titlePic } from "./hero_kit.mjs";

const SLOW = 760, HIT = 1990, GOLD = "#ffc53a", HOT = "#ff5a1e";
const M = { suit: 0, arm: 0, glove: 0, boot: 1, belt: 1, skin: 2, head: 0, neck: 0 };
const MATS = [{ col: "#a80d16", spec: 0.6, gloss: 24, sheen: 0.3, tex: 0.3, tf: 1.8 }, { col: "#d9971a", spec: 0.9, gloss: 30, sheen: 0.2, tex: 0.15, tf: 1.4 }, { col: "#cf9372", spec: 0.2, gloss: 14 }];
const LOOK = { lights: [{ d: [0.35, -0.6, 0.7], col: "#ffe3c8", i: 1.5 }, { d: [-0.9, -0.15, 0.1], col: "#ffb02e", i: 6, rim: 1.9 }, { d: [0.8, -0.5, 0.05], col: "#8fc4ff", i: 3.4, rim: 2.2 }, { d: [-0.2, 0.9, 0.2], col: "#ff5a2a", i: 1.4, rim: 1.8 }], amb: ["#3d4a6b", "#3a1512"], expo: 1.15 };

const bolt = (c, k = 1) => { c.beginPath(); for (const [x, y] of [[0.3, -1], [-0.52, 0.12], [-0.06, 0.12], [-0.34, 1], [0.56, -0.2], [0.08, -0.2], [0.62, -1]]) c.lineTo(x * k, y * k); c.closePath(); };
const badge = () => decal(160, 160, (c) => { c.translate(80, 80); c.fillStyle = "#d9971a"; c.beginPath(); c.arc(0, 0, 78, 0, TAU); c.fill(); c.fillStyle = "#f6f1e6"; c.beginPath(); c.arc(0, 0, 68, 0, TAU); c.fill(); c.fillStyle = "#a80d16"; c.beginPath(); c.arc(0, 0, 62, 0, TAU); c.fill(); c.fillStyle = "#f6f1e6"; c.beginPath(); c.arc(0, 0, 58, 0, TAU); c.fill(); c.fillStyle = "#e8a317"; c.strokeStyle = "#7a1a08"; c.lineWidth = 4; bolt(c, 74); c.fill(); c.stroke(); });
const eyes = () => decal(150, 110, (c) => { c.translate(75, 55); for (const q of [-1, 1]) { c.save(); c.scale(q, 1); c.fillStyle = "#4b0408"; c.beginPath(); c.moveTo(10, 8); c.quadraticCurveTo(36, -18, 66, -12); c.quadraticCurveTo(60, 20, 34, 22); c.quadraticCurveTo(16, 20, 10, 8); c.fill(); c.fillStyle = "#fff6dc"; c.beginPath(); c.moveTo(17, 8); c.quadraticCurveTo(38, -9, 59, -6); c.quadraticCurveTo(54, 15, 34, 16); c.quadraticCurveTo(22, 15, 17, 8); c.fill(); c.restore(); } c.restore?.(); });
function dress(p, s) {
    const { prims, j } = body(p, M, s, { bulk: 1.02, neck: 1.1, noEars: true, gloveCut: 2, bootCut: 0.36, trunkCut: 9, cuffBoot: true }), h = j.h, H = j.H, G = { tag: "x", k: 2 * s };
    for (const q of [-1, 1]) {                                     // the ear bolts, swept back
        prims.push(egg(h(q * 26, 2, -2), H, [3.5, 8, 8], 1, G), bar(h(q * 28, 4, -2), h(q * 30, 20, -12), 4 * s, 2.6 * s, 1, G), bar(h(q * 29.5, 13, -8), h(q * 31, 32, -30), 3 * s, 0.9 * s, 1, G));
    }
    for (const K of ["L", "R"]) { const e = j["el" + K], w = j["wr" + K], l = (k) => [0, 1, 2].map((n) => lerp(e[n], w[n], k)); prims.push(bar(l(0.66), l(0.72), 13.5 * s, 13 * s, 1, G)); }
    const local = {
        head: { o: j.head, B: H, s, fn: (x, y, z) => (z > 3 && y < -7.5 - Math.abs(x) * 0.1 + (Math.abs(x) < 5 ? 2 : 0) && Math.abs(x) < 18 && y > -42 ? 2 : 0) },
        torso: { o: j.pel, B: j.P, s, fn: (x, y, z, m) => (Math.abs(y - 25 - (Math.abs(((x + 60) / 13) % 2 - 1) - 0.5) * 11) < 4.6 ? 1 : m) },
        pel: { o: j.pel, B: j.P, s, fn: (x, y, z, m) => (Math.abs(y - 25 - (Math.abs(((x + 60) / 13) % 2 - 1) - 0.5) * 11) < 4.6 ? 1 : m) },
    };
    return { prims, j, local, decals: [{ tag: "torso", o: j.c(0, 126, 0), B: j.C, s, w: 44, h: 44, img: badge() }, { tag: "head", o: h(0, 2.5, 0), B: H, s, w: 46, h: 33, img: eyes(), z: 7, glow: 0.5 }] };
}
/** Sprint seen from the front side; f = place in the stride, 0..1. Opposite arm and leg go together. */
function stride(f, yaw = 0.86) {
    const leg = (q, z) => { const a = q * TAU, th = 0.3 + 0.98 * Math.cos(a), w = ((a - 1.62 * Math.PI + 3 * Math.PI) % TAU) - Math.PI, fl = 0.22 + 1.75 * Math.exp((-w * w) / 1.0), sh = th - fl, ft = sh + 1.25; return [[Math.sin(th), Math.cos(th), z + 0.28 * Math.sin(th)], [Math.sin(sh), Math.cos(sh), 0.1], [Math.sin(ft), Math.cos(ft), 0.15]]; };
    const arm = (q, z) => { const a = -0.25 + 1.05 * Math.cos(q * TAU), b = a + 1.62 + 0.25 * Math.cos(q * TAU); return [[Math.sin(a), Math.cos(a), z], [Math.sin(b), Math.cos(b), z * -0.4 + 0.32]]; };
    const tw = Math.cos(f * TAU) * 0.22;
    return dress({ pel: [-30, 8, 0], P: basis(yaw + tw * 0.6, 0.05, 0.18), C: basis(yaw - 0.12 - tw, 0.1, 0.36), H: basis(yaw - 0.28, 0.02, 0.12), legL: leg(f, 0.04), legR: leg(f + 0.5, -0.06), armL: arm(f + 0.5, 0.2), armR: arm(f, -0.16) }, 1);
}
const STRIDE = [0, 0.07, 0.16, 0.33, 0.5, 0.57, 0.66, 0.83], STEPS = 8, HERO = 0.02;      // longer on the open stride, quick through the middle
const paint = (f) => (c, cv) => { const d = stride(f); sculpt(c, cv, d.prims, { mats: MATS, local: d.local, decals: d.decals, ...LOOK }); };
export const sprites = { hero: [640, 660, paint(HERO)], r2: [640, 660, paint(2 / 8)], r5: [640, 660, paint(5 / 8)] };
const hero = (S) => S.bake("fl-hero", 640, 660, paint(HERO), 1.15), run = (S, i) => S.bake(`fl-run${i}`, 640, 660, paint(STRIDE[i]), 0.74);

/** Electric lines. morph = slow change between two shapes; col = halo. */
function arc(S, a, b, seed, w, al, rough = 0.2, col = "#ffab1f", morph = 0) {
    const p = boltPts(a, b, seed, rough, 5), q = morph ? boltPts(a, b, seed + 1, rough, 5) : p;
    S.beam((c) => p.forEach((v, i) => { const x = lerp(v[0], q[i][0], morph), y = lerp(v[1], q[i][1], morph); if (i) c.lineTo(x, y); else c.moveTo(x, y); }), col, w, al, "#fff6d6");
}

/* ---- places ---- */
const VP = [0, -70];
/** The street, looking down its length: lit fronts on both sides, rain-black road with their reflection. */
const street = (S) => S.bake("fl-street", S.w + 200, 1100, (c, cv) => {
    const W = S.w + 200, hw = W / 2, g = c.createLinearGradient(0, -550, 0, VP[1]); g.addColorStop(0, "#070a18"); g.addColorStop(0.7, "#1a1f40"); g.addColorStop(1, "#5a3350"); c.fillStyle = g; c.fillRect(-hw, -550, W, 1100);
    const P = (x, y, z) => [VP[0] + x / z, VP[1] + y / z];       // z: 1 = at the lens, big = far
    for (let i = 9; i >= 0; i--) for (const q of [-1, 1]) {       // blocks from far to near
        const z0 = 0.62 * 1.42 ** i, z1 = z0 * 1.4, h = 620 + hash(i * 3 + q) * 620, X = q * 620, f = clamp(i / 9), base = [22 + f * 50, 24 + f * 34, 48 + f * 46];
        const A = P(X, 330, z0), B = P(X, 330, z1), C = P(X, -h, z1), D = P(X, -h, z0); c.fillStyle = `rgb(${base.map(Math.round).join()})`; c.beginPath(); for (const v of [A, B, C, D]) c.lineTo(...v); c.fill();
        const end = P(q * 1500, -h, z1), eb = P(q * 1500, 330, z1); if (i < 9) { c.fillStyle = `rgb(${base.map((v) => Math.round(v * 0.6)).join()})`; }
        for (let a = 0; a < 7; a++) for (let b = 0; b < 12; b++) { const v = hash(i * 91 + a * 13 + b * 7 + q * 5), za = lerp(z0, z1, (a + 0.2) / 7), zb = lerp(z0, z1, (a + 0.75) / 7), y = 190 - b * 92; if (y < -h + 60 || v < 0.45) continue; c.fillStyle = v > 0.92 ? "#9fe0ff" : v > 0.7 ? "#ffcf86" : "#c27a3c"; c.globalAlpha = (0.35 + hash(v * 77) * 0.65) * (0.75 + f * 0.2); c.beginPath(); for (const n of [P(X, y, za), P(X, y, zb), P(X, y - 54, zb), P(X, y - 54, za)]) c.lineTo(...n); c.fill(); }
        c.globalAlpha = 1; const col = ["#ff3d6e", "#33d6ff", "#ffb52e", "#b26bff", "#3dffa8"][(i * 2 + (q > 0 ? 1 : 0)) % 5], sx = q * 540;       // shop light and a sign over the pavement
        c.fillStyle = "#ffdf9f"; c.globalAlpha = 0.85; c.beginPath(); for (const n of [P(X, 312, z0 * 1.04), P(X, 312, z1 * 0.97), P(X, 232, z1 * 0.97), P(X, 232, z0 * 1.04)]) c.lineTo(...n); c.fill(); c.globalAlpha = 1;
        const z = z0 * 1.15, s0 = P(sx, -40, z), s1 = P(q * 618, 130, z); c.save(); c.shadowColor = col; c.shadowBlur = 30; c.fillStyle = "#0a0c18"; c.strokeStyle = col; c.lineWidth = 7 / z; c.beginPath(); c.rect(Math.min(s0[0], s1[0]), s0[1], Math.abs(s1[0] - s0[0]), s1[1] - s0[1]); c.fill(); c.stroke(); c.fillStyle = col; for (let m = 0; m < 3; m++) c.fillRect(Math.min(s0[0], s1[0]) + 16 / z, s0[1] + (24 + m * 48) / z, (30 + hash(i + m) * 20) / z, 22 / z); c.restore();
        const l0 = P(q * 430, 330, z0 * 1.2), l1 = P(q * 430, -60, z0 * 1.2), l2 = P(q * 330, -84, z0 * 1.2); c.strokeStyle = "#070912"; c.lineWidth = 13 / z0; c.beginPath(); c.moveTo(...l0); c.lineTo(...l1); c.quadraticCurveTo(l1[0], l2[1], ...l2); c.stroke();
        const r = 130 / z0, gr = c.createRadialGradient(...l2, 0, ...l2, r); const ga = 0.9 / (1 + i * 0.8); gr.addColorStop(0, `rgba(255,240,205,${0.5 + ga * 0.5})`); gr.addColorStop(0.1, `rgba(255,205,130,${ga * 0.5})`); gr.addColorStop(0.4, `rgba(255,180,100,${ga * 0.13})`); gr.addColorStop(1, "rgba(255,170,90,0)"); c.globalCompositeOperation = "lighter"; c.fillStyle = gr; c.fillRect(l2[0] - r, l2[1] - r, r * 2, r * 2); c.globalCompositeOperation = "source-over";
    }
    const y0 = VP[1] + 18, py = Math.round((y0 + 550) * S.k), rest = cv.height - py, t = document.createElement("canvas"); t.width = cv.width >> 2; t.height = cv.height >> 2; t.getContext("2d").drawImage(cv, 0, 0, t.width, t.height);
    const rd = c.createLinearGradient(0, y0, 0, 550); rd.addColorStop(0, "#2d2236"); rd.addColorStop(0.3, "#0f1120"); rd.addColorStop(1, "#05060c"); c.fillStyle = rd; c.beginPath(); for (const n of [P(-480, 330, 22), P(480, 330, 22), P(480, 330, 0.5), P(-480, 330, 0.5)]) c.lineTo(...n); c.fill();
    c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.beginPath(); for (const n of [P(-480, 330, 30), P(480, 330, 30), P(480, 330, 0.45), P(-480, 330, 0.45)]) c.lineTo((n[0] + hw) * S.k, (n[1] + 550) * S.k); c.clip(); c.globalAlpha = 0.085; c.globalCompositeOperation = "lighter";
    for (let i = 0; i < 9; i++) { c.save(); c.translate((hash(i) - 0.5) * 16 * S.k, py + i * 5 * S.k); c.scale(1, -1.5); c.drawImage(t, 0, 0, t.width, py >> 2, 0, -py, cv.width, py); c.restore(); } c.restore(); t.width = 1;
    c.save(); c.strokeStyle = "rgba(255,235,190,0.55)"; for (let i = 0; i < 12; i++) { const z = 0.7 * 1.32 ** i, a = P(-9, 330, z), b = P(9, 330, z), d = P(9, 330, z * 1.15), e = P(-9, 330, z * 1.15); c.fillStyle = "rgba(255,225,170,0.4)"; c.beginPath(); for (const n of [a, b, d, e]) c.lineTo(...n); c.fill(); } c.restore();
});
/** The same street from the side, out of focus: light discs, wet ground. */
const blurCity = (S) => S.bake("fl-blur", S.w + 600, 1100, (c) => {
    const W = S.w + 600, hw = W / 2, g = c.createLinearGradient(0, -550, 0, 260); g.addColorStop(0, "#060814"); g.addColorStop(0.6, "#141a38"); g.addColorStop(1, "#3a2340"); c.fillStyle = g; c.fillRect(-hw, -550, W, 1100);
    c.save(); c.filter = `blur(${Math.max(1, Math.round(7 * S.k * 0.6))}px)`;
    for (let i = 0; i < 12; i++) { const x = -hw + (i * W) / 12, w = W / 12 + 10, h = 380 + hash(i) * 420; c.fillStyle = ["#171c38", "#20203e", "#121630"][i % 3]; c.fillRect(x, 250 - h, w - 16, h); for (let a = 0; a < 4; a++) for (let b = 0; b < 9; b++) { const v = hash(i * 17 + a * 5 + b * 3); if (v < 0.5 || 170 - b * 74 < 270 - h) continue; c.globalAlpha = 0.3 + v * 0.4; c.fillStyle = v > 0.9 ? "#8fdcff" : "#e89b4c"; c.fillRect(x + 16 + (a * (w - 30)) / 4, 130 - b * 74, (w - 60) / 5, 40); } c.globalAlpha = 0.95; c.fillStyle = ["#ffcf86", "#ff5a7e", "#4fd8ff", "#ffb347"][i % 4]; c.fillRect(x + 14, 176, w - 46, 62); c.globalAlpha = 1; }
    c.restore(); c.globalCompositeOperation = "lighter";
    for (let i = 0; i < 70; i++) { const x = (hash(i) - 0.5) * W, y = -330 + hash(i + 40) * 560, r = 14 + hash(i + 80) ** 2 * 46, col = ["255,180,90", "255,90,110", "90,200,255", "255,225,170", "190,120,255"][i % 5], gr = c.createRadialGradient(x, y, 0, x, y, r); gr.addColorStop(0, `rgba(${col},0.3)`); gr.addColorStop(0.82, `rgba(${col},0.36)`); gr.addColorStop(0.93, `rgba(${col},0.5)`); gr.addColorStop(1, `rgba(${col},0)`); c.fillStyle = gr; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }
    c.globalCompositeOperation = "source-over"; const rd = c.createLinearGradient(0, 245, 0, 550); rd.addColorStop(0, "#2a1d33"); rd.addColorStop(0.25, "#12131f"); rd.addColorStop(1, "#06070d"); c.fillStyle = rd; c.fillRect(-hw, 245, W, 310); c.globalCompositeOperation = "lighter"; c.filter = `blur(${Math.max(1, Math.round(5 * S.k * 0.6))}px)`;
    for (let i = 0; i < 64; i++) { const x = (hash(i * 1.3) - 0.5) * W, col = ["255,170,80", "255,80,100", "80,190,255", "255,215,150"][i % 4], w = 16 + hash(i + 5) * 46, gr = c.createLinearGradient(0, 250, 0, 520); gr.addColorStop(0, `rgba(${col},0.42)`); gr.addColorStop(1, `rgba(${col},0)`); c.fillStyle = gr; for (let m = 0; m < 10; m++) { const y = 250 + m * 27, d = (hash(i * 7 + m) - 0.5) * 26, q = w * (1 - m * 0.05) * (0.6 + hash(i + m * 3) * 0.7); c.beginPath(); c.ellipse(x + d, y + 8, q, 8 + m * 0.7, 0, 0, 7); c.fill(); } }
}, 0.6);
/** One water drop: a tiny lens with the street upside down in it. */
const drop = (S, warm) => S.bake(`fl-drop${warm}`, 80, 104, (c) => {
    const p = () => { c.beginPath(); c.moveTo(0, -46); c.bezierCurveTo(13, -28, 29, -12, 29, 13); c.bezierCurveTo(29, 35, 14, 46, 0, 46); c.bezierCurveTo(-14, 46, -29, 35, -29, 13); c.bezierCurveTo(-29, -12, -13, -28, 0, -46); c.closePath(); };
    const g = c.createLinearGradient(0, -46, 0, 46); g.addColorStop(0, "rgba(190,215,255,0.35)"); g.addColorStop(0.35, "rgba(20,26,54,0.72)"); g.addColorStop(0.6, warm ? "rgba(190,60,20,0.75)" : "rgba(50,70,130,0.6)"); g.addColorStop(1, warm ? "rgba(255,215,120,0.95)" : "rgba(200,228,255,0.9)"); c.fillStyle = g; p(); c.fill();
    c.save(); p(); c.clip(); c.filter = "blur(2px)"; c.strokeStyle = warm ? "rgba(255,190,70,0.95)" : "rgba(210,232,255,0.8)"; c.lineWidth = 6; p(); c.stroke(); c.restore();
    c.fillStyle = "rgba(255,255,255,0.95)"; c.beginPath(); c.ellipse(-11, -2, 5, 10, 0.3, 0, 7); c.fill(); c.beginPath(); c.arc(12, 28, 3.4, 0, 7); c.fill();
}, 1.2);
const swirl = (S) => S.bake("fl-swirl", 1400, 1000, (q, cv) => {
    const im = q.createImageData(cv.width, cv.height), D = im.data; for (let y = 0, i = 0; y < cv.height; y++) for (let x = 0; x < cv.width; x++, i += 4) { const u = x / cv.width, v = y / cv.height - 0.5, n = fbm(u * 2.2 + 3, v * 13 + fbm(u * 3, v * 5 + 9, 4, 3) * 2.4, 9, 5), m = fbm(u * 1.6, v * 24 + 5, 21, 4), l = smooth(0.4, 0.78, n) * Math.exp(-v * v * 7), k = smooth(0.58, 0.8, m) * Math.exp(-v * v * 9); D[i] = 34 + l * 215 + k * 190; D[i + 1] = 5 + l * l * 110 + k * 135; D[i + 2] = 14 + l * 22 + k * 40; D[i + 3] = 255; }
    q.putImageData(im, 0, 0);
}, 0.3);
const title = (S) => titlePic(S, "fl-title", { size: 126, track: 1.6, w: 27, max: 0.78, slant: 0.3, deep: [-16, 12, 18], side: ["#8c0a10", "#22030a"], edge: [[0, "#ffffff"], [0.5, "#ffd24a"], [1, "#e2571a"]], edgeW: 5, gap: ["#3a0408", 1.5], face: [[0, "#fff4c0"], [0.42, "#ffc42e"], [0.54, "#ef7d12"], [1, "#ffd65a"]] });
const B = baker([street, blurCity, swirl, (S) => drop(S, 0), (S) => drop(S, 1), hero, ...Array.from({ length: STEPS }, (_, i) => (S) => run(S, i)), title]);

/** Shot one: far light, then it is past us. */
function chase(S, t) {
    const { ctx } = S, k = seg(t, 60, SLOW - 30), z = (q) => 0.34 + 9 * (1 - q) ** 2.6, X = (q) => Math.sin(q * 13) * 250 * (1 - q * 0.35) + q ** 6 * 420, cam = { x: 0, y: 0, zoom: 1 + t * 0.00007 + k ** 4 * 0.1, shake: 2 + 16 * k ** 5 };
    const pt = (q, h = 60) => { const d = z(q); return [VP[0] + X(q) / d, VP[1] + h / d]; }, me = pt(k);
    S.cam(cam, 1, (c, g) => {
        put(c, street(S), S.w + 200, 1100);
        c.save(); c.globalCompositeOperation = "lighter"; const gl = clamp(k * 1.3) ** 2; S.puff(c, me[0], me[1], 160 + 900 * gl, HOT, 0.85); S.puff(c, me[0], me[1] + 260 / z(k), 120 + 560 * gl, GOLD, 0.6, 40 + 120 * gl); c.restore();
        if (k <= 0) return;
        for (const [h, w, col, s] of [[60, 34, "#ff2a12", 0], [-30, 15, "#ff8a1f", 5], [150, 15, "#ffc53a", 9], [220, 11, "#ff5a1e", 14], [20, 9, "#fff0b0", 21]]) {        // trail: ribbons of light, bright near him
            const n = 9, from = Math.max(0, k - 0.34), sd = Math.floor(t / 240); let prev = null;
            for (let i = 0; i <= n; i++) {
                const q = lerp(from, k, i / n), d = z(q), o = [VP[0] + (X(q) + Math.sin(i * 1.9 + s) * 46) / d, VP[1] + (h + Math.sin(i * 2.3 + s * 2) * 34) / d];
                if (prev) { const p = boltPts(prev, o, sd * 3 + s * 17 + i, 0.17, 3), al = (i / n) ** 1.3, lw = Math.min(13, w / d ** 0.6 * 0.42), path = (q2) => { q2.beginPath(); p.forEach((v, m) => (m ? q2.lineTo(...v) : q2.moveTo(...v))); q2.stroke(); }; c.save(); c.globalCompositeOperation = "lighter"; g.globalAlpha = al * 0.7; g.strokeStyle = col; g.lineWidth = lw * 2.4; path(g); c.globalAlpha = al; c.strokeStyle = col; c.lineWidth = lw; path(c); c.strokeStyle = "#fff1c8"; c.lineWidth = lw * 0.36; path(c); c.restore(); }
                prev = o;
            }
        }
        c.globalAlpha = g.globalAlpha = 1; const s = Math.min(2.2, 0.62 / z(k)), dir = Math.cos(k * 13) >= 0 ? 1 : -1, b = run(S, Math.floor(t / 42) % STEPS);
        for (let i = 3; i >= 0; i--) { const q = pt(Math.max(0, k - i * 0.013)); c.save(); c.globalAlpha = i ? 0.3 : 1; c.translate(...q); c.scale(s * dir, s); put(c, b, 640, 660); c.restore(); }
    });
    ctx.strokeStyle = "rgba(190,210,255,0.3)"; ctx.lineWidth = 1.6; ctx.beginPath(); for (let i = 0; i < 170; i++) { const y = ((hash(i) * 1300 + t * 1.9) % 1300) - 650, x = (hash(i + 7) - 0.5) * S.w * 1.1; ctx.moveTo(x, y); ctx.lineTo(x - 6, y + 46); } ctx.stroke();
}
/** Shot two: he hangs in mid stride and the rain waits. */
function still(S, t, af) {
    const { ctx } = S, e = t - SLOW, k = e / (HIT - SLOW), cam = { x: lerp(-70, 60, k), y: lerp(18, -14, k), zoom: 1.02 + k * 0.1, roll: lerp(-0.025, 0.012, k) };
    S.cam(cam, 0.45, (c) => put(c, blurCity(S), S.w + 600, 1100));
    const X = lerp(-90, 30, k), Y = -22 + Math.sin(k * 2.6) * -18, mor = (e / 420) % 1, sd = Math.floor(e / 420) * 2, char = seg(t, HIT - 260, HIT, ease.in2);
    S.cam(cam, 0.7, (c, g) => {                                    // road light under him
        c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, X - 60, 350, 620, HOT, 0.7, 70); S.puff(c, X - 20, 352, 330, GOLD, 0.6, 28); S.puff(c, X - 260, 10, 640, "#ff3a14", 0.42 + char * 0.3, 420); c.restore();
        c.save(); c.globalAlpha = 0.2; c.translate(X, 690); c.scale(1, -0.9); put(c, hero(S), 640, 660); c.restore();
    });
    const dr = (n, par, sMin, sVar, seed, al) => S.cam(cam, par, (c) => { for (let i = 0; i < n; i++) { let x = (hash(i * 3.3 + seed) - 0.5) * S.w * 1.2, y = (hash(i * 5.1 + seed) - 0.5) * 1060 + e * 0.022; const dx = x - X, dy = y - Y, d = Math.hypot(dx, dy * 1.1); if (d < 250) { const q = (250 - d) / 250; x += (dx / d) * 120 * q; y += (dy / d) * 70 * q; } const near = clamp(1 - d / 560), s = sMin + hash(i + seed) ** 2 * sVar, pull = char * (dx > 0 ? -1 : 1) * 18; c.globalAlpha = al; c.save(); c.translate(x + pull, y); c.rotate((dx < 0 ? 0.9 : -0.25) * near * clamp(1 - Math.abs(dy) / 400)); c.scale(s, s * (1 + near * 0.35)); c.drawImage(drop(S, near > 0.3 ? 1 : 0), -40, -52, 80, 104); c.restore(); } c.globalAlpha = 1; });
    dr(130, 0.75, 0.07, 0.16, 3, 0.8);
    S.cam(cam, 1, (c, g) => {
        for (let i = 0; i < 6; i++) { const y0 = Y - 170 + i * 66, r = 420 + hash(i + 3) * 520; arc(S, [X - 50 - hash(i) * 40, y0], [X - r, y0 + (hash(i + 8) - 0.5) * 190], sd + i * 37, 3.4 + (i % 3) * 1.4, 0.55 + 0.3 * Math.sin(e * 0.004 + i), 0.15, i % 2 ? "#ff9a1f" : "#ff3d16", mor); }
        for (let i = 4; i >= 1; i--) { c.globalAlpha = 0.17; put(c, hero(S), 640, 660, X - i * (30 + char * 22), Y + i * 2); } c.globalAlpha = 1;
        put(c, hero(S), 640, 660, X, Y);
        for (let i = 0; i < 5; i++) { const a = [X - 60 + hash(i + sd) * 150, Y - 190 + hash(i * 3 + sd) * 330], b = [a[0] + (hash(i * 5 + sd) - 0.5) * 170, a[1] + (hash(i * 7 + sd) - 0.5) * 170]; arc(S, a, b, sd + i * 11, 1.9, Math.sin(mor * Math.PI) * 0.95, 0.34, "#ffc53a", mor); }
        S.puff(g, X + 60, Y - 60, 300, HOT, 0.14 + char * 0.3);
        c.save(); c.translate(X - 190, 330); for (let i = 0; i < 26; i++) { const a = -Math.PI * (0.12 + 0.76 * hash(i)), r = 30 + hash(i + 4) * 120 + e * 0.02, s = 0.06 + hash(i + 9) * 0.16; c.save(); c.translate(Math.cos(a) * r * 1.4, Math.sin(a) * r); c.rotate(a + Math.PI / 2); c.scale(s, s * 1.6); c.drawImage(drop(S, 1), -40, -52, 80, 104); c.restore(); } c.restore();       // splash from the last step
    });
    dr(38, 1.25, 0.22, 0.42, 60, 0.95);
    S.cam(cam, 1.7, (c) => { for (let i = 0; i < 7; i++) { const x = [-700, -520, 610, 740, 420, -300, 120][i], y = [-300, 330, -360, 120, 400, -440, 440][i] + e * 0.05; c.globalAlpha = 0.4; S.puff(c, x, y, 70, i % 2 ? "#9fc4ff" : "#ffb870", 0.5, 92); } c.globalAlpha = 1; });
}
/** Shot three: time snaps back. The street smears into light and he runs on. */
function force(S, t, af) {
    const { ctx, hw } = S, o = [-980, -70], e = af / 1000, sw = swirl(S);
    ctx.save(); ctx.fillStyle = "#14030a"; ctx.fillRect(-hw, -500, S.w, 1000);
    for (const [sp, sc, al] of [[0.9, 1, 1], [1.7, 1.5, 0.45]]) { const W = Math.round(2800 * sc * S.k) / S.k, x = ((t * sp) % W) + hw; ctx.globalAlpha = al; ctx.globalCompositeOperation = al < 1 ? "lighter" : "source-over"; for (const q of [0, 1, 2]) { const L = Math.round((x - q * W) * S.k) / S.k; if (L > hw || L + W < -hw) continue; ctx.save(); if (q % 2) { ctx.translate(2 * L + W, 0); ctx.scale(-1, 1); } ctx.drawImage(sw, L, -620 * sc, (al < 1 ? Math.round(W * S.k) / S.k : W + 2), 1240 * sc); ctx.restore(); } } ctx.restore();
    S.puff(ctx, -260, -70, 900, HOT, 0.4, 430);
    for (const [col, w, n, sd] of [["#ffd36a", 2.4, 46, 1], ["#ff4a1c", 5, 34, 2], ["#ffffff", 1.5, 26, 3], ["#6fb6ff", 2.2, 12, 4]]) for (const c of sd === 3 ? [ctx] : [ctx, S.g]) {
        c.save(); c.globalCompositeOperation = "lighter"; c.strokeStyle = col; c.globalAlpha = c === S.g ? 0.14 : 0.45; c.lineWidth = w * (c === S.g ? 2 : 1); c.beginPath();
        for (let i = 0; i < n; i++) { const a = (hash(i * 3 + sd * 9) - 0.5) * 1.15, k = (hash(i + sd * 20) + t * 0.0021 * (0.7 + hash(i + 2) * 0.6)) % 1, r0 = 300 + (1 - k) * 2300, L = 180 + hash(i + 5) * 420; if (Math.abs(a) < 0.05) continue; c.moveTo(o[0] + Math.cos(a) * r0, o[1] + Math.sin(a) * r0); c.lineTo(o[0] + Math.cos(a) * (r0 + L), o[1] + Math.sin(a) * (r0 + L)); } c.stroke(); c.restore();
    }
    S.bloom(0.7);
    const X = keys(t, [[HIT, 30], [HIT + 130, 250, ease.out3], [HIT + 620, 20, ease.inOut], [4000, 60]]), Y = keys(t, [[HIT, -22], [HIT + 500, -120, ease.inOut], [4000, -126]]) + Math.abs(Math.sin(af * 0.0145)) * -12, z = keys(t, [[HIT, 1.12], [HIT + 130, 1.3, ease.out3], [HIT + 620, 0.96, ease.inOut], [4000, 1.02]]);
    const step = af / 62, i0 = Math.floor(step) % STEPS, b = run(S, i0), sd = Math.floor(af / 300) * 2, mor = (af / 300) % 1;      // the lines bend from shape to shape: no flicker
    ctx.save(); S.g.save(); for (const c of [ctx, S.g]) { c.translate(X, Y); c.scale(z, z); c.rotate(0.02); }
    for (let i = 0; i < 7; i++) { const y = -190 + i * 62; arc(S, [-30 - hash(i + sd) * 60, y], [-760 - hash(i * 3 + sd) * 500, y + (hash(i + sd * 3) - 0.5) * 260 - y * 0.2], sd * 7 + i * 13, 3 + (i % 3) * 2, 0.35 + 0.5 * Math.sin(mor * Math.PI), 0.11, i % 2 ? "#ffae22" : "#ff3d16", mor); }
    for (let i = 6; i >= 1; i--) { ctx.globalAlpha = 0.26 - i * 0.033; put(ctx, run(S, (i0 + STEPS - (i >> 1)) % STEPS), 640 + i * 26, 660, -i * 40, 0); } ctx.globalAlpha = 1; put(ctx, b, 640, 660);
    for (let i = 0; i < 4; i++) { const a = [(hash(i + sd) - 0.5) * 220, -220 + hash(i * 3 + sd) * 400]; arc(S, a, [a[0] - 60 + (hash(i * 5 + sd) - 0.5) * 160, a[1] + (hash(i * 7 + sd) - 0.5) * 150], sd * 3 + i, 2, 0.9 * Math.sin(mor * Math.PI), 0.32, GOLD, mor); }
    ctx.restore(); S.g.restore();
    if (af < 520) {                                                // the air breaks: cone of water and light
        const r = 360 + 1300 * ease.out3(clamp(af / 460)), a = 1 - seg(af, 120, 500); for (const c of [ctx, S.g]) { c.save(); c.globalCompositeOperation = "lighter"; c.translate(120, -30); for (const [w, al, col, q] of [[110, 0.035, "#ffb765", 0.5], [76, 0.045, "#ffc98a", 0.5], [44, 0.06, "#ffe0b0", 0.5], [18, 0.1, "#fff0d0", 0.5], [5, 0.35, "#ffffff", 0.505], [26, 0.05, "#8fd0ff", 0.36], [8, 0.16, "#cfeaff", 0.36]]) { c.globalAlpha = a * al; c.strokeStyle = col; c.lineWidth = w * a + 1; c.beginPath(); c.ellipse(q < 0.4 ? -60 : 0, 0, r * q, r * q * 1.65, 0, 0, TAU); c.stroke(); } c.restore(); }
        S.sparks({ t0: HIT - 50, n: 120, x: 130, y: -50, dir: 0, spread: 1.25, speed: [500, 5200], cols: ["#cfe6ff", "#ffffff", "#ffd27a"], grav: 300, drag: 1.6, life: [220, 520], w: 4, trail: 34, seed: 8 });
    }
}

export default {
    id: "film-scarlet-bolt", dur: 3900, hit: HIT, hold: 50, prepare: B.prepare,
    draw(S, t) {
        B.ready(S);
        const { ctx } = S, af = t - HIT;
        if (t < SLOW) chase(S, t); else if (af < 0) still(S, t); else force(S, t, af);
        const wipe = Math.max(0, 1 - Math.abs(t - SLOW) / 130);      // he passes the lens: one warm sweep hides the cut
        if (wipe > 0) { ctx.save(); ctx.globalCompositeOperation = "lighter"; S.puff(ctx, lerp(-500, 500, seg(t, SLOW - 130, SLOW + 130)), 0, 1500, "#ff6a24", wipe ** 1.5, 900); S.puff(ctx, lerp(-500, 500, seg(t, SLOW - 130, SLOW + 130)), 20, 1600, "#ffe09a", wipe, 260); ctx.restore(); }
        S.bloom(0.8);
        const k = seg(t, 2440, 2640, ease.out4);
        if (k > 0) {
            const sh = ctx.createLinearGradient(0, 190, 0, 500); sh.addColorStop(0, "rgba(16,2,6,0)"); sh.addColorStop(0.55, rgba("#100206", 0.6 * k)); sh.addColorStop(1, rgba("#100206", 0.8 * k)); ctx.fillStyle = sh; ctx.fillRect(-S.hw, 190, S.w, 310);
            const b = title(S), W = S.w * 0.96, H = 126 * 2.6, x = -(1 - k) * 1500; for (let i = k < 1 ? 5 : 0; i >= 0; i--) { ctx.globalAlpha = i ? 0.14 : 1; put(ctx, b, W * (1 + i * 0.03), H, x - i * 70 * (1 - k) * 4, 348); } ctx.globalAlpha = 1;
            const s = Math.floor(t / 260), live = 1 - seg(t, 3000, 3250); if (t > 2600 && live > 0) for (let i = 0; i < 2; i++) { const u = (hash(s + i * 17) - 0.5) * S.w * 0.66; arc(S, [u - 90, 290 + hash(s + i) * 30], [u + 110, 400 + hash(s * 3 + i) * 20], s * 5 + i, 2.2, 0.75 * live * Math.sin(((t / 260) % 1) * Math.PI), 0.28, GOLD); }
            S.bloom(0.6);
        }
        S.flash(af >= 0 ? 0.36 * Math.exp(-af / 75) : 0, "#ffe9c4"); S.bars = 0; S.grainA = 0.03;
    },
};
