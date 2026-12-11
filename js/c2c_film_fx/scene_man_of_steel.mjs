/** Superman: one fist on the ice, a take-off that rips a shock ring across the plain, up through the clouds, into sunrise. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { at, baker, bar, basis, body, cloud, decal, egg, fbm, put, sculpt, sheet, smooth, titlePic } from "./hero_kit.mjs";

const HIT = 1980, GO = 900;
const M = { suit: 0, boot: 1, trunk: 1, belt: 2, skin: 3, glove: 3, head: 3, neck: 3, hair: 4, cape: 1 };
const MATS = [{ col: "#1c4fa8", spec: 0.34, gloss: 20, sheen: 0.35, tex: 0.22, tf: 1.6 }, { col: "#b5121b", spec: 0.34, gloss: 22, sheen: 0.35, tex: 0.12, tf: 1.2 }, { col: "#e7ad22", spec: 0.8, gloss: 30 }, { col: "#d79b78", spec: 0.2, gloss: 16, sheen: 0.12 }, { col: "#08090f", spec: 0.1, gloss: 10, rim: 0.08, tex: 0.5, tf: 1.5 }];
const COLD = { lights: [{ d: [-0.45, -0.7, 0.6], col: "#dbe8ff", i: 1.75 }, { d: [0.85, -0.35, 0.1], col: "#9fc6ff", i: 3, rim: 2.6 }, { d: [-0.9, -0.3, 0.05], col: "#bcd2ff", i: 2, rim: 3 }], amb: ["#45546e", "#1d232e"], expo: 1.15 };
const WARM = { lights: [{ d: [-0.4, -0.5, 0.75], col: "#ffe9d2", i: 1.5 }, { d: [0.9, -0.25, 0.05], col: "#ffb45a", i: 6, rim: 2.2 }, { d: [-0.85, -0.45, 0.05], col: "#ffcf9a", i: 2.2, rim: 3 }, { d: [0.1, 0.9, 0.2], col: "#ff9a5a", i: 1, rim: 2 }], amb: ["#4b5a8c", "#6b3d2c"], expo: 1.12 };

const shield = () => decal(240, 190, (c) => {
    const P = (k, dy = 0) => { c.beginPath(); for (const [x, y] of [[-0.5, -0.2], [-0.33, -0.46], [0.33, -0.46], [0.5, -0.2], [0, 0.5]]) c.lineTo(x * 220 * k, y * 176 * k + dy); c.closePath(); };
    c.translate(120, 92); c.lineJoin = "round"; c.fillStyle = "#8f0d14"; P(1.04); c.fill(); c.fillStyle = "#c9151d"; P(0.99); c.fill(); c.fillStyle = "#f2b81f"; P(0.8, -3); c.fill();
    c.save(); P(0.8, -3); c.clip(); c.strokeStyle = "#c9151d"; c.lineCap = "butt"; c.lineJoin = "round";            // the letter: a heavy ribbon, thin at the ends
    const seg = (w, f) => { c.lineWidth = w; c.beginPath(); f(); c.stroke(); };
    seg(25, () => { c.moveTo(62, -58); c.bezierCurveTo(10, -74, -58, -62, -52, -34); c.bezierCurveTo(-46, -8, 44, -22, 40, 12); c.bezierCurveTo(37, 36, -2, 42, -34, 22); });
    seg(13, () => { c.moveTo(58, -64); c.lineTo(62, -36); }); seg(13, () => { c.moveTo(-34, 6); c.lineTo(-36, 34); }); c.restore();
});
const face = () => decal(132, 176, (c) => {
    c.translate(66, 88); const k = 3;                             // 3 pixels per unit, 0,0 = middle of the face
    for (const q of [-1, 1]) {
        c.fillStyle = "rgba(70,30,20,0.35)"; c.beginPath(); c.ellipse(q * 10.5 * k, -4.6 * k, 7 * k, 4.4 * k, 0, 0, 7); c.fill();
        c.fillStyle = "#f4efe9"; c.beginPath(); c.ellipse(q * 10.5 * k, -4 * k, 5 * k, 2.3 * k, 0, 0, 7); c.fill(); c.fillStyle = "#2f6fc4"; c.beginPath(); c.arc(q * 10.2 * k, -4.3 * k, 2.3 * k, 0, 7); c.fill(); c.fillStyle = "#06080c"; c.beginPath(); c.arc(q * 10.2 * k, -4.3 * k, 1.2 * k, 0, 7); c.fill();
        c.strokeStyle = "#150d0b"; c.lineWidth = 1.3 * k; c.lineCap = "round"; c.beginPath(); c.moveTo(q * 5 * k, -5.2 * k); c.quadraticCurveTo(q * 11 * k, -8.2 * k, q * 16 * k, -4.6 * k); c.stroke();
        c.lineWidth = 2.5 * k; c.beginPath(); c.moveTo(q * 4.5 * k, -9.4 * k); c.quadraticCurveTo(q * 11 * k, -13.6 * k, q * 17.5 * k, -10.2 * k); c.stroke();
    }
    c.strokeStyle = "rgba(60,15,12,0.85)"; c.lineWidth = 1.2 * k; c.beginPath(); c.moveTo(-7 * k, 18 * k); c.quadraticCurveTo(0, 18.8 * k, 7.5 * k, 17.2 * k); c.stroke(); c.fillStyle = "rgba(150,60,50,0.5)"; c.beginPath(); c.ellipse(0, 19.6 * k, 6 * k, 1.6 * k, 0, 0, 7); c.fill();
});
function dress(p, s) {
    const { prims, j } = body(p, M, s, { bulk: 1.16, neck: 1.15, gloveCut: 0.86, bootCut: 0.24, trunkCut: 0.1 }), h = j.h, H = j.H, HT = { tag: "head", k: 6 * s }, hr = { tag: "hair", k: 5 * s, skin: 1 };
    prims.push(egg(h(0, 20, -8), H, [28.5, 25, 31], 4, hr), egg(h(-4, 34, 9), H, [25, 10, 20], 4, hr), egg(h(11, 32, 11), H, [17, 10, 18], 4, hr), egg(h(0, 3, -15), H, [27, 24, 22], 4, hr));
    for (let i = 0; i < 5; i++) prims.push(bar(h(-20 + i * 7, 28 + i * 1.6, 23 + (i % 2)), h(-8 + i * 7, 41 - i * 1.2, 2), 5 * s, 4 * s, 4, { ...hr, k: 6 * s }));       // combed to one side
    for (const q of [-1, 1]) prims.push(egg(h(q * 25, 12, 2), H, [4, 12, 10], 4, hr));
    prims.push(bar(h(3, 33, 27), h(6, 25, 30), 2.6 * s, 2.2 * s, 4, { ...hr, k: 1 }), bar(h(6, 25, 30), h(1.5, 20.5, 31), 2.2 * s, 1.2 * s, 4, { ...hr, k: 1 }));  // the curl
    for (const q of [-1, 1]) prims.push(bar(j.c(q * 18, 178, 4), j.c(q * 58, 161, 2), 11 * s, 14 * s, 1, { tag: "cape", k: 4 * s }), bar(j.c(q * 18, 178, 4), j.c(q * 34, 150, 24), 8 * s, 4 * s, 1, { tag: "cape", k: 6 * s }));
    prims.push(egg(at(j.pel, j.P, 0, 27, 23, s), j.P, [10 * s, 7.5 * s, 5 * s], 2, { tag: "x", k: 1 }));
    const waist = (x, y, z, m) => (y > 21.5 && y < 32 ? 2 : y <= 21.5 && m === 0 ? 1 : m);
    const local = { pel: { o: j.pel, B: j.P, s, fn: waist }, torso: { o: j.pel, B: j.P, s, fn: waist }, neck: { o: j.c(0, 160, 0), B: j.C, s, fn: (x, y, z, m) => (y < 5 + Math.abs(x) * 0.4 ? 0 : m) } };
    return { prims, j, local, decals: [{ tag: "torso", o: j.c(0, 121, 0), B: j.C, s, w: 72, h: 57, img: shield() }, { tag: "head", o: h(0, 2, 0), B: H, s, w: 44, h: 58.6, img: face(), z: 6 }] };
}
const POSES = {
    kneel: () => dress({ pel: [14, 112, -30], P: basis(0, 0.25, -0.05), C: basis(0, 0.5, -0.44), H: basis(0, 0.12, -0.12), armL: [[-0.3, 0.94, 0.14], [0.04, 0.99, 0.1]], armR: [[0.66, 0.6, 0.45], [-0.5, 0.2, 0.84]], legL: [[-0.3, 0.82, 0.48], [0.1, 0.16, -0.98], [0, 0.6, -0.8]], legR: [[0.56, -0.02, 0.83], [0.03, 0.99, -0.12], [0.25, 0.35, 0.9]] }, 1),
    fly: () => dress({ pel: [4, 70, 0], P: basis(0.14, -0.05, 0.05), C: basis(0.2, 0.02, 0.11), H: basis(0.12, -0.1, 0.02), armL: [[-0.3, -0.93, 0.2], [0.1, -0.97, 0.2]], armR: [[0.66, 0.72, -0.12], [-0.32, 0.68, 0.64]], legL: [[-0.1, 0.98, 0.05], [0.03, 0.96, -0.24], [0, 0.97, 0.2]], legR: [[0.24, 0.8, 0.54], [-0.16, 0.72, -0.66], [-0.05, 0.96, -0.1]] }, 1),
};
const paintPose = (n, L) => (c, cv) => { const d = POSES[n](); sculpt(c, cv, d.prims, { mats: MATS, local: d.local, decals: d.decals, ...L }); };
export const sprites = { kneel: [460, 600, paintPose("kneel", COLD)], flyCold: [460, 860, paintPose("fly", COLD)], flyWarm: [460, 860, paintPose("fly", WARM)] };
const pic = (S, n) => S.bake(`ms-${n}`, ...sprites[n]), J = {}, joints = (n) => (J[n] ??= POSES[n]().j);

const RED = ["#2c0308", "#6d0910", "#b3141c", "#ec4034"], REDW = ["#3a0609", "#8a0f12", "#d42a1e", "#ff8a4a"];
/** Cape behind the body. spread = width of the hem, len = length, lean = drift to one side. */
function cape(c, t, { y = -80, top = 64, spread = 190, len = 420, lean = 0, wave = 1, cols = RED, floor = Infinity }) {
    sheet(c, (u, v) => {
        const a = u * 2 - 1, w = v ** 0.8, f = Math.cos(a * Math.PI * 4.5 + Math.sin(v * 3 - t * 0.004) * 0.7), sway = Math.sin(v * 3.6 - t * 0.0085) * 34 * v * wave;
        let Y = y - (1 - a * a) * 10 + len * v * (1 - 0.12 * a * a) + Math.sin(a * 5 + t * 0.006) * 14 * v * wave; if (Y > floor) Y = floor + (Y - floor) * 0.2 - f * 6;
        return [a * lerp(top, spread, w) + lean * v * v + sway + f * 5 * v, Y, f * lerp(4, 15, v) + Math.sin(v * 5 - t * 0.009) * 16];
    }, { nu: 84, nv: 9, cols, light: [0.5, -0.4, 0.75], gain: 1.1 });
}

/* ---- baked places ---- */
const COOL = ["#465674", "#8ea3c2", "#eef5ff"], GOLDC = ["#7c4f78", "#e8987c", "#fff0cc"];
const puffs = (S, kind, i) => S.bake(`ms-cl-${kind}${i}`, 560, 330, (c, cv) => cloud(c, cv, { seed: 11 + i * 7, light: kind === "w" ? [0.75, -0.6] : [-0.3, -0.9], col: kind === "w" ? GOLDC : COOL }), 0.6);
const iceLand = (S) => S.bake("ms-ice", S.w + 400, 1000, (q, cv) => {
    const W = S.w + 400, hz = 70, sky = q.createLinearGradient(0, -500, 0, hz); for (const [a, b] of [[0, "#101b36"], [0.5, "#2c4a77"], [0.82, "#7f9cc0"], [1, "#d7dfe6"]]) sky.addColorStop(a, b); q.fillStyle = sky; q.fillRect(-W / 2, -500, W, 600);
    for (let L = 0; L < 3; L++) {                                 // ice peaks: lit side and shade side
        const by = hz + 4, n = 9 + L * 3, col = [["#8aa2c2", "#5f7a9f"], ["#7d97ba", "#44608a"], ["#a9c0dc", "#34507a"]][L];
        for (let i = 0; i < n; i++) { const x = -W / 2 + ((i + hash(i + L * 20)) * W) / n, h = (150 - L * 28) * (0.5 + hash(i * 3 + L)), w = h * (1.1 + hash(i + 5)), p = []; q.fillStyle = col[0];
            const pk = [0, 0.05, -0.06, 0.04, -0.09, -0.03].map((d, m) => [x + w * d, by - h * (1 - m / 5)]), side = (dir, n2) => { for (let m = 1; m <= 8; m++) p.push([x + dir * w * (m / 8), by - h * (1 - m / 8) ** 1.25 - hash(i * 7 + m + n2) * h * 0.1 * (m < 8 ? 1 : 0)]); };
            side(-1, 0); q.beginPath(); pk.slice().reverse().forEach((v) => q.lineTo(...v)); p.forEach((v) => q.lineTo(...v)); q.fill(); p.length = 0; side(1, 50);
            q.fillStyle = col[1]; q.beginPath(); pk.slice().reverse().forEach((v) => q.lineTo(...v)); p.forEach((v) => q.lineTo(...v)); q.fill(); }
        const f = q.createLinearGradient(0, by - 130, 0, by); f.addColorStop(0, "rgba(205,220,238,0)"); f.addColorStop(1, `rgba(205,220,238,${0.6 - L * 0.15})`); q.fillStyle = f; q.fillRect(-W / 2, by - 130, W, 134);
    }
    const k = q.getTransform().a, y0 = Math.round((hz + 500) * k), H = cv.height - y0, im = q.createImageData(cv.width, H), D = im.data;     // snow floor in true perspective
    for (let y = 0, i = 0; y < H; y++) { const z = 60 / ((y + 2) / k), fade = clamp(y / k / 220); for (let x = 0; x < cv.width; x++, i += 4) { const X = ((x - cv.width / 2) / k) * z * 0.03, Z = z * 9, n = fbm(X * 0.7 + 40, Z * 0.35, 4, 4), e = fbm(X * 0.7 + 40.09, Z * 0.35 + 0.05, 4, 4), l = clamp(0.62 + (n - e) * 5 * fade + (n - 0.5) * 0.7 * clamp(fade * 3)) * lerp(1, 0.86, y / H); D[i] = 70 + l * 130; D[i + 1] = 92 + l * 130; D[i + 2] = 132 + l * 112; D[i + 3] = 255; } }
    q.putImageData(im, 0, y0);
}, 0.6);
const sunrise = (S) => S.bake("ms-sun", S.w + 160, 1160, (q, cv) => {
    const W = S.w + 160, g = q.createLinearGradient(0, -580, 0, 300); for (const [a, b] of [[0, "#0c1a44"], [0.3, "#274f93"], [0.55, "#7c86b8"], [0.74, "#f2a47c"], [0.88, "#ffd08a"], [1, "#fff0c4"]]) g.addColorStop(a, b); q.fillStyle = g; q.fillRect(-W / 2, -580, W, 1160);
    const t = document.createElement("canvas"); t.width = cv.width; t.height = cv.height; const c = t.getContext("2d"), im = c.createImageData(t.width, t.height), D = im.data;        // high thin cloud, lit from under
    for (let y = 0, i = 0; y < t.height; y++) for (let x = 0; x < t.width; x++, i += 4) { const u = x / t.height, v = y / t.height, w = fbm(u * 2, v * 3, 5, 3), n = fbm(u * 2.2 + w * 1.4, v * 9 + w * 2 + u * 1.5, 17, 5), a = smooth(0.5, 0.78, n) * smooth(0.8, 0.45, v); D[i] = 255; D[i + 1] = 176 + n * 70; D[i + 2] = 130 + (1 - v) * 90; D[i + 3] = a * 225; }
    c.putImageData(im, 0, 0); q.save(); q.setTransform(1, 0, 0, 1, 0, 0); q.drawImage(t, 0, 0); q.restore(); t.width = 1;
}, 0.5);
const sea = (S, n) => S.bake(`ms-sea${n}`, S.w + 700, 760, (q) => {
    const W = S.w + 700; for (let r = 0; r < 4; r++) for (let i = 0; i < 12; i++) { const b = puffs(S, "w", (i * 3 + r + n) % 4), s = (0.55 + r * 0.28 + hash(i + r * 9 + n * 31) * 0.4) * (n ? 1.25 : 0.8), x = -W / 2 + ((i + hash(i * 5 + r + n)) * W) / 12, y = -90 + r * 84 + hash(i + r * 3) * 36; q.globalAlpha = 0.95; put(q, b, 560 * s, 330 * s, x, y); }
    q.globalAlpha = 1; q.globalCompositeOperation = "source-atop"; const g = q.createLinearGradient(0, -180, 0, 300); g.addColorStop(0, "rgba(255,226,170,0.1)"); g.addColorStop(0.5, "rgba(150,80,110,0.25)"); g.addColorStop(1, "rgba(44,34,84,0.72)"); q.fillStyle = g; q.fillRect(-W / 2, -380, W, 760);
}, 0.7);
const rays = (S) => S.bake("ms-rays", 2200, 2200, (c) => {
    c.filter = `blur(${Math.max(1, Math.round(S.k * 0.3 * 14))}px)`;
    for (let i = 0; i < 18; i++) { const a = ((i + hash(i + 70) * 0.7) / 18) * TAU, w = 0.02 + hash(i) * 0.07, L = 700 + hash(i + 4) * 400, g = c.createRadialGradient(0, 0, 60, 0, 0, L); g.addColorStop(0, "rgba(255,220,150,0.26)"); g.addColorStop(1, "rgba(255,200,120,0)"); c.fillStyle = g; c.beginPath(); c.moveTo(0, 0); c.lineTo(Math.cos(a - w) * L, Math.sin(a - w) * L); c.lineTo(Math.cos(a + w) * L, Math.sin(a + w) * L); c.fill(); }
}, 0.3);
const title = (S) => titlePic(S, "ms-title", { size: 128, track: 1.7, w: 27, max: 0.8, arch: -46, deep: [0, 30, 24], side: ["#8f1410", "#2a0710"], edge: [[0, "#fff6c8"], [0.5, "#ffc531"], [1, "#e58a12"]], edgeW: 7, face: [[0, "#ff5a3c"], [0.45, "#e01b1f"], [0.55, "#b50d18"], [1, "#e5232a"]], core: ["#ffb199", 3.5, 0.75, [-3, -5]] });

const SUN = [300, 96];
const B = baker([iceLand, ...[0, 1, 2, 3].map((i) => (S) => puffs(S, "c", i)), ...[0, 1, 2, 3].map((i) => (S) => puffs(S, "w", i)), sunrise, rays, (S) => sea(S, 0), (S) => sea(S, 1), (S) => pic(S, "kneel"), (S) => pic(S, "flyCold"), (S) => pic(S, "flyWarm"), title]);

/** The plain: he kneels, the snow lifts, then the ground is left behind. */
function plain(S, t) {
    const { ctx } = S, go = t - GO, up = go > 0 ? 1500 * (go / 440) ** 3 : 0, ch = seg(t, 120, GO, ease.in2), cam = { x: 0, y: -up, zoom: keys(t, [[0, 1.0], [GO - 60, 1.13], [GO + 60, 1.02, ease.out3]]), shake: go > 0 ? 18 * Math.exp(-go / 260) : ch * 3 };
    const fy = 318;                                                // where the fist meets the ice
    S.cam({ ...cam, y: cam.y * 0.8 }, 1, (c) => {
        if (go > 0) { const g = c.createLinearGradient(0, -2000, 0, -490); g.addColorStop(0, "#93a7c4"); g.addColorStop(0.6, "#2c4a77"); g.addColorStop(1, "#101b36"); c.fillStyle = g; c.fillRect(-S.hw - 60, -2000, S.w + 120, 1512); }
        put(c, iceLand(S), S.w + 400, 1000);
        for (const [x, y, w, h, i, a] of [[-640, -250, 900, 240, 0, 0.8], [-60, -400, 760, 190, 1, 0.65], [560, -300, 1080, 270, 2, 0.85], [160, -140, 520, 90, 3, 0.5], [-420, -110, 620, 80, 1, 0.45], [820, -120, 560, 90, 0, 0.5]]) { c.globalAlpha = a; put(c, puffs(S, "c", i), w, h, x + t * 0.02, y); } c.globalAlpha = 1;
    });
    S.cam(cam, 1, (c, g) => {
        const k = ch;                                              // cracks run out from the fist
        c.save(); c.translate(-120, fy + 8); c.scale(1, 0.3); c.lineCap = "round";
        for (let i = 0; i < 15; i++) { const a = (i / 15) * TAU + hash(i) * 0.3, L = (200 + hash(i + 4) * 420) * k * (go > 0 ? 1.5 : 1); c.beginPath(); c.moveTo(0, 0); for (let m = 1; m <= 5; m++) c.lineTo(Math.cos(a + (hash(i * 7 + m) - 0.5) * 0.28) * L * (m / 5), Math.sin(a + (hash(i * 7 + m) - 0.5) * 0.28) * L * (m / 5)); c.strokeStyle = "rgba(20,40,80,0.75)"; c.lineWidth = 7 * (1 - i * 0.02); c.stroke(); c.strokeStyle = "rgba(190,230,255,0.85)"; c.lineWidth = 2.2; c.stroke(); }
        c.restore();
        S.puff(c, 0, fy + 4, 380, "#0d1a3c", 0.9 * (1 - seg(t, GO, GO + 160)), 62); S.puff(c, -20, fy + 10, 250, "#0d1a3c", 0.8 * (1 - seg(t, GO, GO + 160)), 34);
        if (go < 70) { c.save(); c.translate(0, 24 + ch * 10); c.scale(1.24, 1.24 - ch * 0.03); cape(c, t, { y: -2, top: 66, spread: 250, len: 270, lean: -60, floor: 212, wave: 0.6 + ch }); c.drawImage(pic(S, "kneel"), -230, -300, 460, 600); c.restore(); }
        if (go > 0) {                                              // the ring: light, then a wall of snow
            const r = 1500 * ease.out3(clamp(go / 520)), a = 1 - seg(go, 200, 560);
            for (const q of [c, g]) { q.save(); q.translate(0, fy); q.scale(1, 0.27); q.globalAlpha = a * (q === g ? 0.4 : 0.75); q.strokeStyle = "#e6f3ff"; q.lineWidth = 34 * (1 - go / 700); q.beginPath(); q.arc(0, 0, r, 0, TAU); q.stroke();  q.restore(); }
            for (let i = 0; i < 26; i++) { const an = (i / 26) * TAU, x = Math.cos(an) * r * 0.86, y = fy + Math.sin(an) * r * 0.235, s = (0.35 + go / 620) * (0.75 + 0.4 * Math.sin(an)); c.globalAlpha = a * 0.6; put(c, puffs(S, "c", i % 4), 560 * s, 420 * s, x, y - 120 * s); }
            c.globalAlpha = 1; const col = c.createLinearGradient(0, fy, 0, fy - 1900); col.addColorStop(0, "rgba(230,242,255,0.95)"); col.addColorStop(1, "rgba(160,200,255,0)"); for (const q of [c, g]) { q.save(); q.globalAlpha = a * (q === g ? 0.35 : 0.9); q.fillStyle = col; q.beginPath(); q.moveTo(-120, fy + 12); q.bezierCurveTo(-30, fy - 10, -24, fy - 160, -13, fy - 1900); q.lineTo(13, fy - 1900); q.bezierCurveTo(24, fy - 160, 30, fy - 10, 120, fy + 12); q.quadraticCurveTo(0, fy + 34, -120, fy + 12); q.fill(); q.restore(); }
        }
        if (go >= 70 && go < 260) { const y = 60 - 1700 * ((go - 70) / 190) ** 1.6; for (const n of [3, 2, 1, 0]) { c.save(); c.globalAlpha = n ? 0.22 : 1; c.translate(0, y + n * 46); c.scale(0.94, 1.04); if (!n) cape(c, t * 2, { y: -78, spread: 92, len: 560, lean: 0 }); c.drawImage(pic(S, "flyCold"), -230, -430, 460, 860); c.restore(); } }
        for (let i = 0; i < 46; i++) {                             // grit and ice chips float up before the jump
            const h = hash(i), a = h * TAU, d = 120 + hash(i + 50) * 520, L = ch * (40 + hash(i + 80) * 330), bl = go > 0 ? ease.out2(clamp(go / 400)) * 900 : 0, x = Math.cos(a) * (d + bl), y = fy + Math.sin(a) * (d + bl) * 0.28 - L - bl * hash(i + 9) * 0.7, s = 3 + hash(i + 20) * 10;
            c.save(); c.translate(x, y); c.rotate(t * 0.002 * (h - 0.5) * 6 + i); c.fillStyle = i % 3 ? "#dfeefc" : "#7f9cc0"; c.beginPath(); c.moveTo(-s, -s * 0.4); c.lineTo(s * 0.4, -s * 0.8); c.lineTo(s, s * 0.3); c.lineTo(-s * 0.2, s * 0.7); c.fill(); c.restore();
        }
    });
}
/** Inside the clouds: they tear past, the light grows from above. */
function climb(S, t) {
    const { ctx } = S, k = seg(t, 1260, HIT), hw = S.hw, g = ctx.createLinearGradient(0, -500, 0, 500), w = k ** 1.8;
    const mx = (a, b) => `rgb(${a.map((v, i) => Math.round(lerp(v, b[i], w))).join()})`; g.addColorStop(0, mx([96, 120, 160], [250, 214, 164])); g.addColorStop(1, mx([52, 70, 104], [150, 110, 130]));
    ctx.save(); ctx.globalAlpha = seg(t, 1180, 1290); ctx.fillStyle = g; ctx.fillRect(-hw, -500, S.w, 1000); ctx.restore();
    S.puff(ctx, 60, -560, 900, "#fff2d8", 0.25 + w * 0.75);
    const lay = (n, sMin, sVar, sp, al, seed) => { for (let i = 0; i < n; i++) { const c = (t * sp + hash(i * 3 + seed)) % 1, y = -900 + c * 1800, x = (hash(i * 7 + seed + Math.floor(t * sp + hash(i * 3 + seed)) * 3) - 0.5) * S.w * 1.25, s = sMin + hash(i + seed) * sVar; ctx.globalAlpha = al * (1 - w * 0.35) * seg(t, 1120, 1300) * Math.sin(c * Math.PI) ** 0.5; put(ctx, puffs(S, w > 0.3 + i * 0.03 ? "w" : "c", i % 4), 560 * s, 330 * s * (1 + sp * 260), x, y); } ctx.globalAlpha = 1; };
    lay(10, 1.0, 0.8, 0.0007, 0.85, 3);
    const a = seg(t, 1290, 1420), y = keys(t, [[1290, 620], [1480, 70, ease.out3], [HIT - 180, 40], [HIT, -20]]);
    if (a > 0) {
        ctx.save(); ctx.translate(Math.sin(t * 0.02) * 4, y + Math.sin(t * 0.027) * 5); ctx.rotate(0.05 + Math.sin(t * 0.004) * 0.03); ctx.scale(0.98, 0.98);
        cape(ctx, t * 1.9, { y: -78, spread: 120, len: 540, lean: -40, wave: 1.1 }); ctx.drawImage(pic(S, "flyCold"), -230, -430, 460, 860); ctx.globalAlpha = w * 0.9; ctx.drawImage(pic(S, "flyWarm"), -230, -430, 460, 860); ctx.restore();
        const sh = ctx.createLinearGradient(0, y - 420, 0, y + 60); sh.addColorStop(0, "#eef6ff"); sh.addColorStop(0.35, "rgba(220,235,255,0.45)"); sh.addColorStop(1, "rgba(220,235,255,0)");
        for (const [c, m] of [[ctx, 0.16], [S.g, 0.2]]) { c.save(); c.globalCompositeOperation = "lighter"; c.lineCap = "butt"; c.strokeStyle = sh; for (let i = 0; i < 6; i++) { c.globalAlpha = m * a * (1 - i * 0.13); c.lineWidth = 30 - i * 4; const q = Math.sin(t * 0.03 + i) * 6; c.beginPath(); c.moveTo(-190 - i * 22, y + 60); c.bezierCurveTo(-170 - i * 18, y - 200, -100 - i * 8, y - 372 - i * 9 + q, -32, y - 380 - i * 9 + q); c.bezierCurveTo(60 + i * 8, y - 372 - i * 9 + q, 130 + i * 18, y - 200, 170 + i * 22, y + 60); c.stroke(); } c.restore(); }         // pressed air at the fist
    }
    lay(6, 1.5, 1.0, 0.0011, 0.36, 40);
    ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.globalAlpha = 0.35; ctx.beginPath(); for (let i = 0; i < 50; i++) { const y0 = ((hash(i) * 1700 + t * 4.6) % 1700) - 850, x = (hash(i + 9) - 0.5) * S.w; ctx.moveTo(x, y0); ctx.lineTo(x, y0 + 130 + hash(i + 3) * 160); } ctx.stroke(); ctx.restore();
}
/** Above the weather. */
function dawn(S, t) {
    const { ctx, hw } = S, af = t - HIT, s = af / 1000, rise = ease.out4(clamp(af / 900)), px = keys(t, [[HIT, -30], [3900, 40, (k) => k]]);
    put(ctx, sunrise(S), S.w + 160, 1160, -px * 0.1, 20 - rise * 16);
    const [sx, sy] = [SUN[0] - px * 0.15, SUN[1] + 60 - rise * 60];
    ctx.save(); ctx.globalCompositeOperation = "lighter"; S.puff(ctx, sx, sy, 760, "#ff8a3c", 0.5); S.puff(ctx, sx, sy, 210, "#ffd890", 0.8);
    ctx.translate(sx, sy); ctx.rotate(t * 0.00006); put(ctx, rays(S), 2200, 2200); ctx.restore();
    ctx.fillStyle = "#fffbe8"; ctx.beginPath(); ctx.arc(sx, sy, 54, 0, TAU); ctx.fill(); S.puff(S.g, sx, sy, 110, "#ffc878", 0.6);
    put(ctx, sea(S, 0), S.w + 700, 760, -px * 0.5, 352 - rise * 20);
    S.bloom(0.85);
    if (af < 900) { const r = 90 + 900 * ease.out3(clamp(s / 0.9)), a = 1 - seg(af, 200, 900); ctx.save(); for (let i = 0; i < 24; i++) { const an = (i / 24) * TAU, q = 0.3 + s * 0.9; ctx.globalAlpha = a * (Math.sin(an) > -0.1 ? 0.9 : 0.55); put(ctx, puffs(S, "w", i % 4), 560 * q, 330 * q, Math.cos(an) * r, 230 + Math.sin(an) * r * 0.26); } ctx.restore(); }
    const y = keys(t, [[HIT, -20], [HIT + 420, -112, ease.out3], [3900, -122]]) + Math.sin(af * 0.0021) * 7, z = keys(t, [[HIT, 0.98], [HIT + 420, 0.8, ease.out3], [3900, 0.86, (k) => k]]);
    ctx.save(); ctx.translate(-px * 0.6, y); ctx.rotate(0.03 + Math.sin(af * 0.0013) * 0.025); ctx.scale(z, z);
    const o = ease.out3(clamp(af / 500)); cape(ctx, HIT * 1.9 + af * 0.8, { y: -78, spread: lerp(120, 250, o), len: lerp(540, 430, o), lean: lerp(-40, -190, o), wave: lerp(1.1, 1.5, o), cols: REDW }); ctx.drawImage(pic(S, "flyWarm"), -230, -430, 460, 860); ctx.restore();
    put(ctx, sea(S, 1), S.w + 700, 760, -px * 1.3 + 120, 560 - rise * 40);
}

export default {
    id: "film-man-of-steel", dur: 3900, hit: HIT, hold: 70, prepare: B.prepare,
    draw(S, t) {
        B.ready(S);
        const { ctx } = S, af = t - HIT;
        if (t < 1300) plain(S, t);
        if (t >= 1120 && af < 0) climb(S, t);
        if (af >= 0) dawn(S, t);
        if (t > GO && t < GO + 500) S.flare(0, 318 + Math.max(0, t - GO) * 2, 0.5 * Math.exp(-(t - GO) / 160), "#bfe0ff", 0.9);
        if (af >= 0) S.flare(SUN[0], SUN[1], 0.5 * Math.exp(-af / 300), "#ffc27a", 0.9);
        S.bloom(0.75);
        const k = seg(t, 2420, 2700, ease.outBack);
        if (k > 0) {
            const b = title(S), W = S.w * 0.96, H = 128 * 2.6; ctx.save(); ctx.globalAlpha = seg(t, 2420, 2520); ctx.translate(0, 352 + (1 - k) * 190); ctx.scale(0.55 + 0.45 * k, 0.55 + 0.45 * k); put(ctx, b, W, H);
            const gl = seg(t, 2820, 3400); if (gl > 0 && gl < 1) { const x = lerp(-S.w * 0.46, S.w * 0.46, gl); S.puff(ctx, x, -34, 150, "#fff3c0", 0.55 * Math.sin(gl * Math.PI), 34); S.puff(ctx, x, -34, 26, "#ffffff", Math.sin(gl * Math.PI)); } ctx.restore();
        }
        S.flash(af >= 0 ? 0.32 * Math.exp(-af / 110) : t > GO ? 0.12 * Math.exp(-(t - GO) / 110) : 0, af >= 0 ? "#fff0d0" : "#dfefff"); S.bars = 0; S.grainA = 0.02;
    },
};
