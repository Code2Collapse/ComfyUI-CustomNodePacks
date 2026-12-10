/** Saber duel: foggy hall, two cloaked fencers, two crossing cuts, an overhead lock, and the title cut out of the flash. */
import { clamp, ease, hash, keys, mix, rgba, seg } from "./lib.mjs";
import { figure } from "./figure.mjs";

const FLOOR = 250, BLUE = "#1a8cff", RED = "#ff2438", HIT = 1390, LEN = 305;
// key = [hipX, hipY, lean, handX, handY, bladeAngle, foot1X, foot2X]; x grows towards the opponent
const A = [
    [0, [-345, 52, -0.06, -288, -20, -1.15, -300, -398]],
    [560, [-352, 66, -0.14, -318, -92, -2.15, -300, -410]],
    [760, [-196, 84, 0.3, -102, -14, 0.42, -118, -300], ease.inOutExpo],
    [880, [-190, 82, 0.28, -96, 12, 0.74, -118, -296], ease.out3],
    [1060, [-224, 66, -0.1, -214, -150, -2.35, -160, -300], ease.inOut],
    [HIT, [-142, 66, 0.2, -78, -96, -0.86, -84, -252], ease.inOutExpo],
    [1560, [-134, 70, 0.24, -70, -92, -0.84, -84, -252], ease.out2],
    [1880, [-500, 78, 0.06, -452, 66, 0.5, -430, -580], ease.out4],
    [3400, [-512, 72, 0.03, -462, 72, 0.56, -440, -590], ease.out2],
];
const B = [
    [0, [-345, 52, -0.04, -292, 6, -0.9, -300, -404]],
    [560, [-356, 70, -0.1, -300, 62, 0.95, -302, -418]],
    [760, [-190, 80, 0.26, -106, 4, -0.42, -120, -298], ease.inOutExpo],
    [880, [-186, 82, 0.26, -100, -22, -0.8, -120, -294], ease.out3],
    [1060, [-230, 62, -0.16, -206, -160, -2.2, -164, -306], ease.inOut],
    [HIT, [-142, 64, 0.22, -80, -90, -0.9, -86, -256], ease.inOutExpo],
    [1560, [-136, 70, 0.26, -72, -84, -0.88, -86, -256], ease.out2],
    [1880, [-500, 80, 0.06, -456, 60, 0.44, -428, -584], ease.out4],
    [3400, [-514, 74, 0.02, -466, 68, 0.52, -440, -594], ease.out2],
];
const LOOK_A = { body: "#0a1220", limb: "#0c1626", back: "#060b14", skin: "#1b2736", cloak: "#070d18", hood: "#0b1422", rim: "#3f9dff", rim2: "#12365f", d1: [3.2, -1.6], d2: [-2, -1.6], s: 1 };
const LOOK_B = { body: "#170a10", limb: "#1c0c12", back: "#0d0508", skin: "#2b1a1d", cloak: "#120609", hair: "#0c0507", belt: "#3a1218", rim: "#ff4655", rim2: "#5a1420", d1: [-3.2, -1.6], d2: [2, -1.6], s: 1.04 };
const BLACK = { body: "#000", limb: "#000", back: "#000", skin: "#000", cloak: "#000", belt: null, rim: "#ffffff" };

const pose = (K, t, f) => {
    const [hx, hy, lean, ax, ay, ang, f1, f2] = keys(t, K);
    const a = f > 0 ? ang : Math.PI - ang, hand = [f * ax, ay];
    return { hip: [f * hx, hy], lean: f * lean, hand, hand2: [hand[0] - Math.cos(a) * 24, hand[1] - Math.sin(a) * 24 + 4], foot: [f * f1, FLOOR - 8], foot2: [f * f2, FLOOR - 14], ang: a };
};
const blade = (p, on) => {
    const c = Math.cos(p.ang), s = Math.sin(p.ang);
    return [[p.hand[0] + c * 26, p.hand[1] + s * 26], [p.hand[0] + c * (26 + LEN * on), p.hand[1] + s * (26 + LEN * on)]];
};

export default {
    id: "film-saber-duel", dur: 3300, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const shake = after >= 0 ? 20 * Math.exp(-after / 95) : t > 740 ? 7 * Math.exp(-(t - 740) / 70) : 0;
        const cam = { x: Math.sin(t * 0.0012) * 16, shake, y: keys(t, [[0, 40], [1100, 10], [HIT, -105], [1600, -90], [2100, 0]]),
            zoom: keys(t, [[0, 1.0], [900, 1.07], [1150, 1.1], [HIT + 40, 1.2, ease.in3], [1560, 1.2], [2000, 1.0, ease.out3], [3300, 1.05]]),
            roll: keys(t, [[0, -0.014], [1100, -0.03], [1500, -0.04], [2000, 0]]) };
        const on = seg(t, 120, 470, ease.out4) * (1 - seg(t, 2960, 3150, ease.in2)), dim = seg(t, 1600, 1900);
        const pa = pose(A, t, 1), pb = pose(B, t, -1);

        // place: tall hall, window slits, columns in three depths
        ctx.fillStyle = "#04060c"; ctx.fillRect(-hw - 60, -560, S.w + 120, 1120);
        S.cam(cam, 0.25, (c) => {
            c.drawImage(S.bake("hall", 2600, 1200, (b) => {
                const bg = b.createLinearGradient(0, -600, 0, 300);
                bg.addColorStop(0, "#03050b"); bg.addColorStop(0.6, "#0c1626"); bg.addColorStop(1, "#1a2638"); b.fillStyle = bg; b.fillRect(-1300, -600, 2600, 900);
                for (let i = -5; i <= 5; i++) {
                    const x = i * 150, w = 34 - Math.abs(i) * 2, lg = b.createLinearGradient(0, -430, 0, 190);
                    lg.addColorStop(0, "#21405f"); lg.addColorStop(0.7, "#7fb0d8"); lg.addColorStop(1, "#33506c"); b.fillStyle = lg; b.globalAlpha = 0.75 - Math.abs(i) * 0.09;
                    b.beginPath(); b.moveTo(x - w / 2, 190); b.lineTo(x - w / 2, -380); b.lineTo(x, -430); b.lineTo(x + w / 2, -380); b.lineTo(x + w / 2, 190); b.fill();
                    b.fillStyle = "#04070d"; for (const y of [-240, -80, 70]) b.fillRect(x - w / 2, y, w, 7);
                }
            }, 0.6), -1300, -600, 2600, 1200);
        });
        for (let i = -4; i <= 4; i++) S.puff(ctx, i * 153 - cam.x * 0.25, 60, 240, "#5f93c4", 0.14 + 0.03 * Math.sin(t * 0.002 + i));
        S.cam(cam, 0.55, (c) => {
            for (const x of [-640, -380, 380, 640, -900, 900]) {
                const lg = c.createLinearGradient(x - 50, 0, x + 50, 0), inner = x < 0;
                lg.addColorStop(0, inner ? "#05080f" : "#16263a"); lg.addColorStop(0.5, "#070b13"); lg.addColorStop(1, inner ? "#16263a" : "#05080f");
                c.fillStyle = lg; c.fillRect(x - 46, -700, 92, 960); c.fillRect(x - 62, 190, 124, 60);
            }
        });
        S.cam(cam, 1, (c) => {                                      // floor: wet stone that mirrors the blades
            const lg = c.createLinearGradient(0, 215, 0, 560); lg.addColorStop(0, "#111c2b"); lg.addColorStop(0.3, "#080d16"); lg.addColorStop(1, "#020306");
            c.fillStyle = lg; c.fillRect(-hw - 400, 215, S.w + 800, 500);
            c.strokeStyle = "rgba(120,170,220,0.07)"; c.lineWidth = 2; c.beginPath();
            for (let i = -14; i <= 14; i++) { c.moveTo(i * 70, 215); c.lineTo(i * 260, 620); }
            for (const y of [232, 262, 310, 390, 500]) { c.moveTo(-hw - 300, y); c.lineTo(hw + 300, y); }
            c.stroke();
        });
        S.cam(cam, 1, (c, gg) => {
            const both = [[pa, A, 1, LOOK_A, BLUE, "#e6f4ff"], [pb, B, -1, LOOK_B, RED, "#ffe9ea"]];
            for (const [p, , , , col] of both) {                    // light pools and mirrored blades
                const [h, e] = blade(p, on);
                S.puff(c, (h[0] + e[0]) / 2, FLOOR + 22, 360, col, 0.34 * on, 56);
                c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = 0.17 * on; c.strokeStyle = col; c.lineWidth = 20; c.beginPath();
                c.moveTo(h[0], 2 * FLOOR - h[1] * 0.75 - 40); c.lineTo(e[0], 2 * FLOOR - e[1] * 0.75 - 40); c.stroke(); c.restore();
                S.puff(c, p.hip[0], FLOOR + 4, 170, "#000000", 0.85, 20);
            }
            const black = after >= 0 && after < 34;
            for (const [p, K, f, look] of both) {                   // cloth lags behind the hips
                const q = pose(K, Math.max(0, t - 110), f), v = clamp((p.hip[0] - q.hip[0]) * f / 60, -1.4, 1.4);
                p.hem = [v * 70, -Math.abs(v) * 34]; p.wind = Math.sin(t * 0.005 + f) * 0.5;
                figure(c, p, black ? { ...look, ...BLACK, hood: look.hood && "#000", hair: look.hair && "#000", d1: [look.d1[0] * 1.8, -3] } : look, f);
            }
            for (const [p, K, f, , col, core] of both) {
                const [h, e] = blade(p, on), cs = Math.cos(p.ang), sn = Math.sin(p.ang);
                c.lineCap = "butt"; c.strokeStyle = "#8b95a3"; c.lineWidth = 11; c.beginPath(); c.moveTo(p.hand[0] - cs * 34, p.hand[1] - sn * 34); c.lineTo(h[0], h[1]); c.stroke();
                c.strokeStyle = "#20262f"; c.lineWidth = 12; c.beginPath(); c.moveTo(p.hand[0] - cs * 14, p.hand[1] - sn * 14); c.lineTo(p.hand[0] + cs * 12, p.hand[1] + sn * 12); c.stroke(); c.lineCap = "round";
                if (on <= 0.01) continue;
                for (const [k, a] of [[c, 0.3], [gg, 0.16]]) {      // the sweep: where the blade was a moment ago
                    k.save(); k.globalCompositeOperation = "lighter"; k.fillStyle = col;
                    let prev = [h, e];
                    for (let i = 1; i <= 9; i++) {
                        const q = blade(pose(K, Math.max(0, t - i * 7), f), on);
                        k.globalAlpha = a * (1 - i / 10); k.beginPath(); k.moveTo(...mix(prev[0], prev[1], 0.25)); k.lineTo(...prev[1]); k.lineTo(...q[1]); k.lineTo(...mix(q[0], q[1], 0.25)); k.fill();
                        prev = q;
                    }
                    k.restore();
                }
                S.beam((k) => { k.moveTo(h[0], h[1]); k.lineTo(e[0], e[1]); }, col, 13 * (0.94 + 0.06 * Math.sin(t * 0.09 + f)), 1, core);
                gg.save(); gg.strokeStyle = col; gg.globalAlpha = 0.5; gg.lineWidth = 60; gg.beginPath(); gg.moveTo(h[0], h[1]); gg.lineTo(e[0], e[1]); gg.stroke(); gg.restore();
            }
            S.sparks({ t0: 748, n: 46, x: 0, y: 30, speed: [200, 1100], dir: -1.2, spread: 1.2, cols: ["#fff3d0", "#ffd27a", "#ffffff"], seed: 3, floor: FLOOR + 14 });
            if (t > 745 && t < 1000) S.flare(0, 30, 0.6 * (1 - (t - 745) / 255), "#ffd9a0", 0.5);
            S.sparks({ t0: HIT, n: 190, x: 0, y: -182, speed: [160, 1900], cols: ["#fff8f0", "#ffd27a", "#9fd0ff", "#ff9aa4"], seed: 5, life: [260, 1200], w: 4, floor: FLOOR + 16 });
            if (after >= 0) S.flare(0, -205, after < 34 ? 0.9 : 0.62 * Math.exp(-(after - 34) / 240), "#9cc4ff", after < 34 ? 0.8 : 0.62);
        });
        if (dim) { ctx.fillStyle = `rgba(2,4,10,${0.35 * dim})`; ctx.fillRect(-hw - 60, -560, S.w + 120, 1120); }
        S.cam(cam, 1.35, (c) => { for (let i = 0; i < 9; i++) S.puff(c, ((i * 331 + t * (0.03 + i * 0.006)) % (S.w + 700)) - hw - 350, 310 + (i % 3) * 66, 360, i % 2 ? "#5a86b0" : "#8a6f92", 0.2, 80); });
        for (let i = 0; i < 34 * S.I; i++) {                        // embers
            const x = (hash(i) - 0.5) * S.w, y = 480 - ((t * (0.05 + hash(i + 50) * 0.14) + hash(i + 9) * 1000) % 1000);
            S.puff(ctx, x + Math.sin(t * 0.002 + i) * 18, y, 3 + hash(i + 3) * 5, i % 2 ? "#ffb27a" : "#9cc9ff", 0.5 * seg(t, 700, 1500));
        }
        S.bloom(after >= 0 && after < 300 ? 0.85 : 1.1);
        if (t > 1470) title(S, t);
        S.flash(after >= 0 && after < 260 ? 0.4 * Math.exp(-after / 60) : 0, "#dfe9ff");
        S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** The word is cut in two halves along the clash line; the halves slide shut and the seam cools. */
function title(S, t) {
    const { ctx, g } = S, Y = -110, a = 0.11, W = S.w * 0.46, wd = { size: 124, track: 1.75, w: 23 };
    const inK = seg(t, 1500, 1760, ease.outExpo), out = 1 - seg(t, 3020, 3240), off = (1 - inK) * 300, heat = 1 - seg(t, 1760, 2500);
    const half = (c, top, fn) => {
        const q = top ? -1 : 1;
        c.save(); c.translate(top ? off : -off, Y + q * (1 - inK) * 24); c.beginPath(); c.moveTo(-W, 200 * q); c.lineTo(W, 200 * q); c.lineTo(W, -W * a); c.lineTo(-W, W * a); c.closePath(); c.clip(); fn(c); c.restore();
    };
    ctx.save(); ctx.globalAlpha = inK * out;
    const gr = ctx.createLinearGradient(0, -60, 0, 60); gr.addColorStop(0, "#ffffff"); gr.addColorStop(0.5, "#dcebff"); gr.addColorStop(1, "#86a9d6");
    for (const top of [true, false]) half(ctx, top, (c) => { c.save(); c.translate(0, 7); S.word(c, { ...wd, w: 30, col: "rgba(0,0,8,0.8)" }); c.restore(); S.word(c, { ...wd, col: gr }); });
    ctx.restore();
    g.save(); g.globalAlpha = inK * out * (0.22 + heat * 0.5);
    for (const top of [true, false]) half(g, top, (c) => S.word(c, { ...wd, col: heat > 0.4 ? "#ffb070" : "#5f9fe8" }));
    g.restore();
    const X = W * 1.1 * seg(t, 1470, 1700, ease.outExpo);
    S.both((c) => {                                                 // the glowing cut
        c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = out * heat;
        const lg = c.createLinearGradient(-X, 0, X, 0); lg.addColorStop(0, rgba("#1a8cff", 0)); lg.addColorStop(0.3, "#8fc4ff"); lg.addColorStop(0.5, "#ffffff"); lg.addColorStop(0.7, "#ff9c62"); lg.addColorStop(1, rgba("#ff2438", 0));
        c.strokeStyle = lg; c.lineWidth = 2 + 5 * heat; c.beginPath(); c.moveTo(-X, Y + X * a); c.lineTo(X, Y - X * a); c.stroke(); c.restore();
    });
    S.bloom(0.9);
}
