/** Saber duel: foggy hall, two cloaked fencers, two exchanges and an overhead lock where the blades really cross, and the title cut out of the flash. */
import { clamp, ease, hash, keys, mix, rgba, seg } from "./lib.mjs";
import { figure } from "./figure.mjs";

const FLOOR = 250, BLUE = "#1a8cff", RED = "#ff2438", HIT = 1560, LEN = 305;
/* Every exchange has one point where both blades cross. The blade angle at that moment is worked out from the hand to that
 * point, so the two blades always meet there: [from, to, point y, strength]. */
const MEET = [[700, 830, 70, 0.55], [1130, 1250, -120, 0.6], [HIT, HIT + 190, -190, 1]];
const aim = (h, y) => Math.atan2(y - h[1], -h[0]);
const hold = (i, hip, lean, h1, h2, f1, f2) => MEET[i].slice(0, 2).map((t, n) => { const h = n ? h2 : h1; return [t, [...hip, lean, ...h, aim(h, MEET[i][2]), f1, f2], n ? ease.out2 : ease.inOutExpo]; });
// key = [hipX, hipY, lean, handX, handY, bladeAngle, foot1X, foot2X]; x grows towards the opponent
const A = [
    [0, [-345, 52, -0.06, -288, -20, -1.15, -300, -398]],
    [470, [-352, 66, -0.14, -330, -96, -2.15, -300, -410]],
    ...hold(0, [-206, 92], 0.26, [-118, -52], [-108, -46], -126, -312),
    [980, [-262, 64, -0.1, -236, -112, -2.3, -190, -330], ease.inOut],
    ...hold(1, [-204, 82], 0.22, [-112, 4], [-104, -2], -122, -304),
    [1370, [-232, 62, -0.12, -214, -150, -2.3, -164, -306], ease.inOut],
    ...hold(2, [-158, 70], 0.2, [-86, -96], [-82, -92], -92, -262),
    [2060, [-520, 104, 0.1, -452, 92, 0.42, -418, -612], ease.out4],
    [3560, [-530, 100, 0.07, -462, 96, 0.46, -428, -620], ease.out2],
];
const B = [
    [0, [-345, 52, -0.04, -292, 6, -0.9, -300, -404]],
    [470, [-356, 70, -0.1, -322, -70, -2.0, -302, -418]],
    ...hold(0, [-200, 88], 0.22, [-112, -70], [-104, -60], -128, -306),
    [980, [-266, 70, -0.14, -232, 40, 1.1, -196, -336], ease.inOut],
    ...hold(1, [-198, 86], 0.2, [-106, 22], [-98, 14], -120, -300),
    [1370, [-238, 60, -0.16, -208, -160, -2.2, -168, -312], ease.inOut],
    ...hold(2, [-156, 68], 0.22, [-88, -88], [-84, -84], -92, -266),
    [2060, [-520, 106, 0.1, -456, 86, 0.38, -416, -616], ease.out4],
    [3560, [-532, 102, 0.06, -466, 92, 0.42, -428, -624], ease.out2],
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

/** Where the two blades cross, or null. (Also used by the check script.) */
export function crossing(t) {
    const [[a, b], [c, d]] = [blade(pose(A, t, 1), 1), blade(pose(B, t, -1), 1)], r = [b[0] - a[0], b[1] - a[1]], s = [d[0] - c[0], d[1] - c[1]], q = r[0] * s[1] - r[1] * s[0];
    if (Math.abs(q) < 1e-6) return null;
    const u = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / q, v = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / q;
    return u >= 0 && u <= 1 && v >= 0 && v <= 1 ? [a[0] + r[0] * u, a[1] + r[1] * u] : null;
}
export const meets = MEET;

/** A real face in profile: brow, nose, lips, chin, one lit eye. Drawn in front of the hood. */
function face(c, h, f, look, col, lit) {
    const s = look.s || 1, at = (x, y) => [h[0] + f * x * s, h[1] + y * s];
    const shape = () => { c.beginPath(); c.moveTo(...at(4, -22)); c.quadraticCurveTo(...at(18, -21), ...at(20, -10)); c.lineTo(...at(19, -5)); c.quadraticCurveTo(...at(25, 1), ...at(28.5, 6)); c.quadraticCurveTo(...at(27, 9.5), ...at(21.5, 9)); c.lineTo(...at(24, 13)); c.lineTo(...at(21.5, 15.5)); c.lineTo(...at(23, 18.5)); c.quadraticCurveTo(...at(21, 20.5), ...at(21.5, 23)); c.quadraticCurveTo(...at(21, 30), ...at(12, 30)); c.quadraticCurveTo(...at(2, 27), ...at(-2, 14)); c.closePath(); };
    c.save(); c.translate(f * 2.6, -1.2); c.fillStyle = col; shape(); c.fill(); c.restore();
    const g = c.createLinearGradient(...at(-4, 0), ...at(27, 0)); g.addColorStop(0, look.skin); g.addColorStop(0.55, look.skin); g.addColorStop(1, lit); c.fillStyle = g; shape(); c.fill();
    c.strokeStyle = "rgba(0,0,0,0.75)"; c.lineWidth = 2.4 * s; c.beginPath(); c.moveTo(...at(8, -9)); c.lineTo(...at(19, -6)); c.moveTo(...at(14, 15)); c.lineTo(...at(21, 14.5)); c.stroke();
    c.fillStyle = "#f2f6ff"; c.beginPath(); c.ellipse(...at(15, -2), 3 * s, 1.5 * s, f * 0.15, 0, 7); c.fill();
}

export default {
    id: "film-saber-duel", dur: 3500, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const shake = after >= 0 ? 20 * Math.exp(-after / 95) : t > 1130 ? 8 * Math.exp(-(t - 1130) / 70) : t > 700 ? 7 * Math.exp(-(t - 700) / 70) : 0;
        const cam = { x: Math.sin(t * 0.0012) * 16, shake, y: keys(t, [[0, 40], [700, 50], [1130, 0], [HIT, -105], [HIT + 210, -90], [2250, 0]]),
            zoom: keys(t, [[0, 1.06], [700, 1.14], [1130, 1.12], [HIT + 40, 1.24, ease.in3], [HIT + 190, 1.24], [2170, 1.0, ease.out3], [3500, 1.03]]),
            roll: keys(t, [[0, -0.014], [1100, 0.024], [1660, -0.035], [2170, 0]]) };
        const on = seg(t, 120, 470, ease.out4) * (1 - seg(t, 3180, 3360, ease.in2)), dim = seg(t, 1770, 2070);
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
                const fg = figure(c, p, black ? { ...look, ...BLACK, hood: look.hood && "#000", hair: look.hair && "#000", d1: [look.d1[0] * 1.8, -3] } : look, f);
                if (!black) face(c, fg.head, f, look, look.rim, f > 0 ? "#5f95c8" : "#c25a5c");
            }
            for (const [p, K, f, , col, core] of both) {
                const [h, e] = blade(p, on), cs = Math.cos(p.ang), sn = Math.sin(p.ang);
                c.lineCap = "butt"; c.strokeStyle = "#8b95a3"; c.lineWidth = 11; c.beginPath(); c.moveTo(p.hand[0] - cs * 34, p.hand[1] - sn * 34); c.lineTo(h[0], h[1]); c.stroke();
                c.strokeStyle = "#20262f"; c.lineWidth = 12; c.beginPath(); c.moveTo(p.hand[0] - cs * 14, p.hand[1] - sn * 14); c.lineTo(p.hand[0] + cs * 12, p.hand[1] + sn * 12); c.stroke(); c.lineCap = "round";
                if (on <= 0.01) continue;
                for (const [k, a] of [[c, 0.3], [gg, 0.16]]) {      // the sweep: where the blade was a moment ago
                    k.save(); k.globalCompositeOperation = "lighter"; k.fillStyle = col;
                    let prev = [h, e];
                    for (let i = 1; i <= 6; i++) {
                        const q = blade(pose(K, Math.max(0, t - i * 10), f), on);
                        k.globalAlpha = a * (1 - i / 7); k.beginPath(); k.moveTo(...mix(prev[0], prev[1], 0.25)); k.lineTo(...prev[1]); k.lineTo(...q[1]); k.lineTo(...mix(q[0], q[1], 0.25)); k.fill();
                        prev = q;
                    }
                    k.restore();
                }
                S.beam((k) => { k.moveTo(h[0], h[1]); k.lineTo(e[0], e[1]); }, col, 13 * (0.94 + 0.06 * Math.sin(t * 0.09 + f)), 1, core);
                gg.save(); gg.strokeStyle = col; gg.globalAlpha = 0.5; gg.lineWidth = 60; gg.beginPath(); gg.moveTo(h[0], h[1]); gg.lineTo(e[0], e[1]); gg.stroke(); gg.restore();
            }
            for (const [t0, t1, y, k] of MEET.slice(0, 2)) {        // sparks fly from the exact point where the blades cross
                S.sparks({ t0, n: 60, x: 0, y, speed: [200, 1200], dir: -1.57, spread: 2.2, cols: ["#fff3d0", "#ffd27a", "#ffffff"], seed: 3 + y, floor: FLOOR + 14 });
                const p = crossing(t); if (p && t >= t0 - 12 && t < t1 + 40) S.flare(p[0], p[1], k * (1 - 0.45 * seg(t, t0, t1)), "#ffd9a0", 0.34);
            }
            S.sparks({ t0: HIT, n: 190, x: 0, y: -190, speed: [160, 1900], cols: ["#fff8f0", "#ffd27a", "#9fd0ff", "#ff9aa4"], seed: 5, life: [260, 1200], w: 4, floor: FLOOR + 16 });
            if (after >= 0) S.flare(0, -190, after < 34 ? 0.9 : 0.62 * Math.exp(-(after - 34) / 240), "#9cc4ff", after < 34 ? 0.8 : 0.62);
        });
        if (dim) { ctx.fillStyle = `rgba(2,4,10,${0.35 * dim})`; ctx.fillRect(-hw - 60, -560, S.w + 120, 1120); }
        S.cam(cam, 1.35, (c) => { for (let i = 0; i < 6; i++) S.puff(c, ((i * 331 + t * (0.03 + i * 0.006)) % (S.w + 700)) - hw - 350, 310 + (i % 3) * 66, 360, i % 2 ? "#5a86b0" : "#8a6f92", 0.2, 80); });
        for (let i = 0; i < 34 * S.I; i++) {                        // embers
            const x = (hash(i) - 0.5) * S.w, y = 480 - ((t * (0.05 + hash(i + 50) * 0.14) + hash(i + 9) * 1000) % 1000);
            S.puff(ctx, x + Math.sin(t * 0.002 + i) * 18, y, 3 + hash(i + 3) * 5, i % 2 ? "#ffb27a" : "#9cc9ff", 0.5 * seg(t, 600, 1500));
        }
        S.bloom(after >= 0 && after < 300 ? 0.85 : 1.1);
        if (t > HIT + 80) title(S, t);
        S.flash(after >= 0 && after < 260 ? 0.4 * Math.exp(-after / 60) : 0, "#dfe9ff");
        S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** The word is cut in two halves along the clash line; the halves slide shut and the seam cools. */
function title(S, t) {
    const { ctx, g } = S, a = 0.06, W = S.w * 0.46, wd = { size: 112, track: 1.9, w: 20 }, Y = -Math.min(500, S.w / 4.78) + 92;
    const inK = seg(t, HIT + 110, HIT + 370, ease.outExpo), out = 1 - seg(t, 3230, 3450), off = (1 - inK) * 300, heat = 1 - seg(t, HIT + 370, HIT + 1100);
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
    const X = W * 1.1 * seg(t, HIT + 80, HIT + 310, ease.outExpo);
    S.both((c) => {                                                 // the glowing cut
        c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = out * heat;
        const lg = c.createLinearGradient(-X, 0, X, 0); lg.addColorStop(0, rgba("#1a8cff", 0)); lg.addColorStop(0.3, "#8fc4ff"); lg.addColorStop(0.5, "#ffffff"); lg.addColorStop(0.7, "#ff9c62"); lg.addColorStop(1, rgba("#ff2438", 0));
        c.strokeStyle = lg; c.lineWidth = 2 + 5 * heat; c.beginPath(); c.moveTo(-X, Y + X * a); c.lineTo(X, Y - X * a); c.stroke(); c.restore();
    });
    S.bloom(0.9);
}
