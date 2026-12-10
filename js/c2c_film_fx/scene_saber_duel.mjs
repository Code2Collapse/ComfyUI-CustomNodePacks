/** Saber duel: foggy hall, two fencers of our own (a coated wanderer, a crested knight), three exchanges and an overhead lock where the blades really cross, then a face-off under the title. */
import { TAU, clamp, ease, hash, ik, keys, lerp, mix, rgba, seg } from "./lib.mjs";

const FLOOR = 250, BLUE = "#1a8cff", RED = "#ff2438", HIT = 1560, LEN = 305;
/* Every exchange has one point where both blades cross. The blade angle at that moment is worked out from the hand to that
 * point, so the two blades always meet there: [from, to, point y, strength]. */
const MEET = [[560, 660, -84, 0.6], [890, 985, 64, 0.55], [1220, 1310, -120, 0.65], [HIT, HIT + 190, -196, 1]];
const aim = (h, y) => Math.atan2(y - h[1], -h[0]);
const hold = (i, hip, lean, h1, h2, f1, f2) => MEET[i].slice(0, 2).map((t, n) => { const h = n ? h2 : h1; return [t, [...hip, lean, ...h, aim(h, MEET[i][2]), f1, f2], n ? ease.out2 : ease.inOutExpo]; });
// key = [hipX, hipY, lean, handX, handY, bladeAngle, foot1X, foot2X]; x grows towards the opponent
const A = [
    [0, [-372, 60, -0.04, -304, 14, -1.0, -300, -436]],
    [330, [-372, 70, -0.1, -352, -62, -2.55, -304, -440]],
    ...hold(0, [-292, 86], 0.16, [-196, -32], [-186, -34], -212, -384),
    [760, [-316, 78, 0, -262, 18, -2.2, -236, -400], ease.inOut],
    ...hold(1, [-288, 92], 0.14, [-192, -2], [-182, 2], -206, -384),
    [1090, [-320, 74, -0.08, -300, -66, -2.6, -240, -406], ease.inOut],
    ...hold(2, [-284, 84], 0.18, [-184, -50], [-174, -52], -200, -380),
    [1430, [-300, 76, -0.1, -272, -92, -2.65, -222, -392], ease.inOut],
    ...hold(3, [-236, 78], 0.22, [-144, -112], [-136, -108], -156, -338),
    [2060, [-566, 84, 0.1, -456, 10, -0.16, -480, -660], ease.out4],
    [3560, [-534, 80, 0.12, -424, 4, -0.2, -450, -634], (k) => k],
];
const B = [
    [0, [-372, 58, -0.02, -306, 26, -0.8, -300, -440]],
    [330, [-374, 74, -0.08, -344, -54, -2.5, -304, -446]],
    ...hold(0, [-288, 82], 0.14, [-192, -46], [-184, -44], -208, -384),
    [760, [-318, 80, -0.06, -292, -58, -2.6, -238, -406], ease.inOut],
    ...hold(1, [-286, 90], 0.16, [-190, -8], [-182, -4], -206, -382),
    [1090, [-318, 78, 0, -262, 24, -2.15, -238, -404], ease.inOut],
    ...hold(2, [-282, 82], 0.16, [-180, -42], [-172, -46], -200, -378),
    [1430, [-302, 72, -0.12, -270, -98, -2.6, -224, -396], ease.inOut],
    ...hold(3, [-234, 76], 0.2, [-146, -104], [-138, -102], -156, -340),
    [2060, [-568, 82, 0.08, -462, -2, -0.1, -482, -664], ease.out4],
    [3560, [-536, 78, 0.1, -430, -6, -0.14, -452, -638], (k) => k],
];
const LOOK_A = { dark: "#0a121d", mid: "#1a2a3d", lit: "#3d5f80", cloth: "#16212f", clothLit: "#41627f", skin: "#7d6a5e", rim: "#8ccaff", s: 1.02 };
const LOOK_B = { dark: "#0c0709", mid: "#23131a", lit: "#54222b", cloth: "#14090d", clothLit: "#58202a", rim: "#ff8d8f", knight: true, s: 1.08 };

const pose = (K, t, f) => {
    const [hx, hy, lean, ax, ay, ang, f1, f2] = keys(t, K);
    const a = f > 0 ? ang : Math.PI - ang, hand = [f * ax, ay];
    return { hip: [f * hx, hy - 8], lean: f * lean, hand, hand2: [hand[0] - Math.cos(a) * 21, hand[1] - Math.sin(a) * 21], foot: [f * f1, FLOOR - 8], foot2: [f * (f2 - 26), FLOOR - 14], ang: a };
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

/* ---- the fencers ---- */
function blob(c, P) {
    const n = P.length; c.moveTo((P[n - 1][0] + P[0][0]) / 2, (P[n - 1][1] + P[0][1]) / 2);
    for (let i = 0; i < n; i++) { const q = P[(i + 1) % n]; c.quadraticCurveTo(P[i][0], P[i][1], (P[i][0] + q[0]) / 2, (P[i][1] + q[1]) / 2); }
    c.closePath();
}
/** A limb with muscle: prof = [[place 0..1, width on one side, width on the other], ...]. */
function flesh(c, a, b, prof, s) {
    const dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy) || 1, nx = (dy / d) * s, ny = (-dx / d) * s, P = [];
    for (const [k, w] of prof) P.push([a[0] + dx * k + nx * w, a[1] + dy * k + ny * w]);
    for (let i = prof.length - 1; i >= 0; i--) { const [k, , w] = prof[i]; P.push([a[0] + dx * k - nx * w, a[1] + dy * k - ny * w]); }
    blob(c, P);
}
/**
 * One fencer. All shapes of a group get the blade light behind them first and their own colour after, so only the outer
 * edge that faces the blades is lit. p = pose(), f = +1 looks right, glow = how bright the blades are.
 */
function fencer(c, p, L, f, glow) {
    const s = L.s, hip = p.hip, u = [Math.sin(p.lean), -Math.cos(p.lean)], sd = [-u[1] * f, u[0] * f];
    const at = (o, x, y) => [o[0] + (sd[0] * x + u[0] * y) * s, o[1] + (sd[1] * x + u[1] * y) * s];            // x forward, y up the spine
    const ramp = (a, b) => { const g = c.createLinearGradient(hip[0] - f * 70, 0, hip[0] + f * 130, 0); g.addColorStop(0, a); g.addColorStop(0.35, a); g.addColorStop(1, b); return g; };
    const dark = ramp(L.dark, L.mid), body = ramp(L.dark, L.lit), boot = ramp(L.dark, L.mid), cloth = ramp(L.cloth, L.clothLit);
    const group = (list, k = 1) => {
        c.save(); c.translate(f * 2.6 * k, -1.4 * k); c.globalAlpha *= 0.25 + 0.7 * glow; c.fillStyle = L.rim; for (const [path] of list) { c.beginPath(); path(); c.fill(); } c.restore();
        for (const [path, fill] of list) { c.fillStyle = fill; c.beginPath(); path(); c.fill(); }
    };
    const chest = at(hip, 2, 92), neck = at(hip, 5, 122), head = [neck[0] + f * 9 * s, neck[1] - 32 * s], lag = p.hem || [0, 0], w = p.wind || 0;
    const THIGH = [[-0.12, 24, 22], [0.1, 31, 30], [0.5, 27, 27], [0.95, 19, 19], [1.08, 13, 13]], BOOT = [[-0.1, 15, 15], [0.06, 20, 20], [0.3, 18, 22], [0.7, 13, 14], [1, 14, 14]];
    const leg = (foot, o, col, boot) => {
        const h = at(hip, o, -4), j = ik(h, foot, 106 * s, 100 * s, -f), e = j.end, w2 = (x, y) => [e[0] + f * x * s, e[1] + y * s];
        return [[() => flesh(c, j.mid, e, BOOT, s), boot], [() => blob(c, [w2(-18, -14), w2(8, -18), w2(26, -4), w2(46, 4), w2(47, 15), w2(-20, 15)]), boot], [() => flesh(c, h, j.mid, THIGH, s), col]];
    };
    const arm = (hand, o, col) => {                                 // wide sleeve, then a bound wrist
        const sh = at(chest, o, 14), j = ik(sh, hand, 66 * s, 68 * s, f), m = mix(j.mid, j.end, 0.6);
        return { sh, j, parts: [[() => flesh(c, mix(j.mid, j.end, 0.35), j.end, [[0, 11, 11], [0.6, 9, 9], [1, 8, 8]], s), dark], [() => flesh(c, sh, j.mid, [[-0.2, 17, 17], [0.1, 23, 22], [0.6, 19, 19], [1.05, 16, 17]], s), col], [() => flesh(c, j.mid, m, [[-0.15, 15, 15], [0.3, 17, 19], [0.9, 17, 26], [1.04, 14, 24]], s), col]] };
    };
    const back = at(chest, -26, 24), front = at(chest, 8, 30), hem = FLOOR - (L.knight ? 4 : 34), hx = hip[0] - f * (92 + lag[0]) * s;
    group([[() => {                                                 // cape to the floor (knight) or short travelling cloak
        c.moveTo(...front); c.lineTo(...back); c.bezierCurveTo(back[0] - f * 34 * s, back[1] + 80, hx - f * 14, hem - 120, hx + w * 10, hem + lag[1] * 0.6);
        for (let i = 1; i <= 4; i++) { const k = i / 4, x = lerp(hx, hip[0] - f * 4, k); c.quadraticCurveTo(x + f * 16, hem + lag[1] * 0.6 * (1 - k) - 16, x, hem + lag[1] * 0.6 * (1 - k) + Math.sin(i * 2 + w * 3) * 5); }
        c.bezierCurveTo(hip[0] + f * 10, hip[1] + 30, front[0] + f * 8, front[1] + 70, ...front);
    }, cloth]], 0.7);
    c.strokeStyle = "rgba(0,0,0,0.4)"; c.lineWidth = 3; c.beginPath();
    for (const k of [0.3, 0.62]) { c.moveTo(lerp(back[0], front[0], k * 0.4), back[1] + 40); c.quadraticCurveTo(lerp(back[0] - f * 30, hip[0], k), hip[1], lerp(hx, hip[0], k), hem - 14); } c.stroke();
    const far = arm(p.hand2, -10, dark), near = arm(p.hand, 4, body), q = (x, y) => at(hip, x, y);
    const sk = (x, y) => [hip[0] + f * x * s - f * lag[0] * 0.25, hip[1] + y * s];
    group([...leg(p.foot2, -8, dark, dark), ...far.parts]);
    group([
        ...leg(p.foot, 6, dark, boot),
        [() => blob(c, [q(26, 10), sk(36, 34), sk(44, 84), sk(26, 92), sk(6, 80), sk(-18, 94), sk(-42, 84), sk(-32, 30), q(-26, 10), q(0, 18)]), cloth],                // skirt of the tunic
        [() => blob(c, [q(24, 2), q(22, 34), q(34, 78), q(32, 104), q(18, 122), q(-14, 124), q(-34, 108), q(-34, 76), q(-22, 36), q(-25, 0)]), body],
        [() => flesh(c, at(hip, 2, 112), head, [[0, 15, 15], [0.6, 12, 12], [1, 12, 12]], s), dark],
    ]);
    c.lineCap = "butt"; c.strokeStyle = L.dark; c.lineWidth = 13 * s; c.beginPath(); c.moveTo(...q(-25, 12)); c.lineTo(...q(25, 12)); c.stroke();
    c.strokeStyle = rgba(L.rim, 0.5 * glow + 0.2); c.lineWidth = 2.5; c.beginPath(); c.moveTo(...q(8, 18)); c.lineTo(...q(24, 18)); c.stroke(); c.lineCap = "round";
    const H = (x, y) => [head[0] + f * x * s, head[1] + y * s];
    if (L.knight) {
        c.strokeStyle = "rgba(0,0,0,0.55)"; c.lineWidth = 4; for (const y of [52, 70, 88]) { c.beginPath(); c.moveTo(...q(-20, y)); c.quadraticCurveTo(...q(8, y - 10), ...q(32, y + 2)); c.stroke(); }   // breast plates
        const tip = w * 8;
        group([
            [() => blob(c, [H(10, -34), H(-8, -56), H(-44, -60), H(-82, -34 + tip), H(-92, 6 + tip), H(-66, -14), H(-40, -18), H(-28, 10), H(-14, -10)]), cloth],                       // tall swept crest
            [() => blob(c, [H(12, -32), H(27, -14), H(28, 2), H(32, 12), H(23, 22), H(16, 36), H(-6, 34), H(-26, 26), H(-29, 0), H(-20, -28), H(-2, -38)]), body],                    // closed helm with a beak
            [() => blob(c, [H(4, 24), H(18, 30), H(14, 46), H(-30, 46), H(-32, 26)]), dark],
        ]);
        c.strokeStyle = "#050203"; c.lineWidth = 10 * s; c.beginPath(); c.moveTo(...H(28, -2)); c.lineTo(...H(0, -5)); c.stroke();
        c.strokeStyle = "#ffd9a8"; c.lineWidth = 3 * s; c.beginPath(); c.moveTo(...H(26, -2)); c.lineTo(...H(7, -4)); c.stroke();
        c.strokeStyle = "rgba(0,0,0,0.6)"; c.lineWidth = 2.5; for (const x of [12, 18, 24]) { c.beginPath(); c.moveTo(...H(x, 9)); c.lineTo(...H(x - 3, 20)); c.stroke(); }
    } else {
        const skin = c.createLinearGradient(...H(-8, 0), ...H(28, 0)); skin.addColorStop(0, "#1c1a1e"); skin.addColorStop(1, mix3(L.skin, glow));
        group([[() => { c.moveTo(...H(-10, -20)); c.lineTo(...H(8, -26)); c.quadraticCurveTo(...H(20, -22), ...H(21, -9)); c.lineTo(...H(20, -4)); c.quadraticCurveTo(...H(26, 2), ...H(29, 7)); c.quadraticCurveTo(...H(27, 10), ...H(22, 10)); c.lineTo(...H(24, 14)); c.lineTo(...H(22, 17)); c.lineTo(...H(23, 20)); c.quadraticCurveTo(...H(22, 32), ...H(10, 32)); c.quadraticCurveTo(...H(-4, 26), ...H(-12, 12)); c.closePath(); }, skin]]);
        c.fillStyle = "#0b0a0d"; c.beginPath(); blob(c, [H(22, 14), H(25, 22), H(20, 34), H(6, 35), H(-6, 22), H(-8, 4), H(0, 8), H(10, 22)]); c.fill();                           // short beard
        c.strokeStyle = "#0b0a0d"; c.lineWidth = 3.4 * s; c.beginPath(); c.moveTo(...H(9, -9)); c.lineTo(...H(20, -7)); c.stroke(); c.fillStyle = "#eef6ff"; c.beginPath(); c.ellipse(...H(16, -2), 3.1 * s, 1.7 * s, 0, 0, TAU); c.fill();
        group([
            [() => blob(c, [H(18, -18), H(22, -28), H(6, -38), H(-18, -34), H(-30, -14), H(-27, 8), H(-16, 16), H(-9, 2), H(-4, -12), H(6, -18)]), "#15100f"],                     // short hair
            [() => blob(c, [H(14, 34), H(16, 48), H(-12, 56), H(-48, 48), H(-56, 26), H(-40, 12), H(-24, 18), H(-8, 34)]), cloth],                                                 // hood down on the shoulders
        ]);
    }
    group(near.parts);
    if (L.knight) group([[() => { const o = near.sh, g = (x, y) => [o[0] + f * x * s, o[1] + y * s]; blob(c, [g(26, 14), g(24, -12), g(4, -28), g(-30, -22), g(-44, 4), g(-24, 10), g(0, 8)]); }, body], [() => { const o = near.sh, g = (x, y) => [o[0] + f * x * s, o[1] + y * s]; blob(c, [g(28, 30), g(27, 12), g(0, 6), g(-30, 12), g(-30, 26), g(0, 22)]); }, cloth]]);
    // the grip: a metal hilt with both hands stacked on it
    const cs = Math.cos(p.ang), sn = Math.sin(p.ang), on = (x, y) => [p.hand[0] + cs * x - sn * y, p.hand[1] + sn * x + cs * y];
    c.lineCap = "butt"; for (const [a, b, lw, col] of [[-42, 27, 14, "#20262f"], [-40, 25, 10, "#9aa5b4"], [-40, 25, 3, "#e8eef6"], [-42, -34, 15, "#5b6572"], [14, 27, 16, "#5b6572"]]) { c.strokeStyle = col; c.lineWidth = lw; c.beginPath(); c.moveTo(...on(a, 0)); c.lineTo(...on(b, 0)); c.stroke(); } c.lineCap = "round";
    for (const [x, col] of [[-21, dark], [2, body]]) { group([[() => blob(c, [on(x - 11, -10), on(x + 9, -11), on(x + 11, 10), on(x - 10, 11)]), col]], 0.6); c.strokeStyle = "rgba(0,0,0,0.5)"; c.lineWidth = 1.6; c.beginPath(); for (const i of [-4, 2]) { c.moveTo(...on(x + i, -8)); c.lineTo(...on(x + i, 4)); } c.stroke(); }
}
const mix3 = (hex, k) => { const n = parseInt(hex.slice(1), 16), v = [n >> 16, (n >> 8) & 255, n & 255].map((x) => Math.round(x * (0.45 + 0.55 * k))); return `rgb(${v})`; };

export default {
    id: "film-saber-duel", dur: 3500, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const last = MEET.filter((m) => t >= m[0]).pop(), shake = last ? (last[0] === HIT ? 18 : 7) * Math.exp(-(t - last[0]) / 80) : 0;
        const cam = { x: Math.sin(t * 0.0012) * 16, shake, y: keys(t, [[0, 0], [330, -46], [1220, -50], [HIT, -56], [HIT + 210, -36], [2250, -14], [3500, -10]]),
            zoom: keys(t, [[0, 1.04], [330, 0.93], [1300, 0.94], [HIT + 40, 1.12, ease.in3], [HIT + 190, 1.12], [2170, 0.98, ease.out3], [3500, 1.04, (k) => k]]),
            roll: keys(t, [[0, -0.014], [900, 0.02], [1640, -0.028], [2170, 0]]) };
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
                const m = (q) => [q[0], FLOOR + 10 + (FLOOR - q[1]) * 0.2];      // the wet floor mirrors the whole blade, flattened
                c.save(); c.globalCompositeOperation = "lighter"; c.strokeStyle = col; c.lineCap = "butt"; for (const [lw, al] of [[30, 0.07], [17, 0.1], [7, 0.16]]) { c.globalAlpha = al * on; c.lineWidth = lw; c.beginPath(); c.moveTo(...m(h)); c.lineTo(...m(e)); c.stroke(); } c.restore();
                S.puff(c, p.hip[0], FLOOR + 4, 170, "#000000", 0.85, 20);
            }
            for (const [p, K, f, look] of both) {                   // cloth lags behind the hips
                const q = pose(K, Math.max(0, t - 110), f), v = clamp((p.hip[0] - q.hip[0]) * f / 60, -1.4, 1.4);
                p.hem = [v * 50, -Math.abs(v) * 34]; p.wind = Math.sin(t * 0.005 + f) * 0.5;
                fencer(c, p, look, f, on * (last ? 1 - 0.15 * seg(t - last[0], 0, 300) : 0.8));
            }
            for (const [p, K, f, , col, core] of both) {
                const [h, e] = blade(p, on);
                if (on <= 0.01) continue;
                for (const [k, a] of [[c, 0.026], [gg, 0.012]]) {   // the sweep: nested thin layers add up to a smooth fade
                    k.save(); k.globalCompositeOperation = "lighter"; k.globalAlpha = a; k.fillStyle = col;
                    const tips = [], roots = [];
                    for (let i = 0; i <= 11; i++) { const q = blade(pose(K, Math.max(0, t - i * 5), f), on); tips.push(q[1]); roots.unshift(mix(q[0], q[1], 0.35 + 0.05 * i)); if (i < 2) continue; k.beginPath(); [...tips, ...roots].forEach((v, n) => (n ? k.lineTo(...v) : k.moveTo(...v))); k.fill(); }
                    k.restore();
                }
                S.beam((k) => { k.moveTo(h[0], h[1]); k.lineTo(e[0], e[1]); }, col, 13 * (0.94 + 0.06 * Math.sin(t * 0.09 + f)), 1, core);
                gg.save(); gg.strokeStyle = col; gg.globalAlpha = 0.5; gg.lineWidth = 60; gg.beginPath(); gg.moveTo(h[0], h[1]); gg.lineTo(e[0], e[1]); gg.stroke(); gg.restore();
            }
            for (const [t0, t1, y, k] of MEET.slice(0, 3)) {        // sparks fly from the exact point where the blades cross
                S.sparks({ t0, n: 60, x: 0, y, speed: [200, 1200], dir: -1.57, spread: 2.2, cols: ["#fff3d0", "#ffd27a", "#ffffff"], seed: 3 + y, floor: FLOOR + 14 });
                const p = crossing(t); if (p && t >= t0 - 12 && t < t1 + 40) S.flare(p[0], p[1], k * (1 - 0.45 * seg(t, t0, t1)), "#ffd9a0", 0.34);
            }
            S.sparks({ t0: HIT, n: 190, x: 0, y: MEET[3][2], speed: [160, 1700], cols: ["#fff8f0", "#ffd27a", "#9fd0ff", "#ff9aa4"], seed: 5, life: [260, 1200], w: 4, floor: FLOOR + 16 });
            if (after >= 0) S.flare(0, MEET[3][2], after < 34 ? 0.85 : 0.6 * Math.exp(-(after - 34) / 200), "#9cc4ff", 0.42);
        });
        if (dim) { ctx.fillStyle = `rgba(2,4,10,${0.16 * dim})`; ctx.fillRect(-hw - 60, -560, S.w + 120, 1120); }
        S.cam(cam, 1.35, (c) => { for (let i = 0; i < 6; i++) S.puff(c, ((i * 331 + t * (0.03 + i * 0.006)) % (S.w + 700)) - hw - 350, 310 + (i % 3) * 66, 360, i % 2 ? "#5a86b0" : "#8a6f92", 0.2, 80); });
        for (let i = 0; i < 34 * S.I; i++) {                        // embers
            const x = (hash(i) - 0.5) * S.w, y = 480 - ((t * (0.05 + hash(i + 50) * 0.14) + hash(i + 9) * 1000) % 1000);
            S.puff(ctx, x + Math.sin(t * 0.002 + i) * 18, y, 3 + hash(i + 3) * 5, i % 2 ? "#ffb27a" : "#9cc9ff", 0.5 * seg(t, 600, 1500));
        }
        S.bloom(after >= 0 && after < 300 ? 0.8 : 1);
        if (t > HIT + 80) title(S, t);
        S.flash(after >= 0 && after < 260 ? 0.1 * Math.exp(-after / 60) : 0, "#dfe9ff");
        S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** The word is cut in two halves along the clash line; they slide shut, the seam cools, and each blade lights its own side. */
function title(S, t) {
    const { ctx, g } = S, a = 0.05, W = S.w * 0.47, top = Math.min(500, S.w / 4.78), wd = { size: Math.min(106, top * 0.32), track: 2.2 }, Y = -top + 128;
    const inK = seg(t, HIT + 110, HIT + 370, ease.outExpo), out = 1 - seg(t, 3230, 3450), off = (1 - inK) * 300, heat = 1 - seg(t, HIT + 370, HIT + 1000);
    const half = (c, up, fn) => {
        const q = up ? -1 : 1;
        c.save(); c.translate(up ? off : -off, Y + q * (1 - inK) * 24); c.beginPath(); c.moveTo(-W, 200 * q); c.lineTo(W, 200 * q); c.lineTo(W, -W * a); c.lineTo(-W, W * a); c.closePath(); c.clip(); fn(c); c.restore();
    };
    const im = S.bake("word", S.w, 260, (k) => {                    // forged letters: dark body, side light blue and red, pale steel face
        for (let i = 12; i > 0; i--) { k.save(); k.translate(0, i * 1.1); S.word(k, { ...wd, w: 31, col: i > 10 ? "#000004" : "#171b24" }); k.restore(); }
        const e = k.createLinearGradient(-S.w * 0.4, 0, S.w * 0.4, 0); e.addColorStop(0, "#1a8cff"); e.addColorStop(0.46, "#bfe0ff"); e.addColorStop(0.54, "#ffd0cc"); e.addColorStop(1, "#ff2438"); S.word(k, { ...wd, w: 31, col: e });
        S.word(k, { ...wd, w: 25, col: "#0b0d13" });
        const m = k.createLinearGradient(0, -62, 0, 62); for (const [p, v] of [[0, "#ffffff"], [0.46, "#b9c6d8"], [0.5, "#5d6b80"], [0.56, "#e4ebf5"], [1, "#8c9bb2"]]) m.addColorStop(p, v); S.word(k, { ...wd, w: 20, col: m });
    });
    ctx.save(); ctx.globalAlpha = inK * out; for (const up of [true, false]) half(ctx, up, (c) => c.drawImage(im, -S.hw, -130, S.w, 260)); ctx.restore();
    if (heat > 0) { ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.globalAlpha = inK * heat * 0.8; for (const up of [true, false]) half(ctx, up, (c) => S.word(c, { ...wd, w: 20, col: "#ff7a2a" })); ctx.restore(); }
    g.save(); g.globalAlpha = inK * out * (0.14 + heat * 0.5);
    for (const up of [true, false]) half(g, up, (c) => S.word(c, { ...wd, w: 24, col: heat > 0.4 ? "#ff8a3a" : "#6f9fe0" }));
    g.restore();
    const X = W * 1.05 * seg(t, HIT + 80, HIT + 260, ease.outExpo), line = 1 - seg(t, HIT + 190, HIT + 400);
    if (line > 0) S.both((c) => {                                   // the cut itself: gone before the word is read
        c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = line;
        const lg = c.createLinearGradient(-X, 0, X, 0); lg.addColorStop(0, rgba("#1a8cff", 0)); lg.addColorStop(0.5, "#ffffff"); lg.addColorStop(1, rgba("#ff2438", 0));
        c.strokeStyle = lg; c.lineWidth = 2 + 5 * line; c.beginPath(); c.moveTo(-X, Y + X * a); c.lineTo(X, Y - X * a); c.stroke(); c.restore();
    });
    S.bloom(0.8);
}
