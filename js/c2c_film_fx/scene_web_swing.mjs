/**
 * Rooftop swing: our own masked hero (helmet with one wrap-round visor, split tail streamers, chevron suit) waits low on a
 * ledge in front of the sun, dives into open sky, swings from tower to tower on a grapple cable, then hangs under the
 * title board, which rocks in the upper middle. Printed-comic finish: dot screens and slightly shifted inks. Two suits; one is picked for each play.
 */
import { TAU, clamp, ease, hash, ik, keys, lerp, rgba, seg } from "./lib.mjs";

const HIT = 2200, JUMP = 540, CATCH = 1080, LET = 1580, CATCH2 = 1750, END = 3920, SC = 1.25;                    // SC = body size
const INK = "#120a26", PINK = "#ff3d7f", CYAN = "#22dbe8", GOLD = "#ffc247";
const SUITS = [
    { base: "#2b2a4c", dark: "#171530", lite: "#50508a", plate: "#ff9a2e", plate2: "#c85a1c", boot: "#ffb347", visor: "#9ffcff", glow: "#22dbe8", tail: "#ff9a2e", rim: "#ff7fa6", rim2: "#35d9ee" },
    { base: "#e9dcc6", dark: "#a58f86", lite: "#fff8e8", plate: "#0f8f8c", plate2: "#0a5a64", boot: "#12706f", visor: "#ffe27a", glow: "#ffb13d", tail: "#12a39c", rim: "#ffb27f", rim2: "#58e6ee" },
];
/* A pose is measured from the hips: [torso, spine, head, near hand x y, far hand x y, near foot x y, far foot x y, near / far foot angle] */
const CROUCH = [0.98, 0.34, -0.1, 74, 46, -96, -34, 20, 42, 118, 42, 0, 0];
const COIL = [1.22, 0.2, -0.05, -76, -30, -92, -12, 6, 42, 96, 42, 0, 0];
const SPREAD = [0.04, -0.3, -0.5, -104, -118, 106, -150, -86, 128, 74, 128, 1.0, 0.7];
const DIVE = [0.02, -0.06, -0.3, -64, 18, 84, -34, -24, 166, 26, 138, 1.4, 1.3];
const REACH = [0.12, -0.16, -0.2, 30, -206, -78, -96, -78, 138, 24, 138, 1.2, 1.0];
const LOW = [0.3, 0.2, 0.1, 20, -205, -70, -66, 66, 46, 84, 20, 0.7, 0.8];
const APEX = [-0.3, 0.16, 0.4, 0, -203, -96, -92, 150, 34, -38, 158, -0.5, 0.9];
const TRAIL = [0.2, -0.24, 0.1, 20, -206, -92, -52, -96, 120, 92, 92, 1.5, 0.5];
const TUCK = [0.62, 0.5, 0.7, 74, 34, 92, 20, 46, 36, 66, 26, 0.9, 0.9];
const EASY = [-0.1, -0.06, 0.1, 44, -200, -92, -58, 8, 170, 64, 98, 1.0, 1.15];

const A1 = [-470, -720], A2 = [860, -760], LEN = 620, LEDGE = -660, START = [-1244, LEDGE - 54 * SC];
const turn = (p, r) => [p[0] * Math.cos(r) - p[1] * Math.sin(r), p[0] * Math.sin(r) + p[1] * Math.cos(r)];
const swing = (A, th, pose) => {                                    // hang the body under a hand that rides the circle
    const hand = [A[0] + Math.sin(th) * LEN, A[1] + Math.cos(th) * LEN], rot = -th * 0.9, o = turn([pose[3] * SC, pose[4] * SC], rot);
    return { hip: [hand[0] - o[0], hand[1] - o[1]], rot, pose, line: A };
};
const arc = (k, a, b) => lerp(a, b, k * 0.35 + 0.65 * (1 - Math.cos(Math.PI * k)) / 2);
const bez = (a, b, c, d, k) => a.map((_, i) => (1 - k) ** 3 * a[i] + 3 * k * (1 - k) ** 2 * b[i] + 3 * k * k * (1 - k) * c[i] + k ** 3 * d[i]);
const s1 = (t) => swing(A1, arc(seg(t, CATCH, LET), -1.02, 0.94), keys(t, [[CATCH, REACH], [CATCH + 240, LOW], [LET - 40, APEX, ease.out2]]));
const s2 = (t) => swing(A2, arc(seg(t, CATCH2, HIT + 60), -0.96, 0.9), keys(t, [[CATCH2, REACH], [CATCH2 + 200, TRAIL], [HIT + 40, APEX, ease.out2]]));
const IN1 = s1(CATCH), OUT1 = s1(LET), IN2 = s2(CATCH2);

function state(t) {
    if (t < JUMP) {
        const k = seg(t, 360, JUMP);
        return { hip: [START[0] + 16 * k, START[1] + Math.sin(t * 0.004) * 1.5 + 6 * Math.sin(Math.PI * 0.5 * k)], rot: 0, pose: keys(t, [[360, CROUCH], [JUMP, COIL]]) };
    }
    if (t < CATCH) {                                                // out from the ledge, a still moment at the top, then head first
        const k = keys(t, [[JUMP, 0], [740, 0.4, ease.out2], [930, 0.56, (x) => x], [CATCH, 1, (x) => 0.5 * x + 0.5 * x * x]]);
        return { hip: bez([START[0] + 16, START[1] + 6], [-1120, -1330], [-1010, -1010], IN1.hip, k), rot: keys(t, [[JUMP, 0.1], [740, 1.2, ease.out2], [880, 1.42], [985, 2.2], [CATCH, IN1.rot, ease.inOut]]),
            pose: keys(t, [[JUMP, COIL], [690, SPREAD, ease.out3], [890, SPREAD], [980, DIVE], [CATCH, REACH]]), shot: seg(t, 980, CATCH, ease.out3), line: t > 978 ? A1 : null };
    }
    if (t < LET) return s1(t);
    if (t < CATCH2) {
        const k = seg(t, LET, CATCH2);
        return { hip: bez(OUT1.hip, [OUT1.hip[0] + 110, OUT1.hip[1] - 120], [IN2.hip[0] - 120, IN2.hip[1] - 150], IN2.hip, k), rot: lerp(OUT1.rot, IN2.rot - TAU, k * k * (3 - 2 * k)),
            pose: keys(t, [[LET, APEX], [LET + 60, TUCK], [CATCH2 - 50, TUCK], [CATCH2, REACH]]), shot: seg(t, CATCH2 - 80, CATCH2, ease.out3), line: A2 };
    }
    return s2(t);
}

export default {
    id: "film-web-swing", dur: END, hit: HIT, hold: 60, variant: null,
    draw(S, t) {
        const { ctx } = S, after = t - HIT;
        if (S._suit === undefined) S._suit = this.variant ?? (Math.random() < 0.5 ? 0 : 1);
        const L = SUITS[S._suit], tt = Math.min(t, HIT + 60);
        const m = [0, 0]; let n = 0;                                // the camera follows a smoothed path, a little behind
        for (let i = -3; i <= 2; i++) { const h = state(clamp(tt + i * 55, 0, HIT + 60)).hip, w = 4 - Math.abs(i); m[0] += h[0] * w; m[1] += h[1] * w; n += w; }
        const lead = keys(t, [[0, [170, -40]], [JUMP, [150, -30]], [830, [120, 10]], [CATCH + 20, [260, 110]], [LET, [-230, 60]], [CATCH2 + 40, [230, 70]], [HIT, [-90, 20]]]);
        const cam = { x: m[0] / n + lead[0], y: m[1] / n + lead[1], zoom: keys(t, [[0, 1.6], [JUMP, 1.44], [860, 1.16], [1300, 1.04], [LET, 1.1], [HIT, 1.16], [2700, 1.02]]),
            roll: keys(t, [[0, 0.02], [JUMP, -0.02], [880, 0.12], [1300, -0.03], [LET, 0.06], [CATCH2 + 180, -0.03], [2500, 0]]), shake: after >= 0 ? 12 * Math.exp(-after / 110) : 0 };
        if (after > 0) { cam.x += 46 * (1 - Math.exp(-after / 500)); cam.y = lerp(cam.y, -150, seg(after, 0, 700, ease.inOut)); }
        if (t < JUMP) panel(S);                                     // painted ahead, so the hit does not stutter
        city(S, cam, t);
        S.cam(cam, 1, (c) => towers(S, c));
        if (after < 40) S.cam(cam, 1, () => {
            const q = state(t);
            if (t > 960) for (const [d, col, a] of [[52, PINK, 0.2], [28, CYAN, 0.26]]) ghost(S, state(t - d), L, t, col, a * seg(t, 960, 1060) * (1 - seg(t, LET - 30, LET + 20) + seg(t, CATCH2 + 50, CATCH2 + 120)));   // fast move: two clean shifted inks
            const hand = handOf(q), k = q.line ? q.shot ?? 1 : 0;
            if (k > 0) { cable(S, [lerp(hand[0], q.line[0], k), lerp(hand[1], q.line[1], k)], hand, t, L); if (k > 0.97) S.both((c) => S.puff(c, ...q.line, 34, L.glow, 0.8)); }
            hero(ctx, q, L, t); visorGlow(S, q, L, t);
        });
        speed(S, t);
        if (after >= 0) burst(S, after);
        if (after > 40) board(S, t, L);
        S.bloom(0.75);
        for (let i = 0; i < 30 * S.I && after >= 0; i++) {           // paper scraps
            const s = after / 1000, x = (hash(i) - 0.5) * S.w * 1.1 + Math.sin(t * 0.004 + i) * 40, y = -260 + hash(i + 30) * 300 - 260 * (1 - Math.exp(-5 * s)) + 250 * s * (0.5 + hash(i + 60)), a = 1 - seg(after, 1100, 1650);
            ctx.save(); ctx.globalAlpha = a; ctx.translate(x, y); ctx.rotate(t * 0.004 * (hash(i + 9) - 0.5) * 4 + i); ctx.scale(1, Math.cos(t * 0.007 + i)); ctx.fillStyle = [GOLD, PINK, CYAN, "#fff4e0"][i % 4]; ctx.fillRect(-8, -5, 16, 10); ctx.restore();
        }
        S.flash(after >= 0 ? 0.3 * Math.exp(-after / 60) : 0, "#fff0f5");
        S.grainA = 0.04; S.bars = 0;
    },
};

/* ---- the hero ---- */

/** A muscle: a closed smooth outline round the bone a-b. prof = [[place 0..1, width on the front, width on the back], ...] */
function flesh(c, a, b, prof) {
    const dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy) || 1, nx = dy / d, ny = -dx / d, P = [];
    for (const [k, w] of prof) P.push([a[0] + dx * k + nx * w, a[1] + dy * k + ny * w]);
    for (let i = prof.length - 1; i >= 0; i--) { const [k, , w] = prof[i]; P.push([a[0] + dx * k - nx * w, a[1] + dy * k - ny * w]); }
    blob(c, P);
}
function blob(c, P) {
    const n = P.length; c.moveTo((P[n - 1][0] + P[0][0]) / 2, (P[n - 1][1] + P[0][1]) / 2);
    for (let i = 0; i < n; i++) { const q = P[(i + 1) % n]; c.quadraticCurveTo(P[i][0], P[i][1], (P[i][0] + q[0]) / 2, (P[i][1] + q[1]) / 2); }
    c.closePath();
}
const THIGH = [[-0.14, 14, 15], [0.02, 21, 24], [0.35, 22, 21], [0.72, 16, 15], [0.98, 13, 12], [1.08, 8, 8]];
const SHIN = [[-0.08, 10, 9], [0.06, 15, 13], [0.3, 14, 22], [0.62, 10, 15], [0.9, 8, 9], [1.04, 7, 7]];
const UPPER = [[-0.2, 9, 10], [0.02, 18, 18], [0.4, 15, 14], [0.72, 12, 13], [1.06, 9, 10]];
const FORE = [[-0.1, 8, 8], [0.16, 13, 12], [0.45, 12, 11], [0.85, 7, 7], [1.02, 7, 7]];
const up = (a) => [Math.sin(a), -Math.cos(a)];

function joints(p) {
    const u1 = up(p[0]), u2 = up(p[0] + p[1]), waist = [u1[0] * 42, u1[1] * 42], chest = [waist[0] + u2[0] * 36, waist[1] + u2[1] * 36], neck = [chest[0] + u2[0] * 36, chest[1] + u2[1] * 36];
    const side = [-u2[1], u2[0]], sN = [neck[0] - u2[0] * 15 - side[0] * 9, neck[1] - u2[1] * 15 - side[1] * 9], sF = [neck[0] - u2[0] * 14 + side[0] * 15, neck[1] - u2[1] * 14 + side[1] * 15];
    const ha = p[2], h = up((p[0] + p[1] * 1.4 + ha) * 0.5), head = [neck[0] + h[0] * 33, neck[1] + h[1] * 33];
    return { u1, u2, side, waist, chest, neck, sN, sF, head, ha, aN: ik(sN, [p[3], p[4]], 62, 62, 1), aF: ik(sF, [p[5], p[6]], 62, 62, 1), lN: ik([-3, 3], [p[7], p[8]], 88, 86, -1), lF: ik([7, 2], [p[9], p[10]], 88, 86, -1) };
}
const handOf = (q) => { const o = turn(joints(q.pose).aN.end, q.rot); return [q.hip[0] + o[0] * SC, q.hip[1] + o[1] * SC]; };
/** One flat, see-through copy of the hero. Painted solid on its own small picture first, so limbs do not add up. */
function ghost(S, q, L, t, col, a) {
    const R = 330, b = S.bake("ghost", R * 2, R * 2, () => {}, 0.5), c = b.getContext("2d");
    c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, b.width, b.height); c.restore();
    hero(c, { ...q, hip: [0, 0] }, L, t, col);
    S.ctx.save(); S.ctx.globalAlpha = a; S.ctx.drawImage(b, q.hip[0] - R, q.hip[1] - R, R * 2, R * 2); S.ctx.restore();
}

/** q = { hip, rot, pose }. flat = one colour only (the ink ghosts). */
function hero(c, q, L, t, flat) {
    const p = q.pose, J = joints(p);
    c.save(); c.translate(...q.hip); c.rotate(q.rot); c.scale(SC, SC);
    let dR = turn([-2.2, -1.9], -q.rot), dC = turn([2.2, 1.6], -q.rot), lit = turn([5, 5], -q.rot);
    const part = (path, fill, lite) => {
        if (flat) { c.fillStyle = flat; c.beginPath(); path(); c.fill(); return; }
        for (const [d, col] of [[dC, L.rim2], [dR, L.rim]]) { c.save(); c.translate(...d); c.fillStyle = col; c.beginPath(); path(); c.fill(); c.restore(); }
        c.fillStyle = lite || fill; c.beginPath(); path(); c.fill();
        if (lite) { c.save(); c.clip(); c.translate(...lit); c.fillStyle = fill; c.beginPath(); path(); c.fill(); c.restore(); }
    };
    const foot = (e, a, col) => part(() => {
        const f = [Math.cos(a), Math.sin(a)], g = [-f[1], f[0]], w = (x, y) => [e[0] + f[0] * x + g[0] * y, e[1] + f[1] * x + g[1] * y];
        blob(c, [w(-13, -9), w(6, -13), w(24, -1), w(39, 5), w(38, 12), w(-14, 12)]);
    }, col);
    const leg = (hip, l, a, far) => {
        const b = far ? L.dark : L.base, hi = far ? null : L.lite, at = (k) => [lerp(l.mid[0], l.end[0], k), lerp(l.mid[1], l.end[1], k)];
        part(() => flesh(c, l.mid, l.end, SHIN), b, hi);
        part(() => flesh(c, hip, l.mid, THIGH), b, hi);
        part(() => flesh(c, at(0.46), at(1.02), [[-0.04, 15, 18], [0.2, 13, 16], [0.8, 9, 10], [1, 9, 10]]), far ? L.plate2 : L.boot);
        foot(l.end, a, far ? L.plate2 : L.boot);
        if (!flat) { c.strokeStyle = far ? L.plate2 : L.plate; c.lineWidth = 3; c.beginPath(); c.moveTo(lerp(hip[0], l.mid[0], 0.25), lerp(hip[1], l.mid[1], 0.25)); c.quadraticCurveTo(l.mid[0], l.mid[1], ...at(0.46)); c.stroke(); }
    };
    const arm = (sh, a, far) => {
        const b = far ? L.dark : L.base, hi = far ? null : L.lite, g = Math.atan2(a.end[1] - a.mid[1], a.end[0] - a.mid[0]), m = [lerp(a.mid[0], a.end[0], 0.45), lerp(a.mid[1], a.end[1], 0.45)];
        part(() => flesh(c, sh, a.mid, UPPER), b, hi);
        part(() => flesh(c, a.mid, a.end, FORE), b, hi);
        part(() => flesh(c, m, a.end, [[0, 13, 13], [0.35, 13, 12], [0.95, 9, 9]]), far ? L.plate2 : L.plate);   // the wrist launcher
        part(() => { const w = (x, y) => [a.end[0] + Math.cos(g) * x - Math.sin(g) * y, a.end[1] + Math.sin(g) * x + Math.cos(g) * y]; blob(c, [w(-6, -9), w(8, -11), w(17, -5), w(17, 6), w(7, 10), w(-6, 8)]); }, b);
    };
    // two split streamers from between the shoulders, blown against the movement
    const back = [J.neck[0] - J.side[0] * 13 - J.u2[0] * 10, J.neck[1] - J.side[1] * 13 - J.u2[1] * 10], wind = turn(q.wind || [-0.94, -0.34], -q.rot);
    for (const [k, len, col] of [[0, 150, flat || L.plate2], [1, 186, flat || L.tail]]) {
        const A = [], B = [];
        for (let i = 0; i <= 8; i++) { const s = i / 8, w = Math.sin(t * 0.017 - s * 5 + k * 1.3) * 22 * s + (k ? -8 : 14) * s, wd = lerp(7, 12, s) * (i === 8 ? 0.3 : 1), x = back[0] + wind[0] * len * s - wind[1] * w, y = back[1] + wind[1] * len * s + wind[0] * w; A.push([x - wind[1] * wd, y + wind[0] * wd]); B.unshift([x + wind[1] * wd, y - wind[0] * wd]); }
        c.fillStyle = col; c.beginPath(); blob(c, [...A, ...B]); c.fill();
    }
    arm(J.sF, J.aF, true); leg([7, 2], J.lF, p[12], true);
    const T = (o, u, x, y) => [o[0] + u[0] * y - u[1] * x, o[1] + u[1] * y + u[0] * x];
    part(() => blob(c, [T([0, 0], J.u1, 18, -16), T([0, 0], J.u1, 24, 4), T(J.waist, J.u1, 19, -4), T(J.waist, J.u2, 20, 12), T(J.chest, J.u2, 33, 2), T(J.chest, J.u2, 31, 18), T(J.neck, J.u2, 20, -5), T(J.neck, J.u2, 9, 6),
        T(J.neck, J.u2, -9, 6), T(J.neck, J.u2, -22, -6), T(J.chest, J.u2, -32, 14), T(J.chest, J.u2, -30, -8), T(J.waist, J.u2, -18, 6), T(J.waist, J.u1, -19, -10), T([0, 0], J.u1, -29, 2), T([0, 0], J.u1, -20, -17)]), L.base, L.lite);
    if (!flat) {
        c.fillStyle = L.plate;                                      // two chevrons across the chest, belt, side seam
        for (const [y, w] of [[19, 9], [1, 6]]) { c.beginPath(); for (const [x, v] of [[29, y + 10], [5, y - 12], [-24, y + 8], [-24, y + 8 - w], [5, y - 12 - w * 1.3], [29, y + 10 - w]]) c.lineTo(...T(J.chest, J.u2, x, v)); c.fill(); }
        c.beginPath(); for (const [x, v] of [[22, 8], [22, 0], [-23, -1], [-23, 7]]) c.lineTo(...T([0, 0], J.u1, x, v + 8)); c.fill();
        c.strokeStyle = rgba(INK, 0.45); c.lineWidth = 2.2; c.beginPath(); c.moveTo(...T([0, 0], J.u1, 6, 18)); c.quadraticCurveTo(...T(J.waist, J.u1, 9, 2), ...T(J.chest, J.u2, 5, -14)); c.stroke();
    }
    leg([-3, 3], J.lN, p[11], false);
    part(() => flesh(c, J.neck, J.head, [[-0.3, 13, 14], [0.2, 10, 12], [0.7, 10, 12]]), L.dark);
    const keep = [dR, dC, lit]; [dR, dC, lit] = keep.map((d) => turn(d, -J.ha));
    c.save(); c.translate(...J.head); c.rotate(J.ha);                // helmet: long skull, real jaw, one wrap-round visor, swept fin
    const H = (...P) => () => blob(c, P);
    part(H([-8, -35], [-34, -30], [-50, -12], [-25, -16]), L.plate2);
    part(H([2, -33], [18, -27], [25, -10], [25, 4], [23, 16], [14, 27], [2, 26], [-12, 17], [-23, 8], [-27, -10], [-18, -28]), L.base, L.lite);
    if (!flat) {
        const line = (col, ...P) => { c.fillStyle = col; c.beginPath(); for (const q of P) c.lineTo(...q); c.fill(); };
        c.fillStyle = L.plate; c.beginPath(); blob(c, [[4, -34], [-16, -32], [-29, -16], [-16, -22], [4, -27]]); c.fill();
        line(INK, [25, -13], [-11, -12], [-18, -2], [-8, 5], [25, 8]);
        line(L.visor, [24.5, -9], [-8, -8], [-12, -2], [-5, 1.5], [24.5, 4]);
        line("#ffffff", [24, -7.5], [6, -7], [2, -3.5], [24, -3]);
        c.strokeStyle = rgba(INK, 0.5); c.lineWidth = 2; c.beginPath(); c.moveTo(22, 15); c.lineTo(8, 14); c.lineTo(-6, 8); c.stroke();
    }
    c.restore(); [dR, dC, lit] = keep;
    arm(J.sN, J.aN, false);
    c.restore();
}
function visorGlow(S, q, L, t) {
    const J = joints(q.pose), o = turn([J.head[0] + Math.cos(J.ha) * 16, J.head[1] + Math.sin(J.ha) * 16], q.rot), x = q.hip[0] + o[0] * SC, y = q.hip[1] + o[1] * SC, gl = Math.max(0, 1 - Math.abs(t - 330) / 130);
    S.puff(S.g, x, y, 46, L.glow, 0.6 + gl * 0.4); if (gl > 0) S.flare(x, y, 0.28 * gl, L.glow, 0.28);
}

/** The grapple cable: thin, bright, with a little whip. */
function cable(S, a, b, t, L) {
    const sag = Math.sin(t * 0.03) * 5, mx = (a[0] + b[0]) / 2 + sag, my = (a[1] + b[1]) / 2, { ctx } = S;
    ctx.strokeStyle = rgba(INK, 0.6); ctx.lineWidth = 8; ctx.beginPath(); ctx.moveTo(...a); ctx.quadraticCurveTo(mx, my, ...b); ctx.stroke();
    S.beam((c) => { c.moveTo(...a); c.quadraticCurveTo(mx, my, ...b); }, L.glow, 2.8, 0.95, "#f4ffff");
}

/* ---- the city ---- */

const LAYERS = [["far", 0.1, 46, 60, 170, 330, 470, "#8c2f74", "#ff8f7a", 0.3, "#ff7a64", 0.62], ["mid", 0.28, 90, 80, 260, 380, 560, "#4d1f69", "#e25584", 0.6, "#e0447a", 0.5], ["near", 0.58, 150, 130, 260, 430, 760, "#221247", "#8f3f86", 1, "#5b1f6b", 0.6]];

function city(S, cam, t) {
    const hw = S.hw, X = hw + 260;
    S.cam(cam, 0.03, (c) => c.drawImage(S.bake("sky", X * 2, 1500, (k) => {
        const sky = k.createLinearGradient(0, -620, 0, 520);
        sky.addColorStop(0, "#0c0a33"); sky.addColorStop(0.3, "#33196b"); sky.addColorStop(0.56, "#a3246f"); sky.addColorStop(0.78, "#ff5d5a"); sky.addColorStop(1, "#ffb35c");
        k.fillStyle = sky; k.fillRect(-X, -750, X * 2, 1500);
        for (let i = 0; i < 60; i++) S.puff(k, (hash(i) - 0.5) * S.w * 1.2, -560 + hash(i + 7) * 380, 2 + hash(i + 2) * 3, "#ffffff", 0.6);
        S.puff(k, 130, 10, 760, "#ff9d66", 0.8);
        const sun = k.createLinearGradient(0, -250, 0, 270); sun.addColorStop(0, "#fff3c9"); sun.addColorStop(0.55, "#ffd070"); sun.addColorStop(1, "#ff6d63"); k.fillStyle = sun; k.beginPath(); k.arc(130, 10, 262, 0, TAU); k.fill();
        k.fillStyle = "#ff5f78"; k.globalAlpha = 0.75;              // printed dots grow towards the bottom of the sun
        for (let y = -20; y < 270; y += 15) for (let x = -262; x < 262; x += 17) { const px = x + (((y + 20) / 15) & 1) * 8.5; if (Math.hypot(px, y) < 252) { k.beginPath(); k.arc(130 + px, 10 + y, 7.5 * clamp((y + 20) / 260), 0, 7); k.fill(); } }
        for (let i = 0; i < 13; i++) {                              // long flat clouds with a lit lower edge
            const x = -900 + hash(i) * 1800, y = -300 + i * 42, w = 190 + hash(i + 4) * 330, h = 10 + hash(i + 8) * 13;
            for (const [dy, col, a] of [[5, "#ffb27a", 0.75], [0, i < 5 ? "#48206f" : "#b32d70", 0.9]]) { k.globalAlpha = a; k.fillStyle = col; k.beginPath(); k.moveTo(x - w, y + dy); k.bezierCurveTo(x - w * 0.5, y - h * 1.6 + dy, x - w * 0.1, y - h * 0.5 + dy, x + w * 0.2, y - h * 1.3 + dy); k.quadraticCurveTo(x + w * 0.7, y - h * 0.4 + dy, x + w, y + dy); k.quadraticCurveTo(x, y + h * 0.5 + dy, x - w, y + dy); k.fill(); }
        }
        k.globalAlpha = 1;
    }, 0.7), -X, -750, X * 2, 1500));
    for (const [key, par, wMin, wVar, hMin, hVar, base, col, top, win, haze, ha] of LAYERS) {
        const W = 2400, near = key === "near";
        S.cam(cam, par, (c) => {
            const b = S.bake(key, W, 1500, (k) => {
                let x = -W / 2, i = 0;
                while (x < W / 2 - 4) {
                    const w = Math.min(W / 2 - x, wMin + hash(i * 3 + par * 100) * wVar), h = hMin + hash(i * 5 + par * 70) * hVar, y = base - h, st = hash(i + 41);
                    const block = (bx, by, bw) => {
                        const lg = k.createLinearGradient(0, by, 0, by + 560); lg.addColorStop(0, col); lg.addColorStop(1, near ? "#150a33" : col); k.fillStyle = lg; k.fillRect(bx, by, bw, 760 - by);
                        k.fillStyle = top; k.globalAlpha = 0.75; k.fillRect(bx + bw - Math.max(2, bw * 0.035), by, Math.max(2, bw * 0.035), 700); k.fillRect(bx - 2, by - 4, bw + 4, 5); k.globalAlpha = 1;
                    };
                    if (st > 0.5) { block(x + w * 0.28, y - 92, w * 0.44); block(x + w * 0.14, y - 46, w * 0.72); }          // stepped tops
                    if (st > 0.8) { k.fillStyle = col; k.beginPath(); k.moveTo(x + w * 0.3, y - 92); k.lineTo(x + w * 0.5, y - 210); k.lineTo(x + w * 0.7, y - 92); k.fill(); k.strokeStyle = top; k.lineWidth = 2; k.beginPath(); k.moveTo(x + w * 0.5, y - 250); k.lineTo(x + w * 0.5, y - 205); k.lineTo(x + w * 0.7, y - 92); k.stroke(); }
                    block(x, y, w);
                    if (st < 0.3) { const a = x + w * 0.2, r = Math.min(26, w * 0.16); k.fillStyle = col; k.fillRect(a, y - r * 2.5, r * 2, r * 1.8); for (const q of [0.2, 1.6]) k.fillRect(a + r * q, y - r, 3, r); k.beginPath(); k.moveTo(a - 4, y - r * 2.4); k.lineTo(a + r, y - r * 3.4); k.lineTo(a + r * 2 + 4, y - r * 2.4); k.fill(); k.fillStyle = top; k.fillRect(a + r * 2 - 3, y - r * 2.4, 3, r * 1.6); }
                    const cw = near ? 21 : key === "mid" ? 15 : 10, ch = cw * 1.6, lit = 0.5 + hash(i + 23) * 0.35;
                    for (let r = y + ch, j = 0; r < 730; r += ch, j++) for (let a = x + cw * 0.7, n = 0; a < x + w - cw; a += cw, n++) {
                        const v = hash(i * 91 + j * 13.7 + n * 7.3), on = v > lit; k.globalAlpha = win * (on ? 0.9 : 0.22); k.fillStyle = v > 0.95 ? "#8ff3ff" : on ? (v > 0.8 ? "#ffe2a0" : "#ffb45e") : "#0a0420"; k.fillRect(a, r, cw * 0.5, ch * 0.5);
                    }
                    k.globalAlpha = 1;
                    if (near && hash(i + 61) > 0.45) {              // neon shop signs, unreadable marks only
                        const sx = x + w * 0.62, sy = y + 110 + hash(i) * 120, sc = [CYAN, PINK, GOLD][i % 3]; k.fillStyle = "#0d0626"; k.fillRect(sx, sy, 34, 128); k.strokeStyle = sc; k.lineWidth = 4; k.strokeRect(sx + 5, sy + 5, 24, 118); for (let q = 0; q < 4; q++) { k.beginPath(); k.moveTo(sx + 11, sy + 22 + q * 26); k.lineTo(sx + 23, sy + 22 + q * 26); if (q % 2) k.lineTo(sx + 17, sy + 36 + q * 26); k.stroke(); } S.puff(k, sx + 17, sy + 64, 120, sc, 0.45);
                    }
                    x += w + (near ? 46 + hash(i) * 70 : 3); i++;
                }
            }, near ? 0.9 : 0.7);
            const mid = Math.round((cam.x * par) / W);
            for (const o of [mid - 1, mid, mid + 1]) if (Math.abs(o * W - cam.x * par) < W / 2 + hw + 200) c.drawImage(b, o * W - W / 2, -750, W, 1500);
            const h = c.createLinearGradient(0, base - 420, 0, base + 60); h.addColorStop(0, rgba(haze, 0)); h.addColorStop(1, rgba(haze, ha)); c.fillStyle = h; c.fillRect(cam.x * par - X, base - 420, X * 2, 1700);
        });
    }
    S.cam(cam, 0.58, () => { for (let i = 0; i < 16; i++) { const s = i % 2 ? 1 : -1, x = cam.x * 0.58 + ((((i * 197 + s * t * 0.22) % 2000) + 2000) % 2000) - 1000; S.both((k) => S.puff(k, x, 600 + (i % 3) * 16, 18, i % 2 ? "#fff0c0" : "#ff4a50", 0.9)); } });   // traffic far below
}

/** The towers he uses: the ledge he sits on and the two he swings from. */
function towers(S, c) {
    const tower = (key, x, y, w, face, edge, arm) => c.drawImage(S.bake(key, w + 160, 1900, (k) => {
        k.translate(0, -870);
        const lg = k.createLinearGradient(-w / 2, 0, w / 2, 0); lg.addColorStop(0, "#1a0e3a"); lg.addColorStop(0.7, face); lg.addColorStop(1, edge); k.fillStyle = lg; k.fillRect(-w / 2, 0, w, 1800);
        const dk = k.createLinearGradient(0, 0, 0, 1600); dk.addColorStop(0, "rgba(255,120,140,0.16)"); dk.addColorStop(0.5, "rgba(20,8,50,0.1)"); dk.addColorStop(1, "rgba(90,30,110,0.8)"); k.fillStyle = dk; k.fillRect(-w / 2, 0, w, 1800);
        for (let i = 0; i * 62 < w - 76; i++) {                      // piers with tall windows between them
            const a = -w / 2 + 34 + i * 62; k.fillStyle = "rgba(255,170,160,0.13)"; k.fillRect(a - 12, 90, 5, 1700);
            for (let j = 0; j < 20; j++) { const v = hash(i * 17 + j * 5.3 + w), on = v > 0.66, yy = 112 + j * 84; k.fillStyle = "#0e0628"; k.fillRect(a, yy, 38, 56); k.fillStyle = on ? (v > 0.93 ? "#7feaf5" : "#ffbf6a") : "#2a1c55"; k.globalAlpha = on ? 0.92 : 0.8; k.fillRect(a + 3, yy + 3, 32, 50); k.globalAlpha = 1; k.fillStyle = "#0e0628"; k.fillRect(a + 17, yy, 4, 56); k.fillRect(a, yy + 24, 38, 3); k.fillStyle = "rgba(255,170,150,0.3)"; k.fillRect(a - 3, yy + 57, 44, 4); }
        }
        for (const [yy, o, h, col] of [[62, 10, 16, "#2c1858"], [34, 22, 28, "#3a2069"], [0, 40, 34, "#472878"]]) { k.fillStyle = col; k.fillRect(-w / 2 - o, yy, w + o * 2, h); k.fillStyle = "#ff8f86"; k.globalAlpha = 0.85; k.fillRect(-w / 2 - o, yy, w + o * 2, 4); k.globalAlpha = 1; k.fillStyle = "rgba(8,2,28,0.5)"; k.fillRect(-w / 2 - o, yy + h - 5, w + o * 2, 5); }
        k.fillStyle = "#1a0d3c"; for (let a = -w / 2; a < w / 2; a += 26) k.fillRect(a, 38, 13, 20);
        if (arm) { k.fillStyle = "#2c1858"; k.fillRect(w / 2, 84, 62, 12); k.fillRect(w / 2 + 44, 70, 16, 44); }
    }, 0.9), x - w / 2 - 80, y - 80, w + 160, 1900);
    tower("t0", -1400, LEDGE, 560, "#35205f", "#b04a80", false);
    tower("t1", A1[0] - 217, A1[1] - 90, 330, "#2f1c5a", "#a24580", true);
    tower("t2", A2[0] - 217, A2[1] - 90, 330, "#2f1c5a", "#a24580", true);
}

function speed(S, t) {
    const k = Math.max(0, 1 - Math.abs(t - 985) / 150, 1 - Math.abs(t - 1340) / 260, 1 - Math.abs(t - 2000) / 230); if (k <= 0) return;
    const { ctx } = S, fall = 1 - seg(t, 1040, 1160), f = t / 1000;
    ctx.save(); ctx.rotate(lerp(0.03, 1.2, fall)); ctx.fillStyle = "#fff2ea";
    for (let i = 0; i < 30; i++) {
        const y = (hash(i * 3.1) - 0.5) * 1300, len = 220 + hash(i + 5) * 480, x = 1100 - ((f * 3600 + hash(i + 9) * 2600) % 2700);
        if (Math.abs(y) < 210) continue;
        ctx.globalAlpha = k * 0.34; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + len, y - 1 - hash(i) * 4); ctx.lineTo(x + len, y + 1 + hash(i) * 4); ctx.fill();
    }
    ctx.restore();
}

/** Printed-comic burst: jagged star, dot screen, ink rays. */
function burst(S, after) {
    const { ctx } = S, k = seg(after, 0, 200, ease.outExpo), a = 1 - seg(after, 170, 430); if (a <= 0) return;
    ctx.save(); ctx.translate(0, -40); ctx.globalAlpha = a; ctx.rotate(after * 0.00025);
    for (const [r, col, off] of [[820, INK, 0.1], [770, PINK, 0.1], [560, "#ff8a3c", 0], [360, "#fff1c4", 0.2]]) {
        ctx.fillStyle = col; ctx.beginPath();
        for (let i = 0; i < 44; i++) { const q = (i / 44) * TAU + off, d = (i % 2 ? 0.6 : 1 + hash(i + (r > 700 ? 7 : r)) * 0.3) * r * k; ctx.lineTo(Math.cos(q) * d, Math.sin(q) * d * 0.72); }
        ctx.fill();
    }
    ctx.fillStyle = PINK; ctx.beginPath();
    for (let x = -12; x <= 12; x++) for (let y = -8; y <= 8; y++) { const px = x * 30 + (y & 1) * 15, py = y * 26, d = Math.hypot(px, py * 1.4), r = 12 * clamp((d - 120) / 260) * k; if (r > 1 && d < 420 * k) { ctx.moveTo(px + r, py); ctx.arc(px, py, r, 0, 7); } }
    ctx.fill(); ctx.restore();
}

const boardW = (S) => Math.min(1120, S.w * 0.84), BH = 208;
const panel = (S) => S.bake("board", boardW(S) + 80, BH + 80, (k) => sign(S, k, boardW(S), BH), 1.15);
/** The title board hangs on the cable in the upper middle and rocks; the hero rides on its top edge. */
function board(S, t, L) {
    const { ctx } = S, s = (t - HIT - 40) / 1000, drop = ease.outBack(clamp(s / 0.4)), out = seg(t, END - 360, END - 20, ease.in3);
    const th = 0.17 * Math.exp(-0.5 * s) * Math.cos(s * 4.6), R = 1050, W = boardW(S), H = BH;
    ctx.save(); S.g.save();
    for (const c of [ctx, S.g]) { c.translate(0, -236 - R - (1 - drop) * 700 - out * 1050); c.rotate(-th); c.translate(0, R); }
    const ring = [0, -190], tilt = -0.045 * Math.sin(s * 4.6) * Math.exp(-0.5 * s), hx = W * 0.13;
    const grip = turn([hx, H + 44], tilt);
    cable(S, [0, -1100], ring, t, L);
    cable(S, turn([hx, H - 10], tilt), grip, t, L);
    ctx.save(); ctx.rotate(tilt);
    ctx.drawImage(panel(S), -W / 2 - 40, -40, W + 80, H + 80);
    const sh = clamp((s - 0.45) / 0.5);
    if (sh > 0 && sh < 1) { ctx.beginPath(); ctx.rect(-W / 2, 0, W, H); ctx.clip(); ctx.globalAlpha = 0.5 * Math.sin(Math.PI * sh); ctx.fillStyle = "#fffbe8"; const x = lerp(-W * 0.7, W * 0.7, sh); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x + 90, 0); ctx.lineTo(x + 10, H); ctx.lineTo(x - 80, H); ctx.fill(); }
    ctx.restore();
    for (const x of [-1, 1]) {                                      // the cables are tied to the corner bolts
        const p = turn([x * (W / 2 - 28), 26], tilt); cable(S, ring, p, t + 60, L);
        ctx.strokeStyle = INK; ctx.lineWidth = 9; ctx.beginPath(); ctx.arc(...p, 11, 0, TAU); ctx.stroke(); ctx.strokeStyle = GOLD; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(...p, 11, 0, TAU); ctx.stroke();
    }
    ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(...ring, 15, 0, TAU); ctx.fill(); ctx.strokeStyle = GOLD; ctx.lineWidth = 5; ctx.beginPath(); ctx.arc(...ring, 11, 0, TAU); ctx.stroke();
    const pose = keys(s, [[0.1, LOW], [0.7, EASY, ease.outBack]]), rot = 0.26 * Math.exp(-0.45 * s) * Math.cos(s * 4.6 - 0.7), o = turn([pose[3] * SC, pose[4] * SC], rot);
    const q = { hip: [grip[0] - o[0], grip[1] - o[1]], rot, pose, wind: [-0.9, 0.3 - th] };   // he hangs by one hand and lags behind the board
    for (const c of [ctx, S.g]) { c.translate(...grip); c.scale(0.86, 0.86); c.translate(-grip[0], -grip[1]); }
    hero(ctx, q, L, t * 0.6); visorGlow(S, q, L, 0);
    ctx.restore(); S.g.restore();
}
/** The board itself, painted once: ink frame, printed sunset panel, thick tumbling letters with shifted colours. */
function sign(S, k, W, H) {
    k.translate(0, -H / 2);
    const box = (x, y, w, h, col) => { k.fillStyle = col; k.beginPath(); k.moveTo(x + 8, y); k.lineTo(x + w, y + 5); k.lineTo(x + w - 7, y + h); k.lineTo(x, y + h - 6); k.closePath(); k.fill(); };
    box(-W / 2 + 12, 16, W, H, "rgba(10,3,30,0.5)"); box(-W / 2 - 7, -6, W + 4, H + 4, CYAN); box(-W / 2 + 5, 4, W + 4, H + 4, PINK); box(-W / 2, 0, W, H, INK);
    k.save(); k.beginPath(); k.rect(-W / 2 + 12, 13, W - 26, H - 28); k.clip();
    const lg = k.createLinearGradient(0, 0, 0, H); lg.addColorStop(0, "#34186e"); lg.addColorStop(0.6, "#a3246f"); lg.addColorStop(1, "#ff6a55"); k.fillStyle = lg; k.fillRect(-W / 2, 0, W, H);
    k.fillStyle = "rgba(255,190,90,0.6)"; for (let y = 0; y < 9; y++) for (let x = -50; x < 50; x++) { k.beginPath(); k.arc(x * 15 + (y & 1) * 7.5, H - 8 - y * 13, Math.max(0, 6.5 - y * 0.75), 0, 7); k.fill(); }
    k.restore();
    for (const x of [-1, 1]) for (const y of [26, H - 28]) { k.fillStyle = INK; k.beginPath(); k.arc(x * (W / 2 - 28), y, 8, 0, 7); k.fill(); k.fillStyle = GOLD; k.beginPath(); k.arc(x * (W / 2 - 28), y, 4.5, 0, 7); k.fill(); }
    k.translate(0, H / 2);
    const size = 112 * Math.min(1, W / 1000), T = S.title(size, 2.1), gr = k.createLinearGradient(0, -60, 0, 60); gr.addColorStop(0, "#fffbe0"); gr.addColorStop(0.5, "#ffd95c"); gr.addColorStop(1, "#ff8a2a");
    const pass = (dx, dy, w, col) => {
        if (!T) { k.save(); k.translate(dx, dy); k.scale(0.8, 0.8); S.word(k, { size, track: 2.1, w, col }); k.restore(); return; }
        const fit = Math.min(1, (W - 110) / T.w);
        T.glyphs.forEach((g, i) => {
            const cx = g.x + g.w / 2; k.save(); k.scale(fit, fit); k.translate(cx + dx, dy + (i % 2 ? 5 : -5)); k.rotate((hash(i + 3) - 0.5) * 0.09); k.transform(1, 0, -0.1, 1, 0, 0);
            k.strokeStyle = col; k.lineWidth = w * (T.h / 112); k.lineJoin = "miter"; k.miterLimit = 3; k.lineCap = "square"; k.beginPath();
            for (const l of g.lines) l.forEach((p, n) => (n ? (n === l.length - 1 && p[0] === l[0][0] && p[1] === l[0][1] ? k.closePath() : k.lineTo(p[0] - cx, p[1])) : k.moveTo(p[0] - cx, p[1])));
            k.stroke(); k.restore();
        });
    };
    for (let i = 10; i > 0; i--) pass(i * 0.9, i * 1.1, 37, INK);
    pass(0, 0, 37, INK); pass(-3, 0, 25, CYAN); pass(3, 1, 25, PINK); pass(0, 0, 23, gr);
}
