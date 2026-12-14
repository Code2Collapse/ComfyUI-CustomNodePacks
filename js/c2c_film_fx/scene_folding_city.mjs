/**
 * Folding city (Inception feel): a Paris street rolls up, over and closes above our heads; a small metal top spins on a table.
 *
 * Real 3D: the city is laid out flat along one street (x across, y up, s along), then the s axis is bent. Every wall, window
 * and car goes through the same bend, so light and perspective stay right while the street turns over.
 */
import { TAU, clamp, ease, hash, keys, lerp, mix, rgba, seg } from "./lib.mjs";
import { figure } from "./figure.mjs";

const HIT = 1640, SET = HIT + 460, BEND0 = 62, BEND = 124, END = 330, F = 560, HALF = 10.5;       // bend starts at 62 m, is 124 m long; half the street width
const SUN = [0.52, 0.66, -0.54];
const STONE = [[226, 205, 168], [214, 190, 152], [232, 216, 186], [205, 184, 156]], SLATE = [86, 98, 116];

/* blocks on both sides: the first row faces the street, two more rows give a city behind it */
const BLOCKS = [];
for (const side of [-1, 1]) for (let row = 0; row < 3; row++) for (let n = 0; n < 11; n++) {
    const s0 = -8 + n * 31, seed = n * 7 + row * 31 + (side > 0 ? 300 : 0), near = HALF + [0, 27, 52][row], wide = [18, 17, 18][row];
    BLOCKS.push({ side, row, a: side > 0 ? near : -near - wide, b: side > 0 ? near + wide : -near, s0, s1: s0 + 25, h: 18 + 4.5 * hash(seed), seed, floors: 6, col: STONE[(hash(seed + 5) * 4) | 0] });
}
const CARS = []; for (let n = 0; n < 24; n++) CARS.push({ x: (n % 2 ? 1 : -1) * 6.6, s: 16 + n * 12.6 + hash(n) * 4, col: [[34, 40, 52], [150, 36, 34], [196, 200, 204], [40, 74, 96], [176, 150, 92]][(hash(n + 3) * 5) | 0] });

export default {
    id: "film-folding-city", dur: 3950, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx: c, g } = S, after = t - HIT, X = S.hw + 80, T = Math.min(t, SET), late = T - HIT;      // from SET on the city stands still and the lens pushes in
        const turn = T < HIT ? keys(T, [[0, 0.16], [520, 0.85, ease.in2], [HIT, Math.PI, ease.inOut]]) : Math.PI + 0.02 * Math.sin(late / 60) * Math.exp(-late / 110);
        const shade = clamp((turn - 1.5) / 1.6), lit = late < 0 ? 0.25 * shade : 0.25 + 0.75 * seg(late, 0, SET - HIT);
        const cam = { p: keys(T, [[0, 0.05], [HIT, 0.3, ease.inOut], [SET, 0.285, ease.inOut]]), y: 2.6, z: keys(T, [[0, -4], [HIT, 1, ease.inOut], [SET, 1.7, ease.out2]]), x: keys(T, [[0, -1.6], [HIT, 0.4, ease.inOut], [SET, 0.6, ease.out2]]) };
        const roll = keys(t, [[0, 0.05], [HIT, -0.035, ease.inOut], [3950, 0.01, ease.inOut]]), shake = after >= 0 ? 13 * Math.exp(-after / 150) : 1.6 * seg(t, 300, 900);
        const V = view(cam, turn, 550 - Math.max(0, 500 - S.w / 4.78) * 0.6 * clamp((S.w - 900) / 600)), fogC = mix([246, 220, 178], [240, 190, 124], shade);
        const push = 1 + 0.12 * seg(t, SET - 200, 3950, ease.inOut);
        S.cam({ roll, shake, zoom: 1.03 * push, x: -90 * (1 - 1 / push), y: 290 * (1 - 1 / push) }, 1, () => {
            if (t < SET) city(S, c, g, V, X, t, fogC, shade, lit);
            else {
                let k = S.baked.get("city");                       // one finished picture and its light, a little larger than the window
                if (!k) {
                    const mk = (w, h) => { const q = document.createElement("canvas"); q.width = w; q.height = h; const x = q.getContext("2d"); x.setTransform(h / 1080, 0, 0, h / 1080, w / 2, h / 2); x.lineJoin = x.lineCap = "round"; return [q, x]; };
                    const [a, ac] = mk(Math.ceil(S.W * 1.08), Math.ceil(S.H * 1.08)), [b, bc] = mk(Math.ceil((S.W * 1.08) / 4), Math.ceil((S.H * 1.08) / 4));
                    bc.globalCompositeOperation = "lighter"; city(S, ac, bc, V, X, SET, fogC, shade, lit); k = a; S.baked.set("city", a); S.baked.set("cityLight", b);
                }
                c.drawImage(k, -S.w * 0.54, -540, S.w * 1.08, 1080); g.drawImage(S.baked.get("cityLight"), -S.w * 0.54, -540, S.w * 1.08, 1080);
            }
            if (after >= 0) dust(S, c, after);
            people(S, c, V, t);
        });
        const dark = c.createLinearGradient(0, -500, 0, 500); dark.addColorStop(0, rgba("#0c1626", 0.34 * shade)); dark.addColorStop(0.55, rgba("#1a1a26", 0.12 * shade)); dark.addColorStop(1, rgba("#120c12", 0.3)); c.fillStyle = dark; c.fillRect(-X, -520, X * 2, 1040);
        grade(S, c, X, t, shade);
        S.bloom(0.8);
        table(S, c, t, after, shade);
        S.bloom(0.55);
        title(S, t);
        S.flash(after >= 0 ? 0.2 * Math.exp(-after / 80) : 0, "#ffe9c8");
        S.bars = 0.6 * seg(t, 0, 260, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.03;
    },
};

/** Light for the eye: gold from the gap where the street turns over, deep blue towards the edges, slow shafts of sun dust. */
function grade(S, c, X, t, shade) {
    c.save(); c.globalCompositeOperation = "overlay"; const q = c.createRadialGradient(10, 30, 30, 10, 30, Math.hypot(S.hw, 420));
    q.addColorStop(0, rgba("#ff9a58", lerp(0.7, 0.5, shade))); q.addColorStop(0.32, rgba("#ec8a48", 0.42)); q.addColorStop(0.62, rgba("#4a5f88", 0.28 + 0.2 * shade)); q.addColorStop(1, rgba("#081838", 0.5 + 0.28 * shade)); c.fillStyle = q; c.fillRect(-X, -520, X * 2, 1040);
    c.globalCompositeOperation = "lighter";
    const calm = 1 - 0.55 * seg(t, HIT + 200, HIT + 800);
    for (let i = 0; i < 39; i++) {                                  // thirteen shafts, each from three widths: soft sides
        const n = (i / 3) | 0, a = (n / 13) * TAU + hash(n + 40) * 0.5 + Math.sin(t * 0.0005 + n) * 0.07, w = (0.03 + 0.07 * hash(n + 3)) * [0.4, 0.8, 1.3][i % 3], L = 480 + 420 * hash(n + 9), g = c.createRadialGradient(10, 20, 40, 10, 20, L); g.addColorStop(0, rgba("#ff9c4a", (0.034 + 0.014 * Math.sin(t * 0.002 + n * 2)) * calm)); g.addColorStop(1, rgba("#ff9a48", 0));
        c.fillStyle = g; c.beginPath(); c.moveTo(10, 20); c.lineTo(10 + Math.cos(a - w) * L, 20 + Math.sin(a - w) * L); c.lineTo(10 + Math.cos(a + w) * L, 20 + Math.sin(a + w) * L); c.fill();
    }
    for (let i = 0; i < 46; i++) { const u = (t * 0.00016 * (0.5 + hash(i)) + hash(i + 8)) % 1; S.puff(c, (hash(i + 21) - 0.5) * 1100 + Math.sin(t * 0.001 + i) * 24, lerp(330, -380, u), 2.5 + 4 * hash(i + 5), "#ffdca0", 0.75 * Math.sin(u * Math.PI)); }
    c.restore();
}

/** Sky, road and all the houses and cars, far to near. */
function city(S, c, g, V, X, t, fogC, shade, lit) {
    const q = c.createLinearGradient(0, -520, 0, 260); q.addColorStop(0, "#4f7f9d"); q.addColorStop(0.5, "#a9c0c2"); q.addColorStop(0.85, "#f7dca8"); q.addColorStop(1, "#ffe9c4"); c.fillStyle = q; c.fillRect(-X, -620, X * 2, 1300);
    for (let i = 0; i < 16; i++) S.puff(c, (hash(i) - 0.5) * 2100 + t * 0.012, -330 + hash(i + 4) * 330, 190 + 200 * hash(i + 2), "#fff3dc", 0.34, 34 + 30 * hash(i + 7));
    S.puff(c, 40, 40, 700, "#ffe2a4", 1); S.puff(c, 40, 40, 150, "#ffffff", 1 - shade);
    ground(c, V, fogC, shade);
    const items = [];
    for (const b of BLOCKS) { if (!seen(V, b, X)) continue; const m = V.at((b.a + b.b) / 2, 8, (b.s0 + b.s1) / 2); if (m[2] > -14) items.push([Math.hypot(m[0], m[1], m[2]), b, 0]); }
    for (const k of CARS) { const m = V.at(k.x, 1, k.s); if (m[2] > 2) items.push([Math.hypot(...m) - 3, k, 1]); }
    items.sort((a, b) => b[0] - a[0]);
    for (const [d, it, kind] of items) (kind ? vehicle : block)(c, V, it, d, fogC, shade, lit, g);
    S.puff(c, 10, 10, 560, "#ffd594", 0.42, 330); S.puff(g, 10, 20, 240, "#ffc070", 0.3);       // warm haze in the gap
}

/** Camera plus bend. at(x, y, s) -> camera space; dir(nx, ny, ns, s) -> turned normal; px(v) -> picture. */
function view(cam, turn, lim) {
    const k = turn / BEND, sp = Math.sin(cam.p), cp = Math.cos(cam.p), memo = new Map();
    const line = (s) => {
        let f = memo.get(s);
        if (!f) {
            const a = clamp((s - BEND0) / BEND) * turn, o = Math.max(0, s - BEND0 - BEND), si = Math.sin(a), co = Math.cos(a);
            f = s <= BEND0 ? [0, s, 0, 1] : [(1 - co) / k + si * o, BEND0 + si / k + co * o, si, co];   // height, depth, sin, cos
            memo.set(s, f);
        }
        return f;
    };
    const at = (x, y, s) => { const f = line(s), Y = f[0] + y * f[3] - cam.y, Z = f[1] - y * f[2] - cam.z; return [x - cam.x, Y * cp - Z * sp, Y * sp + Z * cp]; };
    return { at, dir: (nx, ny, ns, s) => { const f = line(s); return [nx, ny * f[3] + ns * f[2], -ny * f[2] + ns * f[3]]; }, px: (v) => [(v[0] * F) / v[2], 96 - (v[1] * F) / v[2]], lim };         // lim: half the height that the black bars leave open
}
const paint = (c, pts, col) => { c.fillStyle = col; c.beginPath(); for (let i = 0; i < pts.length; i++) i ? c.lineTo(pts[i][0], pts[i][1]) : c.moveTo(pts[i][0], pts[i][1]); c.closePath(); c.fill(); };
const css = (a) => `rgb(${a[0] | 0},${a[1] | 0},${a[2] | 0})`;
const fogAt = (d) => clamp((d - 22) / 190) ** 0.9 * 0.82;
function tone(col, n, d, fogC, shade) {
    const sun = Math.max(0, n[0] * SUN[0] + n[1] * SUN[1] + n[2] * SUN[2]) * (1 - 0.3 * shade), sky = 0.5 + 0.5 * n[1];
    return mix(col.map((v, i) => v * (lerp([0.4, 0.42, 0.5][i], [0.19, 0.3, 0.5][i], shade) * (0.7 + sky * 0.5) + Math.max(0, -n[1]) * [0.26, 0.17, 0.08][i] * shade + sun * [0.86, 0.7, 0.46][i])), fogC, fogAt(d));
}
/** Is any corner of the block in the picture? Blocks behind the first row are hidden where the street is still flat. */
function seen(V, b, X) {
    if (b.row && b.s1 < 40 + b.row * 16) return false;
    let l = 1, r = 1, u = 1, d = 1, z = 1;
    for (const x of [b.a, b.b]) for (const y of [0, b.h + 4]) for (const s of [b.s0, b.s1]) {
        const v = V.at(x, y, s); if (v[2] > 0.6) z = 0; else continue;
        const p = V.px(v); if (p[0] > -X) l = 0; if (p[0] < X) r = 0; if (p[1] > -V.lim) u = 0; if (p[1] < V.lim) d = 0;
        if (v[2] < 12) l = r = u = d = 0;
    }
    return !(l || r || u || d || z);
}
/** Walls stop the light of what is behind them: cut their shape out of the light buffer. */
const shut = (g, pts) => { g.globalCompositeOperation = "destination-out"; paint(g, pts, "#000000"); g.globalCompositeOperation = "lighter"; };
/** Quad in bent space; parts behind the lens are left out. */
function quad(V, P) { const o = []; for (const p of P) { const v = V.at(...p); if (v[2] < 0.6) return null; o.push(V.px(v)); } return o; }
const facing = (q) => (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]);

function ground(c, V, fogC, shade) {
    const rows = []; for (let s = -2; s < END; s += 12) { const a = V.at(0, 0, s), b = V.at(0, 0, s + 12); if (Math.max(a[2], b[2]) < 0.6) continue; if (a[2] > 1 && b[2] > 1) { const p = V.px(a)[1], q = V.px(b)[1]; if (Math.max(p, q) < -V.lim || Math.min(p, q) > V.lim) continue; } rows.push([(a[2] + b[2]) / 2, s]); }
    rows.sort((a, b) => b[0] - a[0]);
    for (const [z, s] of rows) {
        if (z < -2) continue;
        const n = V.dir(0, 1, 0, s + 6), e = s + 12.08, d = Math.max(0, z), strip = (a, b, y, col, s0 = s, s1 = e) => { const q = quad(V, [[a, y, s0], [b, y, s0], [b, y, s1], [a, y, s1]]); if (q) paint(c, q, css(tone(col, n, d, fogC, shade))); };
        let s0 = s; while (s0 < e && V.at(0, 0, s0)[2] < 0.65) s0 += 0.25;      // the row under the lens is cut at the lens
        strip(-82, 82, 0, [150, 142, 130], s0); strip(-HALF, HALF, 0, [196, 184, 162], s0); strip(-7.8, 7.8, 0, [92, 94, 100], s0);
        if (d < 90) for (const x of [-7.8, 7.8]) strip(x - 0.18, x + 0.18, 0, [224, 214, 194], s0);
        if (d < 150) strip(-0.12, 0.12, 0, [236, 230, 214], s + 0.6, s + 4);
        if ((s + 2) % 36 === 24) {                                   // crossing, all bars in one path
            c.fillStyle = css(tone([236, 230, 214], n, d, fogC, shade)); c.beginPath();
            for (let i = -5; i < 6; i++) { const q = quad(V, [[i * 1.4 - 0.42, 0, s + 5], [i * 1.4 + 0.42, 0, s + 5], [i * 1.4 + 0.42, 0, s + 8.4], [i * 1.4 - 0.42, 0, s + 8.4]]); if (q) { q.forEach((p, j) => (j ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); } }
            c.fill();
        }
    }
}

function block(c, V, b, d, fogC, shade, lit, g) {
    const mid = (b.s0 + b.s1) / 2, H = b.h, R = H + 4.2, inn = 2.6, inner = b.side > 0 ? b.a : b.b, outer = b.side > 0 ? b.b : b.a;
    const cuts = []; for (let i = 0; i <= 5; i++) cuts.push(lerp(b.s0, b.s1, i / 5));
    const run = (x0, y0, x1, y1, i0, col, n, flip) => {          // a wall or roof slope that follows the bend, as one shape
        const lo = cuts.map((s) => V.at(x0, y0, s)), hi = cuts.map((s, i) => V.at(x1, y1, i0 ? lerp(s, mid, i0 * 0.2) : s));
        if (lo.some((v) => v[2] < 0.6) || hi.some((v) => v[2] < 0.6)) return clipRun(c, V, x0, y0, x1, y1, b, tone(col, n, d, fogC, shade), flip, g);
        const a = lo.map(V.px), e = hi.map(V.px);
        if (facing([a[0], a[5], e[5]]) * flip <= 0) return false;
        const all = [...a, ...e.reverse()]; paint(c, all, css(tone(col, n, d, fogC, shade))); if (d < 80 && shade > 0.05) shut(g, all); let ar = 0; for (let i = 0; i < all.length; i++) { const p = all[i], q = all[(i + 1) % all.length]; ar += p[0] * q[1] - q[0] * p[1]; } return Math.abs(ar) / 2;
    };
    const top = [[b.a + inn, R, b.s0 + inn], [b.b - inn, R, b.s0 + inn], [b.b - inn, R, b.s1 - inn], [b.a + inn, R, b.s1 - inn]], tq = quad(V, top);
    const ends = [[b.s0, -1], [b.s1, 1]];
    for (const [s, dir] of ends) {                                // end walls
        const w = quad(V, [[b.a, 0, s], [b.b, 0, s], [b.b, H, s], [b.a, H, s]]);
        if (!w) continue;
        const n = V.dir(0, 0, dir, s), col = tone(b.col, n, d, fogC, shade);
        if (facing(w) * dir > 0) { paint(c, w, css(col)); if (d < 80 && shade > 0.05) shut(g, w); if (d < 150 && b.row < 2) panes(c, (u, y) => V.px(V.at(lerp(b.a + 1, b.b - 1, u), y, s)), 0, 5, 5, b, d, col, lit, shade, s + dir, g); }
        const sl = quad(V, [[b.a, H, s], [b.b, H, s], [b.b - inn, R, s - dir * inn], [b.a + inn, R, s - dir * inn]]);
        if (sl && facing(sl) * dir > 0) paint(c, sl, css(tone(SLATE, V.dir(0, 0.5, dir * 0.86, s), d, fogC, shade)));
    }
    if (tq && facing(tq) < 0) {                                   // flat roof with chimneys
        paint(c, tq, css(tone([112, 120, 130], V.dir(0, 1, 0, mid), d, fogC, shade)));
        if (d < 150) roof(c, V, b, R, d, fogC, shade, lit);
    }
    const n = V.dir(-b.side, 0, 0, mid), base = tone(b.col, n, d, fogC, shade);
    for (const [x, sd] of [[inner, b.side], [outer, -b.side]]) {
        if (sd !== b.side && b.row < 2) continue;
        const area = run(x, 0, x, H, 0, b.col, [-sd, 0, 0], sd);
        if (!area) continue;
        if (area > 700 && d < (b.row ? 100 : 180)) {                // no windows on a wall that is only a sliver
            let i0 = 0; while (i0 < 7 && (V.at(x, 0, lerp(b.s0, b.s1, i0 / 7))[2] < 0.8 || V.at(x, H, lerp(b.s0, b.s1, i0 / 7))[2] < 0.8)) i0++;
            if (i0 < 7) panes(c, (u, y) => V.px(V.at(x, y, lerp(b.s0, b.s1, u))), i0, 7, 7, b, d, sd === b.side ? base : tone(b.col, [-sd, 0, 0], d, fogC, shade), lit, shade, 0, g);
        }
        run(x, H, x + sd * inn, R, 1, SLATE, V.dir(-sd * 0.8, 0.6, 0, mid), sd);
    }
}
/** A wall that starts behind the lens: cut it at the lens. */
function clipRun(c, V, x0, y0, x1, y1, b, col, flip, g) {
    let a = b.s0; const ok = (s) => V.at(x0, y0, s)[2] > 0.7 && V.at(x1, y1, s)[2] > 0.7;
    while (a < b.s1 && !ok(a)) a += 0.4; if (a >= b.s1 - 1) return false;
    const q = quad(V, [[x0, y0, a], [x0, y0, b.s1], [x1, y1, b.s1], [x1, y1, a]]); if (!q || facing(q) * flip <= 0) return false;
    paint(c, q, css(col)); shut(g, q); return 1e5;
}

/** Zinc roof seen from above: seams, lit skylights, rows of chimney pots. */
function roof(c, V, b, R, d, fogC, shade, lit) {
    const s0 = b.s0 + 2.6, s1 = b.s1 - 2.6, a = b.a + 2.6, e = b.b - 2.6, mid = (s0 + s1) / 2, n = V.dir(0, 1, 0, mid), seam = css(tone([74, 82, 94], n, d, fogC, shade));
    c.strokeStyle = seam; c.lineWidth = Math.max(0.5, (F / d) * 0.1); c.beginPath();
    if (d < 110) for (let i = 1; i < 8; i++) { const q = quad(V, [[a, R, lerp(s0, s1, i / 8)], [e, R, lerp(s0, s1, i / 8)]]); if (q) { c.moveTo(...q[0]); c.lineTo(...q[1]); } }
    const r = quad(V, [[(a + e) / 2, R, s0], [(a + e) / 2, R, s1]]); if (r) { c.moveTo(...r[0]); c.lineTo(...r[1]); } c.stroke();
    const many = (list, col) => { if (!list.length) return; c.fillStyle = col; c.beginPath(); for (const q of list) { q.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.closePath(); } c.fill(); };
    const sky = [[], []], pots = [[], []];
    for (let i = 0; i < 6; i++) { const x = lerp(a + 1.4, e - 2.4, i % 2 ? 0.86 : 0.12), s = lerp(s0 + 1, s1 - 3, ((i >> 1) + 0.5) / 3), q = quad(V, [[x - 0.8, R, s], [x + 1, R, s], [x + 1, R, s + 2.3], [x - 0.8, R, s + 2.3]]); if (q) sky[hash(b.seed + i * 3) < lit * 0.75 ? 1 : 0].push(q); }
    many(sky[0], css(tone([62, 84, 108], n, d, fogC, shade))); many(sky[1], "#ffd892");
    if (d > 120) return;
    for (let i = 0; i < 2; i++) {
        const s = lerp(s0, s1, i ? 0.72 : 0.3), x0 = lerp(a, e, 0.3), x1 = lerp(a, e, 0.7), h = R + 2.2, z = s + 1.2;
        for (const w of [[[x0, R, s], [x1, R, s], [x1, h, s], [x0, h, s]], [[x1, R, z], [x0, R, z], [x0, h, z], [x1, h, z]], [[x0, R, z], [x0, R, s], [x0, h, s], [x0, h, z]], [[x1, R, s], [x1, R, z], [x1, h, z], [x1, h, s]]]) { const q = quad(V, w); if (q && facing(q) < 0) pots[0].push(q); }
        const q = quad(V, [[x0, h, s], [x1, h, s], [x1, h, z], [x0, h, z]]); if (q && facing(q) < 0) pots[1].push(q);
    }
    many(pots[0], css(tone([176, 112, 82], V.dir(0, 0.3, -0.9, mid), d, fogC, shade))); many(pots[1], css(tone([214, 146, 104], n, d, fogC, shade)));
}

/** Windows, shutters, ledges and balconies of one wall; pt(u, y) gives a picture point. Same-coloured parts share one path. */
function panes(c, pt, from, to, all, b, d, col, lit, shade, sd, g) {
    const fl = b.h / b.floors, fine = d < 56, U = [], Y = [];
    for (let i = from; i < to; i++) U.push((i + 0.28) / all, (i + 0.72) / all);
    for (let f = 0; f < b.floors; f++) Y.push((f + (f ? 0.14 : 0.06)) * fl, (f + (f ? 0.82 : 0.86)) * fl);
    const G = Y.map((y) => U.map((u) => pt(u, y))), glass = [[], []], dk = (m) => css(col.map((v) => v * m));
    for (let f = 0; f < b.floors; f++) for (let i = 0; i < to - from; i++) { const on = hash(b.seed * 3 + f * 13 + (i + from) * 5 + sd) < lit * 0.62; glass[on ? 1 : 0].push([G[f * 2][i * 2], G[f * 2][i * 2 + 1], G[f * 2 + 1][i * 2 + 1], G[f * 2 + 1][i * 2]]); }
    const go = (list, style) => { c.fillStyle = style; c.beginPath(); for (const q of list) { c.moveTo(q[0][0], q[0][1]); c.lineTo(q[1][0], q[1][1]); c.lineTo(q[2][0], q[2][1]); c.lineTo(q[3][0], q[3][1]); c.closePath(); } c.fill(); };
    const line = (y, w, style) => { c.strokeStyle = style; c.lineWidth = w; c.beginPath(); const n = u > 16 || d > 60 ? 4 : 2; for (let i = 0; i <= n; i++) { const p = pt(lerp(from, to, i / n) / all, y); i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]); } c.stroke(); };
    const u = F / Math.max(8, d);                                 // picture units per metre
    if (fine) go(glass[0].concat(glass[1]).map((q) => { const cx = (q[0][0] + q[2][0]) / 2, cy = (q[0][1] + q[2][1]) / 2; return q.map((p) => [cx + (p[0] - cx) * 1.34, cy + (p[1] - cy) * 1.12]); }), css(col.map((v) => Math.min(255, v * 1.14))));
    go(glass[0], css(mix(col.map((v) => v * 0.34), [70, 92, 116], 0.45 - 0.2 * shade)));
    if (glass[1].length) { go(glass[1], d > 150 ? "#f3c27c" : "#ffcf7a"); if (d < 150) { g.save(); g.globalAlpha = 0.34 * shade; g.fillStyle = "#ff9d3c"; g.beginPath(); for (const q of glass[1]) { q.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]))); g.closePath(); } g.fill(); g.restore(); } }
    if (fine) { c.strokeStyle = dk(0.75); c.lineWidth = Math.max(0.6, u * 0.07); c.beginPath(); for (const l of glass) for (const q of l) { c.moveTo((q[0][0] + q[1][0]) / 2, (q[0][1] + q[1][1]) / 2); c.lineTo((q[2][0] + q[3][0]) / 2, (q[2][1] + q[3][1]) / 2); } c.stroke(); }
    if (u > 16) {                                                 // close to the lens: glazing bars, sky in the glass, railings, stone courses
        const L2 = (a, b, k) => [lerp(a[0], b[0], k), lerp(a[1], b[1], k)], all4 = glass[0].concat(glass[1]);
        c.beginPath(); for (const q of all4) for (const k of [0.36, 0.7]) { c.moveTo(...L2(q[0], q[3], k)); c.lineTo(...L2(q[1], q[2], k)); } c.stroke();
        c.fillStyle = `rgba(190,214,228,${0.2 - 0.1 * shade})`; c.beginPath(); for (const q of glass[0]) { c.moveTo(...L2(q[0], q[3], 0.45)); c.lineTo(...L2(q[1], q[2], 0.8)); c.lineTo(...q[2]); c.lineTo(...q[3]); c.closePath(); } c.fill();
        c.strokeStyle = "rgba(18,20,28,0.75)"; c.lineWidth = Math.max(0.6, u * 0.035); c.beginPath();
        for (const f of [2, 5]) for (let i = from * 9; i < to * 9; i++) { const k = i / (all * 9); c.moveTo(...pt(k, f * fl + 0.2)); c.lineTo(...pt(k, f * fl + 1)); } c.stroke();
        c.strokeStyle = dk(0.86); c.lineWidth = Math.max(0.5, u * 0.04); for (let i = 1; i < 5; i++) { c.beginPath(); c.moveTo(...pt(from / all, i * fl / 5)); c.lineTo(...pt((from + 0.24) / all, i * fl / 5)); for (let b2 = from; b2 < to; b2++) { c.moveTo(...pt((b2 + 0.76) / all, i * fl / 5)); c.lineTo(...pt(Math.min(to, b2 + 1.24) / all, i * fl / 5)); } c.stroke(); }
    }
    c.lineCap = "butt";
    line(fl * 0.98, Math.max(0.8, u * 0.34), dk(0.72)); line(b.h, Math.max(1, u * 0.5), dk(1.16));
    if (d < 110) for (const f of [2, 5]) { if (fine) line(f * fl + 0.2, Math.max(0.7, u * 0.22), dk(1.1)); line(f * fl + (u > 16 ? 1 : 0.75), Math.max(0.6, u * (u > 16 ? 0.07 : 0.5)), "rgba(22,24,32,0.7)"); }   // iron balconies
    c.lineCap = "round";
}

function vehicle(c, V, k, d, fogC, shade, lit, g) {
    const w = 0.92, L = 2.2, box = (x0, x1, s0, s1, y0, y1, col, inset) => {
        const i = inset, f = [
            [[x0, y0, s0], [x1, y0, s0], [x1 - i, y1, s0 + i], [x0 + i, y1, s0 + i], [0, 0, -1]], [[x1, y0, s1], [x0, y0, s1], [x0 + i, y1, s1 - i], [x1 - i, y1, s1 - i], [0, 0, 1]],
            [[x0, y0, s1], [x0, y0, s0], [x0 + i, y1, s0 + i], [x0 + i, y1, s1 - i], [-1, 0, 0]], [[x1, y0, s0], [x1, y0, s1], [x1 - i, y1, s1 - i], [x1 - i, y1, s0 + i], [1, 0, 0]],
            [[x0 + i, y1, s0 + i], [x1 - i, y1, s0 + i], [x1 - i, y1, s1 - i], [x0 + i, y1, s1 - i], [0, 1, 0]]];
        for (const q of f) { const p = quad(V, q.slice(0, 4)); if (p && facing(p) < 0) paint(c, p, css(tone(col, V.dir(...q[4], k.s), d, fogC, shade))); }
    };
    const sh = quad(V, [[k.x - 1.2, 0, k.s - 2.5], [k.x + 1.2, 0, k.s - 2.5], [k.x + 1.2, 0, k.s + 2.5], [k.x - 1.2, 0, k.s + 2.5]]); if (sh) paint(c, sh, "rgba(20,18,26,0.5)");
    box(k.x - w, k.x + w, k.s - L, k.s + L, 0.28, 0.92, k.col, 0.06); if (d < 130) box(k.x - w * 0.88, k.x + w * 0.88, k.s - 1.5, k.s + 0.9, 0.92, 1.5, [58, 70, 86], 0.34);
    if (d < 120) for (const s of [-1, 1]) { const p = V.at(k.x + s * 0.62, 0.66, k.s - L - 0.02); if (p[2] > 1 && V.dir(0, 0, -1, k.s)[2] < 0) { const q = V.px(p), r = (0.2 * F) / p[2]; c.fillStyle = k.x > 0 ? "#ff5038" : "#fff1c8"; c.globalAlpha = 0.5 + 0.5 * lit; c.fillRect(q[0] - r, q[1] - r * 0.45, r * 2, r * 0.9); c.globalAlpha = 1; } }
}

function dust(S, c, after) {
    for (let i = 0; i < 70 * S.I; i++) {
        const t = after / 1000 - hash(i) * 0.5; if (t < 0) continue;
        const x = (hash(i + 11) - 0.5) * 1500, y = -430 + 260 * hash(i + 3) + 330 * t * t * (0.4 + hash(i + 6)) + 60 * t, a = t * (2 + 4 * hash(i + 2)) + i, w = 4 + 9 * hash(i + 8);
        if (i % 3) { c.globalAlpha = 0.75; c.fillStyle = i % 2 ? "#f3ead4" : "#5b5550"; c.beginPath(); c.moveTo(x + Math.cos(a) * w, y + Math.sin(a) * w * 0.6); c.lineTo(x + Math.cos(a + 1.7) * w, y + Math.sin(a + 1.7) * w * 0.6); c.lineTo(x - Math.cos(a) * w, y - Math.sin(a) * w * 0.6); c.lineTo(x - Math.cos(a + 1.7) * w, y - Math.sin(a + 1.7) * w * 0.6); c.fill(); c.globalAlpha = 1; } else S.puff(c, x, y, 60 + 120 * t, "#e6d5b4", 0.22 * clamp(1.6 - t));
    }
}

/** Two dreamers in the road, seen from behind, heads up. */
function people(S, c, V, t) {
    for (const [x, s, f, look, sway] of [[-1.9, 17.2, 1, { body: "#1b1f2b", limb: "#141722", back: "#10131c", skin: "#b98f72", hair: null, rim: "#ffd9a0", d1: [2.4, -2] }, 0], [0.1, 17.8, -1, { body: "#6b2530", limb: "#252a38", back: "#1d212c", skin: "#c99c7e", rim: "#ffd9a0", d1: [2.4, -2] }, 2]]) {
        const p = V.px(V.at(x, 0, s)), k = (2.75 / 400) * F / V.at(x, 0, s)[2], br = Math.sin(t * 0.003 + sway) * 2;
        S.puff(c, p[0], p[1], 120 * k * 2, "#0b0a10", 0.55, 22 * k * 2);
        c.save(); c.translate(p[0], p[1] - 4 * k); c.scale(k, k);
        const look2 = figure(c, { hip: [0, -207], lean: -0.03 * f, hand: [f * 34, -178 + br], hand2: [-f * 30, -174 - br], foot: [f * 16, -4], foot2: [-f * 22, 0], head: -0.34 * f }, { ...look, s: f > 0 ? 1 : 0.92 }, f);
        c.fillStyle = f > 0 ? "#3a2a20" : "#2a1812"; c.beginPath(); c.ellipse(look2.head[0] - f * 5, look2.head[1] - 7, 24, 25, -0.4 * f, 0, TAU); c.fill();   // hair
        if (f < 0) { c.beginPath(); c.moveTo(look2.head[0] - 16, look2.head[1]); c.quadraticCurveTo(look2.head[0] - 22, look2.head[1] + 46, look2.head[0] + 2, look2.head[1] + 56); c.quadraticCurveTo(look2.head[0] + 34, look2.head[1] + 44, look2.head[0] + 27, look2.head[1] - 4); c.fill(); }
        else { c.fillStyle = "#1b1f2b"; c.beginPath(); c.moveTo(-34, -305); c.quadraticCurveTo(-38, -230, -34, -158); c.lineTo(32, -158); c.quadraticCurveTo(36, -230, 34, -305); c.fill(); c.strokeStyle = "#0c0f16"; c.lineWidth = 3; c.beginPath(); c.moveTo(0, -215); c.lineTo(0, -158); c.stroke(); }
        c.restore();
    }
}

/** Marble table edge close to the lens, with the spinning top on it. */
function table(S, c, t, after, shade) {
    const push = keys(t, [[0, 0], [HIT, 0.35, ease.inOut], [3950, 1, ease.inOut]]), x = lerp(500, 556, push) * Math.min(1, S.hw / 780), y = lerp(322, 290, push), z = lerp(1.02, 1.3, push);
    c.save(); c.translate(x, y); c.scale(z, z);
    S.puff(c, 0, 120, 620, "#07060a", 0.75, 200);
    const gr = c.createLinearGradient(-420, 0, 420, 0); gr.addColorStop(0, "#5d5a60"); gr.addColorStop(0.3, "#b9b2a8"); gr.addColorStop(0.62, "#f4e6cd"); gr.addColorStop(1, "#8d8580");
    c.fillStyle = "#2b2523"; c.beginPath(); c.ellipse(0, 84, 430, 96, 0, 0, TAU); c.fill(); c.fillStyle = "#b58a4c"; c.beginPath(); c.ellipse(0, 74, 430, 96, 0, 0, TAU); c.fill();
    c.fillStyle = gr; c.beginPath(); c.ellipse(0, 64, 424, 92, 0, 0, TAU); c.fill();
    c.save(); c.clip(); c.strokeStyle = "rgba(96,90,96,0.35)"; for (let i = 0; i < 9; i++) { c.lineWidth = 1 + 2.4 * hash(i); c.beginPath(); const a = -430 + i * 105; c.moveTo(a, 160); c.bezierCurveTo(a + 60 * hash(i + 1), 90, a + 190 * hash(i + 2), 60, a + 250, -40); c.stroke(); }
    // the top mirrored in the polished stone, and its shadow
    const spin = t * 0.034, wob = after > 900 ? 0.055 * seg(after, 900, 2300, ease.in2) : 0, lean = 0.035 * Math.sin(t * 0.006) + wob * Math.sin(t * 0.011) * 2.4;
    S.puff(c, -70, 84, 210, "#1a1418", 0.65, 26); c.globalAlpha = 0.28; c.save(); c.translate(0, 72); c.scale(1, -0.62); spinner(c, spin, lean); c.restore(); c.globalAlpha = 1; c.restore();
    S.puff(c, 0, 72, 40, "#0c090c", 0.9, 8);
    c.save(); c.translate(0, 72); spinner(c, spin, lean); c.restore();
    S.both((k) => { k.save(); if (k === S.g) { k.translate(x, y); k.scale(z, z); } S.puff(k, 58 + lean * 90, -38, 34, "#fff0cf", 0.55 + 0.35 * Math.sin(spin * 2), 12); k.restore(); });
    c.restore();
}
/** Turned metal: the outline is a lathe profile, the light bands slide round it. */
function spinner(c, spin, lean) {
    c.save(); c.rotate(lean);
    const prof = [[0, 0], [5, -9], [12, -26], [34, -54], [74, -86], [80, -96], [76, -106], [42, -120], [17, -132], [9, -148], [7.5, -196], [10, -203], [9, -211], [0, -214]];
    c.beginPath(); prof.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); [...prof].reverse().forEach((p) => c.lineTo(-p[0], p[1])); c.closePath();
    const m = c.createLinearGradient(-80, 0, 80, 0); m.addColorStop(0, "#1c1d24"); m.addColorStop(0.16, "#6a6f7c"); m.addColorStop(0.3, "#2c2e38"); m.addColorStop(0.52, "#8f929c"); m.addColorStop(0.7, "#fff4dc"); m.addColorStop(0.8, "#c9a673"); m.addColorStop(1, "#3a2b22"); c.fillStyle = m; c.fill();
    c.save(); c.clip();
    const v = c.createLinearGradient(0, -214, 0, 0); v.addColorStop(0, "rgba(255,255,255,0.18)"); v.addColorStop(0.42, "rgba(255,240,214,0.28)"); v.addColorStop(0.53, "rgba(20,16,24,0.1)"); v.addColorStop(0.6, "rgba(14,12,20,0.62)"); v.addColorStop(1, "rgba(10,8,14,0.72)"); c.fillStyle = v; c.fillRect(-90, -220, 180, 230);
    for (let i = 0; i < 3; i++) { const a = spin + (i * TAU) / 3; if (Math.cos(a) < 0) continue; c.globalAlpha = 0.6 * Math.cos(a); c.strokeStyle = "#fff6e2"; c.lineWidth = 5; for (const [py, w] of [[-97, 80], [-72, 54], [-122, 38]]) { c.beginPath(); c.ellipse(0, py, w, w * 0.13, 0, a + 0.3, a + 1); c.stroke(); } }
    c.globalAlpha = 1; for (const [py, w, col] of [[-97, 81, "rgba(255,246,226,0.9)"], [-120, 43, "rgba(30,28,36,0.6)"], [-133, 18, "rgba(255,240,214,0.6)"]]) { c.strokeStyle = col; c.lineWidth = 2.4; c.beginPath(); c.ellipse(0, py, w, w * 0.13, 0, 0, Math.PI); c.stroke(); }
    c.restore(); c.restore();
}

/** Heavy plain capitals; each letter folds up from the ground like the street did. */
function title(S, t) {
    if (t < HIT + 240) return;
    const { ctx, g } = S, out = 1 - seg(t, 3700, 3920), chars = [...S.text], size = 138, F2 = "900 $px 'Helvetica Neue', Helvetica, Arial, 'Liberation Sans', sans-serif";
    ctx.save(); ctx.font = F2.replace("$", size); const ws = chars.map((q) => ctx.measureText(q).width + 7), W = ws.reduce((a, b) => a + b, 0), fit = Math.min(1, (S.w * 0.84) / W); ctx.restore();
    for (const c of [ctx, g]) {
        c.save(); c.globalAlpha = out; c.translate(0, -30); c.scale(fit, fit); c.font = F2.replace("$", size); c.textAlign = "center"; c.textBaseline = "alphabetic";
        if (c === ctx) S.puff(c, 0, -40, W * 0.72, "#1c0d06", 0.82 * seg(t, HIT + 240, HIT + 700), 190);
        let x = -W / 2;
        chars.forEach((q, i) => {
            const k = seg(t, HIT + 260 + i * 52, HIT + 640 + i * 52, ease.outBack), cx = x + ws[i] / 2; x += ws[i]; if (k <= 0) return;
            c.save(); c.translate(cx, 12); c.transform(1, 0, (1 - k) * 0.9, Math.max(0.02, k), 0, 0);
            if (c === ctx) { c.fillStyle = "rgba(4,6,12,0.8)"; c.fillText(q, 5, 6); const m = c.createLinearGradient(0, -size * 0.74, 0, 0); m.addColorStop(0, "#ffffff"); m.addColorStop(0.5, "#f6ead4"); m.addColorStop(0.53, "#d9c6a6"); m.addColorStop(1, "#fff8ea"); c.fillStyle = m; } else { c.globalAlpha = out * 0.2; c.fillStyle = "#ffc98a"; }
            c.fillText(q, 0, 0); c.restore();
        });
        c.restore();
    }
    S.bloom(0.6);
}
