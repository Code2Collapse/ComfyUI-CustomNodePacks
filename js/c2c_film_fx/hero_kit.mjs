/**
 * c2c_film_fx/hero_kit.mjs - solid, lit figures and clouds for the hero scenes (L9.511). No dependencies beyond lib.mjs.
 *
 * A figure is a set of round 3D forms (bones and muscles). sculpt() turns them ONCE into a shaded picture: height per
 * pixel -> surface direction -> key, fill and rim light, plus darkening in the creases. A scene then only copies that
 * picture, so a detailed body costs the same per frame as a sticker.
 * Space: x right, y down, z towards the viewer. Units are scene units. Everything is drawn here; no picture files.
 */
import { clamp, hash, layout, lerp, traceLine } from "./lib.mjs";

export const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const smooth = (a, b, v) => { const k = clamp((v - a) / (b - a)); return k * k * (3 - 2 * k); };
export const rgb = (hex) => { const n = parseInt(hex.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
const lin = (hex) => rgb(hex).map((v) => (v / 255) ** 2.2);

/** Body axes: r = the figure's side axis, u = up, f = where it looks. yaw turns it, pitch tips it to us, roll leans it. */
export function basis(yaw = 0, pitch = 0, roll = 0) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
    const go = ([x, y, z]) => {
        const x1 = x * cy + z * sy, z1 = -x * sy + z * cy, y2 = y * cp + z1 * sp, z2 = -y * sp + z1 * cp;
        return [x1 * cr - y2 * sr, x1 * sr + y2 * cr, z2];
    };
    return { r: go([1, 0, 0]), u: go([0, -1, 0]), f: go([0, 0, 1]) };
}
export const at = (o, B, x, y, z, s = 1) => [0, 1, 2].map((i) => o[i] + (B.r[i] * x + B.u[i] * y + B.f[i] * z) * s);

/** Tapered round bar from a to b. */
export const bar = (a, b, ra, rb, m, o = {}) => ({ a, b, ra, rb, m, k: 5, ...o });
/** Egg at c with axes B.r/u/f and radii r. */
export function egg(c, B, r, m, o = {}) {
    const A = [B.r, B.u, B.f], M = (i, j) => A.reduce((q, v, n) => q + (v[i] * v[j]) / (r[n] * r[n]), 0);
    const ext = (i) => Math.sqrt(A.reduce((q, v, n) => q + (v[i] * r[n]) ** 2, 0));
    return { c, M: [M(0, 0), M(0, 1), M(1, 1), M(0, 2), M(1, 2), M(2, 2)], ex: ext(0), ey: ext(1), m, k: 5, ...o };
}
/** Axes of a bone: u points back along it, f is as near `front` as it can be. */
function boneAxes(d, front) {
    const u = norm([-d[0], -d[1], -d[2]]);
    let f = sub(front, u.map((v) => v * dot(front, u)));
    if (Math.hypot(...f) < 0.05) f = cross(u, [1, 0, 0]);
    f = norm(f);
    return { r: cross(f, u), u, f };
}

/**
 * Athletic body. p: { pel:[x,y,z], P, C, H (axes of pelvis, chest, head), armL/armR: [upper dir, fore dir], legL/legR:
 * [thigh dir, shin dir, foot dir] }. m: material numbers { suit, arm, glove, leg, boot, skin, trunk, belt, head }.
 * Returns { prims, j } with the joint points. L / R = the side at -r / +r.
 */
export function body(p, m, s = 1, o = {}) {
    const out = [], j = {}, bulk = o.bulk ?? 1, P = p.P, C = p.C || P, pel = p.pel;
    const E = (c, B, r, mm, x) => out.push(egg(c, B, r.map((v) => v * s), mm, { k: 11 * s, ...x }));
    const Bn = (a, b, ra, rb, mm, x) => out.push(bar(a, b, ra * s, rb * s, mm, { k: 11 * s, ...x }));
    const ch = at(pel, P, 0, 44, 0, s), c = (x, y, z) => at(ch, C, x, y - 44, z, s);
    const T = { tag: "torso" }, PT = { tag: "pel" };
    E(at(pel, P, 0, 8, 0, s), P, [35, 27, 24], m.trunk ?? m.suit, PT);
    E(at(pel, P, 0, 46, 0, s), C, [32, 48, 22], m.suit, T);
    E(c(0, 118, -2), C, [46 * bulk, 46, 29], m.suit, { ...T, k: 18 * s });
    for (const q of [-1, 1]) {
        Bn(c(q * 38 * bulk, 130, -6), c(q * 20, 40, -2), 23, 15, m.suit, { ...T, k: 20 * s });   // back wing, down to the waist
        E(c(q * 22, 131, 17), C, [29, 21, 11.5], m.suit, { ...T, k: 10 * s });          // chest
        for (const [y, w] of [[92, 10.5], [73, 10.5], [54, 10]]) E(c(q * 10, y, 16.5), C, [w, 10.5, 7], m.suit, { ...T, k: 4.5 * s });
        Bn(c(q * 8, 176, -5), c(q * 54, 154, -5), 15, 13, m.suit, T);                // neck to shoulder
    }
    E(c(0, 28, 16), C, [17, 18, 8], m.suit, T);
    const nk = c(0, 164, 0), hd = add(c(0, 190, 3), p.H.u, 27 * s);
    Bn(nk, add(hd, p.H.u, -12 * s), 17 * (o.neck ?? 1), 15 * (o.neck ?? 1), m.neck ?? m.skin, { tag: "neck" });
    j.neck = nk; j.head = hd; j.chest = c(0, 124, 30);
    for (const [q, K] of [[-1, "L"], [1, "R"]]) {
        const arm = p["arm" + K], leg = p["leg" + K];
        const lift = clamp(-dot(norm(arm[0]), C.u.map((v) => -v)) * 0.5 + 0.2, 0, 1) * 12;
        const sh = c(q * (62 * bulk - lift * 0.4), 146 + lift, 0), ud = norm(arm[0]), el = add(sh, ud, 96 * s), fd = norm(arm[1]), wr = add(el, fd, 84 * s);
        const back = sub(ud, fd), bend = Math.hypot(...back) > 0.15 ? norm(sub(fd, ud)) : C.f, UA = boneAxes(ud, bend), FA = boneAxes(fd, C.f);
        E(add(sh, ud, 9 * s), UA, [22, 29, 22], m.arm ?? m.suit, { tag: "arm" });
        Bn(sh, el, 18, 14, m.arm ?? m.suit, { tag: "arm" });
        E(at(add(sh, ud, 50 * s), UA, 0, 0, 7, s), UA, [14, 29, 13], m.arm ?? m.suit, { tag: "arm", k: 8 * s });
        E(at(add(sh, ud, 46 * s), UA, 0, 0, -8, s), UA, [15, 32, 12], m.arm ?? m.suit, { tag: "arm", k: 8 * s });
        const cut = { seg: { o: el, d: fd, len: 84 * s, cut: o.gloveCut ?? 0.45, m: m.glove } };
        Bn(el, wr, 14, 9.5, m.arm ?? m.suit, { tag: "arm", ...cut });
        E(add(el, fd, 25 * s), FA, [16, 29, 14.5], m.arm ?? m.suit, { tag: "arm", ...cut });
        if (o.cuff) Bn(add(el, fd, 34 * s), add(el, fd, 40 * s), 16.5, 16, m.glove, { tag: "arm" });
        const hk = p["hand" + K] || "fist", hc = add(wr, fd, 13 * s), g = { tag: "hand", k: 2.5 * s };
        if (hk === "fist") {
            E(hc, FA, [13.5, 14, 12], m.glove, g);
            for (let i = 0; i < 4; i++) { const x = (i - 1.5) * 6.4; Bn(at(hc, FA, x, -9, 4, s), at(hc, FA, x, -5, 12, s), 4.4, 4, m.glove, { ...g, k: 1 * s }); }
            Bn(at(hc, FA, -q * 11, 4, 7, s), at(hc, FA, q * 2, -2, 15, s), 4.4, 4, m.glove, { ...g, k: 1 * s });
        } else {
            E(hc, FA, [11, 14, 6.5], m.glove, g);
            for (let i = 0; i < 4; i++) { const x = (i - 1.5) * 5.6; Bn(at(hc, FA, x, -10, 1, s), at(hc, FA, x * 1.5, -32 + Math.abs(i - 1.4) * 3, 4, s), 3.6, 2.6, m.glove, { ...g, k: 1 * s }); }
            Bn(at(hc, FA, -q * 9, 2, 2, s), at(hc, FA, -q * 19, -15, 5, s), 4.2, 3, m.glove, g);
        }
        j["sh" + K] = sh; j["el" + K] = el; j["wr" + K] = wr; j["hand" + K] = hc;
        const hp = at(pel, P, q * 22, -4, 0, s), td = norm(leg[0]), kn = add(hp, td, 148 * s), sd = norm(leg[1]), an = add(kn, sd, 142 * s), ft = norm(leg[2]);
        const kf = Math.hypot(...sub(td, sd)) > 0.12 ? norm(sub(td, sd)) : P.f, TA = boneAxes(td, kf), SA = boneAxes(sd, kf), bt = { seg: { o: kn, d: sd, len: 142 * s, cut: o.bootCut ?? 0.3, m: m.boot } };
        const tr = { seg: { o: hp, d: td.map((v) => -v), len: 148 * s, cut: -(o.trunkCut ?? 0.2), m: m.trunk ?? m.leg ?? m.suit } };
        const L = m.leg ?? m.suit;
        Bn(hp, kn, 29, 17, L, { tag: "leg", k: 14 * s, ...tr });
        E(at(add(hp, td, 62 * s), TA, q * 12, 0, 8, s), TA, [15, 50, 16], L, { tag: "leg", k: 14 * s, ...tr });
        E(at(add(hp, td, 72 * s), TA, -q * 10, 0, 8, s), TA, [14, 50, 15], L, { tag: "leg", k: 14 * s, ...tr });
        E(at(add(hp, td, 60 * s), TA, 0, 0, -10, s), TA, [18, 52, 17], L, { tag: "leg", ...tr });
        E(at(kn, TA, 0, 0, 5, s), TA, [14, 17, 13], L, { tag: "leg", k: 10 * s });
        Bn(kn, an, 16, 10.5, L, { tag: "leg", ...bt });
        E(at(add(kn, sd, 42 * s), SA, 3 * q, 0, -8, s), SA, [17, 38, 16], L, { tag: "leg", ...bt });
        if (o.cuffBoot) Bn(add(kn, sd, 44 * s), add(kn, sd, 50 * s), 19, 18.5, m.boot, { tag: "leg", k: 2 });
        const he = add(an, sd, 11 * s), toe = add(he, ft, 46 * s);
        Bn(an, he, 12, 13, m.boot, { tag: "foot" }); Bn(he, toe, 13, 9.5, m.boot, { tag: "foot" }); Bn(add(he, ft, 26 * s), toe, 13, 10, m.boot, { tag: "foot" });
        j["hip" + K] = hp; j["kn" + K] = kn; j["an" + K] = an; j["toe" + K] = toe;
    }
    // head: skull, jaw, brow, nose
    const H = p.H, h = (x, y, z) => at(hd, H, x, y, z, s), HT = { tag: "head", k: 7 * s }, sk = m.head ?? m.skin;
    E(h(0, 11, -5), H, [25.5, 29, 31], sk, HT); E(h(0, -8, 7), H, [20, 26, 21], sk, { ...HT, k: 7 * s }); E(h(0, -28, 17), H, [11, 8, 9], sk, HT);
    for (const q of [-1, 1]) { E(h(q * 12, -2, 18), H, [9, 8, 8], sk, HT); E(h(q * 13, -21, 8), H, [8, 8, 11], sk, HT); if (!o.noEars) E(h(q * 25, 0, -5), H, [4, 9, 6], sk, HT); }
    E(h(0, 10.5, 24), H, [18, 4.5, 5], sk, HT); Bn(h(0, 7, 26), h(0, -5, 32), 3, 4.6, sk, HT); E(h(0, -15.5, 25), H, [8, 3, 4], sk, { ...HT, k: 2 * s });
    j.h = h; j.H = H; j.C = C; j.P = P; j.s = s; j.c = c; j.pel = pel;
    return { prims: out, j };
}

/** Deterministic smooth noise; tiles every `per` cells when given. */
function vnoise(x, y, seed, per = 0) {
    const X = Math.floor(x), Y = Math.floor(y), a = x - X, b = y - Y, u = a * a * (3 - 2 * a), v = b * b * (3 - 2 * b);
    const g = (i, j) => { if (per) { i = ((i % per) + per) % per; j = ((j % per) + per) % per; } let n = Math.imul(i, 374761393) ^ Math.imul(j, 668265263) ^ Math.imul(seed, 1274126177); n = Math.imul(n ^ (n >>> 13), 1274126177); return ((n ^ (n >>> 16)) >>> 0) / 4294967296; };
    return lerp(lerp(g(X, Y), g(X + 1, Y), u), lerp(g(X, Y + 1), g(X + 1, Y + 1), u), v);
}
export function fbm(x, y, seed = 1, oct = 5, per = 0) {
    let s = 0, a = 0.5, n = 0;
    for (let i = 0; i < oct; i++) { s += a * vnoise(x, y, seed + i, per); n += a; a *= 0.5; x *= 2; y *= 2; if (per) per *= 2; }
    return s / n;
}

let _tile = null;                                         // one grain picture for every material, made once
function tile() {
    if (_tile) return _tile;
    const n = new Float32Array(65536), x = new Float32Array(65536), y = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) n[i] = fbm((i & 255) / 16, (i >> 8) / 16, 5, 4, 16) - 0.5;
    for (let i = 0; i < 65536; i++) { x[i] = (n[i] - n[(i & 65280) | ((i + 1) & 255)]) * 6; y[i] = (n[i] - n[(i + 256) & 65535]) * 6; }
    return (_tile = { n, x, y });
}

/**
 * Paint prims into canvas context c (its transform gives the scale; 0,0 is the middle of the canvas).
 * mats: [{ col, spec, gloss, sheen, tex }]. lights: [{ d:[x,y,z], col, i, rim }] (rim > 0: only near the outline).
 * local: { tag: { o, B, s, fn(x,y,z,m) -> m } } changes the material by place; decals: [{ tag, o, B, s, w, h, img, z }].
 */
export function sculpt(c, cv, prims, { mats, lights, amb = ["#1a2233", "#0a0a10"], local = {}, decals = [], ao = 1, expo = 1 }) {
    const W = cv.width, H = cv.height, k = c.getTransform().a, N = W * H, Z = new Float32Array(N).fill(-1e6), A = new Float32Array(N), Q = new Uint8Array(N);
    const ox = W / 2, oy = H / 2;
    prims.forEach((p, idx) => {
        let x0, x1, y0, y1;
        if (p.c) { x0 = p.c[0] - p.ex; x1 = p.c[0] + p.ex; y0 = p.c[1] - p.ey; y1 = p.c[1] + p.ey; }
        else { const R = Math.max(p.ra, p.rb); x0 = Math.min(p.a[0], p.b[0]) - R; x1 = Math.max(p.a[0], p.b[0]) + R; y0 = Math.min(p.a[1], p.b[1]) - R; y1 = Math.max(p.a[1], p.b[1]) + R; }
        const X0 = Math.max(0, Math.floor(x0 * k + ox) - 1), X1 = Math.min(W - 1, Math.ceil(x1 * k + ox) + 1), Y0 = Math.max(0, Math.floor(y0 * k + oy) - 1), Y1 = Math.min(H - 1, Math.ceil(y1 * k + oy) + 1);
        const kk = p.k, M = p.M; let dx, dy, L2, dr, dz;
        if (!p.c) { dx = p.b[0] - p.a[0]; dy = p.b[1] - p.a[1]; L2 = dx * dx + dy * dy || 1e-6; dr = p.rb - p.ra; dz = p.b[2] - p.a[2]; }
        for (let Y = Y0; Y <= Y1; Y++) {
            const y = (Y + 0.5 - oy) / k;
            for (let X = X0, i = Y * W + X0; X <= X1; X++, i++) {
                const x = (X + 0.5 - ox) / k; let z, al;
                if (p.c) {
                    const u = x - p.c[0], v = y - p.c[1], b = M[3] * u + M[4] * v, q = M[0] * u * u + 2 * M[1] * u * v + M[2] * v * v - 1, D = b * b - M[5] * q;
                    const e = D / M[5]; al = clamp(e * Math.min(p.ex, p.ey) * k * 0.5 + 0.5);
                    if (al <= 0) continue;
                    z = p.c[2] + (-b + Math.sqrt(Math.max(0, D))) / M[5];
                } else {
                    const u = x - p.a[0], v = y - p.a[1], t = clamp((u * dx + v * dy) / L2), r = p.ra + dr * t, ex = u - dx * t, ey = v - dy * t, d2 = ex * ex + ey * ey, d = Math.sqrt(d2);
                    al = clamp((r - d) * k + 0.5);
                    if (al <= 0) continue;
                    z = p.a[2] + dz * t + Math.sqrt(Math.max(0, r * r - d2));
                }
                if (al > A[i]) A[i] = al;
                const o = Z[i], d = z - o;
                if (d > -kk) { if (d > 0) Q[i] = idx; Z[i] = d >= kk ? z : Math.max(z, o) + ((kk - Math.abs(d)) ** 2) / (4 * kk); }
            }
        }
    });
    // skin over the muscles: average the height with near neighbours, but never across a step in depth
    const soft = prims.map((p) => (p.tag === "hand" || p.tag === "x" ? 0 : p.tag === "head" ? Math.max(1, Math.round(1.1 * k)) : Math.max(1, Math.round((p.skin ?? 3.4) * k)))), Z2 = new Float32Array(N);
    for (let pass = 0; pass < 2; pass++) for (const st of [1, W]) {
        Z2.set(Z);
        for (let i = 0; i < N; i++) {
            const z = Z2[i]; if (z < -1e5) continue;
            const r = soft[Q[i]]; if (!r) continue;
            let a = z, n = 1;
            for (let d = st, e = 1; e <= r; e++, d += st) { const l = i - d, q = i + d, u = l >= 0 ? Z2[l] : -1e6, v = q < N ? Z2[q] : -1e6; if (Math.abs(u - z) > 4 + e * 2.2 / k || Math.abs(v - z) > 4 + e * 2.2 / k) break; a += u + v; n += 2; }
            Z[i] = a / n;
        }
    }
    // crease darkening: compare each height with the mean height around it
    const R = Math.max(2, Math.round(11 * k)), sum = new Float32Array(N), cnt = new Float32Array(N), t1 = new Float32Array(N), t2 = new Float32Array(N);
    for (let y = 0; y < H; y++) { let a = 0, n = 0; const r = y * W; for (let x = -R; x < W; x++) { const p = x + R, q = x - R - 1; if (p < W && Z[r + p] > -1e5) { a += Z[r + p]; n++; } if (q >= 0 && Z[r + q] > -1e5) { a -= Z[r + q]; n--; } if (x >= 0) { t1[r + x] = a; t2[r + x] = n; } } }
    for (let x = 0; x < W; x++) { let a = 0, n = 0; for (let y = -R; y < H; y++) { const p = y + R, q = y - R - 1; if (p < H) { a += t1[p * W + x]; n += t2[p * W + x]; } if (q >= 0) { a -= t1[q * W + x]; n -= t2[q * W + x]; } if (y >= 0) { sum[y * W + x] = a; cnt[y * W + x] = n; } } }
    const img = c.createImageData(W, H), D = img.data, ms = mats.map((m) => ({ ...m, l: lin(m.col), g: m.gloss ?? 24, sp: m.spec ?? 0.15, sh: m.sheen ?? 0, tx: m.tex ?? 0 }));
    const ls = lights.map((l) => { const d = norm(l.d); return { d, c: lin(l.col).map((v) => v * l.i), rim: l.rim || 0, h: norm([d[0], d[1], d[2] + 1]) }; });
    const up = lin(amb[0]), dn = lin(amb[1]), loc = prims.map((p) => local[p.tag] || null), dec = prims.map((p) => decals.filter((d) => d.tag === p.tag));
    for (const d of decals) d.px = d.img.getContext("2d").getImageData(0, 0, d.img.width, d.img.height);
    const inv = (p, q) => { const e = sub(p, q.o); return [dot(e, q.B.r) / q.s, dot(e, q.B.u) / q.s, dot(e, q.B.f) / q.s]; };
    for (let Y = 0, i = 0; Y < H; Y++) for (let X = 0; X < W; X++, i++) {
        if (A[i] <= 0 || Z[i] < -1e5) continue;
        const z = Z[i], far = 1.2 / k, zl = X > 0 && Z[i - 1] > -1e5 ? Z[i - 1] : z - far * 3, zr = X < W - 1 && Z[i + 1] > -1e5 ? Z[i + 1] : z - far * 3, zu = Y > 0 && Z[i - W] > -1e5 ? Z[i - W] : z - far * 3, zd = Y < H - 1 && Z[i + W] > -1e5 ? Z[i + W] : z - far * 3;
        // at a step in depth use the nearer side, so an arm in front of the chest keeps a round edge
        const dl = z - zl, dR = zr - z, du = z - zu, dd = zd - z, wl = 1 / (1 + (dl / 5) ** 4), wr = 1 / (1 + (dR / 5) ** 4), wu = 1 / (1 + (du / 5) ** 4), wd = 1 / (1 + (dd / 5) ** 4);
        const gx = (2 * (dl * wl + dR * wr)) / (wl + wr), gy = (2 * (du * wu + dd * wd)) / (wu + wd), gl = Math.min(1, 5.2 / k / (Math.hypot(gx, gy) || 1));
        let nx = (-gx * gl * k) / 2, ny = (-gy * gl * k) / 2, nz = 1; const p = prims[Q[i]], w = [(X + 0.5 - ox) / k, (Y + 0.5 - oy) / k, z];
        let m = p.m;
        if (p.seg) { const e = p.seg; if (((w[0] - e.o[0]) * e.d[0] + (w[1] - e.o[1]) * e.d[1] + (w[2] - e.o[2]) * e.d[2]) / e.len > e.cut) m = e.m; }
        const lc = loc[Q[i]]; if (lc) { const q = inv(w, lc); m = lc.fn(q[0], q[1], q[2], m, p); }
        const mt = ms[m]; let cr = mt.l[0], cg = mt.l[1], cb = mt.l[2], glow = mt.glow || 0;
        if (mt.tx) { const T = tile(), f = mt.tf || 1, q = ((((w[1] * f * 2) | 0) & 255) << 8) + (((w[0] * f * 2) | 0) & 255), n = T.n[q]; nx += T.x[q] * mt.tx; ny += T.y[q] * mt.tx; const v = 1 + n * mt.tx * 1.5; cr *= v; cg *= v; cb *= v; }
        const il = 1 / Math.sqrt(nx * nx + ny * ny + 1); nx *= il; ny *= il; nz = il;
        for (const d of dec[Q[i]]) { const q = inv(w, d); if (q[2] < (d.z ?? 0) || nx * d.B.f[0] + ny * d.B.f[1] + nz * d.B.f[2] < 0.3) continue; const u = Math.floor((q[0] / d.w + 0.5) * d.img.width), v = Math.floor((0.5 - q[1] / d.h) * d.img.height); if (u < 0 || v < 0 || u >= d.img.width || v >= d.img.height) continue; const o = (v * d.img.width + u) * 4, a = d.px.data[o + 3] / 255; if (a > 0) { cr = lerp(cr, (d.px.data[o] / 255) ** 2.2, a); cg = lerp(cg, (d.px.data[o + 1] / 255) ** 2.2, a); cb = lerp(cb, (d.px.data[o + 2] / 255) ** 2.2, a); if (d.glow) glow = Math.max(glow, d.glow * a); } }
        const mean = cnt[i] ? sum[i] / cnt[i] : z, oc = clamp(1 - Math.max(0, mean - z) * 0.042 * ao, 0.25, 1) * clamp(1 + (z - mean) * 0.006, 0.9, 1.12), hm = 0.5 - ny * 0.5, fr = (1 - nz) ** 3;
        let r = cr * lerp(dn[0], up[0], hm) * oc, g = cg * lerp(dn[1], up[1], hm) * oc, b = cb * lerp(dn[2], up[2], hm) * oc;
        for (const l of ls) {
            const q = nx * l.d[0] + ny * l.d[1] + nz * l.d[2]; let f, s;
            if (l.rim) { const e = clamp(q) * (1 - nz) ** l.rim; f = e * 0.6; s = e * (mt.rim ?? 0.16 + mt.sp * 0.6 + mt.sh * 0.6); }
            else { f = clamp((q + 0.12) / 1.12) * oc; const hh = clamp(nx * l.h[0] + ny * l.h[1] + nz * l.h[2]); s = q > 0 ? (hh ** mt.g * mt.sp + fr * mt.sh * q) * oc : 0; }
            r += l.c[0] * (cr * f + s); g += l.c[1] * (cg * f + s); b += l.c[2] * (cb * f + s);
        }
        if (glow) { r = lerp(r, cr * 2, glow); g = lerp(g, cg * 2, glow); b = lerp(b, cb * 2, glow); }
        const tm = (v) => { v *= expo; return Math.min(255, 255 * ((v * (1 + v / 6)) / (1 + v)) ** 0.4545 * 1.08); }, o = i * 4;
        D[o] = tm(r); D[o + 1] = tm(g); D[o + 2] = tm(b); D[o + 3] = A[i] * 255;
    }
    c.putImageData(img, 0, 0);
}

/** A small picture to wrap on a chest or a face. */
export function decal(w, h, paint) { const c = document.createElement("canvas"); c.width = w; c.height = h; paint(c.getContext("2d"), w, h); return c; }

/** One cumulus: round lumps on a flat base, lumps on lumps, then broken up at the rim. col = [shadow, body, lit]. */
export function cloud(c, cv, { seed = 1, light = [-0.6, -0.8], col, dens = 1, lumps = 26 }) {
    const W = cv.width, H = cv.height, Z = new Float32Array(W * H).fill(-1), img = c.createImageData(W, H), D = img.data, C = col.map(rgb), R = (n) => hash(seed * 31.7 + n), base = H * 0.72, balls = [];
    for (let i = 0; i < lumps; i++) { const q = (R(i) + R(i + 90)) - 1, r = H * (0.1 + 0.16 * (1 - Math.abs(q)) * (0.5 + R(i + 40))); balls.push([W * (0.5 + q * 0.4), base - r * 0.45 - R(i + 60) * H * 0.22 * (1 - q * q), r, (R(i + 20) - 0.5) * H * 0.2]); }
    for (let i = 0, n = balls.length; i < n * 3; i++) { const b = balls[i % n], a = -Math.PI * (0.02 + R(i + 200) * 0.96), r = b[2] * (0.28 + R(i + 300) * 0.3); balls.push([b[0] + Math.cos(a) * b[2] * 0.82, b[1] + Math.sin(a) * b[2] * 0.82, r, b[3] + b[2] * (R(i + 400) - 0.2) * 0.7]); }
    for (const [x, y, r, z] of balls) for (let Y = Math.max(0, (y - r) | 0); Y < Math.min(H, y + r); Y++) for (let X = Math.max(0, (x - r) | 0); X < Math.min(W, x + r); X++) { const d = (X - x) ** 2 + (Y - y) ** 2; if (d < r * r) { const v = z + H + Math.sqrt(r * r - d), i = Y * W + X; if (v > Z[i]) Z[i] = v; } }
    const F = new Float32Array(W * H), bl = Math.max(1, Math.round(H * 0.03)), L = norm([light[0], light[1], 0.35]);
    const A = new Float32Array(W * H); for (let i = 0; i < A.length; i++) A[i] = Z[i] > 0 ? 1 : 0;
    const blur = (S, r) => { for (const [n, m, sn, sm] of [[H, W, W, 1], [W, H, 1, W]]) for (let a = 0; a < n; a++) { let q = 0, o = a * sn; const t = new Float32Array(m); for (let x = -r; x < m; x++) { if (x + r < m) q += S[o + (x + r) * sm]; if (x - r - 1 >= 0) q -= S[o + (x - r - 1) * sm]; if (x >= 0) t[x] = q / (2 * r + 1); } for (let x = 0; x < m; x++) S[o + x * sm] = t[x]; } };
    for (let i = 0; i < F.length; i++) F[i] = Z[i] > 0 ? Z[i] : H * 0.75;
    blur(F, bl); blur(F, bl); blur(A, bl * 3); blur(A, bl * 2);
    const N = new Float32Array(W * H); for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) if (A[i] > 0.01) { N[i] = fbm((x / H) * 7, (y / H) * 7, seed + 5, 5) - 0.5; F[i] += N[i] * H * 0.05; }
    for (let y = 1, i = W; y < H - 1; y++) for (let x = 0; x < W; x++, i++) {
        const a = smooth(0.12, 0.95, A[i] + N[i] * 1.5 * (1.15 - A[i])) * smooth(0, 0.06, Math.min(x / W, 1 - x / W, y / H, 1 - y / H)); if (a <= 0) continue;
        let nx = -(F[i + 1] - F[i - 1]) / 2, ny = -(F[i + W] - F[i - W]) / 2; const il = 1 / Math.sqrt(nx * nx + ny * ny + 1), q = (nx * L[0] + ny * L[1] + L[2]) * il;
        const l = clamp(0.4 + q * 0.42 + (0.46 - y / H) * 0.75 + N[i] * 0.45 + (1 - clamp(A[i] * 1.1)) * 0.3), u = l < 0.5 ? C[0] : C[1], v = l < 0.5 ? C[1] : C[2], t = l < 0.5 ? l * 2 : l * 2 - 1, o = i * 4;
        for (let n = 0; n < 3; n++) D[o + n] = lerp(u[n], v[n], t);
        D[o + 3] = 255 * a * dens;
    }
    c.putImageData(img, 0, 0);
}

/**
 * Cloth as a moving sheet. P(u, v) -> [x, y, z], u 0..1 across, v 0..1 down. cols = 4 hex stops dark -> lit.
 * Painted from back to front in `order` strips; each piece overlaps the next one a little, so no seams show.
 */
export function sheet(c, P, { nu = 36, nv = 9, cols, light = [-0.4, -0.5, 0.75], gain = 1, bias = 0, flip = false }) {
    const L = norm(light), C = cols.map(rgb), g = [];
    for (let i = 0; i <= nu; i++) { const r = []; for (let n = 0; n <= nv; n++) r.push(P(i / nu, n / nv)); g.push(r); }
    const tone = (q) => { q = clamp(q) * (C.length - 1); const a = Math.min(C.length - 2, Math.floor(q)), t = q - a; return `rgb(${C[a].map((v, i) => Math.round(lerp(v, C[a + 1][i], t))).join()})`; };
    for (let a = 0; a < nu; a++) {
        const i = flip ? nu - 1 - a : a, gr = [];
        for (let n = 0; n <= nv; n++) { const m = Math.min(nv - 1, n), A = g[i][m], B = g[i + 1][m], D = g[i][m + 1]; let q = norm(cross(sub(B, A), sub(D, A))); if (q[2] < 0) q = q.map((v) => -v); gr.push(clamp(0.5 + dot(q, L) * 0.62 * gain - 0.28 + bias)); }
        const s = g[i], e = g[i + 1], G = c.createLinearGradient(s[0][0], s[0][1], s[nv][0], s[nv][1]);
        gr.forEach((q, n) => G.addColorStop(n / nv, tone(q)));
        const ov = (n) => [e[n][0] + (e[n][0] - s[n][0]) * 0.12 * (flip ? 0 : 1), e[n][1] + (e[n][1] - s[n][1]) * 0.12 * (flip ? 0 : 1)], os = (n) => (flip ? [s[n][0] - (e[n][0] - s[n][0]) * 0.12, s[n][1] - (e[n][1] - s[n][1]) * 0.12] : s[n]);
        c.fillStyle = G; c.beginPath(); c.moveTo(...os(0).slice(0, 2));
        for (let n = 1; n <= nv; n++) c.lineTo(os(n)[0], os(n)[1]);
        for (let n = nv; n >= 0; n--) c.lineTo(...ov(n));
        c.fill();
    }
}

/**
 * A solid metal / painted title, baked once. paint layers run on our own letters.
 * o: { size, track, w (stroke), slant, arch, deep:[dx,dy,steps], side:[c1,c2], edge, edgeW, face:[[stop,col]...], shine }
 */
export function titlePic(S, key, o) {
    const W = S.w * 0.96, H = o.size * 2.6;
    return S.bake(`${key}|${S.text}`, W, H, (c, cv) => {
        const L = layout(S.text, o.size, o.track ?? 1.6, S.w * (o.max ?? 0.8)), sl = o.slant || 0, k = L ? L.u * 6 / o.size : 1;
        const bend = (x, y) => { const q = L ? x / (L.w / 2) : 0; return [x - y * sl, y + (o.arch ? o.arch * (q * q - 0.4) * (y < 0 ? 1 : 0.25) * k : 0) - (o.grow ? y * -o.grow * q * q : 0)]; };
        const draw = (q, w) => {
            q.lineWidth = w * k; q.lineJoin = o.join || "miter"; q.lineCap = o.cap || "butt"; q.miterLimit = o.miter || 1.7;
            if (L) { q.beginPath(); for (const gl of L.glyphs) for (const l of gl.lines) { const fine = []; for (let i = 0; i < l.length; i++) fine.push(bend(l[i][0], l[i][1])); traceLine(q, fine, 1, o.r || 0); } q.stroke(); return; }
            q.textAlign = "center"; q.textBaseline = "middle"; S.fitText(q, S.text, "900 $px system-ui, 'Segoe UI', sans-serif", o.size * 1.15); q.lineWidth = Math.max(1, (w - o.w) * k); q.fillStyle = q.strokeStyle; q.save(); q.transform(1, 0, -sl, 1, 0, 0); q.fillText(S.text, 0, 0); if (w > o.w) q.strokeText(S.text, 0, 0); q.restore();
        };
        const layer = (w, fill, after) => { const t = document.createElement("canvas"); t.width = cv.width; t.height = cv.height; const q = t.getContext("2d"); q.setTransform(c.getTransform()); q.strokeStyle = "#fff"; draw(q, w); q.globalCompositeOperation = "source-atop"; fill(q); after?.(q); c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(t, 0, 0); c.restore(); t.width = 1; };
        const full = (q, f) => { q.fillStyle = f; q.fillRect(-W / 2, -H / 2, W, H); }, vg = (q, st) => { const g = q.createLinearGradient(0, -o.size * 0.62, 0, o.size * 0.62); st.forEach(([a, b]) => g.addColorStop(a, b)); return g; };
        const [dx, dy, n] = o.deep || [0, 0, 0];
        if (n) { const A = rgb(o.side[0]), B = rgb(o.side[1]); for (let i = n; i > 0; i--) { c.save(); c.translate((dx * i) / n, (dy * i) / n); c.strokeStyle = `rgb(${A.map((v, m) => Math.round(lerp(v, B[m], i / n))).join()})`; draw(c, o.w + (o.edgeW || 0) * 2); c.restore(); } }
        if (o.edge) layer(o.w + (o.edgeW || 4) * 2, (q) => full(q, vg(q, o.edge)));
        if (o.gap) { c.strokeStyle = o.gap[0]; draw(c, o.w + o.gap[1] * 2); }
        layer(o.w, (q) => full(q, vg(q, o.face)), (q) => {
            if (o.bevel) { q.lineCap = "butt"; q.save(); q.translate(-2, -2.6); q.globalCompositeOperation = "source-atop"; q.restore(); }
            if (o.wear) { for (let i = 0; i < 260; i++) { q.fillStyle = `rgba(0,0,0,${hash(i + 3) * o.wear})`; const s = 2 + hash(i) ** 3 * 14; q.fillRect((hash(i + 51) - 0.5) * W, (hash(i + 97) - 0.5) * o.size * 1.2, s * (1 + hash(i + 7) * 5), s * 0.35); } }
        });
        if (o.core) { c.strokeStyle = o.core[0]; c.globalAlpha = o.core[2] ?? 1; c.save(); c.translate(...(o.core[3] || [0, 0])); draw(c, o.core[1]); c.restore(); c.globalAlpha = 1; }
    });
}
/** Copy a baked picture centred on 0,0 of c. */
export const put = (c, b, w, h, x = 0, y = 0) => c.drawImage(b, x - w / 2, y - h / 2, w, h);
/** Jagged light line from a to b: points that stay the same for one seed. */
export function boltPts(a, b, seed, rough = 0.16, n = 5) {
    let p = [a, b], d = Math.hypot(b[0] - a[0], b[1] - a[1]) * rough;
    for (let i = 0; i < n; i++, d *= 0.52) { const q = [p[0]]; for (let m = 1; m < p.length; m++) { const A = p[m - 1], B = p[m], l = Math.hypot(B[0] - A[0], B[1] - A[1]) || 1, o = (hash(seed * 13.7 + i * 91 + m * 7.3) - 0.5) * 2 * d; q.push([(A[0] + B[0]) / 2 - ((B[1] - A[1]) / l) * o, (A[1] + B[1]) / 2 + ((B[0] - A[0]) / l) * o], B); } p = q; }
    return p;
}

/**
 * Everything a scene paints once. list: functions (S) that call S.bake(). ready(S) paints what is missing in one go at
 * the first frame (the canvas is still see-through then); prepare(S, opt) does the same with a pause after each picture,
 * so the page stays quick while a scene gets ready.
 */
export function baker(list) {
    const done = new WeakMap(), need = (S) => done.get(S) !== S.canvas.width + "x" + S.canvas.height + S.text;
    const mark = (S) => done.set(S, S.canvas.width + "x" + S.canvas.height + S.text);
    return {
        ready(S) { if (need(S)) { for (const f of list) f(S); mark(S); } },
        async prepare(S, opt = {}) { S.begin(0, opt); for (const f of list) { f(S); await new Promise((r) => setTimeout(r, 0)); } if (S.baked.size) mark(S); },
    };
}
