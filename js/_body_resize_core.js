/**
 * _body_resize_core.js - Body Resize maths for the editor window (L9.513). No DOM, no app import.
 *
 * The same arithmetic as nodes/_body_resize.py, line by line: what the window shows is what the node renders (a test
 * runs both on the same edits; they must agree within 1 px). The edit itself (STATE) is documented in that file.
 * Frame units: pixels of the full frame (autos.w x autos.h); STATE units: state.w x state.h.
 *
 * License: Apache-2.0
 */

export const GRID_COLS = 240;
export const SPINE_N = 33;
export const VALID = [0.35, 0.7];
export const MOVED = [0.2, 1.0];
const W_EPS = 0.01;

const GROUPS = {
    torso: [["hip", 1], 0.34], head: [[1, "face"], 0.36],
    r_arm: [[2, 3, 4], 0.14], l_arm: [[5, 6, 7], 0.14],
    r_leg: [[8, 9, 10], 0.19], l_leg: [[11, 12, 13], 0.19],
};

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const ease = (t) => t * t * (3 - 2 * t);
const lerp = (a, b, t) => a + (b - a) * t;
const isKeyed = (t) => !!t && typeof t === "object" && !Array.isArray(t) && Array.isArray(t.k);
const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

// ── tracks (a plain value, or {k: [[frame, value, "smooth|linear|hold"], ...]}) ─────────────────────────────────
function mix(a, b, t) {
    if (Array.isArray(a)) return a.map((x, i) => mix(x, b[i], t));
    return lerp(a, b, t);
}
function sameShape(a, b) {
    if (Array.isArray(a) !== Array.isArray(b)) return false;
    return !Array.isArray(a) || (a.length === b.length && a.every((x, i) => sameShape(x, b[i])));
}

/** Value of a track at frame f. */
export function ev(track, f, def = null) {
    if (track === null || track === undefined) return def;
    if (!isKeyed(track)) return track;
    const ks = [...track.k].sort((a, b) => a[0] - b[0]);
    if (!ks.length) return def;
    if (f <= ks[0][0]) return ks[0][1];
    for (let i = 0; i + 1 < ks.length; i++) {
        const a = ks[i], b = ks[i + 1];
        if (f >= b[0]) continue;
        const mode = a[2] || "smooth";
        if (mode === "hold" || !sameShape(a[1], b[1])) return a[1];
        let t = (f - a[0]) / (b[0] - a[0]);
        if (mode !== "linear") t = ease(t);
        return mix(a[1], b[1], t);
    }
    return ks[ks.length - 1][1];
}

/**
 * The track after setting `value` at frame f. A track without keys stays one value for the whole clip unless
 * `key` is true (then it becomes keyed; the value it had is kept as a key at frame 0 when f > 0).
 */
export function setValue(track, f, value, { key = false, def = null } = {}) {
    if (!isKeyed(track)) {
        if (!key) return clone(value);
        const old = track ?? def;
        const k = f > 0 && old !== null && JSON.stringify(old) !== JSON.stringify(value) ? [[0, clone(old), "smooth"]] : [];
        return { k: [...k, [f, clone(value), "smooth"]] };
    }
    const k = track.k.filter((x) => x[0] !== f);
    const had = track.k.find((x) => x[0] === f);
    k.push([f, clone(value), had?.[2] || "smooth"]);
    k.sort((a, b) => a[0] - b[0]);
    return { k };
}

/** The track without the key at frame f (the last key removed = its value for the whole clip). */
export function removeKey(track, f) {
    if (!isKeyed(track)) return track;
    const k = track.k.filter((x) => x[0] !== f);
    return k.length ? { k } : clone(track.k[0]?.[1] ?? null);
}

export function setEase(track, f, mode) {
    if (!isKeyed(track)) return track;
    return { k: track.k.map((x) => (x[0] === f ? [x[0], x[1], mode] : x)) };
}

/** Move the key at `from` to frame `to` (a key already there is replaced). */
export function moveKey(track, from, to) {
    if (!isKeyed(track) || from === to || !track.k.some((x) => x[0] === from)) return track;
    const k = track.k.filter((x) => x[0] !== to).map((x) => (x[0] === from ? [to, x[1], x[2]] : x));
    k.sort((a, b) => a[0] - b[0]);
    return { k };
}

export const keyFrames = (track) => (isKeyed(track) ? track.k.map((x) => x[0]) : []);

/** Every edit track of the state: [{path, label, owner, name, track}]. Lines of drawn parts are listed as "line". */
export function allTracks(state) {
    const out = [];
    const add = (owner, name, part, label) => { if (owner[name] !== undefined) out.push({ owner, name, part, label, track: owner[name] }); };
    add(state, "size", null, "Size"); add(state, "height", null, "Height"); add(state, "move", null, "Move");
    if (state.pin) add(state.pin, "u", null, "Pin");
    for (const p of state.parts || []) {
        add(p, "length", p.id, "Length"); add(p, "width", p.id, "Width"); add(p, "widths", p.id, "Width at points");
        add(p, "turn", p.id, "Turn"); add(p, "shift", p.id, "Shape");
        if (p.src?.type === "drawn") add(p.src, "pts", p.id, "Line");
    }
    if (state.cage) add(state.cage, "d", null, "Cage");
    return out;
}

/** Sorted frames that hold a key of any edit (tracked lines are left out: they have one on every frame). */
export function editKeyFrames(state, partId = undefined) {
    const s = new Set();
    for (const t of allTracks(state)) {
        if (t.name === "pts" && t.owner.tracked) continue;
        if (partId !== undefined && t.part !== partId) continue;
        for (const f of keyFrames(t.track)) s.add(f);
    }
    return [...s].sort((a, b) => a - b);
}

// ── automatic lines ─────────────────────────────────────────────────────────────────────────────────────────────
/** Edge-padded Gaussian over the first axis of rows (arrays of numbers). */
function smoothRows(rows, window) {
    const w = Math.max(1, window | 0) | 1, n = rows.length;
    if (w === 1 || n < 2) return rows;
    const half = w >> 1, k = [];
    let sum = 0;
    for (let i = -half; i <= half; i++) { const v = Math.exp(-0.5 * (i / (w / 3)) ** 2); k.push(v); sum += v; }
    return rows.map((row, t) => row.map((_, c) => {
        let s = 0;
        for (let i = -half; i <= half; i++) s += (k[i + half] / sum) * rows[clamp(t + i, 0, n - 1)][c];
        return s;
    }));
}

function interp(x, xs, ys) {
    const n = xs.length;
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= x) lo = m; else hi = m; }
    const d = xs[hi] - xs[lo];
    return d > 0 ? ys[lo] + (ys[hi] - ys[lo]) * ((x - xs[lo]) / d) : ys[lo];
}

export function spineFinish(raw, smoothing, flips = []) {
    if (!raw) return null;
    const n = raw.pts.length;
    const cuts = [...new Set([0, n, ...flips.map(Number).filter((f) => f > 0 && f < n)])].sort((a, b) => a - b);
    const pts = [], r = [], mid = [];
    for (let c = 0; c + 1 < cuts.length; c++) {
        const a = cuts[c], b = cuts[c + 1];
        let P = raw.pts.slice(a, b), Q = raw.r.slice(a, b);
        if (flips.filter((f) => f <= a).length % 2) { P = P.map((x) => [...x].reverse()); Q = Q.map((x) => [...x].reverse()); }
        const flat = smoothRows(P.map((x) => x.flat()), smoothing);
        for (const row of flat) { const l = []; for (let i = 0; i < SPINE_N; i++) l.push([row[2 * i], row[2 * i + 1]]); pts.push(l); }
        Q = smoothRows(Q, smoothing);
        r.push(...Q);
        const i0 = Math.floor(SPINE_N / 5);
        const m = Q.map((row) => {
            let best = i0;
            for (let i = i0; i < SPINE_N - i0; i++) if (row[i] > row[best]) best = i;
            return [best / (SPINE_N - 1)];
        });
        mid.push(...smoothRows(m, Math.max(smoothing | 0, 5)).map((x) => x[0]));
    }
    return { pts, r, mid };
}

const US0 = Array.from({ length: SPINE_N }, (_, i) => i / (SPINE_N - 1));

/** What buildBody needs, from the preview's meta.json and the state's flips. */
export function autosFrom(meta, state) {
    const spine = spineFinish(meta.spine, meta.smoothing, state.flips || []);
    const centre = spine
        ? spine.pts.map((l, t) => [interp(spine.mid[t], US0, l.map((p) => p[0])), interp(spine.mid[t], US0, l.map((p) => p[1]))])
        : meta.box ? meta.box.map((b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) : null;
    return { w: meta.w, h: meta.h, joints: meta.joints, feet: meta.feet, box: meta.box, spine, centre };
}

// ── one frame of the body ───────────────────────────────────────────────────────────────────────────────────────
function poseLine(j, group) {
    const get = (k) => {
        const ks = k === "hip" ? [8, 11] : k === "face" ? (j[0] && j[0][0] !== null ? [0] : [14, 15, 16, 17]) : [k];
        const p = ks.map((i) => j[i]).filter((q) => q && q[0] !== null);
        return p.length ? [p.reduce((s, q) => s + q[0], 0) / p.length, p.reduce((s, q) => s + q[1], 0) / p.length] : null;
    };
    const out = [];
    for (const k of GROUPS[group][0]) { const p = get(k); if (!p) break; out.push(p); }
    return out.length >= 2 ? out : null;
}

function cum(p) {
    const s = [0];
    for (let i = 1; i < p.length; i++) s.push(s[i - 1] + Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]));
    return s;
}

function catmull(c, sub) {
    const out = [], n = c.length;
    if (n < 3) {
        for (let i = 0; i < sub; i++) out.push([lerp(c[0][0], c[1][0], i / sub), lerp(c[0][1], c[1][1], i / sub)]);
        out.push(c[1]);
        return out;
    }
    const e = [[2 * c[0][0] - c[1][0], 2 * c[0][1] - c[1][1]], ...c, [2 * c[n - 1][0] - c[n - 2][0], 2 * c[n - 1][1] - c[n - 2][1]]];
    for (let i = 0; i < n - 1; i++) {
        for (let q = 0; q < sub; q++) {
            const t = q / sub;
            out.push([0, 1].map((x) => {
                const a = e[i][x], b = e[i + 1][x], d = e[i + 2][x], g = e[i + 3][x];
                return 0.5 * (2 * b + (d - a) * t + (2 * a - 5 * b + 4 * d - g) * t * t + (3 * b - a - 3 * d + g) * t ** 3);
            }));
        }
    }
    out.push(c[n - 1]);
    return out;
}

/** The part's line on the plate at frame f, or null when it is not there. */
export function partSource(part, autos, f, k) {
    const src = part.src || {};
    let ctrl, dense, ci, r = null;
    if (src.type === "pose") {
        const j = autos.joints?.[f];
        ctrl = j && GROUPS[src.group] ? poseLine(j, src.group) : null;
        if (!ctrl) return null;
        dense = [];
        for (let i = 0; i + 1 < ctrl.length; i++) {
            for (let q = 0; q < 4; q++) dense.push([lerp(ctrl[i][0], ctrl[i + 1][0], q / 4), lerp(ctrl[i][1], ctrl[i + 1][1], q / 4)]);
        }
        dense.push(ctrl[ctrl.length - 1]);
        ci = ctrl.map((_, i) => i * 4);
        const tor = poseLine(j, "torso");
        const ref = tor ? Math.hypot(tor[1][0] - tor[0][0], tor[1][1] - tor[0][1]) : cum(ctrl).at(-1);
        r = ctrl.map(() => Math.max(2, GROUPS[src.group][1] * ref));
    } else if (src.type === "spine") {
        const sp = autos.spine;
        if (!sp) return null;
        const at = (x, d) => (x === "mid" ? sp.mid[f] : Number(x ?? d));
        const a = at(src.a, 0), b = at(src.b, 1);
        const xs = sp.pts[f].map((p) => p[0]), ys = sp.pts[f].map((p) => p[1]);
        dense = Array.from({ length: 25 }, (_, i) => { const t = a + (b - a) * (i / 24); return [interp(t, US0, xs), interp(t, US0, ys)]; });
        const whole = src.a !== "mid" && src.b !== "mid";
        ci = whole ? [0, 4, 8, 12, 16, 20, 24] : [0, 8, 16, 24];
        ctrl = ci.map((i) => dense[i]);
        r = ci.map((i) => interp(a + (b - a) * (i / 24), US0, sp.r[f]));
    } else if (src.type === "drawn") {
        const c = ev(src.pts, f);
        if (!c?.length) return null;
        const o = src.rel && autos.centre ? autos.centre[f] : [0, 0];
        ctrl = c.map((p) => [p[0] * k + o[0], p[1] * k + o[1]]);
        dense = ctrl.length === 1 ? ctrl : catmull(ctrl, 6);
        ci = ctrl.map((_, i) => i * 6);
    } else return null;
    let us = [0];
    if (dense.length > 1) {
        const s = cum(dense), L = s[s.length - 1];
        if (L < 1e-3) return null;
        us = s.map((x) => x / L);
    }
    const n = ctrl.length;
    if (part.r?.length) {
        const R = [part.r].flat().map((x) => x * k);
        const xs = R.map((_, i) => (R.length > 1 ? i / (R.length - 1) : 0));
        r = R.length === n ? R : ctrl.map((_, i) => interp(n > 1 ? i / (n - 1) : 0, xs, R));
    } else if (!r) r = ctrl.map(() => 0.04 * autos.w);
    return { ctrl, dense, us, cu: ci.map((i) => us[i]), ci, r: r.map((x) => Math.max(1, x)), pose: src.type === "pose" };
}

function between(cu, vals, u, soft) {
    if (cu.length === 1) return vals[0];
    let i = 0;
    while (i < cu.length - 2 && u >= cu[i + 1]) i++;
    let t = clamp((u - cu[i]) / Math.max(cu[i + 1] - cu[i], 1e-9), 0, 1);
    if (soft) t = ease(t);
    return Array.isArray(vals[i]) ? [lerp(vals[i][0], vals[i + 1][0], t), lerp(vals[i][1], vals[i + 1][1], t)] : lerp(vals[i], vals[i + 1], t);
}

const rotOf = (deg) => { const a = (deg * Math.PI) / 180; return [Math.cos(a), -Math.sin(a), Math.sin(a), Math.cos(a)]; };
const mul = (m, p) => [m[0] * p[0] + m[1] * p[1], m[2] * p[0] + m[3] * p[1]];
const aff = (A, o, x, y) => [A[o] * x + A[o + 1] * y + A[o + 2], A[o + 3] * x + A[o + 4] * y + A[o + 5]];
const num = (track, f, def, lo = 0.05, hi = 20) => clamp(Number(ev(track, f, def)), lo, hi);
const lineAt = (line, us, u) => [interp(u, us, line.map((p) => p[0])), interp(u, us, line.map((p) => p[1]))];

function packOf(list) {
    const n = list.reduce((s, m) => s + m.r.length, 0);
    const o = { n, a: new Float64Array(2 * n), b: new Float64Array(2 * n), r: new Float64Array(n), qa: new Float64Array(2 * n), qb: new Float64Array(2 * n), qr: new Float64Array(n), F: new Float64Array(6 * n) };
    let i = 0;
    for (const m of list) {
        for (let s = 0; s < m.r.length; s++, i++) {
            o.a.set(m.a[s], 2 * i); o.b.set(m.b[s], 2 * i); o.qa.set(m.qa[s], 2 * i); o.qb.set(m.qb[s], 2 * i);
            o.r[i] = m.r[s]; o.qr[i] = m.qr[s]; o.F.set(m.F[s], 6 * i);
        }
    }
    return o;
}

/**
 * The whole body on frame f. Returns the packed line pieces (a b r -> qa qb qr, F forward, B backward maps) plus, for
 * drawing, lines[partId] = {src, dst, ctrl, dstCtrl, cu, us, r, dstR, turn} (frame pixels), pin {src, dst, part, u}
 * and missing [partId].
 */
export function buildBody(state, autos, f) {
    const { w: W, h: H } = autos, k = W / state.w;
    const parts = (state.parts || []).filter((p) => p.on !== false);
    const src = {}, by = {}, made = {}, order = [];
    for (const p of parts) { const s = partSource(p, autos, f, k); if (s) { src[p.id] = s; by[p.id] = p; } }

    const make = (id, trail) => {
        if (made[id]) return;
        const p = by[id], s = src[id], up = p.parent;
        let par = null;
        if (up && by[up] && up !== id && !trail.includes(up)) { make(up, [...trail, id]); par = made[up]; }
        const L = num(p.length, f, 1), Wd = num(p.width, f, 1), n = s.ctrl.length;
        const turn = Number(ev(p.turn, f, 0)) + (par ? par.turn : 0);
        const W0 = ev(p.widths, f), S0 = ev(p.shift, f);
        const wmul = s.ctrl.map((_, i) => clamp(Number(W0?.[i] ?? 1), 0.05, 20) * Wd);
        const shift = s.ctrl.map((_, i) => [(S0?.[i]?.[0] ?? 0) * k, (S0?.[i]?.[1] ?? 0) * k]);
        const R = rotOf(turn), d = s.dense, m = d.length;
        let base = d[0], root = id;
        if (par) {
            const pi = clamp(Math.floor(Number(p.pu || 0) * (par.F.length - 1) + 0.5), 0, par.F.length - 1);
            base = aff(par.F[pi], 0, d[0][0], d[0][1]);
            root = par.root;
        }
        const o = { turn, root, F: [], a: [], b: [], r: [], qa: [], qb: [], qr: [], q: null, ct: null };
        if (m === 1) {
            const M = [R[0] * wmul[0], R[1] * L, R[2] * wmul[0], R[3] * L], v = mul(R, shift[0]);
            const q = [base[0] + v[0], base[1] + v[1]], t = mul(M, d[0]);
            o.F.push([M[0], M[1], q[0] - t[0], M[2], M[3], q[1] - t[1]]);
            o.a.push(d[0]); o.b.push(d[0]); o.qa.push(q); o.qb.push(q);
            o.r.push(s.r[0]); o.qr.push(s.r[0] * Math.sqrt(wmul[0] * L));
            o.q = [q]; o.ct = [[1, 0]];
        } else {
            o.ct = s.ci.map((i) => {
                const p0 = d[Math.max(0, i - 1)], p1 = d[Math.min(m - 1, i + 1)], l = Math.max(1e-9, Math.hypot(p1[0] - p0[0], p1[1] - p0[1]));
                return [(p1[0] - p0[0]) / l, (p1[1] - p0[1]) / l];
            });
            const vec = shift.map((v, i) => [v[0] * o.ct[i][0] - v[1] * o.ct[i][1], v[0] * o.ct[i][1] + v[1] * o.ct[i][0]]);
            o.q = d.map((p0, i) => {
                const v = between(s.cu, vec, s.us[i], !s.pose);
                const x = mul(R, [(p0[0] - d[0][0]) * L + v[0], (p0[1] - d[0][1]) * L + v[1]]);
                return [base[0] + x[0], base[1] + x[1]];
            });
            for (let i = 0; i < m - 1; i++) {
                const a = d[i], b = d[i + 1], qa = o.q[i], qb = o.q[i + 1], um = (s.us[i] + s.us[i + 1]) / 2;
                const r = between(s.cu, s.r, um, true), wm = between(s.cu, wmul, um, true);
                const ld = Math.max(1e-9, Math.hypot(b[0] - a[0], b[1] - a[1])), lq = Math.max(1e-6, Math.hypot(qb[0] - qa[0], qb[1] - qa[1]));
                const tx = (b[0] - a[0]) / ld, ty = (b[1] - a[1]) / ld, ux = (qb[0] - qa[0]) / lq, uy = (qb[1] - qa[1]) / lq, g = lq / ld;
                const M = [ux * g * tx + uy * wm * ty, ux * g * ty - uy * wm * tx, uy * g * tx - ux * wm * ty, uy * g * ty + ux * wm * tx];
                const c = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], mc = mul(M, c);
                o.F.push([M[0], M[1], (qa[0] + qb[0]) / 2 - mc[0], M[2], M[3], (qa[1] + qb[1]) / 2 - mc[1]]);
                o.a.push(a); o.b.push(b); o.qa.push(qa); o.qb.push(qb); o.r.push(r); o.qr.push(r * wm);
            }
        }
        made[id] = o;
        order.push(id);
    };
    for (const id of Object.keys(by)) make(id, []);

    const size = num(state.size, f, 1), gx = size, gy = size * num(state.height, f, 1);
    const mv = ev(state.move, f, [0, 0]).map((x) => x * k);
    const pin = state.pin || { type: "feet" }, feet = autos.feet?.[f];
    let pinAt = null, pinPart = null, pinU = null;
    if (!order.length) {
        const box = autos.box?.[f];
        const at = feet || (box ? [(box[0] + box[2]) / 2, box[3]] : [W / 2, H / 2]), q = [at[0] + mv[0], at[1] + mv[1]];
        const rr = Math.max(W, H) / 4;
        made["*"] = { root: "*", F: [[gx, 0, q[0] - gx * at[0], 0, gy, q[1] - gy * at[1]]], a: [at], b: [at], r: [rr], qa: [q], qb: [q], qr: [rr * size], q: [q] };
        pinAt = at;
    }
    for (const root of [...new Set(order.map((i) => made[i].root))]) {
        const mem = order.map((i) => made[i]).filter((m) => m.root === root), tgt = pin.part;
        let at, now;
        if (pin.type === "part" && made[tgt] && made[tgt].root === root) {
            const u = num(pin.u, f, 0.5, 0, 1);
            at = lineAt(src[tgt].dense, src[tgt].us, u); now = lineAt(made[tgt].q, src[tgt].us, u);
            pinAt = at; pinPart = tgt; pinU = u;
        } else if (feet && pin.type === "feet") {
            const g = packOf(mem);
            at = feet; now = blendPoint(at, g.n, g.a, g.b, g.r, g.F);
            pinAt = at;
        } else {
            at = src[root].dense[0]; now = made[root].q[0];
            pinAt = pinAt || at;
        }
        const tr = (p) => [gx * (p[0] - now[0]) + at[0] + mv[0], gy * (p[1] - now[1]) + at[1] + mv[1]];
        for (const m of mem) {
            m.F = m.F.map((A) => { const t = tr([A[2], A[5]]); return [gx * A[0], gx * A[1], t[0], gy * A[3], gy * A[4], t[1]]; });
            m.qa = m.qa.map(tr); m.qb = m.qb.map(tr); m.q = m.q.map(tr); m.qr = m.qr.map((x) => x * size);
        }
    }
    const out = packOf(order.length ? order.map((i) => made[i]) : [made["*"]]);
    out.B = new Float64Array(6 * out.n);
    for (let i = 0; i < out.n; i++) {
        const A = out.F, o = 6 * i, det = A[o] * A[o + 4] - A[o + 1] * A[o + 3];
        const ia = A[o + 4] / det, ib = -A[o + 1] / det, ic = -A[o + 3] / det, id = A[o] / det;
        out.B.set([ia, ib, -(ia * A[o + 2] + ib * A[o + 5]), ic, id, -(ic * A[o + 2] + id * A[o + 5])], o);
    }
    out.lines = {};
    for (const id of order) {
        const s = src[id], m = made[id], W0 = ev(by[id].widths, f), Wd = num(by[id].width, f, 1);
        out.lines[id] = {
            src: s.dense, dst: m.q, us: s.us, ctrl: s.ctrl, cu: s.cu, dstCtrl: s.ci.map((i) => m.q[i]), r: s.r,
            dstR: s.r.map((x, i) => x * Wd * clamp(Number(W0?.[i] ?? 1), 0.05, 20) * size), turn: m.turn, ct: m.ct, gx, gy, k,
        };
    }
    out.pin = pinAt ? { src: pinAt, dst: [pinAt[0] + mv[0], pinAt[1] + mv[1]], part: pinPart, u: pinU } : null;
    out.missing = parts.filter((p) => !src[p.id]).map((p) => p.id);
    return out;
}

function blendPoint(p, n, a, b, r, A, rOut = null) {
    let c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, sw = 0, sr = 0;
    const x = p[0], y = p[1];
    for (let i = 0; i < n; i++) {
        const ax = a[2 * i], ay = a[2 * i + 1], dx = b[2 * i] - ax, dy = b[2 * i + 1] - ay, ox = x - ax, oy = y - ay;
        let t = (ox * dx + oy * dy) / Math.max(dx * dx + dy * dy, 1e-12);
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        const ex = ox - t * dx, ey = oy - t * dy, q = (ex * ex + ey * ey) / (r[i] * r[i]) + W_EPS, w = 1 / (q * q), o = 6 * i;
        sw += w; sr += w * r[i];
        c0 += w * A[o]; c1 += w * A[o + 1]; c2 += w * A[o + 2]; c3 += w * A[o + 3]; c4 += w * A[o + 4]; c5 += w * A[o + 5];
    }
    if (rOut) rOut[0] = sr / sw;
    return [(c0 * x + c1 * y + c2) / sw, (c3 * x + c4 * y + c5) / sw];
}

// ── cage ────────────────────────────────────────────────────────────────────────────────────────────────────────
const tpsU = (d2) => (d2 > 1e-18 ? 0.5 * d2 * Math.log(d2) : 0);

function tpsFit(p, q) {
    const n = p.length, N = n + 3, M = Array.from({ length: N }, () => new Float64Array(N + 2));
    for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) M[i][j] = tpsU((p[i][0] - p[j][0]) ** 2 + (p[i][1] - p[j][1]) ** 2) + (i === j ? 1e-9 : 0);
        const e = [1, p[i][0], p[i][1]];
        for (let j = 0; j < 3; j++) { M[i][n + j] = e[j]; M[n + j][i] = e[j]; }
        M[i][N] = q[i][0]; M[i][N + 1] = q[i][1];
    }
    for (let c = 0; c < N; c++) {
        let best = c;
        for (let i = c + 1; i < N; i++) if (Math.abs(M[i][c]) > Math.abs(M[best][c])) best = i;
        [M[c], M[best]] = [M[best], M[c]];
        if (Math.abs(M[c][c]) < 1e-14) return null;
        for (let i = 0; i < N; i++) {
            if (i === c) continue;
            const g = M[i][c] / M[c][c];
            if (g) for (let j = c; j < N + 2; j++) M[i][j] -= g * M[c][j];
        }
    }
    return { p, c: M.map((row, i) => [row[N] / row[i], row[N + 1] / row[i]]) };
}

function tpsAt(fit, x, y) {
    const { p, c } = fit, n = p.length;
    let X = c[n][0] + x * c[n + 1][0] + y * c[n + 2][0], Y = c[n][1] + x * c[n + 1][1] + y * c[n + 2][1];
    for (let i = 0; i < n; i++) {
        const u = tpsU((x - p[i][0]) ** 2 + (y - p[i][1]) ** 2);
        X += u * c[i][0]; Y += u * c[i][1];
    }
    return [X, Y];
}

function cageFit(state, f, forward = false) {
    const c = state.cage;
    if (!c || c.on === false || !(c.pts?.length >= 3)) return null;
    const D = ev(c.d, f), d = c.pts.map((_, i) => [D?.[i]?.[0] ?? 0, D?.[i]?.[1] ?? 0]);
    if (Math.max(...d.flat().map(Math.abs)) < 1e-9) return null;
    let q = c.pts.map((p, i) => [p[0] + d[i][0], p[1] + d[i][1]]);
    let gap = Infinity;
    for (let i = 0; i < q.length; i++) for (let j = 0; j < i; j++) gap = Math.min(gap, (q[i][0] - q[j][0]) ** 2 + (q[i][1] - q[j][1]) ** 2);
    if (gap < 1e-8) q = q.map((p, i) => [p[0] + 1e-3 * Math.cos(2.4 * i), p[1] + 1e-3 * Math.sin(2.4 * i)]);
    return forward ? tpsFit(c.pts, q) : tpsFit(q, c.pts);
}

function inBox(fit, p, box) {
    const sx = Math.max(box[2] - box[0], 1e-6), sy = Math.max(box[3] - box[1], 1e-6);
    const v = tpsAt(fit, (p[0] - box[0]) / sx, (p[1] - box[1]) / sy);
    return [v[0] * sx + box[0], v[1] * sy + box[1]];
}

/** A cage of cols x rows handles (0..1 in the body's box), nothing moved yet. */
export function newCage(cols = 3, rows = 3) {
    const pts = [];
    for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) pts.push([i / (cols - 1), j / (rows - 1)]);
    return { on: true, cols, rows, pts, d: pts.map(() => [0, 0]) };
}

// ── maps ────────────────────────────────────────────────────────────────────────────────────────────────────────
export const gridShape = (W, H) => [GRID_COLS, Math.max(2, Math.floor((GRID_COLS * H) / W + 0.5))];

/** Result -> plate for the grid: Float32Array [(rows+1)*(cols+1)*3] of plate x, plate y (frame px) and miss. */
export function nodeMap(state, autos, f, body = null) {
    body = body || buildBody(state, autos, f);
    const [cols, rows] = gridShape(autos.w, autos.h), out = new Float32Array((rows + 1) * (cols + 1) * 3);
    const fit = autos.box ? cageFit(state, f) : null, rr = [1];
    let o = 0;
    for (let j = 0; j <= rows; j++) {
        for (let i = 0; i <= cols; i++, o += 3) {
            const y = [(i / cols) * autos.w, (j / rows) * autos.h];
            let x = blendPoint(y, body.n, body.qa, body.qb, body.qr, body.B, rr);
            const back = blendPoint(x, body.n, body.a, body.b, body.r, body.F);
            out[o + 2] = Math.hypot(back[0] - y[0], back[1] - y[1]) / Math.max(rr[0], 1e-6);
            if (fit) x = inBox(fit, x, autos.box[f]);
            out[o] = x[0]; out[o + 1] = x[1];
        }
    }
    return out;
}

/** Plate point -> where it is in the result. */
export function forwardPoint(state, autos, f, p, body) {
    const fit = autos.box ? cageFit(state, f, true) : null;
    return blendPoint(fit ? inBox(fit, p, autos.box[f]) : p, body.n, body.a, body.b, body.r, body.F);
}

/** Result point -> the plate point it shows. */
export function backwardPoint(state, autos, f, p, body) {
    const x = blendPoint(p, body.n, body.qa, body.qb, body.qr, body.B), fit = autos.box ? cageFit(state, f) : null;
    return fit ? inBox(fit, x, autos.box[f]) : x;
}

/** Where every cage handle sits on screen (frame px in the result). */
export function cageHandles(state, autos, f, body) {
    const c = state.cage, box = autos.box?.[f];
    if (!c?.pts || !box) return [];
    const D = ev(c.d, f);
    return c.pts.map((p, i) => {
        const x = [box[0] + (p[0] + (D?.[i]?.[0] ?? 0)) * (box[2] - box[0]), box[1] + (p[1] + (D?.[i]?.[1] ?? 0)) * (box[3] - box[1])];
        return blendPoint(x, body.n, body.a, body.b, body.r, body.F);
    });
}

/** The cage's d list after dragging handle i to the result point `to` (frame px). */
export function cageDrag(state, autos, f, body, i, to) {
    const c = state.cage, box = autos.box[f], x = blendPoint(to, body.n, body.qa, body.qb, body.qr, body.B), D = ev(c.d, f);
    const d = c.pts.map((_, j) => [D?.[j]?.[0] ?? 0, D?.[j]?.[1] ?? 0]);
    d[i] = [(x[0] - box[0]) / Math.max(1e-6, box[2] - box[0]) - c.pts[i][0], (x[1] - box[1]) / Math.max(1e-6, box[3] - box[1]) - c.pts[i][1]];
    return d;
}

/** The part's shift list after dragging its control point i by (dx, dy) frame px from the list `start`. */
export function shiftDrag(body, partId, i, dx, dy, start) {
    const l = body.lines[partId], a = (-l.turn * Math.PI) / 180, x = dx / l.gx, y = dy / l.gy;
    const v = [Math.cos(a) * x - Math.sin(a) * y, Math.sin(a) * x + Math.cos(a) * y], t = l.ct[i];
    const out = l.ctrl.map((_, j) => [start?.[j]?.[0] ?? 0, start?.[j]?.[1] ?? 0]);
    out[i] = [out[i][0] + (v[0] * t[0] + v[1] * t[1]) / l.k, out[i][1] + (v[1] * t[0] - v[0] * t[1]) / l.k];
    return out;
}

/** Nearest place on a line [[x,y]...] with places us: {u, dist, at}. */
export function nearestOnLine(line, us, p) {
    let best = { u: 0, dist: Math.hypot(p[0] - line[0][0], p[1] - line[0][1]), at: line[0] };
    for (let i = 0; i + 1 < line.length; i++) {
        const a = line[i], b = line[i + 1], dx = b[0] - a[0], dy = b[1] - a[1];
        const t = clamp(((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / Math.max(1e-12, dx * dx + dy * dy), 0, 1);
        const at = [a[0] + t * dx, a[1] + t * dy], dist = Math.hypot(p[0] - at[0], p[1] - at[1]);
        if (dist < best.dist) best = { u: lerp(us[i], us[i + 1], t), dist, at };
    }
    return best;
}

/** The line's own thickness from a mask: half width at each point. inside(x, y) -> bool, in frame px. */
export function measureRadii(line, inside, maxR) {
    return line.map((p, i) => {
        const a = line[Math.max(0, i - 1)], b = line[Math.min(line.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
        const n = l > 1e-6 ? [-(b[1] - a[1]) / l, (b[0] - a[0]) / l] : [1, 0], got = [];
        for (const s of [1, -1]) {
            let r = 0;
            while (r < maxR && inside(p[0] + s * n[0] * r, p[1] + s * n[1] * r)) r += 1;
            got.push(r);
        }
        return Math.max(4, Math.min(...got) > 1 ? (got[0] + got[1]) / 2 : Math.max(...got));
    });
}

// ── paint ───────────────────────────────────────────────────────────────────────────────────────────────────────
/** Strokes active on frame f, moved along with the body: [{pts (frame px), r (frame px), add}]. bodyAt(f) -> body. */
export function strokesAt(state, autos, f, which, bodyAt) {
    const k = autos.w / state.w, out = [];
    for (const s of state.paint || []) {
        const f0 = s.f | 0, f1 = s.to < 0 ? Infinity : Math.max(f0, (s.to ?? f0) | 0);
        if ((s.on || "result") !== which || f < f0 || f > f1 || !s.pts?.length) continue;
        let pts = s.pts.map((p) => [p[0] * k, p[1] * k]);
        if (f !== f0) {
            const b0 = bodyAt(f0), b1 = bodyAt(f);
            if (b0.n === b1.n) {
                const [ka, kb, kr] = which === "cutout" ? ["a", "b", "r"] : ["qa", "qb", "qr"], A = new Float64Array(6 * b0.n);
                for (let i = 0; i < b0.n; i++) {
                    const j = 2 * i, a = b0[ka], b = b0[kb], c = b1[ka], d = b1[kb];
                    const an = Math.atan2(d[j + 1] - c[j + 1], d[j] - c[j]) - Math.atan2(b[j + 1] - a[j + 1], b[j] - a[j]);
                    const cs = Math.cos(an), sn = Math.sin(an), mx = (a[j] + b[j]) / 2, my = (a[j + 1] + b[j + 1]) / 2;
                    A.set([cs, -sn, (c[j] + d[j]) / 2 - cs * mx + sn * my, sn, cs, (c[j + 1] + d[j + 1]) / 2 - sn * mx - cs * my], 6 * i);
                }
                pts = pts.map((p) => blendPoint(p, b0.n, b0[ka], b0[kb], b0[kr], A));
            }
        }
        out.push({ pts, r: Math.max(0.5, (s.r ?? 10) * k), add: s.add !== false });
    }
    return out;
}

// ── starting points ─────────────────────────────────────────────────────────────────────────────────────────────
export const POSE_PARTS = [
    ["torso", "Torso", null, 0], ["head", "Head", "torso", 1], ["l_arm", "Left arm", "torso", 1],
    ["r_arm", "Right arm", "torso", 1], ["l_leg", "Left leg", "torso", 0], ["r_leg", "Right leg", "torso", 0],
];

/** Which start fits what is connected: person (pose), else snake or free. */
export function guessKind(meta) {
    if (meta.joints) return "person";
    return meta.spine ? "snake" : "free";
}

/** A fresh edit. size = the node's scale widget, so opening the window changes nothing by itself. */
export function newState(meta, kind = guessKind(meta), size = 1) {
    const s = { v: 1, w: meta.w, h: meta.h, kind, size, height: 1, move: [0, 0], pin: { type: "feet" }, parts: [], flips: [], paint: [] };
    if (kind === "person") {
        s.parts = POSE_PARTS.filter(([g]) => meta.joints?.some((j) => poseLine(j, g)))
            .map(([g, name, parent, pu]) => ({ id: g, name, parent, pu, src: { type: "pose", group: g }, length: 1, width: 1, turn: 0 }));
    } else if (kind === "snake") {
        s.parts = [{ id: "body", name: "Body", parent: null, pu: 0, src: { type: "spine", a: 0, b: 1 }, length: 1, width: 1, turn: 0 }];
        s.pin = { type: "part", part: "body", u: 0.5 };
    } else if (kind === "bird") {
        const autos = autosFrom(meta, s), b = meta.box[0], c = autos.centre[0], h = b[3] - b[1];
        const r = autos.spine ? interp(autos.spine.mid[0], US0, autos.spine.r[0]) : h * 0.2;
        const drawn = (id, name, parent, pu, pts, rr) => ({ id, name, parent, pu, src: { type: "drawn", rel: true, pts }, r: rr, length: 1, width: 1, turn: 0 });
        s.parts = [drawn("body", "Body", null, 0, [[0, -r * 0.8], [0, r * 0.8]], [r, r])];
        s.parts.push(drawn("neck", "Neck and head", "body", 0, [[0, -r * 0.8], [0, Math.min(-r * 1.6, b[1] - c[1] + 2)]], [r * 0.45, r * 0.35]));
        if (autos.spine) {
            s.parts.push({ id: "wing_a", name: "Wing 1", parent: "body", pu: 0.5, src: { type: "spine", a: "mid", b: 0 }, length: 1, width: 1, turn: 0 },
                { id: "wing_b", name: "Wing 2", parent: "body", pu: 0.5, src: { type: "spine", a: "mid", b: 1 }, length: 1, width: 1, turn: 0 });
        }
        s.pin = { type: "part", part: "body", u: 0.5 };
    } else {
        s.cage = newCage(3, 3);
    }
    return s;
}

// ── saved edit: format 1 and 2 (nodes/_body_resize.py from_v2; design section 7) ─────────────────────────────────
export const FORMAT = 2;

/**
 * The saved text -> {state, wrap, error}. state = the one-body form the window edits (null = none or mask-only);
 * wrap = the format-2 parts that are not the body (kept untouched for writeSaved), null for format 1.
 * error = plain words when the text cannot be used (a newer format), else "".
 */
export function readSaved(text) {
    const none = { state: null, wrap: null, error: "" };
    if (!text || !String(text).trim()) return none;
    let d;
    try { d = JSON.parse(text); } catch (_) { return none; }
    if (!d || typeof d !== "object" || d.probe) return none;
    const v = Number(d.v ?? 1);
    if (v > FORMAT) return { ...none, error: "This edit was saved by a newer version of the pack. Update the pack to open it (the saved edit is kept)." };
    if (!(Number(d.w) > 0 && Number(d.h) > 0)) return none;
    if (v < 2) return { state: d, wrap: null, error: "" };
    const find = d.find && typeof d.find === "object" ? d.find : {};
    const body = d.body && typeof d.body === "object" ? d.body : {};
    const objs = (find.objects || []).filter((o) => o && typeof o === "object");
    const order = [...(d.order || []).map(String), ...objs.map((o) => String(o.id)), ...Object.keys(body)];
    const sid = order.find((i) => body[i] && typeof body[i] === "object") ?? null;
    const wrap = { ...clone(d), sid };
    if (sid === null) return { state: null, wrap, error: "" };
    const one = clone(body[sid]);
    delete one.w; delete one.h; delete one.v;
    const state = { v: 1, w: d.w, h: d.h, ...one };
    if (d.n != null) state.n = d.n;
    return { state, wrap, error: "" };
}

/** The window's state (+ the wrap readSaved gave) -> the text to save. Without a wrap it is format 1, exactly as before. */
export function writeSaved(state, wrap) {
    if (!wrap) return JSON.stringify(state);
    const out = clone(wrap);
    const sid = wrap.sid ?? String(out.find?.objects?.[0]?.id ?? 1);
    delete out.sid;
    if (state) {
        const one = clone(state);
        delete one.v; delete one.w; delete one.h; delete one.n;
        out.body = { ...(out.body || {}), [sid]: one };
        out.w = state.w; out.h = state.h;
        if (state.n != null) out.n = state.n;
    }
    out.v = 2;
    return JSON.stringify(out);
}
