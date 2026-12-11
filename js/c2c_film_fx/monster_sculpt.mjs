/**
 * c2c_film_fx/monster_sculpt.mjs - turns a drawn outline into a lit, scaly body (L9.511). Used by the monster scenes.
 *
 * A creature part is an outline + a painted relief. From these we work out a height for every pixel, then shade it once
 * per lamp (with shadows and wet shine). A scene only copies these pictures, each with its own strength, so lightning,
 * headlights or a beam can light the creature on every frame for the price of a few drawImage calls.
 * The work runs while the scene file loads, in slices of a few ms, so the page never stands still.
 */
import { TAU, clamp, curve, hash, limb, rgba, rng, traceLine } from "./lib.mjs";

const _ch = new MessageChannel(), _wait = [];
_ch.port1.onmessage = () => _wait.shift()?.();
const breathe = () => new Promise((r) => { _wait.push(r); _ch.port2.postMessage(0); });
/** Run fn(y) for each row and give the page a turn every 9 ms. */
export async function rows(H, fn) {
    let t0 = performance.now();
    for (let y = 0; y < H; y++) { fn(y); if ((y & 7) === 7 && performance.now() - t0 > 9) { await breathe(); t0 = performance.now(); } }
}
const _T = new Float32Array(65536);
for (let i = 0; i < 65536; i++) { const v = Math.sin(i * 12.9898 + 78.233) * 43758.5453; _T[i] = v - Math.floor(v); }
const _h = (x, y) => _T[(Math.imul(x, 374761) + Math.imul(y, 668265) + ((x * y) << 3)) & 65535];
/** Smooth noise 0..1. */
export function noise(x, y) {
    const xi = Math.floor(x), yi = Math.floor(y); let u = x - xi, v = y - yi; u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
    const a = _h(xi, yi), b = _h(xi + 1, yi), c = _h(xi, yi + 1), d = _h(xi + 1, yi + 1);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
export function fbm(x, y, n = 4) { let s = 0, a = 0.5, t = 0; for (let i = 0; i < n; i++) { s += a * noise(x, y); t += a; a *= 0.5; x = x * 2.03 + 17.1; y = y * 2.03 + 9.2; } return s / t; }
/** Skin cells: 0 in the groove between two scales, up to 1 on top of a scale. */
export function scales(x, y) {
    const xi = Math.floor(x), yi = Math.floor(y); let a = 9, b = 9;
    for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) {
        const X = xi + i, Y = yi + j, dx = X + 0.15 + 0.7 * _h(X, Y) - x, dy = Y + 0.15 + 0.7 * _h(X + 91, Y + 37) - y, d = dx * dx + dy * dy;
        if (d < a) { b = a; a = d; } else if (d < b) b = d;
    }
    const e = Math.min(1, (Math.sqrt(b) - Math.sqrt(a)) * 2.4); return e * (2 - e);
}
function blur(src, W, H, r) {                                  // two box passes
    const tmp = new Float32Array(src.length); let a = src, b = tmp;
    for (let pass = 0; pass < 2; pass++) {
        for (let y = 0; y < H; y++) { let s = 0; const o = y * W; for (let x = -r; x <= r; x++) s += a[o + Math.min(W - 1, Math.max(0, x))];
            for (let x = 0; x < W; x++) { b[o + x] = s / (2 * r + 1); s += a[o + Math.min(W - 1, x + r + 1)] - a[o + Math.max(0, x - r)]; } }
        const out = pass ? b : new Float32Array(src.length), dst = out === b ? tmp : out, from = b;
        const res = dst === from ? new Float32Array(src.length) : dst;
        for (let x = 0; x < W; x++) { let s = 0; for (let y = -r; y <= r; y++) s += from[Math.min(H - 1, Math.max(0, y)) * W + x];
            for (let y = 0; y < H; y++) { res[y * W + x] = s / (2 * r + 1); s += from[Math.min(H - 1, y + r + 1) * W + x] - from[Math.max(0, y - r) * W + x]; } }
        a = res; b = new Float32Array(src.length);
    }
    return a;
}
const _cv = (W, H) => { const c = document.createElement("canvas"); c.width = W; c.height = H; return c; };
const _read = (W, H, q, box, fn, bg) => {
    const cv = _cv(W, H), c = cv.getContext("2d", { willReadFrequently: true });
    if (bg) { c.fillStyle = bg; c.fillRect(0, 0, W, H); }
    c.setTransform(q, 0, 0, q, -box[0] * q, -box[1] * q); c.lineJoin = "round"; c.lineCap = "round"; fn(c);
    const d = c.getImageData(0, 0, W, H).data; cv.width = cv.height = 1; return d;
};
/** Distance in pixels to the nearest empty pixel: D is > 0 inside on entry. */
function chamfer(D, W, H) {
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const i = y * W + x; if (!D[i]) continue;
        if (y) D[i] = Math.min(D[i], D[i - W] + 1, x ? D[i - W - 1] + 1.414 : 1e4, x < W - 1 ? D[i - W + 1] + 1.414 : 1e4); if (x) D[i] = Math.min(D[i], D[i - 1] + 1); }
    for (let y = H - 1; y >= 0; y--) for (let x = W - 1; x >= 0; x--) { const i = y * W + x; if (!D[i]) continue;
        if (y < H - 1) D[i] = Math.min(D[i], D[i + W] + 1, x ? D[i + W - 1] + 1.414 : 1e4, x < W - 1 ? D[i + W + 1] + 1.414 : 1e4); if (x < W - 1) D[i] = Math.min(D[i], D[i + 1] + 1); }
}
/** Outline of a list of muscles, see `form` below. */
export const blob = (c, form) => { for (const [a, b, r, d, e, q] of form) { c.beginPath(); limb(c, [a, b], [d, e + 0.01], r, q); c.fill(); } };
const _form = (form, melt) => {
    const P = form.map(([x, y, r, X, Y, R, z = 0, Z = z, k = melt]) => ({ x, y, r, dx: X - x, dy: Y - y, dr: R - r, z, dz: Z - z, k, m: 1 / ((X - x) ** 2 + (Y - y) ** 2 || 1) }));
    return (x, y) => {
        let v = -60;
        for (const p of P) {
            const u = x - p.x, w = y - p.y, t = Math.max(0, Math.min(1, (u * p.dx + w * p.dy) * p.m)), r = p.r + p.dr * t, a = u - p.dx * t, b = w - p.dy * t, d = Math.sqrt(a * a + b * b);
            const h = p.z + p.dz * t + (d < r ? Math.sqrt(r * r - d * d) : (r - d) * 1.6), q = Math.max(0, p.k - Math.abs(h - v)); v = Math.max(h, v) + (q * q) / (4 * p.k);
        }
        return v;
    };
};
/**
 * box [x0, y0, x1, y1] in units, q pixels per unit. mask(c) fills the outline. R = how far in from the edge the body is
 * still round. relief(c) paints grey on mid grey (lighter = higher), amp its height in units. bump(x, y) fine height in
 * units. skin(c) paints the colour. lamps: [{ d: [x, y, z] towards the lamp, c: [r, g, b] strength, wrap, spec, pow, rim,
 * shadow, mul(x, y) how much of it arrives there }]. form: muscles instead of the round edge, [x, y, r, x2, y2, r2, z, z2,
 * blend] tapered tubes that melt into each other (melt = how softly; blend per muscle). wet(x, y): shine. Returns { box, W, H, px: [one RGBA array per lamp] }.
 */
export async function sculpt({ box, q = 1, mask, R = 60, fat = 1, relief, amp = 20, bump, skin, lamps, soft = 2, ao = 0.06, form, melt = 16, round = 0, wet }) {
    const W = Math.round((box[2] - box[0]) * q), H = Math.round((box[3] - box[1]) * q), N = W * H;
    const M = _read(W, H, q, box, mask), K = _read(W, H, q, box, skin), D = new Float32Array(N), rq = R * q;
    await breathe();
    if (round) { const rr = Math.round(round * q); let m = new Float32Array(N); for (let i = 0; i < N; i++) m[i] = M[i * 4 + 3] / 255; m = blur(m, W, H, rr); for (let i = 0; i < N; i++) M[i * 4 + 3] = 255 * clamp((m[i] - 0.5) * (2 * rr + 1) + 0.5); await breathe(); }
    for (let i = 0; i < N; i++) D[i] = M[i * 4 + 3] > 127 ? 1e4 : 0;
    chamfer(D, W, H);
    await breathe();
    let Z = new Float32Array(N); const G = relief ? _read(W, H, q, box, relief, "#808080") : null;
    for (let i = 0; i < N; i++) { const k = 1 - Math.min(1, D[i] / rq); Z[i] = Math.sqrt(1 - k * k) * rq * fat + (G ? ((G[i * 4] - 128) / 127) * amp * q : 0); }
    if (form) { const f = _form(form, melt); await rows(H, (y) => { const uy = box[1] + y / q; for (let x = 0, i = y * W; x < W; x++, i++) if (M[i * 4 + 3]) Z[i] = f(box[0] + x / q, uy) * q * fat + (G ? ((G[i * 4] - 128) / 127) * amp * q : 0); else Z[i] = -20 * q; }); }
    if (soft) Z = blur(Z, W, H, soft);
    await breathe();
    if (bump) await rows(H, (y) => { const uy = box[1] + y / q; for (let x = 0, i = y * W; x < W; x++, i++) if (M[i * 4 + 3]) Z[i] += bump(box[0] + x / q, uy) * q; });
    const B = blur(Z, W, H, Math.max(3, Math.round(9 * q))); await breathe();
    const L = lamps.map((l) => { const n = Math.hypot(...l.d), d = l.d.map((v) => v / n), h = [d[0], d[1], d[2] + 1], m = Math.hypot(...h), f = Math.hypot(d[0], d[1]) || 1e-6;
        return { ...l, d, h: h.map((v) => v / m), sx: d[0] / f, sy: d[1] / f, up: d[2] / f, px: new Uint8ClampedArray(N * 4) }; });
    await rows(H, (y) => {
        for (let x = 0, i = y * W; x < W; x++, i++) {
            const a = M[i * 4 + 3]; if (!a) continue;
            const xl = x ? i - 1 : i, xr = x < W - 1 ? i + 1 : i, yu = y ? i - W : i, yd = y < H - 1 ? i + W : i;
            let nx = (Z[xl] - Z[xr]) / 2, ny = (Z[yu] - Z[yd]) / 2; const nl = 1 / Math.sqrt(nx * nx + ny * ny + 1), nz = nl; nx *= nl; ny *= nl;
            const occ = Math.max(0.16, Math.min(1.25, 0.9 + (Z[i] - B[i]) * ao / q));
            const ux = box[0] + x / q, uy = box[1] + y / q, gl = wet ? wet(ux, uy) : 1;
            for (const l of L) {
                const mu = l.mul ? l.mul(ux, uy) : 1; if (mu <= 0.002) { l.px[i * 4 + 3] = a; continue; }
                let df = nx * l.d[0] + ny * l.d[1] + nz * l.d[2]; const w = l.wrap || 0; df = Math.max(0, (df + w) / (1 + w));
                if (l.shadow && df > 0) { let sh = 1; for (let s = 2, st = 2.2 * q; s < 13; s++) { const r = s * st * (1 + s * 0.12), X = (x + l.sx * r) | 0, Y = (y + l.sy * r) | 0; if (X < 0 || Y < 0 || X >= W || Y >= H) break; const o = Z[Y * W + X] - Z[i] - l.up * r; if (o > 0) sh = Math.min(sh, 1 - o / (5 * q)); } df *= Math.max(l.shadow === true ? 0.06 : l.shadow, sh); }
                const hh = nx * l.h[0] + ny * l.h[1] + nz * l.h[2], sp = hh > 0 && df > 0 ? gl * (l.spec || 0) * hh ** (l.pow || 24) * Math.min(1, df * 3) : 0;
                const rm = l.rim ? l.rim * (1 - nz) ** 2 * Math.max(0, nx * l.sx + ny * l.sy) : 0, o = i * 4;
                for (let k = 0; k < 3; k++) l.px[o + k] = l.c[k] * mu * occ * (K[o + k] * df + 255 * sp + (40 + K[o + k] * 0.8) * rm);
                l.px[o + 3] = a;
            }
        }
    });
    return { box, W, H, px: L.map((l) => l.px) };
}
/** Put the pictures of a part on the stage once; S.dispose() frees them with the rest. */
export function part(S, key, sc) {
    let p = S.sprites.get(key + 0);
    if (!p) sc.px.forEach((d, i) => { const c = _cv(sc.W, sc.H); c.getContext("2d").putImageData(new ImageData(d, sc.W, sc.H), 0, 0); S.sprites.set(key + i, c); if (!i) p = c; });
    return p;
}
/** Draw a part: the first lamp covers what is behind it, the others add light. k = strength per lamp. */
export function drawPart(S, c, key, sc, k) {
    part(S, key, sc); const o = c.globalAlpha, op = c.globalCompositeOperation, b = sc.box;
    k.forEach((a, i) => { if (i && a <= 0.004) return; c.globalCompositeOperation = i ? "lighter" : op; c.globalAlpha = i ? Math.min(1, o * a) : o; c.drawImage(S.sprites.get(key + i), b[0], b[1], b[2] - b[0], b[3] - b[1]); });
    c.globalAlpha = o; c.globalCompositeOperation = op;
}
/** Merge parts that never move against each other into one (later parts lie on top). fade(x, y) 0..1 softens the result. */
export function fuse(list, fade) {
    const box = [0, 1, 2, 3].map((i) => Math[i < 2 ? "min" : "max"](...list.map((p) => p.box[i]))), q = list[0].W / (list[0].box[2] - list[0].box[0]);
    const W = Math.round((box[2] - box[0]) * q), H = Math.round((box[3] - box[1]) * q);
    const px = list[0].px.map((_, n) => {
        const c = _cv(W, H).getContext("2d", { willReadFrequently: true });
        for (const p of list) { const t = _cv(p.W, p.H); t.getContext("2d").putImageData(new ImageData(p.px[n], p.W, p.H), 0, 0); c.drawImage(t, Math.round((p.box[0] - box[0]) * q), Math.round((p.box[1] - box[1]) * q)); t.width = t.height = 1; }
        const d = c.getImageData(0, 0, W, H).data; c.canvas.width = c.canvas.height = 1;
        if (fade) for (let y = 0, i = 3; y < H; y++) for (let x = 0; x < W; x++, i += 4) if (d[i]) d[i] *= fade(box[0] + x / q, box[1] + y / q);
        return d;
    });
    return { box, W, H, px };
}
/** A one-off picture worked out pixel by pixel: fn(x, y) -> [r, g, b, a]. */
export async function field(box, q, fn) {
    const W = Math.round((box[2] - box[0]) * q), H = Math.round((box[3] - box[1]) * q), px = new Uint8ClampedArray(W * H * 4);
    await rows(H, (y) => { for (let x = 0; x < W; x++) { const v = fn(box[0] + (x + 0.5) / q, box[1] + (y + 0.5) / q), o = (y * W + x) * 4; px[o] = v[0]; px[o + 1] = v[1]; px[o + 2] = v[2]; px[o + 3] = v[3] * 255; } });
    return { box, W, H, px: [px] };
}
/** Closed soft outline through points. */
export const closed = (c, p) => { c.beginPath(); const n = p.length - 1; c.moveTo((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2); for (let i = 1; i <= n; i++) { const a = p[i % n], b = p[(i % n) + 1]; c.quadraticCurveTo(a[0], a[1], (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); } c.closePath(); };
/** Paint a soft hill (v > 0) or dent (v < 0) on the relief. */
export const lump = (c, x, y, rx, ry, rot, v) => {
    c.save(); c.translate(x, y); c.rotate(rot); c.scale(1, ry / rx);
    const g = c.createRadialGradient(0, 0, 0, 0, 0, rx), n = v > 0 ? 255 : 0;
    for (let i = 0; i <= 6; i++) g.addColorStop(i / 6, `rgba(${n},${n},${n},${Math.abs(v) * (1 - (i / 6) ** 2) ** 2})`);
    c.fillStyle = g; c.beginPath(); c.arc(0, 0, rx, 0, TAU); c.fill(); c.restore();
};
export const crease = (c, pts, w, v) => { for (let i = 3; i > 0; i--) { c.strokeStyle = v > 0 ? `rgba(255,255,255,${v / 3})` : `rgba(0,0,0,${-v / 3})`; c.lineWidth = (w * i) / 3; c.beginPath(); curve(c, pts); c.stroke(); } };
/** Scaly hide: big plates here, small beads there. */
export const hide = (a, b, big) => (x, y) => {
    const s = scales(x / big, y / big), f = scales(x / 6.5 + 40, y / 6.5), k = clamp(fbm(x / 60 + 5, y / 60) * 2.4 - 0.7);
    return a * s * k + b * f * (1 - k * 0.6) + (fbm(x / 26, y / 26) - 0.5) * 7 + (noise(x / 3, y / 3) - 0.5) * 0.7;
};
/** Long loose skin folds across direction (ux, uy), strongest below the line y0..y1. */
export const folds = (base, amp, ux, uy, w, l, y0, y1) => (x, y) => { const n = fbm((x * ux + y * uy) / w + 30, (y * ux - x * uy) / l + 9, 3), r = 1 - Math.min(1, Math.abs(n - 0.5) * 7); return base(x, y) - amp * r * r * clamp((y - y0) / (y1 - y0), 0.12); };
/** Blotchy skin colour. */
export const skin = (c, base, dark, pale) => {
    c.fillStyle = base; c.fillRect(-900, -600, 1900, 1500);
    const r = rng(5);
    for (let i = 0; i < 260; i++) { const x = -340 + r() * 1200, y = -190 + r() * 700, s = 14 + r() * 46; c.fillStyle = rgba(r() > 0.5 ? dark : pale, 0.1 + r() * 0.12); c.beginPath(); c.ellipse(x, y, s, s * 0.5, r() * 3, 0, TAU); c.fill(); }
};
export const shade = (c, x0, y0, x1, y1, stops) => { const g = c.createLinearGradient(x0, y0, x1, y1); stops.forEach(([k, v]) => g.addColorStop(k, v)); return g; };
/** Before the first picture: put every part and painted layer on the graphics card, so no frame has to do it later. */
export function warm(S, parts, pics = []) {
    const { ctx } = S, all = [...pics];
    for (const [sc, key] of parts) { part(S, key, sc); sc.px.forEach((_, i) => all.push(S.sprites.get(key + i))); }
    for (const p of all) ctx.drawImage(p, 0, 0, 8, 8);
}
/** Draw a backdrop; on a very wide window its mirror image continues it on both sides. */
export function wide(S, c, img, x, y, w, h) {
    if (S.hw < 780) { c.drawImage(img, x, y, w, h); return; }
    for (const e of [x, x + w]) { c.save(); c.translate(2 * e, 0); c.scale(-1, 1); c.drawImage(img, x + (e === x ? -4 : 4), y, w, h); c.restore(); }
    c.drawImage(img, x, y, w, h);
}
/** Film bars, never thicker than the space outside +-keep: a tall window must not lose its word. */
export const barsFor = (S, most, keep) => { const b = (1000 - S.w / 2.39) / 2; return b > 0 ? Math.min(most, (500 - keep) / b) : most; };
/** A tall window shows less at the sides: how far the camera moves towards a subject on the right. */
export const aside = (S, k) => Math.max(0, 800 - S.hw) * k;
/**
 * Carved lettering: paint(c) draws any text or strokes, the edge is worn a little by `rough` (units), and
 * ink(d, nx, ny, x, y) -> [r, g, b, a] colours each point. d = distance to the edge (+ inside), n = slope of the bevel.
 * Works the same for our own letters and for a system font, so no alphabet looks poorer than another.
 */
export function carve(b, k, paint, ink, { rough = 2, r = 2, reach = 14, seed = 1 } = {}) {
    const W = b.width, H = b.height, N = W * H, cv = _cv(W, H), c = cv.getContext("2d", { willReadFrequently: true });
    c.setTransform(k, 0, 0, k, W / 2, H / 2); c.fillStyle = c.strokeStyle = "#fff"; c.lineJoin = "miter"; paint(c);
    const im = c.getImageData(0, 0, W, H), p = im.data; let m = new Float32Array(N); for (let i = 0; i < N; i++) m[i] = p[i * 4 + 3] / 255;
    const rr = Math.max(1, Math.round(r * k)); m = blur(m, W, H, rr);
    const I = new Float32Array(N), O = new Float32Array(N), gn = 2 * rr + 1;
    for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) { if (m[i] > 0.001) m[i] = (m[i] - 0.5) * gn + (fbm(x / k / 13 + seed, y / k / 13, 3) - 0.5) * 2 * rough * k; else m[i] = -gn; const n = m[i] > 0; I[i] = n ? 1e4 : 0; O[i] = n ? 0 : 1e4; }
    chamfer(I, W, H); chamfer(O, W, H);
    for (let i = 0; i < N; i++) I[i] = I[i] > 0 ? Math.max(0, I[i] - 0.5 + Math.min(0.5, m[i]) - 0.5) : -(O[i] - 0.5);
    const B = blur(I, W, H, Math.max(1, Math.round(1.2 * k)));
    for (let y = 1, i = W; y < H - 1; y++) for (let x = 0; x < W; x++, i++) {
        const d = I[i] / k, o = i * 4; if (d < -reach || !x || x === W - 1) { p[o + 3] = 0; continue; }
        const v = ink(d, (B[i - 1] - B[i + 1]) / 2, (B[i - W] - B[i + W]) / 2, (x - W / 2) / k, (y - H / 2) / k);
        p[o] = v[0]; p[o + 1] = v[1]; p[o + 2] = v[2]; p[o + 3] = v[3] * 255;
    }
    for (let i = 0; i < W; i++) p[i * 4 + 3] = p[(N - W + i) * 4 + 3] = 0;
    b.getContext("2d").putImageData(im, 0, 0); cv.width = cv.height = 1;
}
/** The title in our letters, squeezed sideways by sx, as strokes; any other alphabet in a heavy system font. */
export function heavy(S, c, { size, track, w, sx = 1, r = 0, cap = "butt", font = "900 $px Impact, 'Arial Black', 'Noto Sans CJK SC', 'Microsoft YaHei', system-ui, sans-serif" }) {
    const L = S.title(size, track);
    if (!L) { c.textAlign = "center"; c.textBaseline = "middle"; const f = S.fitText(c, S.text, font, size * 1.25); c.lineJoin = "round"; c.lineWidth = f.size * 0.035; c.fillText(S.text, 0, size * 0.05); c.strokeText(S.text, 0, size * 0.05); return; }
    const q = Math.min(1, (L.u * 6) / size); c.lineWidth = w * q; c.lineCap = cap; c.lineJoin = "miter"; c.miterLimit = 3; c.beginPath();
    for (const g of L.glyphs) for (const l of g.lines) traceLine(c, l.map((v) => [v[0] * sx, v[1]]), 1, r * q);
    c.stroke();
}
