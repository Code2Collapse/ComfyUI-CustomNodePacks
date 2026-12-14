/**
 * c2c_film_fx/lib.mjs - drawing kit for the finish scenes (L9.510). Canvas2D only, no dependencies, no imports.
 *
 * Why .mjs: ComfyUI loads every *.js under the web folder at start-up. These files load only when a scene plays.
 * Units: the picture is always 1000 units high with (0,0) in the middle, so a scene looks the same in every window.
 * Colours are literal hex: a canvas cannot read a CSS var().
 */
export const TAU = Math.PI * 2;
export const clamp = (v, a = 0, b = 1) => (v < a ? a : v > b ? b : v);
export const lerp = (a, b, k) => a + (b - a) * k;
export const mix = (a, b, k) => a.map((v, i) => lerp(v, b[i], k));
/** Progress 0..1 of t between a and b, with an optional ease. */
export const seg = (t, a, b, e) => { const k = clamp((t - a) / (b - a)); return e ? e(k) : k; };
export const ease = {
    in2: (k) => k * k, out2: (k) => 1 - (1 - k) ** 2, out3: (k) => 1 - (1 - k) ** 3, in3: (k) => k ** 3,
    out4: (k) => 1 - (1 - k) ** 4, outExpo: (k) => (k >= 1 ? 1 : 1 - 2 ** (-10 * k)),
    inOut: (k) => (k < 0.5 ? 2 * k * k : 1 - (2 - 2 * k) ** 2 / 2),
    inOutExpo: (k) => (k <= 0 ? 0 : k >= 1 ? 1 : k < 0.5 ? 2 ** (20 * k - 10) / 2 : (2 - 2 ** (-20 * k + 10)) / 2),
    outBack: (k) => 1 + 2.7 * (k - 1) ** 3 + 1.7 * (k - 1) ** 2,
};
export function rng(seed) {
    let a = (seed * 2654435761) >>> 0 || 1;
    return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
/** Stable noise for one index: the same number on every frame. */
export const hash = (n) => { const v = Math.sin(n * 127.1 + 311.7) * 43758.5453; return v - Math.floor(v); };
export function rgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${clamp(a)})`;
}

const _mk = (w, h) => { const c = document.createElement("canvas"); c.width = Math.max(1, w | 0); c.height = Math.max(1, h | 0); return c; };

/** Piecewise keys [[t, value|array, ease?], ...]: value at time t. The ease belongs to the key it arrives at. */
export function keys(t, ks) {
    if (t <= ks[0][0]) return ks[0][1];
    for (let i = 1; i < ks.length; i++) {
        if (t <= ks[i][0]) {
            const k = (ks[i][2] || ease.inOut)(clamp((t - ks[i - 1][0]) / (ks[i][0] - ks[i - 1][0])));
            const a = ks[i - 1][1], b = ks[i][1];
            return Array.isArray(a) ? mix(a, b, k) : lerp(a, b, k);
        }
    }
    return ks[ks.length - 1][1];
}

/** Middle joint of a two-bone limb from a to b. bend = +1 / -1 picks the side. */
export function ik(a, b, l1, l2, bend = 1) {
    let dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy) || 1;
    const m = l1 + l2 - 0.5;
    if (d > m) { dx *= m / d; dy *= m / d; d = m; }
    const x = (l1 * l1 - l2 * l2 + d * d) / (2 * d), h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
    return { mid: [a[0] + (dx * x) / d - (dy * h * bend) / d, a[1] + (dy * x) / d + (dx * h * bend) / d], end: [a[0] + dx, a[1] + dy] };
}
/** Add a tapered limb to the current path. */
export function limb(c, a, b, ra, rb) {
    const g = Math.atan2(b[1] - a[1], b[0] - a[0]);
    c.moveTo(a[0] + Math.cos(g + Math.PI / 2) * ra, a[1] + Math.sin(g + Math.PI / 2) * ra);
    c.arc(a[0], a[1], ra, g + Math.PI / 2, g + Math.PI * 1.5);
    c.arc(b[0], b[1], rb, g - Math.PI / 2, g + Math.PI / 2);
    c.closePath();
}
export function poly(c, pts, close = true) {
    pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1])));
    if (close) c.closePath();
}
/** Smooth curve through points. */
export function curve(c, pts) {
    c.moveTo(pts[0][0], pts[0][1]);
    if (pts.length === 2) { c.lineTo(pts[1][0], pts[1][1]); return; }
    for (let i = 1; i < pts.length - 1; i++) {
        const q = i === pts.length - 2 ? pts[i + 1] : [(pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2];
        c.quadraticCurveTo(pts[i][0], pts[i][1], q[0], q[1]);
    }
}

/* -- our own letters: strokes on a 4 x 6 grid, so a title works without a font file -- */
const O = [[1, 0], [3, 0], [4, 1], [4, 5], [3, 6], [1, 6], [0, 5], [0, 1], [1, 0]];
const GLYPHS = {
    A: [[[0, 6], [0, 1.4], [1.4, 0], [2.6, 0], [4, 1.4], [4, 6]], [[0, 3.6], [4, 3.6]]],
    B: [[[0, 0], [3, 0], [3.8, 0.8], [3.8, 2.2], [3, 2.9], [0, 2.9]], [[3, 2.9], [4, 3.8], [4, 5.1], [3.1, 6], [0, 6], [0, 0]]],
    C: [[[4, 1], [3, 0], [1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5]]],
    D: [[[0, 0], [2.7, 0], [4, 1.3], [4, 4.7], [2.7, 6], [0, 6], [0, 0]]],
    E: [[[4, 0], [0, 0], [0, 6], [4, 6]], [[0, 3], [3.2, 3]]],
    F: [[[4, 0], [0, 0], [0, 6]], [[0, 3], [3.2, 3]]],
    G: [[[4, 1], [3, 0], [1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5], [4, 3.2], [2.3, 3.2]]],
    H: [[[0, 0], [0, 6]], [[4, 0], [4, 6]], [[0, 3], [4, 3]]],
    I: [[[0.5, 0], [0.5, 6]]],
    J: [[[4, 0], [4, 5], [3, 6], [1, 6], [0, 5], [0, 4.2]]],
    K: [[[0, 0], [0, 6]], [[4, 0], [0.2, 3.4]], [[1.5, 2.6], [4, 6]]],
    L: [[[0, 0], [0, 6], [3.8, 6]]],
    M: [[[0, 6], [0, 0], [2.3, 3.2], [4.6, 0], [4.6, 6]]],
    N: [[[0, 6], [0, 0], [4, 6], [4, 0]]],
    O: [O],
    P: [[[0, 6], [0, 0], [3, 0], [4, 1], [4, 2.5], [3, 3.5], [0, 3.5]]],
    Q: [O, [[2.4, 4.2], [4.2, 6.4]]],
    R: [[[0, 6], [0, 0], [3, 0], [4, 1], [4, 2.4], [3, 3.4], [0, 3.4]], [[2, 3.4], [4, 6]]],
    S: [[[4, 0.9], [3.1, 0], [0.9, 0], [0, 0.9], [0, 2.1], [0.9, 3], [3.1, 3], [4, 3.9], [4, 5.1], [3.1, 6], [0.9, 6], [0, 5.1]]],
    T: [[[0, 0], [4.2, 0]], [[2.1, 0], [2.1, 6]]],
    U: [[[0, 0], [0, 5], [1, 6], [3, 6], [4, 5], [4, 0]]],
    V: [[[0, 0], [2.1, 6], [4.2, 0]]],
    W: [[[0, 0], [1.2, 6], [2.7, 2.4], [4.2, 6], [5.4, 0]]],
    X: [[[0, 0], [4, 6]], [[4, 0], [0, 6]]],
    Y: [[[0, 0], [2.1, 3], [4.2, 0]], [[2.1, 3], [2.1, 6]]],
    Z: [[[0, 0], [4, 0], [0, 6], [4, 6]]],
    0: [O, [[2, 2.6], [2, 3.4]]],
    1: [[[0, 1.2], [1.4, 0], [1.4, 6]]],
    2: [[[0, 1], [1, 0], [3, 0], [4, 1], [4, 2], [0, 6], [4, 6]]],
    3: [[[0, 0], [4, 0], [2, 2.6], [3, 2.6], [4, 3.6], [4, 5], [3, 6], [1, 6], [0, 5]]],
    4: [[[3, 6], [3, 0], [0, 4], [4, 4]]],
    5: [[[4, 0], [0, 0], [0, 2.6], [3, 2.6], [4, 3.6], [4, 5], [3, 6], [0.6, 6], [0, 5.4]]],
    6: [[[3.6, 0], [1, 0], [0, 1], [0, 5], [1, 6], [3, 6], [4, 5], [4, 3.8], [3, 2.8], [0, 2.8]]],
    7: [[[0, 0], [4, 0], [1.6, 6]]],
    8: [[[1, 0], [3, 0], [3.8, 0.8], [3.8, 2.1], [3, 2.9], [1, 2.9], [0.2, 2.1], [0.2, 0.8], [1, 0]], [[1, 2.9], [0, 3.8], [0, 5.1], [1, 6], [3, 6], [4, 5.1], [4, 3.8], [3, 2.9]]],
    9: [[[4, 3.2], [1, 3.2], [0, 2.2], [0, 1], [1, 0], [3, 0], [4, 1], [4, 5], [3, 6], [0.4, 6]]],
    "!": [[[0.5, 0], [0.5, 4.2]], [[0.5, 5.7], [0.5, 6]]],
    ".": [[[0.5, 5.7], [0.5, 6]]],
    ",": [[[0.6, 5.5], [0.2, 6.8]]],
    "-": [[[0.4, 3], [3, 3]]],
    "+": [[[0.2, 3], [3.4, 3]], [[1.8, 1.4], [1.8, 4.6]]],
    "/": [[[0, 6], [3, 0]]],
    ":": [[[0.5, 1.6], [0.5, 1.9]], [[0.5, 4.4], [0.5, 4.7]]],
    "'": [[[0.5, 0], [0.3, 1.4]]],
    "?": [[[0, 1], [1, 0], [3, 0], [4, 1], [4, 2], [2, 3.2], [2, 4.2]], [[2, 5.7], [2, 6]]],
    "&": [[[4, 6], [0.8, 1.6], [0.8, 0.8], [1.6, 0], [2.6, 0.8], [2.6, 1.6], [0, 4], [0, 5], [1, 6], [2.4, 6], [4, 4]]],
};
/* Optical spacing: an open side (E to T) looks wider than it is, two full stems look tighter. */
const kern = (a, b) => (/[HIMNU]/.test(a) && /[BDEFHIKLMNPRU]/.test(b) ? 0.35 : 0) - (/[EFLTKXYZ]/.test(a) ? 0.4 : 0) - (/[TYVXJ]/.test(b) ? 0.4 : 0);
/** Lay out `text` in our letters, centred on 0,0. null = a letter is missing (the scene then uses the system font). */
export function layout(text, size, track = 1.5, maxW = Infinity) {
    const out = [];
    let u = size / 6, x = 0;
    for (const ch of String(text).toUpperCase()) {
        if (ch === " ") { x += 3; continue; }
        const g = GLYPHS[ch];
        if (!g) return null;
        const w = Math.max(...g.flat().map((p) => p[0]));
        if (out.length) x += kern(out[out.length - 1].ch, ch);
        out.push({ ch, x, w, g });
        x += w + track;
    }
    if (!out.length) return null;
    const W0 = out[out.length - 1].x + out[out.length - 1].w;
    if (W0 * u > maxW) u = maxW / W0;
    const ox = (-W0 * u) / 2, oy = -3 * u;
    return { w: W0 * u, h: 6 * u, u, glyphs: out.map((o) => ({ ch: o.ch, x: ox + o.x * u, w: o.w * u,
        lines: o.g.map((l) => l.map((p) => [ox + (o.x + p[0]) * u, oy + p[1] * u])) })) };
}
/** Trace part k (0..1) of a polyline; r rounds the corners (only for a whole line). */
export function traceLine(c, pts, k = 1, r = 0) {
    const n = pts.length - 1, closed = n > 1 && pts[0][0] === pts[n][0] && pts[0][1] === pts[n][1];
    if (k >= 1 && n > 1 && (r > 0 || closed)) {
        if (closed) {
            c.moveTo((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2);
            for (let i = 1; i <= n; i++) { const p = pts[i % n], q = pts[(i % n) + 1]; if (r) c.arcTo(p[0], p[1], q[0], q[1], r); else c.lineTo(p[0], p[1]); }
            c.closePath();
        } else {
            c.moveTo(pts[0][0], pts[0][1]);
            for (let i = 1; i < n; i++) c.arcTo(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], r);
            c.lineTo(pts[n][0], pts[n][1]);
        }
        return;
    }
    let total = 0;
    for (let i = 1; i <= n; i++) total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    let left = total * clamp(k);
    if (left <= 0) return;
    c.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i <= n && left > 0; i++) {
        const d = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) || 1e-6, f = Math.min(1, left / d);
        c.lineTo(lerp(pts[i - 1][0], pts[i][0], f), lerp(pts[i - 1][1], pts[i][1], f));
        left -= d;
    }
}

/** The stage a scene draws on: main picture + a small light buffer that becomes the glow. */
export class Stage {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext("2d");
        this.mips = [];
        this.sprites = new Map();
        this.baked = new Map();
    }
    resize(cssW, cssH, scale) {
        const W = Math.max(2, Math.round(cssW * scale)), H = Math.max(2, Math.round(cssH * scale));
        this.canvas.width = W; this.canvas.height = H; this.baked.clear(); this._tk = null;
        this.W = W; this.H = H; this.k = H / 1000; this.w = W / this.k; this.hw = this.w / 2;
        // High-res optical bloom mip chain (1/2 -> 1/16 instead of blocky 1/4 -> 1/32)
        this.mips = [2, 4, 8, 16].map((d) => _mk(W / d, H / d));
        this.g = this.mips[0].getContext("2d");
    }
    /** Free everything at once: no pixels stay behind after a scene. */
    dispose() {
        for (const c of [...this.mips, ...this.sprites.values(), ...this.baked.values(), this.canvas]) { c.width = 1; c.height = 1; }
        this.mips = []; this.sprites.clear(); this.baked.clear();
    }
    begin(t, opt = {}) {
        this.t = t; this.I = opt.intensity ?? 1; this.text = opt.title || "COMPLETED"; this.bars = 0; this.flashA = 0; this.grainA = 0.05;
        const { ctx, g } = this, m = this.mips[0];
        for (const [c, W, H] of [[ctx, this.W, this.H], [g, m.width, m.height]]) {
            c.setTransform(1, 0, 0, 1, 0, 0); c.globalAlpha = 1; c.globalCompositeOperation = "source-over"; c.clearRect(0, 0, W, H);
            c.setTransform(H / 1000, 0, 0, H / 1000, W / 2, H / 2); c.lineJoin = "round"; c.lineCap = "round";
        }
        g.globalCompositeOperation = "lighter";
    }
    /** Camera for everything inside fn. par < 1 = far layers move less. */
    cam({ x = 0, y = 0, zoom = 1, roll = 0, shake = 0 }, par, fn) {
        const s = shake * this.I, t = this.t, z = 1 + (zoom - 1) * par;
        const sx = Math.sin(t * 0.113) * s, sy = Math.sin(t * 0.157 + 1) * s;
        for (const c of [this.ctx, this.g]) { c.save(); c.rotate(roll); c.scale(z, z); c.translate(-x * par + sx, -y * par + sy); }
        try { fn(this.ctx, this.g); } finally { this.ctx.restore(); this.g.restore(); }
    }
    /** Run the same drawing on the picture and on the light buffer. */
    both(fn) { fn(this.ctx); fn(this.g); }
    /** A soft round light, baked once per colour. */
    puff(c, x, y, r, col, a = 1, ry = r) {
        if (a <= 0.003 || r <= 0) return;
        let s = this.sprites.get(col);
        if (!s) {
            s = _mk(96, 96);
            const q = s.getContext("2d"), gr = q.createRadialGradient(48, 48, 0, 48, 48, 48);
            for (let i = 0; i <= 8; i++) { const k = i / 8; gr.addColorStop(k, rgba(col, (1 - k) ** 2.2)); }
            q.fillStyle = gr; q.fillRect(0, 0, 96, 96);
            this.sprites.set(col, s);
        }
        const o = c.globalAlpha;
        c.globalAlpha = o * clamp(a); c.drawImage(s, x - r, y - ry, r * 2, ry * 2); c.globalAlpha = o;
    }
    /** A picture that does not change (skyline, hall): painted once, then copied. w x h in units. */
    bake(key, w, h, paint, q = 1) {
        let b = this.baked.get(key);
        if (!b) {
            b = _mk(w * this.k * q, h * this.k * q);
            const c = b.getContext("2d");
            c.setTransform(this.k * q, 0, 0, this.k * q, b.width / 2, b.height / 2); c.lineJoin = "round"; c.lineCap = "round";
            paint(c, b);
            this.baked.set(key, b);
        }
        return b;
    }
    /** Glowing stroke: coloured halo into the light buffer, white-hot core on the picture. */
    beam(path, col, w, a = 1, core = "#ffffff") {
        const { ctx, g } = this;
        g.save(); g.globalAlpha *= a; g.strokeStyle = col; g.lineWidth = w * 2.2; g.beginPath(); path(g); g.stroke(); g.restore();
        ctx.save(); ctx.globalAlpha *= a; ctx.strokeStyle = col; ctx.lineWidth = w * 1.55; ctx.beginPath(); path(ctx); ctx.stroke();
        ctx.strokeStyle = core; ctx.lineWidth = w * 0.85; ctx.beginPath(); path(ctx); ctx.stroke(); ctx.restore();
    }
    /** Sparks with closed-form motion: the same time always gives the same picture. */
    sparks({ t0, n, x, y, speed = [300, 900], dir = 0, spread = Math.PI, grav = 900, life = [300, 800], cols = ["#ffffff"], seed = 1, w = 3, drag = 2.4, trail = 26, floor = Infinity }) {
        const t = this.t;
        if (t < t0 || t > t0 + life[1]) return;
        const N = Math.round(n * this.I);
        const at = (v, vy, s) => { const q = (1 - Math.exp(-drag * s)) / drag; return [v * q, vy * q + 0.5 * grav * s * s]; };
        for (const c of [this.ctx, this.g]) {
            c.save(); c.globalCompositeOperation = "lighter";
            for (let i = 0; i < N; i++) {
                const h = hash(seed * 97 + i), h2 = hash(seed * 53 + i * 1.7), h3 = hash(seed * 31 + i * 2.3);
                const L = lerp(life[0], life[1], h3), s = t - t0;
                if (s > L) continue;
                const a = dir + (h - 0.5) * 2 * spread, sp = lerp(speed[0], speed[1], h2 * h2), vx = Math.cos(a) * sp, vy = Math.sin(a) * sp;
                const p = at(vx, vy, s / 1000), q = at(vx, vy, Math.max(0, s - trail) / 1000);
                if (y + p[1] > floor) { p[1] = floor - y - Math.abs(Math.sin(i)) * 14; q[1] = p[1]; }
                const f = 1 - s / L;
                c.globalAlpha = f; c.strokeStyle = cols[i % cols.length]; c.lineWidth = w * (0.5 + h3) * (0.4 + 0.6 * f) * (c === this.g ? 1.8 : 1);
                c.beginPath(); c.moveTo(x + q[0], y + q[1]); c.lineTo(x + p[0] + 0.01, y + p[1]); c.stroke();
            }
            c.restore();
        }
    }
    /** One big light event: white core, coloured halo, long flat lens streak. k = 1 at the hit, then falls. */
    flare(x, y, k, col, size = 1) {
        if (k <= 0.004) return;
        for (const c of [this.ctx, this.g]) {
            c.save(); c.globalCompositeOperation = "lighter";
            this.puff(c, x, y, 420 * size * (0.6 + k * 0.4), col, k * 0.8);
            this.puff(c, x, y, 190 * size, "#ffffff", k);
            this.puff(c, x, y, 1250 * size, col, k * 0.75, 13 * size + 5);
            this.puff(c, x, y, 700 * size, "#ffffff", k * 0.8, 6 * size + 2);
            this.puff(c, x, y, 9 * size + 3, col, k * 0.5, 420 * size);
            c.restore();
        }
    }
    /** Full-picture light, at most one per scene. */
    flash(a, col = "#ffffff") { this.flashA = clamp(a); this.flashCol = col; }
    /** Blur the light buffer by shrinking and growing it, and add it to the picture. Call again to layer light. */
    bloom(amount = 1) {
        const m = this.mips, ctx = this.ctx;
        const cp = (src, dst, op, a) => { const c = dst.getContext("2d"); c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.imageSmoothingQuality = "high"; c.globalCompositeOperation = op; c.globalAlpha = a; c.drawImage(src, 0, 0, dst.width, dst.height); c.restore(); };
        for (let i = 1; i < m.length; i++) cp(m[i - 1], m[i], "copy", 1);
        for (let i = m.length - 1; i > 0; i--) cp(m[i], m[i - 1], "lighter", 0.72);
        ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.imageSmoothingQuality = "high"; ctx.globalCompositeOperation = "lighter"; ctx.globalAlpha = 0.52 * amount;
        ctx.drawImage(m[0], 0, 0, this.W, this.H); ctx.restore();
        const g = this.g; g.save(); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, m[0].width, m[0].height); g.restore();
    }
    /** Film finish: flash, vignette, grain, bars. */
    finish() {
        const { ctx, W, H } = this;
        ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.globalAlpha = 1;
        if (this.flashA > 0.003) { ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = rgba(this.flashCol, this.flashA); ctx.fillRect(0, 0, W, H); }
        ctx.globalCompositeOperation = "source-over";
        ctx.drawImage(this.bake("vig", this.w, 1000, (c) => {
            const gr = c.createRadialGradient(0, 0, 320, 0, 0, Math.hypot(this.hw, 500));
            gr.addColorStop(0, "rgba(0,0,0,0)"); gr.addColorStop(1, "rgba(0,0,0,0.62)"); c.fillStyle = gr; c.fillRect(-this.hw, -500, this.w, 1000);
        }, 0.25), 0, 0, W, H);
        if (this.grainA) {
            const n = this.bake("grain", 256 / this.k, 256 / this.k, (c, b) => {
                const d = c.createImageData(b.width, b.height), r = rng(7);
                for (let i = 0; i < d.data.length; i += 4) { d.data[i] = d.data[i + 1] = d.data[i + 2] = r() * 255; d.data[i + 3] = 255; }
                c.putImageData(d, 0, 0);
            });
            const f = Math.floor(this.t / 42), ox = -Math.floor(hash(f) * 256), oy = -Math.floor(hash(f + 9) * 256);
            ctx.save(); ctx.globalCompositeOperation = "overlay"; ctx.globalAlpha = this.grainA * 2;
            ctx.fillStyle = ctx.createPattern(n, "repeat"); ctx.translate(ox, oy); ctx.fillRect(0, 0, W + 256, H + 256); ctx.restore();
        }
        if (this.bars > 0) {                                     // 2.39:1 picture; none when the window is already wider
            const b = Math.max(0, (H - W / 2.39) / 2) * this.bars;
            ctx.fillStyle = "#000000"; ctx.fillRect(0, 0, W, b); ctx.fillRect(0, H - b, W, b);
        }
    }
    /** Title block in our letters; null when the text has a letter we do not have. */
    title(size, track = 1.5) {
        const key = `${this.text}|${size}|${track}`;
        if (this._tk !== key) { this._tk = key; this._tl = layout(this.text, size, track, this.w * 0.84); }
        return this._tl;
    }
    /** Draw razor-sharp tracked cinema typography centred on (0,0) (replaces blocky 4x6 stick glyphs). */
    word(c, { size = 112, track = 1.5, w = 20, col = "#ffffff", k = 1, r = 0, cap = "butt", join = "miter", fill = false }) {
        c.save();
        c.textAlign = "center";
        c.textBaseline = "middle";
        const px = Math.max(12, size * 1.08);
        const f = this.fitText(c, this.text, "800 $px 'Segoe UI', system-ui, -apple-system, sans-serif", px);
        const spacing = Math.max(0, (track - 1) * f.size * 0.14);
        if ("letterSpacing" in c) c.letterSpacing = `${spacing.toFixed(1)}px`;
        c.globalAlpha *= clamp(k);
        c.strokeStyle = col;
        c.fillStyle = col;
        c.lineCap = cap;
        c.lineJoin = join;
        c.miterLimit = 3;
        if (fill || w <= 6) {
            c.fillText(this.text, 0, 0);
        } else {
            c.lineWidth = Math.max(1.5, w * 0.42);
            c.strokeText(this.text, 0, 0);
        }
        c.restore();
        return f.w + spacing * Math.max(0, this.text.length - 1);
    }
    /** Set a system font that fits. `font` has $ where the size goes. */
    fitText(c, text, font, size, maxW = this.w * 0.84) {
        c.font = font.replace("$", String(size));
        const w = c.measureText(text).width;
        if (w > maxW) { size *= maxW / w; c.font = font.replace("$", String(size)); }
        return { size, w: Math.min(w, maxW) };
    }
}
