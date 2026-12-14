// c2c_noodle_engine.js — shared noodle (link) drawing primitives + ONE animation scheduler.
// ---------------------------------------------------------------------------------------------
// L9.424 wave 1 (plan: docs/research/agy_neon_round5_cinematic_fx_2026-12-03.md, section C).
// PURE module: no imports, no DOM access at module eval, no timers. Everything that touches the
// browser (the rAF, the C2C runtime, matchMedia, the tab-hidden flag) is INJECTED, so
// the whole file runs under Node for tests (tests/test_noodle_engine.py).
//
// Rules this file enforces for every look built on it:
//   * glow = 2-3 concentric strokes of one path (or pre-baked sprites) - the canvas blur
//     property is never set anywhere in the noodle code (a source test greps for it);
//   * zero idle repaints - the scheduler runs ONE rAF only while something animates and stops
//     by itself; at rest every look is static (its static pass never reads the clock);
//   * colours are literal hex (a CSS var() in a canvas fillStyle paints black).

// ── names: ids, legacy aliases, migration ──────────────────────────────────────────────────
export const NEW_DEFAULT_STYLE = "lone-wolf";
export const DEFAULT_FX = "signal-sweep";

/** Old setting value -> new generic id (round 5 plan, section A). Every id ever shipped. */
export const LEGACY_STYLE_ALIAS = Object.freeze({
    "lightsaber": "plasma-blade", "neon-tube": "crimson-neon", "lightning": "arc-discharge",
    "ki-blast": "chi-beam", "ghostbusters": "proton-stream", "halo": "hardlight-bridge",
    "street-fighter": "hadou-surge", "mega-man": "buster-charge", "doom": "hellfire-argent",
    "comet": "starfall-comet", "hyperspace": "warp-streaks", "sonic": "mach-ring",
    "pulse-packet": "signal-packet", "rainbow-flow": "prism-flow", "rgb-spectrum": "chromatic-split",
    "rainbow-road": "starlight-ribbon", "gradient": "type-gradient",
    "spider-web": "comic-webline", "dna-helix": "bio-helix", "fire": "ember-stream",
    "aurora": "borealis-veil", "heartbeat": "cardio-ecgsignal", "upside-down": "abyssal-tendril",
    "avatar-bending": "elemental-braid", "jurassic": "amber-fossil", "elden-ring": "grace-filament",
    "candy": "velvet-ribbon",
    "matrix": "cipher-rain", "tron": "light-cycle", "portal": "aperture-wormhole",
    "dashed-march": "blueprint-dash", "john-wick": "noir-ballistic", "gta": "vice-synthwave",
    "minecraft": "voxel-bridge", "tetris": "polyomino-rail", "zelda": "relic-gold",
    "pokemon": "capsule-link", "among-us": "airlock-conduit", "metroid": "plasma-grapnel",
    "mortal-kombat": "ember-chain",
    "pacman": "pellet-runner", "space-invaders": "vector-swarm", "galaga": "starfighter-lane",
});

/** Style families (round-5 plan): the right-click menu is grouped by these, in this order. */
export const STYLE_FAMILIES = Object.freeze({
    "Lone Wolf": ["lone-wolf", "lone-wolf-crimson"],
    "Nightcall": ["nightcall-clean", "nightcall-pack"],
    "Energy beams": ["plasma-blade", "crimson-neon", "arc-discharge", "chi-beam", "proton-stream",
        "hardlight-bridge", "hadou-surge", "buster-charge", "hellfire-argent"],
    "Trails & velocity": ["starfall-comet", "warp-streaks", "mach-ring", "signal-packet", "prism-flow",
        "chromatic-split", "starlight-ribbon", "type-gradient"],
    "Organic & cinematic": ["comic-webline", "bio-helix", "ember-stream", "borealis-veil", "cardio-ecgsignal",
        "abyssal-tendril", "elemental-braid", "amber-fossil", "grace-filament", "velvet-ribbon"],
    "Glyph & cyber": ["cipher-rain", "light-cycle", "aperture-wormhole", "blueprint-dash", "noir-ballistic",
        "vice-synthwave"],
    "Segmented & tactile": ["voxel-bridge", "polyomino-rail", "relic-gold", "capsule-link", "airlock-conduit",
        "plasma-grapnel", "ember-chain"],
    "Retro vector": ["pellet-runner", "vector-swarm", "starfighter-lane"],
});
/** Every look drawn on the engine (wave 2: all of them - no legacy renderer is left). */
export const ENGINE_STYLES = Object.freeze(Object.values(STYLE_FAMILIES).flat());

/** Every value the style setting offers, in menu order. */
export const STYLE_IDS = Object.freeze(["default", ...ENGINE_STYLES]);

/** A saved style value -> the id to use. null/undefined/"" -> null (no saved choice: the
 *  setting's default applies). Known ids pass through; legacy ids map; anything else falls back
 *  to the new default so a stale value can never leave the combo blank. */
export function migrateStyle(raw) {
    if (raw === undefined || raw === null || raw === "") return null;
    const v = String(raw);
    if (STYLE_IDS.includes(v)) return v;
    if (Object.prototype.hasOwnProperty.call(LEGACY_STYLE_ALIAS, v)) return LEGACY_STYLE_ALIAS[v];
    return NEW_DEFAULT_STYLE;
}

/** Completion FX (round-5 plan section B): ONE completion system, setting mec.noodle.completion_fx. */
export const FX_BUILT = Object.freeze(["signal-sweep", "web-swing", "plasma-clash", "warp-jump", "comic-burst",
    "cyber-cascade", "ember-flare", "arcade-chomp"]);
/** The five small riders of before L9.424 (one runs along every wire), back under their old names. Not in "random". */
export const FX_RIDERS = Object.freeze(["pacman", "coin", "ring", "star", "invader"]);
export const FX_IDS = Object.freeze(["off", ...FX_BUILT, "random", ...FX_RIDERS]);
/** Names of the full-screen effects (c2c.completion_fx.style) -> the nearest wire effect, for callers that ask the
 *  wires for one. The five rider names are real wire effects again (L9.510), so FX_IDS answers them first. */
export const LEGACY_FX_ALIAS = Object.freeze({
    "pacman": "arcade-chomp", "coin": "signal-sweep", "ring": "signal-sweep",
    "star": "signal-sweep", "invader": "arcade-chomp",
    "confetti": "signal-sweep", "fireworks": "ember-flare", "sparkles": "signal-sweep", "balloons": "signal-sweep",
    "starwars": "plasma-clash", "saber-clash": "plasma-clash", "saber-duel": "plasma-clash", "tron": "cyber-cascade",
    "matrix": "cyber-cascade", "spiderman": "web-swing", "spiderman-swing": "web-swing", "portal": "warp-jump",
    "dragonball": "comic-burst", "street-fighter": "comic-burst", "mortal-kombat": "comic-burst",
    "doom": "ember-flare", "elden-ring": "ember-flare", "halo": "warp-jump", "sonic": "warp-jump",
    "space-invaders": "arcade-chomp", "tetris": "arcade-chomp", "mario": "arcade-chomp",
    "stranger": "ember-flare", "trophy": "signal-sweep", "level-up": "signal-sweep", "pokemon": "plasma-clash",
    "minecraft": "arcade-chomp", "zelda": "signal-sweep", "gta": "cyber-cascade", "metroid": "comic-burst", "among-us": "warp-jump",
});
export function migrateFx(raw) {
    if (raw === undefined || raw === null || raw === "") return null;
    const v = String(raw);
    if (FX_IDS.includes(v)) return v;
    if (Object.prototype.hasOwnProperty.call(LEGACY_FX_ALIAS, v)) return LEGACY_FX_ALIAS[v];
    return DEFAULT_FX;
}

// ── math ───────────────────────────────────────────────────────────────────────────────────
export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
export const lerp = (a, b, t) => a + (b - a) * t;
export const ease = Object.freeze({
    inOut: (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2),
    out: (t) => 1 - Math.pow(1 - t, 3),
    in: (t) => t * t * t,
    /** overshoot - follow-through */
    backOut: (t) => { const c = 1.70158; const u = t - 1; return 1 + (c + 1) * u * u * u + c * u * u; },
});

/** Quantise a clock to `fps` steps ("on twos" = 12 fps at a 24 fps feel). Returns MILLISECONDS
 *  at the start of the current step; the rAF cadence is untouched. */
export function stepOnTwos(nowMs, fps = 12) {
    const f = fps > 0 ? fps : 12;
    return (Math.floor((nowMs * f) / 1000) * 1000) / f;
}

/** Deterministic PRNG (mulberry32) - jagged arcs etc. are seeded from link ids, never Math.random. */
export function prng(seed) {
    let s = (seed | 0) ^ 0x9e3779b9;
    return () => {
        s = (s + 0x6d2b79f5) | 0;
        let t = Math.imul(s ^ (s >>> 15), 1 | s);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

/** "#rrggbb" + white mix -> "#rrggbb" (pack tint for the hot core). */
export function mixWhite(hex, k) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || ""));
    if (!m) return "#ffffff";
    const n = parseInt(m[1], 16);
    const ch = (s) => Math.round(lerp((n >> s) & 255, 255, k)).toString(16).padStart(2, "0");
    return "#" + ch(16) + ch(8) + ch(0);
}

// ── arc-length path sampling (follows whatever pipe shape the caller's pointFn traces) ────────
/** pointFn(t in 0..1) -> [x, y]. Returns { lut: Float32Array([x,y,s]*(n+1)), total }. */
export function buildArcLut(pointFn, samples = 24) {
    const n = Math.max(2, samples | 0);
    const lut = new Float32Array((n + 1) * 3);
    let px = 0, py = 0, s = 0;
    for (let i = 0; i <= n; i++) {
        const p = pointFn(i / n);
        const x = +p[0], y = +p[1];
        if (!Number.isFinite(x) || !Number.isFinite(y)) throw new Error("buildArcLut: non-finite point");
        if (i > 0) s += Math.hypot(x - px, y - py);
        lut[i * 3] = x; lut[i * 3 + 1] = y; lut[i * 3 + 2] = s;
        px = x; py = y;
    }
    return { lut, total: s, n };
}

function _arcIndex(lut, u) {
    const n = lut.length / 3 - 1;
    const total = lut[n * 3 + 2];
    const d = clamp(u, 0, 1) * total;
    let lo = 0, hi = n;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (lut[mid * 3 + 2] < d) lo = mid; else hi = mid; }
    const s0 = lut[lo * 3 + 2], s1 = lut[hi * 3 + 2];
    return [lo, hi, s1 > s0 ? (d - s0) / (s1 - s0) : 0];
}

/** Point at arc-length fraction u (uniform speed along the wire). */
export function pointAtArc(lut, u, out) {
    const [i, j, f] = _arcIndex(lut, u);
    const o = out || [0, 0];
    o[0] = lerp(lut[i * 3], lut[j * 3], f); o[1] = lerp(lut[i * 3 + 1], lut[j * 3 + 1], f);
    return o;
}
/** Unit tangent at arc-length fraction u. */
export function tangentAtArc(lut, u, out) {
    const [i, j] = _arcIndex(lut, u);
    const dx = lut[j * 3] - lut[i * 3], dy = lut[j * 3 + 1] - lut[i * 3 + 1];
    const l = Math.hypot(dx, dy) || 1;
    const o = out || [0, 0];
    o[0] = dx / l; o[1] = dy / l;
    return o;
}
/** Trace the part of the wire between arc fractions u0..u1 as a polyline (no beginPath). */
export function traceArcSegment(ctx, lut, u0, u1, steps = 8) {
    const a = clamp(Math.min(u0, u1), 0, 1), b = clamp(Math.max(u0, u1), 0, 1);
    const p = [0, 0];
    pointAtArc(lut, a, p); ctx.moveTo(p[0], p[1]);
    for (let k = 1; k <= steps; k++) { pointAtArc(lut, lerp(a, b, k / steps), p); ctx.lineTo(p[0], p[1]); }
}

// ── intensity (mec.noodle.intensity): halo alpha + particle budget ─────────────────────────
export const INTENSITY = Object.freeze({
    subtle: Object.freeze({ halo: 0.6, parts: 0.5 }),
    normal: Object.freeze({ halo: 1, parts: 1 }),
    cinematic: Object.freeze({ halo: 1.35, parts: 1.5 }),
});
let _int = INTENSITY.normal;
export function setIntensity(name) { _int = INTENSITY[name] || INTENSITY.normal; return _int; }
export function intensity() { return _int; }
/** n scaled by the particle budget (at least 1 when n > 0). */
export function budget(n) { return n > 0 ? Math.max(1, Math.round(n * _int.parts)) : 0; }

// ── beams: concentric multi-pass strokes, zoom-clamped ───────────────────────────────────────
/** Width factor so the CORE stays 1.2..6 screen px at any zoom; other passes keep their ratio. */
export function beamScale(coreW, scale) {
    const s = scale > 0 ? scale : 1;
    const w = clamp(coreW, 1.2 / s, 6 / s);
    return coreW > 0 ? w / coreW : 1;
}
/** passes: [[width, colour, alpha], ...] outer -> core (the LAST pass is the core).
 *  trace(ctx) adds the path (moveTo/curves) - called once per pass after beginPath; when
 *  trace.path is a Path2D it is stroked directly (built once per link geometry by the glue).
 *  lod=true keeps only the last two passes. Halo passes (alpha < 0.3, not the core) follow
 *  the intensity setting. */
export function strokeBeam(ctx, trace, passes, scale = 1, lod = false, widthMul = 1) {
    if (!passes.length) return;
    const k = beamScale(passes[passes.length - 1][0], scale) * widthMul;
    const first = lod ? Math.max(0, passes.length - 2) : 0;
    const prevAlpha = ctx.globalAlpha;
    for (let i = first; i < passes.length; i++) {
        const [w, col, al] = passes[i];
        const a = al == null ? 1 : al;
        ctx.globalAlpha = prevAlpha * (a < 0.3 && i < passes.length - 1 ? Math.min(1, a * _int.halo) : a);
        ctx.strokeStyle = col;
        ctx.lineWidth = w * k;
        if (trace.path) ctx.stroke(trace.path);
        else { ctx.beginPath(); trace(ctx); ctx.stroke(); }
    }
    ctx.globalAlpha = prevAlpha;
}
/** 2-3 pass glowing dot (no blur). */
export function glowDot(ctx, x, y, r, col, core = "#ffffff") {
    const a0 = ctx.globalAlpha;
    ctx.fillStyle = col;
    ctx.globalAlpha = a0 * 0.18; ctx.beginPath(); ctx.arc(x, y, r * 2.2, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = a0 * 0.6; ctx.beginPath(); ctx.arc(x, y, r * 1.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = core;
    ctx.globalAlpha = a0 * 0.95; ctx.beginPath(); ctx.arc(x, y, r * 0.55, 0, Math.PI * 2); ctx.fill();
    ctx.globalAlpha = a0;
}

/** Run draw(ctx, dx, dy, colour, alpha) three times: red left, cyan right, then the ink. */
export function drawChromatic(ctx, draw, offset = 1.5, ink = "#eceaf8",
                              red = "#ff1e38", cyan = "#7fd4f2") {
    draw(ctx, -offset, 0, red, 0.55);
    draw(ctx, offset, 0, cyan, 0.55);
    draw(ctx, 0, 0, ink, 1);
}

/** Ben-day halftone disc: dots on a `cell` grid, dot size falling off toward the rim. One fill. */
export function halftone(ctx, cx, cy, radius, cell, color, alpha = 1) {
    if (!(radius > 0) || !(cell > 0)) return 0;
    const a0 = ctx.globalAlpha;
    ctx.globalAlpha = a0 * alpha; ctx.fillStyle = color; ctx.beginPath();
    let dots = 0;
    const n = Math.ceil(radius / cell);
    for (let iy = -n; iy <= n; iy++) {
        const off = (iy & 1) ? cell / 2 : 0;          // offset rows, like print screens
        for (let ix = -n; ix <= n; ix++) {
            const x = ix * cell + off, y = iy * cell, d = Math.hypot(x, y);
            if (d > radius) continue;
            const r = cell * 0.48 * (1 - d / radius);
            if (r < 0.25) continue;
            ctx.moveTo(cx + x + r, cy + y); ctx.arc(cx + x, cy + y, r, 0, Math.PI * 2); dots++;
        }
    }
    ctx.fill(); ctx.globalAlpha = a0;
    return dots;
}

// ── particles: fixed pool, typed arrays, zero GC per frame ──────────────────────────────────
export class ParticlePool {
    constructor(max = 128) {
        this.max = max;
        this.x = new Float32Array(max); this.y = new Float32Array(max);
        this.vx = new Float32Array(max); this.vy = new Float32Array(max);
        this.age = new Float32Array(max); this.life = new Float32Array(max);
        this.size = new Float32Array(max); this.col = new Uint8Array(max);
        this.ay = new Float32Array(max); this.drag = new Float32Array(max);
        this.alive = new Uint8Array(max);
        this._n = 0; this._cursor = 0;
    }
    count() { return this._n; }
    /** -> slot index, or -1 when the pool is full (never grows). */
    spawn(x, y, vx, vy, lifeMs, size, colIdx = 0, ay = 0, drag = 1) {
        if (this._n >= this.max) return -1;
        for (let k = 0; k < this.max; k++) {
            const i = (this._cursor + k) % this.max;
            if (this.alive[i]) continue;
            this.alive[i] = 1; this._n++; this._cursor = (i + 1) % this.max;
            this.x[i] = x; this.y[i] = y; this.vx[i] = vx; this.vy[i] = vy;
            this.age[i] = 0; this.life[i] = Math.max(1, lifeMs); this.size[i] = size;
            this.col[i] = colIdx; this.ay[i] = ay; this.drag[i] = drag;
            return i;
        }
        return -1;
    }
    /** Advance dtMs (clamped to 50 so a stalled tab never teleports particles). */
    step(dtMs) {
        const dt = clamp(dtMs, 0, 50), s = dt / 1000;
        for (let i = 0; i < this.max; i++) {
            if (!this.alive[i]) continue;
            this.age[i] += dt;
            if (this.age[i] >= this.life[i]) { this.alive[i] = 0; this._n--; continue; }
            const d = Math.pow(this.drag[i], dt / 16.67);
            this.vx[i] *= d; this.vy[i] = this.vy[i] * d + this.ay[i] * s;
            this.x[i] += this.vx[i] * s; this.y[i] += this.vy[i] * s;
        }
    }
    clear() { this.alive.fill(0); this._n = 0; }
    /** palette: array of colours indexed by colIdx. One fill per colour. */
    draw(ctx, palette) {
        if (!this._n) return;
        const a0 = ctx.globalAlpha;
        for (let c = 0; c < palette.length; c++) {
            let any = false;
            for (let i = 0; i < this.max; i++) {
                if (!this.alive[i] || this.col[i] !== c) continue;
                if (!any) { ctx.fillStyle = palette[c]; any = true; }
                const k = 1 - this.age[i] / this.life[i];
                ctx.globalAlpha = a0 * k;
                ctx.beginPath(); ctx.arc(this.x[i], this.y[i], Math.max(0.3, this.size[i] * (0.4 + 0.6 * k)), 0, Math.PI * 2);
                ctx.fill();
            }
        }
        ctx.globalAlpha = a0;
    }
}

// ── sprite cache: offscreen canvases baked once ─────────────────────────────────────────────
/** makeCanvas(w, h) -> canvas-like with getContext("2d"). Injected so tests can count bakes. */
export function createSpriteCache(makeCanvas, maxEntries = 64) {
    const map = new Map();
    return {
        get(key, w, h, paint) {
            let c = map.get(key);
            if (c) return c;
            c = makeCanvas(w, h);
            if (!c) return null;
            paint(c.getContext("2d"), w, h);
            if (map.size >= maxEntries) map.delete(map.keys().next().value);
            map.set(key, c);
            return c;
        },
        size() { return map.size; },
        clear() { map.clear(); },
    };
}

// ── graph helpers for FX choreography (pure) ────────────────────────────────────────────────
/** edges: [{originId, targetId}] -> Map(nodeId -> longest-path depth). Cycles are cut. */
export function topoLevels(edges) {
    const lvl = new Map();
    for (const e of edges) { if (!lvl.has(e.originId)) lvl.set(e.originId, 0); if (!lvl.has(e.targetId)) lvl.set(e.targetId, 0); }
    const n = lvl.size;
    for (let pass = 0; pass < n; pass++) {           // Bellman-Ford style relax, bounded
        let changed = false;
        for (const e of edges) {
            const v = lvl.get(e.originId) + 1;
            if (v > lvl.get(e.targetId) && v <= n) { lvl.set(e.targetId, v); changed = true; }
        }
        if (!changed) break;
    }
    return lvl;
}

export const SWEEP_STAGGER_MS = 60;
export const SWEEP_TRAVEL_MS = 640;
/** signal-sweep: arc fraction of the wavefront on a link whose source sits at `level`, or -1. */
export function sweepU(tMs, level) {
    const p = (tMs - level * SWEEP_STAGGER_MS) / SWEEP_TRAVEL_MS;
    return p <= 0 || p >= 1 ? -1 : ease.inOut(p);
}
export function sweepDuration(maxLevel) { return Math.max(700, maxLevel * SWEEP_STAGGER_MS + SWEEP_TRAVEL_MS); }

// impact held for 2 drawings on twos so the comic impact frame reads (owner capture 2026-12-03)
export const SWING = Object.freeze({ anticipation: 100, swing: 300, impact: 170, fps: 12, maxHops: 6, tail: 200 });
export const SWING_HOP_MS = SWING.anticipation + SWING.swing + SWING.impact;

/** web-swing route: node-to-node, left to right. links: [{id, originId, targetId, a:[x,y], b:[x,y]}].
 *  Starts at the leftmost source; follows a link out of the node it landed on when one exists,
 *  else jumps to the next link further right. */
export function webSwingRoute(links, maxHops = SWING.maxHops) {
    const fwd = links.filter((l) => l && l.a && l.b && Number.isFinite(l.a[0]) && Number.isFinite(l.b[0]));
    if (!fwd.length) return [];
    const byX = fwd.slice().sort((p, q) => (p.a[0] - q.a[0]) || (p.b[0] - q.b[0]) || (p.id - q.id));
    const route = [byX[0]];
    const used = new Set([byX[0].id]);
    while (route.length < maxHops) {
        const last = route[route.length - 1];
        let next = byX.find((l) => !used.has(l.id) && l.originId === last.targetId && l.b[0] > last.b[0]);
        if (!next) next = byX.find((l) => !used.has(l.id) && l.a[0] >= last.b[0] - 1);
        if (!next) break;
        route.push(next); used.add(next.id);
    }
    return route;
}
export function webSwingDuration(hops) { return hops > 0 ? hops * SWING_HOP_MS + SWING.tail : 0; }

/** Deterministic frame state for web-swing at clock tMs (stepped on twos).
 *  -> { hop, phase: "anticipation"|"swing"|"impact"|"done", p (0..1 inside the phase), stepped } */
export function webSwingFrame(tMs, hops) {
    const stepped = stepOnTwos(Math.max(0, tMs), SWING.fps);
    if (!(hops > 0) || tMs >= hops * SWING_HOP_MS) {
        const linger = stepped - hops * SWING_HOP_MS;
        if (hops > 0 && linger < SWING.tail) return { hop: hops - 1, phase: "impact", p: 1, stepped };
        return { hop: Math.max(0, hops - 1), phase: "done", p: 1, stepped };
    }
    // step the clock INSIDE the hop so every hop starts on a fresh drawing (anticipation is
    // never skipped by a 12 fps step straddling the hop boundary)
    const hop = Math.floor(Math.max(0, tMs) / SWING_HOP_MS);
    const local = stepOnTwos(Math.max(0, tMs) - hop * SWING_HOP_MS, SWING.fps);
    if (local < SWING.anticipation) return { hop, phase: "anticipation", p: local / SWING.anticipation, stepped };
    if (local < SWING.anticipation + SWING.swing) {
        return { hop, phase: "swing", p: (local - SWING.anticipation) / SWING.swing, stepped };
    }
    return { hop, phase: "impact", p: (local - SWING.anticipation - SWING.swing) / SWING.impact, stepped };
}

// ── the ONE animation scheduler ─────────────────────────────────────────────────────────────
/**
 * deps (all injected):
 *   raf(fn) -> id, now() -> ms, requestRedraw() (coalesced C2C runtime redraw of the link canvas),
 *   isRunning(), tier() -> "full"|"lite", reducedMotion(), hidden(), extraActive() (e.g. particles alive)
 * Attention windows: hovering or selecting a link animates it for hoverMs / selectMs, then the
 * look settles static - a node left selected on screen never costs a repaint.
 */
export function createNoodleScheduler(deps = {}) {
    const d = {
        raf: deps.raf || ((fn) => setTimeout(fn, 16)),
        now: deps.now || (() => Date.now()),
        requestRedraw: deps.requestRedraw || (() => {}),
        isRunning: deps.isRunning || (() => false),
        tier: deps.tier || (() => "full"),
        reducedMotion: deps.reducedMotion || (() => false),
        hidden: deps.hidden || (() => false),
        extraActive: deps.extraActive || (() => false),
        hoverMs: deps.hoverMs ?? 6000,
        selectMs: deps.selectMs ?? 2500,
        fpsCap: deps.fpsCap ?? 30,
    };
    let loop = false, lastRedraw = -1e9;
    let hoverId = null, hoverUntil = 0, selKey = "", selUntil = 0;
    let fxStart = 0, fxEnd = 0;
    const stats = { frames: 0, redraws: 0, loops: 0 };

    const allowed = () => !d.hidden() && d.tier() !== "lite" && !d.reducedMotion();
    function fxActive(t = d.now()) { return fxEnd > t; }
    function wants(t = d.now()) {
        return d.isRunning() || (hoverId !== null && hoverUntil > t) || (selKey !== "" && selUntil > t)
            || fxActive(t) || !!d.extraActive();
    }
    function isActive() { return allowed() && wants(); }

    function tick() {
        stats.frames++;
        const t = d.now();
        if (!isActive()) {
            loop = false;
            d.requestRedraw();        // one settle frame: the static look replaces the last animated one
            stats.redraws++;
            return;
        }
        if (t - lastRedraw >= 1000 / d.fpsCap - 1) { lastRedraw = t; d.requestRedraw(); stats.redraws++; }
        d.raf(tick);
    }
    function kick() {
        if (loop || !isActive()) return false;
        loop = true; stats.loops++;
        d.raf(tick);
        return true;
    }
    return {
        kick,
        isActive,
        isLooping: () => loop,
        /** true when looks may run their animated pass (not just whether the loop runs). */
        motionAllowed: allowed,
        noteHover(id) {
            const v = id === undefined ? null : id;
            if (v === hoverId) return;
            hoverId = v; hoverUntil = v === null ? 0 : d.now() + d.hoverMs;
            if (v !== null) kick();
        },
        hoverLive(id) { return id !== null && id === hoverId && hoverUntil > d.now(); },
        noteSelection(key) {
            const v = key || "";
            if (v === selKey) return;
            selKey = v; selUntil = v ? d.now() + d.selectMs : 0;
            if (v) kick();
        },
        selectionLive() { return selKey !== "" && selUntil > d.now(); },
        /** Start a completion FX of durMs. Refused (false) in lite tier / reduced motion / hidden tab. */
        startFx(durMs) {
            if (!allowed()) return false;
            fxStart = d.now(); fxEnd = fxStart + Math.max(0, durMs);
            kick();
            return true;
        },
        setFxDuration(durMs) { if (fxEnd > 0) fxEnd = fxStart + Math.max(0, durMs); },
        cancelFx() { fxEnd = 0; },
        fxActive,
        fxElapsed: () => d.now() - fxStart,
        stats,
    };
}
