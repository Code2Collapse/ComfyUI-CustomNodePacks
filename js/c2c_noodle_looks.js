// c2c_noodle_looks.js — wave-1 noodle looks + completion FX, drawn ONLY with c2c_noodle_engine.js.
// ---------------------------------------------------------------------------------------------
// L9.424. PURE module (imports the engine only): tests render every look and FX into a recording
// context under Node. c2c_noodle_styles.js is the ComfyUI glue that calls these.
//
// Contract of a look: LOOKS[id](ctx, g, st)
//   g  = { id, a, b, trace(ctx), lut() -> {lut,total}, scale, lod }    (graph units; lut is lazy)
//   st = { color, pack, anim, hover, selected, t, pool }
//   * the STATIC pass never reads st.t - at rest every wire is identical frame to frame;
//   * the animated pass runs only when st.anim (the scheduler decides; lite / reduced motion off).
// Palette: Nightcall Crimson (ground #07081a, rim #2e2c61, violet #b494ff, crimson #ff1e38 /
// #ff4d6a, pink #ff3b9a, cyan #7fd4f2, gold #f3d288). Literal hex only.

import {
    strokeBeam, beamScale, glowDot, drawChromatic, halftone, traceArcSegment, pointAtArc, tangentAtArc,
    stepOnTwos, prng, mixWhite, clamp, lerp, ease, sweepU, webSwingFrame, SWING, budget, createSpriteCache,
    topoLevels, webSwingRoute, webSwingDuration, sweepDuration,
} from "./c2c_noodle_engine.js";

export const PARTICLE_PALETTE = Object.freeze(["#fff3b0", "#7fd4f2", "#ff4d6a", "#f3d288", "#ffd9b0", "#eceaf8",
    "#bab7db", "#fde0a0", "#76dccb"]);
const P_SPARK = 0, P_CYAN = 1, P_EMBER = 2, P_GOLD = 3, P_ORANGE = 4, P_ASH = 6, P_GRACE = 7, P_TEAL = 8;
const TAU = Math.PI * 2;

// one spawn burst per link per 12-fps step, whatever the frame rate
const _lastSpawn = new Map();
function _spawnStep(g, st, fps = 12) {
    if (!st.pool || g.lod) return false;
    const s = stepOnTwos(st.t, fps);
    if (_lastSpawn.get(g.id) === s) return false;
    if (_lastSpawn.size > 512) _lastSpawn.clear();
    _lastSpawn.set(g.id, s);
    return true;
}
function _sparks(st, x, y, tx, ty, n, col, spread = 0.31, speed = 70, life = 280, ay = 0, seed = 1) {
    const r = prng(seed);
    const base = Math.atan2(ty, tx);
    n = budget(n);
    for (let i = 0; i < n; i++) {
        const ang = base + (r() * 2 - 1) * spread, v = speed * (0.6 + 0.6 * r());
        st.pool.spawn(x, y, Math.cos(ang) * v, Math.sin(ang) * v, life * (0.7 + 0.5 * r()), 1.1 + r(), col, ay, 0.94);
    }
}
const _P = [0, 0], _T = [0, 0];

/** Short glowing slice of the wire around arc fraction u (the "hot-spot" / pulse). */
function _hotSlice(ctx, g, u, halfLen, col, w, scale) {
    const L = g.lut();
    const h = halfLen / Math.max(1, L.total);
    strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - h, u + h, 6),
        [[w * 2.6, col, 0.22], [w, "#ffffff", 0.9]], scale);
}
/** Collar / boot: a short thick segment along the tangent at an end. */
function _collar(ctx, g, atEnd, len, w, col, ring) {
    const L = g.lut();
    const u = atEnd ? 1 : 0, dir = atEnd ? -1 : 1;
    pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
    const x2 = _P[0] + _T[0] * len * dir, y2 = _P[1] + _T[1] * len * dir;
    ctx.lineCap = "butt";
    ctx.strokeStyle = col; ctx.lineWidth = w;
    ctx.beginPath(); ctx.moveTo(_P[0], _P[1]); ctx.lineTo(x2, y2); ctx.stroke();
    if (ring) {
        ctx.strokeStyle = ring; ctx.lineWidth = Math.max(0.8, w * 0.22);
        ctx.beginPath(); ctx.moveTo(_P[0], _P[1]); ctx.lineTo(x2, y2); ctx.stroke();
    }
    ctx.lineCap = "round";
}
function _chevron(ctx, x, y, tx, ty, s) {
    const nx = -ty, ny = tx;
    ctx.moveTo(x - tx * s + nx * s * 0.8, y - ty * s + ny * s * 0.8);
    ctx.lineTo(x, y);
    ctx.lineTo(x - tx * s - nx * s * 0.8, y - ty * s - ny * s * 0.8);
}

/** Jagged arc polyline (seeded), interior points displaced along the normal. */
function _traceJagged(ctx, L, seed, amp, n = 16) {
    const r = prng(seed);
    pointAtArc(L.lut, 0, _P); ctx.moveTo(_P[0], _P[1]);
    for (let i = 1; i < n; i++) {
        const u = i / n; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
        const taper = Math.sin(Math.PI * u), off = (r() * 2 - 1) * amp * taper;
        ctx.lineTo(_P[0] - _T[1] * off, _P[1] + _T[0] * off);
    }
    pointAtArc(L.lut, 1, _P); ctx.lineTo(_P[0], _P[1]);
}
/** Sine tether around the wire. */
function _traceSine(ctx, L, amp, wavelength, phase, n = 40) {
    for (let i = 0; i <= n; i++) {
        const u = i / n; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
        const off = amp * Math.sin((u * L.total) / wavelength * TAU + phase) * Math.sin(Math.PI * u);
        const x = _P[0] - _T[1] * off, y = _P[1] + _T[0] * off;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
}

// ── the looks ──────────────────────────────────────────────────────────────────────────────
export const LOOKS = {
    "lone-wolf"(ctx, g, st) {
        const w = st.hover ? 1.32 : st.selected ? 1.2 : 1;
        // Obsidian dark outer sheath + deep lone-wolf violet rim + razor silver-violet core (zero rainbow)
        strokeBeam(ctx, g.trace, [
            [6.4, "#040208", 0.88],
            [3.8, "#6d28d9", 0.32],
            [2.0, "#a855f7", 0.92],
            [0.85, "#ede9fe", 0.42],
        ], g.scale, g.lod, w);
        if (!g.lod) {
            _collar(ctx, g, false, 10, 4.0 * w, "#120c20", "#a855f7");
            _collar(ctx, g, true, 10, 4.0 * w, "#120c20", "#ff2a4b");
        }
        if (st.anim && !g.lod) {
            // Blood-crimson energy pulse travels ONLY during active execution (0% idle repaints)
            _hotSlice(ctx, g, (st.t / 950) % 1, 30, "#ff2a4b", 2.4, g.scale);
            const L = g.lut();
            pointAtArc(L.lut, (st.t / 950) % 1, _P);
            glowDot(ctx, _P[0], _P[1], 2.5, "#ff2a4b", "#f3e8ff");
        }
    },
    "lone-wolf-crimson"(ctx, g, st) {
        const w = st.hover ? 1.32 : st.selected ? 1.2 : 1;
        // Obsidian casing + deep violet outer aura + blood-crimson inner filament
        strokeBeam(ctx, g.trace, [
            [6.8, "#040208", 0.9],
            [4.2, "#7c3aed", 0.28],
            [2.1, "#e11d48", 0.95],
            [0.85, "#ffd6df", 0.48],
        ], g.scale, g.lod, w);
        if (!g.lod) {
            _collar(ctx, g, false, 10, 4.0 * w, "#140914", "#e11d48");
            _collar(ctx, g, true, 10, 4.0 * w, "#140914", "#a855f7");
        }
        if (st.anim && !g.lod) {
            _hotSlice(ctx, g, (st.t / 880) % 1, 32, "#a855f7", 2.5, g.scale);
            const L = g.lut();
            pointAtArc(L.lut, (st.t / 880) % 1, _P);
            glowDot(ctx, _P[0], _P[1], 2.6, "#ff2a4b", "#ffffff");
        }
    },
    "nightcall-clean"(ctx, g, st) {
        const w = st.hover ? 1.3 : 1;
        strokeBeam(ctx, g.trace, [[5.5, "#050710", 0.75], [2.4, st.color, 1], [1.0, "#ffffff", 0.18]], g.scale, g.lod, w);
        if (st.anim) {
            const L = g.lut(); const u = (st.t / 900) % 1;
            pointAtArc(L.lut, u, _P); glowDot(ctx, _P[0], _P[1], 2.6, st.color);
        }
    },
    "nightcall-pack"(ctx, g, st) {
        const col = st.pack || st.color, hot = mixWhite(col, 0.35);
        strokeBeam(ctx, g.trace, [[8, col, 0.14], [3.6, col, 0.38], [1.8, hot, 0.95]], g.scale, g.lod, st.hover ? 1.25 : 1);
        if (!g.lod) { const L = g.lut();
            pointAtArc(L.lut, 0, _P); glowDot(ctx, _P[0], _P[1], 1.8, col, hot);
            pointAtArc(L.lut, 1, _P); glowDot(ctx, _P[0], _P[1], 1.8, col, hot); }
        if (st.anim) _hotSlice(ctx, g, (st.t / 1200) % 1, 26, col, 2.2, g.scale);
    },
    "plasma-blade"(ctx, g, st) {
        const hum = st.anim ? 1 + 0.18 * Math.sin(stepOnTwos(st.t, 24) * 0.9) : 1;
        strokeBeam(ctx, g.trace, [[10, st.color, 0.16], [4.5, st.color, 0.55], [1.8 * hum, "#f8fbff", 0.98]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (!g.lod) { _collar(ctx, g, false, 9, 5, "#2e2c61", "#eceaf8"); _collar(ctx, g, true, 9, 5, "#2e2c61", "#eceaf8"); }
        if (st.anim) {
            const u = ease.inOut((st.t % 900) / 900);
            _hotSlice(ctx, g, u, 14, st.color, 2.4, g.scale);
            if (_spawnStep(g, st)) { const L = g.lut(); pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
                _sparks(st, _P[0], _P[1], _T[0], _T[1], 2, P_SPARK, 0.31, 80, 280, 0, g.id * 31 + (st.t | 0)); }
        }
    },
    "crimson-neon"(ctx, g, st) {
        // Nightcall Crimson signage: dark glass casing, crimson tube, near-white hot core. The pack
        // accent only tints the electrode boots. 4 strokes at rest, 2 while zoomed out / moving.
        let flick = 1, lumen = 1;
        if (st.anim) {
            const r = prng((stepOnTwos(st.t, 12) | 0) + g.id * 7)();
            flick = 0.86 + 0.14 * r; lumen = 0.85 + 0.15 * Math.sin(st.t / 1200 * TAU);
        }
        const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * flick;
        strokeBeam(ctx, g.trace, [[10, "#ff1e38", 0.18 * lumen], [5, "#12040c", 0.9], [3, "#ff1e38", 1],
            [1.2, "#ffd9de", 0.95]], g.scale, g.lod, st.hover ? 1.2 : 1);
        ctx.globalAlpha = a0;
        if (!g.lod) { const boot = st.pack || "#2e2c61";
            _collar(ctx, g, false, 7, 6, "#1e1f47", boot); _collar(ctx, g, true, 7, 6, "#1e1f47", boot); }
    },
    "arc-discharge"(ctx, g, st) {
        const L = g.lut();
        const seed = g.id * 977 + (st.anim ? (stepOnTwos(st.t, 12) / 83) | 0 : 0);
        const amp = clamp(L.total * 0.04, 3, 14);
        strokeBeam(ctx, (c) => _traceJagged(c, L, seed, amp),
            [[6, "#7ba3f8", 0.18], [1.6, "#7fd4f2", 1], [0.7, "#ffffff", 0.9]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim && !g.lod) {
            const r = prng(seed + 5);
            ctx.strokeStyle = "#7fd4f2"; ctx.lineWidth = 1 / Math.max(0.5, g.scale);
            ctx.beginPath();
            for (let k = 0; k < 2; k++) {
                const u = 0.2 + 0.6 * r(); pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
                const s = r() > 0.5 ? 1 : -1;
                ctx.moveTo(_P[0], _P[1]);
                ctx.lineTo(_P[0] + (_T[0] * 0.5 - _T[1] * s) * 9, _P[1] + (_T[1] * 0.5 + _T[0] * s) * 9);
                ctx.lineTo(_P[0] + (_T[0] - _T[1] * s * 1.6) * 11, _P[1] + (_T[1] + _T[0] * s * 1.6) * 11);
            }
            ctx.stroke();
            if (_spawnStep(g, st)) { const u = r(); pointAtArc(L.lut, u, _P);
                _sparks(st, _P[0], _P[1], 0, -1, 2, P_CYAN, Math.PI, 50, 180, 0, seed); }
        }
    },
    "chi-beam"(ctx, g, st) {
        const L = g.lut(), slices = 4;
        if (!g.lod) for (let i = 0; i < slices; i++) {
            strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, i / slices, (i + 1) / slices, 6),
                [[lerp(11, 6, i / (slices - 1)), "#7fd4f2", 0.18]], g.scale);
        }
        strokeBeam(ctx, g.trace, [[4, "#b494ff", 0.6], [2, "#ffffff", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (st.anim) {
            for (let k = 0; k < 3; k++) {
                const u = ((st.t / 700) + k / 3) % 1; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
                const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * (1 - u) * 0.9;
                ctx.strokeStyle = "#7fd4f2"; ctx.lineWidth = 1.4;
                ctx.beginPath(); ctx.ellipse(_P[0], _P[1], 2.5, 5 + 4 * u, Math.atan2(_T[1], _T[0]), 0, TAU); ctx.stroke();
                ctx.globalAlpha = a0;
            }
            pointAtArc(L.lut, 0, _P);
            const ph = (st.t / 250) % 1;
            ctx.fillStyle = "#c6c2ff";
            ctx.beginPath();
            for (let k = 0; k < 6; k++) {
                const ang = k / 6 * TAU + ph * 2, rr = 12 * (1 - ph);
                ctx.moveTo(_P[0] + Math.cos(ang) * rr + 1, _P[1] + Math.sin(ang) * rr);
                ctx.arc(_P[0] + Math.cos(ang) * rr, _P[1] + Math.sin(ang) * rr, 1, 0, TAU);
            }
            ctx.fill();
        }
    },
    "proton-stream"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[8, "#f3d288", 0.16], [3, "#f1aa7b", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        const phase = st.anim ? stepOnTwos(st.t, 24) / 1000 * 18 * TAU : 0;
        if (!g.lod) strokeBeam(ctx, (c) => _traceSine(c, L, 4, 11, phase), [[1.4, "#ff4d6a", 0.95]], g.scale);
        if (st.anim && _spawnStep(g, st, 24)) {
            const u = prng(g.id + (st.t | 0))(); pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            _sparks(st, _P[0], _P[1], -_T[1], _T[0], 2, P_ORANGE, 1.2, 60, 220, 0, (st.t | 0) + g.id);
        }
    },
    "hardlight-bridge"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#0a0b20", 1], [2.6, "#7fd4f2", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) {
            const gap = 28, off = st.anim ? (st.t * 0.09) % gap : 0;
            ctx.strokeStyle = "#c6c2ff"; ctx.lineWidth = 1.2;
            const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * 0.45;
            ctx.beginPath();
            for (let s = gap / 2 + off; s < L.total - 4; s += gap) {
                const u = s / L.total; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
                _chevron(ctx, _P[0], _P[1], _T[0], _T[1], 3.2);
            }
            ctx.stroke(); ctx.globalAlpha = a0;
        }
        if (st.anim) _hotSlice(ctx, g, ease.out((st.t % 1000) / 1000), 18, "#7fd4f2", 2, g.scale);
    },
    "hadou-surge"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[9, "#7ba3f8", 0.18], [4, "#7fd4f2", 0.55], [1.6, "#ffffff", 0.95]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const p = (st.t % 650) / 650, u = ease.out(p);
            for (let k = 1; k <= 3; k++) {                       // mist rings left behind
                const uu = u - k * 0.08; if (uu <= 0) break;
                pointAtArc(L.lut, uu, _P);
                const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * 0.3 * (1 - k / 4);
                ctx.strokeStyle = "#c6c2ff"; ctx.lineWidth = 1;
                ctx.beginPath(); ctx.arc(_P[0], _P[1], 3 + k * 2.5, 0, TAU); ctx.stroke(); ctx.globalAlpha = a0;
            }
            pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            const ang = Math.atan2(_T[1], _T[0]);
            strokeBeam(ctx, (c) => c.arc(_P[0], _P[1], 7, ang - 1.1, ang + 1.1),
                [[5, "#7fd4f2", 0.3], [2, "#ffffff", 1]], g.scale);
        }
    },
    "buster-charge"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#7ba3f8", 0.15], [3.2, "#1e1f47", 1], [1.6, "#7fd4f2", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const h = 5 / Math.max(1, L.total);
            for (let k = 0; k < 3; k++) {
                const u = ((st.t / 550) + k / 3) % 1;
                strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - h, u + h, 2), [[4, "#f3d288", 1], [1.4, "#fffbe8", 1]], g.scale);
                if (u < 0.06) { pointAtArc(L.lut, 0, _P); glowDot(ctx, _P[0], _P[1], 3.5, "#f3d288"); }
            }
        }
    },
    "hellfire-argent"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[9, "#ff1e38", 0.18], [5.5, "#1c1b28", 1], [2.4, "#ff1e38", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = (st.t % 500) / 500;                       // sawtooth surge
            _hotSlice(ctx, g, u, 22, "#ff4d6a", 2.2, g.scale);
            if (_spawnStep(g, st)) { pointAtArc(L.lut, u, _P);
                _sparks(st, _P[0], _P[1], 0, -1, 2, P_EMBER, 0.7, 40, 350, -30, g.id * 13 + (st.t | 0)); }
        }
    },
    "comic-webline"(ctx, g, st) {
        // ink outline + silk core; the red/cyan misregistration only when it can be seen (scale >= 0.6,
        // not moving); end splats are baked halftone sprites (one drawImage each).
        const L = g.lut();
        const fine = !g.lod && g.scale >= 0.6;
        if (fine) {
            strokeBeam(ctx, g.trace, [[4.5, "#07081a", 1]], g.scale, false, st.hover ? 1.2 : 1);
            _offsetStroke(ctx, g, -1, 0, 1.4, "#ff1e38", 0.55);
            _offsetStroke(ctx, g, 1, 0, 1.4, "#7fd4f2", 0.55);
            strokeBeam(ctx, g.trace, [[2.2, "#eceaf8", 1]], g.scale);
        } else strokeBeam(ctx, g.trace, [[4.5, "#07081a", 1], [2.2, "#eceaf8", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) {
            pointAtArc(L.lut, 0, _P); _halftoneStamp(ctx, _P[0], _P[1], 6, 2.2, "#eceaf8", 0.8);
            pointAtArc(L.lut, 1, _P); _halftoneStamp(ctx, _P[0], _P[1], 6, 2.2, "#eceaf8", 0.8);
        }
        if (st.anim) {
            const p = (stepOnTwos(st.t, 12) % 600) / 600;      // ink bead zips on twos
            pointAtArc(L.lut, p, _P); glowDot(ctx, _P[0], _P[1], 2.2, "#ff1e38");
            if (p > 0.4 && p < 0.7) { pointAtArc(L.lut, 0.5, _P); _halftoneStamp(ctx, _P[0], _P[1], 9, 2.6, "#ff1e38", 0.7); }
        }
    },

    // ── Family 2: trails & velocity ─────────────────────────────────────────────────────────
    "starfall-comet"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#b494ff", 0.12], [1.6, "#7fd4f2", 0.45]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = ease.inOut((st.t % 1100) / 1100);
            const tail = 70 / Math.max(70, L.total);
            for (let k = 0; k < 4; k++) {                   // tapering ion tail, brightest at the head
                const u1 = u - tail * k / 4, u0 = u - tail * (k + 1) / 4;
                strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u0, u1, 3),
                    [[3.4 - k * 0.7, k ? "#7fd4f2" : "#eceaf8", 0.85 - k * 0.2]], g.scale);
            }
            pointAtArc(L.lut, u, _P); glowDot(ctx, _P[0], _P[1], 3, "#7fd4f2");
            if (_spawnStep(g, st)) { tangentAtArc(L.lut, u, _T);
                _sparks(st, _P[0], _P[1], -_T[1], _T[0], 2, P_CYAN, Math.PI, 30, 450, 0, g.id * 17 + (st.t | 0)); }
        }
    },
    "warp-streaks"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[2.2, "#0a0b20", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) { ctx.setLineDash([10, 14]); strokeBeam(ctx, g.trace, [[1.4, "#eceaf8", 0.6]], g.scale); ctx.setLineDash([]); }
        if (st.anim) {
            ctx.lineCap = "round";
            for (let k = 0; k < 10; k++) {
                const p = ((st.t / 700) + k / 10) % 1, u = p * p;          // accelerating needles
                const len = (18 + 14 * ((k * 7) % 5) / 4) * (0.4 + p) / Math.max(40, L.total);
                strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - len, u, 2),
                    [[1.6, k % 3 ? "#eceaf8" : "#7fd4f2", 0.4 + 0.6 * p]], g.scale);
            }
        }
    },
    "mach-ring"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[6, "#7ba3f8", 0.14], [3, "#7ba3f8", 0.9], [1.2, "#ffffff", 0.9]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const p = (st.t % 900) / 900, u = 1 - Math.pow(1 - p, 5);      // quint-out blur streak
            _hotSlice(ctx, g, u, 30, "#7ba3f8", 2.6, g.scale);
            ctx.strokeStyle = "#f3d288"; ctx.lineWidth = 1.4;
            for (let k = 0; k < 5; k++) {
                const uu = (k + 1) / 6; if (uu > u + 0.05) continue;       // rings pop as the streak passes
                pointAtArc(L.lut, uu, _P);
                const th = st.t / 160 + k;
                ctx.beginPath(); ctx.ellipse(_P[0], _P[1], Math.max(0.6, 4.5 * Math.abs(Math.cos(th))), 4.5, 0, 0, TAU); ctx.stroke();
            }
        }
    },
    "signal-packet"(ctx, g, st) {
        const L = g.lut(), c = st.color;
        strokeBeam(ctx, g.trace, [[5, c, 0.12], [2, c, 0.5]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const h = 14 / Math.max(14, L.total);
            for (let k = 0; k < 2; k++) {
                const u = ((st.t / 900) + k / 2) % 1;
                strokeBeam(ctx, (cx) => traceArcSegment(cx, L.lut, u - h, u, 3), [[6, c, 0.35], [2.6, "#ffffff", 1]], g.scale);
            }
        }
    },
    "prism-flow"(ctx, g, st) {
        const L = g.lut();
        const gr = _grad(ctx, g, "prism", [[0, "#b494ff"], [0.5, "#ff3b9a"], [1, "#7fd4f2"]]);
        strokeBeam(ctx, g.trace, [[7, gr, 0.14], [2.8, gr, 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = (st.t % 1600) / 1600;
            _hotSlice(ctx, g, u, 22, "#ff3b9a", 2.4, g.scale);
            for (let k = 0; k < 4; k++) { pointAtArc(L.lut, (u + k / 4 + 0.12) % 1, _P);
                glowDot(ctx, _P[0], _P[1], 1.2 + 0.6 * Math.abs(Math.sin(st.t / 300 + k)), "#eceaf8"); }
        }
    },
    "chromatic-split"(ctx, g, st) {
        const d = st.anim ? 1.65 + 0.85 * Math.sin(st.t / 800 * TAU) : 1.5;
        if (g.lod) { strokeBeam(ctx, g.trace, [[1.8, "#76dccb", 0.9]], g.scale); return; }
        _offsetStroke(ctx, g, 0, -d, 1.4, "#ff1e38", 0.7);
        _offsetStroke(ctx, g, 0, d, 1.4, "#7ba3f8", 0.7);
        strokeBeam(ctx, g.trace, [[1.4 * (st.hover ? 1.3 : 1), "#76dccb", 0.85]], g.scale);
    },
    "starlight-ribbon"(ctx, g, st) {
        const L = g.lut();
        const gr = _grad(ctx, g, "star", [[0, "#ff3b9a"], [0.33, "#b494ff"], [0.66, "#7fd4f2"], [1, "#f3d288"]]);
        strokeBeam(ctx, g.trace, [[4.5, gr, 0.75]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) { _offsetStroke(ctx, g, 0, -3.2, 1, "#ffffff", 0.6); _offsetStroke(ctx, g, 0, 3.2, 1, "#ffffff", 0.6); }
        if (st.anim) {
            ctx.fillStyle = "#ffffff";
            for (let k = 0; k < 8; k++) {
                const u = ((st.t / 2400) + k / 8) % 1; pointAtArc(L.lut, u, _P);
                const s = 1 + 2.2 * Math.abs(Math.sin((st.t / 400) * Math.PI + k * 1.7));
                _star4(ctx, _P[0], _P[1] + (k & 1 ? 3.2 : -3.2), s);
            }
        }
    },
    "type-gradient"(ctx, g, st) {
        const to = st.pack && st.pack !== st.color ? st.pack : "#b494ff";
        const gr = _grad(ctx, g, "type:" + st.color + to, [[0, st.color], [1, to]]);
        strokeBeam(ctx, g.trace, [[6, gr, 0.14], [2.6, gr, 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) _hotSlice(ctx, g, ease.inOut((st.t % 1200) / 1200), 20, st.color, 2, g.scale);
    },

    // ── Family 3: organic & cinematic ───────────────────────────────────────────────────────
    "bio-helix"(ctx, g, st) {
        const L = g.lut();
        const ph = st.anim ? (st.t / 1400) * TAU : 0;
        if (g.lod) { strokeBeam(ctx, g.trace, [[1.8, st.color, 1]], g.scale); return; }
        const amp = 4.5, wl = 28;
        ctx.strokeStyle = "#eceaf8"; ctx.lineWidth = 1;          // depth-sorted rungs
        _along(L, 14, (u, x, y, tx, ty) => {
            const th = (u * L.total) / wl * TAU + ph, o = amp * Math.sin(th) * Math.sin(Math.PI * u);
            const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * (0.15 + 0.25 * (1 + Math.cos(th)) / 2);
            ctx.beginPath(); ctx.moveTo(x - ty * o, y + tx * o); ctx.lineTo(x + ty * o, y - tx * o); ctx.stroke();
            ctx.globalAlpha = a0;
        });
        strokeBeam(ctx, (c) => _traceSine(c, L, amp, wl, ph), [[1.8, st.color, 1]], g.scale);
        strokeBeam(ctx, (c) => _traceSine(c, L, amp, wl, ph + Math.PI), [[1.8, "#b494ff", 1]], g.scale);
        if (st.anim) for (let k = 0; k < 4; k++) {
            pointAtArc(L.lut, ((st.t / 1600) + k / 4) % 1, _P); glowDot(ctx, _P[0], _P[1], 1.8, "#eceaf8");
        }
    },
    "ember-stream"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[6, "#ff1e38", 0.22], [3, "#f1aa7b", 1], [1.2, "#f3d288", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = (st.t % 1300) / 1300;
            _hotSlice(ctx, g, u, 24, "#ff4d6a", 2.4, g.scale);
            if (_spawnStep(g, st, 24)) { const r = prng(g.id * 41 + (st.t | 0)); pointAtArc(L.lut, r(), _P);
                _sparks(st, _P[0], _P[1], 0, -1, 2, r() > 0.5 ? P_GOLD : P_EMBER, 0.6, 26, 400, -18, g.id + (st.t | 0)); }
        }
    },
    "borealis-veil"(ctx, g, st) {
        const L = g.lut();
        const w = st.anim ? Math.sin(st.t / 2400 * TAU) * 2.5 : 0;
        if (!g.lod) {
            _offsetStroke(ctx, g, 0, -3 - w, 4, "#76dccb", 0.35);
            _offsetStroke(ctx, g, 0, 3 + w, 4, "#b494ff", 0.35);
        }
        strokeBeam(ctx, g.trace, [[1.4 * (st.hover ? 1.3 : 1), "#8ee09d", 0.8]], g.scale);
        if (st.anim) {
            ctx.strokeStyle = "#8ee09d"; ctx.lineWidth = 1;
            for (let k = 0; k < 6; k++) {
                const u = ((st.t / 3000) + k / 6) % 1; pointAtArc(L.lut, u, _P);
                const h = 5 + 4 * Math.abs(Math.sin(st.t / 500 + k));
                const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * 0.45;
                ctx.beginPath(); ctx.moveTo(_P[0], _P[1] - h); ctx.lineTo(_P[0], _P[1] + h * 0.4); ctx.stroke();
                ctx.globalAlpha = a0;
            }
        }
    },
    "cardio-ecgsignal"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#ff1e38", 0.15], [2, "#ff4d6a", 0.75]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = (st.t % 1000) / 1000, win = 60 / Math.max(60, L.total);
            const wave = (c) => {                            // P-QRS-T complex just behind the lead dot
                for (let i = 0; i <= 24; i++) {
                    const q = i / 24, uu = u - win * (1 - q); pointAtArc(L.lut, uu, _P); tangentAtArc(L.lut, uu, _T);
                    const o = -_ecg(q) * 11;
                    const x = _P[0] - _T[1] * o, y = _P[1] + _T[0] * o;
                    if (i === 0) c.moveTo(x, y); else c.lineTo(x, y);
                }
            };
            strokeBeam(ctx, wave, [[4, "#ff1e38", 0.25], [1.6, "#ffd9de", 1]], g.scale);
            strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - win * 3, u - win, 6), [[1.6, "#ff4d6a", 0.35]], g.scale);
            pointAtArc(L.lut, u, _P); glowDot(ctx, _P[0], _P[1], 2.2, "#ff4d6a");
        }
    },
    "abyssal-tendril"(ctx, g, st) {
        const L = g.lut();
        const throb = st.anim ? 0.55 + 0.45 * Math.sin(st.t / 1600 * TAU) : 0.75;
        const amp = clamp(L.total * 0.012, 1, 4);
        strokeBeam(ctx, g.trace, [[7, "#ff1e38", 0.12]], g.scale, g.lod);
        strokeBeam(ctx, (c) => _traceJagged(c, L, g.id * 131, amp, 20), [[4, "#1c1b28", 1]], g.scale, false, st.hover ? 1.2 : 1);
        strokeBeam(ctx, (c) => _traceJagged(c, L, g.id * 131, amp, 20), [[1.4, "#ff1e38", throb]], g.scale);
        if (st.anim && _spawnStep(g, st, 8)) { const r = prng(g.id * 5 + (st.t | 0)); pointAtArc(L.lut, r(), _P);
            _sparks(st, _P[0], _P[1], r() - 0.5, -0.6, 1, P_ASH, Math.PI, 12, 700, -4, g.id * 3 + (st.t | 0)); }
    },
    "elemental-braid"(ctx, g, st) {
        const L = g.lut();
        const ELEM = ["#7fd4f2", "#ff4d6a", "#f3d288", "#eceaf8"];
        const comp = ELEM[(g.id >>> 0) % 4];
        const ph = st.anim ? (st.t / 1100) * TAU : 0;
        strokeBeam(ctx, g.trace, [[5, comp, 0.12]], g.scale, g.lod);
        if (g.lod) { strokeBeam(ctx, g.trace, [[1.8, st.color, 1]], g.scale); return; }
        strokeBeam(ctx, (c) => _traceSine(c, L, 3.5, 22, ph), [[1.8, st.color, 1]], g.scale);
        strokeBeam(ctx, (c) => _traceSine(c, L, 3.5, 22, ph + Math.PI * 0.8), [[1.8, comp, 1]], g.scale);
        if (st.anim && _spawnStep(g, st)) { const r = prng(g.id * 9 + (st.t | 0)); pointAtArc(L.lut, r(), _P);
            _sparks(st, _P[0], _P[1], 0, -1, 2, comp === "#ff4d6a" ? P_EMBER : P_CYAN, Math.PI, 40, 300, 0, g.id * 7 + (st.t | 0)); }
    },
    "amber-fossil"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[4, "#292838", 1], [2, "#f3d288", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) {
            ctx.strokeStyle = "#f1aa7b"; ctx.lineWidth = 2.2; ctx.lineCap = "butt"; ctx.beginPath();
            _along(L, 40, (u, x, y, tx, ty) => { ctx.moveTo(x - ty * 3.5, y + tx * 3.5); ctx.lineTo(x + ty * 3.5, y - tx * 3.5); });
            ctx.stroke(); ctx.lineCap = "round";
        }
        if (st.anim) {
            _hotSlice(ctx, g, (st.t % 900) / 900, 16, "#f3d288", 2.2, g.scale);
            for (let k = 0; k < 4; k++) { pointAtArc(L.lut, ((st.t / 2000) + k / 4) % 1, _P);
                glowDot(ctx, _P[0] + 4 * Math.sin(st.t / 300 + k), _P[1] - 5 - 3 * Math.cos(st.t / 400 + k), 1, "#f3d288"); }
        }
    },
    "grace-filament"(ctx, g, st) {
        const L = g.lut();
        const breath = st.anim ? 0.7 + 0.6 * (0.5 + 0.5 * Math.sin(st.t / 2000 * TAU)) : 1;
        strokeBeam(ctx, g.trace, [[7, "#f1aa7b", 0.14 * breath], [1.5, "#f3d288", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim && _spawnStep(g, st, 12)) { const r = prng(g.id * 23 + (st.t | 0)); pointAtArc(L.lut, r(), _P);
            st.pool.spawn(_P[0], _P[1], 10 + 8 * r(), -14 - 10 * r(), 650, 1.4, P_GRACE, -6, 0.98); }
    },
    "velvet-ribbon"(ctx, g, st) {
        strokeBeam(ctx, g.trace, [[4, "#ff3b9a", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) {
            ctx.setLineDash([7, 7]); ctx.lineDashOffset = st.anim ? -((st.t / 1200) * 14) % 14 : 0;
            strokeBeam(ctx, g.trace, [[1.6, "#eceaf8", 0.75]], g.scale);
            ctx.setLineDash([]); ctx.lineDashOffset = 0;
        }
        if (st.anim) _hotSlice(ctx, g, ease.inOut((st.t % 1400) / 1400), 16, "#ff3b9a", 2, g.scale);
    },

    // ── Family 4: glyph & cyber ─────────────────────────────────────────────────────────────
    "cipher-rain"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#48d97a", 0.12], [2.2, "#101128", 1], [1.4, "#48d97a", 0.8]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim && !g.lod) {
            const step = stepOnTwos(st.t, 12), frame = (step / 83.333) | 0;
            ctx.font = "bold 7px monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            for (let k = 0; k < 8; k++) {
                const r = prng(g.id * 97 + k);
                const u = r(), life = (frame + ((r() * 6) | 0)) % 6;
                pointAtArc(L.lut, u, _P);
                for (let j = 0; j <= life && j < 3; j++) {
                    const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * (j === life ? 1 : 0.4);
                    ctx.fillStyle = j === life ? "#8ee09d" : "#48d97a";
                    ctx.fillText(HEX[(g.id + k * 5 + frame + j) & 15], _P[0], _P[1] + 4 + (life - j) * 7);
                    ctx.globalAlpha = a0;
                }
            }
        }
    },
    "light-cycle"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#7fd4f2", 0.22], [3.2, "#7fd4f2", 1], [1.4, "#07081a", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (st.anim) {
            const p = (st.t % 1200) / 1200, q = ease.inOut(Math.min(1, p / 0.6));
            if (p < 0.6) {
                pointAtArc(L.lut, 0.5 * q, _P); _disc(ctx, _P[0], _P[1], "#ff1e38");
                pointAtArc(L.lut, 1 - 0.5 * q, _P); _disc(ctx, _P[0], _P[1], "#7fd4f2");
            } else {
                const k = (p - 0.6) / 0.4; pointAtArc(L.lut, 0.5, _P);
                strokeBeam(ctx, (c) => c.arc(_P[0], _P[1], 3 + 14 * ease.out(k), 0, TAU),
                    [[3, "#ffffff", 0.3 * (1 - k)], [1.2, "#ffffff", 1 - k]], g.scale);
            }
        }
    },
    "aperture-wormhole"(ctx, g, st) {
        const L = g.lut();
        const gr = _grad(ctx, g, "aperture", [[0, "#f1aa7b"], [1, "#7fd4f2"]]);
        strokeBeam(ctx, g.trace, [[7, gr, 0.16], [2.8, gr, 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (!g.lod) {
            pointAtArc(L.lut, 0, _P); _portal(ctx, _P[0], _P[1], "#f1aa7b", 1);
            pointAtArc(L.lut, 1, _P); _portal(ctx, _P[0], _P[1], "#7fd4f2", 1);
        }
        if (st.anim) {
            const p = ease.inOut((st.t % 850) / 850);
            pointAtArc(L.lut, p, _P); tangentAtArc(L.lut, p, _T);
            ctx.strokeStyle = p < 0.5 ? "#f1aa7b" : "#7fd4f2"; ctx.lineWidth = 1.6;
            ctx.beginPath(); ctx.ellipse(_P[0], _P[1], 2.5, 6 + 4 * Math.sin(Math.PI * p), Math.atan2(_T[1], _T[0]), 0, TAU); ctx.stroke();
        }
    },
    "blueprint-dash"(ctx, g, st) {
        strokeBeam(ctx, g.trace, [[4, st.color, 0.08]], g.scale, g.lod);
        ctx.setLineDash([8, 5]); ctx.lineDashOffset = st.anim ? -((st.t * 0.045) % 13) : 0;
        strokeBeam(ctx, g.trace, [[1.8 * (st.hover ? 1.3 : 1), st.color, 1]], g.scale);
        ctx.setLineDash([]); ctx.lineDashOffset = 0;
    },
    "noir-ballistic"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[3.6, "#1c1b28", 1], [1.2, "#ff1e38", 0.85]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) { _collar(ctx, g, false, 5, 4.4, "#c9a86a", "#eceaf8"); _collar(ctx, g, true, 5, 4.4, "#c9a86a", "#eceaf8"); }
        if (st.anim) {
            const c = st.t % 900;
            if (c < 350) {
                const u = c / 350, h = 16 / Math.max(16, L.total);
                strokeBeam(ctx, (cx) => traceArcSegment(cx, L.lut, u - h, u, 2), [[3, "#f3d288", 0.35], [1.6, "#fff3b0", 1]], g.scale);
                if (c < 120 && _spawnStep(g, st, 24)) { pointAtArc(L.lut, 0.02, _P); tangentAtArc(L.lut, 0.02, _T);
                    _sparks(st, _P[0], _P[1], _T[1], -_T[0], 4, P_GOLD, 0.9, 55, 260, 60, g.id + (st.t | 0)); }
            }
        }
    },
    "vice-synthwave"(ctx, g, st) {
        const gr = _grad(ctx, g, "vice", [[0, "#ff3b9a"], [0.5, "#b494ff"], [1, "#7fd4f2"]]);
        strokeBeam(ctx, g.trace, [[4.5, gr, 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) _offsetStroke(ctx, g, 0, -1.3, 1, "#ffffff", 0.5);
        if (st.anim) {
            const u = (st.t % 1000) / 1000;
            _hotSlice(ctx, g, u, 18, u < 0.5 ? "#ff3b9a" : "#7fd4f2", 2.4, g.scale);
            const L = g.lut(); pointAtArc(L.lut, u, _P); _star4(ctx, _P[0], _P[1], 4, "#ffffff");
        }
    },

    // ── Family 5: segmented & tactile ───────────────────────────────────────────────────────
    "voxel-bridge"(ctx, g, st) {
        const L = g.lut();
        if (g.lod) { strokeBeam(ctx, g.trace, [[4, "#2e2c61", 1]], g.scale); return; }
        const lit = st.anim ? ((stepOnTwos(st.t, 12) / 83.333) | 0) : -99;
        const n = Math.max(1, Math.floor(L.total / 8));
        const path = (pred, inset, top) => { ctx.beginPath();
            _along(L, 8, (u, x, y, tx, ty, i) => { if (pred(i)) ctx.rect(x - 3 + inset, y - 3 + inset, 6 - 2 * inset, top ? 1.6 : 6 - 2 * inset); }); };
        ctx.fillStyle = "#2e2c61"; path(() => true, 0, false); ctx.fill();
        ctx.fillStyle = "#8ee09d"; path(() => true, 0, true); ctx.fill();
        ctx.strokeStyle = "#0a0b20"; ctx.lineWidth = 1; path(() => true, 0, false); ctx.stroke();
        if (st.anim) {
            const head = lit % (n + 6);
            ctx.fillStyle = "#c8ffd0"; path((i) => i <= head && i > head - 3, 0.5, false); ctx.fill();
        }
    },
    "polyomino-rail"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[6, "#07081a", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (g.lod) { strokeBeam(ctx, g.trace, [[4, "#b494ff", 1]], g.scale); return; }
        const COLS = ["#7fd4f2", "#b494ff", "#ff4d6a", "#f3d288"];
        const shift = st.anim ? ((stepOnTwos(st.t, 10) / 100) | 0) : 0;
        const seg = 12 / Math.max(12, L.total), n = Math.ceil(1 / seg);
        ctx.lineCap = "butt";
        for (let c = 0; c < 4; c++) {
            strokeBeam(ctx, (cx) => { for (let i = 0; i < n; i++) if (((i + shift) & 3) === c) {
                const u0 = i * seg + seg * 0.08, u1 = Math.min(1, (i + 1) * seg - seg * 0.08);
                if (u0 < u1) traceArcSegment(cx, L.lut, u0, u1, 2); } }, [[4.2, COLS[c], 1]], g.scale);
        }
        ctx.lineCap = "round";
        if (st.anim) { const i = shift % n;                     // the block locking in this step
            strokeBeam(ctx, (cx) => traceArcSegment(cx, L.lut, i * seg, Math.min(1, (i + 1) * seg), 2), [[6, "#ffffff", 0.3], [3, "#ffffff", 0.95]], g.scale); }
        if (st.anim && shift % n === n - 1) strokeBeam(ctx, g.trace, [[5, "#ffffff", 0.6]], g.scale);   // line-clear flash
    },
    "relic-gold"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[6, "#f3d288", 0.14], [3, "#f3d288", 1], [1.2, "#76dccb", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (!g.lod) for (const u of [1 / 3, 2 / 3]) {
            pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            const x = _P[0], y = _P[1], tx = _T[0] * 5, ty = _T[1] * 5;
            ctx.beginPath(); ctx.moveTo(x - tx, y - ty); ctx.lineTo(x - ty * 0.7, y + tx * 0.7); ctx.lineTo(x + tx, y + ty);
            ctx.lineTo(x + ty * 0.7, y - tx * 0.7); ctx.closePath();
            ctx.fillStyle = "#76dccb"; ctx.fill(); ctx.strokeStyle = "#f3d288"; ctx.lineWidth = 1.2; ctx.stroke();
        }
        if (st.anim) {
            _hotSlice(ctx, g, ease.inOut((st.t % 1500) / 1500), 12, "#f3d288", 2, g.scale);
            if (_spawnStep(g, st, 12)) { const r = prng(g.id * 3 + (st.t | 0)); pointAtArc(L.lut, r(), _P);
                st.pool.spawn(_P[0], _P[1], 6 * (r() - 0.5), -12, 450, 1.2, r() > 0.5 ? P_GOLD : P_TEAL, -4, 0.97); }
        }
    },
    "capsule-link"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#07081a", 0.9]], g.scale, false, st.hover ? 1.2 : 1);
        if (!g.lod) { _offsetStroke(ctx, g, 0, -0.9, 1.6, "#ff4d6a", 1); _offsetStroke(ctx, g, 0, 0.9, 1.6, "#eceaf8", 1);
            pointAtArc(L.lut, 0.5, _P);
            ctx.fillStyle = "#1e1f47"; ctx.beginPath(); ctx.arc(_P[0], _P[1], 3.6, 0, TAU); ctx.fill();
            ctx.strokeStyle = "#eceaf8"; ctx.lineWidth = 1; ctx.stroke(); }
        else strokeBeam(ctx, g.trace, [[2, "#ff4d6a", 1]], g.scale);
        if (st.anim) {
            const u = ease.inOut((st.t % 850) / 850); pointAtArc(L.lut, u, _P);
            ctx.fillStyle = "#ff4d6a"; ctx.beginPath(); ctx.arc(_P[0], _P[1], 4.5, Math.PI, TAU); ctx.fill();
            ctx.fillStyle = "#eceaf8"; ctx.beginPath(); ctx.arc(_P[0], _P[1], 4.5, 0, Math.PI); ctx.fill();
            ctx.strokeStyle = "#07081a"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(_P[0] - 4.5, _P[1]); ctx.lineTo(_P[0] + 4.5, _P[1]); ctx.stroke();
            if (u > 0.9) { pointAtArc(L.lut, 1, _P); for (let k = 0; k < 4; k++)
                _star4(ctx, _P[0] + Math.cos(k * 1.57 + 0.6) * 9, _P[1] + Math.sin(k * 1.57 + 0.6) * 9, 2.5, "#f3d288"); }
        }
    },
    "airlock-conduit"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#292838", 1], [1.6, st.color, 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (g.lod) return;
        ctx.strokeStyle = "#3d3c55"; ctx.lineWidth = 1; ctx.lineCap = "butt"; ctx.beginPath();
        _along(L, 9, (u, x, y, tx, ty) => { ctx.moveTo(x - ty * 3, y + tx * 3); ctx.lineTo(x + ty * 3, y - tx * 3); });
        ctx.stroke(); ctx.lineCap = "round";
        const on = st.anim ? ((stepOnTwos(st.t, 8) / 125) | 0) : -1;
        const npip = Math.max(1, Math.floor(L.total / 36));
        _along(L, 36, (u, x, y, tx, ty, i) => {
            const lit = on >= 0 && i === on % npip;
            const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * (lit ? 1 : 0.45);
            ctx.fillStyle = lit ? "#eceaf8" : "#7fd4f2"; ctx.beginPath(); ctx.ellipse(x, y, 3, 1.6, Math.atan2(ty, tx), 0, TAU); ctx.fill();
            ctx.globalAlpha = a0;
        }, 18);
    },
    "plasma-grapnel"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[6, "#76dccb", 0.14], [2.4, "#76dccb", 1]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (g.lod) return;
        const front = st.anim ? ease.out((st.t % 700) / 700) : -1;
        ctx.strokeStyle = "#ff3b9a"; ctx.lineWidth = 1.3;
        _along(L, 30, (u, x, y, tx, ty) => {
            const k = front >= 0 ? Math.max(0, 1 - Math.abs(u - front) * 8) : 0;
            ctx.beginPath(); ctx.ellipse(x, y, 1.6 + k, 4 + 3 * k, Math.atan2(ty, tx), 0, TAU); ctx.stroke();
        }, 15);
        if (st.anim && _spawnStep(g, st)) { pointAtArc(L.lut, front, _P);
            _sparks(st, _P[0], _P[1], 0, -1, 2, P_TEAL, Math.PI, 40, 260, 0, g.id * 11 + (st.t | 0)); }
    },
    "ember-chain"(ctx, g, st) {
        const L = g.lut();
        if (g.lod) { strokeBeam(ctx, g.trace, [[3, "#48475c", 1]], g.scale); return; }
        const front = st.anim ? (st.t % 750) / 750 : -1;
        const links = (pred) => { ctx.beginPath();
            _along(L, 6, (u, x, y, tx, ty, i) => { if (!pred(u)) return;
                const ang = Math.atan2(ty, tx);
                ctx.moveTo(x + Math.cos(ang) * 3.5, y + Math.sin(ang) * 3.5);
                ctx.ellipse(x, y, 3.5, i & 1 ? 1 : 1.8, ang, 0, TAU); }); };
        ctx.strokeStyle = "#48475c"; ctx.lineWidth = 1.8; links(() => true); ctx.stroke();
        ctx.strokeStyle = "#ff4d6a"; ctx.lineWidth = 0.7; ctx.stroke();
        if (st.anim) {
            ctx.strokeStyle = "#f3d288"; ctx.lineWidth = 1.4; links((u) => u < front && u > front - 0.12); ctx.stroke();
            if (_spawnStep(g, st)) { pointAtArc(L.lut, front, _P);
                _sparks(st, _P[0], _P[1], 0, -1, 2, P_EMBER, 0.9, 45, 320, 60, g.id * 19 + (st.t | 0)); }
        }
    },

    // ── Family 6: retro vector ──────────────────────────────────────────────────────────────
    "pellet-runner"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[4.5, "#1e1f47", 1]], g.scale, false, st.hover ? 1.2 : 1);
        if (g.lod) return;
        _offsetStroke(ctx, g, 0, -2.6, 1, "#7ba3f8", 1); _offsetStroke(ctx, g, 0, 2.6, 1, "#7ba3f8", 1);
        const u = st.anim ? (st.t % 1100) / 1100 : -1;
        ctx.fillStyle = "#f3d288"; ctx.beginPath();
        _along(L, 16, (uu, x, y) => { if (u >= 0 && uu < u && uu > u - 0.45) return;   // eaten, respawn behind
            ctx.moveTo(x + 1.4, y); ctx.arc(x, y, 1.4, 0, TAU); });
        ctx.fill();
        if (st.anim) {
            pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            const mouth = 0.15 + 0.55 * Math.abs(Math.sin(stepOnTwos(st.t, 15) / 1000 * 15 * Math.PI / 2)), ang = Math.atan2(_T[1], _T[0]);
            ctx.fillStyle = "#f3d288"; ctx.beginPath(); ctx.moveTo(_P[0], _P[1]);
            ctx.arc(_P[0], _P[1], 5, ang + mouth, ang + TAU - mouth); ctx.closePath(); ctx.fill();
        }
    },
    "vector-swarm"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[5, "#48d97a", 0.14], [2, "#48d97a", 0.75]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim && !g.lod) {
            const step = (stepOnTwos(st.t, 8) / 125) | 0;
            ctx.fillStyle = "#8ee09d";
            for (let k = 0; k < 3; k++) {
                const u = ((step * 0.02) + k / 3) % 1; pointAtArc(L.lut, u, _P);
                _drone(ctx, _P[0], _P[1] - 6, step & 1);
                if ((step + k) % 3 === 0) { ctx.fillRect(_P[0] - 0.5, _P[1] - 1, 1, 4); }
            }
        }
    },
    "starfighter-lane"(ctx, g, st) {
        const L = g.lut();
        strokeBeam(ctx, g.trace, [[4, "#7ba3f8", 0.12], [1.8, "#b494ff", 0.6]], g.scale, g.lod, st.hover ? 1.2 : 1);
        if (st.anim) {
            const u = ease.inOut((st.t % 800) / 800);
            const h = 8 / Math.max(8, L.total);
            for (const k of [0.08, 0.16]) {
                const ub = Math.min(1, u + k + 0.1 * ((st.t % 800) / 800));
                strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, ub - h, ub, 2), [[1.4, "#7fd4f2", 1]], g.scale);
            }
            pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            _chevronShip(ctx, _P[0], _P[1], _T[0], _T[1]);
        }
    },
};

// ── look helpers (Families 2-6) ───────────────────────────────────────────────────────────
const HEX = "0123456789ABCDEF";
/** Visit points every `spacing` graph units along the wire: fn(u, x, y, tx, ty, i). Capped at 400. */
function _along(L, spacing, fn, start = spacing / 2) {
    const tot = L.total; if (!(tot > 0)) return 0;
    let i = 0;
    for (let s = start; s < tot && i < 400; s += spacing, i++) {
        const u = s / tot; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
        fn(u, _P[0], _P[1], _T[0], _T[1], i);
    }
    return i;
}
/** The wire stroked once, translated by (dx, dy) - chromatic edges, rails, ribbons. */
function _offsetStroke(ctx, g, dx, dy, w, col, al) {
    ctx.save(); ctx.translate(dx, dy); strokeBeam(ctx, g.trace, [[w, col, al]], g.scale); ctx.restore();
}
/** a->b linear gradient, cached on the link's persistent g.mem (rebuilt only when an end moves). */
function _grad(ctx, g, key, stops) {
    const mem = g.mem || (g.mem = {});
    const k = key + "|" + g.a[0] + "," + g.a[1] + "," + g.b[0] + "," + g.b[1];
    const hit = mem.grad;
    if (hit && hit.k === k) return hit.v;
    const v = ctx.createLinearGradient(g.a[0], g.a[1], g.b[0], g.b[1]);
    for (const [o, c] of stops) v.addColorStop(o, c);
    mem.grad = { k, v };
    return v;
}
function _star4(ctx, x, y, s, col = "#ffffff") {
    ctx.fillStyle = col; ctx.beginPath();
    ctx.moveTo(x, y - s); ctx.lineTo(x + s * 0.28, y - s * 0.28); ctx.lineTo(x + s, y); ctx.lineTo(x + s * 0.28, y + s * 0.28);
    ctx.lineTo(x, y + s); ctx.lineTo(x - s * 0.28, y + s * 0.28); ctx.lineTo(x - s, y); ctx.lineTo(x - s * 0.28, y - s * 0.28);
    ctx.closePath(); ctx.fill();
}
function _disc(ctx, x, y, col) {
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(x, y, 5, 0, TAU); ctx.stroke();
    ctx.fillStyle = "#07081a"; ctx.beginPath(); ctx.arc(x, y, 3.4, 0, TAU); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(x, y, 1.2, 0, TAU); ctx.fill();
}
function _portal(ctx, x, y, col, k) {
    strokeBeam(ctx, (c) => c.ellipse(x, y, 3.5 * k, 6 * k, 0, 0, TAU), [[4, col, 0.25], [1.6, col, 1]], 1);
}
/** Piecewise ECG trace: q in 0..1 -> deflection (-0.3..1). P wave, QRS spike, T wave. */
function _ecg(q) {
    if (q < 0.18) return 0.12 * Math.sin(q / 0.18 * Math.PI);
    if (q < 0.3) return 0;
    if (q < 0.34) return -0.25 * (q - 0.3) / 0.04;
    if (q < 0.4) return lerp(-0.25, 1, (q - 0.34) / 0.06);
    if (q < 0.46) return lerp(1, -0.3, (q - 0.4) / 0.06);
    if (q < 0.5) return lerp(-0.3, 0, (q - 0.46) / 0.04);
    if (q < 0.62) return 0;
    if (q < 0.85) return 0.22 * Math.sin((q - 0.62) / 0.23 * Math.PI);
    return 0;
}
/** 5x4 procedural vector drone, 2 animation frames (generic, not any game's sprite). */
function _drone(ctx, x, y, f) {
    const rows = f ? ["01110", "11111", "10101", "01010"] : ["01110", "11111", "10101", "10001"];
    for (let r = 0; r < 4; r++) for (let c = 0; c < 5; c++) if (rows[r][c] === "1") ctx.fillRect(x - 2.5 + c, y - 2 + r, 1, 1);
}
function _chevronShip(ctx, x, y, tx, ty) {
    const nx = -ty, ny = tx;
    ctx.fillStyle = "#eceaf8"; ctx.beginPath();
    ctx.moveTo(x + tx * 4, y + ty * 4); ctx.lineTo(x - tx * 3 + nx * 3.5, y - ty * 3 + ny * 3.5);
    ctx.lineTo(x - tx * 1.5, y - ty * 1.5); ctx.lineTo(x - tx * 3 - nx * 3.5, y - ty * 3 - ny * 3.5); ctx.closePath(); ctx.fill();
    ctx.fillStyle = "#ff4d6a"; ctx.beginPath(); ctx.arc(x - tx * 2, y - ty * 2, 1, 0, TAU); ctx.fill();
}

// ── baked sprites (halftone) - injected canvas factory; without one, draws directly ───────────
let _sprites = null;
/** makeCanvas(w, h) -> canvas. Called once by the glue with an OffscreenCanvas / <canvas> maker. */
export function setSpriteFactory(makeCanvas) { _sprites = makeCanvas ? createSpriteCache(makeCanvas, 48) : null; }
function _halftoneStamp(ctx, x, y, radius, cell, color, alpha) {
    if (!_sprites) return halftone(ctx, x, y, radius, cell, color, alpha);
    const S = 3, size = Math.ceil(radius * 2 * S) + 2;               // baked at 3x for crisp zoom-in
    const key = "ht|" + radius + "|" + cell + "|" + color;
    const spr = _sprites.get(key, size, size, (c) => halftone(c, size / 2, size / 2, radius * S, cell * S, color, 1));
    if (!spr) return halftone(ctx, x, y, radius, cell, color, alpha);
    const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * alpha;
    ctx.drawImage(spr, x - size / (2 * S), y - size / (2 * S), size / S, size / S);
    ctx.globalAlpha = a0;
    return 1;
}

// ── LITE pass: canvas moving (pan / drag / resize) or zoomed out below 0.45 ───────────────────
// ONE stroke per wire in the look's signature colour - no glow passes, halftones, sprites or
// particles. The glue batches every wire of the same [colour, width] into one Path2D and strokes
// it once per frame (drag perf, L9.424). null colour = the link-type colour; "pack" = pack accent.
export const LITE = Object.freeze({
    "lone-wolf": ["#a855f7", 2.4], "lone-wolf-crimson": ["#e11d48", 2.4],
    "nightcall-clean": [null, 2.4], "nightcall-pack": ["pack", 2.4],
    "plasma-blade": [null, 3], "crimson-neon": ["#ff1e38", 3], "arc-discharge": ["#7fd4f2", 2],
    "chi-beam": ["#b494ff", 3], "proton-stream": ["#f1aa7b", 3], "hardlight-bridge": ["#7fd4f2", 2.6],
    "hadou-surge": ["#7fd4f2", 3], "buster-charge": ["#7fd4f2", 2.4], "hellfire-argent": ["#ff1e38", 3],
    "starfall-comet": ["#7fd4f2", 2], "warp-streaks": ["#eceaf8", 1.6], "mach-ring": ["#7ba3f8", 3],
    "signal-packet": [null, 2.2], "prism-flow": ["#ff3b9a", 2.8], "chromatic-split": ["#76dccb", 2],
    "starlight-ribbon": ["#b494ff", 3.5], "type-gradient": [null, 2.6],
    "comic-webline": ["#eceaf8", 2.4], "bio-helix": [null, 2], "ember-stream": ["#f1aa7b", 3],
    "borealis-veil": ["#8ee09d", 2.2], "cardio-ecgsignal": ["#ff4d6a", 2], "abyssal-tendril": ["#ff1e38", 2],
    "elemental-braid": [null, 2.2], "amber-fossil": ["#f3d288", 2.6], "grace-filament": ["#f3d288", 1.8],
    "velvet-ribbon": ["#ff3b9a", 3.5], "cipher-rain": ["#48d97a", 2], "light-cycle": ["#7fd4f2", 3],
    "aperture-wormhole": ["#f1aa7b", 2.8], "blueprint-dash": [null, 1.8], "noir-ballistic": ["#ff1e38", 2],
    "vice-synthwave": ["#ff3b9a", 3.5], "voxel-bridge": ["#2e2c61", 4], "polyomino-rail": ["#b494ff", 4],
    "relic-gold": ["#f3d288", 3], "capsule-link": ["#ff4d6a", 2.6], "airlock-conduit": ["#7fd4f2", 2.4],
    "plasma-grapnel": ["#76dccb", 2.4], "ember-chain": ["#48475c", 3], "pellet-runner": ["#7ba3f8", 3],
    "vector-swarm": ["#48d97a", 2], "starfighter-lane": ["#b494ff", 2],
});
/** -> [colour, width in graph units] of the LITE pass for style id. */
export function liteSpec(id, st, scale = 1) {
    const v = LITE[id] || [null, 2.4];
    const col = v[0] === "pack" ? (st.pack || st.color) : (v[0] || st.color);
    return [col, v[1] * beamScale(v[1], scale)];
}
/** Unbatched LITE pass (tests / no Path2D): exactly one stroke. */
export function drawLite(ctx, id, g, st) {
    const [col, w] = liteSpec(id, st, g.scale);
    strokeBeam(ctx, g.trace, [[w, col, 1]], 1);
}

/** Selected wire: a crisp white specular thread on top of any look. */
export function drawSelectedThread(ctx, g) {
    strokeBeam(ctx, g.trace, [[1, "#ffffff", 0.85]], g.scale);
}
/** Hover / selected affordance at the wire centre (the clickable link marker position). */
export function drawCentreMarker(ctx, x, y, col) {
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 4, 0, TAU); ctx.fill();
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#07081a"; ctx.stroke();
}

// ── completion FX ─────────────────────────────────────────────────────────────────────────
// FX are drawn ABOVE the nodes (front canvas) and sized to read at 100% zoom on a small graph:
// cores 2.5-4 px, glows 10-16 px, heads 6+ px, every bright shape on an ink underlay.
/** signal-sweep: frame = [{g, color, level}] ; luminous wavefront comet + beam tail per link. */
export function drawSignalSweep(ctx, frame, tMs) {
    let drawn = 0;
    for (const f of frame) {
        const u = sweepU(tMs, f.level);
        if (u < 0) continue;
        const L = f.g.lut();
        const tail = Math.min(0.45, 90 / Math.max(90, L.total));
        strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - tail, u, 10),
            [[14, f.color, 0.2], [6, f.color, 0.75], [2.6, "#ffffff", 1]], 1);
        pointAtArc(L.lut, u, _P);
        glowDot(ctx, _P[0], _P[1], 6, f.color);
        drawn++;
    }
    return drawn;
}

/** Procedural masked acrobat (no logos, no likeness): ink body + crimson rim light.
 *  (x,y) = hands (on the web line); up = unit vector toward the anchor; crouch 0..1. */
export function drawAcrobat(ctx, x, y, upx, upy, crouch, s = 1) {
    const ang = Math.atan2(upx, -upy);
    ctx.save();
    ctx.translate(x, y); ctx.rotate(ang); ctx.scale(s, s);
    const knee = lerp(4, 1.5, crouch), foot = lerp(15, 9, crouch);
    const limbs = (c) => {
        c.moveTo(0, 0); c.lineTo(-1.5, 6);                          // reaching arm (hands at origin)
        c.moveTo(-1.5, 6); c.lineTo(-1, 13);                         // torso
        c.moveTo(-1, 13); c.lineTo(-4, 13 + knee + 2); c.lineTo(-2 - crouch * 4, 13 + foot);   // leg 1
        c.moveTo(-1, 13); c.lineTo(3, 13 + knee); c.lineTo(5 - crouch * 2, 13 + foot - 2);     // leg 2
        c.moveTo(-1.5, 7); c.lineTo(4, 8 + crouch * 3);              // free arm
    };
    // rim light first, offset toward the key light, then the ink body on top
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.strokeStyle = "#ff1e38"; ctx.lineWidth = 3.6;
    ctx.save(); ctx.translate(0.9, -0.6); ctx.beginPath(); limbs(ctx); ctx.stroke();
    ctx.beginPath(); ctx.arc(-1.5, 3.2, 3.1, 0, TAU); ctx.fillStyle = "#ff1e38"; ctx.fill(); ctx.restore();
    ctx.strokeStyle = "#07081a"; ctx.lineWidth = 3;
    ctx.beginPath(); limbs(ctx); ctx.stroke();
    ctx.fillStyle = "#07081a"; ctx.beginPath(); ctx.arc(-1.5, 3.2, 2.8, 0, TAU); ctx.fill();
    // generic mask lenses
    ctx.fillStyle = "#eceaf8";
    ctx.beginPath(); ctx.ellipse(-2.6, 3, 0.9, 0.5, -0.4, 0, TAU); ctx.ellipse(-0.4, 3, 0.9, 0.5, 0.4, 0, TAU); ctx.fill();
    ctx.restore();
}

function _swingAnchor(a, b) {
    const dx = b[0] - a[0];
    return [a[0] + dx * 0.55, Math.min(a[1], b[1]) - Math.max(110, Math.abs(dx) * 0.45)];
}
/** Position on the pendulum from a to b around the anchor, p in 0..1. */
export function swingPoint(a, b, anchor, p) {
    const ra = Math.hypot(a[0] - anchor[0], a[1] - anchor[1]), rb = Math.hypot(b[0] - anchor[0], b[1] - anchor[1]);
    const ta = Math.atan2(a[1] - anchor[1], a[0] - anchor[0]), tb = Math.atan2(b[1] - anchor[1], b[0] - anchor[0]);
    const th = lerp(ta, tb, p), r = lerp(ra, rb, p) + Math.sin(Math.PI * p) * 34;   // dips under the chord
    return [anchor[0] + Math.cos(th) * r, anchor[1] + Math.sin(th) * r];
}
/** Bold comic web line: ink underlay, red/cyan misregistration, white silk core. */
function _webLine(ctx, x0, y0, x1, y1, al = 1) {
    const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * al;
    ctx.lineCap = "round";
    ctx.strokeStyle = "#07081a"; ctx.lineWidth = 6;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    drawChromatic(ctx, (c, dx, dy, col, k) => {
        const b0 = c.globalAlpha; c.globalAlpha = b0 * k; c.strokeStyle = col; c.lineWidth = k < 1 ? 2.2 : 2.8;
        c.beginPath(); c.moveTo(x0 + dx, y0 + dy); c.lineTo(x1 + dx, y1 + dy); c.stroke(); c.globalAlpha = b0;
    }, 2.5);
    ctx.globalAlpha = a0;
}
/** Web splat where the line sticks: ink spokes + a halftone disc. */
function _splat(ctx, x, y, k = 1) {
    ctx.strokeStyle = "#eceaf8"; ctx.lineWidth = 1.6; ctx.beginPath();
    for (let i = 0; i < 8; i++) { const a = i / 8 * TAU + 0.2, r = (7 + (i & 1) * 5) * k;
        ctx.moveTo(x, y); ctx.lineTo(x + Math.cos(a) * r, y + Math.sin(a) * r); }
    ctx.stroke();
    halftone(ctx, x, y, 9 * k, 3, "#eceaf8", 0.8);
}
/** Comic impact frame: red starburst with ink outline, halftone shock, radial speed lines. */
function _impact(ctx, x, y, p) {
    const k = ease.out(clamp(p, 0, 1)), s = ease.backOut(clamp(p * 1.6, 0, 1));
    halftone(ctx, x, y, 14 + 40 * k, 4.5, "#ff1e38", 0.9 * (1 - 0.55 * k));
    const a0 = ctx.globalAlpha;
    ctx.beginPath();
    for (let j = 0; j < 20; j++) {
        const ang = j / 20 * TAU + 0.15, rr = (j & 1 ? 12 : 28 + 6 * ((j * 7) % 3)) * (0.35 + 0.65 * s);
        const px = x + Math.cos(ang) * rr, py = y + Math.sin(ang) * rr;
        if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.globalAlpha = a0 * (1 - 0.5 * k); ctx.fillStyle = "#ff1e38"; ctx.fill();
    ctx.strokeStyle = "#07081a"; ctx.lineWidth = 3; ctx.stroke();
    ctx.globalAlpha = a0;
    halftone(ctx, x + 3, y - 3, 8 + 14 * k, 3, "#f3d288", 0.85 * (1 - k));
    const r1 = 30 + k * 26, r2 = r1 + 26 * (1 - k) + 6;
    ctx.lineWidth = 3.2; ctx.strokeStyle = "#07081a";
    ctx.beginPath();
    for (let i = 0; i < 12; i++) { const a = i / 12 * TAU + 0.3;
        ctx.moveTo(x + Math.cos(a) * r1, y + Math.sin(a) * r1); ctx.lineTo(x + Math.cos(a) * r2, y + Math.sin(a) * r2); }
    ctx.stroke();
    ctx.lineWidth = 1.6; ctx.strokeStyle = "#eceaf8"; ctx.stroke();
}
/** Comic motion lines trailing the acrobat (ink + paper white). */
function _motionLines(ctx, a, b, anchor, p, s) {
    const q = Math.max(0, p - 0.08), P0 = swingPoint(a, b, anchor, q), P1 = swingPoint(a, b, anchor, p);
    let tx = P1[0] - P0[0], ty = P1[1] - P0[1]; const l = Math.hypot(tx, ty) || 1; tx /= l; ty /= l;
    const nx = -ty, ny = tx;
    for (const [col, w] of [["#07081a", 3.2], ["#eceaf8", 1.4]]) {
        ctx.strokeStyle = col; ctx.lineWidth = w; ctx.beginPath();
        for (let i = -2; i <= 2; i++) {
            const ox = P1[0] + nx * i * 6 * s - tx * 10 * s, oy = P1[1] + ny * i * 6 * s - ty * 10 * s;
            const len = (26 - Math.abs(i) * 6) * s;
            ctx.moveTo(ox, oy); ctx.lineTo(ox - tx * len, oy - ty * len);
        }
        ctx.stroke();
    }
}
/** web-swing: route = [{a,b}] (left to right, from webSwingRoute) ; tMs since start.
 *  Building to building: the web lines of hops already swung stay as a fading trail. */
export function drawWebSwing(ctx, route, tMs, scale = 1) {
    const f = webSwingFrame(tMs, route.length);
    if (f.phase === "done" || !route.length) return f;
    const s = clamp(3.2 / Math.max(0.2, scale), 2.6, 7);            // a 45-60 px figure at 100 % zoom
    for (let h = 0; h < f.hop; h++) {                                // the trail of earlier swings
        const r = route[h], an = _swingAnchor(r.a, r.b);
        _webLine(ctx, an[0], an[1], r.b[0], r.b[1], 0.3);
        _splat(ctx, an[0], an[1], 0.7);
    }
    const hop = route[f.hop], a = hop.a, b = hop.b, anchor = _swingAnchor(a, b);
    if (f.phase === "anticipation") {
        const k = ease.out(f.p);
        const ex = lerp(a[0], anchor[0], k), ey = lerp(a[1], anchor[1], k);
        _webLine(ctx, a[0], a[1], ex, ey);
        if (k > 0.85) _splat(ctx, anchor[0], anchor[1], 1);
        drawAcrobat(ctx, a[0], a[1], anchor[0] - a[0], anchor[1] - a[1], 1, s);
    } else if (f.phase === "swing") {
        const p = ease.inOut(f.p);
        for (let k = 3; k >= 1; k--) {                               // halftone smear frames
            const q = p - k * 0.1; if (q <= 0) continue;
            const gp = swingPoint(a, b, anchor, q);
            halftone(ctx, gp[0], gp[1] + 8 * s, 9 * s, 4, "#ff1e38", 0.55 - k * 0.12);
        }
        const pos = swingPoint(a, b, anchor, p);
        _splat(ctx, anchor[0], anchor[1], 1);
        _webLine(ctx, anchor[0], anchor[1], pos[0], pos[1]);
        _motionLines(ctx, a, b, anchor, p, s / 2.6);
        drawAcrobat(ctx, pos[0], pos[1], anchor[0] - pos[0], anchor[1] - pos[1], 1 - Math.sin(Math.PI * p), s);
    } else {
        _impact(ctx, b[0], b[1], f.p);
        drawAcrobat(ctx, b[0], b[1] - 4, 0.25, -1, lerp(0.6, 0, ease.backOut(clamp(f.p, 0, 1))), s);
    }
    return f;
}

// ── wave-2 completion FX: pure timelines over the executed path ─────────────────────────────
// Every FX is a function of (info, tMs) only - particles are ANALYTIC (seeded launch + closed-form
// ballistics), so render(fx, t) draws exactly the same frame every time (capture hook, tests).
// info = fxInfo(links): { links: [{id, originId, targetId, a, b, color, g, level}], maxLevel, sinks, route, chain }

/** Choreography data for one run. links need {id, originId, targetId, a, b, color, g}. */
export function fxInfo(links) {
    const L = links.filter((l) => l && l.a && l.b && l.g);
    const lv = topoLevels(L);
    let maxLevel = 0;
    for (const l of L) { l.level = lv.get(l.originId) ?? 0; if (l.level > maxLevel) maxLevel = l.level; }
    const outgoing = new Set(L.map((l) => l.originId));
    const sinks = L.filter((l) => !outgoing.has(l.targetId));
    // critical path: walk back from the deepest sink through the deepest incoming link
    const chain = [];
    let cur = sinks.slice().sort((p, q) => (lv.get(q.targetId) - lv.get(p.targetId)) || (p.id - q.id))[0] || null;
    const seen = new Set();
    while (cur && !seen.has(cur.id) && chain.length < 32) {
        chain.unshift(cur); seen.add(cur.id);
        const into = L.filter((l) => l.targetId === cur.originId && !seen.has(l.id));
        into.sort((p, q) => (q.level - p.level) || (p.id - q.id));
        cur = into[0] || null;
    }
    return { links: L, maxLevel, sinks, route: webSwingRoute(L), chain };
}

/** n seeded sparks launched at tau=0 from (x,y); drawn at tau (ms). Closed form, no state. */
function _burst(ctx, x, y, n, seed, tau, life, speed, col, gravity = 0, dir = null, spread = Math.PI) {
    if (tau < 0 || tau > life) return 0;
    const r = prng(seed), s = tau / 1000, k = 1 - tau / life;
    const a0 = ctx.globalAlpha; ctx.fillStyle = col; ctx.globalAlpha = a0 * k; ctx.beginPath();
    for (let i = 0; i < n; i++) {
        const base = dir === null ? 0 : dir;
        const ang = base + (r() * 2 - 1) * spread, v = speed * (0.5 + 0.7 * r());
        const px = x + Math.cos(ang) * v * s, py = y + Math.sin(ang) * v * s + 0.5 * gravity * s * s;
        const rad = (1.6 + r() * 2) * (0.4 + 0.6 * k);
        ctx.moveTo(px + rad, py); ctx.arc(px, py, rad, 0, TAU);
    }
    ctx.fill(); ctx.globalAlpha = a0;
    return n;
}
function _ring(ctx, x, y, r, col, al) {
    strokeBeam(ctx, (c) => c.arc(x, y, Math.max(0.1, r), 0, TAU), [[12, col, 0.22 * al], [5, col, 0.7 * al], [2.2, "#ffffff", al]], 1);
}
const _lvStagger = (info, ms, cap = 10) => Math.min(info.maxLevel, cap) * ms;

/** plasma-clash: crimson and cyan beads leave both ends, collide at the midpoint, shock ring + sparks. */
function fxPlasmaClash(ctx, info, t) {
    let n = 0, sparkLinks = 0;
    for (const l of info.links) {
        const tau = t - Math.min(l.level, 10) * 40, L = l.g.lut();
        if (tau < 0) continue;
        if (tau < 450) {
            const q = ease.in(tau / 450) * 0.5;
            const h = 60 / Math.max(60, L.total);
            strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, q - h, q, 6), [[14, "#ff1e38", 0.22], [6, "#ff1e38", 0.8], [2.6, "#ffd9de", 1]], 1);
            strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, 1 - q, 1 - q + h, 6), [[14, "#7fd4f2", 0.22], [6, "#7fd4f2", 0.8], [2.6, "#e8fbff", 1]], 1);
            pointAtArc(L.lut, q, _P); glowDot(ctx, _P[0], _P[1], 6.5, "#ff1e38");
            pointAtArc(L.lut, 1 - q, _P); glowDot(ctx, _P[0], _P[1], 6.5, "#7fd4f2");
            n++;
        } else if (tau < 950) {
            const k = (tau - 450) / 500;
            pointAtArc(L.lut, 0.5, _P);
            if (k < 0.2) glowDot(ctx, _P[0], _P[1], 16 * (1 - k / 0.2) + 4, "#ffffff");      // 2-frame flash
            _ring(ctx, _P[0], _P[1], 6 + 52 * ease.out(k), "#ff3b9a", 1 - k);
            if (sparkLinks < 6) { sparkLinks++;                                           // <= 48 sparks total
                _burst(ctx, _P[0], _P[1], budget(8), l.id * 131, tau - 450, 500, 220, k < 0.5 ? "#fff3b0" : "#ff4d6a", 90); }
            n++;
        }
    }
    return n;
}

/** warp-jump: depth-staged light needles accelerate a->b (t^3), flash at the terminal sinks. */
function fxWarpJump(ctx, info, t) {
    let n = 0;
    for (const l of info.links) {
        const tau = t - Math.min(l.level, 10) * 50, L = l.g.lut();
        if (tau < 0 || tau > 600) continue;
        const p = tau / 600;
        for (let k = 0; k < 6; k++) {
            const pk = clamp(p * 1.25 - k * 0.05, 0, 1), u = pk * pk * pk;
            const len = (14 + 70 * pk) / Math.max(80, L.total);
            strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, u - len, u, 4), [[9, "#7fd4f2", 0.25], [3.4, "#7fd4f2", 0.7], [1.8, k & 1 ? "#ffffff" : "#eceaf8", 1]], 1);
        }
        n++;
    }
    const tEnd = _lvStagger(info, 50) + 520;
    if (t >= tEnd && t < tEnd + 330) {
        const k = clamp((t - tEnd) / 330, 0, 1);
        for (const s of info.sinks) { glowDot(ctx, s.b[0], s.b[1], 22 * (1 - k) + 4, "#7fd4f2"); _ring(ctx, s.b[0], s.b[1], 10 + 60 * ease.out(k), "#7fd4f2", 1 - k); n++; }
    }
    return n;
}

/** comic-burst: on twos, a graphic-novel starburst pops at each executed source socket (90 ms stagger). */
function fxComicBurst(ctx, info, t) {
    const ts = stepOnTwos(t, 12);
    const seen = new Set(), pts = [];
    for (const l of info.links.slice().sort((p, q) => (p.level - q.level) || (p.a[0] - q.a[0]) || (p.id - q.id))) {
        if (seen.has(l.originId)) continue; seen.add(l.originId); pts.push(l);
    }
    let n = 0;
    pts.forEach((l, i) => {
        const tau = ts - Math.min(i, 8) * 90;
        if (tau < 0 || tau > 420) return;
        const k = tau / 420, s = 2.2 * ease.backOut(clamp(k * 2.2, 0, 1)) * (1 - 0.35 * k);
        const [x, y] = l.a;
        halftone(ctx, x + 4, y + 4, 22 * s, 4.5, "#ff1e38", 0.8 * (1 - k));
        const burst = (dx, dy, col, al) => {
            const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * al; ctx.fillStyle = col; ctx.beginPath();
            for (let j = 0; j < 24; j++) {
                const ang = j / 24 * TAU + i, rr = (j & 1 ? 7 : 15 + 4 * ((j * 7) % 3)) * s;
                const px = x + dx + Math.cos(ang) * rr, py = y + dy + Math.sin(ang) * rr;
                if (j === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            }
            ctx.closePath(); ctx.fill(); ctx.globalAlpha = a0;
        };
        burst(-3, 0, "#ff1e38", 0.6); burst(3, 0, "#7fd4f2", 0.6);          // misregistration
        burst(0, 0, "#f3d288", 1 - k * 0.4);
        ctx.strokeStyle = "#07081a"; ctx.lineWidth = 3; ctx.stroke();
        ctx.fillStyle = "#ff1e38"; ctx.beginPath(); ctx.arc(x, y, 5 * s, 0, TAU); ctx.fill();
        n++;
    });
    return n;
}

/** cyber-cascade: a glyph wavefront follows execution order; hex glyphs rain below and fade (350 ms). */
function fxCyberCascade(ctx, info, t) {
    const ts = stepOnTwos(t, 15);
    ctx.font = "bold 14px monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    let n = 0;
    for (const l of info.links) {
        const tau = ts - Math.min(l.level, 10) * 70, L = l.g.lut();
        if (tau < 0 || tau > 750) continue;
        const front = ease.inOut(clamp(tau / 400, 0, 1));
        const cols = Math.max(4, Math.min(16, Math.floor(L.total / 16)));
        for (let c = 0; c < cols; c++) {
            const u = (c + 0.5) / cols; if (u > front) continue;
            const passed = tau - (u / Math.max(0.01, front)) * Math.min(tau, 400);
            const age = clamp(passed / 350, 0, 1); if (age >= 1) continue;
            pointAtArc(L.lut, u, _P);
            for (let j = 0; j < 3; j++) {
                const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * (1 - age) * (1 - j * 0.3);
                ctx.fillStyle = j ? "#48d97a" : (age < 0.3 ? "#e8fbff" : "#7fd4f2");
                ctx.fillText(HEX[(l.id * 7 + c * 3 + j + ((ts / 66.7) | 0)) & 15], _P[0], _P[1] + 10 + age * 40 - j * 14);
                ctx.globalAlpha = a0;
            }
        }
        strokeBeam(ctx, (cx) => traceArcSegment(cx, L.lut, 0, front, 12), [[10, "#48d97a", 0.2], [3, "#48d97a", 0.85]], 1);
        pointAtArc(L.lut, front, _P); glowDot(ctx, _P[0], _P[1], 6, "#48d97a", "#e8fbff");
        n++;
    }
    return n;
}

/** ember-flare: a molten ignition wave a->b; embers lift with buoyancy + curl; flare at the sinks. */
function fxEmberFlare(ctx, info, t) {
    let n = 0, emberLinks = 0;
    const per = budget(6);
    for (const l of info.links) {
        const tau = t - Math.min(l.level, 10) * 60, L = l.g.lut();
        if (tau < 0 || tau > 900) continue;
        const u = ease.out(clamp(tau / 500, 0, 1));
        if (tau < 560) strokeBeam(ctx, (c) => traceArcSegment(c, L.lut, Math.max(0, u - 0.35), u, 8),
            [[16, "#ff1e38", 0.24], [6, "#f1aa7b", 0.9], [2.6, "#fff3b0", 1]], 1);
        if (emberLinks < Math.ceil(60 / per)) {
            emberLinks++;
            const r = prng(l.id * 977);
            for (let i = 0; i < per; i++) {
                const uu = r(), born = uu * 500, age = tau - born; if (age < 0 || age > 400) continue;
                pointAtArc(L.lut, uu, _P);
                const s = age / 1000, curl = Math.sin(age / 90 + i) * 5;
                const x = _P[0] + curl * 2 + (r() - 0.5) * 40 * s, y = _P[1] - 110 * s - 40 * s * s;
                const k = 1 - age / 400;
                const a0 = ctx.globalAlpha; ctx.globalAlpha = a0 * k;
                ctx.fillStyle = k > 0.5 ? "#f3d288" : "#ff4d6a"; ctx.beginPath(); ctx.arc(x, y, 2 + 2.5 * k, 0, TAU); ctx.fill();
                ctx.globalAlpha = a0;
            }
        }
        n++;
    }
    const tEnd = _lvStagger(info, 60) + 450;
    if (t >= tEnd && t < tEnd + 450) { const k = clamp((t - tEnd) / 450, 0, 1);
        for (const s of info.sinks) { glowDot(ctx, s.b[0], s.b[1], 20 * Math.sin(Math.PI * k) + 2, "#ff4d6a", "#fff3b0"); n++; } }
    return n;
}

/** arcade-chomp: a vector pellet-eater runs the critical path on a 15 fps tick, clearing pellets. */
function fxArcadeChomp(ctx, info, t) {
    const chain = info.chain.length ? info.chain : info.links.slice(0, 1);
    if (!chain.length) return 0;
    const lens = chain.map((l) => l.g.lut().total), total = lens.reduce((p, q) => p + q, 0) || 1;
    const ts = stepOnTwos(t, 15), run = clamp(ts / 1050, 0, 1), at = run * total;
    let acc = 0, n = 0;
    if (t <= 1150) for (const l of chain) {                     // the neon maze track the runner follows
        const tr = (c) => { const L = l.g.lut(); traceArcSegment(c, L.lut, 0, 1, 16); };
        strokeBeam(ctx, tr, [[18, "#1e1f47", 0.9]], 1);
        for (const dy of [-8, 8]) { ctx.save(); ctx.translate(0, dy); strokeBeam(ctx, tr, [[6, "#7ba3f8", 0.25], [2, "#7ba3f8", 1]], 1); ctx.restore(); }
    }
    ctx.fillStyle = "#f3d288"; ctx.beginPath();
    chain.forEach((l, i) => {                                   // pellets not yet eaten
        const L = l.g.lut();
        _along(L, 22, (u, x, y) => { if (acc + u * lens[i] > at) { ctx.moveTo(x + 3.2, y); ctx.arc(x, y, 3.2, 0, TAU); n++; } });
        acc += lens[i];
    });
    ctx.fill();
    if (t > 1150) return n;
    acc = 0;
    for (let i = 0; i < chain.length; i++) {
        if (at <= acc + lens[i] || i === chain.length - 1) {
            const L = chain[i].g.lut(), u = clamp((at - acc) / Math.max(1, lens[i]), 0, 1);
            for (let k = 1; k <= 2; k++) {                        // two trailing vector rings
                pointAtArc(L.lut, Math.max(0, u - k * 30 / Math.max(30, lens[i])), _P);
                ctx.strokeStyle = k === 1 ? "#7fd4f2" : "#ff3b9a"; ctx.lineWidth = 3;
                ctx.beginPath(); ctx.arc(_P[0], _P[1], 8 - k * 1.5, 0, TAU); ctx.stroke();
            }
            pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
            const mouth = (((ts / 66.7) | 0) & 1) ? 0.08 : 0.6, ang = Math.atan2(_T[1], _T[0]);
            ctx.fillStyle = "#f3d288"; ctx.beginPath(); ctx.moveTo(_P[0], _P[1]);
            ctx.arc(_P[0], _P[1], 14, ang + mouth, ang + TAU - mouth); ctx.closePath(); ctx.fill();
            ctx.strokeStyle = "#07081a"; ctx.lineWidth = 2.4; ctx.stroke();
            n++;
            break;
        }
        acc += lens[i];
    }
    return n;
}

// ── the five riders (L9.510): one small figure runs along every wire, output to input. Our own drawings. ──
const _BUG = [["X.....X", ".X.X.X.", ".XXXXX.", "XX.X.XX", "..X.X.."], ["..X.X..", ".XXXXX.", "XX.X.XX", ".XXXXX.", "X.....X"]];
const RIDERS = {
    pacman(c, s) {                                                // a round robot with a hinged jaw
        const jaw = 0.12 + 0.5 * Math.abs(Math.sin(s * 11));
        c.fillStyle = "#188f96"; c.beginPath(); c.arc(0, 0, 11, jaw, Math.PI + jaw * 0.4); c.closePath(); c.fill();
        c.fillStyle = "#35d6c8"; c.beginPath(); c.arc(0, 0, 12, Math.PI - jaw * 0.4, TAU - jaw); c.closePath(); c.fill();
        c.strokeStyle = "#d8fffb"; c.lineWidth = 1.6; c.beginPath(); c.moveTo(-3, -11); c.lineTo(-6, -18); c.stroke();
        c.fillStyle = "#ff7a4d"; c.beginPath(); c.arc(-6, -19, 2.2, 0, TAU); c.fill(); c.fillStyle = "#07081a"; c.fillRect(0, -8, 6, 4);
    },
    coin(c, s) {
        c.scale(Math.abs(Math.cos(s * 6)) * 0.82 + 0.18, 1); c.fillStyle = "#ffcf33"; c.strokeStyle = "#b07a12"; c.lineWidth = 2.4;
        c.beginPath(); c.arc(0, 0, 11, 0, TAU); c.fill(); c.stroke(); c.beginPath(); c.moveTo(-4.5, 0.5); c.lineTo(-1, 4); c.lineTo(5, -4); c.stroke();
    },
    ring(c, s) {
        c.scale(Math.abs(Math.cos(s * 6)) * 0.9 + 0.1, 1); c.strokeStyle = "#ffd54a"; c.lineWidth = 4; c.beginPath(); c.arc(0, 0, 11, 0, TAU); c.stroke();
        c.strokeStyle = "#fff3b0"; c.lineWidth = 1.3; c.beginPath(); c.arc(0, 0, 8, 0, TAU); c.stroke();
    },
    star(c, s) {
        c.rotate(s * 3); c.fillStyle = "#ffe34a"; c.strokeStyle = "#e0a815"; c.lineWidth = 1.6; c.beginPath();
        for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + (i * Math.PI) / 5, r = i % 2 ? 6 : 13; c.lineTo(Math.cos(a) * r, Math.sin(a) * r); }
        c.closePath(); c.fill(); c.stroke();
    },
    invader(c, s) {
        c.fillStyle = "#a6e3a1"; _BUG[Math.sin(s * 9) > 0 ? 0 : 1].forEach((row, y) => { for (let x = 0; x < 7; x++) if (row[x] === "X") c.fillRect((x - 3.5) * 3, (y - 2.5) * 3, 2.7, 2.7); });
    },
};
const _rider = (id) => ({ dur: () => 1400, draw(ctx, i, t) {
    if (t < 0 || t >= 1400) return 0;
    const u = t / 1400;
    for (const l of i.links) {
        const L = l.g.lut();
        ctx.save(); ctx.fillStyle = "#fff3b0";
        for (let k = 1; k <= 3; k++) { if (u - k * 0.035 < 0) break; pointAtArc(L.lut, u - k * 0.035, _P); ctx.globalAlpha = 0.3 * (1 - k / 4); ctx.beginPath(); ctx.arc(_P[0], _P[1], 4, 0, TAU); ctx.fill(); }
        ctx.globalAlpha = 1; pointAtArc(L.lut, u, _P); tangentAtArc(L.lut, u, _T);
        ctx.translate(_P[0], _P[1]); if (_T[0] < 0 && id === "pacman") ctx.scale(-1, 1);
        RIDERS[id](ctx, t / 1000); ctx.restore();
    }
    return i.links.length;
} });

/** Registry: dur(info) -> ms ; draw(ctx, info, tMs, scale) -> items drawn (0 = nothing this frame). */
export const FX = Object.freeze({
    "signal-sweep": { dur: (i) => sweepDuration(i.maxLevel),
        draw: (ctx, i, t) => drawSignalSweep(ctx, i.links.map((l) => ({ g: l.g, color: l.color || "#b494ff", level: l.level })), t) },
    "web-swing": { dur: (i) => webSwingDuration(i.route.length),
        draw: (ctx, i, t, scale) => (drawWebSwing(ctx, i.route, t, scale).phase === "done" ? 0 : 1) },
    "plasma-clash": { dur: (i) => 950 + _lvStagger(i, 40), draw: fxPlasmaClash },
    "warp-jump": { dur: (i) => 850 + _lvStagger(i, 50), draw: fxWarpJump },
    "comic-burst": { dur: (i) => Math.max(900, 420 + Math.min(new Set(i.links.map((l) => l.originId)).size - 1, 8) * 90),
        draw: fxComicBurst },
    "cyber-cascade": { dur: (i) => 1100 + _lvStagger(i, 70), draw: fxCyberCascade },
    "ember-flare": { dur: (i) => 1000 + _lvStagger(i, 60), draw: fxEmberFlare },
    "arcade-chomp": { dur: () => 1200, draw: fxArcadeChomp },
    ...Object.fromEntries(Object.keys(RIDERS).map((id) => [id, _rider(id)])),
});
/** Back-compat: the wave-1 direct draw functions. */
export const FX_DRAW = Object.freeze({ "signal-sweep": drawSignalSweep, "web-swing": drawWebSwing });
export { SWING };
