/**
 * Black hole (Interstellar feel): a ring ship swings past a giant black hole; its glowing disc is bent over and under it.
 *
 * The disc is real ray maths, not a drawing: light rays are traced once through the curved space around the hole, in small
 * slices while the file loads. Each picture point then remembers which part of the disc it sees, and a frame only looks up
 * the moving disc texture there. Only numbers are kept between plays (about 2 MB); no canvas stays.
 */
import { TAU, clamp, ease, hash, keys, lerp, rng, seg } from "./lib.mjs";

const HIT = 1780;
const PITCH = 2.5, NX = 318, NY = 292, RS = 57;            // picture step in units, half width and height in steps, units per hole radius
const R0 = 2.7, R1 = 12.5, TA = 2048, TR = 160;            // disc from R0 to R1; texture size round and across

/* hits: picture index, ring (texture row), angle, brightness */
const HOLE = await trace();

async function trace() {
    const tilt = 0.078, st = Math.sin(tilt), ct = Math.cos(tilt), px = [], ring = [], ang = [], lum = [];
    let mark = performance.now();
    for (let j = 0; j < NY; j++) {
        if (performance.now() - mark > 7) { await new Promise((r) => setTimeout(r)); mark = performance.now(); }
        for (let i = 0; i < NX; i++) {
            const bx = ((i + 0.5) * PITCH) / RS, by = -((j + 0.5 - NY / 2) * PITCH) / RS, b2 = bx * bx + by * by;
            if (b2 > 190) continue;
            // camera on -z, tilted above the disc plane (plane: y = 0); ray starts at 16 radii and runs to the hole
            const z0 = -Math.sqrt(Math.max(1, 230 - b2));
            let x = bx, y = by * ct - z0 * st, z = by * st + z0 * ct;
            let vx = 0, vy = -st, vz = ct, seen = 1;
            const hx = y * vz - z * vy, hy = z * vx - x * vz, hz = x * vy - y * vx, h2 = hx * hx + hy * hy + hz * hz;
            for (let n = 0; n < 260; n++) {
                const r2 = x * x + y * y + z * z;
                if (r2 < 1.02 || (r2 > 260 && x * vx + y * vy + z * vz > 0)) break;
                const r = Math.sqrt(r2), dt = Math.max(0.035, 0.085 * (r - 0.85)), f = (-1.5 * h2) / (r2 * r2 * r);
                vx += x * f * dt; vy += y * f * dt; vz += z * f * dt;
                const ox = x, oy = y, oz = z; x += vx * dt; y += vy * dt; z += vz * dt;
                if ((oy > 0) !== (y > 0)) {
                    const k = oy / (oy - y), cx = ox + (x - ox) * k, cz = oz + (z - oz) * k, R = Math.hypot(cx, cz);
                    if (R > R0 && R < R1 && (b2 > 7.8 || (cz < 0 && vz > 0.3))) {     // the hair-thin inner ring is drawn as a line instead
                        const u = (R - R0) / (R1 - R0), glow = Math.min(1, u * 8) * (1 - u) ** 1.5 * (0.1 + 0.62 * Math.exp(-u * 4.6));
                        px.push(j * NX * 2 + i); ring.push(Math.min(TR - 1, (u * TR) | 0)); ang.push(((Math.atan2(cz, cx) / TAU + 1) * TA) | 0); lum.push(glow * seen);
                        seen *= 0.4;
                    }
                }
            }
        }
    }
    const tex = new Float32Array(TA * TR), r = rng(41);      // streaks: long thin arcs of light and dark
    tex.fill(0.62);
    for (let n = 0; n < 1500; n++) {
        const row = (r() * TR) | 0, a0 = (r() * TA) | 0, len = 60 + r() * 620, amp = (r() - 0.48) * 1.02, wide = 1 + ((r() * 4) | 0);
        for (let q = -wide; q <= wide; q++) { if (row + q < 0 || row + q >= TR) continue; for (let a = 0; a < len; a++) tex[(row + q) * TA + ((a0 + a) & (TA - 1))] += amp * Math.sin((a / len) * Math.PI) ** 2 * (1 - (q / (wide + 1)) ** 2); }
    }
    for (let a = 0; a < TA; a++) for (let n = 0; n < 2; n++) for (let q = 1, up = tex[a]; q < TR - 1; q++) { const i = q * TA + a, v = tex[i]; tex[i] = (up + 2 * v + tex[i + TA]) / 4; up = v; }   // no hard steps between rings
    return { px: Uint32Array.from(px), ring: Uint8Array.from(ring), ang: Uint16Array.from(ang), lum: Float32Array.from(lum), tex };
}
/* brightness -> colour: ember, amber, cream, white */
const RAMP = (() => {
    const o = new Uint8ClampedArray(512 * 4), st = [[0, [0, 0, 0]], [0.1, [54, 22, 9]], [0.28, [170, 84, 34]], [0.5, [250, 168, 92]], [0.72, [255, 220, 166]], [1, [255, 249, 238]]];
    for (let i = 0; i < 512; i++) { const c = keys(i / 511, st.map((s) => [...s, (k) => k])); o.set([c[0], c[1], c[2], 255], i * 4); }
    return new Uint32Array(o.buffer);                       // one number per colour: quicker to copy
})();

function disc(S, t, gain) {
    let b = S.baked.get("hole");
    if (!b) { b = document.createElement("canvas"); b.width = NX * 2; b.height = NY; S.baked.set("hole", b); b._i = b.getContext("2d").createImageData(NX * 2, NY); b._s = new Float32Array(NX * 2 * NY); b._o = new Uint32Array(b._i.data.buffer); }
    const { px, ring, ang, lum, tex } = HOLE, sum = b._s, out = b._o, turn = new Int32Array(TR);
    sum.fill(0);
    for (let q = 0; q < TR; q++) turn[q] = ((t + 4000) * 0.62 * (R0 + (q / TR) * (R1 - R0)) ** -1.5 / TAU * TA * 0.012) | 0;
    const m = TA - 1, half = TA / 2;
    for (let n = 0; n < px.length; n++) {
        const rw = ring[n], a = ang[n], o = rw * TA, p = px[n], i = p % (NX * 2), row = p - i, l = lum[n];
        sum[row + NX + i] += l * (1 - i * 0.0014) * tex[o + ((a + turn[rw]) & m)];
        sum[row + NX - 1 - i] += l * (1 + i * 0.0014) * tex[o + ((half * 3 - a + turn[rw]) & m)];   // the side that turns towards us is a little brighter
    }
    for (let n = 0; n < sum.length; n++) {
        const v = sum[n] * gain;
        out[n] = v <= 0.004 ? 0 : RAMP[Math.min(511, ((v / (v + 0.4)) * 766) | 0)];
    }
    b.getContext("2d").putImageData(b._i, 0, 0);
    return b;
}

export default {
    id: "film-black-hole", dur: 3900, hit: HIT, hold: 70,
    draw(S, t) {
        const after = t - HIT, hitK = after >= 0 ? Math.exp(-after / 380) : 0, HX = 0, HY = -62;
        const cam = { x: keys(t, [[0, -190], [HIT, 10, ease.inOut], [3900, 46, ease.out2]]), y: keys(t, [[0, 30], [HIT, 0, ease.inOut], [3900, -6]]), zoom: keys(t, [[0, 0.96], [HIT, 1.1, ease.inOut], [3900, 1.2, ease.out2]]), roll: keys(t, [[0, -0.17], [HIT, -0.09, ease.inOut], [3900, -0.07]]), shake: after >= 0 ? 10 * Math.exp(-after / 160) : 0 };
        S.ctx.fillStyle = "#020308"; S.ctx.fillRect(-S.hw, -500, S.w, 1000);
        S.cam(cam, 0.6, (c, g) => {
            stars(S, c, t, HX, HY);
            S.puff(c, HX, HY, 1050, "#4a2410", 0.5, 520);
            const b = disc(S, t, 1 + 0.9 * hitK), w = NX * 2 * PITCH, h = NY * PITCH;
            c.save(); c.fillStyle = "#000000"; c.beginPath(); c.arc(HX, HY, 2.6 * RS, 0, TAU); c.fill();
            c.globalCompositeOperation = "lighter"; c.imageSmoothingQuality = "high"; c.drawImage(b, HX - w / 2, HY - h / 2, w, h); c.restore();
            g.globalAlpha = 0.4 + 0.35 * hitK; g.drawImage(b, HX - w / 2, HY - h / 2, w, h); g.globalAlpha = 1;
            S.beam((k) => k.arc(HX, HY, 2.63 * RS, 0, TAU), "#ffcf90", 1.1 + 3 * hitK, 0.6, "#ffeccb");     // light that went round the hole
            if (after >= 0) {                                                                         // space itself rings
                const r = seg(after, 0, 1100, ease.out3);
                for (const [d, a] of [[0, 0.35], [70, 0.18]]) S.beam((k) => k.ellipse(HX, HY, 420 + r * 900 - d, 330 + r * 620 - d, 0, 0, TAU), "#ffcf96", 3 * (1 - r) + 0.5, a * (1 - r));
            }
        });
        S.cam(cam, 1.25, (c) => planet(S, c, t, HX));
        S.bloom(0.95);
        const z = keys(t, [[0, 3.1], [900, 1.62, ease.out2], [HIT, 1, ease.inOut], [2500, 0.62, ease.out2], [3900, 0.46, ease.out2]]);
        const at = keys(t, [[0, [-760, 250]], [900, [-420, 128], ease.out2], [HIT, [-165, 22], ease.inOut], [2500, [175, -40], ease.out2], [3900, [330, -92], ease.out2]]);
        S.cam(cam, 1, (c) => {
            if (after >= 0) S.flare(at[0] + 4, at[1], 0.85 * Math.exp(-after / 240), "#9fd0ff", 0.5);
            ship(S, c, at, 118 * z, t, after);
        });
        S.bloom(0.8);
        title(S, t);
        S.flash(after >= 0 ? 0.26 * Math.exp(-after / 90) : 0, "#ffe2b8");
        S.bars = 0.55 * seg(t, 0, 260, ease.out3) * clamp((S.w - 900) / 600); S.grainA = 0.035;
    },
};

/** Stars pushed outwards by the hole: near it they become short arcs round it. */
function stars(S, c, t, hx, hy) {
    const E2 = 205 * 205, drift = t * 0.052;
    c.save(); c.lineCap = "round";
    for (let i = 0; i < 420; i++) {
        const sx = ((hash(i) * 2600 + drift * (0.6 + hash(i + 3))) % 2600) - 1300 - hx, sy = (hash(i + 77) - 0.5) * 1300, be = Math.hypot(sx, sy) || 1, q = Math.sqrt(be * be + 4 * E2);
        const m = hash(i + 9) ** 3, sz = 1 + 2.6 * m;
        for (const th of i % 3 ? [(be + q) / 2] : [(be + q) / 2, (be - q) / 2]) {
            if (Math.abs(th) < 160) continue;
            if (((sx / be) * th / 560) ** 2 + ((sy / be) * th / 300) ** 2 < 1) continue;      // the disc outshines them
            const x = hx + (sx / be) * th, y = hy + (sy / be) * th, mag = Math.min(4.5, Math.abs(th / be)) * (th < 0 ? 0.5 : 1);
            c.globalAlpha = clamp((0.25 + 0.75 * m) * (th < 0 ? 0.45 : 1)); c.strokeStyle = i % 5 === 0 ? "#ffd9b0" : i % 4 === 0 ? "#a9c8ff" : "#eef3ff"; c.lineWidth = sz;
            const len = 1 + 7 * Math.max(0, mag - 1.15), tx = -sy / be, ty = sx / be; c.beginPath(); c.moveTo(x - tx * len, y - ty * len); c.quadraticCurveTo(x + (sx / be) * len * len * 0.006, y + (sy / be) * len * len * 0.006, x + tx * len, y + ty * len); c.stroke();
            if (m > 0.6) S.puff(c, x, y, 16, "#bcd2ff", 0.4);
        }
    }
    c.restore();
}

/** Dark water world at the bottom: only its edge catches the disc light. */
function planet(S, c, t, hx) {
    const R = 2300, cy = 2300 + 286, X = S.hw + 420;
    c.fillStyle = "#03060c"; c.beginPath(); c.arc(60, cy, R, 0, TAU); c.fill();
    c.save(); c.beginPath(); c.arc(60, cy, R, 0, TAU); c.clip();
    for (const [r, col, a] of [[900, "#8a4a20", 0.55], [480, "#ffb268", 0.6], [220, "#ffe6c0", 0.6]]) S.puff(c, hx + 40, 290, r, col, a, r * 0.16);
    c.strokeStyle = "#ffc88e"; for (let i = 0; i < 46; i++) { const k = hash(i + 5), y = 296 + k * k * 120, w = (40 + 180 * hash(i)) * (1 - k * 0.5), x = hx + 40 + (hash(i + 21) - 0.5) * (460 + k * 240) + Math.sin(t * 0.0012 + i) * 14; c.globalAlpha = 0.3 * (1 - k) * (0.6 + 0.4 * Math.sin(t * 0.004 + i * 2)); c.lineWidth = 1.2 + k * 2; c.beginPath(); c.moveTo(x - w / 2, y + ((x - 60) ** 2) / (2 * R)); c.lineTo(x + w / 2, y + ((x - 60) ** 2) / (2 * R)); c.stroke(); }
    c.restore();
    const gr = c.createLinearGradient(-X, 0, X, 0); gr.addColorStop(0, "rgba(70,110,170,0.2)"); gr.addColorStop(0.5, "#ffd7a2"); gr.addColorStop(1, "rgba(70,110,170,0.2)");
    for (const q of [c, S.g]) { q.strokeStyle = gr; q.lineWidth = q === c ? 2.4 : 8; q.beginPath(); q.arc(60, cy, R, -Math.PI * 0.75, -Math.PI * 0.25); q.stroke(); }
}

/* -- the ring ship: twelve modules on a wheel, hub, spokes, two landers and a winged shuttle -- */
const BOX = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], SIDES = [[0, 1, 2, 3], [5, 4, 7, 6], [4, 0, 3, 7], [1, 5, 6, 2], [4, 5, 1, 0], [3, 2, 6, 7]], NRM = [[0, 0, -1], [0, 0, 1], [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]];
const PARTS = (() => {                                       // [centre, half size, turn round the axle, kind]
    const o = [];
    for (let i = 0; i < 12; i++) {
        const a = (i / 12) * TAU, b = a + TAU / 24, big = i % 3 === 0;
        o.push({ p: [Math.cos(a), Math.sin(a), 0], h: [big ? 0.135 : 0.11, 0.2, big ? 0.2 : 0.15], a, kind: big ? 1 : 2, i });
        o.push({ p: [Math.cos(b) * 0.985, Math.sin(b) * 0.985, 0], h: [0.055, 0.075, 0.07], a: b, kind: 3, i });
    }
    for (let i = 0; i < 4; i++) { const a = (i / 4) * TAU; for (const s of [-1, 1]) o.push({ p: [Math.cos(a) * 0.55 - Math.sin(a) * 0.05 * s, Math.sin(a) * 0.55 + Math.cos(a) * 0.05 * s, 0], h: [0.37, 0.016, 0.02], a, kind: 4, i }); }
    o.push({ p: [0, 0, 0], h: [0.15, 0.15, 0.22], a: 0.4, kind: 1, i: 0 }, { p: [0, 0, 0.32], h: [0.085, 0.085, 0.12], a: 0, kind: 3, i: 0 });
    o.push({ p: [0.27, 0, -0.12], h: [0.1, 0.13, 0.1], a: 0.2, kind: 2, i: 1 }, { p: [-0.27, 0, -0.12], h: [0.1, 0.13, 0.1], a: -0.2, kind: 2, i: 4 });
    return o;
})();

function ship(S, c, [x, y], size, t, after) {
    const spin = t * 0.00105 + 0.3, ya = keys(t, [[0, 0.95], [HIT, 0.62], [3900, 0.38]]), pi = -0.5;
    const cy = Math.cos(ya), sy = Math.sin(ya), cp = Math.cos(pi), sp = Math.sin(pi), cs = Math.cos(spin), ss = Math.sin(spin);
    const rot = ([a, b, d]) => { const X = a * cs - b * ss, Y = a * ss + b * cs, X2 = X * cy + d * sy, Z = -X * sy + d * cy; return [X2, Y * cp - Z * sp, Y * sp + Z * cp]; };
    const proj = (v) => { const k = size / (1 + v[2] * 0.16); return [x + v[0] * k, y + v[1] * k]; };
    const L = (() => { const d = [-x, -74 - y, 260], n = Math.hypot(...d); return d.map((v) => v / n); })(), faces = [];
    for (const P of PARTS) {
        const ca = Math.cos(P.a), sa = Math.sin(P.a), put = (v) => [v[0] * ca - v[1] * sa, v[0] * sa + v[1] * ca, v[2]];
        const pts = BOX.map((v) => { const q = put([v[0] * P.h[0], v[1] * P.h[1], v[2] * P.h[2]]); return rot([q[0] + P.p[0], q[1] + P.p[1], q[2] + P.p[2]]); });
        for (let f = 0; f < 6; f++) { const n = rot(put(NRM[f])); if (n[2] > 0.12) continue; faces.push({ q: SIDES[f].map((i) => pts[i]), n, z: SIDES[f].reduce((s, i) => s + pts[i][2], 0) / 4, P, f }); }
    }
    faces.sort((a, b) => b.z - a.z);
    c.save(); c.lineJoin = "round";
    for (const { q, n, P, f } of faces) {
        const warm = Math.max(0, n[0] * L[0] + n[1] * L[1] + n[2] * L[2]) ** 0.8, cool = Math.max(0, -n[2] * 0.6 - n[1] * 0.35), tone = P.kind === 3 ? 0.5 : P.kind === 4 ? 0.7 : 1 - 0.16 * hash(P.i + f);
        const m = [0, 1, 2].map((i) => Math.min(255, tone * ([30, 35, 46][i] + cool * [112, 124, 146][i] + warm * [255, 196, 128][i])) | 0), s = q.map(proj);
        c.fillStyle = `rgb(${m})`; c.strokeStyle = warm > 0.3 ? "rgba(255,226,184,0.5)" : "rgba(8,11,18,0.55)"; c.lineWidth = Math.max(0.6, size * 0.004);
        c.beginPath(); s.forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p))); c.closePath(); c.fill(); c.stroke();
        if (P.kind < 3 && size > 60) {                          // plating, windows
            const e = (u, v) => { const a = [lerp(s[0][0], s[1][0], u), lerp(s[0][1], s[1][1], u)], b = [lerp(s[3][0], s[2][0], u), lerp(s[3][1], s[2][1], u)]; return [lerp(a[0], b[0], v), lerp(a[1], b[1], v)]; };
            if (size > 90) for (let w = 0; w < 7; w++) {                // odd plates, boxes and vents: every module looks built, not drawn
                const r = P.i * 31 + f * 7 + w, u = 0.06 + hash(r) * 0.7, v = 0.06 + hash(r + 50) * 0.7, du = 0.08 + hash(r + 90) * 0.16, dv = 0.06 + hash(r + 70) * 0.2, d = w % 3 ? -1 : 1, A = e(u, v), D = e(u + du, v), G = e(u + du, v + dv), K = e(u, v + dv);
                c.fillStyle = d > 0 ? "rgba(255,238,210,0.16)" : "rgba(4,7,14,0.3)"; c.beginPath(); c.moveTo(...A); c.lineTo(...D); c.lineTo(...G); c.lineTo(...K); c.fill();
                c.strokeStyle = "rgba(255,232,200,0.3)"; c.lineWidth = size * 0.0026; c.beginPath(); c.moveTo(...K); c.lineTo(...A); c.lineTo(...D); c.stroke();
            }
            { const g = c.createLinearGradient(...e(0, 0), ...e(0.9, 1)); g.addColorStop(0, "rgba(255,240,216,0.13)"); g.addColorStop(1, "rgba(2,4,10,0.42)"); c.fillStyle = g; c.beginPath(); s.forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p))); c.fill(); }
            c.strokeStyle = "rgba(6,9,15,0.5)"; c.lineWidth = size * 0.0035; c.beginPath(); for (const v of [0.18, 0.3, 0.7, 0.86]) { c.moveTo(...e(0.06, v)); c.lineTo(...e(0.94, v)); } c.moveTo(...e(0.5, 0)); c.lineTo(...e(0.5, 1)); c.stroke();
            if (f === 0 || f === 3) { c.fillStyle = P.i % 2 ? "#ffe9b8" : "#bfe0ff"; for (let w = 0; w < 3; w++) { if (hash(P.i * 7 + w + f) < 0.35) continue; const p = e(0.2 + w * 0.24, 0.5); c.fillRect(p[0], p[1] - size * 0.012, size * 0.028, size * 0.02); } }
        }
    }
    // shuttle on the nose: a flat wedge
    const W = (v) => proj(rot(v)), hull = [[0, -0.34, -0.36], [0.2, 0.14, -0.3], [0.13, 0.24, -0.3], [-0.13, 0.24, -0.3], [-0.2, 0.14, -0.3]].map(W), top = [[0, -0.28, -0.42], [0.08, 0.16, -0.42], [-0.08, 0.16, -0.42]].map(W);
    for (const [pp, col] of [[hull, "#9aa3b2"], [top, "#dfe4ea"]]) { c.fillStyle = col; c.strokeStyle = "rgba(10,14,22,0.9)"; c.lineWidth = size * 0.01; c.beginPath(); pp.forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p))); c.closePath(); c.fill(); c.stroke(); }
    c.restore();
    // main engines: light up at the beat and push the ship away
    const burn = clamp(seg(t, HIT - 260, HIT) * (after > 0 ? 0.35 + 0.65 * Math.exp(-after / 700) : 1));
    if (burn > 0.01) for (const s of [-1, 1]) { const p = W([s * 0.27, 0.16, 0]), l = size * (0.9 + 1.5 * burn); S.beam((k) => { k.moveTo(...p); k.lineTo(p[0] - l, p[1] + l * 0.36); }, "#7db8ff", size * 0.035 * burn, 0.75 * burn); S.both((k) => S.puff(k, p[0], p[1], size * 0.5, "#a9d2ff", 0.9 * burn)); }
    for (let i = 0; i < 12; i += 3) { const a = (i / 12) * TAU, p = W([Math.cos(a) * 1.15, Math.sin(a) * 1.15, 0]); S.both((k) => S.puff(k, p[0], p[1], size * 0.09, i ? "#ffffff" : "#ff5a48", 0.4 + 0.5 * (Math.sin(t * 0.009 + i) > 0.4))); }
}

/** Wide-set roman capitals; a warm edge of light crosses them. */
function title(S, t) {
    const k = seg(t, HIT + 260, HIT + 900, ease.out2), out = 1 - seg(t, 3640, 3860);
    if (k <= 0) return;
    const { ctx, g } = S, F = "400 $px 'Cormorant Garamond', Garamond, 'Book Antiqua', Palatino, 'Liberation Serif', 'Times New Roman', serif";
    ctx.save();
    const chars = [...S.text], size = 104, gap = 34; ctx.font = F.replace("$", size);
    const ws = chars.map((q) => ctx.measureText(q).width), W = ws.reduce((a, b) => a + b, 0) + gap * (chars.length - 1), fit = Math.min(1, (S.w * 0.84) / W);
    ctx.restore();
    const sw = lerp(-0.7, 0.75, seg(t, HIT + 300, 3400, ease.inOut)) * W, wide = lerp(1.35, 1, ease.out3(k));
    for (const c of [ctx, g]) {
        c.save(); c.globalAlpha = k * out * (c === g ? 0.3 : 1); c.translate(0, 326); c.scale(fit, fit); c.font = F.replace("$", size); c.textBaseline = "middle"; c.textAlign = "center";
        let col = "#8fb4e8";
        if (c === ctx) { S.puff(c, 0, 0, W * 0.7, "#020308", 0.8, 120); col = c.createLinearGradient(sw - 240, 0, sw + 240, 0); col.addColorStop(0, "#e9eef6"); col.addColorStop(0.5, "#ffc27a"); col.addColorStop(1, "#e9eef6"); }
        c.fillStyle = col; let x = -W / 2;
        chars.forEach((q, i) => { c.fillText(q, (x + ws[i] / 2) * wide, 0); x += ws[i] + gap; });
        c.restore();
    }
    S.bloom(0.7);
}
