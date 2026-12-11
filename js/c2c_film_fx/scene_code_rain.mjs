/** Code rain: three depths of our own invented signs pour down, freeze, bend round a shock ring, and lock into the title. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg, traceLine } from "./lib.mjs";

const HIT = 1340;
// Hand-made signs on a 2 x 3 grid (a fixed list: random strokes can make shapes nobody wants on screen).
const SET = ["00-20,10-13", "00-03-23", "00-20-23", "01-21,10-13,03-23", "00-02-22,20-23", "03-00-20-21-01", "00-20-03", "10-13,02-22", "00-22,20-02", "01-21,02-22",
    "00-03,11-22", "20-00-03-23", "00-20,00-03,20-23", "10-01-12,12-21,12-13", "00-01-21-20", "03-13-10-20", "00-10-13,21-13", "00-20-22-02-00", "02-00-20,10-13", "00-23", "20-02,12-13", "01-10-21,10-13",
    "00-03-13-11", "20-23-13-11", "00-20,01-21,11-13"].map((s) => s.split(",").map((l) => l.split("-").map((p) => [+p[0], +p[1]])));
const SIGNS = SET.length;
/** One strip of sign pictures per colour. */
function atlas(S, col, size) {
    return S.bake(`signs${col}${size}`, SIGNS * size, size, (c) => {
        c.strokeStyle = col; c.lineWidth = size * 0.085; c.lineCap = "square"; c.lineJoin = "miter"; c.translate((-SIGNS * size) / 2, -size / 2);
        SET.forEach((sign, i) => {
            c.beginPath(); for (const l of sign) l.forEach(([x, y], j) => { const p = [i * size + size * (0.24 + x * 0.26), size * (0.14 + y * 0.24)]; j ? c.lineTo(...p) : c.moveTo(...p); }); c.stroke();
        });
    });
}

export default {
    id: "film-code-rain", dur: 3400, hit: HIT, hold: 90,
    draw(S, t) {
        const { ctx, g } = S, hw = S.hw, after = t - HIT, frozen = t < HIT ? t : HIT + Math.max(0, after - 380) * 0.5;
        const flow = keys(frozen, [[0, 0], [500, 260, ease.in2], [HIT, 1900, ease.in2], [3400, 3300]]), zoom = keys(t, [[0, 1], [1300, 1.1], [HIT + 40, 1.2, ease.in3], [1900, 1.08], [3400, 1.14]]);
        const ring = after > 0 ? seg(after, 0, 1000, ease.out3) * 1150 : -999, dim = 1 - 0.68 * seg(t, 1500, 1900), out = 1 - seg(t, 3080, 3360);
        const bg = ctx.createRadialGradient(0, 0, 60, 0, 0, hw * 1.15); bg.addColorStop(0, "#04210f"); bg.addColorStop(1, "#010503"); ctx.fillStyle = bg; ctx.fillRect(-hw, -500, S.w, 1000);
        const shake = after >= 0 ? 10 * Math.exp(-after / 110) : 0;
        for (const [size, par, al, len, dens] of [[17, 0.4, 0.55, 20, 1], [29, 0.75, 0.95, 20, 0.92], [56, 1.5, 0.95, 12, 0.26]]) {
            const body = atlas(S, "#12c95a", size), head = atlas(S, "#e6fff0", size), q = S.k, cols = Math.ceil(S.w / size) + 4;
            S.cam({ zoom, shake }, par, () => {
                for (let i = 0; i < cols; i++) {
                    if (hash(i * 3 + size) > dens) continue;
                    const x0 = -hw - size * 2 + i * size, sp = 0.6 + hash(i + size * 2) * 0.9, span = 1000 + len * size + 500 * hash(i + 4), y = ((flow * sp * par * 1.1 + hash(i * 7 + size) * span + seg(t, 0, 500) * 300) % span) - 500, n = len + Math.floor(hash(i) * 8);
                    for (let j = 0; j < n; j++) {
                        const yy = Math.round((y - j * size) / size) * size; if (yy < -560 || yy > 560) continue;
                        let x = x0, w = yy, a = al * (1 - j / n) ** 1.3 * dim * out;
                        const d = Math.hypot(x, w) || 1, push = Math.exp(-(((d - ring) / 130) ** 2)) * 90 * (after > 0 ? Math.exp(-after / 700) : 0); x += (x / d) * push; w += (w / d) * push; a *= 1 + push / 45;
                        const k = Math.floor(hash(i * 17 + Math.round(yy / size) * 5 + Math.floor(flow / (140 + 400 * hash(i + j)))) * SIGNS), src = j === 0 ? head : body;
                        ctx.globalAlpha = clamp(a); ctx.drawImage(src, k * size * q, 0, size * q, size * q, x, w, size, size);
                        if (j < 3 && size > 17) { g.globalAlpha = clamp(a * (0.75 - j * 0.2)); g.drawImage(src, k * size * q, 0, size * q, size * q, x, w, size, size); }
                    }
                }
            });
        }
        ctx.globalAlpha = g.globalAlpha = 1;
        const sc = seg(t, 560, 1180, ease.inOut);                    // a scan line reads the field
        if (sc > 0 && sc < 1) { const y = lerp(-520, 520, sc); S.beam((c) => { c.moveTo(-hw, y); c.lineTo(hw, y); }, "#37ff8b", 3, 0.9); S.both((c) => S.puff(c, 0, y - 40, hw * 1.2, "#16d468", 0.5, 110)); }
        if (after >= 0) {
            const k = 1 - seg(after, 0, 1000); S.beam((c) => c.ellipse(0, 0, Math.max(1, ring), Math.max(1, ring * 0.86), 0, 0, TAU), "#49ff99", 7 * k + 0.6, k * 0.9);
            S.flare(0, 0, 0.8 * Math.exp(-after / 150), "#5dffab", 0.8);
        }
        S.bloom(1.15);
        if (t > 1420) title(S, t, out);
        ctx.fillStyle = "rgba(0,0,0,0.16)"; for (let y = -500; y < 500; y += 5) ctx.fillRect(-hw, y, S.w, 1.8);
        S.flash(after >= 0 ? 0.26 * Math.exp(-after / 60) : 0, "#d6ffe6"); S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** Each letter spins through signs, then locks with a short kick. */
function title(S, t, out) {
    const { ctx, g } = S, L = S.title(142, 1.7), size = 130;
    if (!L) { ctx.save(); ctx.globalAlpha = seg(t, 1500, 2000) * out; S.word(ctx, { size: 142, w: 18, col: "#eafff2" }); ctx.restore(); return; }
    ctx.save(); S.puff(ctx, 0, 0, L.w * 0.7, "#010a04", 0.85 * seg(t, 1420, 1600) * out, 190);
    const sg = atlas(S, "#12c95a", 58), q = S.k;
    L.glyphs.forEach((gl, i) => {
        const lock = 1640 + i * 92, k = seg(t, lock, lock + 200, ease.outExpo), cx = gl.x + gl.w / 2;
        if (t < lock) {
            for (let j = -2; j <= 2; j++) { const n = Math.floor(hash(i * 9 + j + Math.floor(t / 55)) * SIGNS); ctx.globalAlpha = seg(t, 1420 + i * 24, 1520 + i * 24) * (j ? 0.4 : 1) * out; ctx.drawImage(sg, n * 58 * q, 0, 58 * q, 58 * q, cx - size / 2, j * size - size / 2 + ((t * 0.9) % size) * (j ? 1 : 0.15), size, size); }
            return;
        }
        const draw = (c) => { c.beginPath(); for (const l of gl.lines) traceLine(c, l); c.stroke(); };
        ctx.save(); ctx.translate(cx, 0); ctx.scale(1, lerp(1.5, 1, k)); ctx.translate(-cx, 0); ctx.lineCap = "butt"; ctx.lineJoin = "miter";
        ctx.globalAlpha = out; ctx.strokeStyle = "rgba(0,18,8,0.9)"; ctx.lineWidth = 30; draw(ctx); ctx.strokeStyle = "#1fe074"; ctx.lineWidth = 22; draw(ctx); ctx.strokeStyle = rgba("#f0fff6", lerp(1, 0.88, k)); ctx.lineWidth = lerp(22, 14, k); draw(ctx); ctx.restore();
        g.save(); g.globalAlpha = out * lerp(1, 0.45, k); g.strokeStyle = "#1fe074"; g.lineWidth = 24; g.lineCap = "butt"; draw(g); g.restore();
    });
    ctx.restore(); S.bloom(1);
}
