/** Neon noir: a wet corridor of light frames, a detective of our own seen from behind, two lamps shot out, then the big one. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";

const HIT = 1380, PINK = "#ff1e7a", CYAN = "#00d4ff", SHOTS = [560, 960, HIT];

export default {
    id: "film-neon-noir", dur: 3300, hit: HIT, hold: 60,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const kick = SHOTS.reduce((a, s, i) => a + (t >= s ? (i === 2 ? 18 : 7) * Math.exp(-(t - s) / 90) : 0), 0), walk = seg(t, 0, 520, ease.out2);
        const dolly = keys(t, [[0, 0], [1300, 0.55], [3300, 1.1, ease.out2]]), cam = { x: Math.sin(t * 0.0021) * 10, y: Math.sin(t * 0.0033) * 6, zoom: keys(t, [[0, 1], [HIT + 40, 1.1, ease.in3], [2000, 1.02]]), roll: keys(t, [[0, -0.02], [1300, 0.012], [2000, 0]]), shake: kick };
        const VX = 70, VY = -40;                                     // vanishing point
        ctx.fillStyle = "#05040c"; ctx.fillRect(-hw, -500, S.w, 1000);
        S.cam(cam, 1, (c) => {
            S.puff(c, VX, VY, 420, "#5a1b6e", 0.9, 330); S.puff(c, VX, VY, 170, "#ff9ad0", 0.9, 130);
            const at = (z) => 430 / z, frame = (z) => { const k = at(z); return [VX - 2.35 * k, VY - 1.12 * k, VX + 2.35 * k, VY + 0.95 * k]; };
            for (let i = 13; i >= 0; i--) {                         // corridor, far to near
                const z = i * 0.62 + 0.62 - ((dolly * 1.4) % 1) * 0.62 + 0.25, a = frame(z + 0.62), b = frame(z), n = i + Math.floor(dolly * 1.4), L = clamp(0.95 / (0.55 + z * 0.28));
                const face = (pts, col) => { c.fillStyle = col; c.beginPath(); pts.forEach((p, j) => (j ? c.lineTo(...p) : c.moveTo(...p))); c.fill(); };
                face([[a[0], a[1]], [b[0], b[1]], [b[0], b[3]], [a[0], a[3]]], `rgb(${20 * L + 8},${12 * L + 5},${36 * L + 12})`);
                face([[a[2], a[1]], [b[2], b[1]], [b[2], b[3]], [a[2], a[3]]], `rgb(${12 * L + 6},${17 * L + 6},${38 * L + 12})`);
                face([[a[0], a[1]], [b[0], b[1]], [b[2], b[1]], [a[2], a[1]]], "#07060f");
                face([[a[0], a[3]], [b[0], b[3]], [b[2], b[3]], [a[2], a[3]]], "#0a0916");
                if (b[2] - b[0] > S.w * 2.6) continue;
                const dead = (n % 5 === 3 && t > SHOTS[0]) || (n % 5 === 1 && t > SHOTS[1]), end = 1 - seg(t, 2900 + (13 - i) * 18, 2960 + (13 - i) * 18), buzz = hash(n * 9 + Math.floor(t / 70)) > 0.94 ? 0.55 : 1;
                const col = n % 2 ? PINK : CYAN, al = (dead ? 0.06 : 0.95) * buzz * end * clamp(1.25 - z / 8.5), w = clamp(13 / z, 1.4, 15);
                S.beam((k) => { k.moveTo(b[0], b[3]); k.lineTo(b[0], b[1]); k.lineTo(b[2], b[1]); k.lineTo(b[2], b[3]); }, col, w, al, n % 2 ? "#ffe3ef" : "#e2fbff");
                c.save(); c.globalCompositeOperation = "lighter";     // wet floor holds the light
                for (const x of [b[0], b[2]]) { const lg = c.createLinearGradient(0, b[3], 0, b[3] + 300 / z); lg.addColorStop(0, rgba(col, 0.6 * al)); lg.addColorStop(1, rgba(col, 0)); c.fillStyle = lg; c.fillRect(x - w * 1.5, b[3], w * 3, 300 / z); }
                S.puff(c, (b[0] + b[2]) / 2, b[3] + 6, (b[2] - b[0]) * 0.55, col, 0.34 * al, 30 / z + 4); c.restore();
            }
            for (let i = 0; i < 18; i++) { const x = VX + (hash(i) - 0.5) * 1500, y = 260 + hash(i + 3) * 230; c.strokeStyle = `rgba(190,200,255,${0.05 + 0.1 * hash(i + 5)})`; c.lineWidth = 2; c.beginPath(); c.moveTo(x - 60, y); c.lineTo(x + 60 + 90 * hash(i), y); c.stroke(); }
            SHOTS.slice(0, 2).forEach((s, i) => { if (t >= s) { const p = i ? [470, -250] : [-420, -230]; shot(S, t - s, [72, -66], p, 0.55); S.sparks({ t0: s + 12, n: 44, x: p[0], y: p[1], speed: [80, 760], cols: ["#ffd9a0", "#fff4dc", i ? CYAN : PINK], seed: 11 + i, life: [300, 950], grav: 1500 }); } });
            for (let i = 0; i < 12; i++) S.puff(c, Math.sin(t * 0.0005 + i * 2) * 500 + (i - 6) * 130, 150 + (i % 4) * 60, 300, i % 2 ? "#3b1450" : "#0f3358", 0.34, 80);
        });
        if (after >= 0) S.cam(cam, 1, () => { shot(S, after, [88, -78], [VX + 170, VY - 96], 1); S.sparks({ t0: HIT + 10, n: 120, x: VX + 170, y: VY - 90, speed: [120, 1500], cols: ["#fff0d6", "#ffc27a", PINK, CYAN], seed: 21, life: [300, 1100], grav: 900 }); });
        S.cam(cam, 1.12, () => detective(S, t, walk, kick));
        for (let i = 0; i < 3; i++) if (t > SHOTS[i]) {              // spent brass tumbles
            const s = (t - SHOTS[i]) / 1000; if (s > 0.9) continue; ctx.save(); ctx.translate(80 + 300 * s + i * 20, -50 - 420 * s + 1500 * s * s); ctx.rotate(s * 22); ctx.fillStyle = "#ffcf7a"; ctx.fillRect(-11, -4, 22, 8); ctx.restore();
        }
        for (let i = 0; i < 90; i++) { const x = (hash(i) - 0.5) * S.w * 1.1, y = ((t * (1.1 + hash(i + 2) * 0.6) + hash(i + 4) * 1100) % 1100) - 550; ctx.strokeStyle = `rgba(200,215,255,${0.08 + 0.14 * hash(i + 6)})`; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x - 5, y + 34); ctx.stroke(); }   // leak water in the light
        S.bloom(1);
        if (t > 1520) title(S, t);
        S.flash(after >= 0 ? 0.32 * Math.exp(-after / 50) : 0, "#fff0d6"); S.bars = seg(t, 0, 260, ease.out3);
    },
};

function shot(S, s, a, b, k) {
    if (s > 420) return;
    const f = Math.exp(-s / 45), tr = Math.exp(-s / 110);
    S.beam((c) => { c.moveTo(lerp(a[0], b[0], clamp(s / 60) * 0.7), lerp(a[1], b[1], clamp(s / 60) * 0.7)); c.lineTo(...b); }, "#ffb35c", 6 * k * tr + 0.6, tr);
    S.flare(a[0], a[1], f, "#ffb35c", 0.42 * k); S.flare(b[0], b[1], Math.exp(-s / 90), "#ffd9a0", 0.42 * k);
    for (let i = 0; i < 5; i++) S.puff(S.ctx, a[0] + 20 + i * 14 + s * 0.06, a[1] - s * 0.1 - i * 10, 34 + s * 0.2, "#b9a6c8", 0.3 * (1 - s / 420), 26 + s * 0.14);
}

/** Long coat, wide-brim hat, seen from behind; pink rim on the left, cyan on the right. */
function detective(S, t, walk, kick) {
    const bob = Math.sin(t * 0.004) * 3, y = lerp(60, 0, walk) + bob, up = keys(t, [[300, 0], [520, 1, ease.out3], [1600, 1], [2000, 0, ease.inOut]]);
    const parts = (c, fill) => {
        c.fillStyle = fill; const sw = Math.sin(t * 0.0035) * 12;
        c.beginPath(); for (const s of [-1, 1]) { c.moveTo(s * 12, 300); c.lineTo(s * 70, 300); c.lineTo(s * 62, 470); c.lineTo(s * 22, 470); } c.fill();              // legs
        c.beginPath(); c.moveTo(-96, -130); c.bezierCurveTo(-118, -40, -104, 60, -122, 210); c.quadraticCurveTo(-134 - sw, 330, -148 - sw, 392); c.quadraticCurveTo(-70, 412, -10 - sw * 0.5, 384); c.lineTo(2, 300); c.lineTo(16 - sw * 0.3, 390); c.quadraticCurveTo(90, 410, 142 - sw * 0.6, 386); c.quadraticCurveTo(124, 300, 116, 210); c.bezierCurveTo(100, 60, 120, -40, 96, -130); c.quadraticCurveTo(40, -168, 0, -168); c.quadraticCurveTo(-40, -168, -96, -130); c.fill();   // coat
        c.beginPath(); c.moveTo(-44, -150); c.lineTo(-30, -196); c.lineTo(30, -196); c.lineTo(44, -150); c.fill();                                                      // collar
        c.beginPath(); c.ellipse(0, -214, 33, 40, 0, 0, TAU); c.fill(); c.beginPath(); c.ellipse(0, -232, 84, 17, -0.04, 0, TAU); c.fill();                             // head and brim
        c.beginPath(); c.moveTo(-47, -234); c.quadraticCurveTo(-46, -294, -20, -292); c.quadraticCurveTo(0, -282, 22, -294); c.quadraticCurveTo(46, -292, 47, -236); c.fill();
        const ex = lerp(128, 168, up), ey = lerp(60, -84, up) - kick, hx = lerp(134, 176, up), hy = lerp(190, -70, up) - kick * 1.8;                               // right arm comes up
        c.lineCap = "round"; c.strokeStyle = fill; c.lineWidth = 50; c.beginPath(); c.moveTo(82, -104); c.lineTo(ex * 0.92, lerp(50, -40, up)); c.stroke(); c.lineWidth = 36; c.beginPath(); c.moveTo(ex * 0.92, lerp(50, -40, up)); c.lineTo(hx, hy); c.stroke();
        c.fillStyle = fill; if (up > 0.05) { c.save(); c.translate(hx, hy); c.beginPath(); c.arc(0, -6, 23, 0, TAU); c.fill(); c.fillRect(-11, -52 * up, 22, 50 * up); c.fillRect(-15, -54 * up, 30, 13 * up); c.restore(); }
        c.lineWidth = 48; c.beginPath(); c.moveTo(-80, -102); c.quadraticCurveTo(-132, 0, -120, 120); c.stroke();
    };
    const c = S.ctx, g0 = S.g;                                    // the glow of the lamps must not shine through him
    g0.save(); g0.translate(-120, y + 40); g0.scale(0.98, 0.98); g0.globalCompositeOperation = "destination-out"; parts(g0, "#000"); g0.restore();
    c.save(); c.translate(-120, y + 40); c.scale(0.98, 0.98);
    c.globalAlpha = 0.35; c.save(); c.translate(0, 940); c.scale(1, -1); parts(c, "#04030a"); c.restore(); c.globalAlpha = 1;
    for (const [dx, dy, col] of [[-6, -3, "#ff2f86"], [6, -3, "#12c9f5"], [-2.5, -2, "#7a1d4c"], [2.5, -2, "#0c5c7a"]]) { c.save(); c.translate(dx, dy); parts(c, col); c.restore(); }
    const g = c.createLinearGradient(0, -300, 0, 420); g.addColorStop(0, "#110d1f"); g.addColorStop(0.5, "#0b0916"); g.addColorStop(1, "#05040b"); parts(c, g);
    c.strokeStyle = "rgba(90,70,130,0.4)"; c.lineWidth = 3; c.beginPath(); c.moveTo(0, -150); c.quadraticCurveTo(5, 100, 2, 296); c.moveTo(-104, 70); c.quadraticCurveTo(0, 92, 104, 70); c.moveTo(-104, 88); c.quadraticCurveTo(0, 110, 104, 88); c.stroke();
    c.strokeStyle = "#ff1e7a"; c.globalAlpha = 0.6; c.lineWidth = 6; c.beginPath(); c.moveTo(-47, -246); c.quadraticCurveTo(0, -236, 47, -248); c.stroke(); c.restore();
}

function title(S, t) {
    const { ctx, g } = S, k = seg(t, 1560, 1860, ease.out3), out = 1 - seg(t, 2960, 3220), o = { size: 118, track: 2, w: 12, cap: "butt" }, j = hash(Math.floor(t / 45)) > 0.9 && t < 2100 ? 12 : 0, Y = -150;
    ctx.save(); ctx.globalAlpha = 0.8 * k * out; for (let i = 0; i < 2; i++) S.puff(ctx, 0, Y, S.w * 0.5, "#05030c", 0.9, 170); ctx.restore();
    for (const [c, a] of [[ctx, 1], [g, 0.65]]) {
        c.save(); c.globalAlpha = a * k * out; c.translate(0, Y); c.globalCompositeOperation = "lighter";
        for (const [dx, col] of [[-5 - j, PINK], [5 + j, CYAN]]) { c.save(); c.translate(dx * lerp(14, 1, k), 0); S.word(c, { ...o, w: 13, col }); c.restore(); }
        c.globalCompositeOperation = "source-over"; if (c === ctx) S.word(c, { ...o, w: 9, col: "#fdf8ff" }); c.restore();
    }
    const L = Math.min(560, S.w * 0.42) * seg(t, 1620, 2000, ease.outExpo);
    for (const [y, col] of [[Y - 92, CYAN], [Y + 92, PINK]]) S.beam((c) => { c.moveTo(-L, y); c.lineTo(L, y); }, col, 2.6, k * out);
    S.bloom(0.9);
}
