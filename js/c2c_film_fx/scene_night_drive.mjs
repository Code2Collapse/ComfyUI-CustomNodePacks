/** Night drive: palm coast at sunset, a wedge car of our own slides in with smoke, the picture freezes on a pink frame. */
import { TAU, clamp, ease, hash, keys, lerp, poly, rgba, seg } from "./lib.mjs";

const HIT = 1500, HY = -30, F = 620;

export default {
    id: "film-night-drive", dur: 3500, hit: HIT, hold: 90,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT, frz = clamp(after / 60), T = after > 0 ? HIT + Math.max(0, after - 1700) * 0.35 : t;   // time stands still after the hit
        const dist = keys(T, [[0, 0], [900, 30, ease.in2], [HIT, 48, ease.out2], [3500, 52]]), cam = { x: keys(T, [[0, -60], [700, 40], [HIT, 0]]), zoom: keys(t, [[0, 1], [HIT, 1.08], [HIT + 60, 1.22, ease.out3], [3500, 1.27]]), roll: keys(T, [[0, 0], [760, 0.035], [HIT, -0.045]]), shake: after >= 0 ? 15 * Math.exp(-after / 90) : T > 700 ? 2.4 : 0 };
        S.cam(cam, 0.35, (c) => {
            const X = hw + 260, q = c.createLinearGradient(0, -560, 0, HY); q.addColorStop(0, "#140a33"); q.addColorStop(0.45, "#5a1a6e"); q.addColorStop(0.75, "#e0357d"); q.addColorStop(1, "#ffb066"); c.fillStyle = q; c.fillRect(-X, -700, X * 2, 700 + HY);
            for (let i = 0; i < 50; i++) S.puff(c, (hash(i) - 0.5) * X * 2, -540 + hash(i + 8) * 250, 2 + 3 * hash(i + 3), "#ffe9ff", 0.6);
            S.puff(c, 0, HY - 70, 620, "#ffb45e", 0.8); const R = 205, sg = c.createLinearGradient(0, HY - 70 - R, 0, HY); sg.addColorStop(0, "#fff3a8"); sg.addColorStop(0.55, "#ff9a54"); sg.addColorStop(1, "#ff3c8a");
            c.save(); c.beginPath(); for (let i = 0; i < 14; i++) { const y = HY - 280 + i * 22; c.rect(-R, y, R * 2, 22 - Math.max(0, i - 4) * 1.9); } c.clip(); c.fillStyle = sg; c.beginPath(); c.arc(0, HY - 70, R, Math.PI * 0.89, Math.PI * 2.11); c.fill(); c.restore();
            S.g.globalAlpha = 0.35; S.g.fillStyle = "#ff7a5a"; S.g.beginPath(); S.g.arc(0, HY - 70, R, Math.PI, 0); S.g.fill(); S.g.globalAlpha = 1;
            for (let i = 0; i < 44; i++) { const w = 34 + hash(i + 2) * 40, h = 34 + hash(i) ** 2 * 190 * clamp(Math.abs(i - 21.5) / 9, 0.25, 1), x = -1040 + i * 48; c.fillStyle = "#34104f"; c.fillRect(x, HY - h, w, h); for (let a = 0; a < h / 15 - 1; a++) for (let b = 0; b < w / 12 - 1; b++) if (hash(i * 31 + a * 7 + b * 3) > 0.62) { c.fillStyle = hash(a + b + i) > 0.6 ? "#7df3ff" : "#ffd27a"; c.globalAlpha = 0.75; c.fillRect(x + 5 + b * 12, HY - h + 8 + a * 15, 5, 7); c.globalAlpha = 1; } }
        });
        S.cam(cam, 1, (c) => {
            const X = hw + 320, P = (x, z) => [(x * F) / z + cam.x * 0.2, HY + (1.35 * F) / z];
            const gr = c.createLinearGradient(0, HY, 0, 520); gr.addColorStop(0, "#c43a7a"); gr.addColorStop(0.12, "#4a1a5e"); gr.addColorStop(1, "#120a24"); c.fillStyle = gr; c.fillRect(-X, HY, X * 2, 700);
            const rd = c.createLinearGradient(0, HY, 0, 480); rd.addColorStop(0, "#8f3d78"); rd.addColorStop(0.2, "#33234c"); rd.addColorStop(1, "#171226"); c.fillStyle = rd; c.beginPath(); poly(c, [P(-5, 90), P(5, 90), P(5, 1.3), P(-5, 1.3)]); c.fill();
            for (let i = 30; i > 0; i--) { const z = i * 3 - (dist % 3); if (z < 1.35) continue; const z2 = Math.max(1.35, z - 1.3); c.fillStyle = "#ffe9c7"; c.globalAlpha = 0.85; c.beginPath(); poly(c, [P(-0.11, z), P(0.11, z), P(0.11, z2), P(-0.11, z2)]); c.fill(); c.globalAlpha = 1; }
            for (const s of [-1, 1]) S.beam((k) => { k.moveTo(...P(s * 4.9, 90)); k.lineTo(...P(s * 4.9, 1.35)); }, s < 0 ? "#ff2f8e" : "#17d4ff", 2.4, 0.8);
            for (let i = 0; i < 14; i++) { const z = 3 + (((i * 6.5 - dist) % 91) + 91) % 91; if (z > 3.2) lampOrPalm(S, c, P, z, i); }
            S.puff(c, 0, HY + 4, hw * 1.2, "#ffb27a", 0.5, 34);
        });
        S.cam(cam, 1.1, (c) => {
            const k = keys(T, [[0, [760, 620, -0.5]], [420, [430, 320, -0.42], ease.out2], [980, [-130, 236, 0.52], ease.inOut], [HIT, [-10, 214, 0.86], ease.out2]]);
            smoke(S, c, T, k, 0); car(S, c, k, T, after); smoke(S, c, T, k, 1);
        });
        S.bloom(0.95);
        if (after >= 0) freeze(S, t, after, frz);
        S.flash(after >= 0 ? 0.4 * Math.exp(-after / 55) : 0, "#ffe3f0"); S.bars = seg(t, 0, 260, ease.out3); S.grainA = 0.045;
    },
};

function lampOrPalm(S, c, P, z, i) {
    const s = i % 2 ? 1 : -1, [x, y] = P(s * 6.6, z), k = F / z, fog = clamp(1.15 - z / 80);
    c.save(); c.globalAlpha = fog; c.translate(x, y); c.scale(k, k); c.fillStyle = "#150a2c"; c.strokeStyle = "#150a2c"; c.lineCap = "round";
    const lean = -s * 0.35; c.lineWidth = 0.2; c.beginPath(); c.moveTo(0, 0); c.quadraticCurveTo(lean * 0.2, -2.6, lean, -4.6); c.stroke();
    for (let j = 0; j < 9; j++) { const a = -Math.PI + (j / 8) * Math.PI, L = 1.5 + hash(i * 9 + j) * 0.4, ex = lean + Math.cos(a) * L, ey = -4.6 + Math.sin(a) * L * 0.5 + 0.55; c.beginPath(); c.moveTo(lean, -4.6); c.quadraticCurveTo(lean + Math.cos(a) * L * 0.6, -5.3 + Math.sin(a) * L * 0.45, ex, ey); c.quadraticCurveTo(lean + Math.cos(a) * L * 0.5, -4.85 + Math.sin(a) * L * 0.4, lean, -4.6); c.fill(); }
    c.strokeStyle = s > 0 ? "#ff5f9e" : "#ff9a6a"; c.lineWidth = 0.035; c.beginPath(); c.moveTo(-s * 0.09, 0); c.quadraticCurveTo(lean * 0.2 - s * 0.09, -2.6, lean - s * 0.05, -4.5); c.stroke(); c.restore();
}

/** Low wedge coupe seen from behind; slide turns the body so one flank shows. */
function car(S, c, [x, y, slide], t, after) {
    const sc = y / 214 * 1.2, d = slide * 175, B = (px, py, q = 0) => [x + (px * (1 - Math.abs(slide) * 0.22) + d * q) * sc, y + (py - q * 27) * sc];   // q: 0 rear .. 1 nose
    const f = (pts, col) => { c.fillStyle = col; c.beginPath(); poly(c, pts); c.fill(); }, s = slide > 0 ? 1 : -1;
    S.puff(c, x + d * 0.5, y + 66 * sc, 330 * sc, "#05020e", 0.95, 44 * sc);
    for (const q of [0.86, 0.1]) for (const w of [-1, 1]) { const p = B(w * 152, 26 - q * 2, q); c.fillStyle = "#07040f"; c.beginPath(); c.ellipse(p[0], p[1], (19 + Math.abs(slide) * 17) * sc, 33 * sc, 0, 0, TAU); c.fill(); if (w === s) { c.strokeStyle = "#8d86b8"; c.lineWidth = 4 * sc; c.beginPath(); c.ellipse(p[0] + s * 3, p[1], (10 + Math.abs(slide) * 11) * sc, 20 * sc, 0, 0, TAU); c.stroke(); } }
    f([B(s * 170, 34), B(s * 168, -22), B(s * 150, -34, 1), B(s * 150, 26, 1)], "#7a1250"); for (const q of [0.14, 0.8]) { const p = B(s * (169 - q * 20), 26, q); c.fillStyle = "#07040f"; c.beginPath(); c.ellipse(p[0], p[1], (14 + Math.abs(slide) * 22) * sc, 35 * sc, 0, 0, TAU); c.fill(); c.strokeStyle = "#a59fce"; c.lineWidth = 4 * sc; c.beginPath(); c.ellipse(p[0], p[1], (7 + Math.abs(slide) * 13) * sc, 21 * sc, 0, 0, TAU); c.stroke(); }                                        // flank
    f([B(s * 169, -4), B(s * 168, -14), B(s * 150, -24, 1), B(s * 150, -16, 1)], "#ff5aa8");
    f([B(-168, -22), B(168, -22), B(150, -34, 1), B(-150, -34, 1)], "#d81e6e");                                                  // deck and bonnet
    const r0 = B(-118, -26, 0.2), r1 = B(118, -26, 0.2), r2 = B(88, -84, 0.36), r3 = B(-88, -84, 0.36), r4 = B(82, -82, 0.6), r5 = B(-82, -82, 0.6), r6 = B(s * 116, -30, 0.84);
    f([s > 0 ? r1 : r0, s > 0 ? r2 : r3, s > 0 ? r4 : r5, r6], "#1a2b52"); f([r3, r2, r4, r5], "#ff4f97");                        // cabin
    f([r0, r1, r2, r3], "#16132e"); c.save(); c.globalAlpha = 0.55; f([B(-96, -34, 0.22), B(-20, -34, 0.22), B(-4, -78, 0.34), B(-66, -78, 0.34)], "#ff9a7a"); c.restore();
    c.strokeStyle = "#0c0818"; c.lineWidth = 3.5 * sc; for (let i = 1; i < 5; i++) { c.beginPath(); const a = B(-116 + i * 6, -26 - i * 11, 0.2 + i * 0.03), b = B(116 - i * 6, -26 - i * 11, 0.2 + i * 0.03); c.moveTo(...a); c.lineTo(...b); c.stroke(); }
    f([B(-172, -22), B(172, -22), B(176, 38), B(-176, 38)], "#b01560"); f([B(-172, -22), B(172, -22), B(173, -14), B(-173, -14)], "#ff77b5"); f([B(-160, -8), B(160, -8), B(160, 14), B(-160, 14)], "#12081c"); f([B(-176, 26), B(176, 26), B(168, 46), B(-168, 46)], "#0d0717");
    for (let i = 0; i < 2; i++) { const z = i ? 1 : -1; S.beam((k) => { const a = B(z * 52, 3), b = B(z * 152, 3); k.moveTo(...a); k.lineTo(...b); }, "#ff2430", 7 * sc, 1, "#ffc2b8"); S.both((k) => { const p = B(z * 104, 4); S.puff(k, p[0], p[1], 170 * sc, "#ff2a3c", 0.5, 70 * sc); }); }
    for (const z of [-1, 1]) f([B(z * 182 - 8, -48), B(z * 182 + 8, -48), B(z * 168 + 5, -20), B(z * 168 - 5, -20)], "#7a1250"); f([B(-186, -56), B(186, -56), B(186, -46), B(-186, -46)], "#ff3d8c");                // wing
    c.fillStyle = "#f7e9d0"; const pl = B(-34, 18), p2 = B(34, 34); c.fillRect(pl[0], pl[1], p2[0] - pl[0], p2[1] - pl[1]); c.fillStyle = "#3a1446"; c.font = `800 ${13 * sc}px system-ui, sans-serif`; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText("DONE 1", (pl[0] + p2[0]) / 2, (pl[1] + p2[1]) / 2 + sc);
    S.puff(c, ...B(0, 62), 260 * sc, "#17d4ff", 0.45, 26 * sc);
}

function smoke(S, c, t, k, front) {
    for (let i = 0; i < 46; i++) {
        if ((i % 2 === 0) === !!front) continue;
        const born = 640 + i * 21; if (t < born) continue; const a = (t - born) / 1000, kk = keys(born, [[420, [430, 320]], [980, [-130, 236]], [HIT, [-10, 214]]]), side = i % 4 < 2 ? -1 : 1, r = 46 + a * 250;
        S.puff(c, kk[0] + side * 170 + side * a * 260 + (hash(i) - 0.5) * 70, kk[1] + 52 - a * 90 * hash(i + 4), r, i % 3 ? "#e7b7dc" : "#9d8be0", 0.5 * clamp(1.15 - a * 0.95), r * 0.62);
    }
}

/** The picture turns into a two-tone poster: pink wash, diagonal bands, thick outline letters. */
function freeze(S, t, after, k) {
    const { ctx, g } = S, hw = S.hw, out = 1 - seg(t, 3250, 3480), a = k * out;
    ctx.save(); ctx.globalCompositeOperation = "color"; ctx.globalAlpha = 0.78 * a; const q = ctx.createLinearGradient(-hw, -400, hw, 400); q.addColorStop(0, "#ff2f8e"); q.addColorStop(0.55, "#c02be0"); q.addColorStop(1, "#1fb6ff"); ctx.fillStyle = q; ctx.fillRect(-hw, -500, S.w, 1000); ctx.restore();
    const sl = seg(after, 20, 380, ease.outExpo); ctx.save(); ctx.globalAlpha = out;
    for (const [y, h, col, d] of [[-372, 250, "#ff2f7e", 1], [-105, 14, "#ffe14d", -1], [-84, 7, "#19d3ff", 1]]) { ctx.fillStyle = col; const x = (1 - sl) * d * S.w * 1.3; ctx.globalAlpha = out * (h > 100 ? 0.9 : 1); ctx.beginPath(); ctx.moveTo(-hw + x - 40, y + 46); ctx.lineTo(hw + x + 40, y - 46); ctx.lineTo(hw + x + 40, y + h - 46); ctx.lineTo(-hw + x - 40, y + h + 46); ctx.fill(); }
    ctx.restore();
    const w = seg(after, 120, 330, ease.outBack); if (w <= 0) return; const z = lerp(1.7, 1, w), o = { size: 112, track: 2.1, cap: "butt" }, tr = (c) => { c.translate(0, -216); c.rotate(-0.0575); c.transform(1, 0, -0.16, 1, 0, 0); c.scale(z, z); };
    ctx.save(); ctx.globalAlpha = clamp(after / 180) * out; tr(ctx); ctx.save(); ctx.translate(11, 12); S.word(ctx, { ...o, w: 36, col: "#16092e" }); ctx.restore(); S.word(ctx, { ...o, w: 36, col: "#16092e" }); S.word(ctx, { ...o, w: 27, col: "#ffffff" });
    const lg = ctx.createLinearGradient(0, -75, 0, 75); lg.addColorStop(0, "#fff07a"); lg.addColorStop(0.5, "#ffb13d"); lg.addColorStop(0.52, "#ff5a6e"); lg.addColorStop(1, "#ff2f8e"); S.word(ctx, { ...o, w: 17, col: lg }); ctx.restore();
    g.save(); g.globalAlpha = 0.12 * out; tr(g); S.word(g, { ...o, w: 24, col: "#ff8a5a" }); g.restore(); S.bloom(0.7);
}
