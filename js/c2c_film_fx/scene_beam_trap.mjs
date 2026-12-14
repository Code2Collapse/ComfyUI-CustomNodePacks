/** Beam trap: a mischievous wisp of light in a misty cellar, two wild beams lasso it, a floor box opens and swallows it. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";

const HIT = 1500, OR = "#ff8a1f", BL = "#4f7bff", GR = "#3bff7a", BOX = [0, 292];

const wisp = (t) => {
    const free = [Math.sin(t * 0.0062) * 330 + Math.sin(t * 0.013) * 90, -80 + Math.sin(t * 0.0093 + 1) * 110], k = seg(t, 560, 1050, ease.inOut), d = seg(t, 1050, HIT, ease.in2);
    const held = [lerp(Math.sin(t * 0.03) * 46, 0, d), lerp(-90 + Math.sin(t * 0.041) * 26, 60, d)];
    return [lerp(free[0], held[0], k), lerp(free[1], held[1], k)];
};

export default {
    id: "film-beam-trap", dur: 3500, hit: HIT, hold: 80,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT, pull = seg(t, 620, 1050);
        const suck = seg(t, HIT, HIT + 330, ease.in2), open = t < HIT ? 0 : seg(t, HIT - 40, HIT + 60, ease.out3) * (1 - seg(t, 1960, 2040, ease.in3)), gone = seg(t, 2060, 2300);
        const cam = { y: keys(t, [[0, 50], [1000, 10], [HIT, 40], [1700, 20], [2300, 20]]), zoom: keys(t, [[0, 1.04], [1200, 1.1], [HIT + 40, 1.2, ease.in3], [2100, 1.02, ease.out3], [3500, 1.06]]), roll: keys(t, [[0, 0.02], [800, -0.025], [1500, 0.01], [2000, 0]]), shake: (after >= 0 ? 18 * Math.exp(-after / 150) : pull * 3.2) + (t > 2040 ? 10 * Math.exp(-(t - 2040) / 70) : 0) };
        const W = wisp(Math.min(t, HIT)), p = [lerp(W[0], BOX[0], suck), lerp(W[1], BOX[1] - 24, suck)], alive = 1 - seg(t, HIT + 260, HIT + 340);
        const glow = t < 2040 ? alive * 0.6 + open : 0.12;
        S.cam(cam, 0.8, (c) => {                                    // cellar: brick, arches, pipes
            c.drawImage(S.bake("cellar", 2300, 1200, (b) => {
                b.fillStyle = "#0b1116"; b.fillRect(-1150, -600, 2300, 1200);
                for (let y = -600; y < 250; y += 30) for (let x = -1180 + ((y / 30) % 2 ? 36 : 0); x < 1150; x += 72) { const n = hash(x * 3.1 + y * 7.7); b.fillStyle = `rgb(${18 + n * 13},${25 + n * 14},${30 + n * 16})`; b.fillRect(x + 1.5, y + 1.5, 69, 27); }
                for (const x of [-680, 0, 680]) { b.fillStyle = "#04070a"; b.beginPath(); b.moveTo(x - 200, 260); b.lineTo(x - 200, -110); b.arc(x, -110, 200, Math.PI, 0); b.lineTo(x + 200, 260); b.fill(); b.strokeStyle = "#27353d"; b.lineWidth = 30; b.setLineDash([44, 5]); b.lineCap = "butt"; b.beginPath(); b.moveTo(x - 214, 260); b.lineTo(x - 214, -110); b.arc(x, -110, 214, Math.PI, 0); b.lineTo(x + 214, 260); b.stroke(); b.setLineDash([]); }
                for (const [y, w, col] of [[-392, 30, "#36474f"], [-350, 17, "#5a3d2a"]]) { const lg = b.createLinearGradient(0, y - w / 2, 0, y + w / 2); lg.addColorStop(0, "#080c0f"); lg.addColorStop(0.35, col); lg.addColorStop(1, "#05080a"); b.fillStyle = lg; b.fillRect(-1150, y - w / 2, 2300, w); for (let x = -1050; x < 1150; x += 270) { b.fillStyle = "#1c272d"; b.fillRect(x, y - w / 2 - 5, 24, w + 10); } }
            }, 0.7), -1150, -600, 2300, 1200);
            S.puff(c, p[0], p[1], 760, GR, 0.34 * alive); if (pull > 0 && t < HIT + 300) S.puff(c, 0, 80, 800, OR, 0.3 * pull); S.puff(c, 0, 190, 700, "#d9fff0", 0.55 * open);
        });
        S.cam(cam, 1, (c) => {
            const f = c.createLinearGradient(0, 250, 0, 560); f.addColorStop(0, "#18242a"); f.addColorStop(1, "#040708"); c.fillStyle = f; c.fillRect(-hw - 200, 250, S.w + 400, 400);
            c.strokeStyle = "rgba(0,0,0,0.5)"; c.lineWidth = 3; c.beginPath(); for (let i = -9; i <= 9; i++) { c.moveTo(i * 120, 250); c.lineTo(i * 330, 620); } for (const y of [285, 345, 440]) { c.moveTo(-hw - 200, y); c.lineTo(hw + 200, y); } c.stroke();
            S.puff(c, p[0], 290, 420, GR, 0.4 * alive, 50); S.puff(c, 0, 305, 640, "#bfffe2", 0.5 * open, 80);
            const slide = keys(t, [[0, -900], [430, 0, ease.out4]]); box(S, c, slide, open, t, after, gone);
        });
        S.cam(cam, 1, (c, g) => {
            if (open > 0) for (const [k, a] of [[c, 0.42], [g, 0.2]]) {  // the column of light
                k.save(); k.globalCompositeOperation = "lighter"; const lg = k.createLinearGradient(0, 290, 0, -520); lg.addColorStop(0, rgba("#f4fffb", a * open)); lg.addColorStop(0.5, rgba("#7dffcb", a * 0.6 * open)); lg.addColorStop(1, rgba("#2ad0a0", 0)); k.fillStyle = lg;
                k.beginPath(); k.moveTo(-70, 286); k.lineTo(-330, -520); k.lineTo(330, -520); k.lineTo(70, 286); k.fill(); for (let i = 0; i < 6; i++) { const x = Math.sin(t * 0.004 + i * 2) * 0.8; k.globalAlpha = 0.5; k.beginPath(); k.moveTo(x * 60, 286); k.lineTo(x * 300 - 16, -520); k.lineTo(x * 300 + 16, -520); k.fill(); } k.restore();
            }
            if (alive > 0.01) spirit(S, c, g, p, t, alive, suck, pull);
            const bk = seg(t, 600, 690, ease.out3) * (1 - seg(t, HIT + 120, HIT + 220));
            if (bk > 0) for (const s of [-1, 1]) streamer(S, [s * (hw + 70), 330], p, s, t, bk);
            if (after >= 0) { S.flare(0, 270, 0.85 * Math.exp(-after / 220), "#8dffd0", 0.8); }
            S.sparks({ t0: 640, n: 70, x: 0, y: -110, speed: [80, 700], cols: ["#ffd9a0", OR, "#9fb6ff"], seed: 4, life: [400, 1100] });
            S.sparks({ t0: HIT, n: 120, x: 0, y: 280, speed: [200, 1400], dir: -Math.PI / 2, spread: 0.9, cols: ["#eafff6", "#7dffcb", "#ffd166"], seed: 6, life: [400, 1300], grav: 1300, floor: 300 });
            S.sparks({ t0: 2040, n: 50, x: 0, y: 276, speed: [100, 700], dir: -Math.PI / 2, spread: 1.5, cols: ["#ffe9b0", "#ffb347"], seed: 8, life: [250, 800], grav: 1300, floor: 300 });
        });
        S.cam(cam, 1.3, (c) => { for (let i = 0; i < 13; i++) S.puff(c, ((i * 277 + t * (0.03 + (i % 3) * 0.02)) % (S.w + 700)) - hw - 350, 360 + (i % 3) * 50, 360, i % 2 ? "#3f6a62" : "#56707a", 0.2 + 0.14 * glow, 80); });
        S.bloom(1.05);
        if (t > 2060) title(S, t);
        S.flash(after >= 0 ? 0.36 * Math.exp(-after / 70) : 0, "#e6fff6"); S.bars = seg(t, 0, 260, ease.out3);
    },
};

/** The trap: our own low steel box with two doors, warning stripes and one lamp. */
function box(S, c, x, open, t, after, gone) {
    c.save(); c.translate(x, 0); S.puff(c, 0, 324, 190, "#000000", 0.9, 22);
    c.fillStyle = "#141b20"; c.beginPath(); c.moveTo(-112, 262); c.lineTo(112, 262); c.lineTo(128, 326); c.lineTo(-128, 326); c.fill();
    const lg = c.createLinearGradient(0, 270, 0, 326); lg.addColorStop(0, "#4a5860"); lg.addColorStop(1, "#1b2429"); c.fillStyle = lg; c.fillRect(-116, 278, 232, 44);
    c.save(); c.beginPath(); c.rect(-108, 284, 216, 15); c.clip(); c.fillStyle = "#ffc22e"; c.fillRect(-110, 284, 220, 15); c.fillStyle = "#15120a"; for (let i = -6; i < 8; i++) { c.beginPath(); c.moveTo(i * 34, 284); c.lineTo(i * 34 + 17, 284); c.lineTo(i * 34 + 4, 299); c.lineTo(i * 34 - 13, 299); c.fill(); } c.restore();
    c.fillStyle = "#eafff6"; c.globalAlpha = open; c.beginPath(); c.ellipse(0, 262, 98, 12, 0, 0, TAU); c.fill(); c.globalAlpha = 1;
    for (const s of [-1, 1]) { const a = open * 2.0; c.save(); c.translate(s * 106, 262); c.rotate(s * a); c.fillStyle = "#34424a"; c.fillRect(s > 0 ? -106 : 0, -8, 106, 11); c.fillStyle = "#5d707a"; c.fillRect(s > 0 ? -106 : 0, -8, 106, 3); c.restore(); }
    const on = gone > 0 ? 0.55 + 0.45 * Math.sin((t - 2060) * 0.0075) : after > -900 ? 0.35 : 0, col = gone > 0 ? GR : "#ff5a3c"; c.fillStyle = "#0b0f11"; c.fillRect(84, 304, 20, 13); S.both((k) => S.puff(k, x * (k === S.g ? 1 : 0) + 94, 310, 26, col, on)); c.fillStyle = rgba(col, 0.3 + on * 0.7); c.beginPath(); c.arc(94, 310, 5, 0, 7); c.fill(); c.restore();
}

/** The wisp: a comet-tailed flame with a grin, no film's ghost. */
function spirit(S, c, g, p, t, a, suck, pull) {
    const sc = (1 - suck * 0.82) * 1.15, st = 1 + suck * 1.6 + pull * 0.12, tail = [];
    for (let i = 0; i <= 12; i++) { const q = suck > 0 ? [p[0] + Math.sin(i + t * 0.03) * 10, p[1] - i * 26 * suck] : wisp(Math.max(0, t - i * 24)); tail.push(q); }
    for (const [k, al] of [[c, 0.75], [g, 0.5]]) { k.save(); k.globalAlpha = a * al; k.globalCompositeOperation = "lighter"; for (let i = 12; i > 0; i--) S.puff(k, tail[i][0], tail[i][1] + i * 3, (96 - i * 6) * sc, i % 2 ? "#1fae62" : GR, 0.5 * (1 - i / 13)); k.restore(); }
    S.both((k) => { k.save(); k.globalAlpha = a; S.puff(k, p[0], p[1], 170 * sc, GR, 0.9); k.restore(); });
    c.save(); c.translate(...p); c.scale(sc * (1 - (st - 1) * 0.3), sc * st); c.globalAlpha = a;
    const lick = (r, col) => { c.fillStyle = col; c.beginPath(); for (let i = 0; i <= 40; i++) { const q = (i / 40) * TAU, up = Math.max(0, -Math.sin(q)), n = Math.sin(q * 5 + t * 0.018) * 7 + Math.sin(q * 3 - t * 0.026) * 6, R = r + n * (0.4 + up * 2.2) + up ** 3 * r * 0.75; c.lineTo(Math.cos(q) * R, Math.sin(q) * R); } c.fill(); };
    lick(60, rgba("#2fe07a", 0.75)); lick(46, "#8dffb6"); lick(30, "#f1fff4");
    c.fillStyle = "#06331c"; const bl = pull > 0.3 ? 1.25 : hash(Math.floor(t / 160)) > 0.9 ? 0.15 : 1; for (const s of [-1, 1]) { c.save(); c.translate(s * 17, -9); c.rotate(s * 0.35); c.beginPath(); c.ellipse(0, 0, 8, 12 * bl, 0, 0, TAU); c.fill(); c.restore(); }
    c.beginPath(); if (pull > 0.3) c.ellipse(0, 19, 9, 12, 0, 0, TAU); else { c.moveTo(-19, 11); c.quadraticCurveTo(0, 35, 19, 11); c.quadraticCurveTo(0, 21, -19, 11); } c.fill(); c.restore();
}

/** One wild beam: a thick orange rope of light with thin blue arcs wound round it, ending in a loop on the wisp. */
function streamer(S, a, p, s, t, k) {
    const N = 26, pts = [], f = Math.floor(t / 28), bend = [a[0] * 0.45, -60 - 130 * Math.sin(t * 0.008 + s)];
    for (let i = 0; i <= N; i++) { const u = (i / N) * k, v = 1 - u, j = Math.sin(u * Math.PI) * 26; pts.push([v * v * a[0] + 2 * u * v * bend[0] + u * u * p[0] + (hash(f * 3 + i * 7 + s) - 0.5) * j, v * v * a[1] + 2 * u * v * bend[1] + u * u * p[1] + (hash(f * 5 + i * 11 + s) - 0.5) * j]); }
    const line = (c, w) => pts.forEach((q, i) => { const o = w ? Math.sin(i * 1.25 + t * 0.05 + w) * 24 : 0; i ? c.lineTo(q[0] + o * 0.4, q[1] + o) : c.moveTo(q[0] + o * 0.4, q[1] + o); });
    S.beam((c) => line(c, 0), OR, 11, 1, "#ffc98a"); S.beam((c) => line(c, 1.5), BL, 3.4, 1, "#b9c8ff"); S.beam((c) => line(c, 4.4), "#ff3d2e", 2.6, 0.8, "#ffd2c4");
    if (k >= 1) S.beam((c) => { for (let i = 0; i <= 26; i++) { const q = (i / 26) * TAU, r = 1 + (hash(f + i * 3 + s) - 0.5) * 0.18; const x = p[0] + Math.cos(q) * 108 * r, y = p[1] + s * 18 + Math.sin(q) * 42 * r; i ? c.lineTo(x, y) : c.moveTo(x, y); } c.closePath(); }, OR, 6, 0.95, "#ffc98a");
    S.both((c) => S.puff(c, a[0], a[1], 190, OR, 0.8));
}

/** Stencil letters stamped out of the mist. */
function title(S, t) {
    const { ctx, g } = S, k = seg(t, 2090, 2330, ease.outBack), a = seg(t, 2090, 2180), out = 1 - seg(t, 3220, 3440), Y = lerp(60, -66, k), o = { size: 128, track: 1.8, w: 25, cap: "butt" };
    const cut = (c) => { c.save(); c.globalCompositeOperation = "destination-out"; c.fillStyle = "#000"; c.restore(); };
    ctx.save(); ctx.globalAlpha = 0.7 * a * out; S.puff(ctx, 0, Y, S.w * 0.46, "#030807", 0.95, 170); ctx.restore();
    const W = 1500, H = 260, key = "stencil" + S.text, b = S.bake(key, W, H, (c) => {
        S.word(c, { ...o, w: 33, col: "#0a0d08" }); const lg = c.createLinearGradient(0, -66, 0, 66); lg.addColorStop(0, "#fff0a0"); lg.addColorStop(0.5, "#ffd23f"); lg.addColorStop(1, "#ff9a1f"); S.word(c, { ...o, col: lg });
        c.globalCompositeOperation = "destination-out"; c.fillRect(-W / 2, 8, W, 7);                                     // stencil bridge
        for (let i = 0; i < 260; i++) { c.globalAlpha = 0.5 * hash(i + 4); c.beginPath(); c.arc((hash(i) - 0.5) * 1400, (hash(i + 900) - 0.5) * 150, 1 + hash(i + 70) * 4, 0, 7); c.fill(); }
    });
    cut(ctx); ctx.save(); ctx.globalAlpha = a * out; ctx.translate(0, Y); const z = lerp(1.35, 1, k); ctx.scale(z, z); ctx.drawImage(b, -W / 2, -H / 2, W, H); ctx.restore();
    g.save(); g.globalAlpha = a * out * (0.22 + 0.4 * (1 - seg(t, 2120, 2500))); g.translate(0, Y); S.word(g, { ...o, col: "#ff9a1f" }); g.restore(); S.bloom(0.9);
}
