/** Golden blade: ash falls on a ruined field under a gold sky; a lone cloaked knight of our own draws one wide golden arc. */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { figure } from "./figure.mjs";

const HIT = 1560, FLOOR = 235, GOLD = "#d4af37";
// key = [hipX, hipY, lean, handX, handY, swordAngle, foot1X, foot2X]
const K = [
    [0, [-20, 40, 0.1, 44, -30, 1.45, 40, -56]], [620, [-24, 46, 0.06, 46, -22, 2.2, 46, -70]],
    [1180, [-52, 66, -0.14, -62, -206, 3.75, 40, -128], ease.inOut], [1360, [-58, 70, -0.18, -74, -206, 3.62, 40, -132], ease.out2],
    [HIT, [34, 74, 0.34, 132, -34, 6.28 + 0.12, 118, -110], ease.inOutExpo], [1760, [44, 78, 0.38, 118, 26, 6.28 + 0.75, 122, -112], ease.out3], [2300, [36, 70, 0.3, 112, 34, 6.28 + 0.86, 118, -110]], [3700, [34, 66, 0.26, 108, 40, 6.28 + 0.92, 116, -108]],
];
const LEN = 330;
const LOOK = { body: "#1c170f", limb: "#17130c", back: "#0d0a06", skin: "#2a2418", cloak: "#130f09", hood: "#1a150d", belt: "#5a4415", rim: "#ffcf5e", rim2: "#5e4a1c", d1: [3.4, -2.2], d2: [-2.2, -1.4], s: 1.12 };
const pose = (t) => { const q = keys(t, K), a = q[5], hand = [q[3], q[4]]; return { hip: [q[0], q[1]], lean: q[2], hand, hand2: [hand[0] - Math.cos(a) * 30, hand[1] - Math.sin(a) * 30], foot: [q[6], FLOOR - 8], foot2: [q[7], FLOOR - 14], ang: a }; };

export default {
    id: "film-golden-blade", dur: 3800, hit: HIT, hold: 90,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT, wake = after >= 0 ? Math.exp(-after / 900) : seg(t, 900, 1500) * 0.35;
        const cam = { x: keys(t, [[0, -70], [1300, -24], [1700, 24], [3800, 40]]), y: keys(t, [[0, 46], [1300, 10], [2200, -10]]), zoom: keys(t, [[0, 1.0], [1360, 1.12], [HIT + 30, 1.2, ease.in3], [2200, 1.02, ease.out3], [3800, 1.07]]), roll: keys(t, [[0, 0], [1360, 0.03], [1700, -0.03], [2300, 0]]), shake: after >= 0 ? 15 * Math.exp(-after / 120) : 0 };
        S.cam(cam, 0.15, (c) => {
            const q = c.createLinearGradient(0, -600, 0, 260); q.addColorStop(0, "#0d0a08"); q.addColorStop(0.45, "#33230f"); q.addColorStop(0.8, "#94671f"); q.addColorStop(1, "#e0aa4c"); c.fillStyle = q; c.fillRect(-hw - 160, -660, S.w + 320, 940);
            S.puff(c, 250, 60, 720, "#ffd987", 0.55 + 0.3 * wake); S.puff(c, 250, 40, 190, "#fff6d8", 0.9, 190);
            for (let i = 0; i < 9; i++) S.puff(c, -900 + i * 230 + t * 0.01, -300 + (i % 3) * 120, 420, i % 2 ? "#1c140c" : "#6b4a1d", 0.6, 58);
            for (let i = 0; i < 9; i++) { c.save(); c.globalCompositeOperation = "lighter"; c.translate(250, 40); c.rotate((i / 9) * TAU + t * 0.00004); const lg = c.createLinearGradient(0, 0, 1100, 0); lg.addColorStop(0, rgba("#ffdf98", 0.2 + 0.2 * wake)); lg.addColorStop(1, rgba("#ffdf98", 0)); c.fillStyle = lg; c.beginPath(); c.moveTo(0, 0); c.lineTo(1100, -55 - 40 * hash(i)); c.lineTo(1100, 55); c.fill(); c.restore(); }
        });
        S.cam(cam, 0.4, (c) => {                                     // broken towers and an arch in the haze
            c.drawImage(S.bake("ruin", 2400, 800, (b) => {
                b.fillStyle = "#4c3414"; const tower = (x, w, h) => { b.beginPath(); b.moveTo(x - w / 2, 400); b.lineTo(x - w * 0.42, 260 - h); for (let i = 0; i <= 6; i++) b.lineTo(x - w * 0.42 + (i / 6) * w * 0.84, 260 - h - hash(x + i) * 54 + (i % 2) * 20); b.lineTo(x + w / 2, 400); b.fill(); };
                for (const [x, w, h] of [[-980, 120, 250], [-780, 78, 340], [-560, 150, 170], [480, 88, 300], [660, 160, 210], [900, 100, 380], [1080, 90, 220]]) tower(x, w, h);
                b.lineWidth = 46; b.strokeStyle = "#4c3414"; b.lineCap = "butt"; b.beginPath(); b.arc(-330, 60, 132, Math.PI, Math.PI * 1.66); b.stroke(); b.fillRect(-485, 58, 46, 320); b.fillRect(-221, 96, 46, 290); b.fillRect(-160, 220, 60, 60);
            }, 0.7), -1200, -400, 2400, 800); S.puff(c, 0, 210, hw * 1.4, "#e8b75e", 0.65, 110);
        });
        S.cam(cam, 1, (c, g) => {
            const q = c.createLinearGradient(0, 205, 0, 560); q.addColorStop(0, "#5a3f19"); q.addColorStop(0.15, "#2a1d0d"); q.addColorStop(1, "#090604"); c.fillStyle = q; c.fillRect(-hw - 300, 218, S.w + 600, 460);
            for (let i = 0; i < 150; i++) { const x = (hash(i) - 0.5) * (S.w + 400), d = hash(i + 40), y = 214 + d * d * 260, h = (12 + d * 46) * (0.6 + hash(i + 7)), blow = Math.sin(t * 0.003 + x * 0.01) * 7 + (after > 0 ? Math.sign(x) * 40 * Math.exp(-(((Math.abs(x) - after * 1.6) / 160) ** 2)) : 0); c.strokeStyle = d > 0.5 ? "#140e07" : "#3d2b12"; c.lineWidth = 2 + d * 3; c.beginPath(); c.moveTo(x, y); c.quadraticCurveTo(x + blow * 0.4, y - h * 0.6, x + blow + 5, y - h); c.stroke(); }
            for (const [x, r, l] of [[-520, 0.22, 170], [-350, -0.1, 120], [470, -0.3, 150], [610, 0.14, 190]]) { c.save(); c.translate(x, 262); c.rotate(r); const L2 = l * 1.5, w = Math.sin(t * 0.003 + x) * 12; c.fillStyle = "#1d140a"; c.fillRect(-4, -L2, 8, L2); c.beginPath(); c.moveTo(-9, -L2); c.lineTo(0, -L2 - 34); c.lineTo(9, -L2); c.fill(); c.fillStyle = "#b98a35"; c.fillRect(3, -L2, 2.2, L2); c.fillStyle = "#24180b"; c.beginPath(); c.moveTo(0, -L2 + 12); c.quadraticCurveTo(-40, -L2 + 2 + w, -84 - w, -L2 + 24 + w); c.lineTo(-58, -L2 + 46); c.lineTo(-92 - w, -L2 + 74 + w); c.quadraticCurveTo(-40, -L2 + 70 - w, 0, -L2 + 84); c.fill(); c.restore(); }   // torn banners on spears
            const p = pose(t), o = pose(Math.max(0, t - 130)), v = clamp((p.hip[0] - o.hip[0]) / 50, -1.4, 1.4); p.hem = [26 + v * 90 + Math.sin(t * 0.004) * 14, -20 - Math.abs(v) * 50]; p.wind = Math.sin(t * 0.0046);
            const ca = Math.cos(p.ang), sa = Math.sin(p.ang), tip = [p.hand[0] + ca * LEN, p.hand[1] + sa * LEN], h0 = [p.hand[0] + ca * 24, p.hand[1] + sa * 24], hot = clamp(seg(t, 1180, 1500) * (1 - seg(t, 2300, 3300)));
            S.puff(c, p.hip[0], FLOOR + 6, 220, "#000000", 0.85, 24);
            for (const [k, al] of [[c, 0.85], [g, 0.4]]) {           // the arc the sword leaves in the air
                if (t < 1380 || t > 2500) continue; const a0 = 3.75, a1 = lerp(3.75, 6.28 + 0.5, seg(t, 1400, HIT + 20, ease.inOutExpo)), f = 1 - seg(t, HIT + 60, 2450, ease.out2), cx = 40, cy = -52, n = 60;
                k.save(); k.globalCompositeOperation = "lighter"; const span = (a1 - a0) / TAU, cg = k.createConicGradient(a0, cx, cy); cg.addColorStop(0, rgba(GOLD, 0)); cg.addColorStop(span * 0.5, rgba(GOLD, 0.45)); cg.addColorStop(span * 0.86, rgba("#ffe08a", 0.9)); cg.addColorStop(span * 0.98, "#fffbe6"); cg.addColorStop(Math.min(1, span + 0.001), rgba("#fffbe6", 0)); k.globalAlpha = al * f; k.fillStyle = cg; k.beginPath(); for (const way of [0, 1]) for (let j = 0; j <= n; j++) { const u = way ? 1 - j / n : j / n, b = lerp(a0, a1, u), R = 405 - way * (14 + 150 * Math.sin(Math.PI * u ** 1.5)) * (0.35 + 0.65 * f); k.lineTo(cx + Math.cos(b) * R, cy + Math.sin(b) * R); } k.fill(); k.restore();
            }
            figure(c, p, after >= 0 && after < 40 ? { ...LOOK, body: "#000", limb: "#000", back: "#000", cloak: "#000", hood: "#000", skin: "#000", rim: "#fff8dc" } : LOOK, 1);
            const nx = -sa, ny = ca, bl = (w) => { c.beginPath(); c.moveTo(h0[0] + nx * w, h0[1] + ny * w); c.lineTo(tip[0] - ca * 34 + nx * w * 0.8, tip[1] - sa * 34 + ny * w * 0.8); c.lineTo(...tip); c.lineTo(tip[0] - ca * 34 - nx * w * 0.8, tip[1] - sa * 34 - ny * w * 0.8); c.lineTo(h0[0] - nx * w, h0[1] - ny * w); c.fill(); };
            c.fillStyle = "#2b2416"; bl(14); c.fillStyle = "#b9a678"; bl(10); c.fillStyle = "#f6e8bd"; bl(3.4); c.strokeStyle = "#8a6a26"; c.lineWidth = 12; c.lineCap = "butt"; c.beginPath(); c.moveTo(h0[0] + nx * 42, h0[1] + ny * 42); c.lineTo(h0[0] - nx * 42, h0[1] - ny * 42); c.stroke(); c.lineCap = "round"; c.lineWidth = 9; c.beginPath(); c.moveTo(h0[0], h0[1]); c.lineTo(p.hand[0] - ca * 52, p.hand[1] - sa * 52); c.stroke();
            S.beam((k) => { k.moveTo(...h0); k.lineTo(...tip); }, GOLD, 8, hot, "#fffbe8");
            if (after >= 0) {
                const r = seg(after, 0, 900, ease.outExpo); S.beam((k) => k.ellipse(250, -50, 20 + r * 520, 20 + r * 520, 0, 0, TAU), "#f0c04a", 6 * (1 - r) + 1.4, 0.9 * (1 - seg(after, 500, 1100)), "#fff6d4");
                S.flare(250, -60, 0.8 * Math.exp(-after / 190), "#ffd36b", 0.75);
            }
            S.sparks({ t0: HIT - 20, n: 150, x: 230, y: -60, speed: [200, 1500], dir: 0.1, spread: 1.3, cols: ["#fff3b0", "#ffd166", GOLD], seed: 12, life: [400, 1500], grav: 260, w: 3.4 });
        });
        for (let i = 0; i < 80 * S.I; i++) {                        // ash, then gold motes
            const gold = after > 0 && i % 2, sp = 0.03 + 0.06 * hash(i), y = gold ? 520 - ((t * sp * 2 + hash(i + 1) * 1000) % 1040) : -520 + ((t * sp + hash(i + 1) * 1040) % 1040), x = (((hash(i + 2) * 1.2 * S.w + t * 0.05 * (1 + hash(i + 5))) % (S.w * 1.2)) - hw * 1.2);
            S.puff(ctx, x + Math.sin(t * 0.002 + i) * 18, y, 3 + 5 * hash(i + 3), gold ? "#ffdc7a" : "#cdbb98", gold ? 0.9 * clamp(after / 500) : 0.4);
        }
        S.bloom(0.95);
        if (t > 1900) title(S, t);
        S.flash(after >= 0 ? 0.34 * Math.exp(-after / 75) : 0, "#fff2c8"); S.bars = seg(t, 0, 320, ease.out3);
    },
};

/** Wide, thin letters with small feet on a dark band; they breathe in slowly. */
function title(S, t) {
    const { ctx, g } = S, k = seg(t, 1960, 2560, ease.out2), out = 1 - seg(t, 3450, 3720), Y = 18, font = "500 $px Georgia, 'Times New Roman', 'Noto Serif', serif";
    ctx.save(); ctx.globalAlpha = seg(t, 1900, 2200) * out; const b = ctx.createLinearGradient(0, Y - 130, 0, Y + 130); b.addColorStop(0, "rgba(4,3,2,0)"); b.addColorStop(0.28, "rgba(4,3,2,0.86)"); b.addColorStop(0.72, "rgba(4,3,2,0.86)"); b.addColorStop(1, "rgba(4,3,2,0)"); ctx.fillStyle = b; ctx.fillRect(-S.hw, Y - 130, S.w, 260); ctx.restore();
    const txt = S.text.toUpperCase(), chars = [...txt], gap = lerp(14, 24, seg(t, 1960, 3700, ease.out3)); let size = 124;
    const measure = () => { ctx.font = font.replace("$", String(size)); return chars.map((c) => ctx.measureText(c).width); }; let w = measure(), tot = w.reduce((a, v) => a + v, 0) + gap * (chars.length - 1); const mx = S.w * 0.86; if (tot > mx) { size *= mx / tot; w = measure(); tot = w.reduce((a, v) => a + v, 0) + gap * (chars.length - 1); }
    const lg = ctx.createLinearGradient(0, Y - 50, 0, Y + 50); lg.addColorStop(0, "#fff6cf"); lg.addColorStop(0.5, "#ecc85c"); lg.addColorStop(1, "#a97a22");
    for (const c of [ctx, g]) {
        c.save(); c.font = font.replace("$", String(size)); c.textBaseline = "middle"; c.textAlign = "left"; let x = -tot / 2;
        chars.forEach((ch, i) => { const q = seg(t, 1960 + Math.abs(i - chars.length / 2) * 55, 2420 + Math.abs(i - chars.length / 2) * 55, ease.out2); c.globalAlpha = q * out * (c === g ? 0.4 : 1); c.fillStyle = c === g ? "#e6b23c" : lg; c.fillText(ch, x, Y + 4); x += w[i] + gap; }); c.restore();
    }
    const L = Math.min(S.hw * 0.86, tot / 2 + 60) * k; for (const y of [Y - 84, Y + 88]) { const s = ctx.createLinearGradient(-L, 0, L, 0); s.addColorStop(0, rgba(GOLD, 0)); s.addColorStop(0.5, rgba("#ffe49a", out)); s.addColorStop(1, rgba(GOLD, 0)); ctx.fillStyle = s; ctx.fillRect(-L, y, L * 2, 2.4); }
    S.bloom(0.8);
}
