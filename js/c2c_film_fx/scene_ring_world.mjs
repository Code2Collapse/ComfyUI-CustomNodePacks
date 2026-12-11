/** Ring world: a huge band of land arches over a dark lake; a beacon fires and light runs round the whole ring. */
import { TAU, clamp, ease, hash, keys, lerp, poly, rgba, seg } from "./lib.mjs";

const HIT = 1540, CY = 250, SPIRE = 0;
const arch = (a, s) => {                                             // a: 0 = left foot, PI = right foot; s: -1..1 across the band
    const far = Math.sin(a), w = lerp(150, 20, far ** 0.6), rx = 735, ry = 515;
    return [-Math.cos(a) * rx + s * w * 0.55 * Math.cos(a), CY - Math.sin(a) * ry + s * w * 0.42 * (0.35 + far)];
};

export default {
    id: "film-ring-world", dur: 3600, hit: HIT, hold: 75,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const cam = { x: Math.sin(t * 0.0007) * 14, y: keys(t, [[0, 110], [1300, 0, ease.inOut], [HIT, -8], [2300, 6], [3600, -6]]), zoom: keys(t, [[0, 1.12], [1300, 1.02], [HIT + 40, 1.07, ease.in3], [2200, 1]]), roll: keys(t, [[0, 0.02], [1500, 0], [3600, -0.006]]), shake: after >= 0 ? 12 * Math.exp(-after / 130) : 0 };
        const charge = seg(t, 620, HIT, ease.in2), run = seg(t, HIT + 40, HIT + 800, ease.out2), lit = after >= 0 ? 1 : 0;
        S.cam(cam, 0.12, (c) => {
            const g = c.createLinearGradient(0, -620, 0, 330); g.addColorStop(0, "#01020a"); g.addColorStop(0.55, "#06122c"); g.addColorStop(0.85, "#123a63"); g.addColorStop(1, "#3f86ad"); c.fillStyle = g; c.fillRect(-hw - 120, -680, S.w + 240, 1400);
            for (let i = 0; i < 170; i++) S.puff(c, (hash(i) - 0.5) * S.w * 1.15, -620 + hash(i + 400) ** 1.4 * 840, 1.6 + hash(i + 9) ** 4 * 7, i % 5 ? "#dceaff" : "#ffd9b0", 0.35 + 0.5 * hash(i + 3) * (0.7 + 0.3 * Math.sin(t * 0.004 + i)));
            for (let i = 0; i < 7; i++) S.puff(c, -620 + i * 210, -390 + Math.sin(i * 1.7) * 120, 330, i % 2 ? "#3a2a78" : "#15508a", 0.34, 110);
            S.puff(c, 300, -215, 120, "#8fb8e8", 0.5); const mg = c.createLinearGradient(255, -250, 345, -180); mg.addColorStop(0, "#dbe9ff"); mg.addColorStop(0.55, "#5f7ea8"); mg.addColorStop(1, "#0a1a33"); c.fillStyle = mg; c.beginPath(); c.arc(300, -215, 40, 0, TAU); c.fill();   // a moon
        });
        S.cam(cam, 0.35, (c, g) => {                                // the band: sea, land and cloud, darker towards its night side
            const N = 72, up = (i) => (i / N) * Math.PI;
            c.drawImage(S.bake("band", 1800, 900, (b) => {          // painted once: sea, land, cloud from smooth noise
                const M = 420, J = 30, vn = (x, y) => { const a = Math.floor(x), q = Math.floor(y), u = x - a, v = y - q, f = u * u * (3 - 2 * u), h = v * v * (3 - 2 * v), n = (i, j) => hash(i * 17.3 + j * 91.7); return lerp(lerp(n(a, q), n(a + 1, q), f), lerp(n(a, q + 1), n(a + 1, q + 1), f), h); };
                for (let i = 0; i < M; i++) for (let j = 0; j < J; j++) {
                    const a = (i / M) * Math.PI, e = ((i + 1.6) / M) * Math.PI, s = -1 + (j / J) * 2, s2 = s + 2.8 / J, n = vn(i * 0.085, j * 0.13) * 0.6 + vn(i * 0.22 + 50, j * 0.28) * 0.28 + vn(i * 0.6 + 90, j * 0.7) * 0.12, cl = vn(i * 0.05 + 200, j * 0.17 + 9) * 0.6 + vn(i * 0.2, j * 0.34 + 70) * 0.4;
                    const L = (0.3 + 0.75 * Math.sin(a * 0.86 + 0.32)) * (0.8 + 0.2 * Math.cos(s * 1.4)), ld = clamp((n - 0.47) / 0.1), w = clamp((cl - 0.56) / 0.16) * 0.75, col = [38, 98, 156].map((v, q) => lerp(lerp(v, [98, 124, 88][q], ld), [214, 230, 242][q], w));
                    b.fillStyle = `rgb(${col.map((v) => Math.round(v * L)).join(",")})`; b.beginPath(); poly(b, [arch(a, s), arch(e, s), arch(e, s2), arch(a, s2)]); b.fill();
                }
                const fade = b.createLinearGradient(0, -60, 0, 170); fade.addColorStop(0, "rgba(0,0,0,0)"); fade.addColorStop(1, "#000"); b.globalCompositeOperation = "destination-out"; b.fillStyle = fade; b.fillRect(-900, -60, 1800, 520);   // the feet go down into the haze
            }, 0.8), -900, -450, 1800, 900);
            for (let i = 0; i < N; i++) {
                const a = up(i), b = up(i + 1.15), hot = Math.abs(a - Math.PI / 2) / (Math.PI / 2);
                const wave = run >= 1 ? 0.55 : clamp(1 - Math.abs((1 - hot) - (1 - run)) * 9) + (run > 1 - hot ? 0.5 : 0);
                if (lit && wave > 0.02 && arch(a, 0)[1] < 150) for (const [k, al] of [[c, 0.85], [g, 0.6]]) { k.globalAlpha = clamp(wave) * al * clamp((110 - arch(a, 0)[1]) / 170); k.fillStyle = "#67e8ff"; k.beginPath(); poly(k, [arch(a, -1.08), arch(b, -1.08), arch(b, -0.8), arch(a, -0.8)]); k.fill(); k.beginPath(); poly(k, [arch(a, 0.8), arch(b, 0.8), arch(b, 1.08), arch(a, 1.08)]); k.fill(); k.globalAlpha = 1; }
            }
            for (const s of [-1.06, 1.06]) { const eg = c.createLinearGradient(0, -60, 0, 150); eg.addColorStop(0, "rgba(205,232,255,0.7)"); eg.addColorStop(1, "rgba(205,232,255,0)"); c.strokeStyle = eg; c.lineWidth = 2.6; c.beginPath(); for (let i = 0; i <= N; i++) { const p = arch(up(i), s); i ? c.lineTo(...p) : c.moveTo(...p); } c.stroke(); }
        });
        const ridge = (c, par, base, amp, col, seed) => { c.fillStyle = col; c.beginPath(); c.moveTo(-hw - 300, 640); for (let x = -hw - 300; x <= hw + 300; x += 34) { const q = x / 120 + seed, n = Math.sin(q) * 0.5 + Math.sin(q * 2.3 + 1) * 0.28 + Math.sin(q * 5.1) * 0.14 + hash(Math.round(x) + seed) * 0.12; c.lineTo(x, base - amp * (0.5 + n) * (0.35 + 0.65 * clamp((Math.abs(x) - 110) / 420))); } c.lineTo(hw + 300, 640); c.fill(); };
        S.cam(cam, 0.6, (c) => { S.puff(c, 0, 250, hw * 1.3, "#7fc9ee", 0.5, 90); ridge(c, 0.6, 262, 200, "#0c2742", 2); S.puff(c, 0, 290, hw * 1.3, "#5aa5cf", 0.38, 60); });
        S.cam(cam, 1, (c, g) => {
            const w = c.createLinearGradient(0, 268, 0, 560); w.addColorStop(0, "#4f94b8"); w.addColorStop(0.16, "#1b4a70"); w.addColorStop(1, "#030a18"); c.fillStyle = w; c.fillRect(-hw - 300, 268, S.w + 600, 420);      // lake
            for (let i = 0; i < 46; i++) { const y = 274 + (i / 46) ** 1.5 * 250, x = (hash(i) - 0.5) * S.w * 1.1 + Math.sin(t * 0.002 + i) * 22; c.strokeStyle = `rgba(190,232,255,${0.08 + 0.16 * hash(i + 2)})`; c.lineWidth = 1 + i * 0.07; c.beginPath(); c.moveTo(x - 40 - i * 2, y); c.lineTo(x + 40 + i * 2, y); c.stroke(); }
            // the beacon: a split needle with light climbing inside
            const top = 62, al = 0.25 + 0.75 * charge;
            for (const s of [-1, 1]) { c.fillStyle = "#07111f"; c.beginPath(); c.moveTo(SPIRE + s * 52, 300); c.quadraticCurveTo(SPIRE + s * 30, 190, SPIRE + s * 9, top); c.lineTo(SPIRE + s * 7, 170); c.lineTo(SPIRE + s * 18, 300); c.fill(); c.strokeStyle = "rgba(130,205,240,0.75)"; c.lineWidth = 2.5; c.beginPath(); c.moveTo(SPIRE + s * 52, 300); c.quadraticCurveTo(SPIRE + s * 30, 190, SPIRE + s * 9, top); c.stroke(); }
            c.fillStyle = "#050c17"; c.beginPath(); c.ellipse(SPIRE, 302, 190, 22, 0, 0, TAU); c.fill();
            S.beam((k) => { k.moveTo(SPIRE, 290); k.lineTo(SPIRE, lerp(290, top + 20, seg(t, 500, 1250, ease.out2))); }, "#1e9dff", 4 + 5 * charge, al);
            for (let i = 0; i < 4; i++) { const k = ((t * 0.0014 + i / 4) % 1), y = lerp(top, 250, k), r = lerp(26, 190, k) * (1.35 - charge * 0.6); S.beam((q) => q.ellipse(SPIRE, y, r, r * 0.16, 0, 0, TAU), "#2bb8ff", 2.2, charge * (1 - k) * (after < 0 ? 1 : 0)); }
            S.both((k) => S.puff(k, SPIRE, top, 90 + 120 * charge, "#8fe9ff", (after < 0 ? charge : Math.exp(-after / 900)) * 0.9));
            if (after >= 0) {                                       // the shot up to the top of the arch
                const a = after < 60 ? 1 : clamp(1.1 - (after - 60) / 900) , topY = -262;
                S.beam((k) => { k.moveTo(SPIRE, top); k.lineTo(SPIRE, topY); }, "#3cc6ff", 22 * a + 2, a);
                g.globalAlpha = 0.5 * a; g.fillStyle = "#4bd8ff"; g.fillRect(SPIRE - 46, topY, 92, top - topY); g.globalAlpha = 1;
                S.flare(SPIRE, -262, 0.9 * Math.exp(-Math.max(0, after - 60) / 260), "#7fe6ff", 0.75);
                const r = seg(after, 0, 900, ease.outExpo); S.beam((k) => k.ellipse(SPIRE, 300, 120 + r * 1100, 12 + r * 120, 0, 0, TAU), "#59d6ff", 6 * (1 - r) + 0.8, 1 - r);
                S.puff(c, SPIRE, 300, 620, "#59d6ff", 0.5 * a, 70);
                c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 12; i++) S.puff(c, Math.sin(i * 2 + t * 0.01) * 14, 320 + i * 19, 60 + i * 9, "#4bd0ff", 0.3 * a, 8); c.restore();
            }
            for (let i = 0; i < 60 * S.I; i++) { const s = (t * (0.03 + 0.05 * hash(i)) + hash(i + 5) * 600) % 600, x = (hash(i + 1) - 0.5) * 900 * (1 - charge * 0.55 * seg(t, 700, 1500)); S.puff(c, x, 300 - s, 3 + 4 * hash(i + 7), "#8ceaff", 0.7 * (1 - s / 600) * seg(t, 500, 900)); }
        });
        S.cam(cam, 1.5, (c) => { ridge(c, 1.5, 520, 190, "#02060d", 7.3); });
        S.bloom(1);
        if (t > 1700) title(S, t);
        S.flash(after >= 0 ? 0.36 * Math.exp(-after / 70) : 0, "#cdf3ff");
        S.bars = seg(t, 0, 260, ease.out3);
    },
};

function title(S, t) {
    const { ctx, g } = S, k = seg(t, 1720, 2100, ease.out3), out = 1 - seg(t, 3250, 3520), o = { size: 88, track: 2.3, w: 18, cap: "butt" };
    ctx.save(); ctx.globalAlpha = k * out; ctx.translate(0, -86);
    S.puff(ctx, 0, 0, 780, "#020814", 0.75, 130);
    S.word(ctx, { ...o, w: 25, col: "rgba(2,10,24,0.85)" });
    const X = S.w * 0.5, p = seg(t, 1900, 2750, ease.inOut), gr = ctx.createLinearGradient(-X, -60, X, 60), q = clamp(p, 0.06, 0.94);
    gr.addColorStop(0, "#a9dcf5"); gr.addColorStop(q - 0.05, "#a9dcf5"); gr.addColorStop(q, "#ffffff"); gr.addColorStop(q + 0.05, "#a9dcf5"); gr.addColorStop(1, "#a9dcf5"); S.word(ctx, { ...o, col: gr });
    const W = Math.min(420, S.w * 0.3), f = seg(t, 1950, 2700, ease.inOut);      // charge bar
    ctx.fillStyle = "rgba(160,220,250,0.25)"; ctx.fillRect(-W, 84, W * 2, 5); ctx.fillStyle = "#c9f4ff"; ctx.fillRect(-W * f, 84, W * 2 * f, 5);
    ctx.restore();
    g.save(); g.globalAlpha = k * out * 0.36; g.translate(0, -86); S.word(g, { ...o, col: "#2fb4ff" }); g.restore();
    S.bloom(0.9);
}
