/** Sand worm: two riders wait on a ridge at sunset, the thumper beats, the worm breaks the dune and opens its mouth over them. */
import { TAU, clamp, ease, hash, keys, lerp, mix, seg } from "./lib.mjs";
import { closed, crease, drawPart, fbm, field, hide, lump, noise, part, sculpt, shade, skin, aside, barsFor, warm, wide } from "./monster_sculpt.mjs";

const BREAK = 620, HIT = 2060, R = 232, Q = 1.05;                        // the mouth is 2 x R wide
const MX = 190, MY = -118, GY = 190;                                    // mouth centre at rest, sand line of the worm
// lamps: 0 dust glow, 1 low sun from the left and behind, 2 sand light bounced from below
const LAMPS = [
    { d: [-0.2, -0.7, 0.7], c: [0.4, 0.29, 0.22], wrap: 0.5 },
    { d: [-0.86, -0.34, 0.3], c: [1.75, 1.14, 0.58], spec: 0.12, pow: 12, rim: 1.1, shadow: true }];

const top = (x) => 196 - 64 * Math.exp(-(((x + 420) / 300) ** 2)) + 70 * clamp((x + 100) / 900) ** 1.2 + 5 * Math.sin(x / 130);      // the near ridge line

const [BODY, LIPS, TEETH, LAND, RIDGE, DUST] = await (async () => {
    // body: a leaning column of overlapping armour rings
    const B = []; const side = (y) => 244 + 46 * clamp((y + 60) / 400) ** 1.4 + 150 * clamp((y - 130) / 300) ** 2, mid = (y) => 12 + 0.1 * (y + 60);
    for (let i = 0; i <= 24; i++) { const a = Math.PI * (1 - i / 24), n = 1 + 0.02 * hash(i + 70); B.push([mid(-60) + Math.cos(a) * 246 * n, -60 - Math.sin(a) * 214 * n]); }
    for (let y = -50; y <= 440; y += 12) { const f = ((y + 70) / 52) % 1; B.push([mid(y) + side(y) + 15 * Math.sin(Math.PI * f) ** 0.6 + 5 * hash(y + 80), y]); }
    for (let y = 440; y >= -50; y -= 12) { const f = ((y + 60) / 52) % 1; B.push([mid(y) - side(y) - 15 * Math.sin(Math.PI * f) ** 0.6 - 5 * hash(y + 99), y]); } B.push(B[0]);
    const axis = (x, y) => { const u = (x - mid(y)) / side(y); return [u, y - 58 * Math.sqrt(Math.max(0, 1 - u * u)) + 0.05 * x]; };       // ring lines bend with the round body
    const scaly = hide(3.4, 1.8, 13);
    const body = await sculpt({
        box: [-470, -300, 560, 420], q: 0.8, R: 230, fat: 0.85, amp: 26, soft: 2, lamps: LAMPS, mask: (c) => { closed(c, B); c.fill(); },
        relief: (c) => { for (let i = 0; i < 46; i++) lump(c, -220 + hash(i) * 560, -240 + hash(i + 50) * 640, 20 + hash(i + 9) * 50, 12 + hash(i + 4) * 16, 0.1, (hash(i + 2) - 0.45) * 0.9); },
        bump: (x, y) => {
            const [u, v] = axis(x, y), w = v / 52 + (fbm(x / 70, y / 60, 3) - 0.5) * 0.7 + 20, f = w - Math.floor(w), ring = f < 0.2 ? (f / 0.2) ** 0.5 : 1 - ((f - 0.2) / 0.8) ** 1.6 * 0.9;     // every ring hangs over the next one
            const crack = 1 - Math.min(1, Math.abs(fbm(u * 9 + 40 + Math.floor(w) * 3.7, v / 60, 3) - 0.5) * 9);
            return ring * 25 - crack * crack * 9 + scaly(x, y) * 0.8 + fbm(x / 12, y / 34, 3) * 8;
        },
        skin: (c) => { skin(c, "#8b6f55", "#4a3626", "#c0a07a"); c.fillStyle = shade(c, 0, -280, 0, 420, [[0, "rgba(70,48,34,0.5)"], [0.5, "rgba(90,62,42,0)"], [1, "rgba(205,150,95,0.6)"]]); c.fillRect(-400, -400, 900, 1100); },
    });
    // the three lips, shut: seams meet in the middle
    const seams = [-Math.PI / 2 + 0.25, Math.PI / 6 + 0.25, (5 * Math.PI) / 6 + 0.25];
    const lips = await sculpt({
        box: [-R - 30, -R - 30, R + 30, R + 30], q: Q, R: 150, fat: 0.62, amp: 46, soft: 2, lamps: LAMPS,
        mask: (c) => { c.beginPath(); for (let i = 0; i <= 120; i++) { const a = (i / 120) * TAU, r = R * (1.03 + 0.035 * Math.cos(3 * (a - seams[0]) + Math.PI) + 0.018 * (hash(i % 120) - 0.5)); c[i ? "lineTo" : "moveTo"](Math.cos(a) * r, Math.sin(a) * r); } c.closePath(); c.fill(); },
        relief: (c) => { for (const a of seams) { crease(c, [[0, 0], [Math.cos(a) * R * 0.5 + 7, Math.sin(a) * R * 0.5], [Math.cos(a) * R * 1.1, Math.sin(a) * R * 1.1]], 34, -1); } for (const a of seams) lump(c, Math.cos(a + Math.PI / 3) * 120, Math.sin(a + Math.PI / 3) * 120, 100, 80, a, 0.5); },
        bump: (x, y) => { const a = Math.atan2(y, x), r = Math.hypot(x, y); return (1 - Math.abs(fbm(a * 15 + 60, r / 120, 3) - 0.5) * 3.4) * 9 * clamp(r / 60) + scaly(x, y) * 0.55; },
        skin: (c) => { skin(c, "#7d624b", "#3d2b1e", "#b8987a"); lump(c, 0, 0, 120, 120, 0, -0.5); },
    });
    // inside: four rows of fine teeth pointing at the throat, each row darker and deeper
    const ROWS = [[104, 0.98, 0.5, 0.5, 1], [96, 0.95, 0.36, 0.42, 0.62], [84, 0.86, 0.24, 0.34, 0.36], [66, 0.7, 0.14, 0.26, 0.2]];
    const teeth = await field([-R - 4, -R - 4, R + 4, R + 4], 1.25, (x, y) => {
        const r = Math.hypot(x, y) / R, a = Math.atan2(y, x) + Math.PI; if (r > 1.01) return [0, 0, 0, 0];
        for (let l = 0; l < 4; l++) {
            const [n, r0, r1, vary, lum] = ROWS[l], u = (((a + (0.9 - r) * 0.16 * Math.sin(a * 3 + l * 2) + l * 0.03 + TAU) % TAU) / TAU) * n, id = Math.floor(u), m = id + (l + 1) * 400, tip = r1 + vary * (hash(m) - 0.35), w = 0.5 * clamp((r - tip) / (r0 - tip)) ** 0.7, f = u - id - 0.5 - (hash(m + 7) - 0.5) * 0.7 * (1 - w * 2);
            if (r < tip || Math.abs(f) > w) continue;
            const k = clamp((r - tip) / (r0 - tip)), side = 0.62 + 0.5 * (f / (w + 1e-3)) * Math.sin(a + 0.6), root = k > 0.85 ? 1 - (k - 0.85) * 3.2 : 1, b = lum * side * root * (0.72 + 0.45 * (1 - k)) * (0.8 + 0.35 * hash(m + 3)) * (0.86 + 0.28 * noise(x / 2, y / 2)), warmth = 0.78 + 0.2 * k;
            const aa = clamp((w - Math.abs(f)) * r * 9); return [255 * b * aa + 9, 204 * b * warmth * aa + 4, 138 * b * warmth * warmth * aa + 2, 1];
        }
        const g = clamp((r - 0.1) / 0.6) ** 2; return [26 * g + 4, 13 * g + 2, 8 * g + 2, 1];
    });
    // the desert: ranks of dunes, sun side and shadow side, ripples near the camera
    const crest = (l, x) => [-34, -6, 30, 78, 140][l] + [10, 18, 30, 46, 54][l] * (2 * fbm(x / [300, 260, 330, 420, 620][l] + l * 7.3, l * 3.1, 2) - 1) * 1.6 - (l === 4 ? 20 * Math.sin(x / 300) : 0);
    const land = await field([-920, -120, 920, 520], 0.5, (x, y) => {
        const at = (l) => {
            const d = y - crest(l, x); if (d < -1) return l ? at(l - 1) : [232, 148, 84, 0];
            const sl = crest(l, x + 6) - crest(l, x - 6), edge = fbm(x / (90 + l * 50) + d / (60 + l * 40) + l * 5, d / (160 + l * 60) + l, 3), lit = clamp(0.5 + (edge - 0.5) * 5.5 - sl * 0.055), rip = l > 1 ? (noise(x / 26 + fbm(x / 70, y / 40, 2) * 5, (y * (1.5 + (4 - l) * 0.6)) / 4) - 0.5) * 0.2 * clamp(d / 60) : 0;
            const b = clamp(lit * 0.86 + rip + clamp(1 - Math.abs(d) / (3 + l * 1.4)) * 0.6, 0, 1.3), h = [0.82, 0.64, 0.42, 0.2, 0.06][l], col = [lerp(58 + 186 * b, 232, h), lerp(27 + 116 * b, 148, h), lerp(20 + 52 * b, 84, h), 1], k = clamp((d + 1) / 2.4);
            if (k >= 1) return col; const under = l ? at(l - 1) : [232, 148, 84, 0]; return [...mix(under.slice(0, 3), col, k), l ? Math.max(k, under[3]) : k];
        };
        return at(4);
    });
    // the near ridge the riders stand on: dark, with a burning edge
    const ridge = await field([-1000, 100, 1000, 560], 0.6, (x, y) => {
        const d = y - top(x), rip = fbm(x / 150 + y / 60, (y - top(x) * 0.7) / 7 + fbm(x / 90, y / 60, 2) * 4, 2), g = Math.exp(-Math.max(0, d) / 70), b = 0.55 + (rip - 0.5) * 0.14;
        return [58 * b + 120 * g * rip ** 2 * 0.8, 28 * b + 60 * g * rip ** 2 * 0.8, 20 * b + 26 * g * rip ** 2 * 0.8, clamp(d + 0.5)];
    });
    const dust = await field([-400, -200, 400, 200], 0.5, (x, y) => { const v = fbm(x / 110 + fbm(x / 80, y / 70, 3) * 1.8, y / 80 + 4, 5), m = clamp(1.25 - Math.hypot(x / 380, y / 185) * 1.25), s = clamp((v - 0.34) * 2.6) * m, l = clamp((fbm(x / 110 - 0.12 + fbm(x / 80, y / 70, 3) * 1.8, y / 80 + 3.86, 3) - v) * 3 + 0.62); return [150 + 104 * l, 88 + 92 * l, 50 + 60 * l, s ** 1.2]; });
    return [body, lips, teeth, land, ridge, dust];
})();

const sky = (S) => S.bake("sky", 1860, 1060, (c) => {
    c.fillStyle = shade(c, 0, -500, 0, 60, [[0, "#57382f"], [0.35, "#a3603c"], [0.72, "#e39a55"], [1, "#f7c07a"]]); c.fillRect(-930, -530, 1860, 1060);
    S.puff(c, -470, -120, 900, "#ffb45e", 0.6, 520); S.puff(c, -470, -120, 380, "#ffe0a0", 0.9);
    const sg = c.createRadialGradient(-470, -120, 20, -470, -120, 92); sg.addColorStop(0, "#fffaf0"); sg.addColorStop(0.7, "#fff0c8"); sg.addColorStop(1, "#ffdc94"); c.fillStyle = sg; c.beginPath(); c.arc(-470, -120, 92, 0, TAU); c.fill();
    c.fillStyle = "rgba(120,70,52,0.55)"; c.beginPath(); c.arc(520, -330, 46, 0, TAU); c.fill(); c.fillStyle = "rgba(244,178,120,0.5)"; c.beginPath(); c.arc(520, -330, 46, 1.9, 4.6); c.quadraticCurveTo(500, -330, 505, -286); c.fill();      // a moon by day
    for (let i = 0; i < 30; i++) S.puff(c, -900 + hash(i) * 1800, -60 - hash(i + 3) * 230, 280 + 260 * hash(i + 6), i % 2 ? "#ffcf8c" : "#8c5038", 0.16, 10 + 22 * hash(i + 8));   // dust bands
    c.fillStyle = "#b8714a"; c.beginPath(); c.moveTo(930, 40); for (let i = 0; i <= 30; i++) { const x = 930 - i * 26, h = 92 * (1 - i / 31) * (0.75 + 0.5 * hash(i >> 1)) + 8 * hash(i); c.lineTo(x, -26 - h); } c.lineTo(150, 40); c.fill();                                  // far rock wall
});
const cloud = (S, c, x, y, w, h, a, flip = 1) => { if (a <= 0.004) return; const o = c.globalAlpha; c.globalAlpha = o * Math.min(1, a); c.save(); c.translate(x, y); c.scale(flip, 1); c.drawImage(part(S, "dust", DUST), -w, -h, w * 2, h * 2); c.restore(); c.globalAlpha = o; };

/** A desert rider from behind, 100 units tall, feet at 0,0: wrapped head, stillsuit, long cloak in the wind. */
function rider(c, t, seed, o) {
    const w = (k) => Math.sin(t * 0.006 + k + seed), blow = Math.abs(o.blow), ink = "#170c0a";
    c.save(); c.scale(o.s, o.s); c.fillStyle = ink;
    const leg = (x0, x1, kx) => { c.beginPath(); c.moveTo(x0 - 5.5, -50); c.quadraticCurveTo(kx - 6, -26, x1 - 3.6, -5); c.lineTo(x1 - 5, 0); c.lineTo(x1 + 6, 0); c.lineTo(x1 + 3.4, -6); c.quadraticCurveTo(kx + 6, -26, x0 + 6, -50); c.fill(); };
    leg(-4, -11, -9); leg(5, 10, 9);
    c.beginPath(); c.moveTo(-12.5, -80); c.quadraticCurveTo(-11, -62, -9.5, -46); c.lineTo(10, -46); c.quadraticCurveTo(11.5, -64, 13, -80); c.quadraticCurveTo(0, -88, -12.5, -80); c.fill();     // torso
    if (o.staff) { c.strokeStyle = ink; c.lineWidth = 5.4; c.beginPath(); c.moveTo(-11, -78); c.quadraticCurveTo(-21, -66, -24, -56); c.stroke(); c.lineWidth = 1.8; c.beginPath(); c.moveTo(-25, 0); c.lineTo(-24, -112); c.quadraticCurveTo(-25, -119, -31, -117); c.stroke(); c.strokeStyle = "#f0a860"; c.lineWidth = 0.7; c.beginPath(); c.moveTo(-26, -2); c.lineTo(-25, -110); c.stroke(); }
    c.fillStyle = ink; if (o.blow < 0) c.scale(-1, 1);                   // the gust turns the cloak round
    c.beginPath(); c.moveTo(-12, -82); c.quadraticCurveTo(-15, -50, -13 + blow * 3, -10 + w(0)); c.quadraticCurveTo(6 + blow * 14, -4 + w(1) * 3, 16 + blow * 34 + w(2) * 3, -13 + w(1) * 4 - blow * 10); c.quadraticCurveTo(20 + blow * 20, -34 + w(3) * 2, 18 + blow * 9, -54); c.quadraticCurveTo(17, -72, 12, -83); c.quadraticCurveTo(0, -89, -12, -82); c.fill();    // cloak
    c.beginPath(); c.moveTo(-5, -84); c.lineTo(-4.6, -91); c.bezierCurveTo(-9.6, -96, -7.6, -107.4, 0.4, -107.6); c.bezierCurveTo(8.4, -107.2, 9, -97, 5, -91); c.lineTo(6, -84); c.fill();              // head in its wrap
    c.beginPath(); c.moveTo(-6, -90); c.quadraticCurveTo(2, -85, 8, -91); c.quadraticCurveTo(12 + blow * 7, -86 + w(4), 14 + blow * 12, -79 + w(5) * 2); c.quadraticCurveTo(11 + blow * 5, -78 + w(4), 5, -80); c.fill();                                // scarf end
    c.strokeStyle = "#ffb469"; c.lineWidth = 1.5; c.lineCap = "round"; c.beginPath(); c.moveTo(-7.2, -101); c.quadraticCurveTo(-6.6, -107, 0, -107.5); c.moveTo(-6, -84); c.quadraticCurveTo(-12, -83, -13.2, -70); c.quadraticCurveTo(-15, -42, -13 + blow * 3, -11 + w(0)); c.moveTo(-13, -4); c.lineTo(-11, -20); c.stroke();    // sun on the edge
    c.globalAlpha = 0.14; c.lineWidth = 1; c.beginPath(); for (let i = 0; i < 3; i++) { c.moveTo(-5 + i * 6, -78); c.quadraticCurveTo(-6 + i * 8, -44, -4 + i * 9 + blow * (6 + i * 9), -12 + w(i)); } c.stroke(); c.restore();
}

function worm(S, c, t, o) {
    c.save(); c.translate(MX, MY + o.down); c.rotate(o.lean); c.scale(o.s, o.s);
    drawPart(S, c, "wB", BODY, [1, o.sun]);
    c.save(); c.translate(-30, 6); c.rotate(-0.1); c.scale(0.9, 1);      // the mouth looks past the camera to the left
    c.fillStyle = "#0a0504"; c.beginPath(); c.arc(0, 0, R * 0.97, 0, TAU); c.fill();
    const p = o.open, tw = Math.sin(t * 0.012) * 0.012;
    if (p > 0.02) {
        c.save(); c.beginPath(); c.arc(0, 0, R * 0.98, 0, TAU); c.clip(); const z = lerp(0.62, 0.99, p); c.rotate(tw); c.scale(z, z); c.drawImage(part(S, "wT", TEETH), -R - 4, -R - 4, 2 * R + 8, 2 * R + 8); 
        const g = c.createRadialGradient(0, 0, 10, 0, 0, R); g.addColorStop(0, "rgba(6,2,1,0.95)"); g.addColorStop(0.25, "rgba(8,3,2,0.6)"); g.addColorStop(0.5, "rgba(12,5,3,0.1)"); g.addColorStop(1, "rgba(12,5,3,0)"); c.fillStyle = g; c.fillRect(-R - 9, -R - 9, 2 * R + 18, 2 * R + 18); c.restore();
        c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, R * 0.6, R * 0.2, R * 0.9, "#ff9a4a", 0.3 * p); S.puff(c, 0, 0, R * 0.3, "#b0410f", 0.4 * p * (0.7 + 0.3 * Math.sin(t * 0.01))); c.restore();
    }
    const a0 = -Math.PI / 2 + 0.25, hole = (c, g) => { for (let i = 0; i <= 72; i++) { const a = (i / 72) * TAU, r = R * p * (0.87 + 0.012 * Math.sin(a * 11) + (1 - p) * 0.5 * Math.cos(3 * (a - a0)) ** 3) + g; c[i ? "lineTo" : "moveTo"](Math.cos(a) * Math.max(0, r), Math.sin(a) * Math.max(0, r)); } c.closePath(); };
    c.save(); c.beginPath(); c.arc(0, 0, R * 1.5, 0, TAU); hole(c, 0); c.clip("evenodd"); c.scale(1 + 0.09 * p, 1 + 0.09 * p); drawPart(S, c, "wL", LIPS, [1, o.sun]); c.restore();      // three lips part along their seams
    if (p > 0.02) for (const [w, col, g] of [[64, "rgba(16,7,4,0.16)", -6], [46, "rgba(16,7,4,0.18)", -6], [30, "rgba(16,7,4,0.22)", -5], [15, "rgba(16,7,4,0.35)", -3], [9, "rgba(255,180,110,0.13)", 8]]) { c.lineWidth = w; c.strokeStyle = col; c.beginPath(); hole(c, g); c.stroke(); }
    c.restore(); c.restore();
}

/* the word: thin open arcs, very wide */
const ARC = {
    C: [0.86, (c) => { c.moveTo(0.86, 0); c.lineTo(0.5, 0); c.arc(0.5, 0.5, 0.5, -Math.PI / 2, Math.PI / 2, true); c.lineTo(0.86, 1); }],
    O: [1, (c) => { c.moveTo(1, 0.5); c.arc(0.5, 0.5, 0.5, 0, TAU); }],
    M: [1.24, (c) => { for (const x of [0, 0.62]) { c.moveTo(x, 1); c.lineTo(x, 0.31); c.arc(x + 0.31, 0.31, 0.31, Math.PI, 0); c.lineTo(x + 0.62, 1); } }],
    P: [0.8, (c) => { c.moveTo(0, 1); c.lineTo(0, 0); c.lineTo(0.49, 0); c.arc(0.49, 0.31, 0.31, -Math.PI / 2, Math.PI / 2); c.lineTo(0.16, 0.62); }],
    L: [0.78, (c) => { c.moveTo(0, 0); c.lineTo(0, 0.5); c.arc(0.5, 0.5, 0.5, Math.PI, Math.PI / 2, true); c.lineTo(0.78, 1); }],
    E: [0.86, (c) => { ARC.C[1](c); c.moveTo(0.2, 0.5); c.lineTo(0.78, 0.5); }],
    T: [0.9, (c) => { c.moveTo(0, 0); c.lineTo(0.9, 0); c.moveTo(0.45, 0.2); c.lineTo(0.45, 1); }],
    D: [0.86, (c) => { c.moveTo(0, 0); c.lineTo(0.36, 0); c.arc(0.36, 0.5, 0.5, -Math.PI / 2, Math.PI / 2); c.lineTo(0, 1); }],
};
function title(S, t) {
    const k = seg(t, HIT + 330, HIT + 1050, ease.out3), txt = S.text.toUpperCase(), ok = [...txt].every((ch) => ARC[ch]), h = 78;
    const draw = (c, glow) => {
        c.save(); c.translate(0, 300); c.globalAlpha = k; c.strokeStyle = glow ? "#ff9a3c" : "#fff1d8"; c.lineWidth = glow ? 9 : 8.5; c.lineCap = "butt"; c.lineJoin = "miter";
        if (!ok) { S.word(c, { size: 74, track: 4, w: 7, col: c.strokeStyle }); c.restore(); return; }
        const gap = lerp(0.5, 0.8, k), W0 = [...txt].reduce((a, ch) => a + ARC[ch][0] + gap, -gap), s = Math.min(h, (S.w * 0.84) / W0); let x = (-W0 * s) / 2;
        for (const ch of txt) { c.save(); c.translate(x, -s / 2); c.scale(s, s); c.beginPath(); ARC[ch][1](c); c.restore(); c.stroke(); x += (ARC[ch][0] + gap) * s; }
        c.restore();
    };
    draw(S.g, true); S.bloom(0.55); draw(S.ctx, false);
}

export default {
    id: "film-sand-worm", dur: 3900, hit: HIT, hold: 50,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT, T = t / 1000;
        if (!S.baked.has("sky")) warm(S, [[BODY, "wB"], [LIPS, "wL"], [TEETH, "wT"], [LAND, "land"], [RIDGE, "ridge"], [DUST, "dust"]], [sky(S)]);
        const up = keys(t, [[BREAK, 0], [1500, 0.9, ease.out2], [1980, 1, ease.inOut]]), down = lerp(760, 0, up), open = keys(t, [[1500, 0], [1640, 0.1], [HIT + 60, 1, ease.inOut], [3000, 0.93], [3900, 1]]);
        const quake = t > BREAK - 250 ? clamp((t - BREAK + 250) / 300) * Math.exp(-Math.max(0, t - 1500) / 500) : 0, blast = after > 0 ? Math.exp(-after / 500) : 0;
        const cam = { x: aside(S, 0.4) + keys(t, [[0, -120], [1500, 0], [3900, 26]]), y: keys(t, [[0, 46], [BREAK, 40], [1700, -26], [3900, -10]]), zoom: keys(t, [[0, 1.16], [BREAK, 1.12], [1650, 1], [HIT + 120, 1.05, ease.out3], [3900, 1.1]]), roll: keys(t, [[0, 0.004], [1500, -0.012], [3900, 0.006]]), shake: quake * 7 + blast * 10 };
        ctx.fillStyle = "#6b3f2c"; ctx.fillRect(-hw, -500, S.w, 1000);
        S.cam(cam, 0.25, (c, g) => { wide(S, c, sky(S), -930, -530, 1860, 1060); S.puff(g, -470, -120, 190, "#ffb765", 0.4); });
        S.cam(cam, 0.6, (c) => {
            wide(S, c, part(S, "land", LAND), -920, -120, 1840, 640);
            const k = seg(t, 0, BREAK + 40, ease.in2);                    // worm sign: a wall of sand runs in from the horizon
            if (t < BREAK + 500) { const x = lerp(720, MX + 10, k), y = lerp(6, 120, k), s = lerp(0.2, 1, k), a = 1 - seg(t, BREAK, BREAK + 500); for (let i = 0; i < 6; i++) cloud(S, c, x + i * 74 * s, y - 20 * s - i * 9 * s, (190 - i * 12) * s, (74 + 20 * Math.sin(t * 0.02 + i)) * s, a * (0.95 - i * 0.12), i % 2 ? 1 : -1); }
        });
        S.cam(cam, 0.9, (c) => {
            if (t > BREAK - 60) {
                const b = t - BREAK;
                for (let i = 0; i < 7; i++) cloud(S, c, MX + (i - 3) * 120, GY - 90 * up - 30, 330, 190 + 40 * Math.sin(i), up * 0.85 * (1 - 0.4 * seg(t, 2400, 3900)), i % 2 ? 1 : -1);      // dust behind
                c.save(); c.beginPath(); c.rect(-1100, -900, 2200, 900 + GY + 40); c.clip(); worm(S, c, t, { down, lean: keys(t, [[BREAK, 0.16], [1500, 0.05], [HIT, -0.07], [3900, -0.1]]) + Math.sin(T * 2.4) * 0.008, s: keys(t, [[BREAK, 0.9], [1600, 1], [HIT + 80, 1.1], [3900, 1.17]]), open, sun: 0.9 }); c.restore();
                const mk = clamp(b / 500) ** 0.6, mh = 66 * mk, mw = 430 + 160 * mk;
                c.fillStyle = shade(c, MX - mw, 0, MX + mw, 0, [[0, "rgba(212,140,82,0)"], [0.16, "rgba(224,152,88,0.95)"], [0.42, "#c07a48"], [0.62, "#7a4329"], [0.88, "rgba(120,68,42,0.9)"], [1, "rgba(150,90,56,0)"]]); c.beginPath(); c.moveTo(MX - mw, GY + 46); for (let i = 0; i <= 40; i++) { const u = i / 20 - 1; c.lineTo(MX + u * mw, GY + 46 - mh * (1 - u * u) ** 0.8 * (0.86 + 0.28 * noise(u * 5 + 9, 3)) - 4 * Math.sin(u * 16 + T * 5) * mk); } c.lineTo(MX + mw, GY + 130); c.lineTo(MX - mw, GY + 130); c.fill();
                // sand pours off the body
                c.save(); c.lineCap = "round"; const fall = clamp(1.15 - seg(t, 1500, 3300) * 0.8);
                for (let i = 0; i < 120; i++) { const u = hash(i) * 2 - 1, v = (t * 0.0013 * (0.7 + 0.6 * hash(i + 4)) + hash(i + 8)) % 1, x = MX + 20 + u * (238 + 60 * v), y0 = MY + down - 40 - 130 * Math.sqrt(1 - u * u * 0.9) + v * v * 430, L = 14 + 60 * v; if (y0 > GY + 20) continue; c.strokeStyle = `rgba(${236 - 60 * hash(i + 2)},${172 - 50 * hash(i + 2)},108,${0.4 * fall * (1 - v)})`; c.lineWidth = 0.8 + 4 * hash(i + 6) ** 2; c.beginPath(); c.moveTo(x, y0); c.lineTo(x + u * 8, Math.min(GY + 30, y0 + L)); c.stroke(); }
                c.restore();
                for (const [n, col] of [[110, "#9a5c34"], [100, "#d79a5c"], [60, "#5f3521"]]) { c.fillStyle = col; c.beginPath(); for (let i = 0; i < n; i++) { const h = hash(i + n), q = b / 1000 - 0.25 * hash(i * 3 + n), vx = (h - 0.5) * 1150, vy = -420 - 900 * hash(i + n * 2) * (1 - Math.abs(h - 0.5)), x = MX + vx * q + (h - 0.5) * 300, y = GY + vy * q + 900 * q * q, r = 1.2 + 5 * hash(i + 5) ** 3; if (q < 0 || y > GY + 24) continue; const vv = vy + 1800 * q, l = Math.hypot(vx, vv) || 1, ax = vx / l, ay = vv / l, L = r * 1.7; c.moveTo(x + ax * L, y + ay * L); c.lineTo(x - ay * r * 0.7, y + ax * r * 0.8); c.lineTo(x - ax * L * 1.5, y - ay * L * 1.5); c.lineTo(x + ay * r * 0.8, y - ax * r * 0.6); c.closePath(); } c.fill(); }     // clods
                for (let i = 0; i < 11; i++) { const k = clamp(b / 700), s = (i - 5) / 5; cloud(S, c, MX + 30 + s * (200 + 280 * k) + Math.sin(T * 1.4 + i) * 12, GY + 16 - (1 - s * s) * 60 * k - 12 * Math.sin(T * 2 + i * 2), 210 + 90 * k, 84 + 62 * k, 0.95 * clamp(b / 160) * (1 - 0.25 * seg(t, 2600, 3900)), i % 2 ? 1 : -1); }   // dust in front
            }
        });
        // breath of the desert: a gust of sand rolls from the mouth over the ridge
        if (after > -80) S.cam(cam, 1, (c) => { for (let i = 0; i < 9; i++) { const k = (after + 80) / 1500 - i * 0.05; if (k <= 0 || k > 1) continue; cloud(S, c, MX - 120 - k * 900, 60 + (i - 4) * 26 + 70 * k, 190 + 420 * k, 90 + 150 * k, 0.6 * (1 - k) * clamp(k * 6), i % 2 ? 1 : -1); } });
        const blow = 0.5 + 0.18 * Math.sin(T * 3) + 0.5 * quake - 2.1 * seg(after, 60, 260, ease.out2) * (1 - seg(after, 900, 1700)) ;
        S.cam(cam, 1.15, (c) => {
            const thump = Math.max(0, Math.sin(T * 9)) * (t < 1500 ? 1 : 0);
            c.save(); c.translate(-330, 138); c.fillStyle = "#170c0a"; c.fillRect(-3, -62 - thump * 9, 6, 24); c.fillRect(-6, -44, 12, 44); c.fillRect(-10, -66 - thump * 9, 20, 5); c.fillStyle = "#ffb469"; c.fillRect(-6.5, -44, 1.6, 42); c.restore();    // the thumper
            c.save(); c.translate(-452, 137); rider(c, t, 0, { s: 1.12, blow: Math.max(-1.2, blow), staff: true }); c.restore();
            c.save(); c.translate(-532, 143); rider(c, t, 2, { s: 1.0, blow: Math.max(-1.2, blow * 0.9) }); c.restore();
            const rw = Math.max(960, hw + 60), line = () => { c.beginPath(); for (let x = -rw; x <= rw; x += 16) c[x > -rw ? "lineTo" : "moveTo"](x, top(x) + 1.5); };
            if (hw > 820) { line(); c.lineTo(rw, 560); c.lineTo(-rw, 560); c.fillStyle = "#24120c"; c.fill(); }
            c.drawImage(part(S, "ridge", RIDGE), -1000, 100, 2000, 460);
            line(); c.lineWidth = 9; c.strokeStyle = "rgba(255,150,70,0.22)"; c.stroke(); c.lineWidth = 3.4; c.strokeStyle = shade(c, -960, 0, 960, 0, [[0, "#e8954e"], [0.28, "#ffd08a"], [0.6, "#d98345"], [1, "#8a4a2a"]]); c.stroke();
            c.save(); c.strokeStyle = "rgba(255,206,140,0.5)"; c.lineCap = "round";                       // sand smokes off the crest
            for (let i = 0; i < 60; i++) { const v = (t * 0.0009 * (0.6 + hash(i)) + hash(i + 3)) % 1, x0 = -900 + hash(i + 5) * 1500, x = x0 + v * 190, y = top(x) - 2 - v * 26 * hash(i + 1); c.globalAlpha = Math.sin(v * Math.PI) * 0.6; c.lineWidth = 1 + 1.4 * hash(i + 7); c.beginPath(); c.moveTo(x, y); c.lineTo(x + 16 + 20 * hash(i), y - 3); c.stroke(); }
            c.restore();
        });
        ctx.save(); ctx.globalCompositeOperation = "lighter"; for (let i = 0; i < 46; i++) { const v = (t * 0.00035 * (0.5 + hash(i)) + hash(i + 11)) % 1; S.puff(ctx, hw - v * S.w, -380 + hash(i + 2) * 760 + 24 * Math.sin(T * 2 + i), 2 + 5 * hash(i + 4) ** 2, "#ffd9a0", 0.55); } ctx.restore();     // motes
        ctx.fillStyle = shade(ctx, 0, 190, 0, 420, [[0, "rgba(14,6,4,0)"], [1, "rgba(14,6,4,0.72)"]]); ctx.globalAlpha = seg(t, HIT + 150, HIT + 700); ctx.fillRect(-hw, 190, S.w, 320); ctx.globalAlpha = 1;
        S.bloom(0.8); if (t > HIT + 330) title(S, t);
        S.bars = barsFor(S, 0.75, 360); S.grainA = 0.055;
    },
};
