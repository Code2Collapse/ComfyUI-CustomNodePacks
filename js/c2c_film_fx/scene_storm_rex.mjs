/** Storm rex: thuds ring through a cup of water, then the tyrannosaur steps past the torch gate into the jeep lights and roars. */
import { TAU, clamp, ease, hash, keys, lerp, poly, rgba, rng, seg } from "./lib.mjs";
import { blob, carve, closed, crease, drawPart, fbm, field, fuse, heavy, lump, noise, part, scales, sculpt, shade, skin, aside, barsFor, warm, wide } from "./monster_sculpt.mjs";

const CUT = 820, HIT = 2020, THUDS = [140, 560], STEP = 1330, END = 3230, Q = 1.25;

/* ---------- the animal, side view, looking left. Units: the skull is about 560 long. ---------- */
// How much of the headlights arrives: full on the snout and the jaws, almost nothing on the back of the skull and the neck.
const beamOn = (x, y) => { const d = Math.hypot((x + 230) / 430, (y - 70) / 300); return 0.03 + 0.97 * clamp(1.22 - d) ** 1.7; };
// lamps: 0 storm sky (a thin cold edge, else near black), 1 headlights (low left), 2 lightning behind
const LAMPS = [
    { d: [0.2, -0.86, 0.34], c: [0.1, 0.145, 0.21], wrap: 0.2, spec: 0.5, pow: 22, rim: 1.3 },
    { d: [-0.8, 0.3, 0.46], c: [1.75, 1.56, 1.24], spec: 0.42, pow: 34, shadow: true, mul: beamOn },
    { d: [0.36, -0.9, 0.04], c: [0.62, 0.9, 1.3], spec: 0.7, pow: 16, rim: 2.1, shadow: true }];
const SKULL = [[-290, 44], [-314, 20], [-320, -24], [-312, -72], [-288, -106], [-244, -122], [-190, -124], [-138, -132], [-100, -146], [-70, -174], [-34, -192], [2, -184], [28, -166], [60, -164], [104, -176], [152, -168], [198, -138], [224, -84], [216, 0], [186, 64], [142, 100], [92, 94], [48, 70], [0, 66], [-58, 70], [-118, 56], [-176, 46], [-232, 58], [-268, 62], [-290, 44]];
const JAW = [[150, 0], [84, 14], [20, 40], [-60, 52], [-130, 48], [-200, 40], [-250, 36], [-280, 46], [-292, 78], [-282, 112], [-246, 134], [-180, 138], [-110, 146], [-40, 162], [30, 178], [98, 172], [160, 128], [184, 56], [150, 0]];
const NECK = [[170, -70, 104, 330, -10, 140, -20, -10], [330, -10, 140, 620, 190, 290, -10, -40], [620, 190, 290, 900, 420, 420, -40, -40], [150, 70, 74, 240, 250, 96, 0, 10], [240, 250, 96, 300, 480, 170, 10, 0], [300, 480, 170, 330, 760, 260, 0, 0],
    [170, -20, 46, 330, 190, 60, 74, 110], [330, 190, 60, 470, 420, 90, 110, 120], [190, -130, 46, 420, -90, 74, 30, 60], [420, -90, 74, 640, 40, 120, 60, 120], [560, 250, 150, 640, 480, 190, 150, 130], [150, 90, 34, 200, 250, 40, 60, 60]];
/** One tooth: [x, y, length, width, lean]. Curved backwards, worn, stained at the root. */
const tooth = (c, [x, y, l, w, lean], s) => { c.moveTo(x - w / 2, y - s * 14); c.bezierCurveTo(x - w * 0.62, y + s * l * 0.3, x - w * 0.2 + lean * 0.3, y + s * l * 0.75, x + lean, y + s * l); c.bezierCurveTo(x + w * 0.5 + lean * 0.5, y + s * l * 0.7, x + w * 0.62, y + s * l * 0.3, x + w / 2, y - s * 14); c.closePath(); };
const TOP = [[-284, 48, 34, 15, 8], [-264, 54, 46, 18, 12], [-240, 56, 40, 19, 14], [-213, 50, 66, 23, 22], [-183, 44, 82, 25, 28], [-152, 46, 60, 23, 22], [-124, 52, 74, 24, 26], [-95, 60, 48, 21, 20], [-68, 65, 54, 19, 22], [-44, 67, 34, 17, 15], [-22, 65, 36, 14, 15], [-3, 63, 20, 12, 10], [13, 64, 22, 11, 9]];
const LOW = [[-270, 52, 30, 15, 7], [-248, 44, 46, 18, 12], [-222, 44, 38, 19, 13], [-195, 47, 60, 22, 20], [-166, 50, 46, 20, 16], [-139, 53, 54, 20, 19], [-111, 55, 34, 18, 14], [-86, 56, 42, 16, 15], [-62, 55, 26, 15, 10], [-40, 52, 30, 13, 11], [-20, 47, 18, 11, 7]];
const teeth = (row, s) => sculpt({
    box: s < 0 ? [-310, -50, 40, 90] : [-310, 10, 40, 150], q: Q, R: 8, fat: 1.2, soft: 1, ao: 0.03, lamps: LAMPS,
    mask: (c) => {                                                          // the gum and the teeth that sit in it
        c.lineWidth = 17; c.strokeStyle = "#000"; c.beginPath(); row.forEach((t, i) => c[i ? "lineTo" : "moveTo"](t[0], t[1] - s * 7)); c.stroke();
        c.beginPath(); row.forEach((t) => tooth(c, t, s)); c.fill();
    },
    relief: (c) => { for (const t of row) lump(c, t[0], t[1] - s * 3, t[3] * 0.5, 8, 0, 0.8); }, amp: 7,
    skin: (c) => {
        c.fillStyle = "#4a1c18"; c.fillRect(-400, -200, 800, 500);
        row.forEach((t, i) => { const [x, y, l] = t, o = 0.75 + 0.25 * hash(i * 5 + s); c.fillStyle = shade(c, 0, y - s * 2, 0, y + s * l, [[0, "#3a2213"], [0.22, "#7d6038"], [0.6, rgba("#d9c69a", 1)], [1, "#f1e8d2"]]); c.globalAlpha = o; c.beginPath(); tooth(c, t, s); c.save(); c.clip(); c.fillRect(x - 40, s > 0 ? y - 3 : y - l - 4, 90, l + 7); c.restore(); }); c.globalAlpha = 1;
    },
    bump: (x, y) => noise(x / 1.6, y / 20) * 1.1, wet: () => 1.6,
});
/** Hide of the rex: fine pebbles everywhere, bigger plates only where plates(x, y) says so, and soft wrinkles. */
const pebbles = (plates, wr) => (x, y) => {
    const k = plates(x, y), w = wr(x, y), f = scales(x / 4.6 + 40, y / 4.2), n = fbm(x / 34, y / 30, 3);
    let v = f * (0.75 + 0.5 * n) * (1 - 0.5 * k) + (fbm(x / 24 + 8, y / 24) - 0.5) * 5;
    if (k > 0.02) v += k * 3.4 * scales(x / 13, y / 11);
    if (w > 0.02) { const u = fbm((x * 0.93 + y * 0.36) / 15 + 30, (y * 0.93 - x * 0.36) / 60 + 9, 3), r = 1 - Math.min(1, Math.abs(u - 0.5) * 7); v -= w * 7 * r * r; }
    return v;
};
/** Rain on skin: streams that run down and leave dry patches between them. */
const runs = (x, y) => { const u = noise(x / 9 + 3 * noise(x / 40, y / 50), y / 120 + 7); return 0.35 + 2.6 * clamp((u - 0.56) * 5) + 0.9 * clamp((fbm(x / 60 + 2, y / 60 + 4, 2) - 0.46) * 5); };
const hideTone = (c) => {
    skin(c, "#5d4a38", "#2c2117", "#82704f");
    for (let i = 0; i < 17; i++) { const x = -250 + i * 58 + hash(i) * 22; c.strokeStyle = `rgba(22,15,10,${0.2 + 0.2 * hash(i + 3)})`; c.lineWidth = 12 + 16 * hash(i + 5); c.beginPath(); c.moveTo(x, -230); c.quadraticCurveTo(x + 16, -120, x + 30 + 30 * hash(i + 8), -40 + 60 * hash(i + 2)); c.stroke(); }     // faint bands over the back
};

const [REX_TOP, REX_JAW, REX_NECK, REX_FANGS, REX_LOW, REX_CHEEK, STORM] = await (async () => {
    const top = await sculpt({
        box: [-335, -210, 240, 115], q: Q, amp: 30, fat: 0.8, melt: 30, lamps: LAMPS, wet: runs, mask: (c) => { closed(c, SKULL); c.fill(); },
        form: [[-110, -40, 100, 70, -40, 112, -14, 0], [-250, -32, 72, -110, -42, 92, 0, 4], [-280, 14, 40, -60, 34, 36, 34, 52], [-285, -84, 26, -110, -108, 26, 18, 34],       // core, snout, upper lip, nose ridge
            [-96, -126, 20, -44, -160, 27, 62, 70, 12], [-44, -160, 27, 14, -150, 21, 70, 60, 12], [22, -142, 22, 60, -76, 24, 60, 64, 12], [-96, 10, 26, 96, 24, 34, 62, 82, 16],        // tear-bone ridge, brow, behind the eye, cheek bone
            [120, -70, 70, 150, 50, 66, 52, 60, 24], [60, -130, 46, 180, -120, 56, 20, 10], [180, -60, 80, 200, 30, 74, 0, 10], [-160, -84, 24, -100, -60, 20, 44, 40, 14]],          // jaw muscle, skull roof, back of the head
        relief: (c) => {
            lump(c, -118, -62, 46, 25, -0.3, -0.75); lump(c, -10, -110, 34, 24, 0.05, -0.95); lump(c, 92, -74, 30, 48, 0.25, -0.55);      // the hollow in front of the eye, the socket, the window behind it
            lump(c, -288, -56, 17, 10, -0.7, -1); lump(c, -286, -55, 11, 7, -0.7, -1); lump(c, -280, -74, 22, 9, -0.2, 0.5);                // nostril and its rim
            crease(c, [[-300, 30], [-240, 40], [-176, 28], [-112, 36], [-52, 52], [20, 52], [90, 66]], 9, -0.5);                              // lip
            crease(c, [[-40, -90], [-18, -80], [10, -82], [34, -94]], 5, -0.6); crease(c, [[-46, -78], [-16, -66], [20, -70], [44, -86]], 5, -0.45); // bags under the eye
            for (let i = 0; i < 9; i++) lump(c, -262 + i * 20, -108 - (i > 5 ? (i - 5) * 5 : 0) - 4 * hash(i), 8 + hash(i) * 6, 6 + hash(i + 4) * 4, 0, 0.35 + 0.3 * hash(i + 9));
            for (let i = 0; i < 7; i++) lump(c, -92 + i * 15, -140 - 22 * Math.sin((i / 6) * 2.4), 9, 7, 0.3, 0.4);                              // rough horn of the brow
        },
        bump: pebbles((x, y) => clamp((-y - 96) / 40) * clamp((x + 130) / 60) + clamp((x - 80) / 90) * 0.6, (x, y) => clamp((x + 40) / 120) * clamp((y + 50) / 70) * 0.9 + 0.12),
        skin: (c) => { hideTone(c); c.fillStyle = shade(c, 0, -190, 0, 70, [[0, "rgba(18,12,8,0.72)"], [0.5, "rgba(18,12,8,0.1)"], [1, "rgba(150,128,92,0.3)"]]); c.fillRect(-400, -300, 900, 600); lump(c, -10, -108, 40, 28, 0.1, -0.85); lump(c, -118, -62, 46, 25, -0.3, -0.4); c.strokeStyle = "rgba(40,14,10,0.55)"; c.lineWidth = 8; c.beginPath(); c.moveTo(-300, 50); c.quadraticCurveTo(-240, 62, -176, 46); c.quadraticCurveTo(-110, 56, 0, 68); c.stroke(); },
    });
    const jaw = await sculpt({
        box: [-300, 5, 195, 190], q: Q, amp: 20, fat: 0.85, melt: 22, lamps: LAMPS, wet: runs, mask: (c) => { closed(c, JAW); c.fill(); },
        form: [[-246, 84, 46, -80, 98, 50, 0, 10], [-80, 98, 50, 90, 104, 72, 10, 10], [-256, 66, 24, -20, 72, 22, 34, 46], [90, 80, 60, 150, 50, 50, 40, 30], [-250, 106, 26, -226, 112, 24, 30, 24]],
        relief: (c) => { crease(c, [[-290, 62], [-200, 62], [-100, 70], [0, 64], [90, 42]], 8, -0.5); for (let i = 0; i < 6; i++) lump(c, -240 + i * 34, 120 + i * 4, 15, 9, 0.1, 0.3); },
        bump: pebbles((x, y) => 0.3 * clamp((y - 110) / 40), (x, y) => clamp((x + 60) / 120) + 0.25 * clamp((y - 90) / 40)),
        skin: (c) => { hideTone(c); c.fillStyle = "rgba(150,128,94,0.32)"; c.fillRect(-400, 0, 900, 300); c.strokeStyle = "rgba(40,14,10,0.6)"; c.lineWidth = 9; c.beginPath(); c.moveTo(-285, 44); c.quadraticCurveTo(-120, 50, 60, 24); c.stroke(); },
    });
    const ttop = await teeth(TOP, 1), tlow = await teeth(LOW, -1);
    const cheek = await sculpt({                                            // skin that stretches between the jaws when they open
        box: [-10, -60, 110, 60], q: 1, R: 46, fat: 0.35, amp: 14, lamps: LAMPS, wet: () => 2, mask: (c) => { c.beginPath(); c.moveTo(0, -58); c.quadraticCurveTo(46, 0, 0, 58); c.lineTo(108, 58); c.lineTo(108, -58); c.closePath(); c.fill(); },
        relief: (c) => { for (let i = 0; i < 6; i++) crease(c, [[8 + i * 16, -60], [34 + i * 13, 0], [8 + i * 16, 60]], 6, i % 2 ? 0.5 : -0.6); }, bump: (x, y) => scales(x / 4, y / 9) * 0.8,
        skin: (c) => { c.fillStyle = shade(c, 10, 0, 100, 0, [[0, "#6b2a22"], [0.4, "#5a3526"], [1, "#3c2c20"]]); c.fillRect(-60, -100, 300, 220); },
    });
    const neck = await sculpt({
        box: [60, -200, 900, 620], q: 0.75, amp: 40, fat: 0.8, melt: 34, round: 22, soft: 3, lamps: LAMPS.map((l, i) => (i === 1 ? { ...l, c: [1.2, 1.02, 0.78], mul: (x, y) => 0.9 * clamp(1.05 - Math.hypot((x - 90) / 300, (y - 190) / 330)) ** 1.5 } : l)), wet: runs,
        form: NECK, mask: (c) => { blob(c, NECK); },
        relief: (c) => { for (let i = 0; i < 6; i++) crease(c, [[90 + i * 26, 70 + i * 60], [190 + i * 30, 100 + i * 62], [270 + i * 34, 60 + i * 60]], 14, -0.35); lump(c, 400, 90, 190, 60, 0.6, -0.5); },
        bump: pebbles((x, y) => clamp((-y + 40 + x * 0.25) / 120) * 0.9, (x, y) => clamp((y + 40) / 120)),
        skin: (c) => { hideTone(c); c.fillStyle = "rgba(20,14,10,0.35)"; c.fillRect(-100, -300, 1200, 1200); },
    });
    const storm = await field([-900, -500, 900, 200], 0.3, (x, y) => {
        const w = fbm(x / 260, y / 120, 3), v = fbm(x / 190 + w * 2.2, y / 95 + w * 1.6, 5), h = clamp((y + 500) / 700), l = clamp((v - 0.36) * 2.3) ** 1.5 * (0.35 + h);
        return [7 + 40 * l + 8 * h, 12 + 66 * l + 17 * h, 22 + 96 * l + 28 * h, 1];
    });
    // the back of the head fades into the neck, the back of the jaw into the throat
    return [fuse([top], (x, y) => (x < 130 ? 1 : 1 - ease.inOut(clamp((x - 130 + Math.max(0, -y - 60) * 0.3) / 80)))), fuse([jaw], (x) => 1 - ease.inOut(clamp((x - 110) / 70))), neck, ttop, tlow, cheek, storm];
})();

/* ---------- shot A: the cup on the dashboard ---------- */
/** A light out of focus: nearly even, a little brighter at the rim, with a soft edge. */
const disc = (S, col) => S.bake("disc" + col, 200, 200, (b) => { const g = b.createRadialGradient(0, 0, 0, 0, 0, 98); [[0, 0.62], [0.5, 0.66], [0.72, 0.8], [0.82, 0.7], [0.92, 0.22], [1, 0]].forEach(([k, a]) => g.addColorStop(k, rgba(col, a))); b.fillStyle = g; b.fillRect(-100, -100, 200, 200); }, 0.8);
function cup(S, t) {
    const hit = THUDS.reduce((a, s) => a + (t > s ? Math.exp(-(t - s) / 110) : 0), 0), cam = { zoom: 1.04 + t * 0.00009, shake: hit * 9, roll: -0.015 };
    const oval = (c, x, y, rx, ry, a = 0, b = TAU) => { c.beginPath(); c.ellipse(x, y, rx, ry, 0, a, b); };
    S.cam(cam, 1, (c, g) => {
        wide(S, c, S.bake("cabin", 1840, 1060, (b) => {
            b.fillStyle = shade(b, 0, -500, 0, 150, [[0, "#060b14"], [1, "#1d3347"]]); b.fillRect(-920, -530, 1840, 1060);
            S.puff(b, -380, -60, 520, "#3f6d8c", 0.5, 300); S.puff(b, 420, -20, 460, "#2d5570", 0.5, 300);
            b.filter = "blur(9px)"; for (const s of [-1, 1]) { b.fillStyle = "#0b151c"; b.fillRect(-40 + s * 300 - 60, -330, 120, 500); } b.fillStyle = "#101c24"; b.fillRect(-400, -300, 720, 90); b.fillStyle = "#0a1319"; b.fillRect(-300, -190, 520, 360);   // the gate, out of focus
            for (let i = 0; i < 60; i++) { b.fillStyle = `rgba(4,9,13,${0.35 + hash(i + 8) * 0.4})`; b.beginPath(); b.ellipse((i % 2 ? 1 : -1) * (420 + hash(i) * 520), 60 - hash(i + 5) * 190, 24 + hash(i + 1) * 70, 12 + hash(i + 2) * 36, hash(i + 3) * 3, 0, TAU); b.fill(); } b.filter = "none";
            b.filter = "blur(7px)"; b.strokeStyle = "#04070b"; b.lineWidth = 26; b.beginPath(); b.moveTo(-900, -330); b.lineTo(900, -300); b.stroke(); b.filter = "none";
        }, 0.5), -920, -530, 1840, 1060);
        c.globalCompositeOperation = "lighter";                        // lamps out of focus: soft discs, each with its own brightness
        for (const [x, y, r, col, a] of [[-590, -84, 92, "#ffb765", 0.5], [-486, -62, 58, "#ffd9a0", 0.22], [540, -112, 84, "#ff5a36", 0.4], [636, -98, 48, "#ff5a36", 0.2], [-350, -290, 104, "#ff8a2e", 0.62], [262, -300, 88, "#ff8a2e", 0.4], [-196, -120, 30, "#8fc4e6", 0.14], [390, -30, 36, "#ffc98a", 0.14]]) {
            const f = 0.9 + 0.1 * Math.sin(t * 0.017 + x); c.globalAlpha = a * f; c.drawImage(disc(S, col), x - r * 1.2, y - r * 1.2, r * 2.4, r * 2.4); c.globalAlpha = 1; S.puff(c, x, y, r * 3.2, col, a * 0.4); S.puff(g, x, y, r, col, a * 0.35);
        }
        c.globalCompositeOperation = "source-over";
        for (let i = 0; i < 70; i++) {                                // drops run down the windscreen
            const x = (hash(i) - 0.5) * 1800, sp = hash(i + 2) > 0.72 ? 0.34 : 0.012, y = ((hash(i + 5) * 760 + t * sp * (0.5 + hash(i + 7))) % 760) - 520, r = 3 + hash(i + 9) * 7;
            c.fillStyle = "rgba(6,12,20,0.5)"; oval(c, x, y - 1, r, r * 1.25); c.fill(); c.fillStyle = `rgba(190,220,240,${0.25 + 0.4 * hash(i + 1)})`; oval(c, x, y + r * 0.45, r * 0.62, r * 0.5); c.fill();
            if (sp > 0.1) { c.strokeStyle = "rgba(150,190,215,0.16)"; c.lineWidth = r * 0.9; c.beginPath(); c.moveTo(x, y - 10); c.lineTo(x + 3, y - 130); c.stroke(); }
        }
        c.fillStyle = shade(c, 0, 120, 0, 520, [[0, "#33414b"], [0.06, "#141b21"], [1, "#040608"]]); const dw = Math.max(940, S.hw + 80); c.beginPath(); c.moveTo(-dw, 170); c.quadraticCurveTo(0, 90, dw, 170); c.lineTo(dw, 540); c.lineTo(-dw, 540); c.fill();
        c.globalCompositeOperation = "lighter"; S.puff(c, -420, 200, 420, "#ffb765", 0.2, 60); S.puff(c, 470, 200, 360, "#ff5a36", 0.16, 50); c.globalCompositeOperation = "source-over";
        // clear plastic cup, seen from a little above
        const X = 10, Y = -60, RX = 218, RY = 92, by = 318, bx = 150;
        c.fillStyle = "rgba(0,0,0,0.6)"; oval(c, X + 30, by + 14, 240, 46); c.fill();
        const body = () => { c.beginPath(); c.moveTo(X - RX, Y); c.lineTo(X - bx, by); c.ellipse(X, by, bx, 50, 0, Math.PI, 0, true); c.lineTo(X + RX, Y); c.ellipse(X, Y, RX, RY, 0, 0, Math.PI); c.closePath(); };
        body(); c.fillStyle = shade(c, X - RX, 0, X + RX, 0, [[0, "rgba(160,205,230,0.75)"], [0.07, "rgba(40,70,90,0.75)"], [0.3, "rgba(26,48,64,0.7)"], [0.55, "rgba(62,100,122,0.6)"], [0.86, "rgba(20,38,52,0.75)"], [0.95, "rgba(255,190,120,0.75)"], [1, "rgba(120,160,185,0.7)"]]); c.fill();
        c.save(); body(); c.clip();
        for (let i = 0; i < 5; i++) { const k = 0.36 + i * 0.15; c.strokeStyle = `rgba(200,230,245,${i === 1 ? 0.22 : 0.1})`; c.lineWidth = 3; oval(c, X, lerp(Y, by, k) + 20, lerp(RX, bx, k), lerp(RY, 50, k), 0, Math.PI); c.stroke(); }
        S.puff(c, X - 60, by - 40, 150, "#d8f0ff", 0.35, 90); c.restore();
        c.save(); oval(c, X, Y + 12, RX - 10, RY - 6); c.clip();      // the water: rings from the thud
        c.fillStyle = shade(c, 0, Y - RY, 0, Y + RY, [[0, "#a9d4e6"], [0.35, "#4c86a1"], [1, "#0f2a3b"]]); c.fillRect(X - RX, Y - RY, RX * 2, RY * 2.4); S.puff(c, X - 110, Y - 20, 120, "#ffc98a", 0.55, 34); S.puff(c, X + 120, Y - 26, 90, "#ff7a52", 0.4, 24);
        for (const s of THUDS) if (t > s) {                               // each footstep sends out four rings, one after the other; they widen and die
            for (let i = 0; i < 4; i++) {
                const age = t - s - i * 52, r = age / 430; if (age <= 0 || r >= 1) continue;
                const k = [1, 0.75, 0.5, 0.3][i] * (1 - r) ** 1.1 * clamp(age / 40), w = 4 + 11 * r, rx = (RX - 8) * r, ry = (RY - 6) * r;
                c.lineWidth = w; c.strokeStyle = `rgba(4,20,32,${0.9 * k})`; oval(c, X, Y + 13 + w * 0.8, rx, ry); c.stroke();
                c.lineWidth = w * 0.6; c.strokeStyle = `rgba(236,250,255,${k})`; oval(c, X, Y + 12, rx, ry, Math.PI * 0.96, Math.PI * 2.04); c.stroke(); c.strokeStyle = `rgba(255,196,130,${0.7 * k})`; oval(c, X, Y + 12, rx, ry, Math.PI * 0.14, Math.PI * 0.86); c.stroke();
            }
            const a = Math.exp(-(t - s) / 70); S.puff(c, X, Y + 12 - 12 * a, 34, "#eafaff", 0.9 * a, 16);       // the drop that jumps up in the middle
        }
        c.restore();
        c.lineWidth = 9; c.strokeStyle = "rgba(190,222,238,0.85)"; oval(c, X, Y, RX, RY); c.stroke(); c.lineWidth = 3; c.strokeStyle = "rgba(20,44,60,0.8)"; oval(c, X, Y + 5, RX - 6, RY - 4); c.stroke();
        S.beam((k) => k.ellipse(X, Y, RX, RY, 0, Math.PI * 1.06, Math.PI * 1.42), "#ffd09a", 4, 0.9); S.beam((k) => k.ellipse(X, Y, RX, RY, 0, 0.5, 1.2), "#bfe8ff", 4, 0.8);
        S.beam((k) => { k.moveTo(X - RX + 26, Y + 70); k.lineTo(X - bx + 16, by - 40); }, "#ffcf98", 2, 0.3);
    });
}

/* ---------- shot B: gate, jeep, rex ---------- */
const GX = -250, FL = 215;                                             // gate middle, ground line
function gate(c, S) {
    c.drawImage(part(S, "storm", STORM), -920, -520, 1840, 760);
    for (let l = 0; l < 3; l++) {                                        // jungle, three layers into the mist
        const col = ["#1b3040", "#101f2a", "#081119"][l]; c.fillStyle = c.strokeStyle = col;
        for (let i = 0; i < 46; i++) { const h = (150 + hash(i * 3 + l * 9) * 190) * (1 - l * 0.18); c.beginPath(); c.ellipse(-930 + i * 41 + hash(i + l * 50) * 30, FL, 46 + hash(i + l) * 30, h, (hash(i + 7) - 0.5) * 0.3, 0, TAU); c.fill(); }
        for (let i = 0; i < 7; i++) {
            const x = -860 + i * 290 + l * 90 + hash(i + l * 4) * 90, h = 350 + hash(i + l * 7) * 120 - l * 30, lean = (hash(i + 2) - 0.5) * 80, tx = x + lean, ty = FL - h;
            c.lineWidth = 11; c.beginPath(); c.moveTo(x, FL); c.quadraticCurveTo(x + lean * 0.2, FL - h * 0.6, tx, ty); c.stroke();
            for (let f = 0; f < 11; f++) {
                const a = -2.9 + f * 0.26 + 0.2 * hash(f + i), L = 110 + 40 * hash(f), ca = Math.cos(a), sa = Math.sin(a);
                c.beginPath(); c.moveTo(tx, ty); c.quadraticCurveTo(tx + ca * L * 0.6, ty + sa * L * 0.9, tx + ca * L, ty + sa * L * 0.5 + 44 * Math.abs(ca)); c.quadraticCurveTo(tx + ca * L * 0.4, ty + sa * L * 0.5 + 16, tx, ty); c.fill();
            }
        }
        S.puff(c, -300 + l * 260, FL - 30, 700, "#5b8aa6", 0.16, 130);
    }
    const planks = (x, y, w, h, n, seed) => { for (let i = 0; i < n; i++) { const W = w / n, X = x + W * i, b = 24 + hash(i + seed) * 20, m = (k) => `rgb(${b * k},${b * k * 0.82},${b * k * 0.68})`; c.fillStyle = shade(c, X, 0, X + W, 0, [[0, m(0.5)], [0.35, m(1.7)], [1, m(0.45)]]); c.fillRect(X, y - hash(i * 7 + seed) * 10, W - 1.5, h + 10); } };
    planks(GX - 190, -150, 186, 365, 11, 3); planks(GX + 4, -150, 186, 365, 11, 20);
    for (const s of [-1, 1]) {
        c.save(); c.translate(GX + s * 97, 0);
        for (const y of [-118, 36, 178]) { c.fillStyle = shade(c, 0, y - 15, 0, y + 15, [[0, "#6d5a49"], [0.3, "#40342b"], [1, "#120e0c"]]); c.fillRect(-93, y - 14, 186, 28); c.fillStyle = "#8d8276"; for (let i = 0; i < 6; i++) { c.beginPath(); c.arc(-80 + i * 32, y - 2, 3.4, 0, TAU); c.fill(); } }
        c.strokeStyle = "#30271f"; c.lineWidth = 19; c.beginPath(); c.moveTo(-84 * s, 168); c.lineTo(84 * s, 46); c.moveTo(-84 * s, 26); c.lineTo(84 * s, -106); c.stroke();
        c.strokeStyle = "rgba(150,125,100,0.5)"; c.lineWidth = 2.5; c.beginPath(); c.moveTo(-88 * s, 158); c.lineTo(80 * s, 37); c.moveTo(-88 * s, 16); c.lineTo(80 * s, -115); c.stroke(); c.restore();
    }
    for (const s of [-1, 1]) {                                           // stone towers
        const x = GX + s * 248; c.save(); c.beginPath(); poly(c, [[x - 58, -290], [x + 58, -290], [x + 80, FL], [x - 80, FL]]); c.clip();
        for (let r = 0; r < 15; r++) for (let k = -3; k < 4; k++) { const y = -294 + r * 34, X = x + k * 46 + (r % 2) * 23, b = (40 + hash(r * 9 + k + s * 4) * 34) * (1 - Math.abs(X + 20 - x) / 160); c.fillStyle = `rgb(${b},${b * 1.04},${b * 1.08})`; c.fillRect(X, y, 46, 34); c.fillStyle = "rgba(170,190,200,0.2)"; c.fillRect(X + 2, y + 1, 42, 3); c.fillStyle = "rgba(0,0,0,0.55)"; c.fillRect(X, y + 31, 46, 4); c.fillRect(X + 43, y, 4, 34); }
        c.restore(); c.fillStyle = "#1c1815"; c.fillRect(x - 74, -308, 148, 24); c.fillStyle = "#57493d"; c.fillRect(x - 74, -308, 148, 5);
    }
    for (let i = 0; i < 3; i++) { const y = -262 + i * 40; c.fillStyle = shade(c, 0, y, 0, y + 38, [[0, "#75604b"], [0.4, "#45382c"], [1, "#0f0c0a"]]); c.beginPath(); c.roundRect(GX - 330 + i * 34, y, 660 - i * 68, 37, 14); c.fill(); }
    for (let i = 0; i < 5; i++) { const x = GX + 420 + i * 185; c.fillStyle = shade(c, x - 14, 0, x + 14, 0, [[0, "#0d1216"], [0.4, "#5a666c"], [1, "#0a0e11"]]); c.fillRect(x - 13, -190, 26, 410); c.fillRect(x - 18, -196, 36, 10); }
    c.strokeStyle = "rgba(120,145,158,0.8)"; c.lineWidth = 2.6; for (let j = 0; j < 9; j++) { const y = -170 + j * 42; c.beginPath(); c.moveTo(GX + 330, y); for (let i = 0; i < 5; i++) c.quadraticCurveTo(GX + 330 + i * 185, y + 9, GX + 420 + i * 185, y); c.stroke(); }
    c.fillStyle = shade(c, 0, FL - 12, 0, 520, [[0, "#22313a"], [0.3, "#141d23"], [1, "#05080a"]]); c.fillRect(-930, FL - 6, 1860, 330);
    const r = rng(9); for (let i = 0; i < 150; i++) { const y = FL + r() ** 1.6 * 290, k = (y - FL) / 290; c.fillStyle = r() > 0.5 ? `rgba(120,160,180,${0.05 + 0.09 * r()})` : "rgba(0,0,0,0.32)"; c.beginPath(); c.ellipse(-930 + r() * 1860, y, 50 + 130 * k * r(), 2 + 9 * k, 0, 0, TAU); c.fill(); }   // wet road
    c.fillStyle = shade(c, 0, -400, 0, 500, [[0, "rgba(4,9,18,0.3)"], [0.6, "rgba(5,11,20,0.58)"], [1, "rgba(3,6,10,0.5)"]]); c.fillRect(-930, -530, 1860, 1070);
    for (let i = 0; i < 26; i++) S.puff(c, -900 + hash(i) * 1800, FL - 10 - hash(i + 3) * 190, 260 + hash(i + 5) * 200, "#6f9db8", 0.1, 60 + hash(i + 7) * 60);
}
const gatePic = (S) => S.bake("gate", 1840, 1060, (b) => gate(b, S)), jeepPic = (S) => S.bake("jeep", 440, 240, (b) => { b.translate(0, 104); jeep(b); wetDown(S, b); });
function flame(S, c, x, y, t, s, seed) {
    const fl = 0.85 + 0.15 * Math.sin(t * 0.021 + seed) * Math.sin(t * 0.013 + seed * 3);
    c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, x, y - 20 * s, 230 * s * fl, "#ff7a1e", 0.55); S.puff(S.g, x, y - 26 * s, 60 * s, "#ff8a2a", 0.8 * fl);
    for (let i = 0; i < 11; i++) { const k = (t * 0.0017 + i / 11 + seed) % 1, w = Math.sin(t * 0.011 + i * 2.2 + seed) * 12 * k * s, r = (26 * (1 - k) ** 0.8 + 4) * s; S.puff(c, x + w - k * 14 * s, y - k * 92 * s, r, k < 0.35 ? "#fff0b0" : k < 0.65 ? "#ffa833" : "#ff4a12", 0.85 * (1 - k), r * 1.6); }
    c.restore();
}
/** Night, rain and mud over the finished jeep: dark on the side away from the lamps, a wet edge on top. */
function wetDown(S, c) {
    c.globalCompositeOperation = "source-atop";
    c.fillStyle = shade(c, 0, -210, 0, 0, [[0, "rgba(8,14,22,0.35)"], [0.45, "rgba(6,10,16,0.45)"], [1, "rgba(3,5,8,0.86)"]]); c.fillRect(-220, -240, 440, 260);
    c.fillStyle = shade(c, -200, 0, 190, 0, [[0, "rgba(2,4,8,0.55)"], [0.6, "rgba(2,4,8,0.12)"], [1, "rgba(255,225,170,0.12)"]]); c.fillRect(-220, -240, 440, 260);
    for (let i = 0; i < 260; i++) { const x = -190 + hash(i) * 390, h = hash(i + 4) ** 2.2 * 62, r = 1 + 4 * hash(i + 9) ** 3; c.fillStyle = `rgba(${52 + 20 * hash(i)},${38 + 12 * hash(i)},24,${0.35 + 0.4 * hash(i + 6)})`; c.beginPath(); c.ellipse(x, -18 - h, r * 1.5, r, 0, 0, TAU); c.fill(); }     // mud
    c.strokeStyle = "rgba(200,226,240,0.45)"; c.lineWidth = 1; for (let i = 0; i < 46; i++) { const x = -170 + hash(i + 31) * 340, y = -112 + hash(i + 2) * 34; c.beginPath(); c.moveTo(x, y); c.lineTo(x + 1.5, y + 4 + 13 * hash(i + 7)); c.stroke(); }   // water runs
    c.globalCompositeOperation = "source-over"; c.fillStyle = "rgba(190,220,238,0.75)"; c.fillRect(-174, -113.5, 112, 1.6); c.fillRect(16, -117.5, 132, 1.6); c.fillStyle = "rgba(255,190,120,0.5)"; c.fillRect(-140, -200, 118, 1.8);
}
/** The park jeep from the side, nose to the right. Wheels at y = 0. */
function jeep(c) {
    const P = (f, ...pts) => { c.fillStyle = f; c.beginPath(); poly(c, pts); c.fill(); }, disc = (x, y, rx, ry, f) => { c.fillStyle = f; c.beginPath(); c.ellipse(x, y, rx, ry, 0, 0, TAU); c.fill(); };
    disc(0, 2, 215, 17, "rgba(0,0,0,0.65)"); P("#0a0c0d", [-176, -46], [186, -46], [186, -30], [-176, -30]);
    P(shade(c, 0, -120, 0, -30, [[0, "#a9b3b4"], [0.25, "#7d8889"], [1, "#2a3032"]]), [-176, -112], [-60, -112], [-54, -96], [8, -96], [14, -116], [150, -110], [176, -100], [180, -46], [156, -46], [140, -76], [92, -76], [74, -42], [-70, -42], [-86, -76], [-134, -76], [-150, -44], [-176, -48]);
    P("#8e1c14", [-176, -66], [-146, -66], [-152, -48], [-176, -50]); P("#a3221a", [-74, -62], [78, -62], [70, -44], [-68, -44]); P("#8e1c14", [150, -66], [180, -66], [180, -48], [158, -48]);
    c.fillStyle = "rgba(235,245,250,0.5)"; c.fillRect(-176, -113, 116, 3); c.fillRect(14, -117, 136, 3);
    c.strokeStyle = "#12171a"; c.lineWidth = 3; c.beginPath(); c.moveTo(14, -112); c.lineTo(14, -60); c.moveTo(-58, -98); c.lineTo(-58, -60); c.stroke();
    P("rgba(150,190,205,0.22)", [-18, -188], [18, -118], [-4, -118], [-30, -186]);
    for (const [x, hair] of [[-30, "#0f0b08"], [-100, "#2a2013"]]) {    // two people on the seats
        c.fillStyle = "#10181c"; c.beginPath(); c.moveTo(x - 24, -100); c.quadraticCurveTo(x - 24, -136, x - 6, -141); c.quadraticCurveTo(x + 14, -138, x + 18, -100); c.fill();
        c.fillStyle = "#3a2a21"; c.beginPath(); c.moveTo(x - 8, -138); c.lineTo(x + 5, -138); c.lineTo(x + 8, -146); c.quadraticCurveTo(x + 14, -152, x + 11, -160); c.quadraticCurveTo(x + 6, -172, x - 6, -168); c.quadraticCurveTo(x - 13, -158, x - 8, -138); c.fill();
        c.fillStyle = hair; c.beginPath(); c.moveTo(x + 11, -163); c.quadraticCurveTo(x + 6, -176, x - 8, -172); c.quadraticCurveTo(x - 18, -162, x - 11, -146); c.quadraticCurveTo(x - 6, -152, x - 4, -160); c.closePath(); c.fill();
    }
    c.strokeStyle = "#1b2226"; c.lineWidth = 8; c.beginPath(); c.moveTo(-150, -112); c.lineTo(-140, -196); c.lineTo(-22, -198); c.lineTo(20, -116); c.moveTo(-58, -110); c.lineTo(-56, -196); c.stroke(); c.strokeStyle = "rgba(150,180,195,0.6)"; c.lineWidth = 2; c.beginPath(); c.moveTo(-142, -199); c.lineTo(-22, -201); c.lineTo(22, -120); c.stroke();
    for (let i = 0; i < 4; i++) { disc(-126 + i * 30, -209, 11, 11, "#20282c"); disc(-121 + i * 30, -209, 5, 9, "#fff2c8"); }
    disc(-190, -96, 17, 42, "#0b0d0e"); disc(-193, -96, 7, 20, "#7c1a14"); P("#15191b", [176, -58], [198, -58], [198, -42], [176, -42]);
    for (const x of [-110, 116]) {
        disc(x, -38, 40, 40, "#08090a"); c.strokeStyle = "#23292c"; c.lineWidth = 3; for (let i = 0; i < 18; i++) { const a = (i / 18) * TAU; c.beginPath(); c.moveTo(x + Math.cos(a) * 34, -38 + Math.sin(a) * 34); c.lineTo(x + Math.cos(a) * 40, -38 + Math.sin(a) * 40); c.stroke(); }
        const g = c.createRadialGradient(x - 5, -46, 2, x, -38, 21); g.addColorStop(0, "#d2493a"); g.addColorStop(1, "#4c0f0b"); disc(x, -38, 20, 20, g); disc(x, -38, 6, 6, "#b9c0c0");
    }
    disc(179, -88, 6, 12, "#fff6d8");
}

function rex(S, c, t, o) {
    const k = [1, o.lamp, o.bolt], th = -o.jaw, PX = 112, PY = 34, lit = 0.12 + 0.88 * o.lamp, L = (r, g, b) => `rgb(${r * lit},${g * lit},${b * lit})`, open = clamp(o.jaw * 3);
    const J = (x, y) => [PX + (x - PX) * Math.cos(th) - (y - PY) * Math.sin(th), PY + (x - PX) * Math.sin(th) + (y - PY) * Math.cos(th)];
    const inJaw = (fn) => { c.save(); c.translate(PX, PY); c.rotate(th); c.translate(-PX, -PY); fn(); c.restore(); };
    drawPart(S, c, "rexN", REX_NECK, k);
    c.save(); c.translate(120, 10); c.rotate(o.head); c.translate(-120, -10);
    if (o.jaw > 0.04) {
        const a = J(-250, 70), b = J(-60, 80), back = J(76, 70);
        const hole = () => { c.beginPath(); c.moveTo(-280, 40); c.quadraticCurveTo(-120, 20, 60, 40); c.lineTo(120, 50); c.lineTo(...back); c.lineTo(...b); c.lineTo(...a); c.quadraticCurveTo(-190, 100, -280, 40); c.closePath(); };
        c.save(); hole(); c.clip();
        const g = c.createRadialGradient(70, 84, 20, -10, 90, 290); g.addColorStop(0, "#020001"); g.addColorStop(0.36, L(20, 4, 4)); g.addColorStop(0.7, L(84, 24, 20)); g.addColorStop(1, L(150, 62, 50)); c.fillStyle = g; c.fillRect(-330, -20, 520, 420);
        c.globalAlpha = 0.5; c.drawImage(part(S, "rexF", REX_FANGS), -262, 12, 300, 118); c.save(); c.globalCompositeOperation = "lighter"; c.globalAlpha = 0.16 * o.lamp; c.drawImage(S.sprites.get("rexF1"), -262, 12, 300, 118); c.restore(); c.globalAlpha = 1;      // the far row, in shadow
        for (let i = 0; i < 11; i++) { const x = -250 + i * 24, d = 24 + i * 3.4, f = (1 - i / 11) ** 1.3; c.strokeStyle = `rgba(0,0,0,${0.55 * f})`; c.lineWidth = 7; c.beginPath(); c.moveTo(x, 44); c.quadraticCurveTo(x + 18, 44 + d, x + 50, 46); c.stroke(); c.strokeStyle = `rgba(${236 * lit},${140 * lit},${120 * lit},${0.5 * f})`; c.lineWidth = 2.4; c.beginPath(); c.moveTo(x + 4, 46); c.quadraticCurveTo(x + 21, 40 + d, x + 50, 44); c.stroke(); }     // ridges of the palate
        c.restore();
        inJaw(() => {                                                    // tongue: thick at the root, dark in the throat, wet on top
            c.globalAlpha = 0.45; c.drawImage(part(S, "rexL", REX_LOW), -250, -34, 300, 118); c.globalAlpha = 1;
            const tongue = () => { c.beginPath(); c.moveTo(96, 80); c.bezierCurveTo(70, -14, -20, -14, -90, 18); c.bezierCurveTo(-140, 38, -190, 22, -214, 38); c.bezierCurveTo(-222, 58, -150, 78, 96, 100); c.closePath(); };
            tongue(); c.fillStyle = shade(c, -210, 0, 70, 0, [[0, L(188, 92, 80)], [0.45, L(140, 54, 46)], [0.8, L(48, 13, 12)], [1, "#0a0202"]]); c.fill();
            c.save(); tongue(); c.clip(); c.fillStyle = shade(c, 0, 10, 0, 74, [[0, "rgba(0,0,0,0)"], [1, "rgba(10,0,0,0.85)"]]); c.fillRect(-230, -20, 340, 130);
            c.strokeStyle = "rgba(40,6,6,0.6)"; c.lineWidth = 6; c.beginPath(); c.moveTo(60, 18); c.bezierCurveTo(0, 4, -80, 24, -190, 42); c.stroke();
            c.strokeStyle = `rgba(255,236,220,${0.75 * lit})`; c.lineWidth = 3; for (let i = 0; i < 9; i++) { const x = -196 + i * 22, y = 33 - 22 * Math.sin(clamp((i + 0.6) / 9) * 2.1) ** 2; c.beginPath(); c.moveTo(x, y); c.lineTo(x + 8 + 9 * hash(i), y - 3); c.stroke(); } c.restore();
        });
        const p = [78, 66], q = J(62, 62), mx = (p[0] + q[0]) / 2, my = (p[1] + q[1]) / 2;                  // skin across the corner of the mouth
        c.save(); c.translate(mx - 20, my); c.rotate(th / 2); c.scale(1, Math.max(0.2, Math.hypot(p[0] - q[0], p[1] - q[1]) / 74)); drawPart(S, c, "rexC", REX_CHEEK, [1, o.lamp * 0.75, o.bolt * 0.3]); c.restore();
        if (open > 0.6) for (let i = 0; i < 5; i++) {                       // threads of spit, they stretch and shiver
            const x = [-236, -180, -120, -66, -24][i], A = [x + 12, 92 - (i > 2 ? 10 : 0)], B = J(x + 30, 40 + 6 * hash(i)), s = 16 * Math.sin(t * 0.012 + i * 2); if (i % 2 && o.jaw > 0.5) continue;
            c.strokeStyle = `rgba(235,240,245,${0.34 * lit})`; c.lineWidth = 1.7; c.beginPath(); c.moveTo(...A); c.quadraticCurveTo((A[0] + B[0]) / 2 + 16 + s * 0.4, (A[1] + B[1]) / 2 + s * 0.3, ...B); c.stroke();
        }
    }
    inJaw(() => { c.save(); c.translate(0, 20 * (1 - open)); drawPart(S, c, "rexL", REX_LOW, k); c.restore(); drawPart(S, c, "rexJ", REX_JAW, k); });
    c.save(); c.translate(0, -24 * (1 - open)); drawPart(S, c, "rexF", REX_FANGS, k); c.restore(); drawPart(S, c, "rexT", REX_TOP, k);      // the lip hides the teeth until the mouth opens
    const e = 0.25 + 0.75 * Math.max(o.lamp, o.bolt * 0.7), E = (r, g, b) => `rgb(${r * e},${g * e},${b * e})`;       // a small amber eye under the brow; the pupil closes in the headlights
    c.save(); c.translate(-10, -110); c.rotate(0.12); c.fillStyle = "#040201"; c.beginPath(); c.ellipse(0, 0, 19, 13, 0, 0, TAU); c.fill(); c.beginPath(); c.moveTo(-15, 2); c.quadraticCurveTo(-4, -10, 14, -3); c.quadraticCurveTo(6, 10, -15, 2); c.clip();
    const eg = c.createRadialGradient(-1, 0, 1, -1, 0, 12); eg.addColorStop(0, E(255, 206, 92)); eg.addColorStop(0.6, E(205, 118, 24)); eg.addColorStop(1, "#1d0a02"); c.fillStyle = eg; c.fillRect(-20, -14, 40, 28);
    c.fillStyle = "#030101"; c.beginPath(); c.arc(-1, -0.5, 6.4 - 3.4 * o.lamp, 0, TAU); c.fill(); c.fillStyle = "rgba(6,3,2,0.6)"; c.fillRect(-20, -16, 40, 11); c.fillStyle = `rgba(255,255,255,${0.95 * e})`; c.beginPath(); c.ellipse(-5, -3, 2.2, 1.7, 0, 0, TAU); c.fill(); c.restore();
    c.strokeStyle = `rgba(190,215,235,${0.3 + 0.4 * o.bolt})`; c.lineWidth = 1.6;                                // water drips off the chin and the lip
    for (let i = 0; i < 12; i++) { const u = (t * 0.0021 + hash(i)) % 1, h = i < 6 ? [-290 + i * 50, 60] : J(-270 + (i - 6) * 50, 136 + (i - 6) * 5); c.beginPath(); c.moveTo(h[0], h[1] + 190 * u * u); c.lineTo(h[0], h[1] + 190 * u * u + 6 + 16 * u); c.stroke(); }
    c.restore();
}

function park(S, t) {
    const { ctx } = S, hw = S.hw, after = t - HIT, T = t / 1000;
    // the mouth stays open to the end; the last lightning leaves the head as an outline over the dying headlights
    const roar = keys(t, [[HIT - 190, 0], [HIT, 1, ease.out3], [2900, 0.94], [END, 0.86], [END + 160, 1.04, ease.out3], [3900, 1]]), step = t > STEP ? Math.exp(-(t - STEP) / 130) : 0, last = t - END;
    const bolt = Math.max(Math.exp(-(t - CUT) / 230), after >= 0 ? 0.8 * Math.exp(-after / 420) : 0, last >= 0 ? Math.exp(-Math.max(0, last - 90) / 900) : 0);
    const cam = {
        x: aside(S, 0.45) + keys(t, [[CUT, -110], [HIT - 60, 0], [3600, -20]]), y: keys(t, [[CUT, 26], [HIT, -8], [3600, 0]]), roll: keys(t, [[CUT, -0.012], [HIT, 0.018], [3700, 0.004]]),
        zoom: keys(t, [[CUT, 1], [HIT - 60, 1.07], [HIT + 130, 1.17, ease.out3], [3800, 1.1]]), shake: step * 12 + (after > 0 ? 13 * Math.exp(-after / 420) : 0) };
    const rise = keys(t, [[CUT, 0], [STEP, 0.62], [1660, 0.66], [HIT, 1]]), lamp = keys(t, [[CUT, 0.04], [STEP, 0.4], [HIT - 80, 1], [END - 10, 0.95], [END + 120, 0.5], [3900, 0.42]]), jl = keys(t, [[END - 10, 1], [END + 120, 0.5], [3900, 0.4]]);
    ctx.fillStyle = "#04070b"; ctx.fillRect(-hw, -500, S.w, 1000);
    S.cam(cam, 0.62, (c) => {
        wide(S, c, gatePic(S), -920, -530, 1840, 1060);
        c.save(); c.globalCompositeOperation = "lighter";
        if (bolt > 0.02) { c.globalAlpha = bolt * 0.75; wide(S, c, S.sprites.get("storm0"), -920, -520, 1840, 700); c.globalAlpha = 1; S.puff(c, 250, -420, 900, "#9fd0ff", bolt * 0.6, 420); }
        for (const s of [-1, 1]) { const x = GX + s * 248, y = -316, f = 0.85 + 0.15 * Math.sin(t * 0.019 + x); S.puff(c, x, y + 120, 190, "#ff7a22", 0.42 * f, 260); S.puff(c, x - s * 60, FL + 60, 260, "#ff6a1a", 0.3 * f, 40); S.puff(c, x, FL + 110, 46, "#ffa04a", 0.4 * f, 110); }
        c.restore();
        for (const s of [-1, 1]) { const x = GX + s * 248, y = -316; c.fillStyle = "#0d0a08"; c.beginPath(); poly(c, [[x - 34, y - 6], [x + 34, y - 6], [x + 20, y + 18], [x - 20, y + 18]]); c.fill(); flame(S, c, x, y - 8, t, 1.05, 0.4 + s * 0.2); }
        const blink = 0.5 + 0.5 * Math.sin(T * 7); for (let i = 0; i < 4; i++) { const x = GX + 420 + i * 185; S.puff(c, x, -204, 34, "#ffb02e", 0.8 * blink); S.puff(S.g, x, -204, 16, "#ffb02e", 0.8 * blink); }
        if (t < CUT + 420) boltLine(S, (t - CUT) / 420); else if (last >= 0 && last < 420) boltLine(S, last / 420, -560);
    });
    S.cam(cam, 0.85, (c) => {                                            // jeep and its beams in the rain
        c.save(); c.translate(-470, 258); c.globalAlpha = 0.3; c.save(); c.scale(1, -0.62); c.drawImage(jeepPic(S), -220, -224, 440, 240); c.restore(); c.globalAlpha = 1; c.drawImage(jeepPic(S), -220, -224, 440, 240);
        c.globalCompositeOperation = "lighter"; c.globalAlpha = jl;
        for (const [x0, y, a] of [[182, -88, 1], [-16, -209, 0.5]]) { c.fillStyle = shade(c, x0, 0, x0 + 820, 0, [[0, `rgba(255,232,180,${0.2 * a})`], [0.35, `rgba(255,214,150,${0.09 * a})`], [1, "rgba(255,200,130,0)"]]); for (const q of [1, 0.72, 0.45, 0.2]) { c.beginPath(); poly(c, [[x0, y - 6], [x0 + 820, y - 120 - 250 * q], [x0 + 820, y - 120 + 200 * q], [x0, y + 6]]); c.fill(); } S.puff(c, x0, y, 90 * a + 20, "#ffe9bb", 0.95); S.puff(S.g, x0 - 470, y + 258, 46, "#ffe2a8", 0.9 * a * jl); }
        S.puff(c, 400, 12, 330, "#ffd596", 0.42, 34); S.puff(c, -184, -88, 60, "#ff2a1a", 0.8); c.restore();
    });
    S.cam(cam, 1.12, (c) => {                                            // walks in from the right, lowers, throws the head up, roars
        c.save(); c.translate(lerp(800, 196, rise) + Math.max(0, hw - 800) * 0.3, keys(t, [[CUT, -170], [STEP, -60], [1680, 0], [HIT, -96, ease.out2], [3800, -84]]) + step * 10 + Math.sin(T * 5) * 3); c.scale(1.14, 1.14);
        rex(S, c, t, { head: keys(t, [[CUT, -0.1], [STEP, -0.16], [1720, -0.2], [HIT, 0.2, ease.out3], [2900, 0.16], [3500, 0.02]]) + roar * Math.sin(t * 0.043) * 0.012, jaw: 0.05 + roar * 0.64 + roar * Math.sin(t * 0.06) * 0.016, lamp, bolt: 0.16 + 0.95 * bolt });
        c.restore();
        if (roar > 0.05) { const m = (after + 120) * 0.0016; c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 26; i++) { if (m < i / 26) break; const k = (m - i / 26) % 1; S.puff(c, -40 - k * 520, 70 + (hash(i) - 0.5) * 240 * k + k * 40, 50 + 170 * k, "#f2e6d2", 0.42 * roar * (1 - k) * clamp(k * 5), 40 + 90 * k); } c.restore(); }   // breath
        S.sparks({ t0: HIT - 20, n: 46, x: -40, y: 80, speed: [500, 2300], dir: Math.PI - 0.05, spread: 0.95, cols: ["#ffeccb", "#cfe6f2"], seed: 4, life: [260, 700], grav: 900, w: 2.6, trail: 22 });
    });
    const sx = 60 + roar * 78;                                           // rain, blown away by the roar
    for (const [n, v, w, a, l] of [[90, 1.7, 1.5, 0.2, 46], [34, 2.4, 2.8, 0.22, 100]]) { ctx.strokeStyle = `rgba(196,220,236,${a + bolt * 0.18})`; ctx.lineWidth = w; ctx.beginPath(); for (let i = 0; i < n; i++) { const y = ((t * v * (0.85 + 0.3 * hash(i + n)) + hash(i * 3 + n) * 1200) % 1200) - 620, x = (hash(i + n * 2) - 0.5) * S.w * 1.25 - y * (sx / 700); ctx.moveTo(x, y); ctx.lineTo(x - (sx * l) / 700, y + l); } ctx.stroke(); }
    ctx.strokeStyle = "rgba(200,225,240,0.4)"; ctx.lineWidth = 1.5; ctx.beginPath(); for (let i = 0; i < 46; i++) { const u = t * 0.004 + hash(i), k = u % 1, n = Math.floor(u), x = (hash(i * 7 + n) - 0.5) * S.w, y = 290 + hash(i * 5 + n) * 200; ctx.moveTo(x + 14 * k + 4, y); ctx.ellipse(x, y, 4 + 14 * k, 1 + 4 * k, 0, 0, TAU); } ctx.stroke();
}
function boltLine(S, k, dx = 0) {
    const r = rng(12), a = (1 - k) ** 1.5, pts = [], b = []; let x = 170 + dx, y = -500;
    for (let i = 0; i < 13; i++) { pts.push([x, y]); x += (r() - 0.42) * 74; y += 34 + r() * 20; }
    [x, y] = pts[4]; for (let i = 0; i < 7; i++) { b.push([x, y]); x += 24 + r() * 34; y += 20 + r() * 30; }
    S.beam((c) => poly(c, pts, false), "#8fc4ff", 5, a); S.beam((c) => poly(c, b, false), "#8fc4ff", 2.4, a * 0.8);
}

/* ---------- the word: heavy hand-cut letters, yellow with one red line round them ---------- */
function wordPic(S) {
    const W = Math.min(S.w, 1400);
    return S.bake("word" + S.text, W, 220, (c, b) => carve(b, S.k, (k) => heavy(S, k, { size: 80, track: 2.35, w: 27, sx: 0.97 }), (d, nx, ny, x, y) => {
        if (d < -9.5) return [4, 2, 1, clamp((d + 18) / 8.5) ** 2 * 0.8];
        if (d < -4) { const a = clamp(d + 9.5), z = clamp(d + 9.5) * (1 - 0.35 * clamp((y + 50) / 100)); return [205 * z, 24 * z, 14 * z, 0.8 + 0.2 * a]; }
        if (d < 0) return [14, 4, 2, 1];
        const bevel = clamp(1 - d / 6), l = clamp(0.5 - (nx * 0.5 + ny * 0.85)) * 1.3, v = 1 - 0.3 * clamp((y + 44) / 88), n = 0.9 + 0.2 * fbm(x / 5, y / 26, 3), m = lerp(1, 0.45 + 0.8 * l, bevel) * v * n;
        return [255 * m, (206 - 26 * clamp((y + 44) / 88)) * m, 34 * m, clamp(d * 1.5 + 0.4)];
    }, { rough: 1.5, r: 1.6, reach: 18 }));
}
function title(S, t) {
    const k = seg(t, HIT + 260, HIT + 560, ease.out4), s = lerp(1.4, 1, k) * (1 + (t - HIT) * 0.000016), W = Math.min(S.w, 1400), { ctx } = S, b = wordPic(S);
    ctx.globalAlpha = k; ctx.fillStyle = shade(ctx, 0, 190, 0, 420, [[0, "rgba(2,4,8,0)"], [0.5, "rgba(2,4,8,0.62)"], [1, "rgba(2,4,8,0.9)"]]); ctx.fillRect(-S.hw, 190, S.w, 320); ctx.globalAlpha = 1;
    ctx.save(); ctx.globalAlpha = clamp(k * 1.6); ctx.translate(0, 318); ctx.scale(s, s); ctx.drawImage(b, -W / 2, -110, W, 220); ctx.restore();
}

export default {
    id: "film-storm-rex", dur: 3900, hit: HIT, hold: 40,
    draw(S, t) {
        if (!S.baked.has("gate")) warm(S, [[REX_NECK, "rexN"], [REX_JAW, "rexJ"], [REX_TOP, "rexT"], [REX_FANGS, "rexF"], [REX_LOW, "rexL"], [REX_CHEEK, "rexC"]], [gatePic(S), jeepPic(S), wordPic(S)]);     // nothing is painted or sent to the card later
        if (t < CUT) cup(S, t); else park(S, t);
        S.bloom(0.9); if (t > HIT + 260) title(S, t);
        S.flash(t >= CUT ? 0.22 * Math.exp(-(t - CUT) / 90) + (t >= END ? 0.16 * Math.exp(-(t - END) / 120) : 0) : 0, "#bfe0ff"); S.bars = barsFor(S, 0.4, 406); S.grainA = 0.06;
    },
};
