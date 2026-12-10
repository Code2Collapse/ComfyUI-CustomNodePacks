/** Storm rex: thuds ring through a cup of water, then the tyrannosaur steps past the torch gate into the jeep lights and roars. */
import { TAU, clamp, ease, hash, keys, lerp, poly, rng, seg } from "./lib.mjs";
import { closed, crease, drawPart, fbm, field, folds, fuse, hide, lump, noise, part, sculpt, shade, skin, aside, barsFor, warm, wide } from "./monster_sculpt.mjs";

const CUT = 820, HIT = 2020, THUDS = [140, 560], STEP = 1330, Q = 1.15;

/* ---------- the animal, side view, looking left. Units: the skull is about 560 long. ---------- */
// lamps: 0 storm sky (blue, from above behind), 1 headlights (warm, low left), 2 lightning and torches from behind
const LAMPS = [
    { d: [0.35, -0.8, 0.5], c: [0.17, 0.26, 0.4], wrap: 0.35, spec: 0.16, pow: 18, rim: 0.7 },
    { d: [-0.78, 0.36, 0.42], c: [1.6, 1.36, 1.0], spec: 0.2, pow: 30, shadow: true },
    { d: [0.5, -0.84, 0.12], c: [0.72, 1.0, 1.4], spec: 0.5, pow: 14, rim: 1.4, shadow: true }];
const SKULL = [[-284, 34], [-303, 6], [-302, -42], [-282, -80], [-238, -100], [-182, -104], [-128, -118], [-88, -146], [-54, -180], [-10, -188], [26, -174], [56, -162], [98, -180], [146, -172], [194, -140], [224, -80], [214, 0], [184, 62], [142, 96], [92, 90], [48, 62], [0, 60], [-58, 62], [-118, 46], [-176, 38], [-232, 52], [-268, 52], [-284, 34]];
const JAW = [[128, 10], [70, 14], [10, 34], [-60, 46], [-130, 42], [-200, 34], [-246, 28], [-272, 38], [-282, 68], [-262, 106], [-212, 124], [-140, 126], [-60, 136], [20, 150], [90, 144], [152, 108], [168, 50], [128, 10]];
const NECK = [[150, -150], [250, -176], [360, -168], [480, -120], [620, -70], [800, -60], [980, -60], [980, 760], [520, 760], [440, 620], [380, 470], [330, 350], [260, 250], [180, 170], [110, 110], [70, 40], [90, -60], [150, -150]];
/** One tooth: [x, y, length, width, lean]. Curved, worn, stained at the root. */
const tooth = (c, [x, y, l, w, lean], s) => { c.moveTo(x - w / 2, y - s * 12); c.quadraticCurveTo(x - w * 0.62 + lean * 0.2, y + s * l * 0.5, x + lean, y + s * l); c.quadraticCurveTo(x + w * 0.62 + lean * 0.5, y + s * l * 0.45, x + w / 2, y - s * 12); c.closePath(); };
const TOP = [[-282, 38, 34, 15, 5], [-262, 46, 48, 18, 8], [-238, 48, 62, 21, 12], [-210, 44, 74, 23, 15], [-180, 38, 80, 24, 17], [-149, 38, 70, 23, 16], [-119, 42, 78, 23, 17], [-90, 50, 62, 21, 14], [-63, 56, 52, 19, 13], [-38, 57, 44, 17, 11], [-15, 55, 34, 15, 9], [6, 52, 26, 13, 7]];
const LOW = [[-268, 44, 36, 15, 4], [-246, 38, 48, 18, 7], [-221, 38, 58, 20, 9], [-193, 41, 62, 21, 11], [-164, 44, 54, 20, 10], [-136, 46, 58, 20, 11], [-108, 49, 48, 18, 10], [-82, 50, 42, 17, 9], [-57, 49, 34, 15, 8], [-34, 46, 28, 13, 7], [-13, 42, 22, 12, 6]];
const teeth = (row, s) => sculpt({
    box: s < 0 ? [-310, -50, 40, 80] : [-310, 10, 40, 140], q: Q, R: 9, fat: 1.3, soft: 1, ao: 0.02, lamps: LAMPS,
    mask: (c) => { c.beginPath(); row.forEach((t, i) => { const k = 0.62 + 0.5 * hash(i * 3 + 5 + s); tooth(c, [t[0] + (hash(i + 2) - 0.5) * 3, t[1], t[2] * k, t[3] * (0.8 + 0.2 * k), t[4] * (0.7 + hash(i + 8))], s); }); c.fill(); },
    skin: (c) => { c.fillStyle = shade(c, 0, 45 - s * 8, 0, 45 + s * 66, [[0, "#6b4a2c"], [0.25, "#b99a68"], [1, "#efe3c4"]]); c.fillRect(-400, -200, 800, 500); },
    bump: (x, y) => noise(x / 1.6, y / 22) * 1.1,
});

const [REX_TOP, REX_JAW, REX_NECK, STORM] = await (async () => {
    const top = await sculpt({
        box: [-330, -205, 240, 110], q: Q, R: 92, fat: 0.86, amp: 44, lamps: LAMPS, mask: (c) => { closed(c, SKULL); c.fill(); },
        relief: (c) => {
            lump(c, -24, -152, 78, 32, -0.22, 0.85); lump(c, 66, -142, 52, 28, 0.2, 0.5); lump(c, 0, -134, 60, 13, 0.06, 0.7);     // brow horn, ridge, the lid hood
            lump(c, 0, -110, 34, 22, 0.1, -0.95); lump(c, -112, -66, 70, 34, -0.22, -0.6); lump(c, 96, -62, 44, 60, 0.2, -0.5);     // eye socket, the two skull windows
            lump(c, -272, -48, 34, 30, 0, 0.4); lump(c, -272, -58, 17, 10, -0.5, -1); lump(c, -272, -58, 11, 7, -0.5, -1);          // nostril
            lump(c, 156, 26, 62, 84, 0.3, 0.75); lump(c, 46, 12, 96, 26, 0.16, 0.55); lump(c, -206, -16, 100, 26, 0.05, 0.3);       // jaw muscle, cheek bone, snout wall
            crease(c, [[-286, 26], [-230, 32], [-170, 20], [-110, 26], [-50, 42], [20, 42], [84, 58]], 12, -0.55);                  // lip
            crease(c, [[-250, -90], [-190, -84], [-136, -94], [-84, -124]], 12, 0.4);
            crease(c, [[22, -126], [44, -112], [52, -88], [40, -70]], 7, -0.4); crease(c, [[-40, -100], [-22, -84], [8, -82], [34, -92]], 6, -0.5);   // bags under the eye
            for (let i = 0; i < 11; i++) lump(c, -222 + i * 14, -96 - (i > 5 ? (i - 5) * 6 : 0), 6 + hash(i) * 5, 6 + hash(i + 4) * 4, 0, 0.35 + 0.3 * hash(i + 9));   // bumps on the nose
        },
        bump: folds(hide(4.2, 2.1, 15), 7, 0.94, -0.34, 17, 60, -60, 40),
        skin: (c) => { skin(c, "#7a5a3c", "#3a2817", "#a58a5e"); c.fillStyle = shade(c, 0, -160, 0, 60, [[0, "rgba(40,24,14,0.75)"], [0.55, "rgba(40,24,14,0)"], [1, "rgba(190,160,110,0.35)"]]); c.fillRect(-400, -300, 900, 600); lump(c, 0, -110, 46, 32, 0.1, -0.7); },
    });
    const jaw = await sculpt({
        box: [-305, 0, 180, 165], q: Q, R: 50, fat: 0.95, amp: 34, lamps: LAMPS, mask: (c) => { closed(c, JAW); c.fill(); },
        relief: (c) => { crease(c, [[-282, 54], [-200, 54], [-100, 62], [0, 54], [80, 34]], 13, -0.55); lump(c, 100, 70, 80, 50, 0.1, 0.6); lump(c, -250, 78, 40, 26, 0.2, 0.4); },
        bump: folds(hide(3.6, 2, 13), 6, 0.97, 0.2, 19, 70, 62, 96), skin: (c) => skin(c, "#8a6a48", "#463019", "#b79a6c"),
    });
    const ttop = await teeth(TOP, 1), tlow = await teeth(LOW, -1);
    const neck = await sculpt({
        box: [60, -190, 820, 620], q: 0.8, R: 190, fat: 0.85, amp: 60, lamps: LAMPS, soft: 3, mask: (c) => { closed(c, NECK); c.fill(); },
        relief: (c) => {
            lump(c, 330, 60, 190, 70, 0.5, 0.7); lump(c, 300, -90, 160, 44, 0.12, 0.55); lump(c, 560, 260, 200, 170, 0.6, 0.6); lump(c, 430, 170, 220, 34, 0.85, -0.6); lump(c, 620, 40, 190, 70, 0.2, 0.5);
            lump(c, 250, 120, 190, 46, 0.95, 0.5); lump(c, 190, 60, 120, 20, 1.0, -0.5);
        },
        bump: folds(hide(5.5, 2.4, 19), 17, 0.82, 0.57, 34, 150, -60, 60),
        skin: (c) => { skin(c, "#735335", "#33220f", "#9c8054"); c.fillStyle = shade(c, 300, -160, 180, 320, [[0, "rgba(30,18,10,0.7)"], [0.5, "rgba(30,18,10,0)"], [1, "rgba(200,170,120,0.4)"]]); c.fillRect(0, -300, 1000, 1200); c.fillStyle = shade(c, 230, 0, 760, 120, [[0, "rgba(8,6,6,0)"], [1, "rgba(8,6,6,0.88)"]]); c.fillRect(0, -300, 1000, 1200); },
    });
    const storm = await field([-900, -500, 900, 200], 0.3, (x, y) => {
        const w = fbm(x / 260, y / 120, 3), v = fbm(x / 190 + w * 2.2, y / 95 + w * 1.6, 5), h = clamp((y + 500) / 700), l = clamp((v - 0.36) * 2.3) ** 1.5 * (0.35 + h);
        return [7 + 40 * l + 8 * h, 12 + 66 * l + 17 * h, 22 + 96 * l + 28 * h, 1];
    });
    // the snout and its teeth never move against each other: one picture. The neck side fades into the neck.
    return [fuse([ttop, top], (x, y) => (x < 120 ? 1 : 1 - ease.inOut(clamp((x - 120 + Math.max(0, -y - 60) * 0.3) / 85)))), fuse([tlow, jaw], (x) => 1 - ease.inOut(clamp((x - 92) / 72))), neck, storm];
})();

/* ---------- shot A: the cup on the dashboard ---------- */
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
        for (const [x, y, r, col, a] of [[-560, -70, 78, "#ffb765", 0.6], [-470, -64, 60, "#ffd9a0", 0.5], [520, -110, 64, "#ff5a36", 0.5], [610, -104, 52, "#ff5a36", 0.4], [-340, -300, 74, "#ff8a2e", 0.75], [260, -300, 74, "#ff8a2e", 0.75]]) {   // lamps out of focus
            c.globalCompositeOperation = "lighter"; c.globalAlpha = a * 0.55; c.fillStyle = col; oval(c, x, y, r, r); c.fill(); c.globalAlpha = 1; S.puff(c, x, y, r * 3, col, a * 0.5); S.puff(g, x, y, r, col, a * 0.5); c.globalCompositeOperation = "source-over";
        }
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
        for (const s of THUDS) if (t > s) {
            const a = Math.exp(-(t - s) / 420), run = (t - s) * 0.1;
            for (let i = 0; i < 9; i++) {
                const r = ((i * 25 + run) % 225) / 225, k = a * Math.sin(Math.PI * clamp(r * 1.05)) ** 0.6, w = 9 * (0.35 + r), rx = (RX - 6) * r, ry = (RY - 4) * r;
                c.lineWidth = w; c.strokeStyle = `rgba(5,22,34,${0.85 * k})`; oval(c, X, Y + 14 + w, rx, ry); c.stroke();
                c.lineWidth = w * 0.7; c.strokeStyle = `rgba(235,250,255,${0.95 * k})`; oval(c, X, Y + 12, rx, ry, Math.PI * 0.94, Math.PI * 2.06); c.stroke(); c.strokeStyle = `rgba(255,200,140,${0.6 * k})`; oval(c, X, Y + 12, rx, ry, Math.PI * 0.1, Math.PI * 0.9); c.stroke();
            }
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
const gatePic = (S) => S.bake("gate", 1840, 1060, (b) => gate(b, S)), jeepPic = (S) => S.bake("jeep", 440, 240, (b) => { b.translate(0, 104); jeep(b); });
function flame(S, c, x, y, t, s, seed) {
    const fl = 0.85 + 0.15 * Math.sin(t * 0.021 + seed) * Math.sin(t * 0.013 + seed * 3);
    c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, x, y - 20 * s, 230 * s * fl, "#ff7a1e", 0.55); S.puff(S.g, x, y - 26 * s, 60 * s, "#ff8a2a", 0.8 * fl);
    for (let i = 0; i < 11; i++) { const k = (t * 0.0017 + i / 11 + seed) % 1, w = Math.sin(t * 0.011 + i * 2.2 + seed) * 12 * k * s, r = (26 * (1 - k) ** 0.8 + 4) * s; S.puff(c, x + w - k * 14 * s, y - k * 92 * s, r, k < 0.35 ? "#fff0b0" : k < 0.65 ? "#ffa833" : "#ff4a12", 0.85 * (1 - k), r * 1.6); }
    c.restore();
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
    for (const [x, hair] of [[-30, "#2b1d14"], [-100, "#7d5c34"]]) {    // two people on the seats
        c.fillStyle = "#1d2a30"; c.beginPath(); c.moveTo(x - 24, -100); c.quadraticCurveTo(x - 24, -136, x - 6, -141); c.quadraticCurveTo(x + 14, -138, x + 18, -100); c.fill();
        c.fillStyle = "#8a6a52"; c.beginPath(); c.moveTo(x - 8, -138); c.lineTo(x + 5, -138); c.lineTo(x + 8, -146); c.quadraticCurveTo(x + 14, -152, x + 11, -160); c.quadraticCurveTo(x + 6, -172, x - 6, -168); c.quadraticCurveTo(x - 13, -158, x - 8, -138); c.fill();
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
    const k = [1, o.lamp, o.bolt], th = -o.jaw, PX = 112, PY = 34, lit = 0.35 + 0.65 * o.lamp, L = (r, g, b) => `rgb(${r * lit},${g * lit},${b * lit})`;
    const J = (x, y) => [PX + (x - PX) * Math.cos(th) - (y - PY) * Math.sin(th), PY + (x - PX) * Math.sin(th) + (y - PY) * Math.cos(th)];
    const inJaw = (fn) => { c.save(); c.translate(PX, PY); c.rotate(th); c.translate(-PX, -PY); fn(); c.restore(); };
    drawPart(S, c, "rexN", REX_NECK, k);
    c.save(); c.translate(120, 10); c.rotate(o.head); c.translate(-120, -10);
    if (o.jaw > 0.04) {
        const a = J(-236, 60), b = J(-60, 76), p = J(0, 46), q = J(96, 60), g = c.createRadialGradient(60, 60, 10, -60, 90, 300); g.addColorStop(0, "#050102"); g.addColorStop(0.45, L(58, 12, 11)); g.addColorStop(1, L(150, 56, 46));
        c.fillStyle = g; c.beginPath(); c.moveTo(-262, 34); c.quadraticCurveTo(-120, 14, 60, 30); c.lineTo(140, 50); c.lineTo(...J(80, 70)); c.lineTo(...b); c.lineTo(...a); c.quadraticCurveTo(-150, 90, -262, 34); c.fill();
        c.strokeStyle = `rgba(${230 * lit},${120 * lit},${104 * lit},0.35)`; c.lineWidth = 5; for (let i = 0; i < 8; i++) { const x = -214 + i * 30; c.beginPath(); c.moveTo(x, 40); c.quadraticCurveTo(x + 10, 54, x + 26, 38); c.stroke(); }   // palate
        inJaw(() => {                                                    // tongue
            c.fillStyle = shade(c, 0, -6, 0, 70, [[0, L(236, 128, 112)], [0.5, L(168, 58, 52)], [1, "#2a0808"]]); c.beginPath(); c.moveTo(70, 70); c.bezierCurveTo(30, -4, -60, 4, -120, 22); c.bezierCurveTo(-170, 34, -206, 20, -212, 36); c.bezierCurveTo(-206, 64, -120, 72, 70, 92); c.fill();
            c.strokeStyle = `rgba(255,225,205,${0.5 * lit})`; c.lineWidth = 4; c.beginPath(); c.moveTo(20, 26); c.bezierCurveTo(-30, 8, -80, 14, -128, 28); c.stroke();
        });
        c.fillStyle = shade(c, 10, 0, 130, 0, [[0, L(120, 44, 34)], [1, L(70, 48, 32)]]); c.beginPath(); c.moveTo(14, 48); c.quadraticCurveTo(78, 70, ...p); c.lineTo(...q); c.lineTo(150, 76); c.lineTo(120, 20); c.closePath(); c.fill();     // cheek skin between the jaws
        c.strokeStyle = "rgba(20,6,4,0.5)"; c.lineWidth = 4; for (let i = 1; i < 4; i++) { const m = i / 4; c.beginPath(); c.moveTo(20 + m * 70, 42); c.quadraticCurveTo(80 + m * 34, 60, lerp(p[0], q[0], m), lerp(p[1], q[1], m)); c.stroke(); }
    }
    inJaw(() => drawPart(S, c, "rexJ", REX_JAW, k)); drawPart(S, c, "rexT", REX_TOP, k);
    const e = 0.4 + 0.6 * Math.max(o.lamp, o.bolt), E = (r, g, b) => `rgb(${r * e},${g * e},${b * e})`;       // amber eye; the slit closes in the headlights
    c.save(); c.translate(0, -112); c.rotate(0.1); c.scale(0.74, 0.74); c.fillStyle = "#0a0604"; c.beginPath(); c.ellipse(0, 0, 22, 16, 0, 0, TAU); c.fill(); c.beginPath(); c.ellipse(0, 2, 18, 12.5, 0, 0, TAU); c.clip();
    const eg = c.createRadialGradient(0, 2, 2, 0, 2, 17); eg.addColorStop(0, E(255, 214, 84)); eg.addColorStop(0.65, E(224, 130, 22)); eg.addColorStop(1, "#2b1003"); c.fillStyle = eg; c.fillRect(-24, -18, 48, 38);
    c.fillStyle = "#050201"; c.beginPath(); c.ellipse(-2, 2, 6 - 3.4 * o.lamp, 12, 0.1, 0, TAU); c.fill(); c.fillStyle = `rgba(255,255,255,${0.95 * e})`; c.beginPath(); c.ellipse(-8, -3, 3.4, 2.6, 0, 0, TAU); c.fill(); c.fillStyle = "rgba(8,4,2,0.75)"; c.fillRect(-24, -20, 48, 14); c.restore();
    c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, -5, -112, 26, "#ffc04a", 0.4 * o.lamp); c.restore();
    c.restore();
}

function park(S, t) {
    const { ctx } = S, hw = S.hw, after = t - HIT, T = t / 1000;
    const roar = keys(t, [[HIT - 190, 0], [HIT, 1, ease.out3], [2900, 1], [3350, 0.35]]), step = t > STEP ? Math.exp(-(t - STEP) / 130) : 0;
    const bolt = Math.max(Math.exp(-(t - CUT) / 230), after >= 0 ? Math.exp(-after / 420) : 0);
    const cam = {
        x: aside(S, 0.45) + keys(t, [[CUT, -110], [HIT - 60, 0], [3600, -20]]), y: keys(t, [[CUT, 26], [HIT, -8], [3600, 0]]), roll: keys(t, [[CUT, -0.012], [HIT, 0.018], [3700, 0.004]]),
        zoom: keys(t, [[CUT, 1], [HIT - 60, 1.07], [HIT + 130, 1.17, ease.out3], [3800, 1.1]]), shake: step * 12 + (after > 0 ? 13 * Math.exp(-after / 420) : 0) };
    const rise = keys(t, [[CUT, 0], [STEP, 0.62], [1660, 0.66], [HIT, 1]]), lamp = keys(t, [[CUT, 0.1], [STEP, 0.55], [HIT - 80, 1], [3800, 0.95]]);
    ctx.fillStyle = "#04070b"; ctx.fillRect(-hw, -500, S.w, 1000);
    S.cam(cam, 0.62, (c) => {
        wide(S, c, gatePic(S), -920, -530, 1840, 1060);
        c.save(); c.globalCompositeOperation = "lighter";
        if (bolt > 0.02) { c.globalAlpha = bolt * 0.75; wide(S, c, S.sprites.get("storm0"), -920, -520, 1840, 700); c.globalAlpha = 1; S.puff(c, 250, -420, 900, "#9fd0ff", bolt * 0.6, 420); }
        for (const s of [-1, 1]) { const x = GX + s * 248, y = -316, f = 0.85 + 0.15 * Math.sin(t * 0.019 + x); S.puff(c, x, y + 120, 190, "#ff7a22", 0.42 * f, 260); S.puff(c, x - s * 60, FL + 60, 260, "#ff6a1a", 0.3 * f, 40); S.puff(c, x, FL + 110, 46, "#ffa04a", 0.4 * f, 110); }
        c.restore();
        for (const s of [-1, 1]) { const x = GX + s * 248, y = -316; c.fillStyle = "#0d0a08"; c.beginPath(); poly(c, [[x - 34, y - 6], [x + 34, y - 6], [x + 20, y + 18], [x - 20, y + 18]]); c.fill(); flame(S, c, x, y - 8, t, 1.05, 0.4 + s * 0.2); }
        const blink = 0.5 + 0.5 * Math.sin(T * 7); for (let i = 0; i < 4; i++) { const x = GX + 420 + i * 185; S.puff(c, x, -204, 34, "#ffb02e", 0.8 * blink); S.puff(S.g, x, -204, 16, "#ffb02e", 0.8 * blink); }
        if (t < CUT + 420) boltLine(S, (t - CUT) / 420);
    });
    S.cam(cam, 0.85, (c) => {                                            // jeep and its beams in the rain
        c.save(); c.translate(-470, 258); c.drawImage(jeepPic(S), -220, -224, 440, 240);
        c.globalCompositeOperation = "lighter";
        for (const [x0, y, a] of [[182, -88, 1], [-16, -209, 0.5]]) { c.fillStyle = shade(c, x0, 0, x0 + 820, 0, [[0, `rgba(255,232,180,${0.2 * a})`], [0.35, `rgba(255,214,150,${0.09 * a})`], [1, "rgba(255,200,130,0)"]]); for (const q of [1, 0.72, 0.45, 0.2]) { c.beginPath(); poly(c, [[x0, y - 6], [x0 + 820, y - 120 - 250 * q], [x0 + 820, y - 120 + 200 * q], [x0, y + 6]]); c.fill(); } S.puff(c, x0, y, 90 * a + 20, "#ffe9bb", 0.95); S.puff(S.g, x0 - 470, y + 258, 46, "#ffe2a8", 0.9 * a); }
        S.puff(c, 400, 12, 330, "#ffd596", 0.42, 34); S.puff(c, -184, -88, 60, "#ff2a1a", 0.8); c.restore();
    });
    S.cam(cam, 1.12, (c) => {                                            // walks in from the right, lowers, throws the head up, roars
        c.save(); c.translate(lerp(800, 196, rise) + Math.max(0, hw - 800) * 0.3, keys(t, [[CUT, -170], [STEP, -60], [1680, 0], [HIT, -96, ease.out2], [3800, -84]]) + step * 10 + Math.sin(T * 5) * 3); c.scale(1.14, 1.14);
        rex(S, c, t, { head: keys(t, [[CUT, -0.1], [STEP, -0.16], [1720, -0.2], [HIT, 0.2, ease.out3], [2900, 0.16], [3500, 0.02]]) + roar * Math.sin(t * 0.043) * 0.012, jaw: 0.05 + roar * 0.64 + roar * Math.sin(t * 0.06) * 0.016, lamp, bolt: 0.2 + 0.95 * bolt });
        c.restore();
        if (roar > 0.05) { const m = (after + 120) * 0.0016; c.save(); c.globalCompositeOperation = "lighter"; for (let i = 0; i < 26; i++) { if (m < i / 26) break; const k = (m - i / 26) % 1; S.puff(c, -40 - k * 520, 70 + (hash(i) - 0.5) * 240 * k + k * 40, 50 + 170 * k, "#f2e6d2", 0.42 * roar * (1 - k) * clamp(k * 5), 40 + 90 * k); } c.restore(); }   // breath
        S.sparks({ t0: HIT - 20, n: 46, x: -40, y: 80, speed: [500, 2300], dir: Math.PI - 0.05, spread: 0.95, cols: ["#ffeccb", "#cfe6f2"], seed: 4, life: [260, 700], grav: 900, w: 2.6, trail: 22 });
    });
    const sx = 60 + roar * 78;                                           // rain, blown away by the roar
    for (const [n, v, w, a, l] of [[90, 1.7, 1.5, 0.2, 46], [34, 2.4, 2.8, 0.22, 100]]) { ctx.strokeStyle = `rgba(196,220,236,${a + bolt * 0.18})`; ctx.lineWidth = w; ctx.beginPath(); for (let i = 0; i < n; i++) { const y = ((t * v * (0.85 + 0.3 * hash(i + n)) + hash(i * 3 + n) * 1200) % 1200) - 620, x = (hash(i + n * 2) - 0.5) * S.w * 1.25 - y * (sx / 700); ctx.moveTo(x, y); ctx.lineTo(x - (sx * l) / 700, y + l); } ctx.stroke(); }
    ctx.strokeStyle = "rgba(200,225,240,0.4)"; ctx.lineWidth = 1.5; ctx.beginPath(); for (let i = 0; i < 46; i++) { const u = t * 0.004 + hash(i), k = u % 1, n = Math.floor(u), x = (hash(i * 7 + n) - 0.5) * S.w, y = 290 + hash(i * 5 + n) * 200; ctx.moveTo(x + 14 * k + 4, y); ctx.ellipse(x, y, 4 + 14 * k, 1 + 4 * k, 0, 0, TAU); } ctx.stroke();
}
function boltLine(S, k) {
    const r = rng(12), a = (1 - k) ** 1.5, pts = [], b = []; let x = 170, y = -500;
    for (let i = 0; i < 13; i++) { pts.push([x, y]); x += (r() - 0.42) * 74; y += 34 + r() * 20; }
    [x, y] = pts[4]; for (let i = 0; i < 7; i++) { b.push([x, y]); x += 24 + r() * 34; y += 20 + r() * 30; }
    S.beam((c) => poly(c, pts, false), "#8fc4ff", 5, a); S.beam((c) => poly(c, b, false), "#8fc4ff", 2.4, a * 0.8);
}

/* ---------- the word: heavy hand-cut letters, yellow to red with a black edge ---------- */
function letters(S, size) {
    const L = S.title(size, 2.15), w = size * 0.2, e = w * 0.46, mid = w * 0.43, out = [];
    if (!L) return null;
    for (const g of L.glyphs) for (const l of g.lines) for (let i = 1; i < l.length; i++) {       // every stroke is a wedge of its own
        const a = l[i - 1], b = l[i], an = Math.atan2(b[1] - a[1], b[0] - a[0]), u = [Math.cos(an), Math.sin(an)], n = out.length, h = (k) => w * (0.46 + 0.17 * hash(n * 7 + k));
        const A = [a[0] - u[0] * e, a[1] - u[1] * e], B = [b[0] + u[0] * e, b[1] + u[1] * e], m = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2], o = (p, d) => [p[0] - u[1] * d, p[1] + u[0] * d];
        out.push([o(A, h(1)), o(m, mid), o(B, h(2)), o(B, -h(3)), o(m, -mid), o(A, -h(4))]);
    }
    return out;
}
function wordPic(S) {
    const size = 100, W = Math.min(S.w, 1500);
    return S.bake("word" + S.text, W, 280, (c) => {
        const L = letters(S, size), gr = shade(c, 0, -58, 0, 58, [[0, "#ffe24a"], [0.42, "#ffb01c"], [0.62, "#f0521a"], [1, "#b3120c"]]);
        const run = (lw, col) => {
            c.lineWidth = lw; c.strokeStyle = c.fillStyle = col; c.lineJoin = "miter"; c.miterLimit = 2; c.beginPath();
            if (L) { for (const p of L) poly(c, p); if (lw) c.stroke(); for (const p of L) { c.beginPath(); poly(c, p); c.fill(); } return; }
            c.textAlign = "center"; c.textBaseline = "middle"; S.fitText(c, S.text, "900 $px Impact, system-ui, sans-serif", size); if (lw) c.strokeText(S.text, 0, 0); c.fillText(S.text, 0, 0);
        };
        c.shadowColor = "rgba(0,0,0,0.9)"; c.shadowBlur = 26; run(21, "#0a0503"); c.shadowBlur = 0; run(13, "#d8200f"); run(7, "#140604"); run(0, gr);
    });
}
function title(S, t) {
    const k = seg(t, HIT + 260, HIT + 560, ease.out4), s = lerp(1.5, 1, k) * (1 + (t - HIT) * 0.000016), W = Math.min(S.w, 1500), { ctx } = S;
    const b = wordPic(S);
    ctx.save(); ctx.globalAlpha = clamp(k * 1.6); ctx.translate(0, 356); ctx.scale(s, s); ctx.drawImage(b, -W / 2, -140, W, 280); ctx.restore();
}

export default {
    id: "film-storm-rex", dur: 3800, hit: HIT, hold: 40,
    draw(S, t) {
        if (!S.baked.has("gate")) warm(S, [[REX_NECK, "rexN"], [REX_JAW, "rexJ"], [REX_TOP, "rexT"]], [gatePic(S), jeepPic(S), wordPic(S)]);     // nothing is painted or sent to the card later
        if (t < CUT) cup(S, t); else park(S, t);
        S.bloom(0.9); if (t > HIT + 260) title(S, t);
        S.flash(t >= CUT ? 0.3 * Math.exp(-(t - CUT) / 90) : 0, "#bfe0ff"); S.bars = barsFor(S, 0.4, 426); S.grainA = 0.06;
    },
};
