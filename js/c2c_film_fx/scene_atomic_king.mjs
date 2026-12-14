/** Atomic king: a giant in the smoke of a burning city. The back plates light up one by one, then the blue beam. */
import { TAU, clamp, ease, hash, keys, lerp, poly, rng, seg } from "./lib.mjs";
import { closed, crease, drawPart, fbm, field, folds, fuse, hide, lump, noise, part, sculpt, shade, skin, aside, barsFor, warm, wide } from "./monster_sculpt.mjs";

const CHARGE = 520, LAST = 1620, HIT = 2000, OFF = 3150;
// lamps: 0 fire of the city from below, 1 blue from the plates behind, 2 blue from the beam in front
const LAMPS = [
    { d: [-0.25, 0.8, 0.42], c: [0.62, 0.25, 0.12], wrap: 0.25, spec: 0.1, pow: 14, rim: 0.5 },
    { d: [0.8, -0.52, 0.1], c: [0.42, 1.0, 1.75], spec: 0.35, pow: 14, rim: 1.5, shadow: true },
    { d: [-0.86, -0.12, 0.42], c: [0.62, 1.2, 1.8], spec: 0.4, pow: 20, rim: 0.4, shadow: true }];
const HULL = [[-152, -240], [-136, -300], [-100, -326], [-56, -332], [-14, -302], [8, -240], [38, -148], [92, -62], [132, 34], [160, 118], [214, 190], [306, 230], [430, 234], [560, 196], [690, 112], [800, 0], [816, 16], [736, 166], [610, 262], [470, 318], [336, 356], [262, 430], [262, 620], [-160, 620], [-165, 430], [-192, 330], [-226, 220], [-238, 110], [-228, 20], [-200, -50], [-162, -100], [-140, -150], [-146, -200], [-152, -240]];
const ARM = [[-158, -20], [-140, -62], [-100, -74], [-66, -48], [-50, 10], [-54, 74], [-60, 128], [-92, 160], [-140, 172], [-196, 170], [-224, 172], [-256, 188], [-290, 202], [-290, 202], [-266, 178], [-244, 160], [-282, 166], [-318, 158], [-318, 158], [-280, 148], [-246, 138], [-276, 124], [-298, 98], [-298, 98], [-258, 108], [-220, 126], [-180, 126], [-140, 110], [-128, 84], [-146, 40], [-158, -20]];
const THIGH = [[-120, 300], [-60, 226], [30, 206], [112, 236], [166, 310], [182, 420], [150, 620], [-90, 620], [-118, 460], [-120, 300]];
// the head is modelled three times larger and then put on the neck
const CRANE = [[-236, 26], [-254, 4], [-250, -38], [-228, -62], [-184, -72], [-138, -80], [-104, -104], [-62, -124], [-6, -126], [60, -112], [124, -84], [176, -34], [186, 30], [150, 78], [90, 80], [44, 56], [-10, 44], [-70, 40], [-130, 34], [-190, 40], [-236, 26]];
const CHIN = [[112, 20], [40, 34], [-30, 36], [-100, 32], [-170, 30], [-212, 34], [-232, 54], [-222, 86], [-176, 108], [-100, 114], [-20, 124], [60, 130], [124, 110], [140, 60], [112, 20]];
const HS = 0.47, HX = -104, HY = -276;                                   // head size and neck joint
const tooth = (c, x, y, l, w, s) => { c.moveTo(x - w / 2, y - s * 8); c.quadraticCurveTo(x - w * 0.5, y + s * l * 0.5, x + 3, y + s * l); c.quadraticCurveTo(x + w * 0.6, y + s * l * 0.4, x + w / 2, y - s * 8); c.closePath(); };

/** A back plate: a jagged maple leaf standing on its root. h tall, base at 0,0, points up. */
function plate(h, seed) {
    const r = rng(seed), L = [], Rr = [], w = h * (h < 72 ? 0.6 : 0.54), N = h < 72 ? 3 : h < 110 ? 5 : 6;
    for (const [side, out] of [[-1, L], [1, Rr]]) for (let i = 0; i < N; i++) { const k = i / N, sp = w * (1 - k) ** 0.8 * (0.85 + 0.35 * r()); out.push([side * sp * 0.68, -h * (k * 0.8 + 0.06)], [side * sp * (1.02 + 0.26 * r()) * (i === N - 1 ? 0.72 : 1), -h * (k * 0.76 + 0.17 + 0.05 * r())]); }
    return [[-w * 0.34, h * 0.14], ...L, [w * 0.06 * (r() - 0.5), -h * 1.22], ...Rr.reverse(), [w * 0.34, h * 0.14]];
}
// plates along the spine: [x, y, height, lean]. Tail first: this is the order they light up in.
const SPINE = [[724, 78, 26, -0.75], [650, 140, 38, -0.62], [568, 188, 50, -0.4], [480, 222, 62, -0.16], [390, 234, 78, 0.06], [302, 226, 100, 0.34], [222, 188, 126, 0.62], [164, 110, 154, 0.86], [122, 16, 172, 0.98], [78, -76, 156, 1.0], [28, -158, 120, 0.94], [-16, -220, 80, 0.82], [-52, -276, 46, 0.66]];
const BACK = SPINE.map(([x, y, h, a], i) => ({ x: x + 18 * Math.cos(a), y: y + 16, h: h * 0.72, a: a + 0.2 * (i % 2 ? 1 : -0.5), pts: plate(h * 0.72, i + 31) }));
const PLATES = SPINE.map(([x, y, h, a], i) => ({ x, y, h, a, pts: plate(h, i + 3) }));
const litAt = (i) => CHARGE + ((LAST - CHARGE) * i) / (PLATES.length - 1);

const [BODY, SKULL, MAW, SPIKES, SMOKE, PUFF, CITY] = await (async () => {
    const bark = folds(hide(4.2, 2.6, 12), 11, 0.97, 0.22, 11, 60, -900, -800);      // deep upright furrows, like burnt wood
    const look = (c) => { skin(c, "#4b4a49", "#1f1f21", "#74706a"); };
    const hull = await sculpt({
        box: [-235, -335, 825, 440], q: 1.05, R: 130, fat: 0.85, amp: 46, soft: 2, lamps: LAMPS, mask: (c) => { closed(c, HULL); c.fill(); },
        relief: (c) => {
            lump(c, -160, 10, 90, 70, 0.2, 0.75); lump(c, -60, -50, 90, 60, 0.6, 0.5); lump(c, -130, -150, 60, 70, 0, -0.3); lump(c, -100, 140, 110, 60, 0, 0.3); lump(c, 20, -20, 80, 130, -0.5, 0.35); lump(c, -110, -240, 50, 60, 0.3, 0.3); lump(c, 60, 190, 120, 60, 0.6, -0.4);
            for (let i = 0; i < 7; i++) crease(c, [[-240 + i * 4, 10 + i * 46], [-176, 30 + i * 46], [-90, 14 + i * 44]], 9, -0.2);
            for (let i = 0; i < 15; i++) crease(c, ((d) => [[244 + i * 36, 224 - d], [266 + i * 36, 290 - d], [262 + i * 36, 380 - d]])(1.25 * Math.max(0, i - 4) ** 2), 8, -0.35);
        }, bump: bark, skin: look });
    const thigh = await sculpt({ box: [-130, 195, 195, 440], q: 1.05, R: 110, fat: 0.8, amp: 24, lamps: LAMPS, mask: (c) => { closed(c, THIGH); c.fill(); }, relief: (c) => { lump(c, 10, 300, 110, 70, 0.3, 0.6); for (let i = 0; i < 5; i++) crease(c, [[-110, 330 + i * 34], [20, 350 + i * 30], [160, 330 + i * 36]], 12, -0.35); }, bump: bark, skin: look });
    const arm = await sculpt({ box: [-325, -85, -40, 215], q: 1.05, R: 42, fat: 0.95, amp: 16, lamps: LAMPS, mask: (c) => { closed(c, ARM); c.fill(); }, relief: (c) => { lump(c, -106, -16, 50, 56, 0, 0.7); lump(c, -164, 96, 56, 28, -0.8, 0.6); crease(c, [[-136, 96], [-104, 104], [-66, 84]], 10, -0.6); lump(c, -230, 148, 26, 24, 0, 0.6); }, bump: hide(3, 2, 9), skin: look });
    // head
    const tops = await sculpt({ box: [-250, 0, 60, 90], q: 0.6, R: 8, fat: 1.2, soft: 1, lamps: LAMPS, mask: (c) => { c.beginPath(); for (let i = 0; i < 17; i++) tooth(c, -232 + i * 17, 34 + (i > 8 ? (i - 8) * 1.6 : 0), 20 + 20 * hash(i + 2), 12, 1); c.fill(); }, skin: (c) => { c.fillStyle = "#cfc3a4"; c.fillRect(-400, -100, 800, 400); } });
    const skull = await sculpt({
        box: [-265, -140, 200, 95], q: 0.72, R: 74, fat: 0.85, amp: 40, soft: 1, lamps: LAMPS, mask: (c) => { closed(c, CRANE); c.fill(); },
        relief: (c) => {
            lump(c, -92, -92, 76, 24, 0.24, 1); lump(c, -78, -60, 34, 20, 0.2, -1); lump(c, -78, -60, 24, 14, 0.2, -0.8); lump(c, -216, -40, 34, 26, 0, 0.5); lump(c, -226, -34, 12, 8, -0.4, -1);
            lump(c, 60, 10, 90, 54, 0.3, 0.6); lump(c, -150, -24, 74, 22, -0.1, 0.45); lump(c, 20, -50, 60, 40, 0, -0.35); crease(c, [[-236, 18], [-150, 24], [-60, 30], [40, 48]], 11, -0.6);
            for (let i = 0; i < 6; i++) crease(c, [[-206 + i * 26, 14], [-196 + i * 24, -16], [-180 + i * 20, -44]], 6, -0.45);
        }, bump: folds(hide(6, 4, 17), 12, 0.5, 0.86, 26, 80, -900, -800), skin: look });
    const jaw = await sculpt({ box: [-245, 10, 160, 140], q: 0.72, R: 50, fat: 0.9, amp: 26, soft: 1, lamps: LAMPS, mask: (c) => { closed(c, CHIN); c.fill(); }, relief: (c) => { crease(c, [[-226, 50], [-120, 50], [20, 52]], 10, -0.6); lump(c, 70, 76, 70, 44, 0, 0.5); }, bump: hide(8, 5, 20), skin: look });
    const lows = await sculpt({ box: [-235, -10, 60, 60], q: 0.72, R: 8, fat: 1.2, soft: 1, lamps: LAMPS, mask: (c) => { c.beginPath(); for (let i = 0; i < 14; i++) tooth(c, -212 + i * 18, 42, 18 + 18 * hash(i + 12), 12, -1); c.fill(); }, skin: (c) => { c.fillStyle = "#cfc3a4"; c.fillRect(-400, -100, 800, 400); } });
    // plates, unlit: thin shells with ribs running to every tip
    const mk = (list) => (c) => { for (const p of list) { c.save(); c.translate(p.x, p.y); c.rotate(p.a); c.beginPath(); poly(c, p.pts); c.fill(); c.restore(); } };
    const ribs = (list) => (c) => { for (const p of list) { c.save(); c.translate(p.x, p.y); c.rotate(p.a); for (let i = 2; i < p.pts.length - 1; i += 2) { const q = p.pts[i]; crease(c, [[0, p.h * 0.1], [q[0] * 0.4, q[1] * 0.6], q], p.h * 0.07, 0.6); } c.restore(); } };
    const leaf = async (list) => sculpt({ box: [-100, -345, 740, 340], q: 1.1, R: 9, fat: 0.9, amp: 14, soft: 1, lamps: LAMPS, mask: mk(list), relief: ribs(list), bump: (x, y) => fbm(x / 7, y / 7, 3) * 4, skin: (c) => { c.fillStyle = "#6b6a68"; c.fillRect(-400, -500, 1400, 1200); } });
    const spikes = fuse([await leaf(BACK), await leaf(PLATES)]);
    const smoke = await field([-920, -520, 920, 520], 0.26, (x, y) => { const w = fbm(x / 230 + 3, y / 190, 4), v = fbm(x / 210 + w * 2.4, y / 170 + w * 2, 5), k = clamp((v - 0.3) * 2.2), low = clamp((y + 330) / 620), f = low ** 1.7 * (0.35 + 0.9 * k); return [16 + 20 * k + 205 * f, 19 + 24 * k + 78 * f, 27 + 34 * k + 22 * f, 1]; });
    const puff = await field([-300, -150, 300, 150], 0.45, (x, y) => { const w = fbm(x / 80, y / 60, 3), v = fbm(x / 90 + w * 2, y / 64 + w * 1.6 + 5, 5), m = clamp(1.2 - Math.hypot(x / 290, y / 142) * 1.2), l = clamp((v - 0.4) * 2.4); return [34 + 60 * l, 32 + 46 * l, 38 + 44 * l, clamp((v - 0.3) * 2.6) * m]; });
    const city = await field([-920, -420, 920, 520], 0.8, (() => {        // ranks of towers with lit windows and burning gaps
        const ROW = [[34, 250, 130, 0.55], [52, 296, 170, 0.28], [78, 372, 190, 0.07]];
        return (x, y) => {
            for (let l = 2; l >= 0; l--) {
                const [w, base, vary, fog] = ROW[l], id = Math.floor((x + 2000) / w), fx = (x + 2000) / w - id, h = hash(id * 3.7 + l * 50), hit = Math.exp(-(((x - 60) / 430) ** 2)), tall = (h * vary + 40) * (1 - hit * (l === 2 ? 0.75 : 0.6)), ruin = hash(id + l * 9) > 0.6 ? fbm(x / 9, l * 7, 3) * 40 : 0, top = base - tall + ruin + (hash(id * 5 + l) > 0.7 && Math.abs(fx - 0.5) < 0.12 ? -22 : 0);
                if (y < top || fx < 0.04) continue;
                const side = fx < 0.35 ? 1.6 : 1, cx = Math.floor(fx * (w / 8)), cy = Math.floor(y / 11), win = fx > 0.1 && fx < 0.92 && (fx * (w / 8)) % 1 > 0.35 && (y / 11) % 1 > 0.45 && y > top + 8 ? hash(id * 91 + cx * 7 + cy * 13 + l * 3) : 0, low = clamp((y - base + 130) / 170);
                let c = [13 * side + 70 * low * (1 - l * 0.2), 13 * side + 26 * low, 19 * side + 8 * low]; if (win > 0.8 && l) c = win > 0.93 ? [255, 190, 110] : [150, 92, 46];
                return [lerp(c[0], 116, fog), lerp(c[1], 48, fog), lerp(c[2], 30, fog), 1];
            }
            return [0, 0, 0, 0];
        };
    })());
    return [fuse([hull, thigh, arm]), fuse([tops, skull], (x) => 1 - ease.inOut(clamp((x - 84) / 80))), fuse([lows, jaw], (x) => 1 - ease.inOut(clamp((x - 70) / 60))), spikes, smoke, puff, city];
})();

const bank = (S, c, x, y, w, h, a, f = 1) => { if (a <= 0.004) return; const o = c.globalAlpha; c.globalAlpha = o * Math.min(1, a); c.save(); c.translate(x, y); c.scale(f, 1); c.drawImage(part(S, "puff", PUFF), -w, -h, w * 2, h * 2); c.restore(); c.globalAlpha = o; };

function plates(S, c, g, t, power) {
    PLATES.forEach((p, i) => {
        const s = t - litAt(i); if (s < 0) return;
        const pop = Math.exp(-s / 150), a = clamp(s / 70) * (0.72 + 0.28 * Math.sin(t * 0.016 - i * 0.7)) * power; if (a <= 0.01) return;
        for (const q of [BACK[i], p]) {
            const gr = c.createLinearGradient(0, p.h * 0.1, 0, -q.h); gr.addColorStop(0, "#bdf1ff"); gr.addColorStop(0.22, "#4fb9f5"); gr.addColorStop(0.6, "#1a66d8"); gr.addColorStop(1, "#0a2f9c");
            for (const k of [c, g]) { k.save(); k.translate(q.x, q.y); k.rotate(q.a); k.globalAlpha = a * (k === g ? 0.3 : q === p ? 0.85 : 0.3); k.globalCompositeOperation = "lighter"; k.fillStyle = k === g ? "#2f9dff" : gr; k.beginPath(); poly(k, q.pts); k.fill(); if (k === c && q === p) { k.strokeStyle = "#e9fbff"; k.lineWidth = 1.1 + 3 * pop; k.globalAlpha = a * (0.5 + 0.5 * pop); k.stroke(); } k.restore(); }
        }
        const mx = p.x + Math.sin(p.a) * p.h * 0.5, my = p.y - Math.cos(p.a) * p.h * 0.5;
        c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, mx, my, p.h * 1.9 + 40, "#2a8cff", 0.16 * a + 0.5 * pop * power); c.restore(); S.puff(g, mx, my, p.h * 0.9, "#4ab4ff", 0.7 * pop * power);
    });
}

function king(S, c, g, t, o, inside) {
    drawPart(S, c, "kS", SPIKES, [1.1, 0.2 * o.back, o.beam * 0.12]); plates(S, c, g, t, o.power);
    drawPart(S, c, "kB", BODY, [1, o.back, o.beam * 0.42]);
    c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, -150, -90, 150, "#2a8cff", 0.35 * o.throat, 120); S.puff(c, -148, -220, 70, "#6cd2ff", 0.6 * o.throat); c.restore();
    c.save(); c.translate(HX, HY); c.rotate(o.head); c.scale(HS, HS);
    const th = -o.jaw, inJaw = (fn) => { c.save(); c.translate(96, 34); c.rotate(th); c.translate(-96, -34); fn(); c.restore(); };
    if (o.jaw > 0.03) { const J = (x, y) => [96 + (x - 96) * Math.cos(th) - (y - 34) * Math.sin(th), 34 + (x - 96) * Math.sin(th) + (y - 34) * Math.cos(th)]; const hot = clamp(o.throat * 0.7 + o.beam), mg = c.createRadialGradient(20, 60, 10, -20, 60, 230), m3 = (a, b) => `rgb(${a.map((v, i) => Math.round(lerp(v, b[i], hot)))})`; mg.addColorStop(0, m3([24, 6, 6], [225, 250, 255])); mg.addColorStop(0.5, m3([60, 18, 14], [60, 150, 225])); mg.addColorStop(1, m3([50, 16, 14], [12, 50, 110])); c.fillStyle = mg; c.beginPath(); poly(c, [[-210, 26], [40, 40], [110, 50], J(60, 70), J(-190, 66)]); c.fill(); }
    c.restore(); inside(); c.save(); c.translate(HX, HY); c.rotate(o.head); c.scale(HS, HS);                   // the beam leaves from between the jaws
    inJaw(() => drawPart(S, c, "kJ", MAW, [1, o.back * 0.5, o.beam])); drawPart(S, c, "kH", SKULL, [1, o.back * 0.8, o.beam]);
    const e = 0.55 + 0.45 * clamp(o.power); c.save(); c.translate(-84, -60); c.rotate(0.16); c.fillStyle = "#050404"; c.beginPath(); c.ellipse(0, 0, 19, 11, 0, 0, TAU); c.fill(); c.fillStyle = `rgb(${255 * e},${205 * e},${110 * e})`; c.beginPath(); c.ellipse(-1, 1, 13, 7.5, 0, 0, TAU); c.fill(); c.fillStyle = "#080302"; c.beginPath(); c.arc(-3, 0, 4.6, 0, TAU); c.fill(); c.fillStyle = "#fff"; c.beginPath(); c.arc(-6, -2, 1.8, 0, TAU); c.fill(); c.restore();
    c.restore();
}
/** The mouth in body units. */
const mouth = (o) => { const x = -40 * HS, y = 60 * HS, a = o.head; return [HX + x * Math.cos(a) - y * Math.sin(a), HY + x * Math.sin(a) + y * Math.cos(a)]; };

function beam(S, c, g, t, m, end, k) {
    const dx = end[0] - m[0], dy = end[1] - m[1], L = Math.hypot(dx, dy), a = Math.atan2(dy, dx);
    for (const q of [c, g]) {
        q.save(); q.translate(m[0], m[1]); q.rotate(a); q.globalCompositeOperation = "lighter";
        const run = (w0, w1, col, al, wob) => { q.globalAlpha = al * k; q.fillStyle = col; q.beginPath(); q.moveTo(0, -w0); const top = [], bot = []; for (let i = 0; i <= 26; i++) { const u = i / 26, w = lerp(w0, w1, u ** 0.7) * (1 + wob * (noise(u * 14 - t * 0.03, 3) - 0.5)); top.push([u * L, -w]); bot.push([u * L, w]); } poly(q, [...top, ...bot.reverse()]); q.fill(); };
        if (q === c) { run(13, 46, "#0b46d8", 0.55, 0.9); run(9, 30, "#2aa0ff", 0.75, 0.6); run(6, 18, "#b8f0ff", 0.95, 0.35); run(4, 11, "#ffffff", 1, 0.2); } else run(16, 40, "#2f9dff", 0.95, 0.4);
        q.restore();
    }
    c.save(); c.translate(m[0], m[1]); c.rotate(a); c.globalCompositeOperation = "lighter"; c.lineWidth = 2.6;                // arcs winding round the beam
    for (let j = 0; j < 3; j++) { c.strokeStyle = j ? "#59c2ff" : "#e6fbff"; c.globalAlpha = 0.7 * k; c.beginPath(); for (let i = 0; i <= 60; i++) { const u = i / 60, w = lerp(16, 54, u ** 0.7), y = Math.sin(u * 22 - t * 0.04 + j * 2.1) * w + (noise(u * 30 - t * 0.05, j * 5) - 0.5) * 16; c[i ? "lineTo" : "moveTo"](u * L, y); } c.stroke(); }
    c.restore();
}

function word(S) {
    const W = Math.min(S.w, 1500), size = 88;
    return S.bake("word" + S.text, W, 240, (c) => {                         // heavy steel, scarred, lit blue from the top right
        const path = (w, col) => { c.save(); S.word(c, { size, track: 2.7, w, col, join: "miter", cap: "square" }); c.restore(); };
        c.shadowColor = "rgba(0,6,16,0.95)"; c.shadowBlur = 24; path(31, "#03060b"); c.shadowBlur = 0; path(24, "#3f9fe8"); path(21, "#0b1119");
        path(17.5, shade(c, 0, -54, 0, 54, [[0, "#f4fbff"], [0.3, "#9fb6c6"], [0.52, "#3f4f5d"], [0.56, "#8da2b1"], [1, "#2a3641"]]));
        c.globalCompositeOperation = "source-atop"; const r = rng(4); for (let i = 0; i < 260; i++) { c.strokeStyle = r() > 0.5 ? "rgba(8,14,20,0.34)" : "rgba(235,250,255,0.2)"; c.lineWidth = 0.6 + r() * 2; const x = (r() - 0.5) * W, y = (r() - 0.5) * 130, l = 8 + r() * 40; c.beginPath(); c.moveTo(x, y); c.lineTo(x + l, y - l * (0.3 + r() * 0.4)); c.stroke(); }
    });
}

export default {
    id: "film-atomic-king", dur: 3900, hit: HIT, hold: 40,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT, T = t / 1000;
        if (!S.baked.has("word" + S.text)) warm(S, [[BODY, "kB"], [SKULL, "kH"], [MAW, "kJ"], [SPIKES, "kS"], [SMOKE, "smoke"], [PUFF, "puff"], [CITY, "city"]], [word(S)]);
        const lit = clamp((t - CHARGE) / (LAST - CHARGE)), fire = after < 0 ? 0 : clamp(after / 60) * (1 - seg(t, OFF, OFF + 260)), power = (0.55 + 0.45 * lit) * (after < 0 ? 1 : lerp(0.5, 1.15, fire)), inhale = seg(t, 1500, HIT - 120, ease.inOut) * (1 - seg(after, -60, 60));
        const o = { back: lit * power * 0.8, beam: fire * (0.9 + 0.1 * Math.sin(t * 0.07)), power, throat: inhale * 0.9 + fire, head: keys(t, [[0, 0.04], [1450, 0.0], [HIT - 110, 0.3, ease.inOut], [HIT + 50, -0.1, ease.out3], [OFF, -0.02], [3900, 0.12]]), jaw: keys(t, [[1500, 0], [HIT - 110, 0.2], [HIT + 40, 0.5, ease.out3], [OFF, 0.48], [OFF + 400, 0.16]]) };
        const cam = { x: aside(S, 0.25) + keys(t, [[0, 440], [LAST - 160, 20, ease.inOut], [HIT - 60, -96], [2500, -170, ease.out2], [3900, -150]]), y: keys(t, [[0, 96], [LAST - 160, -70, ease.inOut], [HIT - 60, -150], [2500, 6, ease.out2], [3900, 10]]), zoom: keys(t, [[0, 1.22], [LAST - 160, 1.22], [HIT - 60, 1.5, ease.in2], [HIT + 380, 1.1, ease.out3], [3900, 1.05]]), roll: keys(t, [[0, 0.02], [HIT, -0.015], [3900, 0.004]]), shake: fire * (5 + 9 * Math.exp(-Math.max(0, after) / 260)) + (t < CHARGE ? 0 : 1.5 * lit) };
        const glow = 0.5 * lit * power + fire;
        ctx.fillStyle = "#0b0b10"; ctx.fillRect(-hw, -500, S.w, 1000);
        S.cam(cam, 0.35, (c) => {
            wide(S, c, part(S, "smoke", SMOKE), -960 - 60 * Math.sin(T * 0.4), -540, 1960, 1080);
            c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, 240, -60, 640, "#1c63d8", 0.5 * glow, 460); if (fire) S.puff(c, -520, -60, 620, "#2f8cff", 0.5 * fire, 380); S.puff(c, -60, 330, 900, "#ff5a1e", 0.3 + 0.05 * Math.sin(T * 9), 240); c.restore();
        });
        S.cam(cam, 0.6, (c) => { for (let i = 0; i < 6; i++) bank(S, c, -700 + i * 280 + 26 * Math.sin(T + i), -40 + 60 * hash(i), 420, 260, 0.55, i % 2 ? 1 : -1); });
        const at = [60, 60]; let m;
        S.cam(cam, 1, (c, g) => {
            const y0 = at[1] + 5 * Math.sin(T * 2.2) + (after > 0 ? 5 * fire : 0), sc = 1;
            for (const k of [c, g]) { k.save(); k.translate(at[0], y0); k.scale(sc, sc); }
            m = mouth(o);
            king(S, c, g, t, o, () => {
            if (fire > 0.01) { const end = [-Math.max(1250, hw + 450), lerp(40, 270, seg(after, 0, 1000, ease.inOut)) - 60]; beam(S, c, g, t, m, end, fire); c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, m[0] - 80, m[1] + 22, 150, "#59c2ff", 0.6 * fire); S.puff(c, m[0] - 20, m[1] + 3, 40, "#ffffff", fire); S.puff(g, m[0] - 80, m[1] + 22, 46, "#7fd6ff", 0.7 * fire); c.restore(); }
            else if (inhale > 0.02) { c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, m[0] - 40, m[1], 90 * inhale, "#59c2ff", 0.9 * inhale); S.puff(g, m[0] - 40, m[1], 34, "#7fd6ff", inhale); for (let i = 0; i < 26; i++) { const v = (t * 0.0026 + hash(i)) % 1, a = hash(i + 4) * TAU, r = 170 * (1 - v) ** 1.5; S.puff(c, m[0] - 60 + Math.cos(a) * r, m[1] + Math.sin(a) * r * 0.8, 5 + 5 * v, "#9fe6ff", inhale * v); } c.restore(); }
            });
            for (const k of [c, g]) k.restore();
            // smoke in front of the body: thick at first, it glows with the plates
            const veil = keys(t, [[0, 0.95], [CHARGE, 0.8], [LAST, 0.42], [HIT + 200, 0.2], [3900, 0.3]]);
            for (let i = 0; i < 9; i++) bank(S, c, -520 + i * 150 + ((T * 46 * (0.6 + hash(i))) % 150), 40 + 250 * hash(i + 3) - 150 * (i % 3 === 0), 330 + 90 * hash(i + 5), 160, veil * (0.5 + 0.5 * hash(i + 9)), i % 2 ? 1 : -1);
        });
        S.cam(cam, 1.16, (c, g) => {
            wide(S, c, part(S, "city", CITY), -1180, -440, 2360, 1120);
            c.save(); c.globalCompositeOperation = "lighter";
            for (let i = 0; i < 7; i++) { const x = -760 + i * 250 + 60 * hash(i), y = 300 + 40 * hash(i + 2), f = 0.7 + 0.3 * Math.sin(T * (8 + i) + i); S.puff(c, x, y, 150, "#ff5a18", 0.5 * f, 110); for (let j = 0; j < 5; j++) { const v = (T * 1.3 + j / 5 + hash(i)) % 1; S.puff(c, x + 12 * Math.sin(T * 6 + j + i), y + 10 - v * 66, 22 * (1 - v) + 5, v < 0.4 ? "#ffd27a" : "#ff6a1c", 0.8 * (1 - v)); } }
            c.restore();
            for (let i = 0; i < 8; i++) bank(S, c, -960 + i * 270 + ((T * 30) % 270), 372 - 40 * hash(i + 2), 300, 120, 0.6, i % 2 ? 1 : -1);      // smoke between the towers
            if (after > 0) for (let i = 0; i < 7; i++) {                   // the beam walks through the towers
                const s = after - 90 - i * 130; if (s < 0 || s > 1500) continue; const x = -880 + i * 62, y = 196 + 26 * hash(i), k = Math.exp(-s / 330), b = clamp(s / 120) ** 0.5;
                c.save(); c.globalCompositeOperation = "lighter"; S.puff(c, x, y - 40 * b, 190 * b, "#ff7a24", 0.75 * k); S.puff(c, x, y - 20, 110 * b, "#ffe7b0", k); S.puff(g, x, y, 90 * b, "#ff9a3c", 0.7 * k); c.restore(); bank(S, c, x, y - 60 - s * 0.09, 90 + s * 0.12, 70 + s * 0.1, 0.8 * clamp(s / 300) * (1 - s / 1500), i % 2 ? 1 : -1);
                S.sparks({ t0: HIT + 90 + i * 130, n: 22, x, y, speed: [160, 900], dir: -Math.PI / 2, spread: 1.2, cols: ["#ffd9a0", "#ff9a3c", "#8fdcff"], seed: i + 2, life: [400, 1100], grav: 900, w: 3 });
            }
        });
        ctx.save(); ctx.globalCompositeOperation = "lighter"; for (let i = 0; i < 70; i++) { const v = (t * 0.00026 * (0.6 + hash(i)) + hash(i + 7)) % 1; S.puff(ctx, (hash(i + 1) - 0.5) * S.w + 50 * Math.sin(T * 1.2 + i) + 60 * v, 480 - v * 980, 2 + 4 * hash(i + 3) ** 2, i % 5 ? "#ff9a4a" : "#8fdcff", 0.9 * (1 - v)); } ctx.restore();    // embers
        S.bloom(1);
        const k = seg(t, HIT + 420, HIT + 760, ease.out3);
        if (k > 0) { ctx.fillStyle = shade(ctx, 0, 170, 0, 400, [[0, "rgba(3,5,10,0)"], [1, "rgba(3,5,10,0.82)"]]); ctx.globalAlpha = k; ctx.fillRect(-hw, 170, S.w, 340); ctx.save(); const W = Math.min(S.w, 1500), s = lerp(1.16, 1, k) + (t - HIT) * 0.00001; ctx.translate(0, 296); ctx.scale(s, s); ctx.drawImage(word(S), -W / 2, -120, W, 240); ctx.restore(); ctx.globalAlpha = 1; }
        S.flash(after >= 0 ? 0.34 * Math.exp(-after / 110) : 0, "#8fd4ff"); S.bars = barsFor(S, 0.8, 366); S.grainA = 0.06;
    },
};
