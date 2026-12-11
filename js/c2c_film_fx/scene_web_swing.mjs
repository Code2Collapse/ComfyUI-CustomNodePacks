/**
 * Rooftop swing: a hooded courier (our own character: teal suit, amber hood, long scarf) swings from building to building
 * at dusk, then hangs top-middle and rocks left and right with the title board under him.
 */
import { TAU, clamp, ease, hash, keys, lerp, rgba, seg } from "./lib.mjs";
import { figure, scarf } from "./figure.mjs";

const HIT = 1560, PINK = "#ff2e63", CYAN = "#08d9d6", YEL = "#fff34d";
const LOOK = { body: "#15506a", limb: "#103c52", back: "#0b2a3b", skin: "#e8b48c", hood: "#f39a2d", belt: "#f7c657", rim: "#ff8fb0", rim2: "#23e0e6", d1: [-3.4, -2.2], d2: [3.2, 0.6], s: 1.12 };
const A1 = [-430, -640], A2 = [640, -690], L1 = 560, L2 = 560;
const pend = (k, a, b) => lerp(a, b, (1 - Math.cos(Math.PI * k)) / 2);
const onLine = (A, L, th) => [A[0] + Math.sin(th) * L, A[1] + Math.cos(th) * L];

/** Where the courier's hand is, how he leans, and which line he holds. */
function travel(t) {
    if (t < 860) { const th = pend(seg(t, 200, 860), -1.12, 0.92); return { p: onLine(A1, L1, th), th, A: A1 }; }
    if (t < 1090) {
        const k = seg(t, 860, 1090), a = onLine(A1, L1, 0.92), b = onLine(A2, L2, -0.98);
        return { p: [lerp(a[0], b[0], k), lerp(a[1], b[1], k) - 34 * 4 * k * (1 - k)], th: 0.92 - k * (0.92 + 0.98 + TAU) + TAU * 0, spin: k, A: null };
    }
    const th = pend(seg(t, 1090, 1720), -0.98, 1.2);
    return { p: onLine(A2, L2, th), th, A: A2 };
}

export default {
    id: "film-web-swing", dur: 3700, hit: HIT, hold: 60,
    draw(S, t) {
        const { ctx } = S, hw = S.hw, after = t - HIT;
        const tw = Math.floor(t / 83.3) * 83.3;                      // figure on twos (12 pictures a second), camera smooth
        const q = travel(t < HIT ? lerp(tw, t, 0.55) : t);
        const follow = keys(t, [[0, -760], [300, -640, ease.out2], [860, 40], [1100, 330], [HIT, 760], [2000, 1010, ease.out3], [3700, 1070]]);
        const cam = { x: follow, y: keys(t, [[0, -40], [520, 30], [760, -60], [960, -190], [1090, -150], [1400, 10], [1700, 0]]), zoom: keys(t, [[0, 1.0], [520, 1.06], [960, 0.98], [HIT, 1.12], [1900, 1]]), roll: keys(t, [[0, 0.03], [520, 0], [900, -0.05], [1300, 0.01], [1800, 0]]), shake: after >= 0 ? 16 * Math.exp(-after / 110) : 0 };
        city(S, cam, t);
        if (after < 30) S.cam({ ...cam, x: cam.x }, 1, () => {
            if (q.A) line(S, q.A, q.p, t);
            if (t > 860 && t < 1090) { const k = seg(t, 980, 1080, ease.out3); if (k > 0) line(S, [lerp(q.p[0], A2[0], k), lerp(q.p[1], A2[1], k)], q.p, t); }
            courier(S, q.p, q.spin !== undefined ? -q.spin * TAU * 0.98 : -q.th * 0.85, q.spin !== undefined ? "tuck" : "swing", t, clamp(q.th ?? 0, -1, 1));
        });
        speed(S, t);
        if (after >= 0) burst(S, after);
        if (after > 40) board(S, t);
        S.bloom(0.8);
        for (let i = 0; i < 26 * S.I && after >= 0; i++) {           // paper scraps
            const s = after / 1000, x = (hash(i) - 0.5) * S.w * 1.1 + Math.sin(t * 0.004 + i) * 40, y = -260 + hash(i + 30) * 300 - 260 * (1 - Math.exp(-5 * s)) + 230 * s * (0.5 + hash(i + 60)), a = 1 - seg(after, 1500, 2100);
            ctx.save(); ctx.globalAlpha = a; ctx.translate(x, y); ctx.rotate(t * 0.004 * (hash(i + 9) - 0.5) * 4 + i); ctx.scale(1, Math.cos(t * 0.007 + i)); ctx.fillStyle = [YEL, PINK, CYAN, "#ffffff"][i % 4]; ctx.fillRect(-9, -6, 18, 12); ctx.restore();
        }
        S.flash(after >= 0 ? 0.34 * Math.exp(-after / 60) : 0, "#fff0f5");
        S.grainA = 0.035; S.bars = 0;
    },
};

function city(S, cam, t) {
    const { ctx } = S, hw = S.hw;
    S.cam(cam, 0.02, (c) => {
        const sky = c.createLinearGradient(0, -560, 0, 480);
        sky.addColorStop(0, "#150f33"); sky.addColorStop(0.35, "#4a1f63"); sky.addColorStop(0.62, "#c22f6d"); sky.addColorStop(0.82, "#ff7a59"); sky.addColorStop(1, "#ffb765");
        c.fillStyle = sky; c.fillRect(-hw - 80, -600, S.w + 160, 1200);
        for (let i = 0; i < 40; i++) S.puff(c, (hash(i) - 0.5) * S.w, -500 + hash(i + 7) * 330, 2.5 + hash(i + 2) * 3, "#ffffff", 0.5);
        S.puff(c, 300, 200, 560, "#ffd08a", 0.75); S.puff(c, 300, 190, 150, "#fff4d6", 1);
        c.fillStyle = "#fff0cf"; c.beginPath(); c.arc(300, 190, 78, 0, TAU); c.fill();
        for (let i = 0; i < 7; i++) S.puff(c, -760 + i * 270 + t * 0.012, 20 + (i % 3) * 62, 340, i % 2 ? "#ff9a7a" : "#7d2f74", 0.5, 24);
    });
    for (const [key, par, wMin, wVar, hMin, hVar, base, col, top, win, q] of [
        ["far", 0.12, 50, 60, 150, 260, 520, "#8f3470", "#b6477a", 0.35, 0.6], ["mid", 0.34, 90, 90, 230, 340, 540, "#4a2160", "#712d72", 0.6, 0.8], ["near", 0.72, 190, 130, 250, 320, 560, "#1c1238", "#35204f", 1, 1]]) {
        const W = 3000;
        S.cam(cam, par, (c) => {
            const b = S.bake(key, W, 1100, (k) => {
                let x = -W / 2, i = 0;
                while (x < W / 2) {
                    const w = Math.min(W / 2 - x, wMin + hash(i * 3 + par * 100) * wVar), h = hMin + hash(i * 5 + par * 70) * hVar, y = base - h, lg = k.createLinearGradient(x, 0, x + w, 0);
                    lg.addColorStop(0, col); lg.addColorStop(0.82, col); lg.addColorStop(1, top); k.fillStyle = lg; k.fillRect(x, y, w + 1, h + 80);
                    k.fillStyle = top; k.fillRect(x - 3, y - 7, w + 6, 9);
                    if (hash(i + 11) > 0.45) { k.fillStyle = col; const a = x + w * 0.3; k.fillRect(a, y - 46, w * 0.24, 42); k.fillRect(a + 3, y - 4, 5, 10); k.beginPath(); k.moveTo(a - 5, y - 44); k.lineTo(a + w * 0.12, y - 70); k.lineTo(a + w * 0.24 + 5, y - 44); k.fill(); }
                    if (hash(i + 17) > 0.6) { k.strokeStyle = col; k.lineWidth = 4; k.beginPath(); k.moveTo(x + w * 0.75, y); k.lineTo(x + w * 0.75, y - 90); k.stroke(); k.fillStyle = "#ff5a5a"; k.beginPath(); k.arc(x + w * 0.75, y - 92, 4, 0, 7); k.fill(); }
                    const cw = key === "near" ? 30 : key === "mid" ? 19 : 12, ch = cw * 1.5;
                    for (let r = y + ch * 0.8, j = 0; r < base + 40; r += ch, j++) for (let a = x + cw * 0.6, m = 0; a < x + w - cw * 0.8; a += cw, m++) {
                        const v = hash(i * 91 + j * 13 + m * 7);
                        k.globalAlpha = win * (v > 0.55 ? 0.95 : 0.16); k.fillStyle = v > 0.86 ? "#8ff3ff" : v > 0.55 ? "#ffd27a" : "#000010"; k.fillRect(a, r, cw * 0.55, ch * 0.55);
                    }
                    k.globalAlpha = 1; x += w + (key === "near" ? 70 + hash(i) * 60 : 4); i++;
                }
            }, q);
            const off = Math.floor((cam.x * par + hw) / W) * W;
            for (const o of [-W, 0, W]) c.drawImage(b, off + o - W / 2, -550, W, 1100);
        });
        S.cam(cam, 0.02, (c) => { const h = c.createLinearGradient(0, 100, 0, 520); h.addColorStop(0, rgba("#ff8a66", 0)); h.addColorStop(1, rgba(key === "near" ? "#3a1650" : "#ff7f6a", key === "near" ? 0.55 : 0.42)); c.fillStyle = h; c.fillRect(-hw - 80, 100, S.w + 160, 500); });
    }
}

/** The swing line: a thin bright cable with a hook. */
function line(S, a, b, t) {
    const sag = Math.sin(t * 0.03) * 5, mx = (a[0] + b[0]) / 2 + sag, my = (a[1] + b[1]) / 2;
    S.ctx.strokeStyle = "rgba(20,8,40,0.55)"; S.ctx.lineWidth = 9; S.ctx.beginPath(); S.ctx.moveTo(...a); S.ctx.quadraticCurveTo(mx, my, ...b); S.ctx.stroke();
    S.beam((c) => { c.moveTo(...a); c.quadraticCurveTo(mx, my, ...b); }, "#bff7ff", 3.4, 0.95);
}

/** Pose is built around the holding hand at 0,0. */
function courier(S, p, rot, kind, t, lead = 0) {
    const { ctx } = S, sw = kind === "hang" ? Math.sin(t * 0.006) * 14 : 0;
    const P = kind === "tuck"
        ? { hip: [-34, 40], lean: 0.55, hand: [86, 62], hand2: [70, 96], foot: [70, 116], foot2: [30, 150], head: 0.5, footA: 0.9 }
        : kind === "hang"
            ? { hip: [-22, 262], lean: 0.04, hand: [4, 0], hand2: [96, 196], foot: [62, 418], foot2: [-70, 424], head: 0.1, footA: 0 }
            : { hip: [-44 - lead * 22, 262], lean: 0.16 + lead * 0.06, hand: [0, 0], hand2: [-128, 190 + lead * 34], foot: [84 + lead * 66, 346 - lead * 54], foot2: [-96 + lead * 60, 446 - lead * 22], head: 0.12, footA: 0.5 - lead * 0.5 };
    ctx.save(); ctx.translate(...p); ctx.rotate(rot);
    const up = [Math.sin(P.lean), -Math.cos(P.lean)], nk = [P.hip[0] + up[0] * 140, P.hip[1] + up[1] * 140];
    const back = kind === "hang" ? [-0.75, 0.66] : [-0.93, -0.2 - lead * 0.3];
    scarf(ctx, [nk[0] - 12, nk[1] + 4], back, kind === "hang" ? 150 : 230, "#ff4f7d", t, 24);
    const j = figure(ctx, P, LOOK, 1), h = j.head;
    ctx.fillStyle = "#0b2233"; ctx.beginPath(); ctx.ellipse(h[0] + 14, h[1] - 3, 13, 8.5, 0.12, 0, TAU); ctx.fill();     // round work goggles
    ctx.strokeStyle = "#ffe08a"; ctx.lineWidth = 3.5; ctx.stroke(); ctx.fillStyle = "#aefcff"; ctx.beginPath(); ctx.ellipse(h[0] + 17, h[1] - 6, 4.5, 2.6, 0.3, 0, TAU); ctx.fill();
    ctx.strokeStyle = "#f7c657"; ctx.lineWidth = 7; ctx.beginPath(); ctx.moveTo(j.chest[0] - 26, j.chest[1] - 12); ctx.lineTo(j.hip[0] + 22, j.hip[1] - 10); ctx.stroke();      // bag strap and bag
    ctx.save(); ctx.translate(j.hip[0] - 30, j.hip[1] + 2); ctx.rotate(P.lean + 0.15); ctx.fillStyle = "#7a3f1c"; ctx.fillRect(-24, -20, 44, 36); ctx.fillStyle = "#a65a2a"; ctx.fillRect(-24, -20, 44, 14); ctx.fillStyle = "#f7c657"; ctx.fillRect(-6, -10, 9, 9); ctx.restore();
    ctx.restore();
    return j;
}

function speed(S, t) {
    const k = Math.max(0, 1 - Math.abs(t - 560) / 340, 1 - Math.abs(t - 1480) / 300); if (k <= 0) return;
    const { ctx } = S;
    ctx.save(); ctx.fillStyle = "#ffffff";
    for (let i = 0; i < 34; i++) {
        const y = (hash(i + Math.floor(t / 42) * 3) - 0.5) * 1000, len = 260 + hash(i + 5) * 560, x = S.hw - ((t * 3.4 + hash(i + 9) * 2600) % (S.w + len));
        if (Math.abs(y) < 170) continue;
        ctx.globalAlpha = k * 0.4; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + len, y - 1.5 - hash(i) * 5); ctx.lineTo(x + len, y + 1.5 + hash(i) * 5); ctx.fill();
    }
    ctx.restore();
}

/** Printed-comic burst: jagged star, dot screen, ink rays. */
function burst(S, after) {
    const { ctx } = S, k = seg(after, 0, 220, ease.outExpo), a = 1 - seg(after, 260, 560); if (a <= 0) return;
    ctx.save(); ctx.translate(0, 20); ctx.globalAlpha = a;
    for (const [r, col, off] of [[660, PINK, 0.1], [520, YEL, 0], [350, "#ffffff", 0.2]]) {
        ctx.fillStyle = col; ctx.beginPath();
        for (let i = 0; i < 36; i++) { const q = (i / 36) * TAU + off, d = (i % 2 ? 0.66 : 1 + hash(i + r) * 0.25) * r * k; ctx.lineTo(Math.cos(q) * d, Math.sin(q) * d * 0.7); }
        ctx.fill();
    }
    ctx.fillStyle = PINK;
    for (let x = -12; x <= 12; x++) for (let y = -8; y <= 8; y++) { const px = x * 30 + (y % 2) * 15, py = y * 26, d = Math.hypot(px, py * 1.4), r = 12 * clamp((d - 120) / 260) * k; if (r > 1 && d < 420 * k) { ctx.beginPath(); ctx.arc(px, py, r, 0, 7); ctx.fill(); } }
    ctx.restore();
}

/** The courier hangs top-middle and rocks left and right; the board hangs from his line. */
function board(S, t) {
    const { ctx } = S, s = (t - HIT - 40) / 1000, inK = ease.outBack(clamp(s / 0.42)), out = seg(t, 3320, 3680, ease.in3);
    const th = 0.2 * Math.exp(-0.42 * s) * Math.cos(s * 4.3), R = 1150, top = -500 - R + 72;
    const W = Math.min(1060, S.w * 0.84), H = 190, sc = W / 1080;
    S.ctx.save(); S.g.save();
    for (const c of [ctx, S.g]) { c.translate(0, top - (1 - inK) * 560 - out * 900); c.rotate(-th); c.translate(0, R); }
    const lag = -0.05 * Math.sin(s * 4.3) * Math.exp(-0.42 * s), by = 432;
    line(S, [0, -700], [8, 0], t);
    for (const x of [-1, 1]) { ctx.strokeStyle = "rgba(20,8,40,0.6)"; ctx.lineWidth = 8; ctx.beginPath(); ctx.moveTo(8, -20); ctx.lineTo(x * W * 0.4, by); ctx.stroke(); S.beam((c) => { c.moveTo(8, -20); c.lineTo(x * W * 0.4, by); }, "#bff7ff", 3, 0.95); }
    ctx.save(); ctx.translate(0, by); ctx.rotate(lag);               // painted steel sign with rivets and a worn edge
    ctx.fillStyle = "rgba(15,5,35,0.55)"; rr(ctx, -W / 2 + 14, 18, W, H, 20); ctx.fill();
    ctx.fillStyle = "#1a1030"; rr(ctx, -W / 2 - 9, -9, W + 18, H + 18, 26); ctx.fill();
    const lg = ctx.createLinearGradient(0, 0, 0, H); lg.addColorStop(0, "#fff9a8"); lg.addColorStop(0.5, YEL); lg.addColorStop(1, "#ffc93a"); ctx.fillStyle = lg; rr(ctx, -W / 2, 0, W, H, 18); ctx.fill();
    ctx.save(); rr(ctx, -W / 2, 0, W, H, 18); ctx.clip(); ctx.fillStyle = "rgba(255,120,40,0.42)";
    for (let x = 0; x < 34; x++) for (let y = 0; y < 5; y++) { const r = 9 - y * 2; ctx.beginPath(); ctx.arc(W / 2 - x * 17 - (y % 2) * 8, H - y * 15, Math.max(0, r * (1 - x / 34)), 0, 7); ctx.fill(); }
    ctx.restore();
    ctx.strokeStyle = PINK; ctx.lineWidth = 8; rr(ctx, -W / 2 + 14, 14, W - 28, H - 28, 10); ctx.stroke();
    for (const x of [-1, 1]) for (const y of [26, H - 26]) { ctx.fillStyle = "#1a1030"; ctx.beginPath(); ctx.arc(x * (W / 2 - 27), y, 7, 0, 7); ctx.fill(); }
    ctx.translate(0, H / 2); ctx.transform(1, 0, -0.14, 1, 0, 0); ctx.scale(sc, sc);
    const o = { size: 108, track: 1.75, join: "miter", cap: "butt" };
    ctx.save(); ctx.translate(7, 8); S.word(ctx, { ...o, w: 30, col: "#1a1030" }); ctx.restore();
    S.word(ctx, { ...o, w: 33, col: "#1a1030" }); S.word(ctx, { ...o, w: 20, col: PINK });
    ctx.save(); ctx.translate(-2, -3); S.word(ctx, { ...o, w: 4, col: "#ffd9e4" }); ctx.restore();
    ctx.restore();
    ctx.save(); courier(S, [0, 0], th * 0.5, "hang", t); ctx.restore();
    S.ctx.restore(); S.g.restore();
}
function rr(c, x, y, w, h, r) { c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r); c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath(); }
