/** c2c_film_fx/named_kit.mjs - shared parts of the "named" film scenes (L9.511): baked titles with a face, an edge and depth. */
import { clamp, ease, hash, lerp, seg } from "./lib.mjs";

const _cv = (w, h) => { const c = document.createElement("canvas"); c.width = Math.max(1, w | 0); c.height = Math.max(1, h | 0); return c; };
export const canvas = _cv;
const _grad = (c, st, a, b) => { const g = c.createLinearGradient(0, a, 0, b); st.forEach(([k, v]) => g.addColorStop(k, v)); return g; };

/** Where every letter stands: { size, w, sx, list: [{ ch, x, w }] }, centred on 0. sx squeezes or widens the letters. */
export function setLetters(S, { font, size, sx = 1, gap = 8, max = 0.84, upper = true, big = 1 }) {
    const c = S.ctx, txt = upper ? S.text.toUpperCase() : S.text, chars = [...txt]; c.save(); c.setTransform(1, 0, 0, 1, 0, 0);
    const run = () => { let x = 0; const list = chars.map((ch, i) => { const z = big !== 1 && (i === 0 || i === chars.length - 1) ? big : 1; c.font = font.replace("$", String(size * z)); const w = c.measureText(ch).width * sx, o = { ch, x, w, z }; x += w + gap; return o; }); return { list, w: x - gap }; };
    let r = run(); if (r.w > S.w * max) { const k = (S.w * max) / r.w; size *= k; gap *= k; r = run(); }
    c.restore(); for (const o of r.list) o.x -= r.w / 2;
    return { size, w: r.w, sx, list: r.list, font };
}
/**
 * A solid title painted once. o: setLetters() options and face [[stop, colour]], edge + edgeW, deep [dx, dy, steps] + side [near, far],
 * line (thin inner light), wear 0..1, over(c, L) for extra paint that stays inside the letters. Returns { pic, w, h, L }.
 */
export function wordPic(S, key, o) {
    const L = setLetters(S, o), W = L.w + L.size * 0.9, H = L.size * (o.tall || 1.9), k = `${key}|${S.text}`;
    const pic = S.bake(k, W, H, (c, cv) => {
        const each = (q, f) => { q.textBaseline = "middle"; q.textAlign = "left"; q.lineJoin = o.join || "miter"; q.miterLimit = 2.4; for (const l of L.list) { q.save(); q.font = o.font.replace("$", String(L.size * l.z)); q.translate(l.x, l.z !== 1 ? (l.z - 1) * L.size * (o.drop ?? 0.1) : 0); q.scale(L.sx, 1); f(q, l); q.restore(); } };
        const layer = (draw, fill) => { const t = _cv(cv.width, cv.height), q = t.getContext("2d"); q.setTransform(c.getTransform()); each(q, draw); q.globalCompositeOperation = "source-atop"; fill(q); c.save(); c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(t, 0, 0); c.restore(); t.width = t.height = 1; };
        const full = (q, f) => { q.fillStyle = f; q.fillRect(-W / 2, -H / 2, W, H); }, a = -L.size * 0.4, b = L.size * 0.4, ew = (o.edgeW || 0) * 2;
        const [dx, dy, n] = o.deep || [0, 0, 0];
        for (let i = n; i > 0; i--) { c.save(); c.translate((dx * i) / n, (dy * i) / n); c.fillStyle = c.strokeStyle = i > n * 0.5 ? o.side[1] : o.side[0]; each(c, (q, l) => { q.fillText(l.ch, 0, 0); if (ew) { q.lineWidth = ew; q.strokeText(l.ch, 0, 0); } }); c.restore(); }
        if (o.edge) layer((q, l) => { q.lineWidth = ew; q.strokeText(l.ch, 0, 0); q.fillText(l.ch, 0, 0); }, (q) => full(q, _grad(q, o.edge, a, b)));
        layer((q, l) => q.fillText(l.ch, 0, 0), (q) => {
            full(q, _grad(q, o.face, a, b)); o.over?.(q, L, W, H);
            if (o.wear) for (let i = 0; i < 1500; i++) { q.fillStyle = `rgba(0,0,0,${hash(i + 3) * o.wear})`; const s = 0.6 + hash(i) ** 5 * 7; q.beginPath(); q.ellipse((hash(i + 51) - 0.5) * W, (hash(i + 97) - 0.5) * L.size, s * (1 + hash(i + 7) * 2), s * 0.6, hash(i + 9) * 3, 0, 7); q.fill(); }
            if (o.line) { q.globalCompositeOperation = "source-atop"; q.strokeStyle = o.line; q.lineWidth = o.lineW || 2.4; each(q, (z, l) => z.strokeText(l.ch, 0, 0)); }
        });
    }, o.q || 1);
    return { pic, w: W, h: H, L };
}
/** Copy a title (or the part of it between two x) around 0, 0. */
export function putWord(c, T, x = 0, y = 0, from = 0, to = 1) {
    const { pic, w, h } = T, a = clamp(from), b = clamp(to); if (b <= a) return;
    c.drawImage(pic, pic.width * a, 0, pic.width * (b - a), pic.height, x - w / 2 + w * a, y - h / 2, w * (b - a), h);
}
/** A dark soft band, so a title reads on every picture. */
export function band(S, y, h, a, col = "0,0,0") {
    if (a <= 0) return; const c = S.ctx, g = c.createLinearGradient(0, y - h, 0, y + h);
    for (let i = 0; i <= 8; i++) { const k = i / 8, s = Math.sin(Math.PI * k) ** 1.5; g.addColorStop(k, `rgba(${col},${a * s})`); }
    c.fillStyle = g; c.fillRect(-S.hw, y - h, S.w, h * 2);
}
/** Plain picture behind a scene on a computer without WebGL2. */
export function plain(S, top, bottom) { const g = S.ctx.createLinearGradient(0, -500, 0, 500); g.addColorStop(0, top); g.addColorStop(1, bottom); S.ctx.fillStyle = g; S.ctx.fillRect(-S.hw, -500, S.w, 1000); }
export const pulse = (t, at, up, down) => (t < at - up || t > at + down * 5 ? 0 : t < at ? (1 - (at - t) / up) ** 2 : Math.exp(-(t - at) / down));
export { clamp, ease, hash, lerp, seg };
