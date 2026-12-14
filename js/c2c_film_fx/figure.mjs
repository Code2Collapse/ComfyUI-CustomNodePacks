/** c2c_film_fx/figure.mjs - our own figures (nobody's likeness), posed by hip, hand and foot points. */
import { curve, ik, lerp, limb } from "./lib.mjs";

/**
 * Draw one figure. Pose (units, y down; f = +1 looks right, -1 looks left):
 *   hip [x,y], lean (radians), hand / hand2 [x,y], foot / foot2 [x,y], head (radians), hem / wind for the cloth
 * look: { body, limb, back, skin, cloak, hood, belt, rim, rim2, d1, d2, s } - literal colours; d1 / d2 = where the rim light falls.
 */
export function figure(c, p, look, f = 1) {
    const L = look, s = L.s || 1;
    const up = [Math.sin(p.lean), -Math.cos(p.lean)], side = [Math.cos(p.lean), Math.sin(p.lean)];
    const hip = p.hip, chest = [hip[0] + up[0] * 104 * s, hip[1] + up[1] * 104 * s];
    const neck = [chest[0] + up[0] * 26 * s, chest[1] + up[1] * 26 * s];
    const ha = p.lean * 0.5 + (p.head || 0), head = [neck[0] + Math.sin(ha) * 27 * s + f * 5 * s, neck[1] - Math.cos(ha) * 27 * s];
    const part = (path, fill, k = 1) => {
        for (const [rim, d] of [[L.rim2, L.d2], [L.rim, L.d1]]) {
            if (!rim) continue;
            c.save(); c.translate(d[0] * s * k, d[1] * s * k); c.fillStyle = rim; c.beginPath(); path(); c.fill(); c.restore();
        }
        c.fillStyle = fill; c.beginPath(); path(); c.fill();
    };
    const leg = (foot, col, w, bend = -f) => {
        const j = ik(hip, foot, 104 * s, 104 * s, bend), a = p.footA ?? 0, ca = Math.cos(a), sa = Math.sin(a);
        part(() => {
            limb(c, hip, j.mid, 25 * s * w, 16 * s * w); limb(c, j.mid, j.end, 16 * s * w, 10 * s * w);
            limb(c, j.end, [j.end[0] + f * 27 * s * ca, j.end[1] + 27 * s * sa + 4 * s], 10 * s, 6 * s);
        }, col);
    };
    const arm = (hand, col, off) => {
        const sh = [chest[0] + side[0] * off * s, chest[1] + side[1] * off * s], j = ik(sh, hand, 72 * s, 74 * s, f);
        part(() => { limb(c, sh, j.mid, 17 * s, 12 * s); limb(c, j.mid, j.end, 12.5 * s, 7.5 * s); }, col);
        part(() => { c.moveTo(j.end[0] + 10 * s, j.end[1]); c.arc(j.end[0], j.end[1], 10 * s, 0, 7); }, L.skin, 0.6);
        return j.end;
    };
    leg(p.foot2, L.back || L.limb, 0.94);
    if (L.cloak) {                                                // cloth: hangs from the shoulders, its hem drags behind
        const w = p.wind || 0, hem = p.hem || [0, 0];
        part(() => {
            const a = [chest[0] + f * 20 * s, chest[1] - 14 * s], b = [chest[0] - f * 30 * s, chest[1] - 12 * s];
            const e = [hip[0] - f * (74 + hem[0]) * s + w * 22 * s, hip[1] + (128 + hem[1]) * s], e2 = [hip[0] + f * 16 * s + w * 8 * s, hip[1] + (112 + hem[1] * 0.4) * s];
            c.moveTo(a[0], a[1]); c.lineTo(b[0], b[1]);
            c.bezierCurveTo(b[0] - f * 30 * s, b[1] + 70 * s, e[0] - f * 4 * s, e[1] - 90 * s, e[0], e[1]);
            c.quadraticCurveTo(lerp(e[0], e2[0], 0.25), e[1] - (12 - w * 10) * s, lerp(e[0], e2[0], 0.5), lerp(e[1], e2[1], 0.5) + 10 * s);
            c.quadraticCurveTo(lerp(e[0], e2[0], 0.8), e2[1] - 6 * s, e2[0], e2[1]);
            c.bezierCurveTo(hip[0] + f * 30 * s, hip[1] + 40 * s, a[0] + f * 14 * s, a[1] + 60 * s, a[0], a[1]);
        }, L.cloak);
    }
    const out2 = p.hand2 ? arm(p.hand2, L.back || L.limb, -14 * f) : null;
    leg(p.foot, L.limb, 1);
    part(() => {                                                  // body: wide shoulders, narrow waist
        const q = (u, v) => [hip[0] + up[0] * v * s + side[0] * u * s, hip[1] + up[1] * v * s + side[1] * u * s];
        const a = q(-25, -10), b = q(-21, 45), d = q(-37, 100), e = q(-15, 124), d2 = q(-37, 120), g = q(15, 124), h = q(37, 100), h2 = q(37, 120), i = q(22, 45), j = q(25, -10);
        c.moveTo(a[0], a[1]); c.quadraticCurveTo(b[0], b[1], d[0], d[1]); c.quadraticCurveTo(d2[0], d2[1], e[0], e[1]);
        c.lineTo(g[0], g[1]); c.quadraticCurveTo(h2[0], h2[1], h[0], h[1]); c.quadraticCurveTo(i[0], i[1], j[0], j[1]); c.closePath();
    }, L.body);
    if (L.belt) {
        c.strokeStyle = L.belt; c.lineWidth = 8 * s; c.lineCap = "butt"; c.beginPath();
        c.moveTo(hip[0] - side[0] * 23 * s + up[0] * 8 * s, hip[1] - side[1] * 23 * s + up[1] * 8 * s); c.lineTo(hip[0] + side[0] * 23 * s + up[0] * 8 * s, hip[1] + side[1] * 23 * s + up[1] * 8 * s); c.stroke(); c.lineCap = "round";
    }
    part(() => { limb(c, chest, neck, 13 * s, 11 * s); c.moveTo(head[0] + 23 * s, head[1]); c.ellipse(head[0], head[1], 22 * s, 27 * s, ha, 0, 7); }, L.skin);
    if (L.hair) part(() => {                                      // swept-back hair with a tied tail
        c.moveTo(head[0] + f * 20 * s, head[1] - 14 * s); c.quadraticCurveTo(head[0] + f * 8 * s, head[1] - 42 * s, head[0] - f * 24 * s, head[1] - 26 * s);
        c.quadraticCurveTo(head[0] - f * 62 * s, head[1] - 20 * s, head[0] - f * (70 + (p.wind || 0) * 12) * s, head[1] + 26 * s);
        c.quadraticCurveTo(head[0] - f * 44 * s, head[1] - 2 * s, head[0] - f * 24 * s, head[1] + 8 * s); c.quadraticCurveTo(head[0] - f * 14 * s, head[1] - 14 * s, head[0] + f * 20 * s, head[1] - 14 * s);
    }, L.hair);
    if (L.hood) part(() => {                                      // hood: pointed back, open at the face
        const r = 33 * s;
        c.moveTo(head[0] + f * 17 * s, head[1] - 25 * s);
        c.bezierCurveTo(head[0] - f * 6 * s, head[1] - r * 1.55, head[0] - f * r * 1.35, head[1] - r * 0.75, head[0] - f * r * 1.12, head[1] + 8 * s);
        c.quadraticCurveTo(head[0] - f * 30 * s, head[1] + 36 * s, neck[0] - f * 32 * s, neck[1] + 22 * s);
        c.lineTo(neck[0] + f * 22 * s, neck[1] + 20 * s);
        c.quadraticCurveTo(head[0] - f * 10 * s, head[1] + 24 * s, head[0] + f * s, head[1] - 4 * s); c.quadraticCurveTo(head[0] + f * 6 * s, head[1] - 18 * s, head[0] + f * 17 * s, head[1] - 25 * s);
    }, L.hood);
    const hand = arm(p.hand, L.limb, 14 * f);
    return { hand, hand2: out2, head, chest, neck, hip };
}

/** A scarf: a wavy two-strand tail behind a moving point. dir = unit vector it streams along. */
export function scarf(c, from, dir, len, col, t, w = 16) {
    const pts = [];
    for (let i = 0; i <= 6; i++) {
        const k = i / 6, a = Math.sin(t * 0.016 - k * 5) * 26 * k;
        pts.push([from[0] + dir[0] * len * k - dir[1] * a, from[1] + dir[1] * len * k + dir[0] * a]);
    }
    c.save(); c.strokeStyle = col; c.lineWidth = w; c.lineCap = "butt"; c.beginPath(); curve(c, pts); c.stroke();
    c.lineWidth = w * 0.55; c.globalAlpha *= 0.75; c.beginPath(); curve(c, pts.map((p, i) => [p[0] + 3, p[1] + i * 6])); c.stroke(); c.restore();
}
