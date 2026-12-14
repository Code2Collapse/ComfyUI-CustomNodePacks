/**
 * scene_lw_void_fracture.mjs — Lone Wolf: Void Fracture.
 * Obsidian glass fracture veins racing from perimeter into center in deep violet,
 * shattering into drifting obsidian-rimmed shards with a crimson core surge.
 */
import { TAU, seg, ease, hash, rgba, poly } from "./lib.mjs";

const VIOLET = "#7c3aed";
const VIOLET_HI = "#a855f7";
const CRIMSON = "#e11d48";
const CRIMSON_HI = "#ff2a4b";
const SILVER = "#f3e8ff";
const VOID = "#040208";

function crackPoints(i, total) {
    const ang = (i / total) * TAU + (hash(i * 13.3) - 0.5) * 0.26;
    const pts = [];
    const segs = 7;
    const rMax = 880 + hash(i * 29.1) * 260;
    for (let s = 0; s <= segs; s++) {
        const f = s / segs; // 0 = outer edge, 1 = center
        const r = rMax * (1 - f);
        const jitter = s === 0 || s === segs ? 0 : (hash(i * 71 + s * 17) - 0.5) * 0.16;
        pts.push([Math.cos(ang + jitter) * r, Math.sin(ang + jitter) * r]);
    }
    return pts;
}

export default {
    dur: 2450,
    hit: 640,
    hold: 60,
    draw(st, t) {
        const creep = seg(t, 0, 640, ease.in2);
        const shatter = seg(t, 640, 2250, ease.out3);
        const fade = 1 - seg(t, 1850, 2450, ease.in2);
        const hitK = t >= 640 ? Math.exp(-(t - 640) / 220) : 0;

        st.bars = Math.min(1, seg(t, 0, 220, ease.out2)) * fade * 0.8;
        st.grainA = 0.045 * fade;

        st.ctx.save();
        st.ctx.fillStyle = rgba(VOID, 0.58 * seg(t, 0, 200, ease.out2) * fade);
        st.ctx.fillRect(-st.hw, -500, st.w, 1000);
        st.ctx.restore();

        st.cam({ zoom: 1 + 0.03 * hitK, shake: 13 * hitK }, 1, (c, g) => {
            const N = 14;
            const veinA = (1 - seg(t, 1050, 2200, ease.out2)) * fade;
            for (let i = 0; i < N; i++) {
                const pts = crackPoints(i, N);
                const maxSeg = creep * (pts.length - 1);
                const col = t >= 640 && i % 3 === 0 ? CRIMSON_HI : VIOLET_HI;
                st.beam((p) => {
                    p.moveTo(pts[0][0], pts[0][1]);
                    for (let s = 1; s < pts.length; s++) {
                        if (s <= maxSeg) {
                            p.lineTo(pts[s][0], pts[s][1]);
                        } else if (s - 1 < maxSeg) {
                            const f = maxSeg - (s - 1);
                            p.lineTo(pts[s - 1][0] + (pts[s][0] - pts[s - 1][0]) * f,
                                     pts[s - 1][1] + (pts[s][1] - pts[s - 1][1]) * f);
                            break;
                        }
                    }
                }, col, (t >= 640 ? 2.8 + 2.4 * hitK : 2.1), veinA * 0.88, SILVER);
            }

            if (t >= 640) {
                // Drifting angular obsidian shards with violet/crimson specular edges
                const shards = Math.round(22 * st.I);
                for (let i = 0; i < shards; i++) {
                    const ang = hash(i * 41.7) * TAU;
                    const dist = (60 + hash(i * 19.3) * 620) * shatter;
                    const sx = Math.cos(ang) * dist;
                    const sy = Math.sin(ang) * dist + 45 * shatter * shatter;
                    const rot = hash(i * 7.1) * TAU + shatter * (hash(i * 3.7) - 0.5) * 2.4;
                    const sz = 14 + hash(i * 23.9) * 34;
                    const sa = (1 - seg(t, 1450, 2350, ease.out2)) * fade;
                    c.save();
                    c.translate(sx, sy);
                    c.rotate(rot);
                    c.fillStyle = rgba("#090612", 0.85 * sa);
                    c.strokeStyle = rgba(i % 3 === 0 ? CRIMSON_HI : VIOLET_HI, 0.78 * sa);
                    c.lineWidth = 1.6;
                    c.beginPath();
                    poly(c, [[-sz, -sz * 0.35], [sz * 0.8, -sz * 0.55], [sz * 0.55, sz * 0.5], [-sz * 0.6, sz * 0.25]]);
                    c.fill();
                    c.stroke();
                    c.restore();
                }

                st.puff(g, 0, 0, 420, VIOLET, 0.45 * fade);
                st.flare(0, 0, hitK * 1.05, CRIMSON_HI, 0.95);
                st.sparks({
                    t0: 640, n: 54, x: 0, y: 0,
                    speed: [240, 1050], spread: Math.PI, grav: 140, drag: 2.6,
                    life: [700, 1550], cols: [CRIMSON_HI, VIOLET_HI, SILVER],
                    seed: 91, w: 2.2, trail: 30,
                });
            }
        });

        st.bloom(1.1);

        if (t >= 670) {
            const tk = seg(t, 670, 1040, ease.out3);
            const ta = tk * fade;
            st.cam({}, 0.25, (c) => {
                c.save();
                c.globalAlpha = ta;
                st.word(c, { size: 54, track: 2.5 - 0.9 * tk, w: 7.5, col: rgba(VIOLET, 0.55 * ta), k: tk });
                st.word(c, { size: 54, track: 2.5 - 0.9 * tk, w: 3.1, col: SILVER, k: tk });
                c.restore();
            });
        }

        if (t >= 635 && t <= 740) st.flash(0.28 * (1 - seg(t, 635, 740, ease.out2)), VIOLET_HI);
    },
};
