/**
 * scene_lw_hud_lock.mjs — Lone Wolf: Tactical HUD Lock.
 * Minimalist dark cinema viewfinder: counter-rotating hairline violet reticle rings,
 * blood-crimson corner lock brackets, horizontal laser scan sweep, zero clutter.
 */
import { TAU, seg, ease, rgba } from "./lib.mjs";

const VIOLET = "#7c3aed";
const VIOLET_HI = "#a855f7";
const CRIMSON_HI = "#ff2a4b";
const SILVER = "#f1ecff";
const VOID = "#030206";

export default {
    dur: 2150,
    hit: 520,
    hold: 60,
    draw(st, t) {
        const lock = seg(t, 0, 520, ease.out4);
        const fade = 1 - seg(t, 1650, 2150, ease.in2);
        const hitK = t >= 520 ? Math.exp(-(t - 520) / 240) : 0;

        st.bars = 0;
        st.grainA = 0.03 * fade;

        st.ctx.save();
        st.ctx.fillStyle = rgba(VOID, 0.42 * seg(t, 0, 180, ease.out2) * fade);
        st.ctx.fillRect(-st.hw, -500, st.w, 1000);
        st.ctx.restore();

        st.cam({ zoom: 1.02 - 0.02 * lock }, 1, (c, g) => {
            const R1 = 300 - 70 * lock;
            const R2 = 240 - 46 * lock;
            const a = fade;

            // Counter-rotating precision violet reticle arcs
            const rot1 = t * 0.00055;
            const rot2 = -t * 0.0008;
            for (let i = 0; i < 4; i++) {
                const b = rot1 + (i * TAU) / 4;
                st.beam((p) => p.arc(0, 0, R1, b, b + 0.55), VIOLET_HI, 1.8, 0.72 * a, SILVER);
                const b2 = rot2 + (i * TAU) / 4 + 0.35;
                st.beam((p) => p.arc(0, 0, R2, b2, b2 + 0.4), VIOLET, 1.4, 0.55 * a, VIOLET_HI);
            }

            // Blood-crimson corner brackets snapping into lock around the title band
            const bx = 370 - 40 * lock;
            const by = 92 - 14 * lock;
            const arm = 36;
            const bCol = t >= 520 ? CRIMSON_HI : VIOLET_HI;
            st.beam((p) => {
                for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
                    p.moveTo(sx * bx, sy * (by - arm));
                    p.lineTo(sx * bx, sy * by);
                    p.lineTo(sx * (bx - arm), sy * by);
                }
            }, bCol, 2.4 + 1.2 * hitK, 0.92 * a, SILVER);

            // Razor-thin crimson horizontal scanline sweep across the locked reticle
            if (t >= 480) {
                const sk = seg(t, 480, 1180, ease.inOut);
                const sx = -420 + 840 * sk;
                const sa = Math.sin(Math.PI * sk) * fade;
                st.beam((p) => { p.moveTo(sx, -82); p.lineTo(sx, 82); }, CRIMSON_HI, 2.2, sa * 0.9, SILVER);
                st.puff(g, sx, 0, 120, CRIMSON_HI, 0.45 * sa, 90);
            }

            st.puff(g, 0, 0, 340, VIOLET, 0.28 * fade);
            if (hitK > 0.02) st.puff(g, 0, 0, 920, CRIMSON_HI, 0.38 * hitK * fade, 8);
        });

        st.bloom(0.9);

        if (t >= 520) {
            const tk = seg(t, 520, 860, ease.out3);
            const ta = tk * fade;
            st.cam({}, 0.15, (c) => {
                c.save();
                c.globalAlpha = ta;
                st.word(c, { size: 50, track: 2.2 - 0.6 * tk, w: 6.0, col: rgba(VIOLET, 0.5 * ta), k: tk });
                st.word(c, { size: 50, track: 2.2 - 0.6 * tk, w: 2.6, col: SILVER, k: tk });
                c.restore();
            });
        }
    },
};
