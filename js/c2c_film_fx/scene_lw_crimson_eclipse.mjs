/**
 * scene_lw_crimson_eclipse.mjs — Lone Wolf: Crimson Eclipse.
 * Pitch-black obsidian disc eclipsing a violent deep-violet & blood-crimson volumetric corona,
 * climaxing in a razor-sharp horizontal blood-red anamorphic lens flare sweep.
 */
import { TAU, seg, ease, hash, rgba } from "./lib.mjs";

const VIOLET = "#6d28d9";
const VIOLET_HI = "#a855f7";
const CRIMSON = "#e11d48";
const CRIMSON_HI = "#ff1e42";
const SILVER = "#f3e8ff";
const VOID = "#030206";

export default {
    dur: 2650,
    hit: 760,
    hold: 80,
    draw(st, t) {
        const rise = seg(t, 0, 760, ease.out3);
        const fade = 1 - seg(t, 2050, 2650, ease.in2);
        const hitK = t >= 760 ? Math.exp(-(t - 760) / 260) : 0;
        const R = 165 + 14 * rise;

        st.bars = Math.min(1, seg(t, 0, 300, ease.out3)) * fade * 0.9;
        st.grainA = 0.05 * fade;

        st.ctx.save();
        st.ctx.fillStyle = rgba(VOID, 0.68 * seg(t, 0, 260, ease.out2) * fade);
        st.ctx.fillRect(-st.hw, -500, st.w, 1000);
        st.ctx.restore();

        st.cam({ zoom: 0.97 + 0.04 * rise, shake: 9 * hitK }, 1, (c, g) => {
            // Deep volumetric violet + crimson corona aura behind the eclipse disc
            const coronaA = (0.35 + 0.65 * rise) * fade;
            st.puff(g, 0, 0, R * 3.8, VIOLET, 0.55 * coronaA);
            st.puff(g, 0, 0, R * 2.4, CRIMSON, (0.45 + 0.45 * hitK) * coronaA);

            // Animated solar-corona plasma filaments around the eclipse rim
            const N = Math.round(24 * st.I);
            for (let i = 0; i < N; i++) {
                const a0 = (i / N) * TAU + t * 0.00022 * (i % 2 === 0 ? 1 : -1);
                const span = 0.22 + hash(i * 11.7) * 0.35;
                const bulge = 18 + hash(i * 5.3) * 56 * (0.6 + 0.7 * hitK);
                const col = i % 3 === 0 ? CRIMSON_HI : VIOLET_HI;
                st.beam((p) => {
                    const x0 = Math.cos(a0) * R, y0 = Math.sin(a0) * R;
                    const xm = Math.cos(a0 + span * 0.5) * (R + bulge), ym = Math.sin(a0 + span * 0.5) * (R + bulge);
                    const x1 = Math.cos(a0 + span) * R, y1 = Math.sin(a0 + span) * R;
                    p.moveTo(x0, y0);
                    p.quadraticCurveTo(xm, ym, x1, y1);
                }, col, 2.0 + 1.4 * hitK, 0.55 * coronaA, SILVER);
            }

            // Razor-thin burning eclipse rim
            st.beam((p) => p.arc(0, 0, R + 2, 0, TAU), CRIMSON_HI, 3.2 + 2.4 * hitK, coronaA, SILVER);

            // Pitch-black obsidian eclipse core
            c.save();
            c.fillStyle = VOID;
            c.beginPath();
            c.arc(0, 0, R, 0, TAU);
            c.fill();
            c.restore();

            // Diamond-ring ignition point on the upper-right rim + full horizontal anamorphic crimson sweep
            if (t >= 720) {
                const dx = Math.cos(-0.55) * R, dy = Math.sin(-0.55) * R;
                const sweepK = Math.exp(-(t - 760) / 420) * seg(t, 720, 780, ease.out2);
                st.flare(dx, dy, sweepK * 1.15, CRIMSON_HI, 1.1);
                st.puff(g, dx, dy, 1300 * (0.5 + 0.5 * sweepK), CRIMSON_HI, 0.65 * sweepK * fade, 10);
                st.puff(g, dx, dy, 850, VIOLET_HI, 0.42 * fade, 6);

                st.sparks({
                    t0: 760, n: 48, x: dx, y: dy,
                    speed: [180, 820], dir: -0.55, spread: 1.4, grav: 60, drag: 2.5,
                    life: [850, 1750], cols: [CRIMSON_HI, VIOLET_HI, SILVER],
                    seed: 73, w: 2.2, trail: 28,
                });
            }
        });

        st.bloom(1.25);

        // Title inside the pitch-black eclipse disc
        if (t >= 780) {
            const tk = seg(t, 780, 1200, ease.out3);
            const ta = tk * fade;
            st.cam({}, 0.2, (c) => {
                c.save();
                c.globalAlpha = ta;
                st.word(c, { size: 48, track: 2.4 - 0.8 * tk, w: 6.5, col: rgba(CRIMSON, 0.55 * ta), k: tk });
                st.word(c, { size: 48, track: 2.4 - 0.8 * tk, w: 2.8, col: SILVER, k: tk });
                c.restore();
            });
        }

        if (t >= 755 && t <= 860) st.flash(0.24 * (1 - seg(t, 755, 860, ease.out2)), CRIMSON_HI);
    },
};
