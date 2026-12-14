/**
 * scene_lw_obsidian_shockwave.mjs — Lone Wolf: Obsidian Shockwave (default cinema finish FX).
 * Obsidian black void + deep lone-wolf violet (#7c3aed / #a855f7) + blood crimson (#e11d48 / #ff1e42).
 * Zero rainbow, deterministic closed-form math, lazy-loaded only on run finish, 0% idle CPU/RAM.
 */
import { TAU, seg, ease, hash, rgba } from "./lib.mjs";

const VIOLET = "#7c3aed";
const VIOLET_HI = "#a855f7";
const CRIMSON = "#e11d48";
const CRIMSON_HI = "#ff2a4b";
const SILVER = "#efeaff";
const VOID = "#040208";

export default {
    dur: 2550,
    hit: 680,
    hold: 70,
    draw(st, t) {
        const pull = seg(t, 0, 680, ease.in3);
        const burst = seg(t, 680, 2350, ease.out4);
        const fade = 1 - seg(t, 1950, 2550, ease.in2);
        const hitK = Math.exp(-Math.max(0, t - 680) / 210) * (t >= 680 ? 1 : 0);
        const shake = t >= 680 ? 14 * Math.exp(-(t - 680) / 180) : 2.5 * pull;
        const zoom = t < 680 ? 1 + 0.04 * pull : 1.04 - 0.04 * seg(t, 680, 1800, ease.out3);

        st.bars = Math.min(1, seg(t, 0, 260, ease.out3)) * fade * 0.85;
        st.grainA = 0.045 * fade;

        // Subtle obsidian dark veil so the shockwave reads over any canvas density
        const { ctx } = st;
        ctx.save();
        ctx.fillStyle = rgba(VOID, (0.58 * seg(t, 0, 240, ease.out2)) * fade);
        ctx.fillRect(-st.hw, -500, st.w, 1000);
        ctx.restore();

        st.cam({ zoom, shake }, 1, (c, g) => {
            // Phase 1: inward dark-violet gravitational filaments converging on singularity
            if (t < 760) {
                const aIn = (1 - seg(t, 640, 760, ease.out2)) * seg(t, 0, 180, ease.out2);
                const N = Math.round(28 * st.I);
                for (let i = 0; i < N; i++) {
                    const ang = (i / N) * TAU + hash(i * 7.3) * 0.22;
                    const rOuter = (680 + hash(i * 19.1) * 340) * (1 - pull * 0.86);
                    const rInner = Math.max(18, rOuter - (110 + 180 * pull));
                    const col = i % 4 === 0 ? CRIMSON_HI : VIOLET_HI;
                    st.beam((p) => {
                        p.moveTo(Math.cos(ang) * rOuter, Math.sin(ang) * rOuter);
                        p.lineTo(Math.cos(ang) * rInner, Math.sin(ang) * rInner);
                    }, col, 1.8 + 1.6 * pull, aIn * 0.65, SILVER);
                }
                // Growing obsidian core with violet-crimson accretion rim
                const coreR = 14 + 42 * pull;
                st.puff(g, 0, 0, coreR * 4.5, VIOLET, 0.7 * aIn);
                st.puff(g, 0, 0, coreR * 2.2, CRIMSON_HI, 0.9 * pull * aIn);
                c.fillStyle = VOID;
                c.beginPath();
                c.arc(0, 0, coreR * 0.72, 0, TAU);
                c.fill();
            }

            // Phase 2: Obsidian Shockwave detonation — twin refracted rings + singularity echo
            if (t >= 680) {
                const rMain = 36 + burst * 1120;
                const rEcho = 24 + seg(t, 740, 2400, ease.out3) * 940;
                const ringA = (1 - seg(t, 1250, 2450, ease.out2)) * fade;

                // Dark pressure trough behind the shockwave front
                c.save();
                c.strokeStyle = rgba(VOID, 0.52 * ringA);
                c.lineWidth = 44 * (1 - burst * 0.5);
                c.beginPath();
                c.arc(0, 0, Math.max(1, rMain - 24), 0, TAU);
                c.stroke();
                c.restore();

                // Primary deep-violet refracted wave
                st.beam((p) => p.arc(0, 0, rMain, 0, TAU), VIOLET_HI, 6.5 * (1 - burst * 0.6) + 1.4, ringA * 0.9, SILVER);
                // Inner blood-crimson caustic ring
                st.beam((p) => p.arc(0, 0, Math.max(1, rMain - 14 * (1 - burst * 0.4)), 0, TAU), CRIMSON_HI, 3.6 * (1 - burst * 0.5) + 1.0, ringA * 0.85, "#ffd6df");
                // Secondary trailing harmonic ring
                if (t > 740) {
                    const echoA = (1 - seg(t, 1100, 2350, ease.out2)) * 0.55 * fade;
                    st.beam((p) => p.arc(0, 0, rEcho, 0, TAU), VIOLET, 2.2, echoA, VIOLET_HI);
                }

                // Ambient obsidian-violet nebula glow at core
                st.puff(g, 0, 0, 520, VIOLET, 0.42 * fade);
                st.puff(g, 0, 0, 260, CRIMSON, 0.36 * hitK + 0.14 * fade);

                // Anamorphic crimson lens flare at impact
                st.flare(0, 0, hitK * 1.1, CRIMSON_HI, 1.05);

                // Drifting slow-mo obsidian embers (violet + crimson + silver ONLY)
                st.sparks({
                    t0: 680, n: 64, x: 0, y: 0,
                    speed: [260, 1150], spread: Math.PI, grav: 110, drag: 2.8,
                    life: [750, 1650], cols: [CRIMSON_HI, VIOLET_HI, SILVER, CRIMSON],
                    seed: 41, w: 2.6, trail: 34,
                });
            }
        });

        st.bloom(1.15);

        // Razor-sharp etched silver-crimson title lock
        if (t >= 710) {
            const tk = seg(t, 710, 1080, ease.out3);
            const ta = tk * fade;
            const track = 2.8 - 1.0 * tk;
            st.cam({ zoom: 1.06 - 0.06 * tk }, 0.3, (c) => {
                c.save();
                c.globalAlpha = ta;
                // Subtle obsidian backing bar
                const grad = c.createLinearGradient(-460, 0, 460, 0);
                grad.addColorStop(0, "rgba(4,2,8,0)");
                grad.addColorStop(0.5, rgba(VOID, 0.72 * ta));
                grad.addColorStop(1, "rgba(4,2,8,0)");
                c.fillStyle = grad;
                c.fillRect(-460, -54, 920, 108);

                // Hairline crimson accent rule above & below title
                const ruleW = 300 * tk;
                c.strokeStyle = rgba(CRIMSON_HI, 0.75 * ta);
                c.lineWidth = 1.6;
                c.beginPath();
                c.moveTo(-ruleW, -46); c.lineTo(ruleW, -46);
                c.moveTo(-ruleW * 0.65, 46); c.lineTo(ruleW * 0.65, 46);
                c.stroke();

                // Violet outer shadow stroke + crisp cold-silver letter core
                st.word(c, { size: 58, track, w: 8.5, col: rgba(VIOLET, 0.55 * ta), k: tk });
                st.word(c, { size: 58, track, w: 3.4, col: SILVER, k: tk });
                c.restore();
            });
        }

        if (t >= 675 && t <= 790) st.flash(0.32 * (1 - seg(t, 675, 790, ease.out2)), CRIMSON_HI);
    },
};
