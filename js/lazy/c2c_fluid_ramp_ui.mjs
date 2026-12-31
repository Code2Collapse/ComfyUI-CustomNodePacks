/**
 * L9.631 — Production Speed-Ramp & Optical-Flow Curve UI for FluidShotEncoderMEC & FluidShotDecoderMEC.
 *
 * Obsidian + Deep Violet + Blood Crimson Nuke-grade curve HUD:
 *   - FluidShotEncoderMEC:
 *       * 1-click workflow presets (Auto De-Ramp H3 17n+5, Auto De-Ramp Wan 4n+1, 2x/4x Slow, Manual Curve, External Nuke/CSV)
 *       * HiDPI interactive speed-ramp & flow telemetry canvas:
 *           - Plots pair_motion (violet area), inserts (bar overlay), scene_cuts (crimson dashed) from ui.c2c_fluid_enc[0]
 *           - In manual_curve mode: click to add knot, drag to edit frame & speed (0.06x..1.0x), right-click / dblclick to remove
 *           - Writes valid [{"frame": F, "speed": S}, ...] JSON to ramp_curve_json
 *       * Live telemetry strip: src -> out frames, grid padding badge, engine_used, scene cuts
 *       * Conditional widget visibility: slow_factor (uniform), ramp_curve_json (manual_curve), external_curve_text (external_curve)
 *   - FluidShotDecoderMEC:
 *       * 1-click restore mode strip (Exact Pick / Shutter Blend / Flow Motion Blur) + Cinema Shutter presets (90/180/270/360)
 *       * Conditional widget visibility: shutter_angle hidden when restore_mode === "exact_pick"
 *       * Live time_map source badge (Wired TIMEMAP vs JSON Fallback)
 *
 * License: Apache-2.0
 */
import { mountPanel } from "../c2c_ui/node_panel.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "../_widget_visibility.js";

const STYLE_ID = "c2c-fluid-ramp-ui-v1";
const ENC_NODE = "FluidShotEncoderMEC";
const DEC_NODE = "FluidShotDecoderMEC";
const ENC_PRESETS = [
    {
        id: "h3", label: "Auto H3 17n+5",
        tip: "Optical-flow auto de-ramp snapped to MiniMax H3 17n+5 grid with scene-cut guard",
        vals: {
            mode: "auto_flow",
            interp_engine: "auto (RIFE -> RAFT -> DIS -> Farneback)",
            frame_grid: "MiniMax H3",
            scene_cut_threshold: 0.45,
            motion_metric: "local tiles",
        },
    },
    {
        id: "wan", label: "Auto Wan 4n+1",
        tip: "Optical-flow auto de-ramp snapped to Wan 4n+1 grid",
        vals: {
            mode: "auto_flow",
            interp_engine: "auto (RIFE -> RAFT -> DIS -> Farneback)",
            frame_grid: "Wan",
            scene_cut_threshold: 0.45,
            motion_metric: "local tiles",
        },
    },
    {
        id: "slow2", label: "2x Slow",
        tip: "Uniform 2x slowdown (bidirectional DIS) for crisp frame analysis & masking",
        vals: { mode: "uniform", slow_factor: 2.0, interp_engine: "opencv_dis", frame_grid: "none" },
    },
    {
        id: "slow4", label: "4x Slow",
        tip: "Uniform 4x slowdown (auto neural/flow engine) for fast action shots",
        vals: { mode: "uniform", slow_factor: 4.0, interp_engine: "auto (RIFE -> RAFT -> DIS -> Farneback)", frame_grid: "none" },
    },
    {
        id: "manual", label: "Manual Curve",
        tip: "Draw custom speed-ramp knots directly on the curve canvas",
        vals: { mode: "manual_curve" },
    },
    {
        id: "ext", label: "Nuke / CSV",
        tip: "Paste Nuke TimeWarp / OFlow curve, Resolve/AE CSV, or JSON",
        vals: { mode: "external_curve" },
    },
];

const SHUTTER_PRESETS = [90, 180, 270, 360];

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-fr{display:flex;flex-direction:column;gap:6px;width:100%;height:100%;padding:6px 8px;box-sizing:border-box;
  border-radius:7px;background:color-mix(in srgb,var(--cu-sunken) 96%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent);
  font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink);overflow:hidden}
.c2c-fr__row{display:flex;align-items:center;gap:4px;flex-wrap:wrap;flex:none}
.c2c-fr__btn{padding:2px 6px;border-radius:4px;cursor:pointer;font:600 11px/1.3 var(--cu-font-mono,monospace);
  border:1px solid color-mix(in srgb,var(--cu-edge) 90%,transparent);
  background:color-mix(in srgb,var(--cu-raised) 92%,transparent);color:var(--cu-ink-soft);
  transition:border-color .12s,background .12s,color .12s}
.c2c-fr__btn:hover{border-color:var(--cu-accent);background:rgba(225, 29, 72,.22);color:var(--cu-on-accent)}
.c2c-fr__btn.is-active{border-color:var(--cu-danger);background:rgba(255,42,85,.22);color:var(--cu-on-accent)}
.c2c-fr__sp{flex:1}
.c2c-fr__pill{padding:2px 6px;border-radius:4px;font:700 11px/1.2 var(--cu-font-mono,monospace);
  border:1px solid rgba(225, 29, 72,.5);background:rgba(225, 29, 72,.15);color:var(--cu-series-4);white-space:nowrap}
.c2c-fr__pill--crim{border-color:rgba(255,42,85,.6);background:rgba(255,42,85,.18);color:var(--cu-ink)}
.c2c-fr__pill--ok{border-color:rgba(61,214,140,.55);background:rgba(61,214,140,.14);color:var(--cu-ok)}
.c2c-fr__pill--follow{border-color:rgba(155,92,255,.7);background:rgba(155,92,255,.22);color:var(--cu-ink)}
.c2c-fr__row.is-following .c2c-fr__btn{opacity:.38;pointer-events:none;cursor:not-allowed}
.c2c-card__row.is-fluid-follow-muted .c2c-card__label{color:var(--cu-ink-dim)}
.c2c-card__row.is-fluid-follow-muted .c2c-card__ctl>*:not(.c2c-fr-ghost){display:none !important}
.c2c-fr-ghost{flex:1 1 0;min-width:0;height:26px;display:flex;align-items:center;justify-content:center;
  padding:0 8px;border-radius:6px;user-select:none;cursor:not-allowed;
  background:var(--cu-sunken);
  border:1px dashed var(--cu-edge-strong);
  color:var(--cu-ink-dim);font:500 11px/1 var(--cu-font-mono,monospace);
  font-variant-numeric:tabular-nums;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-fr__stage{position:relative;flex:1;min-height:112px;width:100%;border-radius:6px;overflow:hidden;
  background:var(--cu-ground);border:1px solid var(--cu-edge)}
.c2c-fr__canvas{display:block;width:100%;height:100%;cursor:crosshair}
.c2c-fr__hint{position:absolute;right:6px;top:4px;pointer-events:none;font:600 11px/1.2 var(--cu-font-mono,monospace);
  color:rgba(200,192,235,.68);background:rgba(8,7,15,.72);padding:1px 5px;border-radius:3px}
.c2c-fr__meta{display:flex;align-items:center;gap:5px;flex-wrap:wrap;font:500 11px/1.25 var(--cu-font-mono,monospace);
  color:var(--cu-ink-soft);flex:none}
`;
    document.head.appendChild(s);
}

function getW(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setW(node, name, val) {
    const w = getW(node, name);
    if (!w) return false;
    if (w.value === val) return true;
    w.value = val;
    try { w.callback?.(val, window.app?.canvas, node, [0, 0], null); } catch (_) { /* ignore */ }
    node.setDirtyCanvas?.(true, true);
    return true;
}

function setWidgetHidden(w, hide) {
    if (!w) return;
    setWidgetVisible(w, !hide);
}

const FOLLOW_DISABLED_WIDGETS = [
    "mode",
    "max_px_per_frame",
    "slow_factor",
    "frame_grid",
    "scene_cut_threshold",
    "motion_metric",
    "max_out_factor",
    "ramp_curve_json",
    "external_curve_text",
];
const FOLLOW_DISABLED_SET = new Set(FOLLOW_DISABLED_WIDGETS);

function findCardCtl(entryEl) {
    if (!entryEl) return null;
    if (typeof entryEl.querySelector === "function") {
        const hit = entryEl.querySelector(".c2c-card__ctl");
        if (hit) return hit;
    }
    return Array.from(entryEl.children || []).find((c) => c?.classList?.contains?.("c2c-card__ctl")) || null;
}

function findFollowGhost(ctl) {
    if (!ctl) return null;
    if (typeof ctl.querySelector === "function") {
        const hit = ctl.querySelector(".c2c-fr-ghost");
        if (hit) return hit;
    }
    return Array.from(ctl.children || []).find((c) => c?.classList?.contains?.("c2c-fr-ghost")) || null;
}

function syncCardFollowRows(node, following, source, telemetry) {
    const card = node?.__c2cCard;
    if (!card || card.disposed || !Array.isArray(card.entries)) return;
    for (const entry of card.entries) {
        if (!entry?.element || !FOLLOW_DISABLED_SET.has(entry.name)) continue;
        const ctl = findCardCtl(entry.element);
        if (!ctl) continue;
        const existing = findFollowGhost(ctl);
        if (!following) {
            entry.element.classList?.remove?.("is-fluid-follow-muted");
            if (existing) existing.remove();
            continue;
        }
        entry.element.classList?.add?.("is-fluid-follow-muted");
        const ghost = existing || document.createElement("div");
        ghost.className = "c2c-fr-ghost";
        ghost.dataset.fluidFollowGhost = entry.name;
        ghost.setAttribute("aria-disabled", "true");
        let label = "from leader";
        if (entry.name === "mode" && telemetry?.mode) label = `leader: ${telemetry.mode}`;
        else if (entry.name === "frame_grid" && telemetry?.frame_grid) label = `leader: ${telemetry.frame_grid}`;
        ghost.textContent = label;
        const ownW = getW(node, entry.name);
        const ownVal = ownW != null ? ownW.value : "";
        const src = source || "leader";
        ghost.title = `Ignored while following another Fluid Shot Encoder (${src}).\n`
            + `Your saved value (${ownVal}) is untouched — unplug ${src} to edit.`;
        if (!existing) ctl.appendChild(ghost);
    }
}

function setWidgetDisabled(w, disable) {
    if (!w) return;
    if (disable) {
        if (!w.__c2cFrDisabledByFollow) {
            w.__c2cFrPrevDisabled = w.disabled;
            w.__c2cFrDisabledByFollow = true;
        }
        w.disabled = true;
    } else if (w.__c2cFrDisabledByFollow) {
        w.disabled = w.__c2cFrPrevDisabled;
        delete w.__c2cFrPrevDisabled;
        delete w.__c2cFrDisabledByFollow;
    }
}

function detectFollowState(node, telemetry) {
    const inputs = Array.isArray(node?.inputs) ? node.inputs : [];
    const ftmInp = inputs.find((i) => i?.name === "follow_time_map");
    if (ftmInp && ftmInp.link != null) {
        return { following: true, source: "time_map" };
    }
    const viInp = inputs.find((i) => i?.name === "video_info");
    if (viInp && viInp.link != null) {
        const links = node?.graph?.links;
        const link = links
            ? (typeof links.get === "function" ? links.get(viInp.link) : links[viInp.link])
            : null;
        const origin = link ? node?.graph?.getNodeById?.(link.origin_id) : null;
        if (origin && (origin.comfyClass === ENC_NODE || origin.type === ENC_NODE)) {
            return { following: true, source: "video_info" };
        }
        const originKind = String(origin?.comfyClass || origin?.type || "");
        const isPassthrough = !origin || /reroute|subgraph|getnode|setnode|getset/i.test(originKind);
        if (isPassthrough && telemetry?.following === true && telemetry?.follow_source === "video_info") {
            return { following: true, source: "video_info" };
        }
    }
    if (telemetry?.following === true && !ftmInp && !viInp) {
        return { following: true, source: telemetry.follow_source || "time_map" };
    }
    return { following: false, source: null };
}

function parseKnots(raw, maxFrame = 48) {
    const text = String(raw || "").trim();
    if (!text) return [];
    try {
        const parsed = JSON.parse(text);
        if (!Array.isArray(parsed)) return [];
        const out = [];
        for (const item of parsed) {
            if (item && typeof item === "object" && "frame" in item && "speed" in item) {
                const f = Math.max(0, Math.round(Number(item.frame) || 0));
                const s = Math.max(0.06, Math.min(1.0, Number(item.speed) || 1.0));
                out.push({ frame: f, speed: s });
            } else if (item && typeof item === "object" && "start" in item && "end" in item && "factor" in item) {
                const a = Math.max(0, Math.round(Number(item.start) || 0));
                const b = Math.max(a + 1, Math.round(Number(item.end) || a + 1));
                const spd = Math.max(0.06, Math.min(1.0, 1.0 / Math.max(1.0, Number(item.factor) || 1.0)));
                out.push({ frame: a, speed: spd }, { frame: b, speed: spd });
            }
        }
        out.sort((a, b) => a.frame - b.frame);
        return out;
    } catch (_) {
        return [];
    }
}

function defaultDipKnots(maxFrame = 48) {
    const n = Math.max(8, maxFrame);
    return [
        { frame: 0, speed: 1.0 },
        { frame: Math.round(n * 0.35), speed: 0.25 },
        { frame: Math.round(n * 0.65), speed: 0.25 },
        { frame: n, speed: 1.0 },
    ];
}

function serializeKnots(knots) {
    const clean = [...knots]
        .map((k) => ({ frame: Math.max(0, Math.round(k.frame)), speed: Number(Math.max(0.06, Math.min(1.0, k.speed)).toFixed(3)) }))
        .sort((a, b) => a.frame - b.frame);
    return JSON.stringify(clean);
}

// ── Encoder UI ───────────────────────────────────────────────────────────────

function mountEncoderUI(node) {
    if (node.__c2cFluidEncUI) return node.__c2cFluidEncUI;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "c2c-fr";

    const presetRow = document.createElement("div");
    presetRow.className = "c2c-fr__row";
    const presetBtns = [];
    for (const p of ENC_PRESETS) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-fr__btn";
        b.textContent = p.label;
        b.title = p.tip;
        b.dataset.pid = p.id;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            if (st.following) return;
            for (const [k, v] of Object.entries(p.vals)) setW(node, k, v);
            if (p.id === "manual" && !String(getW(node, "ramp_curve_json")?.value || "").trim()) {
                const n = Math.max(8, (st.telemetry?.src_count || 49) - 1);
                setW(node, "ramp_curve_json", serializeKnots(defaultDipKnots(n)));
            }
            syncAll();
        });
        presetRow.appendChild(b);
        presetBtns.push(b);
    }

    const stage = document.createElement("div");
    stage.className = "c2c-fr__stage";
    const canvas = document.createElement("canvas");
    canvas.className = "c2c-fr__canvas";
    const hint = document.createElement("span");
    hint.className = "c2c-fr__hint";
    stage.append(canvas, hint);

    const curveTools = document.createElement("div");
    curveTools.className = "c2c-fr__row";
    const btnDip = document.createElement("button");
    btnDip.type = "button";
    btnDip.className = "c2c-fr__btn";
    btnDip.textContent = "+ 4x Dip";
    btnDip.title = "Insert a 4x slowdown dip in the middle of the shot";
    const btnFlat = document.createElement("button");
    btnFlat.type = "button";
    btnFlat.className = "c2c-fr__btn";
    btnFlat.textContent = "Flat 1x";
    btnFlat.title = "Reset manual curve to flat 1.0x speed";
    const knotInfo = document.createElement("span");
    knotInfo.className = "c2c-fr__pill";
    knotInfo.textContent = "click=add · drag=edit · rclick=del";
    curveTools.append(btnDip, btnFlat, knotInfo);

    const metaRow = document.createElement("div");
    metaRow.className = "c2c-fr__meta";
    const followPill = document.createElement("span");
    followPill.className = "c2c-fr__pill c2c-fr__pill--follow";
    followPill.hidden = true;
    const framePill = document.createElement("span");
    framePill.className = "c2c-fr__pill";
    const gridPill = document.createElement("span");
    gridPill.className = "c2c-fr__pill";
    const engPill = document.createElement("span");
    engPill.className = "c2c-fr__pill";
    const cutPill = document.createElement("span");
    cutPill.className = "c2c-fr__pill c2c-fr__pill--crim";
    cutPill.hidden = true;
    metaRow.append(followPill, framePill, gridPill, engPill, cutPill);

    root.append(presetRow, stage, curveTools, metaRow);

    for (const el of [btnDip, btnFlat, canvas]) {
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
    }

    const st = {
        root,
        canvas,
        telemetry: node.properties?._c2cFluidTelemetry || null,
        knots: [],
        dragIdx: -1,
        hoverIdx: -1,
        writing: false,
        following: false,
        followSource: null,
    };
    node.__c2cFluidEncUI = st;

    const maxFrameOf = () => {
        if (st.telemetry?.src_count) return Math.max(2, Number(st.telemetry.src_count) - 1);
        const fromKnots = st.knots.reduce((m, k) => Math.max(m, k.frame), 0);
        return Math.max(fromKnots, 48);
    };

    const padL = 32, padR = 10, padT = 14, padB = 18;
    const toXY = (frame, speed, W, H, maxF) => {
        const x = padL + (frame / Math.max(1, maxF)) * Math.max(1, W - padL - padR);
        const y = padT + (1.0 - Math.max(0.06, Math.min(1.0, speed))) / 0.94 * Math.max(1, H - padT - padB);
        return [x, y];
    };
    const fromXY = (x, y, W, H, maxF) => {
        const frame = Math.round(Math.max(0, Math.min(maxF, ((x - padL) / Math.max(1, W - padL - padR)) * maxF)));
        const normY = Math.max(0, Math.min(1, (y - padT) / Math.max(1, H - padT - padB)));
        const speed = Math.max(0.06, Math.min(1.0, 1.0 - normY * 0.94));
        return { frame, speed };
    };

    const draw = () => {
        const rect = canvas.getBoundingClientRect();
        const cssW = Math.max(220, Math.round(rect.width || 340));
        const cssH = Math.max(108, Math.round(rect.height || 120));
        const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
        if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
            canvas.width = Math.round(cssW * dpr);
            canvas.height = Math.round(cssH * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.save();
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, cssW, cssH);

        const mode = String(getW(node, "mode")?.value || "auto_flow");
        const maxF = maxFrameOf();
        const plotW = Math.max(1, cssW - padL - padR);
        const plotH = Math.max(1, cssH - padT - padB);

        // Grid lines: speed 1x, 0.5x (2x slow), 0.25x (4x slow), 0.125x (8x slow)
        ctx.font = "600 11px ui-monospace,monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (const [spd, lbl] of [[1.0, "1x"], [0.5, "2x"], [0.25, "4x"], [0.125, "8x"]]) {
            const [, y] = toXY(0, spd, cssW, cssH, maxF);
            ctx.strokeStyle = spd === 1.0 ? "rgba(225, 29, 72,.25)" : "rgba(120,110,165,.14)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(padL, y);
            ctx.lineTo(cssW - padR, y);
            ctx.stroke();
            ctx.fillStyle = "rgba(180,172,220,.7)";
            ctx.fillText(lbl, padL - 4, y);
        }

        // Frame axis ticks
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let t = 0; t <= 4; t++) {
            const f = Math.round((t / 4) * maxF);
            const [x] = toXY(f, 1.0, cssW, cssH, maxF);
            ctx.fillStyle = "rgba(160,152,200,.6)";
            ctx.fillText(`f${f}`, x, cssH - padB + 4);
        }

        // 1. Telemetry layer (pair_motion area + inserts bars + scene_cuts)
        const tel = st.telemetry;
        if (tel && Array.isArray(tel.pair_motion) && tel.pair_motion.length) {
            const pm = tel.pair_motion.map((v) => (v == null || !Number.isFinite(Number(v)) ? 0 : Number(v)));
            const thr = Number(getW(node, "max_px_per_frame")?.value || 5.0);
            const peak = Math.max(thr * 1.5, ...pm, 1);

            // Inserts bars (subtle violet columns)
            if (Array.isArray(tel.inserts) && tel.inserts.length) {
                const maxIns = Math.max(1, ...tel.inserts.map((v) => Number(v) || 0));
                const barW = Math.max(2, plotW / Math.max(1, tel.inserts.length));
                ctx.fillStyle = "rgba(225, 29, 72,0.22)";
                tel.inserts.forEach((ins, i) => {
                    const n = Number(ins) || 0;
                    if (n <= 0) return;
                    const x = padL + (i / Math.max(1, tel.inserts.length)) * plotW;
                    const bh = (n / maxIns) * plotH * 0.72;
                    ctx.fillRect(x, padT + plotH - bh, Math.max(1.5, barW - 0.5), bh);
                });
            }

            // Pair motion polyline
            ctx.beginPath();
            pm.forEach((m, i) => {
                const x = padL + (i / Math.max(1, pm.length - 1)) * plotW;
                const y = padT + plotH - (m / peak) * plotH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            });
            ctx.strokeStyle = "rgb(155, 92, 255)";
            ctx.lineWidth = 1.6;
            ctx.stroke();

            // Threshold dashed guide (auto_flow)
            if (!st.following && mode === "auto_flow") {
                const ty = padT + plotH - (thr / peak) * plotH;
                ctx.save();
                ctx.setLineDash([4, 3]);
                ctx.strokeStyle = "rgba(255,190,92,0.55)";
                ctx.beginPath();
                ctx.moveTo(padL, ty);
                ctx.lineTo(cssW - padR, ty);
                ctx.stroke();
                ctx.restore();
            }

            // Scene cuts (vertical crimson markers)
            if (Array.isArray(tel.scene_cuts) && tel.scene_cuts.length) {
                ctx.save();
                ctx.setLineDash([3, 3]);
                ctx.strokeStyle = "rgb(255, 42, 85)";
                ctx.lineWidth = 1.4;
                for (const cutIdx of tel.scene_cuts) {
                    const x = padL + (Number(cutIdx) / Math.max(1, pm.length)) * plotW;
                    ctx.beginPath();
                    ctx.moveTo(x, padT);
                    ctx.lineTo(x, padT + plotH);
                    ctx.stroke();
                }
                ctx.restore();
            }
        }

        // 2. Active speed curve overlay
        if (st.following) {
            hint.textContent = tel
                ? `Following leader (${st.followSource || "lockstep"})`
                : "Following leader · run to plot";
        } else if (mode === "uniform") {
            const sf = Math.max(1, Number(getW(node, "slow_factor")?.value || 2.0));
            const spd = 1.0 / sf;
            const [, y] = toXY(0, spd, cssW, cssH, maxF);
            ctx.strokeStyle = "rgb(255, 42, 85)";
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.moveTo(padL, y);
            ctx.lineTo(cssW - padR, y);
            ctx.stroke();
            hint.textContent = `Uniform ${sf.toFixed(2)}x slow`;
        } else if (mode === "manual_curve") {
            const knots = st.knots.length ? st.knots : defaultDipKnots(maxF);
            ctx.beginPath();
            knots.forEach((k, i) => {
                const [x, y] = toXY(k.frame, k.speed, cssW, cssH, maxF);
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            });
            ctx.strokeStyle = "rgb(255, 42, 85)";
            ctx.lineWidth = 2.2;
            ctx.stroke();

            // Fill under curve (slowdown intensity)
            ctx.lineTo(toXY(knots[knots.length - 1].frame, 1.0, cssW, cssH, maxF)[0], padT);
            ctx.lineTo(toXY(knots[0].frame, 1.0, cssW, cssH, maxF)[0], padT);
            ctx.closePath();
            ctx.fillStyle = "rgba(255,42,85,0.14)";
            ctx.fill();

            // Control knots
            knots.forEach((k, i) => {
                const [x, y] = toXY(k.frame, k.speed, cssW, cssH, maxF);
                const active = i === st.dragIdx || i === st.hoverIdx;
                ctx.beginPath();
                ctx.arc(x, y, active ? 5.5 : 4.2, 0, Math.PI * 2);
                ctx.fillStyle = active ? "rgb(255, 255, 255)" : "rgb(255, 42, 85)";
                ctx.fill();
                ctx.strokeStyle = "rgb(8, 7, 15)";
                ctx.lineWidth = 1.5;
                ctx.stroke();
                if (active) {
                    ctx.fillStyle = "rgb(255, 255, 255)";
                    ctx.textAlign = "center";
                    ctx.textBaseline = "bottom";
                    ctx.fillText(`f${k.frame} ${(1 / k.speed).toFixed(1)}x`, x, y - 7);
                }
            });
            hint.textContent = `Manual (${knots.length} knots)`;
        } else if (mode === "external_curve") {
            const lines = String(getW(node, "external_curve_text")?.value || "").trim().split(/\r?\n/).filter(Boolean).length;
            hint.textContent = lines ? `External curve (${lines} lines)` : "Paste Nuke / Resolve / AE curve";
        } else {
            hint.textContent = tel ? "Flow motion + inserts" : "Run once for optical-flow curve";
        }

        ctx.restore();
    };

    const writeKnots = () => {
        st.writing = true;
        try {
            setW(node, "ramp_curve_json", serializeKnots(st.knots));
        } finally {
            st.writing = false;
        }
    };

    const hitKnot = (clientX, clientY) => {
        const rect = canvas.getBoundingClientRect();
        const x = clientX - rect.left;
        const y = clientY - rect.top;
        const maxF = maxFrameOf();
        let best = -1, bestD = 12;
        st.knots.forEach((k, i) => {
            const [kx, ky] = toXY(k.frame, k.speed, rect.width, rect.height, maxF);
            const d = Math.hypot(x - kx, y - ky);
            if (d < bestD) { bestD = d; best = i; }
        });
        return best;
    };

    canvas.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (st.following) return;
        if (String(getW(node, "mode")?.value || "auto_flow") !== "manual_curve") return;
        const rect = canvas.getBoundingClientRect();
        if (!st.knots.length) st.knots = defaultDipKnots(maxFrameOf());
        const idx = hitKnot(e.clientX, e.clientY);
        if (e.button === 2) {
            if (idx >= 0 && st.knots.length > 2) {
                st.knots.splice(idx, 1);
                writeKnots();
                draw();
            }
            return;
        }
        if (idx >= 0) {
            st.dragIdx = idx;
        } else {
            const pt = fromXY(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height, maxFrameOf());
            st.knots.push(pt);
            st.knots.sort((a, b) => a.frame - b.frame);
            st.dragIdx = st.knots.indexOf(pt);
            writeKnots();
        }
        try { canvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
        draw();
    });

    canvas.addEventListener("pointermove", (e) => {
        if (st.following) return;
        if (String(getW(node, "mode")?.value || "auto_flow") !== "manual_curve") return;
        const rect = canvas.getBoundingClientRect();
        if (st.dragIdx >= 0 && st.knots[st.dragIdx]) {
            const pt = fromXY(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height, maxFrameOf());
            st.knots[st.dragIdx] = pt;
            writeKnots();
            draw();
        } else {
            const h = hitKnot(e.clientX, e.clientY);
            if (h !== st.hoverIdx) {
                st.hoverIdx = h;
                draw();
            }
        }
    });

    const endDrag = () => {
        if (st.dragIdx < 0) return;
        st.dragIdx = -1;
        st.knots.sort((a, b) => a.frame - b.frame);
        writeKnots();
        draw();
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("contextmenu", (e) => {
        if (!st.following && String(getW(node, "mode")?.value || "auto_flow") === "manual_curve") e.preventDefault();
    });
    canvas.addEventListener("dblclick", (e) => {
        e.stopPropagation();
        if (st.following) return;
        if (String(getW(node, "mode")?.value || "auto_flow") !== "manual_curve") return;
        const idx = hitKnot(e.clientX, e.clientY);
        if (idx >= 0 && st.knots.length > 2) {
            st.knots.splice(idx, 1);
            writeKnots();
            draw();
        }
    });

    btnDip.addEventListener("click", (e) => {
        e.stopPropagation();
        st.knots = defaultDipKnots(maxFrameOf());
        writeKnots();
        draw();
    });
    btnFlat.addEventListener("click", (e) => {
        e.stopPropagation();
        const n = maxFrameOf();
        st.knots = [{ frame: 0, speed: 1.0 }, { frame: n, speed: 1.0 }];
        writeKnots();
        draw();
    });

    const syncVisibility = () => {
        const mode = String(getW(node, "mode")?.value || "auto_flow");
        setWidgetHidden(getW(node, "slow_factor"), mode !== "uniform");
        setWidgetHidden(getW(node, "ramp_curve_json"), mode !== "manual_curve");
        setWidgetHidden(getW(node, "external_curve_text"), mode !== "external_curve");
        curveTools.style.display = (!st.following && mode === "manual_curve") ? "flex" : "none";
        if (vueNodesActive()) {
            vueSyncNodeWidgets(node);
            vueFitNodeHeight(node);
        }
        node.setDirtyCanvas?.(true, true);
    };

    const syncAll = () => {
        const fState = detectFollowState(node, st.telemetry);
        st.following = fState.following;
        st.followSource = fState.source;

        followPill.hidden = !fState.following;
        if (fState.following) {
            const src = fState.source || "leader";
            followPill.textContent = `Following · ${src}`;
            followPill.title = `Timing, scene cuts, grid pad and warp motion follow the leading Fluid Shot Encoder (${src}). Local timing knobs are ignored.`;
        }
        presetRow.classList.toggle("is-following", fState.following);
        for (const name of FOLLOW_DISABLED_WIDGETS) {
            setWidgetDisabled(getW(node, name), fState.following);
        }
        syncCardFollowRows(node, fState.following, fState.source, st.telemetry);

        const mode = String(getW(node, "mode")?.value || "auto_flow");
        const grid = String(getW(node, "frame_grid")?.value || "none");
        const sf = Number(getW(node, "slow_factor")?.value || 2.0);
        const eng = String(getW(node, "interp_engine")?.value || "farneback");

        if (!st.writing) {
            const parsed = parseKnots(getW(node, "ramp_curve_json")?.value, maxFrameOf());
            if (parsed.length) st.knots = parsed;
        }

        for (const b of presetBtns) {
            const pid = b.dataset.pid;
            const active =
                (pid === "h3" && mode === "auto_flow" && grid === "MiniMax H3")
                || (pid === "wan" && mode === "auto_flow" && grid === "Wan")
                || (pid === "slow2" && mode === "uniform" && Math.abs(sf - 2.0) < 0.01)
                || (pid === "slow4" && mode === "uniform" && Math.abs(sf - 4.0) < 0.01)
                || (pid === "manual" && mode === "manual_curve")
                || (pid === "ext" && mode === "external_curve");
            b.disabled = fState.following;
            b.classList.toggle("is-active", !fState.following && active);
        }

        const tel = st.telemetry;
        const padMult = Number(getW(node, "pad_to_multiple")?.value || 0);
        const padMultTag = padMult > 0 ? ` · pad ×${padMult}` : "";
        if (tel && tel.src_count != null) {
            const padNote = tel.grid_pad ? ` (+${tel.grid_pad} pad)` : "";
            framePill.textContent = `${tel.src_count}f → ${tel.out_count}f${padNote}`;
            framePill.className = "c2c-fr__pill c2c-fr__pill--ok";
            gridPill.textContent = `grid: ${tel.frame_grid || grid}${padMultTag}`;
            const engUsed = String(tel.engine_used || eng);
            engPill.textContent = engUsed.length > 22 ? engUsed.slice(0, 21) + "…" : engUsed;
            engPill.title = engUsed;
            const cuts = Array.isArray(tel.scene_cuts) ? tel.scene_cuts.length : 0;
            cutPill.hidden = cuts === 0;
            cutPill.textContent = `${cuts} cut${cuts === 1 ? "" : "s"}`;
        } else {
            framePill.textContent = fState.following ? "lockstep · run to sync" : `mode: ${mode}`;
            framePill.className = "c2c-fr__pill";
            gridPill.textContent = `grid: ${grid}${padMultTag}`;
            engPill.textContent = eng.startsWith("best flow") ? "best flow" : eng.split(" ")[0];
            engPill.title = eng;
            cutPill.hidden = true;
        }

        syncVisibility();
        draw();
    };

    for (const name of ["mode", "slow_factor", "interp_engine", "frame_grid", "pad_to_multiple", "max_px_per_frame", "ramp_curve_json", "external_curve_text"]) {
        const w = getW(node, name);
        if (w && !w.__c2cFrHooked) {
            w.__c2cFrHooked = true;
            const orig = w.callback;
            w.callback = function (...args) {
                const r = orig?.apply(this, args);
                syncAll();
                return r;
            };
        }
    }

    st.syncAll = syncAll;
    st.draw = draw;
    st.onTelemetry = (payload) => {
        if (!payload || typeof payload !== "object") return;
        st.telemetry = payload;
        node.properties = node.properties || {};
        node.properties._c2cFluidTelemetry = payload;
        syncAll();
    };

    const panel = mountPanel(node, "c2c_fluid_ramp_panel", root, { minHeight: 206, fill: true });
    panel.onPanelResize = () => draw();
    if ((node.size?.[0] || 0) < 380) node.size[0] = 380;
    const prevRelayout = node.__c2cOnRelayout;
    node.__c2cOnRelayout = () => {
        try { prevRelayout?.(); } catch (_e) { /* ignore */ }
        syncCardFollowRows(node, st.following, st.followSource, st.telemetry);
    };
    syncAll();
    return st;
}

// ── Decoder UI ───────────────────────────────────────────────────────────────

function mountDecoderUI(node) {
    if (node.__c2cFluidDecUI) return node.__c2cFluidDecUI;
    ensureStyles();

    const root = document.createElement("div");
    root.className = "c2c-fr";

    const modeRow = document.createElement("div");
    modeRow.className = "c2c-fr__row";
    const modes = [
        ["exact_pick", "Exact Pick"],
        ["shutter_blend", "Shutter Blend"],
        ["flow_motion_blur", "Flow Blur"],
        ["flow_motion_blur (clean)", "Flow Blur (Clean)"],
    ];
    const modeBtns = [];
    for (const [val, lbl] of modes) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-fr__btn";
        b.textContent = lbl;
        b.dataset.val = val;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            setW(node, "restore_mode", val);
            syncAll();
        });
        modeRow.appendChild(b);
        modeBtns.push(b);
    }

    const shutterRow = document.createElement("div");
    shutterRow.className = "c2c-fr__row";
    const sLbl = document.createElement("span");
    sLbl.className = "c2c-fr__pill";
    sLbl.textContent = "Shutter";
    shutterRow.appendChild(sLbl);
    const shutterBtns = [];
    for (const ang of SHUTTER_PRESETS) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-fr__btn";
        b.textContent = `${ang}°`;
        b.dataset.ang = String(ang);
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            setW(node, "shutter_angle", ang);
            syncAll();
        });
        shutterRow.appendChild(b);
        shutterBtns.push(b);
    }

    const metaRow = document.createElement("div");
    metaRow.className = "c2c-fr__meta";
    const mapPill = document.createElement("span");
    mapPill.className = "c2c-fr__pill";
    const modeInfo = document.createElement("span");
    metaRow.append(mapPill, modeInfo);

    root.append(modeRow, shutterRow, metaRow);

    const syncAll = () => {
        const rm = String(getW(node, "restore_mode")?.value || "exact_pick");
        const ang = Number(getW(node, "shutter_angle")?.value ?? 180);
        const isExact = rm === "exact_pick";
        const allowApprox = getW(node, "allow_approximate")?.value !== false;

        setWidgetHidden(getW(node, "shutter_angle"), isExact);
        setWidgetHidden(getW(node, "count_change"), !allowApprox);
        shutterRow.style.display = isExact ? "none" : "flex";
        if (vueNodesActive()) {
            vueSyncNodeWidgets(node);
            vueFitNodeHeight(node);
        }

        for (const b of modeBtns) b.classList.toggle("is-active", b.dataset.val === rm);
        for (const b of shutterBtns) b.classList.toggle("is-active", Math.abs(Number(b.dataset.ang) - ang) < 1);

        const tmInp = (node.inputs || []).find((i) => i?.name === "time_map");
        const wired = Boolean(tmInp && tmInp.link != null);
        const hasJson = Boolean(String(getW(node, "time_map_json")?.value || "").trim());
        mapPill.textContent = wired ? "TIMEMAP wired" : (hasJson ? "JSON map" : "Needs time_map");
        mapPill.className = "c2c-fr__pill " + (wired || hasJson ? "c2c-fr__pill--ok" : "c2c-fr__pill--crim");
        modeInfo.textContent = isExact
            ? "1:1 exact original frame picks"
            : `${rm === "shutter_blend" ? "32-bit float shutter blend" : "Flow motion blur"} · ${ang}°`;
        node.setDirtyCanvas?.(true, true);
    };

    for (const name of ["restore_mode", "shutter_angle", "time_map_json"]) {
        const w = getW(node, name);
        if (w && !w.__c2cFrDecHooked) {
            w.__c2cFrDecHooked = true;
            const orig = w.callback;
            w.callback = function (...args) {
                const r = orig?.apply(this, args);
                syncAll();
                return r;
            };
        }
    }

    const st = { root, syncAll };
    node.__c2cFluidDecUI = st;
    mountPanel(node, "c2c_fluid_dec_panel", root, { minHeight: 88, fill: false });
    if ((node.size?.[0] || 0) < 340) node.size[0] = 340;
    syncAll();
    return st;
}

export const extensionDef = {
    name: "C2C.FluidShotRampUI",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (name !== ENC_NODE && name !== DEC_NODE) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (name === ENC_NODE) mountEncoderUI(this);
            else mountDecoderUI(this);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure?.apply(this, arguments);
            if (name === ENC_NODE) {
                const st = mountEncoderUI(this);
                st.telemetry = this.properties?._c2cFluidTelemetry || st.telemetry;
                st.syncAll();
            } else {
                mountDecoderUI(this).syncAll();
            }
            return r;
        };

        if (name === ENC_NODE) {
            const origAdded = nodeType.prototype.onAdded;
            nodeType.prototype.onAdded = function () {
                const r = origAdded?.apply(this, arguments);
                queueMicrotask(() => { this.__c2cFluidEncUI?.syncAll?.(); });
                return r;
            };
            const origExec = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output) {
                const r = origExec?.apply(this, arguments);
                const item = Array.isArray(output?.c2c_fluid_enc) ? output.c2c_fluid_enc[0] : output?.c2c_fluid_enc;
                if (item) mountEncoderUI(this).onTelemetry(item);
                return r;
            };
            const origConn = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const r = origConn?.apply(this, arguments);
                const st = mountEncoderUI(this);
                const fState = detectFollowState(this, st.telemetry);
                if (!fState.following && st.telemetry?.following) {
                    st.telemetry = null;
                    if (this.properties) {
                        delete this.properties._c2cFluidTelemetry;
                    }
                }
                st.syncAll();
                return r;
            };
        } else {
            const origConn = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const r = origConn?.apply(this, arguments);
                mountDecoderUI(this).syncAll();
                return r;
            };
        }
    },
};

export default extensionDef;
