/**
 * Face Guide GNM (C2C) interactive node panel (L9.688).
 *
 * Provides:
 *   1. Wide-plate framing hint & live fit-warning banner.
 *   2. Clickable SVG face-map part picker + quick part chips synced 2-way with the `part` widget,
 *      with live visual feedback for opacity, edge_softness, grow, look, and teeth mode.
 *   3. Interactive scrubbed-frame lip-opening timeline (`plate_open_px` vs `mesh_open_px`) from
 *      `ui.c2c_gnm_guide[0]`, marking lost frames, lip-seal frames, estimated frames, and scene cuts,
 *      with prev/next/worst/lost jump buttons.
 *
 * Mounted via c2c_ui/node_panel.js `mountPanel` (serialize=false; Classic, Nodes 2.0 & Subgraph safe).
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { mountPanel } from "../c2c_ui/node_panel.js";

const STYLE_ID = "c2c-gnm-guide-v1";
const PANEL_MIN_H = 286;
const PANEL_MAX_H = 420;
const PANEL_MARGIN = 4;
const TIMELINE_H = 54;
const SVG_NS = "http://www.w3.org/2000/svg";

const PARTS = {
    MOUTH: "mouth (lips, teeth, tongue)",
    LIPS: "lips only",
    LOWER: "lower face (nose tip to chin)",
    JAW: "jaw + chin",
    NOSE: "nose",
    EYES: "eyes",
    BROWS: "brows",
    UPPER: "upper face",
    FACE: "whole face",
    HEAD: "full head",
    NECK: "head + neck",
    CUSTOM: "custom (vertex groups)",
};

const QUICK_PARTS = [
    { label: "Mouth", value: PARTS.MOUTH },
    { label: "Lips Only", value: PARTS.LIPS },
    { label: "Lower Face", value: PARTS.LOWER },
    { label: "Whole Face", value: PARTS.FACE },
    { label: "Full Head", value: PARTS.HEAD },
    { label: "Custom", value: PARTS.CUSTOM },
];

/** Map each selectable part to which SVG sub-regions should illuminate on the face map. */
const ACTIVE_ZONES = {
    [PARTS.MOUTH]: ["mouth", "lips"],
    [PARTS.LIPS]: ["lips"],
    [PARTS.LOWER]: ["lower", "jaw", "mouth", "lips"],
    [PARTS.JAW]: ["jaw"],
    [PARTS.NOSE]: ["nose"],
    [PARTS.EYES]: ["eyes"],
    [PARTS.BROWS]: ["brows"],
    [PARTS.UPPER]: ["upper", "brows", "eyes", "nose"],
    [PARTS.FACE]: ["upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.HEAD]: ["head", "upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.NECK]: ["neck", "head", "upper", "brows", "eyes", "nose", "lower", "jaw", "mouth", "lips"],
    [PARTS.CUSTOM]: ["upper", "lower", "mouth"],
};

const WATCHED_WIDGETS = [
    "part", "look", "opacity", "edge_softness", "grow", "teeth", "under_part",
];

const CSS = `
.c2c-gnm {
  box-sizing: border-box;
  display: flex;
  flex-direction: column;
  padding: 6px;
  border-radius: 7px;
  background: var(--cu-sunken);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink);
  font-family: var(--cu-font-ui);
  font-size: 11px;
  line-height: 1.3;
  user-select: none;
}
.c2c-gnm__inner {
  display: flex;
  flex-direction: column;
  gap: 6px;
  width: 100%;
  flex: 0 0 auto;
}
.c2c-gnm__banner {
  flex-shrink: 0;
  min-height: 22px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 4px 7px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.c2c-gnm__banner[data-tone="warn"] {
  border-color: var(--cu-warn);
  background: color-mix(in srgb, var(--cu-warn) 14%, var(--cu-ground));
  color: var(--cu-warn);
}
.c2c-gnm__banner[data-tone="danger"] {
  border-color: var(--cu-danger);
  background: color-mix(in srgb, var(--cu-danger) 15%, var(--cu-ground));
  color: var(--cu-danger);
}
.c2c-gnm__banner[data-tone="ok"] {
  border-color: color-mix(in srgb, var(--cu-ok) 55%, var(--cu-edge));
  background: color-mix(in srgb, var(--cu-ok) 10%, var(--cu-ground));
  color: var(--cu-ok);
}
.c2c-gnm__mid {
  flex-shrink: 0;
  display: flex;
  align-items: stretch;
  gap: 8px;
  min-height: 108px;
}
.c2c-gnm__mapwrap {
  flex: 0 0 92px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  padding: 4px;
  position: relative;
  overflow: hidden;
}
.c2c-gnm__svg {
  width: 84px;
  height: 100px;
  display: block;
}
.c2c-gnm__zone {
  fill: var(--cu-raised);
  stroke: var(--cu-edge-strong);
  stroke-width: 1.1;
  cursor: pointer;
  transition: fill 0.12s, stroke 0.12s, opacity 0.12s;
}
.c2c-gnm__zone:hover {
  stroke: var(--cu-accent-hover);
  fill: color-mix(in srgb, var(--cu-accent) 24%, var(--cu-raised));
}
.c2c-gnm__zone[data-active="true"] {
  fill: color-mix(in srgb, var(--cu-accent) 52%, var(--cu-raised));
  stroke: var(--cu-accent);
  stroke-width: 1.6;
}
.c2c-gnm__zone--lips[data-active="true"] {
  fill: var(--cu-accent);
  stroke: var(--cu-on-accent);
  stroke-width: 1.2;
}
.c2c-gnm__right {
  flex: 1 1 auto;
  min-width: 0;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 5px;
}
.c2c-gnm__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.c2c-gnm__chip {
  all: unset;
  cursor: pointer;
  padding: 3px 6px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
  transition: border-color 0.12s, background 0.12s, color 0.12s;
}
.c2c-gnm__chip:hover {
  border-color: var(--cu-accent-hover);
  color: var(--cu-ink);
}
.c2c-gnm__chip[aria-pressed="true"] {
  border-color: var(--cu-accent);
  background: color-mix(in srgb, var(--cu-accent) 20%, var(--cu-panel));
  color: var(--cu-ink);
}
.c2c-gnm__meta {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-dim);
}
.c2c-gnm__pill {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
}
.c2c-gnm__timeline-box {
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.c2c-gnm__tbar {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
  flex-wrap: wrap;
}
.c2c-gnm__stats {
  display: flex;
  align-items: center;
  gap: 4px;
  flex-wrap: wrap;
  font-family: var(--cu-font-mono);
  font-size: 11px;
}
.c2c-gnm__stat {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--cu-panel);
  border: 1px solid var(--cu-edge);
  color: var(--cu-ink-soft);
}
.c2c-gnm__stat[data-tone="warn"] {
  border-color: var(--cu-warn);
  color: var(--cu-warn);
}
.c2c-gnm__stat[data-tone="danger"] {
  border-color: var(--cu-danger);
  color: var(--cu-danger);
}
.c2c-gnm__stat[data-tone="ok"] {
  border-color: color-mix(in srgb, var(--cu-ok) 60%, var(--cu-edge));
  color: var(--cu-ok);
}
.c2c-gnm__nav {
  display: flex;
  align-items: center;
  gap: 3px;
}
.c2c-gnm__btn {
  all: unset;
  cursor: pointer;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  background: var(--cu-raised);
  border: 1px solid var(--cu-edge-strong);
  color: var(--cu-ink-soft);
}
.c2c-gnm__btn:hover:not(:disabled) {
  border-color: var(--cu-accent);
  color: var(--cu-ink);
}
.c2c-gnm__btn:disabled {
  opacity: 0.4;
  cursor: default;
}
.c2c-gnm__cv {
  flex-shrink: 0;
  display: block;
  width: 100%;
  height: 54px;
  border-radius: 5px;
  background: var(--cu-ground);
  border: 1px solid var(--cu-edge);
  cursor: ew-resize;
}
.c2c-gnm__foot {
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 2px 6px;
  font-family: var(--cu-font-mono);
  font-size: 11px;
  color: var(--cu-ink-soft);
  white-space: normal;
  overflow: visible;
}
.c2c-gnm__flag {
  font-weight: 700;
  color: var(--cu-ok);
}
.c2c-gnm__flag[data-tone="warn"] { color: var(--cu-warn); }
.c2c-gnm__flag[data-tone="danger"] { color: var(--cu-danger); }
`;

function ensureCss() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

function resolveColor(el, token, fallbackRgb) {
    try {
        const v = getComputedStyle(el).getPropertyValue(token).trim();
        if (v) return v;
    } catch (_e) { /* ignore */ }
    return fallbackRgb;
}

function svgEl(tag, attrs = {}) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    return el;
}

function widgetByName(node, name) {
    return (node.widgets || []).find((w) => w && w.name === name) || null;
}

function setWidgetValue(node, name, value) {
    const w = widgetByName(node, name);
    if (!w || w.value === value) return;
    w.value = value;
    try { w.callback?.(value, app.canvas, node); } catch (_e) { /* ignore */ }
    node.setDirtyCanvas?.(true, true);
}

function fmtPx(v) {
    return (v === null || v === undefined || !Number.isFinite(Number(v))) ? "—" : Number(v).toFixed(1);
}

function buildFaceMapSvg(onPickPart) {
    const svg = svgEl("svg", { viewBox: "0 0 100 120", class: "c2c-gnm__svg", role: "img", "aria-label": "GNM face part picker" });

    // Ordered back-to-front so clicking inner features (lips, mouth, nose, eyes, brows) wins over outer head/face.
    const specs = [
        { zone: "neck", part: PARTS.NECK, title: "Head + Neck", tag: "path",
          attrs: { d: "M 34 90 L 34 112 Q 50 118 66 112 L 66 90 Z" } },
        { zone: "head", part: PARTS.HEAD, title: "Full Head", tag: "path",
          attrs: { d: "M 22 48 C 22 14 78 14 78 48 C 78 72 68 94 50 96 C 32 94 22 72 22 48 Z" } },
        { zone: "upper", part: PARTS.UPPER, title: "Upper Face", tag: "path",
          attrs: { d: "M 27 46 C 27 26 73 26 73 46 L 71 58 L 29 58 Z" } },
        { zone: "lower", part: PARTS.LOWER, title: "Lower Face (nose tip to chin)", tag: "path",
          attrs: { d: "M 29 58 L 71 58 C 70 76 62 91 50 93 C 38 91 30 76 29 58 Z" } },
        { zone: "jaw", part: PARTS.JAW, title: "Jaw + Chin", tag: "path",
          attrs: { d: "M 30 68 C 33 83 41 92 50 94 C 59 92 67 83 70 68 L 65 78 C 60 85 55 88 50 88 C 45 88 40 85 35 78 Z" } },
        { zone: "brows", part: PARTS.BROWS, title: "Brows", tag: "path",
          attrs: { d: "M 31 41 Q 38 36 45 40 Q 38 39 31 42 Z M 55 40 Q 62 36 69 41 Q 62 39 55 42 Z" } },
        { zone: "eyes", part: PARTS.EYES, title: "Eyes", tag: "path",
          attrs: { d: "M 32 48 Q 38.5 44 45 48 Q 38.5 52 32 48 Z M 55 48 Q 61.5 44 68 48 Q 61.5 52 55 48 Z" } },
        { zone: "nose", part: PARTS.NOSE, title: "Nose", tag: "path",
          attrs: { d: "M 47 47 L 53 47 L 56 62 Q 50 65 44 62 Z" } },
        { zone: "mouth", part: PARTS.MOUTH, title: "Mouth (lips, teeth, tongue)", tag: "ellipse",
          attrs: { cx: 50, cy: 74, rx: 13, ry: 7.5 } },
        { zone: "lips", part: PARTS.LIPS, title: "Lips Only", tag: "path",
          attrs: { d: "M 39 74 Q 44.5 69.5 50 71.5 Q 55.5 69.5 61 74 Q 55.5 79 50 79 Q 44.5 79 39 74 Z",
                   class: "c2c-gnm__zone c2c-gnm__zone--lips" } },
    ];

    const zoneEls = new Map();
    for (const sp of specs) {
        const el = svgEl(sp.tag, { class: sp.attrs.class || "c2c-gnm__zone", ...sp.attrs });
        el.dataset.zone = sp.zone;
        el.dataset.part = sp.part;
        const titleEl = svgEl("title");
        titleEl.textContent = `${sp.title} — click to select`;
        el.appendChild(titleEl);
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("click", (e) => {
            e.stopPropagation();
            onPickPart(sp.part);
        });
        svg.appendChild(el);
        zoneEls.set(sp.zone, el);
    }

    return { svg, zoneEls };
}

function attachPanel(node) {
    if (node.__c2cGnmPanel) return;
    ensureCss();

    const root = document.createElement("div");
    root.className = "c2c-gnm";

    // Row 1: framing / warning banner
    const banner = document.createElement("div");
    banner.className = "c2c-gnm__banner";
    banner.textContent = "Wide plate in, crop after this node";

    // Row 2: face map + quick chips + live parameter readout
    const mid = document.createElement("div");
    mid.className = "c2c-gnm__mid";

    const mapWrap = document.createElement("div");
    mapWrap.className = "c2c-gnm__mapwrap";
    const { svg, zoneEls } = buildFaceMapSvg((part) => {
        setWidgetValue(node, "part", part);
        schedulePaint();
    });
    mapWrap.appendChild(svg);

    const right = document.createElement("div");
    right.className = "c2c-gnm__right";

    const chips = document.createElement("div");
    chips.className = "c2c-gnm__chips";
    const chipMap = new Map();
    for (const qp of QUICK_PARTS) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "c2c-gnm__chip";
        btn.textContent = qp.label;
        btn.title = qp.value;
        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            setWidgetValue(node, "part", qp.value);
            schedulePaint();
        });
        chips.appendChild(btn);
        chipMap.set(qp.value, btn);
    }

    const meta = document.createElement("div");
    meta.className = "c2c-gnm__meta";
    right.append(chips, meta);
    mid.append(mapWrap, right);

    // Row 3: scrubbed lip-opening timeline & fit diagnostics
    const tbox = document.createElement("div");
    tbox.className = "c2c-gnm__timeline-box";

    const tbar = document.createElement("div");
    tbar.className = "c2c-gnm__tbar";
    const statsEl = document.createElement("div");
    statsEl.className = "c2c-gnm__stats";

    const nav = document.createElement("div");
    nav.className = "c2c-gnm__nav";
    const mkBtn = (label, title, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-gnm__btn";
        b.textContent = label;
        b.title = title;
        b.disabled = true;
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            onClick();
        });
        return b;
    };

    let curFrame = 0;
    let raf = 0;

    const getCard = () => node.__c2cGnmCard || null;
    const setFrame = (f) => {
        const card = getCard();
        const n = Number(card?.frames) || 0;
        if (n <= 0) return;
        curFrame = Math.max(0, Math.min(n - 1, Math.round(f)));
        schedulePaint();
    };

    const btnPrev = mkBtn("◀", "Previous frame", () => setFrame(curFrame - 1));
    const btnNext = mkBtn("▶", "Next frame", () => setFrame(curFrame + 1));
    const btnWorst = mkBtn("Worst", "Jump to frame with largest lip error", () => {
        const card = getCard();
        const errs = card?.lip_error_px;
        if (!Array.isArray(errs) || !errs.length) return;
        let bestIdx = 0;
        let bestVal = -1;
        for (let i = 0; i < errs.length; i++) {
            const e = Number(errs[i]);
            if (Number.isFinite(e) && e > bestVal) {
                bestVal = e;
                bestIdx = i;
            }
        }
        setFrame(bestIdx);
    });
    const btnLost = mkBtn("Lost", "Jump to next lost frame", () => {
        const lost = getCard()?.lost;
        if (!Array.isArray(lost) || !lost.length) return;
        const next = lost.find((f) => f > curFrame);
        setFrame(next !== undefined ? next : lost[0]);
    });
    nav.append(btnPrev, btnNext, btnWorst, btnLost);
    tbar.append(statsEl, nav);

    const cv = document.createElement("canvas");
    cv.className = "c2c-gnm__cv";

    const foot = document.createElement("div");
    foot.className = "c2c-gnm__foot";
    const footText = document.createElement("span");
    footText.textContent = "Run once to inspect per-frame lip fit";
    const footFlag = document.createElement("span");
    footFlag.className = "c2c-gnm__flag";
    foot.append(footText, footFlag);

    tbox.append(tbar, cv, foot);
    const inner = document.createElement("div");
    inner.className = "c2c-gnm__inner";
    inner.append(banner, mid, tbox);
    root.append(inner);

    // Canvas scrubbing interaction
    let scrubbing = false;
    const frameFromPointer = (ev) => {
        const card = getCard();
        const n = Number(card?.frames) || 0;
        if (n <= 1) return 0;
        const br = cv.getBoundingClientRect();
        const u = Math.max(0, Math.min(1, (ev.clientX - br.left) / Math.max(1, br.width)));
        return Math.round(u * (n - 1));
    };
    cv.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (!getCard()?.frames) return;
        scrubbing = true;
        try { cv.setPointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        setFrame(frameFromPointer(e));
    });
    cv.addEventListener("pointermove", (e) => {
        if (!scrubbing) return;
        e.stopPropagation();
        setFrame(frameFromPointer(e));
    });
    const endScrub = (e) => {
        if (!scrubbing) return;
        scrubbing = false;
        try { cv.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
    };
    cv.addEventListener("pointerup", endScrub);
    cv.addEventListener("pointercancel", endScrub);

    function addPill(container, text, tone = null) {
        const sp = document.createElement("span");
        sp.className = container === meta ? "c2c-gnm__pill" : "c2c-gnm__stat";
        if (tone) sp.dataset.tone = tone;
        sp.textContent = text;
        container.appendChild(sp);
    }

    function paint() {
        raf = 0;
        const part = String(widgetByName(node, "part")?.value ?? PARTS.MOUTH);
        const look = String(widgetByName(node, "look")?.value ?? "studio");
        const opacity = Number(widgetByName(node, "opacity")?.value ?? 1.0);
        const edge = Number(widgetByName(node, "edge_softness")?.value ?? 1.0);
        const grow = Number(widgetByName(node, "grow")?.value ?? 0.0);
        const teeth = String(widgetByName(node, "teeth")?.value ?? "");

        // 1. Update SVG face map highlights & live visual feedback for opacity / edge / grow
        const activeList = ACTIVE_ZONES[part] || ACTIVE_ZONES[PARTS.MOUTH];
        const activeSet = new Set(activeList);
        const visOpacity = Number.isFinite(opacity) ? Math.max(0.2, Math.min(1.0, 0.2 + 0.8 * opacity)) : 1.0;
        const growStroke = Number.isFinite(grow) ? Math.max(0.8, Math.min(3.4, 1.5 + grow * 0.09)) : 1.5;
        const blurPx = Number.isFinite(edge) ? Math.max(0, Math.min(2.2, edge * 0.14)) : 0;

        for (const [z, el] of zoneEls.entries()) {
            const on = activeSet.has(z);
            el.dataset.active = on ? "true" : "false";
            el.style.opacity = on ? String(visOpacity) : "0.75";
            el.style.strokeWidth = on ? `${growStroke.toFixed(2)}` : "";
            el.style.filter = (on && blurPx > 0.15) ? `drop-shadow(0 0 ${blurPx.toFixed(1)}px var(--cu-accent))` : "";
        }

        for (const [val, btn] of chipMap.entries()) {
            btn.setAttribute("aria-pressed", String(val === part));
        }

        meta.textContent = "";
        addPill(meta, look);
        addPill(meta, `op ${Number.isFinite(opacity) ? opacity.toFixed(2) : "1.00"}`);
        addPill(meta, `edge ${Number.isFinite(edge) ? edge.toFixed(1) : "1.0"}%`);
        addPill(meta, `grow ${Number.isFinite(grow) ? (grow >= 0 ? `+${grow.toFixed(1)}` : grow.toFixed(1)) : "0.0"}%`);
        if (teeth) {
            const shortTeeth = teeth.startsWith("closed") ? "teeth: closed"
                : teeth.startsWith("none") ? "teeth: dark" : "teeth: auto";
            addPill(meta, shortTeeth);
        }

        // 2. Update banner, summary stats, and timeline canvas from card
        const card = getCard();
        statsEl.textContent = "";
        const nFrames = Number(card?.frames) || 0;
        const hasCard = Boolean(card && nFrames > 0);

        btnPrev.disabled = !hasCard || curFrame <= 0;
        btnNext.disabled = !hasCard || curFrame >= nFrames - 1;
        btnWorst.disabled = !hasCard || !Array.isArray(card?.lip_error_px) || !card.lip_error_px.length;
        btnLost.disabled = !hasCard || !Array.isArray(card?.lost) || !card.lost.length;

        if (!hasCard) {
            banner.dataset.tone = "";
            banner.textContent = "Wide plate in, crop after this node";
            addPill(statsEl, "ready");
            footText.textContent = "Run once to inspect per-frame lip fit";
            footFlag.textContent = "";
            footFlag.dataset.tone = "";
            paintCanvas(null);
            return;
        }

        const lostSet = new Set(Array.isArray(card.lost) ? card.lost : []);
        const estSet = new Set(Array.isArray(card.estimated) ? card.estimated : []);
        const sealSet = new Set(Array.isArray(card.closed_by_seal) ? card.closed_by_seal : []);
        const cutSet = new Set(Array.isArray(card.scene_cuts) ? card.scene_cuts : []);
        const meanErr = Number(card.stats?.lip_error_px);
        const facesFound = Number(card.faces_found) || 0;
        const faceUsed = Number(card.face_used) || 1;

        if (lostSet.size > 0) {
            banner.dataset.tone = "danger";
            banner.textContent = `${lostSet.size}/${nFrames} lost frame(s) — untouched plate shown there`;
        } else if (Number.isFinite(meanErr) && meanErr > 2.5) {
            banner.dataset.tone = "warn";
            banner.textContent = `Mean lip error ${meanErr.toFixed(1)} px — feed wide uncropped plate`;
        } else {
            banner.dataset.tone = "ok";
            banner.textContent = `Tracked ${nFrames} f cleanly · wide plate in, crop after`;
        }

        addPill(statsEl, `${nFrames}f`);
        if (facesFound > 0) addPill(statsEl, `face ${faceUsed}/${facesFound}`);
        if (Number.isFinite(meanErr)) {
            addPill(statsEl, `err ${meanErr.toFixed(1)}px`, meanErr > 2.5 ? "warn" : "ok");
        }
        if (lostSet.size > 0) addPill(statsEl, `lost ${lostSet.size}`, "danger");
        if (sealSet.size > 0) addPill(statsEl, `seal ${sealSet.size}`, "warn");
        if (cutSet.size > 0) addPill(statsEl, `cuts ${cutSet.size}`);

        curFrame = Math.max(0, Math.min(nFrames - 1, curFrame));
        const pVal = card.plate_open_px?.[curFrame];
        const mVal = card.mesh_open_px?.[curFrame];
        const eVal = card.lip_error_px?.[curFrame];
        footText.textContent = `f${curFrame}/${nFrames - 1} · p ${fmtPx(pVal)} · m ${fmtPx(mVal)} · err ${fmtPx(eVal)}px`;

        if (lostSet.has(curFrame)) {
            footFlag.textContent = "LOST (plate)";
            footFlag.dataset.tone = "danger";
        } else if (estSet.has(curFrame)) {
            footFlag.textContent = "ESTIMATED";
            footFlag.dataset.tone = "warn";
        } else if (sealSet.has(curFrame)) {
            footFlag.textContent = "SEALED";
            footFlag.dataset.tone = "warn";
        } else {
            footFlag.textContent = "OK";
            footFlag.dataset.tone = "";
        }

        paintCanvas({ card, lostSet, estSet, sealSet, cutSet });
        syncPanelHeight(card);
    }

    function paintCanvas(state) {
        const dpr = window.devicePixelRatio || 1;
        const W = Math.max(160, Math.round(cv.clientWidth || 280));
        const H = TIMELINE_H;
        if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) {
            cv.width = Math.round(W * dpr);
            cv.height = Math.round(H * dpr);
        }
        const g = cv.getContext("2d");
        g.setTransform(dpr, 0, 0, dpr, 0, 0);
        g.clearRect(0, 0, W, H);

        const colAccent = resolveColor(root, "--cu-accent", "rgb(244, 63, 94)");
        const colOk = resolveColor(root, "--cu-ok", "rgb(82, 196, 140)");
        const colWarn = resolveColor(root, "--cu-warn", "rgb(212, 166, 90)");
        const colDanger = resolveColor(root, "--cu-danger", "rgb(255, 42, 75)");
        const colDim = resolveColor(root, "--cu-ink-dim", "rgb(142, 127, 135)");
        const colInk = resolveColor(root, "--cu-ink", "rgb(245, 240, 242)");

        if (!state) {
            g.fillStyle = colDim;
            g.font = "11px sans-serif";
            g.textAlign = "center";
            g.textBaseline = "middle";
            g.fillText("No run yet — plate vs mesh lip curve shows here", W / 2, H / 2);
            return;
        }

        const { card, lostSet, estSet, sealSet, cutSet } = state;
        const n = Number(card.frames) || 1;
        const plate = Array.isArray(card.plate_open_px) ? card.plate_open_px : [];
        const mesh = Array.isArray(card.mesh_open_px) ? card.mesh_open_px : [];

        let vmax = 1.0;
        for (let i = 0; i < n; i++) {
            const a = Number(plate[i]);
            const b = Number(mesh[i]);
            if (Number.isFinite(a) && a > vmax) vmax = a;
            if (Number.isFinite(b) && b > vmax) vmax = b;
        }
        const padX = 6;
        const padTop = 6;
        const padBot = 9;
        const plotW = Math.max(1, W - padX * 2);
        const plotH = Math.max(1, H - padTop - padBot);
        const xOf = (i) => padX + (n > 1 ? (i / (n - 1)) * plotW : plotW * 0.5);
        const yOf = (v) => padTop + plotH * (1 - Math.max(0, Math.min(1, v / vmax)));

        // Baseline
        g.strokeStyle = colDim;
        g.globalAlpha = 0.25;
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(padX, padTop + plotH);
        g.lineTo(W - padX, padTop + plotH);
        g.stroke();
        g.globalAlpha = 1;

        // Scene cuts
        if (cutSet.size > 0) {
            g.strokeStyle = colDim;
            g.globalAlpha = 0.55;
            g.setLineDash([2, 2]);
            for (const c of cutSet) {
                const x = xOf(c);
                g.beginPath();
                g.moveTo(x, padTop);
                g.lineTo(x, padTop + plotH);
                g.stroke();
            }
            g.setLineDash([]);
            g.globalAlpha = 1;
        }

        // Lost frame danger bands
        if (lostSet.size > 0) {
            g.fillStyle = colDanger;
            g.globalAlpha = 0.35;
            const bw = Math.max(2, plotW / Math.max(1, n));
            for (const lf of lostSet) {
                g.fillRect(xOf(lf) - bw * 0.5, padTop, bw, plotH);
            }
            g.globalAlpha = 1;
        }

        // Helper to draw a possibly-gapped curve
        const drawCurve = (arr, color, dashed) => {
            g.strokeStyle = color;
            g.lineWidth = dashed ? 1.3 : 1.7;
            if (dashed) g.setLineDash([3, 2]);
            g.beginPath();
            let pen = false;
            for (let i = 0; i < n; i++) {
                const raw = arr[i];
                const v = raw === null || raw === undefined ? NaN : Number(raw);
                if (!Number.isFinite(v)) {
                    pen = false;
                    continue;
                }
                const x = xOf(i);
                const y = yOf(v);
                if (!pen) {
                    g.moveTo(x, y);
                    pen = true;
                } else {
                    g.lineTo(x, y);
                }
            }
            g.stroke();
            if (dashed) g.setLineDash([]);
        };

        drawCurve(plate, colAccent, false);
        drawCurve(mesh, colOk, true);

        // Sealed / estimated frame ticks along bottom
        if (sealSet.size > 0 || estSet.size > 0) {
            g.fillStyle = colWarn;
            for (const sf of sealSet) {
                g.fillRect(xOf(sf) - 1, H - 5, 2, 3);
            }
            for (const ef of estSet) {
                g.fillRect(xOf(ef) - 1, H - 6, 2, 4);
            }
        }

        // Playhead
        const px = xOf(curFrame);
        g.strokeStyle = colInk;
        g.globalAlpha = 0.85;
        g.lineWidth = 1.2;
        g.beginPath();
        g.moveTo(px, 2);
        g.lineTo(px, H - 2);
        g.stroke();
        g.globalAlpha = 1;
    }

    function schedulePaint() {
        if (!raf) raf = requestAnimationFrame(paint);
    }

    // Hook watched widgets non-destructively so card/widget changes update the face map live
    const origCbs = [];
    for (const wName of WATCHED_WIDGETS) {
        const w = widgetByName(node, wName);
        if (!w) continue;
        const prev = w.callback;
        origCbs.push([w, prev]);
        w.callback = function (...args) {
            const r = prev?.apply(this, args);
            schedulePaint();
            return r;
        };
    }

    let panelReserved = PANEL_MIN_H + 2 * PANEL_MARGIN;
    let lastSyncedCard = null;
    const panelWidget = mountPanel(node, "c2c_gnm_guide_panel", root, {
        minHeight: PANEL_MIN_H,
        margin: PANEL_MARGIN,
    });
    panelWidget.onPanelResize = () => schedulePaint();

    function syncPanelHeight(card) {
        if (window.LiteGraph?.vueNodesMode) return;
        if (!card || card === lastSyncedCard) return;
        if (!root.isConnected || (root.clientWidth || 0) < 200) return;
        const innerH = Math.ceil(inner.offsetHeight || 0);
        if (innerH <= 0) return;
        lastSyncedCard = card;
        const needed = Math.min(PANEL_MAX_H, Math.max(PANEL_MIN_H, innerH + 14)) + 2 * PANEL_MARGIN;
        if (needed !== panelReserved) {
            panelReserved = needed;
            panelWidget.computeSize = (w) => [w, panelReserved];
            if (panelWidget.options) panelWidget.options.getMinHeight = () => panelReserved;
        }
        if (node.size && node.size.length >= 2) {
            const minNodeH = node.computeSize?.()?.[1];
            if (Number.isFinite(minNodeH) && minNodeH > node.size[1]) {
                node.setSize?.([node.size[0], minNodeH]);
            }
        }
        node.setDirtyCanvas?.(true, true);
    }

    function clampBloatedHeight() {
        if (window.LiteGraph?.vueNodesMode) return;
        if (!node.size || node.size.length < 2) return;
        const minNodeH = node.computeSize?.()?.[1];
        if (Number.isFinite(minNodeH) && node.size[1] > minNodeH + 800) {
            delete node.__c2cSavedH;
            if (node.__c2cSavedHTimer) {
                clearTimeout(node.__c2cSavedHTimer);
                delete node.__c2cSavedHTimer;
            }
            node.setSize?.([node.size[0], minNodeH]);
            node.setDirtyCanvas?.(true, true);
        }
    }

    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        if (raf) {
            cancelAnimationFrame(raf);
            raf = 0;
        }
        for (const [w, prev] of origCbs) {
            try { w.callback = prev; } catch (_e) { /* ignore */ }
        }
        return origRemoved?.apply(this, args);
    };

    node.__c2cGnmPanel = { schedulePaint, setFrame, syncPanelHeight, clampBloatedHeight };
    schedulePaint();
}

export const extensionDef = {
    name: "C2C.GNMFaceGuide",
    beforeRegisterNodeDef(nodeType) {
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const r = origCreated?.apply(this, args);
            attachPanel(this);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const r = origConfigure?.apply(this, args);
            attachPanel(this);
            const tok = (this.__c2cGnmCfgTok = (this.__c2cGnmCfgTok || 0) + 1);
            this.__c2cGnmPanel?.clampBloatedHeight();
            queueMicrotask(() => {
                if (this.__c2cGnmCfgTok === tok) this.__c2cGnmPanel?.clampBloatedHeight();
            });
            if (typeof requestAnimationFrame === "function") {
                requestAnimationFrame(() => {
                    if (this.__c2cGnmCfgTok === tok) this.__c2cGnmPanel?.clampBloatedHeight();
                });
            }
            this.__c2cGnmPanel?.schedulePaint();
            return r;
        };

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message, ...rest) {
            const r = origExecuted?.apply(this, [message, ...rest]);
            const card = message?.c2c_gnm_guide?.[0];
            if (card && typeof card === "object") {
                this.__c2cGnmCard = card;
                attachPanel(this);
                this.__c2cGnmPanel?.schedulePaint();
            }
            return r;
        };
    },
};

export default extensionDef;
