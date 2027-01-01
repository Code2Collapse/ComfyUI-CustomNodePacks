/**
 * Shared C2C video player DOM — timeline, chips, preview stage.
 * Used by c2c_video_loader.js and c2c_save_video.js.
 */

import { ensureStyles } from "./theme.js";
import { emptyState, statusLine } from "./components.js";

export const STYLE_ID = "c2c-vloader-v4";
export const MARGIN = 2;
export const TIMELINE_H = 28;
export const INFO_H = 26;
export const GAP = 6;
export const PREVIEW_MIN_H = 140;
export const DEFAULT_ASPECT = 16 / 9;

export function ensureVloaderStyles() {
    ensureStyles();
    if (document.getElementById(STYLE_ID)) return;
    document.getElementById("c2c-vloader-v1")?.remove();
    document.getElementById("c2c-vloader-v2")?.remove();
    document.getElementById("c2c-vloader-v3")?.remove();
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.c2c-vloader { display: flex; flex-direction: column; gap: ${GAP}px; width: 100%; height: 100%; min-height: 0; box-sizing: border-box; }
.c2c-vloader > :not(.c2c-vloader__preview) { flex: none; }
.c2c-vloader__preview { position: relative; flex: 1 1 0; min-height: ${PREVIEW_MIN_H}px; width: 100%;
  display: flex; align-items: center; justify-content: center; background: var(--cu-sunken);
  border-radius: 6px; overflow: hidden; container-type: size; }
.c2c-vloader__preview .c2c-ui-stage__viewport { position: relative;
  width: min(100cqw, calc(100cqh * var(--c2c-aspect, 1.7778)));
  height: min(100cqh, calc(100cqw / var(--c2c-aspect, 1.7778)));
  max-height: none; background: var(--cu-sunken); border-radius: 6px; overflow: hidden; flex: none; }
.c2c-vloader__preview[data-c2c-zoomed="1"] .c2c-ui-stage__viewport { width: 100%; height: 100%; }
.c2c-vloader__preview--alpha .c2c-ui-stage__viewport {
  background-color: var(--cu-sunken);
  background-image:
    linear-gradient(45deg, var(--cu-raised) 25%, transparent 25%),
    linear-gradient(-45deg, var(--cu-raised) 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, var(--cu-raised) 75%),
    linear-gradient(-45deg, transparent 75%, var(--cu-raised) 75%);
  background-size: 16px 16px;
  background-position: 0 0, 0 8px, 8px -8px, -8px 0;
}
.c2c-vloader__video { position: absolute; inset: 0; width: 100%; height: 100%; display: block; object-fit: contain; background: var(--cu-ground); }
.c2c-vloader__preview--alpha .c2c-vloader__video,
.c2c-vloader__preview--alpha .c2c-ab__b { background: transparent !important; }
.c2c-vloader__video:not([src]) { display: none; }   /* empty: the message gets the whole viewport, not a sliver (L9.89) */
.c2c-vloader__loading { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px;
  background: var(--cu-sunken); padding: 12px; }
.c2c-vloader__loading::before { content: ""; width: 28px; height: 28px; border-radius: 50%;
  border: 2px solid var(--cu-edge); border-top-color: var(--cu-accent); animation: c2c-vloader-spin 0.8s linear infinite; }
.c2c-vloader__loading-text { font-size: 11px; color: var(--cu-ink-soft); text-align: center; }
.c2c-vloader__loading-bar { width: min(180px, 72%); height: 3px; border-radius: 2px; background: var(--cu-edge); overflow: hidden; }
.c2c-vloader__loading-fill { height: 100%; width: 0%; background: var(--cu-accent); transition: width 0.15s linear; }
.c2c-vloader__error { position: relative; margin: auto; background: color-mix(in srgb, var(--cu-warn) 10%, var(--cu-panel));
  border: 1px solid color-mix(in srgb, var(--cu-warn) 55%, var(--cu-edge-strong)); border-radius: 8px;
  padding: 12px 14px; max-width: calc(100% - 20px); display: flex; flex-direction: column; gap: 6px; align-items: flex-start;
  color: var(--cu-ink); box-sizing: border-box; }
.c2c-vloader__error-head { display: flex; align-items: center; gap: 6px; font-weight: 600; font-size: 12px; color: var(--cu-warn); }
.c2c-vloader__error-msg { font-size: 11px; color: var(--cu-ink-soft); overflow-wrap: anywhere; max-width: 100%; }
.c2c-vloader__error-btn { height: 26px; padding: 0 10px; border-radius: 5px; border: 1px solid var(--cu-edge-strong);
  background: var(--cu-raised); color: var(--cu-ink); font-size: 11px; font-weight: 600; cursor: pointer; }
.c2c-vloader__error-btn:hover { border-color: var(--cu-accent); }
@keyframes c2c-vloader-spin { to { transform: rotate(360deg); } }
.c2c-vloader [hidden] { display: none !important; }
.c2c-vloader__timeline { display: flex; flex-direction: column; gap: 4px; }
.c2c-vloader__timeline-track { position: relative; height: 10px; border-radius: 4px; background: var(--cu-edge); overflow: hidden; }
.c2c-vloader__timeline-sel { position: absolute; top: 0; bottom: 0; background: var(--cu-accent); border-radius: 3px; opacity: 0.85; }
.c2c-vloader__timeline-ticks { position: absolute; top: 0; bottom: 0; pointer-events: none; opacity: 0.55;
  background-image: linear-gradient(90deg, var(--cu-ground) 0 1px, transparent 1px); background-repeat: repeat-x; }
.c2c-vloader__timeline-labels { display: flex; justify-content: space-between; font-size: 11px; color: var(--cu-ink-soft); }
.c2c-vloader__info { display: flex; flex-wrap: wrap; gap: 4px; }
.c2c-vloader__chip { font-size: 11px; line-height: 1.3; padding: 2px 6px; border-radius: 4px;
  background: var(--cu-raised); border: 1px solid var(--cu-edge-strong); color: var(--cu-ink-soft); white-space: nowrap; }
.c2c-vloader__chip--hdr { border-color: color-mix(in srgb, var(--cu-warn) 55%, transparent); background: color-mix(in srgb, var(--cu-warn) 14%, transparent); color: var(--cu-warn); font-weight: 600; }
.c2c-vloader__summary { display: flex; flex-direction: column; gap: 4px; }
.c2c-vloader__summary-lines { font-size: 11px; line-height: 14px; color: var(--cu-ink-soft);
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.c2c-vloader__summary-chips { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.c2c-vloader__hint { display: inline-flex; align-items: center; gap: 4px; }
.c2c-vloader__hint-reset { border: 0; background: none; color: var(--cu-ink); cursor: pointer; padding: 0 2px;
  font-size: 11px; line-height: 1; }
.c2c-vloader__hint-reset:disabled { color: var(--cu-ink-soft); opacity: 0.45; cursor: default; }
.c2c-vloader__reset-all { margin-left: auto; }
`;
    document.head.appendChild(style);
}

export function fmtNum(n) {
    return Number(n).toLocaleString("en-US");
}

export const PREVIEW_MAX_H = 520;
export const REST_MAX_H = 420;
export const RESERVED_MAX_H = 960;

export function previewHeight(width, aspect, hasPreview) {
    if (!hasPreview) return 0;
    const safeW = Math.max(120, Math.min(1200, Number(width) || 340));
    const safeAspect = Math.max(0.45, Math.min(4.0, Number(aspect) || DEFAULT_ASPECT));
    return Math.min(PREVIEW_MAX_H, Math.max(PREVIEW_MIN_H, Math.round(safeW / safeAspect)));
}

export function restHeight(ui) {
    let h = 0;
    let n = 0;
    for (const el of [ui.sourceBar, ui.timeline, ui.info, ui.summary, ui.status?.el]) {   // sourceBar: L9.89
        if (!el || el.offsetParent === null) continue;
        // Guard against flex-stretched containers feeding huge heights back into computeSize()
        const eh = Math.min(260, el.offsetHeight || 0);
        h += eh;
        n += 1;
    }
    return Math.min(REST_MAX_H, n ? h + GAP * (n - 1) : TIMELINE_H + INFO_H + GAP);
}

export function minPanelHeight(hasPreview, ui) {
    let h = restHeight(ui);
    if (hasPreview) h += PREVIEW_MIN_H + GAP;
    return Math.min(RESERVED_MAX_H, h + 2 * MARGIN);
}

export function reservedHeight(width, hasPreview, aspect, ui) {
    let h = restHeight(ui);
    if (hasPreview) h += previewHeight(Math.max(1, width - 2 * MARGIN), aspect, true) + GAP;
    return Math.min(RESERVED_MAX_H, h + 2 * MARGIN);
}

export function buildDom(cfg) {
    ensureVloaderStyles();
    const root = document.createElement("div");
    root.className = "c2c-ui c2c-vloader";
    root.style.setProperty("--c2c-aspect", String(DEFAULT_ASPECT));

    let previewWrap = null;
    let viewport = null;
    let video = null;
    let loadingEl = null;

    if (cfg.hasPreview) {
        previewWrap = document.createElement("div");
        previewWrap.className = "c2c-vloader__preview c2c-ui-stage";
        viewport = document.createElement("div");
        viewport.className = "c2c-ui-stage__viewport";
        loadingEl = document.createElement("div");
        loadingEl.className = "c2c-vloader__loading";
        loadingEl.hidden = true;
        video = document.createElement("video");
        video.className = "c2c-vloader__video";
        video.muted = true;
        video.loop = true;
        video.playsInline = true;
        video.autoplay = true;
        viewport.appendChild(video);
        viewport.appendChild(loadingEl);
        previewWrap.appendChild(viewport);
        root.appendChild(previewWrap);
    }

    const timeline = document.createElement("div");
    timeline.className = "c2c-vloader__timeline";
    const track = document.createElement("div");
    track.className = "c2c-vloader__timeline-track";
    const sel = document.createElement("div");
    sel.className = "c2c-vloader__timeline-sel";
    const ticks = document.createElement("div");
    ticks.className = "c2c-vloader__timeline-ticks";
    track.appendChild(sel);
    track.appendChild(ticks);
    const labels = document.createElement("div");
    labels.className = "c2c-vloader__timeline-labels";
    const labelLeft = document.createElement("span");
    const labelRight = document.createElement("span");
    labels.appendChild(labelLeft);
    labels.appendChild(labelRight);
    timeline.appendChild(track);
    timeline.appendChild(labels);
    root.appendChild(timeline);

    const info = document.createElement("div");
    info.className = "c2c-vloader__info";
    root.appendChild(info);

    const status = statusLine();
    root.appendChild(status.el);

    return {
        root,
        previewWrap,
        viewport,
        video,
        loadingEl,
        timeline,
        track,
        sel,
        ticks,
        labelLeft,
        labelRight,
        info,
        status,
    };
}

export function setEmpty(ui, cfg) {
    if (!ui.viewport) return;
    ui.video?.pause();
    if (ui.video) ui.video.removeAttribute("src");
    ui.viewport.querySelector(".c2c-ui-empty")?.remove();
    ui.viewport.querySelector(".c2c-vloader__error")?.remove();
    ui.viewport.insertBefore(
        emptyState({ title: cfg.emptyTitle, hint: cfg.emptyHint }),
        ui.loadingEl,
    );
    ui.loadingEl.hidden = true;
}

export function setLoading(ui, on, aspect) {
    if (!ui.viewport) return;
    ui.root?.style.setProperty("--c2c-aspect", String(aspect || DEFAULT_ASPECT));
    ui.loadingEl.hidden = !on;
    if (on) {
        ui.viewport.querySelector(".c2c-ui-empty")?.remove();
        ui.viewport.querySelector(".c2c-vloader__error")?.remove();
    } else {
        setLoadingProgress(ui, null, "");
    }
}

export function setLoadingProgress(ui, progress, label = "") {
    if (!ui?.loadingEl) return;
    let txt = ui.loadingEl.querySelector(".c2c-vloader__loading-text");
    let bar = ui.loadingEl.querySelector(".c2c-vloader__loading-bar");
    let fill = bar?.querySelector(".c2c-vloader__loading-fill");
    if (!label && typeof progress !== "number") {
        if (txt) txt.hidden = true;
        if (bar) bar.hidden = true;
        return;
    }
    if (!txt) {
        txt = document.createElement("div");
        txt.className = "c2c-vloader__loading-text";
        ui.loadingEl.appendChild(txt);
    }
    txt.textContent = label || "";
    txt.hidden = !label;
    if (typeof progress === "number" && Number.isFinite(progress)) {
        if (!bar) {
            bar = document.createElement("div");
            bar.className = "c2c-vloader__loading-bar";
            fill = document.createElement("div");
            fill.className = "c2c-vloader__loading-fill";
            bar.appendChild(fill);
            ui.loadingEl.appendChild(bar);
        }
        bar.hidden = false;
        fill.style.width = `${Math.max(0, Math.min(100, Math.round(progress * 100)))}%`;
    } else if (bar) {
        bar.hidden = true;
    }
}

export function setError(ui, { title = "File missing", message = "", tooltip = "", actionLabel = "Choose file", onAction = null } = {}) {
    if (!ui?.viewport) return;
    ui.video?.pause();
    if (ui.video) ui.video.removeAttribute("src");
    if (ui.loadingEl) ui.loadingEl.hidden = true;
    ui.viewport.querySelector(".c2c-ui-empty")?.remove();
    ui.viewport.querySelector(".c2c-vloader__error")?.remove();

    const card = document.createElement("div");
    card.className = "c2c-vloader__error";
    if (tooltip) card.title = tooltip;

    const head = document.createElement("div");
    head.className = "c2c-vloader__error-head";
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 16 16");
    svg.setAttribute("width", "16");
    svg.setAttribute("height", "16");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.5");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const tri = document.createElementNS("http://www.w3.org/2000/svg", "path");
    tri.setAttribute("d", "M8 2.2 14.2 13.2H1.8Z");
    const stem = document.createElementNS("http://www.w3.org/2000/svg", "path");
    stem.setAttribute("d", "M8 6.2v3.3");
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", "8");
    dot.setAttribute("cy", "11.4");
    dot.setAttribute("r", "0.6");
    dot.setAttribute("fill", "currentColor");
    svg.append(tri, stem, dot);
    const titleEl = document.createElement("span");
    titleEl.textContent = title;
    head.append(svg, titleEl);
    card.appendChild(head);

    if (message) {
        const msgEl = document.createElement("div");
        msgEl.className = "c2c-vloader__error-msg";
        msgEl.textContent = message;
        if (tooltip) msgEl.title = tooltip;
        card.appendChild(msgEl);
    }

    if (actionLabel && typeof onAction === "function") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "c2c-vloader__error-btn";
        btn.textContent = actionLabel;
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            onAction(e);
        });
        card.appendChild(btn);
    }

    ui.viewport.insertBefore(card, ui.loadingEl || null);
}

/** L9.404: show an 8px checkerboard behind alpha-carrying video/image previews (VP9 WebM / RGBA). */
export function setAlphaChecker(ui, on) {
    if (!ui?.previewWrap) return;
    ui.previewWrap.classList.toggle("c2c-vloader__preview--alpha", Boolean(on));
}

export function renderChips(infoEl, data) {
    infoEl.innerHTML = "";
    const sel = data.selection || {};
    const chips = [];
    if (sel.count != null) {
        const dur = sel.count && sel.fps ? (sel.count / sel.fps).toFixed(1) : "0";
        chips.push(`${fmtNum(sel.count)} f · ${Number(sel.fps || 0).toFixed(2)} fps · ${dur} s`);
    } else if (data.frames != null) {
        const dur = data.frames && data.fps ? (data.frames / data.fps).toFixed(1) : "0";
        chips.push(`${fmtNum(data.frames)} f · ${Number(data.fps || 0).toFixed(2)} fps · ${dur} s`);
    }
    if (data.width && data.height) chips.push(`${data.width}×${data.height}`);
    const codec = (data.codec || data.format || "") ? String(data.codec || data.format).toUpperCase() : "";
    const colour = data.colour || {};
    const MATRIX = { bt709: "BT.709", bt601: "BT.601", bt2020: "BT.2020", smpte240m: "SMPTE 240M", fcc: "FCC" };
    const RANGE = { tv: "limited", pc: "full" };
    const TRANSFER = { linear: "linear", srgb: "sRGB", pq: "PQ", hlg: "HLG", log: "log" };
    const colourName = data.colorspace
        || (colour.matrix && colour.matrix !== "rgb"
            ? [MATRIX[colour.matrix] || colour.matrix, RANGE[colour.range] || colour.range].filter(Boolean).join(" ")
            : (TRANSFER[colour.transfer] || colour.transfer || ""));
    const colourBits = [codec, data.bit_depth ? `${data.bit_depth}-bit` : "", colourName]
        .filter(Boolean).join(" · ");
    if (colourBits) chips.push(colourBits);
    if (data.audio) chips.push(`audio ${data.audio.sample_rate} Hz`);
    if (data.rotation) chips.push(`${data.rotation}°`);
    // L9.404: VP9 WebM proxy carries real alpha over the checkerboard when FFmpeg supports it
    if (data.has_alpha || data.alpha) {
        chips.push(["alpha", "This clip has an alpha channel (previewed over checkerboard when VP9 WebM alpha is "
            + "available). The mask output follows ComfyUI's LoadImage convention (1 - alpha)."]);
    }
    // L9.600: HDR / 32f over-range peak badge (reads hdr_peak, peak, or Save Video sanity.peak)
    const hdrPeak = Number(data.hdr_peak ?? data.peak ?? data.sanity?.peak);
    if (Number.isFinite(hdrPeak) && hdrPeak > 1.001) {
        const stops = Math.log2(hdrPeak);
        chips.push([
            `HDR ${hdrPeak.toFixed(2)} (+${stops.toFixed(1)} EV)`,
            `Over-range linear float peak (${hdrPeak.toFixed(4)} > 1.0, +${stops.toFixed(2)} stops headroom).`,
            "c2c-vloader__chip--hdr",
        ]);
    }
    for (const item of chips) {
        const [text, title, extraClass] = Array.isArray(item) ? item : [item, "", ""];
        const chip = document.createElement("span");
        chip.className = extraClass ? `c2c-vloader__chip ${extraClass}` : "c2c-vloader__chip";
        chip.textContent = text;
        if (title) chip.title = title;
        infoEl.appendChild(chip);
    }
}

export function renderTimeline(ui, data) {
    const srcCount = data.frame_count || data.frames || data.selection?.source_frame_count || 1;
    const sel = data.selection || {};
    const first = sel.first_source ?? 0;
    const last = sel.last_source ?? (data.frames ? data.frames - 1 : 0);
    const span = Math.max(1, last - first + 1);
    const leftPct = (first / Math.max(1, srcCount - 1)) * 100;
    const widthPct = (span / Math.max(1, srcCount)) * 100;
    const left = `${Math.min(100, leftPct)}%`;
    const width = `${Math.max(0.5, Math.min(100 - leftPct, widthPct))}%`;
    ui.sel.style.left = left;
    ui.sel.style.width = width;
    const tickCount = sel.count ?? data.frames;
    const showTicks = tickCount != null && tickCount > 1 && tickCount <= 200;
    ui.ticks.style.display = showTicks ? "block" : "none";
    if (showTicks) {
        ui.ticks.style.left = left;
        ui.ticks.style.width = width;
        ui.ticks.style.backgroundSize = `calc(100% / ${tickCount}) 100%`;
    }
    ui.labelLeft.textContent = `frame ${fmtNum(first)}`;
    ui.labelRight.textContent = `of ${fmtNum(srcCount)}`;
}

/** Playback scrub timeline (full span, click-to-seek). */
export function renderPlaybackTimeline(ui, data, video) {
    const frames = data.frames || 1;
    const fps = data.fps || 24;
    ui.sel.style.left = "0%";
    ui.sel.style.width = "100%";
    const showTicks = frames > 1 && frames <= 200;
    ui.ticks.style.display = showTicks ? "block" : "none";
    if (showTicks) {
        ui.ticks.style.left = "0%";
        ui.ticks.style.width = "100%";
        ui.ticks.style.backgroundSize = `calc(100% / ${frames}) 100%`;
    }
    const updateLabels = () => {
        const t = video?.currentTime || 0;
        const idx = Math.min(frames, Math.max(1, Math.floor(t * fps) + 1));
        ui.labelLeft.textContent = `frame ${fmtNum(idx)}`;
        ui.labelRight.textContent = `of ${fmtNum(frames)}`;
        const pct = data.frames > 1 ? (idx - 1) / (frames - 1) : 0;
        ui.sel.style.left = "0%";
        ui.sel.style.width = `${Math.max(0.5, pct * 100)}%`;
    };
    updateLabels();
    return updateLabels;
}

export function attachPauseObservers(node, video) {
    if (!video) return () => {};
    const pause = () => { try { video.pause(); } catch (_e) { /* ignore */ } };
    const io = new IntersectionObserver((entries) => {
        if (!entries.some((e) => e.isIntersecting)) pause();
    }, { threshold: 0.05 });
    io.observe(video);
    const onVis = () => { if (document.hidden) pause(); };
    document.addEventListener("visibilitychange", onVis);
    const origCollapse = node.collapse;
    node.collapse = function (...args) {
        const r = origCollapse?.apply(this, args);
        if (this.flags?.collapsed) pause();
        return r;
    };
    return () => {
        io.disconnect();
        document.removeEventListener("visibilitychange", onVis);
        node.collapse = origCollapse;
        pause();
        video.removeAttribute("src");
        try { video.load(); } catch (_e) { /* ignore */ }
    };
}
