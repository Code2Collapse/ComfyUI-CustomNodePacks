/**
 * C2C video loader nodes — probe info strip, H.264 preview, and a real player (L2.50): transport, a scrubber over the
 * whole clip, and in / out handles that write the node's frame selection (c2c_video_player.js).
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { installResizeFloor } from "./c2c_ui/index.js";
import { setHidden, vueFitNodeHeight, vueNodesActive } from "./_widget_visibility.js";
import { relayoutNode } from "./_c2c_node_layout.js";
import {
    MARGIN,
    DEFAULT_ASPECT,
    PREVIEW_MIN_H,
    buildDom,
    setEmpty,
    setLoading,
    setLoadingProgress,
    setError,
    setAlphaChecker,
    renderChips,
    renderTimeline,
    attachPauseObservers,
    minPanelHeight,
    previewHeight,
} from "./c2c_video_player_ui.js";
import {
    attachPlayer, holdPlayerWidth, playerButton, selectionFromWidgets, widgetsFromSelection,
} from "./c2c_video_player.js";
import { attachCrop } from "./c2c_video_crop.js";
import { buildSourceBar, renderSource } from "./lazy/c2c_loader_source.mjs";
import { afterRender, rebindNode, tagDomWidget } from "./_vue_dom_rebind.js";
import {
    RESETTABLE, SETTINGS, capEdit, capStep, describe, hints, rateNote, sizeEdit, snapCap, FORMAT_GRID,
} from "./_c2c_loader_hints.js";

/** L7.116: a "PAR 2" chip for a non-square pixel aspect ([num, den]); the preview is drawn at the display aspect. */
function addParChip(infoEl, pa, displayAspect) {
    if (!infoEl || !Array.isArray(pa) || !pa[1] || pa[0] === pa[1]) return;
    const chip = document.createElement("span");
    chip.className = "c2c-vloader__chip";
    chip.textContent = `PAR ${Number((pa[0] / pa[1]).toFixed(4))}`;
    chip.title = `Pixel aspect ${pa[0]}:${pa[1]} - the preview shows the picture at its display aspect`
        + (displayAspect ? ` (${Number(displayAspect).toFixed(3)}:1)` : "")
        + ". Load Video (C2C) par_mode to_square resamples it to square pixels; Save Video (C2C) pixel_aspect "
        + "writes it back into the file.";
    infoEl.appendChild(chip);
}

const DEBOUNCE_MS = 350;
// L2.53 inputs (owner A14). They change what loads, so they refresh the probe; the preview (the whole clip) ignores
// them - kept out of its URL so moving the crop or a size never reloads the preview.
const LOAD_ONLY_WIDGETS = [
    "custom_width", "custom_height", "seconds_cap", "resolution", "divisible_by", "decoder", "audio_when_missing",
    "crop_x", "crop_y", "crop_w", "crop_h",
    "par_mode",                 // L7.116: the run's size; the preview is always drawn at the display aspect
];
// L9.52: the handle settings go with the probe, so the node says what a run will add BEFORE it runs
const HANDLE_WIDGETS = [
    "handles", "handle_frames", "handle_target", "handle_side", "handle_grid", "handle_custom_step",
    "handle_custom_plus", "extra_handles",          // L9.56: whole model steps on top, shown in the details line
];
// L9.62: the colour settings go with the probe, so the node says what colour management will do BEFORE a run
const COLOUR_WIDGETS = ["colorspace_in", "working_space"];
// L9.89 (owner A21): the unified loader - where the source is, what it is, which frames and layer. They change the
// clip itself, so the preview follows them too (frame_offset only renumbers frame_map: not sent)
const UNIFIED_WIDGETS = ["location", "path", "source_mode", "sequence_fps", "frame_range", "reverse",
                         "missing_frames", "edge_policy", "exr_layer", "exr_window", "exr_alpha"];

const LOADERS = {
    LoadVideoC2C: {
        // Our server-side preview, not core's: core's upload preview plays the ORIGINAL file in the browser, and
        // Chrome cannot decode ProRes, DNxHR, HEVC 10-bit or FFV1/MKV - those showed no preview at all (L2.27,
        // measured; the server transcodes each in under a second). Core's own preview widget is hidden.
        hasPreview: true,
        hideCorePreview: true,
        mode: "upload",
        settingsUx: true,          // L2.53: grey real values, reset arrows, reset all, details (our nodes only)
        sourceBar: true,           // L9.89: upload files / a folder / drop, source chips, EXR layers
        emptyTitle: "Load Video (C2C)",
        emptyHint: "Choose or upload a video, an image, an EXR or a sequence - or type a server path.",
    },
    // OmniScale's loader (ComfyUI-OmniScale) uses core's upload preview too, with the same blind spot for pro
    // formats (owner A9: "Load Video (C2C) and OmniScale Load Video"). With CustomNodePacks installed it gets our
    // transcoded preview; without it, core's stays. Nothing is imported across packs.
    OmniScaleLoadVideo: {
        hasPreview: true,
        hideCorePreview: true,
        mode: "upload",
        emptyTitle: "OmniScale Load Video",
        emptyHint: "Choose a video from the input folder.",
    },
    // Load Video Path (C2C) was merged into Load Video (C2C) as its server path mode (L9.89, D0.34)
    LoadImagesPathC2C: {
        hasPreview: true,
        mode: "images",
        emptyTitle: "Load Images Path (C2C)",
        emptyHint: "Paste a directory of sequential images.",
    },
};

const VIDEO_WIDGETS = [
    "force_rate", "skip_first_frames", "select_every_nth",
    "frame_load_cap", "format", "sequence_fps",
];
const IMAGE_WIDGETS = ["image_load_cap", "skip_first_images", "select_every_nth"];
const PATH_WIDGETS = ["video", "directory"];
const PREVIEW_FRAME_LIMIT = 2000;   // the preview route's cap; longer clips preview every k-th frame
const CROP_WIDGETS = ["crop_x", "crop_y", "crop_w", "crop_h"];   // fractions of the frame, set by the crop tool

function readCrop(node) {
    const [x, y, w, h] = CROP_WIDGETS.map((n) => Number(widgetValue(node, n)));
    return { x: Number.isFinite(x) ? x : 0, y: Number.isFinite(y) ? y : 0,
             w: Number.isFinite(w) ? w : 1, h: Number.isFinite(h) ? h : 1 };
}

/** The selection widgets of a loader: image folders use their own names. */
function selectionNames(cfg) {
    return cfg.mode === "images"
        ? { skip: "skip_first_images", cap: "image_load_cap", nth: "select_every_nth" }
        : { skip: "skip_first_frames", cap: "frame_load_cap", nth: "select_every_nth" };
}

/** The same request with no selection: the whole clip (after force_rate), optionally sampled every ``k`` frames. */
function domainParams(params, cfg, k = 1, maxFrames = null) {
    const d = new URLSearchParams(params.toString());
    const n = selectionNames(cfg);
    d.set(n.skip, "0");
    d.set(n.cap, "0");
    d.set(n.nth, String(Math.max(1, k)));
    for (const name of [...LOAD_ONLY_WIDGETS, ...HANDLE_WIDGETS, ...COLOUR_WIDGETS]) d.delete(name);   // the whole clip
    d.delete("reverse");                        // the scrubber shows the clip in its own order
    if (maxFrames) d.set("max_frames", String(maxFrames));
    return d;
}

function setWidget(node, name, value) {
    const w = node.widgets?.find((x) => x.name === name);
    if (!w || w.value === value) return;
    w.value = value;
    try { w.callback?.(value, app.canvas, node); } catch (_e) { /* a downstream hook's error is not ours */ }
}

function widgetValue(node, name) {
    const w = node.widgets?.find((x) => x.name === name);
    return w != null ? w.value : undefined;
}

function collectParams(node, cfg) {
    const p = new URLSearchParams();
    if (cfg.mode === "upload" && widgetValue(node, "location") === "server path") {
        const path = widgetValue(node, "path");         // L9.89: the merged Load Video Path mode
        if (!path || !String(path).trim()) return null;
        p.set("path", String(path).trim());
    } else if (cfg.mode === "upload") {
        const video = widgetValue(node, "video");
        if (!video) return null;
        p.set("filename", String(video));
        p.set("type", "input");
    } else if (cfg.mode === "images") {
        const dir = widgetValue(node, "directory");
        if (!dir || !String(dir).trim()) return null;
        p.set("directory", String(dir).trim());
        p.set("skip_first_images", String(widgetValue(node, "skip_first_images") ?? 0));
        p.set("image_load_cap", String(widgetValue(node, "image_load_cap") ?? 0));
        p.set("select_every_nth", String(widgetValue(node, "select_every_nth") ?? 1));
    } else {
        const path = widgetValue(node, "video");
        if (!path || !String(path).trim()) return null;
        p.set("path", String(path).trim());
        p.set("force_rate", String(widgetValue(node, "force_rate") ?? 0));
        p.set("skip_first_frames", String(widgetValue(node, "skip_first_frames") ?? 0));
        p.set("select_every_nth", String(widgetValue(node, "select_every_nth") ?? 1));
        p.set("frame_load_cap", String(widgetValue(node, "frame_load_cap") ?? 0));
        p.set("format", String(widgetValue(node, "format") ?? "None"));
        const sf = widgetValue(node, "sequence_fps");
        if (sf != null) p.set("sequence_fps", String(sf));
    }
    if (cfg.mode === "upload") {
        p.set("force_rate", String(widgetValue(node, "force_rate") ?? 0));
        p.set("skip_first_frames", String(widgetValue(node, "skip_first_frames") ?? 0));
        p.set("select_every_nth", String(widgetValue(node, "select_every_nth") ?? 1));
        p.set("frame_load_cap", String(widgetValue(node, "frame_load_cap") ?? 0));
        p.set("format", String(widgetValue(node, "format") ?? "None"));
    }
    if (cfg.mode !== "images") {
        // L2.53: everything else a run uses, so the probe answers with exactly what will load
        for (const name of [...LOAD_ONLY_WIDGETS, ...HANDLE_WIDGETS, ...COLOUR_WIDGETS, ...UNIFIED_WIDGETS]) {
            const v = widgetValue(node, name);
            if (v !== undefined && v !== null && name !== "path") p.set(name, String(v));
        }
    }
    return p;
}

function mountLoaderWidget(node, cfg) {
    const ui = buildDom(cfg);
    let aspect = DEFAULT_ASPECT;
    let abortCtrl = null;
    let debounceTimer = null;
    let cleanupVideo = () => {};
    let domain = { frames: 1, fps: 24 };
    let previewSrc = "";
    let lastPreviewBaseParams = null;
    let lastStripKey = "";
    let previewStatusTimer = 0;
    let loadedPreviewW = 0;
    let didInitialGrow = false;
    let ux = null;

    const stopPreviewStatus = () => {
        if (previewStatusTimer) {
            clearTimeout(previewStatusTimer);
            previewStatusTimer = 0;
        }
    };
    const chooseFile = () => {
        const inp = ui.sourceBar?.querySelector?.('input[data-c2c-upload="files"]');
        if (inp) {
            inp.value = "";
            inp.click();
            return;
        }
        const w = node.widgets?.find((x) => x.name === "video" || x.name === "path" || x.name === "directory");
        if (w?.inputEl?.focus) w.inputEl.focus();
    };

    // The player replaces the static selection bar: it shows the whole clip, the playhead and the selection, and its
    // handles write the selection widgets (skip / cap), which then refresh the probe through their callbacks.
    let player = null;
    if (cfg.hasPreview && ui.video) {
        ui.track.hidden = true;
        ui.labelLeft.parentElement.hidden = true;
        player = attachPlayer(ui.timeline, ui.video, {
            fullscreenTarget: ui.root,
            viewportEl: ui.viewport,
            previewWrap: ui.previewWrap,
            onLayoutChange: () => fitNode(),
            onSelect: (inF, outF) => {
                const n = selectionNames(cfg);
                const nth = Number(widgetValue(node, n.nth) ?? 1) || 1;
                const { skip, cap } = widgetsFromSelection(inF, outF, nth, domain.frames);
                // the handles set frames: a seconds cap would cut them short, so it goes back to "follow"
                const sec = node.widgets?.find((x) => x.name === "seconds_cap");
                if (sec && Number(sec.value) > 0) { sec.value = 0; scheduleRefresh(); }
                setWidget(node, n.skip, skip);
                setWidget(node, n.cap, cap);
                node.setDirtyCanvas?.(true, true);
            },
        });
    }

    // L9.89: the source bar (upload files / a folder / drop, overwrite, refresh) sits above the preview
    let sourceCtx = null;
    if (cfg.sourceBar) {
        sourceCtx = { node, ui, setWidget, widgetValue, refresh: () => { previewSrc = ""; scheduleRefresh(); },
                      fit: () => fitNode(),
                      // L9.92: the still / contact-sheet image of exactly what this node loads
                      stillUrl: (extra) => {
                          const p = collectParams(node, cfg);
                          return p ? api.apiURL("/c2c/media/still?" + p.toString() + extra) : "";
                      } };
        const bar = buildSourceBar(sourceCtx);
        ui.sourceBar = bar.el;
        ui.root.insertBefore(bar.el, ui.root.firstChild);
    }

    // Crop tool (Load Video): drawn over the preview, writes the four crop widgets. A28: they sit in the node's "Crop"
    // section (js/_c2c_node_layout.js, the node's one visibility owner) for typing exact fractions.
    let crop = null;
    if (player && ui.viewport && node.widgets?.some((w) => w.name === "crop_x")) {
        crop = attachCrop(ui.viewport, ui.timeline, {
            makeButton: playerButton,
            onCommit: (r) => {
                const round = (v) => Math.round(v * 10000) / 10000;
                setWidget(node, "crop_x", round(r.x));
                setWidget(node, "crop_y", round(r.y));
                setWidget(node, "crop_w", round(r.w));
                setWidget(node, "crop_h", round(r.h));
                crop?.setRect(readCrop(node));          // show exactly what is stored
                node.setDirtyCanvas?.(true, true);
                fitNode();
            },
        });
        ui.timeline.addEventListener("click", (e) => {
            if (e.target?.closest?.(".c2c-vcrop__bar")) player?.resetZoom?.();
        }, true);
    }

    const refresh = async () => {
        if (abortCtrl) abortCtrl.abort();
        abortCtrl = new AbortController();
        stopPreviewStatus();
        const params = collectParams(node, cfg);
        if (!params) {
            setEmpty(ui, cfg);
            ui.status.setText("", "default");
            if (cfg.hasPreview) ui.video?.removeAttribute("src");
            previewSrc = "";
            loadedPreviewW = 0;
            lastPreviewBaseParams = null;
            lastStripKey = "";
            player?.setDisabled?.(false);
            player?.setMediaSources?.({ filmstripUrl: null, waveformUrl: null });
            ui.timeline?.querySelectorAll?.(".c2c-vcrop__bar")?.forEach((el) => { el.hidden = false; });
            return;
        }

        setLoading(ui, cfg.hasPreview, aspect);
        ui.status.setText("Loading preview…", "default");
        if (cfg.hideCorePreview) hideCorePreview(node);

        try {
            const probeUrl = api.apiURL("/c2c/video/probe?" + params.toString());
            const probeResp = await fetch(probeUrl, { signal: abortCtrl.signal });
            const probeJson = await probeResp.json();
            if (!probeResp.ok) {
                throw new Error(probeJson.error || "Could not read video information.");
            }

            // L7.116: the display aspect (pixel aspect applied) - the preview itself is encoded PAR-correct
            aspect = (probeJson.width && probeJson.height)
                ? (probeJson.display_aspect || probeJson.width / probeJson.height)
                : DEFAULT_ASPECT;
            ui.root.style.setProperty("--c2c-aspect", String(aspect));      // drives container-query & fullscreen sizing

            renderTimeline(ui, probeJson);
            setAlphaChecker(ui, Boolean(probeJson?.has_alpha || probeJson?.alpha));
            renderChips(ui.info, probeJson);
            addParChip(ui.info, probeJson.pixel_aspect, probeJson.display_aspect);      // L7.116
            const exrWarns = [
                ...(Array.isArray(probeJson?.exr?.warnings) ? probeJson.exr.warnings : []),
                ...(probeJson?.exr?.error ? [String(probeJson.exr.error)] : []),
            ].filter(Boolean);
            let exrNote = ui.info?.parentElement?.querySelector(".c2c-vloader__exr-warn");
            if (exrWarns.length && ui.info?.parentElement) {
                if (!exrNote) {
                    exrNote = document.createElement("div");
                    exrNote.className = "c2c-vloader__exr-warn";
                    exrNote.style.cssText = "font-size:11px;line-height:1.3;color:var(--cu-warn);padding:2px 4px;word-break:break-word;";
                    ui.info.parentElement.insertBefore(exrNote, ui.info.nextSibling);
                }
                exrNote.textContent = exrWarns.join(" · ");
                exrNote.hidden = false;
            } else if (exrNote) {
                exrNote.hidden = true;
            }
            ux?.update(probeJson);
            if (crop) {
                crop.setFrameSize(probeJson.width || 0, probeJson.height || 0);
                crop.setRect(readCrop(node));
            }
            ui.status.setText("", "default");
            // L9.89: after the reset above, so its warnings and an upload's result stay on the status line
            if (sourceCtx) renderSource(ui, probeJson.media, sourceCtx);

            if (cfg.hasPreview && ui.video && player) {
                player.setDisabled?.(false);
                ui.timeline?.querySelectorAll?.(".c2c-vcrop__bar")?.forEach((el) => { el.hidden = false; });
                // whole clip (after force_rate) for the scrubber; the exact count of this selection from the probe
                const dParams = domainParams(params, cfg);
                const dResp = await fetch(api.apiURL("/c2c/video/probe?" + dParams.toString()), { signal: abortCtrl.signal });
                const dJson = await dResp.json();
                if (!dResp.ok) throw new Error(dJson.error || "Could not read video information.");
                const frames = Math.max(1, dJson.selection?.count ?? dJson.frame_count ?? 1);
                const fps = dJson.selection?.fps || dJson.fps || 24;
                domain = { frames, fps };
                const k = Math.max(1, Math.ceil(frames / PREVIEW_FRAME_LIMIT));
                const pFrames = Math.ceil(frames / k);
                const pParams = domainParams(params, cfg, k, Math.min(PREVIEW_FRAME_LIMIT, pFrames));
                let pFps = fps / k;
                if (k > 1) {
                    const pResp = await fetch(api.apiURL("/c2c/video/probe?" + pParams.toString()), { signal: abortCtrl.signal });
                    const pJson = await pResp.json();
                    if (pResp.ok && pJson.selection?.fps) pFps = pJson.selection.fps;
                }
                player.setDomain({ frames, fps, step: k, previewFrames: pFrames, previewFps: pFps });
                const n = selectionNames(cfg);
                const nth = Number(widgetValue(node, n.nth) ?? 1) || 1;
                const selW = selectionFromWidgets(Number(widgetValue(node, n.skip) ?? 0), Number(widgetValue(node, n.cap) ?? 0),
                                                  nth, frames);
                const count = probeJson.selection?.count ?? selW.count;
                player.setSelection({ in: selW.in, out: selW.in + Math.max(0, count - 1) * nth, count, nth });

                player.setAudioInfo?.({
                    hasAudio: Boolean(probeJson.audio),
                    duration: Number(probeJson.duration) || 0,
                    sampleRate: probeJson.audio?.sample_rate || 0,
                    channels: probeJson.audio?.channels || 0,
                });
                const stripKey = dParams.toString();
                if (stripKey !== lastStripKey) {
                    lastStripKey = stripKey;
                    player.setMediaSources?.({
                        filmstripUrl: api.apiURL("/c2c/media/filmstrip?" + stripKey + "&count=24&h=48"),
                        waveformUrl: probeJson.audio ? api.apiURL("/c2c/media/waveform?" + stripKey + "&points=400") : null,
                    });
                }
                // L9.415: request preview width matched to stage width × DPR (bucketed to 64px so tiny drags don't re-encode)
                const wantPreviewW = () => {
                    const cssW = Math.max(Number(ui.previewWrap?.clientWidth) || 0, Number(node.size?.[0]) || 360);
                    const rawW = Math.round(cssW * Math.min(2, window.devicePixelRatio || 1));
                    return Math.max(256, Math.min(1920, Math.ceil(rawW / 64) * 64));
                };
                const targetW = Math.max(loadedPreviewW || 0, wantPreviewW());
                lastPreviewBaseParams = new URLSearchParams(pParams.toString());
                pParams.set("preview_w", String(targetW));
                const previewUrl = api.apiURL("/c2c/video/preview?" + pParams.toString());
                if (previewUrl !== previewSrc) {        // a new clip or rate; moving a handle never re-encodes
                    previewSrc = previewUrl;
                    loadedPreviewW = targetW;
                    ui.viewport.querySelector(".c2c-ui-empty")?.remove();
                    setLoading(ui, true, aspect);
                    const statusUrl = api.apiURL("/c2c/video/preview_status?" + pParams.toString());
                    const sig = abortCtrl.signal;
                    const pollStatus = async () => {
                        if (sig.aborted || tornDown || ui.loadingEl?.hidden) return;
                        try {
                            const sr = await fetch(statusUrl, { signal: sig });
                            if (!sr.ok || sig.aborted) return;
                            const sd = await sr.json();
                            if (sig.aborted || ui.loadingEl?.hidden) return;
                            const label = sd.source_codec ? `Preparing preview (${sd.source_codec})…` : "Preparing preview…";
                            setLoadingProgress(ui, sd.progress, label);
                            if (!sd.ready) {
                                previewStatusTimer = setTimeout(pollStatus, 500);
                            }
                        } catch (_e) { /* aborted or offline */ }
                    };
                    previewStatusTimer = setTimeout(pollStatus, 500);
                    ui.video.src = previewUrl;
                    ui.video.onloadeddata = () => { stopPreviewStatus(); setLoading(ui, false, aspect); };
                    ui.video.onerror = () => {
                        stopPreviewStatus();
                        setLoading(ui, false, aspect);
                        ui.status.setText("Could not play the preview.", "danger");
                    };
                } else {
                    setLoading(ui, false, aspect);
                }
            } else if (cfg.hasPreview && ui.video) {
                const cssW = Math.max(Number(ui.previewWrap?.clientWidth) || 0, Number(node.size?.[0]) || 360);
                const targetW = Math.max(256, Math.min(1920, Math.ceil(Math.round(cssW * Math.min(2, window.devicePixelRatio || 1)) / 64) * 64));
                lastPreviewBaseParams = new URLSearchParams(params.toString());
                params.set("preview_w", String(targetW));
                loadedPreviewW = targetW;
                const previewUrl = api.apiURL("/c2c/video/preview?" + params.toString());
                ui.viewport.querySelector(".c2c-ui-empty")?.remove();
                setLoading(ui, true, aspect);
                ui.video.src = previewUrl;
                ui.video.onloadeddata = () => setLoading(ui, false, aspect);
                ui.video.onerror = () => {
                    setLoading(ui, false, aspect);
                    ui.status.setText("Could not play the preview.", "danger");
                };
            } else {
                setLoading(ui, false, aspect);
            }

            const initExtra = !didInitialGrow && cfg.hasPreview
                ? Math.max(0, previewHeight(nodeWidth(), aspect, true) - PREVIEW_MIN_H)
                : 0;
            didInitialGrow = true;
            fitNode(initExtra);
        } catch (err) {
            if (err.name === "AbortError") return;
            stopPreviewStatus();
            ux?.update(null);
            if (sourceCtx) renderSource(ui, null, sourceCtx);      // no stale still / sheet / chips after an error
            setLoading(ui, false, aspect);
            lastStripKey = "";
            player?.setDisabled?.(true);
            player?.setMediaSources?.({ filmstripUrl: null, waveformUrl: null });
            ui.timeline?.querySelectorAll?.(".c2c-vcrop__bar")?.forEach((el) => { el.hidden = true; });
            const msg = err.message || "Something went wrong.";
            const isMissing = /not found|missing|does not exist|nothing found|no such file/i.test(msg);
            const fullPath = String(
                (widgetValue(node, "location") === "server path" ? widgetValue(node, "path") : widgetValue(node, "video"))
                || widgetValue(node, "directory")
                || ""
            ).trim();
            if (cfg.hasPreview && ui.viewport) {
                const shortName = fullPath ? fullPath.split(/[\\/]/).pop() : msg;
                setError(ui, {
                    title: isMissing ? "File missing" : "Could not load clip",
                    message: isMissing ? (shortName || msg) : msg,
                    tooltip: fullPath || msg,
                    actionLabel: "Choose file",
                    onAction: chooseFile,
                });
                ui.status.setText("", "default");
            } else {
                ui.status.setText(msg, "danger");
            }
            fitNode();
        }
    };

    const scheduleRefresh = () => {
        if (debounceTimer) clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => refresh(), DEBOUNCE_MS);
    };

    const nodeWidth = () => Math.max(280, Math.min(1200, node.size?.[0] || 340));
    const getMinH = () => minPanelHeight(cfg.hasPreview, ui);
    const syncVueFloor = () => {
        try {
            ui.root.style.minHeight = vueNodesActive() ? `${Math.max(0, getMinH() - 2 * MARGIN)}px` : "";
        } catch (_e) { /* ignore */ }
    };
    const fitNode = (extraPreviewH = 0) => requestAnimationFrame(() => {
        if (!node.graph) return;
        syncVueFloor();
        if (node.__c2cCard && !node.__c2cCard.disposed) {
            try { node.__c2cCard.refresh?.(); } catch (_e) { /* cosmetic */ }
        }
        const need = node.computeSize?.();
        if (!need || !node.setSize) return;
        const targetH = Math.max(node.size[1], need[1] + Math.max(0, extraPreviewH));
        if (vueNodesActive()) {
            if (targetH > node.size[1] + 2) {
                node.setSize?.([Math.max(node.size[0], need[0]), targetH]);
            }
            node.setDirtyCanvas?.(true, true);
            return;
        }
        if (targetH > node.size[1] + 1 || need[0] > node.size[0] + 1) {
            node.setSize([Math.max(node.size[0], need[0]), targetH]);
        }
        node.setDirtyCanvas?.(true, true);
    });
    const widgetRef = node.addDOMWidget("c2c_preview", "div", ui.root, {
        serialize: false,
        margin: MARGIN,
        getMinHeight: () => getMinH(),
    });
    // Elastic AusBoss fillNodeHeight contract: no computeSize + no maxHeight -> resizing the node taller/wider
    // grows the preview smoothly in both Classic LiteGraph and Nodes 2.0 without any ceiling.
    delete widgetRef.computeSize;
    widgetRef.computeLayoutSize = () => {
        syncVueFloor();
        return {
            minWidth: Math.max(280, Math.ceil(player ? player.minWidth() : 280)),
            minHeight: getMinH(),
        };
    };
    if (player) holdPlayerWidth(node, player);          // the transport on ONE line (L9.52)
    if (cfg.hideCorePreview) muteCorePreviewSize(node);
    tagDomWidget(widgetRef);       // Nodes 2.0 inside a new subgraph shows a stale copy; _vue_dom_rebind swaps ours in

    const uninstallFloor = installResizeFloor(ui.root, () => Math.max(0, getMinH() - 2 * MARGIN));

    // Upgrade preview_w upward when user resizes the node wider or enters fullscreen (keeps fullscreen HD)
    let hiResTimer = 0;
    const maybeUpgradePreview = () => {
        if (!cfg.hasPreview || !ui.video || !lastPreviewBaseParams || !previewSrc || tornDown) return;
        const cssW = Number(ui.previewWrap?.clientWidth) || 0;
        if (cssW < 120) return;
        const desiredW = Math.max(256, Math.min(1920, Math.ceil(Math.round(cssW * Math.min(2, window.devicePixelRatio || 1)) / 64) * 64));
        if (desiredW <= loadedPreviewW + 256) return;
        const nextParams = new URLSearchParams(lastPreviewBaseParams.toString());
        nextParams.set("preview_w", String(desiredW));
        const nextUrl = api.apiURL("/c2c/video/preview?" + nextParams.toString());
        if (nextUrl === previewSrc) return;
        const savedFrame = player?.state?.frame ?? 0;
        const wasPlaying = (player?.state?.rate || 0) > 0;
        previewSrc = nextUrl;
        loadedPreviewW = desiredW;
        ui.video.src = nextUrl;
        const restore = () => {
            if (player) player.seekFrame(savedFrame);
            if (wasPlaying) ui.video?.play?.().catch(() => {});
        };
        ui.video.addEventListener("loadedmetadata", restore, { once: true });
    };
    const scheduleUpgrade = () => {
        clearTimeout(hiResTimer);
        hiResTimer = setTimeout(maybeUpgradePreview, 500);
    };
    const stageRo = (ui.previewWrap && typeof ResizeObserver === "function")
        ? new ResizeObserver(scheduleUpgrade)
        : null;
    stageRo?.observe(ui.previewWrap);
    const onFsUpgrade = () => { if (document.fullscreenElement === ui.root) scheduleUpgrade(); };
    document.addEventListener("fullscreenchange", onFsUpgrade);

    const hookWidget = (name) => {
        const w = node.widgets?.find((x) => x.name === name);
        if (!w) return;
        const orig = w.callback;
        w.callback = function (...args) {
            const out = orig?.apply(this, args);
            scheduleRefresh();
            return out;
        };
    };

    for (const name of new Set([...PATH_WIDGETS, ...VIDEO_WIDGETS, ...IMAGE_WIDGETS, ...LOAD_ONLY_WIDGETS,
                                ...HANDLE_WIDGETS, ...COLOUR_WIDGETS, ...UNIFIED_WIDGETS])) {
        hookWidget(name);
    }
    // L2.53 settings UX: grey real values, reset arrows, reset all, details line, frame-grid stepping
    ux = cfg.settingsUx ? installSettingsUx(node, cfg, ui, scheduleRefresh, fitNode) : null;

    if (cfg.hasPreview && ui.video) {
        cleanupVideo = attachPauseObservers(node, ui.video);
    }

    // Removal is not always deletion: "Convert to subgraph" removes the node from its graph and adds the SAME node
    // to the subgraph (L2.50: the player and the preview vanished inside subgraphs in Nodes 2.0). So removal only
    // pauses and cancels work; if the node is still in no graph a moment later it was deleted, and everything is
    // released. Re-adding it refreshes the preview.
    let teardownTimer = null;
    let tornDown = false;
    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        if (abortCtrl) abortCtrl.abort();
        if (debounceTimer) clearTimeout(debounceTimer);
        stopPreviewStatus();
        try { ui.video?.pause(); } catch (_e) { /* ignore */ }
        if (teardownTimer) clearTimeout(teardownTimer);
        teardownTimer = setTimeout(() => {
            teardownTimer = null;
            if (node.graph) return;                     // moved (into or out of a subgraph), not deleted
            tornDown = true;
            clearTimeout(hiResTimer);
            stageRo?.disconnect();
            document.removeEventListener("fullscreenchange", onFsUpgrade);
            cleanupVideo();
            player?.destroy();
            crop?.destroy();
            uninstallFloor();
            // L4.04: in Nodes 2.0 the frontend keeps a deleted node's component (and so this node and its closures)
            // alive - measured +1755 DOM nodes per add/delete of this node with C2C OFF, fe 1.53.10 and 1.57.0. Drop
            // every reference to our subtree so that retained shell holds nothing of ours.
            player = null;
            crop = null;
            try { if (ui.video) { ui.video.removeAttribute("src"); ui.video.load(); } } catch (_e) { /* ignore */ }
            try { ui.root.replaceChildren(); } catch (_e) { /* ignore */ }
            for (const k of Object.keys(ui)) if (k !== "root") ui[k] = null;
        }, 2000);
        return origRemoved?.apply(this, args);
    };
    const origAdded = node.onAdded;
    node.onAdded = function (...args) {
        const r = origAdded?.apply(this, args);
        if (teardownTimer) { clearTimeout(teardownTimer); teardownTimer = null; }
        if (!tornDown) {
            previewSrc = "";                            // reload the preview in its new place
            scheduleRefresh();
        }
        afterRender(() => rebindNode(node));
        return r;
    };

    setEmpty(ui, cfg);
    scheduleRefresh();

    return widgetRef;
}

// ── L2.53 settings UX (owner A14, from ComfyUI-4K-Video-Save-Load, MIT): grey real values, reset arrows, reset all,
// the details line, frame-grid stepping, a new clip resets the settings. Numbers come from the probe (the server
// builds the same handle a run builds), so the hints, the player's "N will load" and the run agree. Classic renderer:
// the grey value and the arrow sit beside the widget. Nodes 2.0 draws widgets itself, so there they sit in the panel.
const RESET_GLYPH = "↺";
const BUTTON_X = 54;         // a number widget steps on clicks within ~40 px of its edges: the arrow sits clear of that
const BUTTON_ROOM = 20;

function widgetValues(node) {
    const out = {};
    for (const w of node.widgets || []) if (w?.name) out[w.name] = w.value;
    return out;
}

function vueMode() {
    return !!globalThis.LiteGraph?.vueNodesMode;
}

function installSettingsUx(node, cfg, ui, scheduleRefresh, fitNode) {
    let probe = null;
    let hintMap = {};
    const W = (name) => node.widgets?.find((x) => x.name === name);

    // a quiet write: our own follow-up changes must not fire the user-edit side effects below
    const quiet = (name, value) => {
        const w = W(name);
        if (!w || w.value === value) return false;
        w.value = value;
        return true;
    };

    // ── the panel block: compact summary chips + collapsible details drawer, (Nodes 2.0) hint chips, reset all ──
    const box = document.createElement("div");
    box.className = "c2c-vloader__summary";
    const lines = document.createElement("div");
    lines.className = "c2c-vloader__summary-lines";
    lines.hidden = true;
    const chips = document.createElement("div");
    chips.className = "c2c-vloader__summary-chips";
    let detailsOpen = false;
    const detailsBtn = document.createElement("button");
    detailsBtn.type = "button";
    detailsBtn.className = "c2c-vplayer__btn";
    detailsBtn.textContent = "Details ▸";
    detailsBtn.title = "Toggle full probe, decoder, handles and OCIO details";
    detailsBtn.hidden = true;
    detailsBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        detailsOpen = !detailsOpen;
        lines.hidden = !detailsOpen;
        detailsBtn.textContent = detailsOpen ? "Details ▾" : "Details ▸";
        fitNode();
    });
    const resetAll = document.createElement("button");
    resetAll.type = "button";
    resetAll.className = "c2c-vplayer__btn c2c-vloader__reset-all";
    resetAll.textContent = "reset all to defaults";
    resetAll.title = "Every setting back to its default; the clip stays";
    resetAll.addEventListener("click", (e) => { e.stopPropagation(); doResetAll(); });
    chips.append(detailsBtn, resetAll);
    box.append(chips, lines);
    ui.root.insertBefore(box, ui.status?.el ?? null);
    ui.summary = box;

    function reset(name) {
        if (name === "custom_width" || name === "custom_height") {
            node._c2cApplying = true;
            try {
                setWidget(node, "resolution", "custom");
                setWidget(node, "custom_width", 0);
                setWidget(node, "custom_height", 0);
            } finally { node._c2cApplying = false; }
        } else if (name in RESETTABLE) {
            node._c2cApplying = true;
            try { setWidget(node, name, RESETTABLE[name]); } finally { node._c2cApplying = false; }
        }
        scheduleRefresh();
        node.setDirtyCanvas?.(true, true);
    }

    function doResetAll() {
        const defaults = cfg.defaults || {};
        node._c2cApplying = true;
        try {
            for (const name of SETTINGS) {
                if (name in defaults && W(name)) setWidget(node, name, defaults[name]);
            }
        } finally { node._c2cApplying = false; }
        applyGrid();
        scheduleRefresh();
        node.setDirtyCanvas?.(true, true);
    }

    function renderBox() {
        const values = widgetValues(node);
        const text = describe(probe);
        const note = probe?.load ? rateNote(values.format, probe.load, values.select_every_nth) : "";
        if (note) text.push(note);
        const hp = probe?.load?.handles;                 // L9.52: what the run's handles add, before it runs
        if (hp?.note) text.push(`Handles: ${hp.note}${hp.error ? "" : " - Save Video (C2C) trims them"}`);
        const cm = probe?.cm;                            // L9.62: what colour management will do, before a run
        if (cm) text.push(colourLine(cm));
        lines.replaceChildren(...text.map((t) => {
            const d = document.createElement("div");
            d.textContent = t;
            return d;
        }));
        detailsBtn.hidden = text.length === 0;
        detailsBtn.textContent = detailsOpen ? `Details (${text.length}) ▾` : `Details (${text.length}) ▸`;
        lines.hidden = !detailsOpen || text.length === 0;
        // Nodes 2.0: a chip per widget whose own value is not what loads, with its reset arrow
        for (const el of [...chips.querySelectorAll(".c2c-vloader__hint")]) el.remove();
        if (vueMode()) {
            for (const [name, h] of Object.entries(hintMap)) {
                if (!h.differs && !h.canReset) continue;
                const chip = document.createElement("span");
                chip.className = "c2c-vloader__chip c2c-vloader__hint";
                const v = values[name];
                chip.textContent = h.differs ? `${name} ${h.shown} ← ${v}` : `${name} ${v}`;
                const b = document.createElement("button");
                b.type = "button";
                b.className = "c2c-vloader__hint-reset";
                b.textContent = RESET_GLYPH;
                b.disabled = !h.canReset;
                b.title = h.canReset ? `Reset ${name}` : "Nothing to reset";
                b.addEventListener("click", (e) => { e.stopPropagation(); reset(name); });
                chip.appendChild(b);
                chips.insertBefore(chip, resetAll);
            }
        }
        fitNode();
    }

    // ── classic renderer: the grey value and the arrow beside the widget (the 4K pack's way) ──
    function decorate(w) {
        if (!w || w.__c2cDecorated || typeof w.drawTruncatingText !== "function") return;
        w.__c2cDecorated = true;
        const drawText = w.drawTruncatingText;
        w.drawTruncatingText = function (options) {
            const rightPadding = (options.rightPadding ?? 20) + BUTTON_ROOM;
            drawText.call(this, { ...options, rightPadding });
            if (!this.computedDisabled) drawExtras(options.ctx, this, options.width, rightPadding);
        };
        const prevDown = w.onPointerDown;
        w.onPointerDown = function (pointer, n, canvas) {
            const x = canvas.graph_mouse[0] - node.pos[0];
            if (Math.abs(x - ((this.width || node.size[0]) - BUTTON_X)) <= 10) {
                if (hintMap[this.name]?.canReset) pointer.onClick = () => reset(this.name);
                return true;
            }
            return prevDown ? prevDown.call(this, pointer, n, canvas) : false;
        };
    }

    function drawExtras(ctx, w, width, rightPadding) {
        const h = hintMap[w.name];
        if (!h) return;
        const y = w.y + w.height * 0.7;
        ctx.save();
        ctx.textAlign = "center";
        ctx.fillStyle = h.canReset ? "#aaa" : "#555";            // literal colours: var() paints black in a canvas
        ctx.fillText(RESET_GLYPH, width - BUTTON_X, y);
        if (h.differs) {
            const text = `${h.shown}←`;
            const margin = 15;
            const right = width - 2 * margin - rightPadding - ctx.measureText(w._displayValue ?? String(w.value)).width - 6;
            const labelEnd = 2 * margin + 10 + ctx.measureText(w.label || w.name).width;
            if (right - ctx.measureText(text).width > labelEnd) {
                ctx.textAlign = "right";
                ctx.fillStyle = "#8a8a8a";
                ctx.fillText(text, right, y);
            }
        }
        ctx.restore();
    }

    for (const name of Object.keys(RESETTABLE)) decorate(W(name));

    // ── side effects of the user's own edits (never of ours: node._c2cApplying) ──
    const after = (name, fn) => {
        const w = W(name);
        if (!w) return;
        const orig = w.callback;
        let prev = w.value;
        w.callback = function (...args) {
            const before = prev;
            prev = w.value;
            const r = orig?.apply(this, args);
            if (!node._c2cApplying && !app.configuringGraph) {
                try { fn(w, before); } catch (_e) { /* a hint never breaks the widget */ }
            }
            prev = w.value;
            return r;
        };
        // a loaded workflow sets values without callbacks: re-read the starting point then
        const origConfigure = node.onConfigure;
        node.onConfigure = function (...a) { const r = origConfigure?.apply(this, a); prev = w.value; return r; };
    };

    function applyGrid() {
        const w = W("frame_load_cap");
        if (!w) return;
        const fmt = widgetValue(node, "format") ?? "None";
        w.options = w.options || {};
        w.options.step2 = capStep(fmt);
        const grid = FORMAT_GRID[fmt];
        if (grid && Number(w.value) > 0) w.value = snapCap(w.value, -1, grid);   // nearest legal count
    }

    after("frame_load_cap", (w, before) => {
        const grid = FORMAT_GRID[widgetValue(node, "format") ?? "None"];
        if (grid) w.value = snapCap(w.value, before, grid);
        const other = capEdit("frame_load_cap", w.value);
        if (other) quiet("seconds_cap", other.seconds_cap);
    });
    after("seconds_cap", (w) => {
        const other = capEdit("seconds_cap", w.value);
        if (other) quiet("frame_load_cap", other.frame_load_cap);
    });
    for (const name of ["custom_width", "custom_height"]) {
        after(name, () => {
            const change = sizeEdit(name, widgetValues(node));
            if (change) for (const [k, v] of Object.entries(change)) quiet(k, v);
        });
    }
    after("format", () => applyGrid());
    if (cfg.mode === "upload") {
        // picking, uploading or dropping a new clip loads it with default settings; opening a workflow does not.
        // L9.89: a frame range, a layer and reverse belong to the source they were set for - a new source starts clean
        const resetSource = () => {
            for (const [name, def] of [
                ["frame_range", ""],
                ["exr_layer", "auto"],
                ["exr_window", "data window (as before)"],
                ["exr_alpha", "as stored (as before)"],
                ["reverse", false],
            ]) {
                if (W(name) && W(name).value !== def) setWidget(node, name, def);
            }
        };
        after("video", (w, before) => { if (before !== undefined && before !== w.value) { resetSource(); doResetAll(); } });
        after("path", (w, before) => { if (before !== undefined && before !== w.value) { resetSource(); doResetAll(); } });
    }
    applyGrid();

    return {
        update(p) {
            probe = p;
            node._c2cColourPlan = p?.cm ?? null;         // L9.62: Save Video (C2C) reads it to say what it reverses
            for (const g of new Set([node.graph, app.rootGraph ?? app.graph])) {
                for (const s of g?.nodes || []) if (s.type === "SaveVideoC2C") s._c2cSave?.refreshLink?.();
            }
            const values = widgetValues(node);
            hintMap = hints(values, p?.load ?? null);
            // outside "custom" the size fields show the size the clip loads at (written quietly: no switch to custom)
            if (p?.load && (values.resolution ?? "custom") !== "custom") {
                quiet("custom_width", p.load.width);
                quiet("custom_height", p.load.height);
                hintMap = hints(widgetValues(node), p.load);
            }
            renderBox();
            node.setDirtyCanvas?.(true, true);
        },
    };
}

/** Hide core's upload preview (a <video> of the original file) so the node shows one preview, ours. Core adds it
 *  with the upload widget, possibly after onNodeCreated, so this runs again a few times and on every refresh. */
/**
 * Core's video upload adds its own "video-preview" DOM widget (useNodeVideo) whose computeLayoutSize min width is fitted
 * from the clip's aspect AND the node's current width - while it exists, a wider node asks for a wider minimum, and the
 * frontend resized new loaders to that (measured L9.52: 399 -> 503 px in Nodes 2.0). We hide that preview anyway, so its
 * size never counts: core assigns computeLayoutSize right after addDOMWidget returns, hence an accessor that keeps ours.
 */
function muteCorePreviewSize(node) {
    if (node.__c2cMutedCorePreview) return;
    node.__c2cMutedCorePreview = true;
    const zero = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
    const mute = (w) => {
        try {
            Object.defineProperty(w, "computeLayoutSize", { configurable: true, get: () => zero, set: () => {} });
        } catch (_e) { /* a sealed widget keeps core's size */ }
    };
    for (const w of node.widgets || []) if (w?.name === "video-preview") mute(w);
    const add = node.addDOMWidget;
    if (typeof add !== "function") return;
    node.addDOMWidget = function (name, ...rest) {
        const w = add.call(this, name, ...rest);
        if (name === "video-preview" && w) mute(w);
        return w;
    };
}

function hideCorePreview(node) {
    // Nodes 2.0 draws core's player from the node-output store, not from a widget: scope a CSS rule to this
    // node's root (Vue leaves attributes it does not render alone, and every refresh re-applies it).
    if (globalThis.LiteGraph?.vueNodesMode) {
        if (!document.getElementById("c2c-no-core-video-preview")) {
            const s = document.createElement("style");
            s.id = "c2c-no-core-video-preview";
            // frontend 1.53 draws the upload's preview in an .image-preview panel ("Image failed to load" for a
            // video); older releases used .video-preview. A loader is not an output node, so neither shows outputs.
            // :has() also covers a node view that never got the attribute (a new subgraph instance, L2.50)
            s.textContent = "[data-c2c-no-core-preview] .video-preview, [data-c2c-no-core-preview] .image-preview, "
                + ".lg-node:has(.c2c-vloader) .video-preview, .lg-node:has(.c2c-vloader) .image-preview "
                + "{ display: none !important; }";
            document.head.appendChild(s);
        }
        if (!app.canvas?.graph || !node.graph || node.graph === app.canvas.graph) {
            document.querySelector(`[data-node-id="${node.id}"]`)?.setAttribute("data-c2c-no-core-preview", "1");
        }
    }
    const w = node.widgets?.find((x) => x.name === "video-preview" || (x.type === "video" && x.name !== "c2c_preview"));
    if (!w) return false;
    const v = w.element?.querySelector?.("video") || (w.element?.tagName === "VIDEO" ? w.element : null);
    try { v?.pause(); } catch (_e) { /* ignore */ }
    if (!w.__c2cHidden) {
        w.__c2cHidden = true;
        setHidden(w, true);
        if (node.__c2cCard && !node.__c2cCard.disposed) {
            try { node.__c2cCard.refresh?.(); } catch (_e) { /* cosmetic */ }
        }
        if (vueNodesActive()) {
            vueFitNodeHeight(node);
        } else {
            const need = node.computeSize?.();
            if (need) node.setSize([Math.max(node.size[0], need[0]), Math.max(node.size[1], need[1])]);
        }
        node.setDirtyCanvas?.(true, true);
    }
    return true;
}

function setupLoaderNode(node, cfg) {
    if (node._c2cVideoLoaderMounted) return;
    node._c2cVideoLoaderMounted = true;
    mountLoaderWidget(node, cfg);
    if (cfg.hideCorePreview) {
        for (const ms of [0, 250, 1000, 3000]) setTimeout(() => hideCorePreview(node), ms);
        const cb = node.widgets?.find((x) => x.name === "video");
        if (cb) {
            const orig = cb.callback;
            cb.callback = function (...a) { const r = orig?.apply(this, a); setTimeout(() => hideCorePreview(node), 0); return r; };
        }
    }
}

/** L9.62: one line for the details box - the space, what said so, and what happens to it. */
function colourLine(cm) {
    if (cm.error) return `Colour: ${cm.error}`;
    if (!cm.source) return `Colour: unknown - ${(cm.notes || []).slice(-1)[0] || "pick colorspace_in"}`;
    const from = cm.mode === "manual" ? "set by hand" : `${cm.detected_from}${cm.confidence ? ", " + cm.confidence : ""}`;
    const what = cm.transform ? `-> ${cm.working} (${cm.transform.kind === "view" ? "view " + cm.transform.view : "conversion"})`
        : "- not converted";
    const note = (cm.notes || []).find((n) => !/^OpenColorIO .* works/.test(n));
    return `Colour: ${cm.source} (${from}) ${what}${note ? " · " + note : ""} · config ${cm.config_source || cm.config}`;
}

// L9.53 colour management (owner 2026-10-25 / 26). The Python default is "off (as before)", so saved workflows and
// API prompts keep their pixels; a node made now starts on auto. working_space only matters when colour is on.
const CS_OFF = "off (as before)";
const CS_AUTO = "auto (detect)";

function setupColour(node, fresh) {
    const csW = node.widgets?.find((w) => w.name === "colorspace_in");
    if (!csW) return;
    const sync = () => {
        // a value this list does not hold (a shifted older workflow) means what the loader always did
        if (!csW.options?.values?.includes(csW.value)) csW.value = CS_OFF;
        // A28: working_space shows only with colour on - declared in Python, applied by js/_c2c_node_layout.js;
        // a value set here without a widget callback needs that engine to look again
        relayoutNode(node);
    };
    const prev = csW.callback;
    csW.callback = function (...a) {
        const r = prev?.apply(this, a);
        sync();
        return r;
    };
    setTimeout(() => {                                // a loaded / pasted node's values are restored by then
        // new node only: one configured from saved data (a workflow, a paste) keeps what it had
        if (fresh && !node._c2cColourConfigured && csW.value === CS_OFF) csW.value = CS_AUTO;
        sync();
    }, 0);
}

if (!globalThis.__c2cVideoLoadersExt) {
    globalThis.__c2cVideoLoadersExt = true;
    // L9.62 (owner 2026-10-25: "$OCIO, else setting, else the built-in ACES studio config"): changing one makes the
    // server load the config again; the colour-space lists follow after a page reload (R)
    // the new value travels with the request: the settings file may be written a moment after onChange
    const reloadColour = (id) => (value) => {
        api.fetchApi("/c2c/video/cm/reload", { method: "POST", body: JSON.stringify({ id, value }) }).catch(() => {});
    };
    app.registerExtension({
        name: "C2C.VideoLoaders",
        settings: [
            { id: "c2c.video.cm.ocioConfig", name: "OCIO config file (used when $OCIO is not set)", type: "text",
              defaultValue: "", category: ["c2c", "Video", "Colour Management", "config"], onChange: reloadColour("c2c.video.cm.ocioConfig"),
              tooltip: "Path to your own .ocio config (e.g. the studio's Nuke config). $OCIO wins when it is set; "
                + "empty = the built-in config below. Reload the page (R) so the colour-space lists follow." },
            { id: "c2c.video.cm.builtinConfig", name: "Built-in OCIO config", type: "combo",
              options: ["studio (latest)", "cg (latest)", "studio ACES 1.3", "cg ACES 1.3"], defaultValue: "studio (latest)",
              category: ["c2c", "Video", "Colour Management", "builtin"], onChange: reloadColour("c2c.video.cm.builtinConfig"),
              tooltip: "The config OpenColorIO ships (nothing to download), used without $OCIO or a config file." },
            { id: "c2c.video.cm.processing", name: "Processing", type: "combo",
              options: ["Auto", "Exact CPU", "OCIO GPU"], defaultValue: "Auto",
              category: ["c2c", "Video", "Colour Management", "processing"],
              onChange: reloadColour("c2c.video.cm.processing"),
              tooltip: "Auto: OpenColorIO's own GPU processor when this machine's GPU matched the exact CPU result "
                + "within a strict tolerance (test colours + the clip's first frame) AND was measured faster; "
                + "otherwise the exact CPU processor. Exact CPU: never the GPU. OCIO GPU: the GPU whenever it passed "
                + "the accuracy checks. Load Video's info / video_info colour record and Save Video's status line "
                + "say which ran." },
            { id: "c2c.video.cm.view", name: "Display view (empty = the config's default)", type: "text",
              defaultValue: "", category: ["c2c", "Video", "Colour Management", "view"], onChange: reloadColour("c2c.video.cm.view"),
              tooltip: "The view Load Video uses to bring scene-referred footage to sRGB display (and Save reverses), "
                + "e.g. 'ACES 2.0 - SDR 100 nits (Rec.709)' or 'Un-tone-mapped'. A name the config lacks falls back "
                + "to its default, and the node says so." },
        ],
        async beforeRegisterNodeDef(nodeType, nodeData, _app) {
            const cfg = LOADERS[nodeData.name];
            if (!cfg) return;
            // the node's own defaults, for "reset all to defaults" (combo without a default: its first choice)
            cfg.defaults = {};
            for (const group of [nodeData.input?.required, nodeData.input?.optional]) {
                for (const [name, spec] of Object.entries(group || {})) {
                    const opts = Array.isArray(spec) ? spec[1] : null;
                    if (opts && "default" in opts) cfg.defaults[name] = opts.default;
                    else if (Array.isArray(spec?.[0]) && spec[0].length) cfg.defaults[name] = spec[0][0];
                }
            }
            if ("colorspace_in" in cfg.defaults) cfg.defaults.colorspace_in = CS_AUTO;   // what a new node starts on
            const onCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function (...args) {
                const r = onCreated?.apply(this, args);
                setupLoaderNode(this, cfg);
                setupColour(this, !app.configuringGraph);
                return r;
            };
            const onConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (...args) {
                this._c2cColourConfigured = true;              // saved data: no new-node colour default
                const r = onConfigure?.apply(this, args);
                // Self-heal workflows that previously saved a runaway bloated height (e.g. 11,000+ px)
                setTimeout(() => {
                    if (!this.graph) return;
                    if (this.__c2cCard && !this.__c2cCard.disposed) {
                        try { this.__c2cCard.refresh?.(); } catch (_e) { /* cosmetic */ }
                    }
                    const need = this.computeSize?.();
                    if (need && this.size?.[1] > Math.max(3000, need[1] + 1800)) {
                        this.setSize?.([this.size[0], need[1]]);
                        if (vueNodesActive()) vueFitNodeHeight(this);
                        this.setDirtyCanvas?.(true, true);
                    }
                }, 120);
                return r;
            };
        },
    });
}
