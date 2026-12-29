// VideoComparerC2C — frontend upload + REAL-TIME A/B comparer widget.
// (formerly VideoComparerMEC; legacy node key kept as alias)
//
// Modes that render LIVE in the browser (no Queue needed):
//   wipe, onion, diff, side_by_side, per_channel, false_color
//
// Modes that require a server Queue (numpy / librosa / pyloudnorm):
//   waveform_scope, parade_scope, vectorscope, histogram_scope,
//   audio_waveform, audio_spectro, audio_loudness
//
// Sources resolved live in-browser:
//   - file_a / file_b combo (uploaded via the upload buttons or pre-existing
//     files in ComfyUI/input/). Fetched as /view?filename=...&type=input.
//   - Tensor inputs (image_a/image_b) cannot be previewed without a Queue.
//
// Drag the canvas horizontally to scrub the wipe / onion. For videos use the
// frame_index slider OR ←/→ arrow keys on the canvas to scrub.

import { installPreviewRestore } from "./c2c_preview_restore.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { C } from './_c2c_theme.js';
import { wdEnsureProxy } from './lazy/wan_director_ui.mjs';
import { ensureC2CKit } from "./_c2c_ui_kit.js";
import { createComparePlayer } from "./_c2c_compare_player.js";
import { holdPlayerWidth } from "./c2c_video_player.js";
import { setWidgetVisible } from "./_widget_visibility.js";
import { canvasBackingScale, onZoomChange } from "./c2c_ui/nodes2.js";
import { comparerPixel, pixelQuery, readoutText, luma709, perChannelGrid } from "./_vc_pixel.js";
import { checkerPattern } from "./_vfp_alpha.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";

// Registered under both "VideoComparerC2C" (new) and "VideoComparerMEC"
// (legacy alias) so old saved workflows load with the new widget.
const NODE_IDS = new Set(["VideoComparerC2C", "VideoComparerMEC"]);

const LIVE_MODES = new Set([
    "wipe", "onion", "diff", "side_by_side",
    "per_channel", "false_color",
    // bit_depth_crush is server-only: an 8-bit canvas cannot show a 10/12/16/32-bit crush (the old live
    // quantize returned the value unchanged for every offered depth, so the live view was a plain diff).
    // synced_player is technically not "canvas-rendered" — it uses two
    // real <video> elements — but it IS fully client-side, so we mark
    // it LIVE so the LIVE/Queue badge reads correctly.
    "synced_player",
]);

// 256-entry color LUTs (matplotlib-style approximations) for false_color /
// bit_depth_crush.
function _lut(name) {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
        const t = i / 255;
        let r, g, b;
        switch (name) {
            case "viridis": r = 68 + (253 - 68) * t; g = 1 + (231 - 1) * t; b = 84 + (37 - 84) * t; break;
            case "plasma":  r = 13 + (240 - 13) * t; g = 8 + (249 - 8) * t; b = 135 + (33 - 135) * t; break;
            case "inferno": r = 0 + (252 - 0) * t; g = 0 + (255 - 0) * t; b = 4 + (164 - 4) * t; break;
            case "magma":   r = 0 + (252 - 0) * t; g = 0 + (253 - 0) * t; b = 4 + (191 - 4) * t; break;
            case "hot":     r = Math.min(255, t * 3 * 255); g = Math.min(255, Math.max(0, (t - 0.33) * 3 * 255)); b = Math.min(255, Math.max(0, (t - 0.66) * 3 * 255)); break;
            case "coolwarm": r = 59 + (180 - 59) * t; g = 76 + (4 - 76) * t; b = 192 + (38 - 192) * t; break;
            case "turbo":
            default:
                r = Math.round(34.61 + t * (1172.33 + t * (-10793.56 + t * (33300.12 + t * (-38394.49 + t * 14825.05)))));
                g = Math.round(23.31 + t * (557.33 + t * (1225.33 + t * (-3574.96 + t * (1073.77 + t * 707.56)))));
                b = Math.round(27.2 + t * (3211.1 + t * (-15327.97 + t * (27814.0 + t * (-22569.18 + t * 6838.66)))));
                break;
        }
        lut[i * 3]     = Math.max(0, Math.min(255, r));
        lut[i * 3 + 1] = Math.max(0, Math.min(255, g));
        lut[i * 3 + 2] = Math.max(0, Math.min(255, b));
    }
    return lut;
}

async function uploadFile(file) {
    const body = new FormData();
    body.append("image", file, file.name);
    body.append("type", "input");
    body.append("overwrite", "true");
    const resp = await api.fetchApi("/upload/image", { method: "POST", body });
    if (!resp.ok) throw new Error(`upload failed: ${resp.status}`);
    const data = await resp.json();
    const sub = data.subfolder ? data.subfolder + "/" : "";
    return sub + (data.name || file.name);
}

const VIDEO_EXT = /\.(mp4|mov|mkv|webm|m4v|avi|gif|mxf|mpg|mpeg|wmv|ts|mts)$/i;
const AUDIO_EXT = /\.(wav|mp3|flac|ogg|aac|m4a)$/i;
// Containers the browser can (usually) decode natively; everything else goes
// straight to the server edit proxy (ProRes/DNxHD/MXF/…).
const NATIVE_EXT = /\.(mp4|webm|m4v|ogv|gif|mov|mkv)$/i;

function mediaURL(filename) {
    if (!filename) return null;
    return api.apiURL(
        `/view?filename=${encodeURIComponent(filename)}&type=input&subfolder=`,
    );
}

/** Load a file path as Image or Video element. Returns {kind, el, w, h, dur}.
 *  Native-first: the original file is tried in a <video>; if the browser
 *  can't decode it (ProRes .mov, MXF, …) we fall back once to the
 *  frame-accurate H.264 edit proxy from /wne/media_proxy. */
// A <video> keeps its decoder and buffered frames - and, while playing, the
// whole element - alive after the last reference to it is dropped. Every
// source swap and the node's removal release the old one explicitly.
function releaseMedia(v) {
    if (!v) return;
    try { v.pause(); v.removeAttribute("src"); v.load(); } catch { /* already gone */ }
}
function swapSource(old, next) {
    if (old && old !== next && old.kind === "video") releaseMedia(old.el);
    return next;
}

function loadSource(filename) {
    return new Promise((resolve) => {
        if (!filename) { resolve(null); return; }
        const url = mediaURL(filename);
        if (VIDEO_EXT.test(filename)) {
            const attach = (src, allowProxyRetry) => {
                const v = document.createElement("video");
                v.src = src;
                v.muted = true;
                v.crossOrigin = "anonymous";
                v.preload = "auto";
                v.playsInline = true;
                v.addEventListener("loadeddata", () => {
                    resolve({ kind: "video", el: v, w: v.videoWidth, h: v.videoHeight, dur: v.duration });
                }, { once: true });
                v.addEventListener("error", async () => {
                    if (!allowProxyRetry) { resolve(null); return; }
                    const proxy = await wdEnsureProxy(filename).catch(() => null);
                    if (proxy) attach(proxy, false);
                    else resolve(null);
                }, { once: true });
            };
            if (NATIVE_EXT.test(filename)) attach(url, true);
            else {
                // Known-unplayable container: skip the doomed native attempt.
                wdEnsureProxy(filename).then((proxy) => {
                    if (proxy) attach(proxy, false);
                    else resolve(null);
                }).catch(() => resolve(null));
            }
        } else if (AUDIO_EXT.test(filename)) {
            resolve({ kind: "audio", el: null, w: 0, h: 0 });
        } else {
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => resolve({ kind: "image", el: img, w: img.naturalWidth, h: img.naturalHeight });
            img.onerror = () => resolve(null);
            img.src = url;
        }
    });
}

/** Load a preview the node wrote to ComfyUI's temp folder after a run (from wired image_a / image_b), in the
 *  same {kind, el, w, h} shape as loadSource. */
function loadServerMedia(meta) {
    return new Promise((resolve) => {
        if (!meta?.filename) { resolve(null); return; }
        const url = api.apiURL(`/view?filename=${encodeURIComponent(meta.filename)}&type=${meta.type || "temp"}` +
                               `&subfolder=${encodeURIComponent(meta.subfolder || "")}`);
        if (meta.kind === "video") {
            const v = document.createElement("video");
            v.src = url;
            v.muted = true;
            v.crossOrigin = "anonymous";
            v.preload = "auto";
            v.playsInline = true;
            v.addEventListener("loadeddata", () => resolve({ kind: "video", el: v, w: v.videoWidth, h: v.videoHeight,
                                                           dur: v.duration, fps: meta.fps, fromRun: true }), { once: true });
            v.addEventListener("error", () => resolve(null), { once: true });
        } else {
            const img = new Image();
            img.crossOrigin = "anonymous";
            img.onload = () => resolve({ kind: "image", el: img, w: img.naturalWidth, h: img.naturalHeight, fromRun: true });
            img.onerror = () => resolve(null);
            img.src = url;
        }
    });
}

function getW(node, name) { return node.widgets?.find((w) => w.name === name); }
function getVal(node, name, def) { const w = getW(node, name); return w ? w.value : def; }

function makeUploadButton(node, slot, label, onUploaded) {
    const widgetName = slot === "a" ? "file_a" : "file_b";
    const btn = node.addWidget("button", `📁 Upload ${label}`, null, async () => {
        const inp = document.createElement("input");
        inp.type = "file";
        inp.accept =
            "image/*,video/*,audio/*,.exr,.hdr,.tif,.tiff,.webp,.mp4,.mov,.mkv,.webm,.gif,.wav,.mp3,.flac,.ogg,.aac,.m4a";
        inp.style.display = "none";
        document.body.appendChild(inp);
        inp.addEventListener("change", async () => {
            const f = inp.files && inp.files[0];
            inp.remove();
            if (!f) return;
            try {
                btn.name = `⏳ Uploading ${label}…`;
                node.setDirtyCanvas(true, true);
                const uploaded = await uploadFile(f);
                const w = getW(node, widgetName);
                if (w) {
                    if (Array.isArray(w.options?.values) && !w.options.values.includes(uploaded)) {
                        w.options.values.push(uploaded);
                    }
                    w.value = uploaded;
                }
                btn.name = `✅ ${label}: ${f.name.length > 22 ? f.name.slice(0, 19) + "…" : f.name}`;
                if (onUploaded) await onUploaded(slot, uploaded);
            } catch (e) {
                console.error("[VideoComparerC2C] upload error", e);
                btn.name = `❌ Upload ${label} failed`;
            }
            node.setDirtyCanvas(true, true);
        });
        inp.click();
    });
    btn.serialize = false;
    // A28: the button belongs to its file widget - js/_c2c_node_layout.js shows / hides a widget's linkedWidgets with
    // it (file_a hides while image_a is wired), so the upload button never outlives the field it fills
    const fw = getW(node, widgetName);
    if (fw) {
        fw.linkedWidgets = [...(fw.linkedWidgets || []), btn];
        if (fw.__mec_hidden) setWidgetVisible(btn, false);
    }
    return btn;
}

// ── Legacy-type migration: saved workflows that reference the old
// `VideoComparerMEC` key would otherwise fail to instantiate because we
// no longer register that key in NODE_CLASS_MAPPINGS (it caused a
// duplicate entry in the node search palette). We hook
// `loadGraphData` / `app.graph.configure` and rewrite the node `type`
// in-place BEFORE LiteGraph tries to find the registered class.
// Idempotent — safe to run on every graph load.
function _migrateLegacyVideoComparerTypes(graphData) {
    try {
        const nodes = graphData?.nodes;
        if (!Array.isArray(nodes)) return;
        let migrated = 0;
        for (const n of nodes) {
            if (n && n.type === "VideoComparerMEC") {
                n.type = "VideoComparerC2C";
                migrated += 1;
            }
        }
        if (migrated > 0) {
            console.log(
                `[VideoComparerC2C] migrated ${migrated} legacy ` +
                `"VideoComparerMEC" node(s) to "VideoComparerC2C" on load.`
            );
        }
    } catch (e) {
        console.warn("[VideoComparerC2C] legacy-type migration failed:", e);
    }
}

app.registerExtension({
    name: "MEC.VideoComparer",
    async setup() {
        // Wrap loadGraphData so EVERY graph load (file open, paste, undo,
        // template, examples) is run through the migration.
        const _origLoad = app.loadGraphData?.bind(app);
        if (typeof _origLoad === "function") {
            // Defensive: ComfyUI's loadDefaultWorkflow path can invoke
            // app.loadGraphData() with no arguments (or null) when there is
            // no previously-saved workflow. Some upstream wrappers (Manager,
            // rgthree) dereference graphData.extra and crash on undefined,
            // which cascades through ALL c2c loadGraphData wrappers and
            // leaves the OmniPill ecosystem in a half-initialised state
            // (buttons render but downstream init never completes). Coalesce
            // to a benign empty workflow so every wrapper downstream has a
            // safe object to read from.
            const _emptyGraph = () => ({
                extra: {}, nodes: [], links: [], groups: [],
                version: 0.4, last_node_id: 0, last_link_id: 0,
                config: {},
            });
            app.loadGraphData = function (graphData, ...rest) {
                if (graphData == null) graphData = _emptyGraph();
                try { _migrateLegacyVideoComparerTypes(graphData); }
                catch (err) {
                    console.warn("[video_comparer] migrate failed", err);
                }
                return _origLoad(graphData, ...rest);
            };
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_IDS.has(nodeData.name)) return;

        const _onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            _onCreated?.apply(this, arguments);
            const node = this;

            const S = {
                srcA: null, srcB: null,
                serverPreview: null,
                drag: false,
                wipePos: 0.5,
                onionAlpha: 0.5,
                rafToken: 0,
                tools: null,
                toolsLoading: null,
            };
            node._VC = S;
            S.releaseAll = () => {
                S.srcA = swapSource(S.srcA, null);
                S.srcB = swapSource(S.srcB, null);
                S.srcC = swapSource(S.srcC, null);
                S.srcD = swapSource(S.srcD, null);
                S.cmp?.pause();
            };

            // ── Build DOM widget ─────────────────────────────
            const wrap = document.createElement("div");
            wrap.style.cssText = "position:relative;width:calc(100% - 12px);height:100%;display:flex;flex-direction:column;box-sizing:border-box;margin:6px;background:var(--c2c-scrimDark2);border:1px solid var(--c2c-border);border-radius:6px;overflow:hidden;min-height:240px;";
            wrap.setAttribute("role", "group");
            wrap.setAttribute("aria-label", "A/B media comparer canvas");

            const stage = document.createElement("div");
            stage.className = "c2c-vc-stage";
            stage.style.cssText = "position:relative;flex:1 1 auto;min-height:0;width:100%;overflow:hidden;";
            wrap.appendChild(stage);

            const cvs = document.createElement("canvas");
            cvs.style.cssText = "display:block;width:100%;cursor:col-resize;outline:none;";
            cvs.tabIndex = 0;
            cvs.setAttribute("role", "img");
            stage.appendChild(cvs);

            ensureC2CKit();
            const overlay = document.createElement("div");
            overlay.className = "c2ck";
            overlay.style.cssText = "position:absolute;top:0;left:0;right:0;padding:6px 8px;display:flex;justify-content:space-between;align-items:center;pointer-events:none;";
            const modeBadge = document.createElement("div");
            modeBadge.className = "c2ck-pill";
            modeBadge.textContent = "wipe";
            const liveBadge = document.createElement("div");
            liveBadge.className = "c2ck-pill on";
            liveBadge.textContent = "● LIVE";
            overlay.appendChild(modeBadge);
            overlay.appendChild(liveBadge);
            stage.appendChild(overlay);

            const hint = document.createElement("div");
            hint.style.cssText = "position:absolute;bottom:6px;left:8px;right:8px;font:10px system-ui;color:var(--c2c-sub);pointer-events:none;text-shadow:0 1px 2px rgba(0,0,0,0.7);";
            hint.textContent = "Upload A/B (or pick from combo). Drag canvas to wipe; click (Alt+click in wipe / onion) reads the float A / B pixel. ←/→ to scrub video frames. Space to play/pause.";
            stage.appendChild(hint);

            // L9.409: float readout of the clicked source pixel in A and B (+ A-B), read from the tensors the node ran on
            const readout = document.createElement("div");
            readout.style.cssText = "position:absolute;left:8px;top:34px;display:none;white-space:pre;font:11px ui-monospace,monospace;color:var(--cu-ink);background:rgba(0,0,0,0.72);padding:4px 6px;border-radius:4px;pointer-events:none;";
            stage.appendChild(readout);
            let floatReq = 0;
            const requestFloatPixel = (e) => {
                const r = cvs.getBoundingClientRect();
                const u = (e.clientX - r.left) / Math.max(1, r.width), v = (e.clientY - r.top) / Math.max(1, r.height);
                const hit = comparerPixel(getVal(node, "mode", "wipe"), u, v, S.pixA, S.pixB,
                                          getVal(node, "frame_index", 0) | 0, S.wipePos);
                if (!hit) return false;
                // nothing to read (no run yet / no pixel tokens): stay silent, no "unavailable" flash
                if (!((hit.a && S.pixA?.token) || (hit.b && S.pixB?.token))) return false;
                const ticket = ++floatReq;
                const get = (P, ref) => {
                    const q = P && pixelQuery(ref?.token, P.frame, P.x, P.y);
                    if (!q) return Promise.resolve(null);
                    return fetch(api.apiURL(q)).then((res) => res.json().then((j) => (res.ok ? j : { error: j.error })));
                };
                const head = (P, k) => (P ? `${k} (${P.x}, ${P.y}) f${P.frame}` : "");
                readout.textContent = `${[head(hit.a, "A"), head(hit.b, "B")].filter(Boolean).join("  ")}
reading…`;
                readout.style.display = "block";
                Promise.all([get(hit.a, S.pixA), get(hit.b, S.pixB)]).then(([ja, jb]) => {
                    if (ticket !== floatReq) return;              // a newer click won
                    const err = [ja, jb].find((j) => j && j.error);
                    const body = readoutText(ja && !ja.error ? ja.value : null, jb && !jb.error ? jb.value : null);
                    readout.textContent = `${[head(hit.a, "A"), head(hit.b, "B")].filter(Boolean).join("  ")}
`
                        + (body || String(err?.error || "unavailable"));
                }).catch((err) => {
                    if (ticket !== floatReq) return;
                    readout.textContent = "unavailable";
                    __c2cReport("video_comparer", err);
                });
                return true;
            };

            // Never read back (diff modes read their own offscreen canvas), so no
            // willReadFrequently: that flag moves the canvas to the CPU and made
            // every wipe and video frame composite in software.
            const ctx = cvs.getContext("2d");
            // L9.282 P1.5: the backing store is CSS size x devicePixelRatio x graph zoom (capped by canvasBackingScale)
            // and everything below draws in CSS units through the transform - sharp on HiDPI screens and when zoomed in
            const sizeCanvas = (cw, ch) => {
                const sc = canvasBackingScale(cw, ch);
                const bw = Math.max(1, Math.round(cw * sc)), bh = Math.max(1, Math.round(ch * sc));
                if (cvs.width !== bw || cvs.height !== bh) { cvs.width = bw; cvs.height = bh; }
                cvs.style.height = ch + "px";
                ctx.setTransform(bw / cw, 0, 0, bh / ch, 0, 0);
                ctx.imageSmoothingQuality = "high";
            };

            // ── Synced player v2 (mode = "synced_player", L9.40): Load Video's transport, the A/B view (wipe,
            //    difference, onion, flicker, zoom, loupe), side by side, a 2 x 2 grid and per-frame metrics -
            //    js/_c2c_compare_player.js ──
            const cmp = createComparePlayer({
                onOffset: (n) => { const w = getW(node, "b_offset"); if (w && w.value !== n) w.value = n; },
            });
            S.cmp = cmp;
            holdPlayerWidth(node, cmp.player);      // the transport on one line (L9.52)
            const playerHost = cmp.root;
            playerHost.style.display = "none";
            playerHost.style.flex = "1 1 0";
            playerHost.style.minHeight = "0";
            wrap.appendChild(playerHost);
            const _sp = { active: false, key: "" };
            const srcUrl = (src) => (src && src.kind === "video" ? (src.el?.currentSrc || src.el?.src || "") : "");
            const _spLoadSources = () => {
                const a = S.srcA, b = S.srcB;
                const fps = Number(a?.fps || b?.fps) || Number(getVal(node, "preview_fps", 24)) || 24;
                const sources = { a: srcUrl(a), b: srcUrl(b), c: srcUrl(S.srcC), d: srcUrl(S.srcD) };
                const offset = getVal(node, "b_offset", 0) | 0;
                const labels = { a: getVal(node, "label_a", "A"), b: getVal(node, "label_b", "B"),
                                 c: getVal(node, "label_c", "C"), d: getVal(node, "label_d", "D") };
                const hasAlpha = Boolean(
                    a?.has_alpha || b?.has_alpha || a?.alpha || b?.alpha
                    || S.srcC?.has_alpha || S.srcD?.has_alpha
                    || /\.webm(\?|$)/i.test(sources.a || "") || /\.webm(\?|$)/i.test(sources.b || "")
                );
                const key = JSON.stringify([sources, fps, offset, labels, hasAlpha]);
                if (key === _sp.key) return;
                _sp.key = key;
                cmp.setSources({
                    sources, fps, offset, labels, hasAlpha,
                    frames: Math.max(1, Math.round((a?.dur || b?.dur || 0) * fps)),
                    aspect: a?.w && a?.h ? a.w / a.h : (b?.w && b?.h ? b.w / b.h : undefined),
                });
                cmp.setMetrics(S.metrics || null);
            };


            // ── Frame scrubbing for videos ───────────────────
            const applyFrameToVideos = () => {
                const fIdx = Math.max(0, getVal(node, "frame_index", 0) | 0);
                S.tools?.onFrameChange?.(fIdx);
                const fps = Number(S.srcA?.fps || S.srcB?.fps) || 24;   // a run's preview knows its rate
                const t = fIdx / fps;
                for (const s of [S.srcA, S.srcB]) {
                    if (s && s.kind === "video" && Math.abs(s.el.currentTime - t) > 0.02) {
                        try { s.el.currentTime = Math.min(s.dur || t, t); } catch {}
                    }
                }
            };
            const seekToFrame = (idx) => {
                const fW = getW(node, "frame_index");
                if (fW) {
                    fW.value = Math.max(0, Math.round(idx));
                    fW.callback?.(fW.value);
                }
                applyFrameToVideos();
                render();
            };

            // ── Render core ──────────────────────────────────
            const luma = luma709;   // Rec.709, same as the server's _luma
            const drawSource = (s, dx, dy, dw, dh) => {
                if (!s || !s.el) return;
                ctx.drawImage(s.el, dx, dy, dw, dh);
            };

            const render = () => {
                const cw = wrap.clientWidth || 400;
                const mode = getVal(node, "mode", "wipe");
                const isLive = LIVE_MODES.has(mode);
                const curFrame = Math.max(0, getVal(node, "frame_index", 0) | 0);
                S.tools?.onModeChange?.(mode);

                // ── synced_player mode: swap canvas for dual <video> ──
                if (mode === "synced_player") {
                    stage.style.display = "none";
                    playerHost.style.display = "flex";
                    _sp.active = true;
                    _spLoadSources();
                    requestAnimationFrame(() => node._VC_grow?.());
                    modeBadge.textContent = mode;
                    return;
                } else if (_sp.active) {
                    // Coming back from synced_player → restore canvas view.
                    _sp.active = false;
                    cmp.pause();
                    playerHost.style.display = "none";
                    stage.style.display = "block";
                }

                if (!S.srcA && !S.srcB && !S.serverPreview) {
                    const ch = 240;
                    sizeCanvas(cw, ch);
                    ctx.fillStyle = C.scrimDark2; ctx.fillRect(0, 0, cw, ch);
                    ctx.fillStyle = C.sub;
                    ctx.font = "12px system-ui,sans-serif";
                    ctx.textAlign = "center";
                    ctx.fillText("Connect image_a / image_b and press Run, or upload A and B with the buttons below", cw / 2, ch / 2);
                    modeBadge.textContent = mode;
                    liveBadge.textContent = isLive ? "● LIVE" : "○ Queue";
                    liveBadge.style.background = isLive ? "rgba(40,180,80,0.85)" : "rgba(200,140,40,0.85)";
                    return;
                }

                // Server-only mode + we have a server preview: just blit it.
                if (!isLive && S.serverPreview) {
                    const img = S.serverPreview;
                    const ar = img.h / img.w;
                    const ch = Math.max(180, Math.min(720, Math.round(cw * ar)));
                    sizeCanvas(cw, ch);
                    ctx.clearRect(0, 0, cw, ch);
                    const chk = checkerPattern(ctx, "rgb(39, 35, 54)", "rgb(22, 20, 31)");
                    if (chk) { ctx.fillStyle = chk; ctx.fillRect(0, 0, cw, ch); }
                    ctx.drawImage(img.el, 0, 0, cw, ch);
                    modeBadge.textContent = mode;
                    liveBadge.textContent = "✓ server";
                    liveBadge.style.background = "rgba(80,140,220,0.85)";
                    return;
                }

                const a = S.srcA, b = S.tools?.activeB?.(S.srcB, curFrame) || S.srcB;
                const refA = a || b, refB = b || a;
                if (!refA) return;
                const baseW = Math.max(refA.w || 1, refB?.w || 1);
                const baseH = Math.max(refA.h || 1, refB?.h || 1);
                const aspect = baseH / baseW;
                const ch = Math.max(180, Math.min(720, Math.round(cw * aspect)));
                sizeCanvas(cw, ch);

                const rubOn = Boolean(S.tools?.isRubActive?.() && a && b);
                cvs.style.cursor = rubOn ? "crosshair" : "col-resize";

                modeBadge.textContent = rubOn ? "rub" : mode;
                liveBadge.textContent = rubOn ? "● RUB" : (isLive ? "● LIVE" : "○ Queue to render");
                liveBadge.style.background = rubOn ? "rgba(225,29,72,0.85)" : (isLive ? "rgba(40,180,80,0.85)" : "rgba(200,140,40,0.85)");

                ctx.clearRect(0, 0, cw, ch);
                const chk = checkerPattern(ctx, "rgb(39, 35, 54)", "rgb(22, 20, 31)");
                if (chk) { ctx.fillStyle = chk; ctx.fillRect(0, 0, cw, ch); }

                if (rubOn) {
                    S.tools.drawRub(ctx, a, b, cw, ch, curFrame);
                    return;
                }

                if (!isLive) {
                    if (refA) drawSource(refA, 0, 0, cw, ch);
                    ctx.fillStyle = "rgba(0,0,0,0.55)";
                    ctx.fillRect(0, 0, cw, ch);
                    ctx.fillStyle = C.warnTint;
                    ctx.font = "13px system-ui,sans-serif";
                    ctx.textAlign = "center";
                    ctx.fillText(`'${mode}' renders on the server — Queue to update`, cw / 2, ch / 2);
                    return;
                }

                if (mode === "wipe" && a && b) {
                    const dx = Math.round(cw * S.wipePos);
                    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, dx, ch); ctx.clip();
                    drawSource(a, 0, 0, cw, ch);
                    ctx.restore();
                    ctx.save(); ctx.beginPath(); ctx.rect(dx, 0, cw - dx, ch); ctx.clip();
                    drawSource(b, 0, 0, cw, ch);
                    ctx.restore();
                    ctx.fillStyle = C.accentSoft;   // theme accent (resolved colour, never var() on canvas)
                    ctx.fillRect(dx - 1, 0, 2, ch);
                    ctx.beginPath();
                    ctx.arc(dx, ch / 2, 10, 0, Math.PI * 2);
                    ctx.fillStyle = C.accentSoft; ctx.fill();
                    ctx.fillStyle = C.black; ctx.font = "bold 12px system-ui";
                    ctx.textAlign = "center"; ctx.textBaseline = "middle";
                    ctx.fillText("⇆", dx, ch / 2);
                    ctx.textBaseline = "alphabetic";
                    return;
                }

                if (mode === "onion" && a && b) {
                    drawSource(a, 0, 0, cw, ch);
                    ctx.globalAlpha = S.onionAlpha;
                    drawSource(b, 0, 0, cw, ch);
                    ctx.globalAlpha = 1;
                    return;
                }

                if (mode === "side_by_side" && a && b) {
                    const halfW = cw / 2;
                    drawSource(a, 0, 0, halfW, ch);
                    drawSource(b, halfW, 0, halfW, ch);
                    ctx.fillStyle = C.accentSoft;
                    ctx.fillRect(halfW - 1, 0, 2, ch);
                    return;
                }

                if (a && b && (mode === "diff" || mode === "per_channel" || mode === "false_color")) {
                    // One read-back canvas per node, reused every frame (was a new
                    // canvas per render: garbage at video frame rate).
                    const off = (S._diffCanvas ||= document.createElement("canvas"));
                    if (off.width !== cw || off.height !== ch) { off.width = cw; off.height = ch; }
                    const octx = (S._diffCtx ||= off.getContext("2d", { willReadFrequently: true }));
                    octx.clearRect(0, 0, cw, ch);
                    octx.drawImage(a.el, 0, 0, cw, ch);
                    const idA = octx.getImageData(0, 0, cw, ch);
                    octx.clearRect(0, 0, cw, ch);
                    octx.drawImage(b.el, 0, 0, cw, ch);
                    const idB = octx.getImageData(0, 0, cw, ch);
                    const outImg = ctx.createImageData(cw, ch);
                    const pA = idA.data, pB = idB.data, p = outImg.data;
                    const gain = Math.max(1, +getVal(node, "diff_gain", 16));
                    const gamma = Math.max(0.1, +getVal(node, "diff_gamma", 1));
                    const thr = Math.max(0, +getVal(node, "diff_threshold", 0)) * 255;
                    const diffMode = getVal(node, "diff_mode", "absolute");
                    const lutName = getVal(node, "false_color_lut", "turbo");
                    const lut = mode === "false_color" ? _lut(lutName) : null;
                    const invG = 1 / gamma;

                    if (mode === "per_channel") perChannelGrid(pA, pB, cw, ch, gain, p);   // server's R/G/B/Luma 2 x 2
                    else for (let i = 0; i < pA.length; i += 4) {
                        if (mode === "diff") {
                            let dr, dg, db;
                            if (diffMode === "signed") {
                                dr = Math.min(255, Math.max(0, ((pB[i]   - pA[i])   * 0.5) * gain + 127.5));
                                dg = Math.min(255, Math.max(0, ((pB[i+1] - pA[i+1]) * 0.5) * gain + 127.5));
                                db = Math.min(255, Math.max(0, ((pB[i+2] - pA[i+2]) * 0.5) * gain + 127.5));
                            } else if (diffMode === "luminance") {
                                let d = Math.abs(luma(pA[i], pA[i+1], pA[i+2]) - luma(pB[i], pB[i+1], pB[i+2]));
                                if (d < thr) d = 0;
                                d = Math.min(255, Math.pow(d * gain / 255, invG) * 255);
                                dr = dg = db = d;
                            } else { // absolute
                                let r = Math.abs(pA[i] - pB[i]);
                                let g = Math.abs(pA[i+1] - pB[i+1]);
                                let bb = Math.abs(pA[i+2] - pB[i+2]);
                                if (r < thr) r = 0; if (g < thr) g = 0; if (bb < thr) bb = 0;
                                dr = Math.min(255, Math.pow(r * gain / 255, invG) * 255);
                                dg = Math.min(255, Math.pow(g * gain / 255, invG) * 255);
                                db = Math.min(255, Math.pow(bb * gain / 255, invG) * 255);
                            }
                            p[i] = dr; p[i+1] = dg; p[i+2] = db; p[i+3] = 255;
                        } else if (mode === "false_color") {
                            const d = (Math.abs(pA[i] - pB[i]) + Math.abs(pA[i+1] - pB[i+1]) + Math.abs(pA[i+2] - pB[i+2])) / 3;
                            const idx = Math.min(255, Math.max(0, Math.round(d * gain)));
                            p[i] = lut[idx*3]; p[i+1] = lut[idx*3+1]; p[i+2] = lut[idx*3+2]; p[i+3] = 255;
                        }
                    }
                    // computed at CSS resolution (the read-back cost does not grow with DPR x zoom), then drawn scaled
                    const outC = (S._diffOut ||= document.createElement("canvas"));
                    if (outC.width !== cw || outC.height !== ch) { outC.width = cw; outC.height = ch; }
                    outC.getContext("2d").putImageData(outImg, 0, 0);
                    ctx.drawImage(outC, 0, 0, cw, ch);
                    return;
                }

                // Only one source available
                const only = a || b;
                if (only) drawSource(only, 0, 0, cw, ch);
                if (!a || !b) {
                    ctx.fillStyle = "rgba(0,0,0,0.45)";
                    ctx.fillRect(0, ch - 28, cw, 28);
                    ctx.fillStyle = C.warnTint;
                    ctx.font = "11px system-ui,sans-serif";
                    ctx.textAlign = "center";
                    ctx.fillText(a ? "Waiting for B…" : "Waiting for A…", cw / 2, ch - 10);
                }
            };

            // RAF loop while any video is playing OR while drag is active.
            const rafTick = () => {
                S.rafToken = 0;
                const playing = (S.srcA && S.srcA.kind === "video" && !S.srcA.el.paused) ||
                                (S.srcB && S.srcB.kind === "video" && !S.srcB.el.paused);
                render();
                if (playing || S.drag) S.rafToken = requestAnimationFrame(rafTick);
            };
            const kick = () => { if (!S.rafToken) S.rafToken = requestAnimationFrame(rafTick); };
            // graph zoom changed: redraw once at the new backing scale (the shared watcher, never per frame)
            try { node._VC_zoomOff?.(); } catch (_e) { /* ignore */ }
            node._VC_zoomOff = onZoomChange(() => kick());

            // ── Pointer interaction ─────────────────────────
            const xy = (e) => {
                const r = cvs.getBoundingClientRect();
                return [
                    (e.clientX - r.left) * (cvs.width / Math.max(1, r.width)),
                    (e.clientY - r.top) * (cvs.height / Math.max(1, r.height)),
                ];
            };
            cvs.addEventListener("pointerdown", (e) => {
                if (S.tools?.isRubActive?.() && S.tools.handlePointerDown(e, cvs)) return;
                const mode = getVal(node, "mode", "wipe");
                // L9.409: click = float readout (Alt+click in wipe / onion, where a plain drag moves the divider)
                if ((e.altKey || (mode !== "wipe" && mode !== "onion")) && requestFloatPixel(e)) { cvs.focus(); return; }
                if (mode !== "wipe" && mode !== "onion") { cvs.focus(); return; }
                try { cvs.setPointerCapture(e.pointerId); } catch (_) {} // pointer may already be inactive
                cvs.focus();
                S.drag = true;
                const [cx] = xy(e);
                const nx = Math.max(0, Math.min(1, cx / cvs.width));
                if (mode === "wipe") { S.wipePos = nx; const w = getW(node, "wipe_position"); if (w) w.value = nx; }
                else                 { S.onionAlpha = nx; const w = getW(node, "onion_alpha"); if (w) w.value = nx; }
                kick();
            });
            cvs.addEventListener("pointermove", (e) => {
                if (S.tools?.isRubActive?.()) { S.tools.handlePointerMove(e, cvs); return; }
                if (!S.drag) return;
                const mode = getVal(node, "mode", "wipe");
                const [cx] = xy(e);
                const nx = Math.max(0, Math.min(1, cx / cvs.width));
                if (mode === "wipe") { S.wipePos = nx; const w = getW(node, "wipe_position"); if (w) w.value = nx; }
                else if (mode === "onion") { S.onionAlpha = nx; const w = getW(node, "onion_alpha"); if (w) w.value = nx; }
                render();
            });
            const endDrag = () => {
                if (S.tools?.handlePointerUp?.()) return;
                if (!S.drag) return;
                S.drag = false;
                const mode = getVal(node, "mode", "wipe");
                const w = getW(node, mode === "wipe" ? "wipe_position" : "onion_alpha");
                if (w) w.callback?.(w.value);
                render();
            };
            cvs.addEventListener("pointerup", endDrag);
            cvs.addEventListener("pointercancel", endDrag);
            cvs.addEventListener("pointerleave", () => { S.tools?.handlePointerLeave?.(); });
            cvs.addEventListener("keydown", (e) => {
                if (S.tools?.handleKeyDown?.(e)) return;
                if (e.key === "ArrowLeft")  { seekToFrame((getVal(node, "frame_index", 0) | 0) - 1); e.preventDefault(); }
                else if (e.key === "ArrowRight") { seekToFrame((getVal(node, "frame_index", 0) | 0) + 1); e.preventDefault(); }
                else if (e.key === " ") {
                    for (const s of [S.srcA, S.srcB]) {
                        if (s && s.kind === "video") { if (s.el.paused) s.el.play(); else s.el.pause(); }
                    }
                    kick();
                    e.preventDefault();
                }
            });

            // ── Mount DOM widget + lock size ─────────────────
            // The view's own floor (CSS min-height 240 + 6px margins) must be
            // declared: the mode filter resizes the node to computeSize(), and
            // without it the 600px node collapsed to 244 with the view cut to a
            // 40px strip.
            // L9.40: in synced_player the v2 player (video, transport, metrics strip, tools) sets the floor, so
            // the node grows to show all of it instead of clipping it to the canvas modes' 240 px.
            const playerNeed = () => Math.max(252, Math.ceil(cmp.minHeight?.() || 340));
            node.addDOMWidget("comparer_view", "COMPARER", wrap, {
                serialize: false,
                getMinHeight: () => (_sp.active ? playerNeed() : 252),
            });
            const growToPlayer = () => {
                if (!_sp.active || app?.configuringGraph || (app?.canvas?.ds?.scale ?? 1) < 0.5) return;
                if (!playerHost.isConnected || playerHost.offsetParent === null || playerHost.offsetWidth < 120) return;
                const need = node.computeSize?.()?.[1];
                if (need && node.size[1] < need - 4) { node.setSize([node.size[0], need]); node.setDirtyCanvas?.(true, true); }
            };
            node._VC_grow = growToPlayer;
            if (typeof ResizeObserver === "function") {
                const pro = new ResizeObserver(() => requestAnimationFrame(growToPlayer));
                pro.observe(playerHost);
                node._VC_pro = pro;
            }
            // Default size: wide enough so each video gets ~360px in the
            // dual-player view (was 480 → each video ~224px, felt cramped).
            // User can still resize via the corner handle.
            const LOCKED_W = 760, LOCKED_H = 600;
            node.setSize([LOCKED_W, LOCKED_H]);

            // ── Upload buttons (wired to live load) ─────────
            const onUploaded = async (slot, filename) => {
                if (slot === "a") S.srcA = swapSource(S.srcA, await loadSource(filename));
                else              S.srcB = swapSource(S.srcB, await loadSource(filename));
                applyFrameToVideos();
                render();
            };
            makeUploadButton(node, "a", "A", onUploaded);
            makeUploadButton(node, "b", "B", onUploaded);

            // ── Hook every relevant widget for instant redraw ─
            const liveHooks = [
                "mode", "wipe_position", "onion_alpha",
                "diff_gain", "diff_gamma", "diff_threshold", "diff_mode",
                "false_color_lut", "bit_depth", "frame_index",
                "file_a", "file_b", "file_c", "file_d", "b_offset", "label_a", "label_b", "label_c", "label_d",
                "align_b", "save_name",
            ];
            const installCallback = (w) => {
                if (!w) return;
                const orig = w.callback;
                w.callback = async (v) => {
                    orig?.call(w, v);
                    if (w.name === "file_a") S.srcA = swapSource(S.srcA, await loadSource(v));
                    if (w.name === "file_b") S.srcB = swapSource(S.srcB, await loadSource(v));
                    if (w.name === "file_c") S.srcC = swapSource(S.srcC, await loadSource(v));
                    if (w.name === "file_d") S.srcD = swapSource(S.srcD, await loadSource(v));
                    if (w.name === "wipe_position") S.wipePos = +v;
                    if (w.name === "onion_alpha")   S.onionAlpha = +v;
                    if (w.name === "frame_index")   applyFrameToVideos();
                    if (w.name === "align_b" || w.name === "save_name") S.tools?.syncFromWidgets?.();
                    render();
                };
            };
            for (const n of liveHooks) installCallback(getW(node, n));

            S.ensureTools = () => {
                if (S.tools) return Promise.resolve(S.tools);
                if (!S.toolsLoading) {
                    S.toolsLoading = import("./lazy/c2c_compare_tools.mjs").then((mod) => {
                        S.tools = mod.createCompareTools({
                            node,
                            wrap,
                            getFrame: () => Math.max(0, getVal(node, "frame_index", 0) | 0),
                            getMode: () => getVal(node, "mode", "wipe"),
                            getSizes: () => ({ w: S.pixA?.w || S.srcA?.w || 0, h: S.pixA?.h || S.srcA?.h || 0 }),
                            getSaveName: () => getVal(node, "save_name", ""),
                            getAlignWidget: () => getVal(node, "align_b", "off (as before)"),
                            loadServerImage: loadServerMedia,
                            onRedraw: () => render(),
                        });
                        return S.tools;
                    }).catch((err) => {
                        S.toolsLoading = null;
                        __c2cReport("video_comparer_tools", err);
                        return null;
                    });
                }
                return S.toolsLoading;
            };

            S.wipePos = +getVal(node, "wipe_position", 0.5);
            S.onionAlpha = +getVal(node, "onion_alpha", 0.5);
            S.refresh = () => { applyFrameToVideos(); render(); };

            queueMicrotask(async () => {
                const fa = getVal(node, "file_a", "");
                const fb = getVal(node, "file_b", "");
                if (fa) S.srcA = swapSource(S.srcA, await loadSource(fa));
                if (fb) S.srcB = swapSource(S.srcB, await loadSource(fb));
                const fc = getVal(node, "file_c", "");
                const fd = getVal(node, "file_d", "");
                if (fc) S.srcC = swapSource(S.srcC, await loadSource(fc));
                if (fd) S.srcD = swapSource(S.srcD, await loadSource(fd));
                applyFrameToVideos();
                render();
            });

            const ro = new ResizeObserver(() => render());
            ro.observe(wrap);
            node._VC_ro = ro;

            node.setDirtyCanvas(true, true);
        };

        // ── Server-side output (after Queue) — show server preview when mode is server-only.
        const _exec = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (msg) {
            _exec?.apply(this, arguments);
            const S = this._VC;
            if (!S) return;
            // Previews of the WIRED image_a / image_b (the node writes them after each run) and the panel the
            // server rendered for the chosen mode. A wired input wins over an uploaded file for its side.
            const ab = msg?.c2c_ab?.[0];
            const panel = msg?.c2c_preview?.[0] || msg?.images?.[0];
            (async () => {
                if (ab?.a) S.srcA = swapSource(S.srcA, await loadServerMedia(ab.a));
                if (ab?.b) S.srcB = swapSource(S.srcB, await loadServerMedia(ab.b));
                if (ab?.c) S.srcC = swapSource(S.srcC, await loadServerMedia(ab.c));
                if (ab?.d) S.srcD = swapSource(S.srcD, await loadServerMedia(ab.d));
                S.pixA = ab?.pixel_a || null;      // L9.409: float readout tokens + true source sizes
                S.pixB = ab?.pixel_b || null;
                if (ab?.pair) {
                    const tools = await S.ensureTools?.();
                    tools?.onRun?.(ab);
                } else if (S.tools) {
                    S.tools.onRun(null);
                }
                S.metrics = msg?.c2c_metrics?.[0] || null;
                S.cmp?.setMetrics(S.metrics);
                if (panel) {
                    const p = await loadServerMedia({ ...panel, kind: "image" });
                    if (p) S.serverPreview = p;
                }
                S.refresh?.();
                this.setDirtyCanvas?.(true, true);
            })();
        };
        installPreviewRestore(nodeType, { type: nodeData?.name });   // L9.282 P1.4: preview back after a tab switch

        const _removed = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            _removed?.apply(this, arguments);
            try { this._VC_ro?.disconnect?.(); } catch {}
            try { this._VC_pro?.disconnect?.(); } catch {}
            if (this._VC?.rafToken) cancelAnimationFrame(this._VC.rafToken);
            try { this._VC?.releaseAll?.(); } catch {}
            try { this._VC?.tools?.destroy?.(); } catch {}
            try { this._VC?.cmp?.destroy(); } catch {}
            try { this._VC_zoomOff?.(); } catch {}
        };
    },
});
