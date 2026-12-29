let __c2cLazyExtDef = null;
/**
 * c2c_body_mask_studio.js — Prompt-Free Body-Mask Studio Window (L9.519 / CONTRACT L).
 *
 * Wired directly to Claude's local-only routes on FootAnchoredPoseAndMaskScaleMEC:
 *   - POST /c2c/body_mask/find           (candidates with bbox + thumb_url + finder_model)
 *   - POST /c2c/body_mask/click          (interactive +/- point click refinement)
 *   - POST /c2c/body_mask/track          (full-clip tracking with area_per_frame + iou_to_prev + /interrupt Stop)
 *   - GET  /c2c/body_mask/status         (reopen persistence across Close/reopen)
 *   - GET  /c2c/mask_preview/frame       (fast WebP overlay + 20% prev/next onion-skin)
 *
 * Uses Studio Window v2 (openEditor, setBusy, showError with machine-readable `fix`,
 * createTrackHealthStrip, createWindowViewState, J/K/L/O/+/-/Enter/F/P/Esc hotkeys).
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { entryOf } from "./body_resize_view.mjs";
import { openEditor, createTrackHealthStrip, createWindowViewState } from "../c2c_ui/editor.js";
import { section, selectRow, toggleRow, button } from "../c2c_ui/components.js";

const EXT_NAME = "C2C.BodyMaskStudio";
const NODE_TYPE = "FootAnchoredPoseAndMaskScaleMEC";
const STYLE_ID = "c2c-body-mask-studio-v1";

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-bms-stage{display:flex;flex-direction:column;width:100%;height:100%;gap:8px;padding:10px;box-sizing:border-box;min-height:0}
.c2c-bms-view{flex:1 1 auto;min-height:0;position:relative;display:flex;align-items:center;justify-content:center;
  border-radius:8px;border:1px solid var(--cu-edge);background:var(--cu-ground);overflow:hidden;cursor:crosshair}
.c2c-bms-layer{position:absolute;max-width:100%;max-height:100%;object-fit:contain;pointer-events:none;user-select:none}
.c2c-bms-layer--onion{opacity:0.22;filter:hue-rotate(150deg) saturate(1.4)}
.c2c-bms-layer--onion-next{opacity:0.20;filter:hue-rotate(60deg) saturate(1.4)}
.c2c-bms-canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.c2c-bms-empty{color:var(--cu-ink-dim);font:12px/1.45 var(--cu-font-ui,sans-serif);text-align:center;padding:24px;max-width:420px}
.c2c-bms-scrub{display:flex;flex-direction:column;gap:5px;padding:6px 8px;border-radius:7px;
  border:1px solid var(--cu-edge);background:var(--cu-sunken)}
.c2c-bms-scrub-row{display:flex;align-items:center;gap:8px;font:600 11px var(--cu-font-mono,monospace);color:var(--cu-ink-soft)}
.c2c-bms-scrub-row input[type="range"]{flex:1;accent-color:var(--cu-accent)}
.c2c-bms-cands{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;max-height:220px;overflow:auto}
.c2c-bms-cand{display:flex;flex-direction:column;gap:3px;padding:4px;border-radius:6px;cursor:pointer;
  border:1px solid var(--cu-edge);background:var(--cu-ground);color:var(--cu-ink);
  font:500 11px/1.2 var(--cu-font-ui,sans-serif);text-align:left}
.c2c-bms-cand:hover{border-color:color-mix(in srgb,var(--cu-accent) 60%,var(--cu-edge))}
.c2c-bms-cand.is-sel{border-color:var(--cu-accent);background:color-mix(in srgb,var(--cu-accent) 18%,var(--cu-ground))}
.c2c-bms-cand img{width:100%;height:62px;object-fit:cover;border-radius:4px;background:var(--cu-ground)}
.c2c-bms-input{width:100%;padding:5px 7px;border-radius:5px;border:1px solid var(--cu-edge);
  background:var(--cu-ground);color:var(--cu-ink);font:11.5px var(--cu-font-mono,monospace);box-sizing:border-box}
.c2c-bms-pillrow{display:grid;grid-template-columns:1fr 1fr;gap:4px}
`;
    document.head.appendChild(s);
}

async function postJson(path, body) {
    const resp = await api.fetchApi(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({ ok: false, error: `HTTP ${resp.status}` }));
    return { status: resp.status, data };
}

export function openBodyMaskStudio(node) {
    ensureStyles();
    const previewEntry = entryOf?.(node) || null;
    const previewKey = previewEntry?.key || previewEntry?.id || "";

    const viewState = createWindowViewState(node, {
        key: "",
        masksId: "",
        frame: 0,
        finder: "auto",
        words: String(node.widgets?.find((w) => w?.name === "find_words")?.value || ""),
        onionSkin: true,
        clickMode: 1,
        windowMode: "floating",
    });
    const st = viewState.read();

    let ed = null;
    let totalFrames = Number(previewEntry?.count || previewEntry?.n || 0);
    let frameW = Number(previewEntry?.w || 0);
    let frameH = Number(previewEntry?.h || 0);
    let candidates = [];
    let selectedObj = null;
    let statusPoll = null;
    let statusPollActive = false;
    let shuttleTimer = null;
    const stopStatusPoll = () => {
        statusPollActive = false;
        if (statusPoll) { clearTimeout(statusPoll); statusPoll = null; }
    };

    const clipRef = () => (st.key ? { key: st.key } : (previewKey ? { preview: previewKey } : {}));

    // Centre stage
    const centre = document.createElement("div");
    centre.className = "c2c-bms-stage";

    const view = document.createElement("div");
    view.className = "c2c-bms-view";

    const baseImg = document.createElement("img");
    baseImg.className = "c2c-bms-layer";
    baseImg.hidden = true;

    const onionPrevImg = document.createElement("img");
    onionPrevImg.className = "c2c-bms-layer c2c-bms-layer--onion";
    onionPrevImg.hidden = true;

    const onionNextImg = document.createElement("img");
    onionNextImg.className = "c2c-bms-layer c2c-bms-layer--onion-next";
    onionNextImg.hidden = true;

    const maskImg = document.createElement("img");
    maskImg.className = "c2c-bms-layer";
    maskImg.hidden = true;

    const empty = document.createElement("div");
    empty.className = "c2c-bms-empty";
    empty.textContent = previewKey || st.key
        ? "Click 'Find Subjects' (or click directly on the frame) to select and track without queueing a prompt."
        : "Run the node once to cache the clip frames, then reopen Body-Mask Studio for prompt-free Find, Click & Track.";

    view.append(baseImg, onionPrevImg, onionNextImg, maskImg, empty);

    // Timeline + Track Health strip
    const scrubBox = document.createElement("div");
    scrubBox.className = "c2c-bms-scrub";
    const scrubRow = document.createElement("div");
    scrubRow.className = "c2c-bms-scrub-row";
    const frameLabel = document.createElement("span");
    frameLabel.textContent = "Frame 0 / 0";
    const frameSlider = document.createElement("input");
    frameSlider.type = "range";
    frameSlider.min = "0";
    frameSlider.max = String(Math.max(0, totalFrames - 1));
    frameSlider.value = String(st.frame || 0);
    const metaLabel = document.createElement("span");
    metaLabel.textContent = "Idle";
    scrubRow.append(frameLabel, frameSlider, metaLabel);

    const healthStrip = createTrackHealthStrip({
        onSeek: (f) => setFrame(f),
    });
    scrubBox.append(scrubRow, healthStrip.el);
    centre.append(view, scrubBox);

    function maskFrameUrl(frameIdx) {
        if (!st.key || !st.masksId || frameIdx < 0) return "";
        return api.apiURL(`/c2c/mask_preview/frame?id=${encodeURIComponent(`${st.key}.${st.masksId}`)}&frame=${frameIdx}&kind=overlay&max_dim=512`);
    }

    function setFrame(f) {
        const maxF = Math.max(0, totalFrames - 1);
        st.frame = Math.max(0, Math.min(maxF, Math.round(f)));
        viewState.write({ frame: st.frame });
        frameSlider.max = String(maxF);
        frameSlider.value = String(st.frame);
        frameLabel.textContent = `Frame ${st.frame} / ${Math.max(0, totalFrames - 1)}`;
        healthStrip.setCurrentFrame(st.frame);

        if (previewEntry?.urlFor) {
            baseImg.src = previewEntry.urlFor(st.frame);
            baseImg.hidden = false;
            empty.hidden = true;
        }
        const curUrl = maskFrameUrl(st.frame);
        if (curUrl) {
            maskImg.src = curUrl;
            maskImg.hidden = false;
            empty.hidden = true;
        } else {
            maskImg.hidden = true;
        }
        if (st.onionSkin && st.key && st.masksId) {
            if (st.frame > 0) { onionPrevImg.src = maskFrameUrl(st.frame - 1); onionPrevImg.hidden = false; }
            else onionPrevImg.hidden = true;
            if (st.frame + 1 < totalFrames) { onionNextImg.src = maskFrameUrl(st.frame + 1); onionNextImg.hidden = false; }
            else onionNextImg.hidden = true;
        } else {
            onionPrevImg.hidden = true;
            onionNextImg.hidden = true;
        }
    }

    frameSlider.addEventListener("input", () => setFrame(Number(frameSlider.value)));

    // Right sidebar
    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:10px;";

    const wordsInput = document.createElement("input");
    wordsInput.type = "text";
    wordsInput.className = "c2c-bms-input";
    wordsInput.placeholder = "Optional words (e.g. person, dog)";
    wordsInput.value = st.words || "";
    wordsInput.addEventListener("change", () => {
        st.words = wordsInput.value.trim();
        viewState.write({ words: st.words });
    });

    const finderRow = selectRow("Finder", {
        options: [
            { value: "auto", label: "Auto" },
            { value: "rtdetr", label: "RT-DETR" },
            { value: "sam3.1", label: "SAM 3.1" },
        ],
        value: st.finder || "auto",
        onChange: (v) => { st.finder = v; viewState.write({ finder: v }); },
    });

    const candsGrid = document.createElement("div");
    candsGrid.className = "c2c-bms-cands";

    function renderCandidates() {
        candsGrid.replaceChildren();
        for (const c of candidates) {
            const card = document.createElement("button");
            card.type = "button";
            card.className = `c2c-bms-cand${selectedObj?.id === c.object?.id ? " is-sel" : ""}`;
            if (c.thumb_url) {
                const im = document.createElement("img");
                im.src = api.apiURL(c.thumb_url);
                card.appendChild(im);
            }
            const cap = document.createElement("span");
            cap.textContent = `#${c.id} ${c.label || c.is || "subject"} (${Math.round((c.score || 0) * 100)}%)`;
            card.appendChild(cap);
            card.addEventListener("click", () => {
                selectedObj = c.object;
                renderCandidates();
                doClick({ object: selectedObj });
            });
            candsGrid.appendChild(card);
        }
    }

    const clickModePosBtn = button("+ Include", { primary: st.clickMode === 1, onClick: () => setClickMode(1) });
    const clickModeNegBtn = button("− Exclude", { primary: st.clickMode === 0, onClick: () => setClickMode(0) });
    const modeRow = document.createElement("div");
    modeRow.className = "c2c-bms-pillrow";
    modeRow.append(clickModePosBtn, clickModeNegBtn);

    function setClickMode(m) {
        st.clickMode = m ? 1 : 0;
        viewState.write({ clickMode: st.clickMode });
        clickModePosBtn.classList.toggle("c2c-ui-btn--primary", st.clickMode === 1);
        clickModeNegBtn.classList.toggle("c2c-ui-btn--primary", st.clickMode === 0);
    }

    const onionRow = toggleRow("Onion-skin (O)", {
        value: !!st.onionSkin,
        onChange: (v) => { st.onionSkin = !!v; viewState.write({ onionSkin: st.onionSkin }); setFrame(st.frame); },
    });

    async function doFind() {
        const ref = clipRef();
        if (!ref.key && !ref.preview) {
            ed?.showError?.("No cached clip yet — run the node once first.");
            return;
        }
        ed?.clearError?.();
        ed?.setBusy?.(true, "Finding subjects…", null);
        try {
            const { data } = await postJson("/c2c/body_mask/find", {
                ...ref,
                words: st.words || "",
                finder: st.finder || "auto",
            });
            if (!data?.ok) {
                ed?.showError?.(data?.error || "Find failed", data?.fix || null);
                return;
            }
            if (data.key) { st.key = data.key; viewState.write({ key: st.key }); }
            frameW = Number(data.frame_w || frameW);
            frameH = Number(data.frame_h || frameH);
            candidates = Array.isArray(data.candidates) ? data.candidates : [];
            if (candidates.length && !selectedObj) selectedObj = candidates[0].object;
            renderCandidates();
            metaLabel.textContent = `${candidates.length} found (${data.finder_model || st.finder})`;
            ed?.setStatus?.(data.note || `Found ${candidates.length} candidate(s)`);
        } catch (err) {
            ed?.showError?.(`Find error: ${err?.message || err}`);
        } finally {
            ed?.setBusy?.(false);
        }
    }

    async function doClick(extra = {}) {
        const ref = clipRef();
        if (!ref.key && !ref.preview) return;
        ed?.clearError?.();
        ed?.setBusy?.(true, `Refining frame ${st.frame}…`, null);
        try {
            const { data } = await postJson("/c2c/body_mask/click", {
                ...ref,
                frame: st.frame,
                model: "auto",
                ...extra,
            });
            if (!data?.ok) {
                ed?.showError?.(data?.error || "Click failed", data?.fix || null);
                return;
            }
            if (data.key) st.key = data.key;
            if (data.masks) st.masksId = data.masks;
            if (data.object) selectedObj = data.object;
            viewState.write({ key: st.key, masksId: st.masksId });
            if (data.mask_url) {
                maskImg.src = api.apiURL(data.mask_url);
                maskImg.hidden = false;
                empty.hidden = true;
            } else {
                setFrame(st.frame);
            }
            metaLabel.textContent = `Area ${(Number(data.area || 0) * 100).toFixed(1)}% · ${data.tracker_model || "SAM"}`;
        } catch (err) {
            ed?.showError?.(`Click error: ${err?.message || err}`);
        } finally {
            ed?.setBusy?.(false);
        }
    }

    async function doTrack() {
        const ref = clipRef();
        if (!ref.key && !ref.preview) { ed?.showError?.("No cached clip yet."); return; }
        if (!selectedObj) { ed?.showError?.("Pick a subject candidate or click on the frame first."); return; }
        ed?.clearError?.();
        ed?.setBusy?.(true, "Tracking full clip…", 5);

        // Poll lightweight status while route job runs (route jobs are not prompts)
        stopStatusPoll();
        statusPollActive = true;
        const pollTick = async () => {
            if (!statusPollActive) return;
            if (st.key) {
                try {
                    const q = `/c2c/body_mask/status?key=${encodeURIComponent(st.key)}${st.masksId ? `&masks=${encodeURIComponent(st.masksId)}` : ""}`;
                    const r = await api.fetchApi(q);
                    const d = await r.json();
                    if (statusPollActive && d?.ok && d.total_frames > 0) {
                        const pct = (Number(d.tracked_frames || 0) / Number(d.total_frames)) * 100;
                        ed?.setBusy?.(true, `Tracking ${d.tracked_frames}/${d.total_frames} frames…`, pct);
                    }
                } catch (_e) { /* ignore */ }
            }
            if (statusPollActive) statusPoll = setTimeout(pollTick, 700);
        };
        statusPoll = setTimeout(pollTick, 700);

        try {
            const { data } = await postJson("/c2c/body_mask/track", {
                ...ref,
                object: selectedObj,
                model: "auto",
            });
            if (!data?.ok) {
                ed?.showError?.(data?.error || "Track failed", data?.fix || null);
                return;
            }
            if (data.key) st.key = data.key;
            if (data.tracks?.[0]?.masks) st.masksId = data.tracks[0].masks;
            totalFrames = Number(data.total_frames || totalFrames);
            viewState.write({ key: st.key, masksId: st.masksId });
            healthStrip.update({
                area_per_frame: data.area_per_frame || [],
                iou_to_prev: data.iou_to_prev || [],
            });
            setFrame(st.frame);
            metaLabel.textContent = `${data.tracked_frames}/${data.total_frames} tracked${data.cancelled ? " (stopped)" : ""}`;
            ed?.setStatus?.(`Tracked ${data.tracked_frames}/${data.total_frames} frames (${data.tracker_model || "SAM"})`);
        } catch (err) {
            ed?.showError?.(`Track error: ${err?.message || err}`);
        } finally {
            stopStatusPoll();
            ed?.setBusy?.(false);
        }
    }

    async function restoreStatus() {
        if (!st.key) return;
        try {
            const q = `/c2c/body_mask/status?key=${encodeURIComponent(st.key)}${st.masksId ? `&masks=${encodeURIComponent(st.masksId)}` : ""}`;
            const r = await api.fetchApi(q);
            const d = await r.json();
            if (d?.ok) {
                if (d.masks) st.masksId = d.masks;
                if (d.total_frames) totalFrames = Number(d.total_frames);
                viewState.write({ masksId: st.masksId });
                metaLabel.textContent = `Restored ${d.tracked_frames || 0}/${totalFrames} (${d.tracker_model || d.model || ""})`;
                setFrame(st.frame);
            }
        } catch (_e) { /* ignore */ }
    }

    // Click on stage to add +/- point
    view.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.button !== 2) return;
        const rect = (baseImg.hidden ? view : baseImg).getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const nx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const ny = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const px = frameW > 0 ? nx * frameW : nx * rect.width;
        const py = frameH > 0 ? ny * frameH : ny * rect.height;
        const label = e.button === 2 ? 0 : st.clickMode;
        doClick({ x: px, y: py, label, id: selectedObj?.id || 1 });
    });
    view.addEventListener("contextmenu", (e) => e.preventDefault());

    const findBtn = button("Find Subjects", { onClick: () => doFind() });
    const trackBtn = button("Track Full Clip (Enter)", { primary: true, onClick: () => doTrack() });

    right.append(
        section("1 · Find Subjects", wordsInput, finderRow, findBtn, candsGrid),
        section("2 · Refine & Track", modeRow, onionRow, trackBtn),
    );

    const stopShuttle = () => { if (shuttleTimer) { clearTimeout(shuttleTimer); shuttleTimer = null; } };

    ed = openEditor({
        title: `${node.title || "Body-Mask"} — Prompt-Free Studio`,
        node,
        centre,
        right,
        windowMode: st.windowMode || "floating",
        hints: ["Click: +Include / Right-click: −Exclude", "J/K/L: Scrub", "O: Onion-skin", "Enter: Track", "F: Full", "Esc: Close"],
        onShuttle: (dir) => {
            stopShuttle();
            if (dir === 0) return;
            const stepShuttle = () => {
                const next = st.frame + dir;
                if (next < 0 || next >= totalFrames) { stopShuttle(); return; }
                setFrame(next);
                shuttleTimer = setTimeout(stepShuttle, 66);
            };
            shuttleTimer = setTimeout(stepShuttle, 66);
        },
        onStepFrame: (d) => { stopShuttle(); setFrame(st.frame + d); },
        onClickMode: (d) => setClickMode(d > 0 ? 1 : 0),
        onToggleOnion: () => {
            st.onionSkin = !st.onionSkin;
            viewState.write({ onionSkin: st.onionSkin });
            const cb = onionRow.querySelector("input[type='checkbox']");
            if (cb) cb.checked = st.onionSkin;
            setFrame(st.frame);
        },
        onPrimaryAction: () => doTrack(),
        onSave: () => true,
        onClose: () => {
            stopShuttle();
            stopStatusPoll();
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
        },
    });

    setFrame(st.frame);
    restoreStatus();
}

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    (__c2cLazyExtDef = {
        name: EXT_NAME,
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (nodeData?.name !== NODE_TYPE) return;
            const origMenu = nodeType.prototype.getExtraMenuOptions;
            nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
                const r = origMenu?.apply(this, arguments);
                options?.push?.({
                    content: "Open Body-Mask Studio (Prompt-Free Find & Track)",
                    callback: () => openBodyMaskStudio(this),
                });
                return r;
            };
        },
        nodeCreated(node) {
            if (node?.comfyClass !== NODE_TYPE) return;
            setTimeout(() => {
                if (!node.graph && !node.widgets) return;
                if (node.widgets?.some((w) => w?.name === "c2c_open_body_mask_studio")) return;
                const w = node.addWidget("button", "Body-Mask Studio", null, () => openBodyMaskStudio(node), { serialize: false });
                if (w) { w.name = "c2c_open_body_mask_studio"; w.label = "Body-Mask Studio"; w.serialize = false; }
                node.setDirtyCanvas?.(true, true);
            }, 70);
        },
    });
}
export const extensionDef = __c2cLazyExtDef;
