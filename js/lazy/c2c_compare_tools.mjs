/**
 * L9.589 U3.8 — Lazy UI tools for VideoComparerC2C:
 *   1. Per-frame Align B (`POST /c2c/compare/align`): aligns B to A on the current frame, renders
 *      the returned aligned frame while on that frame, uses the returned 1-frame `pair` ONLY with
 *      the returned `frame`, and reverts to the run's pair & raw B as soon as the user scrubs.
 *   2. Rub-through Erase / Restore brush + Save (`POST /c2c/compare/erase_save`): paints non-destructive
 *      strokes directly over A/B on the comparer canvas using the exact server kernel profile
 *      (core = d/2*(1 - s/200), sigma = (s/100)*d/8, hard below 0.25) and saves png8/png16/exr (+ layers).
 *   3. Server errors (`{ error: text }` on 400 / 410 / 413) displayed verbatim.
 *
 * Loaded lazily on the first `onExecuted` that carries `ui.c2c_ab[0].pair`.
 *
 * License: Apache-2.0
 */
import { api } from "../../../scripts/api.js";
import { ensureStyles } from "../c2c_ui/theme.js";
import {
    ALIGN_MODES,
    MAX_STROKES,
    SAVE_FORMATS,
    appendStrokePoint,
    brushProfile,
    buildAlignPayload,
    buildEraseSavePayload,
    canvasToImagePoint,
    extractErrorMessage,
    formatAlignMeasure,
    formatSavedFiles,
    resolveActivePair,
    startStroke,
    totalPointCount,
} from "./c2c_compare_tools_core.mjs";

const STYLE_ID = "c2c-vc-u3-v1";

const CSS = `
.c2c-vc-u3{flex:0 0 auto;display:flex;flex-direction:column;gap:4px;padding:5px 7px;box-sizing:border-box;
  border-top:1px solid var(--cu-edge,#2b2028);
  background:color-mix(in srgb,var(--cu-panel,#110e14) 96%,transparent);
  font:11px/1.3 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-ink,#f5f0f2);user-select:none}
.c2c-vc-u3 *{box-sizing:border-box}
.c2c-vc-u3[hidden],.c2c-vc-u3 [hidden]{display:none !important}
.c2c-vc-u3__row{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.c2c-vc-u3__sep{width:1px;height:16px;background:var(--cu-edge-strong,#3d2c36);margin:0 2px}
.c2c-vc-u3__btn{border:1px solid var(--cu-edge-strong,#3d2c36);border-radius:4px;padding:2px 7px;margin:0;
  background:var(--cu-raised,#18131b);color:var(--cu-ink-soft,#b8abb1);cursor:pointer;white-space:nowrap;
  font:600 10px/1.35 var(--cu-font-mono,monospace);transition:border-color .12s,color .12s,background .12s}
.c2c-vc-u3__btn:hover:not(:disabled){color:var(--cu-ink,#f5f0f2);border-color:var(--cu-accent,#f43f5e)}
.c2c-vc-u3__btn:disabled{opacity:.45;cursor:not-allowed}
.c2c-vc-u3__btn[aria-pressed="true"]{color:var(--cu-on-accent,#fff);
  border-color:color-mix(in srgb,var(--cu-accent,#f43f5e) 85%,transparent);
  background:color-mix(in srgb,var(--cu-accent,#f43f5e) 32%,var(--cu-sunken,#09070b))}
.c2c-vc-u3__btn--primary{border-color:color-mix(in srgb,var(--cu-accent,#f43f5e) 65%,var(--cu-edge-strong,#3d2c36));
  color:var(--cu-ink,#f5f0f2)}
.c2c-vc-u3__sel,.c2c-vc-u3__num,.c2c-vc-u3__txt{height:21px;padding:1px 5px;border-radius:4px;
  border:1px solid var(--cu-edge-strong,#3d2c36);background:var(--cu-sunken,#09070b);
  color:var(--cu-ink,#f5f0f2);font:500 10px/1.2 var(--cu-font-mono,monospace)}
.c2c-vc-u3__num{width:48px;text-align:right;font-variant-numeric:tabular-nums}
.c2c-vc-u3__txt{width:92px}
.c2c-vc-u3__lbl{display:inline-flex;align-items:center;gap:3px;font:600 9.5px/1.2 var(--cu-font-mono,monospace);
  color:var(--cu-ink-dim,#8e7f87)}
.c2c-vc-u3__lbl input[type="checkbox"]{margin:0;accent-color:var(--cu-accent,#f43f5e)}
.c2c-vc-u3__rub{display:inline-flex;flex-wrap:wrap;align-items:center;gap:4px}
.c2c-vc-u3__count{font:600 9.5px/1.2 var(--cu-font-mono,monospace);color:var(--cu-ink-dim,#8e7f87);
  font-variant-numeric:tabular-nums}
.c2c-vc-u3__status{display:flex;flex-wrap:wrap;align-items:center;gap:6px;padding:2px 6px;border-radius:4px;
  background:var(--cu-sunken,#09070b);border:1px solid var(--cu-edge,#2b2028);
  font:500 10px/1.35 var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#b8abb1);
  white-space:normal;overflow-wrap:anywhere}
.c2c-vc-u3__status.is-ok{color:var(--cu-ok,#52c48c);border-color:color-mix(in srgb,var(--cu-ok,#52c48c) 45%,var(--cu-edge,#2b2028))}
.c2c-vc-u3__status.is-warn{color:var(--cu-warn,#d4a65a);border-color:color-mix(in srgb,var(--cu-warn,#d4a65a) 55%,var(--cu-edge,#2b2028))}
.c2c-vc-u3__status.is-err{color:var(--cu-danger,#ff2a4b);border-color:color-mix(in srgb,var(--cu-danger,#ff2a4b) 65%,var(--cu-edge,#2b2028))}
.c2c-vc-u3__link{color:inherit;text-decoration:underline;cursor:pointer}
`;

function ensureToolStyles() {
    ensureStyles();
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

async function postJson(endpoint, payload) {
    const resp = await api.fetchApi(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    let data = null;
    try { data = await resp.json(); } catch (_e) {
        try { data = await resp.text(); } catch (_e2) { data = null; }
    }
    return { ok: resp.ok, status: resp.status, data };
}

export function createCompareTools({
    node,
    wrap,
    getFrame,
    getMode,
    getSizes,
    getSaveName,
    getAlignWidget,
    loadServerImage,
    onRedraw,
}) {
    ensureToolStyles();

    const st = {
        runPair: null,
        alignOverride: null,        // { pair, frame, mode, measure, message, aligned, srcB }
        rubEnabled: false,
        op: 1,                      // 1 = rub through, 0 = restore
        top: "A",                   // "A" | "B"
        d: 48,                      // diameter in px of A
        s: 35,                      // softness 0..100
        format: "png8",
        layers: false,
        name: "",
        nameTouched: false,
        alignMode: "shift",
        strokesByFrame: new Map(),  // frame -> [{ o, d, s, p }]
        activeStroke: null,
        activeFrame: 0,
        cursor: null,               // { u, v }
        maskDirty: true,
        maskFrame: -1,
        maskW: 0,
        maskH: 0,
        busy: false,
        alignTicket: 0,
        _maskC: null,
        _strokeC: null,
        _revealC: null,
    };

    const stopProp = (el) => {
        el.addEventListener("pointerdown", (e) => e.stopPropagation());
        el.addEventListener("keydown", (e) => e.stopPropagation());
    };

    const bar = document.createElement("div");
    bar.className = "c2c-vc-u3";
    bar.hidden = true;
    bar.setAttribute("role", "toolbar");
    bar.setAttribute("aria-label", "Video Comparer align and rub-through save tools");

    const row = document.createElement("div");
    row.className = "c2c-vc-u3__row";

    // ── Align B group ──
    const alignSel = document.createElement("select");
    alignSel.className = "c2c-vc-u3__sel";
    alignSel.title = "Alignment transform for Align B";
    alignSel.dataset.u3Role = "align-mode";
    for (const m of ALIGN_MODES) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        alignSel.appendChild(opt);
    }
    alignSel.value = st.alignMode;
    stopProp(alignSel);
    alignSel.addEventListener("change", () => { st.alignMode = alignSel.value; });

    const alignBtn = document.createElement("button");
    alignBtn.type = "button";
    alignBtn.className = "c2c-vc-u3__btn";
    alignBtn.dataset.u3Role = "align-run";
    alignBtn.textContent = "Align B";
    alignBtn.title = "Align B to A on the current frame (reverts to run pair when you scrub)";
    stopProp(alignBtn);

    const alignResetBtn = document.createElement("button");
    alignResetBtn.type = "button";
    alignResetBtn.className = "c2c-vc-u3__btn";
    alignResetBtn.dataset.u3Role = "align-reset";
    alignResetBtn.textContent = "Reset align";
    alignResetBtn.hidden = true;
    stopProp(alignResetBtn);

    const sep = document.createElement("span");
    sep.className = "c2c-vc-u3__sep";

    // ── Rub toggle ──
    const rubToggle = document.createElement("button");
    rubToggle.type = "button";
    rubToggle.className = "c2c-vc-u3__btn";
    rubToggle.dataset.u3Role = "rub-toggle";
    rubToggle.setAttribute("aria-pressed", "false");
    rubToggle.textContent = "Rub";
    rubToggle.title = "Paint rub-through strokes directly on the canvas to reveal A/B and save";
    stopProp(rubToggle);

    // ── Rub sub-controls ──
    const rubGroup = document.createElement("div");
    rubGroup.className = "c2c-vc-u3__rub";
    rubGroup.hidden = true;

    const opRubBtn = document.createElement("button");
    opRubBtn.type = "button";
    opRubBtn.className = "c2c-vc-u3__btn";
    opRubBtn.dataset.u3Role = "op-rub";
    opRubBtn.textContent = "Erase";
    opRubBtn.title = "Rub through top layer to reveal bottom (Alt temporarily flips; X toggles)";
    stopProp(opRubBtn);

    const opRestBtn = document.createElement("button");
    opRestBtn.type = "button";
    opRestBtn.className = "c2c-vc-u3__btn";
    opRestBtn.dataset.u3Role = "op-restore";
    opRestBtn.textContent = "Restore";
    opRestBtn.title = "Restore top layer pixels (X toggles)";
    stopProp(opRestBtn);

    const topBtn = document.createElement("button");
    topBtn.type = "button";
    topBtn.className = "c2c-vc-u3__btn";
    topBtn.dataset.u3Role = "top-toggle";
    topBtn.textContent = "Top: A";
    topBtn.title = "Which image sits on top before rubbing (A or B)";
    stopProp(topBtn);

    const sizeLbl = document.createElement("label");
    sizeLbl.className = "c2c-vc-u3__lbl";
    sizeLbl.textContent = "Size";
    const sizeInp = document.createElement("input");
    sizeInp.type = "number";
    sizeInp.className = "c2c-vc-u3__num";
    sizeInp.dataset.u3Role = "brush-d";
    sizeInp.min = "2";
    sizeInp.max = "1024";
    sizeInp.step = "4";
    sizeInp.value = String(st.d);
    sizeInp.title = "Brush diameter in pixels of A ([ / ] keys adjust)";
    stopProp(sizeInp);
    sizeInp.addEventListener("change", () => {
        st.d = Math.max(2, Math.min(1024, Number(sizeInp.value) || 48));
        sizeInp.value = String(st.d);
        onRedraw?.();
    });
    sizeLbl.appendChild(sizeInp);

    const softLbl = document.createElement("label");
    softLbl.className = "c2c-vc-u3__lbl";
    softLbl.textContent = "Soft";
    const softInp = document.createElement("input");
    softInp.type = "number";
    softInp.className = "c2c-vc-u3__num";
    softInp.dataset.u3Role = "brush-s";
    softInp.min = "0";
    softInp.max = "100";
    softInp.step = "5";
    softInp.value = String(st.s);
    softInp.title = "Softness 0–100 (hard edge when sigma < 0.25 px)";
    stopProp(softInp);
    softInp.addEventListener("change", () => {
        st.s = Math.max(0, Math.min(100, Number(softInp.value) || 0));
        softInp.value = String(st.s);
        onRedraw?.();
    });
    softLbl.appendChild(softInp);

    const undoBtn = document.createElement("button");
    undoBtn.type = "button";
    undoBtn.className = "c2c-vc-u3__btn";
    undoBtn.dataset.u3Role = "rub-undo";
    undoBtn.textContent = "Undo";
    undoBtn.title = "Undo last stroke on this frame (Ctrl+Z)";
    stopProp(undoBtn);

    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "c2c-vc-u3__btn";
    clearBtn.dataset.u3Role = "rub-clear";
    clearBtn.textContent = "Clear";
    clearBtn.title = "Clear all strokes on this frame";
    stopProp(clearBtn);

    const countEl = document.createElement("span");
    countEl.className = "c2c-vc-u3__count";
    countEl.dataset.u3Role = "stroke-count";

    const fmtSel = document.createElement("select");
    fmtSel.className = "c2c-vc-u3__sel";
    fmtSel.dataset.u3Role = "save-format";
    fmtSel.title = "Output file format";
    for (const f of SAVE_FORMATS) {
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = f;
        fmtSel.appendChild(opt);
    }
    fmtSel.value = st.format;
    stopProp(fmtSel);
    fmtSel.addEventListener("change", () => { st.format = fmtSel.value; });

    const layersLbl = document.createElement("label");
    layersLbl.className = "c2c-vc-u3__lbl";
    const layersChk = document.createElement("input");
    layersChk.type = "checkbox";
    layersChk.dataset.u3Role = "save-layers";
    layersChk.checked = st.layers;
    stopProp(layersChk);
    layersChk.addEventListener("change", () => { st.layers = Boolean(layersChk.checked); });
    layersLbl.append(layersChk, document.createTextNode("Layers"));

    const nameInp = document.createElement("input");
    nameInp.type = "text";
    nameInp.className = "c2c-vc-u3__txt";
    nameInp.dataset.u3Role = "save-name";
    nameInp.placeholder = "save name";
    nameInp.title = "Base filename for saved image(s)";
    stopProp(nameInp);
    nameInp.addEventListener("input", () => {
        st.name = nameInp.value;
        st.nameTouched = true;
    });

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "c2c-vc-u3__btn c2c-vc-u3__btn--primary";
    saveBtn.dataset.u3Role = "save-run";
    saveBtn.textContent = "Save";
    saveBtn.title = "Composite strokes on full-precision source frames and save to output folder";
    stopProp(saveBtn);

    rubGroup.append(opRubBtn, opRestBtn, topBtn, sizeLbl, softLbl, undoBtn, clearBtn, countEl, fmtSel, layersLbl, nameInp, saveBtn);
    row.append(alignSel, alignBtn, alignResetBtn, sep, rubToggle, rubGroup);

    const statusEl = document.createElement("div");
    statusEl.className = "c2c-vc-u3__status";
    statusEl.dataset.u3Role = "status";
    statusEl.hidden = true;

    bar.append(row, statusEl);
    wrap.appendChild(bar);

    const currentFrame = () => Math.max(0, Number(getFrame?.() ?? 0) | 0);
    const strokesFor = (frame) => {
        const f = Math.max(0, Number(frame) | 0);
        let arr = st.strokesByFrame.get(f);
        if (!arr) { arr = []; st.strokesByFrame.set(f, arr); }
        return arr;
    };

    const setStatus = (kind, text, links = null, tooltip = "") => {
        statusEl.replaceChildren?.();
        if (!statusEl.replaceChildren) statusEl.children.length = 0;
        statusEl.classList.remove("is-ok", "is-warn", "is-err");
        if (!text && !(links && links.length)) {
            statusEl.hidden = true;
            statusEl.title = "";
            return;
        }
        statusEl.hidden = false;
        if (kind) statusEl.classList.add(kind);
        statusEl.title = tooltip || text || "";
        if (text) {
            const sp = document.createElement("span");
            sp.textContent = text;
            statusEl.appendChild(sp);
        }
        if (Array.isArray(links)) {
            for (const item of links) {
                const a = document.createElement("a");
                a.className = "c2c-vc-u3__link";
                a.href = item.url;
                a.target = "_blank";
                a.rel = "noopener";
                a.textContent = item.filename;
                a.addEventListener("pointerdown", (e) => e.stopPropagation());
                statusEl.appendChild(a);
            }
        }
    };

    const syncControls = () => {
        const mode = String(getMode?.() ?? "wipe");
        const visible = Boolean(st.runPair && mode !== "synced_player");
        bar.hidden = !visible;
        const f = currentFrame();
        const alignedHere = Boolean(st.alignOverride && Number(st.alignOverride.frame) === f);
        alignResetBtn.hidden = !alignedHere;
        rubToggle.setAttribute("aria-pressed", String(st.rubEnabled));
        rubGroup.hidden = !st.rubEnabled;
        opRubBtn.setAttribute("aria-pressed", String(st.op === 1));
        opRestBtn.setAttribute("aria-pressed", String(st.op === 0));
        topBtn.textContent = `Top: ${st.top}`;
        const list = strokesFor(f);
        countEl.textContent = `${list.length}/${MAX_STROKES}`;
        countEl.title = `${list.length} / ${MAX_STROKES} strokes · ${totalPointCount(list)} points`;
        undoBtn.disabled = st.busy || list.length === 0;
        clearBtn.disabled = st.busy || list.length === 0;
        alignBtn.disabled = st.busy || !st.runPair;
        saveBtn.disabled = st.busy || !st.runPair;
    };

    rubToggle.addEventListener("click", (e) => {
        e.stopPropagation();
        st.rubEnabled = !st.rubEnabled;
        st.cursor = null;
        st.maskDirty = true;
        syncControls();
        onRedraw?.();
    });
    opRubBtn.addEventListener("click", (e) => { e.stopPropagation(); st.op = 1; syncControls(); onRedraw?.(); });
    opRestBtn.addEventListener("click", (e) => { e.stopPropagation(); st.op = 0; syncControls(); onRedraw?.(); });
    topBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        st.top = st.top === "A" ? "B" : "A";
        syncControls();
        onRedraw?.();
    });
    undoBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const list = strokesFor(currentFrame());
        if (!list.length) return;
        list.pop();
        st.maskDirty = true;
        syncControls();
        onRedraw?.();
    });
    clearBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const list = strokesFor(currentFrame());
        if (!list.length) return;
        list.length = 0;
        st.maskDirty = true;
        syncControls();
        onRedraw?.();
    });
    alignResetBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        st.alignOverride = null;
        setStatus("", "");
        syncControls();
        onRedraw?.();
    });

    const runAlign = async () => {
        if (!st.runPair || st.busy) return;
        const f = currentFrame();
        const ticket = ++st.alignTicket;
        st.busy = true;
        syncControls();
        setStatus("", `Aligning B (${st.alignMode}) on f${f}…`);
        try {
            const payload = buildAlignPayload({ pair: st.runPair, mode: st.alignMode, frame: f });
            const res = await postJson("/c2c/compare/align", payload);
            if (ticket !== st.alignTicket) return;
            if (!res.ok) {
                setStatus("is-err", extractErrorMessage(res.status, res.data));
                return;
            }
            const data = res.data || {};
            const fmt = formatAlignMeasure(data);
            if (data.aligned && data.pair && data.b?.filename) {
                const loaded = await loadServerImage({ ...data.b, kind: "image" });
                if (ticket !== st.alignTicket) return;
                // Only apply if user is still on the returned frame (1-frame pair reverts on scrub)
                if (currentFrame() === Number(data.frame ?? f)) {
                    st.alignOverride = {
                        pair: data.pair,
                        frame: Number(data.frame ?? f),
                        mode: st.alignMode,
                        measure: data.measure || null,
                        message: data.message || "",
                        aligned: true,
                        srcB: loaded,
                    };
                }
            }
            setStatus(fmt.warn ? "is-warn" : "is-ok", fmt.summary, null, fmt.tooltip);
        } catch (err) {
            setStatus("is-err", String(err?.message || err || "Align failed"));
        } finally {
            st.busy = false;
            syncControls();
            onRedraw?.();
        }
    };

    const runSave = async () => {
        if (!st.runPair || st.busy) return;
        const f = currentFrame();
        const active = resolveActivePair(st.runPair, st.alignOverride, f);
        st.busy = true;
        syncControls();
        setStatus("", "Saving…");
        try {
            const payload = buildEraseSavePayload({
                pair: active.pair,
                frame: active.frame,
                top: st.top,
                strokes: strokesFor(f),
                format: st.format,
                layers: st.layers,
                name: st.name,
            });
            const res = await postJson("/c2c/compare/erase_save", payload);
            if (!res.ok) {
                setStatus("is-err", extractErrorMessage(res.status, res.data));
                return;
            }
            const urlFn = (p) => (typeof api?.apiURL === "function" ? api.apiURL(p) : p);
            const saved = formatSavedFiles(res.data, urlFn);
            setStatus("is-ok", saved.text, saved.links);
        } catch (err) {
            setStatus("is-err", String(err?.message || err || "Save failed"));
        } finally {
            st.busy = false;
            syncControls();
        }
    };

    alignBtn.addEventListener("click", (e) => { e.stopPropagation(); runAlign(); });
    saveBtn.addEventListener("click", (e) => { e.stopPropagation(); runSave(); });

    const ensureOffscreen = (cw, ch) => {
        const make = (c) => {
            const el = c || document.createElement("canvas");
            if (el.width !== cw || el.height !== ch) { el.width = cw; el.height = ch; }
            return el;
        };
        st._maskC = make(st._maskC);
        st._strokeC = make(st._strokeC);
        st._revealC = make(st._revealC);
    };

    const rebuildMask = (cw, ch, frame, imgW, imgH) => {
        ensureOffscreen(cw, ch);
        const mctx = st._maskC.getContext("2d");
        const sctx = st._strokeC.getContext("2d");
        mctx.clearRect(0, 0, cw, ch);
        const sx = cw / Math.max(1, imgW);
        const sy = ch / Math.max(1, imgH);
        const sc = (sx + sy) * 0.5;
        const list = strokesFor(frame);
        for (const stroke of list) {
            const p = stroke.p || [];
            if (p.length < 2) continue;
            const prof = brushProfile(stroke.d, stroke.s);
            const drawDiam = Math.max(1, (prof.hard ? prof.d : Math.max(1, prof.core * 2)) * sc);
            sctx.clearRect(0, 0, cw, ch);
            sctx.save();
            if (!prof.hard && prof.sigma * sc >= 0.25) {
                sctx.filter = `blur(${(prof.sigma * sc).toFixed(2)}px)`;
            }
            sctx.strokeStyle = "#ffffff";
            sctx.fillStyle = "#ffffff";
            sctx.lineWidth = drawDiam;
            sctx.lineCap = "round";
            sctx.lineJoin = "round";
            if (p.length === 2) {
                sctx.beginPath();
                sctx.arc(p[0] * sx, p[1] * sy, drawDiam / 2, 0, Math.PI * 2);
                sctx.fill();
            } else {
                sctx.beginPath();
                sctx.moveTo(p[0] * sx, p[1] * sy);
                for (let i = 2; i + 1 < p.length; i += 2) {
                    sctx.lineTo(p[i] * sx, p[i + 1] * sy);
                }
                sctx.stroke();
            }
            sctx.restore();
            mctx.save();
            mctx.globalCompositeOperation = stroke.o ? "source-over" : "destination-out";
            mctx.drawImage(st._strokeC, 0, 0);
            mctx.restore();
        }
        st.maskDirty = false;
        st.maskFrame = frame;
        st.maskW = cw;
        st.maskH = ch;
    };

    const controller = {
        bar,
        state: st,
        isRubActive: () => Boolean(st.runPair && st.rubEnabled && String(getMode?.() ?? "") !== "synced_player"),
        activeB: (rawB, frame) => {
            const f = Math.max(0, Number(frame) | 0);
            if (st.alignOverride?.srcB && Number(st.alignOverride.frame) === f) return st.alignOverride.srcB;
            return rawB;
        },
        activePair: (frame) => resolveActivePair(st.runPair, st.alignOverride, frame ?? currentFrame()),
        syncFromWidgets: () => {
            const aw = String(getAlignWidget?.() ?? "");
            if (ALIGN_MODES.includes(aw)) {
                st.alignMode = aw;
                alignSel.value = aw;
            }
            if (!st.nameTouched) {
                const sn = String(getSaveName?.() ?? "");
                if (sn) { st.name = sn; nameInp.value = sn; }
            }
        },
        onRun: (ab) => {
            const nextPair = ab?.pair ? String(ab.pair) : null;
            const changed = nextPair !== st.runPair;
            st.runPair = nextPair;
            st.alignTicket += 1;
            st.alignOverride = null;
            if (changed) {
                st.strokesByFrame.clear();
                st.activeStroke = null;
                st.maskDirty = true;
                setStatus("", "");
                const sizes = getSizes?.() || {};
                if (sizes.w > 0) {
                    st.d = Math.round(Math.max(16, Math.min(128, sizes.w * 0.08)));
                    sizeInp.value = String(st.d);
                }
            }
            if (!st.nameTouched) {
                const sn = typeof ab?.save_name === "string" && ab.save_name ? ab.save_name : String(getSaveName?.() ?? "");
                st.name = sn;
                nameInp.value = sn;
            }
            const aw = String(getAlignWidget?.() ?? "");
            if (ALIGN_MODES.includes(aw)) {
                st.alignMode = aw;
                alignSel.value = aw;
            }
            if (!nextPair) st.rubEnabled = false;
            syncControls();
        },
        onFrameChange: (frame) => {
            const f = Math.max(0, Number(frame) | 0);
            // Critical U3.8 rule: the aligned pair holds ONE frame — revert to runPair on scrub!
            if (st.alignOverride && Number(st.alignOverride.frame) !== f) {
                st.alignOverride = null;
                setStatus("", "");
            }
            if (st.maskFrame !== f) st.maskDirty = true;
            syncControls();
        },
        onModeChange: () => {
            syncControls();
        },
        drawRub: (ctx, a, b, cw, ch, frame) => {
            const sizes = getSizes?.() || {};
            const imgW = sizes.w || a?.w || cw;
            const imgH = sizes.h || a?.h || ch;
            const f = Math.max(0, Number(frame) | 0);
            if (st.maskDirty || st.maskFrame !== f || st.maskW !== cw || st.maskH !== ch) {
                rebuildMask(cw, ch, f, imgW, imgH);
            }
            const topSrc = st.top === "A" ? a : b;
            const botSrc = st.top === "A" ? b : a;
            if (topSrc?.el) ctx.drawImage(topSrc.el, 0, 0, cw, ch);
            if (botSrc?.el && strokesFor(f).length > 0) {
                const rctx = st._revealC.getContext("2d");
                rctx.clearRect(0, 0, cw, ch);
                rctx.globalCompositeOperation = "source-over";
                rctx.drawImage(botSrc.el, 0, 0, cw, ch);
                rctx.globalCompositeOperation = "destination-in";
                rctx.drawImage(st._maskC, 0, 0);
                rctx.globalCompositeOperation = "source-over";
                ctx.drawImage(st._revealC, 0, 0);
            }
            if (st.cursor) {
                const sc = ((cw / Math.max(1, imgW)) + (ch / Math.max(1, imgH))) * 0.5;
                const prof = brushProfile(st.d, st.s);
                const cx = st.cursor.u * cw;
                const cy = st.cursor.v * ch;
                const rOuter = Math.max(2, prof.radius * sc);
                ctx.save();
                ctx.strokeStyle = st.op ? "#f43f5e" : "#52c48c";
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
                ctx.stroke();
                if (!prof.hard && prof.core * sc >= 1.5) {
                    ctx.setLineDash([3, 3]);
                    ctx.strokeStyle = "rgba(255,255,255,0.65)";
                    ctx.lineWidth = 1;
                    ctx.beginPath();
                    ctx.arc(cx, cy, prof.core * sc, 0, Math.PI * 2);
                    ctx.stroke();
                }
                ctx.restore();
            }
        },
        handlePointerDown: (e, cvs) => {
            if (!controller.isRubActive() || e.button !== 0) return false;
            const r = cvs.getBoundingClientRect();
            const u = (e.clientX - r.left) / Math.max(1, r.width);
            const v = (e.clientY - r.top) / Math.max(1, r.height);
            const sizes = getSizes?.() || {};
            const [ix, iy] = canvasToImagePoint(u, v, sizes.w || r.width, sizes.h || r.height);
            const f = currentFrame();
            const list = strokesFor(f);
            const op = e.altKey ? (1 - st.op) : st.op;
            const res = startStroke(list, { o: op, d: st.d, s: st.s, x: ix, y: iy });
            if (!res.ok) {
                setStatus("is-warn", res.reason);
                return true;
            }
            list.push(res.stroke);
            st.activeStroke = res.stroke;
            st.activeFrame = f;
            st.cursor = { u, v };
            st.maskDirty = true;
            try { cvs.setPointerCapture?.(e.pointerId); } catch (_e) { /* ignore */ }
            cvs.focus?.();
            syncControls();
            onRedraw?.();
            return true;
        },
        handlePointerMove: (e, cvs) => {
            if (!controller.isRubActive()) return false;
            const r = cvs.getBoundingClientRect();
            const u = (e.clientX - r.left) / Math.max(1, r.width);
            const v = (e.clientY - r.top) / Math.max(1, r.height);
            st.cursor = { u, v };
            if (st.activeStroke) {
                const sizes = getSizes?.() || {};
                const [ix, iy] = canvasToImagePoint(u, v, sizes.w || r.width, sizes.h || r.height);
                const list = strokesFor(st.activeFrame);
                const minDist = Math.max(1.0, st.d * 0.08);
                const res = appendStrokePoint(list, st.activeStroke, ix, iy, minDist);
                if (res.capped && res.reason) setStatus("is-warn", res.reason);
                if (res.added) st.maskDirty = true;
            }
            onRedraw?.();
            return Boolean(st.activeStroke);
        },
        handlePointerUp: () => {
            if (!st.activeStroke) return false;
            st.activeStroke = null;
            syncControls();
            onRedraw?.();
            return true;
        },
        handlePointerLeave: () => {
            if (!st.cursor) return;
            st.cursor = null;
            onRedraw?.();
        },
        handleKeyDown: (e) => {
            if (!controller.isRubActive()) return false;
            if (e.key === "[") {
                st.d = Math.max(2, Math.round(st.d * 0.85));
                sizeInp.value = String(st.d);
                onRedraw?.();
                e.preventDefault();
                return true;
            }
            if (e.key === "]") {
                st.d = Math.min(1024, Math.round(st.d * 1.18) + 1);
                sizeInp.value = String(st.d);
                onRedraw?.();
                e.preventDefault();
                return true;
            }
            if (e.key === "x" || e.key === "X") {
                st.op = 1 - st.op;
                syncControls();
                onRedraw?.();
                e.preventDefault();
                return true;
            }
            if ((e.ctrlKey || e.metaKey) && String(e.key).toLowerCase() === "z") {
                const list = strokesFor(currentFrame());
                if (list.length) {
                    list.pop();
                    st.maskDirty = true;
                    syncControls();
                    onRedraw?.();
                }
                e.preventDefault();
                return true;
            }
            return false;
        },
        runAlign,
        runSave,
        destroy: () => {
            st.alignTicket += 1;
            st.alignOverride = null;
            st.strokesByFrame.clear();
            st._maskC = null;
            st._strokeC = null;
            st._revealC = null;
            bar.remove?.();
        },
    };
    return controller;
}
