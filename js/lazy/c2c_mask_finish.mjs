/**
 * js/lazy/c2c_mask_finish.mjs — Lazy-loaded Interactive Popover for C2C Universal Mask Finish.
 *
 * Allows switching ANY node with a MASK input/output between:
 *   - pass_through (Original)
 *   - hard_binary (Strict 0.0 / 1.0 threshold — eliminates fuzzy gray halo bleed in H3/Wan/Viggle/Qwen/Flux)
 *   - soft (32-bit float smooth antialiased Gaussian edge)
 *   - core_hard_edge_soft (Solid 1.0 interior core + controlled soft feather border)
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const POP_STYLE_ID = "c2c-mask-finish-pop-v2";
let _pop = null;
let _backendStatus = null; // null = unchecked, true = active, false = pending backend hook

const MODES = [
    { id: "pass_through", label: "Original", tip: "Bit-identical pass-through (no change)" },
    { id: "hard_binary", label: "Hard Binary", tip: "Strict 0 / 1 threshold — zero gray halo bleed for H3 / Wan / Latent / Inpaint" },
    { id: "soft", label: "Soft", tip: "32-bit float antialiased Gaussian feather edge for VFX comp" },
    { id: "core_hard_edge_soft", label: "Core + Soft", tip: "Solid 1.0 interior core with smooth soft border" },
];

const PRESETS = [
    { label: "H3 / Latent Hard", cfg: { mode: "hard_binary", threshold: 0.5, expand_px: 0, feather_px: 0, invert: false } },
    { label: "Tight Cut (-1px)", cfg: { mode: "hard_binary", threshold: 0.65, expand_px: -1, feather_px: 0, invert: false } },
    { label: "Soft Comp (4px)", cfg: { mode: "soft", threshold: 0.5, expand_px: 0, feather_px: 4, invert: false } },
    { label: "Core + 3px Edge", cfg: { mode: "core_hard_edge_soft", threshold: 0.5, expand_px: 0, feather_px: 3, invert: false } },
];

function ensurePopStyles() {
    if (typeof document === "undefined" || document.getElementById(POP_STYLE_ID)) return;
    const old = document.getElementById("c2c-mask-finish-pop-v1");
    if (old) old.remove();
    const s = document.createElement("style");
    s.id = POP_STYLE_ID;
    s.textContent = `
.c2c-mf-pop{position:fixed;z-index:99999;width:380px;padding:14px 16px;border-radius:11px;box-sizing:border-box;
  background:var(--cu-ground);border:1.5px solid var(--cu-accent);box-shadow:0 18px 44px rgba(0,0,0,.85),0 0 26px rgba(225, 29, 72,.28);
  color:var(--cu-ink);font:500 12.5px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
.c2c-mf-pop__hdr{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:11px}
.c2c-mf-pop__title{font:700 12.5px/1.2 ui-monospace,monospace;letter-spacing:.04em;text-transform:uppercase;color:var(--cu-ink)}
.c2c-mf-pop__node{font:500 11px/1.25 ui-monospace,monospace;color:var(--cu-ink-soft);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.c2c-mf-pop__x{border:0;background:transparent;color:var(--cu-ink-soft);cursor:pointer;font-size:16px;padding:2px 6px;border-radius:4px}
.c2c-mf-pop__x:hover{color:var(--cu-on-accent);background:rgba(255,255,255,.08)}
.c2c-mf-pop__sec{display:flex;flex-direction:column;gap:6px;margin-bottom:11px}
.c2c-mf-pop__lbl{font:700 11px/1 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.05em;color:var(--cu-ink-soft)}
.c2c-mf-pop__seg{display:grid;grid-template-columns:repeat(4,1fr);gap:5px}
.c2c-mf-pop__seg3{display:grid;grid-template-columns:repeat(3,1fr);gap:5px}
.c2c-mf-pop__row{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.c2c-mf-pop__btn{padding:7px 8px;border-radius:6px;cursor:pointer;font:600 11.5px/1.2 system-ui,sans-serif;
  border:1px solid var(--cu-edge-strong);background:var(--cu-raised);color:var(--cu-ink);text-align:center;transition:all .12s}
.c2c-mf-pop__btn:hover{border-color:var(--cu-accent);background:rgba(225, 29, 72,.26);color:var(--cu-on-accent)}
.c2c-mf-pop__btn.is-active{border-color:var(--cu-danger);background:rgba(255,42,85,.28);color:var(--cu-on-accent);box-shadow:0 0 10px rgba(255,42,85,.28)}
.c2c-mf-pop__btn--soft.is-active{border-color:var(--cu-accent);background:rgba(225, 29, 72,.34);color:var(--cu-on-accent);box-shadow:0 0 10px rgba(225, 29, 72,.3)}
.c2c-mf-pop__slider{display:grid;grid-template-columns:92px 1fr 48px;align-items:center;gap:8px;margin-bottom:8px}
.c2c-mf-pop__slider input[type=range]{width:100%;height:6px;accent-color:var(--cu-accent);cursor:pointer}
.c2c-mf-pop__val{font:700 12px ui-monospace,monospace;text-align:right;color:var(--cu-ink)}
.c2c-mf-pop__chk{display:flex;align-items:center;gap:7px;cursor:pointer;font-size:12px;color:var(--cu-ink)}
.c2c-mf-pop__chk input{width:15px;height:15px;accent-color:var(--cu-danger);cursor:pointer}
.c2c-mf-pop__foot{display:flex;align-items:center;justify-content:space-between;gap:8px;padding-top:8px;
  border-top:1px solid var(--cu-edge);font:600 11px/1.3 ui-monospace,monospace;color:var(--cu-ink-soft)}
.c2c-mf-pop__ok{color:var(--cu-ok)}
.c2c-mf-pop__warn{color:var(--cu-warn)}
`;
    document.head.appendChild(s);
}

async function checkBackendHook() {
    if (_backendStatus !== null) return _backendStatus;
    try {
        const r = await api.fetchApi("/c2c/mask_finish/config");
        if (r.ok) {
            const j = await r.json().catch(() => ({}));
            _backendStatus = Boolean(j?.installed ?? true);
            return _backendStatus;
        }
    } catch (_) { /* ignore */ }
    _backendStatus = false;
    return false;
}

export function closeMaskFinishPopover() {
    if (_pop) {
        _pop.remove();
        _pop = null;
    }
    document.removeEventListener("pointerdown", onOutsidePointer, true);
    document.removeEventListener("keydown", onEscKey, true);
}

function onOutsidePointer(e) {
    if (_pop && !_pop.contains(e.target)) closeMaskFinishPopover();
}

function onEscKey(e) {
    if (e.key === "Escape") closeMaskFinishPopover();
}

export function openMaskFinishPopover(node, clientX, clientY, helpers) {
    ensurePopStyles();
    closeMaskFinishPopover();

    const { nodeMaskSlots, readMaskFinish, writeMaskFinish } = helpers;
    const slots = nodeMaskSlots(node);
    let state = readMaskFinish(node);

    const pop = document.createElement("div");
    pop.className = "c2c-mf-pop";
    pop.addEventListener("pointerdown", (e) => e.stopPropagation());

    // Header
    const hdr = document.createElement("div");
    hdr.className = "c2c-mf-pop__hdr";
    const hLeft = document.createElement("div");
    hLeft.style.cssText = "display:flex;flex-direction:column;min-width:0;gap:1px";
    const title = document.createElement("span");
    title.className = "c2c-mf-pop__title";
    title.textContent = "C2C Mask Finish (32-bit Float)";
    const nodeLbl = document.createElement("span");
    nodeLbl.className = "c2c-mf-pop__node";
    nodeLbl.textContent = `${node.title || node.type} #${node.id} · ${slots.hasIn && slots.hasOut ? "IN + OUT" : (slots.hasOut ? "OUT" : "IN")}`;
    hLeft.append(title, nodeLbl);
    const xBtn = document.createElement("button");
    xBtn.type = "button";
    xBtn.className = "c2c-mf-pop__x";
    xBtn.textContent = "✕";
    xBtn.onclick = closeMaskFinishPopover;
    hdr.append(hLeft, xBtn);
    pop.appendChild(hdr);

    // Mode selector
    const secMode = document.createElement("div");
    secMode.className = "c2c-mf-pop__sec";
    secMode.innerHTML = `<span class="c2c-mf-pop__lbl">Edge Mode</span>`;
    const modeGrid = document.createElement("div");
    modeGrid.className = "c2c-mf-pop__seg";
    const modeBtns = [];
    for (const m of MODES) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-mf-pop__btn" + (m.id === "soft" ? " c2c-mf-pop__btn--soft" : "");
        b.textContent = m.label;
        b.title = m.tip;
        b.dataset.id = m.id;
        b.onclick = () => {
            state.mode = m.id;
            if (m.id === "pass_through") {
                // Original = 100% untouched node mask (clear any leftover threshold/expand/feather/invert!)
                state.threshold = 0.5;
                state.expand_px = 0;
                state.feather_px = 0;
                state.invert = false;
            } else if (m.id === "soft" && state.feather_px <= 0) {
                state.feather_px = 3;
            } else if (m.id === "core_hard_edge_soft" && state.feather_px <= 0) {
                state.feather_px = 3;
            } else if (m.id === "hard_binary") {
                state.feather_px = 0;
            }
            commit();
        };
        modeGrid.appendChild(b);
        modeBtns.push(b);
    }
    secMode.appendChild(modeGrid);
    pop.appendChild(secMode);

    // Quick VFX presets
    const secPre = document.createElement("div");
    secPre.className = "c2c-mf-pop__sec";
    secPre.innerHTML = `<span class="c2c-mf-pop__lbl">Quick VFX Presets</span>`;
    const preRow = document.createElement("div");
    preRow.className = "c2c-mf-pop__row";
    for (const p of PRESETS) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-mf-pop__btn";
        b.textContent = p.label;
        b.onclick = () => {
            state = { ...state, ...p.cfg };
            commit();
        };
        preRow.appendChild(b);
    }
    secPre.appendChild(preRow);
    pop.appendChild(secPre);

    // Apply To (output / input / both)
    const secApp = document.createElement("div");
    secApp.className = "c2c-mf-pop__sec";
    secApp.innerHTML = `<span class="c2c-mf-pop__lbl">Apply To Slot</span>`;
    const appGrid = document.createElement("div");
    appGrid.className = "c2c-mf-pop__seg3";
    const appBtns = [];
    for (const [id, lbl] of [["output", "MASK Output"], ["input", "MASK Input"], ["both", "Both"]]) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-mf-pop__btn c2c-mf-pop__btn--soft";
        b.textContent = lbl;
        b.dataset.id = id;
        b.onclick = () => { state.apply_to = id; commit(); };
        appGrid.appendChild(b);
        appBtns.push(b);
    }
    secApp.appendChild(appGrid);
    pop.appendChild(secApp);

    // Sliders
    const mkSlider = (label, min, max, step, fmt, get, set) => {
        const row = document.createElement("div");
        row.className = "c2c-mf-pop__slider";
        const l = document.createElement("span");
        l.className = "c2c-mf-pop__lbl";
        l.textContent = label;
        const inp = document.createElement("input");
        inp.type = "range";
        inp.min = String(min);
        inp.max = String(max);
        inp.step = String(step);
        const val = document.createElement("span");
        val.className = "c2c-mf-pop__val";
        inp.oninput = () => {
            set(Number(inp.value));
            val.textContent = fmt(get());
            commit(false);
        };
        row.append(l, inp, val);
        return {
            row,
            labelEl: l,
            inputEl: inp,
            sync: () => {
                inp.value = String(get());
                val.textContent = fmt(get());
            },
        };
    };

    const sThr = mkSlider("Threshold", 0, 1, 0.01, (v) => v.toFixed(2), () => state.threshold, (v) => { state.threshold = v; });
    const sExp = mkSlider("Expand px", -32, 32, 1, (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`, () => state.expand_px, (v) => { state.expand_px = Math.round(v); });
    const sFth = mkSlider("Feather px", 0, 32, 0.5, (v) => v.toFixed(1), () => state.feather_px, (v) => { state.feather_px = v; });

    const invRow = document.createElement("div");
    invRow.className = "c2c-mf-pop__row";
    invRow.style.margin = "4px 0 8px";
    const invLbl = document.createElement("label");
    invLbl.className = "c2c-mf-pop__chk";
    const invChk = document.createElement("input");
    invChk.type = "checkbox";
    invChk.onchange = () => { state.invert = invChk.checked; commit(); };
    invLbl.append(invChk, document.createTextNode("Invert mask (1 − m)"));
    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "c2c-mf-pop__btn";
    resetBtn.style.marginLeft = "auto";
    resetBtn.textContent = "Reset";
    resetBtn.onclick = () => {
        state = { mode: "pass_through", apply_to: slots.hasOut ? "output" : "input", threshold: 0.5, expand_px: 0, feather_px: 0, invert: false };
        commit();
    };
    invRow.append(invLbl, resetBtn);

    // Multi-select apply button when >1 MASK node selected
    const selectedMaskNodes = Object.values(app.canvas?.selected_nodes || {}).filter((n) => {
        const s = nodeMaskSlots(n);
        return s.hasIn || s.hasOut;
    });
    let applySelBtn = null;
    if (selectedMaskNodes.length > 1) {
        applySelBtn = document.createElement("button");
        applySelBtn.type = "button";
        applySelBtn.className = "c2c-mf-pop__btn";
        applySelBtn.style.width = "100%";
        applySelBtn.style.marginBottom = "6px";
        applySelBtn.textContent = `Apply to all ${selectedMaskNodes.length} selected MASK nodes`;
        applySelBtn.onclick = () => {
            for (const n of selectedMaskNodes) {
                const ns = nodeMaskSlots(n);
                let apply_to = state.apply_to;
                if (apply_to === "output" && !ns.hasOut) apply_to = "input";
                else if (apply_to === "input" && !ns.hasIn) apply_to = "output";
                else if (apply_to === "both" && !(ns.hasIn && ns.hasOut)) apply_to = ns.hasOut ? "output" : "input";
                writeMaskFinish(n, { ...state, apply_to });
            }
            applySelBtn.textContent = `Applied to ${selectedMaskNodes.length} nodes`;
        };
    }

    const tipEl = document.createElement("div");
    tipEl.style.cssText = "font:500 11px/1.4 system-ui,sans-serif;color:var(--cu-ink-soft);margin-bottom:8px";
    tipEl.textContent = "Applies to MASK socket data (downstream sees finished mask). Soft with 0 px feather remaps center without blur.";

    const foot = document.createElement("div");
    foot.className = "c2c-mf-pop__foot";
    const statusSpan = document.createElement("span");
    statusSpan.textContent = "Checking 32-bit GPU hook…";
    foot.appendChild(statusSpan);

    pop.append(sThr.row, sExp.row, sFth.row, invRow, tipEl);
    if (applySelBtn) pop.appendChild(applySelBtn);
    pop.appendChild(foot);

    const syncUI = () => {
        const isOrig = state.mode === "pass_through";
        for (const b of modeBtns) b.classList.toggle("is-active", b.dataset.id === state.mode);
        for (const b of appBtns) {
            const id = b.dataset.id;
            const slotOk = (id === "output" && slots.hasOut)
                || (id === "input" && slots.hasIn)
                || (id === "both" && slots.hasIn && slots.hasOut);
            b.classList.toggle("is-active", id === state.apply_to);
            b.disabled = isOrig || !slotOk;
            b.style.opacity = (!slotOk && !isOrig) ? "0.35" : "";
            b.title = !slotOk ? `This node has no MASK ${id === "both" ? "input and output" : id} slot` : "";
        }
        secApp.style.opacity = isOrig ? "0.42" : "1";
        sThr.labelEl.textContent = state.mode === "soft" ? "Center" : "Threshold";
        sThr.sync();
        sExp.sync();
        sFth.sync();
        invChk.checked = Boolean(state.invert);
        invChk.disabled = isOrig;
        invLbl.style.opacity = isOrig ? "0.42" : "1";
        sThr.inputEl.disabled = isOrig;
        sExp.inputEl.disabled = isOrig;
        sFth.inputEl.disabled = isOrig || state.mode === "hard_binary";
        sThr.row.style.opacity = isOrig ? "0.42" : "1";
        sExp.row.style.opacity = isOrig ? "0.42" : "1";
        sFth.row.style.opacity = (isOrig || state.mode === "hard_binary") ? "0.42" : "1";
        tipEl.textContent = isOrig
            ? "Original: leaves this node's mask 100% untouched (zero override, zero cache salt). Pick Hard Binary / Soft / Core+Soft to override."
            : "Applies to MASK socket data (downstream sees finished mask). Soft with 0 px feather remaps center without blur.";
    };

    const commit = (reSync = true) => {
        writeMaskFinish(node, state);
        if (reSync) syncUI();
    };

    syncUI();
    document.body.appendChild(pop);
    _pop = pop;

    // Position cleanly inside viewport
    const pr = pop.getBoundingClientRect();
    const left = Math.max(8, Math.min(window.innerWidth - pr.width - 8, (clientX || 200) - pr.width + 40));
    const top = Math.max(8, Math.min(window.innerHeight - pr.height - 8, (clientY || 200) + 10));
    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;

    setTimeout(() => {
        document.addEventListener("pointerdown", onOutsidePointer, true);
        document.addEventListener("keydown", onEscKey, true);
    }, 0);

    checkBackendHook().then((ok) => {
        statusSpan.className = ok ? "c2c-mf-pop__ok" : "c2c-mf-pop__warn";
        statusSpan.textContent = ok
            ? "32-bit float GPU Mask Finish hook active"
            : "Saved to node.properties · syncing backend hook";
    });
}
