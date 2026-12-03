/**
 * c2c_ui/scrub_input.js — the C2C number control: drag to scrub (Shift = fine), DOUBLE-CLICK to type a value or a sum
 * (1024*1.5; Enter commits, Esc cancels), chevron steppers, ArrowUp/Down when focused, a fill track in the pack accent
 * for a bounded range and an inline unit suffix. Owner decision 2026-12-03 (L9.426): double-click edits.
 *
 * PORTED FROM: ComfyUI-AusBoss js/shared/scrub_input.mjs makeScrubInput (MIT, Copyright (c) 2026 ausboss,
 * LICENSE-AUSBOSS.txt). Adapted: double-click (not single click) enters typing, Esc cancels, a fill track, C2C tokens,
 * no per-frame work (every update is event-driven).
 *
 * License: Apache-2.0 (adaptation).
 */
import {
    commitEdit, fillFraction, formatValue, isScrubGesture, quantize, scrubbedValue, steppedValue, SCRUB_DEAD_ZONE,
} from "./widget_card_core.js";

/** Keys typed in a field stay in the field: the canvas never sees them (no node delete on Backspace, no hotkeys). */
export function keepKeyInField(e) {
    const k = String(e.key || "").toLowerCase();
    if ((e.ctrlKey || e.metaKey) && (k === "s" || k === "enter")) return;   // save / queue stay global
    e.stopPropagation();
}

function chevron(up) {
    const p = up ? "1.5,4 4.5,1 7.5,4" : "1.5,1 4.5,4 7.5,1";
    return `<svg width="9" height="5" viewBox="0 0 9 5" fill="none" stroke="currentColor" stroke-width="1.4" `
        + `stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="${p}"/></svg>`;
}

/**
 * makeScrubInput({ value, min, max, step, fineStep, decimals, minDecimals, isFloat, unit, label, title, snap,
 *                  slider, onChange(v), onSettle() }) -> { root, input, get(), set(v), setRange(r), edit() }
 * onChange runs on every committed value (scrub ticks included); onSettle once per finished gesture (the undo point).
 */
export function makeScrubInput(options = {}) {
    const o = {
        value: 0, min: -Infinity, max: Infinity, step: 1, fineStep: null, decimals: 2, minDecimals: null,
        isFloat: true, unit: "", label: "", title: "", snap: false, slider: true, onChange: null, onSettle: null,
        ...options,
    };
    let current = quantize(o.value, o);
    let editing = false;

    const root = document.createElement("div");
    root.className = "c2c-scrub";
    const fill = document.createElement("div");
    fill.className = "c2c-scrub__fill";
    fill.setAttribute("aria-hidden", "true");
    const input = document.createElement("input");
    input.className = "c2c-scrub__input";
    input.type = "text";
    input.inputMode = "decimal";
    input.readOnly = true;
    input.spellcheck = false;
    input.setAttribute("role", "spinbutton");
    if (o.label) input.setAttribute("aria-label", o.label);
    input.title = `${o.title ? o.title + "\n" : ""}Drag to scrub (Shift = fine) · double-click to type a number or a sum `
        + "(1024*1.5) · ↑/↓ step";
    const unit = document.createElement("span");
    unit.className = "c2c-scrub__unit";
    unit.textContent = o.unit || "";
    if (!o.unit) unit.hidden = true;
    const steps = document.createElement("div");
    steps.className = "c2c-scrub__step";
    root.append(fill, input, unit, steps);

    const show = () => {
        if (!editing) input.value = formatValue(current, o);
        input.setAttribute("aria-valuenow", String(current));
        if (Number.isFinite(o.min)) input.setAttribute("aria-valuemin", String(o.min));
        if (Number.isFinite(o.max)) input.setAttribute("aria-valuemax", String(o.max));
        const f = o.slider ? fillFraction(current, o.min, o.max) : null;
        fill.style.display = f === null ? "none" : "";
        if (f !== null) fill.style.width = `${(f * 100).toFixed(2)}%`;
    };
    const commit = (v) => {
        let next = quantize(v, { ...o, decimals: o.isFloat ? o.decimals : 0 });
        if (!o.isFloat) next = Math.round(next);
        const changed = next !== current;
        current = next;
        show();
        if (changed) o.onChange?.(current);
        return changed;
    };
    const settle = () => o.onSettle?.();
    const stepBy = (dir, fine) => {
        const size = fine ? (o.fineStep ?? o.step) : o.step;
        return steppedValue(current, dir, size, o.snap && size === o.step);
    };

    // ── typing (double-click / Enter / F2) ──
    let before = null;
    const beginEdit = () => {
        if (editing) return;
        editing = true;
        before = current;
        root.classList.add("is-editing");
        input.readOnly = false;
        input.value = formatValue(current, { decimals: o.isFloat ? Math.max(o.decimals, 0) : 0 });
        input.focus();
        input.select();
    };
    const endEdit = (accept) => {
        if (!editing) return;
        editing = false;
        root.classList.remove("is-editing");
        input.readOnly = true;
        if (accept) {
            const r = commitEdit(input.value, { kind: "number", current: before, min: o.min, max: o.max,
                decimals: o.decimals, isFloat: o.isFloat });
            if (r.ok && commit(r.value)) settle();
            else if (!r.ok) root.classList.add("is-invalid"), setTimeout(() => root.classList.remove("is-invalid"), 600);
        }
        show();
    };
    input.addEventListener("dblclick", (e) => { e.preventDefault(); e.stopPropagation(); beginEdit(); });
    input.addEventListener("blur", () => endEdit(true));
    input.addEventListener("keydown", (e) => {
        keepKeyInField(e);
        if (editing) {
            if (e.key === "Enter") { e.preventDefault(); endEdit(true); input.focus(); }
            else if (e.key === "Escape") { e.preventDefault(); endEdit(false); input.focus(); }
            return;
        }
        if (e.key === "Enter" || e.key === "F2") { e.preventDefault(); beginEdit(); }
        else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            if (commit(stepBy(e.key === "ArrowUp" ? 1 : -1, e.shiftKey))) settle();
        } else if (e.key === "Escape") input.blur();
    });

    // ── scrub (press + horizontal drag; a press that does not move is a click and only focuses) ──
    let drag = null;
    input.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || editing) return;
        drag = { x: e.clientX, y: e.clientY, start: current, scrubbed: false, fine: e.shiftKey };
        try { input.setPointerCapture(e.pointerId); } catch (_e) { /* synthetic */ }
        e.preventDefault();
        e.stopPropagation();
        input.focus({ preventScroll: true });
    });
    input.addEventListener("pointermove", (e) => {
        if (!drag) return;
        const dx = e.clientX - drag.x;
        if (!drag.scrubbed && isScrubGesture(dx, e.clientY - drag.y)) { drag.scrubbed = true; drag.fine = e.shiftKey; root.classList.add("is-scrubbing"); }
        if (!drag.scrubbed) return;
        if (e.shiftKey !== drag.fine) {      // Shift pressed / released mid-drag: carry on from here
            drag.start = current; drag.x = e.clientX - Math.sign(dx || 1) * (SCRUB_DEAD_ZONE + 1); drag.fine = e.shiftKey;
        }
        commit(scrubbedValue(drag.start, e.clientX - drag.x, e.shiftKey, o));
    });
    const endDrag = (e) => {
        if (!drag) return;
        try { input.releasePointerCapture(e.pointerId); } catch (_e) { /* ignore */ }
        const scrubbed = drag.scrubbed;
        drag = null;
        root.classList.remove("is-scrubbing");
        if (scrubbed) settle();
    };
    input.addEventListener("pointerup", endDrag);
    input.addEventListener("pointercancel", endDrag);

    for (const dir of [1, -1]) {
        const b = document.createElement("button");
        b.type = "button";
        b.tabIndex = -1;
        b.title = `Step ${dir > 0 ? "up" : "down"} (Shift = fine)`;
        b.setAttribute("aria-label", b.title);
        b.innerHTML = chevron(dir > 0);
        b.addEventListener("pointerdown", (e) => e.stopPropagation());
        b.addEventListener("click", (e) => { e.stopPropagation(); if (commit(stepBy(dir, e.shiftKey))) settle(); });
        steps.append(b);
    }

    show();
    return {
        root, input,
        get: () => current,
        set: (v) => { current = quantize(v, { ...o, decimals: o.isFloat ? o.decimals : 0 }); show(); },
        setRange: (r = {}) => {
            for (const k of ["min", "max", "step", "fineStep", "decimals", "minDecimals"]) if (r[k] !== undefined) o[k] = r[k];
            current = quantize(current, o); show();
        },
        edit: beginEdit,
        isEditing: () => editing,
    };
}
