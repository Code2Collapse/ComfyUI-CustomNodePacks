/**
 * _c2c_slot_visibility.js — Index-safe I/O slot hiding for Classic LiteGraph & Nodes 2.0 (fe 1.59.6).
 *
 * NEVER splices `node.inputs` / `node.outputs` and NEVER mutates `link.origin_slot` / `link.target_slot`,
 * so queued prompts, subgraphs (promoted slots), undo, copy/paste, and old workflows stay 100% intact.
 *
 * Pure condition evaluator (`holds`, `computeRuleHidden`, `computeFoldedOutputs`) has zero DOM/app
 * dependencies and mirrors `nodes/mask_matting/_slot_rules.py:holds()`.
 */

import { rememberSavedNodeHeight, resolveSavedNodeHeight } from "./_widget_visibility.js";

export function holds(condition, widgets) {
    if (!Array.isArray(condition) || !condition.length) return false;
    const w = widgets || {};
    const one = (name, test) => {
        if (!Array.isArray(test) || test.length < 2) return false;
        const [op, want] = test;
        const have = w[name];
        if (op === "in") return Array.isArray(want) && want.includes(have);
        if (op === "not_in") return Array.isArray(want) && !want.includes(have);
        if (op === "gt") return have !== null && have !== undefined && have !== "" && Number(have) > Number(want);
        if (op === "set") return Boolean(String(have ?? "").trim()) === Boolean(want);
        if (op === "starts") return String(have ?? "").startsWith(String(want ?? ""));
        return false;
    };
    return condition.some((alt) => alt && Object.entries(alt).every(([k, t]) => one(k, t)));
}

export function describeReads(reads) {
    if (!Array.isArray(reads) || !reads.length) return "";
    const parts = [];
    for (const alt of reads) {
        const sub = [];
        for (const [k, test] of Object.entries(alt || {})) {
            if (!Array.isArray(test) || test.length < 2) continue;
            const [op, want] = test;
            if (op === "in") sub.push(`${k} is ${Array.isArray(want) ? want.join(" / ") : want}`);
            else if (op === "not_in") sub.push(`${k} is not ${Array.isArray(want) ? want.join(" / ") : want}`);
            else if (op === "gt") sub.push(`${k} > ${want}`);
            else if (op === "set") sub.push(want ? `${k} is set` : `${k} is empty`);
            else if (op === "starts") sub.push(`${k} starts with "${want}"`);
        }
        if (sub.length) parts.push(sub.join(" & "));
    }
    return parts.length ? `Only read when ${parts.join(" or ")}` : "";
}

export function widgetSnapshot(node) {
    const out = {};
    for (const w of node?.widgets || []) {
        if (w?.name) out[w.name] = w.value;
    }
    return out;
}

export function isLinkedSlot(node, isInput, idx) {
    const slot = isInput ? node?.inputs?.[idx] : node?.outputs?.[idx];
    if (!slot) return false;
    if (isInput) return slot.link != null;
    return Array.isArray(slot.links) && slot.links.length > 0;
}

export function isPromotedSlot(node, isInput, idx) {
    const g = node?.graph;
    if (!g) return false;
    const slot = isInput ? node.inputs?.[idx] : node.outputs?.[idx];
    if (!slot) return false;
    const L = g.links;
    const getLink = (lid) => (L ? (typeof L.get === "function" ? L.get(lid) : L[lid]) : null);
    if (isInput) {
        if (slot.link == null) return false;
        const lk = getLink(slot.link);
        if (!lk) return false;
        const inId = g.inputNode?.id ?? -10;
        return lk.origin_id === inId || lk.origin_id === -10;
    }
    const outId = g.outputNode?.id ?? -20;
    for (const lid of slot.links || []) {
        const lk = getLink(lid);
        if (lk && (lk.target_id === outId || lk.target_id === -20)) return true;
    }
    return false;
}

export function computeRuleHidden(node, spec, { showAll = false } = {}) {
    const hiddenIn = new Set();
    const hiddenOut = new Set();
    const itemsIn = [];
    const itemsOut = [];
    if (!node || !spec) return { hiddenIn, hiddenOut, itemsIn, itemsOut };

    const widgets = widgetSnapshot(node);
    const pinned = node.properties?.c2c_pinned_slots || {};
    const pinIn = new Set(Array.isArray(pinned.in) ? pinned.in : []);
    const pinOut = new Set(Array.isArray(pinned.out) ? pinned.out : []);

    const inRules = spec.inputs || {};
    (node.inputs || []).forEach((slot, idx) => {
        if (!slot || slot.widget != null) return;
        const r = inRules[slot.name];
        if (!r) return;
        const autoOn = Boolean(r.always) || holds(r.auto, widgets);
        const linked = isLinkedSlot(node, true, idx) || isPromotedSlot(node, true, idx);
        const pinnedOn = pinIn.has(slot.name);
        const visible = showAll || linked || pinnedOn || autoOn;
        if (!visible) hiddenIn.add(idx);
        const readsOk = !r.reads || holds(r.reads, widgets);
        itemsIn.push({
            idx, name: slot.name, label: slot.label || slot.name, type: slot.type || "*",
            group: r.group || "Other", always: !!r.always, autoOn, linked, pinned: pinnedOn,
            visible, readsOk, readsHint: readsOk ? "" : describeReads(r.reads),
        });
    });

    const outRules = spec.outputs || {};
    (node.outputs || []).forEach((slot, idx) => {
        if (!slot) return;
        const r = outRules[slot.name];
        if (!r) return;
        const autoOn = Boolean(r.always) || holds(r.auto, widgets);
        const linked = isLinkedSlot(node, false, idx) || isPromotedSlot(node, false, idx);
        const pinnedOn = pinOut.has(slot.name);
        const visible = showAll || linked || pinnedOn || autoOn;
        if (!visible) hiddenOut.add(idx);
        const readsOk = !r.reads || holds(r.reads, widgets);
        itemsOut.push({
            idx, name: slot.name, label: slot.label || slot.name, type: slot.type || "*",
            group: r.group || "Other", always: !!r.always, autoOn, linked, pinned: pinnedOn,
            visible, readsOk, readsHint: readsOk ? "" : describeReads(r.reads),
        });
    });

    return { hiddenIn, hiddenOut, itemsIn, itemsOut };
}

export function computeFoldedOutputs(node) {
    const hiddenIn = new Set();
    const hiddenOut = new Set();
    (node?.outputs || []).forEach((slot, idx) => {
        if (idx === 0) return;
        if (isLinkedSlot(node, false, idx) || isPromotedSlot(node, false, idx)) return;
        hiddenOut.add(idx);
    });
    return { hiddenIn, hiddenOut };
}

function isVueActive() {
    try {
        return Boolean(
            globalThis.LiteGraph?.vueNodesMode
            || globalThis.app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled") === true
        );
    } catch (_e) { return false; }
}

function findVueNodeEl(node) {
    if (!node || node.id == null || typeof document === "undefined") return null;
    const shown = globalThis.app?.canvas?.graph;
    if (shown && node.graph && node.graph !== shown) return null;
    const id = String(node.id);
    const esc = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(id) : id.replace(/["\\]/g, "\\$&");
    try { return document.querySelector(`.lg-node[data-node-id="${esc}"]`); } catch (_e) { return null; }
}

function applyDomSlots(node, state) {
    if (!isVueActive()) return;
    const el = findVueNodeEl(node);
    if (!el) return;
    const prefix = `${String(node.id)}-`;
    for (const keyEl of el.querySelectorAll("[data-slot-key]")) {
        const key = keyEl.dataset?.slotKey || "";
        if (!key.startsWith(prefix)) continue;
        const m = /^(.*)-(in|out)-(\d+)$/.exec(key);
        if (!m || m[1] !== String(node.id)) continue;
        const dir = m[2];
        const idx = Number(m[3]);
        const hide = dir === "in" ? state.hiddenIn.has(idx) : state.hiddenOut.has(idx);
        const row = keyEl.closest(".lg-slot");
        if (!row) continue;
        row.style.display = hide ? "none" : "";
        if (hide) row.dataset.c2cSlotHidden = "1";
        else delete row.dataset.c2cSlotHidden;
    }
    ensureDomObserver(node, state, el);
}

function ensureDomObserver(node, state, el) {
    if (typeof MutationObserver === "undefined" || !el) return;
    if (state.observedEl === el && state.observer) return;
    try { state.observer?.disconnect?.(); } catch (_e) { /* ignore */ }
    state.observedEl = el;
    let queued = false;
    const obs = new MutationObserver(() => {
        if (queued || state.disposed) return;
        queued = true;
        queueMicrotask(() => {
            queued = false;
            if (!state.disposed) applyDomSlots(node, state);
        });
    });
    obs.observe(el, { childList: true, subtree: true });
    state.observer = obs;
}

function findProtoProp(obj, name) {
    for (let p = obj; p; p = Object.getPrototypeOf(p)) {
        const d = Object.getOwnPropertyDescriptor(p, name);
        if (d) return d;
    }
    return null;
}

/**
 * Install index-safe slot hiding on `node`. `computeFn(node)` returns `{ hiddenIn: Set<number>, hiddenOut: Set<number> }`.
 * Idempotent: returns the existing state if already installed, updating `state.computeFn`.
 */
export function installSlotHiding(node, computeFn) {
    if (!node) return null;
    if (node.__c2cSlotHide && !node.__c2cSlotHide.disposed) {
        node.__c2cSlotHide.computeFn = computeFn;
        return node.__c2cSlotHide;
    }

    const state = {
        hiddenIn: new Set(),
        hiddenOut: new Set(),
        computeFn,
        observer: null,
        observedEl: null,
        disposed: false,
        refresh: null,
    };
    node.__c2cSlotHide = state;

    const proto = Object.getPrototypeOf(node);
    const descIn = findProtoProp(proto, "_defaultVerticalInputs");
    const descOut = findProtoProp(proto, "_defaultVerticalOutputs");
    if (descIn?.get) {
        Object.defineProperty(node, "_defaultVerticalInputs", {
            configurable: true,
            get() {
                const list = descIn.get.call(this) || [];
                return list.filter((s) => !state.hiddenIn.has(this.inputs?.indexOf(s)));
            },
        });
    }
    if (descOut?.get) {
        Object.defineProperty(node, "_defaultVerticalOutputs", {
            configurable: true,
            get() {
                const list = descOut.get.call(this) || [];
                return list.filter((s) => !state.hiddenOut.has(this.outputs?.indexOf(s)));
            },
        });
    }

    const origGetConnPos = node.getConnectionPos;
    if (typeof origGetConnPos === "function") {
        node.getConnectionPos = function (isInput, slotIdx, out) {
            if (isInput ? state.hiddenIn.has(slotIdx) : state.hiddenOut.has(slotIdx)) {
                const res = out || [0, 0];
                res[0] = -99999;
                res[1] = -99999;
                return res;
            }
            return origGetConnPos.call(this, isInput, slotIdx, out);
        };
    }

    const origGetSlotOnPos = node.getSlotOnPos;
    if (typeof origGetSlotOnPos === "function") {
        node.getSlotOnPos = function (x, y) {
            const hit = origGetSlotOnPos.call(this, x, y);
            if (!hit) return hit;
            if (hit.input && state.hiddenIn.has(hit.slot)) return null;
            if (hit.output && state.hiddenOut.has(hit.slot)) return null;
            return hit;
        };
    }

    const origDrawSlots = node.drawSlots;
    if (typeof origDrawSlots === "function") {
        node.drawSlots = function (ctx, opts) {
            const restores = [];
            const silence = (slots, hiddenSet) => {
                if (!Array.isArray(slots)) return;
                for (const idx of hiddenSet) {
                    const s = slots[idx];
                    if (s && typeof s.draw === "function") {
                        const prev = s.draw;
                        s.draw = () => {};
                        restores.push(() => { s.draw = prev; });
                    }
                }
            };
            silence(this._concreteInputs, state.hiddenIn);
            silence(this._concreteOutputs, state.hiddenOut);
            try { return origDrawSlots.call(this, ctx, opts); }
            finally { for (const fn of restores) fn(); }
        };
    }

    const origMeasureSlots = node._measureSlots;
    if (typeof origMeasureSlots === "function") {
        node._measureSlots = function () {
            const origMeasureOne = this._measureSlot;
            if (typeof origMeasureOne !== "function") return origMeasureSlots.call(this);
            this._measureSlot = function (slot, idx, isInput) {
                if (isInput ? state.hiddenIn.has(idx) : state.hiddenOut.has(idx)) return;
                return origMeasureOne.call(this, slot, idx, isInput);
            };
            try { return origMeasureSlots.call(this); }
            finally { this._measureSlot = origMeasureOne; }
        };
    }

    const origComputeSize = node.computeSize;
    if (typeof origComputeSize === "function") {
        node.computeSize = function (out) {
            const res = origComputeSize.call(this, out);
            if (!Array.isArray(res) || (!state.hiddenIn.size && !state.hiddenOut.size)) return res;
            const slotH = globalThis.LiteGraph?.NODE_SLOT_HEIGHT ?? 20;
            const plainIn = (this.inputs || []).filter((s) => s && s.widget == null).length;
            const plainOut = (this.outputs || []).length;
            let hiddenPlainIn = 0;
            for (const idx of state.hiddenIn) {
                if (this.inputs?.[idx] && this.inputs[idx].widget == null) hiddenPlainIn += 1;
            }
            const visIn = Math.max(0, plainIn - hiddenPlainIn);
            const visOut = Math.max(0, plainOut - state.hiddenOut.size);
            const rawSlots = Math.max(plainIn, plainOut, 1);
            const visSlots = Math.max(visIn, visOut, 1);
            const saved = Math.max(0, rawSlots - visSlots) * slotH;
            if (saved > 0) {
                const floor = (this.constructor?.slot_start_y || 0) + visSlots * slotH;
                res[1] = Math.max(floor, res[1] - saved);
            }
            return res;
        };
    }

    const origSerialize = node.onSerialize;
    node.onSerialize = function (o) {
        const r = origSerialize?.apply(this, arguments);
        const stripPos = (live, ser) => {
            if (!Array.isArray(live) || !Array.isArray(ser)) return;
            for (let i = 0; i < live.length; i++) {
                if (live[i]?.__c2cPos && ser[i]) delete ser[i].pos;
            }
        };
        stripPos(this.inputs, o?.inputs);
        stripPos(this.outputs, o?.outputs);
        return r;
    };

    const origConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        rememberSavedNodeHeight(this, info);
        const r = origConfigure?.apply(this, arguments);
        const cleanZeroPos = (list) => {
            for (const s of list || []) {
                if (Array.isArray(s?.pos) && s.pos[0] === 0 && s.pos[1] === 0) delete s.pos;
            }
        };
        cleanZeroPos(this.inputs);
        cleanZeroPos(this.outputs);
        return r;
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function (...a) {
        try { state.observer?.disconnect?.(); } catch (_e) { /* ignore */ }
        state.observer = null;
        state.observedEl = null;
        return origRemoved?.apply(this, a);
    };

    state.refresh = () => {
        if (state.disposed) return;
        const next = state.computeFn?.(node) || {};
        state.hiddenIn = next.hiddenIn instanceof Set ? next.hiddenIn : new Set();
        state.hiddenOut = next.hiddenOut instanceof Set ? next.hiddenOut : new Set();
        const vue = isVueActive();
        const mark = (list, hidden) => (list || []).forEach((s, i) => {
            if (!s) return;
            if (!vue && hidden.has(i)) {
                if (!s.__c2cPos) {
                    Object.defineProperty(s, "pos", { value: [0, 0], writable: true, configurable: true, enumerable: false });
                    Object.defineProperty(s, "__c2cPos", { value: true, configurable: true, enumerable: false });
                }
                s.boundingRect?.fill?.(0);
            } else if (s.__c2cPos) {
                delete s.pos;
                delete s.__c2cPos;
            }
        });
        mark(node.inputs, state.hiddenIn);
        mark(node.outputs, state.hiddenOut);
        if (!vue) {
            for (const idx of state.hiddenIn) node._concreteInputs?.[idx]?.boundingRect?.fill?.(0);
            for (const idx of state.hiddenOut) node._concreteOutputs?.[idx]?.boundingRect?.fill?.(0);
        }
        applyDomSlots(node, state);
        node._widgetSlotsDirty = true;
        if (!vue && node.size && typeof node.computeSize === "function") {
            const sz = node.computeSize();
            if (Array.isArray(sz) && sz[1] > 0) {
                const wantH = resolveSavedNodeHeight(node, sz[1]);
                node.setSize?.([Math.max(node.size[0], sz[0]), wantH]);
            }
        }
        node.setDirtyCanvas?.(true, true);
    };

    return state;
}
