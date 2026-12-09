/**
 * c2c_ui/editor.js — full-screen C2C editor shell.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { wolfMark } from "./wolf.js";
import { button } from "./components.js";

const FOCUSABLE = 'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';

/**
 * @param {{title: string, left?: HTMLElement, right?: HTMLElement, centre?: HTMLElement, onSave?: () => void|boolean|Promise<void|boolean>, onClose?: () => void, onUndo?: () => void, onRedo?: () => void, help?: () => void, hints?: string|string[]}} opts
 * @returns {{close: () => void, setDirty: (d: boolean) => void, setStatus: (t: string) => void, el: HTMLElement}}
 */
export function openEditor(opts) {
    ensureStyles();

    // Window mode (L9.493): with opts.node the editor snapshots the node's widget values at open, restores them
    // quietly on Cancel/Esc-discard, re-finds the node by graph + id + type before Save and wraps Save in one undo step.
    // Callers without opts.node behave exactly as before.
    const ref = opts.node ? nodeRef(opts.node) : null;
    const snap = ref ? snapshotWidgets(opts.node) : null;
    const customSnap = ref && opts.snapshot ? safeCall(opts.snapshot) : undefined;

    let dirty = false;
    let closed = false;
    const prevFocus = document.activeElement;

    const overlay = document.createElement("div");
    overlay.className = "c2c-ui-editor c2c-ui-editor-overlay";
    overlay.setAttribute("role", "dialog");
    overlay.setAttribute("aria-modal", "true");
    overlay.setAttribute("aria-label", opts.title || "Editor");
    overlay.tabIndex = -1;   // focus lands on the dialog itself, not on Undo

    // Keep the editor's input away from ComfyUI underneath. BUBBLE phase on
    // purpose: controls inside the editor (a paint canvas, a drag slider, an
    // input) handle the event first, then it stops here before it can reach
    // the graph canvas or ComfyUI's shortcuts. (Stopping in the capture phase
    // at the overlay would starve every control inside it.)
    const blockToGraph = (e) => { e.stopPropagation(); };
    for (const type of ["keydown", "keyup", "keypress", "wheel", "pointerdown", "pointerup", "pointermove", "contextmenu"]) {
        overlay.addEventListener(type, blockToGraph, false);
    }

    // Header
    const header = document.createElement("div");
    header.className = "c2c-ui-editor__header";

    const brand = document.createElement("div");
    brand.className = "c2c-ui-editor__brand";
    brand.appendChild(wolfMark(24));
    const brandText = document.createElement("span");
    brandText.className = "c2c-ui-editor__brand-text";
    brandText.textContent = "C2C";
    brand.appendChild(brandText);

    const title = document.createElement("h2");
    title.className = "c2c-ui-editor__title";
    title.textContent = opts.title || "";

    const headerActions = document.createElement("div");
    headerActions.className = "c2c-ui-editor__header-actions";

    const undoBtn = button("Undo", { disabled: !opts.onUndo, onClick: () => opts.onUndo?.() });
    const redoBtn = button("Redo", { disabled: !opts.onRedo, onClick: () => opts.onRedo?.() });
    const helpBtn = button("Help", { disabled: !opts.help, onClick: () => opts.help?.() });
    headerActions.appendChild(undoBtn);
    headerActions.appendChild(redoBtn);
    headerActions.appendChild(helpBtn);

    header.appendChild(brand);
    header.appendChild(title);
    header.appendChild(headerActions);

    // Body
    const body = document.createElement("div");
    body.className = "c2c-ui-editor__body";

    const left = document.createElement("div");
    left.className = "c2c-ui-editor__left";
    if (opts.left) left.appendChild(opts.left);

    const centre = document.createElement("div");
    centre.className = "c2c-ui-editor__centre";
    if (opts.centre) centre.appendChild(opts.centre);

    const right = document.createElement("div");
    right.className = "c2c-ui-editor__right";
    if (opts.right) right.appendChild(opts.right);

    body.appendChild(left);
    body.appendChild(centre);
    body.appendChild(right);

    // Confirm bar (dirty Esc)
    const confirmBar = document.createElement("div");
    confirmBar.className = "c2c-ui-editor__confirm";
    confirmBar.hidden = true;
    const confirmText = document.createElement("span");
    confirmText.className = "c2c-ui-editor__confirm-text";
    confirmText.textContent = "Discard unsaved changes?";
    const confirmDiscard = button("Discard", { danger: true });
    const confirmStay = button("Keep editing");
    confirmBar.appendChild(confirmText);
    confirmBar.appendChild(confirmDiscard);
    confirmBar.appendChild(confirmStay);

    // Footer
    const footer = document.createElement("div");
    footer.className = "c2c-ui-editor__footer";

    const hints = document.createElement("div");
    hints.className = "c2c-ui-editor__hints";
    const hintList = Array.isArray(opts.hints) ? opts.hints : (opts.hints ? [opts.hints] : []);
    hints.textContent = hintList.join("  \u00B7  ");

    const actions = document.createElement("div");
    actions.className = "c2c-ui-editor__actions";
    const saveBtn = button("Save", { primary: true });
    const closeBtn = button("Close");
    actions.appendChild(saveBtn);
    actions.appendChild(closeBtn);

    footer.appendChild(hints);
    footer.appendChild(actions);

    overlay.appendChild(header);
    overlay.appendChild(body);
    overlay.appendChild(confirmBar);
    overlay.appendChild(footer);
    document.body.appendChild(overlay);

    const getFocusables = () => [...overlay.querySelectorAll(FOCUSABLE)].filter(
        (el) => el.offsetParent !== null && !el.disabled,
    );

    const trapFocus = (e) => {
        if (e.key !== "Tab" || closed) return;
        const items = getFocusables();
        if (!items.length) return;
        const first = items[0];
        const last = items[items.length - 1];
        if (e.shiftKey && document.activeElement === first) {
            e.preventDefault();
            last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
            e.preventDefault();
            first.focus();
        }
    };

    const doClose = () => {
        if (closed) return;
        closed = true;
        document.removeEventListener("keydown", onKey, true);
        overlay.removeEventListener("keydown", trapFocus, true);
        try { opts.onClose?.(); } catch (_e) { /* ignore */ }
        overlay.remove();
        try {
            if (prevFocus && typeof prevFocus.focus === "function") prevFocus.focus();
        } catch (_e) { /* ignore */ }
    };

    const requestClose = () => {
        if (dirty) {
            confirmBar.hidden = false;
            confirmStay.focus();
        } else {
            doClose();
        }
    };

    const onKey = (e) => {
        if (closed) return;

        if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            if (!confirmBar.hidden) {
                confirmBar.hidden = true;
            } else {
                requestClose();
            }
            return;
        }

        const mod = e.ctrlKey || e.metaKey;
        // Text fields keep their own undo.
        const t = e.target;
        const typing = t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName || ""));
        if (typing) return;
        // e.code, not e.key: Shift makes the key "Z" (redo never matched) and Caps Lock broke undo (L9.164)
        if (mod && e.code === "KeyZ" && !e.shiftKey && opts.onUndo) {
            e.preventDefault();
            e.stopPropagation();
            opts.onUndo();
            return;
        }
        if (mod && (e.code === "KeyY" || (e.code === "KeyZ" && e.shiftKey)) && opts.onRedo) {
            e.preventDefault();
            e.stopPropagation();
            opts.onRedo();
            return;
        }
    };

    document.addEventListener("keydown", onKey, true);
    overlay.addEventListener("keydown", trapFocus, true);

    const setHint = (text, kind) => {
        hints.textContent = text;
        hints.dataset.kind = kind || "";
    };

    saveBtn.addEventListener("click", async () => {
        saveBtn.disabled = true;
        try {
            let result;
            if (ref) {
                const live = resolveNode(ref);
                if (!live) {
                    setHint(GONE_TEXT, "danger");
                    return;
                }
                result = await saveAsOneUndoStep(live, () => opts.onSave?.(live));
            } else {
                result = await opts.onSave?.();
            }
            if (result !== false) {
                dirty = false;
                doClose();
            }
        } catch (e) {
            // Say what happened, in words; the editor stays open with the work.
            setHint(`Could not save: ${e?.message || e}. Your changes are still here.`, "danger");
        } finally {
            saveBtn.disabled = false;
        }
    });

    closeBtn.addEventListener("click", requestClose);
    confirmDiscard.addEventListener("click", () => {
        if (ref) {
            const live = resolveNode(ref);
            if (live) restoreWidgets(live, snap, customSnap, opts);
        }
        try { opts.onCancel?.(); } catch (_e) { /* ignore */ }
        dirty = false;
        doClose();
    });
    confirmStay.addEventListener("click", () => { confirmBar.hidden = true; });

    requestAnimationFrame(() => { try { overlay.focus({ preventScroll: true }); } catch (_e) { /* ignore */ } });

    return {
        el: overlay,
        close: doClose,
        setDirty(d) { dirty = !!d; },
        setStatus(text, kind) { setHint(text, kind); },
        /** The live node (re-found by graph + id + type), or null when it was deleted or replaced. */
        resolveNode() { return ref ? resolveNode(ref) : null; },
    };
}

const GONE_TEXT = "Could not save: the node this editor belongs to was deleted or replaced. Nothing was written. "
    + "Copy what you need, then press Close.";

function safeCall(fn) { try { return fn(); } catch (_e) { return undefined; } }

function cloneValue(v) {
    if (v === null || typeof v !== "object") return v;
    try { return structuredClone(v); } catch (_e) { return v; }
}

/** {graph, id, type} identity of a node, recorded at open. */
export function nodeRef(node) {
    return { graph: node.graph, id: node.id, type: node.type ?? node.comfyClass };
}

/** The node with that id in the SAME graph, if it still has the same type; else null. */
export function resolveNode(ref) {
    try {
        const n = ref?.graph?.getNodeById?.(ref.id);
        if (!n || n.graph !== ref.graph) return null;
        if ((n.type ?? n.comfyClass) !== ref.type) return null;
        return n;
    } catch (_e) { return null; }
}

/** name -> value copy of every named widget. */
export function snapshotWidgets(node) {
    const out = new Map();
    for (const w of node?.widgets || []) {
        if (w?.name) out.set(w.name, cloneValue(w.value));
    }
    return out;
}

/**
 * Put snapshot values back WITHOUT firing widget callbacks (no fetches, no node spawning), then one onRestore hook,
 * then callbacks only for the widget names listed in opts.notifyOnRestore.
 */
export function restoreWidgets(node, snap, customSnap, opts = {}) {
    const notify = new Set(opts.notifyOnRestore || []);
    for (const w of node.widgets || []) {
        if (!w?.name || !snap?.has(w.name)) continue;
        const v = snap.get(w.name);
        if (w.value === v) continue;
        quietSet(w, cloneValue(v));
    }
    try { opts.onRestore?.(node, customSnap); } catch (_e) { /* ignore */ }
    for (const w of node.widgets || []) {
        if (notify.has(w?.name)) { try { w.callback?.(w.value); } catch (_e) { /* ignore */ } }
    }
    try { node.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
}

/**
 * Write a widget value without firing its callback. DOM widgets (multiline text etc.) call the callback from their
 * value setter (frontend 1.61 domWidget.js), so they are written through options.setValue, which is what that setter
 * uses underneath.
 */
export function quietSet(w, v) {
    if (typeof w?.options?.setValue === "function" && typeof w?.options?.getValue === "function") {
        w.options.setValue(v);
    } else {
        w.value = v;
    }
}

async function saveAsOneUndoStep(node, fn) {
    const canvas = globalThis.comfyAPI?.app?.app?.canvas ?? globalThis.app?.canvas;
    const graph = node.graph;
    try { canvas?.emitBeforeChange?.(); } catch (_e) { /* ignore */ }
    try { graph?.beforeChange?.(); } catch (_e) { /* ignore */ }
    try {
        return await fn();
    } finally {
        try { graph?.afterChange?.(); } catch (_e) { /* ignore */ }
        try { canvas?.emitAfterChange?.(); } catch (_e) { /* ignore */ }
        try { node.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
    }
}

// ── Window-editor registry + the "Open editor" entry points ─────────────────
// Shared through globalThis so vendored copies of this file in other packs register into one map.
const REG = (globalThis.__C2C_WINDOW_EDITORS__ ??= new Map());

/** Register how to open the window editor for a node type: open(node) -> void. */
export function registerWindowEditor(nodeType, open) { REG.set(nodeType, open); }

/** True while a core LiteGraph value prompt (.graphdialog) is up; the window never opens over it. */
function coreDialogOpen() { return !!document.querySelector(".graphdialog"); }

/**
 * Open the registered window editor for `node`. Returns a plain-English reason when it cannot, else "".
 */
export function openWindowEditorFor(node) {
    if (!node) return "Select one node that has a C2C editor window (for example Mask Placement), then try again.";
    const open = REG.get(node.type ?? node.comfyClass) || REG.get(node.comfyClass);
    if (!open) return `"${node.title || node.type}" has no C2C editor window. Select a node that has one (for example Mask Placement).`;
    if (coreDialogOpen()) return "Close the open value prompt first, then open the editor.";
    if (document.querySelector(".c2c-ui-editor-overlay")) return "An editor window is already open. Save or close it first.";
    open(node);
    return "";
}

/** Uniform on-node "Open editor" button (a serialize:false widget APPENDED last, so saved values never shift). */
export function addOpenEditorButton(node, label = "Open editor") {
    if (node.widgets?.some((w) => w?.name === "c2c_open_editor")) return null;
    const w = node.addWidget("button", label, null, () => {
        const why = openWindowEditorFor(node);
        if (why) { try { globalThis.comfyAPI?.app?.app?.extensionManager?.toast?.add?.({ severity: "warn", summary: "C2C editor", detail: why, life: 4000 }); } catch (_e) { /* ignore */ } }
    }, { serialize: false });
    if (w) { w.name = "c2c_open_editor"; w.label = label; w.serialize = false; }
    return w;
}
