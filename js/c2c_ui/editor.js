/**
 * c2c_ui/editor.js — full-screen C2C editor shell.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { wolfMark } from "../lazy/c2c_ui_wolf.mjs";
import { button } from "./components.js";

const FOCUSABLE = 'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';
const WIN_STORAGE_KEY = "c2c.editor.windowState.v1";
const MIN_WIN_W = 640;
const MIN_WIN_H = 440;

function loadWindowPrefs() {
    try {
        const raw = localStorage.getItem(WIN_STORAGE_KEY);
        if (!raw) return null;
        const d = JSON.parse(raw);
        if (d && typeof d === "object") return d;
    } catch (_e) { /* private mode / disabled storage */ }
    return null;
}

function saveWindowPrefs(state) {
    try { localStorage.setItem(WIN_STORAGE_KEY, JSON.stringify(state)); } catch (_e) { /* ignore */ }
}

function defaultFloatingRect() {
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    const w = Math.max(MIN_WIN_W, Math.min(vw - 40, Math.round(vw * 0.88)));
    const h = Math.max(MIN_WIN_H, Math.min(vh - 40, Math.round(vh * 0.86)));
    return { x: Math.max(12, Math.round((vw - w) / 2)), y: Math.max(12, Math.round((vh - h) / 2)), w, h };
}

function clampRect(r) {
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 800;
    const w = Math.max(Math.min(MIN_WIN_W, vw - 16), Math.min(vw - 16, Math.round(r.w)));
    const h = Math.max(Math.min(MIN_WIN_H, vh - 16), Math.min(vh - 16, Math.round(r.h)));
    const x = Math.max(8, Math.min(vw - w - 8, Math.round(r.x)));
    const y = Math.max(8, Math.min(vh - Math.min(h, 52) - 8, Math.round(r.y)));
    return { x, y, w, h };
}

/**
 * Attach Floating / Fullscreen / Peek-Shade + drag + 8-way resize controls to any modal panel.
 * Returns { setMode, getMode, destroy, bar }.
 */
export function attachWindowControls(panel, header, opts = {}) {
    const saved = loadWindowPrefs();
    let mode = opts.initialMode || saved?.mode || "floating";
    if (!["floating", "fullscreen", "shaded"].includes(mode)) mode = "floating";
    if (mode === "shaded") mode = "floating";
    let prevMode = mode;
    let rect = clampRect(saved?.rect || defaultFloatingRect());

    const backdrop = opts.backdrop || null;
    const notifyResize = () => {
        try { opts.onResize?.(); } catch (_e) { /* ignore */ }
        try { window.dispatchEvent(new Event("resize")); } catch (_e) { /* ignore */ }
    };

    const bar = document.createElement("div");
    bar.className = "c2c-ui-editor__win-ctrls";

    const mkBtn = (text, title, next) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-ui-editor__win-btn";
        b.textContent = text;
        b.title = title;
        b.addEventListener("click", (e) => {
            e.stopPropagation();
            if (next === "shaded") {
                setMode(mode === "shaded" ? prevMode : "shaded");
            } else {
                setMode(next);
            }
        });
        return b;
    };

    const floatBtn = mkBtn("Window", "Floating draggable & resizable window", "floating");
    const fullBtn  = mkBtn("Full",   "Fullscreen studio view (double-click titlebar)", "fullscreen");
    const peekBtn  = mkBtn("Peek",   "Collapse to titlebar to inspect the node graph underneath", "shaded");
    bar.appendChild(floatBtn);
    bar.appendChild(fullBtn);
    bar.appendChild(peekBtn);

    const handles = [];
    for (const dir of ["n", "s", "e", "w", "nw", "ne", "sw", "se"]) {
        const h = document.createElement("div");
        h.className = `c2c-ui-editor__resize c2c-ui-editor__resize--${dir}`;
        h.dataset.dir = dir;
        h.addEventListener("pointerdown", (e) => {
            if (mode !== "floating" || e.button !== 0) return;
            e.preventDefault();
            e.stopPropagation();
            const startX = e.clientX;
            const startY = e.clientY;
            const start = { ...rect };
            const onMove = (ev) => {
                const dx = ev.clientX - startX;
                const dy = ev.clientY - startY;
                const next = { ...start };
                if (dir.includes("e")) next.w = start.w + dx;
                if (dir.includes("s")) next.h = start.h + dy;
                if (dir.includes("w")) {
                    const nw = Math.max(MIN_WIN_W, start.w - dx);
                    next.x = start.x + (start.w - nw);
                    next.w = nw;
                }
                if (dir.includes("n")) {
                    const nh = Math.max(MIN_WIN_H, start.h - dy);
                    next.y = start.y + (start.h - nh);
                    next.h = nh;
                }
                rect = clampRect(next);
                applyGeometry();
                notifyResize();
            };
            const onUp = () => {
                window.removeEventListener("pointermove", onMove, true);
                window.removeEventListener("pointerup", onUp, true);
                saveWindowPrefs({ mode, rect });
                notifyResize();
            };
            window.addEventListener("pointermove", onMove, true);
            window.addEventListener("pointerup", onUp, true);
        });
        panel.appendChild(h);
        handles.push(h);
    }

    const applyGeometry = () => {
        panel.classList.toggle("c2c-ui-editor--floating", mode === "floating");
        panel.classList.toggle("c2c-ui-editor--fullscreen", mode === "fullscreen");
        panel.classList.toggle("c2c-ui-editor--shaded", mode === "shaded");
        if (backdrop) backdrop.hidden = mode !== "floating";
        if (mode === "fullscreen") {
            panel.style.left = "0px";
            panel.style.top = "0px";
            panel.style.right = "0px";
            panel.style.bottom = "0px";
            panel.style.width = "";
            panel.style.height = "";
        } else if (mode === "shaded") {
            rect = clampRect(rect);
            panel.style.left = `${rect.x}px`;
            panel.style.top = `${rect.y}px`;
            panel.style.right = "auto";
            panel.style.bottom = "auto";
            panel.style.width = `${Math.min(rect.w, 680)}px`;
            panel.style.height = "";
        } else {
            rect = clampRect(rect);
            panel.style.left = `${rect.x}px`;
            panel.style.top = `${rect.y}px`;
            panel.style.right = "auto";
            panel.style.bottom = "auto";
            panel.style.width = `${rect.w}px`;
            panel.style.height = `${rect.h}px`;
        }
        floatBtn.setAttribute("aria-pressed", mode === "floating" ? "true" : "false");
        fullBtn.setAttribute("aria-pressed", mode === "fullscreen" ? "true" : "false");
        peekBtn.setAttribute("aria-pressed", mode === "shaded" ? "true" : "false");
    };

    const setMode = (next) => {
        if (next === "shaded" && mode !== "shaded") prevMode = mode;
        mode = next;
        applyGeometry();
        if (mode !== "shaded") saveWindowPrefs({ mode, rect });
        requestAnimationFrame(notifyResize);
    };

    // Drag by header bar in floating or shaded mode
    const onHeaderDown = (e) => {
        if (e.button !== 0 || mode === "fullscreen") return;
        if (e.target.closest("button,input,select,textarea,a")) return;
        e.preventDefault();
        panel.classList.add("c2c-ui-editor--dragging");
        const startX = e.clientX;
        const startY = e.clientY;
        const start = { ...rect };
        const onMove = (ev) => {
            rect = clampRect({ ...start, x: start.x + (ev.clientX - startX), y: start.y + (ev.clientY - startY) });
            applyGeometry();
        };
        const onUp = () => {
            panel.classList.remove("c2c-ui-editor--dragging");
            window.removeEventListener("pointermove", onMove, true);
            window.removeEventListener("pointerup", onUp, true);
            if (mode !== "shaded") saveWindowPrefs({ mode, rect });
        };
        window.addEventListener("pointermove", onMove, true);
        window.addEventListener("pointerup", onUp, true);
    };

    const onHeaderDblClick = (e) => {
        if (e.target.closest("button,input,select,textarea,a")) return;
        setMode(mode === "fullscreen" ? "floating" : "fullscreen");
    };

    const onWinResize = () => {
        if (mode !== "fullscreen") {
            rect = clampRect(rect);
            applyGeometry();
        }
    };

    header.addEventListener("pointerdown", onHeaderDown);
    header.addEventListener("dblclick", onHeaderDblClick);
    window.addEventListener("resize", onWinResize);
    applyGeometry();

    return {
        bar,
        setMode,
        getMode: () => mode,
        destroy() {
            header.removeEventListener("pointerdown", onHeaderDown);
            header.removeEventListener("dblclick", onHeaderDblClick);
            window.removeEventListener("resize", onWinResize);
            for (const h of handles) h.remove();
        },
    };
}

/**
 * @param {{title: string, left?: HTMLElement, right?: HTMLElement, centre?: HTMLElement, onSave?: () => void|boolean|Promise<void|boolean>, onClose?: () => void, onUndo?: () => void, onRedo?: () => void, onResize?: () => void, windowMode?: "floating"|"fullscreen", help?: () => void, hints?: string|string[]}} opts
 * @returns {{close: () => void, setDirty: (d: boolean) => void, setStatus: (t: string) => void, setWindowMode: (m: string) => void, el: HTMLElement}}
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

    const backdrop = document.createElement("div");
    backdrop.className = "c2c-ui-editor-backdrop";
    document.body.appendChild(backdrop);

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

    const winCtrls = attachWindowControls(overlay, header, {
        backdrop,
        initialMode: opts.windowMode,
        onResize: opts.onResize,
    });

    const undoBtn = button("Undo", { disabled: !opts.onUndo, onClick: () => opts.onUndo?.() });
    const redoBtn = button("Redo", { disabled: !opts.onRedo, onClick: () => opts.onRedo?.() });
    const helpBtn = button("Help", { disabled: !opts.help, onClick: () => opts.help?.() });
    headerActions.appendChild(winCtrls.bar);
    headerActions.appendChild(undoBtn);
    headerActions.appendChild(redoBtn);
    headerActions.appendChild(helpBtn);

    header.appendChild(brand);
    header.appendChild(title);
    header.appendChild(headerActions);

    // Live Busy / Progress bar + Stop button (POST /interrupt) — event-driven via ComfyUI WS, zero polling
    const busyBar = document.createElement("div");
    busyBar.className = "c2c-ui-editor__busy";
    busyBar.hidden = true;
    const busyText = document.createElement("span");
    busyText.className = "c2c-ui-editor__busy-text";
    busyText.textContent = "Working…";
    const busyTrack = document.createElement("div");
    busyTrack.className = "c2c-ui-editor__busy-track";
    const busyFill = document.createElement("div");
    busyFill.className = "c2c-ui-editor__busy-fill";
    busyTrack.appendChild(busyFill);
    const stopBtn = document.createElement("button");
    stopBtn.type = "button";
    stopBtn.className = "c2c-ui-editor__stop";
    stopBtn.textContent = "Stop";
    stopBtn.title = "Interrupt active backend run (POST /interrupt)";
    stopBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        stopBtn.disabled = true;
        busyText.textContent = "Stopping…";
        try {
            const apiObj = globalThis.comfyAPI?.api?.api ?? globalThis.app?.api;
            if (apiObj?.interrupt) await apiObj.interrupt();
            else if (apiObj?.fetchApi) await apiObj.fetchApi("/interrupt", { method: "POST" });
            else await fetch("/interrupt", { method: "POST" });
            opts.onStop?.();
        } catch (_err) { /* ignore */ }
        finally { setTimeout(() => { stopBtn.disabled = false; }, 400); }
    });
    busyBar.append(busyText, busyTrack, stopBtn);

    const setBusy = (active, text = "Working…", pct = null) => {
        busyBar.hidden = !active;
        if (!active) return;
        busyText.textContent = text || "Working…";
        if (pct === null || pct === undefined) {
            busyFill.style.width = "100%";
            busyFill.style.opacity = "0.45";
        } else {
            busyFill.style.opacity = "1";
            busyFill.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
        }
    };

    // Actionable Error banner with optional one-click Fix button
    const errBar = document.createElement("div");
    errBar.className = "c2c-ui-editor__error";
    errBar.setAttribute("role", "alert");
    errBar.hidden = true;
    const errMsg = document.createElement("span");
    errMsg.className = "c2c-ui-editor__error-msg";
    const errFixBtn = document.createElement("button");
    errFixBtn.type = "button";
    errFixBtn.className = "c2c-ui-editor__error-fix";
    errFixBtn.hidden = true;
    const errCloseBtn = document.createElement("button");
    errCloseBtn.type = "button";
    errCloseBtn.className = "c2c-ui-editor__error-close";
    errCloseBtn.textContent = "×";
    errCloseBtn.title = "Dismiss error";
    errCloseBtn.addEventListener("click", () => { errBar.hidden = true; });
    errBar.append(errMsg, errFixBtn, errCloseBtn);

    let activeFixHandler = null;
    errFixBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        try { activeFixHandler?.(); } catch (_err) { /* ignore */ }
    });

    const clearError = () => {
        errBar.hidden = true;
        errFixBtn.hidden = true;
        activeFixHandler = null;
    };

    const showError = (message, fix = null) => {
        if (!message) { clearError(); return; }
        errMsg.textContent = String(message);
        errBar.hidden = false;
        activeFixHandler = null;
        errFixBtn.hidden = true;
        if (fix && typeof fix === "object") {
            const label = fix.label || (fix.widget ? `Fix ${String(fix.widget).replace(/_/g, " ")}` : "Fix");
            errFixBtn.textContent = label;
            errFixBtn.hidden = false;
            activeFixHandler = () => {
                if (typeof fix.onClick === "function") {
                    fix.onClick();
                    clearError();
                    return;
                }
                const live = ref ? resolveNode(ref) : opts.node;
                if (fix.widget && live) {
                    const w = (live.widgets || []).find((x) => x?.name === fix.widget);
                    if (w && fix.action === "set_widget" && "value" in fix) {
                        w.value = fix.value;
                        w.callback?.(fix.value);
                        live.setDirtyCanvas?.(true, true);
                        dirty = true;
                        clearError();
                        return;
                    }
                    // Highlight matching control row inside the Studio Window if present
                    const targetRow = [...overlay.querySelectorAll(".c2c-ui-row")].find((r) => {
                        const lbl = (r.querySelector(".c2c-ui-row__label")?.textContent || "").toLowerCase();
                        return lbl.includes(String(fix.widget).replace(/_/g, " ").toLowerCase());
                    });
                    if (targetRow) {
                        targetRow.classList.add("is-fix-highlight");
                        targetRow.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
                        targetRow.querySelector("select,input,button")?.focus?.();
                        setTimeout(() => targetRow.classList.remove("is-fix-highlight"), 2500);
                    }
                }
                clearError();
            };
        }
    };

    // Listen to ComfyUI WS execution/progress events for opts.node (no polling; subgraph-safe composite ID)
    const wsApi = globalThis.comfyAPI?.api?.api ?? globalThis.app?.api;
    const _resolveExecId = (node) => {
        if (!node || node.id == null) return null;
        const root = globalThis.app?.rootGraph ?? globalThis.app?.graph;
        const tg = node.graph;
        if (!root || !tg || tg === root) return String(node.id);
        const walk = (g, prefix, seen) => {
            if (!g || seen.has(g)) return null;
            seen.add(g);
            for (const n of g._nodes || g.nodes || []) {
                const inner = n?.subgraph || n?.graph_data || n?._subgraphInstance;
                if (!inner) continue;
                const next = prefix ? `${prefix}:${n.id}` : String(n.id);
                if (inner === tg) return `${next}:${node.id}`;
                const deeper = walk(inner, next, seen);
                if (deeper) return deeper;
            }
            return null;
        };
        return walk(root, "", new Set()) || String(node.id);
    };
    const targetNodeId = _resolveExecId(opts.node);
    const matchNode = (id) => {
        if (targetNodeId == null || id == null) return false;
        const s = String(id);
        if (s === targetNodeId) return true;
        // Only match bare local ID when node lives in root graph (never collide root vs subgraph)
        return !targetNodeId.includes(":") && !s.includes(":") && s === targetNodeId;
    };
    const onWsExecuting = (ev) => {
        if (closed || !targetNodeId) return;
        const id = ev?.detail;
        if (matchNode(id)) setBusy(true, `${opts.title || "Node"} — running…`, 5);
        else if (!busyBar.hidden) setBusy(false);
    };
    const onWsProgress = (ev) => {
        if (closed || !targetNodeId) return;
        const d = ev?.detail;
        if (!d || !d.max || !matchNode(d.node)) return;
        const pct = (Number(d.value || 0) / Number(d.max)) * 100;
        setBusy(true, `Step ${d.value}/${d.max} (${Math.round(pct)}%)`, pct);
    };
    const onWsError = (ev) => {
        if (closed || !targetNodeId) return;
        const d = ev?.detail;
        if (matchNode(d?.node_id)) {
            setBusy(false);
            showError(d?.exception_message || "Execution error — check console.", d?.fix || null);
        }
    };
    if (wsApi?.addEventListener && targetNodeId) {
        wsApi.addEventListener("executing", onWsExecuting);
        wsApi.addEventListener("progress", onWsProgress);
        wsApi.addEventListener("execution_error", onWsError);
    }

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
    overlay.appendChild(busyBar);
    overlay.appendChild(errBar);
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
        if (wsApi?.removeEventListener && targetNodeId) {
            wsApi.removeEventListener("executing", onWsExecuting);
            wsApi.removeEventListener("progress", onWsProgress);
            wsApi.removeEventListener("execution_error", onWsError);
        }
        try { winCtrls.destroy(); } catch (_e) { /* ignore */ }
        try { opts.onClose?.(); } catch (_e) { /* ignore */ }
        backdrop.remove();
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
        // Studio keyboard shortcuts (only when no Ctrl/Cmd/Alt modifier and not typing)
        if (!mod && !e.altKey) {
            if (e.code === "KeyF" && !opts.disableWindowKeys) {
                e.preventDefault();
                winCtrls.setMode(winCtrls.getMode() === "fullscreen" ? "floating" : "fullscreen");
                return;
            }
            if (e.code === "KeyP" && !opts.disableWindowKeys) {
                e.preventDefault();
                winCtrls.setMode(winCtrls.getMode() === "shaded" ? "floating" : "shaded");
                return;
            }
            if (e.code === "KeyJ" && opts.onShuttle) { e.preventDefault(); opts.onShuttle(-1); return; }
            if (e.code === "KeyK" && opts.onShuttle) { e.preventDefault(); opts.onShuttle(0); return; }
            if (e.code === "KeyL" && opts.onShuttle) { e.preventDefault(); opts.onShuttle(1); return; }
            if (e.code === "ArrowLeft" && opts.onStepFrame) { e.preventDefault(); opts.onStepFrame(-1); return; }
            if (e.code === "ArrowRight" && opts.onStepFrame) { e.preventDefault(); opts.onStepFrame(1); return; }
            if ((e.key === "+" || e.key === "=") && opts.onClickMode) { e.preventDefault(); opts.onClickMode(1); return; }
            if (e.key === "-" && opts.onClickMode) { e.preventDefault(); opts.onClickMode(-1); return; }
            if (e.code === "KeyO" && opts.onToggleOnion) { e.preventDefault(); opts.onToggleOnion(); return; }
            if (e.key === "Enter" && opts.onPrimaryAction) { e.preventDefault(); opts.onPrimaryAction(); return; }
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
        setBusy,
        showError,
        clearError,
        setWindowMode(m) { winCtrls.setMode(m); },
        /** The live node (re-found by graph + id + type), or null when it was deleted or replaced. */
        resolveNode() { return ref ? resolveNode(ref) : null; },
    };
}

/**
 * Persist Studio Window view state (zoom, frame, subject, onionSkin, etc.) on node.properties
 * so Close/reopen and workflow save/reload restore the exact view.
 */
export function createWindowViewState(node, defaults = {}) {
    const PROP = "c2c_win_state";
    const read = () => {
        const cur = node?.properties?.[PROP];
        return { ...defaults, ...(cur && typeof cur === "object" ? cur : {}) };
    };
    const write = (patch) => {
        if (!node) return read();
        node.properties = node.properties || {};
        node.properties[PROP] = { ...read(), ...patch };
        return node.properties[PROP];
    };
    return { read, write };
}

/**
 * Track Health strip for mask/tracking timelines: colours each frame by IoU to previous frame
 * and relative mask area jump (green = clean, amber = shift, crimson = jump/drop, dim = empty).
 * Click any frame cell to jump straight to that frame.
 */
export function createTrackHealthStrip({ onSeek } = {}) {
    const root = document.createElement("div");
    root.className = "c2c-ui-health";
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", "Track health per frame");
    let cells = [];
    let currentFrame = -1;

    const update = ({ area_per_frame = [], iou_to_prev = [], edge_align = [], colour_sep = [], metric = "iou" } = {}) => {
        const n = Math.max(area_per_frame.length, iou_to_prev.length, edge_align.length, colour_sep.length);
        root.replaceChildren();
        cells = [];
        for (let i = 0; i < n; i++) {
            const area = Number(area_per_frame[i] ?? 0);
            const prevArea = i > 0 ? Number(area_per_frame[i - 1] ?? area) : area;
            const iou = iou_to_prev[i] !== undefined && iou_to_prev[i] !== null ? Number(iou_to_prev[i]) : null;
            const ea = edge_align[i] !== undefined && edge_align[i] !== null ? Number(edge_align[i]) : null;
            const cs = colour_sep[i] !== undefined && colour_sep[i] !== null ? Number(colour_sep[i]) : null;
            const areaDelta = prevArea > 1e-6 ? Math.abs(area - prevArea) / prevArea : (area > 1e-6 ? 1 : 0);
            let cls = "is-good";
            if (area <= 1e-6) {
                cls = "is-empty";
            } else if (metric === "edge_align" && ea !== null) {
                if (ea < 1.0) cls = "is-bad";
                else if (ea < 1.5) cls = "is-warn";
            } else if (metric === "colour_sep" && cs !== null) {
                if (cs < 0.7) cls = "is-bad";
                else if (cs < 1.5) cls = "is-warn";
            } else {
                if ((iou !== null && iou < 0.65) || areaDelta > 0.35) cls = "is-bad";
                else if ((iou !== null && iou < 0.85) || areaDelta > 0.15) cls = "is-warn";
            }

            const cell = document.createElement("div");
            cell.className = `c2c-ui-health__cell ${cls}${i === currentFrame ? " is-cur" : ""}`;
            const pctArea = (area * 100).toFixed(1);
            const iouTxt = iou !== null ? ` · IoU ${iou.toFixed(2)}` : "";
            const eaTxt = ea !== null ? ` · Edge ${ea.toFixed(2)}` : "";
            const csTxt = cs !== null ? ` · ColSep ${cs.toFixed(2)}` : "";
            cell.title = `Frame ${i}: mask ${pctArea}%${iouTxt}${eaTxt}${csTxt}`;
            cell.addEventListener("click", (e) => {
                e.stopPropagation();
                onSeek?.(i);
            });
            root.appendChild(cell);
            cells.push(cell);
        }
    };

    const setCurrentFrame = (f) => {
        currentFrame = f;
        for (let i = 0; i < cells.length; i++) cells[i].classList.toggle("is-cur", i === f);
    };

    return { el: root, update, setCurrentFrame };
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
