// Shared widget show/hide helper for MEC nodes.
//
// Modern ComfyUI renders many widgets via DOM (number inputs, textareas,
// combo selects). Setting ``widget.type = "hidden"`` and collapsing
// ``computeSize`` only fixes the LiteGraph layout — the DOM element and
// its ``.dom-widget`` wrapper stay visible on top of the node, producing
// the "I toggled false then true and the field never came back / never
// went away" symptom. This helper toggles BOTH layers and remembers the
// original styles so re-showing restores them exactly.
//
// Usage:
//     import { setWidgetVisible } from "./_widget_visibility.js";
//     setWidgetVisible(w, true);   // show
//     setWidgetVisible(w, false);  // hide

export function setWidgetVisible(widget, visible) {
    if (!widget) return;
    // L9.426: a widget card (c2c_ui/widget_card.js) stands in for this widget. The owner's verdict decides whether its
    // card ROW shows; the standard widget itself stays hidden under the card (one visibility owner, no double rows).
    if (widget.__c2cCard && !widget.__c2cCard.disposed) {
        widget.__c2cWanted = !!visible;
        // Keep __mec_hidden aligned with owner intent so _c2c_node_layout, c2c_save_video,
        // c2c_mode_widgets, and video_comparer_c2c stay in sync when toggling sections/modes.
        if (visible) delete widget.__mec_hidden;
        else widget.__mec_hidden = true;
        widget.__c2cCard.refreshSoon?.();
        return;
    }
    if (visible) {
        if ("__mec_origComputeSize" in widget) {
            const cs = widget.__mec_origComputeSize;
            if (cs === undefined) delete widget.computeSize; else widget.computeSize = cs;
            delete widget.__mec_origComputeSize;
        }
        if ("__mec_origComputeLayoutSize" in widget) {
            const cls = widget.__mec_origComputeLayoutSize;
            if (cls === undefined) delete widget.computeLayoutSize; else widget.computeLayoutSize = cls;
            delete widget.__mec_origComputeLayoutSize;
        }
        if ("__mec_origDraw" in widget) {
            const dr = widget.__mec_origDraw;
            if (dr === undefined) delete widget.draw; else widget.draw = dr;
            delete widget.__mec_origDraw;
        }
        widget.hidden = false;
        const el = widget.element;
        if (el) {
            if ("__mec_origElDisplay" in widget) {
                const d = widget.__mec_origElDisplay;
                el.style.display = d ?? "";
                delete widget.__mec_origElDisplay;
            } else {
                el.style.display = "";
            }
            const wrap = el.parentElement;
            if (wrap && wrap.classList?.contains("dom-widget")) {
                if ("__mec_origWrapDisplay" in widget) {
                    const d = widget.__mec_origWrapDisplay;
                    wrap.style.display = d ?? "";
                    delete widget.__mec_origWrapDisplay;
                } else {
                    wrap.style.display = "";
                }
            }
        }
        delete widget.__mec_hidden;
        if (widget.options) widget.options.hidden = false;
    } else {
        // NEVER overwrite widget.type = "hidden" — keeping widget.type intact preserves
        // ComfyUI's "Convert Widget to Input" and KJNodes GetNode/SetNode wiring!
        if (!("__mec_origComputeSize" in widget)) widget.__mec_origComputeSize = widget.computeSize;
        if (!("__mec_origComputeLayoutSize" in widget)) widget.__mec_origComputeLayoutSize = widget.computeLayoutSize;
        if (!("__mec_origDraw" in widget)) widget.__mec_origDraw = widget.draw;
        widget.computeSize = () => [0, -4];
        widget.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
        widget.draw = () => {};
        widget.hidden = true;
        widget.options = widget.options || {};
        widget.options.hidden = true;
        const el = widget.element;
        if (el) {
            if (!("__mec_origElDisplay" in widget)) widget.__mec_origElDisplay = el.style.display;
            el.style.display = "none";
            const wrap = el.parentElement;
            if (wrap && wrap.classList?.contains("dom-widget")) {
                if (!("__mec_origWrapDisplay" in widget)) widget.__mec_origWrapDisplay = wrap.style.display;
                wrap.style.display = "none";
            }
        }
        widget.__mec_hidden = true;
    }
}

export function setHidden(widget, hidden) {
    setWidgetVisible(widget, !hidden);
}

// ---------------------------------------------------------------------------
// Nodes 2.0 (Comfy.VueNodes.Enabled) compatibility.
//
// The Vue renderer builds each node's widget rows from a snapshot and decides
// visibility from `widget.options.hidden` — it ignores the legacy
// `type = "hidden"` / `computeSize = [0,-4]` collapse, rendering an empty row
// for every hidden widget (hundreds of px of dead space on mode-gated nodes).
// The snapshot only rebuilds when a widget is ADDED, so after a batch of
// hide/show changes we (1) mirror the legacy hidden state into
// `options.hidden` for every widget, then (2) nudge the rebuild by adding and
// immediately removing a throwaway widget (never rendered — the splice lands
// before the snapshot recomputes on the next frame).
// ---------------------------------------------------------------------------

function _vueNodesActive() {
    try {
        return window.app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled") === true;
    } catch (_) { return false; }
}

function _vueNodeEl(node) {
    if (!node || node.id == null || typeof document === "undefined") return null;
    const shown = window.app?.canvas?.graph;
    if (shown && node.graph && node.graph !== shown) return null;
    const id = String(node.id);
    const sel = typeof CSS !== "undefined" && CSS.escape ? CSS.escape(id) : id.replace(/["\\]/g, "\\$&");
    try { return document.querySelector(`[data-node-id="${sel}"]`); } catch (_) { return null; }
}

function _isPromotedSubgraphWidget(node, w) {
    const g = node?.graph;
    if (!g || !w?.name) return false;
    const slot = node.inputs?.find((i) => i?.widget?.name === w.name || i?.__c2cOrigWidget?.name === w.name);
    if (!slot || slot.link == null) return false;
    const L = g.links;
    const link = L ? (typeof L.get === "function" ? L.get(slot.link) : L[slot.link]) : null;
    if (!link) return false;
    const inputId = g.inputNode?.id ?? -10;
    return link.origin_id === inputId || link.origin_id === -10;
}

export function vueSyncNodeWidgets(node) {
    if (!node?.widgets || !_vueNodesActive()) return;
    const mirrorHidden = () => {
        for (const w of node.widgets || []) {
            if (!w) continue;
            w.options = w.options || {};
            if (_isPromotedSubgraphWidget(node, w)) {
                w.options.hidden = false;
                continue;
            }
            // any "…hidden" type: the MaskOps spec folding uses "c2c-hidden"
            w.options.hidden = String(w.type).includes("hidden") || w.hidden === true;
        }
    };
    mirrorHidden();
    // Wait up to 60 frames if the Vue component for this node hasn't mounted yet (first-add L9.678).
    if (node.__mecVueNudgePending) return;
    node.__mecVueNudgePending = true;
    let wait = 60, settle = 2;
    const tick = () => {
        if (!node.graph) { node.__mecVueNudgePending = false; return; }
        if (!_vueNodeEl(node)) {
            if (--wait > 0) { requestAnimationFrame(tick); return; }
            node.__mecVueNudgePending = false;
            return;
        }
        if (--settle > 0) { requestAnimationFrame(tick); return; }
        node.__mecVueNudgePending = false;
        mirrorHidden();
        try {
            const d = node.addWidget("number", "__mec_vue_sync__", 0, () => {}, { serialize: false });
            const i = node.widgets.indexOf(d);
            if (i >= 0) node.widgets.splice(i, 1);
        } catch (_) { /* node may be mid-removal */ }
    };
    requestAnimationFrame(tick);
}

function _vueChromeHeight(el) {
    const fallback = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    if (!el) return fallback;
    const headerH = el.querySelector?.(".lg-node-header")?.offsetHeight || 0;
    let padBorder = 0;
    try {
        const cs = typeof getComputedStyle === "function" ? getComputedStyle(el) : null;
        if (cs) {
            padBorder = (parseFloat(cs.borderTopWidth) || 0) + (parseFloat(cs.borderBottomWidth) || 0)
                + (parseFloat(cs.paddingTop) || 0) + (parseFloat(cs.paddingBottom) || 0);
        }
    } catch (_) { /* ignore */ }
    return headerH > 0 ? Math.round(headerH + padBorder) : fallback;
}

export function rememberSavedNodeHeight(node, info) {
    const h = Number(info?.size?.[1]);
    if (!node || !Number.isFinite(h) || h <= 0) return;
    node.__c2cSavedH = h;
    node.__c2cFromWorkflow = true;
    if (node.__c2cSavedHTimer) clearTimeout(node.__c2cSavedHTimer);
    node.__c2cSavedHTimer = setTimeout(() => {
        node.__c2cSavedHTimer = null;
        delete node.__c2cSavedH;
    }, 1500);
}

export function clearSavedNodeHeight(node) {
    if (!node) return;
    if (node.__c2cSavedHTimer) {
        clearTimeout(node.__c2cSavedHTimer);
        node.__c2cSavedHTimer = null;
    }
    delete node.__c2cSavedH;
    node.__c2cFromWorkflow = false;
}

export function resolveSavedNodeHeight(node, minH, bloatMargin = 1500) {
    const saved = Number(node?.__c2cSavedH);
    if (!Number.isFinite(saved) || saved <= 0 || !(minH > 0)) return minH;
    return saved > minH + bloatMargin ? minH : Math.max(minH, saved);
}

// Nodes 2.0 keeps a node at least as tall as its content. Measure the natural content height synchronously by
// temporarily letting the node element shrink-wrap (style.height = "auto"), reading offsetHeight, subtracting the
// REAL rendered Vue header + border/padding (not hardcoded NODE_TITLE_HEIGHT=30, which caused +12-16px growth on
// every workflow swap), restoring style.height, and writing node.setSize([width, h]) ONCE.
function _vueLowZoomFallbackFit(node, healOnly = false) {
    try {
        if (!node || !(node.size?.length >= 2)) return;
        const cs = node.computeSize?.();
        const targetH = Array.isArray(cs) ? cs[1] : 0;
        if (!(targetH > 0)) return;
        if (Number(node.__c2cSavedH) > 0) {
            const desired = resolveSavedNodeHeight(node, targetH, 1500);
            if (Math.abs(node.size[1] - desired) >= 4) {
                node.setSize([node.size[0], desired]);
                node.setDirtyCanvas?.(true, true);
            }
            return;
        }
        const margin = healOnly ? 1500 : 200;
        if (node.size[1] > targetH + margin) {
            node.setSize([node.size[0], targetH]);
            node.setDirtyCanvas?.(true, true);
        }
    } catch (_) { /* node may be mid-removal */ }
}

function _scheduleLowZoomFallbackFit(node, healOnly = false) {
    if (!node || node.__mecLowZoomFitTimer) return;
    node.__mecLowZoomFitTimer = setTimeout(() => {
        node.__mecLowZoomFitTimer = null;
        _vueLowZoomFallbackFit(node, healOnly);
    }, 600);
}

export function vueFitNodeHeight(node, opts = {}) {
    if (!node || !_vueNodesActive()) return;
    const healOnly = Boolean(opts?.healBloatedOnly);
    if (node.__mecVueFitPending) {
        node.__mecVueFitQueued = true;
        if (!healOnly) node.__mecVueFitQueuedFull = true;
        return;
    }
    if (window.app?.configuringGraph) return;
    if ((window.app?.canvas?.ds?.scale ?? 1) < 0.5) {
        _scheduleLowZoomFallbackFit(node, healOnly);
        return;
    }
    node.__mecVueFitPending = true;
    let wait = 60, settle = 2;
    const done = () => {
        node.__mecVueFitPending = false;
        if (node.__mecVueFitQueued) {
            const full = !!node.__mecVueFitQueuedFull;
            node.__mecVueFitQueued = false;
            node.__mecVueFitQueuedFull = false;
            vueFitNodeHeight(node, { healBloatedOnly: !full });
        }
    };
    const step = () => {
        if (window.app?.configuringGraph) { done(); return; }
        if ((window.app?.canvas?.ds?.scale ?? 1) < 0.5) {
            _scheduleLowZoomFallbackFit(node, healOnly);
            done();
            return;
        }
        const el = _vueNodeEl(node);
        if ((!el || node.__mecVueNudgePending) && --wait > 0) { requestAnimationFrame(step); return; }
        if (--settle > 0) { requestAnimationFrame(step); return; }
        if (!el || !node.graph || el.offsetParent === null || el.offsetWidth < 120) { done(); return; }
        const width = node.size[0];
        const before = node.size[1];
        const chrome = _vueChromeHeight(el);
        let targetH = 0;
        try {
            const prevHeight = el.style.height;
            const prevMinHeight = el.style.minHeight;
            el.style.height = "auto";
            el.style.minHeight = "0px";
            const measured = el.offsetHeight || 0;
            el.style.height = prevHeight;
            el.style.minHeight = prevMinHeight;
            if (measured > chrome) targetH = measured - chrome;
        } catch (_) { /* fall back to computeSize below */ }
        done();
        try {
            if (!node.graph) return;
            if (Number(node.__c2cSavedH) > 0) {
                if (targetH > 0) {
                    const desired = resolveSavedNodeHeight(node, targetH, 1500);
                    if (Math.abs(before - desired) >= 4) {
                        node.setSize([width, desired]);
                        node.setDirtyCanvas?.(true, true);
                    }
                }
                return;
            }
            if (healOnly) {
                if (targetH > 0 && before > targetH + 1500) {
                    node.setSize([width, targetH]);
                    node.setDirtyCanvas?.(true, true);
                }
                return;
            }
            const nextH = targetH > 0 ? targetH : before;
            if (Math.abs(nextH - before) >= 4) {
                node.setSize([width, nextH]);
                node.setDirtyCanvas?.(true, true);
            }
            const cs = node.computeSize?.();
            const csH = Array.isArray(cs) ? cs[1] : 0;
            if (csH > 0 && node.size[1] > csH + 200) _scheduleLowZoomFallbackFit(node, false);
        } catch (_) { /* node may be mid-removal */ }
    };
    requestAnimationFrame(step);
}

export function vueNodesActive() {
    return _vueNodesActive();
}
