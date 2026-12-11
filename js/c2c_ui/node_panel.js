/**
 * c2c_ui/node_panel.js — the only way a C2C node mounts a DOM widget.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { adaptiveCanvasOnly, installResizeFloor, keepShownHeight, measureRootContent } from "./nodes2.js";

const PANEL_STYLE_ID = "c2c-ui-panel-vue-row";

/**
 * L9.493 r2: Nodes 2.0 gives a widget with computeSize a fixed-height row (.lg-node-widget), but centres the control
 * in an auto-height grid track, so a root with height:100% took its CONTENT height (a chart canvas keeps its last px
 * height) and overflowed centred: up over the rows above and down past the node (Sigma Inspector, HDR Train, Tone
 * Compensate, Pose Puppeteer, Subject Crop, Drift QC, and the status strip next to them). These page-wide rules
 * stretch that control to the row and clip the panel to it. They match only inside a Vue widget row, so the classic
 * canvas (where core sets the element height itself) is unchanged.
 */
function ensurePanelRowStyle() {
    if (typeof document === "undefined" || document.getElementById(PANEL_STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = PANEL_STYLE_ID;
    style.textContent = [
        ".lg-node-widget div:has(> div > .c2c-ui-panel){align-self:stretch;grid-template-rows:minmax(0,1fr);min-height:0;}",
        ".lg-node-widget div:has(> .c2c-ui-panel){min-height:0;height:100%;}",
        ".lg-node-widget .c2c-ui-panel{min-height:0;max-height:100%;overflow:hidden;box-sizing:border-box;}",
    ].join("");
    document.head.appendChild(style);
}

/** The same for a DOM widget that does not come from mountPanel: it fills its Nodes 2.0 row and stays inside it. */
export function fillVueRow(root) {
    root.classList.add("c2c-ui-panel");
    ensurePanelRowStyle();
}

/**
 * Mount a C2C panel inside a ComfyUI node.
 *
 * ComfyUI sizes the DOM element to computedHeight - 4 - (margin ? 2*margin - 4 : 0).
 * With margin=4 and reserved = minHeight + 2*margin, the element gets exactly minHeight.
 *
 * @param {object} node
 * @param {string} name
 * @param {HTMLElement} root
 * @param {{minHeight: number, margin?: number, fill?: boolean}} opts
 * @returns {object}
 */
export function mountPanel(node, name, root, opts) {
    const margin = opts.margin ?? 4;
    const minHeight = opts.minHeight;
    const reserved = minHeight + 2 * margin;

    ensureStyles();
    root.classList.add("c2c-ui", "c2c-ui-panel");
    ensurePanelRowStyle();
    if (opts.fill) {
        root.style.flex = "1";
        root.style.minHeight = "0";
    }

    const widget = node.addDOMWidget(name, "div", root, {
        serialize: false,
        margin,
        getMinHeight: () => reserved,
    });

    widget.computeSize = (w) => [w, reserved];
    adaptiveCanvasOnly(widget);

    keepShownHeight(node);

    const uninstallFloor = installResizeFloor(root, measureRootContent);

    let ro = null;
    if (typeof ResizeObserver !== "undefined") {
        ro = new ResizeObserver((entries) => {
            if (typeof widget.onPanelResize === "function") {
                widget.onPanelResize(entries);
            }
        });
        ro.observe(root);
    }
    widget.onPanelResize = null;

    const origRemoved = node.onRemoved;
    node.onRemoved = function (...args) {
        try { ro?.disconnect(); } catch (_e) { /* ignore */ }
        try { uninstallFloor(); } catch (_e) { /* ignore */ }
        return origRemoved?.apply(this, args);
    };

    return widget;
}
