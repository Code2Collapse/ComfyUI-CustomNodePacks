/**
 * c2c_widget_cards.js — puts the shared widget card (js/c2c_ui/widget_card.js) on C2C nodes and the "?" help badge on
 * every C2C node of every pack (L9.423 / L9.426 Phase 0.2, owner decisions 2026-12-03).
 *
 * Cards (pilot set, one shape each; the rest of the packs follow per ledger):
 *   NumberLerpMEC        simple utility: a / b / t / curve, timing behind "More" (rows shown by `when`)
 *   VideoComparerC2C     settings rows above the viewer; which rows show is the A28 layout engine's call
 *   ImageMaskEditorC2C   the "Finish" options every mode shares (frame mode, grow, feather, threshold, invert)
 *   MaskOpsMEC           many modes: every widget row; mask_visibility.js stays the one visibility owner
 * Visibility owners keep deciding (js/_widget_visibility.js routes their setWidgetVisible to the card row), so a
 * card never fights c2c_mode_widgets / _c2c_node_layout / mask_visibility over a widget.
 *
 * Help: classic renderer = a "?" in the title bar (click opens the card); both renderers = node context menu
 * "About this node"; Nodes 2.0 has the "?" in the header of the nodes with a card. Content: the node's DESCRIPTION + tooltips (buildHelp).
 *
 * Setting: C2C › Appearance › Widget cards (c2c.ui.widgetCards, default on). Off = classic widgets back (live on the
 * open graph; any node created later follows the setting). The "?" badge follows c2c.ui.helpBadge.
 * Nothing here is saved: the card widget is serialize=false, open "More" folds live in node.properties.c2c_card_open.
 */
import { app } from "../../scripts/app.js";
import { mountWidgetCard, autoRows, openHelpCard, closeHelpCard, drawHelpBadge, hitsBadge, keepShownHeight, showBadge } from "./c2c_ui/index.js";
import { setWidgetVisible, vueFitNodeHeight, vueNodesActive, vueSyncNodeWidgets } from "./_widget_visibility.js";
import { stripeFor } from "./_c2c_brand.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";

const SETTING = "c2c.ui.widgetCards";
const BADGE_SETTING = "c2c.ui.helpBadge";
const C2C_PACKS = [
    "ComfyUI-CustomNodePacks", "ComfyUI-WanNodeExperiments", "ComfyUI-NukeMaxNodes", "ComfyUI-MiniMaxSuite",
    "ComfyUI-WanAnimatePreprocessV2", "ComfyUI-LTX-Enhanced", "ComfyUI-OmniScale", "ComfyUI-GLM_Image",
    "ComfyUI-WanAnimalPreprocessor", "ComfyUI-MiniMax-H3-Suite", "ComfyUI-NukeNodePack", "ComfyUI-WanAnimalPreprocess",
    "ComfyUI-H2Vault", "ComfyUI-MAGI2",
].map((p) => p.toLowerCase());

/** The pack folder of a definition ("custom_nodes.ComfyUI-X.nodes" -> "comfyui-x"), or null when not a C2C pack. */
export function c2cFolder(nodeData) {
    const mod = String(nodeData?.python_module || "").toLowerCase();
    const m = mod.match(/^custom_nodes\.([^.]+)/);
    if (!m) return null;
    const f = m[1].replace(/@.*$/, "");
    return C2C_PACKS.includes(f) ? f : null;
}

const notNormalised = (v) => String(v) !== "normalised t";

/** Pilot card configs: node type -> (nodeData) => rows. Ids, inputs, outputs and defaults are never changed. */
export const CARDS = {
    NumberLerpMEC: (d) => [
        { widget: "a", label: "From (a)" },
        { widget: "b", label: "To (b)" },
        { widget: "t", label: "Amount (t)", hint: true },
        // the lerp panel (js/c2c_lerp_panel.js) has the curve chips: no second copy in the card; the widget stays
        { widget: "curve", kind: "hidden" },
        { group: "more", label: "Keyframes & time" },
        { widget: "keyframes", label: "Keyframes", placeholder: "e.g. 0:0, 0.5:1, 1:0" },
        { widget: "time_mode", label: "Time mode" },
        { widget: "time", label: "Time", when: (v) => notNormalised(v.time_mode) },
        { widget: "duration", label: "Duration", when: (v) => notNormalised(v.time_mode) },
        { widget: "loop", label: "Loop", when: (v) => notNormalised(v.time_mode) },
    ],
    VideoComparerC2C: (d) => autoRows(d, {
        units: { preview_fps: "fps", frame_index: "f", b_offset: "f" },
        labels: { file_a: "File A", file_b: "File B", file_c: "File C", file_d: "File D", preview_fps: "Preview fps",
            b_offset: "B offset", label_a: "Label A", label_b: "Label B", label_c: "Label C", label_d: "Label D" },
        more: ["label_a", "label_b", "label_c", "label_d", "file_c", "file_d", "b_offset", "preview_fps", "metrics"],
        moreLabel: "More",
    }),
    ImageMaskEditorC2C: (d) => [
        { section: "Finish" },
        ...autoRows(d, {
            only: ["frame_mode", "grow", "feather", "threshold", "invert"],
            units: { grow: "px", feather: "px" },
            hints: ["grow"],
        }),
    ],
    MaskOpsMEC: (d) => autoRows(d, { units: { sam_box_crop_pad: "" } }),  // a share of the box, not px
};

const getSetting = (id, dflt) => {
    try { const v = app.ui?.settings?.getSettingValue?.(id); return v === undefined || v === null ? dflt : v; }
    catch (_e) { return dflt; }
};
const cardsOn = () => getSetting(SETTING, true) !== false;
const badgeOn = () => getSetting(BADGE_SETTING, true) !== false;

let HELP_NODE = null;          // weak in effect: cleared when the card closes or its node is removed
function helpFor(node) {
    const d = node?.constructor?.nodeData;
    if (!d) return;
    HELP_NODE = node;
    openHelpCard(d, { node, accent: stripeFor(c2cFolder(d) || ""), title: node.title, onClose: () => { HELP_NODE = null; } });
}
function closeHelpCardFor(node) {
    if (HELP_NODE && HELP_NODE === node) { closeHelpCard(); HELP_NODE = null; }
}

function helpButton(node) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "c2c-card__help";
    b.textContent = "?";
    b.title = "About this node (help)";
    b.setAttribute("aria-label", "About this node");
    Object.assign(b.style, {
        position: "absolute", right: "38px", top: "50%", transform: "translateY(-50%)",
        width: "18px", height: "18px", borderRadius: "9px", padding: "0", cursor: "pointer",
        border: "1px solid var(--c2c-node-stripe, currentColor)", background: "transparent",
        color: "inherit", fontSize: "11px", fontWeight: "600", lineHeight: "1",
    });
    b.addEventListener("pointerdown", (e) => e.stopPropagation());
    b.addEventListener("click", (e) => { e.stopPropagation(); helpFor(node); });
    return b;
}

/** Nodes 2.0: the "?" sits in the node's header, left of the wolf badge, as the classic title bar has it. In the card
 *  it covered the first row's control. The frontend builds a new header each time it mounts the node (subgraph, undo),
 *  and the card gets its size again at that moment. */
function keepHelpInHeader(node, state) {
    const root = state.element;
    if (!root || typeof ResizeObserver === "undefined") return;
    const button = helpButton(node);
    const place = () => {
        const header = node.__c2cCard === state && badgeOn() ? root.closest(".lg-node")?.querySelector(".lg-node-header") : null;
        if (!header) { button.remove(); return; }
        if (button.parentElement === header) return;
        for (const old of header.querySelectorAll(".c2c-card__help")) old.remove();
        header.append(button);
    };
    state.placeHelp = place;
    new ResizeObserver(place).observe(root);
}

function fitNode(node) {
    vueSyncNodeWidgets(node);
    vueFitNodeHeight(node);
}

/** Mount the card on one node (no-op when off, unknown type, or already mounted). */
/** The node's type. fe 1.53 fires the `nodeCreated` hook INSIDE the constructor, before LiteGraph.createNode sets
 *  node.type (measured live L9.423: every pilot showed card null), so the definition's name is the reliable key. */
export const typeOf = (node) => node?.type || node?.constructor?.nodeData?.name || node?.constructor?.comfyClass || "";

export function mountCard(node) {
    if (!cardsOn() || !node || node.__c2cCard || node.__c2cCardGone) return null;
    const make = CARDS[typeOf(node)];
    const d = node.constructor?.nodeData;
    if (!make || !d) return null;
    try {
        const state = mountWidgetCard(node, {
            rows: make(d), nodeData: d, accent: stripeFor(c2cFolder(d) || ""), fit: fitNode,
            minWidth: typeOf(node) === "NumberLerpMEC" ? 260 : 300,
        });
        if (state) keepHelpInHeader(node, state);
        if (state && vueNodesActive()) fitNode(node);
        return state;
    } catch (err) {
        __c2cReport("c2c_widget_cards", err);
        return null;
    }
}

/** Take the card off and give the classic widgets back, honouring what the node's visibility owner wants. */
export function unmountCard(node) {
    const st = node?.__c2cCard;
    if (!st) return;
    const managed = [...st.managed];
    st.dispose();
    for (const w of managed) {
        const want = w.__c2cWanted !== false;
        w.__c2cWanted = undefined;
        setWidgetVisible(w, want);
    }
    try {
        if (vueNodesActive()) fitNode(node);
        else node.setSize([node.size[0], node.computeSize()[1]]);
    } catch (_e) { /* cosmetic */ }
    node.setDirtyCanvas?.(true, true);
}

function allNodes() {
    const out = new Set();
    const walk = (g) => {
        for (const n of g?._nodes || g?.nodes || []) out.add(n);
        for (const sg of g?.subgraphs?.values?.() || []) walk(sg);
    };
    walk(app.graph);
    walk(app.canvas?.graph);
    return [...out];
}

function onCardsSetting(v) {
    try {
        for (const n of allNodes()) {
            if (!CARDS[typeOf(n)]) continue;
            if (v === false) unmountCard(n); else mountCard(n);
        }
    } catch (err) { __c2cReport("c2c_widget_cards", err); }
}

function installHelpBadge(nodeType) {
    const P = nodeType.prototype;
    if (P.__c2cHelpBadge) return;
    P.__c2cHelpBadge = true;
    const accent = stripeFor(c2cFolder(nodeType.nodeData) || "");
    const ownFg = P.onDrawForeground;
    P.onDrawForeground = function (ctx) {
        const r = ownFg?.apply(this, arguments);
        try {
            if (badgeOn() && !vueNodesActive()) {
                drawHelpBadge(ctx, this, { accent, scale: app.canvas?.ds?.scale ?? 1 });
            }
        } catch (_e) { /* cosmetic */ }
        return r;
    };
    const ownDown = P.onMouseDown;
    P.onMouseDown = function (e, pos, canvas) {
        try {
            const th = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
            if (badgeOn() && !vueNodesActive() && showBadge(this.size?.[0] ?? 0, this.flags?.collapsed)
                && hitsBadge(pos, this.size[0], th)) {
                helpFor(this);
                return true;                     // consumed: no node drag / title edit
            }
        } catch (_e) { /* fall through */ }
        return ownDown?.apply(this, arguments);
    };
    const ownMenu = P.getExtraMenuOptions;
    P.getExtraMenuOptions = function (canvas, options) {
        const r = ownMenu?.apply(this, arguments);
        try {
            const node = this;
            options?.push?.({ content: "About this node (C2C help)", callback: () => helpFor(node) });
        } catch (_e) { /* ignore */ }
        return r;
    };
}

app.registerExtension({
    name: "C2C.WidgetCards",
    settings: [
        {
            id: SETTING,
            name: "C2C › Appearance › Widget cards",
            category: ["C2C", "Appearance", SETTING],
            tooltip: "Compact settings cards on C2C nodes: drag a number to scrub it (Shift = fine), double-click any "
                + "value to type it (sums like 1024*1.5 work), More folds secondary settings. Off = the classic "
                + "ComfyUI widget rows. Saved workflows are the same either way.",
            type: "boolean",
            defaultValue: true,
            onChange: (v) => onCardsSetting(v),
        },
        {
            id: BADGE_SETTING,
            name: "C2C › Appearance › Help badge (?) on node titles",
            category: ["C2C", "Appearance", BADGE_SETTING],
            tooltip: "A small ? in the title bar of every C2C node opens a help card built from the node's own "
                + "description and tooltips. The node menu always has 'About this node'.",
            type: "boolean",
            defaultValue: true,
            onChange: () => {
                try {
                    app.graph?.setDirtyCanvas?.(true, true);
                    for (const n of allNodes()) n.__c2cCard?.placeHelp?.();
                } catch (_e) { /* ignore */ }
            },
        },
    ],
    nodeCreated(node) {
        if (c2cFolder(node?.constructor?.nodeData)) keepShownHeight(node);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!c2cFolder(nodeData)) return;
        try { installHelpBadge(nodeType); } catch (err) { __c2cReport("c2c_widget_cards", err); }
        if (CARDS[nodeData?.name]) installCardLifecycle(nodeType);
    },
});

/**
 * Mount after the node exists (microtask after onNodeCreated: every extension's onNodeCreated has run, so the viewer /
 * panels exist and the card lands after the last saved widget; a loaded node is configured by then). Release on
 * onRemoved (both renderers, also a subgraph convert's old instance); a node that is added back gets a new card.
 */
export function installCardLifecycle(nodeType) {
    const P = nodeType.prototype;
    if (P.__c2cCardLifecycle) return;
    P.__c2cCardLifecycle = true;
    const ownCreated = P.onNodeCreated;
    P.onNodeCreated = function (...a) {
        const r = ownCreated?.apply(this, a);
        const node = this;
        queueMicrotask(() => { if (node.graph) mountCard(node); });
        return r;
    };
    const ownAdded = P.onAdded;
    P.onAdded = function (...a) {
        const r = ownAdded?.apply(this, a);
        const node = this;
        node.__c2cCardGone = false;
        if (!node.__c2cCard) queueMicrotask(() => { if (node.graph) mountCard(node); });
        return r;
    };
    const ownRemoved = P.onRemoved;
    P.onRemoved = function (...a) {
        const r = ownRemoved?.apply(this, a);
        try { releaseCard(this); } catch (err) { __c2cReport("c2c_widget_cards", err); }
        return r;
    };
}

/** Free everything a card holds for a removed node: listeners, socket accessors, chained callbacks, the element. */
export function releaseCard(node) {
    node.__c2cCardGone = true;
    closeHelpCardFor(node);
    const st = node?.__c2cCard;
    if (st) st.dispose();
}
