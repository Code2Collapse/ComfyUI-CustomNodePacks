/**
 * Fold away the MaskOps widgets the chosen models do not read.
 *
 * MaskOpsMEC has 68 parameters and most of them belong to one backend or one
 * optional feature. All 68 sit on the node looking like they do something,
 * which is worse than clutter: a visible control that is ignored teaches you
 * the wrong thing about the node, and you spend an afternoon adjusting
 * `trimap_dilate` on a matter that has no trimap.
 *
 * THE SPEC COMES FROM THE SERVER, not from a table in here. The backends
 * declare what they read in their own PARAMS, and a second copy in the
 * front-end is exactly how the folder incrementer's loader list went stale —
 * it was a hardcoded mirror of something the registry already knew. It also
 * has to be per-install: a machine without SeC must not be offered SeC's
 * controls.
 *
 * WHAT IS NEVER HIDDEN. Sockets. A hidden input that is WIRED is a connection
 * the user can neither see nor undo, so only widgets fold; anything carrying
 * data down a wire stays. And if the spec cannot be fetched, everything is
 * shown — the same honest default a backend that has not declared gets.
 */

import { app } from "../../scripts/app.js";
import {
    clearSavedNodeHeight,
    rememberSavedNodeHeight,
    resolveSavedNodeHeight,
    setWidgetVisible,
    vueFitNodeHeight,
    vueNodesActive,
    vueSyncNodeWidgets,
} from "./_widget_visibility.js";
import { sectionOpen, updateSectionBar } from "./_c2c_sections.js";

const NODE_ID = "MaskOpsMEC";
// A28 (ORDERS 29): this file stays MaskOps' one visibility owner (its rules come from the installed backends, served
// by nodes/mask_matting/_visibility.py); the declarative layout engine (js/_c2c_node_layout.js) must leave it alone
// now that its sectioned inputs no longer carry core's "advanced" flag.
globalThis.__c2cVisibilityOwners = globalThis.__c2cVisibilityOwners || new Set();
globalThis.__c2cVisibilityOwners.add(NODE_ID);
const ROUTE = "/c2c/mask/visibility";

let SPEC = null;
let SPEC_PROMISE = null;

/** The visibility spec, fetched once. Every caller waits for the SAME request: a caller that arrived while the
 *  fetch was in flight used to get null and skip its rules - a workflow migrated on load (the migrator builds a
 *  throw-away node first, which starts the fetch) then opened with all 97 controls shown (L7.65 P05 live check). */
function getSpec() {
    if (!SPEC_PROMISE) {
        SPEC_PROMISE = (async () => {
            try {
                const r = await fetch(ROUTE);
                if (r.ok) SPEC = await r.json();
            } catch (_e) {
                // Unreachable route: leave SPEC null so every widget stays visible.
                // Hiding a control because a fetch failed would be the worst outcome.
                SPEC = null;
            }
            return SPEC;
        })();
    }
    return SPEC_PROMISE;
}

/** The value of another widget, for the toggle rules. */
function valueOf(node, name) {
    const w = node.widgets?.find((x) => x.name === name);
    return w ? w.value : undefined;
}

/** Whether this widget's feature switch is currently on. */
function toggleAllows(node, name, spec) {
    // CONTRACT Z (L9.536): interface_band_px & interface_feather_px only apply when Protect pass is active;
    // interface_feather_px additionally requires interface_band_px > 0.
    if (name === "interface_band_px" || name === "interface_feather_px") {
        const hasExcludeText = !!String(valueOf(node, "exclude_text") || "").trim();
        const hasExcludeMask = !!node.inputs?.some((i) => i?.name === "exclude_mask" && i.link != null);
        if (!hasExcludeText && !hasExcludeMask) return false;
        if (name === "interface_feather_px") return Number(valueOf(node, "interface_band_px") || 0) > 0;
        return true;
    }
    // L9.560 Sapiens2 part layers + geometry gating: hide sub-controls while their parent switch is "off".
    if (name === "part_select" || name === "part_apply") {
        const pl = String(valueOf(node, "part_layers") || "off").toLowerCase();
        return pl !== "" && pl !== "off";
    }
    if (name === "geometry_model") {
        const gl = String(valueOf(node, "geometry_layers") || "off").toLowerCase();
        return gl !== "" && gl !== "off";
    }
    if (name === "cryptomatte_path") {
        const pl = String(valueOf(node, "part_layers") || "off").toLowerCase();
        const gl = String(valueOf(node, "geometry_layers") || "off").toLowerCase();
        return (pl !== "" && pl !== "off") || (gl !== "" && gl !== "off");
    }
    const rule = spec.toggles?.[name];
    if (rule === undefined) return true;
    if (Array.isArray(rule)) {
        // ["post_refine", "none"] -> visible while post_refine is NOT "none"
        // ["post_refine", ["none", "guided"]] -> visible while it is none of them (A28)
        const off = Array.isArray(rule[1]) ? rule[1].map(String) : [String(rule[1])];
        return !off.includes(String(valueOf(node, rule[0])));
    }
    const v = valueOf(node, rule);
    return !(v === false || v === 0 || v === undefined);
}

/** ViTMatte's tile controls (spec.vitmatte_tiling, _visibility.py tiling_visible): only for the vitmatte
 *  matter; on ONYX only matte_tile (its tiling is internal), on the cascade all three. */
function tilingAllows(node, name, spec) {
    const t = spec.vitmatte_tiling;
    if (!t || !(t.widgets || []).includes(name)) return true;
    if (stripBadge(String(valueOf(node, "matter") ?? "")) !== "vitmatte") return false;
    const pipeline = String(valueOf(node, "pipeline") ?? "cascade (legacy)");
    if (pipeline === "onyx") return !(t.cascade_only || []).includes(name);
    return pipeline === "cascade (legacy)";
}

/** Which widgets this segmenter/matter pair actually reads. */
function relevant(node, spec) {
    const seg = String(valueOf(node, "segmenter") ?? "");
    const mat = String(valueOf(node, "matter") ?? "");
    const segInfo = spec.segmenters?.[stripBadge(seg)];
    const matInfo = spec.matters?.[stripBadge(mat)];

    // L7.65 P05: SAM + ViTMatte, SeC + MatAnyone2 and remove background read their own controls (served as
    // spec.backends, _visibility.ENGINE_READS) plus the finishing stage every backend shares; the segmenter / matter
    // rules below would fold them away. Minimal on purpose: the node's next UI is a separate, viewer-first design
    // (owner 2026-10-15).
    const backend = String(valueOf(node, "backend") ?? "");
    if (spec.backends && Object.prototype.hasOwnProperty.call(spec.backends, backend)) {
        return new Set([...(spec.sockets || []), ...(spec.finishing || []), ...(spec.backends[backend] || [])]);
    }

    // pipeline="onyx" is one fixed pipeline (SAM 3.1 video + tiled ViTMatte):
    // the segmenter picker decides nothing there, so it cannot be the key.
    // Core + ONYX's own reads + the matter's params, minus what the cascade
    // alone uses (spec.onyx, from _visibility.py).
    if (spec.onyx && String(valueOf(node, "pipeline") ?? "") === "onyx") {
        const keep = new Set([...(spec.always || []), ...(spec.feature || []),
                              ...(spec.sockets || []), ...(spec.onyx.keeps || [])]);
        if (matInfo) (matInfo.params || []).forEach((p) => keep.add(p));
        (spec.onyx.ignores || []).forEach((n) => keep.delete(n));
        return keep;
    }

    // "Has not said" is not a claim: show everything rather than hide a
    // control that might matter.
    if (!segInfo || segInfo.params === undefined) return null;

    // `feature` carries the pipeline-level widgets — luma key, trimap,
    // despill, diagnostics. No backend names them in PARAMS because they
    // belong to the node rather than to a model, so without this they could
    // never be shown at all and their switches would reveal nothing.
    const keep = new Set([...(spec.always || []), ...(spec.feature || []),
                          ...(spec.sockets || [])]);
    (segInfo.params || []).forEach((p) => keep.add(p));
    for (const [mode, names] of Object.entries(spec.by_mode || {})) {
        if ((segInfo.modes || []).includes(mode)) names.forEach((n) => keep.add(n));
    }
    if (segInfo.needs_video) (spec.video_window || []).forEach((n) => keep.add(n));
    if (matInfo) (matInfo.params || []).forEach((p) => keep.add(p));
    return keep;
}

/** True when no model on this node reads the seed (spec.seed_readers): every queue would re-run it for nothing. */
function seedUnused(node, spec) {
    const r = spec.seed_readers;
    return !!r && !r.segmenters.includes(stripBadge(String(valueOf(node, "segmenter") ?? "")))
        && !node.inputs?.some((i) => i.link != null && r.sockets.includes(i.name));
}

/** Backend names can carry a status badge. The node builds it as "sam3  [missing-deps]" (two spaces + bracket,
 *  node.py _segmenter_choices / _strip_badge); the older " (missing deps)" form is still accepted. Splitting
 *  on " (" alone left the bracket form unmatched, so every missing-deps backend fell back to showing all. */
function stripBadge(v) {
    return String(v).split("  [")[0].split(" (")[0].trim();
}

function apply(node, opts = {}) {
    const spec = SPEC;
    if (!spec || !node.widgets) return;

    const keep = relevant(node, spec);
    const sockets = new Set(spec.sockets || []);
    // L7.65 P05: segment + matte never reads the other backends' controls - fold them even where it shows all
    const nativeBackend = !(spec.backends
        && Object.prototype.hasOwnProperty.call(spec.backends, String(valueOf(node, "backend") ?? "")));
    const engineOnly = new Set(nativeBackend ? (spec.backend_only || []) : []);
    // L7.114: the viewer's own input (picks) is a row only when the viewer is off (C2C_VIEWER=0); with the viewer on,
    // its "All settings" switch folds every other control while closed (node.__c2cViewerFold, mask_matting.js)
    const viewerNames = new Set(spec.viewer || []);
    // L9.294: stored by every backend and read by none (_visibility.INERT) - folded everywhere, show-all included
    const inert = new Set(spec.inert || []);
    const viewerFold = typeof node.__c2cViewerFold === "function" ? node.__c2cViewerFold : null;
    let hidden = 0;
    const shown = [];                                    // what the rules want, before sections close some of it
    let prevWanted = null;                               // a seed's control_after_generate follows its seed

    for (const w of node.widgets) {
        if (w.name === "control_after_generate" && prevWanted !== null) {
            setWidgetVisible(w, prevWanted);
            if (!prevWanted) hidden += 1;
            prevWanted = null;
            continue;
        }
        // Helper widgets (the status strip) are not inputs and carry no
        // value: folding one zeroed its layout height while its element
        // stayed on screen, so it sat on top of the next parameter row.
        if (w.options?.serialize === false || w.serialize === false) continue;
        const isSocket = sockets.has(w.name);
        if (w.name === "seed") w.__c2cUnused = () => seedUnused(node, spec);   // read by _c2c_hidden_seed.js
        let ruled;
        if (inert.has(w.name)) ruled = false;
        else if (viewerNames.has(w.name)) ruled = !viewerFold;
        else {
            ruled = isSocket
                || (keep === null && !engineOnly.has(w.name))   // undeclared: show all
                || (keep !== null && keep.has(w.name) && toggleAllows(node, w.name, spec)
                    && tilingAllows(node, w.name, spec));
            if (ruled && !isSocket && viewerFold?.(w.name)) ruled = false;
        }
        if (ruled && !isSocket) shown.push(w.name);
        // a closed section folds its members too (L7.81); sockets never sit in a section
        const wanted = ruled && (isSocket || sectionOpen(node, w.name));
        prevWanted = wanted;

        // The shared helper folds BOTH layers: the LiteGraph row (type + zero height) and, for DOM-backed
        // widgets such as the scene_prompts textarea, the element and its .dom-widget wrapper - a bare type
        // swap left that textarea on screen on top of the next row. It also sets widget.hidden /
        // options.hidden, which is what Nodes 2.0 reads.
        setWidgetVisible(w, wanted);
        if (!wanted) hidden += 1;
    }

    node.__c2cHiddenCount = hidden;
    updateSectionBar(node, shown, () => { clearSavedNodeHeight(node); apply(node); });
    // Flush mounted widget card synchronously BEFORE fit/computeSize reads card height (prevents 1-row-short clipping).
    if (node.__c2cCard && !node.__c2cCard.disposed) {
        try { node.__c2cCard.refresh?.(); } catch (_e) { /* cosmetic */ }
    }
    // Nodes 2.0 rebuilds its rows from options.hidden; mask_matting.js syncs after ITS refresh, which can
    // run before this fold, leaving empty rows where folded widgets were (ledger L9.19). Sync here too.
    vueSyncNodeWidgets(node);
    // Nodes 2.0: the content height - the classic height below counts rows core folds behind "Show advanced
    // inputs" and left dead space there (docs/evidence/L7.81, 2026-10-12)
    if (vueNodesActive()) {
        const heal = opts?.healBloatedOnly || node.__c2cFromWorkflow;
        vueFitNodeHeight(node, heal ? { healBloatedOnly: true } : undefined);
    } else {
        // A28: fit the height to the content (folded rows take no space - growing only left dead rows under the
        // node); the user's width is kept unless the content needs more
        const size = node.computeSize();
        const wantH = resolveSavedNodeHeight(node, size[1]);
        node.setSize([Math.max(node.size[0], size[0]), wantH]);
    }
    node.setDirtyCanvas(true, true);
}

/** The switches whose value a rule reads: a fixed core set plus every switch the spec's toggle rules name (those
 *  are known only once the spec is fetched). */
const FIXED_SWITCHES = [
    "segmenter", "matter", "pipeline", "backend", "refine_mode", "exclude_text", "finish_mode", "temporal_smooth", "pre_grade_mode", "fg_decontam", "interface_band_px",
    "enable_luma_key", "enable_advanced_trimap", "enable_diagnose",
    "robust_propagation", "auto_quality", "post_refine", "despill",
    "lightwrap_strength", "edge_mode",
    "part_layers", "geometry_layers",
];

function watchedNames() {
    return new Set([
        ...FIXED_SWITCHES,
        ...Object.values(SPEC?.toggles || {}).flatMap((r) => (Array.isArray(r) ? [r[0]] : [r])),
    ]);
}

/** Re-apply whenever anything a rule reads changes. Wrapping the callback rather than polling: a timer here would
 *  fight the canvas redraw on a graph with many of these. Idempotent - each widget is wrapped once (flag on the
 *  widget), so calling it again after the spec arrives only adds the switches it did not know before. */
function watchSwitches(node) {
    const watched = watchedNames();
    for (const w of node.widgets || []) {
        if (!watched.has(w.name) || w.__c2cVisWatched) continue;
        w.__c2cVisWatched = true;
        const prev = w.callback;
        w.callback = function (...a) {
            const out = prev?.apply(this, a);
            clearSavedNodeHeight(node);
            scheduleApply(node);
            return out;
        };
    }
}

/** One fold per change, in the next task - the same tick mask_matting.js's own refresh (setTimeout 0) runs in. A
 *  synchronous fold here and the deferred refresh there asked Nodes 2.0 for two separate row rebuilds; when the second
 *  landed after the first height fit had settled, the node kept ~90 px of empty space (L9.443 live, first node after
 *  load: band_fusion off -> 1703 px instead of 1615). Coalesced per node, so several switches in one change fold once. */
function scheduleApply(node) {
    if (node.__c2cVisApplyQueued) return;
    node.__c2cVisApplyQueued = true;
    setTimeout(() => {
        node.__c2cVisApplyQueued = false;
        try { apply(node); } catch (_e) { /* ignore */ }
    }, 0);
}

app.registerExtension({
    name: "C2C.MaskOps.Visibility",

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (String(nodeData?.name || "") !== NODE_ID) return;

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const node = this;
            node.__c2cReapplyVisibility = () => getSpec().then(() => {      // the viewer's "All settings" switch
                try { apply(node); } catch (_e) { /* never break the node */ }
            });

            // Watch the fixed switches now, and the spec's toggle switches once the spec is here: on the first node
            // after a page load the fetch is still in flight at creation, and watching only what was known then left
            // band_fusion / sam_box_crop unwatched for that node (L9.443, found live in L9.429).
            watchSwitches(node);
            getSpec().then(() => {
                watchSwitches(node);
                try { apply(node); } catch (_e) { /* never break the node */ }
            });
            return r;
        };

        // A loaded workflow restores widget values after creation, so the
        // rules have to run again or a saved graph opens with the wrong set
        // folded.
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...a) {
            rememberSavedNodeHeight(this, a[0]);
            this.__c2cFromWorkflow = true;
            const r = onConfigure?.apply(this, a);
            const node = this;
            getSpec().then(() => {
                watchSwitches(node);                       // idempotent; covers a node whose creation hook ran early
                try { apply(node, { healBloatedOnly: true }); } catch (_e) { /* ignore */ }
            });
            return r;
        };
    },
});
