// By-name widget value guard for C2C nodes (L9.410 idea 1). Pure module: no app import, so node can test it.
//
// widgets_values is positional, and frontend 1.53+ restores it BY POSITION before onConfigure. A node whose widget
// list changed (appended inputs, conditional / hidden widgets, serialize:false display widgets inserted by pack-wide
// modules) can get its saved values on the wrong widgets. On serialize we store our own name -> value map
// (`c2c_widgets_named`: only saveable widgets, never serialize:false ones); on configure, if that map exists, every
// widget whose positional value disagrees with it is put back by name. Saves without the map are left alone.
// Our own key, not the frontend's widgets_values_named: that one is written by the frontend itself, its contents
// differ between versions, and core restore-from-it is behind a setting that ships off.
//
// PORTED FROM: ComfyUI-NKD-Basic-Tools src/schemaGuard.ts lines 1-60 (MIT) - the "re-apply the named map at
// configure" idea; rewritten here (own key, serialize:false filter, size cap, report of what changed).

export const NAMED_KEY = "c2c_widgets_named";
export const NAMES_KEY = "__c2c_names";   // reserved: names saved, so a NEW widget is recognised
const MAX_VALUE_CHARS = 65536;          // big DOM-widget payloads stay positional only (no doubled file size)

// Every Code2Collapse node lives under one menu root; folder names differ on Linux (GitHub names), hence the
// category fallback. Moved here from widget_migration.js unchanged.
const PACK_PREFIXES = [
    "\u{1F43A} C2C",
    "MEC", "MaskEditControl", "GLMImage", "NukeMax",
    "WanAnimal", "WanAnimate",
];

export function isPackNode(nodeData) {
    if (!nodeData) return false;
    const py = nodeData.python_module || "";
    if (py.includes("ComfyUI-CustomNodePacks")) return true;
    if (py.includes("ComfyUI-GLM_Image")) return true;
    if (py.includes("ComfyUI-NukeMaxNodes")) return true;
    if (py.includes("ComfyUI-WanAnimalPreprocessor")) return true;
    if (py.includes("ComfyUI-WanAnimatePreprocessV2")) return true;
    const cat = nodeData.category || "";
    return PACK_PREFIXES.some(p => cat.startsWith(p));
}

function saveable(w) {
    return !!w && typeof w.name === "string" && w.name !== ""
        && w.serialize !== false && w.options?.serialize !== false;
}

function encodable(v) {
    if (v === undefined || typeof v === "function") return false;
    if (typeof v === "string") return v.length <= MAX_VALUE_CHARS;
    if (v !== null && typeof v === "object") {
        try { const s = JSON.stringify(v); return typeof s === "string" && s.length <= MAX_VALUE_CHARS; }
        catch (e) { return false; }
    }
    return true;
}

function same(a, b) {
    if (a === b) return true;
    if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
    try { return JSON.stringify(a) === JSON.stringify(b); } catch (e) { return false; }
}

// name -> value of the saveable widgets. A name used twice is ambiguous and left out. O(widgets).
export function captureNamed(node) {
    const out = {};
    const dup = new Set();
    for (const w of node?.widgets || []) {
        if (!saveable(w)) continue;
        if (Object.prototype.hasOwnProperty.call(out, w.name)) { dup.add(w.name); continue; }
        out[w.name] = w.value;
    }
    const names = Object.keys(out);                 // every saveable name at save time (big values included)
    for (const n of dup) delete out[n];
    for (const n of Object.keys(out)) if (!encodable(out[n])) delete out[n];
    out[NAMES_KEY] = names;
    return out;
}

// Put values back by name where they disagree. A widget that did not exist at save time (not in the saved name list)
// gets its Python default from `defaults` (name -> value), because the positional restore gave it a neighbour's
// value. Returns [[name, good, bad], ...] (empty = nothing to do).
export function repairByName(node, named, defaults) {
    if (!named || typeof named !== "object" || Array.isArray(named)) return [];
    const savedNames = Array.isArray(named[NAMES_KEY]) ? new Set(named[NAMES_KEY]) : null;
    const fixed = [];
    for (const w of node?.widgets || []) {
        if (!saveable(w) || w.name === NAMES_KEY) continue;
        let good;
        if (Object.prototype.hasOwnProperty.call(named, w.name)) good = named[w.name];
        else if (savedNames && !savedNames.has(w.name) && defaults && Object.prototype.hasOwnProperty.call(defaults, w.name))
            good = defaults[w.name];
        else continue;
        if (good === undefined || same(w.value, good)) continue;
        fixed.push([w.name, good, w.value]);
        w.value = good;
    }
    return fixed;
}

// After a repair the positional array is made to agree with the widgets, so later positional logic
// (widget_migration's heuristics, the node's own onConfigure) reads the right values.
export function positionalValues(node) {
    return (node?.widgets || []).filter((w) => w && w.serialize !== false).map((w) => w.value);
}

// A late positional pass (DOM / Vue widgets restored after onConfigure) may put a wrong value back. Only a widget that
// again holds exactly the bad value is corrected, so a node's deliberate onConfigure change is never reverted.
export function reapplyIfReverted(node, fixed) {
    let n = 0;
    for (const [name, good, bad] of fixed || []) {
        const w = node?.widgets?.find((x) => x.name === name);
        if (w && same(w.value, bad) && !same(bad, good)) { w.value = good; n++; }
    }
    return n;
}
