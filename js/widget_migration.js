// Generic widget-migration safety net for ALL CustomNodePacks (MEC) nodes.
//
// Problem: ComfyUI serializes node widget values positionally as
// `widgets_values: [v0, v1, …]`. When a node author appends a new widget
// to INPUT_TYPES, old saved workflows have a SHORTER array than the new
// widget count. ComfyUI's default behaviour leaves the new widgets at
// whatever value LiteGraph guesses — which can be wrong / out-of-range
// and triggers validation errors at queue time.
//
// This extension hooks `onConfigure` for every MEC node and pads short
// `widgets_values` arrays with each widget's default value pulled from
// `nodeData.input.required` / `nodeData.input.optional`. It is a no-op
// for arrays that already have the right length (or are longer — which
// is handled by per-node migrations, e.g. c2c_auto_migrate.js).
//
// Pattern: GENERIC TAIL-PAD ONLY. Middle-insert reorders need per-node
// logic (c2c_auto_migrate.js rewrites removed / merged nodes on load).

import { app } from "../../scripts/app.js";
import { NAMED_KEY, isPackNode, captureNamed, repairByName, positionalValues, reapplyIfReverted }
    from "./_c2c_widget_guard.js";

// isPackNode moved to _c2c_widget_guard.js (shared with the by-name guard, L9.410).

// Resolve the default value for a single INPUT_TYPES entry.
// Spec format is [type, options?] where:
//   type = "INT" | "FLOAT" | "STRING" | "BOOLEAN" | list[options]
//   options.default → preferred. else fall back per type.
function widgetDefault(spec) {
    if (!Array.isArray(spec) || spec.length === 0) return null;
    const t = spec[0];
    const opts = spec.length > 1 && typeof spec[1] === "object" ? spec[1] : {};
    if ("default" in opts) return opts.default;
    if (Array.isArray(t)) return t[0];           // combo widget → first option
    if (t === "INT")     return 0;
    if (t === "FLOAT")   return 0.0;
    if (t === "STRING")  return "";
    if (t === "BOOLEAN") return false;
    return null;
}

// Order matters and must match what ComfyUI writes to widgets_values.
// ComfyUI iterates node.widgets which are added in the same order as
// INPUT_TYPES["required"] then INPUT_TYPES["optional"], skipping pure
// I/O slot inputs (IMAGE, MASK, MODEL, etc.). For a generic safety net
// we iterate required then optional and only count slots that produce
// a widget — i.e. types that are not a known socket-type string.
const SOCKET_TYPES = new Set([
    "IMAGE", "MASK", "LATENT", "MODEL", "CLIP", "VAE", "CONDITIONING",
    "CONTROL_NET", "STYLE_MODEL", "GLIGEN", "AUDIO", "VIDEO", "NOISE",
    "GUIDER", "SAMPLER", "SIGMAS", "PHOTOMAKER",
    // Pack-specific opaque types
    "STITCH_DATA", "CROP_INFO", "BBOX", "BBOX_LIST", "TCL_NODE", "MEC_INSIGHT",
    "ROTO_SHAPE", "TRACKING_DATA", "FFT_TENSOR", "MATERIAL_SET",
    "LIGHT_PROBE", "LIGHT_RIG", "AUDIO_FEATURES", "FLOW_FIELD", "DEEP_IMAGE",
    "ONNX_MODEL", "SAM_MODEL", "ANIMAL_DETECTION_MODEL",
]);

function isWidgetSpec(spec) {
    if (!Array.isArray(spec) || spec.length === 0) return false;
    const t = spec[0];
    if (Array.isArray(t)) return true;            // combo → widget
    if (typeof t !== "string") return false;
    if (SOCKET_TYPES.has(t.toUpperCase())) return false;
    return ["INT", "FLOAT", "STRING", "BOOLEAN"].includes(t.toUpperCase());
}

function expectedWidgetDefaults(nodeData) {
    const out = [];
    const inp = nodeData?.input || {};
    const order = nodeData?.input_order || {};
    for (const bucket of ["required", "optional"]) {
        const dict = inp[bucket] || {};
        const names = order[bucket] || Object.keys(dict);
        for (const name of names) {
            const spec = dict[name];
            if (!isWidgetSpec(spec)) continue;
            // Skip widgets marked forceInput (they become slot inputs).
            const opts = (Array.isArray(spec) && spec.length > 1 && typeof spec[1] === "object") ? spec[1] : {};
            if (opts.forceInput) continue;
            out.push({ name, def: widgetDefault(spec) });
        }
    }
    return out;
}

function specOf(nodeData, name) {
    const inp = nodeData?.input || {};
    return inp.required?.[name] ?? inp.optional?.[name];
}

// Does a saved value fit the Python widget it would land on?
function fits(spec, v) {
    if (!Array.isArray(spec)) return true;
    const t = spec[0];
    if (Array.isArray(t)) return t.includes(v);
    const u = String(t).toUpperCase();
    if (u === "INT" || u === "FLOAT") return typeof v === "number" && Number.isFinite(v);
    if (u === "BOOLEAN") return typeof v === "boolean";
    if (u === "STRING") return typeof v === "string";
    return true;
}

// Widgets in the order LiteGraph writes widgets_values (every widget whose `serialize` is not false).
function serializedWidgets(node) {
    return (node.widgets || []).filter((w) => w && w.serialize !== false);
}

// Front-end widgets saved AFTER the Python ones (an upload button, a hidden preview state, ...).
function trailingExtras(node, pyNames) {
    const sw = serializedWidgets(node);
    let last = -1;
    sw.forEach((w, i) => { if (pyNames.has(w.name)) last = i; });
    return sw.slice(last + 1);
}

// L9.38 (owner log 2026-10-24: LoadVideoC2C "handle_frames, , invalid literal for int()"): a save made before new
// Python widgets were appended ends with the front-end widgets' values (Load Video: upload "image", preview "").
// Loaded by position, those land on the new Python widgets. Insert the new widgets' defaults BEFORE that tail.
function insertBeforeExtras(node, nodeData, expected, wv) {
    const pyNames = new Set(expected.map((e) => e.name));
    const extras = trailingExtras(node, pyNames);
    const E = extras.length;
    if (!E || wv.length < E) return null;
    const pySaved = wv.length - E;
    if (pySaved >= expected.length) return null;
    const tailLooksLikeExtras = extras.every((w, k) => {
        const v = wv[pySaved + k];
        return v === null || v === undefined || typeof v === typeof w.value;
    });
    if (!tailLooksLikeExtras) return null;
    // L9.55: a STRING input accepts any string, so "fits" cannot tell a shifted tail from a real value there (an old
    // Load Video's upload label "image" landed on the new name_prefix). On this short-array path, a tail that EQUALS
    // the front-end widgets' own values is the shift.
    const tailIsExtras = extras.every((w, k) => wv[pySaved + k] === w.value);
    if (!tailIsExtras && fits(specOf(nodeData, expected[pySaved].name), wv[pySaved])) return null;   // not misplaced
    const missing = expected.slice(pySaved);
    return { values: wv.slice(0, pySaved).concat(missing.map((e) => e.def), wv.slice(pySaved)), missing };
}

// L9.53 (measured on frontend 1.53.10): LGraphNode.configure restores widget values BY POSITION before onConfigure
// runs, so rewriting info.widgets_values here came too late - an old Load Video's trailing preview value ("") stayed
// on the newly appended colorspace_in. The corrected array is the Python widgets in input order followed by the
// front-end ones, so put it into the widgets by NAME as well (right whatever order the frontend restores in).
function applyByName(node, expected, values) {
    expected.forEach((e, k) => {
        const w = node.widgets?.find((x) => x.name === e.name);
        if (w && k < values.length) w.value = values[k];
    });
    const extras = trailingExtras(node, new Set(expected.map((e) => e.name)));
    extras.forEach((w, j) => {
        const v = values[expected.length + j];
        if (v !== undefined) w.value = v;
    });
}

// A workflow already re-saved after the shift carries the misplaced values at full length. Reset only values the
// widget can never accept: a non-number in INT / FLOAT, a non-boolean in BOOLEAN, or a combo holding a trailing
// front-end widget's value (e.g. "image" from the upload button). Anything else is left alone.
function sanitize(node, nodeData, expected) {
    const pyNames = new Set(expected.map((e) => e.name));
    const extraValues = new Set(trailingExtras(node, pyNames).map((w) => w.value)
        .filter((v) => typeof v === "string" && v !== ""));
    const fixed = [];
    for (const e of expected) {
        const w = node.widgets?.find((x) => x.name === e.name);
        if (!w) continue;
        const spec = specOf(nodeData, e.name);
        const t = Array.isArray(spec) ? spec[0] : null;
        const v = w.value;
        let bad = false;
        // a combo holding null / "" that is not one of its options = a save made before the widget existed (agy
        // review: Image Mask Editor spline_keyframe_easing null, SAM Mask Generator candidate_select "")
        if (Array.isArray(t)) bad = !t.includes(v) && (extraValues.has(v) || v === null || v === undefined || v === "");
        else if (t === "COMBO") {
            const opts = (Array.isArray(spec) && spec[1]?.options) || [];
            bad = opts.length > 0 && !opts.includes(v) && (v === null || v === undefined || v === "");
        }
        else if (t === "INT" || t === "FLOAT") {
            if (typeof v === "string" && v.trim() !== "" && Number.isFinite(Number(v))) { w.value = Number(v); continue; }
            bad = !(typeof v === "number" && Number.isFinite(v));
        } else if (t === "BOOLEAN") bad = typeof v !== "boolean";
        if (bad && e.def !== null && e.def !== undefined) {
            fixed.push(`${e.name}=${JSON.stringify(v)}`);
            w.value = e.def;
        }
    }
    if (fixed.length) {
        console.warn(`[MEC migration] ${nodeData.name} #${node.id}: reset misplaced value(s) to the default: `
            + fixed.join(", ") + " (saved before new inputs were added; save the workflow again to keep the fix)");
    }
}

app.registerExtension({
    name: "MEC.GenericWidgetMigration",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!isPackNode(nodeData)) return;
        const expected = expectedWidgetDefaults(nodeData);
        const defaults = Object.fromEntries(expected.filter((e) => e.def !== null && e.def !== undefined)
            .map((e) => [e.name, e.def]));

        // L9.410: store a name -> value map of the saveable widgets with every save / copy / convert-to-subgraph.
        const onSerialize = nodeType.prototype.onSerialize;
        nodeType.prototype.onSerialize = function (o) {
            const r = onSerialize?.apply(this, arguments);
            try { if (o && this.widgets?.length) o[NAMED_KEY] = captureNamed(this); } catch (e) { /* keep the save */ }
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            // L9.607 X11: pre-feather_mode saves of VFXElementCompositeProC2C (named map without
            // feather_mode, or 10/12-element positional arrays) must restore feather_mode="outward_classic"
            // instead of padding the new default "inward_zero_bleed (Rust VFX)".
            const isVfxComp = nodeData.name === "VFXElementCompositeProC2C";
            let x11Classic = false;

            // L9.410: a save that carries our map is authoritative - repair by name, align the positional array,
            // and skip the positional heuristics below. Saves without the map take the old path unchanged.
            let guarded = null;
            try {
                const named = info?.[NAMED_KEY];
                if (named && typeof named === "object" && !Array.isArray(named)) {
                    const hadFeather = Array.isArray(named.__c2c_names)
                        ? named.__c2c_names.includes("feather_mode")
                        : ("feather_mode" in named);
                    const isLegacyX11 = isVfxComp && !hadFeather;
                    const effDefaults = isLegacyX11
                        ? { ...defaults, feather_mode: "outward_classic" }
                        : defaults;
                    if (isLegacyX11) x11Classic = true;
                    guarded = repairByName(this, named, effDefaults);
                    if (x11Classic) {
                        const fw = this.widgets?.find((w) => w?.name === "feather_mode");
                        if (fw) fw.value = "outward_classic";
                        if (!guarded.some(([n]) => n === "feather_mode")) guarded.push(["feather_mode", "outward_classic"]);
                    }
                    if (guarded.length) {
                        if (Array.isArray(info.widgets_values)) info.widgets_values = positionalValues(this);
                        console.log(`[C2C widget guard] ${nodeData.name} #${this.id}: restored by name: `
                            + guarded.map(([n]) => n).join(", "));
                    }
                }
            } catch (e) { guarded = null; }
            if (guarded) {
                const r = onConfigure?.apply(this, arguments);
                if (guarded.length) setTimeout(() => {
                    try { if (reapplyIfReverted(this, guarded)) this.setDirtyCanvas?.(true, true); } catch (e) { /* gone */ }
                }, 0);
                return r;
            }
            if (expected.length === 0) return onConfigure?.apply(this, arguments);
            // agy review 2026-11-28, measured on the testbed (frontend 1.52.7): serialize() writes ONE value per widget
            // - display widgets marked serialize:false too (as null) - while configure restores only the saveable
            // widgets, by position. A node whose display widgets sit before its parameters (Mask + Matting: the
            // viewer and status header) came back with every value shifted by one slot. When the saved array has a
            // value per widget, drop the display widgets' slots and put the values back by NAME after the frontend's
            // positional pass. Older saves that carry a leading null / "" placeholder are aligned the same way.
            let byName = null;
            try {
                const wv0 = info?.widgets_values;
                const all = this.widgets || [];
                const ser = serializedWidgets(this);
                const lead = all.findIndex((w) => w?.serialize !== false);         // display widgets in front
                if (Array.isArray(wv0) && all.length > ser.length && lead > 0) {
                    let vals = null;
                    if (wv0.length === all.length) {
                        vals = wv0.filter((_, i) => all[i]?.serialize !== false);
                    } else {
                        // an older save: leading placeholders (null / "") from display widgets that sat in front,
                        // recognised because the first value does not fit the first real parameter
                        let k = 0;
                        while (k < lead && k < wv0.length && (wv0[k] === null || wv0[k] === "" || wv0[k] === undefined)) k++;
                        const first = ser[0];
                        if (k > 0 && first && !fits(specOf(nodeData, first.name), wv0[0])) {
                            vals = wv0.slice(k);
                            if (vals.length < ser.length) vals = vals.concat(ser.slice(vals.length).map((w) => w.value));
                            if (vals.length > ser.length) vals = vals.slice(0, ser.length);
                        }
                    }
                    if (vals && vals.length === ser.length) {
                        byName = ser.map((w, i) => [w.name, vals[i]]);
                        info.widgets_values = vals;
                    }
                }
            } catch (e) { /* fall through to the old path */ }
            if (byName) {
                const node = this;
                setTimeout(() => {
                    for (const [name, v] of byName) {
                        const w = node.widgets?.find((x) => x.name === name);
                        if (w && v !== undefined) w.value = v;
                    }
                    node.setDirtyCanvas?.(true, true);
                }, 0);
            }
            try {
                // L9.607 X11: VFXElementCompositeProC2C 10-value (16c1717..fb58878) or 12-value (pre-feather_mode)
                // positional saves must migrate to feather_mode="outward_classic" (never touch 13-value saves).
                if (isVfxComp && Array.isArray(info?.widgets_values)) {
                    const serLen = serializedWidgets(this).length;
                    const raw = info.widgets_values;
                    const pyVals = raw.length > expected.length && serLen === expected.length
                        ? raw.slice(0, expected.length)
                        : raw;
                    if (pyVals.length === 12) {
                        info.widgets_values = pyVals.concat(["outward_classic"]);
                        x11Classic = true;
                    } else if (pyVals.length === 10) {
                        info.widgets_values = pyVals.concat(["affine_ecc (zero-offset)", 0.35, "outward_classic"]);
                        x11Classic = true;
                    }
                    if (x11Classic) {
                        applyByName(this, expected, info.widgets_values);
                        console.log(`[MEC migration] VFXElementCompositeProC2C: migrated ${pyVals.length} -> 13 (feather_mode='outward_classic')`);
                    }
                }
                const wv = info?.widgets_values;
                if (Array.isArray(wv) && wv.length < serializedWidgets(this).length) {
                    const ins = insertBeforeExtras(this, nodeData, expected, wv);
                    if (ins) {
                        info.widgets_values = ins.values;
                        applyByName(this, expected, ins.values);
                        console.log(`[MEC migration] ${nodeData.name}: inserted ${ins.missing.length} new widget(s) `
                            + `before the front-end widgets (${ins.missing.map((e) => e.name).join(", ")})`);
                    }
                }
                const wv2 = info?.widgets_values;
                if (Array.isArray(wv2) && wv2.length < expected.length) {
                    const need = expected.length - wv2.length;
                    const tail = expected.slice(wv2.length).map(e => e.def);
                    info.widgets_values = wv2.concat(tail);
                    console.log(
                        `[MEC migration] ${nodeData.name}: padded ${need} missing widget(s) ` +
                        `(${expected.slice(wv2.length).map(e => e.name).join(", ")})`
                    );
                }
            } catch (e) {
                console.warn(`[MEC migration] ${nodeData?.name || "?"}: pad failed:`, e);
            }
            const r = onConfigure?.apply(this, arguments);
            // the front end writes the saved values into the widgets after this hook: check them on the next tick
            setTimeout(() => {
                try {
                    if (x11Classic) {
                        const fw = this.widgets?.find((w) => w?.name === "feather_mode");
                        if (fw && fw.value !== "outward_classic") {
                            fw.value = "outward_classic";
                            this.setDirtyCanvas?.(true, true);
                        }
                    }
                    sanitize(this, nodeData, expected);
                } catch (e) { /* node may be gone */ }
            }, 0);
            return r;
        };
    },
});
