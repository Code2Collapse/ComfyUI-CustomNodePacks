/**
 * _c2c_doctor_fix.js — L9.83 S2: pure (DOM-free, app-free) core of the reversible Doctor fixes.
 *
 * A fix is data: {kind, node_id, ...}. The browser side turns it into ops against the LIVE node
 * (planFix, which knows widget order), the ops are applied to a COPY of the serialized workflow
 * (applyFixToJSON, the dry run) and the two analyses are compared (diffFindings). Nothing here
 * touches the canvas, so it runs under `node --test`.
 *
 * Kinds (whitelist): set_widget, set_widget_many, set_mode. Anything else = hint only.
 * Vault (properties.c2c_vault on a node, extra/properties.c2c_vault on a definition) is never
 * read or written: such a target is refused.
 */

export const FIX_KINDS = Object.freeze(["set_widget", "set_widget_many", "set_mode"]);
const MODE_NAMES = { 0: "always", 1: "on event", 2: "never (muted)", 3: "on trigger", 4: "bypass" };

export function isSupportedFix(fix) {
    return !!fix && typeof fix === "object" && FIX_KINDS.includes(fix.kind) && fix.node_id != null && fix.node_id !== "";
}

/** "7:5:3" / 3 / "3" -> [7,5,3] (numbers); null when malformed. */
export function parsePath(nodeId) {
    if (nodeId == null || nodeId === "") return null;
    const parts = String(nodeId).split(":").map((p) => Number(p));
    return parts.every((p) => Number.isFinite(p)) ? parts : null;
}

export function modeName(m) { return MODE_NAMES[m] ?? String(m); }

/** Index of a named widget inside serialized widgets_values (fe 1.59.6: widgets with serialize !== false). */
export function serializedWidgetIndex(widgets, name) {
    let idx = 0;
    for (const w of widgets || []) {
        if (!w || w.serialize === false) continue;
        if (w.name === name) return idx;
        idx++;
    }
    return -1;
}

/**
 * Build ops from a fix and the live node ({mode, widgets:[{name,value,serialize}]}).
 * Returns {ok:true, ops} or {ok:false, reason}.
 * op = {op:"widget", path, name, index, before, after} | {op:"mode", path, before, after}
 */
export function planFix(fix, liveNode) {
    if (!isSupportedFix(fix)) return { ok: false, reason: `fix kind "${fix?.kind}" is a hint only (not auto-applicable)` };
    const path = parsePath(fix.node_id);
    if (!path) return { ok: false, reason: `bad node id "${fix.node_id}"` };
    if (!liveNode) return { ok: false, reason: `node #${fix.node_id} is not in the graph any more` };
    if (isVaultNode(liveNode)) return { ok: false, reason: "C2C Vault: protected, not touched" };
    const ops = [];
    const widgetOp = (name, value) => {
        const w = (liveNode.widgets || []).find((x) => x && x.name === name);
        if (!w) return `widget "${name}" not found on node #${fix.node_id}`;
        const index = serializedWidgetIndex(liveNode.widgets, name);
        if (index < 0) return `widget "${name}" is not serialized`;
        ops.push({ op: "widget", path, name, index, before: w.value, after: value });
        return null;
    };
    if (fix.kind === "set_widget") {
        const err = widgetOp(fix.widget, fix.value);
        if (err) return { ok: false, reason: err };
    } else if (fix.kind === "set_widget_many") {
        if (!Array.isArray(fix.changes) || !fix.changes.length) return { ok: false, reason: "fix has no changes" };
        for (const ch of fix.changes) {
            const err = widgetOp(ch?.widget, ch?.value);
            if (err) return { ok: false, reason: err };
        }
    } else if (fix.kind === "set_mode") {
        ops.push({ op: "mode", path, before: liveNode.mode ?? 0, after: fix.value });
    }
    const changed = ops.filter((o) => !sameValue(o.before, o.after));
    if (!changed.length) return { ok: false, reason: "already applied: nothing would change" };
    return { ok: true, ops: changed };
}

/** Human-readable lines for the preview. */
export function describeOps(ops) {
    return (ops || []).map((o) => {
        const where = `#${o.path.join(":")}`;
        if (o.op === "mode") return { where, field: "mode", before: modeName(o.before), after: modeName(o.after) };
        return { where, field: o.name, before: fmt(o.before), after: fmt(o.after) };
    });
}

function fmt(v) {
    if (typeof v === "string") return JSON.stringify(v);
    try { return JSON.stringify(v) ?? String(v); } catch { return String(v); }
}

function sameValue(a, b) {
    if (a === b) return true;
    if (typeof a === "number" && typeof b === "number") return Math.abs(a - b) < 1e-12;
    return false;
}

export function isVaultNode(n) {
    const p = n?.properties;
    return !!(p && typeof p === "object" && "c2c_vault" in p);
}

export function isVaultDefinition(d) {
    for (const k of ["extra", "properties"]) {
        const v = d?.[k];
        if (v && typeof v === "object" && "c2c_vault" in v) return true;
    }
    return false;
}

function collectDefinitions(wf, out = new Map(), depth = 0) {
    const subs = wf?.definitions?.subgraphs;
    if (depth > 32 || !Array.isArray(subs)) return out;
    for (const d of subs) {
        if (d && d.id != null && !out.has(String(d.id))) {
            out.set(String(d.id), d);
            collectDefinitions(d, out, depth + 1);
        }
    }
    return out;
}

/**
 * Resolve a node path in serialized workflow JSON. Returns {node, definition, instances} or {error}.
 * definition = the subgraph definition holding the node (null at root); instances = how many subgraph
 * nodes anywhere use that definition (an edit inside a definition changes every instance).
 */
export function resolveInJSON(wf, path) {
    const defs = collectDefinitions(wf);
    let nodes = wf?.nodes || [];
    let definition = null;
    for (let i = 0; i < path.length; i++) {
        const node = nodes.find((n) => n && Number(n.id) === path[i]);
        if (!node) return { error: `node #${path.slice(0, i + 1).join(":")} not found` };
        if (isVaultNode(node)) return { error: "C2C Vault: protected, not touched" };
        if (i === path.length - 1) {
            return { node, definition, instances: definition ? countInstances(wf, defs, String(definition.id)) : 1 };
        }
        const d = defs.get(String(node.type));
        if (!d) return { error: `node #${path.slice(0, i + 1).join(":")} is not a subgraph` };
        if (isVaultDefinition(d)) return { error: "C2C Vault: protected, not touched" };
        definition = d;
        nodes = d.nodes || [];
    }
    return { error: "empty path" };
}

function countInstances(wf, defs, defId) {
    let c = 0;
    const scan = (nodes) => { for (const n of nodes || []) if (String(n?.type) === defId) c++; };
    scan(wf.nodes);
    for (const d of defs.values()) scan(d.nodes);
    return c;
}

/**
 * Dry run: apply ops to a deep copy of the serialized workflow. The input is never mutated.
 * Returns {ok:true, workflow, instances} or {ok:false, reason}. Before-values are checked against
 * the copy so a stale plan (graph edited since) is refused instead of written blind.
 */
export function applyFixToJSON(workflow, ops) {
    if (!workflow || typeof workflow !== "object") return { ok: false, reason: "no workflow" };
    if (!Array.isArray(ops) || !ops.length) return { ok: false, reason: "no ops" };
    const wf = structuredClone(workflow);
    let instances = 1;
    for (const o of ops) {
        const r = resolveInJSON(wf, o.path);
        if (r.error) return { ok: false, reason: r.error };
        instances = Math.max(instances, r.instances || 1);
        const n = r.node;
        if (o.op === "mode") {
            if (!sameValue(n.mode ?? 0, o.before)) return { ok: false, reason: `mode of #${o.path.join(":")} changed since the preview` };
            n.mode = o.after;
        } else if (o.op === "widget") {
            const vals = n.widgets_values;
            if (Array.isArray(vals)) {
                if (o.index >= vals.length) return { ok: false, reason: `widget "${o.name}" missing in the saved node` };
                if (!sameValue(vals[o.index], o.before)) return { ok: false, reason: `widget "${o.name}" changed since the preview` };
                vals[o.index] = o.after;
            } else if (vals && typeof vals === "object" && o.name in vals) {
                vals[o.name] = o.after;           // dict-form widgets_values
            } else {
                return { ok: false, reason: `widget "${o.name}" missing in the saved node` };
            }
            const named = n.widgets_values_named;
            if (named && typeof named === "object" && o.name in named) named[o.name] = o.after;
        } else {
            return { ok: false, reason: `unknown op "${o.op}"` };
        }
    }
    return { ok: true, workflow: wf, instances };
}

export function findingKey(f) {
    return `${f?.id ?? ""}|${f?.node_id ?? ""}|${f?.detail ?? ""}`;
}

/** Compare two analyses: findings that disappear (fixed) and new ones (introduced). */
export function diffFindings(before, after) {
    const b = new Map((before || []).map((f) => [findingKey(f), f]));
    const a = new Map((after || []).map((f) => [findingKey(f), f]));
    return {
        fixed: [...b.keys()].filter((k) => !a.has(k)).map((k) => b.get(k)),
        introduced: [...a.keys()].filter((k) => !b.has(k)).map((k) => a.get(k)),
    };
}
