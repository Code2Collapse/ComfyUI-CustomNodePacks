/**
 * A value the user cannot see never changes by itself (2026-12-11 bug hunt).
 *
 * Core changes every seed after each queue while its "control after generate" says randomize, increment or decrement -
 * also when our own layout hides both rows because the mode does not use the seed or its section is closed. The node
 * then counts as changed: it and everything after it run again, and a paid or slow request is sent again.
 * While the seed and its control are hidden, the control pauses; as soon as they show, it works as core's.
 *
 * Inside a subgraph core puts the seed on the subgraph node and advances it there, through this same control widget.
 * That one pauses only when the node's mode does not read the seed at all (widget.__c2cUnused, a value or a function, set by the layouts).
 *
 * The same file ships in the CNP and MiniMax Suite packs; the first one loaded serves both.
 */
import { app } from "../../scripts/app.js";

const CONTROL = "control_after_generate";
// nodes whose own panel hides the standard rows without our visibility helper
const OWN_PANEL = /^(NG|MiniMaxH3_)/;

/** Is this seed hidden by a C2C layout? A widget card draws the row itself; there the owner's verdict counts. */
export function seedHidden(node, seed, control) {
    if (seed.__c2cCard && !seed.__c2cCard.disposed) return seed.__c2cWanted === false;
    const off = (w) => w.__mec_hidden === true
        || (OWN_PANEL.test(node.comfyClass || node.type || "") && (w.hidden === true || w.options?.hidden === true));
    return off(control);
}

/** The seed sits on the subgraph node and this node ignores it in its mode. Not claimed while another of its controls
 *  is set from outside: the layout then judged a value that may not be the one that runs. */
export function seedUnused(node, seed) {
    const unused = typeof seed.__c2cUnused === "function" ? seed.__c2cUnused() : seed.__c2cUnused === true;
    const wired = node.inputs?.filter((i) => i.link != null && i.widget).map((i) => i.widget.name) ?? [];
    return unused && wired.length === 1 && wired[0] === seed.name;
}

export function guardNode(node) {
    const widgets = node?.widgets || [];
    widgets.forEach((control, i) => {
        if (control?.name !== CONTROL || control.__c2cSeedGuard) return;
        const seed = widgets.find((w) => w.linkedWidgets?.includes(control)) || widgets[i - 1];
        if (!seed) return;
        control.__c2cSeedGuard = true;
        for (const hook of ["beforeQueued", "afterQueued"]) {
            const run = control[hook];
            if (typeof run !== "function") continue;
            const guarded = function (...a) {
                return seedHidden(node, seed, control) ? undefined : run.apply(this, a);
            };
            // a getter: without both hooks core does not count the widget as a control, also not for the subgraph node
            Object.defineProperty(control, hook, { configurable: true, enumerable: true,
                get: () => (seedUnused(node, seed) ? undefined : guarded),
                set(v) { Object.defineProperty(control, hook, { configurable: true, enumerable: true, writable: true, value: v }); } });
        }
    });
}

if (!globalThis.__c2cHiddenSeedExt) {
    globalThis.__c2cHiddenSeedExt = true;
    app.registerExtension({ name: "C2C.HiddenSeed", nodeCreated(node) { guardNode(node); } });
}
