/**
 * A value the user cannot see never changes by itself (2026-12-11 bug hunt).
 *
 * Core changes every seed after each queue while its "control after generate" says randomize, increment or decrement -
 * also when our own layout hides both rows because the mode does not use the seed or its section is closed. The node
 * then counts as changed: it and everything after it run again, and a paid or slow request is sent again.
 * While the seed and its control are hidden, the control pauses; as soon as they show, it works as core's.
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
            control[hook] = function (...a) {
                return seedHidden(node, seed, control) ? undefined : run.apply(this, a);
            };
        }
    });
}

if (!globalThis.__c2cHiddenSeedExt) {
    globalThis.__c2cHiddenSeedExt = true;
    app.registerExtension({ name: "C2C.HiddenSeed", nodeCreated(node) { guardNode(node); } });
}
