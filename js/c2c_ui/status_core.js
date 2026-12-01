/**
 * c2c_ui/status_core.js - pure model / dependency status logic (L9.393, A25 spec 3.2). No DOM: Node-tested.
 * Promoted from js/c2c_dep_conflict_modal.js (the pip fix command) and js/c2c_viewer/viewer.js (the missing-model
 * hint), which both use these now with the same text as before.
 *
 * License: Apache-2.0
 */

export const STATES = ["ready", "info", "warn", "error", "idle"];
const RANK = { error: 4, warn: 3, info: 2, idle: 1, ready: 0 };

/** The worst state of a list of {state} items ("ready" for an empty list). */
export function worstState(items) {
    let worst = "ready";
    for (const it of items || []) {
        const s = STATES.includes(it?.state) ? it.state : "idle";
        if (RANK[s] > RANK[worst]) worst = s;
    }
    return worst;
}

export const PIP_HEAD = "python -m pip install --upgrade --force-reinstall";

/**
 * One pip command that reinstalls every package a dependency report marks as breaking, with its required version
 * (reports: [{report: {breaking: [{package, required}]}}]). null when nothing breaks.
 */
export function pipFixCommand(reports, head = PIP_HEAD) {
    const pkgs = [];
    for (const r of reports || []) {
        if (!r?.report) continue;
        for (const e of r.report.breaking || []) {
            const tok = e.required && e.required !== "(any)" ? `${e.package}${String(e.required).replace(/\s+/g, "")}`
                : e.package;
            if (!pkgs.includes(tok)) pkgs.push(tok);
        }
    }
    return pkgs.length ? `${head} ${pkgs.join(" ")}` : null;
}

/**
 * The plain-English fix for a missing model ({file, folder, url} from the server). ``what`` names the model.
 * ``mode`` "tooltip" (a control's title) or "error" (an action that cannot run).
 */
export function missingModelHint(missing, what = "SAM 3 checkpoint", mode = "tooltip") {
    if (!missing) return mode === "error" ? `No ${what} is installed.` : `No ${what}.`;
    const where = `put ${missing.file} in ${missing.folder} (download: ${missing.url}), then press R in ComfyUI.`;
    return mode === "error" ? `No ${what} is installed: ${where}` : `No ${what}. ${where[0].toUpperCase()}${where.slice(1)}`;
}
