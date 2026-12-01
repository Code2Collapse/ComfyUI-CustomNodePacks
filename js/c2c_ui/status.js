/**
 * c2c_ui/status.js - shared model / dependency status components (L9.393, A25 spec 3.2).
 *
 * statusPill(state, text): a coloured dot + text. Built with textContent: a package or model name is never parsed as
 *   HTML (the diagnostics sidebar's string-built pill interpolated raw text into markup).
 * depStatusList(items): one row per model / package - name, pill, detail, and the fix as a copy-able command or a link.
 *   items: [{name, state: ready|info|warn|error|idle, detail?, fix?: {command?, url?, label?}}]
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { button } from "./components.js";
import { STATES, worstState } from "./status_core.js";

export function statusPill(state, text) {
    ensureStyles();
    const s = STATES.includes(state) ? state : "idle";
    const pill = document.createElement("span");
    pill.className = `c2c-ui-pill-status c2c-ui-pill-status--${s}`;
    const dot = document.createElement("span");
    dot.className = "c2c-ui-pill-status__dot";
    const label = document.createElement("span");
    label.textContent = String(text ?? "");
    pill.append(dot, label);
    pill.setAttribute("role", "status");
    return pill;
}

async function copy(text, btn) {
    try {
        await navigator.clipboard.writeText(text);
        const old = btn.lastChild.textContent;
        btn.lastChild.textContent = "Copied";
        setTimeout(() => { btn.lastChild.textContent = old; }, 1200);
    } catch (_e) {
        btn.title = `Copy failed - select and copy: ${text}`;
    }
}

export function depStatusList(items, opts = {}) {
    ensureStyles();
    const root = document.createElement("div");
    root.className = "c2c-ui-deps";
    const list = Array.isArray(items) ? items : [];
    if (opts.summary !== false) {
        const head = document.createElement("div");
        head.className = "c2c-ui-deps__head";
        const bad = list.filter((it) => it?.state === "error" || it?.state === "warn").length;
        head.append(statusPill(worstState(list), bad ? `${bad} of ${list.length} need attention` : `All ${list.length} ready`));
        root.append(head);
    }
    for (const it of list) {
        const row = document.createElement("div");
        row.className = "c2c-ui-deps__row";
        const name = document.createElement("span");
        name.className = "c2c-ui-deps__name";
        name.textContent = String(it?.name ?? "");
        row.append(statusPill(it?.state, it?.label || it?.state || "idle"), name);
        if (it?.detail) {
            const d = document.createElement("span");
            d.className = "c2c-ui-deps__detail";
            d.textContent = String(it.detail);
            row.append(d);
        }
        if (it?.fix?.command) {
            const b = button(it.fix.label || "Copy fix");
            b.title = it.fix.command;
            b.addEventListener("click", () => copy(it.fix.command, b));
            row.append(b);
        } else if (it?.fix?.url) {
            const a = document.createElement("a");
            a.className = "c2c-ui-deps__link";
            a.href = it.fix.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = it.fix.label || "Download";
            row.append(a);
        }
        root.append(row);
    }
    return root;
}
