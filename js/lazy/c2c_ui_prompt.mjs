/**
 * c2c_ui/prompt.js - shared prompt-box behaviour (L9.395, A25 spec 3.2).
 *
 * attachPromptKeys(textarea, opts): Ctrl+Up / Ctrl+Down (Cmd on macOS) raise / lower the weight of the selection or
 *   the word under the caret ("(word:1.1)", steps of opts.step, default 0.1; Shift = 0.05). The edit goes through
 *   the browser's undo stack (Ctrl+Z works) and fires "input" so frameworks see it. Returns a detach function.
 *
 * License: Apache-2.0
 */

import { adjustWeight } from "../c2c_ui/prompt_core.js";

export function attachPromptKeys(textarea, opts = {}) {
    if (!textarea) return () => {};
    const step = opts.step > 0 ? opts.step : 0.1;
    const onKey = (e) => {
        if (!(e.ctrlKey || e.metaKey) || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
        const d = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? step / 2 : step);
        const r = adjustWeight(textarea.value, textarea.selectionStart, textarea.selectionEnd, d);
        if (!r) return;
        e.preventDefault();
        e.stopPropagation();                         // the graph must not see Ctrl+arrows
        textarea.focus();
        textarea.setSelectionRange(0, textarea.value.length);
        // execCommand keeps the edit on the undo stack; fall back to a plain value write
        const ok = typeof document !== "undefined" && document.execCommand?.("insertText", false, r.text);
        if (!ok) textarea.value = r.text;
        textarea.setSelectionRange(r.start, r.end);
        if (!ok) textarea.dispatchEvent(new Event("input", { bubbles: true }));
        opts.onChange?.(r.text);
    };
    textarea.addEventListener("keydown", onKey);
    return () => textarea.removeEventListener("keydown", onKey);
}
