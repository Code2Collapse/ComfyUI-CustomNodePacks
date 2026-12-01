/**
 * c2c_ui/prompt_core.js - pure prompt-editing logic for every prompt box (L9.395, A25 spec 3.2). No DOM: Node-tested.
 * splitPositiveNegative / tagList / dedupeTags moved verbatim from js/c2c_prompt_wizard.js (which imports them now).
 * New: adjustWeight - the selection's (text:weight) goes up / down in steps, the convention most prompt UIs use.
 *
 * License: Apache-2.0
 */

/** "--- POSITIVE --- ... --- NEGATIVE --- ..." (and "POSITIVE:", etc.) -> {positive, negative}. */
export function splitPositiveNegative(text) {
    // Tolerate variations: "--- POSITIVE ---", "POSITIVE:", etc.
    const norm = text.replace(/\r/g, "");
    const re = /(?:^|\n)\s*(?:[-—=]{1,5}\s*)?(POSITIVE|NEGATIVE)\s*(?:[-—=:]{1,5})?\s*\n/gi;
    const indices = [];
    let m;
    while ((m = re.exec(norm)) !== null) indices.push({ kind: m[1].toUpperCase(), at: m.index, end: re.lastIndex });
    if (indices.length === 0) return { positive: norm.trim(), negative: "" };
    const out = { positive: "", negative: "" };
    for (let i = 0; i < indices.length; i++) {
        const cur = indices[i];
        const next = indices[i + 1];
        const body = norm.slice(cur.end, next ? next.at : norm.length).trim();
        if (cur.kind === "POSITIVE" && !out.positive) out.positive = body;
        else if (cur.kind === "NEGATIVE" && !out.negative) out.negative = body;
    }
    return out;
}

export function tagList(...items) {
    return items.flat().map(s => String(s || "").trim()).filter(Boolean);
}

/** Drop repeated tags, case-insensitively, keeping the first spelling and the order. */
export function dedupeTags(list) {
    const seen = new Set(); const out = [];
    for (const t of list) { const k = t.toLowerCase(); if (!seen.has(k)) { seen.add(k); out.push(t); } }
    return out;
}

const round2 = (v) => Math.round(v * 100) / 100;
const fmt = (v) => String(round2(v));

/**
 * Change the weight of the selected words (or the word under the caret). Inside an existing "(text:1.2)" the number
 * moves; otherwise the words are wrapped as "(text:1.1)". A weight that lands on 1 is unwrapped back to plain text.
 * Weights stay in [0, 3]. Returns {text, start, end} with the selection on the words, or null when there is nothing
 * to weight.
 */
export function adjustWeight(text, start, end, delta = 0.1) {
    const s = String(text ?? "");
    let a = Math.max(0, Math.min(start, end)), b = Math.min(s.length, Math.max(start, end));
    // already inside "(words:number)"? find the group that contains the selection
    const groupRe = /\(([^()]*?):\s*(-?\d+(?:\.\d+)?)\)/g;
    let g;
    while ((g = groupRe.exec(s)) !== null) {
        const gs = g.index, ge = g.index + g[0].length;
        if (a >= gs && b <= ge) {
            const words = g[1];
            const w = Math.min(3, Math.max(0, round2(parseFloat(g[2]) + delta)));
            if (Math.abs(w - 1) < 1e-9) {
                const out = s.slice(0, gs) + words + s.slice(ge);
                return { text: out, start: gs, end: gs + words.length };
            }
            const rep = `(${words}:${fmt(w)})`;
            return { text: s.slice(0, gs) + rep + s.slice(ge), start: gs + 1, end: gs + 1 + words.length };
        }
    }
    if (a === b) {                                     // no selection: the word (or tag) under the caret
        const isWord = (c) => c !== undefined && !/[\s,()]/.test(c);
        while (a > 0 && isWord(s[a - 1])) a--;
        while (b < s.length && isWord(s[b])) b++;
    }
    while (a < b && /\s/.test(s[a])) a++;               // trim the selection
    while (b > a && /\s/.test(s[b - 1])) b--;
    if (a >= b) return null;
    const words = s.slice(a, b);
    const w = Math.min(3, Math.max(0, round2(1 + delta)));
    if (Math.abs(w - 1) < 1e-9) return { text: s, start: a, end: b };
    const rep = `(${words}:${fmt(w)})`;
    return { text: s.slice(0, a) + rep + s.slice(b), start: a + 1, end: a + 1 + words.length };
}

/** A rough token count for a "keep it under N tokens" readout: words and punctuation, CLIP-like (~4 chars/token). */
export function roughTokens(text) {
    const s = String(text ?? "").trim();
    if (!s) return 0;
    let n = 0;
    for (const part of s.split(/[\s,]+/)) if (part) n += Math.max(1, Math.ceil(part.length / 4));
    return n + (s.match(/[,()]/g) || []).length;
}
