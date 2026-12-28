/**
 * c2c_ui/widget_card_core.js — the pure decisions behind the C2C widget card (L9.423 / L9.426, Phase 0.2).
 *
 * No DOM, no app import: tests/test_c2c_widget_card.py runs every function here under plain Node.
 *   - typed numbers and sums (1024*1.5) without eval
 *   - scrub / step / clamp / format maths for the number control
 *   - which rows a card shows (`when`, the owner's wanted flag, the "More" fold) and where each row sits
 *   - the socket y a hidden widget reports so a wire still lands on its row
 *   - the help card's text, built from the node's Python DESCRIPTION and input tooltips
 *
 * PORTED FROM: ComfyUI-AusBoss js/shared/scrub_input.mjs (sumValue, quantizeScrubValue, stepDecimals,
 * formatScrubValue, steppedValue, scrubbedValue), js/shared/widget_card_math.mjs (visibleRows, cardHeight, rowTops,
 * socketWidgetY, scrubSteps, rowKind, commitWidgetValue, widgetTooltip) and js/shared/help_badge.mjs (badge geometry,
 * helpSections) — MIT, Copyright (c) 2026 ausboss (LICENSE-AUSBOSS.txt beside this file). Adapted: C2C names,
 * owner-decided visibility (`wanted`), double-click edit commit, refined help text with sections / ranges / defaults.
 *
 * License: Apache-2.0 (this adaptation); the ported parts stay under their MIT notice.
 */

// ── layout constants (px, unscaled canvas units) ───────────────────────────────────────────────────────────────────
export const ROW_HEIGHT = 26;
export const ROW_GAP = 4;
export const SECTION_HEIGHT = 18;
export const GROUP_HEIGHT = 22;
export const HINT_HEIGHT = 14;
export const CARD_PAD = 6;
/** A widget's input socket is drawn this far below the widget's y (LiteGraph: half a slot). */
export const SLOT_OFFSET = 10;
/** The frontend's DOM-widget wrapper: the element starts this far below the widget's y (DomWidgets margin). */
export const WRAPPER_TOP = 10;
/** ... and eats this much of the declared height in insets. */
export const WRAPPER_INSET = 16;

// ── scrub gesture ──────────────────────────────────────────────────────────────────────────────────────────────────
export const SCRUB_DEAD_ZONE = 3;          // px of travel before a press becomes a scrub (a click stays a click)
export const SCRUB_PIXELS_PER_STEP = 4;
export const SCRUB_SLOW_FACTOR = 4;        // Shift on a control with no finer step: same step, 4x the travel

export function isScrubGesture(dx, dy) {
    return Math.abs(dx) > SCRUB_DEAD_ZONE && Math.abs(dx) >= Math.abs(dy);
}

/** Clamp into [min, max] and round to `decimals`; a non-number becomes min (or 0). Never returns -0. */
export function quantize(value, { min = -Infinity, max = Infinity, decimals = 2 } = {}) {
    const n = Number(value);
    if (value === null || value === "" || !Number.isFinite(n)) {
        return quantize(Number.isFinite(min) ? min : 0, { min, max, decimals });
    }
    const c = Math.max(min, Math.min(max, n));
    const f = 10 ** Math.max(0, Math.min(12, decimals));
    const r = Math.round(c * f) / f;
    return r === 0 ? 0 : r;
}

/** How many decimals a step reaches: 0.05 -> 2, 0.5 -> 1, 8 -> 0. */
export function stepDecimals(step) {
    const t = String(Number(Math.abs(Number(step) || 0).toFixed(6)));
    const dot = t.indexOf(".");
    return dot < 0 ? 0 : t.length - dot - 1;
}

/** The text a value shows as. `minDecimals` drops trailing zeroes past that many (1.00 shows, 0.855 stays). */
export function formatValue(value, { decimals = 2, minDecimals = null } = {}) {
    if (value === null || value === undefined || value === "") return "";
    const held = Math.max(0, decimals);
    const text = Number(value).toFixed(held);
    if (minDecimals === null || minDecimals === undefined || minDecimals >= held) return text;
    const keep = text.length - (held - Math.max(0, minDecimals));
    let end = text.length;
    while (end > keep && text[end - 1] === "0") end -= 1;
    return text[end - 1] === "." ? text.slice(0, end - 1) : text.slice(0, end);
}

/** `count` steps of `size` from `start`; with `snap` the steps land on multiples of `size` (1 -> 8 -> 16). */
export function steppedValue(start, count, size, snap = false) {
    const n = Number(start);
    if (!snap || !count) return n + count * size;
    const units = n / size;
    const from = count > 0 ? Math.floor(units + 1e-9) : Math.ceil(units - 1e-9);
    return (from + count) * size;
}

/** The value under the pointer during a scrub (`fine` = Shift held). */
export function scrubbedValue(start, dx, fine, opts = {}) {
    const { step = 1, fineStep = null, snap = false } = opts;
    if (Math.abs(dx) <= SCRUB_DEAD_ZONE) return quantize(start, opts);
    const finer = fineStep != null && fineStep < step;
    const size = fine && finer ? fineStep : step;
    const px = fine && !finer ? SCRUB_PIXELS_PER_STEP * SCRUB_SLOW_FACTOR : SCRUB_PIXELS_PER_STEP;
    const travel = dx - Math.sign(dx) * SCRUB_DEAD_ZONE;
    const steps = Math.round(travel / px);
    return quantize(steppedValue(start, steps, size, snap && size === step), opts);
}

/**
 * Coarse / fine steps and decimals from a widget's options. ComfyUI number widgets carry `step2` (the real
 * increment), the legacy `step` (10x it) and `precision`/`round`. Ints move by their increment; a 0..1-ish float by
 * 0.05 (fine = its increment); a wide float by ten increments. A wide pixel size (`pixels`) moves by 8.
 */
export function scrubSteps(options = {}, isFloat = true, pixels = false) {
    const raw = options.step2 ?? (options.step != null ? options.step / 10 : null);
    const fine = Number(raw) > 0 ? Number(raw) : (isFloat ? 0.01 : 1);
    const range = Number(options.max ?? Infinity) - Number(options.min ?? -Infinity);
    let step;
    if (!isFloat) step = pixels && Number.isFinite(range) && range > 2048 ? 8 : Math.max(1, Math.round(fine));
    else if (Number.isFinite(range) && range <= 2) step = Math.max(fine, 0.05);
    else step = fine * 10;
    const prec = Number(options.precision);
    const decimals = isFloat ? (Number.isFinite(prec) ? prec : Math.max(0, -Math.floor(Math.log10(fine) + 1e-9))) : 0;
    return { step, fineStep: isFloat ? fine : Math.max(1, Math.round(fine)), decimals: Math.min(decimals, 10) };
}

/** 0..1 position of a value in a finite range, for the fill track; null when the range is open or huge. */
export function fillFraction(value, min, max) {
    const lo = Number(min), hi = Number(max), v = Number(value);
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo || !Number.isFinite(v)) return null;
    if (hi - lo > 1e6) return null;           // a "-1e9..1e9" box is not a slider
    return Math.max(0, Math.min(1, (v - lo) / (hi - lo)));
}

// ── typed numbers: plain arithmetic only, never eval ───────────────────────────────────────────────────────────────
const SUM_LIMIT = 200;
const SUM_NUMBER = /(?:\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)/iy;

/**
 * A number or a sum typed into a box: 1024*1.5, (1920-64)/2, -0.5, 2e3, 10%3. Marks: + - * / %, brackets, a sign.
 * Returns the finite answer or null (anything else, letters, calls, too long). A recursive-descent parser, so
 * "alert(1)", "constructor", "1;2" are simply not sums.
 */
export function evalMath(text) {
    const src = String(text ?? "").trim();
    if (!src || src.length > SUM_LIMIT) return null;
    let at = 0;
    const skip = () => { while (src[at] === " " || src[at] === "\t") at += 1; };
    const atom = () => {
        skip();
        const m = src[at];
        if (m === "+" || m === "-") {
            at += 1;
            const v = atom();
            return v === null ? null : m === "-" ? -v : v;
        }
        if (m === "(") {
            at += 1;
            const v = sum();
            skip();
            if (v === null || src[at] !== ")") return null;
            at += 1;
            return v;
        }
        SUM_NUMBER.lastIndex = at;
        const hit = SUM_NUMBER.exec(src);
        if (!hit) return null;
        at += hit[0].length;
        return Number(hit[0]);
    };
    const product = () => {
        let v = atom();
        while (v !== null) {
            skip();
            const m = src[at];
            if (m !== "*" && m !== "/" && m !== "%") break;
            at += 1;
            const n = atom();
            if (n === null) return null;
            v = m === "*" ? v * n : m === "/" ? v / n : v % n;
        }
        return v;
    };
    function sum() {
        let v = product();
        while (v !== null) {
            skip();
            const m = src[at];
            if (m !== "+" && m !== "-") break;
            at += 1;
            const n = product();
            if (n === null) return null;
            v = m === "+" ? v + n : v - n;
        }
        return v;
    }
    const v = sum();
    skip();
    if (v === null || at !== src.length || !Number.isFinite(v)) return null;
    return v === 0 ? 0 : v;
}

/**
 * What an inline edit commits. `kind` "number": the typed text as a number or sum, clamped and rounded (an int widget
 * rounds to a whole number); text that is not a sum -> { ok: false } and the old value stays. `kind` "text": the text
 * as typed. Returns { ok, value, changed }.
 */
export function commitEdit(text, { kind = "number", current, min = -Infinity, max = Infinity, decimals = 2,
    isFloat = true } = {}) {
    if (kind !== "number") {
        const v = String(text ?? "");
        return { ok: true, value: v, changed: v !== String(current ?? "") };
    }
    const n = evalMath(text);
    if (n === null) return { ok: false, value: current, changed: false };
    let v = quantize(n, { min, max, decimals: isFloat ? decimals : 0 });
    if (!isFloat) v = Math.round(v);
    return { ok: true, value: v, changed: v !== current };
}

// ── units ──────────────────────────────────────────────────────────────────────────────────────────────────────────
const UNIT_RULES = [
    [/(^|_)fps$|frame_?rate/, "fps"],
    [/(^|_)(angle|rotation|rotate|hue_shift|degrees?)$/, "°"],
    [/(^|_)(seconds|secs|duration_s|time_s)$/, "s"],
    [/(^|_)(width|height|radius|grow|feather|blur|blur_radius|pad|padding|dilate|erode|margin|size_px|px)$/, "px"],
    [/(^|_)(percent|pct)$/, "%"],
    [/(^|_)megapixels?$|(^|_)mp$/, "MP"],
];
/** A short unit suffix for an input name, or "" (an explicit row.unit always wins in the card). */
export function unitFor(name) {
    const n = String(name || "").toLowerCase();
    for (const [re, unit] of UNIT_RULES) if (re.test(n)) return unit;
    return "";
}

// ── rows ───────────────────────────────────────────────────────────────────────────────────────────────────────────
const SEGMENT_MAX_OPTIONS = 4;
const SEGMENT_MAX_CHARS = 26;

export const isHeader = (row) => row && row.group !== undefined && row.widget === undefined && row.section === undefined;
export const isSection = (row) => row && row.section !== undefined;
export const isControl = (row) => row && row.widget !== undefined;

/** Approximate px of a label in the pill's 600 11px UI font (+ the button's 3 px side padding). */
export const SEG_CHAR_PX = 6.6;
export const SEG_PAD_PX = 8;
/** The control column of a card row at a node width: card padding 8+8, label column ~34 %, column gap 8. */
export function controlWidth(nodeWidth) {
    const inner = Math.max(0, Number(nodeWidth || 0) - 16 - 20);
    return Math.max(0, inner * 0.66 - 8);
}
/**
 * A combo is a segmented pill only when EVERY label fits its equal share of the control at full width (2-4 options);
 * otherwise it falls back to a compact select, never to truncated chips ("li... s... c... h...", live L9.423).
 * Without a width the old character budget applies.
 */
export function segmentFits(labels, availPx = null) {
    if (!Array.isArray(labels) || labels.length < 2 || labels.length > SEGMENT_MAX_OPTIONS) return false;
    if (availPx === null || availPx === undefined) return labels.reduce((s, l) => s + String(l).length, 0) <= SEGMENT_MAX_CHARS;
    const share = (Number(availPx) - 4) / labels.length;           // seg padding 2 + 2
    return labels.every((l) => String(l).length * SEG_CHAR_PX + SEG_PAD_PX <= share);
}

export function comboValues(widget) {
    let v = widget?.options?.values;
    if (typeof v === "function") { try { v = v(widget); } catch (_e) { v = []; } }
    return Array.isArray(v) ? v : [];
}

/** The control a row gets, from the widget it mirrors (unless the row names one). */
export function rowKind(row, widget, availPx = null) {
    if (row.kind) return row.kind;
    const t = String(widget?.__c2cCardType ?? widget?.type ?? "");
    if (t === "number" || t === "slider" || t === "INT" || t === "FLOAT") return "scrub";
    if (t === "combo") {
        const labels = comboValues(widget).map((v) => row.labels?.[v] ?? String(v));
        return segmentFits(labels, availPx) ? "segment" : "select";
    }
    if (t === "toggle" || t === "boolean") return "switch";
    if (t === "customtext" || t === "textarea") return "skip";     // multiline keeps its own editor
    if (t === "button") return "skip";
    return "text";
}

/** A float widget (decimals) or an int one. */
export function isFloatWidget(widget) {
    const p = widget?.options?.precision;
    if (p !== undefined && p !== null) return Number(p) > 0;
    const r = widget?.options?.round;
    if (r !== undefined && r !== null && r !== false) return !Number.isInteger(Number(r));
    const s = widget?.options?.step2;
    if (s !== undefined && s !== null) return !Number.isInteger(Number(s));
    return !Number.isInteger(Number(widget?.value));
}

/**
 * Which rows show. A control row is out when its `when(values, node)` says false, when the node's visibility owner
 * does not want it (`ctx.wanted(name) === false`, the C2C one-owner rule), or when it sits in a closed group. A group
 * header ("More") stays while at least one row under it would show with the group open; a section caption stays
 * while a row after it (up to the next caption / header) shows.
 */
export function visibleRows(rows, values, groups = {}, ctx = {}) {
    const node = ctx.node ?? null;
    const wanted = typeof ctx.wanted === "function" ? ctx.wanted : () => true;
    const own = (row) => {
        if (!isControl(row)) return true;
        if (row.kind === "hidden") return false;      // managed (hidden, saved, socket on the card edge), no row
        if (typeof row.when === "function") {
            let ok = true;
            try { ok = row.when(values, node) !== false; } catch (_e) { ok = true; }   // a broken rule shows
            if (!ok) return false;
        }
        return wanted(row.widget) !== false;
    };
    const shownOpen = rows.map(own);
    const out = [];
    rows.forEach((row, i) => {
        if (isHeader(row)) {
            const any = rows.some((r, j) => j > i && r.inGroup === row.group && isControl(r) && shownOpen[j]);
            if (any) out.push(row);
            return;
        }
        if (row.inGroup && !groups[row.inGroup]) return;
        if (isSection(row)) {
            for (let j = i + 1; j < rows.length; j++) {
                const r = rows[j];
                if (isSection(r) || isHeader(r)) break;
                if (isControl(r) && shownOpen[j] && (!r.inGroup || groups[r.inGroup])) { out.push(row); break; }
            }
            return;
        }
        if (shownOpen[i]) out.push(row);
    });
    return out;
}

/** How many control rows sit in a group and would show with it open (the "More · 5" count). */
export function groupCount(rows, group, values, ctx = {}) {
    const open = visibleRows(rows, values, { [group]: true }, ctx);
    return open.filter((r) => isControl(r) && r.inGroup === group).length;
}

export function rowHeight(row) {
    if (isSection(row)) return SECTION_HEIGHT;
    if (isHeader(row)) return GROUP_HEIGHT;
    return ROW_HEIGHT + (row.hint ? HINT_HEIGHT : 0);
}

export function cardHeight(rows) {
    if (!rows.length) return CARD_PAD * 2;
    return CARD_PAD * 2 + rows.reduce((s, r) => s + rowHeight(r), 0) + ROW_GAP * (rows.length - 1);
}

/** Where each visible row starts, from the card's top edge. */
export function rowTops(rows) {
    let y = CARD_PAD;
    return rows.map((r) => { const t = y; y += rowHeight(r) + ROW_GAP; return t; });
}

/**
 * The y a hidden widget reports so LiteGraph draws (and hit-tests) its input socket level with the card row: the
 * socket sits SLOT_OFFSET below the widget's y, and belongs on the row's control line.
 */
export function socketWidgetY(cardY, rowTop, insetTop = WRAPPER_TOP) {
    return cardY + insetTop + rowTop + ROW_HEIGHT / 2 - SLOT_OFFSET;
}

/**
 * Socket y for every managed widget name: its row's y when the row shows; a row folded into a closed group rides its
 * group header; any other hidden row sits on the card's top edge. Returns Map(name -> y).
 */
export function socketMap(allRows, visible, cardY) {
    const tops = rowTops(visible);
    const at = new Map();
    visible.forEach((r, i) => at.set(r, tops[i]));
    const out = new Map();
    for (const r of allRows) {
        if (!isControl(r)) continue;
        let top = at.get(r);
        if (top === undefined && r.inGroup) {
            const header = visible.find((h) => isHeader(h) && h.group === r.inGroup);
            if (header) top = at.get(header) - (ROW_HEIGHT - GROUP_HEIGHT) / 2;
        }
        out.set(r.widget, top === undefined ? cardY + WRAPPER_TOP - SLOT_OFFSET : socketWidgetY(cardY, top));
    }
    return out;
}

/** Write a value the way LiteGraph's own widgets do: set, run the widget callback, tell the node. */
export function commitWidgetValue(node, widget, value, canvas) {
    const prev = widget.value;
    widget.value = value;
    try { widget.callback?.(value, canvas, node, undefined, undefined); } catch (e) { console.error(e); }
    try { node?.onWidgetChanged?.(widget.name, value, prev, widget); } catch (e) { console.error(e); }
}

/** A widget's hover text: its own tooltip, else the node definition's. */
export function widgetTooltip(nodeData, name, widget = null) {
    const own = widget?.options?.tooltip ?? widget?.tooltip;
    if (typeof own === "string" && own) return own;
    const spec = nodeData?.input?.required?.[name] ?? nodeData?.input?.optional?.[name];
    const t = Array.isArray(spec) ? spec[1]?.tooltip : undefined;
    return typeof t === "string" ? t : "";
}

/** "diff_gain" -> "Diff gain". A row label never shouts and never shows underscores. */
export function prettyLabel(name) {
    const s = String(name || "").replace(/_+/g, " ").trim();
    return s ? s[0].toUpperCase() + s.slice(1) : s;
}

/**
 * Strip redundant shared leading words from visible row labels (e.g. "Preview display mode", "Preview opacity" ->
 * "Display mode", "Opacity") so narrow card label columns don't truncate to "Preview o..." x3.
 */
export function stripCommonLabelPrefix(items) {
    const out = new Map();
    if (!Array.isArray(items)) return out;
    for (const it of items) out.set(it.widget, String(it.label ?? ""));
    if (items.length < 2) return out;
    const skipFirst = items.length >= 3 && /^(mode|operation|backend|task|action)$/i.test(String(items[0].widget || ""));
    const group = skipFirst ? items.slice(1) : items;
    const split = group.map((it) => String(it.label || "").trim().split(/\s+/).filter(Boolean));
    const minLen = Math.min(...split.map((w) => w.length));
    let k = 0;
    while (k + 1 < minLen) {
        const w0 = split[0][k].toLowerCase();
        if (split.every((w) => w[k].toLowerCase() === w0)) k += 1;
        else break;
    }
    if (k > 0) {
        for (let i = 0; i < group.length; i++) {
            const rem = split[i].slice(k).join(" ");
            if (rem) out.set(group[i].widget, rem[0].toUpperCase() + rem.slice(1));
        }
    }
    return out;
}

/** First sentence of a tooltip, clipped, for the one-line inline hint under a row. */
export function shortHint(text, max = 64) {
    const t = String(text || "").replace(/\s+/g, " ").trim();
    if (!t) return "";
    const m = t.match(/^(.+?[.!?])(\s|$)/);
    const s = m ? m[1] : t;
    return s.length <= max ? s : s.slice(0, max - 1).replace(/\s+\S*$/, "") + "…";
}

// ── auto rows from the node definition ─────────────────────────────────────────────────────────────────────────────
const WIDGET_TYPES = new Set(["INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"]);

function specOptions(spec) {
    return Array.isArray(spec) && spec[1] && typeof spec[1] === "object" ? spec[1] : {};
}

/** True when an input spec makes a widget (not a socket-only type, not forceInput, not hidden). */
export function isWidgetSpec(spec) {
    if (!Array.isArray(spec) || !spec.length) return false;
    const t = spec[0];
    const o = specOptions(spec);
    if (o.forceInput || o.c2c_hidden === true) return false;
    if (Array.isArray(t)) return true;
    return typeof t === "string" && WIDGET_TYPES.has(t.toUpperCase()) && !(t.toUpperCase() === "STRING" && o.multiline);
}

/**
 * Card rows for a node, straight from its definition (input_order when present): one row per widget input except
 * `exclude`. A row listed in `more` (or carrying core's `advanced` flag) goes under the "More" fold. `units` maps a
 * name to a suffix (else unitFor), `when` maps a name to a predicate, `hints` names rows that show their tooltip's
 * first sentence under the control.
 */
export function autoRows(nodeData, { exclude = [], more = [], units = {}, when = {}, labels = {}, hints = [],
    only = null, moreLabel = "More" } = {}) {
    const input = nodeData?.input || {};
    const order = nodeData?.input_order || {};
    const skip = new Set(exclude);
    const fold = new Set(more);
    const main = [], extra = [];
    for (const bucket of ["required", "optional"]) {
        const dict = input[bucket] || {};
        const names = order[bucket] || Object.keys(dict);
        for (const name of names) {
            const spec = dict[name];
            if (skip.has(name) || !isWidgetSpec(spec)) continue;
            if (only && !only.includes(name)) continue;
            const o = specOptions(spec);
            const row = { widget: name, label: labels[name] ?? prettyLabel(name) };
            const unit = units[name] ?? unitFor(name);
            if (unit) row.unit = unit;
            if (typeof when[name] === "function") row.when = when[name];
            if (hints.includes(name)) row.hint = true;
            (fold.has(name) || o.advanced === true ? extra : main).push(row);
        }
    }
    if (only) {
        const pos = new Map(only.map((n, i) => [n, i]));
        main.sort((a, b) => pos.get(a.widget) - pos.get(b.widget));
    }
    if (!extra.length) return main;
    return [...main, { group: "more", label: moreLabel }, ...extra.map((r) => ({ ...r, group: "more" }))];
}

/** Rows as the card keeps them: every control after a header carries `inGroup` (explicit `group` wins). */
export function normaliseRows(rows) {
    let current = null;
    return (rows || []).map((r) => {
        if (isHeader(r)) { current = r.group; return { ...r }; }
        if (isSection(r)) { current = r.inGroup ?? null; return { ...r, inGroup: r.group ?? null }; }
        const g = r.group !== undefined ? r.group : current;
        return { ...r, inGroup: g ?? null };
    });
}

// ── help card ──────────────────────────────────────────────────────────────────────────────────────────────────────
export const BADGE_R = 7;
export const BADGE_MARGIN = 16;          // badge centre this far left of the node's right edge
export const MIN_WIDTH_FOR_BADGE = 140;

export function badgeCenter(nodeWidth, titleHeight = 30) {
    return [nodeWidth - BADGE_MARGIN, -titleHeight / 2];
}
export function showBadge(nodeWidth, collapsed) {
    return !collapsed && Number(nodeWidth) >= MIN_WIDTH_FOR_BADGE;
}
/** A generous hit zone (20 x 22) around the drawn 14 px glyph. */
export function hitsBadge(pos, nodeWidth, titleHeight = 30) {
    if (!pos) return false;
    const [cx, cy] = badgeCenter(nodeWidth, titleHeight);
    return pos[0] >= cx - 10 && pos[0] <= cx + 10 && pos[1] >= cy - 11 && pos[1] <= cy + 11;
}

/** Collapse whitespace inside a paragraph, keep paragraph breaks and "- " list lines. */
export function tidyParagraphs(text) {
    const src = String(text || "").replace(/\r\n?/g, "\n").trim();
    if (!src) return [];
    const out = [];
    for (const block of src.split(/\n\s*\n/)) {
        const lines = block.split("\n").map((l) => l.trim()).filter(Boolean);
        let buf = [];
        const flush = () => { if (buf.length) out.push(buf.join(" ").replace(/\s+/g, " ")); buf = []; };
        for (const l of lines) {
            if (/^[-*•]\s+/.test(l)) { flush(); out.push("• " + l.replace(/^[-*•]\s+/, "")); }
            else buf.push(l);
        }
        flush();
    }
    // internal notes are for developers, not the help card
    return out.filter((p) => !/^(#\s*)?(PORTED FROM|License:|SPDX|L\d+\.\d+\b)/i.test(p));
}

function fmtNum(v) {
    if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
    if (Math.abs(v) >= 1e6) return v.toExponential(0).replace("+", "");
    return String(Number(v.toFixed(6)));
}

/** "0 – 1 · default 0.5", "one of 4 · default linear", "on/off · default off", "" for a socket. */
export function inputMeta(spec) {
    if (!Array.isArray(spec)) return "";
    const t = spec[0];
    const o = specOptions(spec);
    const parts = [];
    if (Array.isArray(t) || t === "COMBO") {
        const n = Array.isArray(t) ? t.length : (o.options || []).length;
        if (n) parts.push(`one of ${n}`);
    } else if (t === "INT" || t === "FLOAT") {
        const lo = o.min, hi = o.max;
        const open = (v) => v === undefined || Math.abs(Number(v)) >= 1e8;
        if (!open(lo) && !open(hi)) parts.push(`${fmtNum(lo)} – ${fmtNum(hi)}`);
        else if (!open(lo)) parts.push(`≥ ${fmtNum(lo)}`);
    } else if (t === "BOOLEAN") parts.push("on / off");
    else if (typeof t === "string" && !WIDGET_TYPES.has(t.toUpperCase())) parts.push(t.toLowerCase());
    if ("default" in o && o.default !== "" && o.default !== null && !(typeof o.default === "object")) {
        const d = typeof o.default === "boolean" ? (o.default ? "on" : "off") : fmtNum(o.default);
        if (String(d).length <= 40) parts.push(`default ${d}`);
    }
    return parts.join(" · ");
}

/**
 * The help card's model, from the registered node definition only (DESCRIPTION, input tooltips, output tooltips):
 * { title, category, summary: [paragraph], sections: [{ heading, items: [{ term, label, detail, meta }] }] }.
 * Inputs split into "Connect" (sockets) and "Settings" (widgets, grouped by c2c_section when declared); hidden /
 * internal inputs are left out. Items without a tooltip still list their range so nothing is a blank line.
 */
export function buildHelp(nodeData) {
    const d = nodeData || {};
    const title = String(d.display_name || d.name || "Node");
    const summary = tidyParagraphs(d.description);
    const sockets = [], settings = new Map();
    const input = d.input || {};
    const order = d.input_order || {};
    for (const bucket of ["required", "optional"]) {
        const dict = input[bucket] || {};
        for (const name of order[bucket] || Object.keys(dict)) {
            const spec = dict[name];
            if (!Array.isArray(spec)) continue;
            const o = specOptions(spec);
            if (o.c2c_hidden === true || o.hidden === true) continue;
            if (/(^|_)(editor_id|session_id|_data|_json)$/.test(name) && /auto|internal|don't edit/i.test(String(o.tooltip || ""))) continue;
            const item = {
                term: name,
                label: prettyLabel(name),
                detail: String(o.tooltip || "").replace(/\s+/g, " ").trim(),
                meta: inputMeta(spec),
            };
            if (bucket === "optional" && !isWidgetSpec(spec)) item.meta = [item.meta, "optional"].filter(Boolean).join(" · ");
            if (isWidgetSpec(spec)) {
                const sec = o.c2c_section ? String(o.c2c_section) : (o.advanced ? "Advanced" : "Settings");
                if (!settings.has(sec)) settings.set(sec, []);
                settings.get(sec).push(item);
            } else sockets.push(item);
        }
    }
    const sections = [];
    if (sockets.length) sections.push({ heading: "Connect", items: sockets });
    const main = settings.get("Settings");
    if (main) sections.push({ heading: "Settings", items: main });
    for (const [h, items] of settings) if (h !== "Settings") sections.push({ heading: h, items });
    const names = d.output_name || d.output || [];
    const tips = d.output_tooltips || [];
    const outs = (Array.isArray(names) ? names : []).map((n, i) => ({
        term: String(n), label: String(n), detail: String(tips[i] || "").replace(/\s+/g, " ").trim(),
        meta: String((d.output || [])[i] || "").toLowerCase(),
    }));
    if (outs.length) sections.push({ heading: "Outputs", items: outs });
    return { title, category: String(d.category || ""), summary, sections };
}

/** Plain-text help (screen readers, copy, tests). */
export function helpText(model) {
    const lines = [model.title];
    for (const p of model.summary) lines.push("", p);
    for (const s of model.sections) {
        lines.push("", s.heading.toUpperCase());
        for (const it of s.items) {
            const head = [it.label, it.meta ? `(${it.meta})` : ""].filter(Boolean).join(" ");
            lines.push(it.detail ? `${head}: ${it.detail}` : head);
        }
    }
    return lines.join("\n");
}
