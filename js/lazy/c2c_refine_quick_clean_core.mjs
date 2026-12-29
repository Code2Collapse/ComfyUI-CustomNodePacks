/**
 * Pure, zero-DOM logic for Mask Refiner's Quick clean UI (L9.589 U1.8).
 *
 * Mirrors nodes/mask_matting/_quick_clean.py (`resolve`, `parse_keep`, `CLEAN_PRESETS`) without
 * hardcoding any preset table or defaults: everything is read from the node definition's
 * `options.c2c_presets` and input defaults. Zero DOM or ComfyUI imports so Node tests run directly.
 *
 * License: Apache-2.0
 */

const SHORT_LABELS = {
    speck_size_pct: "Speck size",
    keep_largest: "Keep largest",
    fill_holes_pct: "Fill holes",
    close_gaps_px: "Close gaps",
    expand_px: "Expand",
    smooth_px: "Smooth",
    grow_frames: "Grow",
    smooth_frames: "Smooth time",
    black_point: "Black pt",
    white_point: "White pt",
    feather_sigma: "Feather",
};

/** Short display label for a Quick clean knob. */
export function shortKnobLabel(name) {
    const k = String(name || "");
    if (Object.prototype.hasOwnProperty.call(SHORT_LABELS, k)) return SHORT_LABELS[k];
    const s = k.replace(/_+/g, " ").trim();
    return s ? s[0].toUpperCase() + s.slice(1) : k;
}

/** Unit suffix for a Quick clean knob display. */
export function knobUnit(name) {
    const k = String(name || "").toLowerCase();
    if (k.endsWith("_pct")) return "%";
    if (k.endsWith("_px") || k === "feather_sigma") return "px";
    if (k.endsWith("_frames")) return "f";
    return "";
}

/**
 * Extract preset names, `options.c2c_presets`, defaults, labels, units, and watched knobs
 * directly from MaskRefineMEC's nodeData (reading BOTH required and optional inputs so
 * cross-section knobs such as `feather_sigma` get their true defaults).
 */
export function extractCleanSpec(nodeData) {
    const req = nodeData?.input?.required || {};
    const opt = nodeData?.input?.optional || {};
    const presetSpec = opt.clean_preset ?? req.clean_preset;
    if (!Array.isArray(presetSpec)) return null;
    const presetOpts = presetSpec[1] && typeof presetSpec[1] === "object" ? presetSpec[1] : null;
    const rawPresets = presetOpts?.c2c_presets;
    if (!rawPresets || typeof rawPresets !== "object") return null;

    const presets = {};
    for (const [name, mapping] of Object.entries(rawPresets)) {
        presets[String(name)] = mapping && typeof mapping === "object" ? { ...mapping } : {};
    }
    const presetNames = Array.isArray(presetSpec[0]) && presetSpec[0].length
        ? presetSpec[0].map(String)
        : Object.keys(presets);

    const defaults = {};
    const units = {};
    const labels = {};
    const watched = new Set(["clean_preset", "clean_keep"]);

    const readSpecDefault = (spec) => {
        if (!Array.isArray(spec)) return undefined;
        const o = spec[1] && typeof spec[1] === "object" ? spec[1] : null;
        if (o && Object.prototype.hasOwnProperty.call(o, "default")) return o.default;
        if (Array.isArray(spec[0]) && spec[0].length) return spec[0][0];
        return undefined;
    };

    const allInputs = { ...req, ...opt };
    for (const mapping of Object.values(presets)) {
        for (const knob of Object.keys(mapping)) watched.add(knob);
    }
    for (const knob of watched) {
        if (knob === "clean_preset" || knob === "clean_keep") continue;
        defaults[knob] = readSpecDefault(allInputs[knob]);
        units[knob] = knobUnit(knob);
        labels[knob] = shortKnobLabel(knob);
    }

    return {
        presetNames,
        presets,
        defaults,
        units,
        labels,
        watchedKnobs: [...watched],
    };
}

/** Parse comma-separated `clean_keep` string into trimmed, deduplicated knob names (preserving order). */
export function parseKeepList(text) {
    const out = [];
    const seen = new Set();
    for (const part of String(text ?? "").split(",")) {
        const name = part.trim();
        if (!name || seen.has(name)) continue;
        seen.add(name);
        out.push(name);
    }
    return out;
}

/** Toggle `knob` in a comma-separated `clean_keep` string. */
export function toggleKeepKnob(text, knob) {
    const k = String(knob || "").trim();
    const list = parseKeepList(text);
    if (!k) return list.join(", ");
    const idx = list.indexOf(k);
    if (idx >= 0) list.splice(idx, 1);
    else list.push(k);
    return list.join(", ");
}

/** True when `value` equals `defaultValue` (1e-9 tolerance for finite numbers, matching Python/layout). */
export function isAtDefault(value, defaultValue) {
    if (typeof defaultValue === "number" && Number.isFinite(defaultValue)) {
        const n = Number(value);
        return Number.isFinite(n) && Math.abs(n - defaultValue) < 1e-9;
    }
    return value === defaultValue;
}

/** Compact formatted knob value with optional unit suffix (e.g. `0.05%`, `-1px`, `1.5px`, `2f`). */
export function formatKnobValue(value, unit = "") {
    if (typeof value === "number" && Number.isFinite(value)) {
        const rounded = Number(value.toFixed(4));
        const clean = rounded === 0 ? 0 : rounded;
        return `${clean}${unit}`;
    }
    return `${String(value ?? "")}${unit}`;
}

/**
 * Compute ghost preview entries for `presetName` without mutating any widget.
 * Status mirrors `_quick_clean.resolve()`:
 *   - "kept"     : knob is listed in `clean_keep` (preset will leave it alone)
 *   - "override" : knob was edited away from its default by the user (user value wins)
 *   - "ghost"    : knob is at default and not in `clean_keep` (preset supplies `ghostValue`)
 */
export function computeGhostEntries(presetName, spec, widgetValues = {}, keepText = "") {
    const mapping = spec?.presets?.[String(presetName ?? "off")];
    if (!mapping || typeof mapping !== "object") return [];
    const entries = Object.entries(mapping);
    if (!entries.length) return [];

    const keepSet = new Set(parseKeepList(keepText));
    return entries.map(([knob, ghostValue]) => {
        const defaultValue = spec.defaults?.[knob];
        const hasVal = widgetValues && Object.prototype.hasOwnProperty.call(widgetValues, knob);
        const currentValue = hasVal ? widgetValues[knob] : defaultValue;
        const unit = spec.units?.[knob] ?? knobUnit(knob);
        const label = spec.labels?.[knob] ?? shortKnobLabel(knob);
        const kept = keepSet.has(knob);
        const atDefault = defaultValue === undefined ? true : isAtDefault(currentValue, defaultValue);
        const status = kept ? "kept" : (!atDefault ? "override" : "ghost");
        return {
            knob,
            label,
            unit,
            ghostValue,
            ghostText: formatKnobValue(ghostValue, unit),
            currentValue,
            currentText: formatKnobValue(currentValue, unit),
            defaultValue,
            kept,
            atDefault,
            status,
        };
    });
}

function formatCompactCount(n) {
    const v = Math.round(Number(n) || 0);
    if (Math.abs(v) >= 10000) return `${(v / 1000).toFixed(1)}k`;
    return String(v);
}

/**
 * Format `ui.c2c_refine_clean[0]` into compact badge pills + visible notes + full tooltip.
 * Returns `null` when no clean report is present.
 */
export function formatCleanBadge(report) {
    if (!report || typeof report !== "object") return null;

    const preset = typeof report.preset === "string" && report.preset ? report.preset : "off";
    const applied = report.applied && typeof report.applied === "object" ? report.applied : {};
    const fromPreset = Array.isArray(report.from_preset) ? report.from_preset.map(String) : [];
    const kept = Array.isArray(report.kept) ? report.kept.map(String) : [];
    const notes = Array.isArray(report.notes)
        ? report.notes.map((n) => String(n ?? "").trim()).filter(Boolean)
        : [];

    const pills = [];
    const tipLines = [];
    tipLines.push(`Quick clean: ${preset}`);

    const hasSpecks = Array.isArray(report.specks_removed);
    if (hasSpecks) {
        const arr = report.specks_removed.map((x) => Number(x) || 0);
        const total = arr.reduce((a, b) => a + b, 0);
        const frames = arr.length;
        const noun = Math.abs(total) === 1 ? "speck" : "specks";
        const text = frames > 1 ? `${total} ${noun} · ${frames}f` : `${total} ${noun}`;
        const title = frames > 1
            ? `Specks removed: ${total} total across ${frames} frames (${arr.join(", ")})`
            : `Specks removed: ${total}`;
        pills.push({ kind: "specks", text, title });
        tipLines.push(title);
    }

    const hasHoles = Array.isArray(report.hole_pixels_filled);
    if (hasHoles) {
        const arr = report.hole_pixels_filled.map((x) => Number(x) || 0);
        const total = arr.reduce((a, b) => a + b, 0);
        const frames = arr.length;
        const compact = formatCompactCount(total);
        const text = frames > 1 ? `${compact} hole px · ${frames}f` : `${compact} hole px`;
        const title = frames > 1
            ? `Hole pixels filled: ${total} total across ${frames} frames (${arr.join(", ")})`
            : `Hole pixels filled: ${total}`;
        pills.push({ kind: "holes", text, title });
        tipLines.push(title);
    }

    const appliedKeys = Object.keys(applied);
    if (!hasSpecks && !hasHoles) {
        let summary = preset !== "off" ? preset : "";
        if (!summary && appliedKeys.length) {
            summary = appliedKeys.slice(0, 3)
                .map((k) => `${shortKnobLabel(k)} ${formatKnobValue(applied[k], knobUnit(k))}`)
                .join(", ");
            if (appliedKeys.length > 3) summary += ` +${appliedKeys.length - 3}`;
        }
        if (summary) {
            pills.push({ kind: "applied", text: summary, title: `Quick clean applied: ${summary}` });
        }
    }

    if (appliedKeys.length) {
        tipLines.push(`Applied: ${appliedKeys.map((k) => `${k}=${formatKnobValue(applied[k], knobUnit(k))}`).join(", ")}`);
    }
    if (fromPreset.length) tipLines.push(`From preset: ${fromPreset.join(", ")}`);
    if (kept.length) tipLines.push(`Kept at default: ${kept.join(", ")}`);

    if (notes.length) {
        const text = notes.length === 1 ? "1 note" : `${notes.length} notes`;
        pills.push({ kind: "note", text, title: notes.join("\n") });
        tipLines.push(...notes.map((n) => `Note: ${n}`));
    }

    if (!pills.length && !notes.length) return null;
    return {
        preset,
        pills,
        notes,
        tooltip: tipLines.join("\n"),
    };
}

/** Decide which parts of the Quick clean panel show for the current section / preset / badge state. */
export function shouldShowPanel({ sectionOpen = false, presetName = "off", hasBadge = false } = {}) {
    const activePreset = Boolean(presetName && presetName !== "off");
    const showChips = Boolean(sectionOpen || activePreset);
    const showGhosts = Boolean(activePreset);
    const showBadge = Boolean(hasBadge);
    const visible = Boolean(showChips || showGhosts || showBadge);
    return { visible, showChips, showGhosts, showBadge };
}

function countWrappedRows(widths, avail, gap) {
    if (!widths.length) return 0;
    let rows = 1;
    let x = 0;
    for (const w of widths) {
        if (x > 0 && x + w > avail) {
            rows += 1;
            x = 0;
        }
        x += w + gap;
    }
    return rows;
}

/**
 * Deterministic height estimate (px) for the Quick clean DOM panel at `width`, used before DOM
 * layout and as a safe clamp window around live `getBoundingClientRect` measurements.
 */
export function estimatePanelHeight({
    width = 300,
    presetNames = [],
    ghosts = [],
    badge = null,
    showChips = false,
    showGhosts = false,
    showBadge = false,
} = {}) {
    const avail = Math.max(120, Number(width || 300) - 28);
    const gap = 4;
    let h = 12; // top + bottom padding + border
    let blocks = 0;

    if (showChips && presetNames.length) {
        const chipWidths = [74, ...presetNames.map((n) => Math.ceil(String(n).length * 6.4) + 18)];
        const rows = countWrappedRows(chipWidths, avail, gap);
        h += rows * 22 + Math.max(0, rows - 1) * gap;
        blocks += 1;
    }

    if (showGhosts && ghosts.length) {
        const ghostWidths = ghosts.map((g) => {
            const valPart = g.status === "override"
                ? `${g.label} ${g.currentText} (${g.ghostText})`
                : `${g.label} ~${g.ghostText}`;
            return Math.ceil(valPart.length * 6.2) + 58; // text + keep button + padding
        });
        const rows = countWrappedRows(ghostWidths, avail, gap);
        h += rows * 24 + Math.max(0, rows - 1) * gap;
        blocks += 1;
    }

    if (showBadge && badge) {
        const pillWidths = (badge.pills || []).map((p) => Math.ceil(String(p.text || "").length * 6.2) + 18);
        const rows = Math.max(1, countWrappedRows(pillWidths, avail, gap));
        h += rows * 21 + Math.max(0, rows - 1) * gap;
        if (badge.notes?.length) {
            const charsPerLine = Math.max(24, Math.floor(avail / 6.1));
            let noteLines = 0;
            for (const n of badge.notes) noteLines += Math.max(1, Math.ceil(String(n).length / charsPerLine));
            h += 4 + Math.min(noteLines, 4) * 14;
        }
        blocks += 1;
    }

    if (blocks === 0) return 0;
    h += Math.max(0, blocks - 1) * 6;
    return Math.ceil(h);
}
