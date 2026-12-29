/**
 * Pure, zero-DOM logic for Film Grain (MEC) UI (L9.589 U2.8).
 *
 * Reads look presets dynamically from `nodeData.input.optional.stock[1].c2c_presets` (never
 * hardcodes FILM_STOCKS or STOCK_CUSTOM), computes greyed look display values without mutating
 * any widget, builds `/view` URLs, and formats `ui.c2c_grain[0]` readouts.
 *
 * License: Apache-2.0
 */

export const GRAIN_LOOK_KNOBS = ["amount", "size", "roughness", "color"];

const KNOB_LABELS = {
    amount: "Amount",
    size: "Size",
    roughness: "Roughness",
    color: "Color",
};

/** Compact finite number formatting (drops trailing zeros and -0). */
export function formatGrainNum(v, decimals = 2) {
    const n = Number(v);
    if (!Number.isFinite(n)) return String(v ?? "");
    const r = Number(n.toFixed(decimals));
    return String(r === 0 ? 0 : r);
}

/**
 * Extract stock names, default custom label, `options.c2c_presets` map, and defaults directly
 * from `FilmGrainMEC`'s nodeData (zero hardcoded preset tables).
 */
export function extractGrainSpec(nodeData) {
    const req = nodeData?.input?.required || {};
    const opt = nodeData?.input?.optional || {};
    const stockSpec = opt.stock ?? req.stock;
    if (!Array.isArray(stockSpec)) return null;
    const stockOpts = stockSpec[1] && typeof stockSpec[1] === "object" ? stockSpec[1] : null;
    const rawPresets = stockOpts?.c2c_presets;
    if (!rawPresets || typeof rawPresets !== "object") return null;

    const presets = {};
    for (const [name, mapping] of Object.entries(rawPresets)) {
        if (mapping && typeof mapping === "object") presets[String(name)] = { ...mapping };
    }
    const stockNames = Array.isArray(stockSpec[0]) && stockSpec[0].length
        ? stockSpec[0].map(String)
        : Object.keys(presets);
    const customStock = String(stockOpts?.default ?? stockNames[0] ?? "custom (as before)");

    const readDefault = (spec) => {
        if (!Array.isArray(spec)) return undefined;
        const o = spec[1] && typeof spec[1] === "object" ? spec[1] : null;
        if (o && Object.prototype.hasOwnProperty.call(o, "default")) return o.default;
        if (Array.isArray(spec[0]) && spec[0].length) return spec[0][0];
        return undefined;
    };

    const allInputs = { ...req, ...opt };
    const defaults = {};
    for (const k of [...GRAIN_LOOK_KNOBS, "stock_strength"]) {
        defaults[k] = readDefault(allInputs[k]);
    }

    return {
        stockNames,
        customStock,
        presets,
        defaults,
        labels: KNOB_LABELS,
    };
}

/**
 * Resolve active stock look values for greyed in-place display without touching widgets.
 * Returns `null` when `stockName` is custom / not in `spec.presets`.
 */
export function resolveStockLook(stockName, stockStrength, spec) {
    const name = String(stockName ?? "");
    const look = spec?.presets?.[name];
    if (!look || typeof look !== "object") return null;

    const rawStrength = Number(stockStrength);
    const strength = Math.max(0, Number.isFinite(rawStrength) ? rawStrength : 1.0);
    const base = {
        amount: Number(look.amount ?? 0),
        size: Number(look.size ?? 0),
        roughness: Number(look.roughness ?? 0),
        color: Number(look.color ?? 0),
    };
    const effectiveAmount = Number((base.amount * strength).toFixed(2));
    const values = {
        amount: effectiveAmount === 0 ? 0 : effectiveAmount,
        size: base.size,
        roughness: base.roughness,
        color: base.color,
    };
    const scaled = Math.abs(strength - 1.0) > 1e-6;
    const display = {
        amount: scaled
            ? `${formatGrainNum(values.amount)} (${formatGrainNum(base.amount)} × ${formatGrainNum(strength)})`
            : formatGrainNum(base.amount),
        size: formatGrainNum(base.size),
        roughness: formatGrainNum(base.roughness),
        color: formatGrainNum(base.color),
    };
    return { stock: name, strength, base, values, display };
}

/** Build `/view?...` URL from a `{ filename, subfolder, type }` preview descriptor. */
export function buildViewUrl(fileSpec, apiUrlFn = null) {
    if (!fileSpec || typeof fileSpec !== "object" || !fileSpec.filename) return null;
    const q = new URLSearchParams({
        filename: String(fileSpec.filename),
        subfolder: String(fileSpec.subfolder || ""),
        type: String(fileSpec.type || "temp"),
    });
    const rel = `/view?${q.toString()}`;
    return typeof apiUrlFn === "function" ? apiUrlFn(rel) : rel;
}

/**
 * Format `ui.c2c_grain[0]` into compact readout summary, tags, auto-mode note, and tooltip.
 * Returns `null` when no preview card is present.
 */
export function formatGrainReadout(card) {
    if (!card || typeof card !== "object") return null;
    const v = card.values && typeof card.values === "object" ? card.values : {};
    const frame = Number.isFinite(Number(card.frame)) ? Number(card.frame) : 0;
    const stock = typeof card.stock === "string" ? card.stock : "";
    const auto = card.auto && typeof card.auto === "object" ? card.auto : null;

    const parts = [];
    if (v.amount !== undefined) parts.push(`Amt ${formatGrainNum(v.amount, 1)}`);
    if (v.size !== undefined) parts.push(`Size ${formatGrainNum(v.size, 1)}`);
    if (v.roughness !== undefined) parts.push(`Rough ${formatGrainNum(v.roughness, 1)}`);
    if (v.color !== undefined) parts.push(`Color ${formatGrainNum(v.color, 1)}`);
    const summary = parts.join(" · ");

    const tags = [`f${frame}`];
    if (stock && !stock.toLowerCase().startsWith("custom")) tags.push(stock);
    if (v.response && v.response !== "default") tags.push(`${v.response} tone`);
    if (typeof v.grain_space === "string" && v.grain_space.toLowerCase().startsWith("log")) tags.push("Log (HDR)");
    if (typeof v.seed_mode === "string" && v.seed_mode.toLowerCase().startsWith("per frame")) tags.push("Split-safe");

    let autoNote = null;
    let autoWarn = false;
    if (auto) {
        if (auto.found === false) {
            autoWarn = true;
            autoNote = "No extra grain found in grain_from (nothing added)";
        } else if (auto.base_color !== undefined) {
            autoNote = `Matched: base amt ${formatGrainNum(auto.base_amount, 1)} · size ${formatGrainNum(auto.base_size, 1)} · color ${formatGrainNum(auto.base_color, 1)}`;
        } else if (auto.base_amount !== undefined) {
            const noiseTxt = auto.noise !== undefined ? ` · noise ${formatGrainNum(auto.noise, 4)}` : "";
            autoNote = `Auto fit: base amt ${formatGrainNum(auto.base_amount, 1)} · size ${formatGrainNum(auto.base_size, 1)}${noiseTxt}`;
        }
    }

    const tip = [
        `Frame ${frame}${stock ? ` · ${stock}` : ""}`,
        summary,
        v.seed_mode ? `Seed mode: ${v.seed_mode}` : "",
        v.grain_space ? `Space: ${v.grain_space}` : "",
        v.response && v.response !== "default" ? `Tone response: ${v.response}` : "",
        autoNote || "",
    ].filter(Boolean).join("\n");

    return { summary, tags, autoNote, autoWarn, tooltip: tip };
}

/** Decide whether the standalone DOM widget (`c2c_film_grain_ui`) needs to show. */
export function shouldShowGrainPanel({ hasPreview = false, hasStockLook = false, hasCard = true } = {}) {
    const showPreview = Boolean(hasPreview);
    const showLookBar = Boolean(hasStockLook && !hasCard);
    const visible = Boolean(showPreview || showLookBar);
    return { visible, showPreview, showLookBar };
}

/** Deterministic height estimate (px) for `c2c_film_grain_ui`. */
export function computePreviewHeight({
    width = 300,
    aspectRatio = 16 / 9,
    showPreview = false,
    showLookBar = false,
    hasAutoNote = false,
} = {}) {
    if (!showPreview && !showLookBar) return 0;
    let h = 10;
    if (showLookBar) h += 26;
    if (showPreview) {
        const safeAspect = Math.max(0.5, Math.min(3.0, Number(aspectRatio) || 16 / 9));
        const innerW = Math.max(220, Number(width || 300) - 20);
        const stageH = Math.max(150, Math.min(280, Math.round(innerW / safeAspect)));
        const toolbarH = 26;
        const readoutH = hasAutoNote ? 42 : 24;
        h += toolbarH + stageH + readoutH + 12;
        if (showLookBar) h += 6;
    }
    return Math.ceil(h);
}
