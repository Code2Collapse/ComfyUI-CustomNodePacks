/**
 * Pure, zero-DOM logic for Video Comparer U3.8 tools: Rub-through Erase/Restore brush + Save
 * (`POST /c2c/compare/erase_save`) and per-frame Align B (`POST /c2c/compare/align`).
 *
 * Contract: CLAUDE_TO_NEON.md 2026-12-29 17:15 IST (L9.589 U3.8).
 * Zero DOM / ComfyUI imports so plain Node tests run directly.
 *
 * License: Apache-2.0
 */

export const MAX_STROKES = 400;
export const MAX_POINTS_PER_STROKE = 600;
export const MAX_TOTAL_POINTS = 40000;
export const ALIGN_MODES = ["shift", "zoom + shift", "affine"];
export const SAVE_FORMATS = ["png8", "png16", "exr"];

const round1 = (n) => Math.round(n * 10) / 10;
const round2 = (n) => Math.round(n * 100) / 100;

/**
 * Brush profile matching the server's rub-through kernel:
 *   core  = d / 2 * (1 - s / 200)
 *   sigma = (s / 100) * d / 8
 *   hard  = sigma < 0.25
 */
export function brushProfile(d, s) {
    const diam = Math.max(1, Number.isFinite(Number(d)) ? Number(d) : 1);
    const soft = Math.max(0, Math.min(100, Number.isFinite(Number(s)) ? Number(s) : 0));
    const radius = diam / 2;
    const core = radius * (1 - soft / 200);
    const sigma = (soft / 100) * (diam / 8);
    const hard = sigma < 0.25;
    return { d: diam, s: soft, radius, core, sigma, hard };
}

/** Map unit canvas coordinates (u, v) in [0, 1] to pixel coordinates of A. */
export function canvasToImagePoint(u, v, imgW, imgH) {
    const cu = Math.max(0, Math.min(1, Number(u) || 0));
    const cv = Math.max(0, Math.min(1, Number(v) || 0));
    const w = Math.max(1, Number(imgW) || 1);
    const h = Math.max(1, Number(imgH) || 1);
    return [round1(cu * w), round1(cv * h)];
}

/** Number of (x, y) points in one stroke. */
export function strokePointCount(stroke) {
    return Array.isArray(stroke?.p) ? Math.floor(stroke.p.length / 2) : 0;
}

/** Total (x, y) points across all strokes. */
export function totalPointCount(strokes) {
    if (!Array.isArray(strokes)) return 0;
    let total = 0;
    for (const st of strokes) total += strokePointCount(st);
    return total;
}

/**
 * Start a new stroke while enforcing MAX_STROKES (400) and MAX_TOTAL_POINTS (40000).
 * Stroke wire format: `{ o: 1 (rub) | 0 (restore), d: px of A, s: 0..100, p: [x, y, ...] }`.
 */
export function startStroke(strokes, { o = 1, d = 40, s = 35, x = 0, y = 0 } = {}) {
    const list = Array.isArray(strokes) ? strokes : [];
    if (list.length >= MAX_STROKES) {
        return { ok: false, reason: `Stroke limit reached (${MAX_STROKES} max). Save or clear before adding more.` };
    }
    if (totalPointCount(list) >= MAX_TOTAL_POINTS) {
        return { ok: false, reason: `Point limit reached (${MAX_TOTAL_POINTS} max). Save or clear before adding more.` };
    }
    const prof = brushProfile(d, s);
    return {
        ok: true,
        stroke: {
            o: o ? 1 : 0,
            d: round1(prof.d),
            s: round1(prof.s),
            p: [round1(Number(x) || 0), round1(Number(y) || 0)],
        },
    };
}

/**
 * Append (x, y) to an active stroke, skipping micro-moves below `minDist` and enforcing
 * MAX_POINTS_PER_STROKE (600) and MAX_TOTAL_POINTS (40000).
 */
export function appendStrokePoint(strokes, stroke, x, y, minDist = 1.0) {
    if (!stroke || !Array.isArray(stroke.p)) return { added: false, capped: false };
    const nx = round1(Number(x) || 0);
    const ny = round1(Number(y) || 0);
    const len = stroke.p.length;
    if (len >= 2) {
        const dx = nx - stroke.p[len - 2];
        const dy = ny - stroke.p[len - 1];
        if (Math.hypot(dx, dy) < Math.max(0, Number(minDist) || 0)) {
            return { added: false, capped: false };
        }
    }
    if (strokePointCount(stroke) >= MAX_POINTS_PER_STROKE) {
        return {
            added: false,
            capped: true,
            reason: `Single-stroke point limit reached (${MAX_POINTS_PER_STROKE}). Release to start a new stroke.`,
        };
    }
    if (totalPointCount(strokes) >= MAX_TOTAL_POINTS) {
        return {
            added: false,
            capped: true,
            reason: `Total point limit reached (${MAX_TOTAL_POINTS} max). Save or clear before painting more.`,
        };
    }
    stroke.p.push(nx, ny);
    return { added: true, capped: false };
}

/**
 * Resolve which pair token & frame to send on `currentFrame`:
 * An aligned pair returned by `/c2c/compare/align` holds ONE frame, so it is used ONLY when
 * `currentFrame === alignOverride.frame`; otherwise we fall back to the run's pair.
 */
export function resolveActivePair(runPair, alignOverride, currentFrame) {
    const f = Math.max(0, Number(currentFrame) | 0);
    if (alignOverride && alignOverride.pair && Number(alignOverride.frame) === f) {
        return { pair: String(alignOverride.pair), frame: Number(alignOverride.frame), isAligned: true };
    }
    return { pair: runPair ? String(runPair) : null, frame: f, isAligned: false };
}

/** Build validated request body for `POST /c2c/compare/erase_save`. */
export function buildEraseSavePayload({
    pair,
    frame = 0,
    top = "A",
    strokes = [],
    format = "png8",
    layers = false,
    name = "",
} = {}) {
    if (!pair) throw new Error("No active pair — run the comparer with wired image_a and image_b first.");
    const topNorm = top === "B" ? "B" : "A";
    const fmt = SAVE_FORMATS.includes(format) ? format : "png8";
    const list = Array.isArray(strokes) ? strokes : [];
    if (list.length > MAX_STROKES) throw new Error(`Too many strokes (${list.length} > ${MAX_STROKES}).`);
    let totalPts = 0;
    const cleaned = [];
    for (const st of list) {
        const pts = strokePointCount(st);
        if (pts === 0) continue;
        if (pts > MAX_POINTS_PER_STROKE) throw new Error(`Stroke exceeds ${MAX_POINTS_PER_STROKE} points (${pts}).`);
        totalPts += pts;
        if (totalPts > MAX_TOTAL_POINTS) throw new Error(`Total points exceed ${MAX_TOTAL_POINTS} (${totalPts}).`);
        cleaned.push({
            o: st.o ? 1 : 0,
            d: Number(st.d),
            s: Math.max(0, Math.min(100, Number(st.s) || 0)),
            p: st.p.slice(0, pts * 2).map((v) => Number(v)),
        });
    }
    return {
        pair: String(pair),
        frame: Math.max(0, Number(frame) | 0),
        top: topNorm,
        strokes: cleaned,
        format: fmt,
        layers: Boolean(layers),
        name: String(name ?? ""),
    };
}

/** Build validated request body for `POST /c2c/compare/align`. */
export function buildAlignPayload({ pair, mode = "shift", frame = 0 } = {}) {
    if (!pair) throw new Error("No active pair — run the comparer with wired image_a and image_b first.");
    const m = ALIGN_MODES.includes(mode) ? mode : "shift";
    return {
        pair: String(pair),
        mode: m,
        frame: Math.max(0, Number(frame) | 0),
    };
}

/** Format `/c2c/compare/align` response into compact status text + tooltip. */
export function formatAlignMeasure(res) {
    if (!res || typeof res !== "object") return { summary: "", badge: "", warn: false, tooltip: "" };
    const m = res.measure && typeof res.measure === "object" ? res.measure : null;
    const msg = typeof res.message === "string" ? res.message.trim() : "";
    const warn = res.aligned === false || m?.reliable === false;
    const bits = [];
    if (m) {
        if (Number.isFinite(Number(m.dx)) || Number.isFinite(Number(m.dy))) {
            const dx = round2(Number(m.dx) || 0);
            const dy = round2(Number(m.dy) || 0);
            bits.push(`dx ${dx >= 0 ? "+" : ""}${dx} dy ${dy >= 0 ? "+" : ""}${dy} px`);
        }
        if (Number.isFinite(Number(m.scale)) && Math.abs(Number(m.scale) - 1) > 1e-4) {
            bits.push(`${Number(m.scale).toFixed(4)}×`);
        }
        if (Number.isFinite(Number(m.rot_deg)) && Math.abs(Number(m.rot_deg)) > 1e-3) {
            bits.push(`${round2(Number(m.rot_deg))}°`);
        }
        if (Number.isFinite(Number(m.worst_corner_px))) {
            bits.push(`worst ${round2(Number(m.worst_corner_px))}px`);
        }
        if (Number.isFinite(Number(m.match))) {
            bits.push(`match ${round2(Number(m.match))}`);
        }
        if (m.reliable === false) bits.push("low confidence");
    }
    const metricStr = bits.join(" · ");
    const summary = [msg, metricStr].filter(Boolean).join(msg && metricStr ? " — " : "");
    const badge = res.aligned ? `Aligned f${Number(res.frame ?? 0)}` : "Not aligned";
    const tooltip = [badge, msg, metricStr].filter(Boolean).join("\n");
    return { summary: summary || badge, badge, warn, tooltip };
}

/** Format `/c2c/compare/erase_save` response into readable text + `/view` links. */
export function formatSavedFiles(res, apiUrlFn = null) {
    if (!res || typeof res !== "object") return { text: "", links: [] };
    const files = Array.isArray(res.files) ? res.files : [];
    const links = [];
    for (const f of files) {
        if (!f?.filename) continue;
        const q = new URLSearchParams({
            filename: String(f.filename),
            subfolder: String(f.subfolder || ""),
            type: String(f.type || "output"),
        });
        const rel = `/view?${q.toString()}`;
        links.push({
            filename: String(f.filename),
            url: typeof apiUrlFn === "function" ? apiUrlFn(rel) : rel,
        });
    }
    const dim = (res.width && res.height) ? ` (${res.width}×${res.height})` : "";
    const text = links.length
        ? `Saved ${links.length} file${links.length === 1 ? "" : "s"}${dim}:`
        : `Saved${dim}`;
    return { text, links };
}

/** Extract server error verbatim (`{ error: text }`) for 400 / 410 / 413 responses. */
export function extractErrorMessage(status, body) {
    if (body && typeof body === "object" && typeof body.error === "string" && body.error.trim()) {
        return body.error;
    }
    if (typeof body === "string" && body.trim()) return body.trim();
    return `HTTP ${status}`;
}
