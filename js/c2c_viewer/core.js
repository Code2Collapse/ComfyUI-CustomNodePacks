/**
 * Pure logic of the C2C viewer (L7.114, owner A14): no DOM, no ComfyUI imports, so it runs under Node in the tests
 * (tests/test_viewer_core_js.py). The DOM component is viewer.js; the transport is transport.js.
 *
 * Coordinates are NORMALISED to the plate (0..1, origin top left), as the node's `picks` input stores them
 * (nodes/mask_matting/_picks.py reads the same schema). Masks are Uint8Array hit maps (1 = inside) at the proxy
 * size Detect wrote them in.
 *
 * License: Apache-2.0
 */

export const PICKS_VERSION = 1;
/** A detection at least this much inside the clicked object is a part of it, not another subject. */
export const PART_INSIDE = 0.8;
/** An added part may not take in this much (or more) of an excluded object. */
export const SWALLOW = 0.5;
/** Ctrl-click removes the nearest marker within this distance (share of the plate's long side). */
export const REMOVE_RADIUS = 0.035;
export const DEFAULT_PREVIEW_FRAMES = 17;

// ── masks and hit maps ──────────────────────────────────────────────────────────────────────────────────────────

// L9.394: maskFromRGBA / countOf / containment / hitTest moved to the shared c2c_ui library (same code); re-exported
// here so every importer of this module keeps working.
import { containment, countOf, hitTest, maskFromRGBA } from "../c2c_ui/overlay_core.js";
export { containment, countOf, hitTest, maskFromRGBA };

/** The point deepest inside a mask (largest chamfer distance to its edge), normalised; null for an empty mask.
 *  Excluded objects are sent to SAM as negative points: a point near their middle, never on their edge. */
export function interiorPoint(mask, w, h) {
    const BIG = 1e9;
    const d = new Float32Array(w * h);
    for (let i = 0; i < w * h; i += 1) d[i] = mask[i] ? BIG : 0;
    for (let y = 0; y < h; y += 1) {
        for (let x = 0; x < w; x += 1) {
            const i = y * w + x;
            if (!d[i]) continue;
            const up = y > 0 ? d[i - w] + 1 : 1, left = x > 0 ? d[i - 1] + 1 : 1;
            const ul = y > 0 && x > 0 ? d[i - w - 1] + 1.4142 : 1.4142;
            const ur = y > 0 && x < w - 1 ? d[i - w + 1] + 1.4142 : 1.4142;
            d[i] = Math.min(d[i], up, left, ul, ur);
        }
    }
    let best = -1, bi = -1;
    for (let y = h - 1; y >= 0; y -= 1) {
        for (let x = w - 1; x >= 0; x -= 1) {
            const i = y * w + x;
            if (!d[i]) continue;
            const down = y < h - 1 ? d[i + w] + 1 : 1, right = x < w - 1 ? d[i + 1] + 1 : 1;
            const dr = y < h - 1 && x < w - 1 ? d[i + w + 1] + 1.4142 : 1.4142;
            const dl = y < h - 1 && x > 0 ? d[i + w - 1] + 1.4142 : 1.4142;
            d[i] = Math.min(d[i], down, right, dr, dl);
            if (d[i] > best) { best = d[i]; bi = i; }
        }
    }
    if (bi < 0) return null;
    return { x: ((bi % w) + 0.5) / w, y: (Math.floor(bi / w) + 0.5) / h };
}

// ── the selection ───────────────────────────────────────────────────────────────────────────────────────────────
// sel = { frame, subject: {x, y, id?, box?, label?} | null, parts: [ids inside the subject], excluded: [{x, y, id,
//         box, label}], add: [{x, y, region?}], cut: [{x, y, region?}] }   (region = a hit map at proxy size)

export function emptySelection(frame = 0) {
    return { frame: frame | 0, subject: null, parts: [], excluded: [], add: [], cut: [] };
}

function objLabel(o) {
    return `${o.label || "object"} #${(o.id ?? 0) + 1}`;
}

function markerOf(o, x, y) {
    const m = { x, y, id: o?.id ?? null };
    if (o?.box) m.box = o.box.slice(0, 4);
    if (o?.label) m.label = o.label;
    return m;
}

/** Click (no modifier): the object under the point becomes the subject; every other detection is excluded, except
 *  those mostly inside the subject (they are parts of it). With no detection under the point the subject is the
 *  point alone (SAM decides its extent at run time). */
export function clickSubject(objects, x, y, frame) {
    const sel = emptySelection(frame);
    const hit = hitTest(objects, x, y);
    sel.subject = hit ? markerOf(hit, x, y) : { x, y, id: null };
    for (const o of objects || []) {
        if (hit && o.id === hit.id) continue;
        if (hit && containment(hit.mask, o.mask) >= PART_INSIDE) { sel.parts.push(o.id); continue; }
        const p = o.mask ? interiorPoint(o.mask, o.w, o.h) : null;
        if (p) sel.excluded.push(markerOf(o, p.x, p.y));
    }
    return { sel, message: hit ? `Subject: ${objLabel(hit)}. ${sel.excluded.length} other object(s) excluded.`
        : (objects?.length ? "Nothing was found at that point: the subject is the point itself. Click a tinted "
            + "object to use its outline." : "Subject point set.") };
}

/** True when `sel` has a v1 subject OR a positive v2 object with marks (so Alt-click cut / Shift-click add work on v2 saves). */
export function hasAnySubject(sel) {
    if (!sel) return false;
    if (sel.subject) return true;
    const hasM = (m) => !!m && ((m.points?.length || 0) + (m.boxes?.length || 0) + (m.strokes?.length || 0)) > 0;
    return (sel.objects || []).some((o) => o && o.polarity !== "neg"
        && (hasM(o) || Object.values(o.keyframes || {}).some(hasM)));
}

/** Shift-click: add a part. Refused (sel unchanged, ok false, reason in words) when it would take in an excluded
 *  object - the point lies on one, or the part's region covers SWALLOW of one. ``region`` is the part's hit map
 *  when one is known (from Detect); without it only the point test applies. */
export function addPart(sel, objects, x, y, region = null) {
    if (!hasAnySubject(sel)) return { ok: false, sel, reason: "Click the subject first (no modifier key), then Shift-click to add parts." };
    const hit = hitTest(objects, x, y);
    if (hit && ((sel.subject && hit.id === sel.subject.id) || (sel.parts || []).includes(hit.id)) && !region) {
        return { ok: false, sel, reason: "That point is already part of the subject." };
    }
    const exByObj = new Map((objects || []).filter((o) => (sel.excluded || []).some((e) => e.id === o.id)).map((o) => [o.id, o]));
    if (hit && exByObj.has(hit.id)) {
        return { ok: false, sel, reason: `That point is on ${objLabel(hit)}, another subject. Adding it would take that `
            + "object in. Click it without Shift to make it the subject, or Ctrl-click it to stop excluding it." };
    }
    if (region) {
        for (const o of exByObj.values()) {
            const share = containment(region, o.mask);
            if (share >= SWALLOW) {
                return { ok: false, sel, reason: `This part would take in ${Math.round(share * 100)}% of ${objLabel(o)}, `
                    + "another subject. Click closer to the part you want, or pick that object as the subject." };
            }
        }
    }
    const next = { ...sel, add: [...(sel.add || []), region ? { x, y, region } : { x, y }] };
    return { ok: true, sel: next, reason: "" };
}

/** Alt-click: cut a part (a negative point; its region and tight box, when known, are kept for preview and tracking). */
export function cutPart(sel, x, y, region = null, box = null) {
    if (!hasAnySubject(sel)) return { ok: false, sel, reason: "Click the subject first, then Alt-click to cut parts away." };
    const item = { x, y };
    if (region) item.region = region;
    if (Array.isArray(box) && box.length === 4) item.box = box.slice(0, 4);
    return { ok: true, sel: { ...sel, cut: [...(sel.cut || []), item] }, reason: "" };
}

/** Ctrl-click: remove the nearest marker (subject, added, cut, excluded) within REMOVE_RADIUS. ``aspect`` = plate
 *  width / height, so the distance is round on screen. */
export function removeNearest(sel, x, y, aspect = 1) {
    if (!sel) return { sel, removed: null };
    const sx = aspect >= 1 ? 1 : aspect, sy = aspect >= 1 ? 1 / aspect : 1;
    const dist = (m) => Math.hypot((m.x - x) * sx, (m.y - y) * sy);
    let best = null;
    const consider = (kind, i, m) => { const d = dist(m); if (d <= REMOVE_RADIUS && (!best || d < best.d)) best = { kind, i, d }; };
    if (sel.subject) consider("subject", 0, sel.subject);
    sel.add.forEach((m, i) => consider("add", i, m));
    sel.cut.forEach((m, i) => consider("cut", i, m));
    sel.excluded.forEach((m, i) => consider("excluded", i, m));
    if (!best) return { sel, removed: null };
    const next = { ...sel, add: [...sel.add], cut: [...sel.cut], excluded: [...sel.excluded], parts: [...sel.parts] };
    if (best.kind === "subject") { next.subject = null; next.parts = []; next.add = []; next.cut = []; }
    else next[best.kind].splice(best.i, 1);
    return { sel: next, removed: best.kind };
}

/** The preview of what will be matted on the pick frame: subject + its parts + added regions - cut regions,
 *  with any v2 paint / erase strokes, lassos and negative boxes on that frame baked in so Pick preview & hero_mask match 1:1. */
export function selectionMask(objects, sel, w, h) {
    const out = new Uint8Array(w * h);
    if (!sel) return out;
    const byId = new Map((objects || []).map((o) => [o.id, o]));
    const orIn = (m) => { if (m && m.length === out.length) for (let i = 0; i < out.length; i += 1) if (m[i]) out[i] = 1; };
    if (sel.subject) {
        orIn(byId.get(sel.subject.id)?.mask);
        for (const id of sel.parts || []) orIn(byId.get(id)?.mask);
        for (const a of sel.add || []) orIn(a.region);
        for (const c of sel.cut || []) {
            if (c.region && c.region.length === out.length) for (let i = 0; i < out.length; i += 1) if (c.region[i]) out[i] = 0;
        }
    }
    applyMarksToMask(out, w, h, sel, sel.frame | 0);
    return out;
}

/** Rasterize v2 brush paint/erase strokes, closed lassos, and negative boxes on `frame` directly into `out`. */
export function applyMarksToMask(out, w, h, sel, frame) {
    if (!out || !w || !h || !Array.isArray(sel?.objects)) return out;
    const short = Math.min(w, h);
    const stampDisk = (cx, cy, rad, val) => {
        const r2 = rad * rad;
        const x0 = Math.max(0, Math.floor(cx - rad)), x1 = Math.min(w - 1, Math.ceil(cx + rad));
        const y0 = Math.max(0, Math.floor(cy - rad)), y1 = Math.min(h - 1, Math.ceil(cy + rad));
        for (let y = y0; y <= y1; y += 1) {
            const dy = y - cy;
            const row = y * w;
            for (let x = x0; x <= x1; x += 1) {
                const dx = x - cx;
                if (dx * dx + dy * dy <= r2) out[row + x] = val;
            }
        }
    };
    const fillPoly = (pts, val) => {
        if (!pts || pts.length < 3) return;
        let minY = h, maxY = -1;
        const px = pts.map(([x, y]) => {
            const py = y * h;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
            return [x * w, py];
        });
        const y0 = Math.max(0, Math.floor(minY)), y1 = Math.min(h - 1, Math.ceil(maxY));
        for (let y = y0; y <= y1; y += 1) {
            const sy = y + 0.5;
            const xs = [];
            for (let i = 0, j = px.length - 1; i < px.length; j = i++) {
                const [xi, yi] = px[i], [xj, yj] = px[j];
                if ((yi > sy) !== (yj > sy)) xs.push(xi + ((sy - yi) * (xj - xi)) / (yj - yi));
            }
            xs.sort((a, b) => a - b);
            const row = y * w;
            for (let k = 0; k + 1 < xs.length; k += 2) {
                const xa = Math.max(0, Math.floor(xs[k])), xb = Math.min(w - 1, Math.ceil(xs[k + 1]));
                for (let x = xa; x <= xb; x += 1) out[row + x] = val;
            }
        }
    };
    for (const o of sel.objects) {
        const pos = o.polarity !== "neg";
        const m = (frame | 0) === (sel.frame | 0) ? o : (o.keyframes?.[String(frame | 0)] || null);
        if (!m) continue;
        for (const sk of m.strokes || []) {
            if (!sk?.pts?.length || sk.mode === "find") continue;
            const val = ((sk.mode === "paint") === pos) ? 1 : 0;
            if (sk.closed) {
                fillPoly(sk.pts, val);
            } else {
                const rad = Math.max(1, (sk.r || 0) * short);
                for (let i = 0; i < sk.pts.length; i += 1) {
                    const [x1, y1] = [sk.pts[i][0] * w, sk.pts[i][1] * h];
                    if (i === 0) { stampDisk(x1, y1, rad, val); continue; }
                    const [x0, y0] = [sk.pts[i - 1][0] * w, sk.pts[i - 1][1] * h];
                    const dist = Math.hypot(x1 - x0, y1 - y0);
                    const steps = Math.max(1, Math.ceil(dist / Math.max(1, rad * 0.4)));
                    for (let s = 1; s <= steps; s += 1) {
                        const t = s / steps;
                        stampDisk(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, rad, val);
                    }
                }
            }
        }
        for (const b of m.boxes || []) {
            const keep = pos ? !!b.label : false;
            if (keep) continue; // positive box is a SAM prompt, not a solid filled rectangle
            const [bx0, by0, bx1, by1] = b.box;
            const x0 = Math.max(0, Math.floor(bx0 * w)), x1 = Math.min(w - 1, Math.ceil(bx1 * w));
            const y0 = Math.max(0, Math.floor(by0 * h)), y1 = Math.min(h - 1, Math.ceil(by1 * h));
            for (let y = y0; y <= y1; y += 1) {
                const row = y * w;
                for (let x = x0; x <= x1; x += 1) out[row + x] = 0;
            }
        }
    }
    return out;
}

/** Tight normalised bounding box [x0, y0, x1, y1] of a binary Uint8Array mask, or null when empty. */
export function maskTightBox(mask, w, h) {
    if (!mask || !w || !h || mask.length < w * h) return null;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y += 1) {
        const row = y * w;
        for (let x = 0; x < w; x += 1) {
            if (!mask[row + x]) continue;
            if (x < x0) x0 = x;
            if (x > x1) x1 = x;
            if (y < y0) y0 = y;
            if (y > y1) y1 = y;
        }
    }
    if (x1 < x0 || y1 < y0) return null;
    return [x0 / w, y0 / h, (x1 + 1) / w, (y1 + 1) / h];
}

/** Downsample a binary Uint8Array mask by nearest-neighbour when max(w,h) > maxSide, keeping JSON lean (~1-4 KB). */
export function downsampleMask(mask, w, h, maxSide = 256) {
    if (!mask || !w || !h) return null;
    const long = Math.max(w, h);
    if (long <= maxSide) return { mask, w, h };
    const scale = maxSide / long;
    const nw = Math.max(1, Math.round(w * scale));
    const nh = Math.max(1, Math.round(h * scale));
    const out = new Uint8Array(nw * nh);
    for (let y = 0; y < nh; y += 1) {
        const sy = Math.min(h - 1, Math.floor((y + 0.5) * h / nh));
        for (let x = 0; x < nw; x += 1) {
            const sx = Math.min(w - 1, Math.floor((x + 0.5) * w / nw));
            out[y * nw + x] = mask[sy * w + sx] ? 1 : 0;
        }
    }
    return { mask: out, w: nw, h: nh };
}

/** Compact 1-bit RLE {w, h, runs: [zeros, ones, zeros, ...]} for transmitting exact Frame-0 hero & cut masks. */
export function encodeMaskRle(mask, w, h, maxSide = 256) {
    const ds = downsampleMask(mask, w, h, maxSide);
    if (!ds) return null;
    const m = ds.mask, n = ds.w * ds.h;
    const runs = [];
    let cur = 0, len = 0;
    for (let i = 0; i < n; i += 1) {
        const v = m[i] ? 1 : 0;
        if (v === cur) { len += 1; } else { runs.push(len); cur = v; len = 1; }
    }
    runs.push(len);
    return { w: ds.w, h: ds.h, runs };
}

/** Decode encodeMaskRle() back to a Uint8Array hit map. */
export function decodeMaskRle(rle) {
    if (!rle || !rle.w || !rle.h || !Array.isArray(rle.runs)) return null;
    const out = new Uint8Array(rle.w * rle.h);
    let idx = 0, val = 0;
    for (const run of rle.runs) {
        const end = Math.min(out.length, idx + (run | 0));
        if (val) out.fill(1, idx, end);
        idx = end;
        val ^= 1;
    }
    return out;
}

/** Intersection-over-Union (0..1) of two equal-sized binary masks, or null if empty / mismatched. */
export function maskIoU(a, b) {
    if (!a || !b || a.length !== b.length || !a.length) return null;
    let inter = 0, uni = 0;
    for (let i = 0; i < a.length; i += 1) {
        const x = a[i] ? 1 : 0, y = b[i] ? 1 : 0;
        if (x & y) inter += 1;
        if (x | y) uni += 1;
    }
    return uni > 0 ? inter / uni : null;
}

/** Measure plate brightness percentiles (Rec.709 luma) and recommend analysis-only gamma/gain for dark shots. */
export function measurePlateLuma(rgba, w, h) {
    if (!rgba || !w || !h) return null;
    const total = w * h;
    const stride = Math.max(1, Math.floor(total / 16000));
    const hist = new Uint32Array(256);
    let n = 0;
    for (let i = 0; i < total; i += stride) {
        const o = i * 4;
        const y = Math.min(255, Math.max(0, Math.round(0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2])));
        hist[y] += 1;
        n += 1;
    }
    if (!n) return null;
    const pct = (p) => {
        const want = n * p;
        let acc = 0;
        for (let b = 0; b < 256; b += 1) { acc += hist[b]; if (acc >= want) return b / 255; }
        return 1;
    };
    const p05 = pct(0.05), p50 = pct(0.50), p95 = pct(0.95);
    const darkShot = p50 < 0.22;
    const suggestedGain = darkShot ? Math.min(3.5, Math.max(1.2, Math.round((0.42 / Math.max(0.08, p95)) * 100) / 100)) : 1.0;
    const liftedMid = Math.min(0.9, p50 * suggestedGain);
    const suggestedGamma = darkShot && liftedMid > 0.01 && liftedMid < 0.42
        ? Math.min(2.6, Math.max(1.15, Math.round((Math.log(liftedMid) / Math.log(0.42)) * 100) / 100))
        : 1.0;
    return { p05, p50, p95, darkShot, suggestedGamma, suggestedGain };
}

function _rgbToLab(r8, g8, b8) {
    let r = r8 / 255, g = g8 / 255, b = b8 / 255;
    r = r > 0.04045 ? Math.pow((r + 0.055) / 1.055, 2.4) : r / 12.92;
    g = g > 0.04045 ? Math.pow((g + 0.055) / 1.055, 2.4) : g / 12.92;
    b = b > 0.04045 ? Math.pow((b + 0.055) / 1.055, 2.4) : b / 12.92;
    let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    let y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750);
    let z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883;
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    x = f(x); y = f(y); z = f(z);
    return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

/** Perceptual CIELAB ΔE color-key segmenter (3x3 seed patch -> flood-fill or global frame match). */
export function colorKeyMask(rgba, w, h, nx, ny, tolDeltaE = 10, contiguous = true, lumaWeight = 1.35) {
    if (!rgba || !w || !h) return null;
    const cx = Math.min(w - 1, Math.max(0, Math.round(nx * (w - 1))));
    const cy = Math.min(h - 1, Math.max(0, Math.round(ny * (h - 1))));
    // 3x3 seed patch (tighter than 5x5 so clicking near ornaments/edges never pollutes the seed colour)
    let lSum = 0, aSum = 0, bSum = 0, sn = 0;
    for (let dy = -1; dy <= 1; dy += 1) {
        const y = cy + dy;
        if (y < 0 || y >= h) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
            const x = cx + dx;
            if (x < 0 || x >= w) continue;
            const o = (y * w + x) * 4;
            const [L, a, b] = _rgbToLab(rgba[o], rgba[o + 1], rgba[o + 2]);
            lSum += L; aSum += a; bSum += b; sn += 1;
        }
    }
    if (!sn) return null;
    const L0 = lSum / sn, a0 = aSum / sn, b0 = bSum / sn;
    const thr2 = tolDeltaE * tolDeltaE;
    const lw2 = Math.max(0, Math.min(2.5, Number(lumaWeight))) ** 2;
    const match = (idx) => {
        const o = idx * 4;
        const [L, a, b] = _rgbToLab(rgba[o], rgba[o + 1], rgba[o + 2]);
        const dL = L - L0, da = a - a0, db = b - b0;
        return (lw2 * dL * dL + da * da + db * db) <= thr2;
    };
    const mask = new Uint8Array(w * h);
    let count = 0;
    if (contiguous) {
        const visited = new Uint8Array(w * h);
        const start = cy * w + cx;
        const q = new Int32Array(w * h);
        let head = 0, tail = 0;
        q[tail++] = start;
        visited[start] = 1;
        mask[start] = 1;
        count = 1;
        while (head < tail) {
            const idx = q[head++];
            const x = idx % w, y = (idx - x) / w;
            if (x > 0) { const n = idx - 1; if (!visited[n]) { visited[n] = 1; if (match(n)) { mask[n] = 1; count += 1; q[tail++] = n; } } }
            if (x + 1 < w) { const n = idx + 1; if (!visited[n]) { visited[n] = 1; if (match(n)) { mask[n] = 1; count += 1; q[tail++] = n; } } }
            if (y > 0) { const n = idx - w; if (!visited[n]) { visited[n] = 1; if (match(n)) { mask[n] = 1; count += 1; q[tail++] = n; } } }
            if (y + 1 < h) { const n = idx + w; if (!visited[n]) { visited[n] = 1; if (match(n)) { mask[n] = 1; count += 1; q[tail++] = n; } } }
        }
    } else {
        for (let i = 0; i < w * h; i += 1) {
            if (match(i)) { mask[i] = 1; count += 1; }
        }
    }
    return { mask, w, h, box: maskTightBox(mask, w, h), labMean: [Math.round(L0 * 10) / 10, Math.round(a0 * 10) / 10, Math.round(b0 * 10) / 10], count };
}

/** Human-readable VFX layer name from CIELAB (L 0..100, a, b) + approximate sRGB hex for Color K Cryptomatte chips. */
export function nameLabColor(L, a, b) {
    const chroma = Math.hypot(a, b);
    let label = "Region";
    if (chroma < 8) {
        label = L < 22 ? "Shadow" : L > 80 ? "Highlight" : "Neutral";
    } else {
        const hue = ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360;
        if (hue >= 18 && hue < 55 && L >= 28 && L <= 82 && chroma < 42) label = "Skin";
        else if (hue >= 55 && hue < 98) label = L < 62 ? "Gold" : "Yellow";
        else if (hue >= 18 && hue < 55) label = "Orange";
        else if (hue >= 335 || hue < 18) label = "Crimson";
        else if (hue >= 98 && hue < 165) label = "Green";
        else if (hue >= 165 && hue < 215) label = "Teal";
        else if (hue >= 215 && hue < 275) label = "Blue";
        else label = "Violet";
    }
    // Approximate Lab -> sRGB hex for swatch display
    const fy = (L + 16) / 116, fx = a / 500 + fy, fz = fy - b / 200;
    const inv = (t) => (t * t * t > 0.008856 ? t * t * t : (t - 16 / 116) / 7.787);
    const X = inv(fx) * 0.95047, Y = inv(fy), Z = inv(fz) * 1.08883;
    const comp = (c) => {
        const v = Math.min(1, Math.max(0, c));
        return Math.round((v > 0.0031308 ? 1.055 * Math.pow(v, 1 / 2.4) - 0.055 : 12.92 * v) * 255);
    };
    const r = comp(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
    const g = comp(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z);
    const bl = comp(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
    const hex = `#${((1 << 24) | (r << 16) | (g << 8) | bl).toString(16).slice(1)}`;
    return { label, hex };
}

/**
 * Pure JS mirror of nodes/mask_matting/_pre_grade.py (L9.535) for live Before/After canvas split preview.
 * Returns { data: Uint8ClampedArray, stats: { p1, p99, autoGammaPow, meanBefore, meanAfter } } or null for mode="off".
 */
export function applyPreGradeRGBA(rgba, w, h, { mode = "off", lift = 0, gamma = 1, gain = 1, saturation = 1 } = {}) {
    const m = String(mode || "off");
    if (!rgba || !w || !h || m === "off") return null;
    const n = Math.min(w * h, rgba.length >> 2);
    if (!n) return null;
    const useAuto = m === "auto_clip_normalize" || m === "auto_plus_manual";
    const useManual = m === "manual" || m === "auto_plus_manual";
    let p1 = 0, p99 = 1, autoPow = 1, meanBefore = 0;
    if (useAuto) {
        const hist = new Uint32Array(256);
        let sumY = 0;
        for (let i = 0; i < n; i += 1) {
            const o = i * 4;
            const y = (0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2]) / 255;
            sumY += y;
            hist[Math.min(255, Math.max(0, Math.round(y * 255)))] += 1;
        }
        meanBefore = sumY / n;
        const pct = (q) => {
            const want = n * q;
            let acc = 0;
            for (let b = 0; b < 256; b += 1) { acc += hist[b]; if (acc >= want) return b / 255; }
            return 1;
        };
        p1 = pct(0.01);
        p99 = pct(0.99);
        if (p99 - p1 < 1e-3) { p1 = 0; p99 = 1; }
        let sumYn = 0;
        const invSpan = 1 / (p99 - p1);
        for (let i = 0; i < n; i += 1) {
            const o = i * 4;
            const y = (0.2126 * rgba[o] + 0.7152 * rgba[o + 1] + 0.0722 * rgba[o + 2]) / 255;
            sumYn += Math.min(1, Math.max(0, (y - p1) * invSpan));
        }
        const meanN = sumYn / n;
        if (meanN > 1e-3 && meanN < 0.999) {
            autoPow = Math.max(0.4, Math.min(2.5, Math.log(0.45) / Math.log(meanN)));
        }
    }
    const out = new Uint8ClampedArray(n * 4);
    const invSpan = 1 / Math.max(1e-3, p99 - p1);
    const invGamma = 1 / Math.max(1e-6, Number(gamma) || 1);
    const lf = Number(lift) || 0;
    const gn = Number(gain) || 1;
    const sat = Number(saturation);
    const useSat = Number.isFinite(sat) && sat !== 1;
    const xform = (c) => {
        let v = c;
        if (useAuto) {
            v = Math.min(1, Math.max(0, (v - p1) * invSpan));
            if (autoPow !== 1) v = Math.pow(v, autoPow);
        }
        if (useManual) {
            v = Math.max(0, gn * (v + lf));
            v = Math.min(1, invGamma === 1 ? v : Math.pow(v, invGamma));
        }
        return v;
    };
    let sumAfter = 0;
    for (let i = 0; i < n; i += 1) {
        const o = i * 4;
        let r = xform(rgba[o] / 255);
        let g = xform(rgba[o + 1] / 255);
        let b = xform(rgba[o + 2] / 255);
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (useSat) {
            r = Math.min(1, Math.max(0, l + sat * (r - l)));
            g = Math.min(1, Math.max(0, l + sat * (g - l)));
            b = Math.min(1, Math.max(0, l + sat * (b - l)));
        }
        sumAfter += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        out[o] = Math.round(r * 255);
        out[o + 1] = Math.round(g * 255);
        out[o + 2] = Math.round(b * 255);
        out[o + 3] = rgba[o + 3];
    }
    return {
        data: out,
        stats: {
            p1: Math.round(p1 * 1000) / 1000,
            p99: Math.round(p99 * 1000) / 1000,
            autoGammaPow: Math.round(autoPow * 1000) / 1000,
            meanBefore: Math.round(meanBefore * 1000) / 1000,
            meanAfter: Math.round((sumAfter / n) * 1000) / 1000,
        },
    };
}

// ── picks JSON (the node's `picks` input) ───────────────────────────────────────────────────────────────────────

const r5 = (v) => Math.round(v * 1e5) / 1e5;

/** Restore saved `d.cut` and `d.cut_regions` into `sel.cut` without ever dropping saved RLE / bbox data. */
export function restoreCutRegions(cutList, cutRegions) {
    const okPt = (m) => m && Number.isFinite(m.x) && Number.isFinite(m.y) && m.x >= 0 && m.x <= 1 && m.y >= 0 && m.y <= 1;
    const out = [];
    const seen = [];
    for (const c of Array.isArray(cutRegions) ? cutRegions : []) {
        if (!c || typeof c !== "object") continue;
        const box = Array.isArray(c.box) && c.box.length === 4 ? c.box.slice(0, 4) : null;
        const x = Number.isFinite(c.x) ? c.x : (box ? (box[0] + box[2]) * 0.5 : null);
        const y = Number.isFinite(c.y) ? c.y : (box ? (box[1] + box[3]) * 0.5 : null);
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        const item = { x, y, _rawCut: c };
        if (box) item.box = box;
        if (c.rle && c.rle.w && c.rle.h && Array.isArray(c.rle.runs)) {
            const reg = decodeMaskRle(c.rle);
            if (reg) {
                item.region = reg;
                item.rleW = c.rle.w;
                item.rleH = c.rle.h;
            }
        }
        out.push(item);
        seen.push([x, y]);
    }
    for (const m of Array.isArray(cutList) ? cutList : []) {
        if (!okPt(m)) continue;
        if (seen.some(([sx, sy]) => Math.abs(sx - m.x) < 1e-4 && Math.abs(sy - m.y) < 1e-4)) continue;
        const item = { x: m.x, y: m.y };
        if (Array.isArray(m.box) && m.box.length === 4) item.box = m.box.slice(0, 4);
        out.push(item);
    }
    return out;
}

/** The selection as the node reads it. ``plate`` = {frames, w, h}; ``range`` only for the viewer's own preview. */
export function toPicks(sel, { text = "", model = "", plate = null, range = null, heroMask = null, rawHeroMask = null, cutRegions = null, seedFromHero = false } = {}) {
    if (!sel?.subject) return "";
    const pt = (m, withBox) => {
        const o = { x: r5(m.x), y: r5(m.y) };
        if (withBox && m.box) o.box = m.box.map(r5);
        if (withBox && m.label) o.label = m.label;
        return o;
    };
    const p = {
        v: PICKS_VERSION, frame: sel.frame | 0, text: String(text || ""), model: String(model || ""),
        subject: pt(sel.subject, true),
        excluded: sel.excluded.map((m) => pt(m, true)),
        add: sel.add.map((m) => pt(m, false)),
        cut: sel.cut.map((m) => pt(m, !!m.box)),
    };
    if (plate) p.plate = { frames: plate.frames | 0, w: plate.w | 0, h: plate.h | 0 };
    if (range) p.range = { start: range.start | 0, count: range.count | 0 };
    if (heroMask?.mask && heroMask.w && heroMask.h) {
        const rle = encodeMaskRle(heroMask.mask, heroMask.w, heroMask.h);
        if (rle) {
            p.hero_mask = rle;
            if (seedFromHero === true) p.seed_from_hero = true;
        }
    } else if (rawHeroMask && rawHeroMask.w && rawHeroMask.h && Array.isArray(rawHeroMask.runs)) {
        p.hero_mask = rawHeroMask;
        if (seedFromHero === true) p.seed_from_hero = true;
    }
    if (Array.isArray(cutRegions) && cutRegions.length) p.cut_regions = cutRegions;
    return JSON.stringify(p);
}

/** The node's `picks` value back into a selection (markers + saved cut_regions / hero_mask). null = none. */
export function fromPicks(text) {
    if (!text || !String(text).trim()) return null;
    let d;
    try { d = JSON.parse(text); } catch (_e) { return null; }
    if (!d || typeof d !== "object" || !d.subject || d.v !== PICKS_VERSION) return null;
    const ok = (m) => m && Number.isFinite(m.x) && Number.isFinite(m.y) && m.x >= 0 && m.x <= 1 && m.y >= 0 && m.y <= 1;
    if (!ok(d.subject)) return null;
    const sel = emptySelection(d.frame | 0);
    sel.subject = { x: d.subject.x, y: d.subject.y, id: null, box: d.subject.box, label: d.subject.label };
    sel.excluded = (d.excluded || []).filter(ok).map((m) => ({ x: m.x, y: m.y, id: null, box: m.box, label: m.label }));
    sel.add = (d.add || []).filter(ok).map((m) => ({ x: m.x, y: m.y }));
    sel.cut = restoreCutRegions(d.cut, d.cut_regions);
    if (d.hero_mask && d.hero_mask.w && d.hero_mask.h && Array.isArray(d.hero_mask.runs)) {
        sel._savedHeroMask = d.hero_mask;
        sel._savedSeedFromHero = !!d.seed_from_hero;
    }
    return { sel, text: String(d.text || ""), model: String(d.model || ""), plate: d.plate || null };
}

// ── the stepper ─────────────────────────────────────────────────────────────────────────────────────────────────

/** Steps Plate -> Subject -> Render. A node without a pick step (remove background) has no Subject step.
 *  state = {plate: bool, subject: bool, preview: bool, result: bool, busy: bool, pickStep: bool}
 *  Returns {steps: [{id, label, state}], current, action: {id, label}} - the one prominent next action. */
export function stepper(state, previewFrames = DEFAULT_PREVIEW_FRAMES) {
    const pick = state.pickStep !== false;
    const ids = pick ? ["plate", "subject", "render"] : ["plate", "render"];
    const labels = { plate: "Plate", subject: "Subject", render: "Render" };
    const current = !state.plate ? "plate" : (pick && !state.subject) ? "subject" : "render";
    const at = ids.indexOf(current);
    const steps = ids.map((id, i) => ({ id, label: labels[id], state: i < at ? "done" : i === at ? "current" : "todo" }));
    let action;
    if (state.busy) action = { id: "wait", label: "Working…" };
    else if (current === "plate") action = { id: "load", label: "Load plate" };
    else if (current === "subject") action = { id: "find", label: "Find" };
    else if (!state.preview) action = { id: "preview", label: `Preview ${previewFrames} frames` };
    else action = { id: "full", label: "Render full shot" };
    return { steps, current, action };
}

/** The frames of a preview chunk: N frames from the pick frame, shifted back to fit at the end of the plate. */
export function previewRange(pickFrame, frames, n = DEFAULT_PREVIEW_FRAMES) {
    const total = Math.max(1, frames | 0);
    const count = Math.max(1, Math.min(total, n | 0));
    const start = Math.max(0, Math.min(pickFrame | 0, total - count));
    return { start, count };
}

// ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────────

/** The proxy entry to show for a plate frame: the nearest one written (a long clip has every k-th). */
export function nearestFrame(frames, index) {
    if (!frames?.length) return null;
    let lo = 0, hi = frames.length - 1;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (frames[mid].index < index) lo = mid + 1; else hi = mid;
    }
    const a = frames[lo], b = frames[Math.max(0, lo - 1)];
    return Math.abs(b.index - index) < Math.abs(a.index - index) ? b : a;
}

/** "frame 12 (13 / 120)" - the plate frame number and its place in the clip. */
export function frameLabel(index, count) {
    return `frame ${index} (${index + 1} / ${count})`;
}

/** Where a client point falls on the plate drawn "contain" into a box: normalised {x, y, inside}. */
export function viewToPlate(box, plateW, plateH, clientX, clientY) {
    const s = Math.min(box.width / plateW, box.height / plateH);
    const dw = plateW * s, dh = plateH * s;
    const ox = box.left + (box.width - dw) / 2, oy = box.top + (box.height - dh) / 2;
    const x = (clientX - ox) / dw, y = (clientY - oy) / dh;
    return { x: Math.min(1, Math.max(0, x)), y: Math.min(1, Math.max(0, y)), inside: x >= 0 && x <= 1 && y >= 0 && y <= 1 };
}

/** The drawn rectangle of the plate inside a box (same "contain" fit), in box pixels. */
export function fitRect(boxW, boxH, plateW, plateH) {
    const s = Math.min(boxW / plateW, boxH / plateH);
    const w = plateW * s, h = plateH * s;
    return { x: (boxW - w) / 2, y: (boxH - h) / 2, w, h, scale: s };
}

// ── QC badges ───────────────────────────────────────────────────────────────────────────────────────────────────

/** Share of the frame covered by a matte (alpha > threshold, 0..1), from an RGBA buffer. */
export function alphaAreaShare(rgba, w, h, threshold = 127) {
    if (!rgba || !w || !h) return null;
    const n = Math.min(w * h, rgba.length >> 2);
    if (!n) return null;
    let on = 0;
    for (let i = 0; i < n; i += 1) {
        if (rgba[i * 4 + 3] > threshold) on += 1;
    }
    return on / n;
}

export const QC_NAMES = { coverage: "Matte fit", edge_detail: "Edge detail", flicker: "Flicker" };

/** green / amber / red / n/a for one number with the thresholds the server sent (nodes/c2c_viewer/qc.py). */
export function qcLevel(value, t) {
    if (value === null || value === undefined || !Number.isFinite(value) || !t) return "n/a";
    if (t.better === "higher") return value >= t.green ? "green" : value >= t.amber ? "amber" : "red";
    return value <= t.green ? "green" : value <= t.amber ? "amber" : "red";
}

export function qcValueText(name, value) {
    if (value === null || value === undefined || !Number.isFinite(value)) return "n/a";
    if (name === "coverage") return `${(value * 100).toFixed(value >= 0.995 ? 0 : 1)}%`;
    if (name === "edge_detail") return value.toFixed(2);
    return value.toFixed(3);
}

/** The tooltip: what the number is, the thresholds, and where they come from. */
export function qcTooltip(name, metric, t, qcSide = 640) {
    const what = {
        coverage: "Matte fit: share of the segmenter's coarse mask kept by the final matte (not frame area — see Area % for frame share).",
        edge_detail: "Gradient energy of the matte in the edge band, divided by the coarse mask's. A smeared edge drops toward 0; hair strands raise it.",
        flicker: "Motion-compensated change of the matte in the edge band from one frame to the next (optical flow on the plate), in alpha units.",
    }[name] || "";
    const lines = [`${QC_NAMES[name] || name}: ${qcValueText(name, metric?.value)}`, what];
    if (t) {
        const cmp = t.better === "higher" ? ["≥", "≥"] : ["≤", "≤"];
        const f = (v) => qcValueText(name, v);
        lines.push(`Green ${cmp[0]} ${f(t.green)}, amber ${cmp[1]} ${f(t.amber)}, red beyond.`);
    }
    if (metric?.why) lines.push(`n/a: ${metric.why}.`);
    if (name === "flicker" && metric?.worst?.frame != null) lines.push(flickerWorstLine(metric));
    lines.push(`Thresholds measured on synthetic clips with a known matte at ≤ ${qcSide} px (docs/design/matte_viewer.md); not a claim about your footage.`);
    return lines.filter(Boolean).join("\n");
}

/** L9.552: "Flicker 0.047 - worst at F76, top-centre 49 %, matte jitter" from metric.worst {frame, where, cause}. */
export function flickerWorstLine(metric) {
    const w = metric?.worst;
    if (!w || w.frame == null) return "";
    const parts = [`worst at F${w.frame}`];
    if (w.where?.cell) {
        const share = Number.isFinite(w.where.share) ? ` ${Math.round(w.where.share * 100)} %` : "";
        parts.push(`${String(w.where.cell).replace(/_/g, " ")}${share}`);
    }
    const cause = w.cause?.name;
    if (cause) parts.push(cause);
    let line = `${QC_NAMES.flicker} ${qcValueText("flicker", metric.value)} - ${parts.join(", ")}`;
    if (cause === "fast motion") {
        line += `\nMost of the change sits where the plate itself cannot be flow-tracked (cloth, motion blur)`
            + `${Number.isFinite(w.cause?.hard_to_track_share) ? `: ${Math.round(w.cause.hard_to_track_share * 100)} % of the band` : ""}, so the matte may be right.`;
    } else if (cause === "matte jitter") {
        line += "\nThe plate is steady there but the matte moves: look at this pair in Diff.";
    }
    return line;
}

/**
 * L9.398 batch M: the QC report's flagged frames (nodes/c2c_viewer/qc.py summarise) as shared-timeline markers -
 * red pairs "danger", amber "warn" - so [ and ] jump between the frames to check. [] when there is nothing.
 */
export function qcMarkers(q) {
    const list = Array.isArray(q?.flagged) ? q.flagged : [];
    return list.filter((f) => Number.isFinite(f?.frame)).map((f) => ({
        frame: f.frame, kind: f.level === "red" ? "danger" : "warn",
        label: `flicker ${Number.isFinite(f.value) ? f.value.toFixed(3) : "?"} (${f.level})`,
    }));
}

/** A short "· QC amber · 3 frames to check" suffix and a tooltip; empty strings before a run. */
export function qcSummary(q) {
    const c = q?.confidence;
    if (!c || c.level === "n/a") return { text: "", title: "" };
    const n = Array.isArray(q.flagged) ? q.flagged.length : 0;
    const text = ` · QC ${c.level}` + (n ? ` · ${n} frame${n === 1 ? "" : "s"} to check` : "");
    const names = (c.from || []).filter((k) => k !== "flicker_pairs").map((k) => QC_NAMES[k] || k);
    const title = `Overall QC: ${c.level} (the worst of ${names.join(", ") || "the measured numbers"}`
        + `${(c.from || []).includes("flicker_pairs") ? "; one frame pair is red even though the average is fine" : ""}).`
        + (n ? `\n${n} flagged frame${n === 1 ? " is" : "s are"} marked on the ruler: [ and ] jump between them;`
             + " click this chip for the worst one." : "");
    const chip = `QC ${c.level}` + (n ? ` · ${n} to check` : "");
    const worst = n ? q.flagged[0].frame : null;          // summarise() sorts the worst first
    return { text, title, chip, level: c.level, worst };
}

/**
 * L9.398 batch M3: the matte DIFF between two frames, per pixel, from the alpha of two RGBA buffers (the viewer's
 * alpha PNGs keep the matte in the alpha channel). Gained coverage -> green, lost -> red, unchanged matte -> dim grey,
 * empty in both -> transparent. A change counts when it is larger than ``tol`` (0-255). Writes ``out`` (RGBA, same
 * length) and returns the share of the frame that gained / lost.
 */
export function matteDiff(cur, prev, out, { tol = 24, gain = [80, 220, 120], lose = [240, 90, 110], same = 70 } = {}) {
    let gained = 0, lost = 0;
    const n = Math.min(cur.length, prev.length, out.length) >> 2;
    for (let i = 0; i < n; i++) {
        const a = cur[i * 4 + 3], b = prev[i * 4 + 3], o = i * 4, d = a - b;
        if (d > tol) { out[o] = gain[0]; out[o + 1] = gain[1]; out[o + 2] = gain[2]; out[o + 3] = 255; gained++; }
        else if (d < -tol) { out[o] = lose[0]; out[o + 1] = lose[1]; out[o + 2] = lose[2]; out[o + 3] = 255; lost++; }
        else { out[o] = out[o + 1] = out[o + 2] = same; out[o + 3] = Math.max(a, b) > tol ? 255 : 0; }
    }
    return { gained: n ? gained / n : 0, lost: n ? lost / n : 0 };
}

/** L9.552: neutral colour-agreement chip ("Colour fit 0.23", info-only; amber outline + jump frame on outlier). */
export function colourAgreementInfo(ca) {
    if (!ca || typeof ca !== "object") return null;
    const val = ca.value;
    const hasVal = val !== null && val !== undefined && Number.isFinite(Number(val));
    const text = `Colour fit ${hasVal ? Number(val).toFixed(2) : "n/a"}`;
    const outlier = ca.outlier && Number.isFinite(Number(ca.outlier.frame)) ? ca.outlier : null;
    const lines = [
        `${text} (info only — not a green/red score)`,
        "Lower = edge agrees with the plate's local colours; compare settings on the same shot.",
    ];
    if (outlier) {
        const ov = Number.isFinite(Number(outlier.value)) ? Number(outlier.value).toFixed(2) : "?";
        const ratio = Number.isFinite(Number(outlier.ratio_to_median)) ? ` (${Number(outlier.ratio_to_median).toFixed(2)}× median)` : "";
        lines.push(`Outlier at F${outlier.frame}: ${ov}${ratio} — click to jump to frame ${outlier.frame}.`);
    }
    if (ca.why) lines.push(`n/a: ${ca.why}`);
    return { text, title: lines.join("\n"), outlierFrame: outlier ? (outlier.frame | 0) : null };
}

/** The sampled result frame before ``f`` in the payload's frame list (frames are sorted by index), or null. */
export function previousSample(frames, f) {
    if (!frames?.length || !f) return null;
    const i = frames.indexOf(f);
    return i > 0 ? frames[i - 1] : null;
}

// ── L9.415: viewer-only inspect helpers (EV gain, channel solo, 1:1 pixel zoom) ───────────────────────────────
export const INSPECT_SOLOS = ["rgb", "r", "g", "b", "a", "luma"];

/** Clamp display gain in EV stops to [-4, 4] snapped to 0.5 EV increments. */
export function clampGainEv(ev) {
    const n = Number(ev);
    if (!Number.isFinite(n)) return 0;
    const clamped = Math.max(-4, Math.min(4, n));
    const snapped = Math.round(clamped * 2) / 2;
    return snapped === 0 ? 0 : snapped;
}

/** Cycle through channel solo modes (rgb -> r -> g -> b -> a -> luma -> rgb). */
export function nextSolo(cur, reverse = false) {
    const idx = INSPECT_SOLOS.indexOf(String(cur || "rgb").toLowerCase());
    const base = idx < 0 ? 0 : idx;
    const step = reverse ? -1 : 1;
    return INSPECT_SOLOS[(base + step + INSPECT_SOLOS.length) % INSPECT_SOLOS.length];
}

/** Apply view-only EV gain and channel solo in-place to an RGBA Uint8ClampedArray (never touches plate outputs). */
export function applyInspectRGBA(rgba, { gainEv = 0, solo = "rgb" } = {}) {
    if (!rgba || !rgba.length) return rgba;
    const ev = Math.max(-4, Math.min(4, Number(gainEv) || 0));
    const mode = INSPECT_SOLOS.includes(solo) ? solo : "rgb";
    if (Math.abs(ev) < 1e-4 && mode === "rgb") return rgba;
    const gain = Math.pow(2, ev);
    const clamp255 = (v) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.round(v));
    for (let i = 0; i < rgba.length; i += 4) {
        if (mode === "rgb") {
            rgba[i] = clamp255(rgba[i] * gain);
            rgba[i + 1] = clamp255(rgba[i + 1] * gain);
            rgba[i + 2] = clamp255(rgba[i + 2] * gain);
        } else {
            let v;
            if (mode === "r") v = rgba[i];
            else if (mode === "g") v = rgba[i + 1];
            else if (mode === "b") v = rgba[i + 2];
            else if (mode === "a") v = rgba[i + 3];
            else v = 0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2];
            const out = clamp255(v * gain);
            rgba[i] = out;
            rgba[i + 1] = out;
            rgba[i + 2] = out;
            rgba[i + 3] = 255;
        }
    }
    return rgba;
}

/** View state { zoom, cx, cy } where 1 image pixel equals 1 CSS pixel inside (cw x ch). */
export function zoomOneToOne(cw, ch, pw, ph, curVw = null) {
    const base = Math.min(Math.max(1, cw) / Math.max(1, pw), Math.max(1, ch) / Math.max(1, ph));
    const zoom = Math.max(0.25, Math.min(32, 1 / Math.max(1e-6, base)));
    const cx = Number.isFinite(Number(curVw?.cx)) ? Math.min(1, Math.max(0, Number(curVw.cx))) : 0.5;
    const cy = Number.isFinite(Number(curVw?.cy)) ? Math.min(1, Math.max(0, Number(curVw.cy))) : 0.5;
    return { zoom, cx, cy };
}
