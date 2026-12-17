/**
 * Pure logic of the Matte viewer's tools (L9.428 wave 1, 2026-12-03): no DOM, no ComfyUI imports - Node-tested in
 * tests/test_l9428_maskops_wave1.py. viewer.js wires it to the canvas.
 *
 *  - the tool keys (W Pick, P Point, R Box, B Brush, E Erase, L Lasso) and what a press means per tool
 *    (pressAction: the tool state machine), pan / zoom-at-cursor / fit of the frame view;
 *  - the marks of picks v2 (objects with + / - polarity, pos / neg points and boxes, strokes, keyframes) on the
 *    viewer's selection, and its serialisation: v1 (core.js toPicks) whenever no v2 feature is used, else v2
 *    (same schema as nodes/mask_matting/_picks.py);
 *  - the live look of a matte on a <= 1024 px proxy (grow / feather / invert) while a slider moves.
 *
 * Grow uses a separable running max that doubles its reach each pass (idea PORTED FROM ComfyUI-AusBoss
 * nodes/_mask_helpers.py _running_max, MIT, Copyright (c) 2026 ausboss - see NOTICE).
 *
 * License: Apache-2.0
 */

import { brushAdjusts, brushFlips } from "../c2c_ui/brush_core.js";
import { emptySelection, encodeMaskRle, restoreCutRegions, toPicks } from "./core.js";

export const TOOLS = ["pick", "point", "box", "brush", "erase", "lasso", "pen", "color"];
export const TOOL_LETTERS = { w: "pick", p: "point", r: "box", b: "brush", e: "erase", l: "lasso", n: "pen", k: "color" };
const TOOL_CODES = { KeyW: "w", KeyP: "p", KeyR: "r", KeyB: "b", KeyE: "e", KeyL: "l", KeyN: "n", KeyK: "k" };
/** Stroke radius is stored as a share of the plate's SHORT side (picks v2 "r"). */
export const ZOOM_MIN = 1;
export const ZOOM_MAX = 32;
export const HANDLE_PX = 7;
export const PREVIEW_MAX = 1024;

/** The tool a key asks for, or null (also for a letter typed with Ctrl / Alt / Cmd: those belong to others). */
export function toolKey(e) {
    if (!e || e.ctrlKey || e.altKey || e.metaKey) return null;
    const k = String(e.key ?? "").toLowerCase();
    const letter = /^[a-z]$/.test(k) ? k : (TOOL_CODES[e.code] || "");
    return TOOL_LETTERS[letter] || null;
}

/** Undo / redo / fit for a key, or null. Ctrl+Z undo, Ctrl+Shift+Z or Ctrl+Y redo, F or 0 fit. */
export function editKey(e) {
    if (!e) return null;
    const k = String(e.key ?? "").toLowerCase();
    const mod = e.ctrlKey || e.metaKey;
    if (mod && !e.altKey && (k === "z" || e.code === "KeyZ")) return e.shiftKey ? "redo" : "undo";
    if (mod && !e.altKey && (k === "y" || e.code === "KeyY")) return "redo";
    if (!mod && !e.altKey && (k === "f" || k === "0")) return "fit";
    if (!mod && (k === "delete" || k === "backspace")) return "delete";
    return null;
}

/**
 * What a pointer press does with this tool: {action, label?}.
 *   any tool: middle button, or the left one while Space is held -> "pan"
 *   pick:  left -> "pick" (the click / Shift / Alt / Ctrl rules of core.js); a drag -> "find" stroke
 *   point: left -> "point" label 1, right -> label 0, Alt+left -> "remove"
 *   box:   on a handle -> "resize"; left drag -> "box" label 1; right or Alt drag -> label 0
 *   brush / erase: Alt+right (or Alt+Ctrl) drag -> "adjust" (size / softness); right or Ctrl flips paint <-> erase
 *   lasso: left -> "lasso" paint, right -> "lasso" erase
 * ``onHandle`` = the press landed on a box handle.
 */
export function pressAction(tool, e, { space = false, onHandle = false } = {}) {
    const b = e?.button ?? 0;
    if (b === 1 || (space && b === 0)) return { action: "pan" };
    switch (tool) {
        case "pick":
            return b === 0 ? { action: "pick" } : { action: "none" };
        case "point":
            if (b === 0 && e.altKey) return { action: "remove" };
            return b === 0 ? { action: "point", label: 1 } : b === 2 ? { action: "point", label: 0 } : { action: "none" };
        case "box":
            if (onHandle && b === 0) return { action: "resize" };
            if (b === 2 || (b === 0 && e.altKey)) return { action: "box", label: 0 };
            return b === 0 ? { action: "box", label: 1 } : { action: "none" };
        case "brush":
        case "erase": {
            if (brushAdjusts(e)) return { action: "adjust" };
            if (b !== 0 && b !== 2) return { action: "none" };
            const erase = (tool === "erase") !== brushFlips(e);
            return { action: "stroke", mode: erase ? "erase" : "paint" };
        }
        case "lasso":
            return b === 0 ? { action: "lasso", mode: e.ctrlKey ? "erase" : "paint" }
                : b === 2 ? { action: "lasso", mode: "erase" } : { action: "none" };
        case "pen":
            return b === 0 ? { action: "pen", mode: (e.altKey || e.ctrlKey) ? "erase" : "paint" }
                : b === 2 ? { action: "pen", mode: "erase" } : { action: "none" };
        case "color":
            if (b === 2 || (b === 0 && e.altKey)) return { action: "color", cut: true };
            return b === 0 ? { action: "color", cut: false } : { action: "none" };
        default:
            return { action: "none" };
    }
}

/** Sample a Photoshop-style cubic Bezier spline [{x,y,inX,inY,outX,outY}] into a smooth polygon [[x,y], ...]. */
export function sampleBezierSpline(nodes, closed = true, stepsPerSeg = 16) {
    if (!Array.isArray(nodes) || nodes.length < 2) return (nodes || []).map((n) => [n.x, n.y]);
    const pts = [];
    const count = closed ? nodes.length : nodes.length - 1;
    const clamp01 = (v) => Math.max(0, Math.min(1, v));
    for (let i = 0; i < count; i += 1) {
        const a = nodes[i];
        const b = nodes[(i + 1) % nodes.length];
        const c1x = a.outX ?? a.x, c1y = a.outY ?? a.y;
        const c2x = b.inX ?? b.x, c2y = b.inY ?? b.y;
        const straight = Math.hypot(c1x - a.x, c1y - a.y) < 1e-5 && Math.hypot(c2x - b.x, c2y - b.y) < 1e-5;
        const segs = straight ? 1 : Math.max(4, stepsPerSeg | 0);
        for (let s = 0; s < segs; s += 1) {
            const t = s / segs;
            const u = 1 - t;
            const x = u * u * u * a.x + 3 * u * u * t * c1x + 3 * u * t * t * c2x + t * t * t * b.x;
            const y = u * u * u * a.y + 3 * u * u * t * c1y + 3 * u * t * t * c2y + t * t * t * b.y;
            pts.push([clamp01(x), clamp01(y)]);
        }
    }
    if (!closed) {
        const last = nodes[nodes.length - 1];
        pts.push([clamp01(last.x), clamp01(last.y)]);
    }
    return pts;
}

// ── the view: pan / zoom at the cursor / fit ────────────────────────────────────────────────────────────────────
// view = {zoom, cx, cy}: zoom 1 = the plate fitted ("contain"); (cx, cy) = the plate point (0..1) at the view centre.

export function fitView() { return { zoom: 1, cx: 0.5, cy: 0.5 }; }

/** The plate's drawn rectangle in box pixels for a view (fit rect scaled by zoom around the centre point). */
export function viewRect(boxW, boxH, plateW, plateH, view = fitView()) {
    const s = Math.min(boxW / plateW, boxH / plateH) * view.zoom;
    const w = plateW * s, h = plateH * s;
    return { x: boxW / 2 - view.cx * w, y: boxH / 2 - view.cy * h, w, h, scale: s };
}

/** Box pixel -> plate point (normalised, unclamped) + inside flag. */
export function boxToPlate(r, bx, by) {
    const x = (bx - r.x) / r.w, y = (by - r.y) / r.h;
    return { x, y, inside: x >= 0 && x <= 1 && y >= 0 && y <= 1 };
}

function clampView(v) {
    const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, v.zoom));
    if (zoom === 1) return fitView();                // fitted: always centred
    return { zoom, cx: Math.min(1, Math.max(0, v.cx)), cy: Math.min(1, Math.max(0, v.cy)) };   // centre stays on the plate
}

/** Zoom by ``factor`` keeping the plate point under box pixel (bx, by) where it is. */
export function zoomAt(view, factor, boxW, boxH, plateW, plateH, bx, by) {
    const r0 = viewRect(boxW, boxH, plateW, plateH, view);
    const p = boxToPlate(r0, bx, by);
    const zoom = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, view.zoom * factor));
    const s = Math.min(boxW / plateW, boxH / plateH) * zoom;
    const w = plateW * s, h = plateH * s;
    // bx = boxW/2 - cx*w + p.x*w  ->  cx = (boxW/2 - bx)/w + p.x
    return clampView({ zoom, cx: (boxW / 2 - bx) / w + p.x, cy: (boxH / 2 - by) / h + p.y });
}

/** Pan by (dx, dy) box pixels. */
export function panBy(view, dx, dy, boxW, boxH, plateW, plateH) {
    const r = viewRect(boxW, boxH, plateW, plateH, view);
    return clampView({ zoom: view.zoom, cx: view.cx - dx / r.w, cy: view.cy - dy / r.h });
}

// ── marks (picks v2) on the viewer selection ────────────────────────────────────────────────────────────────────
// sel (core.js) + sel.objects = [{id, label, polarity, points, boxes, strokes, keyframes}] and sel.active (index).
// objects[0] is the Subject chip (id 1): its marks join the v1 subject in object 1 of picks v2.

export function subjectObject() {
    return { id: 1, label: "Subject", polarity: "pos", points: [], boxes: [], strokes: [], keyframes: {} };
}

/** The selection with marks support (a v1 selection gains an empty Subject chip). Never mutates ``sel``. */
export function withMarks(sel, frame = 0) {
    const s = sel ? { ...sel } : emptySelection(frame);
    if (!Array.isArray(s.objects) || !s.objects.length) s.objects = [subjectObject()];
    if (!Number.isInteger(s.active) || s.active < 0 || s.active >= s.objects.length) s.active = 0;
    return s;
}

const hasMarks = (m) => !!m && ((m.points?.length || 0) + (m.boxes?.length || 0) + (m.strokes?.length || 0)) > 0;
const objHasMarks = (o) => hasMarks(o) || Object.values(o?.keyframes || {}).some(hasMarks);

/** True when the selection has something to render: a v1 subject, or a positive object with marks. */
export function hasSelection(sel) {
    if (!sel) return false;
    if (sel.subject) return true;
    return (sel.objects || []).some((o) => o.polarity === "pos" && objHasMarks(o));
}

/** True when any v2 feature is used (then picks v2 is written). */
export function usesV2(sel) {
    return (sel?.objects || []).some(objHasMarks);
}

function cloneObj(o) {
    const kf = {};
    for (const [k, m] of Object.entries(o.keyframes || {})) {
        kf[k] = { points: [...(m.points || [])], boxes: [...(m.boxes || [])], strokes: [...(m.strokes || [])] };
    }
    return { ...o, points: [...(o.points || [])], boxes: [...(o.boxes || [])], strokes: [...(o.strokes || [])], keyframes: kf };
}

/** Add a mark ({kind: "points"|"boxes"|"strokes", item}) to the active object on ``frame``: the pick frame's marks
 *  go on the object itself, another frame's into its keyframes (stored; read by multi-keyframe propagation later). */
export function addMark(sel, frame, kind, item) {
    const s = withMarks(sel, frame);
    const objects = s.objects.map(cloneObj);
    const o = objects[s.active];
    if ((frame | 0) === (s.frame | 0)) o[kind].push(item);
    else {
        const k = String(frame | 0);
        o.keyframes[k] = o.keyframes[k] || { points: [], boxes: [], strokes: [] };
        o.keyframes[k][kind].push(item);
    }
    return { ...s, objects };
}

/** Marks of an object on a frame (its own on the pick frame, the keyframe's elsewhere). */
export function marksOn(sel, obj, frame) {
    if ((frame | 0) === (sel?.frame | 0)) return obj;
    return obj?.keyframes?.[String(frame | 0)] || { points: [], boxes: [], strokes: [] };
}

/** Sorted list of unique keyframe indices (excluding sel.frame) that carry at least one mark across objects. */
export function listKeyframes(sel) {
    const out = new Set();
    const seed = sel?.frame | 0;
    for (const o of sel?.objects || []) {
        for (const [k, m] of Object.entries(o?.keyframes || {})) {
            const f = Number(k);
            if (Number.isFinite(f) && (f | 0) !== seed && hasMarks(m)) out.add(f | 0);
        }
    }
    return [...out].sort((a, b) => a - b);
}

/** Remove all marks on keyframe `frame` across every object (never modifies sel.frame). */
export function removeKeyframe(sel, frame) {
    if (!sel?.objects) return sel;
    const key = String(frame | 0);
    if ((frame | 0) === (sel.frame | 0)) return sel;
    const objects = sel.objects.map((o) => {
        const c = cloneObj(o);
        delete c.keyframes[key];
        return c;
    });
    return { ...sel, objects };
}

/**
 * Flat summary of every active Exclude / Cutout item in `sel` so Step 2 (Protect) can show one clear Exclude layer:
 *   - v1 Alt-click cuts (sel.cut[])
 *   - v2 negative objects (polarity === "neg")
 *   - v2 negative boxes (label === 0) on positive objects (pick frame + keyframes)
 */
export function listExcludeEntries(sel) {
    const out = [];
    if (!sel) return out;
    const seedF = sel.frame | 0;
    (sel.cut || []).forEach((c, idx) => {
        out.push({
            kind: "cut",
            frame: seedF,
            index: idx,
            label: `CUT #${idx + 1}`,
            box: Array.isArray(c?.box) ? c.box.slice(0, 4) : null,
            detail: c?.box ? "region + bbox" : "cut point",
        });
    });
    (sel.objects || []).forEach((o, oi) => {
        if (o.polarity === "neg") {
            const pts = (o.points?.length || 0) + Object.values(o.keyframes || {}).reduce((a, m) => a + (m.points?.length || 0), 0);
            const boxes = (o.boxes?.length || 0) + Object.values(o.keyframes || {}).reduce((a, m) => a + (m.boxes?.length || 0), 0);
            const strokes = (o.strokes?.length || 0) + Object.values(o.keyframes || {}).reduce((a, m) => a + (m.strokes?.length || 0), 0);
            const parts = [];
            if (boxes) parts.push(`${boxes} box${boxes === 1 ? "" : "es"}`);
            if (pts) parts.push(`${pts} pt${pts === 1 ? "" : "s"}`);
            if (strokes) parts.push(`${strokes} stroke${strokes === 1 ? "" : "s"}`);
            out.push({
                kind: "neg_object",
                frame: seedF,
                objIndex: oi,
                label: o.label || `Exclude #${o.id}`,
                color: o.color || null,
                box: o.boxes?.[0]?.box ? o.boxes[0].box.slice(0, 4) : null,
                detail: parts.length ? parts.join(" · ") : "empty (− object)",
            });
            return;
        }
        const checkBoxes = (m, f) => {
            (m?.boxes || []).forEach((b, bi) => {
                if (b.label) return;
                out.push({
                    kind: "neg_box",
                    frame: f,
                    objIndex: oi,
                    boxIndex: bi,
                    label: `${o.label || "Subject"} Neg Box #${bi + 1}`,
                    box: Array.isArray(b.box) ? b.box.slice(0, 4) : null,
                    detail: `F${f} bbox`,
                });
            });
        };
        checkBoxes(o, seedF);
        for (const [k, m] of Object.entries(o.keyframes || {})) {
            const f = Number(k);
            if (Number.isFinite(f)) checkBoxes(m, f | 0);
        }
    });
    return out;
}

/** Remove one entry returned by listExcludeEntries(sel), returning a clean new selection. */
export function removeExcludeEntry(sel, entry) {
    if (!sel || !entry) return sel;
    if (entry.kind === "cut") {
        const cut = (sel.cut || []).filter((_, i) => i !== entry.index);
        return { ...sel, cut };
    }
    if (entry.kind === "neg_object") {
        return removeObject(sel, entry.objIndex);
    }
    if (entry.kind === "neg_box" && sel.objects?.[entry.objIndex]) {
        const objects = sel.objects.map(cloneObj);
        const o = objects[entry.objIndex];
        const m = (entry.frame | 0) === (sel.frame | 0) ? o : o.keyframes?.[String(entry.frame | 0)];
        if (m?.boxes) m.boxes.splice(entry.boxIndex, 1);
        return { ...sel, objects };
    }
    return sel;
}

/** Remove the nearest point or box corner/centre of any object on ``frame`` within ``radius`` (plate units). */
export function removeNearestMark(sel, frame, x, y, radius = 0.035, aspect = 1) {
    if (!sel?.objects) return { sel, removed: null };
    const sx = aspect >= 1 ? 1 : aspect, sy = aspect >= 1 ? 1 / aspect : 1;
    const dist = (px, py) => Math.hypot((px - x) * sx, (py - y) * sy);
    let best = null;
    sel.objects.forEach((o, oi) => {
        const m = marksOn(sel, o, frame);
        (m.points || []).forEach((p, i) => { const d = dist(p.x, p.y); if (d <= radius && (!best || d < best.d)) best = { oi, kind: "points", i, d }; });
        (m.boxes || []).forEach((b, i) => {
            const [x0, y0, x1, y1] = b.box;
            const inside = x >= x0 && x <= x1 && y >= y0 && y <= y1;
            const d = inside ? 0.5 * radius : Infinity;
            if (d <= radius && (!best || d < best.d)) best = { oi, kind: "boxes", i, d };
        });
    });
    if (!best) return { sel, removed: null };
    const objects = sel.objects.map(cloneObj);
    const m = marksOn({ ...sel, objects }, objects[best.oi], frame);
    m[best.kind].splice(best.i, 1);
    return { sel: { ...sel, objects }, removed: best.kind === "points" ? "point" : "box" };
}

/** A new object chip (polarity "pos" or "neg"), made active. Ids are unique and never 1 (the Subject). */
export function addObject(sel, polarity = "pos", label = "") {
    const s = withMarks(sel);
    const id = Math.max(1, ...s.objects.map((o) => o.id | 0)) + 1;
    const objects = [...s.objects.map(cloneObj), { id, label: label || `Object ${id}`, polarity, points: [], boxes: [], strokes: [], keyframes: {} }];
    return { ...s, objects, active: objects.length - 1 };
}

export function setActive(sel, index) {
    const s = withMarks(sel);
    return { ...s, active: Math.max(0, Math.min(s.objects.length - 1, index | 0)) };
}

/** Flip an object's polarity (the Subject chip stays positive). */
export function togglePolarity(sel, index) {
    const s = withMarks(sel);
    if ((index | 0) === 0) return s;
    const objects = s.objects.map(cloneObj);
    const o = objects[index | 0];
    if (o) o.polarity = o.polarity === "pos" ? "neg" : "pos";
    return { ...s, objects };
}

export function removeObject(sel, index) {
    const s = withMarks(sel);
    if ((index | 0) === 0) return s;
    const objects = s.objects.map(cloneObj).filter((_o, i) => i !== (index | 0));
    return { ...s, objects, active: Math.min(s.active, objects.length - 1) };
}

/** A box handle (corner) under (x, y) within ``tol`` plate units: {oi, bi, corner: 0..3} or null. */
export function handleAt(sel, frame, x, y, tol) {
    if (!sel?.objects) return null;
    for (let oi = sel.objects.length - 1; oi >= 0; oi -= 1) {
        const m = marksOn(sel, sel.objects[oi], frame);
        for (let bi = (m.boxes || []).length - 1; bi >= 0; bi -= 1) {
            const [x0, y0, x1, y1] = m.boxes[bi].box;
            const cs = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
            for (let c = 0; c < 4; c += 1) {
                if (Math.abs(cs[c][0] - x) <= tol && Math.abs(cs[c][1] - y) <= tol) return { oi, bi, corner: c };
            }
        }
    }
    return null;
}

/** The box with one corner moved to (x, y) (corners: 0 TL, 1 TR, 2 BR, 3 BL); normalised so x0<x1, y0<y1. */
export function resizeBox(box, corner, x, y) {
    let [x0, y0, x1, y1] = box;
    if (corner === 0) { x0 = x; y0 = y; } else if (corner === 1) { x1 = x; y0 = y; }
    else if (corner === 2) { x1 = x; y1 = y; } else { x0 = x; y1 = y; }
    return normBox([x0, y0, x1, y1]);
}

export function normBox([x0, y0, x1, y1]) {
    const c = (v) => Math.min(1, Math.max(0, v));
    return [c(Math.min(x0, x1)), c(Math.min(y0, y1)), c(Math.max(x0, x1)), c(Math.max(y0, y1))];
}

export function setBox(sel, frame, oi, bi, box) {
    const objects = sel.objects.map(cloneObj);
    const m = marksOn({ ...sel, objects }, objects[oi], frame);
    m.boxes[bi] = { ...m.boxes[bi], box: normBox(box) };
    return { ...sel, objects };
}

/** A drawn stroke, thinned (points closer than ``minStep`` plate units dropped), as a picks v2 stroke. */
export function makeStroke(mode, pts, { r = 0.02, soft = 0, closed = false, minStep = 0.002 } = {}) {
    const out = [];
    for (const p of pts) {
        const last = out[out.length - 1];
        if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) >= minStep) out.push([r5(p[0]), r5(p[1])]);
    }
    const s = { mode, r: r5(r), soft: r5(soft), pts: out };
    if (closed) s.closed = true;
    return s;
}

/** Brush size (px of the plate) and softness (0..100, brush_core) -> picks stroke r (share of the short side) and
 *  soft (0..1). */
export function strokeRadius(sizePx, softPct, plateW, plateH) {
    return { r: Math.max(0, (sizePx / 2) / Math.max(1, Math.min(plateW, plateH))), soft: Math.min(1, Math.max(0, softPct / 100)) };
}

// ── serialisation ───────────────────────────────────────────────────────────────────────────────────────────────

const r5 = (v) => Math.round(v * 1e5) / 1e5;

function marksOut(m) {
    const o = {};
    if (m.points?.length) o.points = m.points.map((p) => ({ x: r5(p.x), y: r5(p.y), label: p.label ? 1 : 0 }));
    if (m.boxes?.length) o.boxes = m.boxes.map((b) => ({ box: b.box.map(r5), label: b.label ? 1 : 0 }));
    if (m.strokes?.length) o.strokes = m.strokes;
    return o;
}

/** The node's `picks` JSON: v1 (core.js toPicks, byte-identical to before) when no v2 feature is used, else v2. */
export function serialisePicks(sel, meta = {}) {
    if (!hasSelection(sel)) return "";
    if (!usesV2(sel)) return toPicks(sel, meta);
    const objects = [];
    const subj = sel.objects?.[0] || subjectObject();
    // object 1 = the v1 subject (point, adds, cuts, box) + the Subject chip's marks
    const subjName = (sel.subject?.label && sel.subject.label !== "color" && sel.subject.label !== "clicked")
        ? sel.subject.label
        : (subj.label || sel.subject?.label || "");
    const o1 = { id: 1, label: subjName, polarity: "pos", ...marksOut(subj) };
    const hasCutRegions = Array.isArray(meta.cutRegions) && meta.cutRegions.length > 0;
    if (sel.subject) {
        const pts = [{ x: r5(sel.subject.x), y: r5(sel.subject.y), label: 1 },
            ...(sel.add || []).map((m) => ({ x: r5(m.x), y: r5(m.y), label: 1 })),
            // When cut_regions are tracked as separate guarded Multiplex objects (P0CUT), never also dump them as
            // Object-1 negative points (which collapsed SAM on Frame 0).
            ...(hasCutRegions ? [] : (sel.cut || []).map((m) => ({ x: r5(m.x), y: r5(m.y), label: 0 })))];
        o1.points = [...pts, ...(o1.points || [])];
        if (sel.subject.box) o1.boxes = [{ box: sel.subject.box.map(r5), label: 1 }, ...(o1.boxes || [])];
    } else {
        const extraPts = [
            ...(sel.add || []).map((m) => ({ x: r5(m.x), y: r5(m.y), label: 1 })),
            ...(hasCutRegions ? [] : (sel.cut || []).map((m) => ({ x: r5(m.x), y: r5(m.y), label: 0 }))),
        ];
        if (extraPts.length) o1.points = [...(o1.points || []), ...extraPts];
    }
    const kf1 = {};
    for (const [k, m] of Object.entries(subj.keyframes || {})) if (hasMarks(m)) kf1[k] = marksOut(m);
    if (Object.keys(kf1).length) o1.keyframes = kf1;
    objects.push(o1);
    let next = Math.max(1, ...(sel.objects || []).map((o) => o.id | 0)) + 1;
    for (const o of (sel.objects || []).slice(1)) {
        if (!objHasMarks(o)) continue;
        const out = { id: o.id, label: o.label || "", polarity: o.polarity === "neg" ? "neg" : "pos", ...marksOut(o) };
        const kf = {};
        for (const [k, m] of Object.entries(o.keyframes || {})) if (hasMarks(m)) kf[k] = marksOut(m);
        if (Object.keys(kf).length) out.keyframes = kf;
        objects.push(out);
    }
    for (const m of sel.excluded || []) {
        const e = { id: next++, label: m.label || "", polarity: "neg", points: [{ x: r5(m.x), y: r5(m.y), label: 1 }] };
        objects.push(e);
    }
    const p = { v: 2, frame: sel.frame | 0, text: String(meta.text || ""), model: String(meta.model || ""), objects };
    if (meta.plate) p.plate = { frames: meta.plate.frames | 0, w: meta.plate.w | 0, h: meta.plate.h | 0 };
    if (meta.range) p.range = { start: meta.range.start | 0, count: meta.range.count | 0 };
    if (meta.heroMask?.mask && meta.heroMask.w && meta.heroMask.h) {
        const rle = encodeMaskRle(meta.heroMask.mask, meta.heroMask.w, meta.heroMask.h);
        if (rle) {
            p.hero_mask = rle;
            if (meta.seedFromHero === true) p.seed_from_hero = true;
        }
    } else if (meta.rawHeroMask && meta.rawHeroMask.w && meta.rawHeroMask.h && Array.isArray(meta.rawHeroMask.runs)) {
        p.hero_mask = meta.rawHeroMask;
        if (meta.seedFromHero === true) p.seed_from_hero = true;
    }
    if (hasCutRegions) p.cut_regions = meta.cutRegions;
    return JSON.stringify(p);
}

/** A picks v2 string back into a selection (all marks on chips + restored cut_regions & hero_mask), or null. */
export function fromPicksV2(text) {
    let d;
    try { d = JSON.parse(text); } catch (_e) { return null; }
    if (!d || d.v !== 2 || !Array.isArray(d.objects)) return null;
    const ok = (p) => p && Number.isFinite(p.x) && Number.isFinite(p.y);
    const marks = (m) => ({
        points: (m?.points || []).filter(ok).map((p) => ({ x: p.x, y: p.y, label: p.label === 0 ? 0 : 1 })),
        boxes: (m?.boxes || []).filter((b) => Array.isArray(b?.box) && b.box.length === 4).map((b) => ({ box: b.box.slice(), label: b.label === 0 ? 0 : 1 })),
        strokes: (m?.strokes || []).filter((s) => Array.isArray(s?.pts)).map((s) => ({ ...s, pts: s.pts.map((q) => q.slice()) })),
    });
    const sel = emptySelection(d.frame | 0);
    sel.objects = d.objects.map((o, i) => {
        const kf = {};
        for (const [k, m] of Object.entries(o.keyframes || {})) kf[k] = marks(m);
        return { id: i === 0 ? 1 : (o.id | 0) || i + 1, label: o.label || (i === 0 ? "Subject" : `Object ${o.id}`),
            polarity: i === 0 ? "pos" : (o.polarity === "neg" ? "neg" : "pos"), ...marks(o), keyframes: kf };
    });
    if (!sel.objects.length) sel.objects = [subjectObject()];
    sel.cut = restoreCutRegions(d.cut, d.cut_regions);
    if (d.hero_mask && d.hero_mask.w && d.hero_mask.h && Array.isArray(d.hero_mask.runs)) {
        sel._savedHeroMask = d.hero_mask;
        sel._savedSeedFromHero = !!d.seed_from_hero;
    }
    sel.active = 0;
    return { sel, text: String(d.text || ""), model: String(d.model || ""), plate: d.plate || null };
}

// ── the live look of a matte (grow / feather / invert) on a proxy ───────────────────────────────────────────────

/** Proxy size: the longest side at most ``max`` (1024), aspect kept. */
export function proxySize(w, h, max = PREVIEW_MAX) {
    const s = Math.min(1, max / Math.max(1, w, h));
    return { w: Math.max(1, Math.round(w * s)), h: Math.max(1, Math.round(h * s)) };
}

/** Running max (or min) of width 2r+1 along rows or columns, by doubling reaches: O(n log r). */
function runningExt(src, w, h, r, horizontal, useMax) {
    let cur = Float32Array.from(src);
    let reach = 0;
    const pick = useMax ? Math.max : Math.min;
    let step = 1;
    while (reach < r) {
        const s = Math.min(step, r - reach);
        const nxt = new Float32Array(cur.length);
        for (let y = 0; y < h; y += 1) {
            for (let x = 0; x < w; x += 1) {
                const i = y * w + x;
                let v = cur[i];
                if (horizontal) {
                    if (x - s >= 0) v = pick(v, cur[i - s]);
                    if (x + s < w) v = pick(v, cur[i + s]);
                } else {
                    if (y - s >= 0) v = pick(v, cur[i - s * w]);
                    if (y + s < h) v = pick(v, cur[i + s * w]);
                }
                nxt[i] = v;
            }
        }
        cur = nxt;
        reach += s;
        step *= 2;
    }
    return cur;
}

/** Grow (> 0) or shrink (< 0) by |px| pixels: a square max / min filter, separable. */
export function growMatte(a, w, h, px) {
    const r = Math.round(Math.abs(px));
    if (!r) return Float32Array.from(a);
    const up = px > 0;
    return runningExt(runningExt(a, w, h, r, true, up), w, h, r, false, up);
}

/** Box blur of radius r, three passes (close to a Gaussian). */
export function featherMatte(a, w, h, r) {
    r = Math.round(r);
    if (r <= 0) return Float32Array.from(a);
    let cur = Float32Array.from(a);
    const pass = (src, horizontal) => {
        const out = new Float32Array(src.length);
        const n = horizontal ? w : h, m = horizontal ? h : w;
        for (let j = 0; j < m; j += 1) {
            let acc = 0;
            const at = (i) => src[horizontal ? j * w + i : i * w + j];
            for (let i = -r; i <= r; i += 1) acc += at(Math.min(n - 1, Math.max(0, i)));
            for (let i = 0; i < n; i += 1) {
                out[horizontal ? j * w + i : i * w + j] = acc / (2 * r + 1);
                acc += at(Math.min(n - 1, i + r + 1)) - at(Math.max(0, i - r));
            }
        }
        return out;
    };
    for (let k = 0; k < 3; k += 1) cur = pass(pass(cur, true), false);
    return cur;
}

/** The look of a matte (0..1 floats): grow, then feather, then invert. */
export function lookMatte(a, w, h, { grow = 0, feather = 0, invert = false } = {}) {
    let m = growMatte(a, w, h, grow);
    m = featherMatte(m, w, h, feather);
    if (invert) for (let i = 0; i < m.length; i += 1) m[i] = 1 - m[i];
    return m;
}


// ── L9.429 wave 3 (owner 2026-12-04): "Scan frame" - on a click only, never on hover (hover-scope stays off) ──────
/** The everyday things one Scan asks Detect about, one word each (Detect runs the words one after another, so the
 *  list is short: a scan costs about one Find per word). */
export const SCAN_WORDS = ["person", "face", "hair", "hand", "clothing", "bag", "animal", "vehicle", "furniture",
    "plant", "sign"];

/** The Find text a scan sends: the words, comma-separated (Detect's own format). */
export function scanText(words = SCAN_WORDS) {
    return words.map((w) => String(w).trim()).filter(Boolean).join(", ");
}

function overlapIoU(a, b) {
    if (!a?.mask || !b?.mask || a.mask.length !== b.mask.length) return 0;
    let both = 0, either = 0;
    for (let i = 0; i < a.mask.length; i++) {
        const x = a.mask[i] ? 1 : 0, y = b.mask[i] ? 1 : 0;
        both += x & y;
        either += x | y;
    }
    return either ? both / either : 0;
}

/** A scan's candidates to pick from: strongest first, and a candidate that is the same region as a stronger one
 *  (IoU >= ``same``, e.g. "person" and "clothing" both returning the whole person) left out. Ids are kept. */
export function scanCandidates(objects, same = 0.9) {
    const sorted = [...(objects || [])].sort((p, q) => (q.score || 0) - (p.score || 0));
    const kept = [];
    for (const o of sorted) {
        if (!kept.some((k) => overlapIoU(k, o) >= same)) kept.push(o);
    }
    return kept;
}

/** The status line after a scan. */
export function scanSummary(objects, max = 6) {
    const n = (objects || []).length;
    if (!n) return "Scan found nothing on this frame. Type what to find, or click the subject.";
    const names = objects.slice(0, max).map((o) => `${o.label} ${Math.round((o.score || 0) * 100)}%`).join(", ");
    return `Scan: ${n} candidate${n === 1 ? "" : "s"} - ${names}${n > max ? ", ..." : ""}. Click one to pick it.`;
}

/** Keyframes (frame numbers with marks, any object) that lie outside frames start .. start + count - 1. */
export function keyframesOutside(sel, start, count) {
    const lo = Number(start) | 0, hi = lo + Math.max(0, Number(count) | 0);
    const out = new Set();
    for (const o of sel?.objects || []) {
        for (const [k, m] of Object.entries(o?.keyframes || {})) {
            const f = Number(k);
            if (Number.isFinite(f) && hasMarks(m) && (f < lo || f >= hi)) out.add(f);
        }
    }
    return [...out].sort((a, b) => a - b);
}

/** What a render's result says about keyframes (payload.keyframes from the Viewer Result helper), or "". With the
 *  selection, a keyframe outside the rendered frames is named too (L9.443): the preview never reaches it, so it
 *  cannot re-prompt there - before, the status said nothing and the keyframe looked ignored. */
export function keyframeNote(result, sel = null) {
    const used = result?.keyframes?.used || [];
    let note = used.length ? ` Keyframe${used.length === 1 ? "" : "s"} ${used.join(", ")} re-prompted the tracker.` : "";
    if (sel && result && Number.isFinite(Number(result.start)) && Number(result.count) > 0) {
        const out = keyframesOutside(sel, result.start, result.count);
        // short on purpose: the status line is one line at the default node width (the full text is its tooltip)
        if (out.length) note += ` Keyframe${out.length > 1 ? "s" : ""} ${out.join(", ")} not used: outside the preview (lengthen it).`;
    }
    return note;
}
