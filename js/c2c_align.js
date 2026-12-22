/**
 * c2c_align.js — C2C Align: smart align commands, distribute, equal size, drag guides.
 *
 * On/off and options (L9.509): one master switch (c2c.align.enabled) plus separate switches for the guide lines, the
 * snapping and the shortcuts. The pointer listeners and the canvas draw hook exist only while lines or snapping are
 * on; everything else runs on a click or a key. Options live in Settings > C2C > Align & guides and in the options
 * card (OmniPill > Align, or right-click the canvas > C2C Align > Options).
 */
import { app } from "../../scripts/app.js";
import {
    smartAlign,
    alignUnits,
    distribute,
    equalSize,
    snapMove,
    unionRect,
    nodeRect,
    nodePosFromRect,
    groupRect,
    nodeTitleHeight,
    gridOffset,
} from "./c2c_align_core.js";
import {
    OPTIONS, SNAP_MODES, BYPASS_KEYS, GUIDE_COLORS, RANGES, defaults, clean,
    snapActive, linesActive, dragActive as dragWorkActive, bypassHeld, stateText, CORE_GUIDES, coreGuidesOn,
} from "./lazy/c2c_align_config.mjs";
import { openAlignCard, refreshAlignCard } from "./lazy/c2c_align_card.mjs";
import { C2COmniBar } from "./c2c_omnibar.js";
import { C } from "./_c2c_theme.js";
import { toast } from "./lazy/c2c_ui_kit.mjs";

const CMD = {
    SMART: "C2C.Align.Smart",
    LEFT: "C2C.Align.Left",
    RIGHT: "C2C.Align.Right",
    TOP: "C2C.Align.Top",
    BOTTOM: "C2C.Align.Bottom",
    CENTER_X: "C2C.Align.CenterX",
    CENTER_Y: "C2C.Align.CenterY",
    DIST_H: "C2C.Align.DistributeH",
    DIST_V: "C2C.Align.DistributeV",
    EQ_W: "C2C.Align.EqualWidth",
    EQ_H: "C2C.Align.EqualHeight",
    TOGGLE_GUIDES: "C2C.Align.ToggleGuides",
    TOGGLE_SNAP: "C2C.Align.ToggleSnap",
    TOGGLE_ALL: "C2C.Align.ToggleFeature",
    OPTIONS: "C2C.Align.Options",
};

/** Live copy of the settings. Filled in setup() and by each setting's onChange (the frontend calls onChange before it
 *  stores the value, so the new value is taken from the argument, never read back). */
const _cfg = { ...defaults(), coreGuides: false };
let _ready = false;

function setting(id, fallback) {
    try { return app.ui?.settings?.getSettingValue?.(id, fallback); }
    catch { return fallback; }
}

async function saveOption(key, value) {
    const id = OPTIONS[key][0];
    try {
        const st = app.extensionManager?.setting;
        if (st?.set) await st.set(id, value);
        else app.ui?.settings?.setSettingValue?.(id, value);
    } catch (err) { console.warn("[C2C Align] could not save", id, err); }
}

function optionChanged(key, value) {
    _cfg[key] = clean(key, value);
    if (_ready) applyConfig();
}

/** The frontend's own smart guides (1.61.13 and newer): follow their switch, whoever turns it. An older frontend has no
 *  such setting, so nothing changes there. */
function syncCoreGuides() {
    const on = coreGuidesOn((id) => setting(id, undefined));
    if (on === _cfg.coreGuides) return;
    _cfg.coreGuides = on;
    if (_ready) applyConfig();
}

function watchCoreGuides() {
    syncCoreGuides();
    // the event is sent before or after the value is stored, depending on the frontend
    const later = () => setTimeout(syncCoreGuides, 0);
    for (const id of [CORE_GUIDES.id, CORE_GUIDES.gridId]) app.ui?.settings?.addEventListener?.(`${id}.change`, later);
}

/** "Use the C2C guides": turns the frontend's own ones off. */
async function takeOverGuides() {
    try { await app.extensionManager?.setting?.set?.(CORE_GUIDES.id, false); }
    catch (err) { console.warn("[C2C Align] could not change", CORE_GUIDES.id, err); }
    syncCoreGuides();
}

let _swapKeyHeld = false;
function isTypingTarget(t) {
    const tag = String(t?.tagName || "").toUpperCase();
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || !!t?.isContentEditable;
}
function onSwapKeyDown(e) {
    if (e.ctrlKey || e.metaKey || e.altKey || isTypingTarget(e.target)) return;
    if (String(e.key || "").toLowerCase() === "s") {
        _swapKeyHeld = true;
        if (_drag) {
            _drag.swapHeld = true;
            _drag.last = null;
            if (_writeRaf) { cancelAnimationFrame(_writeRaf); _writeRaf = 0; _pendingWrite = null; }
            if (_guides.length) {
                _guides = [];
                try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
            }
        }
    }
}
function onSwapKeyUp(e) {
    if (!e || String(e.key || "").toLowerCase() === "s") _swapKeyHeld = false;
}
function onSwapBlur() { _swapKeyHeld = false; }

/** Attach or detach the drag work to match the options, then refresh the pill and an open card. */
function applyConfig() {
    const want = dragWorkActive(_cfg);
    if (want !== _listening) {
        const set = want ? "addEventListener" : "removeEventListener";
        window[set]("pointerdown", onPointerDown, { capture: true, passive: true });
        window[set]("pointermove", onPointerMove, { passive: true });
        window[set]("pointerup", onPointerUp, { passive: true });
        window[set]("pointercancel", onPointerUp, { passive: true });
        window[set]("keydown", onSwapKeyDown, { capture: true, passive: true });
        window[set]("keyup", onSwapKeyUp, { capture: true, passive: true });
        window[set]("blur", onSwapBlur, { passive: true });
        _listening = want;
        if (!want) { _swapKeyHeld = false; abandonDrag(); }
    }
    if (want) hookDraw(); else unhookDraw();
    syncPill();
    refreshAlignCard();
}
let _listening = false;

function lgOpts() {
    const LG = window.LiteGraph ?? {};
    return { noTitle: LG.NO_TITLE ?? 1, titleHeight: LG.NODE_TITLE_HEIGHT ?? 30 };
}

// Duck-typed on purpose. node.pos is a typed-array view in this frontend, not
// an Array (Array.isArray was false for every node, so every command silently
// did nothing), and class names are not a contract across frontend builds.
function isGroup(item) {
    return !!item && typeof item.recomputeInsideNodes === "function" && "_children" in item;
}

function isReroute(item) {
    return !!item && ("posInternal" in item || "linkIds" in item) && !isGroup(item);
}

function isNode(item) {
    return !!item && !isGroup(item) && !isReroute(item)
        && item.pos?.length >= 2 && item.size?.length >= 2 && typeof item.computeSize === "function";
}

function unitKey(item) {
    return isGroup(item) ? `g:${item.id}` : `n:${item.id}`;
}

function rectOf(item) {
    if (isGroup(item)) return groupRect(item);
    return nodeRect(item, lgOpts());
}

function groupContainsNode(group, node) {
    try { group.recomputeInsideNodes?.(); } catch { /* ignore */ }
    const kids = group._nodes ?? group._children ?? group.children ?? [];
    return kids.includes?.(node) ?? kids.some?.((c) => c === node);
}

/** @param {boolean} withGroups false: a selected group is not a unit (its selected nodes still are) */
function collectUnits(withGroups = _cfg.groups) {
    const canvas = app.canvas;
    if (!canvas?.selectedItems?.size) return [];

    const selected = Array.from(canvas.selectedItems).filter((i) => withGroups || !isGroup(i));
    const selectedGroups = selected.filter(isGroup);
    const units = [];

    for (const item of selected) {
        if (isReroute(item)) continue;
        if (!isGroup(item) && !isNode(item)) continue;
        if (item.pinned) continue;
        if (isNode(item) && selectedGroups.some((g) => groupContainsNode(g, item))) continue;
        if (isGroup(item)) {
            try { item.recomputeInsideNodes?.(); } catch { /* ignore */ }
        }
        const r = rectOf(item);
        units.push({
            id: unitKey(item),
            x: r.x, y: r.y, w: r.w, h: r.h,
            ref: item,
        });
    }
    return units;
}

function unitsToRects(units) {
    return units.map(({ id, x, y, w, h }) => ({ id, x, y, w, h }));
}

/** Move a group and everything inside it. `_children` already holds every
 *  descendant (nested groups' nodes included), so one flat pass moves each
 *  item once. Nodes go through the pos setter (layout store); groups and
 *  reroutes through move(..., skipChildren). */
function groupKids(group) {
    try { group.recomputeInsideNodes?.(); } catch { /* ignore */ }
    return Array.from(group._children ?? group.children ?? []);
}

/** Move a group and its members. During a drag pass the members frozen at drag start: recomputing them
 *  after the group has moved swept in nodes that only overlapped its new position (A9 probe: dragging a group
 *  also dragged a node lying half outside it). */
function moveGroupDeep(group, dx, dy, frozenKids = null) {
    if (!dx && !dy) return;
    const kids = frozenKids ?? groupKids(group);
    group.move(dx, dy, true);
    for (const c of kids) {
        if (c?.pinned) continue;
        if (isNode(c)) c.pos = [c.pos[0] + dx, c.pos[1] + dy];
        else if (typeof c?.move === "function") c.move(dx, dy, true);
    }
}

function applyMoves(units, moves) {
    const byId = new Map(moves.map((m) => [m.id, m]));
    for (const u of units) {
        const m = byId.get(u.id);
        if (!m || (!m.dx && !m.dy)) continue;
        const item = u.ref;
        if (isGroup(item)) moveGroupDeep(item, m.dx, m.dy);
        else item.pos = [item.pos[0] + m.dx, item.pos[1] + m.dy];
    }
}

function applyEqualSizes(units, sizes) {
    const byId = new Map(sizes.map((s) => [s.id, s]));
    const opts = lgOpts();
    for (const u of units) {
        const s = byId.get(u.id);
        if (!s) continue;
        const item = u.ref;
        if (isGroup(item)) {
            if (item.size?.length >= 2) item.size = [s.w, s.h];   // typed view, not an Array
        } else {
            const titleH = nodeTitleHeight(item, opts);
            const collapsed = !!item.flags?.collapsed;
            const bodyH = collapsed ? 0 : Math.max(0, s.h - titleH);
            const w = collapsed ? (item._collapsed_width ?? s.w) : s.w;
            const size = [w, collapsed ? (item.size?.[1] ?? 0) : bodyH];
            if (typeof item.setSize === "function") item.setSize(size);
            else if (item.size?.length >= 2) item.size = size;
        }
    }
}

function changeTracker() {
    return app.extensionManager?.workflow?.activeWorkflow?.changeTracker ?? null;
}

/** One undo step. The tracker's "before" is whatever it captured last, which
 *  may predate edits made without a key or mouse event - so capture it here
 *  first, then again after the change. */
function withUndo(fn) {
    const graph = (app.canvas?.graph ?? app.graph);
    if (!graph) return;
    const ct = changeTracker();
    try { ct?.captureCanvasState?.(); } catch { /* ignore */ }
    try { graph.beforeChange?.(); } catch { /* ignore */ }
    try { fn(); } finally {
        try { graph.afterChange?.(); } catch { /* ignore */ }
        try { ct?.captureCanvasState?.(); } catch { /* ignore */ }
        try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
    }
}

function runAlign(mode) {
    const units = collectUnits();
    if (units.length < 2) return;
    const rects = unitsToRects(units);
    let result;
    if (mode === "smart") result = smartAlign(rects, { minGap: _cfg.minGap });
    else if (mode === "distH") result = distribute(rects, "x", { minGap: _cfg.minGap });
    else if (mode === "distV") result = distribute(rects, "y", { minGap: _cfg.minGap });
    else result = alignUnits(rects, mode);
    withUndo(() => applyMoves(units, result.moves));
}

function runEqual(dim) {
    const units = collectUnits();
    if (!units.length) return;
    const sizes = equalSize(unitsToRects(units), dim);
    withUndo(() => applyEqualSizes(units, sizes));
}

/** Toggles say what is on now: the key used to change a setting with nothing on screen to show for it. */
async function toggleOption(key, value) {
    await saveOption(key, value);
    toast("C2C Align", stateText(_cfg).text, "info", 2500);
}

function toggleGuides() {
    return toggleOption("guides", !_cfg.guides);
}

function toggleSnap() {
    return toggleOption("snap", snapActive({ ..._cfg, coreGuides: false }) ? "never" : _cfg.guides ? "guides" : "always");
}

function toggleFeature() {
    return toggleOption("enabled", !_cfg.enabled);
}

/** The frontend runs a keybinding's command inside the key event. Enter is the command palette's "run" key. */
function fromShortcut() {
    const e = window.event;
    return e?.type === "keydown" && e.key !== "Enter";
}

/** Every align command goes through here: off = it does nothing; shortcuts off = only its key does nothing. */
function gated(fn) {
    return () => {
        const key = fromShortcut();
        if (!_cfg.enabled) {
            if (!key) toast("C2C Align is off", "Turn it on in the C2C menu (top bar) > Align, or in Settings > C2C.", "info", 4000);
            return undefined;
        }
        return key && !_cfg.shortcuts ? undefined : fn();
    };
}

function vueDraggingFlag() {
    const ls = app.extensionManager?.layoutStore
        ?? window.comfyAPI?.layoutStore;
    const flag = ls?.isDraggingVueNodes;
    if (flag && typeof flag === "object" && "value" in flag) return !!flag.value;
    return !!flag;
}

function classicDragging() {
    const c = app.canvas;
    return !!(c?.state?.draggingItems ?? c?.isDragging);
}

function pointerToGraph(e) {
    const canvas = app.canvas;
    if (!canvas) return { x: 0, y: 0 };
    if (typeof canvas.convertEventToCanvasOffset === "function") {
        const p = canvas.convertEventToCanvasOffset(e);
        return { x: p[0], y: p[1] };
    }
    const r = canvas.canvas.getBoundingClientRect();
    const ds = canvas.ds;
    return {
        x: (e.clientX - r.left) / ds.scale - ds.offset[0] / ds.scale,
        y: (e.clientY - r.top) / ds.scale - ds.offset[1] / ds.scale,
    };
}

function visibleGraphBounds() {
    const canvas = app.canvas;
    if (!canvas?.ds) return null;
    const ds = canvas.ds;
    const el = canvas.canvas;
    const w = el.clientWidth / ds.scale;
    const h = el.clientHeight / ds.scale;
    return {
        x: -ds.offset[0] / ds.scale,
        y: -ds.offset[1] / ds.scale,
        w, h,
    };
}

function rectsOverlap(a, b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}

function collectGroupDescendantKeys(group, excluded) {
    try { group.recomputeInsideNodes?.(); } catch { /* ignore */ }
    const kids = group._nodes ?? group._children ?? group.children ?? [];
    for (const child of kids) {
        if (isGroup(child)) {
            excluded.add(unitKey(child));
            collectGroupDescendantKeys(child, excluded);
        } else if (isNode(child)) {
            excluded.add(unitKey(child));
        }
    }
}

function excludedTargetKeys(movingUnits) {
    const excluded = new Set(movingUnits.map((u) => u.id));
    for (const u of movingUnits) {
        if (isGroup(u.ref)) collectGroupDescendantKeys(u.ref, excluded);
    }
    return excluded;
}

function collectTargetRects(movingUnits) {
    const vis = visibleGraphBounds();
    const excluded = excludedTargetKeys(movingUnits);
    const out = [];
    const graph = (app.canvas?.graph ?? app.graph);
    if (!graph) return out;

    const tryAdd = (item) => {
        if (!item) return;
        const key = unitKey(item);
        if (excluded.has(key)) return;
        if (!isNode(item) && !(isGroup(item) && _cfg.groups)) return;
        const r = rectOf(item);
        const rect = { id: key, x: r.x, y: r.y, w: r.w, h: r.h };
        if (vis && !rectsOverlap(rect, vis)) return;
        out.push(rect);
    };

    for (const n of graph._nodes ?? []) tryAdd(n);
    for (const g of graph._groups ?? []) tryAdd(g);
    return out;
}

function isLgNodeHeaderTarget(target, clientY) {
    const el = target?.closest?.(".lg-node");
    if (!el) return false;
    const titleH = window.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    const rect = el.getBoundingClientRect();
    return (clientY - rect.top) <= titleH + 2;
}

/** @type {null | { pointerId: number, ox: number, oy: number, units: object[] | null, starts: Map<string,{x:number,y:number,w:number,h:number}>, targets: object[], vueHeader: boolean, moved: boolean, beforeChangeDone: boolean }} */
let _drag = null;
/** @type {object[]} */
let _guides = [];

function clearDrag() {
    if (_writeRaf) { cancelAnimationFrame(_writeRaf); _writeRaf = 0; _pendingWrite = null; }
    _drag = null;
    _guides = [];
    try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
}

/** The feature was switched off in the middle of a drag: close the undo step and forget the drag. */
function abandonDrag() {
    if (_drag?.beforeChangeDone) { try { (_drag.graph ?? app.canvas?.graph ?? app.graph)?.afterChange?.(); } catch { /* ignore */ } }
    if (_drag || _guides.length) clearDrag();
}

function setUnitAbsolute(u, x, y) {
    const item = u.ref;
    if (isGroup(item)) {
        const cur = groupRect(item);
        const dx = x - cur.x;
        const dy = y - cur.y;
        if (!dx && !dy) return;
        moveGroupDeep(item, dx, dy, u.kids ?? null);
    } else {
        const titleH = nodeTitleHeight(item, lgOpts());
        const pos = nodePosFromRect({ x, y, w: u.w, h: u.h }, titleH);
        if (item.pos[0] === pos[0] && item.pos[1] === pos[1]) return;
        item.pos = pos;
    }
    u.x = x;
    u.y = y;
}

function onGraphSurface(target) {
    const c = app.canvas?.canvas;
    return !!target && (target === c || !!target.closest?.(".lg-node"));
}

function snapshotPositions() {
    const snap = new Map();
    const graph = (app.canvas?.graph ?? app.graph);
    for (const n of graph?._nodes ?? []) snap.set(unitKey(n), rectOf(n));
    for (const g of graph?._groups ?? []) snap.set(unitKey(g), rectOf(g));
    return snap;
}

function itemUnderPointer(e, p) {
    const el = e.target?.closest?.(".lg-node[data-node-id]");
    const graph = (app.canvas?.graph ?? app.graph);
    if (el) return graph?.getNodeById?.(el.dataset.nodeId) ?? graph?.getNodeById?.(Number(el.dataset.nodeId)) ?? null;
    return graph?.getNodeOnPos?.(p.x, p.y) ?? graph?.getGroupOnPos?.(p.x, p.y) ?? null;
}

function onPointerDown(e) {
    if (e.button !== 0 || !onGraphSurface(e.target)) return;
    if (linesActive(_cfg)) checkDraw();
    const p = pointerToGraph(e);
    _drag = {
        graph: (app.canvas?.graph ?? app.graph),
        snapshot: snapshotPositions(),
        downItem: itemUnderPointer(e, p),
        pointerId: e.pointerId,
        ox: p.x,
        oy: p.y,
        units: null,
        starts: new Map(),
        targets: [],
        vueHeader: isLgNodeHeaderTarget(e.target, e.clientY),
        vueNode: !!e.target?.closest?.(".lg-node"),
        // Alt+drag is core's duplicate: core drags the CLONE. The node under the pointer is the original and
        // must stay where it is (A9: "alt duplicate getting stuck onto the og node").
        alt: !!e.altKey,
        swapHeld: _swapKeyHeld,
        moved: false,
        beforeChangeDone: false,
    };
}

function ensureDragStarted(totalDx, totalDy) {
    if (!_drag || _drag.starts.size || _drag.units) return;

    if (!_drag.units) {
        let units = collectUnits(true);
        // Dragging an unselected node moves that node alone.
        const down = _drag.alt ? null : _drag.downItem;
        if (down && (isNode(down) || isGroup(down)) && !down.pinned
            && !units.some((u) => u.ref === down)
            && !units.some((u) => isGroup(u.ref) && groupContainsNode(u.ref, down))) {
            const r = rectOf(down);
            units = [{ id: unitKey(down), x: r.x, y: r.y, w: r.w, h: r.h, ref: down }];
        }
        // "Include groups" off: a drag that carries a group is left alone. Correcting only its nodes would shift them
        // inside the group.
        if (!_cfg.groups && units.some((u) => isGroup(u.ref))) units = [];
        _drag.units = units;
        if (!_drag.units.length) return;
    }

    for (const u of _drag.units) {
        const r = rectOf(u.ref);
        if (isGroup(u.ref)) u.kids = groupKids(u.ref);   // membership as it was when the drag began
        u.x = r.x;
        u.y = r.y;
        u.w = r.w;
        u.h = r.h;
        // Where it was at pointerdown. (Current minus the pointer delta was
        // wrong in Nodes 2.0, which starts moving only after its own drag
        // threshold - the node got pinned in place.)
        const snap = _drag.snapshot?.get(u.id);
        _drag.starts.set(u.id, snap
            ? { x: snap.x, y: snap.y, w: r.w, h: r.h }
            : { x: r.x - totalDx, y: r.y - totalDy, w: r.w, h: r.h });
    }
    _drag.targets = collectTargetRects(_drag.units);
    if (!_drag.beforeChangeDone && snapActive(_cfg)) {
        _drag.beforeChangeDone = true;
        try { (_drag.graph ?? app.canvas?.graph ?? app.graph)?.beforeChange?.(); } catch { /* ignore */ }
    }
}

function dragActive(e) {
    if (!_drag || e.pointerId !== _drag.pointerId) return false;
    if (classicDragging()) return true;
    if (vueDraggingFlag()) return true;
    // A title press can also be a resize from a top corner: the node then changes place and size together. Only Alt+drag
    // (core moves a copy, this node stays) still goes by the way of the pointer.
    if (_drag.vueHeader && _drag.alt) {
        const p = pointerToGraph(e);
        const dx = (p.x - _drag.ox) * (app.canvas?.ds?.scale ?? 1);
        const dy = (p.y - _drag.oy) * (app.canvas?.ds?.scale ?? 1);
        if (Math.hypot(dx, dy) > 3) _drag.moved = true;
        return _drag.moved;
    }
    if (_drag.vueNode && !_drag.alt && !_drag.moved) _drag.moved = downNodeMoved();
    return _drag.moved;
}

/** Nodes 2.0: the press can be a slider, a text box or a resize corner. Only a node that has really moved, at the same
 *  size, is being dragged. Two pixels at least: the first step of a slow resize changes the size by less than one. */
function downNodeMoved() {
    const item = _drag.downItem;
    const was = item && _drag.snapshot.get(unitKey(item));
    if (!was) return false;
    const now = rectOf(item);
    return Math.hypot(now.x - was.x, now.y - was.y) * (app.canvas?.ds?.scale ?? 1) >= 2 && Math.abs(now.w - was.w) < 1 && Math.abs(now.h - was.h) < 1;
}

function onPointerMove(e) {
    if (!_drag || e.pointerId !== _drag.pointerId) return;

    if (_swapKeyHeld || _drag.swapHeld || bypassHeld(_cfg, e)) {
        if (_swapKeyHeld) _drag.swapHeld = true;
        releaseSnap(e);
        if (_guides.length) {
            _guides = [];
            try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
        }
        return;
    }

    if (!dragActive(e)) return;

    const canvas = app.canvas;
    const ds = canvas?.ds;
    if (!ds) return;

    const p = pointerToGraph(e);
    const totalDx = p.x - _drag.ox;
    const totalDy = p.y - _drag.oy;
    ensureDragStarted(totalDx, totalDy);
    if (!_drag.units?.length || !_drag.starts.size) return;

    const startRects = _drag.units.map((u) => {
        const s = _drag.starts.get(u.id);
        return { id: u.id, x: s.x + totalDx, y: s.y + totalDy, w: s.w, h: s.h };
    });
    const rawUnion = unionRect(startRects);
    const threshold = _cfg.snapPx / ds.scale;
    const hit = snapMove(rawUnion, _drag.targets, { threshold, equalSpacing: _cfg.equalSpacing });
    _guides = linesActive(_cfg) ? hit.guides : [];
    if (!snapActive(_cfg)) {
        try { canvas.setDirty?.(true, true); } catch { /* ignore */ }
        return;
    }
    let { dx, dy } = hit;
    const cell = _cfg.gridSnap ? gridSize() : 0;
    if (cell) {
        // the node under the pointer lands on the grid; the rest of the selection keeps its place beside it
        const lead = _drag.units.find((u) => u.ref === _drag.downItem) ?? _drag.units[0];
        const s = _drag.starts.get(lead.id);
        const titleH = isGroup(lead.ref) ? 0 : nodeTitleHeight(lead.ref, lgOpts());
        if (!hit.hitX) dx = gridOffset(s.x + totalDx, cell);
        if (!hit.hitY) dy = gridOffset(s.y + titleH + totalDy, cell);
    }

    const targetsNow = _drag.units.map((u) => {
        const s = _drag.starts.get(u.id);
        return [u, s.x + totalDx + dx, s.y + totalDy + dy];
    });
    _drag.last = targetsNow;
    applyDragPositions(targetsNow);
    try { canvas.setDirty?.(true, true); } catch { /* ignore */ }
}

/** ComfyUI's own grid size (Settings > Snap to grid size). */
function gridSize() {
    const v = +setting("Comfy.SnapToGrid.GridSize", window.LiteGraph?.CANVAS_GRID_SIZE ?? 10);
    return Number.isFinite(v) && v > 0 ? v : 10;
}

/** The pause key went down during a snapped drag: put the items back under the pointer once. LiteGraph adds each
 *  pointer step to the current position, so without this the last snap offset stayed for the rest of the drag.
 *  (Nodes 2.0 writes its own absolute position on the next move.) */
function releaseSnap(e) {
    if (!_drag?.last) return;
    _drag.last = null;
    if (_writeRaf) { cancelAnimationFrame(_writeRaf); _writeRaf = 0; _pendingWrite = null; }
    if (window.LiteGraph?.vueNodesMode) return;
    const p = pointerToGraph(e);
    for (const u of _drag.units ?? []) {
        const s = _drag.starts.get(u.id);
        if (s) setUnitAbsolute(u, s.x + p.x - _drag.ox, s.y + p.y - _drag.oy);
    }
}

/** Classic canvas: write now - LiteGraph moved the items synchronously in its
 *  own handler, which already ran. Nodes 2.0: Vue applies drag positions in
 *  its next animation frame, after this handler, and would overwrite ours;
 *  so write in a one-shot frame queued after Vue's (not a loop: one per move,
 *  coalesced). */
function applyDragPositions(list) {
    if (!window.LiteGraph?.vueNodesMode) {
        for (const [u, x, y] of list) setUnitAbsolute(u, x, y);
        return;
    }
    _pendingWrite = list;
    if (_writeRaf) return;
    _writeRaf = requestAnimationFrame(() => {
        _writeRaf = 0;
        const l = _pendingWrite;
        _pendingWrite = null;
        if (l) for (const [u, x, y] of l) setUnitAbsolute(u, x, y);
        try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
    });
}
let _writeRaf = 0;
let _pendingWrite = null;

function onPointerUp(e) {
    if (!_drag || e.pointerId !== _drag.pointerId) return;
    const last = _drag.last;
    const dragGraph = _drag.graph ?? (app.canvas?.graph ?? app.graph);
    const swapHeld = _swapKeyHeld || _drag.swapHeld;
    const vue = !!window.LiteGraph?.vueNodesMode;
    if (vue && last && !swapHeld && !bypassHeld(_cfg, e)) {
        // Vue commits its own (unsnapped) final position on release; put the
        // snapped one back after it, then close the undo step.
        // Guard against external node-swap/replace (e.g. KJNodes hold-'s' swap)
        // or subgraph navigation so we never stomp swapped positions.
        const began = _drag.beforeChangeDone;
        const releasePos = new Map(last.map(([u]) => [u, rectOf(u.ref)]));
        setTimeout(() => requestAnimationFrame(() => {
            if (_swapKeyHeld || (app.canvas?.graph ?? app.graph) !== dragGraph) {
                if (began) { try { dragGraph?.afterChange?.(); } catch { /* ignore */ } }
                return;
            }
            for (const [u, x, y] of last) {
                const item = u.ref;
                const alive = isGroup(item)
                    ? (dragGraph?._groups ?? []).includes(item)
                    : (dragGraph?._nodes ?? []).includes(item);
                if (!alive) continue;
                const cur = rectOf(item);
                const rel = releasePos.get(u);
                if (rel && Math.hypot(cur.x - rel.x, cur.y - rel.y) > 24) continue;
                setUnitAbsolute(u, x, y);
            }
            if (began) { try { dragGraph?.afterChange?.(); } catch { /* ignore */ } }
            try { changeTracker()?.captureCanvasState?.(); } catch { /* ignore */ }
            try { app.canvas?.setDirty?.(true, true); } catch { /* ignore */ }
        }), 0);
        clearDrag();
        return;
    }
    if (_drag.beforeChangeDone) {
        try { dragGraph?.afterChange?.(); } catch { /* ignore */ }
    }
    clearDrag();
}

function drawGuides(ctx, _visibleArea) {
    if (!_guides.length) return;
    const scale = app.canvas?.ds?.scale ?? 1;
    ctx.save();
    const color = C[_cfg.color] || C.mauve || "#b494ff";
    const snapping = snapActive(_cfg);
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = _cfg.thickness / scale;   // default 1.5: 1 px vanished on the dark canvas
    const fontSize = 11 / scale;
    const tick = 4 / scale;

    for (const g of _guides) {
        // lines only: faint while the node is near the line, full once it is on it
        ctx.globalAlpha = snapping || Math.abs(g.off ?? 0) * scale < 0.5 ? 1 : 0.55;
        if (g.kind === "align") {
            ctx.beginPath();
            if (g.axis === "x") {
                ctx.moveTo(g.at, g.from);
                ctx.lineTo(g.at, g.to);
                // end markers, so a short guide still reads as a guide
                ctx.moveTo(g.at - tick, g.from); ctx.lineTo(g.at + tick, g.from);
                ctx.moveTo(g.at - tick, g.to); ctx.lineTo(g.at + tick, g.to);
            } else {
                ctx.moveTo(g.from, g.at);
                ctx.lineTo(g.to, g.at);
                ctx.moveTo(g.from, g.at - tick); ctx.lineTo(g.from, g.at + tick);
                ctx.moveTo(g.to, g.at - tick); ctx.lineTo(g.to, g.at + tick);
            }
            ctx.stroke();
        } else if (g.kind === "spacing") {
            ctx.beginPath();
            if (g.axis === "x") {
                ctx.moveTo(g.from, g.at);
                ctx.lineTo(g.to, g.at);
            } else {
                ctx.moveTo(g.at, g.from);
                ctx.lineTo(g.at, g.to);
            }
            ctx.stroke();
            if (g.label != null) {
                const mx = g.axis === "x" ? (g.from + g.to) / 2 : g.at;
                const my = g.axis === "y" ? (g.from + g.to) / 2 : g.at;
                const text = String(Math.round(g.label));
                ctx.font = `${fontSize}px sans-serif`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(text, mx, my - 6 / scale);
            }
        }
    }
    ctx.restore();
}

/** Our link in the canvas's onDrawForeground chain. `on` = false makes it a plain pass-through. */
let _drawHook = null;

function hookDraw() {
    const canvas = app.canvas;
    if (!canvas) return;
    if (_drawHook?.canvas === canvas) { _drawHook.on = true; return; }
    const hook = { canvas, prev: canvas.onDrawForeground, on: true, fn: null };
    hook.fn = function (ctx, visibleArea) {
        hook.seen = true;
        if (typeof hook.prev === "function") hook.prev.call(this, ctx, visibleArea);
        if (hook.on && _guides.length) { try { drawGuides(ctx, visibleArea); } catch { /* ignore */ } }
    };
    canvas.onDrawForeground = hook.fn;
    _drawHook = hook;
}

/** No lines were seen once in the classic renderer (L9.509): another script can set onDrawForeground after us
 *  and did not call ours. So when another function sits on top, draw once and see whether ours still runs; if not, hook
 *  again. Once per change of that function, at the start of a drag. */
function checkDraw() {
    const canvas = app.canvas;
    const h = _drawHook;
    if (!canvas || !h) return;
    if (h.canvas !== canvas) { unhookDraw(); hookDraw(); return; }
    const top = canvas.onDrawForeground;
    if (top === h.fn || top === h.checked) return;
    h.seen = false;
    try { canvas.draw?.(true, true); } catch { /* ignore */ }
    if (h.seen) { h.checked = top; return; }
    h.on = false;
    _drawHook = null;
    hookDraw();
}

function unhookDraw() {
    if (!_drawHook) return;
    _drawHook.on = false;
    if (_drawHook.canvas.onDrawForeground === _drawHook.fn) {   // nobody chained on top of us: leave no trace
        _drawHook.canvas.onDrawForeground = _drawHook.prev;
        _drawHook = null;
    }
}

function menuEntries() {
    return [
        { content: "Smart align (auto)", callback: () => runAlign("smart") },
        null,
        { content: "Align left", callback: () => runAlign("left") },
        { content: "Align right", callback: () => runAlign("right") },
        { content: "Align top", callback: () => runAlign("top") },
        { content: "Align bottom", callback: () => runAlign("bottom") },
        { content: "Centre vertically (line)", callback: () => runAlign("centerX") },
        { content: "Centre horizontally (line)", callback: () => runAlign("centerY") },
        null,
        { content: "Distribute horizontally", callback: () => runAlign("distH") },
        { content: "Distribute vertically", callback: () => runAlign("distV") },
        null,
        { content: "Equal width", callback: () => runEqual("width") },
        { content: "Equal height", callback: () => runEqual("height") },
        null,
        ...switchEntries(),
    ];
}

function switchEntries() {
    return [
        { content: _cfg.guides ? "Guide lines: turn off" : "Guide lines: turn on", callback: () => toggleGuides() },
        { content: snapActive({ ..._cfg, coreGuides: false }) ? "Snapping: turn off" : "Snapping: turn on", callback: () => toggleSnap() },
        { content: "Turn C2C Align off", callback: () => toggleFeature() },
        { content: "Options...", callback: () => showCard() },
    ];
}

/** @param {boolean} always the canvas menu keeps one line, so the switch is reachable with nothing selected */
function alignSubmenu(always = false) {
    if (!_cfg.enabled) {
        return always ? [{ content: "C2C Align (off)", submenu: { options: [
            { content: "Turn C2C Align on", callback: () => toggleFeature() },
            { content: "Options...", callback: () => showCard() },
        ] } }] : [];
    }
    const n = collectUnits().length;
    if (n < 2) return always ? [{ content: "C2C Align", submenu: { options: switchEntries() } }] : [];
    return [{
        content: "C2C Align",
        submenu: { options: menuEntries() },
    }];
}

// ── options card + OmniPill ────────────────────────────────────────────────

function showCard(anchor = null) {
    openAlignCard({ cfg: _cfg, save: saveOption, takeOver: takeOverGuides, anchor: anchor ?? C2COmniBar.getPill?.()?.getBoundingClientRect?.() ?? null });
}

/** The "Align" pill in the C2C drop-down of the top bar: what is on at a glance, a click opens the options. */
let _pill = null;

function mountPill() {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "c2c-omnibar-slot-pill";
    const dot = document.createElement("span");
    dot.style.cssText = "width:7px;height:7px;border-radius:50%;box-sizing:border-box;flex-shrink:0;";
    const label = document.createElement("span");
    btn.append(dot, label);
    btn.addEventListener("click", () => {
        const at = C2COmniBar.getPill?.()?.getBoundingClientRect?.() ?? null;
        C2COmniBar.closePanel();
        showCard(at);
    });
    _pill = { btn, dot, label };
    C2COmniBar.register({ section: "tools", id: "c2c-align", order: 25, element: btn });
}

function syncPill() {
    if (!_pill) return;
    const { word, text } = stateText(_cfg);
    const busy = dragWorkActive(_cfg);
    _pill.label.textContent = `Align: ${word}`;
    _pill.dot.style.background = busy ? "var(--c2c-mauve)" : _cfg.enabled ? "var(--c2c-dim)" : "transparent";
    _pill.dot.style.border = _cfg.enabled ? "0" : "1px solid var(--c2c-dim)";
    _pill.btn.title = `${text} Click for the options.`;
    _pill.btn.setAttribute("aria-label", `C2C Align. ${text} Open the options.`);
}

/** One declarative Settings row. The frontend passes the new value to onChange. */
function row(key, name, type, tooltip, extra = {}) {
    const [id, defaultValue] = OPTIONS[key];
    return { id, name: `C2C › Align › ${name}`, type, defaultValue, tooltip, category: ["c2c", "Canvas", "Align"],
        onChange: (v) => optionChanged(key, v), ...extra };
}

app.registerExtension({
    name: "C2C.Align",
    settings: [
        row("enabled", "On", "boolean",
            "The whole feature: guide lines, snapping, align shortcuts and menu entries. Off leaves no drag listeners and no canvas drawing behind."),
        row("guides", "Smart guides while dragging", "boolean",
            "Show a line when the dragged node or group lines up with another one. Key: Alt+Shift+G. While ComfyUI's own smart guides are on (Settings > Lite Graph > Smart Guides), C2C stands back and they do this."),
        row("snap", "Snapping", "combo",
            "Pull the dragged node onto the line. 'Never' keeps the lines as a visual help only. While ComfyUI's own smart guides are on, they do the snapping and this waits.", { options: SNAP_MODES }),
        row("equalSpacing", "Equal-spacing guides", "boolean",
            "Also show and snap to equal gaps between neighbours."),
        row("snapPx", "Snap distance (screen px)", "number",
            "How close an edge or centre must be before a line shows and the node snaps.", { attrs: RANGES.snapPx }),
        row("gridSnap", "Snap to the canvas grid when no guide is near", "boolean",
            "Needs snapping on. Uses ComfyUI's own grid size setting."),
        row("bypassKey", "Key that pauses guides during a drag", "combo",
            "Shift always pauses them, because ComfyUI uses Shift for its own grid snap. Press Ctrl or Alt after the drag has started.",
            { options: BYPASS_KEYS }),
        row("color", "Guide colour", "combo", "Colours come from the C2C theme.", { options: GUIDE_COLORS }),
        row("thickness", "Guide thickness (screen px)", "number", "Line width of the guides.", { attrs: RANGES.thickness }),
        row("shortcuts", "Keyboard shortcuts", "boolean",
            "Alt+A, Alt+Shift+arrows and the other align keys. Off: the menu and the command palette still work."),
        row("groups", "Include groups", "boolean",
            "Off: groups are not lined up, are not snap targets, and a drag that carries a group is left alone."),
        row("minGap", "Minimum gap (graph units)", "number",
            "Smallest space that Smart align and Distribute leave between nodes.", { attrs: RANGES.minGap }),
    ],
    commands: [
        { id: CMD.SMART, label: "C2C: Smart align", function: gated(() => runAlign("smart")) },
        { id: CMD.LEFT, label: "C2C: Align left", function: gated(() => runAlign("left")) },
        { id: CMD.RIGHT, label: "C2C: Align right", function: gated(() => runAlign("right")) },
        { id: CMD.TOP, label: "C2C: Align top", function: gated(() => runAlign("top")) },
        { id: CMD.BOTTOM, label: "C2C: Align bottom", function: gated(() => runAlign("bottom")) },
        { id: CMD.CENTER_X, label: "C2C: Centre on vertical line", function: gated(() => runAlign("centerX")) },
        { id: CMD.CENTER_Y, label: "C2C: Centre on horizontal line", function: gated(() => runAlign("centerY")) },
        { id: CMD.DIST_H, label: "C2C: Distribute horizontally", function: gated(() => runAlign("distH")) },
        { id: CMD.DIST_V, label: "C2C: Distribute vertically", function: gated(() => runAlign("distV")) },
        { id: CMD.EQ_W, label: "C2C: Equal width", function: gated(() => runEqual("width")) },
        { id: CMD.EQ_H, label: "C2C: Equal height", function: gated(() => runEqual("height")) },
        { id: CMD.TOGGLE_GUIDES, label: "C2C: Toggle smart guides", function: gated(() => toggleGuides()) },
        { id: CMD.TOGGLE_SNAP, label: "C2C: Toggle align snapping", function: gated(() => toggleSnap()) },
        { id: CMD.TOGGLE_ALL, label: "C2C: Align on / off", function: () => toggleFeature() },
        { id: CMD.OPTIONS, label: "C2C: Align options", function: () => showCard() },
    ],
    keybindings: [
        { combo: { key: "a", alt: true }, commandId: CMD.SMART },
        { combo: { key: "ArrowLeft", alt: true, shift: true }, commandId: CMD.LEFT },
        { combo: { key: "ArrowRight", alt: true, shift: true }, commandId: CMD.RIGHT },
        { combo: { key: "ArrowUp", alt: true, shift: true }, commandId: CMD.TOP },
        { combo: { key: "ArrowDown", alt: true, shift: true }, commandId: CMD.BOTTOM },
        { combo: { key: "x", alt: true, shift: true }, commandId: CMD.CENTER_X },
        { combo: { key: "y", alt: true, shift: true }, commandId: CMD.CENTER_Y },
        { combo: { key: "h", alt: true, shift: true }, commandId: CMD.DIST_H },
        { combo: { key: "v", alt: true, shift: true }, commandId: CMD.DIST_V },
        { combo: { key: "g", alt: true, shift: true }, commandId: CMD.TOGGLE_GUIDES },
    ],
    getCanvasMenuItems() {
        return alignSubmenu(true);
    },
    getNodeMenuItems(_node) {
        return alignSubmenu();
    },
    getSelectionToolboxCommands() {
        if (!_cfg.enabled || collectUnits().length < 2) return [];
        return [CMD.SMART, CMD.DIST_H, CMD.DIST_V];
    },
    async setup() {
        for (const [key, [id, d]] of Object.entries(OPTIONS)) _cfg[key] = clean(key, setting(id, d));
        watchCoreGuides();
        _ready = true;
        mountPill();
        applyConfig();
    },
});
