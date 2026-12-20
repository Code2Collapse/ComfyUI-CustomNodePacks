/**
 * C2C Snap Alignment Lines (AusBoss+ Canvas UX)
 * Draws magnetic alignment guide lines (left, right, center-X, top, bottom, center-Y) while dragging nodes
 * on the LiteGraph canvas and softly snaps within SNAP_PX. Hold Alt to disable snapping temporarily.
 */
import { app } from "../../scripts/app.js";

const SETTING = "c2c.canvas.snapLines";
const SNAP_PX = 8;
const GUIDE_COLOR = "rgba(155, 92, 255, 0.85)";
const GUIDE_GLOW = "rgba(155, 92, 255, 0.25)";

let activeGuides = []; // [{ axis: "x"|"y", pos: number, min: number, max: number }]

function enabled() {
    try { return app?.ui?.settings?.getSettingValue?.(SETTING) !== false; } catch (_e) { return true; }
}

function nodeBox(n) {
    const x = n.pos[0], y = n.pos[1];
    const w = n.size?.[0] || 180;
    const th = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    const h = n.flags?.collapsed ? th : (n.size?.[1] || 80);
    return { x, y, w, h, cx: x + w * 0.5, cy: y + h * 0.5, r: x + w, b: y + h };
}

function installSnapHooks() {
    const canvas = app?.canvas;
    if (!canvas || canvas.__c2cSnapLinesInstalled) return;
    canvas.__c2cSnapLinesInstalled = true;

    const origDrawFront = canvas.onDrawForeground;
    canvas.onDrawForeground = function (ctx) {
        const res = origDrawFront?.apply(this, arguments);
        if (!activeGuides.length || !enabled()) return res;
        ctx.save();
        const scale = Math.max(0.15, this.ds?.scale || 1);
        ctx.lineWidth = 1.5 / scale;
        ctx.strokeStyle = GUIDE_COLOR;
        ctx.shadowColor = GUIDE_GLOW;
        ctx.shadowBlur = 6 / scale;
        ctx.setLineDash([6 / scale, 4 / scale]);
        for (const g of activeGuides) {
            ctx.beginPath();
            if (g.axis === "x") {
                ctx.moveTo(g.pos, g.min - 24);
                ctx.lineTo(g.pos, g.max + 24);
            } else {
                ctx.moveTo(g.min - 24, g.pos);
                ctx.lineTo(g.max + 24, g.pos);
            }
            ctx.stroke();
        }
        ctx.restore();
        return res;
    };

    const origMove = canvas.processMouseMove;
    if (typeof origMove === "function") {
        canvas.processMouseMove = function (e) {
            const res = origMove.apply(this, arguments);
            activeGuides = [];
            if (!enabled() || e?.altKey || !this.dragging_canvas && !this.node_dragged) return res;
            const dragged = this.node_dragged;
            if (!dragged || !this.graph) return res;
            const selected = new Set(Object.values(this.selected_nodes || {}));
            selected.add(dragged);
            const others = (this.graph._nodes || this.graph.nodes || []).filter((n) => n && !selected.has(n));
            if (!others.length) return res;

            const db = nodeBox(dragged);
            let bestDx = Infinity, snapXGuide = null;
            let bestDy = Infinity, snapYGuide = null;

            for (const o of others) {
                const ob = nodeBox(o);
                const xPairs = [
                    [db.x, ob.x], [db.x, ob.r], [db.r, ob.x], [db.r, ob.r], [db.cx, ob.cx],
                ];
                for (const [a, b] of xPairs) {
                    const diff = b - a;
                    if (Math.abs(diff) <= SNAP_PX && Math.abs(diff) < Math.abs(bestDx)) {
                        bestDx = diff;
                        snapXGuide = { axis: "x", pos: b, min: Math.min(db.y, ob.y), max: Math.max(db.b, ob.b) };
                    }
                }
                const yPairs = [
                    [db.y, ob.y], [db.y, ob.b], [db.b, ob.y], [db.b, ob.b], [db.cy, ob.cy],
                ];
                for (const [a, b] of yPairs) {
                    const diff = b - a;
                    if (Math.abs(diff) <= SNAP_PX && Math.abs(diff) < Math.abs(bestDy)) {
                        bestDy = diff;
                        snapYGuide = { axis: "y", pos: b, min: Math.min(db.x, ob.x), max: Math.max(db.r, ob.r) };
                    }
                }
            }

            if (snapXGuide) {
                for (const n of selected) n.pos[0] += bestDx;
                activeGuides.push(snapXGuide);
            }
            if (snapYGuide) {
                for (const n of selected) n.pos[1] += bestDy;
                activeGuides.push(snapYGuide);
            }
            return res;
        };
    }

    const origUp = canvas.processMouseUp;
    if (typeof origUp === "function") {
        canvas.processMouseUp = function () {
            if (activeGuides.length) {
                activeGuides = [];
                this.setDirty?.(true, true);
            }
            return origUp.apply(this, arguments);
        };
    }
}

app.registerExtension({
    name: "C2C.SnapLines",
    settings: [
        {
            id: SETTING,
            name: "C2C › Canvas › Magnetic snap alignment guides",
            category: ["C2C", "Canvas", SETTING],
            tooltip: "Show Lone-Wolf violet alignment guides and softly snap nodes while dragging (hold Alt to bypass).",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        installSnapHooks();
        setTimeout(installSnapHooks, 800);
    },
});
