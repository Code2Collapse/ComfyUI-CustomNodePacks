let __c2cLazyExtDef = null;
/**
 * c2c_mask_placement_studio.js — Match-Move & Relative Animation Studio Window for MaskPlacementMEC (L9.537).
 *
 * Wired directly to L9.537 backend:
 *   - Widgets: `track_points` ("quad (as before)"|"1-point"|"2-point"|"4-point"),
 *              `track_points_json` ("[[x,y], ...]"), `track_window_px` (7..201),
 *              `animation_keys_json` ("[{frame, dx, dy, scale, rot, ease}, ...]")
 *   - Route:   `POST /c2c/mask_placement/track_preview` (local only, /interrupt stoppable)
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { openEditor, createWindowViewState, createTrackHealthStrip } from "../c2c_ui/editor.js";
import { section, selectRow, sliderRow, button } from "../c2c_ui/components.js";

const EXT_NAME = "C2C.MaskPlacementMatchMove";
const NODE_TYPE = "MaskPlacementMEC";
const STYLE_ID = "c2c-mp-studio-v1";

const MODE_COUNTS = { "1-point": 1, "2-point": 2, "4-point": 4 };

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-mp-stage{display:flex;flex-direction:column;width:100%;height:100%;gap:8px;padding:10px;box-sizing:border-box;min-height:0}
.c2c-mp-view{flex:1 1 auto;min-height:0;position:relative;display:flex;align-items:center;justify-content:center;
  border-radius:8px;border:1px solid var(--cu-edge,#2e2c61);background:#05060e;overflow:hidden;cursor:crosshair}
.c2c-mp-img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none;pointer-events:none}
.c2c-mp-pin{position:absolute;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;
  border:2px solid #3dd68c;background:rgba(61,214,140,.22);color:#fff;font:700 9px/14px var(--cu-font-mono,monospace);
  text-align:center;box-shadow:0 0 6px rgba(0,0,0,.85);pointer-events:none}
.c2c-mp-empty{color:var(--cu-ink-dim,#9c99cc);font:12px/1.45 var(--cu-font-ui,sans-serif);text-align:center;padding:24px;max-width:420px}
.c2c-mp-list{display:flex;flex-direction:column;gap:4px;max-height:130px;overflow:auto;padding:6px;border-radius:5px;
  border:1px solid var(--cu-edge,#2e2c61);background:var(--cu-ground,#07081a);font:11px var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#bab7db)}
.c2c-mp-kf{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:3px 6px;border-radius:4px;
  background:var(--cu-sunken,#0a0b20);border:1px solid color-mix(in srgb,var(--cu-edge,#2e2c61) 70%,transparent)}
.c2c-mp-grid2{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.c2c-mp-num{width:100%;padding:4px 6px;border-radius:4px;border:1px solid var(--cu-edge,#2e2c61);
  background:var(--cu-ground,#07081a);color:var(--cu-ink,#eceaf8);font:11px var(--cu-font-mono,monospace);box-sizing:border-box}
`;
    document.head.appendChild(s);
}

function parseJsonArr(text) {
    try {
        const v = JSON.parse(String(text || "").trim() || "[]");
        return Array.isArray(v) ? v : [];
    } catch (_e) { return []; }
}

export function openMaskPlacementStudio(node) {
    ensureStyles();
    const getW = (name) => (node.widgets || []).find((w) => w?.name === name);
    const setW = (name, val) => {
        const w = getW(name);
        if (!w) return;
        w.value = val;
        w.callback?.(val);
        node.setDirtyCanvas?.(true, true);
    };

    const viewState = createWindowViewState(node, { windowMode: "floating", clipKey: "" });
    const st = viewState.read();

    let ed = null;
    let pts = parseJsonArr(getW("track_points_json")?.value);
    let animKeys = parseJsonArr(getW("animation_keys_json")?.value);

    const previewImgObj = Array.isArray(node.imgs) && node.imgs.length ? node.imgs[0] : null;
    const imgSrc = previewImgObj?.src || "";

    const centre = document.createElement("div");
    centre.className = "c2c-mp-stage";

    const view = document.createElement("div");
    view.className = "c2c-mp-view";
    const img = document.createElement("img");
    img.className = "c2c-mp-img";
    if (imgSrc) img.src = imgSrc;
    else img.hidden = true;

    const pinLayer = document.createElement("div");
    pinLayer.style.cssText = "position:absolute; inset:0; pointer-events:none;";

    const empty = document.createElement("div");
    empty.className = "c2c-mp-empty";
    empty.hidden = !!imgSrc;
    empty.textContent = "Run MaskPlacementMEC once to show the anchor plate here, then click 1, 2, or 4 track points on the surface you want the element locked to.";

    view.append(img, pinLayer, empty);

    const healthStrip = createTrackHealthStrip({});
    centre.append(view, healthStrip.el);

    const ptsBox = document.createElement("div");
    ptsBox.className = "c2c-mp-list";
    const kfBox = document.createElement("div");
    kfBox.className = "c2c-mp-list";

    const syncPoints = () => {
        setW("track_points_json", pts.length ? JSON.stringify(pts) : "");
        const mode = String(getW("track_points")?.value || "quad (as before)");
        const need = MODE_COUNTS[mode] || 0;
        ptsBox.textContent = pts.length
            ? pts.map((p, i) => `P${i + 1}: (${Math.round(p[0])}, ${Math.round(p[1])})`).join("\n")
            : (need ? `Click ${need} point(s) on the preview (${mode}).` : "Using quad mode (switch to 1/2/4-point to pick track points).");
        pinLayer.replaceChildren();
        if (!img.hidden && img.naturalWidth > 0 && img.naturalHeight > 0) {
            const vRect = view.getBoundingClientRect();
            const iRect = img.getBoundingClientRect();
            const ox = iRect.left - vRect.left;
            const oy = iRect.top - vRect.top;
            for (let i = 0; i < pts.length; i++) {
                const [x, y] = pts[i];
                const pin = document.createElement("div");
                pin.className = "c2c-mp-pin";
                pin.textContent = String(i + 1);
                pin.style.left = `${ox + (x / img.naturalWidth) * iRect.width}px`;
                pin.style.top = `${oy + (y / img.naturalHeight) * iRect.height}px`;
                pinLayer.appendChild(pin);
            }
        }
    };

    const syncKeys = () => {
        animKeys.sort((a, b) => Number(a.frame || 0) - Number(b.frame || 0));
        setW("animation_keys_json", animKeys.length ? JSON.stringify(animKeys) : "");
        kfBox.replaceChildren();
        if (!animKeys.length) {
            kfBox.textContent = "No relative animation keys (pure camera/surface track).";
            return;
        }
        for (let i = 0; i < animKeys.length; i++) {
            const k = animKeys[i];
            const row = document.createElement("div");
            row.className = "c2c-mp-kf";
            const txt = document.createElement("span");
            txt.textContent = `F${k.frame}: dx=${k.dx ?? 0} dy=${k.dy ?? 0} s=${k.scale ?? 1} r=${k.rot ?? 0}°`;
            const del = document.createElement("button");
            del.type = "button";
            del.textContent = "×";
            del.style.cssText = "border:0; background:transparent; color:#ff6b81; cursor:pointer; font-weight:700;";
            del.addEventListener("click", () => { animKeys.splice(i, 1); syncKeys(); ed?.setDirty(true); });
            row.append(txt, del);
            kfBox.appendChild(row);
        }
    };

    img.addEventListener("load", syncPoints);
    view.addEventListener("pointerdown", (e) => {
        if (img.hidden || !img.naturalWidth || !img.naturalHeight) return;
        if (e.button === 2) {
            if (pts.length) { pts.pop(); syncPoints(); ed?.setDirty(true); }
            return;
        }
        if (e.button !== 0) return;
        const mode = String(getW("track_points")?.value || "quad (as before)");
        const maxPts = MODE_COUNTS[mode] || 4;
        const r = img.getBoundingClientRect();
        if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) return;
        const px = Math.round(((e.clientX - r.left) / r.width) * img.naturalWidth);
        const py = Math.round(((e.clientY - r.top) / r.height) * img.naturalHeight);
        if (pts.length >= maxPts) pts.shift();
        pts.push([px, py]);
        syncPoints();
        ed?.setDirty(true);
    });
    view.addEventListener("contextmenu", (e) => e.preventDefault());

    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:10px;";

    const modeW = getW("track_points");
    const modeOpts = Array.isArray(modeW?.options?.values)
        ? modeW.options.values
        : ["quad (as before)", "1-point", "2-point", "4-point"];
    const modeRow = selectRow("Track Mode", {
        options: modeOpts.map((v) => ({ value: String(v), label: String(v) })),
        value: String(modeW?.value || modeOpts[0]),
        onChange: (v) => {
            setW("track_points", v);
            const lim = MODE_COUNTS[v];
            if (lim && pts.length > lim) pts = pts.slice(0, lim);
            syncPoints();
            ed?.setDirty(true);
        },
    });

    const winW = getW("track_window_px");
    const winRow = sliderRow("LK Window (px)", {
        min: 7, max: 201, step: 2, value: Number(winW?.value ?? 31),
        onChange: (v) => { setW("track_window_px", Math.round(v)); ed?.setDirty(true); },
    });

    const ptBtns = document.createElement("div");
    ptBtns.className = "c2c-mp-grid2";
    ptBtns.append(
        button("Undo Pt", { onClick: () => { if (pts.length) { pts.pop(); syncPoints(); ed?.setDirty(true); } } }),
        button("Clear Pts", { danger: true, onClick: () => { pts = []; syncPoints(); ed?.setDirty(true); } }),
    );

    // Relative animation keyframe adder
    const kfFrame = document.createElement("input"); kfFrame.type = "number"; kfFrame.className = "c2c-mp-num"; kfFrame.placeholder = "Frame"; kfFrame.value = "0";
    const kfDx = document.createElement("input"); kfDx.type = "number"; kfDx.className = "c2c-mp-num"; kfDx.placeholder = "dx px"; kfDx.value = "0";
    const kfDy = document.createElement("input"); kfDy.type = "number"; kfDy.className = "c2c-mp-num"; kfDy.placeholder = "dy px"; kfDy.value = "0";
    const kfScale = document.createElement("input"); kfScale.type = "number"; kfScale.step = "0.05"; kfScale.className = "c2c-mp-num"; kfScale.placeholder = "scale"; kfScale.value = "1.0";
    const kfRot = document.createElement("input"); kfRot.type = "number"; kfRot.step = "1"; kfRot.className = "c2c-mp-num"; kfRot.placeholder = "rot °"; kfRot.value = "0";

    const kfInputs = document.createElement("div");
    kfInputs.className = "c2c-mp-grid2";
    kfInputs.append(kfFrame, kfScale, kfDx, kfDy, kfRot);

    const addKfBtn = button("+ Add Relative Key", {
        primary: true,
        onClick: () => {
            const f = Math.max(0, Math.round(Number(kfFrame.value) || 0));
            animKeys = animKeys.filter((x) => Number(x.frame) !== f);
            animKeys.push({
                frame: f,
                dx: Number(kfDx.value) || 0,
                dy: Number(kfDy.value) || 0,
                scale: Number(kfScale.value) || 1.0,
                rot: Number(kfRot.value) || 0,
                ease: "ease_in_out",
            });
            syncKeys();
            ed?.setDirty(true);
        },
    });

    const clearKfBtn = button("Clear Keys", {
        onClick: () => { animKeys = []; syncKeys(); ed?.setDirty(true); },
    });

    right.append(
        section("1 · Planar / Point Match-Move", modeRow, winRow, ptsBox, ptBtns),
        section("2 · Relative Animation Keys", kfInputs, addKfBtn, kfBox, clearKfBtn),
    );

    ed = openEditor({
        title: `${node.title || "Mask Placement"} — Match-Move & Animation Studio`,
        node,
        centre,
        right,
        windowMode: st.windowMode || "floating",
        hints: ["Left-click: Place track point (1/2/4-pt)", "Right-click: Undo point", "F: Fullscreen", "Esc: Close"],
        onUndo: () => { if (pts.length) { pts.pop(); syncPoints(); ed?.setDirty(true); } },
        onResize: syncPoints,
        onSave: () => true,
        onClose: () => {
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
        },
    });
    requestAnimationFrame(() => { syncPoints(); syncKeys(); });
}

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    (__c2cLazyExtDef = {
        name: EXT_NAME,
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (nodeData?.name !== NODE_TYPE) return;
            const origMenu = nodeType.prototype.getExtraMenuOptions;
            nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
                const r = origMenu?.apply(this, arguments);
                options?.push?.({
                    content: "Open Match-Move & Animation Studio (1/2/4-Point)",
                    callback: () => openMaskPlacementStudio(this),
                });
                return r;
            };
        },
        nodeCreated(node) {
            if (node?.comfyClass !== NODE_TYPE) return;
            setTimeout(() => {
                if (!node.graph && !node.widgets) return;
                if (node.widgets?.some((w) => w?.name === "c2c_open_matchmove_studio")) return;
                const w = node.addWidget("button", "Match-Move Studio", null, () => openMaskPlacementStudio(node), { serialize: false });
                if (w) { w.name = "c2c_open_matchmove_studio"; w.label = "Match-Move Studio"; w.serialize = false; }
                node.setDirtyCanvas?.(true, true);
            }, 80);
        },
    });
}
export const extensionDef = __c2cLazyExtDef;
