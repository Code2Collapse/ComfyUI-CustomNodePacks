let __c2cLazyExtDef = null;
/**
 * c2c_image_suite.js — Lone-Wolf Obsidian + Deep Violet Interactive Studio UI
 * for the C2C Image & Fast-Mask Suite (13 nodes).
 *
 * Designed to surpass ComfyUI-AusBoss + ComfyUI-Pixaroma combined:
 *  - LoadImageC2C: Interactive HTML5 Crop/Rotate/Pad Canvas + Drag-and-Drop +
 *    Clipboard Paste (Ctrl+V) + Live-Searchable Visual Thumbnail Gallery +
 *    4-Edge Outpaint Pad Drag + 8-Handle Crop Box + Aspect Chips + Lightbox + HDR HUD.
 *  - ImageCropRotatePadC2C: Same interactive HTML5 Crop/Rotate/Pad Canvas on wired IMAGEs
 *    + live fill/divisible pills + output telemetry.
 *  - ImageResizeC2C: Cinema/AI/Social resolution presets + aspect chips + W↔H swap +
 *    ½×/2× scale + live proportional wireframe preview.
 *  - SaveImageC2C: Live output subfolder navigator (+ New Folder) + filename token chips +
 *    terminal path preview + one-click Copy Path + Format pills + thumbnail lightbox.
 *  - MaskByTouchC2C: Full interactive HTML5 Click/Box SAM 3 Studio Canvas (Left=+, Right=−,
 *    Shift+Drag=Box, instant live SAM 3 matte preview via /c2c/image_suite/touch_preview,
 *    Overlay/Matte/Cutout switcher, Undo/Clear — zero raw JSON editing!).
 *  - MaskByNameC2C: One-click VFX semantic tag chips + live violet matte preview + HUD.
 *  - ColorMatchC2C, KeepDetailC2C, RealignToSourceC2C, ImageToolboxC2C, EditLockC2C, LaMaInpaintC2C:
 *    Lone-Wolf one-click VFX preset bars.
 *
 * License: Apache-2.0
 */

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { ensureStyles } from "../c2c_ui/theme.js";
import { vueFitNodeHeight, vueSyncNodeWidgets } from "../_widget_visibility.js";
import { openLoadImageMaskStudio } from "./c2c_load_mask_studio.mjs";

const STYLE_ID = "c2c-image-suite-v6";

function ensureSuiteStyles() {
    ensureStyles();
    document.getElementById("c2c-image-suite-v3")?.remove();
    document.getElementById("c2c-image-suite-v4")?.remove();
    document.getElementById("c2c-image-suite-v5")?.remove();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-is{box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:6px;padding:2px 2px 4px;
  background:transparent;border:none;color:var(--cu-ink);
  font:12px/1.35 var(--cu-font-ui,system-ui,-apple-system,Segoe UI,sans-serif);user-select:none}
.c2c-is--fill{height:100%;overflow:hidden}
.c2c-is--card{padding:8px 9px;border-radius:9px;background:var(--cu-panel);
  border:1px solid rgba(225,29,72,.22)}
.c2c-is *{box-sizing:border-box}
.c2c-is__row{display:flex;align-items:center;gap:5px;flex-wrap:wrap;flex:none}
.c2c-is__row--nowrap{flex-wrap:nowrap}
.c2c-is__cap{font:600 11px/1 var(--cu-font-mono,ui-monospace,monospace);letter-spacing:.1em;text-transform:uppercase;
  color:var(--cu-ink-dim);padding:0 2px}
.c2c-is__btn{height:26px;padding:0 10px;border-radius:6px;border:1px solid rgba(255,255,255,.05);
  background:var(--cu-raised);color:var(--cu-ink);font:600 11px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;gap:4px;white-space:nowrap;
  transition:background .12s,color .12s,border-color .12s}
.c2c-is__btn:hover{background:color-mix(in srgb,var(--cu-raised) 80%,var(--cu-edge-strong));border-color:rgba(225,29,72,.45);color:var(--cu-on-accent)}
.c2c-is__btn--primary{background:rgba(225,29,72,.24);color:var(--cu-ink);border-color:rgba(225,29,72,.52)}
.c2c-is__btn--primary:hover{background:var(--cu-accent);color:var(--cu-on-accent)}
.c2c-is__btn--danger{background:rgba(255,42,75,.14);color:var(--cu-series-4);border-color:rgba(255,42,75,.32)}
.c2c-is__btn--danger:hover{background:var(--cu-danger);color:var(--cu-on-accent)}
.c2c-is__btn.is-on{background:var(--cu-accent);color:var(--cu-on-accent);font-weight:700}
.c2c-is__seg{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;gap:2px;padding:2px;border-radius:6px;
  background:var(--cu-raised);border:1px solid rgba(255,255,255,.05);flex:1 1 auto;min-width:0;height:26px}
.c2c-is__seg button{min-width:0;height:22px;padding:0 6px;border:none;border-radius:4px;
  background:transparent;color:var(--cu-ink-soft);font:600 11px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:background .12s,color .12s}
.c2c-is__seg button:hover{color:var(--cu-on-accent);background:rgba(225,29,72,.18)}
.c2c-is__seg button.is-on{background:var(--cu-accent);color:var(--cu-on-accent);font-weight:700}
.c2c-is__chips{display:flex;flex-wrap:wrap;gap:4px;flex:none}
.c2c-is__chip{height:23px;padding:0 8px;border-radius:6px;border:1px solid rgba(255,255,255,.05);
  background:var(--cu-raised);color:var(--cu-ink-soft);font:600 11px/1 var(--cu-font-mono,ui-monospace,monospace);
  cursor:pointer;display:inline-flex;align-items:center;gap:4px;transition:background .12s,color .12s,border-color .12s}
.c2c-is__chip:hover{background:color-mix(in srgb,var(--cu-raised) 80%,var(--cu-edge-strong));border-color:rgba(225,29,72,.5);color:var(--cu-on-accent)}
.c2c-is__chip.is-on{background:var(--cu-accent);color:var(--cu-on-accent);border-color:var(--cu-accent-hover);font-weight:700}
.c2c-is__chip--crimson{background:rgba(255,42,75,.16);color:var(--cu-series-4)}
.c2c-is__input,.c2c-is__select{flex:1 1 auto;min-width:0;height:26px;padding:0 9px;border-radius:6px;
  border:1px solid rgba(255,255,255,.05);background:var(--cu-raised);color:var(--cu-ink);
  font:500 11.5px/1 var(--cu-font-mono,ui-monospace,monospace);outline:none;transition:border-color .12s,background .12s}
.c2c-is__input:hover,.c2c-is__select:hover{background:color-mix(in srgb,var(--cu-raised) 82%,var(--cu-edge-strong))}
.c2c-is__input:focus,.c2c-is__select:focus{border-color:var(--cu-accent);background:var(--cu-panel)}
.c2c-is__select{cursor:pointer;font-family:var(--cu-font-ui,system-ui,sans-serif)}
.c2c-is__num{width:76px;min-width:64px;flex:1 1 68px;padding:0 4px;text-align:center;font-weight:600}
.c2c-is__stage{position:relative;flex:1 1 auto;min-height:220px;width:100%;border-radius:9px;overflow:hidden;
  border:1px solid rgba(225,29,72,.24);background:var(--cu-sunken);transition:border-color .15s,box-shadow .15s}
.c2c-is__stage.is-drop{border-color:var(--cu-danger);box-shadow:inset 0 0 0 2px rgba(255,42,75,.55)}
.c2c-is__stage canvas{width:100%;height:100%;display:block;touch-action:none}
.c2c-is__stage-tl,.c2c-is__stage-tr,.c2c-is__stage-bl{position:absolute;display:flex;align-items:center;gap:4px;z-index:3;pointer-events:none}
.c2c-is__stage-top{position:absolute;top:8px;left:8px;right:8px;z-index:3;pointer-events:none;
  display:flex;align-items:center;justify-content:space-between;gap:4px;flex-wrap:wrap}
.c2c-is__stage-grp{display:flex;align-items:center;gap:4px;flex-wrap:wrap;pointer-events:none}
.c2c-is__stage-tl{top:8px;left:8px}
.c2c-is__stage-tr{top:8px;right:8px}
.c2c-is__stage-bl{bottom:8px;left:8px}
.c2c-is__pill{pointer-events:auto;height:23px;padding:0 9px;border-radius:6px;
  border:1px solid rgba(255,255,255,.12);background:rgba(12,9,14,.86);backdrop-filter:blur(8px);
  color:var(--cu-ink);font:600 11px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;gap:4px;white-space:nowrap;
  transition:border-color .12s,background .12s,color .12s}
.c2c-is__pill:hover{border-color:rgba(255,42,75,.8);background:rgba(36,18,26,.94);color:var(--cu-on-accent)}
.c2c-is__pill--pri{border-color:rgba(225,29,72,.58);background:rgba(225,29,72,.22);color:var(--cu-ink)}
.c2c-is__pill--pri:hover{background:var(--cu-accent);color:var(--cu-on-accent);border-color:var(--cu-accent-hover)}
.c2c-is__pill--studio{border-color:rgba(253,164,175,.55);background:linear-gradient(135deg,var(--cu-accent),var(--cu-series-2));color:var(--cu-on-accent);box-shadow:0 0 12px rgba(225,29,72,.42)}
.c2c-is__pill--studio:hover{background:linear-gradient(135deg,var(--cu-danger),var(--cu-series-2));border-color:var(--cu-ink);color:var(--cu-on-accent)}
.c2c-is__pill--mask{border-color:rgba(251,113,133,.58);background:rgba(225,29,72,.26);color:var(--cu-ink)}
.c2c-is__pill--mask.is-off{border-color:rgba(255,255,255,.14);background:rgba(16,12,18,.8);color:var(--cu-ink-dim)}
.c2c-is__pill--danger:hover{border-color:var(--cu-danger);background:rgba(255,42,75,.28);color:var(--cu-series-4)}
.c2c-is__pill--seg{padding:2px;gap:2px;height:25px;border-radius:7px}
.c2c-is__pill--seg button{height:19px;padding:0 7px;border:0;border-radius:5px;background:transparent;
  color:var(--cu-ink-soft);font:600 11px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;transition:background .12s,color .12s}
.c2c-is__pill--seg button:hover{color:var(--cu-on-accent);background:rgba(225,29,72,.22)}
.c2c-is__pill--seg button.is-on{background:var(--cu-accent);color:var(--cu-on-accent);font-weight:700}
.c2c-is__drawer{display:flex;flex-direction:column;gap:6px;padding:7px 8px;border-radius:8px;
  background:var(--cu-panel);border:1px solid rgba(225,29,72,.18);flex:none}
.c2c-is__drawer[hidden]{display:none}
.c2c-is__hud{display:flex;flex-wrap:wrap;align-items:center;gap:5px;padding:4px 7px;border-radius:6px;
  background:var(--cu-panel);font:600 11px/1.25 var(--cu-font-mono,monospace);color:var(--cu-ink-soft);flex:none}
.c2c-is__hud-badge{padding:2px 6px;border-radius:5px;background:var(--cu-raised);color:var(--cu-ink)}
.c2c-is__hud-badge--violet{background:rgba(225,29,72,.24);color:var(--cu-ink)}
.c2c-is__hud-badge--hdr{background:rgba(255,42,75,.26);color:var(--cu-series-4)}
.c2c-is__hud-badge--warn{border:1px solid rgba(245,158,11,.55);background:rgba(245,158,11,.15);color:var(--cu-warn)}
.c2c-is__rot{display:flex;align-items:center;gap:6px;flex:none}
.c2c-is__rot input[type=range]{flex:1 1 auto;accent-color:var(--cu-accent);height:16px;cursor:pointer;min-width:48px}
.c2c-is__term{padding:7px 9px;border-radius:7px;background:var(--cu-sunken);border:1px solid rgba(225,29,72,.18);
  font:11px/1.35 var(--cu-font-mono,ui-monospace,monospace);overflow:hidden;flex:none}
.c2c-is__term-sub{color:var(--cu-ink-dim);font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-is__term-name{color:var(--cu-ink);font-size:12px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.c2c-is__term.is-saved .c2c-is__term-name{color:var(--cu-series-4)}
.c2c-is__thumb{width:100%;max-height:176px;object-fit:contain;display:block;border-radius:7px;
  border:1px solid rgba(225,29,72,.26);background:var(--cu-ground);cursor:zoom-in;flex:none}
.c2c-is__save-empty{width:100%;min-height:108px;border-radius:7px;border:1px dashed rgba(225,29,72,.26);
  background:var(--cu-sunken);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;
  color:var(--cu-ink-dim);font:500 11px/1.3 var(--cu-font-ui,system-ui,sans-serif);text-align:center;padding:12px;flex:none}
.c2c-is__save-empty[hidden]{display:none}
.c2c-is__save-empty b{color:var(--cu-ink);font:600 11px/1 var(--cu-font-mono,monospace);letter-spacing:.04em}
.c2c-is__res-stage{position:relative;height:152px;min-height:132px;flex:1 1 152px;width:100%;border-radius:8px;overflow:hidden;
  background:var(--cu-sunken);border:1px solid rgba(225,29,72,.22);user-select:none;touch-action:none}
.c2c-is__res-dots{position:absolute;inset:0;pointer-events:none;
  background-image:radial-gradient(rgba(255,214,224,.12) 1px,transparent 1px);background-size:18px 18px;background-position:center}
.c2c-is__res-rings{position:absolute;inset:0;pointer-events:none}
.c2c-is__res-readout{position:absolute;top:7px;left:9px;right:9px;z-index:2;display:flex;align-items:baseline;
  justify-content:space-between;gap:8px;pointer-events:none;white-space:nowrap}
.c2c-is__res-dims{font:700 13px/1 var(--cu-font-mono,monospace);color:var(--cu-ink)}
.c2c-is__res-meta{font:500 11px/1 var(--cu-font-mono,monospace);color:var(--cu-ink-soft)}
.c2c-is__res-rect{position:absolute;inset:20px 0 0;margin:auto;border:1.5px solid var(--cu-accent);
  background:rgba(225,29,72,.15);border-radius:3px;display:flex;align-items:center;justify-content:center}
.c2c-is__res-rlabel{font:600 11px/1 var(--cu-font-mono,monospace);color:var(--cu-ink);pointer-events:none}
.c2c-is__res-h{position:absolute;width:16px;height:16px;display:grid;place-items:center;border:0;background:transparent;padding:0}
.c2c-is__res-h::after{content:"";width:8px;height:8px;border-radius:2px;background:var(--cu-series-4);border:1px solid var(--cu-ground)}
.c2c-is__res-h.e{right:-8px;top:50%;margin-top:-8px;cursor:ew-resize}
.c2c-is__res-h.s{bottom:-8px;left:50%;margin-left:-8px;cursor:ns-resize}
.c2c-is__res-h.se{right:-8px;bottom:-8px;cursor:nwse-resize}
.c2c-is__popup{position:fixed;z-index:10050;width:380px;max-width:92vw;max-height:470px;display:flex;
  flex-direction:column;gap:7px;padding:9px;border-radius:10px;background:var(--cu-panel);
  border:1px solid rgba(225,29,72,.48);box-shadow:0 20px 56px rgba(0,0,0,.88);color:var(--cu-ink);
  font:12px/1.35 var(--cu-font-ui,system-ui,sans-serif)}
.c2c-is__gal-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;
  overflow-y:auto;max-height:348px;padding:2px}
.c2c-is__gal-card{display:flex;flex-direction:column;gap:3px;padding:4px;border-radius:7px;
  border:1px solid transparent;background:var(--cu-raised);cursor:pointer;text-align:left;color:var(--cu-ink);
  transition:border-color .12s,background .12s,transform .1s}
.c2c-is__gal-card:hover{border-color:var(--cu-accent);background:color-mix(in srgb,var(--cu-raised) 78%,var(--cu-edge-strong));transform:translateY(-1px)}
.c2c-is__gal-card img{width:100%;height:76px;object-fit:cover;border-radius:5px;background:var(--cu-ground)}
.c2c-is__gal-name{font:600 11px/1.2 var(--cu-font-mono,monospace);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-is__gal-meta{font:500 11px/1 var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
.c2c-is__folder-list{display:flex;flex-direction:column;gap:2px;overflow-y:auto;max-height:280px}
.c2c-is__folder-item{display:flex;align-items:center;justify-content:space-between;width:100%;
  padding:6px 9px;border:none;border-radius:6px;background:transparent;color:var(--cu-ink);
  font:12px/1.25 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;text-align:left}
.c2c-is__folder-item:hover{background:color-mix(in srgb,var(--cu-raised) 78%,var(--cu-edge-strong));color:var(--cu-on-accent)}
.c2c-is__lightbox{position:fixed;inset:0;z-index:10080;background:rgba(6,4,8,.94);
  backdrop-filter:blur(8px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:24px}
.c2c-is__lightbox img{max-width:94vw;max-height:84vh;object-fit:contain;border-radius:9px;
  border:1px solid rgba(225,29,72,.5);box-shadow:0 24px 80px rgba(0,0,0,.9)}
.c2c-is__lightbox-bar{display:flex;align-items:center;gap:10px;padding:7px 13px;border-radius:8px;
  background:var(--cu-panel);border:1px solid rgba(225,29,72,.38);color:var(--cu-ink);font:600 11.5px var(--cu-font-mono,monospace)}
`;
    document.head.appendChild(s);
}

// ── Shared Helpers ───────────────────────────────────────────────────────────────────────────

const getW = (node, name) => node?.widgets?.find((w) => w?.name === name) ?? null;

function setW(node, name, val) {
    const w = getW(node, name);
    if (!w) return false;
    if (w.value === val) return false;
    w.value = val;
    try { w.callback?.(val, app.canvas, node); } catch (_e) { /* ignore */ }
    node.setDirtyCanvas?.(true, true);
    return true;
}

function numW(node, name, fallback = 0) {
    const v = Number(getW(node, name)?.value);
    return Number.isFinite(v) ? v : fallback;
}

function watchW(node, name, fn) {
    const w = getW(node, name);
    if (!w) return;
    w.__c2cIsWatchers ??= [];
    w.__c2cIsWatchers.push(fn);
    if (w.__c2cIsWrapped) return;
    w.__c2cIsWrapped = true;
    const orig = w.callback;
    w.callback = function (...args) {
        const r = orig?.apply(this, args);
        for (const cb of w.__c2cIsWatchers) {
            try { cb(this.value); } catch (_e) { /* ignore */ }
        }
        return r;
    };
}

function hasProtoAccessor(obj, name) {
    for (let p = Object.getPrototypeOf(obj); p; p = Object.getPrototypeOf(p)) {
        const d = Object.getOwnPropertyDescriptor(p, name);
        if (d) return !!(d.get || d.set);
    }
    return false;
}

function hideRawWidget(w) {
    if (!w) return;
    // AusBoss-grade non-destructive hide: NEVER overwrite w.type = "converted-widget"!
    // Keeping w.type intact preserves ComfyUI's "Convert Widget to Input" and KJNodes GetNode/SetNode wiring!
    w.hidden = true;
    w.__c2cIsHidden = true;
    let options = w.options ?? {};
    options.hidden = true;
    if (!w.__c2cOptsGuarded && !hasProtoAccessor(w, "options")) {
        w.__c2cOptsGuarded = true;
        try {
            Object.defineProperty(w, "options", {
                configurable: true,
                enumerable: true,
                get: () => options,
                set: (next) => {
                    options = next ?? {};
                    if (w.__c2cIsHidden) options.hidden = true;
                },
            });
        } catch (_e) {
            w.options = options;
        }
    }
    w.computedHeight = 0;
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
    w.draw = () => {};
    if (w.element) w.element.style.display = "none";
}

function findWidgetSlot(node, name) {
    return (node?.inputs || []).find((inp) => inp && (inp.name === name || inp.widget?.name === name || inp.__c2cOrigWidget?.name === name)) || null;
}

function isWidgetLinked(node, name) {
    const slot = findWidgetSlot(node, name);
    return Boolean(slot && slot.link != null);
}

function hasVisibleWidgetSocket(node, name) {
    const slot = findWidgetSlot(node, name);
    return Boolean(slot && !slot.widget);
}

function ensureWidgetInputSocket(node, name) {
    if (!node || !name) return false;
    let slot = findWidgetSlot(node, name);
    if (!slot) {
        const w = getW(node, name);
        const spec = node.constructor?.nodeData?.input?.required?.[name]
            || node.constructor?.nodeData?.input?.optional?.[name];
        const slotType = Array.isArray(spec)
            ? (Array.isArray(spec[0]) ? "COMBO" : String(spec[0] || "*"))
            : (w?.type === "number" ? "INT" : w?.type === "toggle" ? "BOOLEAN" : "STRING");
        try { node.addInput(name, slotType, { widget: { name } }); } catch (_e) { /* ignore */ }
        slot = findWidgetSlot(node, name);
    }
    if (!slot) return false;
    // ComfyUI 1.61 hides sockets whose widget row is hidden while slot.widget is attached.
    // Detach slot.widget (keeping __c2cOrigWidget for lossless onSerialize) so the socket renders & connects immediately!
    if (slot.widget && !slot.__c2cOrigWidget) slot.__c2cOrigWidget = slot.widget;
    slot.widget = undefined;
    slot.__c2cExposed = true;
    delete slot.pos;
    node._widgetSlotsDirty = true;
    if (!node.__c2cSerRestoreHooked) {
        node.__c2cSerRestoreHooked = true;
        const origSer = node.onSerialize;
        node.onSerialize = function (o) {
            const r = origSer?.apply(this, arguments);
            if (Array.isArray(o?.inputs) && Array.isArray(this.inputs)) {
                for (let i = 0; i < o.inputs.length; i++) {
                    const origW = this.inputs[i]?.__c2cOrigWidget;
                    if (origW && o.inputs[i] && !o.inputs[i].widget) o.inputs[i].widget = { ...origW };
                }
            }
            return r;
        };
    }
    node.setDirtyCanvas?.(true, true);
    node.graph?.setDirtyCanvas?.(true, true);
    return true;
}

function toggleWidgetInputSocket(node, name) {
    const slot = findWidgetSlot(node, name);
    if (slot && !slot.widget && slot.link == null && slot.__c2cOrigWidget) {
        slot.widget = slot.__c2cOrigWidget;
        delete slot.__c2cExposed;
        delete slot.pos;
        node._widgetSlotsDirty = true;
        node.setDirtyCanvas?.(true, true);
        return false;
    }
    return ensureWidgetInputSocket(node, name);
}

function attachConvertWidgetMenu() {
    // Handled universally for ALL nodes (Image Suite, MaskOpsMEC, H3-Suite, etc.) by js/c2c_slot_getset.js!
}

function hideRedundantSectionBar(node) {
    for (const w of node?.widgets || []) {
        if (w && (w.name === "_c2c_sections" || w.name === "_c2c_layout_sections")) {
            hideRawWidget(w);
        }
    }
}

function stopCanvasLeak(el) {
    el.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,input,select,textarea,canvas")) e.stopPropagation();
    });
    el.addEventListener("keydown", (e) => {
        if (e.target.closest("input,textarea")) e.stopPropagation();
    });
}

function mkEl(tag, cls = "", text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
}

function openLightbox(srcUrl, caption = "") {
    if (!srcUrl) return;
    const overlay = mkEl("div", "c2c-is__lightbox");
    const img = document.createElement("img");
    img.src = srcUrl;
    const bar = mkEl("div", "c2c-is__lightbox-bar");
    const cap = mkEl("span", "", caption || "Preview");
    const close = mkEl("button", "c2c-is__btn c2c-is__btn--primary", "Close (Esc)");
    close.type = "button";
    const dismiss = () => {
        window.removeEventListener("keydown", onKey, true);
        overlay.remove();
    };
    const onKey = (ev) => {
        if (ev.key === "Escape") { ev.stopPropagation(); dismiss(); }
    };
    close.onclick = dismiss;
    overlay.onclick = (ev) => { if (ev.target === overlay) dismiss(); };
    window.addEventListener("keydown", onKey, true);
    bar.append(cap, close);
    overlay.append(img, bar);
    document.body.appendChild(overlay);
}

function gcd(a, b) {
    a = Math.abs(Math.round(a));
    b = Math.abs(Math.round(b));
    while (b) { const t = a % b; a = b; b = t; }
    return a || 1;
}

function formatRatio(w, h) {
    if (!w || !h) return "—";
    const g = gcd(w, h);
    const rw = w / g, rh = h / g;
    const dec = (w / h).toFixed(2);
    return rw <= 32 && rh <= 32 ? `${rw}:${rh} (${dec})` : `${dec}:1`;
}

function snapDiv(v, d) {
    const step = Math.max(1, Number(d) || 1);
    return Math.max(step, Math.round(v / step) * step);
}

function parseImageRef(value) {
    let text = String(value ?? "");
    if (!text.trim()) return null;
    let type = "input";
    const m = /^(.*) \[(input|output|temp)\]$/i.exec(text);
    if (m) {
        text = m[1];
        type = m[2].toLowerCase();
    }
    const norm = text.replace(/\\/g, "/");
    const slash = norm.lastIndexOf("/");
    const filename = slash < 0 ? norm : norm.slice(slash + 1);
    if (!filename) return null;
    return { filename, subfolder: slash < 0 ? "" : norm.slice(0, slash), type };
}

function suppressCoreImagePreview(node, onFollow) {
    node.hideOutputImages = true;
    const idx = node.widgets?.findIndex((w) => w?.name === "$$canvas-image-preview") ?? -1;
    if (idx >= 0) {
        try { node.widgets[idx].onRemove?.(); } catch (_e) { /* ignore */ }
        node.widgets.splice(idx, 1);
    }
    if (node.__c2cImgsSuppressed) return;
    node.__c2cImgsSuppressed = true;
    const priorAdd = node.addCustomWidget;
    if (typeof priorAdd === "function") {
        node.addCustomWidget = function (cw) {
            if (cw?.name === "$$canvas-image-preview") hideRawWidget(cw);
            return priorAdd.call(this, cw);
        };
    }
    try {
        Object.defineProperty(node, "imgs", {
            configurable: true,
            enumerable: true,
            get() { return undefined; },
            set() { if (typeof onFollow === "function") queueMicrotask(onFollow); },
        });
    } catch (_e) { /* ignore */ }
}

/** AusBoss-grade responsive stage layout: fills leftover node height in BOTH Classic & Nodes 2.0. */
function fillStageWidget(node, domW, root, { minW = 320, minH = 260 } = {}) {
    root.classList.add("c2c-is--fill");
    domW.serialize = false;
    if (domW.options) {
        domW.options.serialize = false;
        domW.options.getMinHeight = () => minH;
    }
    const applyVueFloor = () => {
        const insideVue = Boolean(root.closest?.("[data-node-id]"));
        const want = insideVue ? `${Math.max(180, minH - 20)}px` : "";
        if ((root.style.minHeight || "") !== want) root.style.minHeight = want;
        const host = root.closest?.("[data-node-id]");
        if (host?.style) {
            const mw = `${Math.round(minW)}px`;
            if ((parseFloat(host.style.minWidth) || 0) < minW) host.style.minWidth = mw;
        }
    };
    // Delete computeSize so LGraphNode._arrangeWidgets uses computeLayoutSize and gives leftover height!
    delete domW.computeSize;
    domW.computeLayoutSize = () => {
        applyVueFloor();
        return { minWidth: minW, minHeight: minH };
    };
    if (typeof ResizeObserver === "function") {
        const ro = new ResizeObserver(applyVueFloor);
        ro.observe(root);
        const origRem = node.onRemoved;
        node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    }
    return domW;
}

/** AusBoss-grade compact pinned widget: sizes ONCE on mount & explicit toggles — 0px drift on pan/zoom! */
function pinCompactWidget(node, domW, root, minW = 280, fallbackH = 80) {
    domW.serialize = false;
    if (domW.options) domW.options.serialize = false;
    let measuredH = fallbackH;
    let fittedOnce = false;
    const isVue = () => Boolean(window.LiteGraph?.vueNodesMode || app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled"));
    const ensureSize = () => {
        if (app.configuringGraph || !node?.size) return;
        if ((app?.canvas?.ds?.scale ?? 1) < 0.5) return;
        const wantW = Math.max(minW, Number(node.size[0]) || 0);
        if (node.size[0] < wantW - 1) node.size[0] = wantW;
        try { vueSyncNodeWidgets(node); } catch (_e) { /* ignore */ }
        if (isVue()) {
            // Single source of truth in Nodes 2.0: let vueFitNodeHeight shrink-wrap once (never ping-pong with setSize!)
            try { vueFitNodeHeight(node); } catch (_e) { /* ignore */ }
            return;
        }
        const slotCount = Math.max(node.inputs?.length || 0, node.outputs?.length || 0);
        let visH = slotCount * 20 + 42;
        for (const w of node.widgets || []) {
            if (!w || w.hidden || w.options?.hidden || w.type === "converted-widget") continue;
            const sz = typeof w.computeSize === "function" ? w.computeSize(wantW) : null;
            const wh = Number(sz?.[1] ?? w.options?.getMinHeight?.() ?? w.computedHeight ?? 24);
            if (Number.isFinite(wh) && wh > 0) visH += wh + 6;
        }
        const wantH = Math.max(Math.ceil(visH), 120);
        if (Math.abs((node.size[1] || 0) - wantH) > 8) {
            node.setSize?.([wantW, wantH]);
            node.setDirtyCanvas?.(true, true);
        }
    };
    const measure = (force = false) => {
        if (app.configuringGraph || (app?.canvas?.ds?.scale ?? 1) < 0.5) return;
        if (!root.isConnected || root.offsetParent === null || root.offsetWidth < 120) return;
        const sh = Math.ceil(root.scrollHeight || 0);
        if (sh > 16) {
            const next = sh + 12;
            const changed = Math.abs(next - measuredH) >= 4;
            if (changed) measuredH = next;
            if (changed || !fittedOnce || force) {
                fittedOnce = true;
                ensureSize();
                node.setDirtyCanvas?.(true, true);
            }
        }
    };
    domW.computeSize = (w) => [Math.max(minW, Number(w) || minW), measuredH];
    domW.computeLayoutSize = undefined; // Nodes 2.0: pinned height, NEVER flex-stretch into empty void!
    if (domW.options) {
        domW.options.getMinHeight = () => measuredH;
        domW.options.getMaxHeight = () => measuredH;
    }
    if (!app.configuringGraph && node?.size && node.size[0] < minW) {
        node.size[0] = minW;
    }
    // Size ONCE after initial layout settles — NO permanent ResizeObserver calling setSize on pan/zoom!
    requestAnimationFrame(() => measure(true));
    setTimeout(() => { if (!fittedOnce) measure(true); }, 180);
    return { domW, measure };
}

function viewUrl(ref) {
    if (!ref?.filename) return "";
    const qs = new URLSearchParams({
        filename: String(ref.filename),
        subfolder: String(ref.subfolder || ""),
        type: String(ref.type || "temp"),
        t: String(Date.now()),
    });
    return api.apiURL(`/view?${qs}`);
}

async function uploadImageFile(file) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("type", "image");
    let resp = await api.fetchApi("/c2c/media/upload", { method: "POST", body: fd });
    if (!resp.ok) {
        const fd2 = new FormData();
        fd2.append("image", file);
        resp = await api.fetchApi("/upload/image", { method: "POST", body: fd2 });
    }
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const j = await resp.json();
    return j?.filename || j?.name || file.name;
}

// ── Shared Interactive HTML5 Crop + Rotate + Pad Canvas Engine ───────────────────────────────

const ASPECT_CHIPS = [
    { label: "Free", ratio: 0 },
    { label: "1:1", ratio: 1 },
    { label: "16:9", ratio: 16 / 9 },
    { label: "9:16", ratio: 9 / 16 },
    { label: "4:5", ratio: 4 / 5 },
    { label: "3:2", ratio: 3 / 2 },
    { label: "21:9", ratio: 21 / 9 },
];

function createTransformStudio(node, opts) {
    // opts: { hasModeWidget, isLoader, getSourceInfo, onModeChange }
    const stageWrap = mkEl("div", "c2c-is__stage");
    const canvas = document.createElement("canvas");
    stageWrap.appendChild(canvas);

    let bitmap = null;
    let srcW = 1024, srcH = 1024;
    let srcKnown = false;
    let emptyLabel = opts.emptyText || "Drop / upload an image";
    let showChecker = true;
    let aspectLock = 0; // 0 = free
    let activeDrag = null; // { kind, handle, startClientX, startClientY, init }
    let hoverHandle = null;
    let geom = null; // computed layout in CSS px

    const getMode = () => opts.hasModeWidget ? String(getW(node, "transform_mode")?.value || "none") : "crop_rotate_pad";
    const ensureEditableMode = (needKind) => {
        if (!opts.hasModeWidget) return;
        const cur = getMode();
        if (needKind === "pad") {
            if (cur === "none") setW(node, "transform_mode", "pad");
            else if (cur === "crop") setW(node, "transform_mode", "crop_rotate_pad");
        } else if (needKind === "crop") {
            if (cur === "none") setW(node, "transform_mode", "crop");
            else if (cur === "pad") setW(node, "transform_mode", "crop_rotate_pad");
        } else if (needKind === "rotate") {
            if (cur !== "crop_rotate_pad") setW(node, "transform_mode", "crop_rotate_pad");
        }
    };

    const readState = () => {
        const mode = getMode();
        const useCrop = mode === "crop" || mode === "crop_rotate_pad";
        const usePad = mode === "pad" || mode === "crop_rotate_pad";
        const useRot = mode === "crop_rotate_pad";
        const cx = useCrop ? Math.max(0, Math.min(srcW - 1, Math.round(numW(node, "crop_x", 0)))) : 0;
        const cy = useCrop ? Math.max(0, Math.min(srcH - 1, Math.round(numW(node, "crop_y", 0)))) : 0;
        const rawW = useCrop ? Math.round(numW(node, "crop_w", 0)) : 0;
        const rawH = useCrop ? Math.round(numW(node, "crop_h", 0)) : 0;
        const cw = rawW > 0 ? Math.max(16, Math.min(srcW - cx, rawW)) : Math.max(16, srcW - cx);
        const ch = rawH > 0 ? Math.max(16, Math.min(srcH - cy, rawH)) : Math.max(16, srcH - cy);
        const rot = useRot ? numW(node, "rotate_deg", 0) : 0;
        const pl = usePad ? Math.max(0, Math.round(numW(node, "pad_left", 0))) : 0;
        const pr = usePad ? Math.max(0, Math.round(numW(node, "pad_right", 0))) : 0;
        const pt = usePad ? Math.max(0, Math.round(numW(node, "pad_top", 0))) : 0;
        const pb = usePad ? Math.max(0, Math.round(numW(node, "pad_bottom", 0))) : 0;
        const div = Math.max(1, Math.round(numW(node, "divisible_by", 1)));
        const rad = Math.abs(rot) * Math.PI / 180;
        const rotW = Math.round(cw * Math.cos(rad) + ch * Math.sin(rad));
        const rotH = Math.round(cw * Math.sin(rad) + ch * Math.cos(rad));
        const outW = snapDiv(rotW + pl + pr, div);
        const outH = snapDiv(rotH + pt + pb, div);
        return { mode, useCrop, usePad, useRot, cx, cy, cw, ch, rot, pl, pr, pt, pb, div, rotW, rotH, outW, outH };
    };

    const drawChecker = (ctx, x, y, w, h) => {
        const sz = 10;
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, w, h);
        ctx.clip();
        ctx.fillStyle = "rgb(20, 17, 23)";
        ctx.fillRect(x, y, w, h);
        ctx.fillStyle = "rgb(30, 25, 34)";
        for (let yy = Math.floor(y / sz) * sz; yy < y + h; yy += sz) {
            for (let xx = Math.floor(x / sz) * sz; xx < x + w; xx += sz) {
                if ((((xx / sz) + (yy / sz)) & 1) === 0) ctx.fillRect(xx, yy, sz, sz);
            }
        }
        ctx.restore();
    };

    const drawHatch = (ctx, x, y, w, h) => {
        if (w <= 0 || h <= 0) return;
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, w, h);
        ctx.clip();
        ctx.fillStyle = "rgba(225,29,72,0.14)";
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = "rgba(255,42,75,0.32)";
        ctx.lineWidth = 1;
        const step = 10;
        ctx.beginPath();
        for (let d = -h; d < w + h; d += step) {
            ctx.moveTo(x + d, y);
            ctx.lineTo(x + d - h, y + h);
        }
        ctx.stroke();
        ctx.restore();
    };

    const drawBackdrop = (ctx, w, h) => {
        ctx.fillStyle = "rgb(9, 7, 11)";
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = "rgba(255,214,224,0.08)";
        for (let y = 9; y < h; y += 14) {
            for (let x = 9; x < w; x += 14) ctx.fillRect(x, y, 1, 1);
        }
    };

    const drawCanvasPill = (ctx, text, cx, cy, tone = "neutral") => {
        ctx.save();
        ctx.font = "600 11px ui-monospace,SFMono-Regular,Menlo,monospace";
        const padX = 7;
        const height = 18;
        const width = ctx.measureText(text).width + padX * 2;
        const x = cx - width * 0.5;
        const y = cy - height * 0.5;
        ctx.beginPath();
        ctx.roundRect(x, y, width, height, 9);
        ctx.fillStyle = tone === "hdr" ? "rgba(48,10,20,0.9)" : "rgba(11,8,13,0.88)";
        ctx.fill();
        ctx.strokeStyle = tone === "hdr"
            ? "rgba(255,42,75,0.75)"
            : tone === "accent" ? "rgba(225,29,72,0.68)" : "rgba(255,255,255,0.14)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = tone === "hdr" ? "rgb(255, 148, 168)" : tone === "accent" ? "rgb(255, 214, 223)" : "rgb(236, 229, 232)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, cx, cy + 0.5);
        ctx.restore();
        return width;
    };

    const draw = () => {
        const rect = canvas.getBoundingClientRect();
        const W = Math.max(120, Math.round(canvas.clientWidth || rect.width || 300));
        const H = Math.max(120, Math.round(canvas.clientHeight || rect.height || 230));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr);
            canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawBackdrop(ctx, W, H);

        const st = readState();
        const totalW = srcW + st.pl + st.pr;
        const totalH = srcH + st.pt + st.pb;
        const margin = 26;
        // Freeze scale + image origin during an active pad drag so the edge never slips under the cursor!
        let scale, imgX, imgY;
        if (activeDrag?.frozen) {
            scale = activeDrag.frozen.scale;
            imgX = activeDrag.frozen.imgX;
            imgY = activeDrag.frozen.imgY;
        } else {
            scale = Math.max(0.001, Math.min((W - margin * 2) / Math.max(1, totalW), (H - margin * 2) / Math.max(1, totalH)));
            const ox0 = (W - totalW * scale) * 0.5;
            const oy0 = (H - totalH * scale) * 0.5;
            imgX = ox0 + st.pl * scale;
            imgY = oy0 + st.pt * scale;
        }
        const ox = imgX - st.pl * scale;
        const oy = imgY - st.pt * scale;
        const imgW = srcW * scale;
        const imgH = srcH * scale;
        const totW = totalW * scale;
        const totH = totalH * scale;

        const cropX = imgX + st.cx * scale;
        const cropY = imgY + st.cy * scale;
        const cropW = st.cw * scale;
        const cropH = st.ch * scale;

        geom = { scale, ox, oy, totW, totH, imgX, imgY, imgW, imgH, cropX, cropY, cropW, cropH, st };

        const hasPad = st.pl > 0 || st.pr > 0 || st.pt > 0 || st.pb > 0;
        // Draw outer pad ring (evenodd around source image)
        if (hasPad) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(ox, oy, totW, totH);
            ctx.rect(imgX, imgY, imgW, imgH);
            ctx.fillStyle = "rgba(225,29,72,0.16)";
            ctx.fill("evenodd");
            ctx.restore();
            ctx.save();
            ctx.strokeStyle = "rgb(225, 29, 72)";
            ctx.lineWidth = 1.5;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(ox + 0.5, oy + 0.5, totW - 1, totH - 1);
            ctx.restore();
        }

        // Source background checker + bitmap (rotated if rotate_deg != 0)
        if (showChecker && bitmap) drawChecker(ctx, imgX, imgY, imgW, imgH);
        ctx.save();
        if (st.rot !== 0) {
            ctx.translate(imgX + imgW * 0.5, imgY + imgH * 0.5);
            ctx.rotate(st.rot * Math.PI / 180);
            ctx.translate(-(imgX + imgW * 0.5), -(imgY + imgH * 0.5));
        }
        if (bitmap) {
            ctx.drawImage(bitmap, imgX, imgY, imgW, imgH);
            const maskOv = opts.getMaskOverlay?.();
            if (maskOv) ctx.drawImage(maskOv, imgX, imgY, imgW, imgH);
        } else {
            ctx.fillStyle = "rgb(19, 15, 21)";
            ctx.fillRect(imgX, imgY, imgW, imgH);
            ctx.strokeStyle = "rgba(255,200,212,0.12)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(imgX, imgY); ctx.lineTo(imgX + imgW, imgY + imgH);
            ctx.moveTo(imgX + imgW, imgY); ctx.lineTo(imgX, imgY + imgH);
            ctx.stroke();
            ctx.fillStyle = "rgb(157, 146, 160)";
            ctx.font = "500 12px system-ui,sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(emptyLabel, W * 0.5, H * 0.5, Math.max(80, W - 24));
        }
        ctx.restore();

        // Crisp subtle dashed source border (AusBoss-grade quiet precision)
        ctx.save();
        ctx.strokeStyle = (hasPad || st.useCrop) ? "rgba(255,214,224,0.48)" : "rgba(255,214,224,0.24)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(imgX + 0.5, imgY + 0.5, imgW - 1, imgH - 1);
        ctx.restore();

        // Crop dim vignette + rule-of-thirds + 8 handles (when crop is active)
        const hasCrop = st.cx > 0 || st.cy > 0 || st.cw < srcW || st.ch < srcH;
        if (st.useCrop || hasCrop) {
            ctx.fillStyle = "rgba(8,5,10,0.64)";
            ctx.fillRect(imgX, imgY, imgW, Math.max(0, cropY - imgY));
            ctx.fillRect(imgX, cropY + cropH, imgW, Math.max(0, (imgY + imgH) - (cropY + cropH)));
            ctx.fillRect(imgX, cropY, Math.max(0, cropX - imgX), cropH);
            ctx.fillRect(cropX + cropW, cropY, Math.max(0, (imgX + imgW) - (cropX + cropW)), cropH);

            ctx.strokeStyle = "rgba(253,164,175,0.24)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            for (const f of [1 / 3, 2 / 3]) {
                ctx.moveTo(cropX + cropW * f, cropY); ctx.lineTo(cropX + cropW * f, cropY + cropH);
                ctx.moveTo(cropX, cropY + cropH * f); ctx.lineTo(cropX + cropW, cropY + cropH * f);
            }
            ctx.stroke();

            ctx.strokeStyle = "rgb(255, 42, 75)";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(cropX + 0.5, cropY + 0.5, cropW - 1, cropH - 1);

            const hs = 6;
            const pts = [
                [cropX, cropY], [cropX + cropW * 0.5, cropY], [cropX + cropW, cropY],
                [cropX + cropW, cropY + cropH * 0.5], [cropX + cropW, cropY + cropH],
                [cropX + cropW * 0.5, cropY + cropH], [cropX, cropY + cropH],
                [cropX, cropY + cropH * 0.5],
            ];
            for (const [hx, hy] of pts) {
                ctx.fillStyle = "rgb(18, 9, 14)";
                ctx.fillRect(hx - hs * 0.5, hy - hs * 0.5, hs, hs);
                ctx.strokeStyle = "rgb(255, 228, 233)";
                ctx.lineWidth = 1.4;
                ctx.strokeRect(hx - hs * 0.5, hy - hs * 0.5, hs, hs);
            }
        }

        // Clean per-side pad edge highlight + "+N px" pill ONLY when padded, in pad mode, or hovered/dragged
        const padEdges = [
            ["pad_left",   st.pl, ox,            oy + totH * 0.5, false, st.pl * scale],
            ["pad_right",  st.pr, ox + totW,     oy + totH * 0.5, false, st.pr * scale],
            ["pad_top",    st.pt, ox + totW * 0.5, oy,            true,  st.pt * scale],
            ["pad_bottom", st.pb, ox + totW * 0.5, oy + totH,     true,  st.pb * scale],
        ];
        for (const [key, pxVal, ex, ey, horiz, bandPx] of padEdges) {
            const isHover = hoverHandle === key || activeDrag?.handle === key;
            if (isHover || st.usePad) {
                const bw = horiz ? 26 : 4;
                const bh = horiz ? 4 : 26;
                ctx.fillStyle = isHover ? "rgb(255, 228, 233)" : "rgba(225,29,72,0.82)";
                ctx.beginPath();
                ctx.roundRect(ex - bw * 0.5, ey - bh * 0.5, bw, bh, 2);
                ctx.fill();
            }
            if (pxVal > 0 || activeDrag?.handle === key) {
                const lbl = `+${pxVal} px`;
                let lx = ex, ly = ey;
                if (bandPx >= 26) {
                    if (key === "pad_left") lx = imgX - bandPx * 0.5;
                    else if (key === "pad_right") lx = imgX + imgW + bandPx * 0.5;
                    else if (key === "pad_top") ly = imgY - bandPx * 0.5;
                    else if (key === "pad_bottom") ly = imgY + imgH + bandPx * 0.5;
                } else {
                    if (key === "pad_left") lx = imgX + 34;
                    else if (key === "pad_right") lx = imgX + imgW - 34;
                    else if (key === "pad_top") ly = imgY + 14;
                    else if (key === "pad_bottom") ly = imgY + imgH - 14;
                }
                drawCanvasPill(ctx, lbl, lx, ly, "accent");
            }
        }

        // Bottom-left rotation pill if rotated
        if (st.rot !== 0) {
            const lbl = `${st.rot > 0 ? "+" : ""}${st.rot.toFixed(1)}°`;
            drawCanvasPill(ctx, lbl, 34, H - 16, "accent");
        }

        // Bottom-right truth pill drawn directly on canvas (AusBoss-grade clean HUD!)
        const meta = opts.getMeta?.();
        if (srcKnown || !opts.isLoader) {
            const mp = ((st.outW * st.outH) / 1e6).toFixed(2);
            const parts = [st.mode === "none" ? `${srcW} × ${srcH}` : `${st.outW} × ${st.outH}`, `${mp} MP`];
            if (meta?.bit_depth) parts.push(`${meta.bit_depth}b`);
            const mCov = opts.getMaskCoverage?.();
            if (Number.isFinite(mCov) && mCov > 0.01) parts.push(`Mask ${mCov.toFixed(1)}%`);
            else if (meta?.has_alpha) parts.push("α");
            const txt = parts.join(" · ");
            ctx.font = "600 11px ui-monospace,SFMono-Regular,Menlo,monospace";
            const tw = ctx.measureText(txt).width + 14;
            const rx = W - 10 - tw * 0.5;
            drawCanvasPill(ctx, txt, rx, H - 16, "accent");
            const pk = Number(meta?.hdr_peak);
            if (Number.isFinite(pk) && pk > 1.001) {
                const hTxt = `HDR +${Math.log2(pk).toFixed(1)} EV`;
                const hw = ctx.measureText(hTxt).width + 14;
                drawCanvasPill(ctx, hTxt, rx - tw * 0.5 - 6 - hw * 0.5, H - 16, "hdr");
            }
        }

        opts.onHudUpdate?.(st, { srcW, srcH, srcKnown });
    };

    const hitTest = (x, y) => {
        if (!geom) return null;
        const { ox, oy, totW, totH, cropX, cropY, cropW, cropH, st } = geom;
        const tol = 14;
        if (st.useCrop) {
            const near = (ax, ay) => Math.hypot(x - ax, y - ay) <= tol;
            if (near(cropX, cropY)) return { kind: "crop", handle: "nw", cursor: "nwse-resize" };
            if (near(cropX + cropW, cropY)) return { kind: "crop", handle: "ne", cursor: "nesw-resize" };
            if (near(cropX, cropY + cropH)) return { kind: "crop", handle: "sw", cursor: "nesw-resize" };
            if (near(cropX + cropW, cropY + cropH)) return { kind: "crop", handle: "se", cursor: "nwse-resize" };
            if (near(cropX + cropW * 0.5, cropY)) return { kind: "crop", handle: "n", cursor: "ns-resize" };
            if (near(cropX + cropW * 0.5, cropY + cropH)) return { kind: "crop", handle: "s", cursor: "ns-resize" };
            if (near(cropX, cropY + cropH * 0.5)) return { kind: "crop", handle: "w", cursor: "ew-resize" };
            if (near(cropX + cropW, cropY + cropH * 0.5)) return { kind: "crop", handle: "e", cursor: "ew-resize" };
        }
        // Whole outer edge is the pad drag handle (AusBoss 16px grab band)
        const pTol = 16;
        if (Math.abs(x - ox) <= pTol && y >= oy - pTol && y <= oy + totH + pTol) return { kind: "pad", handle: "pad_left", cursor: "ew-resize" };
        if (Math.abs(x - (ox + totW)) <= pTol && y >= oy - pTol && y <= oy + totH + pTol) return { kind: "pad", handle: "pad_right", cursor: "ew-resize" };
        if (Math.abs(y - oy) <= pTol && x >= ox - pTol && x <= ox + totW + pTol) return { kind: "pad", handle: "pad_top", cursor: "ns-resize" };
        if (Math.abs(y - (oy + totH)) <= pTol && x >= ox - pTol && x <= ox + totW + pTol) return { kind: "pad", handle: "pad_bottom", cursor: "ns-resize" };
        if (st.useCrop && x > cropX + tol && x < cropX + cropW - tol && y > cropY + tol && y < cropY + cropH - tol) {
            return { kind: "crop", handle: "move", cursor: "move" };
        }
        return null;
    };

    const localXY = (ev) => {
        const r = canvas.getBoundingClientRect();
        const kx = (canvas.clientWidth || r.width || 1) / Math.max(1, r.width);
        const ky = (canvas.clientHeight || r.height || 1) / Math.max(1, r.height);
        return [(ev.clientX - r.left) * kx, (ev.clientY - r.top) * ky];
    };

    canvas.addEventListener("pointerdown", (ev) => {
        if (ev.button !== 0) return;
        const [x, y] = localXY(ev);
        const hit = hitTest(x, y);
        // No hit: let pointerdown bubble so dragging empty stage drags the node smoothly (AusBoss behavior!)
        if (!hit) return;
        ev.preventDefault();
        ev.stopPropagation();
        try { canvas.setPointerCapture(ev.pointerId); } catch (_e) { /* mouse fallback */ }
        activeDrag = {
            kind: hit.kind,
            handle: hit.handle,
            startX: x,
            startY: y,
            scale: geom.scale,
            frozen: hit.kind === "pad" ? { scale: geom.scale, imgX: geom.imgX, imgY: geom.imgY } : null,
            init: { ...geom.st },
        };
        ensureEditableMode(hit.kind);
        draw();
    });

    canvas.addEventListener("pointermove", (ev) => {
        const [x, y] = localXY(ev);
        if (!activeDrag) {
            const hit = hitTest(x, y);
            const nextHover = hit?.handle || null;
            canvas.style.cursor = hit?.cursor || "default";
            if (nextHover !== hoverHandle) { hoverHandle = nextHover; draw(); }
            return;
        }
        ev.stopPropagation();
        const dx = (x - activeDrag.startX) / Math.max(1e-4, activeDrag.scale);
        const dy = (y - activeDrag.startY) / Math.max(1e-4, activeDrag.scale);
        const st0 = activeDrag.init;
        const step = Math.max(1, st0.div);

        if (activeDrag.kind === "pad") {
            const snapP = (v) => Math.max(0, Math.min(8192, Math.round(v / step) * step));
            if (activeDrag.handle === "pad_left") setW(node, "pad_left", snapP(st0.pl - dx));
            else if (activeDrag.handle === "pad_right") setW(node, "pad_right", snapP(st0.pr + dx));
            else if (activeDrag.handle === "pad_top") setW(node, "pad_top", snapP(st0.pt - dy));
            else if (activeDrag.handle === "pad_bottom") setW(node, "pad_bottom", snapP(st0.pb + dy));
            draw();
            return;
        }

        // Crop drag
        let x1 = st0.cx, y1 = st0.cy, x2 = st0.cx + st0.cw, y2 = st0.cy + st0.ch;
        const h = activeDrag.handle;
        if (h === "move") {
            const nx = Math.max(0, Math.min(srcW - st0.cw, Math.round(st0.cx + dx)));
            const ny = Math.max(0, Math.min(srcH - st0.ch, Math.round(st0.cy + dy)));
            x1 = nx; y1 = ny; x2 = nx + st0.cw; y2 = ny + st0.ch;
        } else {
            if (h.includes("w")) x1 = Math.max(0, Math.min(x2 - 16, Math.round(st0.cx + dx)));
            if (h.includes("e")) x2 = Math.min(srcW, Math.max(x1 + 16, Math.round(st0.cx + st0.cw + dx)));
            if (h.includes("n")) y1 = Math.max(0, Math.min(y2 - 16, Math.round(st0.cy + dy)));
            if (h.includes("s")) y2 = Math.min(srcH, Math.max(y1 + 16, Math.round(st0.cy + st0.ch + dy)));
            if (aspectLock > 0) {
                let nw = x2 - x1;
                let nh = Math.max(16, Math.round(nw / aspectLock));
                if (y1 + nh > srcH) {
                    nh = srcH - y1;
                    nw = Math.max(16, Math.round(nh * aspectLock));
                }
                if (x1 + nw > srcW) {
                    nw = srcW - x1;
                    nh = Math.max(16, Math.round(nw / aspectLock));
                }
                x2 = x1 + nw;
                y2 = y1 + nh;
            }
        }
        const cw = Math.max(16, Math.round((x2 - x1) / step) * step);
        const ch = Math.max(16, Math.round((y2 - y1) / step) * step);
        setW(node, "crop_x", Math.max(0, Math.min(srcW - 16, x1)));
        setW(node, "crop_y", Math.max(0, Math.min(srcH - 16, y1)));
        setW(node, "crop_w", Math.min(srcW - x1, cw));
        setW(node, "crop_h", Math.min(srcH - y1, ch));
        draw();
    });

    const endDrag = (ev) => {
        if (!activeDrag) return;
        try { canvas.releasePointerCapture(ev.pointerId); } catch (_e) { /* ignore */ }
        activeDrag = null;
        draw();
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    const ro = new ResizeObserver(() => draw());
    ro.observe(stageWrap);

    const applyAspectCrop = (ratio) => {
        aspectLock = ratio;
        if (ratio <= 0) { draw(); return; }
        ensureEditableMode("crop");
        let cw = srcW, ch = Math.round(srcW / ratio);
        if (ch > srcH) { ch = srcH; cw = Math.round(srcH * ratio); }
        const step = Math.max(1, Math.round(numW(node, "divisible_by", 1)));
        cw = Math.max(16, Math.floor(cw / step) * step);
        ch = Math.max(16, Math.floor(ch / step) * step);
        setW(node, "crop_x", Math.floor((srcW - cw) * 0.5));
        setW(node, "crop_y", Math.floor((srcH - ch) * 0.5));
        setW(node, "crop_w", cw);
        setW(node, "crop_h", ch);
        draw();
    };

    const resetAll = () => {
        for (const k of ["crop_x", "crop_y", "crop_w", "crop_h", "pad_left", "pad_right", "pad_top", "pad_bottom"]) {
            setW(node, k, 0);
        }
        setW(node, "rotate_deg", 0.0);
        aspectLock = 0;
        if (opts.hasModeWidget) setW(node, "transform_mode", "none");
        draw();
    };

    return {
        stageWrap,
        canvas,
        draw,
        applyAspectCrop,
        resetAll,
        setSource(img, w, h, known = true, label = "") {
            bitmap = img;
            if (w > 0 && h > 0) { srcW = w; srcH = h; }
            srcKnown = known;
            if (label) emptyLabel = label;
            draw();
        },
        setChecker(v) { showChecker = !!v; draw(); },
        getAspectLock: () => aspectLock,
        dispose() { ro.disconnect(); },
    };
}

// ── Visual Input Thumbnail Gallery Popup (beats AusBoss & Pixaroma) ──────────────────────────

let activePopup = null;
function closePopup() {
    if (!activePopup) return;
    activePopup.abort.abort();
    activePopup.el.remove();
    activePopup = null;
}

async function openInputGallery(anchor, onPick) {
    if (activePopup?.anchor === anchor) { closePopup(); return; }
    closePopup();
    const pop = mkEl("div", "c2c-is__popup");
    const rect = anchor.getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - 372))}px`;
    pop.style.top = `${Math.max(8, Math.min(rect.bottom + 6, window.innerHeight - 470))}px`;
    stopCanvasLeak(pop);

    const head = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const search = mkEl("input", "c2c-is__input");
    search.placeholder = "Filter ComfyUI/input images…";
    const countBadge = mkEl("span", "c2c-is__hud-badge", "…");
    const closeBtn = mkEl("button", "c2c-is__btn", "✕");
    closeBtn.type = "button";
    closeBtn.onclick = closePopup;
    head.append(search, countBadge, closeBtn);

    const grid = mkEl("div", "c2c-is__gal-grid");
    pop.append(head, grid);
    document.body.appendChild(pop);

    const abort = new AbortController();
    activePopup = { el: pop, anchor, abort };
    window.addEventListener("pointerdown", (ev) => {
        if (!pop.contains(ev.target) && ev.target !== anchor) closePopup();
    }, { capture: true, signal: abort.signal });
    window.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") { ev.stopPropagation(); closePopup(); }
    }, { capture: true, signal: abort.signal });

    let timer = null;
    const loadList = async (q = "") => {
        grid.textContent = "";
        try {
            const r = await api.fetchApi(`/c2c/image_suite/input_gallery?q=${encodeURIComponent(q)}&limit=90`);
            const j = await r.json();
            const items = j?.items || [];
            countBadge.textContent = `${items.length}/${j?.total ?? items.length}`;
            if (!items.length) {
                grid.appendChild(mkEl("div", "c2c-is__cap", "No matching images in input/"));
                return;
            }
            for (const it of items) {
                const card = mkEl("button", "c2c-is__gal-card");
                card.type = "button";
                const thumb = document.createElement("img");
                thumb.loading = "lazy";
                thumb.src = api.apiURL(`/view?filename=${encodeURIComponent(it.filename)}&type=input`);
                const nm = mkEl("div", "c2c-is__gal-name", it.filename);
                nm.title = it.filename;
                const mt = mkEl("div", "c2c-is__gal-meta", `${it.ext} · ${it.size_kb} KB`);
                card.append(thumb, nm, mt);
                card.onclick = () => { onPick(it.filename); closePopup(); };
                grid.appendChild(card);
            }
        } catch (err) {
            countBadge.textContent = "err";
            grid.appendChild(mkEl("div", "c2c-is__cap", String(err)));
        }
    };
    search.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(() => loadList(search.value.trim()), 150);
    });
    search.focus();
    await loadList("");
}

// ── Output Subfolder Browser Popup (AusBoss + New Folder creation!) ──────────────────────────

async function openOutputBrowser(anchor, currentPath, onSelect) {
    if (activePopup?.anchor === anchor) { closePopup(); return; }
    closePopup();
    const pop = mkEl("div", "c2c-is__popup");
    pop.style.width = "300px";
    const rect = anchor.getBoundingClientRect();
    pop.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - 312))}px`;
    pop.style.top = `${Math.max(8, Math.min(rect.bottom + 6, window.innerHeight - 360))}px`;
    stopCanvasLeak(pop);

    let path = String(currentPath || "").replace(/\\/g, "/").replace(/^\/+|\/+$/g, "");
    const head = mkEl("div", "c2c-is__cap", "ComfyUI/output/");
    const list = mkEl("div", "c2c-is__folder-list");
    const newRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const newInp = mkEl("input", "c2c-is__input");
    newInp.placeholder = "New subfolder name…";
    const newBtn = mkEl("button", "c2c-is__btn c2c-is__btn--primary", "+ Create");
    newBtn.type = "button";
    newRow.append(newInp, newBtn);
    pop.append(head, list, newRow);
    document.body.appendChild(pop);

    const abort = new AbortController();
    activePopup = { el: pop, anchor, abort };
    window.addEventListener("pointerdown", (ev) => {
        if (!pop.contains(ev.target) && ev.target !== anchor) closePopup();
    }, { capture: true, signal: abort.signal });
    window.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") { ev.stopPropagation(); closePopup(); }
    }, { capture: true, signal: abort.signal });

    const render = async () => {
        head.textContent = `ComfyUI/output/${path}`;
        list.textContent = "";
        try {
            const r = await api.fetchApi(`/c2c/image_suite/output_folders?path=${encodeURIComponent(path)}`);
            const j = await r.json();
            if (!j?.ok) throw new Error(j?.error || "Folder list failed");
            path = j.path || "";
            const useBtn = mkEl("button", "c2c-is__folder-item", path ? `✓ Use "${path}"` : "✓ Use output/ root");
            useBtn.style.color = "var(--cu-accent)";
            useBtn.style.fontWeight = "700";
            useBtn.onclick = () => { onSelect(path); closePopup(); };
            list.appendChild(useBtn);
            if (path) {
                const up = mkEl("button", "c2c-is__folder-item", "↑ Up one level");
                up.onclick = () => { path = path.split("/").slice(0, -1).join("/"); render(); };
                list.appendChild(up);
            }
            for (const f of (j.folders || [])) {
                const b = mkEl("button", "c2c-is__folder-item");
                b.append(mkEl("span", "", `📁 ${f.name}`), mkEl("span", "c2c-is__gal-meta", `${f.items}`));
                b.onclick = () => { path = path ? `${path}/${f.name}` : f.name; render(); };
                list.appendChild(b);
            }
            if (!(j.folders || []).length) {
                list.appendChild(mkEl("div", "c2c-is__gal-meta", `(${j.files || 0} files, no subfolders)`));
            }
        } catch (err) {
            list.appendChild(mkEl("div", "c2c-is__cap", String(err)));
        }
    };

    newBtn.onclick = async () => {
        const name = newInp.value.trim();
        if (!name) return;
        const r = await api.fetchApi("/c2c/image_suite/output_folders", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path, name }),
        });
        const j = await r.json();
        if (j?.ok) { newInp.value = ""; path = j.path; render(); }
    };
    await render();
}

// ── 1. LoadImageC2C — Full Interactive Studio ────────────────────────────────────────────────

function attachLoadImageStudio(node) {
    if (node.__c2cLoadImgStudio) return;
    node.__c2cLoadImgStudio = true;
    ensureSuiteStyles();
    hideRedundantSectionBar(node);

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    // Full-bleed stage first — floating glass mode switcher sits cleanly on bottom-left of stage (zero wasted top bar!)
    const modePill = mkEl("div", "c2c-is__pill c2c-is__pill--seg");
    const modeDefs = [
        ["none", "Orig"],
        ["crop", "Crop"],
        ["pad", "Pad"],
        ["crop_rotate_pad", "Full"],
    ];
    const modeBtns = new Map();
    for (const [val, label] of modeDefs) {
        const b = mkEl("button", "", label);
        b.type = "button";
        b.title = val === "none" ? "Original (drag outer edge anytime to quick-pad)"
            : val === "crop" ? "Interactive 8-handle Crop"
            : val === "pad" ? "Interactive 4-edge Outpaint Pad"
            : "Crop + Rotate + Outpaint Pad";
        b.onclick = () => { setW(node, "transform_mode", val); syncControls(); studio.draw(); };
        modePill.appendChild(b);
        modeBtns.set(val, b);
    }

    // Contextual Transform Drawer (ONLY visible when Crop / Crop+Rot+Pad is active!)
    const drawer = mkEl("div", "c2c-is__drawer");
    drawer.hidden = true;

    const aspRow = mkEl("div", "c2c-is__chips");
    const aspBtns = new Map();
    for (const a of ASPECT_CHIPS) {
        const ch = mkEl("button", "c2c-is__chip", a.label);
        ch.type = "button";
        ch.onclick = () => {
            studio.applyAspectCrop(a.ratio);
            syncControls();
        };
        aspRow.appendChild(ch);
        aspBtns.set(a.ratio, ch);
    }

    const rotRow = mkEl("div", "c2c-is__rot");
    const rotLbl = mkEl("span", "c2c-is__cap", "Rot");
    const rotSlider = document.createElement("input");
    rotSlider.type = "range"; rotSlider.min = "-180"; rotSlider.max = "180"; rotSlider.step = "0.5";
    rotSlider.value = String(numW(node, "rotate_deg", 0));
    const rotVal = mkEl("span", "c2c-is__hud-badge", "0°");
    const mkRotSnap = (deg) => {
        const b = mkEl("button", "c2c-is__chip", `${deg > 0 ? "+" : ""}${deg}°`);
        b.type = "button";
        b.onclick = () => {
            if (deg !== 0 && String(getW(node, "transform_mode")?.value) !== "crop_rotate_pad") {
                setW(node, "transform_mode", "crop_rotate_pad");
            }
            setW(node, "rotate_deg", deg);
            syncControls();
            studio.draw();
        };
        return b;
    };
    rotSlider.addEventListener("input", () => {
        const v = Number(rotSlider.value);
        if (v !== 0 && String(getW(node, "transform_mode")?.value) !== "crop_rotate_pad") {
            setW(node, "transform_mode", "crop_rotate_pad");
        }
        setW(node, "rotate_deg", v);
        rotVal.textContent = `${v > 0 ? "+" : ""}${v.toFixed(1)}°`;
        studio.draw();
    });
    rotRow.append(rotLbl, rotSlider, rotVal, mkRotSnap(-90), mkRotSnap(0), mkRotSnap(90));
    drawer.append(aspRow, rotRow);

    let lastMeta = null;
    let currentPreviewUrl = "";
    let maskOverlayCanvas = null;
    let maskCoverage = 0;
    let showMaskTint = true;

    const studio = createTransformStudio(node, {
        hasModeWidget: true,
        isLoader: true,
        emptyText: "Drop, Paste (Ctrl+V), or Upload an image",
        getMeta: () => lastMeta,
        getMaskOverlay: () => (showMaskTint ? maskOverlayCanvas : null),
        getMaskCoverage: () => maskCoverage,
    });

    // Floating glass corner overlays inside the stage (single collision-proof flex top row + bottom mode pill!)
    const topBar = mkEl("div", "c2c-is__stage-top");
    const tlBar = mkEl("div", "c2c-is__stage-grp");
    const trBar = mkEl("div", "c2c-is__stage-grp");
    const blBar = mkEl("div", "c2c-is__stage-bl");
    const uploadBtn = mkEl("button", "c2c-is__pill c2c-is__pill--pri", "Upload");
    uploadBtn.type = "button";
    const galBtn = mkEl("button", "c2c-is__pill", "Gallery");
    galBtn.type = "button";
    galBtn.title = "Browse searchable thumbnail gallery of ComfyUI/input images";
    const pasteBtn = mkEl("button", "c2c-is__pill", "Paste");
    pasteBtn.type = "button";
    pasteBtn.title = "Paste image from clipboard (or focus stage & press Ctrl+V)";
    const maskStudioBtn = mkEl("button", "c2c-is__pill c2c-is__pill--studio", "✎ Mask");
    maskStudioBtn.type = "button";
    maskStudioBtn.title = "Open Full-Window VFX Mask Studio (Brush, SAM AI, Bezier Pen, Wand, Layers, Feather, Refine)";
    maskStudioBtn.hidden = true;
    const clearBtn = mkEl("button", "c2c-is__pill c2c-is__pill--danger", "Clear");
    clearBtn.type = "button";
    clearBtn.title = "Clear selected image";
    clearBtn.hidden = true;
    const maskToggleBtn = mkEl("button", "c2c-is__pill c2c-is__pill--mask", "Mask");
    maskToggleBtn.type = "button";
    maskToggleBtn.title = "Toggle live mask overlay tint on preview";
    maskToggleBtn.hidden = true;
    const clearMaskBtn = mkEl("button", "c2c-is__pill c2c-is__pill--danger", "× Mask");
    clearMaskBtn.type = "button";
    clearMaskBtn.title = "Remove painted mask and restore original unmasked image";
    clearMaskBtn.hidden = true;
    const resetBtn = mkEl("button", "c2c-is__pill", "Reset");
    resetBtn.type = "button";
    resetBtn.title = "Reset crop, rotation, and outpaint padding";
    resetBtn.hidden = true;
    const zoomBtn = mkEl("button", "c2c-is__pill", "⤢");
    zoomBtn.type = "button";
    zoomBtn.title = "Open full-resolution lightbox";
    zoomBtn.hidden = true;
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/*,.exr,.tif,.tiff,.jxl";
    fileInput.hidden = true;
    tlBar.append(uploadBtn, galBtn, pasteBtn, maskStudioBtn);
    trBar.append(maskToggleBtn, clearMaskBtn, resetBtn, clearBtn, zoomBtn);
    topBar.append(tlBar, trBar);
    blBar.append(modePill);
    studio.stageWrap.append(topBar, blBar, fileInput);

    const isMaskedClipspace = (raw) => /(^|[\\/])clipspace[\\/]c2c_mask_/i.test(String(raw || ""));
    const getInvertAlpha = () => {
        const w = getW(node, "invert_alpha");
        return w ? Boolean(w.value) : true;
    };

    const hasTransforms = () => {
        const curMode = String(getW(node, "transform_mode")?.value || "none");
        if (curMode !== "none") return true;
        return ["crop_x", "crop_y", "crop_w", "crop_h", "pad_left", "pad_right", "pad_top", "pad_bottom", "rotate_deg"]
            .some((k) => Math.abs(numW(node, k, 0)) > 0.001);
    };

    const syncControls = () => {
        const curMode = String(getW(node, "transform_mode")?.value || "none");
        for (const [val, btn] of modeBtns) btn.classList.toggle("is-on", val === curMode);
        const showCrop = curMode === "crop" || curMode === "crop_rotate_pad";
        const showRot = curMode === "crop_rotate_pad";
        aspRow.style.display = showCrop ? "" : "none";
        rotRow.style.display = showRot ? "" : "none";
        drawer.hidden = !(showCrop || showRot);
        resetBtn.hidden = !hasTransforms();
        const raw = String(getW(node, "image")?.value || "").trim();
        const hasImg = Boolean(raw);
        clearBtn.hidden = !hasImg;
        maskStudioBtn.hidden = !currentPreviewUrl;
        zoomBtn.hidden = !currentPreviewUrl;
        const hasMask = maskCoverage > 0.01;
        maskToggleBtn.hidden = !hasMask;
        maskToggleBtn.textContent = `Mask ${maskCoverage.toFixed(0)}%`;
        maskToggleBtn.classList.toggle("is-off", !showMaskTint);
        const maskFileVal = String(getW(node, "mask_file")?.value || "").trim();
        clearMaskBtn.hidden = !(Boolean(maskFileVal) || (isMaskedClipspace(raw) && node.properties?._c2cOrigImage));
        const lk = studio.getAspectLock();
        for (const [r, btn] of aspBtns) btn.classList.toggle("is-on", r === lk);
        const rv = numW(node, "rotate_deg", 0);
        rotSlider.value = String(rv);
        rotVal.textContent = `${rv > 0 ? "+" : ""}${rv.toFixed(1)}°`;
    };

    /** Build an opaque RGB stage image + crisp violet tint/contour mask overlay from any loaded RGBA image. */
    const buildStagePreviewAndMask = (im, origIm) => {
        const w = im.naturalWidth || 1, h = im.naturalHeight || 1;
        const maxSide = 1024;
        const sc = Math.min(1, maxSide / Math.max(w, h));
        const pw = Math.max(1, Math.round(w * sc));
        const ph = Math.max(1, Math.round(h * sc));
        const c = document.createElement("canvas");
        c.width = pw; c.height = ph;
        const cx = c.getContext("2d", { willReadFrequently: true });
        cx.drawImage(im, 0, 0, pw, ph);
        const id = cx.getImageData(0, 0, pw, ph);
        const d = id.data;
        let hasAlpha = false;
        for (let i = 3; i < d.length; i += 4) { if (d[i] < 255) { hasAlpha = true; break; } }
        if (!hasAlpha) {
            return { stageImg: im, overlay: null, coverage: 0 };
        }
        const inv = getInvertAlpha();
        const mBuf = new Uint8Array(pw * ph);
        let sum = 0;
        for (let p = 0, n = pw * ph; p < n; p++) {
            const a = d[p * 4 + 3];
            const m = inv ? (255 - a) : a;
            mBuf[p] = m;
            sum += m;
        }
        const coverage = (sum / (pw * ph * 255)) * 100;
        if (coverage < 0.01) {
            return { stageImg: origIm || im, overlay: null, coverage: 0 };
        }
        // Build translucent violet mask + crisp 1px bright edge contour
        const ov = document.createElement("canvas");
        ov.width = pw; ov.height = ph;
        const ovx = ov.getContext("2d");
        const oid = ovx.createImageData(pw, ph);
        const od = oid.data;
        for (let y = 0; y < ph; y++) {
            const row = y * pw;
            for (let x = 0; x < pw; x++) {
                const p = row + x;
                const mv = mBuf[p];
                if (mv === 0) continue;
                const i4 = p * 4;
                const edge = mv >= 128 && x > 0 && y > 0 && x + 1 < pw && y + 1 < ph &&
                    (mBuf[p - 1] < 128 || mBuf[p + 1] < 128 || mBuf[p - pw] < 128 || mBuf[p + pw] < 128);
                if (edge) {
                    od[i4] = 253; od[i4 + 1] = 164; od[i4 + 2] = 175; od[i4 + 3] = 240;
                } else {
                    od[i4] = 225; od[i4 + 1] = 29; od[i4 + 2] = 72; od[i4 + 3] = Math.round(mv * 0.46);
                }
            }
        }
        ovx.putImageData(oid, 0, 0);
        // Prefer opaque original image as base so masked areas show crisp violet tint instead of black/checker holes
        if (origIm) return { stageImg: origIm, overlay: ov, coverage };
        // Flatten straight RGB to opaque so straight-alpha pixels stay visible under tint
        for (let i = 3; i < d.length; i += 4) d[i] = 255;
        cx.putImageData(id, 0, 0);
        return { stageImg: c, overlay: ov, coverage };
    };

    let loadSerial = 0;
    const loadPreviewFromWidget = () => {
        const raw = String(getW(node, "image")?.value || "").trim();
        const serial = ++loadSerial;
        if (raw && !isMaskedClipspace(raw)) {
            node.properties = node.properties || {};
            node.properties._c2cOrigImage = raw;
        }
        const ref = parseImageRef(raw);
        if (!ref) {
            currentPreviewUrl = "";
            maskOverlayCanvas = null;
            maskCoverage = 0;
            studio.setSource(null, 1024, 1024, false, "Drop, Paste (Ctrl+V), or Upload an image");
            syncControls();
            return;
        }
        const url = viewUrl(ref);
        currentPreviewUrl = url;
        syncControls();
        const origRaw = node.properties?._c2cOrigImage || "";
        const origRef = (origRaw && origRaw !== raw) ? parseImageRef(origRaw) : null;
        const im = new Image();
        im.crossOrigin = "anonymous";
        im.onload = () => {
            if (serial !== loadSerial) return;
            suppressCoreImagePreview(node, loadPreviewFromWidget);
            const finish = (origIm) => {
                if (serial !== loadSerial) return;
                const built = buildStagePreviewAndMask(im, origIm);
                maskOverlayCanvas = built.overlay;
                maskCoverage = built.coverage;
                studio.setSource(built.stageImg, im.naturalWidth, im.naturalHeight, true);
                syncControls();
            };
            if (origRef) {
                const oim = new Image();
                oim.crossOrigin = "anonymous";
                oim.onload = () => finish(oim.naturalWidth === im.naturalWidth && oim.naturalHeight === im.naturalHeight ? oim : null);
                oim.onerror = () => finish(null);
                oim.src = viewUrl(origRef);
            } else {
                finish(null);
            }
        };
        im.onerror = () => {
            if (serial !== loadSerial) return;
            maskOverlayCanvas = null;
            maskCoverage = 0;
            studio.setSource(null, 1024, 1024, false, `${ref.filename} (EXR/TIFF preview on run)`);
            syncControls();
        };
        im.src = url;
    };

    const launchMaskStudio = async () => {
        const raw = String(getW(node, "image")?.value || "").trim();
        const ref = parseImageRef(raw);
        if (!ref) return;
        const origRaw = node.properties?._c2cOrigImage || "";
        const origRef = (origRaw && origRaw !== raw) ? parseImageRef(origRaw) : null;
        try {
            await openLoadImageMaskStudio({
                imageUrl: viewUrl(ref),
                origImageUrl: origRef ? viewUrl(origRef) : "",
                filename: origRef ? origRef.filename : ref.filename,
                invertAlpha: getInvertAlpha(),
                onSaved: async ({ uploadedRef, maskSidecarRef, isSidecar, coverage }) => {
                    showMaskTint = true;
                    const mfW = getW(node, "mask_file");
                    if (isSidecar && mfW) {
                        mfW.value = maskSidecarRef || uploadedRef;
                        mfW.callback?.(mfW.value);
                        if (typeof coverage === "number") maskCoverage = coverage;
                        syncControls();
                        studio.draw();
                    } else {
                        pickFilename(uploadedRef);
                    }
                },
            });
        } catch (err) {
            console.error("[C2C LoadImage Mask Studio]", err);
        }
    };

    suppressCoreImagePreview(node, loadPreviewFromWidget);

    const pickFilename = (uploaded) => {
        const imgW = getW(node, "image");
        if (imgW) {
            const vals = imgW.options?.values;
            if (Array.isArray(vals) && !vals.includes(uploaded)) vals.unshift(uploaded);
            imgW.value = uploaded;
            imgW.callback?.(uploaded);
        }
        loadPreviewFromWidget();
    };

    const handleFileUpload = async (file) => {
        if (!file) return;
        try {
            const uploaded = await uploadImageFile(file);
            pickFilename(uploaded);
        } catch (err) {
            studio.setSource(null, 1024, 1024, false, `Upload error: ${err?.message || err}`);
        }
    };

    uploadBtn.onclick = () => fileInput.click();
    fileInput.onchange = () => {
        const f = fileInput.files?.[0];
        fileInput.value = "";
        if (f) handleFileUpload(f);
    };
    galBtn.onclick = () => openInputGallery(galBtn, pickFilename);
    maskStudioBtn.onclick = launchMaskStudio;
    maskToggleBtn.onclick = () => { showMaskTint = !showMaskTint; syncControls(); studio.draw(); };
    clearMaskBtn.onclick = () => {
        const mfW = getW(node, "mask_file");
        if (mfW && mfW.value) {
            mfW.value = "";
            mfW.callback?.("");
            maskOverlayCanvas = null;
            maskCoverage = 0;
            syncControls();
            studio.draw();
        }
        const orig = node.properties?._c2cOrigImage;
        if (orig && isMaskedClipspace(getW(node, "image")?.value)) pickFilename(orig);
    };
    zoomBtn.onclick = () => openLightbox(currentPreviewUrl, String(getW(node, "image")?.value || ""));
    resetBtn.onclick = () => { studio.resetAll(); syncControls(); };
    clearBtn.onclick = () => {
        const imgW = getW(node, "image");
        if (imgW) { imgW.value = ""; imgW.callback?.(""); }
        const mfW = getW(node, "mask_file");
        if (mfW) { mfW.value = ""; mfW.callback?.(""); }
        if (node.properties) delete node.properties._c2cOrigImage;
        lastMeta = null;
        maskOverlayCanvas = null;
        maskCoverage = 0;
        loadPreviewFromWidget();
    };

    pasteBtn.onclick = async () => {
        try {
            const items = await navigator.clipboard.read();
            for (const item of items) {
                const imgType = item.types.find((t) => t.startsWith("image/"));
                if (imgType) {
                    const blob = await item.getType(imgType);
                    const ext = imgType.split("/")[1] || "png";
                    const f = new File([blob], `pasted_${Date.now()}.${ext}`, { type: imgType });
                    await handleFileUpload(f);
                    return;
                }
            }
        } catch (_e) {
            pasteBtn.textContent = "Ctrl+V";
            setTimeout(() => { pasteBtn.textContent = "Paste"; }, 1600);
        }
    };

    const stage = studio.stageWrap;
    stage.tabIndex = 0;
    stage.addEventListener("dragover", (e) => { e.preventDefault(); e.stopPropagation(); stage.classList.add("is-drop"); });
    stage.addEventListener("dragleave", () => stage.classList.remove("is-drop"));
    stage.addEventListener("drop", (e) => {
        e.preventDefault(); e.stopPropagation();
        stage.classList.remove("is-drop");
        const f = e.dataTransfer?.files?.[0];
        if (f) handleFileUpload(f);
    });
    stage.addEventListener("paste", (e) => {
        const item = [...(e.clipboardData?.items || [])].find((it) => it.type.startsWith("image/"));
        const f = item?.getAsFile();
        if (f) { e.preventDefault(); e.stopPropagation(); handleFileUpload(f); }
    });
    studio.canvas.addEventListener("dblclick", (e) => {
        if (!currentPreviewUrl) return;
        e.preventDefault();
        e.stopPropagation();
        launchMaskStudio();
    });

    const origMenu = node.getExtraMenuOptions;
    node.getExtraMenuOptions = function (canvasInst, options) {
        origMenu?.apply(this, arguments);
        if (currentPreviewUrl) {
            options.unshift(
                { content: "✎ Open in C2C Mask Studio (Full Window)", callback: () => launchMaskStudio() },
                ...(isMaskedClipspace(getW(node, "image")?.value) && node.properties?._c2cOrigImage
                    ? [{ content: "× Clear Painted Mask (Restore Original)", callback: () => pickFilename(node.properties._c2cOrigImage) }]
                    : []),
                null,
            );
        }
    };

    root.append(studio.stageWrap, drawer);

    const domW = node.addDOMWidget("c2c_load_image_studio", "c2c_image_studio", root, {
        serialize: false,
        hideOnZoom: false,
    });
    fillStageWidget(node, domW, root, { minW: 360, minH: 270 });

    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(380, node.size[0] || 0), Math.max(410, node.size[1] || 0)]);
    }

    watchW(node, "image", loadPreviewFromWidget);
    watchW(node, "invert_alpha", loadPreviewFromWidget);
    for (const k of ["transform_mode", "crop_x", "crop_y", "crop_w", "crop_h", "rotate_deg",
        "pad_left", "pad_right", "pad_top", "pad_bottom", "divisible_by"]) {
        watchW(node, k, () => { syncControls(); studio.draw(); });
    }

    node.__c2cImageSuiteSync = () => {
        hideRedundantSectionBar(node);
        suppressCoreImagePreview(node, loadPreviewFromWidget);
        syncControls();
        loadPreviewFromWidget();
    };

    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_load_image?.[0];
        if (info) {
            lastMeta = info;
            studio.draw();
        }
    };
    const origRem = node.onRemoved;
    node.onRemoved = function () { studio.dispose(); return origRem?.apply(this, arguments); };

    syncControls();
    setTimeout(loadPreviewFromWidget, 40);
}

// ── 2. ImageCropRotatePadC2C — Full Interactive Transform Canvas ─────────────────────────────

function attachCropRotatePadStudio(node) {
    if (node.__c2cCropPadStudio) return;
    node.__c2cCropPadStudio = true;
    ensureSuiteStyles();

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    // Top bar: single-line aspect chips (Reset lives cleanly as a floating glass pill inside the stage!)
    const aspRow = mkEl("div", "c2c-is__chips");
    const aspBtns = new Map();
    for (const a of ASPECT_CHIPS) {
        const ch = mkEl("button", "c2c-is__chip", a.label);
        ch.type = "button";
        ch.onclick = () => { studio.applyAspectCrop(a.ratio); sync(); };
        aspRow.appendChild(ch);
        aspBtns.set(a.ratio, ch);
    }

    // Rotation controls
    const rotRow = mkEl("div", "c2c-is__rot");
    const rotLbl = mkEl("span", "c2c-is__cap", "Rot");
    const rotSlider = document.createElement("input");
    rotSlider.type = "range"; rotSlider.min = "-180"; rotSlider.max = "180"; rotSlider.step = "0.5";
    const rotVal = mkEl("span", "c2c-is__hud-badge", "0°");
    rotSlider.addEventListener("input", () => {
        const v = Number(rotSlider.value);
        setW(node, "rotate_deg", v);
        rotVal.textContent = `${v > 0 ? "+" : ""}${v.toFixed(1)}°`;
        studio.draw();
    });
    const mkSnap = (deg) => {
        const b = mkEl("button", "c2c-is__chip", `${deg > 0 ? "+" : ""}${deg}°`);
        b.type = "button";
        b.onclick = () => { setW(node, "rotate_deg", deg); sync(); studio.draw(); };
        return b;
    };
    rotRow.append(rotLbl, rotSlider, rotVal, mkSnap(-90), mkSnap(0), mkSnap(90));

    // Fill mode + Divisible quick pills
    const fillRow = mkEl("div", "c2c-is__row");
    const fillSeg = mkEl("div", "c2c-is__seg");
    const fillBtns = new Map();
    for (const [val, lbl] of [["edge_extend", "Edge"], ["reflect", "Reflect"], ["black", "Black"], ["white", "White"], ["constant_color", "Color"]]) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.onclick = () => { setW(node, "fill_mode", val); sync(); };
        fillSeg.appendChild(b);
        fillBtns.set(val, b);
    }
    const divSeg = mkEl("div", "c2c-is__seg");
    divSeg.style.flex = "0 0 auto";
    const divBtns = new Map();
    for (const d of [1, 8, 16, 32, 64]) {
        const b = mkEl("button", "", `÷${d}`);
        b.type = "button";
        b.onclick = () => { setW(node, "divisible_by", d); sync(); studio.draw(); };
        divSeg.appendChild(b);
        divBtns.set(d, b);
    }
    fillRow.append(fillSeg, divSeg);

    const hud = mkEl("div", "c2c-is__hud");
    const studio = createTransformStudio(node, {
        hasModeWidget: false,
        emptyText: "Run once to load wired image preview (handles work now)",
        onHudUpdate: (st, srcInfo) => {
            hud.textContent = "";
            hud.appendChild(mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--violet",
                `${srcInfo.srcW}×${srcInfo.srcH} → ${st.outW}×${st.outH}`));
            hud.appendChild(mkEl("span", "c2c-is__hud-badge", `${((st.outW * st.outH) / 1e6).toFixed(2)} MP`));
            hud.appendChild(mkEl("span", "c2c-is__hud-badge", formatRatio(st.outW, st.outH)));
            hud.appendChild(mkEl("span", "c2c-is__hud-badge", `÷${st.div}`));
        },
    });

    const sync = () => {
        const lk = studio.getAspectLock();
        for (const [r, btn] of aspBtns) btn.classList.toggle("is-on", r === lk);
        const rv = numW(node, "rotate_deg", 0);
        rotSlider.value = String(rv);
        rotVal.textContent = `${rv > 0 ? "+" : ""}${rv.toFixed(1)}°`;
        const fm = String(getW(node, "fill_mode")?.value || "edge_extend");
        for (const [v, b] of fillBtns) b.classList.toggle("is-on", v === fm);
        const dv = Math.round(numW(node, "divisible_by", 16));
        for (const [v, b] of divBtns) b.classList.toggle("is-on", v === dv);
    };

    const trBar = mkEl("div", "c2c-is__stage-tr");
    const resetPill = mkEl("button", "c2c-is__pill c2c-is__pill--danger", "Reset");
    resetPill.type = "button";
    resetPill.title = "Reset crop, rotation, and padding";
    resetPill.onclick = () => { studio.resetAll(); sync(); };
    trBar.append(resetPill);
    studio.stageWrap.append(trBar);
    hideRedundantSectionBar(node);

    root.append(aspRow, studio.stageWrap, rotRow, fillRow);
    const domW = node.addDOMWidget("c2c_crop_pad_studio", "c2c_crop_pad_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    fillStageWidget(node, domW, root, { minW: 380, minH: 372 });
    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(380, node.size[0] || 0), Math.max(550, node.size[1] || 0)]);
    }
    node.__c2cImageSuiteSync = () => { sync(); studio.draw(); };

    for (const k of ["crop_x", "crop_y", "crop_w", "crop_h", "rotate_deg", "pad_left", "pad_right", "pad_top", "pad_bottom", "fill_mode", "divisible_by"]) {
        watchW(node, k, () => { sync(); studio.draw(); });
    }

    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_crop_preview?.[0];
        if (!info) return;
        const url = viewUrl(info.preview);
        if (!url) {
            studio.setSource(null, info.orig_w, info.orig_h, true);
            return;
        }
        const im = new Image();
        im.onload = () => studio.setSource(im, info.orig_w || im.naturalWidth, info.orig_h || im.naturalHeight, true);
        im.src = url;
    };
    const origRem = node.onRemoved;
    node.onRemoved = function () { studio.dispose(); return origRem?.apply(this, arguments); };

    sync();
    setTimeout(() => studio.draw(), 60);
}

// ── 3. ImageResizeC2C — Resolution & Aspect Preset Studio ────────────────────────────────────

const RESIZE_PRESETS = [
    ["1K", 1024, 1024],
    ["HD", 1920, 1080],
    ["2K", 2560, 1440],
    ["4K", 3840, 2160],
    ["H3 16:9", 1280, 720],
    ["H3 9:16", 720, 1280],
    ["Flux 4:5", 896, 1152],
    ["21:9", 2560, 1088],
];

function attachResizeStudio(node) {
    if (node.__c2cResizeStudio) return;
    node.__c2cResizeStudio = true;
    ensureSuiteStyles();

    // Hide all raw Comfy widgets — this single Obsidian studio card IS the complete source of truth (beats AusBoss Resolution!)
    for (const k of ["mode", "width", "height", "megapixels", "scale_by", "interpolation", "divisible_by", "clamp"]) {
        hideRawWidget(getW(node, k));
    }
    hideRedundantSectionBar(node);

    const root = mkEl("div", "c2c-is c2c-is--card");
    stopCanvasLeak(root);

    // Mode segmented control
    const modeSeg = mkEl("div", "c2c-is__seg");
    const modeBtns = new Map();
    for (const m of ["fit", "cover", "exact", "megapixels", "scale_by"]) {
        const b = mkEl("button", "", m === "megapixels" ? "MP" : m === "scale_by" ? "Scale" : m[0].toUpperCase() + m.slice(1));
        b.type = "button";
        b.onclick = () => { setW(node, "mode", m); render(); };
        modeSeg.appendChild(b);
        modeBtns.set(m, b);
    }

    // Interactive Draggable Resolution Stage (with equal-MP cost curves + E/S/SE live drag handles!)
    const stage = mkEl("div", "c2c-is__res-stage");
    const dots = mkEl("div", "c2c-is__res-dots");
    const rings = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    rings.setAttribute("class", "c2c-is__res-rings");
    const readout = mkEl("div", "c2c-is__res-readout");
    const dimsEl = mkEl("span", "c2c-is__res-dims", "1024 × 1024");
    const metaEl = mkEl("span", "c2c-is__res-meta", "1.05 MP · 1:1");
    readout.append(dimsEl, metaEl);

    const rectEl = mkEl("div", "c2c-is__res-rect");
    const rLabel = mkEl("span", "c2c-is__res-rlabel", "1:1");
    const hE = mkEl("button", "c2c-is__res-h e"); hE.type = "button"; hE.title = "Drag to resize width";
    const hS = mkEl("button", "c2c-is__res-h s"); hS.type = "button"; hS.title = "Drag to resize height";
    const hSE = mkEl("button", "c2c-is__res-h se"); hSE.type = "button"; hSE.title = "Drag corner to scale (Shift unlocks aspect)";
    rectEl.append(rLabel, hE, hS, hSE);
    stage.append(dots, rings, readout, rectEl);

    // Editable W × H (or MP / Scale) + Swap + ½× + 2× row
    const dimRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const wInp = mkEl("input", "c2c-is__input c2c-is__num"); wInp.type = "number"; wInp.min = "16"; wInp.max = "16384"; wInp.title = "Target width (px)";
    const xSep = mkEl("span", "c2c-is__cap", "×");
    const hInp = mkEl("input", "c2c-is__input c2c-is__num"); hInp.type = "number"; hInp.min = "16"; hInp.max = "16384"; hInp.title = "Target height (px)";
    const singleInp = mkEl("input", "c2c-is__input c2c-is__num"); singleInp.type = "number"; singleInp.step = "0.05"; singleInp.hidden = true;
    const singleLbl = mkEl("span", "c2c-is__cap", "MP"); singleLbl.hidden = true;
    const swapBtn = mkEl("button", "c2c-is__btn", "⇄"); swapBtn.type = "button"; swapBtn.title = "Swap Width ↔ Height";
    const halfBtn = mkEl("button", "c2c-is__btn", "½×"); halfBtn.type = "button";
    const dblBtn = mkEl("button", "c2c-is__btn", "2×"); dblBtn.type = "button";
    const sockBtn = mkEl("button", "c2c-is__btn", "⚡W/H"); sockBtn.type = "button";
    sockBtn.title = "Expose width & height as connectable input sockets (for GetNode / SetNode)";
    sockBtn.onclick = () => {
        const mode = String(getW(node, "mode")?.value || "fit");
        if (mode === "megapixels") toggleWidgetInputSocket(node, "megapixels");
        else if (mode === "scale_by") toggleWidgetInputSocket(node, "scale_by");
        else {
            const already = hasVisibleWidgetSocket(node, "width") && hasVisibleWidgetSocket(node, "height");
            if (already && !isWidgetLinked(node, "width") && !isWidgetLinked(node, "height")) {
                toggleWidgetInputSocket(node, "width");
                toggleWidgetInputSocket(node, "height");
            } else {
                ensureWidgetInputSocket(node, "width");
                ensureWidgetInputSocket(node, "height");
            }
        }
        render();
        node.setDirtyCanvas?.(true, true);
    };
    dimRow.append(wInp, xSep, hInp, singleInp, singleLbl, swapBtn, halfBtn, dblBtn, sockBtn);

    wInp.addEventListener("change", () => {
        const v = Math.max(16, Math.min(16384, Math.round(Number(wInp.value) || 1024)));
        setW(node, "width", v);
        render();
    });
    hInp.addEventListener("change", () => {
        const v = Math.max(16, Math.min(16384, Math.round(Number(hInp.value) || 1024)));
        setW(node, "height", v);
        render();
    });
    singleInp.addEventListener("change", () => {
        const m = String(getW(node, "mode")?.value || "fit");
        const v = Math.max(0.05, Number(singleInp.value) || 1.0);
        setW(node, m === "megapixels" ? "megapixels" : "scale_by", v);
        render();
    });
    swapBtn.onclick = () => {
        const w = Math.round(numW(node, "width", 1024));
        const h = Math.round(numW(node, "height", 1024));
        setW(node, "width", h);
        setW(node, "height", w);
        render();
    };
    halfBtn.onclick = () => {
        const d = Math.max(1, numW(node, "divisible_by", 16));
        setW(node, "width", Math.max(16, snapDiv(numW(node, "width", 1024) * 0.5, d)));
        setW(node, "height", Math.max(16, snapDiv(numW(node, "height", 1024) * 0.5, d)));
        render();
    };
    dblBtn.onclick = () => {
        const d = Math.max(1, numW(node, "divisible_by", 16));
        setW(node, "width", Math.min(16384, snapDiv(numW(node, "width", 1024) * 2, d)));
        setW(node, "height", Math.min(16384, snapDiv(numW(node, "height", 1024) * 2, d)));
        render();
    };

    // Dragging E / S / SE handles on the live resolution stage
    let dragState = null;
    const startHandleDrag = (axis) => (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const curMode = String(getW(node, "mode")?.value || "fit");
        if (curMode === "megapixels" || curMode === "scale_by") setW(node, "mode", "fit");
        const w0 = Math.max(16, Math.round(numW(node, "width", 1024)));
        const h0 = Math.max(16, Math.round(numW(node, "height", 1024)));
        const rect = stage.getBoundingClientRect();
        const pxPerDim = Math.max(0.01, (Math.min(rect.width - 34, rect.height - 46)) / Math.max(w0, h0, 1024));
        dragState = { axis, startX: ev.clientX, startY: ev.clientY, w0, h0, pxPerDim, ratio: w0 / Math.max(1, h0) };
        try { ev.currentTarget.setPointerCapture(ev.pointerId); } catch (_e) { /* ignore */ }
    };
    const onHandleMove = (ev) => {
        if (!dragState) return;
        ev.stopPropagation();
        const d = ev.altKey ? 1 : Math.max(1, Math.round(numW(node, "divisible_by", 16)));
        const dx = (ev.clientX - dragState.startX) * 2 / dragState.pxPerDim;
        const dy = (ev.clientY - dragState.startY) * 2 / dragState.pxPerDim;
        let nw = dragState.w0, nh = dragState.h0;
        if (dragState.axis === "e") {
            nw = Math.min(8192, Math.max(64, snapDiv(dragState.w0 + dx, d)));
        } else if (dragState.axis === "s") {
            nh = Math.min(8192, Math.max(64, snapDiv(dragState.h0 + dy, d)));
        } else {
            if (ev.shiftKey) {
                nw = Math.min(8192, Math.max(64, snapDiv(dragState.w0 + dx, d)));
                nh = Math.min(8192, Math.max(64, snapDiv(dragState.h0 + dy, d)));
            } else {
                const delta = Math.abs(dx) >= Math.abs(dy) ? dx : dy * dragState.ratio;
                nw = Math.min(8192, Math.max(64, snapDiv(dragState.w0 + delta, d)));
                nh = Math.min(8192, Math.max(64, snapDiv(nw / dragState.ratio, d)));
            }
        }
        setW(node, "width", nw);
        setW(node, "height", nh);
        render();
    };
    const endHandleDrag = () => { dragState = null; };
    for (const [elH, ax] of [[hE, "e"], [hS, "s"], [hSE, "se"]]) {
        elH.addEventListener("pointerdown", startHandleDrag(ax));
        elH.addEventListener("pointermove", onHandleMove);
        elH.addEventListener("pointerup", endHandleDrag);
        elH.addEventListener("pointercancel", endHandleDrag);
    }

    // Resolution Presets
    const presRow = mkEl("div", "c2c-is__chips");
    for (const [lbl, pw, ph] of RESIZE_PRESETS) {
        const b = mkEl("button", "c2c-is__chip", lbl);
        b.type = "button";
        b.title = `${pw} × ${ph}`;
        b.onclick = () => {
            const cur = String(getW(node, "mode")?.value || "fit");
            if (cur === "megapixels" || cur === "scale_by") setW(node, "mode", "fit");
            setW(node, "width", pw);
            setW(node, "height", ph);
            render();
        };
        presRow.appendChild(b);
    }

    // Aspect Ratio Chips (keep current megapixel area!)
    const aspRow = mkEl("div", "c2c-is__chips");
    for (const a of ASPECT_CHIPS.slice(1)) {
        const b = mkEl("button", "c2c-is__chip", a.label);
        b.type = "button";
        b.title = `Keep current megapixels at ${a.label}`;
        b.onclick = () => {
            const area = Math.max(65536, numW(node, "width", 1024) * numW(node, "height", 1024));
            const d = Math.max(1, numW(node, "divisible_by", 16));
            const nw = snapDiv(Math.sqrt(area * a.ratio), d);
            const nh = snapDiv(nw / a.ratio, d);
            setW(node, "width", nw);
            setW(node, "height", nh);
            render();
        };
        aspRow.appendChild(b);
    }

    // Nuke Filter + Clamp row, then Divisible grid snap row (zero truncation on lanczos4!)
    const filtRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const filtLbl = mkEl("span", "c2c-is__cap", "Filter");
    const filtSel = mkEl("select", "c2c-is__select");
    filtSel.title = "32-bit float resampling kernel (Nuke Lanczos4 / Mitchell / Area)";
    const filtVals = getW(node, "interpolation")?.options?.values || ["lanczos4", "bicubic", "bilinear", "area", "nearest"];
    for (const fv of filtVals) {
        const opt = document.createElement("option");
        opt.value = fv;
        opt.textContent = fv;
        filtSel.appendChild(opt);
    }
    filtSel.addEventListener("change", () => { setW(node, "interpolation", filtSel.value); render(); });
    const clampBtn = mkEl("button", "c2c-is__chip", "Clamp SDR");
    clampBtn.type = "button";
    clampBtn.title = "Off preserves 32-bit HDR super-whites (> 1.0)";
    clampBtn.onclick = () => { setW(node, "clamp", !Boolean(getW(node, "clamp")?.value)); render(); };
    filtRow.append(filtLbl, filtSel, clampBtn);

    const divRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const divLbl = mkEl("span", "c2c-is__cap", "Grid");
    const divSeg = mkEl("div", "c2c-is__seg");
    const divBtns = new Map();
    for (const d of [1, 8, 16, 32, 64]) {
        const b = mkEl("button", "", `÷${d}`);
        b.type = "button";
        b.onclick = () => { setW(node, "divisible_by", d); render(); };
        divSeg.appendChild(b);
        divBtns.set(d, b);
    }
    divRow.append(divLbl, divSeg);

    let lastExec = null;
    const render = () => {
        const mode = String(getW(node, "mode")?.value || "fit");
        for (const [m, b] of modeBtns) b.classList.toggle("is-on", m === mode);
        const w = Math.max(16, Math.round(numW(node, "width", 1024)));
        const h = Math.max(16, Math.round(numW(node, "height", 1024)));
        const d = Math.max(1, Math.round(numW(node, "divisible_by", 16)));
        for (const [v, b] of divBtns) b.classList.toggle("is-on", v === d);
        filtSel.value = String(getW(node, "interpolation")?.value || filtVals[0]);
        clampBtn.classList.toggle("is-on", Boolean(getW(node, "clamp")?.value));

        const isSingle = mode === "megapixels" || mode === "scale_by";
        const wLinked = isWidgetLinked(node, "width");
        const hLinked = isWidgetLinked(node, "height");
        const sLinked = isWidgetLinked(node, mode === "megapixels" ? "megapixels" : "scale_by");
        wInp.hidden = isSingle;
        xSep.hidden = isSingle;
        hInp.hidden = isSingle;
        singleInp.hidden = !isSingle;
        singleLbl.hidden = !isSingle;
        wInp.disabled = wLinked;
        hInp.disabled = hLinked;
        singleInp.disabled = sLinked;
        wInp.placeholder = wLinked ? "⚡ Linked" : "W";
        hInp.placeholder = hLinked ? "⚡ Linked" : "H";
        wInp.style.borderColor = wLinked ? "var(--cu-accent)" : "";
        hInp.style.borderColor = hLinked ? "var(--cu-accent)" : "";
        sockBtn.classList.toggle("is-on", isSingle ? hasVisibleWidgetSocket(node, mode) : (hasVisibleWidgetSocket(node, "width") && hasVisibleWidgetSocket(node, "height")));
        if (document.activeElement !== wInp) wInp.value = wLinked ? "" : String(w);
        if (document.activeElement !== hInp) hInp.value = hLinked ? "" : String(h);
        if (isSingle) {
            const sv = mode === "megapixels" ? numW(node, "megapixels", 1.0) : numW(node, "scale_by", 1.0);
            if (document.activeElement !== singleInp) singleInp.value = sLinked ? "" : String(sv);
            singleLbl.textContent = sLinked ? "⚡" : (mode === "megapixels" ? "MP" : "×");
        }

        // Fit live draggable aspect rectangle + equal-MP curves in stage
        const sw = Math.max(180, stage.clientWidth || 300);
        const sh = Math.max(120, stage.clientHeight || 152);
        const maxRef = Math.max(w, h, 2048);
        const pxScale = Math.min((sw - 42) / maxRef, (sh - 44) / maxRef);
        const rw = Math.max(30, Math.min(sw - 28, Math.round(w * pxScale)));
        const rh = Math.max(24, Math.min(sh - 36, Math.round(h * pxScale)));
        rectEl.style.width = `${rw}px`;
        rectEl.style.height = `${rh}px`;
        rLabel.textContent = formatRatio(w, h).split(" ")[0];

        // Draw subtle 1 MP and 2 MP reference rings in SVG
        rings.setAttribute("viewBox", `0 0 ${sw} ${sh}`);
        const cx = sw * 0.5, cy = (sh + 20) * 0.5;
        const r1 = Math.round(1024 * pxScale * 0.5);
        const r2 = Math.round(1448 * pxScale * 0.5);
        rings.innerHTML = `<rect x="${cx - r1}" y="${cy - r1}" width="${r1 * 2}" height="${r1 * 2}" rx="3" fill="none" stroke="rgba(225,29,72,0.22)" stroke-dasharray="3 3"/>`
            + `<rect x="${cx - r2}" y="${cy - r2}" width="${r2 * 2}" height="${r2 * 2}" rx="3" fill="none" stroke="rgba(225,29,72,0.12)" stroke-dasharray="3 3"/>`;

        if (mode === "megapixels") {
            const mp = numW(node, "megapixels", 1.0);
            dimsEl.textContent = `${mp.toFixed(2)} MP target`;
            metaEl.textContent = lastExec ? `${lastExec.in_w}×${lastExec.in_h} → ${lastExec.out_w}×${lastExec.out_h}` : `÷${d}`;
        } else if (mode === "scale_by") {
            const sc = numW(node, "scale_by", 1.0);
            dimsEl.textContent = `${sc.toFixed(2)}× scale`;
            metaEl.textContent = lastExec ? `${lastExec.in_w}×${lastExec.in_h} → ${lastExec.out_w}×${lastExec.out_h}` : `÷${d}`;
        } else {
            dimsEl.textContent = `${w} × ${h}`;
            const mp = ((w * h) / 1e6).toFixed(2);
            const gridOk = (w % d === 0 && h % d === 0) ? `÷${d} ✓` : `→ ÷${d}`;
            metaEl.textContent = `${mp} MP · ${formatRatio(w, h)} · ${gridOk}`;
        }
    };

    root.append(modeSeg, stage, dimRow, presRow, aspRow, filtRow, divRow);
    const domW = node.addDOMWidget("c2c_resize_studio", "c2c_resize_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    const pinned = pinCompactWidget(node, domW, root, 390, 390);
    const ro = new ResizeObserver(render);
    ro.observe(stage);
    const origRem = node.onRemoved;
    node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    node.__c2cImageSuiteSync = () => { hideRedundantSectionBar(node); render(); pinned.measure(); };

    for (const k of ["mode", "width", "height", "megapixels", "scale_by", "interpolation", "divisible_by", "clamp"]) {
        watchW(node, k, render);
    }
    const updateOutputSlotDims = (info) => {
        if (!info || !node.outputs) return;
        const ow = info.out_w, oh = info.out_h;
        if (node.outputs[2]) node.outputs[2].label = ow ? `width: ${ow}` : "width";
        if (node.outputs[3]) node.outputs[3].label = oh ? `height: ${oh}` : "height";
        node.graph?.trigger?.("node:slot-label:changed", { nodeId: node.id, slotType: window.LiteGraph?.OUTPUT ?? 2 });
        node.setDirtyCanvas?.(true, true);
    };
    if (node.properties?._c2cResizeLastExec) {
        lastExec = node.properties._c2cResizeLastExec;
        updateOutputSlotDims(lastExec);
    }
    attachConvertWidgetMenu(node, ["width", "height", "megapixels", "scale_by", "mode", "interpolation", "divisible_by", "clamp"]);
    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function () {
        const r = origConn?.apply(this, arguments);
        render();
        return r;
    };
    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_resize_info?.[0];
        if (info) {
            lastExec = info;
            node.properties = node.properties || {};
            node.properties._c2cResizeLastExec = info;
            updateOutputSlotDims(info);
            render();
        }
    };
    render();
}

// ── 4. SaveImageC2C — AusBoss-Beating Studio Save Card + Folder Browser + Lightbox ───────────

const SAVE_FORMAT_PILLS = [
    ["PNG (8-bit)", "PNG 8"],
    ["PNG (16-bit)", "PNG 16"],
    ["WebP (lossless)", "WebP"],
    ["WebP (lossy)", "WebP Q"],
    ["JPEG", "JPG"],
    ["JPEG XL (.jxl)", "JXL"],
    ["TIFF (16-bit)", "TIFF 16"],
    ["EXR (16-bit half)", "EXR 16f"],
    ["EXR (32-bit float)", "EXR 32f"],
];

const SAVE_EXT = {
    "PNG (8-bit)": ".png", "PNG (16-bit)": ".png",
    "WebP (lossless)": ".webp", "WebP (lossy)": ".webp",
    "JPEG": ".jpg", "JPEG XL (.jxl)": ".jxl",
    "TIFF (16-bit)": ".tiff", "EXR (16-bit half)": ".exr", "EXR (32-bit float)": ".exr",
};

function attachSaveImageStudio(node) {
    if (node.__c2cSaveStudio) return;
    node.__c2cSaveStudio = true;
    ensureSuiteStyles();

    // Hide all raw widgets — ONE cohesive Obsidian Save Studio card (beats AusBoss SaveImage!)
    for (const k of ["filename_prefix", "format", "quality", "subfolder", "embed_metadata", "save_alpha", "clamp_sdr", "overwrite"]) {
        hideRawWidget(getW(node, k));
    }
    hideRedundantSectionBar(node);

    const root = mkEl("div", "c2c-is c2c-is--card");
    stopCanvasLeak(root);

    // Folder row + Browse popup
    const folderRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const folderInp = mkEl("input", "c2c-is__input");
    folderInp.placeholder = "ComfyUI/output (subfolder)";
    const browseBtn = mkEl("button", "c2c-is__btn", "Browse");
    browseBtn.type = "button";
    folderRow.append(folderInp, browseBtn);

    // Filename prefix + quick token chips
    const nameRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const nameInp = mkEl("input", "c2c-is__input");
    nameInp.placeholder = "filename_prefix";
    const copyBtn = mkEl("button", "c2c-is__btn", "Copy");
    copyBtn.type = "button";
    copyBtn.title = "Copy saved file path to clipboard";
    nameRow.append(nameInp, copyBtn);

    const tokenRow = mkEl("div", "c2c-is__chips");
    for (const [lbl, suffix] of [["+Date", `_${new Date().toISOString().slice(0, 10)}`], ["+VFX", "_vfx"], ["+Plate", "_plate"], ["+Final", "_final"]]) {
        const ch = mkEl("button", "c2c-is__chip", lbl);
        ch.type = "button";
        ch.onclick = () => {
            const cur = String(getW(node, "filename_prefix")?.value || "C2C_img");
            const next = cur.includes(suffix) ? cur.replace(suffix, "") : cur + suffix;
            setW(node, "filename_prefix", next);
            savedInfo = null;
            sync();
        };
        tokenRow.appendChild(ch);
    }

    // Live Path Preview Terminal
    const term = mkEl("div", "c2c-is__term");
    const termSub = mkEl("div", "c2c-is__term-sub", "ComfyUI/output/");
    const termName = mkEl("div", "c2c-is__term-name", "C2C_img_00001.png");
    term.append(termSub, termName);

    // Format Grid Pills
    const fmtGrid = mkEl("div", "c2c-is__chips");
    const fmtBtns = new Map();
    for (const [val, lbl] of SAVE_FORMAT_PILLS) {
        const b = mkEl("button", "c2c-is__chip", lbl);
        b.type = "button";
        b.title = val;
        b.onclick = () => { setW(node, "format", val); savedInfo = null; sync(); };
        fmtGrid.appendChild(b);
        fmtBtns.set(val, b);
    }

    // Contextual Quality slider (shown ONLY for lossy formats: JPEG / WebP lossy / JXL)
    const qualRow = mkEl("div", "c2c-is__rot");
    const qualLbl = mkEl("span", "c2c-is__cap", "Quality");
    const qualSlider = document.createElement("input");
    qualSlider.type = "range"; qualSlider.min = "1"; qualSlider.max = "100"; qualSlider.step = "1";
    const qualVal = mkEl("span", "c2c-is__hud-badge", "95%");
    qualSlider.addEventListener("input", () => {
        const v = Math.max(1, Math.min(100, Math.round(Number(qualSlider.value) || 95)));
        setW(node, "quality", v);
        qualVal.textContent = `${v}%`;
    });
    qualRow.append(qualLbl, qualSlider, qualVal);

    // Quick Boolean Toggle Chips
    const togRow = mkEl("div", "c2c-is__chips");
    const togDefs = [
        ["embed_metadata", "Workflow Meta"],
        ["save_alpha", "Alpha"],
        ["overwrite", "Overwrite"],
        ["clamp_sdr", "Clamp SDR"],
    ];
    const togBtns = new Map();
    for (const [k, lbl] of togDefs) {
        const b = mkEl("button", "c2c-is__chip", lbl);
        b.type = "button";
        b.onclick = () => { setW(node, k, !Boolean(getW(node, k)?.value)); sync(); };
        togRow.appendChild(b);
        togBtns.set(k, b);
    }

    // Saved Preview Stage (clean placeholder before first run, live lightbox thumbnail after!)
    const emptyStage = mkEl("div", "c2c-is__save-empty");
    emptyStage.innerHTML = `<b>OUTPUT PREVIEW</b><span>Queue to save &amp; inspect full-res image · Click to zoom</span>`;
    const thumb = document.createElement("img");
    thumb.className = "c2c-is__thumb";
    thumb.hidden = true;
    let thumbUrl = "";
    thumb.onclick = () => openLightbox(thumbUrl, savedInfo?.file_path || "");
    const hud = mkEl("div", "c2c-is__hud");
    hud.hidden = true;

    let savedInfo = null;
    let pinned = null;
    thumb.onload = () => pinned?.measure?.(true);
    const LOSSY_FMTS = new Set(["JPEG", "WebP (lossy)", "JPEG XL (.jxl)"]);
    const sync = () => {
        const sub = String(getW(node, "subfolder")?.value || "").trim();
        const pref = String(getW(node, "filename_prefix")?.value || "C2C_img").trim();
        const fmt = String(getW(node, "format")?.value || "PNG (16-bit)");
        const qual = Math.round(numW(node, "quality", 95));
        if (document.activeElement !== folderInp) folderInp.value = sub;
        if (document.activeElement !== nameInp) nameInp.value = pref;
        for (const [v, b] of fmtBtns) b.classList.toggle("is-on", v === fmt);
        for (const [k, b] of togBtns) b.classList.toggle("is-on", Boolean(getW(node, k)?.value));
        const prevQualDisp = qualRow.style.display;
        qualRow.style.display = LOSSY_FMTS.has(fmt) ? "flex" : "none";
        const prevHudHidden = hud.hidden;
        qualSlider.value = String(qual);
        qualVal.textContent = `${qual}%`;

        term.classList.toggle("is-saved", Boolean(savedInfo?.file_path));
        if (savedInfo?.file_path) {
            termSub.textContent = savedInfo.subfolder ? `ComfyUI/output/${savedInfo.subfolder}/` : "ComfyUI/output/";
            termName.textContent = `${savedInfo.filename || savedInfo.file_path} (${savedInfo.size_kb || 0} KB)`;
            hud.hidden = false;
            hud.textContent = "";
            if (savedInfo.width && savedInfo.height) {
                hud.appendChild(mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--violet", `${savedInfo.width}×${savedInfo.height}`));
            }
            hud.appendChild(mkEl("span", "c2c-is__hud-badge", `${savedInfo.count || 1} file(s)`));
            hud.appendChild(mkEl("span", "c2c-is__hud-badge", savedInfo.format || fmt));
            const pk = Number(savedInfo.hdr_peak);
            if (Number.isFinite(pk) && pk > 1.001) {
                hud.appendChild(mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--hdr", `HDR ${pk.toFixed(2)} (+${Math.log2(pk).toFixed(1)} EV)`));
            }
        } else {
            const ext = SAVE_EXT[fmt] || ".png";
            const ov = Boolean(getW(node, "overwrite")?.value);
            termSub.textContent = sub ? `ComfyUI/output/${sub}/` : "ComfyUI/output/";
            termName.textContent = `${pref}${ov ? "" : "_00001"}${ext}`;
        }
        if (prevQualDisp !== qualRow.style.display || prevHudHidden !== hud.hidden) {
            pinned?.measure?.(true);
        }
    };

    folderInp.addEventListener("change", () => { setW(node, "subfolder", folderInp.value.trim()); savedInfo = null; sync(); });
    nameInp.addEventListener("change", () => { setW(node, "filename_prefix", nameInp.value.trim() || "C2C_img"); savedInfo = null; sync(); });
    browseBtn.onclick = () => openOutputBrowser(browseBtn, folderInp.value, (picked) => {
        setW(node, "subfolder", picked);
        savedInfo = null;
        sync();
    });
    copyBtn.onclick = async () => {
        const txt = savedInfo?.file_path || `${termSub.textContent}${termName.textContent}`;
        try {
            await navigator.clipboard.writeText(txt);
            copyBtn.textContent = "Copied ✓";
            setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        } catch (_e) { /* ignore */ }
    };

    root.append(
        mkEl("div", "c2c-is__cap", "Folder"), folderRow,
        mkEl("div", "c2c-is__cap", "Filename"), nameRow, tokenRow,
        mkEl("div", "c2c-is__cap", "Path preview"), term,
        mkEl("div", "c2c-is__cap", "Format"), fmtGrid, qualRow, togRow, emptyStage, thumb, hud,
    );
    const domW = node.addDOMWidget("c2c_save_image_studio", "c2c_save_image_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    pinned = pinCompactWidget(node, domW, root, 370, 440);
    node.__c2cImageSuiteSync = () => { hideRedundantSectionBar(node); sync(); pinned.measure(); };

    for (const k of ["subfolder", "filename_prefix", "format", "quality", "embed_metadata", "save_alpha", "overwrite", "clamp_sdr"]) {
        watchW(node, k, sync);
    }
    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_save_image?.[0];
        if (info) savedInfo = info;
        const firstImg = msg?.images?.[0];
        if (firstImg?.filename) {
            thumbUrl = viewUrl(firstImg);
            thumb.src = thumbUrl;
            thumb.hidden = false;
            emptyStage.hidden = true;
        }
        sync();
        pinned?.measure?.(true);
    };
    sync();
}

// ── 5. MaskByTouchC2C — Full Interactive SAM 3 Click/Box Canvas Studio ───────────────────────

function attachMaskByTouchStudio(node) {
    if (node.__c2cMaskTouchStudio) return;
    node.__c2cMaskTouchStudio = true;
    ensureSuiteStyles();

    // Hide raw JSON text widgets — canvas is the source of truth (values still serialize cleanly!)
    hideRawWidget(getW(node, "points_json"));
    hideRawWidget(getW(node, "boxes_json"));

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    let tool = "pos"; // "pos" | "neg" | "box"
    let viewMode = "overlay"; // "overlay" | "mask" | "cutout"
    let autoSegment = true;
    let srcRef = null;
    let baseImg = null;
    let matteImg = null;
    let matteBlobUrl = null;
    let imgW = 1024, imgH = 1024;
    let boxDrag = null; // { x1, y1, x2, y2 } normalized 0..1
    let busy = false;
    let lastCov = null;
    let lastMs = null;
    let standInNote = null;

    const readPoints = () => {
        try {
            const arr = JSON.parse(String(getW(node, "points_json")?.value || "[]"));
            return Array.isArray(arr) ? arr : [];
        } catch (_e) { return []; }
    };
    const writePoints = (pts) => setW(node, "points_json", JSON.stringify(pts));
    const readBoxes = () => {
        try {
            const arr = JSON.parse(String(getW(node, "boxes_json")?.value || "[]"));
            return Array.isArray(arr) ? arr : [];
        } catch (_e) { return []; }
    };
    const writeBoxes = (bxs) => setW(node, "boxes_json", JSON.stringify(bxs));

    // Toolbar: + Point | − Cut | ▭ Box | Undo | Clear | Segment
    const bar = mkEl("div", "c2c-is__row");
    const toolSeg = mkEl("div", "c2c-is__seg");
    const toolBtns = new Map();
    for (const [k, lbl] of [["pos", "+ Keep"], ["neg", "− Cut"], ["box", "▭ Box"]]) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.onclick = () => { tool = k; syncBar(); };
        toolSeg.appendChild(b);
        toolBtns.set(k, b);
    }
    const undoBtn = mkEl("button", "c2c-is__btn", "↶");
    undoBtn.type = "button"; undoBtn.title = "Undo last point/box";
    const clearBtn = mkEl("button", "c2c-is__btn c2c-is__btn--danger", "Clear");
    clearBtn.type = "button";
    const segBtn = mkEl("button", "c2c-is__btn c2c-is__btn--primary", "SAM 3");
    segBtn.type = "button"; segBtn.title = "Run live SAM 3 preview now";
    bar.append(toolSeg, undoBtn, clearBtn, segBtn);

    // View mode bar
    const viewRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const viewSeg = mkEl("div", "c2c-is__seg");
    const viewBtns = new Map();
    for (const [k, lbl] of [["overlay", "Crimson Matte"], ["mask", "B&W Alpha"], ["cutout", "Cut-Out"]]) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.onclick = () => { viewMode = k; syncBar(); if (srcRef) runLivePreview(); };
        viewSeg.appendChild(b);
        viewBtns.set(k, b);
    }
    const autoBtn = mkEl("button", "c2c-is__chip is-on", "Auto");
    autoBtn.type = "button";
    autoBtn.title = "Automatically run live SAM 3 preview on each click";
    autoBtn.onclick = () => { autoSegment = !autoSegment; syncBar(); };
    viewRow.append(viewSeg, autoBtn);

    // Responsive Canvas stage (fills node height cleanly!)
    const stageWrap = mkEl("div", "c2c-is__stage");
    const canvas = document.createElement("canvas");
    stageWrap.appendChild(canvas);

    // HUD
    const hud = mkEl("div", "c2c-is__hud");

    const syncBar = () => {
        for (const [k, b] of toolBtns) b.classList.toggle("is-on", k === tool);
        for (const [k, b] of viewBtns) b.classList.toggle("is-on", k === viewMode);
        autoBtn.classList.toggle("is-on", autoSegment);
        segBtn.disabled = busy || !srcRef;
        segBtn.textContent = busy ? "SAM 3…" : "SAM 3";
        const pts = readPoints();
        const posN = pts.filter((p) => Number(p.label ?? 1) > 0).length;
        const negN = pts.length - posN;
        const boxN = readBoxes().length;
        hud.textContent = "";
        hud.appendChild(mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--violet", `+${posN} / −${negN}` + (boxN ? ` · ${boxN} box` : "")));
        if (lastCov !== null) hud.appendChild(mkEl("span", "c2c-is__hud-badge", `${lastCov}% area`));
        if (lastMs !== null) hud.appendChild(mkEl("span", "c2c-is__hud-badge", `${lastMs} ms`));
        if (standInNote) {
            const note = mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--warn", "approximate, no SAM 3");
            note.title = standInNote;
            hud.appendChild(note);
        }
        hud.appendChild(mkEl("span", "c2c-is__gal-meta", "L-Click + · R-Click − · Shift+Drag Box"));
    };

    let stageGeom = null;
    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(140, Math.round(canvas.clientWidth || r.width || 320));
        const H = Math.max(140, Math.round(canvas.clientHeight || r.height || 250));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr);
            canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "rgb(6, 5, 11)";
        ctx.fillRect(0, 0, W, H);

        const activeImg = matteImg || baseImg;
        const iw = activeImg?.naturalWidth || imgW;
        const ih = activeImg?.naturalHeight || imgH;
        const pad = 8;
        const sc = Math.min((W - pad * 2) / Math.max(1, iw), (H - pad * 2) / Math.max(1, ih));
        const dw = iw * sc, dh = ih * sc;
        const ox = (W - dw) * 0.5, oy = (H - dh) * 0.5;
        stageGeom = { ox, oy, dw, dh };

        if (activeImg) {
            ctx.drawImage(activeImg, ox, oy, dw, dh);
        } else {
            ctx.strokeStyle = "rgba(225,29,72,0.34)";
            ctx.strokeRect(ox + 0.5, oy + 0.5, dw - 1, dh - 1);
            ctx.fillStyle = "rgb(165, 155, 168)";
            ctx.font = "600 11px system-ui,sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("Connect image & run once — click to segment", W * 0.5, H * 0.5, Math.max(100, W - 24));
        }

        // Draw boxes
        const boxes = readBoxes();
        const allBoxes = boxDrag ? [...boxes, [boxDrag.x1, boxDrag.y1, boxDrag.x2, boxDrag.y2]] : boxes;
        for (const b of allBoxes) {
            if (!Array.isArray(b) || b.length < 4) continue;
            const bx1 = ox + Math.min(b[0], b[2]) * dw;
            const by1 = oy + Math.min(b[1], b[3]) * dh;
            const bw = Math.abs(b[2] - b[0]) * dw;
            const bh = Math.abs(b[3] - b[1]) * dh;
            ctx.fillStyle = "rgba(225,29,72,0.16)";
            ctx.fillRect(bx1, by1, bw, bh);
            ctx.strokeStyle = "rgb(251, 113, 133)";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([5, 3]);
            ctx.strokeRect(bx1, by1, bw, bh);
            ctx.setLineDash([]);
        }

        // Draw positive/negative reticles
        for (const p of readPoints()) {
            const px = ox + Number(p.x || 0) * dw;
            const py = oy + Number(p.y || 0) * dh;
            const pos = Number(p.label ?? 1) > 0;
            ctx.beginPath();
            ctx.arc(px, py, 6.5, 0, Math.PI * 2);
            ctx.fillStyle = pos ? "rgb(34, 197, 94)" : "rgb(225, 29, 72)";
            ctx.fill();
            ctx.lineWidth = 1.8;
            ctx.strokeStyle = "rgb(8, 6, 15)";
            ctx.stroke();
            ctx.fillStyle = "rgb(255, 255, 255)";
            ctx.font = "800 11px ui-monospace,monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(pos ? "+" : "−", px, py + 0.5);
        }
    };

    let previewAbort = null;
    const runLivePreview = async () => {
        if (!srcRef) return;
        const pts = readPoints();
        const bxs = readBoxes();
        if (!pts.length && !bxs.length) {
            matteImg = null;
            lastCov = 0;
            standInNote = null;
            draw();
            syncBar();
            return;
        }
        if (previewAbort) previewAbort.abort();
        previewAbort = new AbortController();
        busy = true;
        syncBar();
        try {
            const resp = await api.fetchApi("/c2c/image_suite/touch_preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image_ref: srcRef,
                    points: pts,
                    boxes: bxs,
                    expand_px: Math.round(numW(node, "expand_px", 0)),
                    feather_px: numW(node, "feather_px", 0),
                    fill_holes: Boolean(getW(node, "fill_holes")?.value),
                    invert: Boolean(getW(node, "invert")?.value),
                    view: viewMode,
                }),
                signal: previewAbort.signal,
            });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            lastCov = resp.headers.get("X-C2C-Coverage");
            lastMs = resp.headers.get("X-C2C-Render-Ms");
            standInNote = resp.headers.get("X-C2C-Stand-In") || null;
            const blob = await resp.blob();
            const nextUrl = URL.createObjectURL(blob);
            const im = new Image();
            im.onload = () => {
                if (matteBlobUrl) URL.revokeObjectURL(matteBlobUrl);
                matteBlobUrl = nextUrl;
                matteImg = im;
                draw();
            };
            im.src = nextUrl;
        } catch (_e) {
            // Abort or transient error
        } finally {
            busy = false;
            syncBar();
        }
    };

    const normCoords = (ev) => {
        if (!stageGeom) return null;
        const r = canvas.getBoundingClientRect();
        const sx = (canvas.clientWidth || r.width || 1) / Math.max(1, r.width);
        const sy = (canvas.clientHeight || r.height || 1) / Math.max(1, r.height);
        const cx = (ev.clientX - r.left) * sx;
        const cy = (ev.clientY - r.top) * sy;
        const x = (cx - stageGeom.ox) / Math.max(1, stageGeom.dw);
        const y = (cy - stageGeom.oy) / Math.max(1, stageGeom.dh);
        if (x < 0 || x > 1 || y < 0 || y > 1) return null;
        return [Number(x.toFixed(4)), Number(y.toFixed(4))];
    };

    canvas.addEventListener("contextmenu", (e) => { e.preventDefault(); e.stopPropagation(); });
    canvas.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        const pt = normCoords(ev);
        if (!pt) return;
        const isBox = tool === "box" || ev.shiftKey;
        if (isBox && ev.button === 0) {
            canvas.setPointerCapture(ev.pointerId);
            boxDrag = { x1: pt[0], y1: pt[1], x2: pt[0], y2: pt[1] };
            draw();
            return;
        }
        // Left-click = positive (or active tool), Right-click / Alt+click = negative
        const label = (ev.button === 2 || ev.altKey || tool === "neg") ? 0 : 1;
        const pts = readPoints();
        pts.push({ x: pt[0], y: pt[1], label });
        writePoints(pts);
        draw();
        syncBar();
        if (autoSegment && srcRef) runLivePreview();
    });
    canvas.addEventListener("pointermove", (ev) => {
        if (!boxDrag || !stageGeom) return;
        ev.stopPropagation();
        const r = canvas.getBoundingClientRect();
        const sx = (canvas.clientWidth || r.width || 1) / Math.max(1, r.width);
        const sy = (canvas.clientHeight || r.height || 1) / Math.max(1, r.height);
        const cx = (ev.clientX - r.left) * sx;
        const cy = (ev.clientY - r.top) * sy;
        boxDrag.x2 = Math.max(0, Math.min(1, Number(((cx - stageGeom.ox) / Math.max(1, stageGeom.dw)).toFixed(4))));
        boxDrag.y2 = Math.max(0, Math.min(1, Number(((cy - stageGeom.oy) / Math.max(1, stageGeom.dh)).toFixed(4))));
        draw();
    });
    canvas.addEventListener("pointerup", (ev) => {
        if (!boxDrag) return;
        try { canvas.releasePointerCapture(ev.pointerId); } catch (_e) { /* ignore */ }
        const b = [Math.min(boxDrag.x1, boxDrag.x2), Math.min(boxDrag.y1, boxDrag.y2),
                   Math.max(boxDrag.x1, boxDrag.x2), Math.max(boxDrag.y1, boxDrag.y2)];
        boxDrag = null;
        if ((b[2] - b[0]) > 0.01 && (b[3] - b[1]) > 0.01) {
            writeBoxes([b]);
            if (autoSegment && srcRef) runLivePreview();
        }
        draw();
        syncBar();
    });

    undoBtn.onclick = () => {
        const pts = readPoints();
        if (pts.length) {
            pts.pop();
            writePoints(pts);
        } else {
            const bxs = readBoxes();
            if (bxs.length) { bxs.pop(); writeBoxes(bxs); }
        }
        draw(); syncBar();
        if (autoSegment && srcRef) runLivePreview();
    };
    clearBtn.onclick = () => {
        writePoints([]);
        writeBoxes([]);
        matteImg = null;
        lastCov = null;
        draw(); syncBar();
    };
    segBtn.onclick = () => runLivePreview();

    for (const k of ["expand_px", "feather_px", "fill_holes", "invert"]) {
        watchW(node, k, () => { if (autoSegment && srcRef && (readPoints().length || readBoxes().length)) runLivePreview(); });
    }

    const ro = new ResizeObserver(() => draw());
    ro.observe(stageWrap);

    root.append(bar, viewRow, stageWrap, hud);
    const domW = node.addDOMWidget("c2c_mask_touch_studio", "c2c_mask_touch_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    fillStageWidget(node, domW, root, { minW: 380, minH: 350 });
    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(380, node.size[0] || 0), Math.max(520, node.size[1] || 0)]);
    }
    node.__c2cImageSuiteSync = () => { syncBar(); draw(); };

    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_touch_preview?.[0];
        if (!info) return;
        srcRef = info.src || null;
        imgW = info.width || imgW;
        imgH = info.height || imgH;
        if (info.coverage_pct != null) lastCov = String(info.coverage_pct);
        const sm = String(info.summary || "");
        const barIdx = sm.indexOf("|");
        standInNote = barIdx >= 0 ? (sm.slice(barIdx + 1).trim() || null) : null;
        if (srcRef) {
            const im = new Image();
            im.onload = () => { baseImg = im; draw(); };
            im.src = viewUrl(srcRef);
        }
        if (info.overlay && info.overlay !== srcRef) {
            const ov = new Image();
            ov.onload = () => { matteImg = ov; draw(); };
            ov.src = viewUrl(info.overlay);
        }
        syncBar();
    };
    const origRem = node.onRemoved;
    node.onRemoved = function () {
        ro.disconnect();
        if (matteBlobUrl) URL.revokeObjectURL(matteBlobUrl);
        return origRem?.apply(this, arguments);
    };

    syncBar();
    setTimeout(draw, 60);
}

// ── 6. MaskByNameC2C — Semantic VFX Tag-Chip Masker ──────────────────────────────────────────

const VFX_MASK_TAGS = ["person", "face", "hair", "skin", "hands", "eyes", "mouth", "clothes", "jewelry", "background", "sky"];

function attachMaskByNameStudio(node) {
    if (node.__c2cMaskNameStudio) return;
    node.__c2cMaskNameStudio = true;
    ensureSuiteStyles();

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    const chips = mkEl("div", "c2c-is__chips");
    const chipBtns = new Map();
    const parseTags = () => String(getW(node, "prompt")?.value || "")
        .split(",").map((s) => s.trim()).filter(Boolean);
    const toggleTag = (tag) => {
        const cur = parseTags();
        const idx = cur.findIndex((t) => t.toLowerCase() === tag.toLowerCase());
        if (idx >= 0) cur.splice(idx, 1);
        else cur.push(tag);
        setW(node, "prompt", cur.join(", "));
        sync();
    };
    for (const tag of VFX_MASK_TAGS) {
        const b = mkEl("button", "c2c-is__chip", tag);
        b.type = "button";
        b.onclick = () => toggleTag(tag);
        chips.appendChild(b);
        chipBtns.set(tag, b);
    }

    const thumb = document.createElement("img");
    thumb.className = "c2c-is__thumb";
    thumb.hidden = true;
    let thumbUrl = "";
    thumb.onclick = () => openLightbox(thumbUrl, String(getW(node, "prompt")?.value || "Mask by Name"));
    const hud = mkEl("div", "c2c-is__hud");
    hud.hidden = true;

    const sync = () => {
        const active = new Set(parseTags().map((t) => t.toLowerCase()));
        for (const [tag, b] of chipBtns) b.classList.toggle("is-on", active.has(tag));
    };

    root.append(mkEl("div", "c2c-is__cap", "Quick VFX Targets"), chips, thumb, hud);
    const domW = node.addDOMWidget("c2c_mask_name_studio", "c2c_mask_name_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    const pinned = pinCompactWidget(node, domW, root, 360, 100);
    thumb.onload = () => pinned?.measure?.(true);
    node.__c2cImageSuiteSync = () => { hideRedundantSectionBar(node); sync(); pinned.measure(); };

    watchW(node, "prompt", sync);
    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_name_mask?.[0];
        if (!info) return;
        if (info.overlay) {
            thumbUrl = viewUrl(info.overlay);
            thumb.src = thumbUrl;
            thumb.hidden = false;
        }
        hud.hidden = false;
        hud.textContent = "";
        hud.appendChild(mkEl("span", "c2c-is__hud-badge c2c-is__hud-badge--violet", `Found: ${info.found ?? 0}`));
        hud.appendChild(mkEl("span", "c2c-is__hud-badge", `${info.coverage_pct ?? 0}% coverage`));
        pinned?.measure?.(true);
    };
    sync();
}

// ── 7. Wave 2 & 3 VFX Precision Preset Bars ──────────────────────────────────────────────────

const VFX_PRESET_BARS = {
    RealignToSourceC2C: {
        title: "Alignment Presets",
        presets: [
            ["Fast Phase", { method: "phase_correlation", border_mode: "source_fill" }],
            ["Sub-px Shift", { method: "ecc_translation", border_mode: "source_fill" }],
            ["Affine Lock", { method: "ecc_affine", border_mode: "source_fill" }],
            ["Perspective", { method: "ecc_homography", border_mode: "source_fill" }],
        ],
    },
    ImageToolboxC2C: {
        title: "Grade & Transform Presets",
        presets: [
            ["+1 EV Lift", { exposure_ev: 1.0, gamma: 1.05, contrast: 1.0 }],
            ["Crisp Plate", { sharpen: 0.35, contrast: 1.08, saturation: 1.05 }],
            ["De-Noise Soft", { denoise: 0.35, sharpen: 0.0 }],
            ["Flip H", { flip: "horizontal" }],
            ["Rot 90° CCW", { rotate_90: "90" }],
            ["Reset", { exposure_ev: 0.0, lift: 0.0, gamma: 1.0, gain: 1.0, contrast: 1.0, saturation: 1.0, sharpen: 0.0, denoise: 0.0, flip: "none", rotate_90: "0" }],
        ],
    },
    LaMaInpaintC2C: {
        title: "Clean-Plate Presets",
        presets: [
            ["Wire/Rig", { mask_grow_px: 4, feather_px: 2.0 }],
            ["Object Remove", { mask_grow_px: 10, feather_px: 5.0 }],
            ["Soft Patch", { mask_grow_px: 6, feather_px: 8.0 }],
        ],
    },
};

function attachPresetBar(node, spec) {
    if (node.__c2cVfxPresetBar) return;
    node.__c2cVfxPresetBar = true;
    ensureSuiteStyles();

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);
    const row = mkEl("div", "c2c-is__chips");
    for (const [label, vals] of spec.presets) {
        const b = mkEl("button", "c2c-is__chip", label);
        b.type = "button";
        b.onclick = () => {
            for (const [k, v] of Object.entries(vals)) setW(node, k, v);
        };
        row.appendChild(b);
    }
    root.append(mkEl("div", "c2c-is__cap", spec.title), row);
    hideRedundantSectionBar(node);
    const domW = node.addDOMWidget("c2c_vfx_preset_bar", "c2c_vfx_preset_bar", root, {
        serialize: false, hideOnZoom: false,
    });
    const pinned = pinCompactWidget(node, domW, root, 360, 64);
    node.__c2cImageSuiteSync = () => { hideRedundantSectionBar(node); pinned.measure(); };
}

// ── Extension Registration ───────────────────────────────────────────────────────────────────

const ATTACHERS = {
    LoadImageC2C: attachLoadImageStudio,
    ImageCropRotatePadC2C: attachCropRotatePadStudio,
    ImageResizeC2C: attachResizeStudio,
    SaveImageC2C: attachSaveImageStudio,
    MaskByTouchC2C: attachMaskByTouchStudio,
    MaskByNameC2C: attachMaskByNameStudio,
};

(__c2cLazyExtDef = {
    name: "C2C.ImageSuite",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        const attach = ATTACHERS[name];
        const presetSpec = VFX_PRESET_BARS[name];
        if (!attach && !presetSpec) return;

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (attach) attach(this);
            else if (presetSpec) attachPresetBar(this, presetSpec);
            const convNames = (this.widgets || [])
                .filter((w) => w && w.name && !w.name.startsWith("_") && w.serialize !== false && w.type !== "button" && !String(w.type || "").startsWith("c2c_"))
                .map((w) => w.name);
            attachConvertWidgetMenu(this, convNames);
            return r;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origConfigure?.apply(this, arguments);
            const run = () => { try { this.__c2cImageSuiteSync?.(); } catch (_e) { /* ignore */ } };
            queueMicrotask(run);
            setTimeout(run, 0);
            return r;
        };
    },
});
export const extensionDef = __c2cLazyExtDef;
