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

const STYLE_ID = "c2c-image-suite-v3";

function ensureSuiteStyles() {
    ensureStyles();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-is{box-sizing:border-box;width:100%;display:flex;flex-direction:column;gap:5px;padding:2px 2px 4px;
  background:transparent;border:none;color:#ece7f8;
  font:11.5px/1.35 var(--cu-font-ui,system-ui,-apple-system,Segoe UI,sans-serif);user-select:none}
.c2c-is--fill{height:100%;overflow:hidden}
.c2c-is *{box-sizing:border-box}
.c2c-is__row{display:flex;align-items:center;gap:4px;flex-wrap:wrap;flex:none}
.c2c-is__row--nowrap{flex-wrap:nowrap}
.c2c-is__cap{font:600 9.5px/1 var(--cu-font-mono,ui-monospace,monospace);letter-spacing:.09em;text-transform:uppercase;
  color:#8478a8;padding:0 2px}
.c2c-is__btn{height:22px;padding:0 8px;border-radius:5px;border:1px solid transparent;
  background:rgba(22,17,38,.88);color:#d8cff4;font:600 10.5px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;gap:4px;white-space:nowrap;
  transition:border-color .12s,background .12s,color .12s}
.c2c-is__btn:hover{border-color:rgba(155,92,255,.62);background:rgba(36,26,64,.95);color:#fff}
.c2c-is__btn--primary{border-color:rgba(155,92,255,.45);background:rgba(155,92,255,.2);color:#f3eaff}
.c2c-is__btn--primary:hover{border-color:#a855f7;background:rgba(155,92,255,.36);color:#fff}
.c2c-is__btn--danger{border-color:rgba(255,42,85,.42);background:rgba(255,42,85,.12);color:#ff7b96}
.c2c-is__btn--danger:hover{border-color:#ff2a55;background:rgba(255,42,85,.26);color:#fff}
.c2c-is__btn.is-on{border-color:#a855f7;background:#9b5cff;color:#080510;font-weight:700}
.c2c-is__seg{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;gap:2px;padding:2px;border-radius:6px;
  background:rgba(14,11,24,.92);border:1px solid rgba(155,92,255,.14);flex:1 1 auto;min-width:0}
.c2c-is__seg button{min-width:0;height:21px;padding:0 5px;border:none;border-radius:4px;
  background:transparent;color:#9d92bf;font:600 10.5px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;transition:background .12s,color .12s}
.c2c-is__seg button:hover{color:#fff;background:rgba(155,92,255,.15)}
.c2c-is__seg button.is-on{background:#9b5cff;color:#080510;font-weight:700}
.c2c-is__chips{display:flex;flex-wrap:wrap;gap:4px;flex:none}
.c2c-is__chip{height:20px;padding:0 7px;border-radius:5px;border:1px solid transparent;
  background:rgba(22,17,38,.86);color:#b8add6;font:600 10px/1 var(--cu-font-mono,ui-monospace,monospace);
  cursor:pointer;display:inline-flex;align-items:center;gap:3px;transition:border-color .12s,background .12s,color .12s}
.c2c-is__chip:hover{border-color:rgba(155,92,255,.55);color:#fff;background:rgba(36,26,64,.95)}
.c2c-is__chip.is-on{border-color:rgba(168,85,247,.75);background:rgba(155,92,255,.26);color:#f5eeff}
.c2c-is__chip--crimson{border-color:rgba(255,42,85,.5);background:rgba(255,42,85,.14);color:#ff728f}
.c2c-is__input{flex:1 1 auto;min-width:0;height:23px;padding:0 8px;border-radius:5px;
  border:1px solid transparent;background:rgba(16,12,28,.94);color:#ece7f8;
  font:11px/1 var(--cu-font-mono,ui-monospace,monospace);outline:none;transition:border-color .12s}
.c2c-is__input:hover{border-color:rgba(155,92,255,.32)}
.c2c-is__input:focus{border-color:#9b5cff}
.c2c-is__stage{position:relative;flex:1 1 auto;min-height:210px;width:100%;border-radius:7px;overflow:hidden;
  border:1px solid rgba(155,92,255,.26);background:#07060c;transition:border-color .15s,box-shadow .15s}
.c2c-is__stage.is-drop{border-color:#a855f7;box-shadow:inset 0 0 0 2px rgba(168,85,247,.55)}
.c2c-is__stage canvas{width:100%;height:100%;display:block;touch-action:none}
.c2c-is__stage-tl,.c2c-is__stage-tr{position:absolute;top:7px;display:flex;align-items:center;gap:4px;z-index:3;pointer-events:none}
.c2c-is__stage-tl{left:7px}
.c2c-is__stage-tr{right:7px}
.c2c-is__pill{pointer-events:auto;height:21px;padding:0 8px;border-radius:5px;
  border:1px solid rgba(255,255,255,.12);background:rgba(9,7,17,.84);backdrop-filter:blur(6px);
  color:#d6ccf2;font:600 10.5px/1 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;gap:4px;white-space:nowrap;
  transition:border-color .12s,background .12s,color .12s}
.c2c-is__pill:hover{border-color:rgba(168,85,247,.82);background:rgba(24,17,44,.94);color:#fff}
.c2c-is__pill--pri{border-color:rgba(155,92,255,.55);color:#ebd9ff}
.c2c-is__pill--danger:hover{border-color:#ff2a55;color:#ff8ea6}
.c2c-is__drawer{display:flex;flex-direction:column;gap:5px;padding:5px 6px;border-radius:6px;
  background:rgba(13,10,23,.82);border:1px solid rgba(155,92,255,.14);flex:none}
.c2c-is__drawer[hidden]{display:none}
.c2c-is__hud{display:flex;flex-wrap:wrap;align-items:center;gap:4px;padding:3px 6px;border-radius:5px;
  background:rgba(13,10,23,.82);border:1px solid rgba(155,92,255,.12);font:600 10px/1.25 var(--cu-font-mono,monospace);color:#b8aed6;flex:none}
.c2c-is__hud-badge{padding:1px 5px;border-radius:4px;background:rgba(24,18,42,.9);border:1px solid rgba(155,92,255,.18);color:#d6ccf2}
.c2c-is__hud-badge--violet{border-color:rgba(168,85,247,.55);background:rgba(168,85,247,.18);color:#e9d5ff}
.c2c-is__hud-badge--hdr{border-color:rgba(255,42,85,.6);background:rgba(255,42,85,.18);color:#ff728f}
.c2c-is__rot{display:flex;align-items:center;gap:5px;flex:none}
.c2c-is__rot input[type=range]{flex:1 1 auto;accent-color:#9b5cff;height:14px;cursor:pointer;min-width:48px}
.c2c-is__term{padding:6px 8px;border-radius:6px;background:rgba(10,8,19,.92);border:1px solid rgba(155,92,255,.16);
  font:10.5px/1.35 var(--cu-font-mono,ui-monospace,monospace);overflow:hidden;flex:none}
.c2c-is__term-sub{color:#786c9c;font-size:9.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-is__term-name{color:#e6defa;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:2px}
.c2c-is__term.is-saved .c2c-is__term-name{color:#c084fc}
.c2c-is__thumb{width:100%;max-height:170px;object-fit:contain;display:block;border-radius:6px;
  border:1px solid rgba(155,92,255,.22);background:#07060c;cursor:zoom-in;flex:none}
.c2c-is__aspect-box{display:flex;align-items:center;justify-content:center;gap:10px;padding:7px 9px;
  border-radius:6px;background:rgba(14,11,25,.88);border:1px solid rgba(155,92,255,.14);flex:none}
.c2c-is__aspect-frame{border:1.5px solid #9b5cff;background:rgba(155,92,255,.14);border-radius:3px;
  transition:width .15s,height .15s;flex:none}
.c2c-is__aspect-meta{flex:1 1 auto;min-width:0;display:flex;flex-direction:column;gap:2px;
  font:600 10.5px/1.3 var(--cu-font-mono,monospace);color:#d6ccf2}
.c2c-is__aspect-sub{color:#8c7fb3;font-size:9.5px;font-weight:500}
.c2c-is__popup{position:fixed;z-index:10050;width:368px;max-width:92vw;max-height:460px;display:flex;
  flex-direction:column;gap:6px;padding:8px;border-radius:9px;background:#0c0916;
  border:1px solid rgba(155,92,255,.45);box-shadow:0 18px 52px rgba(0,0,0,.84);color:#ece7f8;
  font:11.5px/1.35 var(--cu-font-ui,system-ui,sans-serif)}
.c2c-is__gal-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;
  overflow-y:auto;max-height:340px;padding:2px}
.c2c-is__gal-card{display:flex;flex-direction:column;gap:3px;padding:4px;border-radius:6px;
  border:1px solid rgba(155,92,255,.14);background:#120e21;cursor:pointer;text-align:left;color:#d6ccf2;
  transition:border-color .12s,transform .1s}
.c2c-is__gal-card:hover{border-color:#a855f7;background:#1c1434;transform:translateY(-1px)}
.c2c-is__gal-card img{width:100%;height:74px;object-fit:cover;border-radius:4px;background:#06050b}
.c2c-is__gal-name{font:600 9.5px/1.2 var(--cu-font-mono,monospace);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-is__gal-meta{font:500 8.5px/1 var(--cu-font-mono,monospace);color:#8275a8}
.c2c-is__folder-list{display:flex;flex-direction:column;gap:2px;overflow-y:auto;max-height:280px}
.c2c-is__folder-item{display:flex;align-items:center;justify-content:space-between;width:100%;
  padding:5px 8px;border:none;border-radius:5px;background:transparent;color:#ded6f5;
  font:11.5px/1.25 var(--cu-font-ui,system-ui,sans-serif);cursor:pointer;text-align:left}
.c2c-is__folder-item:hover{background:#1c1434;color:#fff}
.c2c-is__lightbox{position:fixed;inset:0;z-index:10080;background:rgba(4,3,9,.92);
  backdrop-filter:blur(8px);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:24px}
.c2c-is__lightbox img{max-width:94vw;max-height:84vh;object-fit:contain;border-radius:8px;
  border:1px solid rgba(155,92,255,.45);box-shadow:0 24px 80px rgba(0,0,0,.88)}
.c2c-is__lightbox-bar{display:flex;align-items:center;gap:10px;padding:6px 12px;border-radius:7px;
  background:#110d1e;border:1px solid rgba(155,92,255,.35);color:#e8e0fa;font:600 11px var(--cu-font-mono,monospace)}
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

function hideRawWidget(w) {
    if (!w) return;
    w.hidden = true;
    w.computeSize = () => [0, -4];
    if (w.element) w.element.style.display = "none";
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

/** AusBoss-grade compact pinned widget: auto-measures exact content height & never stretches in Nodes 2.0. */
function pinCompactWidget(node, domW, root, minW = 280, fallbackH = 80) {
    domW.serialize = false;
    if (domW.options) domW.options.serialize = false;
    let measuredH = fallbackH;
    const measure = () => {
        const sh = Math.ceil(root.scrollHeight || 0);
        if (sh > 16) {
            const next = sh + 16;
            if (Math.abs(next - measuredH) >= 2) {
                measuredH = next;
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
    if (typeof ResizeObserver === "function") {
        const ro = new ResizeObserver(measure);
        ro.observe(root);
        const origRem = node.onRemoved;
        node.onRemoved = function () { ro.disconnect(); return origRem?.apply(this, arguments); };
    }
    requestAnimationFrame(measure);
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
        ctx.fillStyle = "#110e1c";
        ctx.fillRect(x, y, w, h);
        ctx.fillStyle = "#1a152b";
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
        ctx.fillStyle = "rgba(155,92,255,0.13)";
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = "rgba(168,85,247,0.28)";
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
        ctx.fillStyle = "#07060c";
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = "rgba(186,166,245,0.09)";
        for (let y = 9; y < h; y += 14) {
            for (let x = 9; x < w; x += 14) ctx.fillRect(x, y, 1, 1);
        }
    };

    const drawCanvasPill = (ctx, text, cx, cy, tone = "neutral") => {
        ctx.save();
        ctx.font = "600 10.5px ui-monospace,SFMono-Regular,Menlo,monospace";
        const padX = 7;
        const height = 18;
        const width = ctx.measureText(text).width + padX * 2;
        const x = cx - width * 0.5;
        const y = cy - height * 0.5;
        ctx.beginPath();
        ctx.roundRect(x, y, width, height, 9);
        ctx.fillStyle = tone === "hdr" ? "rgba(42,10,20,0.88)" : "rgba(8,6,15,0.86)";
        ctx.fill();
        ctx.strokeStyle = tone === "hdr"
            ? "rgba(255,42,85,0.68)"
            : tone === "accent" ? "rgba(168,85,247,0.62)" : "rgba(255,255,255,0.14)";
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = tone === "hdr" ? "#ff829c" : tone === "accent" ? "#e9d5ff" : "#e6e0f8";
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
            ctx.fillStyle = "rgba(155,92,255,0.16)";
            ctx.fill("evenodd");
            ctx.restore();
            ctx.save();
            ctx.strokeStyle = "#a855f7";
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
        } else {
            ctx.fillStyle = "#100d19";
            ctx.fillRect(imgX, imgY, imgW, imgH);
            ctx.strokeStyle = "rgba(196,181,253,0.14)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(imgX, imgY); ctx.lineTo(imgX + imgW, imgY + imgH);
            ctx.moveTo(imgX + imgW, imgY); ctx.lineTo(imgX, imgY + imgH);
            ctx.stroke();
            ctx.fillStyle = "#8a7db3";
            ctx.font = "500 11.5px system-ui,sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.shadowColor = "rgba(0,0,0,0.85)";
            ctx.shadowBlur = 4;
            ctx.fillText(emptyLabel, W * 0.5, H * 0.5);
        }
        ctx.restore();

        // Crisp subtle dashed source border (AusBoss-grade quiet precision)
        ctx.save();
        ctx.strokeStyle = (hasPad || st.useCrop) ? "rgba(220,210,255,0.48)" : "rgba(210,196,255,0.28)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.strokeRect(imgX + 0.5, imgY + 0.5, imgW - 1, imgH - 1);
        ctx.restore();

        // Crop dim vignette + rule-of-thirds + 8 handles (when crop is active)
        const hasCrop = st.cx > 0 || st.cy > 0 || st.cw < srcW || st.ch < srcH;
        if (st.useCrop || hasCrop) {
            ctx.fillStyle = "rgba(6,4,12,0.62)";
            ctx.fillRect(imgX, imgY, imgW, Math.max(0, cropY - imgY));
            ctx.fillRect(imgX, cropY + cropH, imgW, Math.max(0, (imgY + imgH) - (cropY + cropH)));
            ctx.fillRect(imgX, cropY, Math.max(0, cropX - imgX), cropH);
            ctx.fillRect(cropX + cropW, cropY, Math.max(0, (imgX + imgW) - (cropX + cropW)), cropH);

            ctx.strokeStyle = "rgba(196,181,253,0.24)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            for (const f of [1 / 3, 2 / 3]) {
                ctx.moveTo(cropX + cropW * f, cropY); ctx.lineTo(cropX + cropW * f, cropY + cropH);
                ctx.moveTo(cropX, cropY + cropH * f); ctx.lineTo(cropX + cropW, cropY + cropH * f);
            }
            ctx.stroke();

            ctx.strokeStyle = "#c084fc";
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
                ctx.fillStyle = "#0b0716";
                ctx.fillRect(hx - hs * 0.5, hy - hs * 0.5, hs, hs);
                ctx.strokeStyle = "#e9d5ff";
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
                ctx.fillStyle = isHover ? "#e9d5ff" : "rgba(168,85,247,0.72)";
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
            if (meta?.has_alpha) parts.push("α");
            const txt = parts.join(" · ");
            ctx.font = "600 10.5px ui-monospace,SFMono-Regular,Menlo,monospace";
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
            useBtn.style.color = "#c084fc";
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

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    // Compact 1-line Mode Bar right above the full-bleed stage
    const modeRow = mkEl("div", "c2c-is__row c2c-is__row--nowrap");
    const modeSeg = mkEl("div", "c2c-is__seg");
    const modeDefs = [
        ["none", "Original"],
        ["crop", "Crop"],
        ["pad", "Pad"],
        ["crop_rotate_pad", "Crop+Rot+Pad"],
    ];
    const modeBtns = new Map();
    for (const [val, label] of modeDefs) {
        const b = mkEl("button", "", label);
        b.type = "button";
        b.onclick = () => { setW(node, "transform_mode", val); syncControls(); studio.draw(); };
        modeSeg.appendChild(b);
        modeBtns.set(val, b);
    }
    modeRow.appendChild(modeSeg);

    // Contextual Transform Drawer (ONLY visible when Crop / Pad / Crop+Rot+Pad is active!)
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

    const studio = createTransformStudio(node, {
        hasModeWidget: true,
        isLoader: true,
        emptyText: "Drop, Paste (Ctrl+V), or Upload an image",
        getMeta: () => lastMeta,
    });

    // Floating glass corner overlays inside the stage (AusBoss-grade clean visual hierarchy!)
    const tlBar = mkEl("div", "c2c-is__stage-tl");
    const trBar = mkEl("div", "c2c-is__stage-tr");
    const uploadBtn = mkEl("button", "c2c-is__pill c2c-is__pill--pri", "Upload");
    uploadBtn.type = "button";
    const galBtn = mkEl("button", "c2c-is__pill", "Gallery");
    galBtn.type = "button";
    galBtn.title = "Browse searchable thumbnail gallery of ComfyUI/input images";
    const pasteBtn = mkEl("button", "c2c-is__pill", "Paste");
    pasteBtn.type = "button";
    pasteBtn.title = "Paste image from clipboard (or focus stage & press Ctrl+V)";
    const clearBtn = mkEl("button", "c2c-is__pill c2c-is__pill--danger", "Clear");
    clearBtn.type = "button";
    clearBtn.title = "Clear selected image";
    clearBtn.hidden = true;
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
    tlBar.append(uploadBtn, galBtn, pasteBtn, clearBtn);
    trBar.append(resetBtn, zoomBtn);
    studio.stageWrap.append(tlBar, trBar, fileInput);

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
        const hasImg = Boolean(String(getW(node, "image")?.value || "").trim());
        clearBtn.hidden = !hasImg;
        zoomBtn.hidden = !currentPreviewUrl;
        const lk = studio.getAspectLock();
        for (const [r, btn] of aspBtns) btn.classList.toggle("is-on", r === lk);
        const rv = numW(node, "rotate_deg", 0);
        rotSlider.value = String(rv);
        rotVal.textContent = `${rv > 0 ? "+" : ""}${rv.toFixed(1)}°`;
    };

    let loadSerial = 0;
    const loadPreviewFromWidget = () => {
        const raw = String(getW(node, "image")?.value || "").trim();
        const serial = ++loadSerial;
        const ref = parseImageRef(raw);
        if (!ref) {
            currentPreviewUrl = "";
            studio.setSource(null, 1024, 1024, false, "Drop, Paste (Ctrl+V), or Upload an image");
            syncControls();
            return;
        }
        const url = viewUrl(ref);
        currentPreviewUrl = url;
        syncControls();
        const im = new Image();
        im.onload = () => {
            if (serial !== loadSerial) return;
            suppressCoreImagePreview(node, loadPreviewFromWidget);
            studio.setSource(im, im.naturalWidth, im.naturalHeight, true);
        };
        im.onerror = () => {
            if (serial !== loadSerial) return;
            studio.setSource(null, 1024, 1024, false, `${ref.filename} (EXR/TIFF preview on run)`);
        };
        im.src = url;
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
    zoomBtn.onclick = () => openLightbox(currentPreviewUrl, String(getW(node, "image")?.value || ""));
    resetBtn.onclick = () => { studio.resetAll(); syncControls(); };
    clearBtn.onclick = () => {
        const imgW = getW(node, "image");
        if (imgW) { imgW.value = ""; imgW.callback?.(""); }
        lastMeta = null;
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

    root.append(modeRow, studio.stageWrap, drawer);

    const domW = node.addDOMWidget("c2c_load_image_studio", "c2c_image_studio", root, {
        serialize: false,
        hideOnZoom: false,
    });
    fillStageWidget(node, domW, root, { minW: 340, minH: 270 });

    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(360, node.size[0] || 0), Math.max(390, node.size[1] || 0)]);
    }

    watchW(node, "image", loadPreviewFromWidget);
    for (const k of ["transform_mode", "crop_x", "crop_y", "crop_w", "crop_h", "rotate_deg",
        "pad_left", "pad_right", "pad_top", "pad_bottom", "divisible_by"]) {
        watchW(node, k, () => { syncControls(); studio.draw(); });
    }

    node.__c2cImageSuiteSync = () => {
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

    // Top bar: aspect chips + reset
    const topBar = mkEl("div", "c2c-is__row");
    const aspRow = mkEl("div", "c2c-is__chips");
    const aspBtns = new Map();
    for (const a of ASPECT_CHIPS) {
        const ch = mkEl("button", "c2c-is__chip", a.label);
        ch.type = "button";
        ch.onclick = () => { studio.applyAspectCrop(a.ratio); sync(); };
        aspRow.appendChild(ch);
        aspBtns.set(a.ratio, ch);
    }
    const resetBtn = mkEl("button", "c2c-is__btn c2c-is__btn--danger", "↺ Reset");
    resetBtn.type = "button";
    resetBtn.onclick = () => { studio.resetAll(); sync(); };
    topBar.append(aspRow, resetBtn);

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

    root.append(topBar, studio.stageWrap, rotRow, fillRow);
    const domW = node.addDOMWidget("c2c_crop_pad_studio", "c2c_crop_pad_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    fillStageWidget(node, domW, root, { minW: 340, minH: 310 });
    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(360, node.size[0] || 0), Math.max(410, node.size[1] || 0)]);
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

    const root = mkEl("div", "c2c-is");
    stopCanvasLeak(root);

    // Mode segmented control
    const modeSeg = mkEl("div", "c2c-is__seg");
    const modeBtns = new Map();
    for (const m of ["fit", "cover", "exact", "megapixels", "scale_by"]) {
        const b = mkEl("button", "", m === "megapixels" ? "MP" : m === "scale_by" ? "Scale" : m);
        b.type = "button";
        b.onclick = () => { setW(node, "mode", m); render(); };
        modeSeg.appendChild(b);
        modeBtns.set(m, b);
    }

    // Visual Aspect Preview Box + Telemetry
    const box = mkEl("div", "c2c-is__aspect-box");
    const frame = mkEl("div", "c2c-is__aspect-frame");
    const meta = mkEl("div", "c2c-is__aspect-meta");
    const metaMain = mkEl("div", "", "1024 × 1024");
    const metaSub = mkEl("div", "c2c-is__aspect-sub", "1.05 MP · 1:1");
    meta.append(metaMain, metaSub);
    const swapBtn = mkEl("button", "c2c-is__btn", "⇄");
    swapBtn.type = "button";
    swapBtn.title = "Swap Width ↔ Height";
    swapBtn.onclick = () => {
        const w = Math.round(numW(node, "width", 1024));
        const h = Math.round(numW(node, "height", 1024));
        setW(node, "width", h);
        setW(node, "height", w);
        render();
    };
    const halfBtn = mkEl("button", "c2c-is__btn", "½×");
    halfBtn.type = "button";
    halfBtn.onclick = () => {
        const d = Math.max(1, numW(node, "divisible_by", 16));
        setW(node, "width", Math.max(16, snapDiv(numW(node, "width", 1024) * 0.5, d)));
        setW(node, "height", Math.max(16, snapDiv(numW(node, "height", 1024) * 0.5, d)));
        render();
    };
    const dblBtn = mkEl("button", "c2c-is__btn", "2×");
    dblBtn.type = "button";
    dblBtn.onclick = () => {
        const d = Math.max(1, numW(node, "divisible_by", 16));
        setW(node, "width", Math.min(16384, snapDiv(numW(node, "width", 1024) * 2, d)));
        setW(node, "height", Math.min(16384, snapDiv(numW(node, "height", 1024) * 2, d)));
        render();
    };
    box.append(frame, meta, swapBtn, halfBtn, dblBtn);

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

    // Divisible pills
    const divSeg = mkEl("div", "c2c-is__seg");
    const divBtns = new Map();
    for (const d of [1, 8, 16, 32, 64]) {
        const b = mkEl("button", "", `÷${d}`);
        b.type = "button";
        b.onclick = () => { setW(node, "divisible_by", d); render(); };
        divSeg.appendChild(b);
        divBtns.set(d, b);
    }

    let lastExec = null;
    const render = () => {
        const mode = String(getW(node, "mode")?.value || "fit");
        for (const [m, b] of modeBtns) b.classList.toggle("is-on", m === mode);
        const w = Math.max(16, Math.round(numW(node, "width", 1024)));
        const h = Math.max(16, Math.round(numW(node, "height", 1024)));
        const d = Math.max(1, Math.round(numW(node, "divisible_by", 16)));
        for (const [v, b] of divBtns) b.classList.toggle("is-on", v === d);
        const maxBox = 38;
        const r = w / h;
        const fw = r >= 1 ? maxBox : Math.max(12, Math.round(maxBox * r));
        const fh = r >= 1 ? Math.max(12, Math.round(maxBox / r)) : maxBox;
        frame.style.width = `${fw}px`;
        frame.style.height = `${fh}px`;

        if (mode === "megapixels") {
            const mp = numW(node, "megapixels", 1.0);
            metaMain.textContent = `${mp.toFixed(2)} MP target`;
            metaSub.textContent = lastExec ? `Last: ${lastExec.in_w}×${lastExec.in_h} → ${lastExec.out_w}×${lastExec.out_h}` : `Snap ÷${d}`;
        } else if (mode === "scale_by") {
            const sc = numW(node, "scale_by", 1.0);
            metaMain.textContent = `${sc.toFixed(2)}× scale`;
            metaSub.textContent = lastExec ? `Last: ${lastExec.in_w}×${lastExec.in_h} → ${lastExec.out_w}×${lastExec.out_h}` : `Snap ÷${d}`;
        } else {
            metaMain.textContent = `${w} × ${h}`;
            const mp = ((w * h) / 1e6).toFixed(2);
            const gridOk = (w % d === 0 && h % d === 0) ? `÷${d} ✓` : `snaps ÷${d}`;
            metaSub.textContent = `${mp} MP · ${formatRatio(w, h)} · ${gridOk}`;
        }
    };

    root.append(modeSeg, box, presRow, aspRow, divSeg);
    const domW = node.addDOMWidget("c2c_resize_studio", "c2c_resize_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    pinCompactWidget(node, domW, root, 310, 188);
    node.__c2cImageSuiteSync = render;

    for (const k of ["mode", "width", "height", "megapixels", "scale_by", "divisible_by"]) {
        watchW(node, k, render);
    }
    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_resize_info?.[0];
        if (info) { lastExec = info; render(); }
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

    const root = mkEl("div", "c2c-is");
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
    for (const [lbl, suffix] of [["+Date", `_${new Date().toISOString().slice(0, 10)}`], ["+VFX", "_vfx"], ["+EXR", "_plate"], ["+Final", "_final"]]) {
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

    // Saved Preview Thumbnail + HUD
    const thumb = document.createElement("img");
    thumb.className = "c2c-is__thumb";
    thumb.hidden = true;
    let thumbUrl = "";
    thumb.onclick = () => openLightbox(thumbUrl, savedInfo?.file_path || "");
    const hud = mkEl("div", "c2c-is__hud");
    hud.hidden = true;

    let savedInfo = null;
    const sync = () => {
        const sub = String(getW(node, "subfolder")?.value || "").trim();
        const pref = String(getW(node, "filename_prefix")?.value || "C2C_img").trim();
        const fmt = String(getW(node, "format")?.value || "PNG (16-bit)");
        if (document.activeElement !== folderInp) folderInp.value = sub;
        if (document.activeElement !== nameInp) nameInp.value = pref;
        for (const [v, b] of fmtBtns) b.classList.toggle("is-on", v === fmt);
        for (const [k, b] of togBtns) b.classList.toggle("is-on", Boolean(getW(node, k)?.value));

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

    root.append(folderRow, nameRow, tokenRow, term, fmtGrid, togRow, thumb, hud);
    const domW = node.addDOMWidget("c2c_save_image_studio", "c2c_save_image_studio", root, {
        serialize: false, hideOnZoom: false,
    });
    const pinned = pinCompactWidget(node, domW, root, 330, 215);
    node.__c2cImageSuiteSync = () => { sync(); pinned.measure(); };

    for (const k of ["subfolder", "filename_prefix", "format", "embed_metadata", "save_alpha", "overwrite", "clamp_sdr"]) {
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
        }
        sync();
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
    for (const [k, lbl] of [["overlay", "Violet Matte"], ["mask", "B&W Alpha"], ["cutout", "Cut-Out"]]) {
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
        hud.appendChild(mkEl("span", "c2c-is__gal-meta", "L-Click + · R-Click − · Shift+Drag Box"));
    };

    let stageGeom = null;
    const draw = () => {
        const r = canvas.getBoundingClientRect();
        const W = Math.max(140, Math.round(r.width || 320));
        const H = Math.max(140, Math.round(r.height || 250));
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
            canvas.width = Math.round(W * dpr);
            canvas.height = Math.round(H * dpr);
        }
        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#06050b";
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
            ctx.strokeStyle = "#312454";
            ctx.strokeRect(ox + 0.5, oy + 0.5, dw - 1, dh - 1);
            ctx.fillStyle = "#8a7db3";
            ctx.font = "600 11px system-ui,sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("Run once to load wired image, then click to segment", W * 0.5, H * 0.5);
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
            ctx.fillStyle = "rgba(168,85,247,0.14)";
            ctx.fillRect(bx1, by1, bw, bh);
            ctx.strokeStyle = "#c084fc";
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
            ctx.fillStyle = pos ? "#9b5cff" : "#ff2a55";
            ctx.fill();
            ctx.lineWidth = 1.8;
            ctx.strokeStyle = "#08060f";
            ctx.stroke();
            ctx.fillStyle = "#fff";
            ctx.font = "800 10px ui-monospace,monospace";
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
        const x = (ev.clientX - r.left - stageGeom.ox) / Math.max(1, stageGeom.dw);
        const y = (ev.clientY - r.top - stageGeom.oy) / Math.max(1, stageGeom.dh);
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
        if (!boxDrag) return;
        ev.stopPropagation();
        const r = canvas.getBoundingClientRect();
        boxDrag.x2 = Math.max(0, Math.min(1, Number(((ev.clientX - r.left - stageGeom.ox) / Math.max(1, stageGeom.dw)).toFixed(4))));
        boxDrag.y2 = Math.max(0, Math.min(1, Number(((ev.clientY - r.top - stageGeom.oy) / Math.max(1, stageGeom.dh)).toFixed(4))));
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
    fillStageWidget(node, domW, root, { minW: 340, minH: 310 });
    if (!app.configuringGraph && node.size) {
        node.setSize?.([Math.max(360, node.size[0] || 0), Math.max(410, node.size[1] || 0)]);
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
    const pinned = pinCompactWidget(node, domW, root, 300, 84);
    node.__c2cImageSuiteSync = () => { sync(); pinned.measure(); };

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
            ["Rot 90°", { rotate_90: "90" }],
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
    const domW = node.addDOMWidget("c2c_vfx_preset_bar", "c2c_vfx_preset_bar", root, {
        serialize: false, hideOnZoom: false,
    });
    pinCompactWidget(node, domW, root, 260, 52);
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
