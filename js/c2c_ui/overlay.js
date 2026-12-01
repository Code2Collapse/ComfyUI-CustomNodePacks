/**
 * c2c_ui/overlay.js - shared mask overlay + object list (L9.394, A25 spec 3.2).
 *
 * tintCanvas(mask, w, h, color, alpha): a hit map as a tinted canvas, ready to drawImage over a frame (moved from
 *   js/c2c_viewer/viewer.js, which imports it now). Colours are resolved to literal RGB first (a CSS var() in a
 *   canvas fill paints black).
 * objectList(opts): one row per object - colour swatch, name, coverage, a show / hide eye and click-to-select.
 *   opts: {objects: [{id, label?, color, mask?, w?, h?, count?, visible?}], selected?, onSelect(id), onToggle(id, on)}
 *   Returns {el, update(objects, selected)}.
 *
 * License: Apache-2.0
 */

import { ensureStyles } from "./theme.js";
import { coverage } from "./overlay_core.js";

const _rgbCache = new Map();
/** Any CSS colour (including var(--x) resolved by the caller) -> [r, g, b]. */
export function rgbOf(color) {
    if (_rgbCache.has(color)) return _rgbCache.get(color);
    const c = document.createElement("canvas");
    c.width = c.height = 1;
    const g = c.getContext("2d");
    g.fillStyle = "#000";
    g.fillStyle = color;
    g.fillRect(0, 0, 1, 1);
    const d = g.getImageData(0, 0, 1, 1).data;
    const rgb = [d[0], d[1], d[2]];
    _rgbCache.set(color, rgb);
    return rgb;
}

/** A hit map as a tinted canvas (built once per detection and colour). */
export function tintCanvas(mask, w, h, color, alpha = 1) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const g = c.getContext("2d");
    const img = g.createImageData(w, h);
    const [r, gg, b] = rgbOf(color);
    const a = Math.round(255 * alpha);
    for (let i = 0; i < w * h; i += 1) {
        if (!mask[i]) continue;
        img.data[i * 4] = r; img.data[i * 4 + 1] = gg; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = a;
    }
    g.putImageData(img, 0, 0);
    return c;
}

export function objectList(opts = {}) {
    ensureStyles();
    const root = document.createElement("div");
    root.className = "c2c-ui-objlist";
    root.setAttribute("role", "listbox");
    root.setAttribute("aria-label", opts.label || "Objects");
    let selected = opts.selected ?? null;

    function render(objects) {
        root.replaceChildren();
        if (!objects?.length) {
            const empty = document.createElement("div");
            empty.className = "c2c-ui-objlist__empty";
            empty.textContent = opts.emptyText || "No objects yet.";
            root.append(empty);
            return;
        }
        for (const o of objects) {
            const row = document.createElement("div");
            row.className = "c2c-ui-objlist__row";
            row.setAttribute("role", "option");
            row.setAttribute("aria-selected", String(o.id === selected));
            row.tabIndex = 0;
            const sw = document.createElement("span");
            sw.className = "c2c-ui-objlist__swatch";
            sw.style.background = o.color || "#888";
            const name = document.createElement("span");
            name.className = "c2c-ui-objlist__name";
            name.textContent = String(o.label ?? `Object ${o.id}`);
            const cov = document.createElement("span");
            cov.className = "c2c-ui-objlist__cov";
            const share = coverage(o);
            cov.textContent = o.mask ? `${(share * 100).toFixed(share < 0.01 ? 2 : 1)}%` : "";
            const eye = document.createElement("button");
            eye.type = "button";
            eye.className = "c2c-ui-objlist__eye";
            const on = o.visible !== false;
            eye.textContent = on ? "◉" : "○";
            eye.title = on ? "Hide this object" : "Show this object";
            eye.setAttribute("aria-pressed", String(on));
            eye.addEventListener("click", (e) => { e.stopPropagation(); opts.onToggle?.(o.id, !on); });
            const pick = () => { selected = o.id; opts.onSelect?.(o.id); render(objects); };
            row.addEventListener("click", pick);
            row.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
            row.append(sw, name, cov, eye);
            root.append(row);
        }
    }
    render(opts.objects);
    for (const t of ["pointerdown", "mousedown", "dblclick"]) root.addEventListener(t, (e) => e.stopPropagation());
    return {
        el: root,
        update(objects, sel) { if (sel !== undefined) selected = sel; render(objects); },
    };
}
