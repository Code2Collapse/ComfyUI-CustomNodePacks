/**
 * c2c_align_card.js - the options card of C2C Align (L9.509). Opened from OmniPill > Align, from the canvas menu and by
 * the command C2C.Align.Options. It edits the same settings as Settings > C2C > Align & guides, shows only the rows
 * that do something in the current state, and leaves no listener behind when it closes.
 *
 * License: Apache-2.0
 */
import { toggleRow, sliderRow, selectRow } from "../c2c_ui/components.js";
import { ensureStyles } from "../c2c_ui/theme.js";
import { SNAP_MODES, BYPASS_KEYS, GUIDE_COLORS, RANGES, OPTIONS, cardRows, snapActive, standsBack, stateText } from "./c2c_align_config.mjs";

const STYLE_ID = "c2c-align-card-v1";
const CSS = `
.c2c-align-card{position:fixed;z-index:9000;width:min(360px,calc(100vw - 16px));max-height:calc(100vh - 16px);
  overflow-y:auto;overscroll-behavior:contain;box-sizing:border-box;padding:12px 14px;border-radius:10px;
  background:var(--cu-panel);color:var(--cu-ink);border:1px solid var(--cu-edge-strong);
  box-shadow:0 14px 40px rgba(0,0,0,.55);font:12px/1.4 var(--cu-font-ui)}
.c2c-align-card__head{display:flex;align-items:center;gap:8px;margin-bottom:2px}
.c2c-align-card__title{flex:1;margin:0;font:600 14px/1.3 var(--cu-font-ui);color:var(--cu-ink)}
.c2c-align-card__x{width:26px;height:26px;border-radius:6px;border:1px solid var(--cu-edge);background:var(--cu-raised);
  color:var(--cu-ink-soft);cursor:pointer;font:600 13px/1 var(--cu-font-ui)}
.c2c-align-card__x:hover{color:var(--cu-ink);border-color:var(--cu-accent)}
.c2c-align-card__state{margin:0 0 8px;color:var(--cu-ink-soft);font-size:12px}
.c2c-align-card__h{margin:12px 0 4px;padding-top:8px;border-top:1px solid var(--cu-edge);font:600 11px/1.3 var(--cu-font-ui);
  color:var(--cu-ink-dim)}
.c2c-align-card__note{margin:-2px 0 6px;font-size:11px;color:var(--cu-ink-dim)}
.c2c-align-card .c2c-ui-row{display:flex;align-items:center;gap:10px}
.c2c-align-card .c2c-ui-row__label{flex:1 1 0;min-width:0;max-width:none;white-space:normal;overflow:visible}
.c2c-align-card .c2c-ui-row__control{flex:0 0 auto;max-width:200px;display:flex;justify-content:flex-end}
.c2c-align-card select{width:200px}
.c2c-align-card__sw{display:flex;gap:6px}
.c2c-align-card__sw button{width:22px;height:22px;padding:0;border-radius:50%;cursor:pointer;
  border:2px solid var(--cu-panel);outline:1px solid var(--cu-edge-strong)}
.c2c-align-card__sw button[aria-checked="true"]{outline:2px solid var(--cu-ink)}
.c2c-align-card__sw button:focus-visible{outline:3px solid var(--cu-accent-hover)}
.c2c-align-card__foot{display:flex;justify-content:flex-end;margin-top:10px}
.c2c-align-card__foot button{border:1px solid var(--cu-edge);border-radius:6px;background:var(--cu-raised);
  color:var(--cu-ink-soft);padding:5px 10px;cursor:pointer;font:500 12px var(--cu-font-ui)}
.c2c-align-card__foot button:hover{color:var(--cu-ink);border-color:var(--cu-accent)}
`;

/** Which heading a row sits under. */
const SECTION = {
    guides: "While dragging", snap: "While dragging", equalSpacing: "While dragging", snapPx: "While dragging",
    gridSnap: "While dragging", bypassKey: "While dragging",
    color: "Look of the guides", thickness: "Look of the guides",
    shortcuts: "Align commands", groups: "Align commands", minGap: "Align commands",
};

let _open = null;

function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
}

const asOptions = (list) => list.map((o) => ({ value: o.value, label: o.text }));

function swatchRow(label, value, onChange) {
    const row = el("div", "c2c-ui-row");
    const lbl = el("span", "c2c-ui-row__label", label);
    lbl.id = "c2c-align-color-label";
    const box = el("div", "c2c-align-card__sw");
    box.setAttribute("role", "radiogroup");
    box.setAttribute("aria-labelledby", lbl.id);
    const btns = GUIDE_COLORS.map((c) => {
        const b = el("button");
        b.type = "button";
        b.title = c.text;
        b.setAttribute("role", "radio");
        b.setAttribute("aria-label", c.text);
        b.style.background = `var(--c2c-${c.value})`;
        b.addEventListener("click", () => pick(c.value, false));
        return b;
    });
    function pick(v, focus) {
        GUIDE_COLORS.forEach((c, i) => {
            const on = c.value === v;
            btns[i].setAttribute("aria-checked", String(on));
            btns[i].tabIndex = on ? 0 : -1;
            if (on && focus) btns[i].focus();
        });
        onChange(v);
    }
    box.addEventListener("keydown", (e) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        const i = btns.indexOf(document.activeElement);
        pick(GUIDE_COLORS[(i + step + btns.length) % btns.length].value, true);
    });
    GUIDE_COLORS.forEach((c, i) => {
        btns[i].setAttribute("aria-checked", String(c.value === value));
        btns[i].tabIndex = c.value === value ? 0 : -1;
    });
    box.append(...btns);
    const ctrl = el("div", "c2c-ui-row__control");
    ctrl.append(box);
    row.append(lbl, ctrl);
    return row;
}

function buildRow(key, cfg, save) {
    const put = (v) => save(key, v);
    const slider = (label) => {
        let first = true;                       // sliderRow reports its start value once; that is not a change
        return sliderRow(label, { ...RANGES[key], max: Math.max(RANGES[key].max, cfg[key]), value: cfg[key],
            onChange: (v) => { if (first) { first = false; return; } if (v !== cfg[key]) put(v); } });
    };
    switch (key) {
        case "guides": return toggleRow("Guide lines (Alt+Shift+G)", { value: cfg.guides, onChange: put });
        case "snap": return selectRow("Snap to the guides", { options: asOptions(SNAP_MODES), value: cfg.snap, onChange: put });
        case "equalSpacing": return toggleRow("Equal-spacing guides", { value: cfg.equalSpacing, onChange: put });
        case "snapPx": return slider(snapActive(cfg) ? "Snap distance (px)" : "Show within (px)");
        case "gridSnap": return toggleRow("Snap to grid when no guide is near", { value: cfg.gridSnap, onChange: put });
        case "bypassKey": return selectRow("Hold to pause", { options: asOptions(BYPASS_KEYS), value: cfg.bypassKey, onChange: put });
        case "color": return swatchRow("Colour", cfg.color, put);
        case "thickness": return slider("Thickness (px)");
        case "shortcuts": return toggleRow("Keyboard shortcuts (Alt+A ...)", { value: cfg.shortcuts, onChange: put });
        case "groups": return toggleRow("Include groups", { value: cfg.groups, onChange: put });
        case "minGap": return slider("Minimum gap");
        default: return null;
    }
}

/** Everything that changes which rows exist or what they say. Sliders are not part of it: a rebuild would end a drag. */
function signature(cfg) {
    return JSON.stringify(Object.keys(OPTIONS).filter((k) => !RANGES[k]).map((k) => cfg[k]).concat(!!cfg.coreGuides));
}

function render() {
    const { box, cfg, save, takeOver } = _open;
    const active = document.activeElement;
    const keep = box.contains(active) ? active.closest("[data-key]")?.dataset.key : null;
    const scroll = box.scrollTop;
    _open.sig = signature(cfg);

    const head = el("div", "c2c-align-card__head");
    const title = el("h2", "c2c-align-card__title", "Align");
    title.id = "c2c-align-card-title";
    const x = el("button", "c2c-align-card__x c2c-ui-focusable", "×");
    x.type = "button";
    x.title = "Close (Esc)";
    x.setAttribute("aria-label", "Close align options");
    x.addEventListener("click", closeAlignCard);
    head.append(title, x);

    const master = toggleRow("C2C Align", { value: cfg.enabled, onChange: (v) => save("enabled", v) });
    master.dataset.key = "enabled";
    const out = [head, el("p", "c2c-align-card__state", stateText(cfg).text), master];
    if (standsBack(cfg) && takeOver) {
        const row = el("div", "c2c-align-card__foot"), b = el("button", "c2c-ui-focusable", "Use the C2C guides instead");
        b.type = "button";
        b.title = "Turns ComfyUI's own smart guides off. You can turn them on again in Settings > Lite Graph > Smart Guides.";
        b.dataset.key = "takeOver";
        b.addEventListener("click", takeOver);
        row.append(b);
        out.splice(2, 0, row);
    }

    let section = "";
    for (const key of cardRows(cfg)) {
        if (SECTION[key] !== section) {
            section = SECTION[key];
            out.push(el("h3", "c2c-align-card__h", section));
        }
        const row = buildRow(key, cfg, save);
        row.dataset.key = key;
        out.push(row);
        if (key === "bypassKey") {
            out.push(el("p", "c2c-align-card__note", cfg.bypassKey === "shift"
                ? "Shift also uses ComfyUI's own grid snap."
                : "Press it after the drag has started. Shift always pauses too."));
        }
    }
    const foot = el("div", "c2c-align-card__foot");
    const reset = el("button", "c2c-ui-focusable", "Reset to defaults");
    reset.type = "button";
    reset.dataset.key = "reset";
    reset.addEventListener("click", async () => {
        for (const [k, [, d]] of Object.entries(OPTIONS)) if (cfg[k] !== d) await save(k, d);
        if (_open) render();                    // the sliders do not redraw by themselves
    });
    foot.append(reset);
    out.push(foot);

    box.replaceChildren(...out);
    box.scrollTop = scroll;
    if (keep) focusRow(box.querySelector(`[data-key="${keep}"]`));
    place();
}

function focusRow(row) {
    // the chosen radio first: one combined selector returns the first swatch, and arrow keys then started over from it
    const t = row?.matches?.("button") ? row
        : row?.querySelector('[role=radio][tabindex="0"]') ?? row?.querySelector("button, select, input");
    t?.focus({ preventScroll: true });
}

function place() {
    const { box, anchor } = _open;
    const vw = window.innerWidth, vh = window.innerHeight, w = box.offsetWidth, h = box.offsetHeight;
    const left = anchor ? anchor.right - w : (vw - w) / 2;
    const top = anchor ? anchor.bottom + 6 : (vh - h) / 2;
    box.style.left = `${Math.max(8, Math.min(left, vw - w - 8))}px`;
    box.style.top = `${Math.max(8, Math.min(top, vh - h - 8))}px`;
}

export function closeAlignCard() {
    if (!_open) return;
    const o = _open;
    _open = null;
    document.removeEventListener("pointerdown", o.outside, true);
    window.removeEventListener("resize", closeAlignCard);
    o.box.remove();
    try { o.back?.focus?.({ preventScroll: true }); } catch { /* the opener is gone */ }
}

/** @param {{cfg: object, save: (key: string, value: any) => Promise<void>, anchor: DOMRect|null}} opts cfg is live */
export function openAlignCard({ cfg, save, takeOver = null, anchor = null }) {
    closeAlignCard();
    ensureStyles();
    if (!document.getElementById(STYLE_ID)) {
        const s = el("style");
        s.id = STYLE_ID;
        s.textContent = CSS;
        document.head.append(s);
    }
    const box = el("div", "c2c-ui c2c-align-card");
    box.setAttribute("role", "dialog");
    box.setAttribute("aria-labelledby", "c2c-align-card-title");
    // keys typed here belong to the card, not to the graph shortcuts on window
    box.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeAlignCard();
        e.stopPropagation();
    });
    const outside = (e) => { if (!box.contains(e.target)) closeAlignCard(); };
    _open = { box, cfg, save, takeOver, anchor, outside, back: document.activeElement, sig: "" };
    document.body.append(box);
    render();
    document.addEventListener("pointerdown", outside, true);
    window.addEventListener("resize", closeAlignCard);
    focusRow(box.querySelector('[data-key="enabled"]'));
    return box;
}

/** A setting changed somewhere (card, key, menu, Settings): redraw when the rows differ. */
export function refreshAlignCard() {
    if (_open && signature(_open.cfg) !== _open.sig) render();
}
