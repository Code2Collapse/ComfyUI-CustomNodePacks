/**
 * c2c_ui/help_card.js — the "?" help card of every C2C node (owner decision 2026-12-03, L9.426).
 *
 * The card is built from the node's registered definition only (Python DESCRIPTION + input / output tooltips, via
 * widget_card_core.buildHelp): no per-node JS, no extra files. It opens next to the node, is a real dialog
 * (role="dialog", focus moves in, Esc / the close button / a click outside closes it, focus returns), and it does
 * not track the node frame by frame: panning or zooming the canvas closes it (no rAF loop).
 *
 * drawHelpBadge(ctx, node) paints the title-bar "?" for the classic renderer; Nodes 2.0 gets the same card from the
 * node's context menu ("About this node") and from the card corner button.
 *
 * PORTED FROM: ComfyUI-AusBoss js/shared/help_badge.mjs + js/appearance/index.js installHelpBadge (MIT,
 * Copyright (c) 2026 ausboss, LICENSE-AUSBOSS.txt): the badge geometry and the "help from the schema" idea.
 *
 * License: Apache-2.0 (adaptation).
 */
import { BADGE_R, badgeCenter, buildHelp, helpText, showBadge } from "./widget_card_core.js";

const STYLE_ID = "c2c-ui-help-card-v1";
const CSS = `
.c2c-help{position:fixed;z-index:1200;width:min(420px,calc(100vw - 24px));max-height:min(70vh,620px);display:flex;
  flex-direction:column;border-radius:10px;background:var(--cu-panel);color:var(--cu-ink);
  border:1px solid var(--cu-edge-strong);box-shadow:0 14px 40px rgba(0,0,0,.55);font:13px/1.45 var(--cu-font-ui);
  --ch-accent:var(--cu-accent)}
.c2c-help__head{display:flex;align-items:flex-start;gap:10px;padding:12px 14px 10px;border-bottom:1px solid var(--cu-edge);
  border-top:3px solid var(--ch-accent);border-radius:10px 10px 0 0}
.c2c-help__title{flex:1;margin:0;font:600 15px/1.3 var(--cu-font-ui);color:var(--cu-ink)}
.c2c-help__cat{display:block;margin-top:2px;font:500 10.5px/1.2 var(--cu-font-mono);letter-spacing:.06em;
  color:var(--cu-ink-dim);text-transform:uppercase}
.c2c-help__close{flex:none;width:26px;height:26px;border-radius:6px;border:1px solid var(--cu-edge);
  background:var(--cu-raised);color:var(--cu-ink-soft);cursor:pointer;font:600 14px/1 var(--cu-font-ui)}
.c2c-help__close:hover{color:var(--cu-ink);border-color:var(--ch-accent)}
.c2c-help__close:focus-visible{outline:2px solid var(--ch-accent);outline-offset:1px}
.c2c-help__body{overflow:auto;padding:10px 14px 14px;overscroll-behavior:contain}
.c2c-help__body p{margin:0 0 8px;color:var(--cu-ink-soft)}
.c2c-help__h{margin:12px 0 6px;font:600 10.5px/1 var(--cu-font-mono);letter-spacing:.08em;text-transform:uppercase;
  color:var(--cu-ink-dim);display:flex;gap:8px;align-items:center}
.c2c-help__h::after{content:"";flex:1;height:1px;background:var(--cu-edge)}
.c2c-help__dl{margin:0;display:grid;grid-template-columns:1fr;gap:6px}
.c2c-help__item{padding:6px 8px;border-radius:6px;background:var(--cu-sunken)}
.c2c-help__term{font:600 12px/1.3 var(--cu-font-ui);color:var(--cu-ink)}
.c2c-help__meta{margin-left:6px;font:500 10.5px var(--cu-font-mono);color:var(--cu-ink-dim);font-variant-numeric:tabular-nums}
.c2c-help__detail{margin:2px 0 0;font-size:12px;color:var(--cu-ink-soft)}
.c2c-help__empty{color:var(--cu-ink-dim);font-style:italic}
`;

export function ensureHelpStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = CSS;
    document.head.appendChild(s);
}

let OPEN = null;

export function closeHelpCard() {
    if (!OPEN) return;
    const o = OPEN;
    OPEN = null;
    o.cleanup();
    o.el.remove();
    try { o.returnFocus?.focus?.({ preventScroll: true }); } catch (_e) { /* ignore */ }
}

/** Where the node sits on screen (client px), from the canvas transform. */
export function nodeScreenRect(node, canvas) {
    const c = canvas ?? globalThis.app?.canvas;
    const r = c?.canvas?.getBoundingClientRect?.();
    if (!c?.ds || !r || !node?.pos) return null;
    const s = c.ds.scale || 1;
    const th = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    return {
        x: (node.pos[0] + c.ds.offset[0]) * s + r.left,
        y: (node.pos[1] - th + c.ds.offset[1]) * s + r.top,
        w: (node.size?.[0] ?? 200) * s,
        h: ((node.size?.[1] ?? 100) + th) * s,
    };
}

/** Place a w x h box beside the anchor rect (right, else left, else below), kept inside the viewport. */
export function placeBeside(anchor, w, h, vw, vh, gap = 10) {
    const pad = 8;
    if (!anchor) return { left: Math.max(pad, (vw - w) / 2), top: Math.max(pad, (vh - h) / 2) };
    let left = anchor.x + anchor.w + gap;
    if (left + w > vw - pad) left = anchor.x - w - gap;
    if (left < pad) left = Math.min(Math.max(pad, anchor.x), vw - w - pad);
    let top = Math.min(Math.max(pad, anchor.y), vh - h - pad);
    return { left: Math.max(pad, left), top: Math.max(pad, top) };
}

/**
 * Open the help card for `nodeData` (the registered definition). Options: node (to place it beside), accent (pack
 * colour), title (the node's current title). Returns the dialog element. Opening a second card closes the first.
 */
export function openHelpCard(nodeData, { node = null, accent = "", title = "", onClose = null } = {}) {
    closeHelpCard();
    ensureHelpStyles();
    const model = buildHelp(nodeData);
    if (title && title !== model.title) model.category = [model.title, model.category].filter(Boolean).join(" · ");
    const dlg = document.createElement("div");
    dlg.className = "c2c-help c2c-ui";
    dlg.setAttribute("role", "dialog");
    dlg.setAttribute("aria-modal", "false");
    if (accent) dlg.style.setProperty("--ch-accent", accent);
    const id = `c2c-help-${Math.random().toString(36).slice(2, 8)}`;
    dlg.setAttribute("aria-labelledby", id);

    const head = document.createElement("div");
    head.className = "c2c-help__head";
    const h = document.createElement("h2");
    h.className = "c2c-help__title";
    h.id = id;
    h.textContent = title || model.title;
    if (model.category) {
        const cat = document.createElement("span");
        cat.className = "c2c-help__cat";
        cat.textContent = model.category;
        h.append(cat);
    }
    const close = document.createElement("button");
    close.type = "button";
    close.className = "c2c-help__close";
    close.textContent = "✕";
    close.title = "Close (Esc)";
    close.setAttribute("aria-label", "Close help");
    close.addEventListener("click", closeHelpCard);
    head.append(h, close);

    const body = document.createElement("div");
    body.className = "c2c-help__body";
    body.tabIndex = 0;                       // keyboard users can scroll a long card
    if (!model.summary.length) {
        const p = document.createElement("p");
        p.className = "c2c-help__empty";
        p.textContent = "This node has no description yet. Hover a control for its tooltip.";
        body.append(p);
    }
    for (const para of model.summary) {
        const p = document.createElement("p");
        p.textContent = para;
        body.append(p);
    }
    for (const sec of model.sections) {
        const hh = document.createElement("h3");
        hh.className = "c2c-help__h";
        hh.textContent = sec.heading;
        const dl = document.createElement("div");
        dl.className = "c2c-help__dl";
        for (const it of sec.items) {
            const box = document.createElement("div");
            box.className = "c2c-help__item";
            const t = document.createElement("span");
            t.className = "c2c-help__term";
            t.textContent = it.label;
            box.append(t);
            if (it.meta) {
                const m = document.createElement("span");
                m.className = "c2c-help__meta";
                m.textContent = it.meta;
                box.append(m);
            }
            if (it.detail) {
                const d = document.createElement("p");
                d.className = "c2c-help__detail";
                d.textContent = it.detail;
                box.append(d);
            }
            dl.append(box);
        }
        body.append(hh, dl);
    }
    dlg.append(head, body);
    dlg.dataset.helpText = helpText(model).slice(0, 4000);
    document.body.append(dlg);

    const rect = dlg.getBoundingClientRect();
    const pos = placeBeside(node ? nodeScreenRect(node) : null, rect.width || 420, rect.height || 400,
        window.innerWidth, window.innerHeight);
    dlg.style.left = `${Math.round(pos.left)}px`;
    dlg.style.top = `${Math.round(pos.top)}px`;

    const returnFocus = document.activeElement;
    const onKey = (e) => {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeHelpCard(); return; }
        if (dlg.contains(e.target)) e.stopPropagation();          // keys inside the card never reach the canvas
    };
    const onDown = (e) => { if (!dlg.contains(e.target)) closeHelpCard(); };
    const onWheel = (e) => { if (!dlg.contains(e.target)) closeHelpCard(); else e.stopPropagation(); };
    document.addEventListener("keydown", onKey, true);
    // next tick: the click that opened the card must not close it
    let armed = false;
    const t = setTimeout(() => {
        armed = true;
        document.addEventListener("pointerdown", onDown, true);
        document.addEventListener("wheel", onWheel, { capture: true, passive: true });
    }, 0);
    OPEN = {
        el: dlg, returnFocus,
        cleanup: () => {
            try { onClose?.(); } catch (_e) { /* ignore */ }
            clearTimeout(t);
            document.removeEventListener("keydown", onKey, true);
            if (armed) {
                document.removeEventListener("pointerdown", onDown, true);
                document.removeEventListener("wheel", onWheel, { capture: true });
            }
        },
    };
    close.focus({ preventScroll: true });
    return dlg;
}

/**
 * Paint the classic title-bar "?" (node-local coords, inside onDrawForeground). Colours are resolved strings, never
 * var() (a var() fillStyle paints black, memory var-in-canvas-bug). Skipped below 0.5 zoom and on narrow nodes.
 */
export function drawHelpBadge(ctx, node, { accent = "#b494ff", ink = "#eceaf8", scale = 1, hover = false } = {}) {
    if (!ctx || !node || scale < 0.5 || !showBadge(node.size?.[0] ?? 0, node.flags?.collapsed)) return;
    const th = globalThis.LiteGraph?.NODE_TITLE_HEIGHT ?? 30;
    const [cx, cy] = badgeCenter(node.size[0], th);
    ctx.save();
    ctx.beginPath();
    ctx.arc(cx, cy, BADGE_R, 0, Math.PI * 2);
    ctx.fillStyle = hover ? accent : "rgba(10,11,32,0.85)";
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = accent;
    ctx.stroke();
    ctx.fillStyle = hover ? "#07081a" : ink;
    ctx.font = "600 10px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("?", cx, cy + 0.5);
    ctx.restore();
}
