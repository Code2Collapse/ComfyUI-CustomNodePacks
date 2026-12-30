/**
 * c2c_ui/widget_card.js — the C2C widget card (L9.423 / L9.426, Phase 0.2 of the Nightcall Crimson UI plan).
 *
 * One compact DOM panel stands in for a node's classic widget rows. The standard widgets stay the SINGLE source of
 * truth: each card row mirrors one hidden widget, writes `widget.value` and runs the widget's own callback, so
 * save / load, undo, API prompts, widget-to-input links and every other extension keep working through the widget.
 * The card widget itself is display-only (`serialize = false` on the widget AND its options), placed after the
 * node's last saved widget, so widgets_values positions never move (fe 1.53 restore-by-position, L9.102).
 *
 * Rows: numbers -> scrub control (drag, Shift fine, double-click to type a value or a sum, steppers, fill track in
 * the pack accent, unit suffix); short combos -> segmented pill; long combos -> select; booleans -> off | on pill;
 * one-line strings -> a value you double-click to edit (Enter commits, Esc cancels). Row options:
 *   { widget, kind: "hidden" }                 managed + hidden with no row (another panel on the node edits it)
 *   { widget, label?, unit?, kind?, when?(values, node), hint?, title?, step?, snap?, slider?, labels?{value: text} }
 *   { section: "Caption" }                       a small uppercase caption with a hairline
 *   { group: "more", label: "More" }             a disclosure; later rows (or rows with group: "more") fold under it
 * A row also hides when the node's one visibility owner does not want its widget (`widget.__c2cWanted === false`,
 * set by CNP js/_widget_visibility.js setWidgetVisible while a card manages the widget) - one owner per node.
 * A row whose widget is driven by a link dims and says so. While a link is dragged, each row takes the drop for its
 * widget, and every hidden widget reports its row's y, so the socket sits on the row (both renderers draw it there).
 *
 * PORTED FROM: ComfyUI-AusBoss js/shared/widget_card.mjs mountWidgetCard + js/shared/widget_visibility.mjs
 * hideWidget/showWidget + js/shared/panel_layout.mjs pinVuePanelHeight (MIT, Copyright (c) 2026 ausboss,
 * LICENSE-AUSBOSS.txt). Adapted to C2C tokens (--cu-*), double-click editing, owner-driven visibility, hints, the
 * "More · n" count, the resize rules of c2c_ui (no per-frame loop: every update is event-driven).
 *
 * License: Apache-2.0 (adaptation).
 */
import {
    CARD_PAD, GROUP_HEIGHT, HINT_HEIGHT, ROW_GAP, ROW_HEIGHT, SECTION_HEIGHT, WRAPPER_INSET, WRAPPER_TOP,
    cardHeight, commitEdit, commitWidgetValue, comboValues, groupCount, isControl, isFloatWidget, isHeader, isSection,
    normaliseRows, rowKind, rowTops, controlWidth, scrubSteps, shortHint, socketMap, stepDecimals, visibleRows, widgetTooltip,
    prettyLabel, stripCommonLabelPrefix,
} from "./widget_card_core.js";
import { ensureStyles } from "./theme.js";
import { keepKeyInField, makeScrubInput } from "./scrub_input.js";

export const CARD_WIDGET = "c2c_widget_card";
const STYLE_ID = "c2c-ui-widget-card-v3";

const CSS = `
.dom-widget:has(> .c2c-card){pointer-events:none !important;user-select:none}
.c2c-card{position:relative;box-sizing:border-box;width:100%;margin-left:0;display:flex;flex-direction:column;gap:${ROW_GAP}px;
  padding:${CARD_PAD}px 8px;overflow:hidden;border-radius:9px;user-select:none;
  background:var(--cu-panel);
  border:1px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 22%,rgba(255,255,255,.05));
  font:12px/1.3 var(--cu-font-ui);color:var(--cu-ink);--cw-accent:var(--c2c-node-stripe,var(--cu-accent));pointer-events:none}
.c2c-card *{box-sizing:border-box}
.c2c-card__row{display:grid;grid-template-columns:minmax(58px,32%) 1fr;align-items:center;column-gap:8px;
  height:${ROW_HEIGHT}px;padding:0 1px;margin:0;border-radius:6px;flex:none;pointer-events:auto;
  transition:background .12s ease}
.c2c-card__row:hover{background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 6%,transparent)}
.c2c-card__row:hover .c2c-card__label{color:var(--cu-on-accent)}
.c2c-card__row.has-hint{height:${ROW_HEIGHT + HINT_HEIGHT}px;grid-template-rows:${ROW_HEIGHT}px ${HINT_HEIGHT}px}
.c2c-card__row[hidden],.c2c-card__section[hidden],.c2c-card__group[hidden]{display:none}
.c2c-card__label{overflow:hidden;white-space:nowrap;text-overflow:ellipsis;color:var(--cu-ink-soft);font-size:11px;
  font-weight:500;letter-spacing:.01em;user-select:none;cursor:default;transition:color .12s ease}
.c2c-card__hint{grid-column:1 / -1;font-size:11px;line-height:${HINT_HEIGHT}px;color:var(--cu-ink-dim);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-style:italic}
.c2c-card__ctl{display:flex;align-items:center;gap:6px;min-width:0;height:${ROW_HEIGHT}px}
.c2c-card__row.is-linked .c2c-card__ctl{opacity:.45;pointer-events:none}
.c2c-card__row.is-linked .c2c-card__label::after{content:" ← wired";color:var(--cw-accent);font-size:11px}
.c2c-card__row.is-disabled .c2c-card__ctl{opacity:.45;pointer-events:none}
.c2c-card__row.is-disabled .c2c-card__label{color:var(--cu-ink-dim)}
.c2c-card__section{height:${SECTION_HEIGHT}px;flex:none;display:flex;align-items:flex-end;gap:8px;
  color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 78%,var(--cu-ink-dim));
  font:600 11px/1 var(--cu-font-mono);letter-spacing:.1em;text-transform:uppercase;user-select:none}
.c2c-card__section::after{content:"";flex:1;height:1px;margin-bottom:4px;
  background:linear-gradient(90deg,color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 34%,var(--cu-edge)),transparent)}
.c2c-card__group{height:${GROUP_HEIGHT}px;flex:none;display:flex;align-items:center;gap:6px;padding:0 5px;margin-top:2px;
  border:1px solid transparent;border-radius:6px;
  background:transparent;color:var(--cu-ink-soft);
  font:600 11px/1 var(--cu-font-mono);letter-spacing:.09em;text-transform:uppercase;cursor:pointer;
  text-align:left;pointer-events:auto;transition:background .12s ease,color .12s ease}
.c2c-card__group:hover{color:var(--cu-on-accent);
  background:rgba(225,29,72,.14)}
.c2c-card__group .glyph{display:inline-block;width:10px;color:var(--cw-accent,var(--cu-accent));transition:transform .14s ease}
.c2c-card__group[aria-expanded="true"] .glyph{transform:rotate(90deg)}
.c2c-card__group .count{margin-left:auto;padding:2px 7px;border-radius:999px;font-variant-numeric:tabular-nums;font-size:11px;
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 20%,transparent);color:var(--cu-ink)}
.c2c-card button:focus-visible,.c2c-card select:focus-visible,.c2c-card input:focus-visible{outline:2px solid var(--cw-accent);
  outline-offset:1px}
.c2c-scrub{position:relative;display:flex;flex:1 1 0;min-width:0;height:${ROW_HEIGHT}px;border:1px solid rgba(255,255,255,.04);
  border-radius:6px;background:var(--cu-raised);overflow:hidden;color:var(--cu-ink);
  font:500 12px var(--cu-font-mono);font-variant-numeric:tabular-nums;transition:border-color .12s ease,background .12s ease}
.c2c-scrub:hover{background:color-mix(in srgb,var(--cu-raised) 82%,var(--cu-edge-strong));border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 44%,transparent)}
.c2c-scrub:focus-within{border-color:var(--cw-accent,var(--cu-accent));background:var(--cu-panel)}
.c2c-scrub.is-invalid{border-color:var(--cu-danger)}
.c2c-scrub__fill{position:absolute;left:0;top:0;bottom:0;pointer-events:none;
  background:linear-gradient(90deg,color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 14%,transparent),
    color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 32%,transparent));
  border-right:1.5px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 88%,transparent)}
.c2c-scrub>.c2c-scrub__input{position:relative;flex:1 1 auto;min-width:0;width:100%;height:100%;border:0;padding:0 6px;
  margin:0;background:transparent;color:inherit;text-align:center;cursor:ew-resize;user-select:none;font:inherit;
  outline:none;border-radius:0}
.c2c-scrub.is-editing>.c2c-scrub__input{cursor:text;user-select:text;background:var(--cu-sunken)}
.c2c-scrub.is-editing>.c2c-scrub__fill{display:none}
.c2c-scrub>.c2c-scrub__unit{position:relative;flex:none;align-self:center;padding:0 5px 0 1px;color:var(--cu-ink-dim);
  font:600 11px var(--cu-font-ui);letter-spacing:.04em;user-select:none;pointer-events:none}
.c2c-scrub>.c2c-scrub__step{position:relative;flex:none;width:16px;display:flex;flex-direction:column;
  border-left:1px solid rgba(255,255,255,.06);background:transparent}
.c2c-scrub>.c2c-scrub__step>button{flex:1 1 0;min-height:0;border:0;background:transparent;color:var(--cu-ink-soft);
  cursor:pointer;padding:0;margin:0;display:grid;place-items:center;border-radius:0;transition:color .1s,background .1s}
.c2c-scrub>.c2c-scrub__step>button:hover{color:var(--cu-on-accent);background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 24%,transparent)}
.c2c-card__seg{display:grid;grid-auto-flow:column;grid-auto-columns:1fr;width:100%;height:${ROW_HEIGHT}px;padding:2px;gap:2px;
  border:1px solid rgba(255,255,255,.04);border-radius:6px;background:var(--cu-raised)}
.c2c-card__seg button{min-width:0;border:0;border-radius:4px;padding:0 5px;background:transparent;
  color:var(--cu-ink-soft);font:600 11px/1 var(--cu-font-ui);cursor:pointer;white-space:nowrap;overflow:hidden;
  text-overflow:ellipsis;transition:background .12s,color .12s}
.c2c-card__seg button:hover{color:var(--cu-on-accent);background:rgba(225,29,72,.18)}
.c2c-card__seg button[aria-checked="true"]{background:var(--cw-accent,var(--cu-accent));color:var(--cu-on-accent);font-weight:700}
.c2c-card__select{width:100%;height:${ROW_HEIGHT}px;padding:0 24px 0 9px;border:1px solid rgba(255,255,255,.04);border-radius:6px;
  background:var(--cu-raised);color:var(--cu-ink);font:500 12px/24px var(--cu-font-ui);cursor:pointer;min-width:0;
  text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  background-image:linear-gradient(45deg,transparent 50%,var(--cu-ink-soft) 50%),linear-gradient(135deg,var(--cu-ink-soft) 50%,transparent 50%);
  background-position:calc(100% - 13px) 11px,calc(100% - 9px) 11px;background-size:4px 4px;background-repeat:no-repeat;
  transition:border-color .12s ease,background-color .12s ease}
.c2c-card__select:hover,.c2c-card__select[aria-expanded="true"]{background-color:color-mix(in srgb,var(--cu-raised) 82%,var(--cu-edge-strong));
  border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 56%,transparent)}
.c2c-card__select-dir{color:var(--cu-ink-dim);font-size:11px}
.c2c-combo-pop{position:fixed;z-index:100020;display:flex;flex-direction:column;min-width:340px;max-width:560px;
  max-height:min(440px,72vh);padding:8px;gap:6px;border-radius:10px;box-sizing:border-box;
  background:color-mix(in srgb,var(--cu-panel) 98%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 55%,var(--cu-edge));
  box-shadow:0 18px 44px rgba(0,0,0,.84),0 0 0 1px rgba(225,29,72,.18);
  color:var(--cu-ink);font:12px/1.4 var(--cu-font-ui,system-ui,sans-serif)}
.c2c-combo-pop__head{flex:0 0 auto;display:flex;align-items:center;gap:6px;padding:5px 9px;border-radius:6px;
  background:var(--cu-ground);border:1px solid var(--cu-edge)}
.c2c-combo-pop__head:focus-within{border-color:var(--cw-accent,var(--cu-accent));box-shadow:0 0 0 2px rgba(225,29,72,.18)}
.c2c-combo-pop__search{flex:1 1 auto;min-width:0;border:0;background:transparent;color:var(--cu-ink);
  font:12.5px/1.3 var(--cu-font-ui,system-ui,sans-serif);outline:none;padding:2px 0}
.c2c-combo-pop__search::placeholder{color:var(--cu-ink-dim)}
.c2c-combo-pop__count{flex:none;font:600 11px var(--cu-font-mono,monospace);color:var(--cu-ink-dim);font-variant-numeric:tabular-nums}
.c2c-combo-pop__clear{flex:none;border:0;background:transparent;color:var(--cu-ink-soft);cursor:pointer;
  padding:2px 5px;font:600 12px/1 var(--cu-font-ui);border-radius:4px}
.c2c-combo-pop__clear:hover{color:var(--cu-ink);background:rgba(255,255,255,.1)}
.c2c-combo-pop__recents{flex:0 0 auto;display:flex;flex-wrap:wrap;gap:4px;align-items:center;padding:2px 1px}
.c2c-combo-pop__rlabel{font:600 11px var(--cu-font-mono,monospace);text-transform:uppercase;letter-spacing:.05em;
  color:var(--cu-ink-dim);margin-right:2px}
.c2c-combo-pop__rchip{border:1px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 40%,var(--cu-edge));
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 14%,var(--cu-ground));
  color:var(--cu-ink-soft);border-radius:5px;padding:2px 7px;font:500 11px/1.4 var(--cu-font-ui);
  cursor:pointer;max-width:190px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-combo-pop__rchip:hover{color:var(--cu-on-accent);border-color:var(--cw-accent,var(--cu-accent));
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 28%,var(--cu-ground))}
.c2c-combo-pop__crumb{flex:0 0 auto;display:flex;align-items:center;gap:4px;font:600 11px var(--cu-font-mono,monospace);
  color:var(--cu-ink-dim);padding:2px 6px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.c2c-combo-pop__list{flex:1 1 auto;min-height:0;overflow-y:auto;overflow-x:hidden;display:flex;flex-direction:column;gap:2px;
  padding-right:2px;scrollbar-width:thin;scrollbar-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 45%,var(--cu-edge)) transparent}
.c2c-combo-pop__item{flex:0 0 auto;display:flex;align-items:center;gap:7px;min-height:28px;padding:5px 9px;border-radius:5px;border:0;
  box-sizing:border-box;background:transparent;color:var(--cu-ink);text-align:left;cursor:pointer;width:100%;
  font:12px/1.35 var(--cu-font-ui,system-ui,sans-serif);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.c2c-combo-pop__item:hover,.c2c-combo-pop__item.is-active{
  background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 26%,var(--cu-raised));color:var(--cu-on-accent)}
.c2c-combo-pop__item.is-selected{font-weight:600;background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 14%,transparent)}
.c2c-combo-pop__item.is-selected::before{content:"✓";color:var(--cw-accent,var(--cu-accent));font-size:11px;flex:none}
.c2c-combo-pop__item.is-folder{color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 75%,var(--cu-on-accent));font-weight:600}
.c2c-combo-pop__dir{color:var(--cu-ink-dim);font-size:11px;flex-shrink:1;overflow:hidden;text-overflow:ellipsis}
.c2c-combo-pop__name{overflow:hidden;text-overflow:ellipsis;flex:1 1 auto;min-width:0}
.c2c-combo-pop__item mark{background:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 42%,transparent);
  color:var(--cu-on-accent);border-radius:2px;padding:0 2px}
.c2c-combo-pop__empty,.c2c-combo-pop__more{flex:0 0 auto;padding:8px 10px;text-align:center;color:var(--cu-ink-dim);
  font:11px var(--cu-font-mono,monospace)}
.c2c-combo-thumb{position:fixed;z-index:100021;width:196px;padding:6px;border-radius:8px;box-sizing:border-box;
  background:color-mix(in srgb,var(--cu-panel) 98%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 55%,var(--cu-edge));
  box-shadow:0 12px 32px rgba(0,0,0,.78);pointer-events:none;display:flex;flex-direction:column;gap:4px}
.c2c-combo-thumb img,.c2c-combo-thumb video{width:100%;max-height:170px;object-fit:contain;border-radius:4px;
  background:repeating-conic-gradient(var(--cu-raised) 0% 25%,var(--cu-panel) 0% 50%) 50%/12px 12px}
.c2c-combo-thumb__cap{font:11px/1.25 var(--cu-font-mono,monospace);color:var(--cu-ink-soft);
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.c2c-card__label{cursor:help}
.c2c-card__label:hover{color:var(--cu-on-accent);text-decoration:underline dotted color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 70%,transparent);text-underline-offset:2px}
.c2c-param-info{position:fixed;z-index:100025;width:292px;max-width:calc(100vw - 16px);padding:9px 11px;border-radius:8px;
  box-sizing:border-box;display:flex;flex-direction:column;gap:5px;
  background:color-mix(in srgb,var(--cu-panel) 98%,var(--cu-ground));
  border:1px solid color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 58%,var(--cu-edge));
  box-shadow:0 14px 36px rgba(0,0,0,.8),0 0 0 1px rgba(225,29,72,.16);
  color:var(--cu-ink);font:11.5px/1.4 var(--cu-font-ui,system-ui,sans-serif)}
.c2c-param-info__head{display:flex;align-items:baseline;justify-content:space-between;gap:8px}
.c2c-param-info__title{font:700 12.5px/1.25 var(--cu-font-ui,system-ui,sans-serif);color:var(--cu-on-accent)}
.c2c-param-info__key{font:500 11px var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
.c2c-param-info__meta{display:flex;flex-wrap:wrap;gap:4px;font:600 11px var(--cu-font-mono,monospace)}
.c2c-param-info__pill{padding:1px 6px;border-radius:4px;background:rgba(225,29,72,.16);
  border:1px solid rgba(225,29,72,.38);color:var(--cu-series-4)}
.c2c-param-info__pill--def{background:rgba(255,255,255,.05);border-color:rgba(255,255,255,.14);color:var(--cu-ink-soft)}
.c2c-param-info__desc{color:var(--cu-ink);white-space:pre-wrap;word-break:break-word}
.c2c-param-info__foot{display:flex;align-items:center;justify-content:space-between;gap:6px;padding-top:4px;
  border-top:1px solid rgba(255,255,255,.08);font:11px var(--cu-font-mono,monospace);color:var(--cu-ink-dim)}
.c2c-param-info__reset{border:1px solid rgba(225,29,72,.55);background:rgba(225,29,72,.2);color:var(--cu-on-accent);
  border-radius:4px;padding:1px 7px;font:600 11px var(--cu-font-mono,monospace);cursor:pointer}
.c2c-param-info__reset:hover{background:rgba(225,29,72,.4)}
.c2c-card__text{width:100%;height:${ROW_HEIGHT}px;padding:0 9px;border:1px solid rgba(255,255,255,.04);border-radius:6px;
  background:var(--cu-raised);color:var(--cu-ink);font:12px var(--cu-font-mono);min-width:0;cursor:default;
  text-overflow:ellipsis;transition:border-color .12s ease,background .12s ease}
.c2c-card__text:hover{background:color-mix(in srgb,var(--cu-raised) 82%,var(--cu-edge-strong));border-color:color-mix(in srgb,var(--cw-accent,var(--cu-accent)) 44%,transparent)}
.c2c-card__text[readonly]{user-select:none}
.c2c-card__text:not([readonly]){cursor:text;border-color:var(--cw-accent,var(--cu-accent));background:var(--cu-panel)}
.c2c-card__text::placeholder{color:var(--cu-ink-dim);font-style:italic}
.c2c-card__corner{position:absolute;top:2px;right:4px;pointer-events:auto}
.c2c-card__live{display:flex;align-items:center;gap:6px;margin-top:2px;padding:2px 6px;border-radius:4px;
  background:color-mix(in srgb,var(--cu-ground) 85%,transparent);border:1px solid color-mix(in srgb,var(--cu-edge) 50%,transparent);
  font:600 11px/1.2 var(--cu-font-mono);color:var(--cu-ink-dim);letter-spacing:.03em;pointer-events:none}
.c2c-card__live[hidden]{display:none}
.c2c-card__live-dot{width:6px;height:6px;border-radius:50%;flex:none;background:var(--cw-accent,var(--cu-accent))}
.c2c-card__live.is-ok .c2c-card__live-dot{background:var(--cu-ok)}
.c2c-card__live.is-err .c2c-card__live-dot{background:var(--cu-danger)}
.c2c-card__live.is-run .c2c-card__live-dot{background:var(--cw-accent,var(--cu-accent));box-shadow:0 0 6px var(--cw-accent,var(--cu-accent))}
.c2c-card__live-bar{flex:1;height:3px;border-radius:2px;background:color-mix(in srgb,var(--cu-edge) 60%,transparent);overflow:hidden}
.c2c-card__live-fill{height:100%;width:0%;background:var(--cw-accent,var(--cu-accent));transition:width .12s linear}
.c2c-sections-bar{gap:4px !important;padding:4px 6px !important;border-radius:7px;
  background:color-mix(in srgb,var(--cu-sunken) 88%,transparent);
  border:1px solid color-mix(in srgb,var(--cu-edge) 65%,transparent);
  font:600 11px/1.3 var(--cu-font-mono,monospace) !important;letter-spacing:.03em}
.c2c-sections-bar .c2c-section-chip{border-radius:5px !important;padding:2px 7px !important;
  border:1px solid color-mix(in srgb,var(--cu-edge) 85%,transparent) !important;
  background:color-mix(in srgb,var(--cu-raised) 80%,transparent) !important;
  color:var(--cu-ink-soft) !important;transition:border-color .12s ease,background .12s ease,color .12s ease}
.c2c-sections-bar .c2c-section-chip:hover{color:var(--cu-ink) !important;
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent)) 55%,var(--cu-edge)) !important;
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent)) 14%,var(--cu-raised)) !important}
.c2c-sections-bar .c2c-section-chip[aria-expanded="true"]{
  color:var(--cu-ink) !important;
  border-color:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent)) 78%,transparent) !important;
  background:color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent)) 28%,var(--cu-sunken)) !important;
  box-shadow:0 0 8px color-mix(in srgb,var(--c2c-node-stripe,var(--cu-accent)) 26%,transparent)}
`;

export function ensureCardStyles() {
    ensureStyles();                                          // tokens and fonts: a graph can hold a card and no other C2C panel
    if (typeof document === "undefined") return;
    document.getElementById("c2c-ui-widget-card-v2")?.remove();
    if (document.getElementById(STYLE_ID)) return;
    const el = document.createElement("style");
    el.id = STYLE_ID;
    el.textContent = CSS;
    document.head.appendChild(el);
}

/** True when `name` is an accessor somewhere on the object's prototype chain (not an own property). */
function protoAccessor(obj, name) {
    for (let p = Object.getPrototypeOf(obj); p; p = Object.getPrototypeOf(p)) {
        const d = Object.getOwnPropertyDescriptor(p, name);
        if (d) return !!(d.get || d.set);
    }
    return false;
}

// ── hide / show a standard widget (both renderers) ─────────────────────────────────────────────────────────────────
const STASH = "__c2cCardStash";

/** Collapse a widget to no space in classic LiteGraph and hide it in Nodes 2.0; the value and socket stay. */
export function hideWidget(w) {
    if (!w) return false;
    if (w[STASH]) { if (w.options) w.options.hidden = true; return false; }
    let options = w.options ?? {};
    w[STASH] = {
        computeSize: w.computeSize, computeLayoutSize: w.computeLayoutSize, draw: w.draw,
        own: Object.fromEntries(["computeSize", "computeLayoutSize", "draw"].map((k) => [k, Object.prototype.hasOwnProperty.call(w, k)])),
        hidden: w.hidden, optionsHidden: options.hidden,
    };
    w.hidden = true;
    options.hidden = true;
    // fe 1.53+ BaseWidget keeps options in a reactive store behind a prototype accessor whose setter already carries
    // `hidden` over (and Nodes 2.0 reads that store): never shadow it. Older plain widgets get an own accessor that
    // re-applies the flag when the frontend swaps the options object (restore, control_after_generate).
    if (!protoAccessor(w, "options")) {
        try {
            Object.defineProperty(w, "options", {
                configurable: true, enumerable: true,
                get: () => options,
                set: (next) => { options = next ?? {}; options.hidden = true; },
            });
            w[STASH].ownOptions = true;
        } catch (_e) { w.options = options; }
    }
    w.computeSize = () => [0, -4];
    w.computeLayoutSize = () => ({ minWidth: 0, minHeight: 0 });
    w.draw = () => {};
    if (w.element) w.element.style.display = "none";
    return true;
}

export function showWidget(w) {
    const s = w?.[STASH];
    if (!s) return false;
    for (const k of ["computeSize", "computeLayoutSize", "draw"]) {
        if (!s.own[k]) delete w[k]; else w[k] = s[k];
    }
    if (s.ownOptions) {
        const options = w.options;
        try { delete w.options; } catch (_e) { /* not configurable */ }
        w.options = options;
    }
    if (w.options) { if (s.optionsHidden === undefined) delete w.options.hidden; else w.options.hidden = s.optionsHidden; }
    w.hidden = s.hidden;
    if (w.element) w.element.style.display = "";
    w[STASH] = undefined;
    return true;
}

// ── helpers ────────────────────────────────────────────────────────────────────────────────────────────────────────
const el = (tag, cls = "", text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
};
const findWidget = (node, name) => node.widgets?.find((w) => w?.name === name) ?? null;
const widgetSlotIndex = (node, name) => (node.inputs ? node.inputs.findIndex((i) => i?.widget?.name === name || i?.__c2cOrigWidget?.name === name) : -1);
const widgetSlot = (node, name) => { const idx = widgetSlotIndex(node, name); return idx >= 0 ? node.inputs[idx] : null; };
const isLinked = (node, name) => {
    const idx = widgetSlotIndex(node, name);
    if (idx < 0) return false;
    const s = node.inputs[idx];
    if (!s || s.link == null) return false;
    if (typeof node.getInputLink === "function" && node.getInputLink(idx)) return true;
    const L = node.graph?.links;
    if (L) {
        const l = typeof L.get === "function" ? L.get(s.link) : L[s.link];
        return Boolean(l);
    }
    return true;
};
/** True when `name` on `node` is wired to its enclosing Subgraph's inputNode (-10) (promoted widget).
 *  Promoted widgets must NOT be marked hidden in ComfyUI's widget store, or the outer SubgraphNode hides them. */
function isPromotedToSubgraph(node, name) {
    const g = node?.graph;
    if (!g) return false;
    const slot = widgetSlot(node, name);
    if (!slot || slot.link == null) return false;
    const L = g.links;
    const link = L ? (typeof L.get === "function" ? L.get(slot.link) : L[slot.link]) : null;
    if (!link) return false;
    const inputId = g.inputNode?.id ?? -10;
    return link.origin_id === inputId || link.origin_id === -10;
}
const isVue = () => {
    try { return globalThis.app?.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled") === true || !!globalThis.LiteGraph?.vueNodesMode; }
    catch (_e) { return false; }
};
/** Tell core's change tracker a gesture finished (one undo step). */
export function markChanged() {
    try { globalThis.app?.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.(); } catch (_e) { /* ignore */ }
    try { globalThis.app?.graph?.setDirtyCanvas?.(true, true); } catch (_e) { /* ignore */ }
}

/**
 * Mount a card on `node`. Returns the card state { element, widget, refresh(), dispose(), rows } or null when no
 * row found its widget. Options:
 *   rows        row list (see header); `normaliseRows` gives every row its group
 *   minWidth    node width floor while the card is on (default 280)
 *   accent      pack colour for fills / focus; default the node's Nodes 2.0 stripe or the C2C accent
 *   corner      an element placed in the card's top-right corner (a "?" button)
 *   fit(node)   called after the card's height changed (Nodes 2.0: the owner's fit-to-content); classic default:
 *               the node keeps its extra height and moves by the change, never below its computed floor
 *   nodeData    the definition, for tooltips (default node.constructor.nodeData)
 */
export function mountWidgetCard(node, { rows, minWidth = 280, accent = "", corner = null, fit = null, nodeData = null } = {}) {
    if (!node || node.__c2cCard) return node?.__c2cCard ?? null;
    ensureCardStyles();
    const def = nodeData ?? node.constructor?.nodeData ?? {};
    const list = normaliseRows(rows).filter((r) => !isControl(r) || findWidget(node, r.widget));
    if (!list.some(isControl)) return null;

    const root = el("div", "c2c-card c2c-ui-card");
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", `${node.title || def.display_name || "Node"} settings`);
    if (accent) root.style.setProperty("--cw-accent", accent);
    const state = { node, element: root, rows: list, entries: [], height: 0, widget: null, disposed: false,
        managed: [], socketed: [], queued: false };
    const timers = new Set();
    const closers = new Set();
    node.__c2cCard = state;

    const values = () => Object.fromEntries((node.widgets ?? []).map((w) => [w.name, w.value]));
    const PROP = "c2c_card_open";
    const groupOpen = (g) => Array.isArray(node.properties?.[PROP]) && node.properties[PROP].includes(g);
    const setGroupOpen = (g, open) => {
        node.properties ??= {};
        const s = new Set(Array.isArray(node.properties[PROP]) ? node.properties[PROP] : []);
        if (open) s.add(g); else s.delete(g);
        node.properties[PROP] = [...s];
        refresh();
    };
    const setWidget = (name, value, settle = true) => {
        const w = findWidget(node, name);
        if (!w || w.disabled || w.value === value) return;
        commitWidgetValue(node, w, value, globalThis.app?.canvas);
        node.setDirtyCanvas?.(true, true);
        if (settle) markChanged();
    };

    // ── builders: each returns sync(values) ──
    const buildScrub = (row, w, into) => {
        const isFloat = isFloatWidget(w);
        const s = scrubSteps(w.options, isFloat, row.unit === "px");
        const step = row.step ?? s.step;
        const ctl = makeScrubInput({
            value: Number(w.value) || 0, min: Number(w.options?.min ?? -Infinity), max: Number(w.options?.max ?? Infinity),
            step, fineStep: s.fineStep, decimals: row.decimals ?? s.decimals, isFloat,
            minDecimals: isFloat ? Math.min(row.decimals ?? s.decimals, Math.max(1, stepDecimals(step))) : null,
            unit: row.unit || "", label: row.label, title: row.title ?? widgetTooltip(def, row.widget, w),
            snap: !!row.snap, slider: row.slider !== false,
            onChange: (v) => setWidget(row.widget, isFloat ? v : Math.round(v), false),
            onSettle: markChanged,
        });
        into.append(ctl.root);
        state.editors.set(row.widget, () => ctl.edit());
        return (vals) => ctl.set(Number(vals[row.widget]) || 0);
    };
    const buildSegment = (row, w, into, bool = false) => {
        const seg = el("div", "c2c-card__seg");
        seg.setAttribute("role", "radiogroup");
        seg.setAttribute("aria-label", row.label);
        const buttons = new Map();
        let built = [];
        const add = (v) => {
            const label = bool ? (v ? (row.onText ?? "on") : (row.offText ?? "off")) : (row.labels?.[v] ?? String(v));
            const b = el("button", "", label);
            b.type = "button";
            b.setAttribute("role", "radio");
            b.title = row.titles?.[v] ?? String(label);
            b.addEventListener("pointerdown", (e) => e.stopPropagation());
            b.addEventListener("click", (e) => { e.stopPropagation(); setWidget(row.widget, v); });
            seg.append(b);
            buttons.set(v, b);
        };
        const build = () => {
            seg.textContent = ""; buttons.clear();
            built = bool ? [false, true] : comboValues(w);
            built.forEach(add);
        };
        build();
        // arrow keys move inside a radiogroup
        seg.addEventListener("keydown", (e) => {
            keepKeyInField(e);
            if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
            const vals = [...buttons.keys()];
            const i = vals.indexOf(bool ? !!w.value : w.value);
            const n = vals[(i + (e.key === "ArrowRight" ? 1 : -1) + vals.length) % vals.length];
            setWidget(row.widget, n);
            buttons.get(n)?.focus();
            e.preventDefault();
        });
        into.append(seg);
        return (vals) => {
            if (!bool) {
                const now = comboValues(w);
                if (now.length !== built.length || now.some((v, i) => v !== built[i])) build();
            }
            const cur = bool ? !!vals[row.widget] : vals[row.widget];
            if (!bool && typeof cur === "string" && cur !== "" && !buttons.has(cur)) add(cur);
            for (const [v, b] of buttons) {
                const on = v === cur;
                b.setAttribute("aria-checked", String(on));
                b.tabIndex = on ? 0 : -1;
            }
        };
    };
    // ── searchable / filterable combo popover (AusBoss + fuzzy + recents + folder browse) ──
    const RECENT_KEY = "c2c.combo.recents.v1";
    const MAX_RENDER = 250;
    const readRecents = (rk) => {
        try {
            const all = JSON.parse(localStorage.getItem(RECENT_KEY) || "{}");
            return Array.isArray(all[rk]) ? all[rk] : [];
        } catch (_e) { return []; }
    };
    const pushRecent = (rk, val) => {
        try {
            const all = JSON.parse(localStorage.getItem(RECENT_KEY) || "{}");
            const cur = Array.isArray(all[rk]) ? all[rk].filter((x) => x !== val) : [];
            cur.unshift(val);
            all[rk] = cur.slice(0, 4);
            localStorage.setItem(RECENT_KEY, JSON.stringify(all));
        } catch (_e) { /* quota / private mode */ }
    };
    const splitPath = (s) => {
        const norm = String(s ?? "").replace(/\\/g, "/");
        const i = norm.lastIndexOf("/");
        return i >= 0 ? { dir: norm.slice(0, i + 1), name: norm.slice(i + 1) } : { dir: "", name: norm };
    };
    const fuzzyMatch = (text, q) => {
        const lo = text.toLowerCase();
        let ti = 0;
        for (let qi = 0; qi < q.length; qi++) {
            const ch = q[qi];
            if (ch === " ") continue;
            ti = lo.indexOf(ch, ti);
            if (ti < 0) return false;
            ti += 1;
        }
        return true;
    };
    const appendHighlighted = (parent, text, terms) => {
        if (!terms.length) { parent.textContent = text; return; }
        const esc = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).filter(Boolean);
        if (!esc.length) { parent.textContent = text; return; }
        const re = new RegExp(`(${esc.join("|")})`, "gi");
        const parts = text.split(re);
        for (let i = 0; i < parts.length; i++) {
            if (!parts[i]) continue;
            if (i % 2 === 1) { const m = document.createElement("mark"); m.textContent = parts[i]; parent.append(m); }
            else parent.append(document.createTextNode(parts[i]));
        }
    };
    const buildSelect = (row, w, into) => {
        const btn = el("button", "c2c-card__select");
        btn.type = "button";
        btn.setAttribute("role", "combobox");
        btn.setAttribute("aria-haspopup", "listbox");
        btn.setAttribute("aria-expanded", "false");
        btn.setAttribute("aria-label", row.label);
        const rk = `${node.comfyClass || node.type || "node"}::${row.widget}`;
        let currentVal = "";

        const displayFor = (v) => row.labels?.[v] ?? String(v ?? "");
        const paintTrigger = (cur) => {
            currentVal = cur ?? "";
            const label = displayFor(currentVal);
            const opts = comboValues(w);
            btn.textContent = "";
            if (label.includes("/") || label.includes("\\")) {
                const { dir, name } = splitPath(label);
                if (dir) { const d = el("span", "c2c-card__select-dir", dir); btn.append(d); }
                btn.append(document.createTextNode(name));
            } else {
                btn.textContent = label;
            }
            const baseTip = row.title ?? widgetTooltip(def, row.widget, w);
            const cnt = opts.length ? `${opts.length} options · Click to search & filter` : "";
            btn.title = [label, cnt, baseTip].filter(Boolean).join("\n");
        };

        const openPopover = (initialChar = "") => {
            // Close any other open C2C combo popover first
            if (typeof globalThis.__c2cCloseComboPop === "function") globalThis.__c2cCloseComboPop();

            const rawOpts = comboValues(w);
            const curStr = String(currentVal ?? "");
            const allOpts = rawOpts.some((v) => String(v) === curStr) || !curStr ? rawOpts : [...rawOpts, currentVal];
            const hasPaths = allOpts.some((v) => { const s = String(v); return s.includes("/") || s.includes("\\"); });

            // Start inside current selection's folder when browsing paths
            let dir = [];
            if (hasPaths && !initialChar && curStr) {
                const parts = curStr.replace(/\\/g, "/").split("/").filter(Boolean);
                if (parts.length > 1) dir = parts.slice(0, -1);
            }

            const pop = el("div", "c2c-combo-pop");
            pop.style.setProperty("--cw-accent", root.style.getPropertyValue("--cw-accent") || "var(--cu-accent)");
            const head = el("div", "c2c-combo-pop__head");
            const search = el("input", "c2c-combo-pop__search");
            search.type = "text";
            search.spellcheck = false;
            search.placeholder = hasPaths ? "Search all folders or filter…" : "Type to search & filter…";
            search.value = initialChar;
            const countEl = el("span", "c2c-combo-pop__count");
            const clearBtn = el("button", "c2c-combo-pop__clear", "×");
            clearBtn.type = "button";
            clearBtn.title = "Clear filter";
            clearBtn.hidden = !initialChar;
            head.append(search, countEl, clearBtn);

            const recentsWrap = el("div", "c2c-combo-pop__recents");
            const crumbEl = el("div", "c2c-combo-pop__crumb");
            const listEl = el("div", "c2c-combo-pop__list");
            listEl.setAttribute("role", "listbox");
            pop.append(head, recentsWrap, crumbEl, listEl);

            let rowsNow = [];
            let activeIdx = 0;
            let thumbEl = null;
            const IMG_RE = /\.(png|jpe?g|webp|gif|bmp|avif)(\s+\[(input|output|temp)\])?$/i;
            const VID_RE = /\.(mp4|webm|mov|mkv)(\s+\[(input|output|temp)\])?$/i;
            const hideThumb = () => { if (thumbEl) { thumbEl.remove(); thumbEl = null; } };
            const mediaUrlFor = (val) => {
                const s = String(val ?? "").trim();
                const m = /^(.*?)(?:\s+\[(input|output|temp)\])?$/.exec(s);
                if (!m) return null;
                const type = m[2] || "input";
                const full = m[1].replace(/\\/g, "/");
                const i = full.lastIndexOf("/");
                const subfolder = i >= 0 ? full.slice(0, i) : "";
                const filename = i >= 0 ? full.slice(i + 1) : full;
                if (!filename) return null;
                const q = new URLSearchParams({ filename, subfolder, type });
                return `/view?${q.toString()}`;
            };
            const showThumb = (val) => {
                const s = String(val ?? "");
                const isImg = IMG_RE.test(s);
                const isVid = !isImg && VID_RE.test(s);
                if (!isImg && !isVid) { hideThumb(); return; }
                const url = mediaUrlFor(s);
                if (!url) { hideThumb(); return; }
                hideThumb();
                const box = el("div", "c2c-combo-thumb");
                box.style.setProperty("--cw-accent", pop.style.getPropertyValue("--cw-accent"));
                if (isImg) {
                    const im = document.createElement("img");
                    im.src = url;
                    im.onerror = () => hideThumb();
                    box.append(im);
                } else {
                    const vd = document.createElement("video");
                    vd.src = url; vd.muted = true; vd.loop = true; vd.autoplay = true; vd.playsInline = true;
                    vd.onerror = () => hideThumb();
                    box.append(vd);
                }
                box.append(el("div", "c2c-combo-thumb__cap", splitPath(s).name || s));
                const pr = pop.getBoundingClientRect();
                const vw = window.innerWidth, vh = window.innerHeight;
                const left = (pr.right + 206 <= vw) ? pr.right + 6 : Math.max(8, pr.left - 202);
                const top = Math.max(8, Math.min(vh - 210, pr.top));
                box.style.left = `${Math.round(left)}px`;
                box.style.top = `${Math.round(top)}px`;
                document.body.append(box);
                thumbEl = box;
            };

            const close = (restoreFocus = false) => {
                closers.delete(close);
                if (globalThis.__c2cCloseComboPop === close) globalThis.__c2cCloseComboPop = null;
                hideThumb();
                pop.remove();
                btn.setAttribute("aria-expanded", "false");
                window.removeEventListener("pointerdown", onOutside, true);
                window.removeEventListener("resize", onReposition);
                window.removeEventListener("scroll", onOutsideScroll, true);
                if (restoreFocus) btn.focus();
            };
            const commit = (val) => {
                if (allOpts.length >= 6) pushRecent(rk, String(val));
                const hit = rawOpts.find((v) => String(v) === String(val));
                setWidget(row.widget, hit !== undefined ? hit : val);
                close(true);
            };

            const renderRecents = (q) => {
                recentsWrap.textContent = "";
                if (q || allOpts.length < 6) { recentsWrap.hidden = true; return; }
                const recs = readRecents(rk).filter((r) => allOpts.some((v) => String(v) === r));
                if (!recs.length) { recentsWrap.hidden = true; return; }
                recentsWrap.hidden = false;
                recentsWrap.append(el("span", "c2c-combo-pop__rlabel", "Recent"));
                for (const r of recs) {
                    const { name } = splitPath(displayFor(r));
                    const chip = el("button", "c2c-combo-pop__rchip", name || displayFor(r));
                    chip.type = "button";
                    chip.title = displayFor(r);
                    chip.addEventListener("pointerdown", (e) => e.stopPropagation());
                    chip.addEventListener("click", (e) => { e.stopPropagation(); commit(r); });
                    recentsWrap.append(chip);
                }
            };

            const computeRows = (query) => {
                const q = query.trim();
                const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
                if (terms.length) {
                    let hits = allOpts.filter((v) => {
                        const txt = `${displayFor(v)} ${String(v)}`.toLowerCase();
                        return terms.every((t) => txt.includes(t));
                    });
                    if (!hits.length) {
                        const joined = terms.join("");
                        hits = allOpts.filter((v) => fuzzyMatch(`${displayFor(v)} ${String(v)}`, joined));
                    }
                    return { items: hits.map((v) => ({ kind: "opt", value: v })), terms, total: hits.length };
                }
                if (hasPaths) {
                    const folders = new Map();
                    const files = [];
                    for (const v of allOpts) {
                        const parts = String(v).replace(/\\/g, "/").split("/").filter(Boolean);
                        if (!dir.every((p, i) => parts[i] === p)) continue;
                        const seg = parts[dir.length];
                        if (!seg) { files.push({ kind: "opt", value: v }); continue; }
                        if (parts.length > dir.length + 1) {
                            if (!folders.has(seg)) folders.set(seg, { kind: "dir", label: seg, nextDir: [...dir, seg] });
                        } else {
                            files.push({ kind: "opt", value: v });
                        }
                    }
                    const items = [
                        ...(dir.length ? [{ kind: "back", label: "..", nextDir: dir.slice(0, -1) }] : []),
                        ...folders.values(),
                        ...files,
                    ];
                    return { items, terms: [], total: allOpts.length };
                }
                return { items: allOpts.map((v) => ({ kind: "opt", value: v })), terms: [], total: allOpts.length };
            };

            const highlightActive = () => {
                const nodes = listEl.querySelectorAll(".c2c-combo-pop__item");
                nodes.forEach((n, i) => n.classList.toggle("is-active", i === activeIdx));
                nodes[activeIdx]?.scrollIntoView?.({ block: "nearest" });
                const it = rowsNow[activeIdx];
                if (it?.kind === "opt") showThumb(it.value);
                else hideThumb();
            };

            const renderList = () => {
                const q = search.value;
                clearBtn.hidden = !q;
                renderRecents(q.trim());
                crumbEl.hidden = !hasPaths || !!q.trim() || !dir.length;
                if (!crumbEl.hidden) crumbEl.textContent = `📁 /${dir.join("/")}`;

                const { items, terms, total } = computeRows(q);
                rowsNow = items.slice(0, MAX_RENDER);
                countEl.textContent = q.trim() ? `${total} / ${allOpts.length}` : `${allOpts.length}`;
                listEl.textContent = "";

                if (!rowsNow.length) {
                    listEl.append(el("div", "c2c-combo-pop__empty", `No match for "${q.trim()}"`));
                    activeIdx = -1;
                    return;
                }
                const selIdx = rowsNow.findIndex((r) => r.kind === "opt" && String(r.value) === curStr);
                activeIdx = selIdx >= 0 ? selIdx : 0;

                rowsNow.forEach((item, idx) => {
                    const rowBtn = el("button", "c2c-combo-pop__item");
                    rowBtn.type = "button";
                    rowBtn.setAttribute("role", "option");
                    if (idx === activeIdx) rowBtn.classList.add("is-active");
                    if (item.kind === "back") {
                        rowBtn.classList.add("is-folder");
                        rowBtn.textContent = "↩ ..";
                    } else if (item.kind === "dir") {
                        rowBtn.classList.add("is-folder");
                        rowBtn.textContent = `📁 ${item.label}/`;
                    } else {
                        const lbl = displayFor(item.value);
                        if (String(item.value) === curStr) rowBtn.classList.add("is-selected");
                        rowBtn.title = lbl;
                        if (hasPaths && q.trim()) {
                            const { dir: d, name } = splitPath(lbl);
                            if (d) { const ds = el("span", "c2c-combo-pop__dir"); appendHighlighted(ds, d, terms); rowBtn.append(ds); }
                            const ns = el("span", "c2c-combo-pop__name");
                            appendHighlighted(ns, name, terms);
                            rowBtn.append(ns);
                        } else if (hasPaths && !q.trim()) {
                            const { name } = splitPath(lbl);
                            const ns = el("span", "c2c-combo-pop__name", name || lbl);
                            rowBtn.append(ns);
                        } else {
                            const ns = el("span", "c2c-combo-pop__name");
                            appendHighlighted(ns, lbl, terms);
                            rowBtn.append(ns);
                        }
                    }
                    rowBtn.addEventListener("pointerenter", () => { activeIdx = idx; highlightActive(); });
                    rowBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
                    rowBtn.addEventListener("click", (e) => {
                        e.stopPropagation();
                        if (item.kind === "dir" || item.kind === "back") {
                            dir = item.nextDir;
                            renderList();
                            search.focus();
                        } else {
                            commit(item.value);
                        }
                    });
                    listEl.append(rowBtn);
                });
                if (items.length > MAX_RENDER) {
                    listEl.append(el("div", "c2c-combo-pop__more", `+ ${items.length - MAX_RENDER} more — type to filter`));
                }
                highlightActive();
            };

            const position = () => {
                const r = btn.getBoundingClientRect();
                const vw = window.innerWidth, vh = window.innerHeight;
                const wPop = Math.min(540, Math.max(340, r.width + 64));
                pop.style.width = `${wPop}px`;
                const popH = Math.min(440, Math.floor(vh * 0.72), pop.offsetHeight || 340);
                const left = Math.max(8, Math.min(vw - wPop - 8, r.left));
                const below = vh - r.bottom - 10;
                const top = below >= popH || below >= r.top ? Math.min(vh - popH - 8, r.bottom + 4) : Math.max(8, r.top - popH - 4);
                pop.style.left = `${Math.round(left)}px`;
                pop.style.top = `${Math.round(top)}px`;
            };

            const onOutside = (e) => { if (!pop.contains(e.target) && e.target !== btn && !btn.contains(e.target)) close(false); };
            const onOutsideScroll = (e) => { if (!pop.contains(e.target)) close(false); };
            const onReposition = () => position();

            pop.addEventListener("pointerdown", (e) => e.stopPropagation());
            pop.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
            clearBtn.addEventListener("click", (e) => { e.stopPropagation(); search.value = ""; renderList(); search.focus(); });
            search.addEventListener("input", renderList);
            search.addEventListener("keydown", (e) => {
                keepKeyInField(e);
                if (e.key === "Escape") { e.preventDefault(); close(true); return; }
                if (e.key === "Tab") { close(false); return; }
                if (e.key === "ArrowDown") {
                    e.preventDefault();
                    if (rowsNow.length) { activeIdx = (activeIdx + 1) % rowsNow.length; highlightActive(); }
                    return;
                }
                if (e.key === "ArrowUp") {
                    e.preventDefault();
                    if (rowsNow.length) { activeIdx = (activeIdx - 1 + rowsNow.length) % rowsNow.length; highlightActive(); }
                    return;
                }
                if (e.key === "Enter") {
                    e.preventDefault();
                    const item = rowsNow[activeIdx];
                    if (!item) return;
                    if (item.kind === "dir" || item.kind === "back") { dir = item.nextDir; renderList(); }
                    else commit(item.value);
                    return;
                }
                if (e.key === "Backspace" && !search.value && dir.length) {
                    e.preventDefault();
                    dir = dir.slice(0, -1);
                    renderList();
                }
            });

            document.body.append(pop);
            btn.setAttribute("aria-expanded", "true");
            closers.add(close);
            globalThis.__c2cCloseComboPop = close;
            renderList();
            position();
            search.focus();
            if (initialChar) search.setSelectionRange(initialChar.length, initialChar.length);
            window.addEventListener("pointerdown", onOutside, true);
            window.addEventListener("resize", onReposition);
            window.addEventListener("scroll", onOutsideScroll, true);
        };

        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            if (btn.getAttribute("aria-expanded") === "true") globalThis.__c2cCloseComboPop?.();
            else openPopover();
        });
        btn.addEventListener("wheel", (e) => {
            if (!e.altKey) return;
            e.preventDefault(); e.stopPropagation();
            const opts = comboValues(w);
            if (!opts.length) return;
            const i = opts.findIndex((v) => String(v) === String(currentVal));
            const next = opts[(Math.max(0, i) + (e.deltaY > 0 ? 1 : -1) + opts.length) % opts.length];
            setWidget(row.widget, next);
        }, { passive: false });
        btn.addEventListener("keydown", (e) => {
            keepKeyInField(e);
            if (e.key === "Enter" || e.key === " " || e.key === "ArrowDown") {
                e.preventDefault(); openPopover();
            } else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey && !e.altKey) {
                e.preventDefault(); openPopover(e.key);
            }
        });
        into.append(btn);
        return (vals) => paintTrigger(vals[row.widget]);
    };
    const buildText = (row, w, into) => {
        const input = el("input", "c2c-card__text");
        input.type = "text";
        input.readOnly = true;
        input.spellcheck = false;
        input.placeholder = row.placeholder ?? "double-click to type";
        input.setAttribute("aria-label", row.label);
        input.title = `${row.title ?? widgetTooltip(def, row.widget, w)}\nDouble-click to edit · Enter commits · Esc cancels`.trim();
        let before = "";
        const begin = () => {
            if (!input.readOnly) return;
            before = String(findWidget(node, row.widget)?.value ?? "");
            input.readOnly = false; input.focus(); input.select();
        };
        const end = (accept) => {
            if (input.readOnly) return;
            input.readOnly = true;
            const r = commitEdit(input.value, { kind: "text", current: before });
            if (accept && r.changed) setWidget(row.widget, r.value);
            else input.value = before;
        };
        input.addEventListener("pointerdown", (e) => { e.stopPropagation(); });
        input.addEventListener("dblclick", (e) => { e.preventDefault(); e.stopPropagation(); begin(); });
        input.addEventListener("blur", () => end(true));
        input.addEventListener("keydown", (e) => {
            keepKeyInField(e);
            if (input.readOnly) { if (e.key === "Enter" || e.key === "F2") { e.preventDefault(); begin(); } return; }
            if (e.key === "Enter") { e.preventDefault(); end(true); }
            else if (e.key === "Escape") { e.preventDefault(); end(false); }
        });
        into.append(input);
        state.editors.set(row.widget, begin);
        return (vals) => { if (input.readOnly) input.value = String(vals[row.widget] ?? ""); };
    };
    state.editors = new Map();

    // ── build rows ──
    for (const row of list) {
        if (isSection(row)) {
            const s = el("div", "c2c-card__section", row.section);
            state.entries.push({ row, element: s, syncs: [] });
            root.append(s);
            continue;
        }
        if (isHeader(row)) {
            const h = el("button", "c2c-card__group");
            h.type = "button";
            h.title = row.title ?? "Show / hide the secondary settings";
            const glyph = el("span", "glyph", "▸");
            const count = el("span", "count", "");
            h.append(glyph, el("span", "", row.label ?? "More"), count);
            h.addEventListener("pointerdown", (e) => e.stopPropagation());
            h.addEventListener("click", (e) => {
                e.stopPropagation();
                state.savedH = 0;
                state.savedUntil = 0;
                if (node.__c2cSavedH) delete node.__c2cSavedH;
                setGroupOpen(row.group, !groupOpen(row.group));
            });
            state.entries.push({ row, element: h, header: true, count, syncs: [] });
            root.append(h);
            continue;
        }
        const w = findWidget(node, row.widget);
        // the widget's real type: an owner may already have set type = "hidden" (CNP setWidgetVisible)
        w.__c2cCardType = w.__mec_origType ?? w.type;
        const kind = rowKind(row, w, controlWidth(Math.max(minWidth, Number(node.size?.[0]) || 0)));
        if (kind === "skip") continue;
        // D3: a widget hidden ONLY because its input socket is currently linked must remain wanted when unwired
        const alreadyHidden = !isLinked(node, w.name) && (w.__mec_hidden === true || w.hidden === true || String(w.type || "").includes("hidden"));
        const syncManagedHide = (mw) => {
            if (!mw) return;
            if (isPromotedToSubgraph(node, mw.name)) {
                showWidget(mw);
                if ("__mec_origType" in mw && mw.__mec_origType !== undefined) {
                    mw.type = mw.__mec_origType;
                    delete mw.__mec_origType;
                }
                mw.hidden = false;
                if (mw.options) mw.options.hidden = false;
            } else {
                hideWidget(mw);
            }
        };
        if (kind === "hidden") {
            // another panel on the node owns this control (e.g. the lerp panel's curve chips): the widget stays
            // the saved value, hidden under the card, its socket on the card's top edge
            if (w.__c2cWanted === undefined) w.__c2cWanted = !alreadyHidden;
            syncManagedHide(w);
            w.__c2cCard = state;
            state.managed.push(w);
            continue;
        }
        // the owner's verdict before the card took the widget over (it may already be hidden)
        if (w.__c2cWanted === undefined) w.__c2cWanted = !alreadyHidden;
        syncManagedHide(w);
        w.__c2cCard = state;
        state.managed.push(w);
        const line = el("div", "c2c-card__row");
        const label = el("span", "c2c-card__label", (w.label && w.label !== row.widget) ? w.label : (row.label ?? prettyLabel(row.widget)));
        const tip = row.title ?? widgetTooltip(def, row.widget, w);
        label.addEventListener("dblclick", (e) => {
            e.stopPropagation();
            if (w.disabled || isLinked(node, row.widget)
                || line.classList.contains("is-disabled") || line.classList.contains("is-linked")
                || line.classList.contains("is-stock-ghost") || line.classList.contains("is-fluid-follow-muted")) return;
            state.editors.get(row.widget)?.();
        });
        // Rich instant Parameter Info Preview card on hover (every parameter on every C2C & H3 node!)
        const showParamInfo = () => {
            if (typeof globalThis.__c2cCloseParamInfo === "function") globalThis.__c2cCloseParamInfo();
            const spec = def?.input?.required?.[row.widget] ?? def?.input?.optional?.[row.widget];
            const cfg = (Array.isArray(spec) && spec[1] && typeof spec[1] === "object") ? spec[1] : (w.options || {});
            const rawType = Array.isArray(spec?.[0]) ? `COMBO (${spec[0].length})`
                : String(spec?.[0] || w.__c2cCardType || w.type || "VALUE").toUpperCase();
            const defVal = cfg.default !== undefined ? cfg.default : (Array.isArray(spec?.[0]) ? spec[0][0] : undefined);
            const curVal = w.value;
            const rangeTxt = (cfg.min !== undefined && cfg.max !== undefined)
                ? `${cfg.min} .. ${cfg.max}${cfg.step ? ` (step ${cfg.step})` : ""}`
                : "";

            const card = el("div", "c2c-param-info");
            card.style.setProperty("--cw-accent", root.style.getPropertyValue("--cw-accent") || "var(--cu-accent)");
            const hd = el("div", "c2c-param-info__head");
            hd.append(el("span", "c2c-param-info__title", label.textContent || row.widget));
            hd.append(el("span", "c2c-param-info__key", row.widget));
            const meta = el("div", "c2c-param-info__meta");
            meta.append(el("span", "c2c-param-info__pill", rawType));
            if (rangeTxt) meta.append(el("span", "c2c-param-info__pill c2c-param-info__pill--def", rangeTxt));
            if (defVal !== undefined) meta.append(el("span", "c2c-param-info__pill c2c-param-info__pill--def", `default: ${String(defVal)}`));

            const autoDesc = tip || `Controls "${label.textContent || row.widget}" (${rawType.toLowerCase()}) on ${node.title || node.comfyClass || "this node"}.`;
            const desc = el("div", "c2c-param-info__desc", autoDesc);

            const foot = el("div", "c2c-param-info__foot");
            const curShort = String(curVal ?? "").length > 26 ? `${String(curVal).slice(0, 25)}…` : String(curVal ?? "");
            foot.append(el("span", "", `Now: ${curShort}`));
            const modified = defVal !== undefined && String(curVal) !== String(defVal);
            if (modified) {
                const rbtn = el("button", "c2c-param-info__reset", "Reset");
                rbtn.type = "button";
                rbtn.addEventListener("pointerdown", (e) => e.stopPropagation());
                rbtn.addEventListener("click", (e) => {
                    e.stopPropagation();
                    setWidget(row.widget, defVal);
                    closeInfo();
                });
                foot.append(rbtn);
            } else {
                foot.append(el("span", "", "dbl-click to edit"));
            }
            card.append(hd, meta, desc, foot);
            document.body.append(card);

            const r = label.getBoundingClientRect();
            const vw = window.innerWidth, vh = window.innerHeight;
            const cw = card.offsetWidth || 292, ch = card.offsetHeight || 110;
            const left = (r.left - cw - 10 >= 8) ? (r.left - cw - 10) : Math.min(vw - cw - 8, r.right + 10);
            const top = Math.max(8, Math.min(vh - ch - 8, r.top - 6));
            card.style.left = `${Math.round(left)}px`;
            card.style.top = `${Math.round(top)}px`;

            let hideT = 0;
            const closeInfo = () => {
                if (hideT) { clearTimeout(hideT); timers.delete(hideT); hideT = 0; }
                closers.delete(closeInfo);
                if (globalThis.__c2cCloseParamInfo === closeInfo) globalThis.__c2cCloseParamInfo = null;
                card.remove();
            };
            const scheduleHide = () => {
                if (hideT) { clearTimeout(hideT); timers.delete(hideT); }
                hideT = setTimeout(() => { timers.delete(hideT); hideT = 0; closeInfo(); }, 180);
                timers.add(hideT);
            };
            card.addEventListener("pointerenter", () => { if (hideT) { clearTimeout(hideT); timers.delete(hideT); hideT = 0; } });
            card.addEventListener("pointerleave", scheduleHide);
            card.addEventListener("pointerdown", (e) => e.stopPropagation());
            closers.add(closeInfo);
            globalThis.__c2cCloseParamInfo = closeInfo;
            return scheduleHide;
        };
        let hoverTimer = 0;
        let hideFn = null;
        label.addEventListener("pointerenter", () => {
            if (hoverTimer) { clearTimeout(hoverTimer); timers.delete(hoverTimer); }
            hoverTimer = setTimeout(() => {
                timers.delete(hoverTimer);
                hoverTimer = 0;
                if (state.disposed) return;
                hideFn = showParamInfo();
            }, 220);
            timers.add(hoverTimer);
        });
        label.addEventListener("pointerleave", () => {
            if (hoverTimer) { clearTimeout(hoverTimer); timers.delete(hoverTimer); hoverTimer = 0; }
            if (typeof hideFn === "function") hideFn();
        });
        label.addEventListener("pointerdown", () => {
            if (hoverTimer) { clearTimeout(hoverTimer); timers.delete(hoverTimer); hoverTimer = 0; }
            if (typeof globalThis.__c2cCloseParamInfo === "function") globalThis.__c2cCloseParamInfo();
        });
        const ctl = el("div", "c2c-card__ctl");
        let sync;
        if (kind === "scrub") sync = buildScrub(row, w, ctl);
        else if (kind === "segment") sync = buildSegment(row, w, ctl);
        else if (kind === "switch") sync = buildSegment(row, w, ctl, true);
        else if (kind === "select") sync = buildSelect(row, w, ctl);
        else sync = buildText(row, w, ctl);
        line.append(label, ctl);
        if (row.hint) {
            const text = typeof row.hint === "string" ? row.hint : shortHint(tip);
            if (text) { line.classList.add("has-hint"); line.append(el("div", "c2c-card__hint", text)); }
            else row.hint = false;
        }
        state.entries.push({ row, element: line, labelEl: label, syncs: [sync], name: row.widget });
        root.append(line);
    }
    if (corner) {
        const c = el("div", "c2c-card__corner");
        c.append(corner);
        root.append(c);
    }
    if (!state.managed.length) { node.__c2cCard = undefined; return null; }

    // empty card space falls through to the canvas (node drag); controls keep their own pointer events
    root.addEventListener("pointerdown", (e) => {
        if (e.target.closest("button,input,select,.c2c-scrub")) e.stopPropagation();
    });

    // ── the DOM widget: display-only, after the last saved widget ──
    const widget = node.addDOMWidget(CARD_WIDGET, "c2c-card", root, {
        serialize: false, hideOnZoom: false,
        getMinHeight: () => state.height + WRAPPER_INSET,
        getMaxHeight: () => state.height + WRAPPER_INSET,
    });
    widget.serialize = false;                  // options.serialize alone still saves it (fe 1.53, L9.102)
    if (widget.options) widget.options.serialize = false;
    widget.computeSize = (width) => [Math.max(minWidth, Number(width || node.size?.[0] || minWidth)), state.height + WRAPPER_INSET];
    widget.computeLayoutSize = undefined;       // Nodes 2.0: a fixed row, never a share of spare height (AusBoss)
    state.widget = widget;
    try {
        const arr = node.widgets;
        const at = arr.indexOf(widget);
        let lastSaved = -1;
        arr.forEach((x, i) => { if (x !== widget && x.serialize !== false && x.options?.serialize !== false) lastSaved = i; });
        if (at > lastSaved + 1) { arr.splice(at, 1); arr.splice(lastSaved + 1, 0, widget); }
    } catch (_e) { /* order is cosmetic */ }
    // width floor: DOM widget computeSize gives height only, so the node's computeSize carries the floor
    const ownCompute = node.computeSize;
    node.computeSize = function (...a) {
        const out = ownCompute.apply(this, a);
        if (state.disposed) return out;
        return [Math.max(out[0], minWidth), out[1]];
    };
    root.style.minWidth = `${Math.max(0, minWidth - 20)}px`;

    // ── sockets: each hidden widget with an input slot reports its row's y ──
    let sockets = new Map();
    for (const w of state.managed) {
        if (!widgetSlot(node, w.name)) continue;
        const desc = Object.getOwnPropertyDescriptor(w, "y");
        if (desc?.get) continue;
        let stored = w.y;
        try {
            Object.defineProperty(w, "y", {
                configurable: true, enumerable: true,
                get: () => {
                    if (state.disposed) return stored;
                    const cy = Number(state.widget?.y);
                    if (!Number.isFinite(cy)) return stored;
                    const off = sockets.get(w.name);
                    return off !== undefined ? cy + off : stored;
                },
                set: (v) => { stored = v; },
            });
            state.socketed.push({ w, restore: () => { delete w.y; w.y = stored; } });
        } catch (_e) { /* sealed widget */ }
    }
    // while a link is dragged, the row under the pointer takes the drop for its widget
    const rowAt = (canvasY) => {
        const cardY = Number(state.widget?.y);
        if (!Number.isFinite(cardY)) return null;
        const local = canvasY - node.pos[1] - cardY - WRAPPER_TOP;
        const vis = state.visible || [];
        const tops = rowTops(vis);
        for (let i = 0; i < vis.length; i++) {
            if (!isControl(vis[i])) continue;
            if (local >= tops[i] && local <= tops[i] + ROW_HEIGHT) return vis[i].widget;
        }
        return null;
    };
    const ownGetWidgetOnPos = node.getWidgetOnPos;
    if (typeof ownGetWidgetOnPos === "function") {
        node.getWidgetOnPos = function (x, y, inc) {
            const found = ownGetWidgetOnPos.call(this, x, y, inc);
            if (state.disposed || found !== state.widget) return found;
            // Map card row -> real widget while dragging links OR when ComfyUI queries with inc=true
            // (e.g. right-click "Promote Widget" inside a subgraph).
            if (!inc && !globalThis.app?.canvas?.linkConnector?.isConnecting) return found;
            const name = rowAt(y);
            return (name && findWidget(this, name)) || found;
        };
    }

    // ── refresh (event-driven only) ──
    function refresh() {
        state.queued = false;
        if (state.disposed) return;
        const vals = values();
        const groups = {};
        for (const e of state.entries) if (e.header) groups[e.row.group] = groupOpen(e.row.group);
        const ctx = { node, wanted: (name) => findWidget(node, name)?.__c2cWanted };
        const vis = visibleRows(list, vals, groups, ctx);
        state.visible = vis;
        const shown = new Set(vis);
        const visLabeled = [];
        for (const e of state.entries) {
            const on = shown.has(e.row);
            e.element.hidden = !on;
            if (e.header) {
                e.element.setAttribute("aria-expanded", String(!!groups[e.row.group]));
                e.count.textContent = String(groupCount(list, e.row.group, vals, ctx));
            }
            if (!on || !e.name) continue;
            if (e.labelEl) {
                const w = findWidget(node, e.name);
                const baseLabel = (w?.label && w.label !== e.name) ? w.label : (e.row.label ?? prettyLabel(e.name));
                visLabeled.push({ widget: e.name, label: baseLabel, el: e.labelEl });
            }
            const linked = isLinked(node, e.name);
            const curW = findWidget(node, e.name);
            e.element.classList.toggle("is-linked", linked);
            e.element.classList.toggle("is-disabled", Boolean(curW?.disabled));
            for (const s of e.syncs) { try { s(vals); } catch (err) { console.error(err); } }
        }
        if (visLabeled.length) {
            const stripped = stripCommonLabelPrefix(visLabeled);
            for (const item of visLabeled) {
                const nextLabel = stripped.get(item.widget) ?? item.label;
                item.el.dataset.fullLabel = item.label;
                if (item.el.textContent !== nextLabel) item.el.textContent = nextLabel;
            }
        }
        // Store relative offsets (base 0) so w.y getter adds live state.widget.y once LiteGraph lays out the node (N1)
        sockets = socketMap(list, vis, 0);
        // D2 (Nodes 2.0): only keep sockets detached for linked or explicitly exposed (c2c_slot_getset.js) inputs so
        // unwired card rows stay compact (~406px) instead of listing every hidden control as a left socket.
        if (Array.isArray(node.inputs)) {
            for (const mw of state.managed) {
                const slot = widgetSlot(node, mw.name);
                if (!slot) continue;
                if (slot.widget && !slot.__c2cOrigWidget) slot.__c2cOrigWidget = slot.widget;
                if (!slot.__c2cOrigWidget) continue;
                const wantSocket = slot.link != null || Boolean(slot.__c2cExposed);
                if (wantSocket) {
                    if (slot.widget) { slot.widget = undefined; delete slot.pos; }
                } else if (!slot.widget) {
                    slot.widget = slot.__c2cOrigWidget;
                }
            }
        }
        const liveEl = root.querySelector?.(".c2c-card__live");
        const liveVisible = Boolean(liveEl && !liveEl.hidden);
        const liveH = liveVisible ? 26 : 0;
        const h = (vis.length ? cardHeight(vis) : 0) + liveH;
        root.style.display = (vis.length || liveVisible) ? "" : "none";
        root.style.height = `${h}px`;
        if (h !== state.height) {
            const first = !state.height;
            const change = first ? 0 : h - state.height;
            state.height = h;
            if (typeof fit === "function" && isVue()) {
                // Never refit a workflow-loaded node on initial mount unless healing a bloated pre-card height (L9.678).
                if (!first || (!state.restoring && !node.__c2cFromWorkflow)) {
                    try { fit(node); } catch (_e) { /* cosmetic */ }
                } else if (first && node.__c2cFromWorkflow && !node.__c2cPlayer && state.managed.length >= 10) {
                    try { fit(node, { healBloatedOnly: true }); } catch (_e) { /* cosmetic */ }
                }
            } else if (!state.restoring && node.size) {
                try {
                    const floor = node.computeSize()[1];
                    const activeSaved = (state.savedH > 0 && Date.now() < state.savedUntil)
                        ? state.savedH
                        : (Number(node.__c2cSavedH) > 0 ? Number(node.__c2cSavedH) : 0);
                    const keepSaved = first && (node.__c2cFromWorkflow || node.__c2cLayoutConfigured);
                    // Never add +change on top of node.size[1] when growing; during the workflow-restore window
                    // keep savedH across BOTH first AND subsequent layout-driven refreshes (e.g. rows folding on 2nd refresh).
                    const want = activeSaved > 0
                        ? Math.max(floor, activeSaved)
                        : first
                            ? (keepSaved ? Math.max(floor, node.size[1]) : floor)
                            : (change > 0 ? Math.max(floor, node.size[1]) : Math.max(floor, node.size[1] + change));
                    if (activeSaved > 0) {
                        if (Math.abs(want - node.size[1]) > 0.5 || node.size[0] < minWidth) {
                            node.setSize([Math.max(node.size[0], minWidth), want]);
                        }
                    } else if (!keepSaved || want > node.size[1] || node.size[0] < minWidth) {
                        node.setSize([Math.max(node.size[0], minWidth), want]);
                    }
                } catch (_e) { /* cosmetic */ }
            }
        }
        node._widgetSlotsDirty = true;
        node.setDirtyCanvas?.(true, true);
    }
    const refreshSoon = () => {
        if (state.queued || state.disposed) return;
        state.queued = true;
        queueMicrotask(refresh);
    };
    state.refresh = refresh;
    state.refreshSoon = refreshSoon;

    const chain = (obj, name, fn) => {
        const prev = obj[name];
        obj[name] = function (...a) { const r = prev?.apply(this, a); try { fn.apply(this, a); } catch (e) { console.error(e); } return r; };
        return () => { obj[name] = prev; };
    };
    const undo = [];
    for (const w of state.managed) undo.push(chain(w, "callback", refreshSoon));
    const syncAllManagedHide = () => {
        for (const mw of state.managed) {
            if (isPromotedToSubgraph(node, mw.name)) {
                showWidget(mw);
                if ("__mec_origType" in mw && mw.__mec_origType !== undefined) {
                    mw.type = mw.__mec_origType;
                    delete mw.__mec_origType;
                }
                mw.hidden = false;
                if (mw.options) mw.options.hidden = false;
            } else {
                hideWidget(mw);
            }
        }
    };
    undo.push(chain(node, "onConfigure", (info) => {
        node.__c2cFromWorkflow = true;
        const sh = Number(info?.size?.[1] ?? node.size?.[1]);
        if (Number.isFinite(sh) && sh > 0) {
            state.savedH = sh;
            state.savedUntil = Date.now() + 2000;
        }
        state.restoring = true;
        queueMicrotask(() => {
            syncAllManagedHide();
            try { refresh(); } finally { state.restoring = false; }
            // a save made before the card fits the classic rows: never leave the card clipped
            try {
                if (isVue() && typeof fit === "function" && !node.__c2cPlayer && state.managed.length >= 10) {
                    fit(node, { healBloatedOnly: true });
                } else {
                    const floor = node.computeSize()[1];
                    if (!isVue() && node.size[1] < floor) node.setSize([node.size[0], floor]);
                }
            } catch (_e) { /* cosmetic */ }
        });
    }));
    const onConn = () => {
        syncAllManagedHide();
        refreshSoon();
    };
    // L9.603 D1 + R2-1: Convert to Subgraph chains or replaces node.onConnectionsChange AFTER mount.
    // Wrap EVERY assigned function in a fresh closure with a shared re-entrancy flag so:
    //  - useChainCallback(node.onConnectionsChange, fn) captures the PREVIOUS wrapper (zero recursion),
    //  - full replacement (node.onConnectionsChange = fn) still triggers onConn(),
    //  - onConn() fires once after the entire chain completes.
    let inConn = false;
    const makeConnWrap = (fn) => function (...a) {
        if (inConn) return typeof fn === "function" ? fn.apply(this, a) : undefined;
        inConn = true;
        try {
            return typeof fn === "function" ? fn.apply(this, a) : undefined;
        } finally {
            inConn = false;
            onConn();
        }
    };
    let rawConn = node.onConnectionsChange;
    let curConnWrap = makeConnWrap(rawConn);
    try {
        Object.defineProperty(node, "onConnectionsChange", {
            configurable: true,
            enumerable: true,
            get() { return curConnWrap; },
            set(fn) {
                rawConn = fn;
                curConnWrap = makeConnWrap(fn);
            },
        });
        undo.push(() => {
            delete node.onConnectionsChange;
            if (rawConn !== undefined) node.onConnectionsChange = rawConn;
        });
    } catch (_e) {
        undo.push(chain(node, "onConnectionsChange", onConn));
    }
    if (typeof node.disconnectInput === "function") {
        undo.push(chain(node, "disconnectInput", onConn));
    }
    undo.push(chain(node, "onSerialize", (o) => {
        if (!Array.isArray(node.inputs) || !Array.isArray(o?.inputs)) return;
        for (let i = 0; i < node.inputs.length; i++) {
            const orig = node.inputs[i]?.__c2cOrigWidget;
            if (orig && o.inputs[i] && !o.inputs[i].widget) o.inputs[i].widget = orig;
        }
    }));
    // A removed node releases its card at once (both renderers; a subgraph convert's old instance too): every
    // listener lives on the card's own elements, so dropping them + the chained hooks frees the whole closure. A node
    // added back gets a new card from its mounter (CNP js/c2c_widget_cards.js onAdded).
    undo.push(chain(node, "onRemoved", () => state.dispose()));

    state.dispose = () => {
        if (state.disposed) return;
        state.disposed = true;
        for (const t of timers) clearTimeout(t);
        timers.clear();
        for (const fn of [...closers]) { try { fn(); } catch (_e) { /* ignore */ } }
        closers.clear();
        for (const s of state.socketed) s.restore();
        for (const u of undo.reverse()) u();
        if (typeof ownGetWidgetOnPos === "function") node.getWidgetOnPos = ownGetWidgetOnPos;
        node.computeSize = ownCompute;
        for (const w of state.managed) {
            const slot = widgetSlot(node, w.name);
            if (slot?.__c2cOrigWidget) {
                slot.widget = slot.__c2cOrigWidget;
                delete slot.__c2cOrigWidget;
            }
            showWidget(w);
            w.__c2cCard = undefined;
        }
        try {
            // removeWidget also drops it from the frontend's DOM-widget store (a bare splice left the element there)
            if (node.widgets?.includes(widget) && typeof node.removeWidget === "function") node.removeWidget(widget);
            else {
                const i = node.widgets?.indexOf(widget) ?? -1;
                if (i >= 0) node.widgets.splice(i, 1);
                widget.onRemove?.();
            }
        } catch (_e) { /* node mid-removal */ }
        try { root.remove(); root.replaceChildren?.(); } catch (_e) { /* ignore */ }
        state.editors.clear();
        state.entries.length = 0;
        state.managed.length = 0;
        state.socketed.length = 0;
        state.visible = [];
        sockets = new Map();
        state.widget = null;
        state.node = null;
        node.__c2cCard = undefined;
    };
    refresh();
    return state;
}
