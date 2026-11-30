// c2c_seedlist_panel.js - seed preview for Seed List Generator (C2C) / SeedListMEC (L9.282 UI pass, 2026-11-30).
//
// Shows the seeds the node will output BEFORE the run, as chips you can click to copy, with shot names when
// shot_ids is set. Exact for mode "increment" and "hash" (same rule as _helper_features.seeds_for: (base+i) & 0xFFFFFFFF;
// first 4 bytes of sha256("{base}-{i}") big-endian) - tests/test_seedlist_panel_mirror.py checks it against Python.
// Mode "random" uses Python's Mersenne Twister: not imitated here, the panel says the seeds are made at run time.
// SHA-256 needs crypto.subtle (secure context: localhost or https); without it hash mode also says "at run time".
// serialize=false: nothing is saved by the panel. Both renderers.
import { app } from "../../scripts/app.js";

const NODE = "SeedListMEC";
const SHOW = 12;
const PANEL_H = 104;

export function incrementSeeds(base, count) {
    const out = [];
    for (let i = 0; i < count; i++) out.push(Number((BigInt(base) + BigInt(i)) & 0xFFFFFFFFn));
    return out;
}
export async function hashSeeds(base, count, subtle = globalThis.crypto?.subtle) {
    if (!subtle) return null;
    const enc = new TextEncoder(), out = [];
    for (let i = 0; i < count; i++) {
        const d = new DataView(await subtle.digest("SHA-256", enc.encode(`${base}-${i}`)));
        out.push(d.getUint32(0, false));
    }
    return out;
}
/** Same splitting as _helper_features.parse_shot_ids is not needed for the preview: names are display-only. */
function shotNames(text) {
    return String(text || "").split(/[,;\n]/).map((s) => s.trim()).filter(Boolean);
}

const CSS = `
.c2c-seeds{box-sizing:border-box;display:flex;flex-direction:column;gap:5px;padding:4px 2px;
  font:11px system-ui,sans-serif;color:var(--c2c-fg,#d8dcf0)}
.c2c-seeds__head{display:flex;justify-content:space-between;font:600 9px system-ui,sans-serif;letter-spacing:.08em;
  text-transform:uppercase;opacity:.65}
.c2c-seeds__list{display:flex;flex-wrap:wrap;gap:4px;max-height:66px;overflow:auto}
.c2c-seeds__chip{all:unset;cursor:copy;padding:2px 6px;border-radius:6px;font:600 10px ui-monospace,monospace;
  background:var(--c2c-bg3,#0f1430);border:1px solid var(--c2c-border,#26305a)}
.c2c-seeds__chip:hover,.c2c-seeds__chip:focus-visible{border-color:var(--c2c-accent,#92c6fa);outline:none}
.c2c-seeds__chip b{color:var(--c2c-accent,#92c6fa);font-weight:600;margin-right:4px}
.c2c-seeds__note{opacity:.7}
`;
function ensureCss() {
    if (document.getElementById("c2c-seeds-css")) return;
    const s = document.createElement("style"); s.id = "c2c-seeds-css"; s.textContent = CSS; document.head.appendChild(s);
}

function attach(node) {
    if (node.__c2cSeeds) return;
    ensureCss();
    const root = document.createElement("div"); root.className = "c2c-seeds";
    const head = document.createElement("div"); head.className = "c2c-seeds__head";
    const list = document.createElement("div"); list.className = "c2c-seeds__list";
    root.append(head, list);

    let gen = 0, pending = 0;
    const paint = async () => {
        pending = 0;
        const my = ++gen;
        const v = Object.fromEntries((node.widgets || []).map((w) => [w.name, w.value]));
        const count = Math.max(1, Math.min(1024, v.count | 0)), base = Math.max(0, Number(v.base_seed) || 0);
        const shots = shotNames(v.shot_ids);
        const n = shots.length || count;
        let seeds = null, why = "";
        if (v.mode === "increment") seeds = incrementSeeds(base, n);
        else if (v.mode === "hash") { seeds = await hashSeeds(base, n); if (!seeds) why = "hash seeds are made at run time here (no crypto.subtle)"; }
        else why = "random seeds are made at run time (Python's generator)";
        if (my !== gen) return;                                   // a newer change arrived while hashing
        list.innerHTML = "";
        head.innerHTML = "";
        const l = document.createElement("span"); l.textContent = shots.length ? `${shots.length} shots` : `${count} seeds`;
        const r = document.createElement("span"); r.textContent = seeds ? "click a seed to copy" : "";
        head.append(l, r);
        if (!seeds) {
            const p = document.createElement("div"); p.className = "c2c-seeds__note"; p.textContent = why; list.appendChild(p);
            return;
        }
        // with shot_ids the node maps shots onto its own per-shot bases: show names only as labels, not values
        if (shots.length) {
            const p = document.createElement("div"); p.className = "c2c-seeds__note";
            p.textContent = "per-shot seeds are listed in seed_map_json after the run";
            list.appendChild(p);
            return;
        }
        seeds.slice(0, SHOW).forEach((s, i) => {
            const b = document.createElement("button");
            b.type = "button"; b.className = "c2c-seeds__chip"; b.title = `seed ${i}: ${s} (click to copy)`;
            const k = document.createElement("b"); k.textContent = String(i);
            b.append(k, document.createTextNode(String(s)));
            b.addEventListener("pointerdown", (e) => e.stopPropagation());
            b.addEventListener("click", (e) => { e.stopPropagation(); navigator.clipboard?.writeText(String(s)).catch(() => {}); });
            list.appendChild(b);
        });
        if (seeds.length > SHOW) {
            const p = document.createElement("span"); p.className = "c2c-seeds__note"; p.textContent = `+ ${seeds.length - SHOW} more`;
            list.appendChild(p);
        }
    };
    const invalidate = () => { if (!pending) pending = requestAnimationFrame(() => { paint(); }); };

    const widget = node.addDOMWidget("c2c_seedlist_panel", "div", root, {
        serialize: false, hideOnZoom: false, getMinHeight: () => PANEL_H, getHeight: () => PANEL_H });
    widget.serialize = false;
    widget.computeSize = (width) => [width, PANEL_H];
    for (const w of node.widgets || []) {
        if (w === widget) continue;
        const prev = w.callback;
        w.callback = function (...a) { const r = prev?.apply(this, a); invalidate(); return r; };
    }
    node.__c2cSeeds = { invalidate };
    invalidate();
}

app.registerExtension({
    name: "C2C.SeedListPanel",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            try { attach(this); } catch (e) { console.warn("[C2C.SeedListPanel]", e); }
            return r;
        };
        const configure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = configure?.apply(this, arguments);
            this.__c2cSeeds?.invalidate();
            return r;
        };
    },
});
