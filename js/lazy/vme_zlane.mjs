/**
 * L9.463 P3 - Video Mask Editor "Layer order" lane: front / behind keys per frame for Mask Placement.
 *
 * The lane is stored in the Image Mask Editor's hidden widget video_z_keys in MaskPlacementMEC's z_keys_json format:
 *   {"<frame>": [["placement", "<obj>"] | ["<obj>", "placement"] | ["auto", "<obj>"], ...]}
 * A key holds until that object's next key (exactly how MaskPlacementMEC reads it). The node sends the lane out on
 * its appended z_keys_json output (nodes/video_mask_editor.py normalize_z_lane).
 *
 * Pure helpers (parse / serialize / setKey / removeKey / segments) + mountZLane(), the DOM row of the editor.
 * Colours come from the caller's theme proxy (resolved literal colours; canvas ignores var()).
 */

export const RELATIONS = [
    ["placement", "Placement in front"],
    ["object", "Object in front"],
    ["auto", "Auto"],
];

/** text -> { lane: Map<frame, Map<obj, rel>>, error } ; never throws (a bad saved value = empty lane + error). */
export function parseLane(text) {
    const lane = new Map();
    const s = text == null ? "" : String(text).trim();
    if (!s || s === "null") return { lane, error: null };
    let data;
    try { data = JSON.parse(s); } catch (e) { return { lane, error: "not valid JSON" }; }
    if (data == null) return { lane, error: null };
    if (typeof data !== "object" || Array.isArray(data)) return { lane, error: "not an object" };
    for (const [fk, raw] of Object.entries(data)) {
        const f = Number.parseInt(fk, 10);
        if (!Number.isFinite(f) || f < 0 || String(f) !== String(fk).trim()) continue;
        const pairs = Array.isArray(raw) && raw.length && !Array.isArray(raw[0]) ? [raw] : (Array.isArray(raw) ? raw : []);
        for (const p of pairs) {
            if (!Array.isArray(p) || p.length !== 2) continue;
            const a = String(p[0]).trim().toLowerCase(), b = String(p[1]).trim().toLowerCase();
            let rel, obj;
            if (a === "auto") { rel = "auto"; obj = b; }
            else if (a === "placement" && b !== "placement") { rel = "placement"; obj = b; }
            else if (b === "placement" && a !== "placement") { rel = "object"; obj = a; }
            else continue;
            obj = obj.replace(/^obj[\s_#]*/, "");
            if (!/^\d+$/.test(obj)) continue;
            obj = String(Number.parseInt(obj, 10));
            if (!lane.has(f)) lane.set(f, new Map());
            lane.get(f).set(obj, rel);
        }
    }
    return { lane, error: null };
}

function pairOf(obj, rel) {
    if (rel === "placement") return ["placement", obj];
    if (rel === "object") return [obj, "placement"];
    return ["auto", obj];
}

/** lane -> compact JSON sorted by frame ("" when empty: the default, as before). */
export function serializeLane(lane) {
    const frames = [...lane.keys()].filter((f) => lane.get(f)?.size).sort((p, q) => p - q);
    if (!frames.length) return "";
    const out = {};
    for (const f of frames) {
        const row = lane.get(f);
        out[String(f)] = [...row.keys()].sort((p, q) => +p - +q).map((o) => pairOf(o, row.get(o)));
    }
    return JSON.stringify(out);
}

function cloneLane(lane) {
    const n = new Map();
    for (const [f, row] of lane) n.set(f, new Map(row));
    return n;
}

export function setKey(lane, frame, obj, rel) {
    if (!RELATIONS.some(([r]) => r === rel)) throw new Error(`unknown relation ${rel}`);
    const o = String(Math.max(0, Number.parseInt(obj, 10) || 0));
    const f = Math.max(0, Math.floor(+frame || 0));
    const n = cloneLane(lane);
    if (!n.has(f)) n.set(f, new Map());
    n.get(f).set(o, rel);
    return n;
}

export function removeKey(lane, frame, obj) {
    const n = cloneLane(lane);
    const row = n.get(frame);
    if (!row) return n;
    if (obj == null) n.delete(frame);
    else { row.delete(String(obj)); if (!row.size) n.delete(frame); }
    return n;
}

export function objectsIn(lane) {
    const s = new Set();
    for (const row of lane.values()) for (const o of row.keys()) s.add(o);
    return [...s].sort((p, q) => +p - +q);
}

/** Keyed segments of one object: [{start, end, rel}] (end inclusive), a key holding until the next one. */
export function segments(lane, obj, count) {
    const o = String(obj);
    const keys = [...lane.keys()].filter((f) => lane.get(f).has(o) && f < count).sort((p, q) => p - q);
    return keys.map((f, i) => ({ start: f, end: (i + 1 < keys.length ? keys[i + 1] : count) - 1, rel: lane.get(f).get(o) }));
}

/** The object's relation in force at a frame (null = no key yet: MaskPlacement's automatic / default order). */
export function relationAt(lane, obj, frame) {
    let best = null, bf = -1;
    for (const [f, row] of lane) if (f <= frame && f > bf && row.has(String(obj))) { bf = f; best = row.get(String(obj)); }
    return best;
}

/**
 * The editor row. opts: { el(tag, css, props), C (theme), font, btnCss(opts), getFrame(), getCount(),
 *   read() -> string, write(string), onSeek(frame) }.
 * Returns { root, draw(), refresh(), destroy(), set(rel), remove(), undo(), redo(), lane(), object() }.
 */
export function mountZLane(parent, opts) {
    const { el, C } = opts;
    const parsed = parseLane(opts.read());
    let lane = parsed.lane;
    let obj = objectsIn(lane)[0] || "0";
    const undo = [], redo = [];
    const disposers = [];
    const on = (target, type, fn, o) => { target.addEventListener(type, fn, o); disposers.push(() => target.removeEventListener(type, fn, o)); };

    const root = el("div", `display:flex;align-items:center;gap:8px;padding:6px 16px;border-top:1px solid ${C.border};
        background:${C.bg2};flex:0 0 auto;`);
    root.dataset.vmeZlane = "1";
    const label = el("span", `font-size:12px;font-weight:600;color:${C.text};white-space:nowrap;`, { text: "Layer order" });
    label.title = "Front / behind keys for Mask Placement (z_keys_json output). A key holds until the object's next key.";
    const objField = el("input", `width:52px;height:28px;border-radius:7px;border:1px solid ${C.border};background:${C.bg};
        color:${C.text};text-align:center;font-size:12px;font-variant-numeric:tabular-nums;`,
        { type: "number", min: 0, value: obj, title: "Object number (the object_masks order of Mask Placement)" });
    objField.setAttribute("aria-label", "Object number");
    const mk = (text, title, act) => {
        const b = el("button", opts.btnCss({ }), { html: text, title, type: "button" });
        b.dataset.zlaneAction = act;
        return b;
    };
    const relBtns = RELATIONS.map(([r, t]) => mk(t, `Key at this frame: ${t.toLowerCase()} (object ${obj})`, r));
    const btnDel = mk("Remove key", "Remove this object's key at this frame", "remove");
    const btnUndo = mk("Undo", "Undo the last Layer order change", "undo");
    const btnRedo = mk("Redo", "Redo", "redo");
    const canvas = el("canvas", "flex:1;height:30px;min-width:120px;border-radius:6px;display:block;cursor:pointer;");
    canvas.setAttribute("aria-label", "Layer order lane");
    const msg = el("span", `font-size:11.5px;color:${parsed.error ? C.danger : C.sub};white-space:nowrap;`,
        { text: parsed.error ? `Saved lane unreadable (${parsed.error}) - re-key it` : "" });
    root.append(label, objField, ...relBtns, btnDel, btnUndo, btnRedo, canvas, msg);
    parent.appendChild(root);

    function commit(next) {
        const before = serializeLane(lane), after = serializeLane(next);
        if (before === after) return;
        undo.push(before); redo.length = 0;
        lane = next;
        opts.write(after);
        sync();
    }
    function restore(text) { lane = parseLane(text).lane; opts.write(serializeLane(lane)); sync(); }
    const api = {
        root,
        lane: () => lane,
        object: () => obj,
        set(rel) { commit(setKey(lane, opts.getFrame(), obj, rel)); },
        remove() { commit(removeKey(lane, opts.getFrame(), obj)); },
        undo() { if (!undo.length) return; redo.push(serializeLane(lane)); restore(undo.pop()); },
        redo() { if (!redo.length) return; undo.push(serializeLane(lane)); restore(redo.pop()); },
        draw,
        refresh: () => sync(),
        destroy() { while (disposers.length) disposers.pop()(); root.remove(); },
    };
    function sync() {
        const f = opts.getFrame();
        const cur = lane.get(f)?.get(obj) ?? null;
        for (const b of relBtns) {
            const onNow = b.dataset.zlaneAction === cur;
            b.dataset.on = onNow ? "1" : "";
            b.style.background = onNow ? C.raised : C.panel;
            b.style.borderColor = onNow ? C.accent2 : C.border;
            b.setAttribute("aria-pressed", onNow ? "true" : "false");
        }
        btnDel.disabled = !cur;
        btnUndo.disabled = !undo.length;
        btnRedo.disabled = !redo.length;
        if (!parsed.error || undo.length) {
            const r = relationAt(lane, obj, f);
            msg.style.color = C.sub;
            msg.textContent = r ? `obj ${obj}: ${RELATIONS.find(([x]) => x === r)[1].toLowerCase()}` : `obj ${obj}: no key`;
        }
        draw();
    }
    function relColour(rel) { return rel === "placement" ? C.accent2 : rel === "object" ? C.warn : C.faint; }
    function draw() {
        const r = canvas.getBoundingClientRect?.() || { width: 300, height: 30 };
        const dpr = Math.max(1, globalThis.devicePixelRatio || 1);
        const W = Math.max(1, Math.round(r.width * dpr)), H = Math.max(1, Math.round(r.height * dpr));
        if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
        const ctx = canvas.getContext?.("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        const w = r.width, h = r.height, pad = 14, n = Math.max(1, opts.getCount());
        ctx.fillStyle = C.bg3; ctx.fillRect(0, 0, w, h);
        const cell = (w - 2 * pad) / n;
        const objs = objectsIn(lane);
        if (!objs.includes(obj)) objs.push(obj);
        objs.sort((p, q) => +p - +q);
        const rowH = Math.max(4, (h - 4) / objs.length);
        objs.forEach((o, i) => {
            const y = 2 + i * rowH;
            if (o === obj) { ctx.fillStyle = C.panel; ctx.fillRect(0, y, w, rowH); }
            for (const sg of segments(lane, o, n)) {
                ctx.globalAlpha = o === obj ? 0.66 : 0.33;      // alpha, not a hex suffix: tokens may resolve to rgb()
                ctx.fillStyle = relColour(sg.rel);
                ctx.fillRect(pad + sg.start * cell, y + 1, Math.max(1, (sg.end - sg.start + 1) * cell), Math.max(2, rowH - 2));
                ctx.globalAlpha = 1;
                ctx.fillRect(pad + sg.start * cell, y, 2, rowH);
            }
        });
        const f = opts.getFrame();
        ctx.fillStyle = C.text;
        ctx.fillRect(Math.round(pad + (f + 0.5) * cell), 0, 1, h);
    }

    for (const b of relBtns) on(b, "click", () => api.set(b.dataset.zlaneAction));
    on(btnDel, "click", () => api.remove());
    on(btnUndo, "click", () => api.undo());
    on(btnRedo, "click", () => api.redo());
    on(objField, "change", () => {
        obj = String(Math.max(0, Number.parseInt(objField.value, 10) || 0));
        objField.value = obj;
        for (const b of relBtns) b.title = `Key at this frame: ${RELATIONS.find(([x]) => x === b.dataset.zlaneAction)[1].toLowerCase()} (object ${obj})`;
        sync();
    });
    // keys typed into the lane stay in the lane (the editor's and ComfyUI's shortcuts never see them)
    const keyStop = (e) => { if (e.key !== "Escape") e.stopPropagation(); };
    on(root, "keydown", keyStop);
    on(root, "keyup", keyStop);
    on(canvas, "pointerdown", (e) => {
        const r = canvas.getBoundingClientRect(), pad = 14, n = Math.max(1, opts.getCount());
        const t = (e.clientX - r.left - pad) / Math.max(1, r.width - 2 * pad);
        opts.onSeek?.(Math.max(0, Math.min(n - 1, Math.floor(t * n))));
        const objs = objectsIn(lane); if (!objs.includes(obj)) objs.push(obj); objs.sort((p, q) => +p - +q);
        const row = Math.floor(((e.clientY - r.top - 2) / Math.max(1, r.height - 4)) * objs.length);
        if (objs[row] != null && objs[row] !== obj) { obj = objs[row]; objField.value = obj; }
        sync();
    });
    sync();
    return api;
}
