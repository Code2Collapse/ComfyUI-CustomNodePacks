/**
 * Face Landmarks - the card on the node (L9.506).
 *
 * The node used to open on settings. It never said whether it had found the face, how good the points are, or which of
 * its five outputs goes where. This card does, in that order: the result of the last run (the face with the lines H3
 * Swap Control would draw, frames found, quality in words, mouth opening over time), then one line per output.
 * The numbers come from nodes/facepoints_landmarks.py result_card() as ui.c2c_face_card; nothing is computed here.
 *
 * States: model files missing, no picture connected, ready to run, found, no face (with one-click fixes).
 * Display only: never saved, never sent to the server. Both renderers; works inside subgraphs (onExecuted).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { button, mountPanel } from "./c2c_ui/index.js";
import { measureRootContent } from "./c2c_ui/nodes2.js";
import { vueFitNodeHeight, vueNodesActive } from "./_widget_visibility.js";
import { reportFailure } from "./_c2c_report.js";

const NODE = "FacepointsLandmarksC2C";
const ST = "_c2cFaceCard";
const MARGIN = 4;
const MIN_W = 400;
const H3_TOKEN = 32;             // H3 works in blocks of 32 x 32 px
const MODE = "strength_pose_confidence_mode";
const MODE_OLD = "model error (as before)";
const WHOLE = "whole image (already a face crop)";

/** Every output, in slot order: where it goes. */
const OUTPUTS = [
    ["pose_keypoint", "For H3: connect to H3 Swap Control"],
    ["landmark_image", "Dots to look at. Not a control picture for H3"],
    ["overlay", "The picture with the points, to check by eye"],
    ["face_mask", "Where to change the face: any mask input"],
    ["landmarks_json", "All 620 points as text"],
];

const QUALITY = {
    good: ["Good", "ok", "The points sit well."],
    usable: ["Usable", "warn", "Blur, low light or an odd angle makes the points less exact."],
    weak: ["Weak", "danger", "The points may be off. Check the overlay before you use them."],
};

const CSS = `
.c2c-face{display:flex;flex-direction:column;gap:8px;width:100%;box-sizing:border-box;padding:8px;font-size:12px;
  line-height:1.4;color:var(--cu-ink)}
.c2c-face__top{display:flex;gap:10px;align-items:flex-start}
.c2c-face__pic{flex:0 0 112px;width:112px;height:112px;border-radius:6px;object-fit:cover;background:var(--cu-sunken)}
.c2c-face>*{flex:0 0 auto}
.c2c-face__top .c2c-face__txt{flex:1}
.c2c-face__txt{min-width:0;display:flex;flex-direction:column;gap:4px}
.c2c-face__title{font-size:14px;font-weight:600;line-height:1.3}
.c2c-face__sub{color:var(--cu-ink-soft)}
.c2c-face__word{font-weight:600}
.c2c-face__word--ok{color:var(--cu-ok)}.c2c-face__word--warn{color:var(--cu-warn)}
.c2c-face__word--danger{color:var(--cu-danger)}
.c2c-face__btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:2px}
.c2c-face__cap{display:flex;justify-content:space-between;gap:8px;color:var(--cu-ink-soft);font-size:11px}
.c2c-face__curve{display:block;width:100%;height:36px;border-radius:4px;background:var(--cu-sunken)}
.c2c-face__outs{display:grid;grid-template-columns:8px auto 1fr;column-gap:8px;row-gap:3px;align-items:center;
  border-top:1px solid var(--cu-edge);padding-top:8px}
.c2c-face__dot{width:8px;height:8px;border-radius:50%;box-sizing:border-box;border:1px solid var(--cu-ink-dim)}
.c2c-face__dot--on{background:var(--cu-ok);border-color:var(--cu-ok)}
.c2c-face__name{font-family:var(--cu-font-mono);font-size:11px;font-weight:400;line-height:17px;
  white-space:nowrap;color:var(--cu-ink-soft)}
.c2c-face__use{line-height:17px;color:var(--cu-ink-soft);min-width:0}
.c2c-face__use--main{color:var(--cu-ink);font-weight:600}
.c2c-face__gate{display:flex;align-items:center;gap:8px;color:var(--cu-danger)}
.c2c-face__gate>div{flex:1}.c2c-face__gate>button{flex:0 0 auto}
.c2c-face__note{color:var(--cu-ink-soft);font-size:11px}
`;

function ensureCss() {
    if (document.getElementById("c2c-face-card-css")) return;
    const s = document.createElement("style");
    s.id = "c2c-face-card-css";
    s.textContent = CSS;
    document.head.append(s);
}

function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
}

const widget = (node, name) => node.widgets?.find((w) => w.name === name);

function linkedInput(node, name) {
    const s = node.inputs?.find((i) => i.name === name);
    return s != null && s.link != null;
}

function linkedOutput(node, i) {
    try { if (typeof node.isOutputConnected === "function") return !!node.isOutputConnected(i); } catch (_e) { /* below */ }
    return !!node.outputs?.[i]?.links?.length;
}

function setValue(node, name, value) {
    const w = widget(node, name);
    if (!w) return;
    w.value = value;
    w.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

// ── the model files (one look per page; looked at again after a run or a download) ───────────────────────────────────
let modelMissing = null;                         // null = not known yet
let asking = null;
const LIVE = new Set();

function askModel() {
    asking ||= api.fetchApi(`/c2c/node_status?type=${NODE}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((j) => {
            const now = j?.status ? j.status.model_missing === true : null;
            if (now === modelMissing) return;
            modelMissing = now;
            for (const n of LIVE) render(n);
        })
        .catch(() => { /* unknown: say nothing */ })
        .finally(() => { asking = null; });
}

// ── the last result, kept while the tab is open ─────────────────────────────────────────────────────────────────────
// ComfyUI sends nothing for a node it reuses from its cache, and Convert to Subgraph, a workflow tab switch and F5 all
// build the node anew. So a re-built node (onConfigure) takes back the card its id had in this workflow.
const KEPT = "c2c.faceLandmarks.cards";
const KEPT_MAX = 40;

function keptCards() {
    try { return JSON.parse(sessionStorage.getItem(KEPT) || "{}"); } catch (_e) { return {}; }
}

const cardKey = (node) => `${(app.rootGraph ?? app.graph)?.id ?? ""}/${node.id}`;

function keepCard(node, card) {
    try {
        const all = keptCards();
        delete all[cardKey(node)];
        all[cardKey(node)] = card;
        for (const k of Object.keys(all).slice(0, -KEPT_MAX)) delete all[k];
        sessionStorage.setItem(KEPT, JSON.stringify(all));
    } catch (_e) { /* storage full or off: the card simply comes back with the next run */ }
}

// ── drawing ─────────────────────────────────────────────────────────────────────────────────────────────────────────

function drawCurve(canvas, card) {
    const w = Math.max(80, canvas.clientWidth || 320), h = 36;
    const dpr = Math.min(3, (window.devicePixelRatio || 1) * 1.5);
    const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
    if (canvas.width !== bw || canvas.height !== bh) { canvas.width = bw; canvas.height = bh; }
    const ctx = canvas.getContext("2d");
    const css = getComputedStyle(canvas);
    const col = (v, d) => css.getPropertyValue(v).trim() || d;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const ys = card.mouth || [];
    const n = ys.length;
    const top = Math.max(4, card.mouth_max || 0);           // a closed mouth stays a low line, not amplified noise
    const X = (i) => (n > 1 ? 4 + (i / (n - 1)) * (w - 8) : w / 2);
    const Y = (v) => h - 5 - (v / top) * (h - 10);
    ctx.fillStyle = col("--cu-danger", "#ff4d6a");
    ctx.globalAlpha = 0.45;
    const bar = Math.max(2, (w - 8) / Math.max(1, n));
    ys.forEach((v, i) => { if (v == null) ctx.fillRect(X(i) - bar / 2, 0, bar, h); });
    ctx.globalAlpha = 1;
    ctx.strokeStyle = ctx.fillStyle = "#ff4d73";            // the mouth colour of the lines in the picture
    ctx.lineWidth = 1.75;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let pen = false;
    ys.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        if (pen) ctx.lineTo(X(i), Y(v)); else ctx.moveTo(X(i), Y(v));
        pen = true;
    });
    ctx.stroke();
    if (card.shown_frame != null && n > 1) {
        const i = Math.round(card.shown_frame / (card.step || 1));
        if (ys[i] != null) { ctx.beginPath(); ctx.arc(X(i), Y(ys[i]), 3, 0, Math.PI * 2); ctx.fill(); }
    }
}

function message(title, text, ...buttons) {
    const box = el("div", "c2c-face__txt");
    box.append(el("div", "c2c-face__title", title), el("div", "c2c-face__sub", text));
    if (buttons.length) {
        const row = el("div", "c2c-face__btns");
        row.append(...buttons);
        box.append(row);
    }
    return box;
}

function foundPart(card) {
    const frag = document.createDocumentFragment();
    const top = el("div", "c2c-face__top");
    if (card.picture) {
        const img = el("img", "c2c-face__pic");
        img.alt = "The face with the found lines";
        img.title = card.frames > 1 ? `Frame ${card.shown_frame + 1}, where the mouth is widest open` : "";
        img.draggable = false;
        img.addEventListener("error", () => img.remove());   // temp files are gone after a server restart
        img.src = api.apiURL(`/view?filename=${encodeURIComponent(card.picture)}&type=temp`);
        top.append(img);
    }
    const txt = el("div", "c2c-face__txt");
    const all = card.found === card.frames;
    txt.append(el("div", "c2c-face__title", card.frames === 1 ? "Face found"
        : all ? `Face found in all ${card.frames} frames` : `Face found in ${card.found} of ${card.frames} frames`));
    const [word, tone, why] = QUALITY[card.quality] || QUALITY.weak;
    const q = el("div", "c2c-face__sub");
    q.append("Quality: ", el("span", `c2c-face__word c2c-face__word--${tone}`, word), `. ${why}`);
    q.title = `The model expects an error of about ${card.error_pct} % of the face size (under 6 is good, over 8 is weak).`;
    txt.append(q);
    const tokens = card.mouth_px / H3_TOKEN;
    const size = el("div", "c2c-face__sub", `Face ${card.face_px} px, mouth ${card.mouth_px} px wide.`
        + (tokens < 4 ? " Small for H3: crop the face closer for better lips." : ""));
    size.title = `H3 works in blocks of ${H3_TOKEN} px. At this size the mouth is ${tokens.toFixed(1)} blocks wide.`;
    txt.append(size);
    if (card.faces > 1) txt.append(el("div", "c2c-face__sub", `${card.faces} faces; shown: the first from the left.`));
    top.append(txt);
    frag.append(top);
    if (card.frames > 1) {
        const cap = el("div", "c2c-face__cap");
        const moves = card.mouth_max - card.mouth_min >= 1.5;
        cap.append(el("span", "", "Mouth opening"), el("span", "", moves
            ? `opens up to ${Math.round(card.mouth_max)} % of the face` : "hardly moves in this clip"));
        const cv = el("canvas", "c2c-face__curve");
        cv.setAttribute("role", "img");
        cv.setAttribute("aria-label", `Mouth opening per frame, ${card.mouth_min} to ${card.mouth_max} percent of the face`
            + (all ? "" : "; red: frames without a face"));
        cv.title = all ? "One point per frame, left to right" : "Red: frames where no face was found";
        const box = el("div");
        box.append(cap, cv);
        frag.append(box);
    }
    return frag;
}

function topPart(node, st) {
    const card = st.card;
    if (card?.found) return foundPart(card);
    if (card) {
        const small = button("It is already a face crop", { onClick: () => setValue(node, "face_finder", WHOLE) });
        const low = button("Search harder (0.30)", { onClick: () => setValue(node, "finder_confidence", 0.3) });
        small.title = "Sets face_finder to whole image";
        low.title = "Sets finder_confidence to 0.30";
        const still = card.frames === 1 ? "in this picture" : `in any of the ${card.frames} frames`;
        return card.reason === "rejected"
            ? message(`No usable face ${still}`, "Something was found, but the points did not fit a face. Try a sharper or "
                + "brighter picture, or crop closer. Then run again.", low)
            : message(`No face found ${still}`, "The outputs are empty. Pick one, then run again.", small, low);
    }
    if (st.reused) {
        return message("Nothing changed, so ComfyUI reused the last result", "The outputs are fine. Change the picture or a "
            + "setting and run to see the card again.");
    }
    if (modelMissing === true && widget(node, "allow_download")?.value !== true) {
        return message("The face model is not installed yet", "416 MB, for non-commercial use only (CC BY-NC 4.0).",
            button("Allow the download", { primary: true, onClick: () => { setValue(node, "allow_download", true); render(node); } }));
    }
    if (!linkedInput(node, "image")) {
        return message("Connect a picture or a video", "Then run. This card shows the face, how good the points are and how "
            + "the mouth moves.");
    }
    return message("Ready. Run to find the face", modelMissing === true ? "The model is downloaded first (416 MB)."
        : "The face, the quality and the mouth movement will show here.");
}

/** H3 Swap Control skips points under its gate (0.3), and the default scale puts good faces at 0.2: it draws nothing. */
function gatePart(node) {
    if ((node[ST].card && !node[ST].card.found) || widget(node, MODE)?.value !== MODE_OLD) return null;
    let to = [];
    try { to = node.getOutputNodes?.(0) || []; } catch (_e) { /* not resolvable: say nothing */ }
    const hit = to.some((n) => n?.type === "MiniMaxH3_SwapControl" && Number(widget(n, "confidence_gate")?.value) >= 0.1);
    if (!hit) return null;
    const box = el("div", "c2c-face__gate");
    const use = button("Use detector style", { primary: true, onClick: () => { setValue(node, MODE, "detector style"); render(node); } });
    use.title = `Sets ${MODE} to detector style. Then run again.`;
    box.append(el("div", "", "H3 Swap Control will draw nothing: good faces score about 0.2 here, and it skips points under "
        + `${Number(widget(to.find((n) => n?.type === "MiniMaxH3_SwapControl"), "confidence_gate").value).toFixed(2)}.`), use);
    return box;
}

function outputsPart(node) {
    const grid = el("div", "c2c-face__outs");
    OUTPUTS.forEach(([name, use], i) => {
        const on = linkedOutput(node, i);
        const dot = el("span", `c2c-face__dot${on ? " c2c-face__dot--on" : ""}`);
        dot.title = on ? "Connected" : "Not connected";
        grid.append(dot, el("span", "c2c-face__name", name),
            el("span", `c2c-face__use${i === 0 ? " c2c-face__use--main" : ""}`, use));
    });
    return grid;
}

function render(node) {
    const st = node[ST];
    if (!st) return;
    try {
        if (!st.card && st.rebuilt) st.card = keptCards()[cardKey(node)] ?? null;
        st.root.replaceChildren(topPart(node, st), gatePart(node) ?? "", outputsPart(node), el("div", "c2c-face__note",
            "H3 takes only the shape from these lines. Skin folds and texture must come from the filmed picture."));
        redraw(st);
        fit(node);
    } catch (err) { reportFailure("face_landmarks_card", err); }
}

function redraw(st) {
    const cv = st.root.querySelector("canvas");
    if (cv && st.card?.found && cv.isConnected) drawCurve(cv, st.card);
}

/** The node follows the card's measured height, both ways (A28: what is not shown takes no space). */
function fit(node) {
    const st = node[ST];
    if (!st.root.isConnected || st.root.offsetParent === null) return;
    const h = Math.ceil(measureRootContent(st.root));
    if (!h || Math.abs(h - st.need) < 2) return;
    st.need = h;
    if (vueNodesActive()) { vueFitNodeHeight(node); return; }
    node.setSize([node.size[0], node.computeSize()[1]]);
    node.setDirtyCanvas?.(true, true);
}

function build(node) {
    if (node[ST]) return;
    ensureCss();
    const root = el("div", "c2c-face");
    root.addEventListener("wheel", (e) => {                   // classic: the card is not a dead zone for canvas zoom
        if (e.defaultPrevented || vueNodesActive() || typeof app.canvas?.processMouseWheel !== "function") return;
        e.preventDefault();
        e.stopPropagation();
        app.canvas.processMouseWheel(e);
    }, { passive: false });
    const st = { root, card: null, rebuilt: false, reused: false, need: 190 };
    node[ST] = st;
    const w = mountPanel(node, "c2c_face_card", root, { minHeight: st.need, margin: MARGIN });
    w.serialize = false;                                      // display only: never in widgets_values
    w.computeSize = (width) => [width, st.need + 2 * MARGIN];
    w.options.getMinHeight = () => st.need + 2 * MARGIN;
    w.onPanelResize = () => { redraw(st); fit(node); };
    if (node.size[0] < MIN_W) node.size[0] = MIN_W;
    LIVE.add(node);
    const removed = node.onRemoved;
    node.onRemoved = function (...a) { LIVE.delete(node); return removed?.apply(this, a); };
    render(node);
    if (modelMissing !== false) askModel();
}

app.registerExtension({
    name: "C2C.FaceLandmarks.Card",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE) return;
        const proto = nodeType.prototype;
        const after = (key, fn) => {
            const orig = proto[key];
            proto[key] = function (...a) {
                const r = orig?.apply(this, a);
                try { fn.call(this, ...a); } catch (err) { reportFailure("face_landmarks_card", err); }
                return r;
            };
        };
        after("onNodeCreated", function () { build(this); });
        after("onConfigure", function () { if (this[ST]) this[ST].rebuilt = true; render(this); });
        after("onAdded", function () { if (this[ST]) LIVE.add(this); });
        after("onConnectionsChange", function () { queueMicrotask(() => render(this)); });
        after("onExecuted", function (output) {
            const card = output?.c2c_face_card?.[0];
            if (!card || !this[ST]) return;
            this[ST].card = card;
            keepCard(this, card);
            render(this);
            if (modelMissing !== false) askModel();
        });
    },
    setup() {
        api.addEventListener("execution_cached", (e) => {
            const ids = new Set((e?.detail?.nodes || []).map((id) => String(id).split(":").pop()));
            for (const n of LIVE) {
                if (n[ST]?.card || !ids.has(String(n.id))) continue;
                n[ST].reused = true;
                render(n);
            }
        });
    },
});
