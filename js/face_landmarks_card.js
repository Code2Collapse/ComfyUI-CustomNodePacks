/**
 * Face Landmarks - the card on the node (L9.506).
 *
 * Shows the node's live state and last result in one calm card: empty, ready, running progress, found (still face crop
 * with the lines H3 Swap Control draws, frames tracked or missing, quality word, mouth opening curve), not found /
 * rejected (with one-click fixes), reused, or model missing, plus the H3 Swap Control confidence-gate warning when
 * needed. Also applies friendly labels and tooltips to the three first-screen widgets (Mask padding, Stabilise, Mask
 * region) without changing widget names, values, order or options.
 * The numbers come from nodes/facepoints_landmarks.py result_card() as ui.c2c_face_card; nothing is computed here.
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
const MOUTH_MIN_PX = 160;
const PROGRESS_MS = 100;
const MODE = "strength_pose_confidence_mode";
const MODE_OLD = "model error (as before)";
const WHOLE = "whole image (already a face crop)";

const WIDGET_LABELS = {
    mask_grow: [
        "Mask padding",
        "Grows the face_mask output by this many pixels. Does not change the pose or the H3 lines.",
    ],
    temporal_smoothing: [
        "Stabilise",
        "Smooths small frame-to-frame jitter of the points. Keep it off for fast talking.",
    ],
    mask_part: [
        "Mask region",
        "Which part of the head the face_mask output covers. H3 Swap Control has its own scope.",
    ],
};

const QUALITY = {
    good: ["Good", "ok", "Points sit well."],
    usable: ["Usable", "warn", "Blur, low light or angle lowers accuracy."],
    weak: ["Weak", "danger", "Points may be off. Check the overlay."],
};

const CSS = `
.c2c-face{display:flex;flex-direction:column;gap:8px;width:100%;box-sizing:border-box;padding:8px;font-size:12px;
  line-height:1.4;color:var(--cu-ink)}
.c2c-face__top{display:flex;gap:10px;align-items:flex-start}
.c2c-face__pic{flex:0 0 128px;width:128px;height:128px;border-radius:6px;object-fit:cover;background:var(--cu-sunken)}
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
.c2c-face__old{display:flex;flex-direction:column;gap:8px}
.c2c-face__old :is(.c2c-face__pic,.c2c-face__sub,.c2c-face__cap,.c2c-face__curve){opacity:.5}
.c2c-face__did{color:var(--cu-ok)}
.c2c-face__gate{display:flex;align-items:center;gap:8px;color:var(--cu-danger)}
.c2c-face__gate>div{flex:1}.c2c-face__gate>button{flex:0 0 auto}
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
const tailId = (id) => (id == null ? "" : String(id).split(":").pop());

function linkedInput(node, name) {
    const s = node.inputs?.find((i) => i.name === name);
    return s != null && s.link != null;
}

function setValue(node, name, value) {
    const w = widget(node, name);
    if (!w) return;
    w.value = value;
    w.callback?.(value);
    node.setDirtyCanvas?.(true, true);
}

function labelWidgets(node) {
    for (const [name, [label, tip]] of Object.entries(WIDGET_LABELS)) {
        const w = widget(node, name);
        if (!w) continue;
        w.label = label;
        w.tooltip = tip;
        if (!w.options) w.options = {};
        w.options.tooltip = tip;
    }
}

// ── the model files (one look per page; looked at again after a run or a download) ──────────────────────────────────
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

/** A fix button changes a control that may sit in Advanced: the card says what it did, until the next run. */
function fix(node, name, value, did) {
    node[ST].did = did;
    setValue(node, name, value);
    render(node);
}

function runningTitle(value, max) {
    return max > 1 && value > 0 ? `Tracking the face... frame ${value} of ${max}` : "Tracking the face...";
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

function foundPart(node, card) {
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
    const missing = card.frames - card.found;
    txt.append(el("div", "c2c-face__title", card.frames === 1 ? "Face found"
        : all ? `Face tracked in all ${card.frames} frames`
            : `Face missing in ${missing} of ${card.frames} frames`));
    if (all) {
        txt.append(el("div", "c2c-face__sub", `Face ${card.face_px} px, mouth ${card.mouth_px} px wide.`
            + (card.mouth_px < MOUTH_MIN_PX ? " Crop closer for sharper lips." : "")));
    } else {
        txt.append(el("div", "c2c-face__sub",
            "Those frames have no points: mask and lines are empty there. They are red in the curve."));
    }
    const [word, tone, why] = QUALITY[card.quality] || QUALITY.weak;
    const q = el("div", "c2c-face__sub");
    q.append("Quality: ", el("span", `c2c-face__word c2c-face__word--${tone}`, word), `. ${why}`);
    q.title = `The model expects an error of about ${card.error_pct} % of the face size (under 6 is good, over 8 is weak).`;
    txt.append(q);
    if (card.faces > 1) txt.append(el("div", "c2c-face__sub", `${card.faces} faces; shown: the first from the left.`));
    const conf = widget(node, "finder_confidence");
    if (!all && !linkedInput(node, "face_mask") && conf && Number(conf.value) > 0.3) {
        const harder = button("Search harder", {
            onClick: () => fix(node, "finder_confidence", 0.3, "Finder confidence is 0.30 now. Press Run."),
        });
        harder.title = "Sets finder_confidence to 0.30. Then run again.";
        const row = el("div", "c2c-face__btns");
        row.append(harder);
        txt.append(row);
    }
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
    if (st.running && st.card?.found) {                       // keep the last result, dimmed: the node does not jump
        const box = el("div", "c2c-face__old");
        box.append(foundPart(node, st.card));
        st.running.titleEl = box.querySelector(".c2c-face__title");
        st.running.titleEl.textContent = runningTitle(st.running.value, st.running.max);
        return box;
    }
    if (st.running) {
        const box = message(runningTitle(st.running.value, st.running.max),
            "Finding face points and mouth movement in every frame.");
        st.running.titleEl = box.firstChild;
        return box;
    }
    const card = st.card;
    if (card?.found) return foundPart(node, card);
    if (card) {
        const small = button("It is already a face crop", { onClick: () => fix(node, "face_finder", WHOLE, "The whole picture is the face now. Press Run.") });
        const low = button("Search harder (0.30)", { onClick: () => fix(node, "finder_confidence", 0.3, "Finder confidence is 0.30 now. Press Run.") });
        small.title = "Sets face_finder to whole image";
        low.title = "Sets finder_confidence to 0.30";
        const span = card.frames === 1 ? "in this picture" : `in ${card.frames} frames`;
        return card.reason === "rejected"
            ? message(`No usable face ${span}`, "Points did not fit a face. Try a sharper crop or lower confidence, "
                + "then run again.", low)
            : message(`No face found ${span}`, "Try a closer crop, or one of these and run again.", small, low);
    }
    if (st.reused) {
        return message("Reused last result", "Nothing changed. Change the input or a setting and run to refresh this card.");
    }
    if (modelMissing === true && widget(node, "allow_download")?.value !== true) {
        return message("Face model not installed", "416 MB download, non-commercial use only (CC BY-NC 4.0).",
            button("Allow the download", { primary: true, onClick: () => { setValue(node, "allow_download", true); render(node); } }));
    }
    if (!linkedInput(node, "image")) {
        return message("Connect a plate or video", "Wire image and press Run to track the face and lips.");
    }
    return message("Ready to track the face", "Press Run to find the face and measure the mouth movement."
        + (modelMissing === true ? " The model downloads first (416 MB)." : ""));
}

/** H3 Swap Control skips points under its gate (0.3), and the default scale puts good faces at 0.2: it draws nothing. */
function gatePart(node) {
    if ((node[ST].card && !node[ST].card.found) || widget(node, MODE)?.value !== MODE_OLD) return null;
    let to = [];
    try { to = node.getOutputNodes?.(0) || []; } catch (_e) { /* not resolvable: say nothing */ }
    const hit = to.find((n) => n?.type === "MiniMaxH3_SwapControl" && Number(widget(n, "confidence_gate")?.value) >= 0.1);
    if (!hit) return null;
    const gate = Number(widget(hit, "confidence_gate").value).toFixed(2);
    const box = el("div", "c2c-face__gate");
    const use = button("Use detector style", { primary: true, onClick: () => fix(node, MODE, "detector style",
        "Detector style is on. Press Run.") });
    use.title = `Sets ${MODE} to detector style. Then run again.`;
    box.append(el("div", "", `H3 Swap Control will draw nothing. Good faces score about 0.20 here, below its ${gate} gate.`), use);
    return box;
}

function render(node) {
    const st = node[ST];
    if (!st) return;
    try {
        if (!st.card && st.rebuilt) st.card = keptCards()[cardKey(node)] ?? null;
        const parts = [topPart(node, st)];
        if (st.did && !st.running) parts.push(el("div", "c2c-face__did", st.did));
        const gate = gatePart(node);
        if (gate) parts.push(gate);
        st.root.replaceChildren(...parts);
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

function stopRunning() {
    for (const n of LIVE) {
        if (!n[ST]?.running) continue;
        n[ST].running = null;
        render(n);
    }
}

function build(node) {
    if (node[ST]) return;
    ensureCss();
    labelWidgets(node);
    const root = el("div", "c2c-face");
    root.addEventListener("wheel", (e) => {                   // classic: the card is not a dead zone for canvas zoom
        if (e.defaultPrevented || vueNodesActive() || typeof app.canvas?.processMouseWheel !== "function") return;
        e.preventDefault();
        e.stopPropagation();
        app.canvas.processMouseWheel(e);
    }, { passive: false });
    const st = { root, card: null, rebuilt: false, reused: false, running: null, did: "", need: 84 };
    node[ST] = st;
    const w = mountPanel(node, "c2c_face_card", root, { minHeight: st.need, margin: MARGIN });
    w.serialize = false;                                      // display only: never in widgets_values
    w.computeSize = (width) => [width, st.need + 2 * MARGIN];
    w.options.getMinHeight = () => st.need + 2 * MARGIN;
    w.onPanelResize = () => { redraw(st); fit(node); };
    if (node.size[0] < MIN_W) node.size[0] = MIN_W;
    LIVE.add(node);
    const removed = node.onRemoved;
    node.onRemoved = function (...a) {
        LIVE.delete(node);
        if (node[ST]) node[ST].running = null;
        return removed?.apply(this, a);
    };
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
        after("onConfigure", function () {
            labelWidgets(this);
            if (this[ST]) this[ST].rebuilt = true;
            render(this);
        });
        after("onAdded", function () { if (this[ST]) LIVE.add(this); });
        after("onConnectionsChange", function () { queueMicrotask(() => render(this)); });
        after("onExecuted", function (output) {
            const card = output?.c2c_face_card?.[0];
            if (!card || !this[ST]) return;
            this[ST].running = null;
            this[ST].reused = false;
            this[ST].did = "";
            this[ST].card = card;
            keepCard(this, card);
            render(this);
            if (modelMissing !== false) askModel();
        });
    },
    setup() {
        api.addEventListener("executing", (e) => {
            const raw = e?.detail && typeof e.detail === "object" ? e.detail.node : e?.detail;
            const id = tailId(raw);
            for (const n of LIVE) {
                const st = n[ST];
                if (!st) continue;
                if (id && id === String(n.id)) {
                    if (!st.running) {
                        st.did = "";
                        st.running = { value: 0, max: 0, titleEl: null, lastAt: 0 };
                        render(n);
                    }
                } else if (st.running) {
                    st.running = null;
                    render(n);
                }
            }
        });
        api.addEventListener("progress", (e) => {
            const d = e?.detail;
            if (!d) return;
            const id = tailId(d.node);
            if (!id) return;
            const value = Number(d.value) || 0;
            const max = Number(d.max) || 0;
            const now = performance.now();
            for (const n of LIVE) {
                const st = n[ST];
                if (!st || String(n.id) !== id) continue;
                if (!st.running) {
                    st.running = { value, max, titleEl: null, lastAt: now };
                    render(n);
                    continue;
                }
                st.running.value = value;
                st.running.max = max;
                if (st.running.titleEl && now - st.running.lastAt >= PROGRESS_MS) {
                    st.running.titleEl.textContent = runningTitle(value, max);
                    st.running.lastAt = now;
                }
            }
        });
        for (const ev of ["execution_error", "execution_interrupted", "execution_success"]) {
            api.addEventListener(ev, stopRunning);
        }
        api.addEventListener("execution_cached", (e) => {
            const ids = new Set((e?.detail?.nodes || []).map((id) => tailId(id)));
            for (const n of LIVE) {
                const st = n[ST];
                if (!st) continue;
                if (st.running && ids.has(String(n.id))) st.running = null;
                if (st.card || !ids.has(String(n.id))) continue;
                st.reused = true;
                render(n);
            }
        });
    },
});
