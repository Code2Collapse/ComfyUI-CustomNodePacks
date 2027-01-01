/**
 * Shared upstream-frame discovery for video-aware mask nodes.
 *
 * Strategy (in priority order):
 *   1. Direct loader on the `image` input → POST /c2c/frames/plan (exact batch).
 *   2. Walk UPSTREAM: multi-frame imgs[] preview batch.
 *   3. Sibling preview scan (VHS_LoadVideo → [PreviewImage, VME]).
 *   4. The loader further up the picture chain → the same exact plan, with a note on what sits in between.
 *   5. Video element uniform sampling (capped by c2c.vme.sampledFrames).
 *   6. Single-frame fallback (imgs[0] or an image file widget).
 *
 * Every step follows links across subgraph borders, both ways (originOf).
 */

import { app } from "../../../scripts/app.js";
import { linkOf } from "../_subgraph_walk.js";
import { reportFailure as __c2cReport } from "../_c2c_report.js";

export const PLAN_LOADER_TYPES = new Set([
    "LoadVideoC2C",
    "LoadVideoPathC2C",
    "LoadImagesPathC2C",
    "VHS_LoadVideo",
    "VHS_LoadVideoPath",
    "VHS_LoadImagesPath",
]);

// wording: UX decision 2026-12-11
const sampleNote = (n) =>
    `Showing ${n} preview frame${n === 1 ? "" : "s"} — frame count or order may differ from what this node receives.`;
const LOADER_NOTE = "Showing the original video frames (same count and order). Your mask will scale to match the " +
    "resized input when you run.";

// Nodes that give one picture out per picture in, in the same order and with the same framing (only size or colour
// changes). Anything else between the loader and the editor gets the "may differ" note.
const SAME_FRAMES_TYPES = new Set([
    "Reroute", "GetVideoComponents", "ImageScaleBy", "ImageScaleToTotalPixels", "ImageScaleToMaxDimension",
    "ImageUpscaleWithModel", "ImageInvert", "ImageBlur", "ImageSharpen", "ImageQuantize", "FilmGrainMEC",
]);

function _keepsFrames(node) {
    const type = _nodeType(node);
    // core Upscale Image: its "center" crop cuts the picture when the shape changes
    if (type === "ImageScale") return _widgetValue(node, "crop") === "disabled";
    return SAME_FRAMES_TYPES.has(type);
}

function _settingInt(id, fallback, min, max) {
    try {
        const v = Number(app.ui?.settings?.getSettingValue?.(id, fallback));
        if (!Number.isFinite(v)) return fallback;
        return Math.max(min, Math.min(max, Math.round(v)));
    } catch {
        return fallback;
    }
}

function _nodeType(node) {
    return node?.comfyClass || node?.type || "";
}

function _widgetValue(node, name) {
    const w = node.widgets?.find((x) => x.name === name);
    return w != null ? w.value : undefined;
}

function _collectLoaderWidgets(node, nodeType) {
    const widgets = {};
    if (nodeType === "LoadImagesPathC2C" || nodeType === "VHS_LoadImagesPath") {
        widgets.directory = _widgetValue(node, "directory");
        widgets.image_load_cap = _widgetValue(node, "image_load_cap") ?? 0;
        widgets.skip_first_images = _widgetValue(node, "skip_first_images") ?? 0;
        widgets.select_every_nth = _widgetValue(node, "select_every_nth") ?? 1;
        return widgets;
    }
    widgets.video = _widgetValue(node, "video");
    widgets.force_rate = _widgetValue(node, "force_rate") ?? 0;
    widgets.skip_first_frames = _widgetValue(node, "skip_first_frames") ?? 0;
    widgets.select_every_nth = _widgetValue(node, "select_every_nth") ?? 1;
    widgets.frame_load_cap = _widgetValue(node, "frame_load_cap") ?? 0;
    widgets.format = _widgetValue(node, "format") ?? "None";
    widgets.custom_width = _widgetValue(node, "custom_width") ?? 0;
    widgets.custom_height = _widgetValue(node, "custom_height") ?? 0;
    // the C2C loaders' extra selection (L2.53); VHS loaders have none of these, so they are sent only when present
    for (const k of ["seconds_cap", "resolution", "divisible_by"]) {
        const v = _widgetValue(node, k);
        if (v != null) widgets[k] = v;
    }
    // L9.89: the unified loader (source mode, server path, frame range, missing frames, EXR layer, reverse) - the
    // frame planner runs the node's own chain with them, so the editor shows the frames the run loads
    if (nodeType === "LoadVideoC2C") {
        for (const k of ["location", "path", "source_mode", "sequence_fps", "frame_range", "reverse",
                         "missing_frames", "edge_policy", "exr_layer", "exr_window", "exr_alpha"]) {
            const v = _widgetValue(node, k);
            if (v != null) widgets[k] = v;
        }
    }
    if (nodeType === "LoadVideoPathC2C" || nodeType === "VHS_LoadVideoPath") {
        const sf = _widgetValue(node, "sequence_fps");
        if (sf != null) widgets.sequence_fps = sf;
    }
    return widgets;
}

const SUBGRAPH_IN = -10;                                     // LiteGraph: links from a subgraph's input panel (a string in fe 1.61)

const _isRoot = (graph) => !graph || graph === (app.rootGraph ?? app.graph) || graph.isRootGraph === true;

/** The last run's output of a node. The frontend keys a node inside a subgraph "<subgraph id>:<node id>"; its bare id
 *  may belong to another node of the main graph. */
export function executedOutput(node) {
    if (node?.id == null) return undefined;
    const key = _isRoot(node.graph) ? String(node.id) : `${node.graph.id}:${node.id}`;
    return app.nodeOutputs?.[key];
}

function _wrapperOf(graph, at = app.rootGraph ?? app.graph, depth = 0) {
    if (!at || depth > 32) return null;
    for (const n of at._nodes || at.nodes || []) {
        if (!n?.subgraph) continue;
        if (n.subgraph === graph) return n;
        const deeper = _wrapperOf(graph, n.subgraph, depth + 1);
        if (deeper) return deeper;
    }
    return null;
}

/** {node, slot} of the real node that feeds `input` of `node`: out of a subgraph through its input panel, and into a
 *  subgraph node to the inner node behind its output. Null when nothing is connected. */
export function originLink(node, input) {
    let graph = node?.graph || app.graph;
    let link = linkOf(graph, input?.link);
    for (let hop = 0; link && hop < 64; hop++) {
        if (Number(link.origin_id) === SUBGRAPH_IN) {
            const wrapper = _wrapperOf(graph);
            const name = graph.inputs?.[link.origin_slot]?.name;
            const outer = wrapper?.inputs?.find((i) => i.name === name) ?? wrapper?.inputs?.[link.origin_slot];
            graph = wrapper?.graph;
            link = linkOf(graph, outer?.link);
            continue;
        }
        const origin = graph.getNodeById?.(link.origin_id) ?? null;
        if (!origin?.subgraph) return origin && { node: origin, slot: link.origin_slot };
        graph = origin.subgraph;
        link = linkOf(graph, graph.outputs?.[link.origin_slot]?.linkIds?.[0]);
    }
    return null;
}

export const originOf = (node, input) => originLink(node, input)?.node ?? null;

const _upstream = (n) => (n?.inputs || []).filter((i) => i.link != null).map((i) => originOf(n, i)).filter(Boolean);

/** Breadth-first walk from `start` towards the sources; `visit` returns a result to stop. */
async function _walkUp(start, maxDepth, visit) {
    const seen = new Set();
    const queue = [[start, 0]];
    while (queue.length) {
        const [n, depth] = queue.shift();
        if (!n || seen.has(n)) continue;
        seen.add(n);
        const hit = await visit(n);
        if (hit) return hit;
        if (depth < maxDepth) for (const up of _upstream(n)) queue.push([up, depth + 1]);
    }
    return null;
}

/** The loader at the top of the picture chain, and whether every node in between keeps frames and framing. */
function _loaderAbove(start) {
    const seen = new Set();
    let n = start, exact = true;
    while (n && !seen.has(n)) {
        seen.add(n);
        if (PLAN_LOADER_TYPES.has(_nodeType(n)) || _nodeType(n) === "LoadVideo") return { loader: n, exact };
        if (n.mode !== 4) exact = exact && _keepsFrames(n);  // 4 = bypassed: the picture passes through
        const pictures = (n.inputs || []).filter((i) => i.link != null && /^(IMAGE|VIDEO|\*)$/.test(String(i.type)));
        if (pictures.length > 1) exact = false;              // two picture inputs: which one gives the frames?
        n = pictures.length ? originOf(n, pictures[0]) : null;
    }
    return null;
}

// Executed preview images of a node. Frontend 1.52.7 keeps them in app.nodeOutputs[id].images and
// fills node.imgs only when the node is DRAWN, so a preview node that is off screen (or not yet
// painted) has no imgs while its images exist (measured 2026-10-05: 32 in nodeOutputs, imgs null).
function _executedUrls(n) {
    if (n?.imgs?.length) return n.imgs.map((im) => im.src);
    const out = executedOutput(n);
    const list = Array.isArray(out?.images) ? out.images : [];
    return list.filter((im) => im && im.filename).map((im) =>
        `/view?filename=${encodeURIComponent(im.filename)}&subfolder=${encodeURIComponent(im.subfolder || "")}` +
        `&type=${encodeURIComponent(im.type || "output")}`);
}

function _withDims(src, n) {
    const im0 = n?.imgs?.[0];
    if (im0?.naturalWidth) {        // else the editor learns them from the first loaded frame
        src.width = im0.naturalWidth;
        src.height = im0.naturalHeight;
    }
    return src;
}

function _ancestorsOf(start, maxDepth = 32) {
    const out = new Set();
    const queue = [[start, 0]];
    while (queue.length) {
        const [n, depth] = queue.shift();
        if (!n || out.has(n)) continue;
        out.add(n);
        if (depth < maxDepth) for (const up of _upstream(n)) queue.push([up, depth + 1]);
    }
    return out;
}

async function _sampleVideoFrames(videoEl, n) {
    const dur = isFinite(videoEl.duration) ? videoEl.duration : 0;
    if (dur <= 0) return [];
    const W = videoEl.videoWidth, H = videoEl.videoHeight;
    if (!W || !H) return [];
    const tmp = document.createElement("canvas");
    tmp.width = W; tmp.height = H;
    const tctx = tmp.getContext("2d");
    const out = [];
    for (let i = 0; i < n; i++) {
        const t = (n === 1) ? 0 : (i / (n - 1)) * dur;
        await new Promise((res) => {
            const onSeek = () => { videoEl.removeEventListener("seeked", onSeek); res(); };
            videoEl.addEventListener("seeked", onSeek);
            try { videoEl.currentTime = t; } catch { res(); }
            setTimeout(() => { videoEl.removeEventListener("seeked", onSeek); res(); }, 2000);
        });
        tctx.drawImage(videoEl, 0, 0, W, H);
        out.push(tmp.toDataURL("image/png"));
    }
    return out;
}

function _sourceFromUrls(urls, kind, sampled, note) {
    const count = urls.length;
    return {
        kind,
        count,
        width: 0,
        height: 0,
        url(i) { return urls[i]; },
        sampled: !!sampled,
        note: note || "",
    };
}

async function _planFromDirectLoader(node, nodeType, maxPx = 384, fmt = "jpeg") {
    let widgets;
    if (nodeType === "LoadVideo") {                          // core's loader: every frame of a file in input/
        widgets = { video: _widgetValue(node, "file") };
        nodeType = "LoadVideoC2C";
    } else widgets = _collectLoaderWidgets(node, nodeType);
    const resp = await fetch("/c2c/frames/plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ node_type: nodeType, widgets }),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
        throw new Error(data.error || `Frame plan failed (${resp.status}).`);
    }
    const token = data.token;
    const count = data.count | 0;
    const width = data.width | 0;
    const height = data.height | 0;
    return {
        kind: "plan",
        count,
        width,
        height,
        url(i) {
            return `/c2c/frames/thumb?token=${encodeURIComponent(token)}&i=${i | 0}&max=${maxPx | 0}&fmt=${fmt}`;
        },
        // small frames for strips and timelines, whatever size the main view asked for
        thumbUrl(i) {
            return `/c2c/frames/thumb?token=${encodeURIComponent(token)}&i=${i | 0}&max=384&fmt=jpeg`;
        },
        sampled: false,
        note: "",
    };
}

/**
 * Discover the frame source feeding `node`'s `image` input (or `opts.input`).
 * @returns {Promise<{kind:string,count:number,width:number,height:number,url:Function,sampled:boolean,note:string}>}
 */
export async function findUpstreamFrameSource(node, opts = {}) {
    if (!node.inputs) {
        return { kind: "none", count: 0, width: 0, height: 0, url: () => "", sampled: false, note: "" };
    }
    // opts.input: the frames input's name (Mask Track's is "video", L7.65 P01); default "image"
    const inName = opts.input || "image";
    const inp = node.inputs.find((i) => i.name === inName && i.link != null);
    if (!inp) {
        return { kind: "none", count: 0, width: 0, height: 0, url: () => "", sampled: false, note: "" };
    }
    const source = originOf(node, inp);
    if (!source) {
        return { kind: "none", count: 0, width: 0, height: 0, url: () => "", sampled: false, note: "" };
    }
    // opts.planMaxPx: long side of the frames the caller draws (0 = the clip's own size). The video mask
    // editor asks for full size; 384 px stretched over a 4K frame was its blurry plate (L9.36).
    const plan = (n) => _planFromDirectLoader(n, _nodeType(n), opts.planMaxPx ?? 384, opts.planFmt ?? "jpeg");
    if (PLAN_LOADER_TYPES.has(_nodeType(source))) {
        try {
            return await plan(source);
        } catch (e) {
            __c2cReport("_frame_finder.plan", e);
        }
    }

    // Pass 1: walk UPSTREAM directly.
    const up = await _walkUp(source, 6, (n) => {
        const executed = _executedUrls(n);
        return executed.length > 1 ? _withDims(_sourceFromUrls(executed, "previews", false, ""), n) : null;
    });
    if (up) return up;

    // Pass 2: sibling-preview scan (VHS_LoadVideo -> [PreviewImage, VME]). A preview qualifies only
    // when it shows an image this node's input derives from: one of its inputs comes STRAIGHT from the
    // source or an ancestor of it, and none passes through this node. Sharing any ancestor is not
    // enough - a preview DOWNSTREAM of this node shows its output (the mask), and an editor that took
    // it as the plate drew on its own last result (measured 2026-10-05, L7.38: the second session of
    // LoadImage -> ImageMaskEditor -> MaskToImage -> PreviewImage edited the white-on-black mask).
    // The graphs that hold the source and this node are both searched (they differ across a subgraph border).
    const myAncestors = _ancestorsOf(source);
    let best = null;
    let bestUrls = [];
    for (const graph of new Set([node.graph || app.graph, source.graph])) {
        for (const n of graph?._nodes || graph?.nodes || []) {
            if (n === node) continue;
            const urls = _executedUrls(n);
            if (!urls.length) continue;
            const feeds = _upstream(n);
            if (!feeds.some((f) => myAncestors.has(f)) || feeds.some((f) => _ancestorsOf(f).has(node))) continue;
            if (!best || urls.length > bestUrls.length) { best = n; bestUrls = urls; }
        }
    }
    if (bestUrls.length) {
        return _withDims(_sourceFromUrls(bestUrls, "previews", false, ""), best);
    }

    // Pass 3: the loader behind a resize / colour node: its own frame plan, and what that means for the mask.
    const above = _loaderAbove(source);
    if (above) {
        try {
            const src = await plan(above.loader);
            if (src.count) {
                src.sampled = !above.exact;
                // core Load Video -> Get Video Components hands the frames on untouched: nothing to note
                const untouched = above.exact && _nodeType(source) === "GetVideoComponents";
                src.note = untouched ? "" : above.exact ? LOADER_NOTE : sampleNote(src.count);
                return src;
            }
        } catch (e) {
            __c2cReport("_frame_finder.plan", e);
        }
    }

    // Pass 4: sample a video element upstream.
    const maxVideoFrames = opts.maxVideoFrames ??
        _settingInt("c2c.vme.sampledFrames", 32, 2, 2000);
    const sampled = await _walkUp(source, 6, async (n) => {
        const vid = n.videoEl || n.videoContainer?.querySelector?.("video") || null;
        if (!vid || vid.readyState < 2) return null;
        try {
            const frames = await _sampleVideoFrames(vid, maxVideoFrames);
            if (!frames.length) return null;
            const src = _sourceFromUrls(frames, "sampled", true, sampleNote(frames.length));
            src.width = vid.videoWidth || 0;
            src.height = vid.videoHeight || 0;
            return src;
        } catch (e) { __c2cReport("_frame_finder", e); return null; }
    });
    if (sampled) return sampled;

    // Pass 5: single-frame fallback.
    const single = await _walkUp(source, 6, (n) => {
        const executed = _executedUrls(n);
        if (executed.length === 1) {
            return _withDims(_sourceFromUrls(executed, "single", false, ""), n);
        }
        // a picture file only: a .mp4 opened as an image was "could not load its frames: [object Event]"
        const w = n.widgets?.find((w) => (w.name === "image" || w.name === "video")
            && typeof w.value === "string" && /\.(png|jpe?g|webp|gif|bmp|avif)( \[\w+\])?$/i.test(w.value));
        if (!w) return null;
        const parts = w.value.split("/");
        const sub = parts.length > 1 ? parts.slice(0, -1).join("/") : "";
        const fn = parts[parts.length - 1];
        const url = `/view?filename=${encodeURIComponent(fn)}&subfolder=${encodeURIComponent(sub)}&type=input`;
        return _sourceFromUrls([url], "single", false, "");
    });
    return single || { kind: "none", count: 0, width: 0, height: 0, url: () => "", sampled: false, note: "" };
}

/**
 * Returns frame URL strings for the IMAGE feeding the node.
 * Async because video sampling / frame planning is async.
 */
export async function findUpstreamFramesAsync(node, opts = {}) {
    const src = await findUpstreamFrameSource(node, opts);
    if (!src.count) return [];
    return Array.from({ length: src.count }, (_, i) => src.url(i));
}
