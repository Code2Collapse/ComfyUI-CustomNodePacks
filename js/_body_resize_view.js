/**
 * _body_resize_view.js - Body Resize window plumbing (L9.513): preview frames, WebGL picture, Get frames, tracking.
 * No layout and no styling here: that is js/body_resize_window.js.
 *
 * License: Apache-2.0
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { buildRunNodePrompt, subgraphPrefixes } from "./_c2c_run_node_core.js";
import { MOVED, VALID, gridShape } from "./_body_resize_core.js";

const NODE_TYPE = "FootAnchoredPoseAndMaskScaleMEC";

// ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────────
const CACHE_FRAMES = 48;

/** The preview files of one Get frames run. */
export class BodyClip {
    static async load(entry) {
        const url = (name) => api.apiURL(`/view?filename=${name}&type=temp&subfolder=${encodeURIComponent(entry.subfolder)}`);
        const r = await fetch(url("meta.json"), { cache: "no-store" });
        if (!r.ok) throw new Error("The preview frames are gone (ComfyUI was restarted). Press Get frames.");
        return new BodyClip(await r.json(), url);
    }

    constructor(meta, url) { this.meta = meta; this.url = url; this.cache = new Map(); }

    /** {plate, clean, masks} ImageBitmaps of frame f (plate / clean null without an image). Shared promise, LRU. */
    frame(f) {
        const hit = this.cache.get(f);
        if (hit) { this.cache.delete(f); this.cache.set(f, hit); return hit; }
        const n = String(f).padStart(5, "0"), m = this.meta;
        const get = async (name) => {
            const r = await fetch(this.url(name));
            if (!r.ok) throw new Error(`Preview frame ${f} could not be read. Press Get frames.`);
            return createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        };
        const p = Promise.all([m.has_image ? get(`p${n}.jpg`) : null, m.has_image && m.has_mask ? get(`b${n}.jpg`) : null, get(`m${n}.png`)])
            .then(([plate, clean, masks]) => ({ plate, clean, masks }));
        p.catch(() => this.cache.delete(f));
        this.cache.set(f, p);
        while (this.cache.size > CACHE_FRAMES) {
            const [k, old] = this.cache.entries().next().value;
            this.cache.delete(k);
            old.then((o) => { for (const b of Object.values(o)) b?.close?.(); }).catch(() => {});
        }
        return p;
    }

    /** inside(x, y) for frame f in frame pixels: is this the body? (for measuring line widths) */
    async inside(f) {
        const { masks } = await this.frame(f), c = new OffscreenCanvas(masks.width, masks.height);
        const g = c.getContext("2d", { willReadFrequently: true });
        g.drawImage(masks, 0, 0);
        const d = g.getImageData(0, 0, c.width, c.height).data, k = c.width / this.meta.w;
        return (x, y) => {
            const i = Math.floor(x * k), j = Math.floor(y * k);
            return i >= 0 && j >= 0 && i < c.width && j < c.height && d[4 * (j * c.width + i)] > 127;
        };
    }

    destroy() {
        for (const p of this.cache.values()) p.then((o) => { for (const b of Object.values(o)) b?.close?.(); }).catch(() => {});
        this.cache.clear();
    }
}

// ── Get frames: run only what feeds this node, with the preview flag, without touching the graph ────────────────
const store = new WeakMap();        // node -> entry
export const entryOf = (node) => store.get(node) || null;

/** Runs the nodes before this one and resolves with the preview entry. onProgress(text) is optional. */
export async function getFrames(node, { onProgress, timeoutMs = 3_600_000, subject = null, model = "auto" } = {}) {
    const graph = node.graph || app.canvas?.graph || app.graph;
    const ids = subgraphPrefixes(app.graph, graph).map((p) => `${p}${node.id}`);
    const { output, workflow } = await app.graphToPrompt();
    const id = ids.find((x) => output[x]);
    if (!id) throw new Error("This node is bypassed or muted, so it cannot run. Switch it on (Ctrl+B) and try again.");
    const inputs = output[id].inputs;
    const own = !!subject && Array.isArray(inputs.image);      // L9.519: the subject of the Mask tab stands in for target_mask
    // video only and no subject yet: the plate alone, so the Mask tab has a picture to click on (L9.519)
    const plateOnly = !own && Array.isArray(inputs.image) && !Array.isArray(inputs.target_mask) && !Array.isArray(inputs.pose_keypoint);
    if (!own && !plateOnly && !Array.isArray(inputs.target_mask) && !Array.isArray(inputs.pose_keypoint)) throw new Error("Connect target_mask (or pose_keypoint for a person) first, or find the subject in the Mask tab.");
    const prompt = JSON.parse(JSON.stringify(output));
    prompt[id].inputs.edit_json = JSON.stringify(own ? { probe: 1, subject, model, t: Date.now() } : plateOnly ? { probe: 1, plate_only: 1, t: Date.now() } : { probe: 1, t: Date.now() });
    const built = buildRunNodePrompt(prompt, [id], { outputTypes: (node.outputs || []).map((o) => o?.type), isOutputNode: false });
    if (built.error) throw new Error("This node could not be queued. Check that it is not bypassed.");

    let promptId = null, entry = null;
    const off = [];
    const done = new Promise((resolve, reject) => {
        const on = (type, fn) => { api.addEventListener(type, fn); off.push(() => api.removeEventListener(type, fn)); };
        const mine = (d) => !promptId || !d?.prompt_id || d.prompt_id === promptId;
        on("executed", (e) => {
            const d = e.detail;
            if (String(d?.node) === id && mine(d) && d.output?.body_resize?.[0]) entry = d.output.body_resize[0];
        });
        on("executing", (e) => {
            const at = typeof e.detail === "string" ? e.detail : e.detail?.node;
            if (at) onProgress?.(at === id ? "Reading the body" : `Running ${output[at]?._meta?.title || output[at]?.class_type || "the nodes before this one"}`);
        });
        on("execution_success", (e) => {
            if (!mine(e.detail) || !promptId) return;
            if (entry) resolve(entry); else reject(new Error("The run finished but sent no preview frames. Reload the page and try again."));
        });
        on("execution_error", (e) => {
            if (!mine(e.detail)) return;
            const d = e.detail || {};
            reject(new Error(`${d.node_type && d.node_type !== NODE_TYPE ? `${d.node_type}: ` : ""}${String(d.exception_message || "the run failed").trim()}`));
        });
        on("execution_interrupted", (e) => { if (mine(e.detail)) reject(new Error("Stopped.")); });
        setTimeout(() => reject(new Error("No answer from the run.")), timeoutMs);
    });
    done.catch(() => {});
    try {
        const res = await api.queuePrompt(0, { output: built.prompt, workflow }, { partialExecutionTargets: built.targets });
        promptId = res?.prompt_id ?? null;
        entry = await done;
    } catch (e) {
        throw new Error(String(e?.message || e).slice(0, 400));
    } finally {
        for (const f of off) f();
    }
    store.set(node, entry);
    return entry;
}

/**
 * One job of the Mask tab (L9.519): queue only this node with edit_json = body and resolve with its "body_job" answer.
 * "plate" keeps the links (it needs the image); the other jobs leave them out, so nothing upstream runs.
 * onProgress(done, total) follows ComfyUI's progress bar of this prompt. Cancel resolves {ok:false, code:"stopped"}.
 */
const bodyJobs = new Map();   // prompt id -> resolve, for the Mask tab's own jobs (Cancel stops only these)

export async function runBodyJob(node, body, { onProgress, timeoutMs = 3_600_000 } = {}) {
    const graph = node.graph || app.canvas?.graph || app.graph;
    const ids = subgraphPrefixes(app.graph, graph).map((p) => `${p}${node.id}`);
    const { output, workflow } = await app.graphToPrompt();
    const id = ids.find((x) => output[x]);
    if (!id) return { ok: false, code: "bad_request", error: "This node is bypassed or muted, so it cannot run. Switch it on (Ctrl+B) and try again." };
    if (body.do === "plate" && !Array.isArray(output[id].inputs.image)) {
        return { ok: false, code: "bad_request", error: "Connect image to the body node: the Mask tab needs the video." };
    }
    const prompt = JSON.parse(JSON.stringify(output));
    if (body.do !== "plate") {
        for (const [k, v] of Object.entries(prompt[id].inputs)) if (Array.isArray(v)) delete prompt[id].inputs[k];
    }
    prompt[id].inputs.edit_json = JSON.stringify(body);
    const isOutputNode = Boolean(node?.constructor?.nodeData?.output_node);
    const built = buildRunNodePrompt(prompt, [id], { outputTypes: (node.outputs || []).map((o) => o?.type), isOutputNode });
    if (built.error) return { ok: false, code: "bad_request", error: "This node could not be queued. Check that it is not bypassed." };

    let promptId = null, answer = null, stopNow = null;
    const off = [], early = [];
    const done = new Promise((resolve) => {
        stopNow = () => resolve({ ok: false, code: "stopped", error: "Stopped. The frames finished until now are kept." });
        // a fast job (a stored answer) can finish before queuePrompt returns its id: keep those events and replay them
        const on = (type, fn) => {
            const h = (e) => { if (!promptId) early.push(() => fn(e)); else fn(e); };
            api.addEventListener(type, h); off.push(() => api.removeEventListener(type, h));
        };
        const mine = (d) => !!promptId && d?.prompt_id === promptId;
        on("executed", (e) => {
            const d = e.detail;
            const raw = d?.output?.body_job?.[0];
            if (String(d?.node) === id && mine(d) && raw) { try { answer = JSON.parse(raw); } catch (_) { answer = null; } }
        });
        on("progress", (e) => { const d = e.detail; if (mine(d) && String(d?.node) === id) onProgress?.(Number(d.value) || 0, Number(d.max) || 0); });
        on("execution_success", (e) => {
            if (!mine(e.detail)) return;
            resolve(answer || { ok: false, code: "failed", error: "The job finished without an answer. Reload the page after updating the pack." });
        });
        on("execution_cached", (e) => { if (mine(e.detail) && (e.detail?.nodes || []).map(String).includes(id)) resolve({ ok: false, code: "failed", error: "ComfyUI reused an old answer. Press again." }); });
        on("execution_error", (e) => {
            if (!mine(e.detail)) return;
            resolve({ ok: false, code: "failed", error: String(e.detail?.exception_message || "the run failed").trim().slice(0, 400) });
        });
        on("execution_interrupted", (e) => { if (mine(e.detail)) resolve({ ok: false, code: "stopped", error: "Stopped. The frames finished until now are kept." }); });
        setTimeout(() => resolve({ ok: false, code: "failed", error: "No answer from the run." }), timeoutMs);
    });
    try {
        const res = await api.queuePrompt(0, { output: built.prompt, workflow }, { partialExecutionTargets: built.targets });
        promptId = res?.prompt_id ?? null;
        if (!promptId) return { ok: false, code: "failed", error: "ComfyUI did not queue the job." };
        bodyJobs.set(promptId, stopNow);
        for (const f of early.splice(0)) f();
        return await done;
    } catch (e) {
        return { ok: false, code: "failed", error: String(e?.message || e).slice(0, 400) };
    } finally {
        for (const f of off) f();
        if (promptId) {
            bodyJobs.delete(promptId);
            api.fetchApi("/history", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ delete: [promptId] }),
            }).catch(() => {});
        }
    }
}

/** The Mask tab's Cancel: stop only its own jobs (a waiting one leaves the queue, a running one is interrupted by id),
 *  never another prompt that happens to run. */
export async function interruptRun() {
    const jobs = [...bodyJobs.entries()];
    if (!jobs.length) return;
    const ids = jobs.map(([id]) => id);
    const post = (path, body) => api.fetchApi(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    await post("/queue", { delete: ids }).catch(() => {});
    for (const id of ids) await post("/interrupt", { prompt_id: id }).catch(() => {});
    for (const [, stop] of jobs) stop();
}

/** Follow a drawn line through the plate: {pts: {frame: [[x,y]...]}, lost: frame|null}. Frame pixels. */
export async function trackLine(clip, { pts, frame, to, r }) {
    const res = await api.fetchApi("/c2c/body_resize/track", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ key: clip.meta.key, pts, frame, to, r }),
    });
    let d = null;
    try { d = await res.json(); } catch (_) { /* below */ }
    if (!d?.ok) throw new Error(d?.error || "Tracking did not answer. Restart ComfyUI after updating the pack.");
    return d;
}

// ── picture ─────────────────────────────────────────────────────────────────────────────────────────────────────
const VS = `#version 300 es
in vec2 pos; in vec3 off; uniform vec4 view; uniform vec2 canvas; out vec2 y; out vec2 d; out float miss;
void main(){ y = pos; d = off.xy; miss = off.z; vec2 p = (pos * view.xy + view.zw) / canvas * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;
const FS = `#version 300 es
precision highp float;
in vec2 y; in vec2 d; in float miss; out vec4 o;
uniform sampler2D plate, clean, masks, pcut, pres; uniform vec2 size; uniform float grow, px; uniform int mode, hasImage, hasClean;
uniform vec3 edge, hole, paper; uniform float outline, holeTint;
bool inside(vec2 p){ return all(greaterThanEqual(p, vec2(0.0))) && all(lessThanEqual(p, vec2(1.0))); }
float body(vec2 p){ if(!inside(p)) return 0.0; vec4 c = texture(pcut, p); return clamp(texture(masks, p).r * (1.0 - c.a) + c.r, 0.0, 1.0); }
float fat(vec2 p){ float m = body(p); for(int i=0;i<12;i++){ float a = float(i) * 0.5235988; m = max(m, body(p + vec2(cos(a), sin(a)) * grow / size)); } return m; }
float alphaAt(vec2 p){ float A = body(p + d) * (1.0 - smoothstep(${VALID[0].toFixed(3)}, ${VALID[1].toFixed(3)}, miss)); vec4 r = texture(pres, p); return clamp(A * (1.0 - r.a) + r.r, 0.0, 1.0); }
// a soft line where the mask crosses one half; l = how fast it changes per screen pixel
float line(float v, float l){ return (1.0 - smoothstep(px * 0.5 - 0.5, px * 0.5 + 0.9, abs(v - 0.5) / max(l, 1e-4))) * smoothstep(0.004, 0.02, l); }
void main(){
  vec3 mk = texture(masks, y).rgb; float M = body(y), O = mk.g;
  vec3 P = hasImage == 1 ? texture(plate, y).rgb : paper;
  if(mode == 2){ vec3 c = hasImage == 1 ? P : mix(paper, vec3(0.85), M); float l = length(vec2(dFdx(M), dFdy(M))); o = vec4(mix(c, edge, outline * line(M, l)), 1.0); return; }
  float A = alphaAt(y), T = texture(pres, y).a, moved = max(smoothstep(${MOVED[0].toFixed(2)}, ${MOVED[1].toFixed(2)}, length(d * size)), T);
  float away = fat(y) * moved, H = away * (1.0 - A) * (1.0 - O), V = A * (1.0 - O);
  if(mode == 1){ o = vec4(mix(vec3(V), hole, H * (1.0 - V)), 1.0); return; }
  vec3 B = hasClean == 1 ? texture(clean, y).rgb : mix(P, paper, 1.0), F = vec3(0.85);
  vec2 at = clamp(y + d, 0.0, 1.0); vec3 ms = texture(masks, at).rgb;
  float cov = smoothstep(0.0, 0.5, min(ms.r, ms.g));        // body hidden by someone in front: "clean" holds stand-in colours there
  if(hasImage == 1) F = mix(texture(plate, at).rgb, texture(clean, at).rgb, hasClean == 1 ? cov : 0.0);
  vec3 c = hasImage == 1 ? mix(P, B, away) : paper;
  c = mix(c, F, A * step(1e-5, moved + (hasImage == 1 ? 0.0 : 1.0)));
  if(hasImage == 1) c = mix(c, P, O);
  float bad = hasClean == 1 ? mk.b : 1.0;
  c = mix(c, hole, max(H * bad, hasClean == 1 ? cov * V * step(1e-5, moved) : 0.0) * holeTint);
  float l = length(vec2(dFdx(V), dFdy(V)));
  if(outline > 0.0) c = mix(c, edge, outline * line(V, l));
  o = vec4(c, 1.0);
}`;

/** Draws one frame: the plate with the resized body, the mask, or the untouched plate. One WebGL2 context. */
export class BodyView {
    constructor(canvas, meta) {
        this.canvas = canvas; this.meta = meta;
        const gl = this.gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true });
        if (!gl) throw new Error("This browser gives no WebGL2 picture. Switch on hardware acceleration in the browser settings.");
        const sh = (type, src) => {
            const s = gl.createShader(type);
            gl.shaderSource(s, src); gl.compileShader(s);
            if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
            return s;
        };
        const p = this.prog = gl.createProgram();
        gl.attachShader(p, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p); gl.useProgram(p);
        this.u = {};
        for (const n of ["view", "canvas", "size", "grow", "px", "mode", "hasImage", "hasClean", "edge", "hole", "paper", "outline", "holeTint"]) this.u[n] = gl.getUniformLocation(p, n);
        ["plate", "clean", "masks", "pcut", "pres"].forEach((n, i) => gl.uniform1i(gl.getUniformLocation(p, n), i));
        const [cols, rows] = gridShape(meta.w, meta.h);
        this.cols = cols; this.rows = rows;
        const pos = new Float32Array((cols + 1) * (rows + 1) * 2), idx = new Uint32Array(cols * rows * 6);
        for (let j = 0, o = 0; j <= rows; j++) for (let i = 0; i <= cols; i++) { pos[o++] = i / cols; pos[o++] = j / rows; }
        for (let j = 0, o = 0; j < rows; j++) for (let i = 0; i < cols; i++) { const a = j * (cols + 1) + i, b = a + cols + 1; idx.set([a, a + 1, b, a + 1, b + 1, b], o); o += 6; }
        this.count = idx.length;
        this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
        const vb = (name, n, data, use) => {
            const b = gl.createBuffer(), l = gl.getAttribLocation(p, name);
            gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, use);
            gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, n, gl.FLOAT, false, 0, 0);
            return b;
        };
        vb("pos", 2, pos, gl.STATIC_DRAW);
        this.off = new Float32Array((cols + 1) * (rows + 1) * 3);
        this.offBuf = vb("off", 3, this.off, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
        this.tex = [0, 1, 2, 3, 4].map((i) => {
            const t = gl.createTexture();
            gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t);
            for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
            return t;
        });
        gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
        this.paint = { cutout: null, result: null };
    }

    _put(i, src, premul = false) {
        const gl = this.gl;
        gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, this.tex[i]);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, premul);
        if (src) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
        else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
    }

    /** Pictures of one frame, from BodyClip.frame(f). */
    setFrame(pics) { this._put(0, pics.plate); this._put(1, pics.clean); this._put(2, pics.masks); }

    /** The map from nodeMap(). */
    setMap(map) {
        const { w, h } = this.meta, gl = this.gl, o = this.off, C = this.cols, R = this.rows;
        for (let j = 0, i = 0; j <= R; j++) for (let x = 0; x <= C; x++, i += 3) { o[i] = map[i] / w - x / C; o[i + 1] = map[i + 1] / h - j / R; o[i + 2] = map[i + 2]; }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.offBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, o);
    }

    /** Strokes from strokesAt(); which = "cutout" | "result". */
    setPaint(which, strokes) {
        const i = which === "cutout" ? 3 : 4;
        if (!strokes?.length) { if (this.paint[which] !== null) { this._put(i, null); this.paint[which] = null; } return; }
        const { pw, ph, w } = this.meta, c = (this["c_" + which] ??= new OffscreenCanvas(pw, ph)), g = c.getContext("2d"), k = pw / w;
        g.globalCompositeOperation = "source-over"; g.clearRect(0, 0, pw, ph); g.lineCap = g.lineJoin = "round";
        for (const s of strokes) {
            g.strokeStyle = g.fillStyle = s.add ? "#fff" : "#000";
            g.lineWidth = 2 * s.r * k;
            g.beginPath();
            if (s.pts.length === 1) { g.arc(s.pts[0][0] * k, s.pts[0][1] * k, s.r * k, 0, 7); g.fill(); continue; }
            s.pts.forEach((p, n) => (n ? g.lineTo(p[0] * k, p[1] * k) : g.moveTo(p[0] * k, p[1] * k)));
            g.stroke();
        }
        this._put(i, c, true);
        this.paint[which] = true;
    }

    /**
     * mode "result" | "mask" | "original"; view {x, y, scale} = canvas px of the frame's corner and canvas px per frame px;
     * outline 0..1, holeTint 0..1, colours = {edge, hole, paper} as [r,g,b] 0..1. Set canvas.width/height before.
     */
    draw({ mode = "result", view, outline = 0, holeTint = 0.75, outlineWidth = 2, colours = {} }) {
        const gl = this.gl, { w, h } = this.meta, u = this.u, W = this.canvas.width, H = this.canvas.height;
        gl.viewport(0, 0, W, H); gl.useProgram(this.prog); gl.bindVertexArray(this.vao);
        const bg = colours.ground || [0.04, 0.04, 0.06];
        gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
        gl.uniform4f(u.view, w * view.scale, h * view.scale, view.x, view.y); gl.uniform2f(u.canvas, W, H);
        gl.uniform2f(u.size, w, h); gl.uniform1f(u.grow, (this.meta.grow * w) / this.meta.pw); gl.uniform1f(u.px, outlineWidth);
        gl.uniform1i(u.mode, mode === "mask" ? 1 : mode === "original" ? 2 : 0);
        gl.uniform1i(u.hasImage, this.meta.has_image ? 1 : 0); gl.uniform1i(u.hasClean, this.meta.has_image && this.meta.has_mask ? 1 : 0);
        gl.uniform3fv(u.edge, colours.edge || [0.5, 0.85, 1]); gl.uniform3fv(u.hole, colours.hole || [0.45, 0.04, 0.08]); gl.uniform3fv(u.paper, colours.paper || [0.13, 0.13, 0.17]);
        gl.uniform1f(u.outline, outline); gl.uniform1f(u.holeTint, holeTint);
        gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
    }

    destroy() { try { this.gl.getExtension("WEBGL_lose_context")?.loseContext(); } catch (_) { /* gone already */ } }
}
