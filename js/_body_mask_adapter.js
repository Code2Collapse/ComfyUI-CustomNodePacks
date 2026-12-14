/**
 * _body_mask_adapter.js - the Mask tab's server calls (L9.519 S1). No DOM, no ComfyUI imports: the window hands in
 * the transport, so node's test runner can drive this file with fakes (tests: body_mask_adapter.test.mjs).
 *
 * Contract (nodes/_body_auto.py docstring, nodes/_body_models.py):
 *   find / click / track   a job of the node's prompt: edit_json {"probe":1, "do":..., "key": K, ...}; the answer comes
 *                          back as the node's ui "body_job". K is the clip store key of a "plate" job, made on the
 *                          first job that needs it (never when the window opens) and made again once on clip_gone.
 *   GET  /c2c/body_resize/models, POST /c2c/body_resize/models/get {id}
 *   GET  /c2c/models/downloads (progress), POST /c2c/models/downloads/{job}/cancel
 *   POST /c2c/body_resize/masks, GET /c2c/body_resize/mask?key&masks&frame (picture URL)
 * SAM 3.1 is never downloaded by the window (owner rule): its row says "not installed" and Get is refused here.
 *
 * License: Apache-2.0
 */

export const NEVER_GET = new Set(["sam3.1"]);
const SAM31_NOTE = "Not installed. The window does not download SAM 3.1; RT-DETR finds people and common animals.";

/**
 * deps = {
 *   fetchApi(path, init) -> Promise<Response>        ComfyUI api.fetchApi (adds /api)
 *   apiURL(path) -> string                           ComfyUI api.apiURL, for <img src>
 *   runJob(body, { onProgress(done, total) }) -> Promise<answer>   queues the node with edit_json = body
 *   interrupt() -> Promise                           stops the running job (ComfyUI Cancel)
 *   keyStore?: { get() -> string|null, set(k) }      optional: keeps the clip key past Close, so a reopened window
 *                                                    shows the stored track again (the store keeps it on disk)
 * }
 */
export function createMaskAdapter(deps) {
    const { fetchApi, apiURL, runJob, interrupt, keyStore } = deps;
    let key = null;            // clip store key from the last "plate" job
    function setKey(k) {
        key = k || null;
        try { keyStore?.set(key); } catch (_) { /* a broken store never blocks a job */ }
    }
    function restoreKey() {
        if (!key && keyStore) {
            try { key = keyStore.get() || null; } catch (_) { key = null; }
        }
        return key;
    }
    let plating = null;        // shared promise while a plate job runs

    async function json(path, init) {
        let res;
        try { res = await fetchApi(path, init); } catch (e) {
            return { ok: false, code: "failed", error: `The server did not answer: ${String(e?.message || e)}` };
        }
        let d = null;
        try { d = await res.json(); } catch (_) { /* below */ }
        if (d && typeof d === "object") return d;
        return { ok: false, code: "failed", error: `The server answered ${res.status} without data. Restart ComfyUI after updating the pack.` };
    }
    const post = (path, body) => json(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

    async function plate(onProgress) {
        if (!plating) {
            plating = (async () => {
                const ans = await runJob({ probe: 1, do: "plate", t: Date.now() }, { onProgress });
                if (ans?.ok && ans.key) setKey(ans.key);
                return ans;
            })().finally(() => { plating = null; });
        }
        return plating;
    }

    /** A job that needs the clip key: plate first when there is none, plate again once when the store lost it. */
    async function keyed(body, onProgress) {
        for (let attempt = 0; attempt < 2; attempt++) {
            if (!restoreKey()) {
                const p = await plate(onProgress);
                if (!p?.ok) return p || { ok: false, code: "failed", error: "The video could not be read." };
            }
            const ans = await runJob({ probe: 1, ...body, key, t: Date.now() }, { onProgress });
            if (ans?.ok === false && ans.code === "clip_gone" && attempt === 0) { setKey(null); continue; }
            return ans;
        }
        return { ok: false, code: "clip_gone", error: "The stored video is gone. Press the button again." };
    }

    return {
        get key() { return restoreKey(); },
        set key(k) { setKey(k); },

        async listModels() {
            const d = await json("/c2c/body_resize/models");
            if (!Array.isArray(d?.models)) throw (d?.ok === false ? d : { ok: false, code: "failed", error: "The model list did not load." });
            const models = d.models.map((m) => (NEVER_GET.has(m.id) && !m.installed
                ? { ...m, can_download: false, never_get: true, note: SAM31_NOTE }
                : m));
            return { models, never_download: !!d.never_download };
        },

        async getModel(id) {
            if (NEVER_GET.has(id)) {
                return { ok: false, code: "never_download", error: "SAM 3.1 is not downloaded from this window. RT-DETR is the finder here." };
            }
            return post("/c2c/body_resize/models/get", { id });
        },

        async downloadProgress(job) {
            const d = await json("/c2c/models/downloads");
            const j = (d?.jobs || []).find((x) => x && x.id === job);
            if (!j) return { status: "done", progress: 1 };      // finished jobs may be cleared from the list
            return { status: j.status, progress: j.progress, done: j.done, total: j.total, error: j.error || "" };
        },

        async cancelDownload(job) {
            return post(`/c2c/models/downloads/${encodeURIComponent(job)}/cancel`, {});
        },

        find({ words = "", finder = "auto" } = {}) {
            return keyed({ do: "find", words, finder });
        },

        click({ object, frame, model = "auto" } = {}) {
            return keyed({ do: "click", object, frame: frame | 0, model });
        },

        async track({ objects, model = "auto", onProgress } = {}) {
            return keyed({ do: "track", objects, model }, onProgress);
        },

        async cancel() {
            await interrupt();
            return { ok: true };
        },

        async masks({ objects, model = "auto" } = {}) {
            if (!restoreKey()) return { ok: true, masks: {} };   // nothing tracked for this clip yet; no job started
            const d = await post("/c2c/body_resize/masks", { key, objects, model });
            if (d?.ok === false && d.code === "clip_gone") { setKey(null); return { ok: true, masks: {} }; }
            return d;
        },

        maskUrl(mid, frame) {
            if (!restoreKey() || !/^[0-9a-f]{32}$/.test(String(mid || ""))) return "";
            return apiURL(`/c2c/body_resize/mask?key=${encodeURIComponent(key)}&masks=${mid}&frame=${frame | 0}`);
        },
    };
}

/** The first subject the Resize tab should use: the first object that is not ignored and has a mark. */
export function resizeSubject(find) {
    const objs = Array.isArray(find?.objects) ? find.objects : [];
    const o = objs.find((x) => x && x.is !== "ignore" && x.is !== "front" && x.keys && Object.keys(x.keys).length);
    if (!o) return null;
    const { chip: _chip, ...clean } = o;
    return clean;
}
