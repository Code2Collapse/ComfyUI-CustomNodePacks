let __c2cLazyExtDef = null;
/**
 * c2c_facepoints_inspector.js — Live 620-pt Face Mesh & Speaking Micro-Texture Studio Inspector (L9.529).
 *
 * Wired directly to CONTRACT M (`POST /c2c/facepoints/preview`):
 *   Request:  { image: { filename, subfolder, type } | { png_base64 }, frame: 0,
 *               mode, line_w, micro_strength, micro_scale, include_jaw, include_mouth,
 *               output: "landmark_image"|"overlay" }
 *   Response: 200 image/png + headers X-C2C-Render-Ms, X-C2C-Faces, X-C2C-Width, X-C2C-Height
 *   Errors:   JSON { ok:false, code, error, fix:{ widget, action, label, value } }
 *
 * License: Apache-2.0
 */
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { openEditor, registerWindowEditor, addOpenEditorButton, createWindowViewState } from "../c2c_ui/editor.js";
import { section, selectRow, sliderRow, toggleRow, button } from "../c2c_ui/components.js";

const EXT_NAME = "C2C.FacepointsInspector";
const NODE_TYPE = "FacepointsLandmarksC2C";
const STYLE_ID = "c2c-fp-inspector-v1";

const RENDER_MODES = [
    "620 mesh + speaking micro-textures (all models)",
    "620 dense mesh (jaw + expression + teeth)",
    "speaking micro-textures only (face-masked HED)",
    "openpose_face + dense_jaw_mouth",
    "dots (default)",
];

const MICRO_SCALES = [
    "speaking folds",
    "fine pores + creases",
    "broad expression",
];

// L9.559 Creature / Prosthetic zones & presets (mirrors nodes/facepoints_controls.py)
const CREATURE_PRESETS = [
    "off",
    "simian / ape",
    "pointy ears (elf/monster)",
    "long nose (goblin/witch)",
    "fangs / vampire / ape canines",
    "full monster (ears+nose+brow+fangs)",
    "custom",
];

const CREATURE_ZONES = [
    { key: "simian muzzle (ape mouth)", label: "Simian Muzzle" },
    { key: "canine teeth / fangs", label: "Canine Fangs" },
    { key: "pointy ears (elf / monster)", label: "Pointy Ears" },
    { key: "long nose / snout", label: "Long Nose" },
    { key: "heavy brow ridge", label: "Brow Ridge" },
    { key: "monster jaw / chin", label: "Monster Jaw" },
    { key: "forehead horns (estimated)", label: "Forehead Horns" },
];

function ensureStyles() {
    if (typeof document === "undefined" || document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-fp-stage{display:flex;flex-direction:column;width:100%;height:100%;gap:8px;padding:10px;box-sizing:border-box;min-height:0}
.c2c-fp-view{flex:1 1 auto;min-height:0;display:flex;align-items:center;justify-content:center;
  border-radius:8px;border:1px solid var(--cu-edge,#2e2c61);background:#05060e;overflow:hidden;position:relative}
.c2c-fp-img{max-width:100%;max-height:100%;object-fit:contain;display:block;user-select:none}
.c2c-fp-empty{color:var(--cu-ink-dim,#9c99cc);font:12px/1.45 var(--cu-font-ui,sans-serif);text-align:center;padding:24px;max-width:420px}
.c2c-fp-stats{display:flex;flex-wrap:wrap;gap:8px;padding:6px 10px;border-radius:7px;
  border:1px solid var(--cu-edge,#2e2c61);background:var(--cu-sunken,#0a0b20);
  font:600 11px/1.3 var(--cu-font-mono,monospace);color:var(--cu-ink-soft,#bab7db);font-variant-numeric:tabular-nums}
.c2c-fp-stat{padding:2px 7px;border-radius:5px;background:var(--cu-ground,#07081a);
  border:1px solid color-mix(in srgb,var(--cu-edge,#2e2c61) 70%,transparent)}
.c2c-fp-input{width:100%;padding:5px 7px;border-radius:5px;border:1px solid var(--cu-edge,#2e2c61);
  background:var(--cu-ground,#07081a);color:var(--cu-ink,#eceaf8);font:11.5px var(--cu-font-mono,monospace);box-sizing:border-box}
.c2c-fp-zones{display:flex;flex-wrap:wrap;gap:5px;margin:2px 0 4px}
.c2c-fp-zone{padding:4px 8px;border-radius:6px;border:1px solid var(--cu-edge,#2e2c61);
  background:var(--cu-ground,#07081a);color:var(--cu-ink-soft,#bab7db);cursor:pointer;
  font:600 10.5px/1.2 var(--cu-font-ui,sans-serif);transition:border-color .12s,background .12s,color .12s}
.c2c-fp-zone:hover{color:var(--cu-ink,#eceaf8);border-color:color-mix(in srgb,var(--cu-accent,#f43f5e) 60%,var(--cu-edge,#2e2c61))}
.c2c-fp-zone.is-active{background:color-mix(in srgb,var(--cu-accent,#f43f5e) 26%,#0d0a1a);
  border-color:var(--cu-accent,#f43f5e);color:#f8f5ff;box-shadow:0 0 8px color-mix(in srgb,var(--cu-accent,#f43f5e) 30%,transparent)}
.c2c-fp-lock{font:500 10px/1.35 var(--cu-font-mono,monospace);color:var(--cu-ink-dim,#9c99cc);
  padding:4px 7px;border-radius:5px;background:color-mix(in srgb,var(--cu-sunken,#0a0b20) 85%,#000);
  border:1px solid color-mix(in srgb,var(--cu-edge,#2e2c61) 65%,transparent)}
.c2c-fp-creature-sliders{display:flex;flex-direction:column;gap:8px}
.c2c-fp-creature-sliders[hidden]{display:none}
`;
    document.head.appendChild(s);
}

function captureNodePreviewBase64(node) {
    try {
        const im = Array.isArray(node?.imgs) && node.imgs.length ? node.imgs[0] : null;
        if (!im || !im.naturalWidth || !im.naturalHeight) return null;
        const c = document.createElement("canvas");
        c.width = im.naturalWidth;
        c.height = im.naturalHeight;
        c.getContext("2d").drawImage(im, 0, 0);
        return c.toDataURL("image/png");
    } catch (_e) {
        return null;
    }
}

export function openFacepointsInspector(node) {
    ensureStyles();
    const getW = (name) => (node?.widgets || []).find((w) => w?.name === name);
    const setW = (name, val) => {
        const w = getW(name);
        if (!w || w.value === val) return;
        w.value = val;
        w.callback?.(val);
        node.setDirtyCanvas?.(true, true);
    };

    const viewState = createWindowViewState(node, {
        filename: "",
        imgType: "input",
        output: "overlay",
        mode: String(getW("expression_control_render")?.value || RENDER_MODES[0]),
        line_w: 2,
        micro_strength: Number(getW("expression_micro_texture_strength")?.value ?? 0.75),
        micro_scale: String(getW("expression_micro_texture_scale")?.value || MICRO_SCALES[0]),
        include_jaw: true,
        include_mouth: true,
        creature_preset: String(getW("creature_preset")?.value || "off"),
        creature_intensity: Number(getW("creature_intensity")?.value ?? 1.0),
        creature_ear_length: Number(getW("creature_ear_length")?.value ?? 0.45),
        creature_ear_angle: Number(getW("creature_ear_angle")?.value ?? 25),
        creature_nose_length: Number(getW("creature_nose_length")?.value ?? 0.35),
        creature_muzzle_scale: Number(getW("creature_muzzle_scale")?.value ?? 1.25),
        creature_fang_length: Number(getW("creature_fang_length")?.value ?? 0.40),
        creature_deform_landmarks: Boolean(getW("creature_deform_landmarks")?.value ?? false),
        windowMode: "floating",
    });
    const st = viewState.read();
    // Always sync live widget values for creature + micro-texture controls so node edits reflect immediately
    st.micro_strength = Number(getW("expression_micro_texture_strength")?.value ?? st.micro_strength ?? 0.75);
    const rawScale = String(getW("expression_micro_texture_scale")?.value ?? st.micro_scale ?? MICRO_SCALES[0]);
    st.micro_scale = MICRO_SCALES.includes(rawScale) ? rawScale : MICRO_SCALES[0];
    st.creature_preset = String(getW("creature_preset")?.value ?? st.creature_preset ?? "off");
    st.creature_intensity = Number(getW("creature_intensity")?.value ?? st.creature_intensity ?? 1.0);
    st.creature_ear_length = Number(getW("creature_ear_length")?.value ?? st.creature_ear_length ?? 0.45);
    st.creature_ear_angle = Number(getW("creature_ear_angle")?.value ?? st.creature_ear_angle ?? 25);
    st.creature_nose_length = Number(getW("creature_nose_length")?.value ?? st.creature_nose_length ?? 0.35);
    st.creature_muzzle_scale = Number(getW("creature_muzzle_scale")?.value ?? st.creature_muzzle_scale ?? 1.25);
    st.creature_fang_length = Number(getW("creature_fang_length")?.value ?? st.creature_fang_length ?? 0.40);
    st.creature_deform_landmarks = Boolean(getW("creature_deform_landmarks")?.value ?? st.creature_deform_landmarks ?? false);

    let ed = null;
    let aborter = null;
    let debounceTimer = null;
    let objectUrl = null;
    let cachedBase64 = captureNodePreviewBase64(node);

    const centre = document.createElement("div");
    centre.className = "c2c-fp-stage";

    const view = document.createElement("div");
    view.className = "c2c-fp-view";
    const img = document.createElement("img");
    img.className = "c2c-fp-img";
    img.hidden = true;
    const empty = document.createElement("div");
    empty.className = "c2c-fp-empty";
    empty.textContent = cachedBase64
        ? "Rendering live 620-pt face mesh preview…"
        : "Run the node once (or enter a filename from ComfyUI input/ or output/) to inspect 620-pt expression mesh & speaking micro-textures live.";
    view.append(img, empty);

    const stats = document.createElement("div");
    stats.className = "c2c-fp-stats";
    const facesEl = document.createElement("span"); facesEl.className = "c2c-fp-stat"; facesEl.textContent = "Faces: —";
    const dimEl = document.createElement("span"); dimEl.className = "c2c-fp-stat"; dimEl.textContent = "Size: —";
    const msEl = document.createElement("span"); msEl.className = "c2c-fp-stat"; msEl.textContent = "Render: —";
    stats.append(facesEl, dimEl, msEl);

    centre.append(view, stats);

    const right = document.createElement("div");
    right.style.cssText = "display:flex; flex-direction:column; gap:10px;";

    const fileInput = document.createElement("input");
    fileInput.type = "text";
    fileInput.className = "c2c-fp-input";
    fileInput.placeholder = cachedBase64 ? "(using node preview — or type filename)" : "e.g. portrait.png";
    fileInput.value = st.filename || "";
    fileInput.addEventListener("change", () => {
        st.filename = fileInput.value.trim();
        viewState.write({ filename: st.filename });
        scheduleRender(true);
    });

    const folderRow = selectRow("Folder", {
        options: [
            { value: "input", label: "input/" },
            { value: "output", label: "output/" },
            { value: "temp", label: "temp/" },
        ],
        value: st.imgType || "input",
        onChange: (v) => { st.imgType = v; viewState.write({ imgType: v }); scheduleRender(true); },
    });

    const outRow = selectRow("Preview View", {
        options: [
            { value: "overlay", label: "Overlay on Face" },
            { value: "face_mask", label: "Face Mask (Creature Zones)" },
            { value: "landmark_image", label: "Control Map Only" },
        ],
        value: st.output || "overlay",
        onChange: (v) => { st.output = v; viewState.write({ output: v }); scheduleRender(true); },
    });

    const modeOpts = Array.isArray(getW("expression_control_render")?.options?.values)
        ? getW("expression_control_render").options.values
        : RENDER_MODES;
    const modeRow = selectRow("Render Mode", {
        options: modeOpts.map((v) => ({ value: String(v), label: String(v) })),
        value: st.mode || modeOpts[0],
        onChange: (v) => {
            st.mode = v;
            setW("expression_control_render", v);
            viewState.write({ mode: v });
            ed?.setDirty(true);
            scheduleRender(true);
        },
    });

    const lineRow = sliderRow("Line Width", {
        min: 1, max: 16, step: 1, value: Number(st.line_w ?? 2),
        onChange: (v) => { st.line_w = Math.round(v); viewState.write({ line_w: st.line_w }); scheduleRender(false); },
    });

    const microRow = sliderRow("Micro-Texture", {
        min: 0, max: 2, step: 0.05, value: Number(st.micro_strength ?? 0.75),
        onChange: (v) => {
            st.micro_strength = Number(v);
            setW("expression_micro_texture_strength", st.micro_strength);
            viewState.write({ micro_strength: st.micro_strength });
            ed?.setDirty(true);
            scheduleRender(false);
        },
    });

    const scaleOpts = Array.isArray(getW("expression_micro_texture_scale")?.options?.values)
        ? getW("expression_micro_texture_scale").options.values
        : MICRO_SCALES;
    const scaleRow = selectRow("Texture Scale", {
        options: scaleOpts.map((v) => ({ value: String(v), label: String(v) })),
        value: st.micro_scale || scaleOpts[0],
        onChange: (v) => {
            st.micro_scale = v;
            setW("expression_micro_texture_scale", v);
            viewState.write({ micro_scale: v });
            ed?.setDirty(true);
            scheduleRender(true);
        },
    });

    const jawRow = toggleRow("Include Jaw", {
        value: st.include_jaw !== false,
        onChange: (v) => { st.include_jaw = !!v; viewState.write({ include_jaw: st.include_jaw }); scheduleRender(true); },
    });
    const mouthRow = toggleRow("Include Mouth", {
        value: st.include_mouth !== false,
        onChange: (v) => { st.include_mouth = !!v; viewState.write({ include_mouth: st.include_mouth }); scheduleRender(true); },
    });

    const renderBtn = button("Render Live Preview (Enter)", { primary: true, onClick: () => scheduleRender(true) });

    // ── L9.559 Creature / Prosthetic Zone Picker + Sliders ──
    const defaultMaskPart = () => String(getW("mask_part")?.options?.values?.[0] || "whole face (default)");
    const creatureCanonical = new Map(CREATURE_ZONES.map((z) => [z.key.toLowerCase(), z.key]));
    const readSelectedZones = () => {
        const mpRaw = String(getW("mask_part")?.value || "").trim();
        const mp = mpRaw.toLowerCase();
        const custom = String(getW("mask_parts_custom")?.value || "");
        const active = new Map(); // lower -> canonical/original casing
        if (mp === "custom list") {
            for (const part of custom.split(",").map((s) => s.trim()).filter(Boolean)) {
                active.set(part.toLowerCase(), creatureCanonical.get(part.toLowerCase()) || part);
            }
        } else if (mp && mp !== defaultMaskPart().toLowerCase() && mp !== "whole face") {
            active.set(mp, creatureCanonical.get(mp) || mpRaw);
        }
        return active;
    };
    const selectedZones = readSelectedZones();
    const zoneWrap = document.createElement("div");
    zoneWrap.className = "c2c-fp-zones";
    const zoneButtons = new Map();
    const syncZoneWidgets = () => {
        // Preserve any non-creature parts (e.g. "eyes") alongside toggled creature zones (N5)
        const nonCreature = [...selectedZones.entries()].filter(([k]) => !creatureCanonical.has(k)).map(([, v]) => v);
        const creaturePicked = CREATURE_ZONES.map((z) => z.key).filter((k) => selectedZones.has(k.toLowerCase()));
        const picked = [...nonCreature, ...creaturePicked];
        if (picked.length === 0) {
            setW("mask_part", defaultMaskPart());
            setW("mask_parts_custom", "");
        } else if (picked.length === 1) {
            setW("mask_part", picked[0]);
            setW("mask_parts_custom", "");
        } else {
            setW("mask_part", "custom list");
            setW("mask_parts_custom", picked.join(", "));
        }
        for (const [k, btn] of zoneButtons.entries()) btn.classList.toggle("is-active", selectedZones.has(k));
        ed?.setDirty(true);
        scheduleRender(true);
    };
    for (const z of CREATURE_ZONES) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "c2c-fp-zone" + (selectedZones.has(z.key.toLowerCase()) ? " is-active" : "");
        b.textContent = z.label;
        b.title = `Toggle prosthetic mask zone: ${z.key}`;
        b.addEventListener("click", () => {
            const lk = z.key.toLowerCase();
            if (selectedZones.has(lk)) selectedZones.delete(lk);
            else selectedZones.set(lk, z.key);
            syncZoneWidgets();
        });
        zoneButtons.set(z.key.toLowerCase(), b);
        zoneWrap.append(b);
    }

    const creatureOpts = Array.isArray(getW("creature_preset")?.options?.values)
        ? getW("creature_preset").options.values
        : CREATURE_PRESETS;
    const creatureSlidersWrap = document.createElement("div");
    creatureSlidersWrap.className = "c2c-fp-creature-sliders";
    creatureSlidersWrap.hidden = String(st.creature_preset || "off") === "off";

    const creaturePresetRow = selectRow("Creature Preset", {
        options: creatureOpts.map((v) => ({ value: String(v), label: String(v) })),
        value: st.creature_preset || "off",
        onChange: (v) => {
            st.creature_preset = v;
            setW("creature_preset", v);
            creatureSlidersWrap.hidden = v === "off";
            viewState.write({ creature_preset: v });
            ed?.setDirty(true);
            scheduleRender(true);
        },
    });
    const mkCreatureSlider = (label, key, min, max, step) => sliderRow(label, {
        min, max, step, value: Number(st[key]),
        onChange: (v) => {
            st[key] = Number(v);
            setW(key, st[key]);
            viewState.write({ [key]: st[key] });
            ed?.setDirty(true);
            scheduleRender(false);
        },
    });
    const deformRow = toggleRow("Deform Landmarks", {
        value: !!st.creature_deform_landmarks,
        onChange: (v) => {
            st.creature_deform_landmarks = !!v;
            setW("creature_deform_landmarks", st.creature_deform_landmarks);
            viewState.write({ creature_deform_landmarks: st.creature_deform_landmarks });
            ed?.setDirty(true);
            scheduleRender(true);
        },
    });
    const lockNote = document.createElement("div");
    lockNote.className = "c2c-fp-lock";
    lockNote.textContent = "Lip-sync invariant: inner lips (60–67), eyes (36–47), lids & iris stay 0.0 px locked.";

    creatureSlidersWrap.append(
        mkCreatureSlider("Intensity", "creature_intensity", 0, 2, 0.05),
        mkCreatureSlider("Ear Length", "creature_ear_length", 0, 1.5, 0.05),
        mkCreatureSlider("Ear Angle (°)", "creature_ear_angle", -45, 60, 1),
        mkCreatureSlider("Nose Length", "creature_nose_length", 0, 1.5, 0.05),
        mkCreatureSlider("Muzzle Scale", "creature_muzzle_scale", 0.5, 2.0, 0.05),
        mkCreatureSlider("Fang Length", "creature_fang_length", 0, 1.5, 0.05),
        deformRow,
        lockNote,
    );

    right.append(
        section("Source Image", fileInput, folderRow, outRow),
        section("620-pt Expression & Micro-Texture", modeRow, lineRow, microRow, scaleRow, jawRow, mouthRow, renderBtn),
        section("Creature / Prosthetic Zones (L9.559)", zoneWrap, creaturePresetRow, creatureSlidersWrap),
    );

    async function renderPreview() {
        const cleanFile = String(st.filename || "").trim();
        let imagePayload = null;
        if (cleanFile) {
            imagePayload = { filename: cleanFile, subfolder: "", type: st.imgType || "input" };
        } else {
            cachedBase64 = cachedBase64 || captureNodePreviewBase64(node);
            if (cachedBase64) imagePayload = { png_base64: cachedBase64 };
        }
        if (!imagePayload) {
            img.hidden = true;
            empty.hidden = false;
            return;
        }
        if (aborter) aborter.abort();
        aborter = new AbortController();
        ed?.clearError?.();
        ed?.setBusy?.(true, "Rendering 620-pt face mesh…", null);

        try {
            const resp = await api.fetchApi("/c2c/facepoints/preview", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image: imagePayload,
                    frame: 0,
                    mode: st.mode,
                    line_w: Number(st.line_w ?? 2),
                    micro_strength: Number(st.micro_strength ?? 0.75),
                    micro_scale: st.micro_scale,
                    expression_micro_texture_strength: Number(st.micro_strength ?? 0.75),
                    expression_micro_texture_scale: st.micro_scale,
                    include_jaw: st.include_jaw !== false,
                    include_mouth: st.include_mouth !== false,
                    output: st.output || "overlay",
                    mask_preview: (selectedZones.size > 0 || (st.creature_preset && st.creature_preset !== "off")) ? "tint overlay" : String(getW("mask_preview")?.value || "off"),
                    mask_part: String(getW("mask_part")?.value || defaultMaskPart()),
                    mask_parts_custom: String(getW("mask_parts_custom")?.value || ""),
                    creature_preset: String(st.creature_preset || "off"),
                    creature_intensity: Number(st.creature_intensity ?? 1.0),
                    creature_ear_length: Number(st.creature_ear_length ?? 0.45),
                    creature_ear_angle: Number(st.creature_ear_angle ?? 25),
                    creature_nose_length: Number(st.creature_nose_length ?? 0.35),
                    creature_muzzle_scale: Number(st.creature_muzzle_scale ?? 1.25),
                    creature_fang_length: Number(st.creature_fang_length ?? 0.40),
                    creature_deform_landmarks: !!st.creature_deform_landmarks,
                }),
                signal: aborter.signal,
            });
            if (!resp.ok) {
                let errText = `HTTP ${resp.status}`;
                let errCode = null;
                let fix = null;
                try {
                    const j = await resp.json();
                    if (j?.error) errText = j.error;
                    if (j?.code) errCode = j.code;
                    if (j?.fix) fix = j.fix;
                } catch (_e) { /* ignore */ }
                // L9.583: 409 code="busy" when a queued run holds the shared detector lock -> soft retry, not an error
                if (resp.status === 409 && errCode === "busy") {
                    ed?.clearError?.();
                    ed?.setStatus?.("Model busy (queued run active) — retrying…");
                    if (!closed) {
                        if (debounceTimer) clearTimeout(debounceTimer);
                        debounceTimer = setTimeout(renderPreview, 2500);
                    }
                    return;
                }
                ed?.showError?.(errText, fix);
                return;
            }
            const faces = resp.headers.get("X-C2C-Faces");
            const w = resp.headers.get("X-C2C-Width");
            const h = resp.headers.get("X-C2C-Height");
            const ms = resp.headers.get("X-C2C-Render-Ms");

            const blob = await resp.blob();
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            objectUrl = URL.createObjectURL(blob);
            img.src = objectUrl;
            img.hidden = false;
            empty.hidden = true;

            facesEl.textContent = `Faces: ${faces ?? "—"}`;
            dimEl.textContent = w && h ? `${w}×${h}` : "Size: —";
            msEl.textContent = ms != null ? `Render: ${Number(ms).toFixed(1)} ms` : "Render: —";
            ed?.setStatus?.(`Rendered ${faces ?? 0} face(s) in ${ms != null ? Number(ms).toFixed(1) : "?"} ms`);
        } catch (err) {
            if (err?.name !== "AbortError") ed?.showError?.(`Preview error: ${err?.message || err}`);
        } finally {
            ed?.setBusy?.(false);
        }
    }

    function scheduleRender(immediate = false) {
        if (debounceTimer) clearTimeout(debounceTimer);
        if (immediate) renderPreview();
        else debounceTimer = setTimeout(renderPreview, 100);
    }

    let closed = false;
    ed = openEditor({
        title: `${node?.title || "Facepoints Landmarks"} — 620-pt Live Inspector`,
        node,
        centre,
        right,
        windowMode: st.windowMode || "floating",
        hints: ["Scrub sliders for live 620-pt mesh + micro-texture", "Enter: Render", "F: Fullscreen", "Esc: Close"],
        onPrimaryAction: () => scheduleRender(true),
        onSave: () => true,
        onClose: () => {
            closed = true;
            if (debounceTimer) clearTimeout(debounceTimer);
            if (aborter) aborter.abort();
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            try {
                const isFull = ed?.el?.classList?.contains("c2c-ui-editor--fullscreen");
                viewState.write({ windowMode: isFull ? "fullscreen" : "floating" });
            } catch (_e) { /* ignore */ }
        },
    });

    if (cachedBase64 || st.filename) scheduleRender(true);
}

registerWindowEditor(NODE_TYPE, openFacepointsInspector);

if (!(app.extensions || []).some((e) => e?.name === EXT_NAME)) {
    (__c2cLazyExtDef = {
        name: EXT_NAME,
        beforeRegisterNodeDef(nodeType, nodeData) {
            if (nodeData?.name !== NODE_TYPE) return;
            const origMenu = nodeType.prototype.getExtraMenuOptions;
            nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
                const r = origMenu?.apply(this, arguments);
                options?.push?.({
                    content: "Open 620-pt Face Mesh Live Inspector",
                    callback: () => openFacepointsInspector(this),
                });
                return r;
            };
        },
        nodeCreated(node) {
            if (node?.comfyClass !== NODE_TYPE) return;
            setTimeout(() => {
                if (node.graph || node.widgets) addOpenEditorButton(node, "Open Face Inspector");
            }, 60);
        },
    });
}
export const extensionDef = __c2cLazyExtDef;
