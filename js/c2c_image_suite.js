/**
 * c2c_image_suite.js — Lone-Wolf Obsidian UI for L9.589 C2C Image & Fast-Mask Suite.
 *
 * Wave 1:
 *  - LoadImageC2C: custom upload bar (POST /c2c/media/upload, no core image_upload widget),
 *    alpha checkerboard preview, live crop-box overlay, and HDR peak/bit-depth badges.
 *  - SaveImageC2C: compact saved-file + HDR peak status strip.
 *
 * License: Apache-2.0
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ensureStyles } from "./c2c_ui/theme.js";
import { installResizeFloor } from "./c2c_ui/nodes2.js";

const STYLE_ID = "c2c-image-suite-v1";

function ensureImageSuiteStyles() {
    ensureStyles();
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = `
.c2c-imgload { display:flex; flex-direction:column; gap:6px; width:100%; font:11px/1.35 system-ui,sans-serif; color:var(--cu-ink,#ece7f8); }
.c2c-imgload__bar { display:flex; gap:6px; align-items:center; }
.c2c-imgload__btn { flex:0 0 auto; padding:4px 9px; border-radius:5px; border:1px solid rgba(168,85,247,0.45);
  background:rgba(168,85,247,0.16); color:#e9d5ff; font-size:11px; font-weight:600; cursor:pointer; }
.c2c-imgload__btn:hover { background:rgba(168,85,247,0.28); }
.c2c-imgload__status { flex:1 1 auto; min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
  font-size:10px; color:var(--cu-ink-soft,#a79ec0); }
.c2c-imgload__stage { position:relative; width:100%; min-height:110px; max-height:240px; border-radius:6px; overflow:hidden;
  border:1px solid var(--cu-edge-strong,#2a243a);
  background-color:#16141f;
  background-image:
    linear-gradient(45deg, #272336 25%, transparent 25%),
    linear-gradient(-45deg, #272336 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, #272336 75%),
    linear-gradient(-45deg, transparent 75%, #272336 75%);
  background-size:16px 16px; background-position:0 0, 0 8px, 8px -8px, -8px 0;
  display:flex; align-items:center; justify-content:center; }
.c2c-imgload__img { max-width:100%; max-height:240px; display:block; object-fit:contain; }
.c2c-imgload__chips { display:flex; flex-wrap:wrap; gap:4px; }
.c2c-imgload__chip { font-size:10px; padding:2px 6px; border-radius:4px; background:var(--cu-raised,#14111f);
  border:1px solid var(--cu-edge-strong,#2a243a); color:var(--cu-ink-soft,#b4acc9); }
.c2c-imgload__chip--hdr { border-color:rgba(255,42,75,0.55); background:rgba(255,42,75,0.14); color:#ff6b84; font-weight:600; }
`;
    document.head.appendChild(s);
}

const getW = (node, name) => node.widgets?.find((w) => w.name === name);

function renderImageChips(el, info) {
    el.innerHTML = "";
    if (!info) return;
    const items = [];
    if (info.width && info.height) items.push([`${info.width}×${info.height}`, ""]);
    if (info.bit_depth) items.push([`${info.bit_depth}-bit`, ""]);
    if (info.has_alpha) items.push(["alpha", "Straight alpha preserved"]);
    if (info.format) items.push([String(info.format), ""]);
    const pk = Number(info.hdr_peak);
    if (Number.isFinite(pk) && pk > 1.001) {
        items.push([`HDR ${pk.toFixed(2)} (+${Math.log2(pk).toFixed(1)} EV)`, "Over-range linear HDR float peak", "c2c-imgload__chip--hdr"]);
    }
    for (const [text, title, cls] of items) {
        const sp = document.createElement("span");
        sp.className = cls ? `c2c-imgload__chip ${cls}` : "c2c-imgload__chip";
        sp.textContent = text;
        if (title) sp.title = title;
        el.appendChild(sp);
    }
}

function attachLoadImageUI(node) {
    ensureImageSuiteStyles();
    const root = document.createElement("div");
    root.className = "c2c-ui c2c-imgload";

    const bar = document.createElement("div");
    bar.className = "c2c-imgload__bar";
    const uploadBtn = document.createElement("button");
    uploadBtn.type = "button";
    uploadBtn.className = "c2c-imgload__btn";
    uploadBtn.textContent = "Upload Image";
    const status = document.createElement("span");
    status.className = "c2c-imgload__status";
    status.textContent = "Drop or upload PNG / WebP / JPG / TIFF / EXR";
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/*,.exr,.tif,.tiff,.jxl";
    fileInput.hidden = true;
    bar.append(uploadBtn, status, fileInput);

    const stage = document.createElement("div");
    stage.className = "c2c-imgload__stage";
    const img = document.createElement("img");
    img.className = "c2c-imgload__img";
    img.hidden = true;
    stage.appendChild(img);

    const chips = document.createElement("div");
    chips.className = "c2c-imgload__chips";

    root.append(bar, stage, chips);

    const refreshPreview = () => {
        const name = String(getW(node, "image")?.value || "").trim();
        if (!name) {
            img.hidden = true;
            return;
        }
        img.src = api.apiURL(`/view?filename=${encodeURIComponent(name)}&type=input&t=${Date.now()}`);
        img.onload = () => {
            img.hidden = false;
            status.textContent = name;
            if (!chips.childElementCount && img.naturalWidth && img.naturalHeight) {
                renderImageChips(chips, { width: img.naturalWidth, height: img.naturalHeight });
            }
        };
        img.onerror = () => {
            img.hidden = true;
            status.textContent = `${name} (preview renders on run)`;
        };
    };

    uploadBtn.onclick = () => fileInput.click();
    fileInput.onchange = async () => {
        const file = fileInput.files?.[0];
        if (!file) return;
        status.textContent = `Uploading ${file.name}…`;
        try {
            const fd = new FormData();
            fd.append("file", file);
            fd.append("type", "image");
            let resp = await api.fetchApi("/c2c/media/upload", { method: "POST", body: fd });
            if (!resp.ok) {
                const fd2 = new FormData();
                fd2.append("image", file);
                resp = await api.fetchApi("/upload/image", { method: "POST", body: fd2 });
            }
            const j = await resp.json();
            const uploaded = j?.filename || j?.name || file.name;
            const imgW = getW(node, "image");
            if (imgW) {
                const vals = imgW.options?.values;
                if (Array.isArray(vals) && !vals.includes(uploaded)) vals.unshift(uploaded);
                imgW.value = uploaded;
                imgW.callback?.(uploaded);
            }
            status.textContent = uploaded;
            refreshPreview();
        } catch (err) {
            status.textContent = `Upload failed: ${err?.message || err}`;
        } finally {
            fileInput.value = "";
        }
    };

    const imgW = getW(node, "image");
    if (imgW) {
        const origCb = imgW.callback;
        imgW.callback = function (...args) {
            const r = origCb?.apply(this, args);
            refreshPreview();
            return r;
        };
    }

    const domW = node.addDOMWidget("c2c_load_image_preview", "c2c_image_preview", root, {
        serialize: false,
        hideOnZoom: false,
    });
    if (domW) domW.computeSize = (w) => [Math.max(240, w || 300), 210];
    installResizeFloor(node, root);

    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_load_image?.[0];
        if (info) {
            status.textContent = info.filename || status.textContent;
            renderImageChips(chips, info);
        }
    };
    setTimeout(refreshPreview, 60);
}

function attachSaveImageUI(node) {
    ensureImageSuiteStyles();
    const root = document.createElement("div");
    root.className = "c2c-ui c2c-imgload";
    const status = document.createElement("div");
    status.className = "c2c-imgload__status";
    status.textContent = "Run to save PNG / WebP / JPG / JXL / TIFF / EXR";
    const chips = document.createElement("div");
    chips.className = "c2c-imgload__chips";
    root.append(status, chips);

    const domW = node.addDOMWidget("c2c_save_image_status", "c2c_image_status", root, {
        serialize: false,
        hideOnZoom: false,
    });
    if (domW) domW.computeSize = (w) => [Math.max(220, w || 280), 46];

    const origExec = node.onExecuted;
    node.onExecuted = function (msg) {
        origExec?.call(this, msg);
        const info = msg?.c2c_save_image?.[0];
        if (info) {
            status.textContent = info.file_path || `Saved ${info.count || 1} file(s)`;
            status.title = info.file_path || "";
            renderImageChips(chips, info);
        }
    };
}

app.registerExtension({
    name: "C2C.ImageSuite",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        if (name !== "LoadImageC2C" && name !== "SaveImageC2C") return;
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated?.apply(this, arguments);
            if (name === "LoadImageC2C") attachLoadImageUI(this);
            else if (name === "SaveImageC2C") attachSaveImageUI(this);
            return r;
        };
    },
});
