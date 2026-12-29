/**
 * C2C Full-Window VFX Mask Studio for LoadImageC2C.
 *
 * Unifies the full masking power of C2C ImageMaskEditor + AusBoss + Pixaroma + Photoshop/Nuke Roto
 * directly inside LoadImageC2C:
 *   - 12 Pro Tools: Brush, Eraser, AI Smart Select (SAM3/SAM2/GrabCut), AI Edge Matte Refine,
 *     Cubic Bezier Pen/Spline, Polygon Lasso, Freehand Lasso, Rect, Ellipse, Magic Wand / Color Range
 *     (LAB/HSV/RGB, Contiguous/Global, multi-sample), Paint Bucket, Hand/Pan.
 *   - Multi-layer non-destructive mask stack (Add / Subtract / Intersect, Opacity, Visibility, Reorder, Flatten).
 *   - AusBoss/Pixaroma/Nuke Morphological & Edge Refiner (Grow/Shrink, Feather, Fill Holes, Invert, Harden/Threshold).
 *   - 6 View Modes (Overlay, Rubylith, Matte, Cutout Checkerboard, Outline, Interactive Split A/B)
 *     + Nuke pixel grid at >= 600% zoom + live (X, Y) RGBA + Mask readout.
 *   - True lossless straight-alpha RGBA PNG encoder (via CompressionStream("deflate")) so masked pixels
 *     with alpha=0 NEVER suffer HTML5 canvas premultiplication black-holes!
 *
 * License: Apache-2.0
 */

import { api } from "../../../scripts/api.js";
import * as imeApi from "./ime/api.mjs";

const STYLE_ID = "c2c-load-mask-studio-v2";
const SAM_MAX_DIM = 1536;
const MAX_UNDO = 32;

// ── True Lossless Straight-Alpha RGBA PNG Encoder (Zero Premultiplication!) ───────────────────

const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        t[n] = c >>> 0;
    }
    return t;
})();

function crc32(bytes, start = 0, len = bytes.length - start) {
    let c = 0xffffffff;
    for (let i = 0; i < len; i++) c = CRC_TABLE[(c ^ bytes[start + i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type4, data) {
    const len = data.length;
    const out = new Uint8Array(12 + len);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, len, false);
    for (let i = 0; i < 4; i++) out[4 + i] = type4.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + len, crc32(out, 4, 4 + len), false);
    return out;
}

async function deflateBytes(raw) {
    if (typeof CompressionStream !== "undefined") {
        const cs = new CompressionStream("deflate");
        const w = cs.writable.getWriter();
        w.write(raw);
        w.close();
        const chunks = [];
        const r = cs.readable.getReader();
        let total = 0;
        while (true) {
            const { value, done } = await r.read();
            if (done) break;
            chunks.push(value);
            total += value.byteLength;
        }
        const res = new Uint8Array(total);
        let off = 0;
        for (const ch of chunks) { res.set(ch, off); off += ch.byteLength; }
        return res;
    }
    // Uncompressed zlib fallback (RFC 1950 + stored deflate blocks) if CompressionStream unavailable
    const maxBlk = 65535;
    const nBlk = Math.max(1, Math.ceil(raw.length / maxBlk));
    const out = new Uint8Array(2 + raw.length + nBlk * 5 + 4);
    out[0] = 0x78; out[1] = 0x01;
    let p = 2, s1 = 1, s2 = 0;
    for (let off = 0; off < raw.length || off === 0; off += maxBlk) {
        const end = Math.min(raw.length, off + maxBlk);
        const blen = end - off;
        out[p++] = end >= raw.length ? 1 : 0;
        out[p++] = blen & 0xff; out[p++] = (blen >>> 8) & 0xff;
        const nlen = (~blen) & 0xffff;
        out[p++] = nlen & 0xff; out[p++] = (nlen >>> 8) & 0xff;
        for (let i = off; i < end; i++) {
            const b = raw[i];
            out[p++] = b;
            s1 = (s1 + b) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        if (end >= raw.length) break;
    }
    const adler = ((s2 << 16) | s1) >>> 0;
    out[p++] = (adler >>> 24) & 0xff;
    out[p++] = (adler >>> 16) & 0xff;
    out[p++] = (adler >>> 8) & 0xff;
    out[p++] = adler & 0xff;
    return out;
}

/**
 * Encode untouched RGB pixels + exact 8-bit mask into a true straight-alpha RGBA PNG Blob.
 * Unlike canvas.toBlob(), RGB values where alpha === 0 are NEVER zeroed out!
 */
export async function encodeStraightRgbaPng(rgbBytes, maskBytes, width, height, invertAlpha = true) {
    const stride = width * 4 + 1;
    const raw = new Uint8Array(stride * height);
    for (let y = 0; y < height; y++) {
        const rowOff = y * stride;
        raw[rowOff] = 1; // Sub filter for dramatically better compression & speed
        let pr = 0, pg = 0, pb = 0, pa = 0;
        const basePix = y * width;
        for (let x = 0; x < width; x++) {
            const p = basePix + x;
            const i4 = p * 4;
            const r = rgbBytes[i4];
            const g = rgbBytes[i4 + 1];
            const b = rgbBytes[i4 + 2];
            const m = maskBytes[p];
            const a = invertAlpha ? (255 - m) : m;
            const d = rowOff + 1 + x * 4;
            raw[d] = (r - pr) & 0xff;
            raw[d + 1] = (g - pg) & 0xff;
            raw[d + 2] = (b - pb) & 0xff;
            raw[d + 3] = (a - pa) & 0xff;
            pr = r; pg = g; pb = b; pa = a;
        }
    }
    const ihdr = new Uint8Array(13);
    const dv = new DataView(ihdr.buffer);
    dv.setUint32(0, width, false);
    dv.setUint32(4, height, false);
    ihdr[8] = 8; // bit depth
    ihdr[9] = 6; // RGBA
    ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    const compressed = await deflateBytes(raw);
    const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    const c1 = pngChunk("IHDR", ihdr);
    const c2 = pngChunk("IDAT", compressed);
    const c3 = pngChunk("IEND", new Uint8Array(0));
    return new Blob([sig, c1, c2, c3], { type: "image/png" });
}

async function encodeGrayPng(maskBytes, width, height) {
    const stride = width + 1;
    const raw = new Uint8Array(stride * height);
    for (let y = 0; y < height; y++) {
        const ro = y * stride;
        raw[ro] = 0;
        raw.set(maskBytes.subarray(y * width, (y + 1) * width), ro + 1);
    }
    const ihdr = new Uint8Array(13);
    const dv = new DataView(ihdr.buffer);
    dv.setUint32(0, width, false);
    dv.setUint32(4, height, false);
    ihdr[8] = 8; ihdr[9] = 0; // 8-bit grayscale
    const compressed = await deflateBytes(raw);
    const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
    return new Blob([sig, pngChunk("IHDR", ihdr), pngChunk("IDAT", compressed), pngChunk("IEND", new Uint8Array(0))], { type: "image/png" });
}

// ── Color Space & Mask Math (Fast TypedArray VFX Kernels) ────────────────────────────────────

function rgbToHsv(r, g, b) {
    const rn = r / 255, gn = g / 255, bn = b / 255;
    const max = Math.max(rn, gn, bn), min = Math.min(rn, gn, bn), d = max - min;
    let h = 0;
    if (d > 1e-6) {
        if (max === rn) h = ((gn - bn) / d + (gn < bn ? 6 : 0)) / 6;
        else if (max === gn) h = ((bn - rn) / d + 2) / 6;
        else h = ((rn - gn) / d + 4) / 6;
    }
    const s = max > 1e-6 ? d / max : 0;
    return [h * 255, s * 255, max * 255];
}

function rgbToLab(r, g, b) {
    const lin = (v) => {
        const s = v / 255;
        return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    };
    const rl = lin(r), gl = lin(g), bl = lin(b);
    let x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047;
    let y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750);
    let z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883;
    const f = (t) => t > 0.008856 ? Math.cbrt(t) : (7.787 * t + 16 / 116);
    const fx = f(x), fy = f(y), fz = f(z);
    return [(116 * fy - 16) * 2.55, 500 * (fx - fy), 200 * (fy - fz)];
}

function colorDist(rgb, idx4, ref, space) {
    const r = rgb[idx4], g = rgb[idx4 + 1], b = rgb[idx4 + 2];
    if (space === "rgb") {
        const dr = r - ref[0], dg = g - ref[1], db = b - ref[2];
        return Math.sqrt((dr * dr + dg * dg + db * db) / 3);
    }
    if (space === "hsv") {
        const c = rgbToHsv(r, g, b);
        let dh = Math.abs(c[0] - ref[0]);
        if (dh > 127.5) dh = 255 - dh;
        const ds = c[1] - ref[1], dv = c[2] - ref[2];
        return Math.sqrt(dh * dh * 2.2 + ds * ds * 0.7 + dv * dv * 0.5);
    }
    const c = rgbToLab(r, g, b);
    const dl = (c[0] - ref[0]) * 0.65, da = c[1] - ref[1], db = c[2] - ref[2];
    return Math.sqrt(dl * dl + da * da + db * db);
}

function computeColorMask(rgb, W, H, samples, space, tol, soft, contiguous) {
    const out = new Uint8Array(W * H);
    if (!samples.length) return out;
    const refs = samples.map(({ x, y }) => {
        const i4 = (y * W + x) * 4;
        const r = rgb[i4], g = rgb[i4 + 1], b = rgb[i4 + 2];
        if (space === "hsv") return rgbToHsv(r, g, b);
        if (space === "lab") return rgbToLab(r, g, b);
        return [r, g, b];
    });
    const maxD = tol + Math.max(0, soft);
    const scoreAt = (p) => {
        const i4 = p * 4;
        let best = 1e9;
        for (let k = 0; k < refs.length; k++) {
            const d = colorDist(rgb, i4, refs[k], space);
            if (d < best) best = d;
        }
        if (best <= tol) return 255;
        if (soft > 0 && best < maxD) return Math.round(255 * (1 - (best - tol) / soft));
        return 0;
    };
    if (!contiguous) {
        for (let p = 0, n = W * H; p < n; p++) out[p] = scoreAt(p);
        return out;
    }
    const vis = new Uint8Array(W * H);
    const q = new Int32Array(W * H);
    let qh = 0, qt = 0;
    for (const s of samples) {
        const p = s.y * W + s.x;
        if (p >= 0 && p < W * H && !vis[p]) {
            vis[p] = 1;
            const v = scoreAt(p);
            if (v > 0) { out[p] = v; q[qt++] = p; }
        }
    }
    while (qh < qt) {
        const p = q[qh++];
        const x = p % W, y = (p - x) / W;
        const nbs = [];
        if (x > 0) nbs.push(p - 1);
        if (x + 1 < W) nbs.push(p + 1);
        if (y > 0) nbs.push(p - W);
        if (y + 1 < H) nbs.push(p + W);
        for (const np of nbs) {
            if (vis[np]) continue;
            vis[np] = 1;
            const v = scoreAt(np);
            if (v > 0) { out[np] = v; q[qt++] = np; }
        }
    }
    return out;
}

function floodFillMask(src, W, H, sx, sy, tol) {
    const out = new Uint8Array(W * H);
    if (sx < 0 || sy < 0 || sx >= W || sy >= H) return out;
    const seedVal = src[sy * W + sx];
    const vis = new Uint8Array(W * H);
    const q = new Int32Array(W * H);
    let qh = 0, qt = 0;
    const sp = sy * W + sx;
    vis[sp] = 1; out[sp] = 255; q[qt++] = sp;
    while (qh < qt) {
        const p = q[qh++];
        const x = p % W, y = (p - x) / W;
        const nbs = [];
        if (x > 0) nbs.push(p - 1);
        if (x + 1 < W) nbs.push(p + 1);
        if (y > 0) nbs.push(p - W);
        if (y + 1 < H) nbs.push(p + W);
        for (const np of nbs) {
            if (vis[np]) continue;
            vis[np] = 1;
            if (Math.abs(src[np] - seedVal) <= tol) {
                out[np] = 255;
                q[qt++] = np;
            }
        }
    }
    return out;
}

/** Fast separable 1D box-blur approximation of Gaussian feather (3-pass = true Gaussian). */
function blurMask(src, W, H, radius) {
    const r = Math.max(0, Math.round(radius));
    if (r === 0) return new Uint8Array(src);
    let a = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) a[i] = src[i];
    let b = new Float32Array(src.length);
    const passes = 3;
    const br = Math.max(1, Math.round(r / 1.7));
    const diam = br * 2 + 1;
    for (let pass = 0; pass < passes; pass++) {
        // Horizontal
        for (let y = 0; y < H; y++) {
            const row = y * W;
            let acc = a[row] * (br + 1);
            for (let x = 1; x <= br; x++) acc += a[row + Math.min(W - 1, x)];
            for (let x = 0; x < W; x++) {
                b[row + x] = acc / diam;
                acc += a[row + Math.min(W - 1, x + br + 1)] - a[row + Math.max(0, x - br)];
            }
        }
        // Vertical
        for (let x = 0; x < W; x++) {
            let acc = b[x] * (br + 1);
            for (let y = 1; y <= br; y++) acc += b[Math.min(H - 1, y) * W + x];
            for (let y = 0; y < H; y++) {
                a[y * W + x] = acc / diam;
                acc += b[Math.min(H - 1, y + br + 1) * W + x] - b[Math.max(0, y - br) * W + x];
            }
        }
    }
    const out = new Uint8Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = Math.max(0, Math.min(255, Math.round(a[i])));
    return out;
}

/** Fast separable 1D morphological dilate (+px) or erode (-px) using monotonic deque (O(W*H)!). */
function morphMask(src, W, H, delta) {
    const r = Math.abs(Math.round(delta));
    if (r === 0) return new Uint8Array(src);
    const dilate = delta > 0;
    const tmp = new Uint8Array(W * H);
    const out = new Uint8Array(W * H);
    const dqIdx = new Int32Array(Math.max(W, H));
    // Horizontal pass
    for (let y = 0; y < H; y++) {
        const row = y * W;
        let head = 0, tail = 0;
        const push = (i) => {
            const v = src[row + i];
            while (tail > head && (dilate ? src[row + dqIdx[tail - 1]] <= v : src[row + dqIdx[tail - 1]] >= v)) tail--;
            dqIdx[tail++] = i;
        };
        for (let x = 0; x < Math.min(W, r + 1); x++) push(x);
        for (let x = 0; x < W; x++) {
            if (x + r < W && x > 0) push(x + r);
            while (head < tail && dqIdx[head] < x - r) head++;
            tmp[row + x] = src[row + dqIdx[head]];
        }
    }
    // Vertical pass
    for (let x = 0; x < W; x++) {
        let head = 0, tail = 0;
        const push = (i) => {
            const v = tmp[i * W + x];
            while (tail > head && (dilate ? tmp[dqIdx[tail - 1] * W + x] <= v : tmp[dqIdx[tail - 1] * W + x] >= v)) tail--;
            dqIdx[tail++] = i;
        };
        for (let y = 0; y < Math.min(H, r + 1); y++) push(y);
        for (let y = 0; y < H; y++) {
            if (y + r < H && y > 0) push(y + r);
            while (head < tail && dqIdx[head] < y - r) head++;
            out[y * W + x] = tmp[dqIdx[head] * W + x];
        }
    }
    return out;
}

/** Seal all interior zero-holes completely enclosed by mask > 127. */
function fillHolesMask(src, W, H) {
    const out = new Uint8Array(src);
    const ext = new Uint8Array(W * H);
    const q = new Int32Array(W * H);
    let qh = 0, qt = 0;
    const seed = (p) => {
        if (!ext[p] && src[p] < 128) { ext[p] = 1; q[qt++] = p; }
    };
    for (let x = 0; x < W; x++) { seed(x); seed((H - 1) * W + x); }
    for (let y = 1; y < H - 1; y++) { seed(y * W); seed(y * W + (W - 1)); }
    while (qh < qt) {
        const p = q[qh++];
        const x = p % W, y = (p - x) / W;
        if (x > 0) seed(p - 1);
        if (x + 1 < W) seed(p + 1);
        if (y > 0) seed(p - W);
        if (y + 1 < H) seed(p + W);
    }
    for (let p = 0, n = W * H; p < n; p++) {
        if (!ext[p] && out[p] < 255) out[p] = 255;
    }
    return out;
}

function applyBoolean(dst, sel, mode, opacity = 1) {
    const n = dst.length;
    if (mode === "add") {
        for (let i = 0; i < n; i++) {
            const v = Math.round(sel[i] * opacity);
            if (v > dst[i]) dst[i] = v;
        }
    } else if (mode === "subtract") {
        for (let i = 0; i < n; i++) {
            const v = Math.round(sel[i] * opacity);
            const nv = dst[i] - v;
            dst[i] = nv > 0 ? nv : 0;
        }
    } else if (mode === "intersect") {
        for (let i = 0; i < n; i++) {
            const v = Math.round(sel[i] * opacity);
            if (v < dst[i]) dst[i] = v;
        }
    }
}

function hexToRgb(hex) {
    const raw = String(hex || "").trim();
    const m = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(raw);
    if (m) return [+m[1], +m[2], +m[3]];
    const s = (raw || "e11d48").replace("#", "");
    const n = parseInt(s.length === 3 ? s.split("").map((c) => c + c).join("") : s, 16) || 0xe11d48;
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// ── Styles (Obsidian-Crimson Flagship VFX Studio) ────────────────────────────────────────────

function ensureStudioStyles() {
    document.getElementById("c2c-load-mask-studio-v1")?.remove();
    if (document.getElementById(STYLE_ID)) return;
    const st = document.createElement("style");
    st.id = STYLE_ID;
    st.textContent = `
.c2c-lms-root{
    position:fixed;inset:0;z-index:10050;display:flex;flex-direction:column;
    background:var(--cu-ground);color:var(--cu-ink);font:12px/1.35 system-ui,-apple-system,sans-serif;
    user-select:none;-webkit-user-select:none;overflow:hidden;
}
.c2c-lms-top{
    height:44px;flex:0 0 44px;display:flex;align-items:center;gap:8px;padding:0 12px;
    background:var(--cu-panel);border-bottom:1px solid rgba(225,29,72,.26);
}
.c2c-lms-brand{
    display:inline-flex;align-items:center;gap:7px;font-weight:700;font-size:12.5px;
    letter-spacing:.02em;color:var(--cu-on-accent);white-space:nowrap;
}
.c2c-lms-brand-dot{
    width:8px;height:8px;border-radius:50%;background:linear-gradient(135deg,var(--cu-accent-hover),var(--cu-series-2));
    box-shadow:0 0 8px rgba(225,29,72,.78);
}
.c2c-lms-meta{
    font:500 11px/1 ui-monospace,SFMono-Regular,monospace;color:var(--cu-ink-soft);
    padding:4px 8px;border-radius:6px;background:var(--cu-raised);white-space:nowrap;
    overflow:hidden;text-overflow:ellipsis;max-width:260px;
}
.c2c-lms-cov{
    font:600 11px/1 ui-monospace,SFMono-Regular,monospace;color:var(--cu-series-4);
    padding:4px 8px;border-radius:6px;background:rgba(225,29,72,.18);
    border:1px solid rgba(225,29,72,.38);white-space:nowrap;
}
.c2c-lms-sep{width:1px;height:20px;background:rgba(255,255,255,.09);flex:0 0 1px;}
.c2c-lms-seg{
    display:inline-flex;align-items:center;gap:2px;padding:2px;border-radius:8px;
    background:var(--cu-raised);border:1px solid rgba(255,255,255,.07);
}
.c2c-lms-seg button{
    height:26px;padding:0 9px;border:none;border-radius:6px;background:transparent;
    color:var(--cu-ink-soft);font:600 11px/1 system-ui,sans-serif;cursor:pointer;white-space:nowrap;
    transition:background .12s,color .12s;
}
.c2c-lms-seg button:hover{color:var(--cu-ink);background:rgba(255,255,255,.06);}
.c2c-lms-seg button.is-on{background:var(--cu-accent);color:var(--cu-on-accent);}
.c2c-lms-btn{
    height:28px;padding:0 10px;border-radius:7px;border:1px solid rgba(255,255,255,.1);
    background:var(--cu-raised);color:var(--cu-ink);font:600 11.5px/1 system-ui,sans-serif;cursor:pointer;
    display:inline-flex;align-items:center;justify-content:center;gap:5px;white-space:nowrap;
    transition:background .12s,border-color .12s,color .12s;
}
.c2c-lms-btn:hover{background:color-mix(in srgb,var(--cu-raised) 76%,var(--cu-edge-strong));border-color:rgba(225,29,72,.5);color:var(--cu-on-accent);}
.c2c-lms-btn:disabled{opacity:.42;cursor:not-allowed;}
.c2c-lms-btn--pri{
    background:linear-gradient(180deg,var(--cu-accent),var(--cu-series-2));border-color:rgba(253,164,175,.45);
    color:var(--cu-on-accent);padding:0 14px;
}
.c2c-lms-btn--pri:hover{background:linear-gradient(180deg,var(--cu-danger),var(--cu-accent));}
.c2c-lms-btn--danger{border-color:rgba(244,63,94,.38);color:var(--cu-series-4);}
.c2c-lms-btn--danger:hover{background:rgba(225,29,72,.28);border-color:var(--cu-series-4);color:var(--cu-on-accent);}
.c2c-lms-spacer{flex:1 1 auto;}
.c2c-lms-body{flex:1 1 0;min-height:0;display:flex;overflow:hidden;}
.c2c-lms-dock{
    width:54px;flex:0 0 54px;background:var(--cu-panel);border-right:1px solid rgba(225,29,72,.2);
    display:flex;flex-direction:column;align-items:center;gap:4px;padding:8px 0;overflow-y:auto;
}
.c2c-lms-tool{
    position:relative;width:40px;height:36px;border-radius:8px;border:1px solid transparent;
    background:transparent;color:var(--cu-ink-soft);cursor:pointer;display:flex;align-items:center;justify-content:center;
    transition:background .12s,color .12s,border-color .12s;
}
.c2c-lms-tool:hover{background:var(--cu-raised);color:var(--cu-on-accent);}
.c2c-lms-tool.is-on{
    background:rgba(225,29,72,.24);border-color:rgba(255,42,75,.7);color:var(--cu-ink);
}
.c2c-lms-tool svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;}
.c2c-lms-tool kbd{
    position:absolute;right:3px;bottom:2px;font:700 11px/1 ui-monospace,monospace;
    color:var(--cu-ink-dim);pointer-events:none;
}
.c2c-lms-tool.is-on kbd{color:var(--cu-series-4);}
.c2c-lms-stage{
    position:relative;flex:1 1 0;min-width:0;min-height:0;background:var(--cu-ground);overflow:hidden;
}
.c2c-lms-stage canvas{display:block;width:100%;height:100%;touch-action:none;}
.c2c-lms-hud{
    position:absolute;left:12px;right:12px;bottom:10px;pointer-events:none;
    display:flex;align-items:center;gap:8px;justify-content:space-between;
}
.c2c-lms-hud-pill{
    pointer-events:auto;display:inline-flex;align-items:center;gap:8px;
    padding:5px 10px;border-radius:8px;background:rgba(16,12,18,.9);
    border:1px solid rgba(225,29,72,.28);backdrop-filter:blur(8px);
    font:500 11px/1 ui-monospace,SFMono-Regular,monospace;color:var(--cu-ink);
}
.c2c-lms-swatch{width:12px;height:12px;border-radius:3px;border:1px solid rgba(255,255,255,.3);}
.c2c-lms-rail{
    width:278px;flex:0 0 278px;background:var(--cu-panel);border-left:1px solid rgba(225,29,72,.2);
    display:flex;flex-direction:column;overflow-y:auto;padding:10px;gap:10px;
}
.c2c-lms-card{
    background:var(--cu-raised);border:1px solid rgba(255,255,255,.07);border-radius:9px;
    padding:9px 10px;display:flex;flex-direction:column;gap:8px;
}
.c2c-lms-card-h{
    display:flex;align-items:center;justify-content:space-between;
    font:700 11px/1 system-ui,sans-serif;text-transform:uppercase;letter-spacing:.07em;
    color:var(--cu-ink-soft);
}
.c2c-lms-field{display:flex;flex-direction:column;gap:4px;}
.c2c-lms-field-top{display:flex;align-items:center;justify-content:space-between;font-size:11px;color:var(--cu-ink);}
.c2c-lms-field-val{font:600 11px/1 ui-monospace,monospace;color:var(--cu-series-4);}
.c2c-lms-range{
    -webkit-appearance:none;appearance:none;width:100%;height:5px;border-radius:99px;
    background:var(--cu-edge);outline:none;cursor:pointer;
}
.c2c-lms-range::-webkit-slider-thumb{
    -webkit-appearance:none;width:13px;height:13px;border-radius:50%;background:var(--cu-accent);
    border:2px solid var(--cu-ink);cursor:pointer;
}
.c2c-lms-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.c2c-lms-grid2{display:grid;grid-template-columns:1fr 1fr;gap:5px;}
.c2c-lms-grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px;}
.c2c-lms-sel{
    width:100%;height:27px;border-radius:6px;border:1px solid rgba(255,255,255,.1);
    background:var(--cu-raised);color:var(--cu-ink);font:11.5px system-ui,sans-serif;padding:0 7px;
}
.c2c-lms-chk{
    display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--cu-ink);cursor:pointer;
}
.c2c-lms-chk input{accent-color:var(--cu-accent);cursor:pointer;}
.c2c-lms-layers{display:flex;flex-direction:column;gap:4px;max-height:170px;overflow-y:auto;}
.c2c-lms-layer{
    display:flex;align-items:center;gap:5px;padding:5px 6px;border-radius:7px;
    background:var(--cu-raised);border:1px solid transparent;cursor:pointer;
}
.c2c-lms-layer.is-on{background:rgba(225,29,72,.24);border-color:rgba(255,42,75,.6);}
.c2c-lms-layer-name{flex:1 1 auto;font:600 11.5px/1.2 system-ui;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.c2c-lms-layer-btn{
    width:20px;height:20px;border:none;border-radius:4px;background:transparent;color:var(--cu-ink-soft);
    cursor:pointer;display:inline-flex;align-items:center;justify-content:center;font-size:11px;
}
.c2c-lms-layer-btn:hover{background:rgba(255,255,255,.1);color:var(--cu-on-accent);}
.c2c-lms-colors{display:flex;align-items:center;gap:6px;}
.c2c-lms-col{
    width:20px;height:20px;border-radius:50%;border:2px solid transparent;cursor:pointer;padding:0;
}
.c2c-lms-col.is-on{border-color:var(--cu-on-accent);transform:scale(1.12);}
.c2c-lms-toast{
    position:absolute;top:12px;left:50%;transform:translateX(-50%);
    padding:6px 14px;border-radius:99px;background:rgba(22,16,22,.95);
    border:1px solid rgba(225,29,72,.58);color:var(--cu-ink);font:600 11.5px/1 system-ui;
    pointer-events:none;opacity:0;transition:opacity .18s;z-index:20;
}
.c2c-lms-toast.is-on{opacity:1;}
`;
    document.head.appendChild(st);
}

// ── Crisp SVG Tool Icons ─────────────────────────────────────────────────────────────────────

const TOOL_DEFS = [
    { id: "brush", key: "B", tip: "Brush (B) — Paint mask · Alt = subtract · [ / ] size",
      svg: `<path d="M18.37 2.63 14 7l-1.59-1.59a2 2 0 0 0-2.82 0L8 7l9 9 1.59-1.59a2 2 0 0 0 0-2.82L17 10l4.37-4.37a2.12 2.12 0 1 0-3-3Z"/><path d="M9 8c-2 3-4 3.5-7 4l8 10c2-1 6-5 6-7"/>` },
    { id: "eraser", key: "E", tip: "Eraser (E) — Erase from active mask layer",
      svg: `<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6c1 1 1 2.5 0 3.4L13 21"/><path d="M22 21H7"/><path d="m5 11 9 9"/>` },
    { id: "sam", key: "S", tip: "AI Smart Select / SAM (S) — Click +keep · Alt/Right-click −cut · Drag box · Enter apply",
      svg: `<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>` },
    { id: "refine", key: "M", tip: "AI Edge Matte Refine (M) — Paint trimap band over hair/fur edges & release",
      svg: `<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><path d="M9 15c1-2 2-3 3-3s2 1 3 3"/><circle cx="12" cy="10" r="1"/>` },
    { id: "pen", key: "N", tip: "Bezier Pen / Spline (N) — Click corner · Drag smooth curve · Click start or Enter to fill",
      svg: `<path d="m12 19 7-7 3 3-7 7-3-3z"/><path d="m18 13-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"/><path d="m2 2 7.586 7.586"/><circle cx="11" cy="11" r="2"/>` },
    { id: "polygon", key: "P", tip: "Polygon Roto (P) — Click vertices · Double-click or Enter to close",
      svg: `<polygon points="12 2 21 8.5 18 20 6 20 3 8.5"/>` },
    { id: "lasso", key: "L", tip: "Freehand Lasso (L) — Drag freehand selection loop",
      svg: `<path d="M7 22a5 5 0 0 1-2-4"/><path d="M3.3 14A6.8 6.8 0 0 1 2 10c0-4.4 4.5-8 10-8s10 3.6 10 8-4.5 8-10 8a12 12 0 0 1-5-1"/><circle cx="5" cy="16" r="2"/>` },
    { id: "rect", key: "R", tip: "Rectangle (R) — Drag box · Shift = square · Alt = from center",
      svg: `<rect x="3" y="4" width="18" height="16" rx="2"/>` },
    { id: "ellipse", key: "O", tip: "Ellipse (O) — Drag oval · Shift = circle · Alt = from center",
      svg: `<ellipse cx="12" cy="12" rx="9" ry="7"/>` },
    { id: "wand", key: "W", tip: "Magic Wand / Color Range (W) — Click color · Shift+Click multi-sample · Enter apply",
      svg: `<path d="M15 4V2"/><path d="M15 16v-2"/><path d="M8 9h2"/><path d="M20 9h2"/><path d="M17.8 11.8 19 13"/><path d="M15 9h.01"/><path d="M17.8 6.2 19 5"/><path d="m3 21 9-9"/><path d="M12.2 6.2 11 5"/>` },
    { id: "bucket", key: "G", tip: "Paint Bucket (G) — Flood-fill connected mask area",
      svg: `<path d="m19 11-8-8-8.6 8.6a2 2 0 0 0 0 2.8l5.2 5.2c.8.8 2 .8 2.8 0L19 11Z"/><path d="m5 2 5 5"/><path d="M2 13h15"/><path d="M22 20a2 2 0 1 1-4 0c0-1.6 1.7-2.4 2-4 .3 1.6 2 2.4 2 4Z"/>` },
    { id: "hand", key: "H", tip: "Hand / Pan (H) — Drag to pan · Space+Drag anytime · Wheel zoom",
      svg: `<path d="M18 11V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2"/><path d="M14 10V4a2 2 0 0 0-2-2 2 2 0 0 0-2 2v6"/><path d="M10 10.5V6a2 2 0 0 0-2-2 2 2 0 0 0-2 2v8"/><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.86-5.99-2.34l-3.6-3.6a2 2 0 0 1 2.83-2.82L7 15"/>` },
];

const OVERLAY_COLORS = [
    { hex: "rgb(225, 29, 72)", name: "C2C Crimson" },
    { hex: "rgb(239, 68, 68)", name: "Rubylith Red" },
    { hex: "rgb(34, 211, 238)", name: "VFX Cyan" },
    { hex: "rgb(16, 185, 129)", name: "Matte Green" },
    { hex: "rgb(255, 255, 255)", name: "Pure White" },
];

function mkEl(tag, cls = "", text = "") {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
}

function mkRangeControl(label, min, max, step, val, fmt, onChange) {
    const wrap = mkEl("div", "c2c-lms-field");
    const top = mkEl("div", "c2c-lms-field-top");
    const cap = mkEl("span", "", label);
    const valEl = mkEl("span", "c2c-lms-field-val", fmt(val));
    top.append(cap, valEl);
    const inp = document.createElement("input");
    inp.type = "range";
    inp.className = "c2c-lms-range";
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    inp.value = String(val);
    inp.addEventListener("input", () => {
        const v = Number(inp.value);
        valEl.textContent = fmt(v);
        onChange(v);
    });
    wrap.append(top, inp);
    return {
        wrap, inp, valEl,
        set(v) { inp.value = String(v); valEl.textContent = fmt(v); },
    };
}

// ── Main Full-Window Studio Entrypoint ───────────────────────────────────────────────────────

/**
 * Open the Full-Window VFX Mask Studio for a LoadImageC2C node.
 *
 * @param {object} opts
 * @param {string} opts.imageUrl        URL of the image currently loaded in LoadImageC2C
 * @param {string} opts.origImageUrl    URL of the original untouched unmasked image (optional, for clean RGB)
 * @param {string} opts.filename        Display filename
 * @param {boolean} opts.invertAlpha    LoadImageC2C invert_alpha flag (default true: mask = 1 - alpha)
 * @param {Function} opts.onSaved       async ({ uploadedRef, maskBytes, width, height, coverage }) => void
 */
export async function openLoadImageMaskStudio(opts) {
    ensureStudioStyles();
    const {
        imageUrl,
        origImageUrl = "",
        filename = "image.png",
        invertAlpha = true,
        onSaved,
    } = opts;

    // Load current image (for existing alpha/mask) and untouched RGB source (if separate)
    const loadImg = (url) => new Promise((resolve, reject) => {
        const im = new Image();
        im.crossOrigin = "anonymous";
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error(`Could not load image: ${url}`));
        im.src = url;
    });

    const curIm = await loadImg(imageUrl);
    const W = curIm.naturalWidth || 512;
    const H = curIm.naturalHeight || 512;

    // Extract untouched RGB bytes: prefer origImageUrl if same size so masked-alpha=0 areas keep 100% original RGB!
    let rgbIm = curIm;
    if (origImageUrl && origImageUrl !== imageUrl) {
        try {
            const oi = await loadImg(origImageUrl);
            if (oi.naturalWidth === W && oi.naturalHeight === H) rgbIm = oi;
        } catch (_e) { /* fall back to curIm */ }
    }

    const srcCanvas = document.createElement("canvas");
    srcCanvas.width = W; srcCanvas.height = H;
    const srcCtx = srcCanvas.getContext("2d", { willReadFrequently: true });
    srcCtx.drawImage(rgbIm, 0, 0, W, H);
    const srcRgba = srcCtx.getImageData(0, 0, W, H).data;

    // Extract initial mask from current image's alpha channel (if any non-opaque pixel exists)
    const curCanvas = document.createElement("canvas");
    curCanvas.width = W; curCanvas.height = H;
    const curCtx = curCanvas.getContext("2d", { willReadFrequently: true });
    curCtx.drawImage(curIm, 0, 0, W, H);
    const curRgba = curCtx.getImageData(0, 0, W, H).data;
    const initMask = new Uint8Array(W * H);
    let hasInitialAlpha = false;
    for (let p = 0, n = W * H; p < n; p++) {
        if (curRgba[p * 4 + 3] < 255) { hasInitialAlpha = true; break; }
    }
    if (hasInitialAlpha) {
        for (let p = 0, n = W * H; p < n; p++) {
            const a = curRgba[p * 4 + 3];
            initMask[p] = invertAlpha ? (255 - a) : a;
        }
    }

    // Also build opaque base image canvas for fast 60fps drawImage rendering
    const baseCanvas = document.createElement("canvas");
    baseCanvas.width = W; baseCanvas.height = H;
    const baseCtx = baseCanvas.getContext("2d");
    const baseImgData = baseCtx.createImageData(W, H);
    for (let i = 0; i < srcRgba.length; i += 4) {
        baseImgData.data[i] = srcRgba[i];
        baseImgData.data[i + 1] = srcRgba[i + 1];
        baseImgData.data[i + 2] = srcRgba[i + 2];
        baseImgData.data[i + 3] = 255;
    }
    baseCtx.putImageData(baseImgData, 0, 0);

    // Checkerboard tile pattern for Cutout view
    const chkTile = document.createElement("canvas");
    chkTile.width = 16; chkTile.height = 16;
    const chkCtx = chkTile.getContext("2d");
    chkCtx.fillStyle = "rgb(29, 26, 43)"; chkCtx.fillRect(0, 0, 16, 16);
    chkCtx.fillStyle = "rgb(43, 38, 64)"; chkCtx.fillRect(0, 0, 8, 8); chkCtx.fillRect(8, 8, 8, 8);

    // Working mask display canvas (updated only when merged mask changes!)
    const maskVisCanvas = document.createElement("canvas");
    maskVisCanvas.width = W; maskVisCanvas.height = H;
    const maskVisCtx = maskVisCanvas.getContext("2d");
    const maskVisImg = maskVisCtx.createImageData(W, H);

    // ── Studio State ─────────────────────────────────────────────────────────────────────────

    const editorId = `c2c_li_${Date.now().toString(16)}_${Math.random().toString(16).slice(2, 10)}`;
    const frameKey = (filename + String(W) + "x" + String(H)).split("").reduce((a, c) => ((a * 31 + c.charCodeAt(0)) >>> 0), 0x811c9dc5).toString(16).padStart(16, "0");

    let layerSeq = 1;
    const mkLayer = (name, data = null, blend = "add") => ({
        id: `L${layerSeq++}`,
        name,
        blend,
        opacity: 1.0,
        visible: true,
        data: data ? new Uint8Array(data) : new Uint8Array(W * H),
    });

    const st = {
        W, H,
        tool: "brush",
        boolMode: "add",
        viewMode: "overlay", // overlay | rubylith | matte | cutout | outline | split
        splitPos: 0.5,
        overlayHex: "rgb(225, 29, 72)",
        overlayOpacity: 0.55,
        showGrid: true,

        // Brush / Eraser / Refine
        brushSize: Math.max(12, Math.round(Math.min(W, H) * 0.04)),
        brushHardness: 0.80,
        brushOpacity: 1.0,
        pressureSize: false,
        pressureOpac: false,

        // Wand / Color Range / Bucket
        wandSpace: "lab",
        wandTol: 26,
        wandSoft: 12,
        wandContig: true,
        wandSamples: [],
        wandPreview: null,
        bucketTol: 18,

        // SAM
        samModel: "",
        samModels: [],
        samPoints: [], // [x, y, 1|0]
        samBox: null,  // [x0, y0, x1, y1]
        samPreview: null,
        samScore: null,
        samSeq: 0,
        samBusy: false,
        samImgSent: false,

        // Refine trimap band
        refineBand: null,
        refineBusy: false,

        // Bezier Pen / Polygon / Lasso / Shapes
        penPts: [],    // [{x, y, inX, inY, outX, outY}]
        polyPts: [],   // [{x, y}]
        lassoPts: [],  // [{x, y}]
        shapeDrag: null, // {x0, y0, x1, y1, shift, alt}

        // Morph / Edge Refiner preview
        morphGrow: 0,
        morphFeather: 0,
        morphHard: false,

        // Layers & Undo
        layers: [mkLayer("Base Mask", initMask, "add")],
        activeLayerIdx: 0,
        merged: new Uint8Array(initMask),
        undo: [],
        redo: [],

        // Viewport
        zoom: 1,
        panX: 0,
        panY: 0,
        spaceDown: false,
        altDown: false,
        cursorImg: null, // {x, y}
        draggingSplit: false,
        panDrag: null,
        painting: false,
        lastPt: null,
        samDragStart: null,
        penDraggingHandle: false,
        dirtyVis: true,
        closed: false,
        raf: 0,
        saving: false,
    };

    const activeLayer = () => st.layers[Math.max(0, Math.min(st.layers.length - 1, st.activeLayerIdx))];

    function snapshotLayers() {
        return {
            activeLayerIdx: st.activeLayerIdx,
            layers: st.layers.map((l) => ({ ...l, data: new Uint8Array(l.data) })),
        };
    }

    function pushUndo() {
        st.undo.push(snapshotLayers());
        if (st.undo.length > MAX_UNDO) st.undo.shift();
        st.redo.length = 0;
        syncUndoBtns();
    }

    function doUndo() {
        if (!st.undo.length) return;
        st.redo.push(snapshotLayers());
        const prev = st.undo.pop();
        st.layers = prev.layers;
        st.activeLayerIdx = prev.activeLayerIdx;
        recomputeMerged();
        renderLayersList();
        syncUndoBtns();
        toast("Undo");
    }

    function doRedo() {
        if (!st.redo.length) return;
        st.undo.push(snapshotLayers());
        const next = st.redo.pop();
        st.layers = next.layers;
        st.activeLayerIdx = next.activeLayerIdx;
        recomputeMerged();
        renderLayersList();
        syncUndoBtns();
        toast("Redo");
    }

    function recomputeMerged() {
        const out = st.merged;
        out.fill(0);
        let hasAny = false;
        for (const l of st.layers) {
            if (!l.visible || l.opacity <= 0) continue;
            if (!hasAny && l.blend === "add") {
                const op = l.opacity;
                if (op >= 0.999) out.set(l.data);
                else for (let i = 0; i < out.length; i++) out[i] = Math.round(l.data[i] * op);
                hasAny = true;
            } else {
                applyBoolean(out, l.data, l.blend, l.opacity);
                hasAny = true;
            }
        }
        st.dirtyVis = true;
        updateCoverage();
        requestDraw();
    }

    // ── Build Full-Window DOM ────────────────────────────────────────────────────────────────

    const root = mkEl("div", "c2c-lms-root");
    root.setAttribute("role", "dialog");
    root.setAttribute("aria-modal", "true");
    root.setAttribute("aria-label", "C2C Full-Window VFX Mask Studio");

    // Top Header Bar
    const topBar = mkEl("div", "c2c-lms-top");
    const brand = mkEl("div", "c2c-lms-brand");
    brand.append(mkEl("span", "c2c-lms-brand-dot"), document.createTextNode("C2C Mask Studio"));
    const metaEl = mkEl("span", "c2c-lms-meta", `${filename} · ${W}×${H}`);
    metaEl.title = `${filename} (${W}×${H})`;
    const covEl = mkEl("span", "c2c-lms-cov", "Mask 0.0%");

    const btnUndo = mkEl("button", "c2c-lms-btn", "↶ Undo");
    btnUndo.type = "button"; btnUndo.title = "Undo (Ctrl+Z)";
    btnUndo.onclick = doUndo;
    const btnRedo = mkEl("button", "c2c-lms-btn", "↷ Redo");
    btnRedo.type = "button"; btnRedo.title = "Redo (Ctrl+Y)";
    btnRedo.onclick = doRedo;

    const viewSeg = mkEl("div", "c2c-lms-seg");
    const viewBtns = new Map();
    for (const [id, label] of [
        ["overlay", "Overlay"], ["rubylith", "Rubylith"], ["matte", "Matte"],
        ["cutout", "Cutout"], ["outline", "Outline"], ["split", "Split A/B"],
    ]) {
        const b = mkEl("button", "", label);
        b.type = "button";
        b.onclick = () => { st.viewMode = id; st.dirtyVis = true; syncViewBtns(); requestDraw(); };
        viewSeg.appendChild(b);
        viewBtns.set(id, b);
    }

    const btnFit = mkEl("button", "c2c-lms-btn", "Fit");
    btnFit.type = "button"; btnFit.title = "Fit to viewport (F)";
    btnFit.onclick = () => fitView();
    const btn100 = mkEl("button", "c2c-lms-btn", "100%");
    btn100.type = "button"; btn100.title = "Actual pixels (1)";
    btn100.onclick = () => zoomTo(1);

    const btnCancel = mkEl("button", "c2c-lms-btn", "Cancel");
    btnCancel.type = "button"; btnCancel.title = "Close without saving (Esc)";
    const btnSave = mkEl("button", "c2c-lms-btn c2c-lms-btn--pri", "✓ Apply & Save Mask");
    btnSave.type = "button"; btnSave.title = "Save lossless straight-alpha mask to LoadImageC2C (Enter)";

    topBar.append(
        brand, metaEl, covEl, mkEl("div", "c2c-lms-sep"),
        btnUndo, btnRedo, mkEl("div", "c2c-lms-sep"),
        viewSeg, btnFit, btn100, mkEl("div", "c2c-lms-spacer"),
        btnCancel, btnSave,
    );

    // Body: Left Dock + Center Stage + Right Inspector Rail
    const body = mkEl("div", "c2c-lms-body");
    const dock = mkEl("div", "c2c-lms-dock");
    const toolBtns = new Map();
    for (const td of TOOL_DEFS) {
        const b = mkEl("button", "c2c-lms-tool");
        b.type = "button";
        b.title = td.tip;
        b.innerHTML = `<svg viewBox="0 0 24 24">${td.svg}</svg><kbd>${td.key}</kbd>`;
        b.onclick = () => setTool(td.id);
        dock.appendChild(b);
        toolBtns.set(td.id, b);
    }

    const stage = mkEl("div", "c2c-lms-stage");
    const canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    const toastEl = mkEl("div", "c2c-lms-toast");
    const hud = mkEl("div", "c2c-lms-hud");
    const hudLeft = mkEl("div", "c2c-lms-hud-pill");
    const hudSwatch = mkEl("span", "c2c-lms-swatch");
    const hudPx = mkEl("span", "", "X:— Y:— · RGB — · Mask —");
    hudLeft.append(hudSwatch, hudPx);
    const hudRight = mkEl("div", "c2c-lms-hud-pill", "100% · Space+Drag Pan · Wheel Zoom · [ ] Brush");
    hud.append(hudLeft, hudRight);
    stage.append(canvas, toastEl, hud);

    const rail = mkEl("div", "c2c-lms-rail");

    // Card 1: Boolean Mode
    const boolCard = mkEl("div", "c2c-lms-card");
    boolCard.appendChild(mkEl("div", "c2c-lms-card-h", "Mask Mode"));
    const boolSeg = mkEl("div", "c2c-lms-seg");
    boolSeg.style.width = "100%";
    const boolBtns = new Map();
    for (const [m, lbl] of [["add", "+ Add"], ["subtract", "− Subtract"], ["intersect", "∩ Intersect"]]) {
        const b = mkEl("button", "", lbl);
        b.type = "button";
        b.style.flex = "1 1 0";
        b.onclick = () => { st.boolMode = m; syncBoolBtns(); };
        boolSeg.appendChild(b);
        boolBtns.set(m, b);
    }
    boolCard.appendChild(boolSeg);

    // Card 2: Contextual Tool Options
    const toolCard = mkEl("div", "c2c-lms-card");
    const toolCardTitle = mkEl("div", "c2c-lms-card-h", "Brush Settings");
    const toolCardBody = mkEl("div", "");
    toolCardBody.style.cssText = "display:flex;flex-direction:column;gap:8px;";
    toolCard.append(toolCardTitle, toolCardBody);

    // Brush/Eraser/Refine sub-panel
    const brushPanel = mkEl("div", "");
    brushPanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const ctlSize = mkRangeControl("Brush Size", 1, 512, 1, st.brushSize, (v) => `${v | 0} px`, (v) => { st.brushSize = v; requestDraw(); });
    const ctlHard = mkRangeControl("Hardness", 0, 1, 0.01, st.brushHardness, (v) => `${Math.round(v * 100)}%`, (v) => { st.brushHardness = v; });
    const ctlOpac = mkRangeControl("Opacity", 0.05, 1, 0.01, st.brushOpacity, (v) => `${Math.round(v * 100)}%`, (v) => { st.brushOpacity = v; });
    const presRow = mkEl("div", "c2c-lms-row");
    const mkChk = (lbl, init, fn) => {
        const l = mkEl("label", "c2c-lms-chk");
        const i = document.createElement("input");
        i.type = "checkbox"; i.checked = init;
        i.onchange = () => fn(i.checked);
        l.append(i, document.createTextNode(lbl));
        return l;
    };
    presRow.append(
        mkChk("Pen→Size", false, (v) => { st.pressureSize = v; }),
        mkChk("Pen→Opac", false, (v) => { st.pressureOpac = v; }),
    );
    brushPanel.append(ctlSize.wrap, ctlHard.wrap, ctlOpac.wrap, presRow);

    // SAM sub-panel
    const samPanel = mkEl("div", "");
    samPanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const samSel = mkEl("select", "c2c-lms-sel");
    samSel.onchange = () => { st.samModel = samSel.value; st.samImgSent = false; if (st.samPoints.length || st.samBox) runSam(); };
    const samHint = mkEl("div", "", "Click +keep · Alt/Right-click −exclude · Drag box");
    samHint.style.cssText = "font-size:11px;color:var(--cu-ink-dim);";
    const samBtns = mkEl("div", "c2c-lms-grid2");
    const btnSamApply = mkEl("button", "c2c-lms-btn c2c-lms-btn--pri", "Apply SAM");
    btnSamApply.type = "button";
    btnSamApply.onclick = commitSam;
    const btnSamClear = mkEl("button", "c2c-lms-btn", "Clear Pts");
    btnSamClear.type = "button";
    btnSamClear.onclick = clearSam;
    samBtns.append(btnSamApply, btnSamClear);
    samPanel.append(samSel, samHint, samBtns);

    // Wand / Color Range sub-panel
    const wandPanel = mkEl("div", "");
    wandPanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const spaceSel = mkEl("select", "c2c-lms-sel");
    for (const [v, t] of [["lab", "CIE L*a*b* (Perceptual Skin/VFX)"], ["hsv", "HSV (Hue/Sat Separation)"], ["rgb", "Linear RGB Distance"]]) {
        const o = document.createElement("option"); o.value = v; o.textContent = t; spaceSel.appendChild(o);
    }
    spaceSel.onchange = () => { st.wandSpace = spaceSel.value; recomputeWand(); };
    const ctlWTol = mkRangeControl("Tolerance", 1, 180, 1, st.wandTol, (v) => `${v | 0}`, (v) => { st.wandTol = v; recomputeWand(); });
    const ctlWSoft = mkRangeControl("Edge Softness", 0, 100, 1, st.wandSoft, (v) => `${v | 0}`, (v) => { st.wandSoft = v; recomputeWand(); });
    const chkContig = mkChk("Contiguous Flood-Fill", true, (v) => { st.wandContig = v; recomputeWand(); });
    const wandBtns = mkEl("div", "c2c-lms-grid2");
    const btnWandApply = mkEl("button", "c2c-lms-btn c2c-lms-btn--pri", "Apply Color");
    btnWandApply.type = "button"; btnWandApply.onclick = commitWand;
    const btnWandClear = mkEl("button", "c2c-lms-btn", "Clear");
    btnWandClear.type = "button"; btnWandClear.onclick = () => { st.wandSamples = []; st.wandPreview = null; st.dirtyVis = true; requestDraw(); };
    wandBtns.append(btnWandApply, btnWandClear);
    wandPanel.append(spaceSel, ctlWTol.wrap, ctlWSoft.wrap, chkContig, wandBtns);

    // Bucket sub-panel
    const bucketPanel = mkEl("div", "");
    bucketPanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const ctlBTol = mkRangeControl("Fill Tolerance", 0, 255, 1, st.bucketTol, (v) => `${v | 0}`, (v) => { st.bucketTol = v; });
    bucketPanel.append(ctlBTol.wrap);

    // Pen / Polygon sub-panel
    const penPanel = mkEl("div", "");
    penPanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const penHint = mkEl("div", "", "Click corner · Drag for Bezier handles · Click first node or press Enter to commit · Backspace undo pt");
    penHint.style.cssText = "font-size:11px;color:var(--cu-ink-dim);line-height:1.4;";
    const penBtns = mkEl("div", "c2c-lms-grid2");
    const btnPenCommit = mkEl("button", "c2c-lms-btn c2c-lms-btn--pri", "Commit Path");
    btnPenCommit.type = "button"; btnPenCommit.onclick = () => { if (st.tool === "pen") commitPen(); else commitPoly(); };
    const btnPenClear = mkEl("button", "c2c-lms-btn", "Clear Path");
    btnPenClear.type = "button"; btnPenClear.onclick = () => { st.penPts = []; st.polyPts = []; requestDraw(); };
    penBtns.append(btnPenCommit, btnPenClear);
    penPanel.append(penHint, penBtns);

    // Refine sub-panel
    const refinePanel = mkEl("div", "");
    refinePanel.style.cssText = "display:flex;flex-direction:column;gap:7px;";
    const refHint = mkEl("div", "", "Paint across hair, fur, or semi-transparent boundaries and release to run neural edge matting.");
    refHint.style.cssText = "font-size:11px;color:var(--cu-ink-dim);line-height:1.4;";
    refinePanel.append(refHint);

    // Card 3: Mask Refine & Quick Ops (AusBoss + Pixaroma + Nuke)
    const opsCard = mkEl("div", "c2c-lms-card");
    opsCard.appendChild(mkEl("div", "c2c-lms-card-h", "Refine & Operations"));
    const quickGrid = mkEl("div", "c2c-lms-grid2");
    const mkOpBtn = (lbl, fn, cls = "c2c-lms-btn") => {
        const b = mkEl("button", cls, lbl); b.type = "button"; b.onclick = fn; return b;
    };
    quickGrid.append(
        mkOpBtn("Invert", () => {
            pushUndo();
            const d = activeLayer().data;
            for (let i = 0; i < d.length; i++) d[i] = 255 - d[i];
            recomputeMerged(); toast("Inverted active layer");
        }),
        mkOpBtn("Fill Holes", () => {
            pushUndo();
            const l = activeLayer();
            l.data = fillHolesMask(l.data, W, H);
            recomputeMerged(); toast("Filled interior holes");
        }),
        mkOpBtn("Fill All", () => {
            pushUndo();
            activeLayer().data.fill(255);
            recomputeMerged(); toast("Filled layer 100%");
        }),
        mkOpBtn("Clear Layer", () => {
            pushUndo();
            activeLayer().data.fill(0);
            recomputeMerged(); toast("Cleared active layer");
        }, "c2c-lms-btn c2c-lms-btn--danger"),
    );
    const ctlGrow = mkRangeControl("Grow / Shrink", -64, 64, 1, 0, (v) => `${v > 0 ? "+" : ""}${v | 0} px`, (v) => { st.morphGrow = v; });
    const ctlFeather = mkRangeControl("Feather Blur", 0, 64, 1, 0, (v) => `${v | 0} px`, (v) => { st.morphFeather = v; });
    const chkHard = mkChk("Hard Binary Cut (Threshold 50%)", false, (v) => { st.morphHard = v; });
    const btnApplyMorph = mkEl("button", "c2c-lms-btn c2c-lms-btn--pri", "Apply Edge Refine");
    btnApplyMorph.type = "button";
    btnApplyMorph.onclick = () => {
        if (st.morphGrow === 0 && st.morphFeather === 0 && !st.morphHard) {
            toast("Set Grow/Shrink, Feather, or Hard Binary first");
            return;
        }
        pushUndo();
        const l = activeLayer();
        let d = new Uint8Array(l.data);
        if (st.morphGrow !== 0) d = morphMask(d, W, H, st.morphGrow);
        if (st.morphFeather > 0) d = blurMask(d, W, H, st.morphFeather);
        if (st.morphHard) { for (let i = 0; i < d.length; i++) d[i] = d[i] >= 128 ? 255 : 0; }
        l.data = d;
        st.morphGrow = 0; st.morphFeather = 0;
        ctlGrow.set(0); ctlFeather.set(0);
        recomputeMerged();
        toast("Edge refinement applied");
    };
    const ioGrid = mkEl("div", "c2c-lms-grid2");
    const importInp = document.createElement("input");
    importInp.type = "file"; importInp.accept = "image/png,image/webp,image/jpeg"; importInp.hidden = true;
    importInp.onchange = async () => {
        const f = importInp.files?.[0];
        importInp.value = "";
        if (!f) return;
        try {
            const bm = await createImageBitmap(f);
            const c = document.createElement("canvas"); c.width = W; c.height = H;
            const cx = c.getContext("2d"); cx.drawImage(bm, 0, 0, W, H); bm.close?.();
            const id = cx.getImageData(0, 0, W, H).data;
            pushUndo();
            const d = activeLayer().data;
            for (let p = 0, n = W * H; p < n; p++) d[p] = Math.round(0.299 * id[p * 4] + 0.587 * id[p * 4 + 1] + 0.114 * id[p * 4 + 2]);
            recomputeMerged();
            toast(`Imported mask: ${f.name}`);
        } catch (err) { toast(`Import failed: ${err.message}`); }
    };
    ioGrid.append(
        mkOpBtn("Import Mask", () => importInp.click()),
        mkOpBtn("Export PNG", async () => {
            const blob = await encodeGrayPng(st.merged, W, H);
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url; a.download = `${filename.replace(/\.[^.]+$/, "")}_mask.png`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
            toast("Exported 8-bit mask PNG");
        }),
    );
    opsCard.append(quickGrid, ctlGrow.wrap, ctlFeather.wrap, chkHard, btnApplyMorph, ioGrid, importInp);

    // Card 4: Multi-Layer Stack
    const layerCard = mkEl("div", "c2c-lms-card");
    const layerHead = mkEl("div", "c2c-lms-card-h");
    layerHead.appendChild(mkEl("span", "", "Mask Layers"));
    const layerActions = mkEl("div", "c2c-lms-row");
    const btnAddL = mkEl("button", "c2c-lms-btn", "+ Add");
    btnAddL.style.height = "22px"; btnAddL.style.padding = "0 7px";
    btnAddL.type = "button";
    btnAddL.onclick = () => {
        pushUndo();
        st.layers.push(mkLayer(`Layer ${layerSeq}`, null, st.boolMode));
        st.activeLayerIdx = st.layers.length - 1;
        renderLayersList(); recomputeMerged();
    };
    const btnFlatL = mkEl("button", "c2c-lms-btn", "Flatten");
    btnFlatL.style.height = "22px"; btnFlatL.style.padding = "0 7px";
    btnFlatL.type = "button";
    btnFlatL.onclick = () => {
        if (st.layers.length <= 1) return;
        pushUndo();
        st.layers = [mkLayer("Merged Mask", st.merged, "add")];
        st.activeLayerIdx = 0;
        renderLayersList(); recomputeMerged(); toast("Flattened mask stack");
    };
    layerActions.append(btnAddL, btnFlatL);
    layerHead.appendChild(layerActions);
    const layersList = mkEl("div", "c2c-lms-layers");
    const ctlLayerOpac = mkRangeControl("Layer Opacity", 0, 1, 0.01, 1, (v) => `${Math.round(v * 100)}%`, (v) => {
        activeLayer().opacity = v; recomputeMerged();
    });
    layerCard.append(layerHead, layersList, ctlLayerOpac.wrap);

    // Card 5: Overlay Display
    const dispCard = mkEl("div", "c2c-lms-card");
    dispCard.appendChild(mkEl("div", "c2c-lms-card-h", "Display & Overlay"));
    const colRow = mkEl("div", "c2c-lms-colors");
    const colBtns = new Map();
    for (const oc of OVERLAY_COLORS) {
        const b = mkEl("button", "c2c-lms-col");
        b.type = "button"; b.title = oc.name; b.style.background = oc.hex;
        b.onclick = () => { st.overlayHex = oc.hex; st.dirtyVis = true; syncColorBtns(); requestDraw(); };
        colRow.appendChild(b); colBtns.set(oc.hex, b);
    }
    const ctlDispOpac = mkRangeControl("Overlay Opacity", 0.1, 1, 0.02, st.overlayOpacity, (v) => `${Math.round(v * 100)}%`, (v) => {
        st.overlayOpacity = v; st.dirtyVis = true; requestDraw();
    });
    const chkGrid = mkChk("Nuke Pixel Grid (>=600%)", true, (v) => { st.showGrid = v; requestDraw(); });
    dispCard.append(colRow, ctlDispOpac.wrap, chkGrid);

    rail.append(boolCard, toolCard, opsCard, layerCard, dispCard);
    body.append(dock, stage, rail);
    root.append(topBar, body);
    document.body.appendChild(root);

    // ── Toast & UI Sync Helpers ──────────────────────────────────────────────────────────────

    let toastTimer = 0;
    function toast(msg) {
        toastEl.textContent = msg;
        toastEl.classList.add("is-on");
        clearTimeout(toastTimer);
        toastTimer = setTimeout(() => toastEl.classList.remove("is-on"), 1900);
    }

    function updateCoverage() {
        let sum = 0;
        for (let i = 0, n = st.merged.length; i < n; i++) sum += st.merged[i];
        const pct = (sum / (st.merged.length * 255)) * 100;
        covEl.textContent = `Mask ${pct.toFixed(1)}%`;
        return pct;
    }

    function syncUndoBtns() {
        btnUndo.disabled = st.undo.length === 0;
        btnRedo.disabled = st.redo.length === 0;
        btnUndo.textContent = st.undo.length ? `↶ Undo (${st.undo.length})` : "↶ Undo";
        btnRedo.textContent = st.redo.length ? `↷ Redo (${st.redo.length})` : "↷ Redo";
    }

    function syncViewBtns() {
        for (const [id, b] of viewBtns) b.classList.toggle("is-on", id === st.viewMode);
    }

    function syncBoolBtns() {
        for (const [id, b] of boolBtns) b.classList.toggle("is-on", id === st.boolMode);
    }

    function syncColorBtns() {
        for (const [hex, b] of colBtns) b.classList.toggle("is-on", hex === st.overlayHex);
    }

    function setTool(id) {
        st.tool = id;
        for (const [tid, b] of toolBtns) b.classList.toggle("is-on", tid === id);
        toolCardBody.textContent = "";
        if (id === "brush" || id === "eraser") {
            toolCardTitle.textContent = id === "brush" ? "Brush Settings" : "Eraser Settings";
            if (ctlSize.wrap.parentNode !== brushPanel) brushPanel.prepend(ctlSize.wrap);
            toolCardBody.appendChild(brushPanel);
        } else if (id === "sam") {
            toolCardTitle.textContent = "AI Smart Select (SAM)";
            toolCardBody.appendChild(samPanel);
            loadSamModels();
        } else if (id === "refine") {
            toolCardTitle.textContent = "AI Edge Matte Refine";
            toolCardBody.append(ctlSize.wrap, refinePanel);
        } else if (id === "wand") {
            toolCardTitle.textContent = "Magic Wand / Color Range";
            toolCardBody.appendChild(wandPanel);
        } else if (id === "bucket") {
            toolCardTitle.textContent = "Paint Bucket";
            toolCardBody.appendChild(bucketPanel);
        } else if (id === "pen" || id === "polygon") {
            toolCardTitle.textContent = id === "pen" ? "Bezier Pen / Spline" : "Polygon Roto";
            toolCardBody.appendChild(penPanel);
        } else {
            toolCardTitle.textContent = id === "hand" ? "Pan & Zoom" : `${id[0].toUpperCase() + id.slice(1)} Tool`;
            const hint = mkEl("div", "", id === "hand"
                ? "Drag to pan · Mouse wheel to zoom up to 3200%."
                : "Drag on canvas to draw selection. Hold Alt to invert Add/Subtract.");
            hint.style.cssText = "font-size:11px;color:var(--cu-ink-dim);line-height:1.4;";
            toolCardBody.appendChild(hint);
        }
        canvas.style.cursor = id === "hand" ? "grab" : (id === "brush" || id === "eraser" || id === "refine") ? "none" : "crosshair";
        requestDraw();
    }

    function renderLayersList() {
        layersList.textContent = "";
        for (let idx = st.layers.length - 1; idx >= 0; idx--) {
            const l = st.layers[idx];
            const row = mkEl("div", "c2c-lms-layer" + (idx === st.activeLayerIdx ? " is-on" : ""));
            row.onclick = () => {
                st.activeLayerIdx = idx;
                ctlLayerOpac.set(l.opacity);
                renderLayersList();
            };
            const eye = mkEl("button", "c2c-lms-layer-btn", l.visible ? "👁" : "⊘");
            eye.type = "button"; eye.title = "Toggle visibility";
            eye.onclick = (e) => { e.stopPropagation(); l.visible = !l.visible; renderLayersList(); recomputeMerged(); };
            const nm = mkEl("span", "c2c-lms-layer-name", l.name);
            nm.ondblclick = (e) => {
                e.stopPropagation();
                const nn = prompt("Layer name:", l.name);
                if (nn && nn.trim()) { l.name = nn.trim(); renderLayersList(); }
            };
            const bl = mkEl("button", "c2c-lms-layer-btn", l.blend === "add" ? "+" : l.blend === "subtract" ? "−" : "∩");
            bl.type = "button"; bl.title = `Blend: ${l.blend} (click to cycle)`;
            bl.onclick = (e) => {
                e.stopPropagation();
                const order = ["add", "subtract", "intersect"];
                l.blend = order[(order.indexOf(l.blend) + 1) % order.length];
                renderLayersList(); recomputeMerged();
            };
            const del = mkEl("button", "c2c-lms-layer-btn", "×");
            del.type = "button"; del.title = "Delete layer";
            del.disabled = st.layers.length <= 1;
            del.onclick = (e) => {
                e.stopPropagation();
                if (st.layers.length <= 1) return;
                pushUndo();
                st.layers.splice(idx, 1);
                st.activeLayerIdx = Math.min(st.activeLayerIdx, st.layers.length - 1);
                renderLayersList(); recomputeMerged();
            };
            row.append(eye, nm, bl, del);
            layersList.appendChild(row);
        }
        ctlLayerOpac.set(activeLayer().opacity);
    }

    // ── SAM & AI Refine Backend Integration (Uses Existing /c2c/image_mask_editor/*) ─────────

    let samModelsLoaded = false;
    async function loadSamModels() {
        if (samModelsLoaded) return;
        samModelsLoaded = true;
        try {
            const j = await imeApi.samModels();
            const list = j?.models || [];
            st.samModels = list;
            samSel.textContent = "";
            for (const m of list) {
                const id = typeof m === "string" ? m : (m.id || m.name);
                const lbl = typeof m === "string" ? m : (m.label || m.name || id);
                const o = document.createElement("option");
                o.value = id; o.textContent = lbl;
                samSel.appendChild(o);
            }
            st.samModel = j?.default || (samSel.options[0]?.value || "grabcut");
            samSel.value = st.samModel;
        } catch (_e) {
            samSel.textContent = "";
            const o = document.createElement("option"); o.value = "grabcut"; o.textContent = "GrabCut (Instant Local)";
            samSel.appendChild(o);
            st.samModel = "grabcut";
        }
    }

    function getSamScaledDims() {
        const s = Math.min(1, SAM_MAX_DIM / Math.max(W, H));
        return { sw: Math.max(16, Math.round(W * s)), sh: Math.max(16, Math.round(H * s)), scale: s };
    }

    async function makeScaledImagePng(sw, sh) {
        const c = document.createElement("canvas");
        c.width = sw; c.height = sh;
        c.getContext("2d").drawImage(baseCanvas, 0, 0, sw, sh);
        return new Promise((res) => c.toBlob(res, "image/png"));
    }

    function resampleMaskU8(src, sw, sh, dw, dh) {
        if (sw === dw && sh === dh) return new Uint8Array(src);
        const sc = document.createElement("canvas"); sc.width = sw; sc.height = sh;
        const scx = sc.getContext("2d");
        const sid = scx.createImageData(sw, sh);
        for (let i = 0; i < src.length; i++) {
            const v = src[i];
            sid.data[i * 4] = v; sid.data[i * 4 + 1] = v; sid.data[i * 4 + 2] = v; sid.data[i * 4 + 3] = 255;
        }
        scx.putImageData(sid, 0, 0);
        const dc = document.createElement("canvas"); dc.width = dw; dc.height = dh;
        const dcx = dc.getContext("2d");
        dcx.imageSmoothingEnabled = true;
        dcx.drawImage(sc, 0, 0, dw, dh);
        const did = dcx.getImageData(0, 0, dw, dh).data;
        const out = new Uint8Array(dw * dh);
        for (let i = 0; i < out.length; i++) out[i] = did[i * 4];
        return out;
    }

    async function runSam() {
        if (!st.samPoints.length && !st.samBox) return;
        await loadSamModels();
        const { sw, sh, scale } = getSamScaledDims();
        const seq = ++st.samSeq;
        st.samBusy = true;
        toast("SAM predicting…");
        const pts = st.samPoints.map(([x, y, lab]) => [
            Math.max(0, Math.min(sw - 1, x * scale)),
            Math.max(0, Math.min(sh - 1, y * scale)),
            lab,
        ]);
        const box = st.samBox ? [
            Math.max(0, Math.min(sw - 1, st.samBox[0] * scale)),
            Math.max(0, Math.min(sh - 1, st.samBox[1] * scale)),
            Math.max(0, Math.min(sw - 1, st.samBox[2] * scale)),
            Math.max(0, Math.min(sh - 1, st.samBox[3] * scale)),
        ] : null;
        const meta = {
            editor_id: editorId,
            frame_key: frameKey,
            seq,
            width: sw,
            height: sh,
            model: st.samModel || "grabcut",
            points: pts,
            box,
        };
        try {
            let res;
            try {
                res = await imeApi.samPredict(meta, st.samImgSent ? null : await makeScaledImagePng(sw, sh));
                st.samImgSent = true;
            } catch (err) {
                if (err?.needImage) {
                    res = await imeApi.samPredict(meta, await makeScaledImagePng(sw, sh));
                    st.samImgSent = true;
                } else {
                    throw err;
                }
            }
            if (seq !== st.samSeq || st.closed) return;
            st.samPreview = resampleMaskU8(res.mask, res.width, res.height, W, H);
            st.samScore = res.score;
            st.dirtyVis = true;
            toast(`SAM ready (score ${(res.score * 100).toFixed(0)}%) — Enter to apply`);
            requestDraw();
        } catch (err) {
            if (!err?.superseded) toast(`SAM: ${err?.message || err}`);
        } finally {
            st.samBusy = false;
        }
    }

    function commitSam() {
        if (!st.samPreview) { toast("Place a SAM point or box first"); return; }
        pushUndo();
        applyBoolean(activeLayer().data, st.samPreview, st.boolMode, 1);
        clearSam();
        recomputeMerged();
        toast("SAM selection committed");
    }

    function clearSam() {
        st.samPoints = [];
        st.samBox = null;
        st.samPreview = null;
        st.samScore = null;
        st.dirtyVis = true;
        requestDraw();
    }

    async function runEdgeRefine() {
        if (!st.refineBand) return;
        const { sw, sh } = getSamScaledDims();
        st.refineBusy = true;
        toast("Refining hair/matte edge…");
        try {
            const imgBlob = await makeScaledImagePng(sw, sh);
            const curScaled = resampleMaskU8(activeLayer().data, W, H, sw, sh);
            const bandScaled = resampleMaskU8(st.refineBand, W, H, sw, sh);
            const maskBlob = await encodeGrayPng(curScaled, sw, sh);
            const bandBlob = await encodeGrayPng(bandScaled, sw, sh);
            const meta = { editor_id: editorId, frame_key: frameKey, seq: ++st.samSeq, width: sw, height: sh };
            const outBlob = await imeApi.refine(meta, imgBlob, maskBlob, bandBlob);
            const bm = await createImageBitmap(outBlob);
            const c = document.createElement("canvas"); c.width = W; c.height = H;
            const cx = c.getContext("2d"); cx.drawImage(bm, 0, 0, W, H); bm.close?.();
            const d = cx.getImageData(0, 0, W, H).data;
            pushUndo();
            const dst = activeLayer().data;
            for (let p = 0, n = W * H; p < n; p++) {
                if (st.refineBand[p] > 16) dst[p] = d[p * 4];
            }
            st.refineBand = null;
            recomputeMerged();
            toast("Edge matte refined");
        } catch (err) {
            st.refineBand = null;
            toast(`Edge refine: ${err?.message || err}`);
            requestDraw();
        } finally {
            st.refineBusy = false;
        }
    }

    // ── Wand / Color Range ───────────────────────────────────────────────────────────────────

    function recomputeWand() {
        if (!st.wandSamples.length) return;
        st.wandPreview = computeColorMask(srcRgba, W, H, st.wandSamples, st.wandSpace, st.wandTol, st.wandSoft, st.wandContig);
        st.dirtyVis = true;
        requestDraw();
    }

    function commitWand() {
        if (!st.wandPreview) { toast("Click a color on the image first"); return; }
        pushUndo();
        applyBoolean(activeLayer().data, st.wandPreview, st.boolMode, 1);
        st.wandSamples = [];
        st.wandPreview = null;
        recomputeMerged();
        toast("Color selection applied");
    }

    // ── Rasterize Shapes, Lasso, Polygon & Cubic Bezier Pen ──────────────────────────────────

    function rasterizeAndCommit(drawPathFn, invertOverride = false) {
        const c = document.createElement("canvas");
        c.width = W; c.height = H;
        const cx = c.getContext("2d");
        cx.fillStyle = "rgb(255, 255, 255)";
        drawPathFn(cx);
        cx.fill();
        const id = cx.getImageData(0, 0, W, H).data;
        const sel = new Uint8Array(W * H);
        for (let p = 0, n = W * H; p < n; p++) sel[p] = id[p * 4 + 3];
        pushUndo();
        let mode = st.boolMode;
        if (invertOverride) mode = mode === "subtract" ? "add" : "subtract";
        applyBoolean(activeLayer().data, sel, mode, 1);
        recomputeMerged();
    }

    function commitPen() {
        if (st.penPts.length < 3) { st.penPts = []; requestDraw(); return; }
        const pts = st.penPts;
        rasterizeAndCommit((cx) => {
            cx.beginPath();
            cx.moveTo(pts[0].x, pts[0].y);
            for (let i = 0; i < pts.length; i++) {
                const a = pts[i], b = pts[(i + 1) % pts.length];
                cx.bezierCurveTo(a.outX, a.outY, b.inX, b.inY, b.x, b.y);
            }
            cx.closePath();
        }, st.altDown);
        st.penPts = [];
        toast("Bezier spline committed");
    }

    function commitPoly() {
        if (st.polyPts.length < 3) { st.polyPts = []; requestDraw(); return; }
        const pts = st.polyPts;
        rasterizeAndCommit((cx) => {
            cx.beginPath();
            cx.moveTo(pts[0].x, pts[0].y);
            for (let i = 1; i < pts.length; i++) cx.lineTo(pts[i].x, pts[i].y);
            cx.closePath();
        }, st.altDown);
        st.polyPts = [];
        toast("Polygon committed");
    }

    // ── Feathered Brush / Eraser / Refine Stamp Kernel ───────────────────────────────────────

    function dab(target, cx, cy, radius, hardness, opacity, erase) {
        const r = Math.max(0.5, radius);
        const x0 = Math.max(0, Math.floor(cx - r - 1));
        const y0 = Math.max(0, Math.floor(cy - r - 1));
        const x1 = Math.min(W - 1, Math.ceil(cx + r + 1));
        const y1 = Math.min(H - 1, Math.ceil(cy + r + 1));
        const hardR = r * Math.max(0, Math.min(0.995, hardness));
        const span = Math.max(0.5, r - hardR);
        const r2 = r * r;
        for (let y = y0; y <= y1; y++) {
            const dy = y - cy;
            const row = y * W;
            for (let x = x0; x <= x1; x++) {
                const dx = x - cx;
                const d2 = dx * dx + dy * dy;
                if (d2 > r2) continue;
                const d = Math.sqrt(d2);
                let fall = d <= hardR ? 1 : (1 - (d - hardR) / span);
                fall = fall * fall * (3 - 2 * fall); // smoothstep falloff
                const w = fall * opacity;
                if (w <= 0) continue;
                const p = row + x;
                const cur = target[p];
                if (erase) {
                    const nv = Math.round(cur * (1 - w));
                    if (nv < cur) target[p] = nv;
                } else {
                    const nv = Math.round(cur + (255 - cur) * w);
                    if (nv > cur) target[p] = nv;
                }
            }
        }
    }

    function paintSegment(target, x0, y0, x1, y1, radius, hardness, opacity, erase) {
        const dist = Math.hypot(x1 - x0, y1 - y0);
        const step = Math.max(1, radius * 0.22);
        const n = Math.max(1, Math.ceil(dist / step));
        for (let i = 0; i <= n; i++) {
            const t = i / n;
            dab(target, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, radius, hardness, opacity, erase);
        }
    }

    // ── Viewport Math & 60fps Renderer ───────────────────────────────────────────────────────

    function fitView() {
        const r = stage.getBoundingClientRect();
        const pad = 42;
        const z = Math.min((r.width - pad * 2) / W, (r.height - pad * 2) / H);
        st.zoom = Math.max(0.05, Math.min(8, z || 1));
        st.panX = (r.width - W * st.zoom) * 0.5;
        st.panY = (r.height - H * st.zoom) * 0.5;
        requestDraw();
    }

    function zoomTo(newZ, ax = null, ay = null) {
        const r = stage.getBoundingClientRect();
        const cx = ax == null ? r.width * 0.5 : ax;
        const cy = ay == null ? r.height * 0.5 : ay;
        const z = Math.max(0.04, Math.min(32, newZ));
        const k = z / st.zoom;
        st.panX = cx - (cx - st.panX) * k;
        st.panY = cy - (cy - st.panY) * k;
        st.zoom = z;
        requestDraw();
    }

    function screenToImg(clientX, clientY) {
        const r = canvas.getBoundingClientRect();
        return {
            sx: clientX - r.left,
            sy: clientY - r.top,
            x: (clientX - r.left - st.panX) / st.zoom,
            y: (clientY - r.top - st.panY) / st.zoom,
        };
    }

    function rebuildMaskVis() {
        const [or, og, ob] = st.viewMode === "rubylith" ? [239, 68, 68] : hexToRgb(st.overlayHex);
        const op = st.overlayOpacity;
        const d = maskVisImg.data;
        const m = st.merged;
        const prev = st.samPreview || st.wandPreview;
        if (st.viewMode === "matte") {
            for (let p = 0, n = W * H; p < n; p++) {
                const v = prev ? Math.max(m[p], prev[p]) : m[p];
                const i4 = p * 4;
                d[i4] = v; d[i4 + 1] = v; d[i4 + 2] = v; d[i4 + 3] = 255;
            }
        } else if (st.viewMode === "cutout") {
            for (let p = 0, n = W * H; p < n; p++) {
                const i4 = p * 4;
                d[i4] = srcRgba[i4]; d[i4 + 1] = srcRgba[i4 + 1]; d[i4 + 2] = srcRgba[i4 + 2];
                d[i4 + 3] = m[p];
            }
        } else if (st.viewMode === "outline") {
            d.fill(0);
            for (let y = 1; y < H - 1; y++) {
                const row = y * W;
                for (let x = 1; x < W - 1; x++) {
                    const p = row + x;
                    const v = m[p] >= 128;
                    if (v && ((m[p - 1] < 128) || (m[p + 1] < 128) || (m[p - W] < 128) || (m[p + W] < 128))) {
                        const i4 = p * 4;
                        d[i4] = or; d[i4 + 1] = og; d[i4 + 2] = ob; d[i4 + 3] = 255;
                    }
                }
            }
        } else {
            // Overlay / Rubylith / Split
            for (let p = 0, n = W * H; p < n; p++) {
                const i4 = p * 4;
                const mv = m[p];
                const pv = prev ? prev[p] : 0;
                if (pv > 0) {
                    d[i4] = 34; d[i4 + 1] = 211; d[i4 + 2] = 238; d[i4 + 3] = Math.round(pv * Math.min(0.75, op + 0.15));
                } else if (mv > 0) {
                    d[i4] = or; d[i4 + 1] = og; d[i4 + 2] = ob; d[i4 + 3] = Math.round(mv * op);
                } else {
                    d[i4 + 3] = 0;
                }
            }
        }
        maskVisCtx.putImageData(maskVisImg, 0, 0);
        st.dirtyVis = false;
    }

    function requestDraw() {
        if (st.raf || st.closed) return;
        st.raf = requestAnimationFrame(() => { st.raf = 0; draw(); });
    }

    function draw() {
        const r = stage.getBoundingClientRect();
        const dpr = Math.max(1, window.devicePixelRatio || 1);
        const cw = Math.max(1, Math.round(r.width * dpr));
        const ch = Math.max(1, Math.round(r.height * dpr));
        if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
        if (st.dirtyVis) rebuildMaskVis();

        const ctx = canvas.getContext("2d");
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "rgb(7, 6, 12)";
        ctx.fillRect(0, 0, r.width, r.height);

        ctx.save();
        ctx.translate(st.panX, st.panY);
        ctx.scale(st.zoom, st.zoom);
        ctx.imageSmoothingEnabled = st.zoom < 4;

        // Frame drop-border
        ctx.strokeStyle = "rgba(225,29,72,.44)";
        ctx.lineWidth = 1 / st.zoom;
        ctx.strokeRect(-0.5 / st.zoom, -0.5 / st.zoom, W + 1 / st.zoom, H + 1 / st.zoom);

        if (st.viewMode === "matte") {
            ctx.drawImage(maskVisCanvas, 0, 0);
        } else if (st.viewMode === "cutout") {
            const pat = ctx.createPattern(chkTile, "repeat");
            ctx.fillStyle = pat;
            ctx.fillRect(0, 0, W, H);
            ctx.drawImage(maskVisCanvas, 0, 0);
        } else if (st.viewMode === "split") {
            ctx.drawImage(baseCanvas, 0, 0);
            const sx = W * st.splitPos;
            ctx.save();
            ctx.beginPath(); ctx.rect(sx, 0, W - sx, H); ctx.clip();
            ctx.drawImage(maskVisCanvas, 0, 0);
            ctx.restore();
            ctx.strokeStyle = "rgb(245, 243, 255)";
            ctx.lineWidth = 2 / st.zoom;
            ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, H); ctx.stroke();
        } else {
            ctx.drawImage(baseCanvas, 0, 0);
            ctx.drawImage(maskVisCanvas, 0, 0);
        }

        // Refine trimap band live stroke overlay (amber) — reuse cached offscreen canvas/ImageData
        if (st.refineBand) {
            if (!st._refineCanvas || st._refineCanvas.width !== W || st._refineCanvas.height !== H) {
                st._refineCanvas = document.createElement("canvas");
                st._refineCanvas.width = W;
                st._refineCanvas.height = H;
                st._refineCtx = st._refineCanvas.getContext("2d");
                st._refineImgData = st._refineCtx.createImageData(W, H);
            }
            const rid = st._refineImgData;
            rid.data.fill(0);
            for (let p = 0, n = W * H; p < n; p++) {
                if (st.refineBand[p] > 0) {
                    rid.data[p * 4] = 251; rid.data[p * 4 + 1] = 191; rid.data[p * 4 + 2] = 36; rid.data[p * 4 + 3] = 140;
                }
            }
            st._refineCtx.putImageData(rid, 0, 0);
            ctx.drawImage(st._refineCanvas, 0, 0);
        }

        // Nuke-grade pixel grid when zoomed >= 600%
        if (st.showGrid && st.zoom >= 6) {
            const vx0 = Math.max(0, Math.floor(-st.panX / st.zoom));
            const vy0 = Math.max(0, Math.floor(-st.panY / st.zoom));
            const vx1 = Math.min(W, Math.ceil((r.width - st.panX) / st.zoom));
            const vy1 = Math.min(H, Math.ceil((r.height - st.panY) / st.zoom));
            ctx.strokeStyle = "rgba(255,255,255,0.14)";
            ctx.lineWidth = 1 / st.zoom;
            ctx.beginPath();
            for (let x = vx0; x <= vx1; x++) { ctx.moveTo(x, vy0); ctx.lineTo(x, vy1); }
            for (let y = vy0; y <= vy1; y++) { ctx.moveTo(vx0, y); ctx.lineTo(vx1, y); }
            ctx.stroke();
        }

        // SAM box & points
        if (st.samBox) {
            const [x0, y0, x1, y1] = st.samBox;
            ctx.strokeStyle = "rgb(34, 211, 238)";
            ctx.lineWidth = 2 / st.zoom;
            ctx.setLineDash([6 / st.zoom, 4 / st.zoom]);
            ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
            ctx.setLineDash([]);
        }
        for (const [px, py, lab] of st.samPoints) {
            ctx.beginPath();
            ctx.arc(px, py, 5.5 / st.zoom, 0, Math.PI * 2);
            ctx.fillStyle = lab === 1 ? "rgb(34, 197, 94)" : "rgb(244, 63, 94)";
            ctx.fill();
            ctx.lineWidth = 2 / st.zoom;
            ctx.strokeStyle = "rgb(255, 255, 255)";
            ctx.stroke();
        }

        // Wand samples
        for (const s of st.wandSamples) {
            ctx.beginPath();
            ctx.arc(s.x, s.y, 5 / st.zoom, 0, Math.PI * 2);
            ctx.fillStyle = "rgb(34, 211, 238)"; ctx.fill();
            ctx.lineWidth = 1.5 / st.zoom; ctx.strokeStyle = "rgb(255, 255, 255)"; ctx.stroke();
        }

        // Active Bezier Pen path + handles
        if (st.penPts.length > 0) {
            ctx.strokeStyle = "rgb(251, 113, 133)";
            ctx.lineWidth = 2 / st.zoom;
            ctx.beginPath();
            ctx.moveTo(st.penPts[0].x, st.penPts[0].y);
            for (let i = 0; i < st.penPts.length - 1; i++) {
                const a = st.penPts[i], b = st.penPts[i + 1];
                ctx.bezierCurveTo(a.outX, a.outY, b.inX, b.inY, b.x, b.y);
            }
            if (st.cursorImg) {
                const last = st.penPts[st.penPts.length - 1];
                ctx.bezierCurveTo(last.outX, last.outY, st.cursorImg.x, st.cursorImg.y, st.cursorImg.x, st.cursorImg.y);
            }
            ctx.stroke();
            for (let i = 0; i < st.penPts.length; i++) {
                const p = st.penPts[i];
                ctx.strokeStyle = "rgba(253,164,175,.72)";
                ctx.lineWidth = 1 / st.zoom;
                ctx.beginPath(); ctx.moveTo(p.inX, p.inY); ctx.lineTo(p.outX, p.outY); ctx.stroke();
                ctx.fillStyle = i === 0 ? "rgb(34, 211, 238)" : "rgb(255, 240, 243)";
                ctx.beginPath(); ctx.arc(p.x, p.y, 4.5 / st.zoom, 0, Math.PI * 2); ctx.fill();
            }
        }

        // Polygon / Lasso path
        const activePoly = st.polyPts.length ? st.polyPts : st.lassoPts;
        if (activePoly.length > 0) {
            ctx.strokeStyle = "rgb(253, 164, 175)";
            ctx.lineWidth = 2 / st.zoom;
            ctx.beginPath();
            ctx.moveTo(activePoly[0].x, activePoly[0].y);
            for (let i = 1; i < activePoly.length; i++) ctx.lineTo(activePoly[i].x, activePoly[i].y);
            if (st.polyPts.length && st.cursorImg) ctx.lineTo(st.cursorImg.x, st.cursorImg.y);
            ctx.stroke();
        }

        // Rect / Ellipse preview
        if (st.shapeDrag) {
            const { x0, y0, x1, y1 } = normShapeBox(st.shapeDrag);
            ctx.strokeStyle = "rgb(253, 164, 175)";
            ctx.fillStyle = "rgba(225,29,72,.24)";
            ctx.lineWidth = 2 / st.zoom;
            if (st.tool === "rect") {
                ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
                ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
            } else {
                ctx.beginPath();
                ctx.ellipse((x0 + x1) * 0.5, (y0 + y1) * 0.5, Math.max(0.5, (x1 - x0) * 0.5), Math.max(0.5, (y1 - y0) * 0.5), 0, 0, Math.PI * 2);
                ctx.fill(); ctx.stroke();
            }
        }

        // Brush cursor ring
        if (st.cursorImg && !st.spaceDown && (st.tool === "brush" || st.tool === "eraser" || st.tool === "refine")) {
            const rad = st.brushSize * 0.5;
            ctx.beginPath();
            ctx.arc(st.cursorImg.x, st.cursorImg.y, rad, 0, Math.PI * 2);
            ctx.strokeStyle = (st.tool === "eraser" || st.altDown) ? "rgb(251, 113, 133)" : st.tool === "refine" ? "rgb(251, 191, 36)" : "rgb(245, 243, 255)";
            ctx.lineWidth = 1.5 / st.zoom;
            ctx.stroke();
            if (st.brushHardness < 0.98 && st.tool !== "refine") {
                ctx.beginPath();
                ctx.arc(st.cursorImg.x, st.cursorImg.y, rad * st.brushHardness, 0, Math.PI * 2);
                ctx.strokeStyle = "rgba(255,255,255,.35)";
                ctx.setLineDash([3 / st.zoom, 3 / st.zoom]);
                ctx.stroke();
                ctx.setLineDash([]);
            }
        }

        ctx.restore();
        hudRight.textContent = `${Math.round(st.zoom * 100)}% · Layer: ${activeLayer().name} · Space Pan · Wheel Zoom · [ ] Size`;
    }

    function normShapeBox(d) {
        let { x0, y0, x1, y1, shift, alt } = d;
        let dx = x1 - x0, dy = y1 - y0;
        if (shift) { const s = Math.max(Math.abs(dx), Math.abs(dy)); dx = Math.sign(dx || 1) * s; dy = Math.sign(dy || 1) * s; }
        if (alt) return { x0: Math.min(x0 - dx, x0 + dx), y0: Math.min(y0 - dy, y0 + dy), x1: Math.max(x0 - dx, x0 + dx), y1: Math.max(y0 - dy, y0 + dy) };
        return { x0: Math.min(x0, x0 + dx), y0: Math.min(y0, y0 + dy), x1: Math.max(x0, x0 + dx), y1: Math.max(y0, y0 + dy) };
    }

    function updatePixelHud(ix, iy) {
        const px = Math.floor(ix), py = Math.floor(iy);
        if (px < 0 || py < 0 || px >= W || py >= H) {
            hudPx.textContent = "X:— Y:— · RGB — · Mask —";
            hudSwatch.style.background = "transparent";
            return;
        }
        const p = py * W + px;
        const r = srcRgba[p * 4], g = srcRgba[p * 4 + 1], b = srcRgba[p * 4 + 2];
        const mv = st.merged[p] / 255;
        hudSwatch.style.background = `rgb(${r},${g},${b})`;
        hudPx.textContent = `X:${px} Y:${py} · RGB(${r},${g},${b}) · Mask ${mv.toFixed(3)}`;
    }

    // ── Pointer & Keyboard Handlers ──────────────────────────────────────────────────────────

    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const r = canvas.getBoundingClientRect();
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        zoomTo(st.zoom * factor, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });

    canvas.addEventListener("pointerdown", (e) => {
        canvas.focus({ preventScroll: true });
        canvas.setPointerCapture?.(e.pointerId);
        const pt = screenToImg(e.clientX, e.clientY);
        st.cursorImg = { x: pt.x, y: pt.y };

        // Pan on Space, Middle mouse, or Hand tool
        if (st.spaceDown || e.button === 1 || st.tool === "hand") {
            st.panDrag = { sx: e.clientX, sy: e.clientY, px: st.panX, py: st.panY };
            canvas.style.cursor = "grabbing";
            return;
        }

        // Split A/B divider grab
        if (st.viewMode === "split" && Math.abs(pt.x - W * st.splitPos) * st.zoom < 12) {
            st.draggingSplit = true;
            return;
        }

        if (st.tool === "brush" || st.tool === "eraser") {
            pushUndo();
            st.painting = true;
            st.lastPt = { x: pt.x, y: pt.y };
            const p = e.pointerType === "pen" ? Math.max(0.1, e.pressure || 0.5) : 1;
            const rad = st.brushSize * 0.5 * (st.pressureSize ? p : 1);
            const opac = st.brushOpacity * (st.pressureOpac ? p : 1);
            const erase = st.tool === "eraser" || (st.boolMode === "subtract") !== e.altKey;
            dab(activeLayer().data, pt.x, pt.y, rad, st.brushHardness, opac, erase);
            recomputeMerged();
            return;
        }

        if (st.tool === "refine") {
            st.painting = true;
            st.refineBand = new Uint8Array(W * H);
            st.lastPt = { x: pt.x, y: pt.y };
            dab(st.refineBand, pt.x, pt.y, st.brushSize * 0.5, 0.9, 1, false);
            requestDraw();
            return;
        }

        if (st.tool === "sam") {
            if (e.button === 2 || e.altKey) {
                if (pt.x >= 0 && pt.y >= 0 && pt.x < W && pt.y < H) {
                    st.samPoints.push([pt.x, pt.y, 0]);
                    runSam();
                }
                return;
            }
            st.samDragStart = { x: pt.x, y: pt.y };
            return;
        }

        if (st.tool === "wand") {
            const ix = Math.floor(pt.x), iy = Math.floor(pt.y);
            if (ix < 0 || iy < 0 || ix >= W || iy >= H) return;
            if (!e.shiftKey) st.wandSamples = [{ x: ix, y: iy }];
            else st.wandSamples.push({ x: ix, y: iy });
            recomputeWand();
            toast(`Sampled color (${st.wandSamples.length} pt) — Enter to apply`);
            return;
        }

        if (st.tool === "bucket") {
            const ix = Math.floor(pt.x), iy = Math.floor(pt.y);
            if (ix < 0 || iy < 0 || ix >= W || iy >= H) return;
            const sel = floodFillMask(activeLayer().data, W, H, ix, iy, st.bucketTol);
            pushUndo();
            const mode = e.altKey ? (st.boolMode === "subtract" ? "add" : "subtract") : st.boolMode;
            applyBoolean(activeLayer().data, sel, mode, 1);
            recomputeMerged();
            return;
        }

        if (st.tool === "pen") {
            if (st.penPts.length >= 3) {
                const f = st.penPts[0];
                if (Math.hypot(pt.x - f.x, pt.y - f.y) * st.zoom < 12) {
                    commitPen();
                    return;
                }
            }
            st.penPts.push({ x: pt.x, y: pt.y, inX: pt.x, inY: pt.y, outX: pt.x, outY: pt.y });
            st.penDraggingHandle = true;
            requestDraw();
            return;
        }

        if (st.tool === "polygon") {
            if (st.polyPts.length >= 3) {
                const f = st.polyPts[0];
                if (Math.hypot(pt.x - f.x, pt.y - f.y) * st.zoom < 12) { commitPoly(); return; }
            }
            st.polyPts.push({ x: pt.x, y: pt.y });
            requestDraw();
            return;
        }

        if (st.tool === "lasso") {
            st.lassoPts = [{ x: pt.x, y: pt.y }];
            requestDraw();
            return;
        }

        if (st.tool === "rect" || st.tool === "ellipse") {
            st.shapeDrag = { x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y, shift: e.shiftKey, alt: e.altKey };
            requestDraw();
        }
    });

    canvas.addEventListener("pointermove", (e) => {
        const pt = screenToImg(e.clientX, e.clientY);
        st.cursorImg = { x: pt.x, y: pt.y };
        updatePixelHud(pt.x, pt.y);

        if (st.panDrag) {
            st.panX = st.panDrag.px + (e.clientX - st.panDrag.sx);
            st.panY = st.panDrag.py + (e.clientY - st.panDrag.sy);
            requestDraw();
            return;
        }
        if (st.draggingSplit) {
            st.splitPos = Math.max(0.02, Math.min(0.98, pt.x / W));
            requestDraw();
            return;
        }
        if (st.painting && (st.tool === "brush" || st.tool === "eraser")) {
            const p = e.pointerType === "pen" ? Math.max(0.1, e.pressure || 0.5) : 1;
            const rad = st.brushSize * 0.5 * (st.pressureSize ? p : 1);
            const opac = st.brushOpacity * (st.pressureOpac ? p : 1);
            const erase = st.tool === "eraser" || (st.boolMode === "subtract") !== e.altKey;
            paintSegment(activeLayer().data, st.lastPt.x, st.lastPt.y, pt.x, pt.y, rad, st.brushHardness, opac, erase);
            st.lastPt = { x: pt.x, y: pt.y };
            recomputeMerged();
            return;
        }
        if (st.painting && st.tool === "refine" && st.refineBand) {
            paintSegment(st.refineBand, st.lastPt.x, st.lastPt.y, pt.x, pt.y, st.brushSize * 0.5, 0.9, 1, false);
            st.lastPt = { x: pt.x, y: pt.y };
            requestDraw();
            return;
        }
        if (st.samDragStart) {
            const dist = Math.hypot(pt.x - st.samDragStart.x, pt.y - st.samDragStart.y) * st.zoom;
            if (dist > 8) {
                st.samBox = [
                    Math.max(0, Math.min(st.samDragStart.x, pt.x)),
                    Math.max(0, Math.min(st.samDragStart.y, pt.y)),
                    Math.min(W - 1, Math.max(st.samDragStart.x, pt.x)),
                    Math.min(H - 1, Math.max(st.samDragStart.y, pt.y)),
                ];
            }
            requestDraw();
            return;
        }
        if (st.penDraggingHandle && st.penPts.length > 0) {
            const cur = st.penPts[st.penPts.length - 1];
            cur.outX = pt.x; cur.outY = pt.y;
            cur.inX = cur.x * 2 - pt.x; cur.inY = cur.y * 2 - pt.y;
            requestDraw();
            return;
        }
        if (st.lassoPts.length > 0) {
            st.lassoPts.push({ x: pt.x, y: pt.y });
            requestDraw();
            return;
        }
        if (st.shapeDrag) {
            st.shapeDrag.x1 = pt.x; st.shapeDrag.y1 = pt.y;
            st.shapeDrag.shift = e.shiftKey; st.shapeDrag.alt = e.altKey;
            requestDraw();
            return;
        }
        requestDraw();
    });

    const endPointer = (e) => {
        if (st.panDrag) {
            st.panDrag = null;
            canvas.style.cursor = st.tool === "hand" ? "grab" : (st.tool === "brush" || st.tool === "eraser" || st.tool === "refine") ? "none" : "crosshair";
            return;
        }
        if (st.draggingSplit) { st.draggingSplit = false; return; }
        if (st.painting && st.tool === "refine") {
            st.painting = false;
            runEdgeRefine();
            return;
        }
        if (st.painting) { st.painting = false; st.lastPt = null; return; }
        if (st.samDragStart) {
            const pt = screenToImg(e.clientX, e.clientY);
            const dist = Math.hypot(pt.x - st.samDragStart.x, pt.y - st.samDragStart.y) * st.zoom;
            if (dist <= 8) {
                if (pt.x >= 0 && pt.y >= 0 && pt.x < W && pt.y < H) st.samPoints.push([pt.x, pt.y, 1]);
            }
            st.samDragStart = null;
            runSam();
            return;
        }
        if (st.penDraggingHandle) { st.penDraggingHandle = false; return; }
        if (st.lassoPts.length > 2) {
            const pts = st.lassoPts;
            rasterizeAndCommit((cx) => {
                cx.beginPath(); cx.moveTo(pts[0].x, pts[0].y);
                for (let i = 1; i < pts.length; i++) cx.lineTo(pts[i].x, pts[i].y);
                cx.closePath();
            }, e.altKey);
            st.lassoPts = [];
            return;
        }
        st.lassoPts = [];
        if (st.shapeDrag) {
            const { x0, y0, x1, y1 } = normShapeBox(st.shapeDrag);
            const tool = st.tool;
            st.shapeDrag = null;
            if (x1 - x0 >= 1 && y1 - y0 >= 1) {
                rasterizeAndCommit((cx) => {
                    cx.beginPath();
                    if (tool === "rect") cx.rect(x0, y0, x1 - x0, y1 - y0);
                    else cx.ellipse((x0 + x1) * 0.5, (y0 + y1) * 0.5, (x1 - x0) * 0.5, (y1 - y0) * 0.5, 0, 0, Math.PI * 2);
                }, false);
            }
            requestDraw();
        }
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener("dblclick", () => {
        if (st.tool === "pen" && st.penPts.length >= 3) commitPen();
        else if (st.tool === "polygon" && st.polyPts.length >= 3) commitPoly();
    });

    const onKeyDown = (e) => {
        if (st.closed) return;
        const tag = e.target?.tagName;
        if (tag === "INPUT" && !["range", "checkbox"].includes((e.target.type || "").toLowerCase())) return;
        if (tag === "SELECT" || tag === "TEXTAREA") return;

        if (e.key === " ") { st.spaceDown = true; canvas.style.cursor = "grab"; e.preventDefault(); return; }
        if (e.key === "Alt") { st.altDown = true; requestDraw(); return; }

        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
            e.preventDefault(); e.stopPropagation();
            if (e.shiftKey) doRedo(); else doUndo();
            return;
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
            e.preventDefault(); e.stopPropagation(); doRedo(); return;
        }
        if (e.key === "[") {
            e.preventDefault();
            st.brushSize = Math.max(1, Math.round(st.brushSize * 0.85));
            ctlSize.set(st.brushSize); requestDraw(); return;
        }
        if (e.key === "]") {
            e.preventDefault();
            st.brushSize = Math.min(512, Math.max(st.brushSize + 1, Math.round(st.brushSize * 1.18)));
            ctlSize.set(st.brushSize); requestDraw(); return;
        }
        if (e.key === "Backspace") {
            if (st.penPts.length) { st.penPts.pop(); requestDraw(); e.preventDefault(); return; }
            if (st.polyPts.length) { st.polyPts.pop(); requestDraw(); e.preventDefault(); return; }
        }
        if (e.key === "Enter") {
            e.preventDefault(); e.stopPropagation();
            if (st.samPreview) { commitSam(); return; }
            if (st.wandPreview) { commitWand(); return; }
            if (st.penPts.length >= 3) { commitPen(); return; }
            if (st.polyPts.length >= 3) { commitPoly(); return; }
            saveAndClose();
            return;
        }
        if (e.key === "Escape") {
            e.preventDefault(); e.stopPropagation();
            if (st.samPreview || st.samPoints.length) { clearSam(); return; }
            if (st.wandPreview) { st.wandSamples = []; st.wandPreview = null; st.dirtyVis = true; requestDraw(); return; }
            if (st.penPts.length || st.polyPts.length) { st.penPts = []; st.polyPts = []; requestDraw(); return; }
            close();
            return;
        }
        const k = e.key.toLowerCase();
        if (k === "f") { fitView(); e.preventDefault(); return; }
        if (k === "1") { zoomTo(1); e.preventDefault(); return; }
        if (k === "v") {
            const order = ["overlay", "rubylith", "matte", "cutout", "outline", "split"];
            st.viewMode = order[(order.indexOf(st.viewMode) + 1) % order.length];
            st.dirtyVis = true; syncViewBtns(); requestDraw(); e.preventDefault(); return;
        }
        const td = TOOL_DEFS.find((t) => t.key.toLowerCase() === k);
        if (td && !e.ctrlKey && !e.metaKey && !e.altKey) { setTool(td.id); e.preventDefault(); }
    };

    const onKeyUp = (e) => {
        if (e.key === " ") {
            st.spaceDown = false;
            canvas.style.cursor = st.tool === "hand" ? "grab" : (st.tool === "brush" || st.tool === "eraser" || st.tool === "refine") ? "none" : "crosshair";
        }
        if (e.key === "Alt") { st.altDown = false; requestDraw(); }
    };

    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    const ro = new ResizeObserver(() => requestDraw());
    ro.observe(stage);

    function close() {
        if (st.closed) return;
        st.closed = true;
        clearTimeout(toastTimer);
        if (st.raf) cancelAnimationFrame(st.raf);
        window.removeEventListener("keydown", onKeyDown, true);
        window.removeEventListener("keyup", onKeyUp, true);
        ro.disconnect();
        if (st.samImgSent) imeApi.release(editorId);
        root.remove();
    }

    async function saveAndClose() {
        if (st.saving) return;
        st.saving = true;
        btnSave.disabled = true;
        btnSave.textContent = "Encoding lossless PNG…";
        try {
            // Auto-commit any pending preview before saving
            if (st.samPreview) applyBoolean(activeLayer().data, st.samPreview, st.boolMode, 1);
            if (st.wandPreview) applyBoolean(activeLayer().data, st.wandPreview, st.boolMode, 1);
            recomputeMerged();
            const coverage = updateCoverage();
            const pngBlob = await encodeStraightRgbaPng(srcRgba, st.merged, W, H, invertAlpha);
            const cleanStem = filename.replace(/^.*[\\/]/, "").replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 48) || "image";
            const outName = `c2c_mask_${cleanStem}_${Date.now()}.png`;
            const fd = new FormData();
            fd.append("image", new File([pngBlob], outName, { type: "image/png" }));
            fd.append("type", "input");
            fd.append("subfolder", "clipspace");
            fd.append("overwrite", "true");
            const r = await api.fetchApi("/upload/image", { method: "POST", body: fd });
            if (!r.ok) throw new Error(`Upload failed (${r.status})`);
            const j = await r.json();
            const sub = j.subfolder ? `${j.subfolder}/` : "";
            const uploadedRef = `${sub}${j.name} [input]`;
            if (onSaved) await onSaved({ uploadedRef, maskBytes: st.merged, width: W, height: H, coverage });
            close();
        } catch (err) {
            st.saving = false;
            btnSave.disabled = false;
            btnSave.textContent = "✓ Apply & Save Mask";
            toast(`Save failed: ${err?.message || err}`);
        }
    }

    btnCancel.onclick = close;
    btnSave.onclick = saveAndClose;

    // Initial UI sync & viewport fit
    syncViewBtns();
    syncBoolBtns();
    syncColorBtns();
    syncUndoBtns();
    renderLayersList();
    setTool("brush");
    updateCoverage();
    requestAnimationFrame(() => { fitView(); canvas.focus({ preventScroll: true }); });
}
