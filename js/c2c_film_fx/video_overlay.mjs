/**
 * c2c_film_fx/video_overlay.mjs — Real Live-Action Movie Character Completion Overlay (WebGL2 GPU Keyer).
 *
 * Plays real live-action movie clips (MP4 / WebM alpha / MOV / GIF — e.g. Spider-Man green-screen swing,
 * Venom, Batman, John Wick, Anime Sakuga) directly over ComfyUI at native 60fps with zero idle GPU/RAM.
 *
 * GPU Keying Modes:
 *   - chroma_green     : Nuke-style spill-suppressed green-screen keyer (zero green edge fringe!)
 *   - chroma_blue      : Spill-suppressed blue-screen keyer
 *   - screen_black     : Smooth luma/screen black-background removal for live-action VFX clips
 *   - alpha_webm       : Direct transparent VP9/WebM RGBA compositing
 *   - cinema_letterbox : 2.39:1 widescreen live-action cinema card with Obsidian/Crimson glow border
 */

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
    v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
    gl_Position = vec4(a_pos, 0.0, 1.0);
}`;

const FRAG_SRC = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform int u_mode;       // 0=alpha, 1=chroma_green, 2=chroma_blue, 3=screen_black, 4=letterbox
uniform float u_fade;     // 0..1 overall fade in/out
uniform vec2 u_res;       // canvas resolution
uniform vec2 u_vres;      // video resolution
in vec2 v_uv;
out vec4 fragColor;

void main() {
    // Aspect-preserving contain fit (keeps real live-action character proportions 100% undistorted)
    float ca = u_res.x / max(u_res.y, 1.0);
    float va = u_vres.x / max(u_vres.y, 1.0);
    vec2 uv = v_uv;
    if (u_mode == 4) {
        // Cinema letterbox pop-in centered at 68% viewport width
        vec2 c = (v_uv - 0.5) / vec2(0.68, 0.68);
        if (ca > va) c.x *= ca / va; else c.y *= va / ca;
        uv = c + 0.5;
        if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
            fragColor = vec4(0.0);
            return;
        }
        vec4 col = texture(u_tex, uv);
        // Subtle Obsidian Violet/Crimson rim glow on cinema frame border
        float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        float rim = 1.0 - smoothstep(0.0, 0.012, edge);
        vec3 borderCol = mix(vec3(0.48, 0.16, 0.85), vec3(0.82, 0.10, 0.24), uv.x);
        vec3 rgb = mix(col.rgb, borderCol, rim * 0.85);
        fragColor = vec4(rgb, u_fade);
        return;
    }

    vec2 c = v_uv - 0.5;
    if (ca > va) c.x *= ca / va; else c.y *= va / ca;
    uv = c + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        fragColor = vec4(0.0);
        return;
    }

    vec4 col = texture(u_tex, uv);
    vec3 rgb = col.rgb;
    float a = col.a;

    if (u_mode == 1) {
        // Nuke-style spill-suppressed Green Screen keyer
        float rbMax = max(rgb.r, rgb.b);
        float greenness = rgb.g - rbMax;
        float key = smoothstep(0.06, 0.22, greenness) * smoothstep(0.14, 0.34, rgb.g);
        a = 1.0 - key;
        // Despill: clamp green channel to max(R, B) along semi-transparent edges so zero green fringe remains
        float spill = max(0.0, rgb.g - rbMax);
        rgb.g -= spill * smoothstep(0.0, 0.14, greenness);
        rgb.r += spill * 0.10 * (1.0 - a);
        rgb.b += spill * 0.12 * (1.0 - a);
    } else if (u_mode == 2) {
        // Spill-suppressed Blue Screen keyer
        float rgMax = max(rgb.r, rgb.g);
        float blueness = rgb.b - rgMax;
        float key = smoothstep(0.06, 0.22, blueness) * smoothstep(0.14, 0.34, rgb.b);
        a = 1.0 - key;
        float spill = max(0.0, rgb.b - rgMax);
        rgb.b -= spill * smoothstep(0.0, 0.14, blueness);
    } else if (u_mode == 3) {
        // Black-screen VFX keyer (smooth luminance alpha)
        float lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        float mx = max(rgb.r, max(rgb.g, rgb.b));
        a = smoothstep(0.04, 0.22, mx * 0.7 + lum * 0.3);
    }

    fragColor = vec4(rgb * a, a * u_fade);
}`;

const MODE_MAP = {
    alpha_webm: 0,
    chroma_green: 1,
    chroma_blue: 2,
    screen_black: 3,
    cinema_letterbox: 4,
};

function _guessMode(filename, pref) {
    if (pref && pref !== "auto" && MODE_MAP[pref] !== undefined) return MODE_MAP[pref];
    const low = String(filename || "").toLowerCase();
    if (low.endsWith(".webm") || low.includes("alpha") || low.includes("transparent")) return 0;
    if (low.includes("green") || low.includes("chroma")) return 1;
    if (low.includes("blue")) return 2;
    if (low.includes("black") || low.includes("vfx") || low.includes("portal") || low.includes("spark")) return 3;
    return 4;
}

function _compile(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(sh);
        gl.deleteShader(sh);
        throw new Error("WebGL2 shader error: " + log);
    }
    return sh;
}

/** Play a real live-action movie clip (MP4/WebM/MOV/GIF) over ComfyUI with GPU keying + optional sound. */
export async function playLiveClip(filename, opt = {}) {
    const url = `/c2c/completion_fx/file/${encodeURIComponent(filename)}`;
    const low = filename.toLowerCase();
    const isGif = low.endsWith(".gif") || low.endsWith(".webp");

    // Simple crisp GIF/WebP animated image path
    if (isGif) {
        return new Promise((resolve) => {
            const img = document.createElement("img");
            img.src = url;
            img.style.cssText = "position:fixed;inset:0;margin:auto;max-width:82vw;max-height:82vh;object-fit:contain;pointer-events:none;z-index:100002;filter:drop-shadow(0 18px 48px rgba(0,0,0,0.85));transition:opacity 220ms ease;opacity:0;";
            let over = false;
            const end = (why) => {
                if (over) return;
                over = true;
                clearTimeout(tm);
                removeEventListener("pointerdown", skip, true);
                removeEventListener("keydown", key, true);
                img.remove();
                resolve(why);
            };
            const skip = () => end("skipped");
            const key = (e) => { if (e.key === "Escape") end("skipped"); };
            addEventListener("pointerdown", skip, { capture: true, passive: true });
            addEventListener("keydown", key, { capture: true, passive: true });
            document.body.appendChild(img);
            requestAnimationFrame(() => { img.style.opacity = "1"; });
            const dur = Math.max(2200, Math.min(8000, Number(opt.maxDurationMs) || 4200));
            const tm = setTimeout(() => { img.style.opacity = "0"; setTimeout(() => end("done"), 240); }, dur);
        });
    }

    // Native 60fps WebGL2 GPU-keyed video player
    const cv = document.createElement("canvas");
    cv.id = "mec-confetti-canvas";
    cv.style.cssText = "position:fixed;inset:0;width:100vw!important;height:100vh!important;pointer-events:none;z-index:var(--c2c-z-toast,100002);";
    const gl = cv.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: true });
    if (!gl) throw new Error("WebGL2 unavailable for live clip overlay");

    const vs = _compile(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = _compile(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
    gl.useProgram(prog);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const locPos = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 2, gl.FLOAT, false, 0, 0);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const uMode = gl.getUniformLocation(prog, "u_mode");
    const uFade = gl.getUniformLocation(prog, "u_fade");
    const uRes = gl.getUniformLocation(prog, "u_res");
    const uVRes = gl.getUniformLocation(prog, "u_vres");

    const vid = document.createElement("video");
    vid.src = url;
    vid.crossOrigin = "anonymous";
    vid.playsInline = true;
    vid.muted = !opt.clipAudio;
    vid.volume = Math.max(0, Math.min(1, Number(opt.clipVolume ?? 0.7)));
    vid.preload = "auto";

    await new Promise((res, rej) => {
        const ok = () => { vid.removeEventListener("loadeddata", ok); vid.removeEventListener("error", err); res(); };
        const err = () => { vid.removeEventListener("loadeddata", ok); vid.removeEventListener("error", err); rej(new Error("Failed to load clip " + filename)); };
        vid.addEventListener("loadeddata", ok, { once: true });
        vid.addEventListener("error", err, { once: true });
        vid.load();
    });

    const modeInt = _guessMode(filename, opt.keyMode);
    const maxSec = Math.max(1.5, Math.min(15.0, (Number(opt.maxDurationMs) || 7000) / 1000));
    const dur = Math.min(maxSec, isFinite(vid.duration) && vid.duration > 0 ? vid.duration : maxSec);

    const resize = () => {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        cv.width = Math.max(2, Math.round(window.innerWidth * dpr));
        cv.height = Math.max(2, Math.round(window.innerHeight * dpr));
        gl.viewport(0, 0, cv.width, cv.height);
    };
    resize();
    document.body.appendChild(cv);

    // Subtle Lone-Wolf HUD badge at bottom-center if title is set
    let badge = null;
    const title = String(opt.title || "").trim();
    if (title) {
        badge = document.createElement("div");
        badge.textContent = title;
        badge.style.cssText = "position:fixed;left:50%;bottom:36px;transform:translateX(-50%);padding:6px 20px;border-radius:999px;background:rgba(11,9,18,0.82);border:1px solid rgba(168,85,247,0.55);color:var(--cu-ink);font:600 13px/1.2 system-ui,sans-serif;letter-spacing:0.22em;text-transform:uppercase;pointer-events:none;z-index:100003;box-shadow:0 8px 32px rgba(0,0,0,0.65);";
        document.body.appendChild(badge);
    }

    try { await vid.play(); } catch (_) { vid.muted = true; await vid.play().catch(() => {}); }

    return new Promise((resolve) => {
        let raf = 0, over = false;
        const end = (why) => {
            if (over) return;
            over = true;
            cancelAnimationFrame(raf);
            removeEventListener("pointerdown", skip, true);
            removeEventListener("keydown", key, true);
            removeEventListener("resize", resize);
            document.removeEventListener("visibilitychange", hide);
            try { vid.pause(); vid.src = ""; vid.load(); } catch (_) {}
            try { gl.deleteTexture(tex); gl.deleteBuffer(buf); gl.deleteProgram(prog); gl.deleteShader(vs); gl.deleteShader(fs); } catch (_) {}
            cv.remove();
            if (badge) badge.remove();
            resolve(why);
        };
        const skip = () => end("skipped");
        const key = (e) => { if (e.key === "Escape") end("skipped"); };
        const hide = () => { if (document.hidden) end("hidden"); };
        addEventListener("pointerdown", skip, { capture: true, passive: true });
        addEventListener("keydown", key, { capture: true, passive: true });
        addEventListener("resize", resize, { passive: true });
        document.addEventListener("visibilitychange", hide);

        const tick = () => {
            if (over) return;
            const ct = vid.currentTime || 0;
            if (vid.ended || ct >= dur) return end("done");
            const fade = Math.max(0, Math.min(1, ct / 0.16, (dur - ct) / 0.25));
            if (vid.readyState >= 2) {
                gl.bindTexture(gl.TEXTURE_2D, tex);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vid);
                gl.clearColor(0, 0, 0, 0);
                gl.clear(gl.COLOR_BUFFER_BIT);
                gl.uniform1i(uMode, modeInt);
                gl.uniform1f(uFade, fade);
                gl.uniform2f(uRes, cv.width, cv.height);
                gl.uniform2f(uVRes, vid.videoWidth || 1280, vid.videoHeight || 720);
                gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
            }
            if (badge) badge.style.opacity = String(fade);
            raf = requestAnimationFrame(tick);
        };
        raf = requestAnimationFrame(tick);
    });
}
