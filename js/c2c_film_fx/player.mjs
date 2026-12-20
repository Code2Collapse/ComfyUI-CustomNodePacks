/**
 * c2c_film_fx/player.mjs - plays one full-screen finish effect (L9.510). Loaded only when an effect is wanted.
 *
 * One canvas, made when a play starts and removed when it ends: between plays there is no canvas, no timer, no frame
 * callback. The canvas never takes the mouse (pointer-events: none); a click or Esc ends the play and still does what
 * it would have done. A hidden tab ends the play.
 */
import { Stage, rng } from "./lib.mjs";

export const CANVAS_ID = "mec-confetti-canvas";           // the old id: the Overlays switch and the owner's CSS know it
// Native crispness: auto renders full 1080p-1440p (up to 3.7MP), high up to 4.2MP, ultra up to native 4K (8.3MP)
const MAX_PIXELS = { low: 1.0e6, medium: 2.1e6, high: 4.2e6, ultra: 8.3e6, auto: 3.7e6 };
const INTENSITY = { low: 0.55, normal: 1, high: 1.5 };
const LENGTH = { short: 0.75, normal: 1, long: 1.35 };
const _mods = new Map();
let _retry = 0;                                           // a browser remembers a failed import: ask again under a new address

function _import(file) {
    let p = _mods.get(file);
    if (!p) { p = import(new URL(file, import.meta.url).href + (_retry ? `?r=${_retry}` : "")); _mods.set(file, p); p.catch(() => { _mods.delete(file); _retry++; }); }
    return p;
}
const _sceneFile = (id) => `./scene_${id.slice(5).replace(/-/g, "_")}.mjs`;
const _isFilm = (id) => id.startsWith("film-");

/** A ready effect on a canvas: { total, draw(ms), resize(w, h, scale), dispose() }. ms is play time, 0..total. */
export async function makeEffect(canvas, id, opt) {
    const intensity = INTENSITY[opt.intensity] ?? 1, title = String(opt.title || "").trim() || "COMPLETED";
    if (_isFilm(id)) {
        const sc = (await _import(_sceneFile(id))).default, st = new Stage(canvas);
        st.resize(opt.w, opt.h, opt.scale);
        // a scene with shaders or many painted pictures gets ready here, in small steps, before anything is on screen
        if (sc.prepare) { try { await sc.prepare(st, { intensity, title }); } catch (e) { st.dispose(); throw e; } }
        return {
            total: sc.dur + sc.hold,
            draw(ms) {                                    // the picture stands still for a moment at the hit
                const t = ms < sc.hit ? ms : ms < sc.hit + sc.hold ? sc.hit : ms - sc.hold;
                st.begin(t, { intensity, title }); sc.draw(st, t); st.finish();
            },
            resize: (w, h, scale) => st.resize(w, h, scale),
            dispose: () => st.dispose(),
        };
    }
    const { Classic } = await _import("./classics.mjs");
    const mk = (w, h, scale) => new Classic(canvas, id, { w, h, scale, intensity, title, seed: opt.seed ?? 1 });
    let fx = mk(opt.w, opt.h, opt.scale), last = -1;
    return {
        total: fx.dur, classic: true,
        draw(ms) { if (ms < last) fx = mk(fx.w, fx.h, fx.scale); last = ms; fx.seek(ms); },
        resize(w, h, scale) { const at = last; fx = mk(w, h, scale); if (at > 0) fx.seek(at); },
        dispose: () => fx.dispose(),
    };
}

function _canvas() {
    const c = document.createElement("canvas");
    c.id = CANVAS_ID; c.setAttribute("aria-hidden", "true");
    c.style.cssText = "position:fixed;inset:0;width:100vw!important;height:100vh!important;max-width:none!important;max-height:none!important;pointer-events:none;z-index:var(--c2c-z-toast,100002);opacity:0";
    return c;
}
/** Wait until the graphics card has drawn everything asked so far. Without this a slow card collects seconds of work
 *  that nobody sees until the page freezes after the effect. A new small canvas each time: one that is read often
 *  moves to main memory, and then this would copy the whole picture. Returns the time it took. */
function _fence(cv) {
    const t0 = performance.now(), p = document.createElement("canvas"); p.width = p.height = 1;
    const c = p.getContext("2d"); c.drawImage(cv, 0, 0, 1, 1, 0, 0, 1, 1); c.getImageData(0, 0, 1, 1);
    return performance.now() - t0;
}
const _scale = (q) => Math.min(window.devicePixelRatio || 1, Math.sqrt((MAX_PIXELS[q] || MAX_PIXELS.auto) / Math.max(1, innerWidth * innerHeight)));

let _now = null;                                          // the play on screen: { id, stop }
let _turn = 0;                                            // a newer play() or stop() cancels one that still loads
export const playing = () => _now?.id ?? null;
export function stop() { _turn++; _now?.stop("stopped"); }

/** Play once. Resolves with "done", "skipped", "hidden", "resized"... when the screen is clean again; rejects on a fault. */
export async function play(id, opt = {}) {
    stop();
    if (typeof id === "string" && id.startsWith("clip:")) {
        const mod = await _import("./video_overlay.mjs");
        const fn = id.slice(5);
        _now = { id, stop: () => { window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" })); } };
        try {
            return await mod.playLiveClip(fn, opt);
        } finally {
            if (_now?.id === id) _now = null;
        }
    }
    const turn = _turn, cv = _canvas(), q = opt.quality || "auto";
    let cut = 1;                                          // auto: the picture size goes down in steps on a slow computer
    const fx = await makeEffect(cv, id, { ...opt, w: innerWidth, h: innerHeight, scale: _scale(q), seed: (rng(performance.now() | 0)() * 1e6) | 0 });
    if (turn !== _turn || document.hidden) { fx.dispose(); return "hidden"; }
    const rate = 1 / (LENGTH[opt.length] ?? 1);
    return new Promise((resolve, reject) => {
        let raf = 0, t = 0, last = null, slowStreak = 0, over = false;
        const end = (why, err) => {
            if (over) return;
            over = true; cancelAnimationFrame(raf); clearInterval(guard);
            removeEventListener("pointerdown", skip, true); removeEventListener("keydown", key, true);
            removeEventListener("resize", size); document.removeEventListener("visibilitychange", hide);
            try { fx.dispose(); } catch (_) { /* already gone */ }
            cv.remove(); _now = null;
            if (err) reject(err); else resolve(why);
        };
        const skip = () => end("skipped"), key = (e) => { if (e.key === "Escape") end("skipped"); }, hide = () => { if (document.hidden) end("hidden"); };
        const size = () => { try { fx.resize(innerWidth, innerHeight, _scale(q) * cut); } catch (e) { end("fault", e); } };
        // a tab that stops giving frames must not keep the picture on screen
        const born = performance.now(), guard = setInterval(() => { if (performance.now() - born > (fx.total / rate) * 2 + 2500) end("timeout"); }, 1000);
        const tick = (now) => {
            if (over) return;
            const dt = last === null ? 0 : now - last; last = now;
            t += Math.min(dt, 110) * rate;                 // after a stall the story goes on, it does not jump
            if (t >= fx.total) return end("done");
            try { fx.draw(t); } catch (e) { return end("fault", e); }
            cv.style.opacity = String(Math.max(0, Math.min(1, t / 140, (fx.total - t) / 220)));
            // Non-blocking frame pacing check (no synchronous getImageData GPU stall that crushed resolution to 270p).
            // Only trim slightly if genuinely <22 FPS for 8 straight frames, and never drop below 0.70x native scale.
            if (dt > 45) {
                if (++slowStreak >= 8 && q === "auto" && cut > 0.70) {
                    slowStreak = 0;
                    cut = Math.max(0.70, cut * 0.85);
                    size();
                }
            } else {
                slowStreak = 0;
            }
            raf = requestAnimationFrame(tick);
        };
        addEventListener("pointerdown", skip, { capture: true, passive: true }); addEventListener("keydown", key, { capture: true, passive: true });
        addEventListener("resize", size, { passive: true }); document.addEventListener("visibilitychange", hide);
        _now = { id, stop: end };
        document.body.appendChild(cv);
        raf = requestAnimationFrame(tick);
    });
}

/** Capture: show effect `id` frozen at `ms` (always the same picture). Not stopped by clicks; call release() after. */
let _still = null;
export async function render(id, ms, opt = {}) {
    if (!_still || _still.id !== id) {
        release(); stop();
        const cv = _canvas(); cv.style.opacity = "1";
        _still = { id, cv, fx: await makeEffect(cv, id, { ...opt, w: innerWidth, h: innerHeight, scale: opt.scale ?? 1 }) };
        document.body.appendChild(cv);
    }
    const t0 = performance.now(); _still.fx.draw(Math.min(ms, _still.fx.total));
    return { id, t: ms, total: _still.fx.total, ms: performance.now() - t0 };
}
export function release() { if (_still) { _still.fx.dispose(); _still.cv.remove(); _still = null; } return true; }
