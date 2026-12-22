/**
 * c2c_completion_fx.js - the finish of a run: full-screen effects, the chime, and the public hook (L9.510).
 *
 * Two kinds of finish effect, one at a time:
 *   - on the wires: drawn by c2c_noodle_styles.js, setting `mec.noodle.completion_fx`;
 *   - full screen: 34 film scenes (one file each in c2c_film_fx/, scene_<id>.mjs) and the 32 classic effects of before L9.424 under their old ids, setting
 *     `c2c.completion_fx.style`. "wires-only" (the default) = no full-screen effect. A chosen one plays instead of the
 *     wire effect; an old saved value (tron, saber-duel, ...) plays its own effect again.
 *
 * Light at start: this file holds names and rules only. The drawing code is in c2c_film_fx/*.mjs, which ComfyUI does
 * not load at start-up; it is fetched with import() when an effect plays. If that fails, the wire effect plays.
 * Nothing runs between plays. Lite mode strips this extension (see _c2c_lite.js); reduced motion plays nothing.
 *
 * window.__C2C_FX: play(id?), styles, sceneActive(), stop(), render(id, ms), release(), menu().
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import "./_c2c_lite.js";
import { getRuntime } from "./_c2c_runtime.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { migrateFx, FX_IDS } from "./c2c_noodle_engine.js";

const NOODLE_FX_SETTING = "mec.noodle.completion_fx";
const CHIME_STYLES = ["obsidian-pulse", "arpeggio", "square-arp", "low-saw", "hum-clash"];
const CHIME_ALIAS = { mario: "square-arp", tron: "low-saw", saber: "hum-clash" };

const WIRES = "wires-only";
const DEFAULT_SCENE = "film-lw-obsidian-shockwave";
/** Lone Wolf cinema scenes (Obsidian Black + Deep Violet + Blood Crimson, zero rainbow). */
export const LONE_WOLF_SCENES = [
    ["film-lw-obsidian-shockwave", "Lone Wolf: Obsidian Shockwave (default)"],
    ["film-lw-crimson-eclipse", "Lone Wolf: Crimson Eclipse"],
    ["film-lw-void-fracture", "Lone Wolf: Void Fracture"],
    ["film-lw-hud-lock", "Lone Wolf: Tactical HUD Lock"],
];
/** Legacy film scenes: kept selectable as optional presets. */
export const FILMS = [
    ...LONE_WOLF_SCENES,
    ["film-saber-duel", "Saber duel (Star Wars style)"], ["film-light-grid", "Light grid race (Tron style)"], ["film-web-swing", "Spider-Man: web swing"],
    ["film-code-rain", "Code rain (Matrix style)"], ["film-neon-noir", "Neon noir corridor"], ["film-night-drive", "Night drive"],
    ["film-golden-blade", "Golden blade"], ["film-beam-trap", "Beam trap (Ghostbusters style)"], ["film-ring-world", "Ring world"],
    ["film-voxel-night", "Voxel night"],
    ["film-john-wick", "John Wick"], ["film-joker", "Joker"], ["film-one-ring", "The Lord of the Rings: the One Ring"],
    ["film-dark-knight", "Batman: the Dark Knight"], ["film-man-of-steel", "Superman: Man of Steel"], ["film-scarlet-bolt", "The Flash"],
    ["film-portals", "Avengers: portals"], ["film-mirror-city", "Doctor Strange: mirror city"], ["film-spider-verse", "Spider-Verse"],
    ["film-storm-rex", "Jurassic Park: storm rex"], ["film-sand-worm", "Dune: sand worm"], ["film-atomic-king", "Godzilla: atomic breath"],
    ["film-neo-slide", "Akira: bike slide"], ["film-storm-rig", "Mad Max Fury Road: war rig"], ["film-liquid-steel", "Terminator 2: liquid metal"],
    ["film-black-hole", "Interstellar: black hole"], ["film-folding-city", "Inception: folding city"], ["film-clock-tower", "Back to the Future: clock tower"],
    ["film-ghost-ship", "Pirates of the Caribbean: ghost ship"], ["film-kill-bill", "Kill Bill"], ["film-everything-bagel", "Everything Everywhere: the bagel"],
    ["film-alien", "Alien"], ["film-oppenheimer", "Oppenheimer"], ["film-blade-runner", "Blade Runner 2049"]];
/** The 32 effects that were removed in L9.424, in their old order and under their old ids. */
export const CLASSICS = ["confetti", "fireworks", "starwars", "tron", "spiderman", "spiderman-swing", "matrix", "portal", "mario",
    "saber-clash", "saber-duel", "stranger", "dragonball", "trophy", "level-up", "sparkles", "balloons", "pokemon", "minecraft",
    "pacman", "sonic", "zelda", "halo", "gta", "tetris", "space-invaders", "street-fighter", "mortal-kombat", "doom", "metroid",
    "elden-ring", "among-us"];
const SCENES = [...FILMS.map(([id]) => id), ...CLASSICS];
const _isClip = (id) => typeof id === "string" && (id.startsWith("clip:") || id === "clip-random");
const _isScene = (id) => id === "random" || _isClip(id) || SCENES.includes(id);
let _cachedClips = [];
let _clipsFolder = "";
async function _fetchClips() {
    try {
        const r = await fetch("/c2c/completion_fx/clips");
        if (!r.ok) return _cachedClips;
        const j = await r.json();
        _cachedClips = Array.isArray(j.clips) ? j.clips : [];
        _clipsFolder = j.folder || "";
        // N6: if the currently selected custom clip was deleted, fall back cleanly to "random"
        const curStyle = _setting("style", "");
        if (typeof curStyle === "string" && curStyle.startsWith("clip:") && !_cachedClips.some((c) => c?.id === curStyle)) {
            try { _put("style", "random"); } catch (_) {}
        }
    } catch (_) {}
    return _cachedClips;
}

function _get(id, dflt) {
    try {
        const v = app.ui.settings.getSettingValue(id);
        return v === undefined || v === null || v === "" ? dflt : v;
    } catch (_) { return dflt; }
}
const _setting = (k, dflt) => _get("c2c.completion_fx." + k, dflt);
const _put = (k, v) => app.ui.settings.setSettingValue("c2c.completion_fx." + k, v);

/* ── chime ── */
let _audioCtx = null;
function _tone(type, freq, t, dur, vol) {
    const ctx = _audioCtx;
    const osc = ctx.createOscillator(), gain = ctx.createGain();
    osc.type = type; osc.frequency.value = freq;
    osc.connect(gain).connect(ctx.destination);
    gain.gain.setValueAtTime(0.0001, t);
    gain.gain.exponentialRampToValueAtTime(vol, t + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + dur);
    osc.start(t); osc.stop(t + dur + 0.05);
}
function _chime() {
    try {
        _audioCtx = _audioCtx || new (window.AudioContext || window.webkitAudioContext)();
        const now = _audioCtx.currentTime;
        const raw = _setting("chime_style", "obsidian-pulse");
        const style = CHIME_ALIAS[raw] || raw;
        if (style === "obsidian-pulse") {
            _tone("sine", 55, now, 0.55, 0.14);
            _tone("triangle", 110, now + 0.02, 0.42, 0.08);
            _tone("sine", 164.81, now + 0.14, 0.36, 0.07);
        } else if (style === "square-arp") {
            [523.25, 659.25, 783.99, 1046.5].forEach((f, i) => _tone("square", f, now + i * 0.09, 0.18, 0.08));
        } else if (style === "low-saw") {
            [82.4, 110, 164.8].forEach((f, i) => _tone("sawtooth", f, now + i * 0.12, 0.4, 0.10));
        } else if (style === "hum-clash") {
            _tone("square", 90, now, 0.5, 0.07); _tone("square", 93, now, 0.5, 0.07);
            _tone("triangle", 740, now + 0.42, 0.22, 0.12);
        } else {
            [523.25, 659.25, 783.99].forEach((f, i) => _tone("sine", f, now + i * 0.08, 0.35, 0.15));
        }
    } catch (e) { __c2cReport("c2c_completion_fx", e); }
}

/* ── which effect ── */
/** The chosen full-screen effect, or null when only the wires play. */
function _scene() {
    if (!_setting("confetti", true) || !_get("c2c.celebrations.enabled", true) || !_get("c2c.celebrations.confetti", true)) return null;
    const id = _setting("style", DEFAULT_SCENE);
    return _isScene(id) ? id : null;
}
/** Why nothing may move now, in words for the user; "" = fine. */
function _blocked() {
    if (getRuntime().tier() === "lite") return "Performance mode is Lite, so effects are off.";
    const mode = _get("mec.noodle.reduced_motion", "system");
    let sys = false;
    try { sys = !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches; } catch (_) { /* old browser */ }
    if (mode === "on" || (mode !== "off" && sys)) return "Reduced motion is on, so effects do not play (Settings > Celebrations > motion).";
    return "";
}
const _randomSet = () => String(_setting("random_set", "")).split(",").map((s) => s.trim()).filter((s) => SCENES.includes(s));
let _lastRandom = null;
function _resolve(id) {
    if (id !== "random") return id;
    const set = _randomSet(), pool = set.length ? set : SCENES, fresh = pool.filter((s) => s !== _lastRandom);
    return (_lastRandom = (fresh.length ? fresh : pool)[(Math.random() * (fresh.length || pool.length)) | 0]);
}

/* ── play ── */
let _player = null, _busy = false;
let _tries = 0;
async function _load() {                                  // a browser remembers a failed import: the next try gets a new address
    try { return (_player ??= await import(new URL("./c2c_film_fx/player.mjs", import.meta.url).href + (_tries ? `?r=${_tries}` : ""))); }
    catch (e) { _tries++; throw e; }
}
const _opts = () => ({
    intensity: _setting("intensity", "normal"),
    length: _setting("length", "normal"),
    title: _setting("title", "COMPLETED"),
    quality: _setting("quality", "auto"),
    keyMode: _setting("clip_key_mode", "auto"),
    clipAudio: !!_setting("clip_audio", true),
    clipVolume: Number(_setting("clip_volume", 0.7)) || 0.7,
    maxDurationMs: Number(_setting("clip_max_ms", 7000)) || 7000,
});
const _wires = (id) => { try { return !!window.__c2cNoodleFX?.preview(id); } catch (_) { return false; } };
function _playScene(id) {
    if (_blocked() || document.hidden) return false;
    _busy = true;
    const run = async () => {
        let pick = _resolve(id);
        if (pick === "clip-random") {
            const clips = _cachedClips.length ? _cachedClips : await _fetchClips();
            if (!clips.length) return _wires();
            pick = clips[(Math.random() * clips.length) | 0].id;
        }
        const p = await _load();
        return p.play(pick, _opts());
    };
    run().catch((e) => { __c2cReport("completion_fx." + id, e); _wires(); }).finally(() => { _busy = false; });
    return true;
}
/** Public play: no id = what the settings say; a scene id, a classic id or a wire effect id plays that one. */
function _play(style) {
    try { window.dispatchEvent(new CustomEvent("c2c:completion_fx", { detail: { style: style ?? null } })); } catch { /* test hook */ }
    const id = style ? String(style) : _scene();
    if (id && id !== WIRES && _isScene(id)) return _playScene(id);
    const w = style && style !== WIRES ? migrateFx(style) : null;
    return _wires(w && w !== "off" ? w : undefined);
}

/* ── one play per run ── */
let _lastKey = null, _lastAt = 0, _started = 0, _queue = 0, _waiting = false;
function _finish() {
    _waiting = false;
    const id = _scene();
    if (id) _play(_get("c2c.celebrations.easterEggs", true) && Math.random() < 0.018 ? "random" : undefined);
    if (_setting("chime", false) || _get("c2c.celebrations.sound", false)) _chime();
}
function _onSuccess(evt) {
    try {
        const key = evt?.detail?.prompt_id ?? null;
        const now = performance.now();
        if ((key && key === _lastKey) || now - _lastAt < 400) return;
        _lastKey = key; _lastAt = now;
        const min = Number(_setting("min_runtime_ms", 0)) || 0;
        if (min > 0 && _started && now - _started < min) return;
        if (_setting("queue_end_only", false) && _queue > 0) { _waiting = true; return; }   // the status event finishes it
        _finish();
    } catch (e) { __c2cReport("c2c_completion_fx", e); }
}
function _onStatus(evt) {
    const q = evt?.detail?.exec_info?.queue_remaining;
    if (typeof q !== "number") return;
    _queue = q;
    if (q === 0 && _waiting) _finish();
}

/* ── chooser, menu ── */
const _label = (id) => (id === WIRES ? "On the wires only" : id === "random" ? "Random" : FILMS.find(([f]) => f === id)?.[1] ?? id);
const OPTIONS = [
    ...LONE_WOLF_SCENES.map(([id, n]) => ({ text: n, value: id })),
    { text: "On the wires only (no full-screen effect)", value: WIRES },
    { text: "Random (from the chosen set)", value: "random" },
    ...FILMS.slice(LONE_WOLF_SCENES.length).map(([id, n]) => ({ text: `Legacy Film: ${n}`, value: id })),
    ...CLASSICS.map((id) => ({ text: `Classic: ${id}`, value: id })),
];
function _preview(id) {
    const why = _blocked();
    if (why) return why;
    _play(id);
    return "";
}
async function _openChooser() {
    try {
        const [g, clips] = await Promise.all([
            import(new URL("./c2c_film_fx/gallery.mjs", import.meta.url).href),
            _fetchClips(),
            _load(),
        ]);
        const clipEntries = [
            ...(clips.length ? [["clip-random", `Random Live-Action Clip (${clips.length})`]] : []),
            ...clips.map((c) => [c.id, `🎬 ${c.label} (${c.suggested_key})`]),
        ];
        g.openGallery({
            groups: [
                ["Live-Action Movie Clips (Real Characters — Spider-Man / VFX / MP4 / WebM)",
                 clips.length ? `${clips.length} clip(s) loaded from ${_clipsFolder}` : `Drop or upload real .mp4 / .webm / .gif clips into ${_clipsFolder || "user/c2c_completion_clips/"} (GPU green-screen, alpha & black-screen keyer built-in!)`,
                 clipEntries],
                ["Lone Wolf Cinema (default)", "obsidian black, deep violet, blood crimson — 0% idle GPU/RAM", LONE_WOLF_SCENES],
                ["Simple", "", [[WIRES, _label(WIRES)], ["random", "Random"]]],
                ["Legacy Film scenes", "optional legacy scenes", FILMS.slice(LONE_WOLF_SCENES.length)],
                ["Classics", "the earlier effects, back under their old names", CLASSICS.map((id) => [id, id])],
            ],
            current: () => _setting("style", DEFAULT_SCENE), choose: (id) => _put("style", id),
            set: _randomSet, setSet: (ids) => _put("random_set", ids.join(",")),
            preview: _preview, playing: () => _player?.playing() ?? null, title: _setting("title", "COMPLETED"),
            keyMode: () => _setting("clip_key_mode", "auto"),
            setKeyMode: (m) => _put("clip_key_mode", m),
            clipAudio: () => !!_setting("clip_audio", true),
            setClipAudio: (v) => _put("clip_audio", !!v),
            refresh: _openChooser,
        });
    } catch (e) { __c2cReport("completion_fx.chooser", e); }
}
function _menu() {
    const cur = _setting("style", WIRES), item = ([id, n]) => ({ content: `${id === cur ? "✓ " : "  "}${n}`, callback: () => { _put("style", id); if (id !== WIRES) _preview(id); } });
    return { content: "Finish scene (full screen)", has_submenu: true, submenu: { options: [
        { content: "Choose and preview (70+ scenes)...", callback: _openChooser }, item([WIRES, "On the wires only"]), item(["random", "Random"]), null,
        { content: "Lone Wolf Cinema (4)", has_submenu: true, submenu: { options: LONE_WOLF_SCENES.map(item) } },
        { content: "3D / Movie scenes (34)", has_submenu: true, submenu: { options: FILMS.slice(LONE_WOLF_SCENES.length).map(item) } },
        { content: "Classics (32)", has_submenu: true, submenu: { options: CLASSICS.map((id) => item([id, id])) } }] } };
}
/** Settings row: one button that opens the chooser. The value is the random set (ids with commas; empty = all). */
function _chooserRow() {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = "Choose and preview..."; b.className = "c2c-finish-chooser";
    b.style.cssText = "font:inherit;color:inherit;background:transparent;border:1px solid currentColor;border-radius:6px;padding:4px 12px;cursor:pointer";
    b.onclick = _openChooser;
    return b;
}

/** Old stores, once: values under mec.* move to c2c.*, old chime names get their new names. */
async function _migrateOnce() {
    const s = app.ui?.settings;
    if (!s) return;
    try {
        if (!_setting("migrated_l9424", false)) {
            for (const [k, d] of [["confetti", true], ["style", WIRES], ["intensity", "normal"], ["min_runtime_ms", 0], ["chime", false], ["chime_style", "arpeggio"]]) {
                const old = _get("mec.completion_fx." + k, undefined);
                if (old !== undefined && _setting(k, d) === d && old !== d) _put(k, old);
            }
            _put("migrated_l9424", true); _put("restored_l9510", true);
        } else if (!_setting("restored_l9510", false)) {
            // L9.424 folded the old style into a wire effect. Whoever then switched that off wanted no effect at all.
            if (_get(NOODLE_FX_SETTING, null) === "off" && _isScene(_setting("style", WIRES))) _put("confetti", false);
            _put("restored_l9510", true);
        }
        const cs = _setting("chime_style", null);
        if (cs && CHIME_ALIAS[cs]) _put("chime_style", CHIME_ALIAS[cs]);
    } catch (e) { __c2cReport("c2c_completion_fx.migrate", e); }
}

const P = "c2c.completion_fx.";
app.registerExtension({
    name: "C2C.CompletionFX",
    settings: [
        { id: P + "confetti", name: "Full-screen finish effect: on", type: "boolean", defaultValue: true, default: true,
          tooltip: "Off = the chosen full-screen effect never plays." },
        { id: P + "style", name: "Full-screen finish effect", type: "combo", options: OPTIONS, defaultValue: DEFAULT_SCENE, default: DEFAULT_SCENE,
          tooltip: "Plays once after a run that succeeds, instead of the effect on the wires. Click or Esc skips it." },
        { id: P + "random_set", name: "Full-screen finish effect: pictures, preview, random set", type: _chooserRow, defaultValue: "", default: "",
          tooltip: "See every effect, play it, and tick the ones Random may pick. Nothing ticked = all of them." },
        { id: P + "title", name: "Full-screen finish effect: title text", type: "text", defaultValue: "COMPLETED", default: "COMPLETED",
          tooltip: "The words of the film scenes. Some classics keep their own words." },
        { id: P + "intensity", name: "Full-screen finish effect: intensity", type: "combo", options: ["low", "normal", "high"], defaultValue: "normal", default: "normal",
          tooltip: "How many sparks and pieces, and how hard the picture shakes." },
        { id: P + "length", name: "Full-screen finish effect: length", type: "combo", options: ["short", "normal", "long"], defaultValue: "normal", default: "normal" },
        { id: P + "quality", name: "Full-screen finish effect: picture size", type: "combo", options: ["auto", "low", "medium", "high", "ultra"], defaultValue: "auto", default: "auto",
          tooltip: "auto renders crisp HD/QHD (up to 3.7MP); ultra renders up to native 4K (8.3MP)." },
        { id: P + "min_runtime_ms", name: "Finish effect + chime: skip if the run was shorter than (ms)", type: "number", defaultValue: 0, default: 0 },
        { id: P + "queue_end_only", name: "Finish effect + chime: only when the whole queue is done", type: "boolean", defaultValue: false, default: false },
        { id: P + "chime", name: "C2C finish chime: play when a run succeeds",
          type: "boolean", defaultValue: false, default: false },
        { id: P + "chime_style", name: "C2C finish chime: tone",
          type: "combo", options: CHIME_STYLES, defaultValue: "obsidian-pulse", default: "obsidian-pulse" },
        { id: P + "migrated_l9424", name: "C2C finish effect: settings migrated (internal)",
          type: "hidden", defaultValue: false, default: false },
        { id: P + "restored_l9510", name: "C2C finish effect: old effects restored (internal)",
          type: "hidden", defaultValue: false, default: false },
    ],
    commands: [
        { id: "C2C.CompletionFX.test", label: "Completion FX: preview current style", function: () => _play() },
        { id: "C2C.CompletionFX.choose", label: "Completion FX: choose and preview effects", function: () => _openChooser() },
    ],
    async setup() {
        await _migrateOnce();
        api.addEventListener("execution_start", () => { _started = performance.now(); });
        api.addEventListener("execution_success", _onSuccess);
        api.addEventListener("status", _onStatus);
        window.__C2C_FX = {
            play: _play, styles: [...SCENES, ...FX_IDS.filter((f) => f !== "off")], menu: _menu, choose: _openChooser,
            sceneActive: () => !!_scene(), stop: () => _player?.stop(), playing: () => _busy || !!_player?.playing(),
            render: async (id, ms, o) => (await _load()).render(id, ms, { ..._opts(), ...o }), release: () => _player?.release() ?? true,
        };
    },
});
