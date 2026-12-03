/**
 * c2c_completion_fx.js — finish chime + the public completion-FX hook (L9.424 wave 2).
 *
 * There is ONE completion system now: the noodle completion FX drawn on the wires that ran
 * (c2c_noodle_styles.js, setting `mec.noodle.completion_fx`). The old full-screen celebration
 * engine that lived here (33 franchise-named confetti/sprite styles, 41 canvas-blur calls) is
 * retired; this file keeps only:
 *   - the finish chime (c2c.completion_fx.chime / chime_style, generic tone names);
 *   - `window.__C2C_FX = { play(style?), styles }` — c2c_celebrations.js and manual triggers still
 *     call it; it forwards to the noodle FX (`window.__c2cNoodleFX.preview`), so nothing double-fires;
 *   - a one-time migration: a run-success celebration that was switched OFF turns the noodle FX
 *     off; a chosen old style maps to the nearest generic FX (engine LEGACY_FX_ALIAS).
 */

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { reportFailure as __c2cReport } from "./_c2c_report.js";
import { migrateFx, FX_IDS, DEFAULT_FX } from "./c2c_noodle_engine.js";

const NOODLE_FX_SETTING = "mec.noodle.completion_fx";
const CHIME_STYLES = ["arpeggio", "square-arp", "low-saw", "hum-clash"];
const CHIME_ALIAS = { mario: "square-arp", tron: "low-saw", saber: "hum-clash" };

function _get(id, dflt) {
    try {
        const v = app.ui.settings.getSettingValue(id);
        return v === undefined || v === null || v === "" ? dflt : v;
    } catch (_) { return dflt; }
}
function _setting(k, dflt) {
    const v = _get("c2c.completion_fx." + k, undefined);
    return v !== undefined ? v : _get("mec.completion_fx." + k, dflt);
}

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
        const raw = _setting("chime_style", "arpeggio");
        const style = CHIME_ALIAS[raw] || raw;
        if (style === "square-arp") {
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

/* ── public hook: forwards to the ONE noodle FX system ── */
function _play(style) {
    try { window.dispatchEvent(new CustomEvent("c2c:completion_fx", { detail: { style: style ?? null } })); } catch { /* test hook */ }
    const fx = window.__c2cNoodleFX;
    if (!fx) return false;
    const id = style ? migrateFx(style) : null;
    return fx.preview(id && id !== "off" ? id : undefined);
}

let _lastKey = null, _lastAt = 0;
function _onSuccess(evt) {
    try {
        const key = evt?.detail?.prompt_id ?? null;
        const now = performance.now();
        if ((key && key === _lastKey) || now - _lastAt < 400) return;
        _lastKey = key; _lastAt = now;
        if (_setting("chime", false)) _chime();
    } catch { /* ignore */ }
}

async function _migrateOnce() {
    const s = app.ui?.settings;
    if (!s || _get("c2c.completion_fx.migrated_l9424", false)) return;
    try {
        const enabled = _setting("confetti", true);
        const oldStyle = _setting("style", null);
        const cur = _get(NOODLE_FX_SETTING, null);
        let next = null;
        if (enabled === false) next = "off";
        else if (oldStyle && oldStyle !== "confetti" && (cur === null || cur === DEFAULT_FX)) next = migrateFx(oldStyle);
        if (next && FX_IDS.includes(next) && next !== cur) {
            s.setSettingValue(NOODLE_FX_SETTING, next);
            console.log(`[C2C.CompletionFX] celebration settings folded into ${NOODLE_FX_SETTING} = ${next}`);
        }
        const cs = _setting("chime_style", null);
        if (cs && CHIME_ALIAS[cs]) s.setSettingValue("c2c.completion_fx.chime_style", CHIME_ALIAS[cs]);
        s.setSettingValue("c2c.completion_fx.migrated_l9424", true);
    } catch (e) { __c2cReport("c2c_completion_fx.migrate", e); }
}

app.registerExtension({
    name: "C2C.CompletionFX",
    settings: [
        { id: "c2c.completion_fx.chime", name: "C2C finish chime: play when a run succeeds",
          type: "boolean", defaultValue: false, default: false },
        { id: "c2c.completion_fx.chime_style", name: "C2C finish chime: tone",
          type: "combo", options: CHIME_STYLES, defaultValue: "arpeggio", default: "arpeggio" },
        { id: "c2c.completion_fx.migrated_l9424", name: "C2C finish effect: settings migrated (internal)",
          type: "hidden", defaultValue: false, default: false },
    ],
    commands: [
        { id: "C2C.CompletionFX.test", label: "Completion FX: preview current style", function: () => _play() },
    ],
    async setup() {
        await _migrateOnce();
        api.addEventListener("execution_success", _onSuccess);
        window.__C2C_FX = { play: _play, styles: FX_IDS.filter((f) => f !== "off") };
    },
});
