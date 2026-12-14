// Memoised dynamic loader for js/lazy/*.mjs modules (L9.526).
// ComfyUI eagerly loads every *.js under js/ at boot; .mjs files under
// js/lazy/ are served by the same static route as text/javascript but are
// skipped by the boot glob and fetched only on first user action.

import { app } from "../../scripts/app.js";

const _cache = new Map();
const _toasted = new Set();

export function lazyModule(relPath) {
    let url;
    try {
        url = new URL(relPath, import.meta.url).href;
    } catch (err) {
        console.error(`[C2C lazy] ${relPath}`, err);
        _toastOnce(relPath, err);
        return Promise.reject(err);
    }

    let pending = _cache.get(url);
    if (!pending) {
        pending = import(url).catch((err) => {
            console.error(`[C2C lazy] ${relPath}`, err);
            _toastOnce(relPath, err);
            throw err;
        });
        _cache.set(url, pending);
    }
    return pending;
}

function _toastOnce(relPath, err) {
    if (_toasted.has(relPath)) return;
    _toasted.add(relPath);
    try {
        app.extensionManager?.toast?.add?.({
            severity: "error",
            summary: "C2C failed to load UI module",
            detail: `${relPath}: ${err?.message || err}`,
            life: 6000,
        });
    } catch (_) {
        // Toast service unavailable; error already logged to console.
    }
}
