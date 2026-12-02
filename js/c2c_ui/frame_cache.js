/**
 * c2c_ui/frame_cache.js - bounded cache of decoded preview frames (L9.410 idea 2).
 *
 * A byte budget becomes a frame capacity; the frames kept are the `capacity` nearest the playhead (ahead first on a
 * tie, so playback stays warm). Entries outside that window are evicted least-recently-used first; the playhead frame
 * is never evicted. Pure logic (no DOM): the caller loads what `wanted()` lists, `set()`s it, and frees what `evict()`
 * hands to its callback. `runs()` gives the cached index ranges for a thin cache bar under the timeline.
 *
 * Budget + LRU idea after ComfyUI-OCIO web/ocio_io.js _PLAYER_TEX_BUDGET / _playerTouch / _playerEvict (Apache-2.0,
 * read-only reference copy in the workspace third_party/ComfyUI-OCIO); rewritten as a pure window-around-the-playhead
 * core, no code copied verbatim.
 *
 * License: Apache-2.0
 */

/** 1 GiB: a 1080p (1920x1080 RGBA = 8.29 MB) 120-frame clip = 995 MB fits in full; the player's default 480 px
 *  previews fit 2000+ frames. */
export const DEFAULT_FRAME_BUDGET_BYTES = 1024 * 1024 * 1024;

/** Decoded size of one RGBA frame. */
export function frameBytes(w, h) {
    return Math.max(1, Math.round(w) || 1) * Math.max(1, Math.round(h) || 1) * 4;
}

/** Frames that fit the budget (at least 1, at most count). */
export function cacheCapacity(budgetBytes, bytesPerFrame, count) {
    const n = Math.max(0, count | 0);
    if (!n) return 0;
    const fit = Math.floor(Math.max(0, budgetBytes) / Math.max(1, bytesPerFrame));
    return Math.max(1, Math.min(n, fit));
}

/** The `capacity` indices nearest `center` in [0, count), nearest first (ahead before behind on a tie). */
export function cacheWindow(center, count, capacity) {
    const n = Math.max(0, count | 0);
    const cap = Math.min(n, Math.max(0, capacity | 0));
    const c = Math.max(0, Math.min(n - 1, center | 0));
    const out = [];
    if (!cap) return out;
    out.push(c);
    for (let d = 1; out.length < cap && d < n; d++) {
        if (c + d < n) out.push(c + d);
        if (out.length < cap && c - d >= 0) out.push(c - d);
    }
    return out;
}

/** Contiguous [first, last] ranges of the given indices. */
export function indexRuns(indices) {
    const s = [...indices].map((i) => i | 0).sort((a, b) => a - b);
    const runs = [];
    for (const i of s) {
        const r = runs[runs.length - 1];
        if (r && i <= r[1] + 1) r[1] = Math.max(r[1], i);
        else runs.push([i, i]);
    }
    return runs;
}

export class FrameCache {
    constructor({ count = 0, bytesPerFrame = 1, budgetBytes = DEFAULT_FRAME_BUDGET_BYTES } = {}) {
        this.count = Math.max(0, count | 0);
        this.budgetBytes = budgetBytes;
        this.entries = new Map();           // index -> value, insertion order = LRU order (oldest first)
        this.setFrameBytes(bytesPerFrame);
    }

    setFrameBytes(bytesPerFrame) {
        this.bytesPerFrame = Math.max(1, bytesPerFrame | 0);
        this.capacity = cacheCapacity(this.budgetBytes, this.bytesPerFrame, this.count);
    }

    get size() { return this.entries.size; }
    get bytes() { return this.entries.size * this.bytesPerFrame; }
    has(i) { return this.entries.has(i | 0); }

    /** Value of frame i (marks it most recently used), or undefined. */
    get(i) {
        i |= 0;
        if (!this.entries.has(i)) return undefined;
        const v = this.entries.get(i);
        this.entries.delete(i);
        this.entries.set(i, v);
        return v;
    }

    set(i, v) {
        i |= 0;
        this.entries.delete(i);
        this.entries.set(i, v);
    }

    /** Indices around `center` that should be cached but are not (nearest first); `skip(i)` excludes in-flight ones. */
    wanted(center, skip = null) {
        return cacheWindow(center, this.count, this.capacity).filter((i) => !this.entries.has(i) && !(skip && skip(i)));
    }

    /** Evict until size <= capacity: entries outside the playhead window first (least recently used first), never
     *  `center`. Returns the evicted indices; `onEvict(i, value)` frees each one. */
    evict(center, onEvict = null) {
        const out = [];
        if (this.entries.size <= this.capacity) return out;
        const keep = new Set(cacheWindow(center, this.count, this.capacity));
        for (const [i, v] of [...this.entries]) {
            if (this.entries.size <= this.capacity) break;
            if (keep.has(i) || i === (center | 0)) continue;
            this.entries.delete(i);
            out.push(i);
            if (onEvict) onEvict(i, v);
        }
        return out;
    }

    /** Drop everything; `onEvict(i, value)` frees each entry. */
    clear(onEvict = null) {
        const all = [...this.entries];
        this.entries.clear();
        if (onEvict) for (const [i, v] of all) onEvict(i, v);
        return all.length;
    }

    /** Cached [first, last] index ranges (for the cache bar). */
    runs() { return indexRuns(this.entries.keys()); }
}
