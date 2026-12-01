/**
 * c2c_ui/history_core.js - a shared in-editor undo / redo history of snapshots (L9.169 "shared undo/redo", A25 spec
 * 3.2). No DOM: Node-tested. Promoted from the identical copies in js/points_bbox_editor.js, js/spline_mask_editor.js
 * and js/spline_mask_tracker.js (each keeps its own snapshot() / restore(); the history is the shared part).
 * Graph-level undo stays with ComfyUI's ChangeTracker (c2c_ui/kit.js undoStep, js/_c2c_undo.js).
 *
 * License: Apache-2.0
 */

export class SnapshotHistory {
    /** @param {number} limit oldest snapshots are dropped past this many undo steps */
    constructor(limit = 80) {
        this.limit = Math.max(1, limit | 0);
        this.undoStack = [];
        this.redoStack = [];
    }

    /** Before a change: remember the state it changes from. A new change clears the redo side. */
    record(snapshot) {
        this.undoStack.push(snapshot);
        if (this.undoStack.length > this.limit) this.undoStack.shift();
        this.redoStack.length = 0;
    }

    /** Step back: returns the snapshot to restore (``current`` goes to redo), or null when there is none. */
    undo(current) {
        if (!this.undoStack.length) return null;
        this.redoStack.push(current);
        return this.undoStack.pop();
    }

    /** Step forward: returns the snapshot to restore (``current`` goes back to undo), or null. */
    redo(current) {
        if (!this.redoStack.length) return null;
        this.undoStack.push(current);
        return this.redoStack.pop();
    }

    get canUndo() { return this.undoStack.length > 0; }
    get canRedo() { return this.redoStack.length > 0; }

    clear() {
        this.undoStack.length = 0;
        this.redoStack.length = 0;
    }
}
