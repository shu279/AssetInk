/**
 * Command-based Undo/Redo history stack for AssetInk.
 *
 * Designed to support:
 * - #3: Single-layer stroke, erase, and clear pixel patches (exact ImageData round-trip).
 * - #5: Multi-layer commands tagged with immutable layerId (plus layer add/remove/reorder).
 * - #6: Compound pixel + semantic material mask patches in a single undoable step.
 * - #13: Committing manual generation results into a layer's drawing bitmap.
 */

export class HistoryManager {
  constructor({ maxEntries = 100 } = {}) {
    this.maxEntries = Math.max(1, maxEntries);
    this.undoStack = [];
    this.redoStack = [];
    this._nextId = 1;
    this._listeners = new Set();
  }

  get undoCount() {
    return this.undoStack.length;
  }

  get redoCount() {
    return this.redoStack.length;
  }

  canUndo() {
    return this.undoStack.length > 0;
  }

  canRedo() {
    return this.redoStack.length > 0;
  }

  /**
   * Push an already-applied command onto the undo stack and clear the redo stack.
   */
  push(command) {
    if (!command || typeof command.undo !== 'function' || typeof command.redo !== 'function') {
      throw new TypeError('History command must provide undo() and redo() functions.');
    }
    const entry = {
      id: this._nextId++,
      type: command.type || 'edit',
      label: command.label || command.type || 'Edit',
      layerId: command.layerId || null,
      meta: command.meta || {},
      undo: command.undo,
      redo: command.redo,
      timestamp: Date.now(),
    };
    this.undoStack.push(entry);
    if (this.undoStack.length > this.maxEntries) {
      this.undoStack.splice(0, this.undoStack.length - this.maxEntries);
    }
    this.redoStack.length = 0;
    this._emit('push', entry);
    return entry;
  }

  undo() {
    if (!this.canUndo()) {
      return null;
    }
    const entry = this.undoStack.pop();
    entry.undo();
    this.redoStack.push(entry);
    this._emit('undo', entry);
    return entry;
  }

  redo() {
    if (!this.canRedo()) {
      return null;
    }
    const entry = this.redoStack.pop();
    entry.redo();
    this.undoStack.push(entry);
    this._emit('redo', entry);
    return entry;
  }

  clear() {
    if (this.undoStack.length === 0 && this.redoStack.length === 0) {
      return;
    }
    this.undoStack.length = 0;
    this.redoStack.length = 0;
    this._emit('clear', null);
  }

  getState() {
    return {
      canUndo: this.canUndo(),
      canRedo: this.canRedo(),
      undoCount: this.undoStack.length,
      redoCount: this.redoStack.length,
      lastLabel: this.undoStack.length > 0 ? this.undoStack[this.undoStack.length - 1].label : null,
      nextRedoLabel: this.redoStack.length > 0 ? this.redoStack[this.redoStack.length - 1].label : null,
    };
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit(action, entry) {
    const state = this.getState();
    for (const listener of this._listeners) {
      listener({ action, entry, state });
    }
  }
}

/**
 * Helper to create an exact dirty-rect pixel patch command (with optional companion hooks
 * so #6 can revert/reapply semantic material mask patches atomically).
 */
export function createPixelPatchCommand({
  type = 'stroke',
  label = 'Stroke',
  layerId,
  rect,
  beforeData,
  afterData,
  applyPatch,
  onUndoExtra = null,
  onRedoExtra = null,
  meta = {},
}) {
  return {
    type,
    label,
    layerId,
    meta: { ...meta, rect: { ...rect } },
    undo() {
      applyPatch(layerId, beforeData, rect);
      if (typeof onUndoExtra === 'function') {
        onUndoExtra();
      }
    },
    redo() {
      applyPatch(layerId, afterData, rect);
      if (typeof onRedoExtra === 'function') {
        onRedoExtra();
      }
    },
  };
}
