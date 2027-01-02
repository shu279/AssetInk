/**
 * Document and Multi-Layer Store for AssetInk (Issues #3 & #5).
 *
 * Layer model (#5 contract for #6, #12, #13, #14, #15):
 * - Up to 10 layers (MAX_LAYERS = 10) ordered bottom-to-top (index 0 = bottom, length-1 = top).
 * - Each layer has a strictly monotonic, immutable layer_id ("layer_01", "layer_02", ...)
 *   independent of z-order and never reused even after deletion.
 * - Committed layer content is stored in two separate RGBA canvases of exact (width, height):
 *     1. committedCanvas: confirmed AI generation results (#13)
 *     2. drawingCanvas: user hand-drawn strokes (#3/#5)
 *   Both are composited together (committed -> drawing) as the layer's generation input and
 *   PNG export, and both are erased & restored together on the active layer.
 * - Unconfirmed previews live in a completely separate display-only previewCanvas with
 *   previewRevision. Showing, updating, or clearing a preview NEVER modifies drawingCanvas,
 *   committedCanvas, editRevision, generation input, or undo history.
 * - editRevision starts at 0 and increments by 1 on every committed state change for that
 *   layer (brush stroke, eraser stroke, layer clear, generation commit, pixel undo/redo, or
 *   undo-restore of a deleted layer).
 */

import { clamp, validateCanvasDimensions } from './coordinates.js';
import { SemanticMaskBuffer, exportRegionMaskPngBase64 } from './semanticMask.js';

export const DEFAULT_CANVAS_WIDTH = 512;
export const DEFAULT_CANVAS_HEIGHT = 512;
export const MAX_LAYERS = 10;

export function isMaskDataEmpty(data) {
  if (!data || data.length === 0) return true;
  const byteOffset = data.byteOffset;
  const byteLength = data.byteLength;
  const u32Len = (byteLength / 4) | 0;

  if ((byteOffset & 3) === 0) {
    const u32 = new Uint32Array(data.buffer, byteOffset, u32Len);
    for (let i = 0; i < u32Len; i += 1) {
      if (u32[i] !== 0) return false;
    }
    if ((data.length & 1) !== 0) {
      if (data[data.length - 1] !== 0) return false;
    }
  } else {
    for (let i = 0; i < data.length; i += 1) {
      if (data[i] !== 0) return false;
    }
  }
  return true;
}

export function computeNonZeroIndicesFromData(data) {
  const present = new Set();
  if (!data || data.length === 0) return present;
  const byteOffset = data.byteOffset;
  const byteLength = data.byteLength;
  const u32Len = (byteLength / 4) | 0;

  if ((byteOffset & 3) === 0) {
    const u32 = new Uint32Array(data.buffer, byteOffset, u32Len);
    for (let i = 0; i < u32Len; i += 1) {
      if (u32[i] !== 0) {
        const v0 = data[i * 2];
        const v1 = data[i * 2 + 1];
        if (v0 !== 0) present.add(v0);
        if (v1 !== 0) present.add(v1);
      }
    }
    if ((data.length & 1) !== 0) {
      const v = data[data.length - 1];
      if (v !== 0) present.add(v);
    }
  } else {
    for (let i = 0; i < data.length; i += 1) {
      const v = data[i];
      if (v !== 0) present.add(v);
    }
  }
  return present;
}

export function computeMaskDataBounds(data, width, height, targetMaskIndex = null) {
  if (!data || width <= 0 || height <= 0 || data.length === 0) {
    return { empty: true, bounds: null, pixelCount: 0 };
  }

  const byteOffset = data.byteOffset;
  const isAligned32 = (byteOffset & 3) === 0;

  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let count = 0;

  if (targetMaskIndex === null || targetMaskIndex === undefined) {
    for (let y = 0; y < height; y += 1) {
      const rowOffset = y * width;
      let rowHasNonZero = false;

      if (isAligned32 && width >= 4) {
        const rowByteStart = byteOffset + rowOffset * 2;
        if ((rowByteStart & 3) === 0) {
          const rowU32Len = (width / 2) | 0;
          const rowU32 = new Uint32Array(data.buffer, rowByteStart, rowU32Len);
          for (let k = 0; k < rowU32Len; k += 1) {
            if (rowU32[k] !== 0) {
              rowHasNonZero = true;
              break;
            }
          }
          if (!rowHasNonZero && (width & 1) !== 0) {
            if (data[rowOffset + width - 1] !== 0) {
              rowHasNonZero = true;
            }
          }
        } else {
          for (let x = 0; x < width; x += 1) {
            if (data[rowOffset + x] !== 0) {
              rowHasNonZero = true;
              break;
            }
          }
        }
      } else {
        for (let x = 0; x < width; x += 1) {
          if (data[rowOffset + x] !== 0) {
            rowHasNonZero = true;
            break;
          }
        }
      }

      if (!rowHasNonZero) continue;

      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      for (let x = 0; x < width; x += 1) {
        const v = data[rowOffset + x];
        if (v !== 0) {
          count += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
      }
    }
  } else {
    const target = targetMaskIndex & 0xffff;
    if (target === 0) {
      return { empty: true, bounds: null, pixelCount: 0 };
    }
    for (let y = 0; y < height; y += 1) {
      const rowOffset = y * width;
      let rowHasTarget = false;
      for (let x = 0; x < width; x += 1) {
        if (data[rowOffset + x] === target) {
          rowHasTarget = true;
          break;
        }
      }
      if (!rowHasTarget) continue;

      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      for (let x = 0; x < width; x += 1) {
        if (data[rowOffset + x] === target) {
          count += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
      }
    }
  }

  if (count === 0 || maxX < 0) {
    return { empty: true, bounds: null, pixelCount: 0 };
  }

  return {
    empty: false,
    pixelCount: count,
    bounds: {
      x: minX,
      y: minY,
      width: maxX - minX + 1,
      height: maxY - minY + 1,
    },
  };
}

function isCanvasTransparent(ctx, width, height) {
  if (!ctx || width <= 0 || height <= 0) return true;
  const imgData = ctx.getImageData(0, 0, width, height);
  const data = imgData && imgData.data;
  if (!data || data.length === 0) return true;
  const byteOffset = data.byteOffset;
  const byteLength = data.byteLength;
  if ((byteOffset & 3) === 0 && (byteLength & 3) === 0) {
    const u32 = new Uint32Array(data.buffer, byteOffset, byteLength >>> 2);
    for (let i = 0; i < u32.length; i += 1) {
      if (u32[i] !== 0 && data[(i << 2) + 3] !== 0) {
        return false;
      }
    }
    return true;
  }
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] !== 0) return false;
  }
  return true;
}

function discardPreview(layer) {
  layer.previewCanvas = null;
  layer.previewCtx = null;
  layer.previewRevision = null;
  layer.previewRequestId = null;
  layer.previewMeta = null;
}

function defaultCreateCanvas(width, height) {
  if (typeof document === 'undefined') {
    throw new Error('No document available; provide a custom createCanvas factory for headless use.');
  }
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

export function stripPngDataUrlPrefix(dataUrl) {
  const prefix = 'data:image/png;base64,';
  return dataUrl.startsWith(prefix) ? dataUrl.slice(prefix.length) : dataUrl;
}

/**
 * Decode a raw Base64 (or data:image/png;base64,...) PNG string into an HTMLImageElement.
 * Shared helper for #10/#12/#13 preview and commit flows.
 */
export function decodePngBase64(pngBase64) {
  return new Promise((resolve, reject) => {
    if (typeof Image === 'undefined') {
      reject(new Error('Image constructor is not available in this environment.'));
      return;
    }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to decode PNG base64 image.'));
    img.src = pngBase64.startsWith('data:')
      ? pngBase64
      : `data:image/png;base64,${pngBase64}`;
  });
}

function getSourceDimensions(source) {
  if (!source) return null;
  const width = Number(source.naturalWidth || source.videoWidth || source.width);
  const height = Number(source.naturalHeight || source.videoHeight || source.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

function writeSourceToContext(ctx, source, width, height) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1.0;
  ctx.clearRect(0, 0, width, height);
  if (typeof ImageData !== 'undefined' && source instanceof ImageData) {
    ctx.putImageData(source, 0, 0);
  } else {
    ctx.drawImage(source, 0, 0, width, height);
  }
  ctx.restore();
}

export class LayerStore {
  constructor({
    width = DEFAULT_CANVAS_WIDTH,
    height = DEFAULT_CANVAS_HEIGHT,
    maxLayers = MAX_LAYERS,
    createCanvas = defaultCreateCanvas,
  } = {}) {
    this.maxLayers = Math.max(1, maxLayers);
    this._createCanvas = createCanvas;
    this._listeners = new Set();
    this._layerSeq = 0;
    this.documentEpoch = 0;
    this.paletteStore = null;
    this.width = DEFAULT_CANVAS_WIDTH;
    this.height = DEFAULT_CANVAS_HEIGHT;
    this.layers = [];
    this.activeLayerId = null;
    this._frozenPreviewLayers = new Set();

    this.resetDocument(width, height);
  }

  setPaletteStore(paletteStore) {
    this.paletteStore = paletteStore || null;
  }

  /**
   * Create a brand-new transparent RGBA document with exact integer pixel dimensions.
   * Increments documentEpoch so #12 can reject in-flight responses from before reset.
   */
  resetDocument(width, height) {
    const dims = validateCanvasDimensions(width, height);
    this.documentEpoch += 1;
    this.width = dims.width;
    this.height = dims.height;
    this._layerSeq = 0;
    if (this._frozenPreviewLayers) {
      this._frozenPreviewLayers.clear();
    }
    const initialLayer = this._createLayerRecord('Layer 1');
    this.layers = [initialLayer];
    this.activeLayerId = initialLayer.id;
    this._emit('document:reset', {
      width: this.width,
      height: this.height,
      layerId: initialLayer.id,
      documentEpoch: this.documentEpoch,
    });
    return initialLayer;
  }

  _createLayerRecord(name) {
    this._layerSeq += 1;
    const id = `layer_${String(this._layerSeq).padStart(2, '0')}`;

    const drawingCanvas = this._createCanvas(this.width, this.height);
    const drawingCtx = drawingCanvas.getContext('2d', { willReadFrequently: true });
    drawingCtx.clearRect(0, 0, this.width, this.height);

    const committedCanvas = this._createCanvas(this.width, this.height);
    const committedCtx = committedCanvas.getContext('2d', { willReadFrequently: true });
    committedCtx.clearRect(0, 0, this.width, this.height);

    const compositeCanvas = this._createCanvas(this.width, this.height);
    const compositeCtx = compositeCanvas.getContext('2d', { willReadFrequently: true });
    compositeCtx.clearRect(0, 0, this.width, this.height);

    return {
      id,
      name: name || `Layer ${this._layerSeq}`,
      visible: true,
      opacity: 1.0,
      editRevision: 0,
      autoPreviewEnabled: false,
      drawingCanvas,
      drawingCtx,
      committedCanvas,
      committedCtx,
      compositeCanvas,
      compositeCtx,
      // Display-only preview overlay (never included in generation input or undo history).
      previewCanvas: null,
      previewCtx: null,
      previewRevision: null,
      previewRequestId: null,
      previewMeta: null,
      previewVisible: true,
      previewFenceEpoch: 0,
      previewFencedRevision: null,
      // Per-layer semantic material index map (Issue #6), exact (width, height).
      semanticMask: new SemanticMaskBuffer(this.width, this.height),
    };
  }

  getLayerSemanticMask(layerId = this.activeLayerId) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    return layer.semanticMask;
  }

  /**
   * Fast 4-byte-at-a-time (Uint32Array) inspection to check if a layer's semanticMask
   * is completely empty (all 0), with safe handling of odd buffer lengths.
   */
  isLayerMaskEmpty(layerId = this.activeLayerId) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    return isMaskDataEmpty(layer.semanticMask.data);
  }

  /**
   * Fast Uint32Array-accelerated scan to compute the Set of non-zero material mask indices
   * present on a layer's semanticMask, avoiding per-pixel overhead on large zero-runs.
   */
  computeNonZeroMaskIndices(layerId = this.activeLayerId) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    return computeNonZeroIndicesFromData(layer.semanticMask.data);
  }

  /**
   * Fast bounding box and pixel count computation for a layer's semanticMask.
   * If targetMaskIndex is specified, bounds are computed for that specific maskIndex;
   * otherwise, bounds cover all non-zero pixels.
   */
  getLayerMaskBounds(layerId = this.activeLayerId, targetMaskIndex = null) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    const mask = layer.semanticMask;
    return computeMaskDataBounds(mask.data, mask.width, mask.height, targetMaskIndex);
  }

  /**
   * Fast clone of layer's semanticMask data buffer using typed array slice.
   */
  cloneLayerSemanticMaskData(layerId = this.activeLayerId) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    return layer.semanticMask.data.slice();
  }

  /**
   * Fast dirty-rect patch application to layer's semanticMask, with row-span
   * and contiguous-block optimizations.
   */
  patchLayerSemanticMask(layerId = this.activeLayerId, rect, patch) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    const mask = layer.semanticMask;
    if (!(patch instanceof Uint16Array) || patch.length !== rect.width * rect.height) {
      throw new RangeError('patchLayerSemanticMask: patch size mismatch.');
    }
    const rw = rect.width;
    const rh = rect.height;
    const rx = rect.x;
    const ry = rect.y;
    const mw = mask.width;
    const data = mask.data;

    // Fast contiguous full-width row span
    if (rx === 0 && rw === mw) {
      data.set(patch, ry * mw);
      return;
    }

    for (let row = 0; row < rh; row += 1) {
      const dstStart = (ry + row) * mw + rx;
      const srcStart = row * rw;
      data.set(patch.subarray(srcStart, srcStart + rw), dstStart);
    }
  }

  getLayers() {
    return this.layers;
  }

  getLayer(layerId) {
    return this.layers.find((layer) => layer.id === layerId) || null;
  }

  getLayerIndex(layerId) {
    return this.layers.findIndex((layer) => layer.id === layerId);
  }

  getActiveLayer() {
    return this.getLayer(this.activeLayerId) || this.layers[0] || null;
  }

  setActiveLayer(layerId) {
    const layer = this.getLayer(layerId);
    if (!layer) {
      return { ok: false, reason: 'not_found', layerId };
    }
    const prevActiveLayerId = this.activeLayerId;
    if (prevActiveLayerId === layer.id) {
      return { ok: true, layerId: layer.id, prevActiveLayerId, changed: false };
    }
    this.activeLayerId = layer.id;
    this._emit('layer:active', { layerId: layer.id, prevActiveLayerId });
    return { ok: true, layerId: layer.id, prevActiveLayerId, changed: true };
  }

  isLayerEmptyUnused(layerOrId, { checkPixels = true } = {}) {
    const layer = typeof layerOrId === 'string' ? this.getLayer(layerOrId) : layerOrId;
    if (!layer) return false;
    if (layer.editRevision !== 0) return false;
    if (!isMaskDataEmpty(layer.semanticMask.data)) return false;
    if (!checkPixels) return true;
    return (
      isCanvasTransparent(layer.drawingCtx, this.width, this.height) &&
      isCanvasTransparent(layer.committedCtx, this.width, this.height)
    );
  }

  findEmptyUnusedLayer({ preferNonActive = true, checkPixels = true } = {}) {
    if (this.layers.length === 0) return null;
    const activeIdx = this.getLayerIndex(this.activeLayerId);
    if (preferNonActive && activeIdx >= 0) {
      for (let i = activeIdx + 1; i < this.layers.length; i += 1) {
        if (this.isLayerEmptyUnused(this.layers[i], { checkPixels })) {
          return this.layers[i];
        }
      }
      for (let i = 0; i < activeIdx; i += 1) {
        if (this.isLayerEmptyUnused(this.layers[i], { checkPixels })) {
          return this.layers[i];
        }
      }
      if (this.isLayerEmptyUnused(this.layers[activeIdx], { checkPixels })) {
        return this.layers[activeIdx];
      }
      return null;
    }
    for (let i = 0; i < this.layers.length; i += 1) {
      if (this.isLayerEmptyUnused(this.layers[i], { checkPixels })) {
        return this.layers[i];
      }
    }
    return null;
  }

  hasEmptyUnusedLayer({ checkPixels = false } = {}) {
    return Boolean(this.findEmptyUnusedLayer({ preferNonActive: false, checkPixels }));
  }

  /**
   * Add a new layer, optionally initialized with placed pixels (up to maxLayers = 10).
   * Attempting to add beyond maxLayers returns { ok: false, reason: 'max_layers_reached' }
   * without touching any existing layer.
   */
  addLayer({
    name, insertAboveActive = true, index = null, initialPixels = null, autoPreviewEnabled = false,
  } = {}) {
    if (this.layers.length >= this.maxLayers) {
      return {
        ok: false,
        reason: 'max_layers_reached',
        maxLayers: this.maxLayers,
        count: this.layers.length,
      };
    }

    const prevActiveLayerId = this.activeLayerId;
    const layer = this._createLayerRecord(name);
    // Populate the layer before notifying autosave, preview scheduling and history.
    layer.autoPreviewEnabled = Boolean(autoPreviewEnabled);
    if (initialPixels) {
      layer.drawingCtx.putImageData(initialPixels, 0, 0);
      layer.editRevision = 1;
    }

    let insertIndex;
    if (Number.isInteger(index)) {
      insertIndex = clamp(index, 0, this.layers.length);
    } else if (insertAboveActive) {
      const activeIdx = this.getLayerIndex(this.activeLayerId);
      insertIndex = activeIdx >= 0 ? activeIdx + 1 : this.layers.length;
    } else {
      insertIndex = this.layers.length;
    }

    this.layers.splice(insertIndex, 0, layer);
    this.activeLayerId = layer.id;
    this._emit('layers:change', {
      action: 'add',
      layerId: layer.id,
      index: insertIndex,
      count: this.layers.length,
    });
    return {
      ok: true,
      layer,
      index: insertIndex,
      prevActiveLayerId,
    };
  }

  /**
   * Remove a layer by immutable layerId (keeps at least 1 layer in the document).
   * Preserves the LayerRecord's backing canvases so Undo can restore it bit-for-bit.
   */
  deleteLayer(layerId) {
    if (this.layers.length <= 1) {
      return { ok: false, reason: 'min_layers_reached', count: this.layers.length };
    }
    const idx = this.getLayerIndex(layerId);
    if (idx < 0) {
      return { ok: false, reason: 'not_found', layerId };
    }

    const prevActiveLayerId = this.activeLayerId;
    const [removedLayer] = this.layers.splice(idx, 1);

    if (this.activeLayerId === removedLayer.id) {
      const nextIdx = Math.min(idx, this.layers.length - 1);
      this.activeLayerId = this.layers[nextIdx].id;
    }

    this._emit('layers:change', {
      action: 'delete',
      layerId: removedLayer.id,
      removedIndex: idx,
      activeLayerId: this.activeLayerId,
      count: this.layers.length,
    });
    return {
      ok: true,
      removedLayer,
      removedIndex: idx,
      prevActiveLayerId,
      nextActiveLayerId: this.activeLayerId,
    };
  }

  /**
   * Re-insert an existing LayerRecord (used by Undo of deleteLayer / Redo of addLayer).
   * Clears any stale preview and bumps editRevision when requested so pre-delete in-flight
   * responses cannot attach to the restored layer.
   */
  restoreLayer(layerRecord, index, nextActiveLayerId = null, { bumpRevision = true } = {}) {
    if (!layerRecord) {
      return { ok: false, reason: 'invalid_layer' };
    }
    if (this.getLayer(layerRecord.id)) {
      return { ok: false, reason: 'already_exists', layerId: layerRecord.id };
    }
    if (this.layers.length >= this.maxLayers) {
      return { ok: false, reason: 'max_layers_reached', maxLayers: this.maxLayers };
    }

    const insertIndex = clamp(Number.isInteger(index) ? index : this.layers.length, 0, this.layers.length);
    discardPreview(layerRecord);
    if (bumpRevision) {
      layerRecord.editRevision += 1;
    }

    this.layers.splice(insertIndex, 0, layerRecord);
    if (nextActiveLayerId && this.getLayer(nextActiveLayerId)) {
      this.activeLayerId = nextActiveLayerId;
    } else {
      this.activeLayerId = layerRecord.id;
    }

    this._emit('layers:change', {
      action: 'restore',
      layerId: layerRecord.id,
      index: insertIndex,
      activeLayerId: this.activeLayerId,
      count: this.layers.length,
    });
    return { ok: true, layer: layerRecord, index: insertIndex };
  }

  /**
   * Reorder a layer by immutable layerId to target z-order index (0 = bottom, length-1 = top).
   * Never mutates layer.id, editRevision, or pixel buffers.
   */
  moveLayer(layerId, toIndex) {
    const fromIndex = this.getLayerIndex(layerId);
    if (fromIndex < 0) {
      return { ok: false, reason: 'not_found', layerId };
    }
    const targetIndex = clamp(Math.trunc(Number(toIndex)), 0, this.layers.length - 1);
    if (fromIndex === targetIndex) {
      return { ok: false, reason: 'no_change', layerId, fromIndex, toIndex: targetIndex };
    }

    const [layer] = this.layers.splice(fromIndex, 1);
    this.layers.splice(targetIndex, 0, layer);
    this._emit('layers:change', {
      action: 'reorder',
      layerId: layer.id,
      fromIndex,
      toIndex: targetIndex,
    });
    return { ok: true, layerId: layer.id, fromIndex, toIndex: targetIndex };
  }

  moveLayerUp(layerId) {
    const idx = this.getLayerIndex(layerId);
    if (idx < 0) return { ok: false, reason: 'not_found', layerId };
    return this.moveLayer(layerId, idx + 1);
  }

  moveLayerDown(layerId) {
    const idx = this.getLayerIndex(layerId);
    if (idx < 0) return { ok: false, reason: 'not_found', layerId };
    return this.moveLayer(layerId, idx - 1);
  }

  setLayerVisible(layerId, visible) {
    const layer = this.getLayer(layerId);
    if (!layer) return { ok: false, reason: 'not_found', layerId };
    const next = Boolean(visible);
    if (layer.visible === next) return { ok: true, layerId: layer.id, visible: next, changed: false };
    layer.visible = next;
    this._emit('layer:visibility', { layerId: layer.id, visible: next });
    return { ok: true, layerId: layer.id, visible: next, changed: true };
  }

  setLayerAutoPreview(layerId, enabled) {
    const layer = this.getLayer(layerId);
    if (!layer) return { ok: false, reason: 'not_found', layerId };
    const next = Boolean(enabled);
    if (layer.autoPreviewEnabled === next) {
      return { ok: true, layerId: layer.id, autoPreviewEnabled: next, changed: false };
    }
    layer.autoPreviewEnabled = next;
    this._emit('layer:autoPreview', { layerId: layer.id, autoPreviewEnabled: next });
    return { ok: true, layerId: layer.id, autoPreviewEnabled: next, changed: true };
  }

  setLayerPreviewVisible(layerId, visible) {
    const layer = this.getLayer(layerId);
    if (!layer) return { ok: false, reason: 'not_found', layerId };
    const next = Boolean(visible);
    if (layer.previewVisible === next) {
      return { ok: true, layerId: layer.id, previewVisible: next, changed: false };
    }
    layer.previewVisible = next;
    this._emit('layer:preview', { layerId: layer.id, previewVisible: next });
    return { ok: true, layerId: layer.id, previewVisible: next, changed: true };
  }

  renameLayer(layerId, name) {
    const layer = this.getLayer(layerId);
    if (!layer) return { ok: false, reason: 'not_found', layerId };
    const trimmed = String(name || '').trim();
    if (!trimmed) return { ok: false, reason: 'empty_name', layerId };
    if (layer.name === trimmed) return { ok: true, layerId: layer.id, name: trimmed, changed: false };
    layer.name = trimmed;
    this._emit('layer:rename', { layerId: layer.id, name: trimmed });
    return { ok: true, layerId: layer.id, name: trimmed, changed: true };
  }

  /**
   * Increment editRevision for a committed change on layerId and discard any now-stale
   * temporary preview for that layer. Preview display/clear must NEVER call this.
   */
  incrementEditRevision(layerId, { generationCommit = false } = {}) {
    const layer = this.getLayer(layerId);
    if (!layer) return -1;
    layer.editRevision += 1;
    layer.previewFencedRevision = null;
    discardPreview(layer);
    this._emit('layer:revision', { layerId: layer.id, editRevision: layer.editRevision, generationCommit });
    return layer.editRevision;
  }

  // --- Separate drawing & committed pixel accessors ---

  getLayerDrawingImageData(layerId, rect = null) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    if (rect) {
      return layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    }
    return layer.drawingCtx.getImageData(0, 0, this.width, this.height);
  }

  putLayerDrawingImageData(layerId, imageData, x = 0, y = 0) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    layer.drawingCtx.putImageData(imageData, x, y);
  }

  getLayerCommittedImageData(layerId, rect = null) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    if (rect) {
      return layer.committedCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    }
    return layer.committedCtx.getImageData(0, 0, this.width, this.height);
  }

  putLayerCommittedImageData(layerId, imageData, x = 0, y = 0) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    layer.committedCtx.putImageData(imageData, x, y);
  }

  /**
   * Composite committedCanvas + drawingCanvas into compositeCanvas (NEVER includes previewCanvas).
   * This is the canonical image passed to next generation (#12/#13) and PNG export (#15).
   */
  getLayerCompositeCanvas(layerId = this.activeLayerId) {
    const layer = this.getLayer(layerId);
    if (!layer) throw new Error(`Unknown layerId: ${layerId}`);
    const ctx = layer.compositeCtx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1.0;
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.drawImage(layer.committedCanvas, 0, 0);
    ctx.drawImage(layer.drawingCanvas, 0, 0);
    ctx.restore();
    return layer.compositeCanvas;
  }

  getLayerCompositeImageData(layerId = this.activeLayerId, rect = null) {
    const canvas = this.getLayerCompositeCanvas(layerId);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (rect) {
      return ctx.getImageData(rect.x, rect.y, rect.width, rect.height);
    }
    return ctx.getImageData(0, 0, this.width, this.height);
  }

  // Backward-compatible #3 aliases
  getLayerImageData(layerId, rect = null) {
    return this.getLayerCompositeImageData(layerId, rect);
  }

  putLayerImageData(layerId, imageData, x = 0, y = 0) {
    this.putLayerDrawingImageData(layerId, imageData, x, y);
  }

  // --- Display-only Preview API (with strict stale-response rejection) ---

  /**
   * Attach a temporary preview image to layerId ONLY if:
   * 1. layerId still exists (rejects deleted layers)
   * 2. expectedEditRevision === layer.editRevision (rejects stale/out-of-order responses)
   * 3. source dimensions match exact (width, height)
   *
   * Never mutates drawingCanvas, committedCanvas, editRevision, or undo history.
   */
  applyPreview(layerId, expectedEditRevision, source, meta = {}) {
    if (meta && meta.documentEpoch !== undefined && meta.documentEpoch !== this.documentEpoch) {
      return {
        accepted: false,
        reason: 'stale_document_epoch',
        layerId,
        expectedDocumentEpoch: meta.documentEpoch,
        currentDocumentEpoch: this.documentEpoch,
      };
    }

    const layer = this.getLayer(layerId);
    if (!layer) {
      return {
        accepted: false,
        reason: 'layer_deleted',
        layerId,
        expectedRevision: expectedEditRevision,
      };
    }

    if (!Number.isInteger(expectedEditRevision) || expectedEditRevision !== layer.editRevision) {
      return {
        accepted: false,
        reason: 'stale_revision',
        layerId: layer.id,
        expectedRevision: expectedEditRevision,
        currentRevision: layer.editRevision,
      };
    }

    if (this._frozenPreviewLayers.has(layer.id)) {
      return {
        accepted: false,
        reason: 'preview_guard_frozen',
        layerId: layer.id,
        expectedRevision: expectedEditRevision,
      };
    }

    const currentFenceEpoch = layer.previewFenceEpoch || 0;
    const metaFenceEpoch =
      meta && Number.isInteger(meta.previewFenceEpoch) ? meta.previewFenceEpoch : null;
    if (metaFenceEpoch !== null && metaFenceEpoch < currentFenceEpoch) {
      return {
        accepted: false,
        reason: 'fenced_after_discard',
        layerId: layer.id,
        expectedFenceEpoch: currentFenceEpoch,
        actualFenceEpoch: metaFenceEpoch,
      };
    }
    if (
      layer.previewFencedRevision !== null &&
      layer.previewFencedRevision === expectedEditRevision &&
      (metaFenceEpoch === null || metaFenceEpoch < currentFenceEpoch)
    ) {
      return {
        accepted: false,
        reason: 'fenced_after_discard',
        layerId: layer.id,
        fencedRevision: layer.previewFencedRevision,
      };
    }

    const dims = getSourceDimensions(source);
    if (!dims || dims.width !== this.width || dims.height !== this.height) {
      return {
        accepted: false,
        reason: 'dimension_mismatch',
        layerId: layer.id,
        expectedWidth: this.width,
        expectedHeight: this.height,
        actualWidth: dims ? dims.width : null,
        actualHeight: dims ? dims.height : null,
      };
    }

    if (!layer.previewCanvas) {
      layer.previewCanvas = this._createCanvas(this.width, this.height);
      layer.previewCtx = layer.previewCanvas.getContext('2d', { willReadFrequently: true });
    }
    writeSourceToContext(layer.previewCtx, source, this.width, this.height);
    layer.previewRevision = expectedEditRevision;
    layer.previewRequestId = meta?.requestId ?? null;
    layer.previewFencedRevision = null;
    layer.previewMeta = {
      phase: meta?.phase,
      progressive: Boolean(meta?.progressive),
      settingsFingerprint: meta?.settingsFingerprint,
    };

    this._emit('layer:preview', {
      action: 'apply',
      layerId: layer.id,
      editRevision: layer.editRevision,
      requestId: layer.previewRequestId,
    });
    return {
      accepted: true,
      layerId: layer.id,
      editRevision: layer.editRevision,
      requestId: layer.previewRequestId,
    };
  }

  getPreviewFenceEpoch(layerId) {
    const layer = this.getLayer(layerId);
    return layer ? layer.previewFenceEpoch || 0 : 0;
  }

  bumpPreviewFenceEpoch(layerId, { fenceCurrentRevision = false } = {}) {
    const layer = this.getLayer(layerId);
    if (!layer) return 0;
    layer.previewFenceEpoch = (layer.previewFenceEpoch || 0) + 1;
    if (fenceCurrentRevision) {
      layer.previewFencedRevision = layer.editRevision;
    }
    return layer.previewFenceEpoch;
  }

  freezePreviewLayers(layerIds) {
    if (!layerIds) return;
    for (const id of layerIds) {
      if (id) this._frozenPreviewLayers.add(id);
    }
  }

  unfreezePreviewLayers(layerIds) {
    if (!layerIds) {
      this._frozenPreviewLayers.clear();
      return;
    }
    for (const id of layerIds) {
      this._frozenPreviewLayers.delete(id);
    }
  }

  isPreviewFrozen(layerId) {
    return Boolean(layerId && this._frozenPreviewLayers.has(layerId));
  }

  clearPreview(layerId, { fence = false } = {}) {
    const layer = this.getLayer(layerId);
    if (!layer) return false;
    if (fence) {
      layer.previewFenceEpoch = (layer.previewFenceEpoch || 0) + 1;
      layer.previewFencedRevision = layer.editRevision;
    }
    if (!layer.previewCanvas && layer.previewRevision === null) {
      return false;
    }
    discardPreview(layer);
    this._emit('layer:preview', { action: 'clear', layerId: layer.id });
    return true;
  }

  clearAllPreviews() {
    let cleared = 0;
    for (const layer of this.layers) {
      if (layer.previewCanvas || layer.previewRevision !== null) {
        discardPreview(layer);
        cleared += 1;
      }
    }
    if (cleared > 0) {
      this._emit('layer:preview', { action: 'clear_all', count: cleared });
    }
    return cleared;
  }

  hasFreshPreview(layerId) {
    const layer = this.getLayer(layerId);
    return Boolean(layer && layer.previewCanvas && layer.previewRevision === layer.editRevision);
  }

  // --- Export & API Contract Helpers (#4, #12, #13, #15) ---

  /**
   * Export committed + drawing composite as raw standard Base64 8-bit straight-alpha RGBA PNG
   * matching the shared #4 API contract (no data: URI prefix, never includes preview).
   */
  exportLayerPngBase64(layerId = this.activeLayerId) {
    const composite = this.getLayerCompositeCanvas(layerId);
    return stripPngDataUrlPrefix(composite.toDataURL('image/png'));
  }

  /**
   * Export committed + drawing composite as an 8-bit RGBA PNG Blob (never includes preview).
   */
  exportLayerPngBlob(layerId = this.activeLayerId) {
    let composite;
    try {
      composite = this.getLayerCompositeCanvas(layerId);
    } catch (err) {
      return Promise.reject(err);
    }
    return new Promise((resolve, reject) => {
      if (typeof composite.toBlob !== 'function') {
        reject(new Error('HTMLCanvasElement.toBlob is not available in this environment.'));
        return;
      }
      composite.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Failed to encode layer PNG blob.'));
      }, 'image/png');
    });
  }

  /**
   * Export per-layer disjoint binary material masks matching docs/api/spec.md `materials[]`.
   * Each mask is an exact (width, height) 8-bit RGBA PNG with inside=(255,255,255,255)
   * and outside=(0,0,0,0), strictly separate from `region_mask_png_base64`.
   */
  exportLayerMaterials(
    layerId = this.activeLayerId,
    paletteStore = this.paletteStore,
    { includeEmpty = false, semanticMask = null } = {}
  ) {
    const layer = this.getLayer(layerId);
    if (!layer) {
      throw new Error(`Unknown layerId: ${layerId}`);
    }
    if (!paletteStore) {
      return [];
    }
    const mask = semanticMask || layer.semanticMask;
    const present = mask && typeof mask.getPresentMaskIndices === 'function'
      ? (mask.data ? computeNonZeroIndicesFromData(mask.data) : mask.getPresentMaskIndices())
      : new Set();
    const out = [];
    for (const mat of paletteStore.getMaterials()) {
      if (!includeEmpty && !present.has(mat.maskIndex)) {
        continue;
      }
      out.push({
        id: mat.id,
        name: mat.name,
        prompt: mat.prompt,
        color: mat.color,
        palette_colors: mat.paletteColors.slice(),
        opacity: mat.opacity,
        mask_png_base64: mask.exportMaterialMaskPngBase64(mat.maskIndex, this._createCanvas),
      });
    }
    return out;
  }

  /**
   * Produce the core layer payload fields matching the #4 POST /generate contract.
   * Always uses committed + drawing composite (excludes previews), includes global &
   * material prompts/masks, and keeps optional lasso `region_mask_png_base64` separate.
   * Final renders may supply a resampled compositeCanvas and matching semanticMask.
   */
  exportLayerApiInput(layerId = this.activeLayerId, options = {}) {
    const layer = this.getLayer(layerId);
    if (!layer) {
      throw new Error(`Unknown layerId: ${layerId}`);
    }
    const ps = options.paletteStore || this.paletteStore;
    const composite = options.compositeCanvas || this.getLayerCompositeCanvas(layer.id);
    const semanticMask = options.semanticMask || layer.semanticMask;
    if (semanticMask.width !== composite.width || semanticMask.height !== composite.height) {
      throw new RangeError('Material mask dimensions must match the image.');
    }
    return {
      layer_id: layer.id,
      edit_revision: layer.editRevision,
      document_epoch: this.documentEpoch,
      width: composite.width,
      height: composite.height,
      auto_preview_enabled: layer.autoPreviewEnabled,
      image_png_base64: stripPngDataUrlPrefix(composite.toDataURL('image/png')),
      global_prompt: ps ? ps.globalPrompt : '',
      negative_prompt: ps ? ps.negativePrompt : '',
      materials: ps
        ? this.exportLayerMaterials(layer.id, ps, {
            includeEmpty: Boolean(options.includeEmptyMaterials),
            semanticMask,
          })
        : [],
      region_mask_png_base64: options.regionMaskCanvas
        ? exportRegionMaskPngBase64(options.regionMaskCanvas, composite.width, composite.height)
        : null,
      reference_image: ps && ps.referenceImage ? { ...ps.referenceImage } : null,
    };
  }

  /**
   * Return lightweight metadata snapshot of all layers (bottom-to-top).
   */
  getLayerSummaries() {
    return this.layers.map((layer, index) => ({
      id: layer.id,
      name: layer.name,
      index,
      visible: layer.visible,
      opacity: layer.opacity,
      editRevision: layer.editRevision,
      autoPreviewEnabled: layer.autoPreviewEnabled,
      previewVisible: layer.previewVisible,
      hasPreview: Boolean(layer.previewCanvas && layer.previewRevision === layer.editRevision),
      previewRequestId: layer.previewRequestId,
      isActive: layer.id === this.activeLayerId,
    }));
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit(type, detail) {
    for (const listener of this._listeners) {
      listener({ type, detail });
    }
  }
}
