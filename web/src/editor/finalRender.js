import { generateRequestId } from '../api/client.js';
import { buildFinalRenderInput } from '../canvas/finalRenderInput.js';
import { decodePngBase64 } from '../canvas/layerStore.js';
import { finalRenderSize } from '../canvas/renderDimensions.js';
import { addRenderTile, renderTiles } from '../canvas/renderTiles.js';

export const RENDER_SIZES = Object.freeze([1024, 1536, 2048, 4096]);
export const ORIGINAL_QUALITY = 'original';
export const EXPORT_QUALITIES = Object.freeze([ORIGINAL_QUALITY, ...RENDER_SIZES]);
export const EXPORT_TARGET_MODES = Object.freeze({
  COMPOSITE: 'composite',
  INDIVIDUAL: 'individual',
});

function normalizeOpacity(value) {
  if (value === undefined || value === null) return 1;
  const num = Number(value);
  if (!Number.isFinite(num)) return 1;
  return Math.max(0, Math.min(1, num));
}

function createAbortError(reason) {
  if (reason instanceof Error && reason.name === 'AbortError') return reason;
  if (typeof DOMException === 'function') {
    return new DOMException('Export aborted.', 'AbortError');
  }
  const error = new Error('Export aborted.');
  error.name = 'AbortError';
  return error;
}

function throwIfAborted(signal) {
  if (!signal || !signal.aborted) return;
  if (typeof signal.throwIfAborted === 'function') {
    signal.throwIfAborted();
  }
  throw createAbortError(signal.reason);
}

function validateQuality(quality) {
  if (quality === ORIGINAL_QUALITY) return ORIGINAL_QUALITY;
  if (typeof quality === 'number' && RENDER_SIZES.includes(quality)) return quality;
  throw new RangeError(`Unsupported export quality: ${String(quality)}.`);
}

function validateTargetMode(targetMode) {
  if (
    targetMode === EXPORT_TARGET_MODES.COMPOSITE ||
    targetMode === EXPORT_TARGET_MODES.INDIVIDUAL
  ) {
    return targetMode;
  }
  throw new RangeError(`Unsupported export target mode: ${String(targetMode)}.`);
}

function captureDocumentFingerprint(layerStore) {
  const layers = layerStore.getLayers();
  return {
    documentEpoch: layerStore.documentEpoch ?? 0,
    width: layerStore.width,
    height: layerStore.height,
    layers: layers.map(layer => ({
      id: layer.id,
      visible: layer.visible !== false,
      opacity: normalizeOpacity(layer.opacity),
      editRevision: layer.editRevision,
    })),
  };
}

function getDocumentChangeError(layerStore, snapshot) {
  if (
    (layerStore.documentEpoch ?? 0) !== snapshot.documentEpoch ||
    layerStore.width !== snapshot.width ||
    layerStore.height !== snapshot.height
  ) {
    return 'Document changed during export. Export cancelled.';
  }
  const current = layerStore.getLayers();
  if (current.length !== snapshot.layers.length) {
    return 'Artwork changed during export. Export cancelled.';
  }
  for (let i = 0; i < current.length; i += 1) {
    const now = current[i];
    const prev = snapshot.layers[i];
    if (
      now.id !== prev.id ||
      (now.visible !== false) !== prev.visible ||
      normalizeOpacity(now.opacity) !== prev.opacity ||
      now.editRevision !== prev.editRevision
    ) {
      return 'Artwork changed during export. Export cancelled.';
    }
  }
  return null;
}

function assertDocumentUnchanged(layerStore, snapshot) {
  const message = getDocumentChangeError(layerStore, snapshot);
  if (message) throw new Error(message);
}

function selectTargetLayers(layerStore, targetMode, layerIds, { skipZeroOpacity = false } = {}) {
  const allLayers = layerStore.getLayers();
  if (targetMode === EXPORT_TARGET_MODES.COMPOSITE) {
    return allLayers.filter(layer =>
      layer.visible !== false && (!skipZeroOpacity || normalizeOpacity(layer.opacity) > 0)
    );
  }
  if (!layerIds || typeof layerIds === 'string' || typeof layerIds[Symbol.iterator] !== 'function') {
    throw new Error('Select at least one layer to export.');
  }
  const requested = new Set(layerIds);
  if (requested.size === 0) {
    throw new Error('Select at least one layer to export.');
  }
  const selected = allLayers.filter(layer => requested.has(layer.id));
  if (selected.length === 0) {
    throw new Error('Select at least one valid layer to export.');
  }
  return selected;
}

export function renderOptions({ width, height }, capabilities) {
  const limits = capabilities?.resolution;
  const fits = size =>
    size.width >= (limits?.min_width ?? 64) && size.width <= (limits?.max_width ?? 2048) &&
    size.height >= (limits?.min_height ?? 64) && size.height <= (limits?.max_height ?? 2048);
  return RENDER_SIZES.map((edge) => {
    const size = finalRenderSize(width, height, edge);
    const tiles = edge === 4096 && !fits(size) ? renderTiles(size) : null;
    const supported = capabilities?.modes?.finish?.supported !== false &&
      (tiles ? tiles.every(fits) : fits(size));
    return { ...size, edge, supported, tiles };
  });
}

export function exportQualityOptions({ width, height }, capabilities, { isGeneratable = true } = {}) {
  const original = {
    quality: ORIGINAL_QUALITY,
    edge: null,
    width,
    height,
    supported: true,
    offline: true,
    tiles: null,
  };
  const aiOptions = renderOptions({ width, height }, capabilities).map(option => ({
    quality: option.edge,
    edge: option.edge,
    width: option.width,
    height: option.height,
    supported: Boolean(isGeneratable && option.supported),
    offline: false,
    tiles: option.tiles,
  }));
  return [original, ...aiOptions];
}

// Only send API fields. The input also contains local document and preview metadata.
function finishPayload(input, manager, requestId) {
  const { layer_id, edit_revision, image_png_base64, global_prompt, negative_prompt, materials } = input;
  const payload = {
    request_id: requestId, layer_id, edit_revision, mode: 'finish',
    image_png_base64, global_prompt, negative_prompt,
    settings: manager.resolveGenerationSettings('finish'),
  };
  if (materials.length) payload.materials = materials;
  if (input.reference_image && manager.capabilities?.reference_image?.supported !== false) {
    payload.reference_image = input.reference_image;
  }
  return payload;
}

function releaseCanvases(canvases) {
  for (const canvas of canvases) {
    if (canvas) canvas.width = 0;
  }
}

function renderOriginalTargets(layerStore, targetLayers, targetMode, { signal, onProgress, fingerprint }) {
  const { width, height } = layerStore;
  const allocated = [];
  function checkCurrent() {
    throwIfAborted(signal);
    assertDocumentUnchanged(layerStore, fingerprint);
  }

  try {
    checkCurrent();
    if (targetMode === EXPORT_TARGET_MODES.COMPOSITE) {
      if (targetLayers.length === 0) {
        throw new Error('No visible layers to export.');
      }
      const compositeCanvas = layerStore._createCanvas(width, height);
      allocated.push(compositeCanvas);
      const ctx = compositeCanvas.getContext('2d');
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, width, height);

      for (const [index, layer] of targetLayers.entries()) {
        checkCurrent();
        onProgress?.(index + 1, targetLayers.length, 1, 1);
        checkCurrent();
        const opacity = normalizeOpacity(layer.opacity);
        if (opacity <= 0) continue;
        // getLayerCompositeCanvas flattens committedCanvas + drawingCanvas only,
        // never including display-only previews, selection frames, or mask overlays.
        const source = layerStore.getLayerCompositeCanvas(layer.id);
        ctx.globalAlpha = opacity;
        ctx.drawImage(source, 0, 0);
      }
      ctx.restore();
      checkCurrent();
      return {
        quality: ORIGINAL_QUALITY,
        targetMode,
        offline: true,
        width,
        height,
        compositeCanvas,
        layers: [],
      };
    }

    const layers = [];
    for (const [index, layer] of targetLayers.entries()) {
      checkCurrent();
      onProgress?.(index + 1, targetLayers.length, 1, 1);
      checkCurrent();
      const source = layerStore.getLayerCompositeCanvas(layer.id);
      const layerCanvas = layerStore._createCanvas(width, height);
      allocated.push(layerCanvas);
      const ctx = layerCanvas.getContext('2d');
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalCompositeOperation = 'source-over';
      ctx.globalAlpha = 1;
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(source, 0, 0);
      ctx.restore();
      layers.push({
        layerId: layer.id,
        layerName: layer.name ?? layer.id,
        canvas: layerCanvas,
        width,
        height,
        opacity: normalizeOpacity(layer.opacity),
      });
    }
    checkCurrent();
    return {
      quality: ORIGINAL_QUALITY,
      targetMode,
      offline: true,
      width,
      height,
      compositeCanvas: null,
      layers,
    };
  } catch (error) {
    releaseCanvases(allocated);
    throw error;
  }
}

// Render either a composite of visible layers or isolated individual layers,
// supporting both 100% offline Original export and AI finish (including 4096 px tiling).
// Canvas previews, selection masks, and Undo history never participate or mutate.
export async function renderExportTargets(
  { layerStore, connectionManager: manager = null, confirmUnconfirmed = null } = {},
  { quality, targetMode = EXPORT_TARGET_MODES.COMPOSITE, layerIds = null, signal = null, onProgress = null } = {}
) {
  if (!layerStore || typeof layerStore.getLayers !== 'function') {
    throw new TypeError('renderExportTargets requires a layerStore.');
  }
  const resolvedQuality = validateQuality(quality);
  const resolvedMode = validateTargetMode(targetMode);
  throwIfAborted(signal);
  if (typeof confirmUnconfirmed === 'function') {
    const preTargetLayers = selectTargetLayers(layerStore, resolvedMode, layerIds, {
      skipZeroOpacity: resolvedQuality !== ORIGINAL_QUALITY && resolvedMode === EXPORT_TARGET_MODES.COMPOSITE,
    });
    const guardOutcome = await confirmUnconfirmed(preTargetLayers.map((l) => l.id));
    if (guardOutcome && guardOutcome.ok === false) {
      if (guardOutcome.status === 'cancelled') {
        throw createAbortError('Export cancelled.');
      }
      throw new Error(guardOutcome.error || 'Export cancelled.');
    }
    throwIfAborted(signal);
  }
  const fingerprint = captureDocumentFingerprint(layerStore);

  if (resolvedQuality === ORIGINAL_QUALITY) {
    const targetLayers = selectTargetLayers(layerStore, resolvedMode, layerIds, { skipZeroOpacity: false });
    return renderOriginalTargets(layerStore, targetLayers, resolvedMode, {
      signal,
      onProgress,
      fingerprint,
    });
  }

  if (!manager || typeof manager.isGeneratable !== 'function' || !manager.isGeneratable()) {
    throw new Error('Server connection is required for AI render quality.');
  }
  const size = exportQualityOptions(layerStore, manager.capabilities, { isGeneratable: true })
    .find(option => option.quality === resolvedQuality);
  if (!size || !size.supported) {
    throw new Error(`Render quality ${resolvedQuality}px is unavailable on this server.`);
  }

  const targetLayers = selectTargetLayers(layerStore, resolvedMode, layerIds, {
    skipZeroOpacity: resolvedMode === EXPORT_TARGET_MODES.COMPOSITE,
  });

  const { width, height } = size;
  const epoch = manager.getConnectionEpoch();
  function checkCurrent() {
    throwIfAborted(signal);
    if (manager.getConnectionEpoch() !== epoch) {
      throw new Error('Server connection changed.');
    }
    assertDocumentUnchanged(layerStore, fingerprint);
  }

  async function finish(input) {
    const requestId = generateRequestId('render');
    const payload = finishPayload(input, manager, requestId);
    const stop = () => manager.stopGeneration(requestId).catch(() => {});
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener('abort', stop, { once: true });
    }
    const unsubStore = typeof layerStore.subscribe === 'function'
      ? layerStore.subscribe(() => {
          if (getDocumentChangeError(layerStore, fingerprint)) stop();
        })
      : null;
    let response;
    try {
      response = await manager.submitGeneration(payload, { trigger: 'final_render' });
    } finally {
      if (signal && typeof signal.removeEventListener === 'function') {
        signal.removeEventListener('abort', stop);
      }
      if (typeof unsubStore === 'function') unsubStore();
    }
    checkCurrent();
    if (response.status !== 'completed') {
      throw new Error(response.error?.userMessage || 'Render cancelled.');
    }
    const { data } = response;
    if (
      data.request_id !== requestId ||
      data.layer_id !== input.layer_id ||
      data.edit_revision !== input.edit_revision ||
      data.mode !== 'finish'
    ) {
      throw new Error('The response does not match this render.');
    }
    const image = await decodePngBase64(data.image_png_base64);
    checkCurrent();
    if ((image.naturalWidth || image.width) !== input.width || (image.naturalHeight || image.height) !== input.height) {
      throw new Error('The server returned an unexpected image size.');
    }
    return image;
  }

  const tiles = size.tiles || [null];
  const allocatedOutputs = [];
  let compositeCanvas = null;
  let joined = null;
  let scratch = null;
  let rendered = 0;

  try {
    if (resolvedMode === EXPORT_TARGET_MODES.COMPOSITE) {
      compositeCanvas = layerStore._createCanvas(width, height);
      allocatedOutputs.push(compositeCanvas);
      const ctx = compositeCanvas.getContext('2d');
      ctx.clearRect(0, 0, width, height);

      const compositeLayers =
        typeof layerStore.isLayerEmptyUnused === 'function'
          ? targetLayers.filter((layer) => !layerStore.isLayerEmptyUnused(layer, { checkPixels: true }))
          : targetLayers;

      // Reuse one full-resolution layer and one tile, regardless of the layer count.
      for (const [index, layer] of compositeLayers.entries()) {
        let source = null;
        for (const [part, tile] of tiles.entries()) {
          checkCurrent();
          const input = buildFinalRenderInput(layerStore, layer.id, size, tile);
          if (!input) continue;
          onProgress?.(index + 1, compositeLayers.length, part + 1, tiles.length);
          checkCurrent();
          const image = await finish(input);
          if (tile) {
            joined ??= layerStore._createCanvas(width, height);
            scratch ??= layerStore._createCanvas(tile.width, tile.height);
            if (!source) joined.getContext('2d').clearRect(0, 0, width, height);
            addRenderTile(joined, scratch, image, tile);
            source = joined;
          } else {
            source = image;
          }
        }
        if (!source) continue;
        ctx.globalCompositeOperation = 'source-over';
        ctx.globalAlpha = normalizeOpacity(layer.opacity);
        ctx.drawImage(source, 0, 0);
        rendered += 1;
      }
      ctx.globalAlpha = 1;
      if (!rendered) throw new Error('No visible artwork to render.');
      checkCurrent();
      return {
        quality: resolvedQuality,
        targetMode: resolvedMode,
        offline: false,
        width,
        height,
        compositeCanvas,
        layers: [],
      };
    }

    const layers = [];
    for (const [index, layer] of targetLayers.entries()) {
      checkCurrent();
      const layerCanvas = layerStore._createCanvas(width, height);
      allocatedOutputs.push(layerCanvas);
      const layerCtx = layerCanvas.getContext('2d');
      layerCtx.clearRect(0, 0, width, height);
      let layerRendered = false;

      for (const [part, tile] of tiles.entries()) {
        checkCurrent();
        const input = buildFinalRenderInput(layerStore, layer.id, size, tile);
        if (!input) continue;
        onProgress?.(index + 1, targetLayers.length, part + 1, tiles.length);
        checkCurrent();
        const image = await finish(input);
        if (tile) {
          scratch ??= layerStore._createCanvas(tile.width, tile.height);
          addRenderTile(layerCanvas, scratch, image, tile);
        } else {
          layerCtx.globalCompositeOperation = 'source-over';
          layerCtx.globalAlpha = 1;
          layerCtx.drawImage(image, 0, 0);
        }
        layerRendered = true;
      }
      layerCtx.globalCompositeOperation = 'source-over';
      layerCtx.globalAlpha = 1;
      if (layerRendered) rendered += 1;
      layers.push({
        layerId: layer.id,
        layerName: layer.name ?? layer.id,
        canvas: layerCanvas,
        width,
        height,
        opacity: normalizeOpacity(layer.opacity),
      });
    }
    if (!rendered) throw new Error('No artwork in selected layers to render.');
    checkCurrent();
    return {
      quality: resolvedQuality,
      targetMode: resolvedMode,
      offline: false,
      width,
      height,
      compositeCanvas: null,
      layers,
    };
  } catch (error) {
    releaseCanvases(allocatedOutputs);
    throw error;
  } finally {
    if (scratch) scratch.width = 0;
    if (joined) joined.width = 0;
  }
}

// Render one layer at a time, bottom to top. Only the finished composite is published.
// Canvas previews, selection masks and the editor's Undo history never participate.
export async function renderVisibleLayers(
  { layerStore, connectionManager: manager }, edge,
  { signal = null, onProgress = null } = {}
) {
  if (typeof edge !== 'number' || !RENDER_SIZES.includes(edge)) {
    throw new Error('Render size unavailable.');
  }
  const epoch = manager?.getConnectionEpoch?.();
  const fingerprint = layerStore ? captureDocumentFingerprint(layerStore) : null;
  const { compositeCanvas: output, width, height } = await renderExportTargets(
    { layerStore, connectionManager: manager },
    {
      quality: edge,
      targetMode: EXPORT_TARGET_MODES.COMPOSITE,
      signal,
      onProgress,
    }
  );
  try {
    const blob = await new Promise(resolve => output.toBlob(resolve, 'image/png'));
    throwIfAborted(signal);
    if (epoch !== undefined && manager.getConnectionEpoch() !== epoch) {
      throw new Error('Server connection changed.');
    }
    if (fingerprint) assertDocumentUnchanged(layerStore, fingerprint);
    if (!blob) throw new Error('Could not encode the PNG.');
    return { canvas: output, blob, width, height };
  } catch (error) {
    output.width = 0;
    throw error;
  }
}
