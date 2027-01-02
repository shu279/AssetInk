/**
 * Project Save / Atomic Load Orchestrator for AssetInk (Issue #14).
 *
 * Guarantees:
 * - Works 100% offline (server disconnected) in Mac Chrome & Safari.
 * - Save exports a clean `.assetink.json` file via Blob + URL.createObjectURL with delayed revoke
 *   (Safari download safety).
 * - Load validates and pre-decodes EVERY PNG and mask BEFORE touching a single pixel or setting
 *   on the live canvas. Any corrupted, truncated, or mismatched file leaves live state 100% intact.
 * - On valid load: cancels/clears any active jobs, previews, and unconfirmed candidates, restores
 *   separate drawingCanvas & committedCanvas per layer, exact z-order & IDs, semantic masks,
 *   lasso region mask, palette/prompts/reference image, and non-secret settings, resets undo history,
 *   and marks all loaded layers clean in AutoPreviewScheduler so loading NEVER auto-triggers generation.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { SemanticMaskBuffer } from '../canvas/semanticMask.js';
import { computeLayerSettingsFingerprint } from '../editor/autoPreviewScheduler.js';
import {
  PROJECT_FILE_EXTENSION,
  MAX_PROJECT_BYTES,
  ProjectValidationError,
  serializeProjectToJson,
  validateAndParseProject,
  decodeValidatedProject,
} from './projectFormat.js';

function pad2(n) {
  return String(n).padStart(2, '0');
}

/**
 * Sanitize an optional user-provided base name and append `.assetink.json`.
 */
export function buildProjectFilename(projectName = '', now = new Date()) {
  const cleaned = String(projectName || '')
    .trim()
    .replace(/\.assetink\.json$/i, '')
    .replace(/\.json$/i, '')
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 64);

  if (cleaned) {
    return `${cleaned}${PROJECT_FILE_EXTENSION}`;
  }

  const stamp = [
    now.getFullYear(),
    pad2(now.getMonth() + 1),
    pad2(now.getDate()),
    '-',
    pad2(now.getHours()),
    pad2(now.getMinutes()),
    pad2(now.getSeconds()),
  ].join('');
  return `assetink-project-${stamp}${PROJECT_FILE_EXTENSION}`;
}

function countUtf8Bytes(str) {
  if (typeof str !== 'string') return 0;
  if (typeof Buffer !== 'undefined' && typeof Buffer.byteLength === 'function') {
    return Buffer.byteLength(str, 'utf8');
  }
  // Fast ASCII check: if all code points are <= 127, byteLength === length.
  let isAscii = true;
  for (let i = 0; i < str.length; i += 1) {
    if (str.charCodeAt(i) > 127) {
      isAscii = false;
      break;
    }
  }
  if (isAscii) return str.length;
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(str).length;
  }
  return new Blob([str]).size;
}

/**
 * Trigger a browser file download using Blob + URL.createObjectURL.
 * Uses delayed revokeObjectURL so macOS Safari completes handoff to its download manager.
 */
export function triggerJsonDownload(
  jsonText,
  filename,
  { doc = typeof document !== 'undefined' ? document : null, urlApi = typeof URL !== 'undefined' ? URL : null, revokeDelayMs = 1500 } = {}
) {
  if (!doc || !urlApi || typeof urlApi.createObjectURL !== 'function') {
    return { blob: null, filename, byteLength: countUtf8Bytes(jsonText), downloaded: false };
  }

  const blob = new Blob([jsonText], { type: 'application/json;charset=utf-8' });
  const objectUrl = urlApi.createObjectURL(blob);
  const anchor = doc.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';

  const container = doc.body || doc.documentElement;
  if (container) {
    container.appendChild(anchor);
  }
  anchor.click();
  if (anchor.parentNode) {
    anchor.parentNode.removeChild(anchor);
  }

  if (typeof urlApi.revokeObjectURL === 'function') {
    if (revokeDelayMs > 0 && typeof setTimeout === 'function') {
      setTimeout(() => {
        try {
          urlApi.revokeObjectURL(objectUrl);
        } catch {
          // Ignore
        }
      }, revokeDelayMs);
    } else {
      try {
        urlApi.revokeObjectURL(objectUrl);
      } catch {
        // Ignore
      }
    }
  }

  return { blob, filename, byteLength: blob.size, downloaded: true };
}

/**
 * Read a File or Blob as UTF-8 text with size limits and FileReader fallback.
 */
export async function readFileAsText(file, { maxBytes = MAX_PROJECT_BYTES } = {}) {
  if (!file || typeof file !== 'object') {
    throw new ProjectValidationError('INVALID_FILE', 'No file specified to load.');
  }
  if (typeof file.size === 'number') {
    if (file.size === 0) {
      throw new ProjectValidationError('EMPTY_FILE', 'Selected file is empty.');
    }
    if (file.size > maxBytes) {
      throw new ProjectValidationError(
        'FILE_TOO_LARGE',
        `File size (${(file.size / (1024 * 1024)).toFixed(1)} MB) exceeds the maximum limit.`
      );
    }
  }

  if (typeof file.text === 'function') {
    try {
      return await file.text();
    } catch {
      throw new ProjectValidationError('FILE_READ_FAILED', 'Failed to read project file.');
    }
  }

  if (typeof FileReader !== 'undefined') {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(typeof reader.result === 'string' ? reader.result : '');
      reader.onerror = () =>
        reject(new ProjectValidationError('FILE_READ_FAILED', 'Failed to read project file.'));
      reader.readAsText(file, 'utf-8');
    });
  }

  throw new ProjectValidationError('FILE_READ_FAILED', 'File reading is not supported in this environment.');
}

function drawDecodedImageLossless(ctx, image, width, height) {
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1.0;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(image, 0, 0, width, height);
  ctx.restore();
}

/**
 * Mark every loaded layer's `(editRevision, settingsFingerprint)` as clean/up-to-date in
 * AutoPreviewScheduler so loading a project NEVER auto-triggers generation, while subsequent
 * strokes or prompt/material edits still trigger normal auto-preview updates.
 */
export function markAutoPreviewClean(app) {
  const autoPreview = app && app.autoPreview;
  const layerStore = app && app.layerStore;
  const paletteStore = app && app.paletteStore;
  if (!autoPreview || !layerStore) return;

  if (typeof autoPreview.markLoadedClean === 'function') {
    autoPreview.markLoadedClean();
    return;
  }

  const trackers = autoPreview._layerTrackers;
  if (!(trackers instanceof Map)) return;

  const validIds = new Set();
  for (const layer of layerStore.getLayers()) {
    validIds.add(layer.id);
    const fp = computeLayerSettingsFingerprint(
      layer,
      paletteStore,
      app && app.generationSettings ? app.generationSettings : null
    );
    const key = `${layer.editRevision}|${fp}`;
    let tracker = trackers.get(layer.id);
    if (!tracker) {
      tracker =
        typeof autoPreview._createTracker === 'function'
          ? autoPreview._createTracker(layer.id)
          : {
              layerId: layer.id,
              lastEditAtMs: null,
              lastEditRevision: 0,
              lastSettingsFingerprint: '',
              lastCompletedKey: null,
              lastFailedNonRetryableKey: null,
              inFlight: null,
              needsLatestDispatch: false,
              guardEpoch: 0,
              lastOutcome: null,
            };
      trackers.set(layer.id, tracker);
    }
    tracker.guardEpoch += 1;
    tracker.inFlight = null;
    tracker.needsLatestDispatch = false;
    tracker.lastEditAtMs = null;
    tracker.lastEditRevision = layer.editRevision;
    tracker.lastSettingsFingerprint = fp;
    tracker.lastCompletedKey = key;
    tracker.lastFailedNonRetryableKey = null;
    tracker.lastOutcome = null;
  }

  for (const existingId of Array.from(trackers.keys())) {
    if (!validIds.has(existingId)) {
      trackers.delete(existingId);
    }
  }

  if (typeof autoPreview._emitState === 'function') {
    autoPreview._emitState();
  }
}

/**
 * Serialize and download the current AssetInk project as `.assetink.json` (works offline).
 */
export function saveProjectFile(
  app,
  { projectName = '', doc = undefined, urlApi = undefined, downloadImpl = null, savedAt = null } = {}
) {
  const jsonText = serializeProjectToJson(app, { savedAt });
  const filename = buildProjectFilename(projectName);
  const downloadResult =
    typeof downloadImpl === 'function'
      ? downloadImpl(jsonText, filename)
      : triggerJsonDownload(jsonText, filename, { doc, urlApi });

  const layerStore = app.layerStore;
  const paletteStore = app.paletteStore;
  return {
    ok: true,
    filename,
    jsonText,
    byteLength:
      downloadResult && Number.isFinite(downloadResult.byteLength)
        ? downloadResult.byteLength
        : countUtf8Bytes(jsonText),
    summary: {
      width: layerStore.width,
      height: layerStore.height,
      layerCount: layerStore.getLayers().length,
      materialCount: paletteStore.getMaterials().length,
      hasRegionMask: Boolean(app.lassoTool && app.lassoTool.hasSelection()),
      hasReferenceImage: Boolean(paletteStore.referenceImage && paletteStore.referenceImage.image_png_base64),
      materialReferenceCount:
        typeof paletteStore.getMaterialReferenceRegistry === 'function'
          ? paletteStore.getMaterialReferenceRegistry().listMaterialIds().length
          : 0,
    },
  };
}

/**
 * Atomically validate, decode, and load a `.assetink.json` project (File, JSON string, or object)
 * into a live AssetInk app instance.
 *
 * - On ANY error: returns `{ ok: false, code, message, details }` without touching live state.
 * - On success: clears active previews/candidates/jobs/history, restores exact layers, masks,
 *   palette, prompts, reference image, and settings, works completely offline, and NEVER
 *   auto-triggers generation.
 */
export async function loadProjectIntoApp(
  app,
  input,
  { decodePng = decodePngBase64, maxBytes = MAX_PROJECT_BYTES } = {}
) {
  if (!app || !app.engine || !app.layerStore || !app.paletteStore) {
    return {
      ok: false,
      code: 'INVALID_APP',
      message: 'App is not initialized and cannot load the project.',
      details: null,
    };
  }

  // --- Phase 1: Pure Read + Schema Validation + Async PNG Pre-Decode (ZERO live mutations!) ---
  let source = input;
  const isBlobLike =
    input &&
    typeof input === 'object' &&
    ((typeof Blob !== 'undefined' && input instanceof Blob) ||
      typeof input.text === 'function' ||
      (typeof input.size === 'number' && typeof input.type === 'string'));

  if (isBlobLike) {
    try {
      source = await readFileAsText(input, { maxBytes });
    } catch (err) {
      return {
        ok: false,
        code: err instanceof ProjectValidationError ? err.code : 'FILE_READ_FAILED',
        message: err && err.message ? err.message : 'Failed to read project file.',
        details: err instanceof ProjectValidationError ? err.details : null,
      };
    }
  }

  const parsed = validateAndParseProject(source);
  if (!parsed.ok) {
    return parsed;
  }

  let decoded;
  try {
    decoded = await decodeValidatedProject(parsed.project, { decodePng });
  } catch (err) {
    return {
      ok: false,
      code: err instanceof ProjectValidationError ? err.code : 'PNG_DECODE_FAILED',
      message: err && err.message ? err.message : 'Failed to restore PNG images from the project.',
      details: err instanceof ProjectValidationError ? err.details : null,
    };
  }

  // --- Phase 2: Synchronous Atomic Commit onto Live App (zero awaits before markAutoPreviewClean!) ---
  const engine = app.engine;
  const layerStore = app.layerStore;
  const { width, height } = decoded;

  // 1. Reset document dimensions & epoch: automatically interrupts active stroke, cancels any
  //    in-flight generation jobs, clears active preview/candidate overlays, clears lasso,
  //    resets scratch canvases, recalculates viewport, and clears undo/redo history.
  engine.newDocument(width, height);

  // 2. Restore exact layer records in exact bottom-to-top z-order with separate drawing & committed bitmaps.
  const restoredLayers = decoded.layers.map((item) => {
    const record = layerStore._createLayerRecord(item.name);
    record.id = item.layerId;
    record.name = item.name;
    record.visible = item.visible;
    record.opacity = item.opacity;
    record.autoPreviewEnabled = item.autoPreviewEnabled;
    record.editRevision = item.editRevision;
    record.previewCanvas = null;
    record.previewCtx = null;
    record.previewRevision = null;
    record.previewRequestId = null;
    record.previewVisible = true;

    drawDecodedImageLossless(record.drawingCtx, item.drawingImage, width, height);
    drawDecodedImageLossless(record.committedCtx, item.committedImage, width, height);

    const clonedMask = new SemanticMaskBuffer(width, height);
    clonedMask.restoreData(item.semanticMask.cloneData());
    record.semanticMask = clonedMask;
    return record;
  });

  layerStore.layers = restoredLayers;
  layerStore._layerSeq = decoded.layerSeq;
  layerStore.activeLayerId = decoded.activeLayerId;
  layerStore._emit('layers:change', {
    action: 'restore_project',
    activeLayerId: layerStore.activeLayerId,
    count: layerStore.layers.length,
  });

  // 3. Restore palette, global/negative prompts, reference image, and per-layer semantic masks
  //    via CanvasEngine's official #6 persistence hook.
  engine.importPaletteAndMasks({
    version: 1,
    width,
    height,
    palette: decoded.palette,
    layerMasks: decoded.layers.map((item) => ({
      layerId: item.layerId,
      maskBase64: item.semanticMaskBase64,
    })),
  });

  // 4. Restore non-secret UI/generation settings (after palette restore so brush overrides win).
  if (decoded.settings) {
    if (decoded.settings.showPreviews !== undefined) {
      engine.setShowPreviews(decoded.settings.showPreviews);
    }
    if (decoded.settings.showSemanticOverlay !== undefined) {
      engine.setShowSemanticOverlay(decoded.settings.showSemanticOverlay);
    }
    if (decoded.settings.brush) {
      const b = decoded.settings.brush;
      if (b.size !== undefined) engine.setBrushSize(b.size);
      if (b.opacity !== undefined) engine.setBrushOpacity(b.opacity);
      if (b.color !== undefined) engine.setBrushColor(b.color);
      if (b.pressureAffectsSize !== undefined) engine.setPressureAffectsSize(b.pressureAffectsSize);
    }
    if (
      decoded.settings.manualFinishScope !== undefined &&
      app.manualFinish &&
      typeof app.manualFinish.setScope === 'function'
    ) {
      app.manualFinish.setScope(decoded.settings.manualFinishScope);
    }
  }
  if (app.editor?.panels && typeof app.editor.panels.syncAutoShowPreviews === 'function') {
    app.editor.panels.syncAutoShowPreviews();
  }

  if (app.generationSettings) {
    const savedStrength =
      decoded.settings && decoded.settings.generationStrength !== undefined
        ? decoded.settings.generationStrength
        : null;
    const savedInteriorAlphaMode =
      decoded.settings && decoded.settings.interiorAlphaMode !== undefined
        ? decoded.settings.interiorAlphaMode
        : 'preserve';
    const savedCropDetailMode =
      decoded.settings && decoded.settings.cropDetailMode !== undefined
        ? decoded.settings.cropDetailMode
        : 'off';
    const savedSynthesisMode =
      decoded.settings && decoded.settings.synthesisMode !== undefined
        ? decoded.settings.synthesisMode
        : 'standard';
    if (typeof app.generationSettings.fromJSON === 'function') {
      app.generationSettings.fromJSON({
        generation_strength: savedStrength,
        interior_alpha_mode: savedInteriorAlphaMode,
        crop_detail_mode: savedCropDetailMode,
        synthesis_mode: savedSynthesisMode,
      });
    } else {
      if (savedStrength === null && typeof app.generationSettings.reset === 'function') {
        app.generationSettings.reset();
      } else if (savedStrength !== null && typeof app.generationSettings.setStrength === 'function') {
        app.generationSettings.setStrength(savedStrength);
      }
      if (typeof app.generationSettings.setInteriorAlphaMode === 'function') {
        app.generationSettings.setInteriorAlphaMode(savedInteriorAlphaMode);
      }
      if (typeof app.generationSettings.setCropDetailMode === 'function') {
        app.generationSettings.setCropDetailMode(savedCropDetailMode);
      }
      if (typeof app.generationSettings.setSynthesisMode === 'function') {
        app.generationSettings.setSynthesisMode(savedSynthesisMode);
      }
    }
  }

  if (app.manualFinish && typeof app.manualFinish.setCompareMode === 'function') {
    app.manualFinish.setCompareMode('candidate');
  }

  // 5. Ensure zero leaked previews/candidates and clean fresh Undo/Redo history.
  engine.clearAllPreviews();
  if (app.connectionManager && typeof app.connectionManager.clearPreview === 'function') {
    app.connectionManager.clearPreview();
  }
  engine.history.clear();

  // 6. Synchronously mark ALL loaded layers clean in AutoPreviewScheduler BEFORE any async await!
  markAutoPreviewClean(app);

  // 7. Restore optional lasso generation-region mask via LassoTool's official #13 hook.
  if (app.lassoTool) {
    if (decoded.regionMaskPngBase64 && typeof app.lassoTool.importRegionMaskFromPngBase64 === 'function') {
      await app.lassoTool.importRegionMaskFromPngBase64(decoded.regionMaskPngBase64);
    } else if (typeof app.lassoTool.clearSelection === 'function') {
      app.lassoTool.clearSelection();
    }
  }

  // Re-confirm clean state and re-render after region mask import completes.
  markAutoPreviewClean(app);
  engine._emit('state', engine.getState());
  engine.render();

  return {
    ok: true,
    summary: {
      width,
      height,
      layerCount: restoredLayers.length,
      activeLayerId: layerStore.activeLayerId,
      materialCount: app.paletteStore.getMaterials().length,
      hasRegionMask: Boolean(decoded.regionMaskPngBase64),
      hasReferenceImage: Boolean(decoded.palette.referenceImage),
      materialReferenceCount:
        typeof app.paletteStore.getMaterialReferenceRegistry === 'function'
          ? app.paletteStore.getMaterialReferenceRegistry().listMaterialIds().length
          : 0,
      savedAt: decoded.savedAt,
    },
  };
}
