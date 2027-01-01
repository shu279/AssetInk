/**
 * Per-Layer Transparent PNG Export ("そのまま書き出す" & "再生成して書き出す")
 * and Pixel-Exact Read-Back / Background-Edge Verification Helper (Issue #15).
 *
 * Guarantees:
 * - Composites ONLY the target layer's `committedCanvas` + `drawingCanvas` at exact
 *   original canvas `(width, height)` in 8-bit straight-alpha RGBA PNG.
 * - Strictly excludes: other layers, lasso selection frame/tint, display-only
 *   `previewCanvas` / `connectionManager.lastPreview`, unconfirmed `manualFinish.candidate`,
 *   semantic mask overlay, and checkerboard transparency background.
 * - Completely invariant under viewport zoom, pan, CSS resize, and devicePixelRatio
 *   (Mac vs Sidecar iPad).
 * - Direct export ("そのまま書き出す") works 100% offline and NEVER calls any generation API.
 * - Regenerate-and-export ("再生成して書き出す") reuses Issue #13 `manualFinish.runFinishForLayer()`
 *   with `mode: "finish"` and writes a PNG file ONLY AFTER explicit user confirmation.
 *   Cancel, stop, stale edit, disconnect, or error NEVER alters original pixels or downloads a file.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { FINISH_SCOPES } from '../editor/manualFinishController.js';
import { inspectPngBase64, decodeStrictBase64ToBytes } from './projectFormat.js';

export const DEFAULT_EXPORT_PREFIX = 'assetink';
export const DEFAULT_STAGGER_DELAY_MS = 180;
export const DEFAULT_REVOKE_DELAY_MS = 1500;

function defaultCreateCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function sanitizeSegment(text, maxLen = 48) {
  return String(text || '')
    .trim()
    .replace(/\.png$/i, '')
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, maxLen);
}

/**
 * Build a clean per-layer PNG filename (e.g. `assetink_layer_01_木の柄.png`).
 */
export function buildLayerPngFilename(layer, { prefix = DEFAULT_EXPORT_PREFIX } = {}) {
  const cleanPrefix = sanitizeSegment(prefix, 48) || DEFAULT_EXPORT_PREFIX;
  const cleanId = sanitizeSegment(layer && layer.id ? layer.id : 'layer', 32) || 'layer';
  const cleanName = sanitizeSegment(layer && layer.name ? layer.name : '', 48);
  return cleanName ? `${cleanPrefix}_${cleanId}_${cleanName}.png` : `${cleanPrefix}_${cleanId}.png`;
}

/**
 * Trigger a browser PNG file download via Blob + URL.createObjectURL with delayed revoke
 * for macOS Safari download-manager reliability.
 */
export function triggerPngDownload(
  blob,
  filename,
  {
    doc = typeof document !== 'undefined' ? document : null,
    urlApi = typeof URL !== 'undefined' ? URL : null,
    revokeDelayMs = DEFAULT_REVOKE_DELAY_MS,
  } = {}
) {
  if (!doc || !urlApi || typeof urlApi.createObjectURL !== 'function') {
    return { blob, filename, byteLength: blob ? blob.size : 0, downloaded: false };
  }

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

  return { blob, filename, byteLength: blob ? blob.size : 0, downloaded: true };
}

/**
 * Render an isolated offscreen canvas containing ONLY `layer.committedCanvas` + `layer.drawingCanvas`
 * at exact original document `(width, height)`, excluding previews, candidates, overlays, and other layers.
 */
export function renderIsolatedLayerCanvas(
  layerStore,
  layerId = layerStore.activeLayerId,
  { createCanvas = defaultCreateCanvas } = {}
) {
  if (!layerStore) {
    throw new Error('renderIsolatedLayerCanvas requires a LayerStore.');
  }
  const layer = layerStore.getLayer(layerId);
  if (!layer) {
    throw new Error(`Unknown layerId: ${layerId}`);
  }
  const composite = layerStore.getLayerCompositeCanvas(layer.id);
  const w = layerStore.width;
  const h = layerStore.height;

  const out = createCanvas(w, h);
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1.0;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(composite, 0, 0, w, h);
  ctx.restore();
  return out;
}

/**
 * Encode a single layer's committed + drawing composite to an exact 8-bit straight-alpha RGBA PNG
 * (both Blob and raw Base64) without touching network, viewport, previews, or candidates.
 */
export async function encodeLayerTransparentPng(
  layerStore,
  layerId = layerStore.activeLayerId,
  { prefix = DEFAULT_EXPORT_PREFIX } = {}
) {
  if (!layerStore) {
    throw new Error('encodeLayerTransparentPng requires a LayerStore.');
  }
  const layer = layerStore.getLayer(layerId);
  if (!layer) {
    throw new Error(`Target layer not found (${layerId}).`);
  }

  const width = layerStore.width;
  const height = layerStore.height;
  const pngBase64 = layerStore.exportLayerPngBase64(layer.id);

  // Verify PNG signature, CRC32, and exact canvas dimensions match before download.
  inspectPngBase64(pngBase64, {
    expectedWidth: width,
    expectedHeight: height,
    fieldLabel: `Export PNG (${layer.id})`,
  });

  let blob;
  try {
    blob = await layerStore.exportLayerPngBlob(layer.id);
  } catch {
    const bytes = decodeStrictBase64ToBytes(pngBase64, `Export PNG (${layer.id})`);
    blob = new Blob([bytes], { type: 'image/png' });
  }

  const filename = buildLayerPngFilename(layer, { prefix });
  return {
    layerId: layer.id,
    layerName: layer.name,
    editRevision: layer.editRevision,
    width,
    height,
    filename,
    blob,
    pngBase64,
    byteLength: blob.size,
  };
}

/**
 * Direct single-layer transparent PNG export ("そのまま書き出す").
 * Works 100% offline and NEVER calls any generation API.
 */
export async function exportLayerDirect(
  app,
  {
    layerId = null,
    prefix = DEFAULT_EXPORT_PREFIX,
    downloadImpl = null,
    doc = undefined,
    urlApi = undefined,
    revokeDelayMs = DEFAULT_REVOKE_DELAY_MS,
  } = {}
) {
  if (!app || !app.layerStore) {
    throw new Error('exportLayerDirect requires an initialized AssetInk app instance.');
  }
  if (app.engine && typeof app.engine.interruptActiveStroke === 'function') {
    app.engine.interruptActiveStroke('png-export-direct');
  }

  const targetId = layerId || app.layerStore.activeLayerId;
  const encoded = await encodeLayerTransparentPng(app.layerStore, targetId, { prefix });

  const downloadRes =
    typeof downloadImpl === 'function'
      ? downloadImpl(encoded.blob, encoded.filename, encoded)
      : triggerPngDownload(encoded.blob, encoded.filename, { doc, urlApi, revokeDelayMs });

  return {
    ok: true,
    mode: 'direct',
    ...encoded,
    downloaded: downloadRes ? downloadRes.downloaded !== false : true,
  };
}

function sleepMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Direct per-layer transparent PNG export for all layers (or visible-only) individually.
 * Staggers downloads slightly on browsers so Mac Chrome & Safari do not throttle multiple files.
 * Works 100% offline and NEVER calls any generation API.
 */
export async function exportAllLayersDirect(
  app,
  {
    prefix = DEFAULT_EXPORT_PREFIX,
    visibleOnly = false,
    staggerDelayMs = DEFAULT_STAGGER_DELAY_MS,
    downloadImpl = null,
    doc = undefined,
    urlApi = undefined,
    revokeDelayMs = DEFAULT_REVOKE_DELAY_MS,
  } = {}
) {
  if (!app || !app.layerStore) {
    throw new Error('exportAllLayersDirect requires an initialized AssetInk app instance.');
  }
  if (app.engine && typeof app.engine.interruptActiveStroke === 'function') {
    app.engine.interruptActiveStroke('png-export-all');
  }

  const targets = app.layerStore
    .getLayers()
    .filter((layer) => (!visibleOnly ? true : Boolean(layer.visible)));

  if (targets.length === 0) {
    return {
      ok: false,
      code: 'NO_LAYERS_TO_EXPORT',
      message: 'No layers available to export.',
      items: [],
    };
  }

  const items = [];
  for (let i = 0; i < targets.length; i += 1) {
    if (i > 0 && staggerDelayMs > 0) {
      await sleepMs(staggerDelayMs);
    }
    const item = await exportLayerDirect(app, {
      layerId: targets[i].id,
      prefix,
      downloadImpl,
      doc,
      urlApi,
      revokeDelayMs,
    });
    items.push(item);
  }

  return {
    ok: true,
    mode: 'direct_all',
    count: items.length,
    items,
  };
}

function bytesToBase64(bytes) {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode.apply(null, slice);
  }
  return btoa(binary);
}

async function blobToPngBase64(blob) {
  if (typeof blob.arrayBuffer === 'function') {
    const buf = await blob.arrayBuffer();
    return bytesToBase64(new Uint8Array(buf));
  }
  if (typeof FileReader !== 'undefined') {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const res = typeof reader.result === 'string' ? reader.result : '';
        const prefix = 'data:image/png;base64,';
        resolve(res.startsWith(prefix) ? res.slice(prefix.length) : res);
      };
      reader.onerror = () => reject(new Error('Failed to read PNG Blob.'));
      reader.readAsDataURL(blob);
    });
  }
  throw new Error('Unable to read PNG Blob in this environment.');
}

/**
 * Decode an exported PNG (Blob, raw Base64, data URL, or Canvas) back onto an offscreen canvas.
 */
export async function decodePngToImageData(
  pngSource,
  { decodePng = decodePngBase64, createCanvas = defaultCreateCanvas } = {}
) {
  let imgSource = pngSource;
  if (pngSource && typeof pngSource === 'object' && typeof pngSource.getContext === 'function') {
    const w = pngSource.width;
    const h = pngSource.height;
    const ctx = pngSource.getContext('2d', { willReadFrequently: true });
    return {
      width: w,
      height: h,
      canvas: pngSource,
      imageData: ctx.getImageData(0, 0, w, h),
    };
  }

  let pngBase64;
  if (typeof pngSource === 'string') {
    pngBase64 = pngSource;
  } else if (
    pngSource &&
    typeof pngSource === 'object' &&
    ((typeof Blob !== 'undefined' && pngSource instanceof Blob) || typeof pngSource.arrayBuffer === 'function')
  ) {
    pngBase64 = await blobToPngBase64(pngSource);
  } else {
    throw new TypeError('decodePngToImageData requires a PNG Blob, Base64 string, or Canvas.');
  }

  imgSource = await decodePng(pngBase64);
  const width = Number(imgSource.naturalWidth || imgSource.width);
  const height = Number(imgSource.naturalHeight || imgSource.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error('Decoded PNG has invalid dimensions.');
  }

  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1.0;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(imgSource, 0, 0, width, height);
  ctx.restore();

  return {
    width,
    height,
    canvas,
    imageData: ctx.getImageData(0, 0, width, height),
  };
}

/**
 * Composite a canvas onto a solid background color (e.g. `#FFFFFF` or `#111827`) for
 * verifying edge colors, alpha halos, and pixel alignment (Issue #15 / #16 handoff).
 */
export function compositeCanvasOnSolidBackground(
  sourceCanvas,
  bgColor,
  { createCanvas = defaultCreateCanvas } = {}
) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const out = createCanvas(w, h);
  const ctx = out.getContext('2d', { willReadFrequently: true });
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = 1.0;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(sourceCanvas, 0, 0, w, h);
  ctx.restore();
  return {
    canvas: out,
    imageData: ctx.getImageData(0, 0, w, h),
  };
}

/**
 * Read back an exported transparent PNG (Blob or Base64) and compare exact dimensions,
 * position, RGB, transparent & semi-transparent alpha, AND solid-background edge compositing
 * against the source layer in `layerStore`. Reusable for Issue #16 real-device verification.
 */
export async function compareLayerToExportedPng(
  layerStore,
  layerId,
  pngBlobOrBase64,
  {
    backgrounds = ['#FFFFFF', '#111827'],
    decodePng = decodePngBase64,
    createCanvas = defaultCreateCanvas,
  } = {}
) {
  const expectedCanvas = renderIsolatedLayerCanvas(layerStore, layerId, { createCanvas });
  const expectedCtx = expectedCanvas.getContext('2d', { willReadFrequently: true });
  const expected = expectedCtx.getImageData(0, 0, expectedCanvas.width, expectedCanvas.height);

  const decoded = await decodePngToImageData(pngBlobOrBase64, { decodePng, createCanvas });
  const actual = decoded.imageData;

  const dimensionsMatch =
    decoded.width === expected.width && decoded.height === expected.height;

  let opaquePixels = 0;
  let semiTransparentPixels = 0;
  let transparentPixels = 0;
  let mismatchedPixels = 0;
  let maxChannelDiff = 0;
  let firstMismatch = null;

  if (dimensionsMatch) {
    const exp = expected.data;
    const act = actual.data;
    const totalPixels = expected.width * expected.height;
    const exp32 = new Uint32Array(exp.buffer, exp.byteOffset, totalPixels);
    const act32 = new Uint32Array(act.buffer, act.byteOffset, totalPixels);

    for (let px = 0; px < totalPixels; px += 1) {
      const i = px * 4;
      const a = exp[i + 3];
      if (a === 0) transparentPixels += 1;
      else if (a === 255) opaquePixels += 1;
      else semiTransparentPixels += 1;

      if (exp32[px] !== act32[px]) {
        const dr = Math.abs(exp[i] - act[i]);
        const dg = Math.abs(exp[i + 1] - act[i + 1]);
        const db = Math.abs(exp[i + 2] - act[i + 2]);
        const da = Math.abs(exp[i + 3] - act[i + 3]);
        const diff = Math.max(dr, dg, db, da);
        if (diff > maxChannelDiff) maxChannelDiff = diff;
        mismatchedPixels += 1;
        if (!firstMismatch) {
          firstMismatch = {
            x: px % expected.width,
            y: Math.floor(px / expected.width),
            expected: [exp[i], exp[i + 1], exp[i + 2], exp[i + 3]],
            actual: [act[i], act[i + 1], act[i + 2], act[i + 3]],
          };
        }
      }
    }
  }

  const backgroundChecks = [];
  if (dimensionsMatch && Array.isArray(backgrounds)) {
    for (const bgColor of backgrounds) {
      const expBg = compositeCanvasOnSolidBackground(expectedCanvas, bgColor, { createCanvas });
      const actBg = compositeCanvasOnSolidBackground(decoded.canvas, bgColor, { createCanvas });
      const ed = expBg.imageData.data;
      const ad = actBg.imageData.data;
      let bgMismatches = 0;
      let bgMaxDiff = 0;
      for (let i = 0; i < ed.length; i += 4) {
        const d = Math.max(
          Math.abs(ed[i] - ad[i]),
          Math.abs(ed[i + 1] - ad[i + 1]),
          Math.abs(ed[i + 2] - ad[i + 2]),
          Math.abs(ed[i + 3] - ad[i + 3])
        );
        if (d > bgMaxDiff) bgMaxDiff = d;
        if (d !== 0) bgMismatches += 1;
      }
      backgroundChecks.push({
        color: bgColor,
        exactMatch: bgMismatches === 0,
        mismatchedPixels: bgMismatches,
        maxChannelDiff: bgMaxDiff,
      });
    }
  }

  return {
    layerId,
    expectedWidth: expected.width,
    expectedHeight: expected.height,
    actualWidth: decoded.width,
    actualHeight: decoded.height,
    dimensionsMatch,
    opaquePixels,
    semiTransparentPixels,
    transparentPixels,
    mismatchedPixels,
    maxChannelDiff,
    firstMismatch,
    exactMatch: dimensionsMatch && mismatchedPixels === 0,
    backgroundChecks,
  };
}

/**
 * Stateful controller for Issue #15 "再生成して書き出す" workflow.
 *
 * Coordinates cleanly with Issue #13 `ManualFinishController`:
 * - Uses `manualFinish.runFinishForLayer(layerId, { scope })` (`mode: "finish"`).
 * - Exports PNG ONLY AFTER explicit confirmation (either via `confirmAndExport()` OR
 *   via `#13`'s own confirm button while this export session is awaiting confirmation,
 *   guarded so a file is NEVER exported twice).
 * - Cancel, stop, stale mid-generation/pre-confirm edit, disconnect, or error NEVER
 *   modifies original pixels and NEVER triggers a file download.
 */
export class RegenerateExportController {
  constructor({
    app,
    downloadImpl = null,
    doc = undefined,
    urlApi = undefined,
    revokeDelayMs = DEFAULT_REVOKE_DELAY_MS,
  }) {
    if (!app || !app.engine || !app.layerStore) {
      throw new Error('RegenerateExportController requires an initialized AssetInk app instance.');
    }

    this._app = app;
    this._downloadImpl = downloadImpl;
    this._doc = doc;
    this._urlApi = urlApi;
    this._revokeDelayMs = revokeDelayMs;

    this.scope = FINISH_SCOPES.WHOLE;
    this.isGenerating = false;
    this.pending = null;
    this.lastStatusMessage = '';
    this.lastError = null;
    this.lastExported = null;

    this._confirmingInternally = false;
    this._sessionSeq = 0;
    this._listeners = new Set();
    this._destroyed = false;
    this._unsubs = [];

    this._bindSubscriptions();
  }

  _bindSubscriptions() {
    const { engine, manualFinish, connectionManager } = this._app;

    if (engine && typeof engine.on === 'function') {
      // If user clicks #13's own "この結果を確定" button while our regenerate-and-export
      // session is waiting for confirmation of that exact candidate, complete the PNG export once!
      this._unsubs.push(
        engine.on('layer:commit', ({ layerId }) => {
          if (this._destroyed || this._confirmingInternally || !this.pending) return;
          const curCand = manualFinish ? manualFinish.candidate : null;
          if (
            curCand &&
            curCand.requestId === this.pending.requestId &&
            layerId === this.pending.layerId
          ) {
            const target = this.pending;
            this.pending = null;
            this._exportConfirmedPending(target);
          }
        })
      );
    }

    if (manualFinish && typeof manualFinish.subscribe === 'function') {
      this._unsubs.push(
        manualFinish.subscribe((fState) => {
          if (this._destroyed) return;
          if (!this.pending) {
            this._emitState();
            return;
          }
          const cand = fState.candidate;
          if (!cand || cand.requestId !== this.pending.requestId) {
            if (!this._confirmingInternally) {
              this.pending = null;
              this.lastStatusMessage =
                'Finish candidate was discarded; export aborted. Original artwork and files are unchanged.';
            }
          } else if (cand.stale) {
            this.pending.stale = true;
            this.pending.staleReason = cand.staleReason || 'stale_revision';
            this.lastStatusMessage =
              'Artwork changed after generation; cannot commit or export. Please regenerate.';
          }
          this._emitState();
        })
      );
    }

    if (connectionManager && typeof connectionManager.subscribe === 'function') {
      this._unsubs.push(
        connectionManager.subscribe(() => {
          if (!this._destroyed) {
            this._emitState();
          }
        })
      );
    }
  }

  async _exportConfirmedPending(target) {
    try {
      const exported = await exportLayerDirect(this._app, {
        layerId: target.layerId,
        prefix: target.prefix,
        downloadImpl: target.downloadImpl || this._downloadImpl,
        doc: this._doc,
        urlApi: this._urlApi,
        revokeDelayMs: this._revokeDelayMs,
      });
      this.lastExported = exported;
      this.lastError = null;
      this.lastStatusMessage = `Prepared confirmed transparent PNG (${exported.width}×${exported.height}).`;
      this._emitState();
      return exported;
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to export transparent PNG.';
      this.lastError = { code: 'EXPORT_FAILED', message: msg };
      this.lastStatusMessage = '';
      this._emitState();
      return null;
    }
  }

  setScope(scope) {
    const next = scope === FINISH_SCOPES.LASSO ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE;
    if (this.scope === next) return this.scope;
    this.scope = next;
    this._emitState();
    return this.scope;
  }

  clearFeedback() {
    this.lastExported = null;
    this.lastStatusMessage = '';
    this.lastError = null;
  }

  /**
   * Step 1 of "再生成して書き出す": invoke Issue #13 finish generation (`mode: "finish"`)
   * and hold the reviewed candidate until the user explicitly confirms or cancels.
   * NEVER writes a file on failure, cancellation, disconnect, or stale edit.
   */
  async startRegenerateAndExport({
    layerId = null,
    scope = this.scope,
    prefix = DEFAULT_EXPORT_PREFIX,
    regionMaskCanvas = null,
    settings = undefined,
    mock = undefined,
    downloadImpl = null,
  } = {}) {
    if (this._destroyed) {
      return { ok: false, status: 'destroyed', exported: null, message: 'Controller has been destroyed.' };
    }

    const { layerStore, manualFinish, connectionManager } = this._app;
    if (!manualFinish || typeof manualFinish.runFinishForLayer !== 'function') {
      const msg = 'Manual finish controller is unavailable for regenerate-and-export.';
      this.lastError = { code: 'MANUAL_FINISH_UNAVAILABLE', message: msg };
      this._emitState();
      return { ok: false, status: 'error', code: 'MANUAL_FINISH_UNAVAILABLE', exported: null, message: msg };
    }

    if (!connectionManager || !connectionManager.isGeneratable()) {
      const msg =
        'Not connected to a GPU server. Connect to a server or use Direct Export offline.';
      this.lastError = { code: 'NOT_CONNECTED', message: msg };
      this.lastStatusMessage = '';
      this._emitState();
      return { ok: false, status: 'not_connected', code: 'NOT_CONNECTED', exported: null, message: msg };
    }

    const targetLayerId = layerId || layerStore.activeLayerId;
    const layer = layerStore.getLayer(targetLayerId);
    if (!layer) {
      const msg = `Target layer not found (${String(targetLayerId)}).`;
      this.lastError = { code: 'LAYER_NOT_FOUND', message: msg };
      this._emitState();
      return { ok: false, status: 'error', code: 'LAYER_NOT_FOUND', exported: null, message: msg };
    }

    const resolvedScope = scope === FINISH_SCOPES.LASSO ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE;
    this._sessionSeq += 1;
    const mySeq = this._sessionSeq;

    this.pending = null;
    this.isGenerating = true;
    this.lastExported = null;
    this.lastError = null;
    this.lastStatusMessage = `Generating finish candidate (${layer.id} · ${resolvedScope === FINISH_SCOPES.LASSO ? 'Inside Lasso' : 'Whole Canvas'})... Artwork and files remain unchanged until confirmed.`;
    this._emitState();

    const finishHandle = await manualFinish.runFinishForLayer(layer.id, {
      scope: resolvedScope,
      regionMaskCanvas,
      settings,
      mock,
    });

    if (this._destroyed || mySeq !== this._sessionSeq) {
      this.isGenerating = false;
      this._emitState();
      return { ok: false, status: 'superseded', exported: null, message: 'Superseded by a newer operation.' };
    }

    this.isGenerating = false;

    if (finishHandle.status !== 'ready') {
      const isCancelled = finishHandle.status === 'cancelled';
      const isStale = finishHandle.status === 'stale' || finishHandle.status === 'stale_candidate';
      const msg = isCancelled
        ? 'Regeneration cancelled. Original artwork and files are unchanged.'
        : isStale
          ? 'Artwork changed during generation; cannot commit or export. Please regenerate.'
          : (finishHandle.error && finishHandle.error.userMessage) ||
            finishHandle.message ||
            'Finish generation failed. Original artwork and files are unchanged.';

      if (isCancelled) {
        this.lastError = null;
        this.lastStatusMessage = msg;
      } else {
        this.lastError = {
          code: finishHandle.reason || finishHandle.status.toUpperCase(),
          message: msg,
        };
        this.lastStatusMessage = '';
      }
      this._emitState();
      return {
        ok: false,
        status: finishHandle.status,
        reason: finishHandle.reason || null,
        error: finishHandle.error || null,
        exported: null,
        message: msg,
      };
    }

    const cand = finishHandle.candidate;
    this.pending = {
      sessionSeq: mySeq,
      requestId: finishHandle.requestId,
      layerId: layer.id,
      layerName: layer.name,
      baseEditRevision: cand ? cand.baseEditRevision : layer.editRevision,
      width: cand ? cand.width : layerStore.width,
      height: cand ? cand.height : layerStore.height,
      scope: resolvedScope,
      prefix,
      downloadImpl: downloadImpl || null,
      stale: Boolean(cand && cand.stale),
      staleReason: cand ? cand.staleReason : null,
      finishHandle,
    };

    this.lastError = null;
    this.lastStatusMessage =
      'Finish candidate ready. Compare with original, then click "Confirm & Export PNG" to apply and download.';
    this._emitState();

    return {
      ok: true,
      status: 'awaiting_confirm',
      requestId: finishHandle.requestId,
      layerId: layer.id,
      candidate: cand,
      confirmAndExport: () => this.confirmAndExport(),
      cancel: () => this.cancelPending(),
    };
  }

  /**
   * Step 2 (Confirm): commits the reviewed candidate via #13 `confirm()` and exports the
   * confirmed layer as a transparent PNG ONLY if commit succeeds.
   */
  async confirmAndExport() {
    if (!this.pending) {
      const msg = 'No pending finish candidate to confirm.';
      this.lastError = { code: 'NO_PENDING_CANDIDATE', message: msg };
      this._emitState();
      return { ok: false, status: 'no_candidate', exported: null, message: msg };
    }

    const target = this.pending;
    const manualFinish = this._app.manualFinish;
    if (!manualFinish || !manualFinish.canConfirm()) {
      const check = manualFinish ? manualFinish.validateCandidateFreshness() : { reason: 'unavailable' };
      target.stale = true;
      target.staleReason = check.reason;
      const msg =
        'Artwork changed since generation; cannot commit or export. Please regenerate (no file was written).';
      this.lastError = { code: check.reason || 'STALE_CANDIDATE', message: msg };
      this.lastStatusMessage = '';
      this._emitState();
      return { ok: false, status: 'confirm_rejected', reason: check.reason, exported: null, message: msg };
    }

    this._confirmingInternally = true;
    let commitRes;
    try {
      commitRes = target.finishHandle.confirm();
    } finally {
      this._confirmingInternally = false;
    }

    if (!commitRes || !commitRes.ok) {
      const reason = commitRes ? commitRes.reason : 'confirm_failed';
      const msg = `Commit failed; PNG was not exported (reason: ${reason}).`;
      this.lastError = { code: reason, message: msg };
      this.lastStatusMessage = '';
      this._emitState();
      return { ok: false, status: 'confirm_rejected', reason, exported: null, message: msg };
    }

    this.pending = null;
    const exported = await this._exportConfirmedPending(target);
    if (!exported) {
      return {
        ok: false,
        status: 'export_failed',
        commit: commitRes,
        exported: null,
        message: this.lastError ? this.lastError.message : 'Failed to export transparent PNG.',
      };
    }

    return {
      ok: true,
      status: 'exported',
      commit: commitRes,
      exported,
    };
  }

  /**
   * Step 2 (Cancel): discards pending candidate (or stops running generation) without
   * modifying original layer pixels or writing any file.
   */
  async cancelPending() {
    this._sessionSeq += 1;
    const target = this.pending;
    this.pending = null;
    this.isGenerating = false;

    if (target && target.finishHandle && typeof target.finishHandle.cancel === 'function') {
      await target.finishHandle.cancel();
    } else if (this._app.manualFinish && typeof this._app.manualFinish.cancelCandidate === 'function') {
      await this._app.manualFinish.cancelCandidate();
    }

    this.lastError = null;
    this.lastStatusMessage = 'Cancelled. Original artwork and files are unchanged.';
    this._emitState();
    return { ok: true, status: 'cancelled', exported: null };
  }

  getState() {
    const manualFinish = this._app.manualFinish;
    const conn = this._app.connectionManager;
    const fState = manualFinish ? manualFinish.getState() : null;
    const canConfirm = Boolean(this.pending && manualFinish && manualFinish.canConfirm());
    return {
      scope: this.scope,
      isGenerating: this.isGenerating,
      isGeneratable: Boolean(conn && conn.isGeneratable()),
      hasLassoSelection: Boolean(this._app.lassoTool && this._app.lassoTool.hasSelection()),
      compareMode: fState ? fState.compareMode : 'candidate',
      pending: this.pending
        ? {
            requestId: this.pending.requestId,
            layerId: this.pending.layerId,
            layerName: this.pending.layerName,
            baseEditRevision: this.pending.baseEditRevision,
            width: this.pending.width,
            height: this.pending.height,
            scope: this.pending.scope,
            stale: Boolean(this.pending.stale || (fState && fState.candidate && fState.candidate.stale)),
            staleReason: this.pending.staleReason,
          }
        : null,
      canConfirm,
      lastStatusMessage: this.lastStatusMessage,
      lastError: this.lastError ? { ...this.lastError } : null,
      lastExported: this.lastExported ? { ...this.lastExported } : null,
    };
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emitState() {
    if (this._listeners.size === 0) return;
    const snap = this.getState();
    for (const listener of this._listeners) {
      listener(snap);
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.pending = null;
    this.isGenerating = false;
    for (const unsub of this._unsubs) {
      unsub();
    }
    this._unsubs = [];
    this._listeners.clear();
  }
}
