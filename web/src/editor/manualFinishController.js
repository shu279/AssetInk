/**
 * Manual Finish Generation, Candidate Review, and Single-Step Undoable Commit (Issue #13).
 *
 * Guarantees:
 * - Two explicit generation scopes:
 *     1. `whole`: full canvas (`region_mask_png_base64: null`)
 *     2. `lasso`: strictly inside the active lasso polygon (`region_mask_png_base64` canonical binary PNG)
 * - Candidate display NEVER modifies `drawingCanvas`, `committedCanvas`, `editRevision`, or Undo history.
 *   Cancel, Stop (`stopGeneration`), or connection/generation errors leave original art bit-for-bit intact.
 * - Mid-generation & pre-confirm edit guard: if the target layer's `editRevision` changes (drawing,
 *   erasing, undo/redo, clear, commit), the layer is deleted, or `newDocument()` (`documentEpoch`) runs
 *   while generating or reviewing, the candidate is immediately marked `stale` and confirmation is refused
 *   so an outdated candidate can never overwrite newer edits.
 * - Confirm commits via `engine.commitLayerGeneration(layerId, candidateCanvas, { regionMaskCanvas })`
 *   as ONE undoable/redoable operation, keeping pixels outside the lasso, transparent pixels, and all
 *   other layers bit-for-bit identical.
 * - Exposes `runFinishForLayer()` for Issue #15 ("再生成して書き出す") and
 *   `createBeforeAfterCommitSample()` for Issue #14/#15 handoff verification.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { generateRequestId } from '../api/client.js';
import { cloneMaskCanvas, rasterizePolygonToBinaryMask } from './lassoTool.js';

export const FINISH_SCOPES = Object.freeze({
  WHOLE: 'whole',
  LASSO: 'lasso',
});

export const COMPARE_MODES = Object.freeze({
  CANDIDATE: 'candidate',
  ORIGINAL: 'original',
});

function defaultCreateCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function buildMaskedCandidateCanvas(sourceCanvas, regionMaskCanvas, createCanvas) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const masked = createCanvas(w, h);
  const ctx = masked.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(sourceCanvas, 0, 0, w, h);
  ctx.globalCompositeOperation = 'destination-in';
  ctx.drawImage(regionMaskCanvas, 0, 0, w, h);
  ctx.globalCompositeOperation = 'source-over';
  return masked;
}

export class ManualFinishController {
  constructor({
    engine,
    layerStore = null,
    paletteStore = null,
    connectionManager,
    generationSettings = null,
    lassoTool = null,
    decodePng = decodePngBase64,
    createCanvas = defaultCreateCanvas,
    requestIdFactory = generateRequestId,
    overlayId = 'editor-manual-candidate-overlay',
  }) {
    if (!engine || !connectionManager) {
      throw new Error('ManualFinishController requires engine and connectionManager.');
    }

    this._engine = engine;
    this._layerStore = layerStore || engine.layerStore;
    this._paletteStore = paletteStore || engine.paletteStore || this._layerStore.paletteStore || null;
    this._conn = connectionManager;
    this._generationSettings =
      generationSettings ||
      (typeof connectionManager.getGenerationSettings === 'function'
        ? connectionManager.getGenerationSettings()
        : null);
    this._lasso = lassoTool;
    this._decodePng = decodePng;
    this._createCanvas = createCanvas;
    this._requestIdFactory = requestIdFactory;
    this._overlayId = overlayId;

    this.scope = FINISH_SCOPES.WHOLE;
    this.compareMode = COMPARE_MODES.CANDIDATE;
    this.candidateOpacity = 1.0;

    this._candidateEpoch = 0;
    this.activeRequest = null;
    this.candidate = null;
    this.lastStatusMessage = '';
    this.lastError = null;

    this._listeners = new Set();
    this._destroyed = false;

    this._bindSubscriptions();
    this._registerOverlay();
  }

  _getDocumentEpoch() {
    if (Number.isInteger(this._layerStore.documentEpoch)) {
      return this._layerStore.documentEpoch;
    }
    if (typeof this._conn.getDocumentEpoch === 'function') {
      return this._conn.getDocumentEpoch();
    }
    return 0;
  }

  _bindSubscriptions() {
    this._unsubs = [];

    if (typeof this._layerStore.subscribe === 'function') {
      this._unsubs.push(
        this._layerStore.subscribe((event) => {
          if (!event || this._destroyed) return;
          const { type, detail } = event;

          if (type === 'document:reset') {
            this._candidateEpoch += 1;
            const prevReq = this.activeRequest;
            this.activeRequest = null;
            if (prevReq) {
              this._conn.stopGeneration(prevReq.requestId).catch(() => {});
            }
            if (this.candidate) {
              this.candidate = null;
            }
            this.lastStatusMessage = '';
            this._emitState();
            this._engine.scheduleRender();
            return;
          }

          if (type === 'layer:revision' && detail && detail.layerId) {
            let changed = false;
            if (
              this.activeRequest &&
              this.activeRequest.layerId === detail.layerId &&
              this.activeRequest.baseEditRevision !== detail.editRevision
            ) {
              this.activeRequest.invalidatedReason = 'stale_revision';
              this.lastStatusMessage =
                'Layer was edited during finish generation. This candidate cannot be committed (please regenerate).';
              changed = true;
            }
            if (
              this.candidate &&
              this.candidate.layerId === detail.layerId &&
              this.candidate.baseEditRevision !== detail.editRevision &&
              !this.candidate.stale
            ) {
              this.candidate.stale = true;
              this.candidate.staleReason = 'stale_revision';
              this.lastStatusMessage =
                'Layer was edited after generation, so this candidate cannot be committed. Please regenerate.';
              changed = true;
              this._engine.scheduleRender();
            }
            if (changed) this._emitState();
            return;
          }

          if (type === 'layers:change' && detail && detail.action === 'delete' && detail.layerId) {
            let changed = false;
            if (this.activeRequest && this.activeRequest.layerId === detail.layerId) {
              this.activeRequest.invalidatedReason = 'layer_deleted';
              const reqId = this.activeRequest.requestId;
              this._conn.stopGeneration(reqId).catch(() => {});
              changed = true;
            }
            if (this.candidate && this.candidate.layerId === detail.layerId && !this.candidate.stale) {
              this.candidate.stale = true;
              this.candidate.staleReason = 'layer_deleted';
              this.lastStatusMessage = 'Target layer was deleted; this candidate cannot be committed.';
              changed = true;
              this._engine.scheduleRender();
            }
            if (changed) this._emitState();
          }
        })
      );
    }

    if (typeof this._conn.on === 'function') {
      this._unsubs.push(
        this._conn.on('generation:stop_requested', ({ requestIds = [] } = {}) => {
          if (this._destroyed || !this.activeRequest) return;
          const stopAll = requestIds.length === 0;
          if (stopAll || requestIds.includes(this.activeRequest.requestId)) {
            this._candidateEpoch += 1;
            this.activeRequest = null;
            this.lastStatusMessage = 'Finish generation stopped. Original artwork is preserved.';
            this._emitState();
          }
        })
      );

      this._unsubs.push(
        this._conn.on('disconnect', () => {
          if (this._destroyed) return;
          if (this.activeRequest) {
            this._candidateEpoch += 1;
            this.activeRequest = null;
            this.lastStatusMessage = 'Finish generation interrupted due to disconnect. Original artwork is preserved.';
            this._emitState();
          }
        })
      );
    }
  }

  _registerOverlay() {
    this._engine.setOverlayRenderer(this._overlayId, (ctx) => {
      if (
        !this.candidate ||
        this.candidate.stale ||
        this.compareMode !== COMPARE_MODES.CANDIDATE
      ) {
        return;
      }

      const drawCanvas =
        this.candidate.scope === FINISH_SCOPES.LASSO && this.candidate.maskedPreviewCanvas
          ? this.candidate.maskedPreviewCanvas
          : this.candidate.candidateCanvas;

      if (!drawCanvas) return;

      ctx.save();
      ctx.globalAlpha = this.candidateOpacity;
      ctx.drawImage(drawCanvas, 0, 0);
      ctx.restore();
    });
  }

  setScope(scope) {
    const next = scope === FINISH_SCOPES.LASSO ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE;
    if (this.scope === next) return this.scope;
    this.scope = next;
    this._emitState();
    return this.scope;
  }

  setCompareMode(mode) {
    const next = mode === COMPARE_MODES.ORIGINAL ? COMPARE_MODES.ORIGINAL : COMPARE_MODES.CANDIDATE;
    if (this.compareMode === next) return this.compareMode;
    this.compareMode = next;
    this._engine.scheduleRender();
    this._emitState();
    return this.compareMode;
  }

  toggleCompareOriginal() {
    return this.setCompareMode(
      this.compareMode === COMPARE_MODES.CANDIDATE ? COMPARE_MODES.ORIGINAL : COMPARE_MODES.CANDIDATE
    );
  }

  setCandidateOpacity(opacity) {
    const num = Number(opacity);
    if (!Number.isFinite(num)) return;
    this.candidateOpacity = Math.max(0.1, Math.min(1.0, num));
    this._engine.scheduleRender();
    this._emitState();
  }

  /**
   * Synchronously validate whether the current candidate is still safe to confirm.
   */
  validateCandidateFreshness(cand = this.candidate) {
    if (!cand) return { valid: false, reason: 'no_candidate' };
    if (cand.stale) return { valid: false, reason: cand.staleReason || 'stale_revision' };
    if (this._getDocumentEpoch() !== cand.documentEpoch) {
      return { valid: false, reason: 'stale_document_epoch' };
    }
    const layer = this._layerStore.getLayer(cand.layerId);
    if (!layer) {
      return { valid: false, reason: 'layer_deleted' };
    }
    if (layer.editRevision !== cand.baseEditRevision) {
      return { valid: false, reason: 'stale_revision' };
    }
    if (cand.width !== this._layerStore.width || cand.height !== this._layerStore.height) {
      return { valid: false, reason: 'dimension_mismatch' };
    }
    return { valid: true, layer };
  }

  canConfirm() {
    return this.validateCandidateFreshness().valid;
  }

  /**
   * Run manual high-quality finish generation (`mode: "finish"`) for whole canvas or lasso region.
   * Works even when `autoPreviewPaused === true`. Never mutates original drawing until confirmed.
   */
  async generateFinish({
    layerId = null,
    scope = this.scope,
    previewOnly = false,
    regionMaskCanvas = null,
    globalPrompt = null,
    negativePrompt = null,
    settings = undefined,
    mock = undefined,
    mockHeaders = null,
  } = {}) {
    if (this._destroyed) {
      return { status: 'error', reason: 'destroyed' };
    }

    const resolvedScope = scope === FINISH_SCOPES.LASSO ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE;
    const targetLayerId = layerId || this._layerStore.activeLayerId;
    const layer = this._layerStore.getLayer(targetLayerId);
    if (!layer) {
      this.lastStatusMessage = 'Target layer not found.';
      this._emitState();
      return { status: 'error', reason: 'layer_not_found' };
    }

    let snapshotMaskCanvas = null;
    if (resolvedScope === FINISH_SCOPES.LASSO) {
      const sourceMask =
        regionMaskCanvas || (this._lasso ? this._lasso.getRegionMaskCanvas() : null);
      if (!sourceMask) {
        this.lastStatusMessage = 'Draw a lasso selection before running regional finish.';
        this._emitState();
        return {
          status: 'error',
          reason: 'no_lasso_selection',
          message: this.lastStatusMessage,
        };
      }
      if (sourceMask.width !== this._layerStore.width || sourceMask.height !== this._layerStore.height) {
        this.lastStatusMessage = 'Lasso mask dimensions do not match the canvas.';
        this._emitState();
        return {
          status: 'error',
          reason: 'mask_dimension_mismatch',
          message: this.lastStatusMessage,
        };
      }
      snapshotMaskCanvas = cloneMaskCanvas(sourceMask, { createCanvas: this._createCanvas });
    }

    // Cancel any previous in-flight manual finish job so only the latest candidate can appear.
    const prevActive = this.activeRequest;
    this._candidateEpoch += 1;
    const myEpoch = this._candidateEpoch;
    if (prevActive) {
      this.activeRequest = null;
      this._conn.stopGeneration(prevActive.requestId).catch(() => {});
    }

    const apiInput = this._layerStore.exportLayerApiInput(layer.id, {
      regionMaskCanvas: snapshotMaskCanvas,
    });
    const requestId = this._requestIdFactory(
      resolvedScope === FINISH_SCOPES.LASSO ? 'finish-lasso' : 'finish-whole'
    );
    const connEpoch = this._conn.getConnectionEpoch();
    const docEpoch = this._getDocumentEpoch();

    const payload = {
      request_id: requestId,
      layer_id: apiInput.layer_id,
      edit_revision: apiInput.edit_revision,
      mode: 'finish',
      image_png_base64: apiInput.image_png_base64,
      global_prompt:
        typeof globalPrompt === 'string' && globalPrompt.length > 0
          ? globalPrompt
          : apiInput.global_prompt || '',
      negative_prompt:
        typeof negativePrompt === 'string' && negativePrompt.length > 0
          ? negativePrompt
          : apiInput.negative_prompt || '',
      region_mask_png_base64: snapshotMaskCanvas ? apiInput.region_mask_png_base64 : null,
    };

    if (Array.isArray(apiInput.materials) && apiInput.materials.length > 0) {
      payload.materials = apiInput.materials;
    }

    const caps = this._conn.capabilities;
    const refSupported = !caps || !caps.reference_image || caps.reference_image.supported !== false;
    if (apiInput.reference_image && refSupported) {
      payload.reference_image = apiInput.reference_image;
    }
    const resolvedSettings =
      this._generationSettings &&
      typeof this._generationSettings.buildRequestSettings === 'function'
        ? this._generationSettings.buildRequestSettings('finish', settings)
        : settings
          ? { ...settings }
          : undefined;
    if (resolvedSettings) {
      payload.settings = resolvedSettings;
    }
    if (mock) {
      payload.mock = { ...mock };
    }

    const reqEntry = {
      requestId,
      layerId: layer.id,
      baseEditRevision: apiInput.edit_revision,
      documentEpoch: docEpoch,
      connectionEpoch: connEpoch,
      candidateEpoch: myEpoch,
      previewFenceEpoch:
        typeof this._layerStore.getPreviewFenceEpoch === 'function'
          ? this._layerStore.getPreviewFenceEpoch(layer.id)
          : 0,
      scope: resolvedScope,
      regionMaskCanvas: snapshotMaskCanvas,
      invalidatedReason: null,
      startedAt: Date.now(),
    };

    this.activeRequest = reqEntry;
    this.lastError = null;
    this.lastStatusMessage =
      resolvedScope === FINISH_SCOPES.LASSO
        ? `Generating lasso finish (${layer.id} · rev ${apiInput.edit_revision})...`
        : `Generating whole-canvas finish (${layer.id} · rev ${apiInput.edit_revision})...`;
    this._emitState();

    const res = await this._conn.submitGeneration(payload, {
      trigger: 'manual',
      mockHeaders,
      applyToPreviewOverlay: false,
    });

    const isStillMine = () =>
      !this._destroyed &&
      myEpoch === this._candidateEpoch &&
      this._conn.getConnectionEpoch() === connEpoch &&
      this._getDocumentEpoch() === docEpoch &&
      !(
        typeof this._layerStore.isPreviewFrozen === 'function' &&
        this._layerStore.isPreviewFrozen(reqEntry.layerId)
      ) &&
      (typeof this._layerStore.getPreviewFenceEpoch !== 'function' ||
        this._layerStore.getPreviewFenceEpoch(reqEntry.layerId) === reqEntry.previewFenceEpoch);

    if (this.activeRequest && this.activeRequest.requestId === requestId) {
      this.activeRequest = null;
    }

    if (!isStillMine()) {
      this._emitState();
      return { status: 'stale', requestId };
    }

    if (res.status === 'cancelled') {
      this.lastStatusMessage = 'Finish generation stopped. Original artwork is preserved.';
      this._emitState();
      return { status: 'cancelled', requestId };
    }

    if (res.status === 'stale') {
      this._emitState();
      return { status: 'stale', requestId };
    }

    if (res.status === 'error') {
      this.lastError = res.error || null;
      this.lastStatusMessage =
        (res.error && res.error.userMessage) ||
        'Finish generation failed. Original artwork is preserved.';
      this._emitState();
      return { status: 'error', requestId, error: res.error };
    }

    if (previewOnly && (res.data.request_id !== requestId || res.data.layer_id !== layer.id ||
        res.data.edit_revision !== apiInput.edit_revision || res.data.mode !== 'finish')) {
      this._emitState();
      return { status: 'error', requestId, reason: 'unexpected_response' };
    }

    // Decode generated PNG asynchronously without mutating drawing/committed canvases
    let img;
    try {
      img = await this._decodePng(res.data.image_png_base64);
    } catch (decodeErr) {
      if (!isStillMine()) return { status: 'stale', requestId };
      this.lastStatusMessage = 'Failed to decode generated PNG. Original artwork is preserved.';
      this._emitState();
      return { status: 'error', requestId, error: decodeErr };
    }

    if (!isStillMine()) {
      this._emitState();
      return { status: 'stale', requestId };
    }

    const w = Number(img.naturalWidth || img.width);
    const h = Number(img.naturalHeight || img.height);
    const candidateCanvas = this._createCanvas(w, h);
    const cctx = candidateCanvas.getContext('2d', { willReadFrequently: true });
    cctx.clearRect(0, 0, w, h);
    cctx.drawImage(img, 0, 0, w, h);

    const maskedPreviewCanvas =
      resolvedScope === FINISH_SCOPES.LASSO && snapshotMaskCanvas
        ? buildMaskedCandidateCanvas(candidateCanvas, snapshotMaskCanvas, this._createCanvas)
        : null;

    // Check if the user edited/deleted the target layer while this finish request was running!
    const currentLayer = this._layerStore.getLayer(reqEntry.layerId);
    let staleReason = reqEntry.invalidatedReason;
    if (!staleReason) {
      if (!currentLayer) staleReason = 'layer_deleted';
      else if (currentLayer.editRevision !== reqEntry.baseEditRevision) staleReason = 'stale_revision';
      else if (w !== this._layerStore.width || h !== this._layerStore.height) staleReason = 'dimension_mismatch';
    }

    const isStale = Boolean(staleReason);
    // Toolbar retries replace the layer preview, never the separate export candidate.
    if (previewOnly) {
      this._emitState();
      if (isStale || !layer.previewCanvas) return { status: 'stale', requestId, reason: staleReason };
      if (maskedPreviewCanvas) {
        // Knock out the selection before inserting new pixels, including transparent ones.
        cctx.clearRect(0, 0, w, h);
        cctx.drawImage(layer.previewCanvas, 0, 0);
        cctx.globalCompositeOperation = 'destination-out';
        cctx.drawImage(snapshotMaskCanvas, 0, 0);
        cctx.globalCompositeOperation = 'source-over';
        cctx.drawImage(maskedPreviewCanvas, 0, 0);
      }
      return { status: 'ready', requestId, previewCanvas: candidateCanvas };
    }

    this.candidate = {
      requestId: res.data.request_id,
      layerId: reqEntry.layerId,
      baseEditRevision: reqEntry.baseEditRevision,
      documentEpoch: docEpoch,
      connectionEpoch: connEpoch,
      scope: resolvedScope,
      regionMaskCanvas: snapshotMaskCanvas,
      width: w,
      height: h,
      imagePngBase64: res.data.image_png_base64,
      candidateCanvas,
      maskedPreviewCanvas,
      timings: res.data.timings ? { ...res.data.timings } : null,
      appliedSettings: res.data.applied_settings ? { ...res.data.applied_settings } : null,
      warnings: Array.isArray(res.data.warnings) ? [...res.data.warnings] : [],
      stale: isStale,
      staleReason,
      receivedAt: Date.now(),
    };

    if (isStale) {
      this.lastStatusMessage =
        staleReason === 'layer_deleted'
          ? 'Target layer was deleted during generation; candidate cannot be committed.'
          : 'Layer was edited during generation; candidate cannot be committed. Please regenerate.';
      this._emitState();
      this._engine.render();
      return { status: 'stale_candidate', requestId: this.candidate.requestId, reason: staleReason, candidate: this.candidate };
    }

    this.compareMode = COMPARE_MODES.CANDIDATE;
    this.lastStatusMessage =
      resolvedScope === FINISH_SCOPES.LASSO
        ? 'Lasso finish candidate ready. Compare with original, then confirm or discard.'
        : 'Whole-canvas finish candidate ready. Compare with original, then confirm or discard.';

    this._emitState();
    this._engine.render();
    return { status: 'ready', requestId: this.candidate.requestId, candidate: this.candidate };
  }

  /**
   * Commit the reviewed candidate onto the target layer as ONE undoable/redoable operation.
   * Refuses if the candidate became stale (mid-generation or post-generation edit/delete/reset).
   */
  confirmCandidate() {
    const check = this.validateCandidateFreshness();
    if (!check.valid) {
      if (this.candidate && !this.candidate.stale) {
        this.candidate.stale = true;
        this.candidate.staleReason = check.reason;
      }
      this.lastStatusMessage =
        check.reason === 'no_candidate'
          ? 'No finish candidate available to confirm.'
          : 'Artwork has changed since generation; please regenerate before confirming.';
      this._emitState();
      this._engine.scheduleRender();
      return { ok: false, reason: check.reason };
    }

    const cand = this.candidate;
    const label =
      cand.scope === FINISH_SCOPES.LASSO
        ? 'Commit Partial Finish (Lasso)'
        : 'Commit Whole Finish';

    const commitRes = this._engine.commitLayerGeneration(cand.layerId, cand.candidateCanvas, {
      regionMaskCanvas: cand.scope === FINISH_SCOPES.LASSO ? cand.regionMaskCanvas : null,
      label,
    });

    if (!commitRes.ok) {
      this.lastStatusMessage = `Commit failed (${commitRes.reason}).`;
      this._emitState();
      return commitRes;
    }

    this._candidateEpoch += 1;
    this.candidate = null;
    this.compareMode = COMPARE_MODES.CANDIDATE;
    this.lastStatusMessage = `Committed finish to ${cand.layerId} (rev ${commitRes.editRevision}).`;
    this._emitState();
    this._engine.render();
    return {
      ok: true,
      layerId: cand.layerId,
      editRevision: commitRes.editRevision,
      scope: cand.scope,
      requestId: cand.requestId,
    };
  }

  /**
   * Discard candidate / active finish request ONLY if it targets `layerId` (leaving unrelated layers untouched).
   */
  discardCandidateForLayer(layerId) {
    if (!layerId) return { ok: false };
    let changed = false;
    if (this.activeRequest && this.activeRequest.layerId === layerId) {
      const reqId = this.activeRequest.requestId;
      this._candidateEpoch += 1;
      this.activeRequest = null;
      this._conn.stopGeneration(reqId).catch(() => {});
      changed = true;
    }
    if (this.candidate && this.candidate.layerId === layerId) {
      this._candidateEpoch += 1;
      this.candidate = null;
      this.compareMode = COMPARE_MODES.CANDIDATE;
      changed = true;
    }
    if (changed) {
      this.lastStatusMessage = 'Candidate discarded. Original artwork is preserved.';
      this._emitState();
      this._engine.render();
    }
    return { ok: true, changed };
  }

  /**
   * Clear candidate bookkeeping after an external frozen-snapshot commit succeeded for `layerId`.
   */
  consumeCandidateAfterExternalCommit(layerId, requestId = null) {
    if (!layerId) return false;
    let changed = false;
    if (
      this.candidate &&
      this.candidate.layerId === layerId &&
      (!requestId || this.candidate.requestId === requestId)
    ) {
      this._candidateEpoch += 1;
      this.candidate = null;
      this.compareMode = COMPARE_MODES.CANDIDATE;
      changed = true;
    }
    if (this.activeRequest && this.activeRequest.layerId === layerId) {
      const reqId = this.activeRequest.requestId;
      this._candidateEpoch += 1;
      this.activeRequest = null;
      this._conn.stopGeneration(reqId).catch(() => {});
      changed = true;
    }
    if (changed) {
      this._emitState();
      this._engine.render();
    }
    return changed;
  }

  /**
   * Discard the pending candidate (or stop an in-flight finish request) without changing original art.
   */
  async cancelCandidate() {
    this._candidateEpoch += 1;
    const running = this.activeRequest;
    this.activeRequest = null;
    this.candidate = null;
    this.compareMode = COMPARE_MODES.CANDIDATE;

    if (running) {
      await this._conn.stopGeneration(running.requestId);
    }

    this.lastStatusMessage = 'Candidate discarded. Original artwork is preserved.';
    this._emitState();
    this._engine.render();
    return { ok: true };
  }

  /**
   * Reusable helper for Issue #15 ("再生成して書き出す"): runs finish generation for a layer
   * and returns `{ status, candidate, confirm, cancel }` so the caller can let the user review
   * and confirm before exporting the layer PNG.
   */
  async runFinishForLayer(
    layerId,
    { scope = FINISH_SCOPES.WHOLE, regionMaskCanvas = null, settings = undefined, mock = undefined } = {}
  ) {
    const out = await this.generateFinish({
      layerId,
      scope,
      regionMaskCanvas,
      settings,
      mock,
    });
    return {
      ...out,
      confirm: () => this.confirmCandidate(),
      cancel: () => this.cancelCandidate(),
    };
  }

  getState() {
    const check = this.validateCandidateFreshness();
    const hasLasso = Boolean(this._lasso && this._lasso.hasSelection());
    return {
      scope: this.scope,
      compareMode: this.compareMode,
      candidateOpacity: this.candidateOpacity,
      hasLassoSelection: hasLasso,
      lassoPixelCount: this._lasso ? this._lasso.maskPixelCount : 0,
      isGenerating: Boolean(this.activeRequest),
      activeRequest: this.activeRequest
        ? {
            requestId: this.activeRequest.requestId,
            layerId: this.activeRequest.layerId,
            baseEditRevision: this.activeRequest.baseEditRevision,
            scope: this.activeRequest.scope,
            invalidatedReason: this.activeRequest.invalidatedReason,
          }
        : null,
      candidate: this.candidate ? { ...this.candidate } : null,
      canConfirm: check.valid,
      confirmBlockedReason: check.valid ? null : check.reason,
      lastStatusMessage: this.lastStatusMessage,
      isGeneratable: this._conn.isGeneratable(),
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
    this._candidateEpoch += 1;
    this.activeRequest = null;
    this.candidate = null;
    for (const unsub of this._unsubs) {
      unsub();
    }
    this._unsubs = [];
    this._engine.setOverlayRenderer(this._overlayId, null);
    this._listeners.clear();
  }
}

/**
 * Deterministic before/after commit handoff sample for Issues #14 (save/load) and #15 (PNG export).
 *
 * Builds a 2-layer 64x64 scene:
 * - layer_01: initial hand-drawn wooden handle + metallic ornament, then lasso-commits ONLY the
 *   metal ornament region (keeping wood & outside transparency bit-identical), then adds a new
 *   hand-drawn highlight stroke AND attaches an unconfirmed display-only previewCanvas so #14/#15
 *   can verify that neither saved projects nor exported PNGs ever include unconfirmed previews/candidates.
 * - layer_02: independent separate layer so #14/#15 verify per-layer isolation.
 */
export function createBeforeAfterCommitSample(
  engine,
  { createCanvas = defaultCreateCanvas } = {}
) {
  engine.newDocument(64, 64);
  const ps = engine.paletteStore;
  ps.setGlobalPrompt('pop dark illustration, clean vector shading, game prop asset');
  ps.setNegativePrompt('photorealistic, blurry, watermark, text');

  const l1 = engine.layerStore.getActiveLayer();
  // Paint initial wood (left x=8..31) and metal (right x=32..55) on layer_01 drawingCanvas
  l1.drawingCtx.fillStyle = '#8B5A2B';
  l1.drawingCtx.fillRect(8, 16, 24, 32);
  l1.drawingCtx.fillStyle = '#B0B8C1';
  l1.drawingCtx.fillRect(32, 16, 24, 32);
  engine.layerStore.incrementEditRevision(l1.id);

  const beforeCommitImageData = new ImageData(
    new Uint8ClampedArray(engine.layerStore.getLayerCompositeImageData(l1.id).data),
    64,
    64
  );
  const beforeCommitPngBase64 = engine.layerStore.exportLayerPngBase64(l1.id);

  // Keep exactly 2 layers for the handoff sample: reuse layer_02 when pre-created, else add one.
  const existingLayers = engine.layerStore.getLayers().slice();
  for (let i = existingLayers.length - 1; i >= 2; i -= 1) {
    engine.layerStore.deleteLayer(existingLayers[i].id);
  }
  if (engine.layerStore.layers.length === 2) {
    engine.layerStore._layerSeq = 2;
  }
  let l2 = engine.layerStore.getLayers()[1] || null;
  if (l2) {
    engine.renameLayer(l2.id, 'Other Layer');
    engine.setActiveLayer(l2.id);
  } else {
    const add2 = engine.addLayer({ name: 'Other Layer' });
    l2 = add2.layer;
  }
  l2.drawingCtx.fillStyle = '#65BBE9';
  l2.drawingCtx.fillRect(10, 4, 44, 8);
  engine.layerStore.incrementEditRevision(l2.id);
  const layer2BeforeBase64 = engine.layerStore.exportLayerPngBase64(l2.id);

  // Switch back to layer_01 and lasso-commit ONLY the metal ornament region (x=32..55, y=16..47)
  engine.setActiveLayer(l1.id);
  const { canvas: lassoMaskCanvas } = rasterizePolygonToBinaryMask(
    [
      { x: 32, y: 16 },
      { x: 56, y: 16 },
      { x: 56, y: 48 },
      { x: 32, y: 48 },
    ],
    64,
    64,
    { createCanvas }
  );

  // Stylized metal finish candidate (bright silver-gold ornament inside metal bounds, transparent outside)
  const finishCanvas = createCanvas(64, 64);
  const fctx = finishCanvas.getContext('2d');
  fctx.fillStyle = '#E6ECF2';
  fctx.fillRect(32, 16, 24, 32);
  fctx.fillStyle = '#6D7682';
  fctx.fillRect(36, 20, 16, 24);

  const commitRes = engine.commitLayerGeneration(l1.id, finishCanvas, {
    regionMaskCanvas: lassoMaskCanvas,
    label: 'Commit Metal Ornament Partial Finish',
  });

  // Add a hand-drawn highlight stroke on top of committed layer_01
  l1.drawingCtx.fillStyle = '#FFFEF2';
  l1.drawingCtx.fillRect(40, 24, 8, 8);
  engine.layerStore.incrementEditRevision(l1.id);

  const afterCommitImageData = new ImageData(
    new Uint8ClampedArray(engine.layerStore.getLayerCompositeImageData(l1.id).data),
    64,
    64
  );
  const afterCommitPngBase64 = engine.layerStore.exportLayerPngBase64(l1.id);

  // Attach an unmistakable bright-magenta unconfirmed display-only preview on layer_01
  // so #14 (save/load) and #15 (PNG export) can assert it NEVER leaks into saved/exported bytes!
  const unconfirmedPreview = createCanvas(64, 64);
  const pctx = unconfirmedPreview.getContext('2d');
  pctx.fillStyle = '#FF00FF';
  pctx.fillRect(0, 0, 64, 64);
  engine.applyLayerPreview(l1.id, l1.editRevision, unconfirmedPreview, {
    documentEpoch: engine.layerStore.documentEpoch,
    requestId: 'sample-unconfirmed-preview',
  });

  engine.render();

  return {
    width: 64,
    height: 64,
    layer1Id: l1.id,
    layer2Id: l2.id,
    commitRevision: commitRes.editRevision,
    currentLayer1Revision: l1.editRevision,
    lassoMaskCanvas,
    beforeCommitImageData,
    beforeCommitPngBase64,
    afterCommitImageData,
    afterCommitPngBase64,
    layer2PngBase64: engine.layerStore.exportLayerPngBase64(l2.id),
    layer2Unchanged: engine.layerStore.exportLayerPngBase64(l2.id) === layer2BeforeBase64,
    unconfirmedPreviewPresent: engine.layerStore.hasFreshPreview(l1.id),
  };
}
