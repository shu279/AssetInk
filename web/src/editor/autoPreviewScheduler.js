/**
 * 5-Second Per-Layer Auto-Preview Scheduler & Telemetry Tracker (Issue #12).
 *
 * Guarantees:
 * - Polls every `intervalMs` (default 5000 ms, injectable clock/timer for deterministic tests).
 * - Handles 1, multiple, and up to MAX_LAYERS (10) layers concurrently without blocking strokes.
 * - Skips layers with `autoPreviewEnabled === false`, untouched layers (editRevision === 0),
 *   and layers whose `(editRevision, settingsFingerprint)` matches their last applied/committed preview.
 * - Slow-generation (>5s) coalescing: never queues stale intermediate snapshots for a busy layer;
 *   records that a follow-up is needed and sends ONLY the latest snapshot once the slot clears.
 * - Strict stale rejection (both before AND after async PNG decode) across:
 *   `editRevision`, `settingsFingerprint`, deleted layers (`layer_deleted`),
 *   `documentEpoch` (`newDocument`), `connectionEpoch` (disconnect/reconnect/switch),
 *   explicit `stopGeneration()`, and manual `commitLayerGeneration()` (never resurrects!).
 * - Pause / Resume: pausing halts new dispatches immediately; resuming dispatches latest dirty layers.
 * - Monotonic client telemetry (`performance.now()`) per `(request_id, layer_id, edit_revision,
 *   settings_version)` strictly separating 5s interval wait (`edit_to_display_ms`) from
 *   `send_to_display_ms` and server stage timings (`queue/preprocess/gpu/encode/total ms`) for #16.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { generateRequestId } from '../api/client.js';

export const DEFAULT_INTERVAL_MS = 5000;
export const MAX_METRIC_RECORDS = 200;

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function fnv1aHex(str) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function roundMs(value) {
  if (!Number.isFinite(value)) return null;
  return Math.round(value * 1000) / 1000;
}

/**
 * Compute a deterministic fingerprint of generation settings relevant to `layer`.
 * Includes global/negative prompt, reference image hash, generation strength override,
 * non-default interior translucency, small-region detail, and synthesis modes, and ONLY
 * materials present on `layer.semanticMask` (so editing an unrelated material does not
 * dirty other layers).
 */
export function computeLayerSettingsFingerprint(layer, paletteStore, generationSettings = null) {
  const strengthOverride =
    generationSettings && generationSettings.strengthOverride !== undefined
      ? generationSettings.strengthOverride
      : null;

  const rawInteriorAlpha =
    generationSettings && typeof generationSettings.getInteriorAlphaMode === 'function'
      ? generationSettings.getInteriorAlphaMode()
      : generationSettings && typeof generationSettings.interiorAlphaMode === 'string'
        ? generationSettings.interiorAlphaMode
        : 'preserve';
  const interiorAlphaMode =
    rawInteriorAlpha && rawInteriorAlpha !== 'preserve' ? rawInteriorAlpha : null;

  const rawCropDetail =
    generationSettings && typeof generationSettings.getCropDetailMode === 'function'
      ? generationSettings.getCropDetailMode()
      : generationSettings && typeof generationSettings.cropDetailMode === 'string'
        ? generationSettings.cropDetailMode
        : 'off';
  const cropDetailMode =
    rawCropDetail && rawCropDetail !== 'off' ? rawCropDetail : null;

  const rawSynthesisMode =
    generationSettings && typeof generationSettings.getSynthesisMode === 'function'
      ? generationSettings.getSynthesisMode()
      : generationSettings && typeof generationSettings.synthesisMode === 'string'
        ? generationSettings.synthesisMode
        : 'standard';
  const synthesisMode =
    rawSynthesisMode && rawSynthesisMode !== 'standard' ? rawSynthesisMode : null;

  if (!paletteStore) {
    if (
      strengthOverride === null &&
      interiorAlphaMode === null &&
      cropDetailMode === null &&
      synthesisMode === null
    ) {
      return 'no-palette';
    }
    const noPalObj = { gs: strengthOverride };
    if (interiorAlphaMode !== null) {
      noPalObj.ia = interiorAlphaMode;
    }
    if (cropDetailMode !== null) {
      noPalObj.cd = cropDetailMode;
    }
    if (synthesisMode !== null) {
      noPalObj.sm = synthesisMode;
    }
    return JSON.stringify(noPalObj);
  }

  const ref = paletteStore.referenceImage;
  const refSig = ref
    ? {
        mode: ref.mode || 'style',
        weight: Number(ref.weight ?? 0.6),
        len: typeof ref.image_png_base64 === 'string' ? ref.image_png_base64.length : 0,
        hash:
          typeof ref.image_png_base64 === 'string'
            ? fnv1aHex(ref.image_png_base64)
            : '',
      }
    : null;

  let presentMaterials = [];
  let matSigs = [];
  if (layer && layer.semanticMask && typeof layer.semanticMask.getPresentMaskIndices === 'function') {
    const present = layer.semanticMask.getPresentMaskIndices();
    if (present.size > 0) {
      presentMaterials = paletteStore
        .getMaterials()
        .filter((m) => present.has(m.maskIndex));
      matSigs = presentMaterials
        .map((m) => ({
          id: m.id,
          name: m.name,
          prompt: m.prompt,
          color: m.color,
          paletteColors: m.paletteColors,
          opacity: m.opacity,
        }))
        .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    }
  }

  const fpObj = {
    g: paletteStore.globalPrompt || '',
    n: paletteStore.negativePrompt || '',
    r: refSig,
    m: matSigs,
    gs: strengthOverride,
  };
  if (interiorAlphaMode !== null) {
    fpObj.ia = interiorAlphaMode;
  }
  if (cropDetailMode !== null) {
    fpObj.cd = cropDetailMode;
  }
  if (synthesisMode !== null) {
    fpObj.sm = synthesisMode;
  }
  return JSON.stringify(fpObj);
}

function makeLayerVersionKey(editRevision, settingsFingerprint) {
  return `${editRevision}|${settingsFingerprint}`;
}

export function computePercentile(values, percentile) {
  if (!Array.isArray(values) || values.length === 0) return null;
  const sorted = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return roundMs(sorted[0]);
  const rank = (percentile / 100) * (sorted.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  const frac = rank - low;
  return roundMs(sorted[low] + (sorted[high] - sorted[low]) * frac);
}

export function summarizeTimingSeries(values) {
  const finite = values.filter((v) => Number.isFinite(v));
  if (finite.length === 0) {
    return { count: 0, median: null, p95: null, min: null, max: null };
  }
  const sorted = finite.slice().sort((a, b) => a - b);
  return {
    count: sorted.length,
    median: computePercentile(sorted, 50),
    p95: computePercentile(sorted, 95),
    min: roundMs(sorted[0]),
    max: roundMs(sorted[sorted.length - 1]),
  };
}

export class AutoPreviewScheduler {
  constructor({
    engine,
    layerStore = null,
    paletteStore = null,
    connectionManager,
    generationSettings = null,
    intervalMs = DEFAULT_INTERVAL_MS,
    nowMs = defaultNowMs,
    scheduleInterval = (fn, ms) => setInterval(fn, ms),
    clearIntervalFn = (id) => clearInterval(id),
    decodePng = decodePngBase64,
    requestIdFactory = generateRequestId,
    mockOptionsProvider = null,
    autoStart = true,
    dispatchOnResume = true,
    dispatchCoalescedOnSettle = true,
    maxRecords = MAX_METRIC_RECORDS,
  }) {
    if (!engine || !connectionManager) {
      throw new Error('AutoPreviewScheduler requires engine and connectionManager.');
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
    this.intervalMs = Math.max(10, Number(intervalMs) || DEFAULT_INTERVAL_MS);
    this._nowMs = nowMs;
    this._scheduleInterval = scheduleInterval;
    this._clearInterval = clearIntervalFn;
    this._decodePng = decodePng;
    this._requestIdFactory = requestIdFactory;
    this._mockOptionsProvider = typeof mockOptionsProvider === 'function' ? mockOptionsProvider : null;
    this._dispatchOnResume = Boolean(dispatchOnResume);
    this._dispatchCoalescedOnSettle = Boolean(dispatchCoalescedOnSettle);
    this._maxRecords = Math.max(10, Number(maxRecords) || MAX_METRIC_RECORDS);

    this._timerId = null;
    this._running = false;
    this._destroyed = false;
    this._listeners = new Set();

    // Monotonic settings version, pause guard epoch & stop guard epoch
    this.settingsVersion = 0;
    this._pauseEpoch = 0;
    this._stopEpoch = 0;
    this._layerTrackers = new Map();

    // Input suggestion typing hold (Issue #158)
    this._inputSuggestionHold = false;
    this._inputSuggestionHoldReason = null;
    this._heldPendingDispatch = false;

    // Telemetry counters & ring buffer (#16 handoff)
    this._counters = {
      ticks: 0,
      dispatched: 0,
      applied: 0,
      discarded_stale: 0,
      cancelled: 0,
      failed: 0,
      coalesced_ticks: 0,
      skipped_paused: 0,
      skipped_input_hold: 0,
      skipped_disconnected: 0,
      skipped_layer_off: 0,
      skipped_unchanged: 0,
    };
    this._records = [];

    this._initExistingLayerTrackers();
    this._bindSubscriptions();

    if (autoStart) {
      this.start();
    }
  }

  _computeFingerprint(layer) {
    return computeLayerSettingsFingerprint(layer, this._paletteStore, this._generationSettings);
  }

  _initExistingLayerTrackers() {
    const now = this._nowMs();
    for (const layer of this._layerStore.getLayers()) {
      const fp = this._computeFingerprint(layer);
      const tracker = this._createTracker(layer.id, {
        lastEditAtMs: layer.editRevision > 0 ? now : null,
        lastEditRevision: layer.editRevision,
        lastSettingsFingerprint: fp,
      });
      this._layerTrackers.set(layer.id, tracker);
    }
  }

  _createTracker(layerId, overrides = {}) {
    return {
      layerId,
      lastEditAtMs: null,
      lastEditRevision: 0,
      lastSettingsFingerprint: '',
      lastCompletedKey: null,
      lastFailedNonRetryableKey: null,
      inFlight: null,
      needsLatestDispatch: false,
      guardEpoch: 0,
      lastOutcome: null,
      ...overrides,
    };
  }

  _getOrCreateTracker(layer) {
    let tracker = this._layerTrackers.get(layer.id);
    if (!tracker) {
      const fp = this._computeFingerprint(layer);
      tracker = this._createTracker(layer.id, {
        lastEditAtMs: layer.editRevision > 0 ? this._nowMs() : null,
        lastEditRevision: layer.editRevision,
        lastSettingsFingerprint: fp,
      });
      this._layerTrackers.set(layer.id, tracker);
    }
    return tracker;
  }

  /**
   * Mark every currently loaded layer as clean/up-to-date so project loads never
   * auto-trigger generation while later edits or strength changes still dispatch.
   */
  markLoadedClean() {
    const validIds = new Set();
    for (const layer of this._layerStore.getLayers()) {
      validIds.add(layer.id);
      const fp = this._computeFingerprint(layer);
      const tracker = this._getOrCreateTracker(layer);
      tracker.guardEpoch += 1;
      tracker.inFlight = null;
      tracker.needsLatestDispatch = false;
      tracker.lastEditAtMs = null;
      tracker.lastEditRevision = layer.editRevision;
      tracker.lastSettingsFingerprint = fp;
      tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
      tracker.lastFailedNonRetryableKey = null;
      tracker.lastOutcome = null;
    }
    for (const existingId of Array.from(this._layerTrackers.keys())) {
      if (!validIds.has(existingId)) {
        this._layerTrackers.delete(existingId);
      }
    }
    this._heldPendingDispatch = false;
    this._emitState();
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
            this._handleDocumentReset();
            return;
          }

          if (type === 'layer:revision' && detail && detail.layerId) {
            // The following layer:commit event marks this revision clean. Never queue it as an edit.
            if (detail.generationCommit) return;
            const layer = this._layerStore.getLayer(detail.layerId);
            if (!layer) return;
            const tracker = this._getOrCreateTracker(layer);
            const now = this._nowMs();
            tracker.lastEditAtMs = now;
            tracker.lastEditRevision = layer.editRevision;
            tracker.lastSettingsFingerprint = this._computeFingerprint(layer);
            tracker.lastFailedNonRetryableKey = null;
            if (tracker.inFlight) {
              tracker.needsLatestDispatch = true;
            }
            if (this._inputSuggestionHold && layer.autoPreviewEnabled && layer.editRevision > 0) {
              this._heldPendingDispatch = true;
            }
            this._emitState();
            return;
          }

          if (type === 'layers:change' && detail) {
            if (detail.action === 'add' || detail.action === 'restore') {
              const layer = this._layerStore.getLayer(detail.layerId);
              if (layer) {
                const tracker = this._getOrCreateTracker(layer);
                tracker.lastEditRevision = layer.editRevision;
                tracker.lastSettingsFingerprint = this._computeFingerprint(layer);
                if (layer.editRevision > 0) {
                  tracker.lastEditAtMs = this._nowMs();
                }
              }
              this._emitState();
            } else if (detail.action === 'delete' && detail.layerId) {
              this._handleLayerDeleted(detail.layerId);
            }
          }
        })
      );
    }

    if (this._paletteStore && typeof this._paletteStore.subscribe === 'function') {
      this._unsubs.push(
        this._paletteStore.subscribe((event) => {
          if (!event || this._destroyed) return;
          const relevant = new Set([
            'global:prompt',
            'global:negative',
            'global:reference',
            'material:update',
            'material:delete',
            'palette:restore',
          ]);
          if (!relevant.has(event.type)) return;

          this.settingsVersion += 1;
          const now = this._nowMs();
          let anyChanged = false;
          for (const layer of this._layerStore.getLayers()) {
            const tracker = this._getOrCreateTracker(layer);
            const nextFp = this._computeFingerprint(layer);
            if (nextFp !== tracker.lastSettingsFingerprint) {
              tracker.lastSettingsFingerprint = nextFp;
              tracker.lastFailedNonRetryableKey = null;
              if (layer.editRevision > 0) {
                tracker.lastEditAtMs = now;
                if (tracker.inFlight) {
                  tracker.needsLatestDispatch = true;
                }
                if (this._inputSuggestionHold && layer.autoPreviewEnabled) {
                  this._heldPendingDispatch = true;
                }
              }
              anyChanged = true;
            }
          }
          if (anyChanged) {
            this._emitState();
          }
        })
      );
    }

    if (this._generationSettings && typeof this._generationSettings.subscribe === 'function') {
      this._unsubs.push(
        this._generationSettings.subscribe((_state, event) => {
          if (this._destroyed) return;
          const settingChanged =
            !event ||
            event.strengthChanged !== false ||
            event.interiorAlphaChanged === true ||
            event.cropDetailChanged === true ||
            event.synthesisModeChanged === true;
          if (!settingChanged) return;

          let anyChanged = false;
          const now = this._nowMs();
          for (const layer of this._layerStore.getLayers()) {
            const tracker = this._getOrCreateTracker(layer);
            const nextFp = this._computeFingerprint(layer);
            if (nextFp !== tracker.lastSettingsFingerprint) {
              tracker.lastSettingsFingerprint = nextFp;
              tracker.lastFailedNonRetryableKey = null;
              if (layer.editRevision > 0) {
                tracker.lastEditAtMs = now;
                if (tracker.inFlight) {
                  tracker.needsLatestDispatch = true;
                }
                if (this._inputSuggestionHold && layer.autoPreviewEnabled) {
                  this._heldPendingDispatch = true;
                }
              }
              anyChanged = true;
            }
          }
          if (
            anyChanged ||
            (event &&
              (event.strengthChanged ||
                event.interiorAlphaChanged ||
                event.cropDetailChanged ||
                event.synthesisModeChanged))
          ) {
            this.settingsVersion += 1;
            this._emitState();
          }
        })
      );
    }

    if (typeof this._engine.on === 'function') {
      this._unsubs.push(
        this._engine.on('layer:commit', ({ layerId, editRevision }) => {
          if (this._destroyed || !layerId) return;
          const layer = this._layerStore.getLayer(layerId);
          if (!layer) return;
          const tracker = this._getOrCreateTracker(layer);

          // Bump guardEpoch & cancel any in-flight preview for this layer so old previews
          // can NEVER resurrect after a manual commit!
          tracker.guardEpoch += 1;
          tracker.needsLatestDispatch = false;
          const prevInFlight = tracker.inFlight;
          if (prevInFlight) {
            tracker.inFlight = null;
            this._conn.stopGeneration(prevInFlight.requestId).catch(() => {});
          }

          // Treat the freshly committed state as already up-to-date until the next edit or setting change.
          const fp = this._computeFingerprint(layer);
          tracker.lastSettingsFingerprint = fp;
          tracker.lastEditRevision = Number.isInteger(editRevision) ? editRevision : layer.editRevision;
          tracker.lastCompletedKey = makeLayerVersionKey(tracker.lastEditRevision, fp);
          tracker.lastFailedNonRetryableKey = null;
          this._emitState();
        })
      );
    }

    if (typeof this._conn.on === 'function') {
      this._unsubs.push(
        this._conn.on('generation:stop_requested', ({ requestIds = [], layerIds = [] } = {}) => {
          if (this._destroyed) return;
          const reqSet = new Set(requestIds);
          const layerSet = new Set(layerIds);
          if (reqSet.size === 0 && layerSet.size === 0) {
            this._stopEpoch += 1;
          }
          for (const tracker of this._layerTrackers.values()) {
            const matched =
              (tracker.inFlight && reqSet.has(tracker.inFlight.requestId)) ||
              layerSet.has(tracker.layerId) ||
              (reqSet.size === 0 && layerSet.size === 0);
            if (matched) {
              tracker.guardEpoch += 1;
              tracker.needsLatestDispatch = false;
              if (tracker.inFlight && (reqSet.size === 0 || reqSet.has(tracker.inFlight.requestId))) {
                tracker.inFlight = null;
              }
              // Prevent immediate re-resurrection of the stopped snapshot until a new edit/setting change
              // or explicit resume/manual trigger.
              const layer = this._layerStore.getLayer(tracker.layerId);
              if (layer) {
                const fp = this._computeFingerprint(layer);
                tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
              }
            }
          }
          this._emitState();
        })
      );

      this._unsubs.push(
        this._conn.on('autoPreview:change', ({ paused }) => {
          if (this._destroyed) return;
          if (paused) {
            this._pauseEpoch += 1;
            for (const tracker of this._layerTrackers.values()) {
              tracker.guardEpoch += 1;
              tracker.inFlight = null;
              tracker.needsLatestDispatch = false;
            }
          }
          this._emitState();
          if (!paused && this._dispatchOnResume && this._conn.isGeneratable()) {
            this.tick({ reason: 'resume' });
          }
        })
      );

      this._unsubs.push(
        this._conn.on('disconnect', () => {
          if (this._destroyed) return;
          this._inputSuggestionHold = false;
          this._inputSuggestionHoldReason = null;
          this._heldPendingDispatch = false;
          for (const tracker of this._layerTrackers.values()) {
            tracker.guardEpoch += 1;
            tracker.inFlight = null;
            tracker.needsLatestDispatch = false;
          }
          this._emitState();
        })
      );

      this._unsubs.push(
        this._conn.on('connect', () => {
          if (this._destroyed) return;
          // Clear stale in-flight references from any prior session; keep lastEditAtMs intact
          // so offline edits update on the next tick!
          for (const tracker of this._layerTrackers.values()) {
            tracker.inFlight = null;
            tracker.lastFailedNonRetryableKey = null;
          }
          this._emitState();
        })
      );
    }
  }

  _handleDocumentReset() {
    this._heldPendingDispatch = false;
    for (const tracker of this._layerTrackers.values()) {
      tracker.guardEpoch += 1;
      tracker.inFlight = null;
      tracker.needsLatestDispatch = false;
    }
    this._layerTrackers.clear();
    this._initExistingLayerTrackers();
    this._emitState();
  }

  /**
   * Fence a single layer after explicit preview discard or commit so any in-flight
   * auto-preview for that layer is cancelled and cannot resurrect on the same revision.
   */
  fenceLayerAfterDiscard(layerId) {
    if (this._destroyed || !layerId) return;
    const tracker = this._layerTrackers.get(layerId);
    const layer = this._layerStore.getLayer(layerId);
    if (tracker) {
      tracker.guardEpoch += 1;
      tracker.needsLatestDispatch = false;
      const inFlight = tracker.inFlight;
      if (inFlight) {
        tracker.inFlight = null;
        this._conn.stopGeneration(inFlight.requestId).catch(() => {});
      }
      if (layer) {
        const fp = this._computeFingerprint(layer);
        tracker.lastSettingsFingerprint = fp;
        tracker.lastEditRevision = layer.editRevision;
        tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
      }
    }
    this._emitState();
  }

  _handleLayerDeleted(layerId) {
    const tracker = this._layerTrackers.get(layerId);
    if (tracker) {
      tracker.guardEpoch += 1;
      tracker.needsLatestDispatch = false;
      const inFlight = tracker.inFlight;
      tracker.inFlight = null;
      this._layerTrackers.delete(layerId);
      if (inFlight) {
        this._conn.stopGeneration(inFlight.requestId).catch(() => {});
      }
    }
    this._emitState();
  }

  start() {
    if (this._destroyed || this._running) return false;
    this._running = true;
    this._timerId = this._scheduleInterval(() => {
      this.tick({ reason: 'interval' });
    }, this.intervalMs);
    this._emitState();
    return true;
  }

  stop() {
    if (!this._running) return false;
    this._running = false;
    if (this._timerId !== null) {
      this._clearInterval(this._timerId);
      this._timerId = null;
    }
    this._emitState();
    return true;
  }

  isRunning() {
    return this._running;
  }

  isInputSuggestionHeld() {
    return this._inputSuggestionHold;
  }

  _hasAnyDirtyLayer() {
    for (const layer of this._layerStore.getLayers()) {
      if (!layer.autoPreviewEnabled || layer.editRevision === 0) continue;
      const tracker = this._getOrCreateTracker(layer);
      if (tracker.inFlight) continue;
      const fp = this._computeFingerprint(layer);
      const currentKey = makeLayerVersionKey(layer.editRevision, fp);
      if (
        tracker.lastCompletedKey !== currentKey &&
        tracker.lastFailedNonRetryableKey !== currentKey
      ) {
        return true;
      }
    }
    return false;
  }

  /**
   * Hold or release automatic preview dispatches while typing/selecting prompt suggestions
   * (Issue #158).
   *
   * Guarantees:
   * - While held, postpones NEW auto-preview dispatches without cancelling any in-flight
   *   manual finish job or altering `connectionManager.autoPreviewPaused`.
   * - When released, coalesces pending edits to ONLY the latest per-layer state and NEVER
   *   auto-resumes if the user manually paused/disabled auto-preview.
   */
  setInputSuggestionHold(held, { reason = null, shouldResumeAutoPreview = true } = {}) {
    if (this._destroyed) {
      return { held: false, reason: 'destroyed', dispatched: [] };
    }

    const nextHeld = Boolean(held);
    if (nextHeld) {
      this._inputSuggestionHold = true;
      this._inputSuggestionHoldReason =
        typeof reason === 'string' && reason ? reason : 'typing';
      this._emitState();
      return {
        held: true,
        reason: this._inputSuggestionHoldReason,
        dispatched: [],
      };
    }

    if (!this._inputSuggestionHold) {
      return {
        held: false,
        reason: typeof reason === 'string' ? reason : null,
        dispatched: [],
      };
    }

    const hadPending = this._heldPendingDispatch;
    this._inputSuggestionHold = false;
    this._inputSuggestionHoldReason = null;
    this._heldPendingDispatch = false;
    this._emitState();

    const suppressFlushReasons = new Set([
      'disconnect',
      'project_switch',
      'destroy',
      'user_disabled_auto_preview',
    ]);
    const canFlush =
      shouldResumeAutoPreview !== false &&
      !suppressFlushReasons.has(reason) &&
      !this._conn.isAutoPreviewPaused() &&
      this._conn.isGeneratable() &&
      this._dispatchOnResume;

    if (canFlush && (hadPending || this._hasAnyDirtyLayer())) {
      const tickRes = this.tick({ reason: 'input_hold_release' });
      return {
        held: false,
        reason: typeof reason === 'string' ? reason : null,
        dispatched: tickRes.dispatched,
      };
    }

    return {
      held: false,
      reason: typeof reason === 'string' ? reason : null,
      dispatched: [],
    };
  }

  /**
   * Evaluate all layers (1..MAX_LAYERS) and dispatch auto-preview requests ONLY for
   * enabled layers whose drawing or relevant settings changed since last preview.
   */
  tick({ reason = 'interval', forceLayers = false, onlyLayer = null } = {}) {
    if (this._destroyed) {
      return { reason, dispatched: [], skipped: [{ reason: 'destroyed' }], promises: [] };
    }

    this._counters.ticks += 1;

    if (this._conn.isAutoPreviewPaused()) {
      this._counters.skipped_paused += 1;
      return { reason, dispatched: [], skipped: [{ reason: 'auto_preview_paused' }], promises: [] };
    }

    if (this._inputSuggestionHold && reason !== 'manual_trigger') {
      this._heldPendingDispatch = true;
      this._counters.skipped_input_hold += 1;
      return {
        reason,
        dispatched: [],
        skipped: [
          {
            reason: 'input_suggestion_hold',
            holdReason: this._inputSuggestionHoldReason,
          },
        ],
        promises: [],
      };
    }

    if (!this._conn.isGeneratable()) {
      this._counters.skipped_disconnected += 1;
      return { reason, dispatched: [], skipped: [{ reason: 'not_generatable' }], promises: [] };
    }

    const dispatched = [];
    const skipped = [];
    const promises = [];

    for (const layer of this._layerStore.getLayers()) {
      const tracker = this._getOrCreateTracker(layer);

      if (onlyLayer && (onlyLayer !== layer.id || layer.editRevision === 0)) continue;
      if (!layer.autoPreviewEnabled) {
        this._counters.skipped_layer_off += 1;
        skipped.push({ layerId: layer.id, reason: 'layer_auto_preview_off' });
        continue;
      }

      if (
        typeof this._layerStore.isPreviewFrozen === 'function' &&
        this._layerStore.isPreviewFrozen(layer.id)
      ) {
        skipped.push({ layerId: layer.id, reason: 'preview_guard_frozen' });
        continue;
      }

      if (!forceLayers && layer.editRevision === 0) {
        this._counters.skipped_unchanged += 1;
        skipped.push({ layerId: layer.id, reason: 'untouched_layer' });
        continue;
      }

      const fp = this._computeFingerprint(layer);
      const currentKey = makeLayerVersionKey(layer.editRevision, fp);

      if (!forceLayers && tracker.lastCompletedKey === currentKey) {
        this._counters.skipped_unchanged += 1;
        skipped.push({ layerId: layer.id, reason: 'unchanged' });
        continue;
      }

      if (!forceLayers && tracker.lastFailedNonRetryableKey === currentKey) {
        this._counters.skipped_unchanged += 1;
        skipped.push({ layerId: layer.id, reason: 'non_retryable_unchanged' });
        continue;
      }

      // Slow generation (>5s) coalescing: never stack intermediate snapshots!
      if (tracker.inFlight) {
        if (tracker.inFlight.key !== currentKey) {
          tracker.needsLatestDispatch = true;
          this._counters.coalesced_ticks += 1;
          skipped.push({ layerId: layer.id, reason: 'coalesced_in_flight', currentRevision: layer.editRevision });
        } else {
          skipped.push({ layerId: layer.id, reason: 'already_in_flight', currentRevision: layer.editRevision });
        }
        continue;
      }

      const dispatch = this._dispatchLayer(layer, tracker, {
        settingsFingerprint: fp,
        currentKey,
        reason,
      });
      if (dispatch) {
        dispatched.push(dispatch.meta);
        promises.push(dispatch.promise);
      }
    }

    this._emitState();
    return { reason, dispatched, skipped, promises };
  }

  _dispatchLayer(layer, tracker, { settingsFingerprint, currentKey, reason }) {
    const apiInput = this._layerStore.exportLayerApiInput(layer.id);
    const requestId = this._requestIdFactory(`prev-${layer.id}`);
    const sentAtMs = this._nowMs();
    const editAtMs = tracker.lastEditAtMs !== null ? tracker.lastEditAtMs : sentAtMs;
    const settingsVersion = this.settingsVersion;
    const connEpoch = this._conn.getConnectionEpoch();
    const docEpoch = this._getDocumentEpoch();
    const pauseEpoch = this._pauseEpoch;
    const stopEpoch = this._stopEpoch;
    const guardEpoch = tracker.guardEpoch;
    const previewFenceEpoch =
      typeof this._layerStore.getPreviewFenceEpoch === 'function'
        ? this._layerStore.getPreviewFenceEpoch(layer.id)
        : 0;

    const payload = {
      request_id: requestId,
      layer_id: apiInput.layer_id,
      edit_revision: apiInput.edit_revision,
      mode: 'preview',
      image_png_base64: apiInput.image_png_base64,
      global_prompt: apiInput.global_prompt || '',
      negative_prompt: apiInput.negative_prompt || '',
    };

    if (Array.isArray(apiInput.materials) && apiInput.materials.length > 0) {
      payload.materials = apiInput.materials;
    }

    const caps = this._conn.capabilities;
    const refSupported = !caps || !caps.reference_image || caps.reference_image.supported !== false;
    if (apiInput.reference_image && refSupported) {
      payload.reference_image = apiInput.reference_image;
    }

    if (
      this._generationSettings &&
      typeof this._generationSettings.buildRequestSettings === 'function'
    ) {
      const reqSettings = this._generationSettings.buildRequestSettings('preview');
      if (reqSettings) {
        payload.settings = reqSettings;
      }
    }

    let mockHeaders = null;
    if (this._mockOptionsProvider) {
      const extra = this._mockOptionsProvider({
        layer,
        editRevision: apiInput.edit_revision,
        settingsVersion,
        requestId,
        reason,
      });
      if (extra && extra.mock) {
        payload.mock = extra.mock;
      }
      if (extra && extra.mockHeaders) {
        mockHeaders = extra.mockHeaders;
      }
    }

    const inFlightEntry = {
      requestId,
      layerId: layer.id,
      key: currentKey,
      editRevision: apiInput.edit_revision,
      settingsVersion,
      settingsFingerprint,
      connEpoch,
      docEpoch,
      pauseEpoch,
      stopEpoch,
      guardEpoch,
      previewFenceEpoch,
      editAtMs,
      sentAtMs,
    };

    tracker.inFlight = inFlightEntry;
    tracker.needsLatestDispatch = false;
    this._counters.dispatched += 1;

    const promise = this._runLayerRequest(tracker, inFlightEntry, payload, mockHeaders);
    return {
      meta: {
        requestId,
        layerId: layer.id,
        editRevision: apiInput.edit_revision,
        settingsVersion,
        sentAtMs,
      },
      promise,
    };
  }

  _checkFreshness(tracker, entry) {
    if (this._destroyed) return { ok: false, reason: 'destroyed' };
    if (this._conn.isAutoPreviewPaused() || this._pauseEpoch !== entry.pauseEpoch) {
      return { ok: false, reason: 'auto_preview_paused' };
    }
    if (this._conn.getConnectionEpoch() !== entry.connEpoch) {
      return { ok: false, reason: 'stale_connection_epoch' };
    }
    if (this._getDocumentEpoch() !== entry.docEpoch) {
      return { ok: false, reason: 'stale_document_epoch' };
    }
    if (this._stopEpoch !== entry.stopEpoch || tracker.guardEpoch !== entry.guardEpoch) {
      return { ok: false, reason: 'stopped' };
    }
    const layer = this._layerStore.getLayer(entry.layerId);
    if (!layer) {
      return { ok: false, reason: 'layer_deleted' };
    }
    if (!layer.autoPreviewEnabled) {
      return { ok: false, reason: 'layer_auto_preview_off' };
    }
    if (layer.editRevision !== entry.editRevision) {
      return { ok: false, reason: 'stale_revision' };
    }
    if (
      typeof this._layerStore.isPreviewFrozen === 'function' &&
      this._layerStore.isPreviewFrozen(entry.layerId)
    ) {
      return { ok: false, reason: 'preview_guard_frozen' };
    }
    if (
      typeof this._layerStore.getPreviewFenceEpoch === 'function' &&
      Number.isInteger(entry.previewFenceEpoch) &&
      this._layerStore.getPreviewFenceEpoch(entry.layerId) !== entry.previewFenceEpoch
    ) {
      return { ok: false, reason: 'fenced_after_discard' };
    }
    const latestFp = this._computeFingerprint(layer);
    if (latestFp !== entry.settingsFingerprint) {
      return { ok: false, reason: 'stale_settings' };
    }
    return { ok: true, layer };
  }

  _recordMetric(record) {
    this._records.push(record);
    if (this._records.length > this._maxRecords) {
      this._records.splice(0, this._records.length - this._maxRecords);
    }
  }

  async _runLayerRequest(tracker, entry, payload, mockHeaders) {
    const res = await this._conn.submitGeneration(payload, {
      trigger: 'auto_preview',
      mockHeaders,
      applyToPreviewOverlay: false,
    });
    const responseAtMs = this._nowMs();

    const clearInFlightIfSame = () => {
      if (tracker.inFlight && tracker.inFlight.requestId === entry.requestId) {
        tracker.inFlight = null;
      }
    };

    const maybeFollowUpCoalesced = () => {
      if (
        !this._dispatchCoalescedOnSettle ||
        this._destroyed ||
        this._conn.isAutoPreviewPaused() ||
        !this._conn.isGeneratable()
      ) {
        return;
      }
      if (this._inputSuggestionHold) {
        this._heldPendingDispatch = true;
        return;
      }
      // Only trigger coalesced follow-up if the layer still exists, wasn't stopped/deleted, and is dirty.
      const currentTracker = this._layerTrackers.get(entry.layerId);
      if (!currentTracker || currentTracker !== tracker || currentTracker.inFlight) {
        return;
      }
      const layer = this._layerStore.getLayer(entry.layerId);
      if (!layer || !layer.autoPreviewEnabled || layer.editRevision === 0) {
        return;
      }
      const fp = this._computeFingerprint(layer);
      const latestKey = makeLayerVersionKey(layer.editRevision, fp);
      if (
        currentTracker.needsLatestDispatch &&
        latestKey !== currentTracker.lastCompletedKey &&
        latestKey !== currentTracker.lastFailedNonRetryableKey
      ) {
        this._dispatchLayer(layer, currentTracker, {
          settingsFingerprint: fp,
          currentKey: latestKey,
          reason: 'coalesced_followup',
        });
      }
    };

    if (res.status === 'skipped') {
      clearInFlightIfSame();
      this._emitState();
      return { outcome: 'skipped', reason: res.reason, requestId: entry.requestId };
    }

    if (res.status === 'cancelled') {
      clearInFlightIfSame();
      tracker.lastOutcome = 'cancelled';
      this._counters.cancelled += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'cancelled',
        discard_reason: 'cancelled',
        error_kind: null,
        error_code: null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        server_timings: null,
      });
      this._emitState();
      return { outcome: 'cancelled', requestId: entry.requestId };
    }

    if (res.status === 'stale') {
      clearInFlightIfSame();
      tracker.lastOutcome = 'discarded_stale';
      this._counters.discarded_stale += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'discarded_stale',
        discard_reason: 'stale_session_or_document',
        error_kind: null,
        error_code: null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        server_timings: null,
      });
      this._emitState();
      return { outcome: 'discarded_stale', reason: 'stale_session_or_document', requestId: entry.requestId };
    }

    if (res.status === 'error') {
      clearInFlightIfSame();
      tracker.lastOutcome = 'failed';
      this._counters.failed += 1;
      if (res.error && res.error.category === 'generation_error' && res.error.retryable === false) {
        tracker.lastFailedNonRetryableKey = entry.key;
      }
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'failed',
        discard_reason: null,
        error_kind: res.error ? res.error.category : 'unknown',
        error_code: res.error ? res.error.errorCode : null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        server_timings: null,
      });
      maybeFollowUpCoalesced();
      this._emitState();
      return { outcome: 'failed', error: res.error, requestId: entry.requestId };
    }

    // res.status === 'completed'
    // Keep the raw API timing even for test runs, but never count it as GPU work.
    const serverMetrics = {
      server_is_test: res.testServer,
      server_timings: res.data && res.data.timings ? { ...res.data.timings } : null,
    };

    // 1st freshness gate BEFORE async PNG decode
    const preCheck = this._checkFreshness(tracker, entry);
    if (!preCheck.ok) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'discarded_stale';
      this._counters.discarded_stale += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'discarded_stale',
        discard_reason: preCheck.reason,
        error_kind: null,
        error_code: null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        ...serverMetrics,
      });
      maybeFollowUpCoalesced();
      this._emitState();
      return { outcome: 'discarded_stale', reason: preCheck.reason, requestId: entry.requestId };
    }

    // Decode returned RGBA PNG asynchronously without blocking live strokes
    let decodedImage;
    try {
      decodedImage = await this._decodePng(res.data.image_png_base64);
    } catch (decodeErr) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'failed';
      this._counters.failed += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'failed',
        discard_reason: null,
        error_kind: 'generation_error',
        error_code: 'PNG_DECODE_FAILED',
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        ...serverMetrics,
      });
      maybeFollowUpCoalesced();
      this._emitState();
      return { outcome: 'failed', error: decodeErr, requestId: entry.requestId };
    }

    // 2nd freshness gate AFTER async PNG decode (rejects edits/deletes/stops/settings changes during decode!)
    const postCheck = this._checkFreshness(tracker, entry);
    if (!postCheck.ok) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'discarded_stale';
      this._counters.discarded_stale += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'discarded_stale',
        discard_reason: postCheck.reason,
        error_kind: null,
        error_code: null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        ...serverMetrics,
      });
      maybeFollowUpCoalesced();
      this._emitState();
      return { outcome: 'discarded_stale', reason: postCheck.reason, requestId: entry.requestId };
    }

    // Apply display-only preview through CanvasEngine (#5 contract: never touches drawing/committed/history)
    const applyRes = this._engine.applyLayerPreview(
      entry.layerId,
      entry.editRevision,
      decodedImage,
      {
        documentEpoch: entry.docEpoch,
        requestId: entry.requestId,
        settingsFingerprint: entry.settingsFingerprint,
        previewFenceEpoch: entry.previewFenceEpoch,
      }
    );
    const displayedAtMs = this._nowMs();
    clearInFlightIfSame();

    if (!applyRes.accepted) {
      tracker.lastOutcome = 'discarded_stale';
      this._counters.discarded_stale += 1;
      this._recordMetric({
        request_id: entry.requestId,
        layer_id: entry.layerId,
        edit_revision: entry.editRevision,
        settings_version: entry.settingsVersion,
        document_epoch: entry.docEpoch,
        connection_epoch: entry.connEpoch,
        mode: 'preview',
        outcome: 'discarded_stale',
        discard_reason: applyRes.reason || 'rejected',
        error_kind: null,
        error_code: null,
        edit_at_ms: roundMs(entry.editAtMs),
        sent_at_ms: roundMs(entry.sentAtMs),
        response_at_ms: roundMs(responseAtMs),
        displayed_at_ms: null,
        poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
        send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
        decode_render_ms: null,
        send_to_display_ms: null,
        edit_to_display_ms: null,
        ...serverMetrics,
      });
      maybeFollowUpCoalesced();
      this._emitState();
      return { outcome: 'discarded_stale', reason: applyRes.reason, requestId: entry.requestId };
    }

    tracker.lastCompletedKey = entry.key;
    tracker.lastOutcome = 'applied';
    this._counters.applied += 1;

    const metric = {
      request_id: entry.requestId,
      layer_id: entry.layerId,
      edit_revision: entry.editRevision,
      settings_version: entry.settingsVersion,
      document_epoch: entry.docEpoch,
      connection_epoch: entry.connEpoch,
      mode: 'preview',
      outcome: 'applied',
      discard_reason: null,
      error_kind: null,
      error_code: null,
      edit_at_ms: roundMs(entry.editAtMs),
      sent_at_ms: roundMs(entry.sentAtMs),
      response_at_ms: roundMs(responseAtMs),
      displayed_at_ms: roundMs(displayedAtMs),
      poll_wait_ms: roundMs(entry.sentAtMs - entry.editAtMs),
      send_to_response_ms: roundMs(responseAtMs - entry.sentAtMs),
      decode_render_ms: roundMs(displayedAtMs - responseAtMs),
      send_to_display_ms: roundMs(displayedAtMs - entry.sentAtMs),
      edit_to_display_ms: roundMs(displayedAtMs - entry.editAtMs),
      ...serverMetrics,
    };
    this._recordMetric(metric);
    maybeFollowUpCoalesced();
    this._emitState();
    return { outcome: 'applied', requestId: entry.requestId, metric };
  }

  /**
   * Structured telemetry snapshot for Issue #16 real-device latency correlation.
   * Strictly keeps 5s interval wait (`edit_to_display_ms`) separate from `send_to_display_ms`
   * and server stage timings (`queue_ms`, `preprocess_ms`, `gpu_ms`, `encode_ms`, `total_ms`).
   */
  getMetricsSnapshot() {
    const applied = this._records.filter((r) => r.outcome === 'applied');
    return {
      interval_ms: this.intervalMs,
      clock_source: 'client:performance.now + server:monotonic (never cross-subtracted)',
      running: this._running,
      paused: this._conn.isAutoPreviewPaused(),
      input_suggestion_hold: this._inputSuggestionHold,
      settings_version: this.settingsVersion,
      in_flight_layers: Array.from(this._layerTrackers.values())
        .filter((t) => Boolean(t.inFlight))
        .map((t) => ({
          layer_id: t.layerId,
          request_id: t.inFlight.requestId,
          edit_revision: t.inFlight.editRevision,
          settings_version: t.inFlight.settingsVersion,
          needs_latest_dispatch: t.needsLatestDispatch,
        })),
      counters: { ...this._counters },
      summary: {
        applied_count: applied.length,
        send_to_display_ms: summarizeTimingSeries(applied.map((r) => r.send_to_display_ms)),
        edit_to_display_ms: summarizeTimingSeries(applied.map((r) => r.edit_to_display_ms)),
        poll_wait_ms: summarizeTimingSeries(applied.map((r) => r.poll_wait_ms)),
        decode_render_ms: summarizeTimingSeries(applied.map((r) => r.decode_render_ms)),
        server_gpu_ms: summarizeTimingSeries(
          applied.map((r) => (!r.server_is_test && r.server_timings ? r.server_timings.gpu_ms : NaN))
        ),
        server_total_ms: summarizeTimingSeries(
          applied.map((r) => (r.server_timings ? r.server_timings.total_ms : NaN))
        ),
      },
      records: this._records.map((r) => ({
        ...r,
        server_timings: r.server_timings ? { ...r.server_timings } : null,
      })),
    };
  }

  /**
   * Format a concise Markdown table for pasting directly into Issue #16 measurement logs.
   */
  formatMetricsMarkdown() {
    const snap = this.getMetricsSnapshot();
    const fmt = (v) => (Number.isFinite(v) ? `${v.toFixed(1)}` : '-');
    const lines = [
      '### Auto-Preview Timing Log (Issue #12 / #16)',
      '',
      `- Interval: ${snap.interval_ms} ms (wait time is included in \`edit_to_display_ms\` and separated from \`send_to_display_ms\`)`,
      `- Counts: dispatched ${snap.counters.dispatched} / applied ${snap.counters.applied} / stale discarded ${snap.counters.discarded_stale} / cancelled ${snap.counters.cancelled} / failed ${snap.counters.failed} / coalesced ${snap.counters.coalesced_ticks}`,
      `- Send -> Display (ms): median ${fmt(snap.summary.send_to_display_ms.median)} / p95 ${fmt(snap.summary.send_to_display_ms.p95)}`,
      `- Edit -> Display (ms): median ${fmt(snap.summary.edit_to_display_ms.median)} / p95 ${fmt(snap.summary.edit_to_display_ms.p95)}`,
      `- Server GPU (ms): median ${fmt(snap.summary.server_gpu_ms.median)} / p95 ${fmt(snap.summary.server_gpu_ms.p95)}`,
      '',
      '| request_id | layer_id | edit_revision | settings_ver | edit→display (ms) | send→display (ms) | server gpu (ms) | outcome |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |',
    ];

    for (const r of snap.records) {
      const gpuMs = r.server_is_test ? 'test (simulated)' : fmt(r.server_timings?.gpu_ms);
      const outLabel = r.discard_reason ? `${r.outcome} (${r.discard_reason})` : r.outcome;
      lines.push(
        `| \`${r.request_id}\` | \`${r.layer_id}\` | ${r.edit_revision} | ${r.settings_version} | ${fmt(r.edit_to_display_ms)} | ${fmt(r.send_to_display_ms)} | ${gpuMs} | ${outLabel} |`
      );
    }

    return lines.join('\n');
  }

  resetMetrics() {
    for (const key of Object.keys(this._counters)) {
      this._counters[key] = 0;
    }
    this._records = [];
    this._emitState();
  }

  getState() {
    const inFlightCount = Array.from(this._layerTrackers.values()).filter((t) => Boolean(t.inFlight)).length;
    return {
      running: this._running,
      intervalMs: this.intervalMs,
      paused: this._conn.isAutoPreviewPaused(),
      inputSuggestionHold: this._inputSuggestionHold,
      inputSuggestionHoldReason: this._inputSuggestionHoldReason,
      generatable: this._conn.isGeneratable(),
      settingsVersion: this.settingsVersion,
      inFlightCount,
      counters: { ...this._counters },
      summary: this.getMetricsSnapshot().summary,
      recentRecords: this._records.slice(-8),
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
    this._inputSuggestionHold = false;
    this._inputSuggestionHoldReason = null;
    this._heldPendingDispatch = false;
    this.stop();
    for (const unsub of this._unsubs) {
      unsub();
    }
    this._unsubs = [];
    this._layerTrackers.clear();
    this._listeners.clear();
  }
}
