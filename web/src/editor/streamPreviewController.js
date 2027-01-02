/**
 * Low-Latency Continuous Preview & StreamDiffusion Client Controller (Issue #108).
 *
 * Implements the three Issue #108 comparison modes over AssetInk's LayerStore,
 * ConnectionManager, GenerationSettingsStore, ManualFinishController, and
 * ProjectSessionCoordinator (#93) with zero external dependencies:
 *
 * - Mode A (`"poll_5s"`):
 *     5-second interval polling baseline matching `AutoPreviewScheduler`.
 * - Mode B (`"low_latency_sdxl"`):
 *     Continuous latest-frame dispatch during active strokes whenever transport
 *     is idle (eliminating the multi-second poll wait), zero stale queue buildup
 *     (single latest pending slot; intermediate revisions are dropped cleanly),
 *     and immediate `pen_up_final` high-detail preview dispatch on pointerup so
 *     the final stroke is never missed and never overwritten by a slower
 *     in-flight during-stroke response.
 * - Mode C (`"stream_diffusion"`):
 *     Same continuous input cadence and `pen_up_final` high-detail handoff as B,
 *     tagging during-stroke frames (`phase: "stroke_stream"`,
 *     `stream_mode: "stream_diffusion"`) when `/capabilities` and active
 *     conditioning are compatible, and automatically falling back to Mode B
 *     when StreamDiffusion is unsupported or incompatible conditioning
 *     (e.g. multi-material or reference image) is active.
 *
 * Invariants:
 * - Similarity-based frame skipping is DISABLED by default
 *   (`similaritySkipEnabled: false`); unchanged inputs are filtered strictly by
 *   `(editRevision, settingsFingerprint)` / `settingsVersion`.
 * - Zero silent drops of thin final strokes or eraser strokes (`pen_up_final`
 *   always supersedes intermediate frames and retries once if cancelled by a
 *   mid-stroke transport race).
 * - Strict `projectSwitchEpoch` + `projectId` + `documentEpoch` +
 *   `connectionEpoch` + `generationEpoch` + `layerSwitchEpoch` + `layerId` +
 *   `editRevision` + `settingsVersion` freshness gates (checked BOTH before and
 *   after async PNG decode) so `#93` project switches, layer switches, Stop,
 *   Disconnect, or Manual Finish produce 0 cross-layer/cross-project leaks and
 *   never continue running inference once the user stops drawing.
 * - Monotonic client clock (`performance.now()`) telemetry never cross-subtracted
 *   against server clocks.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { generateRequestId } from '../api/client.js';
import {
  DEFAULT_INTERVAL_MS,
  computeLayerSettingsFingerprint,
  computePercentile,
  summarizeTimingSeries,
} from './autoPreviewScheduler.js';

export {
  computeLayerSettingsFingerprint,
  computePercentile,
  summarizeTimingSeries,
};

export const STREAM_PREVIEW_MODES = Object.freeze({
  POLL_5S: 'poll_5s',
  LOW_LATENCY_SDXL: 'low_latency_sdxl',
  STREAM_DIFFUSION: 'stream_diffusion',
});

export const STREAM_CONDITION_ALIASES = Object.freeze({
  A: STREAM_PREVIEW_MODES.POLL_5S,
  B: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
  C: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
  poll_5s: STREAM_PREVIEW_MODES.POLL_5S,
  low_latency_sdxl: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
  stream_diffusion: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
});

export const STREAM_PHASES = Object.freeze({
  POLL_5S: 'poll_5s',
  STROKE_STREAM: 'stroke_stream',
  PEN_UP_FINAL: 'pen_up_final',
  SETTINGS_UPDATE: 'settings_update',
});

export const DEFAULT_POLL_INTERVAL_MS = DEFAULT_INTERVAL_MS;
export const DEFAULT_MAX_METRIC_RECORDS = 500;
export const DEFAULT_SIMILARITY_SKIP_THRESHOLD = 0.9995;

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function roundMs(value) {
  if (!Number.isFinite(value)) return null;
  return Math.round(value * 1000) / 1000;
}

function makeLayerVersionKey(editRevision, settingsFingerprint) {
  return `${editRevision}|${settingsFingerprint}`;
}

/**
 * Normalize mode identifiers (`"A"`, `"B"`, `"C"`, `"poll_5s"`,
 * `"low_latency_sdxl"`, `"stream_diffusion"`) into canonical mode strings.
 */
export function normalizePreviewMode(mode) {
  if (typeof mode !== 'string') {
    throw new TypeError(`Invalid preview mode: ${String(mode)}`);
  }
  const trimmed = mode.trim();
  const normalized =
    STREAM_CONDITION_ALIASES[trimmed] ||
    STREAM_CONDITION_ALIASES[trimmed.toUpperCase()] ||
    STREAM_CONDITION_ALIASES[trimmed.toLowerCase()] ||
    null;
  if (!normalized) {
    throw new TypeError(
      `Unsupported preview mode '${mode}'. Expected poll_5s (A), low_latency_sdxl (B), or stream_diffusion (C).`
    );
  }
  return normalized;
}

/**
 * Evaluate whether Condition C (`stream_diffusion`) can execute for the given
 * server `/capabilities` document and active layer conditioning, or whether
 * it must fall back cleanly to Condition B (`low_latency_sdxl`).
 */
export function evaluateStreamDiffusionCompatibility(capabilities, conditioning = {}) {
  const caps = capabilities && typeof capabilities === 'object' ? capabilities : null;
  const sdCap =
    caps && caps.stream_diffusion && typeof caps.stream_diffusion === 'object'
      ? caps.stream_diffusion
      : null;
  const streamPreviewCap =
    caps && caps.stream_preview && typeof caps.stream_preview === 'object'
      ? caps.stream_preview
      : null;
  const modeStreamCap =
    caps &&
    caps.modes &&
    typeof caps.modes === 'object' &&
    caps.modes.stream_preview &&
    typeof caps.modes.stream_preview === 'object'
      ? caps.modes.stream_preview
      : null;

  const featureSupported = Boolean(
    (sdCap && sdCap.supported === true) ||
      (streamPreviewCap && streamPreviewCap.supported === true) ||
      (caps && caps.features && caps.features.stream_diffusion === true) ||
      (modeStreamCap && modeStreamCap.supported === true)
  );

  if (!featureSupported) {
    return {
      supported: false,
      effectiveMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      fallbackMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      fallbackReason: 'capability_unsupported',
      reasons: ['capability_unsupported'],
      acceptsStreamTags: false,
    };
  }

  const capObj = sdCap || streamPreviewCap || modeStreamCap || {};
  const reasons = [];

  const materialCount = Number.isFinite(Number(conditioning.materialCount))
    ? Number(conditioning.materialCount)
    : 0;
  const supportsMultiMaterial = Boolean(capObj.supports_multi_material === true);
  if (materialCount > 1 && !supportsMultiMaterial) {
    reasons.push('multi_material_unsupported');
  }

  const supportsReferenceImage = Boolean(capObj.supports_reference_image === true);
  if (conditioning.hasReferenceImage && !supportsReferenceImage) {
    reasons.push('reference_image_unsupported');
  }

  if (capObj.supports_negative_prompt === false && conditioning.hasNegativePrompt) {
    reasons.push('negative_prompt_unsupported');
  }

  const supportsRegionMask = Boolean(capObj.supports_region_mask === true);
  if (conditioning.hasRegionMask && !supportsRegionMask) {
    reasons.push('region_mask_unsupported');
  }

  if (reasons.length > 0) {
    return {
      supported: false,
      effectiveMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      fallbackMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      fallbackReason: reasons[0],
      reasons,
      acceptsStreamTags: false,
    };
  }

  const acceptsStreamTags = capObj.accepts_stream_tags !== false;
  return {
    supported: true,
    effectiveMode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    fallbackMode: null,
    fallbackReason: null,
    reasons: [],
    acceptsStreamTags,
  };
}

export class StreamPreviewController {
  constructor({
    engine,
    layerStore = null,
    paletteStore = null,
    connectionManager,
    generationSettings = null,
    projectSessionCoordinator = null,
    manualFinishController = null,
    getProjectContext = null,
    mode = STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
    minStreamIntervalMs = 0,
    similaritySkipEnabled = false,
    similaritySkipThreshold = DEFAULT_SIMILARITY_SKIP_THRESHOLD,
    cancelInFlightOnPenUp = true,
    cancelOnLayerSwitch = true,
    allowProgressiveDuringStroke = true,
    dispatchDiscreteEditsAsFinal = true,
    serializeSingleGpu = true,
    bindEngineStrokeEvents = true,
    nowMs = defaultNowMs,
    scheduleInterval = (fn, ms) => setInterval(fn, ms),
    clearIntervalFn = (id) => clearInterval(id),
    scheduleTimeout = (fn, ms) => setTimeout(fn, ms),
    clearTimeoutFn = (id) => clearTimeout(id),
    decodePng = decodePngBase64,
    requestIdFactory = generateRequestId,
    streamSettingsProvider = null,
    mockOptionsProvider = null,
    onApplyPreview = null,
    autoStart = true,
    maxRecords = DEFAULT_MAX_METRIC_RECORDS,
  }) {
    if (!engine || !connectionManager) {
      throw new Error('StreamPreviewController requires engine and connectionManager.');
    }

    this._engine = engine;
    this._layerStore = layerStore || engine.layerStore;
    this._paletteStore =
      paletteStore || engine.paletteStore || this._layerStore.paletteStore || null;
    this._conn = connectionManager;
    this._generationSettings =
      generationSettings ||
      (typeof connectionManager.getGenerationSettings === 'function'
        ? connectionManager.getGenerationSettings()
        : null);
    this._projectCoordinator = projectSessionCoordinator || null;
    this._manualFinish = manualFinishController || null;
    this._getProjectContextFn = typeof getProjectContext === 'function' ? getProjectContext : null;

    this._mode = normalizePreviewMode(mode);
    this.pollIntervalMs = Math.max(10, Number(pollIntervalMs) || DEFAULT_POLL_INTERVAL_MS);
    this.minStreamIntervalMs = Math.max(0, Number(minStreamIntervalMs) || 0);
    this.similaritySkipEnabled = Boolean(similaritySkipEnabled);
    this.similaritySkipThreshold = Number.isFinite(Number(similaritySkipThreshold))
      ? Number(similaritySkipThreshold)
      : DEFAULT_SIMILARITY_SKIP_THRESHOLD;
    this._cancelInFlightOnPenUp = Boolean(cancelInFlightOnPenUp);
    this._cancelOnLayerSwitch = Boolean(cancelOnLayerSwitch);
    this._allowProgressiveDuringStroke = Boolean(allowProgressiveDuringStroke);
    this._dispatchDiscreteEditsAsFinal = Boolean(dispatchDiscreteEditsAsFinal);
    this._serializeSingleGpu = Boolean(serializeSingleGpu);
    this._bindEngineStrokeEvents = Boolean(bindEngineStrokeEvents);

    this._nowMs = nowMs;
    this._scheduleInterval = scheduleInterval;
    this._clearInterval = clearIntervalFn;
    this._scheduleTimeout = scheduleTimeout;
    this._clearTimeout = clearTimeoutFn;
    this._decodePng = decodePng;
    this._requestIdFactory = requestIdFactory;
    this._streamSettingsProvider =
      typeof streamSettingsProvider === 'function' ? streamSettingsProvider : null;
    this._mockOptionsProvider =
      typeof mockOptionsProvider === 'function' ? mockOptionsProvider : null;
    this._onApplyPreview = typeof onApplyPreview === 'function' ? onApplyPreview : null;
    this._maxRecords = Math.max(10, Number(maxRecords) || DEFAULT_MAX_METRIC_RECORDS);

    this._pollTimerId = null;
    this._throttleTimerId = null;
    this._running = false;
    this._destroyed = false;

    // Strict isolation epochs
    this.settingsVersion = 0;
    this._pauseEpoch = 0;
    this._stopEpoch = 0;
    this._generationEpoch = 0;
    this._layerSwitchEpoch = 0;
    this._supersedingInFlightCount = 0;
    this._localProjectSwitchEpoch = this._projectCoordinator
      ? this._projectCoordinator.projectSwitchEpoch
      : 0;
    this._localProjectId = this._projectCoordinator
      ? this._projectCoordinator.activeProjectId
      : null;
    this._manualFinishActive = Boolean(
      this._manualFinish && Boolean(this._manualFinish.activeRequest)
    );
    this._suppressNextRevisionAutoDispatch = false;
    this._lastDispatchedAtMs = -Infinity;

    this._layerTrackers = new Map();
    this._internalCancelIds = new Set();
    this._activePromises = new Set();
    this._listeners = new Map();
    this._unsubs = [];

    // Telemetry state
    this._sessionFirstEditAtMs = null;
    this._sessionLastDisplayAtMs = null;
    this._duringStrokeFirstAtMs = null;
    this._duringStrokeLastDisplayAtMs = null;
    this._droppedFinalCount = 0;
    this._counters = this._createZeroCounters();
    this._records = [];

    this._initExistingLayerTrackers();
    this._bindSubscriptions();

    if (autoStart) {
      this.start();
    }
  }

  _createZeroCounters() {
    return {
      ticks: 0,
      stroke_move_events: 0,
      dispatched: 0,
      applied: 0,
      applied_during_stroke: 0,
      applied_pen_up_final: 0,
      dropped_frames: 0,
      stale_rejected_frames: 0,
      cancelled_frames: 0,
      failed_frames: 0,
      pen_up_final_retries: 0,
      fallback_to_b: 0,
      blocked_cross_layer_or_project_leaks: 0,
      cross_layer_or_project_leak_count: 0,
      skipped_unchanged: 0,
      skipped_paused: 0,
      skipped_disconnected: 0,
      skipped_layer_off: 0,
      skipped_manual_finish: 0,
      skipped_menu_view: 0,
      skipped_similarity: 0,
    };
  }

  get mode() {
    return this._mode;
  }

  isSimilaritySkipEnabled() {
    return this.similaritySkipEnabled;
  }

  isRunning() {
    return this._running;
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

  _getProjectContext() {
    if (this._getProjectContextFn) {
      const ctx = this._getProjectContextFn() || {};
      return {
        projectId: ctx.projectId ?? this._localProjectId,
        projectSwitchEpoch: Number.isInteger(ctx.projectSwitchEpoch)
          ? ctx.projectSwitchEpoch
          : this._localProjectSwitchEpoch,
        view: ctx.view || 'editor',
      };
    }
    if (this._projectCoordinator) {
      return {
        projectId: this._projectCoordinator.activeProjectId ?? null,
        projectSwitchEpoch: Number.isInteger(this._projectCoordinator.projectSwitchEpoch)
          ? this._projectCoordinator.projectSwitchEpoch
          : 0,
        view: this._projectCoordinator.view || 'editor',
      };
    }
    return {
      projectId: this._localProjectId,
      projectSwitchEpoch: this._localProjectSwitchEpoch,
      view: 'editor',
    };
  }

  _computeFingerprint(layer) {
    return computeLayerSettingsFingerprint(layer, this._paletteStore, this._generationSettings);
  }

  _extractLayerConditioning(layer) {
    const ps = this._paletteStore;
    let materialCount = 0;

    const semanticMask =
      layer &&
      this._engine &&
      typeof this._engine.getLiveLayerSemanticMask === 'function'
        ? this._engine.getLiveLayerSemanticMask(layer.id)
        : layer
          ? layer.semanticMask
          : null;

    if (
      ps &&
      semanticMask &&
      typeof semanticMask.getPresentMaskIndices === 'function'
    ) {
      const present = semanticMask.getPresentMaskIndices();
      if (present.size > 0) {
        const presentMats = ps.getMaterials().filter((m) => present.has(m.maskIndex));
        materialCount = presentMats.length;
      }
    }

    const hasReferenceImage = Boolean(
      ps && ps.referenceImage && typeof ps.referenceImage.image_png_base64 === 'string' && ps.referenceImage.image_png_base64.length > 0
    );
    const hasNegativePrompt = Boolean(
      ps && typeof ps.negativePrompt === 'string' && ps.negativePrompt.trim().length > 0
    );

    return {
      materialCount,
      hasReferenceImage,
      hasPerMaterialReference: false,
      hasNegativePrompt,
      hasRegionMask: false,
    };
  }

  /**
   * Inspect active compatibility for Mode C (`stream_diffusion`) vs Mode B/A.
   */
  getCompatibility(layer = null) {
    const targetLayer = layer || this._layerStore.getActiveLayer();
    if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
      return {
        requestedMode: STREAM_PREVIEW_MODES.POLL_5S,
        effectiveMode: STREAM_PREVIEW_MODES.POLL_5S,
        compatible: true,
        fallbackReason: null,
        reasons: [],
        acceptsStreamTags: false,
      };
    }
    if (this._mode === STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL) {
      return {
        requestedMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
        effectiveMode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
        compatible: true,
        fallbackReason: null,
        reasons: [],
        acceptsStreamTags: false,
      };
    }
    const conditioning = this._extractLayerConditioning(targetLayer);
    const evalRes = evaluateStreamDiffusionCompatibility(this._conn.capabilities, conditioning);
    return {
      requestedMode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
      effectiveMode: evalRes.effectiveMode,
      compatible: evalRes.supported,
      fallbackReason: evalRes.fallbackReason,
      reasons: evalRes.reasons,
      acceptsStreamTags: evalRes.acceptsStreamTags,
      conditioning,
    };
  }

  getEffectiveMode(layer = null) {
    return this.getCompatibility(layer).effectiveMode;
  }

  _createTracker(layerId, overrides = {}) {
    return {
      layerId,
      isStrokeActive: false,
      activeStrokeId: null,
      activeStrokeTool: 'brush',
      activeStrokeBaseRevision: null,
      liveMoveSeq: 0,
      lastDisplayedLiveStrokeId: null,
      lastDisplayedLiveSeq: 0,
      lastSentWireRevision: 0,
      lastEditAtMs: null,
      lastEditRevision: 0,
      lastEditTool: 'brush',
      lastSettingsFingerprint: '',
      lastCompletedKey: null,
      lastFailedNonRetryableKey: null,
      lastDisplayedRevision: -1,
      lastDisplayedPhase: null,
      lastAppliedFinalRevision: -1,
      expectedFinalRevision: null,
      pendingPenUpAtMs: null,
      unsentRevision: null,
      pendingDispatch: null,
      needsLatestDispatch: false,
      inFlight: null,
      guardEpoch: 0,
      streamEpoch: 0,
      lastOutcome: null,
      ...overrides,
    };
  }

  _initExistingLayerTrackers() {
    const now = this._nowMs();
    for (const layer of this._layerStore.getLayers()) {
      const fp = this._computeFingerprint(layer);
      this._layerTrackers.set(
        layer.id,
        this._createTracker(layer.id, {
          lastEditAtMs: layer.editRevision > 0 ? now : null,
          lastEditRevision: layer.editRevision,
          lastSettingsFingerprint: fp,
        })
      );
    }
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

  _hasAnyInFlight() {
    for (const tracker of this._layerTrackers.values()) {
      if (tracker.inFlight) return true;
    }
    return false;
  }

  _trackInternalCancel(requestId) {
    if (!requestId) return;
    this._internalCancelIds.add(requestId);
    if (this._internalCancelIds.size > 512) {
      const oldest = this._internalCancelIds.values().next().value;
      this._internalCancelIds.delete(oldest);
    }
  }

  _cancelTrackerInFlight(tracker, { internal = true } = {}) {
    if (!tracker || !tracker.inFlight) return null;
    const prev = tracker.inFlight;
    tracker.inFlight = null;
    if (internal) {
      this._trackInternalCancel(prev.requestId);
    }
    if (typeof this._conn.stopGeneration === 'function') {
      this._conn.stopGeneration(prev.requestId).catch(() => {});
    }
    return prev;
  }

  _resetTrackerLiveStroke(tracker) {
    if (!tracker) return;
    tracker.isStrokeActive = false;
    tracker.activeStrokeId = null;
    tracker.activeStrokeBaseRevision = null;
    tracker.liveMoveSeq = 0;
    tracker.lastDisplayedLiveStrokeId = null;
    tracker.lastDisplayedLiveSeq = 0;
  }

  _cancelAllInFlight({ internal = true, bumpGuard = true, clearExpectedFinal = true } = {}) {
    const cancelled = [];
    for (const tracker of this._layerTrackers.values()) {
      if (bumpGuard) {
        tracker.guardEpoch += 1;
      }
      tracker.streamEpoch += 1;
      this._resetTrackerLiveStroke(tracker);
      tracker.pendingDispatch = null;
      tracker.needsLatestDispatch = false;
      tracker.unsentRevision = null;
      if (clearExpectedFinal) {
        tracker.expectedFinalRevision = null;
        tracker.pendingPenUpAtMs = null;
      }
      const prev = this._cancelTrackerInFlight(tracker, { internal });
      if (prev) {
        cancelled.push(prev);
      }
    }
    this._clearThrottleTimer();
    return cancelled;
  }

  /**
   * Mark every currently loaded layer as clean/up-to-date so project switches
   * and document loads never auto-trigger inference.
   */
  markLoadedClean() {
    const validIds = new Set();
    for (const layer of this._layerStore.getLayers()) {
      validIds.add(layer.id);
      const fp = this._computeFingerprint(layer);
      const tracker = this._getOrCreateTracker(layer);
      tracker.guardEpoch += 1;
      tracker.streamEpoch += 1;
      this._resetTrackerLiveStroke(tracker);
      tracker.lastSentWireRevision = layer.editRevision;
      tracker.inFlight = null;
      tracker.pendingDispatch = null;
      tracker.needsLatestDispatch = false;
      tracker.unsentRevision = null;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      tracker.lastEditAtMs = null;
      tracker.lastEditRevision = layer.editRevision;
      tracker.lastSettingsFingerprint = fp;
      tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
      tracker.lastFailedNonRetryableKey = null;
      tracker.lastDisplayedRevision = -1;
      tracker.lastDisplayedPhase = null;
      tracker.lastAppliedFinalRevision = -1;
      tracker.lastOutcome = null;
    }
    for (const existingId of Array.from(this._layerTrackers.keys())) {
      if (!validIds.has(existingId)) {
        this._layerTrackers.delete(existingId);
      }
    }
    this._clearThrottleTimer();
    this._emitState();
  }

  /**
   * Fence a single layer after explicit preview discard or commit so any in-flight
   * streaming preview for that layer is cancelled and cannot resurrect on the same revision.
   */
  fenceLayerAfterDiscard(layerId) {
    if (this._destroyed || !layerId) return;
    const tracker = this._layerTrackers.get(layerId);
    const layer = this._layerStore.getLayer(layerId);
    if (tracker) {
      tracker.guardEpoch += 1;
      tracker.streamEpoch += 1;
      tracker.pendingDispatch = null;
      tracker.needsLatestDispatch = false;
      tracker.unsentRevision = null;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._cancelTrackerInFlight(tracker, { internal: true });
      if (layer) {
        const fp = this._computeFingerprint(layer);
        tracker.lastSettingsFingerprint = fp;
        tracker.lastEditRevision = layer.editRevision;
        tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
      }
    }
    this._emitState();
  }

  /**
   * Explicitly notify the controller of a `#93` project switch when operating
   * without a wired `ProjectSessionCoordinator`.
   */
  notifyProjectSwitch({ projectId = null, projectSwitchEpoch = null } = {}) {
    if (this._destroyed) return;
    this._localProjectSwitchEpoch = Number.isInteger(projectSwitchEpoch)
      ? projectSwitchEpoch
      : this._localProjectSwitchEpoch + 1;
    this._localProjectId = projectId;
    this._generationEpoch += 1;
    this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
    this.markLoadedClean();
  }

  /**
   * Explicitly notify that manual finish generation has started or ended.
   */
  notifyManualFinishStart(layerId = null) {
    if (this._destroyed) return;
    this._manualFinishActive = true;
    this._generationEpoch += 1;
    if (layerId) {
      const tracker = this._layerTrackers.get(layerId);
      if (tracker) {
        tracker.guardEpoch += 1;
        tracker.streamEpoch += 1;
        this._resetTrackerLiveStroke(tracker);
        tracker.pendingDispatch = null;
        tracker.needsLatestDispatch = false;
        tracker.unsentRevision = null;
        tracker.expectedFinalRevision = null;
        tracker.pendingPenUpAtMs = null;
        this._cancelTrackerInFlight(tracker, { internal: true });
      }
    } else {
      this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
    }
    this._emitState();
  }

  notifyManualFinishEnd() {
    if (this._destroyed) return;
    if (!this._manualFinishActive) return;
    this._manualFinishActive = false;
    this._emitState();
  }

  _bindSubscriptions() {
    if (typeof this._layerStore.subscribe === 'function') {
      this._unsubs.push(
        this._layerStore.subscribe((event) => {
          if (!event || this._destroyed) return;
          const { type, detail } = event;

          if (type === 'document:reset') {
            this._handleDocumentReset();
            return;
          }

          if (type === 'layer:active' && detail && detail.layerId) {
            this._handleLayerSwitch(detail.prevActiveLayerId, detail.layerId);
            return;
          }

          if (type === 'layer:revision' && detail && detail.layerId) {
            // The following layer:commit event marks this revision clean. Never queue it as an edit.
            if (detail.generationCommit) return;
            const layer = this._layerStore.getLayer(detail.layerId);
            if (!layer) return;
            const tracker = this._getOrCreateTracker(layer);
            const now = this._nowMs();
            const phase = tracker.isStrokeActive
              ? STREAM_PHASES.STROKE_STREAM
              : this._dispatchDiscreteEditsAsFinal
                ? STREAM_PHASES.PEN_UP_FINAL
                : STREAM_PHASES.STROKE_STREAM;

            if (
              this._suppressNextRevisionAutoDispatch ||
              (this._engine && this._engine._isCommittingStroke)
            ) {
              this._recordLayerEditMetadata(layer, tracker, {
                editRevision: layer.editRevision,
                tool: tracker.activeStrokeTool || 'brush',
                atMs: now,
              });
              return;
            }

            if (phase === STREAM_PHASES.PEN_UP_FINAL && this._mode !== STREAM_PREVIEW_MODES.POLL_5S) {
              this._recordLayerEditMetadata(layer, tracker, {
                editRevision: layer.editRevision,
                tool: tracker.lastEditTool || 'brush',
                atMs: now,
              });
              tracker.expectedFinalRevision = layer.editRevision;
              tracker.pendingPenUpAtMs = now;
              tracker.streamEpoch += 1;
              this._dispatchPenUpFinalNow(layer, tracker, {
                penUpAtMs: now,
                tool: tracker.lastEditTool || 'brush',
                reason: 'discrete_edit_final',
              });
            } else {
              this._handleLayerEdit(layer, tracker, {
                editRevision: layer.editRevision,
                phase,
                tool: tracker.activeStrokeTool || 'brush',
                atMs: now,
                reason: 'layer_revision',
              });
            }
            return;
          }

          if (type === 'layers:change' && detail) {
            if (detail.action === 'restore_project') {
              this.markLoadedClean();
            } else if (detail.action === 'add' || detail.action === 'restore') {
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
          if (event.type === 'palette:restore') {
            this.markLoadedClean();
            return;
          }
          const relevant = new Set([
            'global:prompt',
            'global:negative',
            'global:reference',
            'material:update',
            'material:delete',
          ]);
          if (!relevant.has(event.type)) return;
          this._handleSettingsChanged('palette_update');
        })
      );
    }

    if (this._generationSettings && typeof this._generationSettings.subscribe === 'function') {
      this._unsubs.push(
        this._generationSettings.subscribe((_state, event) => {
          if (this._destroyed) return;
          if (event && event.type === 'settings:restore') {
            this.markLoadedClean();
            return;
          }
          const settingChanged =
            !event ||
            event.strengthChanged !== false ||
            event.interiorAlphaChanged === true ||
            event.cropDetailChanged === true ||
            event.synthesisModeChanged === true;
          if (!settingChanged) return;
          this._handleSettingsChanged('generation_settings');
        })
      );
    }

    if (typeof this._engine.on === 'function') {
      if (this._bindEngineStrokeEvents) {
        this._unsubs.push(
          this._engine.on('stroke:start', (ev = {}) => {
            if (this._destroyed || !this._running) return;
            this.notifyStrokeStart({
              layerId: ev.layerId || null,
              strokeId: ev.strokeId ?? null,
              tool: ev.tool || 'brush',
              pointerType: ev.pointerType || null,
            });
          })
        );

        this._unsubs.push(
          this._engine.on('stroke:move', (ev = {}) => {
            if (this._destroyed || !this._running) return;
            this.notifyStrokeMove({
              layerId: ev.layerId || null,
              editRevision: Number.isInteger(ev.revision) ? ev.revision : null,
              strokeId: ev.strokeId ?? null,
              tool: ev.tool || null,
              pointerType: ev.pointerType || null,
              strokeActive: ev.strokeActive !== false,
              pointCount: Number.isInteger(ev.pointCount) ? ev.pointCount : null,
              moveSeq: Number.isInteger(ev.moveSeq) ? ev.moveSeq : null,
            });
          })
        );

        this._unsubs.push(
          this._engine.on('stroke:commit', (ev = {}) => {
            if (this._destroyed || !this._running) return;
            this.notifyStrokeEnd({
              layerId: ev.layerId || null,
              editRevision: Number.isInteger(ev.editRevision) ? ev.editRevision : null,
              strokeId: ev.strokeId ?? null,
              tool: ev.tool || null,
              pointerType: ev.pointerType || null,
            });
          })
        );

        this._unsubs.push(
          this._engine.on('stroke:cancel', (ev = {}) => {
            if (this._destroyed) return;
            this.notifyStrokeCancel({
              layerId: ev.layerId || null,
              strokeId: ev.strokeId ?? null,
              reason: ev.reason || 'stroke_cancel',
            });
          })
        );
      }

      this._unsubs.push(
        this._engine.on('layer:commit', ({ layerId, editRevision }) => {
          if (this._destroyed || !layerId) return;
          const layer = this._layerStore.getLayer(layerId);
          if (!layer) return;
          const tracker = this._getOrCreateTracker(layer);
          this._generationEpoch += 1;
          tracker.guardEpoch += 1;
          tracker.streamEpoch += 1;
          this._resetTrackerLiveStroke(tracker);
          tracker.pendingDispatch = null;
          tracker.needsLatestDispatch = false;
          tracker.unsentRevision = null;
          tracker.expectedFinalRevision = null;
          tracker.pendingPenUpAtMs = null;
          this._cancelTrackerInFlight(tracker, { internal: true });

          const fp = this._computeFingerprint(layer);
          tracker.lastSettingsFingerprint = fp;
          tracker.lastEditRevision = Number.isInteger(editRevision)
            ? editRevision
            : layer.editRevision;
          tracker.lastCompletedKey = makeLayerVersionKey(tracker.lastEditRevision, fp);
          tracker.lastFailedNonRetryableKey = null;
          this._emitState();
        })
      );
    }

    if (typeof this._conn.on === 'function') {
      this._unsubs.push(
        this._conn.on(
          'generation:stop_requested',
          ({ requestIds = [], layerIds = [], targetRequestId = null } = {}) => {
            if (this._destroyed) return;
            if (targetRequestId && this._internalCancelIds.has(targetRequestId)) {
              return;
            }
            if (
              requestIds.length > 0 &&
              requestIds.every((id) => this._internalCancelIds.has(id))
            ) {
              return;
            }

            const reqSet = new Set(requestIds);
            const layerSet = new Set(layerIds);
            const stopAll = reqSet.size === 0 && layerSet.size === 0;
            if (stopAll) {
              this._stopEpoch += 1;
              this._generationEpoch += 1;
            }

            for (const tracker of this._layerTrackers.values()) {
              const matched =
                stopAll ||
                (tracker.inFlight && reqSet.has(tracker.inFlight.requestId)) ||
                layerSet.has(tracker.layerId);
              if (matched) {
                tracker.guardEpoch += 1;
                tracker.streamEpoch += 1;
                this._resetTrackerLiveStroke(tracker);
                tracker.pendingDispatch = null;
                tracker.needsLatestDispatch = false;
                tracker.unsentRevision = null;
                tracker.expectedFinalRevision = null;
                tracker.pendingPenUpAtMs = null;
                if (tracker.inFlight && (stopAll || reqSet.has(tracker.inFlight.requestId))) {
                  tracker.inFlight = null;
                }
                const layer = this._layerStore.getLayer(tracker.layerId);
                if (layer) {
                  const fp = this._computeFingerprint(layer);
                  tracker.lastCompletedKey = makeLayerVersionKey(layer.editRevision, fp);
                }
              }
            }
            this._clearThrottleTimer();
            this._emitState();
          }
        )
      );

      this._unsubs.push(
        this._conn.on('autoPreview:change', ({ paused }) => {
          if (this._destroyed) return;
          if (paused) {
            this._pauseEpoch += 1;
            this._generationEpoch += 1;
            this._clearThrottleTimer();
            for (const tracker of this._layerTrackers.values()) {
              tracker.guardEpoch += 1;
              tracker.streamEpoch += 1;
              tracker.inFlight = null;
              tracker.pendingDispatch = null;
              tracker.needsLatestDispatch = false;
              tracker.unsentRevision = null;
              tracker.expectedFinalRevision = null;
              tracker.pendingPenUpAtMs = null;
            }
          }
          this._emitState();
          if (!paused && this._running && this._conn.isGeneratable()) {
            if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
              this.tick({ reason: 'resume' });
            } else {
              this._flushDirtyLayersOnResume();
            }
          }
        })
      );

      this._unsubs.push(
        this._conn.on('disconnect', () => {
          if (this._destroyed) return;
          this._generationEpoch += 1;
          for (const tracker of this._layerTrackers.values()) {
            tracker.guardEpoch += 1;
            tracker.streamEpoch += 1;
            this._resetTrackerLiveStroke(tracker);
            tracker.inFlight = null;
            tracker.pendingDispatch = null;
            tracker.needsLatestDispatch = false;
            tracker.unsentRevision = null;
            tracker.expectedFinalRevision = null;
            tracker.pendingPenUpAtMs = null;
          }
          this._clearThrottleTimer();
          this._emitState();
        })
      );

      this._unsubs.push(
        this._conn.on('connect', () => {
          if (this._destroyed) return;
          for (const tracker of this._layerTrackers.values()) {
            tracker.inFlight = null;
            tracker.lastFailedNonRetryableKey = null;
          }
          this._emitState();
        })
      );
    }

    if (this._projectCoordinator && typeof this._projectCoordinator.on === 'function') {
      this._unsubs.push(
        this._projectCoordinator.on('project:switched', ({ projectId, projectSwitchEpoch } = {}) => {
          if (this._destroyed) return;
          this._localProjectId = projectId ?? this._projectCoordinator.activeProjectId ?? null;
          this._localProjectSwitchEpoch = Number.isInteger(projectSwitchEpoch)
            ? projectSwitchEpoch
            : this._projectCoordinator.projectSwitchEpoch;
          this._generationEpoch += 1;
          this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
          this.markLoadedClean();
        })
      );

      this._unsubs.push(
        this._projectCoordinator.on('view:change', ({ to } = {}) => {
          if (this._destroyed) return;
          if (to === 'menu') {
            this._generationEpoch += 1;
            this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
            this._emitState();
          }
        })
      );
    }

    if (this._manualFinish && typeof this._manualFinish.subscribe === 'function') {
      this._unsubs.push(
        this._manualFinish.subscribe((state) => {
          if (this._destroyed || !state) return;
          if (state.isGenerating && !this._manualFinishActive) {
            this.notifyManualFinishStart(state.activeRequest ? state.activeRequest.layerId : null);
          } else if (!state.isGenerating && this._manualFinishActive) {
            this.notifyManualFinishEnd();
          }
        })
      );
    }
  }

  _handleDocumentReset() {
    this._generationEpoch += 1;
    this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
    this._layerTrackers.clear();
    this._initExistingLayerTrackers();
    this._emitState();
  }

  _handleLayerSwitch(prevLayerId, nextLayerId) {
    if (prevLayerId === nextLayerId) return;
    this._layerSwitchEpoch += 1;
    if (this._cancelOnLayerSwitch) {
      this._generationEpoch += 1;
      const prevTracker = prevLayerId ? this._layerTrackers.get(prevLayerId) : null;
      if (prevTracker) {
        prevTracker.guardEpoch += 1;
        prevTracker.streamEpoch += 1;
        this._resetTrackerLiveStroke(prevTracker);
        prevTracker.pendingDispatch = null;
        prevTracker.needsLatestDispatch = false;
        prevTracker.unsentRevision = null;
        prevTracker.expectedFinalRevision = null;
        prevTracker.pendingPenUpAtMs = null;
        this._cancelTrackerInFlight(prevTracker, { internal: true });
      }
      this._clearThrottleTimer();
    }
    this._emitState();
  }

  _handleLayerDeleted(layerId) {
    const tracker = this._layerTrackers.get(layerId);
    if (tracker) {
      tracker.guardEpoch += 1;
      tracker.streamEpoch += 1;
      this._resetTrackerLiveStroke(tracker);
      tracker.pendingDispatch = null;
      tracker.needsLatestDispatch = false;
      tracker.unsentRevision = null;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._cancelTrackerInFlight(tracker, { internal: true });
      this._layerTrackers.delete(layerId);
    }
    this._emitState();
  }

  _handleSettingsChanged(reason) {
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
          if (this._sessionFirstEditAtMs === null) {
            this._sessionFirstEditAtMs = now;
          }
          if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
            if (this._running && tracker.inFlight) {
              tracker.needsLatestDispatch = true;
            }
          } else if (this._running) {
            tracker.pendingDispatch = {
              phase: tracker.isStrokeActive
                ? STREAM_PHASES.STROKE_STREAM
                : STREAM_PHASES.SETTINGS_UPDATE,
              editAtMs: now,
              penUpAtMs: null,
              tool: tracker.activeStrokeTool || 'settings',
              reason,
              cosineSimilarity: null,
              changedPixelRatio: null,
            };
          }
        }
        anyChanged = true;
      }
    }

    if (anyChanged) {
      if (this._mode !== STREAM_PREVIEW_MODES.POLL_5S) {
        this._tryDispatchPending();
      }
      this._emitState();
    }
  }

  _flushDirtyLayersOnResume() {
    const now = this._nowMs();
    for (const layer of this._layerStore.getLayers()) {
      if (!layer.autoPreviewEnabled || layer.editRevision === 0) continue;
      const tracker = this._getOrCreateTracker(layer);
      const fp = this._computeFingerprint(layer);
      const currentKey = makeLayerVersionKey(layer.editRevision, fp);
      if (
        tracker.lastCompletedKey !== currentKey &&
        tracker.lastFailedNonRetryableKey !== currentKey &&
        !tracker.inFlight
      ) {
        tracker.pendingDispatch = {
          phase: STREAM_PHASES.PEN_UP_FINAL,
          editAtMs: tracker.lastEditAtMs !== null ? tracker.lastEditAtMs : now,
          penUpAtMs: now,
          tool: tracker.lastEditTool || 'brush',
          reason: 'resume',
          cosineSimilarity: null,
          changedPixelRatio: null,
        };
      }
    }
    this._tryDispatchPending();
  }

  _recordLayerEditMetadata(layer, tracker, { editRevision, tool = 'brush', atMs = null }) {
    const now = atMs !== null && Number.isFinite(atMs) ? atMs : this._nowMs();
    const rev = Number.isInteger(editRevision) ? editRevision : layer.editRevision;
    if (this._sessionFirstEditAtMs === null) {
      this._sessionFirstEditAtMs = now;
    }
    if (tracker.isStrokeActive && this._duringStrokeFirstAtMs === null) {
      this._duringStrokeFirstAtMs = now;
    }

    if (tracker.unsentRevision !== null && tracker.unsentRevision < rev) {
      this._counters.dropped_frames += 1;
    }

    if (rev !== tracker.lastEditRevision || tracker.lastEditAtMs === null) {
      tracker.lastEditAtMs = now;
      tracker.lastEditRevision = rev;
      tracker.unsentRevision = rev;
    }
    tracker.lastEditTool = tool || tracker.activeStrokeTool || 'brush';
    tracker.lastSettingsFingerprint = this._computeFingerprint(layer);
    tracker.lastFailedNonRetryableKey = null;
    return now;
  }

  _clearThrottleTimer() {
    if (this._throttleTimerId !== null) {
      this._clearTimeout(this._throttleTimerId);
      this._throttleTimerId = null;
    }
  }

  _startPollTimerIfNeeded() {
    if (this._pollTimerId !== null) return;
    if (!this._running || this._mode !== STREAM_PREVIEW_MODES.POLL_5S) return;
    this._pollTimerId = this._scheduleInterval(() => {
      this.tick({ reason: 'interval' });
    }, this.pollIntervalMs);
  }

  _stopPollTimer() {
    if (this._pollTimerId !== null) {
      this._clearInterval(this._pollTimerId);
      this._pollTimerId = null;
    }
  }

  start() {
    if (this._destroyed || this._running) return false;
    this._running = true;
    this._startPollTimerIfNeeded();
    this._emitState();
    return true;
  }

  stop() {
    if (!this._running) return false;
    this._running = false;
    this._stopPollTimer();
    this._clearThrottleTimer();
    for (const tracker of this._layerTrackers.values()) {
      tracker.pendingDispatch = null;
      tracker.needsLatestDispatch = false;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
    }
    this._emitState();
    return true;
  }

  setMode(nextMode) {
    const normalized = normalizePreviewMode(nextMode);
    if (normalized === this._mode) return this._mode;
    const prevMode = this._mode;
    this._generationEpoch += 1;
    this._cancelAllInFlight({ internal: true, bumpGuard: false, clearExpectedFinal: true });
    this._stopPollTimer();
    this._mode = normalized;
    this._startPollTimerIfNeeded();
    this._emit('mode:change', { from: prevMode, to: normalized });
    this._emitState();
    return this._mode;
  }

  // --- Stroke Lifecycle API (Pointerdown / Pointermove / Pointerup) ---

  /**
   * Signal that the user started an active drawing or erasing stroke (`pointerdown`).
   */
  notifyStrokeStart({
    layerId = null,
    strokeId = null,
    tool = 'brush',
    pointerType = null,
    atMs = null,
  } = {}) {
    if (this._destroyed) return { ok: false, reason: 'destroyed' };
    const layer = this._layerStore.getLayer(layerId || this._layerStore.activeLayerId);
    if (!layer) return { ok: false, reason: 'layer_not_found' };
    const tracker = this._getOrCreateTracker(layer);
    const now = atMs !== null && Number.isFinite(atMs) ? atMs : this._nowMs();
    tracker.isStrokeActive = true;
    tracker.activeStrokeId = strokeId;
    tracker.activeStrokeTool = tool || 'brush';
    tracker.activeStrokeBaseRevision = layer.editRevision;
    tracker.liveMoveSeq = 0;
    tracker.lastDisplayedLiveStrokeId = strokeId;
    tracker.lastDisplayedLiveSeq = 0;
    tracker.expectedFinalRevision = null;
    tracker.pendingPenUpAtMs = null;
    if (this._duringStrokeFirstAtMs === null) {
      this._duringStrokeFirstAtMs = now;
    }
    this._emitState();
    return {
      ok: true,
      layerId: layer.id,
      strokeId,
      tool: tracker.activeStrokeTool,
      pointerType,
      atMs: now,
    };
  }

  /**
   * Signal an incremental stroke update (`pointermove` / mid-stroke snapshot).
   * In Modes B and C, immediately dispatches the latest snapshot if transport is idle,
   * or replaces the single pending latest-frame slot (dropping obsolete queued frames).
   */
  notifyStrokeMove({
    layerId = null,
    editRevision = null,
    strokeId = null,
    tool = null,
    pointerType = null,
    strokeActive = undefined,
    pointCount = null,
    moveSeq = null,
    cosineSimilarity = null,
    changedPixelRatio = null,
    atMs = null,
  } = {}) {
    if (this._destroyed) return { dispatched: false, reason: 'destroyed', promise: null };
    const layer = this._layerStore.getLayer(layerId || this._layerStore.activeLayerId);
    if (!layer) return { dispatched: false, reason: 'layer_not_found', promise: null };
    const tracker = this._getOrCreateTracker(layer);
    this._counters.stroke_move_events += 1;

    const isLiveStroke = Boolean(
      strokeActive === true ||
        Number.isInteger(moveSeq) ||
        (typeof this._engine.hasActiveStroke === 'function' &&
          this._engine.hasActiveStroke(layer.id))
    );

    tracker.isStrokeActive = true;
    if (strokeId !== null) tracker.activeStrokeId = strokeId;
    if (tool) tracker.activeStrokeTool = tool;

    let resolvedLiveMoveSeq = null;
    if (isLiveStroke) {
      if (tracker.activeStrokeBaseRevision === null) {
        tracker.activeStrokeBaseRevision = layer.editRevision;
      }
      const nextSeq =
        Number.isInteger(moveSeq) && moveSeq > tracker.liveMoveSeq
          ? moveSeq
          : tracker.liveMoveSeq + 1;
      tracker.liveMoveSeq = nextSeq;
      resolvedLiveMoveSeq = nextSeq;
    }

    return this._handleLayerEdit(layer, tracker, {
      editRevision: Number.isInteger(editRevision) ? editRevision : layer.editRevision,
      phase: STREAM_PHASES.STROKE_STREAM,
      tool: tool || tracker.activeStrokeTool || 'brush',
      pointerType,
      isLiveStroke,
      liveStrokeId: isLiveStroke ? tracker.activeStrokeId : null,
      liveMoveSeq: resolvedLiveMoveSeq,
      pointCount,
      cosineSimilarity,
      changedPixelRatio,
      atMs,
      reason: 'stroke_move',
    });
  }

  /**
   * Signal that an active stroke ended without committing pixels (e.g. off-canvas drag or cancel).
   */
  notifyStrokeCancel({ layerId = null, strokeId = null, reason = 'stroke_cancel' } = {}) {
    if (this._destroyed) return { ok: false, reason: 'destroyed' };
    const targetId = layerId || this._layerStore.activeLayerId;
    const tracker = targetId ? this._layerTrackers.get(targetId) : null;
    if (!tracker) return { ok: false, reason: 'layer_not_found' };
    if (
      strokeId !== null &&
      tracker.activeStrokeId !== null &&
      tracker.activeStrokeId !== strokeId
    ) {
      return { ok: false, reason: 'stroke_id_mismatch' };
    }
    this._resetTrackerLiveStroke(tracker);
    tracker.pendingDispatch = null;
    tracker.unsentRevision = null;
    tracker.streamEpoch += 1;
    if (tracker.inFlight && tracker.inFlight.phase === STREAM_PHASES.STROKE_STREAM) {
      this._cancelTrackerInFlight(tracker, { internal: true });
    }
    this._emitState();
    return { ok: true, layerId: targetId, strokeId, reason };
  }

  /**
   * Signal stroke end (`pointerup`).
   *
   * - In Mode A (`poll_5s`): records pen-up timestamp and final expected revision,
   *   waiting for the next 5-second poll tick.
   * - In Modes B & C: immediately cancels any obsolete in-flight during-stroke
   *   request, bumps `streamEpoch` so slower during-stroke responses can never
   *   overwrite the final frame, and dispatches `phase: "pen_up_final"` right away.
   */
  notifyStrokeEnd({
    layerId = null,
    editRevision = null,
    strokeId = null,
    tool = null,
    pointerType = null,
    cosineSimilarity = null,
    changedPixelRatio = null,
    atMs = null,
  } = {}) {
    if (this._destroyed) return { dispatched: false, reason: 'destroyed', promise: null };
    const layer = this._layerStore.getLayer(layerId || this._layerStore.activeLayerId);
    if (!layer) return { dispatched: false, reason: 'layer_not_found', promise: null };
    const tracker = this._getOrCreateTracker(layer);
    const resolvedTool = tool || tracker.activeStrokeTool || tracker.lastEditTool || 'brush';
    const penUpAtMs = atMs !== null && Number.isFinite(atMs) ? atMs : this._nowMs();
    const rev = Number.isInteger(editRevision) ? editRevision : layer.editRevision;

    this._resetTrackerLiveStroke(tracker);
    tracker.lastEditTool = resolvedTool;
    if (rev !== tracker.lastEditRevision || tracker.lastEditAtMs === null) {
      this._recordLayerEditMetadata(layer, tracker, {
        editRevision: rev,
        tool: resolvedTool,
        atMs: penUpAtMs,
      });
    } else if (penUpAtMs > tracker.lastEditAtMs) {
      tracker.lastEditAtMs = penUpAtMs;
    }

    if (rev <= 0) {
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._emitState();
      return { dispatched: false, reason: 'untouched_layer', editRevision: rev, promise: null };
    }

    tracker.pendingPenUpAtMs = penUpAtMs;
    tracker.expectedFinalRevision = rev;
    tracker.streamEpoch += 1;

    if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
      if (tracker.inFlight) {
        tracker.needsLatestDispatch = true;
      }
      this._emitState();
      return {
        dispatched: false,
        queuedForPoll: true,
        phase: STREAM_PHASES.POLL_5S,
        layerId: layer.id,
        editRevision: rev,
        penUpAtMs,
        strokeId,
        pointerType,
        promise: null,
      };
    }

    return this._dispatchPenUpFinalNow(layer, tracker, {
      penUpAtMs,
      tool: resolvedTool,
      cosineSimilarity,
      changedPixelRatio,
      reason: 'pen_up_final',
    });
  }

  /**
   * Atomically execute final-stroke canvas drawing (including `incrementEditRevision`)
   * and dispatch `pen_up_final` directly without emitting an intermediate `stroke_stream`
   * frame for the final revision.
   */
  commitStrokeEnd({
    layerId = null,
    strokeId = null,
    tool = null,
    cosineSimilarity = null,
    changedPixelRatio = null,
    atMs = null,
    draw = null,
  } = {}) {
    if (this._destroyed) return { dispatched: false, reason: 'destroyed', promise: null };
    const prevSuppress = this._suppressNextRevisionAutoDispatch;
    this._suppressNextRevisionAutoDispatch = true;
    try {
      if (typeof draw === 'function') {
        draw();
      }
    } finally {
      this._suppressNextRevisionAutoDispatch = prevSuppress;
    }
    return this.notifyStrokeEnd({
      layerId,
      strokeId,
      tool,
      cosineSimilarity,
      changedPixelRatio,
      atMs,
    });
  }

  /**
   * Explicit poll tick (used automatically on 5s interval in Mode A, or manually in tests).
   */
  tick({ reason = 'interval', forceLayers = false, onlyLayer = null } = {}) {
    if (this._destroyed) {
      return { reason, dispatched: [], skipped: [{ reason: 'destroyed' }], promises: [] };
    }

    this._counters.ticks += 1;

    const gate = this._checkGlobalDispatchGate({ allowWhenStopped: true });
    if (!gate.ok) {
      return { reason, dispatched: [], skipped: [{ reason: gate.reason }], promises: [] };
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

      if (tracker.inFlight) {
        if (tracker.inFlight.key !== currentKey) {
          tracker.needsLatestDispatch = true;
          skipped.push({
            layerId: layer.id,
            reason: 'coalesced_in_flight',
            currentRevision: layer.editRevision,
          });
        } else {
          skipped.push({
            layerId: layer.id,
            reason: 'already_in_flight',
            currentRevision: layer.editRevision,
          });
        }
        continue;
      }

      const dispatch = this._dispatchLayer(layer, tracker, {
        settingsFingerprint: fp,
        currentKey,
        phase:
          this._mode === STREAM_PREVIEW_MODES.POLL_5S
            ? STREAM_PHASES.POLL_5S
            : tracker.isStrokeActive
              ? STREAM_PHASES.STROKE_STREAM
              : STREAM_PHASES.PEN_UP_FINAL,
        tool: tracker.lastEditTool || 'brush',
        penUpAtMs: tracker.pendingPenUpAtMs,
        reason,
        finalRetryCount: 0,
      });

      if (dispatch) {
        dispatched.push(dispatch.meta);
        promises.push(dispatch.promise);
      }
    }

    this._emitState();
    return { reason, dispatched, skipped, promises };
  }

  _checkGlobalDispatchGate({ allowWhenStopped = false } = {}) {
    if (this._destroyed) return { ok: false, reason: 'destroyed' };
    if (!allowWhenStopped && !this._running) {
      return { ok: false, reason: 'stopped' };
    }
    if (
      this._projectCoordinator &&
      typeof this._projectCoordinator.getState === 'function' &&
      this._projectCoordinator.getState().isSwitching
    ) {
      return { ok: false, reason: 'project_switching' };
    }
    const projCtx = this._getProjectContext();
    if (projCtx.view === 'menu') {
      this._counters.skipped_menu_view += 1;
      return { ok: false, reason: 'menu_view_active' };
    }
    if (this._manualFinishActive) {
      this._counters.skipped_manual_finish += 1;
      return { ok: false, reason: 'manual_finish_active' };
    }
    if (this._conn.isAutoPreviewPaused()) {
      this._counters.skipped_paused += 1;
      return { ok: false, reason: 'auto_preview_paused' };
    }
    if (!this._conn.isGeneratable()) {
      this._counters.skipped_disconnected += 1;
      return { ok: false, reason: 'not_generatable' };
    }
    return { ok: true };
  }

  _handleLayerEdit(
    layer,
    tracker,
    {
      editRevision,
      phase = STREAM_PHASES.STROKE_STREAM,
      tool = 'brush',
      pointerType = null,
      isLiveStroke = false,
      liveStrokeId = null,
      liveMoveSeq = null,
      pointCount = null,
      cosineSimilarity = null,
      changedPixelRatio = null,
      atMs = null,
      reason = 'edit',
    }
  ) {
    let now;
    let fp;
    let currentKey;

    if (isLiveStroke) {
      now = atMs !== null && Number.isFinite(atMs) ? atMs : this._nowMs();
      if (this._sessionFirstEditAtMs === null) {
        this._sessionFirstEditAtMs = now;
      }
      if (this._duringStrokeFirstAtMs === null) {
        this._duringStrokeFirstAtMs = now;
      }
      if (
        tracker.pendingDispatch &&
        tracker.pendingDispatch.isLiveStroke &&
        Number.isInteger(liveMoveSeq) &&
        Number.isInteger(tracker.pendingDispatch.liveMoveSeq) &&
        tracker.pendingDispatch.liveMoveSeq < liveMoveSeq
      ) {
        this._counters.dropped_frames += 1;
      }
      tracker.lastEditAtMs = now;
      tracker.lastEditTool = tool || tracker.activeStrokeTool || 'brush';
      fp = this._computeFingerprint(layer);
      tracker.lastSettingsFingerprint = fp;
      tracker.lastFailedNonRetryableKey = null;
      currentKey = `${layer.editRevision}|live:${liveStrokeId ?? 0}:${liveMoveSeq ?? 0}|${fp}`;
    } else {
      now = this._recordLayerEditMetadata(layer, tracker, { editRevision, tool, atMs });
      fp = tracker.lastSettingsFingerprint;
      currentKey = makeLayerVersionKey(layer.editRevision, fp);
    }

    // Mode A waits for the 5-second interval poll
    if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
      if (!isLiveStroke && tracker.inFlight && tracker.inFlight.key !== currentKey) {
        tracker.needsLatestDispatch = true;
      }
      this._emitState();
      return { dispatched: false, queuedForPoll: true, phase: STREAM_PHASES.POLL_5S, promise: null };
    }

    // Optional similarity skip (STRICTLY OFF by default, and NEVER applied to pen_up_final or eraser)
    if (
      this.similaritySkipEnabled &&
      phase === STREAM_PHASES.STROKE_STREAM &&
      tool !== 'eraser' &&
      Number.isFinite(cosineSimilarity) &&
      cosineSimilarity >= this.similaritySkipThreshold
    ) {
      this._counters.skipped_similarity += 1;
      this._emitState();
      return { dispatched: false, skipped: true, reason: 'similarity_skip', promise: null };
    }

    if (!layer.autoPreviewEnabled) {
      this._counters.skipped_layer_off += 1;
      return { dispatched: false, skipped: true, reason: 'layer_auto_preview_off', promise: null };
    }

    if (!isLiveStroke && layer.editRevision === 0) {
      this._counters.skipped_unchanged += 1;
      return { dispatched: false, skipped: true, reason: 'untouched_layer', promise: null };
    }

    if (tracker.lastCompletedKey === currentKey || tracker.lastFailedNonRetryableKey === currentKey) {
      this._counters.skipped_unchanged += 1;
      return { dispatched: false, skipped: true, reason: 'unchanged', promise: null };
    }

    // Already in-flight for the exact same snapshot: avoid duplicate dispatch
    if (tracker.inFlight && tracker.inFlight.key === currentKey) {
      return {
        dispatched: false,
        skipped: true,
        reason: 'already_in_flight',
        promise: tracker.inFlight.promise || null,
      };
    }

    const gate = this._checkGlobalDispatchGate();
    if (!gate.ok) {
      return { dispatched: false, skipped: true, reason: gate.reason, promise: null };
    }

    // Single latest-frame pending slot (never queues intermediate frames)
    tracker.pendingDispatch = {
      phase,
      editAtMs: isLiveStroke ? now : tracker.lastEditAtMs !== null ? tracker.lastEditAtMs : now,
      penUpAtMs: null,
      tool,
      pointerType,
      reason,
      isLiveStroke: Boolean(isLiveStroke),
      liveStrokeId: isLiveStroke ? liveStrokeId : null,
      liveMoveSeq: isLiveStroke ? liveMoveSeq : null,
      pointCount: isLiveStroke ? pointCount : null,
      cosineSimilarity,
      changedPixelRatio,
    };

    const transportBusy = this._serializeSingleGpu ? this._hasAnyInFlight() : Boolean(tracker.inFlight);
    if (transportBusy) {
      this._emitState();
      return {
        dispatched: false,
        deferredLatest: true,
        reason: 'transport_busy_latest_pending',
        promise: null,
      };
    }

    if (this.minStreamIntervalMs > 0) {
      const elapsed = now - this._lastDispatchedAtMs;
      if (elapsed < this.minStreamIntervalMs) {
        this._scheduleThrottleFlush(this.minStreamIntervalMs - elapsed);
        this._emitState();
        return {
          dispatched: false,
          deferredLatest: true,
          reason: 'min_interval_throttled',
          promise: null,
        };
      }
    }

    return this._dispatchPendingForTracker(layer, tracker);
  }

  _dispatchPenUpFinalNow(
    layer,
    tracker,
    { penUpAtMs, tool = 'brush', cosineSimilarity = null, changedPixelRatio = null, reason = 'pen_up_final' }
  ) {
    const fp = this._computeFingerprint(layer);
    tracker.lastSettingsFingerprint = fp;
    const currentKey = makeLayerVersionKey(layer.editRevision, fp);

    if (!layer.autoPreviewEnabled) {
      this._counters.skipped_layer_off += 1;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._emitState();
      return { dispatched: false, skipped: true, reason: 'layer_auto_preview_off', promise: null };
    }

    const gate = this._checkGlobalDispatchGate();
    if (!gate.ok) {
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._emitState();
      return { dispatched: false, skipped: true, reason: gate.reason, promise: null };
    }

    // Already applied as pen_up_final for exact currentKey
    if (
      tracker.lastCompletedKey === currentKey &&
      tracker.lastDisplayedPhase === STREAM_PHASES.PEN_UP_FINAL &&
      tracker.lastAppliedFinalRevision === layer.editRevision
    ) {
      this._counters.skipped_unchanged += 1;
      tracker.expectedFinalRevision = null;
      tracker.pendingPenUpAtMs = null;
      this._emitState();
      return { dispatched: false, skipped: true, reason: 'already_final', promise: null };
    }

    // Already in-flight as pen_up_final for exact currentKey
    if (
      tracker.inFlight &&
      tracker.inFlight.phase === STREAM_PHASES.PEN_UP_FINAL &&
      tracker.inFlight.key === currentKey
    ) {
      return {
        dispatched: false,
        skipped: true,
        reason: 'final_already_in_flight',
        meta: tracker.inFlight.meta,
        promise: tracker.inFlight.promise || null,
      };
    }

    this._supersedingInFlightCount += 1;
    let dispatch;
    try {
      // Supersede any obsolete in-flight during-stroke request (or older pen-up final) immediately
      if (tracker.inFlight && this._cancelInFlightOnPenUp) {
        this._cancelTrackerInFlight(tracker, { internal: true });
      }
      if (this._serializeSingleGpu) {
        for (const other of this._layerTrackers.values()) {
          if (other !== tracker && other.inFlight && other.inFlight.phase === STREAM_PHASES.STROKE_STREAM) {
            this._cancelTrackerInFlight(other, { internal: true });
          }
        }
      }

      tracker.pendingDispatch = null;
      this._clearThrottleTimer();

      dispatch = this._dispatchLayer(layer, tracker, {
        settingsFingerprint: fp,
        currentKey,
        phase: STREAM_PHASES.PEN_UP_FINAL,
        tool,
        penUpAtMs,
        cosineSimilarity,
        changedPixelRatio,
        reason,
        finalRetryCount: 0,
      });
    } finally {
      this._supersedingInFlightCount -= 1;
    }

    this._emitState();
    return {
      dispatched: Boolean(dispatch),
      phase: STREAM_PHASES.PEN_UP_FINAL,
      meta: dispatch ? dispatch.meta : null,
      promise: dispatch ? dispatch.promise : null,
    };
  }

  _scheduleThrottleFlush(delayMs) {
    if (this._throttleTimerId !== null) return;
    const waitMs = Math.max(0, Math.ceil(delayMs));
    this._throttleTimerId = this._scheduleTimeout(() => {
      this._throttleTimerId = null;
      if (this._destroyed) return;
      this._tryDispatchPending();
    }, waitMs);
  }

  _dispatchPendingForTracker(layer, tracker) {
    const pending = tracker.pendingDispatch;
    if (!pending) return { dispatched: false, promise: null };
    const isLiveStroke = Boolean(pending.isLiveStroke);
    if (isLiveStroke && !tracker.isStrokeActive) {
      tracker.pendingDispatch = null;
      return { dispatched: false, skipped: true, reason: 'stroke_ended', promise: null };
    }

    const fp = this._computeFingerprint(layer);
    const liveStrokeId = isLiveStroke ? (pending.liveStrokeId ?? tracker.activeStrokeId) : null;
    const liveMoveSeq = isLiveStroke ? (pending.liveMoveSeq ?? tracker.liveMoveSeq) : null;
    const currentKey = isLiveStroke
      ? `${layer.editRevision}|live:${liveStrokeId ?? 0}:${liveMoveSeq ?? 0}|${fp}`
      : makeLayerVersionKey(layer.editRevision, fp);

    if (
      pending.phase !== STREAM_PHASES.PEN_UP_FINAL &&
      (tracker.lastCompletedKey === currentKey || tracker.lastFailedNonRetryableKey === currentKey)
    ) {
      tracker.pendingDispatch = null;
      tracker.unsentRevision = null;
      return { dispatched: false, skipped: true, reason: 'unchanged', promise: null };
    }

    tracker.pendingDispatch = null;
    const dispatch = this._dispatchLayer(layer, tracker, {
      settingsFingerprint: fp,
      currentKey,
      phase: pending.phase,
      tool: pending.tool,
      editAtMsOverride: pending.editAtMs,
      penUpAtMs: pending.penUpAtMs,
      isLiveStroke,
      liveStrokeId,
      liveMoveSeq,
      cosineSimilarity: pending.cosineSimilarity,
      changedPixelRatio: pending.changedPixelRatio,
      reason: pending.reason,
      finalRetryCount: 0,
    });

    this._emitState();
    return {
      dispatched: Boolean(dispatch),
      phase: pending.phase,
      meta: dispatch ? dispatch.meta : null,
      promise: dispatch ? dispatch.promise : null,
    };
  }

  _tryDispatchPending() {
    if (this._destroyed || this._mode === STREAM_PREVIEW_MODES.POLL_5S) return [];
    const gate = this._checkGlobalDispatchGate();
    if (!gate.ok) return [];

    // Prioritize any pending pen_up_final first, then active layer, then others
    const candidates = [];
    for (const layer of this._layerStore.getLayers()) {
      const tracker = this._layerTrackers.get(layer.id);
      if (!tracker || !tracker.pendingDispatch || tracker.inFlight) continue;
      const isLivePending = Boolean(tracker.pendingDispatch.isLiveStroke);
      if (
        !layer.autoPreviewEnabled ||
        (isLivePending && !tracker.isStrokeActive) ||
        (!isLivePending && layer.editRevision === 0)
      ) {
        tracker.pendingDispatch = null;
        continue;
      }
      candidates.push({ layer, tracker });
    }

    if (candidates.length === 0) return [];

    candidates.sort((a, b) => {
      const aFinal = a.tracker.pendingDispatch.phase === STREAM_PHASES.PEN_UP_FINAL ? 1 : 0;
      const bFinal = b.tracker.pendingDispatch.phase === STREAM_PHASES.PEN_UP_FINAL ? 1 : 0;
      if (aFinal !== bFinal) return bFinal - aFinal;
      const aActive = a.layer.id === this._layerStore.activeLayerId ? 1 : 0;
      const bActive = b.layer.id === this._layerStore.activeLayerId ? 1 : 0;
      return bActive - aActive;
    });

    const dispatched = [];
    for (const { layer, tracker } of candidates) {
      if (this._serializeSingleGpu && this._hasAnyInFlight()) break;

      const isFinal = tracker.pendingDispatch.phase === STREAM_PHASES.PEN_UP_FINAL;
      if (!isFinal && this.minStreamIntervalMs > 0) {
        const elapsed = this._nowMs() - this._lastDispatchedAtMs;
        if (elapsed < this.minStreamIntervalMs) {
          this._scheduleThrottleFlush(this.minStreamIntervalMs - elapsed);
          break;
        }
      }

      const res = this._dispatchPendingForTracker(layer, tracker);
      if (res.dispatched) {
        dispatched.push(res);
      }
    }
    return dispatched;
  }

  _buildRequestPrefix(effectiveMode, phase) {
    const modeTag =
      effectiveMode === STREAM_PREVIEW_MODES.POLL_5S
        ? 'a'
        : effectiveMode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION
          ? 'c'
          : 'b';
    const phaseTag =
      phase === STREAM_PHASES.PEN_UP_FINAL
        ? 'final'
        : phase === STREAM_PHASES.STROKE_STREAM
          ? 'stream'
          : 'poll';
    return `strm-${modeTag}-${phaseTag}`;
  }

  _dispatchLayer(
    layer,
    tracker,
    {
      settingsFingerprint,
      currentKey,
      phase,
      tool = 'brush',
      editAtMsOverride = null,
      penUpAtMs = null,
      isLiveStroke = false,
      liveStrokeId = null,
      liveMoveSeq = null,
      cosineSimilarity = null,
      changedPixelRatio = null,
      reason = 'stream',
      finalRetryCount = 0,
    }
  ) {
    const apiInput =
      isLiveStroke && typeof this._engine.exportLayerApiInput === 'function'
        ? this._engine.exportLayerApiInput(layer.id)
        : this._layerStore.exportLayerApiInput(layer.id);
    const sentAtMs = this._nowMs();
    const editAtMs =
      editAtMsOverride !== null && Number.isFinite(editAtMsOverride)
        ? editAtMsOverride
        : tracker.lastEditAtMs !== null
          ? tracker.lastEditAtMs
          : sentAtMs;
    const baseEditRevision = apiInput.edit_revision;
    const wireEditRevision = isLiveStroke
      ? Math.max(baseEditRevision, tracker.lastSentWireRevision) + 1
      : baseEditRevision;
    tracker.lastSentWireRevision = Math.max(tracker.lastSentWireRevision, wireEditRevision);

    const settingsVersion = this.settingsVersion;
    const connEpoch = this._conn.getConnectionEpoch();
    const docEpoch = this._getDocumentEpoch();
    const stopEpoch = this._stopEpoch;
    const generationEpoch = this._generationEpoch;
    const layerSwitchEpoch = this._layerSwitchEpoch;
    const guardEpoch = tracker.guardEpoch;
    const streamEpoch = tracker.streamEpoch;
    const projCtx = this._getProjectContext();
    const previewFenceEpoch =
      typeof this._layerStore.getPreviewFenceEpoch === 'function'
        ? this._layerStore.getPreviewFenceEpoch(layer.id)
        : 0;

    // Resolve Condition C compatibility and automatic C -> B fallback
    let effectiveMode = this._mode;
    let streamMode = this._mode;
    let fallbackReason = null;
    let acceptsStreamTags = false;

    if (this._mode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION) {
      const compat = this.getCompatibility(layer);
      if (phase === STREAM_PHASES.STROKE_STREAM) {
        if (compat.compatible) {
          effectiveMode = STREAM_PREVIEW_MODES.STREAM_DIFFUSION;
          streamMode = STREAM_PREVIEW_MODES.STREAM_DIFFUSION;
          acceptsStreamTags = compat.acceptsStreamTags;
        } else {
          effectiveMode = STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL;
          streamMode = STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL;
          fallbackReason = compat.fallbackReason;
          this._counters.fallback_to_b += 1;
          this._emit('stream:fallback', {
            layerId: layer.id,
            editRevision: wireEditRevision,
            requestedMode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
            effectiveMode,
            fallbackReason,
            reasons: compat.reasons.slice(),
          });
        }
      } else if (phase === STREAM_PHASES.PEN_UP_FINAL) {
        // Condition C pen-up final always hands off to high-detail SDXL preview
        effectiveMode = STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL;
        streamMode = 'high_detail_preview';
        acceptsStreamTags = compat.compatible && compat.acceptsStreamTags;
        if (!compat.compatible) {
          fallbackReason = compat.fallbackReason;
        }
      }
    } else if (phase === STREAM_PHASES.PEN_UP_FINAL) {
      streamMode = 'high_detail_preview';
    }

    const requestId = this._requestIdFactory(
      `${this._buildRequestPrefix(effectiveMode, phase)}-${layer.id}`
    );

    const payload = {
      request_id: requestId,
      layer_id: apiInput.layer_id,
      edit_revision: wireEditRevision,
      mode: 'preview',
      image_png_base64: apiInput.image_png_base64,
      global_prompt: apiInput.global_prompt || '',
      negative_prompt: apiInput.negative_prompt || '',
    };

    if (Array.isArray(apiInput.materials) && apiInput.materials.length > 0) {
      payload.materials = apiInput.materials;
    }

    const caps = this._conn.capabilities;
    const refSupported =
      !caps || !caps.reference_image || caps.reference_image.supported !== false;
    if (apiInput.reference_image && refSupported) {
      payload.reference_image = apiInput.reference_image;
    }

    // Tag StreamDiffusion payload fields ONLY when server /capabilities advertises StreamDiffusion support
    if (acceptsStreamTags) {
      if (phase === STREAM_PHASES.STROKE_STREAM && streamMode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION) {
        payload.phase = STREAM_PHASES.STROKE_STREAM;
        payload.stream_mode = STREAM_PREVIEW_MODES.STREAM_DIFFUSION;
      } else if (phase === STREAM_PHASES.PEN_UP_FINAL) {
        payload.phase = STREAM_PHASES.PEN_UP_FINAL;
      }
    }

    let reqSettings =
      this._generationSettings &&
      typeof this._generationSettings.buildRequestSettings === 'function'
        ? this._generationSettings.buildRequestSettings('preview')
        : undefined;

    if (this._streamSettingsProvider) {
      const provided = this._streamSettingsProvider({
        layer,
        mode: this._mode,
        effectiveMode,
        streamMode,
        phase,
        editRevision: wireEditRevision,
      });
      if (provided && typeof provided === 'object') {
        reqSettings = { ...(reqSettings || {}), ...provided };
      }
    }
    if (reqSettings) {
      payload.settings = reqSettings;
    }

    let mockHeaders = null;
    if (this._mockOptionsProvider) {
      const extra = this._mockOptionsProvider({
        layer,
        mode: this._mode,
        effectiveMode,
        streamMode,
        phase,
        editRevision: wireEditRevision,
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

    const meta = {
      requestId,
      layerId: layer.id,
      projectId: projCtx.projectId,
      projectSwitchEpoch: projCtx.projectSwitchEpoch,
      editRevision: wireEditRevision,
      baseEditRevision,
      isLiveStroke: Boolean(isLiveStroke),
      liveStrokeId: isLiveStroke ? liveStrokeId : null,
      liveMoveSeq: isLiveStroke ? liveMoveSeq : null,
      settingsVersion,
      requestedMode: this._mode,
      effectiveMode,
      streamMode,
      phase,
      tool,
      fallbackReason,
      sentAtMs,
      retried: finalRetryCount > 0,
    };

    const inFlightEntry = {
      requestId,
      layerId: layer.id,
      key: currentKey,
      editRevision: wireEditRevision,
      baseEditRevision,
      isLiveStroke: Boolean(isLiveStroke),
      liveStrokeId: isLiveStroke ? liveStrokeId : null,
      liveMoveSeq: isLiveStroke ? liveMoveSeq : null,
      settingsVersion,
      settingsFingerprint,
      projectId: projCtx.projectId,
      projectSwitchEpoch: projCtx.projectSwitchEpoch,
      connEpoch,
      docEpoch,
      pauseEpoch: this._pauseEpoch,
      stopEpoch,
      generationEpoch,
      layerSwitchEpoch,
      guardEpoch,
      streamEpoch,
      previewFenceEpoch,
      requestedMode: this._mode,
      effectiveMode,
      streamMode,
      phase,
      tool,
      fallbackReason,
      cosineSimilarity,
      changedPixelRatio,
      editAtMs,
      penUpAtMs,
      sentAtMs,
      finalRetryCount,
      meta,
      promise: null,
    };

    tracker.inFlight = inFlightEntry;
    tracker.needsLatestDispatch = false;
    tracker.unsentRevision = null;
    this._lastDispatchedAtMs = sentAtMs;
    this._counters.dispatched += 1;

    this._emit('stream:dispatch', meta);

    const promise = this._runLayerRequest(tracker, inFlightEntry, payload, mockHeaders);
    inFlightEntry.promise = promise;
    this._activePromises.add(promise);
    promise.finally(() => {
      this._activePromises.delete(promise);
    });

    return { meta, promise };
  }

  _checkFreshness(tracker, entry) {
    if (this._destroyed) return { ok: false, reason: 'destroyed', isCrossLeak: false };
    if (this._conn.isAutoPreviewPaused() || this._pauseEpoch !== entry.pauseEpoch) {
      return { ok: false, reason: 'auto_preview_paused', isCrossLeak: false };
    }
    if (this._manualFinishActive) {
      return { ok: false, reason: 'manual_finish_active', isCrossLeak: false };
    }

    // Strict #93 project isolation (guards identical layer_01 / editRevision across projects)
    const projCtx = this._getProjectContext();
    if (projCtx.projectSwitchEpoch !== entry.projectSwitchEpoch) {
      return { ok: false, reason: 'stale_project_epoch', isCrossLeak: true };
    }
    if (projCtx.projectId !== entry.projectId) {
      return { ok: false, reason: 'stale_project_id', isCrossLeak: true };
    }
    if (projCtx.view === 'menu') {
      return { ok: false, reason: 'menu_view_active', isCrossLeak: false };
    }

    if (this._conn.getConnectionEpoch() !== entry.connEpoch) {
      return { ok: false, reason: 'stale_connection_epoch', isCrossLeak: false };
    }
    if (this._getDocumentEpoch() !== entry.docEpoch) {
      return { ok: false, reason: 'stale_document_epoch', isCrossLeak: true };
    }
    if (this._stopEpoch !== entry.stopEpoch || tracker.guardEpoch !== entry.guardEpoch) {
      return { ok: false, reason: 'stopped', isCrossLeak: false };
    }
    if (this._generationEpoch !== entry.generationEpoch) {
      return { ok: false, reason: 'stale_generation_epoch', isCrossLeak: false };
    }
    if (this._cancelOnLayerSwitch && this._layerSwitchEpoch !== entry.layerSwitchEpoch) {
      return { ok: false, reason: 'layer_switched', isCrossLeak: true };
    }

    const layer = this._layerStore.getLayer(entry.layerId);
    if (!layer) {
      return { ok: false, reason: 'layer_deleted', isCrossLeak: true };
    }
    if (
      typeof this._layerStore.isPreviewFrozen === 'function' &&
      this._layerStore.isPreviewFrozen(entry.layerId)
    ) {
      return { ok: false, reason: 'preview_guard_frozen', isCrossLeak: false };
    }
    if (
      typeof this._layerStore.getPreviewFenceEpoch === 'function' &&
      Number.isInteger(entry.previewFenceEpoch) &&
      this._layerStore.getPreviewFenceEpoch(entry.layerId) !== entry.previewFenceEpoch
    ) {
      return { ok: false, reason: 'fenced_after_discard', isCrossLeak: false };
    }
    if (!layer.autoPreviewEnabled) {
      return { ok: false, reason: 'layer_auto_preview_off', isCrossLeak: false };
    }

    const latestFp = this._computeFingerprint(layer);
    if (latestFp !== entry.settingsFingerprint) {
      return { ok: false, reason: 'stale_settings', isCrossLeak: false };
    }

    if (entry.phase === STREAM_PHASES.STROKE_STREAM) {
      if (entry.streamEpoch !== tracker.streamEpoch) {
        return { ok: false, reason: 'superseded_by_pen_up_final', isCrossLeak: false };
      }
      if (entry.isLiveStroke) {
        if (
          !tracker.isStrokeActive ||
          (entry.liveStrokeId !== null && tracker.activeStrokeId !== entry.liveStrokeId) ||
          tracker.expectedFinalRevision !== null
        ) {
          return { ok: false, reason: 'superseded_by_pen_up_final', isCrossLeak: false };
        }
        if (layer.editRevision !== entry.baseEditRevision) {
          return { ok: false, reason: 'stale_revision', isCrossLeak: false };
        }
        if (
          tracker.lastDisplayedLiveStrokeId === entry.liveStrokeId &&
          Number.isInteger(entry.liveMoveSeq) &&
          entry.liveMoveSeq <= tracker.lastDisplayedLiveSeq
        ) {
          return { ok: false, reason: 'out_of_order_revision', isCrossLeak: false };
        }
        const progressive =
          Number.isInteger(entry.liveMoveSeq) && entry.liveMoveSeq < tracker.liveMoveSeq;
        return { ok: true, layer, progressive };
      }
      if (
        tracker.lastDisplayedPhase === STREAM_PHASES.PEN_UP_FINAL &&
        entry.editRevision <= tracker.lastAppliedFinalRevision
      ) {
        return { ok: false, reason: 'superseded_by_pen_up_final', isCrossLeak: false };
      }
      if (entry.editRevision <= tracker.lastDisplayedRevision) {
        return { ok: false, reason: 'out_of_order_revision', isCrossLeak: false };
      }
      if (layer.editRevision !== entry.editRevision) {
        const progressiveOk =
          this._allowProgressiveDuringStroke &&
          tracker.isStrokeActive &&
          tracker.expectedFinalRevision === null &&
          entry.editRevision < layer.editRevision;
        if (!progressiveOk) {
          return { ok: false, reason: 'stale_revision', isCrossLeak: false };
        }
        return { ok: true, layer, progressive: true };
      }
      return { ok: true, layer, progressive: false };
    }

    // Strict exact revision match for pen_up_final, poll_5s, and settings_update
    if (layer.editRevision !== entry.editRevision) {
      return { ok: false, reason: 'stale_revision', isCrossLeak: false };
    }
    if (entry.editRevision < tracker.lastDisplayedRevision) {
      return { ok: false, reason: 'out_of_order_revision', isCrossLeak: false };
    }

    return { ok: true, layer, progressive: false };
  }

  _canRetryPenUpFinal(tracker, entry) {
    if (entry.phase !== STREAM_PHASES.PEN_UP_FINAL) return false;
    if (entry.finalRetryCount >= 1) return false;
    if (!this._running || this._destroyed || this._manualFinishActive) return false;
    if (this._conn.isAutoPreviewPaused() || !this._conn.isGeneratable()) return false;

    const projCtx = this._getProjectContext();
    if (
      projCtx.view === 'menu' ||
      projCtx.projectSwitchEpoch !== entry.projectSwitchEpoch ||
      projCtx.projectId !== entry.projectId
    ) {
      return false;
    }
    if (
      this._conn.getConnectionEpoch() !== entry.connEpoch ||
      this._getDocumentEpoch() !== entry.docEpoch ||
      this._stopEpoch !== entry.stopEpoch ||
      this._generationEpoch !== entry.generationEpoch ||
      tracker.guardEpoch !== entry.guardEpoch
    ) {
      return false;
    }

    const layer = this._layerStore.getLayer(entry.layerId);
    if (!layer || !layer.autoPreviewEnabled) return false;
    if (layer.editRevision !== entry.editRevision) return false;
    if (this._computeFingerprint(layer) !== entry.settingsFingerprint) return false;
    if (tracker.expectedFinalRevision !== entry.editRevision) return false;
    return true;
  }

  _recordMetric(record) {
    this._records.push(record);
    if (this._records.length > this._maxRecords) {
      this._records.splice(0, this._records.length - this._maxRecords);
    }
  }

  _buildBaseMetric(entry, responseAtMs, overrides = {}) {
    return {
      request_id: entry.requestId,
      layer_id: entry.layerId,
      project_id: entry.projectId,
      project_switch_epoch: entry.projectSwitchEpoch,
      edit_revision: entry.editRevision,
      settings_version: entry.settingsVersion,
      document_epoch: entry.docEpoch,
      connection_epoch: entry.connEpoch,
      generation_epoch: entry.generationEpoch,
      requested_mode: entry.requestedMode,
      effective_mode: entry.effectiveMode,
      stream_mode: entry.streamMode,
      phase: entry.phase,
      tool: entry.tool,
      fallback_reason: entry.fallbackReason,
      retried: entry.finalRetryCount > 0,
      progressive: false,
      outcome: 'applied',
      discard_reason: null,
      error_kind: null,
      error_code: null,
      edit_at_ms: roundMs(entry.editAtMs),
      pen_up_at_ms: entry.penUpAtMs !== null ? roundMs(entry.penUpAtMs) : null,
      sent_at_ms: roundMs(entry.sentAtMs),
      response_at_ms: roundMs(responseAtMs),
      displayed_at_ms: null,
      edit_to_send_ms: roundMs(Math.max(0, entry.sentAtMs - entry.editAtMs)),
      send_to_response_ms: roundMs(Math.max(0, responseAtMs - entry.sentAtMs)),
      decode_render_ms: null,
      send_to_display_ms: null,
      edit_to_display_ms: null,
      pen_up_to_final_ms: null,
      frame_staleness_ms: null,
      staleness_revisions: null,
      image_age_at_display_ms: null,
      server_is_test: null,
      server_timings: null,
      ...overrides,
    };
  }

  _afterSettleFollowUp(tracker, entry) {
    if (this._destroyed || !this._running) return;
    if (this._mode === STREAM_PREVIEW_MODES.POLL_5S) {
      if (this._conn.isAutoPreviewPaused() || !this._conn.isGeneratable()) return;
      const currentTracker = this._layerTrackers.get(entry.layerId);
      if (!currentTracker || currentTracker !== tracker || currentTracker.inFlight) return;
      const layer = this._layerStore.getLayer(entry.layerId);
      if (!layer || !layer.autoPreviewEnabled || layer.editRevision === 0) return;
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
          phase: STREAM_PHASES.POLL_5S,
          tool: currentTracker.lastEditTool || 'brush',
          penUpAtMs: currentTracker.pendingPenUpAtMs,
          reason: 'coalesced_followup',
          finalRetryCount: 0,
        });
      }
      return;
    }

    this._tryDispatchPending();
  }

  async _runLayerRequest(tracker, entry, payload, mockHeaders) {
    const res = await this._conn.submitGeneration(payload, {
      trigger: 'auto_preview',
      mockHeaders,
      applyToPreviewOverlay: false,
      streamMeta: {
        requestedMode: entry.requestedMode,
        effectiveMode: entry.effectiveMode,
        streamMode: entry.streamMode,
        phase: entry.phase,
      },
    });
    const responseAtMs = this._nowMs();

    const clearInFlightIfSame = () => {
      if (tracker.inFlight && tracker.inFlight.requestId === entry.requestId) {
        tracker.inFlight = null;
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
      this._counters.cancelled_frames += 1;
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'cancelled',
          discard_reason: 'cancelled',
        })
      );

      // Guaranteed zero silent drop of pen_up_final: retry once if cancelled by a mid-stroke race
      if (this._canRetryPenUpFinal(tracker, entry)) {
        const layer = this._layerStore.getLayer(entry.layerId);
        if (layer) {
          this._counters.pen_up_final_retries += 1;
          const fp = this._computeFingerprint(layer);
          const retryDispatch = this._dispatchLayer(layer, tracker, {
            settingsFingerprint: fp,
            currentKey: makeLayerVersionKey(layer.editRevision, fp),
            phase: STREAM_PHASES.PEN_UP_FINAL,
            tool: entry.tool,
            penUpAtMs: entry.penUpAtMs,
            cosineSimilarity: entry.cosineSimilarity,
            changedPixelRatio: entry.changedPixelRatio,
            reason: 'pen_up_final_retry',
            finalRetryCount: entry.finalRetryCount + 1,
          });
          this._emitState();
          if (retryDispatch) {
            return retryDispatch.promise;
          }
        }
      }

      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return { outcome: 'cancelled', requestId: entry.requestId };
    }

    if (res.status === 'stale') {
      clearInFlightIfSame();
      tracker.lastOutcome = 'stale_rejected';
      this._counters.stale_rejected_frames += 1;
      const projCtx = this._getProjectContext();
      if (
        projCtx.projectSwitchEpoch !== entry.projectSwitchEpoch ||
        projCtx.projectId !== entry.projectId ||
        this._getDocumentEpoch() !== entry.docEpoch
      ) {
        this._counters.blocked_cross_layer_or_project_leaks += 1;
      }
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'stale_rejected',
          discard_reason: 'stale_session_or_document',
        })
      );
      this._emitState();
      return {
        outcome: 'stale_rejected',
        reason: 'stale_session_or_document',
        requestId: entry.requestId,
      };
    }

    if (res.status === 'error') {
      clearInFlightIfSame();
      tracker.lastOutcome = 'failed';
      this._counters.failed_frames += 1;
      if (res.error && res.error.category === 'generation_error' && res.error.retryable === false) {
        tracker.lastFailedNonRetryableKey = entry.key;
      }
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'failed',
          error_kind: res.error ? res.error.category : 'unknown',
          error_code: res.error ? res.error.errorCode : null,
        })
      );
      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return { outcome: 'failed', error: res.error, requestId: entry.requestId };
    }

    // res.status === 'completed'
    const serverMetrics = {
      server_is_test: Boolean(res.testServer),
      server_timings: res.data && res.data.timings ? { ...res.data.timings } : null,
    };

    // 1st freshness gate BEFORE async PNG decode
    const preCheck = this._checkFreshness(tracker, entry);
    if (!preCheck.ok) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'stale_rejected';
      this._counters.stale_rejected_frames += 1;
      if (preCheck.isCrossLeak) {
        this._counters.blocked_cross_layer_or_project_leaks += 1;
      }
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'stale_rejected',
          discard_reason: preCheck.reason,
          ...serverMetrics,
        })
      );
      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return { outcome: 'stale_rejected', reason: preCheck.reason, requestId: entry.requestId };
    }

    // Decode returned RGBA PNG asynchronously without blocking live strokes
    let decodedImage;
    try {
      decodedImage = await this._decodePng(res.data.image_png_base64);
    } catch (decodeErr) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'failed';
      this._counters.failed_frames += 1;
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'failed',
          error_kind: 'generation_error',
          error_code: 'PNG_DECODE_FAILED',
          ...serverMetrics,
        })
      );
      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return { outcome: 'failed', error: decodeErr, requestId: entry.requestId };
    }

    // 2nd freshness gate AFTER async PNG decode (rejects switches/edits/stops during decode)
    const postCheck = this._checkFreshness(tracker, entry);
    if (!postCheck.ok) {
      clearInFlightIfSame();
      tracker.lastOutcome = 'stale_rejected';
      this._counters.stale_rejected_frames += 1;
      if (postCheck.isCrossLeak) {
        this._counters.blocked_cross_layer_or_project_leaks += 1;
      }
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'stale_rejected',
          discard_reason: postCheck.reason,
          ...serverMetrics,
        })
      );
      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return { outcome: 'stale_rejected', reason: postCheck.reason, requestId: entry.requestId };
    }

    // Final synchronous cross-project/cross-layer invariant check immediately before apply
    const liveProj = this._getProjectContext();
    const targetLayer = postCheck.layer;
    const expectedRevForApply =
      entry.isLiveStroke || postCheck.progressive
        ? targetLayer.editRevision
        : entry.editRevision;

    if (
      liveProj.projectSwitchEpoch !== entry.projectSwitchEpoch ||
      liveProj.projectId !== entry.projectId ||
      targetLayer.id !== entry.layerId
    ) {
      clearInFlightIfSame();
      this._counters.stale_rejected_frames += 1;
      this._counters.blocked_cross_layer_or_project_leaks += 1;
      this._emitState();
      return {
        outcome: 'stale_rejected',
        reason: 'cross_project_or_layer_guard',
        requestId: entry.requestId,
      };
    }

    const applyMeta = {
      documentEpoch: entry.docEpoch,
      settingsFingerprint: entry.settingsFingerprint,
      requestId: entry.requestId,
      phase: entry.phase,
      streamMode: entry.streamMode,
      sourceEditRevision: entry.editRevision,
      progressive: Boolean(postCheck.progressive),
      projectId: entry.projectId,
      projectSwitchEpoch: entry.projectSwitchEpoch,
      previewFenceEpoch: entry.previewFenceEpoch,
    };

    const applyRes = this._onApplyPreview
      ? this._onApplyPreview(entry.layerId, expectedRevForApply, decodedImage, applyMeta)
      : this._engine.applyLayerPreview(entry.layerId, expectedRevForApply, decodedImage, applyMeta);

    const displayedAtMs = this._nowMs();
    clearInFlightIfSame();

    if (!applyRes || !applyRes.accepted) {
      tracker.lastOutcome = 'stale_rejected';
      this._counters.stale_rejected_frames += 1;
      this._recordMetric(
        this._buildBaseMetric(entry, responseAtMs, {
          outcome: 'stale_rejected',
          discard_reason: (applyRes && applyRes.reason) || 'rejected',
          ...serverMetrics,
        })
      );
      this._afterSettleFollowUp(tracker, entry);
      this._emitState();
      return {
        outcome: 'stale_rejected',
        reason: (applyRes && applyRes.reason) || 'rejected',
        requestId: entry.requestId,
      };
    }

    // Update tracker & monotonic latency telemetry
    const latestEditAtMs =
      tracker.lastEditAtMs !== null ? tracker.lastEditAtMs : entry.editAtMs;
    const latestEditRev = Math.max(targetLayer.editRevision, entry.editRevision);
    const frameStalenessMs = Math.max(0, latestEditAtMs - entry.editAtMs);
    const stalenessRevisions = entry.isLiveStroke
      ? Math.max(0, tracker.liveMoveSeq - (entry.liveMoveSeq || 0))
      : Math.max(0, latestEditRev - entry.editRevision);
    const imageAgeAtDisplayMs = Math.max(0, displayedAtMs - entry.editAtMs);

    if (entry.isLiveStroke) {
      tracker.lastDisplayedLiveStrokeId = entry.liveStrokeId;
      if (Number.isInteger(entry.liveMoveSeq)) {
        tracker.lastDisplayedLiveSeq = Math.max(tracker.lastDisplayedLiveSeq, entry.liveMoveSeq);
      }
    } else {
      tracker.lastDisplayedRevision = Math.max(tracker.lastDisplayedRevision, entry.editRevision);
    }
    tracker.lastDisplayedPhase = entry.phase;
    tracker.lastOutcome = 'applied';

    // Only mark lastCompletedKey for exact committed non-progressive completion
    if (!entry.isLiveStroke && !postCheck.progressive) {
      tracker.lastCompletedKey = entry.key;
    }

    this._counters.applied += 1;
    if (entry.phase === STREAM_PHASES.STROKE_STREAM) {
      this._counters.applied_during_stroke += 1;
      this._duringStrokeLastDisplayAtMs = displayedAtMs;
    }

    let penUpToFinalMs = null;
    const satisfiesFinal =
      entry.phase === STREAM_PHASES.PEN_UP_FINAL ||
      (entry.phase === STREAM_PHASES.POLL_5S &&
        tracker.expectedFinalRevision !== null &&
        entry.editRevision >= tracker.expectedFinalRevision);

    if (satisfiesFinal) {
      const refPenUpMs =
        entry.penUpAtMs !== null ? entry.penUpAtMs : tracker.pendingPenUpAtMs;
      if (refPenUpMs !== null) {
        penUpToFinalMs = Math.max(0, displayedAtMs - refPenUpMs);
      }
      tracker.lastAppliedFinalRevision = Math.max(
        tracker.lastAppliedFinalRevision,
        entry.editRevision
      );
      if (
        tracker.expectedFinalRevision !== null &&
        entry.editRevision >= tracker.expectedFinalRevision
      ) {
        tracker.expectedFinalRevision = null;
        tracker.pendingPenUpAtMs = null;
      }
      this._counters.applied_pen_up_final += 1;
    }

    if (this._sessionFirstEditAtMs === null) {
      this._sessionFirstEditAtMs = entry.editAtMs;
    }
    this._sessionLastDisplayAtMs = displayedAtMs;

    const metric = this._buildBaseMetric(entry, responseAtMs, {
      outcome: 'applied',
      progressive: Boolean(postCheck.progressive),
      displayed_at_ms: roundMs(displayedAtMs),
      decode_render_ms: roundMs(Math.max(0, displayedAtMs - responseAtMs)),
      send_to_display_ms: roundMs(Math.max(0, displayedAtMs - entry.sentAtMs)),
      edit_to_display_ms: roundMs(Math.max(0, displayedAtMs - entry.editAtMs)),
      pen_up_to_final_ms: penUpToFinalMs !== null ? roundMs(penUpToFinalMs) : null,
      frame_staleness_ms: roundMs(frameStalenessMs),
      staleness_revisions: stalenessRevisions,
      image_age_at_display_ms: roundMs(imageAgeAtDisplayMs),
      ...serverMetrics,
    });

    this._recordMetric(metric);
    this._emit('stream:applied', {
      requestId: entry.requestId,
      layerId: entry.layerId,
      editRevision: entry.editRevision,
      phase: entry.phase,
      effectiveMode: entry.effectiveMode,
      streamMode: entry.streamMode,
      progressive: Boolean(postCheck.progressive),
      metric,
    });

    this._afterSettleFollowUp(tracker, entry);
    this._emitState();
    return {
      outcome: 'applied',
      requestId: entry.requestId,
      retried: entry.finalRetryCount > 0,
      progressive: Boolean(postCheck.progressive),
      metric,
    };
  }

  /**
   * Wait until all active requests, automatic pen-up retries, and follow-up
   * latest-frame dispatches have settled.
   */
  async waitForIdle({ maxPasses = 64 } = {}) {
    for (let pass = 0; pass < maxPasses; pass += 1) {
      if (this._activePromises.size === 0) {
        return true;
      }
      await Promise.allSettled(Array.from(this._activePromises));
    }
    return this._activePromises.size === 0;
  }

  _computeFinalFrameMissingCount() {
    let missing = this._droppedFinalCount;
    for (const tracker of this._layerTrackers.values()) {
      if (
        tracker.expectedFinalRevision !== null &&
        tracker.lastAppliedFinalRevision < tracker.expectedFinalRevision
      ) {
        const layer = this._layerStore.getLayer(tracker.layerId);
        if (layer && layer.autoPreviewEnabled) {
          missing += 1;
        }
      }
    }
    return missing;
  }

  /**
   * Produce a complete monotonic-clock telemetry snapshot comparing
   * Conditions A, B, and C for Issue #108.
   */
  getMetricsSnapshot() {
    const applied = this._records.filter((r) => r.outcome === 'applied');
    const penUpApplied = applied.filter((r) => Number.isFinite(r.pen_up_to_final_ms));
    const finalFrameMissingCount = this._computeFinalFrameMissingCount();

    let displayedFps = 0;
    if (
      applied.length > 0 &&
      this._sessionFirstEditAtMs !== null &&
      this._sessionLastDisplayAtMs !== null
    ) {
      const spanSec = Math.max(0.001, (this._sessionLastDisplayAtMs - this._sessionFirstEditAtMs) / 1000);
      displayedFps = roundMs(applied.length / spanSec);
    }

    let duringStrokeDisplayedFps = 0;
    const strokeAppliedCount = this._counters.applied_during_stroke;
    if (
      strokeAppliedCount > 0 &&
      this._duringStrokeFirstAtMs !== null &&
      this._duringStrokeLastDisplayAtMs !== null
    ) {
      const spanSec = Math.max(
        0.001,
        (this._duringStrokeLastDisplayAtMs - this._duringStrokeFirstAtMs) / 1000
      );
      duringStrokeDisplayedFps = roundMs(strokeAppliedCount / spanSec);
    }

    const compat = this.getCompatibility();
    const counters = {
      ...this._counters,
      final_frame_missing_count: finalFrameMissingCount,
    };

    return {
      mode: this._mode,
      effective_mode: compat.effectiveMode,
      fallback_reason: compat.fallbackReason,
      poll_interval_ms: this.pollIntervalMs,
      min_stream_interval_ms: this.minStreamIntervalMs,
      similarity_skip_enabled: this.similaritySkipEnabled,
      clock_source: 'client:performance.now + server:monotonic (never cross-subtracted)',
      running: this._running,
      paused: this._conn.isAutoPreviewPaused(),
      settings_version: this.settingsVersion,
      generation_epoch: this._generationEpoch,
      in_flight_layers: Array.from(this._layerTrackers.values())
        .filter((t) => Boolean(t.inFlight))
        .map((t) => ({
          layer_id: t.layerId,
          request_id: t.inFlight.requestId,
          edit_revision: t.inFlight.editRevision,
          phase: t.inFlight.phase,
          effective_mode: t.inFlight.effectiveMode,
          stream_mode: t.inFlight.streamMode,
          has_pending_latest: Boolean(t.pendingDispatch),
        })),
      counters,
      summary: {
        applied_count: applied.length,
        displayed_fps: displayedFps,
        during_stroke_displayed_fps: duringStrokeDisplayedFps,
        edit_to_send_ms: summarizeTimingSeries(applied.map((r) => r.edit_to_send_ms)),
        edit_to_display_ms: summarizeTimingSeries(applied.map((r) => r.edit_to_display_ms)),
        send_to_display_ms: summarizeTimingSeries(applied.map((r) => r.send_to_display_ms)),
        pen_up_to_final_ms: summarizeTimingSeries(penUpApplied.map((r) => r.pen_up_to_final_ms)),
        frame_staleness_ms: summarizeTimingSeries(applied.map((r) => r.frame_staleness_ms)),
        decode_render_ms: summarizeTimingSeries(applied.map((r) => r.decode_render_ms)),
        server_gpu_ms: summarizeTimingSeries(
          applied.map((r) => (!r.server_is_test && r.server_timings ? r.server_timings.gpu_ms : NaN))
        ),
        server_total_ms: summarizeTimingSeries(
          applied.map((r) => (r.server_timings ? r.server_timings.total_ms : NaN))
        ),
        dropped_frames: counters.dropped_frames,
        stale_rejected_frames: counters.stale_rejected_frames,
        cancelled_frames: counters.cancelled_frames,
        final_frame_missing_count: finalFrameMissingCount,
        cross_layer_or_project_leak_count: counters.cross_layer_or_project_leak_count,
      },
      records: this._records.map((r) => ({
        ...r,
        server_timings: r.server_timings ? { ...r.server_timings } : null,
      })),
    };
  }

  /**
   * Format a concise English Markdown summary for Issue #108 comparison reports.
   */
  formatMetricsMarkdown() {
    const snap = this.getMetricsSnapshot();
    const fmt = (v) => (Number.isFinite(v) ? v.toFixed(1) : '-');
    const s = snap.summary;
    const lines = [
      `### Stream Preview Telemetry (Mode: ${snap.mode}, Effective: ${snap.effective_mode})`,
      '',
      `- Similarity skip enabled: ${snap.similarity_skip_enabled}`,
      `- Displayed FPS: ${fmt(s.displayed_fps)} (during stroke: ${fmt(s.during_stroke_displayed_fps)})`,
      `- Edit -> Send (ms): median ${fmt(s.edit_to_send_ms.median)} / p95 ${fmt(s.edit_to_send_ms.p95)}`,
      `- Edit -> Display (ms): median ${fmt(s.edit_to_display_ms.median)} / p95 ${fmt(s.edit_to_display_ms.p95)}`,
      `- Send -> Display (ms): median ${fmt(s.send_to_display_ms.median)} / p95 ${fmt(s.send_to_display_ms.p95)}`,
      `- Pen-Up -> Final (ms): median ${fmt(s.pen_up_to_final_ms.median)} / p95 ${fmt(s.pen_up_to_final_ms.p95)}`,
      `- Frame Staleness (ms): median ${fmt(s.frame_staleness_ms.median)} / p95 ${fmt(s.frame_staleness_ms.p95)}`,
      `- Integrity: dropped=${s.dropped_frames}, stale_rejected=${s.stale_rejected_frames}, cancelled=${s.cancelled_frames}, final_missing=${s.final_frame_missing_count}, leaks=${s.cross_layer_or_project_leak_count}`,
    ];
    return lines.join('\n');
  }

  resetMetrics() {
    this._counters = this._createZeroCounters();
    this._records = [];
    this._sessionFirstEditAtMs = null;
    this._sessionLastDisplayAtMs = null;
    this._duringStrokeFirstAtMs = null;
    this._duringStrokeLastDisplayAtMs = null;
    this._droppedFinalCount = 0;
    this._emitState();
  }

  getState() {
    const compat = this.getCompatibility();
    const inFlightCount =
      Array.from(this._layerTrackers.values()).filter((t) => Boolean(t.inFlight)).length +
      this._supersedingInFlightCount;
    const finalMissing = this._computeFinalFrameMissingCount();
    return {
      running: this._running,
      mode: this._mode,
      effectiveMode: compat.effectiveMode,
      fallbackReason: compat.fallbackReason,
      similaritySkipEnabled: this.similaritySkipEnabled,
      pollIntervalMs: this.pollIntervalMs,
      paused: this._conn.isAutoPreviewPaused(),
      generatable: this._conn.isGeneratable(),
      manualFinishActive: this._manualFinishActive,
      settingsVersion: this.settingsVersion,
      generationEpoch: this._generationEpoch,
      inFlightCount,
      counters: {
        ...this._counters,
        final_frame_missing_count: finalMissing,
      },
      summary: this.getMetricsSnapshot().summary,
      recentRecords: this._records.slice(-8),
    };
  }

  on(eventName, listener) {
    if (!this._listeners.has(eventName)) {
      this._listeners.set(eventName, new Set());
    }
    this._listeners.get(eventName).add(listener);
    return () => this.off(eventName, listener);
  }

  off(eventName, listener) {
    const set = this._listeners.get(eventName);
    if (set) set.delete(listener);
  }

  subscribe(listener) {
    return this.on('state', listener);
  }

  _emit(eventName, payload) {
    const set = this._listeners.get(eventName);
    if (!set) return;
    for (const listener of set) {
      listener(payload);
    }
  }

  _emitState() {
    if (!this._listeners.has('state')) return;
    this._emit('state', this.getState());
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.stop();
    this._cancelAllInFlight({ internal: true, bumpGuard: true, clearExpectedFinal: true });
    for (const unsub of this._unsubs) {
      unsub();
    }
    this._unsubs = [];
    this._layerTrackers.clear();
    this._internalCancelIds.clear();
    this._activePromises.clear();
    this._listeners.clear();
  }
}
