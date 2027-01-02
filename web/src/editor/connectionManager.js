/**
 * Connection & Session Manager for AssetInk (Issue #10).
 *
 * Manages:
 * - GPU/mock server URL registration, editing, removal, selection, and secret-free persistence.
 * - Connection lifecycle (connect / disconnect / reconnect / switch server / health refresh).
 * - Monotonic `connectionEpoch` isolation: any in-flight response from an older epoch or
 *   different server URL is silently discarded and never displayed or applied.
 * - Separate controls for `autoPreviewPaused` (does NOT block manual generation) vs
 *   `stopGeneration` (aborts local AbortController AND sends POST /jobs/{request_id}/cancel).
 * - Non-destructive single-sketch test send (`sendTestSketch`) and `retryLastGeneration`
 *   rendered strictly via display-only preview overlay without touching layer.drawingCanvas
 *   or Undo/Redo history.
 * - Reusable `submitGeneration` core for downstream #12 (5s auto-preview) and #13 (finish/lasso).
 */

import {
  AssetInkApiClient,
  ApiClientError,
  ERROR_KINDS,
  generateRequestId,
  normalizeServerUrl,
  validateServerUrl,
} from '../api/client.js';

export const STORAGE_KEY = 'assetink.editor.servers.v1';

export const CONNECTION_STATES = Object.freeze({
  DISCONNECTED: 'disconnected',
  CONNECTING: 'connecting',
  CONNECTED: 'connected',
  ERROR: 'error',
});

// The same SSH forwarding URL can serve a mock, a CPU stub, or an actual GPU.
export function isTestServer(health) {
  return health?.server_kind === 'mock' || (
    health?.server_kind === 'gpu' && health.gpu?.available === false &&
    (health.status === 'ready' || health.status === 'busy')
  );
}

/**
 * Cleanly normalize and extract optional IP-Adapter preload & load-count telemetry
 * from /health responses (Issues #149, #66).
 * Safely defaults to null if omitted by older servers or invalid payloads.
 */
export function normalizeIpAdapterHealthTelemetry(health) {
  if (!health || typeof health !== 'object') {
    return {
      ipAdapterLoadCount: null,
      ipAdapterPreloadMode: null,
      ipAdapterPreloadState: null,
      ipAdapterPreloadMs: null,
    };
  }

  const rawCount = health.ip_adapter_load_count;
  const ipAdapterLoadCount =
    typeof rawCount === 'number' && Number.isFinite(rawCount)
      ? Math.max(0, Math.floor(rawCount))
      : null;

  const rawMode = health.ip_adapter_preload_mode;
  const ipAdapterPreloadMode =
    typeof rawMode === 'string' && rawMode.trim()
      ? rawMode.trim().toLowerCase()
      : null;

  const rawState = health.ip_adapter_preload_state;
  const ipAdapterPreloadState =
    typeof rawState === 'string' && rawState.trim()
      ? rawState.trim().toLowerCase()
      : null;

  const rawMs = health.ip_adapter_preload_ms;
  const ipAdapterPreloadMs =
    typeof rawMs === 'number' && Number.isFinite(rawMs)
      ? Math.max(0, rawMs)
      : null;

  return {
    ipAdapterLoadCount,
    ipAdapterPreloadMode,
    ipAdapterPreloadState,
    ipAdapterPreloadMs,
  };
}

/**
 * Cleanly normalize and extract optional SDXL Dual-CLIP prompt embedding cache
 * telemetry from /health responses (Issues #149, #75, #108).
 * Safely defaults to null if omitted by older servers or invalid payloads.
 */
export function normalizePromptEmbedCacheHealthTelemetry(health) {
  if (!health || typeof health !== 'object') {
    return {
      promptEmbedCache: null,
      promptEmbedCacheHits: null,
      promptEmbedCacheMisses: null,
      promptEmbedCacheEntries: null,
      promptEmbedCacheMaxsize: null,
    };
  }

  const rawCache = health.prompt_embed_cache;
  if (!rawCache || typeof rawCache !== 'object') {
    return {
      promptEmbedCache: null,
      promptEmbedCacheHits: null,
      promptEmbedCacheMisses: null,
      promptEmbedCacheEntries: null,
      promptEmbedCacheMaxsize: null,
    };
  }

  const parseNonNegInt = (val) =>
    typeof val === 'number' && Number.isFinite(val) ? Math.max(0, Math.floor(val)) : null;

  const hits = parseNonNegInt(rawCache.hits);
  const misses = parseNonNegInt(rawCache.misses);
  const entries = parseNonNegInt(rawCache.entries);
  const maxsize = parseNonNegInt(rawCache.maxsize);
  const enabled = typeof rawCache.enabled === 'boolean' ? rawCache.enabled : null;
  const fallbacks = parseNonNegInt(rawCache.fallbacks);
  const evictions = parseNonNegInt(rawCache.evictions);

  const cleanCacheObj = {
    enabled: enabled !== null ? enabled : true,
    hits: hits ?? 0,
    misses: misses ?? 0,
    entries: entries ?? 0,
    maxsize: maxsize ?? 0,
    ...(fallbacks !== null ? { fallbacks } : {}),
    ...(evictions !== null ? { evictions } : {}),
  };

  return {
    promptEmbedCache: cleanCacheObj,
    promptEmbedCacheHits: hits,
    promptEmbedCacheMisses: misses,
    promptEmbedCacheEntries: entries,
    promptEmbedCacheMaxsize: maxsize,
  };
}

/**
 * Cleanly normalize optional server preview preset flag
 * from /health responses (Issue #75).
 */
export function normalizePreviewPresetHealthTelemetry(health) {
  if (!health || typeof health !== 'object') {
    return {
      previewPreset: null,
    };
  }

  const rawPreset = health.preview_preset;
  const previewPreset =
    typeof rawPreset === 'string' && rawPreset.trim()
      ? rawPreset.trim()
      : null;

  return {
    previewPreset,
  };
}

export const DEFAULT_SERVERS = Object.freeze([
  Object.freeze({
    id: 'default-local-mock',
    name: 'Local Test / SSH Tunnel (mock)',
    url: 'http://127.0.0.1:18000',
    kindHint: 'mock',
  }),
]);

function getDefaultStorage() {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    // Ignore storage access errors in restricted browser contexts.
  }
  return null;
}

function defaultCreateCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

/**
 * Decode a raw Base64 RGBA PNG string into an offscreen HTMLCanvasElement.
 */
export async function decodeBase64PngToCanvas(
  base64,
  { createCanvas = defaultCreateCanvas } = {}
) {
  if (typeof base64 !== 'string' || !base64) {
    throw new Error('Empty PNG Base64 payload');
  }
  if (typeof Image === 'undefined') {
    throw new Error('Image constructor is unavailable; pass a custom decodePngToCanvas helper.');
  }

  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error('Failed to decode generated PNG image.'));
    img.src = `data:image/png;base64,${base64}`;
  });

  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(img, 0, 0);
  return canvas;
}

function createServerId() {
  const ts = Date.now().toString(36);
  const rand = Math.floor(Math.random() * 0xffff)
    .toString(16)
    .padStart(4, '0');
  return `srv-${ts}-${rand}`;
}

function clampOpacity(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 1.0;
  return Math.max(0.1, Math.min(1.0, num));
}

function sanitizeServerProfile(entry) {
  if (!entry || typeof entry !== 'object') return null;
  const check = validateServerUrl(entry.url);
  if (!check.valid) return null;
  const name =
    typeof entry.name === 'string' && entry.name.trim()
      ? entry.name.trim().slice(0, 80)
      : check.url;
  const kindHint =
    entry.kindHint === 'mock' || entry.kindHint === 'gpu' || entry.kindHint === 'custom'
      ? entry.kindHint
      : 'custom';
  const id =
    typeof entry.id === 'string' && entry.id.trim()
      ? entry.id.trim().slice(0, 64)
      : createServerId();
  return { id, name, url: check.url, kindHint };
}

function serializeErrorRecord(err, fallbackUrl = null) {
  const isApi = err instanceof ApiClientError;
  const category =
    isApi && err.kind === ERROR_KINDS.GENERATION
      ? ERROR_KINDS.GENERATION
      : ERROR_KINDS.CONNECTION;
  return {
    category,
    errorCode: isApi ? err.errorCode : 'UNKNOWN_ERROR',
    httpStatus: isApi ? err.httpStatus : null,
    message: err && err.message ? err.message : String(err),
    userMessage: isApi ? err.userMessage : (err && err.message ? err.message : 'Connection failed.'),
    retryable: isApi ? err.retryable : true,
    requestId: isApi ? err.requestId : null,
    details: isApi ? { ...err.details } : {},
    serverUrl: (isApi && err.serverUrl) || fallbackUrl || null,
    timestamp: Date.now(),
  };
}

export class ConnectionManager {
  constructor({
    engine = null,
    layerStore = null,
    paletteStore = null,
    generationSettings = null,
    apiClient = null,
    fetchImpl = null,
    timeouts = null,
    storage = undefined,
    storageKey = STORAGE_KEY,
    decodePngToCanvas = decodeBase64PngToCanvas,
    requestIdFactory = generateRequestId,
    overlayId = 'editor-preview-overlay',
  } = {}) {
    this._engine = engine;
    this._layerStore = layerStore || (engine ? engine.layerStore : null);
    this._paletteStore =
      paletteStore ||
      (engine ? engine.paletteStore : null) ||
      (this._layerStore ? this._layerStore.paletteStore : null);
    this._generationSettings = generationSettings;
    this._api = apiClient || new AssetInkApiClient({ fetchImpl, timeouts: timeouts || {} });
    this._storage = storage === undefined ? getDefaultStorage() : storage;
    this._storageKey = storageKey;
    this._decodePngToCanvas = decodePngToCanvas;
    this._requestIdFactory = requestIdFactory;
    this._overlayId = overlayId;

    this._listeners = new Map();
    this._destroyed = false;

    // Session & epoch state
    this.connectionEpoch = 0;
    this.documentEpoch = 0;
    this.connectionState = CONNECTION_STATES.DISCONNECTED;
    this.serverStatus = null; // 'starting' | 'ready' | 'busy' | 'error' | null
    this.health = null;
    this.capabilities = null;

    // Separate auto-preview pause state vs active job cancellation state
    this.autoPreviewPaused = false;
    this._activeJobs = new Map();
    this._cancelledRequestIds = new Set();
    this._connectAbortController = null;

    // Last error, cancellation, warnings, and display-only preview state
    this.lastError = null;
    this.lastCancellation = null;
    this.lastMaterialReferenceWarnings = [];
    this.lastPreview = null;
    this.previewOverlayVisible = true;
    this.previewOverlayOpacity = 1.0;
    this.discardedStaleResponses = 0;
    this._lastGenerationSpec = null;

    // Load persisted server list (strictly sanitized, zero secrets)
    this._servers = [];
    this.selectedServerId = null;
    this._loadPersistedState();
    this._syncGenerationCapabilities({ silent: true });

    // Register non-destructive canvas overlay & document-reset watcher
    this._unsubLayerStore = null;
    if (this._layerStore && typeof this._layerStore.subscribe === 'function') {
      this._unsubLayerStore = this._layerStore.subscribe((event) => {
        if (!event) return;
        if (event.type === 'document:reset') {
          this._handleDocumentReset();
          return;
        }
        if (
          event.type === 'layer:revision' &&
          event.detail &&
          this.lastPreview &&
          this.lastPreview.layerId === event.detail.layerId &&
          this.lastPreview.editRevision !== event.detail.editRevision
        ) {
          this.lastPreview = null;
          this._scheduleEngineRender();
          this._emitState();
        }
      });
    }

    if (this._engine && typeof this._engine.setOverlayRenderer === 'function') {
      this._engine.setOverlayRenderer(this._overlayId, (ctx, { engine: eng }) => {
        if (
          !this.previewOverlayVisible ||
          !this.lastPreview ||
          !this.lastPreview.previewCanvas
        ) {
          return;
        }
        const isDrawing = Boolean(eng && typeof eng.getState === 'function' && eng.getState().isDrawing);
        ctx.save();
        ctx.globalAlpha = isDrawing
          ? Math.min(this.previewOverlayOpacity, 0.25)
          : this.previewOverlayOpacity;
        ctx.drawImage(this.lastPreview.previewCanvas, 0, 0);
        ctx.restore();
      });
    }
  }

  _loadPersistedState() {
    let loaded = null;
    if (this._storage) {
      try {
        const raw = this._storage.getItem(this._storageKey);
        if (raw) {
          loaded = JSON.parse(raw);
        }
      } catch {
        loaded = null;
      }
    }

    const validServers = [];
    const seenUrls = new Set();
    if (loaded && Array.isArray(loaded.servers)) {
      for (const item of loaded.servers) {
        const clean = sanitizeServerProfile(item);
        if (clean && !seenUrls.has(clean.url)) {
          seenUrls.add(clean.url);
          validServers.push(clean);
        }
      }
    }

    if (validServers.length === 0) {
      for (const def of DEFAULT_SERVERS) {
        validServers.push({ ...def });
      }
    }

    this._servers = validServers;

    const savedSelected =
      loaded && typeof loaded.selectedServerId === 'string'
        ? loaded.selectedServerId
        : null;
    const match = this._servers.find((s) => s.id === savedSelected);
    this.selectedServerId = match ? match.id : this._servers[0].id;
    this.autoPreviewPaused = Boolean(loaded && loaded.autoPreviewPaused);
  }

  _persistState() {
    if (!this._storage) return;
    try {
      // The Studio tunnel only exists for a live session. Don't leave its URL
      // selected in other tabs or on the next launch after the tab is closed.
      const selected = this.getSelectedServer();
      const safePayload = {
        servers: this._servers.filter(s => !s.transient).map((s) => ({
          id: s.id,
          name: s.name,
          url: s.url,
          kindHint: s.kindHint,
        })),
        selectedServerId: selected?.transient ? selected.previousId : this.selectedServerId,
        autoPreviewPaused: this.autoPreviewPaused,
      };
      this._storage.setItem(this._storageKey, JSON.stringify(safePayload));
    } catch {
      // Ignore quota / private-mode storage errors without impacting canvas work.
    }
  }

  getServers() {
    return this._servers.map((s) => ({ ...s }));
  }

  getSelectedServer() {
    const found = this._servers.find((s) => s.id === this.selectedServerId);
    return found ? { ...found } : null;
  }

  getConnectionEpoch() {
    return this.connectionEpoch;
  }

  getDocumentEpoch() {
    if (this._layerStore && Number.isInteger(this._layerStore.documentEpoch)) {
      return this._layerStore.documentEpoch;
    }
    return this.documentEpoch;
  }

  isConnected() {
    return this.connectionState === CONNECTION_STATES.CONNECTED;
  }

  isGeneratable() {
    return (
      this.connectionState === CONNECTION_STATES.CONNECTED &&
      (this.serverStatus === 'ready' || this.serverStatus === 'busy') &&
      Boolean(this.capabilities)
    );
  }

  isAutoPreviewPaused() {
    return this.autoPreviewPaused;
  }

  getGenerationSettings() {
    return this._generationSettings;
  }

  resolveGenerationSettings(mode = 'preview', explicitSettings = undefined) {
    if (
      this._generationSettings &&
      typeof this._generationSettings.buildRequestSettings === 'function'
    ) {
      return this._generationSettings.buildRequestSettings(mode, explicitSettings);
    }
    return explicitSettings ? { ...explicitSettings } : undefined;
  }

  _getPaletteStore() {
    return (
      this._paletteStore ||
      (this._engine ? this._engine.paletteStore : null) ||
      (this._layerStore ? this._layerStore.paletteStore : null) ||
      null
    );
  }

  /**
   * Per-material reference image transmission is retired (Issue #156).
   * Always returns false so legacy saved material references are never sent or
   * promoted to the global Style Reference.
   */
  supportsPerMaterialReference() {
    return false;
  }

  /**
   * Ensure `materials[]` entries never carry per-material `reference` or
   * `reference_image` fields in `/generate` payloads (Issue #156), while
   * preserving global `reference_image` untouched and keeping legacy saved
   * per-material data in PaletteStore intact without warnings or errors.
   */
  applyMaterialReferencesToPayload(payload) {
    if (!payload || typeof payload !== 'object') {
      return { payload, warnings: [], blockedMaterialIds: [], promotesToGlobal: false };
    }

    const nextPayload = { ...payload };
    if (Array.isArray(nextPayload.materials) && nextPayload.materials.length > 0) {
      nextPayload.materials = nextPayload.materials.map((mat) => {
        if (!mat || typeof mat !== 'object') return mat;
        const { reference: _r, reference_image: _ri, ...cleanMat } = mat;
        return cleanMat;
      });
    }

    return {
      payload: nextPayload,
      warnings: [],
      blockedMaterialIds: [],
      promotesToGlobal: false,
    };
  }

  _syncGenerationCapabilities({ silent = false } = {}) {
    if (
      this._generationSettings &&
      typeof this._generationSettings.syncCapabilities === 'function'
    ) {
      this._generationSettings.syncCapabilities(this.capabilities, { silent });
    }
  }

  getActiveJobs() {
    return Array.from(this._activeJobs.values()).map((j) => ({
      requestId: j.requestId,
      layerId: j.layerId,
      editRevision: j.editRevision,
      mode: j.mode,
      trigger: j.trigger,
      serverId: j.serverId,
      serverUrl: j.serverUrl,
      epoch: j.epoch,
      startedAt: j.startedAt,
      state: j.state,
    }));
  }

  _handleDocumentReset() {
    this.documentEpoch += 1;
    const oldDocJobs = Array.from(this._activeJobs.values());
    this._activeJobs.clear();
    for (const job of oldDocJobs) {
      job.state = 'cancelling';
      this._markCancelledId(job.requestId);
      this._api.cancelJob(job.serverUrl, job.requestId).catch(() => {});
      try {
        job.abortController.abort();
      } catch {
        // Ignore
      }
    }
    if (this.lastPreview) {
      this.lastPreview = null;
      this._scheduleEngineRender();
    }
    this._emitState();
  }

  _isEpochCurrent(epoch, serverUrl, docEpoch = null) {
    if (this._destroyed) return false;
    if (epoch !== this.connectionEpoch) return false;
    if (docEpoch !== null && docEpoch !== this.documentEpoch) return false;
    const selected = this.getSelectedServer();
    return Boolean(selected && selected.url === serverUrl);
  }

  _recordStaleDiscard(info) {
    this.discardedStaleResponses += 1;
    this._emit('stale:discarded', {
      ...info,
      currentEpoch: this.connectionEpoch,
      discardedStaleResponses: this.discardedStaleResponses,
    });
  }

  _markCancelledId(requestId) {
    if (!requestId) return;
    this._cancelledRequestIds.add(requestId);
    if (this._cancelledRequestIds.size > 256) {
      const oldest = this._cancelledRequestIds.values().next().value;
      this._cancelledRequestIds.delete(oldest);
    }
  }

  _abortConnectAttempt() {
    if (this._connectAbortController) {
      try {
        this._connectAbortController.abort();
      } catch {
        // Ignore
      }
      this._connectAbortController = null;
    }
  }

  /**
   * Advance connectionEpoch and clean up all in-flight work from the previous session.
   * Sends best-effort server cancellation for any active generation jobs on the old URL.
   */
  _invalidateCurrentSession({ cancelActive = true, clearPreview = true } = {}) {
    const previousJobs = Array.from(this._activeJobs.values());
    this._activeJobs.clear();

    this.connectionEpoch += 1;
    this._abortConnectAttempt();

    for (const job of previousJobs) {
      job.state = 'cancelling';
      this._markCancelledId(job.requestId);
      if (cancelActive) {
        this._api.cancelJob(job.serverUrl, job.requestId).catch(() => {
          // Best-effort cancellation on old server; never block session switch or offline drawing.
        });
      }
      try {
        job.abortController.abort();
      } catch {
        // Ignore
      }
    }

    if (clearPreview && this.lastPreview) {
      this.lastPreview = null;
      this._scheduleEngineRender();
    }
  }

  _scheduleEngineRender() {
    if (this._engine && typeof this._engine.scheduleRender === 'function') {
      this._engine.scheduleRender();
    }
  }

  /**
   * Register a new server URL (validated, normalized, and free of credentials).
   */
  registerServer({ name = '', url, kindHint = 'custom', select = false, transient = false }) {
    const normalizedUrl = normalizeServerUrl(url);
    const duplicate = this._servers.find((s) => s.url === normalizedUrl);
    if (duplicate) {
      throw new ApiClientError({
        kind: ERROR_KINDS.CONNECTION,
        errorCode: 'DUPLICATE_SERVER_URL',
        message: `This URL is already registered (${duplicate.name}).`,
        userMessage: `This URL is already registered (${duplicate.name}).`,
        retryable: false,
        serverUrl: normalizedUrl,
      });
    }

    const profile = {
      id: createServerId(),
      name: typeof name === 'string' && name.trim() ? name.trim().slice(0, 80) : normalizedUrl,
      url: normalizedUrl,
      kindHint:
        kindHint === 'mock' || kindHint === 'gpu' || kindHint === 'custom'
          ? kindHint
          : 'custom',
    };

    if (transient) {
      profile.transient = true;
      profile.previousId = this.selectedServerId;
    }
    this._servers.push(profile);
    if (!this.selectedServerId || select) {
      if (this.selectedServerId && this.selectedServerId !== profile.id) {
        this._invalidateCurrentSession({ cancelActive: true, clearPreview: true });
        this.connectionState = CONNECTION_STATES.DISCONNECTED;
        this.serverStatus = null;
        this.health = null;
        this.capabilities = null;
        this.lastError = null;
        this.lastCancellation = null;
      }
      this.selectedServerId = profile.id;
    }

    this._persistState();
    this._emitState();
    return { ...profile };
  }

  /**
   * Update a registered server's name, URL, or kindHint.
   * If the active server's URL changes, invalidates the current session epoch cleanly.
   */
  updateServer(serverId, { name, url, kindHint } = {}) {
    const target = this._servers.find((s) => s.id === serverId);
    if (!target) {
      throw new Error(`Unknown serverId: ${serverId}`);
    }

    const nextUrl = url !== undefined ? normalizeServerUrl(url) : target.url;
    const duplicate = this._servers.find((s) => s.id !== serverId && s.url === nextUrl);
    if (duplicate) {
      throw new ApiClientError({
        kind: ERROR_KINDS.CONNECTION,
        errorCode: 'DUPLICATE_SERVER_URL',
        message: `This URL is already registered under another server (${duplicate.name}).`,
        userMessage: `This URL is already registered under another server (${duplicate.name}).`,
        retryable: false,
        serverUrl: nextUrl,
      });
    }

    const urlChanged = nextUrl !== target.url;
    const isActive = target.id === this.selectedServerId;

    if (isActive && urlChanged) {
      this._invalidateCurrentSession({ cancelActive: true, clearPreview: true });
      this.connectionState = CONNECTION_STATES.DISCONNECTED;
      this.serverStatus = null;
      this.health = null;
      this.capabilities = null;
      this.lastError = null;
      this.lastCancellation = null;
    }

    target.url = nextUrl;
    if (typeof name === 'string' && name.trim()) {
      target.name = name.trim().slice(0, 80);
    }
    if (kindHint === 'mock' || kindHint === 'gpu' || kindHint === 'custom') {
      target.kindHint = kindHint;
    }

    this._persistState();
    this._emitState();
    return { ...target };
  }

  /**
   * Remove a registered server URL.
   * If removing the active server, disconnects and advances connectionEpoch first.
   */
  removeServer(serverId) {
    const idx = this._servers.findIndex((s) => s.id === serverId);
    if (idx === -1) return false;

    const wasSelected = this._servers[idx].id === this.selectedServerId;
    if (wasSelected) {
      this._invalidateCurrentSession({ cancelActive: true, clearPreview: true });
      this.connectionState = CONNECTION_STATES.DISCONNECTED;
      this.serverStatus = null;
      this.health = null;
      this.capabilities = null;
      this.lastError = null;
      this.lastCancellation = null;
    }

    this._servers.splice(idx, 1);

    if (wasSelected) {
      this.selectedServerId = this._servers.length > 0 ? this._servers[0].id : null;
    }

    this._persistState();
    this._emitState();
    return true;
  }

  /**
   * Switch active server selection. Always increments connectionEpoch when changing server,
   * rejecting any late responses from the previous server.
   */
  selectServer(serverId, { autoConnect = false } = {}) {
    const target = this._servers.find((s) => s.id === serverId);
    if (!target) {
      throw new Error(`Unknown serverId: ${serverId}`);
    }

    const changed = target.id !== this.selectedServerId;
    if (changed) {
      this._invalidateCurrentSession({ cancelActive: true, clearPreview: true });
      this.selectedServerId = target.id;
      this.connectionState = CONNECTION_STATES.DISCONNECTED;
      this.serverStatus = null;
      this.health = null;
      this.capabilities = null;
      this.lastError = null;
      this.lastCancellation = null;
      this._persistState();
      this._emitState();
    }

    if (autoConnect) {
      return this.connect();
    }
    return Promise.resolve({ selected: { ...target }, epoch: this.connectionEpoch });
  }

  /**
   * Connect to the currently selected server by checking /health and /capabilities.
   * Advances connectionEpoch so stale responses from prior sessions cannot apply.
   */
  async connect() {
    const server = this.getSelectedServer();
    if (!server) {
      const err = new ApiClientError({
        kind: ERROR_KINDS.CONNECTION,
        errorCode: 'NO_SERVER_SELECTED',
        message: 'No server URL is registered.',
        userMessage: 'Register and select a server URL first.',
        retryable: false,
      });
      this.connectionState = CONNECTION_STATES.ERROR;
      this.serverStatus = null;
      this.lastError = serializeErrorRecord(err);
      this._emitState();
      return { ok: false, error: this.lastError, epoch: this.connectionEpoch };
    }

    this._invalidateCurrentSession({ cancelActive: true, clearPreview: true });
    const epoch = this.connectionEpoch;
    const docEpoch = this.documentEpoch;
    const serverUrl = server.url;
    const controller = new AbortController();
    this._connectAbortController = controller;

    this.connectionState = CONNECTION_STATES.CONNECTING;
    this.serverStatus = null;
    this.health = null;
    this.capabilities = null;
    this.lastError = null;
    this.lastCancellation = null;
    this._emitState();

    try {
      const healthRes = await this._api.checkHealth(serverUrl, { signal: controller.signal });
      if (!this._isEpochCurrent(epoch, serverUrl)) {
        this._recordStaleDiscard({ phase: 'health', epoch, serverUrl });
        return { ok: false, stale: true, epoch };
      }

      this.health = healthRes.data;
      this.serverStatus = healthRes.status;

      let capsData = null;
      try {
        const capsRes = await this._api.getCapabilities(serverUrl, { signal: controller.signal });
        if (!this._isEpochCurrent(epoch, serverUrl)) {
          this._recordStaleDiscard({ phase: 'capabilities', epoch, serverUrl });
          return { ok: false, stale: true, epoch };
        }
        capsData = capsRes.data;
      } catch (capErr) {
        if (!this._isEpochCurrent(epoch, serverUrl)) {
          this._recordStaleDiscard({ phase: 'capabilities:error', epoch, serverUrl });
          return { ok: false, stale: true, epoch };
        }
        // When server is still 'starting' or in 'error', keep health state visible even if /capabilities fails.
        if (this.serverStatus === 'ready' || this.serverStatus === 'busy') {
          throw capErr;
        }
      }

      if (!this._isEpochCurrent(epoch, serverUrl)) {
        this._recordStaleDiscard({ phase: 'connect:finalize', epoch, serverUrl });
        return { ok: false, stale: true, epoch };
      }

      this.capabilities = capsData;
      this.connectionState = CONNECTION_STATES.CONNECTED;
      this.lastError = null;
      if (this._connectAbortController === controller) {
        this._connectAbortController = null;
      }

      this._emit('connect', {
        epoch,
        server: { ...server },
        serverStatus: this.serverStatus,
        health: this.health,
        capabilities: this.capabilities,
      });
      this._emitState();

      return {
        ok: true,
        epoch,
        serverStatus: this.serverStatus,
        health: this.health,
        capabilities: this.capabilities,
      };
    } catch (err) {
      if (this._connectAbortController === controller) {
        this._connectAbortController = null;
      }
      if (!this._isEpochCurrent(epoch, serverUrl)) {
        this._recordStaleDiscard({ phase: 'connect:error', epoch, serverUrl });
        return { ok: false, stale: true, epoch };
      }
      if (err instanceof ApiClientError && err.isCancelled) {
        return { ok: false, cancelled: true, epoch };
      }

      this.connectionState = CONNECTION_STATES.ERROR;
      this.serverStatus = null;
      this.health = null;
      this.capabilities = null;
      this.lastError = serializeErrorRecord(err, serverUrl);
      this._emit('connection:error', this.lastError);
      this._emitState();
      return { ok: false, error: this.lastError, epoch };
    }
  }

  /**
   * Disconnect cleanly without affecting canvas drawing/editing/history.
   */
  disconnect({ cancelActive = true } = {}) {
    const prevServer = this.getSelectedServer();
    this._invalidateCurrentSession({ cancelActive, clearPreview: true });
    this.connectionState = CONNECTION_STATES.DISCONNECTED;
    this.serverStatus = null;
    this.health = null;
    this.capabilities = null;
    this.lastError = null;
    this._emit('disconnect', { epoch: this.connectionEpoch, server: prevServer });
    this._emitState();
    return { epoch: this.connectionEpoch };
  }

  /**
   * Reconnect to the currently selected server (increments connectionEpoch).
   */
  reconnect() {
    return this.connect();
  }

  /**
   * Refresh /health (and /capabilities if missing) within the current connectionEpoch.
   */
  async refreshHealth() {
    const server = this.getSelectedServer();
    if (!server) {
      return { ok: false, reason: 'no_server' };
    }
    if (this.connectionState === CONNECTION_STATES.DISCONNECTED) {
      return this.connect();
    }

    const epoch = this.connectionEpoch;
    const docEpoch = this.documentEpoch;
    const serverUrl = server.url;

    try {
      const healthRes = await this._api.checkHealth(serverUrl);
      if (!this._isEpochCurrent(epoch, serverUrl)) {
        this._recordStaleDiscard({ phase: 'refreshHealth', epoch, serverUrl });
        return { ok: false, stale: true, epoch };
      }

      this.health = healthRes.data;
      this.serverStatus = healthRes.status;
      this.connectionState = CONNECTION_STATES.CONNECTED;

      if (!this.capabilities && (this.serverStatus === 'ready' || this.serverStatus === 'busy')) {
        const capsRes = await this._api.getCapabilities(serverUrl);
        if (!this._isEpochCurrent(epoch, serverUrl)) {
          this._recordStaleDiscard({ phase: 'refreshHealth:capabilities', epoch, serverUrl });
          return { ok: false, stale: true, epoch };
        }
        this.capabilities = capsRes.data;
      }

      if (this.lastError && this.lastError.category === ERROR_KINDS.CONNECTION) {
        this.lastError = null;
      }
      this._emitState();
      return { ok: true, epoch, serverStatus: this.serverStatus, health: this.health };
    } catch (err) {
      if (!this._isEpochCurrent(epoch, serverUrl)) {
        this._recordStaleDiscard({ phase: 'refreshHealth:error', epoch, serverUrl });
        return { ok: false, stale: true, epoch };
      }
      this.connectionState = CONNECTION_STATES.ERROR;
      this.serverStatus = null;
      this.lastError = serializeErrorRecord(err, serverUrl);
      this._emit('connection:error', this.lastError);
      this._emitState();
      return { ok: false, error: this.lastError, epoch };
    }
  }

  _cancelActiveAutoPreviewJobs() {
    const targets = [];
    for (const job of this._activeJobs.values()) {
      if (job.trigger === 'auto_preview') {
        targets.push(job);
      }
    }
    for (const job of targets) {
      job.state = 'cancelling';
      this._markCancelledId(job.requestId);
      this._activeJobs.delete(job.requestId);
      this._api.cancelJob(job.serverUrl, job.requestId).catch(() => {
        // Best-effort cancellation; pausing must never disrupt GPU connection or drawing.
      });
      try {
        job.abortController.abort();
      } catch {
        // Ignore
      }
    }
    return targets.length;
  }

  /**
   * Pause or resume automatic preview generation.
   * Pausing immediately cancels in-flight auto_preview jobs and drops late responses,
   * while keeping the GPU connection alive and NEVER blocking manual generation.
   */
  setAutoPreviewPaused(paused) {
    const next = Boolean(paused);
    if (this.autoPreviewPaused === next) return this.autoPreviewPaused;
    this.autoPreviewPaused = next;
    if (next) {
      this._cancelActiveAutoPreviewJobs();
    }
    this._persistState();
    this._emit('autoPreview:change', { paused: this.autoPreviewPaused });
    this._emitState();
    return this.autoPreviewPaused;
  }

  toggleAutoPreviewPaused() {
    return this.setAutoPreviewPaused(!this.autoPreviewPaused);
  }

  /**
   * Stop a specific active generation job (by requestId) or all active jobs.
   * Sends POST /jobs/{request_id}/cancel to the exact target server AND aborts local AbortController.
   */
  async stopGeneration(requestId = null) {
    const targets = [];
    if (requestId) {
      const job = this._activeJobs.get(requestId);
      if (job) targets.push(job);
    } else {
      for (const job of this._activeJobs.values()) {
        targets.push(job);
      }
    }

    if (targets.length === 0) {
      this._emit('generation:stop_requested', {
        requestIds: requestId ? [requestId] : [],
        layerIds: [],
        targetRequestId: requestId,
      });
      return { count: 0, results: [] };
    }

    const results = [];
    const stoppedRequestIds = targets.map((j) => j.requestId);
    // A separate final export must not invalidate an editor preview on the same layer.
    const stoppedLayerIds = targets.filter(j => j.trigger !== 'final_render').map(j => j.layerId).filter(Boolean);
    for (const job of targets) {
      job.state = 'cancelling';
      this._markCancelledId(job.requestId);
      this._activeJobs.delete(job.requestId);
    }
    this._emit('generation:stop_requested', {
      requestIds: stoppedRequestIds,
      layerIds: stoppedLayerIds,
      targetRequestId: requestId,
    });
    this._emitState();

    await Promise.all(
      targets.map(async (job) => {
        // Dispatch server cancel request first so the server receives the exact request_id
        // before/alongside local fetch abort.
        const cancelPromise = this._api.cancelJob(job.serverUrl, job.requestId);
        try {
          job.abortController.abort();
        } catch {
          // Ignore
        }

        let record;
        try {
          const cancelRes = await cancelPromise;
          record = {
            requestId: job.requestId,
            layerId: job.layerId,
            editRevision: job.editRevision,
            cancelled: Boolean(cancelRes.cancelled),
            alreadyFinished: Boolean(cancelRes.alreadyFinished),
            notFound: Boolean(cancelRes.notFound),
            previousState: cancelRes.previousState,
            serverUrl: job.serverUrl,
            epoch: job.epoch,
            networkError: null,
            timestamp: Date.now(),
          };
        } catch (err) {
          record = {
            requestId: job.requestId,
            layerId: job.layerId,
            editRevision: job.editRevision,
            cancelled: false,
            alreadyFinished: false,
            notFound: false,
            previousState: 'unknown',
            serverUrl: job.serverUrl,
            epoch: job.epoch,
            networkError: err && err.message ? err.message : String(err),
            timestamp: Date.now(),
          };
        }

        results.push(record);
        if (this._isEpochCurrent(job.epoch, job.serverUrl)) {
          this.lastCancellation = record;
          this._emit('generation:cancelled', record);
        }
      })
    );

    this._emitState();
    return { count: results.length, results };
  }

  /**
   * Core generation submission with epoch isolation, auto-preview gating, active job tracking,
   * and distinct connection_error vs generation_error classification.
   *
   * Reusable by #10 (test send), #12 (auto-preview), and #13 (manual finish & lasso).
   */
  async submitGeneration(
    payloadInput,
    { trigger = 'manual', mockHeaders = null, applyToPreviewOverlay = false } = {}
  ) {
    if (trigger === 'auto_preview' && this.autoPreviewPaused) {
      return { status: 'skipped', reason: 'auto_preview_paused' };
    }

    const server = this.getSelectedServer();
    if (!server || this.connectionState !== CONNECTION_STATES.CONNECTED) {
      const err = new ApiClientError({
        kind: ERROR_KINDS.CONNECTION,
        errorCode: 'NOT_CONNECTED',
        message: 'Not connected to a GPU server.',
        userMessage: 'Connect to a server before running generation. You can keep drawing offline.',
        retryable: true,
        serverUrl: server ? server.url : null,
      });
      if (trigger !== 'auto_preview') {
        this.lastError = serializeErrorRecord(err, server ? server.url : null);
        this._emit('generation:error', this.lastError);
        this._emitState();
      }
      return { status: 'error', error: serializeErrorRecord(err, server ? server.url : null) };
    }

    if (this.serverStatus === 'starting' || this.serverStatus === 'error') {
      const code = this.serverStatus === 'starting' ? 'SERVER_STARTING' : 'SERVER_UNAVAILABLE';
      const err = new ApiClientError({
        kind: ERROR_KINDS.GENERATION,
        errorCode: code,
        httpStatus: 503,
        message: `Server status is '${this.serverStatus}'.`,
        retryable: true,
        serverUrl: server.url,
      });
      const serialized = serializeErrorRecord(err, server.url);
      this.lastError = serialized;
      this._emit('generation:error', serialized);
      this._emitState();
      return { status: 'error', error: serialized };
    }

    const epoch = this.connectionEpoch;
    const docEpoch = this.documentEpoch;
    const serverUrl = server.url;
    const testServer = isTestServer(this.health);
    const basePayload =
      typeof payloadInput === 'function' ? payloadInput({ server, epoch }) : payloadInput;
    const requestId =
      basePayload && typeof basePayload.request_id === 'string' && basePayload.request_id
        ? basePayload.request_id
        : this._requestIdFactory(trigger === 'auto_preview' ? 'prev' : 'gen');

    const rawPayload = {
      ...basePayload,
      request_id: requestId,
    };
    const matRefOverlay = this.applyMaterialReferencesToPayload(rawPayload);
    const payload = matRefOverlay.payload;
    this.lastMaterialReferenceWarnings = [];

    const abortController = new AbortController();
    const jobEntry = {
      requestId,
      layerId: payload.layer_id,
      editRevision: payload.edit_revision,
      mode: payload.mode || 'preview',
      trigger,
      serverId: server.id,
      serverUrl,
      epoch,
      startedAt: Date.now(),
      abortController,
      state: 'running',
    };

    this._activeJobs.set(requestId, jobEntry);
    this.lastCancellation = null;
    this._emit('generation:start', {
      requestId,
      layerId: jobEntry.layerId,
      editRevision: jobEntry.editRevision,
      mode: jobEntry.mode,
      trigger,
      epoch,
      serverUrl,
    });
    this._emitState();

    try {
      const data = await this._api.generate(serverUrl, payload, {
        signal: abortController.signal,
        headers: mockHeaders || undefined,
      });

      this._activeJobs.delete(requestId);

      // Strict stale-session, document-reset, & cancellation isolation BEFORE decoding or mutating state
      if (!this._isEpochCurrent(epoch, serverUrl, docEpoch)) {
        this._recordStaleDiscard({ phase: 'generate:success', requestId, epoch, docEpoch, serverUrl });
        return { status: 'stale', requestId, epoch };
      }

      if (this._cancelledRequestIds.has(requestId)) {
        this._recordStaleDiscard({ phase: 'generate:cancelled_race', requestId, epoch, serverUrl });
        this._emitState();
        return { status: 'cancelled', requestId, epoch };
      }

      if (trigger === 'auto_preview' && this.autoPreviewPaused) {
        this._recordStaleDiscard({ phase: 'generate:paused_race', requestId, epoch, serverUrl });
        this._emitState();
        return { status: 'cancelled', requestId, epoch };
      }

      let previewCanvas = null;
      if (applyToPreviewOverlay) {
        const isLayerRevisionStale = () => {
          if (!this._layerStore || !payload.layer_id || !Number.isInteger(payload.edit_revision)) {
            return false;
          }
          const targetLayer =
            typeof this._layerStore.getLayer === 'function'
              ? this._layerStore.getLayer(payload.layer_id)
              : null;
          return !targetLayer || targetLayer.editRevision !== payload.edit_revision;
        };

        if (isLayerRevisionStale()) {
          this._recordStaleDiscard({ phase: 'generate:stale_revision', requestId, epoch, docEpoch, serverUrl });
          this._emitState();
          return { status: 'stale', requestId, epoch };
        }

        previewCanvas = await this._decodePngToCanvas(data.image_png_base64);

        // Re-check epoch, documentEpoch, cancellation, and layer editRevision AFTER async PNG decode!
        if (!this._isEpochCurrent(epoch, serverUrl, docEpoch) || isLayerRevisionStale()) {
          this._recordStaleDiscard({ phase: 'decode:stale', requestId, epoch, docEpoch, serverUrl });
          this._emitState();
          return { status: 'stale', requestId, epoch };
        }
        if (this._cancelledRequestIds.has(requestId)) {
          this._recordStaleDiscard({ phase: 'decode:cancelled_race', requestId, epoch, serverUrl });
          this._emitState();
          return { status: 'cancelled', requestId, epoch };
        }

        this.lastPreview = {
          requestId: data.request_id,
          layerId: data.layer_id,
          editRevision: data.edit_revision,
          mode: data.mode,
          width: data.width,
          height: data.height,
          imagePngBase64: data.image_png_base64,
          previewCanvas,
          testServer,
          timings: data.timings || null,
          appliedSettings: data.applied_settings || null,
          warnings: Array.isArray(data.warnings) ? [...data.warnings] : [],
          serverUrl,
          epoch,
          receivedAt: Date.now(),
        };
        this._scheduleEngineRender();
      }

      this.lastError = null;
      this._emit('generation:success', {
        requestId: data.request_id,
        layerId: data.layer_id,
        editRevision: data.edit_revision,
        mode: data.mode,
        trigger,
        epoch,
        serverUrl,
        data,
        previewCanvas,
      });
      this._emitState();
      return { status: 'completed', requestId: data.request_id, epoch, data, previewCanvas, testServer };
    } catch (err) {
      this._activeJobs.delete(requestId);

      if (!this._isEpochCurrent(epoch, serverUrl, docEpoch)) {
        this._recordStaleDiscard({ phase: 'generate:error', requestId, epoch, docEpoch, serverUrl });
        return { status: 'stale', requestId, epoch };
      }

      if (this._cancelledRequestIds.has(requestId)) {
        // stopGeneration() already owns recording the authoritative server cancellation result.
        this._emitState();
        return { status: 'cancelled', requestId, epoch };
      }

      if (err instanceof ApiClientError && err.isCancelled) {
        if (!this.lastCancellation || this.lastCancellation.requestId !== requestId) {
          this.lastCancellation = {
            requestId,
            layerId: jobEntry.layerId,
            editRevision: jobEntry.editRevision,
            cancelled: true,
            alreadyFinished: false,
            notFound: false,
            previousState:
              (err.details && err.details.cancelled_from) ||
              'running',
            serverUrl,
            epoch,
            networkError: null,
            timestamp: Date.now(),
          };
          this._emit('generation:cancelled', this.lastCancellation);
        }
        this._emitState();
        return { status: 'cancelled', requestId, epoch };
      }

      const serialized = serializeErrorRecord(err, serverUrl);
      serialized.requestId = serialized.requestId || requestId;

      if (serialized.category === ERROR_KINDS.CONNECTION) {
        // Communication dropped mid-generation: mark connection error, keep canvas 100% editable offline.
        this.connectionState = CONNECTION_STATES.ERROR;
        this.serverStatus = null;
      }

      this.lastError = serialized;
      this._emit('generation:error', serialized);
      this._emitState();
      return { status: 'error', requestId, epoch, error: serialized };
    }
  }

  /**
   * Single-sketch manual test send.
   * Exports the active layer via layerStore.exportLayerApiInput(), sends ONLY to the selected
   * server, and renders the returned result strictly in the display-only preview overlay
   * without touching layer.drawingCanvas or Undo/Redo history.
   */
  async sendTestSketch({
    layerId = null,
    mode = 'preview',
    globalPrompt = '',
    negativePrompt = '',
    settings = undefined,
    mock = undefined,
    mockHeaders = null,
  } = {}) {
    if (!this._layerStore) {
      throw new Error('ConnectionManager requires layerStore (or engine) for sendTestSketch.');
    }

    const spec = {
      layerId,
      mode: mode === 'finish' ? 'finish' : 'preview',
      globalPrompt: typeof globalPrompt === 'string' ? globalPrompt : '',
      negativePrompt: typeof negativePrompt === 'string' ? negativePrompt : '',
      settings: settings ? { ...settings } : undefined,
      mock: mock ? { ...mock } : undefined,
      mockHeaders: mockHeaders ? { ...mockHeaders } : null,
    };
    this._lastGenerationSpec = spec;

    const targetLayerId =
      spec.layerId && typeof this._layerStore.getLayer === 'function' && this._layerStore.getLayer(spec.layerId)
        ? spec.layerId
        : this._layerStore.activeLayerId;
    const layerInput = this._layerStore.exportLayerApiInput(targetLayerId);

    const payload = {
      request_id: this._requestIdFactory('test'),
      layer_id: layerInput.layer_id,
      edit_revision: layerInput.edit_revision,
      mode: spec.mode,
      image_png_base64: layerInput.image_png_base64,
      global_prompt: spec.globalPrompt || layerInput.global_prompt || '',
      negative_prompt: spec.negativePrompt || layerInput.negative_prompt || '',
    };

    if (Array.isArray(layerInput.materials) && layerInput.materials.length > 0) {
      payload.materials = layerInput.materials;
    }
    const refSupported =
      !this.capabilities ||
      !this.capabilities.reference_image ||
      this.capabilities.reference_image.supported !== false;
    if (layerInput.reference_image && refSupported) {
      payload.reference_image = layerInput.reference_image;
    }

    const resolvedSettings = this.resolveGenerationSettings(spec.mode, spec.settings);
    if (resolvedSettings) {
      payload.settings = resolvedSettings;
    }
    if (spec.mock) {
      payload.mock = spec.mock;
    }

    return this.submitGeneration(payload, {
      trigger: 'manual',
      mockHeaders: spec.mockHeaders,
      applyToPreviewOverlay: true,
    });
  }

  /**
   * Retry the last manual test generation using the current preserved canvas pixels
   * and a freshly allocated request_id.
   */
  async retryLastGeneration({ clearMockFault = true } = {}) {
    const baseSpec = this._lastGenerationSpec || {
      layerId: null,
      mode: 'preview',
      globalPrompt: '',
      negativePrompt: '',
    };

    const retrySpec = {
      ...baseSpec,
      settings: baseSpec.settings ? { ...baseSpec.settings } : undefined,
      mock: baseSpec.mock ? { ...baseSpec.mock } : undefined,
      mockHeaders: baseSpec.mockHeaders ? { ...baseSpec.mockHeaders } : null,
    };

    if (clearMockFault) {
      if (retrySpec.mock && 'fault' in retrySpec.mock) {
        delete retrySpec.mock.fault;
        if (Object.keys(retrySpec.mock).length === 0) {
          retrySpec.mock = undefined;
        }
      }
      if (retrySpec.mockHeaders) {
        for (const key of Object.keys(retrySpec.mockHeaders)) {
          if (key.toLowerCase() === 'x-assetink-mock-fault') {
            delete retrySpec.mockHeaders[key];
          }
        }
        if (Object.keys(retrySpec.mockHeaders).length === 0) {
          retrySpec.mockHeaders = null;
        }
      }
    }

    if (this.connectionState !== CONNECTION_STATES.CONNECTED) {
      const reconn = await this.reconnect();
      if (!reconn.ok) {
        return { status: 'error', error: reconn.error || this.lastError };
      }
    }

    return this.sendTestSketch(retrySpec);
  }

  clearPreview() {
    if (!this.lastPreview) return;
    this.lastPreview = null;
    this._scheduleEngineRender();
    this._emitState();
  }

  setPreviewOverlayVisible(visible) {
    const next = Boolean(visible);
    if (this.previewOverlayVisible === next) return;
    this.previewOverlayVisible = next;
    this._scheduleEngineRender();
    this._emitState();
  }

  setPreviewOverlayOpacity(opacity) {
    const next = clampOpacity(opacity);
    if (Math.abs(this.previewOverlayOpacity - next) < 1e-4) return;
    this.previewOverlayOpacity = next;
    this._scheduleEngineRender();
    this._emitState();
  }

  getState() {
    const selectedServer = this.getSelectedServer();
    const activeJobs = this.getActiveJobs();
    const ipAdapterTelemetry = normalizeIpAdapterHealthTelemetry(this.health);
    const promptEmbedCacheTelemetry = normalizePromptEmbedCacheHealthTelemetry(this.health);
    const previewPresetTelemetry = normalizePreviewPresetHealthTelemetry(this.health);
    return {
      servers: this.getServers(),
      selectedServerId: this.selectedServerId,
      selectedServer,
      connectionEpoch: this.connectionEpoch,
      documentEpoch: this.documentEpoch,
      connectionState: this.connectionState,
      serverStatus: this.serverStatus,
      isConnected: this.isConnected(),
      isGeneratable: this.isGeneratable(),
      health: this.health,
      capabilities: this.capabilities,
      ipAdapterLoadCount: ipAdapterTelemetry.ipAdapterLoadCount,
      ipAdapterPreloadMode: ipAdapterTelemetry.ipAdapterPreloadMode,
      ipAdapterPreloadState: ipAdapterTelemetry.ipAdapterPreloadState,
      ipAdapterPreloadMs: ipAdapterTelemetry.ipAdapterPreloadMs,
      promptEmbedCache: promptEmbedCacheTelemetry.promptEmbedCache,
      promptEmbedCacheHits: promptEmbedCacheTelemetry.promptEmbedCacheHits,
      promptEmbedCacheMisses: promptEmbedCacheTelemetry.promptEmbedCacheMisses,
      promptEmbedCacheEntries: promptEmbedCacheTelemetry.promptEmbedCacheEntries,
      promptEmbedCacheMaxsize: promptEmbedCacheTelemetry.promptEmbedCacheMaxsize,
      previewPreset: previewPresetTelemetry.previewPreset,
      supportsPerMaterialReference: this.supportsPerMaterialReference(),
      lastMaterialReferenceWarnings: this.lastMaterialReferenceWarnings.slice(),
      autoPreviewPaused: this.autoPreviewPaused,
      activeJobs,
      hasActiveJobs: activeJobs.length > 0,
      lastError: this.lastError ? { ...this.lastError } : null,
      lastCancellation: this.lastCancellation ? { ...this.lastCancellation } : null,
      lastPreview: this.lastPreview ? { ...this.lastPreview } : null,
      previewOverlayVisible: this.previewOverlayVisible,
      previewOverlayOpacity: this.previewOverlayOpacity,
      discardedStaleResponses: this.discardedStaleResponses,
      canRetryGeneration: Boolean(this._lastGenerationSpec),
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
    this._syncGenerationCapabilities();
    this._emit('state', this.getState());
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._invalidateCurrentSession({ cancelActive: false, clearPreview: true });
    if (this._unsubLayerStore) {
      this._unsubLayerStore();
      this._unsubLayerStore = null;
    }
    if (this._engine && typeof this._engine.setOverlayRenderer === 'function') {
      this._engine.setOverlayRenderer(this._overlayId, null);
    }
    this._listeners.clear();
  }
}
