/**
 * Main Menu <-> Editor Project Session Coordinator (Issue #93).
 *
 * Architectural contract:
 * - GPU connection & Studio VM session are APP-WIDE shared singletons.
 * - Artwork, dirty state, auto-save status, and generation jobs are PROJECT-SCOPED.
 *
 * Guarantees:
 * - Automatic debounced saving from the very first edit (`markEdited`, `flushAutoSave`,
 *   `retryAutoSave`), saving confirmed artwork, layers, materials+masks, prompts, reference
 *   images, and generation settings while strictly EXCLUDING unconfirmed previews/candidates.
 * - Flush-on-navigate/switch: `returnToMenu()` and `requestSwitchProject(...)` flush any
 *   pending last-stroke auto-save BEFORE switching and update thumbnail + `updatedAt` on success.
 * - Explicit save status (`saveStatus: "idle" | "saving" | "saved" | "failed"`) and failure
 *   protection: failed auto-saves NEVER report `"saved"`, preserve both the previous stored
 *   snapshot and the live in-editor artwork, and support `retryAutoSave()` and offline backup
 *   `.assetink.json` export (`exportActiveProjectBackupJson()`).
 * - Navigating between Main Menu and Editor or switching projects NEVER calls disconnect,
 *   stop, start, or reconnect on the shared GPU ConnectionManager or Studio session, and
 *   NEVER auto-starts inference.
 * - Explicit unsaved-changes dialog support (`"save" | "discard" | "cancel"`) via
 *   `onConfirmUnsaved`; cancelling or encountering a save/load/corruption error leaves the
 *   active project and artwork 100% untouched.
 * - Monotonic `projectSwitchEpoch` (aliased as `projectSwitchGeneration`) + `activeProjectId`
 *   guard cancels previous in-flight preview/finish requests on switch and guarantees 0%
 *   cross-project contamination even when two projects share identical layer IDs (e.g. `layer-1`).
 * - Idle timer & manual stop discipline: real user actions in Menu or Editor extend the
 *   30-minute idle deadline, whereas passive health/status polling AND auto-save ticks MUST
 *   NEVER extend it. Manual stop and auto-stop sync identically across Menu and Editor views
 *   and NEVER auto-restart paid GPU merely by opening a project or switching views.
 * - Works 100% offline with zero GPU calls when the GPU session is stopped.
 */

import { loadProjectIntoApp, markAutoPreviewClean, buildProjectFilename } from '../storage/projectStorage.js';
import { decodeValidatedProject, serializeProject } from '../storage/projectFormat.js';
import { ProjectLibraryError, exportProjectFileJson } from '../storage/projectLibraryStore.js';
import { CONNECTION_STATES } from './connectionManager.js';

export const WORKSPACE_VIEWS = Object.freeze({
  MENU: 'menu',
  EDITOR: 'editor',
});

export const UNSAVED_DECISIONS = Object.freeze({
  SAVE: 'save',
  DISCARD: 'discard',
  CANCEL: 'cancel',
});

export const SAVE_STATUSES = Object.freeze({
  IDLE: 'idle',
  SAVING: 'saving',
  SAVED: 'saved',
  FAILED: 'failed',
});

export const USER_ACTIVITY_SOURCES = Object.freeze(
  new Set([
    'menu-action',
    'draw',
    'project-open',
    'editor-action',
    'finish-request',
  ])
);

export const DEFAULT_IDLE_TIMEOUT_MS = 30 * 60 * 1000; // 30 minutes (1800 seconds)
export const DEFAULT_AUTO_SAVE_DEBOUNCE_MS = 1200;
export const DEFAULT_HOURLY_USD = 4.05;
export const DEFAULT_DISK_MONTHLY_USD = 13.0;

const ACTIVE_STUDIO_STATES = new Set([
  'checking',
  'creating',
  'starting',
  'ssh',
  'driver',
  'reboot',
  'packages',
  'model',
  'ready',
]);

const STOPPED_STUDIO_STATES = new Set(['off', 'error']);

function formatDurationSeconds(seconds) {
  const safe = Math.max(0, Math.floor(Number(seconds) || 0));
  return [Math.floor(safe / 3600), Math.floor(safe / 60) % 60, safe % 60]
    .map((n) => String(n).padStart(2, '0'))
    .join(':');
}

function roundUsd(value) {
  if (!Number.isFinite(value) || value < 0) return 0;
  return Math.round(value * 10000) / 10000;
}

function serializeCoordinatorError(err, fallbackCode = 'PROJECT_ERROR') {
  if (!err) {
    return { code: fallbackCode, message: 'Unknown error.', details: null };
  }
  if (err instanceof ProjectLibraryError) {
    return {
      code: err.code,
      message: err.message,
      details: err.details || null,
    };
  }
  return {
    code: typeof err.code === 'string' ? err.code : fallbackCode,
    message: err.message ? String(err.message) : String(err),
    details: err.details || null,
  };
}

/**
 * Render a confirmed-only composite thumbnail data URL from `layerStore`
 * (strictly excluding display-only `previewCanvas` and unconfirmed finish candidates).
 */
function captureDefaultConfirmedThumbnail(app) {
  const layerStore = app && app.layerStore;
  if (!layerStore || typeof layerStore.getLayers !== 'function') return undefined;
  const createCanvas =
    typeof layerStore._createCanvas === 'function'
      ? layerStore._createCanvas
      : typeof document !== 'undefined'
        ? (w, h) => {
            const c = document.createElement('canvas');
            c.width = w;
            c.height = h;
            return c;
          }
        : null;
  if (!createCanvas) return undefined;

  try {
    const w = layerStore.width;
    const h = layerStore.height;
    const out = createCanvas(w, h);
    const ctx = out.getContext('2d');
    if (!ctx || typeof out.toDataURL !== 'function') return undefined;
    ctx.clearRect(0, 0, w, h);
    for (const layer of layerStore.getLayers()) {
      if (!layer.visible) continue;
      const composite =
        typeof layerStore.getLayerCompositeCanvas === 'function'
          ? layerStore.getLayerCompositeCanvas(layer.id)
          : layer.drawingCanvas;
      if (!composite) continue;
      ctx.save();
      ctx.globalAlpha = Number.isFinite(layer.opacity) ? layer.opacity : 1.0;
      ctx.drawImage(composite, 0, 0);
      ctx.restore();
    }
    const dataUrl = out.toDataURL('image/png');
    return typeof dataUrl === 'string' && dataUrl.startsWith('data:image/png;base64,')
      ? dataUrl
      : undefined;
  } catch {
    return undefined;
  }
}

export class ProjectSessionCoordinator {
  constructor({
    libraryStore,
    app = null,
    connectionManager = null,
    generationSettings = null,
    autoPreview = null,
    manualFinish = null,
    studioSession = null,
    initialView = WORKSPACE_VIEWS.MENU,
    loadProject = null,
    serializeActiveProject = null,
    captureThumbnail = null,
    decodePng = undefined,
    autoSaveEnabled = true,
    autoSaveDebounceMs = DEFAULT_AUTO_SAVE_DEBOUNCE_MS,
    scheduleTimeout = (fn, ms) => setTimeout(fn, ms),
    clearTimeoutFn = (id) => clearTimeout(id),
    idleTimeoutMs = DEFAULT_IDLE_TIMEOUT_MS,
    hourlyUsd = DEFAULT_HOURLY_USD,
    diskMonthlyUsd = DEFAULT_DISK_MONTHLY_USD,
    maxMinutes = null,
    now = () => Date.now(),
    activityThrottleMs = 0,
    onStaleResultDiscarded = null,
    unconfirmedPreviewGuard = null,
  } = {}) {
    if (!libraryStore) {
      throw new Error('ProjectSessionCoordinator requires a libraryStore.');
    }

    this._library = libraryStore;
    this._app = app;
    this._conn = connectionManager || (app ? app.connectionManager : null) || null;
    this._generationSettings =
      generationSettings ||
      (app ? app.generationSettings : null) ||
      (this._conn && typeof this._conn.getGenerationSettings === 'function'
        ? this._conn.getGenerationSettings()
        : null) ||
      null;
    this._autoPreview = autoPreview || (app ? app.autoPreview : null) || null;
    this._manualFinish = manualFinish || (app ? app.manualFinish : null) || null;
    this._studio = studioSession || null;
    this._customLoadProject = typeof loadProject === 'function' ? loadProject : null;
    this._customSerializeProject =
      typeof serializeActiveProject === 'function' ? serializeActiveProject : null;
    this._captureThumbnail = typeof captureThumbnail === 'function' ? captureThumbnail : null;
    this._decodePng = decodePng;
    this._autoSaveEnabled = Boolean(autoSaveEnabled);
    this._autoSaveDebounceMs = Math.max(0, Number(autoSaveDebounceMs) || 0);
    this._scheduleTimeout = scheduleTimeout;
    this._clearTimeout = clearTimeoutFn;
    this._now = typeof now === 'function' ? now : () => Date.now();
    this._activityThrottleMs = Math.max(0, Number(activityThrottleMs) || 0);
    this._onStaleResultDiscarded =
      typeof onStaleResultDiscarded === 'function' ? onStaleResultDiscarded : null;
    this._unconfirmedPreviewGuard = unconfirmedPreviewGuard || null;

    this._view = initialView === WORKSPACE_VIEWS.EDITOR ? WORKSPACE_VIEWS.EDITOR : WORKSPACE_VIEWS.MENU;
    this._activeProjectId = null;
    this._activeProjectName = null;
    this._hasActiveEditorSession = false;
    this._isDirty = false;
    this._projectSwitchEpoch = 0;
    this._isLoadingProject = false;
    this._isSwitching = false;
    this._suspendedAutoPreview = false;
    this._destroyed = false;

    // Auto-save lifecycle state
    this._editSequence = 0;
    this._lastSavedEditSequence = 0;
    this._saveStatus = SAVE_STATUSES.IDLE;
    this._lastSavedAt = null;
    this._lastSaveError = null;
    this._autoSaveTimerId = null;
    this._inFlightSavePromise = null;
    this._autoSaveCount = 0;
    this._libraryWrites = Promise.resolve();

    this._inFlightRequests = new Map();
    this._cancelledRequestIds = new Set();
    this._discardedCrossProjectResults = 0;
    this._lastError = null;

    this._listeners = new Map();
    this._unsubs = [];

    // Shared GPU / Studio session telemetry & idle timer state (identical across Menu & Editor)
    this._idleTimeoutMs = Math.max(1000, Number(idleTimeoutMs) || DEFAULT_IDLE_TIMEOUT_MS);
    this._gpu = {
      sessionState: 'off',
      sessionId: null,
      hourlyUsd: Number.isFinite(hourlyUsd) ? hourlyUsd : DEFAULT_HOURLY_USD,
      diskMonthlyUsd: Number.isFinite(diskMonthlyUsd) ? diskMonthlyUsd : DEFAULT_DISK_MONTHLY_USD,
      maxMinutes: Number.isFinite(maxMinutes) && maxMinutes > 0 ? maxMinutes : null,
      sessionStartedAtMs: null,
      baseElapsedSeconds: 0,
      frozenElapsedSeconds: 0,
      frozenEstimatedUsd: 0,
      lastActivityAtMs: null,
      lastActivitySource: null,
      lastActivityForwardedAtMs: -Infinity,
      idleDeadlineMs: null,
      lastHealthPollAtMs: null,
      healthPollCount: 0,
      stopReason: null,
      message: '',
    };

    this._initializeGpuState();
    this._bindSubscriptions();
  }

  get view() {
    return this._view;
  }

  get activeProjectId() {
    return this._activeProjectId;
  }

  get activeProjectName() {
    return this._activeProjectName;
  }

  get hasActiveEditorSession() {
    return this._hasActiveEditorSession;
  }

  get isDirty() {
    return this._isDirty;
  }

  get projectSwitchEpoch() {
    return this._projectSwitchEpoch;
  }

  get projectSwitchGeneration() {
    return this._projectSwitchEpoch;
  }

  get saveStatus() {
    return this._saveStatus;
  }

  get lastSavedAt() {
    return this._lastSavedAt;
  }

  get lastSaveError() {
    return this._lastSaveError ? { ...this._lastSaveError } : null;
  }

  get autoSaveEnabled() {
    return this._autoSaveEnabled;
  }

  get hasPendingAutoSave() {
    return Boolean(
      this._autoSaveTimerId !== null ||
        this._inFlightSavePromise !== null ||
        (this._autoSaveEnabled && this._isDirty)
    );
  }

  get autoSaveCount() {
    return this._autoSaveCount;
  }

  get discardedCrossProjectResults() {
    return this._discardedCrossProjectResults;
  }

  get lastError() {
    return this._lastError ? { ...this._lastError } : null;
  }

  _nowMs() {
    return Number(this._now());
  }

  _getDocumentEpoch() {
    if (this._app && this._app.layerStore && Number.isInteger(this._app.layerStore.documentEpoch)) {
      return this._app.layerStore.documentEpoch;
    }
    if (this._conn && typeof this._conn.getDocumentEpoch === 'function') {
      return this._conn.getDocumentEpoch();
    }
    return 0;
  }

  _initializeGpuState() {
    if (this._studio && typeof this._studio.getState === 'function') {
      const snap = this._studio.getState();
      if (snap && typeof snap === 'object') {
        this.syncStudioSnapshot(snap, { silent: true, allowInitialIdleSeed: true });
        return;
      }
    }

    if (this._conn && typeof this._conn.isConnected === 'function' && this._conn.isConnected()) {
      const nowMs = this._nowMs();
      this._gpu.sessionState = 'ready';
      this._gpu.sessionId = `conn-${this._conn.getConnectionEpoch ? this._conn.getConnectionEpoch() : 1}`;
      this._gpu.sessionStartedAtMs = nowMs;
      this._gpu.baseElapsedSeconds = 0;
      this._gpu.lastActivityAtMs = nowMs;
      this._gpu.idleDeadlineMs = nowMs + this._idleTimeoutMs;
      this._gpu.stopReason = null;
    }
  }

  _bindSubscriptions() {
    // 1. Track edits automatically on live canvas & palette stores (suppressed during project loads;
    //    strictly ignores display-only `layer:preview` events so temporary previews never trigger saves)
    if (this._app && this._app.layerStore && typeof this._app.layerStore.subscribe === 'function') {
      const dirtyLayerTypes = new Set([
        'layer:revision',
        'layer:visibility',
        'layer:autoPreview',
        'layer:rename',
      ]);
      this._unsubs.push(
        this._app.layerStore.subscribe((event) => {
          if (this._destroyed || this._isLoadingProject || !event) return;
          if (!this._hasActiveEditorSession) return;
          if (dirtyLayerTypes.has(event.type)) {
            this.markEdited({ reason: event.type });
          } else if (
            event.type === 'layers:change' &&
            event.detail &&
            event.detail.action !== 'restore_project'
          ) {
            this.markEdited({ reason: `layers:${event.detail.action || 'change'}` });
          }
        })
      );
    }

    if (this._app && this._app.paletteStore && typeof this._app.paletteStore.subscribe === 'function') {
      const dirtyPaletteEvents = new Set([
        'global:prompt',
        'global:negative',
        'global:reference',
        'material:add',
        'material:update',
        'material:delete',
        'palette:material-reference',
      ]);
      this._unsubs.push(
        this._app.paletteStore.subscribe((event) => {
          if (this._destroyed || this._isLoadingProject || !event) return;
          if (dirtyPaletteEvents.has(event.type) && this._hasActiveEditorSession) {
            this.markEdited({ reason: event.type });
          }
        })
      );
    }

    if (this._generationSettings && typeof this._generationSettings.subscribe === 'function') {
      this._unsubs.push(
        this._generationSettings.subscribe((_state, event) => {
          if (this._destroyed || this._isLoadingProject || !this._hasActiveEditorSession) return;
          if (!event || event.type === 'settings:restore') return;
          const persistedSettingChanged = Boolean(
            event.strengthChanged ||
              event.interiorAlphaChanged ||
              event.cropDetailChanged ||
              event.synthesisModeChanged
          );
          if (!persistedSettingChanged) return;
          this.markEdited({ reason: event.type || 'generation:settings' });
        })
      );
    }

    // 2. Keep shared GPU status synchronized with ConnectionManager events
    if (this._conn && typeof this._conn.on === 'function') {
      this._unsubs.push(
        this._conn.on('connect', ({ epoch } = {}) => {
          if (this._destroyed) return;
          if (!this._studio) {
            const nowMs = this._nowMs();
            const nextSessionId = `conn-${epoch ?? 1}`;
            if (this._gpu.sessionState !== 'ready' || this._gpu.sessionId !== nextSessionId) {
              this._gpu.sessionState = 'ready';
              this._gpu.sessionId = nextSessionId;
              this._gpu.sessionStartedAtMs = nowMs;
              this._gpu.baseElapsedSeconds = 0;
              this._gpu.frozenElapsedSeconds = 0;
              this._gpu.frozenEstimatedUsd = 0;
              this._gpu.lastActivityAtMs = nowMs;
              this._gpu.idleDeadlineMs = nowMs + this._idleTimeoutMs;
              this._gpu.stopReason = null;
            }
          }
          this._emitState();
        })
      );

      this._unsubs.push(
        this._conn.on('disconnect', () => {
          if (this._destroyed) return;
          if (!this._studio && !STOPPED_STUDIO_STATES.has(this._gpu.sessionState)) {
            this._freezeGpuUsage();
            this._gpu.sessionState = 'off';
            this._gpu.sessionId = null;
            this._gpu.idleDeadlineMs = null;
            if (!this._gpu.stopReason) {
              this._gpu.stopReason = 'manual';
            }
          }
          this._emitState();
        })
      );

      this._unsubs.push(
        this._conn.on('state', () => {
          if (this._destroyed) return;
          this._emitState();
        })
      );
    }

    // 3. Subscribe to external Studio session updates if supported
    if (this._studio && typeof this._studio.subscribe === 'function') {
      this._unsubs.push(
        this._studio.subscribe((snapshot) => {
          if (this._destroyed || !snapshot) return;
          this.syncStudioSnapshot(snapshot);
        })
      );
    }
  }

  _clearAutoSaveTimer() {
    if (this._autoSaveTimerId !== null) {
      this._clearTimeout(this._autoSaveTimerId);
      this._autoSaveTimerId = null;
    }
  }

  _scheduleAutoSaveDebounce() {
    if (this._destroyed || !this._autoSaveEnabled || !this._activeProjectId) return;
    this._clearAutoSaveTimer();
    const expectedEpoch = this._projectSwitchEpoch;
    const expectedProjectId = this._activeProjectId;
    this._autoSaveTimerId = this._scheduleTimeout(() => {
      this._autoSaveTimerId = null;
      if (
        this._destroyed ||
        this._projectSwitchEpoch !== expectedEpoch ||
        this._activeProjectId !== expectedProjectId
      ) {
        return;
      }
      // Debounced auto-save tick MUST NEVER extend the 30-minute GPU idle timer.
      void this.flushAutoSave({ trigger: 'debounce' });
    }, this._autoSaveDebounceMs);
  }

  /**
   * Record that an edit break occurred on the active project (from the very first edit).
   * Marks the project dirty and schedules a debounced auto-save when auto-save is enabled.
   * Does NOT extend the GPU idle timer on its own.
   */
  markEdited({ scheduleAutoSave = true } = {}) {
    if (this._destroyed || this._isLoadingProject || !this._hasActiveEditorSession) {
      return false;
    }
    this._editSequence += 1;
    this._isDirty = true;
    if (this._saveStatus === SAVE_STATUSES.SAVED) {
      this._saveStatus = SAVE_STATUSES.IDLE;
    }
    if (scheduleAutoSave && this._autoSaveEnabled && this._activeProjectId) {
      this._scheduleAutoSaveDebounce();
    }
    this._emitState();
    return true;
  }

  /**
   * Alias for marking unsaved changes without losing backward compatibility.
   */
  markDirty({ scheduleAutoSave = true } = {}) {
    return this.markEdited({ scheduleAutoSave });
  }

  /**
   * Mark the active project as cleanly saved and cancel any pending debounce timer.
   */
  markClean() {
    this._clearAutoSaveTimer();
    this._lastSavedEditSequence = this._editSequence;
    if (this._isDirty || this._saveStatus !== SAVE_STATUSES.SAVED) {
      this._isDirty = false;
      this._emitState();
    }
    return true;
  }

  /**
   * Immediately flush any pending auto-save for the active project.
   *
   * Guarantees:
   * - Saves confirmed artwork, layers, materials+masks, prompts, reference images, and
   *   generation settings — strictly EXCLUDING temporary previews & unconfirmed candidates.
   * - Updates thumbnail & `updatedAt` upon save success.
   * - Transitions `saveStatus`: `"saving"` -> `"saved"` (or `"failed"` on error — NEVER `"saved"`).
   * - On failure: preserves BOTH the previous stored snapshot AND the live in-editor artwork.
   * - NEVER extends the 30-minute GPU idle timer!
   */
  async flushAutoSave({ trigger = 'flush', name = undefined, projectData = undefined, thumbnailDataUrl = undefined } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed', saveStatus: this._saveStatus };
    }
    this._clearAutoSaveTimer();

    if (!this._activeProjectId || !this._hasActiveEditorSession) {
      return { ok: true, skipped: true, reason: 'no_active_project', saveStatus: this._saveStatus };
    }

    // Serialize overlapping flushes so writes never race and latest strokes are always saved.
    if (this._inFlightSavePromise) {
      const prev = await this._inFlightSavePromise;
      if (this._destroyed) {
        return { ok: false, reason: 'destroyed', saveStatus: this._saveStatus };
      }
      if (!this._isDirty && this._editSequence <= this._lastSavedEditSequence && this._saveStatus === SAVE_STATUSES.SAVED) {
        return prev;
      }
    }

    const needsWrite =
      this._isDirty ||
      this._editSequence > this._lastSavedEditSequence ||
      this._saveStatus === SAVE_STATUSES.FAILED ||
      projectData !== undefined ||
      name !== undefined ||
      thumbnailDataUrl !== undefined;

    if (!needsWrite) {
      return { ok: true, skipped: true, reason: 'clean', saveStatus: this._saveStatus };
    }

    const runSaveCycle = async () => {
      // Loop if a brand-new stroke arrived while the async write was in-flight.
      for (let pass = 0; pass < 8; pass += 1) {
        const targetProjectId = this._activeProjectId;
        const targetEpoch = this._projectSwitchEpoch;
        const targetEditSeq = this._editSequence;
        if (!targetProjectId) {
          return { ok: true, skipped: true, reason: 'no_active_project', saveStatus: this._saveStatus };
        }

        this._saveStatus = SAVE_STATUSES.SAVING;
        this._emit('autosave:start', { projectId: targetProjectId, trigger, editSequence: targetEditSeq });
        this._emitState();

        try {
          const payload =
            pass === 0 && projectData !== undefined
              ? projectData
              : this._serializeCurrentProjectData();
          const thumb =
            pass === 0 && thumbnailDataUrl !== undefined
              ? thumbnailDataUrl
              : this.captureCurrentThumbnail();

          const saved = await this._queueLibraryWrite(() =>
            this._library.saveProject(targetProjectId, {
              name: pass === 0 ? name : undefined,
              projectData: payload,
              thumbnailDataUrl: thumb,
            })
          );

          if (
            this._destroyed ||
            this._activeProjectId !== targetProjectId ||
            this._projectSwitchEpoch !== targetEpoch
          ) {
            return { ok: true, staleProject: true, project: saved, saveStatus: this._saveStatus };
          }

          this._activeProjectName = saved.name;
          this._lastSavedEditSequence = Math.max(this._lastSavedEditSequence, targetEditSeq);
          this._lastSavedAt = saved.updatedAt;
          this._lastSaveError = null;
          this._lastError = null;
          this._autoSaveCount += 1;

          // If another stroke happened during the async write, loop immediately so the final
          // stroke is flushed before claiming `saveStatus === "saved"`.
          if (this._editSequence > targetEditSeq) {
            this._isDirty = true;
            continue;
          }

          this._isDirty = false;
          this._saveStatus = SAVE_STATUSES.SAVED;
          this._emit('autosave:saved', {
            projectId: saved.id,
            projectName: saved.name,
            updatedAt: saved.updatedAt,
            thumbnailDataUrl: saved.thumbnailDataUrl,
            trigger,
          });
          this._emit('project:saved', {
            projectId: saved.id,
            projectName: saved.name,
            updatedAt: saved.updatedAt,
            trigger,
          });
          this._emitState();

          return {
            ok: true,
            project: saved,
            saveStatus: SAVE_STATUSES.SAVED,
            updatedAt: saved.updatedAt,
            thumbnailDataUrl: saved.thumbnailDataUrl,
          };
        } catch (err) {
          const serialized = serializeCoordinatorError(err, 'AUTO_SAVE_FAILED');
          this._saveStatus = SAVE_STATUSES.FAILED;
          this._isDirty = true;
          this._lastSaveError = serialized;
          this._lastError = serialized;

          this._emit('autosave:failed', {
            projectId: targetProjectId,
            trigger,
            error: serialized,
            canRetry: true,
            canExportBackup: true,
          });
          this._emit('project:error', { phase: 'save', projectId: targetProjectId, error: serialized });
          this._emitState();

          return {
            ok: false,
            reason: 'save_failed',
            saveStatus: SAVE_STATUSES.FAILED,
            error: serialized,
            canRetry: true,
            canExportBackup: true,
          };
        }
      }

      // Continuous edits outpaced coalesced passes; leave status non-"saved" and reschedule cleanly.
      this._isDirty = true;
      this._saveStatus = SAVE_STATUSES.IDLE;
      if (this._autoSaveEnabled) {
        this._scheduleAutoSaveDebounce();
      }
      this._emitState();
      return { ok: false, reason: 'edits_pending', saveStatus: this._saveStatus };
    };

    const promise = runSaveCycle();
    this._inFlightSavePromise = promise;
    try {
      return await promise;
    } finally {
      if (this._inFlightSavePromise === promise) {
        this._inFlightSavePromise = null;
      }
    }
  }

  /**
   * Retry saving after a failed auto-save without losing any live edits.
   */
  retryAutoSave({ thumbnailDataUrl = undefined } = {}) {
    return this.flushAutoSave({ trigger: 'retry', thumbnailDataUrl });
  }

  /**
   * Export the LIVE in-editor project as a lossless, secret-free `.assetink.json` backup string.
   * Succeeds even when browser storage (IndexedDB) is full or `saveStatus === "failed"`, and
   * strictly excludes temporary previews, unconfirmed candidates, server URLs, and auth tokens.
   */
  exportActiveProjectBackupJson({ pretty = true } = {}) {
    if (!this._hasActiveEditorSession) {
      throw new ProjectLibraryError(
        'NO_ACTIVE_PROJECT',
        'No active editor project is open to export as backup.'
      );
    }
    const payload = this._serializeCurrentProjectData();
    const jsonText = exportProjectFileJson(payload, { pretty });
    const name = this._activeProjectName || 'assetink-backup';
    return {
      ok: true,
      projectId: this._activeProjectId,
      projectName: name,
      filename: buildProjectFilename(name),
      jsonText,
    };
  }

  _isGpuSessionActive() {
    if (this._studio) {
      return ACTIVE_STUDIO_STATES.has(this._gpu.sessionState);
    }
    return (
      ACTIVE_STUDIO_STATES.has(this._gpu.sessionState) ||
      Boolean(this._conn && typeof this._conn.isConnected === 'function' && this._conn.isConnected())
    );
  }

  _computeCurrentElapsedSeconds(nowMs = this._nowMs()) {
    if (!this._isGpuSessionActive()) {
      return this._gpu.frozenElapsedSeconds;
    }
    let elapsed = this._gpu.baseElapsedSeconds;
    if (this._gpu.sessionStartedAtMs !== null) {
      elapsed += Math.max(0, Math.floor((nowMs - this._gpu.sessionStartedAtMs) / 1000));
    }
    if (this._gpu.maxMinutes !== null) {
      elapsed = Math.min(this._gpu.maxMinutes * 60, elapsed);
    }
    return elapsed;
  }

  _freezeGpuUsage(nowMs = this._nowMs()) {
    const elapsed = this._computeCurrentElapsedSeconds(nowMs);
    this._gpu.frozenElapsedSeconds = elapsed;
    this._gpu.frozenEstimatedUsd = roundUsd((elapsed * this._gpu.hourlyUsd) / 3600);
    this._gpu.sessionStartedAtMs = null;
    this._gpu.baseElapsedSeconds = elapsed;
  }

  /**
   * Synchronize a Studio session snapshot into the shared GPU status model.
   * Passive refreshes NEVER extend an existing `idleDeadlineMs`.
   */
  syncStudioSnapshot(snapshot, { silent = false, allowInitialIdleSeed = false } = {}) {
    if (!snapshot || typeof snapshot !== 'object') return this.getSharedGpuStatus();
    const nowMs = this._nowMs();

    const prevSessionId = this._gpu.sessionId;
    const prevState = this._gpu.sessionState;

    if (typeof snapshot.hourlyUsd === 'number' && Number.isFinite(snapshot.hourlyUsd)) {
      this._gpu.hourlyUsd = snapshot.hourlyUsd;
    }
    if (typeof snapshot.diskMonthlyUsd === 'number' && Number.isFinite(snapshot.diskMonthlyUsd)) {
      this._gpu.diskMonthlyUsd = snapshot.diskMonthlyUsd;
    }
    if (typeof snapshot.maxMinutes === 'number' && Number.isFinite(snapshot.maxMinutes) && snapshot.maxMinutes > 0) {
      this._gpu.maxMinutes = snapshot.maxMinutes;
    }
    if (typeof snapshot.idleSeconds === 'number' && Number.isFinite(snapshot.idleSeconds) && snapshot.idleSeconds > 0) {
      this._idleTimeoutMs = snapshot.idleSeconds * 1000;
    }
    if (typeof snapshot.message === 'string') {
      this._gpu.message = snapshot.message;
    }

    const nextState = typeof snapshot.state === 'string' ? snapshot.state : this._gpu.sessionState;
    const nextSessionId = snapshot.session !== undefined ? snapshot.session : this._gpu.sessionId;
    const isNewSession =
      Boolean(nextSessionId) &&
      (nextSessionId !== prevSessionId || STOPPED_STUDIO_STATES.has(prevState));

    this._gpu.sessionState = nextState;
    this._gpu.sessionId = nextSessionId || null;

    if (ACTIVE_STUDIO_STATES.has(nextState)) {
      if (typeof snapshot.seconds === 'number' && Number.isFinite(snapshot.seconds) && snapshot.seconds >= 0) {
        this._gpu.baseElapsedSeconds = Math.floor(snapshot.seconds);
        this._gpu.sessionStartedAtMs = nowMs;
      } else if (this._gpu.sessionStartedAtMs === null) {
        this._gpu.sessionStartedAtMs = nowMs;
        this._gpu.baseElapsedSeconds = 0;
      }
      this._gpu.stopReason = null;

      if (nextState === 'ready') {
        if (isNewSession || allowInitialIdleSeed || this._gpu.idleDeadlineMs === null) {
          const remainingMs =
            typeof snapshot.remaining === 'number' && Number.isFinite(snapshot.remaining)
              ? Math.max(0, snapshot.remaining * 1000)
              : this._idleTimeoutMs;
          this._gpu.lastActivityAtMs = nowMs - (this._idleTimeoutMs - remainingMs);
          this._gpu.idleDeadlineMs = nowMs + remainingMs;
        } else if (typeof snapshot.remaining === 'number' && Number.isFinite(snapshot.remaining)) {
          // Passive status sync may tighten an earlier backend deadline, NEVER artificially extend it.
          const serverDeadline = nowMs + Math.max(0, snapshot.remaining * 1000);
          if (serverDeadline < this._gpu.idleDeadlineMs) {
            this._gpu.idleDeadlineMs = serverDeadline;
          }
        }
      }
    } else if (STOPPED_STUDIO_STATES.has(nextState)) {
      if (typeof snapshot.seconds === 'number' && Number.isFinite(snapshot.seconds)) {
        this._gpu.frozenElapsedSeconds = Math.max(0, Math.floor(snapshot.seconds));
        this._gpu.baseElapsedSeconds = this._gpu.frozenElapsedSeconds;
      } else if (!STOPPED_STUDIO_STATES.has(prevState)) {
        this._freezeGpuUsage(nowMs);
      }
      if (typeof snapshot.estimatedUsd === 'number' && Number.isFinite(snapshot.estimatedUsd)) {
        this._gpu.frozenEstimatedUsd = roundUsd(snapshot.estimatedUsd);
      } else {
        this._gpu.frozenEstimatedUsd = roundUsd(
          (this._gpu.frozenElapsedSeconds * this._gpu.hourlyUsd) / 3600
        );
      }
      this._gpu.sessionStartedAtMs = null;
      this._gpu.idleDeadlineMs = null;
      // An initial off snapshot (including an older saved record) is not a user stop.
      this._gpu.stopReason = nextState === 'error' ? 'error' : (snapshot.reason || null);

      if (
        !STOPPED_STUDIO_STATES.has(prevState) &&
        this._conn &&
        typeof this._conn.isConnected === 'function' &&
        this._conn.isConnected()
      ) {
        this._conn.disconnect({ cancelActive: true });
      }
    }

    if (!silent) {
      this._emitState();
    }
    return this.getSharedGpuStatus();
  }

  /**
   * Attach an already-initialized editor project directly to the coordinator.
   * Never restarts or disconnects the shared GPU session.
   */
  attachActiveProject({ id, name, isDirty = false, view = WORKSPACE_VIEWS.EDITOR } = {}) {
    this._clearAutoSaveTimer();
    this._projectSwitchEpoch += 1;
    this._activeProjectId = id || null;
    this._activeProjectName = name || null;
    this._hasActiveEditorSession = Boolean(id || this._app);
    this._isDirty = Boolean(isDirty);
    this._saveStatus = SAVE_STATUSES.IDLE;
    this._lastSaveError = null;
    this._lastSavedEditSequence = this._editSequence;
    this._view = view === WORKSPACE_VIEWS.MENU ? WORKSPACE_VIEWS.MENU : WORKSPACE_VIEWS.EDITOR;
    this._emitState();
    return this.getState();
  }

  setUnconfirmedPreviewGuard(guard) {
    this._unconfirmedPreviewGuard = guard || null;
  }

  async _runUnconfirmedPreviewGuard({ reason = 'project_leave' } = {}) {
    const guard =
      this._unconfirmedPreviewGuard ||
      (this._app && this._app.unconfirmedPreviewGuard) ||
      null;
    if (!guard || typeof guard.guardProjectLeave !== 'function') {
      return { ok: true, status: 'no_prompt', appliedLayerIds: [], discardedLayerIds: [] };
    }
    if (typeof guard.hasActionableUnconfirmed === 'function' && !guard.hasActionableUnconfirmed()) {
      return { ok: true, status: 'no_prompt', appliedLayerIds: [], discardedLayerIds: [] };
    }
    return guard.guardProjectLeave({
      reason,
      afterApply: async () => {
        if (this._activeProjectId) {
          return this.flushAutoSave({ trigger: 'preview_guard_apply' });
        }
        return { ok: true };
      },
      action: () => ({ ok: true }),
    });
  }

  /**
   * Return to Main Menu while keeping the active editor canvas intact.
   * When auto-save is enabled, flushes any pending last-stroke auto-save BEFORE switching
   * so the menu immediately reflects the latest thumbnail & `updatedAt`.
   * NEVER disconnects/stops/starts the GPU or Studio session, and NEVER triggers inference.
   */
  async returnToMenu({
    recordActivity = true,
    flushPendingAutoSave = true,
    skipUnconfirmedGuard = false,
  } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed', view: this._view };
    }

    if (!skipUnconfirmedGuard && this._hasActiveEditorSession && this._view === WORKSPACE_VIEWS.EDITOR) {
      const guardRes = await this._runUnconfirmedPreviewGuard({ reason: 'project_leave' });
      if (!guardRes.ok) {
        return {
          ok: false,
          cancelled: guardRes.status === 'cancelled',
          reason: guardRes.reason || guardRes.status,
          error: guardRes.error || null,
          view: this._view,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          saveStatus: this._saveStatus,
        };
      }
    }

    let autoSaveResult = null;
    if (
      flushPendingAutoSave &&
      this._autoSaveEnabled &&
      this._hasActiveEditorSession &&
      this._activeProjectId &&
      (this._isDirty || this._autoSaveTimerId !== null || this._inFlightSavePromise !== null)
    ) {
      autoSaveResult = await this.flushAutoSave({ trigger: 'return_to_menu' });
    }

    const previousView = this._view;
    this._view = WORKSPACE_VIEWS.MENU;

    // Suspend local auto-preview interval timer while browsing the menu so viewing the menu
    // can never start inference, without mutating connectionManager.autoPreviewPaused or disconnecting.
    if (
      this._autoPreview &&
      typeof this._autoPreview.isRunning === 'function' &&
      this._autoPreview.isRunning() &&
      typeof this._autoPreview.stop === 'function'
    ) {
      this._autoPreview.stop();
      this._suspendedAutoPreview = true;
    }

    if (recordActivity) {
      this.recordUserActivity('menu-action');
    }

    this._emit('view:change', {
      from: previousView,
      to: this._view,
      activeProjectId: this._activeProjectId,
      isDirty: this._isDirty,
    });
    this._emitState();

    return {
      ok: true,
      view: this._view,
      activeProjectId: this._activeProjectId,
      hasActiveEditorSession: this._hasActiveEditorSession,
      isDirty: this._isDirty,
      saveStatus: this._saveStatus,
      autoSaveResult,
    };
  }

  /**
   * Resume editing the preserved active project from the Main Menu with zero data loss.
   * NEVER reloads, resets, disconnects, stops, starts, or auto-triggers inference.
   */
  returnToEditor({ recordActivity = true } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed', view: this._view };
    }
    if (!this._hasActiveEditorSession) {
      return { ok: false, reason: 'no_active_project', view: this._view };
    }

    const previousView = this._view;
    this._view = WORKSPACE_VIEWS.EDITOR;

    if (
      this._suspendedAutoPreview &&
      this._autoPreview &&
      typeof this._autoPreview.start === 'function'
    ) {
      this._suspendedAutoPreview = false;
      this._autoPreview.start();
    }

    if (recordActivity) {
      this.recordUserActivity('editor-action');
    }

    this._emit('view:change', {
      from: previousView,
      to: this._view,
      activeProjectId: this._activeProjectId,
      isDirty: this._isDirty,
    });
    this._emitState();

    return {
      ok: true,
      view: this._view,
      projectId: this._activeProjectId,
      projectName: this._activeProjectName,
      isDirty: this._isDirty,
      saveStatus: this._saveStatus,
      projectSwitchEpoch: this._projectSwitchEpoch,
    };
  }

  _serializeCurrentProjectData() {
    if (this._customSerializeProject) {
      return this._customSerializeProject({
        projectId: this._activeProjectId,
        projectName: this._activeProjectName,
      });
    }
    if (this._app) {
      return serializeProject(this._app);
    }
    throw new ProjectLibraryError(
      'SERIALIZE_UNAVAILABLE',
      'No active app or serializeActiveProject callback is configured.'
    );
  }

  captureCurrentThumbnail() {
    if (this._captureThumbnail) {
      return this._captureThumbnail({
        projectId: this._activeProjectId,
        projectName: this._activeProjectName,
      });
    }
    if (this._app) {
      return captureDefaultConfirmedThumbnail(this._app);
    }
    return undefined;
  }

  /**
   * Explicitly save the currently active project back into the browser library.
   * On failure, sets `saveStatus: "failed"` (never `"saved"`), preserves `isDirty`,
   * prior stored snapshot, and active canvas state 100% untouched.
   */
  async saveActiveProject({
    name = undefined,
    projectData = undefined,
    thumbnailDataUrl = undefined,
    recordActivity = false,
  } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed', saveStatus: this._saveStatus };
    }
    if (!this._activeProjectId) {
      return {
        ok: false,
        reason: 'no_active_project',
        saveStatus: this._saveStatus,
        error: { code: 'NO_ACTIVE_PROJECT', message: 'No active project is selected to save.' },
      };
    }

    const res = await this.flushAutoSave({
      trigger: 'manual_save',
      name,
      projectData,
      thumbnailDataUrl,
    });
    if (res.ok && recordActivity) {
      this.recordUserActivity('editor-action');
    }
    return res;
  }

  /**
   * Cancel every in-flight preview/finish request belonging to the previous project
   * WITHOUT disconnecting or stopping the shared GPU connection/Studio VM.
   */
  async _cancelPreviousProjectGeneration() {
    let cancelledCount = 0;

    const tracked = Array.from(this._inFlightRequests.values());
    this._inFlightRequests.clear();
    for (const entry of tracked) {
      if (entry.requestId) {
        this._markCancelledRequestId(entry.requestId);
      }
      cancelledCount += 1;
      if (typeof entry.cancel === 'function') {
        try {
          await entry.cancel();
        } catch {
          // Best-effort cancellation must never block project switch.
        }
      }
    }

    if (this._manualFinish) {
      if (this._manualFinish.activeRequest && this._manualFinish.activeRequest.requestId) {
        this._markCancelledRequestId(this._manualFinish.activeRequest.requestId);
      }
      if (
        (this._manualFinish.activeRequest || this._manualFinish.candidate) &&
        typeof this._manualFinish.cancelCandidate === 'function'
      ) {
        try {
          await this._manualFinish.cancelCandidate();
        } catch {
          // Ignore best-effort cancel errors.
        }
      }
    }

    // Cancel active ConnectionManager generation jobs strictly via stopGeneration(), NEVER disconnect()!
    if (this._conn && typeof this._conn.getActiveJobs === 'function') {
      const activeJobs = this._conn.getActiveJobs();
      if (Array.isArray(activeJobs) && activeJobs.length > 0) {
        for (const job of activeJobs) {
          if (job && job.requestId) {
            this._markCancelledRequestId(job.requestId);
          }
        }
        if (typeof this._conn.stopGeneration === 'function') {
          try {
            const stopRes = await this._conn.stopGeneration();
            if (stopRes && Number.isFinite(stopRes.count)) {
              cancelledCount = Math.max(cancelledCount, stopRes.count);
            }
          } catch {
            // Best-effort cancel.
          }
        }
      }
    }

    if (this._app && this._app.engine && typeof this._app.engine.clearAllPreviews === 'function') {
      this._app.engine.clearAllPreviews();
    }
    if (this._conn && typeof this._conn.clearPreview === 'function') {
      this._conn.clearPreview();
    }

    return cancelledCount;
  }

  _markCancelledRequestId(requestId) {
    if (!requestId) return;
    this._cancelledRequestIds.add(requestId);
    if (this._cancelledRequestIds.size > 512) {
      const oldest = this._cancelledRequestIds.values().next().value;
      this._cancelledRequestIds.delete(oldest);
    }
  }

  async _resolveUnsavedChanges({
    targetProjectId,
    targetProjectName = null,
    onConfirmUnsaved = null,
    unsavedDecision = null,
  } = {}) {
    if (!this._hasActiveEditorSession || !this._isDirty) {
      return { proceed: true, decision: 'clean' };
    }

    let decision = unsavedDecision;
    if (!decision) {
      if (typeof onConfirmUnsaved !== 'function') {
        return {
          proceed: false,
          cancelled: false,
          reason: 'unsaved_confirmation_required',
        };
      }
      try {
        decision = await onConfirmUnsaved({
          activeProjectId: this._activeProjectId,
          activeProjectName: this._activeProjectName,
          targetProjectId,
          targetProjectName,
          options: [UNSAVED_DECISIONS.SAVE, UNSAVED_DECISIONS.DISCARD, UNSAVED_DECISIONS.CANCEL],
        });
      } catch {
        decision = UNSAVED_DECISIONS.CANCEL;
      }
    }

    if (decision === UNSAVED_DECISIONS.CANCEL) {
      return { proceed: false, cancelled: true, reason: 'cancelled_by_user', decision };
    }
    if (decision === UNSAVED_DECISIONS.SAVE) {
      return { proceed: true, decision: UNSAVED_DECISIONS.SAVE };
    }
    if (decision === UNSAVED_DECISIONS.DISCARD) {
      return { proceed: true, decision: UNSAVED_DECISIONS.DISCARD };
    }

    return {
      proceed: false,
      cancelled: true,
      reason: 'cancelled_by_user',
      decision: UNSAVED_DECISIONS.CANCEL,
    };
  }

  /**
   * Switch to `targetId` cleanly while keeping the shared GPU session completely alive.
   *
   * - If `targetId` is already active and `forceReload` is false: resumes editing with zero loss.
   * - If active project has pending edits:
   *     - When explicit `onConfirmUnsaved` or `unsavedDecision` is supplied: honors `"save" | "discard" | "cancel"`.
   *     - Otherwise when `autoSaveEnabled` is true: flushes any pending last-stroke auto-save BEFORE
   *       switching (updating thumbnail + `updatedAt`); if auto-save fails, aborts switch cleanly
   *       without losing artwork!
   * - Validates and pre-decodes target BEFORE mutating live canvas or cancelling active project;
   *   any cancel, save error, or corrupt target leaves active artwork & state 100% intact.
   * - On switch: bumps monotonic `projectSwitchEpoch`, cancels all in-flight preview/finish jobs
   *   from the previous project, clears old previews, loads target WITHOUT disconnect/stop/start/reconnect,
   *   and NEVER auto-triggers inference on load.
   */
  async requestSwitchProject(
    targetId,
    {
      onConfirmUnsaved = null,
      unsavedDecision = null,
      forceReload = false,
      thumbnailDataUrl = undefined,
      skipUnconfirmedGuard = false,
    } = {}
  ) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed' };
    }
    if (typeof targetId !== 'string' || !targetId.trim()) {
      return {
        ok: false,
        reason: 'invalid_target_id',
        error: { code: 'INVALID_PROJECT_ID', message: 'Target project ID must be a non-empty string.' },
      };
    }
    if (this._isSwitching) {
      return { ok: false, reason: 'switch_in_progress' };
    }

    if (!forceReload && this._hasActiveEditorSession && targetId === this._activeProjectId) {
      const resumed = this.returnToEditor({ recordActivity: true });
      return {
        ...resumed,
        resumedActive: true,
        cancelledJobCount: 0,
      };
    }

    if (!skipUnconfirmedGuard && this._hasActiveEditorSession) {
      const guardRes = await this._runUnconfirmedPreviewGuard({ reason: 'project_switch' });
      if (!guardRes.ok) {
        return {
          ok: false,
          cancelled: guardRes.status === 'cancelled',
          reason: guardRes.reason || guardRes.status,
          error: guardRes.error ? { code: guardRes.reason || 'PREVIEW_GUARD_FAILED', message: guardRes.error } : null,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          saveStatus: this._saveStatus,
          view: this._view,
        };
      }
    }

    this._isSwitching = true;
    try {
      // Stop any background debounce timer while resolving switch persistence deterministically
      this._clearAutoSaveTimer();

      const hasExplicitDecision =
        typeof onConfirmUnsaved === 'function' || Boolean(unsavedDecision);

      // Step 1: Flush pending auto-save OR resolve explicit unsaved dialog BEFORE mutating anything
      if (
        this._hasActiveEditorSession &&
        this._activeProjectId &&
        !hasExplicitDecision &&
        this._autoSaveEnabled &&
        (this._isDirty || this._inFlightSavePromise !== null)
      ) {
        const flushRes = await this.flushAutoSave({
          trigger: 'project_switch',
          thumbnailDataUrl,
        });
        if (!flushRes.ok) {
          return {
            ok: false,
            reason: 'save_failed',
            saveStatus: this._saveStatus,
            error: flushRes.error,
            canRetry: true,
            canExportBackup: true,
            activeProjectId: this._activeProjectId,
            isDirty: this._isDirty,
            view: this._view,
          };
        }
      } else {
        const unsavedOutcome = await this._resolveUnsavedChanges({
          targetProjectId: targetId,
          onConfirmUnsaved,
          unsavedDecision,
        });
        if (!unsavedOutcome.proceed) {
          return {
            ok: false,
            cancelled: Boolean(unsavedOutcome.cancelled),
            reason: unsavedOutcome.reason,
            activeProjectId: this._activeProjectId,
            isDirty: this._isDirty,
            saveStatus: this._saveStatus,
            view: this._view,
          };
        }

        if (unsavedOutcome.decision === UNSAVED_DECISIONS.SAVE) {
          const saveRes = await this.flushAutoSave({
            trigger: 'switch_confirm_save',
            thumbnailDataUrl,
          });
          if (!saveRes.ok) {
            return {
              ok: false,
              reason: 'save_failed',
              saveStatus: this._saveStatus,
              error: saveRes.error,
              canRetry: true,
              canExportBackup: true,
              activeProjectId: this._activeProjectId,
              isDirty: this._isDirty,
              view: this._view,
            };
          }
        }
      }

      // Step 2: Fetch and validate target project BEFORE touching active canvas or bumping epoch!
      let targetRecord;
      try {
        targetRecord = await this._library.getProject(targetId);
      } catch (err) {
        const serialized = serializeCoordinatorError(err, 'CORRUPT_PROJECT_RECORD');
        this._lastError = serialized;
        this._emit('project:error', { phase: 'load', projectId: targetId, error: serialized });
        this._emitState();
        return {
          ok: false,
          reason: 'load_failed',
          error: serialized,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          saveStatus: this._saveStatus,
          view: this._view,
        };
      }

      // Step 3: Pre-decode PNGs before mutating live app so corrupt zlib/IDAT leaves active canvas intact!
      if (!this._customLoadProject && this._app) {
        try {
          await decodeValidatedProject(targetRecord.validatedProject, {
            ...(this._decodePng ? { decodePng: this._decodePng } : {}),
          });
        } catch (err) {
          const serialized = serializeCoordinatorError(err, 'PNG_DECODE_FAILED');
          this._lastError = serialized;
          this._emit('project:error', { phase: 'decode', projectId: targetId, error: serialized });
          this._emitState();
          return {
            ok: false,
            reason: 'load_failed',
            error: serialized,
            activeProjectId: this._activeProjectId,
            isDirty: this._isDirty,
            saveStatus: this._saveStatus,
            view: this._view,
          };
        }
      }

      // Step 4: Execute the atomic switch (preserving GPU connection / Studio session 100% alive!)
      const previousProjectId = this._activeProjectId;
      const previousEpoch = this._projectSwitchEpoch;

      this._projectSwitchEpoch += 1;
      const nextEpoch = this._projectSwitchEpoch;
      const cancelledJobCount = await this._cancelPreviousProjectGeneration();

      this._isLoadingProject = true;
      try {
        if (this._customLoadProject) {
          let loadRes;
          try {
            loadRes = await this._customLoadProject(targetRecord, {
              previousProjectId,
              projectSwitchEpoch: nextEpoch,
            });
          } catch (loadErr) {
            const serialized = serializeCoordinatorError(loadErr, 'LOAD_FAILED');
            this._lastError = serialized;
            this._emit('project:error', { phase: 'load', projectId: targetId, error: serialized });
            this._emitState();
            return {
              ok: false,
              reason: 'load_failed',
              error: serialized,
              activeProjectId: this._activeProjectId,
              isDirty: this._isDirty,
              saveStatus: this._saveStatus,
              view: this._view,
            };
          }
          if (loadRes && loadRes.ok === false) {
            const serialized = serializeCoordinatorError(loadRes.error || loadRes, 'LOAD_FAILED');
            this._lastError = serialized;
            this._emit('project:error', { phase: 'load', projectId: targetId, error: serialized });
            this._emitState();
            return {
              ok: false,
              reason: 'load_failed',
              error: serialized,
              activeProjectId: this._activeProjectId,
              isDirty: this._isDirty,
              saveStatus: this._saveStatus,
              view: this._view,
            };
          }
        } else if (this._app) {
          let loadRes;
          try {
            loadRes = await loadProjectIntoApp(this._app, targetRecord.projectJson, {
              ...(this._decodePng ? { decodePng: this._decodePng } : {}),
            });
          } catch (loadErr) {
            const serialized = serializeCoordinatorError(loadErr, 'LOAD_FAILED');
            this._lastError = serialized;
            this._emit('project:error', { phase: 'load', projectId: targetId, error: serialized });
            this._emitState();
            return {
              ok: false,
              reason: 'load_failed',
              error: serialized,
              activeProjectId: this._activeProjectId,
              isDirty: this._isDirty,
              saveStatus: this._saveStatus,
              view: this._view,
            };
          }
          if (!loadRes.ok) {
            const serialized = serializeCoordinatorError(loadRes, 'LOAD_FAILED');
            this._lastError = serialized;
            this._emit('project:error', { phase: 'load', projectId: targetId, error: serialized });
            this._emitState();
            return {
              ok: false,
              reason: 'load_failed',
              error: serialized,
              activeProjectId: this._activeProjectId,
              isDirty: this._isDirty,
              saveStatus: this._saveStatus,
              view: this._view,
            };
          }
        }

        if (this._app) {
          markAutoPreviewClean(this._app);
        } else if (this._autoPreview && typeof this._autoPreview.markLoadedClean === 'function') {
          this._autoPreview.markLoadedClean();
        }
      } finally {
        this._isLoadingProject = false;
      }

      const previousView = this._view;
      this._activeProjectId = targetRecord.id;
      this._activeProjectName = targetRecord.name;
      this._hasActiveEditorSession = true;
      this._isDirty = false;
      this._lastSavedEditSequence = this._editSequence;
      this._saveStatus = SAVE_STATUSES.IDLE;
      this._lastSavedAt = targetRecord.updatedAt || null;
      this._lastSaveError = null;
      this._view = WORKSPACE_VIEWS.EDITOR;
      this._lastError = null;

      if (
        this._suspendedAutoPreview &&
        this._autoPreview &&
        typeof this._autoPreview.start === 'function'
      ) {
        this._suspendedAutoPreview = false;
        this._autoPreview.start();
      }

      this.recordUserActivity('project-open');

      this._emit('project:switched', {
        previousProjectId,
        previousEpoch,
        projectId: targetRecord.id,
        projectName: targetRecord.name,
        projectSwitchEpoch: nextEpoch,
        cancelledJobCount,
      });
      if (previousView !== this._view) {
        this._emit('view:change', {
          from: previousView,
          to: this._view,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
        });
      }
      this._emitState();

      return {
        ok: true,
        projectId: targetRecord.id,
        projectName: targetRecord.name,
        projectSwitchEpoch: nextEpoch,
        projectSwitchGeneration: nextEpoch,
        view: this._view,
        isDirty: this._isDirty,
        saveStatus: this._saveStatus,
        cancelledJobCount,
        resumedActive: false,
      };
    } finally {
      this._isSwitching = false;
    }
  }

  /**
   * Alias for `requestSwitchProject`.
   */
  openProject(targetId, options = {}) {
    return this.requestSwitchProject(targetId, options);
  }

  /**
   * Create a new project in the browser library and open it in the Editor.
   * Works 100% offline when GPU is stopped, auto-flushes current dirty project when enabled,
   * and preserves an active GPU session if connected.
   */
  async createAndOpenProject({
    name,
    projectData,
    thumbnailDataUrl = null,
    id = null,
    onConfirmUnsaved = null,
    unsavedDecision = null,
    skipUnconfirmedGuard = false,
  } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed' };
    }

    if (!skipUnconfirmedGuard && this._hasActiveEditorSession) {
      const guardRes = await this._runUnconfirmedPreviewGuard({ reason: 'project_new' });
      if (!guardRes.ok) {
        return {
          ok: false,
          cancelled: guardRes.status === 'cancelled',
          reason: guardRes.reason || guardRes.status,
          error: guardRes.error ? { code: guardRes.reason || 'PREVIEW_GUARD_FAILED', message: guardRes.error } : null,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          saveStatus: this._saveStatus,
          view: this._view,
        };
      }
    }

    const hasExplicitDecision =
      typeof onConfirmUnsaved === 'function' || Boolean(unsavedDecision);

    if (
      this._hasActiveEditorSession &&
      this._activeProjectId &&
      !hasExplicitDecision &&
      this._autoSaveEnabled &&
      (this._isDirty || this._inFlightSavePromise !== null)
    ) {
      const flushRes = await this.flushAutoSave({ trigger: 'create_new_project' });
      if (!flushRes.ok) {
        return {
          ok: false,
          reason: 'save_failed',
          saveStatus: this._saveStatus,
          error: flushRes.error,
          canRetry: true,
          canExportBackup: true,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          view: this._view,
        };
      }
    } else {
      const unsavedOutcome = await this._resolveUnsavedChanges({
        targetProjectId: id || '__new__',
        targetProjectName: name || null,
        onConfirmUnsaved,
        unsavedDecision,
      });
      if (!unsavedOutcome.proceed) {
        return {
          ok: false,
          cancelled: Boolean(unsavedOutcome.cancelled),
          reason: unsavedOutcome.reason,
          activeProjectId: this._activeProjectId,
          isDirty: this._isDirty,
          saveStatus: this._saveStatus,
          view: this._view,
        };
      }

      if (unsavedOutcome.decision === UNSAVED_DECISIONS.SAVE) {
        const saveRes = await this.flushAutoSave({ trigger: 'create_confirm_save' });
        if (!saveRes.ok) {
          return {
            ok: false,
            reason: 'save_failed',
            saveStatus: this._saveStatus,
            error: saveRes.error,
            canRetry: true,
            canExportBackup: true,
            activeProjectId: this._activeProjectId,
            isDirty: this._isDirty,
            view: this._view,
          };
        }
      }
    }

    let created;
    try {
      created = await this._library.createProject({
        id,
        name,
        projectData,
        thumbnailDataUrl,
      });
    } catch (err) {
      const serialized = serializeCoordinatorError(err, 'CREATE_FAILED');
      this._lastError = serialized;
      this._emit('project:error', { phase: 'create', error: serialized });
      this._emitState();
      return { ok: false, reason: 'create_failed', error: serialized };
    }

    const switchRes = await this.requestSwitchProject(created.id, {
      unsavedDecision: UNSAVED_DECISIONS.DISCARD,
    });
    return {
      ...switchRes,
      project: created,
    };
  }

  // --- Offline-Safe Library Operations Coordinated With Menu State ---

  async listProjects(options = {}) {
    return this._library.listProjects(options);
  }

  // Both saves and renames read and replace a complete record. Preserve their order so
  // overlapping writes cannot restore an older title or overwrite the most recent stroke.
  _queueLibraryWrite(write) {
    const result = this._libraryWrites.then(write);
    // The caller handles the error. A failed write must not block subsequent writes.
    this._libraryWrites = result.catch(() => {});
    return result;
  }

  async renameProject(projectId, newName) {
    const updated = await this._queueLibraryWrite(() => this._library.renameProject(projectId, newName));
    if (projectId === this._activeProjectId) {
      this._activeProjectName = updated.name;
    }
    this.recordUserActivity('menu-action');
    this._emitState();
    return updated;
  }

  async prepareDeleteConfirmation(projectId) {
    return this._library.prepareDeleteConfirmation(projectId);
  }

  async deleteProject(projectId, options = {}) {
    const result = await this._library.deleteProject(projectId, options);
    if (result.deleted && projectId === this._activeProjectId) {
      this._clearAutoSaveTimer();
      this._projectSwitchEpoch += 1;
      await this._cancelPreviousProjectGeneration();
      this._activeProjectId = null;
      this._activeProjectName = null;
      this._hasActiveEditorSession = false;
      this._isDirty = false;
      this._saveStatus = SAVE_STATUSES.IDLE;
      this._lastSaveError = null;
      this._view = WORKSPACE_VIEWS.MENU;
    }
    if (result.deleted) {
      this.recordUserActivity('menu-action');
      this._emitState();
    }
    return result;
  }

  // --- Cross-Project Stale Response Guard (Identical Layer ID Isolation) ---

  createGenerationGuard({ layerId = null, editRevision = null, requestId = null } = {}) {
    return Object.freeze({
      epoch: this._projectSwitchEpoch,
      projectSwitchGeneration: this._projectSwitchEpoch,
      projectId: this._activeProjectId,
      documentEpoch: this._getDocumentEpoch(),
      layerId,
      editRevision,
      requestId,
    });
  }

  trackInFlightRequest({
    requestId,
    projectId = this._activeProjectId,
    epoch = this._projectSwitchEpoch,
    layerId = null,
    editRevision = null,
    kind = 'preview',
    cancel = null,
  } = {}) {
    const key = requestId || `req_${epoch}_${Date.now()}_${Math.random().toString(16).slice(2, 8)}`;
    const entry = {
      requestId: key,
      projectId,
      epoch,
      layerId,
      editRevision,
      kind,
      cancel,
      startedAtMs: this._nowMs(),
    };
    this._inFlightRequests.set(key, entry);
    return {
      guard: Object.freeze({
        epoch,
        projectSwitchGeneration: epoch,
        projectId,
        documentEpoch: this._getDocumentEpoch(),
        layerId,
        editRevision,
        requestId: key,
      }),
      untrack: () => {
        this._inFlightRequests.delete(key);
      },
    };
  }

  isResultValidForActiveProject(epoch, projectId, options = {}) {
    return this.checkResultForActiveProject(epoch, projectId, options).valid;
  }

  checkResultForActiveProject(
    epoch,
    projectId,
    { requestId = null, documentEpoch = undefined, layerId = null, editRevision = undefined } = {}
  ) {
    if (this._destroyed) {
      return { valid: false, reason: 'destroyed' };
    }
    if (!Number.isInteger(epoch) || epoch !== this._projectSwitchEpoch) {
      return { valid: false, reason: 'stale_project_epoch' };
    }
    if (typeof projectId !== 'string' || !projectId || projectId !== this._activeProjectId) {
      return { valid: false, reason: 'stale_project_id' };
    }
    if (requestId && this._cancelledRequestIds.has(requestId)) {
      return { valid: false, reason: 'cancelled_on_switch' };
    }
    if (documentEpoch !== undefined && documentEpoch !== this._getDocumentEpoch()) {
      return { valid: false, reason: 'stale_document_epoch' };
    }
    if (layerId !== null && this._app && this._app.layerStore) {
      const layer = this._app.layerStore.getLayer(layerId);
      if (!layer) {
        return { valid: false, reason: 'layer_not_found' };
      }
      if (editRevision !== undefined && editRevision !== null && layer.editRevision !== editRevision) {
        return { valid: false, reason: 'stale_revision' };
      }
    }
    return { valid: true, reason: null };
  }

  applyPreviewIfValid({
    epoch,
    projectId,
    layerId,
    editRevision,
    previewSource,
    requestId = null,
    documentEpoch = undefined,
    apply = null,
  } = {}) {
    const check = this.checkResultForActiveProject(epoch, projectId, {
      requestId,
      documentEpoch,
      layerId,
      editRevision,
    });

    if (!check.valid) {
      this._discardedCrossProjectResults += 1;
      const discardInfo = {
        reason: check.reason,
        epoch,
        projectId,
        layerId,
        editRevision,
        requestId,
        activeProjectId: this._activeProjectId,
        activeEpoch: this._projectSwitchEpoch,
        discardedCrossProjectResults: this._discardedCrossProjectResults,
      };
      if (this._onStaleResultDiscarded) {
        this._onStaleResultDiscarded(discardInfo);
      }
      this._emit('stale:cross_project_discarded', discardInfo);
      return { accepted: false, ...discardInfo };
    }

    if (typeof apply === 'function') {
      const applied = apply({ layerId, editRevision, previewSource, requestId });
      return { accepted: true, epoch, projectId, layerId, editRevision, requestId, applied };
    }

    if (this._app && this._app.engine && typeof this._app.engine.applyLayerPreview === 'function') {
      return this._app.engine.applyLayerPreview(layerId, editRevision, previewSource, {
        documentEpoch: documentEpoch !== undefined ? documentEpoch : this._getDocumentEpoch(),
        requestId,
      });
    }

    return { accepted: true, epoch, projectId, layerId, editRevision, requestId };
  }

  // --- Idle Timer, Passive Health Polling, and Shared Manual/Auto Stop Discipline ---

  recordUserActivity(source = 'menu-action') {
    if (this._destroyed) {
      return { extended: false, reason: 'destroyed' };
    }
    if (!USER_ACTIVITY_SOURCES.has(source)) {
      return { extended: false, reason: 'invalid_activity_source' };
    }

    const nowMs = this._nowMs();
    if (!this._isGpuSessionActive()) {
      return { extended: false, reason: 'session_not_active', source };
    }

    const expiredReason = this._detectSessionExpiration(nowMs);
    if (expiredReason) {
      void this.stopGpuSession({ reason: expiredReason });
      return { extended: false, autoStopped: true, reason: expiredReason, source };
    }

    this._gpu.lastActivityAtMs = nowMs;
    this._gpu.lastActivitySource = source;
    if (this._gpu.sessionState === 'ready' || !this._studio) {
      this._gpu.idleDeadlineMs = nowMs + this._idleTimeoutMs;
    }

    if (
      this._studio &&
      this._gpu.sessionState === 'ready' &&
      typeof this._studio.reportActivity === 'function' &&
      nowMs - this._gpu.lastActivityForwardedAtMs >= this._activityThrottleMs
    ) {
      this._gpu.lastActivityForwardedAtMs = nowMs;
      try {
        void Promise.resolve(this._studio.reportActivity(source));
      } catch {
        // Never disrupt menu/editor interaction on activity telemetry errors.
      }
    }

    this._emitState();
    return {
      extended: true,
      source,
      lastActivityAtMs: nowMs,
      idleDeadlineMs: this._gpu.idleDeadlineMs,
      idleRemainingMs:
        this._gpu.idleDeadlineMs !== null ? Math.max(0, this._gpu.idleDeadlineMs - nowMs) : null,
    };
  }

  async recordHealthPoll(snapshot = null) {
    if (this._destroyed) {
      return { extended: false, autoStopped: false, reason: 'destroyed' };
    }

    const nowMs = this._nowMs();
    this._gpu.lastHealthPollAtMs = nowMs;
    this._gpu.healthPollCount += 1;

    if (snapshot && typeof snapshot === 'object') {
      this.syncStudioSnapshot(snapshot, { silent: true });
    }

    const expiration = await this.checkIdleTimeout();
    if (!expiration.autoStopped) {
      this._emitState();
    }

    return {
      extended: false,
      autoStopped: expiration.autoStopped,
      reason: expiration.reason || null,
      idleDeadlineMs: this._gpu.idleDeadlineMs,
      idleRemainingMs:
        this._gpu.idleDeadlineMs !== null ? Math.max(0, this._gpu.idleDeadlineMs - nowMs) : null,
      healthPollCount: this._gpu.healthPollCount,
    };
  }

  _detectSessionExpiration(nowMs = this._nowMs()) {
    if (!this._isGpuSessionActive()) return null;
    if (this._gpu.idleDeadlineMs !== null && nowMs >= this._gpu.idleDeadlineMs) {
      return 'idle';
    }
    if (
      this._gpu.maxMinutes !== null &&
      this._computeCurrentElapsedSeconds(nowMs) >= this._gpu.maxMinutes * 60
    ) {
      return 'limit';
    }
    return null;
  }

  async checkIdleTimeout() {
    if (this._destroyed) {
      return { autoStopped: false, reason: 'destroyed' };
    }
    const nowMs = this._nowMs();
    const expiredReason = this._detectSessionExpiration(nowMs);
    if (!expiredReason) {
      return { autoStopped: false, reason: null };
    }
    await this.stopGpuSession({ reason: expiredReason });
    return { autoStopped: true, reason: expiredReason };
  }

  async stopGpuSession({ reason = 'manual' } = {}) {
    if (this._destroyed) {
      return { ok: false, reason: 'destroyed' };
    }

    const nowMs = this._nowMs();
    const wasActive = this._isGpuSessionActive();
    const resolvedReason =
      reason === 'idle' || reason === 'limit' || reason === 'error' ? reason : 'manual';

    if (wasActive) {
      this._freezeGpuUsage(nowMs);
    }

    this._gpu.sessionState = 'off';
    this._gpu.sessionId = null;
    this._gpu.idleDeadlineMs = null;
    this._gpu.stopReason = resolvedReason;

    if (
      this._conn &&
      typeof this._conn.disconnect === 'function' &&
      this._conn.connectionState !== CONNECTION_STATES.DISCONNECTED
    ) {
      this._conn.disconnect({ cancelActive: true });
    }

    await this._cancelPreviousProjectGeneration();

    if (this._studio && typeof this._studio.stop === 'function') {
      try {
        const stopSnap = await this._studio.stop({ reason: resolvedReason });
        if (stopSnap && typeof stopSnap === 'object') {
          this.syncStudioSnapshot(stopSnap, { silent: true });
        }
      } catch (err) {
        this._gpu.message = err && err.message ? String(err.message) : 'Failed to stop GPU session.';
      }
    }

    this._gpu.sessionState = 'off';
    this._gpu.sessionId = null;
    this._gpu.idleDeadlineMs = null;
    this._gpu.stopReason = resolvedReason;

    const status = this.getSharedGpuStatus();
    this._emit('gpu:stopped', { reason: resolvedReason, gpu: status });
    this._emitState();

    return {
      ok: true,
      stopped: true,
      reason: resolvedReason,
      gpu: status,
    };
  }

  async startGpuSession({ confirmed = false } = {}) {
    if (!confirmed) {
      return { ok: false, reason: 'confirmation_required', gpu: this.getSharedGpuStatus() };
    }
    if (this._studio && typeof this._studio.start === 'function') {
      const snap = await this._studio.start();
      if (snap && typeof snap === 'object') {
        this.syncStudioSnapshot(snap);
      }
      return { ok: true, gpu: this.getSharedGpuStatus() };
    }
    if (this._conn && typeof this._conn.connect === 'function') {
      const res = await this._conn.connect();
      return { ok: Boolean(res && res.ok), result: res, gpu: this.getSharedGpuStatus() };
    }
    return { ok: false, reason: 'no_gpu_controller', gpu: this.getSharedGpuStatus() };
  }

  getSharedGpuStatus() {
    const nowMs = this._nowMs();
    const isConnected = Boolean(
      this._conn && typeof this._conn.isConnected === 'function' && this._conn.isConnected()
    );
    const isGeneratable = Boolean(
      this._conn && typeof this._conn.isGeneratable === 'function' && this._conn.isGeneratable()
    );
    const connectionState = this._conn ? this._conn.connectionState : CONNECTION_STATES.DISCONNECTED;
    const serverStatus = this._conn ? this._conn.serverStatus : null;
    const isRunning = this._isGpuSessionActive();
    const isStopped = !isRunning && !isConnected;
    const elapsedSeconds = this._computeCurrentElapsedSeconds(nowMs);
    const estimatedUsd = isRunning
      ? roundUsd((elapsedSeconds * this._gpu.hourlyUsd) / 3600)
      : this._gpu.frozenEstimatedUsd;
    const idleRemainingMs =
      isRunning && this._gpu.idleDeadlineMs !== null
        ? Math.max(0, this._gpu.idleDeadlineMs - nowMs)
        : null;
    const maxRemainingSeconds =
      isRunning && this._gpu.maxMinutes !== null
        ? Math.max(0, this._gpu.maxMinutes * 60 - elapsedSeconds)
        : null;

    return {
      sessionState: this._gpu.sessionState,
      sessionId: this._gpu.sessionId,
      connectionState,
      serverStatus,
      isConnected,
      isGeneratable,
      isRunning,
      isStopped,
      canStop: isRunning || isConnected,
      elapsedSeconds,
      formattedElapsed: formatDurationSeconds(elapsedSeconds),
      estimatedUsd,
      hourlyUsd: this._gpu.hourlyUsd,
      diskMonthlyUsd: this._gpu.diskMonthlyUsd,
      idleTimeoutMs: this._idleTimeoutMs,
      idleDeadlineMs: this._gpu.idleDeadlineMs,
      idleRemainingMs,
      idleRemainingSeconds: idleRemainingMs !== null ? Math.ceil(idleRemainingMs / 1000) : null,
      maxMinutes: this._gpu.maxMinutes,
      maxRemainingSeconds,
      stopReason: this._gpu.stopReason,
      lastActivityAtMs: this._gpu.lastActivityAtMs,
      lastActivitySource: this._gpu.lastActivitySource,
      lastHealthPollAtMs: this._gpu.lastHealthPollAtMs,
      healthPollCount: this._gpu.healthPollCount,
      message: this._gpu.message,
    };
  }

  getMenuViewState() {
    return {
      view: WORKSPACE_VIEWS.MENU,
      isVisible: this._view === WORKSPACE_VIEWS.MENU,
      activeProjectId: this._activeProjectId,
      activeProjectName: this._activeProjectName,
      canReturnToEditor: this._hasActiveEditorSession,
      hasUnsavedChanges: this._isDirty,
      saveStatus: this._saveStatus,
      lastSavedAt: this._lastSavedAt,
      lastSaveError: this.lastSaveError,
      gpu: this.getSharedGpuStatus(),
      lastError: this.lastError,
    };
  }

  getEditorViewState() {
    return {
      view: WORKSPACE_VIEWS.EDITOR,
      isVisible: this._view === WORKSPACE_VIEWS.EDITOR,
      activeProjectId: this._activeProjectId,
      activeProjectName: this._activeProjectName,
      hasActiveEditorSession: this._hasActiveEditorSession,
      isDirty: this._isDirty,
      saveStatus: this._saveStatus,
      lastSavedAt: this._lastSavedAt,
      lastSaveError: this.lastSaveError,
      hasPendingAutoSave: this.hasPendingAutoSave,
      projectSwitchEpoch: this._projectSwitchEpoch,
      projectSwitchGeneration: this._projectSwitchEpoch,
      gpu: this.getSharedGpuStatus(),
      lastError: this.lastError,
    };
  }

  getState() {
    return {
      view: this._view,
      activeProjectId: this._activeProjectId,
      activeProjectName: this._activeProjectName,
      hasActiveEditorSession: this._hasActiveEditorSession,
      isDirty: this._isDirty,
      saveStatus: this._saveStatus,
      lastSavedAt: this._lastSavedAt,
      lastSaveError: this.lastSaveError,
      hasPendingAutoSave: this.hasPendingAutoSave,
      autoSaveEnabled: this._autoSaveEnabled,
      autoSaveCount: this._autoSaveCount,
      projectSwitchEpoch: this._projectSwitchEpoch,
      projectSwitchGeneration: this._projectSwitchEpoch,
      isSwitching: this._isSwitching,
      inFlightCount: this._inFlightRequests.size,
      discardedCrossProjectResults: this._discardedCrossProjectResults,
      gpu: this.getSharedGpuStatus(),
      lastError: this.lastError,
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

  /**
   * Tear down coordinator subscriptions & debounce timers WITHOUT tearing down the shared GPU connection.
   */
  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this._clearAutoSaveTimer();
    for (const unsub of this._unsubs) {
      unsub();
    }
    this._unsubs = [];
    this._inFlightRequests.clear();
    this._listeners.clear();
  }
}
