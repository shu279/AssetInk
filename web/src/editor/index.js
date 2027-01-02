/**
 * Entry point for AssetInk Editor connection, auto-preview, lasso, and manual finish modules
 * (Issues #10, #12, and #13).
 */

import { ConnectionManager } from './connectionManager.js';
import {
  GenerationSettingsStore,
  DEFAULT_PREVIEW_MODE,
} from './generationSettingsStore.js';
import { AutoPreviewScheduler } from './autoPreviewScheduler.js';
import {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
} from './streamPreviewController.js';
import { LassoTool, mountLassoToolButton } from './lassoTool.js';
import { ManualFinishController } from './manualFinishController.js';
import { PromptSuggestionController } from './promptSuggestionController.js';
import { isPromptSuggestionsSupported } from '../canvas/palettePanel.js';
import { mountStudio } from './studioSession.js';
import { mountEditorPanels } from './connectionPanel.js';

export {
  ConnectionManager,
  CONNECTION_STATES,
  STORAGE_KEY,
  DEFAULT_SERVERS,
  decodeBase64PngToCanvas,
} from './connectionManager.js';
export {
  GenerationSettingsStore,
  FALLBACK_MODE_CONFIG,
  HARD_STRENGTH_MIN,
  HARD_STRENGTH_MAX,
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
  VALID_PREVIEW_MODES,
  DEFAULT_PREVIEW_MODE,
} from './generationSettingsStore.js';
export {
  AutoPreviewScheduler,
  DEFAULT_INTERVAL_MS,
  computeLayerSettingsFingerprint,
  computePercentile,
  summarizeTimingSeries,
} from './autoPreviewScheduler.js';
export {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
  STREAM_CONDITION_ALIASES,
  STREAM_PHASES,
  normalizePreviewMode,
  evaluateStreamDiffusionCompatibility,
} from './streamPreviewController.js';
export {
  LassoTool,
  SELECTION_MODES,
  mountLassoToolButton,
  computeMarqueeRect,
  rasterizeRectToBinaryMask,
  rasterizePolygonToBinaryMask,
  canonicalizeBinaryMaskCanvas,
  cloneMaskCanvas,
} from './lassoTool.js';
export {
  ManualFinishController,
  FINISH_SCOPES,
  COMPARE_MODES,
  createBeforeAfterCommitSample,
} from './manualFinishController.js';
export { mountEditorPanels } from './connectionPanel.js';
export {
  PromptSuggestionController,
  VALID_FIELD_KINDS,
  PROMPT_SUGGESTION_STATUS,
  PROMPT_SUGGESTION_MESSAGES,
  DEFAULT_SUGGESTION_CONFIG,
  containsJapaneseText,
  detectPromptLanguage,
  splitPromptClauses,
  normalizeSuggestionClause,
  hasSuggestionPhrase,
  appendSuggestionText,
  sanitizeSuggestionList,
} from './promptSuggestionController.js';
export { isPromptSuggestionsSupported } from '../canvas/palettePanel.js';
export {
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
  UNSAVED_DECISIONS,
  SAVE_STATUSES,
  USER_ACTIVITY_SOURCES,
  DEFAULT_IDLE_TIMEOUT_MS,
  DEFAULT_AUTO_SAVE_DEBOUNCE_MS,
} from './projectSessionCoordinator.js';
export {
  createUnconfirmedPreviewGuard,
  GUARD_DECISIONS,
  GUARD_REASONS,
} from './unconfirmedPreviewGuard.js';

function parseDurationTextToSeconds(text) {
  const match = String(text || '').match(/(\d{2,}):(\d{2}):(\d{2})/);
  if (!match) return null;
  const h = Number(match[1]);
  const m = Number(match[2]);
  const s = Number(match[3]);
  if (!Number.isFinite(h) || !Number.isFinite(m) || !Number.isFinite(s)) return null;
  return h * 3600 + m * 60 + s;
}

function parseUsdText(text) {
  const match = String(text || '').match(/\$([0-9]+(?:\.[0-9]+)?)/);
  if (!match) return null;
  const parsed = Number(match[1]);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Sync the local Studio widget with the project library. Keep the reason code
 * separate from the human-readable status, which can change independently.
 */
export function createStudioSessionBridge({ panelEl }) {
  const listeners = new Set();
  let observer = null;
  let lastKey = '';
  let destroyed = false;

  function findBox() {
    if (!panelEl || typeof panelEl.querySelector !== 'function') return null;
    return panelEl.querySelector('#studio-session');
  }

  function readSnapshot() {
    const box = findBox();
    if (!box || box.hidden) return null;
    const phase = (box.dataset && box.dataset.phase) || box.getAttribute('data-phase') || '';
    if (!phase) return null;

    const timeEl = box.querySelector('[data-time]');
    const costEl = box.querySelector('[data-cost]');
    const noteEl = box.querySelector('[data-note]');
    const stateEl = box.querySelector('[data-state]');
    const seconds = parseDurationTextToSeconds(timeEl ? timeEl.textContent : '');
    const estimatedUsd = parseUsdText(costEl ? costEl.textContent : '');
    const message = noteEl ? String(noteEl.textContent || '').trim() : '';
    const stateLabel = stateEl ? String(stateEl.textContent || '').trim() : '';

    let sessionId = null;
    if (phase !== 'off' && phase !== 'error') {
      try {
        sessionId =
          (typeof window !== 'undefined' &&
            window.sessionStorage &&
            window.sessionStorage.getItem('assetink.studio.session')) ||
          'studio-local';
      } catch {
        sessionId = 'studio-local';
      }
    }

    return {
      state: phase,
      session: sessionId,
      reason: box.dataset?.stopReason || '',
      ...(seconds !== null ? { seconds } : {}),
      ...(estimatedUsd !== null ? { estimatedUsd } : {}),
      message,
      stateLabel,
    };
  }

  function notifyIfChanged() {
    if (destroyed) return;
    const snap = readSnapshot();
    const nextKey = snap ? JSON.stringify(snap) : '';
    if (nextKey === lastKey) return;
    lastKey = nextKey;
    if (!snap) return;
    for (const fn of listeners) {
      fn(snap);
    }
  }

  const box = findBox();
  if (box && typeof MutationObserver === 'function') {
    try {
      observer = new MutationObserver(() => notifyIfChanged());
      observer.observe(box, {
        attributes: true,
        attributeFilter: ['hidden', 'data-phase', 'data-stop-reason'],
        childList: true,
        subtree: true,
        characterData: true,
      });
    } catch {
      observer = null;
    }
  }

  return {
    isAvailable: () => Boolean(readSnapshot()),
    getState: () => readSnapshot(),
    subscribe(listener) {
      if (typeof listener !== 'function') return () => {};
      listeners.add(listener);
      const current = readSnapshot();
      if (current) listener(current);
      return () => {
        listeners.delete(listener);
      };
    },
    stop({ reason = 'manual' } = {}) {
      const currentBox = findBox();
      if (currentBox && !currentBox.hidden) {
        const stopBtn = currentBox.querySelector('#studio-stop');
        if (stopBtn && !stopBtn.hidden && !stopBtn.disabled) {
          if (typeof stopBtn.onclick === 'function') {
            stopBtn.onclick();
          } else if (typeof stopBtn.click === 'function') {
            stopBtn.click();
          }
        }
      }
      return {
        state: 'off',
        session: null,
        reason,
      };
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (observer) {
        observer.disconnect();
        observer = null;
      }
      listeners.clear();
    },
  };
}

/**
 * Initialize ConnectionManager, AutoPreviewScheduler, LassoTool, ManualFinishController,
 * and mount toolRail, topbar, and generation UI panels.
 */
export function initEditorConnection(app, options = {}) {
  const root = options.root || (typeof document !== 'undefined' ? document : null);
  const paletteStore = app.paletteStore || (app.engine ? app.engine.paletteStore : null);

  const generationSettings =
    options.generationSettings || new GenerationSettingsStore();

  const manager = new ConnectionManager({
    ...options,
    engine: app.engine,
    layerStore: app.layerStore,
    generationSettings,
  });

  const autoStartEnabled = options.autoStartAutoPreview !== false;
  const initialPreviewMode =
    typeof generationSettings.getPreviewMode === 'function'
      ? generationSettings.getPreviewMode()
      : DEFAULT_PREVIEW_MODE;

  const autoPreview = new AutoPreviewScheduler({
    engine: app.engine,
    layerStore: app.layerStore,
    paletteStore,
    connectionManager: manager,
    generationSettings,
    intervalMs: options.autoPreviewIntervalMs,
    ...(options.nowMs ? { nowMs: options.nowMs } : {}),
    ...(options.scheduleInterval ? { scheduleInterval: options.scheduleInterval } : {}),
    ...(options.clearIntervalFn ? { clearIntervalFn: options.clearIntervalFn } : {}),
    ...(options.decodePng ? { decodePng: options.decodePng } : {}),
    autoStart: autoStartEnabled && initialPreviewMode === DEFAULT_PREVIEW_MODE,
  });

  const lassoTool = new LassoTool({
    engine: app.engine,
    layerStore: app.layerStore,
    root,
  });

  const manualFinish = new ManualFinishController({
    engine: app.engine,
    layerStore: app.layerStore,
    paletteStore,
    connectionManager: manager,
    generationSettings,
    lassoTool,
  });

  const streamPreview = new StreamPreviewController({
    engine: app.engine,
    layerStore: app.layerStore,
    paletteStore,
    connectionManager: manager,
    generationSettings,
    manualFinishController: manualFinish,
    projectSessionCoordinator: options.projectSessionCoordinator || null,
    bindEngineStrokeEvents: true,
    getProjectContext: () => {
      const ps = options.projectSessionCoordinator || app.projectSession || null;
      if (!ps) {
        return { projectId: null, projectSwitchEpoch: 0, view: 'editor' };
      }
      return {
        projectId: ps.activeProjectId ?? null,
        projectSwitchEpoch: Number.isInteger(ps.projectSwitchEpoch) ? ps.projectSwitchEpoch : 0,
        view: ps.view || 'editor',
      };
    },
    mode: initialPreviewMode,
    pollIntervalMs: options.autoPreviewIntervalMs,
    ...(options.nowMs ? { nowMs: options.nowMs } : {}),
    ...(options.scheduleInterval ? { scheduleInterval: options.scheduleInterval } : {}),
    ...(options.clearIntervalFn ? { clearIntervalFn: options.clearIntervalFn } : {}),
    ...(options.scheduleTimeout ? { scheduleTimeout: options.scheduleTimeout } : {}),
    ...(options.clearTimeoutFn ? { clearTimeoutFn: options.clearTimeoutFn } : {}),
    ...(options.decodePng ? { decodePng: options.decodePng } : {}),
    ...(options.streamPreviewOptions || {}),
    autoStart: false,
  });

  const initialDispatchOnResume = Boolean(autoPreview._dispatchOnResume);
  const initialDispatchCoalesced = Boolean(autoPreview._dispatchCoalescedOnSettle);
  let resumeAutoPreviewOnPollMode = autoStartEnabled;
  let destroyed = false;
  let localSuggestionResetEpoch = 0;

  const getSuggestionProjectContext = () => {
    const ps = options.projectSessionCoordinator || app.projectSession || null;
    const psEpoch =
      ps && Number.isInteger(ps.projectSwitchEpoch) ? ps.projectSwitchEpoch : 0;
    return {
      projectId: ps ? ps.activeProjectId ?? null : null,
      projectSwitchEpoch: psEpoch * 100000 + localSuggestionResetEpoch,
    };
  };

  const getSuggestionConnectionState = () => {
    const selected = manager.getSelectedServer();
    const caps = manager.capabilities || null;
    const supported = isPromptSuggestionsSupported(caps);
    return {
      connected: manager.isConnected(),
      serverUrl: selected && typeof selected.url === 'string' ? selected.url : null,
      capabilities: caps
        ? {
            ...caps,
            features: {
              ...(caps.features && typeof caps.features === 'object' ? caps.features : {}),
              prompt_suggestions: supported,
            },
            prompt_suggestions: {
              ...(caps.prompt_suggestions && typeof caps.prompt_suggestions === 'object'
                ? caps.prompt_suggestions
                : {}),
              supported,
            },
          }
        : {
            features: { prompt_suggestions: false },
            prompt_suggestions: { supported: false },
          },
      connectionEpoch: manager.getConnectionEpoch(),
    };
  };

  const promptSuggestionOpts = options.promptSuggestionOptions || {};
  const promptSuggestions =
    options.promptSuggestions ||
    new PromptSuggestionController({
      fetchImpl: promptSuggestionOpts.fetchImpl || options.fetchImpl || null,
      connectionManager: manager,
      getConnectionState: getSuggestionConnectionState,
      getProjectContext: getSuggestionProjectContext,
      getAutoPreviewEnabled: () => !manager.isAutoPreviewPaused(),
      onHoldAutoPreview: ({ reason }) => {
        if (destroyed) return;
        if (autoPreview && typeof autoPreview.setInputSuggestionHold === 'function') {
          autoPreview.setInputSuggestionHold(true, { reason });
        }
      },
      onReleaseAutoPreview: ({ reason, shouldResumeAutoPreview }) => {
        if (destroyed) return;
        if (autoPreview && typeof autoPreview.setInputSuggestionHold === 'function') {
          autoPreview.setInputSuggestionHold(false, {
            reason,
            shouldResumeAutoPreview,
          });
        }
      },
      ...(options.nowMs ? { nowMs: options.nowMs } : {}),
      ...(options.scheduleTimeout ? { setTimeoutFn: options.scheduleTimeout } : {}),
      ...(options.clearTimeoutFn ? { clearTimeoutFn: options.clearTimeoutFn } : {}),
      ...promptSuggestionOpts,
    });

  const handleSuggestionProjectReset = () => {
    if (destroyed) return;
    localSuggestionResetEpoch += 1;
    const proj = getSuggestionProjectContext();
    promptSuggestions.handleProjectSwitch(proj.projectId, proj.projectSwitchEpoch);
    if (autoPreview && typeof autoPreview.setInputSuggestionHold === 'function') {
      autoPreview.setInputSuggestionHold(false, {
        reason: 'project_switch',
        shouldResumeAutoPreview: false,
      });
    }
  };

  const onDrawResume = () => {
    if (destroyed) return;
    promptSuggestions.handleDrawResume();
  };

  const unsubAutoPreviewUserChange = manager.on('autoPreview:change', ({ paused }) => {
    if (destroyed) return;
    promptSuggestions.notifyUserAutoPreviewChanged(!paused);
  });
  const unsubSuggestDisconnect = manager.on('disconnect', () => {
    if (destroyed) return;
    promptSuggestions.handleDisconnect();
    if (autoPreview && typeof autoPreview.setInputSuggestionHold === 'function') {
      autoPreview.setInputSuggestionHold(false, {
        reason: 'disconnect',
        shouldResumeAutoPreview: false,
      });
    }
  });
  const unsubSuggestConnError = manager.on('connection:error', () => {
    if (destroyed) return;
    promptSuggestions.handleDisconnect();
    if (autoPreview && typeof autoPreview.setInputSuggestionHold === 'function') {
      autoPreview.setInputSuggestionHold(false, {
        reason: 'disconnect',
        shouldResumeAutoPreview: false,
      });
    }
  });
  const unsubStrokeStart =
    app.engine && typeof app.engine.on === 'function'
      ? app.engine.on('stroke:start', onDrawResume)
      : () => {};
  const unsubFillCommit =
    app.engine && typeof app.engine.on === 'function'
      ? app.engine.on('fill:commit', onDrawResume)
      : () => {};
  const unsubTransformStart =
    app.engine && typeof app.engine.on === 'function'
      ? app.engine.on('transform:start', onDrawResume)
      : () => {};
  const displayCanvasEl = app.engine && app.engine.displayCanvas ? app.engine.displayCanvas : null;
  if (displayCanvasEl && typeof displayCanvasEl.addEventListener === 'function') {
    displayCanvasEl.addEventListener('pointerdown', onDrawResume);
  }
  const unsubLayerResetSuggest =
    app.layerStore && typeof app.layerStore.subscribe === 'function'
      ? app.layerStore.subscribe((event) => {
          if (event && event.type === 'document:reset') {
            handleSuggestionProjectReset();
          }
        })
      : () => {};
  const unsubPaletteRestoreSuggest =
    paletteStore && typeof paletteStore.subscribe === 'function'
      ? paletteStore.subscribe((event) => {
          if (event && event.type === 'palette:restore') {
            handleSuggestionProjectReset();
          }
        })
      : () => {};

  function cancelAutoPreviewPendingGuards() {
    if (!autoPreview || !autoPreview._layerTrackers) return;
    for (const tracker of autoPreview._layerTrackers.values()) {
      tracker.guardEpoch += 1;
      tracker.needsLatestDispatch = false;
    }
  }

  function syncPreviewMode(nextMode) {
    if (destroyed) return;
    const mode = nextMode || DEFAULT_PREVIEW_MODE;
    if (mode === DEFAULT_PREVIEW_MODE) {
      streamPreview.stop();
      streamPreview.setMode(STREAM_PREVIEW_MODES.POLL_5S);
      autoPreview._dispatchOnResume = initialDispatchOnResume;
      autoPreview._dispatchCoalescedOnSettle = initialDispatchCoalesced;
      if (resumeAutoPreviewOnPollMode && !autoPreview.isRunning()) {
        autoPreview.start();
      }
      return;
    }

    if (autoPreview.isRunning()) {
      resumeAutoPreviewOnPollMode = true;
    }
    autoPreview.stop();
    autoPreview._dispatchOnResume = false;
    autoPreview._dispatchCoalescedOnSettle = false;
    cancelAutoPreviewPendingGuards();

    streamPreview.setMode(mode);
    streamPreview.start();
  }

  if (initialPreviewMode !== DEFAULT_PREVIEW_MODE) {
    syncPreviewMode(initialPreviewMode);
  }

  let lastSyncedPreviewMode = initialPreviewMode;
  const unsubPreviewMode =
    typeof generationSettings.subscribe === 'function'
      ? generationSettings.subscribe((state, event) => {
          if (destroyed) return;
          const nextMode =
            state && typeof state.previewMode === 'string'
              ? state.previewMode
              : DEFAULT_PREVIEW_MODE;
          if (event && event.previewModeChanged === false && nextMode === lastSyncedPreviewMode) {
            return;
          }
          if (nextMode === lastSyncedPreviewMode) {
            return;
          }
          lastSyncedPreviewMode = nextMode;
          syncPreviewMode(nextMode);
        })
      : () => {};

  const lassoButton = mountLassoToolButton({
    app,
    lassoTool,
    root,
  });

  const panels = mountEditorPanels({
    app,
    manager,
    autoPreview,
    streamPreview,
    manualFinish,
    paletteStore,
    generationSettings,
    promptSuggestions,
    getProjectContext: getSuggestionProjectContext,
    root,
  });

  // A bookmark can open the controls, but never start a paid session.
  if (new URLSearchParams(root?.location?.search).get('panel') === 'ai') {
    app.setStudioTab?.('ai', { openSidebar: true, toggleIfSame: false, reason: 'ai-bookmark' });
  }

  const activePreviewForStudio = {
    tick(opts) {
      const activeMode =
        typeof generationSettings.getPreviewMode === 'function'
          ? generationSettings.getPreviewMode()
          : DEFAULT_PREVIEW_MODE;
      if (activeMode !== DEFAULT_PREVIEW_MODE) {
        return streamPreview.tick(opts);
      }
      return autoPreview.tick(opts);
    },
  };

  const unmountStudio = mountStudio({
    panel: panels.panelEl,
    onAvailable: panels.onStudioAvailable,
    manager,
    autoPreview: activePreviewForStudio,
    layerStore: app.layerStore,
  });

  const studioBridge = createStudioSessionBridge({ panelEl: panels.panelEl });

  /**
   * Cancel active/queued preview and finish requests belonging to the current project
   * WITHOUT disconnecting ConnectionManager or stopping the shared Studio GPU session.
   */
  async function cancelPendingRequests() {
    if (destroyed) return { ok: false, cancelledJobCount: 0 };
    let cancelledJobCount = 0;

    if (
      manualFinish &&
      (manualFinish.activeRequest || manualFinish.candidate) &&
      typeof manualFinish.cancelCandidate === 'function'
    ) {
      try {
        await manualFinish.cancelCandidate();
        cancelledJobCount += 1;
      } catch {
        // Best-effort cancellation must never block project switches.
      }
    }

    if (manager && typeof manager.getActiveJobs === 'function') {
      const activeJobs = manager.getActiveJobs();
      if (Array.isArray(activeJobs) && activeJobs.length > 0 && typeof manager.stopGeneration === 'function') {
        try {
          const stopRes = await manager.stopGeneration();
          if (stopRes && Number.isFinite(stopRes.count)) {
            cancelledJobCount = Math.max(cancelledJobCount, stopRes.count);
          } else {
            cancelledJobCount = Math.max(cancelledJobCount, activeJobs.length);
          }
        } catch {
          // Best-effort cancellation.
        }
      }
    }

    if (app.engine && typeof app.engine.clearAllPreviews === 'function') {
      app.engine.clearAllPreviews();
    }
    if (manager && typeof manager.clearPreview === 'function') {
      manager.clearPreview();
    }

    return { ok: true, cancelledJobCount };
  }

  /**
   * Reset project-scoped editor state (pending requests, previews, selection, auto-preview tracker)
   * when switching projects WITHOUT destroying or disconnecting ConnectionManager or Studio session.
   */
  async function resetForProjectSwitch() {
    if (destroyed) return { ok: false, cancelledJobCount: 0 };
    const cancelRes = await cancelPendingRequests();

    if (lassoTool) {
      if (typeof lassoTool.clearSelection === 'function') {
        lassoTool.clearSelection({ commitTransform: false });
      }
      if (typeof lassoTool.deactivate === 'function') {
        lassoTool.deactivate();
      }
    }
    if (app.engine && typeof app.engine.clearClipboard === 'function') {
      app.engine.clearClipboard();
    }
    if (manualFinish && typeof manualFinish.setCompareMode === 'function') {
      manualFinish.setCompareMode('candidate');
    }
    if (autoPreview && typeof autoPreview.markLoadedClean === 'function') {
      autoPreview.markLoadedClean();
    }
    if (streamPreview && typeof streamPreview.notifyStrokeCancel === 'function') {
      streamPreview.notifyStrokeCancel({ reason: 'project_switch' });
    }
    if (streamPreview && typeof streamPreview.markLoadedClean === 'function') {
      streamPreview.markLoadedClean();
    }
    handleSuggestionProjectReset();

    return {
      ok: true,
      cancelledJobCount: cancelRes.cancelledJobCount,
    };
  }

  const handle = {
    manager,
    generationSettings,
    autoPreview,
    streamPreview,
    lassoTool,
    manualFinish,
    promptSuggestions,
    lassoButton,
    panels,
    studioBridge,
    cancelPendingRequests,
    resetForProjectSwitch,
    stop() {
      autoPreview.stop();
      streamPreview.stop();
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      unsubPreviewMode();
      unsubAutoPreviewUserChange();
      unsubSuggestDisconnect();
      unsubSuggestConnError();
      unsubStrokeStart();
      unsubFillCommit();
      unsubTransformStart();
      unsubLayerResetSuggest();
      unsubPaletteRestoreSuggest();
      if (displayCanvasEl && typeof displayCanvasEl.removeEventListener === 'function') {
        displayCanvasEl.removeEventListener('pointerdown', onDrawResume);
      }
      studioBridge.destroy();
      unmountStudio();
      promptSuggestions.destroy();
      manualFinish.destroy();
      lassoButton.destroy();
      lassoTool.destroy();
      streamPreview.destroy();
      autoPreview.destroy();
      panels.destroy();
      manager.destroy();
      generationSettings.destroy();
    },
  };

  app.connectionManager = manager;
  app.generationSettings = generationSettings;
  app.autoPreview = autoPreview;
  app.streamPreview = streamPreview;
  app.lassoTool = lassoTool;
  app.manualFinish = manualFinish;
  app.promptSuggestions = promptSuggestions;
  app.editor = handle;
  return handle;
}
