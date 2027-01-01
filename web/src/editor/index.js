/**
 * Entry point for AssetInk Editor connection, auto-preview, lasso, and manual finish modules
 * (Issues #10, #12, and #13).
 */

import { ConnectionManager } from './connectionManager.js';
import { AutoPreviewScheduler } from './autoPreviewScheduler.js';
import { LassoTool, mountLassoToolButton } from './lassoTool.js';
import { ManualFinishController } from './manualFinishController.js';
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
  AutoPreviewScheduler,
  DEFAULT_INTERVAL_MS,
  computeLayerSettingsFingerprint,
  computePercentile,
  summarizeTimingSeries,
} from './autoPreviewScheduler.js';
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

/**
 * Initialize ConnectionManager, AutoPreviewScheduler, LassoTool, ManualFinishController,
 * and mount toolRail, topbar, and generation UI panels.
 */
export function initEditorConnection(app, options = {}) {
  const root = options.root || (typeof document !== 'undefined' ? document : null);
  const paletteStore = app.paletteStore || (app.engine ? app.engine.paletteStore : null);

  const manager = new ConnectionManager({
    engine: app.engine,
    layerStore: app.layerStore,
    ...options,
  });

  const autoPreview = new AutoPreviewScheduler({
    engine: app.engine,
    layerStore: app.layerStore,
    paletteStore,
    connectionManager: manager,
    intervalMs: options.autoPreviewIntervalMs,
    autoStart: options.autoStartAutoPreview !== false,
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
    lassoTool,
  });

  const lassoButton = mountLassoToolButton({
    app,
    lassoTool,
    root,
  });

  const panels = mountEditorPanels({
    app,
    manager,
    autoPreview,
    lassoTool,
    manualFinish,
    paletteStore,
    root,
  });

  // A bookmark can open the controls, but never start a paid session.
  if (new URLSearchParams(root?.location?.search).get('panel') === 'ai') {
    app.setStudioTab?.('ai', { openSidebar: true, toggleIfSame: false, reason: 'ai-bookmark' });
  }

  const unmountStudio = mountStudio({
    panel: panels.panelEl, manager, autoPreview, layerStore: app.layerStore,
  });

  const handle = {
    manager,
    autoPreview,
    lassoTool,
    manualFinish,
    lassoButton,
    panels,
    destroy() {
      unmountStudio();
      manualFinish.destroy();
      lassoButton.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      panels.destroy();
      manager.destroy();
    },
  };

  app.connectionManager = manager;
  app.autoPreview = autoPreview;
  app.lassoTool = lassoTool;
  app.manualFinish = manualFinish;
  app.editor = handle;
  return handle;
}
