/**
 * Entry point for AssetInk Project Storage & Export modules (Issues #14 & #15).
 */

import { mountStoragePanel } from './storagePanel.js';
import { mountExportPanel } from './exportPanel.js';
import {
  saveProjectFile,
  loadProjectIntoApp,
  markAutoPreviewClean,
} from './projectStorage.js';
import {
  serializeProject,
  serializeProjectToJson,
  validateAndParseProject,
  decodeValidatedProject,
} from './projectFormat.js';
import {
  exportLayerDirect,
  exportAllLayersDirect,
  encodeLayerTransparentPng,
  compareLayerToExportedPng,
} from './pngExport.js';

export {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  PROJECT_FILE_EXTENSION,
  MAX_PROJECT_BYTES,
  FORBIDDEN_PROJECT_KEYS,
  ProjectValidationError,
  decodeStrictBase64ToBytes,
  inspectPngBase64,
  assertProjectContainsNoSecretsOrTransient,
  serializeProject,
  serializeProjectToJson,
  validateAndParseProject,
  decodeValidatedProject,
} from './projectFormat.js';

export {
  buildProjectFilename,
  triggerJsonDownload,
  readFileAsText,
  markAutoPreviewClean,
  saveProjectFile,
  loadProjectIntoApp,
} from './projectStorage.js';

export {
  DEFAULT_EXPORT_PREFIX,
  DEFAULT_STAGGER_DELAY_MS,
  DEFAULT_REVOKE_DELAY_MS,
  buildLayerPngFilename,
  triggerPngDownload,
  renderIsolatedLayerCanvas,
  encodeLayerTransparentPng,
  exportLayerDirect,
  exportAllLayersDirect,
  decodePngToImageData,
  compositeCanvasOnSolidBackground,
  compareLayerToExportedPng,
  RegenerateExportController,
} from './pngExport.js';

export { mountStoragePanel } from './storagePanel.js';
export { mountExportPanel } from './exportPanel.js';

/**
 * Initialize project save/load (#14) and per-layer transparent PNG export (#15)
 * UI panels in the `storage` extension slot, and attach clean helpers on `app.storage`.
 */
export function initStorage(app, options = {}) {
  const root = options.root || (typeof document !== 'undefined' ? document : null);
  const panel = mountStoragePanel({
    app,
    root,
    downloadImpl: options.downloadImpl || null,
    decodePng: options.decodePng,
  });

  const exportPanel = mountExportPanel({
    app,
    storagePanel: panel,
    root,
    downloadImpl: options.pngDownloadImpl || null,
    staggerDelayMs: options.exportStaggerDelayMs,
    revokeDelayMs: options.revokeDelayMs,
  });

  const handle = {
    panel,
    exportPanel,
    exportController: exportPanel.controller,
    exportSlot: panel.exportSlot,
    registerExportPanel: (el) => panel.registerExportPanel(el),
    serializeProject: (opts) => serializeProject(app, opts),
    serializeProjectToJson: (opts) => serializeProjectToJson(app, opts),
    validateAndParseProject,
    decodeValidatedProject,
    saveProjectFile: (opts) => saveProjectFile(app, opts),
    loadProject: (input, opts) => loadProjectIntoApp(app, input, opts),
    markAutoPreviewClean: () => markAutoPreviewClean(app),
    encodeLayerTransparentPng: (layerId, opts) =>
      encodeLayerTransparentPng(app.layerStore, layerId, opts),
    exportLayerDirect: (opts) => exportLayerDirect(app, opts),
    exportAllLayersDirect: (opts) => exportAllLayersDirect(app, opts),
    startRegenerateAndExport: (opts) => exportPanel.controller.startRegenerateAndExport(opts),
    compareLayerToExportedPng: (layerId, pngBlobOrBase64, opts) =>
      compareLayerToExportedPng(app.layerStore, layerId, pngBlobOrBase64, opts),
    destroy() {
      exportPanel.destroy();
      panel.destroy();
    },
  };

  app.storage = handle;
  return handle;
}
