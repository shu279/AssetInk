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

export {
  DEFAULT_EXPORT_PREFIX as ZIP_DEFAULT_EXPORT_PREFIX,
  crc32,
  buildZipArchive,
  buildZipBlob,
  buildUniqueExportFilenames,
  triggerZipDownload,
} from './zipArchive.js';

export { mountStoragePanel } from './storagePanel.js';
export { mountExportPanel } from './exportPanel.js';

/**
 * Initialize project storage helpers on `app.storage`.
 * Legacy sidebar panels mount only when explicitly requested or when a caller
 * provides a dedicated `storage` extension slot (kept for backward compatibility
 * with standalone storage/export unit tests).
 */
export function initStorage(app, options = {}) {
  const root = options.root || (typeof document !== 'undefined' ? document : null);
  const shouldMountPanels =
    options.mountPanels !== undefined
      ? Boolean(options.mountPanels)
      : Boolean(app && app.slots && app.slots.storage);

  const panel = shouldMountPanels
    ? mountStoragePanel({
        app,
        root,
        downloadImpl: options.downloadImpl || null,
        decodePng: options.decodePng,
      })
    : null;

  const exportPanel = shouldMountPanels
    ? mountExportPanel({
        app,
        storagePanel: panel,
        root,
        downloadImpl: options.pngDownloadImpl || null,
        staggerDelayMs: options.exportStaggerDelayMs,
        revokeDelayMs: options.revokeDelayMs,
      })
    : null;

  const handle = {
    panel,
    exportPanel,
    exportController: exportPanel ? exportPanel.controller : null,
    exportSlot: panel ? panel.exportSlot : null,
    registerExportPanel: (el) => (panel ? panel.registerExportPanel(el) : () => {}),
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
    startRegenerateAndExport: (opts) =>
      exportPanel
        ? exportPanel.controller.startRegenerateAndExport(opts)
        : Promise.resolve({ ok: false, status: 'unavailable', exported: null }),
    compareLayerToExportedPng: (layerId, pngBlobOrBase64, opts) =>
      compareLayerToExportedPng(app.layerStore, layerId, pngBlobOrBase64, opts),
    destroy() {
      if (exportPanel) exportPanel.destroy();
      if (panel) panel.destroy();
    },
  };

  app.storage = handle;
  return handle;
}
