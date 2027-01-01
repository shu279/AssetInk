/**
 * Main Menu Project Library Overlay View for AssetInk Studio (Issue #93).
 *
 * Responsibilities:
 * - Renders a clean white-studio Figma/Photoshop-inspired Project Library overlay while
 *   keeping the mounted Editor workspace completely intact underneath.
 * - Displays project cards sorted newest-first with thumbnail, name, and last updated timestamp.
 * - Supports New Project, Open, Rename, Duplicate, Delete (with explicit project-name confirmation
 *   stating exported `.assetink.json` files on disk are preserved), Import `.assetink.json`,
 *   and Export Backup `.assetink.json`.
 * - Displays concise Auto-Save status (`Saving...` / `Saved` / `Save failed`) synced with
 *   `ProjectSessionCoordinator`, never displaying `Saved` on failure, and presenting inline
 *   `Retry` and `Export .assetink.json` backup actions.
 * - Displays live shared GPU / Studio session status (connected / starting / stopped, elapsed time,
 *   estimated cost, and Stop GPU button) synced 1-to-1 with the Editor's Server tab.
 * - 100% English runtime UI, zero innerHTML injection, zero external dependencies.
 */

import { validateCanvasDimensions } from '../canvas/coordinates.js';
import { LayerStore, stripPngDataUrlPrefix } from '../canvas/layerStore.js';
import { PaletteStore } from '../canvas/paletteStore.js';
import { CONNECTION_STATES } from '../editor/connectionManager.js';
import { SAVE_STATUSES, WORKSPACE_VIEWS } from '../editor/projectSessionCoordinator.js';
import { PROJECT_FORMAT, PROJECT_SCHEMA_VERSION } from '../storage/projectFormat.js';
import { readFileAsText, triggerJsonDownload } from '../storage/projectStorage.js';
import { setTooltipAttrs } from './tooltip.js';

const CANVAS_PRESETS = Object.freeze([
  { w: 512, h: 512, label: '512 × 512' },
  { w: 768, h: 768, label: '768 × 768' },
  { w: 1024, h: 1024, label: '1024 × 1024' },
  { w: 1024, h: 768, label: '1024 × 768' },
]);

const STARTING_STUDIO_PHASES = new Set([
  'checking',
  'creating',
  'starting',
  'ssh',
  'driver',
  'reboot',
  'packages',
  'model',
]);

const STOPPING_STUDIO_PHASES = new Set(['stopping', 'unconfirmed']);

function createEl(doc, tag, { className = '', id = '', text = '', attrs = null } = {}) {
  const el = doc.createElement(tag);
  if (className) el.className = className;
  if (id) el.id = id;
  if (text) el.textContent = text;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) {
        el.setAttribute(k, String(v));
      }
    }
  }
  return el;
}

function openDialog(dlg) {
  if (!dlg) return;
  if (dlg.open) return;
  if (typeof dlg.showModal === 'function') {
    try {
      dlg.showModal();
      return;
    } catch {
      // Fallback for non-modal environments.
    }
  }
  dlg.open = true;
  if (typeof dlg.setAttribute === 'function') {
    dlg.setAttribute('open', 'open');
  }
}

function closeDialog(dlg) {
  if (!dlg) return;
  if (typeof dlg.close === 'function') {
    try {
      dlg.close();
      return;
    } catch {
      // Fallback for non-modal environments.
    }
  }
  dlg.open = false;
  if (typeof dlg.removeAttribute === 'function') {
    dlg.removeAttribute('open');
  }
}

/**
 * Format an ISO timestamp into a concise, deterministic English timestamp for project cards.
 */
export function formatProjectTimestamp(isoString) {
  const ms = Date.parse(isoString || '');
  if (!Number.isFinite(ms)) return 'Unknown';
  const date = new Date(ms);
  try {
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    }).format(date);
  } catch {
    return date.toISOString().slice(0, 16).replace('T', ' ');
  }
}

/**
 * Map ProjectSessionCoordinator save state to concise English status pill metadata.
 * Strictly guarantees `saveStatus === "failed"` NEVER returns "Saved".
 */
export function describeSaveStatus(state) {
  const saveStatus = state && state.saveStatus ? state.saveStatus : SAVE_STATUSES.IDLE;
  const isDirty = Boolean(state && state.isDirty);
  const errorMsg =
    state && state.lastSaveError && state.lastSaveError.message
      ? state.lastSaveError.message
      : 'Browser storage save failed.';

  if (saveStatus === SAVE_STATUSES.SAVING) {
    return {
      status: SAVE_STATUSES.SAVING,
      cls: 'is-saving',
      text: 'Saving...',
      tooltipTitle: 'Auto-Saving',
      tooltipDesc: 'Saving your latest confirmed edits to the browser project library',
      showRecovery: false,
      errorMessage: '',
    };
  }
  if (saveStatus === SAVE_STATUSES.FAILED) {
    return {
      status: SAVE_STATUSES.FAILED,
      cls: 'is-failed',
      text: 'Save failed',
      tooltipTitle: 'Save Failed',
      tooltipDesc: `${errorMsg} Retry or export a .assetink.json backup.`,
      showRecovery: true,
      errorMessage: errorMsg,
    };
  }
  if (saveStatus === SAVE_STATUSES.SAVED) {
    return {
      status: SAVE_STATUSES.SAVED,
      cls: 'is-saved',
      text: 'Saved',
      tooltipTitle: 'Saved',
      tooltipDesc: 'Latest confirmed edits are saved in the browser project library',
      showRecovery: false,
      errorMessage: '',
    };
  }
  if (isDirty) {
    return {
      status: SAVE_STATUSES.IDLE,
      cls: 'is-unsaved',
      text: 'Unsaved',
      tooltipTitle: 'Unsaved Edits',
      tooltipDesc: 'Pending automatic save to the browser project library',
      showRecovery: false,
      errorMessage: '',
    };
  }
  return {
    status: SAVE_STATUSES.IDLE,
    cls: 'is-idle',
    text: 'Saved',
    tooltipTitle: 'Auto-Save Ready',
    tooltipDesc: 'Edits save automatically to the browser project library',
    showRecovery: false,
    errorMessage: '',
  };
}

/**
 * Map `coordinator.getSharedGpuStatus()` into a crisp English summary for the Main Menu header.
 */
export function describeSharedGpuStatus(gpu) {
  const safe = gpu || {};
  const phase = safe.sessionState || 'off';
  const elapsed = safe.formattedElapsed || '00:00:00';
  const cost = Number.isFinite(safe.estimatedUsd) ? safe.estimatedUsd.toFixed(2) : '0.00';

  if (STOPPING_STUDIO_PHASES.has(phase)) {
    return {
      cls: 'is-starting',
      label: 'Stopping GPU...',
      elapsed,
      costText: `≈ $${cost}`,
      note: safe.message || 'Waiting for shutdown confirmation',
      canStop: false,
    };
  }

  if (
    STARTING_STUDIO_PHASES.has(phase) ||
    safe.connectionState === CONNECTION_STATES.CONNECTING ||
    safe.serverStatus === 'starting'
  ) {
    return {
      cls: 'is-starting',
      label: 'Starting GPU...',
      elapsed,
      costText: `≈ $${cost}`,
      note: safe.message || 'Preparing GPU session',
      canStop: Boolean(safe.canStop),
    };
  }

  if (safe.isConnected || phase === 'ready') {
    const idleMin =
      Number.isFinite(safe.idleRemainingSeconds) && safe.idleRemainingSeconds > 0
        ? Math.ceil(safe.idleRemainingSeconds / 60)
        : null;
    const note =
      safe.message ||
      (idleMin !== null ? `Idle auto-stop in ${idleMin}m` : 'Shared GPU session active');
    return {
      cls: 'is-ready',
      label: 'GPU Connected',
      elapsed,
      costText: `≈ $${cost}`,
      note,
      canStop: true,
    };
  }

  let stopNote = 'Works offline';
  if (safe.stopReason === 'manual') stopNote = 'Stopped manually';
  else if (safe.stopReason === 'idle') stopNote = 'Auto-stopped (idle)';
  else if (safe.stopReason === 'limit') stopNote = 'Stopped (session limit)';
  else if (safe.stopReason === 'error' || phase === 'error') stopNote = safe.message || 'GPU error';

  return {
    cls: phase === 'error' ? 'is-error' : 'is-stopped',
    label: 'GPU Stopped',
    elapsed,
    costText: `≈ $${cost}`,
    note: stopNote,
    canStop: false,
  };
}

/**
 * Construct a clean, secret-free blank `assetink-project` v1 bundle of arbitrary dimensions
 * WITHOUT mutating the active live canvas.
 */
export function buildBlankProjectBundle({ width = 512, height = 512, createCanvas = null } = {}) {
  const dims = validateCanvasDimensions(width, height);
  const tempLayerStore = new LayerStore({
    width: dims.width,
    height: dims.height,
    ...(typeof createCanvas === 'function' ? { createCanvas } : {}),
  });
  const tempPaletteStore = new PaletteStore();
  const rawPalette = tempPaletteStore.serialize();
  const layer = tempLayerStore.getLayers()[0];
  const drawingPngBase64 = stripPngDataUrlPrefix(layer.drawingCanvas.toDataURL('image/png'));
  const committedPngBase64 = stripPngDataUrlPrefix(layer.committedCanvas.toDataURL('image/png'));
  const semanticMaskBase64 = layer.semanticMask.toBase64();

  const projectData = {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: new Date().toISOString(),
    canvas: {
      width: dims.width,
      height: dims.height,
    },
    active_layer_id: layer.id,
    layer_seq: 1,
    layers: [
      {
        layer_id: layer.id,
        name: layer.name,
        visible: true,
        opacity: 1.0,
        auto_preview_enabled: true,
        edit_revision: 0,
        drawing_png_base64: drawingPngBase64,
        committed_png_base64: committedPngBase64,
        semantic_mask_u16_base64: semanticMaskBase64,
      },
    ],
    region_mask_png_base64: null,
    palette: {
      version: 1,
      idSeq: rawPalette.idSeq,
      maskIndexSeq: rawPalette.maskIndexSeq,
      globalPrompt: '',
      negativePrompt: '',
      referenceImage: null,
      activeMaterialId: rawPalette.activeMaterialId,
      materials: rawPalette.materials.map((m) => ({
        id: m.id,
        maskIndex: m.maskIndex,
        name: m.name,
        prompt: m.prompt,
        color: m.color,
        palette_colors: Array.isArray(m.paletteColors) ? m.paletteColors.slice() : [m.color],
        opacity: m.opacity,
      })),
    },
    settings: {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      generation_strength: null,
      show_previews: true,
      show_semantic_overlay: false,
      brush: {
        size: 12,
        opacity: 1,
        color: rawPalette.materials[0]?.color || '#2B6CB0',
        pressure_affects_size: false,
      },
    },
  };

  return {
    width: dims.width,
    height: dims.height,
    projectData,
    thumbnailDataUrl: `data:image/png;base64,${drawingPngBase64}`,
  };
}

function suggestNextUntitledName(existingProjects) {
  const used = new Set(
    (Array.isArray(existingProjects) ? existingProjects : []).map((p) =>
      String(p.name || '').trim().toLowerCase()
    )
  );
  if (!used.has('untitled project')) return 'Untitled Project';
  for (let i = 2; i < 1000; i += 1) {
    const candidate = `Untitled Project ${i}`;
    if (!used.has(candidate.toLowerCase())) return candidate;
  }
  return `Untitled Project ${Date.now().toString(36)}`;
}

/**
 * Mount the Main Menu Project Library overlay into `container` (default `#project-menu-slot`).
 */
export function mountProjectMenuView({
  app,
  libraryStore,
  coordinator,
  container = null,
  root = document,
  downloadImpl = null,
  onStopGpu = null,
  onOpenServerSettings = null,
  resolveSaveState = null,
  onRetrySave = null,
} = {}) {
  const doc = (root && (root.ownerDocument || root)) || document;
  const host =
    container ||
    (typeof root.getElementById === 'function' ? root.getElementById('project-menu-slot') : null) ||
    doc.body;

  const viewEl = createEl(doc, 'section', {
    id: 'project-menu-view',
    className: 'project-menu-view',
    attrs: {
      role: 'region',
      tabindex: '-1',
      'aria-label': 'Project Library',
    },
  });

  // --- Header Bar ---
  const headerEl = createEl(doc, 'header', { className: 'project-menu-header' });
  const headerInner = createEl(doc, 'div', { className: 'project-menu-header-inner' });

  const brandWrap = createEl(doc, 'div', { className: 'project-menu-brand' });
  const brandImg = createEl(doc, 'img', {
    className: 'project-menu-logo',
    attrs: {
      src: './assets/assetink-gear.svg',
      width: '28',
      height: '28',
      alt: 'AssetInk',
      draggable: 'false',
    },
  });
  const brandTitleWrap = createEl(doc, 'div', { className: 'project-menu-title-group' });
  brandTitleWrap.appendChild(
    createEl(doc, 'h1', { className: 'project-menu-title', text: 'AssetInk' })
  );
  brandTitleWrap.appendChild(
    createEl(doc, 'span', { className: 'project-menu-subtitle', text: 'Project Library' })
  );
  brandWrap.appendChild(brandImg);
  brandWrap.appendChild(brandTitleWrap);

  // Shared GPU Status Bar (synced 1:1 with Editor's Server tab)
  const gpuBar = createEl(doc, 'div', {
    id: 'menu-gpu-bar',
    className: 'menu-gpu-bar is-stopped',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  const gpuPill = createEl(doc, 'div', {
    id: 'menu-gpu-status-pill',
    className: 'menu-gpu-status-pill',
  });
  const gpuDot = createEl(doc, 'span', {
    id: 'menu-gpu-dot',
    className: 'menu-gpu-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  const gpuStatusText = createEl(doc, 'span', {
    id: 'menu-gpu-status-text',
    className: 'menu-gpu-status-text',
    text: 'GPU Stopped',
  });
  gpuPill.appendChild(gpuDot);
  gpuPill.appendChild(gpuStatusText);

  const gpuMetrics = createEl(doc, 'div', {
    id: 'menu-gpu-metrics',
    className: 'menu-gpu-metrics',
  });
  const gpuElapsedEl = createEl(doc, 'span', {
    id: 'menu-gpu-elapsed',
    className: 'menu-gpu-elapsed',
    text: '00:00:00',
  });
  const gpuCostEl = createEl(doc, 'span', {
    id: 'menu-gpu-cost',
    className: 'menu-gpu-cost',
    text: '≈ $0.00',
  });
  const gpuNoteEl = createEl(doc, 'span', {
    id: 'menu-gpu-note',
    className: 'menu-gpu-note',
    text: 'Works offline',
  });
  gpuMetrics.appendChild(gpuElapsedEl);
  gpuMetrics.appendChild(gpuCostEl);
  gpuMetrics.appendChild(gpuNoteEl);

  const btnMenuGpuStop = createEl(doc, 'button', {
    id: 'btn-menu-gpu-stop',
    className: 'btn btn-xs menu-gpu-stop-btn is-hidden',
    text: 'Stop GPU',
    attrs: {
      type: 'button',
      disabled: 'disabled',
    },
  });
  setTooltipAttrs(btnMenuGpuStop, {
    title: 'Stop GPU',
    desc: 'Disconnect and stop the active shared GPU session immediately',
    disabledDesc: 'GPU session is already stopped',
    placement: 'bottom',
  });

  const btnMenuServerTab = createEl(doc, 'button', {
    id: 'btn-menu-server-settings',
    className: 'btn btn-xs btn-subtle',
    text: 'Server',
    attrs: { type: 'button' },
  });
  setTooltipAttrs(btnMenuServerTab, {
    title: 'Server Settings',
    desc: 'Open the Editor Server tab without starting a paid GPU automatically',
    placement: 'bottom',
  });

  gpuBar.appendChild(gpuPill);
  gpuBar.appendChild(gpuMetrics);
  gpuBar.appendChild(btnMenuGpuStop);
  gpuBar.appendChild(btnMenuServerTab);

  // Header Primary Action Buttons
  const actionsWrap = createEl(doc, 'div', { className: 'project-menu-actions' });
  const btnReturnEditor = createEl(doc, 'button', {
    id: 'btn-menu-return-editor',
    className: 'btn',
    text: 'Return to Editor',
    attrs: { type: 'button' },
  });
  setTooltipAttrs(btnReturnEditor, {
    title: 'Return to Editor',
    desc: 'Resume editing the active project without reloading or disconnecting GPU',
    placement: 'bottom',
  });

  const inputImportFile = createEl(doc, 'input', {
    id: 'menu-import-file-input',
    className: 'storage-hidden-input',
    attrs: {
      type: 'file',
      accept: '.json,application/json,.assetink.json',
      'aria-label': 'Import .assetink.json project file',
    },
  });

  const btnImport = createEl(doc, 'button', {
    id: 'btn-menu-import',
    className: 'btn',
    text: 'Import .assetink.json',
    attrs: { type: 'button' },
  });
  setTooltipAttrs(btnImport, {
    title: 'Import Project File',
    desc: 'Add an exported .assetink.json file into the browser project library',
    placement: 'bottom',
  });

  const btnExportBackup = createEl(doc, 'button', {
    id: 'btn-menu-export-backup',
    className: 'btn btn-subtle',
    text: 'Export Backup',
    attrs: { type: 'button' },
  });
  setTooltipAttrs(btnExportBackup, {
    title: 'Export Backup',
    desc: 'Download the live active project as an offline .assetink.json file',
    placement: 'bottom',
  });

  const btnNewProject = createEl(doc, 'button', {
    id: 'btn-menu-new-project',
    className: 'btn btn-primary',
    text: 'New Project',
    attrs: { type: 'button' },
  });
  setTooltipAttrs(btnNewProject, {
    title: 'New Project',
    desc: 'Create a new transparent canvas project in the browser library',
    placement: 'bottom',
  });

  actionsWrap.appendChild(btnReturnEditor);
  actionsWrap.appendChild(inputImportFile);
  actionsWrap.appendChild(btnImport);
  actionsWrap.appendChild(btnExportBackup);
  actionsWrap.appendChild(btnNewProject);

  headerInner.appendChild(brandWrap);
  headerInner.appendChild(gpuBar);
  headerInner.appendChild(actionsWrap);
  headerEl.appendChild(headerInner);
  viewEl.appendChild(headerEl);

  // --- Main Content Body ---
  const bodyEl = createEl(doc, 'div', { className: 'project-menu-body' });

  // Active Project Auto-Save Status Strip (with Failure Recovery)
  const menuSaveBar = createEl(doc, 'div', {
    id: 'menu-save-bar',
    className: 'menu-save-bar is-idle',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  const menuSaveInfo = createEl(doc, 'div', { className: 'menu-save-info' });
  const menuActiveLabel = createEl(doc, 'span', {
    id: 'menu-active-project-label',
    className: 'menu-active-project-label',
    text: 'Active: Untitled Project',
  });
  const menuSavePill = createEl(doc, 'span', {
    id: 'menu-save-pill',
    className: 'save-status-pill is-idle',
    attrs: { 'data-save-status': SAVE_STATUSES.IDLE },
  });
  const menuSaveDot = createEl(doc, 'span', {
    className: 'save-status-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  const menuSaveText = createEl(doc, 'span', {
    id: 'menu-save-text',
    className: 'save-status-text',
    text: 'Saved',
  });
  menuSavePill.appendChild(menuSaveDot);
  menuSavePill.appendChild(menuSaveText);
  const menuSaveErrorDetail = createEl(doc, 'span', {
    id: 'menu-save-error-detail',
    className: 'menu-save-error-detail is-hidden',
  });
  menuSaveInfo.appendChild(menuActiveLabel);
  menuSaveInfo.appendChild(menuSavePill);
  menuSaveInfo.appendChild(menuSaveErrorDetail);

  const menuSaveActions = createEl(doc, 'div', { className: 'menu-save-actions' });
  const btnMenuSaveRetry = createEl(doc, 'button', {
    id: 'btn-menu-save-retry',
    className: 'btn btn-xs btn-save-retry is-hidden',
    text: 'Retry',
    attrs: { type: 'button' },
  });
  const btnMenuSaveBackup = createEl(doc, 'button', {
    id: 'btn-menu-save-backup',
    className: 'btn btn-xs btn-save-backup is-hidden',
    text: 'Export .assetink.json',
    attrs: { type: 'button' },
  });
  menuSaveActions.appendChild(btnMenuSaveRetry);
  menuSaveActions.appendChild(btnMenuSaveBackup);

  menuSaveBar.appendChild(menuSaveInfo);
  menuSaveBar.appendChild(menuSaveActions);
  bodyEl.appendChild(menuSaveBar);

  // Feedback / Error Banner
  const feedbackBanner = createEl(doc, 'div', {
    id: 'menu-feedback-banner',
    className: 'menu-feedback-banner is-hidden',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  const feedbackText = createEl(doc, 'span', {
    id: 'menu-feedback-text',
    className: 'menu-feedback-text',
  });
  const btnFeedbackClose = createEl(doc, 'button', {
    id: 'btn-menu-feedback-close',
    className: 'btn btn-xs btn-subtle',
    text: '×',
    attrs: { type: 'button', 'aria-label': 'Dismiss notice' },
  });
  feedbackBanner.appendChild(feedbackText);
  feedbackBanner.appendChild(btnFeedbackClose);
  bodyEl.appendChild(feedbackBanner);

  // Grid Section Header
  const gridHeader = createEl(doc, 'div', { className: 'project-grid-header' });
  gridHeader.appendChild(
    createEl(doc, 'h2', { className: 'project-grid-title', text: 'Projects' })
  );
  const projectCountEl = createEl(doc, 'span', {
    id: 'menu-project-count',
    className: 'project-grid-count',
    text: '0 projects',
  });
  gridHeader.appendChild(projectCountEl);
  bodyEl.appendChild(gridHeader);

  // Project Card Grid
  const cardGrid = createEl(doc, 'div', {
    id: 'project-card-grid',
    className: 'project-card-grid',
    attrs: { role: 'list', 'aria-label': 'Saved projects' },
  });
  bodyEl.appendChild(cardGrid);

  // Empty State
  const emptyState = createEl(doc, 'div', {
    id: 'project-menu-empty',
    className: 'project-menu-empty',
  });
  emptyState.appendChild(
    createEl(doc, 'h3', { className: 'project-empty-title', text: 'No saved projects yet' })
  );
  emptyState.appendChild(
    createEl(doc, 'p', {
      className: 'project-empty-desc',
      text: 'Create a new project, import a .assetink.json file, or return to the editor.',
    })
  );
  const emptyActions = createEl(doc, 'div', { className: 'project-empty-actions' });
  const btnEmptyNew = createEl(doc, 'button', {
    id: 'btn-empty-new-project',
    className: 'btn btn-primary',
    text: 'New Project',
    attrs: { type: 'button' },
  });
  const btnEmptyImport = createEl(doc, 'button', {
    id: 'btn-empty-import-project',
    className: 'btn',
    text: 'Import .assetink.json',
    attrs: { type: 'button' },
  });
  emptyActions.appendChild(btnEmptyNew);
  emptyActions.appendChild(btnEmptyImport);
  emptyState.appendChild(emptyActions);
  bodyEl.appendChild(emptyState);

  viewEl.appendChild(bodyEl);

  // --- Modal 1: New Project Dialog ---
  const newProjectDialog = createEl(doc, 'dialog', {
    id: 'menu-new-project-dialog',
    className: 'modal-dialog',
    attrs: { 'aria-labelledby': 'new-project-dialog-title' },
  });
  const newProjectForm = createEl(doc, 'form', {
    id: 'menu-new-project-form',
    className: 'modal-form',
    attrs: { method: 'dialog' },
  });
  newProjectForm.appendChild(
    createEl(doc, 'h2', {
      id: 'new-project-dialog-title',
      className: 'modal-title',
      text: 'New Project',
    })
  );
  const newNameField = createEl(doc, 'label', { className: 'field' });
  newNameField.appendChild(createEl(doc, 'span', { text: 'Project Name' }));
  const inputNewProjectName = createEl(doc, 'input', {
    id: 'input-new-project-name',
    attrs: {
      type: 'text',
      maxlength: '120',
      placeholder: 'Untitled Project',
      required: 'required',
      autocomplete: 'off',
    },
  });
  newNameField.appendChild(inputNewProjectName);
  newProjectForm.appendChild(newNameField);

  const newPresetRow = createEl(doc, 'div', {
    id: 'menu-new-project-presets',
    className: 'preset-row',
  });
  const newPresetButtons = [];
  for (const preset of CANVAS_PRESETS) {
    const pb = createEl(doc, 'button', {
      className: 'btn btn-xs preset-btn',
      text: preset.label,
      attrs: {
        type: 'button',
        'data-w': String(preset.w),
        'data-h': String(preset.h),
      },
    });
    newPresetRow.appendChild(pb);
    newPresetButtons.push(pb);
  }
  newProjectForm.appendChild(newPresetRow);

  const newDimsFields = createEl(doc, 'div', { className: 'modal-fields' });
  const newWidthLabel = createEl(doc, 'label', { className: 'field' });
  newWidthLabel.appendChild(createEl(doc, 'span', { text: 'Width (px)' }));
  const inputNewProjectWidth = createEl(doc, 'input', {
    id: 'input-new-project-width',
    attrs: { type: 'number', min: '64', max: '4096', step: '1', value: '512', required: 'required' },
  });
  newWidthLabel.appendChild(inputNewProjectWidth);

  const newHeightLabel = createEl(doc, 'label', { className: 'field' });
  newHeightLabel.appendChild(createEl(doc, 'span', { text: 'Height (px)' }));
  const inputNewProjectHeight = createEl(doc, 'input', {
    id: 'input-new-project-height',
    attrs: { type: 'number', min: '64', max: '4096', step: '1', value: '512', required: 'required' },
  });
  newHeightLabel.appendChild(inputNewProjectHeight);
  newDimsFields.appendChild(newWidthLabel);
  newDimsFields.appendChild(newHeightLabel);
  newProjectForm.appendChild(newDimsFields);

  const newProjectError = createEl(doc, 'p', {
    id: 'new-project-error',
    className: 'form-error',
    attrs: { role: 'alert' },
  });
  newProjectForm.appendChild(newProjectError);

  const newProjectActions = createEl(doc, 'div', { className: 'modal-actions' });
  const btnCancelNewProject = createEl(doc, 'button', {
    id: 'btn-cancel-new-project',
    className: 'btn btn-subtle',
    text: 'Cancel',
    attrs: { type: 'button' },
  });
  const btnConfirmNewProject = createEl(doc, 'button', {
    id: 'btn-confirm-new-project',
    className: 'btn btn-primary',
    text: 'Create Project',
    attrs: { type: 'submit' },
  });
  newProjectActions.appendChild(btnCancelNewProject);
  newProjectActions.appendChild(btnConfirmNewProject);
  newProjectForm.appendChild(newProjectActions);
  newProjectDialog.appendChild(newProjectForm);
  viewEl.appendChild(newProjectDialog);

  // --- Modal 2: Rename Project Dialog ---
  const renameDialog = createEl(doc, 'dialog', {
    id: 'menu-rename-dialog',
    className: 'modal-dialog',
    attrs: { 'aria-labelledby': 'rename-dialog-title' },
  });
  const renameForm = createEl(doc, 'form', {
    id: 'menu-rename-form',
    className: 'modal-form',
    attrs: { method: 'dialog' },
  });
  renameForm.appendChild(
    createEl(doc, 'h2', {
      id: 'rename-dialog-title',
      className: 'modal-title',
      text: 'Rename Project',
    })
  );
  const renameField = createEl(doc, 'label', { className: 'field' });
  renameField.appendChild(createEl(doc, 'span', { text: 'Project Name' }));
  const inputRenameProjectName = createEl(doc, 'input', {
    id: 'input-rename-project-name',
    attrs: { type: 'text', maxlength: '120', required: 'required', autocomplete: 'off' },
  });
  renameField.appendChild(inputRenameProjectName);
  renameForm.appendChild(renameField);

  const renameError = createEl(doc, 'p', {
    id: 'rename-project-error',
    className: 'form-error',
    attrs: { role: 'alert' },
  });
  renameForm.appendChild(renameError);

  const renameActions = createEl(doc, 'div', { className: 'modal-actions' });
  const btnCancelRename = createEl(doc, 'button', {
    id: 'btn-cancel-rename-project',
    className: 'btn btn-subtle',
    text: 'Cancel',
    attrs: { type: 'button' },
  });
  const btnConfirmRename = createEl(doc, 'button', {
    id: 'btn-confirm-rename-project',
    className: 'btn btn-primary',
    text: 'Save Name',
    attrs: { type: 'submit' },
  });
  renameActions.appendChild(btnCancelRename);
  renameActions.appendChild(btnConfirmRename);
  renameForm.appendChild(renameActions);
  renameDialog.appendChild(renameForm);
  viewEl.appendChild(renameDialog);

  // --- Modal 3: Explicit Delete Confirmation Dialog ---
  const deleteDialog = createEl(doc, 'dialog', {
    id: 'menu-delete-dialog',
    className: 'modal-dialog',
    attrs: { 'aria-labelledby': 'delete-dialog-title' },
  });
  const deleteForm = createEl(doc, 'form', {
    id: 'menu-delete-form',
    className: 'modal-form',
    attrs: { method: 'dialog' },
  });
  const deleteDialogTitle = createEl(doc, 'h2', {
    id: 'delete-dialog-title',
    className: 'modal-title',
    text: 'Delete Project?',
  });
  const deleteTargetPill = createEl(doc, 'div', {
    id: 'delete-dialog-project-name',
    className: 'delete-target-pill',
  });
  const deleteDialogMsg = createEl(doc, 'p', {
    id: 'delete-dialog-message',
    className: 'modal-desc',
  });
  const deleteActions = createEl(doc, 'div', { className: 'modal-actions' });
  const btnCancelDelete = createEl(doc, 'button', {
    id: 'btn-cancel-delete-project',
    className: 'btn btn-subtle',
    text: 'Cancel',
    attrs: { type: 'button' },
  });
  const btnConfirmDelete = createEl(doc, 'button', {
    id: 'btn-confirm-delete-project',
    className: 'btn btn-danger',
    text: 'Delete Project',
    attrs: { type: 'submit' },
  });
  deleteActions.appendChild(btnCancelDelete);
  deleteActions.appendChild(btnConfirmDelete);
  deleteForm.appendChild(deleteDialogTitle);
  deleteForm.appendChild(deleteTargetPill);
  deleteForm.appendChild(deleteDialogMsg);
  deleteForm.appendChild(deleteActions);
  deleteDialog.appendChild(deleteForm);
  viewEl.appendChild(deleteDialog);

  if (host && typeof host.appendChild === 'function') {
    host.appendChild(viewEl);
  }

  // --- Internal State ---
  let cachedProjects = [];
  let pendingRenameId = null;
  let pendingDeletePrompt = null;
  let gpuTickInterval = null;
  let refreshSeq = 0;
  let destroyed = false;

  function showFeedback(message, { isError = false } = {}) {
    if (!message) {
      feedbackText.textContent = '';
      feedbackBanner.classList.add('is-hidden');
      feedbackBanner.classList.remove('is-error');
      return;
    }
    feedbackText.textContent = message;
    feedbackBanner.classList.toggle('is-error', Boolean(isError));
    feedbackBanner.setAttribute('role', isError ? 'alert' : 'status');
    feedbackBanner.classList.remove('is-hidden');
  }

  function downloadProjectJson(jsonText, filename) {
    if (typeof downloadImpl === 'function') {
      return downloadImpl(jsonText, filename);
    }
    return triggerJsonDownload(jsonText, filename, { doc });
  }

  function renderGpuStatus(gpu) {
    const info = describeSharedGpuStatus(gpu);
    gpuBar.className = `menu-gpu-bar ${info.cls}`;
    gpuStatusText.textContent = info.label;
    gpuElapsedEl.textContent = info.elapsed;
    gpuCostEl.textContent = info.costText;
    gpuNoteEl.textContent = info.note;

    btnMenuGpuStop.disabled = !info.canStop;
    btnMenuGpuStop.classList.toggle('is-hidden', !info.canStop);
  }

  function syncGpuTimer(state) {
    const shouldTick = Boolean(
      !destroyed &&
        state &&
        state.view === WORKSPACE_VIEWS.MENU &&
        state.gpu &&
        state.gpu.isRunning
    );
    if (shouldTick && gpuTickInterval === null && typeof setInterval === 'function') {
      gpuTickInterval = setInterval(() => {
        if (destroyed) return;
        renderGpuStatus(coordinator.getSharedGpuStatus());
      }, 1000);
    } else if (!shouldTick && gpuTickInterval !== null) {
      clearInterval(gpuTickInterval);
      gpuTickInterval = null;
    }
  }

  function renderSaveStatus(state) {
    const effectiveState =
      typeof resolveSaveState === 'function' ? resolveSaveState(state) : state;
    const desc = describeSaveStatus(effectiveState);
    const hasSession = Boolean(effectiveState && effectiveState.hasActiveEditorSession);
    menuSaveBar.classList.toggle('is-hidden', !hasSession);
    menuSaveBar.className = `menu-save-bar ${desc.cls}${hasSession ? '' : ' is-hidden'}`;

    const activeName = (effectiveState && effectiveState.activeProjectName) || 'Untitled Project';
    menuActiveLabel.textContent = `Active: ${activeName}`;

    menuSavePill.className = `save-status-pill ${desc.cls}`;
    menuSavePill.setAttribute('data-save-status', desc.status);
    menuSaveText.textContent = desc.text;
    setTooltipAttrs(menuSavePill, {
      title: desc.tooltipTitle,
      desc: desc.tooltipDesc,
      placement: 'bottom',
    });

    menuSaveErrorDetail.textContent = desc.errorMessage;
    menuSaveErrorDetail.classList.toggle('is-hidden', !desc.showRecovery);
    btnMenuSaveRetry.classList.toggle('is-hidden', !desc.showRecovery);
    btnMenuSaveBackup.classList.toggle('is-hidden', !desc.showRecovery);
  }

  function renderProjectCards(projects) {
    const activeId = coordinator.activeProjectId;
    cardGrid.innerHTML = '';

    const count = projects.length;
    projectCountEl.textContent = count === 1 ? '1 project' : `${count} projects`;
    emptyState.classList.toggle('is-hidden', count > 0);
    cardGrid.classList.toggle('is-hidden', count === 0);

    for (const proj of projects) {
      const isActive = Boolean(activeId && proj.id === activeId);
      const card = createEl(doc, 'article', {
        className: `project-card${isActive ? ' is-active' : ''}`,
        attrs: {
          role: 'listitem',
          'data-project-id': proj.id,
        },
      });

      const thumbBtn = createEl(doc, 'button', {
        className: 'project-card-thumb-btn',
        attrs: {
          type: 'button',
          'data-action': 'open',
          'data-project-id': proj.id,
          'aria-label': `Open ${proj.name}`,
        },
      });

      if (proj.thumbnailDataUrl) {
        const img = createEl(doc, 'img', {
          className: 'project-card-thumb',
          attrs: {
            src: proj.thumbnailDataUrl,
            alt: `${proj.name} thumbnail`,
            draggable: 'false',
          },
        });
        thumbBtn.appendChild(img);
      } else {
        thumbBtn.appendChild(
          createEl(doc, 'span', {
            className: 'project-card-thumb-placeholder',
            text: `${proj.width || 512} × ${proj.height || 512}`,
          })
        );
      }

      if (isActive) {
        thumbBtn.appendChild(
          createEl(doc, 'span', {
            className: 'project-card-active-badge',
            text: 'Active',
          })
        );
      }
      card.appendChild(thumbBtn);

      const cardBody = createEl(doc, 'div', { className: 'project-card-body' });
      cardBody.appendChild(
        createEl(doc, 'h3', {
          className: 'project-card-name',
          text: proj.name,
        })
      );

      const metaRow = createEl(doc, 'div', { className: 'project-card-meta' });
      metaRow.appendChild(
        createEl(doc, 'span', {
          className: 'project-card-updated',
          text: formatProjectTimestamp(proj.updatedAt),
          attrs: { 'data-updated-at': proj.updatedAt || '' },
        })
      );
      const layersLabel = proj.layerCount === 1 ? '1 layer' : `${proj.layerCount || 1} layers`;
      metaRow.appendChild(
        createEl(doc, 'span', {
          className: 'project-card-dims',
          text: `${proj.width || 512}×${proj.height || 512} · ${layersLabel}`,
        })
      );
      cardBody.appendChild(metaRow);

      const cardActions = createEl(doc, 'div', { className: 'project-card-actions' });
      const btnOpen = createEl(doc, 'button', {
        className: `btn btn-xs${isActive ? ' btn-primary' : ''}`,
        text: 'Open',
        attrs: { type: 'button', 'data-action': 'open', 'data-project-id': proj.id },
      });
      const btnRename = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle',
        text: 'Rename',
        attrs: { type: 'button', 'data-action': 'rename', 'data-project-id': proj.id },
      });
      const btnDuplicate = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle',
        text: 'Duplicate',
        attrs: { type: 'button', 'data-action': 'duplicate', 'data-project-id': proj.id },
      });
      const btnExport = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle',
        text: 'Export',
        attrs: { type: 'button', 'data-action': 'export', 'data-project-id': proj.id },
      });
      const btnDelete = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle project-card-delete-btn',
        text: 'Delete',
        attrs: { type: 'button', 'data-action': 'delete', 'data-project-id': proj.id },
      });

      cardActions.appendChild(btnOpen);
      cardActions.appendChild(btnRename);
      cardActions.appendChild(btnDuplicate);
      cardActions.appendChild(btnExport);
      cardActions.appendChild(btnDelete);

      btnOpen.addEventListener('click', () => {
        void handleOpenProject(proj.id);
      });
      thumbBtn.addEventListener('click', () => {
        void handleOpenProject(proj.id);
      });
      btnRename.addEventListener('click', () => {
        openRenameDialog(proj);
      });
      btnDuplicate.addEventListener('click', () => {
        void handleDuplicateProject(proj.id);
      });
      btnExport.addEventListener('click', () => {
        void handleExportProject(proj.id);
      });
      btnDelete.addEventListener('click', () => {
        void openDeleteDialog(proj.id);
      });

      cardBody.appendChild(cardActions);
      card.appendChild(cardBody);
      cardGrid.appendChild(card);
    }
  }

  async function refreshProjects() {
    if (destroyed) return cachedProjects;
    const seq = ++refreshSeq;
    try {
      const list = await coordinator.listProjects();
      if (destroyed || seq !== refreshSeq) return cachedProjects;
      cachedProjects = list;
      renderProjectCards(list);
      return list;
    } catch (err) {
      if (!destroyed) {
        showFeedback(err && err.message ? err.message : 'Failed to load project library.', {
          isError: true,
        });
      }
      return cachedProjects;
    }
  }

  function syncCoordinatorState(state) {
    if (destroyed || !state) return;
    const isMenuVisible = state.view === WORKSPACE_VIEWS.MENU;
    viewEl.classList.toggle('is-hidden', !isMenuVisible);
    viewEl.setAttribute('aria-hidden', String(!isMenuVisible));

    const canReturn = Boolean(state.hasActiveEditorSession);
    btnReturnEditor.disabled = !canReturn;
    btnReturnEditor.classList.toggle('is-hidden', !canReturn);
    btnExportBackup.disabled = !canReturn;
    btnExportBackup.classList.toggle('is-hidden', !canReturn);

    renderSaveStatus(state);
    renderGpuStatus(state.gpu);
    syncGpuTimer(state);

    if (isMenuVisible) {
      renderProjectCards(cachedProjects);
    }
  }

  // --- Action Handlers ---

  function openNewProjectDialog() {
    inputNewProjectName.value = suggestNextUntitledName(cachedProjects);
    inputNewProjectWidth.value = '512';
    inputNewProjectHeight.value = '512';
    newProjectError.textContent = '';
    openDialog(newProjectDialog);
    if (typeof inputNewProjectName.focus === 'function') {
      inputNewProjectName.focus();
    }
  }

  async function submitNewProject() {
    const rawName = String(inputNewProjectName.value || '').trim();
    if (!rawName) {
      newProjectError.textContent = 'Project name cannot be empty.';
      return { ok: false };
    }
    let dims;
    try {
      dims = validateCanvasDimensions(
        Number(inputNewProjectWidth.value),
        Number(inputNewProjectHeight.value)
      );
    } catch (err) {
      newProjectError.textContent = err && err.message ? err.message : 'Invalid dimensions.';
      return { ok: false };
    }

    newProjectError.textContent = '';
    const bundle = buildBlankProjectBundle({
      width: dims.width,
      height: dims.height,
      createCanvas: app && app.layerStore ? app.layerStore._createCanvas : null,
    });

    const res = await coordinator.createAndOpenProject({
      name: rawName,
      projectData: bundle.projectData,
      thumbnailDataUrl: bundle.thumbnailDataUrl,
    });

    if (!res.ok) {
      const msg =
        (res.error && res.error.message) ||
        (res.reason === 'save_failed'
          ? 'Could not save current project before creating a new one.'
          : 'Failed to create project.');
      newProjectError.textContent = msg;
      showFeedback(msg, { isError: true });
      return res;
    }

    closeDialog(newProjectDialog);
    showFeedback('');
    await refreshProjects();
    return res;
  }

  async function handleOpenProject(projectId) {
    showFeedback('');
    const res = await coordinator.openProject(projectId);
    if (!res.ok) {
      const msg =
        (res.error && res.error.message) ||
        (res.reason === 'save_failed'
          ? 'Failed to save current project before switching. Retry or export backup.'
          : 'Failed to open project.');
      showFeedback(msg, { isError: true });
      return res;
    }
    return res;
  }

  function openRenameDialog(proj) {
    pendingRenameId = proj.id;
    inputRenameProjectName.value = proj.name;
    renameError.textContent = '';
    openDialog(renameDialog);
    if (typeof inputRenameProjectName.focus === 'function') {
      inputRenameProjectName.focus();
    }
  }

  async function submitRenameProject() {
    if (!pendingRenameId) return { ok: false };
    const nextName = String(inputRenameProjectName.value || '').trim();
    if (!nextName) {
      renameError.textContent = 'Project name cannot be empty.';
      return { ok: false };
    }
    try {
      const updated = await coordinator.renameProject(pendingRenameId, nextName);
      pendingRenameId = null;
      renameError.textContent = '';
      closeDialog(renameDialog);
      await refreshProjects();
      showFeedback(`Renamed project to "${updated.name}".`);
      return { ok: true, project: updated };
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to rename project.';
      renameError.textContent = msg;
      return { ok: false, error: msg };
    }
  }

  async function handleDuplicateProject(projectId) {
    try {
      const duplicated = await coordinator.duplicateProject(projectId);
      await refreshProjects();
      showFeedback(`Duplicated project as "${duplicated.name}".`);
      return { ok: true, project: duplicated };
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to duplicate project.';
      showFeedback(msg, { isError: true });
      return { ok: false, error: msg };
    }
  }

  async function openDeleteDialog(projectId) {
    try {
      const prompt = await coordinator.prepareDeleteConfirmation(projectId);
      pendingDeletePrompt = prompt;
      deleteDialogTitle.textContent = prompt.title;
      deleteTargetPill.textContent = prompt.projectName;
      deleteDialogMsg.textContent = prompt.message;
      btnConfirmDelete.textContent = prompt.confirmLabel;
      openDialog(deleteDialog);
      if (typeof btnCancelDelete.focus === 'function') {
        btnCancelDelete.focus();
      }
      return prompt;
    } catch (err) {
      showFeedback(err && err.message ? err.message : 'Failed to prepare delete dialog.', {
        isError: true,
      });
      return null;
    }
  }

  async function confirmDeleteProject() {
    if (!pendingDeletePrompt) return { deleted: false };
    const prompt = pendingDeletePrompt;
    try {
      const res = await coordinator.deleteProject(prompt.projectId, {
        confirmation: prompt.confirmationToken,
      });
      pendingDeletePrompt = null;
      closeDialog(deleteDialog);
      await refreshProjects();
      if (res.deleted) {
        showFeedback(
          `Deleted "${res.name}" from browser library. Exported .assetink.json files on disk were not modified.`
        );
      }
      return res;
    } catch (err) {
      pendingDeletePrompt = null;
      closeDialog(deleteDialog);
      showFeedback(err && err.message ? err.message : 'Failed to delete project.', {
        isError: true,
      });
      return { deleted: false };
    }
  }

  async function handleExportProject(projectId) {
    try {
      const exported = await libraryStore.exportProjectFileJson(projectId, { pretty: true });
      downloadProjectJson(exported.jsonText, exported.filename);
      coordinator.recordUserActivity('menu-action');
      showFeedback(`Exported ${exported.filename}.`);
      return { ok: true, ...exported };
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to export project.';
      showFeedback(msg, { isError: true });
      return { ok: false, error: msg };
    }
  }

  function handleExportActiveBackup() {
    try {
      const backup = coordinator.exportActiveProjectBackupJson({ pretty: true });
      downloadProjectJson(backup.jsonText, backup.filename);
      showFeedback(`Exported backup ${backup.filename}.`);
      return backup;
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to export backup.';
      showFeedback(msg, { isError: true });
      return { ok: false, error: msg };
    }
  }

  async function handleImportFile(fileOrText, { name = '' } = {}) {
    try {
      let jsonText;
      let resolvedName = name;
      if (typeof fileOrText === 'string') {
        jsonText = fileOrText;
      } else {
        resolvedName =
          resolvedName ||
          (fileOrText && typeof fileOrText.name === 'string' ? fileOrText.name : '');
        jsonText = await readFileAsText(fileOrText);
      }
      const created = await libraryStore.importProjectFileJson(jsonText, { name: resolvedName });
      coordinator.recordUserActivity('menu-action');
      await refreshProjects();
      showFeedback(`Imported "${created.name}" into Project Library.`);
      return { ok: true, project: created };
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to import project file.';
      showFeedback(msg, { isError: true });
      return { ok: false, error: msg };
    }
  }

  async function handleStopGpuClick() {
    btnMenuGpuStop.disabled = true;
    try {
      if (typeof onStopGpu === 'function') {
        await onStopGpu();
      } else {
        await coordinator.stopGpuSession({ reason: 'manual' });
      }
      showFeedback('GPU session stopped.');
    } catch (err) {
      showFeedback(err && err.message ? err.message : 'Failed to stop GPU session.', {
        isError: true,
      });
    }
  }

  // --- Event Listeners ---
  const onReturnEditorClick = () => {
    coordinator.returnToEditor();
  };
  const onNewProjectClick = () => {
    openNewProjectDialog();
  };
  const onImportClick = () => {
    inputImportFile.click();
  };
  const onImportChange = () => {
    const file = inputImportFile.files && inputImportFile.files[0];
    inputImportFile.value = '';
    if (!file) return;
    void handleImportFile(file);
  };
  const onExportBackupClick = () => {
    handleExportActiveBackup();
  };
  const onRetrySaveClick = () => {
    const runner =
      typeof onRetrySave === 'function' ? onRetrySave() : coordinator.retryAutoSave();
    void Promise.resolve(runner).then((res) => {
      if (res && res.ok) {
        showFeedback('Project saved.');
        return refreshProjects();
      }
      return null;
    });
  };
  const onStopGpuBtnClick = () => {
    void handleStopGpuClick();
  };
  const onServerSettingsClick = () => {
    if (typeof onOpenServerSettings === 'function') {
      onOpenServerSettings();
    } else if (coordinator.hasActiveEditorSession) {
      coordinator.returnToEditor();
      if (app && typeof app.setStudioTab === 'function') {
        app.setStudioTab('ai', { openSidebar: true, toggleIfSame: false, reason: 'menu-server-btn' });
      }
    }
  };
  const onFeedbackCloseClick = () => showFeedback('');

  const onNewProjectSubmit = (e) => {
    e.preventDefault();
    void submitNewProject();
  };
  const onCancelNewProject = () => {
    newProjectError.textContent = '';
    closeDialog(newProjectDialog);
  };
  const onRenameSubmit = (e) => {
    e.preventDefault();
    void submitRenameProject();
  };
  const onCancelRename = () => {
    pendingRenameId = null;
    renameError.textContent = '';
    closeDialog(renameDialog);
  };
  const onDeleteSubmit = (e) => {
    e.preventDefault();
    void confirmDeleteProject();
  };
  const onCancelDelete = () => {
    pendingDeletePrompt = null;
    closeDialog(deleteDialog);
  };

  btnReturnEditor.addEventListener('click', onReturnEditorClick);
  btnNewProject.addEventListener('click', onNewProjectClick);
  btnEmptyNew.addEventListener('click', onNewProjectClick);
  btnImport.addEventListener('click', onImportClick);
  btnEmptyImport.addEventListener('click', onImportClick);
  inputImportFile.addEventListener('change', onImportChange);
  btnExportBackup.addEventListener('click', onExportBackupClick);
  btnMenuSaveBackup.addEventListener('click', onExportBackupClick);
  btnMenuSaveRetry.addEventListener('click', onRetrySaveClick);
  btnMenuGpuStop.addEventListener('click', onStopGpuBtnClick);
  btnMenuServerTab.addEventListener('click', onServerSettingsClick);
  btnFeedbackClose.addEventListener('click', onFeedbackCloseClick);

  newProjectForm.addEventListener('submit', onNewProjectSubmit);
  btnCancelNewProject.addEventListener('click', onCancelNewProject);
  renameForm.addEventListener('submit', onRenameSubmit);
  btnCancelRename.addEventListener('click', onCancelRename);
  deleteForm.addEventListener('submit', onDeleteSubmit);
  btnCancelDelete.addEventListener('click', onCancelDelete);

  const presetHandlers = [];
  for (const pb of newPresetButtons) {
    const handler = () => {
      inputNewProjectWidth.value = pb.getAttribute('data-w') || '512';
      inputNewProjectHeight.value = pb.getAttribute('data-h') || '512';
      newProjectError.textContent = '';
    };
    pb.addEventListener('click', handler);
    presetHandlers.push({ pb, handler });
  }

  // Subscribe to coordinator & library updates
  const unsubCoordState = coordinator.subscribe((state) => {
    syncCoordinatorState(state);
  });
  const unsubCoordView = coordinator.on('view:change', ({ to } = {}) => {
    if (to === WORKSPACE_VIEWS.MENU) {
      void refreshProjects();
    }
  });
  const unsubCoordSaved = coordinator.on('project:saved', () => {
    if (coordinator.view === WORKSPACE_VIEWS.MENU) {
      void refreshProjects();
    }
  });
  const unsubLibrary = libraryStore.subscribe(() => {
    if (!destroyed && coordinator.view === WORKSPACE_VIEWS.MENU) {
      void refreshProjects();
    }
  });

  // Initial sync
  syncCoordinatorState(coordinator.getState());
  void refreshProjects();

  return {
    element: viewEl,
    cardGrid,
    newProjectDialog,
    renameDialog,
    deleteDialog,
    refreshProjects,
    openNewProjectDialog,
    submitNewProject,
    openRenameDialog,
    submitRenameProject,
    openDeleteDialog,
    confirmDeleteProject,
    handleImportFile,
    handleExportProject,
    handleExportActiveBackup,
    handleOpenProject,
    syncSaveStatus() {
      if (!destroyed) {
        renderSaveStatus(coordinator.getState());
      }
    },
    isAnyModalOpen() {
      return Boolean(newProjectDialog.open || renameDialog.open || deleteDialog.open);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      if (gpuTickInterval !== null) {
        clearInterval(gpuTickInterval);
        gpuTickInterval = null;
      }
      unsubCoordState();
      unsubCoordView();
      unsubCoordSaved();
      unsubLibrary();

      btnReturnEditor.removeEventListener('click', onReturnEditorClick);
      btnNewProject.removeEventListener('click', onNewProjectClick);
      btnEmptyNew.removeEventListener('click', onNewProjectClick);
      btnImport.removeEventListener('click', onImportClick);
      btnEmptyImport.removeEventListener('click', onImportClick);
      inputImportFile.removeEventListener('change', onImportChange);
      btnExportBackup.removeEventListener('click', onExportBackupClick);
      btnMenuSaveBackup.removeEventListener('click', onExportBackupClick);
      btnMenuSaveRetry.removeEventListener('click', onRetrySaveClick);
      btnMenuGpuStop.removeEventListener('click', onStopGpuBtnClick);
      btnMenuServerTab.removeEventListener('click', onServerSettingsClick);
      btnFeedbackClose.removeEventListener('click', onFeedbackCloseClick);

      newProjectForm.removeEventListener('submit', onNewProjectSubmit);
      btnCancelNewProject.removeEventListener('click', onCancelNewProject);
      renameForm.removeEventListener('submit', onRenameSubmit);
      btnCancelRename.removeEventListener('click', onCancelRename);
      deleteForm.removeEventListener('submit', onDeleteSubmit);
      btnCancelDelete.removeEventListener('click', onCancelDelete);

      for (const { pb, handler } of presetHandlers) {
        pb.removeEventListener('click', handler);
      }

      if (viewEl.parentNode) {
        viewEl.parentNode.removeChild(viewEl);
      }
    },
  };
}
