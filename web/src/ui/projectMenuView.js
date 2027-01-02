/**
 * Main Menu Project Library Overlay View for AssetInk Studio (Issue #93).
 *
 * Responsibilities:
 * - Renders a clean white-studio Figma/Photoshop-inspired Project Library overlay while
 *   keeping the mounted Editor workspace completely intact underneath.
 * - Displays project cards sorted newest-first with thumbnail, name, and last updated timestamp.
 * - Supports New Project, Open, Rename, Delete (with explicit project-name confirmation
 *   stating exported `.assetink.json` files on disk are preserved), Import `.assetink.json`,
 *   and export of saved projects. Unsaved work opens directly from the live canvas.
 * - Shows Retry and Export Project only when automatic saving fails.
 * - Displays live shared GPU / Studio session status (connected / starting / stopped, elapsed time,
 *   estimated cost, and Stop GPU button) synced 1-to-1 with the Editor's Server tab.
 * - 100% English runtime UI, zero innerHTML injection, zero external dependencies.
 */

import { validateCanvasDimensions } from '../canvas/coordinates.js';
import { ASPECT_RATIOS, fitLongEdge } from '../canvas/renderDimensions.js';
import { LayerStore, stripPngDataUrlPrefix } from '../canvas/layerStore.js';
import { PaletteStore } from '../canvas/paletteStore.js';
import { CONNECTION_STATES } from '../editor/connectionManager.js';
import { SAVE_STATUSES, WORKSPACE_VIEWS } from '../editor/projectSessionCoordinator.js';
import { MAX_PROJECT_NAME_LENGTH } from '../storage/projectLibraryStore.js';
import { PROJECT_FORMAT, PROJECT_SCHEMA_VERSION } from '../storage/projectFormat.js';
import { readFileAsText, triggerJsonDownload } from '../storage/projectStorage.js';
import { setTooltipAttrs } from './tooltip.js';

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

// Use the same editing gestures, IME handling and cancellation in the editor and library.
export function bindProjectNameEditor(button, { inputClass, onSave, onEditingChange }) {
  let input = null;
  let lastTap = null;

  function finish(save, restoreFocus = false) {
    if (!input) return;
    const field = input;
    input = null;
    const next = field.value.trim();
    field.remove();
    button.hidden = false;
    onEditingChange?.(false);
    if (restoreFocus) button.focus();
    if (save && next && next !== button.textContent) onSave(next);
  }

  function start() {
    if (input) return;
    lastTap = null;
    input = createEl(button.ownerDocument, 'input', {
      className: inputClass,
      attrs: { type: 'text', maxlength: MAX_PROJECT_NAME_LENGTH, autocomplete: 'off', 'aria-label': 'Project name' },
    });
    input.value = button.textContent;
    button.hidden = true;
    button.before(input);
    onEditingChange?.(true);
    input.addEventListener('keydown', (event) => {
      if (event.isComposing || event.keyCode === 229) return;
      if (event.key !== 'Enter' && event.key !== 'Escape') return;
      event.preventDefault();
      event.stopPropagation();
      finish(event.key === 'Enter', true);
    });
    input.addEventListener('focusout', () => finish(true));
    input.focus();
    input.select?.();
  }

  function click(event) {
    // Touch and stylus taps may not produce a native dblclick. Keyboard clicks have detail 0.
    const tap = event.pointerType !== 'mouse';
    const doubleTap = tap && lastTap != null && event.timeStamp - lastTap < 400;
    if (event.detail === 0 || doubleTap) {
      start();
    } else {
      lastTap = tap ? event.timeStamp : null;
    }
  }

  button.addEventListener('dblclick', start);
  button.addEventListener('click', click);
  return {
    commit() { finish(true); },
    cancel() { finish(false); },
    destroy() {
      finish(false);
      button.removeEventListener('dblclick', start);
      button.removeEventListener('click', click);
    },
  };
}

function createAspectRatioPicker(doc) {
  const element = createEl(doc, 'div', { className: 'project-ratio-picker' });
  const header = createEl(doc, 'div', { className: 'project-ratio-header' });
  header.appendChild(createEl(doc, 'span', { id: 'project-ratio-label', text: 'Aspect Ratio' }));
  const orientation = createEl(doc, 'div', {
    className: 'project-ratio-orientation',
    attrs: { role: 'group', 'aria-label': 'Orientation' },
  });
  const portrait = createEl(doc, 'button', {
    className: 'btn', id: 'btn-new-project-portrait', text: 'Portrait', attrs: { type: 'button' },
  });
  const landscape = createEl(doc, 'button', {
    className: 'btn', id: 'btn-new-project-landscape', text: 'Landscape', attrs: { type: 'button' },
  });
  orientation.appendChild(portrait);
  orientation.appendChild(landscape);
  header.appendChild(orientation);
  element.appendChild(header);

  const options = createEl(doc, 'div', {
    id: 'menu-new-project-presets',
    className: 'project-ratio-options',
    attrs: { role: 'group', 'aria-labelledby': 'project-ratio-label' },
  });
  element.appendChild(options);
  const cards = ASPECT_RATIOS.map((ratio) => {
    const button = createEl(doc, 'button', {
      className: 'btn project-ratio-card', attrs: { type: 'button', 'data-ratio': ratio.label },
    });
    const shape = createEl(doc, 'span', {
      className: 'project-ratio-shape', attrs: { 'aria-hidden': 'true' },
    });
    const label = createEl(doc, 'span');
    button.appendChild(shape);
    button.appendChild(label);
    options.appendChild(button);
    return { ratio, button, shape, label };
  });

  let selected = ASPECT_RATIOS[0];
  let horizontal = false;

  function update() {
    portrait.setAttribute('aria-pressed', String(!horizontal));
    landscape.setAttribute('aria-pressed', String(horizontal));
    for (const { ratio, button, shape, label } of cards) {
      button.setAttribute('aria-pressed', String(selected === ratio));
      label.textContent = horizontal && ratio.label.includes(':') ? `${ratio.h}:${ratio.w}` : ratio.label;
      const { width, height } = fitLongEdge(ratio.w, ratio.h, 24);
      shape.style.width = `${horizontal ? height : width}px`;
      shape.style.height = `${horizontal ? width : height}px`;
    }
  }

  function choose(event) {
    const button = event.target.closest('button');
    if (button === portrait || button === landscape) {
      horizontal = button === landscape;
    } else {
      const card = cards.find((item) => item.button === button);
      if (!card) return;
      selected = card.ratio;
    }
    update();
  }
  element.addEventListener('click', choose);
  return {
    element,
    reset() {
      selected = ASPECT_RATIOS[0];
      horizontal = false;
      update();
    },
    dimensions() {
      return horizontal ? fitLongEdge(selected.h, selected.w) : fitLongEdge(selected.w, selected.h);
    },
    destroy() {
      element.removeEventListener('click', choose);
    },
  };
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
 * Format an ISO timestamp into a concise, deterministic English date for project cards.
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
    }).format(date);
  } catch {
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return `${months[date.getMonth()]} ${date.getDate()}, ${date.getFullYear()}`;
  }
}

// Keep tracking writes without moving toolbar controls or announcing each stroke.
export function describeSaveStatus(state) {
  const status = state?.saveStatus || SAVE_STATUSES.IDLE;
  const showRecovery = status === SAVE_STATUSES.FAILED;
  return {
    status,
    showRecovery,
    text: showRecovery ? 'Save failed' : '',
    errorMessage: showRecovery ? state.lastSaveError?.message || 'Browser storage save failed.' : '',
  };
}

/**
 * Map `coordinator.getSharedGpuStatus()` into a crisp English summary for the Main Menu footer.
 */
export function describeSharedGpuStatus(gpu) {
  const safe = gpu || {};
  const phase = safe.sessionState || 'off';
  const elapsed = safe.formattedElapsed || '00:00:00';

  if (STOPPING_STUDIO_PHASES.has(phase)) {
    return {
      cls: 'is-starting',
      label: 'Stopping GPU...',
      elapsed,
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
      note,
      canStop: true,
    };
  }

  let stopNote = 'Works offline';
  if (safe.stopReason === 'manual') stopNote = '';
  else if (safe.stopReason === 'idle') stopNote = 'Auto-stopped (idle)';
  else if (safe.stopReason === 'limit') stopNote = 'Stopped (session limit)';
  else if (safe.stopReason === 'error' || phase === 'error') stopNote = safe.message || 'GPU error';

  return {
    cls: phase === 'error' ? 'is-error' : 'is-stopped',
    label: 'GPU Stopped',
    elapsed,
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
  const layers = tempLayerStore.getLayers();
  const firstLayer = layers[0];
  const drawingPngBase64 = stripPngDataUrlPrefix(firstLayer.drawingCanvas.toDataURL('image/png'));
  const committedPngBase64 = stripPngDataUrlPrefix(firstLayer.committedCanvas.toDataURL('image/png'));
  const semanticMaskBase64 = firstLayer.semanticMask.toBase64();

  const projectData = {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: new Date().toISOString(),
    canvas: {
      width: dims.width,
      height: dims.height,
    },
    active_layer_id: tempLayerStore.activeLayerId,
    layer_seq: tempLayerStore._layerSeq,
    layers: layers.map((layer) => ({
      layer_id: layer.id,
      name: layer.name,
      visible: Boolean(layer.visible),
      opacity: layer.opacity,
      auto_preview_enabled: Boolean(layer.autoPreviewEnabled),
      edit_revision: layer.editRevision,
      drawing_png_base64: drawingPngBase64,
      committed_png_base64: committedPngBase64,
      semantic_mask_u16_base64: semanticMaskBase64,
    })),
    region_mask_png_base64: null,
    palette: {
      version: 1,
      idSeq: rawPalette.idSeq,
      maskIndexSeq: rawPalette.maskIndexSeq,
      globalPrompt: '',
      negativePrompt: '',
      referenceImage: null,
      activeMaterialId: rawPalette.activeMaterialId,
      materials: rawPalette.materials.map((m) => {
        const colors = Array.isArray(m.paletteColors) ? m.paletteColors.slice() : [m.color];
        const opacities =
          Array.isArray(m.paletteOpacities) && m.paletteOpacities.length === colors.length
            ? m.paletteOpacities.slice()
            : colors.map(() => m.opacity);
        return {
          id: m.id,
          maskIndex: m.maskIndex,
          name: m.name,
          prompt: m.prompt,
          color: m.color,
          palette_colors: colors,
          palette_opacities: opacities,
          opacity: m.opacity,
        };
      }),
    },
    settings: {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      generation_strength: null,
      show_previews: false,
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
  brandWrap.appendChild(brandImg);
  brandWrap.appendChild(
    createEl(doc, 'h1', { className: 'project-menu-title', text: 'AssetInk' })
  );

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
  const gpuNoteEl = createEl(doc, 'span', {
    id: 'menu-gpu-note',
    className: 'menu-gpu-note',
    text: 'Works offline',
  });
  gpuMetrics.appendChild(gpuElapsedEl);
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
    desc: 'Disconnects all projects.',
    disabledDesc: 'GPU session is already stopped',
    placement: 'top',
  });

  gpuBar.appendChild(gpuPill);
  gpuBar.appendChild(gpuMetrics);
  gpuBar.appendChild(btnMenuGpuStop);

  // Header Primary Action Buttons
  const actionsWrap = createEl(doc, 'div', { className: 'project-menu-actions' });
  const inputImportFile = createEl(doc, 'input', {
    id: 'menu-import-file-input',
    className: 'storage-hidden-input',
    attrs: {
      type: 'file',
      accept: '.json,application/json,.assetink.json',
      'aria-label': 'Import Project',
    },
  });

  const btnImport = createEl(doc, 'button', {
    id: 'btn-menu-import',
    className: 'btn',
    text: 'Import Project',
    attrs: { type: 'button' },
  });

  const btnNewProject = createEl(doc, 'button', {
    id: 'btn-menu-new-project',
    className: 'btn btn-primary',
    text: 'New Project',
    attrs: { type: 'button' },
  });

  actionsWrap.appendChild(inputImportFile);
  actionsWrap.appendChild(btnImport);
  actionsWrap.appendChild(btnNewProject);

  headerInner.appendChild(brandWrap);
  headerInner.appendChild(actionsWrap);
  headerEl.appendChild(headerInner);
  viewEl.appendChild(headerEl);

  // --- Main Content Body ---
  const bodyEl = createEl(doc, 'div', { className: 'project-menu-body' });

  // Save failure recovery
  const menuSaveBar = createEl(doc, 'div', {
    id: 'menu-save-bar',
    className: 'menu-save-bar is-hidden',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  const menuSaveInfo = createEl(doc, 'div', { className: 'menu-save-info' });
  const menuActiveLabel = createEl(doc, 'span', {
    id: 'menu-active-project-label',
    className: 'menu-active-project-label',
    text: 'Untitled Project',
  });
  const menuSavePill = createEl(doc, 'span', {
    id: 'menu-save-pill',
    className: 'save-status-pill',
    attrs: { 'data-save-status': SAVE_STATUSES.IDLE },
  });
  const menuSaveDot = createEl(doc, 'span', {
    className: 'save-status-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  const menuSaveText = createEl(doc, 'span', {
    id: 'menu-save-text',
    className: 'save-status-text',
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
    text: 'Export Project',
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
  bodyEl.appendChild(
    createEl(doc, 'h2', { className: 'project-grid-title', text: 'Projects' })
  );

  // Project Card Grid
  const cardGrid = createEl(doc, 'div', {
    id: 'project-card-grid',
    className: 'project-card-grid',
    attrs: { role: 'list', 'aria-label': 'Projects' },
  });
  bodyEl.appendChild(cardGrid);

  // Empty State
  const emptyState = createEl(doc, 'div', {
    id: 'project-menu-empty',
    className: 'project-menu-empty',
  });
  emptyState.appendChild(
    createEl(doc, 'h3', { className: 'project-empty-title', text: 'No projects yet' })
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
    text: 'Import Project',
    attrs: { type: 'button' },
  });
  emptyActions.appendChild(btnEmptyNew);
  emptyActions.appendChild(btnEmptyImport);
  emptyState.appendChild(emptyActions);
  bodyEl.appendChild(emptyState);

  viewEl.appendChild(bodyEl);

  // Keep the session controls visible while only the project list scrolls.
  const footerEl = createEl(doc, 'footer', { className: 'project-menu-footer' });
  footerEl.appendChild(gpuBar);
  viewEl.appendChild(footerEl);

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

  const ratioPicker = createAspectRatioPicker(doc);
  newProjectForm.appendChild(ratioPicker.element);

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

  // --- Modal 2: Explicit Delete Confirmation Dialog ---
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
  let visitedEditor = false;
  let liveThumbnail;
  let editingName = false;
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
    gpuNoteEl.textContent = info.note || '';
    gpuNoteEl.classList.toggle('is-hidden', !info.note);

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
    const showRecovery = effectiveState?.hasActiveEditorSession && desc.showRecovery;
    menuSaveBar.classList.toggle('is-hidden', !showRecovery);

    menuActiveLabel.textContent = effectiveState?.activeProjectName || 'Untitled Project';

    menuSavePill.setAttribute('data-save-status', desc.status);
    menuSaveText.textContent = desc.text;

    menuSaveErrorDetail.textContent = desc.errorMessage;
    menuSaveErrorDetail.classList.toggle('is-hidden', !desc.showRecovery);
    btnMenuSaveRetry.classList.toggle('is-hidden', !desc.showRecovery);
    btnMenuSaveBackup.classList.toggle('is-hidden', !desc.showRecovery);
  }

  function renderProjectCards(stored, state = coordinator.getState()) {
    // Status updates must not replace an input while the user is typing.
    if (state.view !== WORKSPACE_VIEWS.MENU || editingName) return;
    const activeId = state.activeProjectId;
    const hasWork = state.hasActiveEditorSession && (visitedEditor || activeId || state.isDirty);
    const unsaved = !activeId || state.isDirty;
    let projects = stored;
    let live = null;
    // The editor can be newer than IndexedDB, or accessible even when the library fails.
    if (hasWork && (unsaved || !stored.some((project) => project.id === activeId))) {
      // Encode once per visit, not on every GPU status update.
      if (liveThumbnail === undefined) liveThumbnail = coordinator.captureCurrentThumbnail() || null;
      live = {
        id: activeId,
        name: state.activeProjectName || 'Untitled Project',
        thumbnailDataUrl: liveThumbnail,
      };
      projects = [live, ...stored.filter((project) => project.id !== activeId)];
    }
    cardGrid.innerHTML = '';

    const isEmpty = projects.length === 0;
    emptyState.classList.toggle('is-hidden', !isEmpty);
    cardGrid.classList.toggle('is-hidden', isEmpty);

    for (const proj of projects) {
      const isLive = proj === live;
      const isActive = isLive || proj.id === activeId;
      const card = createEl(doc, 'article', {
        className: `project-card${isActive ? ' is-active' : ''}`,
        attrs: {
          role: 'listitem',
          'aria-current': isActive ? 'true' : null,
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
      }

      card.appendChild(thumbBtn);

      const cardBody = createEl(doc, 'div', { className: 'project-card-body' });
      const name = createEl(doc, isLive ? 'h3' : 'button', {
        className: 'project-card-name',
        text: proj.name,
        attrs: isLive ? null : { type: 'button', 'aria-label': `Rename ${proj.name}` },
      });
      cardBody.appendChild(name);

      if (proj.updatedAt) {
        cardBody.appendChild(
          createEl(doc, 'span', {
            className: 'project-card-updated',
            text: formatProjectTimestamp(proj.updatedAt),
            attrs: { 'data-updated-at': proj.updatedAt },
          })
        );
      }
      card.appendChild(cardBody);
      cardGrid.appendChild(card);

      thumbBtn.addEventListener('click', () => {
        if (isLive) {
          app.returnToEditor();
        } else {
          void handleOpenProject(proj.id);
        }
      });

      // Storage actions must never target an older snapshot behind an unsaved thumbnail.
      if (isLive) continue;
      bindProjectNameEditor(name, {
        inputClass: 'project-card-name-input',
        onEditingChange: editing => { editingName = editing; },
        async onSave(nextName) {
          if (destroyed) return;
          try {
            await coordinator.renameProject(proj.id, nextName);
            await refreshProjects();
          } catch (err) {
            showFeedback(err?.message || 'Failed to rename project.', { isError: true });
          }
        },
      });

      const cardActions = createEl(doc, 'div', { className: 'project-card-actions' });
      const btnExport = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle',
        text: 'Export',
        attrs: {
          type: 'button',
          'data-action': 'export',
          'data-project-id': proj.id,
          'aria-label': `Export — ${proj.name}`,
          'data-tooltip-title': 'Export Project (.assetink.json)',
          'data-tooltip-placement': 'top',
        },
      });
      const btnDelete = createEl(doc, 'button', {
        className: 'btn btn-xs btn-subtle project-card-delete-btn',
        text: 'Delete',
        attrs: { type: 'button', 'data-action': 'delete', 'data-project-id': proj.id },
      });

      cardActions.appendChild(btnExport);
      cardActions.appendChild(btnDelete);
      cardBody.appendChild(cardActions);

      btnExport.addEventListener('click', () => {
        void handleExportProject(proj.id);
      });
      btnDelete.addEventListener('click', () => {
        void openDeleteDialog(proj.id);
      });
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

    if (!isMenuVisible) {
      // The app mounts an unused blank canvas underneath the library at startup.
      visitedEditor = true;
      liveThumbnail = undefined;
    }

    renderSaveStatus(state);
    renderGpuStatus(state.gpu);
    syncGpuTimer(state);

    if (isMenuVisible) {
      renderProjectCards(cachedProjects, state);
    }
  }

  // --- Action Handlers ---

  function openNewProjectDialog() {
    inputNewProjectName.value = suggestNextUntitledName(cachedProjects);
    ratioPicker.reset();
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
    newProjectError.textContent = '';
    const bundle = buildBlankProjectBundle({
      ...ratioPicker.dimensions(),
      createCanvas: app && app.layerStore ? app.layerStore._createCanvas : null,
    });

    const res = await coordinator.createAndOpenProject({
      name: rawName,
      projectData: bundle.projectData,
      thumbnailDataUrl: bundle.thumbnailDataUrl,
    });

    if (!res.ok) {
      if (res.cancelled) {
        return res;
      }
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
      if (res.cancelled) {
        return res;
      }
      const msg =
        (res.error && res.error.message) ||
        (res.reason === 'save_failed'
          ? 'Save failed. Choose Retry or Export Project.'
          : 'Failed to open project.');
      showFeedback(msg, { isError: true });
      return res;
    }
    return res;
  }

  async function openDeleteDialog(projectId) {
    try {
      const guard = app && app.unconfirmedPreviewGuard;
      if (
        projectId === coordinator.activeProjectId &&
        guard &&
        typeof guard.hasActionableUnconfirmed === 'function' &&
        guard.hasActionableUnconfirmed()
      ) {
        const guardRes = await guard.guardProjectLeave({
          reason: 'project_leave',
          afterApply: async () => {
            if (coordinator.activeProjectId) {
              return coordinator.flushAutoSave({ trigger: 'delete_preview_apply' });
            }
            return { ok: true };
          },
          action: () => ({ ok: true }),
        });
        if (!guardRes.ok) {
          return null;
        }
      }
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
      const guard = app && app.unconfirmedPreviewGuard;
      if (
        projectId === coordinator.activeProjectId &&
        guard &&
        typeof guard.hasActionableUnconfirmed === 'function' &&
        guard.hasActionableUnconfirmed()
      ) {
        const guardRes = await guard.guardExport(
          null,
          async () => {
            const exported = await libraryStore.exportProjectFileJson(projectId, { pretty: true });
            downloadProjectJson(exported.jsonText, exported.filename);
            coordinator.recordUserActivity('menu-action');
            showFeedback(`Exported ${exported.filename}.`);
            return { ok: true, ...exported };
          },
          {
            reason: 'export_project',
            afterApply: async () => coordinator.flushAutoSave({ trigger: 'export_project' }),
          }
        );
        if (!guardRes.ok) {
          return { ok: false, cancelled: guardRes.status === 'cancelled', reason: guardRes.reason };
        }
        return guardRes.result;
      }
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
    const runBackup = () => {
      try {
        const backup = coordinator.exportActiveProjectBackupJson({ pretty: true });
        downloadProjectJson(backup.jsonText, backup.filename);
        showFeedback(`Exported ${backup.filename}.`);
        return backup;
      } catch (err) {
        const msg = err && err.message ? err.message : 'Failed to export project.';
        showFeedback(msg, { isError: true });
        return { ok: false, error: msg };
      }
    };
    const guard = app && app.unconfirmedPreviewGuard;
    if (guard && typeof guard.hasActionableUnconfirmed === 'function' && guard.hasActionableUnconfirmed()) {
      return guard
        .guardExport(null, runBackup, { reason: 'export_project' })
        .then((res) => (res.ok ? res.result : { ok: false, cancelled: res.status === 'cancelled', reason: res.reason }));
    }
    return runBackup();
  }

  async function handleImportFile(fileOrText, { name = '' } = {}) {
    try {
      const guard = app && app.unconfirmedPreviewGuard;
      if (guard && typeof guard.hasActionableUnconfirmed === 'function' && guard.hasActionableUnconfirmed()) {
        const guardRes = await guard.guardProjectLeave({
          reason: 'project_import',
          afterApply: async () => {
            if (coordinator.activeProjectId) {
              return coordinator.flushAutoSave({ trigger: 'import_preview_apply' });
            }
            return { ok: true };
          },
          action: () => ({ ok: true }),
        });
        if (!guardRes.ok) {
          return { ok: false, cancelled: guardRes.status === 'cancelled', reason: guardRes.reason };
        }
      }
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
      let thumbnailDataUrl = null;
      try {
        const parsed = JSON.parse(jsonText);
        const layers = Array.isArray(parsed?.layers) ? parsed.layers : [];
        const topVisible =
          [...layers].reverse().find((l) => l && l.visible !== false) || layers[layers.length - 1];
        const b64 = topVisible?.committed_png_base64 || topVisible?.drawing_png_base64 || '';
        if (typeof b64 === 'string' && b64.length > 0) {
          thumbnailDataUrl = `data:image/png;base64,${b64}`;
        }
      } catch {
        // Let importProjectFileJson throw the canonical validation error.
      }
      const created = await libraryStore.importProjectFileJson(jsonText, {
        name: resolvedName,
        thumbnailDataUrl,
      });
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
        showFeedback('');
        return refreshProjects();
      }
      return null;
    });
  };
  const onStopGpuBtnClick = () => {
    void handleStopGpuClick();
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
  const onDeleteSubmit = (e) => {
    e.preventDefault();
    void confirmDeleteProject();
  };
  const onCancelDelete = () => {
    pendingDeletePrompt = null;
    closeDialog(deleteDialog);
  };

  btnNewProject.addEventListener('click', onNewProjectClick);
  btnEmptyNew.addEventListener('click', onNewProjectClick);
  btnImport.addEventListener('click', onImportClick);
  btnEmptyImport.addEventListener('click', onImportClick);
  inputImportFile.addEventListener('change', onImportChange);
  btnMenuSaveBackup.addEventListener('click', onExportBackupClick);
  btnMenuSaveRetry.addEventListener('click', onRetrySaveClick);
  btnMenuGpuStop.addEventListener('click', onStopGpuBtnClick);
  btnFeedbackClose.addEventListener('click', onFeedbackCloseClick);

  newProjectForm.addEventListener('submit', onNewProjectSubmit);
  btnCancelNewProject.addEventListener('click', onCancelNewProject);
  deleteForm.addEventListener('submit', onDeleteSubmit);
  btnCancelDelete.addEventListener('click', onCancelDelete);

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
    deleteDialog,
    refreshProjects,
    openNewProjectDialog,
    submitNewProject,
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
      return Boolean(
        newProjectDialog.open ||
          deleteDialog.open ||
          (app && app.unconfirmedPreviewGuard && app.unconfirmedPreviewGuard.isOpen())
      );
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

      btnNewProject.removeEventListener('click', onNewProjectClick);
      btnEmptyNew.removeEventListener('click', onNewProjectClick);
      btnImport.removeEventListener('click', onImportClick);
      btnEmptyImport.removeEventListener('click', onImportClick);
      inputImportFile.removeEventListener('change', onImportChange);
      btnMenuSaveBackup.removeEventListener('click', onExportBackupClick);
      btnMenuSaveRetry.removeEventListener('click', onRetrySaveClick);
      btnMenuGpuStop.removeEventListener('click', onStopGpuBtnClick);
      btnFeedbackClose.removeEventListener('click', onFeedbackCloseClick);

      newProjectForm.removeEventListener('submit', onNewProjectSubmit);
      btnCancelNewProject.removeEventListener('click', onCancelNewProject);
      deleteForm.removeEventListener('submit', onDeleteSubmit);
      btnCancelDelete.removeEventListener('click', onCancelDelete);

      ratioPicker.destroy();

      if (viewEl.parentNode) {
        viewEl.parentNode.removeChild(viewEl);
      }
    },
  };
}
