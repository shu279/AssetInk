/**
 * Connection & Generation UI panels for Issue #10.
 *
 * Mounts cleanly into existing web/src/app.js extension slots:
 * - `topbar`: compact connection status pill + auto-preview pause & stop quick controls
 * - `generation`: server URL CRUD, connect/disconnect/reconnect, /health & /capabilities readout,
 *   distinct connection_error vs generation_error banners with retry, auto-preview pause vs stop,
 *   and 1-shot manual sketch test send with non-destructive preview display.
 */

import { ERROR_KINDS } from '../api/client.js';
import { CONNECTION_STATES, isTestServer } from './connectionManager.js';
import { stripPngDataUrlPrefix } from '../canvas/layerStore.js';
import {
  ensurePromptSuggestionStyles,
  isPromptSuggestionsSupported,
  createSuggestionChipsContainer,
  renderSuggestionChips,
  attachPalettePromptSuggestions,
} from '../canvas/palettePanel.js';
import {
  PROMPT_SUGGESTION_STATUS,
  applyUndoableTextareaReplacement,
} from './promptSuggestionController.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

const SERVER_STATUS_LABELS = Object.freeze({
  starting: 'Starting (loading models)',
  ready: 'Ready',
  busy: 'Busy (generating)',
  error: 'Server Error',
});

const GLOBAL_REF_SLOT_STYLE_ID = 'assetink-global-ref-slot-styles';
const GLOBAL_REF_SUPPORTED_FORMATS_TEXT = 'PNG, JPEG, or WebP';
const GLOBAL_REF_SLOT_CSS = `
.editor-ref-dropzone.editor-ref-slot {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  min-width: 0;
  min-height: 112px;
  padding: 8px;
  border-radius: 8px;
  border: 1.5px dashed var(--border-strong, #c8cfd9);
  background: var(--bg-surface-2, #f1f3f7);
  color: var(--text-muted, #5b6475);
  cursor: pointer;
  overflow: hidden;
  touch-action: manipulation;
  transition: border-color 0.14s ease, background-color 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
}

.editor-ref-dropzone.editor-ref-slot:hover {
  border-color: var(--accent, #2563eb);
  background: #f5f8ff;
  color: var(--accent, #2563eb);
}

.editor-ref-dropzone.editor-ref-slot:focus-visible {
  border-color: var(--accent, #2563eb);
  background: #f5f8ff;
  color: var(--accent, #2563eb);
  outline: 2px solid var(--accent-ring, #2563eb);
  outline-offset: 1px;
}

.editor-ref-dropzone.editor-ref-slot.has-image {
  border-style: solid;
  border-color: var(--border-strong, #c8cfd9);
  background-color: #ffffff;
  background-image:
    linear-gradient(45deg, #e5e8ef 25%, transparent 25%),
    linear-gradient(-45deg, #e5e8ef 25%, transparent 25%),
    linear-gradient(45deg, transparent 75%, #e5e8ef 75%),
    linear-gradient(-45deg, transparent 75%, #e5e8ef 75%);
  background-size: 14px 14px;
  background-position: 0 0, 0 7px, 7px -7px, -7px 0;
  padding: 6px;
}

.editor-ref-dropzone.editor-ref-slot.has-image:hover {
  border-color: var(--accent, #2563eb);
  box-shadow: inset 0 0 0 1px rgba(37, 99, 235, 0.22);
}

.editor-ref-dropzone.editor-ref-slot.has-image:focus-visible {
  border-color: var(--accent, #2563eb);
  outline: 2px solid var(--accent-ring, #2563eb);
  outline-offset: 1px;
}

.editor-ref-dropzone.editor-ref-slot.is-dragover {
  border-style: dashed;
  border-color: var(--accent, #2563eb);
  background-color: #eff6ff;
  color: var(--accent-hover, #1d4ed8);
  box-shadow: inset 0 0 0 2px rgba(37, 99, 235, 0.24);
}

.editor-ref-empty {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  min-height: 92px;
  pointer-events: none;
}

.editor-ref-plus {
  font-size: 28px;
  font-weight: 400;
  line-height: 1;
  user-select: none;
  -webkit-user-select: none;
}

.editor-ref-thumb-stage {
  display: flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  min-width: 0;
  min-height: 92px;
  padding: 4px 34px;
  box-sizing: border-box;
}

.editor-ref-thumb-stage .editor-ref-thumb {
  max-width: 100%;
  max-height: 152px;
  width: auto;
  height: auto;
  display: block;
  border-radius: 5px;
  object-fit: contain;
}

.editor-ref-remove-btn {
  position: absolute;
  top: 6px;
  right: 6px;
  z-index: 2;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  min-width: 26px;
  min-height: 26px;
  padding: 0;
  border-radius: 999px;
  border: 1px solid rgba(17, 24, 39, 0.18);
  background: rgba(255, 255, 255, 0.94);
  color: var(--text, #111827);
  font: inherit;
  font-size: 16px;
  font-weight: 600;
  line-height: 1;
  cursor: pointer;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.16);
  touch-action: manipulation;
  transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease, transform 0.08s ease;
}

.editor-ref-remove-btn:hover:not(:disabled) {
  background: #fef2f2;
  border-color: #ef4444;
  color: #b91c1c;
}

.editor-ref-remove-btn:focus-visible {
  background: #fef2f2;
  border-color: #ef4444;
  color: #b91c1c;
  outline: 2px solid var(--accent-ring, #2563eb);
  outline-offset: 1px;
}

.editor-ref-remove-btn:active:not(:disabled) {
  transform: scale(0.94);
}

.editor-ref-slot .is-hidden,
.editor-ref-remove-btn[hidden] {
  display: none !important;
}

#editor-ref-status.is-error {
  color: var(--danger, #dc2626);
  font-weight: 500;
}

@media (max-width: 1180px) {
  .editor-ref-dropzone.editor-ref-slot {
    min-height: 98px;
  }

  .editor-ref-empty,
  .editor-ref-thumb-stage {
    min-height: 82px;
  }

  .editor-ref-thumb-stage {
    padding: 4px 36px;
  }

  .editor-ref-remove-btn {
    width: 28px;
    height: 28px;
    min-width: 28px;
    min-height: 28px;
  }
}
`;

function ensureGlobalRefSlotStyles(doc) {
  if (!doc || typeof doc.createElement !== 'function') return;
  if (typeof doc.getElementById === 'function' && doc.getElementById(GLOBAL_REF_SLOT_STYLE_ID)) {
    return;
  }
  const host = doc.head || doc.body || doc.documentElement;
  if (!host || typeof host.appendChild !== 'function') return;
  const styleEl = doc.createElement('style');
  styleEl.id = GLOBAL_REF_SLOT_STYLE_ID;
  styleEl.textContent = GLOBAL_REF_SLOT_CSS;
  host.appendChild(styleEl);
}

function isDescendantOf(parent, node) {
  let cur = node;
  while (cur) {
    if (cur === parent) return true;
    cur = cur.parentNode;
  }
  return false;
}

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

function describeConnectionBadge(state) {
  if (state.connectionState === CONNECTION_STATES.CONNECTING) {
    return { cls: 'is-connecting', text: 'Connecting...' };
  }
  if (state.connectionState === CONNECTION_STATES.ERROR) {
    return { cls: 'is-error', text: 'Connection Error' };
  }
  if (state.connectionState === CONNECTION_STATES.DISCONNECTED) {
    return { cls: 'is-disconnected', text: 'Offline' };
  }
  if (state.serverStatus === 'starting') {
    return { cls: 'is-starting', text: 'Starting...' };
  }
  if (state.serverStatus === 'error') {
    return { cls: 'is-error', text: 'Server Error' };
  }
  if (isTestServer(state.health)) {
    const busy = state.hasActiveJobs || state.serverStatus === 'busy';
    return {
      cls: busy ? 'is-busy is-test' : 'is-ready is-test',
      text: busy ? 'No AI · Busy' : 'No AI (Test)',
    };
  }
  if (state.hasActiveJobs) {
    return { cls: 'is-busy', text: `Generating (${state.activeJobs.length})` };
  }
  if (state.serverStatus === 'busy') {
    return { cls: 'is-busy', text: 'Connected · Busy' };
  }
  const kind = state.health && state.health.server_kind ? state.health.server_kind : '';
  return {
    cls: 'is-ready',
    text: kind === 'gpu' ? 'Connected' : (kind ? `Connected (${kind})` : 'Connected · Ready'),
  };
}

function describePreviousState(prevState) {
  switch (prevState) {
    case 'queued':
      return 'queued';
    case 'running':
      return 'running';
    case 'cancelled':
      return 'cancelled';
    case 'finished':
      return 'finished';
    default:
      return prevState || 'unknown';
  }
}

function createCapChip(doc, label, supported) {
  const chip = createEl(doc, 'span', {
    className: `editor-cap-chip ${supported ? 'is-supported' : 'is-unsupported'}`,
    text: `${label}: ${supported ? 'Yes' : 'No'}`,
  });
  return chip;
}

/**
 * Mount the server status, preview controls and editor panels through `app.registerPanel(...)`.
 */
export function mountEditorPanels({
  app,
  manager,
  autoPreview = null,
  streamPreview = null,
  manualFinish = null,
  paletteStore = null,
  generationSettings = null,
  promptSuggestions = null,
  getProjectContext = null,
  root = document,
}) {
  const doc = (root && (root.ownerDocument || root)) || document;
  ensureGlobalRefSlotStyles(doc);
  ensurePromptSuggestionStyles(doc);
  const genSettings =
    generationSettings ||
    (manager && typeof manager.getGenerationSettings === 'function'
      ? manager.getGenerationSettings()
      : null);

  const svgNS = 'http://www.w3.org/2000/svg';
  function createSvgIcon(paths, size = 15) {
    const svg = doc.createElementNS(svgNS, 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', String(size));
    svg.setAttribute('height', String(size));
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    for (const d of paths) {
      const p = doc.createElementNS(svgNS, 'path');
      p.setAttribute('d', d);
      svg.appendChild(p);
    }
    return svg;
  }

  // --- 1. Topbar compact status & quick icon controls ---
  const topbarEl = createEl(doc, 'div', {
    id: 'editor-topbar-widget',
    className: 'editor-topbar-widget',
    attrs: { role: 'group', 'aria-label': 'AI controls' },
  });

  const statusPill = createEl(doc, 'button', {
    id: 'editor-topbar-status',
    className: 'btn editor-status-pill is-disconnected',
    attrs: { type: 'button', 'aria-live': 'polite' },
  });
  setTooltipAttrs(statusPill, {
    title: 'Server Status',
    desc: 'Click to open Server',
    placement: 'bottom',
  });
  const statusDot = createEl(doc, 'span', {
    className: 'editor-status-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  const statusText = createEl(doc, 'span', {
    id: 'editor-topbar-status-text',
    className: 'editor-status-text',
    text: 'Offline',
  });
  statusPill.appendChild(statusDot);
  statusPill.appendChild(statusText);

  const btnTopbarPause = createEl(doc, 'button', {
    id: 'editor-btn-topbar-pause',
    className: 'btn btn-icon btn-xs editor-topbar-btn editor-generate-toggle',
    attrs: {
      type: 'button',
      'aria-pressed': 'false',
      'data-generate-state': 'idle',
    },
  });
  const pauseIconWrap = createEl(doc, 'span', {
    className: 'editor-topbar-icon-wrap editor-generate-icon-wrap',
    attrs: { 'aria-hidden': 'true' },
  });
  const pauseSrLabel = createEl(doc, 'span', {
    className: 'sr-only',
    text: 'Pause Generate',
  });
  const iconGearSvg = createSvgIcon(
    [
      'M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0z',
      'M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z',
    ],
    16
  );
  iconGearSvg.setAttribute('class', 'editor-generate-gear-icon');
  const iconPauseSlashSvg = createSvgIcon(['M4 4l16 16'], 16);
  iconPauseSlashSvg.setAttribute('class', 'editor-generate-pause-slash');
  const gearActiveDot = createEl(doc, 'span', {
    className: 'editor-generate-active-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  pauseIconWrap.appendChild(iconGearSvg);
  pauseIconWrap.appendChild(iconPauseSlashSvg);
  pauseIconWrap.appendChild(gearActiveDot);
  btnTopbarPause.appendChild(pauseIconWrap);
  btnTopbarPause.appendChild(pauseSrLabel);
  setTooltipAttrs(btnTopbarPause, {
    title: 'Pause Generate',
    desc: 'Pause automatic generation across all layers',
    placement: 'bottom',
  });

  const btnTopbarStop = createEl(doc, 'button', {
    id: 'editor-btn-topbar-stop',
    className: 'btn btn-icon btn-xs editor-btn-danger editor-topbar-btn',
    attrs: {
      type: 'button',
      disabled: 'disabled',
    },
  });
  const iconStopSvg = createSvgIcon(['M6 6h12v12H6z'], 13);
  const stopSrLabel = createEl(doc, 'span', {
    className: 'sr-only',
    text: 'Stop Generation',
  });
  btnTopbarStop.appendChild(iconStopSvg);
  btnTopbarStop.appendChild(stopSrLabel);
  setTooltipAttrs(btnTopbarStop, {
    title: 'Stop Generation',
    desc: 'Cancel active or queued generation requests on the server',
    disabledDesc: 'No active generation jobs running',
    placement: 'bottom',
  });

  statusPill.addEventListener('click', () => {
    if (app && typeof app.setStudioTab === 'function') {
      app.setStudioTab('ai', { openSidebar: true, toggleIfSame: false, reason: 'status-pill-click' });
    }
  });

  function previewButton(id, title, desc, paths) {
    const button = createEl(doc, 'button', {
      id,
      className: 'btn btn-icon editor-topbar-btn',
      attrs: { type: 'button', disabled: 'disabled', 'aria-description': desc },
    });
    setTooltipAttrs(button, { title, desc, placement: 'bottom' });
    button.appendChild(createSvgIcon(Array.isArray(paths) ? paths : [paths], 16));
    return button;
  }

  const rasterizeButton = previewButton(
    'btn-rasterize', 'Rasterize', 'Apply the preview to the entire active layer as editable pixels.',
    'M20 6L9 17l-5-5'
  );
  const clearPreviewsButton = previewButton(
    'btn-clear-previews',
    'Clear Previews',
    'Discard uncommitted preview overlays without affecting artwork',
    ['M18 6L6 18', 'M6 6l12 12']
  );
  const regenerateButton = previewButton(
    'btn-regenerate', 'Regenerate', 'Regenerate the active layer.',
    'M21 10a9 9 0 1 0-.6 6M21 4v6h-6'
  );

  // Embedded editors with a single toolbar slot keep the status beside the controls.
  if (!app?.slots?.topbarStatus) topbarEl.appendChild(statusPill);
  topbarEl.appendChild(rasterizeButton);
  topbarEl.appendChild(clearPreviewsButton);
  topbarEl.appendChild(regenerateButton);
  topbarEl.appendChild(btnTopbarPause);
  topbarEl.appendChild(btnTopbarStop);

  // --- 2. Server Connection & Generation Sidebar Panel ---
  const panelEl = createEl(doc, 'section', {
    id: 'editor-connection-panel',
    className: 'panel editor-panel',
    attrs: { 'aria-label': 'Server' },
  });

  function settingsGroup(id, label) {
    const details = createEl(doc, 'details', { id, className: 'editor-details' });
    details.appendChild(createEl(doc, 'summary', { className: 'editor-details-summary', text: label }));
    const body = createEl(doc, 'div', { className: 'editor-details-body' });
    details.appendChild(body);
    return { details, body };
  }

  const developer = settingsGroup('editor-developer-tools', 'Developer Tools');
  // Without Studio this is the user's primary way to connect.
  const manualConnection = createEl(doc, 'div', { className: 'editor-controls-stack' });
  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(createEl(doc, 'h2', { className: 'panel-title', text: 'Server' }));
  const epochBadge = createEl(doc, 'span', {
    id: 'editor-epoch-badge',
    className: 'badge badge-muted',
    text: 'epoch #0',
    attrs: {
      'data-tooltip-title': 'Connection Epoch',
      'data-tooltip-desc': 'Session counter used to discard stale responses from previous connections',
      'data-tooltip-placement': 'left',
    },
  });
  manualConnection.appendChild(headerRow);

  // Server selector & connect/disconnect controls
  const selectWrap = createEl(doc, 'div', { className: 'editor-field-block' });
  selectWrap.appendChild(
    createEl(doc, 'label', {
      className: 'editor-label',
      text: 'Server Endpoint',
      attrs: { for: 'editor-server-select' },
    })
  );
  const serverSelect = createEl(doc, 'select', {
    id: 'editor-server-select',
    className: 'editor-select',
  });
  selectWrap.appendChild(serverSelect);
  manualConnection.appendChild(selectWrap);

  const connBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnConnect = createEl(doc, 'button', {
    id: 'editor-btn-connect',
    className: 'btn btn-xs btn-primary',
    text: 'Connect',
    attrs: { type: 'button' },
  });
  const btnReconnect = createEl(doc, 'button', {
    id: 'editor-btn-reconnect',
    className: 'btn btn-xs',
    text: 'Reconnect',
    attrs: { type: 'button' },
  });
  const btnDisconnect = createEl(doc, 'button', {
    id: 'editor-btn-disconnect',
    className: 'btn btn-xs btn-subtle',
    text: 'Disconnect',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnRefreshHealth = createEl(doc, 'button', {
    id: 'editor-btn-refresh-health',
    className: 'btn btn-xs btn-subtle',
    text: 'Refresh',
    attrs: {
      type: 'button',
      disabled: 'disabled',
      'data-tooltip-title': 'Refresh Server Status',
      'data-tooltip-desc': 'Re-check /health and /capabilities on the selected server',
      'data-tooltip-placement': 'left',
    },
  });
  connBtnRow.appendChild(btnConnect);
  connBtnRow.appendChild(btnReconnect);
  connBtnRow.appendChild(btnDisconnect);
  manualConnection.appendChild(connBtnRow);
  panelEl.appendChild(manualConnection);

  // Collapsible server URL CRUD form
  const mgmtDetails = createEl(doc, 'details', {
    id: 'editor-server-mgmt',
    className: 'editor-details',
  });
  mgmtDetails.appendChild(
    createEl(doc, 'summary', {
      className: 'editor-details-summary',
      text: 'Manage Servers',
    })
  );

  const serverForm = createEl(doc, 'form', {
    id: 'editor-server-form',
    className: 'editor-server-form',
    attrs: { novalidate: 'novalidate' },
  });
  const inputServerName = createEl(doc, 'input', {
    id: 'editor-input-server-name',
    className: 'editor-input',
    attrs: {
      type: 'text',
      placeholder: 'Display name (e.g. A100 SSH Tunnel)',
      autocomplete: 'off',
    },
  });
  const inputServerUrl = createEl(doc, 'input', {
    id: 'editor-input-server-url',
    className: 'editor-input editor-mono',
    attrs: {
      type: 'text',
      inputmode: 'url',
      placeholder: 'http://127.0.0.1:18000',
      autocomplete: 'off',
      spellcheck: 'false',
    },
  });
  const inputServerKind = createEl(doc, 'select', {
    id: 'editor-input-server-kind',
    className: 'editor-select',
  });
  inputServerKind.appendChild(createEl(doc, 'option', { text: 'GPU Server (SSH tunnel, etc.)', attrs: { value: 'gpu' } }));
  inputServerKind.appendChild(createEl(doc, 'option', { text: 'Test Server (mock)', attrs: { value: 'mock' } }));
  inputServerKind.appendChild(createEl(doc, 'option', { text: 'Other (custom)', attrs: { value: 'custom' } }));

  const urlErrorEl = createEl(doc, 'p', {
    id: 'editor-url-error',
    className: 'form-error editor-url-error',
    attrs: { role: 'alert' },
  });

  const formBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnSaveServer = createEl(doc, 'button', {
    id: 'editor-btn-add-server',
    className: 'btn btn-xs btn-primary',
    text: 'Add Server',
    attrs: { type: 'submit' },
  });
  const btnEditSelected = createEl(doc, 'button', {
    id: 'editor-btn-edit-selected',
    className: 'btn btn-xs',
    text: 'Edit Selected',
    attrs: { type: 'button' },
  });
  const btnCancelEdit = createEl(doc, 'button', {
    id: 'editor-btn-cancel-edit',
    className: 'btn btn-xs btn-subtle is-hidden',
    text: 'Cancel',
    attrs: { type: 'button' },
  });
  const btnRemoveServer = createEl(doc, 'button', {
    id: 'editor-btn-remove-server',
    className: 'btn btn-xs editor-btn-danger-outline',
    text: 'Delete',
    attrs: { type: 'button' },
  });
  formBtnRow.appendChild(btnSaveServer);
  formBtnRow.appendChild(btnEditSelected);
  formBtnRow.appendChild(btnCancelEdit);
  formBtnRow.appendChild(btnRemoveServer);

  serverForm.appendChild(inputServerName);
  serverForm.appendChild(inputServerUrl);
  serverForm.appendChild(inputServerKind);
  serverForm.appendChild(urlErrorEl);
  serverForm.appendChild(formBtnRow);
  mgmtDetails.appendChild(serverForm);
  developer.body.appendChild(mgmtDetails);

  // Collapsible Server Info & Capabilities disclosure (keeps Server tab concise)
  const serverInfoDetails = createEl(doc, 'details', {
    id: 'editor-server-info-details',
    className: 'editor-details',
  });
  serverInfoDetails.appendChild(
    createEl(doc, 'summary', {
      className: 'editor-details-summary',
      text: 'Server Info',
    })
  );

  // Server status & capabilities readout
  const infoBox = createEl(doc, 'div', {
    id: 'editor-server-info',
    className: 'editor-info-box editor-details-body',
  });
  const kvGrid = createEl(doc, 'dl', { className: 'editor-kv-grid' });
  const infoUrl = createEl(doc, 'dd', { id: 'editor-info-url', className: 'editor-mono', text: '-' });
  const infoConn = createEl(doc, 'dd', { id: 'editor-info-conn', text: 'Offline' });
  const infoHealth = createEl(doc, 'dd', { id: 'editor-info-health', text: '-' });
  const infoGpu = createEl(doc, 'dd', { id: 'editor-info-gpu', text: '-' });
  const infoRes = createEl(doc, 'dd', { id: 'editor-info-res', className: 'editor-mono', text: '-' });

  for (const [label, dd] of [
    ['Endpoint', infoUrl],
    ['Connection', infoConn],
    ['Health', infoHealth],
    ['Kind / GPU', infoGpu],
    ['Resolution', infoRes],
  ]) {
    kvGrid.appendChild(createEl(doc, 'dt', { text: label }));
    kvGrid.appendChild(dd);
  }
  infoBox.appendChild(kvGrid);

  const capChipsEl = createEl(doc, 'div', {
    id: 'editor-cap-chips',
    className: 'editor-cap-chips is-hidden',
  });
  infoBox.appendChild(capChipsEl);

  const negPromptNoteEl = createEl(doc, 'p', {
    id: 'editor-neg-prompt-note',
    className: 'editor-inline-note is-hidden',
    text: 'Preview ignores negative prompts.',
  });
  infoBox.appendChild(negPromptNoteEl);
  const infoActions = createEl(doc, 'div', { className: 'editor-btn-row' });
  infoActions.appendChild(epochBadge);
  infoActions.appendChild(btnRefreshHealth);
  infoBox.appendChild(infoActions);
  serverInfoDetails.appendChild(infoBox);
  developer.body.appendChild(serverInfoDetails);

  // --- Distinct Error & Cancellation Banners ---
  const connErrorBanner = createEl(doc, 'div', {
    id: 'editor-error-connection',
    className: 'editor-banner editor-banner-connection is-hidden',
    attrs: { 'data-error-kind': ERROR_KINDS.CONNECTION, role: 'alert' },
  });
  const connErrorHead = createEl(doc, 'div', { className: 'editor-banner-head' });
  connErrorHead.appendChild(createEl(doc, 'span', { className: 'editor-banner-tag', text: 'Connection Error' }));
  const connErrorCode = createEl(doc, 'code', { id: 'editor-error-connection-code', className: 'editor-banner-code' });
  connErrorHead.appendChild(connErrorCode);
  const connErrorMsg = createEl(doc, 'p', { id: 'editor-error-connection-msg', className: 'editor-banner-msg' });
  const btnRetryConnection = createEl(doc, 'button', {
    id: 'editor-btn-retry-connection',
    className: 'btn btn-xs',
    text: 'Retry Connection',
    attrs: { type: 'button' },
  });
  connErrorBanner.appendChild(connErrorHead);
  connErrorBanner.appendChild(connErrorMsg);
  connErrorBanner.appendChild(btnRetryConnection);
  panelEl.appendChild(connErrorBanner);

  const genErrorBanner = createEl(doc, 'div', {
    id: 'editor-error-generation',
    className: 'editor-banner editor-banner-generation is-hidden',
    attrs: { 'data-error-kind': ERROR_KINDS.GENERATION, role: 'alert' },
  });
  const genErrorHead = createEl(doc, 'div', { className: 'editor-banner-head' });
  genErrorHead.appendChild(createEl(doc, 'span', { className: 'editor-banner-tag', text: 'Generation Error' }));
  const genErrorCode = createEl(doc, 'code', { id: 'editor-error-generation-code', className: 'editor-banner-code' });
  genErrorHead.appendChild(genErrorCode);
  const genErrorMsg = createEl(doc, 'p', { id: 'editor-error-generation-msg', className: 'editor-banner-msg' });
  const genErrorReqId = createEl(doc, 'p', { id: 'editor-error-generation-reqid', className: 'editor-banner-meta editor-mono' });
  const btnRetryGeneration = createEl(doc, 'button', {
    id: 'editor-btn-retry-generation',
    className: 'btn btn-xs btn-primary',
    text: 'Retry Same Sketch',
    attrs: { type: 'button' },
  });
  genErrorBanner.appendChild(genErrorHead);
  genErrorBanner.appendChild(genErrorMsg);
  genErrorBanner.appendChild(genErrorReqId);
  genErrorBanner.appendChild(btnRetryGeneration);
  panelEl.appendChild(genErrorBanner);

  const cancelNoticeBanner = createEl(doc, 'div', {
    id: 'editor-cancel-notice',
    className: 'editor-banner editor-banner-cancel is-hidden',
    attrs: { 'data-notice-kind': ERROR_KINDS.CANCELLED, role: 'status' },
  });
  const cancelNoticeMsg = createEl(doc, 'p', {
    id: 'editor-cancel-notice-msg',
    className: 'editor-banner-msg',
  });
  cancelNoticeBanner.appendChild(cancelNoticeMsg);
  panelEl.appendChild(cancelNoticeBanner);

  // --- Separate Generate Pause vs Active Stop Controls ---
  developer.body.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: 'Generate & Job Control' })
  );

  const controlsStack = createEl(doc, 'div', { className: 'editor-controls-stack' });
  const btnTogglePause = createEl(doc, 'button', {
    id: 'editor-btn-toggle-pause',
    className: 'btn btn-xs editor-btn-full',
    text: 'Pause Generate',
    attrs: { type: 'button', 'aria-pressed': 'false' },
  });
  setTooltipAttrs(btnTogglePause, {
    title: 'Pause Generate',
    desc: 'Pause automatic generation across all layers',
    placement: 'left',
  });
  const btnStopGeneration = createEl(doc, 'button', {
    id: 'editor-btn-stop-generation',
    className: 'btn btn-xs editor-btn-danger editor-btn-full',
    text: 'Stop Running Generation',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const activeJobsEl = createEl(doc, 'div', {
    id: 'editor-active-jobs',
    className: 'editor-active-jobs is-hidden',
  });
  controlsStack.appendChild(btnTogglePause);
  controlsStack.appendChild(btnStopGeneration);
  controlsStack.appendChild(activeJobsEl);

  // --- Auto-Preview Scheduler, Stream Preview Mode & #16/#108 Telemetry Section ---
  const autoPreviewBox = createEl(doc, 'div', {
    id: 'editor-autopreview-box',
    className: `editor-autopreview-box${autoPreview || streamPreview ? '' : ' is-hidden'}`,
  });

  const previewModeWrap = createEl(doc, 'div', {
    id: 'editor-preview-mode-field',
    className: `editor-field-block${genSettings ? '' : ' is-hidden'}`,
  });
  const previewModeLabel = createEl(doc, 'label', {
    className: 'editor-label',
    text: 'Preview Mode',
    attrs: { for: 'editor-select-preview-mode' },
  });
  const selectPreviewMode = createEl(doc, 'select', {
    id: 'editor-select-preview-mode',
    className: 'editor-select',
    attrs: { 'aria-label': 'Preview Mode' },
  });
  setTooltipAttrs(selectPreviewMode, {
    title: 'Preview Mode',
    desc: 'Select 5s Interval (A), Low-Latency SDXL (B), or StreamDiffusion Live (C) preview updates',
    placement: 'left',
  });
  selectPreviewMode.appendChild(
    createEl(doc, 'option', {
      text: '5s Interval (A)',
      attrs: { value: 'poll_5s' },
    })
  );
  selectPreviewMode.appendChild(
    createEl(doc, 'option', {
      text: 'Low-Latency SDXL (B)',
      attrs: { value: 'low_latency_sdxl' },
    })
  );
  selectPreviewMode.appendChild(
    createEl(doc, 'option', {
      text: 'StreamDiffusion Live (C)',
      attrs: { value: 'stream_diffusion' },
    })
  );
  selectPreviewMode.value =
    genSettings && typeof genSettings.getPreviewMode === 'function'
      ? genSettings.getPreviewMode()
      : 'poll_5s';

  const previewModeFallbackNote = createEl(doc, 'p', {
    id: 'editor-preview-mode-fallback-note',
    className: 'editor-inline-note is-hidden',
    text: 'StreamDiffusion unavailable on server; using Low-Latency (B).',
  });

  previewModeWrap.appendChild(previewModeLabel);
  previewModeWrap.appendChild(selectPreviewMode);
  previewModeWrap.appendChild(previewModeFallbackNote);

  const autoPreviewStatus = createEl(doc, 'div', {
    id: 'editor-autopreview-status',
    className: 'editor-autopreview-status editor-mono',
    text: 'Generate: 5s interval · Idle',
  });
  const btnAutoTickNow = createEl(doc, 'button', {
    id: 'editor-btn-autopreview-tick',
    className: 'btn btn-xs editor-btn-full',
    text: 'Update Modified Layers Now',
    attrs: { type: 'button', disabled: 'disabled' },
  });

  const metricsDetails = createEl(doc, 'details', {
    id: 'editor-metrics-details',
    className: 'editor-details',
  });
  metricsDetails.appendChild(
    createEl(doc, 'summary', {
      className: 'editor-details-summary',
      text: 'Preview Timing Log (Telemetry)',
    })
  );
  const metricsSummaryEl = createEl(doc, 'div', {
    id: 'editor-metrics-summary',
    className: 'editor-metrics-summary editor-mono',
    text: 'Applied 0 / Stale 0 / Cancelled 0 / Failed 0',
  });
  const metricsLogEl = createEl(doc, 'pre', {
    id: 'editor-metrics-log',
    className: 'editor-metrics-log',
    text: '(No timing records yet)',
  });
  const metricsBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnMetricsCopyMd = createEl(doc, 'button', {
    id: 'editor-btn-metrics-copy-md',
    className: 'btn btn-xs',
    text: 'Copy MD',
    attrs: { type: 'button' },
  });
  const btnMetricsCopyJson = createEl(doc, 'button', {
    id: 'editor-btn-metrics-copy-json',
    className: 'btn btn-xs',
    text: 'Copy JSON',
    attrs: { type: 'button' },
  });
  const btnMetricsReset = createEl(doc, 'button', {
    id: 'editor-btn-metrics-reset',
    className: 'btn btn-xs btn-subtle',
    text: 'Reset',
    attrs: { type: 'button' },
  });
  const metricsFeedbackEl = createEl(doc, 'div', {
    id: 'editor-metrics-feedback',
    className: 'copy-feedback',
    attrs: { 'aria-live': 'polite' },
  });

  metricsBtnRow.appendChild(btnMetricsCopyMd);
  metricsBtnRow.appendChild(btnMetricsCopyJson);
  metricsBtnRow.appendChild(btnMetricsReset);
  metricsDetails.appendChild(metricsSummaryEl);
  metricsDetails.appendChild(metricsLogEl);
  metricsDetails.appendChild(metricsBtnRow);
  metricsDetails.appendChild(metricsFeedbackEl);

  autoPreviewBox.appendChild(previewModeWrap);
  autoPreviewBox.appendChild(autoPreviewStatus);
  autoPreviewBox.appendChild(btnAutoTickNow);
  autoPreviewBox.appendChild(metricsDetails);
  controlsStack.appendChild(autoPreviewBox);

  developer.body.appendChild(controlsStack);

  // --- Generation Strength Control (Issue #74 — strictly separate from Style Reference) ---
  const genStrengthSection = createEl(doc, 'div', {
    id: 'editor-gen-strength-section',
    className: `editor-controls-stack${genSettings ? '' : ' is-hidden'}`,
  });
  const genStrengthHead = createEl(doc, 'div', { className: 'editor-banner-head editor-subhead' });
  genStrengthHead.appendChild(createEl(doc, 'span', { text: 'Generation Strength' }));
  const btnGenStrengthReset = createEl(doc, 'button', {
    id: 'editor-btn-gen-strength-reset',
    className: 'btn btn-xs btn-subtle',
    text: 'Reset',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  setTooltipAttrs(btnGenStrengthReset, {
    title: 'Reset Generation Strength',
    desc: 'Restore server default strength for preview and finish',
    disabledDesc: 'Using server default',
    placement: 'left',
  });
  genStrengthHead.appendChild(btnGenStrengthReset);

  const genStrengthRow = createEl(doc, 'div', {
    id: 'editor-gen-strength-row',
    className: 'editor-opacity-row',
  });
  const inputGenStrength = createEl(doc, 'input', {
    id: 'editor-input-gen-strength',
    attrs: {
      type: 'range',
      min: '0.05',
      max: '1.00',
      step: '0.01',
      value: '0.55',
      'aria-label': 'Generation Strength',
    },
  });
  setTooltipAttrs(inputGenStrength, {
    title: 'Generation Strength',
    desc: 'Lower preserves original drawing; higher adds AI detail (independent of Style Reference)',
    placement: 'left',
  });
  const genStrengthValueEl = createEl(doc, 'span', {
    id: 'editor-gen-strength-value',
    className: 'editor-mono',
    text: '0.55',
  });
  genStrengthRow.appendChild(inputGenStrength);
  genStrengthRow.appendChild(genStrengthValueEl);

  const genStrengthStepsBadge = createEl(doc, 'div', {
    id: 'editor-gen-strength-steps',
    className: 'editor-autopreview-status editor-mono',
    text: 'Default · Preview 3/6 · Finish 13/25 steps',
  });
  const genStrengthWarnEl = createEl(doc, 'p', {
    id: 'editor-gen-strength-warn',
    className: 'editor-inline-note is-hidden',
    text: 'Effective steps < 1; raise strength.',
  });

  // --- Interior Material Translucency Control (Issue #77 — opt-in lace & tinted glass alpha) ---
  const interiorAlphaWrap = createEl(doc, 'div', {
    id: 'editor-interior-alpha-field',
    className: 'editor-field-block',
  });
  const interiorAlphaLabel = createEl(doc, 'label', {
    className: 'editor-label',
    text: 'Interior Translucency',
    attrs: { for: 'editor-select-interior-alpha' },
  });
  const selectInteriorAlpha = createEl(doc, 'select', {
    id: 'editor-select-interior-alpha',
    className: 'editor-select',
    attrs: { 'aria-label': 'Interior Translucency' },
  });
  setTooltipAttrs(selectInteriorAlpha, {
    title: 'Interior Translucency',
    desc: 'Optional interior alpha for lace openwork or tinted glass (Preserve keeps input alpha unchanged)',
    placement: 'left',
  });
  selectInteriorAlpha.appendChild(
    createEl(doc, 'option', {
      text: 'Preserve (Opaque / Input Alpha)',
      attrs: { value: 'preserve' },
    })
  );
  selectInteriorAlpha.appendChild(
    createEl(doc, 'option', {
      text: 'Auto (Lace & Glass by Material)',
      attrs: { value: 'auto' },
    })
  );
  selectInteriorAlpha.appendChild(
    createEl(doc, 'option', {
      text: 'Lace Mesh (Openwork)',
      attrs: { value: 'lace_mesh' },
    })
  );
  selectInteriorAlpha.appendChild(
    createEl(doc, 'option', {
      text: 'Tinted Glass (Translucent)',
      attrs: { value: 'tinted_glass' },
    })
  );
  selectInteriorAlpha.value = 'preserve';

  const interiorAlphaUnsupportedNote = createEl(doc, 'p', {
    id: 'editor-interior-alpha-unsupported-note',
    className: 'editor-inline-note is-hidden',
    text: 'Not supported on this server.',
  });

  interiorAlphaWrap.appendChild(interiorAlphaLabel);
  interiorAlphaWrap.appendChild(selectInteriorAlpha);
  interiorAlphaWrap.appendChild(interiorAlphaUnsupportedNote);

  // --- Synthesis Mode Control (Issue #86 — opt-in layout-guided per-object synthesis) ---
  const synthesisModeWrap = createEl(doc, 'div', {
    id: 'editor-synthesis-mode-field',
    className: 'editor-field-block',
  });
  const synthesisModeLabel = createEl(doc, 'label', {
    className: 'editor-label',
    text: 'Synthesis Mode',
    attrs: { for: 'editor-select-synthesis-mode' },
  });
  const selectSynthesisMode = createEl(doc, 'select', {
    id: 'editor-select-synthesis-mode',
    className: 'editor-select',
    attrs: { 'aria-label': 'Synthesis Mode' },
  });
  setTooltipAttrs(selectSynthesisMode, {
    title: 'Synthesis Mode',
    desc: 'Standard runs regional img2img; Layout-Guided synthesizes each material object independently from its layout',
    placement: 'left',
  });
  selectSynthesisMode.appendChild(
    createEl(doc, 'option', {
      text: 'Standard (Regional)',
      attrs: { value: 'standard' },
    })
  );
  selectSynthesisMode.appendChild(
    createEl(doc, 'option', {
      text: 'Layout-Guided Objects',
      attrs: { value: 'layout_guided' },
    })
  );
  selectSynthesisMode.value =
    genSettings && typeof genSettings.getSynthesisMode === 'function'
      ? genSettings.getSynthesisMode()
      : 'standard';

  const synthesisModeUnsupportedNote = createEl(doc, 'p', {
    id: 'editor-synthesis-mode-unsupported-note',
    className: 'editor-inline-note is-hidden',
    text: 'Not supported on this server.',
  });

  synthesisModeWrap.appendChild(synthesisModeLabel);
  synthesisModeWrap.appendChild(selectSynthesisMode);
  synthesisModeWrap.appendChild(synthesisModeUnsupportedNote);

  // --- Small-Region Detail Control (Issue #76 — opt-in crop-upscale detail refinement) ---
  const cropDetailWrap = createEl(doc, 'div', {
    id: 'editor-crop-detail-field',
    className: 'editor-field-block',
  });
  const cropDetailLabel = createEl(doc, 'label', {
    className: 'editor-label',
    text: 'Small-Region Detail',
    attrs: { for: 'editor-select-crop-detail' },
  });
  const selectCropDetail = createEl(doc, 'select', {
    id: 'editor-select-crop-detail',
    className: 'editor-select',
    attrs: { 'aria-label': 'Small-Region Detail' },
  });
  setTooltipAttrs(selectCropDetail, {
    title: 'Small-Region Detail',
    desc: 'Optional crop-and-upscale detail pass for small material masks in Standard synthesis mode',
    disabledDesc: 'Applies only in Standard synthesis mode',
    placement: 'left',
  });
  selectCropDetail.appendChild(
    createEl(doc, 'option', {
      text: 'Off',
      attrs: { value: 'off' },
    })
  );
  selectCropDetail.appendChild(
    createEl(doc, 'option', {
      text: 'Auto (Small Masks)',
      attrs: { value: 'auto' },
    })
  );
  selectCropDetail.appendChild(
    createEl(doc, 'option', {
      text: 'Force (All Masks)',
      attrs: { value: 'force' },
    })
  );
  selectCropDetail.value =
    genSettings && typeof genSettings.getCropDetailMode === 'function'
      ? genSettings.getCropDetailMode()
      : 'off';

  const cropDetailLayoutNote = createEl(doc, 'p', {
    id: 'editor-crop-detail-layout-note',
    className: 'editor-inline-note is-hidden',
    text: 'Applies only in Standard synthesis mode.',
  });

  const cropDetailUnsupportedNote = createEl(doc, 'p', {
    id: 'editor-crop-detail-unsupported-note',
    className: 'editor-inline-note is-hidden',
    text: 'Not supported on this server.',
  });

  cropDetailWrap.appendChild(cropDetailLabel);
  cropDetailWrap.appendChild(selectCropDetail);
  cropDetailWrap.appendChild(cropDetailLayoutNote);
  cropDetailWrap.appendChild(cropDetailUnsupportedNote);

  genStrengthSection.appendChild(genStrengthHead);
  genStrengthSection.appendChild(genStrengthRow);
  genStrengthSection.appendChild(genStrengthWarnEl);
  const advanced = settingsGroup('editor-advanced-settings', 'Advanced Settings');
  advanced.body.appendChild(interiorAlphaWrap);
  advanced.body.appendChild(synthesisModeWrap);
  advanced.body.appendChild(cropDetailWrap);
  genStrengthSection.appendChild(advanced.details);
  panelEl.appendChild(genStrengthSection);
  if (genSettings) previewModeWrap.appendChild(genStrengthStepsBadge);

  // --- 3. Dedicated Style Reference Image Panel (mounted in `reference` slot when available) ---
  const hasReferenceSlot = Boolean(app && app.slots && app.slots.reference);
  const refPanelEl = createEl(doc, 'section', {
    id: 'editor-ref-panel',
    className: 'panel editor-panel',
    attrs: { 'aria-label': 'Style Reference Image' },
  });
  if (hasReferenceSlot) {
    refPanelEl.appendChild(createEl(doc, 'h2', { className: 'panel-title', text: 'Style Reference' }));
  }

  const refSection = createEl(doc, 'div', {
    id: 'editor-ref-section',
    className: `editor-controls-stack${paletteStore ? '' : ' is-hidden'}`,
  });
  if (!hasReferenceSlot) {
    refSection.appendChild(
      createEl(doc, 'div', { className: 'editor-subhead', text: 'Style Reference' })
    );
  }

  const refDropzone = createEl(doc, 'div', {
    id: 'editor-ref-dropzone',
    className: 'editor-ref-dropzone editor-ref-slot is-empty',
    attrs: {
      role: 'button',
      tabindex: '0',
    },
  });
  setTooltipAttrs(refDropzone, {
    title: 'Add Style Reference Image',
    desc: `Click or drop a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} image to guide overall style`,
    placement: 'left',
  });
  refDropzone.setAttribute('aria-label', 'Add style reference image (PNG, JPEG, WebP)');

  const refEmptyEl = createEl(doc, 'div', {
    id: 'editor-ref-empty',
    className: 'editor-ref-empty',
  });
  refEmptyEl.appendChild(
    createEl(doc, 'span', {
      className: 'editor-ref-plus',
      text: '+',
      attrs: { 'aria-hidden': 'true' },
    })
  );

  const refThumbStage = createEl(doc, 'div', {
    id: 'editor-ref-thumb-stage',
    className: 'editor-ref-thumb-stage is-hidden',
  });
  const refThumbCanvas = createEl(doc, 'canvas', {
    id: 'editor-ref-thumb',
    className: 'editor-ref-thumb',
  });
  refThumbStage.appendChild(refThumbCanvas);

  const btnRefClear = createEl(doc, 'button', {
    id: 'editor-btn-ref-clear',
    className: 'editor-ref-remove-btn is-hidden',
    text: '×',
    attrs: {
      type: 'button',
      disabled: 'disabled',
      hidden: '',
      'aria-hidden': 'true',
      tabindex: '-1',
    },
  });
  btnRefClear.hidden = true;
  setTooltipAttrs(btnRefClear, {
    title: 'Remove Style Reference',
    desc: 'Remove only the global style reference image',
    placement: 'left',
  });
  btnRefClear.setAttribute('aria-label', 'Remove style reference image');

  refDropzone.appendChild(refEmptyEl);
  refDropzone.appendChild(refThumbStage);
  refDropzone.appendChild(btnRefClear);

  const inputRefFile = createEl(doc, 'input', {
    id: 'editor-input-ref-file',
    className: 'is-hidden',
    attrs: { type: 'file', accept: 'image/png,image/jpeg,image/webp' },
  });

  const refStatusEl = createEl(doc, 'div', {
    id: 'editor-ref-status',
    className: 'hint-text',
    text: 'None',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });

  const refWeightRow = createEl(doc, 'div', {
    id: 'editor-ref-weight-row',
    className: 'editor-opacity-row is-hidden',
  });
  refWeightRow.appendChild(createEl(doc, 'span', { text: 'Strength' }));
  const inputRefWeight = createEl(doc, 'input', {
    id: 'editor-input-ref-weight',
    attrs: {
      type: 'range',
      min: '0',
      max: '100',
      step: '5',
      value: '60',
      'aria-label': 'Style reference strength',
    },
  });
  const refWeightLabel = createEl(doc, 'span', {
    id: 'editor-ref-weight-label',
    className: 'editor-mono',
    text: '0.60',
  });
  refWeightRow.appendChild(inputRefWeight);
  refWeightRow.appendChild(refWeightLabel);

  const refUnsupportedNote = createEl(doc, 'p', {
    id: 'editor-ref-unsupported-note',
    className: 'editor-inline-note is-hidden',
    text: 'Not supported on this server.',
  });

  refSection.appendChild(inputRefFile);
  refSection.appendChild(refDropzone);
  refSection.appendChild(refStatusEl);
  refSection.appendChild(refWeightRow);
  refSection.appendChild(refUnsupportedNote);

  if (hasReferenceSlot) {
    refPanelEl.appendChild(refSection);
  } else {
    panelEl.appendChild(refSection);
  }

  // --- Collapsible Single-Sketch One-Shot Test Disclosure ---
  const testDetails = createEl(doc, 'details', {
    id: 'editor-test-details',
    className: 'editor-details',
  });
  testDetails.appendChild(
    createEl(doc, 'summary', {
      className: 'editor-details-summary',
      text: 'One-Shot Test',
    })
  );

  const testBlock = createEl(doc, 'div', { className: 'editor-controls-stack editor-details-body' });
  const modeSelect = createEl(doc, 'select', {
    id: 'editor-test-mode',
    className: 'editor-select',
    attrs: { 'aria-label': 'Test send mode' },
  });
  modeSelect.appendChild(createEl(doc, 'option', { text: 'preview (Fast)', attrs: { value: 'preview' } }));
  modeSelect.appendChild(createEl(doc, 'option', { text: 'finish (High Quality)', attrs: { value: 'finish' } }));

  const inputTestPrompt = createEl(doc, 'input', {
    id: 'editor-input-test-prompt',
    className: 'editor-input',
    attrs: {
      type: 'text',
      placeholder: 'Prompt override (optional)',
      autocomplete: 'off',
    },
  });
  const inputTestNegative = createEl(doc, 'input', {
    id: 'editor-input-test-negative',
    className: 'editor-input',
    attrs: {
      type: 'text',
      placeholder: 'Negative override (optional)',
      autocomplete: 'off',
    },
  });
  const btnTestSend = createEl(doc, 'button', {
    id: 'editor-btn-test-send',
    className: 'btn btn-primary editor-btn-full',
    text: 'Send One-Shot Test',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  testBlock.appendChild(modeSelect);
  testBlock.appendChild(inputTestPrompt);
  testBlock.appendChild(inputTestNegative);
  testBlock.appendChild(btnTestSend);
  testDetails.appendChild(testBlock);

  // --- Non-destructive Preview Result Card ---
  const previewCard = createEl(doc, 'div', {
    id: 'editor-preview-card',
    className: 'editor-preview-card is-hidden',
  });
  const previewStage = createEl(doc, 'div', { className: 'editor-preview-stage' });
  const previewThumb = createEl(doc, 'canvas', {
    id: 'editor-preview-thumb',
    className: 'editor-preview-thumb',
  });
  previewStage.appendChild(previewThumb);
  const previewMeta = createEl(doc, 'div', {
    id: 'editor-preview-meta',
    className: 'editor-preview-meta editor-mono',
  });

  const overlayToggleRow = createEl(doc, 'label', { className: 'checkbox-row' });
  const inputOverlayVisible = createEl(doc, 'input', {
    id: 'editor-toggle-preview-overlay',
    attrs: { type: 'checkbox', checked: 'checked' },
  });
  overlayToggleRow.appendChild(inputOverlayVisible);
  overlayToggleRow.appendChild(createEl(doc, 'span', { text: 'Canvas overlay' }));

  const opacityRow = createEl(doc, 'div', { className: 'editor-opacity-row' });
  opacityRow.appendChild(createEl(doc, 'span', { text: 'Overlay Opacity' }));
  const inputOverlayOpacity = createEl(doc, 'input', {
    id: 'editor-preview-opacity',
    attrs: { type: 'range', min: '10', max: '100', step: '5', value: '100' },
  });
  const opacityLabel = createEl(doc, 'span', {
    id: 'editor-preview-opacity-label',
    className: 'editor-mono',
    text: '100%',
  });
  opacityRow.appendChild(inputOverlayOpacity);
  opacityRow.appendChild(opacityLabel);

  const btnClearPreview = createEl(doc, 'button', {
    id: 'editor-btn-clear-preview',
    className: 'btn btn-xs btn-subtle editor-btn-full',
    text: 'Dismiss Preview',
    attrs: { type: 'button' },
  });

  previewCard.appendChild(previewStage);
  previewCard.appendChild(previewMeta);
  previewCard.appendChild(overlayToggleRow);
  previewCard.appendChild(opacityRow);
  previewCard.appendChild(btnClearPreview);
  testDetails.appendChild(previewCard);
  developer.body.appendChild(testDetails);
  panelEl.appendChild(developer.details);

  // --- Form edit mode state ---
  let editingServerId = null;
  let lastRenderedPreviewReqId = null;

  function setEditMode(server = null) {
    if (server) {
      editingServerId = server.id;
      inputServerName.value = server.name;
      inputServerUrl.value = server.url;
      inputServerKind.value = server.kindHint || 'custom';
      btnSaveServer.textContent = 'Save Changes';
      btnCancelEdit.classList.remove('is-hidden');
      mgmtDetails.open = true;
    } else {
      editingServerId = null;
      inputServerName.value = '';
      inputServerUrl.value = '';
      inputServerKind.value = 'gpu';
      btnSaveServer.textContent = 'Add Server';
      btnCancelEdit.classList.add('is-hidden');
    }
    urlErrorEl.textContent = '';
  }

  // --- Event bindings ---
  serverSelect.addEventListener('change', () => {
    const nextId = serverSelect.value;
    if (!nextId) return;
    setEditMode(null);
    manager.selectServer(nextId);
  });

  btnConnect.addEventListener('click', () => {
    manager.connect();
  });

  btnReconnect.addEventListener('click', () => {
    manager.reconnect();
  });

  btnDisconnect.addEventListener('click', () => {
    manager.disconnect();
  });

  btnRefreshHealth.addEventListener('click', () => {
    manager.refreshHealth();
  });

  serverForm.addEventListener('submit', (e) => {
    e.preventDefault();
    urlErrorEl.textContent = '';
    try {
      if (editingServerId) {
        manager.updateServer(editingServerId, {
          name: inputServerName.value,
          url: inputServerUrl.value,
          kindHint: inputServerKind.value,
        });
        setEditMode(null);
      } else {
        manager.registerServer({
          name: inputServerName.value,
          url: inputServerUrl.value,
          kindHint: inputServerKind.value,
          select: true,
        });
        setEditMode(null);
      }
    } catch (err) {
      urlErrorEl.textContent =
        (err && err.userMessage) || (err && err.message) || 'Failed to save server URL.';
    }
  });

  btnEditSelected.addEventListener('click', () => {
    const selected = manager.getSelectedServer();
    if (!selected) return;
    setEditMode(selected);
  });

  btnCancelEdit.addEventListener('click', () => {
    setEditMode(null);
  });

  btnRemoveServer.addEventListener('click', () => {
    const selected = manager.getSelectedServer();
    if (!selected) return;
    if (editingServerId === selected.id) {
      setEditMode(null);
    }
    manager.removeServer(selected.id);
  });

  const handleTogglePause = () => {
    manager.toggleAutoPreviewPaused();
  };
  btnTopbarPause.addEventListener('click', handleTogglePause);
  btnTogglePause.addEventListener('click', handleTogglePause);

  const handleStopAll = () => {
    manager.stopGeneration();
  };
  btnTopbarStop.addEventListener('click', handleStopAll);
  btnStopGeneration.addEventListener('click', handleStopAll);

  btnRetryConnection.addEventListener('click', () => {
    manager.reconnect();
  });

  btnRetryGeneration.addEventListener('click', () => {
    manager.retryLastGeneration();
  });

  btnTestSend.addEventListener('click', () => {
    manager.sendTestSketch({
      mode: modeSelect.value,
      globalPrompt: inputTestPrompt.value.trim(),
      negativePrompt: inputTestNegative.value.trim(),
    });
  });

  inputOverlayVisible.addEventListener('change', () => {
    manager.setPreviewOverlayVisible(inputOverlayVisible.checked);
  });

  inputOverlayOpacity.addEventListener('input', () => {
    manager.setPreviewOverlayOpacity(Number(inputOverlayOpacity.value) / 100);
  });

  btnClearPreview.addEventListener('click', () => {
    manager.clearPreview();
  });

  // --- Issue #74 Generation Strength bindings (strictly separate from Reference Image) ---
  inputGenStrength.addEventListener('input', () => {
    if (!genSettings) return;
    genSettings.setStrength(Number(inputGenStrength.value));
  });

  btnGenStrengthReset.addEventListener('click', () => {
    if (!genSettings) return;
    genSettings.reset();
  });

  selectInteriorAlpha.addEventListener('change', () => {
    if (!genSettings || typeof genSettings.setInteriorAlphaMode !== 'function') return;
    genSettings.setInteriorAlphaMode(selectInteriorAlpha.value);
  });

  selectSynthesisMode.addEventListener('change', () => {
    if (!genSettings || typeof genSettings.setSynthesisMode !== 'function') return;
    genSettings.setSynthesisMode(selectSynthesisMode.value);
  });

  selectCropDetail.addEventListener('change', () => {
    if (!genSettings || typeof genSettings.setCropDetailMode !== 'function') return;
    genSettings.setCropDetailMode(selectCropDetail.value);
  });

  selectPreviewMode.addEventListener('change', () => {
    if (!genSettings || typeof genSettings.setPreviewMode !== 'function') return;
    genSettings.setPreviewMode(selectPreviewMode.value);
  });

  function getActivePreviewMode() {
    if (genSettings && typeof genSettings.getPreviewMode === 'function') {
      return genSettings.getPreviewMode();
    }
    return 'poll_5s';
  }

  function isStreamModeActive() {
    return Boolean(streamPreview && getActivePreviewMode() !== 'poll_5s');
  }

  function renderGenStrengthState(gsState) {
    if (!genSettings || !gsState) return;
    const limits = gsState.sliderLimits;
    inputGenStrength.setAttribute('min', limits.min.toFixed(2));
    inputGenStrength.setAttribute('max', limits.max.toFixed(2));

    const prev = gsState.preview;
    const fin = gsState.finish;
    const sliderVal = gsState.isDefault ? prev.resolvedStrength : gsState.strengthOverride;
    inputGenStrength.value = sliderVal.toFixed(2);

    if (gsState.isDefault) {
      genStrengthValueEl.textContent =
        prev.resolvedStrength === fin.resolvedStrength
          ? prev.resolvedStrength.toFixed(2)
          : `${prev.resolvedStrength.toFixed(2)}/${fin.resolvedStrength.toFixed(2)}`;
    } else {
      genStrengthValueEl.textContent = gsState.strengthOverride.toFixed(2);
    }

    const modeTag = gsState.isDefault ? 'Default' : 'Custom';
    genStrengthStepsBadge.textContent =
      `${modeTag} · Preview ${prev.effectiveSteps}/${prev.defaultSteps} · Finish ${fin.effectiveSteps}/${fin.defaultSteps} steps`;

    btnGenStrengthReset.disabled = gsState.isDefault;
    const lowSteps = prev.effectiveSteps < 1 || fin.effectiveSteps < 1;
    genStrengthWarnEl.classList.toggle('is-hidden', !lowSteps);

    const iaMode =
      typeof gsState.interiorAlphaMode === 'string' ? gsState.interiorAlphaMode : 'preserve';
    if (selectInteriorAlpha.value !== iaMode) {
      selectInteriorAlpha.value = iaMode;
    }
    const synthMode =
      typeof gsState.synthesisMode === 'string' ? gsState.synthesisMode : 'standard';
    if (selectSynthesisMode.value !== synthMode) {
      selectSynthesisMode.value = synthMode;
    }
    const cropMode =
      typeof gsState.cropDetailMode === 'string' ? gsState.cropDetailMode : 'off';
    if (selectCropDetail.value !== cropMode) {
      selectCropDetail.value = cropMode;
    }
    const isLayoutGuided = synthMode === 'layout_guided';
    selectCropDetail.disabled = isLayoutGuided;
    cropDetailLayoutNote.classList.toggle('is-hidden', !isLayoutGuided);

    const previewMode =
      typeof gsState.previewMode === 'string' ? gsState.previewMode : 'poll_5s';
    if (selectPreviewMode.value !== previewMode) {
      selectPreviewMode.value = previewMode;
    }
    const connState = manager && typeof manager.getState === 'function' ? manager.getState() : null;
    const isConnectedWithCaps = Boolean(
      connState && connState.isConnected && connState.capabilities
    );
    const showInteriorAlphaUnsupported =
      isConnectedWithCaps && !gsState.supportsInteriorAlpha && iaMode !== 'preserve';
    interiorAlphaUnsupportedNote.classList.toggle('is-hidden', !showInteriorAlphaUnsupported);

    const showSynthesisModeUnsupported =
      isConnectedWithCaps && !gsState.supportsLayoutGuidedSynthesis && synthMode !== 'standard';
    synthesisModeUnsupportedNote.classList.toggle('is-hidden', !showSynthesisModeUnsupported);

    const showCropDetailUnsupported =
      isConnectedWithCaps && !gsState.supportsCropDetail && cropMode !== 'off';
    cropDetailUnsupportedNote.classList.toggle('is-hidden', !showCropDetailUnsupported);

    const showStreamFallback =
      isConnectedWithCaps &&
      !gsState.supportsStreamDiffusion &&
      previewMode === 'stream_diffusion';
    previewModeFallbackNote.classList.toggle('is-hidden', !showStreamFallback);
  }

  // --- Issue #155 Unified Style Reference Slot bindings ---
  let lastRenderedRefB64 = null;
  let refLoadSeq = 0;
  let thumbRenderSeq = 0;
  let paletteRestoreSeq = 0;
  let panelDestroyed = false;
  let refErrorText = '';

  function isSupportedRefImageFile(file) {
    if (!file) return false;
    const type = String(file.type || '').trim().toLowerCase();
    if (type) {
      return (
        type === 'image/png' ||
        type === 'image/jpeg' ||
        type === 'image/jpg' ||
        type === 'image/webp'
      );
    }
    const name = String(file.name || '').trim().toLowerCase();
    return /\.(png|jpe?g|webp)$/.test(name);
  }

  function isInsideRemoveButton(target) {
    if (!target) return false;
    if (target === btnRefClear) return true;
    if (typeof target.closest === 'function') {
      return target.closest('#editor-btn-ref-clear') === btnRefClear;
    }
    return isDescendantOf(btnRefClear, target);
  }

  function getActiveLayerStore() {
    return (
      (app && app.layerStore) ||
      (app && app.engine && app.engine.layerStore) ||
      (manager && manager.layerStore) ||
      null
    );
  }

  function captureReferenceLoadContext() {
    const ps = (app && app.projectSession) || null;
    const ls = getActiveLayerStore();
    return {
      loadSeq: refLoadSeq,
      projectId: ps ? ps.activeProjectId ?? null : null,
      projectSwitchEpoch:
        ps && Number.isInteger(ps.projectSwitchEpoch) ? ps.projectSwitchEpoch : 0,
      documentEpoch: ls && Number.isInteger(ls.documentEpoch) ? ls.documentEpoch : 0,
      paletteRestoreSeq,
    };
  }

  function isReferenceLoadContextCurrent(ctx) {
    if (!ctx || panelDestroyed) return false;
    if (ctx.loadSeq !== refLoadSeq) return false;
    if (ctx.paletteRestoreSeq !== paletteRestoreSeq) return false;
    const ps = (app && app.projectSession) || null;
    const ls = getActiveLayerStore();
    const curProjectId = ps ? ps.activeProjectId ?? null : null;
    const curSwitchEpoch =
      ps && Number.isInteger(ps.projectSwitchEpoch) ? ps.projectSwitchEpoch : 0;
    const curDocEpoch = ls && Number.isInteger(ls.documentEpoch) ? ls.documentEpoch : 0;
    if (curProjectId !== ctx.projectId) return false;
    if (curSwitchEpoch !== ctx.projectSwitchEpoch) return false;
    if (curDocEpoch !== ctx.documentEpoch) return false;
    return true;
  }

  function setRefError(message) {
    refErrorText = String(message || '');
    renderReferenceState();
  }

  function openRefFilePicker() {
    if (!paletteStore || panelDestroyed) return;
    inputRefFile.value = '';
    inputRefFile.click();
  }

  function clearReferenceImage() {
    if (!paletteStore || panelDestroyed) return;
    refLoadSeq += 1;
    thumbRenderSeq += 1;
    refErrorText = '';
    const restoreFocusToSlot = doc.activeElement === btnRefClear;
    paletteStore.setReferenceImage(null);
    if (restoreFocusToSlot && typeof refDropzone.focus === 'function') {
      refDropzone.focus();
    }
  }

  function loadReferenceImageFile(file) {
    if (!file || !paletteStore || panelDestroyed) return;
    if (!isSupportedRefImageFile(file)) {
      setRefError(`Unsupported file type. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} image.`);
      return;
    }
    refLoadSeq += 1;
    const loadCtx = captureReferenceLoadContext();
    const reader = new FileReader();
    reader.onerror = () => {
      if (!isReferenceLoadContextCurrent(loadCtx)) return;
      setRefError(`Could not read reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
    };
    reader.onabort = () => {
      // Aborted read preserves existing image and settings unchanged.
    };
    reader.onload = () => {
      if (!isReferenceLoadContextCurrent(loadCtx)) return;
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      if (!dataUrl) {
        setRefError(`Could not load reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
        return;
      }
      const img = new Image();
      img.onload = () => {
        if (!isReferenceLoadContextCurrent(loadCtx)) return;
        const naturalW = Number(img.naturalWidth || img.width || 0);
        const naturalH = Number(img.naturalHeight || img.height || 0);
        if (!Number.isFinite(naturalW) || !Number.isFinite(naturalH) || naturalW <= 0 || naturalH <= 0) {
          setRefError(`Could not load reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
          return;
        }
        const maxSide = 1024;
        const scale = Math.min(1, maxSide / Math.max(naturalW, naturalH));
        const w = Math.max(1, Math.round(naturalW * scale));
        const h = Math.max(1, Math.round(naturalH * scale));
        let rawB64 = '';
        try {
          const cv = doc.createElement('canvas');
          cv.width = w;
          cv.height = h;
          const ctx = cv.getContext('2d');
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          rawB64 = stripPngDataUrlPrefix(cv.toDataURL('image/png'));
        } catch {
          rawB64 = '';
        }
        if (!rawB64) {
          setRefError(`Could not load reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
          return;
        }
        if (!isReferenceLoadContextCurrent(loadCtx)) return;
        const existing = paletteStore.referenceImage;
        const sliderWeight = Number(inputRefWeight.value) / 100;
        const resolvedWeight =
          existing && Number.isFinite(existing.weight)
            ? existing.weight
            : Number.isFinite(sliderWeight)
              ? sliderWeight
              : 0.6;
        const resolvedMode = existing && existing.mode ? existing.mode : 'style';
        refErrorText = '';
        paletteStore.setReferenceImage({
          image_png_base64: rawB64,
          mode: resolvedMode,
          weight: resolvedWeight,
        });
      };
      img.onerror = () => {
        if (!isReferenceLoadContextCurrent(loadCtx)) return;
        setRefError(`Could not load reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
      };
      img.src = dataUrl;
    };
    try {
      reader.readAsDataURL(file);
    } catch {
      if (!isReferenceLoadContextCurrent(loadCtx)) return;
      setRefError(`Could not read reference image. Choose a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} file.`);
    }
  }

  refDropzone.addEventListener('click', (e) => {
    if (isInsideRemoveButton(e && e.target)) return;
    openRefFilePicker();
  });

  refDropzone.addEventListener('keydown', (e) => {
    if (!e || e.repeat) return;
    if (isInsideRemoveButton(e.target)) return;
    if (e.key === 'Enter' || e.key === ' ') {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      openRefFilePicker();
    }
  });

  const handleDragOver = (e) => {
    e.preventDefault();
    if (e.dataTransfer) {
      e.dataTransfer.dropEffect = 'copy';
    }
    refDropzone.classList.add('is-dragover');
  };
  refDropzone.addEventListener('dragenter', handleDragOver);
  refDropzone.addEventListener('dragover', handleDragOver);
  refDropzone.addEventListener('dragleave', (e) => {
    const next = e && e.relatedTarget;
    if (next && isDescendantOf(refDropzone, next)) return;
    refDropzone.classList.remove('is-dragover');
  });
  refDropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    refDropzone.classList.remove('is-dragover');
    const files = e.dataTransfer && e.dataTransfer.files;
    const file = files && files[0];
    if (file) {
      loadReferenceImageFile(file);
    }
  });

  inputRefFile.addEventListener('change', () => {
    const file = inputRefFile.files && inputRefFile.files[0];
    if (file) {
      loadReferenceImageFile(file);
    }
    inputRefFile.value = '';
  });

  btnRefClear.addEventListener('pointerdown', (e) => {
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
  });

  btnRefClear.addEventListener('click', (e) => {
    if (e && typeof e.preventDefault === 'function') e.preventDefault();
    if (e && typeof e.stopPropagation === 'function') e.stopPropagation();
    if (btnRefClear.disabled) return;
    clearReferenceImage();
  });

  btnRefClear.addEventListener('keydown', (e) => {
    if (!e || e.repeat) return;
    if (e.key === 'Enter' || e.key === ' ') {
      if (typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof e.stopPropagation === 'function') e.stopPropagation();
      if (btnRefClear.disabled) return;
      clearReferenceImage();
    }
  });

  inputRefWeight.addEventListener('input', () => {
    if (!paletteStore || !paletteStore.referenceImage) return;
    const weight = Number(inputRefWeight.value) / 100;
    paletteStore.setReferenceImage({
      ...paletteStore.referenceImage,
      weight,
    });
  });

  function renderReferenceState() {
    if (!paletteStore) return;
    const ref = paletteStore.referenceImage;
    const hasRef = Boolean(ref && ref.image_png_base64);
    const caps = manager.capabilities;
    const serverRefUnsupported = Boolean(
      caps && caps.reference_image && caps.reference_image.supported === false
    );
    refUnsupportedNote.classList.toggle('is-hidden', !(hasRef && serverRefUnsupported));

    const dockRefDot =
      root && typeof root.getElementById === 'function' ? root.getElementById('dock-ref-dot') : null;
    if (dockRefDot) {
      dockRefDot.classList.toggle('is-hidden', !hasRef);
    }

    refDropzone.classList.toggle('is-empty', !hasRef);
    refDropzone.classList.toggle('has-image', hasRef);
    refEmptyEl.classList.toggle('is-hidden', hasRef);
    refThumbStage.classList.toggle('is-hidden', !hasRef);

    btnRefClear.classList.toggle('is-hidden', !hasRef);
    btnRefClear.disabled = !hasRef;
    btnRefClear.hidden = !hasRef;
    if (hasRef) {
      btnRefClear.removeAttribute('disabled');
      btnRefClear.removeAttribute('hidden');
      btnRefClear.setAttribute('aria-hidden', 'false');
      btnRefClear.setAttribute('tabindex', '0');
    } else {
      btnRefClear.setAttribute('disabled', 'disabled');
      btnRefClear.setAttribute('hidden', '');
      btnRefClear.setAttribute('aria-hidden', 'true');
      btnRefClear.setAttribute('tabindex', '-1');
    }

    if (hasRef) {
      setTooltipAttrs(refDropzone, {
        title: 'Replace Style Reference Image',
        desc: `Click the thumbnail or drop a new ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} image to replace it`,
        placement: 'left',
      });
      refDropzone.setAttribute('aria-label', 'Replace style reference image (PNG, JPEG, WebP)');

      refWeightRow.classList.remove('is-hidden');
      const w = Number.isFinite(ref.weight) ? ref.weight : 0.6;
      inputRefWeight.value = String(Math.round(w * 100));
      refWeightLabel.textContent = w.toFixed(2);
      if (refErrorText) {
        refStatusEl.textContent = refErrorText;
        refStatusEl.classList.add('is-error');
        refStatusEl.setAttribute('role', 'alert');
      } else {
        refStatusEl.textContent = `Active (${ref.mode || 'style'} · strength ${w.toFixed(2)})`;
        refStatusEl.classList.remove('is-error');
        refStatusEl.setAttribute('role', 'status');
      }

      if (lastRenderedRefB64 !== ref.image_png_base64 && typeof Image !== 'undefined') {
        lastRenderedRefB64 = ref.image_png_base64;
        thumbRenderSeq += 1;
        const renderSeq = thumbRenderSeq;
        const expectedB64 = ref.image_png_base64;
        const img = new Image();
        img.onload = () => {
          if (
            panelDestroyed ||
            renderSeq !== thumbRenderSeq ||
            !paletteStore.referenceImage ||
            paletteStore.referenceImage.image_png_base64 !== expectedB64
          ) {
            return;
          }
          const tw = img.naturalWidth || img.width || 1;
          const th = img.naturalHeight || img.height || 1;
          refThumbCanvas.width = tw;
          refThumbCanvas.height = th;
          const ctx = refThumbCanvas.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, tw, th);
            ctx.drawImage(img, 0, 0);
          }
        };
        img.src = `data:image/png;base64,${ref.image_png_base64}`;
      }
    } else {
      setTooltipAttrs(refDropzone, {
        title: 'Add Style Reference Image',
        desc: `Click or drop a ${GLOBAL_REF_SUPPORTED_FORMATS_TEXT} image to guide overall style`,
        placement: 'left',
      });
      refDropzone.setAttribute('aria-label', 'Add style reference image (PNG, JPEG, WebP)');

      lastRenderedRefB64 = null;
      thumbRenderSeq += 1;
      const ctx =
        typeof refThumbCanvas.getContext === 'function' ? refThumbCanvas.getContext('2d') : null;
      if (ctx) {
        ctx.clearRect(0, 0, refThumbCanvas.width || 1, refThumbCanvas.height || 1);
      }
      refWeightRow.classList.add('is-hidden');
      if (refErrorText) {
        refStatusEl.textContent = refErrorText;
        refStatusEl.classList.add('is-error');
        refStatusEl.setAttribute('role', 'alert');
      } else {
        refStatusEl.textContent = 'None';
        refStatusEl.classList.remove('is-error');
        refStatusEl.setAttribute('role', 'status');
      }
    }

    if (app && app.tooltip) {
      if (
        !hasRef &&
        typeof app.tooltip.getActiveTarget === 'function' &&
        app.tooltip.getActiveTarget() === btnRefClear &&
        typeof app.tooltip.hide === 'function'
      ) {
        app.tooltip.hide();
      } else if (typeof app.tooltip.refresh === 'function') {
        app.tooltip.refresh();
      }
    }
  }

  let metricsFeedbackTimer = null;
  async function copyMetricsText(text, label) {
    const helperRef = isStreamModeActive()
      ? 'app.streamPreview.getMetricsSnapshot()'
      : 'app.autoPreview.getMetricsSnapshot()';
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        metricsFeedbackEl.textContent = `Copied ${label}.`;
      } else {
        metricsFeedbackEl.textContent = `Clipboard API unavailable (use ${helperRef}).`;
      }
    } catch {
      metricsFeedbackEl.textContent = `Copy failed (use ${helperRef}).`;
    }
    if (metricsFeedbackTimer) clearTimeout(metricsFeedbackTimer);
    metricsFeedbackTimer = setTimeout(() => {
      metricsFeedbackEl.textContent = '';
    }, 3000);
  }

  btnAutoTickNow.addEventListener('click', () => {
    if (isStreamModeActive()) {
      streamPreview.tick({ reason: 'manual_trigger' });
    } else if (autoPreview) {
      autoPreview.tick({ reason: 'manual_trigger' });
    }
  });

  btnMetricsCopyMd.addEventListener('click', () => {
    if (isStreamModeActive()) {
      copyMetricsText(streamPreview.formatMetricsMarkdown(), 'Markdown table');
    } else if (autoPreview) {
      copyMetricsText(autoPreview.formatMetricsMarkdown(), 'Markdown table');
    }
  });

  btnMetricsCopyJson.addEventListener('click', () => {
    if (isStreamModeActive()) {
      copyMetricsText(JSON.stringify(streamPreview.getMetricsSnapshot(), null, 2), 'JSON metrics');
    } else if (autoPreview) {
      copyMetricsText(JSON.stringify(autoPreview.getMetricsSnapshot(), null, 2), 'JSON metrics');
    }
  });

  btnMetricsReset.addEventListener('click', () => {
    if (isStreamModeActive()) {
      streamPreview.resetMetrics();
    } else if (autoPreview) {
      autoPreview.resetMetrics();
    }
  });

  function renderAutoPreviewState(apState) {
    if (!autoPreview || !apState || isStreamModeActive()) return;
    const sec = Math.round(apState.intervalMs / 100) / 10;
    const modeLabel = apState.paused
      ? 'Paused'
      : !apState.generatable
        ? 'Offline (idle)'
        : apState.running
          ? `Running (${sec}s)`
          : 'Timer stopped';
    const c = apState.counters;
    autoPreviewStatus.textContent =
      `Generate: ${modeLabel} · In-flight ${apState.inFlightCount} · Applied ${c.applied} / Stale ${c.discarded_stale}`;

    btnAutoTickNow.disabled = !apState.generatable || apState.paused;

    const fmtMs = (v) => (Number.isFinite(v) ? `${v.toFixed(1)}ms` : '-');
    const s2d = apState.summary.send_to_display_ms;
    const e2d = apState.summary.edit_to_display_ms;
    metricsSummaryEl.textContent = [
      `Applied ${c.applied} / Stale ${c.discarded_stale} / Cancelled ${c.cancelled} / Failed ${c.failed} / Coalesced ${c.coalesced_ticks}`,
      `Send→Display median: ${fmtMs(s2d.median)} (p95 ${fmtMs(s2d.p95)})`,
      `Edit→Display median: ${fmtMs(e2d.median)} (incl. 5s wait)`,
    ].join('\n');

    if (apState.recentRecords.length === 0) {
      metricsLogEl.textContent = '(No timing records yet)';
    } else {
      metricsLogEl.textContent = apState.recentRecords
        .slice()
        .reverse()
        .map((r) => {
          const tag = r.discard_reason ? `${r.outcome}:${r.discard_reason}` : r.outcome;
          const s2dStr = Number.isFinite(r.send_to_display_ms) ? `s2d=${r.send_to_display_ms.toFixed(0)}ms` : '';
          const e2dStr = Number.isFinite(r.edit_to_display_ms) ? `e2d=${r.edit_to_display_ms.toFixed(0)}ms` : '';
          const gpuStr =
            r.server_timings && Number.isFinite(r.server_timings.gpu_ms)
              ? `${r.server_is_test ? 'simulated' : 'gpu'}=${r.server_timings.gpu_ms.toFixed(0)}ms`
              : '';
          return `[${tag}] ${r.layer_id} rev${r.edit_revision} sv${r.settings_version} ${s2dStr} ${e2dStr} ${gpuStr} (${r.request_id})`.replace(/\s+/g, ' ');
        })
        .join('\n');
    }
  }

  function renderStreamPreviewState(spState) {
    if (!streamPreview || !spState || !isStreamModeActive()) return;
    const requestedMode = getActivePreviewMode();
    const modeName =
      requestedMode === 'stream_diffusion'
        ? spState.effectiveMode === 'low_latency_sdxl'
          ? 'StreamDiffusion (C->B)'
          : 'StreamDiffusion (C)'
        : 'Low-Latency (B)';
    const runLabel = spState.paused
      ? 'Paused'
      : !spState.generatable
        ? 'Offline (idle)'
        : spState.running
          ? 'Live'
          : 'Stopped';

    const fmtMs = (v) => (Number.isFinite(v) ? `${v.toFixed(1)}ms` : '-');
    const summary = spState.summary || {};
    const e2s = summary.edit_to_send_ms || {};
    const e2d = summary.edit_to_display_ms || {};
    const p2f = summary.pen_up_to_final_ms || {};
    const fps = Number.isFinite(summary.displayed_fps) ? summary.displayed_fps : 0;
    const strokeFps = Number.isFinite(summary.during_stroke_displayed_fps)
      ? summary.during_stroke_displayed_fps
      : 0;
    const c = spState.counters || {};

    autoPreviewStatus.textContent =
      `Generate (Stream): ${modeName} · ${runLabel} · In-flight ${spState.inFlightCount} · ` +
      `fps ${fps.toFixed(1)} · edit->send ${fmtMs(e2s.median)} · edit->display ${fmtMs(e2d.median)} · pen-up->final ${fmtMs(p2f.median)}`;

    btnAutoTickNow.disabled = !spState.generatable || spState.paused;

    metricsSummaryEl.textContent = [
      `Mode ${spState.mode} (effective ${spState.effectiveMode}) · Applied ${c.applied || 0} / Stale ${c.stale_rejected_frames || 0} / Cancelled ${c.cancelled_frames || 0} / Failed ${c.failed_frames || 0} / Dropped ${c.dropped_frames || 0}`,
      `fps: ${fps.toFixed(1)} (stroke ${strokeFps.toFixed(1)}) · edit->send: ${fmtMs(e2s.median)} (p95 ${fmtMs(e2s.p95)})`,
      `edit->display: ${fmtMs(e2d.median)} (p95 ${fmtMs(e2d.p95)}) · pen-up->final: ${fmtMs(p2f.median)} (p95 ${fmtMs(p2f.p95)})`,
    ].join('\n');

    if (!spState.recentRecords || spState.recentRecords.length === 0) {
      metricsLogEl.textContent = '(No timing records yet)';
    } else {
      metricsLogEl.textContent = spState.recentRecords
        .slice()
        .reverse()
        .map((r) => {
          const tag = r.discard_reason ? `${r.outcome}:${r.discard_reason}` : r.outcome;
          const phaseStr = r.phase || '';
          const e2sStr = Number.isFinite(r.edit_to_send_ms) ? `e2s=${r.edit_to_send_ms.toFixed(0)}ms` : '';
          const e2dStr = Number.isFinite(r.edit_to_display_ms) ? `e2d=${r.edit_to_display_ms.toFixed(0)}ms` : '';
          const p2fStr = Number.isFinite(r.pen_up_to_final_ms) ? `p2f=${r.pen_up_to_final_ms.toFixed(0)}ms` : '';
          return `[${tag}] ${phaseStr} ${r.layer_id} rev${r.edit_revision} ${e2sStr} ${e2dStr} ${p2fStr} (${r.request_id})`.replace(/\s+/g, ' ');
        })
        .join('\n');
    }
  }

  function renderPreviewTelemetry() {
    if (isStreamModeActive()) {
      renderStreamPreviewState(streamPreview.getState());
    } else if (autoPreview) {
      renderAutoPreviewState(autoPreview.getState());
    }
  }

  let lastGearPaused = null;
  let lastGearGenerating = null;

  function computeAutoGenerating(connState = null) {
    const st =
      connState ||
      (manager && typeof manager.getState === 'function' ? manager.getState() : null);
    if (!st || st.autoPreviewPaused || !st.isConnected) {
      return false;
    }
    const autoInFlight =
      autoPreview && typeof autoPreview.getState === 'function'
        ? Number(autoPreview.getState().inFlightCount || 0)
        : 0;
    const streamInFlight =
      streamPreview && typeof streamPreview.getState === 'function'
        ? Number(streamPreview.getState().inFlightCount || 0)
        : 0;
    const managerAutoJobs = Array.isArray(st.activeJobs)
      ? st.activeJobs.filter((j) => j && j.trigger === 'auto_preview').length
      : 0;
    return autoInFlight > 0 || streamInFlight > 0 || managerAutoJobs > 0;
  }

  function syncGenerateGearState(connState = null) {
    const st =
      connState ||
      (manager && typeof manager.getState === 'function' ? manager.getState() : null);
    const isPaused = Boolean(st && st.autoPreviewPaused);
    const isGenerating = !isPaused && computeAutoGenerating(st);

    if (isPaused !== lastGearPaused) {
      lastGearPaused = isPaused;
      const actionLabel = isPaused ? 'Resume Generate' : 'Pause Generate';
      const actionDesc = isPaused
        ? 'Resume automatic generation for layers with Generate checked'
        : 'Pause automatic generation across all layers';
      pauseSrLabel.textContent = actionLabel;
      btnTopbarPause.classList.toggle('is-paused', isPaused);
      btnTopbarPause.setAttribute('aria-pressed', String(isPaused));
      setTooltipAttrs(btnTopbarPause, {
        title: actionLabel,
        desc: actionDesc,
        placement: 'bottom',
      });
      if (
        app &&
        app.tooltip &&
        typeof app.tooltip.getActiveTarget === 'function' &&
        app.tooltip.getActiveTarget() === btnTopbarPause &&
        typeof app.tooltip.refresh === 'function'
      ) {
        app.tooltip.refresh();
      }
    }

    if (isGenerating !== lastGearGenerating) {
      lastGearGenerating = isGenerating;
      btnTopbarPause.classList.toggle('is-generating', isGenerating);
    }

    const nextGenerateState = isPaused ? 'paused' : isGenerating ? 'generating' : 'idle';
    if (btnTopbarPause.getAttribute('data-generate-state') !== nextGenerateState) {
      btnTopbarPause.setAttribute('data-generate-state', nextGenerateState);
    }
  }

  // --- Reactive render ---
  function renderState(state) {
    // 1. Topbar badge, studio dock AI status dot, & quick icon buttons
    const badge = describeConnectionBadge(state);
    statusPill.className = `btn editor-status-pill ${badge.cls}`;
    statusText.textContent = badge.text;
    const dockAiDot =
      root && typeof root.getElementById === 'function' ? root.getElementById('dock-ai-dot') : null;
    if (dockAiDot) {
      dockAiDot.className = `dock-status-dot ${badge.cls}`;
    }
    syncGenerateGearState(state);

    btnTopbarStop.disabled = !state.hasActiveJobs;
    btnStopGeneration.disabled = !state.hasActiveJobs;

    // 2. Header badge & Server selector
    epochBadge.textContent = `epoch #${state.connectionEpoch}`;

    const currentSignature = state.servers.map((s) => `${s.id}|${s.name}|${s.url}`).join('\n');
    if (serverSelect.dataset.sig !== currentSignature) {
      serverSelect.innerHTML = '';
      if (state.servers.length === 0) {
        serverSelect.appendChild(createEl(doc, 'option', { text: '(No servers registered)', attrs: { value: '' } }));
      } else {
        for (const s of state.servers) {
          serverSelect.appendChild(
            createEl(doc, 'option', {
              text: `${s.name} — ${s.url}`,
              attrs: { value: s.id },
            })
          );
        }
      }
      serverSelect.dataset.sig = currentSignature;
    }
    if (state.selectedServerId && serverSelect.value !== state.selectedServerId) {
      serverSelect.value = state.selectedServerId;
    }

    const hasServer = Boolean(state.selectedServer);
    const isConnecting = state.connectionState === CONNECTION_STATES.CONNECTING;
    const isConnected = state.connectionState === CONNECTION_STATES.CONNECTED;

    btnConnect.disabled = !hasServer || isConnecting || isConnected;
    btnReconnect.disabled = !hasServer || isConnecting;
    btnDisconnect.disabled = state.connectionState === CONNECTION_STATES.DISCONNECTED;
    btnRefreshHealth.disabled = !hasServer || isConnecting || state.connectionState === CONNECTION_STATES.DISCONNECTED;
    btnEditSelected.disabled = !hasServer;
    btnRemoveServer.disabled = !hasServer;

    // 3. Server info & capabilities
    infoUrl.textContent = state.selectedServer ? state.selectedServer.url : 'None';
    if (state.connectionState === CONNECTION_STATES.DISCONNECTED) {
      infoConn.textContent = 'Offline';
    } else if (state.connectionState === CONNECTION_STATES.CONNECTING) {
      infoConn.textContent = 'Connecting...';
    } else if (state.connectionState === CONNECTION_STATES.CONNECTED) {
      infoConn.textContent = isTestServer(state.health)
        ? 'Test Server (No AI)'
        : 'Connected';
    } else {
      infoConn.textContent = 'Connection Error';
    }

    if (state.serverStatus) {
      const serverErrMsg =
        state.serverStatus === 'error' && state.health && state.health.error && state.health.error.message
          ? ` — ${state.health.error.message}`
          : '';
      infoHealth.textContent = `${SERVER_STATUS_LABELS[state.serverStatus] || state.serverStatus}${serverErrMsg}`;
    } else {
      infoHealth.textContent = '-';
    }

    if (state.health) {
      const kind = state.health.server_kind || '-';
      const gpuName =
        state.health.gpu && state.health.gpu.device_name ? state.health.gpu.device_name : '-';
      const vram =
        state.health.gpu && state.health.gpu.vram_total_mb
          ? ` (${state.health.gpu.vram_used_mb ?? '?'} / ${state.health.gpu.vram_total_mb} MB)`
          : '';
      infoGpu.textContent = `${kind} · ${gpuName}${vram}`;
    } else {
      infoGpu.textContent = '-';
    }

    if (state.capabilities && state.capabilities.resolution) {
      const r = state.capabilities.resolution;
      infoRes.textContent = `${r.min_width}×${r.min_height} – ${r.max_width}×${r.max_height}`;
    } else {
      infoRes.textContent = '-';
    }

    capChipsEl.innerHTML = '';
    if (state.capabilities && state.capabilities.modes) {
      const prevMode = state.capabilities.modes.preview || {};
      const finMode = state.capabilities.modes.finish || {};
      const refCap = state.capabilities.reference_image || {};
      const feat = state.capabilities.features || {};

      capChipsEl.appendChild(createCapChip(doc, 'preview', Boolean(prevMode.supported)));
      capChipsEl.appendChild(createCapChip(doc, 'finish', Boolean(finMode.supported)));
      capChipsEl.appendChild(
        createCapChip(doc, 'Negative (preview)', Boolean(prevMode.supports_negative_prompt))
      );
      capChipsEl.appendChild(createCapChip(doc, 'Reference Image', Boolean(refCap.supported)));
      capChipsEl.appendChild(createCapChip(doc, 'Lasso Mask', Boolean(finMode.supports_region_mask)));
      capChipsEl.appendChild(createCapChip(doc, 'Material Masks', Boolean(finMode.supports_material_masks)));
      const supportsTranslucency = Boolean(
        feat.interior_alpha_translucency === true ||
          (feat.interior_alpha_translucency !== false &&
            Array.isArray(state.capabilities.interior_alpha_modes) &&
            state.capabilities.interior_alpha_modes.length > 0)
      );
      capChipsEl.appendChild(createCapChip(doc, 'Translucency', supportsTranslucency));
      const supportsCropDetail = Boolean(
        feat.crop_detail_refinement === true ||
          (feat.crop_detail_refinement !== false &&
            Array.isArray(state.capabilities.crop_detail_modes) &&
            state.capabilities.crop_detail_modes.some((m) => m === 'auto' || m === 'force'))
      );
      capChipsEl.appendChild(createCapChip(doc, 'Small-Region Detail', supportsCropDetail));
      const supportsLayoutGuided = Boolean(
        feat.layout_guided_synthesis === true ||
          (feat.layout_guided_synthesis !== false &&
            Array.isArray(state.capabilities.synthesis_modes) &&
            state.capabilities.synthesis_modes.includes('layout_guided'))
      );
      capChipsEl.appendChild(createCapChip(doc, 'Layout-Guided', supportsLayoutGuided));
      const supportsStreamDiff = Boolean(
        feat.stream_diffusion === true ||
          (state.capabilities.stream_preview &&
            state.capabilities.stream_preview.supported === true) ||
          (state.capabilities.stream_diffusion &&
            state.capabilities.stream_diffusion.supported === true) ||
          (state.capabilities.modes.stream_preview &&
            state.capabilities.modes.stream_preview.supported === true)
      );
      capChipsEl.appendChild(createCapChip(doc, 'StreamDiffusion', supportsStreamDiff));
      capChipsEl.appendChild(
        createCapChip(doc, 'Prompt Suggestions', isPromptSuggestionsSupported(state.capabilities))
      );
      capChipsEl.appendChild(createCapChip(doc, 'Cancel', Boolean(feat.cancellation)));
      capChipsEl.classList.remove('is-hidden');

      const previewNegUnsupported =
        prevMode.supported && prevMode.supports_negative_prompt === false;
      negPromptNoteEl.classList.toggle('is-hidden', !previewNegUnsupported);
    } else {
      capChipsEl.classList.add('is-hidden');
      negPromptNoteEl.classList.add('is-hidden');
    }

    // 4. Distinct error banners (connection_error vs generation_error)
    const err = state.lastError;
    const isConnErr = Boolean(err && err.category === ERROR_KINDS.CONNECTION);
    const isGenErr = Boolean(err && err.category === ERROR_KINDS.GENERATION);

    connErrorBanner.classList.toggle('is-hidden', !isConnErr);
    if (isConnErr) {
      connErrorCode.textContent = err.httpStatus
        ? `HTTP ${err.httpStatus} · ${err.errorCode}`
        : err.errorCode;
      connErrorMsg.textContent = err.userMessage;
    }

    genErrorBanner.classList.toggle('is-hidden', !isGenErr);
    if (isGenErr) {
      genErrorCode.textContent = err.httpStatus
        ? `HTTP ${err.httpStatus} · ${err.errorCode}`
        : err.errorCode;
      genErrorMsg.textContent = err.userMessage;
      genErrorReqId.textContent = err.requestId ? `request_id: ${err.requestId}` : '';
      btnRetryGeneration.disabled = !state.canRetryGeneration;
    }

    const cancel = state.lastCancellation;
    cancelNoticeBanner.classList.toggle('is-hidden', !cancel);
    if (cancel) {
      if (cancel.alreadyFinished) {
        cancelNoticeMsg.textContent = `Already finished (${cancel.requestId}).`;
      } else if (cancel.networkError) {
        cancelNoticeMsg.textContent = `Stopped locally (${cancel.requestId}).`;
      } else {
        cancelNoticeMsg.textContent = `Stopped (${cancel.requestId} · ${describePreviousState(cancel.previousState)}).`;
      }
    }

    // 5. Generate pause vs active job stop
    const pausedLabel = state.autoPreviewPaused ? 'Resume Generate' : 'Pause Generate';
    btnTogglePause.textContent = pausedLabel;
    btnTogglePause.classList.toggle('is-paused', state.autoPreviewPaused);
    btnTogglePause.setAttribute('aria-pressed', String(Boolean(state.autoPreviewPaused)));
    setTooltipAttrs(btnTogglePause, {
      title: pausedLabel,
      desc: state.autoPreviewPaused
        ? 'Resume automatic generation for layers with Generate checked'
        : 'Pause automatic generation across all layers',
      placement: 'left',
    });

    activeJobsEl.innerHTML = '';
    if (state.hasActiveJobs) {
      activeJobsEl.classList.remove('is-hidden');
      for (const job of state.activeJobs) {
        const row = createEl(doc, 'div', { className: 'editor-job-row' });
        const label = createEl(doc, 'span', {
          className: 'editor-mono',
          text: `${job.mode} · ${job.layerId} rev${job.editRevision} · ${job.requestId}`,
        });
        const stopOne = createEl(doc, 'button', {
          className: 'btn btn-xs editor-btn-danger-outline',
          text: 'Stop',
          attrs: { type: 'button', 'data-stop-request-id': job.requestId },
        });
        stopOne.addEventListener('click', () => manager.stopGeneration(job.requestId));
        row.appendChild(label);
        row.appendChild(stopOne);
        activeJobsEl.appendChild(row);
      }
    } else {
      activeJobsEl.classList.add('is-hidden');
    }

    // 6. Single-sketch manual test send button (enabled even when autoPreviewPaused === true!)
    btnTestSend.disabled = !state.isGeneratable;
    btnTestSend.textContent = state.hasActiveJobs
      ? 'Send Another One-Shot Test'
      : 'Send One-Shot Test';

    // 7. Non-destructive preview card
    const preview = state.lastPreview;
    if (preview && preview.previewCanvas) {
      previewCard.classList.remove('is-hidden');
      testDetails.open = true;
      if (lastRenderedPreviewReqId !== preview.requestId) {
        lastRenderedPreviewReqId = preview.requestId;
        const pw = preview.width || preview.previewCanvas.width;
        const ph = preview.height || preview.previewCanvas.height;
        previewThumb.width = pw;
        previewThumb.height = ph;
        const tctx = previewThumb.getContext('2d');
        tctx.clearRect(0, 0, pw, ph);
        tctx.drawImage(preview.previewCanvas, 0, 0);
      }
      const totalMs =
        preview.timings && Number.isFinite(preview.timings.total_ms)
          ? `${preview.timings.total_ms.toFixed(1)} ms`
          : '-';
      const gpuMs =
        preview.timings && Number.isFinite(preview.timings.gpu_ms)
          ? `${preview.testServer ? 'simulated' : 'gpu'} ${preview.timings.gpu_ms.toFixed(1)} ms`
          : '';
      const appliedStrength =
        preview.appliedSettings && Number.isFinite(preview.appliedSettings.strength)
          ? ` · strength: ${preview.appliedSettings.strength.toFixed(2)}`
          : '';
      previewMeta.textContent = [
        ...(preview.testServer ? ['Test Result (Simulated · No AI)'] : []),
        `${preview.layerId} · rev ${preview.editRevision} · ${preview.mode} · ${preview.width}×${preview.height}`,
        `req: ${preview.requestId}${appliedStrength}`,
        `latency: ${totalMs}${gpuMs ? ` (${gpuMs})` : ''}`,
      ].join('\n');
      inputOverlayVisible.checked = state.previewOverlayVisible;
      const pct = Math.round(state.previewOverlayOpacity * 100);
      inputOverlayOpacity.value = String(pct);
      opacityLabel.textContent = `${pct}%`;
    } else {
      lastRenderedPreviewReqId = null;
      previewCard.classList.add('is-hidden');
    }
  }

  function getActiveEngine() {
    return (app && app.engine) || (manager && manager.engine) || null;
  }

  function getActiveManualFinish() {
    return manualFinish || (app && app.manualFinish) || null;
  }

  function syncClearPreviewsButton() {
    const ls = getActiveLayerStore();
    if (!ls) {
      clearPreviewsButton.disabled = true;
      return;
    }
    const summaries =
      typeof ls.getLayerSummaries === 'function'
        ? ls.getLayerSummaries()
        : typeof ls.getLayers === 'function'
          ? ls.getLayers().map((l) => ({
              hasPreview: Boolean(l.previewCanvas && l.previewRevision === l.editRevision),
            }))
          : [];
    const anyPreview = summaries.some((l) => Boolean(l && l.hasPreview));
    const finishCtrl = getActiveManualFinish();
    const finishState =
      finishCtrl && typeof finishCtrl.getState === 'function'
        ? finishCtrl.getState()
        : finishCtrl;
    const candidate = finishState ? finishState.candidate : null;
    const hasPendingFinishCandidate = Boolean(candidate && !candidate.stale);
    clearPreviewsButton.disabled = !(anyPreview || hasPendingFinishCandidate);
  }

  function syncAutoShowPreviews(connStateInput = null) {
    const targetEngine = getActiveEngine();
    if (!targetEngine || typeof targetEngine.setShowPreviews !== 'function') return;
    const connState =
      connStateInput ||
      (manager && typeof manager.getState === 'function' ? manager.getState() : null);
    const isConnected = Boolean(
      (connState && connState.isConnected) ||
        (manager && typeof manager.isConnected === 'function' && manager.isConnected())
    );
    const ls = getActiveLayerStore();
    const layers = ls && typeof ls.getLayers === 'function' ? ls.getLayers() : [];
    const anyLayerHasGenerateChecked = layers.some((l) => Boolean(l && l.autoPreviewEnabled));
    const finishCtrl = getActiveManualFinish();
    const finishState =
      finishCtrl && typeof finishCtrl.getState === 'function'
        ? finishCtrl.getState()
        : finishCtrl;
    const candidate = finishState ? finishState.candidate : null;
    const hasPendingFinishCandidate = Boolean(candidate && !candidate.stale);
    const shouldShow =
      isConnected && (anyLayerHasGenerateChecked || hasPendingFinishCandidate);
    targetEngine.setShowPreviews(shouldShow);
  }

  clearPreviewsButton.addEventListener('click', () => {
    const targetEngine = getActiveEngine();
    if (targetEngine && typeof targetEngine.clearAllPreviews === 'function') {
      targetEngine.clearAllPreviews();
    } else {
      const ls = getActiveLayerStore();
      if (ls && typeof ls.clearAllPreviews === 'function') {
        ls.clearAllPreviews();
      }
    }
    const finishCtrl = getActiveManualFinish();
    if (
      finishCtrl &&
      finishCtrl.candidate &&
      typeof finishCtrl.cancelCandidate === 'function'
    ) {
      void finishCtrl.cancelCandidate();
    }
    syncClearPreviewsButton();
  });

  const unsub = manager.subscribe((st) => {
    renderState(st);
    syncAutoShowPreviews(st);
    syncClearPreviewsButton();
    if (genSettings) {
      renderGenStrengthState(genSettings.getState());
    }
    renderPreviewTelemetry();
    if (paletteStore) {
      renderReferenceState();
    }
  });
  const activeLayerStore = getActiveLayerStore();
  const unsubLayerStorePreview =
    activeLayerStore && typeof activeLayerStore.subscribe === 'function'
      ? activeLayerStore.subscribe((event) => {
          const type = event && event.type;
          if (
            type === 'document:reset' ||
            type === 'layers:change' ||
            type === 'layer:autoPreview'
          ) {
            syncAutoShowPreviews();
          }
          syncClearPreviewsButton();
        })
      : null;
  const activeEngineForSync = getActiveEngine();
  const unsubEnginePreviewState =
    activeEngineForSync && typeof activeEngineForSync.on === 'function'
      ? activeEngineForSync.on('state', () => {
          syncClearPreviewsButton();
        })
      : null;
  const activeFinishForSync = getActiveManualFinish();
  const unsubManualFinishPreview =
    activeFinishForSync && typeof activeFinishForSync.subscribe === 'function'
      ? activeFinishForSync.subscribe(() => {
          syncAutoShowPreviews();
          syncClearPreviewsButton();
        })
      : null;
  const unsubGenSettings = genSettings
    ? genSettings.subscribe((gsState, event) => {
        renderGenStrengthState(gsState);
        if (event && (event.previewModeChanged || event.capabilitiesChanged)) {
          renderState(manager.getState());
          renderPreviewTelemetry();
        }
      })
    : null;
  const unsubAutoPreview = autoPreview
    ? autoPreview.subscribe((apState) => {
        renderAutoPreviewState(apState);
        syncGenerateGearState();
      })
    : null;
  const unsubStreamPreview = streamPreview
    ? streamPreview.subscribe((spState) => {
        renderStreamPreviewState(spState);
        syncGenerateGearState();
      })
    : null;
  const unsubPaletteRef = paletteStore
    ? paletteStore.subscribe((event) => {
        const type = event && event.type;
        if (type === 'palette:restore') {
          paletteRestoreSeq += 1;
          refLoadSeq += 1;
          thumbRenderSeq += 1;
          refErrorText = '';
          lastRenderedRefB64 = null;
        } else if (type === 'global:reference') {
          refErrorText = '';
        }
        renderReferenceState();
      })
    : null;

  const initialManagerState = manager.getState();
  renderState(initialManagerState);
  syncAutoShowPreviews(initialManagerState);
  syncClearPreviewsButton();
  if (genSettings) {
    renderGenStrengthState(genSettings.getState());
  }
  renderPreviewTelemetry();
  if (paletteStore) {
    renderReferenceState();
  }

  // --- Issue #158 Prompt Suggestions UI Wiring (Material Prompt + Global Prompt; Negative Prompt strictly excluded) ---
  const suggestionCleanups = [];
  if (promptSuggestions) {
    const detachMatSuggestions = attachPalettePromptSuggestions(root, {
      promptSuggestions,
      connectionManager: manager,
      getProjectContext,
    });
    if (typeof detachMatSuggestions === 'function') {
      suggestionCleanups.push(detachMatSuggestions);
    }

    const globalPromptInput =
      root && typeof root.getElementById === 'function'
        ? root.getElementById('input-global-prompt')
        : null;
    let globalSuggestContainer =
      root && typeof root.getElementById === 'function'
        ? root.getElementById('global-prompt-suggestions')
        : null;
    let globalSuggestChipsEl =
      root && typeof root.getElementById === 'function'
        ? root.getElementById('global-prompt-suggestions-chips')
        : null;

    if (globalPromptInput && !globalSuggestContainer) {
      const created = createSuggestionChipsContainer(doc, {
        id: 'global-prompt-suggestions',
        fieldKind: 'global',
        ariaLabel: 'Global prompt suggestions',
        groupAriaLabel: 'Global prompt suggestion chips',
      });
      globalSuggestContainer = created.container;
      globalSuggestChipsEl = created.chipsEl;
      const hostParent =
        (globalPromptInput.parentNode && globalPromptInput.parentNode.parentNode) ||
        globalPromptInput.parentNode;
      if (hostParent && typeof hostParent.appendChild === 'function') {
        hostParent.appendChild(globalSuggestContainer);
        suggestionCleanups.push(() => {
          if (globalSuggestContainer.parentNode === hostParent) {
            hostParent.removeChild(globalSuggestContainer);
          }
        });
      }
    }

    if (globalPromptInput && globalSuggestContainer && globalSuggestChipsEl) {
      let globalSuggestComposing = false;
      let globalPromptFocused = false;
      let applyingGlobalChipReplacement = false;
      let lastReadyGlobalSnapshot = null;
      let lastGlobalAppliedCount = -1;

      const isGlobalSuggestionsEnabled = () =>
        Boolean(manager.isConnected() && isPromptSuggestionsSupported(manager.capabilities));

      const readLiveGlobalProjectContext = () => {
        if (typeof getProjectContext === 'function') {
          const ctx = getProjectContext();
          if (ctx && typeof ctx === 'object') {
            return {
              projectId: ctx.projectId ?? null,
              projectSwitchEpoch: Number.isInteger(ctx.projectSwitchEpoch)
                ? ctx.projectSwitchEpoch
                : 0,
            };
          }
        }
        return { projectId: null, projectSwitchEpoch: 0 };
      };

      const buildGlobalSuggestionContext = () => {
        const proj = readLiveGlobalProjectContext();
        return {
          fieldKind: 'global',
          currentText: globalPromptInput.value,
          projectId: proj.projectId,
          projectSwitchEpoch: proj.projectSwitchEpoch,
        };
      };

      const handleGlobalChipSelect = (index) => {
        if (panelDestroyed || !isGlobalSuggestionsEnabled()) return;
        const ctx = buildGlobalSuggestionContext();
        const res = promptSuggestions.selectSuggestion(index, ctx);
        if (res && res.applied) {
          lastReadyGlobalSnapshot = null;
          applyingGlobalChipReplacement = true;
          try {
            applyUndoableTextareaReplacement(globalPromptInput, res.nextText, { doc });
          } finally {
            applyingGlobalChipReplacement = false;
          }
          if (paletteStore && typeof paletteStore.setGlobalPrompt === 'function') {
            paletteStore.setGlobalPrompt(globalPromptInput.value);
          }
        }
      };

      const renderGlobalSuggestions = (stateInput = null) => {
        if (panelDestroyed) return;
        const state = stateInput || promptSuggestions.getState();
        const enabled = isGlobalSuggestionsEnabled();
        const proj = readLiveGlobalProjectContext();

        if (
          state &&
          state.status === PROMPT_SUGGESTION_STATUS.READY &&
          state.fieldKind === 'global' &&
          state.stats &&
          state.stats.responsesApplied !== lastGlobalAppliedCount
        ) {
          lastGlobalAppliedCount = state.stats.responsesApplied;
          lastReadyGlobalSnapshot = {
            text: globalPromptInput.value,
            projectId: proj.projectId,
            projectSwitchEpoch: proj.projectSwitchEpoch,
          };
        }

        const projectMatches = Boolean(
          state &&
            state.projectId === proj.projectId &&
            state.projectSwitchEpoch === proj.projectSwitchEpoch
        );
        const snapshotMatches = Boolean(
          lastReadyGlobalSnapshot &&
            lastReadyGlobalSnapshot.text === globalPromptInput.value &&
            lastReadyGlobalSnapshot.projectId === proj.projectId &&
            lastReadyGlobalSnapshot.projectSwitchEpoch === proj.projectSwitchEpoch
        );

        const visible = Boolean(
          enabled &&
            state &&
            state.supported !== false &&
            state.status === PROMPT_SUGGESTION_STATUS.READY &&
            state.fieldKind === 'global' &&
            !globalSuggestComposing &&
            !state.isComposing &&
            projectMatches &&
            snapshotMatches &&
            Array.isArray(state.suggestions) &&
            state.suggestions.length === 3
        );

        renderSuggestionChips(globalSuggestContainer, globalSuggestChipsEl, doc, {
          suggestions: visible ? state.suggestions : [],
          fieldKind: 'global',
          visible,
          onSelect: handleGlobalChipSelect,
        });
      };

      const triggerGlobalFieldOpen = ({ onlyIfEmpty = false } = {}) => {
        if (panelDestroyed || !isGlobalSuggestionsEnabled()) {
          renderGlobalSuggestions();
          return;
        }
        const currentText = globalPromptInput.value;
        if (onlyIfEmpty && currentText.trim() !== '') return;
        const ctx = buildGlobalSuggestionContext();
        const st = promptSuggestions.getState();
        const alreadyCurrent =
          st.fieldKind === 'global' &&
          (st.status === PROMPT_SUGGESTION_STATUS.READY ||
            st.status === PROMPT_SUGGESTION_STATUS.LOADING) &&
          lastReadyGlobalSnapshot &&
          lastReadyGlobalSnapshot.text === ctx.currentText &&
          lastReadyGlobalSnapshot.projectId === ctx.projectId &&
          lastReadyGlobalSnapshot.projectSwitchEpoch === ctx.projectSwitchEpoch;
        if (alreadyCurrent) return;
        promptSuggestions.handleFieldOpen(ctx, { immediate: true });
      };

      const onGlobalFocus = () => {
        if (applyingGlobalChipReplacement) {
          globalPromptFocused = true;
          return;
        }
        if (globalPromptFocused) return;
        globalPromptFocused = true;
        triggerGlobalFieldOpen({ onlyIfEmpty: false });
      };
      const onGlobalBlur = (e) => {
        if (!globalPromptFocused) return;
        globalPromptFocused = false;
        const related = e && e.relatedTarget;
        if (related && isDescendantOf(globalSuggestContainer, related)) {
          return;
        }
        promptSuggestions.handleFieldBlur();
      };
      const onGlobalCompStart = () => {
        globalSuggestComposing = true;
        lastReadyGlobalSnapshot = null;
        if (isGlobalSuggestionsEnabled()) {
          promptSuggestions.handleCompositionStart(buildGlobalSuggestionContext());
        } else {
          renderGlobalSuggestions();
        }
      };
      const onGlobalCompEnd = () => {
        globalSuggestComposing = false;
        lastReadyGlobalSnapshot = null;
        if (isGlobalSuggestionsEnabled()) {
          promptSuggestions.handleCompositionEnd(buildGlobalSuggestionContext());
        } else {
          renderGlobalSuggestions();
        }
      };
      const onGlobalInput = (e) => {
        if (globalSuggestComposing) {
          if (isGlobalSuggestionsEnabled()) {
            promptSuggestions.handleInputChange(buildGlobalSuggestionContext());
          }
          return;
        }
        if (e && e.isComposing) return;
        lastReadyGlobalSnapshot = null;
        if (applyingGlobalChipReplacement) return;
        if (isGlobalSuggestionsEnabled()) {
          promptSuggestions.handleInputChange(buildGlobalSuggestionContext());
        } else {
          renderGlobalSuggestions();
        }
      };

      globalPromptInput.addEventListener('focus', onGlobalFocus);
      globalPromptInput.addEventListener('focusin', onGlobalFocus);
      globalPromptInput.addEventListener('blur', onGlobalBlur);
      globalPromptInput.addEventListener('focusout', onGlobalBlur);
      globalPromptInput.addEventListener('compositionstart', onGlobalCompStart);
      globalPromptInput.addEventListener('compositionend', onGlobalCompEnd);
      globalPromptInput.addEventListener('input', onGlobalInput);
      suggestionCleanups.push(() => {
        globalPromptInput.removeEventListener('focus', onGlobalFocus);
        globalPromptInput.removeEventListener('focusin', onGlobalFocus);
        globalPromptInput.removeEventListener('blur', onGlobalBlur);
        globalPromptInput.removeEventListener('focusout', onGlobalBlur);
        globalPromptInput.removeEventListener('compositionstart', onGlobalCompStart);
        globalPromptInput.removeEventListener('compositionend', onGlobalCompEnd);
        globalPromptInput.removeEventListener('input', onGlobalInput);
      });

      const dockRefTabBtn =
        root && typeof root.getElementById === 'function'
          ? root.getElementById('dock-tab-reference')
          : null;
      if (dockRefTabBtn) {
        const onDockRefTabClick = () => {
          if (!app || typeof app.isSidebarOpen !== 'function' || app.isSidebarOpen()) {
            triggerGlobalFieldOpen({ onlyIfEmpty: true });
          }
        };
        dockRefTabBtn.addEventListener('click', onDockRefTabClick);
        suggestionCleanups.push(() => {
          dockRefTabBtn.removeEventListener('click', onDockRefTabClick);
        });
      }

      if (app && typeof app.setStudioTab === 'function') {
        const origSetStudioTab = app.setStudioTab;
        const wrappedSetStudioTab = (tab, opts) => {
          const result = origSetStudioTab(tab, opts);
          if (
            !panelDestroyed &&
            tab === 'reference' &&
            (!app || typeof app.isSidebarOpen !== 'function' || app.isSidebarOpen())
          ) {
            triggerGlobalFieldOpen({ onlyIfEmpty: true });
          }
          return result;
        };
        app.setStudioTab = wrappedSetStudioTab;
        suggestionCleanups.push(() => {
          if (app.setStudioTab === wrappedSetStudioTab) {
            app.setStudioTab = origSetStudioTab;
          }
        });
      }

      const unsubPromptSuggest = promptSuggestions.subscribe((st) => {
        renderGlobalSuggestions(st);
      });
      const unsubGlobalConn = manager.subscribe(() => {
        if (!isGlobalSuggestionsEnabled()) {
          lastReadyGlobalSnapshot = null;
        }
        renderGlobalSuggestions();
      });
      const unsubGlobalPalette = paletteStore
        ? paletteStore.subscribe((event) => {
            if (event && (event.type === 'palette:restore' || event.type === 'global:prompt')) {
              if (event.type === 'palette:restore') {
                lastReadyGlobalSnapshot = null;
              }
              renderGlobalSuggestions();
            }
          })
        : null;

      suggestionCleanups.push(() => {
        unsubPromptSuggest();
        unsubGlobalConn();
        if (unsubGlobalPalette) unsubGlobalPalette();
        renderSuggestionChips(globalSuggestContainer, globalSuggestChipsEl, doc, {
          suggestions: [],
          fieldKind: 'global',
          visible: false,
        });
      });

      renderGlobalSuggestions();
    }
  }

  // Mount via app.registerPanel extension hooks
  const unmountFns = [];
  if (app && typeof app.registerPanel === 'function') {
    if (app.slots?.topbarStatus) {
      unmountFns.push(app.registerPanel('topbarStatus', statusPill));
    }
    if (app.slots && app.slots.topbar) {
      unmountFns.push(app.registerPanel('topbar', topbarEl));
    }
    if (app.slots && app.slots.generation) {
      unmountFns.push(app.registerPanel('generation', panelEl));
    }
    if (hasReferenceSlot) {
      unmountFns.push(app.registerPanel('reference', refPanelEl));
    }
  }

  return {
    topbarEl,
    rasterizeButton,
    clearPreviewsButton,
    regenerateButton,
    syncAutoShowPreviews,
    panelEl,
    onStudioAvailable() {
      developer.body.prepend(manualConnection);
    },
    refPanelEl: hasReferenceSlot ? refPanelEl : null,
    destroy() {
      panelDestroyed = true;
      refLoadSeq += 1;
      thumbRenderSeq += 1;
      if (metricsFeedbackTimer) clearTimeout(metricsFeedbackTimer);
      for (const cleanup of suggestionCleanups) {
        cleanup();
      }
      suggestionCleanups.length = 0;
      unsub();
      if (unsubLayerStorePreview) unsubLayerStorePreview();
      if (unsubEnginePreviewState) unsubEnginePreviewState();
      if (unsubManualFinishPreview) unsubManualFinishPreview();
      if (unsubGenSettings) unsubGenSettings();
      if (unsubAutoPreview) unsubAutoPreview();
      if (unsubStreamPreview) unsubStreamPreview();
      if (unsubPaletteRef) unsubPaletteRef();
      for (const fn of unmountFns) {
        fn();
      }
    },
  };
}
