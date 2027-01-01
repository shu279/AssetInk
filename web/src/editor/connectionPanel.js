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
import { FINISH_SCOPES, COMPARE_MODES } from './manualFinishController.js';
import { stripPngDataUrlPrefix } from '../canvas/layerStore.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

const SERVER_STATUS_LABELS = Object.freeze({
  starting: 'Starting (loading models)',
  ready: 'Ready',
  busy: 'Busy (generating)',
  error: 'Server Error',
});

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
    text: kind ? `Connected (${kind})` : 'Connected · Ready',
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
 * Mount both `topbar` and `generation` panels through `app.registerPanel(...)`.
 */
export function mountEditorPanels({
  app,
  manager,
  autoPreview = null,
  streamPreview = null,
  lassoTool = null,
  manualFinish = null,
  paletteStore = null,
  generationSettings = null,
  root = document,
}) {
  const doc = (root && (root.ownerDocument || root)) || document;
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
  });

  const statusPill = createEl(doc, 'button', {
    id: 'editor-topbar-status',
    className: 'editor-status-pill is-disconnected',
    attrs: { type: 'button', 'aria-live': 'polite' },
  });
  setTooltipAttrs(statusPill, {
    title: 'Server Status',
    desc: 'Click to open the Server panel',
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
    className: 'btn btn-icon btn-xs editor-topbar-btn',
    attrs: {
      type: 'button',
      'aria-pressed': 'false',
    },
  });
  const pauseIconWrap = createEl(doc, 'span', {
    className: 'editor-topbar-icon-wrap',
    attrs: { 'aria-hidden': 'true' },
  });
  const pauseSrLabel = createEl(doc, 'span', {
    className: 'sr-only',
    text: 'Auto-Preview: ON',
  });
  const iconPauseSvg = createSvgIcon(['M10 4H6v16h4V4z', 'M18 4h-4v16h4V4z'], 14);
  const iconPlaySvg = createSvgIcon(['M6 4l14 8-14 8V4z'], 14);
  pauseIconWrap.appendChild(iconPauseSvg);
  btnTopbarPause.appendChild(pauseIconWrap);
  btnTopbarPause.appendChild(pauseSrLabel);
  setTooltipAttrs(btnTopbarPause, {
    title: 'Auto-Preview: ON',
    desc: 'Click to pause 5-second automatic preview updates (manual generation stays available)',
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

  topbarEl.appendChild(statusPill);
  topbarEl.appendChild(btnTopbarPause);
  topbarEl.appendChild(btnTopbarStop);

  // --- 2. Server Connection & Generation Sidebar Panel ---
  const panelEl = createEl(doc, 'section', {
    id: 'editor-connection-panel',
    className: 'panel editor-panel',
    attrs: { 'aria-label': 'Server' },
  });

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
  headerRow.appendChild(epochBadge);
  panelEl.appendChild(headerRow);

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
  panelEl.appendChild(selectWrap);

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
  connBtnRow.appendChild(btnRefreshHealth);
  panelEl.appendChild(connBtnRow);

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
  panelEl.appendChild(mgmtDetails);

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
  serverInfoDetails.appendChild(infoBox);
  panelEl.appendChild(serverInfoDetails);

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

  // --- Separate Auto-Preview Pause vs Active Stop Controls ---
  panelEl.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: 'Auto-Preview & Job Control' })
  );

  const controlsStack = createEl(doc, 'div', { className: 'editor-controls-stack' });
  const btnTogglePause = createEl(doc, 'button', {
    id: 'editor-btn-toggle-pause',
    className: 'btn btn-xs editor-btn-full',
    text: 'Pause Auto-Preview',
    attrs: { type: 'button' },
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
    text: 'Auto-preview: 5s interval · Idle',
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

  panelEl.appendChild(controlsStack);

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
    className: 'badge badge-muted editor-mono',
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
  genStrengthSection.appendChild(genStrengthStepsBadge);
  genStrengthSection.appendChild(genStrengthWarnEl);
  genStrengthSection.appendChild(interiorAlphaWrap);
  genStrengthSection.appendChild(synthesisModeWrap);
  genStrengthSection.appendChild(cropDetailWrap);
  panelEl.appendChild(genStrengthSection);

  // --- Manual Finish Generation & Candidate Confirmation (Issue #13) ---
  const finishSection = createEl(doc, 'div', {
    id: 'editor-finish-section',
    className: `editor-controls-stack${manualFinish ? '' : ' is-hidden'}`,
  });
  finishSection.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: 'Manual Finish' })
  );

  const scopeRow = createEl(doc, 'div', { className: 'editor-scope-row' });
  const btnScopeWhole = createEl(doc, 'button', {
    id: 'editor-btn-scope-whole',
    className: 'btn btn-xs is-active',
    text: 'Whole Canvas',
    attrs: { type: 'button', 'aria-pressed': 'true' },
  });
  const btnScopeLasso = createEl(doc, 'button', {
    id: 'editor-btn-scope-lasso',
    className: 'btn btn-xs',
    text: 'Inside Lasso',
    attrs: { type: 'button', 'aria-pressed': 'false' },
  });
  scopeRow.appendChild(btnScopeWhole);
  scopeRow.appendChild(btnScopeLasso);
  finishSection.appendChild(scopeRow);

  const lassoStatusEl = createEl(doc, 'div', {
    id: 'editor-lasso-status',
    className: 'hint-text editor-mono',
    text: 'Lasso: None',
  });
  finishSection.appendChild(lassoStatusEl);

  const btnRunFinish = createEl(doc, 'button', {
    id: 'editor-btn-run-finish',
    className: 'btn btn-primary editor-btn-full',
    text: 'Run Finish Generation',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  finishSection.appendChild(btnRunFinish);

  const finishStatusEl = createEl(doc, 'div', {
    id: 'editor-finish-status',
    className: 'hint-text',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  finishSection.appendChild(finishStatusEl);

  const finishCandidateCard = createEl(doc, 'div', {
    id: 'editor-finish-candidate-card',
    className: 'editor-preview-card is-hidden',
  });
  const finishStage = createEl(doc, 'div', { className: 'editor-preview-stage' });
  const finishThumb = createEl(doc, 'canvas', {
    id: 'editor-finish-thumb',
    className: 'editor-preview-thumb',
  });
  finishStage.appendChild(finishThumb);

  const finishMetaEl = createEl(doc, 'div', {
    id: 'editor-finish-meta',
    className: 'editor-preview-meta editor-mono',
  });
  const finishStaleBanner = createEl(doc, 'p', {
    id: 'editor-finish-stale-banner',
    className: 'editor-inline-note is-hidden',
    text: 'Artwork changed — regenerate to commit.',
  });
  const btnFinishCompare = createEl(doc, 'button', {
    id: 'editor-btn-finish-compare',
    className: 'btn btn-xs editor-btn-full',
    text: 'Compare Original',
    attrs: { type: 'button' },
  });
  const finishActionRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnFinishConfirm = createEl(doc, 'button', {
    id: 'editor-btn-finish-confirm',
    className: 'btn btn-xs btn-primary editor-btn-grow',
    text: 'Confirm & Apply',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnFinishCancel = createEl(doc, 'button', {
    id: 'editor-btn-finish-cancel',
    className: 'btn btn-xs btn-subtle',
    text: 'Discard',
    attrs: { type: 'button' },
  });
  finishActionRow.appendChild(btnFinishConfirm);
  finishActionRow.appendChild(btnFinishCancel);

  finishCandidateCard.appendChild(finishStage);
  finishCandidateCard.appendChild(finishMetaEl);
  finishCandidateCard.appendChild(finishStaleBanner);
  finishCandidateCard.appendChild(btnFinishCompare);
  finishCandidateCard.appendChild(finishActionRow);
  finishSection.appendChild(finishCandidateCard);
  panelEl.appendChild(finishSection);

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
    className: 'editor-ref-dropzone',
    attrs: {
      role: 'button',
      tabindex: '0',
      'aria-label': 'Drop a style reference image or click to browse',
    },
  });
  const dropIcon = createSvgIcon(
    [
      'M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z',
      'M8.5 10a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3z',
      'M21 15l-5-5L5 21',
    ],
    22
  );
  refDropzone.appendChild(dropIcon);
  refDropzone.appendChild(
    createEl(doc, 'span', {
      className: 'editor-ref-dropzone-title',
      text: 'Drop Reference Image',
    })
  );
  refDropzone.appendChild(
    createEl(doc, 'span', {
      className: 'editor-ref-dropzone-sub',
      text: 'PNG, JPEG, WebP · or click to browse',
    })
  );

  const inputRefFile = createEl(doc, 'input', {
    id: 'editor-input-ref-file',
    className: 'is-hidden',
    attrs: { type: 'file', accept: 'image/png,image/jpeg,image/webp' },
  });
  const refBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnRefSelect = createEl(doc, 'button', {
    id: 'editor-btn-ref-select',
    className: 'btn btn-xs editor-btn-grow',
    text: 'Choose Image',
    attrs: { type: 'button' },
  });
  const btnRefClear = createEl(doc, 'button', {
    id: 'editor-btn-ref-clear',
    className: 'btn btn-xs btn-subtle',
    text: 'Clear',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  refBtnRow.appendChild(btnRefSelect);
  refBtnRow.appendChild(btnRefClear);

  const refStatusEl = createEl(doc, 'div', {
    id: 'editor-ref-status',
    className: 'hint-text',
    text: 'None',
  });
  const refThumbStage = createEl(doc, 'div', {
    id: 'editor-ref-thumb-stage',
    className: 'editor-preview-stage is-hidden',
  });
  const refThumbCanvas = createEl(doc, 'canvas', {
    id: 'editor-ref-thumb',
    className: 'editor-ref-thumb',
  });
  refThumbStage.appendChild(refThumbCanvas);

  const refWeightRow = createEl(doc, 'div', {
    id: 'editor-ref-weight-row',
    className: 'editor-opacity-row is-hidden',
  });
  refWeightRow.appendChild(createEl(doc, 'span', { text: 'Strength' }));
  const inputRefWeight = createEl(doc, 'input', {
    id: 'editor-input-ref-weight',
    attrs: { type: 'range', min: '0', max: '100', step: '5', value: '60' },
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
  refSection.appendChild(refBtnRow);
  refSection.appendChild(refStatusEl);
  refSection.appendChild(refThumbStage);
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
  panelEl.appendChild(testDetails);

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

  // --- Issue #13 Manual Finish & Reference Image bindings ---
  let lastRenderedFinishReqId = null;
  let lastRenderedRefSig = null;

  btnScopeWhole.addEventListener('click', () => {
    if (manualFinish) manualFinish.setScope(FINISH_SCOPES.WHOLE);
  });

  btnScopeLasso.addEventListener('click', () => {
    if (manualFinish) manualFinish.setScope(FINISH_SCOPES.LASSO);
  });

  btnRunFinish.addEventListener('click', () => {
    if (!manualFinish) return;
    manualFinish.generateFinish({
      globalPrompt: inputTestPrompt.value.trim(),
      negativePrompt: inputTestNegative.value.trim(),
    });
  });

  btnFinishCompare.addEventListener('click', () => {
    if (manualFinish) manualFinish.toggleCompareOriginal();
  });

  btnFinishConfirm.addEventListener('click', () => {
    if (manualFinish) manualFinish.confirmCandidate();
  });

  btnFinishCancel.addEventListener('click', () => {
    if (manualFinish) manualFinish.cancelCandidate();
  });

  function isSupportedRefImageFile(file) {
    if (!file) return false;
    const type = String(file.type || '').toLowerCase();
    if (type === 'image/png' || type === 'image/jpeg' || type === 'image/webp') {
      return true;
    }
    const name = String(file.name || '').toLowerCase();
    return /\.(png|jpe?g|webp)$/.test(name);
  }

  function loadReferenceImageFile(file) {
    if (!file || !paletteStore) return;
    if (!isSupportedRefImageFile(file)) {
      refStatusEl.textContent = 'Unsupported file type. Drop a PNG, JPEG, or WebP image.';
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = typeof reader.result === 'string' ? reader.result : '';
      if (!dataUrl) return;
      const img = new Image();
      img.onload = () => {
        const maxSide = 1024;
        const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
        const w = Math.max(1, Math.round((img.naturalWidth || img.width) * scale));
        const h = Math.max(1, Math.round((img.naturalHeight || img.height) * scale));
        const cv = doc.createElement('canvas');
        cv.width = w;
        cv.height = h;
        const ctx = cv.getContext('2d');
        ctx.clearRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        const rawB64 = stripPngDataUrlPrefix(cv.toDataURL('image/png'));
        const weight = Number(inputRefWeight.value) / 100;
        paletteStore.setReferenceImage({
          image_png_base64: rawB64,
          mode: 'style',
          weight: Number.isFinite(weight) ? weight : 0.6,
        });
      };
      img.onerror = () => {
        refStatusEl.textContent = 'Could not load reference image. Choose a PNG, JPEG, or WebP file.';
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }

  btnRefSelect.addEventListener('click', () => {
    inputRefFile.click();
  });

  refDropzone.addEventListener('click', () => {
    inputRefFile.click();
  });

  refDropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      inputRefFile.click();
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
  refDropzone.addEventListener('dragleave', () => {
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

  btnRefClear.addEventListener('click', () => {
    if (paletteStore) {
      paletteStore.setReferenceImage(null);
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

  function renderFinishState(fState) {
    if (!manualFinish || !fState) return;
    const isWhole = fState.scope === FINISH_SCOPES.WHOLE;
    btnScopeWhole.classList.toggle('is-active', isWhole);
    btnScopeWhole.setAttribute('aria-pressed', String(isWhole));
    btnScopeLasso.classList.toggle('is-active', !isWhole);
    btnScopeLasso.setAttribute('aria-pressed', String(!isWhole));

    if (fState.hasLassoSelection) {
      lassoStatusEl.textContent = `Lasso: ${fState.lassoPixelCount} px`;
    } else {
      lassoStatusEl.textContent = 'Lasso: None';
    }

    const needLassoMissing = !isWhole && !fState.hasLassoSelection;
    btnRunFinish.disabled = !fState.isGeneratable || fState.isGenerating || needLassoMissing;
    btnRunFinish.textContent = fState.isGenerating
      ? 'Generating Finish...'
      : isWhole
        ? 'Finish Whole Canvas'
        : 'Finish Inside Lasso';

    finishStatusEl.textContent = fState.lastStatusMessage || '';

    const cand = fState.candidate;
    if (cand && cand.candidateCanvas) {
      finishCandidateCard.classList.remove('is-hidden');
      const renderSrc =
        cand.scope === FINISH_SCOPES.LASSO && cand.maskedPreviewCanvas
          ? cand.maskedPreviewCanvas
          : cand.candidateCanvas;
      if (lastRenderedFinishReqId !== cand.requestId) {
        lastRenderedFinishReqId = cand.requestId;
        finishThumb.width = renderSrc.width;
        finishThumb.height = renderSrc.height;
        const tctx = finishThumb.getContext('2d');
        tctx.clearRect(0, 0, renderSrc.width, renderSrc.height);
        tctx.drawImage(renderSrc, 0, 0);
      }
      const scopeLabel = cand.scope === FINISH_SCOPES.LASSO ? 'Lasso' : 'Whole';
      const totalMs =
        cand.timings && Number.isFinite(cand.timings.total_ms)
          ? `${cand.timings.total_ms.toFixed(1)} ms`
          : '-';
      const appliedStrength =
        cand.appliedSettings && Number.isFinite(cand.appliedSettings.strength)
          ? ` · strength: ${cand.appliedSettings.strength.toFixed(2)}`
          : '';
      finishMetaEl.textContent = [
        `${cand.layerId} · rev ${cand.baseEditRevision} · ${scopeLabel} · ${cand.width}×${cand.height}`,
        `req: ${cand.requestId}${appliedStrength} · latency: ${totalMs}`,
      ].join('\n');

      finishStaleBanner.classList.toggle('is-hidden', !cand.stale);
      btnFinishCompare.disabled = Boolean(cand.stale);
      btnFinishCompare.textContent =
        fState.compareMode === COMPARE_MODES.ORIGINAL ? 'Show Candidate' : 'Compare Original';
      btnFinishConfirm.disabled = !fState.canConfirm;
    } else {
      lastRenderedFinishReqId = null;
      finishCandidateCard.classList.add('is-hidden');
    }
  }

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

    if (hasRef) {
      btnRefClear.disabled = false;
      refThumbStage.classList.remove('is-hidden');
      refWeightRow.classList.remove('is-hidden');
      const w = Number.isFinite(ref.weight) ? ref.weight : 0.6;
      inputRefWeight.value = String(Math.round(w * 100));
      refWeightLabel.textContent = w.toFixed(2);
      refStatusEl.textContent = `Active (${ref.mode || 'style'} · strength ${w.toFixed(2)})`;

      const sig = `${ref.image_png_base64.length}:${ref.image_png_base64.slice(0, 24)}`;
      if (lastRenderedRefSig !== sig && typeof Image !== 'undefined') {
        lastRenderedRefSig = sig;
        const img = new Image();
        img.onload = () => {
          refThumbCanvas.width = img.naturalWidth || img.width;
          refThumbCanvas.height = img.naturalHeight || img.height;
          const ctx = refThumbCanvas.getContext('2d');
          ctx.clearRect(0, 0, refThumbCanvas.width, refThumbCanvas.height);
          ctx.drawImage(img, 0, 0);
        };
        img.src = `data:image/png;base64,${ref.image_png_base64}`;
      }
    } else {
      lastRenderedRefSig = null;
      btnRefClear.disabled = true;
      refThumbStage.classList.add('is-hidden');
      refWeightRow.classList.add('is-hidden');
      refStatusEl.textContent = 'None';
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
      `Auto-preview: ${modeLabel} · In-flight ${apState.inFlightCount} · Applied ${c.applied} / Stale ${c.discarded_stale}`;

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
      `Stream preview: ${modeName} · ${runLabel} · In-flight ${spState.inFlightCount} · ` +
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

  // --- Reactive render ---
  function renderState(state) {
    // 1. Topbar badge, studio dock AI status dot, & quick icon buttons
    const badge = describeConnectionBadge(state);
    statusPill.className = `editor-status-pill ${badge.cls}`;
    statusText.textContent = badge.text;
    const dockAiDot =
      root && typeof root.getElementById === 'function' ? root.getElementById('dock-ai-dot') : null;
    if (dockAiDot) {
      dockAiDot.className = `dock-status-dot ${badge.cls}`;
    }
    const statusDesc = state.selectedServer
      ? `${badge.text} · Endpoint: ${state.selectedServer.url} (epoch #${state.connectionEpoch}) — Click to open Server`
      : `${badge.text} · No server selected — Click to open Server`;
    setTooltipAttrs(statusPill, {
      title: 'Server Status',
      desc: statusDesc,
      placement: 'bottom',
    });

    const isPaused = Boolean(state.autoPreviewPaused);
    pauseSrLabel.textContent = isPaused ? 'Auto-Preview: Paused' : 'Auto-Preview: ON';
    pauseIconWrap.innerHTML = '';
    pauseIconWrap.appendChild(isPaused ? iconPlaySvg : iconPauseSvg);
    btnTopbarPause.classList.toggle('is-paused', isPaused);
    btnTopbarPause.setAttribute('aria-pressed', String(isPaused));
    const streamActive = isStreamModeActive();
    setTooltipAttrs(btnTopbarPause, {
      title: isPaused ? 'Auto-Preview: Paused (click to resume)' : 'Auto-Preview: ON (click to pause)',
      desc: streamActive
        ? isPaused
          ? 'Stream auto-preview is paused (manual generation still works)'
          : 'Stream auto-preview is active (pausing does not block manual generation)'
        : isPaused
          ? '5-second auto-preview is paused (manual generation still works)'
          : '5-second auto-preview is active (pausing does not block manual generation)',
      placement: 'bottom',
    });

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

    // 5. Auto-preview pause vs active job stop
    btnTogglePause.textContent = state.autoPreviewPaused
      ? 'Resume Auto-Preview'
      : 'Pause Auto-Preview';
    btnTogglePause.classList.toggle('is-paused', state.autoPreviewPaused);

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

  const unsub = manager.subscribe((st) => {
    renderState(st);
    if (genSettings) {
      renderGenStrengthState(genSettings.getState());
    }
    renderPreviewTelemetry();
    if (manualFinish) {
      renderFinishState(manualFinish.getState());
    }
    if (paletteStore) {
      renderReferenceState();
    }
  });
  const unsubGenSettings = genSettings
    ? genSettings.subscribe((gsState, event) => {
        renderGenStrengthState(gsState);
        if (event && (event.previewModeChanged || event.capabilitiesChanged)) {
          renderState(manager.getState());
          renderPreviewTelemetry();
        }
      })
    : null;
  const unsubAutoPreview = autoPreview ? autoPreview.subscribe(renderAutoPreviewState) : null;
  const unsubStreamPreview = streamPreview ? streamPreview.subscribe(renderStreamPreviewState) : null;
  const unsubFinish = manualFinish ? manualFinish.subscribe(renderFinishState) : null;
  const unsubLasso =
    lassoTool && manualFinish
      ? lassoTool.subscribe(() => renderFinishState(manualFinish.getState()))
      : null;
  const unsubPaletteRef = paletteStore ? paletteStore.subscribe(() => renderReferenceState()) : null;

  renderState(manager.getState());
  if (genSettings) {
    renderGenStrengthState(genSettings.getState());
  }
  renderPreviewTelemetry();
  if (manualFinish) {
    renderFinishState(manualFinish.getState());
  }
  if (paletteStore) {
    renderReferenceState();
  }

  // Mount via app.registerPanel extension hooks
  const unmountFns = [];
  if (app && typeof app.registerPanel === 'function') {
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
    panelEl,
    refPanelEl: hasReferenceSlot ? refPanelEl : null,
    destroy() {
      if (metricsFeedbackTimer) clearTimeout(metricsFeedbackTimer);
      unsub();
      if (unsubGenSettings) unsubGenSettings();
      if (unsubAutoPreview) unsubAutoPreview();
      if (unsubStreamPreview) unsubStreamPreview();
      if (unsubFinish) unsubFinish();
      if (unsubLasso) unsubLasso();
      if (unsubPaletteRef) unsubPaletteRef();
      for (const fn of unmountFns) {
        fn();
      }
    },
  };
}
