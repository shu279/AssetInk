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
  starting: '起動中（モデル読込中）',
  ready: '待機中 (ready)',
  busy: '生成中 (busy)',
  error: 'サーバー異常 (error)',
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
    return { cls: 'is-connecting', text: '接続中...' };
  }
  if (state.connectionState === CONNECTION_STATES.ERROR) {
    return { cls: 'is-error', text: '接続エラー' };
  }
  if (state.connectionState === CONNECTION_STATES.DISCONNECTED) {
    return { cls: 'is-disconnected', text: '未接続（オフライン）' };
  }
  if (state.serverStatus === 'starting') {
    return { cls: 'is-starting', text: 'サーバー起動中' };
  }
  if (state.serverStatus === 'error') {
    return { cls: 'is-error', text: 'サーバー異常' };
  }
  if (isTestServer(state.health)) {
    const busy = state.hasActiveJobs || state.serverStatus === 'busy';
    return {
      cls: busy ? 'is-busy is-test' : 'is-ready is-test',
      text: busy ? 'AI生成なし・処理中' : 'AI生成なし',
    };
  }
  if (state.hasActiveJobs) {
    return { cls: 'is-busy', text: `生成中 (${state.activeJobs.length}件)` };
  }
  if (state.serverStatus === 'busy') {
    return { cls: 'is-busy', text: '接続済み · 処理中' };
  }
  const kind = state.health && state.health.server_kind ? state.health.server_kind : '';
  return {
    cls: 'is-ready',
    text: kind ? `接続済み (${kind})` : '接続済み · 待機中',
  };
}

function describePreviousStateJa(prevState) {
  switch (prevState) {
    case 'queued':
      return '待機中 (queued)';
    case 'running':
      return '実行中 (running)';
    case 'cancelled':
      return '停止済み (cancelled)';
    case 'finished':
      return '完了済み';
    default:
      return prevState || '不明';
  }
}

function createCapChip(doc, label, supported) {
  const chip = createEl(doc, 'span', {
    className: `editor-cap-chip ${supported ? 'is-supported' : 'is-unsupported'}`,
    text: `${label}: ${supported ? '可' : '不可'}`,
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
  lassoTool = null,
  manualFinish = null,
  paletteStore = null,
  root = document,
}) {
  const doc = (root && (root.ownerDocument || root)) || document;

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
    title: 'GPU サーバー接続状態',
    desc: 'クリックして右パネルの AI 生成・サーバー接続タブを開きます',
    placement: 'bottom',
  });
  const statusDot = createEl(doc, 'span', {
    className: 'editor-status-dot',
    attrs: { 'aria-hidden': 'true' },
  });
  const statusText = createEl(doc, 'span', {
    id: 'editor-topbar-status-text',
    className: 'editor-status-text',
    text: '未接続（オフライン）',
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
    text: '自動更新: ON',
  });
  const iconPauseSvg = createSvgIcon(['M10 4H6v16h4V4z', 'M18 4h-4v16h4V4z'], 14);
  const iconPlaySvg = createSvgIcon(['M6 4l14 8-14 8V4z'], 14);
  pauseIconWrap.appendChild(iconPauseSvg);
  btnTopbarPause.appendChild(pauseIconWrap);
  btnTopbarPause.appendChild(pauseSrLabel);
  setTooltipAttrs(btnTopbarPause, {
    title: '自動プレビュー: ON',
    desc: 'クリックで5秒自動プレビューを一時停止します（手動生成には影響しません）',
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
    text: '生成停止',
  });
  btnTopbarStop.appendChild(iconStopSvg);
  btnTopbarStop.appendChild(stopSrLabel);
  setTooltipAttrs(btnTopbarStop, {
    title: '生成を停止',
    desc: '実行中・待機中の生成リクエストをサーバーへ停止通知します',
    disabledDesc: '実行中の生成がないため現在は無効です',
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

  // --- 2. Generation / Connection Sidebar Panel ---
  const panelEl = createEl(doc, 'section', {
    id: 'editor-connection-panel',
    className: 'panel editor-panel',
    attrs: { 'aria-label': 'GPUサーバー接続と生成' },
  });

  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(createEl(doc, 'h2', { className: 'panel-title', text: 'GPU サーバー接続・生成' }));
  const epochBadge = createEl(doc, 'span', {
    id: 'editor-epoch-badge',
    className: 'badge badge-muted',
    text: 'epoch #0',
    attrs: { title: '接続セッション世代番号（古い応答の除外に使用）' },
  });
  headerRow.appendChild(epochBadge);
  panelEl.appendChild(headerRow);

  // Server selector & connect/disconnect controls
  const selectWrap = createEl(doc, 'div', { className: 'editor-field-block' });
  selectWrap.appendChild(
    createEl(doc, 'label', {
      className: 'editor-label',
      text: '接続先サーバー',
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
    text: '接続',
    attrs: { type: 'button' },
  });
  const btnReconnect = createEl(doc, 'button', {
    id: 'editor-btn-reconnect',
    className: 'btn btn-xs',
    text: '再接続',
    attrs: { type: 'button' },
  });
  const btnDisconnect = createEl(doc, 'button', {
    id: 'editor-btn-disconnect',
    className: 'btn btn-xs btn-subtle',
    text: '切断',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnRefreshHealth = createEl(doc, 'button', {
    id: 'editor-btn-refresh-health',
    className: 'btn btn-xs btn-subtle',
    text: '更新',
    attrs: { type: 'button', disabled: 'disabled', title: '/health と /capabilities を再確認' },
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
      text: '接続先 URL の登録・編集・削除',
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
      placeholder: '表示名（例: A100 SSH転送）',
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
  inputServerKind.appendChild(createEl(doc, 'option', { text: '実機 GPU サーバー (SSH転送等)', attrs: { value: 'gpu' } }));
  inputServerKind.appendChild(createEl(doc, 'option', { text: 'テスト用サーバー (mock)', attrs: { value: 'mock' } }));
  inputServerKind.appendChild(createEl(doc, 'option', { text: 'その他 (custom)', attrs: { value: 'custom' } }));

  const urlErrorEl = createEl(doc, 'p', {
    id: 'editor-url-error',
    className: 'form-error editor-url-error',
    attrs: { role: 'alert' },
  });

  const formBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnSaveServer = createEl(doc, 'button', {
    id: 'editor-btn-add-server',
    className: 'btn btn-xs btn-primary',
    text: '新規追加',
    attrs: { type: 'submit' },
  });
  const btnEditSelected = createEl(doc, 'button', {
    id: 'editor-btn-edit-selected',
    className: 'btn btn-xs',
    text: '選択中を編集',
    attrs: { type: 'button' },
  });
  const btnCancelEdit = createEl(doc, 'button', {
    id: 'editor-btn-cancel-edit',
    className: 'btn btn-xs btn-subtle is-hidden',
    text: '取消',
    attrs: { type: 'button' },
  });
  const btnRemoveServer = createEl(doc, 'button', {
    id: 'editor-btn-remove-server',
    className: 'btn btn-xs editor-btn-danger-outline',
    text: '削除',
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
  serverForm.appendChild(
    createEl(doc, 'p', {
      className: 'hint-text',
      text: '認証情報やトークンは URL に含めず、ローカル mock または SSH ポート転送先を指定してください。',
    })
  );
  mgmtDetails.appendChild(serverForm);
  panelEl.appendChild(mgmtDetails);

  // Server status & capabilities readout
  const infoBox = createEl(doc, 'div', {
    id: 'editor-server-info',
    className: 'editor-info-box',
  });
  const kvGrid = createEl(doc, 'dl', { className: 'editor-kv-grid' });
  const infoUrl = createEl(doc, 'dd', { id: 'editor-info-url', className: 'editor-mono', text: '-' });
  const infoConn = createEl(doc, 'dd', { id: 'editor-info-conn', text: '未接続' });
  const infoHealth = createEl(doc, 'dd', { id: 'editor-info-health', text: '-' });
  const infoGpu = createEl(doc, 'dd', { id: 'editor-info-gpu', text: '-' });
  const infoRes = createEl(doc, 'dd', { id: 'editor-info-res', className: 'editor-mono', text: '-' });

  for (const [label, dd] of [
    ['送信先', infoUrl],
    ['接続状態', infoConn],
    ['サーバー状態', infoHealth],
    ['種別 / GPU', infoGpu],
    ['対応解像度', infoRes],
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
    text: 'このサーバーの preview モードではネガティブプロンプトが反映されません。',
  });
  infoBox.appendChild(negPromptNoteEl);
  panelEl.appendChild(infoBox);

  // --- Distinct Error & Cancellation Banners ---
  const connErrorBanner = createEl(doc, 'div', {
    id: 'editor-error-connection',
    className: 'editor-banner editor-banner-connection is-hidden',
    attrs: { 'data-error-kind': ERROR_KINDS.CONNECTION, role: 'alert' },
  });
  const connErrorHead = createEl(doc, 'div', { className: 'editor-banner-head' });
  connErrorHead.appendChild(createEl(doc, 'span', { className: 'editor-banner-tag', text: '接続エラー' }));
  const connErrorCode = createEl(doc, 'code', { id: 'editor-error-connection-code', className: 'editor-banner-code' });
  connErrorHead.appendChild(connErrorCode);
  const connErrorMsg = createEl(doc, 'p', { id: 'editor-error-connection-msg', className: 'editor-banner-msg' });
  const connErrorHint = createEl(doc, 'p', {
    className: 'hint-text',
    text: '通信が切れてもキャンバスの描画・消去・取り消しはそのまま続けられます。',
  });
  const btnRetryConnection = createEl(doc, 'button', {
    id: 'editor-btn-retry-connection',
    className: 'btn btn-xs',
    text: '再接続を試す',
    attrs: { type: 'button' },
  });
  connErrorBanner.appendChild(connErrorHead);
  connErrorBanner.appendChild(connErrorMsg);
  connErrorBanner.appendChild(connErrorHint);
  connErrorBanner.appendChild(btnRetryConnection);
  panelEl.appendChild(connErrorBanner);

  const genErrorBanner = createEl(doc, 'div', {
    id: 'editor-error-generation',
    className: 'editor-banner editor-banner-generation is-hidden',
    attrs: { 'data-error-kind': ERROR_KINDS.GENERATION, role: 'alert' },
  });
  const genErrorHead = createEl(doc, 'div', { className: 'editor-banner-head' });
  genErrorHead.appendChild(createEl(doc, 'span', { className: 'editor-banner-tag', text: '生成エラー' }));
  const genErrorCode = createEl(doc, 'code', { id: 'editor-error-generation-code', className: 'editor-banner-code' });
  genErrorHead.appendChild(genErrorCode);
  const genErrorMsg = createEl(doc, 'p', { id: 'editor-error-generation-msg', className: 'editor-banner-msg' });
  const genErrorReqId = createEl(doc, 'p', { id: 'editor-error-generation-reqid', className: 'editor-banner-meta editor-mono' });
  const genErrorHint = createEl(doc, 'p', {
    className: 'hint-text',
    text: 'キャンバスの描画と確定済みの結果は失われていません。',
  });
  const btnRetryGeneration = createEl(doc, 'button', {
    id: 'editor-btn-retry-generation',
    className: 'btn btn-xs btn-primary',
    text: '同じ絵で再試行',
    attrs: { type: 'button' },
  });
  genErrorBanner.appendChild(genErrorHead);
  genErrorBanner.appendChild(genErrorMsg);
  genErrorBanner.appendChild(genErrorReqId);
  genErrorBanner.appendChild(genErrorHint);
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
    createEl(doc, 'div', { className: 'editor-subhead', text: '自動更新の一時停止 / 実行中の停止' })
  );

  const controlsStack = createEl(doc, 'div', { className: 'editor-controls-stack' });
  const btnTogglePause = createEl(doc, 'button', {
    id: 'editor-btn-toggle-pause',
    className: 'btn btn-xs editor-btn-full',
    text: '自動プレビューを一時停止',
    attrs: { type: 'button' },
  });
  const pauseHint = createEl(doc, 'p', {
    id: 'editor-pause-hint',
    className: 'hint-text',
    text: '自動更新: 有効（一時停止中でも手動の1枚生成テストは使えます）',
  });
  const btnStopGeneration = createEl(doc, 'button', {
    id: 'editor-btn-stop-generation',
    className: 'btn btn-xs editor-btn-danger editor-btn-full',
    text: '実行中の生成を停止',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const activeJobsEl = createEl(doc, 'div', {
    id: 'editor-active-jobs',
    className: 'editor-active-jobs is-hidden',
  });
  controlsStack.appendChild(btnTogglePause);
  controlsStack.appendChild(pauseHint);
  controlsStack.appendChild(btnStopGeneration);
  controlsStack.appendChild(activeJobsEl);

  // --- Auto-Preview 5-second Scheduler & #16 Telemetry Section ---
  const autoPreviewBox = createEl(doc, 'div', {
    id: 'editor-autopreview-box',
    className: `editor-autopreview-box${autoPreview ? '' : ' is-hidden'}`,
  });
  const autoPreviewStatus = createEl(doc, 'div', {
    id: 'editor-autopreview-status',
    className: 'editor-autopreview-status editor-mono',
    text: '自動プレビュー: 5秒間隔 · 待機中',
  });
  const btnAutoTickNow = createEl(doc, 'button', {
    id: 'editor-btn-autopreview-tick',
    className: 'btn btn-xs editor-btn-full',
    text: '変更レイヤーを今すぐプレビュー更新',
    attrs: { type: 'button', disabled: 'disabled' },
  });

  const metricsDetails = createEl(doc, 'details', {
    id: 'editor-metrics-details',
    className: 'editor-details',
  });
  metricsDetails.appendChild(
    createEl(doc, 'summary', {
      className: 'editor-details-summary',
      text: 'プレビュー計測ログ（#16 引き継ぎ用）',
    })
  );
  const metricsSummaryEl = createEl(doc, 'div', {
    id: 'editor-metrics-summary',
    className: 'editor-metrics-summary editor-mono',
    text: '適用 0 / 破棄 0 / 停止 0 / 失敗 0',
  });
  const metricsLogEl = createEl(doc, 'pre', {
    id: 'editor-metrics-log',
    className: 'editor-metrics-log',
    text: '(まだ計測記録はありません)',
  });
  const metricsBtnRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnMetricsCopyMd = createEl(doc, 'button', {
    id: 'editor-btn-metrics-copy-md',
    className: 'btn btn-xs',
    text: 'MDコピー',
    attrs: { type: 'button' },
  });
  const btnMetricsCopyJson = createEl(doc, 'button', {
    id: 'editor-btn-metrics-copy-json',
    className: 'btn btn-xs',
    text: 'JSONコピー',
    attrs: { type: 'button' },
  });
  const btnMetricsReset = createEl(doc, 'button', {
    id: 'editor-btn-metrics-reset',
    className: 'btn btn-xs btn-subtle',
    text: 'リセット',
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

  autoPreviewBox.appendChild(autoPreviewStatus);
  autoPreviewBox.appendChild(btnAutoTickNow);
  autoPreviewBox.appendChild(metricsDetails);
  controlsStack.appendChild(autoPreviewBox);

  panelEl.appendChild(controlsStack);

  // --- Manual Finish Generation & Candidate Confirmation (Issue #13) ---
  const finishSection = createEl(doc, 'div', {
    id: 'editor-finish-section',
    className: `editor-controls-stack${manualFinish ? '' : ' is-hidden'}`,
  });
  finishSection.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: '手動仕上げ・確定（全体 / 投げ縄）' })
  );

  const scopeRow = createEl(doc, 'div', { className: 'editor-scope-row' });
  const btnScopeWhole = createEl(doc, 'button', {
    id: 'editor-btn-scope-whole',
    className: 'btn btn-xs is-active',
    text: 'キャンバス全体',
    attrs: { type: 'button', 'aria-pressed': 'true' },
  });
  const btnScopeLasso = createEl(doc, 'button', {
    id: 'editor-btn-scope-lasso',
    className: 'btn btn-xs',
    text: '投げ縄の内側',
    attrs: { type: 'button', 'aria-pressed': 'false' },
  });
  scopeRow.appendChild(btnScopeWhole);
  scopeRow.appendChild(btnScopeLasso);
  finishSection.appendChild(scopeRow);

  const lassoStatusEl = createEl(doc, 'div', {
    id: 'editor-lasso-status',
    className: 'hint-text editor-mono',
    text: '投げ縄: 未選択（左ツール「投げ縄」または L キーで範囲指定）',
  });
  finishSection.appendChild(lassoStatusEl);

  const btnRunFinish = createEl(doc, 'button', {
    id: 'editor-btn-run-finish',
    className: 'btn btn-primary editor-btn-full',
    text: '仕上げ生成を実行（手動）',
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
    text: '生成後に元絵が変更されたため、この候補は確定できません。再生成してください。',
  });
  const btnFinishCompare = createEl(doc, 'button', {
    id: 'editor-btn-finish-compare',
    className: 'btn btn-xs editor-btn-full',
    text: '元絵を表示して比較',
    attrs: { type: 'button' },
  });
  const finishActionRow = createEl(doc, 'div', { className: 'editor-btn-row' });
  const btnFinishConfirm = createEl(doc, 'button', {
    id: 'editor-btn-finish-confirm',
    className: 'btn btn-xs btn-primary editor-btn-grow',
    text: 'この結果を確定',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnFinishCancel = createEl(doc, 'button', {
    id: 'editor-btn-finish-cancel',
    className: 'btn btn-xs btn-subtle',
    text: '破棄',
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

  // --- Optional Reference Image Control (wired to PaletteStore.setReferenceImage for #11/#13) ---
  const refSection = createEl(doc, 'div', {
    id: 'editor-ref-section',
    className: `editor-controls-stack${paletteStore ? '' : ' is-hidden'}`,
  });
  refSection.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: '参考画像（任意・画風指定）' })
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
    text: '参考画像を選択',
    attrs: { type: 'button' },
  });
  const btnRefClear = createEl(doc, 'button', {
    id: 'editor-btn-ref-clear',
    className: 'btn btn-xs btn-subtle',
    text: '解除',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  refBtnRow.appendChild(btnRefSelect);
  refBtnRow.appendChild(btnRefClear);

  const refStatusEl = createEl(doc, 'div', {
    id: 'editor-ref-status',
    className: 'hint-text',
    text: '参考画像なし（文章のみで生成）',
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
  refWeightRow.appendChild(createEl(doc, 'span', { text: '適用強度' }));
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
    text: '接続中のサーバーでは参考画像が無効のため、文章のみで生成されます。',
  });

  refSection.appendChild(inputRefFile);
  refSection.appendChild(refBtnRow);
  refSection.appendChild(refStatusEl);
  refSection.appendChild(refThumbStage);
  refSection.appendChild(refWeightRow);
  refSection.appendChild(refUnsupportedNote);
  panelEl.appendChild(refSection);

  // --- Single-Sketch Test Send ("1枚生成テスト") ---
  panelEl.appendChild(
    createEl(doc, 'div', { className: 'editor-subhead', text: '1枚生成テスト（手動送信）' })
  );

  const testBlock = createEl(doc, 'div', { className: 'editor-controls-stack' });
  const modeSelect = createEl(doc, 'select', {
    id: 'editor-test-mode',
    className: 'editor-select',
    attrs: { 'aria-label': 'テスト送信モード' },
  });
  modeSelect.appendChild(createEl(doc, 'option', { text: 'preview（プレビュー）', attrs: { value: 'preview' } }));
  modeSelect.appendChild(createEl(doc, 'option', { text: 'finish（仕上げ）', attrs: { value: 'finish' } }));

  const inputTestPrompt = createEl(doc, 'input', {
    id: 'editor-input-test-prompt',
    className: 'editor-input',
    attrs: {
      type: 'text',
      placeholder: '全体プロンプト（任意・例: clean game prop illustration）',
      autocomplete: 'off',
    },
  });
  const inputTestNegative = createEl(doc, 'input', {
    id: 'editor-input-test-negative',
    className: 'editor-input',
    attrs: {
      type: 'text',
      placeholder: 'ネガティブプロンプト（任意・例: blurry, text）',
      autocomplete: 'off',
    },
  });
  const btnTestSend = createEl(doc, 'button', {
    id: 'editor-btn-test-send',
    className: 'btn btn-primary editor-btn-full',
    text: '1枚生成テスト（手動送信）',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  testBlock.appendChild(modeSelect);
  testBlock.appendChild(inputTestPrompt);
  testBlock.appendChild(inputTestNegative);
  testBlock.appendChild(btnTestSend);
  panelEl.appendChild(testBlock);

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
  overlayToggleRow.appendChild(createEl(doc, 'span', { text: 'キャンバスに重ね表示（元絵は上書きしません）' }));

  const opacityRow = createEl(doc, 'div', { className: 'editor-opacity-row' });
  opacityRow.appendChild(createEl(doc, 'span', { text: '重ね濃度' }));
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
    text: 'プレビューを閉じる',
    attrs: { type: 'button' },
  });

  previewCard.appendChild(previewStage);
  previewCard.appendChild(previewMeta);
  previewCard.appendChild(overlayToggleRow);
  previewCard.appendChild(opacityRow);
  previewCard.appendChild(btnClearPreview);
  panelEl.appendChild(previewCard);

  // --- Form edit mode state ---
  let editingServerId = null;
  let lastRenderedPreviewReqId = null;

  function setEditMode(server = null) {
    if (server) {
      editingServerId = server.id;
      inputServerName.value = server.name;
      inputServerUrl.value = server.url;
      inputServerKind.value = server.kindHint || 'custom';
      btnSaveServer.textContent = '更新を保存';
      btnCancelEdit.classList.remove('is-hidden');
      mgmtDetails.open = true;
    } else {
      editingServerId = null;
      inputServerName.value = '';
      inputServerUrl.value = '';
      inputServerKind.value = 'gpu';
      btnSaveServer.textContent = '新規追加';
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
        (err && err.userMessage) || (err && err.message) || 'URLの保存に失敗しました。';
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

  btnRefSelect.addEventListener('click', () => {
    inputRefFile.click();
  });

  inputRefFile.addEventListener('change', () => {
    const file = inputRefFile.files && inputRefFile.files[0];
    if (!file || !paletteStore) return;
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
        refStatusEl.textContent = '参考画像を読み込めませんでした。PNG/JPEG画像を選んでください。';
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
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
      lassoStatusEl.textContent = `投げ縄: 選択あり (${fState.lassoPixelCount} px)`;
    } else {
      lassoStatusEl.textContent = '投げ縄: 未選択（左ツール「投げ縄」または L キーで範囲指定）';
    }

    const needLassoMissing = !isWhole && !fState.hasLassoSelection;
    btnRunFinish.disabled = !fState.isGeneratable || fState.isGenerating || needLassoMissing;
    btnRunFinish.textContent = fState.isGenerating
      ? '仕上げ生成中...'
      : isWhole
        ? 'キャンバス全体を仕上げ生成'
        : '投げ縄の内側を仕上げ生成';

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
      const scopeLabel = cand.scope === FINISH_SCOPES.LASSO ? '投げ縄部分' : '全体';
      const totalMs =
        cand.timings && Number.isFinite(cand.timings.total_ms)
          ? `${cand.timings.total_ms.toFixed(1)} ms`
          : '-';
      finishMetaEl.textContent = [
        `${cand.layerId} · rev ${cand.baseEditRevision} · ${scopeLabel} · ${cand.width}×${cand.height}`,
        `req: ${cand.requestId} · 応答: ${totalMs}`,
      ].join('\n');

      finishStaleBanner.classList.toggle('is-hidden', !cand.stale);
      btnFinishCompare.disabled = Boolean(cand.stale);
      btnFinishCompare.textContent =
        fState.compareMode === COMPARE_MODES.ORIGINAL ? '候補を表示する' : '元絵を表示して比較';
      btnFinishConfirm.disabled = !fState.canConfirm;
    } else {
      lastRenderedFinishReqId = null;
      finishCandidateCard.classList.add('is-hidden');
    }
  }

  function renderReferenceState() {
    if (!paletteStore) return;
    const ref = paletteStore.referenceImage;
    const caps = manager.capabilities;
    const serverRefUnsupported = Boolean(
      caps && caps.reference_image && caps.reference_image.supported === false
    );
    refUnsupportedNote.classList.toggle('is-hidden', !(ref && serverRefUnsupported));

    if (ref && ref.image_png_base64) {
      btnRefClear.disabled = false;
      refThumbStage.classList.remove('is-hidden');
      refWeightRow.classList.remove('is-hidden');
      const w = Number.isFinite(ref.weight) ? ref.weight : 0.6;
      inputRefWeight.value = String(Math.round(w * 100));
      refWeightLabel.textContent = w.toFixed(2);
      refStatusEl.textContent = `設定済み (${ref.mode || 'style'} · 強度 ${w.toFixed(2)})`;

      const sig = `${ref.image_png_base64.length}:${ref.image_png_base64.slice(0, 24)}`;
      if (lastRenderedRefSig !== sig) {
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
      refStatusEl.textContent = '参考画像なし（文章のみで生成）';
    }
  }

  let metricsFeedbackTimer = null;
  async function copyMetricsText(text, label) {
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        metricsFeedbackEl.textContent = `${label}をコピーしました。`;
      } else {
        metricsFeedbackEl.textContent = 'クリップボードAPIが利用できません（app.autoPreview.getMetricsSnapshot() で取得できます）。';
      }
    } catch {
      metricsFeedbackEl.textContent = 'コピーに失敗しました（app.autoPreview.getMetricsSnapshot() で取得できます）。';
    }
    if (metricsFeedbackTimer) clearTimeout(metricsFeedbackTimer);
    metricsFeedbackTimer = setTimeout(() => {
      metricsFeedbackEl.textContent = '';
    }, 3000);
  }

  btnAutoTickNow.addEventListener('click', () => {
    if (autoPreview) {
      autoPreview.tick({ reason: 'manual_trigger' });
    }
  });

  btnMetricsCopyMd.addEventListener('click', () => {
    if (autoPreview) {
      copyMetricsText(autoPreview.formatMetricsMarkdown(), '計測Markdown表');
    }
  });

  btnMetricsCopyJson.addEventListener('click', () => {
    if (autoPreview) {
      copyMetricsText(JSON.stringify(autoPreview.getMetricsSnapshot(), null, 2), '計測JSON');
    }
  });

  btnMetricsReset.addEventListener('click', () => {
    if (autoPreview) {
      autoPreview.resetMetrics();
    }
  });

  function renderAutoPreviewState(apState) {
    if (!autoPreview || !apState) return;
    const sec = Math.round(apState.intervalMs / 100) / 10;
    const modeLabel = apState.paused
      ? '一時停止中'
      : !apState.generatable
        ? '未接続（待機）'
        : apState.running
          ? `稼働中 (${sec}秒間隔)`
          : 'タイマー停止';
    const c = apState.counters;
    autoPreviewStatus.textContent =
      `自動更新: ${modeLabel} · 実行中 ${apState.inFlightCount}件 · 適用 ${c.applied} / 破棄 ${c.discarded_stale}`;

    btnAutoTickNow.disabled = !apState.generatable || apState.paused;

    const fmtMs = (v) => (Number.isFinite(v) ? `${v.toFixed(1)}ms` : '-');
    const s2d = apState.summary.send_to_display_ms;
    const e2d = apState.summary.edit_to_display_ms;
    metricsSummaryEl.textContent = [
      `適用 ${c.applied} / 旧応答破棄 ${c.discarded_stale} / 停止 ${c.cancelled} / 失敗 ${c.failed} / 間引き ${c.coalesced_ticks}`,
      `送信→表示 中央値: ${fmtMs(s2d.median)} (p95 ${fmtMs(s2d.p95)})`,
      `編集→表示 中央値: ${fmtMs(e2d.median)} (5秒待機含む)`,
    ].join('\n');

    if (apState.recentRecords.length === 0) {
      metricsLogEl.textContent = '(まだ計測記録はありません)';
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
              ? `${r.server_is_test ? 'テスト処理' : 'gpu'}=${r.server_timings.gpu_ms.toFixed(0)}ms`
              : '';
          return `[${tag}] ${r.layer_id} rev${r.edit_revision} sv${r.settings_version} ${s2dStr} ${e2dStr} ${gpuStr} (${r.request_id})`.replace(/\s+/g, ' ');
        })
        .join('\n');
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
      ? `${badge.text} · 接続先: ${state.selectedServer.url} (epoch #${state.connectionEpoch}) — クリックで AI 生成タブを開く`
      : `${badge.text} · 接続先未選択 — クリックで AI 生成タブを開く`;
    setTooltipAttrs(statusPill, {
      title: 'GPU サーバー接続状態',
      desc: statusDesc,
      placement: 'bottom',
    });

    const isPaused = Boolean(state.autoPreviewPaused);
    pauseSrLabel.textContent = isPaused ? '自動更新: 停止中' : '自動更新: ON';
    pauseIconWrap.innerHTML = '';
    pauseIconWrap.appendChild(isPaused ? iconPlaySvg : iconPauseSvg);
    btnTopbarPause.classList.toggle('is-paused', isPaused);
    btnTopbarPause.setAttribute('aria-pressed', String(isPaused));
    setTooltipAttrs(btnTopbarPause, {
      title: isPaused ? '自動プレビュー: 停止中（クリックで再開）' : '自動プレビュー: ON（クリックで一時停止）',
      desc: isPaused
        ? '5秒自動プレビューは一時停止中です（手動生成には影響しません）'
        : '5秒自動プレビューが有効です（一時停止しても手動生成は使えます）',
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
        serverSelect.appendChild(createEl(doc, 'option', { text: '（接続先なし）', attrs: { value: '' } }));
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
    infoUrl.textContent = state.selectedServer ? state.selectedServer.url : '未選択';
    if (state.connectionState === CONNECTION_STATES.DISCONNECTED) {
      infoConn.textContent = '未接続（オフライン編集可）';
    } else if (state.connectionState === CONNECTION_STATES.CONNECTING) {
      infoConn.textContent = '接続確認中...';
    } else if (state.connectionState === CONNECTION_STATES.CONNECTED) {
      infoConn.textContent = isTestServer(state.health)
        ? 'テスト用サーバーに接続しています。AIで生成するには、GPUサーバーに接続してください。'
        : '接続済み';
    } else {
      infoConn.textContent = '接続エラー';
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
      infoRes.textContent = `${r.min_width}×${r.min_height} 〜 ${r.max_width}×${r.max_height}`;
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
        createCapChip(doc, 'ネガティブ(preview)', Boolean(prevMode.supports_negative_prompt))
      );
      capChipsEl.appendChild(createCapChip(doc, '参考画像', Boolean(refCap.supported)));
      capChipsEl.appendChild(createCapChip(doc, '投げ縄マスク', Boolean(finMode.supports_region_mask)));
      capChipsEl.appendChild(createCapChip(doc, '素材マスク', Boolean(finMode.supports_material_masks)));
      capChipsEl.appendChild(createCapChip(doc, '途中停止', Boolean(feat.cancellation)));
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
        cancelNoticeMsg.textContent = `停止要求時にすでに完了していました (${cancel.requestId})。`;
      } else if (cancel.networkError) {
        cancelNoticeMsg.textContent = `ローカル停止しました（サーバー停止通知は未達: ${cancel.requestId}）。`;
      } else {
        cancelNoticeMsg.textContent = `生成を停止しました (${cancel.requestId} · 停止前: ${describePreviousStateJa(cancel.previousState)})。`;
      }
    }

    // 5. Auto-preview pause vs active job stop
    btnTogglePause.textContent = state.autoPreviewPaused
      ? '自動プレビューを再開'
      : '自動プレビューを一時停止';
    btnTogglePause.classList.toggle('is-paused', state.autoPreviewPaused);
    pauseHint.textContent = state.autoPreviewPaused
      ? '自動更新: 一時停止中（手動の1枚生成テストは引き続き実行できます）'
      : '自動更新: 有効（一時停止中でも手動の1枚生成テストは実行できます）';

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
          text: '停止',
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
      ? '1枚生成テストを追加送信（手動）'
      : '1枚生成テスト（手動送信）';

    // 7. Non-destructive preview card
    const preview = state.lastPreview;
    if (preview && preview.previewCanvas) {
      previewCard.classList.remove('is-hidden');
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
          ? `${preview.testServer ? 'テスト処理' : 'gpu'} ${preview.timings.gpu_ms.toFixed(1)} ms`
          : '';
      previewMeta.textContent = [
        ...(preview.testServer ? ['テスト結果（AI生成なし）'] : []),
        `${preview.layerId} · rev ${preview.editRevision} · ${preview.mode} · ${preview.width}×${preview.height}`,
        `req: ${preview.requestId}`,
        `応答: ${totalMs}${gpuMs ? ` (${gpuMs})` : ''}`,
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
    if (autoPreview) {
      renderAutoPreviewState(autoPreview.getState());
    }
    if (manualFinish) {
      renderFinishState(manualFinish.getState());
    }
    if (paletteStore) {
      renderReferenceState();
    }
  });
  const unsubAutoPreview = autoPreview ? autoPreview.subscribe(renderAutoPreviewState) : null;
  const unsubFinish = manualFinish ? manualFinish.subscribe(renderFinishState) : null;
  const unsubLasso =
    lassoTool && manualFinish
      ? lassoTool.subscribe(() => renderFinishState(manualFinish.getState()))
      : null;
  const unsubPaletteRef = paletteStore ? paletteStore.subscribe(() => renderReferenceState()) : null;

  renderState(manager.getState());
  if (autoPreview) {
    renderAutoPreviewState(autoPreview.getState());
  }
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
  }

  return {
    topbarEl,
    panelEl,
    destroy() {
      if (metricsFeedbackTimer) clearTimeout(metricsFeedbackTimer);
      unsub();
      if (unsubAutoPreview) unsubAutoPreview();
      if (unsubFinish) unsubFinish();
      if (unsubLasso) unsubLasso();
      if (unsubPaletteRef) unsubPaletteRef();
      for (const fn of unmountFns) {
        fn();
      }
    },
  };
}
