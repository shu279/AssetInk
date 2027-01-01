/**
 * Per-Layer Transparent PNG Export UI Panel (Issue #15), mounted cleanly into
 * `#storage-export-slot` via `storagePanel.registerExportPanel(...)`.
 */

import { FINISH_SCOPES, COMPARE_MODES } from '../editor/manualFinishController.js';
import {
  DEFAULT_EXPORT_PREFIX,
  DEFAULT_STAGGER_DELAY_MS,
  exportLayerDirect,
  exportAllLayersDirect,
  RegenerateExportController,
} from './pngExport.js';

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

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '-';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Mount the Issue #15 PNG Export section inside the Issue #14 Storage Panel's export slot.
 */
export function mountExportPanel({
  app,
  storagePanel = null,
  root = document,
  downloadImpl = null,
  staggerDelayMs = DEFAULT_STAGGER_DELAY_MS,
  revokeDelayMs = undefined,
} = {}) {
  const doc = (root && (root.ownerDocument || root)) || document;

  const controller = new RegenerateExportController({
    app,
    downloadImpl,
    doc,
    revokeDelayMs,
  });

  const sectionEl = createEl(doc, 'div', {
    id: 'export-panel',
    className: 'storage-export-section',
    attrs: { 'aria-label': '透過 PNG 書き出し' },
  });

  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(
    createEl(doc, 'h3', { className: 'panel-title', text: '透過 PNG 書き出し' })
  );
  headerRow.appendChild(
    createEl(doc, 'span', {
      id: 'export-format-badge',
      className: 'badge badge-muted',
      text: '8-bit RGBA',
      attrs: { title: '元キャンバスと同一寸法の透過 PNG（レイヤー別）' },
    })
  );
  sectionEl.appendChild(headerRow);

  // Target layer selector (defaults to active layer, allows picking any specific layer)
  const layerField = createEl(doc, 'div', { className: 'storage-field-block' });
  layerField.appendChild(
    createEl(doc, 'label', {
      className: 'storage-label',
      text: '対象レイヤー',
      attrs: { for: 'export-layer-select' },
    })
  );
  const layerSelect = createEl(doc, 'select', {
    id: 'export-layer-select',
    className: 'storage-select',
  });
  layerField.appendChild(layerSelect);
  sectionEl.appendChild(layerField);

  // Mode 1: Direct export ("そのまま書き出す") — works 100% offline
  const directBlock = createEl(doc, 'div', { className: 'storage-export-group' });
  directBlock.appendChild(
    createEl(doc, 'div', {
      className: 'storage-subhead',
      text: 'そのまま書き出す（再生成なし・オフライン対応）',
    })
  );

  const btnDirectLayer = createEl(doc, 'button', {
    id: 'export-btn-direct-layer',
    className: 'btn btn-primary storage-btn-full',
    text: 'このレイヤーをそのまま書き出す (.png)',
    attrs: {
      type: 'button',
      title: '現在の描画と確定済み結果のみを元の寸法の透過 PNG で保存します（生成 API は呼びません）',
    },
  });

  const btnDirectAll = createEl(doc, 'button', {
    id: 'export-btn-direct-all',
    className: 'btn storage-btn-full',
    text: '全レイヤーを個別に書き出す',
    attrs: {
      type: 'button',
      title: 'すべてのレイヤーを 1 枚ずつ透過 PNG として保存します（生成 API は呼びません）',
    },
  });

  directBlock.appendChild(btnDirectLayer);
  directBlock.appendChild(btnDirectAll);
  directBlock.appendChild(
    createEl(doc, 'p', {
      className: 'hint-text',
      text: '他レイヤー、選択枠、仮プレビュー、背景模様は含まれません。',
    })
  );
  sectionEl.appendChild(directBlock);

  // Mode 2: Regenerate and export ("再生成して書き出す")
  const regenBlock = createEl(doc, 'div', { className: 'storage-export-group' });
  regenBlock.appendChild(
    createEl(doc, 'div', {
      className: 'storage-subhead',
      text: '再生成して書き出す（最高品質仕上げ → 確認後に保存）',
    })
  );

  const scopeRow = createEl(doc, 'div', { className: 'storage-scope-row' });
  const btnScopeWhole = createEl(doc, 'button', {
    id: 'export-scope-whole',
    className: 'btn btn-xs is-active',
    text: 'キャンバス全体',
    attrs: { type: 'button', 'aria-pressed': 'true' },
  });
  const btnScopeLasso = createEl(doc, 'button', {
    id: 'export-scope-lasso',
    className: 'btn btn-xs',
    text: '投げ縄の内側',
    attrs: { type: 'button', 'aria-pressed': 'false' },
  });
  scopeRow.appendChild(btnScopeWhole);
  scopeRow.appendChild(btnScopeLasso);
  regenBlock.appendChild(scopeRow);

  const btnRegenStart = createEl(doc, 'button', {
    id: 'export-btn-regenerate-start',
    className: 'btn storage-btn-full',
    text: '再生成して書き出す（仕上げ候補を確認）',
    attrs: {
      type: 'button',
      disabled: 'disabled',
      title: '仕上げ生成を実行し、結果を確認・確定した後に透過 PNG を書き出します',
    },
  });
  const regenHint = createEl(doc, 'p', {
    id: 'export-regen-hint',
    className: 'hint-text',
    text: 'サーバー未接続のため利用できません。「そのまま書き出す」はオフラインで使えます。',
  });
  regenBlock.appendChild(btnRegenStart);
  regenBlock.appendChild(regenHint);

  // Pending candidate review & confirm-to-export card
  const pendingCard = createEl(doc, 'div', {
    id: 'export-pending-card',
    className: 'storage-pending-card is-hidden',
  });
  const pendingMeta = createEl(doc, 'div', {
    id: 'export-pending-meta',
    className: 'storage-pending-meta',
  });
  const pendingStaleNote = createEl(doc, 'p', {
    id: 'export-pending-stale',
    className: 'storage-inline-warn is-hidden',
    text: '生成後に元絵が変更されたため、この候補は確定・書き出しできません。再生成してください。',
  });
  const btnPendingCompare = createEl(doc, 'button', {
    id: 'export-btn-pending-compare',
    className: 'btn btn-xs storage-btn-full',
    text: '元絵を表示して比較',
    attrs: { type: 'button' },
  });
  const pendingActionRow = createEl(doc, 'div', { className: 'storage-btn-row' });
  const btnPendingConfirm = createEl(doc, 'button', {
    id: 'export-btn-pending-confirm',
    className: 'btn btn-xs btn-primary storage-btn-grow',
    text: '確定して PNG を書き出す',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnPendingCancel = createEl(doc, 'button', {
    id: 'export-btn-pending-cancel',
    className: 'btn btn-xs btn-subtle',
    text: 'キャンセル',
    attrs: { type: 'button' },
  });
  pendingActionRow.appendChild(btnPendingConfirm);
  pendingActionRow.appendChild(btnPendingCancel);

  pendingCard.appendChild(pendingMeta);
  pendingCard.appendChild(pendingStaleNote);
  pendingCard.appendChild(btnPendingCompare);
  pendingCard.appendChild(pendingActionRow);
  regenBlock.appendChild(pendingCard);
  sectionEl.appendChild(regenBlock);

  // Status & Error banners
  const statusEl = createEl(doc, 'div', {
    id: 'export-status',
    className: 'storage-banner storage-banner-info is-hidden',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  sectionEl.appendChild(statusEl);

  const errorBanner = createEl(doc, 'div', {
    id: 'export-error',
    className: 'storage-banner storage-banner-error is-hidden',
    attrs: { role: 'alert', 'aria-live': 'assertive' },
  });
  const errorHead = createEl(doc, 'div', { className: 'storage-banner-head' });
  errorHead.appendChild(
    createEl(doc, 'span', { className: 'storage-banner-tag', text: '書き出しエラー' })
  );
  const errorCodeEl = createEl(doc, 'code', {
    id: 'export-error-code',
    className: 'storage-banner-code',
  });
  errorHead.appendChild(errorCodeEl);
  const errorMsgEl = createEl(doc, 'p', {
    id: 'export-error-message',
    className: 'storage-banner-msg',
  });
  const errorPreserveHint = createEl(doc, 'p', {
    className: 'hint-text',
    text: '元の描画と既存ファイルは変更されていません。',
  });
  errorBanner.appendChild(errorHead);
  errorBanner.appendChild(errorMsgEl);
  errorBanner.appendChild(errorPreserveHint);
  sectionEl.appendChild(errorBanner);

  let selectedLayerId = null;
  let directBusy = false;
  let lastRenderedFeedbackKey = '';

  function getPrefix() {
    if (storagePanel && storagePanel.inputProjectName && storagePanel.inputProjectName.value.trim()) {
      return storagePanel.inputProjectName.value.trim();
    }
    return DEFAULT_EXPORT_PREFIX;
  }

  // An anchor click only requests a download. Chrome may silently block later
  // files in a batch. Keep the exact encoded PNGs available for manual saving.
  const saveUrls = [];
  function clearSaveLinks() {
    for (const url of saveUrls) URL.revokeObjectURL(url);
    saveUrls.length = 0;
    statusEl.textContent = '';
  }

  function showStatus(msg, items = []) {
    clearSaveLinks();
    errorBanner.classList.add('is-hidden');
    if (!msg) {
      statusEl.classList.add('is-hidden');
      return;
    }
    statusEl.textContent = msg;
    if (items.length && typeof URL.createObjectURL === 'function') {
      statusEl.appendChild(createEl(doc, 'span', {
        text: 'ダウンロード履歴を確認してください。足りないファイルは下のリンクを右クリックし、「リンク先を別名で保存」を選んでください。',
      }));
      for (const item of items) {
        const link = createEl(doc, 'a', { className: 'export-save-link', text: item.filename });
        link.download = item.filename;
        link.href = URL.createObjectURL(item.blob);
        saveUrls.push(link.href);
        statusEl.appendChild(link);
      }
    }
    statusEl.classList.remove('is-hidden');
  }

  function showError(code, msg) {
    clearSaveLinks();
    statusEl.classList.add('is-hidden');
    errorCodeEl.textContent = code || 'EXPORT_ERROR';
    errorMsgEl.textContent = msg || '透過 PNG の書き出しに失敗しました。';
    errorBanner.classList.remove('is-hidden');
  }

  function getTargetLayerId() {
    if (selectedLayerId && app.layerStore.getLayer(selectedLayerId)) {
      return selectedLayerId;
    }
    return app.layerStore.activeLayerId;
  }

  function syncLayerSelect() {
    const layers = app.layerStore.getLayers();
    const activeId = app.layerStore.activeLayerId;
    if (!selectedLayerId || !app.layerStore.getLayer(selectedLayerId)) {
      selectedLayerId = activeId;
    }
    const sig = `${activeId}|` + layers.map((l) => `${l.id}:${l.name}:${l.visible}`).join('\n');
    if (layerSelect.dataset.sig !== sig) {
      layerSelect.innerHTML = '';
      // Display top-most layer first (matching layersPanel ordering)
      const topDown = layers.slice().reverse();
      for (const l of topDown) {
        const suffix = l.id === activeId ? '（選択中）' : '';
        const hidden = l.visible ? '' : ' [非表示]';
        layerSelect.appendChild(
          createEl(doc, 'option', {
            text: `${l.name} (${l.id})${suffix}${hidden}`,
            attrs: { value: l.id },
          })
        );
      }
      layerSelect.dataset.sig = sig;
    }
    if (selectedLayerId && layerSelect.value !== selectedLayerId) {
      layerSelect.value = selectedLayerId;
    }
    btnDirectAll.textContent = `全レイヤーを個別に書き出す (${layers.length} 枚)`;
  }

  function renderControllerState(st) {
    syncLayerSelect();

    const isWhole = st.scope === FINISH_SCOPES.WHOLE;
    btnScopeWhole.classList.toggle('is-active', isWhole);
    btnScopeWhole.setAttribute('aria-pressed', String(isWhole));
    btnScopeLasso.classList.toggle('is-active', !isWhole);
    btnScopeLasso.setAttribute('aria-pressed', String(!isWhole));

    const missingLasso = !isWhole && !st.hasLassoSelection;
    btnDirectLayer.disabled = directBusy;
    btnDirectAll.disabled = directBusy;
    btnRegenStart.disabled = directBusy || !st.isGeneratable || st.isGenerating || missingLasso;
    btnRegenStart.textContent = st.isGenerating
      ? '仕上げ候補を生成中...'
      : '再生成して書き出す（仕上げ候補を確認）';

    if (!st.isGeneratable) {
      regenHint.textContent =
        'サーバー未接続のため利用できません。「そのまま書き出す」はオフラインで使えます。';
    } else if (missingLasso) {
      regenHint.textContent = '投げ縄で範囲を囲んでから「投げ縄の内側」で実行してください。';
    } else {
      regenHint.textContent =
        '仕上げ候補を確認して確定した後に透過 PNG を保存します（キャンセル時は元絵とファイル不変）。';
    }

    if (st.pending) {
      pendingCard.classList.remove('is-hidden');
      const scopeLabel = st.pending.scope === FINISH_SCOPES.LASSO ? '投げ縄部分' : '全体';
      pendingMeta.textContent = `確認待ち: ${st.pending.layerName} (${st.pending.layerId}) · ${scopeLabel} · ${st.pending.width}×${st.pending.height}`;
      pendingStaleNote.classList.toggle('is-hidden', !st.pending.stale);
      btnPendingCompare.disabled = Boolean(st.pending.stale);
      btnPendingCompare.textContent =
        st.compareMode === COMPARE_MODES.ORIGINAL ? '候補を表示する' : '元絵を表示して比較';
      btnPendingConfirm.disabled = !st.canConfirm;
    } else {
      pendingCard.classList.add('is-hidden');
    }

    const feedbackKey = st.lastError
      ? `err:${st.lastError.code}:${st.lastError.message}`
      : st.lastStatusMessage
        ? `ok:${st.lastStatusMessage}`
        : '';
    if (feedbackKey && feedbackKey !== lastRenderedFeedbackKey) {
      lastRenderedFeedbackKey = feedbackKey;
      if (st.lastError) {
        showError(st.lastError.code, st.lastError.message);
      } else {
        showStatus(st.lastStatusMessage, st.lastExported ? [st.lastExported] : []);
      }
    }
  }

  async function runDirectLayerExport(overrides = {}) {
    if (directBusy) return { ok: false, code: 'BUSY' };
    directBusy = true;
    controller.clearFeedback();
    lastRenderedFeedbackKey = '';
    btnDirectLayer.disabled = true;
    btnDirectAll.disabled = true;
    try {
      const res = await exportLayerDirect(app, {
        layerId: overrides.layerId || getTargetLayerId(),
        prefix: overrides.prefix !== undefined ? overrides.prefix : getPrefix(),
        downloadImpl: overrides.downloadImpl || downloadImpl,
        doc,
        revokeDelayMs,
      });
      showStatus(
        `透過 PNG を作成しました（${res.width}×${res.height} · ${formatBytes(res.byteLength)} · 再生成なし）`,
        [res]
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : '透過 PNG の書き出しに失敗しました。';
      showError('EXPORT_FAILED', msg);
      return { ok: false, code: 'EXPORT_FAILED', message: msg };
    } finally {
      directBusy = false;
      renderControllerState(controller.getState());
    }
  }

  async function runDirectAllExport(overrides = {}) {
    if (directBusy) return { ok: false, code: 'BUSY' };
    directBusy = true;
    controller.clearFeedback();
    lastRenderedFeedbackKey = '';
    btnDirectLayer.disabled = true;
    btnDirectAll.disabled = true;
    try {
      const res = await exportAllLayersDirect(app, {
        prefix: overrides.prefix !== undefined ? overrides.prefix : getPrefix(),
        visibleOnly: Boolean(overrides.visibleOnly),
        staggerDelayMs:
          overrides.staggerDelayMs !== undefined ? overrides.staggerDelayMs : staggerDelayMs,
        downloadImpl: overrides.downloadImpl || downloadImpl,
        doc,
        revokeDelayMs,
      });
      if (!res.ok) {
        showError(res.code, res.message);
        return res;
      }
      showStatus(
        `${res.count} 枚の透過 PNG を作成しました（${app.layerStore.width}×${app.layerStore.height} · 再生成なし）`,
        res.items
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : '全レイヤーの書き出しに失敗しました。';
      showError('EXPORT_ALL_FAILED', msg);
      return { ok: false, code: 'EXPORT_ALL_FAILED', message: msg };
    } finally {
      directBusy = false;
      renderControllerState(controller.getState());
    }
  }

  // Event bindings
  const onLayerSelectChange = () => {
    selectedLayerId = layerSelect.value || app.layerStore.activeLayerId;
  };
  const onDirectLayerClick = () => {
    runDirectLayerExport();
  };
  const onDirectAllClick = () => {
    runDirectAllExport();
  };
  const onScopeWholeClick = () => {
    controller.setScope(FINISH_SCOPES.WHOLE);
  };
  const onScopeLassoClick = () => {
    controller.setScope(FINISH_SCOPES.LASSO);
  };
  const onRegenStartClick = () => {
    controller.startRegenerateAndExport({
      layerId: getTargetLayerId(),
      prefix: getPrefix(),
    });
  };
  const onPendingCompareClick = () => {
    if (app.manualFinish) {
      app.manualFinish.toggleCompareOriginal();
    }
  };
  const onPendingConfirmClick = () => {
    controller.confirmAndExport();
  };
  const onPendingCancelClick = () => {
    controller.cancelPending();
  };

  layerSelect.addEventListener('change', onLayerSelectChange);
  btnDirectLayer.addEventListener('click', onDirectLayerClick);
  btnDirectAll.addEventListener('click', onDirectAllClick);
  btnScopeWhole.addEventListener('click', onScopeWholeClick);
  btnScopeLasso.addEventListener('click', onScopeLassoClick);
  btnRegenStart.addEventListener('click', onRegenStartClick);
  btnPendingCompare.addEventListener('click', onPendingCompareClick);
  btnPendingConfirm.addEventListener('click', onPendingConfirmClick);
  btnPendingCancel.addEventListener('click', onPendingCancelClick);

  const unsubs = [];
  unsubs.push(controller.subscribe(renderControllerState));
  if (app.layerStore && typeof app.layerStore.subscribe === 'function') {
    unsubs.push(
      app.layerStore.subscribe((ev) => {
        const reset = ev?.type === 'document:reset' || ev?.detail?.action === 'restore_project';
        if (reset) {
          controller.clearFeedback();
          lastRenderedFeedbackKey = '';
          showStatus('');
        }
        if (reset || ev?.type === 'layer:active') {
          selectedLayerId = app.layerStore.activeLayerId;
        }
        syncLayerSelect();
      })
    );
  }
  if (app.lassoTool && typeof app.lassoTool.subscribe === 'function') {
    unsubs.push(
      app.lassoTool.subscribe(() => {
        renderControllerState(controller.getState());
      })
    );
  }

  renderControllerState(controller.getState());

  let unmount = null;
  if (storagePanel && typeof storagePanel.registerExportPanel === 'function') {
    unmount = storagePanel.registerExportPanel(sectionEl);
  }

  return {
    element: sectionEl,
    controller,
    layerSelect,
    btnDirectLayer,
    btnDirectAll,
    btnScopeWhole,
    btnScopeLasso,
    btnRegenStart,
    pendingCard,
    pendingMeta,
    pendingStaleNote,
    btnPendingCompare,
    btnPendingConfirm,
    btnPendingCancel,
    statusEl,
    errorBanner,
    errorMsgEl,
    runDirectLayerExport,
    runDirectAllExport,
    destroy() {
      clearSaveLinks();
      layerSelect.removeEventListener('change', onLayerSelectChange);
      btnDirectLayer.removeEventListener('click', onDirectLayerClick);
      btnDirectAll.removeEventListener('click', onDirectAllClick);
      btnScopeWhole.removeEventListener('click', onScopeWholeClick);
      btnScopeLasso.removeEventListener('click', onScopeLassoClick);
      btnRegenStart.removeEventListener('click', onRegenStartClick);
      btnPendingCompare.removeEventListener('click', onPendingCompareClick);
      btnPendingConfirm.removeEventListener('click', onPendingConfirmClick);
      btnPendingCancel.removeEventListener('click', onPendingCancelClick);
      for (const u of unsubs) u();
      controller.destroy();
      if (unmount) unmount();
    },
  };
}
