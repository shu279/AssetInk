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
    attrs: { 'aria-label': 'Transparent PNG Export' },
  });

  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(
    createEl(doc, 'h3', { className: 'panel-title', text: 'Transparent PNG Export' })
  );
  headerRow.appendChild(
    createEl(doc, 'span', {
      id: 'export-format-badge',
      className: 'badge badge-muted',
      text: '8-bit RGBA',
      attrs: {
        'data-tooltip-title': '8-bit RGBA Transparent PNG',
        'data-tooltip-desc': 'Exports exact original canvas dimensions per layer',
        'data-tooltip-placement': 'left',
      },
    })
  );
  sectionEl.appendChild(headerRow);

  // Target layer selector (defaults to active layer, allows picking any specific layer)
  const layerField = createEl(doc, 'div', { className: 'storage-field-block' });
  layerField.appendChild(
    createEl(doc, 'label', {
      className: 'storage-label',
      text: 'Target Layer',
      attrs: { for: 'export-layer-select' },
    })
  );
  const layerSelect = createEl(doc, 'select', {
    id: 'export-layer-select',
    className: 'storage-select',
  });
  layerField.appendChild(layerSelect);
  sectionEl.appendChild(layerField);

  // Mode 1: Direct export — works 100% offline
  const directBlock = createEl(doc, 'div', { className: 'storage-export-group' });
  directBlock.appendChild(
    createEl(doc, 'div', {
      className: 'storage-subhead',
      text: 'Direct Export',
    })
  );

  const btnDirectLayer = createEl(doc, 'button', {
    id: 'export-btn-direct-layer',
    className: 'btn btn-primary storage-btn-full',
    text: 'Export Selected Layer (.png)',
    attrs: {
      type: 'button',
      'data-tooltip-title': 'Export Selected Layer',
      'data-tooltip-desc': 'Download hand-drawn and committed pixels at original canvas size without calling the API',
      'data-tooltip-placement': 'left',
    },
  });

  const btnDirectAll = createEl(doc, 'button', {
    id: 'export-btn-direct-all',
    className: 'btn storage-btn-full',
    text: 'Export All Layers Individually',
    attrs: {
      type: 'button',
      'data-tooltip-title': 'Export All Layers',
      'data-tooltip-desc': 'Download every layer as its own transparent PNG without calling the API',
      'data-tooltip-placement': 'left',
    },
  });

  directBlock.appendChild(btnDirectLayer);
  directBlock.appendChild(btnDirectAll);
  sectionEl.appendChild(directBlock);

  // Mode 2: Regenerate and export
  const regenBlock = createEl(doc, 'div', { className: 'storage-export-group' });
  regenBlock.appendChild(
    createEl(doc, 'div', {
      className: 'storage-subhead',
      text: 'Regenerate & Export',
    })
  );

  const scopeRow = createEl(doc, 'div', { className: 'storage-scope-row' });
  const btnScopeWhole = createEl(doc, 'button', {
    id: 'export-scope-whole',
    className: 'btn btn-xs is-active',
    text: 'Whole Canvas',
    attrs: { type: 'button', 'aria-pressed': 'true' },
  });
  const btnScopeLasso = createEl(doc, 'button', {
    id: 'export-scope-lasso',
    className: 'btn btn-xs',
    text: 'Inside Lasso',
    attrs: { type: 'button', 'aria-pressed': 'false' },
  });
  scopeRow.appendChild(btnScopeWhole);
  scopeRow.appendChild(btnScopeLasso);
  regenBlock.appendChild(scopeRow);

  const btnRegenStart = createEl(doc, 'button', {
    id: 'export-btn-regenerate-start',
    className: 'btn storage-btn-full',
    text: 'Regenerate & Export',
    attrs: {
      type: 'button',
      disabled: 'disabled',
      'data-tooltip-title': 'Regenerate & Export',
      'data-tooltip-desc': 'Run finish generation, review and confirm the result, then export transparent PNG',
      'data-tooltip-placement': 'left',
    },
  });
  const regenHint = createEl(doc, 'p', {
    id: 'export-regen-hint',
    className: 'hint-text is-hidden',
    text: '',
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
    text: 'Artwork changed — regenerate to export.',
  });
  const btnPendingCompare = createEl(doc, 'button', {
    id: 'export-btn-pending-compare',
    className: 'btn btn-xs storage-btn-full',
    text: 'Compare Original',
    attrs: { type: 'button' },
  });
  const pendingActionRow = createEl(doc, 'div', { className: 'storage-btn-row' });
  const btnPendingConfirm = createEl(doc, 'button', {
    id: 'export-btn-pending-confirm',
    className: 'btn btn-xs btn-primary storage-btn-grow',
    text: 'Confirm & Export PNG',
    attrs: { type: 'button', disabled: 'disabled' },
  });
  const btnPendingCancel = createEl(doc, 'button', {
    id: 'export-btn-pending-cancel',
    className: 'btn btn-xs btn-subtle',
    text: 'Cancel',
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
    createEl(doc, 'span', { className: 'storage-banner-tag', text: 'Export Error' })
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
  errorBanner.appendChild(errorHead);
  errorBanner.appendChild(errorMsgEl);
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
        text: 'Check browser Downloads history or save below:',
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
    errorMsgEl.textContent = msg || 'Failed to export transparent PNG.';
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
        const suffix = l.id === activeId ? ' (Active)' : '';
        const hidden = l.visible ? '' : ' [Hidden]';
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
    btnDirectAll.textContent = `Export All Layers (${layers.length})`;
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
      ? 'Generating Finish...'
      : 'Regenerate & Export';

    if (st.isGeneratable && missingLasso) {
      regenHint.textContent = 'Draw a lasso selection first.';
      regenHint.classList.remove('is-hidden');
    } else {
      regenHint.textContent = '';
      regenHint.classList.add('is-hidden');
    }

    if (st.pending) {
      pendingCard.classList.remove('is-hidden');
      const scopeLabel = st.pending.scope === FINISH_SCOPES.LASSO ? 'Lasso' : 'Whole';
      pendingMeta.textContent = `Pending review: ${st.pending.layerName} (${st.pending.layerId}) · ${scopeLabel} · ${st.pending.width}×${st.pending.height}`;
      pendingStaleNote.classList.toggle('is-hidden', !st.pending.stale);
      btnPendingCompare.disabled = Boolean(st.pending.stale);
      btnPendingCompare.textContent =
        st.compareMode === COMPARE_MODES.ORIGINAL ? 'Show Candidate' : 'Compare Original';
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
    const targetId = overrides.layerId || getTargetLayerId();
    const guard = app && app.unconfirmedPreviewGuard;
    if (guard && typeof guard.hasActionableUnconfirmed === 'function' && guard.hasActionableUnconfirmed([targetId])) {
      const guardRes = await guard.guardExport([targetId], () => ({ ok: true }), {
        reason: 'export_png',
      });
      if (!guardRes.ok) {
        return { ok: false, cancelled: guardRes.status === 'cancelled', code: guardRes.reason || 'CANCELLED' };
      }
    }
    directBusy = true;
    controller.clearFeedback();
    lastRenderedFeedbackKey = '';
    btnDirectLayer.disabled = true;
    btnDirectAll.disabled = true;
    try {
      const res = await exportLayerDirect(app, {
        layerId: targetId,
        prefix: overrides.prefix !== undefined ? overrides.prefix : getPrefix(),
        downloadImpl: overrides.downloadImpl || downloadImpl,
        doc,
        revokeDelayMs,
      });
      showStatus(
        `Transparent PNG ready (${res.width}×${res.height} · ${formatBytes(res.byteLength)} · direct export).`,
        [res]
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to export transparent PNG.';
      showError('EXPORT_FAILED', msg);
      return { ok: false, code: 'EXPORT_FAILED', message: msg };
    } finally {
      directBusy = false;
      renderControllerState(controller.getState());
    }
  }

  async function runDirectAllExport(overrides = {}) {
    if (directBusy) return { ok: false, code: 'BUSY' };
    const guard = app && app.unconfirmedPreviewGuard;
    const affectedIds = overrides.visibleOnly
      ? app.layerStore.getLayers().filter((l) => l.visible !== false).map((l) => l.id)
      : null;
    if (guard && typeof guard.hasActionableUnconfirmed === 'function' && guard.hasActionableUnconfirmed(affectedIds)) {
      const guardRes = await guard.guardExport(affectedIds, () => ({ ok: true }), {
        reason: 'export_png',
      });
      if (!guardRes.ok) {
        return { ok: false, cancelled: guardRes.status === 'cancelled', code: guardRes.reason || 'CANCELLED' };
      }
    }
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
        `Prepared ${res.count} transparent PNGs (${app.layerStore.width}×${app.layerStore.height} · direct export).`,
        res.items
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to export all layers.';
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
