/**
 * Project Save / Load UI Panel for AssetInk (Issue #14), with a clean extension container
 * ready for Issue #15 per-layer transparent PNG export buttons right below.
 */

import { saveProjectFile, loadProjectIntoApp } from './projectStorage.js';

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

function formatByteSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '-';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/**
 * Mount the Storage Panel into the `storage` extension slot via `app.registerPanel('storage', ...)`.
 */
export function mountStoragePanel({ app, root = document, downloadImpl = null, decodePng = undefined } = {}) {
  const doc = (root && (root.ownerDocument || root)) || document;

  const panelEl = createEl(doc, 'section', {
    id: 'storage-panel',
    className: 'panel storage-panel',
    attrs: { 'aria-label': 'プロジェクト保存と書き出し' },
  });

  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(
    createEl(doc, 'h2', { className: 'panel-title', text: 'プロジェクト保存・読み込み' })
  );
  const formatBadge = createEl(doc, 'span', {
    id: 'storage-format-badge',
    className: 'badge badge-muted',
    text: '.assetink.json',
    attrs: { title: 'AssetInk プロジェクト形式 v1（オフライン対応）' },
  });
  headerRow.appendChild(formatBadge);
  panelEl.appendChild(headerRow);

  // Optional project filename input
  const nameField = createEl(doc, 'div', { className: 'storage-field-block' });
  nameField.appendChild(
    createEl(doc, 'label', {
      className: 'storage-label',
      text: 'ファイル名（任意）',
      attrs: { for: 'storage-input-project-name' },
    })
  );
  const inputProjectName = createEl(doc, 'input', {
    id: 'storage-input-project-name',
    className: 'storage-input',
    attrs: {
      type: 'text',
      placeholder: 'assetink-project（空欄なら日時を付与）',
      autocomplete: 'off',
      spellcheck: 'false',
    },
  });
  nameField.appendChild(inputProjectName);
  panelEl.appendChild(nameField);

  // Save & Load action buttons
  const actionsStack = createEl(doc, 'div', { className: 'storage-actions-stack' });

  const btnSave = createEl(doc, 'button', {
    id: 'storage-btn-save-project',
    className: 'btn btn-primary storage-btn-full',
    text: 'プロジェクト保存 (.assetink.json)',
    attrs: {
      type: 'button',
      title: '現在の全レイヤー（手描き・確定結果・素材マスク・投げ縄範囲・パレット・設定）を保存します',
    },
  });

  const inputLoadFile = createEl(doc, 'input', {
    id: 'storage-input-project-file',
    className: 'storage-hidden-input',
    attrs: {
      type: 'file',
      accept: '.json,application/json,.assetink.json',
      'aria-label': 'プロジェクトファイルを選択',
    },
  });

  const btnLoad = createEl(doc, 'button', {
    id: 'storage-btn-load-project',
    className: 'btn storage-btn-full',
    text: 'プロジェクト読み込み',
    attrs: {
      type: 'button',
      title: '保存済みの .assetink.json を読み込みます（サーバー未接続でも利用可能）',
    },
  });

  actionsStack.appendChild(btnSave);
  actionsStack.appendChild(inputLoadFile);
  actionsStack.appendChild(btnLoad);
  panelEl.appendChild(actionsStack);

  panelEl.appendChild(
    createEl(doc, 'p', {
      className: 'hint-text',
      text: 'サーバー未接続でも保存・読み込みできます。仮プレビュー、未確定候補、接続先URLや認証情報は含まれません。',
    })
  );

  // Status banner (success / progress)
  const statusEl = createEl(doc, 'div', {
    id: 'storage-status',
    className: 'storage-banner storage-banner-info is-hidden',
    attrs: { role: 'status', 'aria-live': 'polite' },
  });
  panelEl.appendChild(statusEl);

  // Error banner (corrupted / invalid file with explicit preservation notice)
  const errorBanner = createEl(doc, 'div', {
    id: 'storage-error',
    className: 'storage-banner storage-banner-error is-hidden',
    attrs: { role: 'alert', 'aria-live': 'assertive' },
  });
  const errorHead = createEl(doc, 'div', { className: 'storage-banner-head' });
  errorHead.appendChild(
    createEl(doc, 'span', { className: 'storage-banner-tag', text: '読み込みエラー' })
  );
  const errorCodeEl = createEl(doc, 'code', {
    id: 'storage-error-code',
    className: 'storage-banner-code',
  });
  errorHead.appendChild(errorCodeEl);
  const errorMsgEl = createEl(doc, 'p', {
    id: 'storage-error-message',
    className: 'storage-banner-msg',
  });
  const errorPreserveHint = createEl(doc, 'p', {
    className: 'hint-text',
    text: '画面にある編集中のキャンバス・レイヤー・設定は変更されていません。',
  });
  errorBanner.appendChild(errorHead);
  errorBanner.appendChild(errorMsgEl);
  errorBanner.appendChild(errorPreserveHint);
  panelEl.appendChild(errorBanner);

  // Clean slot ready for Issue #15 per-layer transparent PNG export controls
  const exportSlot = createEl(doc, 'div', {
    id: 'storage-export-slot',
    className: 'storage-export-slot',
    attrs: { 'data-slot': 'export' },
  });
  panelEl.appendChild(exportSlot);

  let isBusy = false;

  function showStatus(message) {
    errorBanner.classList.add('is-hidden');
    if (!message) {
      statusEl.textContent = '';
      statusEl.classList.add('is-hidden');
      return;
    }
    statusEl.textContent = message;
    statusEl.classList.remove('is-hidden');
  }

  function showError(code, message) {
    statusEl.textContent = '';
    statusEl.classList.add('is-hidden');
    errorCodeEl.textContent = code || 'ERROR';
    errorMsgEl.textContent = message || 'プロジェクトの処理に失敗しました。';
    errorBanner.classList.remove('is-hidden');
  }

  function setBusy(busy) {
    isBusy = Boolean(busy);
    btnSave.disabled = isBusy;
    btnLoad.disabled = isBusy;
  }

  function saveCurrentProject(overrides = {}) {
    if (isBusy) return { ok: false, code: 'BUSY', message: '処理中です。' };
    try {
      const res = saveProjectFile(app, {
        projectName: overrides.projectName !== undefined ? overrides.projectName : inputProjectName.value,
        doc,
        downloadImpl: overrides.downloadImpl || downloadImpl,
        savedAt: overrides.savedAt || null,
      });
      const s = res.summary;
      const extras = [];
      if (s.hasRegionMask) extras.push('投げ縄あり');
      if (s.hasReferenceImage) extras.push('参考画像あり');
      const extraText = extras.length > 0 ? ` · ${extras.join(' · ')}` : '';
      showStatus(
        `プロジェクトファイルを作成しました。${res.filename}（${s.width}×${s.height} · ${s.layerCount}レイヤー · 素材${s.materialCount}件${extraText} · ${formatByteSize(res.byteLength)}）画面を閉じる前に、ブラウザのダウンロード履歴で保存の完了を確認してください。`
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : 'プロジェクトの保存に失敗しました。';
      showError('SAVE_FAILED', msg);
      return { ok: false, code: 'SAVE_FAILED', message: msg };
    }
  }

  async function loadProjectFile(fileOrInput) {
    if (isBusy) return { ok: false, code: 'BUSY', message: '処理中です。' };
    setBusy(true);
    showStatus('プロジェクトを検証・読み込み中...');

    try {
      const res = await loadProjectIntoApp(app, fileOrInput, {
        ...(decodePng ? { decodePng } : {}),
      });

      if (!res.ok) {
        showError(res.code, res.message);
        return res;
      }

      const s = res.summary;
      const fileLabel =
        fileOrInput && typeof fileOrInput === 'object' && typeof fileOrInput.name === 'string' && fileOrInput.name
          ? fileOrInput.name
          : 'プロジェクト';

      // Sync project name field cleanly when loading a named file
      if (fileOrInput && typeof fileOrInput === 'object' && typeof fileOrInput.name === 'string') {
        const stem = fileOrInput.name
          .replace(/\.assetink\.json$/i, '')
          .replace(/\.json$/i, '');
        if (stem) {
          inputProjectName.value = stem;
        }
      }

      const extras = [];
      if (s.hasRegionMask) extras.push('投げ縄復元');
      if (s.hasReferenceImage) extras.push('参考画像復元');
      const extraText = extras.length > 0 ? ` · ${extras.join(' · ')}` : '';
      showStatus(
        `読み込みました: ${fileLabel}（${s.width}×${s.height} · ${s.layerCount}レイヤー · 素材${s.materialCount}件${extraText} · 自動生成は開始していません）`
      );
      return res;
    } finally {
      setBusy(false);
    }
  }

  const onSaveClick = () => {
    saveCurrentProject();
  };

  const onLoadClick = () => {
    if (isBusy) return;
    inputLoadFile.click();
  };

  const onFileChange = () => {
    const file = inputLoadFile.files && inputLoadFile.files[0];
    inputLoadFile.value = '';
    if (!file) return;
    loadProjectFile(file);
  };

  btnSave.addEventListener('click', onSaveClick);
  btnLoad.addEventListener('click', onLoadClick);
  inputLoadFile.addEventListener('change', onFileChange);

  let unmount = null;
  if (app && typeof app.registerPanel === 'function' && app.slots && app.slots.storage) {
    unmount = app.registerPanel('storage', panelEl);
  }

  return {
    element: panelEl,
    exportSlot,
    btnSave,
    btnLoad,
    inputLoadFile,
    inputProjectName,
    statusEl,
    errorBanner,
    errorMsgEl,
    saveCurrentProject,
    loadProjectFile,
    registerExportPanel(element) {
      exportSlot.appendChild(element);
      return () => {
        if (element.parentNode === exportSlot) {
          exportSlot.removeChild(element);
        }
      };
    },
    destroy() {
      btnSave.removeEventListener('click', onSaveClick);
      btnLoad.removeEventListener('click', onLoadClick);
      inputLoadFile.removeEventListener('change', onFileChange);
      if (unmount) unmount();
    },
  };
}
