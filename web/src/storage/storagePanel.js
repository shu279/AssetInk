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
    attrs: { 'aria-label': 'Project Save and Export' },
  });

  const headerRow = createEl(doc, 'div', { className: 'panel-header-row' });
  headerRow.appendChild(
    createEl(doc, 'h2', { className: 'panel-title', text: 'Project Save & Load' })
  );
  const formatBadge = createEl(doc, 'span', {
    id: 'storage-format-badge',
    className: 'badge badge-muted',
    text: '.assetink.json',
    attrs: {
      'data-tooltip-title': 'AssetInk Project Format v1',
      'data-tooltip-desc': 'Offline-compatible lossless project file containing layers, masks, and settings',
      'data-tooltip-placement': 'left',
    },
  });
  headerRow.appendChild(formatBadge);
  panelEl.appendChild(headerRow);

  // Optional project filename input
  const nameField = createEl(doc, 'div', { className: 'storage-field-block' });
  nameField.appendChild(
    createEl(doc, 'label', {
      className: 'storage-label',
      text: 'Filename (optional)',
      attrs: { for: 'storage-input-project-name' },
    })
  );
  const inputProjectName = createEl(doc, 'input', {
    id: 'storage-input-project-name',
    className: 'storage-input',
    attrs: {
      type: 'text',
      placeholder: 'assetink-project (adds timestamp if blank)',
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
    text: 'Save Project (.assetink.json)',
    attrs: {
      type: 'button',
      'data-tooltip-title': 'Save Project',
      'data-tooltip-desc': 'Download all layers, committed artwork, material masks, lasso mask, palette, and settings',
      'data-tooltip-placement': 'left',
    },
  });

  const inputLoadFile = createEl(doc, 'input', {
    id: 'storage-input-project-file',
    className: 'storage-hidden-input',
    attrs: {
      type: 'file',
      accept: '.json,application/json,.assetink.json',
      'aria-label': 'Select project file',
    },
  });

  const btnLoad = createEl(doc, 'button', {
    id: 'storage-btn-load-project',
    className: 'btn storage-btn-full',
    text: 'Load Project',
    attrs: {
      type: 'button',
      'data-tooltip-title': 'Load Project',
      'data-tooltip-desc': 'Restore a saved .assetink.json file offline without auto-starting generation',
      'data-tooltip-placement': 'left',
    },
  });

  actionsStack.appendChild(btnSave);
  actionsStack.appendChild(inputLoadFile);
  actionsStack.appendChild(btnLoad);
  panelEl.appendChild(actionsStack);

  panelEl.appendChild(
    createEl(doc, 'p', {
      className: 'hint-text',
      text: 'Works offline. Unconfirmed previews, pending candidates, server URLs, and credentials are never saved.',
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
    createEl(doc, 'span', { className: 'storage-banner-tag', text: 'Load Error' })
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
    text: 'Your current canvas, layers, and settings were left unchanged.',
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
    errorMsgEl.textContent = message || 'Project operation failed.';
    errorBanner.classList.remove('is-hidden');
  }

  function setBusy(busy) {
    isBusy = Boolean(busy);
    btnSave.disabled = isBusy;
    btnLoad.disabled = isBusy;
  }

  function saveCurrentProject(overrides = {}) {
    if (isBusy) return { ok: false, code: 'BUSY', message: 'Operation in progress.' };
    try {
      const res = saveProjectFile(app, {
        projectName: overrides.projectName !== undefined ? overrides.projectName : inputProjectName.value,
        doc,
        downloadImpl: overrides.downloadImpl || downloadImpl,
        savedAt: overrides.savedAt || null,
      });
      const s = res.summary;
      const extras = [];
      if (s.hasRegionMask) extras.push('lasso mask');
      if (s.hasReferenceImage) extras.push('reference image');
      const extraText = extras.length > 0 ? ` · ${extras.join(' · ')}` : '';
      showStatus(
        `Project file created: ${res.filename} (${s.width}×${s.height} · ${s.layerCount} layers · ${s.materialCount} materials${extraText} · ${formatByteSize(res.byteLength)}). Check your browser Downloads history before closing this tab.`
      );
      return res;
    } catch (err) {
      const msg = err && err.message ? err.message : 'Failed to save project file.';
      showError('SAVE_FAILED', msg);
      return { ok: false, code: 'SAVE_FAILED', message: msg };
    }
  }

  async function loadProjectFile(fileOrInput) {
    if (isBusy) return { ok: false, code: 'BUSY', message: 'Operation in progress.' };
    setBusy(true);
    showStatus('Validating and loading project...');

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
          : 'Project';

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
      if (s.hasRegionMask) extras.push('lasso restored');
      if (s.hasReferenceImage) extras.push('reference restored');
      const extraText = extras.length > 0 ? ` · ${extras.join(' · ')}` : '';
      showStatus(
        `Loaded: ${fileLabel} (${s.width}×${s.height} · ${s.layerCount} layers · ${s.materialCount} materials${extraText} · auto-generation not started)`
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
