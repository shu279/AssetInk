import { isTestServer } from './connectionManager.js';
import {
  EXPORT_QUALITIES,
  EXPORT_TARGET_MODES,
  ORIGINAL_QUALITY,
  exportQualityOptions,
  renderExportTargets,
} from './finalRender.js';
import { triggerPngDownload } from '../storage/pngExport.js';
import {
  buildUniqueExportFilenames,
  buildZipBlob,
  triggerZipDownload,
} from '../storage/zipArchive.js';
import { WORKSPACE_VIEWS } from './projectSessionCoordinator.js';

const ARTWORK_EVENTS = new Set([
  'layer:revision',
  'layer:visibility',
  'layer:opacity',
  'layers:change',
  'document:reset',
]);

const PROMPT_EVENTS = new Set([
  'global:prompt',
  'global:negative',
  'global:reference',
  'material:add',
  'material:update',
  'material:delete',
  'palette:material-reference',
  'palette:restore',
]);

const QUALITY_LABELS = Object.freeze({
  [ORIGINAL_QUALITY]: 'Original',
  1024: 'Standard (1024 px)',
  1536: 'High (1536 px)',
  2048: 'Ultra (2048 px)',
  4096: 'Max (4096 px)',
});

function sanitizeProjectBaseName(rawName) {
  const cleaned = String(rawName || '')
    .trim()
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, '-')
    .replace(/\s+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^[-.]+|[-.]+$/g, '');
  return cleaned || 'AssetInk';
}

async function canvasToPngBlob(canvas) {
  if (canvas && typeof canvas.toBlob === 'function') {
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (blob) return blob;
  }
  if (canvas && typeof canvas.toDataURL === 'function') {
    const dataUrl = canvas.toDataURL('image/png');
    const prefix = 'data:image/png;base64,';
    if (typeof dataUrl === 'string' && dataUrl.startsWith(prefix)) {
      const binary = atob(dataUrl.slice(prefix.length));
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      return new Blob([bytes], { type: 'image/png' });
    }
  }
  throw new Error('Could not encode the PNG.');
}

async function blobToUint8Array(blob) {
  if (blob && typeof blob.arrayBuffer === 'function') {
    return new Uint8Array(await blob.arrayBuffer());
  }
  if (typeof FileReader !== 'undefined') {
    const buffer = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Failed to read PNG data.'));
      reader.readAsArrayBuffer(blob);
    });
    return new Uint8Array(buffer);
  }
  throw new Error('Could not read PNG bytes.');
}

function releaseOutputCanvases(output) {
  if (!output) return;
  if (output.compositeCanvas) {
    output.compositeCanvas.width = 0;
  }
  if (Array.isArray(output.layers)) {
    for (const item of output.layers) {
      if (item && item.canvas) {
        item.canvas.width = 0;
      }
    }
  }
}

export function mountFinalRender(app, root, options = {}) {
  const {
    connectionManager: manager,
    projectSession,
    layerStore,
    paletteStore,
    generationSettings,
    engine,
  } = app;
  const doc = (root && (root.ownerDocument || root)) || (typeof document !== 'undefined' ? document : null);

  const run = root.getElementById('btn-final-render');
  const status = root.getElementById('render-status');
  const errorEl = root.getElementById('export-error');
  const dimensions = root.getElementById('render-dimensions');
  const targetCompositeBtn = root.getElementById('export-target-composite');
  const targetIndividualBtn = root.getElementById('export-target-individual');
  const layerPickerEl = root.getElementById('export-layer-picker');
  const layerCountEl = root.getElementById('export-layer-count');
  const selectAllBtn = root.getElementById('btn-export-select-all');
  const layerListEl = root.getElementById('export-layer-list');
  const fallbackDownloadsEl = root.getElementById('export-fallback-downloads');

  const qualityEntries = EXPORT_QUALITIES.map((quality) => ({
    quality,
    button: root.getElementById(`render-size-${quality}`),
  }));

  let userChosenQuality = null;
  let targetMode = EXPORT_TARGET_MODES.COMPOSITE;
  let hasCustomizedLayerSelection = false;
  const selectedLayerIds = new Set();
  let lastChecklistSig = '';
  let current = null;
  let statusMessage = '';
  let errorMessage = '';
  let transforming = engine.hasActiveTransform();
  const fallbackUrls = [];

  function clearFallbackDownloads() {
    for (const url of fallbackUrls) {
      if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
        try {
          URL.revokeObjectURL(url);
        } catch {
          // Ignore revoke errors
        }
      }
    }
    fallbackUrls.length = 0;
    if (fallbackDownloadsEl) {
      fallbackDownloadsEl.innerHTML = '';
      fallbackDownloadsEl.classList.add('is-hidden');
    }
  }

  function renderFallbackDownloads(headingText, items) {
    clearFallbackDownloads();
    if (!fallbackDownloadsEl || !items.length) return;
    if (typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') return;

    const heading = doc.createElement('span');
    heading.className = 'export-fallback-heading';
    heading.textContent = headingText;
    fallbackDownloadsEl.appendChild(heading);

    for (const item of items) {
      const link = doc.createElement('a');
      link.className = item.isArchive ? 'export-save-link export-save-link-zip' : 'export-save-link';
      link.download = item.filename;
      const objectUrl = URL.createObjectURL(item.blob);
      fallbackUrls.push(objectUrl);
      link.href = objectUrl;
      link.textContent = item.label || item.filename;
      fallbackDownloadsEl.appendChild(link);
    }

    fallbackDownloadsEl.classList.remove('is-hidden');
  }

  function resolveQualitySelection(optionsList) {
    if (userChosenQuality !== null) {
      const match = optionsList.find((o) => o.quality === userChosenQuality) || null;
      return {
        activeOption: match && match.supported ? match : null,
        displayOption: match,
        unavailableChosen: match && !match.supported ? match : null,
      };
    }

    if (manager.isGeneratable()) {
      const firstAi = optionsList.find((o) => !o.offline && o.supported);
      const fallback = optionsList.find((o) => o.supported) || null;
      const chosen = firstAi || fallback;
      return { activeOption: chosen, displayOption: chosen, unavailableChosen: null };
    }

    const original = optionsList.find((o) => o.quality === ORIGINAL_QUALITY) || null;
    return { activeOption: original, displayOption: original, unavailableChosen: null };
  }

  function syncSelectedLayers(layers) {
    const validIds = new Set(layers.map((layer) => layer.id));
    for (const id of Array.from(selectedLayerIds)) {
      if (!validIds.has(id)) {
        selectedLayerIds.delete(id);
      }
    }
    if (!hasCustomizedLayerSelection) {
      selectedLayerIds.clear();
      if (layerStore.activeLayerId && validIds.has(layerStore.activeLayerId)) {
        selectedLayerIds.add(layerStore.activeLayerId);
      } else if (layers.length > 0) {
        selectedLayerIds.add(layers[layers.length - 1].id);
      }
    }
  }

  function renderLayerChecklist(layers, isRunning) {
    if (!layerListEl) return;
    const topDown = layers.slice().reverse();
    const sig = topDown
      .map((layer) => `${layer.id}\t${layer.name}\t${layer.visible !== false}`)
      .join('\n');

    if (sig !== lastChecklistSig) {
      lastChecklistSig = sig;
      layerListEl.innerHTML = '';
      for (const layer of topDown) {
        const row = doc.createElement('label');
        row.className = 'export-layer-item';
        row.dataset.layerId = layer.id;

        const checkbox = doc.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.className = 'export-layer-checkbox';
        checkbox.dataset.layerId = layer.id;
        checkbox.setAttribute('aria-label', layer.name || layer.id);
        checkbox.addEventListener('change', () => {
          if (current) {
            checkbox.checked = selectedLayerIds.has(layer.id);
            return;
          }
          hasCustomizedLayerSelection = true;
          if (checkbox.checked) {
            selectedLayerIds.add(layer.id);
          } else {
            selectedLayerIds.delete(layer.id);
          }
          errorMessage = '';
          refresh();
        });

        const nameSpan = doc.createElement('span');
        nameSpan.className = 'export-layer-name';
        nameSpan.textContent = layer.name || layer.id;

        row.appendChild(checkbox);
        row.appendChild(nameSpan);

        if (layer.visible === false) {
          const hiddenTag = doc.createElement('span');
          hiddenTag.className = 'export-layer-hidden-tag';
          hiddenTag.textContent = 'Hidden';
          row.appendChild(hiddenTag);
        }

        layerListEl.appendChild(row);
      }
    }

    const checkboxes = layerListEl.querySelectorAll('.export-layer-checkbox');
    for (const checkbox of checkboxes) {
      const id = checkbox.dataset.layerId;
      checkbox.checked = selectedLayerIds.has(id);
      checkbox.disabled = isRunning;
      if (checkbox.parentNode && checkbox.parentNode.classList) {
        checkbox.parentNode.classList.toggle('is-disabled', isRunning);
      }
    }

    const checkedCount = selectedLayerIds.size;
    if (layerCountEl) {
      layerCountEl.textContent = `${checkedCount} / ${layers.length} selected`;
    }
    if (selectAllBtn) {
      const allSelected = layers.length > 0 && checkedCount === layers.length;
      selectAllBtn.textContent = allSelected ? 'Deselect All' : 'Select All';
      selectAllBtn.setAttribute('aria-pressed', String(allSelected));
      selectAllBtn.disabled = isRunning || layers.length === 0;
    }
  }

  function refresh() {
    const isRunning = Boolean(current);
    const isConnected = manager.isGeneratable();
    const qualityList = exportQualityOptions(layerStore, manager.capabilities, {
      isGeneratable: isConnected,
    });
    const { activeOption, displayOption, unavailableChosen } = resolveQualitySelection(qualityList);

    for (let i = 0; i < qualityEntries.length; i += 1) {
      const { button } = qualityEntries[i];
      const option = qualityList[i];
      if (!button || !option) continue;
      button.disabled = !option.supported || isRunning;
      button.setAttribute('aria-pressed', String(option === activeOption));
    }

    if (dimensions) {
      dimensions.textContent = displayOption
        ? `${displayOption.width} × ${displayOption.height} px`
        : '';
    }

    const layers = layerStore.getLayers();
    syncSelectedLayers(layers);
    const visibleLayerCount = layers.filter((layer) => layer.visible !== false).length;
    const isIndividual = targetMode === EXPORT_TARGET_MODES.INDIVIDUAL;

    if (targetCompositeBtn) {
      targetCompositeBtn.setAttribute('aria-pressed', String(!isIndividual));
      targetCompositeBtn.disabled = isRunning;
    }
    if (targetIndividualBtn) {
      targetIndividualBtn.setAttribute('aria-pressed', String(isIndividual));
      targetIndividualBtn.disabled = isRunning;
    }
    if (layerPickerEl) {
      layerPickerEl.classList.toggle('is-hidden', !isIndividual);
    }
    renderLayerChecklist(layers, isRunning);

    const hasTransform = engine.hasActiveTransform();
    const missingTarget = isIndividual ? selectedLayerIds.size === 0 : visibleLayerCount === 0;
    const canExport = Boolean(activeOption && activeOption.supported && !hasTransform && !missingTarget);

    if (run) {
      run.disabled = !isRunning && !canExport;
      run.textContent = isRunning ? 'Cancel' : 'Export';
      run.classList.toggle('btn-primary', !isRunning);
      run.classList.toggle('editor-btn-danger-outline', isRunning);
    }

    if (errorEl) {
      errorEl.textContent = errorMessage;
      errorEl.classList.toggle('is-hidden', !errorMessage);
    }

    let hint = '';
    if (!isRunning && !errorMessage) {
      if (hasTransform) {
        hint = 'Apply or cancel the transform first.';
      } else if (unavailableChosen) {
        const label = QUALITY_LABELS[unavailableChosen.quality] || `${unavailableChosen.quality} px`;
        hint = isConnected
          ? `${label} is not supported by this server. Choose a supported quality.`
          : `Connect in Server for ${label}, or select Original.`;
      } else if (!activeOption) {
        hint = 'Select a supported quality.';
      } else if (isIndividual && selectedLayerIds.size === 0) {
        hint = 'Select at least one layer to export.';
      } else if (!isIndividual && visibleLayerCount === 0) {
        hint = 'No visible layers to export.';
      } else if (activeOption.offline) {
        hint = isConnected ? '' : 'Offline · Connect in Server for AI presets.';
      } else {
        const parts = [];
        if (isTestServer(manager.health)) parts.push('Test server · No AI');
        if (activeOption.tiles) parts.push(`Up to ${activeOption.tiles.length} tiles per layer`);
        hint = parts.join(' · ');
      }
    }

    if (status) {
      status.textContent = errorMessage ? '' : statusMessage || hint;
    }
  }

  function isJobActive(job) {
    if (current !== job || job.controller.signal.aborted) return false;
    if ((layerStore.documentEpoch ?? 0) !== job.docEpoch) return false;
    if ((projectSession?.activeProjectId ?? null) !== job.projectId) return false;
    if (job.quality !== ORIGINAL_QUALITY && manager.getConnectionEpoch() !== job.epoch) return false;
    return true;
  }

  function abortCurrent(reason = '', { clearFallbacks = false } = {}) {
    const previous = current;
    current = null;
    if (previous) {
      previous.controller.abort();
    }
    if (clearFallbacks) {
      clearFallbackDownloads();
    }
    errorMessage = '';
    statusMessage = reason;
    refresh();
  }

  function resetAll() {
    const previous = current;
    current = null;
    if (previous) {
      previous.controller.abort();
    }
    clearFallbackDownloads();
    userChosenQuality = null;
    hasCustomizedLayerSelection = false;
    selectedLayerIds.clear();
    lastChecklistSig = '';
    statusMessage = '';
    errorMessage = '';
    refresh();
  }

  function triggerSinglePngSave(blob, filename, meta) {
    if (typeof options.pngDownloadImpl === 'function') {
      return options.pngDownloadImpl(blob, filename, meta);
    }
    return triggerPngDownload(blob, filename, {
      doc,
      ...(options.revokeDelayMs !== undefined ? { revokeDelayMs: options.revokeDelayMs } : {}),
    });
  }

  function triggerArchiveZipSave(blob, filename, meta) {
    if (typeof options.zipDownloadImpl === 'function') {
      return options.zipDownloadImpl(blob, filename, meta);
    }
    return triggerZipDownload(blob, filename, {
      doc,
      ...(options.revokeDelayMs !== undefined ? { revokeDelayMs: options.revokeDelayMs } : {}),
    });
  }

  async function runOrCancel() {
    if (current) {
      abortCurrent('Export cancelled.');
      return;
    }
    if (!run || run.disabled || engine.getState().isDrawing || engine.hasActiveTransform()) return;

    const qualityList = exportQualityOptions(layerStore, manager.capabilities, {
      isGeneratable: manager.isGeneratable(),
    });
    const { activeOption } = resolveQualitySelection(qualityList);
    if (!activeOption || !activeOption.supported) {
      refresh();
      return;
    }

    const layers = layerStore.getLayers();
    syncSelectedLayers(layers);
    const activeTargetMode = targetMode;
    const targetLayerIds =
      activeTargetMode === EXPORT_TARGET_MODES.INDIVIDUAL
        ? layers.filter((layer) => selectedLayerIds.has(layer.id)).map((layer) => layer.id)
        : null;

    if (activeTargetMode === EXPORT_TARGET_MODES.INDIVIDUAL && targetLayerIds.length === 0) {
      refresh();
      return;
    }

    const guard = app.unconfirmedPreviewGuard;
    const affectedLayerIds =
      activeTargetMode === EXPORT_TARGET_MODES.INDIVIDUAL
        ? targetLayerIds
        : layers.filter((layer) => layer.visible !== false).map((layer) => layer.id);
    if (guard && typeof guard.hasActionableUnconfirmed === 'function' && guard.hasActionableUnconfirmed(affectedLayerIds)) {
      const guardRes = await guard.guardExport(affectedLayerIds, () => ({ ok: true }), {
        reason: 'export_png',
      });
      if (!guardRes.ok) {
        if (guardRes.status === 'apply_failed') {
          errorMessage = guardRes.error || 'Could not apply generated result.';
          statusMessage = '';
          refresh();
        }
        return;
      }
    }

    const job = {
      controller: new AbortController(),
      quality: activeOption.quality,
      epoch: manager.getConnectionEpoch(),
      docEpoch: layerStore.documentEpoch ?? 0,
      projectId: projectSession?.activeProjectId ?? null,
    };
    const isAiTestServer = !activeOption.offline && isTestServer(manager.health);
    const projectBase = sanitizeProjectBaseName(projectSession?.activeProjectName);

    current = job;
    errorMessage = '';
    statusMessage = activeOption.offline ? 'Preparing PNG…' : 'Rendering…';
    clearFallbackDownloads();
    projectSession?.recordUserActivity?.('final-render');
    refresh();

    let output = null;
    try {
      output = await renderExportTargets(
        { layerStore, connectionManager: manager },
        {
          quality: activeOption.quality,
          targetMode: activeTargetMode,
          layerIds: targetLayerIds,
          signal: job.controller.signal,
          onProgress(index, total, part, parts) {
            if (!isJobActive(job)) return;
            if (activeOption.offline) {
              statusMessage =
                total > 1 ? `Preparing layer ${index} of ${total}…` : 'Preparing PNG…';
            } else if (parts > 1) {
              statusMessage =
                total > 1
                  ? `Layer ${index}/${total} · Tile ${part}/${parts}`
                  : `Tile ${part}/${parts}`;
            } else {
              statusMessage =
                total > 1 ? `Rendering layer ${index} of ${total}…` : 'Rendering…';
            }
            refresh();
          },
        }
      );

      if (!isJobActive(job)) return;

      const testSuffix = isAiTestServer ? ' · Test render · No AI' : '';

      if (output.targetMode === EXPORT_TARGET_MODES.COMPOSITE) {
        const blob = await canvasToPngBlob(output.compositeCanvas);
        if (!isJobActive(job)) return;
        const filename = `${projectBase}-${output.width}x${output.height}.png`;
        triggerSinglePngSave(blob, filename, {
          quality: output.quality,
          targetMode: output.targetMode,
          width: output.width,
          height: output.height,
        });
        statusMessage = `Saved ${filename} (${output.width} × ${output.height} px)${testSuffix}`;
        renderFallbackDownloads('Download again if blocked:', [{ filename, blob }]);
      } else if (output.layers.length === 1) {
        const item = output.layers[0];
        const blob = await canvasToPngBlob(item.canvas);
        if (!isJobActive(job)) return;
        const [filename] = buildUniqueExportFilenames(
          [{ name: item.layerName, id: item.layerId }],
          { prefix: projectBase, extension: 'png' }
        );
        triggerSinglePngSave(blob, filename, {
          quality: output.quality,
          targetMode: output.targetMode,
          layerId: item.layerId,
          width: item.width,
          height: item.height,
        });
        statusMessage = `Saved ${filename} (${item.width} × ${item.height} px)${testSuffix}`;
        renderFallbackDownloads('Download again if blocked:', [{ filename, blob }]);
      } else {
        const filenames = buildUniqueExportFilenames(
          output.layers.map((item) => ({ name: item.layerName, id: item.layerId })),
          { prefix: projectBase, extension: 'png' }
        );
        const pngItems = [];
        const zipEntries = [];
        for (let i = 0; i < output.layers.length; i += 1) {
          if (!isJobActive(job)) return;
          const item = output.layers[i];
          const blob = await canvasToPngBlob(item.canvas);
          if (!isJobActive(job)) return;
          const bytes = await blobToUint8Array(blob);
          if (!isJobActive(job)) return;
          pngItems.push({ filename: filenames[i], blob, layerId: item.layerId });
          zipEntries.push({ name: filenames[i], data: bytes });
        }

        if (!isJobActive(job)) return;
        const zipBlob = buildZipBlob(zipEntries);
        const zipFilename = `${projectBase}-layers-${output.width}x${output.height}.zip`;
        triggerArchiveZipSave(zipBlob, zipFilename, {
          quality: output.quality,
          targetMode: output.targetMode,
          count: pngItems.length,
          filenames,
          width: output.width,
          height: output.height,
        });
        statusMessage = `Saved ${zipFilename} (${pngItems.length} layers · ${output.width} × ${output.height} px)${testSuffix}`;
        renderFallbackDownloads('Re-download without regenerating:', [
          { filename: zipFilename, blob: zipBlob, label: `${zipFilename} (ZIP)`, isArchive: true },
          ...pngItems.map((item) => ({ filename: item.filename, blob: item.blob })),
        ]);
      }
    } catch (err) {
      if (current === job) {
        if (err && err.name === 'AbortError') {
          statusMessage = 'Export cancelled.';
          errorMessage = '';
        } else {
          errorMessage = (err && err.message) || 'Export failed.';
          statusMessage = '';
        }
      }
    } finally {
      releaseOutputCanvases(output);
      if (current === job) {
        current = null;
        refresh();
      }
    }
  }

  const unsubs = [];

  for (const { quality, button } of qualityEntries) {
    if (!button) continue;
    const onClick = () => {
      if (current || button.disabled) return;
      userChosenQuality = quality;
      statusMessage = '';
      errorMessage = '';
      refresh();
    };
    button.addEventListener('click', onClick);
    unsubs.push(() => button.removeEventListener('click', onClick));
  }

  if (targetCompositeBtn) {
    const onCompositeClick = () => {
      if (current || targetMode === EXPORT_TARGET_MODES.COMPOSITE) return;
      targetMode = EXPORT_TARGET_MODES.COMPOSITE;
      statusMessage = '';
      errorMessage = '';
      refresh();
    };
    targetCompositeBtn.addEventListener('click', onCompositeClick);
    unsubs.push(() => targetCompositeBtn.removeEventListener('click', onCompositeClick));
  }

  if (targetIndividualBtn) {
    const onIndividualClick = () => {
      if (current || targetMode === EXPORT_TARGET_MODES.INDIVIDUAL) return;
      targetMode = EXPORT_TARGET_MODES.INDIVIDUAL;
      statusMessage = '';
      errorMessage = '';
      refresh();
    };
    targetIndividualBtn.addEventListener('click', onIndividualClick);
    unsubs.push(() => targetIndividualBtn.removeEventListener('click', onIndividualClick));
  }

  if (selectAllBtn) {
    const onSelectAllClick = () => {
      if (current) return;
      const layers = layerStore.getLayers();
      if (layers.length === 0) return;
      hasCustomizedLayerSelection = true;
      const allSelected = selectedLayerIds.size === layers.length;
      selectedLayerIds.clear();
      if (!allSelected) {
        for (const layer of layers) {
          selectedLayerIds.add(layer.id);
        }
      }
      statusMessage = '';
      errorMessage = '';
      refresh();
    };
    selectAllBtn.addEventListener('click', onSelectAllClick);
    unsubs.push(() => selectAllBtn.removeEventListener('click', onSelectAllClick));
  }

  if (run) {
    run.addEventListener('click', runOrCancel);
    unsubs.push(() => run.removeEventListener('click', runOrCancel));
  }

  unsubs.push(
    layerStore.subscribe((event) => {
      if (!event) return;
      const isDocumentReset =
        event.type === 'document:reset' || event.detail?.action === 'restore_project';
      if (isDocumentReset) {
        const wasRunning = Boolean(current);
        abortCurrent(wasRunning ? 'Document changed. Export cancelled.' : '', {
          clearFallbacks: true,
        });
        hasCustomizedLayerSelection = false;
        selectedLayerIds.clear();
        lastChecklistSig = '';
        refresh();
        return;
      }
      if (ARTWORK_EVENTS.has(event.type)) {
        if (current) {
          abortCurrent('Artwork changed. Export cancelled.');
        } else {
          refresh();
        }
        return;
      }
      if (event.type === 'layer:rename' || event.type === 'layer:active') {
        refresh();
      }
    }),
    paletteStore.subscribe((event) => {
      if (!event || !PROMPT_EVENTS.has(event.type)) return;
      if (current && current.quality !== ORIGINAL_QUALITY) {
        abortCurrent('Artwork changed. Export cancelled.');
      }
    }),
    generationSettings.subscribe((_, event) => {
      if (
        !current ||
        current.quality === ORIGINAL_QUALITY ||
        !(
          event?.strengthChanged ||
          event?.interiorAlphaChanged ||
          event?.cropDetailChanged ||
          event?.synthesisModeChanged ||
          event?.type === 'settings:restore'
        )
      ) {
        return;
      }
      abortCurrent('Settings changed. Export cancelled.');
    }),
    engine.on('state', (state) => {
      if (transforming !== state.transform.active) {
        transforming = state.transform.active;
        refresh();
      }
    }),
    manager.subscribe(() => {
      if (
        current &&
        current.quality !== ORIGINAL_QUALITY &&
        (manager.getConnectionEpoch() !== current.epoch || !manager.isGeneratable())
      ) {
        abortCurrent('Server connection changed. Export cancelled.');
        return;
      }
      refresh();
    }),
    projectSession.on('project:switched', () => {
      resetAll();
    }),
    projectSession.on('view:change', ({ to }) => {
      if (current && to === WORKSPACE_VIEWS.MENU) {
        abortCurrent('Export cancelled.');
      }
    })
  );

  refresh();

  return () => {
    for (const unsubscribe of unsubs) unsubscribe();
    resetAll();
  };
}
