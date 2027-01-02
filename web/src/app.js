/**
 * AssetInk Web Application Bootstrap (Issue #3 + Photoshop-style UI #59/#60/#61/#64)
 *
 * Exposes clean modular extension hooks on both the returned app handle and
 * window.AssetInk so downstream issues (#5 layers, #6 object palette & semantic masks,
 * #10/#12/#13 server connection & generation UI, #14/#15 save/load/export) can plug in
 * without modifying #3 core drawing logic.
 */

import { CanvasEngine, TOOLS } from './canvas/engine.js';
import { MIN_BRUSH_SIZE, MAX_BRUSH_SIZE } from './canvas/stroke.js';
import { MIN_FILL_TOLERANCE, MAX_FILL_TOLERANCE } from './canvas/fill.js';
import { createLayersPanel } from './canvas/layersPanel.js';
import { createPalettePanel, createGlobalPromptPanel } from './canvas/palettePanel.js';
import { clamp } from './canvas/coordinates.js';
import { mountPlaceImage } from './ui/placeImage.js';
import { mountFinalRender } from './editor/finalRenderPanel.js';
import {
  initEditorConnection,
  computeLayerSettingsFingerprint,
  FINISH_SCOPES,
  STREAM_PHASES,
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
  SAVE_STATUSES,
  createUnconfirmedPreviewGuard,
} from './editor/index.js';
import { initStorage, serializeProject, triggerJsonDownload } from './storage/index.js';
import { ProjectLibraryStore } from './storage/projectLibraryStore.js';
import { createTooltipController, setTooltipAttrs } from './ui/tooltip.js';
import { createWorkspaceChrome, STUDIO_TABS } from './ui/workspaceChrome.js';
import { bindProjectNameEditor, mountProjectMenuView, describeSaveStatus } from './ui/projectMenuView.js';

const NARROW_SIDEBAR_BREAKPOINT_PX = 960;
const SIZE_TOOLS = new Set([TOOLS.BRUSH, TOOLS.ERASER, TOOLS.BLUR, TOOLS.LIQUIFY]);

function isTextInputElement(el) {
  if (!el) return false;
  const tag = typeof el.tagName === 'string' ? el.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (Boolean(el.isContentEditable)) return true;
  if (typeof el.getAttribute === 'function') {
    const ce = el.getAttribute('contenteditable');
    if (ce === '' || ce === 'true' || ce === 'plaintext-only') return true;
  }
  return false;
}

function isTextInputFocused(doc = document, eventTarget = null) {
  return isTextInputElement(doc && doc.activeElement) || isTextInputElement(eventTarget);
}

function isNarrowViewport() {
  if (typeof window === 'undefined') return false;
  if (typeof window.matchMedia === 'function') {
    try {
      return window.matchMedia(`(max-width: ${NARROW_SIDEBAR_BREAKPOINT_PX}px)`).matches;
    } catch {
      // Fall back to innerWidth check below.
    }
  }
  return (
    Number.isFinite(window.innerWidth) &&
    window.innerWidth > 0 &&
    window.innerWidth <= NARROW_SIDEBAR_BREAKPOINT_PX
  );
}

function bindPreviewActions(app, root) {
  const { engine, generationSettings, manualFinish, lassoTool, connectionManager: manager } = app;
  const { rasterizeButton: button, clearPreviewsButton, regenerateButton: retry } = app.editor.panels;
  const polygonActions = root.getElementById('polygon-actions');
  const finishPolygon = root.getElementById('btn-polygon-apply');
  const cancelPolygon = root.getElementById('btn-polygon-cancel');
  const error = root.getElementById('regenerate-error');
  let pending = null;
  let errorTimer;
  let seed = Math.floor(Math.random() * 0x100000000);
  // Checking the fingerprint scans the material mask. Cache it across viewport and hover updates.
  let checkedPreview = null;
  let settingsMatch = false;

  function getTarget() {
    const layer = engine.getVisibleActivePreviewLayer();
    const meta = layer?.previewMeta;
    if (!meta || meta.progressive || meta.phase === STREAM_PHASES.STROKE_STREAM) return null;
    if (manualFinish.activeRequest || (manualFinish.candidate && !manualFinish.candidate.stale)) return null;
    if (manager.lastPreview && manager.previewOverlayVisible && manager.previewOverlayOpacity > 0) return null;

    if (checkedPreview !== meta) {
      checkedPreview = meta;
      settingsMatch =
        meta.settingsFingerprint == null ||
        meta.settingsFingerprint === computeLayerSettingsFingerprint(layer, app.paletteStore, generationSettings);
    }
    return settingsMatch ? layer : null;
  }

  function canRegenerate(mask) {
    const finish = manager.capabilities?.modes?.finish;
    return manager.isGeneratable() && finish?.supported !== false &&
      !lassoTool.isTracing && (!mask || finish?.supports_region_mask !== false);
  }

  function sync() {
    const mask = lassoTool.getRegionMaskCanvas();
    if (pending && (pending.layer !== engine.getVisibleActivePreviewLayer() ||
        pending.meta !== pending.layer.previewMeta || pending.mask !== mask)) {
      pending.obsolete = true;
    }
    const vertices = engine.polygonVertexCount;
    const drafting = vertices > 0;
    if (button.hidden !== drafting || polygonActions.hidden === drafting) {
      polygonActions.hidden = !drafting;
      button.hidden = retry.hidden = drafting;
      if (clearPreviewsButton) clearPreviewsButton.hidden = drafting;
    }
    if (finishPolygon.disabled !== (vertices < 3)) finishPolygon.disabled = vertices < 3;
    const disabled = drafting || !!pending || !getTarget();
    if (button.disabled !== disabled) button.disabled = disabled;
    const unavailable = disabled || !canRegenerate(mask);
    if (retry.disabled !== unavailable) retry.disabled = unavailable;
    const desc = mask ? 'Regenerate only the selection.' : 'Regenerate the active layer.';
    if (retry.getAttribute('aria-description') !== desc) {
      retry.setAttribute('aria-description', desc);
      retry.setAttribute('data-tooltip-desc', desc);
    }
  }

  function showError() {
    error.textContent = 'Could not regenerate. Try again.';
    error.hidden = false;
    clearTimeout(errorTimer);
    errorTimer = setTimeout(() => { error.hidden = true; }, 4000);
  }

  async function regenerate() {
    if (engine.polygonVertexCount) return;
    checkedPreview = null;
    const layer = getTarget();
    const mask = lassoTool.getRegionMaskCanvas();
    if (pending || !layer || !canRegenerate(mask)) return;
    const fingerprint = computeLayerSettingsFingerprint(layer, app.paletteStore, generationSettings);
    const job = { layer, meta: layer.previewMeta, mask, obsolete: false };
    pending = job;
    error.hidden = true;
    retry.setAttribute('aria-busy', 'true');
    sync();
    try {
      app.projectSession.recordUserActivity('finish-request');
      // The finish preset otherwise reuses the same seed on every retry.
      seed = (seed + 1) >>> 0;
      const result = await manualFinish.generateFinish({
        layerId: layer.id,
        scope: mask ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE,
        regionMaskCanvas: mask,
        settings: { seed },
        previewOnly: true,
      });
      if (job.obsolete) return;
      if (result.status === 'error') {
        showError();
        return;
      }
      if (result.status !== 'ready' || layer !== getTarget() || layer.previewMeta !== job.meta ||
          lassoTool.getRegionMaskCanvas() !== mask || !canRegenerate(mask) ||
          fingerprint !== computeLayerSettingsFingerprint(layer, app.paletteStore, generationSettings)) return;
      engine.applyLayerPreview(layer.id, layer.editRevision, result.previewCanvas, {
        requestId: result.requestId, settingsFingerprint: fingerprint,
      });
    } catch {
      if (!job.obsolete) showError();
    } finally {
      pending = null;
      retry.removeAttribute('aria-busy');
      sync();
    }
  }

  function settingsChanged() {
    checkedPreview = null;
    sync();
  }

  function rasterize() {
    if (engine.polygonVertexCount) return;
    // Revalidate at click time, then use the unscaled layer image, never the viewport composite.
    checkedPreview = null;
    const layer = getTarget();
    if (!pending && layer) engine.commitLayerGeneration(layer.id, layer.previewCanvas, { label: 'Rasterize' });
    sync();
  }

  function finishDraft() {
    if (engine.polygonVertexCount >= 3) engine.commitActivePolygon();
  }

  function cancelDraft() {
    if (engine.polygonVertexCount) engine.cancelActiveShape();
  }

  const unsubscribers = [
    engine.on('state', sync),
    engine.on('stroke:start', sync),
    engine.on('palette', settingsChanged),
    generationSettings.subscribe(settingsChanged),
    manualFinish.subscribe(sync),
    lassoTool.subscribe(sync),
    app.projectSession.on('view:change', () => {
      if (pending) pending.obsolete = true;
      error.hidden = true;
    }),
    manager.subscribe(sync),
  ];
  button.addEventListener('click', rasterize);
  finishPolygon.addEventListener('click', finishDraft);
  cancelPolygon.addEventListener('click', cancelDraft);
  retry.addEventListener('click', regenerate);
  sync();
  return () => {
    if (pending) pending.obsolete = true;
    clearTimeout(errorTimer);
    retry.removeEventListener('click', regenerate);
    button.removeEventListener('click', rasterize);
    finishPolygon.removeEventListener('click', finishDraft);
    cancelPolygon.removeEventListener('click', cancelDraft);
    for (const unsubscribe of unsubscribers) unsubscribe();
  };
}

export function createAssetInkApp(root = document, options = {}) {
  const doc = (root && (root.ownerDocument || root)) || document;
  const appEl = root.getElementById('app');
  const displayCanvas = root.getElementById('display-canvas');
  const viewportElement = root.getElementById('canvas-viewport');

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width: 512,
    height: 512,
  });

  // Rich hover & focus tooltip controller
  const tooltip = createTooltipController({ root });

  // UI elements
  const btnProjectMenu = root.getElementById('btn-project-menu');
  const activeProjectNameEl = root.getElementById('active-project-name');
  const topbarSaveStatus = root.getElementById('topbar-save-status');
  const topbarSavePill = root.getElementById('topbar-save-pill');
  const topbarSaveText = root.getElementById('topbar-save-text');
  const btnTopbarSaveRetry = root.getElementById('btn-topbar-save-retry');
  const btnTopbarSaveBackup = root.getElementById('btn-topbar-save-backup');
  const projectMenuSlot = root.getElementById('project-menu-slot');

  const btnUndo = root.getElementById('btn-undo');
  const btnRedo = root.getElementById('btn-redo');

  const topbarTransformActions = root.getElementById('topbar-transform-actions');
  const topbarTransformReadout = root.getElementById('topbar-transform-readout');
  const btnTransformApply = root.getElementById('btn-transform-apply');
  const btnTransformCancel = root.getElementById('btn-transform-cancel');

  const toolRailSelectionActions = root.getElementById('tool-rail-selection-actions');
  const btnFlipHorizontal = root.getElementById('btn-flip-horizontal');
  const btnFlipVertical = root.getElementById('btn-flip-vertical');
  const btnCopySelection = root.getElementById('btn-copy-selection');
  const btnPasteSelection = root.getElementById('btn-paste-selection');

  const zoomIndicator = root.getElementById('zoom-indicator');
  const btnToggleDiag = root.getElementById('btn-toggle-diagnostics');

  const workspaceEl = typeof root.querySelector === 'function' ? root.querySelector('.workspace') : null;
  const topbarEl = typeof root.querySelector === 'function' ? root.querySelector('.topbar') : null;
  const toolRailEl = typeof root.querySelector === 'function' ? root.querySelector('.tool-rail') : null;
  const sidebarEl =
    root.getElementById('inspector-sidebar') ||
    (typeof root.querySelector === 'function' ? root.querySelector('.sidebar') : null);
  const sidebarBackdrop = root.getElementById('sidebar-backdrop');
  const studioDockEl = root.getElementById('studio-dock-rail');
  const studioHeaderTitleEl = root.getElementById('studio-panel-header-title');
  const dockLayersBadge = root.getElementById('dock-layers-badge');
  let activeSelectionMode = null;

  const toolButtons = Array.from(root.querySelectorAll('.tool-btn[data-tool]'));
  const fillArea = root.getElementById('fill-area');
  const eraserBrush = root.getElementById('eraser-brush');
  const rotationOption = root.getElementById('rotation-option');
  const snapRotation = root.getElementById('snap-rotation');

  const inputPressureSize = root.getElementById('input-pressure-size');
  const inputFillContiguous = root.getElementById('input-fill-contiguous');

  const shapeToolOptions = root.getElementById('shape-tool-options');
  const btnToolShape = root.getElementById('tool-shape');
  const shapeFlyoutEl = root.getElementById('shape-type-flyout');
  const shapeTypeButtons = Array.from(root.querySelectorAll('[data-shape-type]'));
  const shapePaintModeButtons = Array.from(root.querySelectorAll('[data-shape-mode]'));
  const shapeStrokeOptions = root.getElementById('shape-stroke-options');
  const inputShapeStrokeWidth = root.getElementById('input-shape-stroke-width');
  const inputShapeStrokeWidthNum = root.getElementById('input-shape-stroke-width-num');
  const inputShapeStrokeColor = root.getElementById('input-shape-stroke-color');

  const fillToolOptions = root.getElementById('fill-tool-options');
  const inputFillTolerance = root.getElementById('input-fill-tolerance');
  const inputFillToleranceNum = root.getElementById('input-fill-tolerance-num');

  const sizeToolOptions = root.getElementById('size-tool-options');
  const inputSize = root.getElementById('input-size');
  const inputSizeNum = root.getElementById('input-size-num');

  const blurToolOptions = root.getElementById('blur-tool-options');
  const inputBlurStrength = root.getElementById('input-blur-strength');
  const inputBlurStrengthNum = root.getElementById('input-blur-strength-num');

  const liquifyToolOptions = root.getElementById('liquify-tool-options');
  const inputLiquifyStrength = root.getElementById('input-liquify-strength');
  const inputLiquifyStrengthNum = root.getElementById('input-liquify-strength-num');

  // Diagnostics HUD elements
  const diagPanel = root.getElementById('diagnostics-panel');
  const diagBrowser = root.getElementById('diag-browser');
  const diagDpr = root.getElementById('diag-dpr');
  const diagPointerType = root.getElementById('diag-pointer-type');
  const diagPressure = root.getElementById('diag-pressure');
  const diagTilt = root.getElementById('diag-tilt');
  const diagCoalesced = root.getElementById('diag-coalesced');
  const diagCoords = root.getElementById('diag-coords');
  const diagStatsTable = root.getElementById('diag-stats-table');
  const diagLog = root.getElementById('diag-log');
  const diagCopyFeedback = root.getElementById('diag-copy-feedback');
  const btnDiagCopyMd = root.getElementById('btn-diag-copy-md');
  const btnDiagCopyJson = root.getElementById('btn-diag-copy-json');
  const btnDiagReset = root.getElementById('btn-diag-reset');
  const btnDiagClose = root.getElementById('btn-diag-close');

  let shapeFlyoutOpen = false;

  function syncShapeFlyoutPosition() {
    if (
      !shapeFlyoutEl ||
      !btnToolShape ||
      !workspaceEl ||
      !appEl ||
      !appEl.style ||
      typeof appEl.style.setProperty !== 'function'
    ) {
      return;
    }
    const shapeRect =
      typeof btnToolShape.getBoundingClientRect === 'function'
        ? btnToolShape.getBoundingClientRect()
        : null;
    const railRect =
      toolRailEl && typeof toolRailEl.getBoundingClientRect === 'function'
        ? toolRailEl.getBoundingClientRect()
        : null;
    const wsRect =
      typeof workspaceEl.getBoundingClientRect === 'function'
        ? workspaceEl.getBoundingClientRect()
        : null;
    if (!shapeRect || !wsRect || shapeRect.height <= 0 || wsRect.height <= 0) {
      return;
    }
    const flyoutRect =
      typeof shapeFlyoutEl.getBoundingClientRect === 'function'
        ? shapeFlyoutEl.getBoundingClientRect()
        : null;
    const flyoutH =
      flyoutRect && Number.isFinite(flyoutRect.height) && flyoutRect.height > 0
        ? flyoutRect.height
        : shapeRect.height + 12;
    const anchorRight =
      railRect && Number.isFinite(railRect.right) && railRect.width > 0
        ? railRect.right
        : shapeRect.right;
    const rawLeft = anchorRight - wsRect.left + 8;
    const centeredTop = shapeRect.top - wsRect.top + (shapeRect.height - flyoutH) / 2;
    const minTop = 8;
    const maxTop = Math.max(minTop, wsRect.height - flyoutH - 8);
    const clampedTop = clamp(centeredTop, minTop, maxTop);
    if (Number.isFinite(rawLeft) && rawLeft > 0) {
      appEl.style.setProperty('--shape-flyout-left', `${Math.round(rawLeft * 100) / 100}px`);
    }
    if (Number.isFinite(clampedTop)) {
      appEl.style.setProperty('--shape-flyout-top', `${Math.round(clampedTop * 100) / 100}px`);
    }
  }

  function setShapeFlyoutOpen(open) {
    const next = Boolean(open);
    shapeFlyoutOpen = next;
    if (shapeFlyoutEl) {
      shapeFlyoutEl.classList.toggle('is-hidden', !next);
    }
    if (btnToolShape) {
      btnToolShape.setAttribute('aria-expanded', String(next));
    }
    if (next) {
      tooltip.hide();
      syncShapeFlyoutPosition();
    }
    return shapeFlyoutOpen;
  }

  function updateUI(state) {
    btnUndo.disabled = !state.history.canUndo;
    btnRedo.disabled = !state.history.canRedo;

    for (const btn of toolButtons) {
      const isActive = !activeSelectionMode && btn.dataset.tool === state.tool;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', String(isActive));
    }

    const isPanCursor = state.tool === TOOLS.PAN || state.spacePan;
    const isMoveMode = !isPanCursor && !activeSelectionMode && state.tool === TOOLS.MOVE;
    const moveHit =
      isMoveMode && state.transform && state.transform.dragMode
        ? state.transform.dragMode
        : isMoveMode
          ? state.transformHoverHit
          : null;
    displayCanvas.classList.toggle('cursor-pan', isPanCursor);
    displayCanvas.classList.toggle(
      'cursor-fill',
      !isPanCursor && !activeSelectionMode && state.tool === TOOLS.FILL
    );
    displayCanvas.classList.toggle(
      'cursor-eyedropper',
      !isPanCursor && !activeSelectionMode && state.tool === TOOLS.EYEDROPPER
    );
    displayCanvas.classList.toggle('cursor-move', isMoveMode && moveHit === 'move');
    displayCanvas.classList.toggle('cursor-rotate', isMoveMode && moveHit === 'rotate');
    const angle = state.transform?.currentBounds?.angle || 0;
    const diagonal = moveHit === 'nw' || moveHit === 'se' ? 1 : moveHit === 'ne' || moveHit === 'sw' ? 3 : null;
    const axis = diagonal === null ? -1 : (diagonal + Math.round(angle * 4 / Math.PI) + 4) % 4;
    displayCanvas.classList.toggle('cursor-ew', axis === 0);
    displayCanvas.classList.toggle('cursor-nwse', axis === 1);
    displayCanvas.classList.toggle('cursor-ns', axis === 2);
    displayCanvas.classList.toggle('cursor-nesw', axis === 3);
    displayCanvas.classList.toggle('cursor-default', isMoveMode && !moveHit);

    inputPressureSize.checked = state.pressureAffectsSize;

    if (inputFillContiguous) {
      inputFillContiguous.checked = Boolean(state.fillContiguous);
    }
    const activeTool = activeSelectionMode ? null : state.tool;
    fillArea.hidden = activeTool !== TOOLS.FILL;
    rotationOption.hidden = activeTool !== TOOLS.MOVE;

    if (shapeToolOptions) {
      shapeToolOptions.classList.toggle('is-hidden', activeTool !== TOOLS.SHAPE);
    }
    if (shapeFlyoutOpen && activeTool !== TOOLS.SHAPE) {
      setShapeFlyoutOpen(false);
    }
    for (const btn of shapeTypeButtons) {
      const active = btn.dataset.shapeType === state.shapeType;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    for (const btn of shapePaintModeButtons) {
      const active = btn.dataset.shapeMode === state.shapePaintMode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    if (shapeStrokeOptions) {
      shapeStrokeOptions.classList.toggle('is-hidden', state.shapePaintMode === 'fill');
    }
    if (Number.isFinite(state.shapeStrokeWidth)) {
      const strokeWidth = Math.round(state.shapeStrokeWidth);
      if (inputShapeStrokeWidth) inputShapeStrokeWidth.value = String(strokeWidth);
      if (inputShapeStrokeWidthNum) inputShapeStrokeWidthNum.value = String(strokeWidth);
    }
    if (inputShapeStrokeColor && typeof state.shapeStrokeColor === 'string') {
      inputShapeStrokeColor.value = state.shapeStrokeColor;
    }

    if (fillToolOptions) {
      fillToolOptions.classList.toggle('is-hidden', activeTool !== TOOLS.FILL);
    }
    if (Number.isFinite(state.fillTolerance)) {
      const fillTolerance = Math.round(state.fillTolerance);
      if (inputFillTolerance) inputFillTolerance.value = String(fillTolerance);
      if (inputFillToleranceNum) inputFillToleranceNum.value = String(fillTolerance);
    }

    if (sizeToolOptions) {
      sizeToolOptions.classList.toggle('is-hidden', !SIZE_TOOLS.has(activeTool));
    }
    if (Number.isFinite(state.brushSize)) {
      const brushSize = Math.round(state.brushSize);
      if (inputSize) inputSize.value = String(brushSize);
      if (inputSizeNum) inputSizeNum.value = String(brushSize);
    }

    if (blurToolOptions) {
      blurToolOptions.classList.toggle('is-hidden', activeTool !== TOOLS.BLUR);
    }
    if (Number.isFinite(state.blurStrength)) {
      const blurStrengthPct = Math.round(state.blurStrength * 100);
      if (inputBlurStrength) inputBlurStrength.value = String(blurStrengthPct);
      if (inputBlurStrengthNum) inputBlurStrengthNum.value = String(blurStrengthPct);
    }

    if (liquifyToolOptions) {
      liquifyToolOptions.classList.toggle('is-hidden', activeTool !== TOOLS.LIQUIFY);
    }
    if (Number.isFinite(state.liquifyStrength)) {
      const liquifyStrengthPct = Math.round(state.liquifyStrength * 100);
      if (inputLiquifyStrength) inputLiquifyStrength.value = String(liquifyStrengthPct);
      if (inputLiquifyStrengthNum) inputLiquifyStrengthNum.value = String(liquifyStrengthPct);
    }

    if (topbarTransformActions) {
      const showTransformActions = Boolean(
        state.transform && state.transform.active && state.transform.isDirty
      );
      topbarTransformActions.classList.toggle('is-hidden', !showTransformActions);
      if (topbarTransformReadout && showTransformActions) {
        const showAngle = moveHit === 'rotate' || (angle && !state.transform.isDragging);
        topbarTransformReadout.textContent = showAngle
          ? `${Math.round(angle * 180 / Math.PI)}°`
          : `${Math.round((state.transform.scale || 1) * 100)}%`;
      }
    }
    if (toolRailSelectionActions) {
      const hasSelection = Boolean(state.transform && state.transform.hasSelection);
      const isPlacingImage = Boolean(state.transform && state.transform.placingImage);
      const isTransformActive = Boolean(
        state.transform && state.transform.active && !isPlacingImage
      );
      const hasTargetPixels = Boolean(state.hasTransformTarget);
      const showSelectionActions =
        !isPlacingImage &&
        (hasSelection || (isMoveMode && hasTargetPixels) || isTransformActive);
      toolRailSelectionActions.classList.toggle('is-hidden', !showSelectionActions);
      toolRailSelectionActions.hidden = !showSelectionActions;

      const disableTargetOps = !hasTargetPixels;
      if (btnFlipHorizontal) btnFlipHorizontal.disabled = disableTargetOps;
      if (btnFlipVertical) btnFlipVertical.disabled = disableTargetOps;
      if (btnCopySelection) btnCopySelection.disabled = disableTargetOps;
      if (btnPasteSelection) {
        btnPasteSelection.disabled = !Boolean(state.clipboard && state.clipboard.canPaste);
      }
    }
    if (dockLayersBadge) {
      dockLayersBadge.textContent = String(state.layerCount);
      dockLayersBadge.classList.toggle('is-hidden', state.layerCount <= 1);
    }
  }

  function updateDiagnosticsUI(snapshot) {
    const vp = engine.viewport;
    diagBrowser.textContent = `${snapshot.browserInfo.browserName} (touch:${snapshot.browserInfo.maxTouchPoints})`;
    diagDpr.textContent = `${vp.dpr} (${Math.round(vp.viewportWidth)}×${Math.round(vp.viewportHeight)} CSS)`;

    const last = snapshot.lastEvent;
    if (last) {
      diagPointerType.textContent = `${last.pointerType} (id:${last.pointerId}, btn:${last.buttons})`;
      diagPressure.textContent = last.pressure.toFixed(3);
      diagTilt.textContent = `${last.tiltX.toFixed(1)}° / ${last.tiltY.toFixed(1)}°`;
      diagCoalesced.textContent = String(last.coalescedCount);
      diagCoords.textContent =
        last.canvasX !== null
          ? `(${last.canvasX.toFixed(1)}, ${last.canvasY.toFixed(1)})`
          : '-';
    } else {
      diagPointerType.textContent = '-';
      diagPressure.textContent = '-';
      diagTilt.textContent = '-';
      diagCoalesced.textContent = '-';
      diagCoords.textContent = '-';
    }

    if (diagPanel.classList.contains('is-hidden')) {
      return;
    }

    const entries = Object.values(snapshot.pointerStats);
    diagStatsTable.innerHTML = '';
    if (entries.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'diag-empty';
      empty.textContent = 'No strokes recorded';
      diagStatsTable.appendChild(empty);
    } else {
      for (const s of entries) {
        const card = document.createElement('div');
        card.className = 'diag-stat-card';
        card.textContent = engine.diagnostics.formatPointerStatSummary(s);
        diagStatsTable.appendChild(card);
      }
    }

    const logLines = [];
    for (const d of snapshot.dprHistory.slice(-5)) {
      logLines.push(`[DPR] ${d.dpr} (${d.viewportWidth}x${d.viewportHeight}) ${d.reason}`);
    }
    for (const ev of snapshot.recentEvents.slice(-12)) {
      if (ev.eventType.startsWith('interrupt:')) {
        logLines.push(`[Interrupt] ${ev.reason}`);
      } else {
        const xy = ev.canvasX !== null ? `(${ev.canvasX.toFixed(0)},${ev.canvasY.toFixed(0)})` : '';
        logLines.push(
          `[${ev.eventType}] ${ev.pointerType} p=${ev.pressure.toFixed(2)} tilt=(${ev.tiltX},${ev.tiltY}) c=${ev.coalescedCount} ${xy}`
        );
      }
    }
    diagLog.textContent = logLines.length > 0 ? logLines.join('\n') : '(Empty)';
  }

  // Wire buttons & inputs
  root.getElementById('view-in').addEventListener('click', () => engine.zoomIn());
  root.getElementById('view-out').addEventListener('click', () => engine.zoomOut());
  root.getElementById('view-actual').addEventListener('click', () => engine.resetZoom100());
  root.getElementById('view-fit').addEventListener('click', () => engine.fitToViewport());
  snapRotation.addEventListener('change', () => { engine.snapRotation = snapRotation.checked; });
  fillArea.addEventListener('click', () => {
    if (engine.tool === TOOLS.FILL && !activeSelectionMode) engine.fillSelectionWithColor();
  });
  eraserBrush.addEventListener('click', () => {
    if (!app.lassoTool?.hasSelection() || app.lassoTool.isTracing) return;
    app.lassoTool.deactivate();
    engine.setTool(TOOLS.ERASER);
  });

  for (const btn of toolButtons) {
    btn.addEventListener('click', () => {
      const tool = btn.dataset.tool;
      const selection = app.lassoTool;
      // The button acts on a completed selection. E always switches tools.
      if (tool === TOOLS.ERASER && selection?.hasSelection()) {
        if (!selection.isTracing) engine.deleteSelectionPixels();
        return;
      }
      if (tool === TOOLS.SHAPE) {
        const wasShape = !activeSelectionMode && engine.tool === TOOLS.SHAPE;
        selection?.deactivate();
        engine.setTool(TOOLS.SHAPE);
        setShapeFlyoutOpen(wasShape ? !shapeFlyoutOpen : true);
        return;
      }
      setShapeFlyoutOpen(false);
      selection?.deactivate();
      engine.setTool(tool);
    });
  }

  btnUndo.addEventListener('click', () => engine.undo());
  btnRedo.addEventListener('click', () => engine.redo());

  if (btnTransformApply) {
    btnTransformApply.addEventListener('click', () => engine.commitTransform());
  }
  if (btnTransformCancel) {
    btnTransformCancel.addEventListener('click', () => engine.cancelTransform());
  }
  if (btnFlipHorizontal) {
    btnFlipHorizontal.addEventListener('click', () => engine.flipHorizontal());
  }
  if (btnFlipVertical) {
    btnFlipVertical.addEventListener('click', () => engine.flipVertical());
  }
  if (btnCopySelection) {
    btnCopySelection.addEventListener('click', () => engine.copySelection());
  }
  if (btnPasteSelection) {
    btnPasteSelection.addEventListener('click', () => engine.pasteSelection());
  }

  // Only zoom changes show the percentage. Panning and resizing also emit viewport events.
  let lastZoom = engine.viewport.zoom;
  let zoomTimer = null;
  function hideZoomIndicator() {
    clearTimeout(zoomTimer);
    zoomTimer = null;
    zoomIndicator.hidden = true;
  }

  engine.on('document', () => {
    lastZoom = engine.viewport.zoom;
    setShapeFlyoutOpen(false);
    hideZoomIndicator();
  });
  engine.on('viewport', ({ zoom }) => {
    if (zoom === lastZoom) return;
    lastZoom = zoom;
    zoomIndicator.textContent = `${Math.round(zoom * 100)}%`;
    zoomIndicator.hidden = false;
    clearTimeout(zoomTimer);
    zoomTimer = setTimeout(hideZoomIndicator, 600);
  });

  inputPressureSize.addEventListener('change', () =>
    engine.setPressureAffectsSize(inputPressureSize.checked)
  );

  if (inputFillContiguous) {
    inputFillContiguous.addEventListener('change', () =>
      engine.setFillContiguous(inputFillContiguous.checked)
    );
  }

  for (const btn of shapeTypeButtons) {
    btn.addEventListener('click', () => {
      app.lassoTool?.deactivate();
      engine.setTool(TOOLS.SHAPE);
      engine.setShapeType(btn.dataset.shapeType);
      setShapeFlyoutOpen(false);
    });
  }

  const flyoutEventRoot = (doc && doc.body) || doc;
  const handleShapeFlyoutOutsidePointerDown = (e) => {
    if (!shapeFlyoutOpen) return;
    const target = e && e.target;
    if (target && typeof target.closest === 'function') {
      if (target.closest('#shape-type-flyout') || target.closest('#tool-shape')) {
        return;
      }
    }
    setShapeFlyoutOpen(false);
  };
  if (flyoutEventRoot && typeof flyoutEventRoot.addEventListener === 'function') {
    flyoutEventRoot.addEventListener('pointerdown', handleShapeFlyoutOutsidePointerDown);
  }
  const handleToolRailScroll = () => {
    if (shapeFlyoutOpen) {
      syncShapeFlyoutPosition();
    }
  };
  if (toolRailEl && typeof toolRailEl.addEventListener === 'function') {
    toolRailEl.addEventListener('scroll', handleToolRailScroll);
  }
  for (const btn of shapePaintModeButtons) {
    btn.addEventListener('click', () => {
      engine.setShapePaintMode(btn.dataset.shapeMode);
    });
  }
  if (inputShapeStrokeWidth) {
    inputShapeStrokeWidth.addEventListener('input', () =>
      engine.setShapeStrokeWidth(Number(inputShapeStrokeWidth.value))
    );
  }
  if (inputShapeStrokeWidthNum) {
    inputShapeStrokeWidthNum.addEventListener('change', () =>
      engine.setShapeStrokeWidth(Number(inputShapeStrokeWidthNum.value))
    );
  }
  if (inputShapeStrokeColor) {
    const onStrokeColorChange = () => engine.setShapeStrokeColor(inputShapeStrokeColor.value);
    inputShapeStrokeColor.addEventListener('input', onStrokeColorChange);
    inputShapeStrokeColor.addEventListener('change', onStrokeColorChange);
  }

  if (inputFillTolerance) {
    const onFillToleranceRange = () => engine.setFillTolerance(Number(inputFillTolerance.value));
    inputFillTolerance.addEventListener('input', onFillToleranceRange);
    inputFillTolerance.addEventListener('change', onFillToleranceRange);
  }
  if (inputFillToleranceNum) {
    inputFillToleranceNum.addEventListener('change', () => {
      const raw =
        inputFillToleranceNum.value === ''
          ? engine.fillTolerance
          : Number(inputFillToleranceNum.value);
      const next = Number.isFinite(raw)
        ? Math.round(clamp(raw, MIN_FILL_TOLERANCE, MAX_FILL_TOLERANCE))
        : Math.round(engine.fillTolerance);
      inputFillToleranceNum.value = String(next);
      engine.setFillTolerance(next);
    });
  }

  if (inputSize) {
    const onSizeRange = () => engine.setBrushSize(Number(inputSize.value));
    inputSize.addEventListener('input', onSizeRange);
    inputSize.addEventListener('change', onSizeRange);
  }
  if (inputSizeNum) {
    inputSizeNum.addEventListener('change', () => {
      const raw = inputSizeNum.value === '' ? engine.brushSize : Number(inputSizeNum.value);
      const next = Number.isFinite(raw)
        ? Math.round(clamp(raw, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE))
        : Math.round(engine.brushSize);
      inputSizeNum.value = String(next);
      engine.setBrushSize(next);
    });
  }

  if (inputBlurStrength) {
    inputBlurStrength.addEventListener('input', () =>
      engine.setBlurStrength(clamp(Number(inputBlurStrength.value), 5, 100) / 100)
    );
  }
  if (inputBlurStrengthNum) {
    inputBlurStrengthNum.addEventListener('change', () =>
      engine.setBlurStrength(clamp(Number(inputBlurStrengthNum.value), 5, 100) / 100)
    );
  }

  if (inputLiquifyStrength) {
    inputLiquifyStrength.addEventListener('input', () =>
      engine.setLiquifyStrength(clamp(Number(inputLiquifyStrength.value), 5, 100) / 100)
    );
  }
  if (inputLiquifyStrengthNum) {
    inputLiquifyStrengthNum.addEventListener('change', () =>
      engine.setLiquifyStrength(clamp(Number(inputLiquifyStrengthNum.value), 5, 100) / 100)
    );
  }

  // Diagnostics HUD controls
  function isDiagnosticsOpen() {
    return !diagPanel.classList.contains('is-hidden');
  }

  function setDiagnosticsOpen(open) {
    diagPanel.classList.toggle('is-hidden', !open);
    btnToggleDiag.classList.toggle('is-active', open);
    btnToggleDiag.setAttribute('aria-expanded', String(open));
    if (open) {
      updateDiagnosticsUI(engine.diagnostics.getSnapshot());
    }
  }

  btnToggleDiag.addEventListener('click', () => {
    setDiagnosticsOpen(diagPanel.classList.contains('is-hidden'));
  });

  if (btnDiagClose) {
    btnDiagClose.addEventListener('click', () => {
      setDiagnosticsOpen(false);
    });
  }

  // Responsive sidebar toggle & overlay drawer wiring
  let sidebarOpen = !isNarrowViewport();
  let sidebarUserToggled = false;
  let sidebarSyncRafId = null;
  let workspaceChrome = null;

  function scheduleViewportSync(reason) {
    if (typeof engine.syncViewportSize === 'function') {
      engine.syncViewportSize(reason);
    }
    if (typeof requestAnimationFrame === 'function') {
      if (sidebarSyncRafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(sidebarSyncRafId);
      }
      sidebarSyncRafId = requestAnimationFrame(() => {
        sidebarSyncRafId = null;
        if (typeof engine.syncViewportSize === 'function') {
          engine.syncViewportSize(reason);
        }
      });
    }
  }

  function setSidebarOpen(open, { reason = 'sidebar-toggle', syncViewport = true } = {}) {
    sidebarOpen = Boolean(open);
    if (appEl) {
      appEl.classList.toggle('is-sidebar-collapsed', !sidebarOpen);
    }
    if (sidebarEl) {
      sidebarEl.classList.toggle('is-collapsed', !sidebarOpen);
    }
    if (workspaceEl) {
      workspaceEl.classList.toggle('is-sidebar-open', sidebarOpen);
      workspaceEl.classList.toggle('is-sidebar-collapsed', !sidebarOpen);
    }
    if (sidebarBackdrop) {
      sidebarBackdrop.classList.toggle('is-hidden', !sidebarOpen);
    }
    if (workspaceChrome) {
      workspaceChrome.syncDockUi();
    }
    if (syncViewport) {
      scheduleViewportSync(reason);
    }
    return sidebarOpen;
  }

  function syncTopbarHeightVar() {
    if (!appEl || !topbarEl || !appEl.style || typeof appEl.style.setProperty !== 'function') {
      return;
    }
    const rect =
      typeof topbarEl.getBoundingClientRect === 'function'
        ? topbarEl.getBoundingClientRect()
        : null;
    if (rect && Number.isFinite(rect.height) && rect.height > 0) {
      appEl.style.setProperty('--topbar-height', `${Math.ceil(rect.height)}px`);
    }
  }

  function syncChromeLayoutVars() {
    syncTopbarHeightVar();
    if (shapeFlyoutOpen) {
      syncShapeFlyoutPosition();
    }
  }

  syncChromeLayoutVars();
  let chromeResizeObserver = null;
  if (typeof ResizeObserver !== 'undefined') {
    chromeResizeObserver = new ResizeObserver(() => {
      syncChromeLayoutVars();
    });
    if (topbarEl) chromeResizeObserver.observe(topbarEl);
    if (workspaceEl) chromeResizeObserver.observe(workspaceEl);
    if (toolRailEl) chromeResizeObserver.observe(toolRailEl);
  }
  const handleChromeWindowResize = () => {
    syncChromeLayoutVars();
  };
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('resize', handleChromeWindowResize);
  }

  setSidebarOpen(sidebarOpen, { reason: 'sidebar-init', syncViewport: false });

  // Studio Dock tabs controller
  workspaceChrome = createWorkspaceChrome({
    root,
    sidebarEl,
    studioDockEl,
    studioHeaderTitleEl,
    isSidebarOpen: () => sidebarOpen,
    setSidebarOpen: (open, opts) => {
      sidebarUserToggled = true;
      return setSidebarOpen(open, opts);
    },
    initialTab: STUDIO_TABS.ESSENTIALS,
  });

  if (sidebarBackdrop) {
    sidebarBackdrop.addEventListener('click', () => {
      sidebarUserToggled = true;
      setSidebarOpen(false, { reason: 'sidebar-backdrop' });
    });
  }

  let narrowMediaQuery = null;
  const handleNarrowMediaChange = (e) => {
    const matchesNarrow = Boolean(
      e && typeof e.matches === 'boolean' ? e.matches : isNarrowViewport()
    );
    if (!sidebarUserToggled) {
      setSidebarOpen(!matchesNarrow, { reason: 'responsive-breakpoint' });
    } else {
      scheduleViewportSync('responsive-breakpoint');
    }
  };
  if (typeof window !== 'undefined' && typeof window.matchMedia === 'function') {
    try {
      narrowMediaQuery = window.matchMedia(`(max-width: ${NARROW_SIDEBAR_BREAKPOINT_PX}px)`);
      if (typeof narrowMediaQuery.addEventListener === 'function') {
        narrowMediaQuery.addEventListener('change', handleNarrowMediaChange);
      } else if (typeof narrowMediaQuery.addListener === 'function') {
        narrowMediaQuery.addListener(handleNarrowMediaChange);
      }
    } catch {
      narrowMediaQuery = null;
    }
  }

  async function copyText(text, label) {
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        diagCopyFeedback.textContent = `Copied ${label}.`;
      } else {
        diagCopyFeedback.textContent = 'Clipboard API unavailable; printed to console.';
        console.log(text);
      }
    } catch {
      diagCopyFeedback.textContent = 'Copy failed; printed to console.';
      console.log(text);
    }
    setTimeout(() => {
      diagCopyFeedback.textContent = '';
    }, 3000);
  }

  btnDiagCopyMd.addEventListener('click', () => {
    copyText(engine.diagnostics.formatMarkdownReport(engine.viewport), 'Markdown report');
  });

  btnDiagCopyJson.addEventListener('click', () => {
    const payload = {
      viewport: engine.viewport,
      diagnostics: engine.diagnostics.getSnapshot(),
    };
    copyText(JSON.stringify(payload, null, 2), 'JSON data');
  });

  btnDiagReset.addEventListener('click', () => {
    engine.diagnostics.reset();
    engine.diagnostics.recordDprChange(
      engine.viewport.dpr,
      engine.viewport.viewportWidth,
      engine.viewport.viewportHeight,
      'reset'
    );
  });

  let projectMenu = null;
  let unconfirmedPreviewGuard = null;

  // Keyboard shortcuts
  function handleKeyDown(e) {
    const previewGuardOpen = Boolean(unconfirmedPreviewGuard && unconfirmedPreviewGuard.isOpen());
    const menuDialogOpen = Boolean(projectMenu && projectMenu.isAnyModalOpen());
    const focusInMenu = Boolean(
      doc &&
        doc.activeElement &&
        typeof doc.activeElement.closest === 'function' &&
        doc.activeElement.closest('#project-menu-view')
    );
    if (previewGuardOpen || menuDialogOpen || isTextInputFocused(doc, e.target) || focusInMenu) return;

    const mod = e.metaKey || e.ctrlKey;
    if (mod && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'c') {
      e.preventDefault();
      engine.copySelection();
      return;
    }
    if (mod && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'v') {
      e.preventDefault();
      engine.pasteSelection();
      return;
    }
    if (mod && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) engine.redo();
      else engine.undo();
      return;
    }
    if (mod && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      engine.redo();
      return;
    }

    if (e.code === 'Space') {
      e.preventDefault();
      if (!e.repeat) {
        engine.setSpacePan(true);
      }
      return;
    }

    // Photoshop Foreground Fill: Alt+Backspace / Option+Delete fills active selection (or entire canvas)
    if (e.altKey && !mod && (e.key === 'Backspace' || e.key === 'Delete')) {
      e.preventDefault();
      engine.fillSelectionWithColor();
      return;
    }

    // Photoshop Delete Selection Pixels: Delete / Backspace erases pixels inside active selection
    if (!mod && !e.altKey && (e.key === 'Backspace' || e.key === 'Delete')) {
      if (app.lassoTool && app.lassoTool.hasSelection()) {
        e.preventDefault();
        engine.deleteSelectionPixels();
      }
      return;
    }

    // Active Move / Transform confirm (Enter) & cancel (Escape) before other shortcuts
    if (!mod && !e.altKey && engine.hasActiveTransform()) {
      if (e.key === 'Enter') {
        e.preventDefault();
        engine.commitTransform();
        return;
      }
      if (e.key === 'Escape') {
        e.preventDefault();
        e._assetInkTransformHandled = true;
        engine.cancelTransform();
        return;
      }
    }

    if (!mod && !e.altKey && engine.hasActiveShapeDraft()) {
      if (e.key === 'Escape') {
        e.preventDefault();
        engine.cancelActiveShape();
        return;
      }
      if (e.key === 'Enter') {
        e.preventDefault();
        engine.commitActivePolygon();
        return;
      }
    }

    if (!mod && !e.altKey && shapeFlyoutOpen && e.key === 'Escape') {
      e.preventDefault();
      setShapeFlyoutOpen(false);
      return;
    }

    if (mod || e.altKey) return;

    switch (e.key.toLowerCase()) {
      case 'b':
        engine.setTool(TOOLS.BRUSH);
        break;
      case 'e':
        engine.setTool(TOOLS.ERASER);
        break;
      case 'g':
        engine.setTool(TOOLS.FILL);
        break;
      case 'i':
        engine.setTool(TOOLS.EYEDROPPER);
        break;
      case 'v':
        engine.setTool(TOOLS.MOVE);
        break;
      case 'u':
        engine.setTool(TOOLS.SHAPE);
        break;
      case 'r':
        engine.setTool(TOOLS.BLUR);
        break;
      case 'w':
        engine.setTool(TOOLS.LIQUIFY);
        break;
      case '[':
        engine.setBrushSize(engine.brushSize - 2);
        break;
      case ']':
        engine.setBrushSize(engine.brushSize + 2);
        break;
      case '=':
      case '+':
        engine.zoomIn();
        break;
      case '-':
        engine.zoomOut();
        break;
      case '0':
        engine.fitToViewport();
        break;
      case '1':
        engine.resetZoom100();
        break;
      default:
        break;
    }
  }

  function handleKeyUp(e) {
    if (e.code === 'Space') {
      engine.setSpacePan(false);
    }
  }

  window.addEventListener('keydown', handleKeyDown);
  window.addEventListener('keyup', handleKeyUp);

  // Sync UI on engine changes
  engine.on('state', updateUI);
  engine.on('diagnostics', updateDiagnosticsUI);
  updateUI(engine.getState());
  updateDiagnosticsUI(engine.diagnostics.getSnapshot());

  // Clean modular extension slots for #5, #6, #10/#12/#13, #14/#15
  const slots = Object.freeze({
    topbarStatus: root.getElementById('topbar-status-slot'),
    topbar: root.getElementById('topbar-ext-slot'),
    toolRail: root.getElementById('tool-rail-ext-slot'),
    layers: root.getElementById('layers-panel-slot'),
    palette: root.getElementById('palette-panel-slot'),
    generation: root.getElementById('generation-panel-slot'),
    reference: root.getElementById('reference-panel-slot'),
    export: root.getElementById('export-panel-slot'),
  });

  const layersPanel = createLayersPanel(engine);
  const palettePanel = createPalettePanel(engine, {
    includeGlobalPrompts: false,
    brushPanel: root.getElementById('brush-panel'),
  });
  const globalPromptPanel = createGlobalPromptPanel(engine);

  let unsubLassoTool = null;
  let unsubProjectSession = null;
  let unsubProjectSwitched = null;
  let unsubStudioBridge = null;
  let projectLibrary = null;
  let projectSession = null;
  let appDestroyed = false;
  let onBrandMenuClick = null;
  let titleEditor = null;
  let pendingRename = null;
  let renameErrorTimer;
  let onTopbarRetryClick = null;
  let onTopbarBackupClick = null;
  let onCanvasActivity = null;

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    diagnostics: engine.diagnostics,
    tooltip,
    slots,
    setDiagnosticsOpen,
    setSidebarOpen,
    isSidebarOpen: () => sidebarOpen,
    setStudioTab: (tab, opts) => workspaceChrome.setStudioTab(tab, opts),
    getStudioTab: () => workspaceChrome.getStudioTab(),
    /**
     * Mount a DOM panel into one of the named extension slots.
     */
    registerPanel(slotName, element) {
      const target = slots[slotName];
      if (!target) {
        throw new Error(`Unknown extension slot "${slotName}". Available: ${Object.keys(slots).join(', ')}`);
      }
      target.appendChild(element);
      return () => {
        if (element.parentNode === target) {
          target.removeChild(element);
        }
      };
    },
    destroy() {
      appDestroyed = true;
      unmountPlaceImage();
      unmountFinalRender();
      setShapeFlyoutOpen(false);
    hideZoomIndicator();
      if (sidebarSyncRafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(sidebarSyncRafId);
        sidebarSyncRafId = null;
      }
      if (chromeResizeObserver) {
        chromeResizeObserver.disconnect();
        chromeResizeObserver = null;
      }
      if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
        window.removeEventListener('resize', handleChromeWindowResize);
      }
      if (flyoutEventRoot && typeof flyoutEventRoot.removeEventListener === 'function') {
        flyoutEventRoot.removeEventListener('pointerdown', handleShapeFlyoutOutsidePointerDown);
      }
      if (toolRailEl && typeof toolRailEl.removeEventListener === 'function') {
        toolRailEl.removeEventListener('scroll', handleToolRailScroll);
      }
      if (narrowMediaQuery) {
        if (typeof narrowMediaQuery.removeEventListener === 'function') {
          narrowMediaQuery.removeEventListener('change', handleNarrowMediaChange);
        } else if (typeof narrowMediaQuery.removeListener === 'function') {
          narrowMediaQuery.removeListener(handleNarrowMediaChange);
        }
        narrowMediaQuery = null;
      }
      if (btnProjectMenu && onBrandMenuClick) {
        btnProjectMenu.removeEventListener('click', onBrandMenuClick);
      }
      titleEditor?.destroy();
      clearTimeout(renameErrorTimer);
      if (btnTopbarSaveRetry && onTopbarRetryClick) {
        btnTopbarSaveRetry.removeEventListener('click', onTopbarRetryClick);
      }
      if (btnTopbarSaveBackup && onTopbarBackupClick) {
        btnTopbarSaveBackup.removeEventListener('click', onTopbarBackupClick);
      }
      if (displayCanvas && onCanvasActivity) {
        displayCanvas.removeEventListener('pointerdown', onCanvasActivity);
      }
      if (unsubStudioBridge) {
        unsubStudioBridge();
        unsubStudioBridge = null;
      }
      if (unsubProjectSwitched) {
        unsubProjectSwitched();
        unsubProjectSwitched = null;
      }
      if (unsubProjectSession) {
        unsubProjectSession();
        unsubProjectSession = null;
      }
      if (projectMenu) {
        projectMenu.destroy();
        projectMenu = null;
      }
      if (unconfirmedPreviewGuard) {
        unconfirmedPreviewGuard.destroy();
        unconfirmedPreviewGuard = null;
      }
      if (projectSession) {
        projectSession.destroy();
        projectSession = null;
      }
      if (projectLibrary && !options.libraryStore) {
        projectLibrary.close();
      }
      projectLibrary = null;
      if (unsubLassoTool) {
        unsubLassoTool();
        unsubLassoTool = null;
      }
      engine.setSelectionController(null);
      engine.setSelectionMaskProvider(null);
      if (app.storage) {
        app.storage.destroy();
      }
      unbindPreviewActions();
      if (app.editor) {
        app.editor.destroy();
      }
      globalPromptPanel.destroy();
      palettePanel.destroy();
      layersPanel.destroy();
      workspaceChrome.destroy();
      tooltip.destroy();
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      engine.destroy();
    },
  };

  app.registerPanel('layers', layersPanel.element);
  app.registerPanel('palette', palettePanel.element);
  app.registerPanel('reference', globalPromptPanel.element);
  initEditorConnection(app, { root, ...(options.editorOptions || {}) });
  syncChromeLayoutVars();
  if (app.lassoTool) {
    engine.setSelectionController(app.lassoTool);
    if (typeof app.lassoTool.subscribe === 'function') {
      const eraser = root.getElementById('tool-eraser');
      const eraserDesc = eraser?.getAttribute('data-tooltip-desc');
      let erasesSelection = false;
      let lastHasSelection = false;
      unsubLassoTool = app.lassoTool.subscribe((lassoState) => {
        const hasSel = Boolean(lassoState && lassoState.hasSelection);
        eraserBrush.hidden = !hasSel;
        const label = hasSel ? 'Fill Selection' : 'Fill Layer';
        if (fillArea.textContent !== label) fillArea.textContent = label;
        if (eraser && hasSel !== erasesSelection) {
          erasesSelection = hasSel;
          setTooltipAttrs(eraser, {
            title: erasesSelection ? 'Erase Selection' : 'Eraser',
            desc: erasesSelection ? 'Clear selected pixels on this layer. For strokes, use Eraser Brush in Palette or press E.' : eraserDesc,
            shortcut: erasesSelection ? 'Del / ⌫' : 'E',
          });
        }
        const nextMode =
          lassoState && lassoState.active ? lassoState.mode || 'lasso' : null;
        if (nextMode !== activeSelectionMode || hasSel !== lastHasSelection) {
          activeSelectionMode = nextMode;
          lastHasSelection = hasSel;
          updateUI(engine.getState());
        }
      });
    }
  }
  initStorage(app, { root, mountPanels: false, ...(options.storageOptions || {}) });

  // --- Main Menu Project Library & GPU-Preserving Session Coordinator (Issue #93) ---
  projectLibrary =
    options.libraryStore ||
    new ProjectLibraryStore({
      ...(options.libraryAdapter ? { adapter: options.libraryAdapter } : {}),
      ...(options.now ? { now: () => new Date(options.now()) } : {}),
    });

  const initialView =
    options.initialView === WORKSPACE_VIEWS.EDITOR
      ? WORKSPACE_VIEWS.EDITOR
      : WORKSPACE_VIEWS.MENU;

  projectSession = new ProjectSessionCoordinator({
    libraryStore: projectLibrary,
    app,
    connectionManager: app.connectionManager,
    generationSettings: app.generationSettings,
    autoPreview: app.autoPreview,
    manualFinish: app.manualFinish,
    studioSession: options.studioSession || null,
    initialView,
    ...(options.decodePng ? { decodePng: options.decodePng } : {}),
    ...(options.autoSaveDebounceMs !== undefined
      ? { autoSaveDebounceMs: options.autoSaveDebounceMs }
      : {}),
    ...(options.autoSaveEnabled !== undefined
      ? { autoSaveEnabled: options.autoSaveEnabled }
      : {}),
    ...(options.now ? { now: options.now } : {}),
  });

  projectSession.attachActiveProject({
    id: null,
    name: 'Untitled Project',
    isDirty: false,
    view: initialView,
  });

  let scratchPersistPromise = null;
  let scratchSaving = false;
  let scratchSaveError = null;

  function resolveEffectiveSaveState(state) {
    if (!state) return state;
    if (!state.activeProjectId && scratchSaveError) {
      return {
        ...state,
        saveStatus: SAVE_STATUSES.FAILED,
        isDirty: true,
        lastSaveError: { ...scratchSaveError },
      };
    }
    if (!state.activeProjectId && scratchSaving) {
      return {
        ...state,
        saveStatus: SAVE_STATUSES.SAVING,
      };
    }
    return state;
  }

  function renderTopbarSaveUi(rawState) {
    const state = resolveEffectiveSaveState(rawState);
    if (!state) return;
    const projName = state.activeProjectName || 'Untitled Project';
    if (activeProjectNameEl && activeProjectNameEl.textContent !== projName) {
      activeProjectNameEl.textContent = projName;
    }
    const desc = describeSaveStatus(state);
    if (topbarSaveStatus) {
      topbarSaveStatus.classList.toggle('is-hidden', !desc.showRecovery);
    }
    if (topbarSavePill) {
      topbarSavePill.setAttribute('data-save-status', desc.status);
      // The library shows the error inline. The compact editor only has room for the status.
      if (desc.errorMessage) {
        topbarSavePill.setAttribute('data-tooltip-title', desc.errorMessage);
        topbarSavePill.setAttribute('aria-description', desc.errorMessage);
      } else {
        topbarSavePill.removeAttribute('data-tooltip-title');
        topbarSavePill.removeAttribute('aria-description');
      }
    }
    if (topbarSaveText) {
      topbarSaveText.textContent = desc.text;
    }
    if (btnTopbarSaveRetry) {
      btnTopbarSaveRetry.classList.toggle('is-hidden', !desc.showRecovery);
    }
    if (btnTopbarSaveBackup) {
      btnTopbarSaveBackup.classList.toggle('is-hidden', !desc.showRecovery);
    }
  }

  function syncAllSaveStatusUi() {
    if (appDestroyed || !projectSession) return;
    renderTopbarSaveUi(projectSession.getState());
    if (projectMenu && typeof projectMenu.syncSaveStatus === 'function') {
      projectMenu.syncSaveStatus();
    }
  }

  function ensureScratchProjectPersisted({ isRetry = false } = {}) {
    if (appDestroyed || !projectSession || projectSession.activeProjectId) {
      return Promise.resolve({ ok: true, skipped: true });
    }
    if (scratchPersistPromise) {
      return scratchPersistPromise;
    }
    if (!isRetry && scratchSaveError) {
      return Promise.resolve({
        ok: false,
        reason: 'save_failed',
        saveStatus: SAVE_STATUSES.FAILED,
        error: { ...scratchSaveError },
      });
    }
    if (!isRetry && (projectSession.view !== WORKSPACE_VIEWS.EDITOR || !projectSession.autoSaveEnabled)) {
      return Promise.resolve({ ok: true, skipped: true });
    }

    scratchSaving = true;
    scratchSaveError = null;
    syncAllSaveStatusUi();

    scratchPersistPromise = (async () => {
      try {
        const existing = await projectLibrary.listProjects();
        const used = new Set(existing.map((p) => String(p.name || '').trim().toLowerCase()));
        let resolvedName = 'Untitled Project';
        if (used.has(resolvedName.toLowerCase())) {
          for (let i = 2; i < 1000; i += 1) {
            const candidate = `Untitled Project ${i}`;
            if (!used.has(candidate.toLowerCase())) {
              resolvedName = candidate;
              break;
            }
          }
        }
        const projectData = serializeProject(app);
        const created = await projectLibrary.createProject({
          name: resolvedName,
          projectData,
          thumbnailDataUrl: projectSession.captureCurrentThumbnail() || null,
        });
        scratchSaving = false;
        scratchSaveError = null;
        if (appDestroyed || !projectSession) {
          return { ok: false, reason: 'destroyed' };
        }
        if (!projectSession.activeProjectId) {
          // Attach with isDirty: true so any edits made while createProject() awaited
          // IndexedDB I/O are guaranteed flushed and saveStatus reaches "saved".
          projectSession.attachActiveProject({
            id: created.id,
            name: created.name,
            isDirty: true,
            view: projectSession.view,
          });
          return projectSession.flushAutoSave({
            trigger: isRetry ? 'scratch_retry' : 'scratch_init',
          });
        }
        syncAllSaveStatusUi();
        return { ok: true, project: created };
      } catch (err) {
        scratchSaving = false;
        scratchSaveError = {
          code: (err && typeof err.code === 'string' && err.code) || 'AUTO_SAVE_FAILED',
          message:
            err && err.message ? String(err.message) : 'Failed to save project to browser storage.',
        };
        syncAllSaveStatusUi();
        return {
          ok: false,
          reason: 'save_failed',
          saveStatus: SAVE_STATUSES.FAILED,
          error: { ...scratchSaveError },
          canRetry: true,
          canExportBackup: true,
        };
      } finally {
        scratchPersistPromise = null;
      }
    })();
    return scratchPersistPromise;
  }

  function syncTopbarProjectUi(state) {
    if (!state) return;
    renderTopbarSaveUi(state);
    if (
      state.view === WORKSPACE_VIEWS.EDITOR &&
      state.isDirty &&
      !state.activeProjectId &&
      !scratchSaveError &&
      !scratchPersistPromise
    ) {
      void ensureScratchProjectPersisted();
    }
  }

  function retryActiveSave() {
    if (appDestroyed || !projectSession) {
      return Promise.resolve({ ok: false, reason: 'destroyed' });
    }
    if (!projectSession.activeProjectId) {
      return ensureScratchProjectPersisted({ isRetry: true });
    }
    return projectSession.retryAutoSave();
  }

  function exportActiveProjectBackup() {
    const runBackup = () => {
      const backup = projectSession.exportActiveProjectBackupJson({ pretty: true });
      if (typeof options.downloadImpl === 'function') {
        options.downloadImpl(backup.jsonText, backup.filename);
      } else {
        triggerJsonDownload(backup.jsonText, backup.filename, { doc });
      }
      return backup;
    };
    if (unconfirmedPreviewGuard && unconfirmedPreviewGuard.hasActionableUnconfirmed()) {
      return unconfirmedPreviewGuard
        .guardExport(null, runBackup, { reason: 'export_project' })
        .then((res) => (res.ok ? res.result : { ok: false, cancelled: res.status === 'cancelled', reason: res.reason }));
    }
    return runBackup();
  }

  async function renameTitle(nextName) {
    const error = root.getElementById('project-name-error');
    clearTimeout(renameErrorTimer);
    error.hidden = true;
    try {
      if (!projectSession.activeProjectId) {
        const result = await ensureScratchProjectPersisted({ isRetry: true });
        if (!result.ok || appDestroyed) return;
      }
      await projectSession.renameProject(projectSession.activeProjectId, nextName);
    } catch {
      if (appDestroyed) return;
      error.textContent = 'Could not rename project. Try again.';
      error.hidden = false;
      renameErrorTimer = setTimeout(() => { error.hidden = true; }, 4000);
    }
  }

  async function returnToProjectMenu() {
    if (appDestroyed || !projectSession) return { ok: false, reason: 'destroyed' };
    titleEditor?.commit();
    if (pendingRename) await pendingRename;
    if (appDestroyed) return { ok: false, reason: 'destroyed' };
    if (
      projectSession.view === WORKSPACE_VIEWS.EDITOR &&
      unconfirmedPreviewGuard &&
      unconfirmedPreviewGuard.hasActionableUnconfirmed()
    ) {
      const guardRes = await unconfirmedPreviewGuard.guardProjectLeave({
        reason: 'project_leave',
        action: () => ({ ok: true }),
      });
      if (!guardRes.ok) {
        return {
          ok: false,
          cancelled: guardRes.status === 'cancelled',
          reason: guardRes.reason || guardRes.status,
          error: guardRes.error || null,
          view: projectSession.view,
        };
      }
    }
    if (scratchPersistPromise) {
      await scratchPersistPromise;
    } else if (!projectSession.activeProjectId && projectSession.isDirty && !scratchSaveError) {
      await ensureScratchProjectPersisted();
    }
    setShapeFlyoutOpen(false);
    hideZoomIndicator();
    const res = await projectSession.returnToMenu({
      flushPendingAutoSave: true,
      skipUnconfirmedGuard: true,
    });
    syncAllSaveStatusUi();
    if (res && res.ok && projectMenu && projectMenu.element && typeof projectMenu.element.focus === 'function') {
      projectMenu.element.focus();
    }
    if (!projectSession.activeProjectId && scratchSaveError) {
      return {
        ...res,
        saveStatus: SAVE_STATUSES.FAILED,
        error: { ...scratchSaveError },
      };
    }
    return res;
  }

  function returnToEditor() {
    if (!projectSession) return { ok: false, reason: 'destroyed' };
    const res = projectSession.returnToEditor();
    if (res && res.ok) {
      syncChromeLayoutVars();
      scheduleViewportSync('return-to-editor');
    }
    return res;
  }

  async function stopSharedGpu() {
    const res = await projectSession.stopGpuSession({ reason: 'manual' });
    if (
      !options.studioSession &&
      app.editor &&
      app.editor.studioBridge &&
      app.editor.studioBridge.isAvailable()
    ) {
      app.editor.studioBridge.stop({ reason: 'manual' });
    }
    return res;
  }

  if (!options.studioSession && app.editor && app.editor.studioBridge) {
    unsubStudioBridge = app.editor.studioBridge.subscribe((snap) => {
      if (snap && projectSession) {
        projectSession.syncStudioSnapshot(snap);
      }
    });
  }

  unsubProjectSession = projectSession.subscribe((state) => {
    syncTopbarProjectUi(state);
  });

  unsubProjectSwitched = projectSession.on('project:switched', () => {
    titleEditor?.cancel();
    scratchSaving = false;
    scratchSaveError = null;
    syncAllSaveStatusUi();
    updateUI(engine.getState());
    syncChromeLayoutVars();
    scheduleViewportSync('project-switch');
  });

  onBrandMenuClick = () => {
    void returnToProjectMenu();
  };
  onTopbarRetryClick = () => {
    void retryActiveSave();
  };
  onTopbarBackupClick = () => {
    if (projectSession) {
      exportActiveProjectBackup();
    }
  };
  onCanvasActivity = () => {
    // Drawing prevents the browser's default focus change, so focusout need not fire.
    titleEditor?.commit();
    if (projectSession && projectSession.view === WORKSPACE_VIEWS.EDITOR) {
      projectSession.recordUserActivity('draw');
    }
  };

  if (btnProjectMenu) {
    btnProjectMenu.addEventListener('click', onBrandMenuClick);
  }
  if (activeProjectNameEl) {
    titleEditor = bindProjectNameEditor(activeProjectNameEl, {
      inputClass: 'project-title',
      onSave(nextName) {
        const save = renameTitle(nextName);
        pendingRename = save;
        save.finally(() => {
          if (pendingRename === save) pendingRename = null;
        });
      },
    });
  }
  if (btnTopbarSaveRetry) {
    btnTopbarSaveRetry.addEventListener('click', onTopbarRetryClick);
  }
  if (btnTopbarSaveBackup) {
    btnTopbarSaveBackup.addEventListener('click', onTopbarBackupClick);
  }
  if (displayCanvas) {
    displayCanvas.addEventListener('pointerdown', onCanvasActivity);
  }

  unconfirmedPreviewGuard = createUnconfirmedPreviewGuard({
    app,
    root,
    engine,
    layerStore: engine.layerStore,
    manualFinish: app.manualFinish,
    connectionManager: app.connectionManager,
    autoPreview: app.autoPreview,
    streamPreview: app.streamPreview,
    projectSession,
  });
  layersPanel.setPreviewGuard(unconfirmedPreviewGuard);
  projectSession.setUnconfirmedPreviewGuard(unconfirmedPreviewGuard);

  projectMenu = mountProjectMenuView({
    app,
    libraryStore: projectLibrary,
    coordinator: projectSession,
    container: projectMenuSlot,
    root,
    downloadImpl: options.downloadImpl || null,
    onStopGpu: stopSharedGpu,
    resolveSaveState: resolveEffectiveSaveState,
    onRetrySave: retryActiveSave,
  });

  syncTopbarProjectUi(projectSession.getState());

  app.projectLibrary = projectLibrary;
  app.projectSession = projectSession;
  app.projectMenu = projectMenu;
  app.unconfirmedPreviewGuard = unconfirmedPreviewGuard;
  app.deleteLayerWithGuard = (layerId = engine.layerStore.activeLayerId) =>
    unconfirmedPreviewGuard.guardLayerDelete(layerId, () => engine.deleteLayer(layerId));
  app.clearActiveLayerWithGuard = () =>
    unconfirmedPreviewGuard.guardLayerReset(engine.layerStore.activeLayerId, () =>
      engine.clearActiveLayer()
    );
  app.newDocumentWithGuard = (width, height) =>
    unconfirmedPreviewGuard.guardDocumentReset(() => engine.newDocument(width, height));
  app.openProjectMenu = returnToProjectMenu;
  app.returnToProjectMenu = returnToProjectMenu;
  app.returnToEditor = returnToEditor;
  app.exportActiveProjectBackup = exportActiveProjectBackup;
  app.stopSharedGpu = stopSharedGpu;
  const unbindPreviewActions = bindPreviewActions(app, root);
  const unmountFinalRender = mountFinalRender(app, root, options.exportOptions || {});
  const unmountPlaceImage = mountPlaceImage(app, root);

  return app;
}

if (typeof window !== 'undefined' && document.getElementById('display-canvas')) {
  const app = createAssetInkApp(document);
  window.AssetInk = app;
}
