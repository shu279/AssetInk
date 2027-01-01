/**
 * AssetInk Web Application Bootstrap (Issue #3 + Photoshop-style UI #59/#60/#61/#64)
 *
 * Exposes clean modular extension hooks on both the returned app handle and
 * window.AssetInk so downstream issues (#5 layers, #6 object palette & semantic masks,
 * #10/#12/#13 server connection & generation UI, #14/#15 save/load/export) can plug in
 * without modifying #3 core drawing logic.
 */

import { CanvasEngine, TOOLS } from './canvas/engine.js';
import { createLayersPanel } from './canvas/layersPanel.js';
import { createPalettePanel, createGlobalPromptPanel } from './canvas/palettePanel.js';
import { clamp, validateCanvasDimensions } from './canvas/coordinates.js';
import {
  initEditorConnection,
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
  SAVE_STATUSES,
} from './editor/index.js';
import { initStorage, serializeProject, triggerJsonDownload } from './storage/index.js';
import { ProjectLibraryStore } from './storage/projectLibraryStore.js';
import { createTooltipController, setTooltipAttrs } from './ui/tooltip.js';
import { createWorkspaceChrome, STUDIO_TABS } from './ui/workspaceChrome.js';
import { mountProjectMenuView, describeSaveStatus } from './ui/projectMenuView.js';

const QUICK_SWATCHES = [
  '#2B6CB0', // cobalt
  '#8B5A2B', // wood handle
  '#B0B8C1', // metal ornament
  '#65BBE9', // sky blue
  '#0F5474', // deep ocean
  '#FFFEF2', // cream highlight
  '#DC2626', // vermilion
  '#1F2937', // charcoal
];

const TOOL_LABELS = Object.freeze({
  [TOOLS.BRUSH]: 'Brush',
  [TOOLS.ERASER]: 'Eraser',
  [TOOLS.FILL]: 'Fill',
  [TOOLS.MOVE]: 'Move',
  [TOOLS.PAN]: 'Pan',
});

const NARROW_SIDEBAR_BREAKPOINT_PX = 960;

function isTextInputFocused(doc = document) {
  const el = doc && doc.activeElement;
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el.isContentEditable);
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
  const docBadge = root.getElementById('doc-badge');
  const layerBadge = root.getElementById('layer-badge');
  const statusChip = root.getElementById('canvas-status-chip');

  const btnNewCanvas = root.getElementById('btn-new-canvas');
  const btnUndo = root.getElementById('btn-undo');
  const btnRedo = root.getElementById('btn-redo');
  const undoCountEl = root.getElementById('undo-count');
  const redoCountEl = root.getElementById('redo-count');
  const btnClear = root.getElementById('btn-clear');

  const topbarColorBtn = root.getElementById('topbar-color-btn');
  const topbarColorSwatch = root.getElementById('topbar-color-swatch');
  const topbarToolName = root.getElementById('topbar-tool-name');
  const btnSizeDec = root.getElementById('btn-size-dec');
  const btnSizeInc = root.getElementById('btn-size-inc');
  const topbarSizeReadout = root.getElementById('topbar-size-readout');
  const topbarOpacityReadout = root.getElementById('topbar-opacity-readout');
  const topbarTransformActions = root.getElementById('topbar-transform-actions');
  const topbarTransformReadout = root.getElementById('topbar-transform-readout');
  const btnTransformApply = root.getElementById('btn-transform-apply');
  const btnTransformCancel = root.getElementById('btn-transform-cancel');

  const railSwatchBtn = root.getElementById('rail-swatch-btn');
  const railFgColor = root.getElementById('rail-fg-color');
  const railSizeIndicator = root.getElementById('rail-size-indicator');

  const btnZoomOut = root.getElementById('btn-zoom-out');
  const btnZoomReset = root.getElementById('btn-zoom-reset');
  const btnZoomIn = root.getElementById('btn-zoom-in');
  const btnZoomFit = root.getElementById('btn-zoom-fit');
  const btnToggleDiag = root.getElementById('btn-toggle-diagnostics');
  const btnToggleChrome = root.getElementById('btn-toggle-chrome');
  const btnToggleSidebar = root.getElementById('btn-toggle-sidebar');
  const btnRestoreUi = root.getElementById('btn-restore-ui');
  const btnStatusTabHint = root.getElementById('btn-status-tab-hint');

  const workspaceEl = typeof root.querySelector === 'function' ? root.querySelector('.workspace') : null;
  const sidebarEl =
    root.getElementById('inspector-sidebar') ||
    (typeof root.querySelector === 'function' ? root.querySelector('.sidebar') : null);
  const sidebarBackdrop = root.getElementById('sidebar-backdrop');
  const studioDockEl = root.getElementById('studio-dock-rail');
  const studioHeaderTitleEl = root.getElementById('studio-panel-header-title');
  const btnStudioCollapse = root.getElementById('btn-studio-collapse');
  const dockLayersBadge = root.getElementById('dock-layers-badge');
  let activeSelectionMode = null;

  const toolButtons = Array.from(root.querySelectorAll('.tool-btn[data-tool]'));

  const inputColor = root.getElementById('input-color');
  const colorHexLabel = root.getElementById('color-hex-label');
  const swatchesEl = root.getElementById('color-swatches');

  const inputSize = root.getElementById('input-size');
  const inputSizeNum = root.getElementById('input-size-num');
  const sizePreviewDot = root.getElementById('size-preview-dot');

  const inputOpacity = root.getElementById('input-opacity');
  const inputOpacityNum = root.getElementById('input-opacity-num');
  const inputPressureSize = root.getElementById('input-pressure-size');
  const inputFillTolerance = root.getElementById('input-fill-tolerance');
  const inputFillToleranceNum = root.getElementById('input-fill-tolerance-num');
  const inputFillContiguous = root.getElementById('input-fill-contiguous');

  // New canvas modal elements
  const newCanvasDialog = root.getElementById('new-canvas-dialog');
  const newCanvasForm = root.getElementById('new-canvas-form');
  const inputCanvasWidth = root.getElementById('input-canvas-width');
  const inputCanvasHeight = root.getElementById('input-canvas-height');
  const newCanvasError = root.getElementById('new-canvas-error');
  const btnCancelNewCanvas = root.getElementById('btn-cancel-new-canvas');
  const presetButtons = Array.from(root.querySelectorAll('.preset-btn'));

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

  // Build quick color swatches
  const swatchButtons = [];
  for (const hex of QUICK_SWATCHES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'swatch-btn';
    btn.style.backgroundColor = hex;
    btn.dataset.color = hex.toUpperCase();
    setTooltipAttrs(btn, {
      title: `Quick Color ${hex.toUpperCase()}`,
      desc: 'Click to set the active brush color',
      placement: 'top',
    });
    btn.addEventListener('click', () => {
      engine.setBrushColor(hex);
      if (engine.tool !== TOOLS.BRUSH && engine.tool !== TOOLS.FILL) {
        engine.setTool(TOOLS.BRUSH);
      }
    });
    swatchesEl.appendChild(btn);
    swatchButtons.push(btn);
  }

  function updateUI(state) {
    docBadge.textContent = `${state.canvasWidth} × ${state.canvasHeight} px`;
    const hiddenSuffix = state.activeLayerVisible ? '' : ' (Hidden)';
    const layerText = `${state.activeLayerName || state.activeLayerId} · ${state.activeLayerId} · rev ${state.activeEditRevision}${hiddenSuffix}`;
    layerBadge.textContent = layerText;
    setTooltipAttrs(layerBadge, {
      title: 'Active Layer',
      desc: layerText,
      placement: 'bottom',
    });

    btnUndo.disabled = !state.history.canUndo;
    btnRedo.disabled = !state.history.canRedo;
    const undoCount = state.history.undoCount;
    const redoCount = state.history.redoCount;

    if (undoCountEl) {
      undoCountEl.textContent = String(undoCount);
      undoCountEl.classList.toggle('is-hidden', undoCount <= 0);
    }
    if (redoCountEl) {
      redoCountEl.textContent = String(redoCount);
      redoCountEl.classList.toggle('is-hidden', redoCount <= 0);
    }
    setTooltipAttrs(btnUndo, {
      title: undoCount > 0 ? `Undo (${undoCount})` : 'Undo',
      desc: 'Revert the last stroke or committed generation',
      disabledDesc: 'No undo history available',
      shortcut: '⌘Z',
      placement: 'bottom',
    });
    setTooltipAttrs(btnRedo, {
      title: redoCount > 0 ? `Redo (${redoCount})` : 'Redo',
      desc: 'Re-apply the last undone action',
      disabledDesc: 'No redo history available',
      shortcut: '⇧⌘Z',
      placement: 'bottom',
    });

    btnZoomReset.textContent = `${Math.round(state.viewport.zoom * 100)}%`;

    for (const btn of toolButtons) {
      btn.classList.toggle('is-active', !activeSelectionMode && btn.dataset.tool === state.tool);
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
    displayCanvas.classList.toggle('cursor-move', isMoveMode && moveHit === 'move');
    displayCanvas.classList.toggle(
      'cursor-nwse',
      isMoveMode && (moveHit === 'nw' || moveHit === 'se')
    );
    displayCanvas.classList.toggle(
      'cursor-nesw',
      isMoveMode && (moveHit === 'ne' || moveHit === 'sw')
    );
    displayCanvas.classList.toggle('cursor-default', isMoveMode && !moveHit);

    const upperColor = state.brushColor.toUpperCase();
    if (inputColor.value.toUpperCase() !== upperColor) {
      inputColor.value = upperColor;
    }
    colorHexLabel.textContent = upperColor;
    for (const sb of swatchButtons) {
      sb.classList.toggle('is-selected', sb.dataset.color === upperColor);
    }

    const roundedSize = Math.round(state.brushSize);
    inputSize.value = String(roundedSize);
    inputSizeNum.value = String(roundedSize);
    const dotPx = clamp(state.brushSize, 4, 24);
    sizePreviewDot.style.width = `${dotPx}px`;
    sizePreviewDot.style.height = `${dotPx}px`;
    sizePreviewDot.style.backgroundColor = state.tool === TOOLS.ERASER ? '#dc2626' : state.brushColor;

    const opacityPct = Math.round(state.brushOpacity * 100);
    inputOpacity.value = String(opacityPct);
    inputOpacityNum.value = String(opacityPct);
    inputPressureSize.checked = state.pressureAffectsSize;

    const fillTol = Math.round(state.fillTolerance);
    if (inputFillTolerance) {
      inputFillTolerance.value = String(fillTol);
    }
    if (inputFillToleranceNum) {
      inputFillToleranceNum.value = String(fillTol);
    }
    if (inputFillContiguous) {
      inputFillContiguous.checked = Boolean(state.fillContiguous);
    }

    // Sync Photoshop top options bar, left rail swatch, & studio dock layer count
    if (topbarColorSwatch) {
      topbarColorSwatch.classList.toggle('is-lasso', activeSelectionMode === 'lasso');
      topbarColorSwatch.classList.toggle('is-rect', activeSelectionMode === 'rect');
      topbarColorSwatch.classList.toggle(
        'is-move',
        !activeSelectionMode && state.tool === TOOLS.MOVE
      );
      topbarColorSwatch.style.backgroundColor =
        activeSelectionMode || state.tool === TOOLS.MOVE
          ? 'transparent'
          : state.tool === TOOLS.ERASER
            ? '#dc2626'
            : state.brushColor;
    }
    if (topbarTransformActions) {
      const showTransformActions = Boolean(
        state.transform && state.transform.active && state.transform.isDirty
      );
      topbarTransformActions.classList.toggle('is-hidden', !showTransformActions);
      if (topbarTransformReadout && showTransformActions) {
        topbarTransformReadout.textContent = `${Math.round((state.transform.scale || 1) * 100)}%`;
      }
    }
    if (topbarToolName) {
      topbarToolName.textContent =
        activeSelectionMode === 'rect'
          ? 'Rect'
          : activeSelectionMode === 'lasso'
            ? 'Lasso'
            : TOOL_LABELS[state.tool] || 'Brush';
    }
    if (dockLayersBadge) {
      dockLayersBadge.textContent = String(state.layerCount);
      dockLayersBadge.classList.toggle('is-hidden', state.layerCount <= 1);
    }
    if (topbarSizeReadout) {
      topbarSizeReadout.textContent = `${roundedSize}px`;
    }
    if (topbarOpacityReadout) {
      topbarOpacityReadout.textContent = `${opacityPct}%`;
    }
    if (railFgColor) {
      railFgColor.style.backgroundColor = state.brushColor;
    }
    if (railSwatchBtn) {
      setTooltipAttrs(railSwatchBtn, {
        title: `Foreground Color (${upperColor})`,
        desc: 'Click to open color settings in the Paint & Palette panel',
        placement: 'right',
      });
    }
    if (railSizeIndicator) {
      railSizeIndicator.textContent = `${roundedSize}`;
    }

    const last = engine.diagnostics.lastEvent;
    const coordStr =
      last && last.canvasX !== null
        ? `${last.canvasX.toFixed(1)}, ${last.canvasY.toFixed(1)}`
        : '- , -';
    const typeStr = last ? last.pointerType : '-';
    statusChip.textContent = `Pos: (${coordStr}) · Input: ${typeStr} · DPR: ${state.viewport.dpr}`;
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

    // Update status chip coordinate readout even when diagnostics panel is collapsed.
    const state = engine.getState();
    const coordStr =
      last && last.canvasX !== null
        ? `${last.canvasX.toFixed(1)}, ${last.canvasY.toFixed(1)}`
        : '- , -';
    statusChip.textContent = `Pos: (${coordStr}) · Input: ${last ? last.pointerType : '-'} · DPR: ${state.viewport.dpr}`;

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
  for (const btn of toolButtons) {
    btn.addEventListener('click', () => engine.setTool(btn.dataset.tool));
  }

  btnUndo.addEventListener('click', () => engine.undo());
  btnRedo.addEventListener('click', () => engine.redo());
  btnClear.addEventListener('click', () => engine.clearActiveLayer());

  if (btnSizeDec) {
    btnSizeDec.addEventListener('click', () => engine.setBrushSize(engine.brushSize - 2));
  }
  if (btnSizeInc) {
    btnSizeInc.addEventListener('click', () => engine.setBrushSize(engine.brushSize + 2));
  }
  if (btnTransformApply) {
    btnTransformApply.addEventListener('click', () => engine.commitTransform());
  }
  if (btnTransformCancel) {
    btnTransformCancel.addEventListener('click', () => engine.cancelTransform());
  }

  btnZoomOut.addEventListener('click', () => engine.zoomOut());
  btnZoomReset.addEventListener('click', () => engine.resetZoom100());
  btnZoomIn.addEventListener('click', () => engine.zoomIn());
  btnZoomFit.addEventListener('click', () => engine.fitToViewport());

  inputColor.addEventListener('input', () => engine.setBrushColor(inputColor.value));

  inputSize.addEventListener('input', () => engine.setBrushSize(Number(inputSize.value)));
  inputSizeNum.addEventListener('change', () => engine.setBrushSize(Number(inputSizeNum.value)));

  inputOpacity.addEventListener('input', () => engine.setBrushOpacity(Number(inputOpacity.value) / 100));
  inputOpacityNum.addEventListener('change', () =>
    engine.setBrushOpacity(clamp(Number(inputOpacityNum.value), 1, 100) / 100)
  );

  inputPressureSize.addEventListener('change', () =>
    engine.setPressureAffectsSize(inputPressureSize.checked)
  );

  if (inputFillTolerance) {
    inputFillTolerance.addEventListener('input', () =>
      engine.setFillTolerance(Number(inputFillTolerance.value))
    );
  }
  if (inputFillToleranceNum) {
    inputFillToleranceNum.addEventListener('change', () =>
      engine.setFillTolerance(Number(inputFillToleranceNum.value))
    );
  }
  if (inputFillContiguous) {
    inputFillContiguous.addEventListener('change', () =>
      engine.setFillContiguous(inputFillContiguous.checked)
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
    if (btnToggleSidebar) {
      btnToggleSidebar.classList.toggle('is-active', sidebarOpen);
      btnToggleSidebar.setAttribute('aria-expanded', String(sidebarOpen));
    }
    if (workspaceChrome) {
      workspaceChrome.syncDockUi();
    }
    if (syncViewport) {
      scheduleViewportSync(reason);
    }
    return sidebarOpen;
  }

  setSidebarOpen(sidebarOpen, { reason: 'sidebar-init', syncViewport: false });

  // Workspace chrome (Tab / Shift+Tab toggle + Studio Dock tabs)
  workspaceChrome = createWorkspaceChrome({
    root,
    appEl,
    sidebarEl,
    studioDockEl,
    studioHeaderTitleEl,
    btnStudioCollapse,
    btnToggleChrome,
    btnRestoreUi,
    btnStatusTabHint,
    isSidebarOpen: () => sidebarOpen,
    setSidebarOpen: (open, opts) => {
      sidebarUserToggled = true;
      return setSidebarOpen(open, opts);
    },
    isDiagnosticsOpen,
    setDiagnosticsOpen,
    onViewportChange: (reason) => scheduleViewportSync(reason),
    tooltip,
    initialTab: STUDIO_TABS.ESSENTIALS,
  });

  const openBrushColorPanel = () => {
    workspaceChrome.setStudioTab(STUDIO_TABS.ESSENTIALS, {
      openSidebar: true,
      toggleIfSame: false,
      reason: 'swatch-click',
    });
    if (inputColor && typeof inputColor.focus === 'function') {
      inputColor.focus();
    }
  };
  if (topbarColorBtn) {
    topbarColorBtn.addEventListener('click', openBrushColorPanel);
  }
  if (railSwatchBtn) {
    railSwatchBtn.addEventListener('click', openBrushColorPanel);
  }

  if (btnToggleSidebar) {
    btnToggleSidebar.addEventListener('click', () => {
      sidebarUserToggled = true;
      if (workspaceChrome.isChromeHidden()) {
        workspaceChrome.setChromeHidden(false, { reason: 'sidebar-button-restore', syncViewport: false });
        setSidebarOpen(true, { reason: 'sidebar-toggle' });
        return;
      }
      setSidebarOpen(!sidebarOpen, { reason: 'sidebar-toggle' });
    });
  }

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

  // New canvas modal
  const openNewCanvasDialog = () => {
    inputCanvasWidth.value = String(engine.layerStore.width);
    inputCanvasHeight.value = String(engine.layerStore.height);
    newCanvasError.textContent = '';
    if (typeof newCanvasDialog.showModal === 'function') {
      newCanvasDialog.showModal();
    } else {
      newCanvasDialog.setAttribute('open', 'open');
    }
  };

  btnNewCanvas.addEventListener('click', openNewCanvasDialog);
  if (docBadge) {
    docBadge.addEventListener('click', openNewCanvasDialog);
  }

  btnCancelNewCanvas.addEventListener('click', () => {
    if (typeof newCanvasDialog.close === 'function') {
      newCanvasDialog.close();
    } else {
      newCanvasDialog.removeAttribute('open');
    }
  });

  for (const pb of presetButtons) {
    pb.addEventListener('click', () => {
      inputCanvasWidth.value = pb.dataset.w;
      inputCanvasHeight.value = pb.dataset.h;
      newCanvasError.textContent = '';
    });
  }

  newCanvasForm.addEventListener('submit', (e) => {
    e.preventDefault();
    try {
      const dims = validateCanvasDimensions(
        Number(inputCanvasWidth.value),
        Number(inputCanvasHeight.value)
      );
      engine.newDocument(dims.width, dims.height);
      newCanvasError.textContent = '';
      if (typeof newCanvasDialog.close === 'function') {
        newCanvasDialog.close();
      } else {
        newCanvasDialog.removeAttribute('open');
      }
    } catch (err) {
      newCanvasError.textContent = err.message;
    }
  });

  let projectMenu = null;

  // Keyboard shortcuts
  function handleKeyDown(e) {
    const menuDialogOpen = Boolean(projectMenu && projectMenu.isAnyModalOpen());
    const focusInMenu = Boolean(
      doc &&
        doc.activeElement &&
        typeof doc.activeElement.closest === 'function' &&
        doc.activeElement.closest('#project-menu-view')
    );
    if (newCanvasDialog.open || menuDialogOpen || isTextInputFocused(doc) || focusInMenu) return;

    const mod = e.metaKey || e.ctrlKey;

    // Photoshop workspace toggle: Tab (all panels) / Shift+Tab (right studio panels only)
    if (e.key === 'Tab' && !mod && !e.altKey) {
      e.preventDefault();
      if (e.shiftKey) {
        workspaceChrome.handleShiftTabToggle();
      } else {
        workspaceChrome.toggleChromeHidden({ reason: 'tab-key' });
      }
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
      case 'v':
        engine.setTool(TOOLS.MOVE);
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
    topbar: root.getElementById('topbar-ext-slot'),
    toolRail: root.getElementById('tool-rail-ext-slot'),
    layers: root.getElementById('layers-panel-slot'),
    palette: root.getElementById('palette-panel-slot'),
    generation: root.getElementById('generation-panel-slot'),
    reference: root.getElementById('reference-panel-slot'),
    storage: root.getElementById('storage-panel-slot'),
  });

  const layersPanel = createLayersPanel(engine);
  const palettePanel = createPalettePanel(engine, { includeGlobalPrompts: false });
  const globalPromptPanel = createGlobalPromptPanel(engine);

  let unsubLassoTool = null;
  let unsubProjectSession = null;
  let unsubProjectSwitched = null;
  let unsubStudioBridge = null;
  let projectLibrary = null;
  let projectSession = null;
  let appDestroyed = false;
  let onBrandMenuClick = null;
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
    setChromeHidden: (hidden, opts) => workspaceChrome.setChromeHidden(hidden, opts),
    toggleChromeHidden: (opts) => workspaceChrome.toggleChromeHidden(opts),
    isChromeHidden: () => workspaceChrome.isChromeHidden(),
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
      if (sidebarSyncRafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(sidebarSyncRafId);
        sidebarSyncRafId = null;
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
      if (activeProjectNameEl && onBrandMenuClick) {
        activeProjectNameEl.removeEventListener('click', onBrandMenuClick);
      }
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
  if (app.lassoTool) {
    engine.setSelectionController(app.lassoTool);
    if (typeof app.lassoTool.subscribe === 'function') {
      unsubLassoTool = app.lassoTool.subscribe((lassoState) => {
        const nextMode =
          lassoState && lassoState.active ? lassoState.mode || 'lasso' : null;
        if (nextMode !== activeSelectionMode) {
          activeSelectionMode = nextMode;
          updateUI(engine.getState());
        }
      });
    }
  }
  initStorage(app, { root, ...(options.storageOptions || {}) });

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
    if (activeProjectNameEl) {
      activeProjectNameEl.textContent = projName;
    }
    const desc = describeSaveStatus(state);
    if (topbarSaveStatus) {
      topbarSaveStatus.className = `save-status-group ${desc.cls}`;
    }
    if (topbarSavePill) {
      topbarSavePill.className = `save-status-pill ${desc.cls}`;
      topbarSavePill.setAttribute('data-save-status', desc.status);
      setTooltipAttrs(topbarSavePill, {
        title: desc.tooltipTitle,
        desc: desc.tooltipDesc,
        placement: 'bottom',
      });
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
          thumbnailDataUrl: projectSession._captureCurrentThumbnail() || null,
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
    const backup = projectSession.exportActiveProjectBackupJson({ pretty: true });
    if (typeof options.downloadImpl === 'function') {
      options.downloadImpl(backup.jsonText, backup.filename);
    } else {
      triggerJsonDownload(backup.jsonText, backup.filename, { doc });
    }
    return backup;
  }

  async function returnToProjectMenu() {
    if (appDestroyed || !projectSession) return { ok: false, reason: 'destroyed' };
    if (scratchPersistPromise) {
      await scratchPersistPromise;
    } else if (!projectSession.activeProjectId && projectSession.isDirty && !scratchSaveError) {
      await ensureScratchProjectPersisted();
    }
    const res = await projectSession.returnToMenu({ flushPendingAutoSave: true });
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

  unsubProjectSwitched = projectSession.on('project:switched', ({ projectName } = {}) => {
    scratchSaving = false;
    scratchSaveError = null;
    if (app.storage && app.storage.panel && app.storage.panel.inputProjectName && projectName) {
      app.storage.panel.inputProjectName.value = projectName;
    }
    syncAllSaveStatusUi();
    updateUI(engine.getState());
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
    if (projectSession && projectSession.view === WORKSPACE_VIEWS.EDITOR) {
      projectSession.recordUserActivity('draw');
    }
  };

  if (btnProjectMenu) {
    btnProjectMenu.addEventListener('click', onBrandMenuClick);
  }
  if (activeProjectNameEl) {
    activeProjectNameEl.addEventListener('click', onBrandMenuClick);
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
    onOpenServerSettings: () => {
      returnToEditor();
      workspaceChrome.setStudioTab(STUDIO_TABS.AI, {
        openSidebar: true,
        toggleIfSame: false,
        reason: 'menu-server-settings',
      });
    },
  });

  syncTopbarProjectUi(projectSession.getState());

  app.projectLibrary = projectLibrary;
  app.projectSession = projectSession;
  app.projectMenu = projectMenu;
  app.openProjectMenu = returnToProjectMenu;
  app.returnToProjectMenu = returnToProjectMenu;
  app.returnToEditor = returnToEditor;
  app.exportActiveProjectBackup = exportActiveProjectBackup;
  app.stopSharedGpu = stopSharedGpu;

  return app;
}

if (typeof window !== 'undefined' && document.getElementById('display-canvas')) {
  const app = createAssetInkApp(document);
  window.AssetInk = app;
}
