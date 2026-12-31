/**
 * AssetInk Web Application Bootstrap (Issue #3)
 *
 * Exposes clean modular extension hooks on both the returned app handle and
 * window.AssetInk so downstream issues (#5 layers, #6 object palette & semantic masks,
 * #10/#12/#13 server connection & generation UI, #14/#15 save/load/export) can plug in
 * without modifying #3 core drawing logic.
 */

import { CanvasEngine, TOOLS } from './canvas/engine.js';
import { createLayersPanel } from './canvas/layersPanel.js';
import { createPalettePanel } from './canvas/palettePanel.js';
import { clamp, validateCanvasDimensions } from './canvas/coordinates.js';
import { initEditorConnection } from './editor/index.js';
import { initStorage } from './storage/index.js';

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

const NARROW_SIDEBAR_BREAKPOINT_PX = 960;

function isTextInputFocused() {
  const el = document.activeElement;
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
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

export function createAssetInkApp(root = document) {
  const displayCanvas = root.getElementById('display-canvas');
  const viewportElement = root.getElementById('canvas-viewport');

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width: 512,
    height: 512,
  });

  // UI elements
  const docBadge = root.getElementById('doc-badge');
  const layerBadge = root.getElementById('layer-badge');
  const statusChip = root.getElementById('canvas-status-chip');

  const btnNewCanvas = root.getElementById('btn-new-canvas');
  const btnUndo = root.getElementById('btn-undo');
  const btnRedo = root.getElementById('btn-redo');
  const btnClear = root.getElementById('btn-clear');

  const btnZoomOut = root.getElementById('btn-zoom-out');
  const btnZoomReset = root.getElementById('btn-zoom-reset');
  const btnZoomIn = root.getElementById('btn-zoom-in');
  const btnZoomFit = root.getElementById('btn-zoom-fit');
  const btnToggleDiag = root.getElementById('btn-toggle-diagnostics');
  const btnToggleSidebar = root.getElementById('btn-toggle-sidebar');

  const workspaceEl = typeof root.querySelector === 'function' ? root.querySelector('.workspace') : null;
  const sidebarEl =
    root.getElementById('inspector-sidebar') ||
    (typeof root.querySelector === 'function' ? root.querySelector('.sidebar') : null);
  const sidebarBackdrop = root.getElementById('sidebar-backdrop');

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
    btn.title = hex;
    btn.dataset.color = hex.toUpperCase();
    btn.addEventListener('click', () => {
      engine.setBrushColor(hex);
      if (engine.tool !== TOOLS.BRUSH) {
        engine.setTool(TOOLS.BRUSH);
      }
    });
    swatchesEl.appendChild(btn);
    swatchButtons.push(btn);
  }

  function updateUI(state) {
    docBadge.textContent = `${state.canvasWidth} × ${state.canvasHeight} px`;
    const hiddenSuffix = state.activeLayerVisible ? '' : ' (非表示)';
    layerBadge.textContent = `${state.activeLayerName || state.activeLayerId} · ${state.activeLayerId} · rev ${state.activeEditRevision}${hiddenSuffix}`;
    layerBadge.title = layerBadge.textContent;

    btnUndo.disabled = !state.history.canUndo;
    btnRedo.disabled = !state.history.canRedo;
    btnUndo.textContent = state.history.undoCount > 0 ? `元に戻す (${state.history.undoCount})` : '元に戻す';
    btnRedo.textContent = state.history.redoCount > 0 ? `やり直す (${state.history.redoCount})` : 'やり直す';

    btnZoomReset.textContent = `${Math.round(state.viewport.zoom * 100)}%`;

    for (const btn of toolButtons) {
      btn.classList.toggle('is-active', btn.dataset.tool === state.tool);
    }

    const isPanCursor = state.tool === TOOLS.PAN || state.spacePan;
    displayCanvas.classList.toggle('cursor-pan', isPanCursor);

    const upperColor = state.brushColor.toUpperCase();
    if (inputColor.value.toUpperCase() !== upperColor) {
      inputColor.value = upperColor;
    }
    colorHexLabel.textContent = upperColor;
    for (const sb of swatchButtons) {
      sb.classList.toggle('is-selected', sb.dataset.color === upperColor);
    }

    inputSize.value = String(Math.round(state.brushSize));
    inputSizeNum.value = String(Math.round(state.brushSize));
    const dotPx = clamp(state.brushSize, 4, 24);
    sizePreviewDot.style.width = `${dotPx}px`;
    sizePreviewDot.style.height = `${dotPx}px`;
    sizePreviewDot.style.backgroundColor = state.tool === TOOLS.ERASER ? '#f87171' : state.brushColor;

    const opacityPct = Math.round(state.brushOpacity * 100);
    inputOpacity.value = String(opacityPct);
    inputOpacityNum.value = String(opacityPct);
    inputPressureSize.checked = state.pressureAffectsSize;

    const last = engine.diagnostics.lastEvent;
    const coordStr =
      last && last.canvasX !== null
        ? `${last.canvasX.toFixed(1)}, ${last.canvasY.toFixed(1)}`
        : '- , -';
    const typeStr = last ? last.pointerType : '-';
    statusChip.textContent = `座標: (${coordStr}) · 入力: ${typeStr} · DPR: ${state.viewport.dpr} · Space+ドラッグで移動`;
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
    statusChip.textContent = `座標: (${coordStr}) · 入力: ${last ? last.pointerType : '-'} · DPR: ${state.viewport.dpr} · Space+ドラッグで移動`;

    if (diagPanel.classList.contains('is-hidden')) {
      return;
    }

    const entries = Object.values(snapshot.pointerStats);
    diagStatsTable.innerHTML = '';
    if (entries.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'diag-empty';
      empty.textContent = 'キャンバスに線を描くと記録されます。';
      diagStatsTable.appendChild(empty);
    } else {
      const fmtRange = (r, digits) =>
        r.samples === 0
          ? '-'
          : `${r.min.toFixed(digits)}..${r.max.toFixed(digits)} [${r.varies ? '変化あり' : '一定'}]`;
      for (const s of entries) {
        const card = document.createElement('div');
        card.className = 'diag-stat-card';
        card.textContent = [
          `type: ${s.pointerType}  (down:${s.downCount} move:${s.moveCount} up:${s.upCount} cancel:${s.cancelCount})`,
          `pressure: ${fmtRange(s.pressure, 3)}`,
          `tiltX: ${fmtRange(s.tiltX, 1)}  tiltY: ${fmtRange(s.tiltY, 1)}  coalescedMax: ${s.maxCoalesced}`,
        ].join('\n');
        diagStatsTable.appendChild(card);
      }
    }

    const logLines = [];
    for (const d of snapshot.dprHistory.slice(-5)) {
      logLines.push(`[DPR] ${d.dpr} (${d.viewportWidth}x${d.viewportHeight}) ${d.reason}`);
    }
    for (const ev of snapshot.recentEvents.slice(-12)) {
      if (ev.eventType.startsWith('interrupt:')) {
        logLines.push(`[中断] ${ev.reason}`);
      } else {
        const xy = ev.canvasX !== null ? `(${ev.canvasX.toFixed(0)},${ev.canvasY.toFixed(0)})` : '';
        logLines.push(
          `[${ev.eventType}] ${ev.pointerType} p=${ev.pressure.toFixed(2)} tilt=(${ev.tiltX},${ev.tiltY}) c=${ev.coalescedCount} ${xy}`
        );
      }
    }
    diagLog.textContent = logLines.length > 0 ? logLines.join('\n') : '(まだイベントはありません)';
  }

  // Wire buttons & inputs
  for (const btn of toolButtons) {
    btn.addEventListener('click', () => engine.setTool(btn.dataset.tool));
  }

  btnUndo.addEventListener('click', () => engine.undo());
  btnRedo.addEventListener('click', () => engine.redo());
  btnClear.addEventListener('click', () => engine.clearActiveLayer());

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

  // Diagnostics HUD controls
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
    if (syncViewport) {
      scheduleViewportSync(reason);
    }
    return sidebarOpen;
  }

  setSidebarOpen(sidebarOpen, { reason: 'sidebar-init', syncViewport: false });

  if (btnToggleSidebar) {
    btnToggleSidebar.addEventListener('click', () => {
      sidebarUserToggled = true;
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
        diagCopyFeedback.textContent = `${label}をコピーしました。`;
      } else {
        diagCopyFeedback.textContent = 'クリップボードAPIが利用できません。コンソールに出力しました。';
        console.log(text);
      }
    } catch {
      diagCopyFeedback.textContent = 'コピーに失敗しました。コンソールに出力しました。';
      console.log(text);
    }
    setTimeout(() => {
      diagCopyFeedback.textContent = '';
    }, 3000);
  }

  btnDiagCopyMd.addEventListener('click', () => {
    copyText(engine.diagnostics.formatMarkdownReport(engine.viewport), 'Markdownレポート');
  });

  btnDiagCopyJson.addEventListener('click', () => {
    const payload = {
      viewport: engine.viewport,
      diagnostics: engine.diagnostics.getSnapshot(),
    };
    copyText(JSON.stringify(payload, null, 2), 'JSONデータ');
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
  btnNewCanvas.addEventListener('click', () => {
    inputCanvasWidth.value = String(engine.layerStore.width);
    inputCanvasHeight.value = String(engine.layerStore.height);
    newCanvasError.textContent = '';
    if (typeof newCanvasDialog.showModal === 'function') {
      newCanvasDialog.showModal();
    } else {
      newCanvasDialog.setAttribute('open', 'open');
    }
  });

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

  // Keyboard shortcuts
  function handleKeyDown(e) {
    if (newCanvasDialog.open || isTextInputFocused()) return;

    const mod = e.metaKey || e.ctrlKey;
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

    if (mod || e.altKey) return;

    switch (e.key.toLowerCase()) {
      case 'b':
        engine.setTool(TOOLS.BRUSH);
        break;
      case 'e':
        engine.setTool(TOOLS.ERASER);
        break;
      case 'h':
        engine.setTool(TOOLS.PAN);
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
    storage: root.getElementById('storage-panel-slot'),
  });

  const layersPanel = createLayersPanel(engine);
  const palettePanel = createPalettePanel(engine);

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    diagnostics: engine.diagnostics,
    slots,
    setDiagnosticsOpen,
    setSidebarOpen,
    isSidebarOpen: () => sidebarOpen,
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
      if (app.storage) {
        app.storage.destroy();
      }
      if (app.editor) {
        app.editor.destroy();
      }
      palettePanel.destroy();
      layersPanel.destroy();
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
      engine.destroy();
    },
  };

  app.registerPanel('layers', layersPanel.element);
  app.registerPanel('palette', palettePanel.element);
  initEditorConnection(app, { root });
  initStorage(app, { root });

  return app;
}

if (typeof window !== 'undefined' && document.getElementById('display-canvas')) {
  const app = createAssetInkApp(document);
  window.AssetInk = app;
}
