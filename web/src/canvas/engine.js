/**
 * CanvasEngine: orchestrates pointer input, coordinate transforms, smooth strokes,
 * multi-layer (up to 10) rendering, simultaneous drawing+committed erasing, separate
 * display-only preview overlays, interruption resilience, undo/redo history, ResizeObserver
 * + DPR tracking, and modular extension hooks for #5, #6, #10, #12, #13, #14, #15.
 */

import {
  clamp,
  createViewportState,
  fitCanvasInViewport,
  getDisplayBackingSize,
  normalizeSafeInsets,
  panViewport,
  resizeViewport,
  screenToCanvas,
  canvasToScreen,
  canvasRectToScreenRect,
  setViewportZoom,
  zoomAtPoint,
} from './coordinates.js';
import {
  StrokeSession,
  clampBoundsToCanvas,
  MIN_BRUSH_SIZE,
  MAX_BRUSH_SIZE,
} from './stroke.js';
import { HistoryManager, createPixelPatchCommand } from './history.js';
import { PointerDiagnosticsTracker } from './diagnostics.js';
import { watchDisplayZoom } from './displayZoom.js';
import {
  LayerStore,
  DEFAULT_CANVAS_WIDTH,
  DEFAULT_CANVAS_HEIGHT,
  decodePngBase64,
} from './layerStore.js';
import { PaletteStore, rgbToHex } from './paletteStore.js';
import { SemanticMaskBuffer } from './semanticMask.js';
import {
  DEFAULT_FILL_TOLERANCE,
  clampFillTolerance,
  parseHexColor,
  computeFloodFillMask,
  computeSelectionFillMask,
  applyFillToLayerData,
} from './fill.js';
import {
  TRANSFORM_HANDLES,
  ROTATION_HANDLE_OFFSET,
  computeRotation,
  normalizeAngle,
  computeTargetBounds,
  extractTransformTarget,
  copyTransformTarget,
  computeMovedRect,
  computeScaledRect,
  getTransformHandlePositions,
  hitTestTransformBox,
  isTransformDirty,
  computeTransformDirtyRect,
  composeTransformedLayer,
} from './transform.js';
import {
  SHAPE_TYPES,
  DEFAULT_SHAPE_TYPE,
  DEFAULT_SHAPE_PAINT_MODE,
  DEFAULT_SHAPE_STROKE_WIDTH,
  DEFAULT_POLYGON_CLOSE_RADIUS,
  ShapeDraftSession,
  normalizeShapeType,
  normalizeShapePaintMode,
  clampShapeStrokeWidth,
  normalizeShapeColor,
  paintModeUsesFill,
  paintModeUsesStroke,
  rasterizeShapeMask,
  applyShapeToLayerBuffers,
} from './shapeTool.js';
import {
  MIN_BLUR_STRENGTH,
  MAX_BLUR_STRENGTH,
  DEFAULT_BLUR_STRENGTH,
  BlurBrushSession,
  clampBlurStrength,
  compositeUnifiedLayerRgba,
  extractRgbaRect,
  unionDirtyRects,
} from './blurBrush.js';
import {
  MIN_LIQUIFY_SIZE,
  MIN_LIQUIFY_STRENGTH,
  MAX_LIQUIFY_STRENGTH,
  DEFAULT_LIQUIFY_STRENGTH,
  LiquifyBrushSession,
  extractSemanticRect,
} from './liquifyBrush.js';

const ENGINE_DEFAULT_SHAPE_STROKE_COLOR = '#1f2937';
const MIN_ENGINE_BLUR_SIZE = 4;
const MIN_POLYGON_CLOSE_RADIUS_CANVAS = 6;
const SELECTION_ALPHA_THRESHOLD = 128;
const EMBEDDED_IMAGE_MATERIAL_NAME = 'Embedded Image';
const EMBEDDED_IMAGE_FALLBACK_COLOR = '#64748B';

function toFiniteNumeric(value) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return NaN;
  }
  if (typeof value === 'string' && value.trim().length === 0) {
    return NaN;
  }
  const num = Number(value);
  return Number.isFinite(num) ? num : NaN;
}

function isTextInputFocused() {
  if (typeof document === 'undefined' || !document.activeElement) {
    return false;
  }
  const el = document.activeElement;
  const tag = String(el.tagName || '').toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el.isContentEditable);
}

function rotateAroundCenter(ctx, rect, angle) {
  if (!angle) return;
  const cx = rect.x + rect.width / 2;
  const cy = rect.y + rect.height / 2;
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.translate(-cx, -cy);
}

function applyTransformAroundCenter(ctx, rect, angle, flipX = false, flipY = false) {
  if (!angle && !flipX && !flipY) return;
  const cx = rect.x + rect.width / 2;
  const cy = rect.y + rect.height / 2;
  ctx.translate(cx, cy);
  if (angle) ctx.rotate(angle);
  if (flipX || flipY) ctx.scale(flipX ? -1 : 1, flipY ? -1 : 1);
  ctx.translate(-cx, -cy);
}

function drawPlacedImage(ctx, { placement, currentBounds: rect, flipX = false, flipY = false }) {
  ctx.save();
  applyTransformAroundCenter(ctx, rect, rect.angle, flipX, flipY);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(placement.image, rect.x, rect.y, rect.width, rect.height);
  ctx.restore();
}

function createMaskOverlay(data, width, height) {
  const mask = new SemanticMaskBuffer(width, height);
  mask.data.set(data);
  return mask.renderDiagnosticOverlay(createOffscreenCanvas(width, height));
}

// Sidecar on Chrome can release capture 2–3 ms before pointerup, a few CSS pixels apart.
const PEN_LIFT_WAIT_MS = 24;
const PEN_LIFT_RADIUS_PX = 8;

export const TOOLS = Object.freeze({
  BRUSH: 'brush',
  ERASER: 'eraser',
  FILL: 'fill',
  EYEDROPPER: 'eyedropper',
  SHAPE: 'shape',
  BLUR: 'blur',
  LIQUIFY: 'liquify',
  MOVE: 'move',
  PAN: 'pan',
});

function createOffscreenCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function createCheckerboardTile(tileSize = 8) {
  const tile = createOffscreenCanvas(tileSize * 2, tileSize * 2);
  const ctx = tile.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, tileSize * 2, tileSize * 2);
  ctx.fillStyle = '#e7ebf1';
  ctx.fillRect(tileSize, 0, tileSize, tileSize);
  ctx.fillRect(0, tileSize, tileSize, tileSize);
  return tile;
}

function extractCoalescedEvents(pointerEvent) {
  if (typeof pointerEvent.getCoalescedEvents === 'function') {
    try {
      const list = pointerEvent.getCoalescedEvents();
      if (Array.isArray(list) && list.length > 0) {
        return list;
      }
    } catch {
      // Fall back to the top-level PointerEvent.
    }
  }
  return [pointerEvent];
}

function hasAnyVisiblePixel(imageData) {
  const data = imageData.data;
  for (let i = 3; i < data.length; i += 4) {
    if (data[i] !== 0) return true;
  }
  return false;
}

function analyzeVisiblePixels(imageData, fallbackColor = EMBEDDED_IMAGE_FALLBACK_COLOR) {
  const data = imageData.data;
  let visibleCount = 0;
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let weightSum = 0;

  for (let i = 0; i < data.length; i += 4) {
    const a = data[i + 3];
    if (a === 0) continue;
    visibleCount += 1;
    rSum += data[i] * a;
    gSum += data[i + 1] * a;
    bSum += data[i + 2] * a;
    weightSum += a;
  }

  if (visibleCount === 0) {
    return { visibleCount: 0, color: fallbackColor };
  }

  const color =
    weightSum > 0
      ? rgbToHex(rSum / weightSum, gSum / weightSum, bSum / weightSum)
      : fallbackColor;
  return { visibleCount, color };
}

function getSourceSize(source) {
  if (!source) return null;
  const width = Number(source.naturalWidth || source.videoWidth || source.width);
  const height = Number(source.naturalHeight || source.videoHeight || source.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

function drawSource(ctx, source, width, height) {
  if (typeof ImageData !== 'undefined' && source instanceof ImageData) {
    const tmp = createOffscreenCanvas(width, height);
    tmp.getContext('2d').putImageData(source, 0, 0);
    ctx.drawImage(tmp, 0, 0);
  } else {
    ctx.drawImage(source, 0, 0, width, height);
  }
}

export class CanvasEngine {
  constructor({
    displayCanvas,
    viewportElement,
    width = DEFAULT_CANVAS_WIDTH,
    height = DEFAULT_CANVAS_HEIGHT,
    maxHistory = 100,
    dprProvider = () => (typeof window !== 'undefined' && window.devicePixelRatio > 0 ? window.devicePixelRatio : 1),
    safeInsetsProvider = null,
  }) {
    if (!displayCanvas || !viewportElement) {
      throw new Error('CanvasEngine requires displayCanvas and viewportElement.');
    }

    this.displayCanvas = displayCanvas;
    this.displayCtx = displayCanvas.getContext('2d');
    this.viewportElement = viewportElement;
    this._getDpr = dprProvider;
    this._safeInsetsProvider = typeof safeInsetsProvider === 'function' ? safeInsetsProvider : null;

    this.layerStore = new LayerStore({ width, height });
    this.paletteStore = new PaletteStore();
    this.layerStore.setPaletteStore(this.paletteStore);
    this.history = new HistoryManager({ maxEntries: maxHistory });
    this.diagnostics = new PointerDiagnosticsTracker();

    // Tool configuration (synced with initial active material)
    const initMat = this.paletteStore.getActiveMaterial();
    this.tool = TOOLS.BRUSH;
    this.brushColor = initMat ? initMat.color : '#2B6CB0';
    this.brushSize = 12;
    this.brushOpacity = initMat ? initMat.opacity : 1.0;
    this.pressureAffectsSize = false;
    this.fillTolerance = DEFAULT_FILL_TOLERANCE;
    this.fillContiguous = true;
    this.shapeType = DEFAULT_SHAPE_TYPE;
    this.shapePaintMode = DEFAULT_SHAPE_PAINT_MODE;
    this.shapeStrokeWidth = DEFAULT_SHAPE_STROKE_WIDTH;
    this.shapeStrokeColor = ENGINE_DEFAULT_SHAPE_STROKE_COLOR;
    this.blurSize = clamp(this.brushSize, MIN_ENGINE_BLUR_SIZE, MAX_BRUSH_SIZE);
    this.blurStrength = DEFAULT_BLUR_STRENGTH;
    this.liquifySize = clamp(this.brushSize, MIN_LIQUIFY_SIZE, MAX_BRUSH_SIZE);
    this.liquifyStrength = DEFAULT_LIQUIFY_STRENGTH;
    this.showCursorPreview = true;
    this.showPreviews = true;
    this.showSemanticOverlay = false;
    this._selectionMaskProvider = null;
    this._selectionController = null;
    this._unsubSelectionController = null;

    // Active interaction state
    this._pendingPenLift = null;
    this._activeStroke = null;
    this._activePointerId = null;
    this._activeStrokeSawButtons = false;
    this._activeStrokeId = 0;
    this._activeStrokeMoveSeq = 0;
    this._isCommittingStroke = false;
    this._currentStrokeMeta = null;
    this._shapeDraft = null;
    this._shapeLayerId = null;
    this._shapePointerId = null;
    this._shapePointerType = null;
    this._shapeSawButtons = false;
    this._blurSession = null;
    this._liquifySession = null;
    this._transformSession = null;
    this._transformHoverHit = null;
    this._displayTransformBounds = undefined;
    this._clipboard = null;
    this._panState = null;
    this._panSawButtons = false;
    this._trackedPointers = new Map();
    this._handledPointerEvents = new WeakSet();
    this._spacePressed = false;
    this.snapRotation = false;
    this._hoverCanvasPos = null;
    this._renderScheduled = false;
    this._destroyed = false;

    // Extension hooks for #5, #6, #12, #13
    this._listeners = new Map();
    this._overlayRenderers = new Map();
    this._strokeCommitHooks = new Set();

    // Scratch canvases sized strictly to (canvasWidth, canvasHeight)
    this._initScratchCanvases(this.layerStore.width, this.layerStore.height);
    this._checkerTile = createCheckerboardTile(8);
    this._checkerPattern = this.displayCtx.createPattern(this._checkerTile, 'repeat');

    // Initialize viewport from current container size + DPR
    const initialRect = this._measureViewportElement();
    const initialDpr = this._getDpr();
    this.viewport = createViewportState({
      canvasWidth: this.layerStore.width,
      canvasHeight: this.layerStore.height,
      viewportWidth: initialRect.width,
      viewportHeight: initialRect.height,
      dpr: initialDpr,
      safeInsets: this._measureChromeSafeInsets(),
    });
    this._syncDisplayCanvasBackingStore();
    this.diagnostics.recordDprChange(
      this.viewport.dpr,
      this.viewport.viewportWidth,
      this.viewport.viewportHeight,
      'init'
    );

    // Subscribe to sub-store changes
    this._unsubHistory = this.history.subscribe((event) => {
      this._emit('history', event);
      this._emit('state', this.getState());
    });
    this._unsubDiagnostics = this.diagnostics.subscribe(() => {
      this._emit('diagnostics', this.diagnostics.getSnapshot());
    });
    this._unsubLayers = this.layerStore.subscribe((event) => {
      this._displayTransformBounds = undefined;
      if (event && event.type === 'document:reset') {
        this._clipboard = null;
        if (this._transformSession?.isPaste) {
          this.cancelTransform({ silent: true, restoreTool: false });
        }
      } else if (this._transformSession?.isPaste) {
        if (
          event &&
          event.type === 'layer:active' &&
          this._transformSession.layerId !== this.layerStore.activeLayerId
        ) {
          this.cancelTransform({ silent: false, restoreTool: false });
        } else if (
          event &&
          event.type === 'layer:delete' &&
          !this.layerStore.getLayer(this._transformSession.layerId)
        ) {
          this.cancelTransform({ silent: false, restoreTool: false });
        }
      }
      this._emit('layers', event);
      this._emit('state', this.getState());
    });
    this._unsubPalette = this.paletteStore.subscribe((event) => {
      this._emit('palette', event);
      this._emit('state', this.getState());
    });

    this._bindEvents();
    this._setupResizeAndDprWatchers();
    this.render();
  }

  _initScratchCanvases(width, height) {
    this.strokeCanvas = createOffscreenCanvas(width, height);
    this.strokeCtx = this.strokeCanvas.getContext('2d', { willReadFrequently: true });
    this.preStrokeCanvas = createOffscreenCanvas(width, height);
    this.preStrokeCtx = this.preStrokeCanvas.getContext('2d', { willReadFrequently: true });
    this.preStrokeCommittedCanvas = createOffscreenCanvas(width, height);
    this.preStrokeCommittedCtx = this.preStrokeCommittedCanvas.getContext('2d', {
      willReadFrequently: true,
    });
    this.scratchCompositeCanvas = createOffscreenCanvas(width, height);
    this.scratchCompositeCtx = this.scratchCompositeCanvas.getContext('2d');
    this.liveExportCanvas = createOffscreenCanvas(width, height);
    this.liveExportCtx = this.liveExportCanvas.getContext('2d', { willReadFrequently: true });
    this._liveExportMask = new SemanticMaskBuffer(width, height);
    this.liveToolCanvas = createOffscreenCanvas(width, height);
    this.liveToolCtx = this.liveToolCanvas.getContext('2d', { willReadFrequently: true });
    this.semanticOverlayCanvas = createOffscreenCanvas(width, height);
  }

  _measureViewportElement() {
    const rect = this.viewportElement.getBoundingClientRect();
    return {
      left: rect.left || 0,
      top: rect.top || 0,
      width: Math.max(1, rect.width || this.viewportElement.clientWidth || 800),
      height: Math.max(1, rect.height || this.viewportElement.clientHeight || 600),
    };
  }

  _measureChromeSafeInsets() {
    if (this._safeInsetsProvider) {
      return normalizeSafeInsets(this._safeInsetsProvider());
    }
    const zero = { top: 0, right: 0, bottom: 0, left: 0 };
    if (typeof window === 'undefined' || typeof window.getComputedStyle !== 'function') {
      return zero;
    }
    const vpRect = this.viewportElement.getBoundingClientRect();
    if (!vpRect || vpRect.width <= 0 || vpRect.height <= 0) {
      return zero;
    }
    const shell =
      (typeof this.viewportElement.closest === 'function' &&
        this.viewportElement.closest('.app-shell')) ||
      this.viewportElement.ownerDocument;
    if (!shell || typeof shell.querySelector !== 'function') {
      return zero;
    }

    const measureVisible = (selector) => {
      const el = shell.querySelector(selector);
      if (!el || typeof el.getBoundingClientRect !== 'function') return null;
      const cs = window.getComputedStyle(el);
      if (!cs || cs.display === 'none' || cs.visibility === 'hidden') return null;
      const r = el.getBoundingClientRect();
      if (!r || r.width <= 0 || r.height <= 0) return null;
      return r;
    };

    const topbarRect = measureVisible('.topbar');
    const railRect = measureVisible('.tool-rail');
    const sidebarRect = measureVisible('.sidebar');
    const dockRect = measureVisible('.studio-dock-rail');

    const vpRight = vpRect.left + vpRect.width;
    const top = topbarRect
      ? Math.max(0, Math.min(vpRect.height * 0.35, topbarRect.bottom - vpRect.top))
      : 0;
    const left = railRect
      ? Math.max(0, Math.min(vpRect.width * 0.3, railRect.right - vpRect.left))
      : 0;
    const rightEdge = Math.min(
      sidebarRect ? sidebarRect.left : vpRight,
      dockRect ? dockRect.left : vpRight
    );
    const right = Math.max(0, Math.min(vpRect.width * 0.5, vpRight - rightEdge));

    return { top, right, bottom: 0, left };
  }

  _getSafeViewportCenter() {
    const vp = this.viewport;
    const insets = this._measureChromeSafeInsets();
    const usableW = vp.viewportWidth - insets.left - insets.right;
    const usableH = vp.viewportHeight - insets.top - insets.bottom;
    if (usableW > 120 && usableH > 120) {
      return {
        x: insets.left + usableW / 2,
        y: insets.top + usableH / 2,
      };
    }
    return {
      x: vp.viewportWidth / 2,
      y: vp.viewportHeight / 2,
    };
  }

  _syncDisplayCanvasBackingStore() {
    const backing = getDisplayBackingSize(this.viewport);
    if (this.displayCanvas.width !== backing.width || this.displayCanvas.height !== backing.height) {
      this.displayCanvas.width = backing.width;
      this.displayCanvas.height = backing.height;
    }
  }

  _bindEvents() {
    this._onPointerDown = (e) => this._handlePointerDown(e);
    this._onPointerMove = (e) => this._handlePointerMove(e);
    this._onPointerUp = (e) => this._handlePointerUp(e);
    this._onPointerCancel = (e) => this._handlePointerCancel(e);
    this._onLostPointerCapture = (e) => this._handleLostPointerCapture(e);
    this._onPointerLeave = () => this._handlePointerLeave();
    this._onDblClick = (e) => this._handleDblClick(e);
    this._onWheel = (e) => this._handleWheel(e);
    this._displayZoom = watchDisplayZoom(this.displayCanvas);
    this._pinch = null;
    this._onGesture = (e) => this._handleGesture(e);
    this._onContextMenu = (e) => e.preventDefault();
    this._onKeyDown = (e) => this._handleKeyDown(e);
    this._onWindowBlur = () => this._handleInterruption('window-blur');
    this._onVisibilityChange = () => {
      if (typeof document !== 'undefined' && document.hidden) {
        this._handleInterruption('visibilitychange');
      }
    };
    this._onWindowResize = () => this.syncViewportSize('window-resize');

    this.displayCanvas.addEventListener('pointerdown', this._onPointerDown);
    this.displayCanvas.addEventListener('pointermove', this._onPointerMove);
    this.displayCanvas.addEventListener('pointerup', this._onPointerUp);
    this.displayCanvas.addEventListener('pointercancel', this._onPointerCancel);
    this.displayCanvas.addEventListener('lostpointercapture', this._onLostPointerCapture);
    this.displayCanvas.addEventListener('pointerleave', this._onPointerLeave);
    this.displayCanvas.addEventListener('dblclick', this._onDblClick);
    this.displayCanvas.addEventListener('wheel', this._onWheel, { passive: false });
    this.displayCanvas.addEventListener('gesturestart', this._onGesture, { passive: false });
    this.displayCanvas.addEventListener('gesturechange', this._onGesture, { passive: false });
    this.displayCanvas.addEventListener('gestureend', this._onGesture, { passive: false });
    this.displayCanvas.addEventListener('contextmenu', this._onContextMenu);

    if (typeof window !== 'undefined') {
      window.addEventListener('pointerup', this._onPointerUp);
      window.addEventListener('pointercancel', this._onPointerCancel);
      window.addEventListener('keydown', this._onKeyDown);
      window.addEventListener('blur', this._onWindowBlur);
      window.addEventListener('resize', this._onWindowResize);
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', this._onVisibilityChange);
    }
  }

  _setupResizeAndDprWatchers() {
    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(() => {
        this.syncViewportSize('resize-observer');
      });
      this._resizeObserver.observe(this.viewportElement);
    }

    this._dprMediaQuery = null;
    this._onDprMediaChange = () => {
      this.syncViewportSize('dpr-media-change');
      this._watchCurrentDpr();
    };
    this._watchCurrentDpr();
  }

  _watchCurrentDpr() {
    if (this._dprMediaQuery) {
      if (typeof this._dprMediaQuery.removeEventListener === 'function') {
        this._dprMediaQuery.removeEventListener('change', this._onDprMediaChange);
      } else if (typeof this._dprMediaQuery.removeListener === 'function') {
        this._dprMediaQuery.removeListener(this._onDprMediaChange);
      }
      this._dprMediaQuery = null;
    }
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const dpr = this._getDpr();
    const mql = window.matchMedia(`(resolution: ${dpr}dppx)`);
    if (typeof mql.addEventListener === 'function') {
      mql.addEventListener('change', this._onDprMediaChange);
    } else if (typeof mql.addListener === 'function') {
      mql.addListener(this._onDprMediaChange);
    }
    this._dprMediaQuery = mql;
  }

  /**
   * Synchronize viewport CSS size and devicePixelRatio without altering canvas pixel dimensions.
   */
  syncViewportSize(reason = 'sync', overrides = null) {
    if (this._destroyed) return;
    const measured = this._measureViewportElement();
    const nextWidth = overrides?.viewportWidth ?? measured.width;
    const nextHeight = overrides?.viewportHeight ?? measured.height;
    const nextDpr = overrides?.dpr ?? this._getDpr();

    const changed =
      Math.abs(nextWidth - this.viewport.viewportWidth) > 0.25 ||
      Math.abs(nextHeight - this.viewport.viewportHeight) > 0.25 ||
      Math.abs(nextDpr - this.viewport.dpr) > 1e-4;

    if (!changed) return;

    this.viewport = resizeViewport(this.viewport, nextWidth, nextHeight, nextDpr);
    this._syncDisplayCanvasBackingStore();
    this.diagnostics.recordDprChange(
      this.viewport.dpr,
      this.viewport.viewportWidth,
      this.viewport.viewportHeight,
      reason
    );
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.render();
  }

  /**
   * Create a new transparent RGBA canvas with user-specified integer pixel dimensions.
   */
  newDocument(width, height) {
    this.interruptActiveStroke('new-document');
    this._clipboard = null;
    if (this._panState) {
      this._releasePointerCaptureSafe(this._panState.pointerId);
      this._panState = null;
      this._panSawButtons = false;
    }
    this._trackedPointers.clear();

    const layer = this.layerStore.resetDocument(width, height);
    this.history.clear();
    this._initScratchCanvases(this.layerStore.width, this.layerStore.height);

    const measured = this._measureViewportElement();
    this.viewport = createViewportState({
      canvasWidth: this.layerStore.width,
      canvasHeight: this.layerStore.height,
      viewportWidth: measured.width,
      viewportHeight: measured.height,
      dpr: this._getDpr(),
      safeInsets: this._measureChromeSafeInsets(),
    });
    this._syncDisplayCanvasBackingStore();

    this._emit('document', {
      width: this.layerStore.width,
      height: this.layerStore.height,
      activeLayerId: layer.id,
    });
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.render();
    return { width: this.layerStore.width, height: this.layerStore.height, layerId: layer.id };
  }

  // --- Multi-Layer Operations (Issue #5) ---

  addLayer(options = {}) {
    this.interruptActiveStroke('layer-add');
    const res = this.layerStore.addLayer(options);
    if (!res.ok) {
      return res;
    }

    const { layer, index, prevActiveLayerId } = res;
    this.history.push({
      type: 'layer:add',
      label: `Add Layer (${layer.name})`,
      layerId: layer.id,
      undo: () => {
        if (this.layerStore.getLayer(layer.id)) {
          this.layerStore.deleteLayer(layer.id);
          if (prevActiveLayerId && this.layerStore.getLayer(prevActiveLayerId)) {
            this.layerStore.setActiveLayer(prevActiveLayerId);
          }
        }
        this.scheduleRender();
      },
      redo: () => {
        this.layerStore.restoreLayer(layer, index, layer.id, { bumpRevision: true });
        this.scheduleRender();
      },
    });

    this.render();
    return res;
  }

  deleteLayer(layerId = this.layerStore.activeLayerId) {
    this.interruptActiveStroke('layer-delete');
    const res = this.layerStore.deleteLayer(layerId);
    if (!res.ok) {
      return res;
    }

    const { removedLayer, removedIndex, prevActiveLayerId } = res;
    this.history.push({
      type: 'layer:delete',
      label: `Delete Layer (${removedLayer.name})`,
      layerId: removedLayer.id,
      undo: () => {
        this.layerStore.restoreLayer(removedLayer, removedIndex, prevActiveLayerId, {
          bumpRevision: true,
        });
        this.scheduleRender();
      },
      redo: () => {
        if (this.layerStore.getLayer(removedLayer.id)) {
          this.layerStore.deleteLayer(removedLayer.id);
        }
        this.scheduleRender();
      },
    });

    this.render();
    return res;
  }

  moveLayer(layerId, toIndex) {
    this.interruptActiveStroke('layer-reorder');
    const res = this.layerStore.moveLayer(layerId, toIndex);
    if (!res.ok) {
      return res;
    }

    const { fromIndex, toIndex: appliedIndex } = res;
    const layer = this.layerStore.getLayer(layerId);
    this.history.push({
      type: 'layer:reorder',
      label: `Move Layer (${layer ? layer.name : layerId})`,
      layerId,
      undo: () => {
        this.layerStore.moveLayer(layerId, fromIndex);
        this.scheduleRender();
      },
      redo: () => {
        this.layerStore.moveLayer(layerId, appliedIndex);
        this.scheduleRender();
      },
    });

    this.render();
    return res;
  }

  moveLayerUp(layerId) {
    const idx = this.layerStore.getLayerIndex(layerId);
    if (idx < 0) return { ok: false, reason: 'not_found', layerId };
    return this.moveLayer(layerId, idx + 1);
  }

  moveLayerDown(layerId) {
    const idx = this.layerStore.getLayerIndex(layerId);
    if (idx < 0) return { ok: false, reason: 'not_found', layerId };
    return this.moveLayer(layerId, idx - 1);
  }

  setActiveLayer(layerId) {
    this.interruptActiveStroke('layer-select');
    const res = this.layerStore.setActiveLayer(layerId);
    if (res.ok) {
      this.render();
    }
    return res;
  }

  setLayerVisible(layerId, visible) {
    const res = this.layerStore.setLayerVisible(layerId, visible);
    if (res.ok) {
      this.render();
    }
    return res;
  }

  setLayerAutoPreview(layerId, enabled) {
    return this.layerStore.setLayerAutoPreview(layerId, enabled);
  }

  renameLayer(layerId, name) {
    return this.layerStore.renameLayer(layerId, name);
  }

  setShowPreviews(visible) {
    const next = Boolean(visible);
    if (this.showPreviews === next) return;
    this.showPreviews = next;
    this._emit('state', this.getState());
    this.render();
  }

  setLayerPreviewVisible(layerId, visible) {
    const res = this.layerStore.setLayerPreviewVisible(layerId, visible);
    if (res.ok) {
      this.render();
    }
    return res;
  }

  /**
   * Apply a display-only preview image to layerId (rejecting deleted layers or stale editRevision).
   * Never modifies committed pixels, generation input, editRevision, or undo history.
   */
  applyLayerPreview(layerId, expectedEditRevision, source, meta = {}) {
    const res = this.layerStore.applyPreview(layerId, expectedEditRevision, source, meta);
    if (res.accepted) {
      this.render();
    }
    return res;
  }

  /**
   * Async helper for #10/#12: decodes a raw Base64 PNG and re-validates layerId and
   * expectedEditRevision AFTER decode completes so edits/deletes during decode never leak.
   */
  async applyLayerPreviewFromBase64(layerId, expectedEditRevision, pngBase64, meta = {}) {
    const img = await decodePngBase64(pngBase64);
    if (this._destroyed) {
      return { accepted: false, reason: 'engine_destroyed', layerId };
    }
    return this.applyLayerPreview(layerId, expectedEditRevision, img, meta);
  }

  getVisibleActivePreviewLayer() {
    const layer = this.layerStore.getActiveLayer();
    if (
      !layer?.visible ||
      layer.opacity <= 0 ||
      this._activeStroke ||
      this.hasActiveTransform() ||
      this.hasActiveShapeDraft() ||
      Boolean(this._blurSession) ||
      Boolean(this._liquifySession)
    ) {
      return null;
    }
    return this.showPreviews && layer.previewVisible && this.layerStore.hasFreshPreview(layer.id)
      ? layer
      : null;
  }

  clearLayerPreview(layerId) {
    const cleared = this.layerStore.clearPreview(layerId);
    if (cleared) {
      this.render();
    }
    return cleared;
  }

  clearAllPreviews() {
    const count = this.layerStore.clearAllPreviews();
    if (count > 0) {
      this.render();
    }
    return count;
  }

  /**
   * Commit a confirmed AI generation result into layer.committedCanvas as an undoable operation.
   * - Whole-canvas commit (no regionMaskCanvas): replaces committedCanvas and clears drawingCanvas.
   * - Masked/lasso commit (regionMaskCanvas provided): replaces only the masked region on
   *   committedCanvas and clears the same masked region on drawingCanvas, leaving pixels outside
   *   the mask byte-identical.
   */
  commitLayerGeneration(layerId, source, { regionMaskCanvas = null, label = 'Commit Generation' } = {}) {
    this.interruptActiveStroke('commit-generation');
    const layer = this.layerStore.getLayer(layerId);
    if (!layer) {
      return { ok: false, reason: 'layer_deleted', layerId };
    }

    const dims = getSourceSize(source);
    if (!dims || dims.width !== this.layerStore.width || dims.height !== this.layerStore.height) {
      return { ok: false, reason: 'dimension_mismatch', layerId };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const rect = { x: 0, y: 0, width: w, height: h };

    const beforeDrawing = this.layerStore.getLayerDrawingImageData(layer.id, rect);
    const beforeCommitted = this.layerStore.getLayerCommittedImageData(layer.id, rect);

    if (regionMaskCanvas) {
      // Clear masked area on both committed and drawing canvases.
      layer.drawingCtx.save();
      layer.drawingCtx.globalCompositeOperation = 'destination-out';
      layer.drawingCtx.globalAlpha = 1.0;
      layer.drawingCtx.drawImage(regionMaskCanvas, 0, 0, w, h);
      layer.drawingCtx.restore();

      layer.committedCtx.save();
      layer.committedCtx.globalCompositeOperation = 'destination-out';
      layer.committedCtx.globalAlpha = 1.0;
      layer.committedCtx.drawImage(regionMaskCanvas, 0, 0, w, h);
      layer.committedCtx.restore();

      // Clip source image to regionMaskCanvas and composite into committedCanvas.
      const masked = createOffscreenCanvas(w, h);
      // Match the layer contexts to keep translucent pixel rounding stable across undo.
      const mctx = masked.getContext('2d', { willReadFrequently: true });
      drawSource(mctx, source, w, h);
      mctx.globalCompositeOperation = 'destination-in';
      mctx.drawImage(regionMaskCanvas, 0, 0, w, h);

      layer.committedCtx.save();
      layer.committedCtx.globalCompositeOperation = 'source-over';
      layer.committedCtx.globalAlpha = 1.0;
      layer.committedCtx.drawImage(masked, 0, 0);
      layer.committedCtx.restore();
    } else {
      layer.committedCtx.clearRect(0, 0, w, h);
      drawSource(layer.committedCtx, source, w, h);
      layer.drawingCtx.clearRect(0, 0, w, h);
    }

    const afterDrawing = this.layerStore.getLayerDrawingImageData(layer.id, rect);
    const afterCommitted = this.layerStore.getLayerCommittedImageData(layer.id, rect);
    const editRevision = this.layerStore.incrementEditRevision(layer.id, { generationCommit: true });

    this.history.push({
      type: 'commit',
      label,
      layerId: layer.id,
      meta: { masked: Boolean(regionMaskCanvas), rect },
      undo: () => {
        if (!this.layerStore.getLayer(layer.id)) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, 0, 0);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommitted, 0, 0);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
      redo: () => {
        if (!this.layerStore.getLayer(layer.id)) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, 0, 0);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommitted, 0, 0);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
    });

    this._emit('layer:commit', { layerId: layer.id, editRevision, masked: Boolean(regionMaskCanvas) });
    this.render();
    return { ok: true, layerId: layer.id, editRevision };
  }

  // --- Object Palette & Semantic Mask Controls (Issue #6) ---

  _syncBrushFromActiveMaterial() {
    const mat = this.paletteStore.getActiveMaterial();
    if (!mat) return;
    this.brushColor = mat.color;
    this.brushOpacity = mat.opacity;
  }

  _syncBrushFromMaterial(material) {
    if (!material) return;
    this.brushColor = material.color;
    this.brushOpacity = material.opacity;
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    if (this.hasActiveShapeDraft()) {
      this.scheduleRender();
    }
  }

  selectMaterial(materialId, { switchToBrush = true } = {}) {
    this.interruptActiveStroke('material-select');
    const res = this.paletteStore.setActiveMaterial(materialId);
    if (!res.ok) return res;
    this._syncBrushFromActiveMaterial();
    this._syncActiveShapeDraftStyle();
    if (
      switchToBrush &&
      this.tool !== TOOLS.BRUSH &&
      this.tool !== TOOLS.FILL &&
      this.tool !== TOOLS.EYEDROPPER &&
      this.tool !== TOOLS.SHAPE
    ) {
      this.tool = TOOLS.BRUSH;
    }
    this._emit('state', this.getState());
    this.scheduleRender();
    return res;
  }

  addMaterial(spec, options = {}) {
    const res = this.paletteStore.addMaterial(spec, options);
    if (res.ok && this.paletteStore.activeMaterialId === res.material.id) {
      this._syncBrushFromActiveMaterial();
      this._syncActiveShapeDraftStyle();
      this._emit('state', this.getState());
    }
    return res;
  }

  updateMaterial(materialId, patch) {
    const res = this.paletteStore.updateMaterial(materialId, patch);
    if (res.ok && materialId === this.paletteStore.activeMaterialId) {
      // A color change within an object must preserve the current Brush & Fill opacity.
      if (patch?.color !== undefined) this.brushColor = res.material.color;
      if (
        patch?.opacity !== undefined ||
        patch?.paletteOpacities !== undefined ||
        patch?.palette_opacities !== undefined
      ) {
        this.brushOpacity = res.material.opacity;
      }
      this._syncActiveShapeDraftStyle();
      this._emit('state', this.getState());
      if (this.hasActiveShapeDraft()) {
        this.scheduleRender();
      }
    }
    return res;
  }

  addMaterialPaletteColor(materialId, hex, opacity = undefined) {
    const isActive = materialId === this.paletteStore.activeMaterialId;
    const resolvedOpacity =
      opacity !== undefined ? opacity : isActive ? this.brushOpacity : undefined;
    const res = this.paletteStore.addPaletteColor(materialId, hex, resolvedOpacity);
    if (res.ok && isActive) {
      this._syncBrushFromMaterial(res.material);
    }
    return res;
  }

  selectMaterialPaletteColor(materialId, hex) {
    const res = this.paletteStore.selectPaletteColor(materialId, hex);
    if (res.ok && materialId === this.paletteStore.activeMaterialId) {
      this._syncBrushFromMaterial(res.material);
    }
    return res;
  }

  removeMaterialPaletteColor(materialId, hex) {
    const prevMat = this.paletteStore.getMaterial(materialId);
    const prevColor = prevMat ? prevMat.color : null;
    const res = this.paletteStore.removePaletteColor(materialId, hex);
    if (res.ok && materialId === this.paletteStore.activeMaterialId) {
      if (res.material.color !== prevColor) {
        this._syncBrushFromMaterial(res.material);
      }
    }
    return res;
  }

  _extractMaterialLayerPatches(targetMaskIndex) {
    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const layerPatches = [];
    let totalClearedCount = 0;

    for (const layer of this.layerStore.getLayers()) {
      const maskData = layer.semanticMask.data;
      let minX = w;
      let minY = h;
      let maxX = -1;
      let maxY = -1;

      for (let y = 0; y < h; y += 1) {
        const rowStart = y * w;
        for (let x = 0; x < w; x += 1) {
          if (maskData[rowStart + x] === targetMaskIndex) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }

      if (maxX < minX || maxY < minY) {
        continue;
      }

      const rect = {
        x: minX,
        y: minY,
        width: maxX - minX + 1,
        height: maxY - minY + 1,
      };
      const beforeDrawing = layer.drawingCtx.getImageData(
        rect.x,
        rect.y,
        rect.width,
        rect.height
      );
      const beforeCommitted = layer.committedCtx.getImageData(
        rect.x,
        rect.y,
        rect.width,
        rect.height
      );
      const beforeMask = layer.semanticMask.readRect(rect);

      const nextDrawingData = new Uint8ClampedArray(beforeDrawing.data);
      const nextCommittedData = new Uint8ClampedArray(beforeCommitted.data);
      const afterMask = new Uint16Array(beforeMask);
      let clearedCount = 0;

      for (let i = 0; i < afterMask.length; i += 1) {
        if (afterMask[i] !== targetMaskIndex) continue;
        afterMask[i] = 0;
        const p = i * 4;
        nextDrawingData[p] = 0;
        nextDrawingData[p + 1] = 0;
        nextDrawingData[p + 2] = 0;
        nextDrawingData[p + 3] = 0;
        nextCommittedData[p] = 0;
        nextCommittedData[p + 1] = 0;
        nextCommittedData[p + 2] = 0;
        nextCommittedData[p + 3] = 0;
        clearedCount += 1;
      }

      layerPatches.push({
        layerId: layer.id,
        rect,
        beforeDrawing,
        beforeCommitted,
        beforeMask,
        afterDrawing: this._makeImageData(nextDrawingData, rect.width, rect.height),
        afterCommitted: this._makeImageData(nextCommittedData, rect.width, rect.height),
        afterMask,
        clearedCount,
      });
      totalClearedCount += clearedCount;
    }

    return { layerPatches, totalClearedCount };
  }

  _applyMaterialLayerPatches(layerPatches, mode) {
    const isBefore = mode === 'before';
    for (const patch of layerPatches) {
      const target = this.layerStore.getLayer(patch.layerId);
      if (!target) continue;
      this.layerStore.putLayerDrawingImageData(
        patch.layerId,
        isBefore ? patch.beforeDrawing : patch.afterDrawing,
        patch.rect.x,
        patch.rect.y
      );
      this.layerStore.putLayerCommittedImageData(
        patch.layerId,
        isBefore ? patch.beforeCommitted : patch.afterCommitted,
        patch.rect.x,
        patch.rect.y
      );
      target.semanticMask.writeRect(
        patch.rect,
        isBefore ? patch.beforeMask : patch.afterMask
      );
    }
  }

  deleteMaterial(materialId) {
    if (this.paletteStore.materials.length <= 1) {
      return { ok: false, reason: 'min_materials_reached', id: materialId };
    }
    if (!this.paletteStore.getMaterial(materialId)) {
      return { ok: false, reason: 'not_found', id: materialId };
    }

    this.interruptActiveStroke('material-delete');

    if (this.paletteStore.materials.length <= 1) {
      return { ok: false, reason: 'min_materials_reached', id: materialId };
    }
    const targetMat = this.paletteStore.getMaterial(materialId);
    if (!targetMat) {
      return { ok: false, reason: 'not_found', id: materialId };
    }

    const prevActiveMaterialId = this.paletteStore.activeMaterialId;
    const targetMaskIndex = targetMat.maskIndex;
    let materialReference = this.paletteStore.getMaterialReference(materialId);

    const { layerPatches, totalClearedCount } =
      this._extractMaterialLayerPatches(targetMaskIndex);
    const affectedLayerIds = layerPatches.map((patch) => patch.layerId);

    this._applyMaterialLayerPatches(layerPatches, 'after');
    for (const patch of layerPatches) {
      this.layerStore.incrementEditRevision(patch.layerId);
    }

    const delRes = this.paletteStore.deleteMaterial(materialId);
    if (!delRes.ok) {
      this._applyMaterialLayerPatches(layerPatches, 'before');
      for (const patch of layerPatches) {
        this.layerStore.incrementEditRevision(patch.layerId);
      }
      return delRes;
    }

    let materialSnapshot = delRes.removed;
    let materialIndex = delRes.removedIndex;
    const postDeleteActiveMaterialId = delRes.activeMaterialId;

    this._syncBrushFromActiveMaterial();
    this._displayTransformBounds = undefined;

    this.history.push({
      type: 'material:delete',
      label: 'Delete Object',
      layerId: affectedLayerIds.length === 1 ? affectedLayerIds[0] : null,
      meta: {
        materialId: materialSnapshot.id,
        maskIndex: targetMaskIndex,
        materialName: materialSnapshot.name,
        removedIndex: materialIndex,
        prevActiveMaterialId,
        affectedLayerIds: affectedLayerIds.slice(),
        clearedCount: totalClearedCount,
      },
      undo: () => {
        if (!this.paletteStore.getMaterial(materialSnapshot.id)) {
          const restoreRes = this.paletteStore.restoreMaterial(
            materialSnapshot,
            materialIndex,
            {
              select: false,
              nextActiveId: prevActiveMaterialId,
              reference: materialReference,
            }
          );
          if (!restoreRes.ok) {
            return;
          }
        } else if (
          prevActiveMaterialId &&
          this.paletteStore.getMaterial(prevActiveMaterialId) &&
          this.paletteStore.activeMaterialId !== prevActiveMaterialId
        ) {
          this.paletteStore.setActiveMaterial(prevActiveMaterialId);
        }

        this._applyMaterialLayerPatches(layerPatches, 'before');
        for (const patch of layerPatches) {
          if (!this.layerStore.getLayer(patch.layerId)) continue;
          this.layerStore.incrementEditRevision(patch.layerId);
        }

        this._syncBrushFromActiveMaterial();
        this._displayTransformBounds = undefined;
        this._emit('change', {
          type: 'material:delete',
          action: 'undo',
          materialId: materialSnapshot.id,
          maskIndex: targetMaskIndex,
          affectedLayerIds: affectedLayerIds.slice(),
          clearedCount: totalClearedCount,
        });
        this._emit('state', this.getState());
        this.scheduleRender();
      },
      redo: () => {
        const hasMat = Boolean(this.paletteStore.getMaterial(materialSnapshot.id));
        if (hasMat && this.paletteStore.materials.length <= 1) {
          return;
        }

        this._applyMaterialLayerPatches(layerPatches, 'after');
        for (const patch of layerPatches) {
          if (!this.layerStore.getLayer(patch.layerId)) continue;
          this.layerStore.incrementEditRevision(patch.layerId);
        }

        if (hasMat) {
          materialReference = this.paletteStore.getMaterialReference(materialSnapshot.id);
          const redoDelRes = this.paletteStore.deleteMaterial(materialSnapshot.id, {
            nextActiveId: postDeleteActiveMaterialId,
          });
          if (!redoDelRes.ok) {
            this._applyMaterialLayerPatches(layerPatches, 'before');
            for (const patch of layerPatches) {
              if (!this.layerStore.getLayer(patch.layerId)) continue;
              this.layerStore.incrementEditRevision(patch.layerId);
            }
            return;
          }
          materialSnapshot = redoDelRes.removed;
          materialIndex = redoDelRes.removedIndex;
        }

        this._syncBrushFromActiveMaterial();
        this._displayTransformBounds = undefined;
        this._emit('change', {
          type: 'material:delete',
          action: 'redo',
          materialId: materialSnapshot.id,
          maskIndex: targetMaskIndex,
          affectedLayerIds: affectedLayerIds.slice(),
          clearedCount: totalClearedCount,
        });
        this._emit('state', this.getState());
        this.scheduleRender();
      },
    });

    this._emit('change', {
      type: 'material:delete',
      action: 'commit',
      materialId: materialSnapshot.id,
      maskIndex: targetMaskIndex,
      affectedLayerIds: affectedLayerIds.slice(),
      clearedCount: totalClearedCount,
    });
    this._emit('state', this.getState());
    this.render();

    return {
      ...delRes,
      affectedLayerIds: affectedLayerIds.slice(),
      clearedCount: totalClearedCount,
    };
  }

  setShowSemanticOverlay(enabled) {
    const next = Boolean(enabled);
    if (this.showSemanticOverlay === next) return;
    this.showSemanticOverlay = next;
    this._emit('state', this.getState());
    this.render();
  }

  /**
   * Export palette metadata and all per-layer semantic masks for #14 project save/reload.
   */
  exportPaletteAndMasks() {
    return {
      version: 1,
      width: this.layerStore.width,
      height: this.layerStore.height,
      palette: this.paletteStore.serialize(),
      layerMasks: this.layerStore.getLayers().map((layer) => ({
        layerId: layer.id,
        maskBase64: layer.semanticMask.toBase64(),
      })),
    };
  }

  /**
   * Restore palette metadata and per-layer semantic masks from a saved #14 snapshot.
   */
  importPaletteAndMasks(snapshot) {
    if (!snapshot || !snapshot.palette) {
      throw new TypeError('Invalid palette/masks snapshot.');
    }
    if (
      snapshot.width !== this.layerStore.width ||
      snapshot.height !== this.layerStore.height
    ) {
      throw new RangeError(
        `Snapshot dimensions (${snapshot.width}x${snapshot.height}) do not match document (${this.layerStore.width}x${this.layerStore.height}).`
      );
    }
    this.paletteStore.deserialize(snapshot.palette);
    this._syncBrushFromActiveMaterial();
    if (Array.isArray(snapshot.layerMasks)) {
      for (const entry of snapshot.layerMasks) {
        const layer = this.layerStore.getLayer(entry.layerId);
        if (layer && typeof entry.maskBase64 === 'string') {
          layer.semanticMask = SemanticMaskBuffer.fromBase64(
            entry.maskBase64,
            this.layerStore.width,
            this.layerStore.height
          );
        }
      }
    }
    this._emit('state', this.getState());
    this.render();
    return true;
  }

  // --- Tool & Viewport Controls ---

  setTool(tool) {
    if (!Object.values(TOOLS).includes(tool)) {
      throw new Error(`Unsupported tool: ${tool}`);
    }
    if (this.tool === tool) return;
    this.interruptActiveStroke('tool-change');
    this.tool = tool;
    this._transformHoverHit = null;
    this._displayTransformBounds = undefined;
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  setBrushColor(color) {
    if (typeof color !== 'string' || !color.trim()) return;
    this.brushColor = color.trim();
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    if (this.hasActiveShapeDraft()) {
      this.scheduleRender();
    }
  }

  setBrushSize(size) {
    const num = toFiniteNumeric(size);
    if (!Number.isFinite(num)) return this.brushSize;
    const next = clamp(num, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE);
    const nextBlur = clamp(next, MIN_ENGINE_BLUR_SIZE, MAX_BRUSH_SIZE);
    const nextLiquify = clamp(next, MIN_LIQUIFY_SIZE, MAX_BRUSH_SIZE);
    if (
      this.brushSize === next &&
      this.blurSize === nextBlur &&
      this.liquifySize === nextLiquify
    ) {
      return this.brushSize;
    }
    this.brushSize = next;
    this.blurSize = nextBlur;
    this.liquifySize = nextLiquify;
    this._emit('state', this.getState());
    this.scheduleRender();
    return this.brushSize;
  }

  setBrushOpacity(opacity) {
    this.brushOpacity = clamp(Number(opacity), 0.01, 1.0);
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    if (this.hasActiveShapeDraft()) {
      this.scheduleRender();
    }
  }

  setPressureAffectsSize(enabled) {
    this.pressureAffectsSize = Boolean(enabled);
    this._emit('state', this.getState());
  }

  setFillTolerance(tolerance) {
    const next = clampFillTolerance(tolerance, this.fillTolerance);
    if (this.fillTolerance === next) return this.fillTolerance;
    this.fillTolerance = next;
    this._emit('state', this.getState());
    return this.fillTolerance;
  }

  setFillContiguous(contiguous) {
    const next = Boolean(contiguous);
    if (this.fillContiguous === next) return this.fillContiguous;
    this.fillContiguous = next;
    this._emit('state', this.getState());
    return this.fillContiguous;
  }

  // --- Shape Tool (#196), Blur Brush (#197), and Liquify / Warp Brush (#199) Controls ---

  _syncActiveShapeDraftStyle() {
    if (!this._shapeDraft || !this._shapeDraft.isActive) return;
    const activeMat = this.paletteStore.getActiveMaterial();
    this._shapeDraft.configure({
      paintMode: this.shapePaintMode,
      fillColor: this.brushColor,
      strokeColor: this.shapeStrokeColor,
      strokeWidth: this.shapeStrokeWidth,
      opacity: this.brushOpacity,
      maskIndex: activeMat ? activeMat.maskIndex : 0,
    });
  }

  _getPolygonCloseRadiusCanvas() {
    const safeZoom =
      Number.isFinite(this.viewport.zoom) && this.viewport.zoom > 0 ? this.viewport.zoom : 1;
    return Math.max(MIN_POLYGON_CLOSE_RADIUS_CANVAS, DEFAULT_POLYGON_CLOSE_RADIUS / safeZoom);
  }

  setShapeType(type) {
    const next = normalizeShapeType(type, this.shapeType);
    if (this.shapeType === next) return this.shapeType;
    if (this.hasActiveShapeDraft()) {
      this.cancelActiveShape({ silent: true });
    }
    this.shapeType = next;
    this._emit('state', this.getState());
    this.scheduleRender();
    return this.shapeType;
  }

  setShapePaintMode(mode) {
    const next = normalizeShapePaintMode(mode, this.shapePaintMode);
    if (this.shapePaintMode === next) return this.shapePaintMode;
    this.shapePaintMode = next;
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    this.scheduleRender();
    return this.shapePaintMode;
  }

  setShapeStrokeWidth(w) {
    const num = toFiniteNumeric(w);
    if (!Number.isFinite(num)) return this.shapeStrokeWidth;
    const next = clampShapeStrokeWidth(num, this.shapeStrokeWidth);
    if (this.shapeStrokeWidth === next) return this.shapeStrokeWidth;
    this.shapeStrokeWidth = next;
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    this.scheduleRender();
    return this.shapeStrokeWidth;
  }

  setShapeStrokeColor(hex) {
    const next = normalizeShapeColor(hex, this.shapeStrokeColor);
    if (this.shapeStrokeColor === next) return this.shapeStrokeColor;
    this.shapeStrokeColor = next;
    this._syncActiveShapeDraftStyle();
    this._emit('state', this.getState());
    this.scheduleRender();
    return this.shapeStrokeColor;
  }

  hasActiveShapeDraft() {
    return Boolean(this._shapeDraft && this._shapeDraft.isActive);
  }

  get polygonVertexCount() {
    return this.hasActiveShapeDraft() && this._shapeDraft.shapeType === SHAPE_TYPES.POLYGON
      ? this._shapeDraft.vertices.length : 0;
  }

  getShapePreviewGeometry() {
    if (!this.hasActiveShapeDraft()) return null;
    return this._shapeDraft.getPreviewGeometry({
      closeRadiusCanvas: this._getPolygonCloseRadiusCanvas(),
    });
  }

  cancelActiveShape({ silent = false } = {}) {
    if (!this._shapeDraft) {
      return { ok: false, cancelled: false, reason: 'no_active_shape' };
    }
    const hadActive = this._shapeDraft.isActive;
    const pid = this._shapePointerId;
    const layerId = this._shapeLayerId;
    this._shapeDraft.cancel();
    this._shapeDraft = null;
    this._shapeLayerId = null;
    this._shapePointerId = null;
    this._shapePointerType = null;
    this._shapeSawButtons = false;
    if (pid !== null && pid !== undefined) {
      this._releasePointerCaptureSafe(pid);
      this._markTrackedPointerEnded(pid, 'shape-cancel', { keepForTrailingUp: true });
    }
    if (!silent) {
      this._emit('shape:cancel', { layerId });
      this._emit('state', this.getState());
      this.render();
    }
    return { ok: hadActive, cancelled: hadActive, layerId };
  }

  commitActivePolygon() {
    if (
      !this._shapeDraft ||
      !this._shapeDraft.isActive ||
      this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON
    ) {
      return { ok: false, committed: false, changed: false, reason: 'no_active_polygon' };
    }
    const draft = this._shapeDraft;
    const layerId = this._shapeLayerId;
    this._syncActiveShapeDraftStyle();
    const res = draft.close();

    this._shapeDraft = null;
    this._shapeLayerId = null;
    this._shapePointerId = null;
    this._shapePointerType = null;
    this._shapeSawButtons = false;

    if (!res.committed || !res.geometry) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: false,
        committed: false,
        changed: false,
        reason: res.reason || 'insufficient_vertices',
      };
    }

    return this._commitShapeGeometry(layerId, res.geometry, res.style);
  }

  setBlurSize(px) {
    const num = toFiniteNumeric(px);
    if (!Number.isFinite(num)) return this.blurSize;
    const next = clamp(num, MIN_ENGINE_BLUR_SIZE, MAX_BRUSH_SIZE);
    this.setBrushSize(next);
    return this.blurSize;
  }

  setBlurStrength(v) {
    let next;
    if (typeof v === 'string' && v.trim().endsWith('%')) {
      next = clampBlurStrength(v, this.blurStrength);
    } else {
      const num = toFiniteNumeric(v);
      if (!Number.isFinite(num)) return this.blurStrength;
      next = clamp(num, MIN_BLUR_STRENGTH, MAX_BLUR_STRENGTH);
    }
    if (this.blurStrength === next) return this.blurStrength;
    this.blurStrength = next;
    this._emit('state', this.getState());
    return this.blurStrength;
  }

  hasActiveBlurSession() {
    return Boolean(this._blurSession);
  }

  cancelActiveBlur({ silent = false } = {}) {
    const active = this._blurSession;
    if (!active) {
      return { ok: false, cancelled: false, reason: 'no_active_blur' };
    }
    this._blurSession = null;
    this._releasePointerCaptureSafe(active.pointerId);
    this._markTrackedPointerEnded(active.pointerId, 'blur-cancel', { keepForTrailingUp: true });
    if (this.liveToolCtx) {
      this.liveToolCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    }
    if (!silent) {
      this._emit('blur:cancel', { layerId: active.layerId });
      this._emit('state', this.getState());
      this.render();
    }
    return { ok: true, cancelled: true, layerId: active.layerId };
  }

  setLiquifySize(px) {
    const num = toFiniteNumeric(px);
    if (!Number.isFinite(num)) return this.liquifySize;
    const next = clamp(num, MIN_LIQUIFY_SIZE, MAX_BRUSH_SIZE);
    this.setBrushSize(next);
    return this.liquifySize;
  }

  setLiquifyStrength(v) {
    const num = toFiniteNumeric(v);
    if (!Number.isFinite(num)) return this.liquifyStrength;
    const next = clamp(num, MIN_LIQUIFY_STRENGTH, MAX_LIQUIFY_STRENGTH);
    if (this.liquifyStrength === next) return this.liquifyStrength;
    this.liquifyStrength = next;
    this._emit('state', this.getState());
    return this.liquifyStrength;
  }

  hasActiveLiquifySession() {
    return Boolean(this._liquifySession);
  }

  cancelActiveLiquify({ silent = false } = {}) {
    const active = this._liquifySession;
    if (!active) {
      return { ok: false, cancelled: false, reason: 'no_active_liquify' };
    }
    active.session.cancel();
    this._liquifySession = null;
    this._releasePointerCaptureSafe(active.pointerId);
    this._markTrackedPointerEnded(active.pointerId, 'liquify-cancel', { keepForTrailingUp: true });
    if (this.liveToolCtx) {
      this.liveToolCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    }
    if (!silent) {
      this._emit('liquify:cancel', { layerId: active.layerId });
      this._emit('state', this.getState());
      this.render();
    }
    return { ok: true, cancelled: true, layerId: active.layerId };
  }

  /**
   * Register a provider returning the active canonical binary selection mask canvas
   * (Rectangular Marquee or Freehand Lasso) or null when no selection is active.
   */
  setSelectionMaskProvider(providerFn) {
    this._selectionMaskProvider = typeof providerFn === 'function' ? providerFn : null;
    this._displayTransformBounds = undefined;
  }

  /**
   * Register the active selection controller (LassoTool) so Move/Transform can snapshot,
   * transform, cancel-restore, and Undo/Redo selection contours in lockstep with pixels.
   */
  setSelectionController(controller) {
    if (this._unsubSelectionController) {
      this._unsubSelectionController();
      this._unsubSelectionController = null;
    }
    this._selectionController = controller || null;
    if (controller && typeof controller.getRegionMaskCanvas === 'function') {
      this._selectionMaskProvider = () => controller.getRegionMaskCanvas();
    }
    if (controller && typeof controller.subscribe === 'function') {
      this._unsubSelectionController = controller.subscribe(() => {
        this._displayTransformBounds = undefined;
        if (this.tool === TOOLS.MOVE && !this._transformSession) {
          this.scheduleRender();
        }
      });
    }
    this._displayTransformBounds = undefined;
  }

  isSelectionToolActive() {
    return Boolean(
      this._selectionController &&
        typeof this._selectionController.isActive === 'function' &&
        this._selectionController.isActive()
    );
  }

  getSelectionMaskCanvas() {
    if (!this._selectionMaskProvider) return null;
    try {
      return this._selectionMaskProvider() || null;
    } catch {
      return null;
    }
  }

  // --- Move, scale and rotate (Issue #89) ---

  _makeImageData(data, width, height) {
    return typeof ImageData !== 'undefined'
      ? new ImageData(data, width, height)
      : { data, width, height };
  }

  /**
   * Compute exact tight canvas-pixel bounding box for the current Move/Transform target:
   * - No active selection: all non-transparent pixels (`drawingA > 0 || committedA > 0`) on active layer.
   * - Active selection: strictly non-transparent pixels inside the selection mask on active layer.
   * - Empty target (or empty selection): returns `null` (NEVER falls back to full layer!).
   */
  getTransformTargetBounds(regionMaskCanvas = undefined) {
    const layer = this.layerStore.getActiveLayer();
    if (!layer) return null;
    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const resolvedMask =
      regionMaskCanvas !== undefined ? regionMaskCanvas : this.getSelectionMaskCanvas();
    if (resolvedMask && (resolvedMask.width !== w || resolvedMask.height !== h)) {
      return null;
    }
    const regionMaskData = this._extractRegionMaskData(resolvedMask);
    const drawingData = layer.drawingCtx.getImageData(0, 0, w, h).data;
    const committedData = layer.committedCtx.getImageData(0, 0, w, h).data;
    const res = computeTargetBounds({
      drawingData,
      committedData,
      width: w,
      height: h,
      regionMaskData,
    });
    return res.empty ? null : res.bounds;
  }

  hasActiveTransform() {
    return Boolean(this._transformSession);
  }

  hasTransformTarget() {
    if (this._transformSession && !this._transformSession.placement) {
      return true;
    }
    if (this._displayTransformBounds === undefined) {
      this._displayTransformBounds = this.getTransformTargetBounds();
    }
    return Boolean(this._displayTransformBounds);
  }

  canPaste() {
    const clip = this._clipboard;
    if (!clip) return false;
    if (this._transformSession?.placement) return false;
    const layer = this.layerStore.getActiveLayer();
    if (!layer) return false;
    return (
      clip.documentEpoch === this.layerStore.documentEpoch &&
      clip.layerId === layer.id &&
      clip.width === this.layerStore.width &&
      clip.height === this.layerStore.height
    );
  }

  getClipboardState() {
    const clip = this._clipboard;
    if (!clip) {
      return {
        hasEntry: false,
        canPaste: false,
        layerId: null,
        documentEpoch: null,
        hasSelection: false,
        sourceBounds: null,
      };
    }
    return {
      hasEntry: true,
      canPaste: this.canPaste(),
      layerId: clip.layerId,
      documentEpoch: clip.documentEpoch,
      hasSelection: clip.hasSelection,
      sourceBounds: { ...clip.sourceBounds },
    };
  }

  clearClipboard() {
    if (!this._clipboard) return false;
    this._clipboard = null;
    this._emit('clipboard', this.getClipboardState());
    this._emit('state', this.getState());
    return true;
  }

  getTransformState() {
    const s = this._transformSession;
    if (!s) {
      return {
        active: false,
        placingImage: false,
        isPaste: false,
        flipX: false,
        flipY: false,
        isDragging: false,
        isDirty: false,
        dragMode: null,
        layerId: this.layerStore.activeLayerId,
        hasSelection: Boolean(this.getSelectionMaskCanvas()),
        sourceBounds: null,
        currentBounds: null,
        deltaX: 0,
        deltaY: 0,
        scale: 1,
      };
    }
    return {
      active: true,
      placingImage: Boolean(s.placement),
      isPaste: Boolean(s.isPaste),
      flipX: Boolean(s.flipX),
      flipY: Boolean(s.flipY),
      isDragging: Boolean(s.drag),
      isDirty: Boolean(s.isDirty),
      dragMode: s.drag ? s.drag.mode : null,
      layerId: s.layerId,
      hasSelection: s.hasSelection,
      sourceBounds: { ...s.sourceBounds },
      currentBounds: { ...s.currentBounds },
      deltaX: s.currentBounds.x - s.sourceBounds.x,
      deltaY: s.currentBounds.y - s.sourceBounds.y,
      scale: s.sourceBounds.width > 0 ? s.currentBounds.width / s.sourceBounds.width : 1,
    };
  }

  // The original bitmap stays outside the document until the transform is accepted.
  // On success the session owns the bitmap, including its close() on commit/cancel.
  beginImagePlacement(image, name) {
    const size = getSourceSize(image);
    if (!size) return { ok: false, reason: 'invalid_image' };
    if (
      this._activeStroke ||
      this._transformSession ||
      this._blurSession ||
      this._liquifySession ||
      this.hasActiveShapeDraft()
    ) {
      return { ok: false, reason: 'busy' };
    }
    const { width, height, layers, maxLayers } = this.layerStore;
    if (
      layers.length >= maxLayers &&
      !this.layerStore.findEmptyUnusedLayer({ checkPixels: true })
    ) {
      return { ok: false, reason: 'max_layers_reached', maxLayers };
    }
    if (this.paletteStore.materials.length >= this.paletteStore.maxMaterials) {
      return {
        ok: false,
        reason: 'max_materials_reached',
        maxMaterials: this.paletteStore.maxMaterials,
      };
    }

    const scale = Math.min(1, width / size.width, height / size.height);
    const w = size.width * scale;
    const h = size.height * scale;
    const x = Math.round((width - w) / 2);
    const y = Math.round((height - h) / 2);
    const vp = this.viewport;
    const insets = this._measureChromeSafeInsets();
    if (
      vp.panX + x * vp.zoom < insets.left + 8 ||
      vp.panY + y * vp.zoom < insets.top + 8 ||
      vp.panX + (x + w) * vp.zoom > vp.viewportWidth - insets.right - 8 ||
      vp.panY + (y + h) * vp.zoom > vp.viewportHeight - insets.bottom - 8
    ) {
      this.fitToViewport();
    }

    const previousTool = this.tool;
    const selectionMode = this.isSelectionToolActive() ? this._selectionController.getMode() : null;
    this._selectionController?.deactivate?.();
    this.tool = TOOLS.MOVE;
    this._transformHoverHit = null;
    this._transformSession = {
      placement: { image, name, previousTool, selectionMode },
      layerId: null,
      hasSelection: false,
      sourceBounds: { x, y, ...size },
      currentBounds: { x, y, width: w, height: h },
      flipX: false,
      flipY: false,
      isDirty: true,
      drag: null,
    };
    this._emit('transform:start', { layerId: null, hasSelection: false, sourceBounds: { x, y, ...size } });
    this._emit('state', this.getState());
    this.scheduleRender();
    return { ok: true };
  }

  _clearTransformSession(session, { restoreTool = true } = {}) {
    this._transformSession = null;
    this._transformHoverHit = null;
    this._displayTransformBounds = undefined;
    if (session.placement) {
      if (restoreTool) {
        this.tool = session.placement.previousTool;
      }
      session.placement.image.close?.();
    } else if (session.isPaste && session.pasteMeta && restoreTool) {
      this.tool = session.pasteMeta.previousTool;
    }
  }

  _nextEmbeddedImageMaterialName() {
    const existingNames = new Set(
      this.paletteStore.getMaterials().map((m) => String(m.name || '').trim())
    );
    if (!existingNames.has(EMBEDDED_IMAGE_MATERIAL_NAME)) {
      return EMBEDDED_IMAGE_MATERIAL_NAME;
    }
    let suffix = 2;
    while (existingNames.has(`${EMBEDDED_IMAGE_MATERIAL_NAME} ${suffix}`)) {
      suffix += 1;
    }
    return `${EMBEDDED_IMAGE_MATERIAL_NAME} ${suffix}`;
  }

  _commitImagePlacement(session) {
    const { width, height } = this.layerStore;
    const ctx = this.scratchCompositeCtx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.clearRect(0, 0, width, height);
    drawPlacedImage(ctx, session);
    const pixels = ctx.getImageData(0, 0, width, height);
    this._clearTransformSession(session);

    const failPlacement = (failure) => {
      if (session.placement?.selectionMode) {
        this._selectionController?.activate(session.placement.selectionMode);
      }
      this._emit('state', this.getState());
      this.render();
      this._emit('placement:error', failure);
      return failure;
    };

    const { visibleCount, color: swatchColor } = analyzeVisiblePixels(pixels);
    if (visibleCount === 0) {
      return failPlacement({ ok: false, changed: false, reason: 'empty_image' });
    }
    const needsReuse = this.layerStore.layers.length >= this.layerStore.maxLayers;
    const reuseLayer = needsReuse
      ? this.layerStore.findEmptyUnusedLayer({ checkPixels: true })
      : null;
    if (needsReuse && !reuseLayer) {
      return failPlacement({
        ok: false,
        changed: false,
        reason: 'max_layers_reached',
        maxLayers: this.layerStore.maxLayers,
      });
    }
    if (this.paletteStore.materials.length >= this.paletteStore.maxMaterials) {
      return failPlacement({
        ok: false,
        changed: false,
        reason: 'max_materials_reached',
        maxMaterials: this.paletteStore.maxMaterials,
      });
    }

    const prevActiveMaterialId = this.paletteStore.activeMaterialId;
    const materialName = this._nextEmbeddedImageMaterialName();
    const matRes = this.paletteStore.addMaterial(
      {
        name: materialName,
        prompt: '',
        color: swatchColor,
        opacity: 1.0,
      },
      { select: true }
    );
    if (!matRes.ok) {
      return failPlacement({ ok: false, changed: false, ...matRes });
    }
    this._syncBrushFromActiveMaterial();

    let layer;
    let layerIndex;
    let prevActiveLayerId;
    let materialSnapshot = matRes.material;
    let materialIndex = this.paletteStore.materials.findIndex((m) => m.id === materialSnapshot.id);
    let materialReference = null;

    if (reuseLayer) {
      layer = reuseLayer;
      layerIndex = this.layerStore.getLayerIndex(reuseLayer.id);
      prevActiveLayerId = this.layerStore.activeLayerId;
      const prevName = reuseLayer.name;
      const prevAutoPreview = reuseLayer.autoPreviewEnabled;
      const prevVisible = reuseLayer.visible;
      const prevEditRevision = reuseLayer.editRevision;
      const placedName = session.placement.name;

      // Populate reused empty layer before notifying revision / active listeners.
      this.layerStore.clearPreview(reuseLayer.id);
      reuseLayer.drawingCtx.clearRect(0, 0, width, height);
      reuseLayer.drawingCtx.putImageData(pixels, 0, 0);
      reuseLayer.committedCtx.clearRect(0, 0, width, height);
      reuseLayer.semanticMask.clear();
      reuseLayer.semanticMask.applyBrushFootprint(
        { x: 0, y: 0, width, height },
        pixels,
        matRes.material.maskIndex
      );
      const placedMaskData = reuseLayer.semanticMask.cloneData();
      this.layerStore.renameLayer(reuseLayer.id, placedName);
      this.layerStore.setLayerAutoPreview(reuseLayer.id, false);
      this.layerStore.setLayerVisible(reuseLayer.id, true);
      let lastPlacedRevision = this.layerStore.incrementEditRevision(reuseLayer.id);
      this.layerStore.setActiveLayer(reuseLayer.id);

      this.history.push({
        type: 'image:place',
        label: `Place Image (${layer.name})`,
        layerId: layer.id,
        meta: {
          materialId: materialSnapshot.id,
          maskIndex: materialSnapshot.maskIndex,
          materialName: materialSnapshot.name,
          reusedLayer: true,
        },
        undo: () => {
          const target = this.layerStore.getLayer(layer.id);
          if (target) {
            target.drawingCtx.clearRect(0, 0, width, height);
            target.committedCtx.clearRect(0, 0, width, height);
            target.semanticMask.clear();
            this.layerStore.clearPreview(target.id);
            target.editRevision = prevEditRevision;
            this.layerStore.renameLayer(target.id, prevName);
            this.layerStore.setLayerAutoPreview(target.id, prevAutoPreview);
            this.layerStore.setLayerVisible(target.id, prevVisible);
            this.layerStore._emit('layer:revision', {
              layerId: target.id,
              editRevision: target.editRevision,
              generationCommit: false,
            });
            if (prevActiveLayerId && this.layerStore.getLayer(prevActiveLayerId)) {
              this.layerStore.setActiveLayer(prevActiveLayerId);
            }
          }
          if (this.paletteStore.getMaterial(materialSnapshot.id)) {
            materialReference = this.paletteStore.getMaterialReference(materialSnapshot.id);
            const delRes = this.paletteStore.deleteMaterial(materialSnapshot.id, {
              nextActiveId: prevActiveMaterialId,
            });
            if (delRes.ok) {
              materialSnapshot = delRes.removed;
              materialIndex = delRes.removedIndex;
            }
          }
          if (
            prevActiveMaterialId &&
            this.paletteStore.getMaterial(prevActiveMaterialId) &&
            this.paletteStore.activeMaterialId !== prevActiveMaterialId
          ) {
            this.paletteStore.setActiveMaterial(prevActiveMaterialId);
          }
          this._syncBrushFromActiveMaterial();
          this.scheduleRender();
        },
        redo: () => {
          const target = this.layerStore.getLayer(layer.id);
          const needMaterial = !this.paletteStore.getMaterial(materialSnapshot.id);
          if (!target) {
            return;
          }
          if (needMaterial && this.paletteStore.materials.length >= this.paletteStore.maxMaterials) {
            return;
          }
          if (needMaterial) {
            const restoreMatRes = this.paletteStore.restoreMaterial(
              materialSnapshot,
              materialIndex,
              { select: true, reference: materialReference }
            );
            if (!restoreMatRes.ok) {
              return;
            }
          } else {
            this.paletteStore.setActiveMaterial(materialSnapshot.id);
          }
          this.layerStore.clearPreview(target.id);
          target.drawingCtx.clearRect(0, 0, width, height);
          target.drawingCtx.putImageData(pixels, 0, 0);
          target.committedCtx.clearRect(0, 0, width, height);
          target.semanticMask.restoreData(placedMaskData.slice());
          this.layerStore.renameLayer(target.id, placedName);
          this.layerStore.setLayerAutoPreview(target.id, false);
          this.layerStore.setLayerVisible(target.id, true);
          lastPlacedRevision = Math.max(target.editRevision, lastPlacedRevision) + 1;
          target.editRevision = lastPlacedRevision;
          this.layerStore._emit('layer:revision', {
            layerId: target.id,
            editRevision: target.editRevision,
            generationCommit: false,
          });
          this.layerStore.setActiveLayer(target.id);
          this._syncBrushFromActiveMaterial();
          this.scheduleRender();
        },
      });
    } else {
      const layerRes = this.layerStore.addLayer({
        name: session.placement.name,
        insertAboveActive: false,
        initialPixels: pixels,
        autoPreviewEnabled: false,
      });
      if (!layerRes.ok) {
        this.paletteStore.deleteMaterial(matRes.material.id, {
          nextActiveId: prevActiveMaterialId,
        });
        this._syncBrushFromActiveMaterial();
        return failPlacement({ ok: false, changed: false, ...layerRes });
      }

      layer = layerRes.layer;
      layerIndex = layerRes.index;
      prevActiveLayerId = layerRes.prevActiveLayerId;
      layer.semanticMask.applyBrushFootprint(
        { x: 0, y: 0, width, height },
        pixels,
        matRes.material.maskIndex
      );

      this.history.push({
        type: 'image:place',
        label: `Place Image (${layer.name})`,
        layerId: layer.id,
        meta: {
          materialId: materialSnapshot.id,
          maskIndex: materialSnapshot.maskIndex,
          materialName: materialSnapshot.name,
        },
        undo: () => {
          if (this.layerStore.getLayer(layer.id)) {
            const layerDel = this.layerStore.deleteLayer(layer.id);
            if (!layerDel.ok) {
              return;
            }
            if (prevActiveLayerId && this.layerStore.getLayer(prevActiveLayerId)) {
              this.layerStore.setActiveLayer(prevActiveLayerId);
            }
          }
          if (this.paletteStore.getMaterial(materialSnapshot.id)) {
            materialReference = this.paletteStore.getMaterialReference(materialSnapshot.id);
            const delRes = this.paletteStore.deleteMaterial(materialSnapshot.id, {
              nextActiveId: prevActiveMaterialId,
            });
            if (delRes.ok) {
              materialSnapshot = delRes.removed;
              materialIndex = delRes.removedIndex;
            }
          }
          if (
            prevActiveMaterialId &&
            this.paletteStore.getMaterial(prevActiveMaterialId) &&
            this.paletteStore.activeMaterialId !== prevActiveMaterialId
          ) {
            this.paletteStore.setActiveMaterial(prevActiveMaterialId);
          }
          this._syncBrushFromActiveMaterial();
          this.scheduleRender();
        },
        redo: () => {
          const needLayer = !this.layerStore.getLayer(layer.id);
          const needMaterial = !this.paletteStore.getMaterial(materialSnapshot.id);
          if (needLayer && this.layerStore.layers.length >= this.layerStore.maxLayers) {
            return;
          }
          if (needMaterial && this.paletteStore.materials.length >= this.paletteStore.maxMaterials) {
            return;
          }
          if (needMaterial) {
            const restoreMatRes = this.paletteStore.restoreMaterial(
              materialSnapshot,
              materialIndex,
              { select: true, reference: materialReference }
            );
            if (!restoreMatRes.ok) {
              return;
            }
          } else {
            this.paletteStore.setActiveMaterial(materialSnapshot.id);
          }
          if (needLayer) {
            this.layerStore.restoreLayer(layer, layerIndex, layer.id, { bumpRevision: true });
          } else {
            this.layerStore.setActiveLayer(layer.id);
          }
          this._syncBrushFromActiveMaterial();
          this.scheduleRender();
        },
      });
    }

    this.render();
    const { id: layerId, editRevision } = layer;
    this._emit('transform:commit', {
      layerId,
      editRevision,
      materialId: materialSnapshot.id,
      maskIndex: materialSnapshot.maskIndex,
      hasSelection: false,
      sourceBounds: session.sourceBounds,
      dstBounds: session.currentBounds,
    });
    return {
      ok: true,
      changed: true,
      layerId,
      editRevision,
      materialId: materialSnapshot.id,
      maskIndex: materialSnapshot.maskIndex,
    };
  }

  /**
   * Lift target pixels (`drawingCanvas`, `committedCanvas`, `semanticMask`) and snapshot any
   * active selection to start a live, non-destructive Move/Transform session.
   * Returns `{ ok: false, reason: 'empty_selection' | 'empty_layer' }` when target has 0 pixels.
   */
  beginTransform(regionMaskCanvas = undefined) {
    if (this._transformSession) {
      return {
        ok: true,
        layerId: this._transformSession.layerId,
        sourceBounds: { ...this._transformSession.sourceBounds },
        currentBounds: { ...this._transformSession.currentBounds },
      };
    }

    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer' };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const resolvedMask =
      regionMaskCanvas !== undefined ? regionMaskCanvas : this.getSelectionMaskCanvas();
    const hasSelection = Boolean(resolvedMask);
    const regionMaskData = this._extractRegionMaskData(resolvedMask);

    const drawingData = layer.drawingCtx.getImageData(0, 0, w, h).data;
    const committedData = layer.committedCtx.getImageData(0, 0, w, h).data;
    const extracted = extractTransformTarget({
      drawingData,
      committedData,
      semanticMaskData: layer.semanticMask.data,
      width: w,
      height: h,
      regionMaskData,
    });

    if (extracted.empty || !extracted.sourceBounds) {
      return {
        ok: false,
        reason: hasSelection ? 'empty_selection' : 'empty_layer',
      };
    }

    const bw = extracted.sourceBounds.width;
    const bh = extracted.sourceBounds.height;

    // Pre-composite base (remaining) layer and lifted floating artwork once for crisp 60fps preview.
    const baseCompositeCanvas = createOffscreenCanvas(w, h);
    const baseCompCtx = baseCompositeCanvas.getContext('2d', { willReadFrequently: true });
    baseCompCtx.putImageData(this._makeImageData(extracted.baseCommittedData, w, h), 0, 0);
    const tmpBaseDraw = createOffscreenCanvas(w, h);
    tmpBaseDraw
      .getContext('2d', { willReadFrequently: true })
      .putImageData(this._makeImageData(extracted.baseDrawingData, w, h), 0, 0);
    baseCompCtx.drawImage(tmpBaseDraw, 0, 0);

    const liftedCompositeCanvas = createOffscreenCanvas(bw, bh);
    const liftCompCtx = liftedCompositeCanvas.getContext('2d', { willReadFrequently: true });
    liftCompCtx.putImageData(this._makeImageData(extracted.liftedCommittedData, bw, bh), 0, 0);
    const tmpLiftDraw = createOffscreenCanvas(bw, bh);
    tmpLiftDraw
      .getContext('2d', { willReadFrequently: true })
      .putImageData(this._makeImageData(extracted.liftedDrawingData, bw, bh), 0, 0);
    liftCompCtx.drawImage(tmpLiftDraw, 0, 0);

    const beforeSelection =
      hasSelection &&
      this._selectionController &&
      typeof this._selectionController.captureSelectionSnapshot === 'function'
        ? this._selectionController.captureSelectionSnapshot()
        : null;

    this._transformSession = {
      isPaste: false,
      documentEpoch: this.layerStore.documentEpoch,
      layerId: layer.id,
      width: w,
      height: h,
      hasSelection,
      beforeSelection,
      sourceBounds: { ...extracted.sourceBounds },
      currentBounds: { ...extracted.sourceBounds },
      flipX: false,
      flipY: false,
      baseDrawingData: extracted.baseDrawingData,
      baseCommittedData: extracted.baseCommittedData,
      baseSemanticData: extracted.baseSemanticData,
      liftedDrawingData: extracted.liftedDrawingData,
      liftedCommittedData: extracted.liftedCommittedData,
      liftedSemanticData: extracted.liftedSemanticData,
      baseCompositeCanvas,
      liftedCompositeCanvas,
      isDirty: false,
      drag: null,
    };
    this._displayTransformBounds = { ...extracted.sourceBounds };

    this._emit('transform:start', {
      layerId: layer.id,
      hasSelection,
      sourceBounds: { ...extracted.sourceBounds },
    });
    this._emit('state', this.getState());
    this.scheduleRender();

    return {
      ok: true,
      layerId: layer.id,
      hasSelection,
      sourceBounds: { ...extracted.sourceBounds },
      currentBounds: { ...extracted.sourceBounds },
    };
  }

  _applyTransformBounds(nextBounds) {
    const session = this._transformSession;
    if (!session || !nextBounds) return false;

    const w = Math.max(1e-4, Number(nextBounds.width));
    const h = Math.max(1e-4, Number(nextBounds.height));
    const x = Number(nextBounds.x);
    const y = Number(nextBounds.y);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(w) || !Number.isFinite(h)) {
      return false;
    }

    const angle = normalizeAngle(nextBounds.angle ?? session.currentBounds.angle ?? 0);
    if (!Number.isFinite(angle)) return false;
    session.currentBounds = { x, y, width: w, height: h };
    if (angle) session.currentBounds.angle = angle;
    session.isDirty =
      Boolean(session.placement || session.isPaste) ||
      isTransformDirty(session.sourceBounds, session.currentBounds, {
        flipX: Boolean(session.flipX),
        flipY: Boolean(session.flipY),
      });
    this._displayTransformBounds = { ...session.currentBounds };

    if (
      session.hasSelection &&
      !session.isPaste &&
      session.beforeSelection &&
      this._selectionController &&
      typeof this._selectionController.applyTransformedSelection === 'function'
    ) {
      this._selectionController.applyTransformedSelection(
        session.beforeSelection,
        session.sourceBounds,
        session.currentBounds,
        { flipX: Boolean(session.flipX), flipY: Boolean(session.flipY) }
      );
    }

    this._emit('state', this.getState());
    this.scheduleRender();
    return true;
  }

  /**
   * Flip the active selection (or whole active layer when no selection is active) horizontally
   * or vertically around its transform box center (Issue #357).
   * - If a transform/paste preview session is already active, flips the floating preview in-place
   *   without committing (base layer pixels stay 0-px mutated).
   * - Otherwise, performs an immediate in-place flip committed as 1 atomic Undo/Redo step.
   */
  _flipTransform(axis, regionMaskCanvas = undefined) {
    const isHorizontal = axis === 'horizontal';
    if (this._transformSession) {
      const session = this._transformSession;
      if (isHorizontal) {
        session.flipX = !session.flipX;
      } else {
        session.flipY = !session.flipY;
      }
      // Screen-axis reflection across box center commutes with rotation via F * R(theta) = R(-theta) * F.
      const nextAngle = normalizeAngle(-(session.currentBounds.angle || 0));
      const nextBounds = {
        x: session.currentBounds.x,
        y: session.currentBounds.y,
        width: session.currentBounds.width,
        height: session.currentBounds.height,
      };
      if (nextAngle) nextBounds.angle = nextAngle;
      this._applyTransformBounds(nextBounds);
      return {
        ok: true,
        changed: true,
        committed: false,
        activeTransform: true,
        axis,
        layerId: session.layerId,
        flipX: Boolean(session.flipX),
        flipY: Boolean(session.flipY),
        sourceBounds: { ...session.sourceBounds },
        currentBounds: { ...session.currentBounds },
      };
    }

    this.interruptActiveStroke('flip');
    const started = this.beginTransform(regionMaskCanvas);
    if (!started.ok) {
      return { ok: false, changed: false, reason: started.reason };
    }
    const session = this._transformSession;
    session.flipX = isHorizontal;
    session.flipY = !isHorizontal;
    session.isDirty = true;
    if (
      session.hasSelection &&
      session.beforeSelection &&
      this._selectionController &&
      typeof this._selectionController.applyTransformedSelection === 'function'
    ) {
      this._selectionController.applyTransformedSelection(
        session.beforeSelection,
        session.sourceBounds,
        session.currentBounds,
        { flipX: session.flipX, flipY: session.flipY }
      );
    }
    return this.commitTransform({
      label: isHorizontal ? 'Flip Horizontal' : 'Flip Vertical',
    });
  }

  flipHorizontal(regionMaskCanvas = undefined) {
    return this._flipTransform('horizontal', regionMaskCanvas);
  }

  flipVertical(regionMaskCanvas = undefined) {
    return this._flipTransform('vertical', regionMaskCanvas);
  }

  /**
   * Snapshot pixels (`drawingCanvas` + `committedCanvas` straight-alpha RGBA) and `semanticMask`
   * for the active selection (or whole active layer when no selection is active) into the
   * same-project, same-layer clipboard without mutating layer pixels or history (Issue #357).
   * Never includes unconfirmed AI preview overlays (`layer.previewCanvas`).
   */
  copySelection(regionMaskCanvas = undefined) {
    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer' };
    }
    if (this._transformSession?.placement) {
      return { ok: false, reason: 'busy' };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;

    // If a live transform/paste session is active on this layer, snapshot its floating artwork
    // (including any unapplied flip/scale/rotate/move) without mutating or closing the session.
    if (
      this._transformSession &&
      !this._transformSession.placement &&
      this._transformSession.layerId === layer.id
    ) {
      const session = this._transformSession;
      const emptyRgba = new Uint8ClampedArray(w * h * 4);
      const emptyMask = new Uint16Array(w * h);
      const composed = composeTransformedLayer({
        baseDrawingData: emptyRgba,
        baseCommittedData: emptyRgba,
        baseSemanticData: emptyMask,
        liftedDrawingData: session.liftedDrawingData,
        liftedCommittedData: session.liftedCommittedData,
        liftedSemanticData: session.liftedSemanticData,
        sourceBounds: session.sourceBounds,
        dstRect: session.currentBounds,
        width: w,
        height: h,
        flipX: Boolean(session.flipX),
        flipY: Boolean(session.flipY),
      });
      const copied = copyTransformTarget({
        drawingData: composed.drawingData,
        committedData: composed.committedData,
        semanticMaskData: composed.semanticData,
        width: w,
        height: h,
        regionMaskData: null,
      });
      if (copied.empty || !copied.sourceBounds) {
        return { ok: false, reason: session.hasSelection ? 'empty_selection' : 'empty_layer' };
      }
      this._clipboard = {
        documentEpoch: this.layerStore.documentEpoch,
        layerId: layer.id,
        width: w,
        height: h,
        hasSelection: Boolean(session.hasSelection),
        pixelCount: copied.pixelCount,
        sourceBounds: { ...copied.sourceBounds },
        drawingData: copied.drawingData,
        committedData: copied.committedData,
        semanticData: copied.semanticData,
      };
      this._emit('clipboard', this.getClipboardState());
      this._emit('state', this.getState());
      return {
        ok: true,
        documentEpoch: this._clipboard.documentEpoch,
        layerId: layer.id,
        hasSelection: this._clipboard.hasSelection,
        pixelCount: copied.pixelCount,
        sourceBounds: { ...copied.sourceBounds },
      };
    }

    if (
      this._activeStroke ||
      this._blurSession ||
      this._liquifySession ||
      this.hasActiveShapeDraft()
    ) {
      this.interruptActiveStroke('copy');
    }

    const resolvedMask =
      regionMaskCanvas !== undefined ? regionMaskCanvas : this.getSelectionMaskCanvas();
    const hasSelection = Boolean(resolvedMask);
    const regionMaskData = this._extractRegionMaskData(resolvedMask);

    const drawingData = layer.drawingCtx.getImageData(0, 0, w, h).data;
    const committedData = layer.committedCtx.getImageData(0, 0, w, h).data;
    const copied = copyTransformTarget({
      drawingData,
      committedData,
      semanticMaskData: layer.semanticMask.data,
      width: w,
      height: h,
      regionMaskData,
    });

    if (copied.empty || !copied.sourceBounds) {
      return {
        ok: false,
        reason: hasSelection ? 'empty_selection' : 'empty_layer',
      };
    }

    this._clipboard = {
      documentEpoch: this.layerStore.documentEpoch,
      layerId: layer.id,
      width: w,
      height: h,
      hasSelection,
      pixelCount: copied.pixelCount,
      sourceBounds: { ...copied.sourceBounds },
      drawingData: copied.drawingData,
      committedData: copied.committedData,
      semanticData: copied.semanticData,
    };

    this._emit('clipboard', this.getClipboardState());
    this._emit('state', this.getState());
    return {
      ok: true,
      documentEpoch: this._clipboard.documentEpoch,
      layerId: layer.id,
      hasSelection,
      pixelCount: copied.pixelCount,
      sourceBounds: { ...copied.sourceBounds },
    };
  }

  /**
   * Place a floating, transformable duplicate from the clipboard onto the SAME layer of the
   * SAME project inside a live transform session (Issue #357).
   * Base layer pixels remain 0-px mutated until `commitTransform()` (`✓` Apply).
   */
  pasteSelection() {
    const clip = this._clipboard;
    if (!clip) {
      return { ok: false, reason: 'no_clipboard' };
    }
    if (this._transformSession?.placement) {
      return { ok: false, reason: 'busy' };
    }
    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer' };
    }
    if (clip.documentEpoch !== this.layerStore.documentEpoch) {
      return { ok: false, reason: 'wrong_project' };
    }
    if (clip.layerId !== layer.id) {
      return { ok: false, reason: 'wrong_layer' };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    if (clip.width !== w || clip.height !== h) {
      return { ok: false, reason: 'size_mismatch' };
    }

    if (this._transformSession) {
      if (this._transformSession.isDirty) {
        this.commitTransform({ restoreTool: false });
      } else {
        this.cancelTransform({ silent: true, restoreTool: false });
      }
    } else if (
      this._activeStroke ||
      this._blurSession ||
      this._liquifySession ||
      this.hasActiveShapeDraft()
    ) {
      this.interruptActiveStroke('paste');
    }

    // Re-validate after interrupting any active interaction.
    const activeLayer = this.layerStore.getActiveLayer();
    if (
      !activeLayer ||
      activeLayer.id !== clip.layerId ||
      this.layerStore.documentEpoch !== clip.documentEpoch
    ) {
      return { ok: false, reason: 'wrong_layer' };
    }

    const baseDrawingData = new Uint8ClampedArray(activeLayer.drawingCtx.getImageData(0, 0, w, h).data);
    const baseCommittedData = new Uint8ClampedArray(activeLayer.committedCtx.getImageData(0, 0, w, h).data);
    const baseSemanticData = new Uint16Array(activeLayer.semanticMask.data);

    const liftedDrawingData = new Uint8ClampedArray(clip.drawingData);
    const liftedCommittedData = new Uint8ClampedArray(clip.committedData);
    const liftedSemanticData = new Uint16Array(clip.semanticData);

    const bw = clip.sourceBounds.width;
    const bh = clip.sourceBounds.height;

    const baseCompositeCanvas = createOffscreenCanvas(w, h);
    const baseCompCtx = baseCompositeCanvas.getContext('2d', { willReadFrequently: true });
    baseCompCtx.putImageData(this._makeImageData(baseCommittedData, w, h), 0, 0);
    const tmpBaseDraw = createOffscreenCanvas(w, h);
    tmpBaseDraw
      .getContext('2d', { willReadFrequently: true })
      .putImageData(this._makeImageData(baseDrawingData, w, h), 0, 0);
    baseCompCtx.drawImage(tmpBaseDraw, 0, 0);

    const liftedCompositeCanvas = createOffscreenCanvas(bw, bh);
    const liftCompCtx = liftedCompositeCanvas.getContext('2d', { willReadFrequently: true });
    liftCompCtx.putImageData(this._makeImageData(liftedCommittedData, bw, bh), 0, 0);
    const tmpLiftDraw = createOffscreenCanvas(bw, bh);
    tmpLiftDraw
      .getContext('2d', { willReadFrequently: true })
      .putImageData(this._makeImageData(liftedDrawingData, bw, bh), 0, 0);
    liftCompCtx.drawImage(tmpLiftDraw, 0, 0);

    const previousTool = this.tool;
    const selectionMode = this.isSelectionToolActive() ? this._selectionController.getMode() : null;
    this._selectionController?.deactivate?.();
    this.tool = TOOLS.MOVE;
    this._transformHoverHit = null;

    this._transformSession = {
      isPaste: true,
      pasteMeta: { previousTool, selectionMode },
      documentEpoch: this.layerStore.documentEpoch,
      layerId: activeLayer.id,
      width: w,
      height: h,
      hasSelection: false,
      beforeSelection: null,
      sourceBounds: { ...clip.sourceBounds },
      currentBounds: { ...clip.sourceBounds },
      flipX: false,
      flipY: false,
      baseDrawingData,
      baseCommittedData,
      baseSemanticData,
      liftedDrawingData,
      liftedCommittedData,
      liftedSemanticData,
      baseCompositeCanvas,
      liftedCompositeCanvas,
      isDirty: true,
      drag: null,
    };
    this._displayTransformBounds = { ...clip.sourceBounds };

    this._emit('transform:start', {
      layerId: activeLayer.id,
      isPaste: true,
      hasSelection: false,
      sourceBounds: { ...clip.sourceBounds },
    });
    this._emit('state', this.getState());
    this.scheduleRender();

    return {
      ok: true,
      isPaste: true,
      layerId: activeLayer.id,
      sourceBounds: { ...clip.sourceBounds },
      currentBounds: { ...clip.sourceBounds },
    };
  }

  /**
   * Programmatically update the active transform session by explicit bounds `{ x, y, width, height }`
   * or relative `{ deltaX, deltaY, scale }`. Optional angle is clockwise in radians.
   */
  updateTransform(patch = {}) {
    if (!this._transformSession) {
      const started = this.beginTransform();
      if (!started.ok) return started;
    }
    const session = this._transformSession;
    const sb = session.sourceBounds;

    let nextBounds;
    if (
      patch &&
      Number.isFinite(patch.x) &&
      Number.isFinite(patch.y) &&
      Number.isFinite(patch.width) &&
      Number.isFinite(patch.height)
    ) {
      nextBounds = {
        x: Number(patch.x),
        y: Number(patch.y),
        width: Number(patch.width),
        height: Number(patch.height),
      };
    } else {
      const scale =
        patch && Number.isFinite(patch.scale) && patch.scale > 0
          ? Number(patch.scale)
          : session.currentBounds.width / Math.max(1e-6, sb.width);
      const dx = patch && Number.isFinite(patch.deltaX) ? Number(patch.deltaX) : session.currentBounds.x - sb.x;
      const dy = patch && Number.isFinite(patch.deltaY) ? Number(patch.deltaY) : session.currentBounds.y - sb.y;
      nextBounds = {
        x: sb.x + dx,
        y: sb.y + dy,
        width: sb.width * scale,
        height: sb.height * scale,
      };
    }

    if (Number.isFinite(patch?.angle)) nextBounds.angle = patch.angle;
    this._applyTransformBounds(nextBounds);
    return {
      ok: true,
      layerId: session.layerId,
      isDirty: session.isDirty,
      sourceBounds: { ...session.sourceBounds },
      currentBounds: { ...session.currentBounds },
    };
  }

  _endTransformDrag(reason = 'pointerup') {
    const session = this._transformSession;
    if (!session || !session.drag) return false;
    const pid = session.drag.pointerId;
    session.drag = null;
    this._releasePointerCaptureSafe(pid);
    this._trackedPointers.delete(pid);
    if (!session.isDirty && reason !== 'keep-open') {
      this._transformSession = null;
      this._displayTransformBounds = undefined;
    }
    this._emit('state', this.getState());
    this.scheduleRender();
    return true;
  }

  /**
   * Cancel the active Move/Transform or Paste session cleanly, restoring original pixels,
   * `semanticMask`, and selection mask/contour with zero Undo entry or revision bump.
   */
  cancelTransform({ silent = false, restoreTool = true } = {}) {
    const session = this._transformSession;
    if (!session) {
      return { ok: false, reason: 'no_active_transform' };
    }
    if (session.drag) {
      const pid = session.drag.pointerId;
      session.drag = null;
      this._releasePointerCaptureSafe(pid);
      this._trackedPointers.delete(pid);
    }

    this._clearTransformSession(session, { restoreTool });
    if (!silent && restoreTool) {
      if (session.placement?.selectionMode) {
        this._selectionController?.activate(session.placement.selectionMode);
      } else if (session.isPaste && session.pasteMeta?.selectionMode) {
        this._selectionController?.activate(session.pasteMeta.selectionMode);
      }
    }

    if (
      session.hasSelection &&
      !session.isPaste &&
      session.beforeSelection &&
      this._selectionController &&
      typeof this._selectionController.restoreSelectionSnapshot === 'function'
    ) {
      this._selectionController.restoreSelectionSnapshot(session.beforeSelection);
    }

    if (!silent) {
      this._emit('transform:cancel', {
        layerId: session.layerId,
        isPaste: Boolean(session.isPaste),
        hasSelection: session.hasSelection,
      });
      this._emit('state', this.getState());
      this.render();
    }
    return { ok: true, layerId: session.layerId, isPaste: Boolean(session.isPaste) };
  }

  /**
   * Commit the active Move/Transform or Paste session onto the target layer (`drawingCanvas`,
   * `committedCanvas`, `semanticMask`, and selection contour) as ONE atomic Undo/Redo entry,
   * bumping `editRevision` to invalidate any stale pre-transform AI previews.
   */
  commitTransform({ label: explicitLabel = null, restoreTool = true } = {}) {
    const session = this._transformSession;
    if (!session) {
      return { ok: false, changed: false, reason: 'no_active_transform' };
    }

    if (session.drag) {
      const pid = session.drag.pointerId;
      session.drag = null;
      this._releasePointerCaptureSafe(pid);
      this._trackedPointers.delete(pid);
    }

    if (session.placement) return this._commitImagePlacement(session);

    // Strict same-project, same-layer guard for floating paste sessions (#357).
    if (session.isPaste) {
      if (session.documentEpoch !== this.layerStore.documentEpoch) {
        this._clearTransformSession(session, { restoreTool: false });
        this._emit('state', this.getState());
        this.render();
        return { ok: false, changed: false, reason: 'wrong_project' };
      }
      if (session.layerId !== this.layerStore.activeLayerId) {
        this._clearTransformSession(session, { restoreTool: false });
        this._emit('state', this.getState());
        this.render();
        return { ok: false, changed: false, reason: 'wrong_layer' };
      }
    }

    const layer = this.layerStore.getLayer(session.layerId);
    if (!layer || !session.isDirty) {
      this._clearTransformSession(session, { restoreTool });
      if (restoreTool && session.isPaste && session.pasteMeta?.selectionMode) {
        this._selectionController?.activate(session.pasteMeta.selectionMode);
      }
      if (
        session.hasSelection &&
        !session.isPaste &&
        session.beforeSelection &&
        this._selectionController &&
        typeof this._selectionController.restoreSelectionSnapshot === 'function'
      ) {
        this._selectionController.restoreSelectionSnapshot(session.beforeSelection);
      }
      this._emit('state', this.getState());
      this.render();
      return { ok: true, changed: false, reason: layer ? 'no_change' : 'layer_deleted' };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const sourceBounds = { ...session.sourceBounds };
    const dstBounds = { ...session.currentBounds };
    const flipX = Boolean(session.flipX);
    const flipY = Boolean(session.flipY);
    const dirtyRect = session.isPaste
      ? computeTransformDirtyRect(dstBounds, dstBounds, w, h)
      : computeTransformDirtyRect(sourceBounds, dstBounds, w, h);

    if (!dirtyRect) {
      this._clearTransformSession(session, { restoreTool });
      if (restoreTool && session.isPaste && session.pasteMeta?.selectionMode) {
        this._selectionController?.activate(session.pasteMeta.selectionMode);
      }
      this._emit('state', this.getState());
      this.render();
      return { ok: true, changed: false, reason: 'empty_dirty_rect' };
    }

    const beforeDrawing = layer.drawingCtx.getImageData(
      dirtyRect.x,
      dirtyRect.y,
      dirtyRect.width,
      dirtyRect.height
    );
    const beforeCommitted = layer.committedCtx.getImageData(
      dirtyRect.x,
      dirtyRect.y,
      dirtyRect.width,
      dirtyRect.height
    );
    const beforeMask = layer.semanticMask.readRect(dirtyRect);

    const composed = composeTransformedLayer({
      baseDrawingData: session.baseDrawingData,
      baseCommittedData: session.baseCommittedData,
      baseSemanticData: session.baseSemanticData,
      liftedDrawingData: session.liftedDrawingData,
      liftedCommittedData: session.liftedCommittedData,
      liftedSemanticData: session.liftedSemanticData,
      sourceBounds,
      dstRect: dstBounds,
      width: w,
      height: h,
      flipX,
      flipY,
    });

    const extractRgbaPatch = (fullData) => {
      const patch = new Uint8ClampedArray(dirtyRect.width * dirtyRect.height * 4);
      const rowBytes = dirtyRect.width * 4;
      for (let r = 0; r < dirtyRect.height; r += 1) {
        const srcOff = ((dirtyRect.y + r) * w + dirtyRect.x) * 4;
        patch.set(fullData.subarray(srcOff, srcOff + rowBytes), r * rowBytes);
      }
      return this._makeImageData(patch, dirtyRect.width, dirtyRect.height);
    };

    const afterDrawing = extractRgbaPatch(composed.drawingData);
    const afterCommitted = extractRgbaPatch(composed.committedData);
    const afterMask = new Uint16Array(dirtyRect.width * dirtyRect.height);
    for (let r = 0; r < dirtyRect.height; r += 1) {
      const srcOff = (dirtyRect.y + r) * w + dirtyRect.x;
      afterMask.set(
        composed.semanticData.subarray(srcOff, srcOff + dirtyRect.width),
        r * dirtyRect.width
      );
    }

    layer.drawingCtx.putImageData(afterDrawing, dirtyRect.x, dirtyRect.y);
    layer.committedCtx.putImageData(afterCommitted, dirtyRect.x, dirtyRect.y);
    layer.semanticMask.writeRect(dirtyRect, afterMask);

    // Finalize transformed selection mask & capture afterSelection for Undo/Redo.
    let afterSelection = null;
    const beforeSelection = session.beforeSelection;
    if (session.hasSelection && !session.isPaste && beforeSelection && this._selectionController) {
      if (typeof this._selectionController.applyTransformedSelection === 'function') {
        this._selectionController.applyTransformedSelection(
          beforeSelection,
          sourceBounds,
          dstBounds,
          { flipX, flipY }
        );
      }
      if (typeof this._selectionController.captureSelectionSnapshot === 'function') {
        afterSelection = this._selectionController.captureSelectionSnapshot();
      }
    }

    const isPaste = Boolean(session.isPaste);
    this._clearTransformSession(session, { restoreTool });
    if (restoreTool && isPaste && session.pasteMeta?.selectionMode) {
      this._selectionController?.activate(session.pasteMeta.selectionMode);
    }

    // Bump editRevision to clear layer.previewCanvas & invalidate in-flight stale AI previews!
    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    const hasSelection = session.hasSelection && !isPaste;
    const selectionController = this._selectionController;
    const isScaled =
      Math.abs(dstBounds.width - sourceBounds.width) > 1e-3 ||
      Math.abs(dstBounds.height - sourceBounds.height) > 1e-3;
    const isMoved =
      Math.abs(dstBounds.x - sourceBounds.x) > 1e-3 ||
      Math.abs(dstBounds.y - sourceBounds.y) > 1e-3;
    let label = explicitLabel;
    if (!label) {
      if (isPaste) {
        label = 'Paste';
      } else if ((flipX || flipY) && !isScaled && !isMoved && !dstBounds.angle) {
        label = flipX && !flipY ? 'Flip Horizontal' : !flipX && flipY ? 'Flip Vertical' : 'Flip';
      } else if (isScaled || dstBounds.angle || flipX || flipY) {
        label = hasSelection ? 'Transform Selection' : 'Transform Layer';
      } else {
        label = hasSelection ? 'Move Selection' : 'Move Layer';
      }
    }

    this.history.push({
      type: isPaste ? 'paste' : 'transform',
      label,
      layerId: layer.id,
      meta: {
        isPaste,
        hasSelection,
        flipX,
        flipY,
        sourceBounds,
        dstBounds,
        rect: { ...dirtyRect },
      },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, dirtyRect.x, dirtyRect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommitted, dirtyRect.x, dirtyRect.y);
        target.semanticMask.writeRect(dirtyRect, beforeMask);
        if (
          hasSelection &&
          selectionController &&
          typeof selectionController.restoreSelectionSnapshot === 'function'
        ) {
          selectionController.restoreSelectionSnapshot(beforeSelection);
        }
        this._displayTransformBounds = undefined;
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, dirtyRect.x, dirtyRect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommitted, dirtyRect.x, dirtyRect.y);
        target.semanticMask.writeRect(dirtyRect, afterMask);
        if (
          hasSelection &&
          selectionController &&
          typeof selectionController.restoreSelectionSnapshot === 'function'
        ) {
          selectionController.restoreSelectionSnapshot(afterSelection);
        }
        this._displayTransformBounds = undefined;
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
    });

    this._emit('transform:commit', {
      layerId: layer.id,
      editRevision,
      isPaste,
      hasSelection,
      flipX,
      flipY,
      sourceBounds,
      dstBounds,
      rect: { ...dirtyRect },
    });
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      changed: true,
      isPaste,
      layerId: layer.id,
      editRevision,
      hasSelection,
      flipX,
      flipY,
      sourceBounds,
      dstBounds,
    };
  }

  /**
   * One-shot convenience helper: lifts target pixels, applies `{ deltaX, deltaY, scale }` or
   * `{ x, y, width, height }`, and commits in ONE Undo entry.
   */
  applyLayerTransform(patch = {}, regionMaskCanvas = undefined) {
    this.interruptActiveStroke('apply-transform');
    const started = this.beginTransform(regionMaskCanvas);
    if (!started.ok) return started;
    this.updateTransform(patch);
    return this.commitTransform();
  }

  _handleTransformPointerDown(e, canvasPos, incomingType) {
    const activeBox = this._transformSession
      ? this._transformSession.currentBounds
      : this.getTransformTargetBounds();

    this._displayTransformBounds = activeBox ? { ...activeBox } : null;

    if (!activeBox) {
      // Empty layer or empty selection: strictly NO-OP (never pan viewport, never move whole layer!).
      this._transformHoverHit = null;
      this._trackedPointers.set(e.pointerId, {
        role: 'transform',
        pointerType: incomingType,
        strokeId: null,
        active: false,
        endReason: 'transform-empty',
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: false,
        role: 'transform',
      });
      return;
    }

    const hit = hitTestTransformBox(canvasPos, activeBox, this.viewport.zoom);
    if (!hit) {
      // Clicked outside transform box: commit pending dirty transform cleanly, never pan viewport!
      if (this._transformSession) {
        if (this._transformSession.isDirty) {
          this.commitTransform();
        } else {
          this.cancelTransform({ silent: false });
        }
      }
      this._transformHoverHit = null;
      this._trackedPointers.set(e.pointerId, {
        role: 'transform',
        pointerType: incomingType,
        strokeId: null,
        active: false,
        endReason: 'transform-outside',
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: false,
        role: 'transform',
      });
      return;
    }

    e.preventDefault();
    if (!this._transformSession) {
      const startRes = this.beginTransform();
      if (!startRes.ok) return;
    } else if (this._transformSession.drag) {
      this._endTransformDrag('keep-open');
    }

    const session = this._transformSession;
    this._setPointerCaptureSafe(e.pointerId);
    session.drag = {
      mode: hit,
      pointerId: e.pointerId,
      pointerType: incomingType,
      startPointer: { x: canvasPos.x, y: canvasPos.y },
      startRect: { ...session.currentBounds },
      sawButtons: typeof e.buttons === 'number' && e.buttons > 0,
    };
    this._transformHoverHit = hit;
    this._trackedPointers.set(e.pointerId, {
      role: 'transform',
      pointerType: incomingType,
      strokeId: null,
      active: true,
      endReason: null,
    });
    this._pruneTrackedPointers();
    this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
      isDrawing: false,
      role: 'transform',
    });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  _updateTransformDragFromPoint(canvasPos, shiftKey = false) {
    const session = this._transformSession;
    if (!session || !session.drag) return;
    const drag = session.drag;
    let nextBounds;
    if (drag.mode === 'rotate') {
      const rect = drag.startRect;
      const radius = Math.hypot(canvasPos.x - rect.x - rect.width / 2, canvasPos.y - rect.y - rect.height / 2);
      if (radius * this.viewport.zoom < 2) return;
      nextBounds = { ...rect, angle: computeRotation(rect, drag.startPointer, canvasPos, shiftKey || this.snapRotation) };
    } else if (drag.mode === 'move') {
      const isUnscaled =
        Math.abs(drag.startRect.width - session.sourceBounds.width) < 1e-4 &&
        Math.abs(drag.startRect.height - session.sourceBounds.height) < 1e-4;
      nextBounds = computeMovedRect(drag.startRect, drag.startPointer, canvasPos, {
        snapToInteger: isUnscaled,
      });
    } else {
      nextBounds = computeScaledRect(session.sourceBounds, drag.startRect, drag.mode, canvasPos);
    }
    this._applyTransformBounds(nextBounds);
  }

  _extractRegionMaskData(regionMaskCanvas) {
    if (!regionMaskCanvas) return null;
    const w = this.layerStore.width;
    const h = this.layerStore.height;
    if (regionMaskCanvas.width !== w || regionMaskCanvas.height !== h) {
      throw new RangeError(
        `Region mask dimensions (${regionMaskCanvas.width}x${regionMaskCanvas.height}) do not match canvas (${w}x${h}).`
      );
    }
    const rctx = regionMaskCanvas.getContext('2d', { willReadFrequently: true });
    return rctx.getImageData(0, 0, w, h).data;
  }

  _applyFillMaskResult(layer, fillRes, { color, opacity, labelPrefix = 'Fill', meta = {} }) {
    if (!fillRes || !fillRes.mask || !fillRes.bounds || fillRes.filledCount <= 0) {
      return {
        ok: false,
        reason: (fillRes && fillRes.reason) || 'empty',
        filledCount: 0,
        bounds: null,
      };
    }

    const rect = fillRes.bounds;
    const beforeDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const workingData = new Uint8ClampedArray(beforeDrawing.data);
    const committedRectData = fillRes.fringe
      ? layer.committedCtx.getImageData(rect.x, rect.y, rect.width, rect.height).data
      : null;
    const beforeMask = layer.semanticMask.readRect(rect);

    const activeMat = this.paletteStore.getActiveMaterial();
    const colorRgb = parseHexColor(color);
    const applyRes = applyFillToLayerData({
      drawingData: workingData,
      committedData: committedRectData,
      mask: fillRes.mask,
      fringe: fillRes.fringe,
      bounds: rect,
      width: this.layerStore.width,
      colorRgb,
      opacity,
      semanticMask: layer.semanticMask,
      maskIndex: activeMat ? activeMat.maskIndex : 0,
    });

    if (!applyRes.changed) {
      return { ok: false, reason: 'no_change', filledCount: 0, bounds: { ...rect } };
    }

    const workingImg =
      typeof ImageData !== 'undefined'
        ? new ImageData(workingData, rect.width, rect.height)
        : { data: workingData, width: rect.width, height: rect.height };
    layer.drawingCtx.putImageData(workingImg, rect.x, rect.y);

    const afterDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const afterMask = layer.semanticMask.readRect(rect);
    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    this.history.push(
      createPixelPatchCommand({
        type: 'fill',
        label: activeMat ? `${labelPrefix} (${activeMat.name})` : labelPrefix,
        layerId: layer.id,
        rect,
        beforeData: beforeDrawing,
        afterData: afterDrawing,
        applyPatch: (targetLayerId, imgData, patchRect) => {
          if (!this.layerStore.getLayer(targetLayerId)) return;
          this.layerStore.putLayerDrawingImageData(targetLayerId, imgData, patchRect.x, patchRect.y);
          this.layerStore.incrementEditRevision(targetLayerId);
          this.scheduleRender();
        },
        onUndoExtra: () => {
          const target = this.layerStore.getLayer(layer.id);
          if (target) target.semanticMask.writeRect(rect, beforeMask);
        },
        onRedoExtra: () => {
          const target = this.layerStore.getLayer(layer.id);
          if (target) target.semanticMask.writeRect(rect, afterMask);
        },
        meta: {
          tool: TOOLS.FILL,
          color,
          opacity,
          materialId: activeMat ? activeMat.id : null,
          filledCount: fillRes.filledCount,
          fringeCount: fillRes.fringeCount || 0,
          ...meta,
        },
      })
    );

    this._emit('fill:commit', {
      layerId: layer.id,
      editRevision,
      rect: { ...rect },
      filledCount: fillRes.filledCount,
      fringeCount: fillRes.fringeCount || 0,
    });
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      layerId: layer.id,
      editRevision,
      filledCount: fillRes.filledCount,
      fringeCount: fillRes.fringeCount || 0,
      bounds: { ...rect },
    };
  }

  /**
   * Photoshop-behavior Paint Bucket flood fill at exact canvas pixel coordinates `(canvasX, canvasY)`.
   * Samples boundaries from the active layer's composite (`committed + drawing`), clips strictly to
   * any active selection mask, tags filled pixels in `semanticMask`, bumps `editRevision`, and
   * pushes ONE atomic Undo/Redo patch.
   */
  floodFillAt(canvasX, canvasY, options = {}) {
    this.interruptActiveStroke('flood-fill');
    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer', filledCount: 0, bounds: null };
    }

    const color = typeof options.color === 'string' && options.color.trim() ? options.color.trim() : this.brushColor;
    const opacity = clamp(
      options.opacity !== undefined ? Number(options.opacity) : this.brushOpacity,
      0.01,
      1.0
    );
    const tolerance = clampFillTolerance(
      options.tolerance !== undefined ? options.tolerance : this.fillTolerance,
      this.fillTolerance
    );
    const contiguous =
      options.contiguous !== undefined ? Boolean(options.contiguous) : this.fillContiguous;
    const regionMaskCanvas =
      options.regionMaskCanvas !== undefined ? options.regionMaskCanvas : this.getSelectionMaskCanvas();

    const compositeImg = this.layerStore.getLayerCompositeImageData(layer.id);
    const regionMaskData = this._extractRegionMaskData(regionMaskCanvas);

    const fillRes = computeFloodFillMask({
      compositeData: compositeImg.data,
      width: this.layerStore.width,
      height: this.layerStore.height,
      seedX: canvasX,
      seedY: canvasY,
      regionMaskData,
      tolerance,
      contiguous,
    });

    return this._applyFillMaskResult(layer, fillRes, {
      color,
      opacity,
      labelPrefix: 'Fill',
      meta: {
        seedX: Math.floor(Number(canvasX)),
        seedY: Math.floor(Number(canvasY)),
        tolerance,
        contiguous,
        masked: Boolean(regionMaskCanvas),
      },
    });
  }

  /**
   * Sample the rendered visible artwork composite at exact canvas coordinates `(canvasX, canvasY)`.
   * Composites all visible layers' `committedCanvas` + `drawingCanvas` bottom-to-top in straight-alpha
   * RGBA (respecting `layer.visible` and `layer.opacity`) — strictly excluding checkerboard,
   * selection marquee/lasso outlines, semantic overlays, and unconfirmed previews.
   */
  sampleVisibleColorAt(canvasX, canvasY) {
    const cx = Number(canvasX);
    const cy = Number(canvasY);
    if (!Number.isFinite(cx) || !Number.isFinite(cy)) {
      return { ok: false, reason: 'out_of_bounds', x: NaN, y: NaN };
    }
    const px = Math.floor(cx);
    const py = Math.floor(cy);
    if (px < 0 || py < 0 || px >= this.layerStore.width || py >= this.layerStore.height) {
      return { ok: false, reason: 'out_of_bounds', x: px, y: py };
    }

    let outR = 0;
    let outG = 0;
    let outB = 0;
    let outA = 0;

    for (const layer of this.layerStore.getLayers()) {
      if (!layer.visible) continue;
      const layerOpacity = clamp(Number(layer.opacity), 0, 1);
      if (layerOpacity <= 0) continue;

      const committed = layer.committedCtx.getImageData(px, py, 1, 1).data;
      const drawing = layer.drawingCtx.getImageData(px, py, 1, 1).data;

      let lr = 0;
      let lg = 0;
      let lb = 0;
      let la = 0;

      const ca = committed[3] / 255;
      if (ca > 0) {
        lr = committed[0];
        lg = committed[1];
        lb = committed[2];
        la = ca;
      }

      const da = drawing[3] / 255;
      if (da > 0) {
        const nextLa = da + la * (1 - da);
        if (nextLa > 0) {
          const dw = la * (1 - da);
          lr = (drawing[0] * da + lr * dw) / nextLa;
          lg = (drawing[1] * da + lg * dw) / nextLa;
          lb = (drawing[2] * da + lb * dw) / nextLa;
          la = nextLa;
        }
      }

      if (la <= 0) continue;

      const effA = la * layerOpacity;
      const nextOutA = effA + outA * (1 - effA);
      if (nextOutA > 0) {
        const ow = outA * (1 - effA);
        outR = (lr * effA + outR * ow) / nextOutA;
        outG = (lg * effA + outG * ow) / nextOutA;
        outB = (lb * effA + outB * ow) / nextOutA;
        outA = nextOutA;
      }
    }

    const alpha = Math.round(outA * 255);
    if (alpha <= 0) {
      return { ok: false, reason: 'transparent', x: px, y: py, alpha: 0 };
    }

    const r = clamp(Math.round(outR), 0, 255);
    const g = clamp(Math.round(outG), 0, 255);
    const b = clamp(Math.round(outB), 0, 255);
    const hex = rgbToHex(r, g, b);
    return { ok: true, x: px, y: py, r, g, b, alpha, hex };
  }

  /**
   * Eyedropper tool action at exact canvas coordinates `(canvasX, canvasY)`:
   * - Samples the rendered visible artwork composite (all visible layers' committed + drawing pixels).
   * - Out-of-bounds or fully transparent pixels are strict no-ops.
   * - Searches ONLY the currently selected object's swatches (`active.paletteColors`) for an exact
   *   RGB hex match without switching active object, active layer, pixels, or semantic masks:
   *     * Matched: selects that existing swatch and restores its saved per-swatch opacity (#349).
   *     * Unmatched: appends the color to the active object's swatches inheriting current brush
   *       opacity and selects it immediately without creating duplicates.
   */
  pickColorAt(canvasX, canvasY) {
    const sample = this.sampleVisibleColorAt(canvasX, canvasY);
    if (!sample.ok) {
      return {
        ok: false,
        picked: false,
        reason: sample.reason,
        x: sample.x,
        y: sample.y,
      };
    }

    const active = this.paletteStore.getActiveMaterial();
    if (!active) {
      return {
        ok: false,
        picked: false,
        reason: 'no_active_material',
        x: sample.x,
        y: sample.y,
      };
    }

    const matchedExisting = active.paletteColors.includes(sample.hex);
    const res = matchedExisting
      ? this.selectMaterialPaletteColor(active.id, sample.hex)
      : this.addMaterialPaletteColor(active.id, sample.hex);
    if (!res.ok) {
      return {
        ok: false,
        picked: false,
        reason: res.reason || 'palette_update_failed',
        x: sample.x,
        y: sample.y,
      };
    }

    const detail = {
      materialId: active.id,
      color: sample.hex,
      opacity: res.material.opacity,
      added: !matchedExisting,
      matchedExisting,
      x: sample.x,
      y: sample.y,
    };
    this._emit('eyedropper:pick', detail);
    return { ok: true, picked: true, ...detail };
  }

  /**
   * Photoshop-behavior foreground fill (`Alt+Backspace` / `Option+Delete`):
   * fills the entire active selection (even across internal strokes), or the entire active layer
   * when no selection is active, as ONE atomic Undo/Redo step.
   */
  fillSelectionWithColor(regionMaskCanvas = undefined, options = {}) {
    this.interruptActiveStroke('fill-selection');
    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer', filledCount: 0, bounds: null };
    }

    const resolvedMask =
      regionMaskCanvas !== undefined ? regionMaskCanvas : this.getSelectionMaskCanvas();
    const color = typeof options.color === 'string' && options.color.trim() ? options.color.trim() : this.brushColor;
    const opacity = clamp(
      options.opacity !== undefined ? Number(options.opacity) : this.brushOpacity,
      0.01,
      1.0
    );
    const regionMaskData = this._extractRegionMaskData(resolvedMask);

    const fillRes = computeSelectionFillMask({
      width: this.layerStore.width,
      height: this.layerStore.height,
      regionMaskData,
    });

    return this._applyFillMaskResult(layer, fillRes, {
      color,
      opacity,
      labelPrefix: resolvedMask ? 'Fill Selection' : 'Fill Canvas',
      meta: {
        mode: 'selection-fill',
        masked: Boolean(resolvedMask),
      },
    });
  }

  /**
   * Photoshop-behavior Delete Selection (`Delete` / `Backspace`):
   * simultaneously clears BOTH `drawingCanvas` and `committedCanvas` plus `semanticMask`
   * strictly inside the active selection mask to canonical transparent `(0, 0, 0, 0)` in ONE
   * atomic Undo/Redo step, leaving all pixels outside the selection byte-for-byte untouched.
   */
  deleteSelectionPixels(regionMaskCanvas = null) {
    this.interruptActiveStroke('delete-selection');
    const layer = this.layerStore.getActiveLayer();
    if (!layer) {
      return { ok: false, reason: 'no_layer', clearedCount: 0, bounds: null };
    }

    const resolvedMask =
      regionMaskCanvas !== null && regionMaskCanvas !== undefined
        ? regionMaskCanvas
        : this.getSelectionMaskCanvas();
    if (!resolvedMask) {
      return { ok: false, reason: 'no_selection', clearedCount: 0, bounds: null };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const regionMaskData = this._extractRegionMaskData(resolvedMask);
    const selRes = computeSelectionFillMask({ width: w, height: h, regionMaskData });
    if (!selRes.mask || !selRes.bounds || selRes.filledCount <= 0) {
      return { ok: false, reason: 'no_selection', clearedCount: 0, bounds: null };
    }

    const rect = selRes.bounds;
    const beforeDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const beforeCommitted = layer.committedCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const beforeMask = layer.semanticMask.readRect(rect);

    const nextDrawingData = new Uint8ClampedArray(beforeDrawing.data);
    const nextCommittedData = new Uint8ClampedArray(beforeCommitted.data);

    let drawingChanged = false;
    let committedChanged = false;
    let maskChanged = false;
    let clearedCount = 0;

    for (let row = 0; row < rect.height; row += 1) {
      const fullRow = (rect.y + row) * w + rect.x;
      const rectRow = row * rect.width;
      for (let col = 0; col < rect.width; col += 1) {
        const fullIdx = fullRow + col;
        if (!selRes.mask[fullIdx]) continue;

        const p = (rectRow + col) * 4;
        let pixelHadContent = false;

        if (
          nextDrawingData[p] !== 0 ||
          nextDrawingData[p + 1] !== 0 ||
          nextDrawingData[p + 2] !== 0 ||
          nextDrawingData[p + 3] !== 0
        ) {
          nextDrawingData[p] = 0;
          nextDrawingData[p + 1] = 0;
          nextDrawingData[p + 2] = 0;
          nextDrawingData[p + 3] = 0;
          drawingChanged = true;
          pixelHadContent = true;
        }

        if (
          nextCommittedData[p] !== 0 ||
          nextCommittedData[p + 1] !== 0 ||
          nextCommittedData[p + 2] !== 0 ||
          nextCommittedData[p + 3] !== 0
        ) {
          nextCommittedData[p] = 0;
          nextCommittedData[p + 1] = 0;
          nextCommittedData[p + 2] = 0;
          nextCommittedData[p + 3] = 0;
          committedChanged = true;
          pixelHadContent = true;
        }

        if (layer.semanticMask.data[fullIdx] !== 0) {
          layer.semanticMask.data[fullIdx] = 0;
          maskChanged = true;
          pixelHadContent = true;
        }

        if (pixelHadContent) {
          clearedCount += 1;
        }
      }
    }

    if (!drawingChanged && !committedChanged && !maskChanged) {
      return { ok: false, reason: 'no_change', clearedCount: 0, bounds: { ...rect } };
    }

    const mkImg = (data) =>
      typeof ImageData !== 'undefined'
        ? new ImageData(data, rect.width, rect.height)
        : { data, width: rect.width, height: rect.height };

    if (drawingChanged) {
      layer.drawingCtx.putImageData(mkImg(nextDrawingData), rect.x, rect.y);
    }
    if (committedChanged) {
      layer.committedCtx.putImageData(mkImg(nextCommittedData), rect.x, rect.y);
    }

    const afterDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const afterCommitted = layer.committedCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const afterMask = layer.semanticMask.readRect(rect);
    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    this.history.push({
      type: 'delete-selection',
      label: 'Delete Selection',
      layerId: layer.id,
      meta: {
        rect: { ...rect },
        clearedCount,
        selectedCount: selRes.filledCount,
      },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommitted, rect.x, rect.y);
        target.semanticMask.writeRect(rect, beforeMask);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommitted, rect.x, rect.y);
        target.semanticMask.writeRect(rect, afterMask);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
    });

    this._emit('selection:delete', {
      layerId: layer.id,
      editRevision,
      rect: { ...rect },
      clearedCount,
    });
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      layerId: layer.id,
      editRevision,
      clearedCount,
      selectedCount: selRes.filledCount,
      bounds: { ...rect },
    };
  }

  setSpacePan(pressed) {
    const next = Boolean(pressed);
    if (this._spacePressed === next) return;
    this._spacePressed = next;
    this._emit('state', this.getState());
  }

  setZoom(nextZoom, anchorLocalX, anchorLocalY) {
    let ax = anchorLocalX;
    let ay = anchorLocalY;
    if (!Number.isFinite(ax) || !Number.isFinite(ay)) {
      const center = this._getSafeViewportCenter();
      if (!Number.isFinite(ax)) ax = center.x;
      if (!Number.isFinite(ay)) ay = center.y;
    }
    this.viewport = setViewportZoom(this.viewport, nextZoom, ax, ay);
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  zoomBy(factor, anchorLocalX, anchorLocalY) {
    let ax = anchorLocalX;
    let ay = anchorLocalY;
    if (!Number.isFinite(ax) || !Number.isFinite(ay)) {
      const center = this._getSafeViewportCenter();
      if (!Number.isFinite(ax)) ax = center.x;
      if (!Number.isFinite(ay)) ay = center.y;
    }
    this.viewport = zoomAtPoint(this.viewport, factor, ax, ay);
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  zoomIn() {
    this.zoomBy(1.25);
  }

  zoomOut() {
    this.zoomBy(0.8);
  }

  resetZoom100() {
    this.setZoom(1.0);
  }

  fitToViewport(padding = 32) {
    this.viewport = fitCanvasInViewport(this.viewport, {
      padding,
      safeInsets: this._measureChromeSafeInsets(),
    });
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  panBy(deltaCssX, deltaCssY) {
    this.viewport = panViewport(this.viewport, deltaCssX, deltaCssY);
    this._emit('viewport', { ...this.viewport });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  screenToCanvas(clientX, clientY) {
    const rect = this.displayCanvas.getBoundingClientRect();
    return screenToCanvas(clientX, clientY, rect, this.viewport);
  }

  canvasToScreen(canvasX, canvasY) {
    const rect = this.displayCanvas.getBoundingClientRect();
    return canvasToScreen(canvasX, canvasY, rect, this.viewport);
  }

  getActiveLayerImageData(rect = null) {
    const layer = this.layerStore.getActiveLayer();
    return this.layerStore.getLayerCompositeImageData(layer.id, rect);
  }

  exportActiveLayerPngBase64() {
    return this.layerStore.exportLayerPngBase64();
  }

  exportActiveLayerPngBlob() {
    return this.layerStore.exportLayerPngBlob();
  }

  hasActiveStroke(layerId = null) {
    if (!this._activeStroke || !this._currentStrokeMeta) return false;
    return layerId ? this._currentStrokeMeta.layerId === layerId : true;
  }

  _buildLiveStrokeSnapshot(layerId = this.layerStore.activeLayerId) {
    const layer = this.layerStore.getLayer(layerId);
    if (!layer) {
      throw new Error(`Unknown layerId: ${layerId}`);
    }
    const stroke = this._activeStroke;
    const meta = this._currentStrokeMeta;
    if (!stroke || !meta || meta.layerId !== layer.id) {
      return null;
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const lctx = this.liveExportCtx;
    const isEraser = stroke.tool === TOOLS.ERASER;

    // Composite committed + drawing + live in-progress scratch stroke non-destructively.
    lctx.save();
    lctx.setTransform(1, 0, 0, 1, 0, 0);
    lctx.globalCompositeOperation = 'source-over';
    lctx.globalAlpha = 1.0;
    lctx.clearRect(0, 0, w, h);
    lctx.drawImage(layer.committedCanvas, 0, 0);
    lctx.drawImage(layer.drawingCanvas, 0, 0);
    if (isEraser) {
      lctx.globalCompositeOperation = 'destination-out';
      lctx.globalAlpha = 1.0;
      lctx.drawImage(this.strokeCanvas, 0, 0);
    } else {
      lctx.globalCompositeOperation = 'source-over';
      lctx.globalAlpha = stroke.opacity;
      lctx.drawImage(this.strokeCanvas, 0, 0);
    }
    lctx.restore();

    // Compute a non-destructive live semanticMask snapshot without mutating layer state or history.
    const liveMask = this._liveExportMask;
    liveMask.data.set(layer.semanticMask.data);
    const pad = Math.ceil(stroke.bounds.maxSize / 2) + 4;
    const rect = clampBoundsToCanvas(stroke.bounds, w, h, pad);
    if (rect) {
      const postCompositeRect = lctx.getImageData(rect.x, rect.y, rect.width, rect.height);
      if (isEraser) {
        liveMask.applyEraseComposite(rect, postCompositeRect);
      } else {
        const activeMat = this.paletteStore.getActiveMaterial();
        if (activeMat) {
          const strokeRectImg = this.strokeCtx.getImageData(
            rect.x,
            rect.y,
            rect.width,
            rect.height
          );
          liveMask.applyBrushFootprint(rect, strokeRectImg, activeMat.maskIndex, postCompositeRect);
        }
      }
    }

    return {
      layer,
      compositeCanvas: this.liveExportCanvas,
      semanticMask: liveMask,
      strokeId: meta.strokeId,
      moveSeq: this._activeStrokeMoveSeq,
      pointCount: stroke.points.length,
    };
  }

  getLiveLayerSemanticMask(layerId = this.layerStore.activeLayerId) {
    const targetLayerId = layerId || this.layerStore.activeLayerId;
    const snap = this._buildLiveStrokeSnapshot(targetLayerId);
    if (snap) {
      return snap.semanticMask;
    }
    return this.layerStore.getLayerSemanticMask(targetLayerId);
  }

  /**
   * Export layer API input including any active mid-stroke pixels and semanticMask
   * non-destructively (never mutates drawingCanvas, committedCanvas, semanticMask, or undo history).
   */
  exportLayerApiInput(layerId = this.layerStore.activeLayerId, options = {}) {
    const targetLayerId = layerId || this.layerStore.activeLayerId;
    if (options.includeLiveStroke !== false && !options.compositeCanvas && !options.semanticMask) {
      const snap = this._buildLiveStrokeSnapshot(targetLayerId);
      if (snap) {
        return this.layerStore.exportLayerApiInput(targetLayerId, {
          ...options,
          compositeCanvas: snap.compositeCanvas,
          semanticMask: snap.semanticMask,
        });
      }
    }
    return this.layerStore.exportLayerApiInput(targetLayerId, options);
  }

  /**
   * Clear both drawing and committed pixels on the active layer as an undoable step.
   */
  clearActiveLayer() {
    this.interruptActiveStroke('clear-layer');
    const layer = this.layerStore.getActiveLayer();
    if (!layer) return false;

    const rect = { x: 0, y: 0, width: this.layerStore.width, height: this.layerStore.height };
    const beforeDrawing = this.layerStore.getLayerDrawingImageData(layer.id, rect);
    const beforeCommitted = this.layerStore.getLayerCommittedImageData(layer.id, rect);
    const beforeMask = layer.semanticMask.cloneData();
    if (
      !hasAnyVisiblePixel(beforeDrawing) &&
      !hasAnyVisiblePixel(beforeCommitted) &&
      !layer.semanticMask.hasAnyAssigned()
    ) {
      return false;
    }

    layer.drawingCtx.clearRect(0, 0, rect.width, rect.height);
    layer.committedCtx.clearRect(0, 0, rect.width, rect.height);
    layer.semanticMask.clear();
    const afterDrawing = this.layerStore.getLayerDrawingImageData(layer.id, rect);
    const afterCommitted = this.layerStore.getLayerCommittedImageData(layer.id, rect);
    const afterMask = layer.semanticMask.cloneData();
    this.layerStore.incrementEditRevision(layer.id);

    this.history.push({
      type: 'clear',
      label: 'Clear Layer',
      layerId: layer.id,
      meta: { rect },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, 0, 0);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommitted, 0, 0);
        target.semanticMask.restoreData(beforeMask);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, 0, 0);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommitted, 0, 0);
        target.semanticMask.restoreData(afterMask);
        this.layerStore.incrementEditRevision(layer.id);
        this.scheduleRender();
      },
    });

    this._emit('state', this.getState());
    this.scheduleRender();
    return true;
  }

  undo() {
    if (this._transformSession?.placement || this._transformSession?.isPaste) {
      this.cancelTransform();
      return null;
    }
    this.interruptActiveStroke('undo');
    const entry = this.history.undo();
    if (entry) {
      this._emit('state', this.getState());
      this.render();
    }
    return entry;
  }

  redo() {
    if (this._transformSession?.placement || this._transformSession?.isPaste) {
      this.cancelTransform();
      return null;
    }
    this.interruptActiveStroke('redo');
    const entry = this.history.redo();
    if (entry) {
      this._emit('state', this.getState());
      this.render();
    }
    return entry;
  }

  _pruneTrackedPointers() {
    if (this._trackedPointers.size <= 32) return;
    for (const [pid, entry] of this._trackedPointers) {
      if (!entry.active) {
        this._trackedPointers.delete(pid);
        if (this._trackedPointers.size <= 24) break;
      }
    }
  }

  _markTrackedPointerEnded(pointerId, reason, { keepForTrailingUp = false } = {}) {
    if (pointerId === null || pointerId === undefined) return;
    if (!keepForTrailingUp) {
      this._trackedPointers.delete(pointerId);
      return;
    }
    const existing = this._trackedPointers.get(pointerId);
    if (existing) {
      this._trackedPointers.set(pointerId, {
        ...existing,
        active: false,
        endReason: reason,
      });
      this._pruneTrackedPointers();
    }
  }

  // --- Internal Shape (#196), Blur (#197), and Liquify (#199) Session Handlers ---

  _syncLiveToolCanvasRect(rgbaData, rect) {
    if (!this.liveToolCtx || !rgbaData || !rect || rect.width <= 0 || rect.height <= 0) {
      return;
    }
    const patch = extractRgbaRect(rgbaData, this.layerStore.width, rect);
    if (!patch) return;
    this.liveToolCtx.putImageData(this._makeImageData(patch, rect.width, rect.height), rect.x, rect.y);
  }

  _handleDblClick(e) {
    if (this._destroyed) return;
    if (
      this.tool === TOOLS.SHAPE &&
      this.hasActiveShapeDraft() &&
      this._shapeDraft.shapeType === SHAPE_TYPES.POLYGON &&
      this._shapeDraft.vertices.length >= 3
    ) {
      e.preventDefault();
      this.commitActivePolygon();
    }
  }

  _handleKeyDown(e) {
    if (this._destroyed || !e) return;
    if (e.key === 'Escape') {
      if (this.hasActiveShapeDraft()) {
        e.preventDefault();
        this.cancelActiveShape();
        return;
      }
      if (this._blurSession) {
        e.preventDefault();
        this.cancelActiveBlur();
        return;
      }
      if (this._liquifySession) {
        e.preventDefault();
        this.cancelActiveLiquify();
        return;
      }
    }
    if (
      e.key === 'Enter' &&
      !e.metaKey &&
      !e.ctrlKey &&
      !e.altKey &&
      !isTextInputFocused() &&
      this.hasActiveShapeDraft() &&
      this._shapeDraft.shapeType === SHAPE_TYPES.POLYGON
    ) {
      e.preventDefault();
      this.commitActivePolygon();
    }
  }

  _commitShapeGeometry(layerId, geometry, style = null) {
    const layer = this.layerStore.getLayer(layerId) || this.layerStore.getActiveLayer();
    if (!layer || !geometry) {
      this._emit('state', this.getState());
      this.render();
      return { ok: false, committed: false, changed: false, reason: 'no_layer' };
    }

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const activeMat = this.paletteStore.getActiveMaterial();
    const paintMode = style?.paintMode ?? this.shapePaintMode;
    const fillColor = style?.fillColor ?? this.brushColor;
    const strokeColor = style?.strokeColor ?? this.shapeStrokeColor;
    const strokeWidth = style?.strokeWidth ?? this.shapeStrokeWidth;
    const opacity = style?.opacity ?? this.brushOpacity;
    const maskIndex = activeMat ? activeMat.maskIndex : 0;

    const regionMaskCanvas = this.getSelectionMaskCanvas();
    const regionMaskData = this._extractRegionMaskData(regionMaskCanvas);

    const raster = rasterizeShapeMask({
      geometry,
      shapeType: geometry.shapeType,
      width: w,
      height: h,
      paintMode,
      strokeWidth,
      regionMaskData,
    });

    if (!raster || !raster.bounds || raster.paintedCount <= 0) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: false,
        committed: false,
        changed: false,
        reason: (raster && raster.reason) || 'empty',
        paintedCount: 0,
        bounds: null,
      };
    }

    const rect = raster.bounds;
    const beforeDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const workingData = new Uint8ClampedArray(beforeDrawing.data);
    const beforeMask = layer.semanticMask.readRect(rect);

    const applyRes = applyShapeToLayerBuffers({
      width: w,
      height: h,
      drawingData: workingData,
      raster,
      paintMode,
      fillColor,
      strokeColor,
      strokeWidth,
      opacity,
      semanticMask: layer.semanticMask,
      maskIndex,
      regionMaskData,
    });

    if (!applyRes.changed) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: false,
        committed: false,
        changed: false,
        reason: applyRes.reason || 'no_change',
        paintedCount: 0,
        bounds: null,
      };
    }

    if (applyRes.drawingChanged) {
      layer.drawingCtx.putImageData(
        this._makeImageData(workingData, rect.width, rect.height),
        rect.x,
        rect.y
      );
    }

    const afterDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
    const afterMask = layer.semanticMask.readRect(rect);
    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    const shapeLabel =
      geometry.shapeType === SHAPE_TYPES.ELLIPSE
        ? 'Ellipse'
        : geometry.shapeType === SHAPE_TYPES.POLYGON
          ? 'Polygon'
          : 'Rectangle';
    const label = activeMat ? `Shape ${shapeLabel} (${activeMat.name})` : `Shape ${shapeLabel}`;

    this.history.push({
      type: 'shape',
      label,
      layerId: layer.id,
      meta: {
        tool: TOOLS.SHAPE,
        shapeType: geometry.shapeType,
        paintMode,
        strokeWidth,
        strokeColor,
        fillColor,
        opacity,
        materialId: activeMat ? activeMat.id : null,
        masked: Boolean(regionMaskCanvas),
        rect: { ...rect },
      },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, rect.x, rect.y);
        target.semanticMask.writeRect(rect, beforeMask);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'shape',
          action: 'undo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, rect.x, rect.y);
        target.semanticMask.writeRect(rect, afterMask);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'shape',
          action: 'redo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
    });

    const payload = {
      type: 'shape',
      action: 'commit',
      layerId: layer.id,
      editRevision,
      shapeType: geometry.shapeType,
      paintMode,
      rect: { ...rect },
      paintedCount: applyRes.paintedCount,
    };
    this._emit('shape:commit', payload);
    this._emit('change', payload);
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      committed: true,
      changed: true,
      layerId: layer.id,
      editRevision,
      shapeType: geometry.shapeType,
      paintedCount: applyRes.paintedCount,
      bounds: { ...rect },
    };
  }

  _handleShapePointerDown(e, canvasPos, incomingType, layer) {
    e.preventDefault();
    const activeMat = this.paletteStore.getActiveMaterial();

    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      if (
        !this._shapeDraft ||
        !this._shapeDraft.isActive ||
        this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON ||
        this._shapeLayerId !== layer.id
      ) {
        this._shapeDraft = new ShapeDraftSession({
          shapeType: SHAPE_TYPES.POLYGON,
          paintMode: this.shapePaintMode,
          fillColor: this.brushColor,
          strokeColor: this.shapeStrokeColor,
          strokeWidth: this.shapeStrokeWidth,
          opacity: this.brushOpacity,
          maskIndex: activeMat ? activeMat.maskIndex : 0,
        });
        this._shapeLayerId = layer.id;
      } else {
        this._syncActiveShapeDraftStyle();
      }

      const res = this._shapeDraft.pointerDown(canvasPos, {
        closeRadiusCanvas: this._getPolygonCloseRadiusCanvas(),
      });

      this._trackedPointers.set(e.pointerId, {
        role: 'shape',
        pointerType: incomingType,
        strokeId: null,
        active: false,
        endReason: res.committed ? 'polygon-close' : 'polygon-vertex',
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: true,
        role: 'shape',
      });

      if (res.committed && res.geometry) {
        const layerId = this._shapeLayerId;
        this._shapeDraft = null;
        this._shapeLayerId = null;
        this._shapePointerId = null;
        this._shapePointerType = null;
        this._shapeSawButtons = false;
        this._commitShapeGeometry(layerId, res.geometry, res.style);
      } else {
        this._emit('state', this.getState());
        this.scheduleRender();
      }
      return;
    }

    // Rectangle / Ellipse drag draft
    this._setPointerCaptureSafe(e.pointerId);
    this._shapeDraft = new ShapeDraftSession({
      shapeType: this.shapeType,
      paintMode: this.shapePaintMode,
      fillColor: this.brushColor,
      strokeColor: this.shapeStrokeColor,
      strokeWidth: this.shapeStrokeWidth,
      opacity: this.brushOpacity,
      maskIndex: activeMat ? activeMat.maskIndex : 0,
    });
    this._shapeLayerId = layer.id;
    this._shapePointerId = e.pointerId;
    this._shapePointerType = incomingType;
    this._shapeSawButtons = typeof e.buttons === 'number' && e.buttons > 0;

    this._shapeDraft.pointerDown(canvasPos, { constrain: Boolean(e.shiftKey) });

    this._trackedPointers.set(e.pointerId, {
      role: 'shape',
      pointerType: incomingType,
      strokeId: null,
      active: true,
      endReason: null,
    });
    this._pruneTrackedPointers();
    this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
      isDrawing: true,
      role: 'shape',
    });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  _commitActiveShapeDrag(reason, point = null, { constrain = undefined, keepForTrailingUp = false } = {}) {
    const draft = this._shapeDraft;
    if (!draft || !draft.isActive || draft.shapeType === SHAPE_TYPES.POLYGON) {
      return { ok: false, committed: false, changed: false, reason: 'no_active_shape_drag' };
    }
    const pid = this._shapePointerId;
    const layerId = this._shapeLayerId;
    const opts = constrain !== undefined ? { constrain: Boolean(constrain) } : {};
    const res = point ? draft.pointerUp(point, opts) : draft.commit();

    this._shapeDraft = null;
    this._shapeLayerId = null;
    this._shapePointerId = null;
    this._shapePointerType = null;
    this._shapeSawButtons = false;

    if (pid !== null && pid !== undefined) {
      this._releasePointerCaptureSafe(pid);
      this._markTrackedPointerEnded(pid, reason, { keepForTrailingUp });
    }

    if (!res.committed || !res.geometry) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: false,
        committed: false,
        changed: false,
        reason: res.reason || 'degenerate_shape',
      };
    }

    return this._commitShapeGeometry(layerId, res.geometry, res.style);
  }

  _handleBlurPointerDown(e, canvasPos, incomingType, layer) {
    e.preventDefault();
    this._setPointerCaptureSafe(e.pointerId);

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const beforeDrawing = layer.drawingCtx.getImageData(0, 0, w, h);
    const beforeCommitted = layer.committedCtx.getImageData(0, 0, w, h);
    const beforeUnified = compositeUnifiedLayerRgba(beforeCommitted.data, beforeDrawing.data);
    const regionMaskCanvas = this.getSelectionMaskCanvas();
    const regionMaskData = this._extractRegionMaskData(regionMaskCanvas);

    const session = new BlurBrushSession({
      width: w,
      height: h,
      rgbaData: new Uint8ClampedArray(beforeUnified),
      regionMaskData,
      brushSize: this.blurSize,
      strength: this.blurStrength,
      captureBeforeSnapshot: false,
    });

    this.liveToolCtx.putImageData(
      this._makeImageData(new Uint8ClampedArray(beforeUnified), w, h),
      0,
      0
    );

    const stepRes = session.begin(canvasPos.x, canvasPos.y);
    if (stepRes.stepDirtyRect) {
      this._syncLiveToolCanvasRect(session.getWorkingData(), stepRes.stepDirtyRect);
    }

    this._blurSession = {
      session,
      layerId: layer.id,
      pointerId: e.pointerId,
      pointerType: incomingType,
      sawButtons: typeof e.buttons === 'number' && e.buttons > 0,
      beforeDrawing,
      beforeCommitted,
      beforeUnified,
      regionMaskData,
      blurSize: this.blurSize,
      blurStrength: this.blurStrength,
    };

    this._trackedPointers.set(e.pointerId, {
      role: 'blur',
      pointerType: incomingType,
      strokeId: null,
      active: true,
      endReason: null,
    });
    this._pruneTrackedPointers();
    this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
      isDrawing: true,
      role: 'blur',
    });
    this._emit('blur:start', {
      layerId: layer.id,
      pointerType: incomingType,
      point: canvasPos,
    });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  _commitActiveBlur(reason, { keepForTrailingUp = false } = {}) {
    const active = this._blurSession;
    if (!active) {
      return { ok: false, changed: false, reason: 'no_active_blur' };
    }
    this._blurSession = null;
    this._releasePointerCaptureSafe(active.pointerId);
    this._markTrackedPointerEnded(active.pointerId, reason, { keepForTrailingUp });

    const res = active.session.finish();
    if (this.liveToolCtx) {
      this.liveToolCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    }

    const layer = this.layerStore.getLayer(active.layerId);
    if (!layer || !res.changed || !res.dirtyRect) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: Boolean(layer),
        changed: false,
        reason: layer ? 'no_change' : 'layer_deleted',
      };
    }

    const w = this.layerStore.width;
    const rect = res.dirtyRect;
    const workingData = res.workingData;
    const beforeUnified = active.beforeUnified;
    const regionMaskData = active.regionMaskData;

    const beforeDrawingPatch = extractRgbaRect(active.beforeDrawing.data, w, rect);
    const beforeCommittedPatch = extractRgbaRect(active.beforeCommitted.data, w, rect);
    const afterDrawingPatch = new Uint8ClampedArray(beforeDrawingPatch);
    const afterCommittedPatch = new Uint8ClampedArray(beforeCommittedPatch);

    let anyMutated = false;
    for (let row = 0; row < rect.height; row += 1) {
      const fullRow = (rect.y + row) * w + rect.x;
      const rectRow = row * rect.width;
      for (let col = 0; col < rect.width; col += 1) {
        const fullIdx = fullRow + col;
        const fullP = fullIdx * 4;
        if (regionMaskData && regionMaskData[fullP + 3] < SELECTION_ALPHA_THRESHOLD) {
          continue;
        }
        if (
          workingData[fullP] !== beforeUnified[fullP] ||
          workingData[fullP + 1] !== beforeUnified[fullP + 1] ||
          workingData[fullP + 2] !== beforeUnified[fullP + 2] ||
          workingData[fullP + 3] !== beforeUnified[fullP + 3]
        ) {
          const rectP = (rectRow + col) * 4;
          afterDrawingPatch[rectP] = workingData[fullP];
          afterDrawingPatch[rectP + 1] = workingData[fullP + 1];
          afterDrawingPatch[rectP + 2] = workingData[fullP + 2];
          afterDrawingPatch[rectP + 3] = workingData[fullP + 3];
          afterCommittedPatch[rectP] = 0;
          afterCommittedPatch[rectP + 1] = 0;
          afterCommittedPatch[rectP + 2] = 0;
          afterCommittedPatch[rectP + 3] = 0;
          anyMutated = true;
        }
      }
    }

    if (!anyMutated) {
      this._emit('state', this.getState());
      this.render();
      return { ok: true, changed: false, reason: 'no_change' };
    }

    const beforeDrawingImg = this._makeImageData(beforeDrawingPatch, rect.width, rect.height);
    const beforeCommittedImg = this._makeImageData(beforeCommittedPatch, rect.width, rect.height);
    const afterDrawingImg = this._makeImageData(afterDrawingPatch, rect.width, rect.height);
    const afterCommittedImg = this._makeImageData(afterCommittedPatch, rect.width, rect.height);

    layer.drawingCtx.putImageData(afterDrawingImg, rect.x, rect.y);
    layer.committedCtx.putImageData(afterCommittedImg, rect.x, rect.y);

    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    this.history.push({
      type: 'blur',
      label: 'Blur',
      layerId: layer.id,
      meta: {
        tool: TOOLS.BLUR,
        blurSize: active.blurSize,
        blurStrength: active.blurStrength,
        masked: Boolean(regionMaskData),
        finalizeReason: reason,
        rect: { ...rect },
      },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawingImg, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommittedImg, rect.x, rect.y);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'blur',
          action: 'undo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawingImg, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommittedImg, rect.x, rect.y);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'blur',
          action: 'redo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
    });

    const payload = {
      type: 'blur',
      action: 'commit',
      layerId: layer.id,
      editRevision,
      rect: { ...rect },
      reason,
    };
    this._emit('blur:commit', payload);
    this._emit('change', payload);
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      changed: true,
      layerId: layer.id,
      editRevision,
      dirtyRect: { ...rect },
    };
  }

  _handleLiquifyPointerDown(e, canvasPos, incomingType, layer) {
    e.preventDefault();
    this._setPointerCaptureSafe(e.pointerId);

    const w = this.layerStore.width;
    const h = this.layerStore.height;
    const beforeDrawing = layer.drawingCtx.getImageData(0, 0, w, h);
    const beforeCommitted = layer.committedCtx.getImageData(0, 0, w, h);
    const beforeUnified = compositeUnifiedLayerRgba(beforeCommitted.data, beforeDrawing.data);
    const beforeSemanticMask = layer.semanticMask.cloneData();
    const regionMaskCanvas = this.getSelectionMaskCanvas();
    const regionMaskData = this._extractRegionMaskData(regionMaskCanvas);

    const session = new LiquifyBrushSession({
      width: w,
      height: h,
      rgbaData: beforeUnified,
      semanticMaskData: beforeSemanticMask,
      regionMaskData,
      brushSize: this.liquifySize,
      strength: this.liquifyStrength,
      mutateInPlace: false,
    });
    session.begin(canvasPos.x, canvasPos.y);

    this.liveToolCtx.putImageData(
      this._makeImageData(new Uint8ClampedArray(beforeUnified), w, h),
      0,
      0
    );

    this._liquifySession = {
      session,
      layerId: layer.id,
      pointerId: e.pointerId,
      pointerType: incomingType,
      sawButtons: typeof e.buttons === 'number' && e.buttons > 0,
      beforeDrawing,
      beforeCommitted,
      beforeUnified,
      beforeSemanticMask,
      regionMaskData,
      liquifySize: this.liquifySize,
      liquifyStrength: this.liquifyStrength,
    };

    this._trackedPointers.set(e.pointerId, {
      role: 'liquify',
      pointerType: incomingType,
      strokeId: null,
      active: true,
      endReason: null,
    });
    this._pruneTrackedPointers();
    this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
      isDrawing: true,
      role: 'liquify',
    });
    this._emit('liquify:start', {
      layerId: layer.id,
      pointerType: incomingType,
      point: canvasPos,
    });
    this._emit('state', this.getState());
    this.scheduleRender();
  }

  _commitActiveLiquify(reason, { keepForTrailingUp = false } = {}) {
    const active = this._liquifySession;
    if (!active) {
      return { ok: false, changed: false, reason: 'no_active_liquify' };
    }
    this._liquifySession = null;
    this._releasePointerCaptureSafe(active.pointerId);
    this._markTrackedPointerEnded(active.pointerId, reason, { keepForTrailingUp });

    const res = active.session.finish();
    if (this.liveToolCtx) {
      this.liveToolCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    }

    const layer = this.layerStore.getLayer(active.layerId);
    if (!layer || !res.changed || !res.dirtyRect) {
      this._emit('state', this.getState());
      this.render();
      return {
        ok: Boolean(layer),
        changed: false,
        reason: layer ? 'no_change' : 'layer_deleted',
      };
    }

    const w = this.layerStore.width;
    const rect = res.dirtyRect;
    const workingRgba = res.workingRgba;
    const workingMask = res.workingSemanticMask;
    const beforeUnified = active.beforeUnified;
    const beforeSemanticMask = active.beforeSemanticMask;
    const regionMaskData = active.regionMaskData;

    const beforeDrawingPatch = extractRgbaRect(active.beforeDrawing.data, w, rect);
    const beforeCommittedPatch = extractRgbaRect(active.beforeCommitted.data, w, rect);
    const beforeMaskPatch = extractSemanticRect(beforeSemanticMask, w, rect);

    const afterDrawingPatch = new Uint8ClampedArray(beforeDrawingPatch);
    const afterCommittedPatch = new Uint8ClampedArray(beforeCommittedPatch);
    const afterMaskPatch = new Uint16Array(beforeMaskPatch);

    let anyRgbaChanged = false;
    let anyMaskChanged = false;

    for (let row = 0; row < rect.height; row += 1) {
      const fullRow = (rect.y + row) * w + rect.x;
      const rectRow = row * rect.width;
      for (let col = 0; col < rect.width; col += 1) {
        const fullIdx = fullRow + col;
        const fullP = fullIdx * 4;
        if (regionMaskData && regionMaskData[fullP + 3] < SELECTION_ALPHA_THRESHOLD) {
          continue;
        }
        const rectIdx = rectRow + col;
        const rectP = rectIdx * 4;

        if (
          workingRgba[fullP] !== beforeUnified[fullP] ||
          workingRgba[fullP + 1] !== beforeUnified[fullP + 1] ||
          workingRgba[fullP + 2] !== beforeUnified[fullP + 2] ||
          workingRgba[fullP + 3] !== beforeUnified[fullP + 3]
        ) {
          afterDrawingPatch[rectP] = workingRgba[fullP];
          afterDrawingPatch[rectP + 1] = workingRgba[fullP + 1];
          afterDrawingPatch[rectP + 2] = workingRgba[fullP + 2];
          afterDrawingPatch[rectP + 3] = workingRgba[fullP + 3];
          afterCommittedPatch[rectP] = 0;
          afterCommittedPatch[rectP + 1] = 0;
          afterCommittedPatch[rectP + 2] = 0;
          afterCommittedPatch[rectP + 3] = 0;
          anyRgbaChanged = true;
        }

        if (workingMask && workingMask[fullIdx] !== beforeSemanticMask[fullIdx]) {
          afterMaskPatch[rectIdx] = workingMask[fullIdx];
          anyMaskChanged = true;
        }
      }
    }

    if (!anyRgbaChanged && !anyMaskChanged) {
      this._emit('state', this.getState());
      this.render();
      return { ok: true, changed: false, reason: 'no_change' };
    }

    const beforeDrawingImg = this._makeImageData(beforeDrawingPatch, rect.width, rect.height);
    const beforeCommittedImg = this._makeImageData(beforeCommittedPatch, rect.width, rect.height);
    const afterDrawingImg = this._makeImageData(afterDrawingPatch, rect.width, rect.height);
    const afterCommittedImg = this._makeImageData(afterCommittedPatch, rect.width, rect.height);

    if (anyRgbaChanged) {
      layer.drawingCtx.putImageData(afterDrawingImg, rect.x, rect.y);
      layer.committedCtx.putImageData(afterCommittedImg, rect.x, rect.y);
    }
    if (anyMaskChanged) {
      layer.semanticMask.writeRect(rect, afterMaskPatch);
    }

    const editRevision = this.layerStore.incrementEditRevision(layer.id);

    this.history.push({
      type: 'liquify',
      label: 'Liquify',
      layerId: layer.id,
      meta: {
        tool: TOOLS.LIQUIFY,
        liquifySize: active.liquifySize,
        liquifyStrength: active.liquifyStrength,
        masked: Boolean(regionMaskData),
        finalizeReason: reason,
        rect: { ...rect },
      },
      undo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawingImg, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, beforeCommittedImg, rect.x, rect.y);
        target.semanticMask.writeRect(rect, beforeMaskPatch);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'liquify',
          action: 'undo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
      redo: () => {
        const target = this.layerStore.getLayer(layer.id);
        if (!target) return;
        this.layerStore.putLayerDrawingImageData(layer.id, afterDrawingImg, rect.x, rect.y);
        this.layerStore.putLayerCommittedImageData(layer.id, afterCommittedImg, rect.x, rect.y);
        target.semanticMask.writeRect(rect, afterMaskPatch);
        const rev = this.layerStore.incrementEditRevision(layer.id);
        this._emit('change', {
          type: 'liquify',
          action: 'redo',
          layerId: layer.id,
          editRevision: rev,
          rect: { ...rect },
        });
        this.scheduleRender();
      },
    });

    const payload = {
      type: 'liquify',
      action: 'commit',
      layerId: layer.id,
      editRevision,
      rect: { ...rect },
      reason,
    };
    this._emit('liquify:commit', payload);
    this._emit('change', payload);
    this._emit('state', this.getState());
    this.render();

    return {
      ok: true,
      changed: true,
      layerId: layer.id,
      editRevision,
      dirtyRect: { ...rect },
    };
  }

  _renderShapePreview(ctx, vp, activeLayer, drawX, drawY, drawW, drawH) {
    const preview = this.getShapePreviewGeometry();
    if (!preview) return;

    const layerOpacity = activeLayer ? activeLayer.opacity : 1;
    const usesFill = paintModeUsesFill(preview.paintMode);
    const usesStroke = paintModeUsesStroke(preview.paintMode);
    const screenStrokeWidth = Math.max(1, preview.strokeWidth * vp.zoom);

    const traceEllipsePath = (scx, scy, srx, sry) => {
      ctx.beginPath();
      if (typeof ctx.ellipse === 'function') {
        ctx.ellipse(scx, scy, srx, sry, 0, 0, Math.PI * 2);
      } else if (srx > 0 && sry > 0) {
        ctx.save();
        ctx.translate(scx, scy);
        ctx.scale(srx, sry);
        ctx.arc(0, 0, 1, 0, Math.PI * 2);
        ctx.restore();
      }
    };

    // Clip shape fill and stroke preview to exact canvas viewport bounds.
    ctx.save();
    ctx.beginPath();
    ctx.rect(drawX, drawY, drawW, drawH);
    ctx.clip();

    if (preview.shapeType === SHAPE_TYPES.RECT && preview.bounds) {
      const sr = canvasRectToScreenRect(
        preview.bounds.x,
        preview.bounds.y,
        preview.bounds.width,
        preview.bounds.height,
        vp
      );
      if (usesFill && sr.width > 0 && sr.height > 0 && preview.fillColor) {
        ctx.save();
        ctx.globalAlpha = layerOpacity * preview.opacity;
        ctx.fillStyle = preview.fillColor;
        ctx.fillRect(sr.x, sr.y, sr.width, sr.height);
        ctx.restore();
      }
      if (usesStroke && sr.width > 0 && sr.height > 0 && preview.strokeColor) {
        ctx.save();
        ctx.globalAlpha = layerOpacity * preview.opacity;
        ctx.strokeStyle = preview.strokeColor;
        ctx.lineWidth = screenStrokeWidth;
        ctx.strokeRect(sr.x, sr.y, sr.width, sr.height);
        ctx.restore();
      }
    } else if (preview.shapeType === SHAPE_TYPES.ELLIPSE && preview.bounds) {
      const scx = preview.cx * vp.zoom + vp.panX;
      const scy = preview.cy * vp.zoom + vp.panY;
      const srx = preview.rx * vp.zoom;
      const sry = preview.ry * vp.zoom;
      if (srx > 0 && sry > 0) {
        if (usesFill && preview.fillColor) {
          ctx.save();
          ctx.globalAlpha = layerOpacity * preview.opacity;
          ctx.fillStyle = preview.fillColor;
          traceEllipsePath(scx, scy, srx, sry);
          ctx.fill();
          ctx.restore();
        }
        if (usesStroke && preview.strokeColor) {
          ctx.save();
          ctx.globalAlpha = layerOpacity * preview.opacity;
          ctx.strokeStyle = preview.strokeColor;
          ctx.lineWidth = screenStrokeWidth;
          traceEllipsePath(scx, scy, srx, sry);
          ctx.stroke();
          ctx.restore();
        }
      }
    } else if (preview.shapeType === SHAPE_TYPES.POLYGON && Array.isArray(preview.vertices)) {
      const screenVerts = preview.vertices.map((v) => ({
        x: v.x * vp.zoom + vp.panX,
        y: v.y * vp.zoom + vp.panY,
      }));
      const hoverScreen = preview.hoverPoint
        ? {
            x: preview.hoverPoint.x * vp.zoom + vp.panX,
            y: preview.hoverPoint.y * vp.zoom + vp.panY,
          }
        : null;
      const polyPts =
        hoverScreen && !preview.nearFirstVertex ? [...screenVerts, hoverScreen] : screenVerts;

      if (polyPts.length >= 2) {
        if (usesFill && polyPts.length >= 3 && preview.fillColor) {
          ctx.save();
          ctx.globalAlpha = layerOpacity * preview.opacity;
          ctx.fillStyle = preview.fillColor;
          ctx.beginPath();
          ctx.moveTo(polyPts[0].x, polyPts[0].y);
          for (let i = 1; i < polyPts.length; i += 1) {
            ctx.lineTo(polyPts[i].x, polyPts[i].y);
          }
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
        if (usesStroke && preview.strokeColor) {
          ctx.save();
          ctx.globalAlpha = layerOpacity * preview.opacity;
          ctx.strokeStyle = preview.strokeColor;
          ctx.lineWidth = screenStrokeWidth;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          ctx.moveTo(polyPts[0].x, polyPts[0].y);
          for (let i = 1; i < polyPts.length; i += 1) {
            ctx.lineTo(polyPts[i].x, polyPts[i].y);
          }
          if (polyPts.length >= 3) {
            ctx.closePath();
          }
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    ctx.restore();

    // Unclipped crisp viewport-space guide outline and polygon vertex handles
    ctx.save();
    if (preview.shapeType === SHAPE_TYPES.RECT && preview.bounds) {
      const sr = canvasRectToScreenRect(
        preview.bounds.x,
        preview.bounds.y,
        preview.bounds.width,
        preview.bounds.height,
        vp
      );
      if (sr.width > 0 || sr.height > 0) {
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
        ctx.lineWidth = 2;
        ctx.strokeRect(sr.x, sr.y, sr.width, sr.height);
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 1;
        ctx.strokeRect(sr.x, sr.y, sr.width, sr.height);
      }
    } else if (preview.shapeType === SHAPE_TYPES.ELLIPSE && preview.bounds) {
      const scx = preview.cx * vp.zoom + vp.panX;
      const scy = preview.cy * vp.zoom + vp.panY;
      const srx = preview.rx * vp.zoom;
      const sry = preview.ry * vp.zoom;
      if (srx > 0 && sry > 0) {
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
        ctx.lineWidth = 2;
        traceEllipsePath(scx, scy, srx, sry);
        ctx.stroke();
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 1;
        traceEllipsePath(scx, scy, srx, sry);
        ctx.stroke();
      }
    } else if (preview.shapeType === SHAPE_TYPES.POLYGON && Array.isArray(preview.vertices)) {
      const screenVerts = preview.vertices.map((v) => ({
        x: v.x * vp.zoom + vp.panX,
        y: v.y * vp.zoom + vp.panY,
      }));
      if (screenVerts.length >= 2) {
        ctx.setLineDash([]);
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(screenVerts[0].x, screenVerts[0].y);
        for (let i = 1; i < screenVerts.length; i += 1) {
          ctx.lineTo(screenVerts[i].x, screenVerts[i].y);
        }
        ctx.stroke();

        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(screenVerts[0].x, screenVerts[0].y);
        for (let i = 1; i < screenVerts.length; i += 1) {
          ctx.lineTo(screenVerts[i].x, screenVerts[i].y);
        }
        ctx.stroke();
      }

      if (screenVerts.length >= 1 && preview.hoverPoint) {
        const last = screenVerts[screenVerts.length - 1];
        const target = preview.nearFirstVertex
          ? screenVerts[0]
          : {
              x: preview.hoverPoint.x * vp.zoom + vp.panX,
              y: preview.hoverPoint.y * vp.zoom + vp.panY,
            };
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.moveTo(last.x, last.y);
        ctx.lineTo(target.x, target.y);
        ctx.stroke();
      }

      ctx.setLineDash([]);
      for (let i = 0; i < screenVerts.length; i += 1) {
        const pt = screenVerts[i];
        const isCloseTarget = i === 0 && preview.canClose;
        const radius = isCloseTarget ? (preview.nearFirstVertex ? 7 : 6) : 3.5;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
        ctx.fillStyle = isCloseTarget && preview.nearFirstVertex ? '#2563eb' : '#ffffff';
        ctx.fill();
        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = isCloseTarget ? 2 : 1.5;
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  /**
   * Public interruption handler: safely commits/finalizes any active stroke or pending
   * transform before releasing pointer capture so the next operation starts cleanly.
   */
  interruptActiveStroke(reason = 'interrupt') {
    let interrupted = false;

    if (this._transformSession) {
      // Autosave/export/material-delete must not accept an unfinished placement or floating paste.
      if (
        (this._transformSession.placement || this._transformSession.isPaste) &&
        ['project-save', 'png-export-direct', 'png-export-all', 'material-delete'].includes(reason)
      ) {
        return false;
      }
      if (reason === 'new-document' || reason === 'destroy') {
        this.cancelTransform({ silent: true, restoreTool: false });
      } else if (
        this._transformSession.isPaste &&
        ['layer-select', 'layer-delete', 'layer-clear', 'layer-add', 'undo', 'redo'].includes(reason)
      ) {
        this.cancelTransform({ silent: false, restoreTool: false });
      } else if (
        reason === 'pan-start' ||
        reason === 'window-blur' ||
        reason === 'visibilitychange' ||
        reason === 'pointercancel' ||
        reason === 'lostpointercapture'
      ) {
        if (this._transformSession.drag) {
          this._endTransformDrag(reason);
        }
      } else {
        this.commitTransform({ restoreTool: reason !== 'tool-change' });
      }
      interrupted = true;
    }

    if (this._shapeDraft) {
      const isPolygonIdlePan =
        reason === 'pan-start' &&
        this._shapeDraft.shapeType === SHAPE_TYPES.POLYGON &&
        this._shapePointerId === null;
      if (!isPolygonIdlePan) {
        const shouldCommitDrag =
          this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON &&
          (reason === 'buttons-zero-lift' ||
            reason === 'lostpointercapture' ||
            reason === 'window-blur' ||
            reason === 'visibilitychange' ||
            reason === 'reentrant-down' ||
            reason === 'reentrant-down-new-pointer');
        if (shouldCommitDrag) {
          this._commitActiveShapeDrag(reason, null, { keepForTrailingUp: true });
        } else {
          this.cancelActiveShape({
            silent: reason === 'new-document' || reason === 'destroy',
          });
        }
        interrupted = true;
      }
    }

    if (this._blurSession) {
      const shouldCancelBlur =
        reason === 'pointercancel' ||
        reason === 'esc' ||
        reason === 'cancel' ||
        reason === 'new-document' ||
        reason === 'destroy';
      if (shouldCancelBlur) {
        this.cancelActiveBlur({
          silent: reason === 'new-document' || reason === 'destroy',
        });
      } else {
        this._commitActiveBlur(reason, { keepForTrailingUp: reason !== 'destroy' });
      }
      interrupted = true;
    }

    if (this._liquifySession) {
      const shouldCancelLiquify =
        reason === 'pointercancel' ||
        reason === 'esc' ||
        reason === 'cancel' ||
        reason === 'new-document' ||
        reason === 'destroy';
      if (shouldCancelLiquify) {
        this.cancelActiveLiquify({
          silent: reason === 'new-document' || reason === 'destroy',
        });
      } else {
        this._commitActiveLiquify(reason, { keepForTrailingUp: reason !== 'destroy' });
      }
      interrupted = true;
    }

    if (!this._activeStroke) {
      return interrupted;
    }
    const pointerId = this._activePointerId;
    const strokeMeta = this._currentStrokeMeta;
    this.diagnostics.recordInterruption(reason, {
      pointerId,
      pointerType: strokeMeta ? strokeMeta.pointerType : this._activeStroke.pointerType,
      strokeId: strokeMeta ? strokeMeta.strokeId : null,
    });
    this._finalizeActiveStroke(reason, { interrupted: true });
    const keepForTrailingUp = reason !== 'pointercancel' && reason !== 'destroy';
    this._markTrackedPointerEnded(pointerId, reason, { keepForTrailingUp });
    this._releasePointerCaptureSafe(pointerId);
    return true;
  }

  _handleInterruption(reason) {
    this._pinch = null;
    this._spacePressed = false;
    if (this._panState) {
      const pid = this._panState.pointerId;
      this._panState = null;
      this._panSawButtons = false;
      this._markTrackedPointerEnded(pid, reason, { keepForTrailingUp: true });
      this._releasePointerCaptureSafe(pid);
    }
    this.interruptActiveStroke(reason);
  }

  _setPointerCaptureSafe(pointerId) {
    if (typeof this.displayCanvas.setPointerCapture === 'function' && Number.isFinite(pointerId)) {
      try {
        this.displayCanvas.setPointerCapture(pointerId);
      } catch {
        // Synthetic events or certain Safari sequences may reject capture.
      }
    }
  }

  _releasePointerCaptureSafe(pointerId) {
    if (typeof this.displayCanvas.releasePointerCapture === 'function' && Number.isFinite(pointerId)) {
      try {
        if (
          typeof this.displayCanvas.hasPointerCapture !== 'function' ||
          this.displayCanvas.hasPointerCapture(pointerId)
        ) {
          this.displayCanvas.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore if capture was already lost.
      }
    }
  }

  _handlePointerDown(e) {
    if (this._handledPointerEvents.has(e)) return;
    this._handledPointerEvents.add(e);

    if (Math.abs(this._getDpr() - this.viewport.dpr) > 1e-4) {
      this.syncViewportSize('pointerdown-dpr-check');
    }

    const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
    this._hoverCanvasPos = canvasPos;
    const incomingType = e.pointerType || 'mouse';

    // Reject explicit non-primary pointers (secondary multi-touch / palm) so they never
    // hijack an active stroke or skew down/up diagnostics.
    if (e.isPrimary === false) {
      this.diagnostics.recordIgnoredPointerDown(e, canvasPos, 'non-primary');
      return;
    }

    // Reject right-click / barrel / side buttons (anything other than primary=0 or middle=1)
    // before pan or drawing so context-menu clicks never start pan or skew down/up counts.
    if (typeof e.button === 'number' && e.button !== 0 && e.button !== 1) {
      this.diagnostics.recordIgnoredPointerDown(e, canvasPos, `button-${e.button}`);
      return;
    }

    const shouldPan = this.tool === TOOLS.PAN || this._spacePressed || e.button === 1;
    if (shouldPan) {
      if (
        this._activeStroke ||
        this._blurSession ||
        this._liquifySession ||
        this._shapePointerId !== null
      ) {
        this.interruptActiveStroke('pan-start');
      }
      if (this._transformSession && this._transformSession.drag) {
        this._endTransformDrag('pan-start');
      }
      if (this._panState && this._panState.pointerId !== e.pointerId) {
        this._releasePointerCaptureSafe(this._panState.pointerId);
        this._markTrackedPointerEnded(this._panState.pointerId, 'reentrant-pan', {
          keepForTrailingUp: true,
        });
      }
      e.preventDefault();
      this._setPointerCaptureSafe(e.pointerId);
      this._panState = {
        pointerId: e.pointerId,
        pointerType: incomingType,
        lastClientX: e.clientX,
        lastClientY: e.clientY,
      };
      this._panSawButtons = typeof e.buttons === 'number' && e.buttons > 0;
      this._trackedPointers.set(e.pointerId, {
        role: 'pan',
        pointerType: incomingType,
        strokeId: null,
        active: true,
        endReason: null,
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: false,
        role: 'pan',
      });
      return;
    }

    // Only primary contact/button (button === 0) starts drawing strokes; ignore right-click
    // and pen barrel secondary buttons cleanly without skewing down/up counts.
    if (typeof e.button === 'number' && e.button !== 0) {
      this.diagnostics.recordIgnoredPointerDown(e, canvasPos, `button-${e.button}`);
      return;
    }

    // Clear any stale pan state (e.g. missed pointerup during pan) before starting a stroke.
    if (this._panState) {
      const stalePanId = this._panState.pointerId;
      this._panState = null;
      this._panSawButtons = false;
      this._releasePointerCaptureSafe(stalePanId);
      this._markTrackedPointerEnded(stalePanId, 'superseded-by-stroke', {
        keepForTrailingUp: true,
      });
    }

    if (this._activeStroke) {
      if (this._activePointerId === e.pointerId) {
        // Previous stroke on same pointerId missed pointerup; finalize cleanly before new stroke.
        this.interruptActiveStroke('reentrant-down');
      } else if (this._activeStroke.pointerType === 'pen' && incomingType === 'touch') {
        // Palm / finger touch while Apple Pencil is actively drawing: ignore without breaking stroke.
        this.diagnostics.recordIgnoredPointerDown(e, canvasPos, 'palm-rejected');
        return;
      } else {
        // Different primary pointerId (e.g. Chrome/Sidecar assigned a new pen pointerId after
        // dropping the prior pointerup, or user switched between pen and Mac mouse): finalize
        // the stale stroke so the engine never locks up and strokes never connect.
        this.interruptActiveStroke('reentrant-down-new-pointer');
      }
    }

    if (this._blurSession) {
      if (this._blurSession.pointerId === e.pointerId) {
        this.interruptActiveStroke('reentrant-down');
      } else if (this._blurSession.pointerType === 'pen' && incomingType === 'touch') {
        this.diagnostics.recordIgnoredPointerDown(e, canvasPos, 'palm-rejected');
        return;
      } else {
        this.interruptActiveStroke('reentrant-down-new-pointer');
      }
    }

    if (this._liquifySession) {
      if (this._liquifySession.pointerId === e.pointerId) {
        this.interruptActiveStroke('reentrant-down');
      } else if (this._liquifySession.pointerType === 'pen' && incomingType === 'touch') {
        this.diagnostics.recordIgnoredPointerDown(e, canvasPos, 'palm-rejected');
        return;
      } else {
        this.interruptActiveStroke('reentrant-down-new-pointer');
      }
    }

    if (this._shapePointerId !== null) {
      if (this._shapePointerId === e.pointerId) {
        this.interruptActiveStroke('reentrant-down');
      } else if (this._shapePointerType === 'pen' && incomingType === 'touch') {
        this.diagnostics.recordIgnoredPointerDown(e, canvasPos, 'palm-rejected');
        return;
      } else {
        this.interruptActiveStroke('reentrant-down-new-pointer');
      }
    }

    const layer = this.layerStore.getActiveLayer();
    if (!layer) return;

    if (this.tool === TOOLS.MOVE) {
      this._handleTransformPointerDown(e, canvasPos, incomingType);
      return;
    }

    if (this.tool === TOOLS.FILL) {
      e.preventDefault();
      this._trackedPointers.set(e.pointerId, {
        role: 'fill',
        pointerType: incomingType,
        strokeId: null,
        active: false,
        endReason: 'fill-click',
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: false,
        role: 'fill',
      });
      this.floodFillAt(canvasPos.x, canvasPos.y);
      return;
    }

    if (this.tool === TOOLS.EYEDROPPER) {
      e.preventDefault();
      this._trackedPointers.set(e.pointerId, {
        role: 'eyedropper',
        pointerType: incomingType,
        strokeId: null,
        active: false,
        endReason: 'eyedropper-click',
      });
      this._pruneTrackedPointers();
      this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
        isDrawing: false,
        role: 'eyedropper',
      });
      this.pickColorAt(canvasPos.x, canvasPos.y);
      return;
    }

    if (this.tool === TOOLS.SHAPE) {
      this._handleShapePointerDown(e, canvasPos, incomingType, layer);
      return;
    }

    if (this.tool === TOOLS.BLUR) {
      this._handleBlurPointerDown(e, canvasPos, incomingType, layer);
      return;
    }

    if (this.tool === TOOLS.LIQUIFY) {
      this._handleLiquifyPointerDown(e, canvasPos, incomingType, layer);
      return;
    }

    e.preventDefault();
    this._setPointerCaptureSafe(e.pointerId);

    // Capture exact pre-stroke snapshots once per stroke for bit-exact dirty-rect undo.
    this.preStrokeCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    this.preStrokeCtx.drawImage(layer.drawingCanvas, 0, 0);
    if (this.tool === TOOLS.ERASER) {
      this.preStrokeCommittedCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
      this.preStrokeCommittedCtx.drawImage(layer.committedCanvas, 0, 0);
    }
    this.strokeCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);

    this._activeStrokeId += 1;
    const strokeId = this._activeStrokeId;
    this._activeStrokeMoveSeq = 0;
    this._activePointerId = e.pointerId;
    this._activeStrokeSawButtons = typeof e.buttons === 'number' && e.buttons > 0;
    this._currentStrokeMeta = {
      strokeId,
      pointerId: e.pointerId,
      pointerType: incomingType,
      tool: this.tool,
      layerId: layer.id,
    };
    this._trackedPointers.set(e.pointerId, {
      role: 'stroke',
      pointerType: incomingType,
      strokeId,
      active: true,
      endReason: null,
    });
    this._pruneTrackedPointers();

    this._activeStroke = new StrokeSession({
      tool: this.tool,
      color: this.brushColor,
      opacity: this.brushOpacity,
      baseSize: this.brushSize,
      pressureAffectsSize: this.pressureAffectsSize,
      pointerId: e.pointerId,
      pointerType: incomingType,
    });

    this._activeStroke.addPoint(this.strokeCtx, {
      x: canvasPos.x,
      y: canvasPos.y,
      pressure: e.pressure,
      pointerType: incomingType,
    });

    this.diagnostics.recordStrokeStart({
      strokeId,
      pointerId: e.pointerId,
      pointerType: incomingType,
      tool: this.tool,
    });
    this.diagnostics.recordPointerEvent('pointerdown', e, canvasPos, {
      isDrawing: true,
      coalescedCount: 1,
      role: 'stroke',
      strokeId,
    });
    this._emit('stroke:start', {
      layerId: layer.id,
      strokeId,
      tool: this.tool,
      revision: layer.editRevision,
      pointerType: incomingType,
      strokeActive: true,
      pointCount: this._activeStroke.points.length,
      point: canvasPos,
    });
    this.scheduleRender();
  }

  _handlePointerMove(e) {
    const topCanvasPos = this.screenToCanvas(e.clientX, e.clientY);
    this._hoverCanvasPos = topCanvasPos;

    if (this._panState && e.pointerId === this._panState.pointerId) {
      if (this._panSawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
        const pid = this._panState.pointerId;
        this._panState = null;
        this._panSawButtons = false;
        this._markTrackedPointerEnded(pid, 'buttons-zero-lift', { keepForTrailingUp: true });
        this._releasePointerCaptureSafe(pid);
        this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
        return;
      }
      if (typeof e.buttons === 'number' && e.buttons > 0) {
        this._panSawButtons = true;
      }
      e.preventDefault();
      const dx = e.clientX - this._panState.lastClientX;
      const dy = e.clientY - this._panState.lastClientY;
      this._panState.lastClientX = e.clientX;
      this._panState.lastClientY = e.clientY;
      this.panBy(dx, dy);
      return;
    }

    if (
      this._transformSession &&
      this._transformSession.drag &&
      e.pointerId === this._transformSession.drag.pointerId
    ) {
      const drag = this._transformSession.drag;
      if (drag.sawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
        this._endTransformDrag('buttons-zero-lift');
        this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
        return;
      }
      if (typeof e.buttons === 'number' && e.buttons > 0) {
        drag.sawButtons = true;
      }
      e.preventDefault();
      const samples = extractCoalescedEvents(e);
      const lastSample = samples[samples.length - 1];
      const lastPos = this.screenToCanvas(lastSample.clientX, lastSample.clientY);
      this._hoverCanvasPos = lastPos;
      this._updateTransformDragFromPoint(lastPos, e.shiftKey);
      this.diagnostics.recordPointerEvent('pointermove', e, lastPos, {
        isDrawing: false,
        role: 'transform',
      });
      return;
    }

    if (this._blurSession && e.pointerId === this._blurSession.pointerId) {
      const active = this._blurSession;
      if (active.sawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
        const samples = extractCoalescedEvents(e);
        let stepDirty = null;
        for (const sample of samples) {
          if (typeof sample.buttons === 'number' && sample.buttons > 0) {
            const pos = this.screenToCanvas(sample.clientX, sample.clientY);
            const res = active.session.moveTo(pos.x, pos.y);
            if (res.stepDirtyRect) {
              stepDirty = unionDirtyRects(stepDirty, res.stepDirtyRect);
            }
          } else {
            break;
          }
        }
        if (stepDirty) {
          this._syncLiveToolCanvasRect(active.session.getWorkingData(), stepDirty);
        }
        this._commitActiveBlur('buttons-zero-lift', { keepForTrailingUp: true });
        this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
        if (this.showCursorPreview) {
          this.scheduleRender();
        }
        return;
      }
      if (typeof e.buttons === 'number' && e.buttons > 0) {
        active.sawButtons = true;
      }
      e.preventDefault();
      const samples = extractCoalescedEvents(e);
      let lastPos = topCanvasPos;
      let stepDirty = null;
      for (const sample of samples) {
        lastPos = this.screenToCanvas(sample.clientX, sample.clientY);
        const res = active.session.moveTo(lastPos.x, lastPos.y);
        if (res.stepDirtyRect) {
          stepDirty = unionDirtyRects(stepDirty, res.stepDirtyRect);
        }
      }
      if (stepDirty) {
        this._syncLiveToolCanvasRect(active.session.getWorkingData(), stepDirty);
      }
      this._hoverCanvasPos = lastPos;
      this.diagnostics.recordPointerEvent('pointermove', e, lastPos, {
        isDrawing: true,
        coalescedCount: samples.length,
        role: 'blur',
      });
      this.scheduleRender();
      return;
    }

    if (this._liquifySession && e.pointerId === this._liquifySession.pointerId) {
      const active = this._liquifySession;
      if (active.sawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
        const samples = extractCoalescedEvents(e);
        let stepDirty = null;
        for (const sample of samples) {
          if (typeof sample.buttons === 'number' && sample.buttons > 0) {
            const pos = this.screenToCanvas(sample.clientX, sample.clientY);
            const res = active.session.moveTo(pos.x, pos.y);
            if (res.stepDirtyRect) {
              stepDirty = unionDirtyRects(stepDirty, res.stepDirtyRect);
            }
          } else {
            break;
          }
        }
        if (stepDirty) {
          this._syncLiveToolCanvasRect(active.session.getWorkingRgba(), stepDirty);
        }
        this._commitActiveLiquify('buttons-zero-lift', { keepForTrailingUp: true });
        this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
        if (this.showCursorPreview) {
          this.scheduleRender();
        }
        return;
      }
      if (typeof e.buttons === 'number' && e.buttons > 0) {
        active.sawButtons = true;
      }
      e.preventDefault();
      const samples = extractCoalescedEvents(e);
      let lastPos = topCanvasPos;
      let stepDirty = null;
      for (const sample of samples) {
        lastPos = this.screenToCanvas(sample.clientX, sample.clientY);
        const res = active.session.moveTo(lastPos.x, lastPos.y);
        if (res.stepDirtyRect) {
          stepDirty = unionDirtyRects(stepDirty, res.stepDirtyRect);
        }
      }
      if (stepDirty) {
        this._syncLiveToolCanvasRect(active.session.getWorkingRgba(), stepDirty);
      }
      this._hoverCanvasPos = lastPos;
      this.diagnostics.recordPointerEvent('pointermove', e, lastPos, {
        isDrawing: true,
        coalescedCount: samples.length,
        role: 'liquify',
      });
      this.scheduleRender();
      return;
    }

    if (this._shapeDraft && this._shapeDraft.isActive) {
      if (
        this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON &&
        e.pointerId === this._shapePointerId
      ) {
        if (this._shapeSawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
          this._commitActiveShapeDrag('buttons-zero-lift', null, { keepForTrailingUp: true });
          this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
          return;
        }
        if (typeof e.buttons === 'number' && e.buttons > 0) {
          this._shapeSawButtons = true;
        }
        e.preventDefault();
        const samples = extractCoalescedEvents(e);
        const lastSample = samples[samples.length - 1];
        const lastPos = this.screenToCanvas(lastSample.clientX, lastSample.clientY);
        this._hoverCanvasPos = lastPos;
        this._shapeDraft.pointerMove(lastPos, { constrain: Boolean(e.shiftKey) });
        this.diagnostics.recordPointerEvent('pointermove', e, lastPos, {
          isDrawing: true,
          role: 'shape',
        });
        this.scheduleRender();
        return;
      }

      if (this._shapeDraft.shapeType === SHAPE_TYPES.POLYGON) {
        this._shapeDraft.pointerMove(topCanvasPos, {
          closeRadiusCanvas: this._getPolygonCloseRadiusCanvas(),
        });
        this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, {
          isDrawing: true,
          role: 'shape',
        });
        this.scheduleRender();
        return;
      }
    }

    // Capture has already ended. Never extend a stroke along a hover path.
    if (this._pendingPenLift && e.pointerId === this._activePointerId && e.buttons > 0) {
      this.interruptActiveStroke('lostpointercapture');
    }
    if (this._pendingPenLift || !this._activeStroke || e.pointerId !== this._activePointerId) {
      if (this.tool === TOOLS.MOVE && !this._spacePressed && !this.isSelectionToolActive()) {
        const hoverBox = this._transformSession
          ? this._transformSession.currentBounds
          : this._displayTransformBounds;
        const nextHit = hoverBox
          ? hitTestTransformBox(topCanvasPos, hoverBox, this.viewport.zoom)
          : null;
        if (nextHit !== this._transformHoverHit) {
          this._transformHoverHit = nextHit;
          this._emit('state', this.getState());
          this.scheduleRender();
        }
      }
      this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
      if (this.showCursorPreview) {
        this.scheduleRender();
      }
      return;
    }

    // Detect missed pointerup (e.g. Sidecar/Chrome transitioning straight to pen hover):
    // once contact buttons > 0 were observed on this stroke, a top-level buttons === 0
    // pointermove proves contact ended. Flush any leading buttons > 0 coalesced samples
    // and finalize cleanly WITHOUT connecting to the hover coordinate.
    if (this._activeStrokeSawButtons && typeof e.buttons === 'number' && e.buttons === 0) {
      const samples = extractCoalescedEvents(e);
      const contactSamples = [];
      let lastContactPos = null;
      for (const sample of samples) {
        if (typeof sample.buttons === 'number' && sample.buttons > 0) {
          lastContactPos = this.screenToCanvas(sample.clientX, sample.clientY);
          this._activeStroke.addPoint(this.strokeCtx, {
            x: lastContactPos.x,
            y: lastContactPos.y,
            pressure: sample.pressure,
            pointerType: sample.pointerType || e.pointerType || 'mouse',
          });
          contactSamples.push(sample);
        } else {
          break;
        }
      }
      if (contactSamples.length > 0 && lastContactPos) {
        this.diagnostics.recordPointerEvent('pointermove', e, lastContactPos, {
          isDrawing: true,
          coalescedCount: contactSamples.length,
          coalescedSamples: contactSamples,
          role: 'stroke',
          strokeId: this._currentStrokeMeta ? this._currentStrokeMeta.strokeId : null,
        });
      }
      this.interruptActiveStroke('buttons-zero-lift');
      this.diagnostics.recordPointerEvent('pointermove', e, topCanvasPos, { isDrawing: false });
      if (this.showCursorPreview) {
        this.scheduleRender();
      }
      return;
    }

    if (typeof e.buttons === 'number' && e.buttons > 0) {
      this._activeStrokeSawButtons = true;
    }

    e.preventDefault();
    const samples = extractCoalescedEvents(e);
    let lastPos = topCanvasPos;
    for (const sample of samples) {
      lastPos = this.screenToCanvas(sample.clientX, sample.clientY);
      this._activeStroke.addPoint(this.strokeCtx, {
        x: lastPos.x,
        y: lastPos.y,
        pressure: sample.pressure,
        pointerType: sample.pointerType || e.pointerType || 'mouse',
      });
    }
    this._hoverCanvasPos = lastPos;
    this.diagnostics.recordPointerEvent('pointermove', e, lastPos, {
      isDrawing: true,
      coalescedCount: samples.length,
      coalescedSamples: samples,
      role: 'stroke',
      strokeId: this._currentStrokeMeta ? this._currentStrokeMeta.strokeId : null,
    });
    const activeStrokeMeta = this._currentStrokeMeta;
    const activeLayer = activeStrokeMeta
      ? this.layerStore.getLayer(activeStrokeMeta.layerId)
      : this.layerStore.getActiveLayer();
    if (activeLayer && this._activeStroke) {
      this._activeStrokeMoveSeq += 1;
      this._emit('stroke:move', {
        layerId: activeLayer.id,
        strokeId: activeStrokeMeta ? activeStrokeMeta.strokeId : this._activeStrokeId,
        tool: this._activeStroke.tool,
        revision: activeLayer.editRevision,
        pointerType: this._activeStroke.pointerType,
        strokeActive: true,
        pointCount: this._activeStroke.points.length,
        moveSeq: this._activeStrokeMoveSeq,
        point: lastPos,
      });
    }
    this.scheduleRender();
  }

  _handlePointerUp(e) {
    if (this._handledPointerEvents.has(e)) return;
    this._handledPointerEvents.add(e);

    if (this._panState && e.pointerId === this._panState.pointerId) {
      const pid = e.pointerId;
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._panState = null;
      this._panSawButtons = false;
      this._trackedPointers.delete(pid);
      this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
        isDrawing: false,
        role: 'pan',
      });
      this._releasePointerCaptureSafe(pid);
      return;
    }

    if (
      this._transformSession &&
      this._transformSession.drag &&
      e.pointerId === this._transformSession.drag.pointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._hoverCanvasPos = canvasPos;
      this._updateTransformDragFromPoint(canvasPos, e.shiftKey);
      this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
        isDrawing: false,
        role: 'transform',
      });
      this._endTransformDrag('pointerup');
      this.render();
      return;
    }

    if (this._blurSession && e.pointerId === this._blurSession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._hoverCanvasPos = canvasPos;
      const stepRes = this._blurSession.session.moveTo(canvasPos.x, canvasPos.y);
      if (stepRes.stepDirtyRect) {
        this._syncLiveToolCanvasRect(
          this._blurSession.session.getWorkingData(),
          stepRes.stepDirtyRect
        );
      }
      this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
        isDrawing: false,
        role: 'blur',
      });
      this._commitActiveBlur('pointerup');
      return;
    }

    if (this._liquifySession && e.pointerId === this._liquifySession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._hoverCanvasPos = canvasPos;
      const stepRes = this._liquifySession.session.moveTo(canvasPos.x, canvasPos.y);
      if (stepRes.stepDirtyRect) {
        this._syncLiveToolCanvasRect(
          this._liquifySession.session.getWorkingRgba(),
          stepRes.stepDirtyRect
        );
      }
      this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
        isDrawing: false,
        role: 'liquify',
      });
      this._commitActiveLiquify('pointerup');
      return;
    }

    if (
      this._shapeDraft &&
      this._shapeDraft.isActive &&
      this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON &&
      e.pointerId === this._shapePointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._hoverCanvasPos = canvasPos;
      this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
        isDrawing: false,
        role: 'shape',
      });
      this._commitActiveShapeDrag('pointerup', canvasPos, { constrain: Boolean(e.shiftKey) });
      return;
    }

    const lift = this._pendingPenLift;
    if (lift && e.pointerId === this._activePointerId) {
      if (e.pointerType !== 'pen' || e.timeStamp - lift.timeStamp > PEN_LIFT_WAIT_MS) {
        this.interruptActiveStroke('lostpointercapture');
      }
    }

    if (!this._activeStroke || e.pointerId !== this._activePointerId) {
      // If this pointerId started on canvas and was interrupted before pointerup (e.g.,
      // lostpointercapture, window-blur, or buttons-zero-lift), still record the trailing
      // pointerup so raw down/up counts stay accurate without double-finalizing the stroke.
      const tracked = this._trackedPointers.get(e.pointerId);
      if (tracked && !tracked.active) {
        const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
        this._trackedPointers.delete(e.pointerId);
        this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
          isDrawing: false,
          role: tracked.role,
          afterInterruption: tracked.endReason,
          strokeId: tracked.strokeId,
        });
      }
      return;
    }

    const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
    this._hoverCanvasPos = canvasPos;
    // A fast lift can move well beyond the last contact. The up still ends the
    // stroke normally, but a distant airborne coordinate must not draw a tail.
    if (!lift || Math.hypot(e.clientX - lift.x, e.clientY - lift.y) <= PEN_LIFT_RADIUS_PX) {
      this._activeStroke.addPoint(this.strokeCtx, {
        x: canvasPos.x,
        y: canvasPos.y,
        pressure: e.pressure,
        pointerType: e.pointerType || 'mouse',
        isLift: true,
      });
    }

    const pointerId = e.pointerId;
    const strokeId = this._currentStrokeMeta ? this._currentStrokeMeta.strokeId : null;
    this.diagnostics.recordPointerEvent('pointerup', e, canvasPos, {
      isDrawing: false,
      role: 'stroke',
      strokeId,
    });
    this._finalizeActiveStroke('pointerup', { interrupted: false });
    this._trackedPointers.delete(pointerId);
    this._releasePointerCaptureSafe(pointerId);
  }

  _handlePointerCancel(e) {
    if (this._handledPointerEvents.has(e)) return;
    this._handledPointerEvents.add(e);

    if (this._panState && e.pointerId === this._panState.pointerId) {
      const pid = e.pointerId;
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._panState = null;
      this._panSawButtons = false;
      this._trackedPointers.delete(pid);
      this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
        isDrawing: false,
        role: 'pan',
      });
      this._releasePointerCaptureSafe(pid);
      return;
    }

    if (
      this._transformSession &&
      this._transformSession.drag &&
      e.pointerId === this._transformSession.drag.pointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
        isDrawing: false,
        role: 'transform',
      });
      this._endTransformDrag('pointercancel');
      return;
    }

    if (this._blurSession && e.pointerId === this._blurSession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
        isDrawing: false,
        role: 'blur',
      });
      this.cancelActiveBlur();
      this._trackedPointers.delete(e.pointerId);
      return;
    }

    if (this._liquifySession && e.pointerId === this._liquifySession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
        isDrawing: false,
        role: 'liquify',
      });
      this.cancelActiveLiquify();
      this._trackedPointers.delete(e.pointerId);
      return;
    }

    if (
      this._shapeDraft &&
      this._shapeDraft.isActive &&
      this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON &&
      e.pointerId === this._shapePointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
        isDrawing: false,
        role: 'shape',
      });
      this.cancelActiveShape();
      this._trackedPointers.delete(e.pointerId);
      return;
    }

    if (!this._activeStroke || e.pointerId !== this._activePointerId) {
      const tracked = this._trackedPointers.get(e.pointerId);
      if (tracked && !tracked.active) {
        const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
        this._trackedPointers.delete(e.pointerId);
        this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
          isDrawing: false,
          role: tracked.role,
          afterInterruption: tracked.endReason,
          strokeId: tracked.strokeId,
        });
      }
      return;
    }

    const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
    const strokeId = this._currentStrokeMeta ? this._currentStrokeMeta.strokeId : null;
    this.diagnostics.recordPointerEvent('pointercancel', e, canvasPos, {
      isDrawing: false,
      role: 'stroke',
      strokeId,
    });
    this.interruptActiveStroke('pointercancel');
  }

  _handleLostPointerCapture(e) {
    if (this._handledPointerEvents.has(e)) return;
    this._handledPointerEvents.add(e);

    if (this._panState && e.pointerId === this._panState.pointerId) {
      const pid = e.pointerId;
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this._panState = null;
      this._panSawButtons = false;
      this._markTrackedPointerEnded(pid, 'lostpointercapture', { keepForTrailingUp: true });
      this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
        isDrawing: false,
        role: 'pan',
      });
      return;
    }

    if (
      this._transformSession &&
      this._transformSession.drag &&
      e.pointerId === this._transformSession.drag.pointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
        isDrawing: false,
        role: 'transform',
      });
      this._endTransformDrag('lostpointercapture');
      return;
    }

    if (this._blurSession && e.pointerId === this._blurSession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
        isDrawing: false,
        role: 'blur',
      });
      this._commitActiveBlur('lostpointercapture', { keepForTrailingUp: true });
      return;
    }

    if (this._liquifySession && e.pointerId === this._liquifySession.pointerId) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
        isDrawing: false,
        role: 'liquify',
      });
      this._commitActiveLiquify('lostpointercapture', { keepForTrailingUp: true });
      return;
    }

    if (
      this._shapeDraft &&
      this._shapeDraft.isActive &&
      this._shapeDraft.shapeType !== SHAPE_TYPES.POLYGON &&
      e.pointerId === this._shapePointerId
    ) {
      const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
      this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
        isDrawing: false,
        role: 'shape',
      });
      this._commitActiveShapeDrag('lostpointercapture', null, { keepForTrailingUp: true });
      return;
    }

    if (!this._activeStroke || e.pointerId !== this._activePointerId) {
      return;
    }

    const canvasPos = this.screenToCanvas(e.clientX, e.clientY);
    const strokeId = this._currentStrokeMeta ? this._currentStrokeMeta.strokeId : null;
    this.diagnostics.recordPointerEvent('lostpointercapture', e, canvasPos, {
      isDrawing: false,
      role: 'stroke',
      strokeId,
    });
    // Keep the raw capture-loss event, but let an imminent pen up supply the final
    // sample. A missing up must still commit exactly once as an interruption.
    if (this._activeStroke.pointerType === 'pen' && e.pointerType === 'pen' &&
        e.buttons === 0 && e.pressure === 0) {
      if (this._pendingPenLift) return;
      const lift = { x: e.clientX, y: e.clientY, timeStamp: e.timeStamp };
      this._pendingPenLift = lift;
      lift.timer = setTimeout(() => {
        if (this._pendingPenLift === lift) this.interruptActiveStroke('lostpointercapture');
      }, PEN_LIFT_WAIT_MS);
      return;
    }
    this.interruptActiveStroke('lostpointercapture');
  }

  _handlePointerLeave() {
    this._hoverCanvasPos = null;
    if (this._transformHoverHit !== null && (!this._transformSession || !this._transformSession.drag)) {
      this._transformHoverHit = null;
      this._emit('state', this.getState());
    }
    this.scheduleRender();
  }

  _handleGesture(e) {
    // Safari reports cumulative scale, not the ratio since the preceding frame.
    e.preventDefault();
    if (e.type === 'gestureend') {
      this._pinch = null;
    } else if (e.type === 'gesturestart') {
      const rect = this.displayCanvas.getBoundingClientRect();
      this._pinch = { zoom: this.viewport.zoom, x: e.clientX - rect.left, y: e.clientY - rect.top };
    } else if (this._pinch && Number.isFinite(e.scale) && e.scale > 0) {
      const { zoom, x, y } = this._pinch;
      this.setZoom(zoom * e.scale, x, y);
    }
  }

  _handleWheel(e) {
    e.preventDefault();
    if (this._pinch || (!e.ctrlKey && this._displayZoom.pinchOnly())) return;
    const rect = this.displayCanvas.getBoundingClientRect();
    const localX = e.clientX - rect.left;
    const localY = e.clientY - rect.top;

    const deltaScale = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 120 : 1;
    const dy = clamp(e.deltaY * deltaScale, -240, 240);
    const factor = Math.exp(-dy * (e.ctrlKey ? 0.008 : 0.0022));
    this.zoomBy(factor, localX, localY);
  }

  _finalizeActiveStroke(reason, { interrupted = false } = {}) {
    if (this._pendingPenLift) {
      clearTimeout(this._pendingPenLift.timer);
      this._pendingPenLift = null;
    }
    const stroke = this._activeStroke;
    const meta = this._currentStrokeMeta;
    this._activeStroke = null;
    this._activePointerId = null;
    this._activeStrokeSawButtons = false;
    this._activeStrokeMoveSeq = 0;
    this._currentStrokeMeta = null;

    if (!stroke) return;

    this.diagnostics.recordStrokeEnd({
      strokeId: meta ? meta.strokeId : null,
      pointerId: stroke.pointerId,
      pointerType: stroke.pointerType,
      reason,
      interrupted,
      pointCount: stroke.points.length,
    });

    const layer =
      (meta && meta.layerId ? this.layerStore.getLayer(meta.layerId) : null) ||
      this.layerStore.getActiveLayer();
    if (!layer) {
      this.strokeCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
      this._emit('stroke:cancel', {
        layerId: meta ? meta.layerId : null,
        strokeId: meta ? meta.strokeId : null,
        tool: stroke.tool,
        pointerType: stroke.pointerType,
        reason,
      });
      return;
    }

    stroke.finish(this.strokeCtx);

    const pad = Math.ceil(stroke.bounds.maxSize / 2) + 4;
    const rect = clampBoundsToCanvas(
      stroke.bounds,
      this.layerStore.width,
      this.layerStore.height,
      pad
    );

    if (rect) {
      const beforeDrawing = this.preStrokeCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
      const isEraser = stroke.tool === TOOLS.ERASER;
      const beforeCommitted = isEraser
        ? this.preStrokeCommittedCtx.getImageData(rect.x, rect.y, rect.width, rect.height)
        : null;
      const beforeMask = layer.semanticMask.readRect(rect);

      // Apply finished stroke to the active layer ONLY.
      // Eraser removes both user drawing AND committed AI pixels simultaneously (#5 AC #2).
      const dctx = layer.drawingCtx;
      dctx.save();
      if (isEraser) {
        dctx.globalCompositeOperation = 'destination-out';
        dctx.globalAlpha = 1.0;
      } else {
        dctx.globalCompositeOperation = 'source-over';
        dctx.globalAlpha = stroke.opacity;
      }
      dctx.drawImage(this.strokeCanvas, 0, 0);
      dctx.restore();

      if (isEraser) {
        const cctx = layer.committedCtx;
        cctx.save();
        cctx.globalCompositeOperation = 'destination-out';
        cctx.globalAlpha = 1.0;
        cctx.drawImage(this.strokeCanvas, 0, 0);
        cctx.restore();
      }

      const afterDrawing = layer.drawingCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
      const afterCommitted = isEraser
        ? layer.committedCtx.getImageData(rect.x, rect.y, rect.width, rect.height)
        : null;

      // Sync active layer's per-pixel semantic material mask atomically in canvas pixel space (#6).
      const activeMat = this.paletteStore.getActiveMaterial();
      const postCompositeRect = this.layerStore.getLayerCompositeImageData(layer.id, rect);
      if (isEraser) {
        layer.semanticMask.applyEraseComposite(rect, postCompositeRect);
      } else if (activeMat) {
        const strokeRectImg = this.strokeCtx.getImageData(rect.x, rect.y, rect.width, rect.height);
        layer.semanticMask.applyBrushFootprint(rect, strokeRectImg, activeMat.maskIndex, postCompositeRect);
      }
      const afterMask = layer.semanticMask.readRect(rect);

      // Allow external hooks to record atomic companion undo/redo actions.
      const extraUndoFns = [];
      const extraRedoFns = [];
      for (const hook of this._strokeCommitHooks) {
        const res = hook({
          layerId: layer.id,
          tool: stroke.tool,
          rect,
          strokeCanvas: this.strokeCanvas,
          strokeCtx: this.strokeCtx,
          stroke,
          materialId: activeMat ? activeMat.id : null,
          reason,
        });
        if (res && typeof res.undo === 'function') extraUndoFns.push(res.undo);
        if (res && typeof res.redo === 'function') extraRedoFns.push(res.redo);
      }

      this._isCommittingStroke = true;
      let editRevision;
      try {
        editRevision = this.layerStore.incrementEditRevision(layer.id);
      } finally {
        this._isCommittingStroke = false;
      }

      const commandMeta = {
        tool: stroke.tool,
        color: stroke.color,
        opacity: stroke.opacity,
        baseSize: stroke.baseSize,
        materialId: activeMat ? activeMat.id : null,
        pointerType: stroke.pointerType,
        pointCount: stroke.points.length,
        finalizeReason: reason,
      };

      if (isEraser) {
        this.history.push({
          type: 'erase',
          label: 'Eraser',
          layerId: layer.id,
          meta: { ...commandMeta, rect: { ...rect } },
          undo: () => {
            const target = this.layerStore.getLayer(layer.id);
            if (!target) return;
            this.layerStore.putLayerDrawingImageData(layer.id, beforeDrawing, rect.x, rect.y);
            this.layerStore.putLayerCommittedImageData(layer.id, beforeCommitted, rect.x, rect.y);
            target.semanticMask.writeRect(rect, beforeMask);
            this.layerStore.incrementEditRevision(layer.id);
            for (const fn of extraUndoFns) fn();
            this.scheduleRender();
          },
          redo: () => {
            const target = this.layerStore.getLayer(layer.id);
            if (!target) return;
            this.layerStore.putLayerDrawingImageData(layer.id, afterDrawing, rect.x, rect.y);
            this.layerStore.putLayerCommittedImageData(layer.id, afterCommitted, rect.x, rect.y);
            target.semanticMask.writeRect(rect, afterMask);
            this.layerStore.incrementEditRevision(layer.id);
            for (const fn of extraRedoFns) fn();
            this.scheduleRender();
          },
        });
      } else {
        this.history.push(
          createPixelPatchCommand({
            type: 'stroke',
            label: activeMat ? `Brush (${activeMat.name})` : 'Brush',
            layerId: layer.id,
            rect,
            beforeData: beforeDrawing,
            afterData: afterDrawing,
            applyPatch: (targetLayerId, imgData, patchRect) => {
              if (!this.layerStore.getLayer(targetLayerId)) return;
              this.layerStore.putLayerDrawingImageData(targetLayerId, imgData, patchRect.x, patchRect.y);
              this.layerStore.incrementEditRevision(targetLayerId);
              this.scheduleRender();
            },
            onUndoExtra: () => {
              const target = this.layerStore.getLayer(layer.id);
              if (target) target.semanticMask.writeRect(rect, beforeMask);
              for (const fn of extraUndoFns) fn();
            },
            onRedoExtra: () => {
              const target = this.layerStore.getLayer(layer.id);
              if (target) target.semanticMask.writeRect(rect, afterMask);
              for (const fn of extraRedoFns) fn();
            },
            meta: commandMeta,
          })
        );
      }

      this._emit('stroke:commit', {
        layerId: layer.id,
        strokeId: meta ? meta.strokeId : null,
        editRevision,
        tool: stroke.tool,
        pointerType: stroke.pointerType,
        pointCount: stroke.points.length,
        rect,
        reason,
      });
    } else {
      if (layer.previewMeta && layer.previewMeta.phase === 'stroke_stream') {
        this.layerStore.clearPreview(layer.id);
      }
      this._emit('stroke:cancel', {
        layerId: layer.id,
        strokeId: meta ? meta.strokeId : null,
        tool: stroke.tool,
        pointerType: stroke.pointerType,
        reason,
      });
    }

    this.strokeCtx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
    this._emit('state', this.getState());
    this.render();
  }

  scheduleRender() {
    if (this._destroyed || this._renderScheduled) return;
    this._renderScheduled = true;
    const raf = typeof requestAnimationFrame === 'function' ? requestAnimationFrame : (fn) => setTimeout(fn, 0);
    raf(() => {
      this._renderScheduled = false;
      if (!this._destroyed) {
        this.render();
      }
    });
  }

  /**
   * Render workspace background, transparency checkerboard, visible layers (bottom-to-top),
   * active stroke or display-only fresh previews, optional extension overlays, and cursor outline.
   */
  render() {
    if (this._destroyed) return;
    const ctx = this.displayCtx;
    const vp = this.viewport;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.displayCanvas.width, this.displayCanvas.height);

    ctx.setTransform(vp.dpr, 0, 0, vp.dpr, 0, 0);

    ctx.fillStyle = '#eceef2';
    ctx.fillRect(0, 0, vp.viewportWidth, vp.viewportHeight);

    const drawX = vp.panX;
    const drawY = vp.panY;
    const drawW = vp.canvasWidth * vp.zoom;
    const drawH = vp.canvasHeight * vp.zoom;

    ctx.save();
    ctx.shadowColor = 'rgba(15, 23, 42, 0.14)';
    ctx.shadowBlur = 20;
    ctx.shadowOffsetY = 6;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(drawX, drawY, drawW, drawH);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(drawX, drawY, drawW, drawH);
    ctx.clip();

    if (this._checkerPattern) {
      ctx.fillStyle = this._checkerPattern;
      ctx.fillRect(drawX, drawY, drawW, drawH);
    }

    ctx.save();
    ctx.translate(drawX, drawY);
    ctx.scale(vp.zoom, vp.zoom);
    ctx.imageSmoothingEnabled = vp.zoom < 2;

    const activeLayer = this.layerStore.getActiveLayer();
    const activeTransform = this._transformSession;
    const activeShapeLayerId = this.hasActiveShapeDraft()
      ? this._shapeLayerId || (activeLayer ? activeLayer.id : null)
      : null;
    for (const layer of this.layerStore.getLayers()) {
      if (!layer.visible) continue;
      const isActiveDrawing = Boolean(this._activeStroke && activeLayer && layer.id === activeLayer.id);
      const isActiveTransforming = Boolean(activeTransform && layer.id === activeTransform.layerId);
      const isActiveBlur = Boolean(this._blurSession && layer.id === this._blurSession.layerId);
      const isActiveLiquify = Boolean(
        this._liquifySession && layer.id === this._liquifySession.layerId
      );
      const isActiveShaping = Boolean(activeShapeLayerId && layer.id === activeShapeLayerId);
      const hasFreshPreview =
        this.showPreviews &&
        layer.previewVisible &&
        Boolean(layer.previewCanvas) &&
        layer.previewRevision === layer.editRevision;
      const hasLiveStrokePreview =
        hasFreshPreview &&
        isActiveDrawing &&
        Boolean(layer.previewMeta && layer.previewMeta.phase === 'stroke_stream');

      ctx.save();
      ctx.globalAlpha = layer.opacity;

      if (isActiveTransforming) {
        // Live non-destructive transform preview (base layer + floating transformed pixels)
        ctx.drawImage(activeTransform.baseCompositeCanvas, 0, 0);
        const dst = activeTransform.currentBounds;
        ctx.save();
        applyTransformAroundCenter(
          ctx,
          dst,
          dst.angle,
          Boolean(activeTransform.flipX),
          Boolean(activeTransform.flipY)
        );
        ctx.drawImage(
          activeTransform.liftedCompositeCanvas,
          dst.x,
          dst.y,
          dst.width,
          dst.height
        );
        ctx.restore();
      } else if (isActiveBlur || isActiveLiquify) {
        ctx.drawImage(this.liveToolCanvas, 0, 0);
      } else if (hasFreshPreview && !isActiveDrawing && !isActiveShaping) {
        // Display-only preview replaces visual presentation without mutating committed/drawing data.
        ctx.drawImage(layer.previewCanvas, 0, 0);
      } else if (isActiveDrawing && this._activeStroke.tool === TOOLS.BRUSH) {
        ctx.drawImage(layer.committedCanvas, 0, 0);
        ctx.drawImage(layer.drawingCanvas, 0, 0);
        ctx.save();
        ctx.globalAlpha = layer.opacity * this._activeStroke.opacity;
        ctx.drawImage(this.strokeCanvas, 0, 0);
        ctx.restore();
        if (hasLiveStrokePreview) {
          ctx.drawImage(layer.previewCanvas, 0, 0);
        }
      } else if (isActiveDrawing && this._activeStroke.tool === TOOLS.ERASER) {
        const sctx = this.scratchCompositeCtx;
        sctx.setTransform(1, 0, 0, 1, 0, 0);
        sctx.globalCompositeOperation = 'source-over';
        sctx.globalAlpha = 1.0;
        sctx.clearRect(0, 0, this.layerStore.width, this.layerStore.height);
        if (hasLiveStrokePreview) {
          sctx.drawImage(layer.previewCanvas, 0, 0);
        } else {
          sctx.drawImage(layer.committedCanvas, 0, 0);
          sctx.drawImage(layer.drawingCanvas, 0, 0);
        }
        sctx.globalCompositeOperation = 'destination-out';
        sctx.drawImage(this.strokeCanvas, 0, 0);
        sctx.globalCompositeOperation = 'source-over';
        ctx.drawImage(this.scratchCompositeCanvas, 0, 0);
      } else {
        ctx.drawImage(layer.committedCanvas, 0, 0);
        ctx.drawImage(layer.drawingCanvas, 0, 0);
      }

      ctx.restore();
    }

    if (activeTransform?.placement) drawPlacedImage(ctx, activeTransform);

    // Optional display-only semantic material mask diagnostic overlay (#6)
    if (this.showSemanticOverlay && activeLayer && activeLayer.visible && activeLayer.semanticMask) {
      if (activeTransform && !activeTransform.placement) {
        // Split the diagnostic colors only once, then move them with the floating artwork.
        const t = activeTransform;
        const src = t.sourceBounds;
        const dst = t.currentBounds;
        t.baseOverlay ??= createMaskOverlay(t.baseSemanticData, t.width, t.height);
        t.liftedOverlay ??= createMaskOverlay(t.liftedSemanticData, src.width, src.height);
        ctx.save();
        ctx.drawImage(t.baseOverlay, 0, 0);
        applyTransformAroundCenter(ctx, dst, dst.angle, Boolean(t.flipX), Boolean(t.flipY));
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(t.liftedOverlay, dst.x, dst.y, dst.width, dst.height);
        ctx.restore();
      } else if (this._liquifySession && activeLayer.id === this._liquifySession.layerId) {
        const liveMask = new SemanticMaskBuffer(this.layerStore.width, this.layerStore.height);
        const workingMask = this._liquifySession.session.getWorkingSemanticMask();
        if (workingMask) {
          liveMask.data.set(workingMask);
          liveMask.renderDiagnosticOverlay(this.semanticOverlayCanvas, 115);
          ctx.drawImage(this.semanticOverlayCanvas, 0, 0);
        }
      } else {
        activeLayer.semanticMask.renderDiagnosticOverlay(this.semanticOverlayCanvas, 115);
        ctx.drawImage(this.semanticOverlayCanvas, 0, 0);
      }
    }

    for (const renderer of this._overlayRenderers.values()) {
      ctx.save();
      renderer(ctx, { viewport: vp, engine: this });
      ctx.restore();
    }

    ctx.restore();
    ctx.restore();

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.14)';
    ctx.lineWidth = 1;
    ctx.strokeRect(drawX + 0.5, drawY + 0.5, Math.max(0, drawW - 1), Math.max(0, drawH - 1));

    // Photoshop-style crisp transform bounding box & 4 corner handles (rendered in viewport
    // CSS pixels outside canvas clip so handles remain visible & crisp even near canvas edges)
    if (this.tool === TOOLS.MOVE && !this.isSelectionToolActive()) {
      let boxRect = null;
      if (activeTransform) {
        boxRect = activeTransform.currentBounds;
      } else {
        if (this._displayTransformBounds === undefined) {
          this._displayTransformBounds = this.getTransformTargetBounds();
        }
        boxRect = this._displayTransformBounds;
      }

      if (boxRect) {
        const sr = canvasRectToScreenRect(boxRect.x, boxRect.y, boxRect.width, boxRect.height, vp);
        ctx.save();
        rotateAroundCenter(ctx, sr, boxRect.angle);
        ctx.setLineDash([]);
        // Subtle white halo for visibility over both dark and light art
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
        ctx.lineWidth = 3;
        ctx.strokeRect(sr.x, sr.y, sr.width, sr.height);

        ctx.strokeStyle = '#2563eb';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sr.x, sr.y, sr.width, sr.height);

        const corners = getTransformHandlePositions(sr);
        const handleSize = 8;
        const half = handleSize / 2;
        const activeHandle = activeTransform && activeTransform.drag
          ? activeTransform.drag.mode
          : this._transformHoverHit;

        // Keep the stem and grip the same size on screen at every zoom level.
        const gripX = sr.x + sr.width / 2;
        const gripY = sr.y - ROTATION_HANDLE_OFFSET;
        ctx.beginPath();
        ctx.moveTo(gripX, sr.y);
        ctx.lineTo(gripX, gripY);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(gripX, gripY, 5, 0, Math.PI * 2);
        ctx.fillStyle = activeHandle === 'rotate' ? '#2563eb' : '#ffffff';
        ctx.fill();
        ctx.stroke();

        for (const key of [
          TRANSFORM_HANDLES.NW,
          TRANSFORM_HANDLES.NE,
          TRANSFORM_HANDLES.SE,
          TRANSFORM_HANDLES.SW,
        ]) {
          const { x: hx, y: hy } = corners[key];
          const isHighlighted = activeHandle === key;
          ctx.fillStyle = isHighlighted ? '#2563eb' : '#ffffff';
          ctx.strokeStyle = '#2563eb';
          ctx.lineWidth = 1.5;
          ctx.fillRect(hx - half, hy - half, handleSize, handleSize);
          ctx.strokeRect(hx - half, hy - half, handleSize, handleSize);
        }
        ctx.restore();
      }
    }

    // Live Shape draft preview in exact canvas->screen viewport coordinates (#196)
    if (this.hasActiveShapeDraft()) {
      this._renderShapePreview(ctx, vp, activeLayer, drawX, drawY, drawW, drawH);
    }

    if (
      this.showCursorPreview &&
      this._hoverCanvasPos &&
      !this._panState &&
      !this._spacePressed &&
      (this.tool === TOOLS.BRUSH ||
        this.tool === TOOLS.ERASER ||
        this.tool === TOOLS.BLUR ||
        this.tool === TOOLS.LIQUIFY)
    ) {
      const localX = this._hoverCanvasPos.x * vp.zoom + vp.panX;
      const localY = this._hoverCanvasPos.y * vp.zoom + vp.panY;
      const cursorDiameter =
        this.tool === TOOLS.BLUR
          ? this.blurSize
          : this.tool === TOOLS.LIQUIFY
            ? this.liquifySize
            : this.brushSize;
      const radius = Math.max(2, (cursorDiameter * vp.zoom) / 2);

      ctx.save();
      ctx.beginPath();
      ctx.arc(localX, localY, radius, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(localX, localY, radius, 0, Math.PI * 2);
      ctx.strokeStyle =
        this.tool === TOOLS.ERASER
          ? '#f87171'
          : this.tool === TOOLS.BLUR
            ? '#93c5fd'
            : this.tool === TOOLS.LIQUIFY
              ? '#c4b5fd'
              : '#ffffff';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.restore();
    }
  }

  /**
   * Extension hook for #5/#12/#13 canvas-space overlays.
   */
  setOverlayRenderer(id, rendererFn) {
    if (rendererFn) {
      this._overlayRenderers.set(id, rendererFn);
    } else {
      this._overlayRenderers.delete(id);
    }
    this.scheduleRender();
  }

  /**
   * Extension hook for #6 semantic material mask atomic sync on stroke commit.
   */
  registerStrokeCommitHook(hookFn) {
    this._strokeCommitHooks.add(hookFn);
    return () => {
      this._strokeCommitHooks.delete(hookFn);
    };
  }

  getState() {
    const activeLayer = this.layerStore.getActiveLayer();
    return {
      tool: this.tool,
      spacePan: this._spacePressed,
      brushColor: this.brushColor,
      brushSize: this.brushSize,
      brushOpacity: this.brushOpacity,
      pressureAffectsSize: this.pressureAffectsSize,
      fillTolerance: this.fillTolerance,
      fillContiguous: this.fillContiguous,
      shapeType: this.shapeType,
      shapePaintMode: this.shapePaintMode,
      shapeStrokeWidth: this.shapeStrokeWidth,
      shapeStrokeColor: this.shapeStrokeColor,
      hasActiveShapeDraft: this.hasActiveShapeDraft(),
      blurSize: this.blurSize,
      blurStrength: this.blurStrength,
      liquifySize: this.liquifySize,
      liquifyStrength: this.liquifyStrength,
      showPreviews: this.showPreviews,
      showSemanticOverlay: this.showSemanticOverlay,
      documentEpoch: this.layerStore.documentEpoch,
      activeMaterialId: this.paletteStore.activeMaterialId,
      materialCount: this.paletteStore.materials.length,
      maxMaterials: this.paletteStore.maxMaterials,
      canvasWidth: this.layerStore.width,
      canvasHeight: this.layerStore.height,
      activeLayerId: activeLayer ? activeLayer.id : null,
      activeLayerName: activeLayer ? activeLayer.name : null,
      activeLayerVisible: activeLayer ? activeLayer.visible : true,
      activeEditRevision: activeLayer ? activeLayer.editRevision : 0,
      layerCount: this.layerStore.layers.length,
      maxLayers: this.layerStore.maxLayers,
      hasPlaceableLayer:
        this.layerStore.layers.length < this.layerStore.maxLayers ||
        this.layerStore.hasEmptyUnusedLayer({ checkPixels: false }),
      layers: this.layerStore.getLayerSummaries(),
      viewport: { ...this.viewport },
      history: this.history.getState(),
      isDrawing: Boolean(
        this._activeStroke ||
          this._blurSession ||
          this._liquifySession ||
          this.hasActiveShapeDraft()
      ),
      transform: this.getTransformState(),
      transformHoverHit: this._transformHoverHit,
      hasTransformTarget: Boolean(
        (this._transformSession && !this._transformSession.placement) ||
          ((this.tool === TOOLS.MOVE || Boolean(this.getSelectionMaskCanvas())) &&
            this.hasTransformTarget())
      ),
      clipboard: this.getClipboardState(),
    };
  }

  on(eventName, listener) {
    if (!this._listeners.has(eventName)) {
      this._listeners.set(eventName, new Set());
    }
    this._listeners.get(eventName).add(listener);
    return () => this.off(eventName, listener);
  }

  off(eventName, listener) {
    const set = this._listeners.get(eventName);
    if (set) set.delete(listener);
  }

  _emit(eventName, payload) {
    const set = this._listeners.get(eventName);
    if (!set) return;
    for (const listener of set) {
      listener(payload);
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.interruptActiveStroke('destroy');
    this._clipboard = null;
    this._panState = null;
    this._panSawButtons = false;
    this._trackedPointers.clear();

    this.displayCanvas.removeEventListener('pointerdown', this._onPointerDown);
    this.displayCanvas.removeEventListener('pointermove', this._onPointerMove);
    this.displayCanvas.removeEventListener('pointerup', this._onPointerUp);
    this.displayCanvas.removeEventListener('pointercancel', this._onPointerCancel);
    this.displayCanvas.removeEventListener('lostpointercapture', this._onLostPointerCapture);
    this.displayCanvas.removeEventListener('pointerleave', this._onPointerLeave);
    this.displayCanvas.removeEventListener('dblclick', this._onDblClick);
    this.displayCanvas.removeEventListener('wheel', this._onWheel);
    this.displayCanvas.removeEventListener('gesturestart', this._onGesture);
    this.displayCanvas.removeEventListener('gesturechange', this._onGesture);
    this.displayCanvas.removeEventListener('gestureend', this._onGesture);
    this._displayZoom.destroy();
    this.displayCanvas.removeEventListener('contextmenu', this._onContextMenu);

    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerup', this._onPointerUp);
      window.removeEventListener('pointercancel', this._onPointerCancel);
      window.removeEventListener('keydown', this._onKeyDown);
      window.removeEventListener('blur', this._onWindowBlur);
      window.removeEventListener('resize', this._onWindowResize);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('visibilitychange', this._onVisibilityChange);
    }
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (this._dprMediaQuery) {
      if (typeof this._dprMediaQuery.removeEventListener === 'function') {
        this._dprMediaQuery.removeEventListener('change', this._onDprMediaChange);
      } else if (typeof this._dprMediaQuery.removeListener === 'function') {
        this._dprMediaQuery.removeListener(this._onDprMediaChange);
      }
      this._dprMediaQuery = null;
    }
    if (this._unsubHistory) this._unsubHistory();
    if (this._unsubDiagnostics) this._unsubDiagnostics();
    if (this._unsubLayers) this._unsubLayers();
    if (this._unsubPalette) this._unsubPalette();
    if (this._unsubSelectionController) this._unsubSelectionController();
    this._listeners.clear();
  }
}
