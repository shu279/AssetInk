/**
 * Region Selection Tools for AssetInk (Issues #13 & #71):
 * Freehand Lasso (`L`) and Rectangular Marquee (`M`).
 *
 * Design guarantees:
 * - Works via PointerEvent (Apple Pencil over Sidecar, Mac mouse, trackpad) + getCoalescedEvents().
 * - Captures pointer events on `engine.viewportElement` in capture phase while active so brush/eraser/
 *   fill strokes never fire accidentally, while preserving Space+drag and middle-button pan & wheel zoom.
 * - Converts all coordinates via `engine.screenToCanvas(clientX, clientY)` so selecting while zoomed
 *   and panned maps to exact canvas pixel coordinates invariant under zoom, pan, resize, and DPR.
 * - Both `'lasso'` and `'rect'` modes rasterize onto the exact same `(width, height)` canonical
 *   binary RGBA PNG mask: inside = (255, 255, 255, 255), outside = (0, 0, 0, 0), strictly separate
 *   from `materials[]`.
 * - Switching from Rect/Lasso (`M`/`L`) to Paint Bucket (`G`), Brush (`B`), Eraser (`E`), or Pan (`H`)
 *   preserves the active selection mask so Paint Bucket fills or partial AI finishes work seamlessly.
 * - Supports Photoshop deselect (`Cmd+D` / `Ctrl+D`), `Esc`, and single tap/click on canvas.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { exportRegionMaskPngBase64 } from '../canvas/semanticMask.js';
import { transformBinaryMaskData, transformPolygonPoints } from '../canvas/transform.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

export const SELECTION_MODES = Object.freeze({
  LASSO: 'lasso',
  RECT: 'rect',
});

export const TAP_DRAG_THRESHOLD_PX = 3;
const TAP_DRAG_THRESHOLD_SQ = TAP_DRAG_THRESHOLD_PX * TAP_DRAG_THRESHOLD_PX;

function defaultCreateCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function isTextInputFocused(doc) {
  const el = doc && doc.activeElement;
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el.isContentEditable);
}

function isModalDialogOpen(doc) {
  return Boolean(doc?.querySelector?.('dialog[open]'));
}

function extractCoalesced(pointerEvent) {
  if (typeof pointerEvent.getCoalescedEvents === 'function') {
    try {
      const list = pointerEvent.getCoalescedEvents();
      if (Array.isArray(list) && list.length > 0) return list;
    } catch {
      // Fall back to top-level PointerEvent.
    }
  }
  return [pointerEvent];
}

/**
 * Threshold an RGBA canvas in-place into strict canonical binary mask pixels:
 * inside = (255, 255, 255, 255), outside = (0, 0, 0, 0).
 * Returns `{ pixelCount, bounds }`.
 */
export function canonicalizeBinaryMaskCanvas(canvas) {
  const width = canvas.width;
  const height = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const img = ctx.getImageData(0, 0, width, height);
  const data = img.data;

  let pixelCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width * 4;
    for (let x = 0; x < width; x += 1) {
      const p = rowOff + x * 4;
      const alpha = data[p + 3];
      const lum = (data[p] + data[p + 1] + data[p + 2]) / 3;
      const weight = (lum * alpha) / 255;
      if (weight >= 127.5) {
        data[p] = 255;
        data[p + 1] = 255;
        data[p + 2] = 255;
        data[p + 3] = 255;
        pixelCount += 1;
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      } else {
        data[p] = 0;
        data[p + 1] = 0;
        data[p + 2] = 0;
        data[p + 3] = 0;
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  const bounds =
    pixelCount > 0
      ? { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }
      : null;
  return { pixelCount, bounds };
}

/**
 * Rasterize a polygon of canvas-pixel coordinates `[{ x, y }, ...]` onto an exact `(width, height)`
 * canonical binary RGBA mask canvas (inside=(255,255,255,255), outside=(0,0,0,0)).
 */
export function rasterizePolygonToBinaryMask(
  points,
  width,
  height,
  { createCanvas = defaultCreateCanvas } = {}
) {
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, width, height);

  if (!Array.isArray(points) || points.length < 3) {
    return { canvas, pixelCount: 0, bounds: null };
  }

  ctx.save();
  ctx.fillStyle = '#FFFFFF';
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length; i += 1) {
    ctx.lineTo(points[i].x, points[i].y);
  }
  ctx.closePath();
  ctx.fill('nonzero');
  ctx.restore();

  const { pixelCount, bounds } = canonicalizeBinaryMaskCanvas(canvas);
  return { canvas, pixelCount, bounds };
}

/**
 * Compute a marquee rectangle from drag start/end points in canvas coordinates.
 * When `constrainSquare` is true (Shift held), constrains to a square using `max(|dx|, |dy|)`
 * anchored at `start`, matching Photoshop's Rectangular Marquee behavior.
 */
export function computeMarqueeRect(start, end, { constrainSquare = false } = {}) {
  if (!start || !end) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  let dx = Number(end.x) - Number(start.x);
  let dy = Number(end.y) - Number(start.y);
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  if (constrainSquare) {
    const side = Math.max(Math.abs(dx), Math.abs(dy));
    dx = (dx < 0 ? -1 : 1) * side;
    dy = (dy < 0 ? -1 : 1) * side;
  }
  const endX = Number(start.x) + dx;
  const endY = Number(start.y) + dy;
  const x0 = Math.min(Number(start.x), endX);
  const y0 = Math.min(Number(start.y), endY);
  const x1 = Math.max(Number(start.x), endX);
  const y1 = Math.max(Number(start.y), endY);
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/**
 * Rasterize a canvas-space rectangle `{ x, y, width, height }` onto an exact `(width, height)`
 * canonical binary RGBA mask canvas (inside=(255,255,255,255), outside=(0,0,0,0)).
 */
export function rasterizeRectToBinaryMask(
  rect,
  width,
  height,
  { createCanvas = defaultCreateCanvas } = {}
) {
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, width, height);

  if (!rect) {
    return { canvas, pixelCount: 0, bounds: null };
  }

  const rx0 = Math.min(Number(rect.x), Number(rect.x) + Number(rect.width));
  const ry0 = Math.min(Number(rect.y), Number(rect.y) + Number(rect.height));
  const rx1 = Math.max(Number(rect.x), Number(rect.x) + Number(rect.width));
  const ry1 = Math.max(Number(rect.y), Number(rect.y) + Number(rect.height));

  if (!Number.isFinite(rx0) || !Number.isFinite(ry0) || !Number.isFinite(rx1) || !Number.isFinite(ry1)) {
    return { canvas, pixelCount: 0, bounds: null };
  }

  const x0 = Math.max(0, Math.min(width, Math.round(rx0)));
  const y0 = Math.max(0, Math.min(height, Math.round(ry0)));
  const x1 = Math.max(0, Math.min(width, Math.round(rx1)));
  const y1 = Math.max(0, Math.min(height, Math.round(ry1)));
  const rw = x1 - x0;
  const rh = y1 - y0;

  if (rw <= 0 || rh <= 0) {
    return { canvas, pixelCount: 0, bounds: null };
  }

  const img = ctx.createImageData(width, height);
  const data = img.data;
  for (let y = y0; y < y1; y += 1) {
    const rowOff = y * width * 4;
    for (let x = x0; x < x1; x += 1) {
      const p = rowOff + x * 4;
      data[p] = 255;
      data[p + 1] = 255;
      data[p + 2] = 255;
      data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);

  return {
    canvas,
    pixelCount: rw * rh,
    bounds: { x: x0, y: y0, width: rw, height: rh },
  };
}

/**
 * Clone a mask canvas into an independent offscreen canvas snapshot.
 */
export function cloneMaskCanvas(sourceCanvas, { createCanvas = defaultCreateCanvas } = {}) {
  if (!sourceCanvas) return null;
  const copy = createCanvas(sourceCanvas.width, sourceCanvas.height);
  const ctx = copy.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, copy.width, copy.height);
  ctx.drawImage(sourceCanvas, 0, 0);
  return copy;
}

export class LassoTool {
  constructor({
    engine,
    layerStore = null,
    overlayId = 'editor-lasso-overlay',
    createCanvas = defaultCreateCanvas,
    decodePng = decodePngBase64,
    root = typeof document !== 'undefined' ? document : null,
  }) {
    if (!engine) {
      throw new Error('LassoTool requires a CanvasEngine instance.');
    }

    this._engine = engine;
    this._layerStore = layerStore || engine.layerStore;
    this._overlayId = overlayId;
    this._createCanvas = createCanvas;
    this._decodePng = decodePng;
    this._root = root;
    this._doc = (root && (root.ownerDocument || root)) || (typeof document !== 'undefined' ? document : null);

    this.active = false;
    this.mode = SELECTION_MODES.LASSO;
    this.selectionShape = null;
    this.isTracing = false;
    this._activePointerId = null;
    this._toolWhenActivated = engine.tool;
    this._savedCursorPreview = engine.showCursorPreview;

    this.points = [];
    this._prevPointsBeforeTrace = null;
    this._pointerDownClient = null;
    this._maxScreenDragDistSq = 0;
    this._rectStart = null;
    this._rectCurrent = null;
    this._rectConstrainSquare = false;
    this._liveRect = null;
    this.maskCanvas = null;
    this.maskPixelCount = 0;
    this.maskBounds = null;
    this._tintCanvas = null;

    this._listeners = new Set();
    this._destroyed = false;

    this._bindEvents();
    this._registerOverlay();
  }

  _bindEvents() {
    this._onPointerDown = (e) => this._handlePointerDown(e);
    this._onPointerMove = (e) => this._handlePointerMove(e);
    this._onPointerUp = (e) => this._handlePointerUp(e);
    this._onPointerCancel = (e) => this._handlePointerCancel(e);
    this._onWindowBlur = () => this._interruptTrace('window-blur');
    this._onKeyDown = (e) => this._handleKeyDown(e);
    this._onKeyUp = (e) => this._handleKeyUp(e);
    this._onToolRailClick = (e) => {
      if (!this.active) return;
      const target = e.target && typeof e.target.closest === 'function' ? e.target.closest('.tool-btn[data-tool]') : null;
      if (target) {
        this.deactivate();
      }
    };

    const vp = this._engine.viewportElement;
    // Capture phase on viewportElement runs strictly BEFORE displayCanvas target listeners!
    vp.addEventListener('pointerdown', this._onPointerDown, true);
    vp.addEventListener('pointermove', this._onPointerMove, true);
    vp.addEventListener('pointerup', this._onPointerUp, true);
    vp.addEventListener('pointercancel', this._onPointerCancel, true);

    if (typeof window !== 'undefined') {
      window.addEventListener('pointerup', this._onPointerUp, true);
      window.addEventListener('pointercancel', this._onPointerCancel, true);
      window.addEventListener('blur', this._onWindowBlur);
      window.addEventListener('keydown', this._onKeyDown);
      window.addEventListener('keyup', this._onKeyUp);
    }

    if (this._root && typeof this._root.addEventListener === 'function') {
      this._root.addEventListener('click', this._onToolRailClick, true);
    }

    this._unsubEngine = this._engine.on('state', (st) => {
      if (this._destroyed) return;
      if (this.active && st.tool !== this._toolWhenActivated) {
        this.deactivate();
      }
    });

    this._unsubLayers = this._layerStore.subscribe((event) => {
      if (this._destroyed || !event) return;
      if (event.type === 'document:reset') {
        this._interruptTrace('document-reset');
        this.clearSelection();
      }
    });
  }

  _registerOverlay() {
    this._engine.setOverlayRenderer(this._overlayId, (ctx, { viewport }) => {
      const hasMask = Boolean(this.maskCanvas && this.maskPixelCount > 0);
      const hasLiveRect = Boolean(
        this.isTracing &&
          this.mode === SELECTION_MODES.RECT &&
          this._liveRect &&
          (this._liveRect.width > 0 || this._liveRect.height > 0)
      );
      const hasLiveLasso = Boolean(
        this.isTracing && this.mode === SELECTION_MODES.LASSO && this.points.length >= 2
      );
      if (!hasMask && !hasLiveRect && !hasLiveLasso) return;

      const invZoom = 1 / Math.max(0.2, viewport.zoom || 1);
      const lineW = Math.max(1, 1.5 * invZoom);
      const dashLen = Math.max(2, 5 * invZoom);

      ctx.save();

      // Subtle translucent tint over selected binary mask pixels
      if (hasMask && !this.isTracing && this._tintCanvas) {
        ctx.drawImage(this._tintCanvas, 0, 0);
      }

      // Live Rectangular Marquee drag outline (crisp double-contrast dashed rectangle)
      if (hasLiveRect) {
        const r = this._liveRect;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx.lineWidth = lineW * 1.8;
        ctx.setLineDash([]);
        ctx.strokeRect(r.x, r.y, r.width, r.height);

        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = lineW;
        ctx.setLineDash([dashLen, dashLen]);
        ctx.strokeRect(r.x, r.y, r.width, r.height);
      } else if (!this.isTracing && hasMask && this.selectionShape === SELECTION_MODES.RECT && this.maskBounds) {
        // Committed Rectangular Marquee outline (double-contrast marching-ants style rectangle)
        const b = this.maskBounds;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx.lineWidth = lineW * 1.8;
        ctx.setLineDash([]);
        ctx.strokeRect(b.x, b.y, b.width, b.height);

        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = lineW;
        ctx.setLineDash([dashLen, dashLen]);
        ctx.strokeRect(b.x, b.y, b.width, b.height);
      } else if (this.points.length >= 2) {
        // Freehand Lasso outline (live trace or committed polygon)
        ctx.beginPath();
        ctx.moveTo(this.points[0].x, this.points[0].y);
        for (let i = 1; i < this.points.length; i += 1) {
          ctx.lineTo(this.points[i].x, this.points[i].y);
        }
        if (!this.isTracing && this.points.length >= 3) {
          ctx.closePath();
        }

        ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx.lineWidth = lineW * 1.8;
        ctx.setLineDash([]);
        ctx.stroke();

        ctx.strokeStyle = this.isTracing ? '#38bdf8' : '#ffffff';
        ctx.lineWidth = lineW;
        ctx.setLineDash([dashLen, dashLen]);
        ctx.stroke();

        // While tracing, show closing guide back to start point
        if (this.isTracing && this.points.length >= 3) {
          ctx.beginPath();
          ctx.moveTo(this.points[this.points.length - 1].x, this.points[this.points.length - 1].y);
          ctx.lineTo(this.points[0].x, this.points[0].y);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
          ctx.lineWidth = lineW * 0.9;
          ctx.setLineDash([dashLen * 0.6, dashLen * 0.8]);
          ctx.stroke();
        }
      } else if (hasMask && this.maskBounds) {
        // Imported mask without polygon vertices: draw crisp double-contrast bounds frame
        const b = this.maskBounds;
        ctx.strokeStyle = 'rgba(0, 0, 0, 0.85)';
        ctx.lineWidth = lineW * 1.8;
        ctx.setLineDash([]);
        ctx.strokeRect(b.x, b.y, b.width, b.height);

        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = lineW;
        ctx.setLineDash([dashLen, dashLen]);
        ctx.strokeRect(b.x, b.y, b.width, b.height);
      }

      ctx.restore();
    });
  }

  _rebuildTintCanvas() {
    if (!this.maskCanvas || this.maskPixelCount === 0) {
      this._tintCanvas = null;
      return;
    }
    const w = this.maskCanvas.width;
    const h = this.maskCanvas.height;
    const tint = this._createCanvas(w, h);
    const tctx = tint.getContext('2d');
    tctx.drawImage(this.maskCanvas, 0, 0);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = 'rgba(56, 189, 248, 0.16)';
    tctx.fillRect(0, 0, w, h);
    this._tintCanvas = tint;
  }

  _handleKeyDown(e) {
    if (this._destroyed || isTextInputFocused(this._doc) || isModalDialogOpen(this._doc)) return;

    // Live Shift square-constraint toggle while dragging a Rectangular Marquee
    if (e.key === 'Shift' && this.isTracing && this.mode === SELECTION_MODES.RECT && this._rectStart && this._rectCurrent) {
      this._rectConstrainSquare = true;
      this._liveRect = computeMarqueeRect(this._rectStart, this._rectCurrent, {
        constrainSquare: true,
      });
      this._engine.scheduleRender();
      return;
    }

    const key = String(e.key || '').toLowerCase();
    const mod = Boolean(e.metaKey || e.ctrlKey);

    // Photoshop Deselect: Cmd+D / Ctrl+D
    if (mod && !e.altKey && !e.shiftKey && key === 'd') {
      if (this.isTracing) {
        e.preventDefault();
        this._interruptTrace('escape');
      } else if (this.hasSelection()) {
        e.preventDefault();
        this.clearSelection();
      } else if (this.active) {
        e.preventDefault();
      }
      return;
    }

    if (mod || e.altKey) return;

    if (key === 'l') {
      this.activate(SELECTION_MODES.LASSO);
    } else if (key === 'm') {
      this.activate(SELECTION_MODES.RECT);
    } else if (key === 'b' || key === 'e' || key === 'g' || key === 'v' || key === 'h') {
      if (this.active) this.deactivate();
    } else if (key === 'escape') {
      if (
        e.defaultPrevented ||
        e._assetInkTransformHandled ||
        (typeof this._engine.hasActiveTransform === 'function' && this._engine.hasActiveTransform())
      ) {
        return;
      }
      if (this.isTracing) {
        this._interruptTrace('escape');
      } else if (this.hasSelection()) {
        this.clearSelection();
      } else if (this.active) {
        this.deactivate();
      }
    }
  }

  _handleKeyUp(e) {
    if (this._destroyed) return;
    if (e.key === 'Shift' && this.isTracing && this.mode === SELECTION_MODES.RECT && this._rectStart && this._rectCurrent) {
      this._rectConstrainSquare = false;
      this._liveRect = computeMarqueeRect(this._rectStart, this._rectCurrent, {
        constrainSquare: false,
      });
      this._engine.scheduleRender();
    }
  }

  _shouldInterceptPointer(e) {
    if (!this.active || this._destroyed) return false;
    if (e.target !== this._engine.displayCanvas && !this.isTracing) return false;
    // Allow Space+drag and middle-mouse pan even while a selection tool is active!
    if (!this.isTracing && (this._engine.getState().spacePan || e.button === 1)) {
      return false;
    }
    return true;
  }

  _recordScreenDrag(clientX, clientY) {
    if (!this._pointerDownClient) return;
    if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return;
    const dx = clientX - this._pointerDownClient.x;
    const dy = clientY - this._pointerDownClient.y;
    const d2 = dx * dx + dy * dy;
    if (d2 > this._maxScreenDragDistSq) {
      this._maxScreenDragDistSq = d2;
    }
  }

  _handlePointerDown(e) {
    if (!this._shouldInterceptPointer(e)) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;

    e.preventDefault();
    e.stopPropagation();

    // Re-check DPR for Sidecar display transitions before converting coordinates.
    this._engine.syncViewportSize('lasso-pointerdown-dpr-check');

    const pt = this._engine.screenToCanvas(e.clientX, e.clientY);
    this._prevPointsBeforeTrace = this.points.map((p) => ({ x: p.x, y: p.y }));
    this._pointerDownClient =
      Number.isFinite(e.clientX) && Number.isFinite(e.clientY)
        ? { x: e.clientX, y: e.clientY }
        : null;
    this._maxScreenDragDistSq = 0;
    this.isTracing = true;
    this._activePointerId = e.pointerId;

    if (this.mode === SELECTION_MODES.RECT) {
      this._rectStart = { x: pt.x, y: pt.y };
      this._rectCurrent = { x: pt.x, y: pt.y };
      this._rectConstrainSquare = Boolean(e.shiftKey);
      this._liveRect = { x: pt.x, y: pt.y, width: 0, height: 0 };
    } else {
      this._rectStart = null;
      this._rectCurrent = null;
      this._rectConstrainSquare = false;
      this._liveRect = null;
      this.points = [{ x: pt.x, y: pt.y }];
    }

    if (typeof this._engine.displayCanvas.setPointerCapture === 'function' && Number.isFinite(e.pointerId)) {
      try {
        this._engine.displayCanvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore synthetic event capture errors.
      }
    }

    this._emitState();
    this._engine.scheduleRender();
  }

  _handlePointerMove(e) {
    if (!this.isTracing || e.pointerId !== this._activePointerId) return;

    e.preventDefault();
    e.stopPropagation();

    const samples = extractCoalesced(e);
    for (const sample of samples) {
      this._recordScreenDrag(sample.clientX, sample.clientY);
    }
    if (this.mode === SELECTION_MODES.RECT) {
      const last = samples[samples.length - 1];
      const pt = this._engine.screenToCanvas(last.clientX, last.clientY);
      this._rectCurrent = { x: pt.x, y: pt.y };
      if (typeof e.shiftKey === 'boolean') {
        this._rectConstrainSquare = e.shiftKey;
      }
      this._liveRect = computeMarqueeRect(this._rectStart, this._rectCurrent, {
        constrainSquare: this._rectConstrainSquare,
      });
      this._engine.scheduleRender();
      return;
    }

    for (const sample of samples) {
      const pt = this._engine.screenToCanvas(sample.clientX, sample.clientY);
      const prev = this.points[this.points.length - 1];
      const dx = pt.x - prev.x;
      const dy = pt.y - prev.y;
      // Keep vertices reasonably spaced in canvas space without losing detail.
      if (dx * dx + dy * dy >= 0.5) {
        this.points.push({ x: pt.x, y: pt.y });
      }
    }
    this._engine.scheduleRender();
  }

  _handlePointerUp(e) {
    if (!this.isTracing || e.pointerId !== this._activePointerId) return;

    e.preventDefault();
    e.stopPropagation();

    this._recordScreenDrag(e.clientX, e.clientY);
    const isSingleTap = Boolean(
      this._pointerDownClient && this._maxScreenDragDistSq < TAP_DRAG_THRESHOLD_SQ
    );
    this._pointerDownClient = null;
    this._maxScreenDragDistSq = 0;

    const pt = this._engine.screenToCanvas(e.clientX, e.clientY);
    const pid = this._activePointerId;
    this.isTracing = false;
    this._activePointerId = null;
    this._releaseCaptureSafe(pid);

    if (isSingleTap) {
      this._prevPointsBeforeTrace = null;
      this._rectStart = null;
      this._rectCurrent = null;
      this._rectConstrainSquare = false;
      this._liveRect = null;
      const cleared = this.clearSelection();
      if (!cleared) {
        this._emitState();
        this._engine.render();
      }
      return;
    }

    if (this.mode === SELECTION_MODES.RECT) {
      this._rectCurrent = { x: pt.x, y: pt.y };
      if (typeof e.shiftKey === 'boolean') {
        this._rectConstrainSquare = e.shiftKey;
      }
      const rect = computeMarqueeRect(this._rectStart, this._rectCurrent, {
        constrainSquare: this._rectConstrainSquare,
      });
      this._prevPointsBeforeTrace = null;
      this._rectStart = null;
      this._rectCurrent = null;
      this._rectConstrainSquare = false;
      this._liveRect = null;
      this._commitRect(rect);
      return;
    }

    const prev = this.points[this.points.length - 1];
    if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) >= 0.25) {
      this.points.push({ x: pt.x, y: pt.y });
    }

    this._prevPointsBeforeTrace = null;
    this._commitPolygon(this.points);
  }

  _handlePointerCancel(e) {
    if (!this.isTracing || e.pointerId !== this._activePointerId) return;
    e.stopPropagation();
    this._interruptTrace('pointercancel');
  }

  _interruptTrace(reason) {
    if (!this.isTracing) return;
    const pid = this._activePointerId;
    const prevPoints = this._prevPointsBeforeTrace;
    this._prevPointsBeforeTrace = null;
    this._pointerDownClient = null;
    this._maxScreenDragDistSq = 0;
    this.isTracing = false;
    this._activePointerId = null;
    this._releaseCaptureSafe(pid);

    if (this.mode === SELECTION_MODES.RECT) {
      const liveRect = this._liveRect;
      this._rectStart = null;
      this._rectCurrent = null;
      this._rectConstrainSquare = false;
      this._liveRect = null;
      if (reason !== 'escape' && liveRect && liveRect.width > 0 && liveRect.height > 0) {
        this._commitRect(liveRect);
      } else {
        this._emitState();
        this._engine.scheduleRender();
      }
      return;
    }

    if (reason !== 'escape' && this.points.length >= 3) {
      this._commitPolygon(this.points);
    } else {
      this.points = Array.isArray(prevPoints) ? prevPoints : [];
      this._emitState();
      this._engine.scheduleRender();
    }
  }

  _rectBoundsToPoints(b) {
    return [
      { x: b.x, y: b.y },
      { x: b.x + b.width, y: b.y },
      { x: b.x + b.width, y: b.y + b.height },
      { x: b.x, y: b.y + b.height },
    ];
  }

  _releaseCaptureSafe(pointerId) {
    if (typeof this._engine.displayCanvas.releasePointerCapture === 'function' && Number.isFinite(pointerId)) {
      try {
        if (
          typeof this._engine.displayCanvas.hasPointerCapture !== 'function' ||
          this._engine.displayCanvas.hasPointerCapture(pointerId)
        ) {
          this._engine.displayCanvas.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore
      }
    }
  }

  _commitRect(rect) {
    const { canvas, pixelCount, bounds } = rasterizeRectToBinaryMask(
      rect,
      this._layerStore.width,
      this._layerStore.height,
      { createCanvas: this._createCanvas }
    );

    if (pixelCount === 0) {
      this.points = [];
      this.selectionShape = null;
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
    } else {
      this.selectionShape = SELECTION_MODES.RECT;
      this.points = this._rectBoundsToPoints(bounds);
      this.maskCanvas = canvas;
      this.maskPixelCount = pixelCount;
      this.maskBounds = bounds;
      this._rebuildTintCanvas();
    }

    this._emitState();
    this._engine.render();
    return { ok: pixelCount > 0, pixelCount, bounds };
  }

  _commitPolygon(points) {
    const { canvas, pixelCount, bounds } = rasterizePolygonToBinaryMask(
      points,
      this._layerStore.width,
      this._layerStore.height,
      { createCanvas: this._createCanvas }
    );

    if (pixelCount === 0) {
      this.points = [];
      this.selectionShape = null;
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
    } else {
      this.selectionShape = SELECTION_MODES.LASSO;
      this.points = points.map((p) => ({ x: p.x, y: p.y }));
      this.maskCanvas = canvas;
      this.maskPixelCount = pixelCount;
      this.maskBounds = bounds;
      this._rebuildTintCanvas();
    }

    this._emitState();
    this._engine.render();
    return { ok: pixelCount > 0, pixelCount, bounds };
  }

  setMode(mode) {
    const nextMode = mode === SELECTION_MODES.RECT ? SELECTION_MODES.RECT : SELECTION_MODES.LASSO;
    if (this.mode === nextMode) return this.mode;
    if (this.isTracing) {
      this._interruptTrace('mode-switch');
    }
    this.mode = nextMode;
    this._emitState();
    this._engine.scheduleRender();
    return this.mode;
  }

  getMode() {
    return this.mode;
  }

  activate(mode = SELECTION_MODES.LASSO) {
    if (this._destroyed) return;
    const nextMode = mode === SELECTION_MODES.RECT ? SELECTION_MODES.RECT : SELECTION_MODES.LASSO;
    if (this.active) {
      if (this.mode !== nextMode) {
        this.setMode(nextMode);
      }
      return;
    }
    this._engine.interruptActiveStroke('lasso-activate');
    this._toolWhenActivated = this._engine.tool;
    this._savedCursorPreview = this._engine.showCursorPreview;
    this._engine.showCursorPreview = false;
    this.mode = nextMode;
    this.active = true;
    this._emitState();
    this._engine.scheduleRender();
  }

  activateLasso() {
    this.activate(SELECTION_MODES.LASSO);
  }

  activateRect() {
    this.activate(SELECTION_MODES.RECT);
  }

  deactivate() {
    if (!this.active) return;
    this._interruptTrace('deactivate');
    this.active = false;
    this._engine.showCursorPreview = this._savedCursorPreview;
    this._emitState();
    this._engine.scheduleRender();
  }

  toggle(mode = SELECTION_MODES.LASSO) {
    const nextMode = mode === SELECTION_MODES.RECT ? SELECTION_MODES.RECT : SELECTION_MODES.LASSO;
    if (this.active && this.mode === nextMode) {
      this.deactivate();
    } else {
      this.activate(nextMode);
    }
  }

  isActive() {
    return this.active;
  }

  hasSelection() {
    return Boolean(this.maskCanvas && this.maskPixelCount > 0);
  }

  /**
   * Programmatically set a lasso polygon in exact canvas pixel coordinates.
   */
  setPolygon(points) {
    const normalized = Array.isArray(points)
      ? points.map((p) => (Array.isArray(p) ? { x: Number(p[0]), y: Number(p[1]) } : { x: Number(p.x), y: Number(p.y) }))
      : [];
    return this._commitPolygon(normalized);
  }

  /**
   * Programmatically set a rectangular marquee selection in exact canvas pixel coordinates.
   */
  setRect(rect) {
    return this._commitRect(rect);
  }

  clearSelection({ commitTransform = true } = {}) {
    if (
      commitTransform &&
      typeof this._engine.hasActiveTransform === 'function' &&
      this._engine.hasActiveTransform()
    ) {
      this._engine.commitTransform();
    }
    const hadAny = Boolean(this.maskCanvas || this.points.length > 0 || this._liveRect);
    this.points = [];
    this.selectionShape = null;
    this._rectStart = null;
    this._rectCurrent = null;
    this._rectConstrainSquare = false;
    this._liveRect = null;
    this.maskCanvas = null;
    this.maskPixelCount = 0;
    this.maskBounds = null;
    this._tintCanvas = null;
    if (hadAny) {
      this._emitState();
      this._engine.render();
    }
    return hadAny;
  }

  /**
   * Capture a deep immutable snapshot of the active selection (shape, polygon vertices,
   * canonical binary mask canvas, pixel count, and bounds) for Move/Transform cancel & Undo/Redo.
   */
  captureSelectionSnapshot() {
    if (!this.hasSelection()) return null;
    const maskCanvas = cloneMaskCanvas(this.maskCanvas, { createCanvas: this._createCanvas });
    const maskData = new Uint8ClampedArray(
      maskCanvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, maskCanvas.width, maskCanvas.height).data
    );
    return {
      selectionShape: this.selectionShape,
      points: this.points.map((p) => ({ x: p.x, y: p.y })),
      maskCanvas,
      maskData,
      width: maskCanvas.width,
      height: maskCanvas.height,
      maskPixelCount: this.maskPixelCount,
      maskBounds: this.maskBounds ? { ...this.maskBounds } : null,
    };
  }

  /**
   * Restore a selection snapshot (or clear when `snapshot === null`) without triggering
   * external transform commits.
   */
  restoreSelectionSnapshot(snapshot) {
    if (!snapshot || !snapshot.maskCanvas || snapshot.maskPixelCount <= 0) {
      return this.clearSelection({ commitTransform: false });
    }
    this._rectStart = null;
    this._rectCurrent = null;
    this._rectConstrainSquare = false;
    this._liveRect = null;
    this.selectionShape = snapshot.selectionShape || 'imported';
    this.points = Array.isArray(snapshot.points)
      ? snapshot.points.map((p) => ({ x: p.x, y: p.y }))
      : [];
    this.maskCanvas = cloneMaskCanvas(snapshot.maskCanvas, { createCanvas: this._createCanvas });
    this.maskPixelCount = snapshot.maskPixelCount;
    this.maskBounds = snapshot.maskBounds ? { ...snapshot.maskBounds } : null;
    this._rebuildTintCanvas();
    this._emitState();
    this._engine.scheduleRender();
    return true;
  }

  /**
   * Move and/or scale the active selection mask and contour in exact lockstep with
   * `sourceBounds -> dstRect` from an immutable `baseSnapshot` captured at transform start.
   */
  applyTransformedSelection(baseSnapshot, sourceBounds, dstRect) {
    if (!baseSnapshot || !baseSnapshot.maskData || !sourceBounds || !dstRect) {
      return false;
    }
    const w = this._layerStore.width;
    const h = this._layerStore.height;
    const transformed = transformBinaryMaskData({
      origMaskData: baseSnapshot.maskData,
      origBounds: baseSnapshot.maskBounds,
      width: w,
      height: h,
      sourceBounds,
      dstRect,
    });

    this._rectStart = null;
    this._rectCurrent = null;
    this._rectConstrainSquare = false;
    this._liveRect = null;

    if (transformed.pixelCount <= 0 || !transformed.bounds) {
      this.points = [];
      this.selectionShape = null;
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
      this._emitState();
      this._engine.scheduleRender();
      return false;
    }

    const canvas = this._createCanvas(w, h);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const img =
      typeof ImageData !== 'undefined'
        ? new ImageData(transformed.data, w, h)
        : { data: transformed.data, width: w, height: h };
    ctx.putImageData(img, 0, 0);

    this.selectionShape = baseSnapshot.selectionShape || 'imported';
    if (this.selectionShape === SELECTION_MODES.RECT) {
      this.points = this._rectBoundsToPoints(transformed.bounds);
    } else if (Array.isArray(baseSnapshot.points) && baseSnapshot.points.length >= 3) {
      this.points = transformPolygonPoints(baseSnapshot.points, sourceBounds, dstRect);
    } else {
      this.points = [];
    }

    this.maskCanvas = canvas;
    this.maskPixelCount = transformed.pixelCount;
    this.maskBounds = transformed.bounds;
    this._rebuildTintCanvas();
    this._emitState();
    this._engine.scheduleRender();
    return true;
  }

  getRegionMaskCanvas() {
    if (!this.hasSelection()) return null;
    return this.maskCanvas;
  }

  /**
   * Export active lasso selection as canonical raw Base64 8-bit RGBA PNG (for #13 API & #14 save).
   */
  exportRegionMaskPngBase64() {
    if (!this.hasSelection()) return null;
    return exportRegionMaskPngBase64(
      this.maskCanvas,
      this._layerStore.width,
      this._layerStore.height
    );
  }

  /**
   * Restore a lasso selection mask from a saved raw Base64 PNG (for #14 project reload).
   */
  async importRegionMaskFromPngBase64(pngBase64) {
    if (!pngBase64) {
      this.clearSelection();
      return { ok: true, pixelCount: 0, bounds: null };
    }
    const img = await this._decodePng(pngBase64);
    const w = Number(img.naturalWidth || img.width);
    const h = Number(img.naturalHeight || img.height);
    if (w !== this._layerStore.width || h !== this._layerStore.height) {
      throw new RangeError(
        `Region mask dimensions (${w}x${h}) do not match canvas (${this._layerStore.width}x${this._layerStore.height}).`
      );
    }

    const canvas = this._createCanvas(w, h);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    const { pixelCount, bounds } = canonicalizeBinaryMaskCanvas(canvas);

    this.points = [];
    if (pixelCount === 0) {
      this.selectionShape = null;
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
    } else {
      this.selectionShape = 'imported';
      this.maskCanvas = canvas;
      this.maskPixelCount = pixelCount;
      this.maskBounds = bounds;
      this._rebuildTintCanvas();
    }

    this._emitState();
    this._engine.render();
    return { ok: pixelCount > 0, pixelCount, bounds };
  }

  getState() {
    return {
      active: this.active,
      mode: this.mode,
      selectionShape: this.selectionShape,
      isTracing: this.isTracing,
      hasSelection: this.hasSelection(),
      pointCount: this.points.length,
      maskPixelCount: this.maskPixelCount,
      maskBounds: this.maskBounds ? { ...this.maskBounds } : null,
      points: this.points.map((p) => ({ x: p.x, y: p.y })),
    };
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emitState() {
    if (this._listeners.size === 0) return;
    const snap = this.getState();
    for (const listener of this._listeners) {
      listener(snap);
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.deactivate();

    const vp = this._engine.viewportElement;
    vp.removeEventListener('pointerdown', this._onPointerDown, true);
    vp.removeEventListener('pointermove', this._onPointerMove, true);
    vp.removeEventListener('pointerup', this._onPointerUp, true);
    vp.removeEventListener('pointercancel', this._onPointerCancel, true);

    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerup', this._onPointerUp, true);
      window.removeEventListener('pointercancel', this._onPointerCancel, true);
      window.removeEventListener('blur', this._onWindowBlur);
      window.removeEventListener('keydown', this._onKeyDown);
      window.removeEventListener('keyup', this._onKeyUp);
    }
    if (this._root && typeof this._root.removeEventListener === 'function') {
      this._root.removeEventListener('click', this._onToolRailClick, true);
    }
    if (this._unsubEngine) this._unsubEngine();
    if (this._unsubLayers) this._unsubLayers();
    this._engine.setOverlayRenderer(this._overlayId, null);
    this._listeners.clear();
  }
}

/**
 * Mount the Rectangular Marquee (`M`), Freehand Lasso (`L`), and Delete Selection buttons
 * into the `toolRail` extension slot.
 */
export function mountLassoToolButton({ app, lassoTool, root = document }) {
  const doc = (root && (root.ownerDocument || root)) || document;

  const wrap = doc.createElement('div');
  wrap.className = 'editor-lasso-rail-wrap';
  wrap.id = 'editor-lasso-rail-wrap';

  const svgNS = 'http://www.w3.org/2000/svg';

  const btnRect = doc.createElement('button');
  btnRect.id = 'tool-rect-select';
  btnRect.className = 'tool-btn';
  btnRect.type = 'button';
  btnRect.setAttribute('aria-pressed', 'false');
  setTooltipAttrs(btnRect, {
    title: 'Rectangular Marquee',
    desc: 'Drag a rectangular selection (hold Shift for a square) for Move/Transform, Paint Bucket fill, or partial AI finish',
    shortcut: 'M',
    placement: 'right',
  });

  const rectSvg = doc.createElementNS(svgNS, 'svg');
  rectSvg.setAttribute('viewBox', '0 0 24 24');
  rectSvg.setAttribute('width', '18');
  rectSvg.setAttribute('height', '18');
  rectSvg.setAttribute('aria-hidden', 'true');
  const rectEl = doc.createElementNS(svgNS, 'rect');
  rectEl.setAttribute('x', '4');
  rectEl.setAttribute('y', '5');
  rectEl.setAttribute('width', '16');
  rectEl.setAttribute('height', '14');
  rectEl.setAttribute('rx', '1.5');
  rectEl.setAttribute('fill', 'none');
  rectEl.setAttribute('stroke', 'currentColor');
  rectEl.setAttribute('stroke-width', '1.85');
  rectEl.setAttribute('stroke-linecap', 'round');
  rectEl.setAttribute('stroke-linejoin', 'round');
  rectEl.setAttribute('stroke-dasharray', '3 2.5');
  rectSvg.appendChild(rectEl);
  btnRect.appendChild(rectSvg);

  const btnLasso = doc.createElement('button');
  btnLasso.id = 'tool-lasso';
  btnLasso.className = 'tool-btn';
  btnLasso.type = 'button';
  btnLasso.setAttribute('aria-pressed', 'false');
  setTooltipAttrs(btnLasso, {
    title: 'Lasso Selection',
    desc: 'Trace a freehand region for Move/Transform, Paint Bucket fill, or partial AI finish',
    shortcut: 'L',
    placement: 'right',
  });

  const svg = doc.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '18');
  svg.setAttribute('height', '18');
  svg.setAttribute('aria-hidden', 'true');
  const path = doc.createElementNS(svgNS, 'path');
  path.setAttribute('fill', 'none');
  path.setAttribute('stroke', 'currentColor');
  path.setAttribute('stroke-width', '1.85');
  path.setAttribute('stroke-linecap', 'round');
  path.setAttribute('stroke-linejoin', 'round');
  path.setAttribute('stroke-dasharray', '3 2');
  path.setAttribute(
    'd',
    'M12 4C6.8 4 3 7.1 3 11c0 2.7 1.9 5 4.8 6.1C7.3 18.8 6.6 20 8.5 20.5c1.8.4 3.2-.7 3.2-2.2 0-.4-.1-.8-.3-1.1.2 0 .4 0 .6 0 5.2 0 9-3.1 9-6.2C21 7.1 17.2 4 12 4z'
  );
  svg.appendChild(path);
  btnLasso.appendChild(svg);

  const btnDelete = doc.createElement('button');
  btnDelete.id = 'btn-lasso-delete';
  btnDelete.className = 'btn btn-icon btn-xs btn-subtle editor-lasso-clear-btn';
  btnDelete.type = 'button';
  btnDelete.disabled = true;
  setTooltipAttrs(btnDelete, {
    title: 'Delete Selection',
    desc: 'Erase pixels inside the active selection to transparent',
    disabledDesc: 'No active selection to delete',
    shortcut: 'Del / ⌫',
    placement: 'right',
  });

  const delSvg = doc.createElementNS(svgNS, 'svg');
  delSvg.setAttribute('viewBox', '0 0 24 24');
  delSvg.setAttribute('width', '14');
  delSvg.setAttribute('height', '14');
  delSvg.setAttribute('fill', 'none');
  delSvg.setAttribute('stroke', 'currentColor');
  delSvg.setAttribute('stroke-width', '1.9');
  delSvg.setAttribute('stroke-linecap', 'round');
  delSvg.setAttribute('stroke-linejoin', 'round');
  delSvg.setAttribute('aria-hidden', 'true');
  for (const d of [
    'M3 6h18',
    'M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6',
    'M10 11v6',
    'M14 11v6',
    'M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2',
  ]) {
    const p = doc.createElementNS(svgNS, 'path');
    p.setAttribute('d', d);
    delSvg.appendChild(p);
  }
  btnDelete.appendChild(delSvg);

  wrap.appendChild(btnRect);
  wrap.appendChild(btnLasso);
  wrap.appendChild(btnDelete);

  btnRect.addEventListener('click', () => {
    lassoTool.toggle(SELECTION_MODES.RECT);
  });

  btnLasso.addEventListener('click', () => {
    lassoTool.toggle(SELECTION_MODES.LASSO);
  });

  btnDelete.addEventListener('click', () => {
    const targetEngine = (app && app.engine) || lassoTool._engine;
    if (targetEngine && typeof targetEngine.deleteSelectionPixels === 'function') {
      targetEngine.deleteSelectionPixels(lassoTool.getRegionMaskCanvas());
    }
  });

  function syncRailHighlight(st) {
    const isRectActive = Boolean(st.active && st.mode === SELECTION_MODES.RECT);
    const isLassoActive = Boolean(st.active && st.mode === SELECTION_MODES.LASSO);

    btnRect.classList.toggle('is-active', isRectActive);
    btnRect.setAttribute('aria-pressed', String(isRectActive));
    btnLasso.classList.toggle('is-active', isLassoActive);
    btnLasso.setAttribute('aria-pressed', String(isLassoActive));
    btnDelete.disabled = !st.hasSelection;

    if (root && typeof root.querySelectorAll === 'function') {
      const coreButtons = root.querySelectorAll('.tool-btn[data-tool]');
      if (st.active) {
        for (const b of coreButtons) b.classList.remove('is-active');
      } else {
        const curTool = app && app.engine ? app.engine.tool : null;
        for (const b of coreButtons) {
          b.classList.toggle('is-active', b.dataset.tool === curTool);
        }
      }
    }
  }

  const unsub = lassoTool.subscribe(syncRailHighlight);
  const unsubEngineState =
    app && app.engine && typeof app.engine.on === 'function'
      ? app.engine.on('state', () => {
          if (lassoTool.isActive()) {
            syncRailHighlight(lassoTool.getState());
          }
        })
      : null;
  syncRailHighlight(lassoTool.getState());

  let unmount = null;
  if (app && typeof app.registerPanel === 'function' && app.slots && app.slots.toolRail) {
    unmount = app.registerPanel('toolRail', wrap);
  }

  return {
    element: wrap,
    btnRect,
    btnLasso,
    btnDelete,
    destroy() {
      unsub();
      if (unsubEngineState) unsubEngineState();
      if (unmount) unmount();
    },
  };
}
