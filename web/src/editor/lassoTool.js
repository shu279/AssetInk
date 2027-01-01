/**
 * Lasso Region Selection Tool for AssetInk (Issue #13).
 *
 * Design guarantees:
 * - Works via PointerEvent (Apple Pencil over Sidecar, Mac mouse, trackpad) + getCoalescedEvents().
 * - Captures pointer events on `engine.viewportElement` in capture phase while active so brush/eraser
 *   strokes never fire accidentally, while preserving Space+drag and middle-button pan & wheel zoom.
 * - Converts all coordinates via `engine.screenToCanvas(clientX, clientY)` so tracing while zoomed
 *   and panned maps to exact canvas pixel coordinates invariant under zoom, pan, resize, and DPR.
 * - Rasterizes the closed polygon onto an exact `(width, height)` canonical binary RGBA PNG mask:
 *   inside = (255, 255, 255, 255), outside = (0, 0, 0, 0), strictly separate from `materials[]`.
 * - Exposes `getRegionMaskCanvas()`, `exportRegionMaskPngBase64()`, and
 *   `importRegionMaskFromPngBase64()` for #13 finish generation and #14/#15 save/load/export.
 */

import { decodePngBase64 } from '../canvas/layerStore.js';
import { exportRegionMaskPngBase64 } from '../canvas/semanticMask.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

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
    this.isTracing = false;
    this._activePointerId = null;
    this._toolWhenActivated = engine.tool;
    this._savedCursorPreview = engine.showCursorPreview;

    this.points = [];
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
      const hasLive = this.isTracing && this.points.length >= 2;
      if (!hasMask && !hasLive) return;

      const invZoom = 1 / Math.max(0.2, viewport.zoom || 1);
      const lineW = Math.max(1, 1.5 * invZoom);
      const dashLen = Math.max(2, 5 * invZoom);

      ctx.save();

      // Subtle translucent tint over selected binary mask pixels
      if (hasMask && !this.isTracing && this._tintCanvas) {
        ctx.drawImage(this._tintCanvas, 0, 0);
      }

      // Draw crisp double-contrast dashed outline in exact canvas pixel space
      if (this.points.length >= 2) {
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
        // Imported mask without polygon vertices: draw crisp bounds frame
        const b = this.maskBounds;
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
    if (this._destroyed || isTextInputFocused(this._doc)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (key === 'l') {
      this.activate();
    } else if (key === 'b' || key === 'e' || key === 'h') {
      if (this.active) this.deactivate();
    } else if (key === 'escape') {
      if (this.isTracing) {
        this._interruptTrace('escape');
      } else if (this.hasSelection()) {
        this.clearSelection();
      } else if (this.active) {
        this.deactivate();
      }
    }
  }

  _shouldInterceptPointer(e) {
    if (!this.active || this._destroyed) return false;
    if (e.target !== this._engine.displayCanvas && !this.isTracing) return false;
    // Allow Space+drag and middle-mouse pan even while Lasso tool is active!
    if (!this.isTracing && (this._engine.getState().spacePan || e.button === 1)) {
      return false;
    }
    return true;
  }

  _handlePointerDown(e) {
    if (!this._shouldInterceptPointer(e)) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;

    e.preventDefault();
    e.stopPropagation();

    // Re-check DPR for Sidecar display transitions before converting coordinates.
    this._engine.syncViewportSize('lasso-pointerdown-dpr-check');

    const pt = this._engine.screenToCanvas(e.clientX, e.clientY);
    this.isTracing = true;
    this._activePointerId = e.pointerId;
    this.points = [{ x: pt.x, y: pt.y }];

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

    const pt = this._engine.screenToCanvas(e.clientX, e.clientY);
    const prev = this.points[this.points.length - 1];
    if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) >= 0.25) {
      this.points.push({ x: pt.x, y: pt.y });
    }

    const pid = this._activePointerId;
    this.isTracing = false;
    this._activePointerId = null;
    this._releaseCaptureSafe(pid);

    this._commitPolygon(this.points);
  }

  _handlePointerCancel(e) {
    if (!this.isTracing || e.pointerId !== this._activePointerId) return;
    e.stopPropagation();
    this._interruptTrace('pointercancel');
  }

  _interruptTrace(_reason) {
    if (!this.isTracing) return;
    const pid = this._activePointerId;
    this.isTracing = false;
    this._activePointerId = null;
    this._releaseCaptureSafe(pid);
    if (this.points.length >= 3) {
      this._commitPolygon(this.points);
    } else {
      this.points = [];
      this._emitState();
      this._engine.scheduleRender();
    }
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

  _commitPolygon(points) {
    const { canvas, pixelCount, bounds } = rasterizePolygonToBinaryMask(
      points,
      this._layerStore.width,
      this._layerStore.height,
      { createCanvas: this._createCanvas }
    );

    if (pixelCount === 0) {
      this.points = [];
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
    } else {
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

  activate() {
    if (this._destroyed || this.active) return;
    this._engine.interruptActiveStroke('lasso-activate');
    this._toolWhenActivated = this._engine.tool;
    this._savedCursorPreview = this._engine.showCursorPreview;
    this._engine.showCursorPreview = false;
    this.active = true;
    this._emitState();
    this._engine.scheduleRender();
  }

  deactivate() {
    if (!this.active) return;
    this._interruptTrace('deactivate');
    this.active = false;
    this._engine.showCursorPreview = this._savedCursorPreview;
    this._emitState();
    this._engine.scheduleRender();
  }

  toggle() {
    if (this.active) this.deactivate();
    else this.activate();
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

  clearSelection() {
    const hadAny = Boolean(this.maskCanvas || this.points.length > 0);
    this.points = [];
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
      this.maskCanvas = null;
      this.maskPixelCount = 0;
      this.maskBounds = null;
      this._tintCanvas = null;
    } else {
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
 * Mount the Lasso tool button and Clear Selection button into the `toolRail` extension slot.
 */
export function mountLassoToolButton({ app, lassoTool, root = document }) {
  const doc = (root && (root.ownerDocument || root)) || document;

  const wrap = doc.createElement('div');
  wrap.className = 'editor-lasso-rail-wrap';
  wrap.id = 'editor-lasso-rail-wrap';

  const btnLasso = doc.createElement('button');
  btnLasso.id = 'tool-lasso';
  btnLasso.className = 'tool-btn';
  btnLasso.type = 'button';
  btnLasso.setAttribute('aria-pressed', 'false');
  setTooltipAttrs(btnLasso, {
    title: 'Lasso Selection',
    desc: 'Trace a region to target partial finish generation',
    shortcut: 'L',
    placement: 'right',
  });

  const svgNS = 'http://www.w3.org/2000/svg';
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

  const btnClear = doc.createElement('button');
  btnClear.id = 'btn-lasso-clear';
  btnClear.className = 'btn btn-icon btn-xs btn-subtle editor-lasso-clear-btn';
  btnClear.type = 'button';
  btnClear.disabled = true;
  setTooltipAttrs(btnClear, {
    title: 'Clear Selection',
    desc: 'Clear the current lasso selection mask',
    disabledDesc: 'No active selection to clear',
    shortcut: 'Esc',
    placement: 'right',
  });

  const clearSvg = doc.createElementNS(svgNS, 'svg');
  clearSvg.setAttribute('viewBox', '0 0 24 24');
  clearSvg.setAttribute('width', '14');
  clearSvg.setAttribute('height', '14');
  clearSvg.setAttribute('fill', 'none');
  clearSvg.setAttribute('stroke', 'currentColor');
  clearSvg.setAttribute('stroke-width', '2');
  clearSvg.setAttribute('stroke-linecap', 'round');
  clearSvg.setAttribute('aria-hidden', 'true');
  const clearP1 = doc.createElementNS(svgNS, 'path');
  clearP1.setAttribute('d', 'M18 6L6 18');
  const clearP2 = doc.createElementNS(svgNS, 'path');
  clearP2.setAttribute('d', 'M6 6l12 12');
  clearSvg.appendChild(clearP1);
  clearSvg.appendChild(clearP2);
  btnClear.appendChild(clearSvg);

  wrap.appendChild(btnLasso);
  wrap.appendChild(btnClear);

  btnLasso.addEventListener('click', () => {
    lassoTool.toggle();
  });

  btnClear.addEventListener('click', () => {
    lassoTool.clearSelection();
  });

  function syncRailHighlight(st) {
    btnLasso.classList.toggle('is-active', st.active);
    btnLasso.setAttribute('aria-pressed', String(st.active));
    btnClear.disabled = !st.hasSelection;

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
    btnLasso,
    btnClear,
    destroy() {
      unsub();
      if (unsubEngineState) unsubEngineState();
      if (unmount) unmount();
    },
  };
}
