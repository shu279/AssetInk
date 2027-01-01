/**
 * Multi-zoom, pan, DPR, and active-selection coordinate accuracy stress test suite for CanvasEngine:
 * - Issue #196: TOOLS.SHAPE (Rect, Ellipse, Polygon across 'fill', 'fill_stroke', 'stroke')
 * - Issue #197: TOOLS.BLUR (unified committed+drawing, active selection clip, zero color/semanticMask mutation, Undo bit-for-bit)
 * - Issue #199: TOOLS.LIQUIFY (unified committed+drawing+semanticMask, active selection clip, editRevision, Undo bit-for-bit)
 *
 * Stresses across:
 * - Zoom levels: 0.5x, 1.0x, 2.0x, 3.5x
 * - Non-zero pan offsets: { panX: -40, panY: 28 }, { panX: 65, panY: -33 }
 * - DPR: 1 and 2
 * - Active selection clipping: 0 bytes mutated outside selection mask
 * - Shape drag/tap preview geometry matching committed rasterized pixel bounds within <= 1 px
 * - 1-step Undo restoring canvases bit-for-bit
 *
 * Run with: node --test tests/web/test_tools_196_197_zoom_selection_stress.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import { canvasRectToScreenRect } from '../../web/src/canvas/coordinates.js';

// =============================================================================
// Pixel-Backed Software 2D Canvas + Headless DOM Test Harness
// =============================================================================

class SoftImageData {
  constructor(dataOrW, wOrH, maybeH) {
    if (dataOrW instanceof Uint8ClampedArray) {
      this.data = dataOrW;
      this.width = wOrH;
      this.height = maybeH;
    } else {
      this.width = dataOrW;
      this.height = wOrH;
      this.data = new Uint8ClampedArray(dataOrW * wOrH * 4);
    }
  }
}

function parseColor(str) {
  if (typeof str !== 'string') return { r: 0, g: 0, b: 0, a: 1 };
  const s = str.trim();
  const rgba = s.match(/^rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([\d.]+)\s*\)$/i);
  if (rgba) {
    return {
      r: Number(rgba[1]),
      g: Number(rgba[2]),
      b: Number(rgba[3]),
      a: Number(rgba[4]),
    };
  }
  const rgb = parseHexColor(s);
  return { r: rgb.r, g: rgb.g, b: rgb.b, a: 1 };
}

function compositePixel(dst, p, sr, sg, sb, sa, op) {
  const dr = dst[p];
  const dg = dst[p + 1];
  const db = dst[p + 2];
  const da = dst[p + 3] / 255;

  if (op === 'destination-out') {
    const outA = da * (1 - sa);
    dst[p + 3] = Math.round(outA * 255);
    if (dst[p + 3] === 0) {
      dst[p] = 0;
      dst[p + 1] = 0;
      dst[p + 2] = 0;
    }
    return;
  }

  if (op === 'destination-in') {
    const outA = da * sa;
    dst[p + 3] = Math.round(outA * 255);
    if (dst[p + 3] === 0) {
      dst[p] = 0;
      dst[p + 1] = 0;
      dst[p + 2] = 0;
    }
    return;
  }

  if (sa <= 0) return;
  if (sa >= 0.9999) {
    dst[p] = sr;
    dst[p + 1] = sg;
    dst[p + 2] = sb;
    dst[p + 3] = 255;
    return;
  }
  const outA = sa + da * (1 - sa);
  if (outA <= 0) {
    dst[p] = 0;
    dst[p + 1] = 0;
    dst[p + 2] = 0;
    dst[p + 3] = 0;
    return;
  }
  const inv = 1 / outA;
  const dw = da * (1 - sa);
  dst[p] = Math.round((sr * sa + dr * dw) * inv);
  dst[p + 1] = Math.round((sg * sa + dg * dw) * inv);
  dst[p + 2] = Math.round((sb * sa + db * dw) * inv);
  dst[p + 3] = Math.round(outA * 255);
}

class Soft2DContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this.shadowColor = 'transparent';
    this.shadowBlur = 0;
    this.shadowOffsetY = 0;
    this._stack = [];
    this._path = [];
    this.calls = {
      fillRect: [],
      strokeRect: [],
      arc: [],
      arcStroke: [],
      ellipse: [],
      drawImage: [],
    };
    this._lastArc = null;
  }

  resetCallLog() {
    this.calls.fillRect.length = 0;
    this.calls.strokeRect.length = 0;
    this.calls.arc.length = 0;
    this.calls.arcStroke.length = 0;
    this.calls.ellipse.length = 0;
    this.calls.drawImage.length = 0;
  }

  _ensureBuffer() {
    const expected = Math.max(1, this.canvas.width) * Math.max(1, this.canvas.height) * 4;
    if (!this.canvas._pixels || this.canvas._pixels.length !== expected) {
      this.canvas._pixels = new Uint8ClampedArray(expected);
    }
    return this.canvas._pixels;
  }

  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
    });
  }

  restore() {
    const st = this._stack.pop();
    if (!st) return;
    this.fillStyle = st.fillStyle;
    this.strokeStyle = st.strokeStyle;
    this.lineWidth = st.lineWidth;
    this.globalAlpha = st.globalAlpha;
    this.globalCompositeOperation = st.globalCompositeOperation;
  }

  setTransform() {}
  resetTransform() {}
  scale() {}
  translate() {}
  rotate() {}
  clip() {}
  setLineDash() {}
  rect() {}
  beginPath() {
    this._path = [];
    this._lastArc = null;
  }
  moveTo(x, y) {
    this._path.push({ x, y });
  }
  lineTo(x, y) {
    this._path.push({ x, y });
  }
  closePath() {}
  fill() {}
  stroke() {
    if (this._lastArc) {
      this.calls.arcStroke.push({
        ...this._lastArc,
        strokeStyle: this.strokeStyle,
        lineWidth: this.lineWidth,
        globalAlpha: this.globalAlpha,
      });
    }
  }

  arc(x, y, radius, startAngle, endAngle) {
    const rec = {
      x,
      y,
      radius,
      startAngle,
      endAngle,
      strokeStyle: this.strokeStyle,
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
    };
    this._lastArc = rec;
    this.calls.arc.push(rec);
  }

  ellipse(x, y, rx, ry, rotation, startAngle, endAngle) {
    this.calls.ellipse.push({
      x,
      y,
      rx,
      ry,
      rotation,
      startAngle,
      endAngle,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
    });
  }

  createPattern() {
    return {};
  }

  clearRect(x, y, w, h) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const p = row + px * 4;
        buf[p] = 0;
        buf[p + 1] = 0;
        buf[p + 2] = 0;
        buf[p + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    this.calls.fillRect.push({
      x,
      y,
      width: w,
      height: h,
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
    });
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
      }
    }
  }

  strokeRect(x, y, w, h) {
    this.calls.strokeRect.push({
      x,
      y,
      width: w,
      height: h,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
    });
  }

  getImageData(x, y, w, h) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const rx = Math.floor(x);
    const ry = Math.floor(y);
    const rw = Math.max(1, Math.floor(w));
    const rh = Math.max(1, Math.floor(h));
    const out = new SoftImageData(rw, rh);
    for (let row = 0; row < rh; row += 1) {
      const sy = ry + row;
      if (sy < 0 || sy >= ch) continue;
      for (let col = 0; col < rw; col += 1) {
        const sx = rx + col;
        if (sx < 0 || sx >= cw) continue;
        const sp = (sy * cw + sx) * 4;
        const dp = (row * rw + col) * 4;
        out.data[dp] = buf[sp];
        out.data[dp + 1] = buf[sp + 1];
        out.data[dp + 2] = buf[sp + 2];
        out.data[dp + 3] = buf[sp + 3];
      }
    }
    return out;
  }

  putImageData(imageData, dx = 0, dy = 0) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = imageData.width;
    const sh = imageData.height;
    const ox = Math.floor(dx);
    const oy = Math.floor(dy);
    for (let row = 0; row < sh; row += 1) {
      const ty = oy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const tx = ox + col;
        if (tx < 0 || tx >= cw) continue;
        const sp = (row * sw + col) * 4;
        const dp = (ty * cw + tx) * 4;
        buf[dp] = imageData.data[sp];
        buf[dp + 1] = imageData.data[sp + 1];
        buf[dp + 2] = imageData.data[sp + 2];
        buf[dp + 3] = imageData.data[sp + 3];
      }
    }
  }

  drawImage(source, dx = 0, dy = 0, dw = null, dh = null) {
    this.calls.drawImage.push({ source, dx, dy, dw, dh });
    if (!source || !source._pixels) return;
    const sw = source.width;
    const sh = source.height;
    const tw = dw !== null ? Math.round(dw) : sw;
    const th = dh !== null ? Math.round(dh) : sh;
    if (tw <= 0 || th <= 0) return;

    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ox = Math.round(dx);
    const oy = Math.round(dy);

    for (let row = 0; row < th; row += 1) {
      const ty = oy + row;
      if (ty < 0 || ty >= ch) continue;
      const sy = Math.min(sh - 1, Math.floor((row * sh) / th));
      for (let col = 0; col < tw; col += 1) {
        const tx = ox + col;
        if (tx < 0 || tx >= cw) continue;
        const sx = Math.min(sw - 1, Math.floor((col * sw) / tw));
        const sp = (sy * sw + sx) * 4;
        const sa = (source._pixels[sp + 3] / 255) * this.globalAlpha;
        compositePixel(
          buf,
          (ty * cw + tx) * 4,
          source._pixels[sp],
          source._pixels[sp + 1],
          source._pixels[sp + 2],
          sa,
          this.globalCompositeOperation
        );
      }
    }
  }
}

class MockEventTarget {
  constructor() {
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }
  dispatchEvent(event) {
    const set = this._listeners.get(event.type);
    if (!set) return;
    for (const fn of [...set]) {
      fn(event);
    }
  }
}

class SoftCanvas extends MockEventTarget {
  constructor(width = 64, height = 64) {
    super();
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new Soft2DContext(this);
    this._capturedPointers = new Set();
    this._rect = { left: 25, top: 35, width: 800, height: 600 };
  }
  get width() {
    return this._width;
  }
  set width(v) {
    const next = Math.max(0, Math.floor(v));
    if (next !== this._width) {
      this._width = next;
      this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
    }
  }
  get height() {
    return this._height;
  }
  set height(v) {
    const next = Math.max(0, Math.floor(v));
    if (next !== this._height) {
      this._height = next;
      this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
    }
  }
  getContext() {
    return this._ctx;
  }
  getBoundingClientRect() {
    return { ...this._rect };
  }
  setPointerCapture(pid) {
    this._capturedPointers.add(pid);
  }
  releasePointerCapture(pid) {
    this._capturedPointers.delete(pid);
  }
  hasPointerCapture(pid) {
    return this._capturedPointers.has(pid);
  }
}

function createHarness({
  width = 96,
  height = 96,
  viewportWidth = 800,
  viewportHeight = 600,
  dpr = 1,
} = {}) {
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const prevRaf = globalThis.requestAnimationFrame;

  const mockWindow = new MockEventTarget();
  mockWindow.devicePixelRatio = dpr;

  const mockDocument = new MockEventTarget();
  mockDocument.hidden = false;
  mockDocument.activeElement = null;
  mockDocument.createElement = (tag) => {
    if (tag === 'canvas') return new SoftCanvas(width, height);
    return new MockEventTarget();
  };

  globalThis.document = mockDocument;
  globalThis.window = mockWindow;
  globalThis.ImageData = SoftImageData;
  globalThis.requestAnimationFrame = (fn) => {
    fn();
    return 1;
  };

  const displayCanvas = new SoftCanvas(viewportWidth, viewportHeight);
  displayCanvas._rect = { left: 25, top: 35, width: viewportWidth, height: viewportHeight };
  const viewportElement = {
    clientWidth: viewportWidth,
    clientHeight: viewportHeight,
    getBoundingClientRect: () => ({
      left: 25,
      top: 35,
      width: viewportWidth,
      height: viewportHeight,
    }),
  };

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width,
    height,
    dprProvider: () => mockWindow.devicePixelRatio,
  });

  function setDpr(newDpr) {
    mockWindow.devicePixelRatio = newDpr;
    engine.syncViewportSize('dpr-change', { dpr: newDpr });
  }

  function setViewportTransform(zoom, panX, panY) {
    engine.setZoom(zoom);
    engine.panBy(panX - engine.viewport.panX, panY - engine.viewport.panY);
  }

  function makePointerEvent(type, canvasX, canvasY, opts = {}) {
    const screen = engine.canvasToScreen(canvasX, canvasY);
    return {
      type,
      clientX: screen.clientX,
      clientY: screen.clientY,
      pointerId: opts.pointerId ?? 1,
      pointerType: opts.pointerType ?? 'pen',
      isPrimary: opts.isPrimary !== undefined ? opts.isPrimary : true,
      button: opts.button !== undefined ? opts.button : 0,
      buttons: opts.buttons !== undefined ? opts.buttons : type === 'pointerup' ? 0 : 1,
      pressure: opts.pressure !== undefined ? opts.pressure : 0.5,
      shiftKey: Boolean(opts.shiftKey),
      timeStamp: opts.timeStamp ?? Date.now(),
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
  }

  function pointerDown(cx, cy, opts = {}) {
    const ev = makePointerEvent('pointerdown', cx, cy, opts);
    displayCanvas.dispatchEvent(ev);
    return ev;
  }

  function pointerMove(cx, cy, opts = {}) {
    const ev = makePointerEvent('pointermove', cx, cy, opts);
    displayCanvas.dispatchEvent(ev);
    return ev;
  }

  function pointerUp(cx, cy, opts = {}) {
    const ev = makePointerEvent('pointerup', cx, cy, opts);
    displayCanvas.dispatchEvent(ev);
    return ev;
  }

  function createSelectionMask(predicate) {
    const c = new SoftCanvas(width, height);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        if (predicate(x, y)) {
          const p = (y * width + x) * 4;
          c._pixels[p] = 255;
          c._pixels[p + 1] = 255;
          c._pixels[p + 2] = 255;
          c._pixels[p + 3] = 255;
        }
      }
    }
    return c;
  }

  function cleanup() {
    engine.destroy();
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
    globalThis.ImageData = prevImageData;
    globalThis.requestAnimationFrame = prevRaf;
  }

  return {
    engine,
    displayCanvas,
    displayCtx: displayCanvas.getContext('2d'),
    mockWindow,
    setDpr,
    setViewportTransform,
    pointerDown,
    pointerMove,
    pointerUp,
    createSelectionMask,
    cleanup,
  };
}

function fillRectRgba(canvas, x0, y0, x1, y1, r, g, b, a = 255) {
  const ctx = canvas.getContext('2d');
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const p = (y * canvas.width + x) * 4;
      img.data[p] = r;
      img.data[p + 1] = g;
      img.data[p + 2] = b;
      img.data[p + 3] = a;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function fillRectMask(semanticMask, x0, y0, x1, y1, maskIndex) {
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      semanticMask.set(x, y, maskIndex);
    }
  }
}

/**
 * Scan drawingImageData for all pixels that changed compared to a baseline snapshot.
 * Returns min/max bounding box of changed pixels, or null if no pixels changed.
 */
function getChangedPixelBounds(currentData, baselineData, width, height) {
  let minX = width;
  let maxX = -1;
  let minY = height;
  let maxY = -1;
  let changedCount = 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = (y * width + x) * 4;
      let diff = false;
      for (let c = 0; c < 4; c += 1) {
        if (currentData[p + c] !== baselineData[p + c]) {
          diff = true;
          break;
        }
      }
      if (diff) {
        changedCount += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (changedCount === 0) return null;
  return {
    x: minX,
    y: minY,
    width: maxX - minX + 1,
    height: maxY - minY + 1,
    changedCount,
  };
}

// Stressed viewport test configurations
const STRESS_CONFIGS = [
  { zoom: 0.5, panX: -40, panY: 28, dpr: 1 },
  { zoom: 1.0, panX: 65, panY: -33, dpr: 1 },
  { zoom: 2.0, panX: -40, panY: 28, dpr: 2 },
  { zoom: 3.5, panX: 65, panY: -33, dpr: 2 },
];

// =============================================================================
// TEST SUITE: Shape Tool (#196) Preview vs Rasterized Pixel Bounds Stress Test
// =============================================================================

test('Shape Tool (#196) coordinate stress: Rect, Ellipse, Polygon drag/tap preview geometry matches committed rasterized pixel bounds <= 1 px across 3 paint modes under multi-zoom, pan, and DPR', () => {
  const h = createHarness({ width: 128, height: 128 });
  try {
    const { engine, setDpr, setViewportTransform, pointerDown, pointerMove, pointerUp } = h;
    const layer = engine.layerStore.getActiveLayer();

    for (const cfg of STRESS_CONFIGS) {
      setDpr(cfg.dpr);
      setViewportTransform(cfg.zoom, cfg.panX, cfg.panY);
      assert.equal(engine.viewport.zoom, cfg.zoom);
      assert.equal(engine.viewport.panX, cfg.panX);
      assert.equal(engine.viewport.panY, cfg.panY);
      assert.equal(engine.viewport.dpr, cfg.dpr);

      // Verify Rect, Ellipse, Polygon across all 3 paint modes
      const paintModes = ['fill', 'fill_stroke', 'stroke'];
      for (const paintMode of paintModes) {
        const strokeWidth = 4;
        const halfStroke = strokeWidth / 2;

        // 1. RECTANGLE
        {
          engine.setTool(TOOLS.SHAPE);
          engine.setShapeType('rect');
          engine.setShapePaintMode(paintMode);
          engine.setShapeStrokeWidth(strokeWidth);
          engine.setBrushColor('#3b82f6');
          engine.setBrushOpacity(1.0);

          const snapBefore = new Uint8ClampedArray(
            engine.layerStore.getLayerDrawingImageData(layer.id).data
          );

          // Drag from (20, 24) to (68, 56)
          const pStart = { x: 20, y: 24 };
          const pEnd = { x: 68, y: 56 };

          pointerDown(pStart.x, pStart.y, { pointerId: 101 });
          pointerMove(pEnd.x, pEnd.y, { pointerId: 101 });

          assert.equal(engine.hasActiveShapeDraft(), true);
          const previewGeom = engine.getShapePreviewGeometry();
          assert.ok(previewGeom, 'Active shape draft must return preview geometry');
          assert.equal(previewGeom.shapeType, 'rect');
          assert.ok(previewGeom.bounds, 'Preview geometry must include bounds');

          // Expected nominal bounds from drag: [20..68, 24..56] -> width 48, height 32
          const expGeomX = 20;
          const expGeomY = 24;
          const expGeomW = 48;
          const expGeomH = 32;

          assert.ok(Math.abs(previewGeom.bounds.x - expGeomX) <= 1, 'Preview bounds X within 1px');
          assert.ok(Math.abs(previewGeom.bounds.y - expGeomY) <= 1, 'Preview bounds Y within 1px');
          assert.ok(Math.abs(previewGeom.bounds.width - expGeomW) <= 1, 'Preview bounds W within 1px');
          assert.ok(Math.abs(previewGeom.bounds.height - expGeomH) <= 1, 'Preview bounds H within 1px');

          // Commit rect
          pointerUp(pEnd.x, pEnd.y, { pointerId: 101 });
          assert.equal(engine.hasActiveShapeDraft(), false);

          const currentDraw = engine.layerStore.getLayerDrawingImageData(layer.id).data;
          const rasterBounds = getChangedPixelBounds(currentDraw, snapBefore, 128, 128);
          assert.ok(rasterBounds, `Expected committed rasterized pixels for Rect ${paintMode}`);

          // In 'fill' mode: raster bounds match geometric bounds.
          // In 'stroke' or 'fill_stroke' mode: stroke expands by up to strokeWidth/2.
          const expRasterMinX = paintMode === 'fill' ? expGeomX : Math.floor(expGeomX - halfStroke);
          const expRasterMaxX = paintMode === 'fill' ? expGeomX + expGeomW - 1 : Math.ceil(expGeomX + expGeomW + halfStroke - 1);
          const expRasterMinY = paintMode === 'fill' ? expGeomY : Math.floor(expGeomY - halfStroke);
          const expRasterMaxY = paintMode === 'fill' ? expGeomY + expGeomH - 1 : Math.ceil(expGeomY + expGeomH + halfStroke - 1);

          const actRasterMinX = rasterBounds.x;
          const actRasterMaxX = rasterBounds.x + rasterBounds.width - 1;
          const actRasterMinY = rasterBounds.y;
          const actRasterMaxY = rasterBounds.y + rasterBounds.height - 1;

          assert.ok(
            Math.abs(actRasterMinX - expRasterMinX) <= 1,
            `Rect ${paintMode} minX mismatch: act=${actRasterMinX}, exp=${expRasterMinX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxX - expRasterMaxX) <= 1,
            `Rect ${paintMode} maxX mismatch: act=${actRasterMaxX}, exp=${expRasterMaxX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMinY - expRasterMinY) <= 1,
            `Rect ${paintMode} minY mismatch: act=${actRasterMinY}, exp=${expRasterMinY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxY - expRasterMaxY) <= 1,
            `Rect ${paintMode} maxY mismatch: act=${actRasterMaxY}, exp=${expRasterMaxY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );

          // Undo to clear buffer for next mode
          engine.undo();
          assert.deepEqual(
            engine.layerStore.getLayerDrawingImageData(layer.id).data,
            snapBefore,
            'Undo must restore drawing canvas bit-for-bit after Rect test'
          );
        }

        // 2. ELLIPSE
        {
          engine.setTool(TOOLS.SHAPE);
          engine.setShapeType('ellipse');
          engine.setShapePaintMode(paintMode);
          engine.setShapeStrokeWidth(strokeWidth);
          engine.setBrushColor('#10b981');
          engine.setBrushOpacity(1.0);

          const snapBefore = new Uint8ClampedArray(
            engine.layerStore.getLayerDrawingImageData(layer.id).data
          );

          const pStart = { x: 30, y: 32 };
          const pEnd = { x: 80, y: 72 };

          pointerDown(pStart.x, pStart.y, { pointerId: 102 });
          pointerMove(pEnd.x, pEnd.y, { pointerId: 102 });

          assert.equal(engine.hasActiveShapeDraft(), true);
          const previewGeom = engine.getShapePreviewGeometry();
          assert.ok(previewGeom, 'Active shape draft must return preview geometry');
          assert.equal(previewGeom.shapeType, 'ellipse');

          const expGeomX = 30;
          const expGeomY = 32;
          const expGeomW = 50;
          const expGeomH = 40;

          assert.ok(Math.abs(previewGeom.bounds.x - expGeomX) <= 1);
          assert.ok(Math.abs(previewGeom.bounds.y - expGeomY) <= 1);
          assert.ok(Math.abs(previewGeom.bounds.width - expGeomW) <= 1);
          assert.ok(Math.abs(previewGeom.bounds.height - expGeomH) <= 1);

          // Center and radii
          const expCx = expGeomX + expGeomW / 2;
          const expCy = expGeomY + expGeomH / 2;
          const expRx = expGeomW / 2;
          const expRy = expGeomH / 2;
          assert.ok(Math.abs(previewGeom.cx - expCx) <= 1);
          assert.ok(Math.abs(previewGeom.cy - expCy) <= 1);
          assert.ok(Math.abs(previewGeom.rx - expRx) <= 1);
          assert.ok(Math.abs(previewGeom.ry - expRy) <= 1);

          pointerUp(pEnd.x, pEnd.y, { pointerId: 102 });
          assert.equal(engine.hasActiveShapeDraft(), false);

          const currentDraw = engine.layerStore.getLayerDrawingImageData(layer.id).data;
          const rasterBounds = getChangedPixelBounds(currentDraw, snapBefore, 128, 128);
          assert.ok(rasterBounds, `Expected committed rasterized pixels for Ellipse ${paintMode}`);

          const expRasterMinX = paintMode === 'fill' ? expGeomX : Math.floor(expGeomX - halfStroke);
          const expRasterMaxX = paintMode === 'fill' ? expGeomX + expGeomW - 1 : Math.ceil(expGeomX + expGeomW + halfStroke - 1);
          const expRasterMinY = paintMode === 'fill' ? expGeomY : Math.floor(expGeomY - halfStroke);
          const expRasterMaxY = paintMode === 'fill' ? expGeomY + expGeomH - 1 : Math.ceil(expGeomY + expGeomH + halfStroke - 1);

          const actRasterMinX = rasterBounds.x;
          const actRasterMaxX = rasterBounds.x + rasterBounds.width - 1;
          const actRasterMinY = rasterBounds.y;
          const actRasterMaxY = rasterBounds.y + rasterBounds.height - 1;

          assert.ok(
            Math.abs(actRasterMinX - expRasterMinX) <= 1,
            `Ellipse ${paintMode} minX mismatch: act=${actRasterMinX}, exp=${expRasterMinX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxX - expRasterMaxX) <= 1,
            `Ellipse ${paintMode} maxX mismatch: act=${actRasterMaxX}, exp=${expRasterMaxX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMinY - expRasterMinY) <= 1,
            `Ellipse ${paintMode} minY mismatch: act=${actRasterMinY}, exp=${expRasterMinY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxY - expRasterMaxY) <= 1,
            `Ellipse ${paintMode} maxY mismatch: act=${actRasterMaxY}, exp=${expRasterMaxY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );

          engine.undo();
          assert.deepEqual(
            engine.layerStore.getLayerDrawingImageData(layer.id).data,
            snapBefore,
            'Undo must restore drawing canvas bit-for-bit after Ellipse test'
          );
        }

        // 3. POLYGON (Triangle / Rectangular path via tap workflow)
        {
          engine.setTool(TOOLS.SHAPE);
          engine.setShapeType('polygon');
          engine.setShapePaintMode(paintMode);
          engine.setShapeStrokeWidth(strokeWidth);
          engine.setBrushColor('#8b5cf6');
          engine.setBrushOpacity(1.0);

          const snapBefore = new Uint8ClampedArray(
            engine.layerStore.getLayerDrawingImageData(layer.id).data
          );

          // Tap 4 vertices defining a box: (25, 25), (75, 25), (75, 65), (25, 65)
          const vertices = [
            { x: 25, y: 25 },
            { x: 75, y: 25 },
            { x: 75, y: 65 },
            { x: 25, y: 65 },
          ];

          let tapPid = 110;
          for (const v of vertices) {
            pointerDown(v.x, v.y, { pointerId: tapPid });
            pointerUp(v.x, v.y, { pointerId: tapPid });
            tapPid += 1;
          }

          assert.equal(engine.hasActiveShapeDraft(), true);
          const previewGeom = engine.getShapePreviewGeometry();
          assert.ok(previewGeom, 'Active polygon draft must return preview geometry');
          assert.equal(previewGeom.shapeType, 'polygon');
          assert.equal(previewGeom.vertices.length, 4);

          // Commit polygon
          const commitRes = engine.commitActivePolygon();
          assert.equal(commitRes.ok, true);
          assert.equal(commitRes.committed, true);
          assert.equal(engine.hasActiveShapeDraft(), false);

          const currentDraw = engine.layerStore.getLayerDrawingImageData(layer.id).data;
          const rasterBounds = getChangedPixelBounds(currentDraw, snapBefore, 128, 128);
          assert.ok(rasterBounds, `Expected committed rasterized pixels for Polygon ${paintMode}`);

          const expGeomX = 25;
          const expGeomY = 25;
          const expGeomW = 50;
          const expGeomH = 40;

          const expRasterMinX = paintMode === 'fill' ? expGeomX : Math.floor(expGeomX - halfStroke);
          const expRasterMaxX = paintMode === 'fill' ? expGeomX + expGeomW : Math.ceil(expGeomX + expGeomW + halfStroke);
          const expRasterMinY = paintMode === 'fill' ? expGeomY : Math.floor(expGeomY - halfStroke);
          const expRasterMaxY = paintMode === 'fill' ? expGeomY + expGeomH : Math.ceil(expGeomY + expGeomH + halfStroke);

          const actRasterMinX = rasterBounds.x;
          const actRasterMaxX = rasterBounds.x + rasterBounds.width - 1;
          const actRasterMinY = rasterBounds.y;
          const actRasterMaxY = rasterBounds.y + rasterBounds.height - 1;

          assert.ok(
            Math.abs(actRasterMinX - expRasterMinX) <= 1,
            `Polygon ${paintMode} minX mismatch: act=${actRasterMinX}, exp=${expRasterMinX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxX - expRasterMaxX) <= 1,
            `Polygon ${paintMode} maxX mismatch: act=${actRasterMaxX}, exp=${expRasterMaxX} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMinY - expRasterMinY) <= 1,
            `Polygon ${paintMode} minY mismatch: act=${actRasterMinY}, exp=${expRasterMinY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );
          assert.ok(
            Math.abs(actRasterMaxY - expRasterMaxY) <= 1,
            `Polygon ${paintMode} maxY mismatch: act=${actRasterMaxY}, exp=${expRasterMaxY} (zoom=${cfg.zoom}, panX=${cfg.panX}, DPR=${cfg.dpr})`
          );

          engine.undo();
          assert.deepEqual(
            engine.layerStore.getLayerDrawingImageData(layer.id).data,
            snapBefore,
            'Undo must restore drawing canvas bit-for-bit after Polygon test'
          );
        }
      }
    }
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// TEST SUITE: Blur Brush (#197) Stress Test
// =============================================================================

test('Blur Brush (#197) coordinate stress: pointer drag under zoom+pan blurs strictly at mapped canvas coords across unified committed+drawing, clips strictly to selection (0 outside bytes changed), adds 0 palette color, mutates 0 semanticMask bytes, and Undo restores bit-for-bit', () => {
  const h = createHarness({ width: 96, height: 96 });
  try {
    const {
      engine,
      setDpr,
      setViewportTransform,
      pointerDown,
      pointerMove,
      pointerUp,
      createSelectionMask,
    } = h;

    const layer = engine.layerStore.getActiveLayer();

    for (const cfg of STRESS_CONFIGS) {
      setDpr(cfg.dpr);
      setViewportTransform(cfg.zoom, cfg.panX, cfg.panY);

      // Clean setup on layer:
      // Left [16..48, 20..80) on committedCanvas (red, mat 1)
      // Right [48..80, 20..80) on drawingCanvas (blue, mat 2)
      layer.drawingCtx.clearRect(0, 0, 96, 96);
      layer.committedCtx.clearRect(0, 0, 96, 96);
      layer.semanticMask.clear();

      fillRectRgba(layer.committedCanvas, 16, 20, 48, 80, 255, 0, 0, 255);
      fillRectRgba(layer.drawingCanvas, 48, 20, 80, 80, 0, 0, 255, 255);
      fillRectMask(layer.semanticMask, 16, 20, 48, 80, 1);
      fillRectMask(layer.semanticMask, 48, 20, 80, 80, 2);

      const beforeDrawing = new Uint8ClampedArray(
        engine.layerStore.getLayerDrawingImageData(layer.id).data
      );
      const beforeCommitted = new Uint8ClampedArray(
        engine.layerStore.getLayerCommittedImageData(layer.id).data
      );
      const beforeMask = layer.semanticMask.cloneData();

      // Active selection covering only [24..72, 30..70)
      const selX0 = 24;
      const selX1 = 72;
      const selY0 = 30;
      const selY1 = 70;
      const selMask = createSelectionMask(
        (x, y) => x >= selX0 && x < selX1 && y >= selY0 && y < selY1
      );
      engine.setSelectionMaskProvider(() => selMask);

      // Set palette color to vivid yellow #FFFF00 to prove Blur NEVER adds palette color
      engine.setBrushColor('#FFFF00');
      engine.setTool(TOOLS.BLUR);
      engine.setBlurSize(24);
      engine.setBlurStrength(0.8);

      const revBefore = layer.editRevision;
      const undoBefore = engine.history.undoCount;

      // Pointer drag across the seam (x=48) from (48, 32) down to (48, 68)
      // Screen coordinates will be transformed through zoom + pan + client bounding rect
      const dragPid = 200 + Math.round(cfg.zoom * 10);
      pointerDown(48, 32, { pointerId: dragPid });
      pointerMove(48, 50, { pointerId: dragPid });
      pointerMove(48, 68, { pointerId: dragPid });
      pointerUp(48, 68, { pointerId: dragPid });

      assert.equal(layer.editRevision, revBefore + 1, 'Blur drag must bump layer editRevision');
      assert.equal(engine.history.undoCount, undoBefore + 1, 'Blur drag must add 1 history entry');

      const afterComp = engine.layerStore.getLayerCompositeImageData(layer.id);
      const afterDraw = engine.layerStore.getLayerDrawingImageData(layer.id);
      const afterComm = engine.layerStore.getLayerCommittedImageData(layer.id);

      // 1. Blurring occurred strictly at mapped seam coordinates (48, 50)
      const seamPx = [
        afterComp.data[(50 * 96 + 48) * 4],
        afterComp.data[(50 * 96 + 48) * 4 + 1],
        afterComp.data[(50 * 96 + 48) * 4 + 2],
        afterComp.data[(50 * 96 + 48) * 4 + 3],
      ];
      assert.ok(
        seamPx[0] > 10 && seamPx[0] < 245,
        `Expected blended red channel at seam, got ${seamPx[0]}`
      );
      assert.ok(
        seamPx[2] > 10 && seamPx[2] < 245,
        `Expected blended blue channel at seam, got ${seamPx[2]}`
      );

      // 2. Adds ZERO palette color (Yellow has green=255, so green channel must be strictly 0)
      assert.equal(seamPx[1], 0, 'Blur must NEVER inject active brush/palette color (green=0)');

      // 3. Mutates ZERO semanticMask bytes
      assert.deepEqual(
        layer.semanticMask.data,
        beforeMask,
        'Blur must mutate 0 semanticMask bytes across the entire canvas'
      );

      // 4. Clips strictly to active selection: EXACTLY 0 bytes changed outside selection in BOTH buffers
      for (let y = 0; y < 96; y += 1) {
        for (let x = 0; x < 96; x += 1) {
          const inSel = x >= selX0 && x < selX1 && y >= selY0 && y < selY1;
          if (!inSel) {
            const p = (y * 96 + x) * 4;
            for (let c = 0; c < 4; c += 1) {
              assert.equal(
                afterDraw.data[p + c],
                beforeDrawing[p + c],
                `drawing byte mutated outside selection at (${x}, ${y}, c=${c}) under zoom=${cfg.zoom}`
              );
              assert.equal(
                afterComm.data[p + c],
                beforeCommitted[p + c],
                `committed byte mutated outside selection at (${x}, ${y}, c=${c}) under zoom=${cfg.zoom}`
              );
            }
          }
        }
      }

      // 5. Undo restores BOTH drawing and committed canvases bit-for-bit
      engine.undo();
      assert.deepEqual(
        engine.layerStore.getLayerDrawingImageData(layer.id).data,
        beforeDrawing,
        'Undo must restore drawing canvas bit-for-bit after Blur'
      );
      assert.deepEqual(
        engine.layerStore.getLayerCommittedImageData(layer.id).data,
        beforeCommitted,
        'Undo must restore committed canvas bit-for-bit after Blur'
      );
      assert.deepEqual(
        layer.semanticMask.data,
        beforeMask,
        'Undo must preserve semanticMask bit-for-bit after Blur'
      );
    }
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// TEST SUITE: Liquify / Warp Brush (#199) Stress Test
// =============================================================================

test('Liquify Brush (#199) coordinate stress: pointer drag under zoom+pan warps strictly at mapped canvas coords across unified committed+drawing+semanticMask, clips strictly to selection (0 outside bytes changed), updates editRevision, and Undo restores bit-for-bit', () => {
  const h = createHarness({ width: 96, height: 96 });
  try {
    const {
      engine,
      setDpr,
      setViewportTransform,
      pointerDown,
      pointerMove,
      pointerUp,
      createSelectionMask,
    } = h;

    const layer = engine.layerStore.getActiveLayer();
    const [mat1, mat2] = engine.paletteStore.getMaterials();

    for (const cfg of STRESS_CONFIGS) {
      setDpr(cfg.dpr);
      setViewportTransform(cfg.zoom, cfg.panX, cfg.panY);

      layer.drawingCtx.clearRect(0, 0, 96, 96);
      layer.committedCtx.clearRect(0, 0, 96, 96);
      layer.semanticMask.clear();

      // Setup bottle-like structure:
      // committedCanvas: cyan body [30..66, 36..76] (mat1)
      // drawingCanvas: crimson belt [30..66, 52..58] (mat2)
      fillRectRgba(layer.committedCanvas, 30, 36, 66, 76, 50, 180, 220, 255);
      fillRectRgba(layer.drawingCanvas, 30, 52, 66, 58, 220, 30, 50, 255);
      fillRectMask(layer.semanticMask, 30, 36, 66, 76, mat1.maskIndex);
      fillRectMask(layer.semanticMask, 30, 52, 66, 58, mat2.maskIndex);

      const beforeDrawing = new Uint8ClampedArray(
        engine.layerStore.getLayerDrawingImageData(layer.id).data
      );
      const beforeCommitted = new Uint8ClampedArray(
        engine.layerStore.getLayerCommittedImageData(layer.id).data
      );
      const beforeMask = layer.semanticMask.cloneData();

      // Selection covers [20..76, 12..66)
      const selX0 = 20;
      const selX1 = 76;
      const selY0 = 12;
      const selY1 = 66;
      const selMask = createSelectionMask(
        (x, y) => x >= selX0 && x < selX1 && y >= selY0 && y < selY1
      );
      engine.setSelectionMaskProvider(() => selMask);

      engine.setTool(TOOLS.LIQUIFY);
      engine.setLiquifySize(36);
      engine.setLiquifyStrength(0.85);

      const revBefore = layer.editRevision;
      const undoBefore = engine.history.undoCount;

      // Pointer drag pulling bottle top (y=36) and belt (y=52) upward from (48, 44) to (48, 22)
      const dragPid = 300 + Math.round(cfg.zoom * 10);
      pointerDown(48, 44, { pointerId: dragPid });
      pointerMove(48, 33, { pointerId: dragPid });
      pointerMove(48, 22, { pointerId: dragPid });
      pointerUp(48, 22, { pointerId: dragPid });

      // 1. editRevision updated & history entry added
      assert.equal(
        layer.editRevision,
        revBefore + 1,
        'Liquify drag must bump layer editRevision'
      );
      assert.equal(
        engine.history.undoCount,
        undoBefore + 1,
        'Liquify drag must add 1 history entry'
      );

      const afterComp = engine.layerStore.getLayerCompositeImageData(layer.id);
      const afterDraw = engine.layerStore.getLayerDrawingImageData(layer.id);
      const afterComm = engine.layerStore.getLayerCommittedImageData(layer.id);

      // 2. Warped pixels exist above y=36 strictly at mapped canvas coords
      const warpedPx = [
        afterComp.data[(28 * 96 + 48) * 4],
        afterComp.data[(28 * 96 + 48) * 4 + 1],
        afterComp.data[(28 * 96 + 48) * 4 + 2],
        afterComp.data[(28 * 96 + 48) * 4 + 3],
      ];
      assert.ok(
        warpedPx[3] >= 100,
        `Expected warped pixels pulled upward above y=36 at (48, 28), got alpha=${warpedPx[3]}`
      );
      assert.equal(
        layer.semanticMask.get(48, 28),
        mat1.maskIndex,
        'SemanticMask must warp in lockstep with RGBA composite'
      );

      // 3. Clips strictly to active selection: 0 bytes mutated outside selection
      for (let y = 0; y < 96; y += 1) {
        for (let x = 0; x < 96; x += 1) {
          const inSel = x >= selX0 && x < selX1 && y >= selY0 && y < selY1;
          const idx = y * 96 + x;
          const p = idx * 4;
          if (!inSel) {
            assert.equal(
              layer.semanticMask.data[idx],
              beforeMask[idx],
              `semanticMask byte mutated outside selection at (${x}, ${y}) under zoom=${cfg.zoom}`
            );
            for (let c = 0; c < 4; c += 1) {
              assert.equal(
                afterDraw.data[p + c],
                beforeDrawing[p + c],
                `drawing byte mutated outside selection at (${x}, ${y}, c=${c}) under zoom=${cfg.zoom}`
              );
              assert.equal(
                afterComm.data[p + c],
                beforeCommitted[p + c],
                `committed byte mutated outside selection at (${x}, ${y}, c=${c}) under zoom=${cfg.zoom}`
              );
            }
          }
        }
      }

      // 4. Undo restores drawing, committed, AND semanticMask bit-for-bit
      engine.undo();
      assert.deepEqual(
        engine.layerStore.getLayerDrawingImageData(layer.id).data,
        beforeDrawing,
        'Undo must restore drawing canvas bit-for-bit after Liquify'
      );
      assert.deepEqual(
        engine.layerStore.getLayerCommittedImageData(layer.id).data,
        beforeCommitted,
        'Undo must restore committed canvas bit-for-bit after Liquify'
      );
      assert.deepEqual(
        layer.semanticMask.data,
        beforeMask,
        'Undo must restore semanticMask bit-for-bit after Liquify'
      );
    }
  } finally {
    h.cleanup();
  }
});
