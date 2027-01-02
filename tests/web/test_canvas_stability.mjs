/**
 * Executable Node v24 stability test suite for AssetInk CanvasEngine, StrokeSession,
 * and PointerDiagnosticsTracker.
 *
 * Reproduces Chrome Sidecar + Apple Pencil real-device edge cases (Issue #3 / #16):
 * - Variable Apple Pencil pen width (0.06 -> 0.44 -> 0.70 -> 1.0) when pressureAffectsSize=true
 * - Fixed width invariant (5, 12, 20 px) for mouse, constant/zero pressure, and pressureAffectsSize=false
 * - Every downCount > upCount root cause:
 *   1. lostpointercapture firing before (or instead of) pointerup
 *   2. Missed pointerup followed by hover pointermove with buttons === 0
 *   3. Re-entrant pointerdown (same pointerId AND different primary pointerId) + palm rejection
 *   4. Pan (TOOLS.PAN / Space+drag / middle button) symmetry & stale pan recovery
 *   5. Non-primary / secondary button (button=2) pointerdown & window.blur / visibilitychange trailing up
 *   6. displayCanvas -> window event bubbling deduplication & untracked window pointerup filtering
 * - Safari 0.000..0.500 mouse pressure telemetry vs Chrome analog pen pressure
 * - Undo/Redo & semanticMask consistency across interrupted strokes
 *
 * Run with: node --test tests/web/test_canvas_stability.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { watchDisplayZoom } from '../../web/src/canvas/displayZoom.js';

// ---------------------------------------------------------------------------
// Minimal faithful software 2D RGBA Canvas + DOM/Window harness for Node.js
// ---------------------------------------------------------------------------

class SoftwareImageData {
  constructor(dataOrWidth, widthOrHeight, maybeHeight) {
    if (dataOrWidth instanceof Uint8ClampedArray) {
      this.data = dataOrWidth;
      this.width = widthOrHeight;
      this.height = maybeHeight;
    } else {
      this.width = dataOrWidth;
      this.height = widthOrHeight;
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
    }
  }
}

function parseColor(colorStr) {
  if (typeof colorStr !== 'string') return [0, 0, 0, 255];
  const s = colorStr.trim();
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return [
        parseInt(hex[0] + hex[0], 16),
        parseInt(hex[1] + hex[1], 16),
        parseInt(hex[2] + hex[2], 16),
        255,
      ];
    }
    if (hex.length === 6) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
        255,
      ];
    }
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    return [
      Math.round(Number(m[1])),
      Math.round(Number(m[2])),
      Math.round(Number(m[3])),
      m[4] === undefined ? 255 : Math.round(Number(m[4]) * 255),
    ];
  }
  return [0, 0, 0, 255];
}

function blendPixel(buf, idx, sr, sg, sb, sa, op) {
  if (sa <= 0) return;
  const srcA = sa / 255;
  if (op === 'destination-out') {
    const keep = 1 - srcA;
    buf[idx + 3] = Math.round(buf[idx + 3] * keep);
    if (buf[idx + 3] === 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
    }
    return;
  }
  // source-over (straight alpha)
  const dstA = buf[idx + 3] / 255;
  const outA = srcA + dstA * (1 - srcA);
  if (outA <= 0) {
    buf[idx] = 0;
    buf[idx + 1] = 0;
    buf[idx + 2] = 0;
    buf[idx + 3] = 0;
    return;
  }
  buf[idx] = Math.round((sr * srcA + buf[idx] * dstA * (1 - srcA)) / outA);
  buf[idx + 1] = Math.round((sg * srcA + buf[idx + 1] * dstA * (1 - srcA)) / outA);
  buf[idx + 2] = Math.round((sb * srcA + buf[idx + 2] * dstA * (1 - srcA)) / outA);
  buf[idx + 3] = Math.round(outA * 255);
}

class SoftwareContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.globalAlpha = 1.0;
    this.globalCompositeOperation = 'source-over';
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'butt';
    this.lineJoin = 'miter';
    this.imageSmoothingEnabled = true;
    this.shadowColor = 'transparent';
    this.shadowBlur = 0;
    this.shadowOffsetY = 0;
    this._stack = [];
    this._ops = [];
  }

  save() {
    this._stack.push({
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
    });
  }

  restore() {
    const prev = this._stack.pop();
    if (prev) Object.assign(this, prev);
  }

  setTransform() {}
  translate() {}
  scale() {}
  clip() {}
  createPattern() {
    return {};
  }
  strokeRect() {}

  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const idx = row + px * 4;
        buf[idx] = 0;
        buf[idx + 1] = 0;
        buf[idx + 2] = 0;
        buf[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }

  beginPath() {
    this._ops = [];
  }

  arc(x, y, r) {
    this._ops.push({ type: 'arc', x, y, r });
  }

  moveTo(x, y) {
    this._ops.push({ type: 'moveTo', x, y });
  }

  lineTo(x, y) {
    this._ops.push({ type: 'lineTo', x, y });
  }

  rect(x, y, w, h) {
    this._ops.push({ type: 'rect', x, y, w, h });
  }

  _stampCircle(cx, cy, radius, r, g, b, effA) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(cx - radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const x1 = Math.min(cw - 1, Math.ceil(cx + radius));
    const y1 = Math.min(ch - 1, Math.ceil(cy + radius));
    const r2 = radius * radius;
    const buf = this.canvas._pixels;
    for (let py = y0; py <= y1; py += 1) {
      const dy = py + 0.5 - cy;
      const row = py * cw * 4;
      for (let px = x0; px <= x1; px += 1) {
        const dx = px + 0.5 - cx;
        if (dx * dx + dy * dy <= r2) {
          blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
        }
      }
    }
  }

  fill() {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    for (const op of this._ops) {
      if (op.type === 'arc') {
        this._stampCircle(op.x, op.y, op.r, r, g, b, effA);
      }
    }
  }

  stroke() {
    const [r, g, b, a] = parseColor(this.strokeStyle);
    const effA = Math.round(a * this.globalAlpha);
    const radius = Math.max(0.5, this.lineWidth / 2);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;

    let cur = null;
    for (const op of this._ops) {
      if (op.type === 'moveTo') {
        cur = { x: op.x, y: op.y };
      } else if (op.type === 'lineTo' && cur) {
        const x1 = cur.x;
        const y1 = cur.y;
        const x2 = op.x;
        const y2 = op.y;
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len2 = dx * dx + dy * dy;
        const minX = Math.max(0, Math.floor(Math.min(x1, x2) - radius));
        const maxX = Math.min(cw - 1, Math.ceil(Math.max(x1, x2) + radius));
        const minY = Math.max(0, Math.floor(Math.min(y1, y2) - radius));
        const maxY = Math.min(ch - 1, Math.ceil(Math.max(y1, y2) + radius));
        const r2 = radius * radius;
        for (let py = minY; py <= maxY; py += 1) {
          const pcy = py + 0.5;
          const row = py * cw * 4;
          for (let px = minX; px <= maxX; px += 1) {
            const pcx = px + 0.5;
            let t = 0;
            if (len2 > 1e-9) {
              t = Math.max(0, Math.min(1, ((pcx - x1) * dx + (pcy - y1) * dy) / len2));
            }
            const projX = x1 + t * dx;
            const projY = y1 + t * dy;
            const ddx = pcx - projX;
            const ddy = pcy - projY;
            if (ddx * ddx + ddy * ddy <= r2) {
              blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
            }
          }
        }
        cur = { x: x2, y: y2 };
      }
    }
  }

  drawImage(source, dx = 0, dy = 0) {
    if (!source || !source._pixels) return;
    const sw = source.width;
    const sh = source.height;
    const dw = this.canvas.width;
    const dh = this.canvas.height;
    const src = source._pixels;
    const dst = this.canvas._pixels;
    const ox = Math.round(dx);
    const oy = Math.round(dy);
    const w = Math.min(sw, dw - ox);
    const h = Math.min(sh, dh - oy);
    for (let y = 0; y < h; y += 1) {
      const dstY = y + oy;
      if (dstY < 0 || dstY >= dh) continue;
      for (let x = 0; x < w; x += 1) {
        const dstX = x + ox;
        if (dstX < 0 || dstX >= dw) continue;
        const sIdx = (y * sw + x) * 4;
        const sa = Math.round(src[sIdx + 3] * this.globalAlpha);
        if (sa === 0) continue;
        const dIdx = (dstY * dw + dstX) * 4;
        blendPixel(dst, dIdx, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, this.globalCompositeOperation);
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new SoftwareImageData(w, h);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = this.canvas._pixels;
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= ch) continue;
      for (let col = 0; col < w; col += 1) {
        const sx = x + col;
        if (sx < 0 || sx >= cw) continue;
        const sIdx = (sy * cw + sx) * 4;
        const dIdx = (row * w + col) * 4;
        out.data[dIdx] = src[sIdx];
        out.data[dIdx + 1] = src[sIdx + 1];
        out.data[dIdx + 2] = src[sIdx + 2];
        out.data[dIdx + 3] = src[sIdx + 3];
      }
    }
    return out;
  }

  putImageData(imgData, dx, dy) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    const src = imgData.data;
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < imgData.width; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= cw) continue;
        const sIdx = (row * imgData.width + col) * 4;
        const dIdx = (ty * cw + tx) * 4;
        dst[dIdx] = src[sIdx];
        dst[dIdx + 1] = src[sIdx + 1];
        dst[dIdx + 2] = src[sIdx + 2];
        dst[dIdx + 3] = src[sIdx + 3];
      }
    }
  }
}

class MockEventBus {
  constructor(parent = null) {
    this._listeners = new Map();
    this._parent = parent;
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
    if (!event.target) event.target = this;
    const set = this._listeners.get(event.type);
    if (set) {
      for (const fn of [...set]) {
        fn(event);
      }
    }
    if (event.bubbles && this._parent) {
      this._parent.dispatchEvent(event);
    }
    return true;
  }
}

class SoftwareCanvas extends MockEventBus {
  constructor(width = 300, height = 150, parent = null) {
    super(parent);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
    this._capturedPointers = new Set();
    this._rect = { left: 0, top: 0, width: 512, height: 512 };
    this.onReleasePointerCaptureHook = null;
  }

  get width() {
    return this._width;
  }

  set width(val) {
    this._width = Math.max(1, Math.trunc(val));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() {
    return this._height;
  }

  set height(val) {
    this._height = Math.max(1, Math.trunc(val));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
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

  hasPointerCapture(pid) {
    return this._capturedPointers.has(pid);
  }

  releasePointerCapture(pid) {
    const had = this._capturedPointers.has(pid);
    this._capturedPointers.delete(pid);
    if (had && typeof this.onReleasePointerCaptureHook === 'function') {
      this.onReleasePointerCaptureHook(pid);
    }
  }
}

function installMockBrowserGlobals() {
  const mockWindow = new MockEventBus(null);
  mockWindow.devicePixelRatio = 2;

  const mockDocument = new MockEventBus(mockWindow);
  mockDocument.hidden = false;
  mockDocument.createElement = (tag) => {
    if (tag === 'canvas') {
      return new SoftwareCanvas(300, 150, mockWindow);
    }
    return new MockEventBus(mockWindow);
  };

  globalThis.window = mockWindow;
  globalThis.document = mockDocument;
  globalThis.ImageData = SoftwareImageData;
  globalThis.requestAnimationFrame = (fn) => {
    fn();
    return 1;
  };
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      userAgent:
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.8154.113 Safari/537.36',
      platform: 'MacIntel',
      maxTouchPoints: 0,
    },
    configurable: true,
  });

  return { mockWindow, mockDocument };
}

const { mockWindow, mockDocument } = installMockBrowserGlobals();

// Import REAL production canvas ES modules
const { CanvasEngine, TOOLS } = await import('../../web/src/canvas/engine.js');
const { computeEffectiveSize, StrokeSession } = await import('../../web/src/canvas/stroke.js');
const { PointerDiagnosticsTracker, formatPointerStatSummary } = await import(
  '../../web/src/canvas/diagnostics.js'
);

// ---------------------------------------------------------------------------
// Test Helpers
// ---------------------------------------------------------------------------

function createEngineHarness({ width = 512, height = 512, viewportWidth = 512, viewportHeight = 512, dpr = 2 } = {}) {
  const viewportElement = {
    clientWidth: viewportWidth,
    clientHeight: viewportHeight,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: viewportWidth, height: viewportHeight }),
  };
  const displayCanvas = new SoftwareCanvas(viewportWidth * dpr, viewportHeight * dpr, mockWindow);
  displayCanvas._rect = { left: 0, top: 0, width: viewportWidth, height: viewportHeight };

  let currentDpr = dpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width,
    height,
    dprProvider: () => currentDpr,
  });
  // Set exact 1:1 zoom/pan at (0, 0) so canvas coordinates match screen coordinates directly
  engine.viewport = {
    ...engine.viewport,
    zoom: 1,
    panX: 0,
    panY: 0,
  };

  return {
    engine,
    displayCanvas,
    setDpr(next) {
      currentDpr = next;
    },
    cleanup() {
      engine.destroy();
    },
  };
}

function makePointerEvent(
  type,
  {
    clientX = 0,
    clientY = 0,
    pointerId = 1,
    pointerType = 'pen',
    isPrimary = true,
    pressure = 0.5,
    tiltX = 0,
    tiltY = 0,
    twist = 0,
    button = 0,
    buttons = type === 'pointerup' || type === 'pointercancel' || type === 'lostpointercapture' ? 0 : 1,
    bubbles = type !== 'lostpointercapture',
    coalesced = null,
    target = null,
  } = {}
) {
  const ev = {
    type,
    clientX,
    clientY,
    pointerId,
    pointerType,
    isPrimary,
    pressure,
    tiltX,
    tiltY,
    twist,
    button,
    buttons,
    bubbles,
    target,
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
  };
  if (Array.isArray(coalesced)) {
    ev.getCoalescedEvents = () => coalesced;
  }
  return ev;
}

function getPixel(img, x, y) {
  const idx = (y * img.width + x) * 4;
  return [img.data[idx], img.data[idx + 1], img.data[idx + 2], img.data[idx + 3]];
}

function measureVerticalThickness(img, x, yCenter, halfWindow = 20) {
  let count = 0;
  const y0 = Math.max(0, yCenter - halfWindow);
  const y1 = Math.min(img.height - 1, yCenter + halfWindow);
  for (let y = y0; y <= y1; y += 1) {
    if (getPixel(img, x, y)[3] > 0) count += 1;
  }
  return count;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test('Moving displays invalidates stale Sidecar replies and detection failures preserve scroll zoom', async () => {
  const win = new EventTarget();
  const canvas = new EventTarget();
  canvas.ownerDocument = { defaultView: win };
  win.screen = { width: 1512, height: 982 };
  win.location = { hostname: '127.0.0.1' };
  const calls = [];
  win.fetch = (url, options) => new Promise((resolve, reject) => {
    calls.push({ url, size: options.headers['X-AssetInk-Screen'], resolve, reject });
  });
  const tick = () => new Promise(resolve => setImmediate(resolve));
  const match = sidecar => ({ ok: true, json: async () => ({ sidecar }) });
  const watcher = watchDisplayZoom(canvas);
  assert.equal(watcher.pinchOnly(), false);
  win.screen = { width: 1069, height: 744 };
  canvas.dispatchEvent(new Event('pointerenter'));
  win.dispatchEvent(new Event('resize'));
  assert.deepEqual(calls.map(c => c.size), ['1512x982', '1069x744']);
  assert.equal(calls[1].url, '/canvas/sidecar');
  calls[1].resolve(match(true));
  await tick();
  calls[0].resolve(match(false));
  await tick();
  assert.equal(watcher.pinchOnly(), true);
  win.dispatchEvent(new Event('focus'));
  calls[2].reject(new Error('offline'));
  await tick();
  assert.equal(watcher.pinchOnly(), false);
  win.dispatchEvent(new Event('focus'));
  calls[3].resolve(match(true));
  await tick();
  assert.equal(watcher.pinchOnly(), true);
  win.screen = { width: 1512, height: 982 };
  assert.equal(watcher.pinchOnly(), false);
  calls[4].resolve(match(false));
  await tick();
  watcher.destroy();
  win.screen = { width: 1069, height: 744 };
  win.dispatchEvent(new Event('focus'));
  win.dispatchEvent(new Event('resize'));
  canvas.dispatchEvent(new Event('pointerenter'));
  assert.equal(calls.length, 5);
});

test('Chrome scroll zoom on Mac and pinch-only on Sidecar preserve the canvas anchor', () => {
  const { engine, displayCanvas, cleanup } = createEngineHarness();
  try {
    const wheel = (ctrlKey, deltaY) => displayCanvas.dispatchEvent({
      type: 'wheel', clientX: 95, clientY: 115, deltaY, ctrlKey, preventDefault() {},
    });
    wheel(false, -100);
    const macZoom = engine.viewport.zoom;
    assert.ok(macZoom > 1);
    engine._displayZoom.pinchOnly = () => true;
    wheel(false, 100);
    assert.equal(engine.viewport.zoom, macZoom);
    wheel(true, -20);
    assert.ok(engine.viewport.zoom > macZoom);
    wheel(true, 40);
    assert.ok(engine.viewport.zoom < macZoom);
    const pos = engine.screenToCanvas(95, 115);
    assert.ok(Math.abs(pos.x - 95) < 1e-6 && Math.abs(pos.y - 115) < 1e-6);
    assert.equal(engine.history.undoCount, 0);
  } finally {
    cleanup();
  }
});

test('Safari pinch uses cumulative scale at the initial anchor without a second wheel zoom', () => {
  const { engine, displayCanvas, cleanup } = createEngineHarness();
  try {
    const gesture = (type, scale, x = 80) => displayCanvas.dispatchEvent({
      type, scale, clientX: x, clientY: 40, preventDefault() {},
    });
    gesture('gesturestart', 1);
    gesture('gesturechange', 1.2);
    gesture('gesturechange', 1.5, 125);
    displayCanvas.dispatchEvent({ type: 'wheel', ctrlKey: true, deltaY: -10, preventDefault() {} });
    assert.equal(engine.viewport.zoom, 1.5);
    assert.equal(engine.viewport.panX, -40);
    assert.equal(engine.viewport.panY, -20);
    gesture('gesturechange', 0);
    gesture('gesturechange', NaN);
    assert.equal(engine.viewport.zoom, 1.5);
    gesture('gesturechange', 0.75);
    gesture('gestureend', 0.75);
    gesture('gesturechange', 2);
    assert.equal(engine.viewport.zoom, 0.75);
    assert.equal(engine.history.undoCount, 0);
  } finally {
    cleanup();
  }
});

test('1. Chrome Apple Pencil variable width (0.06 -> 0.44 -> 0.70 -> 1.0) & light-lift tail-blob guard', () => {
  // Verify exact computeEffectiveSize curve at 12px brush (real-device setting)
  const w006 = computeEffectiveSize({ baseSize: 12, pressure: 0.06, pointerType: 'pen', pressureAffectsSize: true });
  const w044 = computeEffectiveSize({ baseSize: 12, pressure: 0.44, pointerType: 'pen', pressureAffectsSize: true });
  const w070 = computeEffectiveSize({ baseSize: 12, pressure: 0.70, pointerType: 'pen', pressureAffectsSize: true });
  const w100 = computeEffectiveSize({ baseSize: 12, pressure: 1.00, pointerType: 'pen', pressureAffectsSize: true });

  assert.ok(Math.abs(w006 - 3.54) < 1e-6, `expected 3.54px at p=0.06, got ${w006}`);
  assert.ok(Math.abs(w044 - 6.96) < 1e-6, `expected 6.96px at p=0.44, got ${w044}`);
  assert.ok(Math.abs(w070 - 9.30) < 1e-6, `expected 9.30px at p=0.70, got ${w070}`);
  assert.equal(w100, 12);
  assert.ok(w006 < w044 && w044 < w070 && w070 < w100);

  const h = createEngineHarness({ width: 512, height: 256 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#1E40AF');
    engine.setBrushSize(12);
    engine.setPressureAffectsSize(true);

    // Draw a single continuous Apple Pencil stroke ramping pressure 0.06 -> 0.44 -> 0.70 -> 1.0
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', {
        clientX: 40,
        clientY: 64,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.06,
        tiltX: 41,
        tiltY: -9,
      })
    );

    const segments = [
      { x: 100, p: 0.06, tx: 45, ty: 0 },
      { x: 180, p: 0.44, tx: 52, ty: 18 },
      { x: 260, p: 0.44, tx: 54, ty: 24 },
      { x: 340, p: 0.70, tx: 60, ty: 35 },
      { x: 420, p: 1.00, tx: 66, ty: 47 },
      { x: 460, p: 1.00, tx: 66, ty: 47 },
    ];
    for (const seg of segments) {
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', {
          clientX: seg.x,
          clientY: 64,
          pointerId: 10,
          pointerType: 'pen',
          pressure: seg.p,
          tiltX: seg.tx,
          tiltY: seg.ty,
          coalesced: [
            makePointerEvent('pointermove', {
              clientX: seg.x,
              clientY: 64,
              pointerId: 10,
              pointerType: 'pen',
              pressure: seg.p,
              tiltX: seg.tx,
              tiltY: seg.ty,
            }),
          ],
        })
      );
    }

    // Normal lift with W3C pressure=0
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', {
        clientX: 462,
        clientY: 64,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0,
        buttons: 0,
      })
    );

    const img = engine.getActiveLayerImageData();
    const tLow = measureVerticalThickness(img, 70, 64);
    const tMid = measureVerticalThickness(img, 220, 64);
    const tHigh = measureVerticalThickness(img, 340, 64);
    const tMax = measureVerticalThickness(img, 440, 64);

    assert.ok(tLow >= 3 && tLow <= 5, `p=0.06 thickness expected ~4px, got ${tLow}`);
    assert.ok(tMid >= 6 && tMid <= 8, `p=0.44 thickness expected ~7px, got ${tMid}`);
    assert.ok(tHigh >= 8 && tHigh <= 10, `p=0.70 thickness expected ~9px, got ${tHigh}`);
    assert.ok(tMax >= 11 && tMax <= 13, `p=1.00 thickness expected ~12px, got ${tMax}`);
    assert.ok(tLow < tMid && tMid < tHigh && tHigh < tMax, `expected strictly increasing widths: ${tLow} < ${tMid} < ${tHigh} < ${tMax}`);

    // Light pen stroke lifted with pressure=0 must NOT leave a full-size 24px tail blob!
    engine.setBrushSize(24);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 60, clientY: 160, pointerId: 11, pointerType: 'pen', pressure: 0.1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 140, clientY: 160, pointerId: 11, pointerType: 'pen', pressure: 0.1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 144, clientY: 160, pointerId: 11, pointerType: 'pen', pressure: 0, buttons: 0 })
    );
    const img2 = engine.getActiveLayerImageData();
    assert.equal(getPixel(img2, 144, 160)[3], 255, 'light pen tip painted');
    assert.equal(getPixel(img2, 144, 169)[3], 0, 'no 24px full-size tail blob on pressure=0 pointerup');

    // Stationary pressure ramp at (300, 160) expands dab smoothly
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 300, clientY: 160, pointerId: 12, pointerType: 'pen', pressure: 0.05 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 300, clientY: 160, pointerId: 12, pointerType: 'pen', pressure: 1.0 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 300, clientY: 160, pointerId: 12, pointerType: 'pen', pressure: 0, buttons: 0 })
    );
    const img3 = engine.getActiveLayerImageData();
    assert.ok(measureVerticalThickness(img3, 300, 160) >= 22, 'stationary pressure ramp expands dot to ~24px');

    const snap = engine.diagnostics.getSnapshot();
    const pen = snap.pointerStats.pen;
    assert.equal(pen.downCount, 3);
    assert.equal(pen.upCount, 3);
    assert.equal(pen.cancelCount, 0);
    assert.equal(pen.lostCaptureCount, 0);
    assert.equal(pen.analogPressure, true);
    assert.equal(pen.positivePressure.varies, true);
    assert.equal(pen.tiltX.varies, true);
    assert.equal(pen.tiltY.varies, true);
    assert.deepEqual(pen.strokes, {
      started: 3,
      endedNormal: 3,
      endedInterrupted: 0,
      active: 0,
      interruptReasons: {},
    });
  } finally {
    h.cleanup();
  }
});

test('2. Fixed brush width invariant (5, 12, 20 px) for mouse, zero/constant pressure, and pressureAffectsSize=false', () => {
  for (const baseSize of [5, 12, 20]) {
    // pressureAffectsSize = false: ALWAYS exact baseSize
    for (const pointerType of ['pen', 'mouse', 'touch']) {
      for (const pressure of [0, 0.06, 0.5, 1.0, NaN]) {
        assert.equal(
          computeEffectiveSize({ baseSize, pressure, pointerType, pressureAffectsSize: false }),
          baseSize,
          `OFF must keep ${baseSize}px for ${pointerType} p=${pressure}`
        );
      }
    }

    // pressureAffectsSize = true: mouse, touch, and zero-pressure pen ALWAYS exact baseSize
    for (const pressure of [0, 0.06, 0.5, 1.0, NaN]) {
      assert.equal(
        computeEffectiveSize({ baseSize, pressure, pointerType: 'mouse', pressureAffectsSize: true }),
        baseSize,
        `ON must keep ${baseSize}px for mouse p=${pressure}`
      );
      assert.equal(
        computeEffectiveSize({ baseSize, pressure, pointerType: 'touch', pressureAffectsSize: true }),
        baseSize,
        `ON must keep ${baseSize}px for touch p=${pressure}`
      );
    }
    assert.equal(
      computeEffectiveSize({ baseSize, pressure: 0, pointerType: 'pen', pressureAffectsSize: true }),
      baseSize,
      `ON must keep ${baseSize}px for pen p=0`
    );
  }

  // Pixel verification on CanvasEngine for 5, 12, 20 px mouse (pressure ON) & pen (pressure OFF)
  const h = createEngineHarness({ width: 320, height: 240 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#111827');

    // Mouse with pressureAffectsSize = true at 5, 12, 20 px
    engine.setPressureAffectsSize(true);
    const configs = [
      { size: 5, y: 30, pointerType: 'mouse', pressures: [0.0, 0.5, 0.5] },
      { size: 12, y: 80, pointerType: 'mouse', pressures: [0.0, 0.5, 0.5] },
      { size: 20, y: 140, pointerType: 'mouse', pressures: [0.0, 0.5, 0.5] },
      { size: 12, y: 200, pointerType: 'pen', pressures: [0.5, 0.5, 0.5] }, // constant pen pressure
    ];

    let pid = 1;
    for (const cfg of configs) {
      engine.setBrushSize(cfg.size);
      displayCanvas.dispatchEvent(
        makePointerEvent('pointerdown', {
          clientX: 40,
          clientY: cfg.y,
          pointerId: pid,
          pointerType: cfg.pointerType,
          pressure: cfg.pressures[0],
        })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', {
          clientX: 140,
          clientY: cfg.y,
          pointerId: pid,
          pointerType: cfg.pointerType,
          pressure: cfg.pressures[1],
        })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', {
          clientX: 240,
          clientY: cfg.y,
          pointerId: pid,
          pointerType: cfg.pointerType,
          pressure: cfg.pressures[2],
        })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointerup', {
          clientX: 240,
          clientY: cfg.y,
          pointerId: pid,
          pointerType: cfg.pointerType,
          pressure: 0,
          buttons: 0,
        })
      );
      pid += 1;
    }

    const img = engine.getActiveLayerImageData();
    for (const cfg of configs.slice(0, 3)) {
      const tStart = measureVerticalThickness(img, 80, cfg.y);
      const tEnd = measureVerticalThickness(img, 200, cfg.y);
      assert.equal(tStart, tEnd, `mouse ${cfg.size}px width must stay uniform`);
      assert.ok(
        Math.abs(tStart - cfg.size) <= 1,
        `mouse ${cfg.size}px expected ~${cfg.size}px painted thickness, got ${tStart}`
      );
    }

    // Constant pen pressure (0.5) draws uniformly without wobble along the stroke
    const penStart = measureVerticalThickness(img, 80, 200);
    const penEnd = measureVerticalThickness(img, 200, 200);
    assert.equal(penStart, penEnd, 'constant-pressure pen must have uniform width');
  } finally {
    h.cleanup();
  }
});

test('3. Chrome downCount > upCount cause A: in-contact lostpointercapture before (or without) pointerup + bubbling dedupe', () => {
  const h = createEngineHarness({ width: 320, height: 320 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#DC2626');
    engine.setBrushSize(8);
    engine.setPressureAffectsSize(true);

    // Simulate synchronous lostpointercapture on normal releasePointerCapture (must NOT count as interruption!)
    displayCanvas.onReleasePointerCaptureHook = (pid) => {
      displayCanvas.dispatchEvent(
        makePointerEvent('lostpointercapture', {
          clientX: 0,
          clientY: 0,
          pointerId: pid,
          pointerType: 'pen',
          pressure: 0,
          buttons: 0,
        })
      );
    };

    const yCoords = [30, 70, 110, 150, 190, 230];

    // 3 normal strokes (y = 30, 70, 110)
    for (let i = 0; i < 3; i += 1) {
      const y = yCoords[i];
      const pid = 100 + i;
      displayCanvas.dispatchEvent(
        makePointerEvent('pointerdown', { clientX: 40, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0.3 })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', { clientX: 200, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0.8 })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointerup', { clientX: 200, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0, buttons: 0 })
      );
    }

    // 2 strokes where lostpointercapture fires BEFORE trailing pointerup (1 on displayCanvas, 1 on window)
    for (let i = 3; i < 5; i += 1) {
      const y = yCoords[i];
      const pid = 100 + i;
      displayCanvas.dispatchEvent(
        makePointerEvent('pointerdown', { clientX: 40, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0.4 })
      );
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', { clientX: 200, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0.9 })
      );
      // Capture drops BEFORE pointerup!
      displayCanvas.dispatchEvent(
        makePointerEvent('lostpointercapture', { clientX: 200, clientY: y, pointerId: pid, pointerType: 'pen', pressure: 0.9, buttons: 1 })
      );
      assert.equal(engine.getState().isDrawing, false, 'stroke finalized immediately on lostpointercapture');

      // Trailing pointerup arrives right after lostpointercapture
      const upEv = makePointerEvent('pointerup', {
        clientX: 200,
        clientY: y,
        pointerId: pid,
        pointerType: 'pen',
        pressure: 0,
        buttons: 0,
      });
      if (i === 3) {
        displayCanvas.dispatchEvent(upEv); // bubbles to window -> must NOT double-count!
      } else {
        mockWindow.dispatchEvent(upEv); // released outside displayCanvas
      }
    }

    // 1 stroke where lostpointercapture fires and NO pointerup ever arrives
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: yCoords[5], pointerId: 105, pointerType: 'pen', pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 200, clientY: yCoords[5], pointerId: 105, pointerType: 'pen', pressure: 0.7 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('lostpointercapture', { clientX: 200, clientY: yCoords[5], pointerId: 105, pointerType: 'pen', pressure: 0.7, buttons: 1 })
    );

    // Every single one of the 6 strokes must be painted with ZERO connecting lines between them!
    const img = engine.getActiveLayerImageData();
    for (const y of yCoords) {
      assert.equal(getPixel(img, 120, y)[3], 255, `stroke at y=${y} must be committed`);
    }
    for (let i = 0; i < yCoords.length - 1; i += 1) {
      const midY = Math.round((yCoords[i] + yCoords[i + 1]) / 2);
      assert.equal(getPixel(img, 120, midY)[3], 0, `no connecting line at midY=${midY}`);
    }

    assert.equal(engine.getState().isDrawing, false);
    assert.equal(engine.history.undoCount, 6, 'all 6 strokes committed as 6 distinct undo entries');
    assert.equal(engine.getState().activeEditRevision, 6);

    const snap = engine.diagnostics.getSnapshot();
    const pen = snap.pointerStats.pen;
    assert.equal(pen.downCount, 6);
    assert.equal(pen.upCount, 5, 'trailing pointerups after lostpointercapture recorded once (not dropped, not double-counted)');
    assert.equal(pen.cancelCount, 0);
    assert.equal(pen.lostCaptureCount, 3, 'only unexpected mid-stroke lostpointercapture counted, not post-up release');
    assert.equal(pen.upAfterInterruptCount, 2);
    assert.deepEqual(pen.strokes, {
      started: 6,
      endedNormal: 3,
      endedInterrupted: 3,
      active: 0,
      interruptReasons: { lostpointercapture: 3 },
    });
    assert.equal(snap.recentStrokes.length, 6);
    assert.equal(snap.recentStrokes[3].trailingPointerUp, true);
    assert.equal(snap.recentStrokes[4].trailingPointerUp, true);
    assert.equal(snap.recentStrokes[5].trailingPointerUp, false);

    // Markdown report and HUD summary must expose lostCapture & per-stroke breakdown unambiguously
    const md = engine.diagnostics.formatMarkdownReport(engine.viewport);
    assert.ok(md.includes('6/6/5/0/3'), `Markdown should include down/move/up/cancel/lostCapture: ${md}`);
    assert.ok(md.includes('lostpointercapture:3'), 'Markdown includes interrupt reason count');
    assert.ok(md.includes('Per-stroke log'), 'Markdown includes per-stroke log table');
    const card = formatPointerStatSummary(pen);
    assert.ok(card.includes('lostCap:3') && card.includes('postInterruptUp:2'), `HUD summary incomplete: ${card}`);
  } finally {
    h.cleanup();
  }
});

test('Sidecar pen lift: capture loss shortly before up preserves the endpoint and counts each stroke once', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = createEngineHarness({ width: 320, height: 320 });
  t.after(() => h.cleanup());
  const { engine, displayCanvas } = h;
  engine.setBrushSize(4);
  engine.setPressureAffectsSize(true);
  for (let i = 1; i <= 6; i++) {
    const y = i * 40;
    const send = (type, x, extra = {}, target = displayCanvas) =>
      target.dispatchEvent(makePointerEvent(type, { pointerId: 2, clientX: x, clientY: y, ...extra }));
    send('pointerdown', 40, { pressure: 0.1 });
    send('pointermove', 150, { pressure: 0.8 });
    if ([1, 3, 5, 6].includes(i)) {
      send('lostpointercapture', 158, { pressure: 0, bubbles: true });
      send('pointermove', 250, { buttons: 0, pressure: 0 });
      send('pointerup', 250, { pointerId: 7, pressure: 0 });
      t.mock.timers.tick(i === 6 ? 2 : 3);
    }
    // A fast Sidecar lift moved ~18 px in reverse after contact ended.
    const fastLift = i === 5;
    send('pointerup', fastLift ? 140 : 160, { pressure: 0 }, fastLift ? mockWindow : displayCanvas);
    assert.equal(engine.getState().isDrawing, false);
    const img = engine.getActiveLayerImageData();
    assert.ok(getPixel(img, fastLift ? 149 : 159, y)[3] > 0, 'last reliable point was painted');
    assert.equal(getPixel(img, 211, y)[3], 0, 'hover never painted');
  }
  t.mock.timers.tick(100);
  const pen = engine.diagnostics.getSnapshot().pointerStats.pen;
  assert.equal(pen.lostCaptureCount, 4);
  assert.equal(pen.upAfterInterruptCount, 0);
  assert.deepEqual([pen.downCount, pen.upCount, engine.history.undoCount], [6, 6, 6]);
  assert.deepEqual(pen.strokes, {
    started: 6, endedNormal: 6, endedInterrupted: 0, active: 0, interruptReasons: {},
  });
});

test('Sidecar pen lift: missing, late or distant up cannot connect strokes or double commit', (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const h = createEngineHarness();
  t.after(() => h.cleanup());
  const { engine, displayCanvas } = h;
  const send = (type, x, extra = {}) => displayCanvas.dispatchEvent(
    { ...makePointerEvent(type, { clientX: x, clientY: 80, pressure: 0, ...extra }), timeStamp: extra.timeStamp ?? 10 }
  );
  const start = (pointerType = 'pen') => {
    send('pointerdown', 20, { pressure: 0.5, pointerType });
    send('lostpointercapture', 20, { pointerType });
  };

  start();
  t.mock.timers.tick(50);
  assert.equal(engine.getState().isDrawing, false);
  send('pointerup', 21);
  start();
  send('pointerup', 200);
  assert.equal(engine.diagnostics.getSnapshot().pointerStats.pen.strokes.endedNormal, 1);
  assert.equal(getPixel(engine.getActiveLayerImageData(), 100, 80)[3], 0, 'no tail on distant release');
  start();
  send('pointerup', 21, { timeStamp: 65 }); // queued event while the main thread was busy
  start();
  send('pointercancel', 20);
  start();
  mockWindow.dispatchEvent({ type: 'blur' });
  start('mouse');
  assert.equal(engine.getState().isDrawing, false, 'mouse capture loss remains immediate');
  start();
  send('pointerdown', 200, { pressure: 0.5 });
  t.mock.timers.tick(50);
  assert.equal(engine.getState().isDrawing, true, 'previous timeout cannot end a new stroke');
  send('pointerup', 205);
  assert.equal(getPixel(engine.getActiveLayerImageData(), 100, 80)[3], 0);
  start();
  h.cleanup();
  t.mock.timers.tick(50);
  assert.equal(engine.history.undoCount, 9);
  const pen = engine.diagnostics.getSnapshot().pointerStats.pen;
  assert.equal(pen.strokes.endedNormal, 2);
  assert.equal(pen.strokes.endedInterrupted, 6);
  assert.equal(pen.upAfterInterruptCount, 2);
});

test('4. Chrome downCount > upCount cause B: buttons === 0 hover pointermove after missed pointerup', () => {
  const h = createEngineHarness({ width: 320, height: 320 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#059669');
    engine.setBrushSize(10);
    engine.setPressureAffectsSize(true);

    // (a) Stroke 1 starts with buttons=1, moves to (140, 40), then pointerup is DROPPED and hover move arrives at (260, 260) with buttons=0
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 40, pointerId: 20, pointerType: 'pen', pressure: 0.4, buttons: 1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 140, clientY: 40, pointerId: 20, pointerType: 'pen', pressure: 0.7, buttons: 1 })
    );
    // Hover move with buttons=0, pressure=0 far away at (260, 260)
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 260, clientY: 260, pointerId: 20, pointerType: 'pen', pressure: 0, buttons: 0 })
    );

    assert.equal(engine.getState().isDrawing, false, 'buttons=0 hover immediately finalized active stroke');
    assert.equal(displayCanvas.hasPointerCapture(20), false, 'pointer capture released on buttons-zero-lift');

    const img1 = engine.getActiveLayerImageData();
    assert.equal(getPixel(img1, 90, 40)[3], 255, 'real contact segment committed');
    assert.equal(getPixel(img1, 200, 150)[3], 0, 'no hover connecting line toward (260, 260)');
    assert.equal(getPixel(img1, 260, 260)[3], 0, 'hover coordinate not painted');

    // (b) Coalesced pointermove with top-level buttons=0 containing leading buttons=1 contact sample before lift
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 120, pointerId: 21, pointerType: 'pen', pressure: 0.5, buttons: 1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: 280,
        clientY: 280,
        pointerId: 21,
        pointerType: 'pen',
        pressure: 0,
        buttons: 0,
        coalesced: [
          makePointerEvent('pointermove', { clientX: 120, clientY: 120, pointerId: 21, pointerType: 'pen', pressure: 0.8, buttons: 1 }),
          makePointerEvent('pointermove', { clientX: 280, clientY: 280, pointerId: 21, pointerType: 'pen', pressure: 0, buttons: 0 }),
        ],
      })
    );
    assert.equal(engine.getState().isDrawing, false);
    const img2 = engine.getActiveLayerImageData();
    assert.equal(getPixel(img2, 100, 120)[3], 255, 'leading contact coalesced sample preserved before buttons=0 lift');
    assert.equal(getPixel(img2, 200, 200)[3], 0, 'trailing hover coalesced sample NOT drawn');

    // (c) Chromium coalesced quirk: top-level buttons=1 with coalesced child having buttons=0 MUST NOT abort!
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 200, pointerId: 22, pointerType: 'pen', pressure: 0.5, buttons: 1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: 180,
        clientY: 200,
        pointerId: 22,
        pointerType: 'pen',
        pressure: 0.6,
        buttons: 1,
        coalesced: [
          makePointerEvent('pointermove', { clientX: 110, clientY: 200, pointerId: 22, pointerType: 'pen', pressure: 0.55, buttons: 0 }),
          makePointerEvent('pointermove', { clientX: 180, clientY: 200, pointerId: 22, pointerType: 'pen', pressure: 0.6, buttons: 0 }),
        ],
      })
    );
    assert.equal(engine.getState().isDrawing, true, 'top-level buttons=1 must keep stroke active despite coalesced buttons=0 quirk');
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 180, clientY: 200, pointerId: 22, pointerType: 'pen', pressure: 0, buttons: 0 })
    );

    // (d) Synthetic stroke whose pointerdown had buttons=0 must NOT be falsely aborted by buttons=0 moves
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 250, pointerId: 23, pointerType: 'pen', pressure: 0.5, buttons: 0 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 140, clientY: 250, pointerId: 23, pointerType: 'pen', pressure: 0.5, buttons: 0 })
    );
    assert.equal(engine.getState().isDrawing, true, 'synthetic buttons=0 pointerdown not falsely aborted');
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 140, clientY: 250, pointerId: 23, pointerType: 'pen', pressure: 0, buttons: 0 })
    );

    const pen = engine.diagnostics.getSnapshot().pointerStats.pen;
    assert.equal(pen.strokes.started, 4);
    assert.equal(pen.strokes.endedNormal, 2);
    assert.equal(pen.strokes.endedInterrupted, 2);
    assert.equal(pen.strokes.interruptReasons['buttons-zero-lift'], 2);
    assert.equal(pen.zeroPressureSamples, 0, 'hover pressure=0 must NOT pollute active drawing pressure stats');
  } finally {
    h.cleanup();
  }
});

test('5. Chrome downCount > upCount cause C: re-entrant pointerdown (same & new pointerId) + palm rejection', () => {
  const h = createEngineHarness({ width: 320, height: 320 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#7C3AED');
    engine.setBrushSize(8);

    // (a) Same pointerId=30: Stroke 1 misses pointerup, Stroke 2 starts with pointerId=30
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 30, pointerId: 30, pointerType: 'pen', pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 180, clientY: 30, pointerId: 30, pointerType: 'pen', pressure: 0.6 })
    );
    // No pointerup! Start Stroke 2 directly on same pointerId=30
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 90, pointerId: 30, pointerType: 'pen', pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 180, clientY: 90, pointerId: 30, pointerType: 'pen', pressure: 0.7 })
    );

    // (b) DIFFERENT pointerId=31 (new primary pen pointerId after dropped pointerup on 30): MUST NOT lock out!
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 150, pointerId: 31, pointerType: 'pen', isPrimary: true, pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 180, clientY: 150, pointerId: 31, pointerType: 'pen', isPrimary: true, pressure: 0.8 })
    );

    // (c) Palm rejection during active pen stroke (pointerId=31): concurrent touch AND non-primary pointer must NOT break pen!
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 120, clientY: 220, pointerId: 90, pointerType: 'touch', isPrimary: true, pressure: 0 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 130, clientY: 220, pointerId: 91, pointerType: 'pen', isPrimary: false, pressure: 0.5 })
    );
    assert.equal(engine.getState().isDrawing, true, 'active pen stroke survived palm & non-primary touch');

    // Continue active pen stroke 31 cleanly to x=260 and lift normally
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 260, clientY: 150, pointerId: 31, pointerType: 'pen', isPrimary: true, pressure: 0.9 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 260, clientY: 150, pointerId: 31, pointerType: 'pen', isPrimary: true, pressure: 0, buttons: 0 })
    );

    // (d) Pen -> Mouse recovery after missed pen pointerup
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 250, pointerId: 32, pointerType: 'pen', isPrimary: true, pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 160, clientY: 250, pointerId: 32, pointerType: 'pen', isPrimary: true, pressure: 0.5 })
    );
    // User switches to Mac mouse without pen pointerup ever firing!
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 40, clientY: 290, pointerId: 1, pointerType: 'mouse', isPrimary: true, pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 160, clientY: 290, pointerId: 1, pointerType: 'mouse', isPrimary: true, pressure: 0.5 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 160, clientY: 290, pointerId: 1, pointerType: 'mouse', isPrimary: true, pressure: 0, buttons: 0 })
    );

    const img = engine.getActiveLayerImageData();
    assert.equal(getPixel(img, 100, 30)[3], 255, 'Stroke 1 committed');
    assert.equal(getPixel(img, 100, 90)[3], 255, 'Stroke 2 committed');
    assert.equal(getPixel(img, 220, 150)[3], 255, 'Stroke 3 (new pointerId) NOT swallowed and survived palm');
    assert.equal(getPixel(img, 100, 250)[3], 255, 'Stroke 4 committed');
    assert.equal(getPixel(img, 100, 290)[3], 255, 'Stroke 5 (mouse recovery) committed');
    // Zero connecting lines between any strokes & zero palm pixels!
    assert.equal(getPixel(img, 100, 60)[3], 0, 'no line connecting stroke 1 -> 2');
    assert.equal(getPixel(img, 100, 120)[3], 0, 'no line connecting stroke 2 -> 3');
    assert.equal(getPixel(img, 120, 220)[3], 0, 'palm touch drew nothing');
    assert.equal(getPixel(img, 100, 270)[3], 0, 'no line connecting pen -> mouse');

    const snap = engine.diagnostics.getSnapshot();
    const pen = snap.pointerStats.pen;
    assert.equal(pen.strokes.started, 4);
    assert.equal(pen.strokes.endedNormal, 1);
    assert.equal(pen.strokes.endedInterrupted, 3);
    assert.equal(pen.strokes.interruptReasons['reentrant-down'], 1);
    assert.equal(pen.strokes.interruptReasons['reentrant-down-new-pointer'], 2);
    assert.equal(pen.ignoredDownCount, 1, 'non-primary pen pointerdown ignored without inflating downCount');
    assert.equal(snap.pointerStats.touch.ignoredDownCount, 1, 'palm touch ignored without inflating downCount');
    assert.equal(snap.pointerStats.mouse.strokes.endedNormal, 1);
    assert.equal(engine.history.undoCount, 5);
  } finally {
    h.cleanup();
  }
});

test('6. Pan symmetry, non-primary/right-click rejection, stale pan recovery, and blur/visibility trailing pointerup', () => {
  const h = createEngineHarness({ width: 256, height: 256 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#0284C7');
    engine.setBrushSize(8);

    // (a) Space+drag pan must record symmetric down & up without inflating stroke count or pressure stats
    engine.setSpacePan(true);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 100, clientY: 100, pointerId: 50, pointerType: 'pen', pressure: 0.0 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 120, clientY: 110, pointerId: 50, pointerType: 'pen', pressure: 0.0 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 120, clientY: 110, pointerId: 50, pointerType: 'pen', pressure: 0.0, buttons: 0 })
    );
    engine.setSpacePan(false);

    let pen = engine.diagnostics.getSnapshot().pointerStats.pen;
    assert.equal(pen.downCount, 1);
    assert.equal(pen.upCount, 1, 'pan pointerup recorded symmetrically with pan pointerdown');
    assert.equal(pen.panDownCount, 1);
    assert.equal(pen.panUpCount, 1);
    assert.equal(pen.strokes.started, 0, 'pan must NOT increment stroke count');
    assert.equal(pen.pressure.samples, 0, 'pan must NOT pollute drawing pressure stats');

    // Reset viewport pan back to (0, 0) for easy pixel checks
    engine.viewport = { ...engine.viewport, panX: 0, panY: 0 };

    // (b) Stale pan (missed pointerup) on pointerId=51 must NOT hijack subsequent brush stroke on pointerId=51!
    engine.setTool(TOOLS.PAN);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 50, clientY: 50, pointerId: 51, pointerType: 'mouse', buttons: 1 })
    );
    // Missed pointerup during pan! User switches back to Brush and draws on same pointerId=51
    engine.setTool(TOOLS.BRUSH);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 30, clientY: 40, pointerId: 51, pointerType: 'mouse', pressure: 0.5, buttons: 1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 130, clientY: 40, pointerId: 51, pointerType: 'mouse', pressure: 0.5, buttons: 1 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 130, clientY: 40, pointerId: 51, pointerType: 'mouse', pressure: 0, buttons: 0 })
    );
    assert.equal(engine.getState().isDrawing, false);
    assert.equal(getPixel(engine.getActiveLayerImageData(), 80, 40)[3], 255, 'brush stroke NOT hijacked by stale panState');

    // (c) Non-primary & secondary button (button=2) rejected cleanly for brush AND pan tools
    engine.setTool(TOOLS.PAN);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 80, clientY: 100, pointerId: 59, pointerType: 'mouse', button: 2, buttons: 2 })
    );
    engine.setTool(TOOLS.BRUSH);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 80, clientY: 100, pointerId: 60, pointerType: 'pen', button: 2, buttons: 2 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 80, clientY: 100, pointerId: 61, pointerType: 'mouse', button: 2, buttons: 2 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 80, clientY: 100, pointerId: 62, pointerType: 'pen', isPrimary: false })
    );
    assert.equal(engine.getState().isDrawing, false);
    assert.equal(engine.diagnostics.getSnapshot().pointerStats.mouse.panDownCount, 1, 'right-click in PAN mode must NOT start pan');
    assert.equal(getPixel(engine.getActiveLayerImageData(), 80, 100)[3], 0);

    // (d) window.blur mid-stroke + trailing pointerup on window + untracked UI button pointerup on window
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 30, clientY: 150, pointerId: 70, pointerType: 'pen', pressure: 0.6 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 130, clientY: 150, pointerId: 70, pointerType: 'pen', pressure: 0.6 })
    );
    mockWindow.dispatchEvent({ type: 'blur', bubbles: false });
    assert.equal(engine.getState().isDrawing, false, 'window.blur finalized stroke');

    // Delayed pointerup for pointerId=70 arrives on window
    mockWindow.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 130, clientY: 150, pointerId: 70, pointerType: 'pen', pressure: 0, buttons: 0 })
    );
    // Unrelated UI button click pointerup (untracked pointerId=999) on window must be ignored!
    mockWindow.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 10, clientY: 10, pointerId: 999, pointerType: 'pen', pressure: 0, buttons: 0 })
    );

    // (e) document visibilitychange (hidden=true) mid-stroke + trailing pointerup
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 30, clientY: 200, pointerId: 71, pointerType: 'pen', pressure: 0.7 })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: 130, clientY: 200, pointerId: 71, pointerType: 'pen', pressure: 0.7 })
    );
    mockDocument.hidden = true;
    mockDocument.dispatchEvent({ type: 'visibilitychange', bubbles: false });
    mockDocument.hidden = false;
    assert.equal(engine.getState().isDrawing, false);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 130, clientY: 200, pointerId: 71, pointerType: 'pen', pressure: 0, buttons: 0 })
    );

    pen = engine.diagnostics.getSnapshot().pointerStats.pen;
    assert.equal(pen.downCount, 3, '1 pan + 2 pen strokes (ignored downs excluded)');
    assert.equal(pen.upCount, 3, 'all 3 matched pointerups recorded, untracked window up ignored');
    assert.equal(pen.upAfterInterruptCount, 2);
    assert.equal(pen.ignoredDownCount, 2, 'button-2 + non-primary recorded separately');
    assert.equal(pen.strokes.started, 2);
    assert.equal(pen.strokes.endedInterrupted, 2);
    assert.equal(pen.strokes.interruptReasons['window-blur'], 1);
    assert.equal(pen.strokes.interruptReasons.visibilitychange, 1);
  } finally {
    h.cleanup();
  }
});

test('7. Safari 0.000..0.500 mouse pressure telemetry separates binary fallback from true analog pen pressure', () => {
  const h = createEngineHarness({ width: 256, height: 128 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#334155');
    engine.setBrushSize(12);
    engine.setPressureAffectsSize(true);

    // Reproduce Safari Sidecar real-device sequence: pointerType='mouse', pointerdown pressure=0.0, moves pressure=0.5, pointerup pressure=0.0
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: 30, clientY: 64, pointerId: 1, pointerType: 'mouse', pressure: 0.0 })
    );
    for (let x = 50; x <= 210; x += 20) {
      displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', { clientX: x, clientY: 64, pointerId: 1, pointerType: 'mouse', pressure: 0.5 })
      );
    }
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: 210, clientY: 64, pointerId: 1, pointerType: 'mouse', pressure: 0.0, buttons: 0 })
    );

    const snap = engine.diagnostics.getSnapshot();
    const mouse = snap.pointerStats.mouse;
    assert.equal(mouse.downCount, 1);
    assert.equal(mouse.upCount, 1);
    assert.equal(mouse.pressure.min, 0);
    assert.equal(mouse.pressure.max, 0.5);
    assert.equal(mouse.zeroPressureSamples, 1);
    // Critical distinction: positive pressure never varied -> NOT analog pressure!
    assert.equal(mouse.positivePressure.min, 0.5);
    assert.equal(mouse.positivePressure.max, 0.5);
    assert.equal(mouse.positivePressure.varies, false);
    assert.equal(mouse.analogPressure, false);
    assert.equal(snap.recentStrokes[0].analogPressure, false);

    // Painted line width stayed exact fixed 12px despite pressureAffectsSize=true
    const img = engine.getActiveLayerImageData();
    assert.ok(Math.abs(measureVerticalThickness(img, 120, 64) - 12) <= 1);

    const md = engine.diagnostics.formatMarkdownReport(engine.viewport);
    assert.ok(md.includes('positive only: 0.500..0.500 fixed'), `Markdown must clarify constant positive pressure: ${md}`);
  } finally {
    h.cleanup();
  }
});

test('8. Pixel-exact Undo/Redo & semanticMask consistency across interrupted strokes', () => {
  const h = createEngineHarness({ width: 160, height: 160 });
  try {
    const { engine, displayCanvas } = h;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#2563EB');
    engine.setBrushSize(8);

    const snapshots = [];
    const capture = () => new Uint8ClampedArray(engine.getActiveLayerImageData().data);
    snapshots.push(capture()); // S0: transparent

    // S1: normal stroke
    displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: 20, clientY: 25, pointerId: 1, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 25, pointerId: 1, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointerup', { clientX: 140, clientY: 25, pointerId: 1, pointerType: 'pen', pressure: 0, buttons: 0 }));
    snapshots.push(capture());

    // S2: lostpointercapture + trailing pointerup (must produce ONLY 1 undo step!)
    displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: 20, clientY: 55, pointerId: 2, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 55, pointerId: 2, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('lostpointercapture', { clientX: 140, clientY: 55, pointerId: 2, pointerType: 'pen', buttons: 0 }));
    displayCanvas.dispatchEvent(makePointerEvent('pointerup', { clientX: 140, clientY: 55, pointerId: 2, pointerType: 'pen', pressure: 0, buttons: 0 }));
    snapshots.push(capture());

    // S3: buttons=0 hover lift
    displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: 20, clientY: 85, pointerId: 3, pointerType: 'pen', buttons: 1 }));
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 85, pointerId: 3, pointerType: 'pen', buttons: 1 }));
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 140, pointerId: 3, pointerType: 'pen', buttons: 0, pressure: 0 }));
    snapshots.push(capture());

    // S4 + S5: re-entrant pointerdown on new pointerId commits S4 immediately on pointerdown(5)
    displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: 20, clientY: 115, pointerId: 4, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 115, pointerId: 4, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: 20, clientY: 145, pointerId: 5, pointerType: 'pen' }));
    // At this exact moment, S4 is committed onto drawingCanvas while S5 is still only on strokeCanvas!
    const s4 = capture();
    displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: 140, clientY: 145, pointerId: 5, pointerType: 'pen' }));
    displayCanvas.dispatchEvent(makePointerEvent('pointerup', { clientX: 140, clientY: 145, pointerId: 5, pointerType: 'pen', pressure: 0, buttons: 0 }));
    const s5 = capture();

    assert.equal(engine.history.undoCount, 5);
    const layer = engine.layerStore.getActiveLayer();
    assert.ok(layer.semanticMask.get(80, 145) > 0, 'semantic mask populated on S5');

    // Undo all 5 steps cleanly back to S0
    engine.undo(); // -> S4
    assert.deepEqual(capture(), s4, 'Undo to S4 pixel-exact');
    assert.equal(layer.semanticMask.get(80, 145), 0, 'semantic mask cleared on S5 undo');
    assert.ok(layer.semanticMask.get(80, 115) > 0, 'S4 semantic mask intact');

    engine.undo(); // -> S3
    assert.deepEqual(capture(), snapshots[3], 'Undo to S3 pixel-exact');

    engine.undo(); // -> S2
    assert.deepEqual(capture(), snapshots[2], 'Undo to S2 pixel-exact');

    engine.undo(); // -> S1
    assert.deepEqual(capture(), snapshots[1], 'Undo to S1 pixel-exact');

    engine.undo(); // -> S0
    assert.deepEqual(capture(), snapshots[0], 'Undo to S0 completely transparent');
    assert.equal(layer.semanticMask.hasAnyAssigned(), false, 'semanticMask completely empty at S0');

    // Redo all 5 steps back to S5
    for (let i = 0; i < 5; i += 1) engine.redo();
    assert.deepEqual(capture(), s5, 'Redo 5x matches final S5 pixel-exact');
  } finally {
    h.cleanup();
  }
});

test('9. Standalone PointerDiagnosticsTracker reset & edge resilience', () => {
  const tracker = new PointerDiagnosticsTracker({
    navigatorObj: {
      userAgent: 'Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 Version/27.3.1 Safari/605.1.15',
      platform: 'MacIntel',
      maxTouchPoints: 0,
    },
  });
  assert.equal(tracker.browserInfo.browserName, 'Safari');
  tracker.recordStrokeStart({ strokeId: 1, pointerId: 1, pointerType: 'pen', tool: 'brush' });
  tracker.recordPointerEvent('pointerdown', { pointerType: 'pen', pointerId: 1, pressure: 0.5, isPrimary: true }, { x: 1, y: 2 }, { isDrawing: true, strokeId: 1 });
  tracker.recordStrokeEnd({ strokeId: 1, pointerId: 1, pointerType: 'pen', reason: 'pointerup', interrupted: false, pointCount: 1 });
  assert.equal(tracker.getSnapshot().strokeSummary.endedNormal, 1);

  tracker.reset();
  const snap = tracker.getSnapshot();
  assert.deepEqual(snap.pointerStats, {});
  assert.equal(snap.recentStrokes.length, 0);
  assert.equal(snap.strokeSummary.started, 0);
  assert.equal(snap.ignoredDowns.length, 0);
  assert.ok(tracker.formatMarkdownReport().includes('(unmeasured)'));
});
