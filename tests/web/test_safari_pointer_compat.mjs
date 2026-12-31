/**
 * Runnable Node v24 verification suite proving Safari / WebKit compatibility of
 * `web/tests/pointerTestHelper.js` and production `StrokeSession`,
 * `PointerDiagnosticsTracker`, and `CanvasEngine` under BOTH:
 *   1. Spec-compliant Chrome `PointerEvent` (WebIDL float32 pressure, writable getCoalescedEvents)
 *   2. WebKit / Safari-quirky `PointerEvent` variants:
 *      - Dropping/overriding `pressure` (to 0 or 0.5), `tiltX`/`tiltY` (to 0),
 *        `pointerType` (to '' or 'mouse'), `buttons`, `pointerId`, `isPrimary`
 *      - Truncating fractional `clientX`/`clientY` (`long` MouseEventInit cast)
 *      - Absent, getter-only, non-writable, or throwing `PointerEvent.prototype.getCoalescedEvents`
 *      - Throwing `DOMException('NotFoundError')` on `setPointerCapture`/`releasePointerCapture`
 *
 * Run with:
 *   node --test tests/web/test_safari_pointer_compat.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  makePointerEvent,
  installPointerCaptureMock,
  enqueueTestSuite,
} from '../../web/tests/pointerTestHelper.js';
import { StrokeSession, computeEffectiveSize } from '../../web/src/canvas/stroke.js';
import { PointerDiagnosticsTracker } from '../../web/src/canvas/diagnostics.js';
import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';

// --- Lightweight software Canvas 2D + DOM harness for real CanvasEngine execution in Node ---

class MockImageData {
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

function parseHexColor(color) {
  if (typeof color !== 'string') return [0, 0, 0, 255];
  const m = /^#([0-9a-f]{6})$/i.exec(color.trim());
  if (m) {
    const n = parseInt(m[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255, 255];
  }
  return [0, 0, 0, 255];
}

function blendPixel(dst, idx, sr, sg, sb, sa, op) {
  if (sa <= 0) return;
  if (op === 'destination-out') {
    const keep = 1 - sa / 255;
    const da = Math.round(dst[idx + 3] * keep);
    if (da <= 0) {
      dst[idx] = 0;
      dst[idx + 1] = 0;
      dst[idx + 2] = 0;
      dst[idx + 3] = 0;
    } else {
      dst[idx + 3] = da;
    }
    return;
  }
  // source-over (straight alpha)
  const srcA = sa / 255;
  const dstA = dst[idx + 3] / 255;
  const outA = srcA + dstA * (1 - srcA);
  if (outA <= 0) {
    dst[idx] = 0;
    dst[idx + 1] = 0;
    dst[idx + 2] = 0;
    dst[idx + 3] = 0;
    return;
  }
  dst[idx] = Math.round((sr * srcA + dst[idx] * dstA * (1 - srcA)) / outA);
  dst[idx + 1] = Math.round((sg * srcA + dst[idx + 1] * dstA * (1 - srcA)) / outA);
  dst[idx + 2] = Math.round((sb * srcA + dst[idx + 2] * dstA * (1 - srcA)) / outA);
  dst[idx + 3] = Math.round(outA * 255);
}

class MockCanvasContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.globalCompositeOperation = 'source-over';
    this.globalAlpha = 1.0;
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
    this._path = [];
  }

  _buf() {
    return this.canvas._ensureBuffer();
  }

  save() {
    this._stack.push({
      globalCompositeOperation: this.globalCompositeOperation,
      globalAlpha: this.globalAlpha,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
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

  clearRect(x, y, w, h) {
    const buf = this._buf();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * cw + px) * 4;
        buf[idx] = 0;
        buf[idx + 1] = 0;
        buf[idx + 2] = 0;
        buf[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const buf = this._buf();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [r, g, b, a] = parseHexColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, (py * cw + px) * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }

  strokeRect() {}

  beginPath() {
    this._path = [];
  }

  rect(x, y, w, h) {
    this._path.push({ kind: 'rect', x, y, w, h });
  }

  arc(cx, cy, radius) {
    this._path.push({ kind: 'arc', cx, cy, radius });
  }

  moveTo(x, y) {
    this._path.push({ kind: 'moveTo', x, y });
  }

  lineTo(x, y) {
    this._path.push({ kind: 'lineTo', x, y });
  }

  _paintCircle(cx, cy, radius, rgba) {
    const buf = this._buf();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [r, g, b, a] = rgba;
    const effA = Math.round(a * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(cx - radius - 1));
    const y0 = Math.max(0, Math.floor(cy - radius - 1));
    const x1 = Math.min(cw - 1, Math.ceil(cx + radius + 1));
    const y1 = Math.min(ch - 1, Math.ceil(cy + radius + 1));
    const r2 = radius * radius;
    for (let py = y0; py <= y1; py += 1) {
      const dy = py + 0.5 - cy;
      for (let px = x0; px <= x1; px += 1) {
        const dx = px + 0.5 - cx;
        if (dx * dx + dy * dy <= r2) {
          blendPixel(buf, (py * cw + px) * 4, r, g, b, effA, this.globalCompositeOperation);
        }
      }
    }
  }

  fill() {
    const rgba = parseHexColor(this.fillStyle);
    for (const cmd of this._path) {
      if (cmd.kind === 'arc') {
        this._paintCircle(cmd.cx, cmd.cy, cmd.radius, rgba);
      }
    }
  }

  stroke() {
    const rgba = parseHexColor(this.strokeStyle);
    const radius = Math.max(0.5, this.lineWidth / 2);
    let cur = null;
    for (const cmd of this._path) {
      if (cmd.kind === 'moveTo') {
        cur = { x: cmd.x, y: cmd.y };
      } else if (cmd.kind === 'lineTo' && cur) {
        const dx = cmd.x - cur.x;
        const dy = cmd.y - cur.y;
        const dist = Math.hypot(dx, dy);
        const steps = Math.max(1, Math.ceil(dist * 2));
        for (let i = 0; i <= steps; i += 1) {
          const t = i / steps;
          this._paintCircle(cur.x + dx * t, cur.y + dy * t, radius, rgba);
        }
        cur = { x: cmd.x, y: cmd.y };
      }
    }
  }

  drawImage(source, dx = 0, dy = 0) {
    if (!source || typeof source._ensureBuffer !== 'function') return;
    const srcBuf = source._ensureBuffer();
    const dstBuf = this._buf();
    const sw = source.width;
    const sh = source.height;
    const dw = this.canvas.width;
    const dh = this.canvas.height;
    const ox = Math.round(dx);
    const oy = Math.round(dy);
    for (let y = 0; y < sh; y += 1) {
      const ty = y + oy;
      if (ty < 0 || ty >= dh) continue;
      for (let x = 0; x < sw; x += 1) {
        const tx = x + ox;
        if (tx < 0 || tx >= dw) continue;
        const sIdx = (y * sw + x) * 4;
        const sa = Math.round(srcBuf[sIdx + 3] * this.globalAlpha);
        if (sa === 0) continue;
        blendPixel(
          dstBuf,
          (ty * dw + tx) * 4,
          srcBuf[sIdx],
          srcBuf[sIdx + 1],
          srcBuf[sIdx + 2],
          sa,
          this.globalCompositeOperation
        );
      }
    }
  }

  getImageData(sx, sy, sw, sh) {
    const buf = this._buf();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const out = new Uint8ClampedArray(sw * sh * 4);
    for (let row = 0; row < sh; row += 1) {
      const y = sy + row;
      if (y < 0 || y >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const x = sx + col;
        if (x < 0 || x >= cw) continue;
        const srcIdx = (y * cw + x) * 4;
        const dstIdx = (row * sw + col) * 4;
        out[dstIdx] = buf[srcIdx];
        out[dstIdx + 1] = buf[srcIdx + 1];
        out[dstIdx + 2] = buf[srcIdx + 2];
        out[dstIdx + 3] = buf[srcIdx + 3];
      }
    }
    return new MockImageData(out, sw, sh);
  }

  putImageData(imageData, dx, dy) {
    const buf = this._buf();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = imageData.data;
    const sw = imageData.width;
    const sh = imageData.height;
    for (let row = 0; row < sh; row += 1) {
      const y = dy + row;
      if (y < 0 || y >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const x = dx + col;
        if (x < 0 || x >= cw) continue;
        const srcIdx = (row * sw + col) * 4;
        const dstIdx = (y * cw + x) * 4;
        buf[dstIdx] = src[srcIdx];
        buf[dstIdx + 1] = src[srcIdx + 1];
        buf[dstIdx + 2] = src[srcIdx + 2];
        buf[dstIdx + 3] = src[srcIdx + 3];
      }
    }
  }
}

class MockElement extends EventTarget {
  constructor(tagName, { rect = { left: 17.5, top: 23.25, width: 400, height: 320 } } = {}) {
    super();
    this.tagName = tagName.toUpperCase();
    this.style = {};
    this._rect = rect;
    this.clientWidth = rect.width;
    this.clientHeight = rect.height;
  }

  getBoundingClientRect() {
    return { ...this._rect };
  }
}

// Simulate Safari/WebKit rejecting setPointerCapture/releasePointerCapture with NotFoundError
// on synthetic pointerIds, with non-writable prototype methods to verify installPointerCaptureMock.
Object.defineProperties(MockElement.prototype, {
  setPointerCapture: {
    configurable: true,
    writable: false,
    value(pointerId) {
      throw new DOMException(
        `No active pointer with the given id (${pointerId}) is found.`,
        'NotFoundError'
      );
    },
  },
  releasePointerCapture: {
    configurable: true,
    writable: false,
    value(pointerId) {
      throw new DOMException(
        `No active pointer with the given id (${pointerId}) is found.`,
        'NotFoundError'
      );
    },
  },
  hasPointerCapture: {
    configurable: true,
    writable: false,
    value() {
      return false;
    },
  },
});

class MockCanvas extends MockElement {
  constructor(options = {}) {
    super('canvas', options);
    this._width = 300;
    this._height = 150;
    this._pixels = null;
    this._ctx = null;
  }

  get width() {
    return this._width;
  }
  set width(v) {
    this._width = Math.max(0, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() {
    return this._height;
  }
  set height(v) {
    this._height = Math.max(0, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  _ensureBuffer() {
    if (!this._pixels || this._pixels.length !== this._width * this._height * 4) {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    }
    return this._pixels;
  }

  getContext() {
    if (!this._ctx) {
      this._ctx = new MockCanvasContext2D(this);
    }
    return this._ctx;
  }
}

function getPixel(img, x, y) {
  const idx = (y * img.width + x) * 4;
  return [img.data[idx], img.data[idx + 1], img.data[idx + 2], img.data[idx + 3]];
}

// --- Simulated Chrome & WebKit/Safari PointerEvent constructors ---

class ChromeSpecPointerEvent extends Event {
  constructor(type, init = {}) {
    super(type, { bubbles: Boolean(init.bubbles), cancelable: Boolean(init.cancelable) });
    this._init = {
      pointerId: init.pointerId ?? 0,
      pointerType: init.pointerType ?? '',
      isPrimary: Boolean(init.isPrimary),
      clientX: Number(init.clientX ?? 0),
      clientY: Number(init.clientY ?? 0),
      // WebIDL `float pressure` uses 32-bit IEEE 754 rounding in Chrome!
      pressure: Math.fround(Number(init.pressure ?? 0)),
      tiltX: Math.trunc(Number(init.tiltX ?? 0)),
      tiltY: Math.trunc(Number(init.tiltY ?? 0)),
      twist: Math.trunc(Number(init.twist ?? 0)),
      button: Math.trunc(Number(init.button ?? 0)),
      buttons: Math.trunc(Number(init.buttons ?? 0)),
    };
  }
  get pointerId() { return this._init.pointerId; }
  get pointerType() { return this._init.pointerType; }
  get isPrimary() { return this._init.isPrimary; }
  get clientX() { return this._init.clientX; }
  get clientY() { return this._init.clientY; }
  get pressure() { return this._init.pressure; }
  get tiltX() { return this._init.tiltX; }
  get tiltY() { return this._init.tiltY; }
  get twist() { return this._init.twist; }
  get button() { return this._init.button; }
  get buttons() { return this._init.buttons; }
  getCoalescedEvents() {
    return [];
  }
}

/**
 * WebKit / Safari-quirky PointerEvent (Variant A):
 * - Drops requested `pressure` (normalizes to 0.5 when buttons>0, 0 when buttons===0)
 * - Drops `tiltX`, `tiltY`, `twist` (always 0)
 * - Drops `pointerType` (always 'mouse')
 * - Drops `pointerId` (always 1), `isPrimary` (always false), `buttons` (always 0)
 * - Truncates fractional `clientX`/`clientY` via Math.trunc (`long` MouseEventInit cast)
 * - Defines `getCoalescedEvents` as a getter-only prototype property (throws TypeError on bare assignment!)
 */
class WebKitQuirkyPointerEvent extends Event {
  constructor(type, init = {}) {
    super(type, { bubbles: Boolean(init.bubbles), cancelable: Boolean(init.cancelable) });
    this._rawButtons = Number(init.buttons ?? 0);
    this._clientX = Math.trunc(Number(init.clientX ?? 0));
    this._clientY = Math.trunc(Number(init.clientY ?? 0));
  }
  get pointerId() { return 1; }
  get pointerType() { return 'mouse'; }
  get isPrimary() { return false; }
  get clientX() { return this._clientX; }
  get clientY() { return this._clientY; }
  get pressure() { return this._rawButtons > 0 ? 0.5 : 0; }
  get tiltX() { return 0; }
  get tiltY() { return 0; }
  get twist() { return 0; }
  get button() { return 0; }
  get buttons() { return 0; }
  get getCoalescedEvents() {
    return () => [];
  }
}

/**
 * WebKit / Safari-quirky PointerEvent (Variant B):
 * - Resets `pressure` to 0 unconditionally (even on active pointerdown/pointermove)
 * - Resets `pointerType` to '' (empty string)
 * - `getCoalescedEvents` is completely absent (undefined)
 */
class WebKitZeroPressureNoCoalescedPointerEvent extends Event {
  constructor(type, init = {}) {
    super(type, { bubbles: Boolean(init.bubbles), cancelable: Boolean(init.cancelable) });
    this._clientX = Math.trunc(Number(init.clientX ?? 0));
    this._clientY = Math.trunc(Number(init.clientY ?? 0));
  }
  get pointerId() { return 0; }
  get pointerType() { return ''; }
  get isPrimary() { return false; }
  get clientX() { return this._clientX; }
  get clientY() { return this._clientY; }
  get pressure() { return 0; }
  get tiltX() { return 0; }
  get tiltY() { return 0; }
  get twist() { return 0; }
  get button() { return 0; }
  get buttons() { return 0; }
}

/**
 * WebKit / Safari-quirky PointerEvent (Variant C):
 * - Non-writable `getCoalescedEvents` method that throws InvalidStateError when called on synthetic events
 */
class WebKitThrowingCoalescedPointerEvent extends WebKitZeroPressureNoCoalescedPointerEvent {}
Object.defineProperty(WebKitThrowingCoalescedPointerEvent.prototype, 'getCoalescedEvents', {
  configurable: true,
  writable: false,
  value() {
    throw new DOMException('Cannot read coalesced events on synthetic event.', 'InvalidStateError');
  },
});

const PROFILES = [
  { name: 'Chrome spec-compliant PointerEvent', Ctor: ChromeSpecPointerEvent },
  { name: 'WebKit/Safari quirky PointerEvent (0/0.5 pressure, mouse type, getter-only coalesced, trunc coords)', Ctor: WebKitQuirkyPointerEvent },
  { name: 'WebKit/Safari zero-pressure PointerEvent (0 pressure, empty type, absent getCoalescedEvents)', Ctor: WebKitZeroPressureNoCoalescedPointerEvent },
  { name: 'WebKit/Safari non-writable throwing getCoalescedEvents PointerEvent', Ctor: WebKitThrowingCoalescedPointerEvent },
];

function withDomAndPointerEvent(PointerEventCtor, fn) {
  const prev = {
    PointerEvent: globalThis.PointerEvent,
    ImageData: globalThis.ImageData,
    document: globalThis.document,
    window: globalThis.window,
    requestAnimationFrame: globalThis.requestAnimationFrame,
  };

  const mockWindow = new EventTarget();
  mockWindow.devicePixelRatio = 2;
  const mockDocument = new EventTarget();
  mockDocument.hidden = false;
  mockDocument.createElement = (tag) => (tag === 'canvas' ? new MockCanvas() : new MockElement(tag));

  globalThis.PointerEvent = PointerEventCtor;
  globalThis.ImageData = MockImageData;
  globalThis.document = mockDocument;
  globalThis.window = mockWindow;
  globalThis.requestAnimationFrame = (cb) => {
    cb(0);
    return 1;
  };

  try {
    return fn({ mockWindow, mockDocument });
  } finally {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function createHeadlessEngine({ width = 160, height = 160, dpr = 2 } = {}) {
  const vpEl = new MockElement('div', { rect: { left: 17.5, top: 23.25, width: 400, height: 320 } });
  const displayCanvas = new MockCanvas({ rect: { left: 17.5, top: 23.25, width: 400, height: 320 } });
  let currentDpr = dpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => currentDpr,
  });
  return {
    engine,
    vpEl,
    displayCanvas,
    setDpr(next) {
      currentDpr = next;
    },
    cleanup() {
      engine.destroy();
    },
  };
}

// --- Test Suite ---

test('Demonstrate bare WebKit PointerEvent bugs that makePointerEvent must fix', () => {
  const rawA = new WebKitQuirkyPointerEvent('pointerdown', {
    pointerType: 'pen',
    pressure: 0.25,
    tiltX: -12,
    tiltY: 8,
    pointerId: 10,
    isPrimary: true,
    clientX: 123.75,
    clientY: 87.5,
    buttons: 1,
  });
  assert.equal(rawA.pointerType, 'mouse', 'raw WebKit drops pointerType');
  assert.equal(rawA.pressure, 0.5, 'raw WebKit overrides pressure 0.25 -> 0.5');
  assert.equal(rawA.tiltX, 0, 'raw WebKit drops tiltX');
  assert.equal(rawA.clientX, 123, 'raw WebKit truncates fractional clientX');
  assert.throws(
    () => {
      rawA.getCoalescedEvents = () => [];
    },
    TypeError,
    'bare assignment to getter-only getCoalescedEvents throws TypeError in strict mode'
  );

  const rawC = new WebKitThrowingCoalescedPointerEvent('pointermove', { buttons: 1 });
  assert.throws(
    () => {
      rawC.getCoalescedEvents = () => [];
    },
    TypeError,
    'bare assignment to non-writable getCoalescedEvents throws TypeError in strict mode'
  );
});

for (const profile of PROFILES) {
  test(`[${profile.name}] makePointerEvent enforces all init fields & strict-safe getCoalescedEvents`, () => {
    withDomAndPointerEvent(profile.Ctor, () => {
      const midEv = makePointerEvent('pointermove', {
        clientX: 141.375,
        clientY: 92.625,
        pointerId: 10,
        pointerType: 'pen',
        isPrimary: true,
        pressure: 0.65,
        tiltX: 5,
        tiltY: 16,
        twist: 33,
        button: 0,
        buttons: 1,
      });
      const mainEv = makePointerEvent('pointermove', {
        clientX: 205.875,
        clientY: 51.125,
        pointerId: 10,
        pointerType: 'pen',
        isPrimary: true,
        pressure: 0.9,
        tiltX: 18,
        tiltY: 22,
        twist: 45,
        button: 0,
        buttons: 1,
        coalesced: [midEv],
      });

      assert.equal(mainEv.pointerType, 'pen');
      assert.equal(mainEv.pressure, 0.9);
      assert.equal(mainEv.tiltX, 18);
      assert.equal(mainEv.tiltY, 22);
      assert.equal(mainEv.twist, 45);
      assert.equal(mainEv.button, 0);
      assert.equal(mainEv.buttons, 1);
      assert.equal(mainEv.pointerId, 10);
      assert.equal(mainEv.isPrimary, true);
      assert.equal(mainEv.clientX, 205.875);
      assert.equal(mainEv.clientY, 51.125);
      assert.equal(typeof mainEv.getCoalescedEvents, 'function');
      assert.deepEqual(mainEv.getCoalescedEvents(), [midEv]);
      assert.equal(midEv.pressure, 0.65);
      assert.equal(midEv.clientX, 141.375);

      const upEv = makePointerEvent('pointerup', {
        clientX: 205.875,
        clientY: 51.125,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0,
      });
      assert.equal(upEv.buttons, 0, 'pointerup defaults buttons to 0');
      assert.equal(upEv.pressure, 0);
    });
  });

  test(`[${profile.name}] CanvasEngine Test #5 & #5b: coalesced pen stroke, Chrome variable pressure, Safari Sidecar mouse fixed width & diagnostics`, () => {
    withDomAndPointerEvent(profile.Ctor, () => {
      const { engine, displayCanvas, cleanup } = createHeadlessEngine({ width: 160, height: 160 });
      try {
        engine.setTool(TOOLS.BRUSH);
        engine.setBrushColor('#3B82F6');
        engine.setBrushSize(24);
        engine.setBrushOpacity(1.0);
        engine.setPressureAffectsSize(true);

        // 1. Chrome-style pen stroke with getCoalescedEvents & varying pressure/tilt
        const p0 = engine.canvasToScreen(24, 40);
        const pMid = engine.canvasToScreen(80, 68);
        const pEnd = engine.canvasToScreen(136, 40);

        displayCanvas.dispatchEvent(
          makePointerEvent('pointerdown', {
            clientX: p0.clientX,
            clientY: p0.clientY,
            pointerId: 10,
            pointerType: 'pen',
            pressure: 0.1,
            tiltX: -12,
            tiltY: 8,
            buttons: 1,
          })
        );

        const coalescedList = [
          makePointerEvent('pointermove', {
            clientX: pMid.clientX,
            clientY: pMid.clientY,
            pointerId: 10,
            pointerType: 'pen',
            pressure: 0.55,
            tiltX: 5,
            tiltY: 16,
            buttons: 1,
          }),
          makePointerEvent('pointermove', {
            clientX: pEnd.clientX,
            clientY: pEnd.clientY,
            pointerId: 10,
            pointerType: 'pen',
            pressure: 1.0,
            tiltX: 18,
            tiltY: 22,
            buttons: 1,
          }),
        ];

        displayCanvas.dispatchEvent(
          makePointerEvent('pointermove', {
            clientX: pEnd.clientX,
            clientY: pEnd.clientY,
            pointerId: 10,
            pointerType: 'pen',
            pressure: 1.0,
            tiltX: 18,
            tiltY: 22,
            buttons: 1,
            coalesced: coalescedList,
          })
        );

        displayCanvas.dispatchEvent(
          makePointerEvent('pointerup', {
            clientX: pEnd.clientX,
            clientY: pEnd.clientY,
            pointerId: 10,
            pointerType: 'pen',
            pressure: 0,
            tiltX: 18,
            tiltY: 22,
            buttons: 0,
          })
        );

        // 2. Safari-style Sidecar mouse input (constant 0.5 down/move -> 0 up) WITH pressureAffectsSize=true
        const m0 = engine.canvasToScreen(24, 120);
        const mMid = engine.canvasToScreen(80, 120);
        const mEnd = engine.canvasToScreen(136, 120);

        displayCanvas.dispatchEvent(
          makePointerEvent('pointerdown', {
            clientX: m0.clientX,
            clientY: m0.clientY,
            pointerId: 2,
            pointerType: 'mouse',
            pressure: 0.5,
            tiltX: 0,
            tiltY: 0,
            buttons: 1,
          })
        );
        displayCanvas.dispatchEvent(
          makePointerEvent('pointermove', {
            clientX: mMid.clientX,
            clientY: mMid.clientY,
            pointerId: 2,
            pointerType: 'mouse',
            pressure: 0.5,
            tiltX: 0,
            tiltY: 0,
            buttons: 1,
          })
        );
        displayCanvas.dispatchEvent(
          makePointerEvent('pointermove', {
            clientX: mEnd.clientX,
            clientY: mEnd.clientY,
            pointerId: 2,
            pointerType: 'mouse',
            pressure: 0.5,
            tiltX: 0,
            tiltY: 0,
            buttons: 1,
          })
        );
        displayCanvas.dispatchEvent(
          makePointerEvent('pointerup', {
            clientX: mEnd.clientX,
            clientY: mEnd.clientY,
            pointerId: 2,
            pointerType: 'mouse',
            pressure: 0,
            tiltX: 0,
            tiltY: 0,
            buttons: 0,
          })
        );

        const img = engine.getActiveLayerImageData();

        // Coalesced midpoint (80, 68) MUST be painted
        assert.ok(getPixel(img, 80, 68)[3] > 200, 'coalesced intermediate point (80, 68) painted');

        // Chrome-style pen modulates width: pressure=0.1 => 7.8px (9px offset transparent), pressure=1.0 => 24px (9px offset painted)
        assert.equal(getPixel(img, 24, 40)[3], 255, 'light pen start center painted');
        assert.equal(getPixel(img, 24, 49)[3], 0, 'light pen start narrow (9px offset transparent)');
        assert.equal(getPixel(img, 136, 40)[3], 255, 'heavy pen end center painted');
        assert.equal(getPixel(img, 136, 49)[3], 255, 'heavy pen end full 24px wide (9px offset painted)');

        // Safari-style Sidecar mouse keeps exact fixed 24px width even when pressureAffectsSize=true
        for (const x of [24, 80, 136]) {
          assert.equal(getPixel(img, x, 120)[3], 255, `mouse center painted at x=${x}`);
          assert.equal(getPixel(img, x, 129)[3], 255, `mouse keeps exact fixed 24px width at x=${x}`);
        }

        // Diagnostics telemetry matches expected pen variation and constant mouse
        const snap = engine.diagnostics.getSnapshot();
        assert.ok(snap.pointerStats.pen, 'pen stats recorded');
        assert.equal(snap.pointerStats.pen.pressure.varies, true, 'pen pressure variation detected');
        assert.equal(snap.pointerStats.pen.tiltX.varies, true, 'pen tiltX variation detected');
        assert.equal(snap.pointerStats.pen.tiltY.varies, true, 'pen tiltY variation detected');
        assert.equal(snap.pointerStats.pen.maxCoalesced, 2, 'maxCoalesced === 2');

        assert.ok(snap.pointerStats.mouse, 'mouse stats recorded');
        assert.ok(Math.abs(snap.pointerStats.mouse.pressure.min - 0.5) < 1e-6, 'mouse pressure min stays 0.5');
        assert.ok(Math.abs(snap.pointerStats.mouse.pressure.max - 0.5) < 1e-6, 'mouse pressure max stays 0.5');
        assert.equal(snap.pointerStats.mouse.pressure.varies, false, 'mouse pointerup=0 does not mark varies=true');
        assert.equal(snap.pointerStats.mouse.tiltX.varies, false, 'mouse tiltX stays 0');
        assert.equal(snap.pointerStats.mouse.tiltY.varies, false, 'mouse tiltY stays 0');

        // NotFoundError thrown by MockElement.prototype.setPointerCapture never records an interruption
        assert.equal(snap.interruptions.length, 0, 'NotFoundError on setPointerCapture must not log interruption');
      } finally {
        cleanup();
      }
    });
  });

  test(`[${profile.name}] CanvasEngine Test #11: light pen lift (pressure=0) avoids tail blob & NotFoundError/sync lostpointercapture safe`, () => {
    withDomAndPointerEvent(profile.Ctor, () => {
      const { engine, displayCanvas, cleanup } = createHeadlessEngine({ width: 160, height: 120 });
      try {
        engine.setTool(TOOLS.BRUSH);
        engine.setBrushColor('#1D4ED8');
        engine.setBrushSize(24);
        engine.setPressureAffectsSize(true);

        let setCaptureThrew = false;
        let captureReleased = false;
        const restoreCapture = installPointerCaptureMock(displayCanvas, {
          setPointerCapture: (pid) => {
            setCaptureThrew = true;
            throw new DOMException(`No active pointer (${pid})`, 'NotFoundError');
          },
          hasPointerCapture: () => true,
          releasePointerCapture: (pid) => {
            captureReleased = true;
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
          },
        });

        try {
          const p0 = engine.canvasToScreen(30, 60);
          const p1 = engine.canvasToScreen(90, 60);
          const pLift = engine.canvasToScreen(94, 60);

          displayCanvas.dispatchEvent(
            makePointerEvent('pointerdown', {
              clientX: p0.clientX,
              clientY: p0.clientY,
              pointerId: 77,
              pointerType: 'pen',
              pressure: 0.1,
              buttons: 1,
            })
          );
          displayCanvas.dispatchEvent(
            makePointerEvent('pointermove', {
              clientX: p1.clientX,
              clientY: p1.clientY,
              pointerId: 77,
              pointerType: 'pen',
              pressure: 0.1,
              buttons: 1,
            })
          );
          displayCanvas.dispatchEvent(
            makePointerEvent('pointerup', {
              clientX: pLift.clientX,
              clientY: pLift.clientY,
              pointerId: 77,
              pointerType: 'pen',
              pressure: 0,
              buttons: 0,
            })
          );

          const img = engine.getActiveLayerImageData();
          assert.equal(getPixel(img, 94, 60)[3], 255, 'light pen lift center painted');
          assert.equal(getPixel(img, 94, 69)[3], 0, 'no full-size 24px tail blob on pressure=0 lift');
          assert.equal(setCaptureThrew, true, 'setPointerCapture threw NotFoundError and was handled safely');
          assert.equal(captureReleased, true, 'releasePointerCapture executed');
          assert.equal(engine.diagnostics.getSnapshot().interruptions.length, 0, 'zero spurious interruptions');
        } finally {
          restoreCapture();
        }
      } finally {
        cleanup();
      }
    });
  });

  test(`[${profile.name}] Sub-pixel zoomed/panned/DPR coordinate alignment survives WebKit clientX/clientY truncation`, () => {
    withDomAndPointerEvent(profile.Ctor, () => {
      const { engine, displayCanvas, setDpr, cleanup } = createHeadlessEngine({
        width: 200,
        height: 150,
        dpr: 2,
      });
      try {
        engine.setZoom(2.5, 180, 140);
        engine.panBy(47.3, -33.7);
        setDpr(1);
        engine.syncViewportSize('sidecar-1', { viewportWidth: 520, viewportHeight: 380, dpr: 1 });
        setDpr(2);
        engine.syncViewportSize('sidecar-2', { viewportWidth: 480, viewportHeight: 340, dpr: 2 });

        engine.setTool(TOOLS.BRUSH);
        engine.setBrushColor('#DC2626');
        engine.setBrushSize(4);

        const target = engine.canvasToScreen(123.5, 87.5);
        displayCanvas.dispatchEvent(
          makePointerEvent('pointerdown', {
            clientX: target.clientX,
            clientY: target.clientY,
            pointerId: 5,
            pointerType: 'pen',
            pressure: 0.5,
            buttons: 1,
          })
        );
        displayCanvas.dispatchEvent(
          makePointerEvent('pointerup', {
            clientX: target.clientX,
            clientY: target.clientY,
            pointerId: 5,
            pointerType: 'pen',
            pressure: 0,
            buttons: 0,
          })
        );

        const img = engine.getActiveLayerImageData();
        const [r, g, b, a] = getPixel(img, 123, 87);
        assert.deepEqual([r, g, b, a], [220, 38, 38, 255], 'exact pixel (123, 87) painted after zoom/pan/DPR');
        assert.equal(getPixel(img, 123, 60)[3], 0, 'distant pixel untouched');
      } finally {
        cleanup();
      }
    });
  });
}

test('StrokeSession & computeEffectiveSize direct checks: fixed widths (5, 12, 20 px) & variable pen pressure', () => {
  for (const baseSize of [5, 12, 20]) {
    assert.equal(
      computeEffectiveSize({ baseSize, pressure: 0.5, pointerType: 'pen', pressureAffectsSize: false }),
      baseSize
    );
    assert.equal(
      computeEffectiveSize({ baseSize, pressure: 0.5, pointerType: 'mouse', pressureAffectsSize: true }),
      baseSize
    );
    assert.equal(
      computeEffectiveSize({ baseSize, pressure: 0, pointerType: 'pen', pressureAffectsSize: true }),
      baseSize
    );
  }

  // Direct StrokeSession pixel width check
  const canvas = new MockCanvas();
  canvas.width = 120;
  canvas.height = 80;
  const ctx = canvas.getContext('2d');
  const session = new StrokeSession({
    tool: TOOLS.BRUSH,
    color: '#0000FF',
    opacity: 1.0,
    baseSize: 20,
    pressureAffectsSize: true,
    pointerId: 1,
    pointerType: 'pen',
  });
  const p1 = session.addPoint(ctx, { x: 20, y: 40, pressure: 0.06, pointerType: 'pen' });
  const p2 = session.addPoint(ctx, { x: 60, y: 40, pressure: 0.44, pointerType: 'pen' });
  const p3 = session.addPoint(ctx, { x: 100, y: 40, pressure: 0.7, pointerType: 'pen' });
  const pLift = session.addPoint(ctx, { x: 102, y: 40, pressure: 0, pointerType: 'pen', isLift: true });

  assert.ok(p1.size < p2.size && p2.size < p3.size, 'pen pressure 0.06 < 0.44 < 0.70 widens stroke smoothly');
  assert.equal(pLift.size, p3.size, 'lift with pressure=0 retains previous size without tail blob');

  // Direct PointerDiagnosticsTracker check for Safari-style mouse sequence (0.5 down/move -> 0 up)
  const diag = new PointerDiagnosticsTracker({
    navigatorObj: {
      userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.3.1 Safari/605.1.15',
      platform: 'MacIntel',
      maxTouchPoints: 0,
    },
  });
  assert.equal(diag.browserInfo.browserName, 'Safari');
  diag.recordPointerEvent('pointerdown', { pointerType: 'mouse', pressure: 0.5, tiltX: 0, tiltY: 0, pointerId: 1, buttons: 1 }, { x: 10, y: 10 }, { isDrawing: true });
  diag.recordPointerEvent('pointermove', { pointerType: 'mouse', pressure: 0.5, tiltX: 0, tiltY: 0, pointerId: 1, buttons: 1 }, { x: 20, y: 10 }, { isDrawing: true });
  diag.recordPointerEvent('pointerup', { pointerType: 'mouse', pressure: 0, tiltX: 0, tiltY: 0, pointerId: 1, buttons: 0 }, { x: 20, y: 10 }, { isDrawing: false });
  const snap = diag.getSnapshot();
  assert.equal(snap.pointerStats.mouse.pressure.min, 0.5);
  assert.equal(snap.pointerStats.mouse.pressure.max, 0.5);
  assert.equal(snap.pointerStats.mouse.pressure.varies, false);
});

test('enqueueTestSuite serializes async test suites strictly without interleaving window events', async () => {
  const order = [];
  const p1 = enqueueTestSuite(async () => {
    order.push('suite1:start');
    await new Promise((r) => setTimeout(r, 25));
    order.push('suite1:end');
  });
  const p2 = enqueueTestSuite(async () => {
    order.push('suite2:start');
    await new Promise((r) => setTimeout(r, 10));
    order.push('suite2:end');
  });
  await Promise.all([p1, p2]);
  assert.deepEqual(order, ['suite1:start', 'suite1:end', 'suite2:start', 'suite2:end']);
});
