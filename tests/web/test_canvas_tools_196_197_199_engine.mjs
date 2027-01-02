/**
 * Comprehensive CanvasEngine integration tests for:
 * - Issue #196: Shape Tool (Rectangle, Ellipse, Polygon; fill / fill_stroke / stroke)
 * - Issue #197: Blur Brush (unified committed+drawing, zero palette/semanticMask mutation)
 * - Issue #199: Liquify / Warp Brush (unified committed+drawing + lockstep semanticMask)
 *
 * Uses a real pixel-backed RGBA software 2D canvas + real RFC 2083 8-bit straight-alpha
 * RGBA PNG encoder/decoder (via node:zlib) so every viewport transform, live preview call,
 * selection clip, unified composite, semanticMask sync, exportLayerApiInput() payload,
 * stale editRevision rejection, cancel/interrupt path, and 1-step Undo/Redo is verified
 * at exact pixel and byte level.
 *
 * Run with: node --test tests/web/test_canvas_tools_196_197_199_engine.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';

import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import { canvasRectToScreenRect } from '../../web/src/canvas/coordinates.js';

// =============================================================================
// Real 8-bit Straight-Alpha RGBA PNG Codec (for exportLayerApiInput() readback)
// =============================================================================

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(typeStr, dataBuf) {
  const typeBuf = Buffer.from(typeStr, 'ascii');
  const lenBuf = Buffer.alloc(4);
  lenBuf.writeUInt32BE(dataBuf.length, 0);
  const crcInput = Buffer.concat([typeBuf, dataBuf]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([lenBuf, typeBuf, dataBuf, crcBuf]);
}

function encodeRgbaToPngBase64(rgba, width, height) {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const rowStride = width * 4;
  const raw = Buffer.alloc((rowStride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const dstOff = y * (rowStride + 1);
    raw[dstOff] = 0;
    const srcOff = y * rowStride;
    for (let i = 0; i < rowStride; i += 1) {
      raw[dstOff + 1 + i] = rgba[srcOff + i];
    }
  }
  const idat = zlib.deflateSync(raw);
  const pngBuf = Buffer.concat([
    sig,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]);
  return pngBuf.toString('base64');
}

function decodePngBase64(pngBase64) {
  const rawB64 = pngBase64.startsWith('data:image/png;base64,')
    ? pngBase64.slice('data:image/png;base64,'.length)
    : pngBase64;
  const buf = Buffer.from(rawB64, 'base64');
  let offset = 8;
  let width = 0;
  let height = 0;
  const idatChunks = [];
  while (offset < buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const data = buf.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const inflated = zlib.inflateSync(Buffer.concat(idatChunks));
  const rowStride = width * 4;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * (rowStride + 1) + 1;
    const dstOff = y * rowStride;
    for (let i = 0; i < rowStride; i += 1) {
      pixels[dstOff + i] = inflated[srcOff + i];
    }
  }
  return { width, height, data: pixels };
}

// =============================================================================
// Pixel-Backed Software 2D Canvas + Minimal Headless DOM Harness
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
    this._rect = { left: 0, top: 0, width: 800, height: 600 };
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
  toDataURL() {
    return `data:image/png;base64,${encodeRgbaToPngBase64(this._pixels, this._width, this._height)}`;
  }
}

function createHarness({ width = 96, height = 96, viewportWidth = 800, viewportHeight = 600 } = {}) {
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const prevRaf = globalThis.requestAnimationFrame;

  const mockWindow = new MockEventTarget();
  mockWindow.devicePixelRatio = 1;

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
  displayCanvas._rect = { left: 20, top: 30, width: viewportWidth, height: viewportHeight };
  const viewportElement = {
    clientWidth: viewportWidth,
    clientHeight: viewportHeight,
    getBoundingClientRect: () => ({
      left: 20,
      top: 30,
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

  function pointerCancel(cx, cy, opts = {}) {
    const ev = makePointerEvent('pointercancel', cx, cy, opts);
    displayCanvas.dispatchEvent(ev);
    return ev;
  }

  function dblClick() {
    const ev = {
      type: 'dblclick',
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
    displayCanvas.dispatchEvent(ev);
    return ev;
  }

  function keyDown(key, opts = {}) {
    const ev = {
      type: 'keydown',
      key,
      metaKey: Boolean(opts.metaKey),
      ctrlKey: Boolean(opts.ctrlKey),
      altKey: Boolean(opts.altKey),
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
    mockWindow.dispatchEvent(ev);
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

  function createSolidPreviewCanvas(r, g, b, a = 255) {
    const c = new SoftCanvas(width, height);
    for (let i = 0; i < c._pixels.length; i += 4) {
      c._pixels[i] = r;
      c._pixels[i + 1] = g;
      c._pixels[i + 2] = b;
      c._pixels[i + 3] = a;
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
    mockDocument,
    pointerDown,
    pointerMove,
    pointerUp,
    pointerCancel,
    dblClick,
    keyDown,
    createSelectionMask,
    createSolidPreviewCanvas,
    cleanup,
  };
}

function getPixel(imgData, x, y) {
  const p = (y * imgData.width + x) * 4;
  return [imgData.data[p], imgData.data[p + 1], imgData.data[p + 2], imgData.data[p + 3]];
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

// =============================================================================
// 1. Exports, Defaults, Clamping, and Persistent State
// =============================================================================

test('TOOLS exports SHAPE/BLUR/LIQUIFY and CanvasEngine enforces defaults, clamping, and persistence', () => {
  const h = createHarness();
  try {
    const { engine } = h;
    assert.equal(TOOLS.SHAPE, 'shape');
    assert.equal(TOOLS.BLUR, 'blur');
    assert.equal(TOOLS.LIQUIFY, 'liquify');

    const init = engine.getState();
    assert.equal(init.shapeType, 'rect');
    assert.equal(init.shapePaintMode, 'fill');
    assert.equal(init.shapeStrokeWidth, 4);
    assert.equal(init.shapeStrokeColor, '#1f2937');
    assert.equal(init.hasActiveShapeDraft, false);
    assert.equal(init.brushSize, 12);
    assert.equal(init.blurSize, 12);
    assert.equal(init.blurStrength, 0.35);
    assert.equal(init.liquifySize, 12);
    assert.equal(init.liquifyStrength, 0.6);

    // Shape setters + clamping + invalid fallback
    engine.setShapeType('ellipse');
    engine.setShapeType('not-a-shape');
    assert.equal(engine.getState().shapeType, 'ellipse');

    engine.setShapePaintMode('fill_stroke');
    engine.setShapePaintMode('bogus');
    assert.equal(engine.getState().shapePaintMode, 'fill_stroke');

    engine.setShapeStrokeWidth(0);
    assert.equal(engine.getState().shapeStrokeWidth, 1);
    engine.setShapeStrokeWidth(999);
    assert.equal(engine.getState().shapeStrokeWidth, 64);
    engine.setShapeStrokeWidth(10);
    engine.setShapeStrokeWidth(null);
    engine.setShapeStrokeWidth(NaN);
    assert.equal(engine.getState().shapeStrokeWidth, 10);

    engine.setShapeStrokeColor('#ef4444');
    engine.setShapeStrokeColor('invalid');
    assert.equal(engine.getState().shapeStrokeColor, '#ef4444');

    // Shared brushSize links Blur and Liquify sizes (4..128 effective diameter, clamping brushSize 1..3 to 4)
    engine.setBrushSize(2);
    assert.equal(engine.getState().brushSize, 2);
    assert.equal(engine.getState().blurSize, 4);
    assert.equal(engine.getState().liquifySize, 4);
    engine.setBrushSize(56);
    assert.equal(engine.getState().brushSize, 56);
    assert.equal(engine.getState().blurSize, 56);
    assert.equal(engine.getState().liquifySize, 56);

    // Blur setters + clamping (4..128 linked to brushSize, and 0.05..1.0)
    engine.setBlurSize(1);
    assert.equal(engine.getState().blurSize, 4);
    assert.equal(engine.getState().brushSize, 4);
    assert.equal(engine.getState().liquifySize, 4);
    engine.setBlurSize(500);
    assert.equal(engine.getState().blurSize, 128);
    assert.equal(engine.getState().brushSize, 128);
    engine.setBlurSize(64);
    engine.setBlurSize(null);
    assert.equal(engine.getState().blurSize, 64);
    assert.equal(engine.getState().brushSize, 64);

    engine.setBlurStrength(0.001);
    assert.equal(engine.getState().blurStrength, 0.05);
    engine.setBlurStrength(2.5);
    assert.equal(engine.getState().blurStrength, 1.0);
    engine.setBlurStrength('50%');
    assert.equal(engine.getState().blurStrength, 0.5);
    engine.setBlurStrength(0.7);
    engine.setBlurStrength(NaN);
    assert.equal(engine.getState().blurStrength, 0.7);

    // Liquify setters + clamping (4..128 linked to brushSize, and 0.05..1.0)
    engine.setLiquifySize(1);
    assert.equal(engine.getState().liquifySize, 4);
    assert.equal(engine.getState().brushSize, 4);
    assert.equal(engine.getState().blurSize, 4);
    engine.setLiquifySize(400);
    assert.equal(engine.getState().liquifySize, 128);
    assert.equal(engine.getState().brushSize, 128);
    engine.setLiquifySize(72);
    engine.setLiquifySize(undefined);
    assert.equal(engine.getState().liquifySize, 72);
    assert.equal(engine.getState().brushSize, 72);
    assert.equal(engine.getState().blurSize, 72);

    engine.setLiquifyStrength(0);
    assert.equal(engine.getState().liquifyStrength, 0.05);
    engine.setLiquifyStrength(3.0);
    assert.equal(engine.getState().liquifyStrength, 1.0);
    engine.setLiquifyStrength(0.8);
    engine.setLiquifyStrength('');
    assert.equal(engine.getState().liquifyStrength, 0.8);

    // Persistent across tool switches
    engine.setTool(TOOLS.SHAPE);
    engine.setTool(TOOLS.BLUR);
    engine.setTool(TOOLS.LIQUIFY);
    engine.setTool(TOOLS.BRUSH);
    engine.setTool(TOOLS.SHAPE);
    const afterSwitch = engine.getState();
    assert.equal(afterSwitch.shapeType, 'ellipse');
    assert.equal(afterSwitch.shapePaintMode, 'fill_stroke');
    assert.equal(afterSwitch.shapeStrokeWidth, 10);
    assert.equal(afterSwitch.shapeStrokeColor, '#ef4444');
    assert.equal(afterSwitch.brushSize, 72);
    assert.equal(afterSwitch.blurSize, 72);
    assert.equal(afterSwitch.blurStrength, 0.7);
    assert.equal(afterSwitch.liquifySize, 72);
    assert.equal(afterSwitch.liquifyStrength, 0.8);

    // Selecting a material in Shape mode keeps TOOLS.SHAPE active
    const secondMat = engine.paletteStore.getMaterials()[1];
    engine.selectMaterial(secondMat.id);
    assert.equal(engine.tool, TOOLS.SHAPE);
    assert.equal(engine.brushColor, secondMat.color);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 2. Shape Tool (#196): Rect/Ellipse Zoom+Pan Preview, Commit, No-Op, Undo/Redo
// =============================================================================

test('Shape Tool (#196): Rect & Ellipse live screen-space preview under zoom/pan, commit, no-op tap, and 1-step Undo/Redo', () => {
  const h = createHarness({ width: 96, height: 96 });
  try {
    const { engine, displayCtx, pointerDown, pointerMove, pointerUp } = h;
    const layer = engine.layerStore.getActiveLayer();
    const activeMat = engine.paletteStore.getActiveMaterial();
    engine.setBrushColor('#2563eb');
    engine.setBrushOpacity(0.8);
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType('rect');
    engine.setShapePaintMode('fill_stroke');
    engine.setShapeStrokeWidth(4);
    engine.setShapeStrokeColor('#111827');

    // Apply non-trivial zoom + pan to test exact canvas->screen coordinate roundtrip
    engine.setZoom(2.0);
    engine.panBy(35, -25);

    const changeEvents = [];
    const stateEvents = [];
    engine.on('change', (ev) => changeEvents.push(ev));
    engine.on('state', (st) => stateEvents.push(st));

    const rev0 = layer.editRevision;
    assert.equal(engine.hasActiveShapeDraft(), false);

    // Drag rectangle [16..46, 20..50]
    pointerDown(16, 20, { pointerId: 10 });
    assert.equal(engine.hasActiveShapeDraft(), true);
    assert.equal(engine.getState().hasActiveShapeDraft, true);

    displayCtx.resetCallLog();
    pointerMove(46, 50, { pointerId: 10 });

    // Layer must NOT be mutated during drag preview
    const midDraw = engine.layerStore.getLayerDrawingImageData(layer.id);
    assert.deepEqual(getPixel(midDraw, 30, 35), [0, 0, 0, 0]);
    assert.equal(layer.editRevision, rev0);

    // Live preview must render exact screen-space rect coordinates matching viewport
    const expectedSr = canvasRectToScreenRect(16, 20, 30, 30, engine.viewport);
    const fillHit = displayCtx.calls.fillRect.find(
      (c) =>
        Math.abs(c.x - expectedSr.x) < 0.01 &&
        Math.abs(c.y - expectedSr.y) < 0.01 &&
        Math.abs(c.width - expectedSr.width) < 0.01 &&
        Math.abs(c.height - expectedSr.height) < 0.01 &&
        c.fillStyle.toLowerCase() === '#2563eb'
    );
    assert.ok(fillHit, 'Expected live fillRect preview in exact zoomed/panned screen coordinates');
    assert.ok(Math.abs(fillHit.globalAlpha - 0.8) < 1e-4);

    const strokeHit = displayCtx.calls.strokeRect.find(
      (c) =>
        Math.abs(c.x - expectedSr.x) < 0.01 &&
        Math.abs(c.y - expectedSr.y) < 0.01 &&
        c.strokeStyle.toLowerCase() === '#111827' &&
        Math.abs(c.lineWidth - 4 * engine.viewport.zoom) < 0.01
    );
    assert.ok(strokeHit, 'Expected live strokeRect preview with scaled strokeWidth');

    // Release to commit
    pointerUp(46, 50, { pointerId: 10 });
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev0 + 1);
    assert.equal(engine.history.undoCount, 1);
    assert.equal(changeEvents.length, 1);
    assert.equal(changeEvents[0].type, 'shape');
    assert.equal(changeEvents[0].action, 'commit');

    const committedDraw = engine.layerStore.getLayerDrawingImageData(layer.id);
    // Interior center (30, 35) has fill color #2563eb at 0.8 opacity and active material maskIndex
    const centerPx = getPixel(committedDraw, 30, 35);
    assert.equal(centerPx[0], 0x25);
    assert.equal(centerPx[1], 0x63);
    assert.equal(centerPx[2], 0xeb);
    assert.equal(centerPx[3], Math.round(0.8 * 255));
    assert.equal(layer.semanticMask.get(30, 35), activeMat.maskIndex);

    // Border pixel (16, 35) has stroke over fill (dark stroke blended over blue) and active material maskIndex
    const borderPx = getPixel(committedDraw, 16, 35);
    assert.ok(borderPx[3] > centerPx[3], 'Stroke over fill should increase alpha');
    assert.equal(layer.semanticMask.get(16, 35), activeMat.maskIndex);

    // Outside pixel (5, 5) untouched
    assert.deepEqual(getPixel(committedDraw, 5, 5), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(5, 5), 0);

    // Tap without drag -> pure NO-OP (0 pixel mutation, 0 history entry, 0 editRevision bump)
    const revBeforeTap = layer.editRevision;
    const snapBeforeTap = new Uint8ClampedArray(committedDraw.data);
    pointerDown(70, 70, { pointerId: 11 });
    pointerUp(70, 70, { pointerId: 11 });
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, revBeforeTap);
    assert.equal(engine.history.undoCount, 1);
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer.id).data, snapBeforeTap);

    // 1-step Undo restores BOTH RGBA and semanticMask atomically, bumps editRevision & emits change
    const revBeforeUndo = layer.editRevision;
    engine.undo();
    assert.equal(layer.editRevision, revBeforeUndo + 1);
    assert.equal(changeEvents[changeEvents.length - 1].action, 'undo');
    const afterUndoDraw = engine.layerStore.getLayerDrawingImageData(layer.id);
    assert.deepEqual(getPixel(afterUndoDraw, 30, 35), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(30, 35), 0);
    assert.equal(layer.semanticMask.get(16, 35), 0);

    // 1-step Redo restores BOTH RGBA and semanticMask bit-for-bit, bumps editRevision & emits change
    const revBeforeRedo = layer.editRevision;
    engine.redo();
    assert.equal(layer.editRevision, revBeforeRedo + 1);
    assert.equal(changeEvents[changeEvents.length - 1].action, 'redo');
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer.id).data, snapBeforeTap);
    assert.equal(layer.semanticMask.get(30, 35), activeMat.maskIndex);
    assert.equal(layer.semanticMask.get(16, 35), activeMat.maskIndex);

    // Ellipse live preview & commit
    engine.setShapeType('ellipse');
    engine.setShapePaintMode('fill');
    engine.setBrushOpacity(1.0);
    displayCtx.resetCallLog();
    pointerDown(56, 56, { pointerId: 12 });
    pointerMove(86, 86, { pointerId: 12 });
    assert.ok(displayCtx.calls.ellipse.length > 0, 'Expected ellipse live preview calls');
    pointerUp(86, 86, { pointerId: 12 });
    const afterEllipse = engine.layerStore.getLayerDrawingImageData(layer.id);
    assert.equal(getPixel(afterEllipse, 71, 71)[3], 255);
    assert.equal(getPixel(afterEllipse, 56, 56)[3], 0, 'Ellipse corner outside radius must stay transparent');
    assert.equal(layer.semanticMask.get(71, 71), activeMat.maskIndex);
    assert.equal(layer.semanticMask.get(56, 56), 0);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 3. Shape Tool (#196): Polygon Tap-Only Close, Zoom Threshold, Enter/DblClick, Esc
// =============================================================================

test('Shape Tool (#196): Polygon tap-only close, zoom-aware threshold, Enter/dblclick commit, <3 rejection, and Esc/tool-switch cancel', () => {
  const h = createHarness({ width: 96, height: 96 });
  try {
    const { engine, pointerDown, pointerMove, pointerUp, keyDown, dblClick } = h;
    const layer = engine.layerStore.getActiveLayer();
    const activeMat = engine.paletteStore.getActiveMaterial();
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType('polygon');
    engine.setShapePaintMode('fill');
    engine.setBrushColor('#16a34a');
    engine.setBrushOpacity(1.0);

    // Concave L-shape polygon via Apple Pencil tap-only workflow, closing by tapping near vertex 0
    const rev0 = layer.editRevision;
    const tap = (x, y, pid) => {
      pointerDown(x, y, { pointerId: pid });
      pointerUp(x, y, { pointerId: pid });
    };

    // Zoomed out to 0.5x => close threshold = max(6, 12 / 0.5) = 24 canvas px
    engine.setZoom(0.5);
    tap(10, 10, 20);
    tap(60, 10, 21);
    tap(60, 25, 22);
    tap(30, 25, 23);
    tap(30, 60, 24);
    tap(10, 60, 25);
    assert.equal(engine.hasActiveShapeDraft(), true);
    assert.equal(layer.editRevision, rev0);

    // Tap 10 canvas px away from vertex 0 (10, 10) -> within 24px zoom-adjusted threshold -> closes & commits!
    pointerMove(18, 16, { pointerId: 26, buttons: 0 });
    assert.equal(engine.getShapePreviewGeometry().nearFirstVertex, true);
    tap(18, 16, 26);

    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev0 + 1);
    assert.equal(engine.history.undoCount, 1);

    const draw1 = engine.layerStore.getLayerDrawingImageData(layer.id);
    // Inside upper arm (45, 17) & lower arm (20, 45) must be filled
    assert.deepEqual(getPixel(draw1, 45, 17), [0x16, 0xa3, 0x4a, 255]);
    assert.deepEqual(getPixel(draw1, 20, 45), [0x16, 0xa3, 0x4a, 255]);
    assert.equal(layer.semanticMask.get(45, 17), activeMat.maskIndex);
    // Concave bay (45, 45) must stay empty!
    assert.deepEqual(getPixel(draw1, 45, 45), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(45, 45), 0);

    // High zoom (4.0x) => close threshold = max(6, 12 / 4.0) = 6 canvas px
    engine.setZoom(4.0);
    const rev1 = layer.editRevision;
    tap(70, 70, 30);
    tap(90, 70, 31);
    tap(90, 90, 32);
    // 8 canvas px away from (70, 70) -> outside 6px min threshold -> adds vertex 4 instead of closing
    tap(70, 78, 33);
    assert.equal(engine.hasActiveShapeDraft(), true);
    assert.equal(engine.getShapePreviewGeometry().vertices.length, 4);
    assert.equal(layer.editRevision, rev1);
    // 4 canvas px away from (70, 70) -> inside 6px min threshold -> closes & commits
    tap(73, 72, 34);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev1 + 1);

    // Fewer than 3 vertices on commitActivePolygon() -> pure NO-OP (0 history, 0 revision bump)
    const rev2 = layer.editRevision;
    const undoBefore = engine.history.undoCount;
    tap(5, 70, 40);
    tap(25, 70, 41);
    assert.equal(engine.hasActiveShapeDraft(), true);
    const shortCommit = engine.commitActivePolygon();
    assert.equal(shortCommit.committed, false);
    assert.equal(shortCommit.reason, 'insufficient_vertices');
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev2);
    assert.equal(engine.history.undoCount, undoBefore);

    // Enter key commits >= 3 vertex polygon
    tap(65, 35, 42);
    tap(85, 35, 43);
    tap(75, 55, 44);
    assert.equal(engine.hasActiveShapeDraft(), true);
    const enterEv = keyDown('Enter');
    assert.equal(enterEv.defaultPrevented, true);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev2 + 1);
    assert.equal(getPixel(engine.layerStore.getLayerDrawingImageData(layer.id), 75, 42)[3], 255);

    // dblclick commits >= 3 vertex polygon
    const rev3 = layer.editRevision;
    tap(35, 65, 45);
    tap(55, 65, 46);
    tap(45, 85, 47);
    assert.equal(engine.hasActiveShapeDraft(), true);
    const dblEv = dblClick();
    assert.equal(dblEv.defaultPrevented, true);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev3 + 1);

    // Esc cancels active polygon with 0 history & 0 revision bump
    const rev4 = layer.editRevision;
    const undo4 = engine.history.undoCount;
    tap(2, 2, 48);
    tap(8, 2, 49);
    tap(5, 8, 50);
    assert.equal(engine.hasActiveShapeDraft(), true);
    const escEv = keyDown('Escape');
    assert.equal(escEv.defaultPrevented, true);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev4);
    assert.equal(engine.history.undoCount, undo4);

    // Tool switch cancels active polygon with 0 history & 0 revision bump
    tap(2, 2, 51);
    tap(8, 2, 52);
    tap(5, 8, 53);
    assert.equal(engine.hasActiveShapeDraft(), true);
    engine.setTool(TOOLS.BRUSH);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev4);
    assert.equal(engine.history.undoCount, undo4);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 4. Shape Tool (#196): Stroke-Only Interior Isolation (Same Hex!) & Selection Clip
// =============================================================================

test('Shape Tool (#196): stroke-only leaves interior pixels/materials untouched (even with identical RGB) and strictly clips to selection', () => {
  const h = createHarness({ width: 80, height: 80 });
  try {
    const { engine, pointerDown, pointerMove, pointerUp, createSelectionMask, createSolidPreviewCanvas } = h;
    const layer1 = engine.layerStore.getActiveLayer();

    // Use pre-created layer_02 with untouched artwork + fresh uncommitted AI preview
    const layer2 = engine.layerStore.getLayers()[1];
    engine.setActiveLayer(layer2.id);
    fillRectRgba(layer2.drawingCanvas, 4, 4, 24, 24, 200, 100, 50, 255);
    fillRectMask(layer2.semanticMask, 4, 4, 24, 24, 1);
    const l2Preview = createSolidPreviewCanvas(10, 250, 10, 255);
    assert.equal(engine.applyLayerPreview(layer2.id, layer2.editRevision, l2Preview).accepted, true);
    const l2DrawSnap = new Uint8ClampedArray(engine.layerStore.getLayerDrawingImageData(layer2.id).data);
    const l2MaskSnap = layer2.semanticMask.cloneData();
    const l2RevSnap = layer2.editRevision;

    // Switch back to layer_01
    engine.setActiveLayer(layer1.id);

    // Give Wood & Metal the EXACT SAME hex color #8B5A2B!
    const [matA, matB] = engine.paletteStore.getMaterials();
    engine.updateMaterial(matA.id, { color: '#8B5A2B', opacity: 1.0 });
    engine.updateMaterial(matB.id, { color: '#8B5A2B', opacity: 1.0 });

    // Pre-paint Wood (#8B5A2B, maskIndex = matA.maskIndex) across [10..70, 10..70]
    fillRectRgba(layer1.drawingCanvas, 10, 10, 70, 70, 0x8b, 0x5a, 0x2b, 255);
    fillRectMask(layer1.semanticMask, 10, 10, 70, 70, matA.maskIndex);

    // Switch to Metal (same #8B5A2B, maskIndex = matB.maskIndex) and draw a stroke-only rect
    engine.setTool(TOOLS.SHAPE);
    engine.selectMaterial(matB.id);
    assert.equal(engine.tool, TOOLS.SHAPE);
    engine.setShapeType('rect');
    engine.setShapePaintMode('stroke');
    engine.setShapeStrokeWidth(4);
    engine.setShapeStrokeColor('#8B5A2B');

    // Selection covers only left half x in [10..44]
    const selCanvas = createSelectionMask((x, y) => x >= 10 && x < 45 && y >= 10 && y < 70);
    engine.setSelectionMaskProvider(() => selCanvas);

    // Draw rect [20..60, 20..60] crossing the x=45 selection boundary
    pointerDown(20, 20, { pointerId: 60 });
    pointerMove(60, 60, { pointerId: 60 });
    pointerUp(60, 60, { pointerId: 60 });

    // 1. Interior pixel (32, 32) inside selection: MUST retain Wood maskIndex!
    assert.equal(layer1.semanticMask.get(32, 32), matA.maskIndex);
    // 2. Stroke pixel (20, 32) inside selection: MUST be tagged Metal (even with identical RGB)!
    assert.equal(layer1.semanticMask.get(20, 32), matB.maskIndex);
    // 3. Stroke pixel (60, 32) OUTSIDE selection (x >= 45): MUST retain Wood maskIndex!
    assert.equal(layer1.semanticMask.get(60, 32), matA.maskIndex);
    assert.equal(layer1.semanticMask.get(45, 20), matA.maskIndex);

    // Undo restores Metal stroke back to Wood
    engine.undo();
    assert.equal(layer1.semanticMask.get(20, 32), matA.maskIndex);
    // Redo reapplies Metal stroke
    engine.redo();
    assert.equal(layer1.semanticMask.get(20, 32), matB.maskIndex);
    assert.equal(layer1.semanticMask.get(32, 32), matA.maskIndex);

    // Shape drawn completely outside selection -> NO-OP
    const revOut = layer1.editRevision;
    const undoOut = engine.history.undoCount;
    pointerDown(50, 20, { pointerId: 61 });
    pointerMove(75, 50, { pointerId: 61 });
    pointerUp(75, 50, { pointerId: 61 });
    assert.equal(layer1.editRevision, revOut);
    assert.equal(engine.history.undoCount, undoOut);

    // Layer 2 & its uncommitted AI preview remain 100% untouched
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer2.id).data, l2DrawSnap);
    assert.deepEqual(layer2.semanticMask.data, l2MaskSnap);
    assert.equal(layer2.editRevision, l2RevSnap);
    assert.equal(engine.layerStore.hasFreshPreview(layer2.id), true);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 5. Blur Brush (#197): Unified committed+drawing, Zero Seam, Zero Mask/Color
//    Mutation, Cursor Ring, Selection Isolation, Cancel, and 1-Step Undo/Redo
// =============================================================================

test('Blur Brush (#197): blurs unified committed+drawing seamlessly with zero palette/semanticMask mutation, zoomed cursor, selection clip, cancel, and 1-step Undo/Redo', () => {
  const h = createHarness({ width: 80, height: 80 });
  try {
    const {
      engine,
      displayCtx,
      pointerDown,
      pointerMove,
      pointerUp,
      pointerCancel,
      keyDown,
      createSelectionMask,
      createSolidPreviewCanvas,
    } = h;

    const layer1 = engine.layerStore.getActiveLayer();
    // Use pre-created layer_02 with untouched pixels & fresh preview
    const layer2 = engine.layerStore.getLayers()[1];
    engine.setActiveLayer(layer2.id);
    fillRectRgba(layer2.committedCanvas, 5, 5, 30, 30, 120, 40, 200, 255);
    assert.equal(
      engine.applyLayerPreview(layer2.id, layer2.editRevision, createSolidPreviewCanvas(9, 9, 9, 255)).accepted,
      true
    );
    const l2Snap = new Uint8ClampedArray(engine.layerStore.getLayerCompositeImageData(layer2.id).data);

    engine.setActiveLayer(layer1.id);

    // Left half [0..40) on committedCanvas (opaque red, mat 1)
    // Right half [40..80) on drawingCanvas (opaque blue, mat 2)
    // Plus translucent overlap strip [36..44) on drawingCanvas to catch any double-alpha bug!
    fillRectRgba(layer1.committedCanvas, 0, 10, 40, 70, 255, 0, 0, 255);
    fillRectRgba(layer1.drawingCanvas, 40, 10, 80, 70, 0, 0, 255, 255);
    fillRectRgba(layer1.drawingCanvas, 36, 10, 40, 70, 0, 0, 255, 128);
    fillRectMask(layer1.semanticMask, 0, 10, 40, 70, 1);
    fillRectMask(layer1.semanticMask, 40, 10, 80, 70, 2);

    const beforeDrawSnap = new Uint8ClampedArray(engine.layerStore.getLayerDrawingImageData(layer1.id).data);
    const beforeCommSnap = new Uint8ClampedArray(engine.layerStore.getLayerCommittedImageData(layer1.id).data);
    const beforeMaskSnap = layer1.semanticMask.cloneData();

    // Set active palette color to bright green #00FF00 to prove Blur NEVER injects palette color!
    engine.setBrushColor('#00FF00');
    engine.setTool(TOOLS.BLUR);
    engine.setBlurSize(20);
    engine.setBlurStrength(0.8);
    engine.setZoom(1.5);
    engine.panBy(20, 10);

    // Attach fresh uncommitted AI preview on layer1
    const preRev = layer1.editRevision;
    assert.equal(
      engine.applyLayerPreview(layer1.id, preRev, createSolidPreviewCanvas(255, 255, 0, 255)).accepted,
      true
    );

    // Verify circular cursor ring scales with viewport zoom on hover
    displayCtx.resetCallLog();
    pointerMove(40, 40, { pointerId: 70, buttons: 0 });
    const expectedRadius = (20 * engine.viewport.zoom) / 2;
    const expectedHoverLocalX = 40 * engine.viewport.zoom + engine.viewport.panX;
    const expectedHoverLocalY = 40 * engine.viewport.zoom + engine.viewport.panY;
    const hoverRing = displayCtx.calls.arcStroke.find(
      (c) =>
        Math.abs(c.x - expectedHoverLocalX) < 0.01 &&
        Math.abs(c.y - expectedHoverLocalY) < 0.01 &&
        Math.abs(c.radius - expectedRadius) < 0.01 &&
        c.strokeStyle === '#93c5fd'
    );
    assert.ok(hoverRing, 'Expected Blur cursor ring scaled by zoom on hover');

    // Test Esc cancel during active Blur drag -> restores buffers with 0 history & preview intact!
    const undoBeforeEsc = engine.history.undoCount;
    pointerDown(40, 25, { pointerId: 71 });
    pointerMove(40, 55, { pointerId: 71 });
    assert.equal(engine.hasActiveBlurSession(), true);
    const escEv = keyDown('Escape');
    assert.equal(escEv.defaultPrevented, true);
    assert.equal(engine.hasActiveBlurSession(), false);
    assert.equal(layer1.editRevision, preRev);
    assert.equal(engine.history.undoCount, undoBeforeEsc);
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, beforeCommSnap);
    assert.equal(engine.layerStore.hasFreshPreview(layer1.id), true);

    // Test pointercancel during active Blur drag -> 0 mutation & 0 history!
    pointerDown(40, 25, { pointerId: 72 });
    pointerMove(40, 55, { pointerId: 72 });
    pointerCancel(40, 55, { pointerId: 72 });
    assert.equal(engine.hasActiveBlurSession(), false);
    assert.equal(layer1.editRevision, preRev);
    assert.equal(engine.history.undoCount, undoBeforeEsc);
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, beforeCommSnap);

    // Now perform a real Blur stroke across the committed(red) | drawing(blue) seam inside selection y in [20..60)
    const selMask = createSelectionMask((x, y) => x >= 20 && x < 60 && y >= 20 && y < 60);
    engine.setSelectionMaskProvider(() => selMask);

    const changeEvents = [];
    engine.on('change', (ev) => changeEvents.push(ev));

    displayCtx.resetCallLog();
    pointerDown(40, 25, { pointerId: 73 });
    pointerMove(40, 40, { pointerId: 73 });
    // Verify cursor ring renders during drag too!
    const dragRing = displayCtx.calls.arcStroke.find(
      (c) => Math.abs(c.radius - expectedRadius) < 0.01 && c.strokeStyle === '#93c5fd'
    );
    assert.ok(dragRing, 'Expected Blur cursor ring scaled by zoom during drag');
    // Verify liveToolCanvas updated during drag while layer buffers remain untouched until pointerup
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    pointerMove(40, 55, { pointerId: 73 });
    pointerUp(40, 55, { pointerId: 73 });

    assert.equal(engine.hasActiveBlurSession(), false);
    assert.equal(layer1.editRevision, preRev + 1);
    assert.equal(engine.history.undoCount, undoBeforeEsc + 1);
    assert.equal(changeEvents.length, 1);
    assert.equal(changeEvents[0].type, 'blur');

    // Stale pre-blur preview must be rejected now
    assert.equal(
      engine.applyLayerPreview(layer1.id, preRev, createSolidPreviewCanvas(1, 2, 3, 255)).reason,
      'stale_revision'
    );

    const postComposite = engine.layerStore.getLayerCompositeImageData(layer1.id);
    const postDraw = engine.layerStore.getLayerDrawingImageData(layer1.id);
    const postComm = engine.layerStore.getLayerCommittedImageData(layer1.id);

    // Boundary pixel (39, 40) inside selection was blurred across red(committed) & blue(drawing)
    const seamPx = getPixel(postComposite, 39, 40);
    assert.ok(seamPx[0] > 20 && seamPx[0] < 240, `Expected softened red channel, got ${seamPx[0]}`);
    assert.ok(seamPx[2] > 20 && seamPx[2] < 240, `Expected softened blue channel, got ${seamPx[2]}`);
    assert.equal(seamPx[1], 0, 'Blur must NEVER inject active green palette color!');
    // Zero double-alpha seam: committed cleared at modified pixel so composite === drawing!
    assert.deepEqual(getPixel(postComm, 39, 40), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(postDraw, 39, 40), seamPx);

    // ZERO semanticMask mutation!
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);

    // ZERO bytes changed outside selection [20..60, 20..60) in BOTH drawingCanvas AND committedCanvas!
    for (let y = 0; y < 80; y += 1) {
      for (let x = 0; x < 80; x += 1) {
        if (x >= 20 && x < 60 && y >= 20 && y < 60) continue;
        const p = (y * 80 + x) * 4;
        for (let c = 0; c < 4; c += 1) {
          assert.equal(postDraw.data[p + c], beforeDrawSnap[p + c], `drawing outside selection mutated at (${x},${y})`);
          assert.equal(postComm.data[p + c], beforeCommSnap[p + c], `committed outside selection mutated at (${x},${y})`);
        }
      }
    }

    // 1-step Undo restores BOTH drawingCanvas AND committedCanvas bit-for-bit!
    const afterBlurDrawSnap = new Uint8ClampedArray(postDraw.data);
    const afterBlurCommSnap = new Uint8ClampedArray(postComm.data);
    engine.undo();
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, beforeCommSnap);
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);

    // 1-step Redo restores blurred state bit-for-bit!
    engine.redo();
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, afterBlurDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, afterBlurCommSnap);
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);

    // Layer 2 + its uncommitted preview untouched
    assert.deepEqual(engine.layerStore.getLayerCompositeImageData(layer2.id).data, l2Snap);
    assert.equal(engine.layerStore.hasFreshPreview(layer2.id), true);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 6. Liquify / Warp Brush (#199): Unified committed+drawing + Lockstep semanticMask,
//    exportLayerApiInput() Verification, Stale Preview Rejection, Selection Clip,
//    Cancel, No-Op Tap, and 1-Step Undo/Redo
// =============================================================================

test('Liquify Brush (#199): warps unified committed+drawing and semanticMask in lockstep, updates exportLayerApiInput(), rejects stale previews, respects selection/cancel, and Undo/Redo restores bit-for-bit', () => {
  const h = createHarness({ width: 96, height: 96 });
  try {
    const {
      engine,
      displayCtx,
      pointerDown,
      pointerMove,
      pointerUp,
      pointerCancel,
      keyDown,
      createSelectionMask,
      createSolidPreviewCanvas,
    } = h;

    const layer1 = engine.layerStore.getActiveLayer();
    const [mat1, mat2] = engine.paletteStore.getMaterials();

    // Untouched layer_02 + fresh preview
    const layer2 = engine.layerStore.getLayers()[1];
    engine.setActiveLayer(layer2.id);
    fillRectRgba(layer2.drawingCanvas, 10, 10, 30, 30, 44, 180, 99, 255);
    fillRectMask(layer2.semanticMask, 10, 10, 30, 30, mat1.maskIndex);
    assert.equal(
      engine.applyLayerPreview(layer2.id, layer2.editRevision, createSolidPreviewCanvas(8, 8, 8, 255)).accepted,
      true
    );
    const l2CompSnap = new Uint8ClampedArray(engine.layerStore.getLayerCompositeImageData(layer2.id).data);
    const l2MaskSnap = layer2.semanticMask.cloneData();

    engine.setActiveLayer(layer1.id);

    // Bottle-like fixture:
    // - committedCanvas: cyan body [32..64, 34..72] (mat1)
    // - drawingCanvas: crimson belt [32..64, 50..56] (mat2)
    fillRectRgba(layer1.committedCanvas, 32, 34, 64, 72, 60, 180, 230, 255);
    fillRectRgba(layer1.drawingCanvas, 32, 50, 64, 56, 220, 40, 60, 255);
    fillRectMask(layer1.semanticMask, 32, 34, 64, 72, mat1.maskIndex);
    fillRectMask(layer1.semanticMask, 32, 50, 64, 56, mat2.maskIndex);

    const beforeDrawSnap = new Uint8ClampedArray(engine.layerStore.getLayerDrawingImageData(layer1.id).data);
    const beforeCommSnap = new Uint8ClampedArray(engine.layerStore.getLayerCommittedImageData(layer1.id).data);
    const beforeMaskSnap = layer1.semanticMask.cloneData();

    engine.setTool(TOOLS.LIQUIFY);
    engine.setLiquifySize(36);
    engine.setLiquifyStrength(0.85);
    engine.setZoom(2.0);
    engine.panBy(-18, 28);

    const preRev = layer1.editRevision;
    assert.equal(
      engine.applyLayerPreview(layer1.id, preRev, createSolidPreviewCanvas(240, 240, 10, 255)).accepted,
      true
    );

    // Verify circular brush cursor ring scales with viewport zoom on hover
    displayCtx.resetCallLog();
    pointerMove(48, 36, { pointerId: 80, buttons: 0 });
    const expectedRadius = (36 * engine.viewport.zoom) / 2;
    const expectedHoverLocalX = 48 * engine.viewport.zoom + engine.viewport.panX;
    const expectedHoverLocalY = 36 * engine.viewport.zoom + engine.viewport.panY;
    const hoverRing = displayCtx.calls.arcStroke.find(
      (c) =>
        Math.abs(c.x - expectedHoverLocalX) < 0.01 &&
        Math.abs(c.y - expectedHoverLocalY) < 0.01 &&
        Math.abs(c.radius - expectedRadius) < 0.01 &&
        c.strokeStyle === '#c4b5fd'
    );
    assert.ok(hoverRing, 'Expected Liquify cursor ring scaled by zoom on hover');

    // Tap without drag -> pure NO-OP
    const undo0 = engine.history.undoCount;
    pointerDown(48, 40, { pointerId: 81 });
    pointerUp(48, 40, { pointerId: 81 });
    assert.equal(layer1.editRevision, preRev);
    assert.equal(engine.history.undoCount, undo0);
    assert.equal(engine.layerStore.hasFreshPreview(layer1.id), true);

    // Esc cancel during active Liquify drag -> restores buffers cleanly with 0 history mutation
    pointerDown(48, 36, { pointerId: 82 });
    pointerMove(48, 16, { pointerId: 82 });
    assert.equal(engine.hasActiveLiquifySession(), true);
    const escEv = keyDown('Escape');
    assert.equal(escEv.defaultPrevented, true);
    assert.equal(engine.hasActiveLiquifySession(), false);
    assert.equal(layer1.editRevision, preRev);
    assert.equal(engine.history.undoCount, undo0);
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, beforeCommSnap);
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);
    assert.equal(engine.layerStore.hasFreshPreview(layer1.id), true);

    // pointercancel during active Liquify drag -> 0 history & 0 mutation
    pointerDown(48, 36, { pointerId: 83 });
    pointerMove(48, 16, { pointerId: 83 });
    pointerCancel(48, 16, { pointerId: 83 });
    assert.equal(engine.hasActiveLiquifySession(), false);
    assert.equal(layer1.editRevision, preRev);
    assert.equal(engine.history.undoCount, undo0);
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);

    // Now perform upward Liquify warp pulling top of bottle (y=34) & belt (y=50) upward,
    // clipped strictly to selection y in [10..62), x in [20..76)
    const selMask = createSelectionMask((x, y) => x >= 20 && x < 76 && y >= 10 && y < 62);
    engine.setSelectionMaskProvider(() => selMask);

    const changeEvents = [];
    engine.on('change', (ev) => changeEvents.push(ev));

    displayCtx.resetCallLog();
    pointerDown(48, 42, { pointerId: 84 });
    pointerMove(48, 30, { pointerId: 84 });
    // Cursor ring rendered during drag too
    const dragRing = displayCtx.calls.arcStroke.find(
      (c) => Math.abs(c.radius - expectedRadius) < 0.01 && c.strokeStyle === '#c4b5fd'
    );
    assert.ok(dragRing, 'Expected Liquify cursor ring scaled by zoom during drag');
    // Layer buffers NOT mutated before pointerup
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);
    pointerMove(48, 20, { pointerId: 84 });
    pointerUp(48, 20, { pointerId: 84 });

    assert.equal(engine.hasActiveLiquifySession(), false);
    assert.equal(layer1.editRevision, preRev + 1);
    assert.equal(engine.history.undoCount, undo0 + 1);
    assert.equal(changeEvents.length, 1);
    assert.equal(changeEvents[0].type, 'liquify');
    assert.equal(changeEvents[0].action, 'commit');

    // Late pre-warp preview must be strictly rejected via stale_revision!
    const latePreviewRes = engine.applyLayerPreview(
      layer1.id,
      preRev,
      createSolidPreviewCanvas(255, 0, 255, 255)
    );
    assert.equal(latePreviewRes.accepted, false);
    assert.equal(latePreviewRes.reason, 'stale_revision');

    const postComp = engine.layerStore.getLayerCompositeImageData(layer1.id);
    const postDraw = engine.layerStore.getLayerDrawingImageData(layer1.id);
    const postComm = engine.layerStore.getLayerCommittedImageData(layer1.id);

    // Bottle top was pulled upward above y=34 (e.g. (48, 26) was transparent before, now cyan + mat1!)
    const stretchedPx = getPixel(postComp, 48, 26);
    assert.ok(stretchedPx[3] >= 128, `Expected warped bottle pixels above y=34, got alpha=${stretchedPx[3]}`);
    assert.equal(layer1.semanticMask.get(48, 26), mat1.maskIndex);

    // Ribbon (drawingCanvas, mat2) was also pulled upward into y < 50!
    let foundWarpedRibbonAbove50 = false;
    for (let y = 36; y < 50; y += 1) {
      if (layer1.semanticMask.get(48, y) === mat2.maskIndex) {
        const px = getPixel(postComp, 48, y);
        assert.ok(px[0] > px[2], 'Warped mat2 pixel should have crimson RGB > blue');
        foundWarpedRibbonAbove50 = true;
        break;
      }
    }
    assert.ok(foundWarpedRibbonAbove50, 'Expected hand-drawn ribbon RGBA and semanticMask to warp upward in lockstep');

    // Valid integer material IDs only ({0, mat1.maskIndex, mat2.maskIndex}) and mask===0 when alpha===0
    const validIds = new Set([0, mat1.maskIndex, mat2.maskIndex]);
    for (let i = 0; i < layer1.semanticMask.data.length; i += 1) {
      const m = layer1.semanticMask.data[i];
      assert.ok(validIds.has(m), `Unexpected averaged semanticMask ID: ${m}`);
      if (postComp.data[i * 4 + 3] === 0) {
        assert.equal(m, 0, 'Transparent pixel must have semanticMask === 0');
      }
    }

    // ZERO bytes changed outside selection [20..76, 10..62) in drawing, committed, AND semanticMask!
    for (let y = 0; y < 96; y += 1) {
      for (let x = 0; x < 96; x += 1) {
        if (x >= 20 && x < 76 && y >= 10 && y < 62) continue;
        const idx = y * 96 + x;
        const p = idx * 4;
        assert.equal(layer1.semanticMask.data[idx], beforeMaskSnap[idx]);
        for (let c = 0; c < 4; c += 1) {
          assert.equal(postDraw.data[p + c], beforeDrawSnap[p + c]);
          assert.equal(postComm.data[p + c], beforeCommSnap[p + c]);
        }
      }
    }

    // Verify layerStore.exportLayerApiInput(layerId) IMMEDIATELY reflects BOTH warped RGBA & warped semanticMask + updated editRevision!
    const apiPayload = engine.layerStore.exportLayerApiInput(layer1.id);
    assert.equal(apiPayload.layer_id, layer1.id);
    assert.equal(apiPayload.edit_revision, preRev + 1);
    const decodedImg = decodePngBase64(apiPayload.image_png_base64);
    assert.equal(decodedImg.width, 96);
    assert.equal(decodedImg.height, 96);
    assert.deepEqual(decodedImg.data, postComp.data, 'exportLayerApiInput image_png_base64 must match warped composite bit-for-bit');

    const mat1Export = apiPayload.materials.find((m) => m.id === mat1.id);
    const mat2Export = apiPayload.materials.find((m) => m.id === mat2.id);
    assert.ok(mat1Export && mat2Export, 'Both warped materials must be exported in apiPayload.materials');
    const decodedMat1 = decodePngBase64(mat1Export.mask_png_base64);
    const decodedMat2 = decodePngBase64(mat2Export.mask_png_base64);
    // Check exported binary material masks match layer1.semanticMask pixel-for-pixel!
    for (let i = 0; i < 96 * 96; i += 1) {
      const expectedM1 = layer1.semanticMask.data[i] === mat1.maskIndex ? 255 : 0;
      const expectedM2 = layer1.semanticMask.data[i] === mat2.maskIndex ? 255 : 0;
      assert.equal(decodedMat1.data[i * 4 + 3], expectedM1);
      assert.equal(decodedMat2.data[i * 4 + 3], expectedM2);
    }

    // 1-step Undo restores drawingCanvas, committedCanvas, AND semanticMask bit-for-bit!
    const afterDrawSnap = new Uint8ClampedArray(postDraw.data);
    const afterCommSnap = new Uint8ClampedArray(postComm.data);
    const afterMaskSnap = layer1.semanticMask.cloneData();

    const revBeforeUndo = layer1.editRevision;
    engine.undo();
    assert.equal(layer1.editRevision, revBeforeUndo + 1);
    assert.equal(changeEvents[changeEvents.length - 1].action, 'undo');
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, beforeDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, beforeCommSnap);
    assert.deepEqual(layer1.semanticMask.data, beforeMaskSnap);

    // 1-step Redo restores warped drawingCanvas, committedCanvas, AND semanticMask bit-for-bit!
    const revBeforeRedo = layer1.editRevision;
    engine.redo();
    assert.equal(layer1.editRevision, revBeforeRedo + 1);
    assert.equal(changeEvents[changeEvents.length - 1].action, 'redo');
    assert.deepEqual(engine.layerStore.getLayerDrawingImageData(layer1.id).data, afterDrawSnap);
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer1.id).data, afterCommSnap);
    assert.deepEqual(layer1.semanticMask.data, afterMaskSnap);

    // Layer 2 & its uncommitted preview remain 100% untouched
    assert.deepEqual(engine.layerStore.getLayerCompositeImageData(layer2.id).data, l2CompSnap);
    assert.deepEqual(layer2.semanticMask.data, l2MaskSnap);
    assert.equal(engine.layerStore.hasFreshPreview(layer2.id), true);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 7. Cross-Tool Resilience: Same-Hex Liquify Mask Sync, Drag Outside Selection,
//    Missed PointerUp (buttons === 0), and Space+Pan Mid-Polygon Draft
// =============================================================================

test('Cross-tool resilience: same-hex Liquify mask warp, outside-selection no-op, missed pointerup lift, and Space+pan during polygon draft', () => {
  const h = createHarness({ width: 64, height: 64 });
  try {
    const { engine, pointerDown, pointerMove, pointerUp, createSelectionMask } = h;
    const layer = engine.layerStore.getActiveLayer();
    const [mat1, mat2] = engine.paletteStore.getMaterials();

    // Paint uniform identical RGB (#8B5A2B) with mat1 on left [10..32) and mat2 on right [32..54)
    fillRectRgba(layer.committedCanvas, 10, 10, 54, 54, 0x8b, 0x5a, 0x2b, 255);
    fillRectMask(layer.semanticMask, 10, 10, 32, 54, mat1.maskIndex);
    fillRectMask(layer.semanticMask, 32, 10, 54, 54, mat2.maskIndex);

    // Liquify drags mat1 rightward across x=32 even though RGBA is identical!
    engine.setTool(TOOLS.LIQUIFY);
    engine.setLiquifySize(24);
    engine.setLiquifyStrength(0.9);
    const rev0 = layer.editRevision;
    pointerDown(26, 32, { pointerId: 90 });
    pointerMove(42, 32, { pointerId: 90 });
    // Simulate Sidecar/Chrome missed pointerup via buttons === 0 hover pointermove!
    pointerMove(45, 32, { pointerId: 90, buttons: 0 });
    assert.equal(engine.hasActiveLiquifySession(), false);
    assert.equal(layer.editRevision, rev0 + 1);
    assert.equal(layer.semanticMask.get(34, 32), mat1.maskIndex, 'Same-hex Liquify must still warp & commit semanticMask');

    // Undo restores mask cleanly
    engine.undo();
    assert.equal(layer.semanticMask.get(34, 32), mat2.maskIndex);

    // Liquify & Blur dragged completely outside active selection -> NO-OP
    const sel = createSelectionMask((x, y) => x >= 0 && x < 12 && y >= 0 && y < 12);
    engine.setSelectionMaskProvider(() => sel);
    const rev1 = layer.editRevision;
    const undo1 = engine.history.undoCount;

    pointerDown(40, 40, { pointerId: 91 });
    pointerMove(50, 40, { pointerId: 91 });
    pointerUp(50, 40, { pointerId: 91 });
    assert.equal(layer.editRevision, rev1);
    assert.equal(engine.history.undoCount, undo1);

    engine.setTool(TOOLS.BLUR);
    pointerDown(40, 40, { pointerId: 92 });
    pointerMove(50, 40, { pointerId: 92 });
    pointerUp(50, 40, { pointerId: 92 });
    assert.equal(layer.editRevision, rev1);
    assert.equal(engine.history.undoCount, undo1);

    // Space+pan mid-polygon keeps polygon draft alive and commits at exact canvas coordinates
    engine.setSelectionMaskProvider(null);
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType('polygon');
    engine.setShapePaintMode('fill');
    engine.setBrushColor('#dc2626');
    pointerDown(4, 4, { pointerId: 93 });
    pointerUp(4, 4, { pointerId: 93 });
    pointerDown(24, 4, { pointerId: 94 });
    pointerUp(24, 4, { pointerId: 94 });
    assert.equal(engine.hasActiveShapeDraft(), true);

    // Space+pan viewport while polygon draft is open
    engine.setSpacePan(true);
    pointerDown(30, 30, { pointerId: 95 });
    pointerMove(45, 45, { pointerId: 95 });
    pointerUp(45, 45, { pointerId: 95 });
    engine.setSpacePan(false);

    // Polygon draft must still be active with its 2 vertices intact!
    assert.equal(engine.hasActiveShapeDraft(), true);
    assert.equal(engine.getShapePreviewGeometry().vertices.length, 2);

    // Place 3rd vertex and commit via commitActivePolygon()
    pointerDown(14, 24, { pointerId: 96 });
    pointerUp(14, 24, { pointerId: 96 });
    const commitRes = engine.commitActivePolygon();
    assert.equal(commitRes.ok, true);
    assert.equal(commitRes.committed, true);
    assert.deepEqual(getPixel(engine.layerStore.getLayerDrawingImageData(layer.id), 14, 10), [0xdc, 0x26, 0x26, 255]);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// 8. Deep Edge Cases: Live Buffer Rendering, Liquify Transparency Pull Over
//    Committed AI Pixels, Blur Empty No-Op & API Export Parity, Shape Cancel/No-Op
// =============================================================================

test('Deep edge cases: liveToolCanvas rendering, Liquify transparency pull over committedCanvas, Blur API export parity & empty no-op, Shape pointercancel/same-pixel no-op/Shift constraint', () => {
  const h = createHarness({ width: 80, height: 80 });
  try {
    const { engine, displayCtx, pointerDown, pointerMove, pointerUp, pointerCancel } = h;
    const layer = engine.layerStore.getActiveLayer();
    const [mat1, mat2] = engine.paletteStore.getMaterials();

    // 1. Blur on completely empty transparent layer -> pure NO-OP (0 history, 0 revision bump)
    engine.setTool(TOOLS.BLUR);
    const rev0 = layer.editRevision;
    pointerDown(40, 40, { pointerId: 100 });
    pointerMove(50, 40, { pointerId: 100 });
    pointerUp(50, 40, { pointerId: 100 });
    assert.equal(layer.editRevision, rev0);
    assert.equal(engine.history.undoCount, 0);

    // 2. Shape pointercancel mid-drag -> pure NO-OP; Shift constrains rect to 1:1 square;
    //    re-drawing identical opaque rect with same material -> pure NO-OP
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType('rect');
    engine.setShapePaintMode('fill');
    engine.selectMaterial(mat1.id);
    engine.setBrushColor('#3b82f6');
    engine.setBrushOpacity(1.0);

    pointerDown(10, 10, { pointerId: 101 });
    pointerMove(40, 40, { pointerId: 101 });
    pointerCancel(40, 40, { pointerId: 101 });
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(layer.editRevision, rev0);
    assert.equal(engine.history.undoCount, 0);

    // Shift-constrained rect from (10,10) to (40,22) -> 30x30 square [10..40, 10..40]
    pointerDown(10, 10, { pointerId: 102, shiftKey: true });
    pointerMove(40, 22, { pointerId: 102, shiftKey: true });
    pointerUp(40, 22, { pointerId: 102, shiftKey: true });
    assert.equal(layer.editRevision, rev0 + 1);
    assert.equal(engine.history.undoCount, 1);
    assert.equal(getPixel(engine.layerStore.getLayerDrawingImageData(layer.id), 25, 35)[3], 255);

    // Identical opaque rect + same material -> 0 changed pixels -> NO-OP!
    const revAfterSq = layer.editRevision;
    const undoAfterSq = engine.history.undoCount;
    pointerDown(12, 12, { pointerId: 103 });
    pointerMove(36, 36, { pointerId: 103 });
    pointerUp(36, 36, { pointerId: 103 });
    assert.equal(layer.editRevision, revAfterSq);
    assert.equal(engine.history.undoCount, undoAfterSq);

    // 3. Polygon stroke-only mode leaves interior RGBA & material ID untouched
    engine.selectMaterial(mat2.id);
    engine.setShapeType('polygon');
    engine.setShapePaintMode('stroke');
    engine.setShapeStrokeWidth(4);
    engine.setShapeStrokeColor('#111827');
    pointerDown(12, 12, { pointerId: 104 });
    pointerUp(12, 12, { pointerId: 104 });
    pointerDown(38, 12, { pointerId: 105 });
    pointerUp(38, 12, { pointerId: 105 });
    pointerDown(38, 38, { pointerId: 106 });
    pointerUp(38, 38, { pointerId: 106 });
    pointerDown(12, 38, { pointerId: 107 });
    pointerUp(12, 38, { pointerId: 107 });
    assert.equal(engine.commitActivePolygon().committed, true);
    assert.equal(layer.semanticMask.get(25, 25), mat1.maskIndex, 'Polygon stroke-only must preserve interior material');
    assert.equal(layer.semanticMask.get(12, 25), mat2.maskIndex, 'Polygon stroke edge must receive active material');

    // 4. Blur live preview draws engine.liveToolCanvas & exportLayerApiInput() PNG has 0 double-alpha seam
    fillRectRgba(layer.committedCanvas, 45, 10, 75, 40, 220, 30, 30, 255);
    fillRectRgba(layer.drawingCanvas, 45, 25, 75, 55, 30, 30, 220, 140);
    fillRectMask(layer.semanticMask, 45, 10, 75, 55, mat1.maskIndex);

    engine.setTool(TOOLS.BLUR);
    engine.setBlurSize(20);
    engine.setBlurStrength(0.8);
    displayCtx.resetCallLog();
    pointerDown(60, 25, { pointerId: 108 });
    pointerMove(60, 35, { pointerId: 108 });
    const blurLiveDraw = displayCtx.calls.drawImage.find((c) => c.source === engine.liveToolCanvas);
    assert.ok(blurLiveDraw, 'Expected render() to draw liveToolCanvas during Blur drag');
    pointerUp(60, 35, { pointerId: 108 });

    const blurApi = engine.layerStore.exportLayerApiInput(layer.id);
    const decodedBlur = decodePngBase64(blurApi.image_png_base64);
    const compAfterBlur = engine.layerStore.getLayerCompositeImageData(layer.id);
    assert.deepEqual(decodedBlur.data, compAfterBlur.data, 'Blur exportLayerApiInput PNG must match composite bit-for-bit');

    // 5. Liquify pulling transparency from y=72 upward into opaque committedCanvas at y=58
    //    must leave ZERO ghost of committedCanvas and set semanticMask === 0, then Undo cleanly!
    fillRectRgba(layer.committedCanvas, 20, 48, 60, 66, 20, 200, 180, 255);
    fillRectRgba(layer.drawingCanvas, 20, 48, 60, 66, 0, 0, 0, 0);
    fillRectMask(layer.semanticMask, 20, 48, 60, 66, mat1.maskIndex);
    const prePullComm = new Uint8ClampedArray(engine.layerStore.getLayerCommittedImageData(layer.id).data);
    const prePullMask = layer.semanticMask.cloneData();

    engine.setTool(TOOLS.LIQUIFY);
    engine.setLiquifySize(28);
    engine.setLiquifyStrength(1.0);
    displayCtx.resetCallLog();
    pointerDown(40, 70, { pointerId: 109 });
    pointerMove(40, 56, { pointerId: 109 });
    const liqLiveDraw = displayCtx.calls.drawImage.find((c) => c.source === engine.liveToolCanvas);
    assert.ok(liqLiveDraw, 'Expected render() to draw liveToolCanvas during Liquify drag');
    pointerUp(40, 56, { pointerId: 109 });

    // Pixel (40, 64) was opaque committedCanvas before; transparency pulled up should clear it with zero committed ghost!
    const pulledPx = getPixel(engine.layerStore.getLayerCompositeImageData(layer.id), 40, 64);
    assert.equal(pulledPx[3], 0, 'Pulling transparency over committedCanvas must produce exact alpha=0 with zero ghost');
    assert.deepEqual(getPixel(engine.layerStore.getLayerCommittedImageData(layer.id), 40, 64), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(40, 64), 0, 'Cleared pixel must also have semanticMask === 0');

    // Undo restores committedCanvas & semanticMask bit-for-bit!
    engine.undo();
    assert.deepEqual(engine.layerStore.getLayerCommittedImageData(layer.id).data, prePullComm);
    assert.deepEqual(layer.semanticMask.data, prePullMask);
  } finally {
    h.cleanup();
  }
});
