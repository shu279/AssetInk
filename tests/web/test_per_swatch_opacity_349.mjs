/**
 * Comprehensive verification suite for GitHub Issue #349:
 * Per-Swatch Opacity in Object Palette.
 *
 * Covers:
 * 1. Changing Opacity (%) updates ONLY the currently selected palette color swatch;
 *    other swatches in the same material keep their own opacities unchanged.
 * 2. Switching swatches automatically restores each swatch's saved opacity into
 *    `mat.opacity`, `engine.brushOpacity`, and the Opacity (%) slider/number inputs.
 * 3. Each `.material-swatch-btn` sets its own `--swatch-opacity` CSS custom property
 *    individually (and `#material-swatches` does NOT share `--swatch-opacity`).
 * 4. Adding (`+` on unsaved SV/Hue colors and `+` native color picker for new/existing
 *    colors), right-click removing swatches (selected & unselected), and Undo/Redo of
 *    `deleteMaterial` maintain exact 1:1 alignment between `paletteColors` and `paletteOpacities`.
 * 5. Brush strokes, Paint Bucket flood fills, selection fills, and shapes render using
 *    the selected swatch's restored opacity at exact pixel alpha level.
 * 6. Project persistence (`serializeProjectToJson` -> `validateAndParseProject` ->
 *    `loadProjectIntoApp`, `PaletteStore.serialize`/`deserialize`, `buildBlankProjectBundle`,
 *    and legacy projects lacking `palette_opacities`) preserves per-swatch opacities and
 *    keeps `exportLayerMaterials()` strictly compatible with the server `/generate` contract.
 *
 * Run with: node --test tests/web/test_per_swatch_opacity_349.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { createPalettePanel } from '../../web/src/canvas/palettePanel.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import { SHAPE_TYPES, SHAPE_PAINT_MODES } from '../../web/src/canvas/shapeTool.js';
import {
  serializeProjectToJson,
  validateAndParseProject,
} from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { buildBlankProjectBundle } from '../../web/src/ui/projectMenuView.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

// =============================================================================
// Real 8-bit Straight-Alpha RGBA PNG Codec + Pixel-Backed Soft Canvas Harness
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
  return Buffer.concat([
    sig,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]).toString('base64');
}

function decodePngBase64ToRgba(pngBase64) {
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
    this._stack = [];
    this._lastArc = null;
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
  moveTo() {}
  lineTo() {}
  closePath() {}
  stroke() {}
  strokeRect() {}
  ellipse() {}
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }

  beginPath() {
    this._lastArc = null;
  }

  arc(x, y, radius) {
    this._lastArc = { x, y, radius };
  }

  fill() {
    if (!this._lastArc) return;
    const { x: cx, y: cy, radius } = this._lastArc;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const r2 = radius * radius;
    const x0 = Math.max(0, Math.floor(cx - radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const x1 = Math.min(cw - 1, Math.ceil(cx + radius));
    const y1 = Math.min(ch - 1, Math.ceil(cy + radius));
    for (let py = y0; py <= y1; py += 1) {
      const dy = py + 0.5 - cy;
      for (let px = x0; px <= x1; px += 1) {
        const dx = px + 0.5 - cx;
        if (dx * dx + dy * dy <= r2) {
          compositePixel(buf, (py * cw + px) * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
        }
      }
    }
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

  putImageData(imageData, dx, dy) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ox = Math.floor(dx);
    const oy = Math.floor(dy);
    for (let row = 0; row < imageData.height; row += 1) {
      const ty = oy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < imageData.width; col += 1) {
        const tx = ox + col;
        if (tx < 0 || tx >= cw) continue;
        const sp = (row * imageData.width + col) * 4;
        const dp = (ty * cw + tx) * 4;
        buf[dp] = imageData.data[sp];
        buf[dp + 1] = imageData.data[sp + 1];
        buf[dp + 2] = imageData.data[sp + 2];
        buf[dp + 3] = imageData.data[sp + 3];
      }
    }
  }

  createImageData(w, h) {
    return new SoftImageData(w, h);
  }

  drawImage(src, ...args) {
    if (!src) return;
    const srcPixels = src._pixels || src.data;
    const sw = src.width || src.naturalWidth || 0;
    const sh = src.height || src.naturalHeight || 0;
    if (!srcPixels || sw <= 0 || sh <= 0) return;

    let sx = 0;
    let sy = 0;
    let sWidth = sw;
    let sHeight = sh;
    let dx = 0;
    let dy = 0;
    let dWidth = sw;
    let dHeight = sh;
    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dWidth, dHeight] = args;
    } else if (args.length === 8) {
      [sx, sy, sWidth, sHeight, dx, dy, dWidth, dHeight] = args;
    }

    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const alphaScale = this.globalAlpha;
    const dw = Math.max(1, Math.round(dWidth));
    const dh = Math.max(1, Math.round(dHeight));
    for (let row = 0; row < dh; row += 1) {
      const ty = Math.floor(dy + row);
      if (ty < 0 || ty >= ch) continue;
      const srcY = Math.min(sh - 1, Math.max(0, Math.floor(sy + (row * sHeight) / dh)));
      for (let col = 0; col < dw; col += 1) {
        const tx = Math.floor(dx + col);
        if (tx < 0 || tx >= cw) continue;
        const srcX = Math.min(sw - 1, Math.max(0, Math.floor(sx + (col * sWidth) / dw)));
        const sp = (srcY * sw + srcX) * 4;
        const sa = (srcPixels[sp + 3] / 255) * alphaScale;
        if (sa <= 0) continue;
        compositePixel(
          buf,
          (ty * cw + tx) * 4,
          srcPixels[sp],
          srcPixels[sp + 1],
          srcPixels[sp + 2],
          sa,
          this.globalCompositeOperation
        );
      }
    }
  }
}

function createClassList(el) {
  const set = new Set();
  return {
    add(...names) { for (const n of names) if (n) set.add(n); },
    remove(...names) { for (const n of names) set.delete(n); },
    toggle(name, force) {
      if (force === undefined) {
        if (set.has(name)) { set.delete(name); return false; }
        set.add(name); return true;
      }
      if (force) set.add(name); else set.delete(name);
      return Boolean(force);
    },
    contains(name) { return set.has(name); },
    _reset(str) {
      set.clear();
      for (const n of String(str || '').split(/\s+/)) if (n) set.add(n);
    },
    toString() { return [...set].join(' '); },
  };
}

class MockNode {
  constructor(tagName, doc) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = doc;
    this.children = [];
    this.parentNode = null;
    this._attrs = new Map();
    this._listeners = new Map();
    this.classList = createClassList(this);
    this.dataset = {};
    this.style = {
      setProperty(name, value) { this[name] = String(value); },
      getPropertyValue(name) { return this[name] ?? ''; },
    };
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.title = '';
    this._textContent = '';
    this.scrollTop = 0;
    this._width = 64;
    this._height = 64;
    this._pixels = null;
    this._ctx = null;
  }

  get id() { return this._attrs.get('id') || ''; }
  set id(v) { this._attrs.set('id', String(v)); }

  get className() { return this.classList.toString(); }
  set className(v) { this.classList._reset(v); }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._textContent = String(v);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }

  get innerHTML() { return ''; }
  set innerHTML(v) {
    if (v === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }

  get width() { return this._width; }
  set width(v) {
    const n = Math.max(1, Math.floor(Number(v) || 1));
    this._width = n;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() { return this._height; }
  set height(v) {
    const n = Math.max(1, Math.floor(Number(v) || 1));
    this._height = n;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get clientWidth() { return this._width; }
  get clientHeight() { return this._height; }

  getBoundingClientRect() {
    return { left: 0, top: 0, width: this._width, height: this._height, right: this._width, bottom: this._height };
  }

  getContext() {
    if (!this._ctx) this._ctx = new Soft2DContext(this);
    return this._ctx;
  }

  toDataURL() {
    const ctx = this.getContext();
    const buf = ctx._ensureBuffer();
    return `data:image/png;base64,${encodeRgbaToPngBase64(buf, this.width, this.height)}`;
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  setAttribute(name, val) {
    const str = String(val);
    this._attrs.set(name, str);
    if (name === 'id') this.id = str;
    else if (name === 'class') this.className = str;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'value') this.value = str;
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }

  dispatchEvent(ev) {
    const event = {
      target: this,
      currentTarget: this,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() {},
      ...ev,
    };
    for (const fn of [...(this._listeners.get(event.type) || [])]) {
      fn.call(this, event);
    }
    return !event.defaultPrevented;
  }

  click() {
    this.dispatchEvent({ type: 'click' });
  }

  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }

  querySelectorAll(selector) {
    const out = [];
    const matches = (node) => {
      if (selector.startsWith('#')) return node.id === selector.slice(1);
      if (selector.startsWith('.')) return node.classList.contains(selector.slice(1));
      return node.tagName === selector.toUpperCase();
    };
    const walk = (node) => {
      for (const c of node.children) {
        if (matches(c)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

class MockDocument {
  constructor() {
    this.body = new MockNode('body', this);
    this.activeElement = null;
    this.hidden = false;
    this._listeners = new Map();
  }
  createElement(tag) { return new MockNode(tag, this); }
  createElementNS(_ns, tag) { return new MockNode(tag, this); }
  getElementById(id) { return this.body.querySelector(`#${id}`); }
  querySelector(sel) { return this.body.querySelector(sel); }
  querySelectorAll(sel) { return this.body.querySelectorAll(sel); }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
}

function createSoftImage(width, height, data) {
  return { width, height, naturalWidth: width, naturalHeight: height, data, _pixels: data };
}

async function withSoftPaletteEnv({ width = 64, height = 64 } = {}, fn) {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImageData = globalThis.ImageData;
  const prevImage = globalThis.Image;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;

  const doc = new MockDocument();
  const win = {
    devicePixelRatio: 1,
    addEventListener() {},
    removeEventListener() {},
    matchMedia: () => ({ addEventListener() {}, removeEventListener() {} }),
  };

  class MockImage {
    set src(val) {
      this._src = val;
      const decoded = decodePngBase64ToRgba(val);
      this.width = decoded.width;
      this.height = decoded.height;
      this.naturalWidth = decoded.width;
      this.naturalHeight = decoded.height;
      this._pixels = decoded.data;
      this.data = decoded.data;
      queueMicrotask(() => {
        if (typeof this.onload === 'function') this.onload();
      });
    }
    get src() { return this._src; }
  }

  globalThis.document = doc;
  globalThis.window = win;
  globalThis.ImageData = SoftImageData;
  globalThis.Image = MockImage;
  globalThis.requestAnimationFrame = (cb) => { cb(); return 1; };
  globalThis.cancelAnimationFrame = () => {};

  const vpEl = doc.createElement('div');
  vpEl._width = 320;
  vpEl._height = 320;
  const displayCanvas = doc.createElement('canvas');
  displayCanvas._width = 320;
  displayCanvas._height = 320;
  vpEl.appendChild(displayCanvas);
  doc.body.appendChild(vpEl);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });

  const panel = createPalettePanel(engine, { doc });
  doc.body.appendChild(panel.element);

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
  };

  try {
    return await fn({ app, engine, paletteStore: engine.paletteStore, layerStore: engine.layerStore, panel, doc });
  } finally {
    panel.destroy();
    engine.destroy();
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.ImageData = prevImageData;
    globalThis.Image = prevImage;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
  }
}

function drawBrushStroke(engine, points, pointerId = 1) {
  const start = engine.canvasToScreen(points[0].x, points[0].y);
  engine.displayCanvas.dispatchEvent({
    type: 'pointerdown',
    pointerId,
    pointerType: 'pen',
    clientX: start.clientX,
    clientY: start.clientY,
    pressure: 0.5,
    button: 0,
    buttons: 1,
  });
  for (let i = 1; i < points.length; i += 1) {
    const scr = engine.canvasToScreen(points[i].x, points[i].y);
    engine.displayCanvas.dispatchEvent({
      type: 'pointermove',
      pointerId,
      pointerType: 'pen',
      clientX: scr.clientX,
      clientY: scr.clientY,
      pressure: 0.5,
      button: 0,
      buttons: 1,
    });
  }
  const end = engine.canvasToScreen(points[points.length - 1].x, points[points.length - 1].y);
  engine.displayCanvas.dispatchEvent({
    type: 'pointerup',
    pointerId,
    pointerType: 'pen',
    clientX: end.clientX,
    clientY: end.clientY,
    pressure: 0,
    button: 0,
    buttons: 0,
  });
}

function drawShapeDrag(engine, p0, p1, pointerId = 2) {
  const s0 = engine.canvasToScreen(p0.x, p0.y);
  const s1 = engine.canvasToScreen(p1.x, p1.y);
  engine.displayCanvas.dispatchEvent({
    type: 'pointerdown',
    pointerId,
    pointerType: 'mouse',
    clientX: s0.clientX,
    clientY: s0.clientY,
    button: 0,
    buttons: 1,
  });
  engine.displayCanvas.dispatchEvent({
    type: 'pointermove',
    pointerId,
    pointerType: 'mouse',
    clientX: s1.clientX,
    clientY: s1.clientY,
    button: 0,
    buttons: 1,
  });
  engine.displayCanvas.dispatchEvent({
    type: 'pointerup',
    pointerId,
    pointerType: 'mouse',
    clientX: s1.clientX,
    clientY: s1.clientY,
    button: 0,
    buttons: 0,
  });
}

// =============================================================================
// 1. Swatch Opacity Isolation & Individual CSS --swatch-opacity
// =============================================================================

test('1. (#349) Changing Opacity (%) updates ONLY the selected swatch and sets --swatch-opacity per button (never on #material-swatches)', async () => {
  // Verify CSS architecture in web/styles.css reads var(--swatch-opacity, 1) on each swatch's ::before
  const css = fs.readFileSync(STYLES_CSS_PATH, 'utf8');
  const beforeRule = css.match(/\.material-swatch-btn::before\s*\{([^}]*)\}/)?.[1] ?? '';
  assert.match(beforeRule, /opacity:\s*var\(--swatch-opacity,\s*1\)/);

  await withSoftPaletteEnv({}, async ({ engine, paletteStore, doc }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const opacityRange = doc.getElementById('input-material-opacity');
    const opacityNum = doc.getElementById('input-material-opacity-num');
    const getSwatchBtns = () => swatchesEl.querySelectorAll('.material-swatch-btn');

    // Container must NEVER set --swatch-opacity
    assert.equal(swatchesEl.style.getPropertyValue('--swatch-opacity'), '');

    // Default Wood Handle has 3 swatches all at 100%
    assert.deepEqual(paletteStore.getActiveMaterial().paletteColors, ['#8B5A2B', '#C19A6B', '#5C3A1E']);
    assert.deepEqual(paletteStore.getActiveMaterial().paletteOpacities, [1, 1, 1]);
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['1', '1', '1']
    );

    // Select Swatch 3 (#5C3A1E) and change Opacity (%) to 68
    getSwatchBtns()[2].click();
    opacityRange.value = '68';
    opacityRange.dispatchEvent({ type: 'input' });

    assert.equal(swatchesEl.style.getPropertyValue('--swatch-opacity'), '');
    assert.equal(engine.brushColor, '#5C3A1E');
    assert.equal(engine.brushOpacity, 0.68);
    assert.equal(opacityRange.value, '68');
    assert.equal(opacityNum.value, '68');

    const wood = paletteStore.getMaterial('mat_wood');
    assert.equal(wood.opacity, 0.68);
    assert.deepEqual(wood.paletteOpacities, [1, 1, 0.68]);

    const btns = getSwatchBtns();
    assert.deepEqual(
      btns.map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['1', '1', '0.68'],
      'ONLY Swatch 3 should visually show 0.68; Swatches 1 & 2 must remain 1'
    );
    assert.equal(btns[0].getAttribute('data-tooltip-title'), 'Saved Swatch #8B5A2B (100%)');
    assert.equal(btns[1].getAttribute('data-tooltip-title'), 'Saved Swatch #C19A6B (100%)');
    assert.equal(btns[2].getAttribute('data-tooltip-title'), 'Saved Swatch #5C3A1E (68%)');
  });
});

// =============================================================================
// 2. Switching Swatches & Materials Restores Each Swatch's Saved Opacity
// =============================================================================

test('2. (#349) Switching Swatch 3 (68%) -> Swatch 1 (100% -> 35%) -> Swatch 3 restores 68%, and material switches isolate per-swatch opacities', async () => {
  await withSoftPaletteEnv({}, async ({ engine, paletteStore, doc }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const opacityRange = doc.getElementById('input-material-opacity');
    const opacityNum = doc.getElementById('input-material-opacity-num');
    const getSwatchBtns = () => swatchesEl.querySelectorAll('.material-swatch-btn');

    // Swatch 3 -> 68%
    getSwatchBtns()[2].click();
    opacityRange.value = '68';
    opacityRange.dispatchEvent({ type: 'input' });
    assert.equal(engine.brushOpacity, 0.68);

    // Switch to Swatch 1 -> restores 100% automatically
    getSwatchBtns()[0].click();
    assert.equal(engine.brushColor, '#8B5A2B');
    assert.equal(engine.brushOpacity, 1.0);
    assert.equal(opacityRange.value, '100');
    assert.equal(opacityNum.value, '100');
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['1', '1', '0.68']
    );

    // Change Swatch 1 -> 35% via numeric input
    opacityNum.value = '35';
    opacityNum.dispatchEvent({ type: 'change' });
    assert.equal(engine.brushOpacity, 0.35);
    assert.equal(opacityRange.value, '35');
    assert.deepEqual(paletteStore.getMaterial('mat_wood').paletteOpacities, [0.35, 1, 0.68]);
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.35', '1', '0.68']
    );

    // Return to Swatch 3 -> restores 68% automatically while Swatch 1 stays 35% & Swatch 2 stays 100%
    getSwatchBtns()[2].click();
    assert.equal(engine.brushColor, '#5C3A1E');
    assert.equal(engine.brushOpacity, 0.68);
    assert.equal(opacityRange.value, '68');
    assert.equal(opacityNum.value, '68');
    assert.deepEqual(paletteStore.getMaterial('mat_wood').paletteOpacities, [0.35, 1, 0.68]);
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.35', '1', '0.68']
    );

    // Check Swatch 2 -> restores 100%
    getSwatchBtns()[1].click();
    assert.equal(engine.brushColor, '#C19A6B');
    assert.equal(engine.brushOpacity, 1.0);
    assert.equal(opacityRange.value, '100');

    // Back to Swatch 3 (68%) then switch to Metal Ornament -> independent opacities
    getSwatchBtns()[2].click();
    assert.equal(engine.brushOpacity, 0.68);

    engine.selectMaterial('mat_metal');
    assert.equal(engine.brushColor, '#B0B8C1');
    assert.equal(engine.brushOpacity, 1.0);
    assert.equal(opacityRange.value, '100');
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['1', '1', '1']
    );

    // Set Metal Swatch 2 (#6D7682) to 50%
    getSwatchBtns()[1].click();
    opacityRange.value = '50';
    opacityRange.dispatchEvent({ type: 'input' });
    assert.deepEqual(paletteStore.getMaterial('mat_metal').paletteOpacities, [1, 0.5, 1]);

    // Material list dots reflect each material's active swatch opacity
    const dots = doc.querySelectorAll('.material-color-dot');
    assert.equal(dots[0].style.backgroundColor, '#5C3A1E');
    assert.equal(dots[0].style.opacity, '0.68');
    assert.equal(dots[1].style.backgroundColor, '#6D7682');
    assert.equal(dots[1].style.opacity, '0.5');

    // Switch back to Wood -> restores Swatch 3 at 68% and all 3 wood swatches intact
    engine.selectMaterial('mat_wood');
    assert.equal(engine.brushColor, '#5C3A1E');
    assert.equal(engine.brushOpacity, 0.68);
    assert.equal(opacityRange.value, '68');
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.35', '1', '0.68']
    );
  });
});

// =============================================================================
// 3. Adding (+), SV/Hue Unsaved Color, Removing Swatches, and Delete Material Undo
// =============================================================================

test('3. (#349) Adding (+), SV/Hue unsaved colors, right-click removing, and Delete Object Undo keep paletteColors & paletteOpacities 1:1 aligned', async () => {
  await withSoftPaletteEnv({}, async ({ engine, paletteStore, doc }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const opacityRange = doc.getElementById('input-material-opacity');
    const colorChip = doc.getElementById('input-material-color');
    const addBtn = doc.getElementById('btn-add-material-color');
    const getSwatchBtns = () => swatchesEl.querySelectorAll('.material-swatch-btn');

    // Configure Swatch 1 = 40%, Swatch 3 = 70%
    opacityRange.value = '40';
    opacityRange.dispatchEvent({ type: 'input' });
    getSwatchBtns()[2].click();
    opacityRange.value = '70';
    opacityRange.dispatchEvent({ type: 'input' });
    assert.deepEqual(paletteStore.getActiveMaterial().paletteOpacities, [0.4, 1, 0.7]);

    // Pick an UNSAVED custom color via SV/Hue updateMaterial({ color }) -> preserves 70%, does NOT overwrite saved swatches
    engine.updateMaterial('mat_wood', { color: '#22AA88' });
    assert.equal(engine.brushColor, '#22AA88');
    assert.equal(engine.brushOpacity, 0.7);
    assert.deepEqual(paletteStore.getActiveMaterial().paletteOpacities, [0.4, 1, 0.7]);

    // Change opacity while on unsaved color -> updates active paint opacity ONLY, saved swatches untouched!
    opacityRange.value = '55';
    opacityRange.dispatchEvent({ type: 'input' });
    assert.equal(engine.brushOpacity, 0.55);
    assert.equal(paletteStore.getActiveMaterial().opacity, 0.55);
    assert.deepEqual(paletteStore.getActiveMaterial().paletteOpacities, [0.4, 1, 0.7]);

    // Click '+' to save the unsaved custom color -> saves with 0.55!
    addBtn.click();
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteColors,
      ['#8B5A2B', '#C19A6B', '#5C3A1E', '#22AA88']
    );
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteOpacities,
      [0.4, 1, 0.7, 0.55]
    );
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.4', '1', '0.7', '0.55']
    );

    // Click '+' on already-saved swatch -> native picker opens -> confirm NEW color #9944EE -> saved at current 0.55
    addBtn.click();
    colorChip.value = '#9944ee';
    colorChip.dispatchEvent({ type: 'change' });
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteColors,
      ['#8B5A2B', '#C19A6B', '#5C3A1E', '#22AA88', '#9944EE']
    );
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteOpacities,
      [0.4, 1, 0.7, 0.55, 0.55]
    );

    // Click '+' again -> confirm ALREADY-REGISTERED Swatch 1 (#8B5A2B) -> selects it & restores 0.4 WITHOUT overwriting!
    addBtn.click();
    colorChip.value = '#8b5a2b';
    colorChip.dispatchEvent({ type: 'change' });
    assert.equal(paletteStore.getActiveMaterial().paletteColors.length, 5);
    assert.equal(engine.brushColor, '#8B5A2B');
    assert.equal(engine.brushOpacity, 0.4);
    assert.equal(opacityRange.value, '40');
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteOpacities,
      [0.4, 1, 0.7, 0.55, 0.55]
    );

    // Right-click remove an UNSELECTED swatch (#5C3A1E at index 2) -> aligned removal, active stays #8B5A2B @ 0.4
    getSwatchBtns()[2].dispatchEvent({ type: 'contextmenu' });
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteColors,
      ['#8B5A2B', '#C19A6B', '#22AA88', '#9944EE']
    );
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteOpacities,
      [0.4, 1, 0.55, 0.55]
    );
    assert.equal(engine.brushColor, '#8B5A2B');
    assert.equal(engine.brushOpacity, 0.4);

    // Right-click remove the SELECTED swatch (#8B5A2B at index 0) -> switches to remaining #C19A6B & restores its 1.0 opacity!
    getSwatchBtns()[0].dispatchEvent({ type: 'contextmenu' });
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteColors,
      ['#C19A6B', '#22AA88', '#9944EE']
    );
    assert.deepEqual(
      paletteStore.getActiveMaterial().paletteOpacities,
      [1, 0.55, 0.55]
    );
    assert.equal(engine.brushColor, '#C19A6B');
    assert.equal(engine.brushOpacity, 1.0);
    assert.equal(opacityRange.value, '100');

    // Programmatic addMaterialPaletteColor with explicit opacity
    engine.addMaterialPaletteColor('mat_wood', '#112233', 0.25);
    assert.equal(paletteStore.getPaletteColorOpacity('mat_wood', '#112233'), 0.25);
    assert.equal(engine.brushOpacity, 0.25);

    // Delete Object -> 1-step Undo restores exact paletteColors and paletteOpacities!
    const expectedColors = paletteStore.getMaterial('mat_wood').paletteColors.slice();
    const expectedOpacities = paletteStore.getMaterial('mat_wood').paletteOpacities.slice();
    assert.equal(engine.deleteMaterial('mat_wood').ok, true);
    assert.equal(paletteStore.getMaterial('mat_wood'), null);

    engine.undo();
    const restored = paletteStore.getMaterial('mat_wood');
    assert.ok(restored);
    assert.deepEqual(restored.paletteColors, expectedColors);
    assert.deepEqual(restored.paletteOpacities, expectedOpacities);
    assert.equal(restored.color, '#112233');
    assert.equal(restored.opacity, 0.25);
    assert.equal(engine.brushOpacity, 0.25);
  });
});

// =============================================================================
// 4. Drawing Strokes, Paint Bucket Fills, Selection Fills, and Shapes Use Restored Swatch Opacity
// =============================================================================

test('4. (#349) Brush strokes, bucket fills, selection fills, and shapes render with each swatch\'s restored opacity', async () => {
  await withSoftPaletteEnv({ width: 64, height: 64 }, async ({ engine, layerStore, doc }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const opacityRange = doc.getElementById('input-material-opacity');
    const getSwatchBtns = () => swatchesEl.querySelectorAll('.material-swatch-btn');

    // Swatch 1 (#8B5A2B) -> 35%, Swatch 2 (#C19A6B) -> 100%, Swatch 3 (#5C3A1E) -> 68%
    opacityRange.value = '35';
    opacityRange.dispatchEvent({ type: 'input' });
    getSwatchBtns()[2].click();
    opacityRange.value = '68';
    opacityRange.dispatchEvent({ type: 'input' });

    const pixelAlpha = (x, y) => {
      const img = layerStore.getLayerDrawingImageData(layerStore.activeLayerId);
      return img.data[(y * 64 + x) * 4 + 3];
    };

    // (a) Brush stroke with Swatch 3 (68%) at (10, 10)
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushSize(8);
    drawBrushStroke(engine, [{ x: 10, y: 10 }, { x: 12, y: 10 }], 11);
    const alphaSwatch3 = pixelAlpha(10, 10);
    assert.ok(
      Math.abs(alphaSwatch3 - Math.round(0.68 * 255)) <= 2,
      `Expected ~173 alpha for 68% brush stroke, got ${alphaSwatch3}`
    );

    // (b) Switch to Swatch 1 (35%) and draw brush stroke at (30, 10)
    getSwatchBtns()[0].click();
    assert.equal(engine.brushOpacity, 0.35);
    drawBrushStroke(engine, [{ x: 30, y: 10 }, { x: 32, y: 10 }], 12);
    const alphaSwatch1 = pixelAlpha(30, 10);
    assert.ok(
      Math.abs(alphaSwatch1 - Math.round(0.35 * 255)) <= 2,
      `Expected ~89 alpha for 35% brush stroke, got ${alphaSwatch1}`
    );

    // (c) Switch back to Swatch 3 (68%) and draw a Rectangle shape in bottom-left
    getSwatchBtns()[2].click();
    assert.equal(engine.brushOpacity, 0.68);
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType(SHAPE_TYPES.RECTANGLE);
    engine.setShapePaintMode(SHAPE_PAINT_MODES.FILL);
    drawShapeDrag(engine, { x: 4, y: 36 }, { x: 24, y: 56 }, 13);
    const alphaShape3 = pixelAlpha(14, 46);
    assert.ok(
      Math.abs(alphaShape3 - Math.round(0.68 * 255)) <= 2,
      `Expected ~173 alpha for 68% shape fill, got ${alphaShape3}`
    );

    // (d) Switch to Swatch 2 (100%) and draw a Rectangle shape in bottom-right
    getSwatchBtns()[1].click();
    assert.equal(engine.brushOpacity, 1.0);
    drawShapeDrag(engine, { x: 36, y: 36 }, { x: 56, y: 56 }, 14);
    const alphaShape2 = pixelAlpha(46, 46);
    assert.equal(alphaShape2, 255, 'Expected opaque 255 alpha for 100% Swatch 2 shape fill');

    // (e) Paint Bucket flood fill on a fresh layer using Swatch 1 (35%)
    engine.setActiveLayer(layerStore.getLayers()[1].id);
    getSwatchBtns()[0].click();
    assert.equal(engine.brushOpacity, 0.35);
    engine.setTool(TOOLS.FILL);
    const fillRes = engine.floodFillAt(32, 32);
    assert.equal(fillRes.ok, true);
    const alphaFill1 = pixelAlpha(32, 32);
    assert.ok(
      Math.abs(alphaFill1 - Math.round(0.35 * 255)) <= 2,
      `Expected ~89 alpha for 35% flood fill, got ${alphaFill1}`
    );

    // (f) Foreground selection fill on another fresh layer using Swatch 3 (68%)
    engine.setActiveLayer(layerStore.getLayers()[2].id);
    getSwatchBtns()[2].click();
    assert.equal(engine.brushOpacity, 0.68);
    const selFillRes = engine.fillSelectionWithColor(null);
    assert.equal(selFillRes.ok, true);
    const alphaSelFill3 = pixelAlpha(32, 32);
    assert.ok(
      Math.abs(alphaSelFill3 - Math.round(0.68 * 255)) <= 2,
      `Expected ~173 alpha for 68% selection fill, got ${alphaSelFill3}`
    );
  });
});

// =============================================================================
// 5. Project Persistence, Legacy Backward Compatibility, Validation & API Contract
// =============================================================================

test('5. (#349) Project save -> restore preserves per-swatch opacities AND legacy projects without palette_opacities restore cleanly', async () => {
  await withSoftPaletteEnv({ width: 64, height: 64 }, async ({ app, engine, paletteStore, layerStore, doc }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const opacityRange = doc.getElementById('input-material-opacity');
    const getSwatchBtns = () => swatchesEl.querySelectorAll('.material-swatch-btn');

    // Set distinct per-swatch opacities on Wood Handle: [0.35, 1, 0.68], active = Swatch 3 (#5C3A1E @ 0.68)
    opacityRange.value = '35';
    opacityRange.dispatchEvent({ type: 'input' });
    getSwatchBtns()[2].click();
    opacityRange.value = '68';
    opacityRange.dispatchEvent({ type: 'input' });

    // Also set distinct per-swatch opacities on Metal Ornament: [1, 0.42, 0.85], active = Swatch 2 (#6D7682 @ 0.42)
    engine.selectMaterial('mat_metal');
    getSwatchBtns()[2].click();
    opacityRange.value = '85';
    opacityRange.dispatchEvent({ type: 'input' });
    getSwatchBtns()[1].click();
    opacityRange.value = '42';
    opacityRange.dispatchEvent({ type: 'input' });

    // Switch back to Wood Handle (Swatch 3 @ 68%) before saving
    engine.selectMaterial('mat_wood');
    assert.equal(engine.brushColor, '#5C3A1E');
    assert.equal(engine.brushOpacity, 0.68);

    // Serialize project JSON
    const jsonText = serializeProjectToJson(app, { savedAt: '2027-01-02T00:00:00.000Z' });
    const parsed = JSON.parse(jsonText);
    const savedWood = parsed.palette.materials.find((m) => m.id === 'mat_wood');
    const savedMetal = parsed.palette.materials.find((m) => m.id === 'mat_metal');
    assert.deepEqual(savedWood.palette_opacities, [0.35, 1, 0.68]);
    assert.equal(savedWood.opacity, 0.68);
    assert.deepEqual(savedMetal.palette_opacities, [1, 0.42, 0.85]);
    assert.equal(savedMetal.opacity, 0.42);

    // Wipe live state completely
    engine.updateMaterial('mat_wood', { opacity: 1.0, paletteOpacities: [1, 1, 1] });
    engine.updateMaterial('mat_metal', { opacity: 1.0, paletteOpacities: [1, 1, 1] });

    // Reload via official loadProjectIntoApp pipeline
    const loadRes = await loadProjectIntoApp(app, jsonText);
    assert.equal(loadRes.ok, true, `loadProjectIntoApp failed: ${loadRes.message || ''}`);

    assert.equal(paletteStore.activeMaterialId, 'mat_wood');
    assert.deepEqual(paletteStore.getMaterial('mat_wood').paletteOpacities, [0.35, 1, 0.68]);
    assert.deepEqual(paletteStore.getMaterial('mat_metal').paletteOpacities, [1, 0.42, 0.85]);
    assert.equal(engine.brushColor, '#5C3A1E');
    assert.equal(engine.brushOpacity, 0.68);
    assert.equal(opacityRange.value, '68');
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.35', '1', '0.68']
    );

    // Verify switching swatches after reload restores exact saved opacities
    getSwatchBtns()[0].click();
    assert.equal(engine.brushOpacity, 0.35);
    assert.equal(opacityRange.value, '35');
    engine.selectMaterial('mat_metal');
    assert.equal(engine.brushColor, '#6D7682');
    assert.equal(engine.brushOpacity, 0.42);
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['1', '0.42', '0.85']
    );

    // --- Legacy v1 project JSON WITHOUT palette_opacities ---
    const legacyObj = JSON.parse(jsonText);
    for (const mat of legacyObj.palette.materials) {
      delete mat.palette_opacities;
      delete mat.paletteOpacities;
    }
    legacyObj.palette.materials[0].opacity = 0.72;
    legacyObj.palette.materials[1].opacity = 0.55;
    legacyObj.settings.brush.opacity = 0.72;

    const legacyLoadRes = await loadProjectIntoApp(app, JSON.stringify(legacyObj));
    assert.equal(legacyLoadRes.ok, true, `Legacy project load failed: ${legacyLoadRes.message || ''}`);
    assert.deepEqual(paletteStore.getMaterial('mat_wood').paletteOpacities, [0.72, 0.72, 0.72]);
    assert.deepEqual(paletteStore.getMaterial('mat_metal').paletteOpacities, [0.55, 0.55, 0.55]);
    assert.equal(engine.brushOpacity, 0.72);
    assert.deepEqual(
      getSwatchBtns().map((b) => b.style.getPropertyValue('--swatch-opacity')),
      ['0.72', '0.72', '0.72']
    );

    // Editing one swatch after legacy load only updates that swatch
    getSwatchBtns()[0].click();
    opacityRange.value = '25';
    opacityRange.dispatchEvent({ type: 'input' });
    assert.deepEqual(paletteStore.getMaterial('mat_wood').paletteOpacities, [0.25, 0.72, 0.72]);

    // --- Direct PaletteStore.deserialize() legacy compatibility ---
    const directStore = new PaletteStore({ initialMaterials: [] });
    directStore.deserialize({
      version: 1,
      activeMaterialId: 'mat_legacy',
      materials: [
        {
          id: 'mat_legacy',
          maskIndex: 1,
          name: 'Legacy Mat',
          prompt: 'stone',
          color: '#777777',
          palette_colors: ['#777777', '#999999'],
          opacity: 0.64,
        },
      ],
    });
    assert.deepEqual(directStore.getMaterial('mat_legacy').paletteOpacities, [0.64, 0.64]);

    // --- Validation rejects malformed palette_opacities ---
    const badTypeObj = JSON.parse(jsonText);
    badTypeObj.palette.materials[0].palette_opacities = 'not-an-array';
    const badTypeRes = validateAndParseProject(badTypeObj);
    assert.equal(badTypeRes.ok, false);
    assert.equal(badTypeRes.code, 'INVALID_MATERIAL');

    const badRangeObj = JSON.parse(jsonText);
    badRangeObj.palette.materials[0].palette_opacities = [0.35, 1.5, 0.68];
    const badRangeRes = validateAndParseProject(badRangeObj);
    assert.equal(badRangeRes.ok, false);
    assert.equal(badRangeRes.code, 'INVALID_MATERIAL');

    // --- buildBlankProjectBundle includes aligned palette_opacities ---
    const blank = buildBlankProjectBundle({ width: 64, height: 64 });
    const blankValid = validateAndParseProject(blank.projectData);
    assert.equal(blankValid.ok, true);
    for (const mat of blank.projectData.palette.materials) {
      assert.equal(mat.palette_opacities.length, mat.palette_colors.length);
    }

    // --- Server /generate API export keeps strict ALLOWED_MATERIAL_KEYS compatibility ---
    const exportedMats = layerStore.exportLayerMaterials(layerStore.activeLayerId, paletteStore, {
      includeEmpty: true,
    });
    assert.ok(exportedMats.length >= 2);
    for (const em of exportedMats) {
      assert.equal('palette_opacities' in em, false, 'exportLayerMaterials must not add unsupported keys to /generate payload');
      assert.equal(typeof em.opacity, 'number');
    }
    assert.equal(exportedMats[0].opacity, 0.25);
  });
});
