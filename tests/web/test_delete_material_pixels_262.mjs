/**
 * Executable Node.js (v24+) automated verification suite for Issue #262:
 * Deleting an object via the Object list "x" button (`engine.deleteMaterial`) erases
 * all pixels belonging to that object across ALL layers (including hidden layers,
 * hand-drawn strokes, placed images, and committed AI results) strictly by semantic
 * `maskIndex`, with atomic 1-step Undo/Redo, stale preview rejection, `.assetink.json`
 * persistence, transparent PNG export, and zero `#227` Place Image regression.
 *
 * Run with: node --test tests/web/test_delete_material_pixels_262.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { TOOLS } from '../../web/src/canvas/engine.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import { createAssetInkApp } from '../../web/src/app.js';
import { AutoPreviewScheduler } from '../../web/src/editor/autoPreviewScheduler.js';
import { ConnectionManager, CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { exportLayerDirect, compareLayerToExportedPng } from '../../web/src/storage/pngExport.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Real 8-bit Straight-Alpha RGBA PNG Encoder / Decoder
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
  return Buffer.concat([
    sig,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]).toString('base64');
}

function decodePngBase64ToSoftCanvas(pngBase64) {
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
  const c = new MockElement('canvas', null);
  c.width = width;
  c.height = height;
  c._pixels = pixels;
  c.naturalWidth = width;
  c.naturalHeight = height;
  return c;
}

// =============================================================================
// Pixel-Backed Software 2D Canvas + Minimal DOM Harness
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

  if (op === 'source-in') {
    const outA = sa * da;
    dst[p] = outA > 0 ? sr : 0;
    dst[p + 1] = outA > 0 ? sg : 0;
    dst[p + 2] = outA > 0 ? sb : 0;
    dst[p + 3] = Math.round(outA * 255);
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
    this._circle = null;
    this._matrix = [1, 0, 0, 1, 0, 0];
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
      matrix: this._matrix.slice(),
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
    if (st.matrix) this._matrix = st.matrix;
  }

  setTransform(a = 1, b = 0, c = 0, d = 1, e = 0, f = 0) {
    this._matrix = [a, b, c, d, e, f];
  }
  resetTransform() {
    this._matrix = [1, 0, 0, 1, 0, 0];
  }
  scale(sx, sy) {
    this._matrix[0] *= sx;
    this._matrix[1] *= sx;
    this._matrix[2] *= sy;
    this._matrix[3] *= sy;
  }
  translate(tx, ty) {
    this._matrix[4] += this._matrix[0] * tx + this._matrix[2] * ty;
    this._matrix[5] += this._matrix[1] * tx + this._matrix[3] * ty;
  }
  rotate(angle) {
    const cos = Math.abs(Math.cos(angle)) < 1e-12 ? 0 : Math.cos(angle);
    const sin = Math.abs(Math.sin(angle)) < 1e-12 ? 0 : Math.sin(angle);
    const [a, b, c, d, e, f] = this._matrix;
    this._matrix = [
      a * cos + c * sin,
      b * cos + d * sin,
      -a * sin + c * cos,
      -b * sin + d * cos,
      e,
      f,
    ];
  }
  clip() {}
  setLineDash() {}
  stroke() {}
  strokeRect() {}
  rect() {}
  beginPath() {
    this._circle = null;
  }
  moveTo() {}
  lineTo() {}
  closePath() {}
  arc(cx, cy, r) {
    this._circle = { cx, cy, r };
  }
  quadraticCurveTo() {}
  bezierCurveTo() {}
  createPattern() {
    return {};
  }
  createLinearGradient() {
    return { addColorStop() {} };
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

  fill() {
    if (!this._circle) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const { cx, cy, r } = this._circle;
    const rSq = r * r;
    const x0 = Math.max(0, Math.floor(cx - r));
    const y0 = Math.max(0, Math.floor(cy - r));
    const x1 = Math.min(cw, Math.ceil(cx + r));
    const y1 = Math.min(ch, Math.ceil(cy + r));
    for (let py = y0; py < y1; py += 1) {
      const dy = py + 0.5 - cy;
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const dx = px + 0.5 - cx;
        if (dx * dx + dy * dy <= rSq) {
          compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
        }
      }
    }
  }

  createImageData(w, h) {
    return new SoftImageData(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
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

  putImageData(imgData, dx = 0, dy = 0) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ox = Math.floor(dx);
    const oy = Math.floor(dy);
    const sw = imgData.width;
    const sh = imgData.height;
    const src = imgData.data;
    for (let row = 0; row < sh; row += 1) {
      const ty = oy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const tx = ox + col;
        if (tx < 0 || tx >= cw) continue;
        const sp = (row * sw + col) * 4;
        const dp = (ty * cw + tx) * 4;
        buf[dp] = src[sp];
        buf[dp + 1] = src[sp + 1];
        buf[dp + 2] = src[sp + 2];
        buf[dp + 3] = src[sp + 3];
      }
    }
  }

  drawImage(source, dx = 0, dy = 0, dw = undefined, dh = undefined) {
    if (!source || !source._pixels) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = source.width;
    const sh = source.height;
    const src = source._pixels;

    if (dw === undefined || dh === undefined || (dw === sw && dh === sh)) {
      const ox = Math.floor(dx);
      const oy = Math.floor(dy);
      for (let row = 0; row < sh; row += 1) {
        const ty = oy + row;
        if (ty < 0 || ty >= ch) continue;
        for (let col = 0; col < sw; col += 1) {
          const tx = ox + col;
          if (tx < 0 || tx >= cw) continue;
          const sp = (row * sw + col) * 4;
          const sa = (src[sp + 3] / 255) * this.globalAlpha;
          compositePixel(
            buf,
            (ty * cw + tx) * 4,
            src[sp],
            src[sp + 1],
            src[sp + 2],
            sa,
            this.globalCompositeOperation
          );
        }
      }
      return;
    }

    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dw));
    const y1 = Math.min(ch, Math.ceil(dy + dh));
    for (let ty = y0; ty < y1; ty += 1) {
      const v = (ty + 0.5 - dy) / dh;
      if (v < 0 || v >= 1) continue;
      const sy = Math.min(sh - 1, Math.max(0, Math.floor(v * sh)));
      for (let tx = x0; tx < x1; tx += 1) {
        const u = (tx + 0.5 - dx) / dw;
        if (u < 0 || u >= 1) continue;
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(u * sw)));
        const sp = (sy * sw + sx) * 4;
        const sa = (src[sp + 3] / 255) * this.globalAlpha;
        compositePixel(
          buf,
          (ty * cw + tx) * 4,
          src[sp],
          src[sp + 1],
          src[sp + 2],
          sa,
          this.globalCompositeOperation
        );
      }
    }
  }
}

function createMockClassList(el) {
  const set = new Set((el._attrs.get('class') || '').split(/\s+/).filter(Boolean));
  const sync = () => el._attrs.set('class', [...set].join(' '));
  return {
    add(...names) {
      for (const n of names) if (n) set.add(n);
      sync();
    },
    remove(...names) {
      for (const n of names) set.delete(n);
      sync();
    },
    toggle(name, force) {
      if (force === undefined) {
        if (set.has(name)) {
          set.delete(name);
          sync();
          return false;
        }
        set.add(name);
        sync();
        return true;
      }
      if (force) set.add(name);
      else set.delete(name);
      sync();
      return Boolean(force);
    },
    contains(name) {
      return set.has(name);
    },
    _resetFromString(str) {
      set.clear();
      for (const n of String(str || '').split(/\s+/)) if (n) set.add(n);
      sync();
    },
    toString() {
      return [...set].join(' ');
    },
  };
}

function matchesSimpleSelector(el, selector) {
  const s = selector.trim();
  if (s.startsWith('#')) return el.id === s.slice(1);
  const attrMatch = s.match(/^(\.[A-Za-z0-9_-]+)?\[([A-Za-z0-9_-]+)(?:="([^"]+)")?\]$/);
  if (attrMatch) {
    const [, cls, attr, val] = attrMatch;
    if (cls && !el.classList.contains(cls.slice(1))) return false;
    if (!el._attrs.has(attr)) return false;
    if (val !== undefined && el._attrs.get(attr) !== val) return false;
    return true;
  }
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  return el.tagName === s.toUpperCase();
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDocument;
    this._attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) this._attrs.set(k, String(v));
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.dataset = {};
    this._captureListeners = new Map();
    this._bubbleListeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.isContentEditable = this._attrs.get('contenteditable') === 'true';
    this._textContent = '';
    this._innerHTML = '';
    this._width = Number(this._attrs.get('width') || 300);
    this._height = Number(this._attrs.get('height') || 150);
    this._pixels = null;
    this._capturedPointers = new Set();
    this._rect = { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
    this._rectProvider = null;

    for (const [k, v] of this._attrs.entries()) {
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[camel] = v;
      }
    }
  }

  get width() {
    return this._width;
  }
  set width(val) {
    this._width = Number(val);
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
  }
  get height() {
    return this._height;
  }
  set height(val) {
    this._height = Number(val);
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
  }
  get id() {
    return this._attrs.get('id') || '';
  }
  set id(val) {
    this._attrs.set('id', String(val));
    if (this.ownerDocument) this.ownerDocument._indexId(this);
  }
  get className() {
    return this.classList.toString();
  }
  set className(val) {
    this.classList._resetFromString(val);
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(val) {
    this._textContent = String(val);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }
  get innerHTML() {
    return this._innerHTML;
  }
  set innerHTML(val) {
    this._innerHTML = String(val);
    if (val === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }
  get clientWidth() {
    return this.getBoundingClientRect().width;
  }
  get clientHeight() {
    return this.getBoundingClientRect().height;
  }

  setAttribute(name, value) {
    const str = String(value);
    this._attrs.set(name, str);
    if (name === 'id') this.id = str;
    else if (name === 'class') this.className = str;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'value') this.value = str;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = str;
    }
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'open') this.open = false;
    if (name === 'title') this.title = '';
  }
  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._registerSubtree(child);
    return child;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx !== -1) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }
  addEventListener(type, fn, opts) {
    const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
    const map = capture ? this._captureListeners : this._bubbleListeners;
    if (!map.has(type)) map.set(type, new Set());
    map.get(type).add(fn);
  }
  removeEventListener(type, fn, opts) {
    const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
    const map = capture ? this._captureListeners : this._bubbleListeners;
    const set = map.get(type);
    if (set) set.delete(fn);
  }
  dispatchEvent(ev) {
    const event = { bubbles: true, defaultPrevented: false, _stopped: false, ...ev };
    if (!event.target) event.target = this;
    if (!event.preventDefault) {
      event.preventDefault = () => {
        event.defaultPrevented = true;
      };
    }
    if (!event.stopPropagation) {
      event.stopPropagation = () => {
        event._stopped = true;
      };
    }
    const chain = [];
    let cur = this;
    while (cur) {
      chain.unshift(cur);
      cur = cur.parentNode;
    }
    for (const node of chain) {
      if (event._stopped) break;
      const set = node._captureListeners.get(event.type);
      if (set) {
        for (const fn of [...set]) {
          fn(event);
          if (event._stopped) break;
        }
      }
    }
    for (let i = chain.length - 1; i >= 0; i -= 1) {
      if (event._stopped) break;
      const node = chain[i];
      const set = node._bubbleListeners.get(event.type);
      if (set) {
        for (const fn of [...set]) {
          fn(event);
          if (event._stopped) break;
        }
      }
      if (!event.bubbles) break;
    }
    return !event.defaultPrevented;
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
  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this, bubbles: true });
  }
  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (matchesSimpleSelector(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (matchesSimpleSelector(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  getContext(kind) {
    if (kind === '2d') {
      if (!this._ctx2d) this._ctx2d = new Soft2DContext(this);
      return this._ctx2d;
    }
    return null;
  }
  toDataURL() {
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    return `data:image/png;base64,${encodeRgbaToPngBase64(buf, this.width, this.height)}`;
  }
  toBlob(cb) {
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    const b64 = encodeRgbaToPngBase64(buf, this.width, this.height);
    cb(new Blob([Buffer.from(b64, 'base64')], { type: 'image/png' }));
  }
  getBoundingClientRect() {
    if (typeof this._rectProvider === 'function') return this._rectProvider();
    return this._rect;
  }
  showModal() {
    this.open = true;
  }
  close() {
    this.open = false;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    _byId: new Map(),
    _captureListeners: new Map(),
    _bubbleListeners: new Map(),
    hidden: false,
    activeElement: null,
    body: null,
    _indexId(el) {
      if (el.id) this._byId.set(el.id, el);
    },
    _registerSubtree(el) {
      this._indexId(el);
      for (const c of el.children) this._registerSubtree(c);
    },
    createElement(tag) {
      return new MockElement(tag, this);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, this);
    },
    getElementById(id) {
      return this._byId.get(id) || null;
    },
    querySelectorAll(sel) {
      return this.body ? this.body.querySelectorAll(sel) : [];
    },
    querySelector(sel) {
      return this.body ? this.body.querySelector(sel) : null;
    },
    addEventListener(type, fn, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const map = capture ? this._captureListeners : this._bubbleListeners;
      if (!map.has(type)) map.set(type, new Set());
      map.get(type).add(fn);
    },
    removeEventListener(type, fn, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const map = capture ? this._captureListeners : this._bubbleListeners;
      const set = map.get(type);
      if (set) set.delete(fn);
    },
  };

  doc.body = new MockElement('body', doc);
  const bodyMatch = html.match(/<body>([\s\S]*?)<\/body>/i);
  assert.ok(bodyMatch, 'web/index.html must contain <body>');

  const voidTags = new Set(['input', 'path', 'br', 'hr', 'img', 'meta', 'link']);
  const cleaned = bodyMatch[1].replace(/<!--[\s\S]*?-->/g, '');
  const tagRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>/g;
  const stack = [doc.body];
  let match;
  while ((match = tagRe.exec(cleaned)) !== null) {
    const [, isClose, rawTag, rawAttrs] = match;
    const tag = rawTag.toLowerCase();
    if (tag === 'script') continue;
    if (isClose) {
      while (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() !== tag) stack.pop();
      if (stack.length > 1) stack.pop();
      continue;
    }
    const attrs = {};
    const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      if (am[1] === '/') continue;
      attrs[am[1]] = am[2] !== undefined ? am[2] : '';
    }
    const el = new MockElement(tag, doc, attrs);
    stack[stack.length - 1].appendChild(el);
    if (!rawAttrs.trim().endsWith('/') && !voidTags.has(tag)) stack.push(el);
  }
  return doc;
}

async function withStudioApp({ canvasW = 64, canvasH = 64 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const winCapture = new Map();
  const winBubble = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 2,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, listener, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const map = capture ? winCapture : winBubble;
      if (!map.has(type)) map.set(type, new Set());
      map.get(type).add(listener);
    },
    removeEventListener(type, listener, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const map = capture ? winCapture : winBubble;
      const set = map.get(type);
      if (set) set.delete(listener);
    },
    dispatchKeyDown(init) {
      const ev = {
        type: 'keydown',
        key: '',
        code: '',
        shiftKey: false,
        ctrlKey: false,
        metaKey: false,
        altKey: false,
        repeat: false,
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
        stopPropagation() {},
        ...init,
      };
      const cap = winCapture.get('keydown');
      if (cap) for (const l of [...cap]) l(ev);
      const bub = winBubble.get('keydown');
      if (bub) for (const l of [...bub]) l(ev);
      return ev;
    },
    matchMedia(query) {
      const maxW = query.match(/max-width:\s*(\d+)px/);
      return {
        media: query,
        matches: maxW ? win.innerWidth <= Number(maxW[1]) : false,
        addEventListener() {},
        removeEventListener() {},
      };
    },
  };

  const viewportEl = doc.getElementById('canvas-viewport');
  const displayCanvas = doc.getElementById('display-canvas');
  const vpRect = { left: 48, top: 42, width: 800, height: 600, right: 848, bottom: 642 };
  viewportEl._rectProvider = () => vpRect;
  displayCanvas._rectProvider = () => vpRect;

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    Image: globalThis.Image,
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = (cb) => {
    cb();
    return 1;
  };
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;
  globalThis.Image = class MockPngImage {
    set src(val) {
      this._src = val;
      const decoded = decodePngBase64ToSoftCanvas(val);
      this.width = decoded.width;
      this.height = decoded.height;
      this.naturalWidth = decoded.width;
      this.naturalHeight = decoded.height;
      this._pixels = decoded._pixels;
      if (typeof this.onload === 'function') this.onload();
    }
    get src() {
      return this._src;
    }
  };

  const app = createAssetInkApp(doc);
  try {
    app.engine.newDocument(canvasW, canvasH);
    await fn({ app, doc, win, displayCanvas, viewportEl });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

// =============================================================================
// Pixel & Fixture Helpers
// =============================================================================

function getPixel(canvas, x, y) {
  const ctx = canvas.getContext('2d');
  const buf = ctx._ensureBuffer();
  const p = (y * canvas.width + x) * 4;
  return [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]];
}

function cloneCanvasPixels(canvas) {
  const ctx = canvas.getContext('2d');
  return new Uint8ClampedArray(ctx._ensureBuffer());
}

function countDiffs(a, b) {
  assert.equal(a.length, b.length);
  let diffs = 0;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) diffs += 1;
  }
  return diffs;
}

function paintRect(layer, x, y, w, h, color, maskIndex, { target = 'drawing', alpha = 1.0 } = {}) {
  const ctx = target === 'committed' ? layer.committedCtx : layer.drawingCtx;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.fillRect(x, y, w, h);
  ctx.restore();
  if (maskIndex !== null && maskIndex !== undefined) {
    for (let py = y; py < y + h; py += 1) {
      for (let px = x; px < x + w; px += 1) {
        layer.semanticMask.set(px, py, maskIndex);
      }
    }
  }
}

function makePlacedImageFixture(doc) {
  const c = doc.createElement('canvas');
  c.width = 16;
  c.height = 16;
  const ctx = c.getContext('2d');
  // Multi-color sprite with transparent outer margin and interior hole
  ctx.fillStyle = '#8B5A2B'; // Same brown as Umbrella/Ribbon
  ctx.fillRect(2, 2, 12, 4);
  ctx.fillStyle = '#10B981'; // Emerald body
  ctx.fillRect(2, 6, 12, 8);
  ctx.clearRect(6, 8, 4, 4); // Interior transparent hole
  return c;
}

function makeSolidReferencePngBase64(r = 139, g = 90, b = 43, a = 255) {
  const rgba = new Uint8ClampedArray(4 * 4 * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r;
    rgba[i + 1] = g;
    rgba[i + 2] = b;
    rgba[i + 3] = a;
  }
  return encodeRgbaToPngBase64(rgba, 4, 4);
}

function makePointer(type, engine, canvasX, canvasY, pointerId = 1) {
  const screen = engine.canvasToScreen(canvasX, canvasY);
  return {
    type,
    pointerId,
    pointerType: 'mouse',
    button: 0,
    buttons: type === 'pointerup' ? 0 : 1,
    clientX: screen.clientX,
    clientY: screen.clientY,
    pressure: type === 'pointerup' ? 0 : 0.5,
    timeStamp: Date.now(),
    isPrimary: true,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    bubbles: true,
  };
}

// =============================================================================
// Tests
// =============================================================================

test('Issue #262 (1): Same-color Umbrella + Ribbon + multi-color handle + overpaint + unassigned pixels via "x" button', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();

    // Configure Umbrella & Ribbon with the EXACT SAME brown hex color (#8B5A2B)
    const SHARED_BROWN = '#8B5A2B';
    const HANDLE_GREEN = '#2E7D32';
    const UNASSIGNED_BLUE = '#1D4ED8';

    engine.updateMaterial('mat_wood', {
      name: 'Umbrella',
      prompt: 'classic brown umbrella with dark green handle',
      color: SHARED_BROWN,
      paletteColors: [SHARED_BROWN, HANDLE_GREEN],
    });
    engine.updateMaterial('mat_metal', {
      name: 'Ribbon',
      prompt: 'satin brown ribbon bow',
      color: SHARED_BROWN,
      paletteColors: [SHARED_BROWN],
    });

    const umbrella = paletteStore.getMaterial('mat_wood');
    const ribbon = paletteStore.getMaterial('mat_metal');
    assert.equal(umbrella.color, SHARED_BROWN);
    assert.equal(ribbon.color, SHARED_BROWN);
    assert.notEqual(umbrella.maskIndex, ribbon.maskIndex);

    // 1. Paint Umbrella canopy in brown (x=8..35, y=8..23)
    paintRect(layer, 8, 8, 28, 16, SHARED_BROWN, umbrella.maskIndex);
    // 2. Paint Umbrella handle in a DIFFERENT color (#2E7D32) (x=20..23, y=24..47)
    paintRect(layer, 20, 24, 4, 24, HANDLE_GREEN, umbrella.maskIndex);
    // 3. Paint Ribbon in the EXACT SAME brown (#8B5A2B):
    //    - Separate block INSIDE Umbrella's bounding box (x=10..17, y=28..39)!
    paintRect(layer, 10, 28, 8, 12, SHARED_BROWN, ribbon.maskIndex);
    //    - Overpainting part of Umbrella canopy (x=26..33, y=14..19) -> reassigned to Ribbon!
    paintRect(layer, 26, 14, 8, 6, SHARED_BROWN, ribbon.maskIndex);
    //    - Separate block outside Umbrella bbox (x=42..53, y=10..21)
    paintRect(layer, 42, 10, 12, 12, SHARED_BROWN, ribbon.maskIndex);
    // 4. Paint unassigned pixels (maskIndex === 0) both inside & outside Umbrella's bbox
    paintRect(layer, 26, 30, 6, 6, UNASSIGNED_BLUE, 0);
    paintRect(layer, 44, 44, 8, 8, SHARED_BROWN, 0);

    layerStore.incrementEditRevision(layer.id);

    const beforeDrawing = cloneCanvasPixels(layer.drawingCanvas);
    const beforeMask = layer.semanticMask.cloneData();

    // Select Ribbon, then click the "x" button on Umbrella's row in Object Palette DOM
    engine.selectMaterial(ribbon.id);
    assert.equal(paletteStore.activeMaterialId, ribbon.id);

    const findMaterialRow = (matId) =>
      doc
        .getElementById('material-list')
        .querySelectorAll('.material-item')
        .find((el) => el.dataset.materialId === matId) || null;

    const umbrellaRow = findMaterialRow('mat_wood');
    assert.ok(umbrellaRow, 'Umbrella row must exist in #material-list');
    const delBtn = umbrellaRow.querySelector('.material-delete-btn');
    assert.ok(delBtn && !delBtn.disabled, 'Umbrella delete button must be enabled');
    delBtn.click();

    // Umbrella removed from list; Ribbon stays active
    assert.equal(paletteStore.getMaterial(umbrella.id), null);
    assert.equal(paletteStore.getMaterials().length, 1);
    assert.equal(paletteStore.activeMaterialId, ribbon.id);
    assert.equal(findMaterialRow('mat_wood'), null);

    // Exhaustive pixel-by-pixel check across the entire 64x64 canvas!
    const afterDrawing = cloneCanvasPixels(layer.drawingCanvas);
    const afterCommitted = cloneCanvasPixels(layer.committedCanvas);
    let erasedPixels = 0;
    let preservedRibbonPixels = 0;
    let preservedUnassignedPixels = 0;

    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const idx = y * 64 + x;
        const p = idx * 4;
        const prevTag = beforeMask[idx];
        const nextTag = layer.semanticMask.data[idx];

        if (prevTag === umbrella.maskIndex) {
          assert.deepEqual(
            [afterDrawing[p], afterDrawing[p + 1], afterDrawing[p + 2], afterDrawing[p + 3]],
            [0, 0, 0, 0],
            `Umbrella drawing pixel at (${x},${y}) must be transparent (0,0,0,0)`
          );
          assert.deepEqual(
            [afterCommitted[p], afterCommitted[p + 1], afterCommitted[p + 2], afterCommitted[p + 3]],
            [0, 0, 0, 0],
            `Umbrella committed pixel at (${x},${y}) must be transparent (0,0,0,0)`
          );
          assert.equal(nextTag, 0, `Umbrella semanticMask at (${x},${y}) must be cleared to 0`);
          erasedPixels += 1;
        } else {
          assert.deepEqual(
            [afterDrawing[p], afterDrawing[p + 1], afterDrawing[p + 2], afterDrawing[p + 3]],
            [beforeDrawing[p], beforeDrawing[p + 1], beforeDrawing[p + 2], beforeDrawing[p + 3]],
            `Non-umbrella pixel at (${x},${y}) (tag=${prevTag}) must remain bit-for-bit identical`
          );
          assert.equal(nextTag, prevTag, `Non-umbrella semanticMask at (${x},${y}) must be untouched`);
          if (prevTag === ribbon.maskIndex) preservedRibbonPixels += 1;
          else if (beforeDrawing[p + 3] > 0) preservedUnassignedPixels += 1;
        }
      }
    }

    assert.ok(erasedPixels > 0, 'Must have erased Umbrella pixels (both canopy & handle)');
    assert.ok(preservedRibbonPixels > 0, 'Must have preserved Ribbon pixels');
    assert.ok(preservedUnassignedPixels > 0, 'Must have preserved unassigned pixels');

    // Spot check specific regions:
    // Umbrella brown canopy (12, 12) -> erased
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 12), [0, 0, 0, 0]);
    // Umbrella green handle (21, 35) -> erased
    assert.deepEqual(getPixel(layer.drawingCanvas, 21, 35), [0, 0, 0, 0]);
    // Ribbon same-brown block inside Umbrella bbox (12, 32) -> preserved!
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 32), [139, 90, 43, 255]);
    assert.equal(layer.semanticMask.get(12, 32), ribbon.maskIndex);
    // Ribbon overpainted region on Umbrella canopy (28, 16) -> preserved!
    assert.deepEqual(getPixel(layer.drawingCanvas, 28, 16), [139, 90, 43, 255]);
    assert.equal(layer.semanticMask.get(28, 16), ribbon.maskIndex);
    // Unassigned blue pixel inside Umbrella bbox (28, 32) -> preserved!
    assert.deepEqual(getPixel(layer.drawingCanvas, 28, 32), [29, 78, 216, 255]);
    assert.equal(layer.semanticMask.get(28, 32), 0);
  });
});

test('Issue #262 (2): Multi-layer deletion covers visible + hidden layers, hand-drawn + committed AI + placed images, without touching unaffected layers', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, layerStore, paletteStore } = app;
    const targetMat = paletteStore.getMaterial('mat_wood');
    const otherMat = paletteStore.getMaterial('mat_metal');

    // Layer 1 (visible): committed AI result + hand-drawn stroke on top
    const layer1 = layerStore.getActiveLayer();
    paintRect(layer1, 4, 4, 20, 20, '#8B5A2B', targetMat.maskIndex);
    paintRect(layer1, 30, 4, 20, 20, '#B0B8C1', otherMat.maskIndex);
    // Commit AI generation onto Layer 1 (moves artwork into committedCanvas & clears drawingCanvas)
    const aiCanvas1 = doc.createElement('canvas');
    aiCanvas1.width = 64;
    aiCanvas1.height = 64;
    const aiCtx1 = aiCanvas1.getContext('2d');
    aiCtx1.fillStyle = '#9A6324';
    aiCtx1.fillRect(4, 4, 20, 20);
    aiCtx1.fillStyle = '#C0C8D0';
    aiCtx1.fillRect(30, 4, 20, 20);
    assert.equal(engine.commitLayerGeneration(layer1.id, aiCanvas1).ok, true);
    // Add hand-drawn strokes on top of committed AI pixels on Layer 1
    paintRect(layer1, 8, 28, 12, 12, '#22C55E', targetMat.maskIndex, { target: 'drawing' });
    paintRect(layer1, 30, 28, 12, 12, '#3B82F6', otherMat.maskIndex, { target: 'drawing' });
    layerStore.incrementEditRevision(layer1.id);

    // Layer 2 (HIDDEN: visible = false): BOTH committed AI pixels AND hand-drawn pixels
    const layer2 = layerStore.getLayers()[1];
    engine.renameLayer(layer2.id, 'Hidden Layer');
    engine.setActiveLayer(layer2.id);
    paintRect(layer2, 6, 6, 16, 16, '#8B5A2B', targetMat.maskIndex, { target: 'committed' });
    paintRect(layer2, 36, 6, 16, 16, '#8B5A2B', otherMat.maskIndex, { target: 'committed' });
    paintRect(layer2, 6, 36, 16, 16, '#F59E0B', targetMat.maskIndex, { target: 'drawing' });
    paintRect(layer2, 36, 36, 16, 16, '#8B5A2B', otherMat.maskIndex, { target: 'drawing' });
    layerStore.incrementEditRevision(layer2.id);
    engine.setLayerVisible(layer2.id, false);
    assert.equal(layer2.visible, false);

    // Layer 3 (visible, UNAFFECTED): ONLY otherMat pixels + active fresh preview
    const layer3 = layerStore.getLayers()[2];
    engine.renameLayer(layer3.id, 'Unaffected Layer');
    engine.setActiveLayer(layer3.id);
    paintRect(layer3, 10, 10, 16, 16, '#8B5A2B', otherMat.maskIndex, { target: 'drawing' });
    const rev3Before = layerStore.incrementEditRevision(layer3.id);
    const preview3 = doc.createElement('canvas');
    preview3.width = 64;
    preview3.height = 64;
    preview3.getContext('2d').fillStyle = '#EAB308';
    preview3.getContext('2d').fillRect(10, 10, 16, 16);
    assert.equal(engine.applyLayerPreview(layer3.id, rev3Before, preview3).accepted, true);

    // Layer 4 (Placed Image #227) + extra targetMat stroke painted on placedLayer
    const placedFixture = makePlacedImageFixture(doc);
    assert.equal(engine.beginImagePlacement(placedFixture, 'Placed Sprite').ok, true);
    win.dispatchKeyDown({ key: 'Enter' });
    const placedLayer = layerStore.getActiveLayer();
    const placedMat = paletteStore.getActiveMaterial();
    assert.equal(placedMat.name, 'Embedded Image');
    paintRect(placedLayer, 2, 2, 8, 8, '#EF4444', targetMat.maskIndex, { target: 'drawing' });
    layerStore.incrementEditRevision(placedLayer.id);

    const rev1Before = layer1.editRevision;
    const rev2Before = layer2.editRevision;
    const revPlacedBefore = placedLayer.editRevision;

    // Delete targetMat -> must erase targetMat across Layer 1, hidden Layer 2, and Layer 4!
    const delRes = engine.deleteMaterial(targetMat.id);
    assert.equal(delRes.ok, true);
    assert.deepEqual(
      [...delRes.affectedLayerIds].sort(),
      [layer1.id, layer2.id, placedLayer.id].sort()
    );
    assert.ok(delRes.clearedCount > 0);

    // Layer 1: targetMat erased in BOTH committedCanvas & drawingCanvas; otherMat intact!
    assert.deepEqual(getPixel(layer1.committedCanvas, 10, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer1.drawingCanvas, 12, 32), [0, 0, 0, 0]);
    assert.equal(layer1.semanticMask.countPixels(targetMat.maskIndex), 0);
    assert.deepEqual(getPixel(layer1.committedCanvas, 35, 10), [192, 200, 208, 255]);
    assert.deepEqual(getPixel(layer1.drawingCanvas, 35, 32), [59, 130, 246, 255]);
    assert.equal(layer1.semanticMask.get(35, 10), otherMat.maskIndex);
    assert.ok(layer1.editRevision > rev1Before);

    // Layer 2 (HIDDEN): targetMat erased in BOTH committedCanvas & drawingCanvas; otherMat intact!
    assert.equal(layer2.visible, false);
    assert.deepEqual(getPixel(layer2.committedCanvas, 10, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer2.drawingCanvas, 10, 40), [0, 0, 0, 0]);
    assert.equal(layer2.semanticMask.countPixels(targetMat.maskIndex), 0);
    assert.deepEqual(getPixel(layer2.committedCanvas, 40, 10), [139, 90, 43, 255]);
    assert.deepEqual(getPixel(layer2.drawingCanvas, 40, 40), [139, 90, 43, 255]);
    assert.equal(layer2.semanticMask.get(40, 10), otherMat.maskIndex);
    assert.ok(layer2.editRevision > rev2Before);

    // Layer 3 (UNAFFECTED): untouched pixels, untouched editRevision, untouched fresh preview!
    assert.equal(layer3.editRevision, rev3Before);
    assert.equal(layerStore.hasFreshPreview(layer3.id), true);
    assert.deepEqual(getPixel(layer3.drawingCanvas, 14, 14), [139, 90, 43, 255]);
    assert.equal(layer3.semanticMask.get(14, 14), otherMat.maskIndex);

    // Layer 4 (Placed Image): targetMat corner stroke erased; Placed Image pixels 100% intact!
    assert.deepEqual(getPixel(placedLayer.drawingCanvas, 4, 4), [0, 0, 0, 0]);
    assert.equal(placedLayer.semanticMask.countPixels(targetMat.maskIndex), 0);
    assert.ok(placedLayer.semanticMask.countPixels(placedMat.maskIndex) > 0);
    assert.ok(placedLayer.editRevision > revPlacedBefore);

    // Now delete placedMat ("Embedded Image") -> all placed image pixels erased cleanly!
    const delPlacedRes = engine.deleteMaterial(placedMat.id);
    assert.equal(delPlacedRes.ok, true);
    assert.equal(placedLayer.semanticMask.countPixels(placedMat.maskIndex), 0);
    const placedAfter = cloneCanvasPixels(placedLayer.drawingCanvas);
    for (let i = 3; i < placedAfter.length; i += 4) {
      assert.equal(placedAfter[i], 0, 'All placed image pixels must be transparent after deleting placedMat');
    }
  });
});

test('Issue #262 (3): Atomic 1-step Undo/Redo restores exact palette index, metadata, reference image, active selection, all layers (incl. hidden), and emits palette/change/state', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine, layerStore, paletteStore, history } = app;

    // 3 objects: [mat_wood (idx 0), mat_middle (idx 1), mat_metal (idx 2)]
    const addMid = engine.addMaterial(
      {
        name: 'Umbrella',
        prompt: 'crimson waxed-paper umbrella with bamboo ribs',
        color: '#8B5A2B',
        paletteColors: ['#8B5A2B', '#DC2626', '#16A34A'],
        opacity: 0.75,
      },
      { select: false }
    );
    assert.equal(addMid.ok, true);
    // Reorder so Umbrella is strictly in the middle (index 1)
    const rawMats = paletteStore.materials;
    const midObj = rawMats.pop();
    rawMats.splice(1, 0, midObj);

    const refPng = makeSolidReferencePngBase64(220, 38, 38, 255);
    const setRefRes = paletteStore.setMaterialReference(midObj.id, {
      image_png_base64: refPng,
      mode: 'texture',
      weight: 0.8,
    });
    assert.equal(setRefRes.ok, true);

    const layer1 = layerStore.getActiveLayer();
    const layer2 = layerStore.getLayers()[1];
    engine.renameLayer(layer2.id, 'Hidden Detail');
    engine.setActiveLayer(layer2.id);
    paintRect(layer1, 6, 6, 14, 14, '#8B5A2B', midObj.maskIndex, { target: 'drawing' });
    paintRect(layer1, 24, 6, 10, 10, '#DC2626', midObj.maskIndex, { target: 'committed' });
    paintRect(layer1, 40, 6, 12, 12, '#8B5A2B', paletteStore.getMaterial('mat_wood').maskIndex);
    layerStore.incrementEditRevision(layer1.id);

    paintRect(layer2, 10, 20, 12, 12, '#16A34A', midObj.maskIndex, { target: 'drawing' });
    paintRect(layer2, 30, 20, 12, 12, '#8B5A2B', midObj.maskIndex, { target: 'committed' });
    layerStore.incrementEditRevision(layer2.id);
    engine.setLayerVisible(layer2.id, false);

    // Case A: Delete Umbrella while mat_metal (index 2) is selected -> Undo restores index 1 & mat_metal active
    engine.selectMaterial('mat_metal');
    assert.equal(paletteStore.activeMaterialId, 'mat_metal');

    const l1DrawBefore = cloneCanvasPixels(layer1.drawingCanvas);
    const l1CommBefore = cloneCanvasPixels(layer1.committedCanvas);
    const l1MaskBefore = layer1.semanticMask.cloneData();
    const l2DrawBefore = cloneCanvasPixels(layer2.drawingCanvas);
    const l2CommBefore = cloneCanvasPixels(layer2.committedCanvas);
    const l2MaskBefore = layer2.semanticMask.cloneData();

    const events = [];
    const unsubPalette = engine.on('palette', (ev) => events.push(`palette:${ev.type}`));
    const unsubChange = engine.on('change', (ev) => events.push(`change:${ev.type}:${ev.action}`));
    const unsubState = engine.on('state', () => events.push('state'));

    const undoCountBefore = history.undoCount;
    const delRes = engine.deleteMaterial(midObj.id);
    assert.equal(delRes.ok, true);
    assert.equal(history.undoCount, undoCountBefore + 1);
    assert.equal(history.getState().lastLabel, 'Delete Object');
    assert.ok(events.some((e) => e.startsWith('palette:')));
    assert.ok(events.includes('change:material:delete:commit'));
    assert.ok(events.includes('state'));

    const l1DrawAfter = cloneCanvasPixels(layer1.drawingCanvas);
    const l1CommAfter = cloneCanvasPixels(layer1.committedCanvas);
    const l1MaskAfter = layer1.semanticMask.cloneData();
    const l2DrawAfter = cloneCanvasPixels(layer2.drawingCanvas);
    const l2CommAfter = cloneCanvasPixels(layer2.committedCanvas);
    const l2MaskAfter = layer2.semanticMask.cloneData();

    // Verify 1-step Undo
    events.length = 0;
    const rev1BeforeUndo = layer1.editRevision;
    const rev2BeforeUndo = layer2.editRevision;
    const undoEntry = engine.undo();
    assert.ok(undoEntry && undoEntry.label === 'Delete Object');

    assert.deepEqual(
      paletteStore.getMaterials().map((m) => m.id),
      ['mat_wood', midObj.id, 'mat_metal'],
      'Undo must restore deleted material at its EXACT original list index (1)'
    );
    const restored = paletteStore.getMaterial(midObj.id);
    assert.equal(restored.maskIndex, midObj.maskIndex);
    assert.equal(restored.name, 'Umbrella');
    assert.equal(restored.prompt, 'crimson waxed-paper umbrella with bamboo ribs');
    assert.equal(restored.color, '#8B5A2B');
    assert.deepEqual(restored.paletteColors, ['#8B5A2B', '#DC2626', '#16A34A']);
    assert.equal(restored.opacity, 0.75);
    assert.deepEqual(paletteStore.getMaterialReference(midObj.id), {
      image_png_base64: refPng,
      mode: 'texture',
      weight: 0.8,
    });
    assert.equal(paletteStore.activeMaterialId, 'mat_metal');

    assert.equal(countDiffs(cloneCanvasPixels(layer1.drawingCanvas), l1DrawBefore), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer1.committedCanvas), l1CommBefore), 0);
    assert.equal(countDiffs(layer1.semanticMask.data, l1MaskBefore), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer2.drawingCanvas), l2DrawBefore), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer2.committedCanvas), l2CommBefore), 0);
    assert.equal(countDiffs(layer2.semanticMask.data, l2MaskBefore), 0);
    assert.ok(layer1.editRevision > rev1BeforeUndo);
    assert.ok(layer2.editRevision > rev2BeforeUndo);
    assert.ok(events.some((e) => e.startsWith('palette:')));
    assert.ok(events.includes('change:material:delete:undo'));
    assert.ok(events.includes('state'));

    // Verify 1-step Redo
    events.length = 0;
    const rev1BeforeRedo = layer1.editRevision;
    const rev2BeforeRedo = layer2.editRevision;
    const redoEntry = engine.redo();
    assert.ok(redoEntry && redoEntry.label === 'Delete Object');

    assert.equal(paletteStore.getMaterial(midObj.id), null);
    assert.equal(paletteStore.getMaterialReference(midObj.id), null);
    assert.equal(countDiffs(cloneCanvasPixels(layer1.drawingCanvas), l1DrawAfter), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer1.committedCanvas), l1CommAfter), 0);
    assert.equal(countDiffs(layer1.semanticMask.data, l1MaskAfter), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer2.drawingCanvas), l2DrawAfter), 0);
    assert.equal(countDiffs(cloneCanvasPixels(layer2.committedCanvas), l2CommAfter), 0);
    assert.equal(countDiffs(layer2.semanticMask.data, l2MaskAfter), 0);
    assert.ok(layer1.editRevision > rev1BeforeRedo);
    assert.ok(layer2.editRevision > rev2BeforeRedo);
    assert.ok(events.some((e) => e.startsWith('palette:')));
    assert.ok(events.includes('change:material:delete:redo'));
    assert.ok(events.includes('state'));

    // Case B: Undo again, select Umbrella ITSELF, delete it, then Undo -> restores active selection to Umbrella + synced brush!
    engine.undo();
    engine.selectMaterial(midObj.id);
    assert.equal(paletteStore.activeMaterialId, midObj.id);
    assert.equal(engine.brushColor, '#8B5A2B');
    assert.equal(engine.brushOpacity, 0.75);

    assert.equal(engine.deleteMaterial(midObj.id).ok, true);
    assert.notEqual(paletteStore.activeMaterialId, midObj.id);
    assert.equal(engine.brushColor, paletteStore.getActiveMaterial().color);

    engine.undo();
    assert.equal(paletteStore.activeMaterialId, midObj.id);
    assert.equal(engine.brushColor, '#8B5A2B');
    assert.equal(engine.brushOpacity, 0.75);
    assert.equal(countDiffs(cloneCanvasPixels(layer1.drawingCanvas), l1DrawBefore), 0);
    assert.equal(countDiffs(layer2.semanticMask.data, l2MaskBefore), 0);

    // Unused object (0 pixels on all layers) still supports 1-step Undo/Redo cleanly
    const unused = engine.addMaterial({ name: 'Unused Tag', prompt: 'gold trim', color: '#EAB308' }, { select: false }).material;
    const l1RevUnused = layer1.editRevision;
    assert.equal(engine.deleteMaterial(unused.id).ok, true);
    assert.equal(paletteStore.getMaterial(unused.id), null);
    assert.equal(layer1.editRevision, l1RevUnused, 'Deleting 0-pixel object must not bump layer revision');
    engine.undo();
    assert.equal(paletteStore.getMaterial(unused.id).name, 'Unused Tag');
    assert.equal(paletteStore.getMaterial(unused.id).maskIndex, unused.maskIndex);
    engine.redo();
    assert.equal(paletteStore.getMaterial(unused.id), null);

    unsubPalette();
    unsubChange();
    unsubState();
  });
});

test('Issue #262 (4): Last remaining object cannot be deleted and unknown ID is a strict no-op', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore, history } = app;
    const layer = layerStore.getActiveLayer();

    // Delete mat_metal so only mat_wood remains
    assert.equal(engine.deleteMaterial('mat_metal').ok, true);
    assert.equal(paletteStore.getMaterials().length, 1);

    const onlyMat = paletteStore.getMaterials()[0];
    paintRect(layer, 4, 4, 12, 12, '#8B5A2B', onlyMat.maskIndex);
    const revBefore = layerStore.incrementEditRevision(layer.id);
    const pixelsBefore = cloneCanvasPixels(layer.drawingCanvas);
    const maskBefore = layer.semanticMask.cloneData();
    const undoBefore = history.undoCount;

    // UI button must be disabled
    const delBtn = doc.getElementById('material-list').querySelector('.material-delete-btn');
    assert.ok(delBtn && delBtn.disabled === true, 'Delete button on last object must be disabled');

    // Direct API call must fail with min_materials_reached and zero side effects
    const res = engine.deleteMaterial(onlyMat.id);
    assert.equal(res.ok, false);
    assert.equal(res.reason, 'min_materials_reached');
    assert.equal(paletteStore.getMaterials().length, 1);
    assert.equal(layer.editRevision, revBefore);
    assert.equal(history.undoCount, undoBefore);
    assert.equal(countDiffs(cloneCanvasPixels(layer.drawingCanvas), pixelsBefore), 0);
    assert.equal(countDiffs(layer.semanticMask.data, maskBefore), 0);

    // Unknown ID with >1 materials must fail with not_found and zero side effects
    engine.addMaterial({ name: 'Second', color: '#22C55E' }, { select: false });
    const undoBeforeBad = history.undoCount;
    const badRes = engine.deleteMaterial('mat_does_not_exist');
    assert.equal(badRes.ok, false);
    assert.equal(badRes.reason, 'not_found');
    assert.equal(paletteStore.getMaterials().length, 2);
    assert.equal(history.undoCount, undoBeforeBad);
  });
});

test('Issue #262 (5): Late-arriving pre-delete AI generation preview is rejected by editRevision and never restores deleted pixels', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const umbrella = paletteStore.getMaterial('mat_wood');
    const ribbon = paletteStore.getMaterial('mat_metal');

    paintRect(layer, 6, 6, 18, 18, '#8B5A2B', umbrella.maskIndex);
    paintRect(layer, 36, 6, 18, 18, '#8B5A2B', ribbon.maskIndex);
    const revBeforeDelete = layerStore.incrementEditRevision(layer.id);

    // Build a pre-delete preview image that still depicts Umbrella!
    const preDeletePreviewCanvas = doc.createElement('canvas');
    preDeletePreviewCanvas.width = 64;
    preDeletePreviewCanvas.height = 64;
    const pctx = preDeletePreviewCanvas.getContext('2d');
    pctx.fillStyle = '#FF5500';
    pctx.fillRect(6, 6, 18, 18); // Umbrella preview pixels
    pctx.fillStyle = '#00AAFF';
    pctx.fillRect(36, 6, 18, 18); // Ribbon preview pixels
    const preDeletePngB64 = encodeRgbaToPngBase64(cloneCanvasPixels(preDeletePreviewCanvas), 64, 64);

    // 1. Attach an active fresh preview BEFORE deleting Umbrella
    assert.equal(engine.applyLayerPreview(layer.id, revBeforeDelete, preDeletePreviewCanvas).accepted, true);
    assert.equal(layerStore.hasFreshPreview(layer.id), true);

    // 2. Also dispatch a slow in-flight AutoPreviewScheduler request BEFORE deleting Umbrella
    let resolveInFlight = null;
    const mockApi = {
      generate(_url, payload) {
        return new Promise((resolve) => {
          resolveInFlight = () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: payload.mode,
              width: 64,
              height: 64,
              image_png_base64: preDeletePngB64,
              timings: { total_ms: 12 },
            });
        });
      },
      cancelJob: async () => ({ cancelled: true }),
    };

    const conn = new ConnectionManager({
      engine,
      layerStore,
      apiClient: mockApi,
      storage: null,
      decodePngToCanvas: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    conn.connectionState = CONNECTION_STATES.CONNECTED;
    conn.serverStatus = 'ready';
    conn.health = { status: 'ready', server_kind: 'gpu', gpu: { available: true } };
    conn.capabilities = { modes: ['preview', 'finish'], reference_image: { supported: true } };

    const scheduler = new AutoPreviewScheduler({
      engine,
      layerStore,
      paletteStore,
      connectionManager: conn,
      autoStart: false,
      dispatchCoalescedOnSettle: false,
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });

    try {
      engine.setLayerAutoPreview(layer.id, true);
      const tickRes = scheduler.tick({ reason: 'interval' });
      assert.equal(tickRes.dispatched.length, 1);
      assert.ok(resolveInFlight, 'In-flight pre-delete preview request must be pending');

      // 3. Delete Umbrella while that pre-delete generation request is still in-flight!
      const delRes = engine.deleteMaterial(umbrella.id);
      assert.equal(delRes.ok, true);
      assert.ok(layer.editRevision > revBeforeDelete, 'editRevision must bump on object deletion');
      assert.equal(
        layerStore.hasFreshPreview(layer.id),
        false,
        'Uncommitted pre-delete preview must be discarded immediately'
      );
      assert.equal(layer.previewCanvas, null);

      // 4. Direct late-arriving sync & async preview responses at old revision MUST be rejected!
      const syncLate = engine.applyLayerPreview(layer.id, revBeforeDelete, preDeletePreviewCanvas);
      assert.equal(syncLate.accepted, false);
      assert.equal(syncLate.reason, 'stale_revision');

      const asyncLate = await engine.applyLayerPreviewFromBase64(
        layer.id,
        revBeforeDelete,
        preDeletePngB64
      );
      assert.equal(asyncLate.accepted, false);
      assert.equal(asyncLate.reason, 'stale_revision');

      // 5. Resolve the delayed in-flight AutoPreviewScheduler response -> MUST be rejected as stale!
      resolveInFlight();
      await Promise.all(tickRes.promises);

      assert.equal(layerStore.hasFreshPreview(layer.id), false);
      assert.equal(layer.previewCanvas, null);
      assert.deepEqual(getPixel(layer.drawingCanvas, 12, 12), [0, 0, 0, 0]);
      assert.deepEqual(getPixel(layer.committedCanvas, 12, 12), [0, 0, 0, 0]);
      assert.equal(layer.semanticMask.get(12, 12), 0);

      // 6. Exported generation payload excludes deleted Umbrella & reflects erased pixels
      const apiPayload = layerStore.exportLayerApiInput(layer.id);
      assert.equal(apiPayload.edit_revision, layer.editRevision);
      assert.equal(apiPayload.materials.find((m) => m.id === umbrella.id), undefined);
      assert.ok(apiPayload.materials.find((m) => m.id === ribbon.id));
      const decodedApiImg = decodePngBase64ToSoftCanvas(apiPayload.image_png_base64);
      assert.deepEqual(getPixel(decodedApiImg, 12, 12), [0, 0, 0, 0]);
      assert.deepEqual(getPixel(decodedApiImg, 42, 12), [139, 90, 43, 255]);
    } finally {
      scheduler.destroy();
      conn.destroy();
    }
  });
});

test('Issue #262 (6): .assetink.json save/reload and transparent PNG export preserve deletion across visible & hidden layers', async () => {
  let savedJson = null;
  let layer1Id = null;
  let layer2Id = null;
  let ribbonId = null;
  let ribbonMaskIndex = null;
  let expectedLayer1Composite = null;
  let expectedLayer2Composite = null;
  let expectedLayer1Mask = null;
  let expectedLayer2Mask = null;

  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine, layerStore, paletteStore } = app;
    const SHARED_BROWN = '#8B5A2B';

    engine.updateMaterial('mat_wood', { name: 'Umbrella', color: SHARED_BROWN });
    engine.updateMaterial('mat_metal', { name: 'Ribbon', color: SHARED_BROWN });
    const umbrella = paletteStore.getMaterial('mat_wood');
    const ribbon = paletteStore.getMaterial('mat_metal');
    ribbonId = ribbon.id;
    ribbonMaskIndex = ribbon.maskIndex;

    const layer1 = layerStore.getActiveLayer();
    layer1Id = layer1.id;
    paintRect(layer1, 6, 6, 16, 16, SHARED_BROWN, umbrella.maskIndex, { target: 'drawing' });
    paintRect(layer1, 34, 6, 16, 16, SHARED_BROWN, ribbon.maskIndex, { target: 'drawing' });
    layerStore.incrementEditRevision(layer1.id);

    const layer2 = layerStore.getLayers()[1];
    engine.renameLayer(layer2.id, 'Hidden Props');
    engine.setActiveLayer(layer2.id);
    layer2Id = layer2.id;
    paintRect(layer2, 8, 30, 14, 14, '#22C55E', umbrella.maskIndex, { target: 'committed' });
    paintRect(layer2, 34, 30, 14, 14, SHARED_BROWN, ribbon.maskIndex, { target: 'committed' });
    layerStore.incrementEditRevision(layer2.id);
    engine.setLayerVisible(layer2.id, false);

    // Delete Umbrella
    assert.equal(engine.deleteMaterial(umbrella.id).ok, true);

    expectedLayer1Composite = cloneCanvasPixels(layerStore.getLayerCompositeCanvas(layer1.id));
    expectedLayer2Composite = cloneCanvasPixels(layerStore.getLayerCompositeCanvas(layer2.id));
    expectedLayer1Mask = layer1.semanticMask.cloneData();
    expectedLayer2Mask = layer2.semanticMask.cloneData();

    // Transparent PNG export of Layer 1 & Layer 2 BEFORE reload
    const exp1 = await exportLayerDirect(app, { layerId: layer1.id, downloadImpl: () => ({ downloaded: true }) });
    const exp2 = await exportLayerDirect(app, { layerId: layer2.id, downloadImpl: () => ({ downloaded: true }) });
    assert.equal(exp1.ok, true);
    assert.equal(exp2.ok, true);

    const cmp1 = await compareLayerToExportedPng(layerStore, layer1.id, exp1.blob, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    const cmp2 = await compareLayerToExportedPng(layerStore, layer2.id, exp2.blob, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(cmp1.exactMatch, true);
    assert.equal(cmp2.exactMatch, true);

    const png1 = decodePngBase64ToSoftCanvas(exp1.pngBase64);
    const png2 = decodePngBase64ToSoftCanvas(exp2.pngBase64);
    assert.deepEqual(getPixel(png1, 10, 10), [0, 0, 0, 0], 'Exported PNG Layer 1 Umbrella pixel must be transparent');
    assert.deepEqual(getPixel(png1, 40, 10), [139, 90, 43, 255], 'Exported PNG Layer 1 Ribbon pixel must be preserved');
    assert.deepEqual(getPixel(png2, 12, 34), [0, 0, 0, 0], 'Exported PNG hidden Layer 2 Umbrella pixel must be transparent');
    assert.deepEqual(getPixel(png2, 40, 34), [139, 90, 43, 255], 'Exported PNG hidden Layer 2 Ribbon pixel must be preserved');

    // Serialize .assetink.json
    savedJson = serializeProjectToJson(app);
  });

  // Reload .assetink.json into a completely fresh app instance
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true);

    assert.equal(app.paletteStore.getMaterial('mat_wood'), null, 'Deleted Umbrella must remain absent after reload');
    assert.equal(app.paletteStore.getMaterials().length, 1);
    assert.equal(app.paletteStore.getMaterial(ribbonId).maskIndex, ribbonMaskIndex);

    const reloaded1 = app.layerStore.getLayer(layer1Id);
    const reloaded2 = app.layerStore.getLayer(layer2Id);
    assert.ok(reloaded1 && reloaded2);
    assert.equal(reloaded2.visible, false);

    assert.equal(
      countDiffs(cloneCanvasPixels(app.layerStore.getLayerCompositeCanvas(layer1Id)), expectedLayer1Composite),
      0
    );
    assert.equal(
      countDiffs(cloneCanvasPixels(app.layerStore.getLayerCompositeCanvas(layer2Id)), expectedLayer2Composite),
      0
    );
    assert.equal(countDiffs(reloaded1.semanticMask.data, expectedLayer1Mask), 0);
    assert.equal(countDiffs(reloaded2.semanticMask.data, expectedLayer2Mask), 0);

    // Re-export PNG after reload and verify transparent deletion holds
    const postReloadExp = await exportLayerDirect(app, {
      layerId: layer1Id,
      downloadImpl: () => ({ downloaded: true }),
    });
    const postReloadPng = decodePngBase64ToSoftCanvas(postReloadExp.pngBase64);
    assert.deepEqual(getPixel(postReloadPng, 10, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(postReloadPng, 40, 10), [139, 90, 43, 255]);
  });
});

test('Issue #262 (7): Place Image (#227) Undo/Redo composes cleanly, and active Move/Transform or open Placement behaves safely', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, layerStore, paletteStore } = app;
    const baseLayer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // (a) Place Image -> immediate 1-step Undo (#227) still resets reused empty layer & removes material cleanly!
    engine.selectMaterial(woodMat.id);
    assert.equal(engine.beginImagePlacement(makePlacedImageFixture(doc), 'Sprite A').ok, true);
    win.dispatchKeyDown({ key: 'Enter' });
    const placedLayer = layerStore.getActiveLayer();
    const placedMat = paletteStore.getActiveMaterial();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placedLayer.name, 'Sprite A');
    assert.equal(paletteStore.getMaterials().length, 3);

    engine.undo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placedLayer.name, 'Layer 2');
    assert.equal(placedLayer.editRevision, 0);
    assert.equal(paletteStore.getMaterials().length, 2);
    assert.equal(paletteStore.activeMaterialId, woodMat.id);

    // (b) Redo Place Image -> delete placed object via engine.deleteMaterial -> 2x Undo -> 2x Redo
    engine.redo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placedLayer.name, 'Sprite A');
    assert.equal(paletteStore.getMaterial(placedMat.id).maskIndex, placedMat.maskIndex);
    const placedPixelsBeforeDel = cloneCanvasPixels(placedLayer.drawingCanvas);
    const placedMaskBeforeDel = placedLayer.semanticMask.cloneData();

    assert.equal(engine.deleteMaterial(placedMat.id).ok, true);
    assert.equal(paletteStore.getMaterial(placedMat.id), null);
    assert.equal(placedLayer.semanticMask.countPixels(placedMat.maskIndex), 0);

    // Undo #1 undoes Delete Object (restores placedMat + placedLayer pixels)
    engine.undo();
    assert.equal(paletteStore.getMaterial(placedMat.id).maskIndex, placedMat.maskIndex);
    assert.equal(countDiffs(cloneCanvasPixels(placedLayer.drawingCanvas), placedPixelsBeforeDel), 0);
    assert.equal(countDiffs(placedLayer.semanticMask.data, placedMaskBeforeDel), 0);

    // Undo #2 undoes Place Image (resets placedLayer & removes placedMat cleanly!)
    engine.undo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placedLayer.editRevision, 0);
    assert.equal(paletteStore.getMaterial(placedMat.id), null);

    // Redo #1 + Redo #2 reapply both cleanly!
    engine.redo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placedLayer.name, 'Sprite A');
    assert.equal(paletteStore.getMaterial(placedMat.id).maskIndex, placedMat.maskIndex);
    engine.redo();
    assert.equal(paletteStore.getMaterial(placedMat.id), null);
    assert.equal(placedLayer.semanticMask.countPixels(placedMat.maskIndex), 0);

    // (c) Mid-Move/Transform (non-placement): deleting the moved object commits transform first & erases moved pixels!
    engine.setActiveLayer(baseLayer.id);
    paintRect(baseLayer, 8, 8, 10, 10, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(baseLayer.id);
    engine.setTool(TOOLS.MOVE);
    assert.equal(engine.beginTransform().ok, true);
    engine.updateTransform({ deltaX: 20, deltaY: 16 });
    assert.equal(engine.hasActiveTransform(), true);

    assert.equal(engine.deleteMaterial(woodMat.id).ok, true);
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(baseLayer.semanticMask.countPixels(woodMat.maskIndex), 0);
    assert.deepEqual(getPixel(baseLayer.drawingCanvas, 12, 12), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(baseLayer.drawingCanvas, 32, 28), [0, 0, 0, 0]);

    // (d) Open unfinished Placement frame: deleting an unrelated existing object does NOT prematurely commit placement!
    const extraMat = engine.addMaterial({ name: 'Temp', color: '#F97316' }, { select: false }).material;
    assert.equal(engine.beginImagePlacement(makePlacedImageFixture(doc), 'Pending Sprite').ok, true);
    assert.equal(engine.getTransformState().placingImage, true);
    const layersBefore = layerStore.getLayers().length;

    assert.equal(engine.deleteMaterial(extraMat.id).ok, true);
    assert.equal(engine.getTransformState().placingImage, true, 'Unfinished placement must stay open');
    assert.equal(layerStore.getLayers().length, layersBefore, 'Placement must not have been prematurely committed');

    // Cancel placement cleanly, then verify brush still works on remaining material
    engine.cancelTransform();
    assert.equal(engine.hasActiveTransform(), false);
    engine.selectMaterial(metalMat.id);
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushSize(4);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 16, 16));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 16, 16));
    assert.equal(baseLayer.semanticMask.get(16, 16), metalMat.maskIndex);
  });
});
