/**
 * End-to-End Frontend UI, Persistence, Selective Auto-Preview, and API-Payload Wiring
 * Test Suite for Issue #79 (Per-Material Reference Images).
 *
 * Covers:
 * 1. 3 independent materials (wood, metal, lace) assigned distinct reference images, modes,
 *    and strengths via Object Palette UI (direct RGBA PNG + FileReader JPEG/WebP conversion),
 *    switching sync, and modifying/clearing lace without touching wood or metal.
 * 2. Same-color collision immunity, rename immunity, delete cleanup, PaletteStore events,
 *    and idempotent scoped style injection (<style id="assetink-material-ref-styles">).
 * 3. Selective per-layer auto-preview invalidation (mat_lace layer re-triggers; wood-only
 *    and metal-only layers do NOT), mid-flight stale response rejection + coalescing, and
 *    /preview + /finish materials[].reference ({ image_png_base64, mode, weight }) delivery.
 * 4. Unsupported server guard (/capabilities features.supports_per_material_reference: false
 *    and legacy absent flag): concise UI notice badge, omitted per-material reference, and
 *    strict zero pollution of global reference_image.
 * 5. Lossless .assetink.json save/reload (per-material + global refs), atomic corrupt-PNG
 *    rejection, legacy v1 .assetink.json backward compatibility, and ProjectLibraryStore
 *    allowlist preservation + secret stripping.
 * 6. Zero Japanese runtime strings in all modified web/ files.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_material_reference_ui.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Minimal Spec-Compliant 8-bit Straight-Alpha PNG Encoder & Decoder
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC32_TABLE = (() => {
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

function crc32(bytes, start = 0, len = bytes.length - start) {
  let c = 0xffffffff;
  const end = start + len;
  for (let i = start; i < end; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(buf, off, val) {
  buf[off] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

function readU32BE(buf, off) {
  return (((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0);
}

function makePngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  writeU32BE(out, 0, data.length);
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  writeU32BE(out, 8 + data.length, crc32(out, 4, 4 + data.length));
  return out;
}

function encodeRgbaPng(rgba, width, height) {
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rOut = y * (stride + 1);
    raw[rOut] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rOut + 1);
  }
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const cIend = makePngChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(PNG_SIG.length + cIhdr.length + cIdat.length + cIend.length);
  let pos = 0;
  for (const part of [PNG_SIG, cIhdr, cIdat, cIend]) {
    out.set(part, pos);
    pos += part.length;
  }
  return out;
}

function makeSolidRgbaPngBase64(width, height, [r, g, b, a]) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    rgba[i * 4] = r;
    rgba[i * 4 + 1] = g;
    rgba[i * 4 + 2] = b;
    rgba[i * 4 + 3] = a;
  }
  return Buffer.from(encodeRgbaPng(rgba, width, height)).toString('base64');
}

function decodePngBase64ToRgba(b64) {
  const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
  for (let i = 0; i < 8; i += 1) {
    assert.equal(bytes[i], PNG_SIG[i]);
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idats = [];
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const payload = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
      colorType = payload[9];
    } else if (type === 'IDAT') {
      idats.push(payload);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const total = idats.reduce((acc, c) => acc + c.length, 0);
  const buf = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    buf.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(buf);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
  const stride = width * bpp;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const sOff = y * (stride + 1) + 1;
    const dOff = y * width * 4;
    if (colorType === 6) {
      rgba.set(inflated.subarray(sOff, sOff + stride), dOff);
    }
  }
  return { width, height, data: rgba };
}

const WOOD_PNG = makeSolidRgbaPngBase64(8, 8, [139, 90, 43, 255]);
const METAL_PNG = makeSolidRgbaPngBase64(8, 8, [186, 196, 208, 255]);
const LACE_A_PNG = makeSolidRgbaPngBase64(8, 8, [255, 212, 212, 255]);
const LACE_B_PNG = makeSolidRgbaPngBase64(8, 8, [255, 164, 196, 230]);
const LEATHER_PNG = makeSolidRgbaPngBase64(8, 8, [110, 62, 34, 255]);
const GLOBAL_PNG = makeSolidRgbaPngBase64(8, 8, [40, 60, 120, 255]);

// =============================================================================
// 2. Pixel-Backed Headless Canvas & DOM Harness
// =============================================================================

class SoftImageData {
  constructor(a, b, c) {
    if (a instanceof Uint8ClampedArray) {
      this.data = a;
      this.width = b;
      this.height = c;
    } else {
      this.width = a;
      this.height = b;
      this.data = new Uint8ClampedArray(a * b * 4);
    }
  }
}

function parseColor(str) {
  if (typeof str !== 'string') return null;
  const s = str.trim();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    const h = s.slice(1);
    if (h.length === 6) {
      return [
        parseInt(h.slice(0, 2), 16),
        parseInt(h.slice(2, 4), 16),
        parseInt(h.slice(4, 6), 16),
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

class SoftCtx2D {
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
    this._t = [1, 0, 0, 1, 0, 0];
    this._stack = [];
  }
  save() {
    this._stack.push({
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      t: [...this._t],
    });
  }
  restore() {
    const s = this._stack.pop();
    if (!s) return;
    this.globalAlpha = s.globalAlpha;
    this.globalCompositeOperation = s.globalCompositeOperation;
    this.fillStyle = s.fillStyle;
    this.strokeStyle = s.strokeStyle;
    this.lineWidth = s.lineWidth;
    this._t = s.t;
  }
  setTransform(a = 1, b = 0, c = 0, d = 1, e = 0, f = 0) {
    this._t = [a, b, c, d, e, f];
  }
  translate(x, y) {
    this._t[4] += this._t[0] * x;
    this._t[5] += this._t[3] * y;
  }
  scale(sx, sy) {
    this._t[0] *= sx;
    this._t[3] *= sy;
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }
  createPattern() {
    return { _pat: true };
  }
  beginPath() {}
  rect() {}
  clip() {}
  strokeRect() {}
  arc() {}
  moveTo() {}
  lineTo() {}
  fill() {}
  stroke() {}
  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      this.canvas._pixels.fill(0, (py * cw + x0) * 4, (py * cw + x1) * 4);
    }
  }
  fillRect(x, y, w, h) {
    const parsed = parseColor(this.fillStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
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
        const idx = row + px * 4;
        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
        buf[idx + 3] = effA;
      }
    }
  }
  drawImage(src, dx = 0, dy = 0, dw = src.width, dh = src.height) {
    if (!src || !src._pixels) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = src.width;
    const sh = src.height;
    const sBuf = src._pixels;
    const dBuf = this.canvas._pixels;
    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dw));
    const y1 = Math.min(ch, Math.ceil(dy + dh));
    for (let py = y0; py < y1; py += 1) {
      const sy = Math.min(sh - 1, Math.max(0, Math.floor(((py - dy) / Math.max(1, dh)) * sh)));
      for (let px = x0; px < x1; px += 1) {
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(((px - dx) / Math.max(1, dw)) * sw)));
        const sIdx = (sy * sw + sx) * 4;
        const sa = sBuf[sIdx + 3];
        if (sa === 0) continue;
        const dIdx = (py * cw + px) * 4;
        dBuf[dIdx] = sBuf[sIdx];
        dBuf[dIdx + 1] = sBuf[sIdx + 1];
        dBuf[dIdx + 2] = sBuf[sIdx + 2];
        dBuf[dIdx + 3] = sa;
      }
    }
  }
  getImageData(x, y, w, h) {
    const out = new SoftImageData(w, h);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = this.canvas._pixels;
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= ch) continue;
      out.data.set(src.subarray((sy * cw + x) * 4, (sy * cw + x + w) * 4), row * w * 4);
    }
    return out;
  }
  putImageData(imgData, dx, dy) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      dst.set(
        imgData.data.subarray(row * imgData.width * 4, (row + 1) * imgData.width * 4),
        (ty * cw + dx) * 4
      );
    }
  }
}

class MiniEventTarget {
  constructor() {
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const list = this._listeners.get(type);
    if (!list) return;
    const i = list.indexOf(fn);
    if (i >= 0) list.splice(i, 1);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    if (typeof ev.preventDefault !== 'function') ev.preventDefault = () => {};
    if (typeof ev.stopPropagation !== 'function') ev.stopPropagation = () => {};
    const list = this._listeners.get(ev.type);
    if (list) {
      for (const fn of [...list]) fn.call(this, ev);
    }
    return true;
  }
}

class MiniClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(str) {
    this._set.clear();
    for (const n of String(str || '').split(/\s+/)) {
      if (n) this._set.add(n);
    }
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
  }
  toggle(n, force) {
    if (force === undefined) {
      if (this._set.has(n)) {
        this._set.delete(n);
        return false;
      }
      this._set.add(n);
      return true;
    }
    if (force) this._set.add(n);
    else this._set.delete(n);
    return Boolean(force);
  }
  contains(n) {
    return this._set.has(n);
  }
  toString() {
    return [...this._set].join(' ');
  }
}

class MiniElement extends MiniEventTarget {
  constructor(tag, doc) {
    super();
    this.tagName = tag.toUpperCase();
    this.ownerDocument = doc;
    this.id = '';
    this.classList = new MiniClassList(this);
    this.style = {};
    this.dataset = {};
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.textContent = '';
    this.src = '';
    this.files = [];
    this._rect = { left: 0, top: 0, width: 320, height: 320 };
  }
  get className() {
    return this.classList.toString();
  }
  set className(val) {
    this.classList._syncFromString(val);
  }
  set innerHTML(v) {
    if (v === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }
  get innerHTML() {
    return '';
  }
  appendChild(child) {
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
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
    if (k === 'id') this.id = String(v);
    if (k === 'src') this.src = String(v);
  }
  getAttribute(k) {
    return this.attributes.has(k) ? this.attributes.get(k) : null;
  }
  removeAttribute(k) {
    this.attributes.delete(k);
    if (k === 'src') this.src = '';
  }
  getBoundingClientRect() {
    return { ...this._rect };
  }
  get clientWidth() {
    return this._rect.width;
  }
  get clientHeight() {
    return this._rect.height;
  }
  focus() {
    this.ownerDocument.activeElement = this;
  }
  blur() {
    if (this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = this.ownerDocument.body;
    }
  }
  click() {
    this.dispatchEvent({ type: 'click' });
  }
  querySelector(sel) {
    if (sel.startsWith('#')) {
      const targetId = sel.slice(1);
      const walk = (node) => {
        if (node.id === targetId) return node;
        for (const c of node.children) {
          const hit = walk(c);
          if (hit) return hit;
        }
        return null;
      };
      return walk(this);
    }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const targetTag = sel.startsWith('#') || sel.startsWith('.') ? null : sel.toUpperCase();
    const targetId = sel.startsWith('#') ? sel.slice(1) : null;
    const targetClass = sel.startsWith('.') ? sel.slice(1) : null;
    const walk = (node) => {
      if (targetId && node.id === targetId) out.push(node);
      else if (targetClass && node.classList.contains(targetClass)) out.push(node);
      else if (targetTag && node.tagName === targetTag) out.push(node);
      for (const c of node.children) walk(c);
    };
    walk(this);
    return out;
  }
}

class MiniCanvas extends MiniElement {
  constructor(doc) {
    super('canvas', doc);
    this._width = 64;
    this._height = 64;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    this._ctx = new SoftCtx2D(this);
  }
  get width() {
    return this._width;
  }
  set width(v) {
    this._width = Math.max(1, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  get height() {
    return this._height;
  }
  set height(v) {
    this._height = Math.max(1, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  getContext() {
    return this._ctx;
  }
  toDataURL() {
    const png = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(png).toString('base64')}`;
  }
}

class MiniImage {
  constructor() {
    this.width = 0;
    this.height = 0;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this._pixels = null;
    this.onload = null;
    this.onerror = null;
  }
  set src(val) {
    queueMicrotask(() => {
      try {
        if (val.startsWith('data:image/jpeg;base64,') || val.startsWith('data:image/webp;base64,')) {
          // Synthetic non-PNG decode for testing canvas RGBA conversion
          this.width = this.naturalWidth = 8;
          this.height = this.naturalHeight = 8;
          const pixels = new Uint8ClampedArray(8 * 8 * 4);
          for (let i = 0; i < 64; i += 1) {
            pixels[i * 4] = 240;
            pixels[i * 4 + 1] = 180;
            pixels[i * 4 + 2] = 210;
            pixels[i * 4 + 3] = 255;
          }
          this._pixels = pixels;
          if (typeof this.onload === 'function') this.onload();
          return;
        }
        const b64 = val.startsWith('data:image/png;base64,')
          ? val.slice('data:image/png;base64,'.length)
          : val;
        const decoded = decodePngBase64ToRgba(b64);
        this.width = this.naturalWidth = decoded.width;
        this.height = this.naturalHeight = decoded.height;
        this._pixels = decoded.data;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    });
  }
}

class MiniFileReader {
  constructor() {
    this.result = null;
    this.onload = null;
    this.onerror = null;
  }
  readAsDataURL(file) {
    queueMicrotask(() => {
      if (file && typeof file._dataUrl === 'string') {
        this.result = file._dataUrl;
        if (typeof this.onload === 'function') this.onload();
      } else {
        if (typeof this.onerror === 'function') this.onerror(new Error('Unsupported mock file'));
      }
    });
  }
}

function installHeadlessDom() {
  const doc = new MiniEventTarget();
  doc.hidden = false;
  doc.head = new MiniElement('head', doc);
  doc.body = new MiniElement('body', doc);
  doc.documentElement = new MiniElement('html', doc);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);
  doc.activeElement = doc.body;
  doc.createElement = (tag) =>
    tag.toLowerCase() === 'canvas' ? new MiniCanvas(doc) : new MiniElement(tag, doc);
  doc.getElementById = (id) => doc.documentElement.querySelector(`#${id}`);

  const win = new MiniEventTarget();
  win.devicePixelRatio = 1;
  win.innerWidth = 1280;
  win.innerHeight = 800;
  win.document = doc;
  win.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  globalThis.document = doc;
  globalThis.window = win;
  globalThis.ImageData = SoftImageData;
  globalThis.Image = MiniImage;
  globalThis.FileReader = MiniFileReader;
  globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
  globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
  return { doc, win };
}

installHeadlessDom();

const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { PaletteStore } = await import('../../web/src/canvas/paletteStore.js');
const { createPalettePanel } = await import('../../web/src/canvas/palettePanel.js');
const { ConnectionManager } = await import('../../web/src/editor/connectionManager.js');
const { AutoPreviewScheduler } = await import('../../web/src/editor/autoPreviewScheduler.js');
const { ManualFinishController } = await import('../../web/src/editor/manualFinishController.js');
const {
  serializeProjectToJson,
  validateAndParseProject,
} = await import('../../web/src/storage/projectFormat.js');
const { loadProjectIntoApp } = await import('../../web/src/storage/projectStorage.js');
const {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} = await import('../../web/src/storage/projectLibraryStore.js');

function makePngFile(name, pngBase64) {
  const bytes = Buffer.from(pngBase64, 'base64');
  return {
    name,
    type: 'image/png',
    size: bytes.length,
    async arrayBuffer() {
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
    _dataUrl: `data:image/png;base64,${pngBase64}`,
  };
}

function makeFakeJpegFile(name) {
  return {
    name,
    type: 'image/jpeg',
    size: 64,
    _dataUrl: 'data:image/jpeg;base64,/9j/4AAQSkZJRg==',
  };
}

async function flushMicrotasks(turns = 8) {
  for (let i = 0; i < turns; i += 1) {
    await new Promise((r) => setTimeout(r, 0));
  }
}

function createHarness({ width = 64, height = 64, connectionManager = null } = {}) {
  document.head.innerHTML = '';
  document.body.innerHTML = '';
  const viewportEl = document.createElement('div');
  viewportEl._rect = { left: 0, top: 0, width: 320, height: 320 };
  const displayCanvas = document.createElement('canvas');
  displayCanvas._rect = { left: 0, top: 0, width: 320, height: 320 };
  document.body.appendChild(viewportEl);
  viewportEl.appendChild(displayCanvas);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: viewportEl,
    width,
    height,
    dprProvider: () => 1,
  });

  const panel = createPalettePanel(engine, { connectionManager });
  document.body.appendChild(panel.element);

  return {
    engine,
    panel,
    paletteStore: engine.paletteStore,
    layerStore: engine.layerStore,
    cleanup() {
      panel.destroy();
      engine.destroy();
    },
  };
}

function paintMaterialRect(layerStore, layerId, mat, x, y, w, h) {
  const layer = layerStore.getLayer(layerId);
  layer.drawingCtx.fillStyle = mat.color;
  layer.drawingCtx.fillRect(x, y, w, h);
  for (let py = y; py < y + h; py += 1) {
    for (let px = x; px < x + w; px += 1) {
      layer.semanticMask.set(px, py, mat.maskIndex);
    }
  }
  layerStore.incrementEditRevision(layer.id);
}

function makeMockServerFetch({
  supportsPerMaterialReference = true,
  includeFeatureFlag = true,
  referenceImageSupported = true,
  delayMode = 'none',
} = {}) {
  const captured = [];
  const pendingResolvers = [];

  const health = {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'gpu',
    gpu: { available: true, device_name: 'NVIDIA A100-SXM4-40GB' },
  };

  const features = {
    cancellation: true,
    stage_timings: true,
    mock_fault_injection: false,
  };
  if (includeFeatureFlag) {
    features.supports_per_material_reference = supportsPerMaterialReference;
  }

  const caps = {
    api_version: '0.1.0',
    server_kind: 'gpu',
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    modes: {
      preview: { supported: true, supports_negative_prompt: true },
      finish: { supported: true, supports_negative_prompt: true },
    },
    reference_image: {
      supported: referenceImageSupported,
      modes: ['style', 'texture', 'pattern'],
      default_weight: 0.6,
    },
    materials: { supported: true, max_materials: 16 },
    features,
  };

  const fetchImpl = async (url, init = {}) => {
    if (url.endsWith('/health')) {
      return { status: 200, text: async () => JSON.stringify(health) };
    }
    if (url.endsWith('/capabilities')) {
      return { status: 200, text: async () => JSON.stringify(caps) };
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      captured.push(payload);
      if (delayMode === 'manual') {
        await new Promise((resolve) => pendingResolvers.push(resolve));
      }
      const response = {
        api_version: '0.1.0',
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode,
        status: 'completed',
        width: 64,
        height: 64,
        image_png_base64: payload.image_png_base64,
        applied_settings: { mode: payload.mode },
        timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 10, encode_ms: 1, total_ms: 13 },
        warnings: [],
      };
      return { status: 200, text: async () => JSON.stringify(response) };
    }
    if (url.includes('/cancel')) {
      return {
        status: 200,
        text: async () =>
          JSON.stringify({ cancelled: true, status: 'cancelled', previous_state: 'running' }),
      };
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  return {
    fetchImpl,
    captured,
    releaseNext() {
      const fn = pendingResolvers.shift();
      if (fn) fn();
    },
  };
}

// =============================================================================
// 3. Test Cases
// =============================================================================

test('1. 3 independent materials (wood, metal, lace) in Object Palette UI: upload, strength, mode, switching, replace, clear, and style dedupe', async () => {
  const h = createHarness();
  const events = [];
  const unsub = h.paletteStore.subscribe((ev) => events.push(ev.type));

  try {
    // Scoped <style id="assetink-material-ref-styles"> injected exactly once even if panel mounts twice
    const secondPanel = createPalettePanel(h.engine, { includeGlobalPrompts: false });
    const styleEls = document.head.querySelectorAll('#assetink-material-ref-styles');
    assert.equal(styleEls.length, 1, 'Material reference stylesheet must be injected once');
    secondPanel.destroy();

    const addLace = h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: 'delicate floral lace trim',
      color: '#FFD4D4',
    });
    assert.equal(addLace.ok, true);

    const fileInput = h.panel.element.querySelector('#input-material-ref-file');
    const uploadBtn = h.panel.element.querySelector('#btn-material-ref-upload');
    const clearBtn = h.panel.element.querySelector('#btn-material-ref-clear');
    const thumbWrap = h.panel.element.querySelector('#material-ref-thumb-wrap');
    const thumbImg = h.panel.element.querySelector('#material-ref-thumb');
    const weightSlider = h.panel.element.querySelector('#input-material-ref-weight');
    const weightValue = h.panel.element.querySelector('#material-ref-weight-value');
    const modeSelect = h.panel.element.querySelector('#input-material-ref-mode');

    // Assign wood reference via PNG file picker & set strength=0.75, mode=texture
    h.engine.selectMaterial('mat_wood');
    assert.equal(uploadBtn.textContent, 'Upload Image');
    assert.equal(clearBtn.disabled, true);
    assert.equal(thumbWrap.classList.contains('is-hidden'), true);

    fileInput.files = [makePngFile('wood.png', WOOD_PNG)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    assert.equal(h.paletteStore.getMaterialReference('mat_wood').image_png_base64, WOOD_PNG);
    assert.equal(thumbWrap.classList.contains('is-hidden'), false);
    assert.equal(thumbImg.src, `data:image/png;base64,${WOOD_PNG}`);
    assert.equal(uploadBtn.textContent, 'Replace Image');
    assert.equal(clearBtn.disabled, false);

    weightSlider.value = '0.75';
    weightSlider.dispatchEvent({ type: 'input' });
    assert.equal(h.paletteStore.getMaterialReference('mat_wood').weight, 0.75);
    assert.equal(weightValue.textContent, '0.75');

    // Assign metal reference via PNG file picker & set strength=0.40, mode=style
    h.engine.selectMaterial('mat_metal');
    assert.equal(thumbWrap.classList.contains('is-hidden'), true, 'Switching to unassigned metal hides thumb');
    fileInput.files = [makePngFile('metal.png', METAL_PNG)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    weightSlider.value = '0.40';
    weightSlider.dispatchEvent({ type: 'input' });
    modeSelect.value = 'style';
    modeSelect.dispatchEvent({ type: 'change' });

    // Assign lace reference via JPEG file (canvas RGBA PNG conversion) then replace with LACE_A_PNG
    h.engine.selectMaterial('mat_lace');
    fileInput.files = [makeFakeJpegFile('lace.jpg')];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();
    assert.ok(
      h.paletteStore.getMaterialReference('mat_lace').image_png_base64.length > 20,
      'JPEG upload converts cleanly to 8-bit RGBA PNG Base64'
    );

    modeSelect.value = 'pattern';
    modeSelect.dispatchEvent({ type: 'change' });
    weightSlider.value = '0.88';
    weightSlider.dispatchEvent({ type: 'input' });

    // Replace lace image -> preserves lace mode ('pattern') and weight (0.88)!
    fileInput.files = [makePngFile('lace_a.png', LACE_A_PNG)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();
    assert.deepEqual(h.paletteStore.getMaterialReference('mat_lace'), {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.88,
    });

    const woodRevBefore = h.paletteStore.getMaterialReferenceRevision('mat_wood');
    const metalRevBefore = h.paletteStore.getMaterialReferenceRevision('mat_metal');

    // Switch across all 3 materials and assert UI reflects each material's own thumb/strength/mode
    h.engine.selectMaterial('mat_wood');
    assert.equal(thumbImg.src, `data:image/png;base64,${WOOD_PNG}`);
    assert.equal(weightSlider.value, '0.75');
    assert.equal(modeSelect.value, 'texture');

    h.engine.selectMaterial('mat_metal');
    assert.equal(thumbImg.src, `data:image/png;base64,${METAL_PNG}`);
    assert.equal(weightSlider.value, '0.40');
    assert.equal(modeSelect.value, 'style');

    h.engine.selectMaterial('mat_lace');
    assert.equal(thumbImg.src, `data:image/png;base64,${LACE_A_PNG}`);
    assert.equal(weightSlider.value, '0.88');
    assert.equal(modeSelect.value, 'pattern');

    // Modify & clear lace -> wood and metal remain 100% untouched!
    weightSlider.value = '0.52';
    weightSlider.dispatchEvent({ type: 'input' });
    assert.equal(h.paletteStore.getMaterialReference('mat_lace').weight, 0.52);

    clearBtn.click();
    assert.equal(h.paletteStore.getMaterialReference('mat_lace'), null);
    assert.equal(thumbWrap.classList.contains('is-hidden'), true);
    assert.equal(uploadBtn.textContent, 'Upload Image');
    assert.equal(clearBtn.disabled, true);

    assert.deepEqual(h.paletteStore.getMaterialReference('mat_wood'), {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.75,
    });
    assert.deepEqual(h.paletteStore.getMaterialReference('mat_metal'), {
      image_png_base64: METAL_PNG,
      mode: 'style',
      weight: 0.4,
    });
    assert.equal(h.paletteStore.getMaterialReferenceRevision('mat_wood'), woodRevBefore);
    assert.equal(h.paletteStore.getMaterialReferenceRevision('mat_metal'), metalRevBefore);

    // Events emitted cleanly
    assert.ok(events.includes('palette:material-reference'));
    assert.ok(events.includes('palette:change'));

    // Deleting a material cleans up its attached reference cleanly
    h.engine.deleteMaterial('mat_metal');
    assert.equal(h.paletteStore.getMaterialReference('mat_metal'), null);
    assert.equal(h.paletteStore.getMaterialReferenceRegistry().has('mat_metal'), false);
    assert.equal(h.paletteStore.getMaterialReference('mat_wood').image_png_base64, WOOD_PNG);
  } finally {
    unsub();
    h.cleanup();
  }
});

test('2. Same-color collision immunity and rename immunity in PaletteStore + UI', async () => {
  const h = createHarness();
  try {
    // Add second material sharing exact #8B5A2B hex color with mat_wood
    const leatherAdd = h.engine.addMaterial({
      id: 'mat_leather',
      name: 'Brown Leather',
      prompt: 'stitched brown leather grip',
      color: '#8B5A2B',
    });
    assert.equal(leatherAdd.ok, true);
    assert.equal(
      h.paletteStore.getMaterial('mat_wood').color,
      h.paletteStore.getMaterial('mat_leather').color
    );

    const fileInput = h.panel.element.querySelector('#input-material-ref-file');
    const thumbImg = h.panel.element.querySelector('#material-ref-thumb');
    const weightSlider = h.panel.element.querySelector('#input-material-ref-weight');
    const nameInput = h.panel.element.querySelector('#input-material-name');

    // Attach distinct references to each same-color material via UI
    h.engine.selectMaterial('mat_wood');
    fileInput.files = [makePngFile('wood.png', WOOD_PNG)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();
    weightSlider.value = '0.70';
    weightSlider.dispatchEvent({ type: 'input' });

    h.engine.selectMaterial('mat_leather');
    fileInput.files = [makePngFile('leather.png', LEATHER_PNG)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();
    weightSlider.value = '0.35';
    weightSlider.dispatchEvent({ type: 'input' });

    // Verify zero collision despite identical #8B5A2B hex color
    h.engine.selectMaterial('mat_wood');
    assert.equal(thumbImg.src, `data:image/png;base64,${WOOD_PNG}`);
    assert.equal(weightSlider.value, '0.70');

    h.engine.selectMaterial('mat_leather');
    assert.equal(thumbImg.src, `data:image/png;base64,${LEATHER_PNG}`);
    assert.equal(weightSlider.value, '0.35');

    // Rename mat_wood via UI input -> reference, weight, revision, and thumb stay 100% preserved
    h.engine.selectMaterial('mat_wood');
    const revBeforeRename = h.paletteStore.getMaterialReferenceRevision('mat_wood');
    nameInput.value = 'Aged Oak Handle';
    nameInput.dispatchEvent({ type: 'input', isComposing: false });

    assert.equal(h.paletteStore.getMaterial('mat_wood').name, 'Aged Oak Handle');
    assert.equal(h.paletteStore.getMaterialReference('mat_wood').image_png_base64, WOOD_PNG);
    assert.equal(h.paletteStore.getMaterialReference('mat_wood').weight, 0.7);
    assert.equal(h.paletteStore.getMaterialReferenceRevision('mat_wood'), revBeforeRename);
    assert.equal(thumbImg.src, `data:image/png;base64,${WOOD_PNG}`);
    assert.equal(h.paletteStore.getMaterialReference('mat_leather').image_png_base64, LEATHER_PNG);
  } finally {
    h.cleanup();
  }
});

test('3. Selective per-layer auto-preview invalidation, stale response rejection, and /preview + /finish materials[].reference payloads', async () => {
  const h = createHarness();
  const mockServer = makeMockServerFetch({
    supportsPerMaterialReference: true,
    delayMode: 'none',
  });
  const conn = new ConnectionManager({
    engine: h.engine,
    fetchImpl: mockServer.fetchImpl,
    storage: null,
  });
  const scheduler = new AutoPreviewScheduler({
    engine: h.engine,
    connectionManager: conn,
    autoStart: false,
  });
  const manualFinish = new ManualFinishController({
    engine: h.engine,
    connectionManager: conn,
  });

  try {
    const connRes = await conn.connect();
    assert.equal(connRes.ok, true);
    assert.equal(conn.supportsPerMaterialReference(), true);

    const laceAdd = h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: 'floral lace pattern',
      color: '#FFD4D4',
    });
    assert.equal(laceAdd.ok, true);

    const woodMat = h.paletteStore.getMaterial('mat_wood');
    const metalMat = h.paletteStore.getMaterial('mat_metal');
    const laceMat = h.paletteStore.getMaterial('mat_lace');

    // Layer 1: wood ONLY; Layer 2: metal ONLY; Layer 3: wood + lace
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, woodMat, 4, 4, 24, 24);

    const l2 = h.engine.addLayer({ name: 'Metal Layer' }).layer;
    paintMaterialRect(h.layerStore, l2.id, metalMat, 32, 4, 24, 24);

    const l3 = h.engine.addLayer({ name: 'Lace Layer' }).layer;
    paintMaterialRect(h.layerStore, l3.id, woodMat, 4, 34, 20, 20);
    paintMaterialRect(h.layerStore, l3.id, laceMat, 28, 34, 28, 20);

    // Attach references to wood and lace (leave metal unassigned)
    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.85,
    });

    // Tick 1: initial dispatch for all 3 layers
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 3);
    const r1 = await Promise.all(t1.promises);
    assert.ok(r1.every((x) => x.outcome === 'applied'));
    assert.equal(mockServer.captured.length, 3);

    // Verify /preview payload wire contract: materials[].reference = { image_png_base64, mode, weight }
    const l2Payload = mockServer.captured.find((p) => p.layer_id === l2.id);
    const l3Payload = mockServer.captured.find((p) => p.layer_id === l3.id);
    assert.equal(l2Payload.materials.length, 1);
    assert.equal('reference' in l2Payload.materials[0], false, 'Unassigned metal omits reference key');
    assert.equal('reference_image' in l2Payload.materials[0], false);

    const l3Wood = l3Payload.materials.find((m) => m.id === 'mat_wood');
    const l3Lace = l3Payload.materials.find((m) => m.id === 'mat_lace');
    assert.deepEqual(l3Wood.reference, {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    assert.deepEqual(l3Lace.reference, {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.85,
    });
    assert.equal('reference_image' in l3Lace, false, 'Must not send duplicate reference_image alongside reference');

    // Replace mat_lace reference -> ONLY l3 (lace layer) invalidates & dispatches!
    mockServer.captured.length = 0;
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_B_PNG,
      mode: 'pattern',
      weight: 0.85,
    });
    const t2 = scheduler.tick({ reason: 'interval' });
    assert.deepEqual(
      t2.dispatched.map((d) => d.layerId),
      [l3.id],
      'Replacing lace ref must trigger ONLY the layer using mat_lace'
    );
    await Promise.all(t2.promises);
    assert.equal(mockServer.captured.length, 1);
    assert.equal(
      mockServer.captured[0].materials.find((m) => m.id === 'mat_lace').reference.image_png_base64,
      LACE_B_PNG
    );

    // Adjust mat_lace weight -> ONLY l3 dispatches!
    mockServer.captured.length = 0;
    h.paletteStore.setMaterialReferenceWeight('mat_lace', 0.45);
    const t3 = scheduler.tick({ reason: 'interval' });
    assert.deepEqual(t3.dispatched.map((d) => d.layerId), [l3.id]);
    await Promise.all(t3.promises);
    assert.equal(
      mockServer.captured[0].materials.find((m) => m.id === 'mat_lace').reference.weight,
      0.45
    );

    // Clear mat_lace reference -> ONLY l3 dispatches and omits lace reference!
    mockServer.captured.length = 0;
    h.paletteStore.clearMaterialReference('mat_lace');
    const t4 = scheduler.tick({ reason: 'interval' });
    assert.deepEqual(t4.dispatched.map((d) => d.layerId), [l3.id]);
    await Promise.all(t4.promises);
    const clearedLaceEntry = mockServer.captured[0].materials.find((m) => m.id === 'mat_lace');
    assert.equal('reference' in clearedLaceEntry, false);
    assert.equal(
      mockServer.captured[0].materials.find((m) => m.id === 'mat_wood').reference.image_png_base64,
      WOOD_PNG
    );

    // Manual /finish payload also overlays materials[].reference cleanly
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.9,
    });
    mockServer.captured.length = 0;
    const finRes = await manualFinish.generateFinish({ layerId: l3.id });
    assert.equal(finRes.status, 'ready');
    assert.equal(mockServer.captured.length, 1);
    assert.equal(mockServer.captured[0].mode, 'finish');
    assert.deepEqual(
      mockServer.captured[0].materials.find((m) => m.id === 'mat_lace').reference,
      { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.9 }
    );
  } finally {
    manualFinish.destroy();
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('4. Mid-flight per-material reference replacement rejects stale pre-change preview and coalesces latest reference', async () => {
  const h = createHarness();
  const mockServer = makeMockServerFetch({
    supportsPerMaterialReference: true,
    delayMode: 'manual',
  });
  const conn = new ConnectionManager({
    engine: h.engine,
    fetchImpl: mockServer.fetchImpl,
    storage: null,
  });
  const scheduler = new AutoPreviewScheduler({
    engine: h.engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    await conn.connect();
    const laceAdd = h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Lace',
      prompt: 'lace',
      color: '#FFD4D4',
    });
    assert.equal(laceAdd.ok, true);
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_lace'), 8, 8, 32, 32);

    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.8,
    });

    // Dispatch request #1 with LACE_A_PNG
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 1);
    assert.equal(mockServer.captured.length, 1);
    assert.equal(
      mockServer.captured[0].materials[0].reference.image_png_base64,
      LACE_A_PNG
    );

    // Replace reference with LACE_B_PNG while request #1 is STILL in-flight
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_B_PNG,
      mode: 'pattern',
      weight: 0.8,
    });

    // Resolve stale request #1 -> MUST be rejected as stale_settings & auto-dispatch request #2!
    mockServer.releaseNext();
    const [res1] = await Promise.all(t1.promises);
    assert.equal(res1.outcome, 'discarded_stale');
    assert.equal(res1.reason, 'stale_settings');

    assert.equal(mockServer.captured.length, 2, 'Coalesced follow-up dispatched immediately');
    assert.equal(
      mockServer.captured[1].materials[0].reference.image_png_base64,
      LACE_B_PNG
    );

    mockServer.releaseNext();
    await flushMicrotasks();
    const snap = scheduler.getMetricsSnapshot();
    assert.equal(snap.counters.discarded_stale, 1);
    assert.equal(snap.counters.applied, 1);
  } finally {
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('5. Unsupported server (/capabilities supports_per_material_reference: false & absent): UI shows concise notice, payload omits per-material ref, global reference_image NEVER polluted', async () => {
  // Mount PalettePanel BEFORE ConnectionManager (exact live app.js initialization order!)
  const h = createHarness();
  const unsupportedMock = makeMockServerFetch({
    supportsPerMaterialReference: false,
    includeFeatureFlag: true,
    referenceImageSupported: true,
  });
  const supportedMock = makeMockServerFetch({
    supportsPerMaterialReference: true,
    includeFeatureFlag: true,
    referenceImageSupported: true,
  });
  const legacyMock = makeMockServerFetch({
    includeFeatureFlag: false,
    referenceImageSupported: true,
  });

  const activeMockRef = { current: unsupportedMock };
  const routingFetch = (url, init) => activeMockRef.current.fetchImpl(url, init);

  const conn = new ConnectionManager({
    engine: h.engine,
    fetchImpl: routingFetch,
    storage: null,
  });
  const scheduler = new AutoPreviewScheduler({
    engine: h.engine,
    connectionManager: conn,
    autoStart: false,
  });
  const manualFinish = new ManualFinishController({
    engine: h.engine,
    connectionManager: conn,
  });

  try {
    const warnBadge = h.panel.element.querySelector('#material-ref-unsupported-badge');
    // Offline: notice badge stays hidden
    assert.equal(warnBadge.classList.contains('is-hidden'), true);

    const woodMat = h.paletteStore.getMaterial('mat_wood');
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, woodMat, 8, 8, 32, 32);

    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.75,
    });

    // Connect to server with supports_per_material_reference: false (global reference_image = null)
    const blockedEvents = [];
    conn.on('material:reference:blocked', (ev) => blockedEvents.push(ev));

    const c1 = await conn.connect();
    assert.equal(c1.ok, true);
    assert.equal(conn.supportsPerMaterialReference(), false);
    assert.equal(warnBadge.classList.contains('is-hidden'), false, 'Unsupported server shows concise notice');
    assert.match(warnBadge.textContent, /unsupported/i);
    assert.match(warnBadge.textContent, /not applied globally/i);

    // /preview payload omits per-material reference AND never pollutes global reference_image!
    const t1 = scheduler.tick({ reason: 'interval' });
    await Promise.all(t1.promises);
    assert.equal(unsupportedMock.captured.length, 1);
    const prevPayload = unsupportedMock.captured[0];
    assert.equal('reference' in prevPayload.materials[0], false);
    assert.equal('reference_image' in prevPayload.materials[0], false);
    assert.equal(prevPayload.reference_image, undefined, 'Global reference_image must NEVER be polluted');
    assert.equal(blockedEvents.length, 1);
    assert.deepEqual(blockedEvents[0].blockedMaterialIds, ['mat_wood']);
    assert.equal(blockedEvents[0].promotesToGlobal, false);

    // With explicit global reference set, /finish keeps ONLY global reference and omits per-material ref
    h.paletteStore.setReferenceImage({
      image_png_base64: GLOBAL_PNG,
      mode: 'style',
      weight: 0.6,
    });
    await manualFinish.generateFinish({ layerId: l1.id });
    assert.equal(unsupportedMock.captured.length, 2);
    const finPayload = unsupportedMock.captured[1];
    assert.equal('reference' in finPayload.materials[0], false);
    assert.equal(
      finPayload.reference_image.image_png_base64,
      GLOBAL_PNG,
      'Global reference_image must stay strictly the global image, never replaced by mat_wood'
    );

    // Legacy server omitting features.supports_per_material_reference defaults safely to false
    activeMockRef.current = legacyMock;
    await conn.reconnect();
    assert.equal(conn.supportsPerMaterialReference(), false);
    assert.equal(warnBadge.classList.contains('is-hidden'), false);

    // Reconnect to server supporting per-material references -> warning hides & payload includes reference
    activeMockRef.current = supportedMock;
    await conn.reconnect();
    assert.equal(conn.supportsPerMaterialReference(), true);
    assert.equal(warnBadge.classList.contains('is-hidden'), true);

    await manualFinish.generateFinish({ layerId: l1.id });
    assert.equal(supportedMock.captured.length, 1);
    assert.deepEqual(supportedMock.captured[0].materials[0].reference, {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.75,
    });
    assert.equal(supportedMock.captured[0].reference_image.image_png_base64, GLOBAL_PNG);

    // Disconnect -> notice badge hides offline
    conn.disconnect();
    assert.equal(warnBadge.classList.contains('is-hidden'), true);
  } finally {
    manualFinish.destroy();
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('6. Lossless .assetink.json save/reload, legacy v1 backward-compat load, corrupt-PNG atomic guard, and ProjectLibraryStore allowlist preservation', async () => {
  const h = createHarness();
  const mockServer = makeMockServerFetch({ supportsPerMaterialReference: true });
  const conn = new ConnectionManager({
    engine: h.engine,
    fetchImpl: mockServer.fetchImpl,
    storage: null,
  });
  const scheduler = new AutoPreviewScheduler({
    engine: h.engine,
    connectionManager: conn,
    autoStart: false,
  });

  const app = {
    engine: h.engine,
    layerStore: h.layerStore,
    paletteStore: h.paletteStore,
    connectionManager: conn,
    autoPreview: scheduler,
  };

  try {
    await conn.connect();

    // Build 3-material scene with per-material refs AND a separate global style reference
    h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: 'embroidered floral lace',
      color: '#FFD4D4',
    });
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_wood'), 4, 4, 24, 24);
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_lace'), 32, 32, 24, 24);

    h.paletteStore.setReferenceImage({
      image_png_base64: GLOBAL_PNG,
      mode: 'style',
      weight: 0.65,
    });
    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    h.paletteStore.setMaterialReference('mat_metal', {
      image_png_base64: METAL_PNG,
      mode: 'style',
      weight: 0.45,
    });
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.88,
    });

    // 6a. Direct PaletteStore.toJSON() / fromJSON() round-trip
    const directJson = JSON.stringify(h.paletteStore.toJSON());
    const clonedPalette = PaletteStore.fromJSON(JSON.parse(directJson));
    assert.deepEqual(clonedPalette.getMaterialReference('mat_wood'), {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    assert.deepEqual(clonedPalette.getMaterialReference('mat_metal'), {
      image_png_base64: METAL_PNG,
      mode: 'style',
      weight: 0.45,
    });
    assert.deepEqual(clonedPalette.getMaterialReference('mat_lace'), {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.88,
    });
    assert.equal(clonedPalette.referenceImage.image_png_base64, GLOBAL_PNG);

    // 6b. Full .assetink.json save -> wipe -> atomic reload
    const savedJson = serializeProjectToJson(app, { savedAt: '2027-01-01T00:00:00.000Z' });
    const parsedSaved = JSON.parse(savedJson);
    assert.ok(parsedSaved.palette.materialReferences, 'Serialized project includes palette.materialReferences');
    assert.deepEqual(
      Object.keys(parsedSaved.palette.materialReferences.byMaterialId).sort(),
      ['mat_lace', 'mat_metal', 'mat_wood']
    );

    // Wipe live state completely
    h.engine.newDocument(64, 64);
    h.paletteStore.setReferenceImage(null);
    h.paletteStore.clearMaterialReference('mat_wood');
    h.paletteStore.clearMaterialReference('mat_metal');
    h.paletteStore.clearMaterialReference('mat_lace');
    assert.equal(h.paletteStore.getMaterialReference('mat_lace'), null);

    // Reload saved project
    mockServer.captured.length = 0;
    const loadRes = await loadProjectIntoApp(app, savedJson);
    assert.equal(loadRes.ok, true, `Reload failed: ${loadRes.message || ''}`);
    assert.equal(loadRes.summary.materialReferenceCount, 3);
    assert.deepEqual(h.paletteStore.getMaterialReference('mat_wood'), {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    assert.deepEqual(h.paletteStore.getMaterialReference('mat_metal'), {
      image_png_base64: METAL_PNG,
      mode: 'style',
      weight: 0.45,
    });
    assert.deepEqual(h.paletteStore.getMaterialReference('mat_lace'), {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.88,
    });
    assert.equal(h.paletteStore.referenceImage.image_png_base64, GLOBAL_PNG);

    // Loading a project NEVER auto-triggers generation
    const postLoadTick = scheduler.tick({ reason: 'interval' });
    assert.equal(postLoadTick.dispatched.length, 0);
    assert.equal(mockServer.captured.length, 0);

    // UI immediately reflects restored active material's reference
    h.engine.selectMaterial('mat_lace');
    assert.equal(
      h.panel.element.querySelector('#material-ref-thumb').src,
      `data:image/png;base64,${LACE_A_PNG}`
    );
    assert.equal(h.panel.element.querySelector('#input-material-ref-weight').value, '0.88');

    // 6c. Corrupt per-material reference PNG is rejected atomically without mutating live state
    const corruptObj = JSON.parse(savedJson);
    corruptObj.palette.materialReferences.byMaterialId.mat_lace.image_png_base64 =
      `data:image/png;base64,${LACE_A_PNG}`;
    const corruptLoad = await loadProjectIntoApp(app, JSON.stringify(corruptObj));
    assert.equal(corruptLoad.ok, false);
    assert.equal(corruptLoad.code, 'INVALID_MATERIAL_REFERENCE');
    assert.equal(
      h.paletteStore.getMaterialReference('mat_lace').image_png_base64,
      LACE_A_PNG,
      'Live palette must stay intact after rejected corrupt load'
    );

    // 6d. Legacy v1 .assetink.json lacking palette.materialReferences loads cleanly
    const legacyV1Obj = JSON.parse(savedJson);
    delete legacyV1Obj.palette.materialReferences;
    const legacyCheck = validateAndParseProject(JSON.stringify(legacyV1Obj));
    assert.equal(legacyCheck.ok, true);
    const legacyLoad = await loadProjectIntoApp(app, JSON.stringify(legacyV1Obj));
    assert.equal(legacyLoad.ok, true, `Legacy v1 load failed: ${legacyLoad.message || ''}`);
    assert.equal(legacyLoad.summary.materialReferenceCount, 0);
    assert.equal(h.paletteStore.getMaterialReference('mat_wood'), null);
    assert.equal(h.paletteStore.getMaterialReference('mat_metal'), null);
    assert.equal(h.paletteStore.getMaterialReference('mat_lace'), null);
    assert.equal(
      h.paletteStore.referenceImage.image_png_base64,
      GLOBAL_PNG,
      'Legacy v1 global referenceImage must remain intact'
    );

    // 6e. ProjectLibraryStore preserves sanitized palette.materialReferences while stripping secrets
    const library = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter(),
    });
    const dirtyProject = JSON.parse(savedJson);
    dirtyProject.serverUrl = 'http://127.0.0.1:18000';
    dirtyProject.palette.materialReferences.byMaterialId.mat_lace.authToken = 'secret-token-xyz';
    dirtyProject.palette.materialReferences.byMaterialId.mat_lace.extraUnknown = 'strip-me';

    const created = await library.createProject({
      name: 'Material Ref Prop',
      projectData: dirtyProject,
    });
    const loadedRecord = await library.getProject(created.id);
    const canonicalProject = JSON.parse(loadedRecord.projectJson);
    assert.equal('serverUrl' in canonicalProject, false);
    assert.deepEqual(
      canonicalProject.palette.materialReferences.byMaterialId.mat_lace,
      {
        image_png_base64: LACE_A_PNG,
        mode: 'pattern',
        weight: 0.88,
      },
      'ProjectLibraryStore must preserve allowlisted materialReferences and strip non-allowlisted keys'
    );
    assert.deepEqual(
      canonicalProject.palette.materialReferences.byMaterialId.mat_wood,
      {
        image_png_base64: WOOD_PNG,
        mode: 'texture',
        weight: 0.72,
      }
    );
    const exportedJson = await library.exportProjectFileJson(created.id);
    const reParsed = JSON.parse(exportedJson.jsonText);
    assert.deepEqual(
      Object.keys(reParsed.palette.materialReferences.byMaterialId).sort(),
      ['mat_lace', 'mat_metal', 'mat_wood']
    );
    const duplicated = await library.duplicateProject(created.id);
    const dupLoaded = await library.getProject(duplicated.id);
    assert.deepEqual(
      JSON.parse(dupLoaded.projectJson).palette.materialReferences,
      reParsed.palette.materialReferences,
      'ProjectLibraryStore.duplicateProject must preserve per-material references losslessly'
    );
    const imported = await library.importProjectFileJson(exportedJson.jsonText, {
      name: 'Re-imported Material Ref Prop',
    });
    const impLoaded = await library.getProject(imported.id);
    assert.deepEqual(
      JSON.parse(impLoaded.projectJson).palette.materialReferences,
      reParsed.palette.materialReferences,
      'ProjectLibraryStore.importProjectFileJson must preserve per-material references losslessly'
    );
  } finally {
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('7. Zero Japanese runtime strings in all Issue #79 modified web/ files', () => {
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
  const zeroJpEntireFile = [
    'web/src/canvas/paletteStore.js',
    'web/src/canvas/palettePanel.js',
    'web/src/editor/autoPreviewScheduler.js',
    'web/src/storage/projectFormat.js',
    'web/src/storage/projectStorage.js',
    'web/src/storage/projectLibraryStore.js',
  ];
  for (const rel of zeroJpEntireFile) {
    const content = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    assert.equal(
      jpRe.test(content),
      false,
      `${rel} must contain zero Japanese characters`
    );
  }
  // Strip block/line comments when verifying runtime strings in connectionManager.js
  const connSrc = fs
    .readFileSync(path.join(REPO_ROOT, 'web/src/editor/connectionManager.js'), 'utf8')
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|\s)\/\/.*$/gm, '');
  assert.equal(
    jpRe.test(connSrc),
    false,
    'web/src/editor/connectionManager.js must contain zero Japanese runtime strings'
  );
});
