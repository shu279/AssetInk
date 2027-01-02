/**
 * End-to-End Frontend Verification Suite for Issue #156 Part A:
 * Removal of Object Palette Material Reference UI, Retirement of Per-Material
 * Reference Transmission, and Backward-Compatible Legacy Project Preservation.
 *
 * Covers:
 * 1. Object Palette (`createPalettePanel`) renders ZERO Material Reference DOM
 *    controls (`#material-ref-block`, file input, thumbnail, Upload Image, Clear,
 *    Strength, Mode, unsupported-server warning badge, `· Ref` list badge) and
 *    injects ZERO `#assetink-material-ref-styles` stylesheets — offline, online,
 *    and even when opening legacy projects with saved per-material references.
 * 2. Auto-Preview, Stream Preview (Mode B & C), Test Send, and Manual Finish
 *    NEVER send `materials[].reference` or `materials[].reference_image` in
 *    `/generate` payloads (even when a server advertises legacy support), NEVER
 *    emit blocked-reference warnings, and NEVER repurpose saved per-material
 *    images as the global Style Reference (`reference_image`).
 * 3. Legacy saved `material.reference` data has ZERO impact on
 *    `computeLayerSettingsFingerprint`, `AutoPreviewScheduler` dirtying, or
 *    `StreamPreviewController` Condition C -> B compatibility fallback; and
 *    `StreamPreviewController` reacts to `interiorAlphaMode`, `cropDetailMode`,
 *    and `synthesisMode` updates alongside `strength`.
 * 4. Old `.assetink.json` projects containing saved `palette.materialReferences`
 *    or inline `materials[].reference` open, save, and round-trip cleanly via
 *    `PaletteStore`, `projectFormat.js`, `projectStorage.js`, and
 *    `ProjectLibraryStore` without deleting saved data or leaking to global ref.
 * 5. Zero Japanese runtime strings in all modified `web/` files.
 *
 * Run with: node --test tests/web/test_material_reference_ui.mjs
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
  doc.createElementNS = (_ns, tag) => doc.createElement(tag);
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
const {
  AutoPreviewScheduler,
  computeLayerSettingsFingerprint,
} = await import('../../web/src/editor/autoPreviewScheduler.js');
const {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
} = await import('../../web/src/editor/streamPreviewController.js');
const { GenerationSettingsStore } = await import('../../web/src/editor/generationSettingsStore.js');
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
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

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
    stream_diffusion: {
      supported: true,
      supports_multi_material: false,
      supports_reference_image: false,
      supports_per_material_reference: false,
      supports_negative_prompt: true,
      accepts_stream_tags: true,
    },
    features: {
      ...features,
      stream_diffusion: true,
    },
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
// 3. Test Cases (Issue #156 Part A)
// =============================================================================

test('1. Object Palette omits ALL Material Reference DOM controls, injected CSS, and Ref badges (offline, online, & with legacy saved data)', async () => {
  const mockServer = makeMockServerFetch({ supportsPerMaterialReference: false });
  const h = createHarness();
  const conn = new ConnectionManager({
    engine: h.engine,
    fetchImpl: mockServer.fetchImpl,
    storage: null,
  });

  try {
    // Attach legacy per-material reference data in PaletteStore & connect to an unsupported server
    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.75,
    });
    const secondPanel = createPalettePanel(h.engine, {
      includeGlobalPrompts: false,
      connectionManager: conn,
    });
    await conn.connect();
    h.engine.selectMaterial('mat_wood');

    const forbiddenIds = [
      'material-ref-block',
      'material-ref-status',
      'material-ref-unsupported-badge',
      'input-material-ref-file',
      'material-ref-thumb-wrap',
      'material-ref-thumb',
      'btn-material-ref-upload',
      'btn-material-ref-clear',
      'material-ref-controls',
      'input-material-ref-weight',
      'material-ref-weight-value',
      'input-material-ref-mode',
    ];
    for (const panelEl of [h.panel.element, secondPanel.element]) {
      for (const id of forbiddenIds) {
        assert.equal(panelEl.querySelector(`#${id}`), null, `#${id} must not exist in Object Palette DOM`);
      }
      const fileInputs = panelEl
        .querySelectorAll('input')
        .filter((inp) => inp.type === 'file');
      assert.equal(fileInputs.length, 0, 'Object Palette must contain zero file inputs');

      const allText = panelEl
        .querySelectorAll('span')
        .concat(panelEl.querySelectorAll('button'), panelEl.querySelectorAll('div'))
        .map((n) => n.textContent || '')
        .join(' ');
      assert.equal(/Material Reference/i.test(allText), false, 'Must not render Material Reference label');
      assert.equal(/Upload Image|Replace Image/i.test(allText), false, 'Must not render Upload/Replace Image button');
      assert.equal(/Per-material reference unsupported/i.test(allText), false, 'Must not render unsupported warning badge');
      assert.equal(/· Ref\b/.test(allText), false, 'Material list row must not render · Ref badge');
    }

    assert.equal(
      document.head.querySelector('#assetink-material-ref-styles'),
      null,
      'Must not inject #assetink-material-ref-styles stylesheet'
    );
    secondPanel.destroy();
  } finally {
    conn.destroy();
    h.cleanup();
  }
});

test('2. Auto-Preview, Stream Preview, Test Send, and Manual Finish NEVER send per-material reference fields or leak them to global reference_image', async () => {
  const h = createHarness();
  const mockServer = makeMockServerFetch({
    supportsPerMaterialReference: true,
    referenceImageSupported: true,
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
  const streamCtrl = new StreamPreviewController({
    engine: h.engine,
    connectionManager: conn,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    autoStart: false,
  });

  try {
    const blockedEvents = [];
    conn.on('material:reference:blocked', (ev) => blockedEvents.push(ev));

    const connRes = await conn.connect();
    assert.equal(connRes.ok, true);
    assert.equal(conn.supportsPerMaterialReference(), false, 'Per-material ref transmission is retired');

    h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: 'delicate floral lace trim',
      color: '#FFD4D4',
    });

    const woodMat = h.paletteStore.getMaterial('mat_wood');
    const laceMat = h.paletteStore.getMaterial('mat_lace');
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, woodMat, 4, 4, 24, 24);
    paintMaterialRect(h.layerStore, l1.id, laceMat, 32, 32, 24, 24);

    // Populate legacy saved per-material references (global reference_image remains null!)
    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.75,
    });
    h.paletteStore.setMaterialReference('mat_lace', {
      image_png_base64: LACE_A_PNG,
      mode: 'pattern',
      weight: 0.85,
    });

    // 2a. Auto-preview payload omits per-material reference AND does NOT populate global reference_image
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 1);
    await Promise.all(t1.promises);

    // 2b. Manual test send payload omits per-material reference AND keeps global reference_image absent
    await conn.sendTestSketch({ layerId: l1.id, mode: 'preview' });

    // 2c. Manual finish payload omits per-material reference AND keeps global reference_image absent
    const fin1 = await manualFinish.generateFinish({ layerId: l1.id });
    assert.equal(fin1.status, 'ready');
    await manualFinish.cancelCandidate();

    // 2d. StreamPreviewController Mode C/B dispatch omits per-material reference AND keeps global reference_image absent
    const l2 = h.layerStore.getLayers()[1];
    h.engine.renameLayer(l2.id, 'Stream Layer');
    h.engine.setActiveLayer(l2.id);
    h.engine.setLayerAutoPreview(l2.id, true);
    paintMaterialRect(h.layerStore, l2.id, woodMat, 8, 8, 24, 24);
    streamCtrl.start();
    streamCtrl.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
    paintMaterialRect(h.layerStore, l2.id, woodMat, 12, 12, 16, 16);
    await streamCtrl.waitForIdle();
    streamCtrl.notifyStrokeEnd({ layerId: l2.id, tool: 'brush' });
    await streamCtrl.waitForIdle();
    streamCtrl.stop();

    assert.ok(mockServer.captured.length >= 5, `Expected >=5 captured payloads, got ${mockServer.captured.length}`);
    for (const payload of mockServer.captured) {
      assert.equal(
        payload.reference_image,
        undefined,
        `Legacy per-material ref must NEVER leak into global reference_image (${payload.request_id})`
      );
      for (const mat of payload.materials || []) {
        assert.equal('reference' in mat, false, `materials[${mat.id}] must omit reference`);
        assert.equal('reference_image' in mat, false, `materials[${mat.id}] must omit reference_image`);
      }
    }

    // 2e. Explicit global Style Reference is preserved verbatim while per-material refs stay omitted
    mockServer.captured.length = 0;
    h.paletteStore.setReferenceImage({
      image_png_base64: GLOBAL_PNG,
      mode: 'style',
      weight: 0.6,
    });
    const fin2 = await manualFinish.generateFinish({ layerId: l1.id });
    assert.equal(fin2.status, 'ready');
    assert.equal(mockServer.captured.length, 1);
    assert.deepEqual(mockServer.captured[0].reference_image, {
      image_png_base64: GLOBAL_PNG,
      mode: 'style',
      weight: 0.6,
    });
    for (const mat of mockServer.captured[0].materials) {
      assert.equal('reference' in mat, false);
      assert.equal('reference_image' in mat, false);
    }

    // 2f. applyMaterialReferencesToPayload strips any synthetic legacy reference keys on materials[]
    const stripped = conn.applyMaterialReferencesToPayload({
      reference_image: { image_png_base64: GLOBAL_PNG, mode: 'style', weight: 0.6 },
      materials: [
        {
          id: 'mat_wood',
          reference: { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 },
          reference_image: { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 },
        },
      ],
    });
    assert.equal('reference' in stripped.payload.materials[0], false);
    assert.equal('reference_image' in stripped.payload.materials[0], false);
    assert.equal(stripped.payload.reference_image.image_png_base64, GLOBAL_PNG);
    assert.deepEqual(stripped.warnings, []);
    assert.deepEqual(stripped.blockedMaterialIds, []);
    assert.equal(blockedEvents.length, 0, 'Must not emit blocked warnings for legacy saved refs');
    assert.deepEqual(conn.getState().lastMaterialReferenceWarnings, []);
  } finally {
    streamCtrl.destroy();
    manualFinish.destroy();
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('3. Legacy saved material.reference does NOT affect Auto-Preview fingerprint or trigger StreamPreview Condition C -> B fallback', async () => {
  const h = createHarness();
  const mockServer = makeMockServerFetch({ supportsPerMaterialReference: true });
  const genSettings = new GenerationSettingsStore();
  const conn = new ConnectionManager({
    engine: h.engine,
    generationSettings: genSettings,
    fetchImpl: mockServer.fetchImpl,
    storage: null,
  });
  const scheduler = new AutoPreviewScheduler({
    engine: h.engine,
    connectionManager: conn,
    generationSettings: genSettings,
    autoStart: false,
  });
  const streamCtrl = new StreamPreviewController({
    engine: h.engine,
    connectionManager: conn,
    generationSettings: genSettings,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    autoStart: false,
  });

  try {
    await conn.connect();
    const woodMat = h.paletteStore.getMaterial('mat_wood');
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, woodMat, 6, 6, 24, 24);

    // Initial tick applies cleanly
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 1);
    await Promise.all(t1.promises);

    const fpBefore = computeLayerSettingsFingerprint(l1, h.paletteStore, genSettings);
    const verBefore = scheduler.settingsVersion;
    const streamVerBefore = streamCtrl.settingsVersion;

    // Adding, adjusting, and clearing legacy per-material references has ZERO effect on fingerprint or dirty state
    h.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: WOOD_PNG,
      mode: 'texture',
      weight: 0.72,
    });
    assert.equal(computeLayerSettingsFingerprint(l1, h.paletteStore, genSettings), fpBefore);
    assert.equal(scheduler.settingsVersion, verBefore);
    assert.equal(streamCtrl.settingsVersion, streamVerBefore);

    h.paletteStore.setMaterialReferenceWeight('mat_wood', 0.45);
    h.paletteStore.setMaterialReferenceMode('mat_wood', 'pattern');
    assert.equal(computeLayerSettingsFingerprint(l1, h.paletteStore, genSettings), fpBefore);
    assert.equal(scheduler.tick({ reason: 'interval' }).dispatched.length, 0);

    // StreamPreviewController Condition C stays compatible (NO Condition C -> B fallback!)
    const compatWithLegacyRef = streamCtrl.getCompatibility(l1);
    assert.equal(compatWithLegacyRef.compatible, true);
    assert.equal(compatWithLegacyRef.effectiveMode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    assert.equal(compatWithLegacyRef.fallbackReason, null);
    assert.equal(compatWithLegacyRef.conditioning.hasPerMaterialReference, false);

    h.paletteStore.clearMaterialReference('mat_wood');
    assert.equal(computeLayerSettingsFingerprint(l1, h.paletteStore, genSettings), fpBefore);
    assert.equal(scheduler.tick({ reason: 'interval' }).dispatched.length, 0);

    // Meanwhile, StreamPreviewController DOES respond to interiorAlphaMode, cropDetailMode, and synthesisMode changes
    const v0 = streamCtrl.settingsVersion;
    genSettings.setInteriorAlphaMode('auto');
    assert.equal(streamCtrl.settingsVersion, v0 + 1);
    genSettings.setCropDetailMode('auto');
    assert.equal(streamCtrl.settingsVersion, v0 + 2);
    genSettings.setSynthesisMode('layout_guided');
    assert.equal(streamCtrl.settingsVersion, v0 + 3);
  } finally {
    streamCtrl.destroy();
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('4. Backward compatibility: legacy .assetink.json projects with saved material.reference open & save losslessly without leaking to global Style Reference', async () => {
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

    // Build a legacy project containing saved per-material references and NO global Style Reference
    h.engine.addMaterial({
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: 'embroidered floral lace',
      color: '#FFD4D4',
    });
    const l1 = h.layerStore.getActiveLayer();
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_wood'), 4, 4, 24, 24);
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_lace'), 32, 32, 24, 24);

    // Add custom swatches to mat_wood to also verify end-to-end .assetink.json swatch order persistence (#154)
    h.engine.addMaterialPaletteColor('mat_wood', '#2A9D8F');
    h.engine.addMaterialPaletteColor('mat_wood', '#E76F51');
    const expectedWoodSwatches = ['#8B5A2B', '#C19A6B', '#5C3A1E', '#2A9D8F', '#E76F51'];
    assert.deepEqual(h.paletteStore.getMaterial('mat_wood').paletteColors, expectedWoodSwatches);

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

    // 4a. PaletteStore.toJSON() / fromJSON() preserves saved material.reference untouched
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
    assert.equal(clonedPalette.referenceImage, null, 'Saved per-material refs must never populate global referenceImage');

    // 4b. Full .assetink.json save -> wipe -> reload preserves legacy per-material refs untouched
    const savedNoGlobalJson = serializeProjectToJson(app, { savedAt: '2027-01-01T00:00:00.000Z' });
    const parsedSaved = JSON.parse(savedNoGlobalJson);
    assert.ok(parsedSaved.palette.materialReferences, 'Serialized project preserves palette.materialReferences');
    assert.deepEqual(
      Object.keys(parsedSaved.palette.materialReferences.byMaterialId).sort(),
      ['mat_lace', 'mat_metal', 'mat_wood']
    );
    assert.equal(parsedSaved.palette.referenceImage, null);

    // Wipe live state completely
    h.engine.newDocument(64, 64);
    h.paletteStore.setReferenceImage(null);
    h.paletteStore.clearMaterialReference('mat_wood');
    h.paletteStore.clearMaterialReference('mat_metal');
    h.paletteStore.clearMaterialReference('mat_lace');

    // Reload saved legacy project
    mockServer.captured.length = 0;
    const loadRes = await loadProjectIntoApp(app, savedNoGlobalJson);
    assert.equal(loadRes.ok, true, `Reload failed: ${loadRes.message || ''}`);
    assert.equal(loadRes.summary.materialReferenceCount, 3);
    assert.deepEqual(h.paletteStore.getMaterial('mat_wood').paletteColors, expectedWoodSwatches);
    h.engine.selectMaterial('mat_wood');
    const reloadedSwatches = h.panel.element.querySelector('#material-swatches');
    assert.deepEqual(
      reloadedSwatches.querySelectorAll('.material-swatch-btn').map((b) => b.style.backgroundColor),
      expectedWoodSwatches
    );
    assert.equal(
      reloadedSwatches.children[reloadedSwatches.children.length - 1].id,
      'btn-add-material-color'
    );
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
    assert.equal(
      h.paletteStore.referenceImage,
      null,
      'Loading legacy project must NOT repurpose saved per-material images as global Style Reference'
    );

    // Loading a project NEVER auto-triggers generation
    assert.equal(scheduler.tick({ reason: 'interval' }).dispatched.length, 0);
    assert.equal(mockServer.captured.length, 0);

    // Subsequent edit + auto-preview on loaded legacy project sends 0 per-material refs & 0 global ref
    paintMaterialRect(h.layerStore, l1.id, h.paletteStore.getMaterial('mat_wood'), 8, 8, 12, 12);
    const afterEditTick = scheduler.tick({ reason: 'interval' });
    assert.equal(afterEditTick.dispatched.length, 1);
    await Promise.all(afterEditTick.promises);
    assert.equal(mockServer.captured.length, 1);
    assert.equal(mockServer.captured[0].reference_image, undefined);
    for (const mat of mockServer.captured[0].materials) {
      assert.equal('reference' in mat, false);
      assert.equal('reference_image' in mat, false);
    }

    // Re-saving after editing still preserves legacy saved per-material references intact!
    const resavedObj = JSON.parse(serializeProjectToJson(app, { savedAt: '2027-01-01T00:05:00.000Z' }));
    assert.deepEqual(resavedObj.palette.materialReferences, parsedSaved.palette.materialReferences);
    assert.equal(h.panel.element.querySelector('#material-ref-block'), null);

    // 4c. Corrupt per-material reference PNG is rejected atomically without mutating live state
    const corruptObj = JSON.parse(savedNoGlobalJson);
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

    // 4d. Legacy v1 .assetink.json lacking palette.materialReferences loads cleanly & preserves global ref
    const legacyV1Obj = JSON.parse(savedNoGlobalJson);
    delete legacyV1Obj.palette.materialReferences;
    legacyV1Obj.palette.referenceImage = {
      image_png_base64: GLOBAL_PNG,
      mode: 'style',
      weight: 0.65,
    };
    const legacyCheck = validateAndParseProject(JSON.stringify(legacyV1Obj));
    assert.equal(legacyCheck.ok, true);
    const legacyLoad = await loadProjectIntoApp(app, JSON.stringify(legacyV1Obj));
    assert.equal(legacyLoad.ok, true, `Legacy v1 load failed: ${legacyLoad.message || ''}`);
    assert.equal(legacyLoad.summary.materialReferenceCount, 0);
    assert.equal(h.paletteStore.getMaterialReference('mat_wood'), null);
    assert.equal(h.paletteStore.referenceImage.image_png_base64, GLOBAL_PNG);

    // 4e. ProjectLibraryStore preserves saved palette.materialReferences while stripping secrets
    const library = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter(),
    });
    const dirtyProject = JSON.parse(savedNoGlobalJson);
    dirtyProject.serverUrl = 'http://127.0.0.1:18000';
    dirtyProject.palette.materialReferences.byMaterialId.mat_lace.authToken = 'secret-token-xyz';
    dirtyProject.palette.materialReferences.byMaterialId.mat_lace.extraUnknown = 'strip-me';

    const created = await library.createProject({
      name: 'Legacy Material Ref Prop',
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
      }
    );
    const exportedJson = await library.exportProjectFileJson(created.id);
    const reParsed = JSON.parse(exportedJson.jsonText);
    assert.deepEqual(
      Object.keys(reParsed.palette.materialReferences.byMaterialId).sort(),
      ['mat_lace', 'mat_metal', 'mat_wood']
    );
    assert.deepEqual(
      reParsed.palette.materialReferences,
      canonicalProject.palette.materialReferences,
      'ProjectLibraryStore.exportProjectFileJson must preserve per-material references losslessly'
    );
    const imported = await library.importProjectFileJson(exportedJson.jsonText, {
      name: 'Re-imported Legacy Material Ref Prop',
    });
    const impLoaded = await library.getProject(imported.id);
    assert.deepEqual(
      JSON.parse(impLoaded.projectJson).palette.materialReferences,
      reParsed.palette.materialReferences
    );
  } finally {
    scheduler.destroy();
    conn.destroy();
    h.cleanup();
  }
});

test('5. Zero Japanese runtime strings in all Issue #154 / #156 modified web/ files', () => {
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
  const zeroJpEntireFile = [
    'web/src/canvas/paletteStore.js',
    'web/src/canvas/palettePanel.js',
    'web/src/editor/autoPreviewScheduler.js',
    'web/src/editor/streamPreviewController.js',
    'web/src/storage/projectFormat.js',
    'web/src/storage/projectStorage.js',
    'web/src/storage/projectLibraryStore.js',
    'web/styles.css',
  ];
  for (const rel of zeroJpEntireFile) {
    const content = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    assert.equal(
      jpRe.test(content),
      false,
      `${rel} must contain zero Japanese characters`
    );
  }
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
