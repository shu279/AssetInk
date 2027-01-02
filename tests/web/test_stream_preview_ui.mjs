/**
 * Automated Node.js verification suite for Issue #108 UI & Editor Runtime Wiring:
 * - GenerationSettingsStore previewMode state, events, capability detection,
 *   and untouched buildRequestSettings / toJSON contracts
 * - Strict mutual exclusion between AutoPreviewScheduler (A) and
 *   StreamPreviewController (B/C) across A <-> B <-> C switches (0 duplicate GPU calls)
 * - Server panel DOM <select id="editor-select-preview-mode">, tooltip attrs,
 *   bidirectional sync, and capability-gated StreamDiffusion fallback note
 * - Live stream telemetry display (edit->send, edit->display, pen-up->final, fps)
 *   inside #editor-autopreview-status and #editor-metrics-summary
 * - Clean stop() / resetForProjectSwitch() / destroy() teardown with 0 dangling timers
 * - Zero Japanese characters anywhere in web/
 *
 * Run with: node --test tests/web/test_stream_preview_ui.mjs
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
// 1. Minimal Spec-Compliant RGBA PNG Codec + Headless Canvas & DOM Harness
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes, start, len) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i += 1) {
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
  return ((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0;
}

function makeChunk(type, data) {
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
    raw[y * (stride + 1)] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const chunks = [
    PNG_SIG,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', zlib.deflateSync(raw, { level: 1 })),
    makeChunk('IEND', new Uint8Array(0)),
  ];
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let p = 0;
  for (const c of chunks) {
    out.set(c, p);
    p += c.length;
  }
  return out;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function decodePngToRgba(bytes) {
  let off = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idats = [];
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(
      bytes[off + 4],
      bytes[off + 5],
      bytes[off + 6],
      bytes[off + 7]
    );
    const data = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(data, 0);
      height = readU32BE(data, 4);
      colorType = data[9];
    } else if (type === 'IDAT') {
      idats.push(data);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const total = idats.reduce((s, c) => s + c.length, 0);
  const joined = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    joined.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(joined);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : 1;
  const stride = width * bpp;
  const raw = new Uint8Array(stride * height);
  for (let y = 0; y < height; y += 1) {
    const ft = inflated[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const prev = (y - 1) * stride;
    for (let x = 0; x < stride; x += 1) {
      const f = inflated[src + x];
      const l = x >= bpp ? raw[dst + x - bpp] : 0;
      const u = y > 0 ? raw[prev + x] : 0;
      const ul = y > 0 && x >= bpp ? raw[prev + x - bpp] : 0;
      raw[dst + x] =
        ft === 0 ? f :
        ft === 1 ? (f + l) & 0xff :
        ft === 2 ? (f + u) & 0xff :
        ft === 3 ? (f + ((l + u) >>> 1)) & 0xff :
        (f + paeth(l, u, ul)) & 0xff;
    }
  }
  const pixels = new Uint8ClampedArray(width * height * 4);
  if (colorType === 6) {
    pixels.set(raw);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 3) {
      pixels[i * 4] = raw[j];
      pixels[i * 4 + 1] = raw[j + 1];
      pixels[i * 4 + 2] = raw[j + 2];
      pixels[i * 4 + 3] = 255;
    }
  } else if (colorType === 0) {
    for (let i = 0; i < width * height; i += 1) {
      const g = raw[i];
      pixels[i * 4] = g;
      pixels[i * 4 + 1] = g;
      pixels[i * 4 + 2] = g;
      pixels[i * 4 + 3] = 255;
    }
  }
  return { width, height, pixels };
}

function parseColor(style) {
  const s = String(style || '#000000').trim();
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    const n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255, 255];
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    return [
      Math.round(Number(m[1])),
      Math.round(Number(m[2])),
      Math.round(Number(m[3])),
      m[4] !== undefined ? Math.round(Number(m[4]) * 255) : 255,
    ];
  }
  return [0, 0, 0, 255];
}

class SoftwareImageData {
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

class SoftwareContext2D {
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
  }

  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
    });
  }

  restore() {
    const s = this._stack.pop();
    if (s) Object.assign(this, s);
  }

  setTransform() {}
  resetTransform() {}
  translate() {}
  scale() {}
  setLineDash() {}
  clip() {}
  strokeRect() {}
  fillText() {}
  strokeText() {}
  measureText() { return { width: 0 }; }
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }
  beginPath() {}
  moveTo() {}
  lineTo() {}
  closePath() {}
  rect() {}
  arc() {}
  stroke() {}

  _blend(idx, sr, sg, sb, sa) {
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    if (op === 'copy') {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = sa;
      return;
    }
    if (op === 'destination-out') {
      const na = Math.round(dst[idx + 3] * (1 - sa / 255));
      if (na === 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (op === 'destination-in') {
      const na = Math.round(dst[idx + 3] * (sa / 255));
      if (na === 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (sa === 0) return;
    if (sa === 255) {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = 255;
      return;
    }
    const aS = sa / 255;
    const aD = dst[idx + 3] / 255;
    const outA = aS + aD * (1 - aS);
    if (outA <= 0) return;
    dst[idx] = Math.round((sr * aS + dst[idx] * aD * (1 - aS)) / outA);
    dst[idx + 1] = Math.round((sg * aS + dst[idx + 1] * aD * (1 - aS)) / outA);
    dst[idx + 2] = Math.round((sb * aS + dst[idx + 2] * aD * (1 - aS)) / outA);
    dst[idx + 3] = Math.round(outA * 255);
  }

  clearRect(x, y, w, h) {
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * this.canvas.width + px) * 4;
        this.canvas._pixels[idx] = 0;
        this.canvas._pixels[idx + 1] = 0;
        this.canvas._pixels[idx + 2] = 0;
        this.canvas._pixels[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const sa = Math.round(a * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        this._blend((py * this.canvas.width + px) * 4, r, g, b, sa);
      }
    }
  }

  drawImage(src, dx = 0, dy = 0, dw = null, dh = null) {
    if (!src || !src._pixels) return;
    const sw = src.width;
    const sh = src.height;
    const tw = dw !== null ? Math.max(1, Math.round(dw)) : sw;
    const th = dh !== null ? Math.max(1, Math.round(dh)) : sh;
    for (let py = 0; py < th; py += 1) {
      const ty = Math.floor(dy + py);
      if (ty < 0 || ty >= this.canvas.height) continue;
      const sy = Math.min(sh - 1, Math.floor((py * sh) / th));
      for (let px = 0; px < tw; px += 1) {
        const tx = Math.floor(dx + px);
        if (tx < 0 || tx >= this.canvas.width) continue;
        const sx = Math.min(sw - 1, Math.floor((px * sw) / tw));
        const sidx = (sy * sw + sx) * 4;
        const sa = Math.round(src._pixels[sidx + 3] * this.globalAlpha);
        this._blend(
          (ty * this.canvas.width + tx) * 4,
          src._pixels[sidx],
          src._pixels[sidx + 1],
          src._pixels[sidx + 2],
          sa
        );
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let py = 0; py < h; py += 1) {
      const sy = y + py;
      if (sy < 0 || sy >= this.canvas.height) continue;
      for (let px = 0; px < w; px += 1) {
        const sx = x + px;
        if (sx < 0 || sx >= this.canvas.width) continue;
        const sidx = (sy * this.canvas.width + sx) * 4;
        const didx = (py * w + px) * 4;
        out[didx] = this.canvas._pixels[sidx];
        out[didx + 1] = this.canvas._pixels[sidx + 1];
        out[didx + 2] = this.canvas._pixels[sidx + 2];
        out[didx + 3] = this.canvas._pixels[sidx + 3];
      }
    }
    return new SoftwareImageData(out, w, h);
  }

  putImageData(imgData, dx = 0, dy = 0) {
    if (!imgData || !imgData.data) return;
    const w = imgData.width;
    const h = imgData.height;
    for (let py = 0; py < h; py += 1) {
      const ty = dy + py;
      if (ty < 0 || ty >= this.canvas.height) continue;
      for (let px = 0; px < w; px += 1) {
        const tx = dx + px;
        if (tx < 0 || tx >= this.canvas.width) continue;
        const sidx = (py * w + px) * 4;
        const didx = (ty * this.canvas.width + tx) * 4;
        this.canvas._pixels[didx] = imgData.data[sidx];
        this.canvas._pixels[didx + 1] = imgData.data[sidx + 1];
        this.canvas._pixels[didx + 2] = imgData.data[sidx + 2];
        this.canvas._pixels[didx + 3] = imgData.data[sidx + 3];
      }
    }
  }
}

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }

  _syncFromClassName(str) {
    this._set.clear();
    for (const part of String(str || '').trim().split(/\s+/)) {
      if (part) this._set.add(part);
    }
  }

  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._el._className = Array.from(this._set).join(' ');
  }

  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._el._className = Array.from(this._set).join(' ');
  }

  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) {
        this._set.delete(name);
      } else {
        this._set.add(name);
      }
    } else if (force) {
      this._set.add(name);
    } else {
      this._set.delete(name);
    }
    this._el._className = Array.from(this._set).join(' ');
    return this._set.has(name);
  }

  contains(name) {
    return this._set.has(name);
  }
}

class MockElement {
  constructor(tag, doc) {
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this.parentNode = null;
    this.children = [];
    this._attrs = new Map();
    this._listeners = new Map();
    this._className = '';
    this.classList = new MockClassList(this);
    this._id = '';
    this._textContent = '';
    this._value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.open = false;
    this.style = {};
    this.dataset = {};
  }

  get id() { return this._id; }
  set id(v) {
    this._id = String(v || '');
    if (this._id && this.ownerDocument) {
      this.ownerDocument._byId.set(this._id, this);
    }
  }

  get className() { return this._className; }
  set className(v) {
    this._className = String(v || '');
    this.classList._syncFromClassName(this._className);
  }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }

  get innerHTML() { return this.textContent; }
  set innerHTML(v) {
    this._textContent = '';
    this.children = [];
    if (v) this._textContent = String(v);
  }

  get value() {
    if (this.tagName === 'SELECT' && !this._value && this.children.length > 0) {
      return this.children[0].getAttribute('value') || this.children[0].textContent;
    }
    return this._value;
  }
  set value(v) {
    this._value = String(v ?? '');
  }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  setAttribute(name, val) {
    const k = String(name);
    const s = String(val);
    this._attrs.set(k, s);
    if (k === 'id') this.id = s;
    else if (k === 'class') this.className = s;
    else if (k === 'value') this._value = s;
    else if (k === 'disabled') this.disabled = true;
    else if (k === 'checked') this.checked = true;
    else if (k.startsWith('data-')) {
      const prop = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[prop] = s;
    }
  }

  getAttribute(name) {
    const k = String(name);
    if (this._attrs.has(k)) return this._attrs.get(k);
    if (k === 'id') return this._id || null;
    if (k === 'class') return this._className || null;
    return null;
  }

  removeAttribute(name) {
    const k = String(name);
    this._attrs.delete(k);
    if (k === 'disabled') this.disabled = false;
    else if (k === 'checked') this.checked = false;
    else if (k.startsWith('data-')) {
      const prop = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      delete this.dataset[prop];
    }
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
    return child;
  }

  prepend(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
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

  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }

  dispatchEvent(ev) {
    const event = {
      target: this,
      currentTarget: this,
      bubbles: false,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() {},
      ...ev,
    };
    let cur = this;
    while (cur) {
      event.currentTarget = cur;
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of Array.from(set)) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', bubbles: true });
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
    const attrMatch = sel.match(/^\[([A-Za-z0-9_-]+)\]$/);
    const tagMatch = sel.match(/^[a-zA-Z]+$/);
    const walk = (node) => {
      if (attrMatch && node._attrs.has(attrMatch[1])) out.push(node);
      else if (tagMatch && node.tagName === sel.toUpperCase()) out.push(node);
      for (const c of node.children) walk(c);
    };
    walk(this);
    return out;
  }

  get clientWidth() { return 320; }
  get clientHeight() { return 240; }
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 320, bottom: 240, width: 320, height: 240 };
  }
}

class SoftwareCanvas extends MockElement {
  constructor(doc, width = 300, height = 150) {
    super('canvas', doc);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
  }

  get width() { return this._width; }
  set width(v) {
    this._width = Math.max(1, Math.trunc(Number(v) || 1));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() { return this._height; }
  set height(v) {
    this._height = Math.max(1, Math.trunc(Number(v) || 1));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  getContext() { return this._ctx; }

  toDataURL() {
    const bytes = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(bytes).toString('base64')}`;
  }
}

class MockImage {
  constructor() {
    this._src = '';
    this.width = 0;
    this.height = 0;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this._pixels = null;
    this.onload = null;
    this.onerror = null;
  }

  get src() { return this._src; }
  set src(val) {
    this._src = String(val || '');
    queueMicrotask(() => {
      try {
        const b64 = this._src.replace(/^data:image\/png;base64,/, '');
        const decoded = decodePngToRgba(new Uint8Array(Buffer.from(b64, 'base64')));
        this.width = decoded.width;
        this.height = decoded.height;
        this.naturalWidth = decoded.width;
        this.naturalHeight = decoded.height;
        this._pixels = decoded.pixels;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    });
  }
}

class MockDocument {
  constructor() {
    this._byId = new Map();
    this.body = new MockElement('body', this);
    this.documentElement = this.body;
    this.location = { search: '' };
  }

  _indexTree(node) {
    if (node.id) this._byId.set(node.id, node);
    for (const c of node.children) this._indexTree(c);
  }

  createElement(tag) {
    return String(tag).toLowerCase() === 'canvas'
      ? new SoftwareCanvas(this)
      : new MockElement(tag, this);
  }

  createElementNS(_ns, tag) {
    return new MockElement(tag, this);
  }

  getElementById(id) {
    return this._byId.get(id) || null;
  }

  querySelectorAll(sel) {
    return this.body.querySelectorAll(sel);
  }

  addEventListener() {}
  removeEventListener() {}
}

// Install headless globals
const mockDoc = new MockDocument();
globalThis.document = mockDoc;
globalThis.window = {
  devicePixelRatio: 1,
  addEventListener() {},
  removeEventListener() {},
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now()), 0),
  cancelAnimationFrame: (id) => clearTimeout(id),
  localStorage: (() => {
    const map = new Map();
    return {
      getItem: (k) => (map.has(k) ? map.get(k) : null),
      setItem: (k, v) => map.set(k, String(v)),
      removeItem: (k) => map.delete(k),
    };
  })(),
};
globalThis.requestAnimationFrame = globalThis.window.requestAnimationFrame;
globalThis.cancelAnimationFrame = globalThis.window.cancelAnimationFrame;
globalThis.ImageData = SoftwareImageData;
globalThis.Image = MockImage;

const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { stripPngDataUrlPrefix } = await import('../../web/src/canvas/layerStore.js');
const {
  GenerationSettingsStore,
  VALID_PREVIEW_MODES,
  DEFAULT_PREVIEW_MODE,
} = await import('../../web/src/editor/generationSettingsStore.js');
const {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
  initEditorConnection,
} = await import('../../web/src/editor/index.js');

// =============================================================================
// 2. Shared Test Helpers
// =============================================================================

function createMemoryStorage() {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: (k) => m.delete(k),
  };
}

function makeSolidPngBase64(width, height, fillStyle) {
  const cv = mockDoc.createElement('canvas');
  cv.width = width;
  cv.height = height;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = fillStyle;
  ctx.fillRect(0, 0, width, height);
  return stripPngDataUrlPrefix(cv.toDataURL('image/png'));
}

function makeJsonResponse(status, obj) {
  const text = JSON.stringify(obj);
  return {
    status,
    ok: status >= 200 && status < 300,
    async text() { return text; },
    async json() { return JSON.parse(text); },
  };
}

function makeHealth() {
  return {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'gpu',
    server_name: 'test-gpu',
    model_loaded: true,
    active_jobs: 0,
    queued_jobs: 0,
    gpu: { available: true, device_name: 'A100-SXM4-40GB', vram_total_mb: 40960, vram_used_mb: 12000 },
    uptime_ms: 500,
    error: null,
  };
}

function makeCapabilities({
  streamDiffusionFeature = false,
  streamPreviewCap = null,
  streamDiffusionCap = null,
  modeStreamPreviewCap = null,
} = {}) {
  const caps = {
    api_version: '0.1.0',
    server_kind: 'gpu',
    resolution: {
      min_width: 64,
      min_height: 64,
      max_width: 2048,
      max_height: 2048,
      recommended_multiple: 8,
    },
    modes: {
      preview: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 6, strength: 0.55, guidance_scale: 1.5, seed: 42 },
        limits: {
          steps: { min: 1, max: 20 },
          strength: { min: 0.05, max: 1.0 },
          guidance_scale: { min: 0.0, max: 15.0 },
        },
      },
      finish: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 25, strength: 0.55, guidance_scale: 7.0, seed: 42 },
        limits: {
          steps: { min: 1, max: 60 },
          strength: { min: 0.05, max: 1.0 },
          guidance_scale: { min: 0.0, max: 20.0 },
        },
      },
    },
    reference_image: {
      supported: true,
      modes: ['style'],
      weight_min: 0.0,
      weight_max: 1.0,
      default_weight: 0.6,
    },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features: {
      cancellation: true,
      stage_timings: true,
      stream_diffusion: streamDiffusionFeature,
    },
  };
  if (streamPreviewCap !== null) {
    caps.stream_preview = streamPreviewCap;
  }
  if (streamDiffusionCap !== null) {
    caps.stream_diffusion = streamDiffusionCap;
  }
  if (modeStreamPreviewCap !== null) {
    caps.modes.stream_preview = modeStreamPreviewCap;
  }
  return caps;
}

function createFakeTimers() {
  let nextId = 1;
  const intervals = new Map();
  const timeouts = new Map();
  return {
    intervals,
    timeouts,
    scheduleInterval(fn, ms) {
      const id = nextId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearIntervalFn(id) {
      intervals.delete(id);
    },
    scheduleTimeout(fn, ms) {
      const id = nextId++;
      timeouts.set(id, { fn, ms });
      return id;
    },
    clearTimeoutFn(id) {
      timeouts.delete(id);
    },
    fireAllIntervals() {
      for (const entry of Array.from(intervals.values())) {
        entry.fn();
      }
    },
    fireAllTimeouts() {
      const pending = Array.from(timeouts.entries());
      timeouts.clear();
      for (const [, entry] of pending) {
        entry.fn();
      }
    },
  };
}

function createMockFetch({
  capabilitiesProvider = () => makeCapabilities(),
  healthProvider = () => makeHealth(),
  onGenerate = null,
  pngBase64 = makeSolidPngBase64(64, 64, '#38a169'),
  clock = null,
  responseLatencyMs = 80,
} = {}) {
  const requests = [];
  const cancelCalls = [];

  const fetchImpl = async (url, init = {}) => {
    const u = String(url);
    if (u.endsWith('/health')) {
      return makeJsonResponse(200, healthProvider());
    }
    if (u.endsWith('/capabilities')) {
      return makeJsonResponse(200, capabilitiesProvider());
    }
    if (u.includes('/jobs/') && u.endsWith('/cancel')) {
      cancelCalls.push(u);
      return makeJsonResponse(200, {
        ok: true,
        request_id: u.split('/jobs/')[1].replace('/cancel', ''),
        previous_state: 'running',
      });
    }
    if (u.endsWith('/generate')) {
      const body = init.body ? JSON.parse(init.body) : {};
      requests.push(body);
      if (typeof onGenerate === 'function') {
        return await onGenerate(body, init);
      }
      if (clock) {
        clock.advance(responseLatencyMs);
      }
      return makeJsonResponse(200, {
        request_id: body.request_id,
        layer_id: body.layer_id,
        edit_revision: body.edit_revision,
        mode: body.mode || 'preview',
        width: 64,
        height: 64,
        image_png_base64: pngBase64,
        timings: {
          queue_ms: 1.0,
          preprocess_ms: 3.0,
          gpu_ms: responseLatencyMs - 6,
          encode_ms: 2.0,
          total_ms: responseLatencyMs,
        },
      });
    }
    return makeJsonResponse(404, { error: { code: 'NOT_FOUND', message: 'Not found' } });
  };

  return { fetchImpl, requests, cancelCalls };
}

function createFakeClock(startMs = 1000) {
  let now = startMs;
  return {
    nowMs: () => now,
    advance(deltaMs) {
      now += deltaMs;
      return now;
    },
    set(val) {
      now = val;
      return now;
    },
  };
}

function createAppHarness({
  width = 64,
  height = 64,
  fetchImpl = null,
  autoStartAutoPreview = true,
  generationSettings = undefined,
  timers = createFakeTimers(),
  clock = createFakeClock(),
  streamPreviewOptions = undefined,
} = {}) {
  const doc = new MockDocument();
  const vpEl = doc.createElement('div');
  const displayCanvas = doc.createElement('canvas');
  vpEl.appendChild(displayCanvas);

  const topbarSlot = doc.createElement('div');
  const toolRailSlot = doc.createElement('div');
  const generationSlot = doc.createElement('div');
  doc.body.appendChild(vpEl);
  doc.body.appendChild(topbarSlot);
  doc.body.appendChild(toolRailSlot);
  doc.body.appendChild(generationSlot);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    slots: {
      topbar: topbarSlot,
      toolRail: toolRailSlot,
      generation: generationSlot,
    },
    registerPanel(slotName, el) {
      const target = this.slots[slotName];
      if (!target) return () => {};
      target.appendChild(el);
      return () => {
        if (el.parentNode === target) target.removeChild(el);
      };
    },
  };

  const decodePng = async (b64) => {
    clock.advance(15);
    const decoded = decodePngToRgba(new Uint8Array(Buffer.from(b64, 'base64')));
    return {
      width: decoded.width,
      height: decoded.height,
      naturalWidth: decoded.width,
      naturalHeight: decoded.height,
      _pixels: decoded.pixels,
    };
  };

  const editor = initEditorConnection(app, {
    root: doc,
    fetchImpl,
    storage: createMemoryStorage(),
    autoStartAutoPreview,
    generationSettings,
    nowMs: clock.nowMs,
    scheduleInterval: timers.scheduleInterval,
    clearIntervalFn: timers.clearIntervalFn,
    scheduleTimeout: timers.scheduleTimeout,
    clearTimeoutFn: timers.clearTimeoutFn,
    decodePng,
    streamPreviewOptions,
  });

  function drawStrokeOnActiveLayer(color = '#2b6cb0', x = 8, y = 8) {
    const layer = engine.layerStore.getActiveLayer();
    layer.drawingCtx.fillStyle = color;
    layer.drawingCtx.fillRect(x, y, 10, 10);
    return engine.layerStore.incrementEditRevision(layer.id);
  }

  return {
    doc,
    app,
    engine,
    editor,
    timers,
    clock,
    drawStrokeOnActiveLayer,
    cleanup() {
      editor.destroy();
      engine.destroy();
    },
  };
}

// =============================================================================
// 3. Test Cases
// =============================================================================

test('1. GenerationSettingsStore: previewMode state, events, capability detection, and untouched buildRequestSettings/toJSON', () => {
  assert.deepEqual(VALID_PREVIEW_MODES, ['poll_5s', 'low_latency_sdxl', 'stream_diffusion']);
  assert.equal(Object.isFrozen(VALID_PREVIEW_MODES), true);
  assert.equal(DEFAULT_PREVIEW_MODE, 'poll_5s');

  const store = new GenerationSettingsStore();
  const events = [];
  store.subscribe((state, ev) => events.push({ state, ev }));

  // Default state
  assert.equal(store.getPreviewMode(), 'poll_5s');
  assert.equal(store.previewMode, 'poll_5s');
  assert.equal(store.supportsStreamDiffusion(), false);
  assert.equal(store.getState().previewMode, 'poll_5s');
  assert.equal(store.getState().supportsStreamDiffusion, false);
  assert.equal(store.buildRequestSettings('preview'), undefined);
  assert.equal(store.buildRequestSettings('finish'), undefined);

  // Switch to Mode B (low_latency_sdxl)
  const v0 = store.version;
  assert.equal(store.setPreviewMode('low_latency_sdxl'), 'low_latency_sdxl');
  assert.equal(store.version, v0 + 1);
  assert.equal(events.length, 1);
  assert.equal(events[0].ev.type, 'preview_mode:change');
  assert.equal(events[0].ev.previewModeChanged, true);
  assert.equal(events[0].ev.strengthChanged, false);
  assert.equal(events[0].ev.interiorAlphaChanged, false);
  assert.equal(events[0].ev.previewMode, 'low_latency_sdxl');
  assert.equal(events[0].state.previewMode, 'low_latency_sdxl');

  // Switch to Mode C (stream_diffusion)
  assert.equal(store.setPreviewMode('stream_diffusion'), 'stream_diffusion');
  assert.equal(events.length, 2);
  assert.equal(events[1].ev.previewModeChanged, true);
  assert.equal(events[1].state.previewMode, 'stream_diffusion');

  // Redundant & invalid inputs do not mutate or emit
  assert.equal(store.setPreviewMode('stream_diffusion'), 'stream_diffusion');
  assert.equal(store.setPreviewMode('not_a_mode'), 'stream_diffusion');
  assert.equal(store.setPreviewMode(42), 'stream_diffusion');
  assert.equal(events.length, 2);

  // buildRequestSettings MUST NEVER leak previewMode into POST /generate settings
  assert.equal(store.buildRequestSettings('preview'), undefined);
  assert.equal(store.buildRequestSettings('finish'), undefined);
  assert.deepEqual(store.buildRequestSettings('preview', { seed: 7 }), { seed: 7 });
  store.setStrength(0.45);
  assert.deepEqual(store.buildRequestSettings('preview'), { strength: 0.45 });
  assert.equal(events[2].ev.previewModeChanged, false);
  store.reset();

  // toJSON stays strictly byte-compatible and fromJSON preserves previewMode
  assert.deepEqual(store.toJSON(), { generation_strength: null });
  store.fromJSON({ generation_strength: 0.65 });
  assert.equal(store.getPreviewMode(), 'stream_diffusion');
  assert.equal(events[events.length - 1].ev.previewModeChanged, false);

  // Silent update & resetPreviewMode
  assert.equal(store.setPreviewMode('low_latency_sdxl', { silent: true }), 'low_latency_sdxl');
  const countBeforeReset = events.length;
  assert.equal(store.resetPreviewMode(), 'poll_5s');
  assert.equal(events.length, countBeforeReset + 1);
  assert.equal(events[events.length - 1].ev.type, 'preview_mode:reset');
  assert.equal(events[events.length - 1].ev.previewModeChanged, true);
  assert.equal(events[events.length - 1].state.previewMode, 'poll_5s');
  // Redundant reset is a no-op
  assert.equal(store.resetPreviewMode(), 'poll_5s');
  assert.equal(events.length, countBeforeReset + 1);
  // Empty string / null also resets to poll_5s
  store.setPreviewMode('stream_diffusion', { silent: true });
  assert.equal(store.setPreviewMode(''), 'poll_5s');
  store.setPreviewMode('low_latency_sdxl', { silent: true });
  assert.equal(store.setPreviewMode(null), 'poll_5s');

  // Capability detection for StreamDiffusion
  store.syncCapabilities(makeCapabilities({ streamDiffusionFeature: false }));
  assert.equal(store.supportsStreamDiffusion(), false);
  assert.equal(store.getState().supportsStreamDiffusion, false);

  const beforeCapSync = events.length;
  store.syncCapabilities(makeCapabilities({ streamDiffusionFeature: true }));
  assert.equal(store.supportsStreamDiffusion(), true);
  assert.equal(store.getState().supportsStreamDiffusion, true);
  assert.equal(events.length, beforeCapSync + 1);
  assert.equal(events[events.length - 1].ev.capabilitiesChanged, true);
  assert.equal(events[events.length - 1].ev.previewModeChanged, false);

  store.syncCapabilities(makeCapabilities({ streamDiffusionFeature: false }));
  assert.equal(store.supportsStreamDiffusion(), false);

  // Also supported via capabilities.stream_preview.supported === true
  store.syncCapabilities(
    makeCapabilities({ streamDiffusionFeature: false, streamPreviewCap: { supported: true } })
  );
  assert.equal(store.supportsStreamDiffusion(), true);
  assert.equal(store.getState().supportsStreamDiffusion, true);

  // Also supported via capabilities.stream_diffusion.supported === true
  store.syncCapabilities(
    makeCapabilities({ streamDiffusionFeature: false, streamDiffusionCap: { supported: true } })
  );
  assert.equal(store.supportsStreamDiffusion(), true);

  // Also supported via capabilities.modes.stream_preview.supported === true
  store.syncCapabilities(
    makeCapabilities({ streamDiffusionFeature: false, modeStreamPreviewCap: { supported: true } })
  );
  assert.equal(store.supportsStreamDiffusion(), true);

  // Offline / null resets capability support back to false
  store.syncCapabilities(null);
  assert.equal(store.supportsStreamDiffusion(), false);

  store.destroy();
});

test('2. Runtime mutual exclusion across A <-> B <-> C switches (0 duplicate GPU dispatches)', async () => {
  const clock = createFakeClock(1000);
  const timers = createFakeTimers();
  let caps = makeCapabilities({ streamDiffusionFeature: true });
  const mockNet = createMockFetch({
    capabilitiesProvider: () => caps,
    clock,
    responseLatencyMs: 90,
  });

  const harness = createAppHarness({
    fetchImpl: mockNet.fetchImpl,
    autoStartAutoPreview: true,
    timers,
    clock,
  });

  try {
    const { app, editor, drawStrokeOnActiveLayer } = harness;
    const { manager, generationSettings, autoPreview, streamPreview } = editor;

    // Runtime exposure & default Mode A ('poll_5s') preservation
    assert.ok(app.streamPreview instanceof StreamPreviewController);
    assert.equal(app.streamPreview, streamPreview);
    assert.equal(generationSettings.getPreviewMode(), 'poll_5s');
    assert.equal(autoPreview.isRunning(), true);
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.POLL_5S);
    assert.equal(timers.intervals.size, 1, 'Only AutoPreviewScheduler 5s interval is active in Mode A');

    const connRes = await manager.connect();
    assert.equal(connRes.ok, true);

    // --- Mode A: draw stroke -> 0 immediate dispatches -> 5s tick dispatches EXACTLY 1 ---
    const rev1 = drawStrokeOnActiveLayer('#2b6cb0', 4, 4);
    assert.equal(rev1, 1);
    assert.equal(mockNet.requests.length, 0, 'Mode A waits for 5s interval; streamPreview does NOT fire');

    timers.fireAllIntervals();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(mockNet.requests.length, 1, 'Mode A 5s tick dispatches exactly 1 request');
    assert.ok(mockNet.requests[0].request_id.startsWith('prev-'), 'Request came from AutoPreviewScheduler');
    assert.equal(autoPreview.getState().counters.applied, 1);
    assert.equal(streamPreview.getState().counters.dispatched, 0);

    // --- Switch A -> B (low_latency_sdxl) ---
    generationSettings.setPreviewMode('low_latency_sdxl');
    assert.equal(autoPreview.isRunning(), false, 'AutoPreviewScheduler stopped in Mode B');
    assert.equal(streamPreview.isRunning(), true, 'StreamPreviewController running in Mode B');
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    assert.equal(timers.intervals.size, 0, 'Zero 5s poll intervals remain active in Mode B');

    // Draw stroke in Mode B -> immediate single dispatch from streamPreview, 0 from autoPreview
    clock.advance(50);
    const rev2 = drawStrokeOnActiveLayer('#c53030', 14, 14);
    assert.equal(rev2, 2);
    await streamPreview.waitForIdle();
    assert.equal(mockNet.requests.length, 2, 'Mode B dispatches immediately without duplicate');
    assert.ok(mockNet.requests[1].request_id.startsWith('strm-b-final-'));
    assert.equal(autoPreview.getState().counters.dispatched, 1, 'AutoPreview did not dispatch in Mode B');
    assert.equal(streamPreview.getState().counters.applied, 1);

    // Pause + edit + Resume while in Mode B -> ONLY streamPreview dispatches (0 duplicate from autoPreview!)
    manager.setAutoPreviewPaused(true);
    clock.advance(40);
    const rev3 = drawStrokeOnActiveLayer('#805ad5', 24, 24);
    assert.equal(rev3, 3);
    assert.equal(mockNet.requests.length, 2, 'Paused Mode B dispatches nothing');

    manager.setAutoPreviewPaused(false);
    await streamPreview.waitForIdle();
    assert.equal(
      mockNet.requests.length,
      3,
      'Resuming in Mode B dispatches exactly 1 request from streamPreview and 0 from autoPreview'
    );
    assert.ok(mockNet.requests[2].request_id.startsWith('strm-b-final-'));
    assert.equal(autoPreview.getState().counters.dispatched, 1);

    // --- Switch B -> C (stream_diffusion) ---
    generationSettings.setPreviewMode('stream_diffusion');
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), true);
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    assert.equal(timers.intervals.size, 0);

    // Simulate during-stroke stream + pen-up final in Mode C
    const layer = app.layerStore.getActiveLayer();
    streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: 's-c1', tool: 'brush' });
    clock.advance(20);
    const rev4 = drawStrokeOnActiveLayer('#d69e2e', 32, 32);
    assert.equal(rev4, 4);
    await streamPreview.waitForIdle();
    assert.equal(mockNet.requests.length, 4);
    assert.equal(mockNet.requests[3].phase, STREAM_PHASES.STROKE_STREAM);
    assert.equal(mockNet.requests[3].stream_mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);

    clock.advance(25);
    const rev5 = drawStrokeOnActiveLayer('#d69e2e', 38, 38);
    assert.equal(rev5, 5);
    streamPreview.notifyStrokeEnd({ layerId: layer.id, editRevision: rev5, tool: 'brush' });
    await streamPreview.waitForIdle();
    assert.equal(
      mockNet.requests[mockNet.requests.length - 1].phase,
      STREAM_PHASES.PEN_UP_FINAL,
      'Mode C pen-up dispatches high-detail pen_up_final'
    );
    assert.equal(autoPreview.getState().counters.dispatched, 1, 'Zero AutoPreview dispatches in Mode C');

    // --- Switch C -> A (poll_5s) ---
    const streamDispatchedBeforeReturnToA = streamPreview.getState().counters.dispatched;
    const reqCountBeforeReturnToA = mockNet.requests.length;

    generationSettings.setPreviewMode('poll_5s');
    assert.equal(streamPreview.isRunning(), false, 'StreamPreviewController stopped back in Mode A');
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.POLL_5S);
    assert.equal(autoPreview.isRunning(), true, 'AutoPreviewScheduler resumed in Mode A');
    assert.equal(timers.intervals.size, 1, 'Exactly one 5s interval active again in Mode A');

    // Draw stroke back in Mode A -> 0 immediate dispatches -> 5s tick dispatches EXACTLY 1
    clock.advance(30);
    const rev6 = drawStrokeOnActiveLayer('#319795', 44, 44);
    assert.equal(rev6, 6);
    assert.equal(
      mockNet.requests.length,
      reqCountBeforeReturnToA,
      'Back in Mode A, drawing does not trigger streamPreview'
    );
    assert.equal(streamPreview.getState().counters.dispatched, streamDispatchedBeforeReturnToA);

    timers.fireAllIntervals();
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(mockNet.requests.length, reqCountBeforeReturnToA + 1);
    assert.ok(
      mockNet.requests[mockNet.requests.length - 1].request_id.startsWith('prev-'),
      'Back in Mode A, 5s tick dispatches exclusively via AutoPreviewScheduler'
    );
    assert.equal(streamPreview.getState().counters.dispatched, streamDispatchedBeforeReturnToA);
  } finally {
    harness.cleanup();
  }
});

test('Rasterizing a completed preview does not dispatch another generation in any preview mode', async () => {
  const mockNet = createMockFetch({ capabilitiesProvider: () => makeCapabilities({ streamDiffusionFeature: true }) });
  const harness = createAppHarness({ fetchImpl: mockNet.fetchImpl });
  try {
    const { engine, editor, drawStrokeOnActiveLayer } = harness;
    const { manager, generationSettings, autoPreview, streamPreview } = editor;
    assert.ok((await manager.connect()).ok);
    for (const mode of VALID_PREVIEW_MODES) {
      generationSettings.setPreviewMode(mode);
      const before = mockNet.requests.length;
      drawStrokeOnActiveLayer();
      if (mode === 'poll_5s') await Promise.all(autoPreview.tick().promises);
      else await streamPreview.waitForIdle();

      const layer = engine.getVisibleActivePreviewLayer();
      assert.ok(layer?.previewMeta.settingsFingerprint, mode);
      assert.equal(mockNet.requests.length, before + 1, mode);
      assert.ok(engine.commitLayerGeneration(layer.id, layer.previewCanvas).ok);
      assert.equal(engine.getVisibleActivePreviewLayer(), null);
      assert.equal(autoPreview.tick().dispatched.length, 0, mode);
      assert.equal(streamPreview.tick().dispatched.length, 0, mode);
      assert.equal(mockNet.requests.length, before + 1, mode);
    }
  } finally {
    harness.cleanup();
  }
});

test('3. Server panel DOM <select id="editor-select-preview-mode">, tooltips, sync, and fallback note visibility', async () => {
  let caps = makeCapabilities({ streamDiffusionFeature: false });
  const mockNet = createMockFetch({
    capabilitiesProvider: () => caps,
  });

  const harness = createAppHarness({
    fetchImpl: mockNet.fetchImpl,
    autoStartAutoPreview: true,
  });

  try {
    const { doc, editor } = harness;
    const { manager, generationSettings, autoPreview, streamPreview } = editor;

    const autoPreviewBox = doc.getElementById('editor-autopreview-box');
    assert.ok(autoPreviewBox, '#editor-autopreview-box exists');

    const selectEl = autoPreviewBox.querySelector('#editor-select-preview-mode');
    assert.ok(selectEl, '#editor-select-preview-mode is mounted inside #editor-autopreview-box');
    assert.equal(selectEl.value, 'poll_5s');

    // Verify exact 3 English options
    const opts = selectEl.options.map((o) => ({
      value: o.getAttribute('value'),
      text: o.textContent,
    }));
    assert.deepEqual(opts, [
      { value: 'poll_5s', text: '5s Interval (A)' },
      { value: 'low_latency_sdxl', text: 'Low-Latency SDXL (B)' },
      { value: 'stream_diffusion', text: 'StreamDiffusion Live (C)' },
    ]);

    // Verify tooltip attributes via setTooltipAttrs
    assert.equal(selectEl.getAttribute('data-tooltip-title'), 'Preview Mode');
    assert.ok(selectEl.getAttribute('data-tooltip-desc').length > 10);
    assert.equal(selectEl.getAttribute('data-tooltip-placement'), 'left');

    const fallbackNote = autoPreviewBox.querySelector('#editor-preview-mode-fallback-note');
    assert.ok(fallbackNote, 'Fallback note element exists');
    assert.equal(
      fallbackNote.textContent,
      'StreamDiffusion unavailable on server; using Low-Latency (B).'
    );
    assert.equal(fallbackNote.classList.contains('is-hidden'), true, 'Hidden initially while disconnected');

    // Select Mode C while DISCONNECTED -> fallback note stays hidden
    selectEl.value = 'stream_diffusion';
    selectEl.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(generationSettings.getPreviewMode(), 'stream_diffusion');
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), true);
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      true,
      'Fallback note stays hidden while offline/disconnected'
    );

    // Connect to server LACKING stream_diffusion while in Mode C -> fallback note SHOWN
    await manager.connect();
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      false,
      'Fallback note is visible when connected without stream_diffusion while Mode C is selected'
    );
    const capChips = doc.getElementById('editor-cap-chips');
    assert.ok(capChips.textContent.includes('StreamDiffusion: No'));

    // Switch to Mode B while connected without stream_diffusion -> fallback note HIDDEN
    selectEl.value = 'low_latency_sdxl';
    selectEl.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(generationSettings.getPreviewMode(), 'low_latency_sdxl');
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      true,
      'Fallback note hidden in Mode B'
    );

    // Switch to Mode A programmatically -> <select> syncs and fallback note stays HIDDEN
    generationSettings.setPreviewMode('poll_5s');
    assert.equal(selectEl.value, 'poll_5s');
    assert.equal(fallbackNote.classList.contains('is-hidden'), true);

    // Switch back to Mode C, then reconnect to server WITH features.stream_diffusion: true -> HIDDEN
    generationSettings.setPreviewMode('stream_diffusion');
    assert.equal(selectEl.value, 'stream_diffusion');
    assert.equal(fallbackNote.classList.contains('is-hidden'), false);

    caps = makeCapabilities({ streamDiffusionFeature: true });
    await manager.reconnect();
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      true,
      'Fallback note hidden when connected server supports features.stream_diffusion'
    );
    assert.ok(capChips.textContent.includes('StreamDiffusion: Yes'));

    // Also hidden when server advertises stream_preview.supported === true
    caps = makeCapabilities({
      streamDiffusionFeature: false,
      streamPreviewCap: { supported: true },
    });
    await manager.reconnect();
    assert.equal(fallbackNote.classList.contains('is-hidden'), true);

    // Revert to unsupported server -> visible again, then disconnect -> hidden again
    caps = makeCapabilities({ streamDiffusionFeature: false });
    await manager.reconnect();
    assert.equal(fallbackNote.classList.contains('is-hidden'), false);

    manager.disconnect();
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      true,
      'Fallback note hides again on disconnect'
    );
  } finally {
    harness.cleanup();
  }
});

test('4. Live stream telemetry display (edit->send, edit->display, pen-up->final, fps) and Mode B/C panel actions', async () => {
  const clock = createFakeClock(2000);
  const timers = createFakeTimers();
  let caps = makeCapabilities({ streamDiffusionFeature: false });
  const mockNet = createMockFetch({
    capabilitiesProvider: () => caps,
    clock,
    responseLatencyMs: 110,
  });

  const harness = createAppHarness({
    fetchImpl: mockNet.fetchImpl,
    autoStartAutoPreview: true,
    timers,
    clock,
  });

  try {
    const { doc, editor, drawStrokeOnActiveLayer } = harness;
    const { manager, generationSettings, autoPreview, streamPreview } = editor;

    const statusEl = doc.getElementById('editor-autopreview-status');
    const summaryEl = doc.getElementById('editor-metrics-summary');
    const logEl = doc.getElementById('editor-metrics-log');
    const tickBtn = doc.getElementById('editor-btn-autopreview-tick');
    const resetBtn = doc.getElementById('editor-btn-metrics-reset');

    // Mode A baseline status text preserved
    assert.ok(statusEl.textContent.startsWith('Auto-preview:'));
    assert.ok(summaryEl.textContent.includes('Send→Display median:'));

    await manager.connect();

    // Switch to Mode B (low_latency_sdxl)
    generationSettings.setPreviewMode('low_latency_sdxl');
    assert.ok(statusEl.textContent.includes('Low-Latency (B)'));
    assert.ok(statusEl.textContent.includes('Live'));
    assert.ok(statusEl.textContent.includes('fps'));
    assert.ok(statusEl.textContent.includes('edit->send'));
    assert.ok(statusEl.textContent.includes('edit->display'));
    assert.ok(statusEl.textContent.includes('pen-up->final'));

    // Execute two strokes in Mode B so telemetry has real non-empty series
    clock.advance(40);
    drawStrokeOnActiveLayer('#2b6cb0', 6, 6);
    await streamPreview.waitForIdle();

    clock.advance(60);
    drawStrokeOnActiveLayer('#e53e3e', 20, 20);
    await streamPreview.waitForIdle();

    // Verify live telemetry numbers appear in #editor-autopreview-status & #editor-metrics-summary
    assert.ok(
      /edit->send \d+\.\d+ms/.test(statusEl.textContent),
      `Expected numeric edit->send in status: ${statusEl.textContent}`
    );
    assert.ok(
      /edit->display \d+\.\d+ms/.test(statusEl.textContent),
      `Expected numeric edit->display in status: ${statusEl.textContent}`
    );
    assert.ok(
      /pen-up->final \d+\.\d+ms/.test(statusEl.textContent),
      `Expected numeric pen-up->final in status: ${statusEl.textContent}`
    );
    assert.ok(
      /fps \d+\.\d+/.test(statusEl.textContent),
      `Expected numeric fps in status: ${statusEl.textContent}`
    );

    assert.ok(summaryEl.textContent.includes('Mode low_latency_sdxl'));
    assert.ok(summaryEl.textContent.includes('Applied 2'));
    assert.ok(summaryEl.textContent.includes('fps:'));
    assert.ok(summaryEl.textContent.includes('edit->send:'));
    assert.ok(summaryEl.textContent.includes('edit->display:'));
    assert.ok(summaryEl.textContent.includes('pen-up->final:'));
    assert.ok(logEl.textContent.includes('pen_up_final'));
    assert.ok(logEl.textContent.includes('e2s='));
    assert.ok(logEl.textContent.includes('e2d='));
    assert.ok(logEl.textContent.includes('p2f='));

    // Switch to Mode C without server StreamDiffusion capability -> status shows C->B fallback
    generationSettings.setPreviewMode('stream_diffusion');
    assert.ok(
      statusEl.textContent.includes('StreamDiffusion (C->B)'),
      `Expected C->B label in status: ${statusEl.textContent}`
    );

    // Enable StreamDiffusion on server -> status shows StreamDiffusion (C)
    caps = makeCapabilities({ streamDiffusionFeature: true });
    await manager.reconnect();
    assert.ok(
      statusEl.textContent.includes('StreamDiffusion (C)'),
      `Expected Mode C label in status: ${statusEl.textContent}`
    );

    // Reset button resets streamPreview metrics in Mode C
    resetBtn.click();
    assert.equal(streamPreview.getState().counters.applied, 0);
    assert.equal(logEl.textContent, '(No timing records yet)');

    // Manual "Update Modified Layers Now" routes to streamPreview (not autoPreview) in Mode C
    manager.setAutoPreviewPaused(true);
    drawStrokeOnActiveLayer('#38a169', 30, 30);
    assert.equal(tickBtn.disabled, true, 'Tick button disabled while paused');
    manager.setAutoPreviewPaused(false);
    await streamPreview.waitForIdle();
    assert.equal(tickBtn.disabled, false);

    // Stop streamPreview while keeping mode C, edit, then click tickBtn -> routes to streamPreview.tick()
    streamPreview.stop();
    const reqBeforeManualTick = mockNet.requests.length;
    drawStrokeOnActiveLayer('#38a169', 36, 36);
    assert.equal(mockNet.requests.length, reqBeforeManualTick, 'Stopped streamPreview waits for manual tick');
    tickBtn.click();
    await streamPreview.waitForIdle();
    assert.equal(mockNet.requests.length, reqBeforeManualTick + 1, 'Tick button dispatches via streamPreview');
    assert.ok(mockNet.requests[mockNet.requests.length - 1].request_id.startsWith('strm-'));
    assert.equal(autoPreview.getState().counters.dispatched, 0, 'AutoPreview never dispatched in Modes B/C');

    // Switch back to Mode A -> telemetry reverts cleanly to AutoPreviewScheduler view
    generationSettings.setPreviewMode('poll_5s');
    assert.ok(statusEl.textContent.startsWith('Auto-preview:'));
    assert.ok(summaryEl.textContent.includes('Send→Display median:'));
  } finally {
    harness.cleanup();
  }
});

test('5. Clean stop(), resetForProjectSwitch(), and destroy() teardown with zero dangling timers', async () => {
  const clock = createFakeClock(3000);
  const timers = createFakeTimers();
  const mockNet = createMockFetch({
    capabilitiesProvider: () => makeCapabilities({ streamDiffusionFeature: true }),
    clock,
    responseLatencyMs: 60,
  });

  const harness = createAppHarness({
    fetchImpl: mockNet.fetchImpl,
    autoStartAutoPreview: true,
    timers,
    clock,
    streamPreviewOptions: { minStreamIntervalMs: 250 },
  });

  const { app, editor, drawStrokeOnActiveLayer } = harness;
  const { manager, generationSettings, autoPreview, streamPreview } = editor;

  await manager.connect();
  assert.equal(timers.intervals.size, 1, '1 interval in Mode A');

  // editor.stop() halts both controllers with 0 timers
  editor.stop();
  assert.equal(autoPreview.isRunning(), false);
  assert.equal(streamPreview.isRunning(), false);
  assert.equal(timers.intervals.size, 0);
  assert.equal(timers.timeouts.size, 0);

  // Switch to Mode B, trigger throttled follow-up timeout so a pending timeout exists
  generationSettings.setPreviewMode('low_latency_sdxl');
  assert.equal(streamPreview.isRunning(), true);
  assert.equal(autoPreview.isRunning(), false);

  const layer = app.layerStore.getActiveLayer();
  streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: 's-throttle', tool: 'brush' });
  drawStrokeOnActiveLayer('#2b6cb0', 10, 10);
  await streamPreview.waitForIdle();
  // Second mid-stroke edit within minStreamIntervalMs (250ms) schedules a throttle timeout
  clock.advance(10);
  drawStrokeOnActiveLayer('#2b6cb0', 16, 16);
  assert.equal(timers.timeouts.size, 1, 'Throttle timeout scheduled for mid-stroke frame');

  // resetForProjectSwitch clears pending throttle timer & marks both controllers clean
  const resetRes = await editor.resetForProjectSwitch();
  assert.equal(resetRes.ok, true);
  assert.equal(timers.timeouts.size, 0, 'resetForProjectSwitch cleared pending throttle timeout');

  // Schedule another throttle timeout, then destroy() everything
  streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: 's-destroy', tool: 'brush' });
  clock.advance(300);
  drawStrokeOnActiveLayer('#e53e3e', 20, 20);
  await streamPreview.waitForIdle();
  clock.advance(10);
  drawStrokeOnActiveLayer('#e53e3e', 26, 26);
  assert.equal(timers.timeouts.size, 1);

  const reqCountAtDestroy = mockNet.requests.length;
  editor.destroy();
  harness.engine.destroy();

  assert.equal(autoPreview.isRunning(), false);
  assert.equal(streamPreview.isRunning(), false);
  assert.equal(timers.intervals.size, 0, 'Zero dangling intervals after destroy()');
  assert.equal(timers.timeouts.size, 0, 'Zero dangling timeouts after destroy()');

  // Post-destroy mutations are harmless no-ops with zero dispatches
  generationSettings.setPreviewMode('poll_5s');
  generationSettings.setPreviewMode('stream_diffusion');
  assert.equal(mockNet.requests.length, reqCountAtDestroy);
  assert.equal(timers.intervals.size, 0);
  assert.equal(timers.timeouts.size, 0);
});

test('6. Runtime UI English-only invariant: zero Japanese characters in touched runtime UI files & rendered DOM', async () => {
  const jpPattern = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff66-\uff9f]/;
  const runtimeUiFiles = [
    path.join(REPO_ROOT, 'web/index.html'),
    path.join(REPO_ROOT, 'web/help.html'),
    path.join(REPO_ROOT, 'web/styles.css'),
    path.join(REPO_ROOT, 'web/src/app.js'),
    path.join(REPO_ROOT, 'web/src/editor/generationSettingsStore.js'),
    path.join(REPO_ROOT, 'web/src/editor/connectionPanel.js'),
    path.join(REPO_ROOT, 'web/src/editor/index.js'),
    path.join(REPO_ROOT, 'web/src/editor/streamPreviewController.js'),
    path.join(REPO_ROOT, 'web/src/editor/editor.css'),
  ];

  const offenders = [];
  for (const filePath of runtimeUiFiles) {
    const content = fs.readFileSync(filePath, 'utf8');
    if (jpPattern.test(content)) {
      offenders.push(path.relative(REPO_ROOT, filePath));
    }
  }
  assert.deepEqual(offenders, [], `Found Japanese characters in runtime UI files: ${offenders.join(', ')}`);

  // Also verify rendered panel & topbar DOM across A/B/C contains zero Japanese characters
  const mockNet = createMockFetch({
    capabilitiesProvider: () => makeCapabilities({ streamDiffusionFeature: false }),
  });
  const harness = createAppHarness({ fetchImpl: mockNet.fetchImpl, autoStartAutoPreview: false });
  try {
    await harness.editor.manager.connect();
    for (const mode of ['poll_5s', 'low_latency_sdxl', 'stream_diffusion']) {
      harness.editor.generationSettings.setPreviewMode(mode);
      const renderedText = `${harness.editor.panels.topbarEl.textContent}\n${harness.editor.panels.panelEl.textContent}`;
      assert.equal(
        jpPattern.test(renderedText),
        false,
        `Rendered DOM in mode=${mode} must contain zero Japanese characters`
      );
    }
  } finally {
    harness.cleanup();
  }
});
