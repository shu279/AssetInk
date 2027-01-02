/**
 * Automated Node.js verification suite for AssetInk Issue #77:
 * Opt-in Interior Material Translucency (`preserve` | `auto` | `lace_mesh` | `tinted_glass`)
 * across GenerationSettingsStore, Server panel UI, ConnectionManager / ManualFinishController
 * payload propagation, AutoPreviewScheduler fingerprinting & stale rejection, and
 * `.assetink.json` persistence & legacy v1 compatibility.
 *
 * Run with: node tests/web/test_interior_translucency_ui.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Minimal Spec-Compliant 8-bit Straight-Alpha PNG Codec + Software Canvas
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
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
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
    this._path = [];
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

  beginPath() { this._path = []; }
  moveTo(x, y) { this._path.push([x, y]); }
  lineTo(x, y) { this._path.push([x, y]); }
  closePath() {}
  rect(x, y, w, h) {
    this._path.push([x, y], [x + w, y], [x + w, y + h], [x, y + h]);
  }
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
      const keep = 1 - sa / 255;
      const na = Math.round(dst[idx + 3] * keep);
      if (na === 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (op === 'destination-in') {
      const keep = sa / 255;
      const na = Math.round(dst[idx + 3] * keep);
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
    const aO = aS + aD * (1 - aS);
    if (aO <= 0) {
      dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      return;
    }
    dst[idx] = Math.round((sr * aS + dst[idx] * aD * (1 - aS)) / aO);
    dst[idx + 1] = Math.round((sg * aS + dst[idx + 1] * aD * (1 - aS)) / aO);
    dst[idx + 2] = Math.round((sb * aS + dst[idx + 2] * aD * (1 - aS)) / aO);
    dst[idx + 3] = Math.round(aO * 255);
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
    const [r, g, b, a0] = parseColor(this.fillStyle);
    const sa = Math.round(a0 * this.globalAlpha);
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

  fill() {
    if (this._path.length < 3) return;
    const [r, g, b, a0] = parseColor(this.fillStyle);
    const sa = Math.round(a0 * this.globalAlpha);
    const pts = this._path;
    const w = this.canvas.width;
    const h = this.canvas.height;
    for (let y = 0; y < h; y += 1) {
      const py = y + 0.5;
      for (let x = 0; x < w; x += 1) {
        const px = x + 0.5;
        let inside = false;
        for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
          const xi = pts[i][0];
          const yi = pts[i][1];
          const xj = pts[j][0];
          const yj = pts[j][1];
          const intersect =
            yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
          if (intersect) inside = !inside;
        }
        if (inside) {
          this._blend((y * w + x) * 4, r, g, b, sa);
        }
      }
    }
  }

  drawImage(src, dx = 0, dy = 0, dw = null, dh = null) {
    if (!src || !src._pixels) return;
    const sw = src.width || src.naturalWidth;
    const sh = src.height || src.naturalHeight;
    const tw = dw !== null ? Math.round(dw) : sw;
    const th = dh !== null ? Math.round(dh) : sh;
    const dstW = this.canvas.width;
    const dstH = this.canvas.height;
    const alphaScale = this.globalAlpha;
    for (let y = 0; y < th; y += 1) {
      const ty = Math.floor(dy + y);
      if (ty < 0 || ty >= dstH) continue;
      const sy = Math.min(sh - 1, Math.floor((y * sh) / Math.max(1, th)));
      for (let x = 0; x < tw; x += 1) {
        const tx = Math.floor(dx + x);
        if (tx < 0 || tx >= dstW) continue;
        const sx = Math.min(sw - 1, Math.floor((x * sw) / Math.max(1, tw)));
        const sIdx = (sy * sw + sx) * 4;
        const sa = Math.round(src._pixels[sIdx + 3] * alphaScale);
        this._blend((ty * dstW + tx) * 4, src._pixels[sIdx], src._pixels[sIdx + 1], src._pixels[sIdx + 2], sa);
      }
    }
  }

  createImageData(w, h) {
    return new SoftwareImageData(w, h);
  }

  getImageData(x, y, w, h) {
    const out = new SoftwareImageData(w, h);
    const sw = this.canvas.width;
    const sh = this.canvas.height;
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= sh) continue;
      for (let col = 0; col < w; col += 1) {
        const sx = x + col;
        if (sx < 0 || sx >= sw) continue;
        const si = (sy * sw + sx) * 4;
        const di = (row * w + col) * 4;
        out.data[di] = this.canvas._pixels[si];
        out.data[di + 1] = this.canvas._pixels[si + 1];
        out.data[di + 2] = this.canvas._pixels[si + 2];
        out.data[di + 3] = this.canvas._pixels[si + 3];
      }
    }
    return out;
  }

  putImageData(img, dx = 0, dy = 0) {
    const sw = img.width;
    const sh = img.height;
    const dw = this.canvas.width;
    const dh = this.canvas.height;
    for (let row = 0; row < sh; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= dh) continue;
      for (let col = 0; col < sw; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= dw) continue;
        const si = (row * sw + col) * 4;
        const di = (ty * dw + tx) * 4;
        this.canvas._pixels[di] = img.data[si];
        this.canvas._pixels[di + 1] = img.data[si + 1];
        this.canvas._pixels[di + 2] = img.data[si + 2];
        this.canvas._pixels[di + 3] = img.data[si + 3];
      }
    }
  }
}

// =============================================================================
// 2. Lightweight DOM Shim
// =============================================================================

function createClassList(el) {
  const set = new Set();
  const sync = () => {
    if (set.size > 0) el._attrs.set('class', [...set].join(' '));
    else el._attrs.delete('class');
  };
  return {
    add(...names) {
      for (const n of names) if (n) set.add(n);
      sync();
    },
    remove(...names) {
      for (const n of names) if (n) set.delete(n);
      sync();
    },
    toggle(name, force) {
      const next = force === undefined ? !set.has(name) : Boolean(force);
      if (next) set.add(name);
      else set.delete(name);
      sync();
      return next;
    },
    contains(name) {
      return set.has(name);
    },
    _setFromString(str) {
      set.clear();
      for (const n of String(str || '').split(/\s+/)) if (n) set.add(n);
      sync();
    },
    toString() {
      return [...set].join(' ');
    },
  };
}

class MockElement {
  constructor(tag, doc) {
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this._attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.dataset = {};
    this._listeners = new Map();
    this.classList = createClassList(this);
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.open = false;
    this._text = '';
  }

  get id() { return this._attrs.get('id') || ''; }
  set id(v) {
    this._attrs.set('id', String(v));
    if (this.ownerDocument) this.ownerDocument._byId.set(String(v), this);
  }

  get className() { return this.classList.toString(); }
  set className(v) { this.classList._setFromString(v); }

  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._text = String(v);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }

  get innerHTML() { return ''; }
  set innerHTML(v) {
    if (v === '') {
      this._text = '';
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }

  setAttribute(name, val) {
    const s = String(val);
    this._attrs.set(name, s);
    if (name === 'id') this.id = s;
    else if (name === 'class') this.className = s;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'checked') this.checked = true;
    else if (name === 'value') this.value = s;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = s;
    }
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'checked') this.checked = false;
  }

  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
    return child;
  }

  prepend(child) {
    if (child.parentNode && child.parentNode !== this) child.parentNode.removeChild(child);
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

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }

  dispatchEvent(ev) {
    const event = { bubbles: true, defaultPrevented: false, ...ev };
    if (!event.target) event.target = this;
    if (!event.preventDefault) event.preventDefault = () => { event.defaultPrevented = true; };
    let cur = this;
    while (cur) {
      const set = cur._listeners.get(event.type);
      if (set) for (const fn of [...set]) fn(event);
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

// Import AssetInk ES modules
const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { stripPngDataUrlPrefix } = await import('../../web/src/canvas/layerStore.js');
const {
  GenerationSettingsStore,
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
} = await import('../../web/src/editor/generationSettingsStore.js');
const {
  FINISH_SCOPES,
  computeLayerSettingsFingerprint,
  initEditorConnection,
} = await import('../../web/src/editor/index.js');
const {
  serializeProject,
  serializeProjectToJson,
  assertProjectContainsNoSecretsOrTransient,
  validateAndParseProject,
  loadProjectIntoApp,
} = await import('../../web/src/storage/index.js');

// =============================================================================
// 3. Shared Test Helpers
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

function makeCapabilities({
  interiorAlphaFeature = true,
  includeInteriorAlphaModes = true,
  interiorAlphaModes = ['preserve', 'lace_mesh', 'tinted_glass', 'auto'],
} = {}) {
  const features = { cancellation: true, stage_timings: true };
  if (interiorAlphaFeature !== null) {
    features.interior_alpha_translucency = interiorAlphaFeature;
  }
  const caps = {
    api_version: '0.1.0',
    server_kind: 'mock',
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048, recommended_multiple: 8 },
    modes: {
      preview: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 4, strength: 0.55, guidance_scale: 1.5, seed: 42 },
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
        defaults: { steps: 24, strength: 0.55, guidance_scale: 7.0, seed: 42 },
        limits: {
          steps: { min: 1, max: 60 },
          strength: { min: 0.05, max: 1.0 },
          guidance_scale: { min: 0.0, max: 20.0 },
        },
      },
    },
    reference_image: { supported: true, modes: ['style'], weight_min: 0.0, weight_max: 1.0, default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features,
  };
  if (includeInteriorAlphaModes) {
    caps.interior_alpha_mode = 'preserve';
    caps.interior_alpha_modes = interiorAlphaModes.slice();
  }
  return caps;
}

function makeHealth() {
  return {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'mock',
    server_name: 'test-mock',
    model_loaded: true,
    active_jobs: 0,
    queued_jobs: 0,
    gpu: { available: false, device_name: 'CPU', vram_total_mb: null, vram_used_mb: null },
    uptime_ms: 100,
    error: null,
  };
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createAppHarness({ width = 64, height = 64, fetchImpl = null } = {}) {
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

  const editor = initEditorConnection(app, {
    root: doc,
    fetchImpl,
    storage: createMemoryStorage(),
    autoStartAutoPreview: false,
  });

  return {
    doc,
    app,
    engine,
    editor,
    cleanup() {
      editor.destroy();
      engine.destroy();
    },
  };
}

async function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

async function startPythonServer(moduleArgs) {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const proc = spawn(
    'python3',
    ['-B', '-m', ...moduleArgs, '--host', '127.0.0.1', '--port', String(port)],
    {
      cwd: REPO_ROOT,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );
  let stderr = '';
  proc.stderr.on('data', (chunk) => { stderr += chunk.toString(); });

  const deadline = Date.now() + 10000;
  while (Date.now() < deadline) {
    try {
      const res = await globalThis.fetch(`${baseUrl}/health`);
      if (res.status === 200) {
        return {
          baseUrl,
          async stop() {
            proc.kill('SIGTERM');
            await new Promise((r) => proc.once('exit', r));
          },
        };
      }
    } catch {
      // Wait for startup
    }
    if (proc.exitCode !== null) {
      throw new Error(`Server exited early (${proc.exitCode}): ${stderr}`);
    }
    await new Promise((r) => setTimeout(r, 60));
  }
  proc.kill('SIGKILL');
  throw new Error(`Timed out starting ${moduleArgs.join(' ')}: ${stderr}`);
}

function collectJsFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectJsFiles(full));
    } else if (entry.isFile() && /\.(js|mjs|html|css)$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

// =============================================================================
// 4. Test Cases
// =============================================================================

test('1. GenerationSettingsStore: interiorAlphaMode state, capability gating, buildRequestSettings, events, and JSON round-trip', () => {
  assert.deepEqual(VALID_INTERIOR_ALPHA_MODES, ['preserve', 'auto', 'lace_mesh', 'tinted_glass']);
  assert.equal(Object.isFrozen(VALID_INTERIOR_ALPHA_MODES), true);
  assert.equal(DEFAULT_INTERIOR_ALPHA_MODE, 'preserve');

  const store = new GenerationSettingsStore();
  const events = [];
  store.subscribe((state, ev) => events.push({ state, ev }));

  // Default state (offline / no capabilities)
  assert.equal(store.getInteriorAlphaMode(), 'preserve');
  assert.equal(store.interiorAlphaMode, 'preserve');
  assert.equal(store.supportsInteriorAlpha(), false);
  assert.equal(store.getState().interiorAlphaMode, 'preserve');
  assert.equal(store.getState().supportsInteriorAlpha, false);
  assert.equal(store.buildRequestSettings('preview'), undefined);
  assert.equal(store.buildRequestSettings('finish'), undefined);

  // Set non-default mode while offline (no capabilities synced): included in buildRequestSettings
  const v0 = store.version;
  assert.equal(store.setInteriorAlphaMode('auto'), 'auto');
  assert.equal(store.version, v0 + 1);
  assert.equal(events.length, 1);
  assert.equal(events[0].ev.type, 'interior_alpha:change');
  assert.equal(events[0].ev.interiorAlphaChanged, true);
  assert.equal(events[0].ev.strengthChanged, false);
  assert.equal(events[0].state.interiorAlphaMode, 'auto');
  assert.deepEqual(store.buildRequestSettings('preview'), { interior_alpha_mode: 'auto' });
  assert.deepEqual(store.buildRequestSettings('finish'), { interior_alpha_mode: 'auto' });

  // Setting same value or invalid value is a no-op
  const prevLen = events.length;
  assert.equal(store.setInteriorAlphaMode('auto'), 'auto');
  assert.equal(store.setInteriorAlphaMode('bogus_mode'), 'auto');
  assert.equal(store.setInteriorAlphaMode('AUTO'), 'auto');
  assert.equal(store.setInteriorAlphaMode(123), 'auto');
  assert.equal(events.length, prevLen);

  // Silent set updates without emitting
  assert.equal(store.setInteriorAlphaMode('lace_mesh', { silent: true }), 'lace_mesh');
  assert.equal(events.length, prevLen);
  assert.deepEqual(store.buildRequestSettings('preview'), { interior_alpha_mode: 'lace_mesh' });

  // Capability gating: server WITH features.interior_alpha_translucency === true
  store.syncCapabilities(makeCapabilities({ interiorAlphaFeature: true, includeInteriorAlphaModes: false }));
  assert.equal(store.supportsInteriorAlpha(), true);
  assert.equal(store.getState().supportsInteriorAlpha, true);
  assert.deepEqual(store.buildRequestSettings('preview'), { interior_alpha_mode: 'lace_mesh' });

  // Capability gating: server WITH interior_alpha_modes array only (no features flag)
  store.syncCapabilities(makeCapabilities({ interiorAlphaFeature: null, includeInteriorAlphaModes: true }));
  assert.equal(store.supportsInteriorAlpha(), true);
  assert.deepEqual(store.buildRequestSettings('finish'), { interior_alpha_mode: 'lace_mesh' });

  // Capability gating: older server LACKING both flags -> emits capabilities:sync and OMITS interior_alpha_mode!
  const beforeLegacySync = events.length;
  const legacyChanged = store.syncCapabilities(
    makeCapabilities({ interiorAlphaFeature: null, includeInteriorAlphaModes: false })
  );
  assert.equal(legacyChanged, true, 'Flipping translucency capability must notify listeners');
  assert.equal(events.length, beforeLegacySync + 1);
  assert.equal(events.at(-1).ev.capabilitiesChanged, true);
  assert.equal(events.at(-1).ev.strengthChanged, false);
  assert.equal(events.at(-1).ev.interiorAlphaChanged, false);
  assert.equal(store.supportsInteriorAlpha(), false);
  assert.equal(store.buildRequestSettings('preview'), undefined, 'Unsupported server omits interior_alpha_mode');

  // Strength still propagates when interior alpha is gated off on older server
  store.setStrength(0.4);
  assert.equal(events.at(-1).ev.strengthChanged, true);
  assert.equal(events.at(-1).ev.interiorAlphaChanged, false);
  assert.deepEqual(store.buildRequestSettings('preview'), { strength: 0.4 });

  // Explicit features.interior_alpha_translucency === false overrides array
  store.syncCapabilities(makeCapabilities({ interiorAlphaFeature: false, includeInteriorAlphaModes: true }));
  assert.equal(store.supportsInteriorAlpha(), false);
  assert.deepEqual(store.buildRequestSettings('preview'), { strength: 0.4 });

  // Supported server + custom strength + non-default mode + explicit caller overrides
  store.syncCapabilities(makeCapabilities({ interiorAlphaFeature: true, includeInteriorAlphaModes: true }));
  store.setInteriorAlphaMode('tinted_glass');
  assert.deepEqual(store.buildRequestSettings('preview'), {
    strength: 0.4,
    interior_alpha_mode: 'tinted_glass',
  });
  assert.deepEqual(store.buildRequestSettings('preview', { seed: 7 }), {
    seed: 7,
    strength: 0.4,
    interior_alpha_mode: 'tinted_glass',
  });
  assert.deepEqual(store.buildRequestSettings('preview', { strength: 0.8 }), {
    strength: 0.8,
    interior_alpha_mode: 'tinted_glass',
  });
  assert.deepEqual(store.buildRequestSettings('preview', { interior_alpha_mode: 'preserve' }), {
    interior_alpha_mode: 'preserve',
    strength: 0.4,
  });

  // reset() resets ONLY strength, keeping interiorAlphaMode independent!
  store.reset();
  assert.equal(store.strengthOverride, null);
  assert.equal(store.getInteriorAlphaMode(), 'tinted_glass');
  assert.equal(events.at(-1).ev.strengthChanged, true);
  assert.equal(events.at(-1).ev.interiorAlphaChanged, false);
  assert.deepEqual(store.buildRequestSettings('preview'), { interior_alpha_mode: 'tinted_glass' });

  // resetInteriorAlphaMode() restores 'preserve' and omits from request
  store.resetInteriorAlphaMode();
  assert.equal(store.getInteriorAlphaMode(), 'preserve');
  assert.equal(events.at(-1).ev.type, 'interior_alpha:reset');
  assert.equal(events.at(-1).ev.interiorAlphaChanged, true);
  assert.equal(events.at(-1).ev.strengthChanged, false);
  assert.equal(store.buildRequestSettings('preview'), undefined);

  // toJSON() / fromJSON() round-trip & byte-compatible default shape
  assert.deepEqual(store.toJSON(), { generation_strength: null });
  store.setStrength(0.75);
  assert.deepEqual(store.toJSON(), { generation_strength: 0.75 });
  store.setInteriorAlphaMode('lace_mesh');
  assert.deepEqual(store.toJSON(), {
    generation_strength: 0.75,
    interior_alpha_mode: 'lace_mesh',
  });

  const restored = new GenerationSettingsStore();
  const restoredEvents = [];
  restored.subscribe((st, ev) => restoredEvents.push({ st, ev }));
  restored.fromJSON(store.toJSON());
  assert.equal(restored.strengthOverride, 0.75);
  assert.equal(restored.getInteriorAlphaMode(), 'lace_mesh');
  assert.equal(restoredEvents.at(-1).ev.strengthChanged, true);
  assert.equal(restoredEvents.at(-1).ev.interiorAlphaChanged, true);

  // Legacy v1 fromJSON without interior_alpha_mode gracefully resets to 'preserve'
  restored.fromJSON({ generation_strength: 0.75 });
  assert.equal(restored.strengthOverride, 0.75);
  assert.equal(restored.getInteriorAlphaMode(), 'preserve');
  assert.equal(restoredEvents.at(-1).ev.strengthChanged, false);
  assert.equal(restoredEvents.at(-1).ev.interiorAlphaChanged, true);

  // Passing '' / null to setInteriorAlphaMode resets cleanly to 'preserve'
  restored.setInteriorAlphaMode('auto');
  assert.equal(restored.setInteriorAlphaMode(''), 'preserve');
  restored.setInteriorAlphaMode('tinted_glass');
  assert.equal(restored.setInteriorAlphaMode(null), 'preserve');

  store.destroy();
  restored.destroy();
});

test('2. ConnectionPanel DOM control sync: options, tooltips, capability note gating, and zero Japanese strings', async () => {
  let currentCaps = makeCapabilities({ interiorAlphaFeature: true, includeInteriorAlphaModes: true });

  const h = createAppHarness({
    fetchImpl: async (url) => {
      const u = String(url);
      if (u.endsWith('/health')) return makeJsonResponse(200, makeHealth());
      if (u.endsWith('/capabilities')) return makeJsonResponse(200, currentCaps);
      return makeJsonResponse(404, {});
    },
  });

  try {
    const genSlot = h.app.slots.generation;
    const section = genSlot.querySelector('#editor-gen-strength-section');
    const select = genSlot.querySelector('#editor-select-interior-alpha');
    const unsupportedNote = genSlot.querySelector('#editor-interior-alpha-unsupported-note');
    const capChips = genSlot.querySelector('#editor-cap-chips');

    assert.ok(section && !section.classList.contains('is-hidden'));
    assert.ok(select, '#editor-select-interior-alpha must be mounted');
    assert.ok(section.querySelector('#editor-select-interior-alpha'), 'Mounted inside Generation Strength section');
    assert.ok(unsupportedNote, '#editor-interior-alpha-unsupported-note must exist');
    assert.equal(unsupportedNote.textContent, 'Not supported on this server.');

    // Exact 4 English options
    const options = select.querySelectorAll('option').map((o) => ({
      value: o.getAttribute('value'),
      label: o.textContent,
    }));
    assert.deepEqual(options, [
      { value: 'preserve', label: 'Preserve (Opaque / Input Alpha)' },
      { value: 'auto', label: 'Auto (Lace & Glass by Material)' },
      { value: 'lace_mesh', label: 'Lace Mesh (Openwork)' },
      { value: 'tinted_glass', label: 'Tinted Glass (Translucent)' },
    ]);
    assert.equal(select.value, 'preserve');

    // Tooltip attributes set cleanly in English
    assert.equal(select.getAttribute('data-tooltip-title'), 'Interior Translucency');
    assert.ok((select.getAttribute('data-tooltip-desc') || '').length > 10);

    // Offline: selecting non-default mode must NOT show "Not supported on this server."
    select.value = 'auto';
    select.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(h.app.generationSettings.getInteriorAlphaMode(), 'auto');
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true, 'Offline hides unsupported note');

    // Connected to server WITH interior_alpha_translucency: note stays hidden, chip shows Yes
    assert.equal((await h.app.connectionManager.connect()).ok, true);
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true, 'Supported server hides unsupported note');
    assert.match(capChips.textContent, /Translucency: Yes/);

    // Store updates sync back to DOM <select>
    h.app.generationSettings.setInteriorAlphaMode('tinted_glass');
    assert.equal(select.value, 'tinted_glass');
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true);

    // Reconnect to OLDER server WITHOUT interior_alpha_translucency while mode != 'preserve' -> note SHOWN!
    currentCaps = makeCapabilities({ interiorAlphaFeature: null, includeInteriorAlphaModes: false });
    assert.equal((await h.app.connectionManager.reconnect()).ok, true);
    assert.equal(h.app.generationSettings.supportsInteriorAlpha(), false);
    assert.equal(unsupportedNote.classList.contains('is-hidden'), false, 'Unsupported server + non-default shows note');
    assert.match(capChips.textContent, /Translucency: No/);

    // Switching back to 'preserve' on unsupported server hides note
    select.value = 'preserve';
    select.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(h.app.generationSettings.getInteriorAlphaMode(), 'preserve');
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true, 'Preserve hides note even on unsupported server');

    // Switching to 'lace_mesh' on unsupported server shows note again
    select.value = 'lace_mesh';
    select.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(unsupportedNote.classList.contains('is-hidden'), false);

    // Disconnecting hides note again
    h.app.connectionManager.disconnect();
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true, 'Disconnect hides server-unsupported note');

    // Zero Japanese characters in rendered DOM and tooltips
    const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
    assert.equal(jpRe.test(h.doc.body.textContent), false, 'Rendered DOM has zero Japanese characters');
    for (const el of h.doc.querySelectorAll('[data-tooltip-title]')) {
      assert.equal(jpRe.test(el.getAttribute('data-tooltip-title') || ''), false);
      assert.equal(jpRe.test(el.getAttribute('data-tooltip-desc') || ''), false);
    }

    // Zero Japanese runtime strings in all web/ files (comments stripped)
    const webFiles = collectJsFiles(path.join(REPO_ROOT, 'web', 'src'));
    for (const fullPath of webFiles) {
      const src = fs.readFileSync(fullPath, 'utf8');
      const noComments = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
      assert.equal(
        jpRe.test(noComments),
        false,
        `Zero Japanese runtime strings in ${path.relative(REPO_ROOT, fullPath)}`
      );
    }
  } finally {
    h.cleanup();
  }
});

test('3. AutoPreviewScheduler: fingerprint byte-compatibility, mid-flight & mid-decode stale rejection, and coalesced follow-up', async () => {
  const requests = [];
  const deferreds = [];
  const mockCaps = makeCapabilities({ interiorAlphaFeature: true, includeInteriorAlphaModes: true });

  const h = createAppHarness({
    width: 64,
    height: 64,
    fetchImpl: async (url, init = {}) => {
      const u = String(url);
      if (u.endsWith('/health')) return makeJsonResponse(200, makeHealth());
      if (u.endsWith('/capabilities')) return makeJsonResponse(200, mockCaps);
      if (u.endsWith('/generate')) {
        const body = JSON.parse(init.body);
        requests.push(body);
        const d = createDeferred();
        deferreds.push({ d, body });
        return d.promise;
      }
      if (u.includes('/cancel')) return makeJsonResponse(200, { cancelled: true, status: 'cancelled' });
      return makeJsonResponse(404, {});
    },
  });

  try {
    assert.equal((await h.app.connectionManager.connect()).ok, true);
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#EEEEEE';
    l1.drawingCtx.fillRect(8, 8, 48, 48);
    h.engine.layerStore.incrementEditRevision(l1.id);

    // Fingerprint byte-compatibility: 'preserve' equals null generationSettings (no 'ia' key)
    const fpNull = computeLayerSettingsFingerprint(l1, h.app.paletteStore, null);
    const fpPreserve = computeLayerSettingsFingerprint(l1, h.app.paletteStore, h.app.generationSettings);
    assert.equal(fpPreserve, fpNull, 'Default preserve fingerprint is byte-identical to null store');
    assert.equal(computeLayerSettingsFingerprint(l1, null, h.app.generationSettings), 'no-palette');

    // Distinct fingerprints for every mode (with and without paletteStore)
    const seenWithPalette = new Set([fpPreserve]);
    const seenNoPalette = new Set(['no-palette']);
    for (const mode of ['auto', 'lace_mesh', 'tinted_glass']) {
      h.app.generationSettings.setInteriorAlphaMode(mode);
      seenWithPalette.add(computeLayerSettingsFingerprint(l1, h.app.paletteStore, h.app.generationSettings));
      seenNoPalette.add(computeLayerSettingsFingerprint(l1, null, h.app.generationSettings));
    }
    assert.equal(seenWithPalette.size, 4, 'All 4 modes produce distinct fingerprints with paletteStore');
    assert.equal(seenNoPalette.size, 4, 'All 4 modes produce distinct fingerprints without paletteStore');

    // Reset back to preserve and confirm baseline
    h.app.generationSettings.resetInteriorAlphaMode();
    assert.equal(computeLayerSettingsFingerprint(l1, h.app.paletteStore, h.app.generationSettings), fpPreserve);

    // Step A: Switch to 'auto' -> bumps settingsVersion and dispatches with interior_alpha_mode: 'auto'
    const sv0 = h.app.autoPreview.settingsVersion;
    h.app.generationSettings.setInteriorAlphaMode('auto');
    const sv1 = h.app.autoPreview.settingsVersion;
    assert.ok(sv1 > sv0, 'setInteriorAlphaMode bumped settingsVersion');

    const tick1 = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 1);
    assert.equal(requests.length, 1);
    assert.deepEqual(requests[0].settings, { interior_alpha_mode: 'auto' });

    // Step B: Change to 'lace_mesh' WHILE Request #1 ('auto') is in flight!
    h.app.generationSettings.setInteriorAlphaMode('lace_mesh');
    const sv2 = h.app.autoPreview.settingsVersion;
    assert.ok(sv2 > sv1);

    // Resolve slow Request #1 with stale red preview -> MUST be discarded at 1st gate!
    deferreds[0].d.resolve(
      makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: deferreds[0].body.request_id,
        layer_id: deferreds[0].body.layer_id,
        edit_revision: deferreds[0].body.edit_revision,
        mode: 'preview',
        status: 'completed',
        width: 64,
        height: 64,
        image_png_base64: makeSolidPngBase64(64, 64, '#CC0000'),
        applied_settings: { mode: 'preview', interior_alpha_mode: 'auto' },
        timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.2, total_ms: 5.5 },
        warnings: [],
      })
    );
    const [res1] = await Promise.all(tick1.promises);
    assert.equal(res1.outcome, 'discarded_stale');
    assert.equal(res1.reason, 'stale_settings');
    assert.equal(h.engine.layerStore.hasFreshPreview(l1.id), false);

    // Coalesced follow-up Request #2 MUST already be dispatched with 'lace_mesh'!
    assert.equal(requests.length, 2);
    assert.deepEqual(requests[1].settings, { interior_alpha_mode: 'lace_mesh' });

    // Step C: Pause Request #2's async PNG decode and switch to 'tinted_glass' -> 2nd gate rejects!
    const decodeGate = createDeferred();
    const origDecode = h.app.autoPreview._decodePng;
    let pausedOnce = false;
    h.app.autoPreview._decodePng = async (b64) => {
      const img = await origDecode(b64);
      if (!pausedOnce) {
        pausedOnce = true;
        await decodeGate.promise;
      }
      return img;
    };

    deferreds[1].d.resolve(
      makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: deferreds[1].body.request_id,
        layer_id: deferreds[1].body.layer_id,
        edit_revision: deferreds[1].body.edit_revision,
        mode: 'preview',
        status: 'completed',
        width: 64,
        height: 64,
        image_png_base64: makeSolidPngBase64(64, 64, '#CC8800'),
        applied_settings: { mode: 'preview', interior_alpha_mode: 'lace_mesh' },
        timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.2, total_ms: 5.5 },
        warnings: [],
      })
    );

    const waitDecodeStart = Date.now() + 1500;
    while (!pausedOnce && Date.now() < waitDecodeStart) {
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.equal(pausedOnce, true, 'Entered 2nd gate PNG decode');

    h.app.generationSettings.setInteriorAlphaMode('tinted_glass');
    decodeGate.resolve();

    // Wait for coalesced Request #3 ('tinted_glass') to dispatch
    const waitReq3 = Date.now() + 1500;
    while (requests.length < 3 && Date.now() < waitReq3) {
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.equal(requests.length, 3);
    assert.deepEqual(requests[2].settings, { interior_alpha_mode: 'tinted_glass' });

    // Resolve Request #3 with fresh cyan preview -> applies cleanly!
    deferreds[2].d.resolve(
      makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: deferreds[2].body.request_id,
        layer_id: deferreds[2].body.layer_id,
        edit_revision: deferreds[2].body.edit_revision,
        mode: 'preview',
        status: 'completed',
        width: 64,
        height: 64,
        image_png_base64: makeSolidPngBase64(64, 64, '#1199CC'),
        applied_settings: { mode: 'preview', interior_alpha_mode: 'tinted_glass' },
        timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.2, total_ms: 5.5 },
        warnings: [],
      })
    );

    const waitApply = Date.now() + 1500;
    while (!h.engine.layerStore.hasFreshPreview(l1.id) && Date.now() < waitApply) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.equal(h.engine.layerStore.hasFreshPreview(l1.id), true);
    const px = l1.previewCanvas.getContext('2d').getImageData(16, 16, 1, 1).data;
    assert.deepEqual([...px], [17, 153, 204, 255]);

    // Step D: Resetting to 'preserve' dirties layer and omits settings.interior_alpha_mode
    h.app.generationSettings.resetInteriorAlphaMode();
    const tickPreserve = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickPreserve.dispatched.length, 1);
    assert.equal(requests.length, 4);
    assert.equal(requests[3].settings, undefined, 'Preserve mode omits settings object completely');
    deferreds[3].d.resolve(
      makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: deferreds[3].body.request_id,
        layer_id: deferreds[3].body.layer_id,
        edit_revision: deferreds[3].body.edit_revision,
        mode: 'preview',
        status: 'completed',
        width: 64,
        height: 64,
        image_png_base64: makeSolidPngBase64(64, 64, '#33AA55'),
        applied_settings: { mode: 'preview', interior_alpha_mode: 'preserve' },
        timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.2, total_ms: 5.5 },
        warnings: [],
      })
    );
    const [res4] = await Promise.all(tickPreserve.promises);
    assert.equal(res4.outcome, 'applied');
  } finally {
    h.cleanup();
  }
});

test('4. ConnectionManager & ManualFinishController payload propagation (live mock_server + gpu_server stub + legacy server gating)', async () => {
  // 4a. Legacy server without interior_alpha capability: payload omits interior_alpha_mode!
  const legacyPayloads = [];
  const legacyHarness = createAppHarness({
    width: 64,
    height: 64,
    fetchImpl: async (url, init = {}) => {
      const u = String(url);
      if (u.endsWith('/health')) return makeJsonResponse(200, makeHealth());
      if (u.endsWith('/capabilities')) {
        return makeJsonResponse(
          200,
          makeCapabilities({ interiorAlphaFeature: null, includeInteriorAlphaModes: false })
        );
      }
      if (u.endsWith('/generate')) {
        const body = JSON.parse(init.body);
        legacyPayloads.push(body);
        return makeJsonResponse(200, {
          api_version: '0.1.0',
          request_id: body.request_id,
          layer_id: body.layer_id,
          edit_revision: body.edit_revision,
          mode: body.mode,
          status: 'completed',
          width: 64,
          height: 64,
          image_png_base64: body.image_png_base64,
          applied_settings: { mode: body.mode, strength: 0.55 },
          timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 2.0, encode_ms: 0.1, total_ms: 2.4 },
          warnings: [],
        });
      }
      return makeJsonResponse(404, {});
    },
  });

  try {
    assert.equal((await legacyHarness.app.connectionManager.connect()).ok, true);
    const l1 = legacyHarness.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#FFFFFF';
    l1.drawingCtx.fillRect(8, 8, 48, 48);
    legacyHarness.engine.layerStore.incrementEditRevision(l1.id);

    legacyHarness.app.generationSettings.setInteriorAlphaMode('auto');
    const legacyOneShot = await legacyHarness.app.connectionManager.sendTestSketch({ mode: 'preview' });
    assert.equal(legacyOneShot.status, 'completed');
    assert.equal(legacyPayloads.at(-1).settings, undefined, 'Legacy server receives no interior_alpha_mode');

    const legacyFinish = await legacyHarness.app.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assert.equal(legacyFinish.status, 'ready');
    assert.equal(legacyPayloads.at(-1).settings, undefined, 'Legacy finish omits interior_alpha_mode');
    await legacyHarness.app.manualFinish.cancelCandidate();
  } finally {
    legacyHarness.cleanup();
  }

  // 4b. Live mock_server & gpu_server (--backend stub) end-to-end propagation!
  const servers = [
    { name: 'mock_server', args: ['server.mock_server'] },
    { name: 'gpu_server_stub', args: ['server.gpu_server', '--backend', 'stub'] },
  ];

  for (const srvSpec of servers) {
    const server = await startPythonServer(srvSpec.args);
    const capturedPayloads = [];
    const spyingFetch = async (url, init = {}) => {
      if (String(url).endsWith('/generate') && init.body) {
        capturedPayloads.push(JSON.parse(init.body));
      }
      return globalThis.fetch(url, init);
    };

    const h = createAppHarness({ width: 64, height: 64, fetchImpl: spyingFetch });
    try {
      h.app.connectionManager.registerServer({
        name: srvSpec.name,
        url: server.baseUrl,
        kindHint: srvSpec.name === 'mock_server' ? 'mock' : 'gpu',
        select: true,
      });
      const connRes = await h.app.connectionManager.connect();
      assert.equal(connRes.ok, true, `${srvSpec.name}: connected`);
      assert.equal(
        h.app.generationSettings.supportsInteriorAlpha(),
        true,
        `${srvSpec.name}: capabilities advertise interior_alpha_translucency`
      );

      // Add lace material and paint semantic mask + pixels
      const addRes = h.app.paletteStore.addMaterial({
        name: 'White Lace Trim',
        prompt: 'delicate white floral lace openwork trim',
        color: '#F5F5F5',
      });
      assert.equal(addRes.ok, true);
      const laceMat = addRes.material;
      const l1 = h.engine.layerStore.getActiveLayer();
      l1.drawingCtx.fillStyle = '#F5F5F5';
      l1.drawingCtx.fillRect(8, 8, 48, 48);
      for (let y = 8; y < 56; y += 1) {
        for (let x = 8; x < 56; x += 1) {
          l1.semanticMask.data[y * 64 + x] = laceMat.maskIndex;
        }
      }
      h.engine.layerStore.incrementEditRevision(l1.id);

      // Default 'preserve': omits settings.interior_alpha_mode
      const resPreserve = await h.app.connectionManager.sendTestSketch({ layerId: l1.id, mode: 'preview' });
      assert.equal(resPreserve.status, 'completed', `${srvSpec.name}: preserve one-shot ok`);
      assert.equal(capturedPayloads.at(-1).settings, undefined);
      assert.equal(resPreserve.data.applied_settings.interior_alpha_mode, 'preserve');
      assert.equal(resPreserve.data.applied_settings.interior_alpha_applied, false);

      // 'auto': propagates via ConnectionManager.sendTestSketch & AutoPreviewScheduler & ManualFinishController
      h.app.generationSettings.setInteriorAlphaMode('auto');

      const resAutoOneShot = await h.app.connectionManager.sendTestSketch({ layerId: l1.id, mode: 'preview' });
      assert.equal(resAutoOneShot.status, 'completed', `${srvSpec.name}: auto one-shot ok`);
      assert.deepEqual(capturedPayloads.at(-1).settings, { interior_alpha_mode: 'auto' });
      assert.equal(resAutoOneShot.data.applied_settings.interior_alpha_mode, 'auto');
      assert.equal(resAutoOneShot.data.applied_settings.interior_alpha_applied, true);

      const apTick = h.app.autoPreview.tick({ reason: 'interval', onlyLayer: l1.id });
      assert.equal(apTick.dispatched.length, 1);
      const [apRes] = await Promise.all(apTick.promises);
      assert.equal(apRes.outcome, 'applied', `${srvSpec.name}: auto-preview applied`);
      assert.deepEqual(capturedPayloads.at(-1).settings, { interior_alpha_mode: 'auto' });

      // 'tinted_glass' + custom strength via ManualFinishController (whole + lasso)
      h.app.generationSettings.setStrength(0.65);
      h.app.generationSettings.setInteriorAlphaMode('tinted_glass');
      const finWhole = await h.app.manualFinish.generateFinish({
        layerId: l1.id,
        scope: FINISH_SCOPES.WHOLE,
      });
      assert.equal(finWhole.status, 'ready', `${srvSpec.name}: tinted_glass finish ready`);
      assert.deepEqual(capturedPayloads.at(-1).settings, {
        strength: 0.65,
        interior_alpha_mode: 'tinted_glass',
      });
      assert.equal(finWhole.candidate.appliedSettings.interior_alpha_mode, 'tinted_glass');
      assert.equal(finWhole.candidate.appliedSettings.interior_alpha_applied, true);
      await h.app.manualFinish.cancelCandidate();

      // Explicit caller override in sendTestSketch wins over store mode
      const explicitRes = await h.app.connectionManager.sendTestSketch({
        layerId: l1.id,
        mode: 'preview',
        settings: { interior_alpha_mode: 'lace_mesh' },
      });
      assert.equal(explicitRes.status, 'completed');
      assert.deepEqual(capturedPayloads.at(-1).settings, {
        strength: 0.65,
        interior_alpha_mode: 'lace_mesh',
      });
      assert.equal(explicitRes.data.applied_settings.interior_alpha_mode, 'lace_mesh');
    } finally {
      h.cleanup();
      await server.stop();
    }
  }
});

test('5. .assetink.json persistence: all 4 modes round-trip, legacy v1 fallback, zero auto-gen on load, and invalid value rejection', async () => {
  const generateCalls = [];
  const mockCaps = makeCapabilities({ interiorAlphaFeature: true, includeInteriorAlphaModes: true });

  const h = createAppHarness({
    width: 64,
    height: 64,
    fetchImpl: async (url, init = {}) => {
      const u = String(url);
      if (u.endsWith('/health')) return makeJsonResponse(200, makeHealth());
      if (u.endsWith('/capabilities')) return makeJsonResponse(200, mockCaps);
      if (u.endsWith('/generate')) {
        const body = JSON.parse(init.body);
        generateCalls.push(body);
        return makeJsonResponse(200, {
          api_version: '0.1.0',
          request_id: body.request_id,
          layer_id: body.layer_id,
          edit_revision: body.edit_revision,
          mode: body.mode,
          status: 'completed',
          width: 64,
          height: 64,
          image_png_base64: body.image_png_base64,
          applied_settings: {
            mode: body.mode,
            interior_alpha_mode: body.settings?.interior_alpha_mode ?? 'preserve',
          },
          timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 2.0, encode_ms: 0.1, total_ms: 2.4 },
          warnings: [],
        });
      }
      return makeJsonResponse(404, {});
    },
  });

  try {
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#38BDF8';
    l1.drawingCtx.fillRect(10, 10, 44, 44);
    h.engine.layerStore.incrementEditRevision(l1.id);

    assert.equal((await h.app.connectionManager.connect()).ok, true);

    const selectEl = h.app.slots.generation.querySelector('#editor-select-interior-alpha');

    // 5a. Round-trip every valid mode alongside custom generation_strength
    let savedJsonForLater = null;
    for (const mode of VALID_INTERIOR_ALPHA_MODES) {
      h.app.generationSettings.setStrength(0.45);
      h.app.generationSettings.setInteriorAlphaMode(mode);

      const savedObj = serializeProject(h.app);
      assertProjectContainsNoSecretsOrTransient(savedObj);
      assert.equal(savedObj.settings.interior_alpha_mode, mode);
      assert.equal(savedObj.settings.generation_strength, 0.45);
      const savedJson = serializeProjectToJson(h.app);
      if (mode === 'lace_mesh') savedJsonForLater = savedJson;

      // Mutate live state to a different mode & strength before reloading
      h.app.generationSettings.setStrength(0.9);
      h.app.generationSettings.setInteriorAlphaMode(mode === 'auto' ? 'tinted_glass' : 'auto');

      const loadRes = await loadProjectIntoApp(h.app, savedJson);
      assert.equal(loadRes.ok, true, `Reloaded mode=${mode}`);
      assert.equal(h.app.generationSettings.getInteriorAlphaMode(), mode, `Store restored mode=${mode}`);
      assert.equal(h.app.generationSettings.strengthOverride, 0.45);
      assert.equal(selectEl.value, mode, `DOM <select> synced to mode=${mode}`);

      // Loading MUST NEVER auto-trigger generation!
      const tickAfterLoad = h.app.autoPreview.tick({ reason: 'interval' });
      assert.equal(tickAfterLoad.dispatched.length, 0, `Zero auto-preview on load (${mode})`);
    }
    assert.equal(generateCalls.length, 0);

    // Changing interiorAlphaMode AFTER reload DOES trigger auto-preview!
    h.app.generationSettings.setInteriorAlphaMode('auto');
    const tickAfterChange = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickAfterChange.dispatched.length, 1);
    await Promise.all(tickAfterChange.promises);
    assert.equal(generateCalls.length, 1);
    assert.deepEqual(generateCalls[0].settings, {
      strength: 0.45,
      interior_alpha_mode: 'auto',
    });

    // 5b. Legacy v1 file WITHOUT settings.interior_alpha_mode -> defaults cleanly to 'preserve'
    const legacyV1 = JSON.parse(savedJsonForLater);
    delete legacyV1.settings.interior_alpha_mode;
    assert.equal('interior_alpha_mode' in legacyV1.settings, false);

    const parsedLegacy = validateAndParseProject(legacyV1);
    assert.equal(parsedLegacy.ok, true);
    assert.equal(parsedLegacy.project.settings.interiorAlphaMode, 'preserve');

    h.app.generationSettings.setInteriorAlphaMode('tinted_glass');
    const loadLegacy = await loadProjectIntoApp(h.app, JSON.stringify(legacyV1));
    assert.equal(loadLegacy.ok, true);
    assert.equal(h.app.generationSettings.getInteriorAlphaMode(), 'preserve', 'Legacy v1 resets to preserve');
    assert.equal(selectEl.value, 'preserve');
    assert.equal(h.app.autoPreview.tick({ reason: 'interval' }).dispatched.length, 0);

    // Legacy v1 file WITHOUT settings object at all -> also resets cleanly to 'preserve'
    h.app.generationSettings.setInteriorAlphaMode('lace_mesh');
    const legacyNoSettings = JSON.parse(savedJsonForLater);
    delete legacyNoSettings.settings;
    const loadNoSettings = await loadProjectIntoApp(h.app, JSON.stringify(legacyNoSettings));
    assert.equal(loadNoSettings.ok, true);
    assert.equal(h.app.generationSettings.getInteriorAlphaMode(), 'preserve');
    assert.equal(selectEl.value, 'preserve');

    // 5c. Invalid settings.interior_alpha_mode rejected atomically with INVALID_SETTINGS!
    h.app.generationSettings.setInteriorAlphaMode('lace_mesh');
    const livePixelsBefore = new Uint8ClampedArray(
      h.engine.layerStore.getLayerCompositeImageData(h.engine.layerStore.activeLayerId).data
    );

    for (const badVal of [null, '', 'AUTO', 'glass', 'opaque', 123, true, {}, []]) {
      const badObj = JSON.parse(savedJsonForLater);
      badObj.settings.interior_alpha_mode = badVal;

      const parsedBad = validateAndParseProject(badObj);
      assert.equal(parsedBad.ok, false, `validateAndParseProject rejected ${JSON.stringify(badVal)}`);
      assert.equal(parsedBad.code, 'INVALID_SETTINGS');

      const loadBad = await loadProjectIntoApp(h.app, JSON.stringify(badObj));
      assert.equal(loadBad.ok, false, `loadProjectIntoApp rejected ${JSON.stringify(badVal)}`);
      assert.equal(loadBad.code, 'INVALID_SETTINGS');
      assert.equal(
        h.app.generationSettings.getInteriorAlphaMode(),
        'lace_mesh',
        `Live interiorAlphaMode preserved after rejecting ${JSON.stringify(badVal)}`
      );
      assert.deepEqual(
        h.engine.layerStore.getLayerCompositeImageData(h.engine.layerStore.activeLayerId).data,
        livePixelsBefore,
        'Live canvas pixels untouched after validation failure'
      );
    }
  } finally {
    h.cleanup();
  }
});
