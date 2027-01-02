/**
 * Automated Node.js (v24+) verification suite for AssetInk Issue #74:
 * Generation Strength (`settings.strength`) adjustment, UI independence from
 * Reference Image weight, preview & finish parity against live mock & GPU stub
 * servers, `settings_version` stale-response rejection, lasso invariance &
 * pre-confirm cancel safety, and `.assetink.json` save/reload + v1 backward compat.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_generation_strength.mjs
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
// 2. Lightweight DOM Shim for Real Editor + Storage + UI Panel Execution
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
    const walk = (node) => {
      if (attrMatch && node._attrs.has(attrMatch[1])) out.push(node);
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

// Install headless browser globals for CanvasEngine / LayerStore / Editor modules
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

// Now import real AssetInk ES modules
const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { stripPngDataUrlPrefix } = await import('../../web/src/canvas/layerStore.js');
const {
  GenerationSettingsStore,
  FALLBACK_MODE_CONFIG,
  ConnectionManager,
  AutoPreviewScheduler,
  ManualFinishController,
  FINISH_SCOPES,
  LassoTool,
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
// 3. Shared Test Helpers & Live Python Server Spawner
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
  previewSteps = 6,
  previewStrength = 0.55,
  previewMin = 0.05,
  previewMax = 1.0,
  finishSteps = 25,
  finishStrength = 0.55,
  finishMin = 0.05,
  finishMax = 1.0,
} = {}) {
  return {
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
        defaults: { steps: previewSteps, strength: previewStrength, guidance_scale: 1.5, seed: 42 },
        limits: {
          steps: { min: 1, max: 20 },
          strength: { min: previewMin, max: previewMax },
          guidance_scale: { min: 0.0, max: 15.0 },
        },
      },
      finish: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: finishSteps, strength: finishStrength, guidance_scale: 7.0, seed: 42 },
        limits: {
          steps: { min: 1, max: 60 },
          strength: { min: finishMin, max: finishMax },
          guidance_scale: { min: 0.0, max: 20.0 },
        },
      },
    },
    reference_image: { supported: true, modes: ['style'], weight_min: 0.0, weight_max: 1.0, default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features: { cancellation: true, stage_timings: true, mock_fault_injection: true },
  };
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
      // Wait for server startup
    }
    if (proc.exitCode !== null) {
      throw new Error(`Server exited early (${proc.exitCode}): ${stderr}`);
    }
    await new Promise((r) => setTimeout(r, 60));
  }
  proc.kill('SIGKILL');
  throw new Error(`Timed out starting ${moduleArgs.join(' ')}: ${stderr}`);
}

function meanPaintedRgbDiff(imgA, imgB) {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < imgA.data.length; i += 4) {
    if (imgA.data[i + 3] > 0) {
      sum +=
        Math.abs(imgA.data[i] - imgB.data[i]) +
        Math.abs(imgA.data[i + 1] - imgB.data[i + 1]) +
        Math.abs(imgA.data[i + 2] - imgB.data[i + 2]);
      count += 3;
    }
  }
  return count > 0 ? sum / count : 0;
}

// =============================================================================
// 4. Test Cases
// =============================================================================

test('1. GenerationSettingsStore: defaults, /capabilities limits sync, clamping, effective_steps, and JSON round-trip', () => {
  const store = new GenerationSettingsStore();

  // Offline fallback defaults
  assert.equal(store.isDefault(), true);
  assert.equal(store.strengthOverride, null);
  assert.equal(store.resolveStrength('preview'), FALLBACK_MODE_CONFIG.preview.defaultStrength);
  assert.equal(store.resolveStrength('finish'), FALLBACK_MODE_CONFIG.finish.defaultStrength);
  assert.equal(store.getRequestStrength('preview'), null);
  assert.equal(store.getRequestStrength('finish'), null);
  assert.equal(store.buildRequestSettings('preview'), undefined);
  assert.equal(store.computeEffectiveSteps('preview'), Math.floor(6 * 0.55));
  assert.equal(store.computeEffectiveSteps('finish'), Math.floor(25 * 0.55));

  // Sync asymmetric capabilities
  const events = [];
  store.subscribe((state, ev) => events.push({ state, ev }));
  store.syncCapabilities(
    makeCapabilities({
      previewSteps: 4,
      previewStrength: 0.55,
      previewMin: 0.2,
      previewMax: 0.9,
      finishSteps: 24,
      finishStrength: 0.65,
      finishMin: 0.1,
      finishMax: 0.95,
    })
  );

  assert.equal(store.resolveStrength('preview'), 0.55);
  assert.equal(store.resolveStrength('finish'), 0.65);
  assert.equal(store.computeEffectiveSteps('preview'), Math.floor(4 * 0.55)); // 2
  assert.equal(store.computeEffectiveSteps('finish'), Math.floor(24 * 0.65)); // 15
  assert.deepEqual(store.getSliderLimits(), { min: 0.1, max: 0.95 });

  // Override clamped per-mode to each mode's limits.strength
  store.setStrength(0.15);
  assert.equal(store.isDefault(), false);
  assert.equal(store.strengthOverride, 0.15);
  assert.equal(store.resolveStrength('preview'), 0.2); // clamped to previewMin=0.2
  assert.equal(store.resolveStrength('finish'), 0.15); // valid for finishMin=0.1
  assert.deepEqual(store.buildRequestSettings('preview'), { strength: 0.2 });
  assert.deepEqual(store.buildRequestSettings('finish'), { strength: 0.15 });
  assert.deepEqual(store.buildRequestSettings('finish', { seed: 99 }), { seed: 99, strength: 0.15 });
  // Explicit caller strength override is preserved
  assert.deepEqual(store.buildRequestSettings('finish', { strength: 0.8 }), { strength: 0.8 });

  // Narrowing server capabilities clamps active strengthOverride cleanly
  store.setStrength(0.95);
  assert.equal(store.strengthOverride, 0.95);
  store.syncCapabilities(
    makeCapabilities({
      previewMin: 0.25,
      previewMax: 0.85,
      finishMin: 0.25,
      finishMax: 0.85,
    })
  );
  assert.equal(store.strengthOverride, 0.85);
  assert.equal(events.at(-1).ev.strengthChanged, true);

  // JSON round-trip & reset
  const serialized = store.toJSON();
  assert.deepEqual(serialized, { generation_strength: 0.85 });
  const restored = new GenerationSettingsStore();
  restored.fromJSON(serialized);
  assert.equal(restored.strengthOverride, 0.85);
  restored.reset();
  assert.equal(restored.isDefault(), true);
  assert.equal(restored.strengthOverride, null);
  assert.deepEqual(restored.toJSON(), { generation_strength: null });

  store.destroy();
  restored.destroy();
});

test('2. UI adjust & Reset + strict independence from Reference Image style weight + 100% English strings', async () => {
  const mockCaps = makeCapabilities({
    previewSteps: 4,
    previewStrength: 0.55,
    previewMin: 0.05,
    previewMax: 1.0,
    finishSteps: 24,
    finishStrength: 0.65,
    finishMin: 0.05,
    finishMax: 1.0,
  });

  const h = createAppHarness({
    fetchImpl: async (url) => {
      if (String(url).endsWith('/health')) return makeJsonResponse(200, makeHealth());
      if (String(url).endsWith('/capabilities')) return makeJsonResponse(200, mockCaps);
      return makeJsonResponse(404, {});
    },
  });

  try {
    const genSlot = h.app.slots.generation;
    const section = genSlot.querySelector('#editor-gen-strength-section');
    const slider = genSlot.querySelector('#editor-input-gen-strength');
    const readout = genSlot.querySelector('#editor-gen-strength-value');
    const stepsBadge = genSlot.querySelector('#editor-gen-strength-steps');
    const resetBtn = genSlot.querySelector('#editor-btn-gen-strength-reset');
    const warnEl = genSlot.querySelector('#editor-gen-strength-warn');

    const refSlider = genSlot.querySelector('#editor-input-ref-weight');
    const refLabel = genSlot.querySelector('#editor-ref-weight-label');

    assert.ok(section && !section.classList.contains('is-hidden'), 'Generation Strength section visible');
    assert.ok(slider && readout && stepsBadge && resetBtn && warnEl, 'All strength UI controls exist');
    assert.equal(resetBtn.disabled, true, 'Reset disabled in Default mode');

    // Connect -> /capabilities syncs UI defaults & effective steps
    const conn = await h.app.connectionManager.connect();
    assert.equal(conn.ok, true);
    assert.equal(slider.getAttribute('min'), '0.05');
    assert.equal(slider.getAttribute('max'), '1.00');
    assert.equal(readout.textContent, '0.55/0.65');
    assert.equal(stepsBadge.textContent, 'Default · Preview 2/4 · Finish 15/24 steps');

    // Set Reference Image with weight 0.75
    const refPng = makeSolidPngBase64(32, 32, '#F59E0B');
    h.app.paletteStore.setReferenceImage({
      image_png_base64: refPng,
      mode: 'style',
      weight: 0.75,
    });
    assert.equal(refLabel.textContent, '0.75');
    assert.equal(h.app.generationSettings.strengthOverride, null, 'Setting ref image did not alter generation strength');

    // Adjust Reference Image weight via UI slider -> generation strength stays Default
    refSlider.value = '30';
    refSlider.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(h.app.paletteStore.referenceImage.weight, 0.3);
    assert.equal(h.app.generationSettings.strengthOverride, null);
    assert.equal(resetBtn.disabled, true);

    // Adjust Generation Strength via UI slider -> Reference Image weight stays 0.30!
    slider.value = '0.80';
    slider.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(h.app.generationSettings.strengthOverride, 0.8);
    assert.equal(readout.textContent, '0.80');
    assert.equal(stepsBadge.textContent, 'Custom · Preview 3/4 · Finish 19/24 steps');
    assert.equal(resetBtn.disabled, false);
    assert.equal(warnEl.classList.contains('is-hidden'), true);
    assert.equal(h.app.paletteStore.referenceImage.weight, 0.3, 'Reference weight untouched by generation strength slider');
    assert.equal(refLabel.textContent, '0.30');

    // Drag to very low strength (0.10 -> floor(4 * 0.10) = 0 effective preview steps) -> warning appears
    slider.value = '0.10';
    slider.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(stepsBadge.textContent, 'Custom · Preview 0/4 · Finish 2/24 steps');
    assert.equal(warnEl.classList.contains('is-hidden'), false, 'Low effective-steps warning shown');

    // Click Reset -> returns to Default mode while Reference Image weight remains 0.30!
    resetBtn.click();
    assert.equal(h.app.generationSettings.strengthOverride, null);
    assert.equal(resetBtn.disabled, true);
    assert.equal(readout.textContent, '0.55/0.65');
    assert.equal(stepsBadge.textContent, 'Default · Preview 2/4 · Finish 15/24 steps');
    assert.equal(warnEl.classList.contains('is-hidden'), true);
    assert.equal(h.app.paletteStore.referenceImage.weight, 0.3, 'Reference weight untouched by generation strength Reset');

    // Zero Japanese characters in rendered DOM and tooltips
    const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
    assert.equal(jpRe.test(h.doc.body.textContent), false, 'Rendered UI DOM has zero Japanese characters');
    for (const el of h.doc.querySelectorAll('[data-tooltip-title]')) {
      assert.equal(jpRe.test(el.getAttribute('data-tooltip-title') || ''), false);
      assert.equal(jpRe.test(el.getAttribute('data-tooltip-desc') || ''), false);
    }

    // Zero Japanese runtime strings in all edited web/src files
    const editedFiles = [
      'web/src/editor/generationSettingsStore.js',
      'web/src/editor/connectionManager.js',
      'web/src/editor/autoPreviewScheduler.js',
      'web/src/editor/manualFinishController.js',
      'web/src/editor/index.js',
      'web/src/editor/connectionPanel.js',
      'web/src/storage/projectFormat.js',
      'web/src/storage/projectStorage.js',
    ];
    for (const rel of editedFiles) {
      const src = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
      // Strip comments to check runtime code/string literals
      const noComments = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
      assert.equal(jpRe.test(noComments), false, `Zero Japanese runtime strings in ${rel}`);
    }
  } finally {
    h.cleanup();
  }
});

test('3. AutoPreviewScheduler: mid-flight strength change bumps settings_version, discards stale responses, and dispatches latest strength', async () => {
  const requests = [];
  const deferreds = [];
  const mockCaps = makeCapabilities({ previewSteps: 6, previewStrength: 0.55 });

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
    l1.drawingCtx.fillStyle = '#8B5A2B';
    l1.drawingCtx.fillRect(8, 8, 48, 48);
    h.engine.layerStore.incrementEditRevision(l1.id);

    // Step A: Set initial strength 0.25 and tick auto-preview
    const sv0 = h.app.autoPreview.settingsVersion;
    h.app.generationSettings.setStrength(0.25);
    const sv1 = h.app.autoPreview.settingsVersion;
    assert.ok(sv1 > sv0, 'setStrength bumped settingsVersion');

    const tick1 = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 1);
    assert.equal(requests.length, 1);
    assert.deepEqual(requests[0].settings, { strength: 0.25 });
    assert.equal(tick1.dispatched[0].settingsVersion, sv1);

    // Step B: While Request #1 (strength 0.25) is STILL IN FLIGHT, change strength to 0.85!
    h.app.generationSettings.setStrength(0.85);
    const sv2 = h.app.autoPreview.settingsVersion;
    assert.ok(sv2 > sv1, 'mid-flight strength change bumped settingsVersion again');

    // Resolve slow Request #1 with unmistakable red (#AA0000) preview
    const staleRedPng = makeSolidPngBase64(64, 64, '#AA0000');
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
        image_png_base64: staleRedPng,
        applied_settings: { mode: 'preview', steps: 6, strength: 0.25 },
        timings: { queue_ms: 0.2, preprocess_ms: 0.5, gpu_ms: 10.0, encode_ms: 0.5, total_ms: 11.2 },
        warnings: [],
      })
    );

    const [res1] = await Promise.all(tick1.promises);
    assert.equal(res1.outcome, 'discarded_stale', 'Pre-change slow response discarded as stale');
    assert.equal(res1.reason, 'stale_settings');
    assert.equal(h.engine.layerStore.hasFreshPreview(l1.id), false, 'Stale #AA0000 preview never applied');

    // Coalesced follow-up Request #2 MUST already be dispatched with latest strength 0.85!
    assert.equal(requests.length, 2, 'Coalesced follow-up dispatched immediately with latest strength');
    assert.deepEqual(requests[1].settings, { strength: 0.85 });

    // Resolve Request #2 with green (#00AA44) preview
    const freshGreenPng = makeSolidPngBase64(64, 64, '#00AA44');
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
        image_png_base64: freshGreenPng,
        applied_settings: { mode: 'preview', steps: 6, strength: 0.85 },
        timings: { queue_ms: 0.2, preprocess_ms: 0.5, gpu_ms: 12.0, encode_ms: 0.5, total_ms: 13.2 },
        warnings: [],
      })
    );

    // Wait for follow-up async decode & apply
    const deadline = Date.now() + 2000;
    while (!h.engine.layerStore.hasFreshPreview(l1.id) && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.equal(h.engine.layerStore.hasFreshPreview(l1.id), true, 'Fresh strength=0.85 preview applied');
    const previewPx = l1.previewCanvas.getContext('2d').getImageData(16, 16, 1, 1).data;
    assert.deepEqual([...previewPx], [0, 170, 68, 255], 'Applied preview is green (#00AA44), NOT stale red');

    // Step C: Resetting back to Default bumps settingsVersion and dispatches without settings.strength
    const sv3Before = h.app.autoPreview.settingsVersion;
    h.app.generationSettings.reset();
    assert.ok(h.app.autoPreview.settingsVersion > sv3Before, 'reset() bumped settingsVersion');

    const tickReset = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickReset.dispatched.length, 1);
    assert.equal(requests.length, 3);
    assert.equal(requests[2].settings, undefined, 'Default mode omits settings.strength');

    // Resolve Request #3 cleanly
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
        image_png_base64: freshGreenPng,
        applied_settings: { mode: 'preview', steps: 6, strength: 0.55 },
        timings: { queue_ms: 0.2, preprocess_ms: 0.5, gpu_ms: 11.0, encode_ms: 0.5, total_ms: 12.2 },
        warnings: [],
      })
    );
    const [res3] = await Promise.all(tickReset.promises);
    assert.equal(res3.outcome, 'applied');

    // Verify fingerprint changes when generationSettings changes, independent of palette
    const fpDefault = computeLayerSettingsFingerprint(l1, h.app.paletteStore, h.app.generationSettings);
    h.app.generationSettings.setStrength(0.4);
    const fpCustom = computeLayerSettingsFingerprint(l1, h.app.paletteStore, h.app.generationSettings);
    assert.notEqual(fpDefault, fpCustom);
  } finally {
    h.cleanup();
  }
});

test('3b. AutoPreviewScheduler: strength change during async PNG decode (2nd freshness gate) still discards stale response', async () => {
  const requests = [];
  const decodeDeferred = createDeferred();
  let decodeCalls = 0;
  const mockCaps = makeCapabilities({ previewSteps: 6, previewStrength: 0.55 });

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
        const color = body.settings && body.settings.strength === 0.3 ? '#CC2222' : '#2288CC';
        return makeJsonResponse(200, {
          api_version: '0.1.0',
          request_id: body.request_id,
          layer_id: body.layer_id,
          edit_revision: body.edit_revision,
          mode: 'preview',
          status: 'completed',
          width: 64,
          height: 64,
          image_png_base64: makeSolidPngBase64(64, 64, color),
          applied_settings: { mode: 'preview', steps: 6, strength: body.settings?.strength ?? 0.55 },
          timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 4.0, encode_ms: 0.2, total_ms: 4.5 },
          warnings: [],
        });
      }
      return makeJsonResponse(404, {});
    },
  });

  // Override _decodePng on scheduler so the 1st decode pauses while strength changes
  const origDecode = h.app.autoPreview._decodePng;
  h.app.autoPreview._decodePng = async (b64) => {
    decodeCalls += 1;
    const img = await origDecode(b64);
    if (decodeCalls === 1) {
      await decodeDeferred.promise;
    }
    return img;
  };

  try {
    assert.equal((await h.app.connectionManager.connect()).ok, true);
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#8B5A2B';
    l1.drawingCtx.fillRect(8, 8, 32, 32);
    h.engine.layerStore.incrementEditRevision(l1.id);

    h.app.generationSettings.setStrength(0.3);
    const tick = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick.dispatched.length, 1);

    // Wait until HTTP succeeded and entered 1st async PNG decode
    const waitStart = Date.now();
    while (decodeCalls < 1 && Date.now() - waitStart < 1500) {
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.equal(decodeCalls, 1);

    // Change strength WHILE PNG decode is in progress!
    h.app.generationSettings.setStrength(0.9);
    decodeDeferred.resolve();

    const [res] = await Promise.all(tick.promises);
    assert.equal(res.outcome, 'discarded_stale', '2nd freshness gate caught mid-decode strength change');
    assert.equal(res.reason, 'stale_settings');

    // Follow-up request with strength 0.90 finishes and applies blue (#2288CC)
    const waitEnd = Date.now() + 2000;
    while (!h.engine.layerStore.hasFreshPreview(l1.id) && Date.now() < waitEnd) {
      await new Promise((r) => setTimeout(r, 10));
    }
    assert.equal(requests.length, 2);
    assert.deepEqual(requests[1].settings, { strength: 0.9 });
    const px = l1.previewCanvas.getContext('2d').getImageData(12, 12, 1, 1).data;
    assert.deepEqual([...px], [34, 136, 204, 255], 'Applied blue (#2288CC) preview from latest strength=0.90');
  } finally {
    h.cleanup();
  }
});

test('4. Live mock_server & gpu_server (--backend stub): preview & finish strength parity, lasso invariance, and cancel before confirm', async () => {
  const servers = [
    { name: 'mock_server', args: ['server.mock_server'] },
    { name: 'gpu_server_stub', args: ['server.gpu_server', '--backend', 'stub'] },
  ];

  for (const srvSpec of servers) {
    const server = await startPythonServer(srvSpec.args);
    const capturedGeneratePayloads = [];
    const spyingFetch = async (url, init = {}) => {
      if (String(url).endsWith('/generate') && init.body) {
        capturedGeneratePayloads.push(JSON.parse(init.body));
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

      // Build 2-layer scene: layer_01 (wood left x=8..31 + metal right x=32..55), layer_02 (independent top bar)
      h.app.paletteStore.setGlobalPrompt('hand-painted game prop, crisp shading');
      const l1 = h.engine.layerStore.getActiveLayer();
      l1.drawingCtx.fillStyle = '#8B5A2B';
      l1.drawingCtx.fillRect(8, 16, 24, 32);
      l1.drawingCtx.fillStyle = '#B0B8C1';
      l1.drawingCtx.fillRect(32, 16, 24, 32);
      h.engine.layerStore.incrementEditRevision(l1.id);

      const l2 = h.engine.layerStore.getLayers()[1];
      h.engine.renameLayer(l2.id, 'Other Layer');
      h.engine.setActiveLayer(l2.id);
      h.engine.setLayerAutoPreview(l2.id, true);
      l2.drawingCtx.fillStyle = '#2563EB';
      l2.drawingCtx.fillRect(10, 2, 44, 8);
      h.engine.layerStore.incrementEditRevision(l2.id);
      h.engine.setActiveLayer(l1.id);

      // Keep a Reference Image active throughout to prove independence end-to-end
      h.app.paletteStore.setReferenceImage({
        image_png_base64: makeSolidPngBase64(64, 64, '#F59E0B'),
        mode: 'style',
        weight: 0.65,
      });

      const origL1Comp = new SoftwareImageData(
        new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData(l1.id).data),
        64,
        64
      );
      const origL2Comp = new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData(l2.id).data);

      // A. Default mode: preview & finish omit settings.strength and server applies its mode defaults
      const expectedPrevDef = h.app.generationSettings.resolveStrength('preview');
      const expectedFinDef = h.app.generationSettings.resolveStrength('finish');

      const testPrevDef = await h.app.connectionManager.sendTestSketch({ layerId: l1.id, mode: 'preview' });
      assert.equal(testPrevDef.status, 'completed', `${srvSpec.name}: default preview ok`);
      assert.equal(capturedGeneratePayloads.at(-1).settings, undefined, `${srvSpec.name}: default preview omits settings`);
      assert.equal(testPrevDef.data.applied_settings.strength, expectedPrevDef, `${srvSpec.name}: default preview strength parity`);

      const finDef = await h.app.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
      assert.equal(finDef.status, 'ready', `${srvSpec.name}: default finish ok`);
      assert.equal(capturedGeneratePayloads.at(-1).settings, undefined, `${srvSpec.name}: default finish omits settings`);
      assert.equal(finDef.candidate.appliedSettings.strength, expectedFinDef, `${srvSpec.name}: default finish strength parity`);
      await h.app.manualFinish.cancelCandidate();

      // B. Low custom strength (0.25) vs High custom strength (0.85) in BOTH preview & finish
      h.app.generationSettings.setStrength(0.25);

      // Auto-preview tick at 0.25
      const apLow = h.app.autoPreview.tick({ reason: 'interval', onlyLayer: l1.id });
      assert.equal(apLow.dispatched.length, 1);
      const [apLowOut] = await Promise.all(apLow.promises);
      assert.equal(apLowOut.outcome, 'applied', `${srvSpec.name}: auto-preview low applied`);
      assert.deepEqual(capturedGeneratePayloads.at(-1).settings, { strength: 0.25 });

      // Finish whole at 0.25
      const finLow = await h.app.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
      assert.equal(finLow.status, 'ready');
      assert.deepEqual(capturedGeneratePayloads.at(-1).settings, { strength: 0.25 });
      assert.equal(finLow.candidate.appliedSettings.strength, 0.25, `${srvSpec.name}: finish 0.25 parity`);
      const lowCandidateImg = finLow.candidate.candidateCanvas.getContext('2d').getImageData(0, 0, 64, 64);
      const lowDiff = meanPaintedRgbDiff(origL1Comp, lowCandidateImg);
      await h.app.manualFinish.cancelCandidate();

      // Switch to high custom strength 0.85
      h.app.generationSettings.setStrength(0.85);

      // Auto-preview tick at 0.85
      const apHigh = h.app.autoPreview.tick({ reason: 'interval', onlyLayer: l1.id });
      assert.equal(apHigh.dispatched.length, 1);
      const [apHighOut] = await Promise.all(apHigh.promises);
      assert.equal(apHighOut.outcome, 'applied', `${srvSpec.name}: auto-preview high applied`);
      assert.deepEqual(capturedGeneratePayloads.at(-1).settings, { strength: 0.85 });

      // One-shot test send at 0.85 (and verify explicit override wins!)
      const oneShotHigh = await h.app.connectionManager.sendTestSketch({ layerId: l1.id, mode: 'preview' });
      assert.equal(oneShotHigh.status, 'completed');
      assert.equal(oneShotHigh.data.applied_settings.strength, 0.85, `${srvSpec.name}: one-shot 0.85 parity`);
      const oneShotExplicit = await h.app.connectionManager.sendTestSketch({
        layerId: l1.id,
        mode: 'preview',
        settings: { strength: 0.42 },
      });
      assert.equal(oneShotExplicit.status, 'completed');
      assert.equal(oneShotExplicit.data.applied_settings.strength, 0.42, `${srvSpec.name}: explicit override wins`);

      // Finish whole at 0.85 -> verify stronger pixel diff than 0.25 & transparent alpha preserved
      const finHigh = await h.app.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
      assert.equal(finHigh.status, 'ready');
      assert.deepEqual(capturedGeneratePayloads.at(-1).settings, { strength: 0.85 });
      assert.equal(finHigh.candidate.appliedSettings.strength, 0.85, `${srvSpec.name}: finish 0.85 parity`);
      const highCandidateImg = finHigh.candidate.candidateCanvas.getContext('2d').getImageData(0, 0, 64, 64);
      const highDiff = meanPaintedRgbDiff(origL1Comp, highCandidateImg);
      const lowVsHighDiff = meanPaintedRgbDiff(lowCandidateImg, highCandidateImg);
      assert.ok(
        lowVsHighDiff > 1.0,
        `${srvSpec.name}: strength 0.25 vs 0.85 produced distinct outputs (diff=${lowVsHighDiff.toFixed(2)})`
      );
      if (srvSpec.name === 'gpu_server_stub') {
        assert.ok(
          highDiff > lowDiff,
          `${srvSpec.name}: higher strength (0.85 -> diff=${highDiff.toFixed(2)}) changes pixels more than lower (0.25 -> diff=${lowDiff.toFixed(2)})`
        );
      }
      assert.equal(highCandidateImg.data[0 * 4 + 3], 0, `${srvSpec.name}: transparent corner stays transparent`);
      await h.app.manualFinish.cancelCandidate();

      // C. Lasso Finish at custom strength 0.80: Cancel before confirm leaves art 100% untouched!
      h.app.generationSettings.setStrength(0.8);
      const polyRes = h.app.lassoTool.setPolygon([
        { x: 32, y: 16 },
        { x: 56, y: 16 },
        { x: 56, y: 48 },
        { x: 32, y: 48 },
      ]);
      assert.equal(polyRes.ok, true);
      const revBeforeLasso = l1.editRevision;
      const undoBeforeLasso = h.engine.history.undoCount;

      const lassoCancelRun = await h.app.manualFinish.generateFinish({
        layerId: l1.id,
        scope: FINISH_SCOPES.LASSO,
      });
      assert.equal(lassoCancelRun.status, 'ready');
      assert.equal(lassoCancelRun.candidate.appliedSettings.strength, 0.8);

      // Cancel before confirm -> zero pixel or revision or undo mutation!
      await h.app.manualFinish.cancelCandidate();
      assert.equal(l1.editRevision, revBeforeLasso, `${srvSpec.name}: cancel did not bump editRevision`);
      assert.equal(h.engine.history.undoCount, undoBeforeLasso, `${srvSpec.name}: cancel did not push Undo`);
      assert.deepEqual(
        h.engine.layerStore.getLayerCompositeImageData(l1.id).data,
        origL1Comp.data,
        `${srvSpec.name}: cancel left layer_01 untouched`
      );
      assert.deepEqual(
        h.engine.layerStore.getLayerCompositeImageData(l2.id).data,
        origL2Comp,
        `${srvSpec.name}: cancel left layer_02 untouched`
      );

      // D. Lasso Finish at 0.80 + Confirm -> ONLY pixels inside lasso change; outside & other layer invariant!
      const lassoConfirmRun = await h.app.manualFinish.generateFinish({
        layerId: l1.id,
        scope: FINISH_SCOPES.LASSO,
      });
      assert.equal(lassoConfirmRun.status, 'ready');
      assert.equal(lassoConfirmRun.candidate.appliedSettings.strength, 0.8);
      const confirmRes = h.app.manualFinish.confirmCandidate();
      assert.equal(confirmRes.ok, true);

      const afterL1 = h.engine.layerStore.getLayerCompositeImageData(l1.id);
      const afterL2 = h.engine.layerStore.getLayerCompositeImageData(l2.id);
      let insideChanged = 0;
      for (let y = 0; y < 64; y += 1) {
        for (let x = 0; x < 64; x += 1) {
          const idx = (y * 64 + x) * 4;
          const insideLasso = x >= 32 && x < 56 && y >= 16 && y < 48;
          if (!insideLasso) {
            assert.equal(afterL1.data[idx], origL1Comp.data[idx], `${srvSpec.name}: outside R (${x},${y})`);
            assert.equal(afterL1.data[idx + 1], origL1Comp.data[idx + 1], `${srvSpec.name}: outside G (${x},${y})`);
            assert.equal(afterL1.data[idx + 2], origL1Comp.data[idx + 2], `${srvSpec.name}: outside B (${x},${y})`);
            assert.equal(afterL1.data[idx + 3], origL1Comp.data[idx + 3], `${srvSpec.name}: outside A (${x},${y})`);
          } else if (
            afterL1.data[idx] !== origL1Comp.data[idx] ||
            afterL1.data[idx + 1] !== origL1Comp.data[idx + 1] ||
            afterL1.data[idx + 2] !== origL1Comp.data[idx + 2]
          ) {
            insideChanged += 1;
          }
        }
      }
      assert.ok(insideChanged > 100, `${srvSpec.name}: inside lasso pixels updated (${insideChanged})`);
      assert.deepEqual(afterL2.data, origL2Comp, `${srvSpec.name}: other layer_02 100% invariant`);
      assert.equal(h.app.paletteStore.referenceImage.weight, 0.65, `${srvSpec.name}: ref weight stayed independent`);

      // 1-step Undo / Redo parity
      const committedSnap = new Uint8ClampedArray(afterL1.data);
      h.engine.undo();
      assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, origL1Comp.data);
      h.engine.redo();
      assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, committedSnap);
    } finally {
      h.cleanup();
      await server.stop();
    }
  }
});

test('5. .assetink.json persistence: custom strength save/reload, legacy v1 backward compat, zero auto-gen on load, and corrupt validation', async () => {
  const generateCalls = [];
  const mockCaps = makeCapabilities({ previewSteps: 6, previewStrength: 0.55 });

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
          applied_settings: { mode: body.mode, strength: body.settings?.strength ?? 0.55 },
          timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.2, total_ms: 5.5 },
          warnings: [],
        });
      }
      return makeJsonResponse(404, {});
    },
  });

  try {
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#0F5474';
    l1.drawingCtx.fillRect(12, 12, 40, 40);
    h.engine.layerStore.incrementEditRevision(l1.id);

    // 1. Save project with custom generation strength 0.35
    h.app.generationSettings.setStrength(0.35);
    const savedObj = serializeProject(h.app);
    assertProjectContainsNoSecretsOrTransient(savedObj);
    assert.equal(savedObj.settings.generation_strength, 0.35);
    const savedJson = serializeProjectToJson(h.app);

    // Connect live server, change strength to 0.90, then reload saved 0.35 project
    assert.equal((await h.app.connectionManager.connect()).ok, true);
    h.app.generationSettings.setStrength(0.9);
    assert.equal(h.app.generationSettings.strengthOverride, 0.9);

    const loadCustom = await loadProjectIntoApp(h.app, savedJson);
    assert.equal(loadCustom.ok, true);
    assert.equal(h.app.generationSettings.strengthOverride, 0.35, 'Restored saved generation_strength=0.35');
    assert.equal(
      h.app.slots.generation.querySelector('#editor-gen-strength-value').textContent,
      '0.35',
      'UI readout synced after load'
    );

    // Connected auto-preview tick immediately after load MUST dispatch ZERO requests!
    const tickAfterLoad = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickAfterLoad.dispatched.length, 0, 'Zero auto-preview on load');
    assert.equal(generateCalls.length, 0);

    // Changing strength after reload triggers auto-preview with the new value!
    h.app.generationSettings.setStrength(0.75);
    const tickAfterChange = h.app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickAfterChange.dispatched.length, 1);
    await Promise.all(tickAfterChange.promises);
    assert.equal(generateCalls.length, 1);
    assert.deepEqual(generateCalls[0].settings, { strength: 0.75 });

    // 2. Legacy v1 file WITHOUT settings.generation_strength -> loads cleanly & resets to Default (null)
    const legacyV1 = JSON.parse(savedJson);
    delete legacyV1.settings.generation_strength;
    assert.equal('generation_strength' in legacyV1.settings, false);

    const parsedLegacy = validateAndParseProject(legacyV1);
    assert.equal(parsedLegacy.ok, true, 'Legacy v1 without generation_strength passes validation');

    const loadLegacy = await loadProjectIntoApp(h.app, JSON.stringify(legacyV1));
    assert.equal(loadLegacy.ok, true, 'Legacy v1 loads cleanly');
    assert.equal(h.app.generationSettings.strengthOverride, null, 'Legacy v1 resets strength to Default mode');
    assert.equal(h.app.generationSettings.isDefault(), true);
    assert.equal(h.app.autoPreview.tick({ reason: 'interval' }).dispatched.length, 0, 'Zero auto-gen on legacy load');

    // Legacy v1 file WITHOUT `settings` object at all -> also loads cleanly!
    h.app.generationSettings.setStrength(0.6);
    const legacyNoSettings = JSON.parse(savedJson);
    delete legacyNoSettings.settings;
    const loadNoSettings = await loadProjectIntoApp(h.app, JSON.stringify(legacyNoSettings));
    assert.equal(loadNoSettings.ok, true, 'Legacy v1 without settings object loads cleanly');
    assert.equal(h.app.generationSettings.strengthOverride, null);

    // 3. Corrupted settings.generation_strength rejected atomically without mutating live state!
    h.app.generationSettings.setStrength(0.45);
    for (const badVal of [0, -0.2, 1.5, 'strong', true, {}]) {
      const badObj = JSON.parse(savedJson);
      badObj.settings.generation_strength = badVal;
      const res = await loadProjectIntoApp(h.app, JSON.stringify(badObj));
      assert.equal(res.ok, false, `Rejected invalid generation_strength=${JSON.stringify(badVal)}`);
      assert.equal(res.code, 'INVALID_SETTINGS');
      assert.equal(
        h.app.generationSettings.strengthOverride,
        0.45,
        `Live strength preserved after invalid value ${JSON.stringify(badVal)}`
      );
    }
  } finally {
    h.cleanup();
  }
});
