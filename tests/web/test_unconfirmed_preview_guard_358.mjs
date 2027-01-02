/**
 * Comprehensive Automated Test Suite for Issue #358:
 *   Remove the layer `PV` badge and add a blocking confirmation dialog
 *   (`Apply` / `Discard` / Cancel) before switching layers, switching projects,
 *   exporting, or deleting/resetting layers when actionable unconfirmed AI results exist.
 *
 * Covers ALL 7 acceptance criteria:
 *   1. No `PV` badge (`.layer-pv-badge` / `Preview Active` removed; `Generate`, `+`, topbar `✓`/`×` intact)
 *   2. Modal triggers ONLY when actionable & blocks all background pointer/keyboard interaction;
 *      never interrupts normal drawing, zoom, tool/panel switches, autosave, periodic preview,
 *      explicit topbar `✓`/`×`, GPU stop, or server disconnect
 *   3. Apply / Discard / Cancel (Close button & Escape) & Apply-failure preservation + run-once contract
 *   4. 1-step Undo after Apply + lasso-scoped commit + Discard safety (original drawing, committed,
 *      semanticMask, Undo history, and other layers' previews untouched)
 *   5. Multi-layer individual per-layer decisions without bulk-discarding unrelated layers
 *   6. Frozen snapshot while open + late-response fencing (no mid-dialog swap, no post-discard
 *      resurrection, no cross-layer or cross-project leak, fresh edits resume normally)
 *   7. All 4 pathways: layer switch (Layers panel + Place Image), project switch (Return to Library,
 *      Open project, New Project, Import project — saving Applied results before switching),
 *      export (Composite PNG, Individual PNG, Export Project — including Applied results),
 *      and layer delete/reset (Apply does NOT count as consent to delete if user aborts)
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} from '../../web/src/storage/projectLibraryStore.js';
import {
  WORKSPACE_VIEWS,
} from '../../web/src/editor/projectSessionCoordinator.js';
import { FINISH_SCOPES } from '../../web/src/editor/manualFinishController.js';
import { rasterizePolygonToBinaryMask } from '../../web/src/editor/lassoTool.js';
import { STREAM_PHASES } from '../../web/src/editor/streamPreviewController.js';
import { buildBlankProjectBundle } from '../../web/src/ui/projectMenuView.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

// =============================================================================
// Minimal deterministic straight-alpha PNG encoder/decoder & full capture/bubble Mock DOM
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC_TABLE = (() => {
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
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function encodePngBytes(pixels, width, height) {
  const writeU32 = (buf, off, val) => {
    buf[off] = (val >>> 24) & 0xff;
    buf[off + 1] = (val >>> 16) & 0xff;
    buf[off + 2] = (val >>> 8) & 0xff;
    buf[off + 3] = val & 0xff;
  };
  const chunk = (type, data) => {
    const out = new Uint8Array(12 + data.length);
    writeU32(out, 0, data.length);
    for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    writeU32(out, 8 + data.length, crc32(out, 4, 4 + data.length));
    return out;
  };
  const ihdr = new Uint8Array(13);
  writeU32(ihdr, 0, width);
  writeU32(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    raw.set(pixels.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const parts = [
    PNG_SIG,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 1 })),
    chunk('IEND', new Uint8Array(0)),
  ];
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

function encodePngBase64(pixels, width, height) {
  return Buffer.from(encodePngBytes(pixels, width, height)).toString('base64');
}

function decodePngBytesToCanvas(pngBytes) {
  const bytes = pngBytes instanceof Uint8Array ? pngBytes : new Uint8Array(pngBytes);
  let pos = 8;
  let width = 0;
  let height = 0;
  const idatParts = [];
  const readU32 = (off) =>
    ((bytes[off] << 24) | (bytes[off + 1] << 16) | (bytes[off + 2] << 8) | bytes[off + 3]) >>> 0;
  while (pos + 12 <= bytes.length) {
    const len = readU32(pos);
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      width = readU32(pos + 8);
      height = readU32(pos + 12);
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  const totalIdat = idatParts.reduce((s, p) => s + p.length, 0);
  const joined = new Uint8Array(totalIdat);
  let off = 0;
  for (const p of idatParts) {
    joined.set(p, off);
    off += p.length;
  }
  const raw = zlib.inflateSync(joined);
  const stride = width * 4;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    pixels.set(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y * stride);
  }
  return { width, height, naturalWidth: width, naturalHeight: height, _pixels: pixels };
}

function decodeBase64PngForTest(b64) {
  const clean = String(b64 || '').replace(/^data:image\/png;base64,/, '');
  return Promise.resolve(decodePngBytesToCanvas(Buffer.from(clean, 'base64')));
}

function parseColor(color) {
  if (!color || typeof color !== 'string') return [0, 0, 0, 255];
  const hex = color.trim();
  if (hex.startsWith('#') && hex.length === 7) {
    return [
      parseInt(hex.slice(1, 3), 16),
      parseInt(hex.slice(3, 5), 16),
      parseInt(hex.slice(5, 7), 16),
      255,
    ];
  }
  return [0, 0, 0, 255];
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
    this._path = [];
  }
  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
    });
  }
  restore() {
    const s = this._stack.pop();
    if (!s) return;
    this.fillStyle = s.fillStyle;
    this.globalAlpha = s.globalAlpha;
    this.globalCompositeOperation = s.globalCompositeOperation;
  }
  setTransform() {}
  resetTransform() {}
  translate() {}
  scale() {}
  rotate() {}
  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      buf.fill(0, (py * cw + x0) * 4, (py * cw + x1) * 4);
    }
  }
  fillRect(x, y, w, h) {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * cw + px) * 4;
        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
        buf[idx + 3] = effA;
      }
    }
  }
  strokeRect() {}
  beginPath() { this._path = []; }
  closePath() {}
  moveTo(x, y) { this._path.push({ x, y }); }
  lineTo(x, y) { this._path.push({ x, y }); }
  rect(x, y, w, h) {
    this._path = [
      { x, y },
      { x: x + w, y },
      { x: x + w, y: y + h },
      { x, y: y + h },
    ];
  }
  arc() {}
  ellipse() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  fill() {
    if (this._path.length < 3) return;
    const xs = this._path.map((p) => p.x);
    const ys = this._path.map((p) => p.y);
    const minX = Math.max(0, Math.floor(Math.min(...xs)));
    const maxX = Math.min(this.canvas.width - 1, Math.ceil(Math.max(...xs)));
    const minY = Math.max(0, Math.floor(Math.min(...ys)));
    const maxY = Math.min(this.canvas.height - 1, Math.ceil(Math.max(...ys)));
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const pts = this._path;
    for (let py = minY; py <= maxY; py += 1) {
      for (let px = minX; px <= maxX; px += 1) {
        let inside = false;
        const cx = px + 0.5;
        const cy = py + 0.5;
        for (let i = 0, j = pts.length - 1; i < pts.length; j = i, i += 1) {
          const xi = pts[i].x;
          const yi = pts[i].y;
          const xj = pts[j].x;
          const yj = pts[j].y;
          const intersect =
            yi > cy !== yj > cy && cx < ((xj - xi) * (cy - yi)) / (yj - yi) + xi;
          if (intersect) inside = !inside;
        }
        if (inside) {
          const idx = (py * cw + px) * 4;
          buf[idx] = r;
          buf[idx + 1] = g;
          buf[idx + 2] = b;
          buf[idx + 3] = effA;
        }
      }
    }
  }
  stroke() {}
  clip() {}
  setLineDash() {}
  fillText() {}
  strokeText() {}
  measureText() { return { width: 0 }; }
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }
  createImageData(w, h) { return new SoftImageData(Math.max(1, w | 0), Math.max(1, h | 0)); }
  getImageData(x, y, w, h) {
    const width = Math.max(1, Math.floor(w || this.canvas.width || 1));
    const height = Math.max(1, Math.floor(h || this.canvas.height || 1));
    const out = new Uint8ClampedArray(width * height * 4);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = this.canvas._pixels;
    const sx0 = Math.floor(x || 0);
    const sy0 = Math.floor(y || 0);
    for (let row = 0; row < height; row += 1) {
      const sy = sy0 + row;
      if (sy < 0 || sy >= ch) continue;
      for (let col = 0; col < width; col += 1) {
        const sx = sx0 + col;
        if (sx < 0 || sx >= cw) continue;
        const si = (sy * cw + sx) * 4;
        const di = (row * width + col) * 4;
        out[di] = src[si];
        out[di + 1] = src[si + 1];
        out[di + 2] = src[si + 2];
        out[di + 3] = src[si + 3];
      }
    }
    return new SoftImageData(out, width, height);
  }
  putImageData(imgData, dx = 0, dy = 0) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < imgData.width; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= cw) continue;
        const si = (row * imgData.width + col) * 4;
        const di = (ty * cw + tx) * 4;
        dst[di] = imgData.data[si];
        dst[di + 1] = imgData.data[si + 1];
        dst[di + 2] = imgData.data[si + 2];
        dst[di + 3] = imgData.data[si + 3];
      }
    }
  }
  drawImage(source, ...args) {
    if (!source || !source._pixels) return;
    const sw = source.width;
    const sh = source.height;
    let dx = 0;
    let dy = 0;
    let dw = sw;
    let dh = sh;
    if (args.length === 2) [dx, dy] = args;
    else if (args.length === 4) [dx, dy, dw, dh] = args;
    if (dw <= 0 || dh <= 0) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = source._pixels;
    const dst = this.canvas._pixels;
    const xStart = Math.max(0, Math.floor(dx));
    const yStart = Math.max(0, Math.floor(dy));
    const xEnd = Math.min(cw, Math.ceil(dx + dw));
    const yEnd = Math.min(ch, Math.ceil(dy + dh));
    const op = this.globalCompositeOperation;
    for (let py = yStart; py < yEnd; py += 1) {
      const sy = Math.min(sh - 1, Math.max(0, Math.floor(((py - dy) / dh) * sh)));
      for (let px = xStart; px < xEnd; px += 1) {
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(((px - dx) / dw) * sw)));
        const si = (sy * sw + sx) * 4;
        const di = (py * cw + px) * 4;
        const srcA = (src[si + 3] / 255) * this.globalAlpha;
        if (op === 'destination-out') {
          if (srcA > 0) {
            const keep = 1 - srcA;
            dst[di + 3] = Math.round(dst[di + 3] * keep);
            if (dst[di + 3] === 0) {
              dst[di] = 0;
              dst[di + 1] = 0;
              dst[di + 2] = 0;
            }
          }
          continue;
        }
        if (op === 'destination-in') {
          dst[di + 3] = Math.round(dst[di + 3] * srcA);
          if (dst[di + 3] === 0) {
            dst[di] = 0;
            dst[di + 1] = 0;
            dst[di + 2] = 0;
          }
          continue;
        }
        if (srcA <= 0) continue;
        const dstA = dst[di + 3] / 255;
        const outA = srcA + dstA * (1 - srcA);
        if (outA <= 0) continue;
        dst[di] = Math.round((src[si] * srcA + dst[di] * dstA * (1 - srcA)) / outA);
        dst[di + 1] = Math.round((src[si + 1] * srcA + dst[di + 1] * dstA * (1 - srcA)) / outA);
        dst[di + 2] = Math.round((src[si + 2] * srcA + dst[di + 2] * dstA * (1 - srcA)) / outA);
        dst[di + 3] = Math.round(outA * 255);
      }
    }
  }
}

function createMockClassList(el) {
  const set = new Set((el._attrs.get('class') || '').split(/\s+/).filter(Boolean));
  const sync = () => el._attrs.set('class', [...set].join(' '));
  return {
    add(...names) { for (const n of names) if (n) set.add(n); sync(); },
    remove(...names) { for (const n of names) set.delete(n); sync(); },
    toggle(name, force) {
      const next = force === undefined ? !set.has(name) : Boolean(force);
      if (next) set.add(name);
      else set.delete(name);
      sync();
      return next;
    },
    contains(name) { return set.has(name); },
    _resetFromString(str) {
      set.clear();
      for (const n of String(str || '').split(/\s+/)) if (n) set.add(n);
      sync();
    },
    toString() { return [...set].join(' '); },
  };
}

function matchesSimple(el, sel) {
  const s = sel.trim();
  if (s.startsWith('#')) return el.id === s.slice(1);
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  const attr = s.match(/^(\.[A-Za-z0-9_-]+)?\[([A-Za-z0-9_-]+)(?:="([^"]+)")?\]$/);
  if (attr) {
    const [, cls, name, val] = attr;
    if (cls && !el.classList.contains(cls.slice(1))) return false;
    if (!el._attrs.has(name)) return false;
    return val === undefined || el._attrs.get(name) === val;
  }
  return el.tagName === s.toUpperCase();
}

function addTypedListener(store, type, fn, capture) {
  const cap = Boolean(typeof capture === 'boolean' ? capture : capture && capture.capture);
  if (!store.has(type)) store.set(type, []);
  const list = store.get(type);
  if (!list.some((item) => item.fn === fn && item.capture === cap)) {
    list.push({ fn, capture: cap });
  }
}

function removeTypedListener(store, type, fn, capture) {
  const cap = Boolean(typeof capture === 'boolean' ? capture : capture && capture.capture);
  const list = store.get(type);
  if (!list) return;
  const idx = list.findIndex((item) => item.fn === fn && item.capture === cap);
  if (idx >= 0) list.splice(idx, 1);
}

function invokeListeners(store, type, event, capturePhase) {
  const list = store.get(type);
  if (!list) return;
  for (const entry of [...list]) {
    if (entry.capture !== capturePhase) continue;
    entry.fn(event);
    if (event._stoppedImmediate) return;
  }
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDocument;
    this._attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) this._attrs.set(k, String(v));
    this.children = [];
    this.parentNode = null;
    this.style = {
      setProperty(k, v) { this[k] = v; },
    };
    this.dataset = {};
    this._listeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
    this.inert = false;
    this.title = this._attrs.get('title') || '';
    this._textContent = '';
    this.scrollTop = 0;
    this._width = Number(this._attrs.get('width') || 64);
    this._height = Number(this._attrs.get('height') || 64);
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
      this._ctx = new Soft2DContext(this);
    }
    for (const [k, v] of this._attrs.entries()) {
      if (k.startsWith('data-')) {
        this.dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = v;
      }
    }
  }
  get width() { return this._width; }
  set width(v) {
    this._width = Math.max(0, Math.trunc(Number(v) || 0));
    if (this.tagName === 'CANVAS') {
      const sz = Math.max(1, this._width) * Math.max(1, this._height) * 4;
      this._pixels = new Uint8ClampedArray(sz);
      this._ctx = new Soft2DContext(this);
    }
  }
  get height() { return this._height; }
  set height(v) {
    this._height = Math.max(0, Math.trunc(Number(v) || 0));
    if (this.tagName === 'CANVAS') {
      const sz = Math.max(1, this._width) * Math.max(1, this._height) * 4;
      this._pixels = new Uint8ClampedArray(sz);
      this._ctx = new Soft2DContext(this);
    }
  }
  get id() { return this._attrs.get('id') || ''; }
  set id(v) { this._attrs.set('id', String(v)); }
  get className() { return this.classList.toString(); }
  set className(v) { this.classList._resetFromString(v); }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._textContent = String(v ?? '');
  }
  get innerHTML() { return this._textContent; }
  set innerHTML(v) { this.children = []; this._textContent = String(v ?? ''); }
  get firstElementChild() { return this.children[0] || null; }
  getAttribute(k) { return this._attrs.has(k) ? this._attrs.get(k) : null; }
  setAttribute(k, v) {
    const s = String(v);
    this._attrs.set(k, s);
    if (k === 'class') this.classList._resetFromString(s);
    if (k === 'disabled') this.disabled = true;
    if (k === 'hidden') this.hidden = true;
    if (k === 'checked') this.checked = true;
    if (k.startsWith('data-')) {
      this.dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = s;
    }
  }
  removeAttribute(k) {
    this._attrs.delete(k);
    if (k === 'disabled') this.disabled = false;
    if (k === 'hidden') this.hidden = false;
    if (k === 'checked') this.checked = false;
  }
  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode || null;
    }
    return false;
  }
  appendChild(child) {
    if (!child) return child;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  before(child) {
    if (!this.parentNode || !child) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx < 0) return;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this.parentNode;
    this.parentNode.children.splice(idx, 0, child);
  }
  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480 };
  }
  getContext() { return this._ctx || new Soft2DContext(this); }
  toDataURL() {
    return `data:image/png;base64,${encodePngBase64(this._pixels, this._width, this._height)}`;
  }
  toBlob(cb) {
    const bytes = encodePngBytes(this._pixels, this._width, this._height);
    cb(new Blob([bytes], { type: 'image/png' }));
  }
  addEventListener(type, fn, capture = false) {
    addTypedListener(this._listeners, type, fn, capture);
  }
  removeEventListener(type, fn, capture = false) {
    removeTypedListener(this._listeners, type, fn, capture);
  }
  dispatchEvent(ev) {
    const event = {
      bubbles: false,
      defaultPrevented: false,
      _stopped: false,
      _stoppedImmediate: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this._stopped = true; },
      stopImmediatePropagation() { this._stopped = true; this._stoppedImmediate = true; },
      ...ev,
      target: ev.target || this,
    };

    // Build full W3C ancestor chain: window -> document -> ancestors -> target
    const ancestors = [];
    let cur = this;
    while (cur) {
      ancestors.unshift(cur);
      cur = cur.parentNode || null;
    }
    const doc = this.ownerDocument;
    const win = doc && doc._defaultView;

    // 1. Capture phase (window -> document -> ancestors above target)
    if (win) {
      invokeListeners(win._listeners, event.type, event, true);
      if (event._stopped) return !event.defaultPrevented;
    }
    if (doc) {
      invokeListeners(doc._listeners, event.type, event, true);
      if (event._stopped) return !event.defaultPrevented;
    }
    for (let i = 0; i < ancestors.length - 1; i += 1) {
      invokeListeners(ancestors[i]._listeners, event.type, event, true);
      if (event._stopped) return !event.defaultPrevented;
    }

    // 2. Target phase
    invokeListeners(this._listeners, event.type, event, true);
    if (!event._stoppedImmediate) {
      invokeListeners(this._listeners, event.type, event, false);
    }
    if (event._stopped || !event.bubbles) return !event.defaultPrevented;

    // 3. Bubble phase
    for (let i = ancestors.length - 2; i >= 0; i -= 1) {
      invokeListeners(ancestors[i]._listeners, event.type, event, false);
      if (event._stopped) return !event.defaultPrevented;
    }
    if (doc) {
      invokeListeners(doc._listeners, event.type, event, false);
      if (event._stopped) return !event.defaultPrevented;
    }
    if (win) {
      invokeListeners(win._listeners, event.type, event, false);
    }
    return !event.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', bubbles: true });
  }
  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
    this.dispatchEvent({ type: 'focus', bubbles: false });
    this.dispatchEvent({ type: 'focusin', bubbles: true });
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (matchesSimple(ch, sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) {
    let cur = this;
    while (cur) {
      if (matchesSimple(cur, sel)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    body: null,
    head: null,
    documentElement: null,
    activeElement: null,
    hidden: false,
    _defaultView: null,
    _listeners: new Map(),
    createElement(tag) { return new MockElement(tag, doc); },
    createElementNS(_ns, tag) { return new MockElement(tag, doc); },
    getElementById(id) { return doc.body.querySelector(`#${id}`); },
    querySelector(sel) { return doc.body.querySelector(sel); },
    querySelectorAll(sel) { return doc.body.querySelectorAll(sel); },
    addEventListener(type, fn, capture = false) {
      addTypedListener(doc._listeners, type, fn, capture);
    },
    removeEventListener(type, fn, capture = false) {
      removeTypedListener(doc._listeners, type, fn, capture);
    },
  };
  doc.documentElement = new MockElement('html', doc);
  doc.head = new MockElement('head', doc);
  doc.body = new MockElement('body', doc);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);

  const bodyMatch = html.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  const bodyHtml = bodyMatch ? bodyMatch[1] : html;
  const cleaned = bodyHtml
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<script[\s\S]*?<\/script>/gi, '');
  const voidTags = new Set([
    'input', 'img', 'br', 'hr', 'meta', 'link',
    'path', 'circle', 'rect', 'line', 'polyline', 'polygon',
  ]);
  const stack = [doc.body];
  const tokenRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(cleaned)) !== null) {
    if (m[4] !== undefined) {
      const txt = m[4].replace(/\s+/g, ' ').trim();
      if (txt) stack[stack.length - 1]._textContent += txt;
      continue;
    }
    const closing = m[1] === '/';
    const tag = m[2].toLowerCase();
    const rawAttrs = m[3] || '';
    if (closing) {
      for (let i = stack.length - 1; i >= 1; i -= 1) {
        if (stack[i].tagName === tag.toUpperCase()) {
          stack.length = i;
          break;
        }
      }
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

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await Promise.resolve();
  }
}

async function withMockApp(opts = {}, fn) {
  const {
    canvasW = 64,
    canvasH = 64,
    initialView = WORKSPACE_VIEWS.EDITOR,
    autoSaveDebounceMs = 0,
    pngDownloadImpl = null,
    zipDownloadImpl = null,
    downloadImpl = null,
  } = opts;

  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);
  const storageMap = new Map();
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
    _listeners: new Map(),
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, fnListener, capture = false) {
      addTypedListener(win._listeners, type, fnListener, capture);
    },
    removeEventListener(type, fnListener, capture = false) {
      removeTypedListener(win._listeners, type, fnListener, capture);
    },
    dispatchEvent(ev) {
      const event = {
        bubbles: false,
        defaultPrevented: false,
        _stopped: false,
        _stoppedImmediate: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this._stopped = true; },
        stopImmediatePropagation() { this._stopped = true; this._stoppedImmediate = true; },
        ...ev,
        target: ev.target || doc.body,
      };
      invokeListeners(win._listeners, event.type, event, true);
      if (!event._stopped) {
        invokeListeners(win._listeners, event.type, event, false);
      }
      return !event.defaultPrevented;
    },
    matchMedia() { return { matches: false, addEventListener() {}, removeEventListener() {} }; },
  };
  doc._defaultView = win;

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    localStorage: globalThis.localStorage,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    createImageBitmap: globalThis.createImageBitmap,
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.localStorage = win.localStorage;
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;

  const libraryStore = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter(),
  });

  const downloads = { pngs: [], zips: [], projects: [] };
  const app = createAssetInkApp(doc, {
    libraryStore,
    initialView,
    autoSaveDebounceMs,
    decodePng: decodeBase64PngForTest,
    downloadImpl:
      downloadImpl ||
      ((jsonText, filename) => {
        downloads.projects.push({ jsonText, filename });
      }),
    editorOptions: {
      autoStartAutoPreview: false,
      decodePng: decodeBase64PngForTest,
    },
    exportOptions: {
      pngDownloadImpl:
        pngDownloadImpl ||
        ((blob, filename, meta) => {
          downloads.pngs.push({ blob, filename, meta });
        }),
      zipDownloadImpl:
        zipDownloadImpl ||
        ((blob, filename, meta) => {
          downloads.zips.push({ blob, filename, meta });
        }),
    },
  });
  app.engine.newDocument(canvasW, canvasH);
  try {
    await fn({ app, doc, win, libraryStore, downloads });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function makeSolidCanvas(doc, w, h, color, rect = null) {
  const cv = doc.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = color;
  if (rect) {
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
  } else {
    ctx.fillRect(0, 0, w, h);
  }
  return cv;
}

function paintLayer(app, layerId, color, rect = { x: 2, y: 2, w: 12, h: 12 }, maskIndex = 1) {
  const layer = app.layerStore.getLayer(layerId);
  layer.drawingCtx.fillStyle = color;
  layer.drawingCtx.fillRect(rect.x, rect.y, rect.w, rect.h);
  for (let y = rect.y; y < rect.y + rect.h; y += 1) {
    for (let x = rect.x; x < rect.x + rect.w; x += 1) {
      layer.semanticMask.data[y * app.layerStore.width + x] = maskIndex;
    }
  }
  app.layerStore.incrementEditRevision(layerId);
  return layer;
}

function getPx(canvas, x, y) {
  const idx = (y * canvas.width + x) * 4;
  return Array.from(canvas._pixels.slice(idx, idx + 4));
}

function getLayerItemEl(doc, layerId) {
  return doc
    .getElementById('layers-list')
    .querySelectorAll('.layer-item')
    .find((el) => el.dataset.layerId === layerId);
}

// =============================================================================
// AC 1: Remove PV badge (`.layer-pv-badge` / `Preview Active`) & keep #351 intact
// =============================================================================

test('AC1: PV badge and Preview Active tooltip are completely removed while Generate, +, and topbar ✓/× remain intact', async () => {
  const css = fs.readFileSync(STYLES_CSS_PATH, 'utf8');
  assert.equal(css.includes('.layer-pv-badge'), false, 'Dead .layer-pv-badge CSS must be removed');

  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    const pv1 = makeSolidCanvas(doc, 64, 64, '#22C55E');
    const pv2 = makeSolidCanvas(doc, 64, 64, '#A855F7');

    assert.equal(engine.applyLayerPreview(l1.id, l1.editRevision, pv1, { requestId: 'p1' }).accepted, true);
    assert.equal(engine.applyLayerPreview(l2.id, l2.editRevision, pv2, { requestId: 'p2' }).accepted, true);

    const layersPanel = doc.getElementById('layers-panel');
    assert.equal(layersPanel.querySelector('.layer-pv-badge'), null, 'No .layer-pv-badge in Layers panel');
    assert.equal(layersPanel.textContent.includes('PV'), false, 'No PV badge text in Layers panel');
    assert.equal(
      layersPanel.querySelectorAll('[data-tooltip-title="Preview Active"]').length,
      0,
      'No Preview Active tooltip in Layers panel'
    );

    // Keep Generate toggle, + add-layer button, and topbar ✓ / × intact
    assert.ok(doc.getElementById('btn-layer-add'), '+ Add Layer button stays intact');
    assert.equal(
      layersPanel.querySelectorAll('.layer-auto-toggle').length,
      2,
      'Generate toggles remain intact for every layer'
    );
    assert.ok(doc.getElementById('btn-rasterize'), 'Topbar ✓ button remains intact');
    assert.ok(doc.getElementById('btn-clear-previews'), 'Topbar × button remains intact');
    assert.equal(doc.getElementById('btn-clear-previews').disabled, false);
  });
});

// =============================================================================
// AC 2: Triggers ONLY when actionable, blocks background, never interrupts excluded actions
// =============================================================================

test('AC2: Guard triggers ONLY for actionable unconfirmed results, blocks background interaction, and never interrupts excluded actions', async () => {
  await withMockApp({}, async ({ app, doc, win }) => {
    const { engine, layerStore, manualFinish, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    engine.setActiveLayer(l1.id);

    // 1. No preview -> switching layer must NOT open dialog
    getLayerItemEl(doc, l2.id).click();
    assert.equal(guard.isOpen(), false);
    assert.equal(layerStore.activeLayerId, l2.id);

    // 2. Generating with NO result yet (manualFinish.activeRequest set, candidate === null) -> NO dialog
    manualFinish.activeRequest = {
      requestId: 'finish-in-flight',
      layerId: l2.id,
      baseEditRevision: l2.editRevision,
      scope: FINISH_SCOPES.WHOLE,
    };
    assert.equal(guard.hasActionableUnconfirmed([l2.id]), false);
    getLayerItemEl(doc, l1.id).click();
    assert.equal(guard.isOpen(), false);
    assert.equal(layerStore.activeLayerId, l1.id);
    manualFinish.activeRequest = null;

    // 3. Mid-stroke progressive streaming preview -> NOT actionable, NO dialog
    const streamCanvas = makeSolidCanvas(doc, 64, 64, '#F59E0B');
    engine.applyLayerPreview(l1.id, l1.editRevision, streamCanvas, {
      requestId: 'stream-1',
      phase: STREAM_PHASES.STROKE_STREAM,
      progressive: true,
    });
    assert.equal(guard.hasActionableUnconfirmed([l1.id]), false);
    getLayerItemEl(doc, l2.id).click();
    assert.equal(guard.isOpen(), false);
    assert.equal(layerStore.activeLayerId, l2.id);
    engine.clearLayerPreview(l1.id);

    // 4. Fresh auto-preview on active Layer 2 -> triggers modal with exact copy & ARIA
    const pv2 = makeSolidCanvas(doc, 64, 64, '#10B981');
    engine.applyLayerPreview(l2.id, l2.editRevision, pv2, { requestId: 'pv-2' });
    assert.equal(guard.hasActionableUnconfirmed([l2.id]), true);

    // Excluded actions MUST NEVER trigger the guard dialog:
    engine.zoomIn();
    engine.setTool('eraser');
    app.setStudioTab('layers', { openSidebar: true });
    await app.projectSession.flushAutoSave({ trigger: 'debounce' });
    app.connectionManager.disconnect();
    assert.equal(guard.isOpen(), false, 'Excluded actions must never open guard dialog');

    // Explicit topbar × clears preview directly WITHOUT opening guard dialog
    doc.getElementById('btn-clear-previews').click();
    assert.equal(guard.isOpen(), false, 'Explicit topbar × must never open guard dialog');
    assert.equal(guard.hasActionableUnconfirmed([l2.id]), false);

    // After explicit discard, switching layer must NOT prompt
    getLayerItemEl(doc, l1.id).click();
    assert.equal(guard.isOpen(), false);
    assert.equal(layerStore.activeLayerId, l1.id);

    // Now attach fresh preview on Layer 1 and trigger dialog to test background blocking
    const pv1 = makeSolidCanvas(doc, 64, 64, '#22C55E');
    engine.applyLayerPreview(l1.id, l1.editRevision, pv1, { requestId: 'pv-1' });
    getLayerItemEl(doc, l2.id).click();
    await flushMicrotasks();

    assert.equal(guard.isOpen(), true);
    assert.equal(guard.dialogEl.getAttribute('role'), 'dialog');
    assert.equal(guard.dialogEl.getAttribute('aria-modal'), 'true');
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    assert.equal(guard.applyBtn.textContent, 'Apply');
    assert.equal(guard.discardBtn.textContent, 'Discard');
    assert.equal(doc.getElementById('app').inert, true, 'Background #app must be inert while open');

    // Background pointer click and keyboard shortcut MUST be blocked while modal is open
    let bgClickReached = false;
    const undoBtn = doc.getElementById('btn-undo');
    undoBtn.addEventListener('click', () => { bgClickReached = true; });
    undoBtn.dispatchEvent({ type: 'click', bubbles: true });
    assert.equal(bgClickReached, false, 'Background pointer clicks must be blocked while modal is open');

    const prevTool = engine.tool;
    win.dispatchEvent({ type: 'keydown', key: 'b', code: 'KeyB', target: doc.body });
    assert.equal(engine.tool, prevTool, 'Background keyboard shortcuts must be blocked while modal is open');

    // Pressing Escape cancels cleanly and restores background interactivity
    win.dispatchEvent({ type: 'keydown', key: 'Escape', code: 'Escape', target: guard.dialogEl });
    await flushMicrotasks();
    assert.equal(guard.isOpen(), false);
    assert.equal(doc.getElementById('app').inert, false);
    assert.equal(layerStore.activeLayerId, l1.id, 'Cancel keeps original active layer');
    assert.equal(layerStore.hasFreshPreview(l1.id), true, 'Cancel preserves preview');
  });
});

// =============================================================================
// AC 3: Apply / Discard / Cancel & Apply-failure behavior + run-once contract
// =============================================================================

test('AC3: Cancel and Apply failure stay on original layer and preserve preview; Apply/Discard run action ONCE', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const pv1 = makeSolidCanvas(doc, 64, 64, '#22C55E');
    engine.applyLayerPreview(l1.id, l1.editRevision, pv1, { requestId: 'pv-1' });
    engine.setActiveLayer(l1.id);

    // 1. Cancel via Close (×) button
    let actionCalls = 0;
    const cancelPromise = guard.guardLayerSwitch('layer_02', () => {
      actionCalls += 1;
      return engine.setActiveLayer('layer_02');
    });
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.closeBtn.click();
    const cancelRes = await cancelPromise;
    assert.equal(cancelRes.ok, false);
    assert.equal(cancelRes.status, 'cancelled');
    assert.equal(actionCalls, 0);
    assert.equal(layerStore.activeLayerId, 'layer_01');
    assert.equal(layerStore.hasFreshPreview('layer_01'), true);

    // 2. Apply failure preserves preview & stays on original layer
    const origCommit = engine.commitLayerGeneration.bind(engine);
    engine.commitLayerGeneration = () => ({ ok: false, reason: 'simulated_commit_error' });
    const failPromise = guard.guardLayerSwitch('layer_02', () => {
      actionCalls += 1;
      return engine.setActiveLayer('layer_02');
    });
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.applyBtn.click();
    const failRes = await failPromise;
    engine.commitLayerGeneration = origCommit;

    assert.equal(failRes.ok, false);
    assert.equal(failRes.status, 'apply_failed');
    assert.equal(actionCalls, 0, 'Action must NOT run when Apply fails');
    assert.equal(layerStore.activeLayerId, 'layer_01', 'Stay on original layer on Apply failure');
    assert.equal(layerStore.hasFreshPreview('layer_01'), true, 'Preview preserved on Apply failure');

    // 3. Apply success runs requested action ONCE
    const okPromise = guard.guardLayerSwitch('layer_02', () => {
      actionCalls += 1;
      return engine.setActiveLayer('layer_02');
    });
    await flushMicrotasks();
    guard.applyBtn.click();
    const okRes = await okPromise;
    assert.equal(okRes.ok, true);
    assert.equal(actionCalls, 1, 'Action must run EXACTLY ONCE after Apply succeeds');
    assert.equal(layerStore.activeLayerId, 'layer_02');
    assert.equal(layerStore.hasFreshPreview('layer_01'), false);
    assert.deepEqual(getPx(l1.committedCanvas, 5, 5), [34, 197, 94, 255]);
  });
});

// =============================================================================
// AC 4: 1-step Undo after Apply + Lasso-scoped finish + Discard safety
// =============================================================================

test('AC4: Apply is 1-step Undoable, lasso finish commits ONLY inside lasso, and Discard leaves original art/mask/other previews untouched', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, manualFinish, history, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444', { x: 0, y: 0, w: 64, h: 64 }, 2);
    const l2 = paintLayer(app, 'layer_02', '#3B82F6', { x: 0, y: 0, w: 64, h: 64 }, 3);

    // Attach independent preview on Layer 2 to verify Discard on Layer 1 doesn't touch Layer 2
    const pv2 = makeSolidCanvas(doc, 64, 64, '#A855F7');
    engine.applyLayerPreview(l2.id, l2.editRevision, pv2, { requestId: 'pv-l2' });

    // Attach lasso manual finish candidate on Layer 1 (lasso covers ONLY x=32..63, y=0..63)
    engine.setActiveLayer(l1.id);
    const { canvas: lassoMask } = rasterizePolygonToBinaryMask(
      [
        { x: 32, y: 0 },
        { x: 64, y: 0 },
        { x: 64, y: 64 },
        { x: 32, y: 64 },
      ],
      64,
      64,
      { createCanvas: (w, h) => makeSolidCanvas(doc, w, h, '#000000', { x: 0, y: 0, w: 0, h: 0 }) }
    );
    const finishCandidateCanvas = makeSolidCanvas(doc, 64, 64, '#22C55E');
    manualFinish.candidate = {
      requestId: 'finish-lasso-1',
      layerId: l1.id,
      baseEditRevision: l1.editRevision,
      documentEpoch: layerStore.documentEpoch,
      connectionEpoch: app.connectionManager.getConnectionEpoch(),
      scope: FINISH_SCOPES.LASSO,
      regionMaskCanvas: lassoMask,
      width: 64,
      height: 64,
      candidateCanvas: finishCandidateCanvas,
      maskedPreviewCanvas: finishCandidateCanvas,
      stale: false,
      staleReason: null,
    };

    const l1DrawingBefore = l1.drawingCanvas._pixels.slice();
    const l1CommittedBefore = l1.committedCanvas._pixels.slice();
    const l1MaskBefore = l1.semanticMask.data.slice();
    const undoBefore = history.undoCount;

    // Apply via guard on layer switch
    const switchPromise = guard.guardLayerSwitch(l2.id, () => engine.setActiveLayer(l2.id));
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    guard.applyBtn.click();
    const res = await switchPromise;
    assert.equal(res.ok, true);
    assert.equal(layerStore.activeLayerId, l2.id);
    assert.equal(manualFinish.candidate, null, 'Manual finish candidate cleared after Apply');

    // Inside lasso (x=40, y=10) committed green; outside lasso (x=4, y=10) untouched red!
    assert.deepEqual(getPx(l1.committedCanvas, 40, 10), [34, 197, 94, 255], 'Inside lasso committed');
    assert.deepEqual(getPx(l1.drawingCanvas, 40, 10), [0, 0, 0, 0], 'Drawing cleared inside lasso');
    assert.deepEqual(getPx(l1.drawingCanvas, 4, 10), [239, 68, 68, 255], 'Outside lasso drawing untouched');
    assert.deepEqual(getPx(l1.committedCanvas, 4, 10), [0, 0, 0, 0], 'Outside lasso committed untouched');
    assert.equal(layerStore.hasFreshPreview(l2.id), true, 'Layer 2 preview untouched');

    // 1-step Undo restores Layer 1 drawing & committed pixels byte-for-byte
    assert.equal(history.undoCount, undoBefore + 1);
    engine.undo();
    assert.deepEqual(l1.drawingCanvas._pixels, l1DrawingBefore);
    assert.deepEqual(l1.committedCanvas._pixels, l1CommittedBefore);
    assert.deepEqual(l1.semanticMask.data, l1MaskBefore);

    // Redo re-applies cleanly
    engine.redo();
    assert.deepEqual(getPx(l1.committedCanvas, 40, 10), [34, 197, 94, 255]);

    // Now test Discard safety on Layer 2 while Layer 1 has its own fresh preview
    const pv1After = makeSolidCanvas(doc, 64, 64, '#EAB308');
    engine.applyLayerPreview(l1.id, l1.editRevision, pv1After, { requestId: 'pv-l1-after' });
    const l2DrawingBefore = l2.drawingCanvas._pixels.slice();
    const l2CommittedBefore = l2.committedCanvas._pixels.slice();
    const l2MaskBefore = l2.semanticMask.data.slice();
    const l2RevBefore = l2.editRevision;
    const undoBeforeDiscard = history.undoCount;

    const discardSwitch = guard.guardLayerSwitch(l1.id, () => engine.setActiveLayer(l1.id));
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 2?');
    guard.discardBtn.click();
    const discardRes = await discardSwitch;
    assert.equal(discardRes.ok, true);
    assert.equal(layerStore.hasFreshPreview(l2.id), false);
    assert.deepEqual(l2.drawingCanvas._pixels, l2DrawingBefore, 'Discard leaves drawing untouched');
    assert.deepEqual(l2.committedCanvas._pixels, l2CommittedBefore, 'Discard leaves committed untouched');
    assert.deepEqual(l2.semanticMask.data, l2MaskBefore, 'Discard leaves semanticMask untouched');
    assert.equal(l2.editRevision, l2RevBefore, 'Discard does not change editRevision');
    assert.equal(history.undoCount, undoBeforeDiscard, 'Discard does not push Undo history');
    assert.equal(layerStore.hasFreshPreview(l1.id), true, 'Discard does not touch other layers previews');
  });
});

// =============================================================================
// AC 5: Multi-layer individual decisions without bulk-discarding unrelated layers
// =============================================================================

test('AC5: Multi-layer affected sets prompt individually per layer by name; cancelling on step 2 preserves all layers', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer({ name: 'Midground' });
    engine.addLayer({ name: 'Foreground' });
    engine.addLayer({ name: 'Hidden FX' });
    engine.renameLayer('layer_01', 'Background');
    engine.setLayerVisible('layer_04', false);

    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    paintLayer(app, 'layer_02', '#3B82F6'); // clean (no preview)
    const l3 = paintLayer(app, 'layer_03', '#F59E0B');
    const l4 = paintLayer(app, 'layer_04', '#EC4899'); // hidden unrelated layer

    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), { requestId: 'p1' });
    engine.applyLayerPreview(l3.id, l3.editRevision, makeSolidCanvas(doc, 64, 64, '#06B6D4'), { requestId: 'p3' });
    engine.applyLayerPreview(l4.id, l4.editRevision, makeSolidCanvas(doc, 64, 64, '#A855F7'), { requestId: 'p4' });
    engine.setActiveLayer(l1.id);

    // 1. Cancel on step 2 leaves BOTH layer 1 and layer 3 untouched!
    let ran = 0;
    const cancelMidPromise = guard.guardExport([l1.id, 'layer_02', l3.id], () => {
      ran += 1;
    });
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Background?');
    assert.equal(guard.stepEl.textContent, 'Layer 1 of 2 with unconfirmed results');
    guard.applyBtn.click(); // choose Apply for Background
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Foreground?');
    assert.equal(guard.stepEl.textContent, 'Layer 2 of 2 with unconfirmed results');
    guard.closeBtn.click(); // cancel on step 2!
    const cancelMidRes = await cancelMidPromise;

    assert.equal(cancelMidRes.ok, false);
    assert.equal(ran, 0);
    assert.equal(layerStore.hasFreshPreview(l1.id), true, 'Step 1 layer preview preserved when step 2 cancelled');
    assert.equal(layerStore.hasFreshPreview(l3.id), true, 'Step 2 layer preview preserved when step 2 cancelled');
    assert.deepEqual(getPx(l1.committedCanvas, 5, 5), [0, 0, 0, 0], 'Step 1 not prematurely committed');

    // 2. Mixed decisions: Apply Background, Discard Foreground; unrelated Hidden FX untouched!
    const mixedPromise = guard.guardExport([l1.id, 'layer_02', l3.id], () => {
      ran += 1;
    });
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Background?');
    guard.applyBtn.click();
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Foreground?');
    guard.discardBtn.click();
    const mixedRes = await mixedPromise;

    assert.equal(mixedRes.ok, true);
    assert.equal(ran, 1);
    assert.deepEqual(mixedRes.appliedLayerIds, [l1.id]);
    assert.deepEqual(mixedRes.discardedLayerIds, [l3.id]);
    assert.deepEqual(getPx(l1.committedCanvas, 5, 5), [34, 197, 94, 255], 'Background applied');
    assert.deepEqual(getPx(l3.committedCanvas, 5, 5), [0, 0, 0, 0], 'Foreground discarded');
    assert.equal(layerStore.hasFreshPreview(l3.id), false);
    assert.equal(
      layerStore.hasFreshPreview(l4.id),
      true,
      'Unrelated hidden layer preview must NOT be bulk-discarded'
    );
  });
});

// =============================================================================
// AC 6: Frozen snapshot while open + late-response fencing
// =============================================================================

test('AC6: Frozen snapshot prevents mid-dialog swap; late responses after Discard/switch cannot resurrect or leak', async () => {
  await withMockApp({}, async ({ app, doc, libraryStore }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    engine.setActiveLayer(l1.id);

    // 1. Freeze snapshot while dialog is open: late response CANNOT swap reviewed preview
    const reviewedGreen = makeSolidCanvas(doc, 64, 64, '#22C55E');
    const lateSneakYellow = makeSolidCanvas(doc, 64, 64, '#FACC15');
    engine.applyLayerPreview(l1.id, l1.editRevision, reviewedGreen, { requestId: 'pv-reviewed' });

    const applyPromise = guard.guardLayerSwitch(l2.id, () => engine.setActiveLayer(l2.id));
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);

    const midDialogAttempt = engine.applyLayerPreview(l1.id, l1.editRevision, lateSneakYellow, {
      requestId: 'pv-late-while-open',
    });
    assert.equal(midDialogAttempt.accepted, false);
    assert.equal(midDialogAttempt.reason, 'preview_guard_frozen');
    // Even if someone mutated previewCanvas buffer directly, Apply commits the cloned frozen snapshot!
    l1.previewCtx.fillStyle = '#FF00FF';
    l1.previewCtx.fillRect(0, 0, 64, 64);

    guard.applyBtn.click();
    const applyRes = await applyPromise;
    assert.equal(applyRes.ok, true);
    assert.deepEqual(
      getPx(l1.committedCanvas, 5, 5),
      [34, 197, 94, 255],
      'Apply must commit the EXACT frozen reviewed snapshot'
    );

    // 2. Late response after Discard CANNOT resurrect discarded preview (neither direct nor stale fenceEpoch)
    engine.setActiveLayer(l2.id);
    const l2Rev = l2.editRevision;
    const preDiscardFenceEpoch = layerStore.getPreviewFenceEpoch(l2.id);
    engine.applyLayerPreview(l2.id, l2Rev, makeSolidCanvas(doc, 64, 64, '#06B6D4'), {
      requestId: 'pv-l2-initial',
    });

    const discardPromise = guard.guardLayerSwitch(l1.id, () => engine.setActiveLayer(l1.id));
    await flushMicrotasks();
    guard.discardBtn.click();
    await discardPromise;
    assert.equal(layerStore.activeLayerId, l1.id);
    assert.equal(layerStore.hasFreshPreview(l2.id), false);

    // Late response without fenceEpoch for same rev -> REJECTED!
    const lateNoEpoch = engine.applyLayerPreview(l2.id, l2Rev, lateSneakYellow, {
      requestId: 'pv-late-resurrect-1',
    });
    assert.equal(lateNoEpoch.accepted, false);
    assert.equal(lateNoEpoch.reason, 'fenced_after_discard');
    assert.equal(layerStore.hasFreshPreview(l2.id), false, 'Discarded preview must NOT resurrect');
    assert.equal(layerStore.hasFreshPreview(l1.id), false, 'Must NOT leak into destination layer');

    // Late response carrying stale pre-discard fenceEpoch -> REJECTED!
    const lateStaleEpoch = engine.applyLayerPreview(l2.id, l2Rev, lateSneakYellow, {
      requestId: 'pv-late-resurrect-2',
      previewFenceEpoch: preDiscardFenceEpoch,
    });
    assert.equal(lateStaleEpoch.accepted, false);
    assert.equal(lateStaleEpoch.reason, 'fenced_after_discard');

    // New edit on Layer 2 increments editRevision and clears the old discard fence cleanly
    paintLayer(app, l2.id, '#6366F1', { x: 1, y: 1, w: 4, h: 4 });
    const freshAfterEdit = engine.applyLayerPreview(
      l2.id,
      l2.editRevision,
      makeSolidCanvas(doc, 64, 64, '#14B8A6'),
      { requestId: 'pv-l2-fresh-after-edit' }
    );
    assert.equal(freshAfterEdit.accepted, true, 'New edit clears old discard fence');

    // 3. Cross-project fencing with identical layer_01 IDs
    const bundleB = buildBlankProjectBundle({
      width: 64,
      height: 64,
      createCanvas: layerStore._createCanvas,
    });
    const projB = await libraryStore.createProject({
      name: 'Project B',
      projectData: bundleB.projectData,
      thumbnailDataUrl: bundleB.thumbnailDataUrl,
    });
    const oldProjGuard = app.projectSession.createGenerationGuard({
      layerId: 'layer_01',
      editRevision: 0,
      requestId: 'late-from-project-A',
    });

    // Switch to Project B (discarding l2's preview in Project A via guard)
    const switchProjPromise = app.projectSession.requestSwitchProject(projB.id);
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.discardBtn.click();
    const switchProjRes = await switchProjPromise;
    assert.equal(switchProjRes.ok, true);
    assert.equal(app.projectSession.activeProjectId, projB.id);

    // Late response from Project A targeting identical layer_01 -> REJECTED, ZERO cross-project leak!
    const crossLeak = app.projectSession.applyPreviewIfValid({
      ...oldProjGuard,
      previewSource: lateSneakYellow,
    });
    assert.equal(crossLeak.accepted, false);
    assert.equal(layerStore.hasFreshPreview('layer_01'), false);
  });
});

// =============================================================================
// AC 7a: Pathway 1 — Switching active layer (Layers panel + Place Image)
// =============================================================================

test('AC7 (Pathway 1): Layers panel switch and Place Image guard the current active layer before moving', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer();
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    engine.setActiveLayer(l1.id);
    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), {
      requestId: 'pv-switch',
    });

    // Click Layer 2 in Layers panel -> modal prompts for Layer 1 -> Apply switches to Layer 2
    getLayerItemEl(doc, 'layer_02').click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    assert.equal(layerStore.activeLayerId, 'layer_01');
    guard.applyBtn.click();
    await flushMicrotasks();
    assert.equal(layerStore.activeLayerId, 'layer_02');
    assert.deepEqual(getPx(l1.committedCanvas, 5, 5), [34, 197, 94, 255]);

    // Place Image on Layer 2 when Layer 2 has an unconfirmed preview
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    engine.applyLayerPreview(l2.id, l2.editRevision, makeSolidCanvas(doc, 64, 64, '#A855F7'), {
      requestId: 'pv-place',
    });

    const sprite = makeSolidCanvas(doc, 16, 16, '#10B981');
    sprite.close = () => {};
    globalThis.createImageBitmap = async () => sprite;

    const placeInput = doc.getElementById('place-image-file');
    placeInput.files = [{ type: 'image/png', name: 'Hero.png' }];
    placeInput.dispatchEvent({ type: 'change', bubbles: true });
    await flushMicrotasks();

    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 2?');
    assert.equal(engine.hasActiveTransform(), false, 'Placement must not start before confirmation');

    guard.applyBtn.click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), false);
    assert.deepEqual(getPx(l2.committedCanvas, 5, 5), [168, 85, 247, 255], 'Applied before placement');
    assert.equal(engine.hasActiveTransform(), true, 'Placement starts after Apply succeeds');
    engine.cancelTransform();
  });
});

// =============================================================================
// AC 7b: Pathway 2 — Leaving / switching projects (Return to Library, Open, New, Import)
// =============================================================================

test('AC7 (Pathway 2): Return to Library, Open project, New Project, and Import confirm first and save Applied results before switching', async () => {
  await withMockApp({}, async ({ app, doc, libraryStore }) => {
    const { engine, layerStore, projectSession, projectMenu, unconfirmedPreviewGuard: guard } = app;

    // Seed Project A and Project B in the library
    const bundleA = buildBlankProjectBundle({ width: 64, height: 64, createCanvas: layerStore._createCanvas });
    const bundleB = buildBlankProjectBundle({ width: 64, height: 64, createCanvas: layerStore._createCanvas });
    const projA = await libraryStore.createProject({ name: 'Project A', projectData: bundleA.projectData });
    const projB = await libraryStore.createProject({ name: 'Project B', projectData: bundleB.projectData });

    await projectSession.openProject(projA.id);
    assert.equal(projectSession.activeProjectId, projA.id);

    // 1. Return to Library: Apply persists committed pixels to library BEFORE entering Menu!
    const l1A = paintLayer(app, 'layer_01', '#EF4444');
    engine.applyLayerPreview(l1A.id, l1A.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), {
      requestId: 'pv-return-menu',
    });

    const returnPromise = app.returnToProjectMenu();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(projectSession.view, WORKSPACE_VIEWS.EDITOR);
    guard.applyBtn.click();
    const returnRes = await returnPromise;

    assert.equal(returnRes.ok, true);
    assert.equal(projectSession.view, WORKSPACE_VIEWS.MENU);
    const savedA = await libraryStore.getProject(projA.id);
    const decodedSavedA = await decodeBase64PngForTest(
      JSON.parse(savedA.projectJson).layers[0].committed_png_base64
    );
    assert.deepEqual(
      getPx(decodedSavedA, 5, 5),
      [34, 197, 94, 255],
      'Applied result MUST be persisted to Project A before returning to Library'
    );

    // 2. Open another project (Project A -> Project B): Apply persists to Project A BEFORE switching!
    projectSession.returnToEditor();
    const l1A2 = paintLayer(app, 'layer_01', '#EF4444');
    engine.applyLayerPreview(l1A2.id, l1A2.editRevision, makeSolidCanvas(doc, 64, 64, '#0EA5E9'), {
      requestId: 'pv-open-other',
    });

    const openBPromise = projectMenu.handleOpenProject(projB.id);
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.applyBtn.click();
    const openBRes = await openBPromise;
    assert.equal(openBRes.ok, true);
    assert.equal(projectSession.activeProjectId, projB.id);

    const savedA2 = await libraryStore.getProject(projA.id);
    const decodedSavedA2 = await decodeBase64PngForTest(
      JSON.parse(savedA2.projectJson).layers[0].committed_png_base64
    );
    assert.deepEqual(
      getPx(decodedSavedA2, 5, 5),
      [14, 165, 233, 255],
      'Applied result MUST be saved to Project A before switching to Project B'
    );

    // 3. New Project: Cancel stays on Project B; Apply saves Project B and opens New Project!
    const l1B = paintLayer(app, 'layer_01', '#F97316');
    engine.applyLayerPreview(l1B.id, l1B.editRevision, makeSolidCanvas(doc, 64, 64, '#A855F7'), {
      requestId: 'pv-new-proj',
    });

    const bundleC = buildBlankProjectBundle({ width: 64, height: 64, createCanvas: layerStore._createCanvas });
    const cancelNewPromise = projectSession.createAndOpenProject({
      name: 'Project C',
      projectData: bundleC.projectData,
    });
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.closeBtn.click();
    const cancelNewRes = await cancelNewPromise;
    assert.equal(cancelNewRes.ok, false);
    assert.equal(cancelNewRes.cancelled, true);
    assert.equal(projectSession.activeProjectId, projB.id);
    assert.equal(layerStore.hasFreshPreview('layer_01'), true);

    const okNewPromise = projectSession.createAndOpenProject({
      name: 'Project C',
      projectData: bundleC.projectData,
    });
    await flushMicrotasks();
    guard.applyBtn.click();
    const okNewRes = await okNewPromise;
    assert.equal(okNewRes.ok, true);
    assert.equal(projectSession.activeProjectName, 'Project C');
    const savedB = await libraryStore.getProject(projB.id);
    const decodedSavedB = await decodeBase64PngForTest(
      JSON.parse(savedB.projectJson).layers[0].committed_png_base64
    );
    assert.deepEqual(
      getPx(decodedSavedB, 5, 5),
      [168, 85, 247, 255],
      'Applied result MUST be saved to Project B before opening New Project'
    );

    // 4. Import project: prompts before importing when active project has unconfirmed preview
    const l1C = paintLayer(app, 'layer_01', '#14B8A6');
    engine.applyLayerPreview(l1C.id, l1C.editRevision, makeSolidCanvas(doc, 64, 64, '#EC4899'), {
      requestId: 'pv-import',
    });
    const importJson = serializeProjectToJson(app);
    const importPromise = projectMenu.handleImportFile(importJson, { name: 'Imported.assetink.json' });
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.applyBtn.click();
    const importRes = await importPromise;
    assert.equal(importRes.ok, true);
    const savedC = await libraryStore.getProject(okNewRes.projectId);
    const decodedSavedC = await decodeBase64PngForTest(
      JSON.parse(savedC.projectJson).layers[0].committed_png_base64
    );
    assert.deepEqual(getPx(decodedSavedC, 5, 5), [236, 72, 153, 255]);
  });
});

// =============================================================================
// AC 7c: Pathway 3 — Exporting PNG (Composite & Individual) and Project (.assetink.json)
// =============================================================================

test('AC7 (Pathway 3): Exporting PNG (Composite & Individual) and Project prompts immediately before export and includes Applied results', async () => {
  await withMockApp({}, async ({ app, doc, downloads }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer({ name: 'Layer 2' });
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), {
      requestId: 'pv-exp-1',
    });
    engine.applyLayerPreview(l2.id, l2.editRevision, makeSolidCanvas(doc, 64, 64, '#A855F7'), {
      requestId: 'pv-exp-2',
    });

    // 1. Individual Layer PNG export targeting ONLY Layer 1:
    //    prompts ONLY Layer 1, includes Applied green pixels in PNG, leaves Layer 2 preview intact!
    doc.getElementById('export-target-individual').click();
    engine.setActiveLayer(l1.id);
    // Ensure only layer_01 is selected in the export checklist
    const checkboxes = doc.getElementById('export-layer-list').querySelectorAll('.export-layer-checkbox');
    for (const cb of checkboxes) {
      const want = cb.dataset.layerId === l1.id;
      if (cb.checked !== want) {
        cb.checked = want;
        cb.dispatchEvent({ type: 'change', bubbles: true });
      }
    }

    const exportBtn = doc.getElementById('btn-final-render');
    exportBtn.click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    guard.applyBtn.click();
    await flushMicrotasks(20);

    assert.equal(downloads.pngs.length, 1, 'Individual PNG export ran once');
    const pngBytes1 = new Uint8Array(await downloads.pngs[0].blob.arrayBuffer());
    const decodedPng1 = decodePngBytesToCanvas(pngBytes1);
    assert.deepEqual(
      getPx(decodedPng1, 5, 5),
      [34, 197, 94, 255],
      'Exported PNG MUST include Applied result'
    );
    assert.equal(
      layerStore.hasFreshPreview(l2.id),
      true,
      'Unselected Layer 2 preview must remain untouched'
    );

    // 2. Composite PNG export when Layer 2 has unconfirmed preview: Apply includes purple in composite PNG
    doc.getElementById('export-target-composite').click();
    exportBtn.click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 2?');
    guard.applyBtn.click();
    await flushMicrotasks(20);

    assert.equal(downloads.pngs.length, 2, 'Composite PNG export ran once');
    const pngBytes2 = new Uint8Array(await downloads.pngs[1].blob.arrayBuffer());
    const decodedPng2 = decodePngBytesToCanvas(pngBytes2);
    assert.deepEqual(
      getPx(decodedPng2, 5, 5),
      [168, 85, 247, 255],
      'Composite PNG MUST include Applied Layer 2 result'
    );

    // 3. Export Project (.assetink.json) when Layer 1 has unconfirmed preview: Apply includes result in JSON!
    paintLayer(app, l1.id, '#EF4444');
    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#0EA5E9'), {
      requestId: 'pv-exp-proj',
    });

    const backupPromise = app.exportActiveProjectBackup();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    guard.applyBtn.click();
    await backupPromise;

    assert.equal(downloads.projects.length, 1);
    const parsedProj = JSON.parse(downloads.projects[0].jsonText);
    const decodedProjL1 = await decodeBase64PngForTest(parsedProj.layers[0].committed_png_base64);
    assert.deepEqual(
      getPx(decodedProjL1, 5, 5),
      [14, 165, 233, 255],
      'Exported .assetink.json MUST include Applied result'
    );
  });
});

// =============================================================================
// AC 7d: Pathway 4 — Deleting or resetting a layer (Apply does NOT count as consent to delete!)
// =============================================================================

test('AC7 (Pathway 4): Layer delete requires explicit consent after Apply; Discard deletes once; reset prompts per affected layer', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer({ name: 'Layer 2' });
    engine.addLayer({ name: 'Layer 3' });

    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    const l2 = paintLayer(app, 'layer_02', '#3B82F6');
    const l3 = paintLayer(app, 'layer_03', '#F59E0B');

    engine.applyLayerPreview(l2.id, l2.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), {
      requestId: 'pv-del-2',
    });
    engine.applyLayerPreview(l3.id, l3.editRevision, makeSolidCanvas(doc, 64, 64, '#A855F7'), {
      requestId: 'pv-del-3',
    });

    // 1. Delete Layer 2 -> Cancel keeps Layer 2 and its preview
    getLayerItemEl(doc, l2.id).querySelector('.layer-del-btn').click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 2?');
    guard.closeBtn.click();
    await flushMicrotasks();
    assert.ok(layerStore.getLayer(l2.id), 'Cancel must NOT delete layer');
    assert.equal(layerStore.hasFreshPreview(l2.id), true);

    // 2. Delete Layer 2 -> Apply commits result, then prompts `Delete Layer 2?` ->
    //    Aborting delete keeps Layer 2 WITH Applied pixels (Apply != consent to delete!)
    getLayerItemEl(doc, l2.id).querySelector('.layer-del-btn').click();
    await flushMicrotasks();
    guard.applyBtn.click();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true, 'Must prompt explicit delete confirmation after Apply');
    assert.equal(guard.titleEl.textContent, 'Delete Layer 2?');
    guard.discardBtn.click(); // "Cancel" on delete confirmation
    await flushMicrotasks();

    assert.equal(guard.isOpen(), false);
    assert.ok(layerStore.getLayer(l2.id), 'Aborting delete after Apply must NOT delete the layer');
    assert.deepEqual(
      getPx(l2.committedCanvas, 5, 5),
      [34, 197, 94, 255],
      'Applied result remains committed on Layer 2 after aborting delete'
    );
    assert.equal(layerStore.hasFreshPreview(l3.id), true, 'Unrelated Layer 3 preview untouched');

    // 3. Delete Layer 3 -> Discard deletes Layer 3 immediately ONCE without touching Layer 1/2
    getLayerItemEl(doc, l3.id).querySelector('.layer-del-btn').click();
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 3?');
    guard.discardBtn.click();
    await flushMicrotasks();
    assert.equal(layerStore.getLayer(l3.id), null, 'Discard deletes Layer 3 once');
    assert.equal(layerStore.layers.length, 2);

    // 4. Delete Layer 2 -> Apply + confirm Delete deletes Layer 2, and Undo restores Layer 2 with Applied pixels!
    paintLayer(app, l2.id, '#3B82F6');
    engine.applyLayerPreview(l2.id, l2.editRevision, makeSolidCanvas(doc, 64, 64, '#EC4899'), {
      requestId: 'pv-del-2b',
    });
    getLayerItemEl(doc, l2.id).querySelector('.layer-del-btn').click();
    await flushMicrotasks();
    guard.applyBtn.click();
    await flushMicrotasks();
    assert.equal(guard.titleEl.textContent, 'Delete Layer 2?');
    guard.applyBtn.click(); // "Delete Layer" confirm
    await flushMicrotasks();
    assert.equal(layerStore.getLayer(l2.id), null, 'Confirmed delete removes Layer 2');
    engine.undo(); // Undo delete -> Layer 2 restored WITH Applied pink pixels!
    const restoredL2 = layerStore.getLayer(l2.id);
    assert.ok(restoredL2);
    assert.deepEqual(getPx(restoredL2.committedCanvas, 5, 5), [236, 72, 153, 255]);

    // 5. Reset active layer (`clearActiveLayerWithGuard`) prompts before wiping preview
    engine.setActiveLayer(l1.id);
    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#10B981'), {
      requestId: 'pv-reset-l1',
    });
    const resetPromise = app.clearActiveLayerWithGuard();
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    assert.equal(guard.titleEl.textContent, 'Apply the generated result to Layer 1?');
    guard.discardBtn.click();
    const resetRes = await resetPromise;
    assert.equal(resetRes.ok, true);
    assert.equal(layerStore.hasFreshPreview(l1.id), false);
    assert.deepEqual(getPx(l1.drawingCanvas, 5, 5), [0, 0, 0, 0], 'Layer cleared after Discard');
  });
});

// =============================================================================
// AC 6b: In-flight async AutoPreviewScheduler & ManualFinishController late-response fencing
// =============================================================================

test('AC6b: In-flight async AutoPreviewScheduler and ManualFinishController responses resolving after Discard cannot resurrect previews', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, connectionManager, autoPreview, manualFinish, unconfirmedPreviewGuard: guard } = app;
    engine.addLayer({ name: 'Layer 2' });
    const l1 = paintLayer(app, 'layer_01', '#EF4444');
    layerStore.setLayerAutoPreview(l1.id, true);
    engine.setActiveLayer(l1.id);

    // Attach initial preview so guard will open on layer switch
    engine.applyLayerPreview(l1.id, l1.editRevision, makeSolidCanvas(doc, 64, 64, '#22C55E'), {
      requestId: 'pv-initial',
    });

    // Stub ConnectionManager as generatable with deferred resolution to simulate slow server response
    let resolveAutoJob = null;
    let resolveFinishJob = null;
    connectionManager.isGeneratable = () => true;
    connectionManager.isAutoPreviewPaused = () => false;
    connectionManager.stopGeneration = async () => ({ ok: true, count: 1 });
    connectionManager.submitGeneration = (payload, opts = {}) =>
      new Promise((resolve) => {
        if (opts.trigger === 'auto_preview') {
          resolveAutoJob = () =>
            resolve({
              status: 'completed',
              data: {
                request_id: payload.request_id,
                layer_id: payload.layer_id,
                edit_revision: payload.edit_revision,
                mode: 'preview',
                image_png_base64: encodePngBase64(makeSolidCanvas(doc, 64, 64, '#FACC15')._pixels, 64, 64),
              },
            });
        } else if (opts.trigger === 'manual') {
          resolveFinishJob = () =>
            resolve({
              status: 'completed',
              data: {
                request_id: payload.request_id,
                layer_id: payload.layer_id,
                edit_revision: payload.edit_revision,
                mode: 'finish',
                image_png_base64: encodePngBase64(makeSolidCanvas(doc, 64, 64, '#F97316')._pixels, 64, 64),
              },
            });
        }
      });

    // Start both an in-flight auto-preview AND an in-flight manual finish for Layer 1
    const tickRes = autoPreview.tick({ reason: 'manual_trigger', forceLayers: true });
    assert.equal(tickRes.dispatched.length, 1);
    const finishPromise = manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
    await flushMicrotasks();

    // User switches to Layer 2 and clicks Discard on Layer 1
    const switchPromise = guard.guardLayerSwitch('layer_02', () => engine.setActiveLayer('layer_02'));
    await flushMicrotasks();
    assert.equal(guard.isOpen(), true);
    guard.discardBtn.click();
    await switchPromise;
    assert.equal(layerStore.activeLayerId, 'layer_02');
    assert.equal(layerStore.hasFreshPreview(l1.id), false);

    // Now BOTH late in-flight responses arrive AFTER Discard!
    resolveAutoJob();
    resolveFinishJob();
    const [autoOutcome] = await Promise.all(tickRes.promises);
    const finishOutcome = await finishPromise;

    assert.notEqual(autoOutcome.outcome, 'applied', 'Late auto-preview must NOT apply after Discard');
    assert.notEqual(finishOutcome.status, 'ready', 'Late manual finish must NOT become ready after Discard');
    assert.equal(layerStore.hasFreshPreview(l1.id), false, 'Layer 1 preview must stay discarded');
    assert.equal(layerStore.hasFreshPreview('layer_02'), false, 'Layer 2 must not receive leaked preview');
    assert.equal(manualFinish.candidate, null, 'Manual finish candidate must NOT resurrect after Discard');
  });
});
