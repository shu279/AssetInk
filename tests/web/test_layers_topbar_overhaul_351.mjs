/**
 * Automated verification suite for Issue #351:
 *   1. Topbar Clear Previews (`×` button `#btn-clear-previews` right next to `✓` `#btn-rasterize`).
 *   2. Streamlined Layers panel (no duplicate heading, `+` button below the list, no `Show previews` toggle,
 *      `Generate` label unchecked by default).
 *   3. One initial layer and up to nine new layers with
 *      `autoPreviewEnabled: false` default (both initial & `addLayer()` & `buildBlankProjectBundle()`).
 *   4. Place Image compatibility on 10 pre-created layers (reuses empty unused layer with full
 *      1-step Undo/Redo restoring name/pixels/mask/revision, and hits `max_layers_reached` only
 *      when all 10 layers already have content).
 *   5. Automatic preview visibility (`showPreviews = isConnected && (anyGenerate || pendingFinishCandidate)`),
 *      while standalone `CanvasEngine` keeps `showPreviews === true` by default.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import { CanvasEngine } from '../../web/src/canvas/engine.js';
import { LayerStore } from '../../web/src/canvas/layerStore.js';
import { buildBlankProjectBundle } from '../../web/src/ui/projectMenuView.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

// Minimal real straight-alpha RGBA PNG encoder/decoder for soft canvas round-trip checks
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

function encodePngBase64(pixels, width, height) {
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
  const parts = [PNG_SIG, chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw, { level: 1 })), chunk('IEND', new Uint8Array(0))];
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return Buffer.from(out).toString('base64');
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
    this._tx = 0;
    this._ty = 0;
    this._sx = 1;
    this._sy = 1;
  }
  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      tx: this._tx,
      ty: this._ty,
      sx: this._sx,
      sy: this._sy,
    });
  }
  restore() {
    const s = this._stack.pop();
    if (!s) return;
    this.fillStyle = s.fillStyle;
    this.globalAlpha = s.globalAlpha;
    this.globalCompositeOperation = s.globalCompositeOperation;
    this._tx = s.tx;
    this._ty = s.ty;
    this._sx = s.sx;
    this._sy = s.sy;
  }
  setTransform(a, _b, _c, d, e, f) {
    this._sx = a;
    this._sy = d;
    this._tx = e;
    this._ty = f;
  }
  resetTransform() { this.setTransform(1, 0, 0, 1, 0, 0); }
  translate(x, y) { this._tx += x * this._sx; this._ty += y * this._sy; }
  scale(x, y) { this._sx *= x; this._sy *= y; }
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
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  rect() {}
  arc() {}
  ellipse() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  fill() {}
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
    for (let py = yStart; py < yEnd; py += 1) {
      const sy = Math.min(sh - 1, Math.max(0, Math.floor(((py - dy) / dh) * sh)));
      for (let px = xStart; px < xEnd; px += 1) {
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(((px - dx) / dw) * sw)));
        const si = (sy * sw + sx) * 4;
        if (src[si + 3] === 0) continue;
        const di = (py * cw + px) * 4;
        dst[di] = src[si];
        dst[di + 1] = src[si + 1];
        dst[di + 2] = src[si + 2];
        dst[di + 3] = src[si + 3];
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
    this._listeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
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
    this._width = Math.max(1, Math.trunc(Number(v) || 1));
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
      this._ctx = new Soft2DContext(this);
    }
  }
  get height() { return this._height; }
  set height(v) {
    this._height = Math.max(1, Math.trunc(Number(v) || 1));
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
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
  appendChild(child) {
    if (!child) return child;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  prepend(child) {
    if (!child) return;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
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
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  dispatchEvent(ev) {
    const event = {
      bubbles: false,
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this._stopped = true; },
      stopImmediatePropagation() { this._stopped = true; },
      ...ev,
      target: ev.target || this,
    };
    let cur = this;
    while (cur) {
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of [...set]) {
          fn(event);
          if (event._stopped) break;
        }
      }
      if (!event.bubbles || event._stopped) break;
      cur = cur.parentNode;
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
    _listeners: new Map(),
    createElement(tag) { return new MockElement(tag, doc); },
    createElementNS(_ns, tag) { return new MockElement(tag, doc); },
    getElementById(id) { return doc.body.querySelector(`#${id}`); },
    querySelector(sel) { return doc.body.querySelector(sel); },
    querySelectorAll(sel) { return doc.body.querySelectorAll(sel); },
    addEventListener(type, fn) {
      if (!doc._listeners.has(type)) doc._listeners.set(type, new Set());
      doc._listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) { doc._listeners.get(type)?.delete(fn); },
  };
  doc.documentElement = new MockElement('html', doc);
  doc.head = new MockElement('head', doc);
  doc.body = new MockElement('body', doc);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);

  const bodyMatch = html.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  const bodyHtml = bodyMatch ? bodyMatch[1] : html;
  const cleaned = bodyHtml.replace(/<!--[\s\S]*?-->/g, '').replace(/<script[\s\S]*?<\/script>/gi, '');
  const voidTags = new Set(['input', 'img', 'br', 'hr', 'meta', 'link', 'path', 'circle', 'rect', 'line', 'polyline', 'polygon']);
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

async function withMockApp({ canvasW = 64, canvasH = 64 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);
  const storageMap = new Map();
  const winListeners = new Map();
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, fnListener) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fnListener);
    },
    removeEventListener(type, fnListener) { winListeners.get(type)?.delete(fnListener); },
    matchMedia() { return { matches: false, addEventListener() {}, removeEventListener() {} }; },
  };
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    localStorage: globalThis.localStorage,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.localStorage = win.localStorage;
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;

  const app = createAssetInkApp(doc, {
    editorOptions: { autoStartAutoPreview: false },
  });
  app.engine.newDocument(canvasW, canvasH);
  try {
    await fn({ app, doc, win });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function makeSpriteCanvas(doc, w = 16, h = 16, color = '#22C55E') {
  const cv = doc.createElement('canvas');
  cv.width = w;
  cv.height = h;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(2, 2, w - 4, h - 4);
  return cv;
}

function getPx(canvas, x, y) {
  const idx = (y * canvas.width + x) * 4;
  return Array.from(canvas._pixels.slice(idx, idx + 4));
}

// =============================================================================
// 1. Topbar Clear Previews (`×`) immediately after Rasterize (`✓`)
// =============================================================================

test('Issue #351 (1): Topbar #btn-clear-previews sits right after #btn-rasterize, uses × icon/tooltip, syncs disabled state, and clears all previews non-destructively', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, history } = app;
    const layersPanel = doc.getElementById('layers-panel');
    const topbarSlot = doc.getElementById('topbar-ext-slot');
    const widget = doc.getElementById('editor-topbar-widget');
    const clearBtn = doc.getElementById('btn-clear-previews');

    // Clear Previews moved out of Layers panel into #topbar-ext-slot right after #btn-rasterize
    assert.equal(layersPanel.querySelector('#btn-clear-previews'), null);
    assert.ok(clearBtn);
    assert.equal(clearBtn.parentNode, widget);
    assert.equal(widget.parentNode, topbarSlot);
    assert.deepEqual(
      widget.children.map((c) => c.id),
      [
        'btn-rasterize',
        'btn-clear-previews',
        'btn-regenerate',
        'editor-btn-topbar-pause',
        'editor-btn-topbar-stop',
      ]
    );

    // Exact × SVG paths & tooltip metadata
    const paths = clearBtn.querySelectorAll('path').map((p) => p.getAttribute('d'));
    assert.deepEqual(paths, ['M18 6L6 18', 'M6 6l12 12']);
    assert.equal(clearBtn.getAttribute('data-tooltip-title'), 'Clear Previews');
    assert.equal(
      clearBtn.getAttribute('data-tooltip-desc'),
      'Discard uncommitted preview overlays without affecting artwork'
    );
    assert.equal(clearBtn.getAttribute('aria-label'), 'Clear Previews');
    assert.equal(clearBtn.disabled, true, 'Initially disabled when no layer has preview');

    engine.addLayer();
    engine.addLayer();
    engine.setActiveLayer('layer_01');
    // Paint artwork on Layer 1 and Layer 3, attach previews to BOTH (including non-active Layer 3)
    const l1 = layerStore.getLayer('layer_01');
    const l3 = layerStore.getLayer('layer_03');
    l1.drawingCtx.fillStyle = '#EF4444';
    l1.drawingCtx.fillRect(4, 4, 12, 12);
    layerStore.incrementEditRevision(l1.id);
    l3.drawingCtx.fillStyle = '#3B82F6';
    l3.drawingCtx.fillRect(20, 20, 12, 12);
    layerStore.incrementEditRevision(l3.id);

    const l1PixelsBefore = l1.drawingCanvas._pixels.slice();
    const l3PixelsBefore = l3.drawingCanvas._pixels.slice();
    const l1RevBefore = l1.editRevision;
    const l3RevBefore = l3.editRevision;
    const undoBefore = history.undoCount;

    // Preview on non-active Layer 3 alone enables #btn-clear-previews
    const pv = makeSpriteCanvas(doc, 64, 64, '#A855F7');
    assert.equal(engine.applyLayerPreview(l3.id, l3.editRevision, pv, { requestId: 'pv-3' }).accepted, true);
    assert.equal(clearBtn.disabled, false, 'Enabled when any layer has a preview');

    // Preview on active Layer 1 as well
    assert.equal(engine.applyLayerPreview(l1.id, l1.editRevision, pv, { requestId: 'pv-1' }).accepted, true);
    assert.equal(layerStore.hasFreshPreview(l1.id), true);
    assert.equal(layerStore.hasFreshPreview(l3.id), true);

    // Click Clear Previews -> clears ALL previews without altering artwork, revisions, or Undo history
    clearBtn.click();
    assert.equal(layerStore.hasFreshPreview(l1.id), false);
    assert.equal(layerStore.hasFreshPreview(l3.id), false);
    assert.equal(clearBtn.disabled, true, 'Disabled again after all previews cleared');
    assert.deepEqual(l1.drawingCanvas._pixels, l1PixelsBefore);
    assert.deepEqual(l3.drawingCanvas._pixels, l3PixelsBefore);
    assert.equal(l1.editRevision, l1RevBefore);
    assert.equal(l3.editRevision, l3RevBefore);
    assert.equal(history.undoCount, undoBefore);

    // During Place Image placement, #btn-clear-previews hides alongside Rasterize & Regenerate
    const sprite = makeSpriteCanvas(doc, 16, 16, '#10B981');
    assert.equal(engine.beginImagePlacement(sprite, 'OverlayCheck').ok, true);
    assert.equal(clearBtn.classList.contains('is-hidden'), true);
    engine.cancelTransform();
    assert.equal(clearBtn.classList.contains('is-hidden'), false);
  });
});

// =============================================================================
// 2. Layers Panel Streamlining & Layer Addition (`Generate` default off)
// =============================================================================

test('Issue #351 (2): Layers starts with one layer and adds up to 10 with Generate unchecked by default', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore } = app;
    const panel = doc.getElementById('layers-panel');
    const list = doc.getElementById('layers-list');

    // Removed legacy elements
    assert.equal(panel.querySelector('.panel-title'), null, 'No duplicate Layers sub-heading');
    assert.equal(doc.getElementById('input-show-previews'), null, 'No Show previews checkbox');
    assert.equal(panel.querySelector('.layers-preview-bar'), null, 'No .layers-preview-bar');

    const add = doc.getElementById('btn-layer-add');
    assert.equal(list.children.length, 1);
    assert.equal(layerStore.activeLayerId, 'layer_01');
    for (let i = 2; i <= 10; i += 1) {
      assert.equal(add.disabled, false);
      add.click();
      assert.equal(list.children.length, i);
      assert.equal(list.children[0].dataset.layerId, layerStore.activeLayerId);
    }
    assert.equal(add.disabled, true);
    add.click();
    assert.equal(list.children.length, 10);
    engine.undo();
    assert.equal(list.children.length, 9);
    assert.equal(add.disabled, false);
    engine.redo();
    assert.equal(add.disabled, true);
    const layers = layerStore.getLayers();
    assert.equal(layers.length, 10);
    assert.deepEqual(
      layers.map((l) => l.name),
      ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4', 'Layer 5', 'Layer 6', 'Layer 7', 'Layer 8', 'Layer 9', 'Layer 10']
    );
    assert.equal(layerStore.activeLayerId, 'layer_10');
    assert.ok(layers.every((l) => l.autoPreviewEnabled === false));

    // UI renders top-down (Layer 10 first & active, Layer 1 last) with "Generate" checkbox unchecked
    assert.equal(list.children.length, 10);
    assert.equal(list.children[0].dataset.layerId, 'layer_10');
    assert.equal(list.children[9].dataset.layerId, 'layer_01');
    assert.equal(list.children[0].classList.contains('is-active'), true);

    for (const row of list.children) {
      const toggleLabel = row.querySelector('.layer-auto-toggle');
      assert.ok(toggleLabel);
      assert.equal(toggleLabel.querySelector('span').textContent, 'Generate');
      assert.equal(toggleLabel.querySelector('input').checked, false);
      assert.match(toggleLabel.getAttribute('data-tooltip-desc') || '', /automatic AI preview.*connected/i);
    }

    // Toggling Generate checkbox updates layerStore cleanly
    const l10Cb = list.children[0].querySelector('.layer-auto-toggle').querySelector('input');
    l10Cb.checked = true;
    l10Cb.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(layerStore.getLayer('layer_10').autoPreviewEnabled, true);

    // Deleting a layer and calling addLayer() respects default autoPreviewEnabled: false and explicit true
    assert.equal(engine.deleteLayer('layer_10').ok, true);
    assert.equal(layerStore.getLayers().length, 9);
    assert.equal(add.disabled, false);
    const addedDefault = engine.addLayer({ name: 'Default Off' });
    assert.equal(addedDefault.ok, true);
    assert.equal(addedDefault.layer.autoPreviewEnabled, false);
    assert.equal(engine.deleteLayer(addedDefault.layer.id).ok, true);
    const addedExplicit = engine.addLayer({ name: 'Explicit On', autoPreviewEnabled: true });
    assert.equal(addedExplicit.ok, true);
    assert.equal(addedExplicit.layer.autoPreviewEnabled, true);

    // Blank project bundle also starts with one layer with auto_preview_enabled: false
    const bundle = buildBlankProjectBundle({ width: 64, height: 64 });
    assert.equal(bundle.projectData.layers.length, 1);
    assert.equal(bundle.projectData.layer_seq, 1);
    assert.equal(bundle.projectData.active_layer_id, 'layer_01');
    assert.equal(bundle.projectData.settings.show_previews, false);
    assert.ok(bundle.projectData.layers.every((l) => l.auto_preview_enabled === false));
  });
});

// =============================================================================
// 3. Place Image on 10 Pre-Created Layers (Reuse Empty + Full Undo/Redo + Limit)
// =============================================================================

test('Issue #351 (3): Place Image reuses empty pre-created layers cleanly with exact Undo/Redo and fails max_layers_reached only when all 10 layers have content', async () => {
  await withMockApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore } = app;
    const placeBtn = doc.getElementById('btn-place-image');

    // At capacity, Place Image can still use empty layers.
    for (let i = 1; i < 10; i += 1) engine.addLayer();
    engine.setActiveLayer('layer_01');
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(engine.getState().hasPlaceableLayer, true);
    assert.equal(placeBtn.disabled, false);

    const l1 = layerStore.getLayer('layer_01');
    assert.equal(layerStore.activeLayerId, l1.id);

    // Place 1st image -> reuses Layer 2 (leaving active Layer 1 untouched!)
    const sprite1 = makeSpriteCanvas(doc, 16, 16, '#22C55E');
    assert.equal(engine.beginImagePlacement(sprite1, 'Emerald').ok, true);
    const commit1 = engine.commitTransform();
    assert.equal(commit1.ok, true);
    assert.equal(layerStore.getLayers().length, 10);
    const placed1 = layerStore.getActiveLayer();
    assert.equal(placed1.id, 'layer_02');
    assert.equal(placed1.name, 'Emerald');
    assert.equal(placed1.autoPreviewEnabled, false);
    assert.equal(placed1.editRevision, 1);
    assert.equal(l1.editRevision, 0, 'Original Layer 1 untouched');
    assert.deepEqual(getPx(placed1.drawingCanvas, 32, 32), [34, 197, 94, 255]);
    const placedMat = paletteStore.getActiveMaterial();
    assert.equal(placed1.semanticMask.get(32, 32), placedMat.maskIndex);

    // 1-step Undo restores Layer 2 to exact empty unused state (name, pixels, mask, editRevision=0)
    engine.undo();
    assert.equal(layerStore.activeLayerId, 'layer_01');
    assert.equal(placed1.name, 'Layer 2');
    assert.equal(placed1.editRevision, 0);
    assert.deepEqual(getPx(placed1.drawingCanvas, 32, 32), [0, 0, 0, 0]);
    assert.equal(placed1.semanticMask.get(32, 32), 0);
    assert.equal(layerStore.isLayerEmptyUnused(placed1, { checkPixels: true }), true);
    assert.equal(paletteStore.getMaterial(placedMat.id), null);

    // 1-step Redo restores Emerald on Layer 2 with exact same material id/maskIndex
    engine.redo();
    assert.equal(layerStore.activeLayerId, 'layer_02');
    assert.equal(placed1.name, 'Emerald');
    assert.equal(placed1.autoPreviewEnabled, false);
    assert.deepEqual(getPx(placed1.drawingCanvas, 32, 32), [34, 197, 94, 255]);
    assert.equal(placed1.semanticMask.get(32, 32), placedMat.maskIndex);

    // Fill 8 more layers so ONLY Layer 1 (the active layer) remains empty -> Place Image falls back to active empty layer!
    for (let i = 2; i < 10; i += 1) {
      const l = layerStore.getLayers()[i];
      l.drawingCtx.fillStyle = '#64748B';
      l.drawingCtx.fillRect(0, 0, 4, 4);
      layerStore.incrementEditRevision(l.id);
    }
    engine.setActiveLayer('layer_01');
    assert.equal(placeBtn.disabled, false, 'Still placeable when 1 empty layer remains');
    const spriteLast = makeSpriteCanvas(doc, 16, 16, '#F59E0B');
    assert.equal(engine.beginImagePlacement(spriteLast, 'Final Slot').ok, true);
    assert.equal(engine.commitTransform().ok, true);
    assert.equal(layerStore.getActiveLayer().id, 'layer_01');
    assert.equal(layerStore.getLayer('layer_01').name, 'Final Slot');

    // Now ALL 10 layers have content -> Place Image disabled & rejects max_layers_reached
    assert.equal(engine.getState().hasPlaceableLayer, false);
    assert.equal(placeBtn.disabled, true);
    assert.equal(placeBtn.getAttribute('data-tooltip-disabled-desc'), 'Layer limit reached');
    const overflow = engine.beginImagePlacement(makeSpriteCanvas(doc, 16, 16), 'Overflow');
    assert.equal(overflow.ok, false);
    assert.equal(overflow.reason, 'max_layers_reached');

    // Undo the 10th placement -> Layer 1 becomes empty again -> Place Image re-enables immediately!
    engine.undo();
    assert.equal(layerStore.getLayer('layer_01').name, 'Layer 1');
    assert.equal(layerStore.getLayer('layer_01').editRevision, 0);
    assert.equal(placeBtn.disabled, false);
  });
});

// =============================================================================
// 4. Automatic Preview Visibility (Connected & (Any Generate || Pending Finish))
// =============================================================================

test('Issue #351 (4): Standalone CanvasEngine keeps showPreviews=true while live editor auto-drives showPreviews from connection + Generate + Manual Finish', async () => {
  // 4a. Standalone CanvasEngine without connectionPanel keeps showPreviews === true
  const standaloneDoc = buildMockDocumentFromHtml('<div id="vp"><canvas id="cv"></canvas></div>');
  const savedDoc = globalThis.document;
  const savedImgData = globalThis.ImageData;
  globalThis.document = standaloneDoc;
  globalThis.ImageData = SoftImageData;
  const standaloneEngine = new CanvasEngine({
    displayCanvas: standaloneDoc.getElementById('cv'),
    viewportElement: standaloneDoc.getElementById('vp'),
    width: 64,
    height: 64,
    dprProvider: () => 1,
  });
  try {
    assert.equal(standaloneEngine.showPreviews, true, 'Standalone engine defaults showPreviews=true');
    assert.equal(standaloneEngine.layerStore.getLayers().length, 1);
    assert.ok(standaloneEngine.layerStore.getLayers().every((l) => l.autoPreviewEnabled === false));
  } finally {
    standaloneEngine.destroy();
    if (savedDoc === undefined) delete globalThis.document;
    else globalThis.document = savedDoc;
    if (savedImgData === undefined) delete globalThis.ImageData;
    else globalThis.ImageData = savedImgData;
  }

  // 4b. Live app with connectionPanel mounted enforces connected && (anyGenerate || pendingFinishCandidate)
  await withMockApp({}, async ({ app, doc }) => {
    const { engine, layerStore, connectionManager: manager, manualFinish } = app;

    engine.addLayer();
    engine.addLayer();
    engine.setActiveLayer('layer_01');
    // Starts offline + all Generate unchecked -> showPreviews === false
    assert.equal(manager.isConnected(), false);
    assert.equal(engine.showPreviews, false);

    // Check Generate on Layer 1 while OFFLINE -> still false!
    engine.setLayerAutoPreview('layer_01', true);
    assert.equal(engine.showPreviews, false, 'Offline with Generate checked must keep showPreviews=false');

    // Connect -> automatically turns showPreviews ON!
    manager.connectionState = CONNECTION_STATES.CONNECTED;
    manager._emitState();
    assert.equal(engine.showPreviews, true, 'Connected + Layer 1 Generate checked => showPreviews=true');

    // Check Layer 3 too, then uncheck Layer 1 -> still true because Layer 3 is checked!
    engine.setLayerAutoPreview('layer_03', true);
    engine.setLayerAutoPreview('layer_01', false);
    assert.equal(engine.showPreviews, true, 'Still true while any layer has Generate checked');

    // Delete Layer 3 (the last checked layer) -> automatically turns OFF!
    engine.deleteLayer('layer_03');
    assert.equal(engine.showPreviews, false, 'Deleting last checked layer turns showPreviews=false');

    // Check Layer 2 via UI checkbox -> turns ON; disconnect -> turns OFF; reconnect -> turns ON
    const l2Row = doc.getElementById('layers-list').children.find((r) => r.dataset.layerId === 'layer_02');
    const l2Cb = l2Row.querySelector('.layer-auto-toggle').querySelector('input');
    l2Cb.checked = true;
    l2Cb.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(engine.showPreviews, true);

    manager.connectionState = CONNECTION_STATES.DISCONNECTED;
    manager._emitState();
    assert.equal(engine.showPreviews, false, 'Disconnecting turns showPreviews=false');

    manager.connectionState = CONNECTION_STATES.CONNECTED;
    manager._emitState();
    assert.equal(engine.showPreviews, true, 'Reconnecting restores showPreviews=true');

    // Uncheck Layer 2 -> turns OFF
    engine.setLayerAutoPreview('layer_02', false);
    assert.equal(engine.showPreviews, false);

    // Pending Manual Finish candidate while connected (even with 0 Generate checked) -> turns ON!
    manualFinish.candidate = {
      requestId: 'fin-351',
      layerId: 'layer_01',
      stale: false,
      candidateCanvas: makeSpriteCanvas(doc, 64, 64, '#38BDF8'),
    };
    manualFinish._emitState();
    assert.equal(engine.showPreviews, true, 'Pending non-stale finish candidate while connected => showPreviews=true');

    // Stale or cleared finish candidate -> turns OFF
    manualFinish.candidate = { ...manualFinish.candidate, stale: true };
    manualFinish._emitState();
    assert.equal(engine.showPreviews, false, 'Stale finish candidate turns showPreviews=false');

    manualFinish.candidate = {
      requestId: 'fin-351-b',
      layerId: 'layer_01',
      stale: false,
      candidateCanvas: makeSpriteCanvas(doc, 64, 64, '#38BDF8'),
    };
    manualFinish._emitState();
    assert.equal(engine.showPreviews, true);

    // Disconnecting with pending finish candidate -> turns OFF
    manager.connectionState = CONNECTION_STATES.DISCONNECTED;
    manager._emitState();
    assert.equal(engine.showPreviews, false);

    // Loading a saved project with legacy show_previews:true while offline still honors live rule
    const savedJson = serializeProjectToJson(app);
    const parsed = JSON.parse(savedJson);
    parsed.settings.show_previews = true;
    const decodePng = async () => makeSpriteCanvas(doc, 64, 64, '#000000');
    const loadRes = await loadProjectIntoApp(app, JSON.stringify(parsed), { decodePng });
    assert.equal(loadRes.ok, true);
    assert.equal(engine.showPreviews, false, 'Loaded project re-syncs showPreviews to live offline state');
  });
});

// =============================================================================
// 5. CSS Hygiene & Zero Japanese Runtime Strings
// =============================================================================

test('Issue #351 (5): Dead preview bar CSS removed, #btn-clear-previews[hidden] styled, and 0 Japanese characters in modified web/ files', () => {
  const css = fs.readFileSync(STYLES_CSS_PATH, 'utf8');
  assert.equal(css.includes('.layers-preview-bar'), false, 'Removed obsolete .layers-preview-bar rule');
  assert.match(css, /#btn-clear-previews\[hidden\]/);

  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
  for (const rel of [
    'web/src/canvas/layerStore.js',
    'web/src/canvas/layersPanel.js',
    'web/src/canvas/engine.js',
    'web/src/editor/connectionPanel.js',
    'web/src/editor/index.js',
    'web/src/editor/finalRender.js',
    'web/src/ui/placeImage.js',
    'web/src/ui/projectMenuView.js',
    'web/src/storage/projectStorage.js',
    'web/src/app.js',
    'web/styles.css',
  ]) {
    const content = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    assert.equal(jpRe.test(content), false, `${rel} must contain zero Japanese runtime strings`);
  }
});
