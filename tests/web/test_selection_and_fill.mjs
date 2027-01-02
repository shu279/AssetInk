/**
 * Executable Node.js (v24+) automated verification suite for Issue #71:
 * Rectangular Marquee Selection (`M`), Freehand Lasso (`L`), and
 * Photoshop-Behavior Paint Bucket Tool (`G`).
 *
 * Uses a real pixel-backed RGBA software 2D canvas so every mask, flood-fill,
 * anti-aliased fringe seal, committed+drawing composite boundary, semanticMask tag,
 * and 1-step Undo/Redo is verified at exact pixel level.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_selection_and_fill.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';
import {
  DEFAULT_FILL_TOLERANCE,
  parseHexColor,
  computeFloodFillMask,
} from '../../web/src/canvas/fill.js';
import {
  LassoTool,
  SELECTION_MODES,
  computeMarqueeRect,
  rasterizeRectToBinaryMask,
} from '../../web/src/editor/lassoTool.js';
import { createAssetInkApp } from '../../web/src/app.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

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

  // source-over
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

function pointInPolygonNonZero(px, py, poly) {
  let winding = 0;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
    const x1 = poly[j].x;
    const y1 = poly[j].y;
    const x2 = poly[i].x;
    const y2 = poly[i].y;
    if (y1 <= py) {
      if (y2 > py && (x2 - x1) * (py - y1) - (px - x1) * (y2 - y1) > 0) {
        winding += 1;
      }
    } else if (y2 <= py && (x2 - x1) * (py - y1) - (px - x1) * (y2 - y1) < 0) {
      winding -= 1;
    }
  }
  return winding !== 0;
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
  clip() {}
  setLineDash() {}
  stroke() {}
  strokeRect() {}
  rect() {}
  arc() {}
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

  beginPath() {
    this._path = [];
  }

  moveTo(x, y) {
    this._path.push({ x, y });
  }

  lineTo(x, y) {
    this._path.push({ x, y });
  }

  closePath() {}

  fill() {
    if (this._path.length < 3) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    for (let py = 0; py < ch; py += 1) {
      const row = py * cw * 4;
      for (let px = 0; px < cw; px += 1) {
        if (pointInPolygonNonZero(px + 0.5, py + 0.5, this._path)) {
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

  drawImage(source, dx = 0, dy = 0) {
    if (!source || !source._pixels) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = source.width;
    const sh = source.height;
    const src = source._pixels;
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
    this._rect = { left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480 };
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

    // Build full ancestor chain root -> ... -> this
    const chain = [];
    let cur = this;
    while (cur) {
      chain.unshift(cur);
      cur = cur.parentNode;
    }

    // Capture phase (ancestors down to target)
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

    // Target + bubble phase (target up to root)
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
    return 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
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

async function withPixelStudioApp({ width = 1280, height = 800, dpr = 2, canvasW = 64, canvasH = 64 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const winCapture = new Map();
  const winBubble = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: dpr,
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
    dispatchWindowEvent(type, init = {}) {
      const ev = {
        type,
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
      const capSet = winCapture.get(type);
      if (capSet) for (const l of [...capSet]) l(ev);
      const bubSet = winBubble.get(type);
      if (bubSet) for (const l of [...bubSet]) l(ev);
      return ev;
    },
    dispatchKeyDown(init) {
      return this.dispatchWindowEvent('keydown', init);
    },
    dispatchKeyUp(init) {
      return this.dispatchWindowEvent('keyup', init);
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
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;

  const app = createAssetInkApp(doc);
  app.engine.newDocument(canvasW, canvasH);
  try {
    await fn({ app, doc, win, displayCanvas, viewportEl });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function getPixel(canvas, x, y) {
  const ctx = canvas.getContext('2d');
  const d = ctx.getImageData(x, y, 1, 1).data;
  return [d[0], d[1], d[2], d[3]];
}

function setPixel(canvas, x, y, r, g, b, a) {
  const ctx = canvas.getContext('2d');
  const img = new SoftImageData(new Uint8ClampedArray([r, g, b, a]), 1, 1);
  ctx.putImageData(img, x, y);
}

function makePointer(type, engine, canvasX, canvasY, extra = {}) {
  const screen = engine.canvasToScreen(canvasX, canvasY);
  return {
    type,
    pointerId: 1,
    pointerType: 'mouse',
    isPrimary: true,
    button: 0,
    buttons: type === 'pointerup' ? 0 : 1,
    pressure: type === 'pointerup' ? 0 : 0.5,
    clientX: screen.clientX,
    clientY: screen.clientY,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    bubbles: true,
    ...extra,
  };
}

// =============================================================================
// 1. Rectangular Marquee (M): Drag, Shift Square, Zoom/Pan/DPR, Deselect, Persist on G
// =============================================================================

test('Rectangular Marquee (M): normal drag, Shift square constraint, zoom/pan/DPR accuracy, Cmd+D/Esc deselect, and persistence across Paint Bucket switch', async () => {
  await withPixelStudioApp({ dpr: 2, canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool } = app;
    const btnRect = doc.getElementById('tool-rect-select');
    const btnLasso = doc.getElementById('tool-lasso');
    const btnFill = doc.getElementById('tool-fill');
    const eraser = doc.getElementById('tool-eraser');
    assert.equal(doc.getElementById('btn-lasso-clear'), null, '#btn-lasso-clear must not be mounted (Issue #71)');
    assert.equal(doc.getElementById('btn-lasso-delete'), null);

    // Zoom & pan canvas at DPR=2 to verify coordinate invariance
    engine.setZoom(2.5);
    engine.panBy(37, -21);

    // Activate Rectangular Marquee with M
    win.dispatchKeyDown({ key: 'm' });
    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.getMode(), SELECTION_MODES.RECT);
    assert.equal(btnRect.classList.contains('is-active'), true);
    assert.equal(btnLasso.classList.contains('is-active'), false);

    // Drag rectangle from canvas (10, 12) -> (42, 32)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 10, 12));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 42, 32));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 42, 32));

    assert.equal(lassoTool.hasSelection(), true);
    const st1 = lassoTool.getState();
    assert.deepEqual(st1.maskBounds, { x: 10, y: 12, width: 32, height: 20 });
    assert.equal(st1.maskPixelCount, 32 * 20);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');

    // Verify canonical binary mask pixels: inside=(255,255,255,255), outside=(0,0,0,0)
    const maskCanvas = lassoTool.getRegionMaskCanvas();
    assert.deepEqual(getPixel(maskCanvas, 10, 12), [255, 255, 255, 255]);
    assert.deepEqual(getPixel(maskCanvas, 41, 31), [255, 255, 255, 255]);
    assert.deepEqual(getPixel(maskCanvas, 9, 12), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(maskCanvas, 42, 32), [0, 0, 0, 0]);

    // Shift-constrained square drag (down-right): (12, 14) -> (40, 26) => 28x28 square!
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 12, 14, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 40, 26, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 40, 26, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 12, y: 14, width: 28, height: 28 });
    assert.equal(lassoTool.getState().maskPixelCount, 28 * 28);

    // Shift-constrained square drag (up-left): (40, 40) -> (20, 32) => 20x20 square at (20,20)!
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 40, 40, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 20, 32, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 20, 32, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 20, y: 20, width: 20, height: 20 });

    // CRITICAL: Switching to Paint Bucket (G) MUST preserve active selection!
    win.dispatchKeyDown({ key: 'g' });
    assert.equal(lassoTool.isActive(), false);
    assert.equal(engine.tool, TOOLS.FILL);
    assert.equal(btnFill.classList.contains('is-active'), true);
    assert.equal(lassoTool.hasSelection(), true, 'Selection must remain alive after switching to Paint Bucket (G)');
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 20, y: 20, width: 20, height: 20 });

    // Also preserve selection when switching to Brush (B) and Eraser (E)
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(lassoTool.hasSelection(), true);
    win.dispatchKeyDown({ key: 'e' });
    assert.equal(lassoTool.hasSelection(), true);

    // Deselect via Cmd+D
    const evCmdD = win.dispatchKeyDown({ key: 'd', metaKey: true });
    assert.equal(evCmdD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');

    // Re-select and deselect via Ctrl+D
    lassoTool.setRect({ x: 5, y: 5, width: 10, height: 10 });
    assert.equal(lassoTool.hasSelection(), true);
    const evCtrlD = win.dispatchKeyDown({ key: 'd', ctrlKey: true });
    assert.equal(evCtrlD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false);

    // Re-select and deselect via Esc
    lassoTool.setRect({ x: 5, y: 5, width: 10, height: 10 });
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(lassoTool.hasSelection(), false);
  });
});

// =============================================================================
// 2. Lasso + Paint Bucket Fill (Clipped, Outside No-Op, 1-Step Undo/Redo + semanticMask)
// =============================================================================

test('Freehand Lasso (L) + Paint Bucket (G): strictly clipped inside lasso, outside click is no-op, 1-step Undo/Redo restores pixels and semanticMask', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, win, displayCanvas }) => {
    const { engine, lassoTool } = app;
    const layer = engine.layerStore.getActiveLayer();

    // Select mat_wood (#8B5A2B)
    engine.selectMaterial('mat_wood');
    const woodMat = engine.paletteStore.getMaterial('mat_wood');
    assert.ok(woodMat && woodMat.maskIndex > 0);

    // Define a diamond/polygon lasso selection centered at (32, 32)
    lassoTool.setPolygon([
      { x: 32, y: 12 },
      { x: 52, y: 32 },
      { x: 32, y: 52 },
      { x: 12, y: 32 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);
    const maskCanvas = lassoTool.getRegionMaskCanvas();
    const maskData = maskCanvas.getContext('2d').getImageData(0, 0, 64, 64).data;

    // Switch to Paint Bucket (G)
    win.dispatchKeyDown({ key: 'g' });
    assert.equal(engine.tool, TOOLS.FILL);

    const revBefore = layer.editRevision;
    // Click OUTSIDE lasso at (4, 4) -> must be strict no-op!
    const outsideRes = engine.floodFillAt(4, 4);
    assert.equal(outsideRes.ok, false);
    assert.equal(outsideRes.reason, 'outside_selection');
    assert.equal(layer.editRevision, revBefore);
    assert.equal(engine.history.undoCount, 0);
    assert.deepEqual(getPixel(layer.drawingCanvas, 4, 4), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 0, 0, 0]);

    // Click INSIDE lasso at (32, 32) via real PointerEvent
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 32, 32));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 32, 32));

    assert.equal(layer.editRevision, revBefore + 1);
    assert.equal(engine.history.undoCount, 1);

    const drawingData = layer.drawingCanvas.getContext('2d').getImageData(0, 0, 64, 64).data;
    const expectedRgb = parseHexColor(woodMat.color);
    let insideFilled = 0;
    let outsideTouched = 0;
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const idx = y * 64 + x;
        const p = idx * 4;
        const inMask = maskData[p + 3] >= 128;
        if (inMask) {
          assert.equal(drawingData[p], expectedRgb.r);
          assert.equal(drawingData[p + 1], expectedRgb.g);
          assert.equal(drawingData[p + 2], expectedRgb.b);
          assert.equal(drawingData[p + 3], 255);
          assert.equal(layer.semanticMask.get(x, y), woodMat.maskIndex);
          insideFilled += 1;
        } else {
          if (drawingData[p + 3] !== 0 || layer.semanticMask.get(x, y) !== 0) {
            outsideTouched += 1;
          }
        }
      }
    }
    assert.ok(insideFilled > 500, `Expected >500 pixels filled inside diamond lasso, got ${insideFilled}`);
    assert.equal(outsideTouched, 0, 'Zero pixels or semanticMask entries may be modified outside lasso');

    // 1-step Undo restores BOTH drawingCanvas AND semanticMask
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(32, 32), 0);
    assert.equal(layer.semanticMask.hasAnyAssigned(), false);

    // 1-step Redo restores BOTH drawingCanvas AND semanticMask
    engine.redo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [expectedRgb.r, expectedRgb.g, expectedRgb.b, 255]);
    assert.equal(layer.semanticMask.get(32, 32), woodMat.maskIndex);
  });
});

// =============================================================================
// 3. Rect Marquee + Paint Bucket, Contiguous vs Non-Contiguous, Alt+Backspace
// =============================================================================

test('Rectangular Marquee + Paint Bucket: exact rect fill, internal divider contiguous vs non-contiguous, and Alt+Backspace / Option+Delete fill', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool } = app;
    const layer = engine.layerStore.getActiveLayer();

    engine.selectMaterial('mat_metal');
    const metalMat = engine.paletteStore.getMaterial('mat_metal');
    engine.setBrushColor('#2B6CB0');

    // Drag Rect Marquee (10, 10) -> (42, 34) (32x24 = 768 px)
    win.dispatchKeyDown({ key: 'm' });
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 10, 10));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 42, 34));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 42, 34));

    // Switch to Paint Bucket (G) and click inside rect
    win.dispatchKeyDown({ key: 'g' });
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 20, 20));

    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 10), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 41, 33), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 9, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 42, 33), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.countPixels(metalMat.maskIndex), 32 * 24);

    // Undo and draw an opaque red vertical divider inside the selection at x=25
    engine.undo();
    const dctx = layer.drawingCtx;
    dctx.fillStyle = '#DC2626';
    dctx.fillRect(25, 10, 2, 24);

    // Contiguous=true inside selection: clicking left half (15, 20) stops at divider x=25!
    assert.equal(engine.fillContiguous, true);
    const resLeft = engine.floodFillAt(15, 20);
    assert.equal(resLeft.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 15, 20), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 25, 20), [220, 38, 38, 255], 'Divider untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 35, 20), [0, 0, 0, 0], 'Right half untouched');

    // Contiguous=false inside selection: clicking fills ALL pixels inside the selection (even across divider)!
    engine.undo();
    engine.setFillContiguous(false);
    const resNonContig = engine.floodFillAt(15, 20);
    assert.equal(resNonContig.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 15, 20), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 25, 20), [43, 108, 176, 255], 'Divider covered across selection');
    assert.deepEqual(getPixel(layer.drawingCanvas, 35, 20), [43, 108, 176, 255], 'Right half filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 9, 20), [0, 0, 0, 0], 'Outside rect still untouched');

    // Alt+Backspace (and Option+Delete) fills entire active selection across internal strokes
    engine.undo();
    engine.setFillContiguous(true);
    engine.setBrushColor('#16A34A'); // green (22, 163, 74)
    const evAltBs = win.dispatchKeyDown({ key: 'Backspace', altKey: true });
    assert.equal(evAltBs.defaultPrevented, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 15, 20), [22, 163, 74, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 25, 20), [22, 163, 74, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 35, 20), [22, 163, 74, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 9, 20), [0, 0, 0, 0]);

    // Safety: Alt+Backspace inside a text input MUST NOT fill canvas
    engine.undo();
    const sizeInput = doc.getElementById('input-size-num');
    doc.activeElement = sizeInput;
    const evInInput = win.dispatchKeyDown({ key: 'Backspace', altKey: true });
    assert.equal(evInInput.defaultPrevented, false);
    assert.deepEqual(getPixel(layer.drawingCanvas, 15, 20), [0, 0, 0, 0]);
    doc.activeElement = null;

    // Without active selection, Option+Delete fills the entire canvas
    lassoTool.clearSelection();
    const evOptDel = win.dispatchKeyDown({ key: 'Delete', altKey: true });
    assert.equal(evOptDel.defaultPrevented, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 0, 0), [22, 163, 74, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 63, 63), [22, 163, 74, 255]);
  });
});

// =============================================================================
// 4. No-Selection Paint Bucket: Closed Loop Interior vs Open Curve / Blank Canvas
// =============================================================================

test('No-selection Paint Bucket fills ONLY enclosed interior inside a closed colored loop', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine } = app;
    const layer = engine.layerStore.getActiveLayer();

    // Draw a closed 2px-thick opaque red rectangular frame: x=12..51, y=12..51
    // Interior empty region: x=14..49, y=14..49 (36x36 = 1296 px)
    const dctx = layer.drawingCtx;
    dctx.fillStyle = '#DC2626';
    dctx.fillRect(12, 12, 40, 2); // top
    dctx.fillRect(12, 50, 40, 2); // bottom
    dctx.fillRect(12, 12, 2, 40); // left
    dctx.fillRect(50, 12, 2, 40); // right

    engine.selectMaterial('mat_metal');
    engine.setBrushColor('#2B6CB0');
    const res = engine.floodFillAt(30, 30);

    assert.equal(res.ok, true);
    assert.equal(res.filledCount, 36 * 36);
    assert.deepEqual(res.bounds, { x: 14, y: 14, width: 36, height: 36 });
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 30), [43, 108, 176, 255], 'Interior filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 12), [220, 38, 38, 255], 'Outline untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 5, 5), [0, 0, 0, 0], 'Exterior remains transparent');
    assert.deepEqual(getPixel(layer.drawingCanvas, 60, 60), [0, 0, 0, 0], 'Exterior remains transparent');
  });
});

test('No-selection Paint Bucket fills entire background on blank canvas and on open/unclosed curve', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine } = app;
    const layer = engine.layerStore.getActiveLayer();

    // 1. Blank canvas -> fills all 64*64 = 4096 pixels
    engine.setBrushColor('#2B6CB0');
    const blankRes = engine.floodFillAt(10, 10);
    assert.equal(blankRes.ok, true);
    assert.equal(blankRes.filledCount, 64 * 64);
    assert.deepEqual(getPixel(layer.drawingCanvas, 0, 0), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 63, 63), [43, 108, 176, 255]);

    // 2. Undo back to blank, draw an OPEN C-shape (missing right wall) -> fill escapes and fills whole background!
    engine.undo();
    const dctx = layer.drawingCtx;
    dctx.fillStyle = '#DC2626';
    dctx.fillRect(12, 12, 40, 2); // top (80 px)
    dctx.fillRect(12, 50, 40, 2); // bottom (80 px)
    dctx.fillRect(12, 14, 2, 36); // left (72 px) -> total curve = 232 px

    const openRes = engine.floodFillAt(30, 30);
    assert.equal(openRes.ok, true);
    assert.equal(openRes.filledCount, 64 * 64 - 232);
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 30), [43, 108, 176, 255], 'Inside C filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 2, 2), [43, 108, 176, 255], 'Outer background filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 62, 62), [43, 108, 176, 255], 'Far corner filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 12), [220, 38, 38, 255], 'C-curve untouched');
  });
});

// =============================================================================
// 5. No-Selection Paint Bucket on Existing Colored Shape (Recolor Contiguous vs Global)
// =============================================================================

test('No-selection Paint Bucket recolors a contiguous colored shape without touching separated shapes', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine } = app;
    const layer = engine.layerStore.getActiveLayer();

    const woodMat = engine.paletteStore.getMaterial('mat_wood');
    const metalMat = engine.paletteStore.getMaterial('mat_metal');

    // Draw two separated red 12x12 squares tagged as wood
    layer.drawingCtx.fillStyle = '#DC2626';
    layer.drawingCtx.fillRect(6, 20, 12, 12);
    layer.drawingCtx.fillRect(42, 20, 12, 12);
    for (let y = 20; y < 32; y += 1) {
      for (let x = 6; x < 18; x += 1) layer.semanticMask.set(x, y, woodMat.maskIndex);
      for (let x = 42; x < 54; x += 1) layer.semanticMask.set(x, y, woodMat.maskIndex);
    }

    // Recolor left square with blue + mat_metal (contiguous=true)
    engine.selectMaterial('mat_metal');
    engine.setBrushColor('#2B6CB0');
    const res = engine.floodFillAt(10, 25);
    assert.equal(res.ok, true);
    assert.equal(res.filledCount, 144);

    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 25), [43, 108, 176, 255], 'Left square recolored');
    assert.equal(layer.semanticMask.get(10, 25), metalMat.maskIndex, 'Left square semanticMask updated');
    assert.deepEqual(getPixel(layer.drawingCanvas, 46, 25), [220, 38, 38, 255], 'Right square untouched');
    assert.equal(layer.semanticMask.get(46, 25), woodMat.maskIndex, 'Right square semanticMask untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 25), [0, 0, 0, 0], 'Background untouched');

    // Undo and test contiguous=false (global recolor of BOTH matching red squares)
    engine.undo();
    engine.setFillContiguous(false);
    const globalRes = engine.floodFillAt(10, 25);
    assert.equal(globalRes.ok, true);
    assert.equal(globalRes.filledCount, 288);
    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 25), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 46, 25), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 25), [0, 0, 0, 0]);
  });
});

// =============================================================================
// 6. Anti-Aliased Colored Stroke Boundary with Default Tolerance 32 (Zero 1px Halo Gap)
// =============================================================================

test('Anti-aliased colored stroke boundary with default Tolerance 32 seals 1px AA halo gap while stopping strictly at stroke body', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const { engine } = app;
    const layer = engine.layerStore.getActiveLayer();

    assert.equal(engine.fillTolerance, DEFAULT_FILL_TOLERANCE);
    assert.equal(engine.fillTolerance, 32);

    // Build a closed red square ring with explicit multi-level AA transition:
    // - Outer AA fringe (A=100): border at x/y = 9 or 38
    // - Solid stroke body (A=255): 2px ring at 10..11 and 36..37
    // - Inner medium AA fringe (A=110): 1px ring at 12 and 35
    // - Inner faint AA fringe (A=20 <= 32): 1px ring at 13 and 34
    // - Pure transparent interior (A=0): 14..33
    for (let y = 9; y <= 38; y += 1) {
      for (let x = 9; x <= 38; x += 1) {
        const d = Math.min(x - 9, 38 - x, y - 9, 38 - y);
        if (d === 0) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 100); // outer AA
        else if (d === 1 || d === 2) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 255); // solid stroke
        else if (d === 3) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 110); // inner medium AA
        else if (d === 4) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 20); // inner faint AA
      }
    }

    engine.setBrushColor('#2B6CB0');
    const res = engine.floodFillAt(24, 24);
    assert.equal(res.ok, true);

    // Pure interior -> solid blue
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 24), [43, 108, 176, 255]);
    // Faint inner AA (A=20 <= 32) -> matched directly by premultiplied-RGBA tolerance, solid blue
    assert.deepEqual(getPixel(layer.drawingCanvas, 13, 24), [43, 108, 176, 255]);
    // Medium inner AA (A=110) -> sealed cleanly behind red stroke to A=255 (ZERO transparent halo gap!)
    const medAa = getPixel(layer.drawingCanvas, 12, 24);
    assert.equal(medAa[3], 255, 'Inner AA fringe must be 100% opaque (zero 1px transparent gap halo)');
    assert.ok(medAa[0] > 80 && medAa[2] > 80, `Inner AA fringe should smoothly blend red+blue, got ${medAa}`);

    // Solid stroke body -> strictly untouched!
    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 24), [220, 38, 38, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 11, 24), [220, 38, 38, 255]);
    // Outer AA fringe & exterior -> strictly untouched!
    assert.deepEqual(getPixel(layer.drawingCanvas, 9, 24), [220, 38, 38, 100]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 4, 24), [0, 0, 0, 0]);

    // 1-step Undo restores exact original AA alpha values (20 and 110)!
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 24), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 13, 24), [220, 38, 38, 20]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 24), [220, 38, 38, 110]);

    // Verify tolerance=0 enforces strict exact pixel match (no AA expansion or fringe seal)
    engine.setFillTolerance(0);
    assert.equal(engine.fillTolerance, 0);
    const tol0Res = engine.floodFillAt(24, 24);
    assert.equal(tol0Res.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 24), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 13, 24), [220, 38, 38, 20], 'Tolerance 0 stops at A=20');
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 24), [220, 38, 38, 110], 'Tolerance 0 does not alter A=110');
  });
});

// =============================================================================
// 7. Committed AI Shape Boundary + Semi-Transparent Fill + UI Controls Sync
// =============================================================================

test('Paint Bucket respects committed AI shape boundaries (composite committed + drawing) and syncs Fill UI controls', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine } = app;
    const layer = engine.layerStore.getActiveLayer();

    // Commit a hollow closed AI frame directly onto layer.committedCanvas (drawingCanvas stays empty!)
    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = 64;
    aiCanvas.height = 64;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(8, 8, 32, 3); // top
    actx.fillRect(8, 37, 32, 3); // bottom
    actx.fillRect(8, 8, 3, 32); // left
    actx.fillRect(37, 8, 3, 32); // right

    const commitRes = engine.commitLayerGeneration(layer.id, aiCanvas);
    assert.equal(commitRes.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 8, 8), [0, 0, 0, 0], 'drawingCanvas is empty');
    assert.deepEqual(getPixel(layer.committedCanvas, 8, 8), [15, 84, 116, 255], 'committedCanvas holds AI ring');

    // Fill inside the committed AI ring at 50% opacity
    engine.setBrushColor('#65BBE9'); // (101, 187, 233)
    engine.setBrushOpacity(0.5);
    const fillRes = engine.floodFillAt(24, 24);
    assert.equal(fillRes.ok, true);
    assert.equal(fillRes.filledCount, 26 * 26);

    // Interior filled on drawingCanvas with exact straight-alpha 50% opacity
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 24), [101, 187, 233, 128]);
    // Exterior stays completely transparent (stopped by committedCanvas ring!)
    assert.deepEqual(getPixel(layer.drawingCanvas, 2, 2), [0, 0, 0, 0]);
    // committedCanvas remains untouched
    assert.deepEqual(getPixel(layer.committedCanvas, 24, 24), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.committedCanvas, 8, 8), [15, 84, 116, 255]);

    // 1-step Undo removes only the fill while preserving committedCanvas AI shape
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 24), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.committedCanvas, 8, 8), [15, 84, 116, 255]);

    // Verify Brush & Fill panel controls sync bidirectionally with engine state and contextual visibility
    const fillOpts = doc.getElementById('fill-tool-options');
    const sizeOpts = doc.getElementById('size-tool-options');
    assert.equal(fillOpts.classList.contains('is-hidden'), true, 'Fill Tolerance hidden while Brush is selected');
    assert.equal(sizeOpts.classList.contains('is-hidden'), false, 'Size visible while Brush is selected');
    doc.getElementById('tool-fill').click();
    assert.equal(fillOpts.classList.contains('is-hidden'), false, 'Fill Tolerance visible when Paint Bucket is selected');
    assert.equal(sizeOpts.classList.contains('is-hidden'), true, 'Size hidden when Paint Bucket is selected');

    const tolSlider = doc.getElementById('input-fill-tolerance');
    const tolNum = doc.getElementById('input-fill-tolerance-num');
    const contigBox = doc.getElementById('input-fill-contiguous');
    assert.equal(tolSlider.value, '32');
    assert.equal(tolNum.value, '32');
    assert.equal(contigBox.checked, true);

    tolSlider.value = '64';
    tolSlider.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(engine.fillTolerance, 64);
    assert.equal(tolNum.value, '64');

    tolNum.value = '0';
    tolNum.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(engine.fillTolerance, 0);
    assert.equal(tolSlider.value, '0');

    contigBox.checked = false;
    contigBox.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(engine.fillContiguous, false);
  });
});

// =============================================================================
// 8. Pure Unit Tests for fill.js & lassoTool.js Helpers
// =============================================================================

test('computeMarqueeRect and rasterizeRectToBinaryMask handle edge cases cleanly', () => {
  const sq = computeMarqueeRect({ x: 10, y: 10 }, { x: 30, y: 10 }, { constrainSquare: true });
  assert.deepEqual(sq, { x: 10, y: 10, width: 20, height: 20 });

  const clamped = rasterizeRectToBinaryMask(
    { x: -10, y: 5, width: 20, height: 10 },
    32,
    32,
    {
      createCanvas(w, h) {
        const c = new MockElement('canvas', null);
        c.width = w;
        c.height = h;
        return c;
      },
    }
  );
  assert.deepEqual(clamped.bounds, { x: 0, y: 5, width: 10, height: 10 });
  assert.equal(clamped.pixelCount, 100);

  // Out-of-bounds seed returns clean reason
  const oob = computeFloodFillMask({
    compositeData: new Uint8ClampedArray(16 * 16 * 4),
    width: 16,
    height: 16,
    seedX: -1,
    seedY: 5,
  });
  assert.equal(oob.filledCount, 0);
  assert.equal(oob.reason, 'out_of_bounds');

  // 1024x1024 non-recursive scanline flood-fill completes cleanly & fast with zero stack overflow
  const t0 = performance.now();
  const big = computeFloodFillMask({
    compositeData: new Uint8ClampedArray(1024 * 1024 * 4),
    width: 1024,
    height: 1024,
    seedX: 512,
    seedY: 512,
  });
  const elapsedMs = performance.now() - t0;
  assert.equal(big.filledCount, 1024 * 1024);
  assert.deepEqual(big.bounds, { x: 0, y: 0, width: 1024, height: 1024 });
  assert.ok(elapsedMs < 500, `1024x1024 flood fill took ${elapsedMs.toFixed(1)}ms (expected < 500ms)`);
});

// =============================================================================
// 9. Issue #80: Delete Pixels Inside Active Selection (Lasso & Rect Marquee)
// =============================================================================

test('Eraser button clears a lasso in one step, retains the outline and otherwise selects the tool', async () => {
  await withPixelStudioApp({}, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool } = app;
    const eraser = doc.getElementById('tool-eraser');
    const lasso = doc.getElementById('tool-lasso');
    const lower = engine.layerStore.getActiveLayer();
    lower.drawingCtx.fillStyle = '#FF0000';
    lower.drawingCtx.fillRect(0, 0, 64, 64);
    const layer = engine.layerStore.getLayers()[1];
    engine.setActiveLayer(layer.id);
    layer.drawingCtx.fillStyle = '#00FF00';
    layer.drawingCtx.fillRect(0, 0, 64, 64);
    const before = engine.history.undoCount;
    lasso.click();
    lassoTool.setPolygon([[32, 8], [56, 32], [32, 56], [8, 32]]);
    assert.equal(eraser.getAttribute('aria-label'), 'Erase Selection (Del / ⌫)');
    // A second input during a trace must not erase the previous selection.
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 10, 10));
    assert.equal(lassoTool.isTracing, true);
    eraser.click();
    assert.equal(engine.history.undoCount, before);
    displayCanvas.dispatchEvent(makePointer('pointercancel', engine, 10, 10));

    eraser.click();
    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.hasSelection(), true);
    assert.equal(lasso.classList.contains('is-active'), true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 10), [0, 255, 0, 255]);
    assert.deepEqual(getPixel(lower.drawingCanvas, 32, 32), [255, 0, 0, 255]);
    eraser.click();
    assert.equal(engine.history.undoCount, before + 1, 'empty selection pixels add no history');
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 255, 0, 255]);

    const brush = doc.getElementById('eraser-brush');
    assert.equal(brush.hidden, false);
    brush.click();
    assert.equal(engine.tool, TOOLS.ERASER);
    assert.equal(engine.history.undoCount, before, 'Switching to Eraser Brush keeps the pixels');
    assert.equal(lassoTool.hasSelection(), true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 255, 0, 255]);
    win.dispatchKeyDown({ key: 'b' });
    win.dispatchKeyDown({ key: 'e' });
    assert.equal(engine.tool, TOOLS.ERASER);
    assert.equal(engine.history.undoCount, before, 'E selects the tool without deleting');
    assert.equal(lassoTool.hasSelection(), true);
    lassoTool.clearSelection();
    assert.equal(brush.hidden, true);
    lasso.click();
    eraser.click();
    assert.equal(lassoTool.isActive(), false);
    assert.equal(engine.tool, TOOLS.ERASER);
    assert.equal(eraser.getAttribute('aria-label'), 'Eraser (E)');
    assert.equal(engine.history.undoCount, before);
  });
});

test('Erase Selection (Delete/Backspace & Eraser button): clears drawing + committed + semanticMask strictly inside selection with 1-step Undo/Redo and no collision with Alt+Backspace fill', async () => {
  await withPixelStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, lassoTool } = app;
    const layer = engine.layerStore.getActiveLayer();
    const eraser = doc.getElementById('tool-eraser');
    assert.equal(doc.getElementById('btn-lasso-delete'), null);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');

    // Without selection, deleteSelectionPixels is a clean no-op
    const noSelRes = engine.deleteSelectionPixels();
    assert.equal(noSelRes.ok, false);
    assert.equal(noSelRes.reason, 'no_selection');
    assert.equal(engine.history.undoCount, 0);

    // Populate BOTH committedCanvas (AI pixels) AND drawingCanvas (hand-drawn pixels) + semanticMask
    const woodMat = engine.paletteStore.getMaterial('mat_wood');
    const metalMat = engine.paletteStore.getMaterial('mat_metal');

    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = 64;
    aiCanvas.height = 64;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(6, 6, 52, 52);
    engine.commitLayerGeneration(layer.id, aiCanvas);

    layer.drawingCtx.fillStyle = '#DC2626';
    layer.drawingCtx.fillRect(10, 10, 44, 44);
    for (let y = 6; y < 58; y += 1) {
      for (let x = 6; x < 58; x += 1) {
        layer.semanticMask.set(x, y, x < 32 ? woodMat.maskIndex : metalMat.maskIndex);
      }
    }

    // 1. Freehand Lasso diamond selection + Backspace key
    lassoTool.setPolygon([
      { x: 32, y: 16 },
      { x: 48, y: 32 },
      { x: 32, y: 48 },
      { x: 16, y: 32 },
    ]);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');

    const maskData = lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64).data;
    const revBefore = layer.editRevision;
    const undoBefore = engine.history.undoCount;

    const evBs = win.dispatchKeyDown({ key: 'Backspace' });
    assert.equal(evBs.defaultPrevented, true);
    assert.equal(layer.editRevision, revBefore + 1);
    assert.equal(engine.history.undoCount, undoBefore + 1);
    assert.equal(lassoTool.hasSelection(), true, 'Selection outline stays alive after deleting pixels');

    const drawAfter = layer.drawingCanvas.getContext('2d').getImageData(0, 0, 64, 64).data;
    const commAfter = layer.committedCanvas.getContext('2d').getImageData(0, 0, 64, 64).data;
    let clearedInside = 0;
    for (let y = 6; y < 58; y += 1) {
      for (let x = 6; x < 58; x += 1) {
        const idx = y * 64 + x;
        const p = idx * 4;
        const inMask = maskData[p + 3] >= 128;
        if (inMask) {
          assert.deepEqual(
            [drawAfter[p], drawAfter[p + 1], drawAfter[p + 2], drawAfter[p + 3]],
            [0, 0, 0, 0],
            `drawingCanvas (${x},${y}) must be canonical transparent`
          );
          assert.deepEqual(
            [commAfter[p], commAfter[p + 1], commAfter[p + 2], commAfter[p + 3]],
            [0, 0, 0, 0],
            `committedCanvas (${x},${y}) must be canonical transparent`
          );
          assert.equal(layer.semanticMask.get(x, y), 0, `semanticMask (${x},${y}) must be cleared`);
          clearedInside += 1;
        } else {
          assert.equal(commAfter[p + 3], 255, `committedCanvas outside lasso (${x},${y}) must stay intact`);
          assert.equal(
            layer.semanticMask.get(x, y),
            x < 32 ? woodMat.maskIndex : metalMat.maskIndex,
            `semanticMask outside lasso (${x},${y}) must stay intact`
          );
        }
      }
    }
    assert.ok(clearedInside > 400, `Expected >400 pixels deleted inside diamond lasso, got ${clearedInside}`);

    // 1-step Undo restores drawingCanvas, committedCanvas, AND semanticMask atomically!
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [220, 38, 38, 255]);
    assert.deepEqual(getPixel(layer.committedCanvas, 32, 32), [15, 84, 116, 255]);
    assert.equal(layer.semanticMask.get(31, 32), woodMat.maskIndex);
    assert.equal(layer.semanticMask.get(32, 32), metalMat.maskIndex);

    // 1-step Redo re-clears drawing + committed + semanticMask
    engine.redo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 32), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.committedCanvas, 32, 32), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(32, 32), 0);

    // 2. Rectangular Marquee + Eraser button click + Alt+Backspace Fill (no collision!)
    engine.undo();
    lassoTool.setRect({ x: 12, y: 12, width: 16, height: 16 });
    eraser.click();
    assert.deepEqual(getPixel(layer.drawingCanvas, 20, 20), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.committedCanvas, 20, 20), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(20, 20), 0);
    assert.deepEqual(getPixel(layer.drawingCanvas, 11, 20), [220, 38, 38, 255], 'Outside rect untouched');

    // Immediately Alt+Backspace fills the cleared rect with foreground color (no shortcut collision!)
    engine.setBrushColor('#16A34A');
    const evAltFill = win.dispatchKeyDown({ key: 'Backspace', altKey: true });
    assert.equal(evAltFill.defaultPrevented, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 20, 20), [22, 163, 74, 255]);

    // Safety: Backspace / Delete inside a text input MUST NOT delete selection pixels
    const sizeInput = doc.getElementById('input-size-num');
    doc.activeElement = sizeInput;
    const evInInput = win.dispatchKeyDown({ key: 'Delete' });
    assert.equal(evInInput.defaultPrevented, false);
    assert.deepEqual(getPixel(layer.drawingCanvas, 20, 20), [22, 163, 74, 255]);
    doc.activeElement = null;

    // Delete key outside text input clears the green fill back to transparent
    const evDel = win.dispatchKeyDown({ key: 'Delete' });
    assert.equal(evDel.defaultPrevented, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 20, 20), [0, 0, 0, 0]);

    // Clearing the selection restores the ordinary eraser
    lassoTool.clearSelection();
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
  });
});

// =============================================================================
// 10. Issue #71: No #btn-lasso-clear Button; Single Tap/Click & Shortcut Deselect
// =============================================================================

test('Issue #71: single tap/click (Lasso & Rect) and Cmd+D/Ctrl+D/Esc clear selection with 0 pixel diff and untouched Undo', async () => {
  await withPixelStudioApp({ dpr: 2, canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool } = app;
    const layer = engine.layerStore.getActiveLayer();

    // 1. The rail uses the existing eraser for selection deletion
    assert.equal(doc.getElementById('btn-lasso-clear'), null, '#btn-lasso-clear must NOT be mounted in toolbar');
    const eraser = doc.getElementById('tool-eraser');
    assert.equal(doc.getElementById('btn-lasso-delete'), null);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');

    // Populate drawingCanvas, committedCanvas, and semanticMask to prove deselection touches 0 pixels
    const woodMat = engine.paletteStore.getMaterial('mat_wood');
    const metalMat = engine.paletteStore.getMaterial('mat_metal');

    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = 64;
    aiCanvas.height = 64;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(6, 6, 52, 52);
    engine.commitLayerGeneration(layer.id, aiCanvas);

    layer.drawingCtx.fillStyle = '#DC2626';
    layer.drawingCtx.fillRect(10, 10, 44, 44);
    for (let y = 6; y < 58; y += 1) {
      for (let x = 6; x < 58; x += 1) {
        layer.semanticMask.set(x, y, x < 32 ? woodMat.maskIndex : metalMat.maskIndex);
      }
    }

    const drawingBaseline = new Uint8ClampedArray(
      layer.drawingCanvas.getContext('2d').getImageData(0, 0, 64, 64).data
    );
    const committedBaseline = new Uint8ClampedArray(
      layer.committedCanvas.getContext('2d').getImageData(0, 0, 64, 64).data
    );
    const semanticBaseline = layer.semanticMask.cloneData();
    const revBaseline = layer.editRevision;
    const undoBaseline = engine.history.undoCount;
    const redoBaseline = engine.history.redoCount;

    function assertCanvasUnchanged(label) {
      assert.deepEqual(
        layer.drawingCanvas.getContext('2d').getImageData(0, 0, 64, 64).data,
        drawingBaseline,
        `${label}: drawingCanvas must have 0 changed pixels`
      );
      assert.deepEqual(
        layer.committedCanvas.getContext('2d').getImageData(0, 0, 64, 64).data,
        committedBaseline,
        `${label}: committedCanvas must have 0 changed pixels`
      );
      assert.deepEqual(
        layer.semanticMask.data,
        semanticBaseline,
        `${label}: semanticMask must be 100% unchanged`
      );
      assert.equal(layer.editRevision, revBaseline, `${label}: editRevision must stay untouched`);
      assert.equal(engine.history.undoCount, undoBaseline, `${label}: Undo history must stay untouched`);
      assert.equal(engine.history.redoCount, redoBaseline, `${label}: Redo history must stay untouched`);
    }

    // Zoom & pan at DPR=2 to verify screen-space tap detection works cleanly under zoom/pan
    engine.setZoom(2.0);
    engine.panBy(18, -12);

    // 2. Freehand Lasso (L): exact single click clears selection without touching pixels or Undo
    win.dispatchKeyDown({ key: 'l' });
    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.getMode(), SELECTION_MODES.LASSO);

    lassoTool.setPolygon([
      { x: 16, y: 16 },
      { x: 48, y: 16 },
      { x: 48, y: 48 },
      { x: 16, y: 48 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');

    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 30, 30));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 30, 30));

    assert.equal(lassoTool.hasSelection(), false, 'Single click with Lasso must clear selection');
    assert.equal(lassoTool.getRegionMaskCanvas(), null);
    assert.equal(lassoTool.getState().isTracing, false);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
    assertCanvasUnchanged('Lasso exact single click');

    // 3. Freehand Lasso (L): Apple Pencil tap with sub-threshold micro-jitter (< 3 CSS px) ALSO clears selection
    lassoTool.setPolygon([
      { x: 16, y: 16 },
      { x: 48, y: 16 },
      { x: 48, y: 48 },
      { x: 16, y: 48 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);
    const tapDown = makePointer('pointerdown', engine, 24, 24, { pointerType: 'pen', pointerId: 7 });
    displayCanvas.dispatchEvent(tapDown);
    displayCanvas.dispatchEvent({
      ...tapDown,
      type: 'pointermove',
      clientX: tapDown.clientX + 1.2,
      clientY: tapDown.clientY + 0.8,
    });
    displayCanvas.dispatchEvent({
      ...tapDown,
      type: 'pointermove',
      clientX: tapDown.clientX + 0.5,
      clientY: tapDown.clientY + 1.5,
    });
    displayCanvas.dispatchEvent({
      ...tapDown,
      type: 'pointerup',
      buttons: 0,
      pressure: 0,
      clientX: tapDown.clientX + 1.0,
      clientY: tapDown.clientY + 1.0,
    });
    assert.equal(lassoTool.hasSelection(), false, 'Micro-jitter pen tap with Lasso must clear selection');
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
    assertCanvasUnchanged('Lasso micro-jitter pen tap');

    // Single tap when NO selection exists is a clean no-op and resets isTracing
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 12, 12));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 12, 12));
    assert.equal(lassoTool.hasSelection(), false);
    assert.equal(lassoTool.getState().isTracing, false);
    assertCanvasUnchanged('Lasso tap with no selection');

    // Dragging a closed freehand Lasso loop (ending right back at start point!) creates a brand-new selection
    const lassoPts = [
      [12, 12],
      [36, 12],
      [36, 36],
      [12, 36],
      [12, 12],
    ];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, lassoPts[0][0], lassoPts[0][1], { pointerId: 9 }));
    for (let i = 1; i < lassoPts.length; i += 1) {
      displayCanvas.dispatchEvent(makePointer('pointermove', engine, lassoPts[i][0], lassoPts[i][1], { pointerId: 9 }));
    }
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, lassoPts[0][0], lassoPts[0][1], { pointerId: 9 }));
    assert.equal(lassoTool.hasSelection(), true, 'Closed freehand Lasso drag creates a new selection');
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 12, y: 12, width: 24, height: 24 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');
    assertCanvasUnchanged('Lasso drag selection');

    // Cmd+D, Ctrl+D, and Esc all clear Freehand Lasso selection cleanly
    const evLassoCmdD = win.dispatchKeyDown({ key: 'd', metaKey: true });
    assert.equal(evLassoCmdD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false, 'Cmd+D clears Lasso selection');
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');

    lassoTool.setPolygon([
      { x: 14, y: 14 },
      { x: 34, y: 14 },
      { x: 34, y: 34 },
      { x: 14, y: 34 },
    ]);
    const evLassoCtrlD = win.dispatchKeyDown({ key: 'd', ctrlKey: true });
    assert.equal(evLassoCtrlD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false, 'Ctrl+D clears Lasso selection');

    lassoTool.setPolygon([
      { x: 14, y: 14 },
      { x: 34, y: 14 },
      { x: 34, y: 34 },
      { x: 14, y: 34 },
    ]);
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(lassoTool.hasSelection(), false, 'Esc clears Lasso selection');
    assertCanvasUnchanged('Lasso Cmd+D / Ctrl+D / Esc');

    // 4. Rectangular Marquee (M): exact single click + fractional-boundary jitter tap clear selection
    win.dispatchKeyDown({ key: 'm' });
    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.getMode(), SELECTION_MODES.RECT);

    lassoTool.setRect({ x: 14, y: 14, width: 24, height: 24 });
    assert.equal(lassoTool.hasSelection(), true);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');

    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 20, 20));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 20, 20));
    assert.equal(lassoTool.hasSelection(), false, 'Exact single click with Rect Marquee clears selection');
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
    assertCanvasUnchanged('Rect exact single click');

    // Sub-pixel / fractional-boundary click jitter (20.4, 20.4) -> (20.6, 20.6) MUST clear selection (NOT create 1x1 rect!)
    lassoTool.setRect({ x: 14, y: 14, width: 24, height: 24 });
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 20.4, 20.4));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 20.6, 20.6));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 20.6, 20.6));
    assert.equal(lassoTool.hasSelection(), false, 'Fractional-boundary click jitter with Rect Marquee must clear selection');
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
    assertCanvasUnchanged('Rect fractional jitter click');

    // Dragging with Rect Marquee creates a brand-new selection
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 16, 18));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 40, 38));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 40, 38));
    assert.equal(lassoTool.hasSelection(), true, 'Dragging with Rect Marquee creates a new selection');
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 16, y: 18, width: 24, height: 20 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');
    assertCanvasUnchanged('Rect drag selection');

    // Cmd+D, Ctrl+D, and Esc all clear Rect Marquee selection cleanly
    const evRectCmdD = win.dispatchKeyDown({ key: 'd', metaKey: true });
    assert.equal(evRectCmdD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false, 'Cmd+D clears Rect selection');

    lassoTool.setRect({ x: 16, y: 18, width: 24, height: 20 });
    const evRectCtrlD = win.dispatchKeyDown({ key: 'd', ctrlKey: true });
    assert.equal(evRectCtrlD.defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false, 'Ctrl+D clears Rect selection');

    lassoTool.setRect({ x: 16, y: 18, width: 24, height: 20 });
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(lassoTool.hasSelection(), false, 'Esc clears Rect selection');
    assertCanvasUnchanged('Rect Cmd+D / Ctrl+D / Esc');

    // 5. The eraser clears just the selected pixels
    lassoTool.setRect({ x: 16, y: 18, width: 20, height: 18 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');
    eraser.click();
    assert.deepEqual(getPixel(layer.drawingCanvas, 24, 26), [0, 0, 0, 0], 'Eraser clears drawingCanvas inside selection');
    assert.deepEqual(getPixel(layer.committedCanvas, 24, 26), [0, 0, 0, 0], 'Eraser clears committedCanvas inside selection');
    assert.equal(layer.semanticMask.get(24, 26), 0, 'Eraser clears semanticMask inside selection');
    assert.deepEqual(getPixel(layer.drawingCanvas, 12, 26), [220, 38, 38, 255], 'Pixels outside selection remain untouched');
  });
});
