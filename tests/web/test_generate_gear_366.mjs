/**
 * Automated verification suite for Issue #366:
 *   1. Unified `Generate` naming across topbar, Server panel, tooltips, and `aria-label`s
 *      while keeping internal variable names and saved JSON keys unchanged.
 *   2. Gear SVG topbar toggle (`#editor-btn-topbar-pause`) replacing play/pause icons:
 *      - Spins continuously during standard auto-generation (`AutoPreviewScheduler`) AND
 *        stream-generation (`StreamPreviewController`, Mode B & Mode C).
 *      - Overlapping multi-layer jobs keep spinning continuously until the LAST active job finishes
 *        without recreating the `<svg>` DOM node or resetting `.is-generating`.
 *      - Does NOT spin when offline, connecting, connected/idle, waiting for next 5s interval, or paused.
 *      - Distinct idle vs generating vs paused states + `@media (prefers-reduced-motion: reduce)` CSS.
 *   3. Pause / Resume semantics:
 *      - Clicking the gear stops spinning immediately, pauses automatic generation across ALL layers,
 *        and cancels/drops any late-arriving in-flight auto/stream responses (both network-late and
 *        mid-decode-late) so they NEVER update the canvas.
 *      - Keeps GPU connection alive, allows normal drawing and manual `Regenerate` (and NEVER spins
 *        `#btn-regenerate`, respecting #360).
 *      - Clicking again resumes automatic generation while preserving every layer's `Generate`
 *        (`autoPreviewEnabled`) checkbox state.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');
const EDITOR_CSS_PATH = path.join(REPO_ROOT, 'web', 'src', 'editor', 'editor.css');

// ---------------------------------------------------------------------------
// Minimal deterministic RGBA PNG encoder & Soft DOM/Canvas harness
// ---------------------------------------------------------------------------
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

function makeSolidPngBase64(width, height, hexColor) {
  const [r, g, b, a] = parseColor(hexColor);
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = r;
    pixels[i + 1] = g;
    pixels[i + 2] = b;
    pixels[i + 3] = a;
  }
  return encodePngBase64(pixels, width, height);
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
  translate(x, y) {
    this._tx += x;
    this._ty += y;
  }
  scale(x, y) {
    this._sx *= x;
    this._sy *= y;
  }
  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * cw + px) * 4;
        buf[idx] = 0;
        buf[idx + 1] = 0;
        buf[idx + 2] = 0;
        buf[idx + 3] = 0;
      }
    }
  }
  fillRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [r, g, b, a] = parseColor(this.fillStyle);
    const outA = Math.round(a * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * cw + px) * 4;
        buf[idx] = r;
        buf[idx + 1] = g;
        buf[idx + 2] = b;
        buf[idx + 3] = outA;
      }
    }
  }
  beginPath() {}
  moveTo() {}
  lineTo() {}
  arc() {}
  rect() {}
  closePath() {}
  fill() {}
  stroke() {}
  strokeRect() {}
  clip() {}
  rotate() {}
  setLineDash() {}
  createPattern() {
    return '#ffffff';
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }
  createRadialGradient() {
    return { addColorStop() {} };
  }
  createImageData(w, h) {
    return new SoftImageData(w, h);
  }
  drawImage(src, dx = 0, dy = 0, dw = src?.width || 0, dh = src?.height || 0) {
    if (!src || !src._pixels || src.width <= 0 || src.height <= 0) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = src.width;
    const sh = src.height;
    const outW = Math.max(1, Math.round(dw || sw));
    const outH = Math.max(1, Math.round(dh || sh));
    const dst = this.canvas._pixels;
    const sbuf = src._pixels;
    const op = this.globalCompositeOperation;
    for (let py = 0; py < outH; py += 1) {
      const ty = Math.floor(dy + py);
      if (ty < 0 || ty >= ch) continue;
      const sy = Math.min(sh - 1, Math.floor((py * sh) / outH));
      for (let px = 0; px < outW; px += 1) {
        const tx = Math.floor(dx + px);
        if (tx < 0 || tx >= cw) continue;
        const sx = Math.min(sw - 1, Math.floor((px * sw) / outW));
        const si = (sy * sw + sx) * 4;
        const di = (ty * cw + tx) * 4;
        const sa = Math.round(sbuf[si + 3] * this.globalAlpha);
        if (op === 'destination-in') {
          dst[di + 3] = Math.round((dst[di + 3] * sa) / 255);
          continue;
        }
        if (op === 'copy') {
          dst[di] = sbuf[si];
          dst[di + 1] = sbuf[si + 1];
          dst[di + 2] = sbuf[si + 2];
          dst[di + 3] = sa;
          continue;
        }
        if (sa === 0) continue;
        const fa = sa / 255;
        const da = dst[di + 3] / 255;
        const oa = fa + da * (1 - fa);
        if (oa <= 0) continue;
        dst[di] = Math.round((sbuf[si] * fa + dst[di] * da * (1 - fa)) / oa);
        dst[di + 1] = Math.round((sbuf[si + 1] * fa + dst[di + 1] * da * (1 - fa)) / oa);
        dst[di + 2] = Math.round((sbuf[si + 2] * fa + dst[di + 2] * da * (1 - fa)) / oa);
        dst[di + 3] = Math.round(oa * 255);
      }
    }
  }
  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    for (let py = 0; py < h; py += 1) {
      const sy = y + py;
      if (sy < 0 || sy >= ch) continue;
      for (let px = 0; px < w; px += 1) {
        const sx = x + px;
        if (sx < 0 || sx >= cw) continue;
        const si = (sy * cw + sx) * 4;
        const di = (py * w + px) * 4;
        out[di] = buf[si];
        out[di + 1] = buf[si + 1];
        out[di + 2] = buf[si + 2];
        out[di + 3] = buf[si + 3];
      }
    }
    return new SoftImageData(out, w, h);
  }
  putImageData(imgData, dx = 0, dy = 0) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    for (let py = 0; py < imgData.height; py += 1) {
      const ty = dy + py;
      if (ty < 0 || ty >= ch) continue;
      for (let px = 0; px < imgData.width; px += 1) {
        const tx = dx + px;
        if (tx < 0 || tx >= cw) continue;
        const si = (py * imgData.width + px) * 4;
        const di = (ty * cw + tx) * 4;
        buf[di] = imgData.data[si];
        buf[di + 1] = imgData.data[si + 1];
        buf[di + 2] = imgData.data[si + 2];
        buf[di + 3] = imgData.data[si + 3];
      }
    }
  }
}

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(str) {
    this._set = new Set(String(str || '').split(/\s+/).filter(Boolean));
  }
  _syncToAttr() {
    const val = Array.from(this._set).join(' ');
    this._el._attrs.set('class', val);
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._syncToAttr();
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._syncToAttr();
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) {
        this._set.delete(name);
        this._syncToAttr();
        return false;
      }
      this._set.add(name);
      this._syncToAttr();
      return true;
    }
    if (force) this._set.add(name);
    else this._set.delete(name);
    this._syncToAttr();
    return Boolean(force);
  }
  contains(name) {
    return this._set.has(name);
  }
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName || 'div').toUpperCase();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.children = [];
    this._attrs = new Map();
    this._listeners = new Map();
    this._textContent = '';
    this.style = {};
    this.dataset = {};
    this.classList = new MockClassList(this);
    this.disabled = false;
    this.hidden = false;
    this.checked = false;
    this.value = '';
    this.open = false;
    this.title = '';
    this.files = [];
    this.clientWidth = 640;
    this.clientHeight = 480;

    if (this.tagName === 'CANVAS') {
      this._width = 64;
      this._height = 64;
      this._pixels = new Uint8ClampedArray(64 * 64 * 4);
      this._ctx = new Soft2DContext(this);
    }

    for (const [k, v] of Object.entries(attrs)) {
      this.setAttribute(k, v);
    }
  }
  get width() {
    return this._width || 0;
  }
  set width(v) {
    const n = Math.max(1, Math.floor(Number(v) || 1));
    this._width = n;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * (this._height || 1) * 4);
    }
  }
  get height() {
    return this._height || 0;
  }
  set height(v) {
    const n = Math.max(1, Math.floor(Number(v) || 1));
    this._height = n;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray((this._width || 1) * this._height * 4);
    }
  }
  getContext() {
    return this._ctx || null;
  }
  toDataURL() {
    if (this.tagName !== 'CANVAS') return '';
    return `data:image/png;base64,${encodePngBase64(this._pixels, this._width, this._height)}`;
  }
  get id() {
    return this._attrs.get('id') || '';
  }
  set id(v) {
    this.setAttribute('id', v);
  }
  get className() {
    return this._attrs.get('class') || '';
  }
  set className(v) {
    this.setAttribute('class', v);
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._textContent = String(v ?? '');
  }
  get innerHTML() {
    return this.textContent;
  }
  set innerHTML(v) {
    this.children = [];
    this._textContent = String(v ?? '');
  }
  get firstChild() {
    return this.children[0] || null;
  }
  setAttribute(name, value) {
    const str = String(value ?? '');
    this._attrs.set(name, str);
    if (name === 'class') this.classList._syncFromString(str);
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'hidden') this.hidden = true;
    else if (name === 'checked') this.checked = true;
    else if (name === 'value') this.value = str;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = str;
    }
  }
  getAttribute(name) {
    if (name === 'class') return this._attrs.get('class') || '';
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    else if (name === 'hidden') this.hidden = false;
    else if (name === 'checked') this.checked = false;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      delete this.dataset[camel];
    }
  }
  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  prepend(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
    return child;
  }
  insertBefore(child, ref) {
    if (!ref) return this.appendChild(child);
    if (child.parentNode) child.parentNode.removeChild(child);
    const idx = this.children.indexOf(ref);
    child.parentNode = this;
    if (idx === -1) this.children.push(child);
    else this.children.splice(idx, 0, child);
    return child;
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx !== -1) this.children.splice(idx, 1);
    child.parentNode = null;
    return child;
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
      bubbles: Boolean(ev?.bubbles),
      cancelable: Boolean(ev?.cancelable),
      preventDefault() {},
      stopPropagation() {
        this._stopped = true;
      },
      ...ev,
      target: ev?.target || this,
    };
    let cur = this;
    while (cur) {
      event.currentTarget = cur;
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of Array.from(set)) fn(event);
      }
      if (!event.bubbles || event._stopped) break;
      cur = cur.parentNode;
    }
    return true;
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
  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
    this.dispatchEvent({ type: 'blur', bubbles: false });
    this.dispatchEvent({ type: 'focusout', bubbles: true });
  }
  getBoundingClientRect() {
    return { left: 10, top: 10, width: 64, height: 64, right: 74, bottom: 74 };
  }
  matches(selector) {
    const sel = selector.trim();
    if (sel.startsWith('#')) return this.id === sel.slice(1);
    if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));
    if (sel.startsWith('[') && sel.endsWith(']')) {
      const inner = sel.slice(1, -1);
      const eq = inner.indexOf('=');
      if (eq === -1) return this._attrs.has(inner);
      const k = inner.slice(0, eq).trim();
      const v = inner.slice(eq + 1).trim().replace(/^["']|["']$/g, '');
      return this.getAttribute(k) === v;
    }
    return this.tagName === sel.toUpperCase();
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (typeof cur.matches === 'function' && cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch.matches(selector)) out.push(ch);
        walk(ch);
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
    this.documentElement = new MockElement('html', this);
    this.head = new MockElement('head', this);
    this.body = new MockElement('body', this);
    this.documentElement.appendChild(this.head);
    this.documentElement.appendChild(this.body);
    this.activeElement = null;
    this.location = { search: '' };
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  createElement(tag) {
    return new MockElement(tag, this);
  }
  createElementNS(_ns, tag) {
    return new MockElement(tag, this);
  }
  getElementById(id) {
    const walk = (node) => {
      if (node.id === id) return node;
      for (const ch of node.children) {
        const hit = walk(ch);
        if (hit) return hit;
      }
      return null;
    };
    return walk(this.documentElement);
  }
  querySelectorAll(selector) {
    return this.documentElement.querySelectorAll(selector);
  }
  querySelector(selector) {
    return this.documentElement.querySelector(selector);
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = new MockDocument();
  const bodyMatch = html.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  const bodyHtml = bodyMatch ? bodyMatch[1] : html;
  const cleaned = bodyHtml
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<script[\s\S]*?<\/script>/gi, '');
  const voidTags = new Set(['input', 'img', 'br', 'hr', 'meta', 'link', 'line', 'circle', 'rect', 'polygon', 'polyline', 'path']);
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

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeJsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => 'application/json' },
    async text() {
      return JSON.stringify(body);
    },
    async json() {
      return body;
    },
  };
}

function makeHealthPayload({ status = 'ready', serverKind = 'gpu' } = {}) {
  return {
    status,
    server_kind: serverKind,
    gpu: { available: serverKind === 'gpu', device_name: 'Mock GPU', vram_total_mb: 24576, vram_used_mb: 4096 },
  };
}

function makeCapabilitiesPayload({ streamDiffusion = true } = {}) {
  return {
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    modes: {
      preview: { supported: true, default_steps: 6, default_strength: 0.55, supports_negative_prompt: false },
      finish: { supported: true, default_steps: 25, default_strength: 0.55, supports_region_mask: true, supports_material_masks: true },
      ...(streamDiffusion ? { stream_preview: { supported: true } } : {}),
    },
    reference_image: { supported: true },
    features: {
      cancellation: true,
      stream_diffusion: streamDiffusion,
    },
    ...(streamDiffusion
      ? {
          stream_diffusion: {
            supported: true,
            supports_multi_material: true,
            supports_reference_image: true,
            supports_negative_prompt: true,
            accepts_stream_tags: true,
          },
        }
      : {}),
  };
}

/**
 * Controllable mock fetch that lets each `/generate` request resolve on demand,
 * including testing late-arriving responses that ignore AbortSignal!
 */
function createControllableMockServer({
  streamDiffusion = true,
  ignoreAbortForGenerate = false,
  canvasW = 64,
  canvasH = 64,
} = {}) {
  const pendingGenerates = [];
  const cancelCalls = [];
  const generateCalls = [];

  const fetchImpl = async (url, init = {}) => {
    const urlStr = String(url);
    const method = (init.method || 'GET').toUpperCase();
    if (urlStr.endsWith('/health')) {
      return makeJsonResponse(200, makeHealthPayload());
    }
    if (urlStr.endsWith('/capabilities')) {
      return makeJsonResponse(200, makeCapabilitiesPayload({ streamDiffusion }));
    }
    if (urlStr.includes('/jobs/') && urlStr.endsWith('/cancel') && method === 'POST') {
      const m = urlStr.match(/\/jobs\/([^/]+)\/cancel$/);
      const reqId = m ? decodeURIComponent(m[1]) : '';
      cancelCalls.push(reqId);
      return makeJsonResponse(200, {
        request_id: reqId,
        cancelled: true,
        already_finished: false,
        previous_state: 'running',
      });
    }
    if (urlStr.endsWith('/generate') && method === 'POST') {
      const payload = JSON.parse(init.body || '{}');
      const d = createDeferred();
      const entry = {
        requestId: payload.request_id,
        layerId: payload.layer_id,
        editRevision: payload.edit_revision,
        mode: payload.mode,
        payload,
        aborted: false,
        resolveWithColor(hex = '#22C55E') {
          const b64 = makeSolidPngBase64(canvasW, canvasH, hex);
          d.resolve(
            makeJsonResponse(200, {
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: payload.mode,
              width: canvasW,
              height: canvasH,
              image_png_base64: b64,
              timings: { total_ms: 42, gpu_ms: 30 },
            })
          );
        },
        rejectAbort() {
          const err = new Error('Aborted');
          err.name = 'AbortError';
          d.reject(err);
        },
      };
      if (init.signal) {
        init.signal.addEventListener('abort', () => {
          entry.aborted = true;
          if (!ignoreAbortForGenerate) {
            entry.rejectAbort();
          }
        });
      }
      pendingGenerates.push(entry);
      generateCalls.push(entry);
      return d.promise;
    }
    return makeJsonResponse(404, { error_code: 'NOT_FOUND', message: `Unknown ${urlStr}` });
  };

  return { fetchImpl, pendingGenerates, cancelCalls, generateCalls };
}

async function flushMicrotasks(turns = 8) {
  for (let i = 0; i < turns; i += 1) {
    await Promise.resolve();
  }
}

async function withMockApp(
  {
    canvasW = 64,
    canvasH = 64,
    fetchImpl = null,
    decodePng = null,
    streamDiffusion = true,
    ignoreAbortForGenerate = false,
  } = {},
  fn
) {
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
    removeEventListener(type, fnListener) {
      winListeners.get(type)?.delete(fnListener);
    },
    matchMedia() {
      return { matches: false, addEventListener() {}, removeEventListener() {} };
    },
  };

  const server = fetchImpl
    ? { fetchImpl, pendingGenerates: [], cancelCalls: [], generateCalls: [] }
    : createControllableMockServer({ streamDiffusion, ignoreAbortForGenerate, canvasW, canvasH });

  const defaultDecodePng = async () => {
    const cv = doc.createElement('canvas');
    cv.width = canvasW;
    cv.height = canvasH;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#22C55E';
    ctx.fillRect(0, 0, canvasW, canvasH);
    return cv;
  };

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    localStorage: globalThis.localStorage,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    fetch: globalThis.fetch,
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.localStorage = win.localStorage;
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;
  globalThis.fetch = server.fetchImpl;

  const app = createAssetInkApp(doc, {
    initialView: 'editor',
    editorOptions: {
      autoStartAutoPreview: false,
      fetchImpl: server.fetchImpl,
      decodePng: decodePng || defaultDecodePng,
      decodePngToCanvas: decodePng || defaultDecodePng,
    },
  });
  app.engine.newDocument(canvasW, canvasH);
  if (app.projectSession) {
    app.projectSession.attachActiveProject({
      id: 'test-proj-366',
      name: 'Test Project',
      view: 'editor',
    });
  }

  // Override manualFinish decode helper too so Regenerate works deterministically in Node
  if (app.manualFinish) {
    app.manualFinish._decodePng = decodePng || defaultDecodePng;
  }

  try {
    await fn({ app, doc, win, server });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function paintLayer(layerStore, layerId, hex = '#EF4444', x = 8, y = 8) {
  const layer = layerStore.getLayer(layerId);
  layer.drawingCtx.fillStyle = hex;
  layer.drawingCtx.fillRect(x, y, 16, 16);
  return layerStore.incrementEditRevision(layerId);
}

function collectVisibleStringsAndAria(rootEl) {
  const values = [];
  const walk = (el) => {
    if (el._textContent && el._textContent.trim()) {
      values.push(el._textContent.trim());
    }
    for (const attr of ['aria-label', 'aria-description', 'data-tooltip-title', 'data-tooltip-desc', 'title']) {
      const v = el.getAttribute(attr);
      if (v) values.push(v);
    }
    for (const ch of el.children) walk(ch);
  };
  walk(rootEl);
  return values;
}

// =============================================================================
// 1. Unified `Generate` naming across topbar, Server panel, tooltips & aria-label
// =============================================================================

test('Issue #366 (1): Topbar & Server panel unify naming to Generate with action-focused tooltips and preserve internal/JSON keys', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const topbarWidget = doc.getElementById('editor-topbar-widget');
    const serverPanel = doc.getElementById('editor-connection-panel');
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const panelPauseBtn = doc.getElementById('editor-btn-toggle-pause');
    const statusEl = doc.getElementById('editor-autopreview-status');

    // Initial unpaused state: action-focused "Pause Generate"
    assert.equal(gearBtn.getAttribute('aria-label'), 'Pause Generate');
    assert.equal(gearBtn.getAttribute('data-tooltip-title'), 'Pause Generate');
    assert.equal(gearBtn.getAttribute('data-tooltip-desc'), 'Pause automatic generation across all layers');
    assert.equal(gearBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'idle');
    assert.equal(gearBtn.querySelector('.sr-only').textContent, 'Pause Generate');

    assert.equal(panelPauseBtn.textContent, 'Pause Generate');
    assert.equal(panelPauseBtn.getAttribute('aria-label'), 'Pause Generate');
    assert.equal(panelPauseBtn.getAttribute('data-tooltip-title'), 'Pause Generate');
    assert.equal(panelPauseBtn.getAttribute('aria-pressed'), 'false');
    assert.ok(statusEl.textContent.startsWith('Generate:'), `Expected Generate: prefix, got: ${statusEl.textContent}`);

    // Subhead updated from "Auto-Preview & Job Control" to "Generate & Job Control"
    const subheads = serverPanel.querySelectorAll('.editor-subhead').map((el) => el.textContent);
    assert.ok(subheads.includes('Generate & Job Control'), `Subheads: ${JSON.stringify(subheads)}`);

    // Hover tooltip shows Pause Generate and live-updates to Resume Generate on click
    app.tooltip.showForElement(gearBtn);
    assert.equal(doc.getElementById('ui-tooltip-title').textContent, 'Pause Generate');
    gearBtn.click();
    assert.equal(gearBtn.getAttribute('aria-label'), 'Resume Generate');
    assert.equal(gearBtn.getAttribute('data-tooltip-title'), 'Resume Generate');
    assert.equal(
      gearBtn.getAttribute('data-tooltip-desc'),
      'Resume automatic generation for layers with Generate checked'
    );
    assert.equal(gearBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'paused');
    assert.equal(gearBtn.querySelector('.sr-only').textContent, 'Resume Generate');
    assert.equal(doc.getElementById('ui-tooltip-title').textContent, 'Resume Generate');

    assert.equal(panelPauseBtn.textContent, 'Resume Generate');
    assert.equal(panelPauseBtn.getAttribute('aria-label'), 'Resume Generate');
    assert.equal(panelPauseBtn.getAttribute('aria-pressed'), 'true');

    // Zero "Auto-Preview" or "Auto Preview" user-facing copy in topbar or Server panel
    for (const [label, container] of [
      ['topbar', topbarWidget],
      ['serverPanel', serverPanel],
    ]) {
      const texts = collectVisibleStringsAndAria(container);
      for (const t of texts) {
        assert.equal(
          /auto[\s-]?preview/i.test(t),
          false,
          `${label} must not expose Auto-Preview naming, found: "${t}"`
        );
      }
    }

    // Stream mode telemetry also uses unified Generate naming
    await app.connectionManager.connect();
    app.connectionManager.setAutoPreviewPaused(false);
    app.generationSettings.setPreviewMode('low_latency_sdxl');
    assert.ok(
      statusEl.textContent.startsWith('Generate (Stream):'),
      `Expected Generate (Stream): prefix, got: ${statusEl.textContent}`
    );

    // Internal variable names & saved JSON keys stay unchanged
    app.engine.setLayerAutoPreview('layer_01', true);
    assert.equal(app.layerStore.getLayer('layer_01').autoPreviewEnabled, true);
    assert.equal(typeof app.connectionManager.autoPreviewPaused, 'boolean');
    const saved = JSON.parse(serializeProjectToJson(app));
    assert.equal(saved.layers[0].auto_preview_enabled, true);
    assert.equal(typeof saved.settings.auto_preview_interval_ms, 'number');
  });
});

// =============================================================================
// 2. Gear SVG icon, idle vs paused visual distinction, & prefers-reduced-motion CSS
// =============================================================================

test('Issue #366 (2): Gear SVG replaces play/pause icons with distinct idle/paused/generating states and prefers-reduced-motion CSS', async () => {
  await withMockApp({}, async ({ doc }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const gearSvg = gearBtn.querySelector('.editor-generate-gear-icon');
    const slashSvg = gearBtn.querySelector('.editor-generate-pause-slash');
    const activeDot = gearBtn.querySelector('.editor-generate-active-dot');

    assert.ok(gearSvg, 'Gear SVG icon is mounted');
    assert.equal(gearSvg.tagName, 'SVG');
    assert.ok(slashSvg, 'Paused diagonal slash overlay SVG is mounted');
    assert.ok(activeDot, 'Static reduced-motion active indicator dot is mounted');

    // Verify play/pause paths are completely gone and gear paths exist
    const gearPaths = gearSvg.querySelectorAll('path').map((p) => p.getAttribute('d'));
    assert.equal(gearPaths.length, 2, 'Gear SVG has center ring + teeth paths');
    assert.equal(gearPaths.includes('M6 4l14 8-14 8V4z'), false, 'Play icon removed');
    assert.equal(gearPaths.includes('M10 4H6v16h4V4z'), false, 'Pause bar icon removed');

    // Idle vs paused DOM state distinction when not spinning
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.equal(gearBtn.classList.contains('is-paused'), false);
    assert.equal(gearBtn.getAttribute('aria-pressed'), 'false');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'idle');

    gearBtn.click();
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.equal(gearBtn.classList.contains('is-paused'), true);
    assert.equal(gearBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'paused');
    // Gear SVG node is NOT replaced when toggling pause
    assert.equal(gearBtn.querySelector('.editor-generate-gear-icon'), gearSvg);
  });

  // CSS rules verification (spin animation, paused slash/dimmed style, reduced-motion static fallback, no #btn-regenerate spin)
  const stylesCss = fs.readFileSync(STYLES_CSS_PATH, 'utf8');
  const editorCss = fs.readFileSync(EDITOR_CSS_PATH, 'utf8');
  assert.match(stylesCss, /@keyframes\s+editor-gear-spin\b/);
  assert.match(
    stylesCss,
    /#editor-btn-topbar-pause\.is-generating:not\(\.is-paused\)\s+\.editor-generate-gear-icon\s*\{[^}]*animation:\s*editor-gear-spin\b/
  );
  assert.match(
    stylesCss,
    /#editor-btn-topbar-pause\.is-paused\s+\.editor-generate-pause-slash\s*\{[^}]*opacity:\s*1/
  );
  assert.match(
    stylesCss,
    /#editor-btn-topbar-pause\.is-paused\s+\.editor-generate-gear-icon\s*\{[^}]*animation:\s*none/
  );

  // @media (prefers-reduced-motion: reduce) disables spin and activates static indicator
  const reducedMotionMatch = stylesCss.match(
    /@media\s*\(\s*prefers-reduced-motion:\s*reduce\s*\)\s*\{([\s\S]*?)\n\}/
  );
  assert.ok(reducedMotionMatch, 'web/styles.css must define @media (prefers-reduced-motion: reduce)');
  const rmBlock = reducedMotionMatch[1];
  assert.match(
    rmBlock,
    /#editor-btn-topbar-pause\.is-generating:not\(\.is-paused\)\s+\.editor-generate-gear-icon\s*\{[^}]*animation:\s*none/
  );
  assert.match(
    rmBlock,
    /#editor-btn-topbar-pause\.is-generating:not\(\.is-paused\)\s+\.editor-generate-active-dot\s*\{[^}]*opacity:\s*1/
  );

  // #btn-regenerate (#360) must NEVER have any spin animation
  assert.equal(/#btn-regenerate[^{]*\{[^}]*animation/i.test(stylesCss), false);
  assert.equal(/#btn-regenerate[^{]*\{[^}]*animation/i.test(editorCss), false);
});

// =============================================================================
// 3. No spin when offline, connected/idle, waiting for interval, or paused
// =============================================================================

test('Issue #366 (3): Gear NEVER spins when offline, merely connected/idle, waiting for next interval, or paused; stops on disconnect & Stop', async () => {
  await withMockApp({}, async ({ app, doc, server }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const stopBtn = doc.getElementById('editor-btn-topbar-stop');

    // Offline
    assert.equal(app.connectionManager.isConnected(), false);
    assert.equal(gearBtn.classList.contains('is-generating'), false);

    // Connected & idle (no edits)
    await app.connectionManager.connect();
    assert.equal(app.connectionManager.isConnected(), true);
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'idle');

    // Edited layer with Generate checked, waiting for next 5s update interval (not ticked yet)
    app.engine.setLayerAutoPreview('layer_01', true);
    paintLayer(app.layerStore, 'layer_01', '#2563EB');
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Must NOT spin while waiting for next interval');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'idle');

    // Dispatch -> spins -> Disconnect mid-flight -> stops spinning immediately
    const tick1 = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 1);
    assert.equal(gearBtn.classList.contains('is-generating'), true);
    app.connectionManager.disconnect();
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Disconnect stops gear spin immediately');
    await Promise.allSettled(tick1.promises);

    // Reconnect -> dispatch -> Stop button mid-flight -> stops spinning immediately
    await app.connectionManager.connect();
    paintLayer(app.layerStore, 'layer_01', '#7C3AED', 24, 24);
    const tick2 = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick2.dispatched.length, 1);
    assert.equal(gearBtn.classList.contains('is-generating'), true);
    assert.equal(stopBtn.disabled, false);
    stopBtn.click();
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Stop button stops gear spin immediately');
    await Promise.allSettled(tick2.promises);
    assert.ok(server.cancelCalls.length >= 1);
  });
});

// =============================================================================
// 4. Overlapping multi-layer auto-generate jobs keep spinning continuously without DOM reset
// =============================================================================

test('Issue #366 (4): Overlapping multi-layer auto-generate jobs spin continuously until LAST job finishes with zero SVG DOM or class resets', async () => {
  const decodeGates = [];
  const gatedDecode = async () => {
    const gate = createDeferred();
    decodeGates.push(gate);
    return gate.promise;
  };

  await withMockApp({ decodePng: gatedDecode }, async ({ app, doc, server }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const initialGearSvg = gearBtn.querySelector('.editor-generate-gear-icon');

    // Instrument classList.toggle to verify `.is-generating` is NEVER toggled off/on mid-flight
    const generatingTransitions = [];
    const origToggle = gearBtn.classList.toggle.bind(gearBtn.classList);
    gearBtn.classList.toggle = (name, force) => {
      const res = origToggle(name, force);
      if (name === 'is-generating') generatingTransitions.push(res);
      return res;
    };

    await app.connectionManager.connect();

    // Create 4 layers: enable Generate on Layers 1, 2, 3; leave Layer 4 unchecked
    const l2 = app.engine.addLayer({ name: 'Layer 2', autoPreviewEnabled: true }).layer;
    const l3 = app.engine.addLayer({ name: 'Layer 3', autoPreviewEnabled: true }).layer;
    const l4 = app.engine.addLayer({ name: 'Layer 4', autoPreviewEnabled: false }).layer;
    app.engine.setLayerAutoPreview('layer_01', true);

    paintLayer(app.layerStore, 'layer_01', '#EF4444', 4, 4);
    paintLayer(app.layerStore, l2.id, '#3B82F6', 12, 12);
    paintLayer(app.layerStore, l3.id, '#10B981', 20, 20);
    paintLayer(app.layerStore, l4.id, '#F59E0B', 28, 28);

    const tick = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick.dispatched.length, 3, 'Only the 3 Generate-enabled layers dispatched');
    assert.equal(server.pendingGenerates.length, 3);
    assert.equal(gearBtn.classList.contains('is-generating'), true);
    assert.deepEqual(generatingTransitions, [true]);

    const makeDecodedCanvas = (hex) => {
      const cv = doc.createElement('canvas');
      cv.width = 64;
      cv.height = 64;
      const ctx = cv.getContext('2d');
      ctx.fillStyle = hex;
      ctx.fillRect(0, 0, 64, 64);
      return cv;
    };

    // Finish job 1 (HTTP + decode) while jobs 2 & 3 are still running
    server.pendingGenerates[0].resolveWithColor('#EF4444');
    await flushMicrotasks();
    assert.equal(decodeGates.length, 1);
    decodeGates[0].resolve(makeDecodedCanvas('#EF4444'));
    await flushMicrotasks();
    assert.equal(gearBtn.classList.contains('is-generating'), true, 'Still spinning with 2 jobs left');
    assert.deepEqual(generatingTransitions, [true], 'Must NOT toggle is-generating off/on when job 1 finishes');
    assert.equal(gearBtn.querySelector('.editor-generate-gear-icon'), initialGearSvg, 'Gear SVG DOM node never recreated');

    // Finish job 2 while job 3 is still running
    server.pendingGenerates[1].resolveWithColor('#3B82F6');
    await flushMicrotasks();
    decodeGates[1].resolve(makeDecodedCanvas('#3B82F6'));
    await flushMicrotasks();
    assert.equal(gearBtn.classList.contains('is-generating'), true, 'Still spinning with 1 job left');
    assert.deepEqual(generatingTransitions, [true], 'Must NOT toggle is-generating off/on when job 2 finishes');

    // Resolve job 3 HTTP response, but hold its PNG decode -> MUST STILL SPIN until decode finishes!
    server.pendingGenerates[2].resolveWithColor('#10B981');
    await flushMicrotasks();
    assert.equal(gearBtn.classList.contains('is-generating'), true, 'Still spinning while final PNG decodes');
    assert.deepEqual(generatingTransitions, [true]);

    // Finish final PNG decode -> NOW stops spinning cleanly!
    decodeGates[2].resolve(makeDecodedCanvas('#10B981'));
    await Promise.all(tick.promises);
    await flushMicrotasks();

    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Stops spinning after last job finishes');
    assert.equal(gearBtn.getAttribute('data-generate-state'), 'idle');
    assert.deepEqual(generatingTransitions, [true, false], 'Exactly one true -> false transition across all 3 overlapping jobs');
    assert.equal(gearBtn.querySelector('.editor-generate-gear-icon'), initialGearSvg);
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(app.layerStore.hasFreshPreview(l2.id), true);
    assert.equal(app.layerStore.hasFreshPreview(l3.id), true);
    assert.equal(app.layerStore.hasFreshPreview(l4.id), false);
  });
});

// =============================================================================
// 5. Stream-generation (Mode B & Mode C) spins continuously across stroke_stream -> pen_up_final
// =============================================================================

test('Issue #366 (5): Stream-generation (Mode B & Mode C) spins gear continuously including stroke_stream -> pen_up_final handoff', async () => {
  await withMockApp({ streamDiffusion: true }, async ({ app, doc, server }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const initialGearSvg = gearBtn.querySelector('.editor-generate-gear-icon');

    const generatingTransitions = [];
    const origToggle = gearBtn.classList.toggle.bind(gearBtn.classList);
    gearBtn.classList.toggle = (name, force) => {
      const res = origToggle(name, force);
      if (name === 'is-generating') generatingTransitions.push(res);
      return res;
    };

    await app.connectionManager.connect();
    app.engine.setLayerAutoPreview('layer_01', true);

    // --- Mode B (low_latency_sdxl) ---
    app.generationSettings.setPreviewMode('low_latency_sdxl');
    assert.equal(gearBtn.classList.contains('is-generating'), false);

    app.streamPreview.notifyStrokeStart({ layerId: 'layer_01', strokeId: 's1', tool: 'brush' });
    paintLayer(app.layerStore, 'layer_01', '#2563EB', 6, 6);
    assert.equal(server.pendingGenerates.length, 1);
    assert.equal(gearBtn.classList.contains('is-generating'), true, 'Gear spins during Mode B stroke_stream');
    assert.deepEqual(generatingTransitions, [true]);

    // End stroke while stroke_stream is STILL in-flight -> supersedes with pen_up_final with ZERO spin flicker!
    const endRes = app.streamPreview.commitStrokeEnd({
      layerId: 'layer_01',
      strokeId: 's1',
      tool: 'brush',
      draw: () => paintLayer(app.layerStore, 'layer_01', '#1D4ED8', 12, 12),
    });
    assert.equal(endRes.dispatched, true);
    assert.equal(server.pendingGenerates.length, 2);
    assert.equal(gearBtn.classList.contains('is-generating'), true);
    assert.deepEqual(
      generatingTransitions,
      [true],
      'Gear must stay continuously spinning across stroke_stream -> pen_up_final handoff'
    );

    // Resolve final frame -> stops spinning
    server.pendingGenerates[1].resolveWithColor('#60A5FA');
    await app.streamPreview.waitForIdle();
    await flushMicrotasks();
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.deepEqual(generatingTransitions, [true, false]);
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), true);

    // --- Mode C (stream_diffusion) ---
    generatingTransitions.length = 0;
    app.generationSettings.setPreviewMode('stream_diffusion');
    paintLayer(app.layerStore, 'layer_01', '#EC4899', 24, 24);
    assert.equal(server.pendingGenerates.length, 3);
    assert.equal(gearBtn.classList.contains('is-generating'), true, 'Gear spins during Mode C stream_diffusion');
    server.pendingGenerates[2].resolveWithColor('#F472B6');
    await app.streamPreview.waitForIdle();
    await flushMicrotasks();
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.deepEqual(generatingTransitions, [true, false]);
    assert.equal(gearBtn.querySelector('.editor-generate-gear-icon'), initialGearSvg);
  });
});

// =============================================================================
// 6. Pause drops late responses (HTTP-late & decode-late, auto & stream), preserves GPU/drawing/Regenerate, and Resume preserves per-layer checkboxes
// =============================================================================

test('Issue #366 (6a): Clicking gear pauses all layers, stops spin immediately, and drops late-arriving auto & stream responses (even if fetch ignores AbortSignal or is mid-decode)', async () => {
  const decodeGates = [];
  const gatedDecode = async () => {
    const gate = createDeferred();
    decodeGates.push(gate);
    return gate.promise;
  };

  // ignoreAbortForGenerate=true forces late HTTP responses to arrive AFTER pause!
  await withMockApp({ ignoreAbortForGenerate: true, decodePng: gatedDecode }, async ({ app, doc, server }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    await app.connectionManager.connect();

    const l2 = app.engine.addLayer({ name: 'Layer 2', autoPreviewEnabled: true }).layer;
    const l3 = app.engine.addLayer({ name: 'Layer 3', autoPreviewEnabled: false }).layer;
    app.engine.setLayerAutoPreview('layer_01', true);

    paintLayer(app.layerStore, 'layer_01', '#EF4444', 4, 4);
    paintLayer(app.layerStore, l2.id, '#3B82F6', 12, 12);
    paintLayer(app.layerStore, l3.id, '#F59E0B', 20, 20);

    // Start 2 overlapping auto-generate jobs
    const tick1 = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 2);
    assert.equal(gearBtn.classList.contains('is-generating'), true);

    // Let job 1 reach async PNG decode stage while job 2 is still awaiting HTTP response
    server.pendingGenerates[0].resolveWithColor('#22C55E');
    await flushMicrotasks();
    assert.equal(decodeGates.length, 1, 'Job 1 is now mid-PNG-decode');

    // Click the gear to PAUSE!
    gearBtn.click();
    assert.equal(app.connectionManager.isAutoPreviewPaused(), true);
    assert.equal(gearBtn.classList.contains('is-paused'), true);
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Spin stops immediately on pause');
    assert.equal(gearBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(gearBtn.getAttribute('aria-label'), 'Resume Generate');
    assert.equal(app.connectionManager.isConnected(), true, 'GPU connection stays alive on pause');
    assert.equal(app.connectionManager.isGeneratable(), true, 'Server remains generatable on pause');

    // Now resolve BOTH late responses: job 1 finishes PNG decode late, job 2 HTTP resolves late!
    const lateCanvas = doc.createElement('canvas');
    lateCanvas.width = 64;
    lateCanvas.height = 64;
    lateCanvas.getContext('2d').fillStyle = '#22C55E';
    lateCanvas.getContext('2d').fillRect(0, 0, 64, 64);
    decodeGates[0].resolve(lateCanvas);
    server.pendingGenerates[1].resolveWithColor('#22C55E');

    await Promise.all(tick1.promises);
    await flushMicrotasks();

    // Neither late response updated the canvas!
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), false, 'Mid-decode late auto response MUST NOT update canvas');
    assert.equal(app.layerStore.hasFreshPreview(l2.id), false, 'Late HTTP auto response MUST NOT update canvas');

    // Additional interval ticks while paused dispatch 0 requests
    const pausedTick = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(pausedTick.dispatched.length, 0);
    assert.equal(server.generateCalls.length, 2);

    // Resume via gear click -> preserves EXACT per-layer Generate checkboxes (true, true, false) and dispatches dirty enabled layers!
    gearBtn.click();
    assert.equal(app.connectionManager.isAutoPreviewPaused(), false);
    assert.equal(gearBtn.classList.contains('is-paused'), false);
    assert.equal(gearBtn.getAttribute('aria-label'), 'Pause Generate');

    assert.equal(app.layerStore.getLayer('layer_01').autoPreviewEnabled, true);
    assert.equal(app.layerStore.getLayer(l2.id).autoPreviewEnabled, true);
    assert.equal(app.layerStore.getLayer(l3.id).autoPreviewEnabled, false);

    // Verify Layers panel DOM checkboxes also preserved exact state
    const layerRows = doc.getElementById('layers-list').children;
    const domCheckedById = Object.fromEntries(
      layerRows.map((row) => [
        row.dataset.layerId,
        row.querySelector('.layer-auto-toggle').querySelector('input').checked,
      ])
    );
    assert.deepEqual(domCheckedById, {
      layer_01: true,
      [l2.id]: true,
      [l3.id]: false,
    });

    // Resume dispatched ONLY Layer 1 & Layer 2 (NOT Layer 3!)
    assert.equal(server.generateCalls.length, 4);
    assert.equal(gearBtn.classList.contains('is-generating'), true);
    server.pendingGenerates[2].resolveWithColor('#22C55E');
    server.pendingGenerates[3].resolveWithColor('#3B82F6');
    await flushMicrotasks();
    decodeGates[1].resolve(lateCanvas);
    decodeGates[2].resolve(lateCanvas);
    await flushMicrotasks();

    assert.equal(gearBtn.classList.contains('is-generating'), false);
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(app.layerStore.hasFreshPreview(l2.id), true);
    assert.equal(app.layerStore.hasFreshPreview(l3.id), false);
  });
});

test('Issue #366 (6b): Pausing during stream-generation drops late stream response, and pausing preserves drawing & manual Regenerate without spinning #btn-regenerate', async () => {
  await withMockApp({ ignoreAbortForGenerate: true }, async ({ app, doc, server }) => {
    const gearBtn = doc.getElementById('editor-btn-topbar-pause');
    const regenBtn = doc.getElementById('btn-regenerate');

    await app.connectionManager.connect();
    app.engine.setLayerAutoPreview('layer_01', true);

    // Step 1: Produce a clean baseline preview on Layer 1 so Regenerate becomes enabled
    paintLayer(app.layerStore, 'layer_01', '#EF4444', 6, 6);
    const baselineTick = app.autoPreview.tick({ reason: 'interval' });
    assert.equal(baselineTick.dispatched.length, 1);
    server.pendingGenerates[0].resolveWithColor('#22C55E');
    await Promise.all(baselineTick.promises);
    await flushMicrotasks();
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(regenBtn.disabled, false, 'Regenerate is enabled once preview is ready');

    // Step 2: Switch to Stream mode (Mode B), trigger stream generation on Layer 2, then PAUSE mid-flight!
    const l2 = app.engine.addLayer({ name: 'Layer 2', autoPreviewEnabled: true }).layer;
    app.generationSettings.setPreviewMode('low_latency_sdxl');
    paintLayer(app.layerStore, l2.id, '#3B82F6', 10, 10);
    assert.equal(server.pendingGenerates.length, 2);
    assert.equal(gearBtn.classList.contains('is-generating'), true);

    // Pause via gear click -> stops spinning immediately, late stream response dropped!
    gearBtn.click();
    assert.equal(gearBtn.classList.contains('is-paused'), true);
    assert.equal(gearBtn.classList.contains('is-generating'), false);
    server.pendingGenerates[1].resolveWithColor('#3B82F6');
    await app.streamPreview.waitForIdle();
    await flushMicrotasks();
    assert.equal(app.layerStore.hasFreshPreview(l2.id), false, 'Late stream response MUST NOT update canvas after pause');

    // Step 3: While paused, GPU stays connected, normal drawing works on Layer 2 without dispatching
    assert.equal(app.connectionManager.isConnected(), true);
    const revBeforeDraw = app.layerStore.getLayer(l2.id).editRevision;
    paintLayer(app.layerStore, l2.id, '#A855F7', 22, 22);
    assert.equal(app.layerStore.getLayer(l2.id).editRevision, revBeforeDraw + 1, 'Normal drawing works while paused');
    assert.equal(server.generateCalls.length, 2, 'Drawing while paused sends 0 automatic requests');

    // Step 4: Switch back to Layer 1 and trigger manual Regenerate WHILE PAUSED!
    app.engine.setActiveLayer('layer_01');
    assert.equal(regenBtn.disabled, false, 'Manual Regenerate remains available while paused');
    regenBtn.click();
    await flushMicrotasks();

    assert.equal(server.generateCalls.length, 3, 'Manual Regenerate dispatches finish request while paused');
    assert.equal(server.pendingGenerates[2].mode, 'finish');
    assert.equal(regenBtn.disabled, true);
    assert.equal(regenBtn.getAttribute('aria-busy'), 'true');
    assert.equal(regenBtn.classList.contains('is-generating'), false, '#btn-regenerate must NEVER spin (#360)');
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Gear must NOT spin during manual Regenerate');
    assert.equal(gearBtn.classList.contains('is-paused'), true);

    server.pendingGenerates[2].resolveWithColor('#06B6D4');
    await flushMicrotasks(16);

    assert.equal(regenBtn.disabled, false, 'Regenerate re-enables cleanly after completion');
    assert.equal(regenBtn.getAttribute('aria-busy'), null);
    assert.equal(app.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(app.connectionManager.isAutoPreviewPaused(), true, 'Manual Regenerate keeps Generate paused');

    // Step 5: Manual Regenerate while UNPAUSED also NEVER spins gear or #btn-regenerate
    app.generationSettings.setPreviewMode('poll_5s');
    app.engine.setLayerAutoPreview(l2.id, false); // keep l2 off so resume doesn't auto-dispatch l2
    gearBtn.click(); // resume (layer_01 is already clean in autoPreview, so gear stays idle)
    assert.equal(app.connectionManager.isAutoPreviewPaused(), false);
    assert.equal(gearBtn.classList.contains('is-generating'), false);

    regenBtn.click();
    await flushMicrotasks();
    assert.equal(server.generateCalls.length, 4);
    assert.equal(regenBtn.getAttribute('aria-busy'), 'true');
    assert.equal(regenBtn.classList.contains('is-generating'), false, '#btn-regenerate never spins');
    assert.equal(gearBtn.classList.contains('is-generating'), false, 'Gear does not spin for manual Regenerate');
    server.pendingGenerates[3].resolveWithColor('#14B8A6');
    await flushMicrotasks(16);
    assert.equal(regenBtn.disabled, false);
  });
});
