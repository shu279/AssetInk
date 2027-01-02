/**
 * Executable Node.js (v24+) automated verification suite for Issue #357:
 * Flip Horizontal, Flip Vertical, Copy (⌘C), and Paste (⌘V) for Lasso selection,
 * Rectangular Marquee selection, and whole-layer targets within the same layer.
 *
 * Uses a real pixel-backed RGBA software 2D canvas + real RFC 2083 8-bit straight-alpha
 * RGBA PNG encoder/decoder (via `node:zlib`) to verify exact pixel & `semanticMask`
 * invariants across all 10 acceptance criteria.
 *
 * Run with: node --test tests/web/test_flip_copy_paste_357.mjs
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
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Real 8-bit RGBA PNG Encoder/Decoder (for real .assetink.json save/reload)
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
  const pngBuf = Buffer.concat([
    sig,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]);
  return pngBuf.toString('base64');
}

function decodePngBase64ToSoftCanvas(pngBase64) {
  const rawB64 = pngBase64.startsWith('data:image/png;base64,')
    ? pngBase64.slice('data:image/png;base64,'.length)
    : pngBase64;
  const buf = Buffer.from(rawB64, 'base64');
  assert.deepEqual([...buf.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  let pos = 8;
  let width = 0;
  let height = 0;
  const idatParts = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString('ascii');
    const data = buf.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const inflated = zlib.inflateSync(Buffer.concat(idatParts));
  const rowStride = width * 4;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
  };
  for (let y = 0; y < height; y += 1) {
    const filter = inflated[y * (rowStride + 1)];
    const srcRow = y * (rowStride + 1) + 1;
    const dstRow = y * rowStride;
    const prevRow = (y - 1) * rowStride;
    for (let x = 0; x < rowStride; x += 1) {
      const raw = inflated[srcRow + x];
      const left = x >= 4 ? rgba[dstRow + x - 4] : 0;
      const up = y > 0 ? rgba[prevRow + x] : 0;
      const upLeft = y > 0 && x >= 4 ? rgba[prevRow + x - 4] : 0;
      let val = raw;
      if (filter === 1) val = (raw + left) & 0xff;
      else if (filter === 2) val = (raw + up) & 0xff;
      else if (filter === 3) val = (raw + ((left + up) >>> 1)) & 0xff;
      else if (filter === 4) val = (raw + paeth(left, up, upLeft)) & 0xff;
      rgba[dstRow + x] = val;
    }
  }
  return { width, height, _pixels: rgba };
}

// =============================================================================
// Pixel-Backed Soft2DContext & Mock DOM Harness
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
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
    }
  }
}

function parseColorRgba(colorStr) {
  if (!colorStr || typeof colorStr !== 'string') return [0, 0, 0, 255];
  const s = colorStr.trim();
  if (s.startsWith('#')) {
    const rgb = parseHexColor(s);
    return [rgb.r, rgb.g, rgb.b, 255];
  }
  const m = s.match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/i);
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

function compositePixel(buf, idx, sr, sg, sb, sa, op) {
  if (op === 'copy') {
    buf[idx] = sr;
    buf[idx + 1] = sg;
    buf[idx + 2] = sb;
    buf[idx + 3] = Math.round(sa * 255);
    return;
  }
  if (sa <= 0) return;
  if (op === 'destination-out') {
    const da = buf[idx + 3] / 255;
    const outA = da * (1 - sa);
    buf[idx + 3] = Math.round(outA * 255);
    if (buf[idx + 3] === 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
    }
    return;
  }
  const da = buf[idx + 3] / 255;
  const outA = sa + da * (1 - sa);
  if (outA <= 0) return;
  const dr = buf[idx];
  const dg = buf[idx + 1];
  const db = buf[idx + 2];
  buf[idx] = Math.round((sr * sa + dr * da * (1 - sa)) / outA);
  buf[idx + 1] = Math.round((sg * sa + dg * da * (1 - sa)) / outA);
  buf[idx + 2] = Math.round((sb * sa + db * da * (1 - sa)) / outA);
  buf[idx + 3] = Math.round(outA * 255);
}

class Soft2DContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.globalAlpha = 1.0;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this._stack = [];
    this._path = [];
    this._matrix = [1, 0, 0, 1, 0, 0];
  }

  _ensureBuffer() {
    const w = Math.max(0, Number(this.canvas.width) || 0);
    const h = Math.max(0, Number(this.canvas.height) || 0);
    const expected = w * h * 4;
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
      matrix: [...this._matrix],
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
    this._matrix = st.matrix;
  }
  setTransform(a = 1, b = 0, c = 0, d = 1, e = 0, f = 0) {
    this._matrix = [a, b, c, d, e, f];
  }
  resetTransform() {
    this._matrix = [1, 0, 0, 1, 0, 0];
  }
  scale(sx, sy) {
    const m = this._matrix;
    m[0] *= sx;
    m[1] *= sx;
    m[2] *= sy;
    m[3] *= sy;
  }
  translate(tx, ty) {
    const m = this._matrix;
    m[4] += m[0] * tx + m[2] * ty;
    m[5] += m[1] * tx + m[3] * ty;
  }
  rotate(angle) {
    const rawCos = Math.cos(angle);
    const rawSin = Math.sin(angle);
    const cos = Math.abs(rawCos) < 1e-12 ? 0 : rawCos;
    const sin = Math.abs(rawSin) < 1e-12 ? 0 : rawSin;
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
  createPattern() {
    return { __pattern: true };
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
      const rowOff = py * cw;
      for (let px = x0; px < x1; px += 1) {
        const idx = (rowOff + px) * 4;
        buf[idx] = 0;
        buf[idx + 1] = 0;
        buf[idx + 2] = 0;
        buf[idx + 3] = 0;
      }
    }
  }
  fillRect(x, y, w, h) {
    if (this.fillStyle && typeof this.fillStyle === 'object') return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [r, g, b, aByte] = parseColorRgba(this.fillStyle);
    const sa = (aByte / 255) * this.globalAlpha;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const rowOff = py * cw;
      for (let px = x0; px < x1; px += 1) {
        compositePixel(buf, (rowOff + px) * 4, r, g, b, sa, this.globalCompositeOperation);
      }
    }
  }
  beginPath() {
    this._path = [];
  }
  moveTo(x, y) {
    this._path.push({ op: 'move', x, y });
  }
  lineTo(x, y) {
    this._path.push({ op: 'line', x, y });
  }
  closePath() {
    this._path.push({ op: 'close' });
  }
  arc(cx, cy, r) {
    this._path.push({ op: 'arc', cx, cy, r });
  }
  fill() {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [r, g, b, aByte] = parseColorRgba(this.fillStyle);
    const sa = (aByte / 255) * this.globalAlpha;
    const arcItem = this._path.find((p) => p.op === 'arc');
    if (arcItem) {
      const { cx, cy, r: rad } = arcItem;
      const x0 = Math.max(0, Math.floor(cx - rad - 1));
      const y0 = Math.max(0, Math.floor(cy - rad - 1));
      const x1 = Math.min(cw - 1, Math.ceil(cx + rad + 1));
      const y1 = Math.min(ch - 1, Math.ceil(cy + rad + 1));
      const rSq = rad * rad;
      for (let py = y0; py <= y1; py += 1) {
        for (let px = x0; px <= x1; px += 1) {
          const dx = px + 0.5 - cx;
          const dy = py + 0.5 - cy;
          if (dx * dx + dy * dy <= rSq) {
            compositePixel(buf, (py * cw + px) * 4, r, g, b, sa, this.globalCompositeOperation);
          }
        }
      }
      return;
    }
    const poly = this._path.filter((p) => p.op === 'move' || p.op === 'line');
    if (poly.length < 3) return;
    let minX = cw;
    let minY = ch;
    let maxX = -1;
    let maxY = -1;
    for (const pt of poly) {
      if (pt.x < minX) minX = pt.x;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.y > maxY) maxY = pt.y;
    }
    const x0 = Math.max(0, Math.floor(minX));
    const y0 = Math.max(0, Math.floor(minY));
    const x1 = Math.min(cw - 1, Math.ceil(maxX));
    const y1 = Math.min(ch - 1, Math.ceil(maxY));
    for (let py = y0; py <= y1; py += 1) {
      const sy = py + 0.5;
      for (let px = x0; px <= x1; px += 1) {
        const sx = px + 0.5;
        let inside = false;
        for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
          const xi = poly[i].x;
          const yi = poly[i].y;
          const xj = poly[j].x;
          const yj = poly[j].y;
          const intersect =
            yi > sy !== yj > sy && sx < ((xj - xi) * (sy - yi)) / (yj - yi) + xi;
          if (intersect) inside = !inside;
        }
        if (inside) {
          compositePixel(buf, (py * cw + px) * 4, r, g, b, sa, this.globalCompositeOperation);
        }
      }
    }
  }
  createImageData(w, h) {
    return new SoftImageData(w, h);
  }
  getImageData(x = 0, y = 0, w = this.canvas.width, h = this.canvas.height) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const out = new Uint8ClampedArray(w * h * 4);
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= ch) continue;
      for (let col = 0; col < w; col += 1) {
        const sx = x + col;
        if (sx < 0 || sx >= cw) continue;
        const sp = (sy * cw + sx) * 4;
        const dp = (row * w + col) * 4;
        out[dp] = buf[sp];
        out[dp + 1] = buf[sp + 1];
        out[dp + 2] = buf[sp + 2];
        out[dp + 3] = buf[sp + 3];
      }
    }
    return new SoftImageData(out, w, h);
  }
  putImageData(imgData, dx = 0, dy = 0) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const w = imgData.width;
    const h = imgData.height;
    const src = imgData.data;
    for (let row = 0; row < h; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < w; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= cw) continue;
        const sp = (row * w + col) * 4;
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
    const w = dw === undefined ? sw : dw;
    const h = dh === undefined ? sh : dh;
    const [a, b, c, d, e, f] = this._matrix;
    const det = a * d - b * c;
    if (Math.abs(det) < 1e-12 || w <= 0 || h <= 0) return;

    const corners = [
      [dx, dy],
      [dx + w, dy],
      [dx, dy + h],
      [dx + w, dy + h],
    ];
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const [cx0, cy0] of corners) {
      const tx0 = a * cx0 + c * cy0 + e;
      const ty0 = b * cx0 + d * cy0 + f;
      if (tx0 < minX) minX = tx0;
      if (tx0 > maxX) maxX = tx0;
      if (ty0 < minY) minY = ty0;
      if (ty0 > maxY) maxY = ty0;
    }
    const x0 = Math.max(0, Math.floor(minX));
    const y0 = Math.max(0, Math.floor(minY));
    const x1 = Math.min(cw, Math.ceil(maxX));
    const y1 = Math.min(ch, Math.ceil(maxY));
    for (let ty = y0; ty < y1; ty += 1) {
      const py = ty + 0.5;
      for (let tx = x0; tx < x1; tx += 1) {
        const px = tx + 0.5;
        const rx = px - e;
        const ry = py - f;
        const lx = (d * rx - c * ry) / det;
        const ly = (-b * rx + a * ry) / det;
        const u = (lx - dx) / w;
        const v = (ly - dy) / h;
        if (u < 0 || u >= 1 || v < 0 || v >= 1) continue;
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(u * sw)));
        const sy = Math.min(sh - 1, Math.max(0, Math.floor(v * sh)));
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

class MockClassList {
  constructor(initial = '') {
    this._set = new Set(String(initial || '').split(/\s+/).filter(Boolean));
  }
  add(...tokens) {
    for (const t of tokens) if (t) this._set.add(t);
  }
  remove(...tokens) {
    for (const t of tokens) this._set.delete(t);
  }
  toggle(token, force) {
    if (force === undefined) {
      if (this._set.has(token)) {
        this._set.delete(token);
        return false;
      }
      this._set.add(token);
      return true;
    }
    if (force) this._set.add(token);
    else this._set.delete(token);
    return Boolean(force);
  }
  contains(token) {
    return this._set.has(token);
  }
  _resetFromString(str) {
    this._set = new Set(String(str || '').split(/\s+/).filter(Boolean));
  }
  toString() {
    return [...this._set].join(' ');
  }
}

function matchesSimpleSelector(el, selector) {
  if (!el || !selector) return false;
  for (const part of selector.split(',').map((s) => s.trim())) {
    if (!part) continue;
    let ok = true;
    const idMatch = part.match(/#([a-zA-Z0-9_-]+)/);
    if (idMatch && el.id !== idMatch[1]) ok = false;
    const tagMatch = part.match(/^([a-zA-Z0-9-]+)/);
    if (tagMatch && el.tagName.toLowerCase() !== tagMatch[1].toLowerCase()) ok = false;
    for (const cm of part.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      if (!el.classList.contains(cm[1])) ok = false;
    }
    for (const am of part.matchAll(/\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]/g)) {
      const attrVal = el.getAttribute(am[1]);
      if (attrVal === null) ok = false;
      else if (am[2] !== undefined && attrVal !== am[2]) ok = false;
    }
    if (ok) return true;
  }
  return false;
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName || 'div').toUpperCase();
    this.ownerDocument = ownerDocument;
    this.children = [];
    this.parentNode = null;
    this.style = {
      _props: new Map(),
      setProperty(k, v) {
        this._props.set(k, String(v));
      },
      getPropertyValue(k) {
        return this._props.get(k) || '';
      },
      removeProperty(k) {
        this._props.delete(k);
      },
    };
    this.dataset = {};
    this._attrs = new Map();
    this.classList = new MockClassList('');
    this._captureListeners = new Map();
    this._bubbleListeners = new Map();
    this._textContent = '';
    this._innerHTML = '';
    this.disabled = false;
    this.hidden = false;
    this.checked = false;
    this.open = false;
    this.value = '';
    this.isContentEditable = false;
    this.width = 0;
    this.height = 0;
    this._pixels = null;
    this._ctx2d = null;
    this._rect = { left: 0, top: 0, width: 100, height: 40, right: 100, bottom: 40 };
    this._capturedPointers = new Set();

    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') this.classList._resetFromString(v);
      else if (k === 'disabled') this.disabled = true;
      else if (k === 'hidden') this.hidden = true;
      else if (k === 'checked') this.checked = true;
      else if (k === 'open') this.open = true;
      else if (k === 'contenteditable') {
        this._attrs.set(k, String(v));
        this.isContentEditable = v === '' || v === 'true' || v === 'plaintext-only';
      } else if (k === 'value') {
        this.value = String(v);
        this._attrs.set(k, String(v));
      } else if (k === 'width') {
        this.width = Number(v) || 0;
        this._attrs.set(k, String(v));
      } else if (k === 'height') {
        this.height = Number(v) || 0;
        this._attrs.set(k, String(v));
      } else if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[camel] = String(v);
        this._attrs.set(k, String(v));
      } else {
        this._attrs.set(k, String(v));
      }
    }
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
    else if (name === 'hidden') this.hidden = true;
    else if (name === 'contenteditable') {
      this.isContentEditable = str === '' || str === 'true' || str === 'plaintext-only';
    } else if (name === 'value') this.value = str;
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
    if (name === 'hidden') this.hidden = false;
    if (name === 'open') this.open = false;
    if (name === 'contenteditable') this.isContentEditable = false;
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
    if (!event.preventDefault) event.preventDefault = () => { event.defaultPrevented = true; };
    if (!event.stopPropagation) event.stopPropagation = () => { event._stopped = true; };
    const chain = [];
    let cur = this;
    while (cur) {
      chain.unshift(cur);
      cur = cur.parentNode;
    }
    for (const node of chain) {
      if (event._stopped) break;
      const set = node._captureListeners.get(event.type);
      if (set) for (const fn of [...set]) { fn(event); if (event._stopped) break; }
    }
    for (let i = chain.length - 1; i >= 0; i -= 1) {
      if (event._stopped) break;
      const node = chain[i];
      const set = node._bubbleListeners.get(event.type);
      if (set) for (const fn of [...set]) { fn(event); if (event._stopped) break; }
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
  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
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

  const voidTags = new Set(['input', 'path', 'br', 'hr', 'img', 'meta', 'link', 'line', 'rect', 'circle', 'polygon', 'polyline']);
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

async function withStudioApp({ canvasW = 64, canvasH = 64, dpr = 1 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const winCapture = new Map();
  const winBubble = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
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
        target: doc.activeElement || doc.body,
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
        stopPropagation() {},
        ...init,
      };
      const capSet = winCapture.get('keydown');
      if (capSet) for (const l of [...capSet]) l(ev);
      const bubSet = winBubble.get('keydown');
      if (bubSet) for (const l of [...bubSet]) l(ev);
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
  const vpRect = { left: 0, top: 0, width: canvasW, height: canvasH, right: canvasW, bottom: canvasH };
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

  const app = createAssetInkApp(doc, { initialView: 'editor', autoSaveEnabled: false });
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
// Pixel & Layer Helpers
// =============================================================================

function setPixel(layer, target, x, y, [r, g, b, a], matId = 0) {
  const ctx = target === 'committed' ? layer.committedCtx : layer.drawingCtx;
  const w = ctx.canvas.width;
  const buf = ctx._ensureBuffer();
  const p = (y * w + x) * 4;
  buf[p] = r;
  buf[p + 1] = g;
  buf[p + 2] = b;
  buf[p + 3] = a;
  if (matId !== null && matId !== undefined) {
    layer.semanticMask.data[y * w + x] = matId;
  }
}

function getPixel(layer, target, x, y) {
  const ctx = target === 'committed' ? layer.committedCtx : layer.drawingCtx;
  const w = ctx.canvas.width;
  const buf = ctx._ensureBuffer();
  const p = (y * w + x) * 4;
  return [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]];
}

function getSemantic(layer, x, y) {
  const w = layer.drawingCanvas.width;
  return layer.semanticMask.data[y * w + x];
}

function paintRect(layer, target, x, y, width, height, rgba, matId = 0) {
  for (let py = y; py < y + height; py += 1) {
    for (let px = x; px < x + width; px += 1) {
      setPixel(layer, target, px, py, rgba, matId);
    }
  }
}

function snapshotLayer(layer) {
  const w = layer.drawingCanvas.width;
  const h = layer.drawingCanvas.height;
  return {
    drawing: new Uint8ClampedArray(layer.drawingCtx.getImageData(0, 0, w, h).data),
    committed: new Uint8ClampedArray(layer.committedCtx.getImageData(0, 0, w, h).data),
    semantic: new Uint16Array(layer.semanticMask.data),
    editRevision: layer.editRevision,
  };
}

function countDiffPixels(bufA, bufB) {
  let diffs = 0;
  for (let i = 0; i < bufA.length; i += 4) {
    if (
      bufA[i] !== bufB[i] ||
      bufA[i + 1] !== bufB[i + 1] ||
      bufA[i + 2] !== bufB[i + 2] ||
      bufA[i + 3] !== bufB[i + 3]
    ) {
      diffs += 1;
    }
  }
  return diffs;
}

// =============================================================================
// 1. Contextual Left-Rail Buttons, Tooltips & Paste Disabled State
// =============================================================================

test('AC1 & AC2: Contextual left-rail buttons show only for active selection or non-empty Move target, with tooltips and Paste disabled gating', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const group = doc.getElementById('tool-rail-selection-actions');
    const btnFlipH = doc.getElementById('btn-flip-horizontal');
    const btnFlipV = doc.getElementById('btn-flip-vertical');
    const btnCopy = doc.getElementById('btn-copy-selection');
    const btnPaste = doc.getElementById('btn-paste-selection');

    assert.ok(group, '#tool-rail-selection-actions exists in .tool-rail');
    assert.ok(btnFlipH && btnFlipV && btnCopy && btnPaste, 'All 4 contextual icon buttons exist');

    // Verify SVG icons & rich English hover tooltips (with ⌘C / ⌘V shortcuts on Copy / Paste)
    for (const btn of [btnFlipH, btnFlipV, btnCopy, btnPaste]) {
      assert.ok(btn.querySelector('svg'), `#${btn.id} has inline SVG icon`);
      assert.ok((btn.getAttribute('data-tooltip-title') || '').trim().length > 0);
      assert.ok((btn.getAttribute('data-tooltip-desc') || '').trim().length > 0);
      assert.equal(btn.getAttribute('data-tooltip-placement'), 'right');
      assert.equal(btn.getAttribute('title'), null);
    }
    assert.equal(btnCopy.getAttribute('data-tooltip-shortcut'), '⌘C');
    assert.equal(btnPaste.getAttribute('data-tooltip-shortcut'), '⌘V');

    // Initial empty canvas on Brush -> hidden
    assert.equal(group.classList.contains('is-hidden'), true);
    assert.equal(group.hidden, true);
    assert.equal(btnPaste.disabled, true);

    // Move tool on EMPTY layer -> still hidden!
    app.engine.setTool(TOOLS.MOVE);
    assert.equal(group.classList.contains('is-hidden'), true);
    assert.equal(group.hidden, true);

    // Paint content on Layer 1 -> Brush tool (no selection) stays hidden, Move tool shows group
    const layer1 = app.layerStore.getActiveLayer();
    paintRect(layer1, 'drawing', 8, 8, 10, 10, [220, 40, 40, 255], 1);
    app.layerStore.incrementEditRevision(layer1.id);

    app.engine.setTool(TOOLS.BRUSH);
    assert.equal(group.classList.contains('is-hidden'), true);

    app.engine.setTool(TOOLS.MOVE);
    assert.equal(group.classList.contains('is-hidden'), false);
    assert.equal(group.hidden, false);
    assert.equal(btnFlipH.disabled, false);
    assert.equal(btnFlipV.disabled, false);
    assert.equal(btnCopy.disabled, false);
    assert.equal(btnPaste.disabled, true, 'Paste disabled before copying');

    // Copy enables Paste on same layer
    btnCopy.click();
    assert.equal(btnPaste.disabled, false, 'Paste enabled after Copy on same layer');

    // Switch to Layer 2 -> Paste disabled immediately
    const addRes = app.engine.addLayer({ name: 'Layer 2' });
    const layer2 = addRes.layer;
    paintRect(layer2, 'drawing', 4, 4, 6, 6, [30, 140, 220, 255], 1);
    app.layerStore.incrementEditRevision(layer2.id);
    assert.equal(btnPaste.disabled, true, 'Paste disabled on another layer');

    // Switch back to Layer 1 -> Paste re-enabled
    app.engine.setActiveLayer(layer1.id);
    assert.equal(btnPaste.disabled, false, 'Paste re-enabled on copied layer');

    // Active selection over EMPTY region -> group visible, Flip/Copy disabled, never widens to whole layer
    app.engine.setTool(TOOLS.BRUSH);
    app.lassoTool.setRect({ x: 30, y: 30, width: 10, height: 10 });
    assert.equal(group.classList.contains('is-hidden'), false);
    assert.equal(btnFlipH.disabled, true);
    assert.equal(btnFlipV.disabled, true);
    assert.equal(btnCopy.disabled, true);
    assert.equal(btnPaste.disabled, false, 'Existing Layer 1 clipboard still pasteable');
    assert.equal(app.engine.flipHorizontal().ok, false);
    assert.equal(app.engine.copySelection().ok, false);

    // Clearing selection on Brush tool hides the group again
    app.lassoTool.clearSelection();
    assert.equal(group.classList.contains('is-hidden'), true);
    assert.equal(group.hidden, true);
  });
});

// =============================================================================
// 2. Text-Input ⌘C / ⌘V Strict Isolation (Prompt, Project Title, Layer Name, contentEditable)
// =============================================================================

test('AC3: ⌘C / Ctrl+C and ⌘V / Ctrl+V strictly ignore text inputs, textareas, selects, and contentEditable with zero canvas side effects', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const layer = app.layerStore.getActiveLayer();
    paintRect(layer, 'drawing', 4, 4, 8, 8, [200, 60, 60, 255], 1);
    app.layerStore.incrementEditRevision(layer.id);
    app.lassoTool.setRect({ x: 2, y: 2, width: 12, height: 12 });

    const before = snapshotLayer(layer);

    const inputEl = doc.createElement('input');
    const textareaEl = doc.createElement('textarea');
    const selectEl = doc.createElement('select');
    const editableEl = doc.createElement('div');
    editableEl.setAttribute('contenteditable', 'true');
    doc.body.appendChild(inputEl);
    doc.body.appendChild(textareaEl);
    doc.body.appendChild(selectEl);
    doc.body.appendChild(editableEl);

    for (const el of [inputEl, textareaEl, selectEl, editableEl]) {
      el.focus();
      const evCopyMeta = win.dispatchKeyDown({ key: 'c', metaKey: true, target: el });
      const evCopyCtrl = win.dispatchKeyDown({ key: 'c', ctrlKey: true, target: el });
      assert.equal(evCopyMeta.defaultPrevented, false, `⌘C must not preventDefault in <${el.tagName}>`);
      assert.equal(evCopyCtrl.defaultPrevented, false, `Ctrl+C must not preventDefault in <${el.tagName}>`);
      assert.equal(app.engine.getClipboardState().hasEntry, false, `Copy blocked in <${el.tagName}>`);
    }

    // Now blur text input, copy via ⌘C on canvas, then focus text inputs and verify ⌘V does NOT paste onto canvas
    editableEl.blur();
    const canvasCopyEv = win.dispatchKeyDown({ key: 'c', metaKey: true });
    assert.equal(canvasCopyEv.defaultPrevented, true);
    assert.equal(app.engine.getClipboardState().hasEntry, true);

    for (const el of [inputEl, textareaEl, selectEl, editableEl]) {
      el.focus();
      const evPasteMeta = win.dispatchKeyDown({ key: 'v', metaKey: true, target: el });
      const evPasteCtrl = win.dispatchKeyDown({ key: 'v', ctrlKey: true, target: el });
      assert.equal(evPasteMeta.defaultPrevented, false, `⌘V must not preventDefault in <${el.tagName}>`);
      assert.equal(evPasteCtrl.defaultPrevented, false, `Ctrl+V must not preventDefault in <${el.tagName}>`);
      assert.equal(app.engine.hasActiveTransform(), false, `Paste blocked in <${el.tagName}>`);
    }

    const after = snapshotLayer(layer);
    assert.equal(countDiffPixels(before.drawing, after.drawing), 0);
    assert.equal(countDiffPixels(before.committed, after.committed), 0);
    assert.deepEqual(after.semantic, before.semantic);
  });
});

// =============================================================================
// 3. Lasso Scope: Outside-Lasso Pixels Inside Bounding Box Stay Byte-for-Byte Untouched
// =============================================================================

test('AC4: Irregular Lasso Copy/Paste and Flip operate ONLY strictly inside the lasso mask, never touching bbox-corner outside pixels', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, win }) => {
    const layer = app.layerStore.getActiveLayer();

    // Diamond lasso centered at (16, 16), radius 8: bbox is roughly [8..24, 8..24]
    app.lassoTool.setPolygon([
      { x: 16, y: 8 },
      { x: 24, y: 16 },
      { x: 16, y: 24 },
      { x: 8, y: 16 },
    ]);

    // Paint asymmetric red pixels INSIDE the diamond
    setPixel(layer, 'drawing', 16, 12, [240, 20, 20, 255], 1);
    setPixel(layer, 'drawing', 13, 16, [240, 120, 20, 255], 1);
    setPixel(layer, 'drawing', 16, 16, [200, 30, 30, 255], 1);

    // Paint blue sentinel pixels INSIDE the diamond's bounding box [8..24, 8..24] but OUTSIDE the diamond!
    const outsideSentinels = [
      [9, 9],
      [23, 9],
      [9, 23],
      [23, 23],
    ];
    for (const [sx, sy] of outsideSentinels) {
      setPixel(layer, 'drawing', sx, sy, [10, 40, 250, 255], 2);
    }
    app.layerStore.incrementEditRevision(layer.id);

    // Copy via ⌘C, Paste via ⌘V, move far right by (+20, 0), Apply
    win.dispatchKeyDown({ key: 'c', metaKey: true });
    win.dispatchKeyDown({ key: 'v', metaKey: true });
    assert.equal(app.engine.getTransformState().isPaste, true);

    app.engine.updateTransform({ deltaX: 20, deltaY: 0 });
    const commitRes = app.engine.commitTransform();
    assert.equal(commitRes.ok, true);
    assert.equal(commitRes.changed, true);

    // Verify inside-lasso pixels were duplicated at +20 X
    assert.deepEqual(getPixel(layer, 'drawing', 36, 12), [240, 20, 20, 255]);
    assert.equal(getSemantic(layer, 36, 12), 1);
    assert.deepEqual(getPixel(layer, 'drawing', 33, 16), [240, 120, 20, 255]);
    assert.equal(getSemantic(layer, 33, 16), 1);

    // Verify OUTSIDE-lasso bbox-corner sentinels were NEVER copied to +20 X and remain untouched at original coords
    for (const [sx, sy] of outsideSentinels) {
      assert.deepEqual(getPixel(layer, 'drawing', sx, sy), [10, 40, 250, 255]);
      assert.equal(getSemantic(layer, sx, sy), 2);
      assert.deepEqual(getPixel(layer, 'drawing', sx + 20, sy), [0, 0, 0, 0]);
      assert.equal(getSemantic(layer, sx + 20, sy), 0);
    }

    // Direct Flip Horizontal on the diamond lasso leaves all 4 outside sentinels byte-for-byte untouched!
    const flipRes = app.engine.flipHorizontal();
    assert.equal(flipRes.ok, true);
    for (const [sx, sy] of outsideSentinels) {
      assert.deepEqual(getPixel(layer, 'drawing', sx, sy), [10, 40, 250, 255]);
      assert.equal(getSemantic(layer, sx, sy), 2);
    }
    // Original left pixel (13, 16) mirrored across box center around x=14.5 -> x=16, wait:
    // Source bounds of inside-lasso pixels: x in [13..16] (width 4), y in [12..16] (height 5)
    // So (13, 16) flips to (16, 16) and (16, 16) flips to (13, 16), and (16, 12) flips to (13, 12)!
    assert.deepEqual(getPixel(layer, 'drawing', 13, 12), [240, 20, 20, 255]);
    assert.deepEqual(getPixel(layer, 'drawing', 16, 12), [0, 0, 0, 0], 'No ghost original left behind after flip');
    assert.deepEqual(getPixel(layer, 'drawing', 16, 16), [240, 120, 20, 255]);
    assert.deepEqual(getPixel(layer, 'drawing', 13, 16), [200, 30, 30, 255]);
  });
});

// =============================================================================
// 4. Double-Flip Exact Identity (Even & Odd Dimensions, Direct, Whole-Layer Disjoint Objects, & Rotated)
// =============================================================================

test('AC5: Direct Flip Horizontal & Vertical mirror disjoint whole-layer objects around combined box center and double-flip restores exact identity', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const layer = app.layerStore.getActiveLayer();

    // Two disjoint asymmetric objects (combined width = 23 (odd!), combined height = 14 (even!))
    // Object A on left: x in [6..10], y in [10..15]
    paintRect(layer, 'drawing', 6, 10, 5, 6, [230, 40, 50, 255], 1);
    setPixel(layer, 'drawing', 6, 10, [255, 255, 0, 255], 1); // top-left marker
    // Object B on right: x in [24..28], y in [18..23]
    paintRect(layer, 'committed', 24, 18, 5, 6, [40, 180, 90, 255], 2);
    setPixel(layer, 'committed', 28, 23, [0, 255, 255, 255], 2); // bottom-right marker
    app.layerStore.incrementEditRevision(layer.id);

    app.engine.setTool(TOOLS.MOVE);
    const original = snapshotLayer(layer);

    // First Flip Horizontal via left-rail button
    doc.getElementById('btn-flip-horizontal').click();
    // Combined bounds: x in [6..28] (sum = 34 -> x' = 34 - x), y in [10..23]
    assert.deepEqual(getPixel(layer, 'drawing', 28, 10), [255, 255, 0, 255]);
    assert.deepEqual(getPixel(layer, 'drawing', 6, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer, 'committed', 6, 23), [0, 255, 255, 255]);
    assert.equal(getSemantic(layer, 6, 23), 2);
    assert.equal(getSemantic(layer, 28, 10), 1);

    // Second Flip Horizontal -> exact byte-for-byte identity!
    doc.getElementById('btn-flip-horizontal').click();
    const afterDoubleH = snapshotLayer(layer);
    assert.equal(countDiffPixels(original.drawing, afterDoubleH.drawing), 0);
    assert.equal(countDiffPixels(original.committed, afterDoubleH.committed), 0);
    assert.deepEqual(afterDoubleH.semantic, original.semantic);

    // First Flip Vertical via left-rail button: y in [10..23] (sum = 33 -> y' = 33 - y)
    doc.getElementById('btn-flip-vertical').click();
    assert.deepEqual(getPixel(layer, 'drawing', 6, 23), [255, 255, 0, 255]);
    assert.deepEqual(getPixel(layer, 'drawing', 6, 10), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer, 'committed', 28, 10), [0, 255, 255, 255]);
    assert.equal(getSemantic(layer, 28, 10), 2);

    // Second Flip Vertical -> exact byte-for-byte identity!
    doc.getElementById('btn-flip-vertical').click();
    const afterDoubleV = snapshotLayer(layer);
    assert.equal(countDiffPixels(original.drawing, afterDoubleV.drawing), 0);
    assert.equal(countDiffPixels(original.committed, afterDoubleV.committed), 0);
    assert.deepEqual(afterDoubleV.semantic, original.semantic);
  });
});

// =============================================================================
// 5. Paste + Move + Scale + Rotate + Flip Preview vs Commit Pixel Parity + Cancel Safety
// =============================================================================

test('AC6 & AC7: Floating Paste supports Move (outside selection), Scale, Rotate, Flip H/V with 0-px base mutation before Apply, preview vs commit parity, and clean Cancel', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64, dpr: 1 }, async ({ app, doc, win, displayCanvas }) => {
    const layer = app.layerStore.getActiveLayer();

    // Paint an asymmetric L-shape inside rect [6..15, 6..15]
    paintRect(layer, 'drawing', 6, 6, 10, 4, [230, 50, 40, 255], 1);
    paintRect(layer, 'drawing', 6, 10, 4, 6, [40, 90, 230, 255], 2);
    app.layerStore.incrementEditRevision(layer.id);

    // Select with Rectangular Marquee
    app.lassoTool.setRect({ x: 5, y: 5, width: 12, height: 12 });
    const baseSnapshot = snapshotLayer(layer);

    // Copy & Paste via left-rail buttons
    doc.getElementById('btn-copy-selection').click();
    doc.getElementById('btn-paste-selection').click();

    // Topbar ✓ Apply / × Cancel controls appear immediately
    const topbarActions = doc.getElementById('topbar-transform-actions');
    assert.equal(topbarActions.classList.contains('is-hidden'), false);
    assert.equal(app.engine.getTransformState().isPaste, true);

    // Move completely OUTSIDE the original selection bounds, Scale 2x, Rotate 90°, Flip Horizontal & Vertical!
    app.engine.updateTransform({ deltaX: 26, deltaY: 20, scale: 2, angle: Math.PI / 2 });
    doc.getElementById('btn-flip-horizontal').click();
    assert.equal(app.engine.getTransformState().flipX, true);
    assert.ok(Math.abs(app.engine.getTransformState().currentBounds.angle + Math.PI / 2) < 1e-6);

    // Flip Vertical twice while rotated to verify exact toggle & angle restoration
    doc.getElementById('btn-flip-vertical').click();
    assert.equal(app.engine.getTransformState().flipY, true);
    assert.ok(Math.abs(app.engine.getTransformState().currentBounds.angle - Math.PI / 2) < 1e-6);
    doc.getElementById('btn-flip-vertical').click();
    assert.equal(app.engine.getTransformState().flipY, false);
    assert.ok(Math.abs(app.engine.getTransformState().currentBounds.angle + Math.PI / 2) < 1e-6);

    // Before ✓ Apply: base layer MUST have 0-px mutation and unchanged editRevision!
    const duringPreview = snapshotLayer(layer);
    assert.equal(countDiffPixels(baseSnapshot.drawing, duringPreview.drawing), 0);
    assert.equal(countDiffPixels(baseSnapshot.committed, duringPreview.committed), 0);
    assert.deepEqual(duringPreview.semantic, baseSnapshot.semantic);
    assert.equal(duringPreview.editRevision, baseSnapshot.editRevision);

    // Render live preview at exact 1:1 canvas coordinates (zoom=1, pan=0, dpr=1) and capture display pixels
    app.engine.viewport.zoom = 1;
    app.engine.viewport.panX = 0;
    app.engine.viewport.panY = 0;
    app.engine.viewport.dpr = 1;
    app.engine.render();
    const previewDisplay = new Uint8ClampedArray(
      displayCanvas.getContext('2d').getImageData(0, 0, 64, 64).data
    );

    // Click ✓ Apply!
    const layerCountBefore = app.layerStore.layers.length;
    doc.getElementById('btn-transform-apply').click();
    assert.equal(app.engine.hasActiveTransform(), false);
    assert.equal(app.layerStore.layers.length, layerCountBefore, 'Paste must NOT create a new layer');

    // Render committed canvas at exact 1:1 with the same viewport & overlays to verify exact preview-vs-commit parity!
    app.engine.render();
    const committedDisplay = new Uint8ClampedArray(
      displayCanvas.getContext('2d').getImageData(0, 0, 64, 64).data
    );
    const committedComposite = app.layerStore.getLayerCompositeCanvas(layer.id);
    const committedPixels = new Uint8ClampedArray(
      committedComposite.getContext('2d').getImageData(0, 0, 64, 64).data
    );

    // Compare interior opaque pixels of the pasted duplicate between live preview and committed render!
    // Exclude the 8x8 white corner transform handles rendered on preview and the 1px bilinear red/blue color seam.
    const dst = { x: 32, y: 26, width: 20, height: 20 };
    const isNearCornerHandle = (x, y) => {
      for (const [hx, hy] of [
        [dst.x, dst.y],
        [dst.x + dst.width, dst.y],
        [dst.x, dst.y + dst.height],
        [dst.x + dst.width, dst.y + dst.height],
      ]) {
        if (Math.abs(x - hx) <= 4 && Math.abs(y - hy) <= 4) return true;
      }
      return false;
    };
    let matchedOpaque = 0;
    let mismatchedInterior = 0;
    let mat1Count = 0;
    let mat2Count = 0;
    for (let y = dst.y + 1; y < dst.y + dst.height - 1; y += 1) {
      for (let x = dst.x + 1; x < dst.x + dst.width - 1; x += 1) {
        const p = (y * 64 + x) * 4;
        const m = getSemantic(layer, x, y);
        if (m === 1) mat1Count += 1;
        else if (m === 2) mat2Count += 1;
        if (isNearCornerHandle(x, y)) continue;
        // Skip the 2px bilinear color transition seam between red (230,50,40) and blue (40,90,230)
        const isPureRed = committedPixels[p] === 230 && committedPixels[p + 1] === 50 && committedPixels[p + 2] === 40;
        const isPureBlue = committedPixels[p] === 40 && committedPixels[p + 1] === 90 && committedPixels[p + 2] === 230;
        if (committedPixels[p + 3] === 255 && (isPureRed || isPureBlue)) {
          const same =
            Math.abs(committedDisplay[p] - previewDisplay[p]) <= 2 &&
            Math.abs(committedDisplay[p + 1] - previewDisplay[p + 1]) <= 2 &&
            Math.abs(committedDisplay[p + 2] - previewDisplay[p + 2]) <= 2;
          if (same) matchedOpaque += 1;
          else mismatchedInterior += 1;
        }
      }
    }
    assert.ok(matchedOpaque > 120, `Expected >120 matching opaque pasted pixels, got ${matchedOpaque}`);
    assert.equal(mismatchedInterior, 0, 'Preview and committed interior pixels must match exactly');
    assert.ok(mat1Count > 40 && mat2Count > 40, 'Both material IDs preserved in rotated+flipped+scaled paste');
    // Verify exact rotated (-90°) + flipped (flipX) orientation of L-shape (transposed: red left vertical bar, blue top-right bar)
    assert.deepEqual(getPixel(layer, 'drawing', 36, 40), [230, 50, 40, 255]);
    assert.equal(getSemantic(layer, 36, 40), 1);
    assert.deepEqual(getPixel(layer, 'drawing', 46, 30), [40, 90, 230, 255]);
    assert.equal(getSemantic(layer, 46, 30), 2);
    assert.deepEqual(getPixel(layer, 'drawing', 46, 40), [0, 0, 0, 0], 'Empty L-corner remains transparent');

    // Now test Cancel (× button and Escape): discards ONLY the floating paste, leaving layer untouched!
    const beforeCancelTest = snapshotLayer(layer);
    win.dispatchKeyDown({ key: 'v', metaKey: true });
    assert.equal(app.engine.getTransformState().isPaste, true);
    app.engine.updateTransform({ deltaX: 10, deltaY: 10 });
    doc.getElementById('btn-transform-cancel').click();
    assert.equal(app.engine.hasActiveTransform(), false);
    const afterCancelBtn = snapshotLayer(layer);
    assert.equal(countDiffPixels(beforeCancelTest.drawing, afterCancelBtn.drawing), 0);
    assert.deepEqual(afterCancelBtn.semantic, beforeCancelTest.semantic);
    assert.equal(afterCancelBtn.editRevision, beforeCancelTest.editRevision);

    // Also verify Escape cancels floating paste without clearing active selection!
    win.dispatchKeyDown({ key: 'v', metaKey: true });
    assert.equal(app.engine.getTransformState().isPaste, true);
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(app.engine.hasActiveTransform(), false);
    assert.equal(app.lassoTool.hasSelection(), true, 'Esc on floating paste must preserve original selection');
  });
});

// =============================================================================
// 6. Transparent Holes, Semi-Transparent Alpha Blending & Off-Canvas Clipping
// =============================================================================

test('AC8: Paste Apply preserves transparent holes, blends semi-transparent pixels by alpha, and clips off-canvas pixels cleanly', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const layer = app.layerStore.getActiveLayer();

    // Paint a 6x6 red ring at (2, 2) with a 2x2 TRANSPARENT HOLE at (4, 4)..(5, 5)
    // and a semi-transparent pixel (alpha=128) at (2, 2)
    paintRect(layer, 'drawing', 2, 2, 6, 6, [255, 0, 0, 255], 1);
    paintRect(layer, 'drawing', 4, 4, 2, 2, [0, 0, 0, 0], 0); // transparent hole!
    setPixel(layer, 'drawing', 2, 2, [255, 0, 0, 128], 1);

    // Paint underlying opaque green artwork at (12, 12)..(17, 17) with material 2
    paintRect(layer, 'drawing', 12, 12, 6, 6, [0, 200, 0, 255], 2);
    app.layerStore.incrementEditRevision(layer.id);

    // Copy ONLY the ring via Rect selection
    app.lassoTool.setRect({ x: 2, y: 2, width: 6, height: 6 });
    assert.equal(app.engine.copySelection().ok, true);

    // Paste & move ring directly over the green square at (12, 12) -> Apply
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ deltaX: 10, deltaY: 10 });
    assert.equal(app.engine.commitTransform().ok, true);

    // 1. Transparent hole at (14, 14)..(15, 15) MUST reveal underlying green pixels & material 2!
    assert.deepEqual(getPixel(layer, 'drawing', 14, 14), [0, 200, 0, 255]);
    assert.equal(getSemantic(layer, 14, 14), 2);
    assert.deepEqual(getPixel(layer, 'drawing', 15, 15), [0, 200, 0, 255]);
    assert.equal(getSemantic(layer, 15, 15), 2);

    // 2. Opaque red ring wall at (13, 12) replaces green & updates material to 1
    assert.deepEqual(getPixel(layer, 'drawing', 13, 12), [255, 0, 0, 255]);
    assert.equal(getSemantic(layer, 13, 12), 1);

    // 3. Semi-transparent red (255,0,0,128) over opaque green (0,200,0,255) blends by Porter-Duff alpha!
    const blended = getPixel(layer, 'drawing', 12, 12);
    assert.equal(blended[3], 255);
    assert.ok(blended[0] >= 126 && blended[0] <= 130, `Expected blended R ~128, got ${blended[0]}`);
    assert.ok(blended[1] >= 98 && blended[1] <= 102, `Expected blended G ~100, got ${blended[1]}`);
    assert.equal(blended[2], 0);

    // 4. Off-canvas partial clipping: paste & drag partially off right/bottom edge (x=61, y=61)
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ x: 61, y: 61, width: 6, height: 6 });
    const clipRes = app.engine.commitTransform();
    assert.equal(clipRes.ok, true);
    assert.equal(clipRes.changed, true);
    // Pixel (62, 61) (ring top wall, inside canvas) is red; (0, 61) (wrap-around check) stays transparent!
    assert.deepEqual(getPixel(layer, 'drawing', 62, 61), [255, 0, 0, 255]);
    assert.deepEqual(getPixel(layer, 'drawing', 0, 61), [0, 0, 0, 0]);

    // 5. Completely off-canvas paste commits cleanly as no-op without throwing
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ x: 100, y: 100, width: 6, height: 6 });
    const offRes = app.engine.commitTransform();
    assert.equal(offRes.ok, true);
    assert.equal(offRes.changed, false);
  });
});

// =============================================================================
// 7. Dual Buffers (drawing + committed) + semanticMask Preservation, Excluding AI Previews
// =============================================================================

test('AC9: Copy/Paste and Flip preserve drawingCanvas, committedCanvas, and semanticMask in lockstep and NEVER include unconfirmed AI previews', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const layer = app.layerStore.getActiveLayer();

    // Hand-drawn pixels (mat 1) + committed AI pixels (mat 2)
    paintRect(layer, 'drawing', 4, 4, 4, 4, [240, 30, 30, 255], 1);
    paintRect(layer, 'committed', 8, 4, 4, 4, [30, 200, 90, 255], 2);
    const rev = app.layerStore.incrementEditRevision(layer.id);

    // Attach a bright magenta display-only AI preview covering the whole canvas!
    const previewCanvas = document.createElement('canvas');
    previewCanvas.width = 64;
    previewCanvas.height = 64;
    const pctx = previewCanvas.getContext('2d');
    pctx.fillStyle = '#ff00ff';
    pctx.fillRect(0, 0, 64, 64);
    app.engine.applyLayerPreview(layer.id, rev, previewCanvas, { requestId: 'req-preview-1' });
    assert.ok(layer.previewCanvas, 'Preview attached');

    // Whole-layer Copy -> Paste -> Move down by +12 -> Apply
    app.engine.setTool(TOOLS.MOVE);
    assert.equal(app.engine.copySelection().ok, true);

    // Snapshot-at-copy-time check: erase original drawing pixels BEFORE pasting!
    paintRect(layer, 'drawing', 4, 4, 4, 4, [0, 0, 0, 0], 0);
    app.layerStore.incrementEditRevision(layer.id);

    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ deltaX: 0, deltaY: 12 });
    assert.equal(app.engine.commitTransform().ok, true);

    // Pasted duplicate has BOTH drawing (from snapshot before erase!) and committed pixels + exact semanticMask!
    assert.deepEqual(getPixel(layer, 'drawing', 5, 17), [240, 30, 30, 255]);
    assert.equal(getSemantic(layer, 5, 17), 1);
    assert.deepEqual(getPixel(layer, 'committed', 9, 17), [30, 200, 90, 255]);
    assert.equal(getSemantic(layer, 9, 17), 2);

    // ZERO magenta AI preview pixels leaked anywhere into drawing or committed canvases!
    assert.deepEqual(getPixel(layer, 'drawing', 20, 20), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer, 'committed', 20, 20), [0, 0, 0, 0]);
    // Stale AI preview was invalidated by editRevision bump on commit
    assert.equal(layer.previewCanvas, null);
  });
});

// =============================================================================
// 8. Cross-Layer / Cross-Project Blocking, Layer-Switch Safety, 1-Step Undo/Redo & Save/Reload
// =============================================================================

test('AC10: Cross-layer/cross-project paste blocked, layer switch cancels floating paste safely, 1-step Undo/Redo & save/reload persist exact pixels and semanticMask', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const layer1 = app.layerStore.getActiveLayer();
    paintRect(layer1, 'drawing', 4, 4, 6, 6, [210, 60, 40, 255], 1);
    paintRect(layer1, 'committed', 10, 4, 6, 6, [40, 120, 220, 255], 2);
    app.layerStore.incrementEditRevision(layer1.id);

    const addRes = app.engine.addLayer({ name: 'Layer 2' });
    const layer2 = addRes.layer;
    app.engine.setActiveLayer(layer1.id);

    // Copy on Layer 1
    app.engine.setTool(TOOLS.MOVE);
    assert.equal(app.engine.copySelection().ok, true);

    // 1. Cross-layer paste strictly blocked
    app.engine.setActiveLayer(layer2.id);
    assert.equal(app.engine.canPaste(), false);
    assert.equal(doc.getElementById('btn-paste-selection').disabled, true);
    const crossLayerRes = app.engine.pasteSelection();
    assert.equal(crossLayerRes.ok, false);
    assert.equal(crossLayerRes.reason, 'wrong_layer');
    win.dispatchKeyDown({ key: 'v', metaKey: true });
    assert.equal(app.engine.hasActiveTransform(), false);
    assert.equal(countDiffPixels(snapshotLayer(layer2).drawing, new Uint8ClampedArray(64 * 64 * 4)), 0);

    // 2. Layer-switch safety while paste is floating (both engine.setActiveLayer and direct layerStore.setActiveLayer)
    app.engine.setActiveLayer(layer1.id);
    const l1Before = snapshotLayer(layer1);
    const l2Before = snapshotLayer(layer2);
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ deltaX: 12, deltaY: 12 });
    assert.equal(app.engine.getTransformState().isPaste, true);

    // Switch to Layer 2 via engine.setActiveLayer -> MUST cancel cleanly with 0-px written to Layer 1 OR Layer 2!
    app.engine.setActiveLayer(layer2.id);
    assert.equal(app.engine.hasActiveTransform(), false);
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, l1Before.drawing), 0);
    assert.equal(countDiffPixels(snapshotLayer(layer2).drawing, l2Before.drawing), 0);

    // Also test direct layerStore.setActiveLayer while paste is floating!
    app.engine.setActiveLayer(layer1.id);
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ deltaX: 14, deltaY: 14 });
    app.layerStore.setActiveLayer(layer2.id);
    assert.equal(app.engine.hasActiveTransform(), false);
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, l1Before.drawing), 0);
    assert.equal(countDiffPixels(snapshotLayer(layer2).drawing, l2Before.drawing), 0);

    // 3. 1-step Undo / Redo for Paste Apply AND Direct Flip
    app.engine.setActiveLayer(layer1.id);
    assert.equal(app.engine.pasteSelection().ok, true);
    app.engine.updateTransform({ deltaX: 0, deltaY: 14 });
    assert.equal(app.engine.commitTransform().ok, true);
    const afterPaste = snapshotLayer(layer1);
    assert.deepEqual(getPixel(layer1, 'drawing', 5, 19), [210, 60, 40, 255]);
    assert.equal(getSemantic(layer1, 5, 19), 1);
    assert.deepEqual(getPixel(layer1, 'committed', 11, 19), [40, 120, 220, 255]);
    assert.equal(getSemantic(layer1, 11, 19), 2);

    // 1-step Undo removes pasted duplicate completely
    win.dispatchKeyDown({ key: 'z', metaKey: true });
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, l1Before.drawing), 0);
    assert.equal(countDiffPixels(snapshotLayer(layer1).committed, l1Before.committed), 0);
    assert.deepEqual(snapshotLayer(layer1).semantic, l1Before.semantic);

    // 1-step Redo restores pasted duplicate byte-for-byte
    win.dispatchKeyDown({ key: 'z', metaKey: true, shiftKey: true });
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, afterPaste.drawing), 0);
    assert.equal(countDiffPixels(snapshotLayer(layer1).committed, afterPaste.committed), 0);
    assert.deepEqual(snapshotLayer(layer1).semantic, afterPaste.semantic);

    // Direct Flip Horizontal -> 1-step Undo & Redo
    assert.equal(app.engine.flipHorizontal().ok, true);
    const afterFlip = snapshotLayer(layer1);
    assert.ok(countDiffPixels(afterFlip.drawing, afterPaste.drawing) > 0);
    app.engine.undo();
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, afterPaste.drawing), 0);
    assert.deepEqual(snapshotLayer(layer1).semantic, afterPaste.semantic);
    app.engine.redo();
    assert.equal(countDiffPixels(snapshotLayer(layer1).drawing, afterFlip.drawing), 0);
    assert.deepEqual(snapshotLayer(layer1).semantic, afterFlip.semantic);

    // 4. Save & Reload (.assetink.json) preserves exact flipped + pasted pixels & semanticMask
    //    AND clears/blocks pre-reload clipboard (cross-project isolation!)
    const savedJson = serializeProjectToJson(app);
    const expectedSnapshot = snapshotLayer(layer1);

    // Cross-project check: newDocument increments documentEpoch & clears clipboard
    app.engine.newDocument(64, 64);
    assert.equal(app.engine.canPaste(), false);
    assert.equal(app.engine.pasteSelection().ok, false);

    // Reload saved project and verify byte-for-byte pixel & semanticMask persistence
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true);
    assert.equal(app.engine.canPaste(), false, 'Clipboard must not leak across project loads');
    const reloadedLayer1 = app.layerStore.getLayer(layer1.id);
    assert.ok(reloadedLayer1, 'Layer 1 restored');
    const reloadedSnap = snapshotLayer(reloadedLayer1);
    assert.equal(countDiffPixels(reloadedSnap.drawing, expectedSnapshot.drawing), 0);
    assert.equal(countDiffPixels(reloadedSnap.committed, expectedSnapshot.committed), 0);
    assert.deepEqual(reloadedSnap.semantic, expectedSnapshot.semantic);
  });
});
