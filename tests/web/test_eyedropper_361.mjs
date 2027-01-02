/**
 * Comprehensive Unit & Full App E2E Test Suite for GitHub Issue #361:
 * Eyedropper Tool (left tool rail, visible composite color sampling, active-object swatch matching).
 *
 * Covers all 5 acceptance criteria:
 * 1. Left tool rail markup, SVG icon, tooltip metadata, shortcut `I`, cursor class,
 *    and #350 contextual option hiding (`#size-tool-options`, `#fill-tool-options`, etc.).
 * 2. Matching an existing RGB in the active object's swatches selects that swatch,
 *    restores its saved #349 opacity, and preserves swatch count & order.
 * 3. Picking a new RGB not yet in the active object's swatches appends it once to the end
 *    inheriting current brush opacity, selects it immediately, and never duplicates on repeat picks.
 * 4. Cross-object and cross-layer picking (drawingCanvas + committedCanvas + multi-layer alpha
 *    blending + hidden layer exclusion) NEVER switches active object, active layer, pixels,
 *    semantic masks, or Undo/Redo history.
 * 5. Tapping transparent pixels, out-of-bounds viewport surround, checkerboard, active
 *    Rectangular Marquee / Lasso selection outlines, semantic overlay, and unconfirmed AI previews
 *    behaves strictly correctly (transparent/OOB are no-ops; artwork beneath overlays samples exact
 *    artwork RGB; active selection stays intact).
 * 6. Zoomed & panned picking via mouse (`pointerType: 'mouse'`), Apple Pencil (`pointerType: 'pen'`),
 *    and Sidecar touch tap (`pointerType: 'touch'`), subsequent Brush & Paint Bucket usage, and
 *    Project save/reload persistence of picked/added swatches & opacities.
 *
 * Run with: node --test tests/web/test_eyedropper_361.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { createAssetInkApp } from '../../web/src/app.js';
import { TOOLS } from '../../web/src/canvas/engine.js';
import { canvasToScreen } from '../../web/src/canvas/coordinates.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import {
  serializeProjectToJson,
  validateAndParseProject,
} from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { WORKSPACE_VIEWS } from '../../web/src/editor/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

// =============================================================================
// Real 8-bit Straight-Alpha RGBA PNG Codec + Pixel-Backed Soft Canvas Harness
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
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, dataBuf])), 0);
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
  return Buffer.concat([
    sig,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', idat),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]).toString('base64');
}

function decodePngBase64ToRgba(pngBase64) {
  const rawB64 = pngBase64.startsWith('data:image/png;base64,')
    ? pngBase64.slice('data:image/png;base64,'.length)
    : pngBase64;
  const buf = Buffer.from(rawB64, 'base64');
  let offset = 8;
  let width = 0;
  let height = 0;
  const idatChunks = [];
  while (offset < buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const data = buf.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const inflated = zlib.inflateSync(Buffer.concat(idatChunks));
  const rowStride = width * 4;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * (rowStride + 1) + 1;
    const dstOff = y * rowStride;
    for (let i = 0; i < rowStride; i += 1) {
      pixels[dstOff + i] = inflated[srcOff + i];
    }
  }
  return { width, height, data: pixels };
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
    this.imageSmoothingQuality = 'high';
    this.shadowColor = 'transparent';
    this.shadowBlur = 0;
    this.shadowOffsetY = 0;
    this._stack = [];
    this._lastArc = null;
    this._poly = [];
  }

  _ensureBuffer() {
    const w = Math.max(1, Math.floor(this.canvas.width || 1));
    const h = Math.max(1, Math.floor(this.canvas.height || 1));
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
  rotate() {}
  clip() {}
  setLineDash() {}
  rect() {}
  moveTo(x, y) { this._poly = [{ x, y }]; }
  lineTo(x, y) { this._poly.push({ x, y }); }
  closePath() {}
  stroke() {}
  strokeRect() {}
  ellipse() {}
  quadraticCurveTo() {}
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }

  beginPath() {
    this._lastArc = null;
    this._poly = [];
  }

  arc(x, y, radius) {
    this._lastArc = { x, y, radius };
  }

  fill() {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    if (this._lastArc) {
      const { x: cx, y: cy, radius } = this._lastArc;
      const r2 = radius * radius;
      const x0 = Math.max(0, Math.floor(cx - radius));
      const y0 = Math.max(0, Math.floor(cy - radius));
      const x1 = Math.min(cw - 1, Math.ceil(cx + radius));
      const y1 = Math.min(ch - 1, Math.ceil(cy + radius));
      for (let py = y0; py <= y1; py += 1) {
        const dy = py + 0.5 - cy;
        for (let px = x0; px <= x1; px += 1) {
          const dx = px + 0.5 - cx;
          if (dx * dx + dy * dy <= r2) {
            compositePixel(buf, (py * cw + px) * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
          }
        }
      }
      return;
    }
    if (this._poly.length >= 3) {
      let minX = cw;
      let minY = ch;
      let maxX = 0;
      let maxY = 0;
      for (const pt of this._poly) {
        if (pt.x < minX) minX = pt.x;
        if (pt.y < minY) minY = pt.y;
        if (pt.x > maxX) maxX = pt.x;
        if (pt.y > maxY) maxY = pt.y;
      }
      const x0 = Math.max(0, Math.floor(minX));
      const y0 = Math.max(0, Math.floor(minY));
      const x1 = Math.min(cw - 1, Math.ceil(maxX));
      const y1 = Math.min(ch - 1, Math.ceil(maxY));
      for (let py = y0; py <= y1; py += 1) {
        const y = py + 0.5;
        for (let px = x0; px <= x1; px += 1) {
          const x = px + 0.5;
          let inside = false;
          for (let i = 0, j = this._poly.length - 1; i < this._poly.length; j = i++) {
            const xi = this._poly[i].x;
            const yi = this._poly[i].y;
            const xj = this._poly[j].x;
            const yj = this._poly[j].y;
            const intersect = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
            if (intersect) inside = !inside;
          }
          if (inside) {
            compositePixel(buf, (py * cw + px) * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
          }
        }
      }
    }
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
    if (typeof this.fillStyle !== 'string') return;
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

  drawImage(src, dx = 0, dy = 0, dw = undefined, dh = undefined) {
    const srcPixels = src && (src._pixels || src.data);
    if (!srcPixels) return;
    const sw = src.width;
    const sh = src.height;
    const tw = dw !== undefined ? Math.round(dw) : sw;
    const th = dh !== undefined ? Math.round(dh) : sh;
    if (sw <= 0 || sh <= 0 || tw <= 0 || th <= 0) return;

    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ox = Math.floor(dx);
    const oy = Math.floor(dy);
    const x0 = Math.max(0, ox);
    const y0 = Math.max(0, oy);
    const x1 = Math.min(cw, ox + tw);
    const y1 = Math.min(ch, oy + th);
    const op = this.globalCompositeOperation;
    const ga = this.globalAlpha;

    for (let py = y0; py < y1; py += 1) {
      const sy = Math.min(sh - 1, Math.floor(((py - oy) * sh) / th));
      const srcRow = sy * sw * 4;
      const dstRow = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const sx = Math.min(sw - 1, Math.floor(((px - ox) * sw) / tw));
        const sp = srcRow + sx * 4;
        const sa = (srcPixels[sp + 3] / 255) * ga;
        if (sa === 0 && op === 'source-over') continue;
        compositePixel(buf, dstRow + px * 4, srcPixels[sp], srcPixels[sp + 1], srcPixels[sp + 2], sa, op);
      }
    }
  }

  createImageData(w, h) {
    return new SoftImageData(w, h);
  }

  getImageData(x, y, w, h) {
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
    const sw = imgData.width;
    const sh = imgData.height;
    const src = imgData.data;
    for (let row = 0; row < sh; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const tx = dx + col;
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
}

// =============================================================================
// Full DOM Harness (loads real web/index.html + boots createAssetInkApp)
// =============================================================================

function createMockClassList(el) {
  const set = new Set((el._attrs.get('class') || '').split(/\s+/).filter(Boolean));
  const sync = () => el._attrs.set('class', [...set].join(' '));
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
      for (const n of String(str || '').split(/\s+/)) {
        if (n) set.add(n);
      }
      sync();
    },
    toString() {
      return [...set].join(' ');
    },
  };
}

class MockElement {
  constructor(tagName, ownerDocument) {
    this.tagName = String(tagName || 'DIV').toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.ownerDocument = ownerDocument;
    this._attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this._listeners = new Map();
    this._textContent = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.tabIndex = 0;
    this.clientWidth = 800;
    this.clientHeight = 600;
    this._rect = { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
    this._width = 512;
    this._height = 512;
    this._ctx = null;
    this._pixels = null;
    this.classList = createMockClassList(this);
    const props = {};
    this.style = new Proxy(props, {
      get(target, prop) {
        if (prop === 'setProperty') return (k, v) => { target[k] = String(v); };
        if (prop === 'getPropertyValue') return (k) => target[k] || '';
        if (prop === 'removeProperty') return (k) => { delete target[k]; };
        return target[prop] ?? '';
      },
      set(target, prop, value) {
        target[prop] = value;
        return true;
      },
    });
    this.dataset = new Proxy(
      {},
      {
        get: (_, prop) => {
          const attr = `data-${String(prop).replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`)}`;
          return this._attrs.get(attr);
        },
        set: (_, prop, val) => {
          const attr = `data-${String(prop).replace(/[A-Z]/g, (m) => `-${m.toLowerCase()}`)}`;
          this._attrs.set(attr, String(val));
          return true;
        },
      }
    );
  }

  get width() { return this._width; }
  set width(v) {
    const n = Math.max(0, Math.floor(Number(v) || 0));
    if (n !== this._width) {
      this._width = n;
      this._pixels = null;
    }
  }

  get height() { return this._height; }
  set height(v) {
    const n = Math.max(0, Math.floor(Number(v) || 0));
    if (n !== this._height) {
      this._height = n;
      this._pixels = null;
    }
  }

  get id() { return this._attrs.get('id') || ''; }
  set id(v) { this._attrs.set('id', String(v)); }

  get className() { return this._attrs.get('class') || ''; }
  set className(v) { this.classList._resetFromString(v); }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }

  get innerHTML() { return this._textContent; }
  set innerHTML(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }

  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.children.indexOf(this);
    return idx >= 0 && idx + 1 < this.parentNode.children.length ? this.parentNode.children[idx + 1] : null;
  }

  get firstChild() { return this.children[0] || null; }

  setAttribute(name, value) {
    const k = String(name);
    const s = String(value);
    this._attrs.set(k, s);
    if (k === 'class') this.classList._resetFromString(s);
    if (k === 'value') this.value = s;
    if (k === 'checked') this.checked = true;
    if (k === 'disabled') this.disabled = true;
    if (k === 'hidden') this.hidden = true;
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  hasAttribute(name) { return this._attrs.has(name); }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'hidden') this.hidden = false;
  }

  appendChild(child) {
    if (!child) return child;
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  insertBefore(child, ref) {
    if (!ref) return this.appendChild(child);
    if (child.parentNode) child.parentNode.removeChild(child);
    const idx = this.children.indexOf(ref);
    if (idx < 0) return this.appendChild(child);
    child.parentNode = this;
    this.children.splice(idx, 0, child);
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

  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    this._textContent = '';
    for (const n of nodes) {
      if (typeof n === 'string') this._textContent += n;
      else if (n) this.appendChild(n);
    }
  }

  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }

  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = this.ownerDocument.body;
    }
  }

  addEventListener(type, fn, opts) {
    const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
    const list = this._listeners.get(type) || [];
    list.push({ fn, capture });
    this._listeners.set(type, list);
  }

  removeEventListener(type, fn, opts) {
    const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
    const list = this._listeners.get(type);
    if (!list) return;
    this._listeners.set(
      type,
      list.filter((entry) => entry.fn !== fn || entry.capture !== capture)
    );
  }

  dispatchEvent(event) {
    const ev = event || { type: '' };
    if (!ev.target) ev.target = this;
    if (typeof ev.preventDefault !== 'function') ev.preventDefault = () => { ev.defaultPrevented = true; };
    if (typeof ev.stopPropagation !== 'function') ev.stopPropagation = () => { ev._stopped = true; };

    const pathNodes = [];
    let cur = this;
    while (cur) {
      pathNodes.push(cur);
      cur = cur.parentNode;
    }

    // Capture phase (outermost -> target)
    for (let i = pathNodes.length - 1; i >= 0; i -= 1) {
      const node = pathNodes[i];
      const list = (node._listeners.get(ev.type) || []).slice();
      for (const entry of list) {
        if (entry.capture) {
          ev.currentTarget = node;
          entry.fn(ev);
          if (ev._stopped) return !ev.defaultPrevented;
        }
      }
    }

    // Target & bubble phase
    const bubbles = ev.bubbles !== false;
    for (let i = 0; i < pathNodes.length; i += 1) {
      if (i > 0 && !bubbles) break;
      const node = pathNodes[i];
      const list = (node._listeners.get(ev.type) || []).slice();
      for (const entry of list) {
        if (!entry.capture) {
          ev.currentTarget = node;
          entry.fn(ev);
          if (ev._stopped) return !ev.defaultPrevented;
        }
      }
    }
    return !ev.defaultPrevented;
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this, bubbles: true });
  }

  getBoundingClientRect() { return { ...this._rect }; }
  setPointerCapture() {}
  releasePointerCapture() {}
  hasPointerCapture() { return false; }

  getContext(type) {
    if (type !== '2d') return null;
    if (!this._ctx) this._ctx = new Soft2DContext(this);
    return this._ctx;
  }

  toDataURL() {
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    return `data:image/png;base64,${encodeRgbaToPngBase64(buf, this.width, this.height)}`;
  }

  _matchesSimple(selector) {
    const s = selector.trim();
    if (!s) return false;
    if (s.includes(' ')) {
      const parts = s.split(/\s+/);
      if (!this._matchesSimple(parts[parts.length - 1])) return false;
      let cur = this.parentNode;
      let idx = parts.length - 2;
      while (cur && idx >= 0) {
        if (cur._matchesSimple(parts[idx])) idx -= 1;
        cur = cur.parentNode;
      }
      return idx < 0;
    }

    let rem = s;
    const tagMatch = rem.match(/^[a-zA-Z][a-zA-Z0-9-]*/);
    if (tagMatch) {
      if (this.tagName !== tagMatch[0].toUpperCase()) return false;
      rem = rem.slice(tagMatch[0].length);
    }

    const tokenRe = /#([a-zA-Z0-9_-]+)|\.([a-zA-Z0-9_-]+)|\[([^\]=]+)(?:="([^"]*)")?\]/g;
    let m;
    while ((m = tokenRe.exec(rem)) !== null) {
      if (m[1]) {
        if (this.id !== m[1]) return false;
      } else if (m[2]) {
        if (!this.classList.contains(m[2])) return false;
      } else if (m[3]) {
        const attrName = m[3].trim();
        if (m[4] !== undefined) {
          if (this.getAttribute(attrName) !== m[4]) return false;
        } else if (!this.hasAttribute(attrName)) {
          return false;
        }
      }
    }
    return true;
  }

  matches(selector) {
    return selector.split(',').some((part) => this._matchesSimple(part));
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
    const results = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (child.matches(selector)) results.push(child);
        walk(child);
      }
    };
    walk(this);
    return results;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

function parseHtmlIntoBody(doc, html) {
  const bodyMatch = html.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  const bodyHtml = bodyMatch ? bodyMatch[1] : html;
  const cleaned = bodyHtml.replace(/<!--[\s\S]*?-->/g, '');
  const voidTags = new Set(['input', 'img', 'br', 'hr', 'meta', 'link', 'line', 'circle', 'rect', 'polygon', 'polyline', 'path']);
  const stack = [doc.body];

  const tokenRe = /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)([^>]*?)(\/?)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(cleaned)) !== null) {
    const parent = stack[stack.length - 1];
    if (m[5] !== undefined) {
      const txt = m[5].trim();
      if (txt) parent._textContent += (parent._textContent ? ' ' : '') + txt;
      continue;
    }
    const isClose = m[1] === '/';
    const tag = m[2].toLowerCase();
    const attrsStr = m[3] || '';
    const selfClosing = m[4] === '/' || voidTags.has(tag);
    if (isClose) {
      for (let i = stack.length - 1; i >= 1; i -= 1) {
        if (stack[i].tagName.toLowerCase() === tag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    if (tag === 'script') continue;
    const el = doc.createElement(tag);
    const attrRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
    let am;
    while ((am = attrRe.exec(attrsStr)) !== null) {
      const key = am[1];
      const val = am[2] ?? am[3] ?? am[4] ?? '';
      el.setAttribute(key, val);
    }
    parent.appendChild(el);
    if (!selfClosing) {
      stack.push(el);
    }
  }
}

function createMockDocumentFromIndexHtml(viewportRect = { left: 100, top: 60, width: 640, height: 640 }) {
  const doc = {
    body: null,
    activeElement: null,
    documentElement: null,
    createElement(tag) {
      return new MockElement(tag, doc);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, doc);
    },
    createTextNode(text) {
      const el = new MockElement('#text', doc);
      el._textContent = String(text ?? '');
      return el;
    },
    getElementById(id) {
      return doc.body.querySelector(`#${id}`);
    },
    querySelector(sel) {
      return doc.body.querySelector(sel);
    },
    querySelectorAll(sel) {
      return doc.body.querySelectorAll(sel);
    },
    addEventListener(type, fn, opts) {
      doc.body.addEventListener(type, fn, opts);
    },
    removeEventListener(type, fn, opts) {
      doc.body.removeEventListener(type, fn, opts);
    },
  };
  doc.body = new MockElement('body', doc);
  doc.documentElement = doc.body;
  doc.activeElement = doc.body;

  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  parseHtmlIntoBody(doc, html);

  const vp = doc.getElementById('canvas-viewport');
  vp._rect = {
    left: viewportRect.left,
    top: viewportRect.top,
    width: viewportRect.width,
    height: viewportRect.height,
    right: viewportRect.left + viewportRect.width,
    bottom: viewportRect.top + viewportRect.height,
  };
  vp.clientWidth = viewportRect.width;
  vp.clientHeight = viewportRect.height;

  const canvas = doc.getElementById('display-canvas');
  canvas._rect = { ...vp._rect };
  return doc;
}

function createMockWindow(width = 1280, height = 800) {
  const listeners = new Map();
  const win = {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: 2,
    location: { protocol: 'http:', hostname: '127.0.0.1', origin: 'http://127.0.0.1:8080', href: 'http://127.0.0.1:8080/' },
    addEventListener(type, fn, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const list = listeners.get(type) || [];
      list.push({ fn, capture });
      listeners.set(type, list);
    },
    removeEventListener(type, fn, opts) {
      const capture = typeof opts === 'boolean' ? opts : Boolean(opts && opts.capture);
      const list = listeners.get(type);
      if (!list) return;
      listeners.set(
        type,
        list.filter((e) => e.fn !== fn || e.capture !== capture)
      );
    },
    dispatchEvent(ev) {
      const list = (listeners.get(ev.type) || []).slice();
      for (const entry of list) {
        entry.fn(ev);
      }
    },
    dispatchKeyDown(opts = {}) {
      const ev = {
        type: 'keydown',
        key: opts.key || '',
        code: opts.code || '',
        metaKey: Boolean(opts.metaKey),
        ctrlKey: Boolean(opts.ctrlKey),
        altKey: Boolean(opts.altKey),
        shiftKey: Boolean(opts.shiftKey),
        repeat: Boolean(opts.repeat),
        defaultPrevented: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() {},
      };
      win.dispatchEvent(ev);
      return ev;
    },
    dispatchKeyUp(opts = {}) {
      const ev = {
        type: 'keyup',
        key: opts.key || '',
        code: opts.code || '',
        preventDefault() {},
        stopPropagation() {},
      };
      win.dispatchEvent(ev);
      return ev;
    },
    matchMedia() {
      return {
        matches: false,
        addEventListener() {},
        removeEventListener() {},
      };
    },
    getComputedStyle() {
      return { getPropertyValue: () => '' };
    },
    requestAnimationFrame(cb) {
      return setTimeout(() => cb(Date.now()), 0);
    },
    cancelAnimationFrame(id) {
      clearTimeout(id);
    },
    localStorage: {
      _map: new Map(),
      getItem(k) { return this._map.has(k) ? this._map.get(k) : null; },
      setItem(k, v) { this._map.set(k, String(v)); },
      removeItem(k) { this._map.delete(k); },
    },
  };
  return win;
}

async function withMockApp(fn, { width = 1280, height = 800, canvasSize = 64 } = {}) {
  const prevDoc = globalThis.document;
  const prevWin = globalThis.window;
  const prevImgData = globalThis.ImageData;
  const prevResizeObserver = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCaf = globalThis.cancelAnimationFrame;
  const prevLocalStorage = globalThis.localStorage;
  const prevImage = globalThis.Image;

  const doc = createMockDocumentFromIndexHtml({ left: 100, top: 60, width: 640, height: 640 });
  const win = createMockWindow(width, height);
  globalThis.document = doc;
  globalThis.window = win;
  globalThis.ImageData = SoftImageData;
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.requestAnimationFrame = win.requestAnimationFrame;
  globalThis.cancelAnimationFrame = win.cancelAnimationFrame;
  globalThis.localStorage = win.localStorage;
  globalThis.Image = class MockImage {
    set src(val) {
      const decoded = decodePngBase64ToRgba(val);
      this.width = decoded.width;
      this.height = decoded.height;
      this.naturalWidth = decoded.width;
      this.naturalHeight = decoded.height;
      this._pixels = decoded.data;
      queueMicrotask(() => this.onload && this.onload());
    }
  };

  let app = null;
  try {
    app = createAssetInkApp(doc, {
      initialView: WORKSPACE_VIEWS.EDITOR,
      autoSaveEnabled: false,
      decodePng: async (b64) => {
        const d = decodePngBase64ToRgba(b64);
        return { width: d.width, height: d.height, naturalWidth: d.width, naturalHeight: d.height, _pixels: d.data };
      },
    });
    if (canvasSize !== 512) {
      app.engine.newDocument(canvasSize, canvasSize);
    }
    return await fn({ app, engine: app.engine, doc, win });
  } finally {
    if (app) app.destroy();
    globalThis.document = prevDoc;
    globalThis.window = prevWin;
    globalThis.ImageData = prevImgData;
    globalThis.ResizeObserver = prevResizeObserver;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCaf;
    globalThis.localStorage = prevLocalStorage;
    globalThis.Image = prevImage;
  }
}

function paintBlock(ctx, x, y, w, h, hex, alpha = 1.0) {
  const { r, g, b } = parseHexColor(hex);
  const aByte = Math.round(Math.max(0, Math.min(1, alpha)) * 255);
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
    data[i + 3] = aByte;
  }
  ctx.putImageData(new SoftImageData(data, w, h), x, y);
}

function readPixel(ctx, x, y) {
  const d = ctx.getImageData(x, y, 1, 1).data;
  return [d[0], d[1], d[2], d[3]];
}

function tagSemanticBlock(mask, x, y, w, h, maskIndex) {
  for (let py = y; py < y + h; py += 1) {
    for (let px = x; px < x + w; px += 1) {
      mask.data[py * mask.width + px] = maskIndex;
    }
  }
}

let nextPointerId = 10;

function tapCanvasAt(engine, doc, canvasX, canvasY, { pointerType = 'mouse', button = 0, isPrimary = true } = {}) {
  const vpRect = engine.viewportElement.getBoundingClientRect();
  const { clientX, clientY } = canvasToScreen(canvasX, canvasY, vpRect, engine.viewport);
  const pointerId = nextPointerId++;
  const canvas = doc.getElementById('display-canvas');
  canvas.dispatchEvent({
    type: 'pointerdown',
    pointerId,
    pointerType,
    isPrimary,
    button,
    buttons: button === 0 ? 1 : 2,
    clientX,
    clientY,
    pressure: pointerType === 'pen' ? 0.65 : 0.5,
    tiltX: 0,
    tiltY: 0,
    timeStamp: Date.now(),
    bubbles: true,
  });
  canvas.dispatchEvent({
    type: 'pointerup',
    pointerId,
    pointerType,
    isPrimary,
    button,
    buttons: 0,
    clientX,
    clientY,
    pressure: 0,
    tiltX: 0,
    tiltY: 0,
    timeStamp: Date.now() + 8,
    bubbles: true,
  });
  return { clientX, clientY, pointerId };
}

// =============================================================================
// 1. Markup, Shortcut `I`, Cursor, & Contextual Options (#350 / #361)
// =============================================================================

test('Issue #361: #tool-eyedropper markup, SVG icon, tooltip metadata, shortcut I, cursor, and contextual options hiding', async () => {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const css = fs.readFileSync(STYLES_CSS_PATH, 'utf8');

  assert.match(css, /\.display-canvas\.cursor-eyedropper\s*\{[^}]*cursor:\s*crosshair/i);
  assert.match(html, /id="tool-eyedropper"/);

  await withMockApp(async ({ app, engine, doc, win }) => {
    const btn = doc.getElementById('tool-eyedropper');
    assert.ok(btn, '#tool-eyedropper must exist in .tool-rail');
    assert.equal(btn.getAttribute('data-tool'), 'eyedropper');
    assert.equal(btn.getAttribute('aria-label'), 'Eyedropper (I)');
    assert.equal(btn.getAttribute('data-tooltip-title'), 'Eyedropper');
    assert.equal(
      btn.getAttribute('data-tooltip-desc'),
      "Pick a color from the canvas into the active object's swatches"
    );
    assert.equal(btn.getAttribute('data-tooltip-shortcut'), 'I');
    assert.equal(btn.getAttribute('data-tooltip-placement'), 'right');
    assert.equal(btn.getAttribute('title'), null);
    assert.ok(btn.querySelector('svg'), '#tool-eyedropper must contain an inline SVG icon');

    const displayCanvas = doc.getElementById('display-canvas');
    const sizeOpts = doc.getElementById('size-tool-options');
    const fillOpts = doc.getElementById('fill-tool-options');
    const shapeOpts = doc.getElementById('shape-tool-options');
    const blurOpts = doc.getElementById('blur-tool-options');
    const liquifyOpts = doc.getElementById('liquify-tool-options');

    // Click #tool-eyedropper
    btn.click();
    assert.equal(engine.tool, TOOLS.EYEDROPPER);
    assert.equal(btn.classList.contains('is-active'), true);
    assert.equal(btn.getAttribute('aria-pressed'), 'true');
    assert.equal(displayCanvas.classList.contains('cursor-eyedropper'), true);
    assert.equal(sizeOpts.classList.contains('is-hidden'), true);
    assert.equal(fillOpts.classList.contains('is-hidden'), true);
    assert.equal(shapeOpts.classList.contains('is-hidden'), true);
    assert.equal(blurOpts.classList.contains('is-hidden'), true);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), true);
    assert.equal(doc.getElementById('fill-area').hidden, true);
    assert.equal(doc.getElementById('rotation-option').hidden, true);

    // Switch back to Brush, then use keyboard shortcut `I`
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    assert.equal(displayCanvas.classList.contains('cursor-eyedropper'), false);

    win.dispatchKeyDown({ key: 'i' });
    assert.equal(engine.tool, TOOLS.EYEDROPPER);
    assert.equal(btn.classList.contains('is-active'), true);
    assert.equal(sizeOpts.classList.contains('is-hidden'), true);
    assert.equal(fillOpts.classList.contains('is-hidden'), true);

    // Pressing `I` while a text input is focused must NOT switch tools
    win.dispatchKeyDown({ key: 'b' });
    const promptInput = doc.querySelector('textarea');
    assert.ok(promptInput, 'Expected a textarea in the DOM');
    promptInput.focus();
    win.dispatchKeyDown({ key: 'i' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    promptInput.blur();

    // Pressing `I` while Lasso selection tool is active deactivates Lasso mode (even if Eyedropper was previous tool)
    // while keeping any active selection mask intact.
    win.dispatchKeyDown({ key: 'i' });
    app.lassoTool.setRect({ x: 8, y: 8, width: 16, height: 16 });
    app.lassoTool.activate('lasso');
    assert.equal(app.lassoTool.isActive(), true);
    win.dispatchKeyDown({ key: 'i' });
    assert.equal(app.lassoTool.isActive(), false);
    assert.equal(app.lassoTool.hasSelection(), true);
    assert.equal(engine.tool, TOOLS.EYEDROPPER);
    assert.equal(btn.classList.contains('is-active'), true);

    // Switching active material while Eyedropper is active keeps Eyedropper active
    engine.selectMaterial('mat_metal');
    assert.equal(engine.tool, TOOLS.EYEDROPPER);
  });
});

// =============================================================================
// 2. AC1: Existing RGB Swatch Match Restores Saved #349 Opacity & Order
// =============================================================================

test('Issue #361 AC1: Picking an existing RGB in the active object selects that swatch, restores its #349 opacity, and preserves swatch order', async () => {
  await withMockApp(async ({ engine, doc }) => {
    const wood = engine.paletteStore.getMaterial('mat_wood');
    engine.selectMaterial(wood.id);

    // Register 2 more swatches with distinct per-swatch opacities (#349)
    const baseColors = engine.paletteStore.getMaterial(wood.id).paletteColors.slice();
    engine.updateMaterial(wood.id, { opacity: 1.0 }); // initial swatch at 100%
    engine.addMaterialPaletteColor(wood.id, '#2A9D8F', 0.35);
    engine.addMaterialPaletteColor(wood.id, '#E76F51', 0.72);
    const initialColors = engine.paletteStore.getMaterial(wood.id).paletteColors.slice();
    assert.deepEqual(initialColors, [...baseColors, '#2A9D8F', '#E76F51']);

    // Select first swatch (100% opacity)
    engine.selectMaterialPaletteColor(wood.id, initialColors[0]);
    assert.equal(engine.brushColor, initialColors[0]);
    assert.equal(engine.brushOpacity, 1.0);

    // Paint semi-transparent #2A9D8F (at 35% alpha over transparent) and opaque #E76F51
    const layer = engine.layerStore.getActiveLayer();
    paintBlock(layer.drawingCtx, 10, 10, 8, 8, '#2A9D8F', 0.35);
    paintBlock(layer.drawingCtx, 30, 10, 8, 8, '#E76F51', 1.0);

    doc.getElementById('tool-eyedropper').click();

    // Tap the semi-transparent #2A9D8F region -> must match #2A9D8F and restore 0.35 opacity
    tapCanvasAt(engine, doc, 14.5, 14.5, { pointerType: 'mouse' });
    let matAfter = engine.paletteStore.getMaterial(wood.id);
    assert.equal(matAfter.color, '#2A9D8F');
    assert.ok(Math.abs(matAfter.opacity - 0.35) < 1e-6);
    assert.equal(engine.brushColor, '#2A9D8F');
    assert.ok(Math.abs(engine.brushOpacity - 0.35) < 1e-6);
    assert.deepEqual(matAfter.paletteColors, initialColors, 'Swatch count and order must remain unchanged');

    // Verify UI swatch selection outline + opacity control + color chip synced
    const swatchBtns = doc.querySelectorAll('.material-swatch-btn');
    const tealIdx = initialColors.indexOf('#2A9D8F');
    assert.equal(swatchBtns.length, initialColors.length);
    assert.equal(swatchBtns[tealIdx].classList.contains('is-selected'), true);
    assert.equal(swatchBtns[tealIdx].getAttribute('aria-pressed'), 'true');
    assert.equal(swatchBtns[0].classList.contains('is-selected'), false);
    assert.equal(doc.getElementById('input-material-opacity-num').value, '35');
    assert.equal(doc.getElementById('input-material-color').value.toUpperCase(), '#2A9D8F');

    // Tap #E76F51 -> must select #E76F51 and restore 0.72 opacity without reordering
    tapCanvasAt(engine, doc, 34.5, 14.5, { pointerType: 'pen' });
    matAfter = engine.paletteStore.getMaterial(wood.id);
    assert.equal(matAfter.color, '#E76F51');
    assert.ok(Math.abs(matAfter.opacity - 0.72) < 1e-6);
    assert.ok(Math.abs(engine.brushOpacity - 0.72) < 1e-6);
    assert.deepEqual(matAfter.paletteColors, initialColors);
    assert.equal(doc.getElementById('input-material-opacity-num').value, '72');
  });
});

// =============================================================================
// 3. AC2: New RGB Appends Once, Inherits Opacity, Selects Immediately, No Dupes
// =============================================================================

test('Issue #361 AC2: Picking an unregistered RGB appends once to the active object inheriting current opacity and never duplicates on repeated picks', async () => {
  await withMockApp(async ({ engine, doc }) => {
    const wood = engine.paletteStore.getMaterial('mat_wood');
    engine.selectMaterial(wood.id);
    engine.updateMaterial(wood.id, { opacity: 0.62 });
    const startColors = engine.paletteStore.getMaterial(wood.id).paletteColors.slice();

    const layer = engine.layerStore.getActiveLayer();
    paintBlock(layer.drawingCtx, 12, 20, 10, 10, '#3B82F6', 1.0);
    paintBlock(layer.drawingCtx, 36, 20, 10, 10, '#10B981', 1.0);

    doc.getElementById('tool-eyedropper').click();

    // First pick of #3B82F6 -> appended at end, inherits current brushOpacity (0.62), selected immediately
    tapCanvasAt(engine, doc, 16.5, 24.5, { pointerType: 'mouse' });
    let active = engine.paletteStore.getActiveMaterial();
    assert.deepEqual(active.paletteColors, [...startColors, '#3B82F6']);
    assert.equal(active.color, '#3B82F6');
    assert.ok(Math.abs(active.opacity - 0.62) < 1e-6);
    assert.ok(Math.abs(engine.brushOpacity - 0.62) < 1e-6);

    const swatchBtns = doc.querySelectorAll('.material-swatch-btn');
    const lastSwatch = swatchBtns[swatchBtns.length - 1];
    assert.equal(lastSwatch.classList.contains('is-selected'), true);
    assert.equal(lastSwatch.getAttribute('aria-pressed'), 'true');
    assert.equal(doc.getElementById('input-material-color').value.toUpperCase(), '#3B82F6');

    // Repeated picks of #3B82F6 must NEVER duplicate
    tapCanvasAt(engine, doc, 17.5, 25.5, { pointerType: 'touch' });
    tapCanvasAt(engine, doc, 15.5, 23.5, { pointerType: 'pen' });
    active = engine.paletteStore.getActiveMaterial();
    assert.deepEqual(active.paletteColors, [...startColors, '#3B82F6']);

    // Lower #3B82F6 opacity to 0.40, pick another new color #10B981 (inherits 0.40), then re-pick #3B82F6
    engine.updateMaterial(wood.id, { opacity: 0.4 });
    tapCanvasAt(engine, doc, 40.5, 24.5, { pointerType: 'mouse' });
    active = engine.paletteStore.getActiveMaterial();
    assert.deepEqual(active.paletteColors, [...startColors, '#3B82F6', '#10B981']);
    assert.equal(active.color, '#10B981');
    assert.ok(Math.abs(active.opacity - 0.4) < 1e-6);

    // Raise #10B981 opacity to 0.90, then re-pick #3B82F6 -> restores 0.40 without adding duplicate
    engine.updateMaterial(wood.id, { opacity: 0.9 });
    tapCanvasAt(engine, doc, 16.5, 24.5, { pointerType: 'mouse' });
    active = engine.paletteStore.getActiveMaterial();
    assert.deepEqual(active.paletteColors, [...startColors, '#3B82F6', '#10B981']);
    assert.equal(active.color, '#3B82F6');
    assert.ok(Math.abs(active.opacity - 0.4) < 1e-6);
  });
});

// =============================================================================
// 4. AC3: Cross-Object & Cross-Layer Picking Keeps Active State Untouched
// =============================================================================

test('Issue #361 AC3: Picking from another object or another visible layer never switches active object, active layer, pixels, or semantic masks', async () => {
  await withMockApp(async ({ engine, doc }) => {
    // Object A (active) = mat_wood; Object B = mat_metal (owns #D97706 at 0.45 opacity)
    const metal = engine.paletteStore.getMaterial('mat_metal');
    engine.addMaterialPaletteColor(metal.id, '#D97706', 0.45);
    const metalBefore = engine.paletteStore.getMaterial(metal.id);

    const wood = engine.paletteStore.getMaterial('mat_wood');
    engine.selectMaterial(wood.id);
    engine.updateMaterial(wood.id, { opacity: 0.85 });

    // Layer 1 (active): committedCanvas has #10B981 at (8..18, 8..18) and opaque #0000FF at (40..50, 40..50)
    const layer1 = engine.layerStore.getActiveLayer();
    paintBlock(layer1.committedCtx, 8, 8, 10, 10, '#10B981', 1.0);
    paintBlock(layer1.committedCtx, 40, 40, 10, 10, '#0000FF', 1.0);
    tagSemanticBlock(layer1.semanticMask, 8, 8, 10, 10, metal.maskIndex);

    // Layer 2 (above Layer 1): drawingCanvas has Object B's #D97706 at (24..34, 8..18) and 50% #FF0000 over Layer 1's #0000FF at (40..50, 40..50)
    const added2 = engine.addLayer({ name: 'Layer 2' });
    const layer2 = added2.layer;
    paintBlock(layer2.drawingCtx, 24, 8, 10, 10, '#D97706', 1.0);
    paintBlock(layer2.drawingCtx, 40, 40, 10, 10, '#FF0000', 128 / 255);
    tagSemanticBlock(layer2.semanticMask, 24, 8, 10, 10, metal.maskIndex);

    // Layer 3 (hidden top layer): painted #FF00FF directly over Layer 1's #10B981 -> MUST BE IGNORED!
    const added3 = engine.addLayer({ name: 'Hidden Layer 3' });
    const layer3 = added3.layer;
    paintBlock(layer3.drawingCtx, 8, 8, 10, 10, '#FF00FF', 1.0);
    engine.setLayerVisible(layer3.id, false);

    // Set Layer 1 active and Object A (mat_wood) active
    engine.setActiveLayer(layer1.id);
    engine.selectMaterial(wood.id);

    const rev1Before = layer1.editRevision;
    const rev2Before = layer2.editRevision;
    const mask1Before = layer1.semanticMask.data.slice();
    const mask2Before = layer2.semanticMask.data.slice();
    const draw1Before = layer1.drawingCtx.getImageData(0, 0, 64, 64).data.slice();
    const comm1Before = layer1.committedCtx.getImageData(0, 0, 64, 64).data.slice();
    const draw2Before = layer2.drawingCtx.getImageData(0, 0, 64, 64).data.slice();
    const historyLenBefore = engine.history.undoStack.length;

    doc.getElementById('tool-eyedropper').click();

    // 1. Pick Object B's #D97706 from Layer 2 while Layer 1 & Object A are active
    tapCanvasAt(engine, doc, 28.5, 12.5, { pointerType: 'mouse' });
    assert.equal(engine.paletteStore.activeMaterialId, wood.id, 'Active object must stay Object A');
    assert.equal(engine.layerStore.activeLayerId, layer1.id, 'Active layer must stay Layer 1');
    const woodAfter1 = engine.paletteStore.getMaterial(wood.id);
    assert.equal(woodAfter1.color, '#D97706');
    assert.ok(woodAfter1.paletteColors.includes('#D97706'));
    assert.ok(Math.abs(woodAfter1.opacity - 0.85) < 1e-6, 'Must inherit Object A brush opacity, not Object B opacity');
    // Object B untouched
    assert.deepEqual(engine.paletteStore.getMaterial(metal.id).paletteColors, metalBefore.paletteColors);
    assert.deepEqual(engine.paletteStore.getMaterial(metal.id).paletteOpacities, metalBefore.paletteOpacities);

    // 2. Pick committedCanvas pixel (#10B981) underneath hidden Layer 3 (#FF00FF)
    tapCanvasAt(engine, doc, 12.5, 12.5, { pointerType: 'pen' });
    assert.equal(engine.paletteStore.getActiveMaterial().color, '#10B981', 'Must sample visible committedCanvas and ignore hidden Layer 3');

    // 3. Pick blended composite pixel (50% #FF0000 on Layer 2 over opaque #0000FF on Layer 1 -> #80007F)
    tapCanvasAt(engine, doc, 44.5, 44.5, { pointerType: 'touch' });
    assert.equal(engine.paletteStore.getActiveMaterial().color, '#80007F');

    // 4. Verify zero mutations to active object, active layer, pixels, semantic masks, revisions, or history
    assert.equal(engine.paletteStore.activeMaterialId, wood.id);
    assert.equal(engine.layerStore.activeLayerId, layer1.id);
    assert.equal(layer1.editRevision, rev1Before);
    assert.equal(layer2.editRevision, rev2Before);
    assert.deepEqual(layer1.semanticMask.data, mask1Before);
    assert.deepEqual(layer2.semanticMask.data, mask2Before);
    assert.deepEqual(layer1.drawingCtx.getImageData(0, 0, 64, 64).data, draw1Before);
    assert.deepEqual(layer1.committedCtx.getImageData(0, 0, 64, 64).data, comm1Before);
    assert.deepEqual(layer2.drawingCtx.getImageData(0, 0, 64, 64).data, draw2Before);
    assert.equal(engine.history.undoStack.length, historyLenBefore);
  });
});

// =============================================================================
// 5. AC4: Transparent, Out-of-Bounds, Checkerboard, Selection Outlines,
//         Semantic Overlay, and Unconfirmed Preview Immunity
// =============================================================================

test('Issue #361 AC4: Transparent/OOB/checkerboard/selection-outline taps are no-ops; semantic overlay & unconfirmed previews never pollute sampled RGB', async () => {
  await withMockApp(async ({ app, engine, doc }) => {
    const wood = engine.paletteStore.getMaterial('mat_wood');
    engine.selectMaterial(wood.id);
    engine.updateMaterial(wood.id, { opacity: 0.77 });

    const layer = engine.layerStore.getActiveLayer();
    // Paint exact #F59E0B at (20..30, 20..30) and tag semanticMask
    paintBlock(layer.drawingCtx, 20, 20, 10, 10, '#F59E0B', 1.0);
    tagSemanticBlock(layer.semanticMask, 20, 20, 10, 10, wood.maskIndex);

    // Enable diagnostic semantic overlay AND attach an unconfirmed AI preview of bright #00FF00
    engine.setShowSemanticOverlay(true);
    const fakePreview = doc.createElement('canvas');
    fakePreview.width = 64;
    fakePreview.height = 64;
    paintBlock(fakePreview.getContext('2d'), 0, 0, 64, 64, '#00FF00', 1.0);
    const previewRes = engine.applyLayerPreview(layer.id, layer.editRevision, fakePreview);
    assert.equal(previewRes.accepted, true);

    // Create a Rectangular Marquee whose border passes through transparent pixels (5, 5) AND over artwork (20, 20)
    app.lassoTool.setRect({ x: 5, y: 5, width: 20, height: 20 });
    assert.equal(app.lassoTool.hasSelection(), true);

    doc.getElementById('tool-eyedropper').click();

    const snapBefore = () => {
      const m = engine.paletteStore.getActiveMaterial();
      return {
        color: m.color,
        opacity: m.opacity,
        paletteColors: m.paletteColors.slice(),
        paletteOpacities: m.paletteOpacities.slice(),
        brushColor: engine.brushColor,
        brushOpacity: engine.brushOpacity,
        hasSelection: app.lassoTool.hasSelection(),
        maskBounds: app.lassoTool.getState().maskBounds,
      };
    };

    const before = snapBefore();

    // 1. Transparent checkerboard pixel
    tapCanvasAt(engine, doc, 55.5, 55.5);
    assert.deepEqual(snapBefore(), before, 'Transparent checkerboard tap must be a no-op');

    // 2. Out-of-bounds taps (negative, >= width, >= height)
    tapCanvasAt(engine, doc, -5, 10);
    tapCanvasAt(engine, doc, 10, -3);
    tapCanvasAt(engine, doc, 64.2, 10);
    tapCanvasAt(engine, doc, 10, 70);
    assert.deepEqual(snapBefore(), before, 'Out-of-bounds taps must be no-ops');

    // 3. Direct tap on Rectangular Marquee outline at (5, 5) where artwork is transparent
    tapCanvasAt(engine, doc, 5.1, 5.1);
    assert.deepEqual(snapBefore(), before, 'Tap on marquee outline over transparent canvas must be a no-op');

    // 4. Right-click / non-primary pointer on painted pixel must NOT pick
    tapCanvasAt(engine, doc, 24.5, 24.5, { button: 2 });
    tapCanvasAt(engine, doc, 24.5, 24.5, { isPrimary: false });
    assert.deepEqual(snapBefore(), before, 'Secondary button and non-primary pointers must be ignored');

    // 5. Switch to Freehand Lasso outline over transparent area (2, 2) -> still a no-op
    app.lassoTool.setPolygon([
      { x: 2, y: 2 },
      { x: 28, y: 2 },
      { x: 28, y: 28 },
      { x: 2, y: 28 },
    ]);
    const beforeLasso = snapBefore();
    tapCanvasAt(engine, doc, 2.1, 2.1);
    assert.deepEqual(snapBefore(), beforeLasso, 'Tap on lasso outline over transparent canvas must be a no-op');

    // 6. Tap on real artwork (#F59E0B) underneath selection outline + semantic overlay + unconfirmed preview (#00FF00)
    tapCanvasAt(engine, doc, 24.5, 24.5);
    const activeAfter = engine.paletteStore.getActiveMaterial();
    assert.equal(activeAfter.color, '#F59E0B', 'Must sample exact committed+drawing RGB, ignoring semantic overlay, selection tint, and unconfirmed preview');
    assert.equal(app.lassoTool.hasSelection(), true, 'Picking must preserve active selection');
  });
});

// =============================================================================
// 6. AC5: Zoomed & Panned Picking (Mouse/Pen/Touch) + Brush/Fill Usage +
//         Project Save / Reload Persistence
// =============================================================================

test('Issue #361 AC5: Zoomed & panned picking works via mouse/Apple Pencil/touch, feeds Brush & Fill, and persists across project save/reload', async () => {
  let savedJson = null;

  await withMockApp(async ({ app, engine, doc, win }) => {
    const wood = engine.paletteStore.getMaterial('mat_wood');
    engine.selectMaterial(wood.id);
    engine.updateMaterial(wood.id, { opacity: 0.55 });

    const layer = engine.layerStore.getActiveLayer();
    // Place three small 2x2 distinct colored targets at exact canvas pixels
    paintBlock(layer.drawingCtx, 5, 7, 2, 2, '#DC2626', 1.0);
    paintBlock(layer.drawingCtx, 42, 19, 2, 2, '#2563EB', 1.0);
    paintBlock(layer.drawingCtx, 58, 51, 2, 2, '#16A34A', 1.0);

    // Zoom in strongly and pan far off origin
    engine.setZoom(4.5);
    engine.panBy(-115, 48);
    assert.equal(engine.viewport.zoom, 4.5);

    win.dispatchKeyDown({ key: 'i' });
    assert.equal(engine.tool, TOOLS.EYEDROPPER);

    // Mouse pick while zoomed/panned -> #DC2626
    tapCanvasAt(engine, doc, 5.5, 7.5, { pointerType: 'mouse' });
    assert.equal(engine.brushColor, '#DC2626');
    assert.ok(Math.abs(engine.brushOpacity - 0.55) < 1e-6);

    // Apple Pencil pick while zoomed/panned -> #2563EB
    engine.updateMaterial(wood.id, { opacity: 0.8 }); // saved for #DC2626
    tapCanvasAt(engine, doc, 42.5, 19.5, { pointerType: 'pen' });
    assert.equal(engine.brushColor, '#2563EB');
    assert.ok(Math.abs(engine.brushOpacity - 0.8) < 1e-6);

    // Sidecar touch tap while zoomed/panned -> #16A34A
    tapCanvasAt(engine, doc, 58.5, 51.5, { pointerType: 'touch' });
    assert.equal(engine.brushColor, '#16A34A');
    assert.ok(Math.abs(engine.brushOpacity - 0.8) < 1e-6);

    // Re-pick #DC2626 -> restores its 0.80 opacity without duplicating
    tapCanvasAt(engine, doc, 5.5, 7.5, { pointerType: 'mouse' });
    assert.equal(engine.brushColor, '#DC2626');
    assert.ok(Math.abs(engine.brushOpacity - 0.8) < 1e-6);

    // Switch to Brush (`B`) and paint with the picked swatch (#DC2626 @ 80%)
    win.dispatchKeyDown({ key: 'b' });
    engine.setBrushSize(6);
    tapCanvasAt(engine, doc, 20.5, 40.5, { pointerType: 'pen' });
    const [br, bg, bb, ba] = readPixel(layer.drawingCtx, 20, 40);
    assert.equal(br, 0xdc);
    assert.equal(bg, 0x26);
    assert.equal(bb, 0x26);
    assert.ok(Math.abs(ba - Math.round(0.8 * 255)) <= 2, `Expected brush alpha ~204, got ${ba}`);

    // Switch back to Eyedropper (`I`), pick #2563EB, then switch to Paint Bucket (`G`) and fill a selection
    win.dispatchKeyDown({ key: 'i' });
    tapCanvasAt(engine, doc, 42.5, 19.5, { pointerType: 'mouse' });
    assert.equal(engine.brushColor, '#2563EB');
    app.lassoTool.setRect({ x: 30, y: 30, width: 6, height: 6 });
    win.dispatchKeyDown({ key: 'g' });
    tapCanvasAt(engine, doc, 33.5, 33.5, { pointerType: 'mouse' });
    const [fr, fg, fb, fa] = readPixel(layer.drawingCtx, 33, 33);
    assert.equal(fr, 0x25);
    assert.equal(fg, 0x63);
    assert.equal(fb, 0xeb);
    assert.ok(Math.abs(fa - Math.round(0.8 * 255)) <= 2, `Expected fill alpha ~204, got ${fa}`);

    // Save project JSON
    savedJson = serializeProjectToJson(app);
  });

  // Reload saved project into a completely fresh app instance and verify picked swatches & opacities persisted!
  assert.ok(savedJson, 'Project JSON must be serialized');
  const parsed = validateAndParseProject(savedJson);
  assert.equal(parsed.ok, true, `Project parse failed: ${JSON.stringify(parsed.errors)}`);

  await withMockApp(async ({ app, engine, doc }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => {
        const d = decodePngBase64ToRgba(b64);
        return { width: d.width, height: d.height, naturalWidth: d.width, naturalHeight: d.height, _pixels: d.data };
      },
    });
    assert.equal(loadRes.ok, true, `loadProjectIntoApp failed: ${JSON.stringify(loadRes)}`);

    const reloadedWood = engine.paletteStore.getMaterial('mat_wood');
    assert.equal(engine.paletteStore.activeMaterialId, 'mat_wood');
    assert.equal(reloadedWood.color, '#2563EB');
    assert.ok(Math.abs(reloadedWood.opacity - 0.8) < 1e-6);
    assert.ok(reloadedWood.paletteColors.includes('#DC2626'));
    assert.ok(reloadedWood.paletteColors.includes('#2563EB'));
    assert.ok(reloadedWood.paletteColors.includes('#16A34A'));
    assert.ok(Math.abs(engine.paletteStore.getPaletteColorOpacity('mat_wood', '#DC2626') - 0.8) < 1e-6);
    assert.ok(Math.abs(engine.paletteStore.getPaletteColorOpacity('mat_wood', '#2563EB') - 0.8) < 1e-6);
    assert.ok(Math.abs(engine.paletteStore.getPaletteColorOpacity('mat_wood', '#16A34A') - 0.8) < 1e-6);
    assert.equal(engine.brushColor, '#2563EB');
    assert.ok(Math.abs(engine.brushOpacity - 0.8) < 1e-6);

    const swatchBtns = doc.querySelectorAll('.material-swatch-btn');
    assert.equal(swatchBtns.length, reloadedWood.paletteColors.length);
    const selectedBtns = swatchBtns.filter((b) => b.classList.contains('is-selected'));
    assert.equal(selectedBtns.length, 1);
  });
});
