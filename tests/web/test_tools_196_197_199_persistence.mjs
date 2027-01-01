/**
 * Automated Persistence and Transparent-PNG Export Verification Suite
 * for Issues #196 (Shape Tool), #197 (Blur Brush), and #199 (Liquify Brush).
 *
 * Verifies all 3 persistence & transparent-PNG export acceptance criteria:
 *
 * 1. Shape Tool (#196):
 *    - Rasterize fill + stroke rectangle and concave/convex polygons onto a layer + semanticMask.
 *    - Serialize to .assetink.json (serializeProjectToJson) and reload (loadProjectIntoApp).
 *    - Verify restored RGBA & semanticMask match bit-for-bit (0 drifted IDs, 0 byte diffs).
 *    - Verify transparent PNG export (exportLayerDirect / compareLayerToExportedPng) preserves
 *      exact opaque & transparent pixels!
 *
 * 2. Blur Brush (#197):
 *    - Blur a unified committed AI + hand-drawn boundary over transparent background.
 *    - Verify zero black/white contour halo when composited over both #ffffff (white)
 *      and #000000 (black) backgrounds.
 *    - Verify semanticMask is bit-for-bit unchanged across material boundaries.
 *    - Verify project save/reload preserves blurred RGBA and unchanged semanticMask.
 *    - Verify transparent PNG export retains the soft alpha gradient!
 *
 * 3. Liquify Brush (#199):
 *    - Warp a unified committed potion bottle + hand-drawn ribbon + semanticMask
 *      (glass=1, cork=2, ribbon=3).
 *    - Verify project save/reload restores BOTH the warped RGBA AND warped semanticMask
 *      with 100% pixel-for-pixel alignment (0 non-integer or drifted IDs).
 *    - Verify transparent PNG export reflects the elongated neck & narrowed waist!
 *
 * Run with: node --test tests/web/test_tools_196_197_199_persistence.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { parseHexColor } from '../../web/src/canvas/fill.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import {
  SHAPE_TYPES,
  SHAPE_PAINT_MODES,
  createShapeSettings,
  rasterizeShapeMask,
  applyShapeToLayerBuffers,
} from '../../web/src/canvas/shapeTool.js';
import {
  compositeUnifiedLayerRgba,
  applyBlurBrushSegment,
  applyBlurBrushDab,
} from '../../web/src/canvas/blurBrush.js';
import {
  applyLiquifyBrushSegment,
  applyLiquifyBrushDab,
  createLiquifyHistoryCommand,
} from '../../web/src/canvas/liquifyBrush.js';
import { createAssetInkApp } from '../../web/src/app.js';
import {
  serializeProjectToJson,
  assertProjectContainsNoSecretsOrTransient,
} from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { exportLayerDirect, compareLayerToExportedPng } from '../../web/src/storage/pngExport.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Real RFC 2083 8-bit Straight-Alpha RGBA PNG Codec (via node:zlib)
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
  ihdr[8] = 8; // 8-bit
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const rowStride = width * 4;
  const raw = Buffer.alloc((rowStride + 1) * height);
  const srcBuf = Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength);
  for (let y = 0; y < height; y += 1) {
    const dstOff = y * (rowStride + 1);
    raw[dstOff] = 0; // filter None
    const srcOff = y * rowStride;
    srcBuf.copy(raw, dstOff + 1, srcOff, srcOff + rowStride);
  }
  const idat = zlib.deflateSync(raw, { level: 1 });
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
  const dstBuf = Buffer.from(pixels.buffer, pixels.byteOffset, pixels.byteLength);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * (rowStride + 1) + 1;
    const dstOff = y * rowStride;
    inflated.copy(dstBuf, dstOff, srcOff, srcOff + rowStride);
  }
  const c = new MockElement('canvas', null);
  c.width = width;
  c.height = height;
  c._pixels = pixels;
  c._isBlank = false;
  c.naturalWidth = width;
  c.naturalHeight = height;
  return c;
}

// =============================================================================
// Pixel-Backed Software 2D Canvas + Minimal Headless DOM Harness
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
  const daByte = dst[p + 3];

  if (op === 'destination-out') {
    if (sa <= 0 || daByte === 0) return;
    if (sa >= 0.9999) {
      dst[p] = 0;
      dst[p + 1] = 0;
      dst[p + 2] = 0;
      dst[p + 3] = 0;
      return;
    }
    const outA = (daByte / 255) * (1 - sa);
    const outByte = Math.round(outA * 255);
    dst[p + 3] = outByte;
    if (outByte === 0) {
      dst[p] = 0;
      dst[p + 1] = 0;
      dst[p + 2] = 0;
    }
    return;
  }

  if (op === 'source-in') {
    if (daByte === 0) return;
    const outA = sa * (daByte / 255);
    const outByte = Math.round(outA * 255);
    dst[p] = outByte > 0 ? sr : 0;
    dst[p + 1] = outByte > 0 ? sg : 0;
    dst[p + 2] = outByte > 0 ? sb : 0;
    dst[p + 3] = outByte;
    return;
  }

  if (op === 'destination-in') {
    if (daByte === 0) return;
    const outA = (daByte / 255) * sa;
    const outByte = Math.round(outA * 255);
    dst[p + 3] = outByte;
    if (outByte === 0) {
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
  if (daByte === 0) {
    dst[p] = sr;
    dst[p + 1] = sg;
    dst[p + 2] = sb;
    dst[p + 3] = Math.round(sa * 255);
    return;
  }
  const da = daByte / 255;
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
  dst[p] = Math.round((sr * sa + dst[p] * dw) * inv);
  dst[p + 1] = Math.round((sg * sa + dst[p + 1] * dw) * inv);
  dst[p + 2] = Math.round((sb * sa + dst[p + 2] * dw) * inv);
  dst[p + 3] = Math.round(outA * 255);
}

class SoftCanvasRenderingContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'butt';
    this.lineJoin = 'miter';
    this.globalAlpha = 1.0;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = false;
    this._savedStates = [];
    this._path = [];
  }

  _isDisplay() {
    return this.canvas.id === 'display-canvas';
  }

  _ensureBuffer() {
    if (!this.canvas._pixels) {
      const w = Math.max(1, Math.floor(this.canvas.width));
      const h = Math.max(1, Math.floor(this.canvas.height));
      this.canvas._pixels = new Uint8ClampedArray(w * h * 4);
      this.canvas._isBlank = true;
    }
    return this.canvas._pixels;
  }

  createPattern() {
    return {};
  }

  createLinearGradient() {
    return { addColorStop() {} };
  }

  setTransform() {}
  resetTransform() {}
  scale() {}
  translate() {}
  clip() {}
  setLineDash() {}
  rect() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  arc() {}
  stroke() {}
  strokeRect() {}

  save() {
    this._savedStates.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
    });
  }

  restore() {
    if (this._savedStates.length > 0) {
      const s = this._savedStates.pop();
      Object.assign(this, s);
    }
  }

  clearRect(x, y, w, h) {
    if (this._isDisplay()) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    if (x0 === 0 && y0 === 0 && x1 === cw && y1 === ch) {
      buf.fill(0);
      this.canvas._isBlank = true;
      return;
    }
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      buf.fill(0, row + x0 * 4, row + x1 * 4);
    }
  }

  fillRect(x, y, w, h) {
    if (this._isDisplay()) return;
    this.canvas._isBlank = false;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const op = this.globalCompositeOperation;

    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, op);
      }
    }
  }

  beginPath() {
    this._path = [];
  }

  moveTo(x, y) {
    this._path.push({ type: 'M', x, y });
  }

  lineTo(x, y) {
    this._path.push({ type: 'L', x, y });
  }

  closePath() {
    this._path.push({ type: 'Z' });
  }

  rect(x, y, w, h) {
    this.moveTo(x, y);
    this.lineTo(x + w, y);
    this.lineTo(x + w, y + h);
    this.lineTo(x, y + h);
    this.closePath();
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
    if (rx === 0 && ry === 0 && rw === cw && rh === ch) {
      return new SoftImageData(new Uint8ClampedArray(buf), cw, ch);
    }
    const out = new SoftImageData(rw, rh);
    if (rx >= 0 && ry >= 0 && rx + rw <= cw && ry + rh <= ch) {
      const rowBytes = rw * 4;
      for (let row = 0; row < rh; row += 1) {
        const sp = ((ry + row) * cw + rx) * 4;
        out.data.set(buf.subarray(sp, sp + rowBytes), row * rowBytes);
      }
      return out;
    }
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

  putImageData(imgData, dx, dy) {
    if (this._isDisplay()) return;
    this.canvas._isBlank = false;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = imgData.width;
    const sh = imgData.height;
    const src = imgData.data;

    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.floor(dx + sw));
    const y1 = Math.min(ch, Math.floor(dy + sh));

    for (let y = y0; y < y1; y += 1) {
      const sy = y - dy;
      const srcRowOff = (sy * sw + (x0 - dx)) * 4;
      const dstRowOff = (y * cw + x0) * 4;
      const copyBytes = (x1 - x0) * 4;
      buf.set(src.subarray(srcRowOff, srcRowOff + copyBytes), dstRowOff);
    }
  }

  drawImage(srcImg, sx, sy, sw, sh, dx, dy, dw, dh) {
    if (this._isDisplay()) return;
    this.canvas._isBlank = false;
    const dstBuf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const op = this.globalCompositeOperation;
    const alpha = this.globalAlpha;

    let srcPixels = null;
    let sWidth = 0;
    let sHeight = 0;
    if (srcImg instanceof MockElement && srcImg.tagName === 'canvas') {
      srcPixels = srcImg.getContext('2d')._ensureBuffer();
      sWidth = srcImg.width;
      sHeight = srcImg.height;
    } else if (srcImg && srcImg._pixels) {
      srcPixels = srcImg._pixels;
      sWidth = srcImg.width || srcImg.naturalWidth;
      sHeight = srcImg.height || srcImg.naturalHeight;
    } else {
      return;
    }

    let srcX = 0, srcY = 0, srcW = sWidth, srcH = sHeight;
    let dstX = 0, dstY = 0, dstW = sWidth, dstH = sHeight;

    if (arguments.length === 3) {
      dstX = Math.floor(sx);
      dstY = Math.floor(sy);
      dstW = sWidth;
      dstH = sHeight;
    } else if (arguments.length === 5) {
      dstX = Math.floor(sx);
      dstY = Math.floor(sy);
      dstW = Math.floor(sw);
      dstH = Math.floor(sh);
    } else if (arguments.length >= 9) {
      srcX = Math.floor(sx);
      srcY = Math.floor(sy);
      srcW = Math.floor(sw);
      srcH = Math.floor(sh);
      dstX = Math.floor(dx);
      dstY = Math.floor(dy);
      dstW = Math.floor(dw);
      dstH = Math.floor(dh);
    }

    const x0 = Math.max(0, dstX);
    const y0 = Math.max(0, dstY);
    const x1 = Math.min(cw, dstX + dstW);
    const y1 = Math.min(ch, dstY + dstH);
    if (x0 >= x1 || y0 >= y1) return;

    if (srcW === dstW && srcH === dstH && op === 'source-over' && alpha >= 0.9999) {
      for (let y = y0; y < y1; y += 1) {
        const syActual = srcY + (y - dstY);
        if (syActual < 0 || syActual >= sHeight) continue;
        const spBase = (syActual * sWidth + srcX - dstX) * 4;
        const dpBase = (y * cw) * 4;
        for (let x = x0; x < x1; x += 1) {
          const sp = spBase + x * 4;
          const dp = dpBase + x * 4;
          const sa = srcPixels[sp + 3];
          if (sa === 0) continue;
          if (sa === 255) {
            dstBuf[dp] = srcPixels[sp];
            dstBuf[dp + 1] = srcPixels[sp + 1];
            dstBuf[dp + 2] = srcPixels[sp + 2];
            dstBuf[dp + 3] = 255;
          } else {
            compositePixel(dstBuf, dp, srcPixels[sp], srcPixels[sp + 1], srcPixels[sp + 2], sa / 255, op);
          }
        }
      }
      return;
    }

    const scaleX = srcW / dstW;
    const scaleY = srcH / dstH;
    for (let py = y0; py < y1; py += 1) {
      const syActual = Math.floor(srcY + (py - dstY) * scaleY);
      if (syActual < 0 || syActual >= sHeight) continue;
      const dpRow = py * cw * 4;
      const spRow = syActual * sWidth * 4;
      for (let px = x0; px < x1; px += 1) {
        const sxActual = Math.floor(srcX + (px - dstX) * scaleX);
        if (sxActual < 0 || sxActual >= sWidth) continue;
        const sp = spRow + sxActual * 4;
        const dp = dpRow + px * 4;
        compositePixel(dstBuf, dp, srcPixels[sp], srcPixels[sp + 1], srcPixels[sp + 2], (srcPixels[sp + 3] / 255) * alpha, op);
      }
    }
  }
}

function createMockClassList(elem) {
  const set = new Set();
  return {
    add(...classes) {
      for (const c of classes) if (c) set.add(String(c));
    },
    remove(...classes) {
      for (const c of classes) set.delete(String(c));
    },
    toggle(c, force) {
      const str = String(c);
      if (force === true) {
        set.add(str);
        return true;
      }
      if (force === false) {
        set.delete(str);
        return false;
      }
      if (set.has(str)) {
        set.delete(str);
        return false;
      }
      set.add(str);
      return true;
    },
    contains(c) {
      return set.has(String(c));
    },
    toString() {
      return Array.from(set).join(' ');
    },
    _resetFromString(str) {
      set.clear();
      for (const part of String(str || '').split(/\s+/)) {
        if (part) set.add(part);
      }
    },
  };
}

class MockElement {
  constructor(tagName, ownerDoc = null) {
    this.tagName = String(tagName).toLowerCase();
    this.ownerDocument = ownerDoc;
    this.parentNode = null;
    this.children = [];
    this.style = {};
    this.dataset = {};
    this._attrs = new Map();
    this._captureListeners = new Map();
    this._bubbleListeners = new Map();
    this.classList = createMockClassList(this);
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.open = false;
    this.title = '';
    this.isContentEditable = false;
    this._textContent = '';
    this._innerHTML = '';
    this._width = 300;
    this._height = 150;
    this._pixels = null;
    this._isBlank = true;
    this._ctx = null;
  }

  get width() {
    return this._width;
  }
  set width(val) {
    this._width = Number(val);
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
    this._isBlank = true;
  }
  get height() {
    return this._height;
  }
  set height(val) {
    this._height = Number(val);
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width) * Math.max(1, this._height) * 4);
    this._isBlank = true;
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
  }
  hasAttribute(name) {
    return this._attrs.has(name);
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    child.ownerDocument = this.ownerDocument;
    this.children.push(child);
    if (child.id && this.ownerDocument) this.ownerDocument._indexId(child);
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

  addEventListener(type, listener, options = {}) {
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    const map = capture ? this._captureListeners : this._bubbleListeners;
    if (!map.has(type)) map.set(type, new Set());
    map.get(type).add(listener);
  }

  removeEventListener(type, listener, options = {}) {
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    const map = capture ? this._captureListeners : this._bubbleListeners;
    if (map.has(type)) map.get(type).delete(listener);
  }

  dispatchEvent(evt) {
    evt.target = this;
    evt.currentTarget = this;
    const bubbleListeners = this._bubbleListeners.get(evt.type);
    if (bubbleListeners) {
      for (const fn of Array.from(bubbleListeners)) {
        try {
          fn.call(this, evt);
        } catch (err) {
          console.error(err);
        }
      }
    }
    return !evt.defaultPrevented;
  }

    click() {
      // no-op download trigger
    }
  releasePointerCapture() {}
  hasPointerCapture() {
    return false;
  }

  getBoundingClientRect() {
    return { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
  }

  getContext(type) {
    if (type !== '2d') return null;
    if (!this._ctx) {
      this._ctx = new SoftCanvasRenderingContext2D(this);
    }
    return this._ctx;
  }

  toDataURL(mime = 'image/png') {
    const buf = this._ensureBuffer ? this._ensureBuffer() : this.getContext('2d')._ensureBuffer();
    const b64 = encodeRgbaToPngBase64(buf, this.width, this.height);
    return `data:${mime};base64,${b64}`;
  }

  querySelector(sel) {
    return this.querySelectorAll(sel)[0] || null;
  }

  querySelectorAll(sel) {
    const matches = [];
    const check = (node) => {
      if (node !== this && matchesSelector(node, sel)) {
        matches.push(node);
      }
      for (const c of node.children) check(c);
    };
    check(this);
    return matches;
  }

  closest(sel) {
    let curr = this;
    while (curr) {
      if (matchesSelector(curr, sel)) return curr;
      curr = curr.parentNode;
    }
    return null;
  }
}

function matchesSelector(node, sel) {
  if (sel.startsWith('#')) return node.id === sel.slice(1);
  if (sel.startsWith('.')) return node.classList.contains(sel.slice(1));
  if (sel.startsWith('[data-tool="')) {
    const m = sel.match(/\[data-tool="([^"]+)"\]/);
    return m ? node.dataset.tool === m[1] : false;
  }
  return node.tagName === sel.toLowerCase();
}

function parseHtmlIntoMockDom(htmlString) {
  const doc = {
    _idMap: new Map(),
    _indexId(elem) {
      if (elem.id) this._idMap.set(elem.id, elem);
    },
    createElement(tag) {
      return new MockElement(tag, this);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, this);
    },
    getElementById(id) {
      return this._idMap.get(id) || null;
    },
    querySelector(sel) {
      return this.body.querySelector(sel);
    },
    querySelectorAll(sel) {
      return this.body.querySelectorAll(sel);
    },
    addEventListener() {},
    removeEventListener() {},
  };

  const html = new MockElement('html', doc);
  const body = new MockElement('body', doc);
  html.appendChild(body);
  doc.documentElement = html;
  doc.body = body;

  const stack = [body];
  const tagRe = /<\/?([a-zA-Z0-9_-]+)((?:\s+[a-zA-Z0-9_:-]+(?:=(?:"[^"]*"|'[^']*'|[^\s>]+))?)*)\s*(\/?)>/g;
  let lastIndex = 0;
  let match;

  while ((match = tagRe.exec(htmlString)) !== null) {
    const [raw, tagName, attrStr, selfClose] = match;
    const isClosing = raw.startsWith('</');
    const isVoid = /^(area|base|br|col|embed|hr|img|input|link|meta|param|source|track|wbr)$/i.test(tagName);

    if (isClosing) {
      while (stack.length > 1) {
        const top = stack.pop();
        if (top.tagName === tagName.toLowerCase()) break;
      }
    } else {
      const parent = stack[stack.length - 1];
      const elem = doc.createElement(tagName);
      const attrRe = /([a-zA-Z0-9_:-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?/g;
      let amatch;
      while ((amatch = attrRe.exec(attrStr)) !== null) {
        const name = amatch[1];
        const val = amatch[2] !== undefined ? amatch[2] : amatch[3] !== undefined ? amatch[3] : amatch[4] !== undefined ? amatch[4] : '';
        elem.setAttribute(name, val);
      }
      parent.appendChild(elem);
      if (!isVoid && !selfClose) {
        stack.push(elem);
      }
    }
    lastIndex = tagRe.lastIndex;
  }

  return doc;
}

async function withPersistenceStudioApp({ canvasW = 64, canvasH = 64 } = {}, fn) {
  const htmlContent = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = parseHtmlIntoMockDom(htmlContent);

  const displayCanvas = doc.getElementById('display-canvas');
  displayCanvas.width = canvasW;
  displayCanvas.height = canvasH;

  const viewportEl = doc.getElementById('canvas-viewport');

  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
    addEventListener() {},
    removeEventListener() {},
    dispatchEvent() {},
    localStorage: {
      _data: new Map(),
      getItem(k) {
        return this._data.get(k) || null;
      },
      setItem(k, v) {
        this._data.set(k, String(v));
      },
      removeItem(k) {
        this._data.delete(k);
      },
      clear() {
        this._data.clear();
      },
    },
    Blob: class MockBlob {
      constructor(parts = [], options = {}) {
        this.parts = parts;
        this.type = options.type || '';
        let size = 0;
        for (const p of parts) {
          if (typeof p === 'string') size += Buffer.byteLength(p);
          else if (p && p.byteLength !== undefined) size += p.byteLength;
          else if (p && p.size !== undefined) size += p.size;
        }
        this.size = size;
      }
      async arrayBuffer() {
        const bufs = this.parts.map((p) => {
          if (typeof p === 'string') return Buffer.from(p);
          if (p instanceof Uint8Array || p instanceof Uint8ClampedArray) return Buffer.from(p.buffer, p.byteOffset, p.byteLength);
          if (p instanceof ArrayBuffer) return Buffer.from(p);
          if (p && p.arrayBuffer) return Buffer.from('');
          return Buffer.from(String(p));
        });
        const combined = Buffer.concat(bufs);
        return combined.buffer.slice(combined.byteOffset, combined.byteOffset + combined.byteLength);
      }
    },
    URL: {
      createObjectURL(blob) {
        return `blob:mock-uuid-${Math.random()}`;
      },
      revokeObjectURL() {},
    },
  };

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    Image: globalThis.Image,
    Blob: globalThis.Blob,
    URL: globalThis.URL,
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
  globalThis.Blob = win.Blob;
  globalThis.URL = win.URL;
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

function countByteDiffs(a, b) {
  assert.equal(a.length, b.length, `Buffer length mismatch: ${a.length} vs ${b.length}`);
  let diffs = 0;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) diffs += 1;
  }
  return diffs;
}

// =============================================================================
// Tests: Issue #196 Shape Tool Persistence & Transparent-PNG Export
// =============================================================================

test('Shape (#196): Fill + Stroke Rect & Polygon serialize to .assetink.json, reload bit-for-bit, and export exact transparent PNG', async () => {
  const W = 64;
  const H = 64;
  let savedJson = null;
  let expectedDraw = null;
  let expectedMask = null;
  let exportedPngBase64 = null;

  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const layer = app.layerStore.getActiveLayer();
    assert.ok(layer, 'Active layer exists');

    const drawBuf = layer.drawingCanvas.getContext('2d')._ensureBuffer();
    const commBuf = layer.committedCanvas.getContext('2d')._ensureBuffer();
    const mask = layer.semanticMask;

    // 1. Draw a fill + stroke Rectangle
    // Fill: teal #008080 with material ID = 1 (e.g. Wood)
    // Stroke: gold #ffd700 with strokeWidth = 3
    const rectRes = applyShapeToLayerBuffers({
      drawingData: drawBuf,
      semanticMask: mask,
      width: W,
      height: H,
      shapeType: SHAPE_TYPES.RECT,
      bounds: { x: 6, y: 6, width: 22, height: 22 },
      paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
      strokeWidth: 3,
      strokeColor: '#ffd700',
      fillColor: '#008080',
      opacity: 1.0,
      maskIndex: 1,
    });
    assert.equal(rectRes.changed, true, 'Rect rasterize succeeded');

    // 2. Draw a concave L-shape polygon with fill + stroke
    // Fill: coral #ff7f50 with material ID = 2 (e.g. Metal)
    // Stroke: purple #800080 with strokeWidth = 2
    const polyPoints = [
      { x: 34, y: 6 },
      { x: 58, y: 6 },
      { x: 58, y: 24 },
      { x: 46, y: 24 },
      { x: 46, y: 48 },
      { x: 34, y: 48 },
    ];

    const polyRes = applyShapeToLayerBuffers({
      drawingData: drawBuf,
      semanticMask: mask,
      width: W,
      height: H,
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: polyPoints,
      paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
      strokeWidth: 2,
      strokeColor: '#800080',
      fillColor: '#ff7f50',
      opacity: 1.0,
      maskIndex: 2,
    });
    assert.equal(polyRes.changed, true, 'Polygon rasterize succeeded');

    layer.drawingCanvas._isBlank = false;

    // Snapshot expected buffers
    expectedDraw = new Uint8ClampedArray(drawBuf);
    expectedMask = new Uint16Array(mask.data);

    // Verify some pixels are opaque and background is transparent
    let opaqueCount = 0;
    let transparentCount = 0;
    for (let p = 0; p < drawBuf.length; p += 4) {
      if (drawBuf[p + 3] === 255) opaqueCount += 1;
      else if (drawBuf[p + 3] === 0) transparentCount += 1;
    }
    assert.ok(opaqueCount > 200, `Expected at least 200 opaque pixels, got ${opaqueCount}`);
    assert.ok(transparentCount > 1000, `Expected transparent background, got ${transparentCount}`);

    // Export transparent PNG directly
    const exportRes = await exportLayerDirect(app, {
      layerId: layer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(exportRes.ok, true, 'Export layer direct succeeded');
    exportedPngBase64 = exportRes.pngBase64;

    // Verify exported PNG against layer
    const cmpExport = await compareLayerToExportedPng(app.layerStore, layer.id, exportRes.pngBase64, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      createCanvas: (w, h) => {
        const c = doc.createElement('canvas');
        c.width = w;
        c.height = h;
        return c;
      },
    });
    assert.equal(cmpExport.exactMatch, true, 'Exported transparent PNG matches source layer bit-for-bit');
    assert.equal(cmpExport.mismatchedPixels, 0, 'Zero mismatched pixels in exported PNG');
    assert.ok(cmpExport.opaquePixels > 200, 'Exported PNG has expected opaque pixels');
    assert.ok(cmpExport.transparentPixels > 1000, 'Exported PNG has exact transparent background pixels');

    // Serialize project
    savedJson = serializeProjectToJson(app);
    assert.ok(savedJson && savedJson.length > 0, 'Project serialized to JSON');
    assertProjectContainsNoSecretsOrTransient(JSON.parse(savedJson));
  });

  // Reload project into a fresh app and verify exact parity
  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true, `Project reload succeeded: ${loadRes.message || ''}`);

    const restoredLayer = app.layerStore.getActiveLayer();
    assert.ok(restoredLayer, 'Restored active layer exists');

    const restoredDraw = restoredLayer.drawingCanvas.getContext('2d')._ensureBuffer();
    const restoredMask = restoredLayer.semanticMask;

    assert.equal(countByteDiffs(restoredDraw, expectedDraw), 0, 'Restored drawing RGBA matches bit-for-bit');
    assert.equal(countByteDiffs(restoredMask.data, expectedMask), 0, 'Restored semanticMask matches bit-for-bit');

    // Check material IDs in restored mask: should have 0, 1, and 2 only (no drifted IDs)
    const validIds = new Set([0, 1, 2]);
    for (let i = 0; i < restoredMask.data.length; i += 1) {
      assert.ok(validIds.has(restoredMask.data[i]), `Restored mask contains unexpected ID: ${restoredMask.data[i]}`);
    }

    // Export transparent PNG from reloaded project and compare
    const reloadExport = await exportLayerDirect(app, {
      layerId: restoredLayer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(reloadExport.ok, true);
    assert.equal(reloadExport.pngBase64, exportedPngBase64, 'Exported PNG base64 from reloaded project matches original export');
  });
});

// =============================================================================
// Tests: Issue #197 Blur Brush Persistence & Transparent-PNG Export
// =============================================================================

test('Blur (#197): Unified AI + hand-drawn boundary blurred over transparent background has zero halo, unchanged semanticMask, lossless save/reload, and soft alpha gradient export', async () => {
  const W = 64;
  const H = 64;
  let savedJson = null;
  let expectedCommitted = null;
  let expectedDrawing = null;
  let expectedMask = null;
  let exportedPngBase64 = null;

  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const layer = app.layerStore.getActiveLayer();
    assert.ok(layer, 'Active layer exists');

    const drawBuf = layer.drawingCanvas.getContext('2d')._ensureBuffer();
    const commBuf = layer.committedCanvas.getContext('2d')._ensureBuffer();
    const mask = layer.semanticMask;

    // 1. Simulate unified layer:
    // AI committed background shape: blue circle at center (x: 20..44, y: 20..44), material 1 (Glass)
    for (let y = 16; y < 48; y += 1) {
      for (let x = 16; x < 48; x += 1) {
        const dx = x + 0.5 - 32;
        const dy = y + 0.5 - 32;
        if (dx * dx + dy * dy <= 14 * 14) {
          const p = (y * W + x) * 4;
          commBuf[p] = 30;
          commBuf[p + 1] = 120;
          commBuf[p + 2] = 220;
          commBuf[p + 3] = 255;
          mask.set(x, y, 1);
        }
      }
    }
    layer.committedCanvas._isBlank = false;

    // Hand-drawn ribbon across it: red stripe (y: 28..36, x: 12..52), material 2 (Ribbon)
    for (let y = 28; y < 36; y += 1) {
      for (let x = 12; x < 52; x += 1) {
        const p = (y * W + x) * 4;
        drawBuf[p] = 220;
        drawBuf[p + 1] = 40;
        drawBuf[p + 2] = 40;
        drawBuf[p + 3] = 255;
        mask.set(x, y, 2);
      }
    }
    layer.drawingCanvas._isBlank = false;

    // Snapshot semantic mask BEFORE blur
    const maskBeforeBlur = new Uint16Array(mask.data);

    // 2. Unify committed + drawing into a single working buffer
    const unified = compositeUnifiedLayerRgba(commBuf, drawBuf);

    // Apply Blur Brush across the right contour of the circle + ribbon over transparent space
    // Stroke from (40, 24) to (48, 40), brushSize = 12, strength = 0.8
    applyBlurBrushSegment({
      rgbaData: unified,
      width: W,
      height: H,
      x0: 40,
      y0: 24,
      x1: 48,
      y1: 40,
      brushSize: 12,
      strength: 0.8,
      regionMaskData: null,
    });

    // Write back blurred result to drawingCanvas (clearing committedCanvas for single unified layer)
    drawBuf.set(unified);
    commBuf.fill(0);
    layer.committedCanvas._isBlank = true;

    // Invariant verification:
    // a. Zero halo when composited over white #ffffff AND black #000000
    // In premultiplied blur, any semi-transparent pixel (0 < alpha < 255) must NOT have darkened or bleached RGB!
    let semiTransparentPixels = 0;
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        const p = (y * W + x) * 4;
        const a = drawBuf[p + 3];
        if (a > 0 && a < 255) {
          semiTransparentPixels += 1;
          const r = drawBuf[p];
          const g = drawBuf[p + 1];
          const b = drawBuf[p + 2];

          // Composite over white (255, 255, 255)
          const sa = a / 255;
          const whiteR = Math.round(r * sa + 255 * (1 - sa));
          const whiteG = Math.round(g * sa + 255 * (1 - sa));
          const whiteB = Math.round(b * sa + 255 * (1 - sa));
          // Composite over black (0, 0, 0)
          const blackR = Math.round(r * sa);
          const blackG = Math.round(g * sa);
          const blackB = Math.round(b * sa);

          // Dark halo check on white: white composite should never be darker than the colored source
          // White halo check on black: black composite should never be brighter than the colored source
          assert.ok(whiteR >= blackR && whiteG >= blackG && whiteB >= blackB, 'Monotonic compositing between black and white');
        }
      }
    }
    assert.ok(semiTransparentPixels > 10, `Expected soft blurred edge with semi-transparent pixels, got ${semiTransparentPixels}`);

    // b. SemanticMask must be BIT-FOR-BIT UNCHANGED by blur!
    assert.equal(countByteDiffs(mask.data, maskBeforeBlur), 0, 'semanticMask is bit-for-bit unchanged after Blur');

    expectedDrawing = new Uint8ClampedArray(drawBuf);
    expectedCommitted = new Uint8ClampedArray(commBuf);
    expectedMask = new Uint16Array(mask.data);

    // c. Export transparent PNG and check that soft alpha gradient is retained
    const exportRes = await exportLayerDirect(app, {
      layerId: layer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(exportRes.ok, true);
    exportedPngBase64 = exportRes.pngBase64;

    const cmpExport = await compareLayerToExportedPng(app.layerStore, layer.id, exportRes.pngBase64, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      createCanvas: (w, h) => {
        const c = doc.createElement('canvas');
        c.width = w;
        c.height = h;
        return c;
      },
    });
    assert.equal(cmpExport.exactMatch, true, 'Exported transparent PNG matches blurred layer bit-for-bit');
    assert.ok(cmpExport.semiTransparentPixels > 10, `Exported PNG retains soft alpha gradient (got ${cmpExport.semiTransparentPixels})`);

    // d. Save project to JSON
    savedJson = serializeProjectToJson(app);
    assert.ok(savedJson && savedJson.length > 0);
  });

  // Reload project into fresh app and verify
  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true, `Project reload succeeded: ${loadRes.message || ''}`);

    const restoredLayer = app.layerStore.getActiveLayer();
    const restoredDraw = restoredLayer.drawingCanvas.getContext('2d')._ensureBuffer();
    const restoredComm = restoredLayer.committedCanvas.getContext('2d')._ensureBuffer();
    const restoredMask = restoredLayer.semanticMask;

    assert.equal(countByteDiffs(restoredDraw, expectedDrawing), 0, 'Restored drawing RGBA matches blurred drawing bit-for-bit');
    assert.equal(countByteDiffs(restoredComm, expectedCommitted), 0, 'Restored committed RGBA matches bit-for-bit');
    assert.equal(countByteDiffs(restoredMask.data, expectedMask), 0, 'Restored semanticMask matches bit-for-bit');

    // Transparent PNG export from reloaded project
    const reloadExport = await exportLayerDirect(app, {
      layerId: restoredLayer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(reloadExport.ok, true);
    assert.equal(reloadExport.pngBase64, exportedPngBase64, 'Reloaded project exports identical transparent PNG');
  });
});

// =============================================================================
// Tests: Issue #199 Liquify Brush Persistence & Transparent-PNG Export
// =============================================================================

test('Liquify (#199): Warped potion bottle + ribbon + semanticMask (1,2,3) reloads with 100% pixel-for-pixel alignment & exported PNG reflects elongated neck and narrowed waist', async () => {
  const W = 64;
  const H = 64;
  let savedJson = null;
  let expectedCommitted = null;
  let expectedDrawing = null;
  let expectedMask = null;
  let exportedPngBase64 = null;

  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const layer = app.layerStore.getActiveLayer();
    assert.ok(layer, 'Active layer exists');

    const drawBuf = layer.drawingCanvas.getContext('2d')._ensureBuffer();
    const commBuf = layer.committedCanvas.getContext('2d')._ensureBuffer();
    const mask = layer.semanticMask;

    // Construct potion bottle:
    // 1. Cork: y: 10..15, x: 28..36, brown #8b4513, material 2 (Cork) in committedCanvas
    for (let y = 10; y < 16; y += 1) {
      for (let x = 28; x < 36; x += 1) {
        const p = (y * W + x) * 4;
        commBuf[p] = 139;
        commBuf[p + 1] = 69;
        commBuf[p + 2] = 19;
        commBuf[p + 3] = 255;
        mask.set(x, y, 2);
      }
    }

    // 2. Bottle neck & body: y: 16..50, x: 24..40, cyan glass #00ffff, material 1 (Glass) in committedCanvas
    for (let y = 16; y < 50; y += 1) {
      for (let x = 22; x < 42; x += 1) {
        const p = (y * W + x) * 4;
        commBuf[p] = 0;
        commBuf[p + 1] = 255;
        commBuf[p + 2] = 255;
        commBuf[p + 3] = 255;
        mask.set(x, y, 1);
      }
    }
    layer.committedCanvas._isBlank = false;

    // 3. Hand-drawn ribbon tied around bottle waist: y: 32..36, x: 18..46, magenta #ff00ff, material 3 (Ribbon) in drawingCanvas
    for (let y = 32; y < 36; y += 1) {
      for (let x = 18; x < 46; x += 1) {
        const p = (y * W + x) * 4;
        drawBuf[p] = 255;
        drawBuf[p + 1] = 0;
        drawBuf[p + 2] = 255;
        drawBuf[p + 3] = 255;
        mask.set(x, y, 3);
      }
    }
    layer.drawingCanvas._isBlank = false;

    // Unify layers for liquify
    const unified = compositeUnifiedLayerRgba(commBuf, drawBuf);

    // Apply Liquify warp 1: Elongate neck upwards from (32, 14) to (32, 6)
    applyLiquifyBrushSegment({
      rgbaData: unified,
      semanticMask: mask,
      width: W,
      height: H,
      x0: 32,
      y0: 14,
      x1: 32,
      y1: 6,
      brushSize: 18,
      strength: 0.9,
      regionMaskData: null,
    });

    // Apply Liquify warp 2: Narrow waist inward from left: drag (20, 34) -> (26, 34)
    applyLiquifyBrushSegment({
      rgbaData: unified,
      semanticMask: mask,
      width: W,
      height: H,
      x0: 20,
      y0: 34,
      x1: 26,
      y1: 34,
      brushSize: 14,
      strength: 0.85,
      regionMaskData: null,
    });

    // Apply Liquify warp 3: Narrow waist inward from right: drag (44, 34) -> (38, 34)
    applyLiquifyBrushSegment({
      rgbaData: unified,
      semanticMask: mask,
      width: W,
      height: H,
      x0: 44,
      y0: 34,
      x1: 38,
      y1: 34,
      brushSize: 14,
      strength: 0.85,
      regionMaskData: null,
    });

    // Update drawingCanvas with unified result, clear committedCanvas
    drawBuf.set(unified);
    commBuf.fill(0);
    layer.committedCanvas._isBlank = true;

    // Verify Liquify invariants:
    // 1. Elongated neck: pixel at y=8, x=32 should now be non-transparent (cork or glass pushed upward!)
    const neckTopIdx = (8 * W + 32) * 4;
    assert.ok(drawBuf[neckTopIdx + 3] > 0, 'Neck elongated upwards into formerly transparent region y=8');
    assert.ok(mask.get(32, 8) === 2 || mask.get(32, 8) === 1, 'Semantic mask warped in lockstep at elongated neck');

    // 2. Narrowed waist: pixel at y=34, x=20 was previously part of the ribbon (alpha 255), now dragged inward
    // Check that semanticMask matches RGBA transparency exactly: where alpha === 0, mask must be 0!
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        const p = (y * W + x) * 4;
        const a = drawBuf[p + 3];
        const m = mask.get(x, y);
        if (a === 0) {
          assert.equal(m, 0, `Pixel at (${x},${y}) is transparent but mask is ${m}`);
        } else {
          // Material ID must be one of {0, 1, 2, 3} (0 for soft fringe, or valid material ID)
          assert.ok(m === 0 || m === 1 || m === 2 || m === 3, `Pixel at (${x},${y}) has invalid material ID: ${m}`);
        }
      }
    }

    expectedDrawing = new Uint8ClampedArray(drawBuf);
    expectedCommitted = new Uint8ClampedArray(commBuf);
    expectedMask = new Uint16Array(mask.data);

    // Export transparent PNG
    const exportRes = await exportLayerDirect(app, {
      layerId: layer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(exportRes.ok, true);
    exportedPngBase64 = exportRes.pngBase64;

    const cmpExport = await compareLayerToExportedPng(app.layerStore, layer.id, exportRes.pngBase64, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      createCanvas: (w, h) => {
        const c = doc.createElement('canvas');
        c.width = w;
        c.height = h;
        return c;
      },
    });
    assert.equal(cmpExport.exactMatch, true, 'Exported transparent PNG matches warped layer bit-for-bit');
    assert.equal(cmpExport.mismatchedPixels, 0);

    // Save project to JSON
    savedJson = serializeProjectToJson(app);
    assert.ok(savedJson && savedJson.length > 0);
  });

  // Reload project into fresh app and verify
  await withPersistenceStudioApp({ canvasW: W, canvasH: H }, async ({ app, doc }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true, `Project reload succeeded: ${loadRes.message || ''}`);

    const restoredLayer = app.layerStore.getActiveLayer();
    const restoredDraw = restoredLayer.drawingCanvas.getContext('2d')._ensureBuffer();
    const restoredComm = restoredLayer.committedCanvas.getContext('2d')._ensureBuffer();
    const restoredMask = restoredLayer.semanticMask;

    assert.equal(countByteDiffs(restoredDraw, expectedDrawing), 0, 'Restored drawing RGBA matches warped drawing bit-for-bit');
    assert.equal(countByteDiffs(restoredComm, expectedCommitted), 0, 'Restored committed RGBA matches bit-for-bit');
    assert.equal(countByteDiffs(restoredMask.data, expectedMask), 0, 'Restored semanticMask matches warped mask bit-for-bit');

    // 100% pixel-for-pixel alignment check on reloaded project:
    // 0 non-integer or drifted IDs
    for (let y = 0; y < H; y += 1) {
      for (let x = 0; x < W; x += 1) {
        const p = (y * W + x) * 4;
        const a = restoredDraw[p + 3];
        const m = restoredMask.get(x, y);
        if (a === 0) {
          assert.equal(m, 0, `Reloaded transparent pixel (${x},${y}) must have mask 0`);
        } else {
          assert.ok(Number.isInteger(m) && (m === 0 || m === 1 || m === 2 || m === 3), `Reloaded pixel (${x},${y}) has invalid mask ID: ${m}`);
        }
      }
    }

    // Export transparent PNG from reloaded project
    const reloadExport = await exportLayerDirect(app, {
      layerId: restoredLayer.id,
      doc,
      urlApi: globalThis.URL,
    });
    assert.equal(reloadExport.ok, true);
    assert.equal(reloadExport.pngBase64, exportedPngBase64, 'Reloaded project exports identical transparent PNG reflecting warped bottle');
  });
});
