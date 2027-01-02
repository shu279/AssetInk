/**
 * Executable Node.js (v24+) 1024x1024 Stress, Edge-Case, and Pixel-Integrity E2E Suite
 * for AssetInk's Modern Photoshop-Style Canvas Tools (Issues #71, #80, #89, #91).
 *
 * Uses a fast, bit-exact pixel-backed RGBA software 2D canvas + real RFC 2083 8-bit
 * straight-alpha RGBA PNG encoder/decoder (via `node:zlib`) so EVERY 1024x1024 Paint Bucket
 * flood fill, Rect Marquee / Freehand Lasso selection, single-tap / micro-jitter deselection,
 * Selection Delete, Cross-Arrow Move & Aspect-Ratio Transform (including off-canvas clipping
 * and Esc cancel), `.assetink.json` save/reload round-trip, and per-layer 8-bit RGBA PNG
 * export is verified across all 1,048,576 pixels (4,194,304 RGBA bytes + 1,048,576 Uint16
 * `semanticMask` cells) at exact byte level.
 *
 * Run with: node --test tests/web/test_canvas_tools_stress_e2e.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { TOOLS } from '../../web/src/canvas/engine.js';
import {
  DEFAULT_FILL_TOLERANCE,
  parseHexColor,
  computeFloodFillMask,
  applyFillToLayerData,
} from '../../web/src/canvas/fill.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import {
  TRANSFORM_HANDLES,
  computeScaledRect,
  computeMinTransformScale,
  getTransformHandlePositions,
} from '../../web/src/canvas/transform.js';
import { SELECTION_MODES } from '../../web/src/editor/lassoTool.js';
import { createAssetInkApp } from '../../web/src/app.js';
import {
  serializeProjectToJson,
  inspectPngBase64,
  assertProjectContainsNoSecretsOrTransient,
} from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { exportLayerDirect, compareLayerToExportedPng } from '../../web/src/storage/pngExport.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

const STRESS_W = 1024;
const STRESS_H = 1024;
const STRESS_PIXELS = STRESS_W * STRESS_H;

// =============================================================================
// Real RFC 2083 8-bit Straight-Alpha RGBA PNG Codec (fast row-copy for 1024x1024)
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
// Fast Bit-Exact Pixel-Backed Software 2D Canvas + Minimal DOM Harness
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
    this._arcs = [];
    this._strokeRectCalls = [];
    this._fillRectCalls = [];
  }

  _isDisplay() {
    return this.canvas && this.canvas.id === 'display-canvas';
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
  rect() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  createPattern() {
    return {};
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }

  strokeRect(x, y, w, h) {
    this._strokeRectCalls.push({
      x,
      y,
      w,
      h,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
    });
  }

  clearRect(x, y, w, h) {
    if (this._isDisplay()) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    if (x0 >= x1 || y0 >= y1) return;
    if (x0 === 0 && y0 === 0 && x1 === cw && y1 === ch) {
      if (this.canvas._isBlank && this.canvas._pixels && this.canvas._pixels.length === cw * ch * 4) {
        return;
      }
      const buf = this._ensureBuffer();
      buf.fill(0);
      this.canvas._isBlank = true;
      return;
    }
    if (this.canvas._isBlank) return;
    const buf = this._ensureBuffer();
    for (let py = y0; py < y1; py += 1) {
      const start = (py * cw + x0) * 4;
      const end = (py * cw + x1) * 4;
      buf.fill(0, start, end);
    }
  }

  fillRect(x, y, w, h) {
    this._fillRectCalls.push({ x, y, w, h, fillStyle: this.fillStyle });
    if (this._isDisplay()) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const op = this.globalCompositeOperation;
    if (this.canvas._isBlank && (op === 'source-in' || op === 'destination-in' || op === 'destination-out')) {
      return;
    }
    const buf = this._ensureBuffer();
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    if (x0 >= x1 || y0 >= y1) return;
    this.canvas._isBlank = false;

    if (op === 'source-over' && sa >= 0.9999) {
      const r = col.r;
      const g = col.g;
      const b = col.b;
      for (let py = y0; py < y1; py += 1) {
        let p = (py * cw + x0) * 4;
        const end = (py * cw + x1) * 4;
        while (p < end) {
          buf[p] = r;
          buf[p + 1] = g;
          buf[p + 2] = b;
          buf[p + 3] = 255;
          p += 4;
        }
      }
      return;
    }

    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, op);
      }
    }
  }

  beginPath() {
    this._path = [];
    this._arcs = [];
  }

  moveTo(x, y) {
    this._path.push({ cmd: 'M', x, y });
  }

  lineTo(x, y) {
    this._path.push({ cmd: 'L', x, y });
  }

  arc(cx, cy, r) {
    this._arcs.push({ cx, cy, r });
  }

  closePath() {}

  stroke() {
    if (this._isDisplay() || this._path.length < 2) return;
    this.canvas._isBlank = false;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.strokeStyle);
    const sa = col.a * this.globalAlpha;
    const op = this.globalCompositeOperation;
    const r = Math.max(0.5, Number(this.lineWidth || 1) / 2);
    const rSq = r * r;

    for (let i = 1; i < this._path.length; i += 1) {
      const a = this._path[i - 1];
      const b = this._path[i];
      if (b.cmd === 'M') continue;
      const vx = b.x - a.x;
      const vy = b.y - a.y;
      const lenSq = vx * vx + vy * vy;
      const x0 = Math.max(0, Math.floor(Math.min(a.x, b.x) - r - 1));
      const y0 = Math.max(0, Math.floor(Math.min(a.y, b.y) - r - 1));
      const x1 = Math.min(cw - 1, Math.ceil(Math.max(a.x, b.x) + r + 1));
      const y1 = Math.min(ch - 1, Math.ceil(Math.max(a.y, b.y) + r + 1));

      for (let py = y0; py <= y1; py += 1) {
        const cy = py + 0.5;
        const row = py * cw * 4;
        for (let px = x0; px <= x1; px += 1) {
          const cx = px + 0.5;
          let t = 0;
          if (lenSq > 1e-6) {
            t = ((cx - a.x) * vx + (cy - a.y) * vy) / lenSq;
            if (t < 0) t = 0;
            else if (t > 1) t = 1;
          }
          const dx = cx - (a.x + t * vx);
          const dy = cy - (a.y + t * vy);
          if (dx * dx + dy * dy <= rSq) {
            compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, op);
          }
        }
      }
    }
  }

  fill() {
    if (this._isDisplay()) return;
    this.canvas._isBlank = false;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const op = this.globalCompositeOperation;

    // Circular dabs (e.g. StrokeSession.drawDab)
    if (this._arcs.length > 0) {
      for (const circle of this._arcs) {
        const r = Math.max(0.5, circle.r);
        const rSq = r * r;
        const x0 = Math.max(0, Math.floor(circle.cx - r - 1));
        const y0 = Math.max(0, Math.floor(circle.cy - r - 1));
        const x1 = Math.min(cw - 1, Math.ceil(circle.cx + r + 1));
        const y1 = Math.min(ch - 1, Math.ceil(circle.cy + r + 1));
        for (let py = y0; py <= y1; py += 1) {
          const dy = py + 0.5 - circle.cy;
          const dySq = dy * dy;
          const row = py * cw * 4;
          for (let px = x0; px <= x1; px += 1) {
            const dx = px + 0.5 - circle.cx;
            if (dx * dx + dySq <= rSq) {
              compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, op);
            }
          }
        }
      }
    }

    // Polygon fill (tight bbox-clipped non-zero winding for fast 1024x1024 Lasso masks)
    if (this._path.length >= 3) {
      let minX = cw;
      let minY = ch;
      let maxX = -1;
      let maxY = -1;
      for (const pt of this._path) {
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
        const row = py * cw * 4;
        for (let px = x0; px <= x1; px += 1) {
          if (pointInPolygonNonZero(px + 0.5, py + 0.5, this._path)) {
            compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, op);
          }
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

  putImageData(imgData, dx = 0, dy = 0) {
    this.canvas._isBlank = false;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const ox = Math.floor(dx);
    const oy = Math.floor(dy);
    const sw = imgData.width;
    const sh = imgData.height;
    const src = imgData.data;
    if (ox === 0 && oy === 0 && sw === cw && sh === ch) {
      buf.set(src);
      return;
    }
    if (ox >= 0 && oy >= 0 && ox + sw <= cw && oy + sh <= ch) {
      const rowBytes = sw * 4;
      for (let row = 0; row < sh; row += 1) {
        const sp = row * rowBytes;
        const dp = ((oy + row) * cw + ox) * 4;
        buf.set(src.subarray(sp, sp + rowBytes), dp);
      }
      return;
    }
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

  drawImage(source, dx = 0, dy = 0, dw = undefined, dh = undefined) {
    if (this._isDisplay() || !source || !source._pixels) return;
    const op = this.globalCompositeOperation;
    const gAlpha = this.globalAlpha;
    if (source._isBlank && (op === 'source-over' || op === 'destination-out')) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = source.width;
    const sh = source.height;
    const src = source._pixels;

    if (dw === undefined || dh === undefined || (dw === sw && dh === sh)) {
      const ox = Math.floor(dx);
      const oy = Math.floor(dy);

      if (op === 'source-over' && gAlpha >= 0.9999 && ox === 0 && oy === 0 && sw === cw && sh === ch) {
        const len = buf.length;
        let wrote = false;
        for (let p = 0; p < len; p += 4) {
          const saByte = src[p + 3];
          if (saByte === 0) continue;
          wrote = true;
          if (saByte === 255 || buf[p + 3] === 0) {
            buf[p] = src[p];
            buf[p + 1] = src[p + 1];
            buf[p + 2] = src[p + 2];
            buf[p + 3] = saByte;
          } else {
            compositePixel(buf, p, src[p], src[p + 1], src[p + 2], saByte / 255, 'source-over');
          }
        }
        if (wrote) this.canvas._isBlank = false;
        return;
      }

      this.canvas._isBlank = false;

      const rowStart = Math.max(0, -oy);
      const rowEnd = Math.min(sh, ch - oy);
      const colStart = Math.max(0, -ox);
      const colEnd = Math.min(sw, cw - ox);
      for (let row = rowStart; row < rowEnd; row += 1) {
        const ty = oy + row;
        const sRow = row * sw;
        const dRow = ty * cw;
        for (let col = colStart; col < colEnd; col += 1) {
          const sp = (sRow + col) * 4;
          const saByte = src[sp + 3];
          if (saByte === 0 && (op === 'source-over' || op === 'destination-out')) continue;
          const sa = (saByte / 255) * gAlpha;
          compositePixel(buf, (dRow + ox + col) * 4, src[sp], src[sp + 1], src[sp + 2], sa, op);
        }
      }
      return;
    }

    // Also set _isBlank = false on scaled drawImage path
    this.canvas._isBlank = false;
    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dw));
    const y1 = Math.min(ch, Math.ceil(dy + dh));
    for (let ty = y0; ty < y1; ty += 1) {
      const v = (ty + 0.5 - dy) / dh;
      if (v < 0 || v >= 1) continue;
      const sy = Math.min(sh - 1, Math.max(0, Math.floor(v * sh)));
      for (let tx = x0; tx < x1; tx += 1) {
        const u = (tx + 0.5 - dx) / dw;
        if (u < 0 || u >= 1) continue;
        const sx = Math.min(sw - 1, Math.max(0, Math.floor(u * sw)));
        const sp = (sy * sw + sx) * 4;
        const saByte = src[sp + 3];
        if (saByte === 0 && (op === 'source-over' || op === 'destination-out')) continue;
        const sa = (saByte / 255) * gAlpha;
        compositePixel(buf, (ty * cw + tx) * 4, src[sp], src[sp + 1], src[sp + 2], sa, op);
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
    this._isBlank = true;
    this._capturedPointers = new Set();
    this._rect = { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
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
    const chain = [];
    let cur = this;
    while (cur) {
      chain.unshift(cur);
      cur = cur.parentNode;
    }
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
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    return `data:image/png;base64,${encodeRgbaToPngBase64(buf, this.width, this.height)}`;
  }
  toBlob(cb) {
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    const b64 = encodeRgbaToPngBase64(buf, this.width, this.height);
    const bytes = Buffer.from(b64, 'base64');
    cb(new Blob([bytes], { type: 'image/png' }));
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

const CACHED_INDEX_HTML = fs.readFileSync(INDEX_HTML_PATH, 'utf8');

async function withStressStudioApp(
  { width = 1280, height = 800, dpr = 2, canvasW = STRESS_W, canvasH = STRESS_H } = {},
  fn
) {
  const doc = buildMockDocumentFromHtml(CACHED_INDEX_HTML);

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
    Image: globalThis.Image,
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

// =============================================================================
// Full-Resolution 1024x1024 Pixel & SemanticMask Assertion Helpers
// =============================================================================

function getPixel(canvas, x, y) {
  const buf = canvas.getContext('2d')._ensureBuffer();
  const p = (y * canvas.width + x) * 4;
  return [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]];
}

function setPixel(canvas, x, y, r, g, b, a) {
  canvas._isBlank = false;
  const buf = canvas.getContext('2d')._ensureBuffer();
  const p = (y * canvas.width + x) * 4;
  buf[p] = r;
  buf[p + 1] = g;
  buf[p + 2] = b;
  buf[p + 3] = a;
}

function cloneCanvasPixels(canvas) {
  return new Uint8ClampedArray(canvas.getContext('2d')._ensureBuffer());
}

function countByteDiffs(a, b) {
  assert.equal(a.length, b.length, `Buffer length mismatch: ${a.length} vs ${b.length}`);
  let diffs = 0;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) diffs += 1;
  }
  return diffs;
}

function assertAllTransparentPixelsCanonical(rgba, label = 'canvas') {
  let dirtyTransparent = 0;
  let firstBad = -1;
  for (let p = 0; p < rgba.length; p += 4) {
    if (rgba[p + 3] === 0 && (rgba[p] !== 0 || rgba[p + 1] !== 0 || rgba[p + 2] !== 0)) {
      dirtyTransparent += 1;
      if (firstBad === -1) firstBad = p / 4;
    }
  }
  assert.equal(
    dirtyTransparent,
    0,
    `${label}: found ${dirtyTransparent} non-canonical transparent pixels (first at idx=${firstBad})`
  );
}

function assertValidSemanticMaskIds(semanticData, validSet, label = 'semanticMask') {
  let invalid = 0;
  let firstBadVal = -1;
  for (let i = 0; i < semanticData.length; i += 1) {
    const v = semanticData[i];
    if (!validSet.has(v)) {
      invalid += 1;
      if (firstBadVal === -1) firstBadVal = v;
    }
  }
  assert.equal(
    invalid,
    0,
    `${label}: found ${invalid} invalid/interpolated material IDs (first=${firstBadVal})`
  );
}

function paintRectWithMaterial(layer, x, y, w, h, hex, maskIndex, { committed = false, alpha = 255 } = {}) {
  const rgb = parseHexColor(hex);
  const canvas = committed ? layer.committedCanvas : layer.drawingCanvas;
  canvas._isBlank = false;
  const buf = canvas.getContext('2d')._ensureBuffer();
  const cw = canvas.width;
  const ch = canvas.height;
  const x0 = Math.max(0, x);
  const y0 = Math.max(0, y);
  const x1 = Math.min(cw, x + w);
  const y1 = Math.min(ch, y + h);
  for (let py = y0; py < y1; py += 1) {
    const rowOff = py * cw;
    for (let px = x0; px < x1; px += 1) {
      const idx = rowOff + px;
      const p = idx * 4;
      buf[p] = rgb.r;
      buf[p + 1] = rgb.g;
      buf[p + 2] = rgb.b;
      buf[p + 3] = alpha;
      if (maskIndex !== null && maskIndex !== undefined) {
        layer.semanticMask.data[idx] = maskIndex;
      }
    }
  }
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
// 1. 1024x1024 Paint Bucket (#71): Enclosed Shape, Maze Stack Stress, Whole
//    Transparent Background Fill, Canonical (0,0,0,0), semanticMask, Undo/Redo, <500ms
// =============================================================================

test('1. 1024x1024 Paint Bucket (#71): whole transparent fill, enclosed shape w/ island, serpentine maze stress, canonical (0,0,0,0), semanticMask, 1-step Undo/Redo, and <500ms timing', async () => {
  // 1a. Pure 1024x1024 Paint Bucket engine timing & stack stress (<500ms strict SLA):
  //     (i) whole transparent 1024x1024 background flood fill + applyFillToLayerData + semanticMask
  //     (ii) high-branching 1024x1024 serpentine comb maze forcing dynamic Int32Array stack growth
  const blankBuf = new Uint8ClampedArray(STRESS_PIXELS * 4);
  const blankDrawOut = new Uint8ClampedArray(STRESS_PIXELS * 4);
  const blankSem = new SemanticMaskBuffer(STRESS_W, STRESS_H);
  const tBlankMask0 = performance.now();
  const blankMaskRes = computeFloodFillMask({
    compositeData: blankBuf,
    width: STRESS_W,
    height: STRESS_H,
    seedX: 512,
    seedY: 512,
    tolerance: 32,
    contiguous: true,
  });
  const blankApplyRes = applyFillToLayerData({
    drawingData: blankDrawOut,
    mask: blankMaskRes.mask,
    fringe: blankMaskRes.fringe,
    bounds: blankMaskRes.bounds,
    width: STRESS_W,
    colorRgb: { r: 139, g: 90, b: 43 },
    opacity: 1.0,
    semanticMask: blankSem,
    maskIndex: 1,
  });
  const blankTotalMs = performance.now() - tBlankMask0;
  assert.equal(blankMaskRes.filledCount, STRESS_PIXELS);
  assert.deepEqual(blankMaskRes.bounds, { x: 0, y: 0, width: STRESS_W, height: STRESS_H });
  assert.equal(blankApplyRes.changed, true);
  assert.equal(blankSem.countPixels(1), STRESS_PIXELS);
  assert.ok(blankTotalMs < 500, `1024x1024 whole transparent fill + semanticMask took ${blankTotalMs.toFixed(1)}ms (expected < 500ms)`);

  const mazeData = new Uint8ClampedArray(STRESS_PIXELS * 4);
  let wallCount = 0;
  for (let x = 8; x < 1016; x += 8) {
    const gapAtBottom = ((x / 8) & 1) === 0;
    const yStart = gapAtBottom ? 0 : 12;
    const yEnd = gapAtBottom ? 1012 : 1024;
    for (let y = yStart; y < yEnd; y += 1) {
      const p = (y * STRESS_W + x) * 4;
      mazeData[p] = 220;
      mazeData[p + 1] = 38;
      mazeData[p + 2] = 38;
      mazeData[p + 3] = 255;
      wallCount += 1;
    }
  }
  const tMaze0 = performance.now();
  const mazeRes = computeFloodFillMask({
    compositeData: mazeData,
    width: STRESS_W,
    height: STRESS_H,
    seedX: 2,
    seedY: 2,
    tolerance: 32,
    contiguous: true,
  });
  const mazeMs = performance.now() - tMaze0;
  assert.equal(mazeRes.filledCount, STRESS_PIXELS - wallCount, 'Serpentine maze must fill every reachable corridor pixel');
  assert.ok(mazeMs < 500, `1024x1024 serpentine maze flood-fill took ${mazeMs.toFixed(1)}ms (expected < 500ms)`);

  // 1b. Full CanvasEngine 1024x1024 Paint Bucket workflows
  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, win }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    win.dispatchKeyDown({ key: 'g' });
    assert.equal(engine.tool, TOOLS.FILL);
    assert.equal(engine.fillTolerance, DEFAULT_FILL_TOLERANCE);

    // Whole transparent 1024x1024 background fill + timing check (<500ms)
    engine.selectMaterial('mat_wood');
    const woodRgb = parseHexColor(woodMat.color);
    const tWhole0 = performance.now();
    const wholeRes = engine.floodFillAt(512, 512);
    const wholeMs = performance.now() - tWhole0;

    assert.equal(wholeRes.ok, true);
    assert.equal(wholeRes.filledCount, STRESS_PIXELS);
    assert.deepEqual(wholeRes.bounds, { x: 0, y: 0, width: STRESS_W, height: STRESS_H });
    // Full CanvasEngine + software ImageData undo snapshots stays responsive even under heavy parallel CPU load
    assert.ok(wholeMs < 1500, `1024x1024 full engine whole fill + undo snapshots took ${wholeMs.toFixed(1)}ms (expected < 1500ms)`);

    const wholeDrawing = cloneCanvasPixels(layer.drawingCanvas);
    assert.deepEqual(getPixel(layer.drawingCanvas, 0, 0), [woodRgb.r, woodRgb.g, woodRgb.b, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 1023, 1023), [woodRgb.r, woodRgb.g, woodRgb.b, 255]);
    assert.equal(layer.semanticMask.countPixels(woodMat.maskIndex), STRESS_PIXELS);

    // Single-step Undo restores ALL 4,194,304 RGBA bytes to exact canonical (0,0,0,0) and semanticMask to 0!
    engine.undo();
    const afterUndoWhole = cloneCanvasPixels(layer.drawingCanvas);
    assert.equal(countByteDiffs(afterUndoWhole, new Uint8ClampedArray(STRESS_PIXELS * 4)), 0);
    assertAllTransparentPixelsCanonical(afterUndoWhole, 'whole-fill Undo');
    assert.equal(layer.semanticMask.hasAnyAssigned(), false);

    // Single-step Redo restores EVERY byte of RGBA and semanticMask!
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), wholeDrawing), 0);
    assert.equal(layer.semanticMask.countPixels(woodMat.maskIndex), STRESS_PIXELS);

    // Undo back to clean transparent canvas for enclosed shape + island test
    engine.undo();

    // Draw closed 4px opaque red rectangular ring on drawingCanvas: x=180..779, y=160..759 (600x600 outer)
    // Interior hollow: x=184..775, y=164..755 (592x592)
    // Place an opaque committed-AI island inside: x=420..539, y=400..519 (120x120) on committedCanvas!
    paintRectWithMaterial(layer, 180, 160, 600, 4, '#DC2626', woodMat.maskIndex);
    paintRectWithMaterial(layer, 180, 756, 600, 4, '#DC2626', woodMat.maskIndex);
    paintRectWithMaterial(layer, 180, 160, 4, 600, '#DC2626', woodMat.maskIndex);
    paintRectWithMaterial(layer, 776, 160, 4, 600, '#DC2626', woodMat.maskIndex);
    paintRectWithMaterial(layer, 420, 400, 120, 120, '#0F5474', woodMat.maskIndex, { committed: true });
    layerStore.incrementEditRevision(layer.id);

    const beforeEncDraw = cloneCanvasPixels(layer.drawingCanvas);
    const beforeEncComm = cloneCanvasPixels(layer.committedCanvas);
    const beforeEncMask = layer.semanticMask.cloneData();

    // Flood-fill enclosed interior around committed AI island with mat_metal
    engine.selectMaterial('mat_metal');
    const metalRgb = parseHexColor(metalMat.color);
    const tEnc0 = performance.now();
    const encRes = engine.floodFillAt(220, 220);
    const encMs = performance.now() - tEnc0;

    const expectedInterior = 592 * 592 - 120 * 120;
    assert.equal(encRes.ok, true);
    assert.equal(encRes.filledCount, expectedInterior);
    assert.deepEqual(encRes.bounds, { x: 184, y: 164, width: 592, height: 592 });
    assert.ok(encMs < 1500, `1024x1024 enclosed engine flood-fill took ${encMs.toFixed(1)}ms (expected < 1500ms)`);

    const encDraw = cloneCanvasPixels(layer.drawingCanvas);
    const encMask = layer.semanticMask.cloneData();

    // Check interior filled, island untouched on drawingCanvas & committedCanvas, outline untouched, exterior canonical (0,0,0,0)
    assert.deepEqual(getPixel(layer.drawingCanvas, 220, 220), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 775, 755), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.equal(layer.semanticMask.get(220, 220), metalMat.maskIndex);
    assert.equal(layer.semanticMask.countPixels(metalMat.maskIndex), expectedInterior);

    // Island interior untouched (0 on drawingCanvas, original AI color on committedCanvas, still mat_wood)
    assert.deepEqual(getPixel(layer.drawingCanvas, 480, 460), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.committedCanvas, 480, 460), [15, 84, 116, 255]);
    assert.equal(layer.semanticMask.get(480, 460), woodMat.maskIndex);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), beforeEncComm), 0);

    // Exterior & outline strictly untouched; every transparent pixel canonical (0,0,0,0)
    assert.deepEqual(getPixel(layer.drawingCanvas, 180, 160), [220, 38, 38, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 50, 50), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(50, 50), 0);
    assertAllTransparentPixelsCanonical(encDraw, 'enclosed-fill drawingCanvas');

    // Single-step Undo/Redo restores exact 1024x1024 RGBA + semanticMask parity
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), beforeEncDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, beforeEncMask), 0);

    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), encDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, encMask), 0);

    // Refilling an already-filled identical pixel with same color & same material is a clean no-op (no bogus Undo)
    const undoBeforeSame = engine.history.undoCount;
    const sameRes = engine.floodFillAt(220, 220);
    assert.equal(sameRes.ok, false);
    assert.equal(sameRes.reason, 'no_change');
    assert.equal(engine.history.undoCount, undoBeforeSame);

    // Out-of-bounds seed coordinates return clean out_of_bounds without modifying canvas or Undo
    const oobNeg = engine.floodFillAt(-5, 100);
    assert.equal(oobNeg.ok, false);
    assert.equal(oobNeg.reason, 'out_of_bounds');
    const oobHigh = engine.floodFillAt(1024, 512);
    assert.equal(oobHigh.ok, false);
    assert.equal(oobHigh.reason, 'out_of_bounds');
    assert.equal(engine.history.undoCount, undoBeforeSame);
  });
});

// =============================================================================
// 2. 1024x1024 Paint Bucket (#71): Selection-Clipped (Lasso & Rect Marquee),
//    Tolerance 0 vs 32 (AA Fringe + Near-Color), Contiguous vs Non-Contiguous
// =============================================================================

test('2. 1024x1024 Paint Bucket (#71): selection-clipped fills (Lasso & Rect Marquee), tolerance 0 vs 32, contiguous vs non-contiguous, and 1-step Undo/Redo parity', async () => {
  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // --- 2a. Rect Marquee selection-clipped fill: outside click no-op + contiguous vs non-contiguous ---
    win.dispatchKeyDown({ key: 'm' });
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 120, 140));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 680, 620));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 680, 620));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 120, y: 140, width: 560, height: 480 });

    // Place a 4px opaque vertical barrier inside the rect at x=398..401 splitting left (278x480) & right (278x480)
    paintRectWithMaterial(layer, 398, 140, 4, 480, '#DC2626', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);
    const beforeRectDraw = cloneCanvasPixels(layer.drawingCanvas);
    const beforeRectMask = layer.semanticMask.cloneData();

    // Switch to Paint Bucket (G) -> Rect Marquee MUST stay alive
    win.dispatchKeyDown({ key: 'g' });
    assert.equal(lassoTool.hasSelection(), true);
    engine.selectMaterial('mat_metal');
    const metalRgb = parseHexColor(metalMat.color);

    // Click outside selection -> strict no-op
    const undoBeforeOut = engine.history.undoCount;
    const outRes = engine.floodFillAt(20, 20);
    assert.equal(outRes.ok, false);
    assert.equal(outRes.reason, 'outside_selection');
    assert.equal(engine.history.undoCount, undoBeforeOut);

    // Contiguous=true inside left chamber -> stops at barrier & stays strictly inside rect
    engine.setFillContiguous(true);
    const tRect0 = performance.now();
    const resLeft = engine.floodFillAt(200, 300);
    const rectMs = performance.now() - tRect0;
    assert.equal(resLeft.ok, true);
    assert.equal(resLeft.filledCount, 278 * 480);
    assert.ok(rectMs < 1500, `1024x1024 Rect-clipped engine fill took ${rectMs.toFixed(1)}ms (expected < 1500ms)`);
    assert.deepEqual(getPixel(layer.drawingCanvas, 200, 300), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 399, 300), [220, 38, 38, 255], 'Barrier untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 520, 300), [0, 0, 0, 0], 'Right chamber untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 119, 300), [0, 0, 0, 0], 'Outside rect untouched');
    assert.equal(layer.semanticMask.countPixels(metalMat.maskIndex), 278 * 480);
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'Rect contiguous fill');

    // Undo -> Contiguous=false inside active Rect Marquee fills ENTIRE selection across barrier!
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), beforeRectDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, beforeRectMask), 0);

    engine.setFillContiguous(false);
    const resNonContigRect = engine.floodFillAt(200, 300);
    assert.equal(resNonContigRect.ok, true);
    assert.equal(resNonContigRect.filledCount, 560 * 480);
    assert.deepEqual(getPixel(layer.drawingCanvas, 200, 300), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 399, 300), [metalRgb.r, metalRgb.g, metalRgb.b, 255], 'Barrier covered across selection');
    assert.deepEqual(getPixel(layer.drawingCanvas, 520, 300), [metalRgb.r, metalRgb.g, metalRgb.b, 255], 'Right chamber filled');
    assert.deepEqual(getPixel(layer.drawingCanvas, 119, 300), [0, 0, 0, 0], 'Outside rect strictly untouched');
    assert.equal(layer.semanticMask.countPixels(metalMat.maskIndex), 560 * 480);
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'Rect non-contiguous fill');

    // --- 2b. Freehand Lasso selection-clipped fill on 1024x1024 (diamond polygon) ---
    engine.clearActiveLayer();
    engine.setFillContiguous(true);
    lassoTool.setPolygon([
      { x: 512, y: 212 },
      { x: 812, y: 512 },
      { x: 512, y: 812 },
      { x: 212, y: 512 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);
    const lassoMaskData = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());

    engine.selectMaterial('mat_wood');
    const woodRgb = parseHexColor(woodMat.color);
    const tLasso0 = performance.now();
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 512, 512));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 512, 512));
    const lassoMs = performance.now() - tLasso0;
    assert.ok(lassoMs < 1500, `1024x1024 Lasso-clipped engine fill took ${lassoMs.toFixed(1)}ms (expected < 1500ms)`);

    const lassoDraw = cloneCanvasPixels(layer.drawingCanvas);
    const lassoSem = layer.semanticMask.cloneData();
    let insideFilled = 0;
    let outsideErrors = 0;
    for (let i = 0; i < STRESS_PIXELS; i += 1) {
      const p = i * 4;
      const inMask = lassoMaskData[p + 3] >= 128;
      if (inMask) {
        if (
          lassoDraw[p] !== woodRgb.r ||
          lassoDraw[p + 1] !== woodRgb.g ||
          lassoDraw[p + 2] !== woodRgb.b ||
          lassoDraw[p + 3] !== 255 ||
          lassoSem[i] !== woodMat.maskIndex
        ) {
          outsideErrors += 1;
        }
        insideFilled += 1;
      } else if (
        lassoDraw[p] !== 0 ||
        lassoDraw[p + 1] !== 0 ||
        lassoDraw[p + 2] !== 0 ||
        lassoDraw[p + 3] !== 0 ||
        lassoSem[i] !== 0
      ) {
        outsideErrors += 1;
      }
    }
    assert.ok(insideFilled > 170000, `Expected >170,000 filled pixels inside 600x600 diamond lasso, got ${insideFilled}`);
    assert.equal(outsideErrors, 0, 'Every pixel inside lasso must match fill + mask and every outside pixel must be canonical (0,0,0,0)');

    // 1-step Undo/Redo restores Lasso fill byte-for-byte
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), new Uint8ClampedArray(STRESS_PIXELS * 4)), 0);
    assert.equal(layer.semanticMask.hasAnyAssigned(), false);
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), lassoDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, lassoSem), 0);

    // --- 2c. No-selection Contiguous vs Non-Contiguous across separated shapes on 1024x1024 ---
    lassoTool.clearSelection();
    engine.clearActiveLayer();
    paintRectWithMaterial(layer, 100, 300, 160, 160, '#DC2626', woodMat.maskIndex);
    paintRectWithMaterial(layer, 700, 300, 160, 160, '#DC2626', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    engine.selectMaterial('mat_metal');
    engine.setFillContiguous(true);
    const contigShapeRes = engine.floodFillAt(150, 350);
    assert.equal(contigShapeRes.ok, true);
    assert.equal(contigShapeRes.filledCount, 160 * 160);
    assert.deepEqual(getPixel(layer.drawingCanvas, 150, 350), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.equal(layer.semanticMask.get(150, 350), metalMat.maskIndex);
    assert.deepEqual(getPixel(layer.drawingCanvas, 750, 350), [220, 38, 38, 255], 'Separated right square untouched');
    assert.equal(layer.semanticMask.get(750, 350), woodMat.maskIndex);
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'contiguous recolor');

    engine.undo();
    engine.setFillContiguous(false);
    const tGlobal0 = performance.now();
    const nonContigShapeRes = engine.floodFillAt(150, 350);
    const globalMs = performance.now() - tGlobal0;
    assert.equal(nonContigShapeRes.ok, true);
    assert.equal(nonContigShapeRes.filledCount, 2 * 160 * 160);
    assert.ok(globalMs < 1500, `1024x1024 global non-contiguous engine fill took ${globalMs.toFixed(1)}ms (expected < 1500ms)`);
    assert.deepEqual(getPixel(layer.drawingCanvas, 150, 350), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 750, 350), [metalRgb.r, metalRgb.g, metalRgb.b, 255]);
    assert.equal(layer.semanticMask.countPixels(metalMat.maskIndex), 2 * 160 * 160);
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'non-contiguous recolor');

    // --- 2d. Tolerance 0 vs 32 on 1024x1024 (AA stroke boundary + adjacent near-color blocks) ---
    engine.clearActiveLayer();
    engine.setFillContiguous(true);

    // AA stroke enclosure: box [200..499, 200..499]
    // d=0: outer AA (A=96), d=1..2: solid stroke (A=255), d=3: inner medium AA (A=110), d=4: inner faint AA (A=20), interior A=0
    for (let y = 200; y <= 499; y += 1) {
      for (let x = 200; x <= 499; x += 1) {
        const d = Math.min(x - 200, 499 - x, y - 200, 499 - y);
        if (d === 0) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 96);
        else if (d === 1 || d === 2) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 255);
        else if (d === 3) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 110);
        else if (d === 4) setPixel(layer.drawingCanvas, x, y, 220, 38, 38, 20);
      }
    }

    // Adjacent near-color opaque blocks at y=650..777:
    // Seed [200..327] = (100,120,140), Near [328..455] = (125,120,140) (delta=25 <= 32), Far [456..583] = (155,120,140) (delta=55 > 32)
    paintRectWithMaterial(layer, 200, 650, 128, 128, '#64788C', woodMat.maskIndex);
    paintRectWithMaterial(layer, 328, 650, 128, 128, '#7D788C', woodMat.maskIndex);
    paintRectWithMaterial(layer, 456, 650, 128, 128, '#9B788C', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    const beforeTolDraw = cloneCanvasPixels(layer.drawingCanvas);
    const beforeTolMask = layer.semanticMask.cloneData();

    // Tolerance 32: seals AA fringe to A=255 AND bridges delta=25 near-color block while stopping at delta=55!
    engine.setFillTolerance(32);
    engine.setBrushColor('#2B6CB0');
    const resAa32 = engine.floodFillAt(350, 350);
    assert.equal(resAa32.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 350, 350), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 204, 350), [43, 108, 176, 255], 'Tol 32 fills faint inner AA (A=20)');
    const sealedMedAa = getPixel(layer.drawingCanvas, 203, 350);
    assert.equal(sealedMedAa[3], 255, 'Tol 32 seals medium inner AA (A=110) to A=255 (zero halo gap)');
    assert.deepEqual(getPixel(layer.drawingCanvas, 201, 350), [220, 38, 38, 255], 'Solid stroke body untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 200, 350), [220, 38, 38, 96], 'Outer AA untouched');
    assert.deepEqual(getPixel(layer.drawingCanvas, 150, 350), [0, 0, 0, 0], 'Exterior canonical (0,0,0,0)');

    const resNear32 = engine.floodFillAt(250, 700);
    assert.equal(resNear32.ok, true);
    assert.equal(resNear32.filledCount, 256 * 128);
    assert.deepEqual(getPixel(layer.drawingCanvas, 250, 700), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 380, 700), [43, 108, 176, 255], 'Tol 32 bridges delta=25 neighbor');
    assert.deepEqual(getPixel(layer.drawingCanvas, 500, 700), [155, 120, 140, 255], 'Tol 32 stops before delta=55 neighbor');

    // Undo both fills -> byte-exact restoration of all original AA alpha values & blocks
    engine.undo();
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), beforeTolDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, beforeTolMask), 0);

    // Tolerance 0: strict exact match ONLY (no AA expansion, no fringe seal, no delta=25 bridging)
    engine.setFillTolerance(0);
    const resAa0 = engine.floodFillAt(350, 350);
    assert.equal(resAa0.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 350, 350), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 204, 350), [220, 38, 38, 20], 'Tol 0 stops strictly before A=20');
    assert.deepEqual(getPixel(layer.drawingCanvas, 203, 350), [220, 38, 38, 110], 'Tol 0 leaves A=110 untouched');

    const resNear0 = engine.floodFillAt(250, 700);
    assert.equal(resNear0.ok, true);
    assert.equal(resNear0.filledCount, 128 * 128);
    assert.deepEqual(getPixel(layer.drawingCanvas, 250, 700), [43, 108, 176, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 380, 700), [125, 120, 140, 255], 'Tol 0 stops strictly before delta=25 neighbor');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'tol 0 fill');

    // --- 2e. Anti-aliased committedCanvas (AI) boundary fringe seal + semi-transparent fill ---
    engine.clearActiveLayer();
    // Build a 160x160 enclosed AI shape directly on committedCanvas with inner medium AA fringe (A=110)
    for (let y = 100; y <= 259; y += 1) {
      for (let x = 100; x <= 259; x += 1) {
        const d = Math.min(x - 100, 259 - x, y - 100, 259 - y);
        if (d === 0 || d === 1) setPixel(layer.committedCanvas, x, y, 15, 84, 116, 255);
        else if (d === 2) setPixel(layer.committedCanvas, x, y, 15, 84, 116, 110);
      }
    }
    const commAiBefore = cloneCanvasPixels(layer.committedCanvas);
    engine.setFillTolerance(32);
    engine.selectMaterial('mat_metal');
    engine.setBrushColor('#65BBE9');
    engine.setBrushOpacity(1.0);
    const commFringeRes = engine.floodFillAt(180, 180);
    assert.equal(commFringeRes.ok, true);
    assert.equal(getPixel(layer.drawingCanvas, 102, 180)[3], 255, 'Committed AI inner AA fringe sealed opaque on drawingCanvas');
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), commAiBefore), 0, 'committedCanvas untouched by fill');

    // Undo and verify semi-transparent fill (opacity=0.5) inside committed AI ring
    engine.undo();
    engine.setFillTolerance(0);
    engine.setBrushOpacity(0.5);
    const semiRes = engine.floodFillAt(180, 180);
    assert.equal(semiRes.ok, true);
    assert.deepEqual(getPixel(layer.drawingCanvas, 180, 180), [101, 187, 233, 128]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 102, 180), [0, 0, 0, 0], 'Tol 0 leaves committed AA fringe untouched');
    assert.equal(layer.semanticMask.get(180, 180), metalMat.maskIndex);
    engine.undo();
    assert.deepEqual(getPixel(layer.drawingCanvas, 180, 180), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(180, 180), 0);
  });
});

// =============================================================================
// 3. 1024x1024 Rect Marquee (#71): Shift Square Constraint (4 Quadrants + Dynamic
//    Toggle), Out-of-Bounds Clamping, Single-Tap & Micro-Jitter Tap Deselection
// =============================================================================

test('3. 1024x1024 Rect Marquee (#71): Shift square constraint, out-of-bounds drag clamping, and single-tap / micro-jitter tap deselection (0px diff, Undo untouched)', async () => {
  await withStressStudioApp({ dpr: 2, canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Zoom & pan at DPR=2 to verify screen-space tap & coordinate invariance
    engine.setZoom(1.75);
    engine.panBy(-85, 42);

    // Activate Rect Marquee (M)
    win.dispatchKeyDown({ key: 'm' });
    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.getMode(), SELECTION_MODES.RECT);

    // --- 3a. Shift square constraint in all 4 drag quadrants ---
    // SE: (200, 200) -> (460, 310) => side = 260 -> (200, 200, 260, 260)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 200, 200, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 460, 310, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 460, 310, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 200, y: 200, width: 260, height: 260 });

    // NW: (600, 600) -> (450, 520) => side = 150 -> (450, 450, 150, 150)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 600, 600, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 450, 520, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 450, 520, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 450, y: 450, width: 150, height: 150 });

    // NE: (300, 500) -> (420, 300) => side = 200 -> (300, 300, 200, 200)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 300, 500, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 420, 300, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 420, 300, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 300, y: 300, width: 200, height: 200 });

    // SW: (500, 300) -> (380, 480) => side = 180 -> (320, 300, 180, 180)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 500, 300, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 380, 480, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 380, 480, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 320, y: 300, width: 180, height: 180 });

    // Dynamic mid-drag Shift keydown toggle (without Shift on pointerdown, pressing Shift before release)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 100, 100, { shiftKey: false }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 340, 220, { shiftKey: false }));
    win.dispatchKeyDown({ key: 'Shift' });
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 340, 220, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 100, y: 100, width: 240, height: 240 });
    win.dispatchKeyUp({ key: 'Shift' });

    // --- 3b. Out-of-bounds drag clamping across all 4 canvas edges & fully OOB ---
    // Top-left OOB: (-160, -120) -> (240, 300) => clamped to (0, 0, 240, 300)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, -160, -120));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 240, 300));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 240, 300));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 0, y: 0, width: 240, height: 300 });
    assert.equal(lassoTool.getState().maskPixelCount, 240 * 300);

    // Bottom-right OOB: (820, 860) -> (1280, 1400) => clamped to (820, 860, 204, 164)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 820, 860));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 1280, 1400));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 1280, 1400));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 820, y: 860, width: 204, height: 164 });
    assert.equal(lassoTool.getState().maskPixelCount, 204 * 164);

    // Shift-square OOB: (800, 780) -> (1300, 900) => square (800,780,500,500) clamped to (800,780,224,244)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 800, 780, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 1300, 900, { shiftKey: true }));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 1300, 900, { shiftKey: true }));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 800, y: 780, width: 224, height: 244 });

    // Completely outside canvas: (-300, -300) -> (-40, -20) => empty selection, zero crash
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, -300, -300));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, -40, -20));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, -40, -20));
    assert.equal(lassoTool.hasSelection(), false);
    assert.equal(lassoTool.getRegionMaskCanvas(), null);

    // --- 3c. Single-tap & micro-jitter tap deselection (0px diff in drawing/committed/semanticMask, Undo untouched) ---
    paintRectWithMaterial(layer, 100, 100, 400, 400, '#8B5A2B', woodMat.maskIndex);
    paintRectWithMaterial(layer, 450, 450, 350, 350, '#0F5474', metalMat.maskIndex, { committed: true });
    layerStore.incrementEditRevision(layer.id);

    const drawBaseline = cloneCanvasPixels(layer.drawingCanvas);
    const commBaseline = cloneCanvasPixels(layer.committedCanvas);
    const semBaseline = layer.semanticMask.cloneData();
    const revBaseline = layer.editRevision;
    const undoBaseline = engine.history.undoCount;
    const redoBaseline = engine.history.redoCount;

    const assertZeroMutation = (label) => {
      assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), drawBaseline), 0, `${label}: drawingCanvas 0px diff`);
      assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), commBaseline), 0, `${label}: committedCanvas 0px diff`);
      assert.equal(countByteDiffs(layer.semanticMask.data, semBaseline), 0, `${label}: semanticMask 0 diff`);
      assert.equal(layer.editRevision, revBaseline, `${label}: editRevision untouched`);
      assert.equal(engine.history.undoCount, undoBaseline, `${label}: undoCount untouched`);
      assert.equal(engine.history.redoCount, redoBaseline, `${label}: redoCount untouched`);
    };

    // Rect Marquee exact single click deselect
    lassoTool.setRect({ x: 200, y: 200, width: 300, height: 300 });
    assert.equal(lassoTool.hasSelection(), true);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 350, 350));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 350, 350));
    assert.equal(lassoTool.hasSelection(), false);
    assert.equal(lassoTool.getState().isTracing, false);
    assertZeroMutation('Rect exact single click');

    // Rect Marquee fractional-boundary micro-jitter tap (500.4,500.4 -> 500.6,500.6) MUST deselect, NOT create 1x1 rect!
    lassoTool.setRect({ x: 200, y: 200, width: 300, height: 300 });
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 500.4, 500.4));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 500.6, 500.6));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 500.6, 500.6));
    assert.equal(lassoTool.hasSelection(), false);
    assertZeroMutation('Rect fractional jitter click');

    // Freehand Lasso (L) Apple Pencil micro-jitter tap (< 3 CSS px) deselects cleanly
    win.dispatchKeyDown({ key: 'l' });
    assert.equal(lassoTool.getMode(), SELECTION_MODES.LASSO);
    lassoTool.setPolygon([
      { x: 250, y: 250 },
      { x: 650, y: 250 },
      { x: 650, y: 650 },
      { x: 250, y: 650 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);

    const penDown = makePointer('pointerdown', engine, 400, 400, { pointerType: 'pen', pointerId: 12 });
    displayCanvas.dispatchEvent(penDown);
    displayCanvas.dispatchEvent({ ...penDown, type: 'pointermove', clientX: penDown.clientX + 1.1, clientY: penDown.clientY + 0.9 });
    displayCanvas.dispatchEvent({ ...penDown, type: 'pointermove', clientX: penDown.clientX - 0.6, clientY: penDown.clientY + 1.4 });
    displayCanvas.dispatchEvent({
      ...penDown,
      type: 'pointerup',
      buttons: 0,
      pressure: 0,
      clientX: penDown.clientX + 0.8,
      clientY: penDown.clientY + 0.7,
    });
    assert.equal(lassoTool.hasSelection(), false, 'Micro-jitter pen tap must deselect Lasso');
    assert.equal(lassoTool.getState().isTracing, false);
    assertZeroMutation('Lasso Apple Pencil micro-jitter tap');

    // Single tap when no selection exists is a clean no-op
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 120, 120));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 120, 120));
    assert.equal(lassoTool.hasSelection(), false);
    assert.equal(lassoTool.getState().isTracing, false);
    assertZeroMutation('Tap with no active selection');

    // Cmd+D, Ctrl+D, and Esc deselect with 0px diff and untouched Undo
    lassoTool.setRect({ x: 100, y: 100, width: 200, height: 200 });
    assert.equal(win.dispatchKeyDown({ key: 'd', metaKey: true }).defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false);
    lassoTool.setRect({ x: 100, y: 100, width: 200, height: 200 });
    assert.equal(win.dispatchKeyDown({ key: 'd', ctrlKey: true }).defaultPrevented, true);
    assert.equal(lassoTool.hasSelection(), false);
    lassoTool.setRect({ x: 100, y: 100, width: 200, height: 200 });
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(lassoTool.hasSelection(), false);
    assertZeroMutation('Cmd+D / Ctrl+D / Esc deselect');
  });
});

// =============================================================================
// 4. 1024x1024 Selection Delete (#71, #80): #btn-lasso-clear Absent,
//    Eraser & Delete/Backspace Delete ONLY Inside Selection,
//    Canonical (0,0,0,0), semanticMask=0, Exact 1-Step Undo/Redo
// =============================================================================

test('4. 1024x1024 Selection Delete (#71, #80): #btn-lasso-clear strictly absent, Eraser deletes ONLY inside selection with canonical (0,0,0,0), semanticMask=0, 0px outside, and byte-exact 1-step Undo/Redo', async () => {
  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, doc, win }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;

    // Strict DOM contract from PR #130 (#71) & #80
    assert.equal(doc.getElementById('btn-lasso-clear'), null, '#btn-lasso-clear must be strictly absent');
    assert.equal(doc.querySelectorAll('#btn-lasso-clear').length, 0);
    const eraser = doc.getElementById('tool-eraser');
    assert.equal(doc.getElementById('btn-lasso-delete'), null);
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');

    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Layer 1 (active): populate BOTH committedCanvas (including semi-transparent pixels!) AND drawingCanvas + semanticMask
    const layer1 = layerStore.getActiveLayer();
    paintRectWithMaterial(layer1, 100, 100, 824, 824, '#0F5474', woodMat.maskIndex, { committed: true, alpha: 180 });
    paintRectWithMaterial(layer1, 200, 200, 624, 624, '#DC2626', metalMat.maskIndex, { committed: false, alpha: 255 });
    layerStore.incrementEditRevision(layer1.id);

    // Layer 2 (untouched isolation check)
    const layer2 = layerStore.getLayers()[1];
    engine.renameLayer(layer2.id, 'Untouched Layer');
    engine.setActiveLayer(layer2.id);
    paintRectWithMaterial(layer2, 250, 250, 400, 400, '#2B6CB0', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer2.id);
    const layer2DrawBefore = cloneCanvasPixels(layer2.drawingCanvas);
    const layer2MaskBefore = layer2.semanticMask.cloneData();

    // Switch back to Layer 1
    engine.setActiveLayer(layer1.id);
    const origDraw = cloneCanvasPixels(layer1.drawingCanvas);
    const origComm = cloneCanvasPixels(layer1.committedCanvas);
    const origMask = layer1.semanticMask.cloneData();

    // --- 4a. Rect Marquee + Eraser button click ---
    lassoTool.setRect({ x: 300, y: 260, width: 320, height: 280 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');
    const undoBefore = engine.history.undoCount;

    eraser.click();
    assert.equal(engine.history.undoCount, undoBefore + 1);
    assert.equal(lassoTool.hasSelection(), true, 'Selection remains alive after deleting pixels');

    const afterRectDraw = cloneCanvasPixels(layer1.drawingCanvas);
    const afterRectComm = cloneCanvasPixels(layer1.committedCanvas);
    const afterRectMask = layer1.semanticMask.cloneData();

    let insideDeleted = 0;
    let outsideDiffs = 0;
    for (let y = 0; y < STRESS_H; y += 1) {
      const inY = y >= 260 && y < 540;
      const rowOff = y * STRESS_W;
      for (let x = 0; x < STRESS_W; x += 1) {
        const idx = rowOff + x;
        const p = idx * 4;
        const inside = inY && x >= 300 && x < 620;
        if (inside) {
          if (
            afterRectDraw[p] !== 0 || afterRectDraw[p + 1] !== 0 || afterRectDraw[p + 2] !== 0 || afterRectDraw[p + 3] !== 0 ||
            afterRectComm[p] !== 0 || afterRectComm[p + 1] !== 0 || afterRectComm[p + 2] !== 0 || afterRectComm[p + 3] !== 0 ||
            afterRectMask[idx] !== 0
          ) {
            outsideDiffs += 1;
          }
          insideDeleted += 1;
        } else {
          if (
            afterRectDraw[p] !== origDraw[p] || afterRectDraw[p + 1] !== origDraw[p + 1] ||
            afterRectDraw[p + 2] !== origDraw[p + 2] || afterRectDraw[p + 3] !== origDraw[p + 3] ||
            afterRectComm[p] !== origComm[p] || afterRectComm[p + 1] !== origComm[p + 1] ||
            afterRectComm[p + 2] !== origComm[p + 2] || afterRectComm[p + 3] !== origComm[p + 3] ||
            afterRectMask[idx] !== origMask[idx]
          ) {
            outsideDiffs += 1;
          }
        }
      }
    }
    assert.equal(insideDeleted, 320 * 280);
    assert.equal(outsideDiffs, 0, 'Every inside pixel must be canonical (0,0,0,0) + mask=0, and 0 bytes may change outside selection');
    assert.equal(countByteDiffs(cloneCanvasPixels(layer2.drawingCanvas), layer2DrawBefore), 0, 'Other layer strictly isolated');
    assert.equal(countByteDiffs(layer2.semanticMask.data, layer2MaskBefore), 0);

    // 1-step Undo restores EVERY SINGLE BYTE of drawingCanvas, committedCanvas, and semanticMask!
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.drawingCanvas), origDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.committedCanvas), origComm), 0);
    assert.equal(countByteDiffs(layer1.semanticMask.data, origMask), 0);

    // 1-step Redo re-deletes EVERY SINGLE BYTE identically!
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.drawingCanvas), afterRectDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.committedCanvas), afterRectComm), 0);
    assert.equal(countByteDiffs(layer1.semanticMask.data, afterRectMask), 0);

    // Deleting an already-transparent selection is a strict no-op (no bogus Undo entry!)
    const undoBeforeNoop = engine.history.undoCount;
    const noopDel = engine.deleteSelectionPixels();
    assert.equal(noopDel.ok, false);
    assert.equal(noopDel.reason, 'no_change');
    assert.equal(engine.history.undoCount, undoBeforeNoop);

    // --- 4b. Irregular Freehand Lasso polygon + Backspace shortcut ---
    engine.undo();
    lassoTool.setPolygon([
      { x: 512, y: 260 },
      { x: 740, y: 512 },
      { x: 512, y: 764 },
      { x: 284, y: 512 },
    ]);
    const maskData = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());

    // Text-input safety: Delete/Backspace while input focused must NOT delete pixels
    const sizeInput = doc.getElementById('input-size-num');
    doc.activeElement = sizeInput;
    const evBlocked = win.dispatchKeyDown({ key: 'Delete' });
    assert.equal(evBlocked.defaultPrevented, false);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.drawingCanvas), origDraw), 0);
    doc.activeElement = null;

    // Real Backspace deletes strictly inside irregular Lasso polygon
    const evBs = win.dispatchKeyDown({ key: 'Backspace' });
    assert.equal(evBs.defaultPrevented, true);

    const afterLassoDraw = cloneCanvasPixels(layer1.drawingCanvas);
    const afterLassoComm = cloneCanvasPixels(layer1.committedCanvas);
    const afterLassoMask = layer1.semanticMask.cloneData();
    let lassoErrors = 0;
    for (let i = 0; i < STRESS_PIXELS; i += 1) {
      const p = i * 4;
      const inMask = maskData[p + 3] >= 128;
      if (inMask) {
        if (
          afterLassoDraw[p] !== 0 || afterLassoDraw[p + 1] !== 0 || afterLassoDraw[p + 2] !== 0 || afterLassoDraw[p + 3] !== 0 ||
          afterLassoComm[p] !== 0 || afterLassoComm[p + 1] !== 0 || afterLassoComm[p + 2] !== 0 || afterLassoComm[p + 3] !== 0 ||
          afterLassoMask[i] !== 0
        ) {
          lassoErrors += 1;
        }
      } else if (
        afterLassoDraw[p] !== origDraw[p] || afterLassoDraw[p + 1] !== origDraw[p + 1] ||
        afterLassoDraw[p + 2] !== origDraw[p + 2] || afterLassoDraw[p + 3] !== origDraw[p + 3] ||
        afterLassoComm[p] !== origComm[p] || afterLassoComm[p + 1] !== origComm[p + 1] ||
        afterLassoComm[p + 2] !== origComm[p + 2] || afterLassoComm[p + 3] !== origComm[p + 3] ||
        afterLassoMask[i] !== origMask[i]
      ) {
        lassoErrors += 1;
      }
    }
    assert.equal(lassoErrors, 0, 'Lasso Delete must leave canonical (0,0,0,0) + mask=0 inside and 0 byte diff outside');

    // 1-step Undo/Redo byte parity on Lasso delete
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.drawingCanvas), origDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer1.committedCanvas), origComm), 0);
    assert.equal(countByteDiffs(layer1.semanticMask.data, origMask), 0);

    // Alt+Backspace fills rather than deletes (zero shortcut collision)
    engine.setBrushColor('#16A34A');
    const evAltFill = win.dispatchKeyDown({ key: 'Backspace', altKey: true });
    assert.equal(evAltFill.defaultPrevented, true);
    assert.deepEqual(getPixel(layer1.drawingCanvas, 512, 512), [22, 163, 74, 255]);

    // Clearing the selection restores the ordinary eraser
    lassoTool.clearSelection();
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Eraser');
  });
});

// =============================================================================
// 5. 1024x1024 Cross-Arrow Move & Transform (#89): Whole-Layer Move + Scale &
//    Selection-Scoped Move + Scale w/ Lockstep semanticMask & 1-Step Undo/Redo
// =============================================================================

test('5. 1024x1024 Cross-Arrow Move & Transform (#89): whole-layer move+scale and selection-scoped move+scale with lockstep semanticMask, layer isolation, empty-selection guard, and 1-step Undo/Redo', async () => {
  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');
    const validIds = new Set([0, woodMat.maskIndex, metalMat.maskIndex]);

    // Layer 1 (lower background): strictly isolated throughout Layer 2 transforms
    const bgLayer = layerStore.getActiveLayer();
    paintRectWithMaterial(bgLayer, 40, 820, 940, 140, '#2B6CB0', woodMat.maskIndex);
    layerStore.incrementEditRevision(bgLayer.id);
    const bgDrawBefore = cloneCanvasPixels(bgLayer.drawingCanvas);
    const bgMaskBefore = bgLayer.semanticMask.cloneData();

    // Layer 2 (upper foreground): multi-object group spanning committedCanvas + drawingCanvas
    // Left AI block: (100..259, 120..279) 160x160 wood; Right drawing block: (340..419, 160..279) 80x120 metal
    // Combined group bbox: x=100..419 (w=320), y=120..279 (h=160), exact aspect = 2.0
    const fgLayer = layerStore.getLayers()[1];
    engine.renameLayer(fgLayer.id, 'Foreground Props');
    engine.setActiveLayer(fgLayer.id);
    paintRectWithMaterial(fgLayer, 100, 120, 160, 160, '#0F5474', woodMat.maskIndex, { committed: true });
    paintRectWithMaterial(fgLayer, 340, 160, 80, 120, '#EAB308', metalMat.maskIndex, { committed: false });
    layerStore.incrementEditRevision(fgLayer.id);

    const origFgDraw = cloneCanvasPixels(fgLayer.drawingCanvas);
    const origFgComm = cloneCanvasPixels(fgLayer.committedCanvas);
    const origFgMask = fgLayer.semanticMask.cloneData();

    // Activate Cross-Arrow Move Tool (V)
    const btnMove = doc.getElementById('tool-move');
    assert.ok(btnMove, '#tool-move button exists');
    btnMove.click();
    assert.equal(engine.tool, TOOLS.MOVE);
    assert.deepEqual(engine.getTransformTargetBounds(), { x: 100, y: 120, width: 320, height: 160 });

    // --- 5a. Whole-layer integer move (+140, +100) via pointer drag ---
    const vpBefore = { ...engine.viewport };
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 200, 200));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 340, 300));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 340, 300));
    assert.equal(engine.viewport.panX, vpBefore.panX, 'Move drag must never pan viewport');
    assert.equal(engine.viewport.panY, vpBefore.panY);
    win.dispatchKeyDown({ key: 'Enter' });

    // Source cleared to canonical (0,0,0,0) + semanticMask=0; destination lossless 1:1
    assert.deepEqual(getPixel(fgLayer.committedCanvas, 150, 160), [0, 0, 0, 0]);
    assert.equal(fgLayer.semanticMask.get(150, 160), 0);
    assert.deepEqual(getPixel(fgLayer.committedCanvas, 240, 220), [15, 84, 116, 255]);
    assert.equal(fgLayer.semanticMask.get(240, 220), woodMat.maskIndex);
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 480, 260), [234, 179, 8, 255]);
    assert.equal(fgLayer.semanticMask.get(480, 260), metalMat.maskIndex);
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 430, 260), [0, 0, 0, 0], '80px gap between objects preserved');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(fgLayer.drawingCanvas), 'whole-layer move drawing');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(fgLayer.committedCanvas), 'whole-layer move committed');
    assertValidSemanticMaskIds(fgLayer.semanticMask.data, validIds, 'whole-layer move');

    // 1-step Undo/Redo parity for whole-layer move
    const movedDraw = cloneCanvasPixels(fgLayer.drawingCanvas);
    const movedComm = cloneCanvasPixels(fgLayer.committedCanvas);
    const movedMask = fgLayer.semanticMask.cloneData();
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), origFgDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.committedCanvas), origFgComm), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, origFgMask), 0);
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), movedDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.committedCanvas), movedComm), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, movedMask), 0);

    // --- 5b. Whole-layer aspect-ratio scale (SE corner handle downscale 0.5x, then upscale 1.5x) ---
    const boundsMoved = engine.getTransformTargetBounds();
    assert.deepEqual(boundsMoved, { x: 240, y: 220, width: 320, height: 160 });
    const seCorner = getTransformHandlePositions(boundsMoved)[TRANSFORM_HANDLES.SE];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, seCorner.x, seCorner.y));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 240 + 160, 220 + 80));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 240 + 160, 220 + 80));
    const liveScaled = engine.getTransformState().currentBounds;
    assert.ok(Math.abs(liveScaled.width / liveScaled.height - 2.0) < 1e-6, 'Aspect ratio preserved on downscale');
    win.dispatchKeyDown({ key: 'Enter' });

    assert.deepEqual(engine.getTransformTargetBounds(), { x: 240, y: 220, width: 160, height: 80 });
    assert.deepEqual(getPixel(fgLayer.committedCanvas, 260, 250), [15, 84, 116, 255]);
    assert.equal(fgLayer.semanticMask.get(260, 250), woodMat.maskIndex);
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 370, 270), [234, 179, 8, 255]);
    assert.equal(fgLayer.semanticMask.get(370, 270), metalMat.maskIndex);
    assertValidSemanticMaskIds(fgLayer.semanticMask.data, validIds, 'whole-layer 0.5x downscale');

    // Upscale 1.5x via NW corner handle (anchored at SE (400, 300) -> 240x120 at (160, 180))
    const preUpDraw = cloneCanvasPixels(fgLayer.drawingCanvas);
    const preUpComm = cloneCanvasPixels(fgLayer.committedCanvas);
    const preUpMask = fgLayer.semanticMask.cloneData();
    const nwCorner = getTransformHandlePositions({ x: 240, y: 220, width: 160, height: 80 })[TRANSFORM_HANDLES.NW];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, nwCorner.x, nwCorner.y));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 160, 180));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 160, 180));
    win.dispatchKeyDown({ key: 'Enter' });

    assert.deepEqual(engine.getTransformTargetBounds(), { x: 160, y: 180, width: 240, height: 120 });
    assertValidSemanticMaskIds(fgLayer.semanticMask.data, validIds, 'whole-layer 1.5x upscale');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(fgLayer.drawingCanvas), 'whole-layer upscale drawing');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(fgLayer.committedCanvas), 'whole-layer upscale committed');

    // 1-step Undo restores pre-upscale exact RGBA + semanticMask
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), preUpDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.committedCanvas), preUpComm), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, preUpMask), 0);

    // --- 5c. Selection-scoped move + scale (irregular Freehand Lasso cutting across object) ---
    // Paint a large destination target block at (500..659, 460..619) to verify transparent bbox preservation
    paintRectWithMaterial(fgLayer, 500, 460, 160, 160, '#16A34A', metalMat.maskIndex);
    paintRectWithMaterial(fgLayer, 120, 460, 180, 180, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(fgLayer.id);

    // Diamond lasso strictly cutting inside left wood block: center (210, 550), radius 70
    lassoTool.setPolygon([
      { x: 210, y: 480 },
      { x: 280, y: 550 },
      { x: 210, y: 620 },
      { x: 140, y: 550 },
    ]);
    const origSelBounds = { ...lassoTool.getState().maskBounds };
    const origSelMaskData = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());
    const preSelDraw = cloneCanvasPixels(fgLayer.drawingCanvas);
    const preSelMask = fgLayer.semanticMask.cloneData();

    // Move diamond right by (+360, 0) so its bbox [500..639, 480..619] lands directly on the green metal block!
    const selRes = engine.applyLayerTransform({ deltaX: 360, deltaY: 0, scale: 1 });
    assert.equal(selRes.ok, true);
    assert.equal(selRes.changed, true);

    // Outer corners of cut left wood block stay intact
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 145, 485), [139, 90, 43, 255]);
    assert.equal(fgLayer.semanticMask.get(145, 485), woodMat.maskIndex);
    // Cut interior cleared to canonical (0,0,0,0) + semanticMask=0
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 210, 550), [0, 0, 0, 0]);
    assert.equal(fgLayer.semanticMask.get(210, 550), 0);
    // Diamond center composited over green block at (570, 550)
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 570, 550), [139, 90, 43, 255]);
    assert.equal(fgLayer.semanticMask.get(570, 550), woodMat.maskIndex);
    // Transparent bbox corner (505, 485) MUST NOT erase underlying green block or its metal semanticMask!
    assert.deepEqual(getPixel(fgLayer.drawingCanvas, 505, 485), [22, 163, 74, 255]);
    assert.equal(fgLayer.semanticMask.get(505, 485), metalMat.maskIndex);
    // Selection contour moved in lockstep
    assert.equal(lassoTool.getState().maskBounds.x, origSelBounds.x + 360);
    assert.equal(lassoTool.getState().maskBounds.y, origSelBounds.y);

    // 1-step Undo restores exact pixels, semanticMask, AND original Lasso selection mask!
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), preSelDraw), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, preSelMask), 0);
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds);
    assert.equal(countByteDiffs(cloneCanvasPixels(lassoTool.getRegionMaskCanvas()), origSelMaskData), 0);

    // Selection-scoped scale (1.25x) with lockstep semanticMask & selection mask
    const scaleSelRes = engine.applyLayerTransform({ deltaX: 40, deltaY: -20, scale: 1.25 });
    assert.equal(scaleSelRes.ok, true);
    assertValidSemanticMaskIds(fgLayer.semanticMask.data, validIds, 'selection-scoped 1.25x scale');
    assert.ok(lassoTool.getState().maskBounds.width > origSelBounds.width, 'Selection mask scaled up in lockstep');
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), preSelDraw), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, preSelMask), 0);

    // --- 5d. Lifted committed AI block landing OVER untouched hand-drawn block appears ON TOP ---
    lassoTool.setRect({ x: 240, y: 220, width: 80, height: 80 }); // left committed AI wood block
    const preOverlapDraw = cloneCanvasPixels(fgLayer.drawingCanvas);
    const preOverlapComm = cloneCanvasPixels(fgLayer.committedCanvas);
    const preOverlapMask = fgLayer.semanticMask.cloneData();
    const overlapRes = engine.applyLayerTransform({ deltaX: 280, deltaY: 260, scale: 1 }); // lands on (520..599, 480..559) green drawing block!
    assert.equal(overlapRes.ok, true);
    const compositeOverlap = layerStore.getLayerCompositeCanvas(fgLayer.id);
    assert.deepEqual(
      getPixel(compositeOverlap, 550, 510),
      [15, 84, 116, 255],
      'Moved committed AI block must appear ON TOP of untouched hand-drawn destination pixels'
    );
    assert.equal(fgLayer.semanticMask.get(550, 510), woodMat.maskIndex);
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), preOverlapDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.committedCanvas), preOverlapComm), 0);
    assert.equal(countByteDiffs(fgLayer.semanticMask.data, preOverlapMask), 0);

    // --- 5e. Empty selection guard: NEVER falls back to moving whole layer ---
    lassoTool.setRect({ x: 8, y: 8, width: 64, height: 64 });
    assert.equal(engine.getTransformTargetBounds(), null);
    const emptyBegin = engine.beginTransform();
    assert.equal(emptyBegin.ok, false);
    assert.equal(emptyBegin.reason, 'empty_selection');
    assert.equal(countByteDiffs(cloneCanvasPixels(fgLayer.drawingCanvas), preSelDraw), 0);

    // Lower background layer strictly untouched across all tests
    assert.equal(countByteDiffs(cloneCanvasPixels(bgLayer.drawingCanvas), bgDrawBefore), 0);
    assert.equal(countByteDiffs(bgLayer.semanticMask.data, bgMaskBefore), 0);
  });
});

// =============================================================================
// 6. 1024x1024 Move & Transform (#89): Partially & Fully Off-Canvas Clipping,
//    No NaN/OOB Crashes, Esc Cancel (0px diff), 1-Step Undo/Redo Clip Recovery
// =============================================================================

test('6. 1024x1024 Move & Transform (#89): partially/fully off-canvas clipping (all 4 edges + scale OOB + NaN guards), Esc cancel leaving 0px diff, and 1-step Undo/Redo restoring clipped bytes', async () => {
  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');
    const validIds = new Set([0, woodMat.maskIndex, metalMat.maskIndex]);

    // Place two corner blocks on 1024x1024:
    // Top-left (drawing): (10..189, 10..189) 180x180 wood
    // Bottom-right (committed): (840..1019, 840..1019) 180x180 metal
    paintRectWithMaterial(layer, 10, 10, 180, 180, '#8B5A2B', woodMat.maskIndex, { committed: false });
    paintRectWithMaterial(layer, 840, 840, 180, 180, '#0F5474', metalMat.maskIndex, { committed: true });
    layerStore.incrementEditRevision(layer.id);

    const baseDraw = cloneCanvasPixels(layer.drawingCanvas);
    const baseComm = cloneCanvasPixels(layer.committedCanvas);
    const baseMask = layer.semanticMask.cloneData();

    win.dispatchKeyDown({ key: 'v' });

    // --- 6a. Esc cancel MID-DRAG & POST-DRAG & Cancel button -> strictly 0px diff ---
    lassoTool.setRect({ x: 840, y: 840, width: 180, height: 180 });
    const origSelBounds = { ...lassoTool.getState().maskBounds };
    const revBefore = layer.editRevision;
    const undoBefore = engine.history.undoCount;

    // Mid-drag Esc (before pointerup)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 920, 920));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 600, 600));
    assert.equal(engine.getTransformState().isDragging, true);
    const evEscMid = win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(evEscMid.defaultPrevented, true);
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(lassoTool.hasSelection(), true, 'Esc cancelling transform must NOT clear selection');
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), baseDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);
    assert.equal(layer.editRevision, revBefore);
    assert.equal(engine.history.undoCount, undoBefore);
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 600, 600)); // trailing up harmless

    // Post-drag uncommitted Esc
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 920, 920));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 980, 990));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 980, 990));
    assert.equal(engine.getTransformState().isDirty, true);
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(engine.hasActiveTransform(), false);
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), baseDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);
    assert.equal(engine.history.undoCount, undoBefore);

    // Cancel button (#btn-transform-cancel)
    engine.updateTransform({ deltaX: -120, deltaY: -80, scale: 1.4 });
    doc.getElementById('btn-transform-cancel').click();
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);
    assert.equal(engine.history.undoCount, undoBefore);

    // --- 6b. Partially off-canvas clipping: right + bottom edge (+100, +110) ---
    const rbRes = engine.applyLayerTransform({ deltaX: 100, deltaY: 110, scale: 1 });
    assert.equal(rbRes.ok, true);
    // Visible moved committed block is clipped to [940..1023, 950..1023] (84x74)
    assert.deepEqual(getPixel(layer.committedCanvas, 860, 860), [0, 0, 0, 0], 'Old region cleared');
    assert.equal(layer.semanticMask.get(860, 860), 0);
    assert.deepEqual(getPixel(layer.committedCanvas, 960, 970), [15, 84, 116, 255], 'In-bounds moved pixels exact');
    assert.equal(layer.semanticMask.get(960, 970), metalMat.maskIndex);
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 940, y: 950, width: 84, height: 74 });
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.committedCanvas), 'right-bottom clip');

    const rbClippedComm = cloneCanvasPixels(layer.committedCanvas);
    const rbClippedMask = layer.semanticMask.cloneData();

    // 1-step Undo restores EVERY SINGLE BYTE of the clipped-away right/bottom pixels + unclipped selection!
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds);

    // 1-step Redo re-applies exact clipped state!
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), rbClippedComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, rbClippedMask), 0);
    engine.undo();

    // --- 6c. Partially off-canvas clipping: left + top edge (-110, -90) + upscale 1.8x OOB ---
    lassoTool.setRect({ x: 10, y: 10, width: 180, height: 180 });
    const ltRes = engine.applyLayerTransform({ deltaX: -110, deltaY: -90, scale: 1.8 });
    assert.equal(ltRes.ok, true);
    assertValidSemanticMaskIds(layer.semanticMask.data, validIds, 'left-top scaled OOB clip');
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(layer.drawingCanvas), 'left-top scaled OOB clip');
    assert.deepEqual(getPixel(layer.drawingCanvas, 0, 0), [139, 90, 43, 255], 'Clipped top-left corner contains wood');
    assert.equal(layer.semanticMask.get(0, 0), woodMat.maskIndex);

    // 1-step Undo restores every clipped top-left pixel + semanticMask byte-for-byte!
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), baseDraw), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);

    // --- 6d. Fully off-canvas move (+1300, +1300) BOTH whole-layer AND selection-scoped: zero OOB crash, Undo restores 100% ---
    lassoTool.setRect({ x: 840, y: 840, width: 180, height: 180 });
    const fullOffSelRes = engine.applyLayerTransform({ deltaX: 1300, deltaY: 0, scale: 1 });
    assert.equal(fullOffSelRes.ok, true);
    assert.equal(lassoTool.hasSelection(), false, 'Selection moved completely off-canvas clears cleanly');
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), new Uint8ClampedArray(STRESS_PIXELS * 4)), 0);
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);
    assert.equal(lassoTool.hasSelection(), true, 'Undo restores off-canvas clipped selection');
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 840, y: 840, width: 180, height: 180 });

    lassoTool.clearSelection();
    const fullOffRes = engine.applyLayerTransform({ deltaX: 1300, deltaY: 1300, scale: 1 });
    assert.equal(fullOffRes.ok, true);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), new Uint8ClampedArray(STRESS_PIXELS * 4)), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), new Uint8ClampedArray(STRESS_PIXELS * 4)), 0);
    assert.equal(layer.semanticMask.hasAnyAssigned(), false);

    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), baseDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);

    // --- 6e. Zoomed/panned (4x, DPR=2) off-viewport pixel preservation + auto-commit on tool switch ---
    engine.setZoom(4.0);
    engine.panBy(-260, -220);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 100, 100));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 140, 130));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 140, 130));
    assert.equal(engine.hasActiveTransform(), true);
    // Switch tool to Brush (B) -> auto-commits transform in ONE Undo entry while preserving off-viewport bottom-right block!
    const undoBeforeAutoCommit = engine.history.undoCount;
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(engine.history.undoCount, undoBeforeAutoCommit + 1);
    assert.deepEqual(getPixel(layer.drawingCanvas, 50, 40), [139, 90, 43, 255], 'Top-left moved (+40,+30) under 4x zoom');
    assert.deepEqual(getPixel(layer.committedCanvas, 900, 900), [15, 84, 116, 255], 'Off-viewport bottom-right moved (+40,+30) intact');
    engine.undo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), baseDraw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.committedCanvas), baseComm), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, baseMask), 0);

    // --- 6f. Corner handle collapse past opposite anchor + NaN pointer guard ---
    const src = { x: 200, y: 300, width: 400, height: 200 };
    const minScale = computeMinTransformScale(src);
    for (const handle of [
      TRANSFORM_HANDLES.NW,
      TRANSFORM_HANDLES.NE,
      TRANSFORM_HANDLES.SE,
      TRANSFORM_HANDLES.SW,
    ]) {
      const collapsed = computeScaledRect(src, src, handle, { x: 400, y: 400 });
      assert.ok(Number.isFinite(collapsed.x) && Number.isFinite(collapsed.y));
      assert.ok(collapsed.width >= src.width * minScale - 1e-6 && collapsed.width >= 1);
      assert.ok(collapsed.height >= src.height * minScale - 1e-6 && collapsed.height >= 1);
      assert.ok(Math.abs(collapsed.width / collapsed.height - 2.0) < 1e-6);

      const nanSafe = computeScaledRect(src, src, handle, { x: Number.NaN, y: Number.POSITIVE_INFINITY });
      assert.equal(nanSafe.width, src.width);
      assert.equal(nanSafe.height, src.height);
    }
  });
});

// =============================================================================
// 7. 1024x1024 Chained Full E2E Workflow (#71, #80, #89, #91):
//    Draw -> Rect Marquee -> Bucket Fill -> Move/Transform -> Selection Delete
//    -> .assetink.json Serialize/Reload -> Per-Layer 8-bit RGBA PNG Export (0px diff)
// =============================================================================

test('7. 1024x1024 Chained E2E Workflow (#71, #80, #89, #91): draw -> Rect Marquee -> Bucket Fill -> Move/Transform -> Selection Delete -> .assetink.json serialize/reload -> per-layer 8-bit RGBA PNG export (0px diff)', async () => {
  let savedProjectJson = null;
  let expectedL1Draw = null;
  let expectedL1Comm = null;
  let expectedL1Mask = null;
  let expectedL2Draw = null;
  let expectedL2Comm = null;
  let expectedL2Mask = null;
  let expectedSelBounds = null;
  let expectedSelMask = null;

  await withStressStudioApp({ canvasW: STRESS_W, canvasH: STRESS_H }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');
    const validIds = new Set([0, woodMat.maskIndex, metalMat.maskIndex]);

    // Verify Issue #91 / #251 right-sidebar tabs and the combined Object controls
    const dockButtons = doc.querySelectorAll('.studio-dock-btn');
    assert.equal(dockButtons.length, 5, 'Expected five right-dock tabs including unified Export');
    const sidebar = doc.getElementById('inspector-sidebar');
    assert.ok(sidebar, '#inspector-sidebar exists (#91)');
    assert.equal(sidebar.dataset.studioTab, 'essentials', 'Default right-sidebar tab is Paint & Palette (essentials)');
    const sidebarChildrenIds = sidebar.children.map((c) => c.id);
    assert.ok(sidebarChildrenIds.includes('palette-panel-slot'));
    assert.ok(!sidebarChildrenIds.includes('brush-panel'));
    const paletteEditor = doc.getElementById('object-palette-panel').querySelector('.material-editor');
    const brushPanel = paletteEditor.querySelector('#brush-panel');
    assert.ok(brushPanel.querySelector('#size-tool-options'));
    assert.equal(brushPanel.querySelector('#size-tool-options').classList.contains('is-hidden'), false);
    assert.ok(brushPanel.querySelector('#fill-tool-options'));
    assert.equal(brushPanel.querySelector('#fill-tool-options').classList.contains('is-hidden'), true);
    assert.ok(brushPanel.querySelector('#input-fill-tolerance'));
    assert.ok(brushPanel.querySelector('#input-fill-contiguous'));
    assert.equal(doc.getElementById('btn-lasso-clear'), null, '#btn-lasso-clear strictly absent');
    const eraser = doc.getElementById('tool-eraser');
    assert.equal(doc.getElementById('btn-lasso-delete'), null);

    // Layer 1 (Background): commit a confirmed AI object on committedCanvas + hand-drawn accent
    const l1 = layerStore.getActiveLayer();
    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = STRESS_W;
    aiCanvas.height = STRESS_H;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(80, 760, 864, 180);
    const commitRes = engine.commitLayerGeneration(l1.id, aiCanvas);
    assert.equal(commitRes.ok, true);
    for (let y = 760; y < 940; y += 1) {
      const rowOff = y * STRESS_W;
      for (let x = 80; x < 944; x += 1) l1.semanticMask.data[rowOff + x] = woodMat.maskIndex;
    }

    // Layer 2 (Props): execute full chained Photoshop tool workflow!
    const l2 = layerStore.getLayers()[1];
    engine.renameLayer(l2.id, 'Chained Props');
    engine.setActiveLayer(l2.id);
    assert.equal(layerStore.activeLayerId, l2.id);

    // Step 1: DRAW (real Brush pointer drag on 1024x1024 with mat_wood)
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    engine.selectMaterial('mat_wood');
    engine.setBrushSize(24);
    engine.setBrushOpacity(1.0);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 160, 260));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 340, 260));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 340, 420));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 340, 420));

    const woodRgb = parseHexColor(woodMat.color);
    assert.deepEqual(getPixel(l2.drawingCanvas, 250, 260), [woodRgb.r, woodRgb.g, woodRgb.b, 255], 'Real brush stroke painted');
    assert.equal(l2.semanticMask.get(250, 260), woodMat.maskIndex, 'Real brush stroke tagged semanticMask');

    // Step 2: RECT MARQUEE (M) drag (200, 200) -> (520, 440) (320x240)
    win.dispatchKeyDown({ key: 'm' });
    assert.equal(lassoTool.isActive(), true);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 200, 200));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 520, 440));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 520, 440));
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 200, y: 200, width: 320, height: 240 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');

    // Verify switching Issue #91 right-dock tabs mid-workflow preserves active Rect Marquee selection & tool state
    for (const tabBtn of dockButtons) {
      tabBtn.click();
    }
    doc.getElementById('dock-tab-essentials').click(); // return to Paint & Palette tab
    assert.equal(sidebar.dataset.studioTab, 'essentials');
    assert.equal(lassoTool.hasSelection(), true, 'Switching #91 right-sidebar tabs must preserve active selection');
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 200, y: 200, width: 320, height: 240 });

    // Step 3: BUCKET FILL (G) inside Rect Marquee with mat_metal (non-contiguous fills entire rect cleanly)
    win.dispatchKeyDown({ key: 'g' });
    assert.equal(engine.tool, TOOLS.FILL);
    assert.equal(lassoTool.hasSelection(), true);
    engine.selectMaterial('mat_metal');
    const savedMetalSwatchesBefore = paletteStore.getMaterial('mat_metal').paletteColors.slice();
    engine.updateMaterial('mat_metal', { color: '#3B82F6' }); // per-object color update (#59 / PR #133)
    assert.deepEqual(
      paletteStore.getMaterial('mat_metal').paletteColors,
      savedMetalSwatchesBefore,
      'Per-object paint/fill color update must not overwrite saved swatches (PR #133)'
    );
    const fillRgb = parseHexColor('#3B82F6');
    engine.setFillContiguous(false);

    const tFill0 = performance.now();
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 400, 320));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 400, 320));
    const fillMs = performance.now() - tFill0;
    assert.ok(fillMs < 1500, `Chained 1024x1024 Bucket Fill took ${fillMs.toFixed(1)}ms (expected < 1500ms)`);
    assert.deepEqual(getPixel(l2.drawingCanvas, 400, 320), [fillRgb.r, fillRgb.g, fillRgb.b, 255]);
    assert.equal(l2.semanticMask.get(400, 320), metalMat.maskIndex);
    // Brush stroke outside rect marquee at (170, 260) stays untouched wood!
    assert.deepEqual(getPixel(l2.drawingCanvas, 170, 260), [woodRgb.r, woodRgb.g, woodRgb.b, 255]);
    assert.equal(l2.semanticMask.get(170, 260), woodMat.maskIndex);

    // Step 4: MOVE / TRANSFORM (V) selection-scoped move (+180, +140) + aspect-ratio scale 1.25x (400x300)
    win.dispatchKeyDown({ key: 'v' });
    assert.equal(engine.tool, TOOLS.MOVE);
    assert.equal(lassoTool.hasSelection(), true);
    const moveBox = engine.getTransformTargetBounds();
    assert.deepEqual(moveBox, { x: 200, y: 200, width: 320, height: 240 });

    // Drag move by (+180, +140) -> (380, 340, 320, 240), then drag SE corner to 1.25x -> (380, 340, 400, 300)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 360, 320));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 540, 460));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 540, 460));

    const midBox = engine.getTransformState().currentBounds;
    const se = getTransformHandlePositions(midBox)[TRANSFORM_HANDLES.SE];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, se.x, se.y));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 380 + 400, 340 + 300));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 380 + 400, 340 + 300));
    win.dispatchKeyDown({ key: 'Enter' });

    assert.deepEqual(getPixel(l2.drawingCanvas, 250, 260), [0, 0, 0, 0], 'Old rect area cleared');
    assert.equal(l2.semanticMask.get(250, 260), 0);
    assert.deepEqual(getPixel(l2.drawingCanvas, 580, 490), [fillRgb.r, fillRgb.g, fillRgb.b, 255], 'Moved+scaled rect present');
    assert.equal(l2.semanticMask.get(580, 490), metalMat.maskIndex);
    assert.deepEqual(getPixel(l2.drawingCanvas, 170, 260), [woodRgb.r, woodRgb.g, woodRgb.b, 255], 'Unselected brush stroke intact');
    assertValidSemanticMaskIds(l2.semanticMask.data, validIds, 'chained Move/Transform');

    // Step 5: SELECTION DELETE (#80) on a sub-selection (460, 440, 120, 100) inside the transformed shape
    lassoTool.setRect({ x: 460, y: 440, width: 120, height: 100 });
    assert.equal(eraser.getAttribute('data-tooltip-title'), 'Erase Selection');
    eraser.click();

    // Verify canonical (0,0,0,0) + mask=0 inside deleted cutout and untouched transformed shape around it
    assert.deepEqual(getPixel(l2.drawingCanvas, 520, 490), [0, 0, 0, 0]);
    assert.equal(l2.semanticMask.get(520, 490), 0);
    assert.deepEqual(getPixel(l2.drawingCanvas, 420, 490), [fillRgb.r, fillRgb.g, fillRgb.b, 255]);
    assert.equal(l2.semanticMask.get(420, 490), metalMat.maskIndex);
    assertAllTransparentPixelsCanonical(cloneCanvasPixels(l2.drawingCanvas), 'chained post-delete L2');

    // Quick 1-step Undo + Redo round-trip check
    const postDelDraw = cloneCanvasPixels(l2.drawingCanvas);
    const postDelMask = l2.semanticMask.cloneData();
    engine.undo();
    assert.deepEqual(getPixel(l2.drawingCanvas, 520, 490), [fillRgb.r, fillRgb.g, fillRgb.b, 255]);
    assert.equal(l2.semanticMask.get(520, 490), metalMat.maskIndex);
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(l2.drawingCanvas), postDelDraw), 0);
    assert.equal(countByteDiffs(l2.semanticMask.data, postDelMask), 0);

    // Step 6: .assetink.json SERIALIZE
    savedProjectJson = serializeProjectToJson(app);
    const parsedObj = JSON.parse(savedProjectJson);
    assert.equal(parsedObj.format, 'assetink-project');
    assert.deepEqual(parsedObj.canvas, { width: STRESS_W, height: STRESS_H });
    assert.equal(parsedObj.layers.length, 10);
    assertProjectContainsNoSecretsOrTransient(parsedObj);

    expectedL1Draw = cloneCanvasPixels(l1.drawingCanvas);
    expectedL1Comm = cloneCanvasPixels(l1.committedCanvas);
    expectedL1Mask = l1.semanticMask.cloneData();
    expectedL2Draw = cloneCanvasPixels(l2.drawingCanvas);
    expectedL2Comm = cloneCanvasPixels(l2.committedCanvas);
    expectedL2Mask = l2.semanticMask.cloneData();
    expectedSelBounds = { ...lassoTool.getState().maskBounds };
    expectedSelMask = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());
  });

  // Step 7: RELOAD .assetink.json into a brand-new app & PER-LAYER 8-bit RGBA PNG EXPORT (0px diff!)
  await withStressStudioApp({ canvasW: 512, canvasH: 512 }, async ({ app, doc }) => {
    const loadRes = await loadProjectIntoApp(app, savedProjectJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true, `Reload failed: ${loadRes.message || ''}`);
    assert.equal(app.layerStore.width, STRESS_W);
    assert.equal(app.layerStore.height, STRESS_H);

    const l1 = app.layerStore.getLayer('layer_01');
    const l2 = app.layerStore.getLayer('layer_02');
    assert.ok(l1 && l2, 'Both layers restored after reload');

    // Exact 0-byte diff across ALL 1,048,576 pixels & semanticMask cells for both layers + active selection!
    assert.equal(countByteDiffs(cloneCanvasPixels(l1.drawingCanvas), expectedL1Draw), 0, 'Reload L1 drawing 0px diff');
    assert.equal(countByteDiffs(cloneCanvasPixels(l1.committedCanvas), expectedL1Comm), 0, 'Reload L1 committed 0px diff');
    assert.equal(countByteDiffs(l1.semanticMask.data, expectedL1Mask), 0, 'Reload L1 semanticMask 0 diff');
    assert.equal(countByteDiffs(cloneCanvasPixels(l2.drawingCanvas), expectedL2Draw), 0, 'Reload L2 drawing 0px diff');
    assert.equal(countByteDiffs(cloneCanvasPixels(l2.committedCanvas), expectedL2Comm), 0, 'Reload L2 committed 0px diff');
    assert.equal(countByteDiffs(l2.semanticMask.data, expectedL2Mask), 0, 'Reload L2 semanticMask 0 diff');
    assert.deepEqual(app.lassoTool.getState().maskBounds, expectedSelBounds, 'Reload selection bounds exact');
    assert.equal(countByteDiffs(cloneCanvasPixels(app.lassoTool.getRegionMaskCanvas()), expectedSelMask), 0, 'Reload selection mask exact');

    // Activate Move tool while selection overlay is also active to prove overlays NEVER bleed into exported PNGs!
    app.engine.setTool(TOOLS.MOVE);
    app.engine.render();

    const createCanvas = (w, h) => {
      const c = doc.createElement('canvas');
      c.width = w;
      c.height = h;
      return c;
    };

    for (const targetLayer of [l1, l2]) {
      const exported = await exportLayerDirect(app, {
        layerId: targetLayer.id,
        downloadImpl: () => ({ downloaded: true }),
      });
      assert.equal(exported.ok, true, `Export failed for ${targetLayer.id}`);
      assert.equal(exported.width, STRESS_W);
      assert.equal(exported.height, STRESS_H);

      // Verify exact 8-bit RGBA PNG metadata (bitDepth=8, colorType=6, 1024x1024)
      const meta = inspectPngBase64(exported.pngBase64, {
        expectedWidth: STRESS_W,
        expectedHeight: STRESS_H,
        fieldLabel: `Chained Export ${targetLayer.id}`,
      });
      assert.equal(meta.bitDepth, 8, `${targetLayer.id}: PNG must be 8-bit`);
      assert.equal(meta.colorType, 6, `${targetLayer.id}: PNG must be straight-alpha RGBA (colorType=6)`);

      // Pixel-exact read-back across all 1,048,576 pixels + solid #FFFFFF & #111827 background compositing
      const cmp = await compareLayerToExportedPng(app.layerStore, targetLayer.id, exported.pngBase64, {
        backgrounds: ['#FFFFFF', '#111827'],
        decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
        createCanvas,
      });
      assert.equal(cmp.dimensionsMatch, true, `${targetLayer.id}: exported PNG dimensions match 1024x1024`);
      assert.equal(cmp.exactMatch, true, `${targetLayer.id}: exported PNG must have 0px diff (mismatched=${cmp.mismatchedPixels})`);
      assert.equal(cmp.mismatchedPixels, 0);
      assert.equal(cmp.maxChannelDiff, 0);
      assert.ok(cmp.opaquePixels > 0 && cmp.transparentPixels > 0, `${targetLayer.id}: has both artwork and transparent background`);
      for (const bg of cmp.backgroundChecks) {
        assert.equal(bg.exactMatch, true, `${targetLayer.id}: composite on ${bg.color} must have 0px diff`);
      }
    }
  });
});
