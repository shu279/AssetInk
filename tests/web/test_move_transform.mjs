/**
 * Executable Node.js (v24+) automated verification suite for Issue #89:
 * Left-Toolbar Cross-Arrow Move & Aspect-Ratio Transform Tool (`V`).
 *
 * Uses a real pixel-backed RGBA software 2D canvas + real RFC 2083 8-bit straight-alpha
 * RGBA PNG encoder/decoder (via `node:zlib`) so EVERY move, aspect-ratio corner scale,
 * irregular lasso cut-and-paste, transparent-bbox preservation, `semanticMask` nearest-neighbor
 * lockstep, stale AI preview invalidation, Cancel/Undo/Redo (incl. canvas-edge clipping),
 * zoom/pan accuracy, `.assetink.json` round-trip, and per-layer PNG export is verified at
 * exact pixel level.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_move_transform.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { TOOLS } from '../../web/src/canvas/engine.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import {
  TRANSFORM_HANDLES,
  computeScaledRect,
  computeMinTransformScale,
  getTransformHandlePositions,
  hitTestTransformBox,
  computeRotation,
  ROTATION_HANDLE_OFFSET,
} from '../../web/src/canvas/transform.js';
import { createAssetInkApp } from '../../web/src/app.js';
import { AutoPreviewScheduler } from '../../web/src/editor/autoPreviewScheduler.js';
import { ConnectionManager, CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';
import { ManualFinishController } from '../../web/src/editor/manualFinishController.js';
import { ProjectSessionCoordinator } from '../../web/src/editor/projectSessionCoordinator.js';
import { serializeProject, serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} from '../../web/src/storage/projectLibraryStore.js';
import { exportLayerDirect, compareLayerToExportedPng } from '../../web/src/storage/pngExport.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Real 8-bit RGBA PNG Encoder/Decoder (for real .assetink.json & PNG Export tests)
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
  for (let y = 0; y < height; y += 1) {
    const dstOff = y * (rowStride + 1);
    raw[dstOff] = 0; // filter None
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
  const c = new MockElement('canvas', null);
  c.width = width;
  c.height = height;
  c._pixels = pixels;
  c.naturalWidth = width;
  c.naturalHeight = height;
  return c;
}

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
    this._circle = null;
    this._matrix = [1, 0, 0, 1, 0, 0];
    this._strokeRectCalls = [];
    this._fillRectCalls = [];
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
      matrix: this._matrix.slice(),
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
    if (st.matrix) this._matrix = st.matrix;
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
    this.lastRotation = angle;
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
  strokeRect(x, y, w, h) {
    this._strokeRectCalls.push({ x, y, w, h, strokeStyle: this.strokeStyle, lineWidth: this.lineWidth });
  }
  rect() {}
  arc(cx, cy, r) {
    this._circle = { cx, cy, r };
  }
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
    this._fillRectCalls.push({ x, y, w, h, fillStyle: this.fillStyle });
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
    this._circle = null;
  }
  moveTo(x, y) {
    this._path.push({ x, y });
  }
  lineTo(x, y) {
    this._path.push({ x, y });
  }
  closePath() {}

  fill() {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    if (this._circle) {
      const { cx, cy, r } = this._circle;
      const rSq = r * r;
      const x0 = Math.max(0, Math.floor(cx - r));
      const y0 = Math.max(0, Math.floor(cy - r));
      const x1 = Math.min(cw, Math.ceil(cx + r));
      const y1 = Math.min(ch, Math.ceil(cy + r));
      for (let py = y0; py < y1; py += 1) {
        const dy = py + 0.5 - cy;
        const row = py * cw * 4;
        for (let px = x0; px < x1; px += 1) {
          const dx = px + 0.5 - cx;
          if (dx * dx + dy * dy <= rSq) {
            compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
          }
        }
      }
      return;
    }
    if (this._path.length < 3) return;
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

  drawImage(source, dx = 0, dy = 0, dw = undefined, dh = undefined) {
    if (!source || !source._pixels) return;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = source.width;
    const sh = source.height;
    const src = source._pixels;

    const [a, b, c, d, e, f] = this._matrix;
    const hasRotationOrFlip = b !== 0 || c !== 0 || a < 0 || d < 0;
    if (hasRotationOrFlip) {
      const w = dw === undefined ? sw : dw;
      const h = dh === undefined ? sh : dh;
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
      return;
    }

    if (dw === undefined || dh === undefined || (dw === sw && dh === sh)) {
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
      return;
    }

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

async function withTransformStudioApp(
  { width = 1280, height = 800, dpr = 2, canvasW = 64, canvasH = 64 } = {},
  fn
) {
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
  const d = canvas.getContext('2d').getImageData(x, y, 1, 1).data;
  return [d[0], d[1], d[2], d[3]];
}

function cloneCanvasPixels(canvas) {
  const d = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
  return new Uint8ClampedArray(d);
}

function countByteDiffs(a, b) {
  assert.equal(a.length, b.length);
  let diffs = 0;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) diffs += 1;
  }
  return diffs;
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

function paintRectWithMaterial(layer, x, y, w, h, hex, maskIndex, { committed = false } = {}) {
  const ctx = committed ? layer.committedCtx : layer.drawingCtx;
  ctx.fillStyle = hex;
  ctx.fillRect(x, y, w, h);
  for (let py = y; py < y + h; py += 1) {
    for (let px = x; px < x + w; px += 1) {
      layer.semanticMask.set(px, py, maskIndex);
    }
  }
}

// =============================================================================
// 1. Multi-Object Layer Move & Aspect-Ratio Scale + Strict Layer Isolation
//    (Issue #89 Potion + Gem on Upper Layer, Background on Lower Layer)
// =============================================================================

test('1. Multi-object layer move & aspect-ratio scale preserves relative positions & isolates upper/lower layers without panning viewport', async () => {
  await withTransformStudioApp({ canvasW: 96, canvasH: 96 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, layerStore, paletteStore } = app;
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Lower layer (layer_01): Background stripe
    const bgLayer = layerStore.getActiveLayer();
    paintRectWithMaterial(bgLayer, 4, 70, 88, 20, '#2B6CB0', woodMat.maskIndex);
    layerStore.incrementEditRevision(bgLayer.id);
    const bgPixelsBefore = cloneCanvasPixels(bgLayer.drawingCanvas);
    const bgMaskBefore = bgLayer.semanticMask.cloneData();

    // Upper layer (layer_02): Disconnected Potion bottle (left) + Gem (right)
    const propsLayer = layerStore.getLayers()[1];
    assert.ok(propsLayer);
    engine.renameLayer(propsLayer.id, 'Props');
    engine.setActiveLayer(propsLayer.id);
    // Potion bottle: x=10..21 (12px), y=12..27 (16px) -> wood
    paintRectWithMaterial(propsLayer, 10, 12, 12, 16, '#8B5A2B', woodMat.maskIndex);
    // Gem: x=34..41 (8px), y=20..27 (8px) -> metal (gap of 12px between x=22..33)
    paintRectWithMaterial(propsLayer, 34, 20, 8, 8, '#DC2626', metalMat.maskIndex);
    layerStore.incrementEditRevision(propsLayer.id);

    // Group bounding box: x=10..41 (width=32), y=12..27 (height=16), aspect = 2.0
    const btnMove = doc.getElementById('tool-move');
    assert.ok(btnMove, '#tool-move cross-arrow button exists');
    btnMove.click();
    assert.equal(engine.tool, TOOLS.MOVE);
    assert.equal(btnMove.classList.contains('is-active'), true);

    const initBounds = engine.getTransformTargetBounds();
    assert.deepEqual(initBounds, { x: 10, y: 12, width: 32, height: 16 });

    const vpBefore = { ...engine.viewport };
    const undoBefore = engine.history.undoCount;

    // Step A: Drag inside box by (+20, +10) -> moves BOTH potion & gem together, ZERO viewport pan!
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 20, 20));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 40, 30));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 40, 30));

    assert.equal(engine.viewport.panX, vpBefore.panX, 'Move tool drag MUST NEVER pan viewport X');
    assert.equal(engine.viewport.panY, vpBefore.panY, 'Move tool drag MUST NEVER pan viewport Y');
    assert.equal(engine.viewport.zoom, vpBefore.zoom, 'Move tool drag MUST NEVER zoom viewport');
    assert.equal(doc.getElementById('topbar-transform-actions').classList.contains('is-hidden'), false);

    // Commit via Enter -> ONE Undo entry
    win.dispatchKeyDown({ key: 'Enter' });
    assert.equal(engine.history.undoCount, undoBefore + 1);
    assert.equal(engine.hasActiveTransform(), false);

    // Original source cleared cleanly (no ghost!)
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 15, 18), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 37, 20), [0, 0, 0, 0]);
    assert.equal(propsLayer.semanticMask.get(15, 18), 0);
    assert.equal(propsLayer.semanticMask.get(37, 20), 0);

    // Moved potion at (30..41, 22..37) & moved gem at (54..61, 30..37) — relative 12px gap preserved!
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 30, 22), [139, 90, 43, 255]);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 41, 37), [139, 90, 43, 255]);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 46, 30), [0, 0, 0, 0], 'Gap between potion and gem preserved');
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 54, 30), [220, 38, 38, 255]);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 61, 37), [220, 38, 38, 255]);
    assert.equal(propsLayer.semanticMask.get(35, 28), woodMat.maskIndex);
    assert.equal(propsLayer.semanticMask.get(57, 33), metalMat.maskIndex);

    // Lower background layer strictly 0 diff!
    assert.equal(countByteDiffs(cloneCanvasPixels(bgLayer.drawingCanvas), bgPixelsBefore), 0);
    assert.equal(countByteDiffs(bgLayer.semanticMask.data, bgMaskBefore), 0);

    // Step B: Drag SE corner handle of group box (62, 38) -> (46, 30) to scale group to 0.5x (16x8)!
    const boundsAfterMove = engine.getTransformTargetBounds();
    assert.deepEqual(boundsAfterMove, { x: 30, y: 22, width: 32, height: 16 });
    const seCorner = getTransformHandlePositions(boundsAfterMove)[TRANSFORM_HANDLES.SE];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, seCorner.x, seCorner.y));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 30 + 16, 22 + 8));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 30 + 16, 22 + 8));

    const liveScaled = engine.getTransformState().currentBounds;
    assert.ok(Math.abs(liveScaled.width / liveScaled.height - 2.0) < 1e-6, 'Aspect ratio preserved');
    assert.ok(Math.abs(liveScaled.width - 16) < 1e-4 && Math.abs(liveScaled.height - 8) < 1e-4);

    // Commit via Apply button click
    doc.getElementById('btn-transform-apply').click();
    const boundsAfterScale = engine.getTransformTargetBounds();
    assert.deepEqual(boundsAfterScale, { x: 30, y: 22, width: 16, height: 8 });
    // Scaled potion left (30..35, 22..29) = wood, gap (36..41) = transparent, scaled gem right (42..45, 26..29) = metal
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 32, 25), [139, 90, 43, 255]);
    assert.equal(propsLayer.semanticMask.get(32, 25), woodMat.maskIndex);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 38, 26), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(propsLayer.drawingCanvas, 43, 27), [220, 38, 38, 255]);
    assert.equal(propsLayer.semanticMask.get(43, 27), metalMat.maskIndex);

    // Step C: Switch to lower layer (bgLayer) and move it independently -> upper propsLayer MUST NOT change!
    const propsPixelsSnapshot = cloneCanvasPixels(propsLayer.drawingCanvas);
    const propsMaskSnapshot = propsLayer.semanticMask.cloneData();
    engine.setActiveLayer(bgLayer.id);
    assert.deepEqual(engine.getTransformTargetBounds(), { x: 4, y: 70, width: 88, height: 20 });

    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 40, 80));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 40, 60));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 40, 60));
    win.dispatchKeyDown({ key: 'Enter' });

    assert.deepEqual(getPixel(bgLayer.drawingCanvas, 40, 55), [43, 108, 176, 255], 'Lower layer moved up by 20px');
    assert.deepEqual(getPixel(bgLayer.drawingCanvas, 40, 80), [0, 0, 0, 0], 'Lower layer old position cleared');
    assert.equal(
      countByteDiffs(cloneCanvasPixels(propsLayer.drawingCanvas), propsPixelsSnapshot),
      0,
      'Upper layer pixels untouched when moving lower layer'
    );
    assert.equal(
      countByteDiffs(propsLayer.semanticMask.data, propsMaskSnapshot),
      0,
      'Upper layer semanticMask untouched when moving lower layer'
    );
  });
});

// =============================================================================
// 2. Irregular Lasso Partial Selection Move & Scale + Transparent BBox Preservation
//    + Partial Cut Across Object + Lockstep Selection Contour Sync
// =============================================================================

test('2. Irregular lasso partial selection moves/scales ONLY enclosed pixels, preserves transparent bbox destination, and moves/scales selection contour in lockstep', async () => {
  await withTransformStudioApp({ canvasW: 80, canvasH: 80 }, async ({ app, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Paint a large red/wood block at (8..31, 16..39) (24x24) AND an untouched blue/metal gem at (44..55, 16..39)
    paintRectWithMaterial(layer, 8, 16, 24, 24, '#8B5A2B', woodMat.maskIndex);
    paintRectWithMaterial(layer, 44, 16, 12, 24, '#2B6CB0', metalMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    // Draw an IRREGULAR diamond Lasso cutting strictly across the left object:
    // center (20, 28), radius 10 => vertices (20,18), (30,28), (20,38), (10,28).
    // Notice the corners of its bounding box (10,18), (29,18), (10,37), (29,37) are OUTSIDE the diamond!
    win.dispatchKeyDown({ key: 'l' });
    assert.equal(lassoTool.isActive(), true);
    lassoTool.setPolygon([
      { x: 20, y: 18 },
      { x: 30, y: 28 },
      { x: 20, y: 38 },
      { x: 10, y: 28 },
    ]);
    assert.equal(lassoTool.hasSelection(), true);
    const origMaskData = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());
    const origBounds = lassoTool.getState().maskBounds;

    // Switch from Lasso to Move/Transform via 'V' -> selection MUST stay active!
    win.dispatchKeyDown({ key: 'v' });
    assert.equal(lassoTool.isActive(), false);
    assert.equal(engine.tool, TOOLS.MOVE);
    assert.equal(lassoTool.hasSelection(), true, 'Switching from Lasso to Move/Transform preserves selection');

    const beforeDrawing = cloneCanvasPixels(layer.drawingCanvas);
    const beforeMask = layer.semanticMask.cloneData();

    // Move diamond right by (+26, 0) so its top-right transparent bbox corner (36..55, 18..37)
    // lands DIRECTLY ON TOP OF the blue gem at x=44..55, while the diamond center lands at x=46!
    const startBox = engine.getTransformTargetBounds();
    const cx = startBox.x + startBox.width / 2;
    const cy = startBox.y + startBox.height / 2;

    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, cx, cy));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, cx + 26, cy));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, cx + 26, cy));

    // Selection contour moved live in lockstep BEFORE commit!
    assert.equal(lassoTool.getState().maskBounds.x, origBounds.x + 26);
    assert.equal(lassoTool.getState().maskBounds.y, origBounds.y);

    win.dispatchKeyDown({ key: 'Enter' });

    const afterDrawing = cloneCanvasPixels(layer.drawingCanvas);

    // 1. Pixels strictly OUTSIDE the diamond at source (e.g., corners (10, 18) and (29, 37) of the red block)
    //    MUST remain 100% untouched (cut across object leaves outer portion intact)!
    assert.deepEqual(getPixel(layer.drawingCanvas, 10, 18), [139, 90, 43, 255], 'Outside-lasso corner of cut object stays intact');
    assert.equal(layer.semanticMask.get(10, 18), woodMat.maskIndex);
    assert.deepEqual(getPixel(layer.drawingCanvas, 29, 37), [139, 90, 43, 255]);

    // 2. Pixels strictly INSIDE the diamond at source (center (20, 28)) MUST be cleared to transparent!
    assert.deepEqual(getPixel(layer.drawingCanvas, 20, 28), [0, 0, 0, 0], 'Lifted interior cleared at source');
    assert.equal(layer.semanticMask.get(20, 28), 0, 'Lifted semanticMask cleared at source');

    // 3. At destination (46, 28): diamond interior composited on top (brown/wood)!
    assert.deepEqual(getPixel(layer.drawingCanvas, 46, 28), [139, 90, 43, 255]);
    assert.equal(layer.semanticMask.get(46, 28), woodMat.maskIndex);

    // 4. CRITICAL: Transparent bbox corners of moved diamond (e.g., (44, 18), (54, 19), (54, 36), which are
    //    inside the moved bounding box [36..55] x [18..37] and on the blue gem [44..55], yet OUTSIDE
    //    the diamond!) MUST NEVER erase the underlying blue gem or its metal semanticMask!
    assert.deepEqual(
      getPixel(layer.drawingCanvas, 44, 18),
      [43, 108, 176, 255],
      'Transparent bbox top-left corner must NOT erase destination blue gem'
    );
    assert.equal(layer.semanticMask.get(44, 18), metalMat.maskIndex);
    assert.deepEqual(
      getPixel(layer.drawingCanvas, 54, 19),
      [43, 108, 176, 255],
      'Transparent bbox top-right corner must NOT erase destination blue gem'
    );
    assert.equal(layer.semanticMask.get(54, 19), metalMat.maskIndex);
    assert.deepEqual(
      getPixel(layer.drawingCanvas, 54, 36),
      [43, 108, 176, 255],
      'Transparent bbox bottom-right corner must NOT erase destination blue gem'
    );
    assert.equal(layer.semanticMask.get(54, 36), metalMat.maskIndex);

    // 5. Pixels strictly outside BOTH source lasso and destination lasso have 0 diff!
    let untouchedDiffs = 0;
    for (let y = 0; y < 80; y += 1) {
      for (let x = 0; x < 80; x += 1) {
        const idx = y * 80 + x;
        const p = idx * 4;
        const inSrcLasso = origMaskData[p + 3] >= 128;
        const sx = x - 26;
        const inDstLasso = sx >= 0 && sx < 80 && origMaskData[(y * 80 + sx) * 4 + 3] >= 128;
        if (!inSrcLasso && !inDstLasso) {
          if (
            afterDrawing[p] !== beforeDrawing[p] ||
            afterDrawing[p + 1] !== beforeDrawing[p + 1] ||
            afterDrawing[p + 2] !== beforeDrawing[p + 2] ||
            afterDrawing[p + 3] !== beforeDrawing[p + 3] ||
            layer.semanticMask.get(x, y) !== beforeMask[idx]
          ) {
            untouchedDiffs += 1;
          }
        }
      }
    }
    assert.equal(untouchedDiffs, 0, 'Every pixel outside source and destination lasso must have 0 diff');

    // 6. Immediate follow-up adjustment using the moved selection contour (scale 0.5x + move down)
    const movedBox = engine.getTransformTargetBounds();
    assert.equal(movedBox.x, startBox.x + 26);
    const se = getTransformHandlePositions(movedBox)[TRANSFORM_HANDLES.SE];
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, se.x, se.y));
    displayCanvas.dispatchEvent(
      makePointer('pointermove', engine, movedBox.x + movedBox.width * 0.5, movedBox.y + movedBox.height * 0.5)
    );
    displayCanvas.dispatchEvent(
      makePointer('pointerup', engine, movedBox.x + movedBox.width * 0.5, movedBox.y + movedBox.height * 0.5)
    );
    win.dispatchKeyDown({ key: 'Enter' });

    const scaledSelBounds = lassoTool.getState().maskBounds;
    assert.ok(
      scaledSelBounds.width <= Math.ceil(origBounds.width * 0.5) + 1 &&
        scaledSelBounds.height <= Math.ceil(origBounds.height * 0.5) + 1,
      `Selection contour must scale in lockstep with pixels (got ${scaledSelBounds.width}x${scaledSelBounds.height})`
    );
  });
});

// =============================================================================
// 3. Empty Selection Guard (Lasso & Rectangular Marquee) — NEVER Falls Back to Full Layer
// =============================================================================

test('3. Empty active selection (Lasso or Rect Marquee) does NOTHING and NEVER falls back to moving the full layer', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');

    // Paint artwork in bottom-right (36..55, 36..55)
    paintRectWithMaterial(layer, 36, 36, 20, 20, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    const pixelsBefore = cloneCanvasPixels(layer.drawingCanvas);
    const maskBefore = layer.semanticMask.cloneData();
    const revBefore = layer.editRevision;
    const undoBefore = engine.history.undoCount;
    const vpBefore = { ...engine.viewport };

    // Case A: Rectangular Marquee over empty top-left corner (4..16, 4..16)
    lassoTool.setRect({ x: 4, y: 4, width: 12, height: 12 });
    win.dispatchKeyDown({ key: 'v' });

    assert.equal(engine.getTransformTargetBounds(), null, 'Empty selection must report null target bounds');
    const beginRes = engine.beginTransform();
    assert.equal(beginRes.ok, false);
    assert.equal(beginRes.reason, 'empty_selection');

    // Drag inside the empty selection AND drag over the artwork outside the selection -> BOTH must be strict no-ops!
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 10, 10));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 25, 25));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 25, 25));

    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 45, 45));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 20, 20));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 20, 20));

    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), pixelsBefore), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, maskBefore), 0);
    assert.equal(layer.editRevision, revBefore);
    assert.equal(engine.history.undoCount, undoBefore);
    assert.equal(engine.viewport.panX, vpBefore.panX);
    assert.equal(engine.viewport.panY, vpBefore.panY);

    // Case B: Freehand Lasso polygon over empty top-right corner
    lassoTool.setPolygon([
      { x: 44, y: 4 },
      { x: 58, y: 4 },
      { x: 58, y: 18 },
      { x: 44, y: 18 },
    ]);
    assert.equal(engine.getTransformTargetBounds(), null);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 50, 10));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 30, 30));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 30, 30));

    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), pixelsBefore), 0);
    assert.equal(layer.editRevision, revBefore);
    assert.equal(engine.history.undoCount, undoBefore);
  });
});

// =============================================================================
// 4. Hand-Drawn + Confirmed AI Generation + semanticMask Lockstep (Zero Drift / Zero Invalid IDs)
// =============================================================================

test('4. Hand-drawn strokes, confirmed AI generation pixels, and semanticMask move & scale in exact lockstep with valid integer material IDs', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');
    const validIds = new Set([0, woodMat.maskIndex, metalMat.maskIndex]);

    // 1. Commit a confirmed AI object on committedCanvas: left half (8..19, 12..27) blue
    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = 64;
    aiCanvas.height = 64;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(8, 12, 12, 16);
    const commitRes = engine.commitLayerGeneration(layer.id, aiCanvas);
    assert.equal(commitRes.ok, true);
    for (let y = 12; y < 28; y += 1) {
      for (let x = 8; x < 20; x += 1) layer.semanticMask.set(x, y, woodMat.maskIndex);
    }

    // 2. Add hand-drawn strokes right next to it on drawingCanvas: right half (20..31, 12..27) gold/metal
    paintRectWithMaterial(layer, 20, 12, 12, 16, '#EAB308', metalMat.maskIndex, { committed: false });
    layerStore.incrementEditRevision(layer.id);

    // Also add an untouched hand-drawn green pixel block at (44..55, 30..45) to verify committed-over-drawing compositing!
    paintRectWithMaterial(layer, 44, 30, 12, 16, '#16A34A', metalMat.maskIndex, { committed: false });
    layerStore.incrementEditRevision(layer.id);

    // Select ONLY the adjacent AI+hand-drawn object (8..31, 12..27) via Rect Marquee and move + scale 1.5x -> (36x24) at (20, 20)
    // Notice (20..55, 20..43) overlaps the green hand-drawn block at (44..55, 30..43)!
    lassoTool.setRect({ x: 8, y: 12, width: 24, height: 16 });
    win.dispatchKeyDown({ key: 'v' });

    const res = engine.applyLayerTransform({ deltaX: 12, deltaY: 8, scale: 1.5 });
    assert.equal(res.ok, true);
    assert.equal(res.changed, true);

    // Source (8..31, 12..27) cleared on BOTH committedCanvas & drawingCanvas & semanticMask (where not overlapped by new [20..55, 20..43])
    assert.deepEqual(getPixel(layer.committedCanvas, 10, 14), [0, 0, 0, 0]);
    assert.deepEqual(getPixel(layer.drawingCanvas, 22, 14), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(10, 14), 0);
    assert.equal(layer.semanticMask.get(22, 14), 0);

    // Scaled left half (AI committed): x=20..37, y=20..43 -> exact AI blue & woodMat.maskIndex!
    assert.deepEqual(getPixel(layer.committedCanvas, 25, 30), [15, 84, 116, 255]);
    assert.equal(layer.semanticMask.get(25, 30), woodMat.maskIndex);

    // Scaled right half (hand-drawn): x=38..55, y=20..43 -> exact hand-drawn gold & metalMat.maskIndex!
    assert.deepEqual(getPixel(layer.drawingCanvas, 42, 30), [234, 179, 8, 255]);
    assert.equal(layer.semanticMask.get(42, 30), metalMat.maskIndex);

    // Verify ZERO invalid/interpolated material IDs anywhere in semanticMask!
    for (let i = 0; i < layer.semanticMask.data.length; i += 1) {
      assert.ok(
        validIds.has(layer.semanticMask.data[i]),
        `Invalid interpolated material ID ${layer.semanticMask.data[i]} at index ${i}`
      );
    }

    // Verify lifted AI committed pixel landing OVER untouched hand-drawn green block appears ON TOP in composite!
    engine.undo();
    lassoTool.setRect({ x: 8, y: 12, width: 12, height: 16 }); // ONLY the committed AI blue block
    engine.applyLayerTransform({ deltaX: 36, deltaY: 18, scale: 1 }); // lands squarely on (44..55, 30..45) green drawing block!
    const composite = layerStore.getLayerCompositeCanvas(layer.id);
    assert.deepEqual(
      getPixel(composite, 48, 36),
      [15, 84, 116, 255],
      'Moved committed AI object must appear ON TOP OF untouched hand-drawn destination pixels'
    );
    assert.equal(layer.semanticMask.get(48, 36), woodMat.maskIndex);
  });
});

// =============================================================================
// 5. Stale Pre-Transform AI Preview Rejection (Layer Preview, AutoPreviewScheduler,
//    ConnectionManager.lastPreview, and ManualFinishController)
// =============================================================================

test('5. Committing a transform clears active previews and rejects in-flight pre-transform AI previews & finish candidates', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = engine.paletteStore.getMaterial('mat_wood');

    paintRectWithMaterial(layer, 10, 10, 16, 16, '#8B5A2B', woodMat.maskIndex);
    const revBefore = layerStore.incrementEditRevision(layer.id);

    // Build a bright magenta stale preview image
    const stalePreviewCanvas = doc.createElement('canvas');
    stalePreviewCanvas.width = 64;
    stalePreviewCanvas.height = 64;
    const sctx = stalePreviewCanvas.getContext('2d');
    sctx.fillStyle = '#FF00FF';
    sctx.fillRect(0, 0, 64, 64);
    const stalePngB64 = stalePreviewCanvas.toDataURL('image/png').slice('data:image/png;base64,'.length);

    // 1. Attach current display-only layer preview at revBefore
    const attached = engine.applyLayerPreview(layer.id, revBefore, stalePreviewCanvas, {
      documentEpoch: layerStore.documentEpoch,
      requestId: 'pre-transform-pv',
    });
    assert.equal(attached.accepted, true);
    assert.equal(layerStore.hasFreshPreview(layer.id), true);

    // 2. Wire an isolated ConnectionManager + AutoPreviewScheduler + ManualFinishController
    //    with a deferred generate() promise that resolves AFTER the user commits a transform!
    let resolveAutoGen;
    let resolveFinishGen;
    const fakeApi = {
      generate(_url, payload) {
        return new Promise((resolve) => {
          const resp = {
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: payload.mode,
            width: 64,
            height: 64,
            image_png_base64: stalePngB64,
            timings: { total_ms: 12 },
          };
          if (payload.mode === 'preview') resolveAutoGen = () => resolve(resp);
          else resolveFinishGen = () => resolve(resp);
        });
      },
      cancelJob: async () => ({ cancelled: true }),
    };

    const conn = new ConnectionManager({
      engine,
      layerStore,
      apiClient: fakeApi,
      storage: null,
      decodePngToCanvas: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    conn.connectionState = CONNECTION_STATES.CONNECTED;
    conn.serverStatus = 'ready';
    conn.health = { status: 'ready', server_kind: 'gpu', gpu: { available: true } };
    conn.capabilities = { modes: ['preview', 'finish'], reference_image: { supported: true } };
    conn.lastPreview = {
      requestId: 'old-test-pv',
      layerId: layer.id,
      editRevision: revBefore,
      previewCanvas: stalePreviewCanvas,
    };

    const autoPreview = new AutoPreviewScheduler({
      engine,
      layerStore,
      paletteStore: engine.paletteStore,
      connectionManager: conn,
      autoStart: false,
      dispatchCoalescedOnSettle: false,
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });

    const manualFinish = new ManualFinishController({
      engine,
      layerStore,
      paletteStore: engine.paletteStore,
      connectionManager: conn,
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });

    // Launch BOTH an in-flight auto-preview AND an in-flight manual finish BEFORE transform!
    engine.setLayerAutoPreview(layer.id, true);
    const tickRes = autoPreview.tick({ reason: 'pre-transform' });
    assert.equal(tickRes.dispatched.length, 1);
    const finishPromise = manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });

    // User transforms the layer while both AI requests are in flight!
    engine.setTool(TOOLS.MOVE);
    const tfRes = engine.applyLayerTransform({ deltaX: 20, deltaY: 16, scale: 1 });
    assert.equal(tfRes.ok, true);
    assert.equal(layer.editRevision, revBefore + 1);

    // Pre-existing layer preview & ConnectionManager.lastPreview immediately cleared!
    assert.equal(layerStore.hasFreshPreview(layer.id), false);
    assert.equal(layer.previewCanvas, null);
    assert.equal(conn.lastPreview, null);

    // Late direct applyLayerPreview with old revision is strictly rejected!
    const lateApply = engine.applyLayerPreview(layer.id, revBefore, stalePreviewCanvas);
    assert.equal(lateApply.accepted, false);
    assert.equal(lateApply.reason, 'stale_revision');

    // Now let the pre-transform in-flight auto-preview & finish responses arrive!
    resolveAutoGen();
    const [autoOutcome] = await Promise.all(tickRes.promises);
    assert.equal(autoOutcome.outcome, 'discarded_stale');
    assert.equal(autoOutcome.reason, 'stale_revision');
    assert.equal(layerStore.hasFreshPreview(layer.id), false, 'Stale auto-preview MUST NOT pop back over transformed art');

    resolveFinishGen();
    const finishRes = await finishPromise;
    assert.equal(finishRes.status, 'stale_candidate');
    assert.equal(manualFinish.canConfirm(), false);
    const confirmAttempt = manualFinish.confirmCandidate();
    assert.equal(confirmAttempt.ok, false);
    assert.equal(confirmAttempt.reason, 'stale_revision');

    // Transformed artwork remains intact at (30, 26)
    assert.deepEqual(getPixel(layer.drawingCanvas, 35, 30), [139, 90, 43, 255]);

    manualFinish.destroy();
    autoPreview.destroy();
    conn.destroy();
  });
});

// =============================================================================
// 6. Mid-Transform Cancel (Escape During Drag, Escape After Drag, Cancel Button)
//    + 1-Step Undo Restoring Canvas-Edge-Clipped Pixels & semanticMask + Redo
// =============================================================================

test('6. Mid-transform Cancel (Escape & Cancel button) restores pixels/mask/selection cleanly; 1-step Undo restores edge-clipped pixels + semanticMask & Redo re-applies', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');

    // Paint 20x20 square near right edge: x=44..63, y=20..39
    paintRectWithMaterial(layer, 44, 20, 20, 20, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    // Select it with Lasso
    lassoTool.setPolygon([
      { x: 44, y: 20 },
      { x: 64, y: 20 },
      { x: 64, y: 40 },
      { x: 44, y: 40 },
    ]);
    const origPixels = cloneCanvasPixels(layer.drawingCanvas);
    const origMask = layer.semanticMask.cloneData();
    const origSelBounds = { ...lassoTool.getState().maskBounds };
    const revBefore = layer.editRevision;
    const undoBefore = engine.history.undoCount;

    win.dispatchKeyDown({ key: 'v' });

    // (a) Cancel MID-DRAG (Escape pressed BEFORE pointerup!)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 54, 30));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 20, 10));
    assert.equal(engine.getTransformState().isDragging, true);
    assert.equal(lassoTool.getState().maskBounds.x, 10, 'Selection moved live during drag');

    const escMid = win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(escMid.defaultPrevented, true);
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(lassoTool.hasSelection(), true, 'Escape cancelling transform MUST NOT clear the active selection!');
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds, 'Original selection bounds restored');
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), origPixels), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, origMask), 0);
    assert.equal(layer.editRevision, revBefore);
    assert.equal(engine.history.undoCount, undoBefore);

    // Trailing pointerup after mid-drag Escape must be completely harmless
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 20, 10));
    assert.equal(engine.hasActiveTransform(), false);

    // (b) Cancel AFTER pointerup via Cancel button (#btn-transform-cancel)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 54, 30));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 34, 20));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 34, 20));
    assert.equal(engine.getTransformState().isDirty, true);

    doc.getElementById('btn-transform-cancel').click();
    assert.equal(engine.hasActiveTransform(), false);
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds);
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), origPixels), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, origMask), 0);
    assert.equal(engine.history.undoCount, undoBefore);

    // (c) Canvas-edge clipping on commit: drag right by (+10, 0) -> x=54..73 (columns 64..73 clipped!)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 54, 30));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 64, 30));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 64, 30));
    win.dispatchKeyDown({ key: 'Enter' });

    assert.equal(engine.history.undoCount, undoBefore + 1, 'Commit pushes exactly ONE Undo entry');
    // Columns 44..53 cleared; columns 54..63 contain moved left half; selection clipped to x=54..63 (width=10)
    assert.deepEqual(getPixel(layer.drawingCanvas, 48, 30), [0, 0, 0, 0]);
    assert.equal(layer.semanticMask.get(48, 30), 0);
    assert.deepEqual(getPixel(layer.drawingCanvas, 58, 30), [139, 90, 43, 255]);
    assert.equal(layer.semanticMask.get(58, 30), woodMat.maskIndex);
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 54, y: 20, width: 10, height: 20 });

    const clippedPixels = cloneCanvasPixels(layer.drawingCanvas);
    const clippedMask = layer.semanticMask.cloneData();

    // (d) 1x Undo restores EVERY edge-clipped pixel, semanticMask, AND full unclipped selection!
    engine.undo();
    assert.equal(
      countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), origPixels),
      0,
      '1x Undo must restore all 20 columns including edge-clipped pixels'
    );
    assert.equal(
      countByteDiffs(layer.semanticMask.data, origMask),
      0,
      '1x Undo must restore all semanticMask cells including edge-clipped columns'
    );
    assert.deepEqual(lassoTool.getState().maskBounds, origSelBounds, '1x Undo restores unclipped selection');

    // (e) 1x Redo cleanly re-applies the edge-clipped transform!
    engine.redo();
    assert.equal(countByteDiffs(cloneCanvasPixels(layer.drawingCanvas), clippedPixels), 0);
    assert.equal(countByteDiffs(layer.semanticMask.data, clippedMask), 0);
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 54, y: 20, width: 10, height: 20 });

    // (f) Auto-commit on tool switch (e.g. pressing B for Brush commits pending transform in 1 Undo step)
    engine.undo();
    const undoBeforeToolSwitch = engine.history.undoCount;
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 54, 30));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 34, 30));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 34, 30));
    assert.equal(engine.hasActiveTransform(), true);
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(engine.history.undoCount, undoBeforeToolSwitch + 1);
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 30), [139, 90, 43, 255]);

    // (g) Auto-commit on outside-box click (without panning viewport)
    win.dispatchKeyDown({ key: 'v' });
    const vpBeforeOutside = { ...engine.viewport };
    const undoBeforeOutside = engine.history.undoCount;
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 34, 30));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 34, 15));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 34, 15));
    assert.equal(engine.hasActiveTransform(), true);
    // Click outside transform box at (4, 58)
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 4, 58));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 4, 58));
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(engine.history.undoCount, undoBeforeOutside + 1);
    assert.equal(engine.viewport.panX, vpBeforeOutside.panX);
    assert.equal(engine.viewport.panY, vpBeforeOutside.panY);
    assert.deepEqual(getPixel(layer.drawingCanvas, 30, 15), [139, 90, 43, 255]);

    // (h) Verify transform box + 4 corner handles render cleanly on displayCanvas when target is non-empty,
    //     and are NOT drawn when target is empty!
    const dctx = displayCanvas.getContext('2d');
    dctx._strokeRectCalls = [];
    engine.render();
    const blueRects = dctx._strokeRectCalls.filter((c) => c.strokeStyle === '#2563eb');
    assert.equal(blueRects.length, 5, 'Expected 1 transform box + 4 corner handle strokeRects');

    lassoTool.setRect({ x: 0, y: 0, width: 6, height: 6 }); // empty region
    dctx._strokeRectCalls = [];
    engine.render();
    const blueRectsEmpty = dctx._strokeRectCalls.filter((c) => c.strokeStyle === '#2563eb');
    assert.equal(blueRectsEmpty.length, 0, 'Empty selection must NOT draw a transform box');
  });
});

// =============================================================================
// 7. Zoom & Pan Coordinate Accuracy, Off-Viewport Pixel Preservation,
//    Space+Drag & Middle-Mouse Pan Preservation, and All 4 Corner Handles + Min Clamp
// =============================================================================

test('7. Zoom+pan pointer accuracy, off-viewport pixel preservation, Space+drag & middle-mouse pan preserved, and all 4 corner handles clamp safely', async () => {
  await withTransformStudioApp({ canvasW: 128, canvasH: 128, dpr: 2 }, async ({ app, win, displayCanvas }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Two objects on 128x128: top-left (10..29, 10..29) + far bottom-right (100..119, 100..119)
    paintRectWithMaterial(layer, 10, 10, 20, 20, '#8B5A2B', woodMat.maskIndex);
    paintRectWithMaterial(layer, 100, 100, 20, 20, '#DC2626', metalMat.maskIndex);
    layerStore.incrementEditRevision(layer.id);

    // Zoom in strongly (4x) and pan so the bottom-right object (100..119) is way outside the screen viewport!
    engine.setZoom(4.0);
    engine.panBy(-200, -150);
    win.dispatchKeyDown({ key: 'v' });

    // (a) Space + drag MUST still pan the viewport while Move/Transform is active!
    const panBeforeSpace = { panX: engine.viewport.panX, panY: engine.viewport.panY };
    win.dispatchKeyDown({ code: 'Space', key: ' ' });
    assert.equal(engine.getState().spacePan, true);
    assert.equal(displayCanvas.classList.contains('cursor-pan'), true);
    displayCanvas.dispatchEvent({
      type: 'pointerdown',
      pointerId: 10,
      pointerType: 'mouse',
      isPrimary: true,
      button: 0,
      buttons: 1,
      clientX: 200,
      clientY: 200,
      bubbles: true,
    });
    displayCanvas.dispatchEvent({
      type: 'pointermove',
      pointerId: 10,
      pointerType: 'mouse',
      isPrimary: true,
      button: 0,
      buttons: 1,
      clientX: 245,
      clientY: 170,
      bubbles: true,
    });
    displayCanvas.dispatchEvent({
      type: 'pointerup',
      pointerId: 10,
      pointerType: 'mouse',
      isPrimary: true,
      button: 0,
      buttons: 0,
      clientX: 245,
      clientY: 170,
      bubbles: true,
    });
    win.dispatchKeyUp({ code: 'Space', key: ' ' });
    assert.equal(engine.viewport.panX, panBeforeSpace.panX + 45);
    assert.equal(engine.viewport.panY, panBeforeSpace.panY - 30);

    // (b) Middle-mouse drag (button === 1) MUST still pan the viewport while Move/Transform is active!
    const panBeforeMid = { panX: engine.viewport.panX, panY: engine.viewport.panY };
    displayCanvas.dispatchEvent({
      type: 'pointerdown',
      pointerId: 11,
      pointerType: 'mouse',
      isPrimary: true,
      button: 1,
      buttons: 4,
      clientX: 300,
      clientY: 250,
      bubbles: true,
    });
    displayCanvas.dispatchEvent({
      type: 'pointermove',
      pointerId: 11,
      pointerType: 'mouse',
      isPrimary: true,
      button: 1,
      buttons: 4,
      clientX: 270,
      clientY: 290,
      bubbles: true,
    });
    displayCanvas.dispatchEvent({
      type: 'pointerup',
      pointerId: 11,
      pointerType: 'mouse',
      isPrimary: true,
      button: 1,
      buttons: 0,
      clientX: 270,
      clientY: 290,
      bubbles: true,
    });
    assert.equal(engine.viewport.panX, panBeforeMid.panX - 30);
    assert.equal(engine.viewport.panY, panBeforeMid.panY + 40);

    // (c) Under zoom=4x & custom pan, drag top-left object by exact (-5, -4) in canvas coordinates
    //     -> off-viewport bottom-right object at (100..119) MUST move intact to (95..114, 96..115)!
    const vpLocked = { ...engine.viewport };
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 20, 20));
    displayCanvas.dispatchEvent(makePointer('pointermove', engine, 15, 16));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 15, 16));
    win.dispatchKeyDown({ key: 'Enter' });

    assert.equal(engine.viewport.panX, vpLocked.panX, 'Viewport did not pan during Move drag');
    assert.equal(engine.viewport.panY, vpLocked.panY);
    assert.deepEqual(getPixel(layer.drawingCanvas, 5, 6), [139, 90, 43, 255], 'Top-left moved accurately under 4x zoom + pan');
    assert.deepEqual(getPixel(layer.drawingCanvas, 95, 96), [220, 38, 38, 255], 'Off-viewport bottom-right object preserved intact!');
    assert.deepEqual(getPixel(layer.drawingCanvas, 114, 115), [220, 38, 38, 255]);
    assert.equal(layer.semanticMask.get(105, 105), metalMat.maskIndex);
    assert.deepEqual(getPixel(layer.drawingCanvas, 118, 118), [0, 0, 0, 0], 'Old bottom-right location cleared');

    // (d) Pure unit verification of ALL 4 corner handles (NW, NE, SE, SW):
    //     exact aspect ratio preservation + safe minimum clamp when dragged past anchor (no 0 / negative / NaN)!
    const src = { x: 20, y: 30, width: 40, height: 20 }; // aspect = 2.0
    const minScale = computeMinTransformScale(src);
    for (const handle of [
      TRANSFORM_HANDLES.NW,
      TRANSFORM_HANDLES.NE,
      TRANSFORM_HANDLES.SE,
      TRANSFORM_HANDLES.SW,
    ]) {
      // Extreme collapse drag past opposite anchor
      const collapsed = computeScaledRect(src, src, handle, { x: 40, y: 40 });
      assert.ok(Number.isFinite(collapsed.x) && Number.isFinite(collapsed.y));
      assert.ok(collapsed.width >= src.width * minScale - 1e-6 && collapsed.width >= 1);
      assert.ok(collapsed.height >= src.height * minScale - 1e-6 && collapsed.height >= 1);
      assert.ok(
        Math.abs(collapsed.width / collapsed.height - 2.0) < 1e-6,
        `Handle ${handle} must preserve aspect ratio even when clamped`
      );

      // NaN pointer guard
      const nanSafe = computeScaledRect(src, src, handle, { x: Number.NaN, y: Number.NaN });
      assert.equal(nanSafe.width, src.width);
      assert.equal(nanSafe.height, src.height);
    }
  });
});

// =============================================================================
// 8. .assetink.json Lossless Save/Reload & Per-Layer Transparent PNG Export After Transforms
// =============================================================================

test('8. .assetink.json save/reload and per-layer transparent PNG export stay pixel-exact after moving, scaling and rotating', async () => {
  let savedJson = null;
  let expectedLayer1Draw = null;
  let expectedLayer1Mask = null;
  let expectedLayer2Draw = null;
  let expectedLayer2Comm = null;
  let expectedLayer2Mask = null;
  let expectedSelBounds = null;

  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const woodMat = paletteStore.getMaterial('mat_wood');
    const metalMat = paletteStore.getMaterial('mat_metal');

    // Layer 1: background
    const l1 = layerStore.getActiveLayer();
    paintRectWithMaterial(l1, 6, 42, 52, 16, '#2B6CB0', woodMat.maskIndex);
    layerStore.incrementEditRevision(l1.id);

    // Layer 2: committed AI potion + hand-drawn gem
    const l2 = layerStore.getLayers()[1];
    engine.renameLayer(l2.id, 'Props');
    engine.setActiveLayer(l2.id);
    const aiCanvas = doc.createElement('canvas');
    aiCanvas.width = 64;
    aiCanvas.height = 64;
    const actx = aiCanvas.getContext('2d');
    actx.fillStyle = '#0F5474';
    actx.fillRect(8, 8, 16, 16);
    engine.commitLayerGeneration(l2.id, aiCanvas);
    for (let y = 8; y < 24; y += 1) {
      for (let x = 8; x < 24; x += 1) l2.semanticMask.set(x, y, woodMat.maskIndex);
    }
    paintRectWithMaterial(l2, 34, 12, 12, 12, '#DC2626', metalMat.maskIndex);
    layerStore.incrementEditRevision(l2.id);

    // Lasso-transform ONLY the AI potion on Layer 2 (leaving it uncommitted right before Save ->
    // serializeProject MUST auto-commit it cleanly!)
    lassoTool.setRect({ x: 8, y: 8, width: 16, height: 16 });
    win.dispatchKeyDown({ key: 'v' });
    engine.updateTransform({ deltaX: 10, deltaY: 12, scale: 0.75, angle: Math.PI / 6 });
    assert.equal(engine.hasActiveTransform(), true, 'Transform pending before save');

    // Save .assetink.json (auto-commits pending transform!)
    savedJson = serializeProjectToJson(app);
    assert.equal(engine.hasActiveTransform(), false, 'serializeProject auto-committed pending transform');

    expectedLayer1Draw = cloneCanvasPixels(l1.drawingCanvas);
    expectedLayer1Mask = l1.semanticMask.cloneData();
    expectedLayer2Draw = cloneCanvasPixels(l2.drawingCanvas);
    expectedLayer2Comm = cloneCanvasPixels(l2.committedCanvas);
    expectedLayer2Mask = l2.semanticMask.cloneData();
    expectedSelBounds = { ...lassoTool.getState().maskBounds };

    // Per-layer direct transparent PNG export for BOTH layers while Move/Transform box & Lasso are active!
    const exp1 = await exportLayerDirect(app, {
      layerId: l1.id,
      downloadImpl: () => ({ downloaded: true }),
    });
    const exp2 = await exportLayerDirect(app, {
      layerId: l2.id,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(exp1.ok, true);
    assert.equal(exp2.ok, true);
    assert.equal(exp1.width, 64);
    assert.equal(exp2.width, 64);

    const cmp1 = await compareLayerToExportedPng(layerStore, l1.id, exp1.pngBase64, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      createCanvas: (w, h) => {
        const c = doc.createElement('canvas');
        c.width = w;
        c.height = h;
        return c;
      },
    });
    const cmp2 = await compareLayerToExportedPng(layerStore, l2.id, exp2.pngBase64, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      createCanvas: (w, h) => {
        const c = doc.createElement('canvas');
        c.width = w;
        c.height = h;
        return c;
      },
    });
    assert.equal(cmp1.exactMatch, true, 'Layer 1 exported PNG must match isolated pixels 100% (no transform box / no layer 2 bleed)');
    assert.equal(cmp2.exactMatch, true, 'Layer 2 exported PNG must match isolated post-transform pixels 100%');
  });

  // Reload saved .assetink.json into a completely fresh app instance and verify exact pixel + mask + selection parity!
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true, `Project reload failed: ${loadRes.message || ''}`);

    const l1 = app.layerStore.getLayer('layer_01');
    const l2 = app.layerStore.getLayer('layer_02');
    assert.ok(l1 && l2);
    assert.equal(countByteDiffs(cloneCanvasPixels(l1.drawingCanvas), expectedLayer1Draw), 0);
    assert.equal(countByteDiffs(l1.semanticMask.data, expectedLayer1Mask), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(l2.drawingCanvas), expectedLayer2Draw), 0);
    assert.equal(countByteDiffs(cloneCanvasPixels(l2.committedCanvas), expectedLayer2Comm), 0);
    assert.equal(countByteDiffs(l2.semanticMask.data, expectedLayer2Mask), 0);
    assert.deepEqual(app.lassoTool.getState().maskBounds, expectedSelBounds);
  });
});

test('Rotation grip and top edge use CSS pixels and preserve all four scale anchors', () => {
  const rect = { x: 12, y: 20, width: 100, height: 40 };
  for (const zoom of [0.5, 1, 4]) {
    const grip = { x: 62, y: 20 - ROTATION_HANDLE_OFFSET / zoom };
    assert.equal(hitTestTransformBox(grip, rect, zoom), 'rotate');
    assert.equal(hitTestTransformBox({ x: 62, y: 20 - 4 / zoom }, rect, zoom), 'rotate');
    assert.equal(hitTestTransformBox({ x: 62, y: 20 - 55 / zoom }, rect, zoom), null);
    assert.equal(hitTestTransformBox({ x: 62, y: 40 }, rect, zoom), 'move');
    assert.equal(hitTestTransformBox({ x: 12, y: 20 }, rect, zoom), 'nw');
    assert.equal(computeRotation(rect, grip, { x: 22, y: 40 }), -Math.PI / 2);
  }
  const rotated = { ...rect, angle: Math.PI / 3 };
  const handles = getTransformHandlePositions(rotated);
  for (const [moving, fixed] of [['nw', 'se'], ['ne', 'sw'], ['se', 'nw'], ['sw', 'ne']]) {
    const anchor = handles[fixed];
    const end = {
      x: anchor.x + 1.5 * (handles[moving].x - anchor.x),
      y: anchor.y + 1.5 * (handles[moving].y - anchor.y),
    };
    assert.equal(hitTestTransformBox(handles[moving], rotated, 1), moving);
    const scaled = computeScaledRect(rect, rotated, moving, end);
    assert.ok(Math.abs(scaled.scale - 1.5) < 1e-8);
    const after = getTransformHandlePositions(scaled);
    assert.ok(Math.hypot(after[fixed].x - anchor.x, after[fixed].y - anchor.y) < 1e-8);
    assert.ok(Math.hypot(after[moving].x - end.x, after[moving].y - end.y) < 1e-8);
  }
});

test('Move rotation snap can be enabled with a tap before a pen drag', async () => {
  await withTransformStudioApp({}, async ({ app, doc, displayCanvas }) => {
    const { engine, layerStore } = app;
    const layer = layerStore.getActiveLayer();
    paintRectWithMaterial(layer, 16, 24, 32, 16, '#00FF00', 1);
    layerStore.incrementEditRevision(layer.id);
    engine.setZoom(4);
    doc.getElementById('tool-move').click();
    assert.equal(doc.getElementById('rotation-option').hidden, false);
    const snap = doc.getElementById('snap-rotation');
    snap.checked = true;
    snap.dispatchEvent({ type: 'change' });
    engine.render();
    const send = (type, x, y) => displayCanvas.dispatchEvent(makePointer(type, engine, x, y, { pointerType: 'pen' }));
    send('pointerdown', 32, 18);
    send('pointermove', 46, 31);
    send('pointerup', 46, 31);
    assert.equal(engine.getTransformState().currentBounds.angle, Math.PI / 2);
    doc.getElementById('btn-transform-cancel').click();
    doc.getElementById('tool-brush').click();
    assert.equal(doc.getElementById('rotation-option').hidden, true);
  });
});

test('Lasso rotation after zoom and pan keeps drawing, committed pixels and materials aligned through undo/redo', async () => {
  await withTransformStudioApp({}, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore } = app;
    const bg = layerStore.getActiveLayer();
    paintRectWithMaterial(bg, 0, 0, 64, 64, '#FF0000', 1);
    const layer = layerStore.getLayers()[1];
    engine.setActiveLayer(layer.id);
    paintRectWithMaterial(layer, 16, 24, 16, 16, '#00FF00', 1);
    paintRectWithMaterial(layer, 32, 24, 16, 16, '#0000FF', 2, { committed: true });
    paintRectWithMaterial(layer, 4, 4, 3, 3, '#FF0000', 1);
    layerStore.incrementEditRevision(layer.id);
    lassoTool.setPolygon([[14, 22], [50, 22], [50, 42], [18, 42], [14, 38]]);
    engine.setZoom(4);
    engine.panBy(-24, 35);
    win.dispatchKeyDown({ key: 'v' });
    engine.render();
    const before = engine.history.undoCount;
    const sel = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());
    const raw = cloneCanvasPixels(layer.drawingCanvas);
    const originalMask = layer.semanticMask.cloneData();
    const send = (type, x, y, opts) => displayCanvas.dispatchEvent(makePointer(type, engine, x, y, opts));
    send('pointermove', 32, 18, { buttons: 0 });
    assert.ok(displayCanvas.classList.contains('cursor-rotate'));
    send('pointerdown', 32, 18);
    send('pointermove', 46, 31, { shiftKey: true });
    assert.equal(engine.getTransformState().dragMode, 'rotate');
    assert.equal(doc.getElementById('topbar-transform-readout').textContent, '90°');
    send('pointerup', 46, 31, { shiftKey: true });
    assert.equal(displayCanvas.getContext('2d').lastRotation, Math.PI / 2);
    assert.equal(engine.history.undoCount, before);
    assert.equal(countByteDiffs(raw, cloneCanvasPixels(layer.drawingCanvas)), 0);
    assert.equal(countByteDiffs(originalMask, layer.semanticMask.data), 0);
    win.dispatchKeyDown({ key: 'Enter' });
    assert.equal(engine.history.undoCount, before + 1);
    assert.deepEqual(getPixel(layer.drawingCanvas, 32, 16), [0, 255, 0, 255]);
    assert.deepEqual(getPixel(layer.committedCanvas, 32, 47), [0, 0, 255, 255]);
    assert.equal(layer.semanticMask.get(32, 16), 1);
    assert.equal(layer.semanticMask.get(32, 47), 2);
    assert.equal(layer.semanticMask.get(16, 32), 0);
    assert.deepEqual(getPixel(layer.drawingCanvas, 4, 4), [255, 0, 0, 255]);
    assert.deepEqual(getPixel(bg.drawingCanvas, 32, 32), [255, 0, 0, 255]);
    const rotated = cloneCanvasPixels(lassoTool.getRegionMaskCanvas());
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        assert.equal(rotated[(y * 64 + x) * 4 + 3], sel[((63 - x) * 64 + y) * 4 + 3]);
      }
    }
    engine.undo();
    assert.equal(countByteDiffs(raw, cloneCanvasPixels(layer.drawingCanvas)), 0);
    assert.equal(countByteDiffs(originalMask, layer.semanticMask.data), 0);
    assert.equal(countByteDiffs(sel, cloneCanvasPixels(lassoTool.getRegionMaskCanvas())), 0);
    engine.redo();
    assert.equal(countByteDiffs(rotated, cloneCanvasPixels(lassoTool.getRegionMaskCanvas())), 0);
    assert.deepEqual(getPixel(layer.committedCanvas, 32, 47), [0, 0, 255, 255]);
  });
});

test('Rotated marquee stays tilted through scale and move, cancels cleanly and clips only at commit', async () => {
  await withTransformStudioApp({}, async ({ app, win }) => {
    const { engine, lassoTool, layerStore } = app;
    const layer = layerStore.getActiveLayer();
    paintRectWithMaterial(layer, 8, 4, 40, 10, '#00FF00', 1);
    layerStore.incrementEditRevision(layer.id);
    lassoTool.setRect({ x: 8, y: 4, width: 40, height: 10 });
    const raw = cloneCanvasPixels(layer.drawingCanvas);
    const before = engine.history.undoCount;
    win.dispatchKeyDown({ key: 'v' });
    engine.updateTransform({ angle: Math.PI / 4 });
    engine.updateTransform({ deltaY: 16, scale: 0.75 });
    assert.equal(engine.getTransformState().currentBounds.angle, Math.PI / 4);
    const points = lassoTool.getState().points;
    assert.ok(Math.abs(points[0].y - points[1].y) > 20);
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(countByteDiffs(raw, cloneCanvasPixels(layer.drawingCanvas)), 0);
    assert.equal(engine.history.undoCount, before);
    assert.deepEqual(lassoTool.getState().maskBounds, { x: 8, y: 4, width: 40, height: 10 });
    engine.applyLayerTransform({ angle: Math.PI * 2 });
    assert.equal(engine.history.undoCount, before);
    engine.applyLayerTransform({ angle: -Math.PI / 2 });
    assert.deepEqual(engine.getTransformTargetBounds(), { x: 23, y: 0, width: 10, height: 29 });
    assert.equal(layer.semanticMask.get(25, 0), 1);
    engine.undo();
    assert.equal(countByteDiffs(raw, cloneCanvasPixels(layer.drawingCanvas)), 0);
  });
});

test('A 90° layer rotation preserves single pixel details with mixed odd and even dimensions', async () => {
  await withTransformStudioApp({}, async ({ app }) => {
    const { engine, layerStore } = app;
    const layer = layerStore.getActiveLayer();
    paintRectWithMaterial(layer, 14, 18, 1, 1, '#FF0000', 1);
    paintRectWithMaterial(layer, 15, 18, 1, 1, '#0000FF', 2);
    layerStore.incrementEditRevision(layer.id);
    engine.applyLayerTransform({ angle: Math.PI / 2 });
    const { x, y, width, height } = engine.getTransformTargetBounds();
    assert.equal(width, 1);
    assert.equal(height, 2);
    assert.deepEqual(getPixel(layer.drawingCanvas, x, y), [255, 0, 0, 255]);
    assert.deepEqual(getPixel(layer.drawingCanvas, x, y + 1), [0, 0, 255, 255]);
    assert.equal(layer.semanticMask.get(x, y), 1);
    assert.equal(layer.semanticMask.get(x, y + 1), 2);
  });
});

function makePlacementFixture(doc, width = 32, height = 16) {
  const image = doc.createElement('canvas');
  image.width = width;
  image.height = height;
  const ctx = image.getContext('2d');
  ctx.fillStyle = '#0F5474';
  ctx.fillRect(0, 0, width / 2, height);
  return image;
}

test('Place Image uses a temporary frame, then adds one editable layer with exact undo and PNG export', async () => {
  await withTransformStudioApp({}, async ({ app, doc, displayCanvas }) => {
    const { engine, layerStore, history } = app;
    const original = layerStore.getActiveLayer();
    paintRectWithMaterial(original, 0, 0, 64, 64, '#CC1122', 1);
    const before = cloneCanvasPixels(original.drawingCanvas);
    const source = makePlacementFixture(doc);
    let closed = 0;
    source.close = () => closed++;
    assert.ok(engine.beginImagePlacement(source, 'Gem').ok);
    assert.deepEqual(engine.getTransformState().currentBounds, { x: 16, y: 24, width: 32, height: 16 });
    assert.equal(doc.getElementById('btn-place-image').disabled, true);
    assert.equal(doc.getElementById('topbar-transform-actions').classList.contains('is-hidden'), false);

    function drag(x, y, toX, toY) {
      displayCanvas.dispatchEvent(makePointer('pointerdown', engine, x, y));
      displayCanvas.dispatchEvent(makePointer('pointermove', engine, toX, toY));
      displayCanvas.dispatchEvent(makePointer('pointerup', engine, toX, toY));
    }
    drag(30, 30, 22, 23);
    drag(40, 33, 56, 41);
    assert.deepEqual(engine.getTransformState().currentBounds, { x: 8, y: 17, width: 48, height: 24 });
    assert.equal(JSON.parse(serializeProjectToJson(app)).layers.length, 10);
    const oldExport = await exportLayerDirect(app, { downloadImpl: () => {} });
    assert.equal(oldExport.ok, true);
    assert.ok(engine.hasActiveTransform(), 'saving and exporting cannot accept a placement');
    assert.equal(history.undoCount, 0);
    assert.equal(closed, 0);
    doc.getElementById('btn-transform-apply').click();

    const placed = layerStore.getActiveLayer();
    assert.equal(placed.name, 'Gem');
    assert.equal(placed.autoPreviewEnabled, false);
    assert.equal(closed, 1);
    assert.equal(engine.tool, TOOLS.BRUSH);
    assert.equal(history.undoCount, 1);
    assert.deepEqual(getPixel(placed.drawingCanvas, 8, 17), [15, 84, 116, 255]);
    assert.deepEqual(getPixel(placed.drawingCanvas, 34, 22), [0, 0, 0, 0]);
    assert.deepEqual(cloneCanvasPixels(original.drawingCanvas), before);
    assert.equal(original.editRevision, 0);
    const expected = cloneCanvasPixels(placed.drawingCanvas);
    engine.undo();
    assert.equal(layerStore.getActiveLayer(), original);
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(placed.name, 'Layer 2');
    assert.equal(placed.editRevision, 0);
    assert.deepEqual(getPixel(placed.drawingCanvas, 8, 17), [0, 0, 0, 0]);
    engine.redo();
    assert.equal(layerStore.getActiveLayer(), placed);
    assert.equal(placed.name, 'Gem');
    const result = await exportLayerDirect(app, { downloadImpl: () => {} });
    assert.deepEqual(cloneCanvasPixels(decodePngBase64ToSoftCanvas(result.pngBase64)), expected);

    const saved = serializeProjectToJson(app);
    const loaded = await loadProjectIntoApp(app, saved, { decodePng: async b64 => decodePngBase64ToSoftCanvas(b64) });
    assert.equal(loaded.ok, true);
    assert.deepEqual(cloneCanvasPixels(layerStore.getActiveLayer().drawingCanvas), expected);
    assert.equal(layerStore.getActiveLayer().autoPreviewEnabled, false);
  });
});

test('Place Image fits large sources, accepts an unmoved frame, and cancels without touching history', async () => {
  await withTransformStudioApp({}, async ({ app, doc, win }) => {
    const { engine, layerStore, history } = app;
    const source = makePlacementFixture(doc, 256, 128);
    engine.setTool(TOOLS.ERASER);
    assert.ok(engine.beginImagePlacement(source, 'Large').ok);
    assert.deepEqual(engine.getTransformState().currentBounds, { x: 0, y: 16, width: 64, height: 32 });
    engine.updateTransform({ deltaX: 5, deltaY: 3, angle: Math.PI / 6 });
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(engine.hasActiveTransform(), false);
    assert.equal(engine.tool, TOOLS.ERASER);
    assert.equal(history.undoCount, 0);
    assert.equal(layerStore.getLayers().length, 10);
    assert.ok(engine.beginImagePlacement(source, 'Large').ok);
    win.dispatchKeyDown({ key: 'Enter' });
    assert.equal(history.undoCount, 1);
    assert.equal(layerStore.getLayers().length, 10);
    assert.deepEqual(getPixel(layerStore.getActiveLayer().drawingCanvas, 1, 20), [15, 84, 116, 255]);
    // Fill all remaining empty layers so all 10 layers have content -> Place Image hits limit
    for (const l of layerStore.getLayers()) {
      if (l.editRevision === 0) {
        paintRectWithMaterial(l, 0, 0, 2, 2, '#112233', 1);
        layerStore.incrementEditRevision(l.id);
      }
    }
    const undoCount = history.undoCount;
    assert.equal(doc.getElementById('btn-place-image').disabled, true);
    assert.equal(engine.beginImagePlacement(source, 'Overflow').reason, 'max_layers_reached');
    assert.equal(history.undoCount, undoCount);
  });
});

test('Place Image rejects bad files and ignores late decodes from a previous document', async () => {
  await withTransformStudioApp({}, async ({ app, doc }) => {
    const { engine, history } = app;
    const file = doc.getElementById('place-image-file');
    const dispatch = () => file.dispatchEvent({ type: 'change', target: file });
    const previous = globalThis.createImageBitmap;
    try {
      file.files = [{ type: 'image/png', name: 'image.png' }];
      globalThis.createImageBitmap = async () => { throw new Error('bad image'); };
      dispatch();
      await Promise.resolve();
      assert.equal(doc.getElementById('place-image-error').hidden, false);
      assert.equal(engine.hasActiveTransform(), false);

      let finishDecode;
      globalThis.createImageBitmap = () => new Promise(resolve => { finishDecode = resolve; });
      dispatch();
      const source = makePlacementFixture(doc);
      let closed = false;
      source.close = () => { closed = true; };
      engine.newDocument(64, 64);
      finishDecode(source);
      await Promise.resolve();
      assert.equal(closed, true);
      assert.equal(engine.hasActiveTransform(), false);
      assert.equal(history.undoCount, 0);
    } finally {
      if (previous === undefined) delete globalThis.createImageBitmap;
      else globalThis.createImageBitmap = previous;
    }
  });
});

// =============================================================================
// Issue #227: Auto-register Placed Image in Object Palette & Exact Visible Mask
// =============================================================================

/**
 * Create a 24x24 multi-color "potion bottle" fixture with:
 * - Transparent exterior margin (2px all around: x=0..1, 22..23, y=0..1, 22..23)
 * - Semi-transparent anti-aliased edge ring at x=2, x=21, y=2, y=21 (alpha = 120)
 * - Cork top in #8B5A2B (IDENTICAL RGB to default Wood Handle `mat_wood`!) at x=8..15, y=3..6
 * - Emerald glass body in #22C55E at x=3..20, y=7..20
 * - Cream label in #F5EFE6 at x=5..10, y=10..16
 * - Completely transparent interior hole (alpha = 0) at x=12..16, y=11..15!
 */
function makePotionBottleFixture(doc) {
  const image = doc.createElement('canvas');
  image.width = 24;
  image.height = 24;
  const ctx = image.getContext('2d');
  const img = ctx.createImageData(24, 24);
  const d = img.data;
  const setPx = (x, y, r, g, b, a) => {
    const p = (y * 24 + x) * 4;
    d[p] = r;
    d[p + 1] = g;
    d[p + 2] = b;
    d[p + 3] = a;
  };

  // Semi-transparent edge ring (alpha = 120) around body + cork
  for (let y = 2; y <= 21; y += 1) {
    for (let x = 2; x <= 21; x += 1) {
      const isBorder = x === 2 || x === 21 || y === 2 || y === 21;
      if (isBorder) {
        setPx(x, y, 34, 197, 94, 120);
      }
    }
  }
  // Cork matching mat_wood (#8B5A2B = 139, 90, 43)
  for (let y = 3; y <= 6; y += 1) {
    for (let x = 8; x <= 15; x += 1) {
      setPx(x, y, 139, 90, 43, 255);
    }
  }
  // Emerald glass body (#22C55E = 34, 197, 94)
  for (let y = 7; y <= 20; y += 1) {
    for (let x = 3; x <= 20; x += 1) {
      setPx(x, y, 34, 197, 94, 255);
    }
  }
  // Cream label (#F5EFE6 = 245, 239, 230)
  for (let y = 10; y <= 16; y += 1) {
    for (let x = 5; x <= 10; x += 1) {
      setPx(x, y, 245, 239, 230, 255);
    }
  }
  // Interior transparent hole (alpha = 0)
  for (let y = 11; y <= 15; y += 1) {
    for (let x = 12; x <= 16; x += 1) {
      setPx(x, y, 0, 0, 0, 0);
    }
  }
  ctx.putImageData(img, 0, 0);
  return image;
}

function assertMaskMatchesVisiblePixels(layer, expectedMaskIndex) {
  const { width, height } = layer.semanticMask;
  const rgba = layer.drawingCtx.getImageData(0, 0, width, height).data;
  let visibleCount = 0;
  let semiTransparentCount = 0;
  let transparentCount = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const a = rgba[(y * width + x) * 4 + 3];
      const tag = layer.semanticMask.get(x, y);
      if (a > 0) {
        visibleCount += 1;
        if (a < 255) semiTransparentCount += 1;
        assert.equal(
          tag,
          expectedMaskIndex,
          `Visible pixel (${x},${y}) with alpha=${a} must have maskIndex=${expectedMaskIndex}, got ${tag}`
        );
      } else {
        transparentCount += 1;
        assert.equal(
          tag,
          0,
          `Transparent pixel (${x},${y}) must remain unassigned (0), got ${tag}`
        );
      }
    }
  }
  return { visibleCount, semiTransparentCount, transparentCount };
}

test('Issue #227 (1): Place Image auto-registers Embedded Image with exact visible-pixel mask after move/scale/rotate/crop and distinct IDs on repeat placement', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, layerStore, paletteStore } = app;
    const baseLayer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    assert.equal(woodMat.color, '#8B5A2B');

    // Existing hand-drawn object using #8B5A2B (same RGB as the potion cork!)
    paintRectWithMaterial(baseLayer, 2, 2, 16, 16, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(baseLayer.id);
    const baseMaskBefore = baseLayer.semanticMask.cloneData();
    const initialMatCount = paletteStore.getMaterials().length;

    // Begin placement of multi-color potion with semi-transparent edge + transparent interior hole
    const potion1 = makePotionBottleFixture(doc);
    assert.equal(engine.beginImagePlacement(potion1, 'Potion').ok, true);
    // Before commit: ZERO new objects and ZERO mutated layers
    assert.equal(paletteStore.getMaterials().length, initialMatCount);
    assert.equal(layerStore.getLayers().length, 10);

    // Move near right edge (triggers canvas-edge cropping!), scale 1.0, rotate 90 deg clockwise!
    // Initial centered bounds on 64x64 for 24x24 are (20, 20, 24, 24).
    // Move by (+30, 0) -> rect at x=50..74, y=20..44 so columns >= 64 are cropped off!
    engine.updateTransform({ deltaX: 30, deltaY: 0, angle: Math.PI / 2 });
    win.dispatchKeyDown({ key: 'Enter' });

    const placedLayer1 = layerStore.getActiveLayer();
    assert.equal(placedLayer1.name, 'Potion');
    assert.equal(placedLayer1.autoPreviewEnabled, false);
    assert.equal(paletteStore.getMaterials().length, initialMatCount + 1);

    const mat1 = paletteStore.getActiveMaterial();
    assert.equal(mat1.name, 'Embedded Image');
    assert.notEqual(mat1.id, woodMat.id);
    assert.notEqual(mat1.maskIndex, woodMat.maskIndex);
    assert.match(mat1.color, /^#[0-9A-F]{6}$/);
    assert.equal(engine.brushColor, mat1.color);

    // Verify exact visible-pixel mask across ALL 64x64 pixels (semi-transparent edges included, holes & margins = 0)
    const stats1 = assertMaskMatchesVisiblePixels(placedLayer1, mat1.maskIndex);
    assert.ok(stats1.visibleCount > 0, 'Cropped rotated image must have visible pixels');
    assert.ok(stats1.semiTransparentCount > 0, 'Semi-transparent edges must be preserved and masked');
    assert.ok(stats1.transparentCount > 0, 'Transparent margins & interior hole must stay 0');

    // Verify original multi-color RGB + semi-transparent alpha are preserved without tinting/recoloring!
    // After 90° clockwise rotation of 24x24 at (50, 20):
    // source (x, y) -> dst (50 + (23 - y), 20 + x).
    // Cork source (10, 4) -> dst (69, 30) clipped out; test an uncropped placement next to verify every color & hole!
    // For x=50..63 (src y=23..10):
    // - src (5, 12) cream label (245,239,230,255) -> dst (50 + 11, 20 + 5) = (61, 25)
    assert.deepEqual(getPixel(placedLayer1.drawingCanvas, 61, 25), [245, 239, 230, 255]);
    assert.equal(placedLayer1.semanticMask.get(61, 25), mat1.maskIndex);
    // - src (14, 13) interior transparent hole (0,0,0,0) -> dst (50 + 10, 20 + 14) = (60, 34)
    assert.deepEqual(getPixel(placedLayer1.drawingCanvas, 60, 34), [0, 0, 0, 0]);
    assert.equal(placedLayer1.semanticMask.get(60, 34), 0, 'Rotated interior hole must remain unassigned');
    // - src (10, 21) semi-transparent edge (34,197,94,120) -> dst (50 + 2, 20 + 10) = (52, 30)
    assert.deepEqual(getPixel(placedLayer1.drawingCanvas, 52, 30), [34, 197, 94, 120]);
    assert.equal(placedLayer1.semanticMask.get(52, 30), mat1.maskIndex);
    // - src (10, 18) emerald glass (34,197,94,255) -> dst (50 + 5, 20 + 10) = (55, 30)
    assert.deepEqual(getPixel(placedLayer1.drawingCanvas, 55, 30), [34, 197, 94, 255]);
    assert.equal(placedLayer1.semanticMask.get(55, 30), mat1.maskIndex);
    // - Exterior margin at (50, 20) -> src (0, 23) = transparent
    assert.deepEqual(getPixel(placedLayer1.drawingCanvas, 50, 20), [0, 0, 0, 0]);
    assert.equal(placedLayer1.semanticMask.get(50, 20), 0);

    // Base layer's same-color Wood Handle (#8B5A2B) stayed 100% distinct and untouched
    assert.equal(countByteDiffs(baseLayer.semanticMask.data, baseMaskBefore), 0);
    assert.equal(baseLayer.semanticMask.get(6, 6), woodMat.maskIndex);

    // Place the EXACT SAME image a 2nd time (scaled 1.5x, unrotated) -> must create "Embedded Image 2" with distinct id & maskIndex!
    const potion2 = makePotionBottleFixture(doc);
    assert.equal(engine.beginImagePlacement(potion2, 'Potion Copy').ok, true);
    engine.updateTransform({ deltaX: -10, deltaY: -8, scale: 1.5 });
    win.dispatchKeyDown({ key: 'Enter' });

    const placedLayer2 = layerStore.getActiveLayer();
    const mat2 = paletteStore.getActiveMaterial();
    assert.equal(mat2.name, 'Embedded Image 2');
    assert.notEqual(mat2.id, mat1.id);
    assert.notEqual(mat2.maskIndex, mat1.maskIndex);
    assert.notEqual(mat2.maskIndex, woodMat.maskIndex);
    assertMaskMatchesVisiblePixels(placedLayer2, mat2.maskIndex);
    // Cork pixel (same #8B5A2B as mat_wood!) keeps exact RGB and gets mat2.maskIndex (NOT woodMat.maskIndex!)
    // Bounds at x=10, y=12, width=36, height=36 -> src cork (10, 4) maps near (10 + 15, 12 + 6) = (25, 18)
    assert.deepEqual(getPixel(placedLayer2.drawingCanvas, 25, 18), [139, 90, 43, 255]);
    assert.equal(placedLayer2.semanticMask.get(25, 18), mat2.maskIndex);

    // Placing a 3rd time creates "Embedded Image 3" (never collides!)
    const potion3 = makePotionBottleFixture(doc);
    assert.equal(engine.beginImagePlacement(potion3, 'Potion 3').ok, true);
    win.dispatchKeyDown({ key: 'Enter' });
    const mat3 = paletteStore.getActiveMaterial();
    assert.equal(mat3.name, 'Embedded Image 3');
    assert.notEqual(mat3.id, mat2.id);
    assert.notEqual(mat3.maskIndex, mat2.maskIndex);
  });
});

test('Issue #227 (2): Masks overlay, brush/repaint/erase parity, rename/prompt editing, exportLayerApiInput payload, and Auto-off default', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, layerStore, paletteStore } = app;
    const woodMat = paletteStore.getMaterial('mat_wood');

    // Set up mocked connected AutoPreviewScheduler to verify placement NEVER triggers generation!
    const generateCalls = [];
    const mockApi = {
      async generate(_url, payload) {
        generateCalls.push(payload);
        return {
          request_id: payload.request_id,
          layer_id: payload.layer_id,
          edit_revision: payload.edit_revision,
          mode: payload.mode,
          width: 64,
          height: 64,
          image_png_base64: encodeRgbaToPngBase64(new Uint8ClampedArray(64 * 64 * 4), 64, 64),
          timings: { total_ms: 8 },
        };
      },
      cancelJob: async () => ({ cancelled: true }),
    };
    const conn = new ConnectionManager({
      engine,
      layerStore,
      apiClient: mockApi,
      storage: null,
      decodePngToCanvas: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    conn.connectionState = CONNECTION_STATES.CONNECTED;
    conn.serverStatus = 'ready';
    conn.health = { status: 'ready', server_kind: 'gpu', gpu: { available: true } };
    conn.capabilities = { modes: ['preview', 'finish'], reference_image: { supported: true } };
    const autoPreview = new AutoPreviewScheduler({
      engine,
      layerStore,
      paletteStore,
      connectionManager: conn,
      autoStart: false,
      dispatchCoalescedOnSettle: false,
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });

    try {
      // Place multi-color potion centered at (20, 20, 24, 24)
      const potion = makePotionBottleFixture(doc);
      assert.equal(engine.beginImagePlacement(potion, 'Potion').ok, true);
      win.dispatchKeyDown({ key: 'Enter' });

      const placedLayer = layerStore.getActiveLayer();
      const placedMat = paletteStore.getActiveMaterial();
      assert.equal(placedMat.name, 'Embedded Image');
      assert.equal(placedLayer.autoPreviewEnabled, false);

      // Tick AutoPreviewScheduler right after placement -> ZERO generation requests!
      const tickOff = autoPreview.tick({ reason: 'interval' });
      assert.equal(tickOff.dispatched.length, 0);
      assert.equal(generateCalls.length, 0, 'Committing placement alone MUST NEVER trigger generation');

      // (a) Verify "Masks" diagnostic overlay renders placed object cleanly (holes/margins transparent)
      const overlayToggle = doc.getElementById('input-show-semantic-overlay');
      overlayToggle.checked = true;
      overlayToggle.dispatchEvent({ type: 'change', target: overlayToggle });
      assert.equal(engine.showSemanticOverlay, true);
      engine.render();

      // Visible glass pixel at (24, 30) -> src (4, 10) has tinted overlay alpha = 115
      const overlayGlass = getPixel(engine.semanticOverlayCanvas, 24, 30);
      assert.equal(overlayGlass[3], 115, 'Masks overlay must tint visible placed pixels');
      // Semi-transparent edge at (22, 30) -> src (2, 10) has tinted overlay alpha = 115
      assert.equal(getPixel(engine.semanticOverlayCanvas, 22, 30)[3], 115);
      // Interior transparent hole at (34, 33) -> src (14, 13) stays completely untinted (0)
      assert.deepEqual(getPixel(engine.semanticOverlayCanvas, 34, 33), [0, 0, 0, 0]);
      // Exterior margin at (5, 5) stays completely untinted (0)
      assert.deepEqual(getPixel(engine.semanticOverlayCanvas, 5, 5), [0, 0, 0, 0]);

      // (b) Brush paint with the SAME placed object extends its semanticMask into transparent space
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(6);
      displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 10, 10));
      displayCanvas.dispatchEvent(makePointer('pointermove', engine, 14, 10));
      displayCanvas.dispatchEvent(makePointer('pointerup', engine, 14, 10));
      assert.equal(
        placedLayer.semanticMask.get(12, 10),
        placedMat.maskIndex,
        'Painting with the same placed object must assign its maskIndex'
      );

      // (c) Repaint part of the placed object with a DIFFERENT object (same-color mat_wood #8B5A2B!)
      engine.selectMaterial(woodMat.id);
      engine.setBrushSize(6);
      // Paint over glass region at (25, 38) -> src (5, 18)
      displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 25, 38));
      displayCanvas.dispatchEvent(makePointer('pointermove', engine, 27, 38));
      displayCanvas.dispatchEvent(makePointer('pointerup', engine, 27, 38));
      assert.equal(
        placedLayer.semanticMask.get(26, 38),
        woodMat.maskIndex,
        'Repainting with another object must reassign only repainted pixels'
      );
      // Untouched cork pixel at (30, 24) -> src (10, 4) (same #8B5A2B!) MUST still belong to placedMat!
      assert.equal(
        placedLayer.semanticMask.get(30, 24),
        placedMat.maskIndex,
        'Same-color cork pixel must remain assigned to placed object, not mat_wood'
      );
      // Verify "Masks" overlay shows distinct hues for placedMat vs mat_wood!
      engine.render();
      const overlayPlaced = getPixel(engine.semanticOverlayCanvas, 30, 24);
      const overlayWood = getPixel(engine.semanticOverlayCanvas, 26, 38);
      assert.equal(overlayPlaced[3], 115);
      assert.equal(overlayWood[3], 115);
      assert.notDeepEqual(
        overlayPlaced.slice(0, 3),
        overlayWood.slice(0, 3),
        'Masks overlay must render distinct hues for placed object vs same-color existing object'
      );

      // (d) Erase part of the placed object -> clears semanticMask to 0 identically to hand-drawn strokes
      engine.setTool(TOOLS.ERASER);
      engine.setBrushSize(6);
      // Erase over label pixel at (27, 33) -> src (7, 13)
      displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 27, 33));
      displayCanvas.dispatchEvent(makePointer('pointermove', engine, 28, 33));
      displayCanvas.dispatchEvent(makePointer('pointerup', engine, 28, 33));
      assert.deepEqual(getPixel(placedLayer.drawingCanvas, 27, 33), [0, 0, 0, 0]);
      assert.equal(
        placedLayer.semanticMask.get(27, 33),
        0,
        'Erasing placed object pixels must clear their semanticMask to 0'
      );
      assert.equal(placedLayer.semanticMask.get(30, 24), placedMat.maskIndex);

      // (e) Rename placed object to Japanese name "薬瓶" & edit Material Prompt -> maskIndex preserved!
      const maskBeforeRename = placedLayer.semanticMask.cloneData();
      engine.selectMaterial(placedMat.id);
      const list = doc.getElementById('material-list');
      const row = list.querySelector('.is-active');
      assert.equal(row.dataset.materialId, placedMat.id);
      row.querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
      const nameInput = row.querySelector('#input-material-name');
      assert.ok(nameInput, 'Double-click must open the name editor in the placed object row');
      const promptInput = doc.getElementById('input-material-prompt');
      nameInput.value = '薬瓶';
      nameInput.dispatchEvent({ type: 'input', target: nameInput });
      nameInput.dispatchEvent({ type: 'keydown', key: 'Enter' });
      assert.equal(list.querySelector('.is-active').querySelector('.material-name').textContent, '薬瓶');
      promptInput.value = 'emerald glass potion bottle, aged paper label, cork stopper';
      promptInput.dispatchEvent({ type: 'input', target: promptInput });

      const updatedMat = paletteStore.getMaterial(placedMat.id);
      assert.equal(updatedMat.name, '薬瓶');
      assert.equal(updatedMat.prompt, 'emerald glass potion bottle, aged paper label, cork stopper');
      assert.equal(updatedMat.maskIndex, placedMat.maskIndex);
      assert.equal(countByteDiffs(placedLayer.semanticMask.data, maskBeforeRename), 0);

      // (f) Verify LayerStore.exportLayerApiInput() payload matches hand-drawn object contract 100%
      const payload = layerStore.exportLayerApiInput(placedLayer.id);
      assert.equal(payload.layer_id, placedLayer.id);
      assert.equal(payload.auto_preview_enabled, false);
      const exportedPlaced = payload.materials.find((m) => m.id === placedMat.id);
      const exportedWood = payload.materials.find((m) => m.id === woodMat.id);
      assert.ok(exportedPlaced, 'Placed object must be exported in materials[]');
      assert.ok(exportedWood, 'Hand-drawn repainted object must also be exported in materials[]');
      assert.equal(exportedPlaced.name, '薬瓶');
      assert.equal(exportedPlaced.prompt, 'emerald glass potion bottle, aged paper label, cork stopper');
      assert.equal(typeof exportedPlaced.mask_png_base64, 'string');
      assert.ok(!exportedPlaced.mask_png_base64.startsWith('data:'));

      // Decode binary mask PNG and verify exact pixel-for-pixel agreement with semanticMask!
      const decodedPlacedMask = decodePngBase64ToSoftCanvas(exportedPlaced.mask_png_base64);
      const decodedWoodMask = decodePngBase64ToSoftCanvas(exportedWood.mask_png_base64);
      assert.equal(decodedPlacedMask.width, 64);
      assert.equal(decodedPlacedMask.height, 64);
      for (let y = 0; y < 64; y += 1) {
        for (let x = 0; x < 64; x += 1) {
          const tag = placedLayer.semanticMask.get(x, y);
          const pPx = getPixel(decodedPlacedMask, x, y);
          const wPx = getPixel(decodedWoodMask, x, y);
          assert.deepEqual(
            pPx,
            tag === placedMat.maskIndex ? [255, 255, 255, 255] : [0, 0, 0, 0],
            `Exported placed mask mismatch at (${x},${y})`
          );
          assert.deepEqual(
            wPx,
            tag === woodMat.maskIndex ? [255, 255, 255, 255] : [0, 0, 0, 0],
            `Exported wood mask mismatch at (${x},${y})`
          );
        }
      }

      // Still ZERO automatic generation while Auto is off!
      autoPreview.tick({ reason: 'interval' });
      assert.equal(generateCalls.length, 0);

      // Turning Auto ON dispatches with the placed object's ID, prompt, and mask in standard format!
      engine.setLayerAutoPreview(placedLayer.id, true);
      const tickOn = autoPreview.tick({ reason: 'interval' });
      await Promise.all(tickOn.promises);
      assert.equal(generateCalls.length, 1);
      const sentPlaced = generateCalls[0].materials.find((m) => m.id === placedMat.id);
      assert.ok(sentPlaced);
      assert.equal(sentPlaced.prompt, 'emerald glass potion bottle, aged paper label, cork stopper');
      assert.equal(sentPlaced.mask_png_base64, exportedPlaced.mask_png_base64);
    } finally {
      autoPreview.destroy();
      conn.destroy();
    }
  });
});

test('Issue #227 (3): Atomic 1-step Undo/Redo restores exact id & maskIndex, plus auto-save/reload and .assetink.json round-trip', async () => {
  let savedJson = null;
  let expectedMatId = null;
  let expectedMaskIndex = null;
  let expectedColor = null;
  let expectedLayerId = null;
  let expectedPixels = null;
  let expectedMask = null;

  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, layerStore, paletteStore, history } = app;
    const baseLayer = layerStore.getActiveLayer();
    // Ensure prev active material is mat_wood (index 0, NOT last item mat_metal!)
    engine.selectMaterial('mat_wood');
    assert.equal(paletteStore.activeMaterialId, 'mat_wood');
    const prevBrushColor = engine.brushColor;

    // Place multi-color potion
    const potion = makePotionBottleFixture(doc);
    assert.equal(engine.beginImagePlacement(potion, 'Potion').ok, true);
    win.dispatchKeyDown({ key: 'Enter' });

    const placedLayer = layerStore.getActiveLayer();
    const placedMat = paletteStore.getActiveMaterial();
    expectedMatId = placedMat.id;
    expectedMaskIndex = placedMat.maskIndex;
    expectedColor = placedMat.color;
    expectedLayerId = placedLayer.id;
    assert.equal(placedMat.name, 'Embedded Image');
    assert.equal(history.undoCount, 1);

    // Rename & set Material Prompt before Undo to verify metadata + exact id/maskIndex survive Undo -> Redo!
    engine.updateMaterial(placedMat.id, {
      name: '薬瓶',
      prompt: 'translucent emerald potion bottle with cork',
    });

    const placedPixelsBeforeUndo = cloneCanvasPixels(placedLayer.drawingCanvas);
    const placedMaskBeforeUndo = placedLayer.semanticMask.cloneData();

    // SINGLE 1-step Undo: resets reused empty layer (pixels, mask, name, rev=0) AND removes new Object Palette entry;
    // restores BOTH previous active layer AND previous active palette material!
    engine.undo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(layerStore.activeLayerId, baseLayer.id);
    const undoneLayer = layerStore.getLayer(expectedLayerId);
    assert.ok(undoneLayer);
    assert.equal(undoneLayer.name, 'Layer 2');
    assert.equal(undoneLayer.editRevision, 0);
    assert.equal(layerStore.isLayerEmptyUnused(undoneLayer, { checkPixels: true }), true);
    assert.equal(paletteStore.getMaterials().length, 2);
    assert.equal(paletteStore.getMaterial(expectedMatId), null);
    assert.equal(paletteStore.activeMaterialId, 'mat_wood', 'Undo must restore previous active material');
    assert.equal(engine.brushColor, prevBrushColor);
    assert.equal(doc.getElementById('material-list').querySelectorAll('.material-item').length, 2);

    // SINGLE 1-step Redo: restores placed layer, its mask, AND Object Palette entry with EXACT SAME id & maskIndex!
    engine.redo();
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(layerStore.activeLayerId, expectedLayerId);
    const restoredLayer = layerStore.getActiveLayer();
    const restoredMat = paletteStore.getActiveMaterial();
    assert.equal(restoredMat.id, expectedMatId, 'Redo must restore exact same material id');
    assert.equal(restoredMat.maskIndex, expectedMaskIndex, 'Redo must restore exact same maskIndex');
    assert.equal(restoredMat.name, '薬瓶');
    assert.equal(restoredMat.prompt, 'translucent emerald potion bottle with cork');
    assert.equal(restoredMat.color, expectedColor);
    assert.equal(engine.brushColor, expectedColor);
    assert.equal(countByteDiffs(cloneCanvasPixels(restoredLayer.drawingCanvas), placedPixelsBeforeUndo), 0);
    assert.equal(countByteDiffs(restoredLayer.semanticMask.data, placedMaskBeforeUndo), 0);
    assert.equal(doc.getElementById('material-list').querySelectorAll('.material-item').length, 3);

    // Follow-up brush stroke + 2x Undo + 2x Redo keeps placed material id/maskIndex & stroke aligned
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushSize(4);
    displayCanvas.dispatchEvent(makePointer('pointerdown', engine, 8, 8));
    displayCanvas.dispatchEvent(makePointer('pointerup', engine, 8, 8));
    assert.equal(restoredLayer.semanticMask.get(8, 8), expectedMaskIndex);
    const afterStrokePixels = cloneCanvasPixels(restoredLayer.drawingCanvas);
    const afterStrokeMask = restoredLayer.semanticMask.cloneData();

    engine.undo(); // undo stroke
    engine.undo(); // undo placement
    assert.equal(layerStore.getLayers().length, 10);
    assert.equal(layerStore.getLayer(expectedLayerId).editRevision, 0);
    assert.equal(paletteStore.getMaterial(expectedMatId), null);
    assert.equal(paletteStore.activeMaterialId, 'mat_wood');

    engine.redo(); // redo placement
    engine.redo(); // redo stroke
    assert.equal(paletteStore.activeMaterialId, expectedMatId);
    assert.equal(paletteStore.getActiveMaterial().maskIndex, expectedMaskIndex);
    assert.equal(countByteDiffs(cloneCanvasPixels(layerStore.getActiveLayer().drawingCanvas), afterStrokePixels), 0);
    assert.equal(countByteDiffs(layerStore.getActiveLayer().semanticMask.data, afterStrokeMask), 0);

    expectedPixels = afterStrokePixels;
    expectedMask = afterStrokeMask;

    // (a) Auto-save & reopen via ProjectSessionCoordinator + ProjectLibraryStore
    const libraryStore = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter(),
    });
    const coordinator = new ProjectSessionCoordinator({
      libraryStore,
      app,
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
      autoSaveEnabled: true,
      autoSaveDebounceMs: 10,
    });
    try {
      const created = await coordinator.createAndOpenProject({
        name: 'Potion Autosave',
        projectData: serializeProject(app),
      });
      assert.equal(created.ok, true);
      const projectId = created.project.id;

      // Place image inside the active auto-saved project, rename, and flush auto-save!
      const potionAuto = makePotionBottleFixture(doc);
      assert.equal(engine.beginImagePlacement(potionAuto, 'Potion Auto').ok, true);
      win.dispatchKeyDown({ key: 'Enter' });
      const autoLayer = layerStore.getActiveLayer();
      const autoMat = paletteStore.getActiveMaterial();
      engine.updateMaterial(autoMat.id, { name: '薬瓶', prompt: 'autosaved potion glass' });
      const autoPixels = cloneCanvasPixels(autoLayer.drawingCanvas);
      const autoMask = autoLayer.semanticMask.cloneData();
      assert.equal(coordinator.isDirty, true, 'Placement + rename must mark project dirty for auto-save');

      const flushRes = await coordinator.flushAutoSave();
      assert.equal(flushRes.ok, true);

      // Force-reload the auto-saved project from library storage -> verify identical layer, mask, and Object Palette entry!
      const reopenRes = await coordinator.requestSwitchProject(projectId, { forceReload: true });
      assert.equal(reopenRes.ok, true);
      const reloadedLayer = layerStore.getLayer(autoLayer.id);
      const reloadedMat = paletteStore.getMaterial(autoMat.id);
      assert.ok(reloadedLayer && reloadedMat);
      assert.equal(reloadedLayer.autoPreviewEnabled, false);
      assert.equal(reloadedMat.id, autoMat.id);
      assert.equal(reloadedMat.maskIndex, autoMat.maskIndex);
      assert.equal(reloadedMat.name, '薬瓶');
      assert.equal(reloadedMat.prompt, 'autosaved potion glass');
      assert.equal(countByteDiffs(cloneCanvasPixels(reloadedLayer.drawingCanvas), autoPixels), 0);
      assert.equal(countByteDiffs(reloadedLayer.semanticMask.data, autoMask), 0);
    } finally {
      coordinator.destroy();
    }

    // Restore original state & export .assetink.json for cross-instance reload verification
    engine.newDocument(64, 64);
    paletteStore.deserialize({
      version: 1,
      idSeq: 0,
      maskIndexSeq: 2,
      globalPrompt: '',
      negativePrompt: '',
      referenceImage: null,
      activeMaterialId: 'mat_wood',
      materials: [
        {
          id: 'mat_wood',
          maskIndex: 1,
          name: 'Wood Handle',
          prompt: 'warm carved cedar wood handle',
          color: '#8B5A2B',
          paletteColors: ['#8B5A2B'],
          opacity: 1.0,
        },
        {
          id: 'mat_metal',
          maskIndex: 2,
          name: 'Metal Ornament',
          prompt: 'brushed silver metal ornament',
          color: '#B0B8C1',
          paletteColors: ['#B0B8C1'],
          opacity: 1.0,
        },
      ],
    });
    const potionJson = makePotionBottleFixture(doc);
    assert.equal(engine.beginImagePlacement(potionJson, 'Potion Export').ok, true);
    win.dispatchKeyDown({ key: 'Enter' });
    const exportLayer = layerStore.getActiveLayer();
    const exportMat = paletteStore.getActiveMaterial();
    engine.updateMaterial(exportMat.id, { name: '薬瓶', prompt: 'exported potion bottle' });
    expectedLayerId = exportLayer.id;
    expectedMatId = exportMat.id;
    expectedMaskIndex = exportMat.maskIndex;
    expectedColor = exportMat.color;
    expectedPixels = cloneCanvasPixels(exportLayer.drawingCanvas);
    expectedMask = exportLayer.semanticMask.cloneData();
    savedJson = serializeProjectToJson(app);
  });

  // (b) Reload .assetink.json into a completely fresh app instance
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app }) => {
    const loadRes = await loadProjectIntoApp(app, savedJson, {
      decodePng: async (b64) => decodePngBase64ToSoftCanvas(b64),
    });
    assert.equal(loadRes.ok, true);
    const reloadedLayer = app.layerStore.getLayer(expectedLayerId);
    const reloadedMat = app.paletteStore.getMaterial(expectedMatId);
    assert.ok(reloadedLayer && reloadedMat);
    assert.equal(reloadedLayer.autoPreviewEnabled, false);
    assert.equal(reloadedMat.id, expectedMatId);
    assert.equal(reloadedMat.maskIndex, expectedMaskIndex);
    assert.equal(reloadedMat.name, '薬瓶');
    assert.equal(reloadedMat.prompt, 'exported potion bottle');
    assert.equal(reloadedMat.color, expectedColor);
    assert.equal(app.paletteStore.activeMaterialId, expectedMatId);
    assert.equal(countByteDiffs(cloneCanvasPixels(reloadedLayer.drawingCanvas), expectedPixels), 0);
    assert.equal(countByteDiffs(reloadedLayer.semanticMask.data, expectedMask), 0);

    const apiPayload = app.layerStore.exportLayerApiInput(reloadedLayer.id);
    const apiMat = apiPayload.materials.find((m) => m.id === expectedMatId);
    assert.ok(apiMat);
    assert.equal(apiMat.name, '薬瓶');
    assert.equal(apiMat.prompt, 'exported potion bottle');
  });
});

test('Issue #227 (4): Zero partial state on cancel, all-transparent, out-of-bounds, load failure, 16-object limit, and 10-layer limit', async () => {
  await withTransformStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win }) => {
    const { engine, layerStore, paletteStore, lassoTool, history } = app;
    const baseLayer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');
    paintRectWithMaterial(baseLayer, 4, 4, 20, 20, '#8B5A2B', woodMat.maskIndex);
    layerStore.incrementEditRevision(baseLayer.id);
    lassoTool.setRect({ x: 4, y: 4, width: 20, height: 20 });

    const captureBaseline = () => ({
      layerIds: layerStore.getLayers().map((l) => l.id),
      activeLayerId: layerStore.activeLayerId,
      basePixels: cloneCanvasPixels(baseLayer.drawingCanvas),
      baseMask: baseLayer.semanticMask.cloneData(),
      materials: paletteStore.getMaterials().map((m) => ({
        id: m.id,
        maskIndex: m.maskIndex,
        name: m.name,
        color: m.color,
      })),
      activeMaterialId: paletteStore.activeMaterialId,
      selBounds: { ...lassoTool.getState().maskBounds },
      undoCount: history.undoCount,
      redoCount: history.redoCount,
    });

    const assertMatchesBaseline = (snap, context) => {
      assert.deepEqual(
        layerStore.getLayers().map((l) => l.id),
        snap.layerIds,
        `${context}: layer list must be unchanged`
      );
      assert.equal(layerStore.activeLayerId, snap.activeLayerId, `${context}: active layer unchanged`);
      assert.equal(countByteDiffs(cloneCanvasPixels(baseLayer.drawingCanvas), snap.basePixels), 0, `${context}: pixels unchanged`);
      assert.equal(countByteDiffs(baseLayer.semanticMask.data, snap.baseMask), 0, `${context}: semanticMask unchanged`);
      assert.deepEqual(
        paletteStore.getMaterials().map((m) => ({
          id: m.id,
          maskIndex: m.maskIndex,
          name: m.name,
          color: m.color,
        })),
        snap.materials,
        `${context}: palette materials must be unchanged`
      );
      assert.equal(paletteStore.activeMaterialId, snap.activeMaterialId, `${context}: active material unchanged`);
      assert.deepEqual(lassoTool.getState().maskBounds, snap.selBounds, `${context}: selection unchanged`);
      assert.equal(history.undoCount, snap.undoCount, `${context}: undoCount unchanged`);
      assert.equal(history.redoCount, snap.redoCount, `${context}: redoCount unchanged`);
    };

    const baseline = captureBaseline();

    // (a) Before commit & Cancel via Escape
    assert.equal(engine.beginImagePlacement(makePotionBottleFixture(doc), 'CancelEsc').ok, true);
    assertMatchesBaseline(baseline, 'before commit');
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(engine.hasActiveTransform(), false);
    assertMatchesBaseline(baseline, 'cancel via Escape');

    // (b) Cancel via Cancel button (#btn-transform-cancel)
    assert.equal(engine.beginImagePlacement(makePotionBottleFixture(doc), 'CancelBtn').ok, true);
    doc.getElementById('btn-transform-cancel').click();
    assert.equal(engine.hasActiveTransform(), false);
    assertMatchesBaseline(baseline, 'cancel via Cancel button');

    // (c) All-transparent image (0 visible pixels) -> empty_image, zero partial state
    const emptyImg = doc.createElement('canvas');
    emptyImg.width = 24;
    emptyImg.height = 24;
    assert.equal(engine.beginImagePlacement(emptyImg, 'Empty').ok, true);
    const emptyRes = engine.commitTransform();
    assert.equal(emptyRes.ok, false);
    assert.equal(emptyRes.reason, 'empty_image');
    assert.equal(doc.getElementById('place-image-error').hidden, false);
    assertMatchesBaseline(baseline, 'all-transparent image');

    // (d) Completely out-of-bounds transform/crop (0 visible pixels inside 64x64 canvas)
    assert.equal(engine.beginImagePlacement(makePotionBottleFixture(doc), 'OffCanvas').ok, true);
    engine.updateTransform({ deltaX: 200, deltaY: 200 });
    const oobRes = engine.commitTransform();
    assert.equal(oobRes.ok, false);
    assert.equal(oobRes.reason, 'empty_image');
    assert.equal(doc.getElementById('place-image-error').hidden, false);
    assertMatchesBaseline(baseline, 'out-of-bounds crop');

    // (e) Load failure (unsupported MIME type + createImageBitmap failure)
    const fileInput = doc.getElementById('place-image-file');
    fileInput.files = [{ type: 'image/gif', name: 'bad.gif' }];
    fileInput.dispatchEvent({ type: 'change', target: fileInput });
    assert.equal(doc.getElementById('place-image-error').hidden, false);
    assertMatchesBaseline(baseline, 'unsupported image MIME type');

    // (f) Object Palette 16-object limit: mid-placement overflow at commit AND beginImagePlacement block
    while (paletteStore.getMaterials().length < paletteStore.maxMaterials - 1) {
      engine.addMaterial({ name: `Extra ${paletteStore.getMaterials().length + 1}`, color: '#334155' }, { select: false });
    }
    engine.selectMaterial('mat_wood');
    assert.equal(paletteStore.getMaterials().length, 15);
    assert.equal(doc.getElementById('btn-place-image').disabled, false);

    // Start placement at 15/16, then fill 16th slot while placement frame is open, then try to commit!
    assert.equal(engine.beginImagePlacement(makePotionBottleFixture(doc), 'MidLimit').ok, true);
    assert.equal(
      engine.addMaterial({ name: 'Slot 16', color: '#475569' }, { select: false }).ok,
      true
    );
    assert.equal(paletteStore.getMaterials().length, 16);
    const baselineAt16 = captureBaseline();
    const midLimitRes = engine.commitTransform();
    assert.equal(midLimitRes.ok, false);
    assert.equal(midLimitRes.reason, 'max_materials_reached');
    assert.equal(doc.getElementById('place-image-error').hidden, false);
    assert.match(doc.getElementById('place-image-error').textContent, /Object palette limit reached/);
    assertMatchesBaseline(baselineAt16, '16-object limit hit at commit');

    // At 16/16: button disabled with tooltip hint & beginImagePlacement rejects immediately
    const placeBtn = doc.getElementById('btn-place-image');
    assert.equal(placeBtn.disabled, true);
    assert.equal(placeBtn.getAttribute('data-tooltip-disabled-desc'), 'Object palette limit reached');
    const beginLimitRes = engine.beginImagePlacement(makePotionBottleFixture(doc), 'AtLimit');
    assert.equal(beginLimitRes.ok, false);
    assert.equal(beginLimitRes.reason, 'max_materials_reached');
    assertMatchesBaseline(baselineAt16, '16-object limit hit at begin');

    // Delete 1 material -> button re-enables cleanly!
    const lastMatId = paletteStore.getMaterials()[paletteStore.getMaterials().length - 1].id;
    engine.deleteMaterial(lastMatId);
    assert.equal(paletteStore.getMaterials().length, 15);
    assert.equal(placeBtn.disabled, false);

    // (g) Layer 10-layer limit (with palette below 16): all 10 layers populated -> zero partial layer AND zero partial object!
    for (const l of layerStore.getLayers()) {
      if (l.editRevision === 0) {
        paintRectWithMaterial(l, 2, 2, 4, 4, '#8B5A2B', woodMat.maskIndex);
        layerStore.incrementEditRevision(l.id);
      }
    }
    engine.setActiveLayer(baseLayer.id);
    engine.selectMaterial('mat_wood');
    const baselineAt10Layers = captureBaseline();
    assert.equal(placeBtn.disabled, true);
    assert.equal(placeBtn.getAttribute('data-tooltip-disabled-desc'), 'Layer limit reached');
    const layerLimitRes = engine.beginImagePlacement(makePotionBottleFixture(doc), 'LayerLimit');
    assert.equal(layerLimitRes.ok, false);
    assert.equal(layerLimitRes.reason, 'max_layers_reached');
    assertMatchesBaseline(baselineAt10Layers, '10-layer limit');
  });
});
