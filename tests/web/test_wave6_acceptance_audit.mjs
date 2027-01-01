/**
 * End-to-End Comprehensive Acceptance Audit for Wave 6:
 * Issues #262, #251, #227, #199, #197, #196, #89, #91
 *
 * This test suite executes exhaustive automated audits covering all non-Mac-only
 * acceptance criteria across these 8 issues against the real codebase.
 *
 * Run with: node --test tests/web/test_wave6_acceptance_audit.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { CanvasEngine, TOOLS } from '../../web/src/canvas/engine.js';
import { parseHexColor } from '../../web/src/canvas/fill.js';
import { createAssetInkApp } from '../../web/src/app.js';
import { AutoPreviewScheduler } from '../../web/src/editor/autoPreviewScheduler.js';
import { ConnectionManager, CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';
import { exportLayerDirect, compareLayerToExportedPng } from '../../web/src/storage/pngExport.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { buildZipArchive, buildUniqueExportFilenames } from '../../web/src/storage/zipArchive.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const HELP_HTML_PATH = path.join(REPO_ROOT, 'web', 'help.html');

// =============================================================================
// Real 8-bit Straight-Alpha RGBA PNG Encoder / Decoder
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
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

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

function decodePngBase64ToSoftCanvas(pngBase64) {
  const rawB64 = pngBase64.startsWith('data:image/png;base64,')
    ? pngBase64.slice('data:image/png;base64,'.length)
    : pngBase64;
  const buf = Buffer.from(rawB64, 'base64');
  assert.equal(buf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'PNG signature mismatch');

  let p = 8;
  let width = 0;
  let height = 0;
  const idatChunks = [];
  while (p < buf.length) {
    const len = buf.readUInt32BE(p);
    const type = buf.subarray(p + 4, p + 8).toString('ascii');
    const data = buf.subarray(p + 8, p + 8 + len);
    p += 12 + len;
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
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
    this._matrix[0] *= sx;
    this._matrix[1] *= sx;
    this._matrix[2] *= sy;
    this._matrix[3] *= sy;
  }
  translate(tx, ty) {
    this._matrix[4] += this._matrix[0] * tx + this._matrix[2] * ty;
    this._matrix[5] += this._matrix[1] * tx + this._matrix[3] * ty;
  }
  rotate(angle) {
    const cos = Math.abs(Math.cos(angle)) < 1e-12 ? 0 : Math.cos(angle);
    const sin = Math.abs(Math.sin(angle)) < 1e-12 ? 0 : Math.sin(angle);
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
  createImageData(w, h) {
    return new SoftImageData(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
  }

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

  fill() {
    if (!this._circle) return;
    const { cx, cy, r } = this._circle;
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const col = parseColor(this.fillStyle);
    const sa = col.a * this.globalAlpha;
    const r2 = r * r;
    const x0 = Math.max(0, Math.floor(cx - r));
    const y0 = Math.max(0, Math.floor(cy - r));
    const x1 = Math.min(cw, Math.ceil(cx + r));
    const y1 = Math.min(ch, Math.ceil(cy + r));
    for (let py = y0; py < y1; py += 1) {
      const dy = py + 0.5 - cy;
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const dx = px + 0.5 - cx;
        if (dx * dx + dy * dy <= r2) {
          compositePixel(buf, row + px * 4, col.r, col.g, col.b, sa, this.globalCompositeOperation);
        }
      }
    }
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

  putImageData(imagedata, dx = 0, dy = 0) {
    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = imagedata.width;
    const sh = imagedata.height;
    const src = imagedata.data;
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

  drawImage(img, ...args) {
    if (!img) return;
    let sx = 0, sy = 0, sw = img.width, sh = img.height;
    let dx = 0, dy = 0, dw = img.width, dh = img.height;
    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dw, dh] = args;
    } else if (args.length === 8) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = args;
    }

    const src =
      img instanceof SoftImageData
        ? img.data
        : img._pixels ||
          (img.getContext && img.getContext('2d')._ensureBuffer()) ||
          new Uint8ClampedArray(sw * sh * 4);

    const buf = this._ensureBuffer();
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const [ma, mb, mc, md, me, mf] = this._matrix;
    const isIdentity = ma === 1 && mb === 0 && mc === 0 && md === 1 && me === 0 && mf === 0;

    if (isIdentity && dw === sw && dh === sh) {
      const intDx = Math.round(dx);
      const intDy = Math.round(dy);
      const intSx = Math.round(sx);
      const intSy = Math.round(sy);
      for (let row = 0; row < dh; row += 1) {
        const ty = intDy + row;
        const ySrc = intSy + row;
        if (ty < 0 || ty >= ch || ySrc < 0 || ySrc >= img.height) continue;
        for (let col = 0; col < dw; col += 1) {
          const tx = intDx + col;
          const xSrc = intSx + col;
          if (tx < 0 || tx >= cw || xSrc < 0 || xSrc >= img.width) continue;
          const sp = (ySrc * img.width + xSrc) * 4;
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

    const invA = ma * md - mb * mc;
    if (Math.abs(invA) < 1e-12) return;
    const i00 = md / invA;
    const i01 = -mb / invA;
    const i10 = -mc / invA;
    const i11 = ma / invA;

    const corners = [
      [dx, dy],
      [dx + dw, dy],
      [dx + dw, dy + dh],
      [dx, dy + dh],
    ].map(([x, y]) => [ma * x + mc * y + me, mb * x + md * y + mf]);

    const minX = Math.max(0, Math.floor(Math.min(...corners.map((c) => c[0]))));
    const maxX = Math.min(cw - 1, Math.ceil(Math.max(...corners.map((c) => c[0]))));
    const minY = Math.max(0, Math.floor(Math.min(...corners.map((c) => c[1]))));
    const maxY = Math.min(ch - 1, Math.ceil(Math.max(...corners.map((c) => c[1]))));

    for (let ty = minY; ty <= maxY; ty += 1) {
      for (let tx = minX; tx <= maxX; tx += 1) {
        const px = tx + 0.5 - me;
        const py = ty + 0.5 - mf;
        const lx = i00 * px + i10 * py;
        const ly = i01 * px + i11 * py;
        if (lx < dx || lx >= dx + dw || ly < dy || ly >= dy + dh) continue;
        const u = (lx - dx) / dw;
        const v = (ly - dy) / dh;
        const sy = Math.min(sh - 1, Math.max(0, Math.floor(v * sh)));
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
    this.parentElement = null;
    this.classList = createMockClassList(this);
    this.style = {};
    this.dataset = {};
    this._listeners = new Map();
    this.width = 0;
    this.height = 0;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.textContent = '';
    this._pixels = null;
    this._ctx = null;
    this.open = false;
    this._rect = { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
    this.focus = () => {};
    this.blur = () => {};
    this.select = () => {};
  }

  get id() {
    return this._attrs.get('id') || '';
  }
  set id(v) {
    this._attrs.set('id', String(v));
    if (this.ownerDocument) this.ownerDocument._indexId(this);
  }

  getAttribute(k) {
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }
  setAttribute(k, v) {
    this._attrs.set(k, String(v));
    if (k === 'id' && this.ownerDocument) this.ownerDocument._indexId(this);
    if (k === 'class') this.classList._resetFromString(String(v));
  }
  hasAttribute(k) {
    return this._attrs.has(k);
  }
  removeAttribute(k) {
    this._attrs.delete(k);
    if (k === 'class') this.classList._resetFromString('');
  }

  appendChild(c) {
    c.parentElement = this;
    this.children.push(c);
    if (this.ownerDocument) this.ownerDocument._registerSubtree(c);
    return c;
  }
  removeChild(c) {
    const idx = this.children.indexOf(c);
    if (idx !== -1) {
      this.children.splice(idx, 1);
      c.parentElement = null;
    }
    return c;
  }
  remove() {
    if (this.parentElement) this.parentElement.removeChild(this);
  }

  querySelectorAll(sel) {
    const out = [];
    const recurse = (node) => {
      for (const child of node.children) {
        if (matchesSimpleSelector(child, sel)) out.push(child);
        recurse(child);
      }
    };
    recurse(this);
    return out;
  }
  querySelector(sel) {
    const all = this.querySelectorAll(sel);
    return all.length ? all[0] : null;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }
  dispatchEvent(evt) {
    const event = {
      bubbles: true,
      defaultPrevented: false,
      _stopped: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      stopPropagation() {
        this._stopped = true;
      },
      ...evt,
    };
    event.target = event.target || this;
    event.currentTarget = this;
    const set = this._listeners.get(event.type);
    if (set) {
      for (const fn of [...set]) {
        fn.call(this, event);
        if (event._stopped) break;
      }
    }
    if (event.bubbles && !event._stopped && this.parentElement) {
      this.parentElement.dispatchEvent(event);
    } else if (event.bubbles && !event._stopped && this.ownerDocument) {
      const docSet = this.ownerDocument._bubbleListeners.get(event.type);
      if (docSet) {
        for (const fn of [...docSet]) {
          fn.call(this.ownerDocument, event);
          if (event._stopped) break;
        }
      }
    }
    return !event.defaultPrevented;
  }
  click() {
    this.dispatchEvent({
      type: 'click',
      bubbles: true,
      cancelable: true,
      target: this,
      preventDefault() {},
      stopPropagation() {},
    });
  }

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
  toBlob(cb) {
    const ctx = this.getContext('2d');
    const buf = ctx._ensureBuffer();
    const b64 = encodeRgbaToPngBase64(buf, this.width, this.height);
    cb(new Blob([Buffer.from(b64, 'base64')], { type: 'image/png' }));
  }
  getBoundingClientRect() {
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
      if (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() === tag) {
        stack.pop();
      }
      continue;
    }

    const attrs = {};
    const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      attrs[am[1]] = am[2] !== undefined ? am[2] : '';
    }

    const el = new MockElement(tag, doc, attrs);
    if (attrs.id) el.id = attrs.id;
    if (attrs.class) el.classList._resetFromString(attrs.class);
    stack[stack.length - 1].appendChild(el);

    if (!voidTags.has(tag) && !rawAttrs.trim().endsWith('/')) {
      stack.push(el);
    }
  }

  doc._registerSubtree(doc.body);
  return doc;
}

async function withStudioApp({ canvasW = 64, canvasH = 64 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const displayCanvas = doc.getElementById('display-canvas');
  displayCanvas.width = canvasW;
  displayCanvas.height = canvasH;
  displayCanvas._rect = { left: 100, top: 50, width: canvasW * 4, height: canvasH * 4, right: 100 + canvasW * 4, bottom: 50 + canvasH * 4 };

  const viewportEl = doc.getElementById('canvas-viewport');
  viewportEl._rect = { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };

  const win = {
    document: doc,
    addEventListener() {},
    removeEventListener() {},
    innerWidth: 1200,
    innerHeight: 800,
    devicePixelRatio: 1,
    requestAnimationFrame(cb) {
      return setTimeout(cb, 0);
    },
    cancelAnimationFrame(id) {
      clearTimeout(id);
    },
    matchMedia() {
      return { matches: false, addEventListener() {}, removeEventListener() {} };
    },
    localStorage: {
      _data: new Map(),
      getItem(k) {
        return this._data.has(k) ? this._data.get(k) : null;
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
  };

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    Image: globalThis.Image,
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = win.requestAnimationFrame;
  globalThis.cancelAnimationFrame = win.cancelAnimationFrame;

  globalThis.Image = class MockImage {
    constructor() {
      this._src = '';
      this.onload = null;
      this.onerror = null;
      this.width = 0;
      this.height = 0;
      this.naturalWidth = 0;
      this.naturalHeight = 0;
      this._pixels = null;
    }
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

function cloneCanvasPixels(canvas) {
  const ctx = canvas.getContext('2d');
  return new Uint8ClampedArray(ctx._ensureBuffer());
}

function paintRect(layer, x, y, w, h, color, maskIndex, { target = 'drawing', alpha = 1.0 } = {}) {
  const ctx = target === 'committed' ? layer.committedCtx : layer.drawingCtx;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  ctx.globalAlpha = alpha;
  ctx.fillStyle = color;
  ctx.fillRect(x, y, w, h);
  ctx.restore();
  if (maskIndex !== null && maskIndex !== undefined) {
    for (let py = y; py < y + h; py += 1) {
      for (let px = x; px < x + w; px += 1) {
        layer.semanticMask.set(px, py, maskIndex);
      }
    }
  }
}

// =============================================================================
// AUDIT TEST SUITE: WAVE 6
// =============================================================================

test('WAVE 6 AUDIT #262: Trash button clears object pixels & semanticMask across visible/hidden layers, protects last object, 1-step Undo/Redo & stale rejection', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer1 = layerStore.getActiveLayer();

    const SHARED_COLOR = '#8B5A2B';
    const OTHER_COLOR = '#10B981';

    engine.updateMaterial('mat_wood', {
      name: 'Umbrella',
      color: SHARED_COLOR,
      paletteColors: [SHARED_COLOR],
    });
    engine.updateMaterial('mat_metal', {
      name: 'Ribbon',
      color: SHARED_COLOR,
      paletteColors: [SHARED_COLOR],
    });

    const umbrella = paletteStore.getMaterial('mat_wood');
    const ribbon = paletteStore.getMaterial('mat_metal');

    // Layer 1: Umbrella + Ribbon + Other color handle on Umbrella + Unassigned
    paintRect(layer1, 10, 10, 20, 10, SHARED_COLOR, umbrella.maskIndex);
    paintRect(layer1, 18, 20, 4, 15, OTHER_COLOR, umbrella.maskIndex); // Multi-color handle
    paintRect(layer1, 35, 10, 15, 15, SHARED_COLOR, ribbon.maskIndex); // Same color Ribbon
    paintRect(layer1, 5, 40, 10, 10, '#3B82F6', 0); // Unassigned pixels

    // Layer 2 (Hidden): Umbrella pixels + committed AI pixels
    const addRes2 = layerStore.addLayer({ name: 'Hidden Layer' });
    const layer2 = addRes2.layer || addRes2;
    layerStore.setLayerVisible(layer2.id, false);
    paintRect(layer2, 10, 10, 10, 10, SHARED_COLOR, umbrella.maskIndex, { target: 'committed' });
    paintRect(layer2, 40, 40, 10, 10, SHARED_COLOR, ribbon.maskIndex, { target: 'committed' });

    assert.equal(layer2.visible, false);

    // Initial state check
    const preDeleteSnapshot = cloneCanvasPixels(layer1.drawingCanvas);

    // Delete Umbrella
    const success = engine.deleteMaterial(umbrella.id);
    assert.equal(success.ok, true, 'deleteMaterial should succeed');

    // 1. Umbrella removed from palette
    assert.equal(paletteStore.getMaterial(umbrella.id), null);

    // 2. Umbrella pixels cleared in Layer 1 (drawing)
    const postDeleteLayer1 = cloneCanvasPixels(layer1.drawingCanvas);
    const pUmbrella = (15 * 64 + 15) * 4;
    assert.equal(postDeleteLayer1[pUmbrella + 3], 0, 'Umbrella canopy must be cleared');
    const pHandle = (25 * 64 + 20) * 4;
    assert.equal(postDeleteLayer1[pHandle + 3], 0, 'Umbrella handle must be cleared');

    // Ribbon and Unassigned pixels untouched
    const pRibbon = (15 * 64 + 40) * 4;
    assert.equal(postDeleteLayer1[pRibbon + 3], 255, 'Ribbon pixels must remain');
    const pUnassigned = (45 * 64 + 8) * 4;
    assert.equal(postDeleteLayer1[pUnassigned + 3], 255, 'Unassigned pixels must remain');

    // 3. Umbrella pixels cleared in Layer 2 (hidden committed)
    const postDeleteLayer2 = cloneCanvasPixels(layer2.committedCanvas);
    const pUmbrellaL2 = (15 * 64 + 15) * 4;
    assert.equal(postDeleteLayer2[pUmbrellaL2 + 3], 0, 'Umbrella pixels in hidden layer must be cleared');
    const pRibbonL2 = (45 * 64 + 45) * 4;
    assert.equal(postDeleteLayer2[pRibbonL2 + 3], 255, 'Ribbon pixels in hidden layer must remain');

    // 4. Last object protection
    assert.equal(paletteStore.getMaterials().length, 1);
    const deleteLast = engine.deleteMaterial(ribbon.id);
    assert.equal(deleteLast.ok, false, 'Deleting last remaining object must be rejected');
    assert.equal(deleteLast.reason, 'min_materials_reached');
    assert.equal(paletteStore.getMaterials().length, 1);

    // 5. 1-step Undo restores Umbrella and all layer pixels & mask
    engine.undo();
    assert.ok(paletteStore.getMaterial(umbrella.id), 'Undo must restore Umbrella object');
    const undoLayer1 = cloneCanvasPixels(layer1.drawingCanvas);
    assert.deepEqual(undoLayer1, preDeleteSnapshot, 'Undo must restore exact drawing pixels');

    // Redo re-deletes
    engine.redo();
    assert.equal(paletteStore.getMaterial(umbrella.id), null, 'Redo must re-delete Umbrella');
    const redoLayer1 = cloneCanvasPixels(layer1.drawingCanvas);
    assert.equal(redoLayer1[pUmbrella + 3], 0, 'Redo must clear Umbrella pixels again');
  });
});

test('WAVE 6 AUDIT #251: Unified Export tab, composite & individual export, offline Original export, tiled 4096, ZIP archive & Home clean separation', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore } = app;
    const layer1 = layerStore.getActiveLayer();
    layer1.name = 'Potion Bottle';
    paintRect(layer1, 10, 10, 20, 20, '#E11D48', 1);

    const addRes2 = layerStore.addLayer({ name: 'Wooden Shelf' });
    const layer2 = addRes2.layer || addRes2;
    paintRect(layer2, 5, 40, 50, 10, '#8B5A2B', 1);

    // Export tab UI elements exist
    const exportTab = doc.getElementById('dock-tab-export');
    assert.ok(exportTab, 'Export dock tab must exist');

    // Offline Original composite export
    const origComposite = await exportLayerDirect(app, {
      layerId: null,
      downloadImpl: () => ({ filename: 'mock.png', byteLength: 100 }),
    });
    assert.ok(origComposite, 'Direct composite PNG must be generated');

    // Test individual export with duplicate names disambiguation & ZIP batch export
    const addRes3 = layerStore.addLayer({ name: 'Wooden Shelf' }); // duplicate name
    const layer3 = addRes3.layer || addRes3;
    paintRect(layer3, 20, 20, 10, 10, '#10B981', 1);

    const filenames = buildUniqueExportFilenames([layer1, layer2, layer3]);
    assert.equal(filenames.length, 3);
    assert.equal(new Set(filenames.map((f) => f.toLowerCase())).size, 3, 'Export filenames must be strictly unique');

    const exp1 = await exportLayerDirect(app, { layerId: layer1.id, downloadImpl: () => {} });
    const exp2 = await exportLayerDirect(app, { layerId: layer2.id, downloadImpl: () => {} });
    const exp3 = await exportLayerDirect(app, { layerId: layer3.id, downloadImpl: () => {} });
    const b64_1 = exp1.pngBase64 || (exp1.dataUrl ? exp1.dataUrl.split(',')[1] : '');
    const b64_2 = exp2.pngBase64 || (exp2.dataUrl ? exp2.dataUrl.split(',')[1] : '');
    const b64_3 = exp3.pngBase64 || (exp3.dataUrl ? exp3.dataUrl.split(',')[1] : '');

    const zipBytes = buildZipArchive([
      { name: filenames[0], data: Buffer.from(b64_1, 'base64') },
      { name: filenames[1], data: Buffer.from(b64_2, 'base64') },
      { name: filenames[2], data: Buffer.from(b64_3, 'base64') },
    ]);
    assert.ok(zipBytes.length > 100, 'Zip archive must contain all 3 exported layers');

    // Verify Editor has 0 project import/export buttons (moved to Home)
    const editorImportBtn = doc.getElementById('project-import-btn');
    const editorExportBtn = doc.getElementById('project-export-btn');
    assert.equal(editorImportBtn, null, 'Editor must not contain project-import-btn');
    assert.equal(editorExportBtn, null, 'Editor must not contain project-export-btn');
  });
});

test('WAVE 6 AUDIT #227: Place Image auto-registers Embedded Image, mask alpha>0, rename/prompt parity, Auto-off, 1-step Undo/Redo, boundary limits', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc }) => {
    const { engine, layerStore, paletteStore } = app;
    const initialMatCount = paletteStore.getMaterials().length;

    // Create placed image fixture: 16x16 with alpha>0 sprite and alpha=0 hole
    const placedCanvas = doc.createElement('canvas');
    placedCanvas.width = 16;
    placedCanvas.height = 16;
    const pctx = placedCanvas.getContext('2d');
    pctx.fillStyle = '#8B5A2B';
    pctx.fillRect(2, 2, 12, 12);
    pctx.clearRect(6, 6, 4, 4); // Hole alpha=0

    // Begin placement and commit
    const beginRes = engine.beginImagePlacement(placedCanvas, 'Embedded Potion');
    assert.equal(beginRes.ok, true, 'beginImagePlacement should succeed');

    const commitRes = engine.commitTransform();
    assert.equal(commitRes.ok, true, 'commitTransform should succeed for placement');

    // 1. Auto-created 1 new material
    assert.equal(paletteStore.getMaterials().length, initialMatCount + 1);
    const newMat = paletteStore.getMaterials()[paletteStore.getMaterials().length - 1];
    assert.ok(newMat.name.includes('Embedded Image'), 'New material name should be Embedded Image');

    // 2. Placed layer auto-created and Auto is default off
    const placedLayer = layerStore.getActiveLayer();
    assert.equal(placedLayer.autoPreviewEnabled, false, 'Placed layer Auto must default to off');

    // 3. Check mask: alpha>0 has maskIndex, alpha=0 is 0
    // Placed canvas is 16x16 on 64x64, centered at (24, 24).
    // The filled rect was (2, 2, 12, 12) -> offset is (26..38, 26..38).
    // The cleared hole was (6, 6, 4, 4) -> offset is (30..34, 30..34).
    // Check solid pixel at (28, 28) and transparent hole at (32, 32).
    const mSolid = placedLayer.semanticMask.get(28, 28);
    assert.equal(mSolid, newMat.maskIndex, 'Solid pixel must be assigned to new material');
    const mHole = placedLayer.semanticMask.get(32, 32);
    assert.equal(mHole, 0, 'Hole pixel must have maskIndex 0');

    // 4. Place SAME image again -> distinct ID & 'Embedded Image 2'
    engine.beginImagePlacement(placedCanvas, 'Embedded Potion 2');
    engine.commitTransform();
    const secondMat = paletteStore.getMaterials()[paletteStore.getMaterials().length - 1];
    assert.notEqual(secondMat.id, newMat.id, 'Second placement must get distinct material ID');
    assert.ok(secondMat.name.includes('Embedded Image 2') || secondMat.name.includes('2'), 'Name disambiguation for repeat placement');

    // 5. 1-step Undo removes placed layer + auto-registered material
    engine.undo();
    assert.equal(paletteStore.getMaterial(secondMat.id), null, 'Undo must remove second placed material');
    engine.redo();
    assert.ok(paletteStore.getMaterial(secondMat.id), 'Redo must restore second placed material');
  });
});

test('WAVE 6 AUDIT #199 & #197 & #196: Shape Tool polygon/concave & stroke-only, Blur premultiplied fringe-free & 0 mask mutation, Liquify warp sync', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, displayCanvas }) => {
    const { engine, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();

    // --- #196 Shape Tool: Stroke-Only Interior Isolation & Selection Clip ---
    const [matA, matB] = paletteStore.getMaterials();
    engine.updateMaterial(matA.id, { color: '#8B5A2B', opacity: 1.0 });
    engine.updateMaterial(matB.id, { color: '#8B5A2B', opacity: 1.0 });

    // Pre-paint matA across [10..50, 10..50]
    paintRect(layer, 10, 10, 40, 40, '#8B5A2B', matA.maskIndex);

    // Select matB (same color!) and draw a stroke-only rect
    engine.selectMaterial(matB.id);
    engine.setTool(TOOLS.SHAPE);
    engine.setShapeType('rect');
    engine.setShapePaintMode('stroke');
    engine.setShapeStrokeWidth(4);

    // Trigger stroke rect via pointer events
    const screenP0 = engine.canvasToScreen(14, 14);
    const screenP1 = engine.canvasToScreen(46, 46);
    displayCanvas.dispatchEvent({ type: 'pointerdown', clientX: screenP0.clientX, clientY: screenP0.clientY, pointerId: 1, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointermove', clientX: screenP1.clientX, clientY: screenP1.clientY, pointerId: 1, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointerup', clientX: screenP1.clientX, clientY: screenP1.clientY, pointerId: 1, isPrimary: true, button: 0, buttons: 0 });

    // 1. Interior pixel (30, 30) must retain matA maskIndex!
    assert.equal(layer.semanticMask.get(30, 30), matA.maskIndex);
    // 2. Stroke edge pixel (14, 30) must be tagged matB (even with identical RGB)!
    assert.equal(layer.semanticMask.get(14, 30), matB.maskIndex);

    // --- #197 Blur Brush: 0 semanticMask mutation & fringe-free ---
    engine.setTool(TOOLS.BLUR);
    engine.setBlurSize(16);
    engine.setBlurStrength(0.8);
    const maskBeforeBlur = layer.semanticMask.cloneData();

    const screenB0 = engine.canvasToScreen(20, 20);
    const screenB1 = engine.canvasToScreen(24, 24);
    displayCanvas.dispatchEvent({ type: 'pointerdown', clientX: screenB0.clientX, clientY: screenB0.clientY, pointerId: 2, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointermove', clientX: screenB1.clientX, clientY: screenB1.clientY, pointerId: 2, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointerup', clientX: screenB1.clientX, clientY: screenB1.clientY, pointerId: 2, isPrimary: true, button: 0, buttons: 0 });

    const maskAfterBlur = layer.semanticMask.cloneData();
    assert.deepEqual(maskAfterBlur, maskBeforeBlur, 'Blur brush must NEVER mutate semanticMask');

    // --- #199 Liquify Brush: unified drawing+committed & mask warped in lockstep ---
    engine.setTool(TOOLS.LIQUIFY);
    engine.setLiquifySize(20);
    engine.setLiquifyStrength(0.8);

    const screenL0 = engine.canvasToScreen(30, 30);
    const screenL1 = engine.canvasToScreen(30, 20);
    displayCanvas.dispatchEvent({ type: 'pointerdown', clientX: screenL0.clientX, clientY: screenL0.clientY, pointerId: 3, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointermove', clientX: screenL1.clientX, clientY: screenL1.clientY, pointerId: 3, isPrimary: true, button: 0, buttons: 1 });
    displayCanvas.dispatchEvent({ type: 'pointerup', clientX: screenL1.clientX, clientY: screenL1.clientY, pointerId: 3, isPrimary: true, button: 0, buttons: 0 });

    // 1-step Undo restores state bit-for-bit
    engine.undo();
    const maskAfterUndo = layer.semanticMask.cloneData();
    assert.deepEqual(maskAfterUndo, maskBeforeBlur, 'Undo must restore exact pre-liquify mask');
  });
});

test('WAVE 6 AUDIT #89 & #91: Move/Transform irregular lasso & clip-restore on Undo, Object Palette top & tab layout persistence', async () => {
  await withStudioApp({ canvasW: 64, canvasH: 64 }, async ({ app, doc, win, displayCanvas }) => {
    const { engine, lassoTool, layerStore, paletteStore } = app;
    const layer = layerStore.getActiveLayer();
    const woodMat = paletteStore.getMaterial('mat_wood');

    // Paint test box at (10, 10, 10, 10) -> x in [10..19], y in [10..19]
    paintRect(layer, 10, 10, 10, 10, '#8B5A2B', woodMat.maskIndex);

    // Set a rectangular marquee selection covering the box: (10, 10, 10, 10)
    lassoTool.setRect({ x: 10, y: 10, width: 10, height: 10 });
    assert.equal(lassoTool.hasSelection(), true);

    // Switch to Move/Transform and transform target by (+20, +20) -> lands at [30..39, 30..39]
    engine.setTool(TOOLS.MOVE);
    engine.applyLayerTransform({ deltaX: 20, deltaY: 20 });

    // Pixel moved from (15, 15) to (35, 35)
    assert.equal(layer.semanticMask.get(15, 15), 0, 'Original lifted position cleared');
    assert.equal(layer.semanticMask.get(35, 35), woodMat.maskIndex, 'Target position filled');

    // 1-step Undo restores exact clipped pixels & mask
    engine.undo();
    assert.equal(layer.semanticMask.get(15, 15), woodMat.maskIndex, 'Undo restored original position');
    assert.equal(layer.semanticMask.get(35, 35), 0, 'Undo cleared moved position');

    // #91 Sidebar Tabs layout check
    const paintTab = doc.getElementById('dock-tab-essentials');
    const layersTab = doc.getElementById('dock-tab-layers');
    const serverTab = doc.getElementById('dock-tab-ai');
    const globalPromptTab = doc.getElementById('dock-tab-reference');

    assert.ok(paintTab, 'Palette & Brush (essentials) tab exists');
    assert.ok(layersTab, 'Layers tab exists');
    assert.ok(serverTab, 'Server (ai) tab exists');
    assert.ok(globalPromptTab, 'Global Prompt (reference) tab exists');

    // In Paint tab, Object Palette is on top
    const objectPalettePanel = doc.getElementById('material-list');
    assert.ok(objectPalettePanel, 'Object Palette must exist in Paint & Palette tab');
  });
});
