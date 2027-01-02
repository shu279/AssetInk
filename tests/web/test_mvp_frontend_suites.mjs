/**
 * Headless Node.js (v24+) execution harness for ALL 9 AssetInk browser test suites
 * in `web/tests/` PLUS live HTTP integration tests against real `server.mock_server`
 * and `server.gpu_server --backend stub` (Issues #3, #4, #5, #6, #10, #12, #13, #14, #15, #16).
 *
 * Suites executed unmodified via real ES module imports:
 *   1. web/tests/canvas.test.js   (#3 core canvas, pressure, pointer events, undo/redo)
 *   2. web/tests/layers.test.js   (#5 up to 10 layers, isolation, preview exclusion, stale discard)
 *   3. web/tests/materials.test.js (#6 same-color 2 materials, semantic mask lockstep, payload export)
 *   4. web/tests/editor.test.js   (#10 URL connect/switch, offline draw, errors, pause vs cancel + 5 Live)
 *   5. web/tests/autoPreview.test.js (#12 1/multi/10-layer 5s tick, >5s coalescing, stale, pause/resume + 2 Live)
 *   6. web/tests/manualFinish.test.js (#13 whole+lasso candidate, outside invariance, 1-step undo + 1 Live)
 *   7. web/tests/storage.test.js  (#14 save/reload parity, no preview/secret leak, offline load, corrupt files)
 *   8. web/tests/export.test.js   (#15 direct offline export, straight-alpha parity, regenerate-and-export)
 *   9. web/tests/e2e.test.js      (#16 integrated E2E journey + 1 Live)
 *
 * Plus dedicated real-HTTP integration checks against `server.gpu_server --backend stub`
 * for #4, #10, #12, #13, #14, and #15.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_mvp_frontend_suites.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import net from 'node:net';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Pure-Node Spec-Compliant 8-bit Straight-Alpha PNG Encoder & Decoder
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes, start = 0, length = bytes.length - start) {
  let c = 0xffffffff;
  const end = start + length;
  for (let i = start; i < end; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(buf, offset, value) {
  buf[offset] = (value >>> 24) & 0xff;
  buf[offset + 1] = (value >>> 16) & 0xff;
  buf[offset + 2] = (value >>> 8) & 0xff;
  buf[offset + 3] = value & 0xff;
}

function readU32BE(buf, offset) {
  return (
    ((buf[offset] << 24) |
      (buf[offset + 1] << 16) |
      (buf[offset + 2] << 8) |
      buf[offset + 3]) >>>
    0
  );
}

function makePngChunk(typeStr, dataBytes) {
  const out = new Uint8Array(12 + dataBytes.length);
  writeU32BE(out, 0, dataBytes.length);
  out[4] = typeStr.charCodeAt(0);
  out[5] = typeStr.charCodeAt(1);
  out[6] = typeStr.charCodeAt(2);
  out[7] = typeStr.charCodeAt(3);
  out.set(dataBytes, 8);
  const checksum = crc32(out, 4, 4 + dataBytes.length);
  writeU32BE(out, 8 + dataBytes.length, checksum);
  return out;
}

function encodeRgbaPng(rgba, width, height) {
  const ihdrData = new Uint8Array(13);
  writeU32BE(ihdrData, 0, width);
  writeU32BE(ihdrData, 4, height);
  ihdrData[8] = 8; // bit depth 8
  ihdrData[9] = 6; // color type 6 = RGBA
  ihdrData[10] = 0; // compression
  ihdrData[11] = 0; // filter
  ihdrData[12] = 0; // interlace

  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rowOut = y * (stride + 1);
    raw[rowOut] = 0; // filter type None
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOut + 1);
  }

  const compressed = zlib.deflateSync(raw, { level: 1 });
  const ihdr = makePngChunk('IHDR', ihdrData);
  const idat = makePngChunk('IDAT', compressed);
  const iend = makePngChunk('IEND', new Uint8Array(0));

  const total = PNG_SIG.length + ihdr.length + idat.length + iend.length;
  const out = new Uint8Array(total);
  let pos = 0;
  out.set(PNG_SIG, pos);
  pos += PNG_SIG.length;
  out.set(ihdr, pos);
  pos += ihdr.length;
  out.set(idat, pos);
  pos += idat.length;
  out.set(iend, pos);
  return out;
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePngToRgba(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.length < 45) {
    throw new Error('PNG too short');
  }
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('Invalid PNG signature');
  }

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  let hasIhdr = false;
  let hasIend = false;
  const idatChunks = [];
  let plte = null;
  let trns = null;

  while (offset < bytes.length) {
    if (offset + 12 > bytes.length) throw new Error('Truncated PNG chunk');
    const len = readU32BE(bytes, offset);
    if (offset + 12 + len > bytes.length) throw new Error('Truncated PNG chunk payload');
    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7]
    );
    const expectedCrc = readU32BE(bytes, offset + 8 + len);
    const actualCrc = crc32(bytes, offset + 4, 4 + len);
    if (expectedCrc !== actualCrc) {
      throw new Error(`PNG CRC32 mismatch in ${type}`);
    }
    const payload = bytes.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      if (len !== 13) throw new Error('Invalid IHDR length');
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
      bitDepth = payload[8];
      colorType = payload[9];
      const compression = payload[10];
      const filter = payload[11];
      interlace = payload[12];
      if (width <= 0 || height <= 0 || compression !== 0 || filter !== 0) {
        throw new Error('Invalid IHDR fields');
      }
      hasIhdr = true;
    } else if (type === 'PLTE') {
      plte = payload;
    } else if (type === 'tRNS') {
      trns = payload;
    } else if (type === 'IDAT') {
      idatChunks.push(payload);
    } else if (type === 'IEND') {
      hasIend = true;
      break;
    }
    offset += 12 + len;
  }

  if (!hasIhdr || !hasIend || idatChunks.length === 0) {
    throw new Error('Incomplete PNG chunks');
  }
  if (bitDepth !== 8 || interlace !== 0) {
    throw new Error(`Unsupported PNG bitDepth=${bitDepth} interlace=${interlace}`);
  }

  const totalIdat = idatChunks.reduce((acc, c) => acc + c.length, 0);
  const idatBuf = new Uint8Array(totalIdat);
  let p = 0;
  for (const c of idatChunks) {
    idatBuf.set(c, p);
    p += c.length;
  }

  const inflated = zlib.inflateSync(idatBuf);
  const bppMap = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) throw new Error(`Unsupported PNG colorType=${colorType}`);

  const stride = width * bpp;
  if (inflated.length < (stride + 1) * height) {
    throw new Error('Inflated PNG data shorter than expected');
  }

  const rawRows = new Uint8Array(stride * height);
  for (let y = 0; y < height; y += 1) {
    const filterType = inflated[y * (stride + 1)];
    const srcOff = y * (stride + 1) + 1;
    const dstOff = y * stride;
    const prevOff = (y - 1) * stride;

    for (let x = 0; x < stride; x += 1) {
      const filt = inflated[srcOff + x];
      const left = x >= bpp ? rawRows[dstOff + x - bpp] : 0;
      const up = y > 0 ? rawRows[prevOff + x] : 0;
      const upLeft = y > 0 && x >= bpp ? rawRows[prevOff + x - bpp] : 0;
      let val;
      if (filterType === 0) val = filt;
      else if (filterType === 1) val = (filt + left) & 0xff;
      else if (filterType === 2) val = (filt + up) & 0xff;
      else if (filterType === 3) val = (filt + ((left + up) >>> 1)) & 0xff;
      else if (filterType === 4) val = (filt + paethPredictor(left, up, upLeft)) & 0xff;
      else throw new Error(`Unknown PNG filter type ${filterType}`);
      rawRows[dstOff + x] = val;
    }
  }

  const rgba = new Uint8ClampedArray(width * height * 4);
  if (colorType === 6) {
    rgba.set(rawRows);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 3) {
      const k = i * 4;
      rgba[k] = rawRows[j];
      rgba[k + 1] = rawRows[j + 1];
      rgba[k + 2] = rawRows[j + 2];
      rgba[k + 3] = 255;
    }
  } else if (colorType === 0) {
    for (let i = 0; i < width * height; i += 1) {
      const g = rawRows[i];
      const k = i * 4;
      rgba[k] = g;
      rgba[k + 1] = g;
      rgba[k + 2] = g;
      rgba[k + 3] = 255;
    }
  } else if (colorType === 4) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 2) {
      const g = rawRows[j];
      const k = i * 4;
      rgba[k] = g;
      rgba[k + 1] = g;
      rgba[k + 2] = g;
      rgba[k + 3] = rawRows[j + 1];
    }
  } else if (colorType === 3) {
    if (!plte) throw new Error('Indexed PNG missing PLTE');
    for (let i = 0; i < width * height; i += 1) {
      const idx = rawRows[i];
      const k = i * 4;
      rgba[k] = plte[idx * 3] || 0;
      rgba[k + 1] = plte[idx * 3 + 1] || 0;
      rgba[k + 2] = plte[idx * 3 + 2] || 0;
      rgba[k + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  }

  return { width, height, pixels: rgba };
}

// =============================================================================
// 2. Faithful Software 2D RGBA Canvas (with Affine Transform, Clip, Polygon Fill,
//    Straight-Alpha Compositing, and Real PNG toDataURL/toBlob)
// =============================================================================

class SoftwareImageData {
  constructor(dataOrWidth, widthOrHeight, maybeHeight) {
    if (dataOrWidth instanceof Uint8ClampedArray) {
      this.data = dataOrWidth;
      this.width = widthOrHeight;
      this.height = maybeHeight;
    } else {
      this.width = dataOrWidth;
      this.height = widthOrHeight;
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
    }
  }
}

function parseColor(colorStr) {
  if (typeof colorStr !== 'string') return null;
  const s = colorStr.trim();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3) {
      return [
        parseInt(hex[0] + hex[0], 16),
        parseInt(hex[1] + hex[1], 16),
        parseInt(hex[2] + hex[2], 16),
        255,
      ];
    }
    if (hex.length === 6) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
        255,
      ];
    }
    if (hex.length === 8) {
      return [
        parseInt(hex.slice(0, 2), 16),
        parseInt(hex.slice(2, 4), 16),
        parseInt(hex.slice(4, 6), 16),
        parseInt(hex.slice(6, 8), 16),
      ];
    }
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    return [
      Math.max(0, Math.min(255, Math.round(Number(m[1])))),
      Math.max(0, Math.min(255, Math.round(Number(m[2])))),
      Math.max(0, Math.min(255, Math.round(Number(m[3])))),
      m[4] === undefined ? 255 : Math.max(0, Math.min(255, Math.round(Number(m[4]) * 255))),
    ];
  }
  return [0, 0, 0, 255];
}

function blendPixel(buf, idx, sr, sg, sb, sa, op) {
  if (op === 'copy') {
    if (sa <= 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
      buf[idx + 3] = 0;
    } else {
      buf[idx] = sr;
      buf[idx + 1] = sg;
      buf[idx + 2] = sb;
      buf[idx + 3] = sa;
    }
    return;
  }

  if (op === 'destination-in') {
    const outA = Math.round((buf[idx + 3] * sa) / 255);
    if (outA <= 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
      buf[idx + 3] = 0;
    } else {
      buf[idx + 3] = outA;
    }
    return;
  }

  if (op === 'source-in') {
    const outA = Math.round((sa * buf[idx + 3]) / 255);
    if (outA <= 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
      buf[idx + 3] = 0;
    } else {
      buf[idx] = sr;
      buf[idx + 1] = sg;
      buf[idx + 2] = sb;
      buf[idx + 3] = outA;
    }
    return;
  }

  if (sa <= 0) return;

  if (op === 'destination-out') {
    const outA = Math.round(buf[idx + 3] * (1 - sa / 255));
    buf[idx + 3] = outA;
    if (outA <= 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
      buf[idx + 3] = 0;
    }
    return;
  }

  // source-over (exact straight alpha)
  const dstAInt = buf[idx + 3];
  if (sa === 255 || dstAInt === 0) {
    buf[idx] = sr;
    buf[idx + 1] = sg;
    buf[idx + 2] = sb;
    buf[idx + 3] = sa;
    return;
  }

  const srcA = sa / 255;
  const dstA = dstAInt / 255;
  const outA = srcA + dstA * (1 - srcA);
  if (outA <= 0) {
    buf[idx] = 0;
    buf[idx + 1] = 0;
    buf[idx + 2] = 0;
    buf[idx + 3] = 0;
    return;
  }
  const invSrcA = 1 - srcA;
  buf[idx] = Math.round((sr * srcA + buf[idx] * dstA * invSrcA) / outA);
  buf[idx + 1] = Math.round((sg * srcA + buf[idx + 1] * dstA * invSrcA) / outA);
  buf[idx + 2] = Math.round((sb * srcA + buf[idx + 2] * dstA * invSrcA) / outA);
  buf[idx + 3] = Math.round(outA * 255);
}

class SoftwareContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.globalAlpha = 1.0;
    this.globalCompositeOperation = 'source-over';
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'butt';
    this.lineJoin = 'miter';
    this.imageSmoothingEnabled = true;
    this.shadowColor = 'transparent';
    this.shadowBlur = 0;
    this.shadowOffsetY = 0;
    // Axis-aligned affine transform [sx, 0, 0, sy, tx, ty]
    this._t = [1, 0, 0, 1, 0, 0];
    this._clip = null; // { x0, y0, x1, y1 } in backing pixel coordinates
    this._lineDash = [];
    this._stack = [];
    this._ops = [];
  }

  save() {
    this._stack.push({
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
      t: [...this._t],
      clip: this._clip ? { ...this._clip } : null,
      lineDash: [...this._lineDash],
    });
  }

  restore() {
    const prev = this._stack.pop();
    if (!prev) return;
    this.globalAlpha = prev.globalAlpha;
    this.globalCompositeOperation = prev.globalCompositeOperation;
    this.fillStyle = prev.fillStyle;
    this.strokeStyle = prev.strokeStyle;
    this.lineWidth = prev.lineWidth;
    this.lineCap = prev.lineCap;
    this.lineJoin = prev.lineJoin;
    this.imageSmoothingEnabled = prev.imageSmoothingEnabled;
    this._t = prev.t;
    this._clip = prev.clip;
    this._lineDash = prev.lineDash;
  }

  setTransform(a = 1, b = 0, c = 0, d = 1, e = 0, f = 0) {
    this._t = [a, b, c, d, e, f];
  }

  translate(tx, ty) {
    this._t[4] += this._t[0] * tx + this._t[2] * ty;
    this._t[5] += this._t[1] * tx + this._t[3] * ty;
  }

  scale(sx, sy) {
    this._t[0] *= sx;
    this._t[1] *= sx;
    this._t[2] *= sy;
    this._t[3] *= sy;
  }

  setLineDash(segments) {
    this._lineDash = Array.isArray(segments) ? [...segments] : [];
  }

  getLineDash() {
    return [...this._lineDash];
  }

  createLinearGradient() {
    return { _isGradient: true, addColorStop() {} };
  }

  createPattern() {
    return { _isPattern: true };
  }

  _tx(x) {
    return this._t[0] * x + this._t[4];
  }

  _ty(y) {
    return this._t[3] * y + this._t[5];
  }

  _getClipBounds() {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (!this._clip) return { x0: 0, y0: 0, x1: cw, y1: ch };
    return {
      x0: Math.max(0, this._clip.x0),
      y0: Math.max(0, this._clip.y0),
      x1: Math.min(cw, this._clip.x1),
      y1: Math.min(ch, this._clip.y1),
    };
  }

  clip() {
    for (let i = this._ops.length - 1; i >= 0; i -= 1) {
      const op = this._ops[i];
      if (op.type === 'rect') {
        const ax0 = this._tx(op.x);
        const ay0 = this._ty(op.y);
        const ax1 = this._tx(op.x + op.w);
        const ay1 = this._ty(op.y + op.h);
        const nx0 = Math.floor(Math.min(ax0, ax1));
        const ny0 = Math.floor(Math.min(ay0, ay1));
        const nx1 = Math.ceil(Math.max(ax0, ax1));
        const ny1 = Math.ceil(Math.max(ay0, ay1));
        if (this._clip) {
          this._clip = {
            x0: Math.max(this._clip.x0, nx0),
            y0: Math.max(this._clip.y0, ny0),
            x1: Math.min(this._clip.x1, nx1),
            y1: Math.min(this._clip.y1, ny1),
          };
        } else {
          this._clip = { x0: nx0, y0: ny0, x1: nx1, y1: ny1 };
        }
        return;
      }
    }
  }

  clearRect(x, y, w, h) {
    const clip = this._getClipBounds();
    const ax0 = this._tx(x);
    const ay0 = this._ty(y);
    const ax1 = this._tx(x + w);
    const ay1 = this._ty(y + h);
    const x0 = Math.max(clip.x0, Math.floor(Math.min(ax0, ax1)));
    const y0 = Math.max(clip.y0, Math.floor(Math.min(ay0, ay1)));
    const x1 = Math.min(clip.x1, Math.ceil(Math.max(ax0, ax1)));
    const y1 = Math.min(clip.y1, Math.ceil(Math.max(ay0, ay1)));
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const idx = row + px * 4;
        buf[idx] = 0;
        buf[idx + 1] = 0;
        buf[idx + 2] = 0;
        buf[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const parsed = parseColor(this.fillStyle);
    if (!parsed) return; // Pattern / Gradient: non-fatal visual only
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);
    const clip = this._getClipBounds();
    const ax0 = this._tx(x);
    const ay0 = this._ty(y);
    const ax1 = this._tx(x + w);
    const ay1 = this._ty(y + h);
    const x0 = Math.max(clip.x0, Math.floor(Math.min(ax0, ax1)));
    const y0 = Math.max(clip.y0, Math.floor(Math.min(ay0, ay1)));
    const x1 = Math.min(clip.x1, Math.ceil(Math.max(ax0, ax1)));
    const y1 = Math.min(clip.y1, Math.ceil(Math.max(ay0, ay1)));
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, row + px * 4, r, g, b, effA, op);
      }
    }
  }

  strokeRect() {}

  beginPath() {
    this._ops = [];
  }

  arc(x, y, r) {
    this._ops.push({ type: 'arc', x, y, r });
  }

  moveTo(x, y) {
    this._ops.push({ type: 'moveTo', x, y });
  }

  lineTo(x, y) {
    this._ops.push({ type: 'lineTo', x, y });
  }

  closePath() {
    this._ops.push({ type: 'closePath' });
  }

  rect(x, y, w, h) {
    this._ops.push({ type: 'rect', x, y, w, h });
  }

  _stampCircle(cx, cy, radius, r, g, b, effA) {
    const tcx = this._tx(cx);
    const tcy = this._ty(cy);
    const tr = radius * Math.abs(this._t[0]);
    const clip = this._getClipBounds();
    const x0 = Math.max(clip.x0, Math.floor(tcx - tr));
    const y0 = Math.max(clip.y0, Math.floor(tcy - tr));
    const x1 = Math.min(clip.x1 - 1, Math.ceil(tcx + tr));
    const y1 = Math.min(clip.y1 - 1, Math.ceil(tcy + tr));
    const r2 = tr * tr;
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    for (let py = y0; py <= y1; py += 1) {
      const dy = py + 0.5 - tcy;
      const row = py * cw * 4;
      for (let px = x0; px <= x1; px += 1) {
        const dx = px + 0.5 - tcx;
        if (dx * dx + dy * dy <= r2) {
          blendPixel(buf, row + px * 4, r, g, b, effA, op);
        }
      }
    }
  }

  _fillPolygons(polygons, fillRule, r, g, b, effA) {
    const clip = this._getClipBounds();
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const op = this.globalCompositeOperation;

    // Collect transformed edges and bounding box
    const edges = [];
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (const poly of polygons) {
      if (poly.length < 3) continue;
      for (let i = 0; i < poly.length; i += 1) {
        const p0 = poly[i];
        const p1 = poly[(i + 1) % poly.length];
        const x0 = this._tx(p0.x);
        const y0 = this._ty(p0.y);
        const x1 = this._tx(p1.x);
        const y1 = this._ty(p1.y);
        if (x0 < minX) minX = x0;
        if (x1 < minX) minX = x1;
        if (x0 > maxX) maxX = x0;
        if (x1 > maxX) maxX = x1;
        if (y0 < minY) minY = y0;
        if (y1 < minY) minY = y1;
        if (y0 > maxY) maxY = y0;
        if (y1 > maxY) maxY = y1;
        if (y0 !== y1) {
          edges.push({ x0, y0, x1, y1 });
        }
      }
    }

    if (edges.length === 0) return;

    const sx0 = Math.max(clip.x0, Math.floor(minX));
    const sy0 = Math.max(clip.y0, Math.floor(minY));
    const sx1 = Math.min(clip.x1 - 1, Math.ceil(maxX));
    const sy1 = Math.min(clip.y1 - 1, Math.ceil(maxY));

    for (let py = sy0; py <= sy1; py += 1) {
      const scanY = py + 0.5;
      const intersections = [];
      for (const e of edges) {
        if ((e.y0 <= scanY && e.y1 > scanY) || (e.y1 <= scanY && e.y0 > scanY)) {
          const xInt = e.x0 + ((scanY - e.y0) / (e.y1 - e.y0)) * (e.x1 - e.x0);
          const dir = e.y1 > e.y0 ? 1 : -1;
          intersections.push({ x: xInt, dir });
        }
      }
      if (intersections.length === 0) continue;
      intersections.sort((a, b) => a.x - b.x);

      const row = py * cw * 4;
      let winding = 0;
      let idxInt = 0;
      for (let px = sx0; px <= sx1; px += 1) {
        const cx = px + 0.5;
        while (idxInt < intersections.length && intersections[idxInt].x <= cx) {
          winding += intersections[idxInt].dir;
          idxInt += 1;
        }
        const inside = fillRule === 'evenodd' ? (winding & 1) !== 0 : winding !== 0;
        if (inside) {
          blendPixel(buf, row + px * 4, r, g, b, effA, op);
        }
      }
    }
  }

  fill(fillRule = 'nonzero') {
    const parsed = parseColor(this.fillStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);

    const polygons = [];
    let currentPoly = null;
    for (const op of this._ops) {
      if (op.type === 'arc') {
        this._stampCircle(op.x, op.y, op.r, r, g, b, effA);
      } else if (op.type === 'rect') {
        polygons.push([
          { x: op.x, y: op.y },
          { x: op.x + op.w, y: op.y },
          { x: op.x + op.w, y: op.y + op.h },
          { x: op.x, y: op.y + op.h },
        ]);
      } else if (op.type === 'moveTo') {
        if (currentPoly && currentPoly.length >= 3) polygons.push(currentPoly);
        currentPoly = [{ x: op.x, y: op.y }];
      } else if (op.type === 'lineTo') {
        if (!currentPoly) currentPoly = [];
        currentPoly.push({ x: op.x, y: op.y });
      } else if (op.type === 'closePath') {
        if (currentPoly && currentPoly.length >= 3) polygons.push(currentPoly);
        currentPoly = null;
      }
    }
    if (currentPoly && currentPoly.length >= 3) {
      polygons.push(currentPoly);
    }
    if (polygons.length > 0) {
      this._fillPolygons(polygons, fillRule, r, g, b, effA);
    }
  }

  stroke() {
    const parsed = parseColor(this.strokeStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);
    const radius = Math.max(0.5, (this.lineWidth * Math.abs(this._t[0])) / 2);
    const clip = this._getClipBounds();
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const opMode = this.globalCompositeOperation;

    let cur = null;
    let start = null;
    const strokeSeg = (ax1, ay1, ax2, ay2) => {
      const x1 = this._tx(ax1);
      const y1 = this._ty(ay1);
      const x2 = this._tx(ax2);
      const y2 = this._ty(ay2);
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len2 = dx * dx + dy * dy;
      const minX = Math.max(clip.x0, Math.floor(Math.min(x1, x2) - radius));
      const maxX = Math.min(clip.x1 - 1, Math.ceil(Math.max(x1, x2) + radius));
      const minY = Math.max(clip.y0, Math.floor(Math.min(y1, y2) - radius));
      const maxY = Math.min(clip.y1 - 1, Math.ceil(Math.max(y1, y2) + radius));
      const r2 = radius * radius;
      for (let py = minY; py <= maxY; py += 1) {
        const pcy = py + 0.5;
        const row = py * cw * 4;
        for (let px = minX; px <= maxX; px += 1) {
          const pcx = px + 0.5;
          let t = 0;
          if (len2 > 1e-9) {
            t = Math.max(0, Math.min(1, ((pcx - x1) * dx + (pcy - y1) * dy) / len2));
          }
          const ddx = pcx - (x1 + t * dx);
          const ddy = pcy - (y1 + t * dy);
          if (ddx * ddx + ddy * ddy <= r2) {
            blendPixel(buf, row + px * 4, r, g, b, effA, opMode);
          }
        }
      }
    };

    for (const op of this._ops) {
      if (op.type === 'moveTo') {
        cur = { x: op.x, y: op.y };
        start = cur;
      } else if (op.type === 'lineTo' && cur) {
        strokeSeg(cur.x, cur.y, op.x, op.y);
        cur = { x: op.x, y: op.y };
      } else if (op.type === 'closePath' && cur && start) {
        strokeSeg(cur.x, cur.y, start.x, start.y);
        cur = start;
      }
    }
  }

  drawImage(source, ...args) {
    if (!source || !source._pixels) return;
    const swFull = source.width;
    const shFull = source.height;
    let sx = 0;
    let sy = 0;
    let sw = swFull;
    let sh = shFull;
    let dx = 0;
    let dy = 0;
    let dw = swFull;
    let dh = shFull;

    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dw, dh] = args;
    } else if (args.length >= 8) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = args;
    }

    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;

    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = source._pixels;
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    const clip = this._getClipBounds();

    const destX0 = this._tx(dx);
    const destY0 = this._ty(dy);
    const destX1 = this._tx(dx + dw);
    const destY1 = this._ty(dy + dh);
    const destW = destX1 - destX0;
    const destH = destY1 - destY0;
    if (destW <= 0 || destH <= 0) return;

    const needsZeroOutside = op === 'destination-in' || op === 'source-in' || op === 'copy';

    // Fast path for exact 1:1 unscaled integer-aligned copy/blend (the 99% layer compositing path!)
    const isIdentity1to1 =
      Math.abs(destW - sw) < 1e-6 &&
      Math.abs(destH - sh) < 1e-6 &&
      Math.abs(destX0 - Math.round(destX0)) < 1e-6 &&
      Math.abs(destY0 - Math.round(destY0)) < 1e-6 &&
      sx === Math.trunc(sx) &&
      sy === Math.trunc(sy);

    if (isIdentity1to1 && !needsZeroOutside) {
      const ox = Math.round(destX0);
      const oy = Math.round(destY0);
      const xStart = Math.max(clip.x0, ox);
      const yStart = Math.max(clip.y0, oy);
      const xEnd = Math.min(clip.x1, ox + sw);
      const yEnd = Math.min(clip.y1, oy + sh);
      const gAlpha = this.globalAlpha;

      for (let py = yStart; py < yEnd; py += 1) {
        const srcY = sy + (py - oy);
        if (srcY < 0 || srcY >= shFull) continue;
        const dstRow = py * cw * 4;
        const srcRow = srcY * swFull * 4;
        for (let px = xStart; px < xEnd; px += 1) {
          const srcX = sx + (px - ox);
          if (srcX < 0 || srcX >= swFull) continue;
          const sIdx = srcRow + srcX * 4;
          const sa = gAlpha === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gAlpha);
          if (sa === 0) continue;
          blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
        }
      }
      return;
    }

    // General scaled/transformed path + masking ops (destination-in / source-in / copy)
    const xStart = needsZeroOutside ? clip.x0 : Math.max(clip.x0, Math.floor(destX0));
    const yStart = needsZeroOutside ? clip.y0 : Math.max(clip.y0, Math.floor(destY0));
    const xEnd = needsZeroOutside ? clip.x1 : Math.min(clip.x1, Math.ceil(destX1));
    const yEnd = needsZeroOutside ? clip.y1 : Math.min(clip.y1, Math.ceil(destY1));
    const gAlpha = this.globalAlpha;

    for (let py = yStart; py < yEnd; py += 1) {
      const dstRow = py * cw * 4;
      const v = (py + 0.5 - destY0) / destH;
      const srcY = Math.floor(sy + v * sh);
      const inY = v >= 0 && v < 1 && srcY >= 0 && srcY < shFull;
      const srcRow = inY ? srcY * swFull * 4 : 0;

      for (let px = xStart; px < xEnd; px += 1) {
        const u = (px + 0.5 - destX0) / destW;
        const srcX = Math.floor(sx + u * sw);
        const inBounds = inY && u >= 0 && u < 1 && srcX >= 0 && srcX < swFull;
        if (!inBounds) {
          if (needsZeroOutside) {
            blendPixel(dst, dstRow + px * 4, 0, 0, 0, 0, op);
          }
          continue;
        }
        const sIdx = srcRow + srcX * 4;
        const sa = gAlpha === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gAlpha);
        if (sa === 0 && !needsZeroOutside) continue;
        blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new SoftwareImageData(w, h);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = this.canvas._pixels;
    const ix = Math.trunc(x);
    const iy = Math.trunc(y);
    for (let row = 0; row < h; row += 1) {
      const sy = iy + row;
      if (sy < 0 || sy >= ch) continue;
      const srcRow = sy * cw * 4;
      const dstRow = row * w * 4;
      for (let col = 0; col < w; col += 1) {
        const sx = ix + col;
        if (sx < 0 || sx >= cw) continue;
        const sIdx = srcRow + sx * 4;
        const dIdx = dstRow + col * 4;
        out.data[dIdx] = src[sIdx];
        out.data[dIdx + 1] = src[sIdx + 1];
        out.data[dIdx + 2] = src[sIdx + 2];
        out.data[dIdx + 3] = src[sIdx + 3];
      }
    }
    return out;
  }

  putImageData(imgData, dx, dy) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    const src = imgData.data;
    const ix = Math.trunc(dx);
    const iy = Math.trunc(dy);
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = iy + row;
      if (ty < 0 || ty >= ch) continue;
      const dstRow = ty * cw * 4;
      const srcRow = row * imgData.width * 4;
      for (let col = 0; col < imgData.width; col += 1) {
        const tx = ix + col;
        if (tx < 0 || tx >= cw) continue;
        const sIdx = srcRow + col * 4;
        const dIdx = dstRow + tx * 4;
        dst[dIdx] = src[sIdx];
        dst[dIdx + 1] = src[sIdx + 1];
        dst[dIdx + 2] = src[sIdx + 2];
        dst[dIdx + 3] = src[sIdx + 3];
      }
    }
  }
}

// =============================================================================
// 3. Lightweight Faithful DOM, Event Propagation (Capture/Target/Bubble),
//    CSS Selector Engine, ObjectURL Registry, and Async MockImage
// =============================================================================

const objectUrlRegistry = new Map();
let objectUrlCounter = 0;

class MockEventTarget {
  constructor() {
    this._listeners = new Map(); // type -> Array<{ fn, capture, once }>
  }

  addEventListener(type, fn, options = false) {
    if (typeof fn !== 'function') return;
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    const once = typeof options === 'object' && options !== null ? Boolean(options.once) : false;
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    const list = this._listeners.get(type);
    const exists = list.some((e) => e.fn === fn && e.capture === capture);
    if (!exists) {
      list.push({ fn, capture, once });
    }
  }

  removeEventListener(type, fn, options = false) {
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    const list = this._listeners.get(type);
    if (!list) return;
    const idx = list.findIndex((e) => e.fn === fn && e.capture === capture);
    if (idx !== -1) list.splice(idx, 1);
  }

  _invokeListeners(event, phaseCapture) {
    const list = this._listeners.get(event.type);
    if (!list || list.length === 0) return;
    const snapshot = [...list];
    for (const entry of snapshot) {
      if (event._immediateStopped) break;
      if (phaseCapture !== null && entry.capture !== phaseCapture) continue;
      if (entry.once) {
        this.removeEventListener(event.type, entry.fn, entry.capture);
      }
      entry.fn.call(this, event);
    }
  }

  _getEventPath() {
    const path = [];
    let cur = this;
    while (cur) {
      path.push(cur);
      if (cur.parentNode) {
        cur = cur.parentNode;
      } else if (cur.ownerDocument && cur !== cur.ownerDocument) {
        // Detached node still bubbles only if attached; window is above document
        cur = null;
      } else if (cur._defaultView) {
        cur = cur._defaultView;
      } else {
        cur = null;
      }
    }
    return path.reverse(); // [window?, document?, ..., target]
  }

  dispatchEvent(event) {
    if (!event || typeof event.type !== 'string') return false;
    // Wrap stopPropagation/stopImmediatePropagation on native Event instances
    if (event._assetinkWrapped !== true) {
      event._assetinkWrapped = true;
      event._propagationStopped = false;
      event._immediateStopped = false;
      const origStop = typeof event.stopPropagation === 'function' ? event.stopPropagation.bind(event) : null;
      const origStopImm =
        typeof event.stopImmediatePropagation === 'function'
          ? event.stopImmediatePropagation.bind(event)
          : null;
      try {
        event.stopPropagation = () => {
          event._propagationStopped = true;
          if (origStop) origStop();
        };
        event.stopImmediatePropagation = () => {
          event._propagationStopped = true;
          event._immediateStopped = true;
          if (origStopImm) origStopImm();
        };
      } catch {
        // Ignore if non-writable
      }
    }

    try {
      Object.defineProperty(event, 'target', { configurable: true, value: this });
    } catch {
      // Ignore
    }

    const path = this._getEventPath();
    const targetIdx = path.length - 1;

    // 1. Capture phase (ancestors top-down)
    for (let i = 0; i < targetIdx; i += 1) {
      if (event._propagationStopped) break;
      try {
        Object.defineProperty(event, 'currentTarget', { configurable: true, value: path[i] });
      } catch {
        // Ignore
      }
      path[i]._invokeListeners(event, true);
    }

    // 2. Target phase
    if (!event._propagationStopped) {
      try {
        Object.defineProperty(event, 'currentTarget', { configurable: true, value: this });
      } catch {
        // Ignore
      }
      this._invokeListeners(event, null);
    }

    // 3. Bubble phase (ancestors bottom-up)
    if (event.bubbles && !event._propagationStopped) {
      for (let i = targetIdx - 1; i >= 0; i -= 1) {
        if (event._propagationStopped) break;
        try {
          Object.defineProperty(event, 'currentTarget', { configurable: true, value: path[i] });
        } catch {
          // Ignore
        }
        path[i]._invokeListeners(event, false);
      }
    }

    return !event.defaultPrevented;
  }
}

function kebabToCamel(str) {
  return str.replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
}

function camelToKebab(str) {
  return str.replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`);
}

function createStyleObject() {
  const bag = {};
  const key = (name) => name.startsWith('--') ? name : kebabToCamel(name);
  return new Proxy(bag, {
    get(target, prop) {
      if (prop === 'setProperty') return (name, value) => { target[key(name)] = String(value); };
      if (prop === 'getPropertyValue') return (name) => target[key(name)] ?? '';
      if (prop === 'cssText') {
        return Object.entries(target)
          .map(([k, v]) => `${camelToKebab(k)}:${v}`)
          .join(';');
      }
      return target[prop] ?? '';
    },
    set(target, prop, value) {
      if (prop === 'cssText') {
        for (const key of Object.keys(target)) delete target[key];
        for (const decl of String(value || '').split(';')) {
          const idx = decl.indexOf(':');
          if (idx === -1) continue;
          const k = kebabToCamel(decl.slice(0, idx).trim().toLowerCase());
          const v = decl.slice(idx + 1).trim();
          if (k) target[k] = v;
        }
        return true;
      }
      target[prop] = value == null ? '' : String(value);
      return true;
    },
  });
}

function parseSimpleSelector(part) {
  let rem = part.trim();
  let tag = null;
  let id = null;
  const classes = [];
  const attrs = [];

  const tagMatch = rem.match(/^([a-zA-Z][a-zA-Z0-9-]*)/);
  if (tagMatch) {
    tag = tagMatch[1].toUpperCase();
    rem = rem.slice(tagMatch[0].length);
  } else if (rem.startsWith('*')) {
    rem = rem.slice(1);
  }

  while (rem.length > 0) {
    if (rem.startsWith('#')) {
      const m = rem.match(/^#([A-Za-z0-9_-]+)/);
      if (!m) break;
      id = m[1];
      rem = rem.slice(m[0].length);
    } else if (rem.startsWith('.')) {
      const m = rem.match(/^\.([A-Za-z0-9_-]+)/);
      if (!m) break;
      classes.push(m[1]);
      rem = rem.slice(m[0].length);
    } else if (rem.startsWith('[')) {
      const m = rem.match(/^\[([A-Za-z0-9_:-]+)(?:=(?:"([^"]*)"|'([^']*)'|([^\]]*)))?\]/);
      if (!m) break;
      attrs.push({
        name: m[1].toLowerCase(),
        hasValue: m[2] !== undefined || m[3] !== undefined || m[4] !== undefined,
        value: m[2] ?? m[3] ?? m[4] ?? null,
      });
      rem = rem.slice(m[0].length);
    } else {
      break;
    }
  }

  return { tag, id, classes, attrs };
}

function matchesSimple(el, parsed) {
  if (!el || !el.tagName) return false;
  if (parsed.tag && el.tagName !== parsed.tag) return false;
  if (parsed.id && el.id !== parsed.id) return false;
  for (const cls of parsed.classes) {
    if (!el.classList.contains(cls)) return false;
  }
  for (const attr of parsed.attrs) {
    if (!el.hasAttribute(attr.name)) return false;
    if (attr.hasValue && el.getAttribute(attr.name) !== attr.value) return false;
  }
  return true;
}

function matchesSelectorBranch(el, branch) {
  // Split into combinator tokens: '>' or descendant whitespace
  const tokens = [];
  const raw = branch.trim();
  let buf = '';
  let inBracket = false;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (ch === '[') inBracket = true;
    else if (ch === ']') inBracket = false;
    if (!inBracket && (ch === '>' || /\s/.test(ch))) {
      if (buf) {
        tokens.push({ kind: 'sel', sel: parseSimpleSelector(buf) });
        buf = '';
      }
      if (ch === '>') {
        tokens.push({ kind: 'child' });
      } else if (tokens.length > 0 && tokens[tokens.length - 1].kind === 'sel') {
        tokens.push({ kind: 'desc' });
      }
    } else {
      buf += ch;
    }
  }
  if (buf) tokens.push({ kind: 'sel', sel: parseSimpleSelector(buf) });
  // Normalize adjacent desc + child -> child
  const clean = [];
  for (const tok of tokens) {
    if (tok.kind === 'child' && clean.length > 0 && clean[clean.length - 1].kind === 'desc') {
      clean[clean.length - 1] = tok;
    } else if (tok.kind === 'desc' && clean.length > 0 && clean[clean.length - 1].kind !== 'sel') {
      continue;
    } else {
      clean.push(tok);
    }
  }
  if (clean.length === 0) return false;

  const matchAt = (node, idx) => {
    const tok = clean[idx];
    if (!node || !matchesSimple(node, tok.sel)) return false;
    if (idx === 0) return true;
    const comb = clean[idx - 1];
    if (comb.kind === 'child') {
      return matchAt(node.parentNode, idx - 2);
    }
    let anc = node.parentNode;
    while (anc && anc.tagName) {
      if (matchAt(anc, idx - 2)) return true;
      anc = anc.parentNode;
    }
    return false;
  };

  return matchAt(el, clean.length - 1);
}

function elementMatches(el, selector) {
  if (!selector || typeof selector !== 'string') return false;
  return selector.split(',').some((branch) => matchesSelectorBranch(el, branch));
}

class MockElement extends MockEventTarget {
  constructor(tagName, ownerDocument) {
    super();
    this.tagName = String(tagName || 'DIV').toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.childNodes = [];
    this._attrs = new Map();
    this._classes = new Set();
    this._text = '';
    this.style = createStyleObject();
    this._value = '';
    this.checked = false;
    this.files = [];
    this.type = '';
    this.title = '';
    this.placeholder = '';
    this.href = '';
    this.download = '';
    this.rel = '';
    this.rows = 2;
    this.min = '';
    this.max = '';
    this.step = '';

    const self = this;
    this.classList = {
      add(...names) {
        for (const n of names) {
          if (n) self._classes.add(String(n));
        }
        self._syncClassAttr();
      },
      remove(...names) {
        for (const n of names) {
          self._classes.delete(String(n));
        }
        self._syncClassAttr();
      },
      contains(name) {
        return self._classes.has(String(name));
      },
      toggle(name, force) {
        const key = String(name);
        if (force === true) {
          self._classes.add(key);
          self._syncClassAttr();
          return true;
        }
        if (force === false) {
          self._classes.delete(key);
          self._syncClassAttr();
          return false;
        }
        if (self._classes.has(key)) {
          self._classes.delete(key);
          self._syncClassAttr();
          return false;
        }
        self._classes.add(key);
        self._syncClassAttr();
        return true;
      },
    };

    this.dataset = new Proxy(
      {},
      {
        get(_, prop) {
          if (typeof prop !== 'string') return undefined;
          const attrName = `data-${camelToKebab(prop)}`;
          return self._attrs.has(attrName) ? self._attrs.get(attrName) : undefined;
        },
        set(_, prop, val) {
          if (typeof prop === 'string') {
            self.setAttribute(`data-${camelToKebab(prop)}`, String(val));
          }
          return true;
        },
        deleteProperty(_, prop) {
          if (typeof prop === 'string') {
            self.removeAttribute(`data-${camelToKebab(prop)}`);
          }
          return true;
        },
      }
    );
  }

  _syncClassAttr() {
    const joined = Array.from(this._classes).join(' ');
    if (joined) this._attrs.set('class', joined);
    else this._attrs.delete('class');
  }

  get id() {
    return this._attrs.get('id') || '';
  }

  set id(val) {
    if (val) this._attrs.set('id', String(val));
    else this._attrs.delete('id');
  }

  get className() {
    return Array.from(this._classes).join(' ');
  }

  set className(val) {
    this._classes.clear();
    for (const part of String(val || '').split(/\s+/)) {
      if (part) this._classes.add(part);
    }
    this._syncClassAttr();
  }

  get disabled() {
    return this._attrs.has('disabled');
  }

  set disabled(val) {
    if (val) this._attrs.set('disabled', '');
    else this._attrs.delete('disabled');
  }

  get value() {
    if (this.tagName === 'SELECT') {
      if (this._value !== '' && this.childNodes.some((c) => c.tagName === 'OPTION' && c.value === this._value)) {
        return this._value;
      }
      const selected = this.childNodes.find((c) => c.tagName === 'OPTION' && c.selected);
      if (selected) return selected.value;
      const firstOpt = this.childNodes.find((c) => c.tagName === 'OPTION');
      return firstOpt ? firstOpt.value : this._value;
    }
    return this._value;
  }

  set value(val) {
    this._value = val == null ? '' : String(val);
    if (this.tagName === 'SELECT') {
      for (const c of this.childNodes) {
        if (c.tagName === 'OPTION') {
          c.selected = c.value === this._value;
        }
      }
    }
  }

  get options() {
    return this.childNodes.filter((c) => c.tagName === 'OPTION');
  }

  get children() {
    return this.childNodes;
  }

  get firstElementChild() {
    return this.childNodes[0] || null;
  }

  get lastElementChild() {
    return this.childNodes[this.childNodes.length - 1] || null;
  }

  get parentElement() {
    return this.parentNode && this.parentNode.tagName ? this.parentNode : null;
  }

  get textContent() {
    if (this.childNodes.length === 0) return this._text;
    return this._text + this.childNodes.map((c) => c.textContent).join('');
  }

  set textContent(val) {
    for (const c of this.childNodes) c.parentNode = null;
    this.childNodes = [];
    this._text = val == null ? '' : String(val);
  }

  get innerHTML() {
    return this.textContent;
  }

  set innerHTML(val) {
    if (val === '' || val == null) {
      for (const c of this.childNodes) c.parentNode = null;
      this.childNodes = [];
      this._text = '';
    } else {
      this.textContent = String(val);
    }
  }

  setAttribute(name, value) {
    const key = String(name).toLowerCase();
    const str = String(value);
    this._attrs.set(key, str);
    if (key === 'class') {
      this.className = str;
    } else if (key === 'type') {
      this.type = str;
    } else if (key === 'value') {
      this._value = str;
    }
  }

  getAttribute(name) {
    const key = String(name).toLowerCase();
    return this._attrs.has(key) ? this._attrs.get(key) : null;
  }

  hasAttribute(name) {
    return this._attrs.has(String(name).toLowerCase());
  }

  removeAttribute(name) {
    const key = String(name).toLowerCase();
    this._attrs.delete(key);
    if (key === 'class') this._classes.clear();
  }

  appendChild(child) {
    if (!child) return child;
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.childNodes.push(child);
    return child;
  }

  removeChild(child) {
    const idx = this.childNodes.indexOf(child);
    if (idx !== -1) {
      this.childNodes.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  remove() {
    if (this.parentNode) {
      this.parentNode.removeChild(this);
    }
  }

  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  matches(selector) {
    return elementMatches(this, selector);
  }

  closest(selector) {
    let cur = this;
    while (cur && cur.tagName) {
      if (elementMatches(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.childNodes) {
        if (elementMatches(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  focus() {
    if (this.ownerDocument) {
      this.ownerDocument.activeElement = this;
    }
  }

  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = this.ownerDocument.body;
    }
  }

  click() {
    if (this.disabled) return;
    if (this.tagName === 'INPUT' && this.type === 'checkbox') {
      this.checked = !this.checked;
      this.dispatchEvent(new Event('click', { bubbles: true, cancelable: true }));
      this.dispatchEvent(new Event('change', { bubbles: true }));
      return;
    }
    this.dispatchEvent(new Event('click', { bubbles: true, cancelable: true }));
  }

  _resolvePx(dimKey, fallback) {
    const raw = this.style[dimKey];
    if (raw) {
      const pxMatch = String(raw).match(/^([\d.]+)px$/);
      if (pxMatch) return Number(pxMatch[1]);
      if (String(raw).trim() === '100%' && this.parentNode && typeof this.parentNode._resolvePx === 'function') {
        return this.parentNode._resolvePx(dimKey, fallback);
      }
    }
    if (this.tagName === 'CANVAS') {
      return dimKey === 'width' ? this._width : this._height;
    }
    return fallback;
  }

  get clientWidth() {
    return this._resolvePx('width', 360);
  }

  get clientHeight() {
    return this._resolvePx('height', 360);
  }

  getBoundingClientRect() {
    const w = this.clientWidth;
    const h = this.clientHeight;
    return { left: 0, top: 0, right: w, bottom: h, width: w, height: h, x: 0, y: 0 };
  }
}

class SoftwareCanvas extends MockElement {
  constructor(ownerDocument, width = 300, height = 150) {
    super('canvas', ownerDocument);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
    this._capturedPointers = new Set();
  }

  get width() {
    return this._width;
  }

  set width(val) {
    const next = Math.max(1, Math.trunc(Number(val) || 0));
    this._width = next;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() {
    return this._height;
  }

  set height(val) {
    const next = Math.max(1, Math.trunc(Number(val) || 0));
    this._height = next;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  getContext() {
    return this._ctx;
  }

  toDataURL(type = 'image/png') {
    const pngBytes = encodeRgbaPng(this._pixels, this._width, this._height);
    const b64 = Buffer.from(pngBytes).toString('base64');
    return `data:${type || 'image/png'};base64,${b64}`;
  }

  toBlob(callback, type = 'image/png') {
    if (typeof callback !== 'function') return;
    try {
      const pngBytes = encodeRgbaPng(this._pixels, this._width, this._height);
      const blob = new Blob([pngBytes], { type: type || 'image/png' });
      callback(blob);
    } catch {
      callback(null);
    }
  }

  setPointerCapture(pid) {
    this._capturedPointers.add(pid);
  }

  hasPointerCapture(pid) {
    return this._capturedPointers.has(pid);
  }

  releasePointerCapture(pid) {
    this._capturedPointers.delete(pid);
  }
}

class MockImage {
  constructor() {
    this._src = '';
    this.width = 0;
    this.height = 0;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this._pixels = null;
    this.onload = null;
    this.onerror = null;
  }

  get src() {
    return this._src;
  }

  set src(val) {
    this._src = String(val || '');
    queueMicrotask(async () => {
      try {
        let bytes;
        if (this._src.startsWith('data:image/png;base64,')) {
          const b64 = this._src.slice('data:image/png;base64,'.length);
          bytes = new Uint8Array(Buffer.from(b64, 'base64'));
        } else if (this._src.startsWith('blob:')) {
          const blob = objectUrlRegistry.get(this._src);
          if (!blob) throw new Error('Unknown blob URL');
          bytes = new Uint8Array(await blob.arrayBuffer());
        } else {
          throw new Error(`Unsupported Image src: ${this._src.slice(0, 48)}`);
        }
        const decoded = decodePngToRgba(bytes);
        this.width = decoded.width;
        this.height = decoded.height;
        this.naturalWidth = decoded.width;
        this.naturalHeight = decoded.height;
        this._pixels = decoded.pixels;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    });
  }
}

class MockPointerEvent extends Event {
  constructor(type, init = {}) {
    super(type, {
      bubbles: Boolean(init.bubbles),
      cancelable: Boolean(init.cancelable),
    });
    this.pointerId = init.pointerId ?? 0;
    this.pointerType = init.pointerType ?? '';
    this.isPrimary = init.isPrimary ?? false;
    this.clientX = init.clientX ?? 0;
    this.clientY = init.clientY ?? 0;
    this.pressure = init.pressure ?? 0;
    this.tiltX = init.tiltX ?? 0;
    this.tiltY = init.tiltY ?? 0;
    this.twist = init.twist ?? 0;
    this.button = init.button ?? 0;
    this.buttons = init.buttons ?? 0;
  }

  getCoalescedEvents() {
    return [];
  }
}

function createMemoryLocalStorage() {
  const store = new Map();
  return {
    getItem(k) {
      return store.has(k) ? store.get(k) : null;
    },
    setItem(k, v) {
      store.set(String(k), String(v));
    },
    removeItem(k) {
      store.delete(String(k));
    },
    clear() {
      store.clear();
    },
  };
}

class MockDocument extends MockEventTarget {
  constructor(defaultView) {
    super();
    this._defaultView = defaultView;
    this.nodeType = 9;
    this.hidden = false;
    this.documentElement = new MockElement('html', this);
    this.documentElement.parentNode = this;
    this.body = new MockElement('body', this);
    this.documentElement.appendChild(this.body);
    this.activeElement = this.body;
  }

  createElement(tag) {
    const lower = String(tag || 'div').toLowerCase();
    if (lower === 'canvas') {
      return new SoftwareCanvas(this, 300, 150);
    }
    return new MockElement(lower, this);
  }

  createElementNS(_ns, tag) {
    return this.createElement(tag);
  }

  getElementById(id) {
    if (!id) return null;
    const target = String(id);
    const walk = (node) => {
      for (const c of node.childNodes) {
        if (c.id === target) return c;
        const found = walk(c);
        if (found) return found;
      }
      return null;
    };
    return walk(this.documentElement);
  }

  querySelector(selector) {
    return this.documentElement.querySelector(selector);
  }

  querySelectorAll(selector) {
    return this.documentElement.querySelectorAll(selector);
  }
}

function installBrowserEnvironment() {
  const mockWindow = new MockEventTarget();
  const mockDocument = new MockDocument(mockWindow);
  mockWindow.document = mockDocument;
  mockWindow.devicePixelRatio = 1;
  mockWindow.localStorage = createMemoryLocalStorage();
  mockWindow.location = {
    search: '',
    href: 'http://127.0.0.1:8080/tests/',
    origin: 'http://127.0.0.1:8080',
  };
  mockWindow.matchMedia = () => ({
    matches: false,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
  });
  mockWindow.requestAnimationFrame = (fn) => {
    fn(performance.now());
    return 1;
  };
  mockWindow.cancelAnimationFrame = () => {};

  // Build web/tests/index.html skeleton DOM
  const container = mockDocument.createElement('div');
  container.className = 'container';
  const summary = mockDocument.createElement('div');
  summary.id = 'test-summary';
  summary.className = 'summary';
  const results = mockDocument.createElement('ul');
  results.id = 'test-results';
  results.className = 'results';
  container.appendChild(summary);
  container.appendChild(results);
  mockDocument.body.appendChild(container);

  const sandbox = mockDocument.createElement('div');
  sandbox.id = 'test-sandbox';
  sandbox.style.cssText = 'position:fixed;left:0;top:0;width:640px;height:480px;';
  mockDocument.body.appendChild(sandbox);

  // Patch URL.createObjectURL / revokeObjectURL so blob PNGs & downloads work cleanly
  const NativeURL = globalThis.URL;
  NativeURL.createObjectURL = (blob) => {
    objectUrlCounter += 1;
    const url = `blob:http://127.0.0.1:8080/mock-${objectUrlCounter}`;
    objectUrlRegistry.set(url, blob);
    return url;
  };
  NativeURL.revokeObjectURL = (url) => {
    objectUrlRegistry.delete(url);
  };

  globalThis.window = mockWindow;
  globalThis.document = mockDocument;
  globalThis.Image = MockImage;
  globalThis.ImageData = SoftwareImageData;
  globalThis.PointerEvent = MockPointerEvent;
  globalThis.requestAnimationFrame = mockWindow.requestAnimationFrame;
  globalThis.cancelAnimationFrame = mockWindow.cancelAnimationFrame;
  globalThis.localStorage = mockWindow.localStorage;

  Object.defineProperty(globalThis, 'navigator', {
    value: {
      userAgent:
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
      platform: 'MacIntel',
      maxTouchPoints: 0,
    },
    configurable: true,
  });

  return { mockWindow, mockDocument };
}

const { mockWindow, mockDocument } = installBrowserEnvironment();

// =============================================================================
// 4. Live Python Server Subprocess Helpers (`server.mock_server` & `server.gpu_server`)
// =============================================================================

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = addr.port;
      srv.close(() => resolve(port));
    });
  });
}

async function startPythonServer(moduleName, extraArgs = [], { timeoutMs = 15000 } = {}) {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const args = ['-B', '-m', moduleName, '--host', '127.0.0.1', '--port', String(port), ...extraArgs];
  const proc = spawn('python3', args, {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stderrBuf = '';
  proc.stderr.on('data', (chunk) => {
    stderrBuf += chunk.toString('utf8');
  });

  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`${moduleName} exited prematurely with code ${proc.exitCode}: ${stderrBuf}`);
    }
    try {
      const resp = await fetch(`${baseUrl}/health`);
      if (resp.status === 200) {
        const body = await resp.json();
        if (body && body.status === 'ready') {
          return {
            port,
            baseUrl,
            proc,
            async stop() {
              if (proc.exitCode !== null) return;
              proc.kill('SIGTERM');
              await new Promise((resolve) => {
                const timer = setTimeout(() => {
                  try {
                    proc.kill('SIGKILL');
                  } catch {
                    // Ignore
                  }
                  resolve();
                }, 3000);
                proc.once('exit', () => {
                  clearTimeout(timer);
                  resolve();
                });
              });
            },
          };
        }
      }
    } catch {
      // Not ready yet
    }
    await new Promise((r) => setTimeout(r, 60));
  }

  proc.kill('SIGKILL');
  throw new Error(`Timed out waiting for ${moduleName} at ${baseUrl}/health. stderr=${stderrBuf}`);
}

function assertSuiteReport(report, expectedTotal, suiteLabel) {
  assert.ok(report, `${suiteLabel}: report missing on window`);
  const failures = (report.details || []).filter((d) => d.status === 'fail');
  if (failures.length > 0) {
    const formatted = failures
      .map((f) => `  - ${f.name}\n    ${String(f.error || '').replace(/\n/g, '\n    ')}`)
      .join('\n');
    assert.fail(`${suiteLabel}: ${failures.length} / ${report.total} failed:\n${formatted}`);
  }
  assert.equal(report.failed, 0, `${suiteLabel}: expected 0 failures`);
  assert.equal(report.total, expectedTotal, `${suiteLabel}: expected ${expectedTotal} tests, got ${report.total}`);
  assert.equal(report.passed, expectedTotal, `${suiteLabel}: expected ${expectedTotal} passed, got ${report.passed}`);
}

// =============================================================================
// 5. Section A — Execute ALL 9 Browser Test Suites in `web/tests/` Headless
//    with Live `server.mock_server`
// =============================================================================

let liveMockServer = null;
let liveGpuStubServer = null;

test.before(async () => {
  liveMockServer = await startPythonServer('server.mock_server', ['--quiet']);
  liveGpuStubServer = await startPythonServer('server.gpu_server', [
    '--backend',
    'stub',
    '--wait-ready',
    '--stub-step-delay-ms',
    '35',
    '--quiet',
  ]);
  mockWindow.location.search = `?liveMock=${encodeURIComponent(liveMockServer.baseUrl)}&requireLiveMock=1`;
});

test.after(async () => {
  if (liveMockServer) await liveMockServer.stop();
  if (liveGpuStubServer) await liveGpuStubServer.stop();
});

test('Suite 1-3: web/tests/canvas.test.js + layers.test.js + materials.test.js (#3, #5, #6 — 28 tests)', async () => {
  await import('../../web/tests/canvas.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_TEST_RESULTS__, 28, 'canvas+layers+materials');
});

test('Suite 4: web/tests/editor.test.js (#10 — 9 unit + 5 live mock_server tests)', async () => {
  await import('../../web/tests/editor.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_EDITOR_TEST_RESULTS__, 9, 'editor (unit)');
  assertSuiteReport(mockWindow.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__, 5, 'editor (live mock_server)');
  assert.equal(mockWindow.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__.skipped, 0);
});

test('Suite 5: web/tests/autoPreview.test.js (#12 — 7 unit + 2 live mock_server tests)', async () => {
  await import('../../web/tests/autoPreview.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_AUTOPREVIEW_TEST_RESULTS__, 7, 'autoPreview (unit)');
  assertSuiteReport(mockWindow.__ASSETINK_AUTOPREVIEW_LIVE_TEST_RESULTS__, 2, 'autoPreview (live mock_server)');
  assert.equal(mockWindow.__ASSETINK_AUTOPREVIEW_LIVE_TEST_RESULTS__.skipped, 0);
});

test('Suite 6: web/tests/manualFinish.test.js (#13 — 8 unit + 1 live mock_server tests)', async () => {
  await import('../../web/tests/manualFinish.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_MANUAL_FINISH_TEST_RESULTS__, 8, 'manualFinish (unit)');
  assertSuiteReport(mockWindow.__ASSETINK_MANUAL_FINISH_LIVE_TEST_RESULTS__, 1, 'manualFinish (live mock_server)');
  assert.equal(mockWindow.__ASSETINK_MANUAL_FINISH_LIVE_TEST_RESULTS__.skipped, 0);
});

test('Suite 7: web/tests/storage.test.js (#14 — 6 lossless save/reload & corruption tests)', async () => {
  await import('../../web/tests/storage.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_STORAGE_TEST_RESULTS__, 6, 'storage');
});

test('Suite 8: web/tests/export.test.js (#15 — 7 transparent PNG export & regenerate tests)', async () => {
  await import('../../web/tests/export.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_EXPORT_TEST_RESULTS__, 7, 'export');
});

test('Suite 9: web/tests/e2e.test.js (#16 — 3 unit + 1 live mock_server E2E tests)', async () => {
  await import('../../web/tests/e2e.test.js');
  await globalThis.__ASSETINK_TEST_SUITE_QUEUE__;
  assertSuiteReport(mockWindow.__ASSETINK_E2E_TEST_RESULTS__, 3, 'e2e (unit)');
  assertSuiteReport(mockWindow.__ASSETINK_E2E_LIVE_TEST_RESULTS__, 1, 'e2e (live mock_server)');
  assert.equal(mockWindow.__ASSETINK_E2E_LIVE_TEST_RESULTS__.skipped, 0);
});

// =============================================================================
// 6. Section B — Live HTTP Integration against `server.gpu_server --backend stub`
//    for Issues #4, #6, #10, #12, #13, #14, #15
// =============================================================================

const { CanvasEngine, TOOLS } = await import('../../web/src/canvas/engine.js');
const { createWoodMetalSample } = await import('../../web/src/canvas/semanticMask.js');
const { stripPngDataUrlPrefix } = await import('../../web/src/canvas/layerStore.js');
const { ERROR_KINDS } = await import('../../web/src/api/client.js');
const {
  ConnectionManager,
  CONNECTION_STATES,
  AutoPreviewScheduler,
  LassoTool,
  ManualFinishController,
  FINISH_SCOPES,
} = await import('../../web/src/editor/index.js');
const {
  initStorage,
  serializeProjectToJson,
  loadProjectIntoApp,
  assertProjectContainsNoSecretsOrTransient,
  exportLayerDirect,
  exportAllLayersDirect,
  decodePngToImageData,
  compareLayerToExportedPng,
} = await import('../../web/src/storage/index.js');

function createLiveGpuHarness({ width = 64, height = 64 } = {}) {
  const host = mockDocument.createElement('div');
  const vpEl = mockDocument.createElement('div');
  vpEl.style.cssText = 'width:320px;height:240px;position:relative;';
  const displayCanvas = mockDocument.createElement('canvas');
  displayCanvas.style.cssText = 'width:100%;height:100%;';
  vpEl.appendChild(displayCanvas);

  const storageSlot = mockDocument.createElement('div');
  host.appendChild(vpEl);
  host.appendChild(storageSlot);
  mockDocument.body.appendChild(host);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 2,
  });
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const connectionManager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    storage: createMemoryLocalStorage(),
  });

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    intervalMs: 5000,
    autoStart: false,
  });

  const lassoTool = new LassoTool({ engine, layerStore: engine.layerStore, root: host });
  const manualFinish = new ManualFinishController({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    lassoTool,
  });

  const pngDownloads = [];
  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    slots: { storage: storageSlot },
    registerPanel(slotName, el) {
      if (slotName === 'storage') storageSlot.appendChild(el);
      return () => el.remove();
    },
  };

  const storageHandle = initStorage(app, {
    root: host,
    exportStaggerDelayMs: 0,
    revokeDelayMs: 0,
    downloadImpl: (jsonText, filename) => ({ filename, jsonText, byteLength: jsonText.length }),
    pngDownloadImpl: (blob, filename, meta) => {
      const rec = { blob, filename, meta, byteLength: blob.size, downloaded: true };
      pngDownloads.push(rec);
      return rec;
    },
  });

  return {
    app,
    engine,
    displayCanvas,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    storageHandle,
    pngDownloads,
    cleanup() {
      storageHandle.destroy();
      manualFinish.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      connectionManager.destroy();
      engine.destroy();
      host.remove();
    },
  };
}

function getPx(img, x, y) {
  const i = (y * img.width + x) * 4;
  return [img.data[i], img.data[i + 1], img.data[i + 2], img.data[i + 3]];
}

test('Live gpu_server (--backend stub) #4 & #10: /health, /capabilities, URL switch, mid-flight cancel, and error distinction', async () => {
  const h = createLiveGpuHarness({ width: 64, height: 64 });
  try {
    const gpuSrv = h.connectionManager.registerServer({
      name: 'Live GPU Stub',
      url: liveGpuStubServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const mockSrv = h.connectionManager.registerServer({
      name: 'Live Mock',
      url: liveMockServer.baseUrl,
      kindHint: 'mock',
    });

    // 1. Connect to live gpu_server --backend stub
    const conn = await h.connectionManager.connect();
    assert.equal(conn.ok, true, 'connected to live gpu_server stub');
    assert.equal(h.connectionManager.connectionState, CONNECTION_STATES.CONNECTED);
    assert.equal(h.connectionManager.serverStatus, 'ready');
    assert.equal(h.connectionManager.health.server_kind, 'gpu');
    assert.equal(h.connectionManager.health.model_loaded, true);
    assert.equal(h.connectionManager.capabilities.modes.preview.supported, true);
    assert.equal(h.connectionManager.capabilities.modes.finish.supported, true);
    assert.equal(h.connectionManager.capabilities.features.cancellation, true);

    // 2. Paint sketch & verify mid-flight cancellation (POST /jobs/{id}/cancel) against live gpu_server stub!
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = '#8B5A2B';
    l1.drawingCtx.fillRect(10, 10, 44, 44);
    h.engine.layerStore.incrementEditRevision(l1.id);
    const snapBefore = new Uint8ClampedArray(h.engine.getActiveLayerImageData().data);

    // finish mode runs ~24 steps * 35ms (~840ms), plenty of window to cancel cleanly mid-flight
    const finishPromise = h.connectionManager.sendTestSketch({
      mode: 'finish',
      globalPrompt: 'pop dark game asset illustration',
    });
    await new Promise((r) => setTimeout(r, 120));
    const activeJobs = h.connectionManager.getActiveJobs();
    assert.equal(activeJobs.length, 1, 'live gpu_server finish job is active');
    const stopRes = await h.connectionManager.stopGeneration(activeJobs[0].requestId);
    const finishOut = await finishPromise;
    assert.equal(stopRes.count, 1, 'stopped 1 live gpu_server job');
    assert.equal(finishOut.status, 'cancelled', 'gpu_server finish cancelled cleanly');
    assert.equal(h.connectionManager.lastError, null, 'cancellation raised no error banner');
    assert.deepEqual(h.engine.getActiveLayerImageData().data, snapBefore, 'canvas unchanged after cancel');

    // 3. Switch URL to live mock_server and back to live gpu_server stub — verify epoch isolation & clean connect
    const epochGpu = h.connectionManager.getConnectionEpoch();
    const swMock = await h.connectionManager.selectServer(mockSrv.id, { autoConnect: true });
    assert.equal(swMock.ok, true);
    assert.equal(h.connectionManager.health.server_kind, 'mock');
    assert.ok(h.connectionManager.getConnectionEpoch() > epochGpu);

    const swGpu = await h.connectionManager.selectServer(gpuSrv.id, { autoConnect: true });
    assert.equal(swGpu.ok, true);
    assert.equal(h.connectionManager.health.server_kind, 'gpu');

    // 4. Generation error (422 UNSUPPORTED_SETTING) vs Connection error (unreachable port) distinction
    const badSettings = await h.connectionManager.submitGeneration(
      {
        layer_id: 'layer_01',
        edit_revision: l1.editRevision,
        mode: 'preview',
        image_png_base64: h.engine.layerStore.exportLayerPngBase64('layer_01'),
        settings: { steps: 9999 },
      },
      { trigger: 'manual' }
    );
    assert.equal(badSettings.status, 'error');
    assert.equal(badSettings.error.category, ERROR_KINDS.GENERATION, '422 classified as generation_error');
    assert.equal(h.connectionManager.connectionState, CONNECTION_STATES.CONNECTED, 'stays connected on 422');
    assert.deepEqual(h.engine.getActiveLayerImageData().data, snapBefore, 'canvas preserved on 422');

    // Unreachable port -> connection_error while offline editing still works
    const deadPort = await getFreePort();
    const deadSrv = h.connectionManager.registerServer({
      name: 'Unreachable Server',
      url: `http://127.0.0.1:${deadPort}`,
      kindHint: 'gpu',
      select: true,
    });
    const deadConn = await h.connectionManager.connect();
    assert.equal(deadConn.ok, false);
    assert.equal(deadConn.error.category, ERROR_KINDS.CONNECTION, 'unreachable classified as connection_error');
    assert.equal(h.connectionManager.connectionState, CONNECTION_STATES.ERROR);
    // Offline drawing continues cleanly
    l1.drawingCtx.fillStyle = '#DC2626';
    l1.drawingCtx.fillRect(4, 4, 8, 8);
    h.engine.layerStore.incrementEditRevision(l1.id);
    assert.deepEqual(getPx(h.engine.getActiveLayerImageData(), 6, 6), [220, 38, 38, 255]);
    assert.ok(deadSrv.id);
  } finally {
    h.cleanup();
  }
});

test('Live gpu_server (--backend stub) #6 & #12: multi-layer auto-preview with same-color wood+metal materials & real server timings', async () => {
  const h = createLiveGpuHarness({ width: 64, height: 64 });
  try {
    h.connectionManager.registerServer({
      name: 'Live GPU Stub',
      url: liveGpuStubServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    assert.equal((await h.connectionManager.connect()).ok, true);

    // Layer 1: adjacent wood + metal sharing IDENTICAL #8B5A2B color with disjoint semantic masks (#6)
    createWoodMetalSample(h.engine, { sameColor: true, withLassoRegion: false });
    while (h.engine.layerStore.layers.length > 1) {
      h.engine.layerStore.deleteLayer(h.engine.layerStore.layers[h.engine.layerStore.layers.length - 1].id);
    }
    h.engine.layerStore._layerSeq = 1;
    h.engine.setLayerAutoPreview('layer_01', true);

    // Layer 2: ON + painted
    const l2 = h.engine.addLayer({ name: '宝石', autoPreviewEnabled: true }).layer;
    l2.drawingCtx.fillStyle = '#2563EB';
    l2.drawingCtx.fillRect(20, 4, 24, 10);
    h.engine.layerStore.incrementEditRevision(l2.id);

    // Layer 3: autoPreview OFF + painted
    const l3 = h.engine.addLayer({ name: '下書きOFF' }).layer;
    h.engine.setLayerAutoPreview(l3.id, false);
    l3.drawingCtx.fillStyle = '#9CA3AF';
    l3.drawingCtx.fillRect(4, 52, 56, 8);
    h.engine.layerStore.incrementEditRevision(l3.id);

    // Layer 4: untouched (rev 0)
    h.engine.addLayer({ name: '未使用' });

    const undoBefore = h.engine.history.undoCount;
    const rev1Before = h.engine.layerStore.getLayer('layer_01').editRevision;
    const l1CompBefore = new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData('layer_01').data);

    // Tick 1: dispatches ONLY layer_01 and layer_02!
    const tick1 = h.autoPreview.tick({ reason: 'live_gpu_stub' });
    assert.equal(tick1.dispatched.length, 2, 'dispatched exactly 2 dirty ON layers');
    await Promise.all(tick1.promises);

    assert.equal(h.engine.layerStore.hasFreshPreview('layer_01'), true, 'layer_01 got live stub preview');
    assert.equal(h.engine.layerStore.hasFreshPreview(l2.id), true, 'layer_02 got live stub preview');
    assert.equal(h.engine.layerStore.hasFreshPreview(l3.id), false, 'OFF layer_03 skipped');
    assert.equal(h.engine.layerStore.hasFreshPreview('layer_04'), false, 'untouched layer_04 skipped');

    // Non-destructive guarantees
    assert.equal(h.engine.history.undoCount, undoBefore, 'auto-preview added 0 undo entries');
    assert.equal(h.engine.layerStore.getLayer('layer_01').editRevision, rev1Before, 'editRevision unchanged');
    assert.deepEqual(
      h.engine.layerStore.getLayerCompositeImageData('layer_01').data,
      l1CompBefore,
      'layer_01 composite input untouched by preview'
    );

    // Verify real server_timings & monotonic telemetry captured
    const metrics = h.autoPreview.getMetricsSnapshot();
    assert.equal(metrics.counters.applied, 2);
    assert.equal(metrics.summary.server_gpu_ms.count, 0, 'CPU stub does not contribute GPU time');
    for (const rec of metrics.records) {
      assert.equal(rec.server_is_test, true, 'gpu_server on CPU is a test backend');
      assert.ok(rec.server_timings && Number.isFinite(rec.server_timings.total_ms));
      assert.ok(Number.isFinite(rec.send_to_display_ms) && rec.send_to_display_ms >= 0);
    }

    // Tick 2 without edits -> 0 redundant requests
    const tick2 = h.autoPreview.tick({ reason: 'live_gpu_stub_unchanged' });
    assert.equal(tick2.dispatched.length, 0, 'unchanged layers send 0 requests on next tick');
  } finally {
    h.cleanup();
  }
});

test('Live gpu_server (--backend stub) #13: whole+lasso manual finish, outside-mask & alpha & other-layer invariance, 1-step Undo/Redo', async () => {
  const h = createLiveGpuHarness({ width: 64, height: 64 });
  try {
    h.connectionManager.registerServer({
      name: 'Live GPU Stub',
      url: liveGpuStubServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    assert.equal((await h.connectionManager.connect()).ok, true);

    // Layer 1: wood + semi-transparent edge + metal ornament
    createWoodMetalSample(h.engine, { sameColor: false, withLassoRegion: false });
    while (h.engine.layerStore.layers.length > 1) {
      h.engine.layerStore.deleteLayer(h.engine.layerStore.layers[h.engine.layerStore.layers.length - 1].id);
    }
    h.engine.layerStore._layerSeq = 1;
    const l1 = h.engine.layerStore.getLayer('layer_01');
    l1.drawingCtx.fillStyle = 'rgba(139, 90, 43, 0.5)';
    l1.drawingCtx.fillRect(6, 16, 2, 32); // semi-transparent alpha outside lasso
    h.engine.layerStore.incrementEditRevision(l1.id);

    // Layer 2: independent layer
    const l2 = h.engine.addLayer({ name: '別レイヤー' }).layer;
    l2.drawingCtx.fillStyle = '#65BBE9';
    l2.drawingCtx.fillRect(4, 4, 56, 8);
    h.engine.layerStore.incrementEditRevision(l2.id);

    h.engine.setActiveLayer(l1.id);
    const l1Before = new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData(l1.id).data);
    const l2Before = new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData(l2.id).data);

    // A) Whole-canvas finish with 64x64 reference image (within spec 64..2048) -> cancel keeps original bit-for-bit intact
    const refCanvas = mockDocument.createElement('canvas');
    refCanvas.width = 64;
    refCanvas.height = 64;
    const rctx = refCanvas.getContext('2d');
    rctx.fillStyle = '#F59E0B';
    rctx.fillRect(0, 0, 64, 64);
    h.engine.paletteStore.setReferenceImage({
      image_png_base64: stripPngDataUrlPrefix(refCanvas.toDataURL('image/png')),
      mode: 'style',
      weight: 0.65,
    });

    const wholeCand = await h.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
    assert.equal(wholeCand.status, 'ready', `live whole finish candidate ready (error: ${wholeCand.error ? wholeCand.error.message : 'none'})`);
    assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, l1Before, 'candidate non-destructive');
    await h.manualFinish.cancelCandidate();
    assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, l1Before, 'cancel preserved original');

    // B) Lasso partial finish strictly over metal ornament (x=32..55, y=16..47) -> confirm!
    h.lassoTool.setPolygon([
      [32, 16],
      [56, 16],
      [56, 48],
      [32, 48],
    ]);
    const undoBefore = h.engine.history.undoCount;
    const lassoCand = await h.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.LASSO });
    assert.equal(lassoCand.status, 'ready', 'live lasso finish candidate ready');
    assert.equal(h.manualFinish.confirmCandidate().ok, true, 'live lasso finish confirmed');
    assert.equal(h.engine.history.undoCount, undoBefore + 1, 'confirm is exactly 1 undo step');

    const l1After = h.engine.layerStore.getLayerCompositeImageData(l1.id);
    const l2After = h.engine.layerStore.getLayerCompositeImageData(l2.id);
    const maskImg = h.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64);

    // Every pixel OUTSIDE lasso (wood + semi-transparent edge + transparent background) MUST match bit-for-bit!
    let insideChanged = 0;
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const idx = (y * 64 + x) * 4;
        const inMask = maskImg.data[idx + 3] > 0;
        if (!inMask) {
          assert.equal(l1After.data[idx], l1Before[idx], `outside R changed at (${x},${y})`);
          assert.equal(l1After.data[idx + 1], l1Before[idx + 1], `outside G changed at (${x},${y})`);
          assert.equal(l1After.data[idx + 2], l1Before[idx + 2], `outside B changed at (${x},${y})`);
          assert.equal(l1After.data[idx + 3], l1Before[idx + 3], `outside A changed at (${x},${y})`);
        } else {
          // Transparent pixels inside lasso stay transparent; painted metal pixels should change RGB!
          if (l1Before[idx + 3] === 0) {
            assert.equal(l1After.data[idx + 3], 0, `transparent pixel inside lasso leaked alpha at (${x},${y})`);
          } else if (
            l1After.data[idx] !== l1Before[idx] ||
            l1After.data[idx + 1] !== l1Before[idx + 1] ||
            l1After.data[idx + 2] !== l1Before[idx + 2]
          ) {
            insideChanged += 1;
          }
        }
      }
    }
    assert.ok(insideChanged > 100, `expected stylized metal pixels inside lasso to change, got ${insideChanged}`);
    assert.deepEqual(l2After.data, l2Before, 'other layer_02 100% untouched');

    // 1-step Undo / Redo bit-for-bit parity
    const l1CommittedSnap = new Uint8ClampedArray(l1After.data);
    h.engine.undo();
    assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, l1Before, '1-step undo matches pre-commit');
    h.engine.redo();
    assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, l1CommittedSnap, '1-step redo matches post-commit');

    // Post-confirm draw + simultaneous erase of committed & drawing + next live generation
    l1.drawingCtx.fillStyle = '#DC2626';
    l1.drawingCtx.fillRect(36, 22, 8, 8);
    h.engine.layerStore.incrementEditRevision(l1.id);
    assert.deepEqual(getPx(h.engine.layerStore.getLayerCompositeImageData(l1.id), 40, 26), [220, 38, 38, 255]);

    // Erase across committed metal + new red stroke simultaneously via CanvasEngine eraser
    h.engine.setTool(TOOLS.ERASER);
    h.engine.setBrushSize(10);
    const p0 = h.engine.canvasToScreen(40, 26);
    const p1 = h.engine.canvasToScreen(44, 26);
    h.displayCanvas.dispatchEvent(new MockPointerEvent('pointerdown', { bubbles: true, cancelable: true, pointerId: 301, pointerType: 'pen', isPrimary: true, clientX: p0.clientX, clientY: p0.clientY, pressure: 0.5, button: 0, buttons: 1 }));
    h.displayCanvas.dispatchEvent(new MockPointerEvent('pointermove', { bubbles: true, cancelable: true, pointerId: 301, pointerType: 'pen', isPrimary: true, clientX: p1.clientX, clientY: p1.clientY, pressure: 0.5, button: 0, buttons: 1 }));
    h.displayCanvas.dispatchEvent(new MockPointerEvent('pointerup', { bubbles: true, cancelable: true, pointerId: 301, pointerType: 'pen', isPrimary: true, clientX: p1.clientX, clientY: p1.clientY, pressure: 0, button: 0, buttons: 0 }));
    assert.equal(getPx(h.engine.layerStore.getLayerCompositeImageData(l1.id), 42, 26)[3], 0, 'post-confirm eraser cleared committed + drawing together');

    // Next live generation accepts the post-confirm edited composite cleanly
    h.engine.paletteStore.setReferenceImage(null);
    const nextGen = await h.manualFinish.generateFinish({ layerId: l1.id, scope: FINISH_SCOPES.WHOLE });
    assert.equal(nextGen.status, 'ready', 'post-confirm next live generation succeeded');
    await h.manualFinish.cancelCandidate();
  } finally {
    h.cleanup();
  }
});

test('Live gpu_server (--backend stub) #14 & #15: save/offline-reload parity + direct & regenerate-and-export PNG exactness', async () => {
  const h = createLiveGpuHarness({ width: 64, height: 64 });
  try {
    h.connectionManager.registerServer({
      name: 'Live GPU Stub',
      url: liveGpuStubServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    assert.equal((await h.connectionManager.connect()).ok, true);

    createWoodMetalSample(h.engine, { sameColor: true, withLassoRegion: false });
    while (h.engine.layerStore.layers.length > 1) {
      h.engine.layerStore.deleteLayer(h.engine.layerStore.layers[h.engine.layerStore.layers.length - 1].id);
    }
    h.engine.layerStore._layerSeq = 1;
    const l1 = h.engine.layerStore.getLayer('layer_01');
    l1.drawingCtx.fillStyle = 'rgba(220, 38, 38, 0.45)';
    l1.drawingCtx.fillRect(6, 4, 14, 10);
    h.engine.layerStore.incrementEditRevision(l1.id);

    const l2 = h.engine.addLayer({ name: '装飾' }).layer;
    l2.drawingCtx.fillStyle = '#3B82F6';
    l2.drawingCtx.fillRect(36, 4, 20, 10);
    h.engine.layerStore.incrementEditRevision(l2.id);

    // 1. Live Regenerate-and-Export (#15) -> cancel leaves art & downloads untouched
    h.engine.setActiveLayer(l1.id);
    const beforeRegen = new Uint8ClampedArray(h.engine.layerStore.getLayerCompositeImageData(l1.id).data);
    const cancelSession = await h.storageHandle.exportController.startRegenerateAndExport({
      layerId: l1.id,
      scope: FINISH_SCOPES.WHOLE,
      prefix: 'livegpu',
    });
    assert.equal(cancelSession.ok, true);
    assert.equal(cancelSession.status, 'awaiting_confirm');
    assert.equal(h.pngDownloads.length, 0, '0 downloads before confirm');
    await cancelSession.cancel();
    assert.equal(h.pngDownloads.length, 0, '0 downloads after cancel');
    assert.deepEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id).data, beforeRegen);

    // 2. Live Regenerate-and-Export (#15) -> confirm commits & downloads 1 exact transparent PNG!
    const confirmSession = await h.storageHandle.exportController.startRegenerateAndExport({
      layerId: l1.id,
      scope: FINISH_SCOPES.WHOLE,
      prefix: 'livegpu',
    });
    assert.equal(confirmSession.status, 'awaiting_confirm');
    const confirmOut = await confirmSession.confirmAndExport();
    assert.equal(confirmOut.ok, true);
    assert.equal(confirmOut.status, 'exported');
    assert.equal(h.pngDownloads.length, 1, 'exactly 1 PNG downloaded on confirm');
    const cmpConfirmed = await compareLayerToExportedPng(
      h.engine.layerStore,
      l1.id,
      h.pngDownloads[0].blob,
      { backgrounds: ['#FFFFFF', '#111827', '#22C55E'] }
    );
    assert.equal(cmpConfirmed.exactMatch, true, 'live regenerate-and-export PNG matches committed layer bit-for-bit');
    for (const bg of cmpConfirmed.backgroundChecks) {
      assert.equal(bg.exactMatch, true, `background ${bg.color} edge match`);
    }

    // 3. Save .assetink.json (#14) -> disconnect -> wipe -> reload offline -> direct export parity (#15)!
    const preSaveDirect = await exportAllLayersDirect(h.app, {
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    const projectJson = serializeProjectToJson(h.app);
    assertProjectContainsNoSecretsOrTransient(JSON.parse(projectJson));

    h.connectionManager.disconnect();
    h.engine.newDocument(128, 128);
    const loadRes = await loadProjectIntoApp(h.app, projectJson);
    assert.equal(loadRes.ok, true, 'offline reload after live gpu_server session succeeded');

    const postReloadDirect = await exportAllLayersDirect(h.app, {
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(postReloadDirect.count, 2);

    for (let i = 0; i < 2; i += 1) {
      const a = await decodePngToImageData(preSaveDirect.items[i].blob);
      const b = await decodePngToImageData(postReloadDirect.items[i].blob);
      assert.equal(b.width, a.width);
      assert.equal(b.height, a.height);
      assert.deepEqual(b.imageData.data, a.imageData.data, `pre-save vs post-reload PNG parity (${preSaveDirect.items[i].layerId})`);
    }

    // Single direct offline export also succeeds without network
    const singleOffline = await exportLayerDirect(h.app, {
      layerId: l2.id,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(singleOffline.ok, true);
  } finally {
    h.cleanup();
  }
});

test('Regression: client.js clears timeout timer immediately when external AbortSignal aborts', async () => {
  const { checkHealth } = await import('../../web/src/api/client.js');
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;
  const activeTimers = new Set();
  globalThis.setTimeout = (fn, ms, ...args) => {
    const id = origSetTimeout(() => {
      activeTimers.delete(id);
      fn(...args);
    }, ms);
    activeTimers.add(id);
    return id;
  };
  globalThis.clearTimeout = (id) => {
    activeTimers.delete(id);
    return origClearTimeout(id);
  };
  try {
    const ac = new AbortController();
    // Simulate a stalled transport that ignores abort signal
    const pending = checkHealth('http://127.0.0.1:18000', {
      signal: ac.signal,
      timeoutMs: 120000,
      fetchImpl: () => new Promise(() => {}),
    });
    assert.equal(activeTimers.size, 1, 'timeout timer armed while request pending');
    ac.abort();
    assert.equal(activeTimers.size, 0, 'timeout timer cleared synchronously on external abort');
    void pending;
  } finally {
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
  }
});
