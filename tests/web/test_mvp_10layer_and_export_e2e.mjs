/**
 * Comprehensive headless Node.js (v24+) E2E integration suite covering:
 * - Multi-layer MVP stress & monotonic latency telemetry (#12, #16, #20):
 *   1-layer, 3-layer, and 10-layer (MAX_LAYERS) auto-preview dispatch against an
 *   ephemeral local `server.mock_server`, off/unchanged skip guarantees, >5s slow-delay
 *   edit coalescing (dispatching ONLY latest revision), out-of-order late response &
 *   deleted-layer discard (0 stale overwrites), zero Undo history growth from preview ticks,
 *   and `getMetricsSnapshot()` + `formatMetricsMarkdown()` 1:1 `request_id` correlation.
 * - Mid-flight `stopGeneration()`, `disconnect()`, 100% offline canvas editing, and
 *   `reconnect()` with strict `connectionEpoch` isolation (zero leaked responses).
 * - Modern canvas tools (#71, #79, #80, #89) + `#74` GenerationSettingsStore + `#73` JP prompts:
 *   `rect` marquee selection, `bucket` fill inside selection & inside enclosed contiguous region,
 *   `transform` move & aspect-ratio scale (cancel & commit), selection `delete`, `lasso` finish
 *   candidate discard vs confirm -> `.assetink.json` offline save/reload -> per-layer transparent
 *   8-bit RGBA PNG export verifying 0px corruption and exact alpha/pixel parity.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_mvp_10layer_and_export_e2e.mjs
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
// 1. Real RFC 2083 8-bit Straight-Alpha RGBA PNG Encoder & Decoder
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
  writeU32BE(out, 8 + dataBytes.length, crc32(out, 4, 4 + dataBytes.length));
  return out;
}

function encodeRgbaPng(rgba, width, height) {
  const ihdrData = new Uint8Array(13);
  writeU32BE(ihdrData, 0, width);
  writeU32BE(ihdrData, 4, height);
  ihdrData[8] = 8; // 8-bit
  ihdrData[9] = 6; // RGBA straight alpha
  ihdrData[10] = 0;
  ihdrData[11] = 0;
  ihdrData[12] = 0;

  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rowOut = y * (stride + 1);
    raw[rowOut] = 0; // Filter: None
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOut + 1);
  }

  const ihdr = makePngChunk('IHDR', ihdrData);
  const idat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const iend = makePngChunk('IEND', new Uint8Array(0));

  const out = new Uint8Array(PNG_SIG.length + ihdr.length + idat.length + iend.length);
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

  while (offset < bytes.length) {
    if (offset + 12 > bytes.length) throw new Error('Truncated PNG chunk');
    const len = readU32BE(bytes, offset);
    if (offset + 12 + len > bytes.length) throw new Error('Truncated PNG payload');
    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7]
    );
    const expectedCrc = readU32BE(bytes, offset + 8 + len);
    const actualCrc = crc32(bytes, offset + 4, 4 + len);
    if (expectedCrc !== actualCrc) throw new Error(`PNG CRC mismatch in ${type}`);
    const payload = bytes.subarray(offset + 8, offset + 8 + len);

    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
      bitDepth = payload[8];
      colorType = payload[9];
      interlace = payload[12];
      hasIhdr = true;
    } else if (type === 'IDAT') {
      idatChunks.push(payload);
    } else if (type === 'IEND') {
      hasIend = true;
      break;
    }
    offset += 12 + len;
  }

  if (!hasIhdr || !hasIend || idatChunks.length === 0) {
    throw new Error('Incomplete PNG');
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
  const bppMap = { 0: 1, 2: 3, 4: 2, 6: 4 };
  const bpp = bppMap[colorType];
  if (!bpp) throw new Error(`Unsupported PNG colorType=${colorType}`);

  const stride = width * bpp;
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
      else throw new Error(`Unknown PNG filter ${filterType}`);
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
      const k = i * 4;
      rgba[k] = rgba[k + 1] = rgba[k + 2] = rawRows[i];
      rgba[k + 3] = 255;
    }
  } else if (colorType === 4) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 2) {
      const k = i * 4;
      rgba[k] = rgba[k + 1] = rgba[k + 2] = rawRows[j];
      rgba[k + 3] = rawRows[j + 1];
    }
  }

  return { width, height, bitDepth, colorType, pixels: rgba };
}

// =============================================================================
// 2. Faithful Software 2D RGBA Canvas & Lightweight DOM Environment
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

function parseColor(colorStr) {
  if (typeof colorStr !== 'string') return [0, 0, 0, 255];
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
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    } else {
      buf[idx] = sr;
      buf[idx + 1] = sg;
      buf[idx + 2] = sb;
      buf[idx + 3] = sa;
    }
    return;
  }

  if (op === 'destination-out') {
    if (sa <= 0) return;
    const da = buf[idx + 3];
    if (da === 0) return;
    const outA = Math.round((da * (255 - sa)) / 255);
    if (outA <= 0) {
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    } else {
      buf[idx + 3] = outA;
    }
    return;
  }

  if (op === 'destination-in') {
    const outA = Math.round((buf[idx + 3] * sa) / 255);
    if (outA <= 0) {
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    } else {
      buf[idx + 3] = outA;
    }
    return;
  }

  if (op === 'source-in') {
    const outA = Math.round((sa * buf[idx + 3]) / 255);
    if (outA <= 0) {
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    } else {
      buf[idx] = sr;
      buf[idx + 1] = sg;
      buf[idx + 2] = sb;
      buf[idx + 3] = outA;
    }
    return;
  }

  // source-over (exact straight alpha; lossless copy when dstA === 0!)
  if (sa <= 0) return;
  const da = buf[idx + 3];
  if (sa >= 255 || da === 0) {
    buf[idx] = sr;
    buf[idx + 1] = sg;
    buf[idx + 2] = sb;
    buf[idx + 3] = sa;
    return;
  }
  const saF = sa / 255;
  const daF = da / 255;
  const outAF = saF + daF * (1 - saF);
  if (outAF <= 0) {
    buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    return;
  }
  const inv = 1 / outAF;
  const dw = daF * (1 - saF);
  buf[idx] = Math.round((sr * saF + buf[idx] * dw) * inv);
  buf[idx + 1] = Math.round((sg * saF + buf[idx + 1] * dw) * inv);
  buf[idx + 2] = Math.round((sb * saF + buf[idx + 2] * dw) * inv);
  buf[idx + 3] = Math.round(outAF * 255);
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
    this._a = 1;
    this._d = 1;
    this._e = 0;
    this._f = 0;
    this._stack = [];
    this._ops = [];
    this._clipRect = null;
  }

  _tx(x) {
    return this._a * x + this._e;
  }

  _ty(y) {
    return this._d * y + this._f;
  }

  _clipBounds() {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (!this._clipRect) return { x0: 0, y0: 0, x1: cw, y1: ch };
    return {
      x0: Math.max(0, Math.floor(this._clipRect.x0)),
      y0: Math.max(0, Math.floor(this._clipRect.y0)),
      x1: Math.min(cw, Math.ceil(this._clipRect.x1)),
      y1: Math.min(ch, Math.ceil(this._clipRect.y1)),
    };
  }

  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      a: this._a,
      d: this._d,
      e: this._e,
      f: this._f,
      clipRect: this._clipRect ? { ...this._clipRect } : null,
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
    this._a = st.a;
    this._d = st.d;
    this._e = st.e;
    this._f = st.f;
    this._clipRect = st.clipRect;
  }

  setTransform(a, _b, _c, d, e, f) {
    this._a = Number(a) || 1;
    this._d = Number(d) || 1;
    this._e = Number(e) || 0;
    this._f = Number(f) || 0;
  }

  resetTransform() {
    this._a = 1;
    this._d = 1;
    this._e = 0;
    this._f = 0;
  }

  scale(sx, sy) {
    this._a *= sx;
    this._d *= sy;
  }

  translate(tx, ty) {
    this._e += this._a * tx;
    this._f += this._d * ty;
  }

  setLineDash() {}
  createPattern() {
    return {};
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }
  strokeRect() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}

  beginPath() {
    this._ops = [];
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

  arc(cx, cy, r) {
    this._ops.push({ type: 'arc', cx, cy, r });
  }

  clip() {
    const rOp = this._ops.find((o) => o.type === 'rect');
    if (rOp) {
      const x0 = this._tx(rOp.x);
      const y0 = this._ty(rOp.y);
      const x1 = this._tx(rOp.x + rOp.w);
      const y1 = this._ty(rOp.y + rOp.h);
      this._clipRect = {
        x0: Math.min(x0, x1),
        y0: Math.min(y0, y1),
        x1: Math.max(x0, x1),
        y1: Math.max(y0, y1),
      };
    }
  }

  clearRect(x, y, w, h) {
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const clip = this._clipBounds();
    const x0 = Math.max(clip.x0, Math.floor(this._tx(x)));
    const y0 = Math.max(clip.y0, Math.floor(this._ty(y)));
    const x1 = Math.min(clip.x1, Math.ceil(this._tx(x + w)));
    const y1 = Math.min(clip.y1, Math.ceil(this._ty(y + h)));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const p = row + px * 4;
        buf[p] = buf[p + 1] = buf[p + 2] = buf[p + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    if (typeof this.fillStyle !== 'string') return;
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const clip = this._clipBounds();
    const x0 = Math.max(clip.x0, Math.floor(this._tx(x)));
    const y0 = Math.max(clip.y0, Math.floor(this._ty(y)));
    const x1 = Math.min(clip.x1, Math.ceil(this._tx(x + w)));
    const y1 = Math.min(clip.y1, Math.ceil(this._ty(y + h)));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }

  fill() {
    if (typeof this.fillStyle !== 'string') return;
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const clip = this._clipBounds();

    const arcOps = this._ops.filter((o) => o.type === 'arc');
    if (arcOps.length > 0) {
      for (const arc of arcOps) {
        const cx = this._tx(arc.cx);
        const cy = this._ty(arc.cy);
        const rad = arc.r * Math.abs(this._a);
        const r2 = rad * rad;
        const x0 = Math.max(clip.x0, Math.floor(cx - rad));
        const x1 = Math.min(clip.x1 - 1, Math.ceil(cx + rad));
        const y0 = Math.max(clip.y0, Math.floor(cy - rad));
        const y1 = Math.min(clip.y1 - 1, Math.ceil(cy + rad));
        for (let py = y0; py <= y1; py += 1) {
          const dy = py + 0.5 - cy;
          const row = py * cw * 4;
          for (let px = x0; px <= x1; px += 1) {
            const dx = px + 0.5 - cx;
            if (dx * dx + dy * dy <= r2) {
              blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
            }
          }
        }
      }
      return;
    }

    const poly = [];
    for (const op of this._ops) {
      if (op.type === 'moveTo' || op.type === 'lineTo') {
        poly.push({ x: this._tx(op.x), y: this._ty(op.y) });
      }
    }
    if (poly.length < 3) return;
    for (let py = clip.y0; py < clip.y1; py += 1) {
      const row = py * cw * 4;
      for (let px = clip.x0; px < clip.x1; px += 1) {
        if (pointInPolygonNonZero(px + 0.5, py + 0.5, poly)) {
          blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
        }
      }
    }
  }

  stroke() {
    if (typeof this.strokeStyle !== 'string') return;
    const [r, g, b, a] = parseColor(this.strokeStyle);
    const effA = Math.round(a * this.globalAlpha);
    const radius = Math.max(0.5, (this.lineWidth * Math.abs(this._a)) / 2);
    const r2 = radius * radius;
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const clip = this._clipBounds();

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
      const x0 = Math.max(clip.x0, Math.floor(Math.min(x1, x2) - radius));
      const xMax = Math.min(clip.x1 - 1, Math.ceil(Math.max(x1, x2) + radius));
      const y0 = Math.max(clip.y0, Math.floor(Math.min(y1, y2) - radius));
      const yMax = Math.min(clip.y1 - 1, Math.ceil(Math.max(y1, y2) + radius));
      for (let py = y0; py <= yMax; py += 1) {
        const pcy = py + 0.5;
        const row = py * cw * 4;
        for (let px = x0; px <= xMax; px += 1) {
          const pcx = px + 0.5;
          const t = len2 > 1e-9 ? Math.max(0, Math.min(1, ((pcx - x1) * dx + (pcy - y1) * dy) / len2)) : 0;
          const ddx = pcx - (x1 + t * dx);
          const ddy = pcy - (y1 + t * dy);
          if (ddx * ddx + ddy * ddy <= r2) {
            blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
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

    if (args.length === 2) [dx, dy] = args;
    else if (args.length === 4) [dx, dy, dw, dh] = args;
    else if (args.length >= 8) [sx, sy, sw, sh, dx, dy, dw, dh] = args;
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return;

    const cw = this.canvas.width;
    const src = source._pixels;
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    const clip = this._clipBounds();
    const destX0 = this._tx(dx);
    const destY0 = this._ty(dy);
    const destX1 = this._tx(dx + dw);
    const destY1 = this._ty(dy + dh);
    const destW = destX1 - destX0;
    const destH = destY1 - destY0;
    if (destW <= 0 || destH <= 0) return;

    const needsZeroOutside = op === 'destination-in' || op === 'source-in' || op === 'copy';
    const isIdentity =
      Math.abs(destW - sw) < 1e-6 &&
      Math.abs(destH - sh) < 1e-6 &&
      Math.abs(destX0 - Math.round(destX0)) < 1e-6 &&
      Math.abs(destY0 - Math.round(destY0)) < 1e-6;

    if (isIdentity && !needsZeroOutside) {
      const ox = Math.round(destX0);
      const oy = Math.round(destY0);
      const xStart = Math.max(clip.x0, ox);
      const yStart = Math.max(clip.y0, oy);
      const xEnd = Math.min(clip.x1, ox + sw);
      const yEnd = Math.min(clip.y1, oy + sh);
      const gA = this.globalAlpha;
      for (let py = yStart; py < yEnd; py += 1) {
        const srcY = Math.trunc(sy) + (py - oy);
        if (srcY < 0 || srcY >= shFull) continue;
        const dstRow = py * cw * 4;
        const srcRow = srcY * swFull * 4;
        for (let px = xStart; px < xEnd; px += 1) {
          const srcX = Math.trunc(sx) + (px - ox);
          if (srcX < 0 || srcX >= swFull) continue;
          const sIdx = srcRow + srcX * 4;
          const sa = gA === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gA);
          if (sa === 0) continue;
          blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
        }
      }
      return;
    }

    const xStart = needsZeroOutside ? clip.x0 : Math.max(clip.x0, Math.floor(destX0));
    const yStart = needsZeroOutside ? clip.y0 : Math.max(clip.y0, Math.floor(destY0));
    const xEnd = needsZeroOutside ? clip.x1 : Math.min(clip.x1, Math.ceil(destX1));
    const yEnd = needsZeroOutside ? clip.y1 : Math.min(clip.y1, Math.ceil(destY1));
    const gA = this.globalAlpha;

    for (let py = yStart; py < yEnd; py += 1) {
      const dstRow = py * cw * 4;
      const v = (py + 0.5 - destY0) / destH;
      const srcY = Math.floor(sy + v * sh);
      const inY = v >= 0 && v < 1 && srcY >= 0 && srcY < shFull;
      const srcRow = inY ? srcY * swFull * 4 : 0;
      for (let px = xStart; px < xEnd; px += 1) {
        const u = (px + 0.5 - destX0) / destW;
        const srcX = Math.floor(sx + u * sw);
        if (!inY || u < 0 || u >= 1 || srcX < 0 || srcX >= swFull) {
          if (needsZeroOutside) blendPixel(dst, dstRow + px * 4, 0, 0, 0, 0, op);
          continue;
        }
        const sIdx = srcRow + srcX * 4;
        const sa = gA === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gA);
        if (sa === 0 && !needsZeroOutside) continue;
        blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
      }
    }
  }

  createImageData(w, h) {
    return new SoftImageData(Math.max(1, Math.floor(w)), Math.max(1, Math.floor(h)));
  }

  getImageData(x, y, w, h) {
    const out = new SoftImageData(w, h);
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

  putImageData(imgData, dx = 0, dy = 0) {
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

const objectUrlMap = new Map();
let objectUrlSeq = 0;

class MockEventTarget {
  constructor() {
    this._listeners = new Map();
  }

  addEventListener(type, fn, options = false) {
    if (typeof fn !== 'function') return;
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    const list = this._listeners.get(type);
    if (!list.some((e) => e.fn === fn && e.capture === capture)) {
      list.push({ fn, capture });
    }
  }

  removeEventListener(type, fn, options = false) {
    const capture = typeof options === 'boolean' ? options : Boolean(options && options.capture);
    const list = this._listeners.get(type);
    if (!list) return;
    const idx = list.findIndex((e) => e.fn === fn && e.capture === capture);
    if (idx !== -1) list.splice(idx, 1);
  }

  dispatchEvent(event) {
    const list = this._listeners.get(event.type);
    if (!list) return true;
    for (const entry of [...list]) {
      entry.fn.call(this, event);
    }
    return !event.defaultPrevented;
  }
}

class MockElement extends MockEventTarget {
  constructor(tagName) {
    super();
    this.tagName = tagName.toUpperCase();
    this.style = {};
    this.children = [];
    this.parentNode = null;
    this.clientWidth = 640;
    this.clientHeight = 480;
    this._attrs = new Map();
    this.classList = {
      _set: new Set(),
      add(...ns) {
        for (const n of ns) if (n) this._set.add(n);
      },
      remove(...ns) {
        for (const n of ns) this._set.delete(n);
      },
      toggle(n, force) {
        const next = force === undefined ? !this._set.has(n) : Boolean(force);
        if (next) this._set.add(n);
        else this._set.delete(n);
        return next;
      },
      contains(n) {
        return this._set.has(n);
      },
    };
  }

  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  remove() {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx !== -1) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }

  setAttribute(k, v) {
    this._attrs.set(k, String(v));
  }

  getAttribute(k) {
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }

  getBoundingClientRect() {
    return {
      left: 0,
      top: 0,
      width: this.clientWidth,
      height: this.clientHeight,
      right: this.clientWidth,
      bottom: this.clientHeight,
    };
  }

  setPointerCapture() {}
  releasePointerCapture() {}
  hasPointerCapture() {
    return false;
  }
  closest() {
    return null;
  }
  querySelector() {
    return null;
  }
  querySelectorAll() {
    return [];
  }
}

class SoftCanvasElement extends MockElement {
  constructor() {
    super('canvas');
    this._width = 300;
    this._height = 150;
    this._pixels = new Uint8ClampedArray(300 * 150 * 4);
    this._ctx = new Soft2DContext(this);
  }

  get width() {
    return this._width;
  }

  set width(val) {
    const next = Math.max(0, Math.floor(Number(val) || 0));
    this._width = next;
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width * this._height) * 4);
  }

  get height() {
    return this._height;
  }

  set height(val) {
    const next = Math.max(0, Math.floor(Number(val) || 0));
    this._height = next;
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width * this._height) * 4);
  }

  getContext(type) {
    if (type !== '2d') return null;
    return this._ctx;
  }

  toDataURL(mime = 'image/png') {
    if (mime !== 'image/png') throw new Error(`Unsupported mime ${mime}`);
    const png = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(png).toString('base64')}`;
  }

  toBlob(cb, mime = 'image/png') {
    try {
      const png = encodeRgbaPng(this._pixels, this._width, this._height);
      const blob = new Blob([png], { type: mime });
      queueMicrotask(() => cb(blob));
    } catch {
      queueMicrotask(() => cb(null));
    }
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

  set src(value) {
    this._src = String(value || '');
    const runDecode = async () => {
      try {
        let bytes;
        if (this._src.startsWith('data:image/png;base64,')) {
          bytes = new Uint8Array(Buffer.from(this._src.slice('data:image/png;base64,'.length), 'base64'));
        } else if (this._src.startsWith('blob:') && objectUrlMap.has(this._src)) {
          const blob = objectUrlMap.get(this._src);
          bytes = new Uint8Array(await blob.arrayBuffer());
        } else {
          throw new Error(`Unsupported Image.src: ${this._src.slice(0, 48)}`);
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
    };
    queueMicrotask(runDecode);
  }
}

function installHeadlessDom() {
  const doc = new MockEventTarget();
  doc.body = new MockElement('body');
  doc.activeElement = null;
  doc.createElement = (tag) =>
    String(tag).toLowerCase() === 'canvas' ? new SoftCanvasElement() : new MockElement(tag);
  doc.getElementById = () => null;
  doc.querySelector = () => null;
  doc.querySelectorAll = () => [];

  const win = new MockEventTarget();
  win.document = doc;
  win.devicePixelRatio = 1;
  win.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  win.requestAnimationFrame = (cb) => setTimeout(() => cb(performance.now()), 0);
  win.cancelAnimationFrame = (id) => clearTimeout(id);

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.Image = MockImage;
  globalThis.ImageData = SoftImageData;
  globalThis.ResizeObserver = win.ResizeObserver;
  globalThis.requestAnimationFrame = win.requestAnimationFrame;
  globalThis.cancelAnimationFrame = win.cancelAnimationFrame;

  const origCreateObjUrl = URL.createObjectURL;
  const origRevokeObjUrl = URL.revokeObjectURL;
  URL.createObjectURL = (blob) => {
    objectUrlSeq += 1;
    const url = `blob:assetink-e2e-${objectUrlSeq}`;
    objectUrlMap.set(url, blob);
    return url;
  };
  URL.revokeObjectURL = (url) => {
    objectUrlMap.delete(url);
  };

  return () => {
    objectUrlMap.clear();
    URL.createObjectURL = origCreateObjUrl;
    URL.revokeObjectURL = origRevokeObjUrl;
  };
}

const restoreDom = installHeadlessDom();

// Import REAL production ES modules AFTER headless DOM globals are installed
const { ASPECT_RATIOS, fitLongEdge } = await import('../../web/src/canvas/renderDimensions.js');
const { renderOptions, renderVisibleLayers } = await import('../../web/src/editor/finalRender.js');
const { LayerStore, MAX_LAYERS } = await import('../../web/src/canvas/layerStore.js');
const { PaletteStore } = await import('../../web/src/canvas/paletteStore.js');
const { CanvasEngine, TOOLS } = await import('../../web/src/canvas/engine.js');
const { LassoTool, SELECTION_MODES } = await import('../../web/src/editor/lassoTool.js');
const { ConnectionManager, CONNECTION_STATES } = await import('../../web/src/editor/connectionManager.js');
const { AutoPreviewScheduler } = await import('../../web/src/editor/autoPreviewScheduler.js');
const { ManualFinishController, FINISH_SCOPES } = await import('../../web/src/editor/manualFinishController.js');
const { GenerationSettingsStore } = await import('../../web/src/editor/generationSettingsStore.js');
const {
  serializeProjectToJson,
  assertProjectContainsNoSecretsOrTransient,
} = await import('../../web/src/storage/projectFormat.js');
const { loadProjectIntoApp } = await import('../../web/src/storage/projectStorage.js');
const {
  exportLayerDirect,
  exportAllLayersDirect,
  compareLayerToExportedPng,
} = await import('../../web/src/storage/pngExport.js');

// =============================================================================
// 3. Ephemeral `server.mock_server` Subprocess Lifecycle (Zero Lingering Procs!)
// =============================================================================

const activeChildren = new Set();

process.on('exit', () => {
  for (const child of activeChildren) {
    try {
      if (child.exitCode === null && !child.killed) {
        child.kill('SIGKILL');
      }
    } catch {
      // Ignore already exited
    }
  }
});

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

async function waitForHealth(baseUrl, timeoutMs = 8000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.ok) {
        const body = await res.json();
        if (body && body.status === 'ready') return body;
      }
    } catch (err) {
      lastErr = err;
    }
    await new Promise((r) => setTimeout(r, 40));
  }
  throw new Error(`mock_server failed to become ready at ${baseUrl}: ${lastErr}`);
}

async function startEphemeralMockServer({ maxConcurrent = 12 } = {}) {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const stderrChunks = [];
  const child = spawn(
    'python3',
    ['-B', '-m', 'server.mock_server', '--host', '127.0.0.1', '--port', String(port), '--max-concurrent', String(maxConcurrent), '--quiet'],
    {
      cwd: REPO_ROOT,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );
  activeChildren.add(child);
  child.stderr.on('data', (chunk) => stderrChunks.push(chunk.toString('utf8')));

  const stop = async () => {
    if (child.exitCode !== null) {
      activeChildren.delete(child);
      return;
    }
    await new Promise((resolve) => {
      const killer = setTimeout(() => {
        try {
          if (child.exitCode === null) child.kill('SIGKILL');
        } catch {
          // Ignore
        }
      }, 2000);
      child.once('exit', () => {
        clearTimeout(killer);
        activeChildren.delete(child);
        resolve();
      });
      try {
        child.kill('SIGTERM');
      } catch {
        clearTimeout(killer);
        activeChildren.delete(child);
        resolve();
      }
    });
  };

  try {
    await waitForHealth(baseUrl);
  } catch (err) {
    await stop();
    throw new Error(`${err.message}\nstderr:\n${stderrChunks.join('')}`);
  }

  return { baseUrl, port, child, stop };
}

// =============================================================================
// 4. Shared E2E Harness Factory & Pixel Helpers
// =============================================================================

function createE2EWorkspace({
  width = 64,
  height = 64,
  serverUrl,
  nowMs = null,
  mockOptionsProvider = null,
  dispatchCoalescedOnSettle = true,
} = {}) {
  const viewport = document.createElement('div');
  viewport.clientWidth = 640;
  viewport.clientHeight = 480;
  const displayCanvas = document.createElement('canvas');
  viewport.appendChild(displayCanvas);
  document.body.appendChild(viewport);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: viewport,
    width,
    height,
    dprProvider: () => 1,
  });
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  // Assert real LayerStore & PaletteStore instances are backing the engine
  assert.ok(engine.layerStore instanceof LayerStore);
  assert.ok(engine.paletteStore instanceof PaletteStore);

  const generationSettings = new GenerationSettingsStore();
  const connectionManager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    generationSettings,
    storage: null, // isolated in-memory server registry
  });
  generationSettings.attachConnectionManager(connectionManager);

  const lassoTool = new LassoTool({
    engine,
    layerStore: engine.layerStore,
    root: viewport,
  });
  engine.setSelectionController(lassoTool);

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    generationSettings,
    intervalMs: 5000,
    nowMs: nowMs || (() => performance.now()),
    autoStart: false, // deterministic explicit tick control
    dispatchCoalescedOnSettle,
    mockOptionsProvider,
  });

  const manualFinish = new ManualFinishController({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    generationSettings,
    lassoTool,
  });

  if (serverUrl) {
    connectionManager.registerServer({
      name: 'Ephemeral Mock Server',
      url: serverUrl,
      kindHint: 'mock',
      select: true,
    });
  }

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    generationSettings,
  };

  return {
    app,
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    lassoTool,
    connectionManager,
    autoPreview,
    manualFinish,
    generationSettings,
    cleanup() {
      manualFinish.destroy();
      autoPreview.destroy();
      lassoTool.destroy();
      connectionManager.destroy();
      generationSettings.destroy();
      engine.destroy();
      viewport.remove();
    },
  };
}

function paintRectOnLayer(layerStore, layerId, x, y, w, h, color, maskIndex = null) {
  const layer = layerStore.getLayer(layerId);
  assert.ok(layer, `Expected layer ${layerId} to exist`);
  layer.drawingCtx.fillStyle = color;
  layer.drawingCtx.fillRect(x, y, w, h);
  if (maskIndex !== null && maskIndex > 0) {
    for (let py = y; py < y + h; py += 1) {
      for (let px = x; px < x + w; px += 1) {
        layer.semanticMask.data[py * layerStore.width + px] = maskIndex;
      }
    }
  }
  return layerStore.incrementEditRevision(layerId);
}

function getRgba(imgData, x, y) {
  const i = (y * imgData.width + x) * 4;
  return [imgData.data[i], imgData.data[i + 1], imgData.data[i + 2], imgData.data[i + 3]];
}

function countDiffPixels(dataA, dataB) {
  assert.equal(dataA.length, dataB.length);
  let diff = 0;
  for (let i = 0; i < dataA.length; i += 4) {
    if (
      dataA[i] !== dataB[i] ||
      dataA[i + 1] !== dataB[i + 1] ||
      dataA[i + 2] !== dataB[i + 2] ||
      dataA[i + 3] !== dataB[i + 3]
    ) {
      diff += 1;
    }
  }
  return diff;
}

function countInvalidTransparentPixels(data) {
  let bad = 0;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] === 0 && (data[i] !== 0 || data[i + 1] !== 0 || data[i + 2] !== 0)) {
      bad += 1;
    }
  }
  return bad;
}

function makeRawPngBase64(width, height, fillFn) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a] = fillFn(x, y);
      const o = (y * width + x) * 4;
      rgba[o] = r;
      rgba[o + 1] = g;
      rgba[o + 2] = b;
      rgba[o + 3] = a;
    }
  }
  return Buffer.from(encodeRgbaPng(rgba, width, height)).toString('base64');
}

// =============================================================================
// 5. E2E Test Suite (Single Ephemeral mock_server.py Shared & Always Killed!)
// =============================================================================

let mockServer = null;

test.before(async () => {
  mockServer = await startEphemeralMockServer({ maxConcurrent: 12 });
});

test.after(async () => {
  try {
    if (mockServer) {
      await mockServer.stop();
      mockServer = null;
    }
  } finally {
    restoreDom();
  }
});

test('Final Render preserves preset ratios and respects each server dimension limit', () => {
  for (const { w, h } of ASPECT_RATIOS) {
    for (const [x, y] of [[w, h], [h, w]]) {
      const editing = fitLongEdge(x, y);
      assert.equal(Math.max(editing.width, editing.height), 1024);
      for (const { width, height, edge } of renderOptions(editing)) {
        assert.equal(Math.max(width, height), edge);
        assert.ok(Math.abs(width - x * edge / Math.max(x, y)) <= 0.5);
        assert.ok(Math.abs(height - y * edge / Math.max(x, y)) <= 0.5);
      }
    }
  }
  const caps = { resolution: { max_width: 1536, max_height: 1024 } };
  assert.deepEqual(renderOptions(fitLongEdge(3, 2), caps).map(o => o.supported), [true, true, false, false]);
  assert.deepEqual(renderOptions(fitLongEdge(2, 3), caps).map(o => o.supported), [true, false, false, false]);
  assert.deepEqual(renderOptions({ width: 4096, height: 64 }).map(o => o.supported), [false, false, false, true]);
  assert.ok(renderOptions(fitLongEdge(1, 1), { modes: { finish: { supported: false } } }).every(o => !o.supported));
});

test('Max uses one native finish when supported, otherwise covers the output with overlapping tiles', () => {
  const square = fitLongEdge(1, 1);
  const native = { resolution: { max_width: 4096, max_height: 4096 } };
  assert.deepEqual(renderOptions(square, native).at(-1), {
    width: 4096, height: 4096, edge: 4096, tiles: null, supported: true,
  });
  for (const [canvas, count] of [[square, 9], [fitLongEdge(3, 2), 6], [fitLongEdge(1, 2), 3]]) {
    const { width, height, tiles, supported } = renderOptions(canvas).at(-1);
    assert.ok(supported);
    assert.equal(tiles.length, count);
    assert.equal(tiles[0].x, 0);
    assert.equal(tiles[0].y, 0);
    assert.equal(tiles.at(-1).x + tiles.at(-1).width, width);
    assert.equal(tiles.at(-1).y + tiles.at(-1).height, height);
    for (const tile of tiles) {
      assert.ok(tile.width <= 2048 && tile.height <= 2048);
      if (tile.x) assert.ok(tiles.some(t => t.y === tile.y && t.x + t.width === tile.x + 256));
      if (tile.y) assert.ok(tiles.some(t => t.x === tile.x && t.y + t.height === tile.y + 256));
    }
  }
});

test('Max uses distinct finish requests and stops between tiles on cancel', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  const ws = createE2EWorkspace({ width: 2048, height: 64, serverUrl: mockServer.baseUrl });
  try {
    const { connectionManager, layerStore } = ws;
    assert.ok((await connectionManager.connect()).ok);
    paintRectOnLayer(layerStore, layerStore.getActiveLayer().id, 0, 0, 2048, 64, '#ff8844');
    const jobs = [];
    const progress = [];
    connectionManager.on('generation:start', job => jobs.push(job.requestId));
    const controller = new AbortController();
    const { blob } = await renderVisibleLayers(ws.app, 4096, {
      signal: controller.signal, onProgress: (...args) => progress.push(args),
    });
    const png = decodePngToRgba(new Uint8Array(await blob.arrayBuffer()));
    assert.deepEqual([png.width, png.height], [4096, 128]);
    assert.deepEqual(progress, [[1, 1, 1, 3], [1, 1, 2, 3], [1, 1, 3, 3]]);
    assert.equal(new Set(jobs).size, 3);
    await assert.rejects(renderVisibleLayers(ws.app, 4096, {
      signal: controller.signal,
      onProgress: (index, total, part) => { if (part === 2) controller.abort(); },
    }), { name: 'AbortError' });
    assert.equal(jobs.length, 4);
  } finally {
    ws.cleanup();
  }
});

test('Final Render sends only visible artwork for finish and exports one transparent PNG without changing edits', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  const ws = createE2EWorkspace({ width: 128, height: 64, serverUrl: mockServer.baseUrl });
  try {
    const { connectionManager, layerStore, engine } = ws;
    assert.ok((await connectionManager.connect()).ok);
    const jobs = [];
    connectionManager.on('generation:start', job => jobs.push([job.layerId, job.mode]));
    const bottom = layerStore.getActiveLayer();
    const top = engine.addLayer().layer;
    const hidden = engine.addLayer().layer;
    engine.setLayerVisible(hidden.id, false);
    engine.addLayer();
    paintRectOnLayer(layerStore, hidden.id, 0, 0, 128, 64, '#FFFFFF');
    const render = (signal = new AbortController().signal) => renderVisibleLayers(ws.app, 1024, { signal });
    await assert.rejects(render(), /No visible artwork/);
    assert.equal(jobs.length, 0);
    paintRectOnLayer(layerStore, bottom.id, 10, 10, 30, 30, '#ff8844');
    paintRectOnLayer(layerStore, top.id, 80, 10, 30, 30, '#0088ff');
    const snapshot = () => layerStore.getLayers().map(l => layerStore.exportLayerApiInput(l.id));
    const before = snapshot();
    const history = engine.history.undoCount;
    const { blob } = await render();
    const png = decodePngToRgba(new Uint8Array(await blob.arrayBuffer()));
    assert.deepEqual([png.width, png.height], [1024, 512]);
    assert.deepEqual(jobs, [[bottom.id, 'finish'], [top.id, 'finish']]);
    const alpha = (x, y) => png.pixels[(y * png.width + x) * 4 + 3];
    assert.equal(alpha(0, 0), 0);
    assert.equal(alpha(160, 160), 255);
    assert.equal(alpha(720, 160), 255);
    assert.deepEqual(snapshot(), before);
    assert.equal(engine.history.undoCount, history);

    const controller = new AbortController();
    const pending = render(controller.signal);
    controller.abort();
    await assert.rejects(pending, { name: 'AbortError' });
    assert.equal(jobs.length, 3, 'cancel stops before the next visible layer');
    assert.deepEqual(snapshot(), before);
  } finally {
    ws.cleanup();
  }
});

test('E2E #1: 1-layer & 3-layer auto-preview dispatch, OFF/unchanged skip, GenerationSettingsStore strength, and 0 Undo growth', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  await fetch(`${mockServer.baseUrl}/_mock/config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_concurrent_jobs: 12 }),
  });
  const ws = createE2EWorkspace({ width: 64, height: 64, serverUrl: mockServer.baseUrl });
  try {
    const conn = await ws.connectionManager.connect();
    assert.equal(conn.ok, true);
    assert.equal(ws.connectionManager.connectionState, CONNECTION_STATES.CONNECTED);
    assert.equal(ws.connectionManager.serverStatus, 'ready');

    // --- 1-layer dispatch ---
    const undoStart = ws.engine.history.undoCount;
    paintRectOnLayer(ws.layerStore, 'layer_01', 8, 8, 24, 24, '#66CCEE');
    const compBefore = new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData('layer_01').data);
    const revBefore = ws.layerStore.getLayer('layer_01').editRevision;

    const t1 = ws.autoPreview.tick({ reason: '1layer_first' });
    assert.equal(t1.dispatched.length, 1);
    assert.equal(t1.dispatched[0].layerId, 'layer_01');
    await Promise.all(t1.promises);

    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(ws.engine.history.undoCount, undoStart, 'Auto-preview never grows Undo history');
    assert.equal(ws.layerStore.getLayer('layer_01').editRevision, revBefore);
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData('layer_01').data, compBefore);

    // Unchanged 1-layer tick -> 0 requests
    const t2 = ws.autoPreview.tick({ reason: '1layer_unchanged' });
    assert.equal(t2.dispatched.length, 0);

    // --- 3-layer dispatch (layer_01 unchanged ON, layer_02 dirty ON, layer_03 dirty OFF) ---
    const l2 = ws.engine.addLayer({ name: 'Layer 2 Active', autoPreviewEnabled: true }).layer;
    const l3 = ws.engine.addLayer({ name: 'Layer 3 Draft OFF' }).layer;
    ws.engine.setLayerAutoPreview(l3.id, false);
    paintRectOnLayer(ws.layerStore, l2.id, 34, 8, 20, 20, '#F472B6');
    paintRectOnLayer(ws.layerStore, l3.id, 8, 36, 48, 16, '#94A3B8');

    const undoBefore3 = ws.engine.history.undoCount;
    const t3 = ws.autoPreview.tick({ reason: '3layer_mixed' });
    assert.equal(t3.dispatched.length, 1, 'Only dirty ON layer_02 dispatched');
    assert.equal(t3.dispatched[0].layerId, l2.id);
    assert.ok(t3.skipped.some((s) => s.layerId === 'layer_01' && s.reason === 'unchanged'));
    assert.ok(t3.skipped.some((s) => s.layerId === l3.id && s.reason === 'layer_auto_preview_off'));
    await Promise.all(t3.promises);

    assert.equal(ws.layerStore.hasFreshPreview(l2.id), true);
    assert.equal(ws.layerStore.hasFreshPreview(l3.id), false, 'OFF layer never receives preview');
    assert.equal(ws.engine.history.undoCount, undoBefore3, '3-layer auto-preview added 0 Undo entries');

    // Changing GenerationSettingsStore.strength dirties ONLY ON painted layers (layer_01, layer_02; NOT OFF layer_03)
    const svBefore = ws.autoPreview.settingsVersion;
    ws.generationSettings.setStrength(0.72);
    assert.ok(ws.autoPreview.settingsVersion > svBefore);

    const t4 = ws.autoPreview.tick({ reason: '3layer_strength_change' });
    assert.equal(t4.dispatched.length, 2);
    assert.deepEqual(
      t4.dispatched.map((d) => d.layerId).sort(),
      ['layer_01', l2.id].sort()
    );
    await Promise.all(t4.promises);
    assert.equal(ws.layerStore.hasFreshPreview(l3.id), false);
    assert.equal(ws.engine.history.undoCount, undoBefore3);
  } finally {
    ws.cleanup();
  }
});

test('E2E #2: 10-layer stress auto-preview dispatch + monotonic metrics snapshot & formatMetricsMarkdown 1:1 request_id correlation', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  await fetch(`${mockServer.baseUrl}/_mock/config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_concurrent_jobs: 12 }),
  });

  // Combine monotonic real performance.now() with deterministic simulated poll offset so
  // edit_to_display_ms captures realistic 5s interval wait while send_to_display_ms captures true HTTP+decode time.
  let virtualWaitOffsetMs = 0;
  const monotonicNow = () => performance.now() + virtualWaitOffsetMs;

  const ws = createE2EWorkspace({
    width: 64,
    height: 64,
    serverUrl: mockServer.baseUrl,
    nowMs: monotonicNow,
  });

  try {
    assert.equal((await ws.connectionManager.connect()).ok, true);

    // Configure two distinct same-color #66CCEE materials (JP names) + per-material reference on matA
    const matA = ws.paletteStore.addMaterial({
      name: '薬瓶',
      prompt: 'コルク栓のある丸いガラスの薬瓶',
      color: '#66CCEE',
    }).material;
    const matB = ws.paletteStore.addMaterial({
      name: '六角柱の水晶',
      prompt: '',
      color: '#66CCEE',
    }).material;
    const floralRefB64 = makeRawPngBase64(32, 32, (x, y) => ((x + y) % 4 < 2 ? [245, 220, 235, 255] : [102, 204, 238, 255]));
    ws.paletteStore.setMaterialReference(matA.id, {
      image_png_base64: floralRefB64,
      mode: 'pattern',
      weight: 0.7,
    });

    // Build all MAX_LAYERS (10) layers:
    // - 6 ON & edited: layer_01, layer_02, layer_04, layer_06, layer_08, layer_10
    // - 2 OFF & edited: layer_03, layer_07  (MUST send 0 requests)
    // - 2 ON & untouched: layer_05, layer_09 (MUST send 0 requests)
    for (let i = 2; i <= MAX_LAYERS; i += 1) {
      const added = ws.engine.addLayer({
        name: `Layer ${String(i).padStart(2, '0')}`,
        autoPreviewEnabled: true,
      });
      assert.equal(added.ok, true);
    }
    assert.equal(ws.layerStore.getLayers().length, 10);

    const activeIds = ['layer_01', 'layer_02', 'layer_04', 'layer_06', 'layer_08', 'layer_10'];
    const offIds = ['layer_03', 'layer_07'];
    const untouchedIds = ['layer_05', 'layer_09'];

    for (const id of offIds) {
      ws.engine.setLayerAutoPreview(id, false);
    }

    // Paint same-color distinct materials on layer_01
    paintRectOnLayer(ws.layerStore, 'layer_01', 6, 8, 20, 20, '#66CCEE', matA.maskIndex);
    paintRectOnLayer(ws.layerStore, 'layer_01', 34, 8, 20, 20, '#66CCEE', matB.maskIndex);
    const colors = ['#EF4444', '#F59E0B', '#10B981', '#3B82F6', '#8B5CF6'];
    activeIds.slice(1).forEach((id, idx) => {
      paintRectOnLayer(ws.layerStore, id, 6 + idx * 9, 34, 10, 14, colors[idx % colors.length]);
    });
    for (const id of offIds) {
      paintRectOnLayer(ws.layerStore, id, 4, 4, 12, 8, '#64748B');
    }

    // Simulate 1.2s elapsed between edits and the 5s tick
    virtualWaitOffsetMs += 1200;
    const undoBefore = ws.engine.history.undoCount;

    const tick1 = ws.autoPreview.tick({ reason: '10layer_initial' });
    assert.equal(tick1.dispatched.length, 6, 'Exactly 6 dirty ON layers dispatched out of 10');
    assert.deepEqual(
      tick1.dispatched.map((d) => d.layerId).sort(),
      [...activeIds].sort()
    );
    await Promise.all(tick1.promises);

    for (const id of activeIds) {
      assert.equal(ws.layerStore.hasFreshPreview(id), true, `${id} should have fresh preview`);
    }
    for (const id of [...offIds, ...untouchedIds]) {
      assert.equal(ws.layerStore.hasFreshPreview(id), false, `${id} must never be dispatched`);
    }
    assert.equal(ws.engine.history.undoCount, undoBefore, '10-layer auto-preview added 0 Undo entries');

    // Unchanged tick -> 0 requests across all 10 layers
    virtualWaitOffsetMs += 5000;
    const tick2 = ws.autoPreview.tick({ reason: '10layer_unchanged' });
    assert.equal(tick2.dispatched.length, 0);

    // Edit ONLY 2 of the 10 layers -> next tick dispatches strictly those 2
    paintRectOnLayer(ws.layerStore, 'layer_08', 20, 20, 8, 8, '#EC4899');
    paintRectOnLayer(ws.layerStore, 'layer_10', 28, 20, 8, 8, '#14B8A6');
    virtualWaitOffsetMs += 2400;
    const tick3 = ws.autoPreview.tick({ reason: '10layer_partial_dirty' });
    assert.equal(tick3.dispatched.length, 2);
    assert.deepEqual(
      tick3.dispatched.map((d) => d.layerId).sort(),
      ['layer_08', 'layer_10']
    );
    await Promise.all(tick3.promises);
    assert.equal(ws.engine.history.undoCount, undoBefore);

    // Verify monotonic-clock metrics snapshot & Markdown table 1:1 request_id correlation
    const snap = ws.autoPreview.getMetricsSnapshot();
    assert.equal(snap.counters.dispatched, 8);
    assert.equal(snap.counters.applied, 8);
    assert.equal(snap.counters.discarded_stale, 0);
    assert.equal(snap.summary.applied_count, 8);
    assert.ok(Number.isFinite(snap.summary.edit_to_display_ms.median) && snap.summary.edit_to_display_ms.median >= 1200);
    assert.ok(Number.isFinite(snap.summary.send_to_display_ms.median) && snap.summary.send_to_display_ms.median >= 0);
    assert.ok(Number.isFinite(snap.summary.edit_to_display_ms.p95));
    assert.ok(Number.isFinite(snap.summary.send_to_display_ms.p95));

    const seenReqIds = new Set();
    for (const rec of snap.records) {
      assert.equal(rec.outcome, 'applied');
      assert.ok(!seenReqIds.has(rec.request_id), `Duplicate request_id ${rec.request_id}`);
      seenReqIds.add(rec.request_id);
      assert.equal(offIds.includes(rec.layer_id), false, `OFF layer ${rec.layer_id} leaked into records`);
      assert.equal(untouchedIds.includes(rec.layer_id), false, `Untouched layer ${rec.layer_id} leaked`);
      assert.ok(rec.send_to_display_ms >= 0);
      assert.ok(rec.edit_to_display_ms >= rec.send_to_display_ms);
      assert.ok(
        Math.abs(rec.poll_wait_ms + rec.send_to_display_ms - rec.edit_to_display_ms) < 0.05,
        'edit_to_display_ms must equal poll_wait_ms + send_to_display_ms'
      );
      assert.equal(rec.server_is_test, true);
      assert.ok(rec.server_timings && Number.isFinite(rec.server_timings.total_ms));
    }

    // Verify formatMetricsMarkdown() renders a complete table correlating every single request_id 1:1
    const md = ws.autoPreview.formatMetricsMarkdown();
    assert.ok(md.includes('### Auto-Preview Timing Log'));
    assert.ok(md.includes('| request_id | layer_id | edit_revision | settings_ver | edit→display (ms) | send→display (ms) | server gpu (ms) | outcome |'));

    const dataRows = md
      .split('\n')
      .filter((line) => line.startsWith('| `'));
    assert.equal(dataRows.length, snap.records.length, 'Markdown table row count matches records 1:1');

    const mdReqIds = new Set();
    for (let i = 0; i < snap.records.length; i += 1) {
      const rec = snap.records[i];
      const row = dataRows[i];
      const cols = row.split('|').map((c) => c.trim()).filter(Boolean);
      assert.equal(cols.length, 8);
      assert.equal(cols[0], `\`${rec.request_id}\``);
      assert.equal(cols[1], `\`${rec.layer_id}\``);
      assert.equal(Number(cols[2]), rec.edit_revision);
      assert.equal(Number(cols[3]), rec.settings_version);
      assert.ok(Number.isFinite(Number(cols[4])), `Finite edit→display in row ${i}`);
      assert.ok(Number.isFinite(Number(cols[5])), `Finite send→display in row ${i}`);
      assert.equal(cols[7], 'applied');
      mdReqIds.add(rec.request_id);
    }
    assert.equal(mdReqIds.size, 8);

    // Cross-check 3-way request_id correlation directly against live mock_server /_mock/state recent_jobs!
    const srvState = await (await fetch(`${mockServer.baseUrl}/_mock/state`)).json();
    const srvByReqId = new Map(srvState.recent_jobs.map((j) => [j.request_id, j]));
    for (const rec of snap.records) {
      const srvJob = srvByReqId.get(rec.request_id);
      assert.ok(srvJob, `mock_server recent_jobs missing request_id ${rec.request_id}`);
      assert.equal(srvJob.layer_id, rec.layer_id);
      assert.equal(srvJob.edit_revision, rec.edit_revision);
      assert.equal(srvJob.mode, 'preview');
      assert.equal(srvJob.state, 'completed');
    }
  } finally {
    ws.cleanup();
  }
});

test('E2E #3: >5s slow-delay coalescing dispatches only latest revision, out-of-order late response & deleted-layer discard (0 stale overwrites)', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  await fetch(`${mockServer.baseUrl}/_mock/config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_concurrent_jobs: 12 }),
  });

  let virtualOffsetMs = 0;
  const monotonicNow = () => performance.now() + virtualOffsetMs;
  const dispatchedLog = [];

  const ws = createE2EWorkspace({
    width: 64,
    height: 64,
    serverUrl: mockServer.baseUrl,
    nowMs: monotonicNow,
    mockOptionsProvider: ({ layer, editRevision }) => {
      dispatchedLog.push({ layerId: layer.id, editRevision });
      if (layer.id === 'layer_01' && editRevision === 1) {
        return { mock: { delay_ms: 280 } };
      }
      if (layer.id === 'layer_03') {
        return { mock: { delay_ms: 240 } };
      }
      return { mock: { delay_ms: 15 } };
    },
  });

  try {
    assert.equal((await ws.connectionManager.connect()).ok, true);

    // --- Part A: >5s simulated slow delay coalesces intermediate revisions (rev 2 & 3 skipped; rev 4 dispatched!) ---
    paintRectOnLayer(ws.layerStore, 'layer_01', 6, 6, 16, 16, '#66CCEE'); // rev 1
    virtualOffsetMs += 5000;
    const slowTick = ws.autoPreview.tick({ reason: 'slow_rev1' });
    assert.equal(slowTick.dispatched.length, 1);
    assert.equal(slowTick.dispatched[0].editRevision, 1);

    // While rev 1 is in-flight, user draws rev 2, rev 3, rev 4 across three simulated 5s ticks (>15s total!)
    paintRectOnLayer(ws.layerStore, 'layer_01', 12, 12, 16, 16, '#F472B6'); // rev 2
    virtualOffsetMs += 5000;
    const coal1 = ws.autoPreview.tick({ reason: 'coalesce_tick_2' });
    assert.equal(coal1.dispatched.length, 0);
    assert.ok(coal1.skipped.some((s) => s.layerId === 'layer_01' && s.reason === 'coalesced_in_flight'));

    paintRectOnLayer(ws.layerStore, 'layer_01', 18, 18, 16, 16, '#F59E0B'); // rev 3
    virtualOffsetMs += 5000;
    const coal2 = ws.autoPreview.tick({ reason: 'coalesce_tick_3' });
    assert.equal(coal2.dispatched.length, 0);

    paintRectOnLayer(ws.layerStore, 'layer_01', 24, 24, 16, 16, '#10B981'); // rev 4 (latest)
    virtualOffsetMs += 5000;
    const coal3 = ws.autoPreview.tick({ reason: 'coalesce_tick_4' });
    assert.equal(coal3.dispatched.length, 0);

    // Wait for slow rev 1 to finish AND for automatic coalesced follow-up rev 4 to finish
    const rev1Result = await slowTick.promises[0];
    assert.equal(rev1Result.outcome, 'discarded_stale');
    assert.equal(rev1Result.reason, 'stale_revision');

    const deadline = Date.now() + 3000;
    while (ws.layerStore.getLayer('layer_01').previewRevision !== 4 && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }

    assert.equal(ws.layerStore.getLayer('layer_01').previewRevision, 4, 'Latest revision 4 applied');
    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), true);

    const l1RevsSent = dispatchedLog.filter((e) => e.layerId === 'layer_01').map((e) => e.editRevision);
    assert.deepEqual(l1RevsSent, [1, 4], 'Intermediate rev 2 and rev 3 must NEVER be dispatched');

    const snapA = ws.autoPreview.getMetricsSnapshot();
    assert.ok(snapA.counters.coalesced_ticks >= 3);
    assert.equal(snapA.counters.discarded_stale, 1);
    assert.equal(snapA.counters.applied, 1);

    // --- Part B: True out-of-order late HTTP response on layer_02 discarded (0 stale overwrites) ---
    const l2 = ws.engine.addLayer({ name: 'OOO Layer' }).layer;
    ws.engine.setLayerAutoPreview(l2.id, false); // drive direct live HTTP requests for deterministic OOO timing

    paintRectOnLayer(ws.layerStore, l2.id, 8, 8, 24, 24, '#DC2626'); // rev 1 (red)
    const rev1Payload = {
      request_id: 'req-ooo-slow-rev1',
      layer_id: l2.id,
      edit_revision: 1,
      mode: 'preview',
      image_png_base64: ws.layerStore.exportLayerPngBase64(l2.id),
      mock: { delay_ms: 320 },
    };

    const slowReqPromise = ws.connectionManager.submitGeneration(rev1Payload, {
      trigger: 'auto-preview',
      applyToPreviewOverlay: false,
    });

    // User immediately makes rev 2 (bright cyan) which returns much faster (15ms)
    paintRectOnLayer(ws.layerStore, l2.id, 8, 8, 24, 24, '#66CCEE'); // rev 2 (cyan)
    const rev2Payload = {
      request_id: 'req-ooo-fast-rev2',
      layer_id: l2.id,
      edit_revision: 2,
      mode: 'preview',
      image_png_base64: ws.layerStore.exportLayerPngBase64(l2.id),
      mock: { delay_ms: 15 },
    };
    const fastRes = await ws.connectionManager.submitGeneration(rev2Payload, {
      trigger: 'auto-preview',
      applyToPreviewOverlay: false,
    });
    assert.equal(fastRes.status, 'completed');
    const fastImg = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = `data:image/png;base64,${fastRes.data.image_png_base64}`;
    });
    const applyFast = ws.engine.applyLayerPreview(l2.id, 2, fastImg, {
      documentEpoch: ws.layerStore.documentEpoch,
      requestId: rev2Payload.request_id,
    });
    assert.equal(applyFast.accepted, true);
    assert.equal(l2.previewRevision, 2);
    const rev2PreviewSnap = new Uint8ClampedArray(l2.previewCtx.getImageData(0, 0, 64, 64).data);

    // Now the slower earlier rev 1 response arrives AFTER rev 2 -> MUST be discarded with 0 pixel overwrite!
    const slowRes = await slowReqPromise;
    assert.equal(slowRes.status, 'completed');
    const slowImg = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = `data:image/png;base64,${slowRes.data.image_png_base64}`;
    });
    const applySlow = ws.engine.applyLayerPreview(l2.id, 1, slowImg, {
      documentEpoch: ws.layerStore.documentEpoch,
      requestId: rev1Payload.request_id,
    });
    assert.equal(applySlow.accepted, false);
    assert.equal(applySlow.reason, 'stale_revision');
    assert.equal(l2.previewRevision, 2);
    assert.deepEqual(
      l2.previewCtx.getImageData(0, 0, 64, 64).data,
      rev2PreviewSnap,
      'Out-of-order late response must leave rev 2 preview byte-for-byte untouched'
    );

    // --- Part C: Deleted-layer mid-flight response proactively cancelled AND late response discarded ---
    const l3 = ws.engine.addLayer({ name: 'Soon Deleted', autoPreviewEnabled: true }).layer;
    assert.equal(l3.id, 'layer_03');
    paintRectOnLayer(ws.layerStore, l3.id, 10, 10, 20, 20, '#8B5CF6');
    const delTick = ws.autoPreview.tick({ reason: 'delete_midflight' });
    assert.equal(delTick.dispatched.length, 1);
    assert.equal(delTick.dispatched[0].layerId, 'layer_03');

    // Also launch an independent direct request for layer_03 so its response arrives AFTER deletion
    const lateDeletedReq = ws.connectionManager.submitGeneration(
      {
        request_id: 'req-late-deleted-layer',
        layer_id: 'layer_03',
        edit_revision: 1,
        mode: 'preview',
        image_png_base64: ws.layerStore.exportLayerPngBase64('layer_03'),
        mock: { delay_ms: 80 },
      },
      { trigger: 'auto-preview', applyToPreviewOverlay: false }
    );

    // Delete layer_03 while BOTH requests are in-flight!
    const delRes = ws.engine.deleteLayer('layer_03');
    assert.equal(delRes.ok, true);
    assert.equal(ws.layerStore.getLayer('layer_03'), null);

    // Scheduler proactively cancels its in-flight job on layer delete
    const delOutcome = await delTick.promises[0];
    assert.ok(
      delOutcome.outcome === 'cancelled' ||
        (delOutcome.outcome === 'discarded_stale' && delOutcome.reason === 'layer_deleted'),
      `Unexpected deleted-layer scheduler outcome: ${JSON.stringify(delOutcome)}`
    );

    // Late-arriving HTTP response for deleted layer_03 is strictly discarded by engine.applyLayerPreview
    const lateDelRes = await lateDeletedReq;
    assert.equal(lateDelRes.status, 'completed');
    const lateDelImg = await new Promise((resolve, reject) => {
      const im = new Image();
      im.onload = () => resolve(im);
      im.onerror = reject;
      im.src = `data:image/png;base64,${lateDelRes.data.image_png_base64}`;
    });
    const applyDeleted = ws.engine.applyLayerPreview('layer_03', 1, lateDelImg, {
      documentEpoch: ws.layerStore.documentEpoch,
      requestId: 'req-late-deleted-layer',
    });
    assert.equal(applyDeleted.accepted, false);
    assert.equal(applyDeleted.reason, 'layer_deleted');
    assert.equal(ws.layerStore.getLayer('layer_03'), null);
  } finally {
    ws.cleanup();
  }
});

test('E2E #4: Mid-flight stopGeneration(), disconnect() / 100% offline editing / reconnect(), and zero connectionEpoch leaks', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  await fetch(`${mockServer.baseUrl}/_mock/config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_concurrent_jobs: 12 }),
  });

  let injectedDelayMs = 900;
  const ws = createE2EWorkspace({
    width: 64,
    height: 64,
    serverUrl: mockServer.baseUrl,
    mockOptionsProvider: () => ({ mock: { delay_ms: injectedDelayMs } }),
  });

  try {
    assert.equal((await ws.connectionManager.connect()).ok, true);
    const l2 = ws.engine.addLayer({ name: 'Layer 2', autoPreviewEnabled: true }).layer;
    paintRectOnLayer(ws.layerStore, 'layer_01', 6, 6, 20, 20, '#66CCEE');
    paintRectOnLayer(ws.layerStore, l2.id, 30, 6, 20, 20, '#F59E0B');

    // --- Part A: Mid-flight stopGeneration() cancels all active jobs cleanly ---
    const stopTick = ws.autoPreview.tick({ reason: 'midflight_stop' });
    assert.equal(stopTick.dispatched.length, 2);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(ws.connectionManager.getActiveJobs().length, 2);

    const stopRes = await ws.connectionManager.stopGeneration();
    assert.equal(stopRes.count, 2);
    const stopOutcomes = await Promise.all(stopTick.promises);
    for (const out of stopOutcomes) {
      assert.equal(out.outcome, 'cancelled');
    }
    assert.equal(ws.connectionManager.getActiveJobs().length, 0);
    assert.equal(ws.connectionManager.lastError, null, 'stopGeneration never sets error banner');
    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), false);
    assert.equal(ws.layerStore.hasFreshPreview(l2.id), false);

    // Explicit Stop must not auto-resurrect unedited stopped layers on the next tick
    const postStopNoop = ws.autoPreview.tick({ reason: 'post_stop_no_resurrect' });
    assert.equal(postStopNoop.dispatched.length, 0);

    // --- Part B: Mid-flight disconnect() bumps connectionEpoch and leaks 0 responses ---
    const epochConnected = ws.connectionManager.getConnectionEpoch();
    paintRectOnLayer(ws.layerStore, 'layer_01', 10, 10, 12, 12, '#3B82F6');
    paintRectOnLayer(ws.layerStore, l2.id, 32, 10, 12, 12, '#EC4899');
    const discTick = ws.autoPreview.tick({ reason: 'midflight_disconnect' });
    assert.equal(discTick.dispatched.length, 2);
    await new Promise((r) => setTimeout(r, 30));

    const discRes = ws.connectionManager.disconnect();
    assert.ok(discRes.epoch > epochConnected, 'disconnect must increment connectionEpoch');
    assert.equal(ws.connectionManager.connectionState, CONNECTION_STATES.DISCONNECTED);
    assert.equal(ws.connectionManager.getActiveJobs().length, 0);

    const discOutcomes = await Promise.all(discTick.promises);
    for (const out of discOutcomes) {
      assert.ok(
        out.outcome === 'cancelled' || out.outcome === 'discarded_stale',
        `Unexpected outcome after disconnect: ${out.outcome}`
      );
    }
    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), false, '0 leaked previews after disconnect');
    assert.equal(ws.layerStore.hasFreshPreview(l2.id), false, '0 leaked previews after disconnect');

    // Also verify non-aborted cross-epoch HTTP response arrival is strictly discarded via connectionEpoch
    injectedDelayMs = 80;
    assert.equal((await ws.connectionManager.reconnect()).ok, true);
    const epochRace = ws.connectionManager.getConnectionEpoch();
    paintRectOnLayer(ws.layerStore, 'layer_01', 14, 14, 10, 10, '#6366F1');
    const raceTick = ws.autoPreview.tick({ reason: 'cross_epoch_non_aborted' });
    assert.equal(raceTick.dispatched.length, 2);
    const staleBefore = ws.connectionManager.discardedStaleResponses;
    const raceDisc = ws.connectionManager.disconnect({ cancelActive: false });
    assert.ok(raceDisc.epoch > epochRace);
    const raceOutcomes = await Promise.all(raceTick.promises);
    for (const ro of raceOutcomes) {
      assert.equal(ro.outcome, 'discarded_stale');
      assert.equal(ro.reason, 'stale_session_or_document');
    }
    assert.ok(ws.connectionManager.discardedStaleResponses >= staleBefore + 2);
    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), false, '0 leaked previews across connectionEpoch');
    assert.equal(ws.layerStore.hasFreshPreview(l2.id), false, '0 leaked previews across connectionEpoch');

    // Auto-preview tick while disconnected skips cleanly with 0 dispatches
    const offlineTick = ws.autoPreview.tick({ reason: 'offline_noop' });
    assert.equal(offlineTick.dispatched.length, 0);

    // --- Part C: Canvas is 100% editable offline (rect marquee, bucket fill, delete selection, material add, undo/redo) ---
    ws.engine.setActiveLayer('layer_01');
    const offlineMat = ws.paletteStore.addMaterial({
      name: 'Offline Emerald',
      prompt: 'faceted emerald',
      color: '#10B981',
    }).material;
    ws.engine.selectMaterial(offlineMat.id, { switchToBrush: false });

    ws.lassoTool.activateRect();
    ws.lassoTool.setRect({ x: 4, y: 36, width: 20, height: 20 });
    ws.engine.setTool(TOOLS.FILL);
    const offlineFill = ws.engine.floodFillAt(12, 46);
    assert.equal(offlineFill.ok, true);
    assert.equal(offlineFill.filledCount, 400);
    assert.deepEqual(
      getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 12, 46),
      [16, 185, 129, 255]
    );
    // Outside rect stays transparent
    assert.deepEqual(
      getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 28, 46),
      [0, 0, 0, 0]
    );

    // Delete inner 6x6 slice offline + Undo/Redo offline
    ws.lassoTool.setRect({ x: 10, y: 42, width: 6, height: 6 });
    const offlineDel = ws.engine.deleteSelectionPixels();
    assert.equal(offlineDel.ok, true);
    assert.deepEqual(getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 12, 44), [0, 0, 0, 0]);
    ws.engine.undo();
    assert.deepEqual(
      getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 12, 44),
      [16, 185, 129, 255]
    );
    ws.engine.redo();
    assert.deepEqual(getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 12, 44), [0, 0, 0, 0]);
    ws.lassoTool.clearSelection();

    // --- Part D: Reconnect bumps connectionEpoch again and dispatches offline edits cleanly ---
    injectedDelayMs = 15;
    const reconn = await ws.connectionManager.reconnect();
    assert.equal(reconn.ok, true);
    const epochReconnected = ws.connectionManager.getConnectionEpoch();
    assert.ok(epochReconnected > raceDisc.epoch, 'reconnect must increment connectionEpoch');
    assert.equal(ws.connectionManager.connectionState, CONNECTION_STATES.CONNECTED);

    const reconnTick = ws.autoPreview.tick({ reason: 'post_reconnect' });
    assert.equal(reconnTick.dispatched.length, 2);
    await Promise.all(reconnTick.promises);
    assert.equal(ws.layerStore.hasFreshPreview('layer_01'), true);
    assert.equal(ws.layerStore.hasFreshPreview(l2.id), true);

    // Verify all applied metrics from post-reconnect carry the NEW connectionEpoch (zero cross-epoch leaks!)
    const appliedAfterReconn = ws.autoPreview
      .getMetricsSnapshot()
      .records.filter((r) => r.outcome === 'applied');
    assert.equal(appliedAfterReconn.length, 2);
    for (const rec of appliedAfterReconn) {
      assert.equal(rec.connection_epoch, epochReconnected);
    }
  } finally {
    ws.cleanup();
  }
});

test('E2E #5: Modern tools (rect marquee, bucket inside selection & contiguous region, transform move/scale, selection delete, lasso finish discard vs confirm) -> .assetink.json save/reload -> transparent PNG export parity', async () => {
  await fetch(`${mockServer.baseUrl}/_mock/reset`, { method: 'POST' });
  await fetch(`${mockServer.baseUrl}/_mock/config`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ max_concurrent_jobs: 12 }),
  });
  const ws = createE2EWorkspace({ width: 64, height: 64, serverUrl: mockServer.baseUrl });

  try {
    assert.equal((await ws.connectionManager.connect()).ok, true);

    // Configure two same-color #66CCEE materials + per-material reference + custom generation strength
    const matPotion = ws.paletteStore.addMaterial({
      name: '薬瓶',
      prompt: 'コルク栓のある丸いガラスの薬瓶',
      color: '#66CCEE',
    }).material;
    const matCrystal = ws.paletteStore.addMaterial({
      name: '六角柱の水晶',
      prompt: '',
      color: '#66CCEE',
    }).material;
    const matOutline = ws.paletteStore.addMaterial({
      name: 'Dark Frame',
      prompt: 'forged dark iron border',
      color: '#1E293B',
    }).material;

    const potionRefB64 = makeRawPngBase64(32, 32, (x, y) =>
      (x + y) % 6 < 3 ? [240, 210, 230, 255] : [102, 204, 238, 255]
    );
    ws.paletteStore.setMaterialReference(matPotion.id, {
      image_png_base64: potionRefB64,
      mode: 'pattern',
      weight: 0.72,
    });
    ws.generationSettings.setStrength(0.68);
    ws.paletteStore.setGlobalPrompt('clean stylized fantasy game prop');

    // === LAYER 1: Rect Marquee -> Bucket Fill Inside Selection -> Transform Move/Scale -> Selection Delete ===
    ws.engine.setActiveLayer('layer_01');
    ws.engine.selectMaterial(matPotion.id, { switchToBrush: false });

    // 1. Rectangular marquee selection (20x20 at x=6..25, y=8..27)
    ws.lassoTool.activateRect();
    assert.equal(ws.lassoTool.getMode(), SELECTION_MODES.RECT);
    const rectRes = ws.lassoTool.setRect({ x: 6, y: 8, width: 20, height: 20 });
    assert.equal(rectRes.ok, true);
    assert.equal(rectRes.pixelCount, 400);
    assert.equal(ws.lassoTool.selectionShape, SELECTION_MODES.RECT);

    // 2. Bucket fill strictly inside the active rect marquee selection
    ws.engine.setTool(TOOLS.FILL);
    const fillSelRes = ws.engine.floodFillAt(15, 17);
    assert.equal(fillSelRes.ok, true);
    assert.equal(fillSelRes.filledCount, 400);
    const l1AfterFill = ws.layerStore.getLayerCompositeImageData('layer_01');
    const l1Mask = ws.layerStore.getLayer('layer_01').semanticMask;
    assert.deepEqual(getRgba(l1AfterFill, 15, 17), [102, 204, 238, 255]);
    assert.equal(l1Mask.data[17 * 64 + 15], matPotion.maskIndex);
    // Strictly 0 spill outside rect marquee!
    assert.deepEqual(getRgba(l1AfterFill, 5, 17), [0, 0, 0, 0]);
    assert.deepEqual(getRgba(l1AfterFill, 26, 17), [0, 0, 0, 0]);
    assert.equal(l1Mask.data[17 * 64 + 5], 0);
    assert.equal(l1Mask.data[17 * 64 + 26], 0);

    // 3. Transform: first verify cancelTransform() leaves pixels & Undo untouched, then commit Move + Aspect-Ratio Scale!
    ws.engine.setTool(TOOLS.MOVE);
    const preTransformPixels = new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData('layer_01').data);
    const undoBeforeTransform = ws.engine.history.undoCount;

    assert.equal(ws.engine.beginTransform().ok, true);
    assert.equal(ws.engine.updateTransform({ deltaX: 14, deltaY: 10, scale: 1.3 }).ok, true);
    ws.engine.cancelTransform();
    assert.deepEqual(
      ws.layerStore.getLayerCompositeImageData('layer_01').data,
      preTransformPixels,
      'cancelTransform must restore original pixels with 0px diff'
    );
    assert.equal(ws.engine.history.undoCount, undoBeforeTransform, 'cancelTransform adds 0 Undo entries');

    // Now move (+4, +4) and scale 1.2x (20x20 -> 24x24 at x=10..33, y=12..35)
    assert.equal(ws.engine.beginTransform().ok, true);
    const updTr = ws.engine.updateTransform({ deltaX: 4, deltaY: 4, scale: 1.2 });
    assert.equal(updTr.ok, true);
    assert.equal(Math.round(updTr.currentBounds.width), 24);
    assert.equal(Math.round(updTr.currentBounds.height), 24);
    const commitTr = ws.engine.commitTransform();
    assert.equal(commitTr.ok, true);
    assert.equal(commitTr.changed, true);
    assert.equal(ws.engine.history.undoCount, undoBeforeTransform + 1, 'commitTransform is 1 atomic Undo step');

    const l1AfterTr = ws.layerStore.getLayerCompositeImageData('layer_01');
    // Old top-left corner (6, 8) was vacated cleanly to transparent; new scaled interior (22, 24) & (32, 34) are cyan + tagged!
    assert.deepEqual(getRgba(l1AfterTr, 6, 8), [0, 0, 0, 0]);
    assert.equal(l1Mask.data[8 * 64 + 6], 0, 'semanticMask vacated old origin');
    assert.deepEqual(getRgba(l1AfterTr, 22, 24), [102, 204, 238, 255]);
    assert.deepEqual(getRgba(l1AfterTr, 32, 34), [102, 204, 238, 255]);
    assert.equal(l1Mask.data[24 * 64 + 22], matPotion.maskIndex, 'semanticMask moved & scaled in lockstep');
    assert.equal(l1Mask.data[34 * 64 + 32], matPotion.maskIndex);

    // 4. Selection delete: cut an exact 6x6 transparent hole inside the transformed block (x=18..23, y=20..25)
    ws.lassoTool.setRect({ x: 18, y: 20, width: 6, height: 6 });
    const preDelPixels = new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData('layer_01').data);
    const undoBeforeDel = ws.engine.history.undoCount;
    const delSel = ws.engine.deleteSelectionPixels();
    assert.equal(delSel.ok, true);
    assert.equal(delSel.clearedCount, 36);
    assert.equal(ws.engine.history.undoCount, undoBeforeDel + 1);

    const l1AfterDel = ws.layerStore.getLayerCompositeImageData('layer_01');
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const insideCutout = x >= 18 && x < 24 && y >= 20 && y < 26;
        const px = getRgba(l1AfterDel, x, y);
        if (insideCutout) {
          assert.deepEqual(px, [0, 0, 0, 0], `Cutout pixel (${x},${y}) must be canonical transparent`);
          assert.equal(l1Mask.data[y * 64 + x], 0, `Cutout semanticMask (${x},${y}) must be cleared`);
        } else {
          const i = (y * 64 + x) * 4;
          assert.deepEqual(px, [preDelPixels[i], preDelPixels[i + 1], preDelPixels[i + 2], preDelPixels[i + 3]]);
        }
      }
    }

    // Verify 1-step Undo / Redo on deleteSelectionPixels
    ws.engine.undo();
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData('layer_01').data, preDelPixels);
    ws.engine.redo();
    assert.deepEqual(getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 20, 22), [0, 0, 0, 0]);

    // Add a semi-transparent accent block outside the upcoming lasso (x=44..55, y=44..55) to verify alpha parity
    const l1Record = ws.layerStore.getLayer('layer_01');
    l1Record.drawingCtx.fillStyle = 'rgba(244, 114, 182, 0.5)';
    l1Record.drawingCtx.fillRect(44, 44, 12, 12);
    ws.layerStore.incrementEditRevision('layer_01');
    const semiPxBefore = getRgba(ws.layerStore.getLayerCompositeImageData('layer_01'), 50, 50);
    assert.ok(semiPxBefore[3] > 100 && semiPxBefore[3] < 160, `Expected ~50% alpha, got ${semiPxBefore[3]}`);

    // === LAYER 2: Bucket Fill Inside Contiguous Enclosed Region (No Selection Active) ===
    ws.lassoTool.clearSelection();
    const l2 = ws.engine.addLayer({ name: 'Crystal Enclosed' }).layer;
    assert.equal(ws.layerStore.activeLayerId, l2.id);

    // Draw closed 2px border frame (x=10..53, y=10..53) enclosing a 40x40 transparent cavity (x=12..51, y=12..51)
    paintRectOnLayer(ws.layerStore, l2.id, 10, 10, 44, 2, '#1E293B', matOutline.maskIndex); // top wall
    paintRectOnLayer(ws.layerStore, l2.id, 10, 52, 44, 2, '#1E293B', matOutline.maskIndex); // bottom wall
    paintRectOnLayer(ws.layerStore, l2.id, 10, 12, 2, 40, '#1E293B', matOutline.maskIndex); // left wall
    paintRectOnLayer(ws.layerStore, l2.id, 52, 12, 2, 40, '#1E293B', matOutline.maskIndex); // right wall

    // Select matCrystal (#66CCEE) and contiguous flood-fill inside the enclosed cavity
    ws.engine.selectMaterial(matCrystal.id, { switchToBrush: false });
    ws.engine.setTool(TOOLS.FILL);
    const contigFill = ws.engine.floodFillAt(32, 32, { contiguous: true });
    assert.equal(contigFill.ok, true);
    assert.equal(contigFill.filledCount, 40 * 40, 'Contiguous bucket fills exact 40x40 enclosed cavity');

    const l2Comp = ws.layerStore.getLayerCompositeImageData(l2.id);
    assert.deepEqual(getRgba(l2Comp, 32, 32), [102, 204, 238, 255], 'Interior cavity filled');
    assert.deepEqual(getRgba(l2Comp, 10, 10), [30, 41, 59, 255], 'Outline border preserved');
    assert.deepEqual(getRgba(l2Comp, 2, 2), [0, 0, 0, 0], 'Exterior outside closed frame untouched');
    assert.deepEqual(getRgba(l2Comp, 60, 60), [0, 0, 0, 0], 'Exterior bottom-right untouched');
    assert.equal(l2.semanticMask.data[32 * 64 + 32], matCrystal.maskIndex);
    assert.equal(l2.semanticMask.data[2 * 64 + 2], 0);

    // === LASSO FINISH: Candidate Discard vs Confirm (Against Live Ephemeral mock_server.py) ===
    ws.engine.setActiveLayer('layer_01');
    ws.lassoTool.setPolygon([
      [10, 12],
      [34, 12],
      [34, 36],
      [10, 36],
    ]);
    assert.equal(ws.lassoTool.selectionShape, SELECTION_MODES.LASSO);

    const l1BeforeFinish = new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData('layer_01').data);
    const l2BeforeFinish = new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData(l2.id).data);
    const undoBeforeFinish = ws.engine.history.undoCount;

    // 1. Discard path: generate candidate -> verify non-destructive -> cancelCandidate() -> 0px diff & 0 Undo step
    const candDiscard = await ws.manualFinish.generateFinish({
      layerId: 'layer_01',
      scope: FINISH_SCOPES.LASSO,
    });
    assert.equal(candDiscard.status, 'ready');
    assert.deepEqual(
      ws.layerStore.getLayerCompositeImageData('layer_01').data,
      l1BeforeFinish,
      'Pending lasso finish candidate must be non-destructive'
    );
    await ws.manualFinish.cancelCandidate();
    assert.equal(ws.manualFinish.candidate, null);
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData('layer_01').data, l1BeforeFinish);
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData(l2.id).data, l2BeforeFinish);
    assert.equal(ws.engine.history.undoCount, undoBeforeFinish, 'Discarding candidate adds 0 Undo entries');

    // 2. Confirm path: generate candidate -> confirmCandidate() -> stylized strictly inside lasso, 0px diff outside!
    const candConfirm = await ws.manualFinish.generateFinish({
      layerId: 'layer_01',
      scope: FINISH_SCOPES.LASSO,
    });
    assert.equal(candConfirm.status, 'ready');
    const confirmOut = ws.manualFinish.confirmCandidate();
    assert.equal(confirmOut.ok, true);
    assert.equal(ws.engine.history.undoCount, undoBeforeFinish + 1, 'Confirming lasso finish is 1 Undo step');

    const l1AfterConfirm = ws.layerStore.getLayerCompositeImageData('layer_01');
    const l2AfterConfirm = ws.layerStore.getLayerCompositeImageData(l2.id);
    const lassoMaskImg = ws.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64);

    let insideChanged = 0;
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        const idx = (y * 64 + x) * 4;
        const inLasso = lassoMaskImg.data[idx + 3] > 0;
        if (!inLasso) {
          assert.equal(l1AfterConfirm.data[idx], l1BeforeFinish[idx], `Outside lasso R drifted at (${x},${y})`);
          assert.equal(l1AfterConfirm.data[idx + 1], l1BeforeFinish[idx + 1]);
          assert.equal(l1AfterConfirm.data[idx + 2], l1BeforeFinish[idx + 2]);
          assert.equal(l1AfterConfirm.data[idx + 3], l1BeforeFinish[idx + 3]);
        } else if (l1BeforeFinish[idx + 3] === 0) {
          // Deleted 6x6 cutout inside the lasso MUST remain canonical transparent (0,0,0,0)!
          assert.deepEqual(getRgba(l1AfterConfirm, x, y), [0, 0, 0, 0]);
        } else if (
          l1AfterConfirm.data[idx] !== l1BeforeFinish[idx] ||
          l1AfterConfirm.data[idx + 1] !== l1BeforeFinish[idx + 1] ||
          l1AfterConfirm.data[idx + 2] !== l1BeforeFinish[idx + 2]
        ) {
          insideChanged += 1;
        }
      }
    }
    assert.ok(insideChanged > 100, `Expected stylized pixels inside lasso, got ${insideChanged}`);
    assert.deepEqual(l2AfterConfirm.data, l2BeforeFinish, 'Layer 2 untouched by Layer 1 lasso finish');
    assert.deepEqual(getRgba(l1AfterConfirm, 50, 50), semiPxBefore, 'Semi-transparent pixel outside lasso untouched');

    // Verify 1-step Undo/Redo parity after lasso finish confirm
    const l1ConfirmedSnap = new Uint8ClampedArray(l1AfterConfirm.data);
    ws.engine.undo();
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData('layer_01').data, l1BeforeFinish);
    ws.engine.redo();
    assert.deepEqual(ws.layerStore.getLayerCompositeImageData('layer_01').data, l1ConfirmedSnap);

    // === .assetink.json SAVE & OFFLINE RELOAD ===
    const preSaveSnapshots = ws.layerStore.getLayers().map((layer) => ({
      id: layer.id,
      name: layer.name,
      opacity: layer.opacity,
      visible: layer.visible,
      autoPreviewEnabled: layer.autoPreviewEnabled,
      editRevision: layer.editRevision,
      drawing: new Uint8ClampedArray(ws.layerStore.getLayerDrawingImageData(layer.id).data),
      committed: new Uint8ClampedArray(ws.layerStore.getLayerCommittedImageData(layer.id).data),
      composite: new Uint8ClampedArray(ws.layerStore.getLayerCompositeImageData(layer.id).data),
      semanticMask: new Uint16Array(layer.semanticMask.data),
    }));
    const preSaveRegionMask = new Uint8ClampedArray(
      ws.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64).data
    );

    const preSaveExports = await exportAllLayersDirect(ws.app, {
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(preSaveExports.count, 2);

    const projectJson = serializeProjectToJson(ws.app);
    const parsedProject = JSON.parse(projectJson);
    assertProjectContainsNoSecretsOrTransient(parsedProject);
    assert.equal(parsedProject.settings.generation_strength, 0.68);
    assert.ok(parsedProject.palette.materialReferences.byMaterialId[matPotion.id]);
    assert.equal(parsedProject.palette.materialReferences.byMaterialId[matCrystal.id], undefined);
    assert.ok(parsedProject.region_mask_png_base64);

    // Disconnect server, wipe live workspace completely, reset strength, and reload 100% offline!
    ws.connectionManager.disconnect();
    ws.engine.newDocument(128, 128);
    ws.generationSettings.reset();
    assert.equal(ws.layerStore.width, 128);
    assert.equal(ws.generationSettings.getStrengthOverride(), null);

    const reloadRes = await loadProjectIntoApp(ws.app, projectJson);
    assert.equal(reloadRes.ok, true);
    assert.equal(ws.layerStore.width, 64);
    assert.equal(ws.layerStore.height, 64);
    assert.equal(ws.layerStore.getLayers().length, 2);
    assert.equal(ws.generationSettings.getStrengthOverride(), 0.68);

    // Verify per-material reference isolation survived save/reload
    const restoredPotionRef = ws.paletteStore.getMaterialReference(matPotion.id);
    assert.ok(restoredPotionRef && restoredPotionRef.image_png_base64 === potionRefB64);
    assert.equal(restoredPotionRef.mode, 'pattern');
    assert.equal(restoredPotionRef.weight, 0.72);
    assert.equal(ws.paletteStore.getMaterialReference(matCrystal.id), null);

    // Verify active lasso region mask survived save/reload byte-for-byte
    assert.equal(ws.lassoTool.hasSelection(), true);
    assert.deepEqual(
      ws.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64).data,
      preSaveRegionMask
    );

    // Verify 0px corruption on every layer's drawing, committed, composite, and semanticMask buffers
    for (const snap of preSaveSnapshots) {
      const layer = ws.layerStore.getLayer(snap.id);
      assert.ok(layer);
      assert.equal(layer.name, snap.name);
      assert.equal(layer.opacity, snap.opacity);
      assert.equal(layer.visible, snap.visible);
      assert.equal(layer.autoPreviewEnabled, snap.autoPreviewEnabled);
      assert.equal(layer.editRevision, snap.editRevision);
      assert.equal(
        countDiffPixels(ws.layerStore.getLayerDrawingImageData(snap.id).data, snap.drawing),
        0,
        `${snap.id} drawing pixel corruption after reload`
      );
      assert.equal(
        countDiffPixels(ws.layerStore.getLayerCommittedImageData(snap.id).data, snap.committed),
        0,
        `${snap.id} committed pixel corruption after reload`
      );
      assert.equal(
        countDiffPixels(ws.layerStore.getLayerCompositeImageData(snap.id).data, snap.composite),
        0,
        `${snap.id} composite pixel corruption after reload`
      );
      assert.deepEqual(layer.semanticMask.data, snap.semanticMask, `${snap.id} semanticMask corruption`);
    }

    // === PER-LAYER TRANSPARENT 8-BIT RGBA PNG EXPORT (OFFLINE) & EXACT ALPHA/PIXEL PARITY ===
    const postReloadExports = await exportAllLayersDirect(ws.app, {
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(postReloadExports.count, 2);

    for (let i = 0; i < 2; i += 1) {
      const preBlob = preSaveExports.items[i].blob;
      const postItem = postReloadExports.items[i];
      const preDecoded = decodePngToRgba(new Uint8Array(await preBlob.arrayBuffer()));
      const postDecoded = decodePngToRgba(new Uint8Array(await postItem.blob.arrayBuffer()));

      // Strictly 8-bit straight-alpha RGBA PNG (bitDepth=8, colorType=6)
      assert.equal(postDecoded.width, 64);
      assert.equal(postDecoded.height, 64);
      assert.equal(postDecoded.bitDepth, 8);
      assert.equal(postDecoded.colorType, 6);
      assert.equal(countInvalidTransparentPixels(postDecoded.pixels), 0);

      // Exact byte-for-byte parity between pre-save export, post-reload export, and live composite!
      assert.equal(
        countDiffPixels(preDecoded.pixels, postDecoded.pixels),
        0,
        `Pre-save vs post-reload PNG mismatch on ${postItem.layerId}`
      );
      assert.equal(
        countDiffPixels(postDecoded.pixels, preSaveSnapshots[i].composite),
        0,
        `Exported PNG vs live composite mismatch on ${postItem.layerId}`
      );

      // Verify compareLayerToExportedPng across light, dark, and chroma-green backgrounds
      const cmp = await compareLayerToExportedPng(ws.layerStore, postItem.layerId, postItem.blob, {
        backgrounds: ['#FFFFFF', '#111827', '#22C55E'],
      });
      assert.equal(cmp.exactMatch, true, `compareLayerToExportedPng exactMatch on ${postItem.layerId}`);
      for (const bg of cmp.backgroundChecks) {
        assert.equal(bg.exactMatch, true, `Background ${bg.color} compositing match on ${postItem.layerId}`);
      }
    }

    // Spot-check transparent cutout & semi-transparent alpha in Layer 1's exported PNG
    const l1Single = await exportLayerDirect(ws.app, {
      layerId: 'layer_01',
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(l1Single.ok, true);
    const l1Png = decodePngToRgba(new Uint8Array(await l1Single.blob.arrayBuffer()));
    const l1PngImg = { width: l1Png.width, height: l1Png.height, data: l1Png.pixels };
    assert.deepEqual(getRgba(l1PngImg, 20, 22), [0, 0, 0, 0], 'Deleted 6x6 cutout is transparent in PNG');
    assert.deepEqual(getRgba(l1PngImg, 2, 2), [0, 0, 0, 0], 'Background corner is transparent in PNG');
    assert.deepEqual(getRgba(l1PngImg, 50, 50), semiPxBefore, 'Semi-transparent alpha exact in PNG');

    // Spot-check exterior transparency & enclosed cyan cavity in Layer 2's exported PNG
    const l2Png = decodePngToRgba(new Uint8Array(await postReloadExports.items[1].blob.arrayBuffer()));
    const l2PngImg = { width: l2Png.width, height: l2Png.height, data: l2Png.pixels };
    assert.deepEqual(getRgba(l2PngImg, 2, 2), [0, 0, 0, 0], 'Layer 2 exterior transparent in PNG');
    assert.deepEqual(getRgba(l2PngImg, 32, 32), [102, 204, 238, 255], 'Layer 2 cavity cyan in PNG');
    assert.deepEqual(getRgba(l2PngImg, 10, 10), [30, 41, 59, 255], 'Layer 2 frame border exact in PNG');
  } finally {
    ws.cleanup();
  }
});
