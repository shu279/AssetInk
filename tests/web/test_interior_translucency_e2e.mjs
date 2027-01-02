/**
 * Headless Node.js E2E & Pixel-Integrity Suite for Issue #77 (Interior Material Translucency).
 *
 * Spawns a real ephemeral `python3 -m server.gpu_server --host 127.0.0.1 --port <free> --backend stub --interior-alpha-mode auto`
 * subprocess (always torn down cleanly on exit/finally with zero orphan processes) and exercises
 * real ES modules:
 *   `CanvasEngine`, `LayerStore`, `PaletteStore`, `LassoTool`, `ConnectionManager`,
 *   `AutoPreviewScheduler`, `ManualFinishController`, `projectFormat.js`, `projectStorage.js`,
 *   and `pngExport.js`.
 *
 * Verifies every software acceptance criterion of Issue #77:
 *   1. Preview & unconfirmed finish candidate discard leave `drawingCanvas` and `committedCanvas`
 *      pixels and alpha 100% unchanged (and direct PNG export excludes display-only previews).
 *   2. Confirming a translucent lace+glass finish candidate onto Layer 2 (with patterned Layer 1
 *      underneath and an active lasso selection):
 *      - Inside lasso: lace develops interior openings (`(0,0,0,0)`) while bright white threads
 *        and 1px highlight spine keep high alpha; tinted blue glass becomes translucent
 *        (`0 < A < 255`) with bright white specular highlight high alpha; opaque gold metal
 *        inside lasso keeps 100% opaque alpha (0 unintended holes).
 *      - 0 changed pixels outside lasso on Layer 2 (wood + outside metal + margin untouched).
 *      - 0 changed pixels on Layer 1 (sibling layer protection).
 *      - Compositing Layer 2 over patterned Layer 1 reveals the lower pattern through lace
 *        openings and tinted glass while completely hiding it behind opaque metal & wood.
 *      - 1-step Undo / Redo restores exact pre- and post-commit alpha & RGBA bytes.
 *      - Explicit `interior_alpha_mode: 'preserve'` preserves exact input alpha byte-for-byte.
 *   3. Saving to `.assetink.json` -> offline atomic reload -> per-layer 8-bit straight-alpha
 *      RGBA PNG export preserves EXACT alpha and RGBA values for lace openings, tinted glass,
 *      and opaque metal/wood (0 pixel diff before vs after reload/export across white/black/green).
 *   4. Loading a legacy v1 `.assetink.json` (without any #77 fields) succeeds cleanly offline
 *      and preserves original artwork & straight alpha byte-for-byte.
 *
 * Run with:
 *   node tests/web/test_interior_translucency_e2e.mjs
 *   (or: node --test tests/web/test_interior_translucency_e2e.mjs)
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import net from 'node:net';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Pure-Node Spec-Compliant 8-bit Straight-Alpha PNG Codec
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
  ihdrData[8] = 8; // 8-bit depth
  ihdrData[9] = 6; // color type 6 = RGBA
  ihdrData[10] = 0;
  ihdrData[11] = 0;
  ihdrData[12] = 0;

  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rowOut = y * (stride + 1);
    raw[rowOut] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOut + 1);
  }

  const compressed = zlib.deflateSync(raw, { level: 1 });
  const ihdr = makePngChunk('IHDR', ihdrData);
  const idat = makePngChunk('IDAT', compressed);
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
    if (expectedCrc !== actualCrc) {
      throw new Error(`PNG CRC32 mismatch in ${type}`);
    }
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
    throw new Error('Incomplete PNG chunks');
  }
  if (bitDepth !== 8 || colorType !== 6 || interlace !== 0) {
    throw new Error(
      `Expected 8-bit straight RGBA PNG (depth=8, type=6, interlace=0), got (${bitDepth},${colorType},${interlace})`
    );
  }

  const totalIdat = idatChunks.reduce((acc, c) => acc + c.length, 0);
  const idatBuf = new Uint8Array(totalIdat);
  let p = 0;
  for (const c of idatChunks) {
    idatBuf.set(c, p);
    p += c.length;
  }

  const inflated = zlib.inflateSync(idatBuf);
  const bpp = 4;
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
      else throw new Error(`Unknown PNG filter type ${filterType}`);
      rawRows[dstOff + x] = val;
    }
  }

  return { width, height, bitDepth, colorType, pixels: new Uint8ClampedArray(rawRows) };
}

// =============================================================================
// 2. Faithful Straight-Alpha Software 2D Canvas & Minimal Headless DOM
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

  // Exact straight-alpha source-over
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
    this._t = [1, 0, 0, 1, 0, 0];
    this._clip = null;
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
    if (!parsed) return;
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

  _fillPolygons(polygons, fillRule, r, g, b, effA) {
    const clip = this._getClipBounds();
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    const op = this.globalCompositeOperation;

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
        if (y0 !== y1) edges.push({ x0, y0, x1, y1 });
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
          intersections.push({ x: xInt, dir: e.y1 > e.y0 ? 1 : -1 });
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
      if (op.type === 'rect') {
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
    if (currentPoly && currentPoly.length >= 3) polygons.push(currentPoly);
    if (polygons.length > 0) this._fillPolygons(polygons, fillRule, r, g, b, effA);
  }

  stroke() {}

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
    const clip = this._getClipBounds();

    const destX0 = this._tx(dx);
    const destY0 = this._ty(dy);
    const destX1 = this._tx(dx + dw);
    const destY1 = this._ty(dy + dh);
    const destW = destX1 - destX0;
    const destH = destY1 - destY0;
    if (destW <= 0 || destH <= 0) return;

    const needsZeroOutside = op === 'destination-in' || op === 'source-in' || op === 'copy';
    const isIdentity1to1 =
      Math.abs(destW - sw) < 1e-6 &&
      Math.abs(destH - sh) < 1e-6 &&
      Math.abs(destX0 - Math.round(destX0)) < 1e-6 &&
      Math.abs(destY0 - Math.round(destY0)) < 1e-6 &&
      sx === Math.trunc(sx) &&
      sy === Math.trunc(sy);

    const gAlpha = this.globalAlpha;

    if (isIdentity1to1 && !needsZeroOutside) {
      const ox = Math.round(destX0);
      const oy = Math.round(destY0);
      const xStart = Math.max(clip.x0, ox);
      const yStart = Math.max(clip.y0, oy);
      const xEnd = Math.min(clip.x1, ox + sw);
      const yEnd = Math.min(clip.y1, oy + sh);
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

    const xStart = needsZeroOutside ? clip.x0 : Math.max(clip.x0, Math.floor(destX0));
    const yStart = needsZeroOutside ? clip.y0 : Math.max(clip.y0, Math.floor(destY0));
    const xEnd = needsZeroOutside ? clip.x1 : Math.min(clip.x1, Math.ceil(destX1));
    const yEnd = needsZeroOutside ? clip.y1 : Math.min(clip.y1, Math.ceil(destY1));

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
          if (needsZeroOutside) blendPixel(dst, dstRow + px * 4, 0, 0, 0, 0, op);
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

const objectUrlRegistry = new Map();
let objectUrlCounter = 0;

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

function createStyleObject() {
  const bag = {};
  return new Proxy(bag, {
    get(target, prop) {
      if (prop === 'cssText') {
        return Object.entries(target)
          .map(([k, v]) => `${k}:${v}`)
          .join(';');
      }
      return target[prop] ?? '';
    },
    set(target, prop, value) {
      if (prop === 'cssText') {
        for (const k of Object.keys(target)) delete target[k];
        for (const decl of String(value || '').split(';')) {
          const i = decl.indexOf(':');
          if (i === -1) continue;
          const k = decl.slice(0, i).trim();
          const v = decl.slice(i + 1).trim();
          if (k) target[k] = v;
        }
        return true;
      }
      target[prop] = value == null ? '' : String(value);
      return true;
    },
  });
}

class MockElement extends MockEventTarget {
  constructor(tagName, ownerDocument) {
    super();
    this.tagName = String(tagName || 'div').toUpperCase();
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.childNodes = [];
    this.style = createStyleObject();
    this.dataset = {};
    this._attrs = new Map();
    this._classes = new Set();
    this._text = '';
    this.id = '';
    this.type = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.classList = {
      add: (...cls) => cls.forEach((c) => c && this._classes.add(c)),
      remove: (...cls) => cls.forEach((c) => this._classes.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (this._classes.has(c)) {
            this._classes.delete(c);
            return false;
          }
          this._classes.add(c);
          return true;
        }
        if (force) this._classes.add(c);
        else this._classes.delete(c);
        return Boolean(force);
      },
      contains: (c) => this._classes.has(c),
    };
  }

  get className() {
    return Array.from(this._classes).join(' ');
  }

  set className(val) {
    this._classes.clear();
    for (const c of String(val || '').split(/\s+/)) {
      if (c) this._classes.add(c);
    }
  }

  get children() {
    return this.childNodes;
  }

  get textContent() {
    return this.childNodes.length === 0
      ? this._text
      : this._text + this.childNodes.map((c) => c.textContent).join('');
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
    this.textContent = val == null ? '' : String(val);
  }

  setAttribute(name, value) {
    const key = String(name).toLowerCase();
    const str = String(value);
    this._attrs.set(key, str);
    if (key === 'class') this.className = str;
    if (key === 'id') this.id = str;
    if (key === 'type') this.type = str;
    if (key === 'value') this.value = str;
  }

  getAttribute(name) {
    const key = String(name).toLowerCase();
    return this._attrs.has(key) ? this._attrs.get(key) : null;
  }

  hasAttribute(name) {
    return this._attrs.has(String(name).toLowerCase());
  }

  removeAttribute(name) {
    this._attrs.delete(String(name).toLowerCase());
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
    if (this.parentNode) this.parentNode.removeChild(this);
  }

  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  querySelectorAll() {
    return [];
  }

  querySelector() {
    return null;
  }

  click() {
    this.dispatchEvent(new Event('click', { bubbles: true, cancelable: true }));
  }

  get clientWidth() {
    return this.tagName === 'CANVAS' ? this._width : 360;
  }

  get clientHeight() {
    return this.tagName === 'CANVAS' ? this._height : 240;
  }

  getBoundingClientRect() {
    const w = this.clientWidth;
    const h = this.clientHeight;
    return { left: 0, top: 0, right: w, bottom: h, width: w, height: h, x: 0, y: 0 };
  }
}

class SoftwareCanvas extends MockElement {
  constructor(ownerDocument, width = 128, height = 64) {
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
    const pngBytes = encodeRgbaPng(this._pixels, this._width, this._height);
    callback(new Blob([pngBytes], { type: type || 'image/png' }));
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
    if (lower === 'canvas') return new SoftwareCanvas(this, 128, 64);
    return new MockElement(lower, this);
  }

  createElementNS(_ns, tag) {
    return this.createElement(tag);
  }

  getElementById(id) {
    const walk = (node) => {
      for (const c of node.childNodes) {
        if (c.id === id) return c;
        const found = walk(c);
        if (found) return found;
      }
      return null;
    };
    return walk(this.documentElement);
  }

  querySelector() {
    return null;
  }

  querySelectorAll() {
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

function installBrowserEnvironment() {
  const mockWindow = new MockEventTarget();
  const mockDocument = new MockDocument(mockWindow);
  mockWindow.document = mockDocument;
  mockWindow.devicePixelRatio = 1;
  mockWindow.localStorage = createMemoryLocalStorage();
  mockWindow.location = {
    search: '',
    href: 'http://127.0.0.1:8080/',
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

  const NativeURL = globalThis.URL;
  NativeURL.createObjectURL = (blob) => {
    objectUrlCounter += 1;
    const url = `blob:http://127.0.0.1:8080/e2e-77-${objectUrlCounter}`;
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

const { mockDocument } = installBrowserEnvironment();

// =============================================================================
// 3. Import Real AssetInk Frontend ES Modules
// =============================================================================

const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { SemanticMaskBuffer } = await import('../../web/src/canvas/semanticMask.js');
const {
  ConnectionManager,
  CONNECTION_STATES,
  AutoPreviewScheduler,
  LassoTool,
  ManualFinishController,
  FINISH_SCOPES,
  COMPARE_MODES,
} = await import('../../web/src/editor/index.js');
const {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  inspectPngBase64,
  serializeProjectToJson,
  assertProjectContainsNoSecretsOrTransient,
  loadProjectIntoApp,
  exportLayerDirect,
  exportAllLayersDirect,
  decodePngToImageData,
  compareLayerToExportedPng,
  RegenerateExportController,
} = await import('../../web/src/storage/index.js');

// =============================================================================
// 4. Ephemeral Live `server.gpu_server --backend stub --interior-alpha-mode auto`
// =============================================================================

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

const activeChildProcs = new Set();

function cleanupAllChildrenSync() {
  for (const proc of activeChildProcs) {
    if (proc.exitCode === null) {
      try {
        proc.kill('SIGKILL');
      } catch {
        // Ignore
      }
    }
  }
  activeChildProcs.clear();
}

process.on('exit', cleanupAllChildrenSync);

async function startStubGpuServer({ interiorAlphaMode = 'auto', timeoutMs = 15000 } = {}) {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const args = [
    '-B',
    '-m',
    'server.gpu_server',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--backend',
    'stub',
    '--interior-alpha-mode',
    interiorAlphaMode,
    '--wait-ready',
    '--stub-step-delay-ms',
    '5',
    '--quiet',
  ];

  const proc = spawn('python3', args, {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  activeChildProcs.add(proc);

  let stderrBuf = '';
  proc.stderr.on('data', (chunk) => {
    stderrBuf += chunk.toString('utf8');
  });

  const stop = async () => {
    activeChildProcs.delete(proc);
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
  };

  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      activeChildProcs.delete(proc);
      throw new Error(`gpu_server exited prematurely (${proc.exitCode}): ${stderrBuf}`);
    }
    try {
      const resp = await fetch(`${baseUrl}/health`);
      if (resp.status === 200) {
        const body = await resp.json();
        if (body && body.status === 'ready') {
          return { port, baseUrl, proc, stop };
        }
      }
    } catch {
      // Wait until ready
    }
    await new Promise((r) => setTimeout(r, 50));
  }

  await stop();
  throw new Error(`Timed out waiting for gpu_server at ${baseUrl}. stderr=${stderrBuf}`);
}

// =============================================================================
// 5. Scene Builders & Pixel Assertion Helpers
// =============================================================================

function createE2EApp({ width = 128, height = 64 } = {}) {
  const host = mockDocument.createElement('div');
  const vpEl = mockDocument.createElement('div');
  const displayCanvas = mockDocument.createElement('canvas');
  vpEl.appendChild(displayCanvas);
  host.appendChild(vpEl);
  mockDocument.body.appendChild(host);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });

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

  const lassoTool = new LassoTool({
    engine,
    layerStore: engine.layerStore,
    root: host,
  });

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
  };

  const exportController = new RegenerateExportController({
    app,
    revokeDelayMs: 0,
    downloadImpl: (blob, filename, meta) => {
      const rec = { blob, filename, meta, byteLength: blob.size, downloaded: true };
      pngDownloads.push(rec);
      return rec;
    },
  });

  return {
    app,
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    exportController,
    pngDownloads,
    cleanup() {
      exportController.destroy();
      manualFinish.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      connectionManager.destroy();
      engine.destroy();
      host.remove();
    },
  };
}

function getPx(imgData, x, y) {
  const i = (y * imgData.width + x) * 4;
  return [imgData.data[i], imgData.data[i + 1], imgData.data[i + 2], imgData.data[i + 3]];
}

function countRgbaDiffs(aBytes, bBytes) {
  assert.equal(aBytes.length, bBytes.length, 'RGBA buffer length mismatch');
  let diffs = 0;
  for (let i = 0; i < aBytes.length; i += 4) {
    if (
      aBytes[i] !== bBytes[i] ||
      aBytes[i + 1] !== bBytes[i + 1] ||
      aBytes[i + 2] !== bBytes[i + 2] ||
      aBytes[i + 3] !== bBytes[i + 3]
    ) {
      diffs += 1;
    }
  }
  return diffs;
}

function countAlphaDiffs(aBytes, bBytes) {
  assert.equal(aBytes.length, bBytes.length, 'RGBA buffer length mismatch');
  let diffs = 0;
  for (let i = 3; i < aBytes.length; i += 4) {
    if (aBytes[i] !== bBytes[i]) diffs += 1;
  }
  return diffs;
}

function setPixel(rgba, width, x, y, r, g, b, a) {
  const i = (y * width + x) * 4;
  rgba[i] = r;
  rgba[i + 1] = g;
  rgba[i + 2] = b;
  rgba[i + 3] = a;
}

function compositeStraightOverRgba(topBytes, lowerBytes) {
  assert.equal(topBytes.length, lowerBytes.length);
  const out = new Uint8ClampedArray(topBytes.length);
  for (let i = 0; i < topBytes.length; i += 4) {
    const a = topBytes[i + 3];
    const inv = 255 - a;
    out[i] = Math.floor((topBytes[i] * a + lowerBytes[i] * inv + 127) / 255);
    out[i + 1] = Math.floor((topBytes[i + 1] * a + lowerBytes[i + 1] * inv + 127) / 255);
    out[i + 2] = Math.floor((topBytes[i + 2] * a + lowerBytes[i + 2] * inv + 127) / 255);
    out[i + 3] = 255;
  }
  return out;
}

/**
 * Populate a 2-layer 128x64 Issue #77 scene:
 * - Layer 1 (`layer_01`): Patterned vivid magenta/green 4x4 checkerboard underneath (autoPreview OFF).
 * - Layer 2 (`layer_02`): Four materials with disjoint semantic masks:
 *     * `mat_lace`  [4..36)   : `美しいふんわりしたレース。花柄の刺繍と網目。`
 *     * `mat_glass` [36..68)  : `透明な青いガラスの薬瓶` (opacity 0.65)
 *     * `mat_metal` [68..96)  : `光沢のある金色の金属`
 *     * `mat_wood`  [96..124) : `木目の濃い茶色`
 */
function populateTwoLayerTranslucencyScene(h) {
  const width = 128;
  const height = 64;
  const { engine, layerStore, paletteStore } = h;
  engine.newDocument(width, height);
  while (layerStore.layers.length > 1) {
    layerStore.deleteLayer(layerStore.layers[layerStore.layers.length - 1].id);
  }
  layerStore._layerSeq = 1;
  engine.setLayerAutoPreview(layerStore.activeLayerId, true);

  paletteStore.setGlobalPrompt('stylized fantasy game prop illustration, crisp edges');
  paletteStore.setNegativePrompt('blurry, watermark, lowres');

  // Update default materials & add lace + tinted glass
  paletteStore.updateMaterial('mat_wood', {
    name: 'Dark Wood',
    prompt: '木目の濃い茶色',
    color: '#5C3A1E',
    paletteColors: ['#5C3A1E', '#3D2512'],
    opacity: 1.0,
  });
  paletteStore.updateMaterial('mat_metal', {
    name: 'Gold Metal',
    prompt: '光沢のある金色の金属',
    color: '#D4AF37',
    paletteColors: ['#D4AF37', '#F4D56D'],
    opacity: 1.0,
  });
  const laceRes = paletteStore.addMaterial(
    {
      id: 'mat_lace',
      name: 'Floral Lace',
      prompt: '美しいふんわりしたレース。花柄の刺繍と網目。',
      color: '#DAD4CC',
      paletteColors: ['#DAD4CC', '#FFFFFF'],
      opacity: 1.0,
    },
    { select: false }
  );
  assert.equal(laceRes.ok, true);

  const glassRes = paletteStore.addMaterial(
    {
      id: 'mat_glass',
      name: 'Blue Glass Bottle',
      prompt: '透明な青いガラスの薬瓶',
      color: '#2084EE',
      paletteColors: ['#2084EE', '#A0D4FF'],
      opacity: 0.65,
    },
    { select: false }
  );
  assert.equal(glassRes.ok, true);

  const matWood = paletteStore.getMaterial('mat_wood');
  const matMetal = paletteStore.getMaterial('mat_metal');
  const matLace = paletteStore.getMaterial('mat_lace');
  const matGlass = paletteStore.getMaterial('mat_glass');

  // Layer 1 (bottom): vivid magenta/green checkerboard pattern
  const l1 = layerStore.getActiveLayer();
  layerStore.renameLayer(l1.id, 'Lower Pattern');
  layerStore.setLayerAutoPreview(l1.id, false);
  const l1Buf = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const isA = ((Math.floor(x / 4) + Math.floor(y / 4)) % 2) === 0;
      if (isA) setPixel(l1Buf, width, x, y, 232, 52, 132, 255);
      else setPixel(l1Buf, width, x, y, 32, 196, 96, 255);
    }
  }
  l1.drawingCtx.putImageData(new SoftwareImageData(l1Buf, width, height), 0, 0);
  layerStore.incrementEditRevision(l1.id);

  // Layer 2 (top): lace + tinted glass + gold metal + dark wood
  const add2 = engine.addLayer({ name: 'Translucent Upper', autoPreviewEnabled: true });
  assert.equal(add2.ok, true);
  const l2 = add2.layer;
  const l2Buf = new Uint8ClampedArray(width * height * 4);

  const laceHoleCoords = [];
  const laceThreadCoords = [];
  const laceHighlightCoords = [];
  const glassInteriorCoords = [];
  const glassSpecularCoords = [];
  const glassRimCoords = [];
  const metalCoords = [];
  const woodCoords = [];
  const transparentCoords = [];

  const glassComp = [
    Math.round(0.52 * 32 + 0.48 * 255),
    Math.round(0.52 * 132 + 0.48 * 255),
    Math.round(0.52 * 238 + 0.48 * 255),
  ];

  // Lace [4..36) x [8..56)
  for (let y = 8; y < 56; y += 1) {
    for (let x = 4; x < 36; x += 1) {
      l2.semanticMask.set(x, y, matLace.maskIndex);
      const isBorder = x < 6 || x >= 34 || y < 10 || y >= 54;
      const lx = (x - 6) % 12;
      const ly = (y - 10) % 12;
      if (!isBorder && lx >= 4 && lx <= 7 && ly >= 4 && ly <= 7) {
        setPixel(l2Buf, width, x, y, 255, 255, 255, 255);
        laceHoleCoords.push([x, y]);
      } else if (
        !isBorder &&
        lx === 1 &&
        y >= 14 &&
        y <= 50 &&
        (ly === 2 || ly === 3 || ly === 4 || ly === 9 || ly === 10)
      ) {
        setPixel(l2Buf, width, x, y, 255, 255, 255, 255);
        laceHighlightCoords.push([x, y]);
      } else {
        setPixel(l2Buf, width, x, y, 218, 212, 204, 255);
        laceThreadCoords.push([x, y]);
      }
    }
  }

  // Tinted glass [36..68) x [8..56)
  for (let y = 8; y < 56; y += 1) {
    for (let x = 36; x < 68; x += 1) {
      l2.semanticMask.set(x, y, matGlass.maskIndex);
      const isRim = x === 36 || x === 37 || x === 66 || x === 67 || y === 8 || y === 9 || y === 54 || y === 55;
      const isSpec = x >= 43 && x <= 48 && y >= 15 && y <= 19;
      if (isRim) {
        setPixel(l2Buf, width, x, y, 20, 36, 68, 255);
        glassRimCoords.push([x, y]);
      } else if (isSpec) {
        setPixel(l2Buf, width, x, y, 255, 255, 255, 255);
        glassSpecularCoords.push([x, y]);
      } else {
        setPixel(l2Buf, width, x, y, glassComp[0], glassComp[1], glassComp[2], 255);
        if (x >= 39 && x <= 64 && y >= 11 && y <= 52 && !(x >= 42 && x <= 49 && y >= 14 && y <= 20)) {
          glassInteriorCoords.push([x, y]);
        }
      }
    }
  }

  // Gold metal [68..96) x [8..56)
  for (let y = 8; y < 56; y += 1) {
    for (let x = 68; x < 96; x += 1) {
      l2.semanticMask.set(x, y, matMetal.maskIndex);
      const alpha = x === 95 ? 180 : 255;
      if (x >= 75 && x <= 81 && y >= 18 && y <= 24) {
        setPixel(l2Buf, width, x, y, 255, 255, 255, alpha);
      } else {
        setPixel(l2Buf, width, x, y, 212, 175, 55, alpha);
      }
      metalCoords.push([x, y]);
    }
  }

  // Dark wood [96..124) x [8..56)
  for (let y = 8; y < 56; y += 1) {
    for (let x = 96; x < 124; x += 1) {
      l2.semanticMask.set(x, y, matWood.maskIndex);
      const alpha = x === 123 ? 160 : 255;
      if (x >= 104 && x <= 110 && y >= 20 && y <= 26) {
        setPixel(l2Buf, width, x, y, 255, 255, 255, alpha);
      } else {
        setPixel(l2Buf, width, x, y, 92, 58, 30, alpha);
      }
      woodCoords.push([x, y]);
    }
  }

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (!(y >= 8 && y < 56 && x >= 4 && x < 124)) {
        transparentCoords.push([x, y]);
      }
    }
  }

  l2.drawingCtx.putImageData(new SoftwareImageData(l2Buf, width, height), 0, 0);
  layerStore.incrementEditRevision(l2.id);
  engine.setActiveLayer(l2.id);
  engine.render();

  return {
    width,
    height,
    layer1Id: l1.id,
    layer2Id: l2.id,
    laceHoleCoords,
    laceThreadCoords,
    laceHighlightCoords,
    glassInteriorCoords,
    glassSpecularCoords,
    glassRimCoords,
    metalCoords,
    woodCoords,
    transparentCoords,
  };
}

// =============================================================================
// 6. Test Suite Lifecycle & Acceptance Tests (Issue #77)
// =============================================================================

let gpuStubAutoServer = null;

test.before(async () => {
  gpuStubAutoServer = await startStubGpuServer({ interiorAlphaMode: 'auto' });
});

test.after(async () => {
  if (gpuStubAutoServer) {
    await gpuStubAutoServer.stop();
    gpuStubAutoServer = null;
  }
});

test('Issue #77 AC1: Preview & unconfirmed finish candidate discard leave drawingCanvas & committedCanvas 100% unchanged', async () => {
  const h = createE2EApp();
  try {
    h.connectionManager.registerServer({
      name: 'Live GPU Stub Auto',
      url: gpuStubAutoServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const conn = await h.connectionManager.connect();
    assert.equal(conn.ok, true, 'connected to ephemeral gpu_server --interior-alpha-mode auto');
    assert.equal(h.connectionManager.connectionState, CONNECTION_STATES.CONNECTED);
    assert.equal(h.connectionManager.capabilities.interior_alpha_mode, 'auto');
    assert.equal(h.connectionManager.capabilities.features.interior_alpha_translucency, true);

    const scene = populateTwoLayerTranslucencyScene(h);
    const l1 = h.layerStore.getLayer(scene.layer1Id);
    const l2 = h.layerStore.getLayer(scene.layer2Id);

    const l1DrawBefore = new Uint8ClampedArray(h.layerStore.getLayerDrawingImageData(l1.id).data);
    const l1CommBefore = new Uint8ClampedArray(h.layerStore.getLayerCommittedImageData(l1.id).data);
    const l2DrawBefore = new Uint8ClampedArray(h.layerStore.getLayerDrawingImageData(l2.id).data);
    const l2CommBefore = new Uint8ClampedArray(h.layerStore.getLayerCommittedImageData(l2.id).data);
    const l2RevBefore = l2.editRevision;
    const undoBefore = h.engine.history.undoCount;

    // 1. Live Auto-Preview tick onto Layer 2 (translucent preview arrives)
    const tick = h.autoPreview.tick({ reason: 'issue77_preview' });
    assert.equal(tick.dispatched.length, 1, 'dispatches only dirty ON layer_02');
    await Promise.all(tick.promises);
    assert.equal(h.layerStore.hasFreshPreview(l2.id), true, 'layer_02 received fresh translucent preview');

    // Confirm the preview image itself actually has translucent lace holes & tinted glass
    const previewImg = l2.previewCtx.getImageData(0, 0, scene.width, scene.height);
    assert.deepEqual(
      getPx(previewImg, scene.laceHoleCoords[0][0], scene.laceHoleCoords[0][1]),
      [0, 0, 0, 0],
      'preview canvas displays real punched lace openings'
    );
    const sampleGlassPrevA = getPx(
      previewImg,
      scene.glassInteriorCoords[20][0],
      scene.glassInteriorCoords[20][1]
    )[3];
    assert.ok(
      sampleGlassPrevA > 0 && sampleGlassPrevA < 255,
      `preview canvas displays semi-transparent glass (got alpha=${sampleGlassPrevA})`
    );

    // Non-destructive guarantees after preview
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(l2.id).data, l2DrawBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(l2.id).data, l2CommBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(l1.id).data, l1DrawBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(l1.id).data, l1CommBefore), 0);
    assert.equal(l2.editRevision, l2RevBefore);
    assert.equal(h.engine.history.undoCount, undoBefore);

    // Direct PNG export excludes display-only preview
    const directBeforeConfirm = await exportLayerDirect(h.app, {
      layerId: l2.id,
      downloadImpl: () => ({ downloaded: true }),
    });
    const decodedDirect = await decodePngToImageData(directBeforeConfirm.blob);
    assert.equal(
      countRgbaDiffs(decodedDirect.imageData.data, l2DrawBefore),
      0,
      'direct PNG export before confirm must exclude display-only preview'
    );

    // 2. Manual Finish whole-canvas candidate -> compare toggle -> discard!
    const wholeRes = await h.manualFinish.generateFinish({
      layerId: l2.id,
      scope: FINISH_SCOPES.WHOLE,
      settings: { steps: 6, strength: 0.45, guidance_scale: 7.0, seed: 77 },
    });
    assert.equal(wholeRes.status, 'ready', 'whole-canvas finish candidate generated');
    assert.equal(wholeRes.candidate.appliedSettings.interior_alpha_mode, 'auto');
    assert.equal(wholeRes.candidate.appliedSettings.interior_alpha_applied, true);

    // Candidate canvas contains translucent pixels, yet live canvases remain 100% unchanged
    const candImg = wholeRes.candidate.candidateCanvas
      .getContext('2d')
      .getImageData(0, 0, scene.width, scene.height);
    assert.deepEqual(
      getPx(candImg, scene.laceHoleCoords[0][0], scene.laceHoleCoords[0][1]),
      [0, 0, 0, 0]
    );
    h.manualFinish.setCompareMode(COMPARE_MODES.ORIGINAL);
    h.manualFinish.setCompareMode(COMPARE_MODES.CANDIDATE);
    await h.manualFinish.cancelCandidate();

    assert.equal(h.manualFinish.candidate, null);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(l2.id).data, l2DrawBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(l2.id).data, l2CommBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(l1.id).data, l1DrawBefore), 0);
    assert.equal(l2.editRevision, l2RevBefore);
    assert.equal(h.engine.history.undoCount, undoBefore);

    // 3. Regenerate-and-Export cancel also leaves artwork untouched and downloads 0 files
    const cancelRegen = await h.exportController.startRegenerateAndExport({
      layerId: l2.id,
      scope: FINISH_SCOPES.WHOLE,
      settings: { steps: 6, strength: 0.45, guidance_scale: 7.0, seed: 77 },
    });
    assert.equal(cancelRegen.ok, true);
    assert.equal(cancelRegen.status, 'awaiting_confirm');
    await cancelRegen.cancel();
    assert.equal(h.pngDownloads.length, 0, '0 PNG downloads on cancel');
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(l2.id).data, l2DrawBefore), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(l2.id).data, l2CommBefore), 0);
  } finally {
    h.cleanup();
  }
});

test('Issue #77 AC2 & AC3: Lasso translucent finish confirm on Layer 2, sibling Layer 1 protection, .assetink.json offline reload, and straight-alpha PNG export parity', async () => {
  const h = createE2EApp();
  try {
    h.connectionManager.registerServer({
      name: 'Live GPU Stub Auto',
      url: gpuStubAutoServer.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    assert.equal((await h.connectionManager.connect()).ok, true);

    const scene = populateTwoLayerTranslucencyScene(h);
    const l1 = h.layerStore.getLayer(scene.layer1Id);
    const l2 = h.layerStore.getLayer(scene.layer2Id);

    const l1BeforeComp = new Uint8ClampedArray(h.layerStore.getLayerCompositeImageData(l1.id).data);
    const l2BeforeComp = new Uint8ClampedArray(h.layerStore.getLayerCompositeImageData(l2.id).data);
    const l1RevBefore = l1.editRevision;

    // Active lasso covering Lace [4..36) + Tinted Glass [36..68) + left half of Gold Metal [68..84),
    // leaving right half of Gold Metal [84..96), ALL of Dark Wood [96..124), and margins OUTSIDE lasso!
    h.lassoTool.setPolygon([
      [4, 8],
      [84, 8],
      [84, 56],
      [4, 56],
    ]);
    assert.equal(h.lassoTool.hasSelection(), true);
    const lassoMaskImg = h.lassoTool
      .getRegionMaskCanvas()
      .getContext('2d')
      .getImageData(0, 0, scene.width, scene.height);

    // First verify explicit `preserve` override keeps exact input alpha byte-for-byte
    const preserveCand = await h.manualFinish.generateFinish({
      layerId: l2.id,
      scope: FINISH_SCOPES.LASSO,
      settings: {
        steps: 6,
        strength: 0.45,
        guidance_scale: 7.0,
        seed: 77,
        interior_alpha_mode: 'preserve',
      },
    });
    assert.equal(preserveCand.status, 'ready');
    assert.equal(preserveCand.candidate.appliedSettings.interior_alpha_mode, 'preserve');
    assert.equal(preserveCand.candidate.appliedSettings.interior_alpha_applied, false);
    const preserveImg = preserveCand.candidate.candidateCanvas
      .getContext('2d')
      .getImageData(0, 0, scene.width, scene.height);
    assert.equal(
      countAlphaDiffs(preserveImg.data, l2BeforeComp),
      0,
      'preserve mode candidate alpha must match input alpha byte-for-byte'
    );
    await h.manualFinish.cancelCandidate();

    // Now run `auto` translucent lasso finish on Layer 2 and CONFIRM!
    const undoBefore = h.engine.history.undoCount;
    const autoCand = await h.manualFinish.generateFinish({
      layerId: l2.id,
      scope: FINISH_SCOPES.LASSO,
      settings: { steps: 6, strength: 0.45, guidance_scale: 7.0, seed: 77 },
    });
    assert.equal(autoCand.status, 'ready');
    assert.equal(autoCand.candidate.appliedSettings.interior_alpha_mode, 'auto');
    assert.equal(autoCand.candidate.appliedSettings.interior_alpha_applied, true);

    const confirmRes = h.manualFinish.confirmCandidate();
    assert.equal(confirmRes.ok, true);
    assert.equal(h.engine.history.undoCount, undoBefore + 1, 'confirm is exactly 1 undo step');

    const l1AfterComp = h.layerStore.getLayerCompositeImageData(l1.id);
    const l2AfterComp = h.layerStore.getLayerCompositeImageData(l2.id);

    // 1. Sibling Layer 1 protection: ZERO changed pixels and unchanged revision!
    assert.equal(
      countRgbaDiffs(l1AfterComp.data, l1BeforeComp),
      0,
      'Layer 1 (patterned sibling layer) must have 0 changed pixels'
    );
    assert.equal(l1.editRevision, l1RevBefore);

    // 2. Outside lasso on Layer 2: ZERO changed pixels (wood + outside metal + margin)!
    let outsideLassoDiffs = 0;
    for (let y = 0; y < scene.height; y += 1) {
      for (let x = 0; x < scene.width; x += 1) {
        const idx = (y * scene.width + x) * 4;
        if (lassoMaskImg.data[idx + 3] === 0) {
          if (
            l2AfterComp.data[idx] !== l2BeforeComp[idx] ||
            l2AfterComp.data[idx + 1] !== l2BeforeComp[idx + 1] ||
            l2AfterComp.data[idx + 2] !== l2BeforeComp[idx + 2] ||
            l2AfterComp.data[idx + 3] !== l2BeforeComp[idx + 3]
          ) {
            outsideLassoDiffs += 1;
          }
        }
      }
    }
    assert.equal(outsideLassoDiffs, 0, 'Layer 2 must have 0 changed pixels outside lasso');

    // 3. Verify pixel-level translucency invariants inside lasso on Layer 2
    // Lace openings -> canonical (0,0,0,0); threads & 1px white highlight spine -> high alpha
    for (const [x, y] of scene.laceHoleCoords) {
      assert.deepEqual(getPx(l2AfterComp, x, y), [0, 0, 0, 0], `lace hole at (${x},${y})`);
    }
    for (const [x, y] of scene.laceHighlightCoords) {
      assert.ok(
        getPx(l2AfterComp, x, y)[3] >= 220,
        `lace 1px white highlight at (${x},${y}) stayed opaque`
      );
    }
    const opaqueLaceThreads = scene.laceThreadCoords.filter(
      ([x, y]) => getPx(l2AfterComp, x, y)[3] >= 220
    ).length;
    assert.ok(opaqueLaceThreads / scene.laceThreadCoords.length > 0.9);

    // Tinted glass -> 0 < A < 255, blue tint preserved, specular highlight high alpha
    for (const [x, y] of scene.glassInteriorCoords) {
      const [r, g, b, a] = getPx(l2AfterComp, x, y);
      assert.ok(a >= 40 && a <= 210, `glass interior alpha at (${x},${y}) out of range: ${a}`);
      assert.ok(b > r + 25 && b > g, `glass blue tint preserved at (${x},${y}): (${r},${g},${b})`);
    }
    for (const [x, y] of scene.glassSpecularCoords) {
      const [r, g, b, a] = getPx(l2AfterComp, x, y);
      assert.ok(a >= 220, `glass specular highlight alpha at (${x},${y}): ${a}`);
      assert.ok(Math.min(r, g, b) >= 225, `glass specular brightness at (${x},${y})`);
    }

    // Gold metal INSIDE lasso [68..84) stays 100% opaque (0 unintended holes!) & wood outside stays opaque
    for (const [x, y] of scene.metalCoords) {
      const expectedA = x === 95 ? 180 : 255;
      assert.equal(getPx(l2AfterComp, x, y)[3], expectedA, `metal alpha at (${x},${y})`);
    }
    for (const [x, y] of scene.woodCoords) {
      const expectedA = x === 123 ? 160 : 255;
      assert.equal(getPx(l2AfterComp, x, y)[3], expectedA, `wood alpha at (${x},${y})`);
    }

    // 4. Composite Layer 2 over patterned Layer 1 -> lower pattern visible strictly through lace & glass
    const compositeOverL1 = compositeStraightOverRgba(l2AfterComp.data, l1AfterComp.data);
    for (const [x, y] of scene.laceHoleCoords) {
      const i = (y * scene.width + x) * 4;
      assert.deepEqual(
        [compositeOverL1[i], compositeOverL1[i + 1], compositeOverL1[i + 2]],
        [l1AfterComp.data[i], l1AfterComp.data[i + 1], l1AfterComp.data[i + 2]],
        `lower pattern revealed cleanly through lace hole (${x},${y})`
      );
    }
    let glassCellAR = 0;
    let glassCellACnt = 0;
    let glassCellBR = 0;
    let glassCellBCnt = 0;
    for (const [x, y] of scene.glassInteriorCoords) {
      const i = (y * scene.width + x) * 4;
      if (((Math.floor(x / 4) + Math.floor(y / 4)) % 2) === 0) {
        glassCellAR += compositeOverL1[i];
        glassCellACnt += 1;
      } else {
        glassCellBR += compositeOverL1[i];
        glassCellBCnt += 1;
      }
    }
    assert.ok(
      glassCellAR / glassCellACnt - glassCellBR / glassCellBCnt > 50,
      'lower magenta/green checkerboard visibly modulates through tinted glass'
    );
    for (const [x, y] of scene.metalCoords) {
      if (x === 95) continue;
      const i = (y * scene.width + x) * 4;
      assert.deepEqual(
        [compositeOverL1[i], compositeOverL1[i + 1], compositeOverL1[i + 2]],
        [l2AfterComp.data[i], l2AfterComp.data[i + 1], l2AfterComp.data[i + 2]],
        `opaque metal at (${x},${y}) completely occludes lower layer`
      );
    }

    // 5. 1-step Undo & Redo bit-for-bit parity
    const l2CommittedSnap = new Uint8ClampedArray(l2AfterComp.data);
    h.engine.undo();
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCompositeImageData(l2.id).data, l2BeforeComp), 0);
    h.engine.redo();
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCompositeImageData(l2.id).data, l2CommittedSnap), 0);

    // 6. Save to `.assetink.json` -> disconnect -> wipe -> atomic offline reload -> per-layer PNG export!
    // Attach an unmistakable magenta unconfirmed preview before saving to prove it NEVER leaks.
    const decoyPreview = mockDocument.createElement('canvas');
    decoyPreview.width = scene.width;
    decoyPreview.height = scene.height;
    const dctx = decoyPreview.getContext('2d');
    dctx.fillStyle = '#FF00FF';
    dctx.fillRect(0, 0, scene.width, scene.height);
    h.engine.applyLayerPreview(l2.id, l2.editRevision, decoyPreview, {
      documentEpoch: h.layerStore.documentEpoch,
      requestId: 'decoy-preview-must-not-persist',
    });

    const preSaveL1Draw = new Uint8ClampedArray(h.layerStore.getLayerDrawingImageData(l1.id).data);
    const preSaveL1Comm = new Uint8ClampedArray(h.layerStore.getLayerCommittedImageData(l1.id).data);
    const preSaveL2Draw = new Uint8ClampedArray(h.layerStore.getLayerDrawingImageData(l2.id).data);
    const preSaveL2Comm = new Uint8ClampedArray(h.layerStore.getLayerCommittedImageData(l2.id).data);
    const preSaveExports = await exportAllLayersDirect(h.app, {
      prefix: 'issue77-presave',
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(preSaveExports.ok, true);
    assert.equal(preSaveExports.count, 2);

    const projectJson = serializeProjectToJson(h.app);
    assertProjectContainsNoSecretsOrTransient(JSON.parse(projectJson));

    // Disconnect and wipe document to prove 100% offline atomic reload
    h.connectionManager.disconnect();
    h.engine.newDocument(64, 64);

    const reloadRes = await loadProjectIntoApp(h.app, projectJson);
    assert.equal(reloadRes.ok, true, `offline atomic reload failed: ${reloadRes.message || ''}`);
    assert.equal(reloadRes.summary.width, scene.width);
    assert.equal(reloadRes.summary.height, scene.height);
    assert.equal(reloadRes.summary.layerCount, 2);
    assert.equal(reloadRes.summary.hasRegionMask, true);
    assert.equal(h.layerStore.hasFreshPreview(scene.layer2Id), false, 'decoy preview excluded');

    // Exact drawingCanvas & committedCanvas byte parity for both layers after reload
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(scene.layer1Id).data, preSaveL1Draw), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(scene.layer1Id).data, preSaveL1Comm), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData(scene.layer2Id).data, preSaveL2Draw), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData(scene.layer2Id).data, preSaveL2Comm), 0);

    // Per-layer 8-bit straight-alpha RGBA PNG export AFTER reload -> 0 pixel diff!
    const postReloadExports = await exportAllLayersDirect(h.app, {
      prefix: 'issue77-postreload',
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(postReloadExports.ok, true);
    assert.equal(postReloadExports.count, 2);

    for (let i = 0; i < 2; i += 1) {
      const pre = preSaveExports.items[i];
      const post = postReloadExports.items[i];
      const pngMeta = inspectPngBase64(post.pngBase64, {
        expectedWidth: scene.width,
        expectedHeight: scene.height,
      });
      assert.equal(pngMeta.bitDepth, 8, `${post.layerId} PNG bit depth must be 8`);
      assert.equal(pngMeta.colorType, 6, `${post.layerId} PNG color type must be 6 (RGBA)`);

      const decPre = decodePngToRgba(new Uint8Array(await pre.blob.arrayBuffer()));
      const decPost = decodePngToRgba(new Uint8Array(await post.blob.arrayBuffer()));
      assert.equal(
        countRgbaDiffs(decPre.pixels, decPost.pixels),
        0,
        `${post.layerId} exported PNG must have 0 pixel diff before vs after reload`
      );

      const cmp = await compareLayerToExportedPng(h.layerStore, post.layerId, post.blob, {
        backgrounds: ['#FFFFFF', '#000000', '#111827', '#22C55E'],
      });
      assert.equal(cmp.exactMatch, true, `${post.layerId} compareLayerToExportedPng exactMatch`);
      assert.equal(cmp.mismatchedPixels, 0);
      assert.equal(cmp.maxChannelDiff, 0);
      for (const bg of cmp.backgroundChecks) {
        assert.equal(bg.exactMatch, true, `${post.layerId} background ${bg.color} exactMatch`);
      }

      if (post.layerId === scene.layer2Id) {
        assert.ok(cmp.transparentPixels > 0, 'Layer 2 PNG preserves transparent openings/border');
        assert.ok(cmp.semiTransparentPixels > 0, 'Layer 2 PNG preserves semi-transparent glass');
        assert.ok(cmp.opaquePixels > 0, 'Layer 2 PNG preserves opaque threads/metal/wood');
        assert.equal(
          countRgbaDiffs(decPost.pixels, l2CommittedSnap),
          0,
          'Layer 2 exported PNG matches post-confirm translucent RGBA bytes with 0 diff'
        );
      }
    }

    // Corrupt project file must be rejected atomically without altering loaded translucent layers
    const corruptRes = await loadProjectIntoApp(h.app, '{"format":"assetink-project","schema_version":1,"broken":');
    assert.equal(corruptRes.ok, false);
    assert.equal(
      countRgbaDiffs(h.layerStore.getLayerCompositeImageData(scene.layer2Id).data, l2CommittedSnap),
      0,
      'corrupt load failure left live translucent layer 100% untouched'
    );

    // 7. Reconnect and verify Regenerate-and-Export confirm downloads exact straight-alpha translucent PNG
    assert.equal((await h.connectionManager.connect()).ok, true);
    const regenSession = await h.exportController.startRegenerateAndExport({
      layerId: scene.layer2Id,
      scope: FINISH_SCOPES.LASSO,
      prefix: 'issue77-regen',
      settings: { steps: 6, strength: 0.45, guidance_scale: 7.0, seed: 77 },
    });
    assert.equal(regenSession.ok, true);
    assert.equal(regenSession.status, 'awaiting_confirm');
    assert.equal(h.pngDownloads.length, 0, '0 downloads prior to confirm');
    const regenExportRes = await regenSession.confirmAndExport();
    assert.equal(regenExportRes.ok, true);
    assert.equal(regenExportRes.status, 'exported');
    assert.equal(h.pngDownloads.length, 1, 'exactly 1 PNG downloaded on confirm');
    const cmpRegen = await compareLayerToExportedPng(
      h.layerStore,
      scene.layer2Id,
      h.pngDownloads[0].blob,
      { backgrounds: ['#FFFFFF', '#000000', '#111827', '#22C55E'] }
    );
    assert.equal(cmpRegen.exactMatch, true, 'regenerate-and-export PNG matches committed translucent layer');
    assert.equal(cmpRegen.mismatchedPixels, 0);
    assert.ok(cmpRegen.transparentPixels > 0 && cmpRegen.semiTransparentPixels > 0 && cmpRegen.opaquePixels > 0);
    // Sibling Layer 1 remained untouched even through regenerate-and-export
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCompositeImageData(scene.layer1Id).data, l1BeforeComp), 0);
  } finally {
    h.cleanup();
  }
});

test('Issue #77 AC4: Legacy v1 .assetink.json (without any #77 fields) loads cleanly and preserves artwork & alpha byte-for-byte', async () => {
  const h = createE2EApp({ width: 64, height: 64 });
  try {
    const w = 64;
    const hPx = 64;

    // Craft authentic legacy v1 drawing & committed 8-bit straight-alpha RGBA PNGs
    // containing opaque (A=255), semi-transparent (A=128, A=73), and transparent (A=0) pixels
    const l1Draw = new Uint8ClampedArray(w * hPx * 4);
    const l1Comm = new Uint8ClampedArray(w * hPx * 4);
    const l2Draw = new Uint8ClampedArray(w * hPx * 4);
    const l2Comm = new Uint8ClampedArray(w * hPx * 4);

    for (let y = 8; y < 56; y += 1) {
      for (let x = 8; x < 32; x += 1) {
        setPixel(l1Draw, w, x, y, 139, 90, 43, x === 8 ? 128 : 255);
      }
      for (let x = 32; x < 56; x += 1) {
        setPixel(l1Comm, w, x, y, 176, 184, 193, x === 55 ? 73 : 255);
      }
    }
    for (let y = 12; y < 44; y += 1) {
      for (let x = 16; x < 48; x += 1) {
        setPixel(l2Draw, w, x, y, 101, 187, 233, y < 20 ? 150 : 255);
      }
    }
    for (let y = 44; y < 56; y += 1) {
      for (let x = 16; x < 48; x += 1) {
        setPixel(l2Comm, w, x, y, 220, 180, 60, 200);
      }
    }

    const mask1 = new SemanticMaskBuffer(w, hPx);
    for (let y = 8; y < 56; y += 1) {
      for (let x = 8; x < 32; x += 1) mask1.set(x, y, 1);
      for (let x = 32; x < 56; x += 1) mask1.set(x, y, 2);
    }
    const mask2 = new SemanticMaskBuffer(w, hPx);
    for (let y = 12; y < 44; y += 1) {
      for (let x = 16; x < 48; x += 1) mask2.set(x, y, 2);
    }

    const b64 = (rgba) => Buffer.from(encodeRgbaPng(rgba, w, hPx)).toString('base64');

    // Strictly legacy v1 schema: ZERO #77 fields (no interior_alpha_mode), ZERO #79 materialReferences,
    // ZERO #74 generation_strength!
    const legacyV1Project = {
      format: PROJECT_FORMAT,
      schema_version: PROJECT_SCHEMA_VERSION,
      saved_at: '2026-01-15T12:00:00.000Z',
      canvas: { width: w, height: hPx },
      active_layer_id: 'layer_02',
      layer_seq: 2,
      layers: [
        {
          layer_id: 'layer_01',
          name: 'Legacy Base',
          visible: true,
          opacity: 1.0,
          auto_preview_enabled: true,
          edit_revision: 4,
          drawing_png_base64: b64(l1Draw),
          committed_png_base64: b64(l1Comm),
          semantic_mask_u16_base64: mask1.toBase64(),
        },
        {
          layer_id: 'layer_02',
          name: 'Legacy Overlay',
          visible: true,
          opacity: 0.9,
          auto_preview_enabled: false,
          edit_revision: 2,
          drawing_png_base64: b64(l2Draw),
          committed_png_base64: b64(l2Comm),
          semantic_mask_u16_base64: mask2.toBase64(),
        },
      ],
      region_mask_png_base64: null,
      palette: {
        version: 1,
        idSeq: 2,
        maskIndexSeq: 2,
        globalPrompt: 'clean game prop illustration',
        negativePrompt: 'blurry, text',
        referenceImage: null,
        activeMaterialId: 'mat_wood',
        materials: [
          {
            id: 'mat_wood',
            maskIndex: 1,
            name: 'Wood',
            prompt: 'carved wood grain',
            color: '#8B5A2B',
            palette_colors: ['#8B5A2B'],
            opacity: 1.0,
          },
          {
            id: 'mat_metal',
            maskIndex: 2,
            name: 'Metal',
            prompt: 'brushed metal',
            color: '#B0B8C1',
            palette_colors: ['#B0B8C1'],
            opacity: 1.0,
          },
        ],
      },
      settings: {
        manual_finish_scope: 'whole',
        auto_preview_interval_ms: 5000,
        show_previews: true,
        show_semantic_overlay: false,
        brush: {
          size: 8,
          opacity: 1.0,
          color: '#8B5A2B',
          pressure_affects_size: true,
        },
      },
    };

    const loadRes = await loadProjectIntoApp(h.app, JSON.stringify(legacyV1Project));
    assert.equal(loadRes.ok, true, `legacy v1 load failed: ${loadRes.message || ''}`);
    assert.equal(loadRes.summary.layerCount, 2);
    assert.equal(loadRes.summary.activeLayerId, 'layer_02');
    assert.equal(h.layerStore.width, w);
    assert.equal(h.layerStore.height, hPx);

    // Byte-for-byte preservation of both drawingCanvas and committedCanvas RGBA & alpha
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData('layer_01').data, l1Draw), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData('layer_01').data, l1Comm), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerDrawingImageData('layer_02').data, l2Draw), 0);
    assert.equal(countRgbaDiffs(h.layerStore.getLayerCommittedImageData('layer_02').data, l2Comm), 0);

    // Per-layer direct PNG export of loaded legacy v1 layers matches composite byte-for-byte
    const legacyExports = await exportAllLayersDirect(h.app, {
      prefix: 'legacy-v1',
      staggerDelayMs: 0,
      downloadImpl: () => ({ downloaded: true }),
    });
    assert.equal(legacyExports.ok, true);
    assert.equal(legacyExports.count, 2);
    for (const item of legacyExports.items) {
      const cmp = await compareLayerToExportedPng(h.layerStore, item.layerId, item.blob, {
        backgrounds: ['#FFFFFF', '#111827'],
      });
      assert.equal(cmp.exactMatch, true, `legacy ${item.layerId} PNG export exactMatch`);
      assert.equal(cmp.mismatchedPixels, 0);
    }
  } finally {
    h.cleanup();
  }
});
