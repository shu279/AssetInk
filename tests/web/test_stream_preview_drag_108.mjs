/**
 * Real Pointer-Drag Regression Suite for Issue #108:
 * Live mid-stroke streaming from CanvasEngine -> StreamPreviewController -> GPU Server.
 *
 * Verifies end-to-end real pointer drags (`pointerdown` -> `pointermove` xN -> `pointerup`)
 * across Mode B (`low_latency_sdxl`), Mode C (`stream_diffusion`), and Mode A (`poll_5s`):
 * 1. `CanvasEngine` emits `stroke:start`, `stroke:move`, `stroke:commit` (and `stroke:cancel`),
 *    and `engine.exportLayerApiInput(layerId)` captures live in-progress pixels & semanticMask
 *    non-destructively without mutating `drawingCanvas`, `semanticMask`, `editRevision`, or undo history.
 * 2. In Modes B and C, real drags call `notifyStrokeMove` > 0 and dispatch AND apply mid-stroke
 *    `stroke_stream` previews BEFORE `pointerup` (`applied_during_stroke > 0`) on blank layers
 *    (`editRevision === 0`), subsequent strokes, and eraser strokes, with live preview rendering.
 * 3. `pointerup` commits once and dispatches `pen_up_final`; late or out-of-order mid-stroke
 *    responses NEVER roll back `pen_up_final` or newer mid-stroke previews.
 * 4. Apple Pencil (`pointerType: 'pen'`) variable pressure width and mouse (`pointerType: 'mouse'`)
 *    fixed width remain 100% preserved during active live streaming drags.
 * 5. Project-switch (#93), layer-switch, Stop, Disconnect, Manual Finish, and Mode A isolation
 *    remain 100% intact during active live drags.
 * 6. Live HTTP E2E against `python3 -B -m server.gpu_server --backend stub --enable-stream-preview`
 *    verifies real mid-stroke `stream_preview_applied === true` (`stream_skipped === false`) BEFORE
 *    `pointerup` and crisp `pen_up_final` after `pointerup`.
 * 7. Zero Japanese characters across all touched runtime files.
 *
 * Run with: node --test tests/web/test_stream_preview_drag_108.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Pure-Node Spec-Compliant 8-bit Straight-Alpha RGBA PNG Codec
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

function crc32(bytes, start = 0, len = bytes.length - start) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(buf, off, val) {
  buf[off] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

function readU32BE(buf, off) {
  return ((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0;
}

function makeChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  writeU32BE(out, 0, data.length);
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  writeU32BE(out, 8 + data.length, crc32(out, 4, 4 + data.length));
  return out;
}

function encodeRgbaPngBase64(rgba, width, height) {
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const c1 = makeChunk('IHDR', ihdr);
  const c2 = makeChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const c3 = makeChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(PNG_SIG.length + c1.length + c2.length + c3.length);
  let p = 0;
  out.set(PNG_SIG, p); p += PNG_SIG.length;
  out.set(c1, p); p += c1.length;
  out.set(c2, p); p += c2.length;
  out.set(c3, p);
  return Buffer.from(out).toString('base64');
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function decodePngBase64(b64) {
  const clean = b64.startsWith('data:image/png;base64,')
    ? b64.slice('data:image/png;base64,'.length)
    : b64;
  const bytes = Uint8Array.from(Buffer.from(clean, 'base64'));
  let off = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idats = [];
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(
      bytes[off + 4],
      bytes[off + 5],
      bytes[off + 6],
      bytes[off + 7]
    );
    const payload = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
      colorType = payload[9];
    } else if (type === 'IDAT') {
      idats.push(payload);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const inflated = zlib.inflateSync(Buffer.concat(idats));
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 4 ? 2 : 1;
  const stride = width * bpp;
  const raw = new Uint8Array(stride * height);
  for (let y = 0; y < height; y += 1) {
    const ft = inflated[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const dst = y * stride;
    const prev = (y - 1) * stride;
    for (let x = 0; x < stride; x += 1) {
      const f = inflated[src + x];
      const l = x >= bpp ? raw[dst + x - bpp] : 0;
      const u = y > 0 ? raw[prev + x] : 0;
      const ul = y > 0 && x >= bpp ? raw[prev + x - bpp] : 0;
      raw[dst + x] =
        ft === 0 ? f :
        ft === 1 ? (f + l) & 0xff :
        ft === 2 ? (f + u) & 0xff :
        ft === 3 ? (f + ((l + u) >>> 1)) & 0xff :
        (f + paeth(l, u, ul)) & 0xff;
    }
  }
  const pixels = new Uint8ClampedArray(width * height * 4);
  if (colorType === 6) {
    pixels.set(raw);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < width * height; i += 1, j += 3) {
      pixels[i * 4] = raw[j];
      pixels[i * 4 + 1] = raw[j + 1];
      pixels[i * 4 + 2] = raw[j + 2];
      pixels[i * 4 + 3] = 255;
    }
  } else if (colorType === 0) {
    for (let i = 0; i < width * height; i += 1) {
      const g = raw[i];
      pixels[i * 4] = g;
      pixels[i * 4 + 1] = g;
      pixels[i * 4 + 2] = g;
      pixels[i * 4 + 3] = 255;
    }
  }
  return { width, height, naturalWidth: width, naturalHeight: height, _pixels: pixels };
}

function makeSolidPngBase64(width, height, [r, g, b, a]) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r;
    rgba[i + 1] = g;
    rgba[i + 2] = b;
    rgba[i + 3] = a;
  }
  return encodeRgbaPngBase64(rgba, width, height);
}

function countVisiblePixels(rgba) {
  let count = 0;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] > 0) count += 1;
  }
  return count;
}

function countMaskWhitePixels(rgba) {
  let count = 0;
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i] === 255 && rgba[i + 1] === 255 && rgba[i + 2] === 255 && rgba[i + 3] === 255) {
      count += 1;
    }
  }
  return count;
}

function getPixel(canvasOrImg, x, y) {
  const buf = canvasOrImg._pixels;
  const i = (y * canvasOrImg.width + x) * 4;
  return [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]];
}

function measureColumnThickness(canvas, x) {
  const buf = canvas._pixels;
  const w = canvas.width;
  const h = canvas.height;
  let minY = h;
  let maxY = -1;
  for (let y = 0; y < h; y += 1) {
    if (buf[(y * w + x) * 4 + 3] > 0) {
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  return maxY >= minY ? maxY - minY + 1 : 0;
}

// =============================================================================
// 2. Faithful Software Canvas 2D + Headless DOM Harness for Real CanvasEngine
// =============================================================================

function parseColor(colorStr) {
  if (typeof colorStr !== 'string') return [0, 0, 0, 255];
  const s = colorStr.trim();
  if (s === 'transparent') return [0, 0, 0, 0];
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
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
  if (m) {
    return [
      Math.round(Number(m[1])),
      Math.round(Number(m[2])),
      Math.round(Number(m[3])),
      m[4] === undefined ? 255 : Math.round(Number(m[4]) * 255),
    ];
  }
  return [0, 0, 0, 255];
}

function blendPixel(buf, idx, sr, sg, sb, sa, op) {
  if (sa <= 0) return;
  const srcA = sa / 255;
  if (op === 'destination-out') {
    const keep = 1 - srcA;
    buf[idx + 3] = Math.round(buf[idx + 3] * keep);
    if (buf[idx + 3] === 0) {
      buf[idx] = 0;
      buf[idx + 1] = 0;
      buf[idx + 2] = 0;
    }
    return;
  }
  const dstA = buf[idx + 3] / 255;
  const outA = srcA + dstA * (1 - srcA);
  if (outA <= 0) {
    buf[idx] = 0;
    buf[idx + 1] = 0;
    buf[idx + 2] = 0;
    buf[idx + 3] = 0;
    return;
  }
  buf[idx] = Math.round((sr * srcA + buf[idx] * dstA * (1 - srcA)) / outA);
  buf[idx + 1] = Math.round((sg * srcA + buf[idx + 1] * dstA * (1 - srcA)) / outA);
  buf[idx + 2] = Math.round((sb * srcA + buf[idx + 2] * dstA * (1 - srcA)) / outA);
  buf[idx + 3] = Math.round(outA * 255);
}

class SoftwareImageData {
  constructor(a, b, c) {
    if (a instanceof Uint8ClampedArray) {
      this.data = a;
      this.width = b;
      this.height = c;
    } else {
      this.width = a;
      this.height = b;
      this.data = new Uint8ClampedArray(a * b * 4);
    }
  }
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
    this._tx = 0;
    this._ty = 0;
    this._sx = 1;
    this._sy = 1;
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
      tx: this._tx,
      ty: this._ty,
      sx: this._sx,
      sy: this._sy,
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
    this._tx = prev.tx;
    this._ty = prev.ty;
    this._sx = prev.sx;
    this._sy = prev.sy;
  }

  setTransform(a, _b, _c, d, e, f) {
    this._sx = Number.isFinite(a) ? a : 1;
    this._sy = Number.isFinite(d) ? d : 1;
    this._tx = Number.isFinite(e) ? e : 0;
    this._ty = Number.isFinite(f) ? f : 0;
  }

  translate(x, y) {
    this._tx += x * this._sx;
    this._ty += y * this._sy;
  }

  scale(sx, sy) {
    this._sx *= sx;
    this._sy *= sy;
  }

  rotate() {}
  clip() {}
  setLineDash() {}
  createPattern() { return {}; }
  strokeRect() {}

  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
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
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x * this._sx + this._tx));
    const y0 = Math.max(0, Math.floor(y * this._sy + this._ty));
    const x1 = Math.min(cw, Math.ceil((x + w) * this._sx + this._tx));
    const y1 = Math.min(ch, Math.ceil((y + h) * this._sy + this._ty));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }

  beginPath() { this._ops = []; }
  arc(x, y, r) { this._ops.push({ type: 'arc', x, y, r }); }
  moveTo(x, y) { this._ops.push({ type: 'moveTo', x, y }); }
  lineTo(x, y) { this._ops.push({ type: 'lineTo', x, y }); }
  rect(x, y, w, h) { this._ops.push({ type: 'rect', x, y, w, h }); }

  _stampCircle(cx, cy, radius, r, g, b, effA) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(cx - radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const x1 = Math.min(cw - 1, Math.ceil(cx + radius));
    const y1 = Math.min(ch - 1, Math.ceil(cy + radius));
    const r2 = radius * radius;
    const buf = this.canvas._pixels;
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

  fill() {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    for (const op of this._ops) {
      if (op.type === 'arc') {
        this._stampCircle(op.x, op.y, op.r, r, g, b, effA);
      }
    }
  }

  stroke() {
    const [r, g, b, a] = parseColor(this.strokeStyle);
    const effA = Math.round(a * this.globalAlpha);
    const radius = Math.max(0.5, this.lineWidth / 2);
    let cur = null;
    for (const op of this._ops) {
      if (op.type === 'moveTo') {
        cur = { x: op.x, y: op.y };
      } else if (op.type === 'lineTo' && cur) {
        const dx = op.x - cur.x;
        const dy = op.y - cur.y;
        const dist = Math.hypot(dx, dy);
        const steps = Math.max(1, Math.ceil(dist * 2));
        for (let i = 0; i <= steps; i += 1) {
          const t = i / steps;
          this._stampCircle(cur.x + dx * t, cur.y + dy * t, radius, r, g, b, effA);
        }
        cur = { x: op.x, y: op.y };
      }
    }
  }

  drawImage(src, dx = 0, dy = 0, dw = null, dh = null) {
    if (!src || !src._pixels) return;
    const sw = src.width;
    const sh = src.height;
    const targetW = dw ?? sw;
    const targetH = dh ?? sh;
    const dst = this.canvas._pixels;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const effScaleX = this._sx;
    const effScaleY = this._sy;
    const outX0 = Math.max(0, Math.floor(dx * effScaleX + this._tx));
    const outY0 = Math.max(0, Math.floor(dy * effScaleY + this._ty));
    const outX1 = Math.min(cw, Math.ceil((dx + targetW) * effScaleX + this._tx));
    const outY1 = Math.min(ch, Math.ceil((dy + targetH) * effScaleY + this._ty));

    for (let py = outY0; py < outY1; py += 1) {
      const sy = Math.min(
        sh - 1,
        Math.max(0, Math.floor(((py - this._ty) / effScaleY - dy) * (sh / targetH)))
      );
      for (let px = outX0; px < outX1; px += 1) {
        const sx = Math.min(
          sw - 1,
          Math.max(0, Math.floor(((px - this._tx) / effScaleX - dx) * (sw / targetW)))
        );
        const sIdx = (sy * sw + sx) * 4;
        const sa = Math.round(src._pixels[sIdx + 3] * this.globalAlpha);
        if (sa <= 0) continue;
        blendPixel(
          dst,
          (py * cw + px) * 4,
          src._pixels[sIdx],
          src._pixels[sIdx + 1],
          src._pixels[sIdx + 2],
          sa,
          this.globalCompositeOperation
        );
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    const cw = this.canvas.width;
    const buf = this.canvas._pixels;
    for (let row = 0; row < h; row += 1) {
      const srcRow = ((y + row) * cw + x) * 4;
      out.set(buf.subarray(srcRow, srcRow + w * 4), row * w * 4);
    }
    return new SoftwareImageData(out, w, h);
  }

  putImageData(imgData, dx = 0, dy = 0) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    const sw = imgData.width;
    const sh = imgData.height;
    for (let row = 0; row < sh; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      for (let col = 0; col < sw; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= cw) continue;
        const s = (row * sw + col) * 4;
        const d = (ty * cw + tx) * 4;
        buf[d] = imgData.data[s];
        buf[d + 1] = imgData.data[s + 1];
        buf[d + 2] = imgData.data[s + 2];
        buf[d + 3] = imgData.data[s + 3];
      }
    }
  }
}

class FakeClassList {
  constructor() { this._set = new Set(); }
  add(...names) { for (const n of names) if (n) this._set.add(n); }
  remove(...names) { for (const n of names) this._set.delete(n); }
  contains(n) { return this._set.has(n); }
  toggle(n, force) {
    if (force === undefined) {
      if (this._set.has(n)) { this._set.delete(n); return false; }
      this._set.add(n); return true;
    }
    if (force) { this._set.add(n); return true; }
    this._set.delete(n); return false;
  }
}

class FakeElement {
  constructor(tagName = 'div', ownerDoc = null) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDoc;
    this.id = '';
    this.type = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.title = '';
    this.dataset = {};
    this.style = {};
    this.classList = new FakeClassList();
    this.children = [];
    this.parentNode = null;
    this._attrs = new Map();
    this._listeners = new Map();
    this._textContent = '';
    this._rect = { left: 0, top: 0, width: 64, height: 64 };
  }

  get className() { return Array.from(this.classList._set).join(' '); }
  set className(v) {
    this.classList._set.clear();
    for (const tok of String(v || '').split(/\s+/)) {
      if (tok) this.classList._set.add(tok);
    }
  }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }

  get innerHTML() { return this.textContent; }
  set innerHTML(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  appendChild(child) {
    if (!child) return child;
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  append(...nodes) {
    for (const n of nodes) {
      if (typeof n === 'string') {
        this._textContent += n;
      } else if (n) {
        this.appendChild(n);
      }
    }
  }

  insertBefore(child, ref) {
    const idx = this.children.indexOf(ref);
    child.parentNode = this;
    if (idx >= 0) this.children.splice(idx, 0, child);
    else this.children.push(child);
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

  setAttribute(k, v) {
    const val = String(v);
    this._attrs.set(k, val);
    if (k === 'id') this.id = val;
    if (k === 'value') this.value = val;
    if (k === 'class') this.className = val;
    if (k.startsWith('data-')) {
      const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = val;
    }
  }
  getAttribute(k) { return this._attrs.has(k) ? this._attrs.get(k) : null; }
  removeAttribute(k) { this._attrs.delete(k); }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  dispatchEvent(ev) {
    if (!ev.preventDefault) ev.preventDefault = () => {};
    if (!ev.target) ev.target = this;
    if (!ev.currentTarget) ev.currentTarget = this;
    const set = this._listeners.get(ev.type);
    if (set) {
      for (const fn of Array.from(set)) fn(ev);
    }
    return true;
  }

  getBoundingClientRect() { return { ...this._rect }; }
  get clientWidth() { return this._rect.width; }
  get clientHeight() { return this._rect.height; }

  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  querySelectorAll(selector) {
    const out = [];
    const visit = (node) => {
      for (const ch of node.children) {
        if (matchesSimpleSelector(ch, selector)) out.push(ch);
        visit(ch);
      }
    };
    visit(this);
    return out;
  }
}

function matchesSimpleSelector(el, selector) {
  const s = String(selector || '').trim();
  if (!s) return false;
  if (s.startsWith('#')) return el.id === s.slice(1);
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  return el.tagName.toLowerCase() === s.toLowerCase();
}

class SoftwareCanvas extends FakeElement {
  constructor(width = 64, height = 64, ownerDoc = null) {
    super('canvas', ownerDoc);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
    this._capturedPointers = new Set();
    this._rect = { left: 0, top: 0, width, height };
  }

  get width() { return this._width; }
  set width(w) {
    const next = Math.max(0, Math.trunc(Number(w) || 0));
    this._width = next;
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width * this._height) * 4);
  }

  get height() { return this._height; }
  set height(h) {
    const next = Math.max(0, Math.trunc(Number(h) || 0));
    this._height = next;
    this._pixels = new Uint8ClampedArray(Math.max(1, this._width * this._height) * 4);
  }

  getContext() { return this._ctx; }

  toDataURL() {
    return `data:image/png;base64,${encodeRgbaPngBase64(this._pixels, this._width, this._height)}`;
  }

  setPointerCapture(pid) { this._capturedPointers.add(pid); }
  releasePointerCapture(pid) { this._capturedPointers.delete(pid); }
  hasPointerCapture(pid) { return this._capturedPointers.has(pid); }
}

function installGlobalHeadlessEnv(viewportWidth = 128, viewportHeight = 128) {
  const prevWindow = globalThis.window;
  const prevDocument = globalThis.document;
  const prevImageData = globalThis.ImageData;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;

  const windowListeners = new Map();
  const docListeners = new Map();

  const body = new FakeElement('body');
  const head = new FakeElement('head');
  const doc = {
    body,
    head,
    hidden: false,
    activeElement: null,
    location: { search: '' },
    createElement(tag) {
      if (String(tag).toLowerCase() === 'canvas') {
        return new SoftwareCanvas(viewportWidth, viewportHeight, doc);
      }
      return new FakeElement(tag, doc);
    },
    createElementNS(_ns, tag) {
      return doc.createElement(tag);
    },
    createTextNode(text) {
      const el = new FakeElement('#text', doc);
      el._textContent = String(text ?? '');
      return el;
    },
    getElementById(id) {
      const found = body.querySelector(`#${id}`);
      return found || null;
    },
    querySelector(sel) { return body.querySelector(sel); },
    querySelectorAll(sel) { return body.querySelectorAll(sel); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, new Set());
      docListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      docListeners.get(type)?.delete(fn);
    },
  };

  const win = {
    devicePixelRatio: 1,
    innerWidth: 1280,
    innerHeight: 800,
    localStorage: null,
    sessionStorage: null,
    matchMedia: () => ({
      matches: false,
      addEventListener() {},
      removeEventListener() {},
    }),
    addEventListener(type, fn) {
      if (!windowListeners.has(type)) windowListeners.set(type, new Set());
      windowListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      windowListeners.get(type)?.delete(fn);
    },
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ImageData = SoftwareImageData;
  globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
  globalThis.cancelAnimationFrame = (id) => clearTimeout(id);

  return {
    doc,
    win,
    restore() {
      globalThis.window = prevWindow;
      globalThis.document = prevDocument;
      globalThis.ImageData = prevImageData;
      globalThis.requestAnimationFrame = prevRaf;
      globalThis.cancelAnimationFrame = prevCancelRaf;
    },
  };
}

// =============================================================================
// 3. Deterministic Virtual Monotonic Clock + Pointer Event Helpers
// =============================================================================

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
    await Promise.resolve();
  }
}

class VirtualClock {
  constructor(initialMs = 1000) {
    this._now = initialMs;
    this._seq = 0;
    this._tasks = new Map();
  }

  nowMs() { return this._now; }

  setTimeout(fn, delayMs = 0) {
    this._seq += 1;
    const id = this._seq;
    this._tasks.set(id, {
      id,
      fn,
      at: this._now + Math.max(0, Number(delayMs) || 0),
      interval: null,
      cancelled: false,
    });
    return id;
  }

  clearTimeout(id) {
    const t = this._tasks.get(id);
    if (t) {
      t.cancelled = true;
      this._tasks.delete(id);
    }
  }

  setInterval(fn, intervalMs) {
    this._seq += 1;
    const id = this._seq;
    const step = Math.max(1, Number(intervalMs) || 1);
    this._tasks.set(id, { id, fn, at: this._now + step, interval: step, cancelled: false });
    return id;
  }

  clearInterval(id) { this.clearTimeout(id); }

  _nextDueTask(limitMs) {
    let best = null;
    for (const task of this._tasks.values()) {
      if (task.cancelled || task.at > limitMs) continue;
      if (!best || task.at < best.at || (task.at === best.at && task.id < best.id)) {
        best = task;
      }
    }
    return best;
  }

  async advanceBy(deltaMs) {
    const limit = this._now + Math.max(0, Number(deltaMs) || 0);
    await flushMicrotasks();
    while (true) {
      const task = this._nextDueTask(limit);
      if (!task) break;
      this._now = task.at;
      if (task.interval !== null) {
        task.at = this._now + task.interval;
      } else {
        this._tasks.delete(task.id);
      }
      if (!task.cancelled) {
        task.fn();
        await flushMicrotasks();
      }
    }
    this._now = limit;
    await flushMicrotasks();
  }
}

function makePointerEvent(type, {
  clientX,
  clientY,
  pointerId = 1,
  pointerType = 'mouse',
  pressure = 0.5,
  button = 0,
  buttons = 1,
  isPrimary = true,
  timeStamp = 0,
  coalesced = null,
} = {}) {
  const ev = {
    type,
    clientX,
    clientY,
    pointerId,
    pointerType,
    pressure,
    tiltX: 0,
    tiltY: 0,
    button,
    buttons,
    isPrimary,
    timeStamp,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
    preventDefault() {},
    getCoalescedEvents() {
      return Array.isArray(coalesced) && coalesced.length > 0 ? coalesced : [ev];
    },
  };
  return ev;
}

function canvasPointToClient(engine, cx, cy) {
  return engine.canvasToScreen(cx, cy);
}

function dispatchPointer(engine, type, cx, cy, opts = {}) {
  const screen = canvasPointToClient(engine, cx, cy);
  const ev = makePointerEvent(type, {
    clientX: screen.clientX,
    clientY: screen.clientY,
    ...opts,
  });
  engine.displayCanvas.dispatchEvent(ev);
  return ev;
}

// Import production modules AFTER global env helpers are defined
const { CanvasEngine, TOOLS } = await import('../../web/src/canvas/engine.js');
const { ConnectionManager } = await import('../../web/src/editor/connectionManager.js');
const { GenerationSettingsStore } = await import('../../web/src/editor/generationSettingsStore.js');
const { ManualFinishController } = await import('../../web/src/editor/manualFinishController.js');
const {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
} = await import('../../web/src/editor/streamPreviewController.js');
const { initEditorConnection } = await import('../../web/src/editor/index.js');
const { ApiClientError, ERROR_KINDS } = await import('../../web/src/api/client.js');

// =============================================================================
// 4. Shared Real CanvasEngine + StreamPreviewController Harness
// =============================================================================

function createRealDragHarness({
  width = 64,
  height = 64,
  mode = STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
  gpuLatencyBMs = 120,
  gpuLatencyCMs = 50,
  decodeLatencyMs = 5,
  streamSupported = true,
  customGenerate = null,
  clock = new VirtualClock(1000),
} = {}) {
  const env = installGlobalHeadlessEnv(width, height);
  const viewportElement = new FakeElement('div', env.doc);
  viewportElement._rect = { left: 0, top: 0, width, height };
  const displayCanvas = new SoftwareCanvas(width, height, env.doc);
  displayCanvas._rect = { left: 0, top: 0, width, height };
  viewportElement.appendChild(displayCanvas);
  env.doc.body.appendChild(viewportElement);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width,
    height,
    dprProvider: () => 1,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);
  engine.resetZoom100();
  engine.viewport.panX = 0;
  engine.viewport.panY = 0;
  engine.render();

  const serverCalls = { generate: [], cancelJob: [] };

  const capabilities = {
    api_version: '0.1.0',
    modes: {
      preview: {
        supported: true,
        defaults: { steps: 4, strength: 0.55, guidance_scale: 1.5, seed: 42 },
        limits: { strength: { min: 0.05, max: 1.0 } },
      },
      finish: {
        supported: true,
        defaults: { steps: 24, strength: 0.65, guidance_scale: 7.0, seed: 42 },
        limits: { strength: { min: 0.05, max: 1.0 } },
      },
      ...(streamSupported
        ? {
            stream_preview: {
              supported: true,
              supports_multi_material: false,
              supports_reference_image: false,
              supports_per_material_reference: false,
              supports_region_mask: false,
              supports_negative_prompt: true,
              accepts_stream_tags: true,
              similarity_skip_enabled: false,
            },
          }
        : {}),
    },
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    reference_image: { supported: true, per_material_supported: false },
    features: {
      cancellation: true,
      stream_diffusion: streamSupported,
    },
    ...(streamSupported
      ? {
          stream_preview: {
            supported: true,
            supports_reset: true,
            similarity_skip_enabled: false,
            supports_multi_material: false,
            supports_reference_image: false,
            supports_negative_prompt: true,
            accepts_stream_tags: true,
          },
        }
      : {}),
  };

  const apiClient = {
    async checkHealth() {
      return {
        status: 'ready',
        data: {
          server_kind: 'gpu',
          status: 'ready',
          gpu: { available: true, device_name: 'NVIDIA A100-SXM4-40GB' },
        },
      };
    },
    async getCapabilities() {
      return { data: capabilities };
    },
    async generate(serverUrl, payload, opts = {}) {
      const record = {
        serverUrl,
        payload: structuredClone(payload),
        atMs: clock.nowMs(),
        duringActiveStroke: engine.hasActiveStroke(payload.layer_id),
      };
      serverCalls.generate.push(record);
      if (customGenerate) {
        return customGenerate(serverUrl, payload, opts, clock, record);
      }
      const isStreamC =
        payload.stream_mode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION &&
        payload.phase === STREAM_PHASES.STROKE_STREAM;
      const gpuMs = isStreamC ? gpuLatencyCMs : gpuLatencyBMs;
      return new Promise((resolve, reject) => {
        const timerId = clock.setTimeout(() => {
          const isFinal = payload.phase === STREAM_PHASES.PEN_UP_FINAL || payload.request_id.includes('-final-');
          const rgba = isFinal
            ? [30, 220, 180, 255] // crisp final preview tint
            : isStreamC
              ? [60, 160, 255, 255] // live stream C tint
              : [255, 170, 50, 255]; // live stream B tint
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: payload.mode || 'preview',
            width,
            height,
            image_png_base64: makeSolidPngBase64(width, height, rgba),
            applied_settings: {
              stream_preview_applied: isStreamC,
              stream_phase: payload.phase || null,
              similarity_skip_enabled: false,
            },
            timings: {
              queue_ms: 1,
              preprocess_ms: 2,
              gpu_ms: gpuMs,
              encode_ms: 3,
              total_ms: gpuMs + 6,
            },
          });
        }, gpuMs);

        if (opts && opts.signal) {
          const onAbort = () => {
            clock.clearTimeout(timerId);
            reject(
              new ApiClientError({
                kind: ERROR_KINDS.CANCELLED,
                errorCode: 'CLIENT_ABORTED',
                message: 'Aborted by client.',
                requestId: payload.request_id,
                serverUrl,
              })
            );
          };
          if (opts.signal.aborted) onAbort();
          else opts.signal.addEventListener('abort', onAbort, { once: true });
        }
      });
    },
    async cancelJob(serverUrl, requestId) {
      serverCalls.cancelJob.push({ serverUrl, requestId, atMs: clock.nowMs() });
      return { cancelled: true, alreadyFinished: false, notFound: false, previousState: 'running' };
    },
  };

  const generationSettings = new GenerationSettingsStore();
  const connectionManager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    generationSettings,
    apiClient,
    storage: null,
    decodePngToCanvas: async (b64) => {
      const img = decodePngBase64(b64);
      const c = new SoftwareCanvas(img.width, img.height, env.doc);
      c._pixels.set(img._pixels);
      return c;
    },
  });

  const decodePng = (b64) =>
    new Promise((resolve) => {
      if (decodeLatencyMs <= 0) {
        resolve(decodePngBase64(b64));
        return;
      }
      clock.setTimeout(() => resolve(decodePngBase64(b64)), decodeLatencyMs);
    });

  const controller = new StreamPreviewController({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    generationSettings,
    mode,
    nowMs: () => clock.nowMs(),
    scheduleInterval: (fn, ms) => clock.setInterval(fn, ms),
    clearIntervalFn: (id) => clock.clearInterval(id),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng,
    autoStart: true,
  });

  // Spy directly on controller.notifyStrokeStart / Move / End (same hook pattern as Playwright probes)
  const spy = {
    startCalls: [],
    moveCalls: [],
    endCalls: [],
    cancelCalls: [],
  };
  const origStart = controller.notifyStrokeStart.bind(controller);
  const origMove = controller.notifyStrokeMove.bind(controller);
  const origEnd = controller.notifyStrokeEnd.bind(controller);
  const origCancel = controller.notifyStrokeCancel.bind(controller);

  controller.notifyStrokeStart = (arg) => {
    spy.startCalls.push(arg);
    return origStart(arg);
  };
  controller.notifyStrokeMove = (arg) => {
    spy.moveCalls.push(arg);
    return origMove(arg);
  };
  controller.notifyStrokeEnd = (arg) => {
    spy.endCalls.push(arg);
    return origEnd(arg);
  };
  controller.notifyStrokeCancel = (arg) => {
    spy.cancelCalls.push(arg);
    return origCancel(arg);
  };

  return {
    env,
    clock,
    engine,
    generationSettings,
    connectionManager,
    controller,
    serverCalls,
    spy,
    async connect() {
      const res = await connectionManager.connect();
      assert.equal(res.ok, true);
      return res;
    },
    cleanup() {
      controller.destroy();
      connectionManager.destroy();
      generationSettings.destroy();
      engine.destroy();
      env.restore();
    },
  };
}

// =============================================================================
// Test 1: Mode B (low_latency_sdxl) real pointer drag -> live mid-stroke + pen_up_final
// =============================================================================

test('1. Mode B (low_latency_sdxl): real pointer drag streams live pixels & semanticMask BEFORE pointerup, then pen_up_final', async () => {
  const h = createRealDragHarness({
    width: 64,
    height: 64,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    gpuLatencyBMs: 40,
    decodeLatencyMs: 5,
  });

  try {
    await h.connect();
    const { engine, controller, clock, serverCalls, spy } = h;
    const layer = engine.layerStore.getActiveLayer();
    engine.paletteStore.setGlobalPrompt('hand-painted wooden handle');
    engine.setBrushSize(8);

    const strokeMoveEvents = [];
    engine.on('stroke:move', (ev) => strokeMoveEvents.push(ev));

    assert.equal(layer.editRevision, 0);
    assert.equal(engine.history.canUndo(), false);

    // --- Stroke #1 on completely blank layer (editRevision === 0) ---
    dispatchPointer(engine, 'pointerdown', 8, 20, { pointerId: 1, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    assert.equal(spy.startCalls.length, 1);

    const MOVE_STEPS = 12;
    for (let i = 1; i <= MOVE_STEPS; i += 1) {
      dispatchPointer(engine, 'pointermove', 8 + i * 3, 20, {
        pointerId: 1,
        pointerType: 'mouse',
        pressure: 0.5,
        buttons: 1,
      });
      await clock.advanceBy(25);
    }

    // BEFORE pointerup:
    assert.equal(strokeMoveEvents.length, MOVE_STEPS, 'CanvasEngine must emit stroke:move on every active pointermove');
    assert.equal(spy.moveCalls.length, MOVE_STEPS, 'notifyStrokeMove must be called > 0 times during real drag');
    assert.equal(strokeMoveEvents[0].layerId, layer.id);
    assert.equal(strokeMoveEvents[0].revision, 0);
    assert.equal(strokeMoveEvents[0].pointerType, 'mouse');
    assert.equal(strokeMoveEvents[0].strokeActive, true);
    assert.ok(strokeMoveEvents[MOVE_STEPS - 1].pointCount > 2);

    const midStrokeCalls = serverCalls.generate.filter((c) => c.duringActiveStroke);
    assert.ok(midStrokeCalls.length >= 2, `Expected >= 2 live mid-stroke requests BEFORE pointerup, got ${midStrokeCalls.length}`);

    // Verify non-empty live pixels & live semanticMask inside the mid-stroke API payload
    const firstMid = midStrokeCalls[0];
    assert.equal(firstMid.payload.mode, 'preview');
    const decodedLiveImg = decodePngBase64(firstMid.payload.image_png_base64);
    assert.ok(
      countVisiblePixels(decodedLiveImg._pixels) > 20,
      'Mid-stroke image_png_base64 must contain live in-progress brush pixels before pointerup'
    );
    assert.ok(
      Array.isArray(firstMid.payload.materials) && firstMid.payload.materials.length === 1,
      'Mid-stroke payload must include active material mask before pointerup'
    );
    const decodedLiveMask = decodePngBase64(firstMid.payload.materials[0].mask_png_base64);
    assert.ok(
      countMaskWhitePixels(decodedLiveMask._pixels) > 20,
      'Mid-stroke material semanticMask PNG must contain live non-empty mask pixels'
    );

    // Later mid-stroke snapshot must have MORE painted pixels than the first snapshot
    const lastMid = midStrokeCalls[midStrokeCalls.length - 1];
    assert.ok(
      countVisiblePixels(decodePngBase64(lastMid.payload.image_png_base64)._pixels) >
        countVisiblePixels(decodedLiveImg._pixels),
      'Subsequent mid-stroke snapshots must capture growing live stroke pixels'
    );

    // Verify live mid-stroke export NEVER mutated committed layer data or undo history!
    assert.equal(layer.editRevision, 0, 'Live mid-stroke export must not bump editRevision early');
    assert.equal(countVisiblePixels(layer.drawingCanvas._pixels), 0, 'drawingCanvas stays unmutated until pointerup');
    assert.equal(layer.semanticMask.hasAnyAssigned(), false, 'layer.semanticMask stays unmutated until pointerup');
    assert.equal(engine.history.canUndo(), false, 'Undo history stays clean until pointerup');

    // Verify mid-stroke preview WAS applied BEFORE pointerup AND rendered onto displayCanvas!
    const snapMid = controller.getMetricsSnapshot();
    assert.ok(
      snapMid.counters.applied_during_stroke >= 2,
      `Expected applied_during_stroke >= 2 before pointerup, got ${snapMid.counters.applied_during_stroke}`
    );
    assert.ok(layer.previewCanvas, 'Mid-stroke previewCanvas must be populated BEFORE pointerup');
    assert.equal(layer.previewMeta.phase, STREAM_PHASES.STROKE_STREAM);
    assert.deepEqual(
      getPixel(layer.previewCanvas, 2, 2),
      [255, 170, 50, 255],
      'Mode B mid-stroke preview color must be applied to previewCanvas'
    );
    engine.render();
    assert.deepEqual(
      getPixel(engine.displayCanvas, 2, 2),
      [255, 170, 50, 255],
      'CanvasEngine.render() must display live stroke_stream preview while dragging'
    );

    // --- pointerup -> single commit + immediate pen_up_final ---
    const callsBeforeUp = serverCalls.generate.length;
    dispatchPointer(engine, 'pointerup', 48, 20, { pointerId: 1, pointerType: 'mouse', pressure: 0, buttons: 0 });
    assert.equal(spy.endCalls.length, 1);
    assert.equal(layer.editRevision, 1, 'pointerup commits exactly 1 revision');
    assert.equal(engine.history.getState().undoCount, 1, 'pointerup records exactly 1 undo entry');
    assert.ok(countVisiblePixels(layer.drawingCanvas._pixels) > 50);
    assert.equal(layer.semanticMask.hasAnyAssigned(), true);

    await clock.advanceBy(120);
    await controller.waitForIdle();

    const finalCalls = serverCalls.generate.slice(callsBeforeUp);
    assert.equal(finalCalls.length, 1, 'pointerup must dispatch exactly 1 pen_up_final without duplicate stroke_stream');
    assert.equal(finalCalls[0].payload.edit_revision, 1);
    assert.equal(layer.previewRevision, 1);
    assert.deepEqual(getPixel(layer.previewCanvas, 2, 2), [30, 220, 180, 255]);

    const snapAfter1 = controller.getMetricsSnapshot();
    assert.equal(snapAfter1.counters.applied_pen_up_final, 1);
    assert.equal(snapAfter1.summary.final_frame_missing_count, 0);

    // --- Stroke #2 (non-zero editRevision === 1) + Eraser Stroke #3 both stream mid-stroke! ---
    const appliedMidBeforeS2 = snapAfter1.counters.applied_during_stroke;
    dispatchPointer(engine, 'pointerdown', 10, 40, { pointerId: 2, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    for (let i = 1; i <= 6; i += 1) {
      dispatchPointer(engine, 'pointermove', 10 + i * 5, 40, { pointerId: 2, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
      await clock.advanceBy(30);
    }
    assert.ok(
      controller.getMetricsSnapshot().counters.applied_during_stroke > appliedMidBeforeS2,
      'Stroke #2 on editRevision=1 must ALSO apply mid-stroke previews before pointerup'
    );
    dispatchPointer(engine, 'pointerup', 42, 40, { pointerId: 2, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(120);
    await controller.waitForIdle();
    assert.equal(layer.editRevision, 2);
    assert.equal(layer.previewRevision, 2);

    // Stroke #3: Eraser drag removing pixels from Stroke #1 live mid-stroke
    const committedPixelsBeforeErase = countVisiblePixels(layer.drawingCanvas._pixels);
    const appliedMidBeforeErase = controller.getMetricsSnapshot().counters.applied_during_stroke;
    engine.setTool(TOOLS.ERASER);
    engine.setBrushSize(12);
    dispatchPointer(engine, 'pointerdown', 12, 20, { pointerId: 3, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    for (let i = 1; i <= 6; i += 1) {
      dispatchPointer(engine, 'pointermove', 12 + i * 5, 20, { pointerId: 3, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
      await clock.advanceBy(30);
    }
    const liveEraseCall = serverCalls.generate.filter((c) => c.duringActiveStroke).at(-1);
    const liveErasePixels = countVisiblePixels(decodePngBase64(liveEraseCall.payload.image_png_base64)._pixels);
    assert.ok(
      liveErasePixels < committedPixelsBeforeErase,
      `Mid-stroke eraser export must reflect erased pixels live (${liveErasePixels} < ${committedPixelsBeforeErase})`
    );
    assert.ok(
      controller.getMetricsSnapshot().counters.applied_during_stroke > appliedMidBeforeErase,
      'Eraser drag must apply mid-stroke previews before pointerup'
    );
    dispatchPointer(engine, 'pointerup', 44, 20, { pointerId: 3, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(120);
    await controller.waitForIdle();
    assert.equal(layer.editRevision, 3);
    assert.equal(layer.previewRevision, 3);
    assert.equal(controller.getMetricsSnapshot().summary.final_frame_missing_count, 0);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// Test 2: Mode C (stream_diffusion) real pointer drag + live multi-material C -> B fallback
// =============================================================================

test('2. Mode C (stream_diffusion): real drag dispatches tagged stroke_stream before pointerup, pen_up_final on up, and falls back live on 2nd material', async () => {
  const h = createRealDragHarness({
    width: 64,
    height: 64,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    gpuLatencyBMs: 90,
    gpuLatencyCMs: 35,
    decodeLatencyMs: 5,
    streamSupported: true,
  });

  try {
    await h.connect();
    const { engine, controller, clock, serverCalls, spy } = h;
    const layer = engine.layerStore.getActiveLayer();
    engine.paletteStore.setGlobalPrompt('stylized emerald potion bottle');
    engine.setBrushSize(8);

    // Drag with Material 1 (single material -> Condition C active!)
    dispatchPointer(engine, 'pointerdown', 10, 14, { pointerId: 10, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    for (let i = 1; i <= 14; i += 1) {
      dispatchPointer(engine, 'pointermove', 10 + i * 3, 14 + (i % 3), {
        pointerId: 10,
        pointerType: 'mouse',
        pressure: 0.5,
        buttons: 1,
      });
      await clock.advanceBy(20);
    }

    assert.equal(spy.moveCalls.length, 14);
    const midCallsC = serverCalls.generate.filter((c) => c.duringActiveStroke);
    assert.ok(midCallsC.length >= 3, `Expected >= 3 mid-stroke Condition C dispatches, got ${midCallsC.length}`);

    let prevWireRev = 0;
    for (const c of midCallsC) {
      assert.equal(c.payload.mode, 'preview');
      assert.equal(c.payload.phase, STREAM_PHASES.STROKE_STREAM);
      assert.equal(c.payload.stream_mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
      assert.ok(
        c.payload.edit_revision > prevWireRev,
        `Wire edit_revision must increase monotonically across live moves (${c.payload.edit_revision} > ${prevWireRev})`
      );
      prevWireRev = c.payload.edit_revision;
      assert.ok(countVisiblePixels(decodePngBase64(c.payload.image_png_base64)._pixels) > 0);
      assert.equal(c.payload.materials.length, 1);
      assert.ok(countMaskWhitePixels(decodePngBase64(c.payload.materials[0].mask_png_base64)._pixels) > 0);
    }

    const snapBeforeUp = controller.getMetricsSnapshot();
    assert.ok(snapBeforeUp.counters.applied_during_stroke >= 3);
    assert.equal(snapBeforeUp.counters.fallback_to_b, 0);
    assert.deepEqual(getPixel(layer.previewCanvas, 2, 2), [60, 160, 255, 255]);

    // Release pointer -> pen_up_final with exact committed layer.editRevision === 1
    const countBeforeUp = serverCalls.generate.length;
    dispatchPointer(engine, 'pointerup', 52, 16, { pointerId: 10, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(150);
    await controller.waitForIdle();

    const upCalls = serverCalls.generate.slice(countBeforeUp);
    assert.equal(upCalls.length, 1);
    assert.equal(upCalls[0].payload.mode, 'preview');
    assert.equal(upCalls[0].payload.phase, STREAM_PHASES.PEN_UP_FINAL);
    assert.equal(upCalls[0].payload.stream_mode, undefined);
    assert.equal(upCalls[0].payload.edit_revision, 1);
    assert.equal(layer.previewRevision, 1);
    assert.deepEqual(getPixel(layer.previewCanvas, 2, 2), [30, 220, 180, 255]);

    // Now select Material 2 and drag -> live semanticMask has 2 materials -> automatic C -> B fallback mid-stroke!
    const mats = engine.paletteStore.getMaterials();
    assert.ok(mats.length >= 2);
    engine.selectMaterial(mats[1].id);
    const callsBeforeMulti = serverCalls.generate.length;

    dispatchPointer(engine, 'pointerdown', 10, 44, { pointerId: 11, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    for (let i = 1; i <= 5; i += 1) {
      dispatchPointer(engine, 'pointermove', 10 + i * 5, 44, { pointerId: 11, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
      await clock.advanceBy(30);
    }

    const multiMidCalls = serverCalls.generate.slice(callsBeforeMulti).filter((c) => c.duringActiveStroke);
    assert.ok(multiMidCalls.length >= 1, 'Multi-material drag must still dispatch mid-stroke via Condition B fallback');
    assert.equal(multiMidCalls[0].payload.stream_mode, undefined, '2-material live drag must fall back to Mode B');
    assert.equal(multiMidCalls[0].payload.materials.length, 2, 'Live multi-material export must carry both material masks');
    assert.ok(controller.getMetricsSnapshot().counters.fallback_to_b >= 1);

    dispatchPointer(engine, 'pointerup', 38, 44, { pointerId: 11, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(150);
    await controller.waitForIdle();
    assert.equal(layer.editRevision, 2);
    assert.equal(layer.previewRevision, 2);
    assert.equal(controller.getMetricsSnapshot().summary.final_frame_missing_count, 0);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// Test 3: Late & out-of-order mid-stroke responses NEVER roll back pen_up_final
// =============================================================================

test('3. Late mid-stroke response arriving after pointerup NEVER rolls back pen_up_final; off-canvas drag cancels cleanly', async () => {
  let resolveHungMidStroke = null;
  const h = createRealDragHarness({
    width: 64,
    height: 64,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    decodeLatencyMs: 0,
    customGenerate: (_url, payload, _opts, clk) =>
      new Promise((resolve) => {
        if (payload.phase === STREAM_PHASES.STROKE_STREAM && !resolveHungMidStroke) {
          // Deliberately ignore abort signal so mid-stroke response arrives LATE after pen_up_final!
          resolveHungMidStroke = () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: 'preview',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [255, 0, 0, 255]), // unmistakable STALE red
              timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 900, encode_ms: 1, total_ms: 903 },
            });
          return;
        }
        clk.setTimeout(() => {
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [15, 240, 200, 255]), // crisp cyan pen_up_final
            timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 30, encode_ms: 1, total_ms: 33 },
          });
        }, 30);
      }),
  });

  // Also test with cancelInFlightOnPenUp disabled so freshness gate alone proves zero rollback!
  h.controller._cancelInFlightOnPenUp = false;

  try {
    await h.connect();
    const { engine, controller, clock, spy } = h;
    const layer = engine.layerStore.getActiveLayer();

    dispatchPointer(engine, 'pointerdown', 10, 10, { pointerId: 20, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 25, 10, { pointerId: 20, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    await clock.advanceBy(20);
    assert.ok(resolveHungMidStroke, 'Mid-stroke request must be in-flight before pointerup');

    // Finish drag -> pen_up_final resolves & applies cyan frame
    dispatchPointer(engine, 'pointerup', 40, 10, { pointerId: 20, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(60);
    assert.equal(layer.editRevision, 1);
    assert.equal(layer.previewRevision, 1);
    assert.deepEqual(getPixel(layer.previewCanvas, 4, 4), [15, 240, 200, 255]);

    // Now the stale mid-stroke RED response arrives LATE!
    resolveHungMidStroke();
    await clock.advanceBy(50);
    await controller.waitForIdle();

    // Cyan pen_up_final MUST remain untouched!
    assert.equal(layer.previewRevision, 1);
    assert.deepEqual(
      getPixel(layer.previewCanvas, 4, 4),
      [15, 240, 200, 255],
      'Late mid-stroke response must NEVER roll back pen_up_final'
    );
    const snap = controller.getMetricsSnapshot();
    assert.ok(snap.counters.stale_rejected_frames >= 1);
    assert.equal(snap.summary.final_frame_missing_count, 0);

    // Off-canvas drag (produces null rect) -> emits stroke:cancel cleanly without corrupting state
    const cancelEvents = [];
    engine.on('stroke:cancel', (ev) => cancelEvents.push(ev));
    dispatchPointer(engine, 'pointerdown', -50, -50, { pointerId: 21, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointerup', -45, -50, { pointerId: 21, pointerType: 'mouse', pressure: 0, buttons: 0 });
    assert.equal(cancelEvents.length, 1);
    assert.equal(spy.cancelCalls.length, 1);
    assert.equal(layer.editRevision, 1);
  } finally {
    h.cleanup();
  }
});

test('3b. Out-of-order mid-stroke frame (older move arriving after newer move during same drag) is strictly rejected', async () => {
  let resolveSlowMove1 = null;
  let callIndex = 0;
  const h = createRealDragHarness({
    width: 64,
    height: 64,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    decodeLatencyMs: 0,
    customGenerate: (_url, payload, _opts, clk) => {
      callIndex += 1;
      const idx = callIndex;
      return new Promise((resolve) => {
        if (idx === 1) {
          resolveSlowMove1 = () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: 'preview',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [220, 30, 30, 255]), // OLDER move 1 red
              timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 500, encode_ms: 1, total_ms: 503 },
            });
          return;
        }
        clk.setTimeout(() => {
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [40, 140, 250, 255]), // NEWER move 2 blue
            timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 20, encode_ms: 1, total_ms: 23 },
          });
        }, 20);
      });
    },
  });
  // Allow concurrent dispatch to simulate out-of-order mid-stroke network delivery
  h.controller._serializeSingleGpu = false;

  try {
    await h.connect();
    const { engine, controller, clock } = h;
    const layer = engine.layerStore.getActiveLayer();

    dispatchPointer(engine, 'pointerdown', 10, 12, { pointerId: 25, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 20, 12, { pointerId: 25, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    assert.ok(resolveSlowMove1, 'Move 1 must be in-flight');

    // Clear inFlight slot manually only to simulate racing second mid-stroke request on dual-channel transport
    const tracker = controller._layerTrackers.get(layer.id);
    tracker.inFlight = null;
    dispatchPointer(engine, 'pointermove', 34, 12, { pointerId: 25, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    await clock.advanceBy(40);
    assert.deepEqual(getPixel(layer.previewCanvas, 3, 3), [40, 140, 250, 255], 'Newer move 2 preview applied');

    // Now older Move 1 resolves late while still dragging -> MUST be rejected!
    resolveSlowMove1();
    await clock.advanceBy(30);
    assert.deepEqual(
      getPixel(layer.previewCanvas, 3, 3),
      [40, 140, 250, 255],
      'Older out-of-order mid-stroke response must NEVER overwrite newer mid-stroke preview'
    );
    const snap = controller.getMetricsSnapshot();
    assert.ok(snap.counters.stale_rejected_frames >= 1);

    dispatchPointer(engine, 'pointerup', 42, 12, { pointerId: 25, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(60);
    await controller.waitForIdle();
    assert.equal(layer.previewRevision, layer.editRevision);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// Test 4: Apple Pencil variable pressure width & mouse fixed width 100% preserved
// =============================================================================

test('4. Apple Pencil (pointerType=pen) variable pressure width & mouse (pointerType=mouse) fixed width stay 100% identical during live streaming', async () => {
  const h = createRealDragHarness({
    width: 128,
    height: 96,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    gpuLatencyBMs: 40,
    gpuLatencyCMs: 25,
    decodeLatencyMs: 2,
  });

  try {
    await h.connect();
    const { engine, controller, clock, spy } = h;
    const layer = engine.layerStore.getActiveLayer();

    const movePointerTypes = [];
    engine.on('stroke:move', (ev) => movePointerTypes.push(ev.pointerType));

    // (a) Apple Pencil drag with pressureAffectsSize = true: ramping pressure 0.08 -> 0.45 -> 0.95
    engine.setPressureAffectsSize(true);
    engine.setBrushSize(24);

    dispatchPointer(engine, 'pointerdown', 12, 24, {
      pointerId: 30,
      pointerType: 'pen',
      pressure: 0.08,
      buttons: 1,
    });
    const penPoints = [
      { x: 24, p: 0.08 },
      { x: 36, p: 0.08 },
      { x: 56, p: 0.45 },
      { x: 72, p: 0.45 },
      { x: 92, p: 0.95 },
      { x: 108, p: 0.95 },
    ];
    for (const pt of penPoints) {
      dispatchPointer(engine, 'pointermove', pt.x, 24, {
        pointerId: 30,
        pointerType: 'pen',
        pressure: pt.p,
        buttons: 1,
      });
      await clock.advanceBy(20);
    }
    assert.ok(
      controller.getMetricsSnapshot().counters.applied_during_stroke >= 1,
      'Apple Pencil drag must stream mid-stroke previews before pointerup'
    );
    dispatchPointer(engine, 'pointerup', 110, 24, {
      pointerId: 30,
      pointerType: 'pen',
      pressure: 0,
      buttons: 0,
    });
    await clock.advanceBy(100);
    await controller.waitForIdle();

    assert.equal(movePointerTypes.every((t) => t === 'pen'), true);
    const lightThick = measureColumnThickness(layer.drawingCanvas, 28);
    const midThick = measureColumnThickness(layer.drawingCanvas, 64);
    const heavyThick = measureColumnThickness(layer.drawingCanvas, 100);
    assert.ok(
      lightThick > 0 && lightThick < midThick && midThick < heavyThick,
      `Apple Pencil variable pressure width must stay strictly monotonic (light=${lightThick}, mid=${midThick}, heavy=${heavyThick})`
    );
    assert.ok(heavyThick >= 20, `Heavy pen pressure width should approach 24px (got ${heavyThick})`);
    assert.ok(lightThick <= 10, `Light pen pressure width should be narrow (got ${lightThick})`);

    // (b) Mouse drag at brushSize=16 with pressureAffectsSize=true & varying pressure -> FIXED 16px width!
    engine.setBrushSize(16);
    const moveCountBeforeMouse = spy.moveCalls.length;
    const mouseStartIndex = movePointerTypes.length;
    dispatchPointer(engine, 'pointerdown', 16, 70, {
      pointerId: 31,
      pointerType: 'mouse',
      pressure: 0.0,
      buttons: 1,
    });
    const mousePoints = [
      { x: 32, p: 0.0 },
      { x: 52, p: 0.1 },
      { x: 72, p: 0.5 },
      { x: 92, p: 1.0 },
      { x: 108, p: 0.2 },
    ];
    for (const pt of mousePoints) {
      dispatchPointer(engine, 'pointermove', pt.x, 70, {
        pointerId: 31,
        pointerType: 'mouse',
        pressure: pt.p,
        buttons: 1,
      });
      await clock.advanceBy(20);
    }
    dispatchPointer(engine, 'pointerup', 110, 70, {
      pointerId: 31,
      pointerType: 'mouse',
      pressure: 0,
      buttons: 0,
    });
    await clock.advanceBy(100);
    await controller.waitForIdle();

    assert.ok(spy.moveCalls.length > moveCountBeforeMouse);
    assert.equal(movePointerTypes.slice(mouseStartIndex).every((t) => t === 'mouse'), true);

    // Measure vertical band around y=70 (isolating mouse row y=56..86)
    const measureBandThickness = (x, y0, y1) => {
      let minY = y1;
      let maxY = -1;
      const buf = layer.drawingCanvas._pixels;
      for (let y = y0; y <= y1; y += 1) {
        if (buf[(y * layer.drawingCanvas.width + x) * 4 + 3] > 0) {
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
      return maxY >= minY ? maxY - minY + 1 : 0;
    };
    const m1 = measureBandThickness(32, 55, 85);
    const m2 = measureBandThickness(72, 55, 85);
    const m3 = measureBandThickness(96, 55, 85);
    assert.equal(m1, m2, `Mouse stroke width must remain fixed across pressure changes (${m1} vs ${m2})`);
    assert.equal(m2, m3, `Mouse stroke width must remain fixed across pressure changes (${m2} vs ${m3})`);
    assert.ok(Math.abs(m1 - 16) <= 1, `Mouse stroke width must match baseSize=16px (got ${m1})`);
  } finally {
    h.cleanup();
  }
});

// =============================================================================
// Test 5: Isolation during active live drags (Project Switch, Layer Switch, Stop, Disconnect, Manual Finish)
// =============================================================================

test('5. Project switch (#93), layer switch, Stop, Disconnect, and Manual Finish stay 100% isolated during active drags', async () => {
  const hungResolvers = [];
  const h = createRealDragHarness({
    width: 64,
    height: 64,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    decodeLatencyMs: 0,
    customGenerate: (_url, payload, opts, clk) =>
      new Promise((resolve, reject) => {
        if (payload.mode === 'finish') {
          clk.setTimeout(() => {
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: 'finish',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [240, 210, 40, 255]),
              timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 40, encode_ms: 1, total_ms: 43 },
            });
          }, 40);
          return;
        }
        const entry = {
          resolve: () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: 'preview',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [255, 0, 128, 255]),
              timings: { queue_ms: 1, preprocess_ms: 1, gpu_ms: 200, encode_ms: 1, total_ms: 203 },
            }),
        };
        hungResolvers.push(entry);
        if (opts && opts.signal) {
          opts.signal.addEventListener(
            'abort',
            () => {
              reject(
                new ApiClientError({
                  kind: ERROR_KINDS.CANCELLED,
                  errorCode: 'CLIENT_ABORTED',
                  message: 'Aborted',
                  requestId: payload.request_id,
                })
              );
            },
            { once: true }
          );
        }
      }),
  });

  const manualFinish = new ManualFinishController({
    engine: h.engine,
    layerStore: h.engine.layerStore,
    paletteStore: h.engine.paletteStore,
    connectionManager: h.connectionManager,
    generationSettings: h.generationSettings,
    decodePng: async (b64) => decodePngBase64(b64),
    createCanvas: (w, he) => new SoftwareCanvas(w, he, h.env.doc),
  });

  // Wire manualFinish into controller
  h.controller._manualFinish = manualFinish;
  const unsubMf = manualFinish.subscribe((state) => {
    if (state.isGenerating && !h.controller._manualFinishActive) {
      h.controller.notifyManualFinishStart(state.activeRequest ? state.activeRequest.layerId : null);
    } else if (!state.isGenerating && h.controller._manualFinishActive) {
      h.controller.notifyManualFinishEnd();
    }
  });

  try {
    await h.connect();
    const { engine, controller, connectionManager, clock, serverCalls } = h;
    const l1 = engine.layerStore.getActiveLayer();
    const l2 = engine.layerStore.getLayers()[1];
    engine.setLayerAutoPreview(l2.id, true);
    engine.setActiveLayer(l1.id);

    // (a) Layer switch mid-drag -> cancels l1 live stream, 0 leaks to l2
    dispatchPointer(engine, 'pointerdown', 10, 10, { pointerId: 40, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 24, 10, { pointerId: 40, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    assert.equal(serverCalls.generate.length, 1);

    engine.setActiveLayer(l2.id);
    while (hungResolvers.length > 0) hungResolvers.shift().resolve();
    await clock.advanceBy(50);
    assert.equal(l2.previewCanvas, null, 'Layer 1 live preview must never leak onto Layer 2');

    // (b) Project switch mid-drag -> 0 leaks onto Project B (identical layer_01)
    engine.setActiveLayer(l1.id);
    dispatchPointer(engine, 'pointerdown', 10, 20, { pointerId: 41, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 26, 20, { pointerId: 41, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    controller.notifyProjectSwitch({ projectId: 'proj-b', projectSwitchEpoch: 2 });
    while (hungResolvers.length > 0) hungResolvers.shift().resolve();
    await clock.advanceBy(50);
    assert.equal(l1.previewCanvas, null, 'Project A live preview must never leak after project switch');

    // (c) Explicit stopGeneration mid-drag -> no resurrection
    dispatchPointer(engine, 'pointerdown', 10, 30, { pointerId: 42, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 28, 30, { pointerId: 42, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    await connectionManager.stopGeneration();
    const callsAfterStop = serverCalls.generate.length;
    while (hungResolvers.length > 0) hungResolvers.shift().resolve();
    await clock.advanceBy(200);
    assert.equal(serverCalls.generate.length, callsAfterStop);
    assert.equal(l1.previewCanvas, null);

    // (d) Manual finish suppresses mid-stroke drag dispatches while generating
    dispatchPointer(engine, 'pointerup', 28, 30, { pointerId: 42, pointerType: 'mouse', pressure: 0, buttons: 0 });
    const finPromise = manualFinish.generateFinish({ layerId: l1.id });
    const callsDuringFinish = serverCalls.generate.length;
    dispatchPointer(engine, 'pointerdown', 10, 40, { pointerId: 43, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 30, 40, { pointerId: 43, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    assert.equal(
      serverCalls.generate.length,
      callsDuringFinish,
      'Live mid-stroke streaming must stay suppressed while Manual Finish is generating'
    );
    await clock.advanceBy(100);
    const finRes = await finPromise;
    assert.equal(finRes.status, 'ready');
    dispatchPointer(engine, 'pointerup', 30, 40, { pointerId: 43, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await manualFinish.cancelCandidate();

    // (e) Disconnect mid-drag -> zero requests while disconnected
    connectionManager.disconnect();
    const callsAfterDisconnect = serverCalls.generate.length;
    dispatchPointer(engine, 'pointerdown', 10, 50, { pointerId: 44, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 32, 50, { pointerId: 44, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointerup', 32, 50, { pointerId: 44, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await clock.advanceBy(200);
    assert.equal(serverCalls.generate.length, callsAfterDisconnect);

    assert.equal(controller.getMetricsSnapshot().summary.cross_layer_or_project_leak_count, 0);
  } finally {
    unsubMf();
    manualFinish.destroy();
    h.cleanup();
  }
});

// =============================================================================
// Test 6: Live HTTP E2E with real CanvasEngine + initEditorConnection + real gpu_server --enable-stream-preview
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

async function waitForServerReady(baseUrl, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.status === 200) {
        const body = await res.json();
        if (body.status === 'ready' || body.status === 'busy') return body;
      }
    } catch {
      // still booting
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  throw new Error(`Timed out waiting for gpu_server stub at ${baseUrl}`);
}

test('6. Live HTTP E2E: real CanvasEngine + initEditorConnection drag against real gpu_server --backend stub --enable-stream-preview', async () => {
  let proc = null;
  let editor = null;
  let engine = null;
  const env = installGlobalHeadlessEnv(64, 64);

  try {
    const port = await getFreePort();
    const baseUrl = `http://127.0.0.1:${port}`;
    proc = spawn(
      'python3',
      [
        '-B',
        '-m',
        'server.gpu_server',
        '--host',
        '127.0.0.1',
        '--port',
        String(port),
        '--backend',
        'stub',
        '--enable-stream-preview',
        '--quiet',
      ],
      { cwd: REPO_ROOT, stdio: ['ignore', 'pipe', 'pipe'] }
    );

    const httpLog = [];
    const wrappedFetch = async (url, init) => {
      const res = await fetch(url, init);
      if (String(url).endsWith('/generate')) {
        const reqBody = JSON.parse(init.body);
        const resBody = JSON.parse(await res.clone().text());
        httpLog.push({
          status: res.status,
          req: reqBody,
          res: resBody,
          duringActiveStroke: engine.hasActiveStroke(reqBody.layer_id),
        });
      }
      return res;
    };

    // Minimal DOM slots needed by initEditorConnection
    const viewportElement = new FakeElement('div', env.doc);
    viewportElement._rect = { left: 0, top: 0, width: 64, height: 64 };
    const displayCanvas = new SoftwareCanvas(64, 64, env.doc);
    displayCanvas._rect = { left: 0, top: 0, width: 64, height: 64 };
    viewportElement.appendChild(displayCanvas);
    env.doc.body.appendChild(viewportElement);

    const toolRailSlot = new FakeElement('div', env.doc);
    const topbarSlot = new FakeElement('div', env.doc);
    const generationSlot = new FakeElement('div', env.doc);
    const referenceSlot = new FakeElement('div', env.doc);
    env.doc.body.append(toolRailSlot, topbarSlot, generationSlot, referenceSlot);

    engine = new CanvasEngine({
      displayCanvas,
      viewportElement,
      width: 64,
      height: 64,
      dprProvider: () => 1,
    });
    engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);
    engine.resetZoom100();
    engine.viewport.panX = 0;
    engine.viewport.panY = 0;

    const app = {
      engine,
      layerStore: engine.layerStore,
      paletteStore: engine.paletteStore,
      history: engine.history,
      slots: {
        toolRail: toolRailSlot,
        topbar: topbarSlot,
        generation: generationSlot,
        reference: referenceSlot,
      },
      registerPanel(slotName, el) {
        const target = this.slots[slotName];
        if (!target) return () => {};
        target.appendChild(el);
        return () => {
          if (el.parentNode === target) target.removeChild(el);
        };
      },
    };

    editor = initEditorConnection(app, {
      root: env.doc,
      fetchImpl: wrappedFetch,
      storage: null,
      autoStartAutoPreview: false,
      decodePng: async (b64) => decodePngBase64(b64),
      decodePngToCanvas: async (b64) => {
        const img = decodePngBase64(b64);
        const c = new SoftwareCanvas(img.width, img.height, env.doc);
        c._pixels.set(img._pixels);
        return c;
      },
    });

    await waitForServerReady(baseUrl);
    const { manager, generationSettings, streamPreview } = editor;

    // Spy on notifyStrokeMove on the real initEditorConnection-wired controller
    let notifyMoveCount = 0;
    const origMove = streamPreview.notifyStrokeMove.bind(streamPreview);
    streamPreview.notifyStrokeMove = (arg) => {
      notifyMoveCount += 1;
      return origMove(arg);
    };

    manager.registerServer({ name: 'Live Stream Stub', url: baseUrl, kindHint: 'gpu', select: true });
    const conn = await manager.connect();
    assert.equal(conn.ok, true);
    assert.equal(generationSettings.supportsStreamDiffusion(), true);

    engine.paletteStore.setGlobalPrompt('hand-painted carved oak shield');
    engine.setBrushSize(10);

    // (a) Mode A (poll_5s): real drag sends 0 mid-stroke HTTP requests!
    assert.equal(generationSettings.getPreviewMode(), 'poll_5s');
    assert.equal(streamPreview.isRunning(), false);
    dispatchPointer(engine, 'pointerdown', 6, 8, { pointerId: 50, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointermove', 16, 8, { pointerId: 50, pointerType: 'mouse', pressure: 0.5, buttons: 1 });
    dispatchPointer(engine, 'pointerup', 20, 8, { pointerId: 50, pointerType: 'mouse', pressure: 0, buttons: 0 });
    assert.equal(httpLog.length, 0, 'Mode A (poll_5s) must send 0 mid-stroke or immediate requests on drag');
    assert.equal(notifyMoveCount, 0, 'Stopped Mode A StreamPreviewController ignores stroke:move');

    // (b) Switch to Mode C (stream_diffusion) via GenerationSettingsStore -> real pointer drag over live HTTP!
    generationSettings.setPreviewMode('stream_diffusion');
    assert.equal(streamPreview.isRunning(), true);

    const layer = engine.layerStore.getActiveLayer();
    dispatchPointer(engine, 'pointerdown', 8, 32, { pointerId: 51, pointerType: 'mouse', pressure: 0.5, buttons: 1 });

    for (let step = 1; step <= 8; step += 1) {
      dispatchPointer(engine, 'pointermove', 8 + step * 5, 32, {
        pointerId: 51,
        pointerType: 'mouse',
        pressure: 0.5,
        buttons: 1,
      });
      // Give real localhost stub HTTP round-trip a brief slice so mid-stroke frames complete BEFORE pointerup
      await new Promise((r) => setTimeout(r, 40));
    }

    assert.equal(notifyMoveCount, 8, 'Real initEditorConnection drag must invoke notifyStrokeMove on every move');

    const midHttpCalls = httpLog.filter((c) => c.duringActiveStroke);
    assert.ok(
      midHttpCalls.length >= 2,
      `Expected >= 2 real HTTP mid-stroke frames BEFORE pointerup, got ${midHttpCalls.length}`
    );
    for (const c of midHttpCalls) {
      assert.equal(c.status, 200);
      assert.equal(c.req.mode, 'preview');
      assert.equal(c.req.phase, STREAM_PHASES.STROKE_STREAM);
      assert.equal(c.req.stream_mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
      assert.equal(c.res.applied_settings.stream_preview_applied, true);
      assert.equal(c.res.applied_settings.stream_skipped, false, 'Monotonic wire edit_revision avoids server duplicate_edit_revision skip');
      assert.ok(countVisiblePixels(decodePngBase64(c.req.image_png_base64)._pixels) > 0);
      assert.ok(Array.isArray(c.req.materials) && c.req.materials.length === 1);
      assert.ok(countMaskWhitePixels(decodePngBase64(c.req.materials[0].mask_png_base64)._pixels) > 0);
    }

    // Wait for at least one mid-stroke frame to finish decoding & applying BEFORE pointerup
    const midDeadline = Date.now() + 3000;
    while (streamPreview.getMetricsSnapshot().counters.applied_during_stroke < 1 && Date.now() < midDeadline) {
      await new Promise((r) => setTimeout(r, 15));
    }
    assert.ok(
      streamPreview.getMetricsSnapshot().counters.applied_during_stroke >= 1,
      'Real live HTTP mid-stroke preview must apply BEFORE pointerup'
    );

    // Release pointer -> crisp pen_up_final
    const lenBeforeUp = httpLog.length;
    dispatchPointer(engine, 'pointerup', 52, 32, { pointerId: 51, pointerType: 'mouse', pressure: 0, buttons: 0 });
    await streamPreview.waitForIdle();

    const upHttp = httpLog.slice(lenBeforeUp);
    assert.ok(upHttp.length >= 1);
    const finalReq = upHttp[upHttp.length - 1];
    assert.equal(finalReq.status, 200);
    assert.equal(finalReq.req.phase, STREAM_PHASES.PEN_UP_FINAL);
    assert.equal(finalReq.req.edit_revision, layer.editRevision);
    assert.equal(finalReq.res.applied_settings.stream_preview_applied, false);
    assert.equal(finalReq.res.applied_settings.stream_phase, 'pen_up_final');
    assert.equal(layer.previewRevision, layer.editRevision);

    const finalSnap = streamPreview.getMetricsSnapshot();
    assert.ok(finalSnap.counters.applied_during_stroke >= 1);
    assert.ok(finalSnap.counters.applied_pen_up_final >= 1);
    assert.equal(finalSnap.summary.final_frame_missing_count, 0);
    assert.equal(finalSnap.summary.cross_layer_or_project_leak_count, 0);
  } finally {
    if (editor) editor.destroy();
    if (engine) engine.destroy();
    env.restore();
    if (proc && proc.exitCode === null && proc.signalCode === null) {
      proc.kill('SIGTERM');
      await new Promise((resolve) => proc.once('exit', resolve));
    }
  }
});

// =============================================================================
// Test 7: Zero Japanese Strings Audit on Owned Files
// =============================================================================

test('7. Owned runtime & test files contain 0 Japanese strings', () => {
  const jpPattern = /[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]/g;
  const ownedFiles = [
    'web/src/canvas/engine.js',
    'web/src/editor/streamPreviewController.js',
    'web/src/editor/index.js',
    'tests/web/test_stream_preview_drag_108.mjs',
  ];
  for (const rel of ownedFiles) {
    const src = fs.readFileSync(path.join(REPO_ROOT, rel), 'utf8');
    const matches = src.match(jpPattern);
    assert.equal(
      matches,
      null,
      `Expected 0 Japanese characters in ${rel}, found: ${JSON.stringify(matches)}`
    );
  }
});
