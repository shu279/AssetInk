/**
 * Live-Stub End-to-End Verification Suite for Issue #199:
 * Liquify Warp -> exportLayerApiInput -> Auto-Preview & Manual Finish Regeneration ->
 * Stale Pre-Warp Preview Rejection -> Cancel -> Confirm & Apply -> Second Warp & Regenerate.
 *
 * Exercises the exact browser pipeline against a real ephemeral Python stub server
 * (`python3 -B -m server.gpu_server --backend stub --host 127.0.0.1 --port 0`):
 *   LiquifyBrushSession (unified committed + drawing RGBA & semanticMask)
 *     -> LayerStore (commit warped pixels + semanticMask + editRevision, exportLayerApiInput)
 *     -> AutoPreviewScheduler (stale pre-warp rejection + post-warp auto-preview)
 *     -> ManualFinishController (live finish generation, cancel, confirm & apply)
 *     -> ConnectionManager -> HTTP POST /generate -> live server.gpu_server (--backend stub)
 *
 * Run with:
 *   node --test tests/web/test_issue199_liquify_regen_e2e.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Minimal 8-bit Straight-Alpha PNG Encoder & Decoder
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC32_TABLE = (() => {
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

function crc32(bytes, start = 0, len = bytes.length - start) {
  let c = 0xffffffff;
  const end = start + len;
  for (let i = start; i < end; i += 1) {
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
  return (((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0);
}

function makePngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  writeU32BE(out, 0, data.length);
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  writeU32BE(out, 8 + data.length, crc32(out, 4, 4 + data.length));
  return out;
}

function encodeRgbaPng(rgba, width, height) {
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rOut = y * (stride + 1);
    raw[rOut] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rOut + 1);
  }
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const cIend = makePngChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(PNG_SIG.length + cIhdr.length + cIdat.length + cIend.length);
  let pos = 0;
  for (const part of [PNG_SIG, cIhdr, cIdat, cIend]) {
    out.set(part, pos);
    pos += part.length;
  }
  return out;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

function decodePngBase64ToRgba(b64) {
  const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
  for (let i = 0; i < 8; i += 1) {
    assert.equal(bytes[i], PNG_SIG[i], 'Valid PNG signature');
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let colorType = 6;
  const idats = [];
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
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
  const total = idats.reduce((a, b) => a + b.length, 0);
  const buf = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    buf.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(buf);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
  const stride = width * bpp;
  const raw = new Uint8Array(stride * height);
  for (let y = 0; y < height; y += 1) {
    const ftype = inflated[y * (stride + 1)];
    const sOff = y * (stride + 1) + 1;
    const dOff = y * stride;
    const pOff = (y - 1) * stride;
    for (let x = 0; x < stride; x += 1) {
      const v = inflated[sOff + x];
      const left = x >= bpp ? raw[dOff + x - bpp] : 0;
      const up = y > 0 ? raw[pOff + x] : 0;
      const ul = y > 0 && x >= bpp ? raw[pOff + x - bpp] : 0;
      if (ftype === 0) raw[dOff + x] = v;
      else if (ftype === 1) raw[dOff + x] = (v + left) & 0xff;
      else if (ftype === 2) raw[dOff + x] = (v + up) & 0xff;
      else if (ftype === 3) raw[dOff + x] = (v + ((left + up) >>> 1)) & 0xff;
      else raw[dOff + x] = (v + paeth(left, up, ul)) & 0xff;
    }
  }
  const rgba = new Uint8ClampedArray(width * height * 4);
  if (colorType === 6) {
    rgba.set(raw);
  } else if (colorType === 2) {
    for (let i = 0, j = 0; i < raw.length; i += 3, j += 4) {
      rgba[j] = raw[i];
      rgba[j + 1] = raw[i + 1];
      rgba[j + 2] = raw[i + 2];
      rgba[j + 3] = 255;
    }
  } else {
    for (let i = 0, j = 0; i < raw.length; i += 1, j += 4) {
      rgba[j] = raw[i];
      rgba[j + 1] = raw[i];
      rgba[j + 2] = raw[i];
      rgba[j + 3] = 255;
    }
  }
  return { width, height, data: rgba };
}

// =============================================================================
// 2. Pixel-Backed Software 2D Canvas + Headless DOM Harness
// =============================================================================

class SoftImageData {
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

function parseColor(str) {
  if (typeof str !== 'string') return null;
  const s = str.trim();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    const h = s.slice(1);
    if (h.length === 6) {
      return [
        parseInt(h.slice(0, 2), 16),
        parseInt(h.slice(2, 4), 16),
        parseInt(h.slice(4, 6), 16),
        255,
      ];
    }
    if (h.length === 3) {
      return [
        parseInt(h[0] + h[0], 16),
        parseInt(h[1] + h[1], 16),
        parseInt(h[2] + h[2], 16),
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

function blendPx(buf, idx, sr, sg, sb, sa, op) {
  if (op === 'destination-out') {
    if (sa <= 0) return;
    const outA = Math.round(buf[idx + 3] * (1 - sa / 255));
    buf[idx + 3] = outA;
    if (outA <= 0) buf[idx] = buf[idx + 1] = buf[idx + 2] = 0;
    return;
  }
  if (op === 'destination-in') {
    const outA = Math.round((buf[idx + 3] * sa) / 255);
    buf[idx + 3] = outA;
    if (outA <= 0) buf[idx] = buf[idx + 1] = buf[idx + 2] = 0;
    return;
  }
  if (sa <= 0) return;
  const dstA = buf[idx + 3];
  if (sa === 255 || dstA === 0) {
    buf[idx] = sr;
    buf[idx + 1] = sg;
    buf[idx + 2] = sb;
    buf[idx + 3] = sa;
    return;
  }
  const sA = sa / 255;
  const dA = dstA / 255;
  const oA = sA + dA * (1 - sA);
  const inv = 1 - sA;
  buf[idx] = Math.round((sr * sA + buf[idx] * dA * inv) / oA);
  buf[idx + 1] = Math.round((sg * sA + buf[idx + 1] * dA * inv) / oA);
  buf[idx + 2] = Math.round((sb * sA + buf[idx + 2] * dA * inv) / oA);
  buf[idx + 3] = Math.round(oA * 255);
}

class SoftCtx2D {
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
    this._t = [1, 0, 0, 1, 0, 0];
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
      t: [...this._t],
    });
  }
  restore() {
    const s = this._stack.pop();
    if (!s) return;
    this.globalAlpha = s.globalAlpha;
    this.globalCompositeOperation = s.globalCompositeOperation;
    this.fillStyle = s.fillStyle;
    this.strokeStyle = s.strokeStyle;
    this.lineWidth = s.lineWidth;
    this._t = s.t;
  }
  setTransform(a = 1, b = 0, c = 0, d = 1, e = 0, f = 0) {
    this._t = [a, b, c, d, e, f];
  }
  translate(x, y) {
    this._t[4] += this._t[0] * x;
    this._t[5] += this._t[3] * y;
  }
  scale(sx, sy) {
    this._t[0] *= sx;
    this._t[3] *= sy;
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }
  createPattern() {
    return { _pat: true };
  }
  beginPath() {
    this._ops = [];
  }
  rect(x, y, w, h) {
    this._ops.push({ type: 'rect', x, y, w, h });
  }
  clip() {}
  strokeRect() {}
  arc(x, y, r) {
    this._ops.push({ type: 'arc', x, y, r });
  }
  moveTo(x, y) {
    this._ops.push({ type: 'moveTo', x, y });
  }
  lineTo(x, y) {
    this._ops.push({ type: 'lineTo', x, y });
  }
  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(this._t[0] * x + this._t[4]));
    const y0 = Math.max(0, Math.floor(this._t[3] * y + this._t[5]));
    const x1 = Math.min(cw, Math.ceil(this._t[0] * (x + w) + this._t[4]));
    const y1 = Math.min(ch, Math.ceil(this._t[3] * (y + h) + this._t[5]));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      buf.fill(0, (py * cw + x0) * 4, (py * cw + x1) * 4);
    }
  }
  fillRect(x, y, w, h) {
    const parsed = parseColor(this.fillStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(this._t[0] * x + this._t[4]));
    const y0 = Math.max(0, Math.floor(this._t[3] * y + this._t[5]));
    const x1 = Math.min(cw, Math.ceil(this._t[0] * (x + w) + this._t[4]));
    const y1 = Math.min(ch, Math.ceil(this._t[3] * (y + h) + this._t[5]));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPx(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }
  fill() {}
  stroke() {}
  drawImage(src, dx = 0, dy = 0, dw = src.width, dh = src.height) {
    if (!src || !src._pixels) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const sw = src.width;
    const sh = src.height;
    const ox = Math.round(this._t[0] * dx + this._t[4]);
    const oy = Math.round(this._t[3] * dy + this._t[5]);
    const destW = this._t[0] * dw;
    const destH = this._t[3] * dh;
    const sBuf = src._pixels;
    const dBuf = this.canvas._pixels;
    const gA = this.globalAlpha;

    if (Math.abs(destW - sw) < 1e-6 && Math.abs(destH - sh) < 1e-6) {
      const x0 = Math.max(0, ox);
      const y0 = Math.max(0, oy);
      const x1 = Math.min(cw, ox + sw);
      const y1 = Math.min(ch, oy + sh);
      for (let py = y0; py < y1; py += 1) {
        const sRow = (py - oy) * sw * 4;
        const dRow = py * cw * 4;
        for (let px = x0; px < x1; px += 1) {
          const sIdx = sRow + (px - ox) * 4;
          const sa = gA === 1 ? sBuf[sIdx + 3] : Math.round(sBuf[sIdx + 3] * gA);
          if (this.globalCompositeOperation !== 'destination-in' && sa === 0) continue;
          blendPx(dBuf, dRow + px * 4, sBuf[sIdx], sBuf[sIdx + 1], sBuf[sIdx + 2], sa, this.globalCompositeOperation);
        }
      }
      return;
    }
    const x0 = Math.max(0, Math.floor(ox));
    const y0 = Math.max(0, Math.floor(oy));
    const x1 = Math.min(cw, Math.ceil(ox + destW));
    const y1 = Math.min(ch, Math.ceil(oy + destH));
    for (let py = y0; py < y1; py += 1) {
      const sy = Math.floor(((py + 0.5 - oy) / destH) * sh);
      if (sy < 0 || sy >= sh) continue;
      const sRow = sy * sw * 4;
      const dRow = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const sx = Math.floor(((px + 0.5 - ox) / destW) * sw);
        if (sx < 0 || sx >= sw) continue;
        const sIdx = sRow + sx * 4;
        const sa = gA === 1 ? sBuf[sIdx + 3] : Math.round(sBuf[sIdx + 3] * gA);
        if (this.globalCompositeOperation !== 'destination-in' && sa === 0) continue;
        blendPx(dBuf, dRow + px * 4, sBuf[sIdx], sBuf[sIdx + 1], sBuf[sIdx + 2], sa, this.globalCompositeOperation);
      }
    }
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
      const sRow = sy * cw * 4;
      const dRow = row * w * 4;
      out.data.set(src.subarray(sRow + ix * 4, sRow + (ix + w) * 4), dRow);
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
      const sRow = row * imgData.width * 4;
      const dRow = ty * cw * 4;
      dst.set(src.subarray(sRow, sRow + imgData.width * 4), dRow + ix * 4);
    }
  }
}

class MiniEventTarget {
  constructor() {
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const list = this._listeners.get(type);
    if (!list) return;
    const i = list.indexOf(fn);
    if (i >= 0) list.splice(i, 1);
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.currentTarget = this;
    if (typeof ev.preventDefault !== 'function') ev.preventDefault = () => {};
    if (typeof ev.stopPropagation !== 'function') ev.stopPropagation = () => {};
    const list = this._listeners.get(ev.type);
    if (list) {
      for (const fn of [...list]) fn.call(this, ev);
    }
    return true;
  }
}

class MiniClassList {
  constructor() {
    this._set = new Set();
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
  }
  contains(n) {
    return this._set.has(n);
  }
}

class MiniElement extends MiniEventTarget {
  constructor(tag, doc) {
    super();
    this.tagName = tag.toUpperCase();
    this.ownerDocument = doc;
    this.id = '';
    this.classList = new MiniClassList();
    this.style = {};
    this.dataset = {};
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this._rect = { left: 0, top: 0, width: 512, height: 512 };
    this._captured = new Set();
  }
  set innerHTML(v) {
    if (v === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }
  get innerHTML() {
    return '';
  }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  getBoundingClientRect() {
    return { ...this._rect };
  }
  get clientWidth() {
    return this._rect.width;
  }
  get clientHeight() {
    return this._rect.height;
  }
  setPointerCapture(id) {
    this._captured.add(id);
  }
  hasPointerCapture(id) {
    return this._captured.has(id);
  }
  releasePointerCapture(id) {
    this._captured.delete(id);
  }
  querySelector(sel) {
    if (sel.startsWith('#')) {
      const targetId = sel.slice(1);
      const walk = (node) => {
        if (node.id === targetId) return node;
        for (const c of node.children) {
          const hit = walk(c);
          if (hit) return hit;
        }
        return null;
      };
      return walk(this);
    }
    return null;
  }
}

class MiniCanvas extends MiniElement {
  constructor(doc) {
    super('canvas', doc);
    this._width = 256;
    this._height = 256;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    this._ctx = new SoftCtx2D(this);
  }
  get width() {
    return this._width;
  }
  set width(v) {
    this._width = Math.max(1, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  get height() {
    return this._height;
  }
  set height(v) {
    this._height = Math.max(1, Math.trunc(v));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  getContext() {
    return this._ctx;
  }
  toDataURL() {
    const png = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(png).toString('base64')}`;
  }
}

class MiniImage {
  constructor() {
    this.width = 0;
    this.height = 0;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
    this._pixels = null;
    this.onload = null;
    this.onerror = null;
  }
  set src(val) {
    queueMicrotask(() => {
      try {
        const b64 = val.startsWith('data:image/png;base64,')
          ? val.slice('data:image/png;base64,'.length)
          : val;
        const decoded = decodePngBase64ToRgba(b64);
        this.width = this.naturalWidth = decoded.width;
        this.height = this.naturalHeight = decoded.height;
        this._pixels = decoded.data;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    });
  }
}

function installHeadlessDom() {
  const doc = new MiniEventTarget();
  doc.hidden = false;
  doc.body = new MiniElement('body', doc);
  doc.activeElement = doc.body;
  doc.createElement = (tag) =>
    tag.toLowerCase() === 'canvas' ? new MiniCanvas(doc) : new MiniElement(tag, doc);
  doc.getElementById = (id) => doc.body.querySelector(`#${id}`);

  const win = new MiniEventTarget();
  win.devicePixelRatio = 1;
  win.innerWidth = 1280;
  win.innerHeight = 800;
  win.document = doc;
  win.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

  globalThis.document = doc;
  globalThis.window = win;
  globalThis.ImageData = SoftImageData;
  globalThis.Image = MiniImage;
  globalThis.requestAnimationFrame = (fn) => setTimeout(fn, 0);
  globalThis.cancelAnimationFrame = (id) => clearTimeout(id);
  return { doc, win };
}

installHeadlessDom();

// Import real AssetInk ES modules AFTER headless DOM globals are installed.
const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { LiquifyBrushSession } = await import('../../web/src/canvas/liquifyBrush.js');
const { ConnectionManager } = await import('../../web/src/editor/connectionManager.js');
const { AutoPreviewScheduler } = await import('../../web/src/editor/autoPreviewScheduler.js');
const { ManualFinishController } = await import('../../web/src/editor/manualFinishController.js');

// =============================================================================
// 3. Live Ephemeral `server.gpu_server --backend stub --port 0` Helper
// =============================================================================

async function startLiveStubServer() {
  const args = [
    '-B',
    '-m',
    'server.gpu_server',
    '--backend',
    'stub',
    '--host',
    '127.0.0.1',
    '--port',
    '0',
    '--wait-ready',
    '--quiet',
  ];

  const proc = spawn('python3', args, {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stdout = '';
  let stderr = '';
  let boundUrl = null;
  proc.stdout.on('data', (chunk) => {
    stdout += chunk.toString('utf8');
    if (!boundUrl) {
      const m = stdout.match(/listening on (http:\/\/127\.0\.0\.1:\d+)/);
      if (m) boundUrl = m[1];
    }
  });
  proc.stderr.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });

  const deadline = Date.now() + 15000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Stub server exited early (${proc.exitCode}): ${stderr}`);
    }
    if (boundUrl) {
      try {
        const res = await fetch(`${boundUrl}/health`);
        if (res.ok) {
          const body = await res.json();
          if (body && body.status === 'ready') break;
        }
      } catch {
        // Retry until ready
      }
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  if (!boundUrl) {
    proc.kill('SIGKILL');
    throw new Error(`Timed out waiting for stub server boundUrl. stdout=${stdout} stderr=${stderr}`);
  }

  async function stop() {
    if (proc.exitCode !== null || proc.signalCode !== null) return;
    const exitPromise = new Promise((resolve) => proc.once('exit', resolve));
    proc.kill('SIGTERM');
    let killTimer = null;
    const timeoutPromise = new Promise((resolve) => {
      killTimer = setTimeout(() => {
        if (proc.exitCode === null && proc.signalCode === null) {
          try { proc.kill('SIGKILL'); } catch { /* ignore */ }
        }
        resolve();
      }, 2500);
      if (typeof killTimer.unref === 'function') killTimer.unref();
    });
    await Promise.race([exitPromise, timeoutPromise]);
    if (killTimer) clearTimeout(killTimer);
  }

  return { baseUrl: boundUrl, stop };
}

// =============================================================================
// 4. Potion Bottle Scene & Geometry Measurement Helpers
// =============================================================================

const GLASS_PROMPT = 'translucent azure glass potion bottle with specular highlights';
const CORK_PROMPT = 'natural porous brown cork stopper';
const RIBBON_PROMPT = 'crimson satin ribbon tied around the bottle neck';
const GLOBAL_PROMPT = 'fantasy alchemist potion bottle, clean cel-shaded illustration';
const NEGATIVE_PROMPT = 'blurry, watermark, lowres';

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function paintRect(rgba, width, height, x0, y0, w, h, color, semanticData = null, maskIndex = 0) {
  const xs = Math.max(0, Math.floor(x0));
  const ys = Math.max(0, Math.floor(y0));
  const xe = Math.min(width, Math.ceil(x0 + w));
  const ye = Math.min(height, Math.ceil(y0 + h));
  for (let y = ys; y < ye; y += 1) {
    for (let x = xs; x < xe; x += 1) {
      const idx = y * width + x;
      const p = idx * 4;
      rgba[p] = color[0];
      rgba[p + 1] = color[1];
      rgba[p + 2] = color[2];
      rgba[p + 3] = color[3];
      if (semanticData) semanticData[idx] = maskIndex;
    }
  }
}

/**
 * Measure top-most opaque Y and horizontal width at a given Y-band from an RGBA buffer.
 * Supports both full-color RGBA (alpha > 127) and binary mask PNGs (R > 127).
 */
function measureSilhouette(rgba, width, height, waistY, { isBinaryMask = false } = {}) {
  let topY = height;
  let bottomY = -1;
  let opaqueCount = 0;
  const isActive = (p) => (isBinaryMask ? rgba[p] >= 128 && rgba[p + 3] >= 128 : rgba[p + 3] >= 128);

  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const p = (row + x) * 4;
      if (isActive(p)) {
        if (y < topY) topY = y;
        if (y > bottomY) bottomY = y;
        opaqueCount += 1;
      }
    }
  }

  let waistMinX = width;
  let waistMaxX = -1;
  for (let x = 0; x < width; x += 1) {
    const p = (waistY * width + x) * 4;
    if (isActive(p)) {
      if (x < waistMinX) waistMinX = x;
      if (x > waistMaxX) waistMaxX = x;
    }
  }
  const waistWidth = waistMaxX >= waistMinX ? waistMaxX - waistMinX + 1 : 0;
  return { topY, bottomY, opaqueCount, waistWidth, waistMinX, waistMaxX };
}

/**
 * Commit a LiquifyBrushSession's warped unified RGBA + semanticMask onto `layer`
 * and bump `editRevision`, matching how the editor commits a finished Liquify stroke.
 */
function commitLiquifyToLayer(layerStore, layer, finishResult) {
  const { width, height } = layerStore;
  const committedImg = new SoftImageData(new Uint8ClampedArray(finishResult.workingRgba), width, height);
  layerStore.putLayerCommittedImageData(layer.id, committedImg, 0, 0);
  // Clear drawingCanvas since workingRgba already composited committed + drawing.
  layer.drawingCtx.clearRect(0, 0, width, height);
  layer.semanticMask.data.set(finishResult.workingSemanticMask);
  return layerStore.incrementEditRevision(layer.id);
}

/**
 * Build a 256x256 potion bottle scene:
 * - committedCanvas: glass bottle (mat_id=1, neck y=84..120 x=112..144, body y=120..210 x=84..172)
 *                    + cork stopper (mat_id=2, y=68..84 x=116..140)
 * - drawingCanvas:   hand-drawn red ribbon around neck (mat_id=3, y=104..116 x=106..150)
 * - style reference image + per-object prompts + global/negative prompts
 */
function setupPotionBottleScene() {
  const W = 256;
  const H = 256;
  const viewportEl = document.createElement('div');
  viewportEl._rect = { left: 0, top: 0, width: W, height: H };
  const displayCanvas = document.createElement('canvas');
  displayCanvas._rect = { left: 0, top: 0, width: W, height: H };
  document.body.innerHTML = '';
  document.body.appendChild(viewportEl);
  viewportEl.appendChild(displayCanvas);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: viewportEl,
    width: W,
    height: H,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const { layerStore, paletteStore } = engine;
  const defaultIds = paletteStore.getMaterials().map((m) => m.id);
  const matGlass = paletteStore.addMaterial({
    id: 'mat_glass',
    name: 'Potion Glass',
    color: '#4DA6FF',
    prompt: GLASS_PROMPT,
  }).material;
  const matCork = paletteStore.addMaterial({
    id: 'mat_cork',
    name: 'Cork Stopper',
    color: '#B8864B',
    prompt: CORK_PROMPT,
  }).material;
  const matRibbon = paletteStore.addMaterial({
    id: 'mat_ribbon',
    name: 'Red Ribbon',
    color: '#E63946',
    prompt: RIBBON_PROMPT,
  }).material;
  for (const id of defaultIds) {
    paletteStore.deleteMaterial(id);
  }

  paletteStore.setGlobalPrompt(GLOBAL_PROMPT);
  paletteStore.setNegativePrompt(NEGATIVE_PROMPT);

  // Create a real 64x64 style reference PNG (server min bound is 64x64)
  const refPixels = new Uint8ClampedArray(64 * 64 * 4);
  paintRect(refPixels, 64, 64, 0, 0, 64, 64, [60, 130, 210, 255]);
  const refPngB64 = Buffer.from(encodeRgbaPng(refPixels, 64, 64)).toString('base64');
  paletteStore.setReferenceImage({
    image_png_base64: refPngB64,
    mode: 'style',
    weight: 0.65,
    name: 'alchemist-ref.png',
  });

  const layer = layerStore.getActiveLayer();
  const committedImg = layerStore.getLayerCommittedImageData(layer.id);
  const drawingImg = layerStore.getLayerDrawingImageData(layer.id);
  const maskData = layer.semanticMask.data;

  // Committed AI bottle: glass body (waist at y=156) + glass neck + cork
  paintRect(committedImg.data, W, H, 84, 120, 88, 90, [77, 166, 255, 255], maskData, matGlass.maskIndex);
  paintRect(committedImg.data, W, H, 112, 84, 32, 36, [77, 166, 255, 255], maskData, matGlass.maskIndex);
  paintRect(committedImg.data, W, H, 116, 68, 24, 16, [184, 134, 75, 255], maskData, matCork.maskIndex);
  layerStore.putLayerCommittedImageData(layer.id, committedImg, 0, 0);

  // Hand-drawn red ribbon on drawingCanvas around neck
  paintRect(drawingImg.data, W, H, 106, 104, 44, 12, [230, 57, 70, 255], maskData, matRibbon.maskIndex);
  layerStore.putLayerDrawingImageData(layer.id, drawingImg, 0, 0);

  const initialRev = layerStore.incrementEditRevision(layer.id);

  return {
    W,
    H,
    engine,
    layerStore,
    paletteStore,
    layer,
    matGlass,
    matCork,
    matRibbon,
    refPngB64,
    initialRev,
  };
}

// =============================================================================
// 5. End-to-End Issue #199 Live-Stub Verification
// =============================================================================

test('Issue #199 E2E: Liquify warp -> exportLayerApiInput -> stale rejection -> live auto-preview & finish -> cancel -> confirm -> re-warp', async () => {
  const server = await startLiveStubServer();
  let engine = null;
  let conn = null;
  let scheduler = null;
  let manualFinish = null;

  try {
    const scene = setupPotionBottleScene();
    engine = scene.engine;
    const { W, H, layerStore, layer, refPngB64, initialRev } = scene;

    // Gated fetch wrapper that records every live /generate request & response and
    // allows holding a single request in-flight to deterministically test stale rejection.
    const recorded = [];
    let nextGate = null;

    const trackedFetch = async (url, init) => {
      const urlStr = String(url);
      const isGenerate = urlStr.endsWith('/generate') && init?.method === 'POST';
      const reqBody = isGenerate ? JSON.parse(init.body) : null;
      if (isGenerate && nextGate) {
        const gate = nextGate;
        nextGate = null;
        await gate.promise;
      }
      const res = await fetch(url, init);
      if (isGenerate) {
        const cloneText = await res.clone().text();
        recorded.push({
          req: reqBody,
          status: res.status,
          res: JSON.parse(cloneText),
        });
      }
      return res;
    };

    conn = new ConnectionManager({ engine, fetchImpl: trackedFetch, storage: null });
    scheduler = new AutoPreviewScheduler({
      engine,
      connectionManager: conn,
      autoStart: false,
      dispatchCoalescedOnSettle: false,
    });
    manualFinish = new ManualFinishController({
      engine,
      connectionManager: conn,
    });
    // Connect to live stub server
    const srv = conn.registerServer({
      name: 'Issue 199 Live Stub',
      url: server.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    await conn.selectServer(srv.id);
    const connRes = await conn.connect();
    assert.equal(connRes.ok, true, 'Connected to live stub server');

    // Measure pre-warp geometry (neck+cork topY=68, waistY=156 width=88)
    const preWarpExport = layerStore.exportLayerApiInput(layer.id);
    const preWarpRgba = decodePngBase64ToRgba(preWarpExport.image_png_base64);
    const preWarpGeom = measureSilhouette(preWarpRgba.data, W, H, 156);
    assert.equal(preWarpGeom.topY, 68, 'Pre-warp bottle+cork topY is 68');
    assert.equal(preWarpGeom.waistWidth, 88, 'Pre-warp bottle waist width at y=156 is 88');

    // -------------------------------------------------------------------------
    // Step 1: Start a pre-warp auto-preview, hold it in-flight, apply Liquify
    // warp #1 while it is in-flight, and verify late pre-warp preview rejection!
    // -------------------------------------------------------------------------
    const preWarpGate = createDeferred();
    nextGate = preWarpGate;
    const preWarpTick = scheduler.tick({ reason: 'interval' });
    assert.equal(preWarpTick.dispatched.length, 1);

    // Apply LiquifyBrushSession #1:
    //   a) Stretch cork & bottle neck upward (drag from y=80 -> y=44 at x=128)
    //   b) Pinch waist inward at y=156 (left edge x=86 -> x=106, right edge x=170 -> x=150)
    const preCommitted = layerStore.getLayerCommittedImageData(layer.id).data;
    const preDrawing = layerStore.getLayerDrawingImageData(layer.id).data;

    const session1 = new LiquifyBrushSession({
      width: W,
      height: H,
      committedData: preCommitted,
      drawingData: preDrawing,
      semanticMask: layer.semanticMask,
      brushSize: 64,
      strength: 0.9,
    });

    session1.begin(128, 106);
    session1.moveTo(128, 48);
    // Start a second stroke on the unified warped buffers to pinch both sides of the waist
    const midFinish = session1.finish();
    assert.equal(midFinish.changed, true);

    const session1PinchLeft = new LiquifyBrushSession({
      width: W,
      height: H,
      rgbaData: midFinish.workingRgba,
      semanticMaskData: midFinish.workingSemanticMask,
      brushSize: 48,
      strength: 0.85,
    });
    session1PinchLeft.begin(84, 156);
    session1PinchLeft.moveTo(106, 156);
    const leftFinish = session1PinchLeft.finish();
    assert.equal(leftFinish.changed, true);

    const session1PinchRight = new LiquifyBrushSession({
      width: W,
      height: H,
      rgbaData: leftFinish.workingRgba,
      semanticMaskData: leftFinish.workingSemanticMask,
      brushSize: 48,
      strength: 0.85,
    });
    session1PinchRight.begin(172, 156);
    session1PinchRight.moveTo(150, 156);
    const warp1Finish = session1PinchRight.finish();
    assert.equal(warp1Finish.changed, true);

    const postWarpRev = commitLiquifyToLayer(layerStore, layer, warp1Finish);
    assert.equal(postWarpRev, initialRev + 1, 'Liquify commit increments editRevision');

    // Now release the late pre-warp preview response -> MUST be rejected!
    preWarpGate.resolve();
    const [preWarpOutcome] = await Promise.all(preWarpTick.promises);
    assert.equal(
      preWarpOutcome.outcome,
      'discarded_stale',
      `Late pre-warp preview must be discarded: outcome=${JSON.stringify(preWarpOutcome)} err=${JSON.stringify(conn.lastError)}`
    );
    assert.equal(preWarpOutcome.reason, 'stale_revision');
    assert.equal(layer.previewRevision, null, 'Pre-warp preview must NEVER be applied over warped layer');
    assert.equal(layer.previewCanvas, null, 'layer.previewCanvas remains null after stale rejection');
    assert.equal(conn.lastPreview, null, 'conn.lastPreview remains null after stale rejection');

    // Direct LayerStore guard check: attempting to apply pre-warp revision is also rejected
    const directGuard = layerStore.applyPreview(layer.id, initialRev, layer.committedCanvas, {
      requestId: 'stale-pre-warp-direct',
    });
    assert.equal(directGuard.accepted, false);
    assert.equal(directGuard.reason, 'stale_revision');

    // -------------------------------------------------------------------------
    // Step 2: Verify exportLayerApiInput() carries warped RGBA + warped masks
    // -------------------------------------------------------------------------
    const postWarpExport = layerStore.exportLayerApiInput(layer.id);
    assert.equal(postWarpExport.edit_revision, postWarpRev);
    const postWarpRgba = decodePngBase64ToRgba(postWarpExport.image_png_base64);
    const postWarpGeom = measureSilhouette(postWarpRgba.data, W, H, 156);

    assert.ok(
      postWarpGeom.topY < preWarpGeom.topY - 10,
      `Expected warped bottle topY (${postWarpGeom.topY}) to move upward from ${preWarpGeom.topY}`
    );
    assert.ok(
      postWarpGeom.waistWidth < preWarpGeom.waistWidth - 10,
      `Expected warped bottle waistWidth (${postWarpGeom.waistWidth}) to pinch inward from ${preWarpGeom.waistWidth}`
    );

    // Check all 3 material masks are exported, disjoint, and aligned with warped silhouette
    assert.equal(postWarpExport.materials.length, 3, 'All 3 materials (glass, cork, ribbon) exported');
    const expGlass = postWarpExport.materials.find((m) => m.id === 'mat_glass');
    const expCork = postWarpExport.materials.find((m) => m.id === 'mat_cork');
    const expRibbon = postWarpExport.materials.find((m) => m.id === 'mat_ribbon');
    assert.ok(expGlass && expCork && expRibbon);

    const glassMaskRgba = decodePngBase64ToRgba(expGlass.mask_png_base64);
    const corkMaskRgba = decodePngBase64ToRgba(expCork.mask_png_base64);
    const ribbonMaskRgba = decodePngBase64ToRgba(expRibbon.mask_png_base64);

    const corkGeom = measureSilhouette(corkMaskRgba.data, W, H, 156, { isBinaryMask: true });
    const glassGeom = measureSilhouette(glassMaskRgba.data, W, H, 156, { isBinaryMask: true });
    const ribbonGeom = measureSilhouette(ribbonMaskRgba.data, W, H, 156, { isBinaryMask: true });

    assert.equal(corkGeom.topY, postWarpGeom.topY, 'Cork mask topY aligns with warped silhouette topY');
    assert.equal(glassGeom.waistWidth, postWarpGeom.waistWidth, 'Glass mask waistWidth aligns with warped waist');
    assert.ok(ribbonGeom.opaqueCount > 50, 'Ribbon mask remains non-empty after warp');
    assert.ok(ribbonGeom.topY < 104, `Ribbon mask topY (${ribbonGeom.topY}) stretched upward with neck`);

    // Verify strict disjointness & zero mask pixels on transparent background
    for (let i = 0; i < W * H; i += 1) {
      const p = i * 4;
      const g = glassMaskRgba.data[p] >= 128 ? 1 : 0;
      const c = corkMaskRgba.data[p] >= 128 ? 1 : 0;
      const r = ribbonMaskRgba.data[p] >= 128 ? 1 : 0;
      assert.ok(g + c + r <= 1, `Material masks must be disjoint at pixel ${i}`);
      if (postWarpRgba.data[p + 3] === 0) {
        assert.equal(g + c + r, 0, `Transparent pixel ${i} must have maskIndex=0`);
      }
    }

    // -------------------------------------------------------------------------
    // Step 3: Live Auto-Preview on warped sketch -> verify server payload
    // -------------------------------------------------------------------------
    const autoTick = scheduler.tick({ reason: 'interval' });
    assert.equal(autoTick.dispatched.length, 1);
    const [autoOut] = await Promise.all(autoTick.promises);
    assert.equal(autoOut.outcome, 'applied', 'Post-warp auto-preview applied cleanly');
    assert.equal(layer.previewRevision, postWarpRev);
    assert.ok(layer.previewCanvas, 'Post-warp previewCanvas populated');

    const autoObs = recorded[recorded.length - 1];
    assert.equal(autoObs.status, 200);
    assert.equal(autoObs.req.mode, 'preview');
    assert.equal(autoObs.req.edit_revision, postWarpRev);
    assert.equal(autoObs.req.global_prompt, GLOBAL_PROMPT);
    assert.equal(autoObs.req.negative_prompt, NEGATIVE_PROMPT);
    assert.equal(autoObs.req.reference_image?.image_png_base64, refPngB64);
    assert.equal(autoObs.req.materials.length, 3);
    assert.equal(autoObs.req.materials.find((m) => m.id === 'mat_glass').prompt, GLASS_PROMPT);
    assert.equal(autoObs.req.materials.find((m) => m.id === 'mat_cork').prompt, CORK_PROMPT);
    assert.equal(autoObs.req.materials.find((m) => m.id === 'mat_ribbon').prompt, RIBBON_PROMPT);
    assert.equal(autoObs.res.request_id, autoObs.req.request_id);
    assert.deepEqual(
      autoObs.res.applied_settings.active_material_ids,
      ['mat_glass', 'mat_cork', 'mat_ribbon']
    );

    const autoSentImg = decodePngBase64ToRgba(autoObs.req.image_png_base64);
    const autoSentGeom = measureSilhouette(autoSentImg.data, W, H, 156);
    assert.equal(autoSentGeom.topY, postWarpGeom.topY, 'Auto-preview payload carries warped topY');
    assert.equal(autoSentGeom.waistWidth, postWarpGeom.waistWidth, 'Auto-preview payload carries warped waist');

    // -------------------------------------------------------------------------
    // Step 4: Live Manual Finish on warped sketch + Cancel returns cleanly
    // -------------------------------------------------------------------------
    const snapshotBeforeFinishRgba = new Uint8ClampedArray(
      layerStore.getLayerCompositeImageData(layer.id).data
    );
    const snapshotBeforeFinishMask = new Uint16Array(layer.semanticMask.data);

    const finish1 = await manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
    assert.equal(finish1.status, 'ready', 'Manual finish candidate ready');
    assert.ok(manualFinish.candidate);

    const finishObs1 = recorded[recorded.length - 1];
    assert.equal(finishObs1.status, 200);
    assert.equal(finishObs1.req.mode, 'finish');
    assert.equal(finishObs1.req.edit_revision, postWarpRev);
    assert.equal(finishObs1.req.global_prompt, GLOBAL_PROMPT);
    assert.equal(finishObs1.req.negative_prompt, NEGATIVE_PROMPT);
    assert.equal(finishObs1.req.reference_image?.image_png_base64, refPngB64);
    assert.equal(finishObs1.req.materials.find((m) => m.id === 'mat_ribbon').prompt, RIBBON_PROMPT);

    const finishSentImg = decodePngBase64ToRgba(finishObs1.req.image_png_base64);
    const finishSentGeom = measureSilhouette(finishSentImg.data, W, H, 156);
    assert.equal(finishSentGeom.topY, postWarpGeom.topY);
    assert.equal(finishSentGeom.waistWidth, postWarpGeom.waistWidth);

    // Cancel workflow: returns to exact warped sketch with 0 unintended mutation
    const cancelRes = await manualFinish.cancelCandidate();
    assert.equal(cancelRes.ok, true);
    assert.equal(manualFinish.candidate, null);
    assert.equal(layer.editRevision, postWarpRev, 'Cancel must not increment editRevision');
    assert.deepEqual(
      layerStore.getLayerCompositeImageData(layer.id).data,
      snapshotBeforeFinishRgba,
      'Cancel preserves warped RGBA bit-for-bit'
    );
    assert.deepEqual(
      layer.semanticMask.data,
      snapshotBeforeFinishMask,
      'Cancel preserves warped semanticMask bit-for-bit'
    );

    // -------------------------------------------------------------------------
    // Step 5: Generate again -> Confirm & Apply -> Second Liquify Warp -> Regenerate!
    // -------------------------------------------------------------------------
    const finish2 = await manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
    assert.equal(finish2.status, 'ready');

    const confirmRes = manualFinish.confirmCandidate();
    assert.equal(confirmRes.ok, true, 'Confirm & Apply succeeds');
    const confirmedRev = confirmRes.editRevision;
    assert.equal(confirmedRev, postWarpRev + 1);
    assert.equal(manualFinish.candidate, null);

    // Second Liquify warp on the newly committed result (push cork/neck even higher!)
    const committedAfterConfirm = layerStore.getLayerCommittedImageData(layer.id).data;
    const drawingAfterConfirm = layerStore.getLayerDrawingImageData(layer.id).data;
    const session2 = new LiquifyBrushSession({
      width: W,
      height: H,
      committedData: committedAfterConfirm,
      drawingData: drawingAfterConfirm,
      semanticMask: layer.semanticMask,
      brushSize: 56,
      strength: 0.9,
    });
    session2.begin(128, postWarpGeom.topY + 12);
    session2.moveTo(128, Math.max(12, postWarpGeom.topY - 20));
    const warp2Finish = session2.finish();
    assert.equal(warp2Finish.changed, true, 'Second Liquify warp modifies newly committed pixels');

    const postWarp2Rev = commitLiquifyToLayer(layerStore, layer, warp2Finish);
    assert.equal(postWarp2Rev, confirmedRev + 1);

    const warp2Export = layerStore.exportLayerApiInput(layer.id);
    const warp2Rgba = decodePngBase64ToRgba(warp2Export.image_png_base64);
    const warp2Geom = measureSilhouette(warp2Rgba.data, W, H, 156);
    assert.ok(
      warp2Geom.topY < postWarpGeom.topY - 4,
      `Expected second Liquify warp topY (${warp2Geom.topY}) to stretch higher than ${postWarpGeom.topY}`
    );

    // Auto-preview & Manual Finish after second warp both succeed cleanly
    const autoTick2 = scheduler.tick({ reason: 'interval' });
    assert.equal(autoTick2.dispatched.length, 1);
    const [autoOut2] = await Promise.all(autoTick2.promises);
    assert.equal(autoOut2.outcome, 'applied', 'Second-warp auto-preview applied cleanly');
    assert.equal(layer.previewRevision, postWarp2Rev);

    const finish3 = await manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
    assert.equal(finish3.status, 'ready', 'Second-warp manual finish ready');

    const finalObs = recorded[recorded.length - 1];
    assert.equal(finalObs.status, 200);
    assert.equal(finalObs.req.mode, 'finish');
    assert.equal(finalObs.req.edit_revision, postWarp2Rev);
    assert.equal(finalObs.req.global_prompt, GLOBAL_PROMPT);
    assert.equal(finalObs.req.reference_image?.image_png_base64, refPngB64);
    assert.equal(finalObs.req.materials.length, 3);
    const finalSentGeom = measureSilhouette(
      decodePngBase64ToRgba(finalObs.req.image_png_base64).data,
      W,
      H,
      156
    );
    assert.equal(finalSentGeom.topY, warp2Geom.topY, 'Second-warp finish payload carries updated topY');
  } finally {
    manualFinish?.destroy();
    scheduler?.destroy();
    conn?.destroy();
    engine?.destroy();
    await server.stop();
  }
});
