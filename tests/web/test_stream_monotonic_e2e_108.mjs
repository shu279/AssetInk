/**
 * Issue #108 Browser-Side Monotonic Clock (`performance.now()`) + Server `request_id`
 * Correlation E2E Test & Live Benchmark Runner.
 *
 * Drives real `CanvasEngine` pointer strokes (`pointerdown` -> `pointermove` xN -> `pointerup`,
 * plus thin-stroke and erase steps) wired into `StreamPreviewController` via `initEditorConnection`
 * under Condition B (`low_latency_sdxl`) and Condition C (`stream_diffusion`) across 3 replays.
 *
 * Modes of execution:
 *   1. Ephemeral stub server (default):
 *        node --test tests/web/test_stream_monotonic_e2e_108.mjs
 *   2. Live A100 server via SSH tunnel (env var):
 *        ASSETINK_LIVE_SERVER_URL=http://127.0.0.1:8000 node --test tests/web/test_stream_monotonic_e2e_108.mjs
 *   3. Standalone CLI benchmark runner:
 *        node tests/web/test_stream_monotonic_e2e_108.mjs --server-url http://127.0.0.1:8000 [--replays 3]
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
// 1. Subprocess Leak Guard
// =============================================================================

const liveServerProcs = new Set();

process.on('exit', () => {
  for (const proc of liveServerProcs) {
    try {
      if (proc.exitCode === null && proc.signalCode === null) {
        proc.kill('SIGKILL');
      }
    } catch {
      // Process already exited.
    }
  }
});

// =============================================================================
// 2. Pure-Node 8-bit Straight-Alpha RGBA PNG Codec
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

// =============================================================================
// 3. Headless Software Canvas 2D + DOM Harness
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

function matchesSimpleSelector(el, selector) {
  const s = String(selector || '').trim();
  if (!s) return false;
  if (s.startsWith('#')) return el.id === s.slice(1);
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  return el.tagName.toLowerCase() === s.toLowerCase();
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

function installGlobalHeadlessEnv(viewportWidth = 64, viewportHeight = 64) {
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
      return body.querySelector(`#${id}`) || null;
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
      return [ev];
    },
  };
  return ev;
}

function dispatchPointer(engine, type, cx, cy, opts = {}) {
  const screen = engine.canvasToScreen(cx, cy);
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
const {
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
  summarizeTimingSeries,
} = await import('../../web/src/editor/streamPreviewController.js');
const { initEditorConnection } = await import('../../web/src/editor/index.js');

// =============================================================================
// 4. Live Server Spawner & Helpers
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
      // Server still booting.
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`Timed out waiting for gpu_server at ${baseUrl}`);
}

async function resolveTargetServer(explicitServerUrl = null) {
  const envUrl = explicitServerUrl || process.env.ASSETINK_LIVE_SERVER_URL || '';
  if (envUrl.trim()) {
    const baseUrl = envUrl.trim().replace(/\/+$/, '');
    await waitForServerReady(baseUrl);
    return {
      baseUrl,
      isEphemeralStub: false,
      async stop() {},
    };
  }

  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const proc = spawn(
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
    {
      cwd: REPO_ROOT,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );
  liveServerProcs.add(proc);

  let stderr = '';
  proc.stderr.on('data', (chunk) => {
    stderr += chunk.toString('utf8');
  });

  async function stop() {
    liveServerProcs.delete(proc);
    if (proc.exitCode !== null || proc.signalCode !== null) return;
    const exitPromise = new Promise((resolve) => proc.once('exit', resolve));
    proc.kill('SIGTERM');
    let killTimer = null;
    const timeoutPromise = new Promise((resolve) => {
      killTimer = setTimeout(() => {
        if (proc.exitCode === null && proc.signalCode === null) {
          try { proc.kill('SIGKILL'); } catch { /* already exited */ }
        }
        resolve();
      }, 2500);
      if (typeof killTimer.unref === 'function') killTimer.unref();
    });
    await Promise.race([exitPromise, timeoutPromise]);
    if (killTimer) clearTimeout(killTimer);
  }

  try {
    await waitForServerReady(baseUrl);
  } catch (err) {
    await stop();
    throw new Error(`${err.message} (stderr=${stderr})`);
  }

  return {
    baseUrl,
    isEphemeralStub: true,
    stop,
  };
}

function pixelsEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

// =============================================================================
// 5. Monotonic Clock + request_id Correlation Benchmark Runner
// =============================================================================

export async function runStreamMonotonicBenchmark({
  serverUrl = null,
  replays = 3,
  moveStepDelayMs = 35,
  canvasSize = 64,
} = {}) {
  const server = await resolveTargetServer(serverUrl);
  const env = installGlobalHeadlessEnv(canvasSize, canvasSize);
  let editor = null;
  let engine = null;

  try {
    const viewportElement = new FakeElement('div', env.doc);
    viewportElement._rect = { left: 0, top: 0, width: canvasSize, height: canvasSize };
    const displayCanvas = new SoftwareCanvas(canvasSize, canvasSize, env.doc);
    displayCanvas._rect = { left: 0, top: 0, width: canvasSize, height: canvasSize };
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
      width: canvasSize,
      height: canvasSize,
      dprProvider: () => 1,
    });
    while (engine.layerStore.layers.length > 1) {
      engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
    }
    engine.layerStore._layerSeq = 1;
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

    const httpByRequestId = new Map();
    const wrappedFetch = async (url, init) => {
      const sentMonoMs = performance.now();
      const res = await fetch(url, init);
      const recvMonoMs = performance.now();
      if (String(url).endsWith('/generate')) {
        const reqBody = JSON.parse(init.body);
        const resBody = JSON.parse(await res.clone().text());
        httpByRequestId.set(reqBody.request_id, {
          status: res.status,
          reqRequestId: reqBody.request_id,
          resRequestId: resBody.request_id || null,
          phase: reqBody.phase,
          streamMode: reqBody.stream_mode || null,
          layerId: reqBody.layer_id,
          editRevision: reqBody.edit_revision,
          sentMonoMs,
          recvMonoMs,
          httpRttMs: Math.round((recvMonoMs - sentMonoMs) * 1000) / 1000,
          serverTimings: resBody.timings || null,
          appliedSettings: resBody.applied_settings || null,
        });
      }
      return res;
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

    const { manager, generationSettings, streamPreview } = editor;
    manager.registerServer({
      name: server.isEphemeralStub ? 'Ephemeral Stub Server' : 'Live Target Server',
      url: server.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const conn = await manager.connect();
    assert.equal(conn.ok, true, 'Connected to gpu_server');

    engine.paletteStore.setGlobalPrompt('hand-painted oak shield with iron boss');

    const conditions = [
      { id: 'B', mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL },
      { id: 'C', mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION },
    ];

    const conditionResults = {};

    for (const cond of conditions) {
      generationSettings.setPreviewMode(cond.mode);
      assert.equal(streamPreview.isRunning(), true, `Mode ${cond.mode} must activate StreamPreviewController`);

      const replaySummaries = [];
      const allEditToDisplay = [];
      const allSendToDisplay = [];
      const allPointerUpToFinal = [];
      const allFrameStaleness = [];
      const allDisplayedFps = [];
      const allDuringStrokeFps = [];

      let totalApplied = 0;
      let totalMatchedReqIds = 0;
      let totalUnmatchedReqIds = 0;
      let totalDiscardedStale = 0;
      let totalFinalMissing = 0;
      let totalStaleRollbacks = 0;
      let totalLeaks = 0;
      let totalHandDrawnMutations = 0;

      for (let r = 0; r < replays; r += 1) {
        httpByRequestId.clear();
        streamPreview.resetMetrics();

        // Create a fresh layer per replay so each replay starts clean with 0 cross-layer residue
        const added = engine.layerStore.addLayer({
          name: `bench_${cond.id}_r${r + 1}`,
          autoPreviewEnabled: true,
        });
        assert.equal(added.ok, true, 'addLayer succeeded');
        const layer = added.layer;
        engine.layerStore.setActiveLayer(layer.id);

        let lastSeenPreviewRevision = layer.previewRevision;
        let lastSeenAppliedPhase = null;
        let replayStaleRollbacks = 0;
        let replayHandDrawnMutations = 0;

        // Snapshot hand-drawn pixels & semanticMask before preview application
        let expectedDrawingSnapshot = new Uint8ClampedArray(layer.drawingCanvas._pixels);
        let expectedMaskSnapshot = layer.semanticMask.data.slice();

        const refreshHandDrawnSnapshot = () => {
          expectedDrawingSnapshot = new Uint8ClampedArray(layer.drawingCanvas._pixels);
          expectedMaskSnapshot = layer.semanticMask.data.slice();
        };

        const unsubApplied = streamPreview.on('stream:applied', (ev) => {
          if (ev.layerId !== layer.id) {
            totalLeaks += 1;
            return;
          }
          // Check monotonic previewRevision (0 stale rollbacks)
          if (layer.previewRevision < lastSeenPreviewRevision) {
            replayStaleRollbacks += 1;
          }
          if (lastSeenAppliedPhase === STREAM_PHASES.PEN_UP_FINAL && ev.phase === STREAM_PHASES.STROKE_STREAM && ev.editRevision <= lastSeenPreviewRevision) {
            replayStaleRollbacks += 1;
          }
          lastSeenPreviewRevision = layer.previewRevision;
          lastSeenAppliedPhase = ev.phase;

          // Verify 0 mutation of hand-drawn pixels or semanticMask by preview application
          if (
            !pixelsEqual(layer.drawingCanvas._pixels, expectedDrawingSnapshot) ||
            !pixelsEqual(layer.semanticMask.data, expectedMaskSnapshot)
          ) {
            replayHandDrawnMutations += 1;
          }
        });

        try {
          // 1. Main stroke (pointerdown -> 8x pointermove -> pointerup)
          engine.setTool(TOOLS.BRUSH);
          engine.setBrushSize(8);
          const pidMain = 100 + r * 10 + 1;
          const yMain = 16 + (r % 3) * 8;
          dispatchPointer(engine, 'pointerdown', 8, yMain, {
            pointerId: pidMain,
            pointerType: 'mouse',
            pressure: 0.6,
            buttons: 1,
          });
          refreshHandDrawnSnapshot();

          for (let step = 1; step <= 8; step += 1) {
            dispatchPointer(engine, 'pointermove', 8 + step * 5, yMain, {
              pointerId: pidMain,
              pointerType: 'mouse',
              pressure: 0.6,
              buttons: 1,
            });
            refreshHandDrawnSnapshot();
            await new Promise((resolve) => setTimeout(resolve, moveStepDelayMs));
          }

          dispatchPointer(engine, 'pointerup', 52, yMain, {
            pointerId: pidMain,
            pointerType: 'mouse',
            pressure: 0,
            buttons: 0,
          });
          refreshHandDrawnSnapshot();
          await streamPreview.waitForIdle();

          // 2. Thin stroke (brushSize = 2, short drag -> pointerup)
          engine.setBrushSize(2);
          const pidThin = 100 + r * 10 + 2;
          const yThin = 40 + (r % 2) * 4;
          dispatchPointer(engine, 'pointerdown', 10, yThin, {
            pointerId: pidThin,
            pointerType: 'mouse',
            pressure: 0.5,
            buttons: 1,
          });
          refreshHandDrawnSnapshot();
          dispatchPointer(engine, 'pointermove', 18, yThin, {
            pointerId: pidThin,
            pointerType: 'mouse',
            pressure: 0.5,
            buttons: 1,
          });
          refreshHandDrawnSnapshot();
          dispatchPointer(engine, 'pointerup', 26, yThin, {
            pointerId: pidThin,
            pointerType: 'mouse',
            pressure: 0,
            buttons: 0,
          });
          refreshHandDrawnSnapshot();
          await streamPreview.waitForIdle();

          // 3. Erase stroke (TOOLS.ERASER -> pointerup)
          engine.setTool(TOOLS.ERASER);
          engine.setBrushSize(6);
          const pidErase = 100 + r * 10 + 3;
          dispatchPointer(engine, 'pointerdown', 12, yMain, {
            pointerId: pidErase,
            pointerType: 'mouse',
            pressure: 0.5,
            buttons: 1,
          });
          refreshHandDrawnSnapshot();
          dispatchPointer(engine, 'pointermove', 24, yMain, {
            pointerId: pidErase,
            pointerType: 'mouse',
            pressure: 0.5,
            buttons: 1,
          });
          refreshHandDrawnSnapshot();
          dispatchPointer(engine, 'pointerup', 30, yMain, {
            pointerId: pidErase,
            pointerType: 'mouse',
            pressure: 0,
            buttons: 0,
          });
          refreshHandDrawnSnapshot();
          await streamPreview.waitForIdle();
          engine.setTool(TOOLS.BRUSH);
        } finally {
          unsubApplied();
        }

        const snap = streamPreview.getMetricsSnapshot();
        const appliedRecords = snap.records.filter((rec) => rec.outcome === 'applied');

        let matchedReqIds = 0;
        let unmatchedReqIds = 0;
        for (const rec of appliedRecords) {
          const httpEntry = httpByRequestId.get(rec.request_id);
          if (
            httpEntry &&
            httpEntry.reqRequestId === rec.request_id &&
            httpEntry.resRequestId === rec.request_id
          ) {
            matchedReqIds += 1;
          } else {
            unmatchedReqIds += 1;
          }
          if (Number.isFinite(rec.edit_to_display_ms)) allEditToDisplay.push(rec.edit_to_display_ms);
          if (Number.isFinite(rec.send_to_display_ms)) allSendToDisplay.push(rec.send_to_display_ms);
          if (Number.isFinite(rec.pen_up_to_final_ms)) allPointerUpToFinal.push(rec.pen_up_to_final_ms);
          if (Number.isFinite(rec.frame_staleness_ms)) allFrameStaleness.push(rec.frame_staleness_ms);
        }

        const discardedStale =
          snap.counters.stale_rejected_frames +
          snap.counters.dropped_frames +
          snap.counters.cancelled_frames;

        allDisplayedFps.push(snap.summary.displayed_fps);
        allDuringStrokeFps.push(snap.summary.during_stroke_displayed_fps);

        totalApplied += appliedRecords.length;
        totalMatchedReqIds += matchedReqIds;
        totalUnmatchedReqIds += unmatchedReqIds;
        totalDiscardedStale += discardedStale;
        totalFinalMissing += snap.summary.final_frame_missing_count;
        totalStaleRollbacks += replayStaleRollbacks;
        totalLeaks += snap.summary.cross_layer_or_project_leak_count;
        totalHandDrawnMutations += replayHandDrawnMutations;

        // Strict per-replay assertions
        assert.equal(snap.summary.final_frame_missing_count, 0, `${cond.id} replay ${r + 1}: 0 missing final frames`);
        assert.equal(replayStaleRollbacks, 0, `${cond.id} replay ${r + 1}: 0 stale rollbacks`);
        assert.equal(snap.summary.cross_layer_or_project_leak_count, 0, `${cond.id} replay ${r + 1}: 0 cross-layer/project leaks`);
        assert.equal(replayHandDrawnMutations, 0, `${cond.id} replay ${r + 1}: 0 hand-drawn pixel mutations before confirm`);
        assert.equal(unmatchedReqIds, 0, `${cond.id} replay ${r + 1}: 100% request_id correlation`);
        assert.ok(snap.counters.applied_during_stroke >= 1, `${cond.id} replay ${r + 1}: >= 1 mid-stroke frame applied`);
        assert.ok(snap.counters.applied_pen_up_final >= 3, `${cond.id} replay ${r + 1}: >= 3 pen_up_final frames applied (main + thin + erase)`);
        assert.equal(layer.previewRevision, layer.editRevision, `${cond.id} replay ${r + 1}: final previewRevision matches editRevision`);

        replaySummaries.push({
          replay: r + 1,
          applied_count: appliedRecords.length,
          applied_during_stroke: snap.counters.applied_during_stroke,
          applied_pen_up_final: snap.counters.applied_pen_up_final,
          displayed_fps: snap.summary.displayed_fps,
          during_stroke_displayed_fps: snap.summary.during_stroke_displayed_fps,
          discarded_stale_count: discardedStale,
          edit_to_display_ms: snap.summary.edit_to_display_ms,
          send_to_display_ms: snap.summary.send_to_display_ms,
          pointerup_to_final_ms: snap.summary.pen_up_to_final_ms,
          frame_staleness_ms: snap.summary.frame_staleness_ms,
          request_id_matched: matchedReqIds,
          request_id_unmatched: unmatchedReqIds,
        });
      }

      const avgFps = (arr) =>
        arr.length > 0 ? Math.round((arr.reduce((a, b) => a + b, 0) / arr.length) * 1000) / 1000 : 0;

      conditionResults[cond.id] = {
        mode: cond.mode,
        replays,
        clock_source: 'performance.now()',
        applied_total: totalApplied,
        displayed_fps_mean: avgFps(allDisplayedFps),
        during_stroke_displayed_fps_mean: avgFps(allDuringStrokeFps),
        edit_to_display_ms: summarizeTimingSeries(allEditToDisplay),
        send_to_display_ms: summarizeTimingSeries(allSendToDisplay),
        pointerup_to_final_ms: summarizeTimingSeries(allPointerUpToFinal),
        frame_staleness_ms: summarizeTimingSeries(allFrameStaleness),
        discarded_stale_count: totalDiscardedStale,
        request_id_correlation: {
          matched: totalMatchedReqIds,
          unmatched: totalUnmatchedReqIds,
          rate: totalApplied > 0 ? totalMatchedReqIds / totalApplied : 0,
        },
        invariants: {
          final_frame_missing_count: totalFinalMissing,
          stale_rollback_count: totalStaleRollbacks,
          cross_layer_or_project_leak_count: totalLeaks,
          hand_drawn_pixel_mutation_before_confirm: totalHandDrawnMutations,
        },
        replays_detail: replaySummaries,
      };
    }

    return {
      issue: 108,
      server_url: server.baseUrl,
      backend: server.isEphemeralStub ? 'stub' : 'live',
      replays_per_condition: replays,
      conditions: conditionResults,
    };
  } finally {
    if (editor) editor.destroy();
    if (engine) engine.destroy();
    env.restore();
    await server.stop();
  }
}

// =============================================================================
// 6. CLI Mode vs. node:test Mode
// =============================================================================

function parseCliArgs(argv) {
  const out = { serverUrl: null, replays: 3, isCli: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--server-url' && argv[i + 1]) {
      out.serverUrl = argv[i + 1];
      out.isCli = true;
      i += 1;
    } else if (arg === '--replays' && argv[i + 1]) {
      out.replays = Math.max(1, Number(argv[i + 1]) || 3);
      out.isCli = true;
      i += 1;
    } else if (arg === '--cli') {
      out.isCli = true;
    }
  }
  return out;
}

const cliOpts = parseCliArgs(process.argv.slice(2));

if (cliOpts.isCli) {
  const summary = await runStreamMonotonicBenchmark({
    serverUrl: cliOpts.serverUrl,
    replays: cliOpts.replays,
  });
  console.log(JSON.stringify(summary, null, 2));
} else {
  test('Issue #108 monotonic clock (performance.now()) + request_id correlation E2E across Condition B & C (3 replays)', async () => {
    const summary = await runStreamMonotonicBenchmark({ replays: 3 });
    console.log(JSON.stringify(summary, null, 2));

    for (const condKey of ['B', 'C']) {
      const cond = summary.conditions[condKey];
      assert.ok(cond.applied_total >= 12, `Condition ${condKey} applied_total >= 12`);
      assert.equal(cond.request_id_correlation.unmatched, 0, `Condition ${condKey} 0 unmatched request_ids`);
      assert.equal(cond.request_id_correlation.rate, 1, `Condition ${condKey} 100% request_id correlation`);
      assert.equal(cond.invariants.final_frame_missing_count, 0);
      assert.equal(cond.invariants.stale_rollback_count, 0);
      assert.equal(cond.invariants.cross_layer_or_project_leak_count, 0);
      assert.equal(cond.invariants.hand_drawn_pixel_mutation_before_confirm, 0);
      assert.ok(Number.isFinite(cond.edit_to_display_ms.median) && cond.edit_to_display_ms.median >= 0);
      assert.ok(Number.isFinite(cond.send_to_display_ms.median) && cond.send_to_display_ms.median >= 0);
      assert.ok(Number.isFinite(cond.pointerup_to_final_ms.median) && cond.pointerup_to_final_ms.median >= 0);
      assert.ok(cond.displayed_fps_mean > 0);
    }
  });

  test('Owned test file contains 0 Japanese strings', () => {
    const jpPattern = /[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]/g;
    const src = fs.readFileSync(__filename, 'utf8');
    const matches = src.match(jpPattern);
    assert.equal(matches, null, `Expected 0 Japanese characters, found: ${JSON.stringify(matches)}`);
  });
}
