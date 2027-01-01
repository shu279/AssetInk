/**
 * Issue #149 Browser-Side Reference Latency Telemetry & Live-HTTP Stale / Residual-Leak
 * Regression Suite.
 *
 * Exercises real ES modules (`ReferenceLatencyTracker`, `initEditorConnection`,
 * `CanvasEngine`, `LayerStore`, `PaletteStore`, `GenerationSettingsStore`,
 * `ConnectionManager`, `AutoPreviewScheduler`, `ManualFinishController`,
 * `mountEditorPanels` / `ConnectionPanel`, `ProjectLibraryStore`,
 * `ProjectSessionCoordinator`, `projectFormat.js`, `projectStorage.js`) against a real
 * ephemeral `python3 -B -m server.gpu_server --backend stub` subprocess wrapped by a
 * real local Node HTTP gate/delay proxy (always torn down in `try/finally`, 0 leaked
 * processes or dangling timers).
 *
 * Covers:
 * 1. `ReferenceLatencyTracker` monotonic clock isolation (`queueWaitBeforeSendMs` vs
 *    `sendToDisplayMs` vs `editToDisplayMs`), `request_id` server `timings` correlation,
 *    and separated summary stats (`first`, `warmMedian`, `warmMax`, `warmP95`, `deltaVsNoRef`)
 *    across auto-preview vs manual finish vs stream preview and reference modes.
 * 2. Live-HTTP true out-of-order race: slow reference request (`req-slow-ref`) finishing
 *    AFTER a newer stroke (`req-newer-stroke`) or reference removal NEVER overwrites the
 *    canvas preview and is discarded cleanly (`superseded: true`).
 * 3. Live-HTTP zero residual reference after replace (A -> B), clear (global, single
 *    per-material, and multi-material), with exact wire payload & output pixel parity
 *    against the reference-free baseline (and 0 bleed onto unreferenced materials).
 * 4. Live-HTTP mid-flight cancellation (`POST /jobs/{request_id}/cancel` against a real
 *    running `server.gpu_server --backend stub` worker) leaving zero residual reference
 *    and preserving original artwork intact.
 * 5. Live-HTTP Issue `#93` project switching (`Project 1 with Ref A + slow in-flight job`
 *    -> `Project 2 clean with identical layer-1 ID`): shared GPU connection stays alive,
 *    old in-flight response never contaminates Project 2, and subsequent Project 2
 *    requests carry zero leaked reference bytes/tags.
 * 6. Live-HTTP reference-free behavior untouched + end-to-end `request_id` correlation
 *    between browser `sendToDisplayMs` / `editToDisplayMs` and server `timings` across
 *    5s periodic auto-preview and manual finish.
 * 7. Zero Japanese runtime strings in `web/src/editor/referenceTelemetry.js`.
 *
 * Run with:
 *   node --test tests/web/test_reference_latency_and_stale_e2e.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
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

function crc32(bytes, start = 0, length = bytes.length - start) {
  let c = 0xffffffff;
  const end = start + length;
  for (let i = start; i < end; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(buf, off, value) {
  buf[off] = (value >>> 24) & 0xff;
  buf[off + 1] = (value >>> 16) & 0xff;
  buf[off + 2] = (value >>> 8) & 0xff;
  buf[off + 3] = value & 0xff;
}

function readU32BE(buf, off) {
  return (
    ((buf[off] << 24) |
      (buf[off + 1] << 16) |
      (buf[off + 2] << 8) |
      buf[off + 3]) >>>
    0
  );
}

function makePngChunk(typeStr, dataBytes) {
  const out = new Uint8Array(12 + dataBytes.length);
  writeU32BE(out, 0, dataBytes.length);
  for (let i = 0; i < 4; i += 1) out[4 + i] = typeStr.charCodeAt(i);
  out.set(dataBytes, 8);
  writeU32BE(out, 8 + dataBytes.length, crc32(out, 4, 4 + dataBytes.length));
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
    const rowOut = y * (stride + 1);
    raw[rowOut] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOut + 1);
  }
  const chunks = [
    PNG_SIG,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 })),
    makePngChunk('IEND', new Uint8Array(0)),
  ];
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Uint8Array(total);
  let p = 0;
  for (const c of chunks) {
    out.set(c, p);
    p += c.length;
  }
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
  let off = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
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
      bitDepth = payload[8];
      colorType = payload[9];
    } else if (type === 'IDAT') {
      idats.push(payload);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const total = idats.reduce((acc, c) => acc + c.length, 0);
  const joined = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    joined.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(joined);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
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
        ft === 0
          ? f
          : ft === 1
            ? (f + l) & 0xff
            : ft === 2
              ? (f + u) & 0xff
              : ft === 3
                ? (f + ((l + u) >>> 1)) & 0xff
                : (f + paethPredictor(l, u, ul)) & 0xff;
    }
  }
  if (bitDepth !== 8 || colorType !== 6) {
    throw new Error(`Expected 8-bit RGBA PNG, got depth=${bitDepth} type=${colorType}`);
  }
  return { width, height, pixels: new Uint8ClampedArray(raw) };
}

function makeSolidRgbaPngBase64(width, height, [r, g, b, a]) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < rgba.length; i += 4) {
    rgba[i] = r;
    rgba[i + 1] = g;
    rgba[i + 2] = b;
    rgba[i + 3] = a;
  }
  return Buffer.from(encodeRgbaPng(rgba, width, height)).toString('base64');
}

function decodeBase64ToImageObject(b64) {
  const clean = b64.startsWith('data:image/png;base64,')
    ? b64.slice('data:image/png;base64,'.length)
    : b64;
  const decoded = decodePngToRgba(new Uint8Array(Buffer.from(clean, 'base64')));
  return {
    width: decoded.width,
    height: decoded.height,
    naturalWidth: decoded.width,
    naturalHeight: decoded.height,
    _pixels: decoded.pixels,
  };
}

// Distinct 64x64 reference PNGs (meeting global & per-material min_width=64 protocol bounds)
// whose RGB averages produce unmistakable stub outputs
const REF_A_PNG = makeSolidRgbaPngBase64(64, 64, [235, 30, 45, 255]);   // Vivid red (Ref A)
const REF_B_PNG = makeSolidRgbaPngBase64(64, 64, [25, 210, 80, 255]);   // Vivid green (Ref B)
const REF_C_PNG = makeSolidRgbaPngBase64(64, 64, [30, 95, 240, 255]);   // Vivid blue (Ref C)

// =============================================================================
// 2. Faithful Software 2D Canvas & Headless DOM Harness
// =============================================================================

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

function parseColor(colorStr) {
  if (typeof colorStr !== 'string') return [0, 0, 0, 255];
  const s = colorStr.trim();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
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

class SoftwareContext2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.globalAlpha = 1.0;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this._stack = [];
  }

  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
    });
  }

  restore() {
    const prev = this._stack.pop();
    if (prev) Object.assign(this, prev);
  }

  setTransform() {}
  resetTransform() {}
  translate() {}
  scale() {}
  setLineDash() {}
  clip() {}
  strokeRect() {}
  fillText() {}
  strokeText() {}
  measureText() {
    return { width: 0 };
  }
  createPattern() {
    return {};
  }
  createLinearGradient() {
    return { addColorStop() {} };
  }
  beginPath() {}
  moveTo() {}
  lineTo() {}
  closePath() {}
  rect() {}
  arc() {}
  fill() {}
  stroke() {}

  _blend(idx, sr, sg, sb, sa) {
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    if (op === 'copy') {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = sa;
      return;
    }
    if (op === 'destination-out') {
      const na = Math.round(dst[idx + 3] * (1 - sa / 255));
      if (na === 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (op === 'destination-in') {
      const na = Math.round(dst[idx + 3] * (sa / 255));
      if (na === 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (sa === 0) return;
    if (sa === 255) {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = 255;
      return;
    }
    const aS = sa / 255;
    const aD = dst[idx + 3] / 255;
    const outA = aS + aD * (1 - aS);
    if (outA <= 0) return;
    dst[idx] = Math.round((sr * aS + dst[idx] * aD * (1 - aS)) / outA);
    dst[idx + 1] = Math.round((sg * aS + dst[idx + 1] * aD * (1 - aS)) / outA);
    dst[idx + 2] = Math.round((sb * aS + dst[idx + 2] * aD * (1 - aS)) / outA);
    dst[idx + 3] = Math.round(outA * 255);
  }

  clearRect(x, y, w, h) {
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      this.canvas._pixels.fill(0, (py * this.canvas.width + x0) * 4, (py * this.canvas.width + x1) * 4);
    }
  }

  fillRect(x, y, w, h) {
    const [r, g, b, a] = parseColor(this.fillStyle);
    const sa = Math.round(a * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const row = py * this.canvas.width * 4;
      for (let px = x0; px < x1; px += 1) {
        this._blend(row + px * 4, r, g, b, sa);
      }
    }
  }

  drawImage(src, dx = 0, dy = 0, dw = null, dh = null) {
    if (!src || !src._pixels) return;
    const sw = src.width;
    const sh = src.height;
    const tw = dw !== null ? Math.max(1, Math.round(dw)) : sw;
    const th = dh !== null ? Math.max(1, Math.round(dh)) : sh;
    for (let py = 0; py < th; py += 1) {
      const ty = Math.floor(dy + py);
      if (ty < 0 || ty >= this.canvas.height) continue;
      const sy = Math.min(sh - 1, Math.floor((py * sh) / th));
      for (let px = 0; px < tw; px += 1) {
        const tx = Math.floor(dx + px);
        if (tx < 0 || tx >= this.canvas.width) continue;
        const sx = Math.min(sw - 1, Math.floor((px * sw) / tw));
        const sidx = (sy * sw + sx) * 4;
        const sa = Math.round(src._pixels[sidx + 3] * this.globalAlpha);
        this._blend((ty * this.canvas.width + tx) * 4, src._pixels[sidx], src._pixels[sidx + 1], src._pixels[sidx + 2], sa);
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new SoftwareImageData(w, h);
    const ix = Math.trunc(x);
    const iy = Math.trunc(y);
    for (let row = 0; row < h; row += 1) {
      const sy = iy + row;
      if (sy < 0 || sy >= this.canvas.height) continue;
      for (let col = 0; col < w; col += 1) {
        const sx = ix + col;
        if (sx < 0 || sx >= this.canvas.width) continue;
        const sIdx = (sy * this.canvas.width + sx) * 4;
        const dIdx = (row * w + col) * 4;
        out.data[dIdx] = this.canvas._pixels[sIdx];
        out.data[dIdx + 1] = this.canvas._pixels[sIdx + 1];
        out.data[dIdx + 2] = this.canvas._pixels[sIdx + 2];
        out.data[dIdx + 3] = this.canvas._pixels[sIdx + 3];
      }
    }
    return out;
  }

  putImageData(imgData, dx = 0, dy = 0) {
    const ix = Math.trunc(dx);
    const iy = Math.trunc(dy);
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = iy + row;
      if (ty < 0 || ty >= this.canvas.height) continue;
      for (let col = 0; col < imgData.width; col += 1) {
        const tx = ix + col;
        if (tx < 0 || tx >= this.canvas.width) continue;
        const sIdx = (row * imgData.width + col) * 4;
        const dIdx = (ty * this.canvas.width + tx) * 4;
        this.canvas._pixels[dIdx] = imgData.data[sIdx];
        this.canvas._pixels[dIdx + 1] = imgData.data[sIdx + 1];
        this.canvas._pixels[dIdx + 2] = imgData.data[sIdx + 2];
        this.canvas._pixels[dIdx + 3] = imgData.data[sIdx + 3];
      }
    }
  }
}

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromString(str) {
    this._set = new Set(String(str || '').split(/\s+/).filter(Boolean));
  }
  _syncToString() {
    this._el._className = Array.from(this._set).join(' ');
  }
  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._syncToString();
  }
  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._syncToString();
  }
  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) this._set.delete(name);
      else this._set.add(name);
    } else if (force) {
      this._set.add(name);
    } else {
      this._set.delete(name);
    }
    this._syncToString();
    return this._set.has(name);
  }
  contains(name) {
    return this._set.has(name);
  }
}

class MockElement {
  constructor(tag, ownerDocument) {
    this.tagName = String(tag || 'div').toUpperCase();
    this.ownerDocument = ownerDocument;
    this.nodeType = 1;
    this.id = '';
    this._className = '';
    this.classList = new MockClassList(this);
    this.style = {
      setProperty() {},
      removeProperty() {},
    };
    this.dataset = {};
    this._attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = '';
    this.type = '';
    this.textContent = '';
    this._innerHTML = '';
    this._listeners = new Map();
  }

  get className() {
    return this._className;
  }
  set className(val) {
    this._className = String(val || '');
    this.classList._syncFromString(this._className);
  }

  get childNodes() {
    return this.children;
  }

  get firstChild() {
    return this.children[0] || null;
  }

  get innerHTML() {
    return this._innerHTML;
  }
  set innerHTML(val) {
    this._innerHTML = String(val || '');
    if (this._innerHTML === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  setAttribute(name, value) {
    const k = String(name);
    const v = String(value);
    this._attrs.set(k, v);
    if (k === 'id') {
      this.id = v;
      if (this.ownerDocument) this.ownerDocument._indexTree(this);
    } else if (k === 'class') {
      this.className = v;
    } else if (k === 'disabled') {
      this.disabled = true;
    } else if (k === 'checked') {
      this.checked = true;
    } else if (k === 'value') {
      this.value = v;
    } else if (k === 'type') {
      this.type = v;
    } else if (k.startsWith('data-')) {
      const prop = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[prop] = v;
    }
  }

  getAttribute(name) {
    const k = String(name);
    if (k === 'id') return this.id || null;
    if (k === 'class') return this._className || null;
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }

  removeAttribute(name) {
    const k = String(name);
    this._attrs.delete(k);
    if (k === 'disabled') this.disabled = false;
    else if (k === 'checked') this.checked = false;
    else if (k.startsWith('data-')) {
      const prop = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      delete this.dataset[prop];
    }
  }

  appendChild(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
    return child;
  }

  prepend(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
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

  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }

  dispatchEvent(ev) {
    const event = {
      target: this,
      currentTarget: this,
      bubbles: false,
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      stopPropagation() {},
      ...ev,
    };
    let cur = this;
    while (cur) {
      event.currentTarget = cur;
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of Array.from(set)) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  click() {
    if (this.disabled) return;
    if (typeof this.onclick === 'function') this.onclick();
    this.dispatchEvent({ type: 'click', bubbles: true });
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
    const attrMatch = sel.match(/^\[([A-Za-z0-9_-]+)\]$/);
    if (attrMatch) {
      const walk = (node) => {
        if (node._attrs.has(attrMatch[1])) return node;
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

  querySelectorAll(sel) {
    const out = [];
    const attrMatch = sel.match(/^\[([A-Za-z0-9_-]+)\]$/);
    const tagMatch = sel.match(/^[a-zA-Z]+$/);
    const walk = (node) => {
      if (attrMatch && node._attrs.has(attrMatch[1])) out.push(node);
      else if (tagMatch && node.tagName === sel.toUpperCase()) out.push(node);
      for (const c of node.children) walk(c);
    };
    walk(this);
    return out;
  }

  get clientWidth() {
    return this.tagName === 'CANVAS' ? this._width : 360;
  }
  get clientHeight() {
    return this.tagName === 'CANVAS' ? this._height : 240;
  }
  getBoundingClientRect() {
    return {
      left: 0,
      top: 0,
      right: this.clientWidth,
      bottom: this.clientHeight,
      width: this.clientWidth,
      height: this.clientHeight,
      x: 0,
      y: 0,
    };
  }
}

class SoftwareCanvas extends MockElement {
  constructor(ownerDocument, width = 64, height = 64) {
    super('canvas', ownerDocument);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
    this._captured = new Set();
  }

  get width() {
    return this._width;
  }
  set width(val) {
    this._width = Math.max(1, Math.trunc(Number(val) || 0));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() {
    return this._height;
  }
  set height(val) {
    this._height = Math.max(1, Math.trunc(Number(val) || 0));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  getContext() {
    return this._ctx;
  }

  toDataURL(type = 'image/png') {
    const pngBytes = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:${type || 'image/png'};base64,${Buffer.from(pngBytes).toString('base64')}`;
  }

  toBlob(cb, type = 'image/png') {
    if (typeof cb !== 'function') return;
    const pngBytes = encodeRgbaPng(this._pixels, this._width, this._height);
    cb(new Blob([pngBytes], { type: type || 'image/png' }));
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
}

class MockDocument {
  constructor(defaultView) {
    this.defaultView = defaultView;
    this.nodeType = 9;
    this.hidden = false;
    this._idIndex = new Map();
    this._listeners = new Map();
    this.documentElement = new MockElement('html', this);
    this.head = new MockElement('head', this);
    this.body = new MockElement('body', this);
    this.documentElement.appendChild(this.head);
    this.documentElement.appendChild(this.body);
    this.activeElement = this.body;
    this.location = defaultView.location;
  }

  _indexTree(node) {
    if (node.id) this._idIndex.set(node.id, node);
    for (const c of node.children || []) this._indexTree(c);
  }

  createElement(tag) {
    const lower = String(tag || 'div').toLowerCase();
    if (lower === 'canvas') return new SoftwareCanvas(this, 64, 64);
    return new MockElement(lower, this);
  }

  createElementNS(_ns, tag) {
    return this.createElement(tag);
  }

  getElementById(id) {
    const cached = this._idIndex.get(id);
    if (cached && cached.id === id) return cached;
    return this.documentElement.querySelector(`#${id}`);
  }

  querySelector(sel) {
    return this.documentElement.querySelector(sel);
  }

  querySelectorAll(sel) {
    return this.documentElement.querySelectorAll(sel);
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }
}

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(String(k), String(v));
    },
    removeItem(k) {
      map.delete(String(k));
    },
    clear() {
      map.clear();
    },
  };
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
    queueMicrotask(() => {
      try {
        const img = decodeBase64ToImageObject(this._src);
        this.width = img.width;
        this.height = img.height;
        this.naturalWidth = img.naturalWidth;
        this.naturalHeight = img.naturalHeight;
        this._pixels = img._pixels;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    });
  }
}

function installGlobalBrowserHarness() {
  const mockWindow = {
    devicePixelRatio: 1,
    localStorage: createMemoryStorage(),
    sessionStorage: createMemoryStorage(),
    // Non-127.0.0.1 hostname keeps studioSession.js from starting background /studio/status polls
    location: {
      hostname: 'localhost',
      search: '',
      href: 'http://localhost:8080/',
      origin: 'http://localhost:8080',
    },
    fetch: globalThis.fetch,
    addEventListener() {},
    removeEventListener() {},
    requestAnimationFrame(fn) {
      fn(performance.now());
      return 1;
    },
    cancelAnimationFrame() {},
    matchMedia() {
      return { matches: false, addEventListener() {}, removeEventListener() {} };
    },
  };
  const mockDocument = new MockDocument(mockWindow);
  mockWindow.document = mockDocument;

  globalThis.window = mockWindow;
  globalThis.document = mockDocument;
  globalThis.Image = MockImage;
  globalThis.ImageData = SoftwareImageData;
  globalThis.requestAnimationFrame = mockWindow.requestAnimationFrame;
  globalThis.cancelAnimationFrame = mockWindow.cancelAnimationFrame;

  return { mockWindow, mockDocument };
}

installGlobalBrowserHarness();

// Import real AssetInk ES modules after headless DOM globals are installed
const { PaletteStore } = await import('../../web/src/canvas/paletteStore.js');
const { LayerStore } = await import('../../web/src/canvas/layerStore.js');
const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { HistoryManager } = await import('../../web/src/canvas/history.js');
const {
  GenerationSettingsStore,
  initEditorConnection,
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
} = await import('../../web/src/editor/index.js');
const {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} = await import('../../web/src/storage/projectLibraryStore.js');
const { serializeProject } = await import('../../web/src/storage/projectFormat.js');
const {
  ReferenceLatencyTracker,
  TELEMETRY_MODES,
  REFERENCE_MODES,
  TELEMETRY_OUTCOMES,
  classifyReferenceMode,
  computeReferenceKey,
  computeReferenceLatencySummary,
} = await import('../../web/src/editor/referenceTelemetry.js');

// =============================================================================
// 3. Live `server.gpu_server --backend stub` + Controlled Local HTTP Gate Proxy
// =============================================================================

function allocateFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function readHttpBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

/**
 * Launch a real `python3 -B -m server.gpu_server --backend stub` subprocess wrapped by
 * a real local Node HTTP gate/delay proxy on 127.0.0.1.
 *
 * The proxy forwards EVERY request to the real Python `gpu_server` (producing real RGBA PNGs,
 * `timings`, and `applied_settings`), records exact wire JSON payloads, and supports:
 * - Deterministic per-request gating (`holdGenerate(predicate)`) so an earlier slow request
 *   can finish AFTER a newer request has already returned HTTP 200 and displayed on canvas.
 * - Controlled artificial delay (`addDelayRule(predicate, delayMs)`) for cold/warm telemetry tests.
 */
async function startLiveStubServerWithProxy({ stubStepDelayMs = 0 } = {}) {
  const gpuPort = await allocateFreePort();
  const gpuBaseUrl = `http://127.0.0.1:${gpuPort}`;

  const proc = spawn(
    'python3',
    [
      '-B',
      '-m',
      'server.gpu_server',
      '--host',
      '127.0.0.1',
      '--port',
      String(gpuPort),
      '--backend',
      'stub',
      '--stub-step-delay-ms',
      String(stubStepDelayMs),
      '--quiet',
    ],
    {
      cwd: REPO_ROOT,
      stdio: ['ignore', 'pipe', 'pipe'],
    }
  );

  let stderrBuf = '';
  proc.stderr.on('data', (chunk) => {
    stderrBuf += chunk.toString('utf8');
  });

  let exitedEarly = false;
  let exitCode = null;
  proc.once('exit', (code) => {
    exitedEarly = true;
    exitCode = code;
  });

  // Poll /health until ready
  const deadline = Date.now() + 15000;
  let ready = false;
  while (Date.now() < deadline) {
    if (exitedEarly) {
      throw new Error(`gpu_server exited early (code=${exitCode}). stderr=${stderrBuf}`);
    }
    try {
      const res = await fetch(`${gpuBaseUrl}/health`);
      if (res.status === 200) {
        const data = await res.json();
        if (data.status === 'ready') {
          ready = true;
          break;
        }
      }
    } catch {
      // Server still binding
    }
    await new Promise((r) => setTimeout(r, 40));
  }
  if (!ready) {
    proc.kill('SIGKILL');
    throw new Error(`Timed out waiting for gpu_server --backend stub. stderr=${stderrBuf}`);
  }

  const wireGenerates = [];
  const wireCancels = [];
  const holdRules = [];
  const delayRules = [];
  const activeReleaseCallbacks = new Set();

  function holdGenerate(predicate) {
    let resolveArrived;
    const arrived = new Promise((resolve) => {
      resolveArrived = resolve;
    });
    let resolveRelease;
    const releasePromise = new Promise((resolve) => {
      resolveRelease = resolve;
    });
    const release = () => {
      activeReleaseCallbacks.delete(release);
      resolveRelease();
    };
    activeReleaseCallbacks.add(release);
    holdRules.push({
      predicate,
      matched: false,
      resolveArrived,
      releasePromise,
    });
    return { arrived, release };
  }

  function addDelayRule(predicate, delayMs) {
    delayRules.push({ predicate, delayMs: Math.max(0, Number(delayMs) || 0) });
  }

  function clearRules() {
    holdRules.length = 0;
    delayRules.length = 0;
  }

  const proxyServer = http.createServer(async (req, res) => {
    try {
      const reqBodyBuf = await readHttpBody(req);
      const upstreamUrl = `${gpuBaseUrl}${req.url}`;

      const fwdHeaders = {};
      for (const [k, v] of Object.entries(req.headers)) {
        const lk = k.toLowerCase();
        if (lk === 'host' || lk === 'connection' || lk === 'content-length') continue;
        if (v !== undefined) fwdHeaders[k] = v;
      }

      let parsedPayload = null;
      if (req.method === 'POST' && req.url === '/generate' && reqBodyBuf.length > 0) {
        try {
          parsedPayload = JSON.parse(reqBodyBuf.toString('utf8'));
        } catch {
          parsedPayload = null;
        }
      }

      // Match hold rule BEFORE awaiting upstream so order is deterministic
      let matchedHold = null;
      if (parsedPayload) {
        for (const rule of holdRules) {
          if (!rule.matched && rule.predicate(parsedPayload)) {
            rule.matched = true;
            matchedHold = rule;
            break;
          }
        }
      }

      const abortUpstream = new AbortController();
      req.on('aborted', () => abortUpstream.abort());
      res.on('close', () => {
        if (!res.writableEnded) abortUpstream.abort();
      });

      const upstreamRes = await fetch(upstreamUrl, {
        method: req.method,
        headers: fwdHeaders,
        body: req.method === 'POST' ? reqBodyBuf : undefined,
        signal: abortUpstream.signal,
      });

      const respBuf = Buffer.from(await upstreamRes.arrayBuffer());
      let parsedResp = null;
      try {
        parsedResp = JSON.parse(respBuf.toString('utf8'));
      } catch {
        parsedResp = null;
      }

      if (req.method === 'POST' && req.url === '/generate') {
        const entry = {
          requestId: parsedPayload ? parsedPayload.request_id : null,
          rawBodyText: reqBodyBuf.toString('utf8'),
          payload: parsedPayload,
          statusCode: upstreamRes.status,
          response: parsedResp,
        };
        wireGenerates.push(entry);

        if (matchedHold) {
          matchedHold.resolveArrived(entry);
          await Promise.race([
            matchedHold.releasePromise,
            new Promise((resolve) => {
              req.once('aborted', resolve);
              res.once('close', resolve);
            }),
          ]);
        }

        if (parsedPayload) {
          for (const rule of delayRules) {
            if (rule.predicate(parsedPayload) && rule.delayMs > 0) {
              await new Promise((r) => setTimeout(r, rule.delayMs));
              break;
            }
          }
        }
      } else if (req.method === 'POST' && req.url.startsWith('/jobs/') && req.url.endsWith('/cancel')) {
        wireCancels.push({
          path: req.url,
          statusCode: upstreamRes.status,
          response: parsedResp,
        });
      }

      if (res.writableEnded || res.destroyed) return;

      const outHeaders = {
        'Content-Type': upstreamRes.headers.get('content-type') || 'application/json; charset=utf-8',
        'Content-Length': String(respBuf.length),
        'Cache-Control': 'no-store',
        'Access-Control-Allow-Origin': req.headers.origin || '*',
      };
      res.writeHead(upstreamRes.status, outHeaders);
      res.end(respBuf);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        if (!res.writableEnded && !res.destroyed) res.destroy();
        return;
      }
      if (!res.writableEnded && !res.destroyed) {
        const msg = JSON.stringify({ error_code: 'PROXY_ERROR', message: String(err) });
        res.writeHead(502, {
          'Content-Type': 'application/json; charset=utf-8',
          'Content-Length': String(Buffer.byteLength(msg)),
        });
        res.end(msg);
      }
    }
  });

  const proxyPort = await new Promise((resolve, reject) => {
    proxyServer.on('error', reject);
    proxyServer.listen(0, '127.0.0.1', () => {
      const addr = proxyServer.address();
      resolve(typeof addr === 'object' && addr ? addr.port : 0);
    });
  });

  const proxyUrl = `http://127.0.0.1:${proxyPort}`;

  const onProcessExit = () => {
    if (proc.exitCode === null && proc.signalCode === null) {
      try {
        proc.kill('SIGKILL');
      } catch {
        // Ignore
      }
    }
  };
  process.once('exit', onProcessExit);

  async function stop() {
    process.removeListener('exit', onProcessExit);
    for (const rel of Array.from(activeReleaseCallbacks)) {
      rel();
    }
    activeReleaseCallbacks.clear();

    await new Promise((resolve) => {
      if (typeof proxyServer.closeAllConnections === 'function') {
        proxyServer.closeAllConnections();
      }
      proxyServer.close(() => resolve());
    });

    if (proc.exitCode === null && proc.signalCode === null) {
      proc.kill('SIGTERM');
      await new Promise((resolve) => {
        const killTimer = setTimeout(() => {
          try {
            proc.kill('SIGKILL');
          } catch {
            // Ignore
          }
          resolve();
        }, 2500);
        proc.once('exit', () => {
          clearTimeout(killTimer);
          resolve();
        });
      });
    }
    assert.ok(
      proc.exitCode !== null || proc.signalCode !== null,
      'gpu_server subprocess must be cleanly terminated with 0 leaked processes'
    );
    if (typeof proc.pid === 'number') {
      let alive = true;
      try {
        process.kill(proc.pid, 0);
      } catch (err) {
        if (err && err.code === 'ESRCH') alive = false;
      }
      assert.equal(alive, false, `gpu_server PID ${proc.pid} must not survive teardown`);
    }
  }

  return {
    gpuBaseUrl,
    proxyUrl,
    wireGenerates,
    wireCancels,
    holdGenerate,
    addDelayRule,
    clearRules,
    stop,
  };
}

// =============================================================================
// 4. Real Editor Stack Builder (`CanvasEngine`, `GenerationSettingsStore`,
//    `initEditorConnection` + `ConnectionPanel`, `ReferenceLatencyTracker`)
// =============================================================================

function createRealEditorStack({
  width = 64,
  height = 64,
  nowMs = () => performance.now(),
  autoStartAutoPreview = false,
  projectSessionCoordinator = null,
} = {}) {
  const { mockDocument } = installGlobalBrowserHarness();

  const viewportElement = mockDocument.createElement('div');
  const displayCanvas = mockDocument.createElement('canvas');
  displayCanvas.width = width;
  displayCanvas.height = height;
  viewportElement.appendChild(displayCanvas);
  mockDocument.body.appendChild(viewportElement);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width,
    height,
  });
  const { layerStore, paletteStore, history } = engine;
  paletteStore.setGlobalPrompt('clean stylized game prop asset, crisp shading');
  paletteStore.setNegativePrompt('blurry, watermark');

  const panelSlots = new Map();
  const app = {
    engine,
    layerStore,
    paletteStore,
    history,
    projectSession: projectSessionCoordinator,
    registerPanel(slot, el) {
      panelSlots.set(slot, el);
      mockDocument.body.appendChild(el);
    },
    setStudioTab() {},
  };

  const generationSettings = new GenerationSettingsStore();

  const decodePng = async (b64) => decodeBase64ToImageObject(b64);
  const decodePngToCanvas = async (b64) => {
    const img = decodeBase64ToImageObject(b64);
    const canvas = new SoftwareCanvas(mockDocument, img.width, img.height);
    canvas._pixels.set(img._pixels);
    return canvas;
  };

  const editor = initEditorConnection(app, {
    root: mockDocument,
    generationSettings,
    storage: createMemoryStorage(),
    autoStartAutoPreview,
    nowMs,
    decodePng,
    decodePngToCanvas,
    projectSessionCoordinator,
  });

  const tracker = new ReferenceLatencyTracker({ nowMs });
  const detachTracker = tracker.attach({
    layerStore,
    paletteStore,
    connectionManager: editor.manager,
    autoPreview: editor.autoPreview,
    manualFinish: editor.manualFinish,
    projectCoordinator: projectSessionCoordinator,
  });

  async function connectTo(serverUrl) {
    const profile = editor.manager.registerServer({
      name: 'Live Stub Proxy',
      url: serverUrl,
      kindHint: 'gpu',
      select: true,
    });
    const res = await editor.manager.connect();
    assert.equal(res.ok, true, `Failed to connect to ${serverUrl}: ${JSON.stringify(res)}`);
    assert.equal(editor.manager.isGeneratable(), true);
    return profile;
  }

  function paintMaterialRect(layerId, materialId, x, y, w, h, colorOverride = null) {
    const layer = layerStore.getLayer(layerId);
    const mat = paletteStore.getMaterial(materialId);
    assert.ok(layer && mat, `Expected valid layer=${layerId} and material=${materialId}`);
    layer.drawingCtx.fillStyle = colorOverride || mat.color;
    layer.drawingCtx.fillRect(x, y, w, h);
    for (let py = y; py < y + h; py += 1) {
      for (let px = x; px < x + w; px += 1) {
        layer.semanticMask.set(px, py, mat.maskIndex);
      }
    }
    layerStore.incrementEditRevision(layer.id);
    return layer.editRevision;
  }

  function destroy() {
    detachTracker();
    editor.destroy();
  }

  return {
    app,
    mockDocument,
    panelSlots,
    paletteStore,
    layerStore,
    engine,
    generationSettings,
    editor,
    manager: editor.manager,
    autoPreview: editor.autoPreview,
    manualFinish: editor.manualFinish,
    panels: editor.panels,
    tracker,
    connectTo,
    paintMaterialRect,
    destroy,
  };
}

function pixelsEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function readRegionPixels(rgba, width, x0, y0, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let row = 0; row < h; row += 1) {
    const srcOff = ((y0 + row) * width + x0) * 4;
    out.set(rgba.subarray(srcOff, srcOff + w * 4), row * w * 4);
  }
  return out;
}

// =============================================================================
// TEST 1: Pure Unit Tests for `ReferenceLatencyTracker` Clock Isolation & Stats
// =============================================================================

test('ReferenceLatencyTracker strictly separates queueWaitBeforeSendMs (5s wait), sendToDisplayMs, editToDisplayMs, and correlates server timings by request_id', () => {
  let clock = 1000;
  const tracker = new ReferenceLatencyTracker({ nowMs: () => clock });

  // Stroke edit at t=1000ms, 5s auto-preview wait until t=6000ms, receive at t=7200ms, display at t=7250ms
  tracker.recordEdit({
    layerId: 'layer-1',
    editRevision: 1,
    referenceMode: REFERENCE_MODES.MATERIAL,
    referenceKey: 'mat:wood=refA',
  });
  clock = 6000;
  tracker.recordSend({
    requestId: 'req-cold-mat-1',
    mode: TELEMETRY_MODES.PREVIEW,
    layerId: 'layer-1',
    editRevision: 1,
    referenceMode: REFERENCE_MODES.MATERIAL,
    referenceKey: 'mat:wood=refA',
  });
  clock = 7200;
  tracker.recordReceive('req-cold-mat-1', {
    serverTimings: {
      queue_ms: 0.4,
      preprocess_ms: 12.2,
      gpu_ms: 1090.5,
      encode_ms: 42.1,
      total_ms: 1145.2,
      adapter_load_ms: 18500.0,
      embed_cache_hit: false,
    },
  });
  clock = 7250;
  const rec = tracker.recordDisplay('req-cold-mat-1');

  assert.equal(rec.editAtMs, 1000);
  assert.equal(rec.sendAtMs, 6000);
  assert.equal(rec.receiveAtMs, 7200);
  assert.equal(rec.displayAtMs, 7250);
  assert.equal(rec.queueWaitBeforeSendMs, 5000);
  assert.equal(rec.sendToReceiveMs, 1200);
  assert.equal(rec.receiveToDisplayMs, 50);
  assert.equal(rec.sendToDisplayMs, 1250);
  assert.equal(rec.editToDisplayMs, 6250);
  assert.equal(rec.queueWaitBeforeSendMs + rec.sendToDisplayMs, rec.editToDisplayMs);
  assert.equal(rec.superseded, false);
  assert.equal(rec.outcome, TELEMETRY_OUTCOMES.APPLIED);
  assert.equal(rec.serverTimings.gpu_ms, 1090.5);
  assert.equal(rec.serverTimings.adapter_load_ms, 18500);
  assert.equal(rec.serverTimings.embed_cache_hit, false);

  // Batch server-log correlation by request_id
  clock = 10000;
  tracker.recordSend({
    requestId: 'req-log-corr-2',
    mode: TELEMETRY_MODES.PREVIEW,
    referenceMode: REFERENCE_MODES.NONE,
    editAtMs: 9000,
    sendAtMs: 10000,
  });
  tracker.recordDisplay('req-log-corr-2', { receiveAtMs: 11050, displayAtMs: 11100 });

  const corr = tracker.correlateServerLogEntries([
    {
      request_id: 'req-log-corr-2',
      timings: { queue_ms: 0.2, preprocess_ms: 8.1, gpu_ms: 980.0, encode_ms: 35.0, total_ms: 1023.3 },
    },
    {
      request_id: 'req-unknown-999',
      timings: { total_ms: 999 },
    },
  ]);
  assert.equal(corr.matchedCount, 1);
  assert.deepEqual(corr.matchedRequestIds, ['req-log-corr-2']);
  assert.deepEqual(corr.unmatchedRequestIds, ['req-unknown-999']);
  assert.equal(tracker.getRecord('req-log-corr-2').serverTimings.total_ms, 1023.3);

  // Payload classification helper
  assert.equal(classifyReferenceMode({}), REFERENCE_MODES.NONE);
  assert.equal(
    classifyReferenceMode({ reference_image: { image_png_base64: REF_A_PNG, mode: 'style', weight: 0.6 } }),
    REFERENCE_MODES.GLOBAL
  );
  assert.equal(
    classifyReferenceMode({
      materials: [{ id: 'mat_wood', reference: { image_png_base64: REF_A_PNG, mode: 'texture', weight: 0.7 } }],
    }),
    REFERENCE_MODES.MATERIAL
  );
  assert.equal(
    classifyReferenceMode({
      materials: [
        { id: 'mat_wood', reference: { image_png_base64: REF_A_PNG, mode: 'texture', weight: 0.7 } },
        { id: 'mat_metal', reference: { image_png_base64: REF_B_PNG, mode: 'style', weight: 0.5 } },
      ],
    }),
    REFERENCE_MODES.MULTI_MATERIAL
  );

  // Replacing Ref A -> Ref B changes computeReferenceKey without embedding raw Base64
  const keyA = computeReferenceKey({ reference_image: { image_png_base64: REF_A_PNG, mode: 'style', weight: 0.6 } });
  const keyB = computeReferenceKey({ reference_image: { image_png_base64: REF_B_PNG, mode: 'style', weight: 0.6 } });
  assert.notEqual(keyA, keyB);
  assert.equal(keyA.includes(REF_A_PNG), false);
});

test('ReferenceLatencyTracker computes first, warmMedian, warmMax, warmP95, deltaVsNoRef separated by auto-preview vs manual finish, excluding superseded runs', () => {
  const tracker = new ReferenceLatencyTracker({ nowMs: () => 0 });

  function addRun({ id, mode, refMode, refKey = null, waitMs, sendToDispMs, srvTotalMs, srvGpuMs, superseded = false }) {
    const editAt = 10000;
    const sendAt = editAt + waitMs;
    const recvAt = sendAt + sendToDispMs - 20;
    const dispAt = sendAt + sendToDispMs;
    tracker.recordSend({
      requestId: id,
      mode,
      referenceMode: refMode,
      referenceKey: refKey,
      editAtMs: editAt,
      sendAtMs: sendAt,
    });
    if (superseded) {
      tracker.markSuperseded(id, {
        reason: 'stale_revision',
        receiveAtMs: recvAt,
        serverTimings: { total_ms: srvTotalMs, gpu_ms: srvGpuMs },
      });
    } else {
      tracker.recordDisplay(id, {
        receiveAtMs: recvAt,
        displayAtMs: dispAt,
        serverTimings: { total_ms: srvTotalMs, gpu_ms: srvGpuMs },
      });
    }
  }

  // Auto-preview `none` baseline: first=1600, warm=[1400, 1500, 1600] -> warmMedian=1500, warmMax=1600
  addRun({ id: 'ap-none-0', mode: 'preview', refMode: 'none', waitMs: 5000, sendToDispMs: 1600, srvTotalMs: 1520, srvGpuMs: 1080 });
  addRun({ id: 'ap-none-1', mode: 'preview', refMode: 'none', waitMs: 4800, sendToDispMs: 1400, srvTotalMs: 1320, srvGpuMs: 1060 });
  addRun({ id: 'ap-none-2', mode: 'preview', refMode: 'none', waitMs: 5000, sendToDispMs: 1500, srvTotalMs: 1420, srvGpuMs: 1070 });
  addRun({ id: 'ap-none-3', mode: 'preview', refMode: 'none', waitMs: 5000, sendToDispMs: 1600, srvTotalMs: 1510, srvGpuMs: 1090 });

  // Auto-preview `material`: first=8500, warm=[2000, 2200, 2400, 3000], PLUS one huge superseded 31600ms stale response!
  addRun({ id: 'ap-mat-cold', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 8500, srvTotalMs: 8400, srvGpuMs: 1179 });
  addRun({ id: 'ap-mat-stale', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 31600, srvTotalMs: 31500, srvGpuMs: 1179, superseded: true });
  addRun({ id: 'ap-mat-w1', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 2000, srvTotalMs: 1900, srvGpuMs: 1134 });
  addRun({ id: 'ap-mat-w2', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 2200, srvTotalMs: 2100, srvGpuMs: 1135 });
  addRun({ id: 'ap-mat-w3', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 2400, srvTotalMs: 2300, srvGpuMs: 1136 });
  addRun({ id: 'ap-mat-w4', mode: 'preview', refMode: 'material', refKey: 'refA', waitMs: 5000, sendToDispMs: 3000, srvTotalMs: 2900, srvGpuMs: 1138 });

  // Manual finish (strictly separate from auto-preview!): none warmMedian=4000, material warmMedian=4600 -> deltaVsNoRef=+600
  addRun({ id: 'mf-none-0', mode: 'finish', refMode: 'none', waitMs: 0, sendToDispMs: 4200, srvTotalMs: 4100, srvGpuMs: 3800 });
  addRun({ id: 'mf-none-1', mode: 'finish', refMode: 'none', waitMs: 0, sendToDispMs: 3900, srvTotalMs: 3800, srvGpuMs: 3500 });
  addRun({ id: 'mf-none-2', mode: 'finish', refMode: 'none', waitMs: 0, sendToDispMs: 4100, srvTotalMs: 4000, srvGpuMs: 3700 });

  addRun({ id: 'mf-mat-0', mode: 'finish', refMode: 'material', refKey: 'refA', waitMs: 0, sendToDispMs: 9200, srvTotalMs: 9100, srvGpuMs: 4000 });
  addRun({ id: 'mf-mat-1', mode: 'finish', refMode: 'material', refKey: 'refA', waitMs: 0, sendToDispMs: 4500, srvTotalMs: 4400, srvGpuMs: 3900 });
  addRun({ id: 'mf-mat-2', mode: 'finish', refMode: 'material', refKey: 'refA', waitMs: 0, sendToDispMs: 4700, srvTotalMs: 4600, srvGpuMs: 4050 });

  // Stream preview mode (`stream_preview`) strictly separated from preview & finish
  addRun({ id: 'sp-none-0', mode: 'stream_preview', refMode: 'none', waitMs: 12, sendToDispMs: 320, srvTotalMs: 280, srvGpuMs: 240 });
  addRun({ id: 'sp-none-1', mode: 'stream_preview', refMode: 'none', waitMs: 8, sendToDispMs: 250, srvTotalMs: 210, srvGpuMs: 180 });
  addRun({ id: 'sp-none-2', mode: 'stream_preview', refMode: 'none', waitMs: 10, sendToDispMs: 270, srvTotalMs: 230, srvGpuMs: 195 });

  // Replacing referenceKey (`refA` -> `refB`) inside `global` isolates the new cold spike from warmMedian
  addRun({ id: 'ap-glob-a0', mode: 'preview', refMode: 'global', refKey: 'refA', waitMs: 5000, sendToDispMs: 7000, srvTotalMs: 6900, srvGpuMs: 1150 });
  addRun({ id: 'ap-glob-a1', mode: 'preview', refMode: 'global', refKey: 'refA', waitMs: 5000, sendToDispMs: 1800, srvTotalMs: 1700, srvGpuMs: 1110 });
  addRun({ id: 'ap-glob-b0', mode: 'preview', refMode: 'global', refKey: 'refB', waitMs: 5000, sendToDispMs: 6800, srvTotalMs: 6700, srvGpuMs: 1140 });
  addRun({ id: 'ap-glob-b1', mode: 'preview', refMode: 'global', refKey: 'refB', waitMs: 5000, sendToDispMs: 1900, srvTotalMs: 1800, srvGpuMs: 1120 });

  const summary = tracker.getSummary();

  // Auto-preview stats
  assert.equal(summary.autoPreview.counts.applied, 13);
  assert.equal(summary.autoPreview.counts.superseded, 1);

  const apGlob = summary.autoPreview.byReferenceMode.global;
  assert.equal(apGlob.first, 7000);
  assert.equal(apGlob.sendToDisplayMs.coldCount, 2); // refA cold + refB cold both isolated!
  assert.equal(apGlob.warmMedian, 1850); // median of [1800, 1900] (not polluted by 6800ms refB cold spike)
  assert.equal(apGlob.deltaVsNoRef, 350); // 1850 - 1500

  // Stream preview stats strictly isolated
  assert.equal(summary.streamPreview.counts.applied, 3);
  assert.equal(summary.streamPreview.byReferenceMode.none.first, 320);
  assert.equal(summary.streamPreview.byReferenceMode.none.warmMedian, 260);

  const apNone = summary.autoPreview.byReferenceMode.none;
  assert.equal(apNone.first, 1600);
  assert.equal(apNone.warmMedian, 1500);
  assert.equal(apNone.warmMax, 1600);
  assert.equal(apNone.deltaVsNoRef, 0);

  const apMat = summary.autoPreview.byReferenceMode.material;
  assert.equal(apMat.counts.applied, 5);
  assert.equal(apMat.counts.superseded, 1);
  assert.equal(apMat.first, 8500);
  assert.equal(apMat.warmMedian, 2300); // median of [2000, 2200, 2400, 3000]
  assert.equal(apMat.warmMax, 3000);    // 31600 superseded response MUST NOT pollute warmMax!
  assert.equal(apMat.warmP95, 2910);    // 95th percentile of [2000, 2200, 2400, 3000]
  assert.equal(apMat.deltaVsNoRef, 800); // 2300 - 1500
  assert.equal(apMat.firstDeltaVsNoRef, 6900); // 8500 - 1600
  assert.equal(apMat.meetsWarmTargetUnder5s, true);
  assert.equal(apMat.queueWaitBeforeSendMs.warmMedian, 5000);
  assert.equal(apMat.editToDisplayMs.warmMedian, 7300); // 5000 wait + 2300 send->display

  // Manual finish stats strictly isolated from auto-preview!
  assert.equal(summary.manualFinish.counts.applied, 6);
  const mfNone = summary.manualFinish.byReferenceMode.none;
  const mfMat = summary.manualFinish.byReferenceMode.material;
  assert.equal(mfNone.warmMedian, 4000);
  assert.equal(mfMat.first, 9200);
  assert.equal(mfMat.warmMedian, 4600);
  assert.equal(mfMat.warmMax, 4700);
  assert.equal(mfMat.deltaVsNoRef, 600); // 4600 - 4000 (NOT compared against autoPreview 1500!)
  assert.equal(mfMat.queueWaitBeforeSendMs.warmMedian, 0);

  // Markdown report & JSON export are 100% English and pure
  const md = tracker.formatMarkdownReport();
  assert.match(md, /Reference Latency Telemetry Report \(Issue #149\)/);
  assert.match(md, /`auto_preview`/);
  assert.match(md, /`manual_finish`/);
  assert.match(md, /ap-mat-stale/);
  assert.equal(/[\u3000-\u9FFF\uFF00-\uFFEF]/.test(md), false, 'Markdown report must be 100% English');
  assert.deepEqual(computeReferenceLatencySummary(tracker.getRecords()), summary);
});

// =============================================================================
// TEST 2: Live-HTTP True Out-Of-Order Race — Slow Reference Response Never
//         Overwrites Newer Stroke or Reference Removal
// =============================================================================

test('Live HTTP E2E: stale slow response (req-slow-ref) finishing AFTER newer stroke (req-newer-stroke) or reference removal never overwrites canvas preview and records superseded=true', async () => {
  const srv = await startLiveStubServerWithProxy({ stubStepDelayMs: 0 });
  let stack = null;

  try {
    stack = createRealEditorStack();
    await stack.connectTo(srv.proxyUrl);
    const layer = stack.layerStore.getActiveLayer();

    // Verify ConnectionPanel mounted cleanly & reflects connected server state
    const statusText = stack.mockDocument.getElementById('editor-topbar-status-text');
    assert.ok(statusText, 'ConnectionPanel must mount #editor-topbar-status-text');
    assert.match(statusText.textContent, /No AI|Connected/);

    // --- Part A: True Out-Of-Order Concurrent Race (req-slow-ref held while req-newer-stroke completes & renders FIRST) ---
    stack.paintMaterialRect(layer.id, 'mat_wood', 6, 8, 28, 40);
    const refRes = stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.9,
    });
    assert.equal(refRes.ok, true);

    // Deterministic request IDs so the proxy holds `req-slow-ref` while `req-newer-stroke` flies through
    const idQueue = ['req-slow-ref', 'req-newer-stroke'];
    stack.autoPreview._requestIdFactory = () => idQueue.shift() || 'req-extra';
    stack.manager._requestIdFactory = () => idQueue.shift() || 'req-extra-mgr';

    const slowGate = srv.holdGenerate((payload) => payload.request_id === 'req-slow-ref');

    // Dispatch Request #1 (slow cold reference load on rev 1)
    const tick1 = stack.autoPreview.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 1);
    assert.equal(tick1.dispatched[0].requestId, 'req-slow-ref');

    // Wait until real gpu_server has processed req-slow-ref and proxy is holding its HTTP 200 response
    const slowWire = await slowGate.arrived;
    assert.equal(slowWire.statusCode, 200);
    assert.equal(slowWire.response.applied_settings.reference_image_applied, true);
    assert.equal(slowWire.response.applied_settings.per_material_reference_count, 1);

    // While req-slow-ref is STILL in-flight, user draws Stroke #2 (rev 2) AND clears Reference A!
    stack.paletteStore.clearMaterialReference('mat_wood');
    stack.paintMaterialRect(layer.id, 'mat_metal', 34, 8, 24, 40);
    assert.equal(layer.editRevision, 2);

    // Snapshot original artwork before previews apply
    const originalDrawingCopy = new Uint8ClampedArray(layer.drawingCanvas._pixels);

    // Request #2 (newer stroke, rev 2, no reference) returns IMMEDIATELY from live gpu_server and renders!
    const newerRes = await stack.manager.sendTestSketch({ layerId: layer.id, mode: 'preview' });
    assert.equal(newerRes.status, 'completed');
    assert.equal(newerRes.requestId, 'req-newer-stroke');
    assert.equal(newerRes.data.applied_settings.reference_image_applied, false);

    // Apply newer preview onto layer preview slot too so we verify both overlay & layer preview stay untouched
    const newerImg = decodeBase64ToImageObject(newerRes.data.image_png_base64);
    const applyNewer = stack.engine.applyLayerPreview(layer.id, layer.editRevision, newerImg, {
      documentEpoch: stack.layerStore.documentEpoch,
      requestId: 'req-newer-stroke',
    });
    assert.equal(applyNewer.accepted, true);
    assert.equal(layer.previewRequestId, 'req-newer-stroke');

    const expectedNewerOverlayPixels = new Uint8ClampedArray(stack.manager.lastPreview.previewCanvas._pixels);
    const expectedNewerLayerPixels = new Uint8ClampedArray(layer.previewCanvas._pixels);
    const slowResponsePixels = decodeBase64ToImageObject(slowWire.response.image_png_base64)._pixels;
    assert.equal(
      pixelsEqual(expectedNewerLayerPixels, slowResponsePixels),
      false,
      'Slow Ref-A rev-1 output and newer Ref-free rev-2 output must be visually distinct'
    );

    // NOW release the delayed HTTP 200 response for `req-slow-ref` AFTER `req-newer-stroke` already displayed!
    slowGate.release();
    const [slowOutcome] = await Promise.all(tick1.promises);

    assert.equal(slowOutcome.outcome, 'discarded_stale');
    assert.equal(slowOutcome.reason, 'stale_revision');

    // Canvas preview MUST still display ONLY `req-newer-stroke` bit-for-bit!
    assert.equal(layer.previewRequestId, 'req-newer-stroke');
    assert.equal(stack.manager.lastPreview.requestId, 'req-newer-stroke');
    assert.equal(pixelsEqual(layer.previewCanvas._pixels, expectedNewerLayerPixels), true);
    assert.equal(pixelsEqual(stack.manager.lastPreview.previewCanvas._pixels, expectedNewerOverlayPixels), true);
    assert.equal(pixelsEqual(layer.drawingCanvas._pixels, originalDrawingCopy), true, 'Original drawing must remain untouched');

    // Telemetry must mark `req-slow-ref` as superseded=true (while still correlating server timings!)
    // and `req-newer-stroke` as applied & non-superseded!
    const slowTelemetry = stack.tracker.getRecord('req-slow-ref');
    const newerTelemetry = stack.tracker.getRecord('req-newer-stroke');
    assert.ok(slowTelemetry && newerTelemetry);
    assert.equal(slowTelemetry.superseded, true);
    assert.equal(slowTelemetry.outcome, TELEMETRY_OUTCOMES.SUPERSEDED);
    assert.equal(slowTelemetry.displayAtMs, null);
    assert.equal(slowTelemetry.sendToDisplayMs, null);
    assert.equal(slowTelemetry.referenceMode, REFERENCE_MODES.MATERIAL);
    assert.ok(slowTelemetry.serverTimings && Number.isFinite(slowTelemetry.serverTimings.total_ms));

    assert.equal(newerTelemetry.superseded, false);
    assert.equal(newerTelemetry.outcome, TELEMETRY_OUTCOMES.APPLIED);
    assert.equal(newerTelemetry.referenceMode, REFERENCE_MODES.NONE);
    assert.ok(Number.isFinite(newerTelemetry.sendToDisplayMs) && newerTelemetry.sendToDisplayMs >= 0);
    assert.ok(Number.isFinite(newerTelemetry.editToDisplayMs) && newerTelemetry.editToDisplayMs >= newerTelemetry.sendToDisplayMs);
    assert.ok(newerTelemetry.serverTimings && Number.isFinite(newerTelemetry.serverTimings.total_ms));

    // --- Part B: Same-Revision Reference Removal Race on AutoPreviewScheduler ---
    // First apply a baseline preview WITH Reference A so `lastCompletedKey` has Ref A active,
    // then start a slow Ref-B replacement and CLEAR the reference mid-flight (same editRevision === 2!).
    stack.autoPreview.markLoadedClean();
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.85,
    });
    const idQueueB = ['req-applied-ref-a', 'req-slow-same-rev-ref', 'req-followup-no-ref'];
    stack.autoPreview._requestIdFactory = () => idQueueB.shift() || 'req-extra-b';

    const tickRefA = stack.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickRefA.dispatched.length, 1);
    const [refAOut] = await Promise.all(tickRefA.promises);
    assert.equal(refAOut.outcome, 'applied');
    assert.equal(layer.previewRequestId, 'req-applied-ref-a');

    // Now replace Ref A -> Ref B and hold `req-slow-same-rev-ref` at the proxy
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_B_PNG,
      mode: 'texture',
      weight: 0.85,
    });
    const sameRevGate = srv.holdGenerate((p) => p.request_id === 'req-slow-same-rev-ref');

    const tickB = stack.autoPreview.tick({ reason: 'interval' });
    assert.equal(tickB.dispatched.length, 1);
    assert.equal(tickB.dispatched[0].requestId, 'req-slow-same-rev-ref');
    await sameRevGate.arrived;

    // Clear reference WITHOUT bumping editRevision (same editRevision === 2, changed settingsFingerprint!)
    stack.paletteStore.clearMaterialReference('mat_wood');
    assert.equal(layer.editRevision, 2);

    // Release slow Ref-B response -> AutoPreviewScheduler MUST reject it with `stale_settings`
    // and automatically dispatch coalesced follow-up `req-followup-no-ref` with ZERO reference!
    sameRevGate.release();
    const [sameRevOutcome] = await Promise.all(tickB.promises);
    assert.equal(sameRevOutcome.outcome, 'discarded_stale');
    assert.equal(sameRevOutcome.reason, 'stale_settings');

    // Wait for coalesced follow-up `req-followup-no-ref` to settle and apply
    const deadline = Date.now() + 5000;
    while (layer.previewRequestId !== 'req-followup-no-ref' && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 20));
    }
    assert.equal(layer.previewRequestId, 'req-followup-no-ref');

    const followupWire = srv.wireGenerates.find((w) => w.requestId === 'req-followup-no-ref');
    assert.ok(followupWire, 'Coalesced follow-up request must have been sent over live HTTP');
    assert.equal(followupWire.rawBodyText.includes(REF_A_PNG), false, 'Cleared Ref A bytes must NOT leak into follow-up');
    assert.equal(followupWire.rawBodyText.includes(REF_B_PNG), false, 'Superseded Ref B bytes must NOT leak into follow-up');
    assert.equal(followupWire.response.applied_settings.reference_image_applied, false);

    assert.equal(stack.tracker.getRecord('req-slow-same-rev-ref').superseded, true);
    assert.equal(stack.tracker.getRecord('req-followup-no-ref').superseded, false);
    assert.equal(stack.tracker.getRecord('req-followup-no-ref').outcome, TELEMETRY_OUTCOMES.APPLIED);

    // --- Part C: Stale Slow Manual Finish Refuses Confirmation & Marks Superseded ---
    stack.paletteStore.setReferenceImage({ image_png_base64: REF_A_PNG, mode: 'style', weight: 0.75 });
    const mfIds = ['req-slow-finish-ref'];
    stack.manualFinish._requestIdFactory = () => mfIds.shift() || 'req-mf-extra';
    const slowFinishGate = srv.holdGenerate((p) => p.request_id === 'req-slow-finish-ref');
    const slowFinishPromise = stack.manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
    await slowFinishGate.arrived;

    // User draws a newer stroke while manual finish is still in-flight!
    stack.paintMaterialRect(layer.id, 'mat_metal', 10, 48, 20, 10);
    const rev3Pixels = new Uint8ClampedArray(layer.drawingCanvas._pixels);
    slowFinishGate.release();

    const slowFinishRes = await slowFinishPromise;
    assert.equal(slowFinishRes.status, 'stale_candidate');
    assert.equal(slowFinishRes.reason, 'stale_revision');
    assert.equal(stack.manualFinish.canConfirm(), false);
    const confirmAttempt = stack.manualFinish.confirmCandidate();
    assert.equal(confirmAttempt.ok, false);
    assert.equal(pixelsEqual(layer.drawingCanvas._pixels, rev3Pixels), true);
    assert.equal(stack.tracker.getRecord('req-slow-finish-ref').superseded, true);
    assert.equal(stack.tracker.getRecord('req-slow-finish-ref').mode, TELEMETRY_MODES.FINISH);
  } finally {
    if (stack) stack.destroy();
    await srv.stop();
  }
});

// =============================================================================
// TEST 3: Live-HTTP Zero Residual Reference After Replace (A -> B) & Clear
//         (Global, Single Material, & Multi-Material + 0 Bleed)
// =============================================================================

test('Live HTTP E2E: replacing reference A -> B and clearing global / per-material / multi-material references leaks zero old bytes/tags and matches baseline pixels', async () => {
  const srv = await startLiveStubServerWithProxy({ stubStepDelayMs: 0 });
  let stack = null;

  try {
    stack = createRealEditorStack();
    await stack.connectTo(srv.proxyUrl);
    const layer = stack.layerStore.getActiveLayer();

    // Paint two disjoint regions: Wood (left x=4..27) and Metal (right x=36..59)
    stack.paintMaterialRect(layer.id, 'mat_wood', 4, 8, 24, 48);
    stack.paintMaterialRect(layer.id, 'mat_metal', 36, 8, 24, 48);

    const runPreview = async () => {
      const tick = stack.autoPreview.tick({ reason: 'interval' });
      assert.equal(tick.dispatched.length, 1, 'Expected exactly 1 auto-preview dispatch');
      const [res] = await Promise.all(tick.promises);
      assert.equal(res.outcome, 'applied');
      const wire = srv.wireGenerates.find((w) => w.requestId === res.requestId);
      assert.ok(wire && wire.statusCode === 200);
      return {
        requestId: res.requestId,
        wire,
        previewPixels: new Uint8ClampedArray(layer.previewCanvas._pixels),
      };
    };

    // 1. Reference-free baseline
    const baseRun = await runPreview();
    assert.equal(baseRun.wire.payload.reference_image, undefined);
    for (const m of baseRun.wire.payload.materials) {
      assert.equal(m.reference, undefined);
      assert.equal(m.reference_image, undefined);
    }
    assert.equal(baseRun.wire.response.applied_settings.reference_image_applied, false);
    assert.equal(stack.tracker.getRecord(baseRun.requestId).referenceMode, REFERENCE_MODES.NONE);

    // 2. Global Reference A -> Replace with Global Reference B -> Clear Global Reference
    stack.paletteStore.setReferenceImage({ image_png_base64: REF_A_PNG, mode: 'style', weight: 0.8 });
    const globalA = await runPreview();
    assert.equal(globalA.wire.payload.reference_image.image_png_base64, REF_A_PNG);
    assert.equal(globalA.wire.response.applied_settings.global_reference_applied, true);
    assert.equal(stack.tracker.getRecord(globalA.requestId).referenceMode, REFERENCE_MODES.GLOBAL);
    assert.equal(pixelsEqual(globalA.previewPixels, baseRun.previewPixels), false);

    stack.paletteStore.setReferenceImage({ image_png_base64: REF_B_PNG, mode: 'style', weight: 0.8 });
    const globalB = await runPreview();
    assert.equal(globalB.wire.payload.reference_image.image_png_base64, REF_B_PNG);
    assert.equal(globalB.wire.rawBodyText.includes(REF_A_PNG), false, 'Replaced Global Ref A must not remain in wire payload');
    assert.equal(pixelsEqual(globalB.previewPixels, globalA.previewPixels), false);

    stack.paletteStore.setReferenceImage(null);
    const globalCleared = await runPreview();
    assert.equal(globalCleared.wire.payload.reference_image, undefined);
    assert.equal(globalCleared.wire.rawBodyText.includes(REF_A_PNG), false);
    assert.equal(globalCleared.wire.rawBodyText.includes(REF_B_PNG), false);
    assert.equal(globalCleared.wire.response.applied_settings.reference_image_applied, false);
    assert.equal(globalCleared.wire.response.applied_settings.global_reference_applied, false);
    assert.equal(stack.tracker.getRecord(globalCleared.requestId).referenceMode, REFERENCE_MODES.NONE);
    assert.equal(
      pixelsEqual(globalCleared.previewPixels, baseRun.previewPixels),
      true,
      'Clearing global reference must restore exact reference-free output bytes'
    );

    // 3. Per-material Ref A on mat_wood (verify 0 bleed onto mat_metal!) -> Replace A -> B -> Multi-material -> Clear all
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.85,
    });
    const matWoodA = await runPreview();
    const wireWoodA = matWoodA.wire.payload.materials.find((m) => m.id === 'mat_wood');
    const wireMetalClean = matWoodA.wire.payload.materials.find((m) => m.id === 'mat_metal');
    assert.equal(wireWoodA.reference.image_png_base64, REF_A_PNG);
    assert.equal(wireMetalClean.reference, undefined);
    assert.equal(matWoodA.wire.payload.reference_image, undefined, 'Per-material ref must never promote globally');
    assert.equal(matWoodA.wire.response.applied_settings.per_material_reference_count, 1);
    assert.equal(matWoodA.wire.response.applied_settings.material_references_applied.mat_wood.source, 'material');
    assert.equal(matWoodA.wire.response.applied_settings.material_references_applied.mat_metal.source, 'none');
    assert.equal(stack.tracker.getRecord(matWoodA.requestId).referenceMode, REFERENCE_MODES.MATERIAL);

    // Zero bleed on mat_metal region (x=38..56, y=10..52)
    const baseMetalSlice = readRegionPixels(baseRun.previewPixels, 64, 38, 10, 18, 42);
    const matWoodAMetalSlice = readRegionPixels(matWoodA.previewPixels, 64, 38, 10, 18, 42);
    assert.equal(pixelsEqual(baseMetalSlice, matWoodAMetalSlice), true, 'mat_wood reference must have 0 bleed onto mat_metal');

    // Replace mat_wood Ref A -> Ref B
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_B_PNG,
      mode: 'pattern',
      weight: 0.75,
    });
    const matWoodB = await runPreview();
    assert.equal(matWoodB.wire.rawBodyText.includes(REF_A_PNG), false, 'Replaced mat_wood Ref A must not leak');
    assert.equal(matWoodB.wire.payload.materials.find((m) => m.id === 'mat_wood').reference.image_png_base64, REF_B_PNG);
    assert.equal(pixelsEqual(matWoodB.previewPixels, matWoodA.previewPixels), false);

    // Add Ref C to mat_metal -> multi_material (2 refs)
    stack.paletteStore.setMaterialReference('mat_metal', {
      image_png_base64: REF_C_PNG,
      mode: 'style',
      weight: 0.8,
    });
    const multiMat = await runPreview();
    assert.equal(multiMat.wire.response.applied_settings.per_material_reference_count, 2);
    assert.equal(stack.tracker.getRecord(multiMat.requestId).referenceMode, REFERENCE_MODES.MULTI_MATERIAL);

    // Clear both per-material references -> verify exact baseline byte parity & zero leaked bytes
    stack.paletteStore.clearMaterialReference('mat_wood');
    stack.paletteStore.clearMaterialReference('mat_metal');
    const allCleared = await runPreview();
    assert.equal(allCleared.wire.payload.reference_image, undefined);
    for (const m of allCleared.wire.payload.materials) {
      assert.equal(m.reference, undefined);
      assert.equal(m.reference_image, undefined);
    }
    assert.equal(allCleared.wire.rawBodyText.includes(REF_A_PNG), false);
    assert.equal(allCleared.wire.rawBodyText.includes(REF_B_PNG), false);
    assert.equal(allCleared.wire.rawBodyText.includes(REF_C_PNG), false);
    assert.equal(allCleared.wire.response.applied_settings.reference_image_applied, false);
    assert.equal(allCleared.wire.response.applied_settings.per_material_reference_count, 0);
    assert.equal(stack.tracker.getRecord(allCleared.requestId).referenceMode, REFERENCE_MODES.NONE);
    assert.equal(
      pixelsEqual(allCleared.previewPixels, baseRun.previewPixels),
      true,
      'Clearing all per-material references must restore exact reference-free output bytes'
    );
  } finally {
    if (stack) stack.destroy();
    await srv.stop();
  }
});

// =============================================================================
// TEST 4: Live-HTTP In-Flight Cancellation Leaves Zero Residual Reference
// =============================================================================

test('Live HTTP E2E: cancelling an in-flight reference generation cancels on real gpu_server, preserves original artwork, and leaks zero reference into subsequent requests', async () => {
  // Use 70ms per stub step so a 10-step manual finish (~420ms) is genuinely running when cancelled!
  const srv = await startLiveStubServerWithProxy({ stubStepDelayMs: 70 });
  let stack = null;

  try {
    stack = createRealEditorStack();
    await stack.connectTo(srv.proxyUrl);
    const layer = stack.layerStore.getActiveLayer();
    stack.paintMaterialRect(layer.id, 'mat_wood', 8, 8, 48, 48);
    const originalPixels = new Uint8ClampedArray(layer.drawingCanvas._pixels);

    // Attach Reference A and launch a manual finish generation
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.9,
    });

    const idSeq = ['req-cancel-finish-ref'];
    stack.manualFinish._requestIdFactory = () => idSeq.shift() || 'req-post-cancel-finish';

    const finishPromise = stack.manualFinish.generateFinish({
      layerId: layer.id,
      scope: 'whole',
      settings: { steps: 12, strength: 0.6 },
    });

    // Wait briefly so the job is actively executing inside gpu_server's worker thread
    await new Promise((r) => setTimeout(r, 90));
    assert.equal(stack.manager.getActiveJobs().length, 1);

    // Verify ConnectionPanel's Stop button is enabled while the job is running
    const stopBtn = stack.mockDocument.getElementById('editor-btn-topbar-stop');
    assert.ok(stopBtn, 'ConnectionPanel must mount #editor-btn-topbar-stop');
    assert.equal(stopBtn.disabled, false, 'Topbar Stop button must be enabled while job is running');

    // Cancel via ManualFinishController (which bumps candidateEpoch + calls ConnectionManager.stopGeneration -> POST /jobs/{id}/cancel)
    await stack.manualFinish.cancelCandidate();
    const cancelledRes = await finishPromise;
    assert.ok(
      cancelledRes.status === 'cancelled' || cancelledRes.status === 'stale',
      `Expected cancelled or stale status after cancelCandidate(), got ${cancelledRes.status}`
    );
    assert.equal(cancelledRes.requestId, 'req-cancel-finish-ref');
    assert.equal(stopBtn.disabled, true, 'Topbar Stop button must disable again once active job is cancelled');

    // Verify real Python gpu_server received POST /jobs/req-cancel-finish-ref/cancel and cancelled cleanly
    const cancelWire = srv.wireCancels.find((c) => c.path.includes('req-cancel-finish-ref'));
    assert.ok(cancelWire, 'Expected real POST /jobs/req-cancel-finish-ref/cancel call');
    assert.equal(cancelWire.statusCode, 200);
    assert.equal(cancelWire.response.cancelled, true);
    assert.equal(stack.manager.lastCancellation?.cancelled, true);

    assert.equal(stack.manualFinish.candidate, null);
    assert.equal(stack.manualFinish.activeRequest, null);
    assert.equal(pixelsEqual(layer.drawingCanvas._pixels, originalPixels), true);

    const cancelRec = stack.tracker.getRecord('req-cancel-finish-ref');
    assert.ok(cancelRec);
    assert.equal(cancelRec.outcome, TELEMETRY_OUTCOMES.CANCELLED);
    assert.equal(cancelRec.displayAtMs, null);

    // Clear Reference A and immediately run a clean manual finish -> zero Ref A bytes/tags leaked!
    stack.paletteStore.clearMaterialReference('mat_wood');
    const cleanFinish = await stack.manualFinish.generateFinish({
      layerId: layer.id,
      scope: 'whole',
      settings: { steps: 2, strength: 0.5 },
    });
    assert.equal(cleanFinish.status, 'ready');
    const cleanWire = srv.wireGenerates.find((w) => w.requestId === cleanFinish.requestId);
    assert.ok(cleanWire);
    assert.equal(cleanWire.rawBodyText.includes(REF_A_PNG), false, 'Cancelled Ref A must not leak into subsequent finish');
    assert.equal(cleanWire.response.applied_settings.reference_image_applied, false);

    const cleanRec = stack.tracker.getRecord(cleanFinish.requestId);
    assert.equal(cleanRec.mode, TELEMETRY_MODES.FINISH);
    assert.equal(cleanRec.referenceMode, REFERENCE_MODES.NONE);
    assert.equal(cleanRec.outcome, TELEMETRY_OUTCOMES.APPLIED);
    assert.ok(Number.isFinite(cleanRec.sendToDisplayMs) && cleanRec.sendToDisplayMs >= 0);
  } finally {
    if (stack) stack.destroy();
    await srv.stop();
  }
});

// =============================================================================
// TEST 5: Live-HTTP Issue #93 Project Switch (`Project 1 w/ Ref A + In-Flight`
//         -> `Project 2 Clean w/ Identical layer-1 ID`)
// =============================================================================

test('Live HTTP E2E: #93 project switch cancels Project 1 slow reference request, preserves shared GPU session, blocks cross-project contamination, and sends zero leaked references in Project 2', async () => {
  const srv = await startLiveStubServerWithProxy({ stubStepDelayMs: 0 });
  let stack = null;

  try {
    stack = createRealEditorStack();
    await stack.connectTo(srv.proxyUrl);

    const libraryStore = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter(),
    });

    // Build Project 1 (with Global Ref A + Per-Material Ref B on mat_wood)
    const layer1 = stack.layerStore.getActiveLayer();
    stack.paintMaterialRect(layer1.id, 'mat_wood', 6, 6, 40, 40);
    stack.paletteStore.setReferenceImage({ image_png_base64: REF_A_PNG, mode: 'style', weight: 0.75 });
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_B_PNG,
      mode: 'texture',
      weight: 0.85,
    });
    const proj1Data = serializeProject(stack.app);
    const proj1 = await libraryStore.createProject({ name: 'Potion With Refs', projectData: proj1Data });

    // Build Project 2 (clean, NO references at all, SAME `layer-1` layer ID!)
    stack.engine.newDocument(64, 64);
    stack.paletteStore.setReferenceImage(null);
    stack.paletteStore.clearMaterialReference('mat_wood');
    stack.paletteStore.clearMaterialReference('mat_metal');
    const p2Layer = stack.layerStore.getActiveLayer();
    assert.equal(p2Layer.id, layer1.id, 'Both projects must share identical layer ID to test strict cross-project guard');
    stack.paintMaterialRect(p2Layer.id, 'mat_metal', 14, 14, 36, 36);
    const proj2Data = serializeProject(stack.app);
    const proj2 = await libraryStore.createProject({ name: 'Clean Gem No Ref', projectData: proj2Data });

    const coordinator = new ProjectSessionCoordinator({
      libraryStore,
      app: stack.app,
      connectionManager: stack.manager,
      generationSettings: stack.generationSettings,
      autoPreview: stack.autoPreview,
      manualFinish: stack.manualFinish,
      initialView: WORKSPACE_VIEWS.EDITOR,
      decodePng: async (b64) => decodeBase64ToImageObject(b64),
      autoSaveEnabled: false,
    });

    // Attach coordinator events to the tracker too
    const detachCoord = stack.tracker.attach({ projectCoordinator: coordinator });

    let disconnectEvents = 0;
    stack.manager.on('disconnect', () => {
      disconnectEvents += 1;
    });

    try {
      // Open Project 1 (which restores Ref A + Ref B)
      const open1 = await coordinator.requestSwitchProject(proj1.id, { unsavedDecision: 'discard' });
      assert.equal(open1.ok, true);
      assert.equal(stack.paletteStore.referenceImage.image_png_base64, REF_A_PNG);
      assert.equal(stack.paletteStore.getMaterialReference('mat_wood').image_png_base64, REF_B_PNG);

      // Draw a stroke on Project 1 and launch a slow preview held at the HTTP proxy
      const activeP1Layer = stack.layerStore.getActiveLayer();
      stack.paintMaterialRect(activeP1Layer.id, 'mat_wood', 8, 8, 12, 12);

      const idQueue = ['req-proj1-slow-ref', 'req-proj2-clean'];
      stack.autoPreview._requestIdFactory = () => idQueue.shift() || 'req-proj-extra';
      const p1Gate = srv.holdGenerate((p) => p.request_id === 'req-proj1-slow-ref');

      const p1Tick = stack.autoPreview.tick({ reason: 'interval' });
      assert.equal(p1Tick.dispatched.length, 1);
      const p1Wire = await p1Gate.arrived;
      assert.equal(p1Wire.payload.reference_image.image_png_base64, REF_A_PNG);

      // Switch to Project 2 WHILE Project 1's slow reference request is STILL in-flight!
      const epochBefore = coordinator.projectSwitchEpoch;
      const switchRes = await coordinator.requestSwitchProject(proj2.id, { unsavedDecision: 'discard' });
      assert.equal(switchRes.ok, true);
      assert.ok(coordinator.projectSwitchEpoch > epochBefore, 'projectSwitchEpoch must increment');

      // Shared GPU connection MUST stay connected across #93 project switch (0 disconnects!)
      assert.equal(disconnectEvents, 0, 'Project switch must NEVER disconnect shared GPU session');
      assert.equal(stack.manager.isConnected(), true);

      // Release Project 1's late HTTP 200 response AFTER Project 2 is loaded
      p1Gate.release();
      await Promise.all(p1Tick.promises);

      // Project 2 MUST have 0 cross-project preview contamination & 0 references in PaletteStore
      const activeP2Layer = stack.layerStore.getActiveLayer();
      assert.equal(activeP2Layer.previewCanvas, null, 'Project 1 slow response must never render onto Project 2');
      assert.equal(activeP2Layer.previewRequestId, null);
      assert.equal(stack.paletteStore.referenceImage, null);
      assert.equal(stack.paletteStore.getMaterialReference('mat_wood'), null);
      assert.equal(stack.paletteStore.getMaterialReference('mat_metal'), null);

      // Draw a stroke on Project 2 and trigger auto-preview -> verify 100% clean wire payload!
      stack.paintMaterialRect(activeP2Layer.id, 'mat_metal', 20, 20, 16, 16);
      const p2Tick = stack.autoPreview.tick({ reason: 'interval' });
      assert.equal(p2Tick.dispatched.length, 1);
      assert.equal(p2Tick.dispatched[0].requestId, 'req-proj2-clean');
      const [p2Outcome] = await Promise.all(p2Tick.promises);
      assert.equal(p2Outcome.outcome, 'applied');

      const p2Wire = srv.wireGenerates.find((w) => w.requestId === 'req-proj2-clean');
      assert.ok(p2Wire);
      assert.equal(p2Wire.payload.reference_image, undefined);
      for (const m of p2Wire.payload.materials) {
        assert.equal(m.reference, undefined);
        assert.equal(m.reference_image, undefined);
      }
      assert.equal(p2Wire.rawBodyText.includes(REF_A_PNG), false, 'Project 1 Global Ref A must not leak into Project 2');
      assert.equal(p2Wire.rawBodyText.includes(REF_B_PNG), false, 'Project 1 Material Ref B must not leak into Project 2');
      assert.equal(p2Wire.response.applied_settings.reference_image_applied, false);
      assert.equal(p2Wire.response.applied_settings.global_reference_applied, false);
      assert.equal(p2Wire.response.applied_settings.per_material_reference_count, 0);

      // Telemetry reflects Project 1 request not applied and Project 2 request cleanly applied as `none`
      const p1Rec = stack.tracker.getRecord('req-proj1-slow-ref');
      const p2Rec = stack.tracker.getRecord('req-proj2-clean');
      assert.ok(p1Rec && p1Rec.outcome !== TELEMETRY_OUTCOMES.APPLIED && p1Rec.displayAtMs === null);
      assert.equal(p2Rec.outcome, TELEMETRY_OUTCOMES.APPLIED);
      assert.equal(p2Rec.referenceMode, REFERENCE_MODES.NONE);
      assert.equal(p2Rec.superseded, false);
    } finally {
      detachCoord();
      coordinator.destroy();
    }
  } finally {
    if (stack) stack.destroy();
    await srv.stop();
  }
});

// =============================================================================
// TEST 6: Live-HTTP Reference-Free Parity & End-to-End `request_id` Browser <->
//         Server Timing Correlation (Auto-Preview vs Manual Finish)
// =============================================================================

test('Live HTTP E2E: reference-free behavior stays untouched and request_id correlates 5s auto-preview & manual finish metrics against real gpu_server timings', async () => {
  const srv = await startLiveStubServerWithProxy({ stubStepDelayMs: 0 });
  // Injectable monotonic clock combines real elapsed wall time + simulated 5000ms auto-preview poll waits
  let pollWaitOffsetMs = 0;
  const monotonicNowMs = () => performance.now() + pollWaitOffsetMs;
  let stack = null;

  try {
    stack = createRealEditorStack({ nowMs: monotonicNowMs });
    await stack.connectTo(srv.proxyUrl);
    const layer = stack.layerStore.getActiveLayer();

    // Inject a deterministic cold (240ms) vs warm (120ms) proxy delay on material-reference preview requests
    // so cold > warm and deltaVsNoRef is cleanly above host scheduling jitter.
    let matDelayMatches = 0;
    srv.addDelayRule((payload) => {
      const hasMatRef =
        Array.isArray(payload.materials) &&
        payload.materials.some((m) => m.reference && m.reference.image_png_base64);
      if (hasMatRef && payload.mode === 'preview' && matDelayMatches === 0) {
        matDelayMatches += 1;
        return true;
      }
      return false;
    }, 240);
    srv.addDelayRule((payload) => {
      const hasMatRef =
        Array.isArray(payload.materials) &&
        payload.materials.some((m) => m.reference && m.reference.image_png_base64);
      if (hasMatRef && payload.mode === 'preview') {
        matDelayMatches += 1;
        return true;
      }
      return false;
    }, 120);

    // 1. Run 4 reference-free auto-preview strokes (1 first + 3 warm), each waiting 5000ms before tick
    for (let i = 0; i < 4; i += 1) {
      stack.paintMaterialRect(layer.id, 'mat_wood', 6 + i * 2, 10, 16, 16);
      pollWaitOffsetMs += 5000; // Simulate 5-second periodic auto-preview wait!
      const tick = stack.autoPreview.tick({ reason: 'interval' });
      assert.equal(tick.dispatched.length, 1);
      const [out] = await Promise.all(tick.promises);
      assert.equal(out.outcome, 'applied');
    }

    // 2. Attach per-material Reference A and run 4 auto-preview strokes (1 cold + 3 warm)
    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.8,
    });
    for (let i = 0; i < 4; i += 1) {
      stack.paintMaterialRect(layer.id, 'mat_wood', 24 + i * 2, 10, 16, 16);
      pollWaitOffsetMs += 5000;
      const tick = stack.autoPreview.tick({ reason: 'interval' });
      assert.equal(tick.dispatched.length, 1);
      const [out] = await Promise.all(tick.promises);
      assert.equal(out.outcome, 'applied');
    }
    assert.equal(matDelayMatches, 4);

    // 3. Run 3 manual finishes with reference-free & 3 with per-material reference
    stack.paletteStore.clearMaterialReference('mat_wood');
    for (let i = 0; i < 3; i += 1) {
      const fin = await stack.manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
      assert.equal(fin.status, 'ready');
    }

    stack.paletteStore.setMaterialReference('mat_wood', {
      image_png_base64: REF_A_PNG,
      mode: 'texture',
      weight: 0.8,
    });
    for (let i = 0; i < 3; i += 1) {
      const fin = await stack.manualFinish.generateFinish({ layerId: layer.id, scope: 'whole' });
      assert.equal(fin.status, 'ready');
    }

    // Verify EVERY single browser telemetry record correlates 1:1 with a live server response by request_id!
    const allRecords = stack.tracker.getRecords();
    assert.equal(allRecords.length, 14);
    for (const rec of allRecords) {
      const wire = srv.wireGenerates.find((w) => w.requestId === rec.requestId);
      assert.ok(wire, `Expected live HTTP wire entry for request_id=${rec.requestId}`);
      assert.equal(rec.outcome, TELEMETRY_OUTCOMES.APPLIED);
      assert.equal(rec.superseded, false);
      assert.ok(rec.serverTimings, `Missing correlated serverTimings for ${rec.requestId}`);
      assert.equal(rec.serverTimings.total_ms, wire.response.timings.total_ms);
      assert.equal(rec.serverTimings.gpu_ms, wire.response.timings.gpu_ms);
      assert.equal(rec.serverTimings.queue_ms, wire.response.timings.queue_ms);
      assert.equal(rec.serverTimings.preprocess_ms, wire.response.timings.preprocess_ms);
      assert.equal(rec.serverTimings.encode_ms, wire.response.timings.encode_ms);
      assert.ok(Math.abs((rec.queueWaitBeforeSendMs + rec.sendToDisplayMs) - rec.editToDisplayMs) < 0.01);
    }

    // Verify summary separation: autoPreview vs manualFinish, and 5000ms queueWait isolated!
    const summary = stack.tracker.getSummary();
    assert.equal(summary.autoPreview.counts.applied, 8);
    assert.equal(summary.manualFinish.counts.applied, 6);

    const apNone = summary.autoPreview.byReferenceMode.none;
    const apMat = summary.autoPreview.byReferenceMode.material;
    assert.equal(apNone.counts.applied, 4);
    assert.equal(apMat.counts.applied, 4);
    assert.ok(apNone.queueWaitBeforeSendMs.warmMedian >= 5000, '5s periodic wait must be isolated in queueWaitBeforeSendMs');
    assert.ok(apNone.sendToDisplayMs.warmMedian < 2000, 'sendToDisplayMs must exclude the 5s auto-preview wait');
    assert.ok(apNone.editToDisplayMs.warmMedian >= 5000, 'editToDisplayMs must include the 5s auto-preview wait');
    assert.ok(apMat.deltaVsNoRef > 50, `Expected positive warm deltaVsNoRef with 120ms proxy delay, got ${apMat.deltaVsNoRef}`);
    assert.ok(apMat.first > apMat.warmMedian, `Expected cold first (${apMat.first}ms) > warmMedian (${apMat.warmMedian}ms)`);
    assert.ok(Number.isFinite(apMat.first) && Number.isFinite(apMat.warmP95) && Number.isFinite(apMat.warmMax));

    const mfNone = summary.manualFinish.byReferenceMode.none;
    const mfMat = summary.manualFinish.byReferenceMode.material;
    assert.equal(mfNone.counts.applied, 3);
    assert.equal(mfMat.counts.applied, 3);
    assert.equal(mfNone.queueWaitBeforeSendMs.warmMedian, 0, 'Manual finish has 0 auto-preview poll wait');
    assert.ok(Number.isFinite(mfMat.warmMedian) && Number.isFinite(mfMat.deltaVsNoRef));

    // Verify exported snake_case correlated log has zero Base64 blobs
    const exported = stack.tracker.exportCorrelatedLog();
    assert.equal(exported.length, 14);
    const serializedExport = JSON.stringify(exported);
    assert.equal(serializedExport.includes(REF_A_PNG), false);
  } finally {
    if (stack) stack.destroy();
    await srv.stop();
  }
});

// =============================================================================
// TEST 7: Zero Japanese Runtime Strings Audit for `referenceTelemetry.js`
// =============================================================================

test('web/src/editor/referenceTelemetry.js contains 100% English source and zero Japanese characters', () => {
  const telemetryPath = path.join(REPO_ROOT, 'web', 'src', 'editor', 'referenceTelemetry.js');
  const source = fs.readFileSync(telemetryPath, 'utf8');
  const JAPANESE_RE = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;
  assert.equal(
    JAPANESE_RE.test(source),
    false,
    'web/src/editor/referenceTelemetry.js must contain zero Japanese characters'
  );
});
