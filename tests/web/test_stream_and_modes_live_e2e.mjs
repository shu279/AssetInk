/**
 * Real Live-HTTP Node <-> Python Stub `gpu_server` E2E Test Suite
 * verifying Issues #76, #77, #86, #93, and #108 web UI settings, persistence,
 * preview-mode mutual exclusion, final pen-up retention, and live server payloads.
 *
 * Spawns real ephemeral `python3 -B -m server.gpu_server --backend stub --host 127.0.0.1 --port 0`
 * subprocesses with strict `try/finally` + exit-hook teardown (0 leaked processes) and exercises:
 *   - `GenerationSettingsStore`
 *   - `ConnectionPanel` (via `initEditorConnection` / `mountEditorPanels`)
 *   - `AutoPreviewScheduler` (5s periodic Condition A)
 *   - `StreamPreviewController` (Condition B low-latency & Condition C StreamDiffusion live/fallback)
 *   - `ManualFinishController`
 *   - `.assetink.json` ProjectDocument save/reload (`serializeProjectToJson`, `validateAndParseProject`,
 *     `loadProjectIntoApp`)
 *   - `#93` `ProjectLibraryStore` + `ProjectSessionCoordinator` Main Menu / cross-project isolation
 *
 * Run with:
 *   node --test tests/web/test_stream_and_modes_live_e2e.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// 1. Global Runtime Error & Subprocess Leak Trackers
// =============================================================================

const uncaughtErrors = [];
const unhandledRejections = [];
const liveServerProcs = new Set();
const spawnedPids = [];

const onUncaughtException = (err) => {
  uncaughtErrors.push(err);
};
const onUnhandledRejection = (reason) => {
  unhandledRejections.push(reason);
};
process.on('uncaughtException', onUncaughtException);
process.on('unhandledRejection', onUnhandledRejection);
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
// 2. Pure-Node Spec-Compliant 8-bit Straight-Alpha RGBA PNG Codec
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
  return (
    ((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0
  );
}

function makeChunk(type, data) {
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
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 6; // color type 6 = straight RGBA
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const chunks = [
    PNG_SIG,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', zlib.deflateSync(raw, { level: 1 })),
    makeChunk('IEND', new Uint8Array(0)),
  ];
  const total = chunks.reduce((sum, c) => sum + c.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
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

function decodePngBytesStrict(bytes) {
  assert.ok(bytes instanceof Uint8Array && bytes.length >= 45, 'PNG byte buffer too short');
  for (let i = 0; i < 8; i += 1) {
    assert.equal(bytes[i], PNG_SIG[i], 'Valid PNG signature');
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let interlace = 0;
  let hasIhdr = false;
  let hasIend = false;
  const idats = [];

  while (off < bytes.length) {
    assert.ok(off + 12 <= bytes.length, 'PNG chunk header intact');
    const len = readU32BE(bytes, off);
    assert.ok(off + 12 + len <= bytes.length, 'PNG chunk payload intact');
    const type = String.fromCharCode(
      bytes[off + 4],
      bytes[off + 5],
      bytes[off + 6],
      bytes[off + 7]
    );
    const expectedCrc = readU32BE(bytes, off + 8 + len);
    const actualCrc = crc32(bytes, off + 4, 4 + len);
    assert.equal(actualCrc, expectedCrc, `PNG CRC32 valid for ${type}`);
    const payload = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
      bitDepth = payload[8];
      colorType = payload[9];
      interlace = payload[12];
      hasIhdr = true;
    } else if (type === 'IDAT') {
      idats.push(payload);
    } else if (type === 'IEND') {
      hasIend = true;
      break;
    }
    off += 12 + len;
  }

  assert.equal(hasIhdr, true, 'PNG has IHDR');
  assert.equal(hasIend, true, 'PNG has IEND');
  assert.ok(idats.length > 0, 'PNG has IDAT');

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

  return { width, height, bitDepth, colorType, interlace, pixels };
}

function assertValidRgbaPngBase64(b64, expectedWidth = 64, expectedHeight = 64) {
  assert.equal(typeof b64, 'string', 'image_png_base64 must be a string');
  assert.ok(b64.length > 0, 'image_png_base64 must be non-empty');
  assert.equal(b64.startsWith('data:'), false, 'image_png_base64 must be raw Base64');
  const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
  const decoded = decodePngBytesStrict(bytes);
  assert.equal(decoded.width, expectedWidth, 'PNG width matches canvas');
  assert.equal(decoded.height, expectedHeight, 'PNG height matches canvas');
  assert.equal(decoded.bitDepth, 8, 'PNG must be 8-bit');
  assert.equal(decoded.colorType, 6, 'PNG must be colorType 6 (RGBA)');
  assert.equal(decoded.interlace, 0, 'PNG must be non-interlaced');
  return decoded;
}

// =============================================================================
// 3. Minimal Headless Software Canvas & DOM Harness
// =============================================================================

function parseColor(style) {
  const s = String(style || '#000000').trim();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    const n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255, 255];
  }
  const m = s.match(
    /rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i
  );
  if (m) {
    return [
      Math.round(Number(m[1])),
      Math.round(Number(m[2])),
      Math.round(Number(m[3])),
      m[4] !== undefined ? Math.round(Number(m[4]) * 255) : 255,
    ];
  }
  return [0, 0, 0, 255];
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
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this._stack = [];
    this._path = [];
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
    const s = this._stack.pop();
    if (s) Object.assign(this, s);
  }

  setTransform() {}
  resetTransform() {}
  translate() {}
  scale() {}
  setLineDash() {}
  getLineDash() { return []; }
  clip() {}
  strokeRect() {}
  fillText() {}
  strokeText() {}
  measureText() { return { width: 0 }; }
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }
  beginPath() { this._path = []; }
  moveTo(x, y) { this._path.push([x, y]); }
  lineTo(x, y) { this._path.push([x, y]); }
  closePath() {}
  rect(x, y, w, h) {
    this._path.push([x, y], [x + w, y], [x + w, y + h], [x, y + h]);
  }
  arc() {}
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
      if (na <= 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (op === 'destination-in') {
      const na = Math.round(dst[idx + 3] * (sa / 255));
      if (na <= 0) {
        dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      } else {
        dst[idx + 3] = na;
      }
      return;
    }
    if (sa <= 0) return;
    if (sa === 255 || dst[idx + 3] === 0) {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = sa;
      return;
    }
    const aS = sa / 255;
    const aD = dst[idx + 3] / 255;
    const aO = aS + aD * (1 - aS);
    if (aO <= 0) {
      dst[idx] = dst[idx + 1] = dst[idx + 2] = dst[idx + 3] = 0;
      return;
    }
    dst[idx] = Math.round((sr * aS + dst[idx] * aD * (1 - aS)) / aO);
    dst[idx + 1] = Math.round((sg * aS + dst[idx + 1] * aD * (1 - aS)) / aO);
    dst[idx + 2] = Math.round((sb * aS + dst[idx + 2] * aD * (1 - aS)) / aO);
    dst[idx + 3] = Math.round(aO * 255);
  }

  clearRect(x, y, w, h) {
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * this.canvas.width + px) * 4;
        this.canvas._pixels[idx] = 0;
        this.canvas._pixels[idx + 1] = 0;
        this.canvas._pixels[idx + 2] = 0;
        this.canvas._pixels[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const [r, g, b, a0] = parseColor(this.fillStyle);
    const sa = Math.round(a0 * this.globalAlpha);
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(this.canvas.width, Math.ceil(x + w));
    const y1 = Math.min(this.canvas.height, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        this._blend((py * this.canvas.width + px) * 4, r, g, b, sa);
      }
    }
  }

  fill() {
    if (this._path.length < 3) return;
    const [r, g, b, a0] = parseColor(this.fillStyle);
    const sa = Math.round(a0 * this.globalAlpha);
    const pts = this._path;
    const w = this.canvas.width;
    const h = this.canvas.height;
    for (let y = 0; y < h; y += 1) {
      const py = y + 0.5;
      for (let x = 0; x < w; x += 1) {
        const px = x + 0.5;
        let inside = false;
        for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
          const xi = pts[i][0];
          const yi = pts[i][1];
          const xj = pts[j][0];
          const yj = pts[j][1];
          const intersect =
            yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
          if (intersect) inside = !inside;
        }
        if (inside) {
          this._blend((y * w + x) * 4, r, g, b, sa);
        }
      }
    }
  }

  drawImage(src, dx = 0, dy = 0, dw = null, dh = null) {
    if (!src || !src._pixels) return;
    const sw = src.width || src.naturalWidth;
    const sh = src.height || src.naturalHeight;
    const tw = dw !== null ? Math.max(1, Math.round(dw)) : sw;
    const th = dh !== null ? Math.max(1, Math.round(dh)) : sh;
    const dstW = this.canvas.width;
    const dstH = this.canvas.height;
    for (let y = 0; y < th; y += 1) {
      const ty = Math.floor(dy + y);
      if (ty < 0 || ty >= dstH) continue;
      const sy = Math.min(sh - 1, Math.floor((y * sh) / th));
      for (let x = 0; x < tw; x += 1) {
        const tx = Math.floor(dx + x);
        if (tx < 0 || tx >= dstW) continue;
        const sx = Math.min(sw - 1, Math.floor((x * sw) / tw));
        const sIdx = (sy * sw + sx) * 4;
        const sa = Math.round(src._pixels[sIdx + 3] * this.globalAlpha);
        this._blend(
          (ty * dstW + tx) * 4,
          src._pixels[sIdx],
          src._pixels[sIdx + 1],
          src._pixels[sIdx + 2],
          sa
        );
      }
    }
  }

  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let py = 0; py < h; py += 1) {
      const sy = y + py;
      if (sy < 0 || sy >= this.canvas.height) continue;
      for (let px = 0; px < w; px += 1) {
        const sx = x + px;
        if (sx < 0 || sx >= this.canvas.width) continue;
        const sidx = (sy * this.canvas.width + sx) * 4;
        const didx = (py * w + px) * 4;
        out[didx] = this.canvas._pixels[sidx];
        out[didx + 1] = this.canvas._pixels[sidx + 1];
        out[didx + 2] = this.canvas._pixels[sidx + 2];
        out[didx + 3] = this.canvas._pixels[sidx + 3];
      }
    }
    return new SoftwareImageData(out, w, h);
  }

  putImageData(imgData, dx = 0, dy = 0) {
    if (!imgData || !imgData.data) return;
    const w = imgData.width;
    const h = imgData.height;
    for (let py = 0; py < h; py += 1) {
      const ty = dy + py;
      if (ty < 0 || ty >= this.canvas.height) continue;
      for (let px = 0; px < w; px += 1) {
        const tx = dx + px;
        if (tx < 0 || tx >= this.canvas.width) continue;
        const sidx = (py * w + px) * 4;
        const didx = (ty * this.canvas.width + tx) * 4;
        this.canvas._pixels[didx] = imgData.data[sidx];
        this.canvas._pixels[didx + 1] = imgData.data[sidx + 1];
        this.canvas._pixels[didx + 2] = imgData.data[sidx + 2];
        this.canvas._pixels[didx + 3] = imgData.data[sidx + 3];
      }
    }
  }
}

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }

  _setFromString(str) {
    this._set.clear();
    for (const part of String(str || '').trim().split(/\s+/)) {
      if (part) this._set.add(part);
    }
  }

  toString() {
    return Array.from(this._set).join(' ');
  }

  add(...names) {
    for (const n of names) if (n) this._set.add(n);
  }

  remove(...names) {
    for (const n of names) this._set.delete(n);
  }

  toggle(name, force) {
    if (force === undefined) {
      if (this._set.has(name)) {
        this._set.delete(name);
      } else {
        this._set.add(name);
      }
    } else if (force) {
      this._set.add(name);
    } else {
      this._set.delete(name);
    }
    return this._set.has(name);
  }

  contains(name) {
    return this._set.has(name);
  }
}

class MockElement {
  constructor(tag, doc) {
    this.tagName = String(tag).toUpperCase();
    this.ownerDocument = doc;
    this._attrs = new Map();
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.dataset = {};
    this._listeners = new Map();
    this.classList = new MockClassList(this);
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.open = false;
    this._text = '';
  }

  get id() { return this._attrs.get('id') || ''; }
  set id(v) {
    const s = String(v || '');
    this._attrs.set('id', s);
    if (s && this.ownerDocument) this.ownerDocument._byId.set(s, this);
  }

  get className() { return this.classList.toString(); }
  set className(v) { this.classList._setFromString(v); }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._text = String(v ?? '');
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }

  get innerHTML() { return this.textContent; }
  set innerHTML(v) {
    if (v === '' || v === null || v === undefined) {
      this._text = '';
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    } else {
      this._text = String(v);
    }
  }

  setAttribute(name, val) {
    const s = String(val);
    this._attrs.set(name, s);
    if (name === 'id') this.id = s;
    else if (name === 'class') this.className = s;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'checked') this.checked = true;
    else if (name === 'value') this.value = s;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[camel] = s;
    }
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'checked') this.checked = false;
  }

  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._indexTree(child);
    return child;
  }

  prepend(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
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

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }

  dispatchEvent(ev) {
    const event = { bubbles: true, defaultPrevented: false, ...ev };
    if (!event.target) event.target = this;
    if (!event.preventDefault) {
      event.preventDefault = () => { event.defaultPrevented = true; };
    }
    let cur = this;
    while (cur) {
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of [...set]) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  click() {
    if (this.disabled) return;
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
    const all = this.querySelectorAll(sel);
    return all.length > 0 ? all[0] : null;
  }

  querySelectorAll(sel) {
    const out = [];
    const attrMatch = sel.match(/^\[([A-Za-z0-9_-]+)\]$/);
    const classMatch = sel.match(/^\.([A-Za-z0-9_-]+)$/);
    const tagMatch = sel.match(/^[a-zA-Z]+$/);
    const walk = (node) => {
      if (attrMatch && node._attrs.has(attrMatch[1])) out.push(node);
      else if (classMatch && node.classList.contains(classMatch[1])) out.push(node);
      else if (tagMatch && node.tagName === sel.toUpperCase()) out.push(node);
      for (const c of node.children) walk(c);
    };
    walk(this);
    return out;
  }

  get clientWidth() { return 320; }
  get clientHeight() { return 240; }
  getBoundingClientRect() {
    return { left: 0, top: 0, right: 320, bottom: 240, width: 320, height: 240 };
  }
}

class SoftwareCanvas extends MockElement {
  constructor(doc, width = 300, height = 150) {
    super('canvas', doc);
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new SoftwareContext2D(this);
  }

  get width() { return this._width; }
  set width(v) {
    this._width = Math.max(1, Math.trunc(Number(v) || 1));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  get height() { return this._height; }
  set height(v) {
    this._height = Math.max(1, Math.trunc(Number(v) || 1));
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }

  getContext() { return this._ctx; }

  toDataURL() {
    const bytes = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(bytes).toString('base64')}`;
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

  get src() { return this._src; }
  set src(val) {
    this._src = String(val || '');
    queueMicrotask(() => {
      try {
        const b64 = this._src.replace(/^data:image\/png;base64,/, '');
        const decoded = decodePngBytesStrict(new Uint8Array(Buffer.from(b64, 'base64')));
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

class MockDocument {
  constructor() {
    this._byId = new Map();
    this.body = new MockElement('body', this);
    this.documentElement = this.body;
    this.location = { search: '' };
  }

  _indexTree(node) {
    if (node.id) this._byId.set(node.id, node);
    for (const c of node.children) this._indexTree(c);
  }

  createElement(tag) {
    return String(tag).toLowerCase() === 'canvas'
      ? new SoftwareCanvas(this)
      : new MockElement(tag, this);
  }

  createElementNS(_ns, tag) {
    return new MockElement(tag, this);
  }

  getElementById(id) {
    return this._byId.get(id) || null;
  }

  querySelectorAll(sel) {
    return this.body.querySelectorAll(sel);
  }

  addEventListener() {}
  removeEventListener() {}
}

// Install deterministic headless globals with tracked RAF timers (0 hanging timers)
const activeRafTimers = new Set();
let rafNextId = 1;
const rafMap = new Map();

function trackedRaf(fn) {
  const id = rafNextId++;
  const t = setTimeout(() => {
    rafMap.delete(id);
    activeRafTimers.delete(t);
    fn(performance.now());
  }, 0);
  if (typeof t.unref === 'function') t.unref();
  rafMap.set(id, t);
  activeRafTimers.add(t);
  return id;
}

function trackedCancelRaf(id) {
  const t = rafMap.get(id);
  if (t) {
    clearTimeout(t);
    rafMap.delete(id);
    activeRafTimers.delete(t);
  }
}

const bootDoc = new MockDocument();
globalThis.document = bootDoc;
globalThis.window = {
  devicePixelRatio: 1,
  addEventListener() {},
  removeEventListener() {},
  requestAnimationFrame: trackedRaf,
  cancelAnimationFrame: trackedCancelRaf,
  localStorage: (() => {
    const map = new Map();
    return {
      getItem: (k) => (map.has(k) ? map.get(k) : null),
      setItem: (k, v) => map.set(k, String(v)),
      removeItem: (k) => map.delete(k),
    };
  })(),
};
globalThis.requestAnimationFrame = trackedRaf;
globalThis.cancelAnimationFrame = trackedCancelRaf;
globalThis.ImageData = SoftwareImageData;
globalThis.Image = MockImage;

// Import real AssetInk ES modules
const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const {
  GenerationSettingsStore,
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
  VALID_CROP_DETAIL_MODES,
  DEFAULT_CROP_DETAIL_MODE,
  VALID_SYNTHESIS_MODES,
  DEFAULT_SYNTHESIS_MODE,
  VALID_PREVIEW_MODES,
  DEFAULT_PREVIEW_MODE,
} = await import('../../web/src/editor/generationSettingsStore.js');
const {
  FINISH_SCOPES,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
  StreamPreviewController,
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
  computeLayerSettingsFingerprint,
  initEditorConnection,
  normalizePreviewMode,
} = await import('../../web/src/editor/index.js');
const {
  serializeProject,
  serializeProjectToJson,
  assertProjectContainsNoSecretsOrTransient,
  validateAndParseProject,
  loadProjectIntoApp,
} = await import('../../web/src/storage/index.js');
const {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} = await import('../../web/src/storage/projectLibraryStore.js');

// =============================================================================
// 4. Ephemeral Live `server.gpu_server --backend stub --port 0` Subprocess Helper
// =============================================================================

async function startLiveStubServer({ stubStepDelayMs = 0 } = {}) {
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
  if (stubStepDelayMs > 0) {
    args.push('--stub-step-delay-ms', String(stubStepDelayMs));
  }

  const proc = spawn('python3', args, {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  liveServerProcs.add(proc);
  if (proc.pid) spawnedPids.push(proc.pid);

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

  async function stop() {
    liveServerProcs.delete(proc);
    if (proc.exitCode !== null || proc.signalCode !== null) {
      return;
    }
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
    if (proc.exitCode === null && proc.signalCode === null) {
      await exitPromise;
    }
  }

  const deadline = Date.now() + 10_000;
  try {
    while (Date.now() < deadline) {
      if (proc.exitCode !== null) {
        throw new Error(`gpu_server exited early (${proc.exitCode}): ${stderr || stdout}`);
      }
      if (boundUrl) {
        try {
          const res = await globalThis.fetch(`${boundUrl}/health`);
          if (res.status === 200) {
            const body = await res.json();
            if (body.status === 'ready') {
              return { baseUrl: boundUrl, pid: proc.pid, proc, stop };
            }
          }
        } catch {
          // Server still initializing socket.
        }
      }
      await new Promise((r) => setTimeout(r, 25));
    }
    throw new Error(`Timed out waiting for gpu_server --port 0: stdout=${stdout} stderr=${stderr}`);
  } catch (err) {
    await stop();
    throw err;
  }
}

// =============================================================================
// 5. Shared Harness, Deterministic Timers, and Multi-Material Scene Builders
// =============================================================================

function createMemoryStorage() {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: (k) => m.delete(k),
  };
}

function createFakeTimers() {
  let nextId = 1;
  const intervals = new Map();
  const timeouts = new Map();

  return {
    intervals,
    timeouts,
    scheduleInterval(fn, ms) {
      const id = nextId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearIntervalFn(id) {
      intervals.delete(id);
    },
    scheduleTimeout(fn, ms) {
      const id = nextId++;
      timeouts.set(id, { fn, ms });
      return id;
    },
    clearTimeoutFn(id) {
      timeouts.delete(id);
    },
    fireAllIntervals() {
      for (const entry of Array.from(intervals.values())) {
        entry.fn();
      }
    },
    fireAllTimeouts() {
      const entries = Array.from(timeouts.entries());
      timeouts.clear();
      for (const [, entry] of entries) {
        entry.fn();
      }
    },
  };
}

function createSpyingFetch() {
  const generateCalls = [];
  const cancelCalls = [];

  const fetchImpl = async (url, init = {}) => {
    const urlStr = String(url);
    const reqBody =
      urlStr.endsWith('/generate') && typeof init.body === 'string'
        ? JSON.parse(init.body)
        : null;
    if (urlStr.includes('/jobs/') && urlStr.endsWith('/cancel')) {
      cancelCalls.push({ url: urlStr });
    }
    const response = await globalThis.fetch(url, init);
    if (urlStr.endsWith('/generate')) {
      let resJson = null;
      try {
        resJson = JSON.parse(await response.clone().text());
      } catch {
        resJson = null;
      }
      generateCalls.push({
        status: response.status,
        req: reqBody,
        res: resJson,
      });
    }
    return response;
  };

  return { fetchImpl, generateCalls, cancelCalls };
}

async function decodePngToSoftwareImage(b64) {
  const decoded = decodePngBytesStrict(new Uint8Array(Buffer.from(b64, 'base64')));
  return {
    width: decoded.width,
    height: decoded.height,
    naturalWidth: decoded.width,
    naturalHeight: decoded.height,
    _pixels: decoded.pixels,
  };
}

function createLiveAppHarness({
  width = 64,
  height = 64,
  fetchImpl = null,
  autoStartAutoPreview = false,
  timers = createFakeTimers(),
  generationSettings = undefined,
  streamPreviewOptions = undefined,
} = {}) {
  const doc = new MockDocument();
  const vpEl = doc.createElement('div');
  const displayCanvas = doc.createElement('canvas');
  vpEl.appendChild(displayCanvas);

  const topbarSlot = doc.createElement('div');
  const toolRailSlot = doc.createElement('div');
  const generationSlot = doc.createElement('div');
  const referenceSlot = doc.createElement('div');
  doc.body.appendChild(vpEl);
  doc.body.appendChild(topbarSlot);
  doc.body.appendChild(toolRailSlot);
  doc.body.appendChild(generationSlot);
  doc.body.appendChild(referenceSlot);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    slots: {
      topbar: topbarSlot,
      toolRail: toolRailSlot,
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

  const editor = initEditorConnection(app, {
    root: doc,
    fetchImpl: fetchImpl || globalThis.fetch,
    storage: createMemoryStorage(),
    autoStartAutoPreview,
    generationSettings,
    scheduleInterval: timers.scheduleInterval,
    clearIntervalFn: timers.clearIntervalFn,
    scheduleTimeout: timers.scheduleTimeout,
    clearTimeoutFn: timers.clearTimeoutFn,
    decodePng: decodePngToSoftwareImage,
    streamPreviewOptions,
  });

  async function connectToLiveServer(baseUrl, name = 'Live Stub GPU') {
    editor.manager.registerServer({
      name,
      url: baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const res = await editor.manager.connect();
    assert.equal(res.ok, true, `Connected cleanly to ${baseUrl}`);
    return res;
  }

  return {
    doc,
    app,
    engine,
    editor,
    timers,
    connectToLiveServer,
    cleanup() {
      editor.destroy();
      engine.destroy();
    },
  };
}

/**
 * Paint a deterministic 64x64 three-material scene on the active layer:
 * - Material 1 (White Floral Lace):   14x14 at (14..27, 14..27) -> 196 px (~4.8% <= 20% -> qualifies for crop 'auto' + lace_mesh openwork!)
 * - Material 2 (Sapphire Glass):      30x30 at (32..61,  2..31) -> 900 px (~22.0% > 20% -> skipped by crop 'auto', refined by 'force' + tinted_glass alpha!)
 * - Material 3 (Brushed Gold Metal):  30x28 at (32..61, 34..61) -> 840 px (~20.5% > 20% -> skipped by crop 'auto', refined by 'force' + stays opaque!)
 * - Exterior margin (e.g. 0..1, 0..1): pure transparent (0, 0, 0, 0).
 */
function paintThreeMaterialScene(app) {
  const ps = app.paletteStore;
  ps.setGlobalPrompt('stylized fantasy game prop, crisp silhouette');
  ps.setNegativePrompt('blurry, watermark');

  const addLace = ps.addMaterial({
    name: 'Ivory Floral Lace',
    prompt: 'delicate ivory floral lace mesh trim with openwork',
    color: '#D8C7B0',
  });
  const addGlass = ps.addMaterial({
    name: 'Sapphire Tinted Glass',
    prompt: 'translucent sapphire blue tinted glass bottle',
    color: '#38BDF8',
  });
  const addMetal = ps.addMaterial({
    name: 'Brushed Gold Metal',
    prompt: 'solid opaque brushed gold metal frame',
    color: '#D97706',
  });
  assert.equal(addLace.ok, true);
  assert.equal(addGlass.ok, true);
  assert.equal(addMetal.ok, true);

  const layer = app.layerStore.getActiveLayer();
  const w = app.layerStore.width;

  const paintRegion = (x0, y0, rw, rh, hex, maskIndex) => {
    layer.drawingCtx.fillStyle = hex;
    layer.drawingCtx.fillRect(x0, y0, rw, rh);
    for (let y = y0; y < y0 + rh; y += 1) {
      for (let x = x0; x < x0 + rw; x += 1) {
        layer.semanticMask.data[y * w + x] = maskIndex;
      }
    }
  };

  paintRegion(14, 14, 14, 14, '#D8C7B0', addLace.material.maskIndex);
  paintRegion(32, 2, 30, 30, '#38BDF8', addGlass.material.maskIndex);
  paintRegion(32, 34, 30, 28, '#D97706', addMetal.material.maskIndex);
  app.layerStore.incrementEditRevision(layer.id);

  return {
    layer,
    lace: { material: addLace.material, box: [14, 14, 28, 28] },
    glass: { material: addGlass.material, box: [32, 2, 62, 32] },
    metal: { material: addMetal.material, box: [32, 34, 62, 62] },
  };
}

function summarizeBoxAlpha(decoded, [x0, y0, x1, y1]) {
  let transparentCount = 0;
  let translucentCount = 0;
  let opaqueCount = 0;
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      const a = decoded.pixels[(y * decoded.width + x) * 4 + 3];
      if (a === 0) transparentCount += 1;
      else if (a === 255) opaqueCount += 1;
      else translucentCount += 1;
    }
  }
  return { transparentCount, translucentCount, opaqueCount };
}

function selectDomOption(selectEl, value) {
  selectEl.value = value;
  selectEl.dispatchEvent({ type: 'change', bubbles: true });
}

// =============================================================================
// 6. Live-HTTP E2E Tests
// =============================================================================

test('1. Live stub gpu_server (--port 0): handshake, ConnectionPanel DOM controls, and Synthesis / Crop-Detail / Interior-Translucency save/reload + fingerprint + POST /generate matrix', async () => {
  const server = await startLiveStubServer({ stubStepDelayMs: 0 });
  const spy = createSpyingFetch();
  const h = createLiveAppHarness({
    width: 64,
    height: 64,
    fetchImpl: spy.fetchImpl,
    autoStartAutoPreview: false,
  });

  try {
    // 1a. Connect to real ephemeral Python stub server and verify /health & /capabilities
    await h.connectToLiveServer(server.baseUrl);
    const { manager, generationSettings, autoPreview, manualFinish } = h.editor;

    assert.equal(manager.health.status, 'ready');
    assert.equal(manager.health.model_loaded, true);
    assert.equal(manager.health.model_load_count, 1);

    assert.equal(generationSettings.supportsInteriorAlpha(), true);
    assert.equal(generationSettings.supportsCropDetail(), true);
    assert.equal(generationSettings.supportsLayoutGuidedSynthesis(), true);
    assert.equal(generationSettings.supportsStreamDiffusion(), false);

    // 1b. Verify ConnectionPanel DOM controls & capability chips
    const genSlot = h.app.slots.generation;
    const selectSynth = genSlot.querySelector('#editor-select-synthesis-mode');
    const selectCrop = genSlot.querySelector('#editor-select-crop-detail');
    const selectAlpha = genSlot.querySelector('#editor-select-interior-alpha');
    const selectPreviewMode = genSlot.querySelector('#editor-select-preview-mode');
    const cropLayoutNote = genSlot.querySelector('#editor-crop-detail-layout-note');
    const capChips = genSlot.querySelector('#editor-cap-chips');

    assert.ok(selectSynth && selectCrop && selectAlpha && selectPreviewMode);
    assert.deepEqual(selectSynth.options.map((o) => o.getAttribute('value')), [...VALID_SYNTHESIS_MODES]);
    assert.deepEqual(selectCrop.options.map((o) => o.getAttribute('value')), [...VALID_CROP_DETAIL_MODES]);
    assert.deepEqual(selectAlpha.options.map((o) => o.getAttribute('value')), [...VALID_INTERIOR_ALPHA_MODES]);
    assert.deepEqual(selectPreviewMode.options.map((o) => o.getAttribute('value')), [...VALID_PREVIEW_MODES]);

    assert.match(capChips.textContent, /Translucency: Yes/);
    assert.match(capChips.textContent, /Small-Region Detail: Yes/);
    assert.match(capChips.textContent, /Layout-Guided: Yes/);
    assert.match(capChips.textContent, /StreamDiffusion: No/);

    // Paint deterministic 3-material scene on layer_01
    const scene = paintThreeMaterialScene(h.app);
    const layer = scene.layer;
    const baselineFp = computeLayerSettingsFingerprint(layer, h.app.paletteStore, generationSettings);
    assert.equal(
      baselineFp,
      computeLayerSettingsFingerprint(layer, h.app.paletteStore, null),
      'Default settings fingerprint stays byte-identical to null store'
    );

    // Baseline default live POST /generate omits settings completely
    const baseTick = autoPreview.tick({ reason: 'interval' });
    assert.equal(baseTick.dispatched.length, 1);
    const [baseOutcome] = await Promise.all(baseTick.promises);
    assert.equal(baseOutcome.outcome, 'applied');
    const baseCall = spy.generateCalls.at(-1);
    assert.equal(baseCall.status, 200);
    assert.equal(baseCall.req.settings, undefined, 'All-default modes omit settings object');
    assert.equal(baseCall.res.applied_settings.synthesis_mode, 'standard');
    assert.equal(baseCall.res.applied_settings.crop_detail_mode, 'off');
    assert.equal(baseCall.res.applied_settings.interior_alpha_mode, 'preserve');
    const basePng = assertValidRgbaPngBase64(baseCall.res.image_png_base64, 64, 64);
    assert.equal(basePng.pixels[3], 0, 'Exterior corner stays transparent');
    assert.equal(summarizeBoxAlpha(basePng, scene.lace.box).opaqueCount, 14 * 14);
    assert.equal(summarizeBoxAlpha(basePng, scene.glass.box).opaqueCount, 30 * 30);
    assert.equal(summarizeBoxAlpha(basePng, scene.metal.box).opaqueCount, 30 * 28);

    const seenFingerprints = new Set([baselineFp]);

    // -------------------------------------------------------------------------
    // 1c. Synthesis Mode: standard -> layout_guided (UI -> fingerprint -> live auto-preview HTTP 200 -> save/reload)
    // -------------------------------------------------------------------------
    const svBeforeSynth = autoPreview.settingsVersion;
    selectDomOption(selectSynth, 'layout_guided');
    assert.equal(generationSettings.getSynthesisMode(), 'layout_guided');
    assert.equal(selectCrop.disabled, true, 'Crop detail disabled while layout_guided is active');
    assert.equal(cropLayoutNote.classList.contains('is-hidden'), false);
    assert.ok(autoPreview.settingsVersion > svBeforeSynth, 'Synthesis Mode change bumps settingsVersion');

    const fpLayout = computeLayerSettingsFingerprint(layer, h.app.paletteStore, generationSettings);
    assert.notEqual(fpLayout, baselineFp);
    seenFingerprints.add(fpLayout);

    // Fingerprint update triggers real non-forced AutoPreview interval dispatch to live stub server!
    const layoutTick = autoPreview.tick({ reason: 'interval' });
    assert.equal(layoutTick.dispatched.length, 1, 'layout_guided fingerprint update triggers auto-preview');
    const [layoutApOut] = await Promise.all(layoutTick.promises);
    assert.equal(layoutApOut.outcome, 'applied');
    const layoutCall = spy.generateCalls.at(-1);
    assert.equal(layoutCall.status, 200);
    assert.deepEqual(layoutCall.req.settings, { synthesis_mode: 'layout_guided' });
    assert.equal(layoutCall.res.applied_settings.synthesis_mode, 'layout_guided');
    assert.equal(layoutCall.res.applied_settings.layout_guided_applied, true);
    assert.equal(layoutCall.res.applied_settings.layout_object_count, 3);
    assertValidRgbaPngBase64(layoutCall.res.image_png_base64, 64, 64);

    // Save -> mutate live state -> reload `.assetink.json` -> assert exact restore + 0 auto-gen on load
    const layoutObj = serializeProject(h.app);
    assertProjectContainsNoSecretsOrTransient(layoutObj);
    assert.equal(layoutObj.settings.synthesis_mode, 'layout_guided');
    const layoutJson = serializeProjectToJson(h.app);
    assert.equal(validateAndParseProject(layoutJson).ok, true);

    selectDomOption(selectSynth, 'standard');
    assert.equal(generationSettings.getSynthesisMode(), 'standard');

    const reloadLayout = await loadProjectIntoApp(h.app, layoutJson, {
      decodePng: decodePngToSoftwareImage,
    });
    assert.equal(reloadLayout.ok, true);
    assert.equal(generationSettings.getSynthesisMode(), 'layout_guided');
    assert.equal(selectSynth.value, 'layout_guided');
    assert.equal(selectCrop.disabled, true);
    assert.equal(autoPreview.tick({ reason: 'interval' }).dispatched.length, 0, 'Reload never auto-triggers preview');

    // Also verify layout_guided + interior_alpha_mode: 'auto' compose cleanly over live HTTP
    selectDomOption(selectAlpha, 'auto');
    const layoutAlphaTick = autoPreview.tick({ reason: 'interval' });
    assert.equal(layoutAlphaTick.dispatched.length, 1);
    const [layoutAlphaOut] = await Promise.all(layoutAlphaTick.promises);
    assert.equal(layoutAlphaOut.outcome, 'applied');
    const layoutAlphaCall = spy.generateCalls.at(-1);
    assert.equal(layoutAlphaCall.status, 200);
    assert.deepEqual(layoutAlphaCall.req.settings, {
      interior_alpha_mode: 'auto',
      synthesis_mode: 'layout_guided',
    });
    assert.equal(layoutAlphaCall.res.applied_settings.layout_guided_applied, true);
    assert.equal(layoutAlphaCall.res.applied_settings.interior_alpha_applied, true);
    assertValidRgbaPngBase64(layoutAlphaCall.res.image_png_base64, 64, 64);

    // Reset Synthesis Mode & Interior Alpha back to defaults and settle baseline clean state
    selectDomOption(selectSynth, 'standard');
    selectDomOption(selectAlpha, 'preserve');
    assert.equal(selectCrop.disabled, false);
    assert.equal(cropLayoutNote.classList.contains('is-hidden'), true);
    const settleStdTick = autoPreview.tick({ reason: 'interval' });
    assert.equal(settleStdTick.dispatched.length, 1);
    await Promise.all(settleStdTick.promises);

    // -------------------------------------------------------------------------
    // 1d. Small-Region Detail: off -> auto -> force -> off (UI -> fingerprint -> live auto-preview -> save/reload)
    // -------------------------------------------------------------------------
    for (const { mode, expectedSettings, expectedApplied, expectedRois } of [
      { mode: 'auto', expectedSettings: { crop_detail_mode: 'auto' }, expectedApplied: true, expectedRois: 1 },
      { mode: 'force', expectedSettings: { crop_detail_mode: 'force' }, expectedApplied: true, expectedRois: 3 },
      { mode: 'off', expectedSettings: undefined, expectedApplied: false, expectedRois: 0 },
    ]) {
      const svBefore = autoPreview.settingsVersion;
      selectDomOption(selectCrop, mode);
      assert.equal(generationSettings.getCropDetailMode(), mode);
      assert.ok(autoPreview.settingsVersion > svBefore, `crop_detail_mode=${mode} bumps settingsVersion`);

      const currentLayer = h.app.layerStore.getActiveLayer();
      const fp = computeLayerSettingsFingerprint(currentLayer, h.app.paletteStore, generationSettings);
      if (mode !== 'off') {
        assert.equal(seenFingerprints.has(fp), false, `crop_detail_mode=${mode} has unique fingerprint`);
        seenFingerprints.add(fp);
      } else {
        assert.equal(fp, baselineFp);
      }

      // Real non-forced AutoPreview interval dispatch to live stub server
      const tickRes = autoPreview.tick({ reason: 'interval' });
      assert.equal(tickRes.dispatched.length, 1, `crop_detail_mode=${mode} fingerprint update triggers auto-preview`);
      const [apRes] = await Promise.all(tickRes.promises);
      assert.equal(apRes.outcome, 'applied');

      const call = spy.generateCalls.at(-1);
      assert.equal(call.status, 200);
      assert.deepEqual(call.req.settings, expectedSettings);
      assert.equal(call.res.applied_settings.crop_detail_mode, mode);
      assert.equal(call.res.applied_settings.crop_detail_applied, expectedApplied);
      assert.equal(call.res.applied_settings.crop_detail_rois_processed, expectedRois);
      assertValidRgbaPngBase64(call.res.image_png_base64, 64, 64);

      // Save -> mutate -> reload `.assetink.json` -> assert exact restore + 0 auto-gen on load
      const savedObj = serializeProject(h.app);
      assertProjectContainsNoSecretsOrTransient(savedObj);
      assert.equal(savedObj.settings.crop_detail_mode, mode);
      const savedJson = serializeProjectToJson(h.app);

      selectDomOption(selectCrop, mode === 'auto' ? 'force' : 'auto');
      const loadRes = await loadProjectIntoApp(h.app, savedJson, {
        decodePng: decodePngToSoftwareImage,
      });
      assert.equal(loadRes.ok, true);
      assert.equal(generationSettings.getCropDetailMode(), mode);
      assert.equal(selectCrop.value, mode);
      assert.equal(autoPreview.tick({ reason: 'interval' }).dispatched.length, 0);
    }

    // -------------------------------------------------------------------------
    // 1e. Interior Translucency: preserve -> auto -> lace_mesh -> tinted_glass -> preserve
    //     (UI -> fingerprint -> live auto-preview + pixel alpha verification -> save/reload)
    // -------------------------------------------------------------------------
    for (const mode of ['auto', 'lace_mesh', 'tinted_glass', 'preserve']) {
      const svBefore = autoPreview.settingsVersion;
      selectDomOption(selectAlpha, mode);
      assert.equal(generationSettings.getInteriorAlphaMode(), mode);
      assert.ok(autoPreview.settingsVersion > svBefore, `interior_alpha_mode=${mode} bumps settingsVersion`);

      const currentLayer = h.app.layerStore.getActiveLayer();
      const fp = computeLayerSettingsFingerprint(currentLayer, h.app.paletteStore, generationSettings);
      if (mode !== 'preserve') {
        assert.equal(seenFingerprints.has(fp), false, `interior_alpha_mode=${mode} has unique fingerprint`);
        seenFingerprints.add(fp);
      } else {
        assert.equal(fp, baselineFp);
      }

      // Real non-forced AutoPreview interval dispatch to live stub server
      const tickRes = autoPreview.tick({ reason: 'interval' });
      assert.equal(tickRes.dispatched.length, 1, `interior_alpha_mode=${mode} fingerprint update triggers auto-preview`);
      const [apRes] = await Promise.all(tickRes.promises);
      assert.equal(apRes.outcome, 'applied');

      const call = spy.generateCalls.at(-1);
      assert.equal(call.status, 200);
      assert.deepEqual(
        call.req.settings,
        mode === 'preserve' ? undefined : { interior_alpha_mode: mode }
      );
      assert.equal(call.res.applied_settings.interior_alpha_mode, mode);
      assert.equal(call.res.applied_settings.interior_alpha_applied, mode !== 'preserve');

      const decoded = assertValidRgbaPngBase64(call.res.image_png_base64, 64, 64);
      const laceStats = summarizeBoxAlpha(decoded, scene.lace.box);
      const glassStats = summarizeBoxAlpha(decoded, scene.glass.box);
      const metalStats = summarizeBoxAlpha(decoded, scene.metal.box);

      if (mode === 'preserve') {
        assert.equal(laceStats.transparentCount, 0);
        assert.equal(laceStats.opaqueCount, 14 * 14);
        assert.equal(glassStats.translucentCount, 0);
        assert.equal(glassStats.opaqueCount, 30 * 30);
        assert.equal(metalStats.opaqueCount, 30 * 28);
      } else if (mode === 'auto') {
        assert.equal(laceStats.transparentCount, 16, 'auto: lace develops 4x4 interior openwork');
        assert.equal(laceStats.opaqueCount, 180, 'auto: lace threads stay opaque');
        assert.equal(glassStats.translucentCount, 30 * 30, 'auto: tinted glass develops 0 < alpha < 255');
        assert.equal(metalStats.opaqueCount, 30 * 28, 'auto: opaque metal keeps full alpha');
      } else if (mode === 'lace_mesh') {
        assert.equal(laceStats.transparentCount, 16, 'lace_mesh: lace develops interior openwork');
        assert.equal(laceStats.opaqueCount, 180, 'lace_mesh: lace threads stay opaque');
      } else if (mode === 'tinted_glass') {
        assert.equal(glassStats.translucentCount, 30 * 30, 'tinted_glass: glass develops 0 < alpha < 255');
        assert.equal(metalStats.translucentCount, 30 * 28, 'tinted_glass: forced translucency applies across regions');
      }

      // Save -> mutate -> reload `.assetink.json` -> assert exact restore + 0 auto-gen on load
      const savedObj = serializeProject(h.app);
      assertProjectContainsNoSecretsOrTransient(savedObj);
      assert.equal(savedObj.settings.interior_alpha_mode, mode);
      const savedJson = serializeProjectToJson(h.app);

      selectDomOption(selectAlpha, mode === 'auto' ? 'tinted_glass' : 'auto');
      const loadRes = await loadProjectIntoApp(h.app, savedJson, {
        decodePng: decodePngToSoftwareImage,
      });
      assert.equal(loadRes.ok, true);
      assert.equal(generationSettings.getInteriorAlphaMode(), mode);
      assert.equal(selectAlpha.value, mode);
      assert.equal(autoPreview.tick({ reason: 'interval' }).dispatched.length, 0);
    }

    // -------------------------------------------------------------------------
    // 1f. Combined settings round-trip + ManualFinishController live HTTP `mode: "finish"`
    // -------------------------------------------------------------------------
    generationSettings.setStrength(0.65);
    selectDomOption(selectSynth, 'standard');
    selectDomOption(selectCrop, 'force');
    selectDomOption(selectAlpha, 'auto');

    const combinedJson = serializeProjectToJson(h.app);
    generationSettings.reset();
    selectDomOption(selectSynth, 'layout_guided');
    selectDomOption(selectCrop, 'off');
    selectDomOption(selectAlpha, 'preserve');

    const reloadCombined = await loadProjectIntoApp(h.app, combinedJson, {
      decodePng: decodePngToSoftwareImage,
    });
    assert.equal(reloadCombined.ok, true);
    assert.equal(generationSettings.strengthOverride, 0.65);
    assert.equal(generationSettings.getSynthesisMode(), 'standard');
    assert.equal(generationSettings.getCropDetailMode(), 'force');
    assert.equal(generationSettings.getInteriorAlphaMode(), 'auto');

    const finRes = await manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assert.equal(finRes.status, 'ready');
    const finCall = spy.generateCalls.at(-1);
    assert.equal(finCall.status, 200);
    assert.equal(finCall.req.mode, 'finish');
    assert.deepEqual(finCall.req.settings, {
      strength: 0.65,
      interior_alpha_mode: 'auto',
      crop_detail_mode: 'force',
    });
    assert.equal(finCall.res.applied_settings.crop_detail_applied, true);
    assert.equal(finCall.res.applied_settings.crop_detail_rois_processed, 3);
    assert.equal(finCall.res.applied_settings.interior_alpha_applied, true);
    assertValidRgbaPngBase64(finCall.res.image_png_base64, 64, 64);
    await manualFinish.cancelCandidate();

    // Confirm zero HTTP 400/422 errors across the entire matrix
    const badCalls = spy.generateCalls.filter((c) => c.status !== 200);
    assert.equal(badCalls.length, 0, `Expected 0 non-200 responses, got ${badCalls.length}`);
  } finally {
    h.cleanup();
    await server.stop();
  }
});

test('2. Preview Mode Conditions A (poll_5s), B (low_latency_sdxl), and C (stream_diffusion): reload preservation, strict mutual exclusion, and live HTTP payloads', async () => {
  const server = await startLiveStubServer({ stubStepDelayMs: 0 });
  const spy = createSpyingFetch();
  const timers = createFakeTimers();
  const h = createLiveAppHarness({
    width: 64,
    height: 64,
    fetchImpl: spy.fetchImpl,
    autoStartAutoPreview: true,
    timers,
  });

  try {
    assert.equal(normalizePreviewMode('A'), STREAM_PREVIEW_MODES.POLL_5S);
    assert.equal(normalizePreviewMode('B'), STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    assert.equal(normalizePreviewMode('C'), STREAM_PREVIEW_MODES.STREAM_DIFFUSION);

    await h.connectToLiveServer(server.baseUrl);
    const { manager, generationSettings, autoPreview, streamPreview } = h.editor;
    const genSlot = h.app.slots.generation;
    const selectPreviewMode = genSlot.querySelector('#editor-select-preview-mode');
    const fallbackNote = genSlot.querySelector('#editor-preview-mode-fallback-note');
    const statusEl = genSlot.querySelector('#editor-autopreview-status');

    // Initial state: Condition A (5s periodic polling) active; StreamPreviewController stopped
    assert.equal(generationSettings.getPreviewMode(), DEFAULT_PREVIEW_MODE);
    assert.equal(selectPreviewMode.value, 'poll_5s');
    assert.equal(autoPreview.isRunning(), true);
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(timers.intervals.size, 1, 'Exactly one 5s interval timer active in Condition A');
    assert.equal(fallbackNote.classList.contains('is-hidden'), true);

    const drawRect = (hex, x, y, size = 12) => {
      const l = h.app.layerStore.getActiveLayer();
      l.drawingCtx.fillStyle = hex;
      l.drawingCtx.fillRect(x, y, size, size);
      return h.app.layerStore.incrementEditRevision(l.id);
    };

    // --- Condition A (poll_5s): stroke does NOT fire immediately; 5s tick fires ONLY AutoPreview ---
    drawRect('#2563EB', 8, 8);
    assert.equal(spy.generateCalls.length, 0, 'Condition A waits for 5s interval (streamPreview silent)');

    timers.fireAllIntervals();
    const deadlineA = Date.now() + 3000;
    while (autoPreview.getState().counters.applied < 1 && Date.now() < deadlineA) {
      await new Promise((r) => setTimeout(r, 15));
    }
    assert.equal(spy.generateCalls.length, 1, 'Condition A dispatches exactly 1 live HTTP request');
    assert.ok(spy.generateCalls[0].req.request_id.startsWith('prev-'));
    assert.equal(spy.generateCalls[0].status, 200);
    assertValidRgbaPngBase64(spy.generateCalls[0].res.image_png_base64, 64, 64);
    assert.equal(streamPreview.getState().counters.dispatched, 0);

    // --- Verify reload preserves Preview Mode across A, B, and C with 0 auto-gen on reload ---
    for (const mode of ['poll_5s', 'low_latency_sdxl', 'stream_diffusion']) {
      selectDomOption(selectPreviewMode, mode);
      assert.equal(generationSettings.getPreviewMode(), mode);
      const countBeforeReload = spy.generateCalls.length;
      const savedJson = serializeProjectToJson(h.app);
      const reloadRes = await loadProjectIntoApp(h.app, savedJson, {
        decodePng: decodePngToSoftwareImage,
      });
      assert.equal(reloadRes.ok, true, `Reload succeeded while in previewMode=${mode}`);
      assert.equal(
        generationSettings.getPreviewMode(),
        mode,
        `previewMode=${mode} preserved across .assetink.json reload`
      );
      assert.equal(selectPreviewMode.value, mode);
      assert.equal(streamPreview.mode, mode);
      await streamPreview.waitForIdle();
      assert.equal(
        spy.generateCalls.length,
        countBeforeReload,
        `Reload in previewMode=${mode} never auto-triggers live generation`
      );
    }

    // --- Condition B (low_latency_sdxl): mutual exclusion + live HTTP with wired #76/#77/#86 settings ---
    selectDomOption(selectPreviewMode, 'low_latency_sdxl');
    assert.equal(autoPreview.isRunning(), false, 'Condition B stops 5s AutoPreviewScheduler');
    assert.equal(streamPreview.isRunning(), true, 'Condition B starts StreamPreviewController');
    assert.equal(timers.intervals.size, 0, 'Zero 5s timers active in Condition B');
    assert.equal(fallbackNote.classList.contains('is-hidden'), true);
    assert.match(statusEl.textContent, /Low-Latency \(B\)/);

    // Configure non-default #76/#77 settings and verify StreamPreviewController sends them to live stub!
    generationSettings.setCropDetailMode('auto');
    generationSettings.setInteriorAlphaMode('tinted_glass');

    const countBeforeB = spy.generateCalls.length;
    drawRect('#0EA5E9', 24, 24);
    await streamPreview.waitForIdle();
    assert.equal(spy.generateCalls.length, countBeforeB + 1, 'Condition B dispatches exactly 1 live request');
    const callB = spy.generateCalls.at(-1);
    assert.ok(callB.req.request_id.startsWith('strm-b-final-'));
    assert.equal(callB.status, 200);
    assert.deepEqual(callB.req.settings, {
      interior_alpha_mode: 'tinted_glass',
      crop_detail_mode: 'auto',
    });
    assert.equal(callB.res.applied_settings.interior_alpha_mode, 'tinted_glass');
    assert.equal(callB.res.applied_settings.crop_detail_mode, 'auto');
    assertValidRgbaPngBase64(callB.res.image_png_base64, 64, 64);
    assert.equal(autoPreview.getState().counters.dispatched, 1, 'AutoPreview stayed strictly silent in Condition B');

    // Pause -> edit -> Resume in Condition B must NOT trigger duplicate AutoPreview dispatch!
    manager.setAutoPreviewPaused(true);
    drawRect('#8B5CF6', 36, 12);
    assert.equal(spy.generateCalls.length, countBeforeB + 1, 'Paused Condition B sends 0 requests');
    manager.setAutoPreviewPaused(false);
    await streamPreview.waitForIdle();
    assert.equal(
      spy.generateCalls.length,
      countBeforeB + 2,
      'Resuming Condition B dispatches exactly 1 StreamPreview request (0 AutoPreview duplicate)'
    );
    assert.ok(spy.generateCalls.at(-1).req.request_id.startsWith('strm-b-final-'));
    assert.equal(autoPreview.getState().counters.dispatched, 1);

    // --- Condition C (stream_diffusion): graceful C -> B fallback on live stub (0 HTTP 422!) ---
    generationSettings.resetCropDetailMode();
    generationSettings.resetInteriorAlphaMode();
    selectDomOption(selectPreviewMode, 'stream_diffusion');
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), true);
    assert.equal(timers.intervals.size, 0);
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      false,
      'Fallback note shown when live stub lacks stream_diffusion capability'
    );
    assert.match(statusEl.textContent, /StreamDiffusion \(C->B\)/);

    const activeLayer = h.app.layerStore.getActiveLayer();
    const countBeforeC = spy.generateCalls.length;
    streamPreview.notifyStrokeStart({ layerId: activeLayer.id, strokeId: 'live-c-1', tool: 'brush' });
    drawRect('#F59E0B', 14, 36);
    await streamPreview.waitForIdle();

    const streamCallC = spy.generateCalls.at(-1);
    assert.equal(streamCallC.status, 200, 'Condition C fallback returns HTTP 200 (0 HTTP 422)');
    assert.equal('phase' in streamCallC.req, false, 'Fallback omits unsupported phase field');
    assert.equal('stream_mode' in streamCallC.req, false, 'Fallback omits unsupported stream_mode field');
    assertValidRgbaPngBase64(streamCallC.res.image_png_base64, 64, 64);

    // Pen-up final in Condition C
    streamPreview.commitStrokeEnd({
      layerId: activeLayer.id,
      tool: 'brush',
      draw: () => {
        drawRect('#FDE047', 20, 42, 4);
      },
    });
    await streamPreview.waitForIdle();
    assert.ok(spy.generateCalls.length >= countBeforeC + 2);
    assert.equal(activeLayer.previewRevision, activeLayer.editRevision);
    assert.ok(streamPreview.getState().counters.fallback_to_b >= 1);
    assert.equal(autoPreview.getState().counters.dispatched, 1, 'Zero AutoPreview dispatches during Condition C');

    // --- Switch C -> A (poll_5s): StreamPreview stops, 5s AutoPreview resumes cleanly ---
    const streamCountBeforeA = streamPreview.getState().counters.dispatched;
    const totalBeforeReturnA = spy.generateCalls.length;
    selectDomOption(selectPreviewMode, 'poll_5s');
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(autoPreview.isRunning(), true);
    assert.equal(timers.intervals.size, 1);
    assert.equal(fallbackNote.classList.contains('is-hidden'), true);

    drawRect('#10B981', 42, 42);
    assert.equal(spy.generateCalls.length, totalBeforeReturnA, 'Returning to Condition A stops immediate stream dispatch');

    const apAppliedBefore = autoPreview.getState().counters.applied;
    timers.fireAllIntervals();
    const deadlineReturnA = Date.now() + 3000;
    while (autoPreview.getState().counters.applied <= apAppliedBefore && Date.now() < deadlineReturnA) {
      await new Promise((r) => setTimeout(r, 15));
    }
    assert.equal(spy.generateCalls.length, totalBeforeReturnA + 1);
    assert.ok(spy.generateCalls.at(-1).req.request_id.startsWith('prev-'));
    assert.equal(streamPreview.getState().counters.dispatched, streamCountBeforeA);

    assert.equal(
      spy.generateCalls.filter((c) => c.status !== 200).length,
      0,
      'Zero non-200 HTTP responses across A/B/C transitions'
    );
  } finally {
    h.cleanup();
    await server.stop();
  }
});

test('3. Final pen_up frame is NEVER dropped over live HTTP (mid-stroke burst supersede, thin 1px stroke, and eraser stroke)', async () => {
  // Real per-step delay guarantees during-stroke requests are genuinely in-flight over TCP!
  const server = await startLiveStubServer({ stubStepDelayMs: 25 });
  const spy = createSpyingFetch();
  const timers = createFakeTimers();
  const h = createLiveAppHarness({
    width: 64,
    height: 64,
    fetchImpl: spy.fetchImpl,
    autoStartAutoPreview: false,
    timers,
  });

  try {
    await h.connectToLiveServer(server.baseUrl);
    const { generationSettings, streamPreview } = h.editor;
    assert.equal(streamPreview.isSimilaritySkipEnabled(), false, 'Similarity skip is OFF by default');

    for (const mode of [STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL, STREAM_PREVIEW_MODES.STREAM_DIFFUSION]) {
      generationSettings.setPreviewMode(mode);
      assert.equal(streamPreview.isRunning(), true);
      const layer = h.app.layerStore.getActiveLayer();

      // 3a. Rapid mid-stroke burst while first live HTTP request is in-flight -> immediate pen_up_final!
      streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: `burst-${mode}`, tool: 'brush' });
      for (let i = 0; i < 4; i += 1) {
        layer.drawingCtx.fillStyle = '#3B82F6';
        layer.drawingCtx.fillRect(6 + i * 4, 10, 4, 4);
        h.app.layerStore.incrementEditRevision(layer.id);
      }

      // Immediately release pen with final thin 2x2 highlight while during-stroke request is still running!
      const finalEnd = streamPreview.commitStrokeEnd({
        layerId: layer.id,
        strokeId: `burst-${mode}`,
        tool: 'brush',
        draw: () => {
          layer.drawingCtx.fillStyle = '#FEF08A';
          layer.drawingCtx.fillRect(26, 10, 2, 2);
          h.app.layerStore.incrementEditRevision(layer.id);
        },
      });
      assert.equal(finalEnd.dispatched, true, `${mode}: pen_up_final dispatched immediately`);
      assert.equal(finalEnd.phase, STREAM_PHASES.PEN_UP_FINAL);
      await streamPreview.waitForIdle();

      assert.equal(
        layer.previewRevision,
        layer.editRevision,
        `${mode}: final pen_up revision (${layer.editRevision}) must be applied and never overwritten`
      );
      assert.ok(layer.previewCanvas, `${mode}: previewCanvas populated`);

      // 3b. Tiny 1px final stroke (high cosine similarity) MUST NEVER be dropped
      streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: `thin-${mode}`, tool: 'brush' });
      const thinEnd = streamPreview.commitStrokeEnd({
        layerId: layer.id,
        strokeId: `thin-${mode}`,
        tool: 'brush',
        cosineSimilarity: 0.99999,
        changedPixelRatio: 1 / 4096,
        draw: () => {
          layer.drawingCtx.fillStyle = '#FFFFFF';
          layer.drawingCtx.fillRect(30, 10, 1, 1);
          h.app.layerStore.incrementEditRevision(layer.id);
        },
      });
      assert.equal(thinEnd.dispatched, true, `${mode}: 1px thin final stroke dispatched`);
      await streamPreview.waitForIdle();
      assert.equal(layer.previewRevision, layer.editRevision, `${mode}: 1px thin final stroke applied`);

      // 3c. Eraser stroke MUST NEVER be dropped
      streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: `erase-${mode}`, tool: 'eraser' });
      const eraseEnd = streamPreview.commitStrokeEnd({
        layerId: layer.id,
        strokeId: `erase-${mode}`,
        tool: 'eraser',
        cosineSimilarity: 0.99995,
        draw: () => {
          layer.drawingCtx.clearRect(6, 10, 6, 4);
          h.app.layerStore.incrementEditRevision(layer.id);
        },
      });
      assert.equal(eraseEnd.dispatched, true, `${mode}: eraser final stroke dispatched`);
      await streamPreview.waitForIdle();
      assert.equal(layer.previewRevision, layer.editRevision, `${mode}: eraser final stroke applied`);
    }

    const snap = streamPreview.getMetricsSnapshot();
    assert.equal(snap.summary.final_frame_missing_count, 0, 'Zero dropped final pen_up frames');
    assert.ok(snap.counters.applied_pen_up_final >= 6, 'All 6 pen_up_final strokes applied');
    assert.ok(spy.cancelCalls.length >= 1, 'In-flight mid-stroke request cancelled cleanly on live server');

    // Every completed (200) live response must be a valid 64x64 RGBA PNG; cancellations are 409, never 400/422/500
    const completed = spy.generateCalls.filter((c) => c.status === 200);
    const badStatus = spy.generateCalls.filter((c) => c.status !== 200 && c.status !== 409);
    assert.equal(badStatus.length, 0, `Zero HTTP 400/422/500 errors, got ${JSON.stringify(badStatus.map((b) => b.status))}`);
    assert.ok(completed.length >= 6);
    for (const c of completed) {
      assertValidRgbaPngBase64(c.res.image_png_base64, 64, 64);
    }
  } finally {
    h.cleanup();
    await server.stop();
  }
});

test('4. #93 lifecycle over live HTTP: autoStart: false, stop(), Main Menu return, and cross-project switch (identical layer_01) with 0 leaks & 0 dangling timers', async () => {
  const server = await startLiveStubServer({ stubStepDelayMs: 25 });
  const spy = createSpyingFetch();
  const timers = createFakeTimers();
  const h = createLiveAppHarness({
    width: 64,
    height: 64,
    fetchImpl: spy.fetchImpl,
    autoStartAutoPreview: false,
    timers,
    streamPreviewOptions: { minStreamIntervalMs: 0 },
  });

  const libraryStore = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter(),
  });
  let coordinator = null;
  let gatedController = null;

  try {
    await h.connectToLiveServer(server.baseUrl);
    const { manager, generationSettings, autoPreview, streamPreview } = h.editor;
    const genSlot = h.app.slots.generation;
    const selectSynth = genSlot.querySelector('#editor-select-synthesis-mode');
    const selectCrop = genSlot.querySelector('#editor-select-crop-detail');
    const selectAlpha = genSlot.querySelector('#editor-select-interior-alpha');
    const selectPreviewMode = genSlot.querySelector('#editor-select-preview-mode');

    // 4a. With autoStartAutoPreview: false, BOTH controllers start stopped with 0 active timers
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(timers.intervals.size, 0);
    assert.equal(timers.timeouts.size, 0);

    // Prepare two distinct saved projects that share identical `layer_01` ID and different artwork/prompts/strength!
    paintThreeMaterialScene(h.app);
    h.app.paletteStore.setGlobalPrompt('project alpha crimson sword prop');
    generationSettings.setStrength(0.42);
    const projAData = serializeProject(h.app);

    // Project B: distinct green block on identical `layer_01`, different prompt & strength
    h.engine.newDocument(64, 64);
    h.engine.setLayerAutoPreview(h.engine.layerStore.activeLayerId, true);
    const sceneB = paintThreeMaterialScene(h.app);
    h.app.paletteStore.setGlobalPrompt('project beta emerald potion prop');
    sceneB.layer.drawingCtx.fillStyle = '#22C55E';
    sceneB.layer.drawingCtx.fillRect(4, 40, 12, 12);
    h.app.layerStore.incrementEditRevision(sceneB.layer.id);
    generationSettings.setStrength(0.78);
    const projBData = serializeProject(h.app);

    const projA = await libraryStore.createProject({ name: 'Project Alpha', projectData: projAData });
    const projB = await libraryStore.createProject({ name: 'Project Beta', projectData: projBData });
    assert.equal(projA.projectJson.includes('"layer_01"'), true);
    assert.equal(projB.projectJson.includes('"layer_01"'), true);

    coordinator = new ProjectSessionCoordinator({
      libraryStore,
      app: h.app,
      connectionManager: manager,
      generationSettings,
      autoPreview,
      manualFinish: h.editor.manualFinish,
      initialView: WORKSPACE_VIEWS.MENU,
      decodePng: decodePngToSoftwareImage,
      autoSaveEnabled: false,
    });
    h.app.projectSession = coordinator;

    // 4b. Direct StreamPreviewController with `autoStart: false` + `#93` coordinator sends 0 requests until start()
    gatedController = new StreamPreviewController({
      engine: h.engine,
      layerStore: h.app.layerStore,
      paletteStore: h.app.paletteStore,
      connectionManager: manager,
      generationSettings,
      projectSessionCoordinator: coordinator,
      mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      decodePng: decodePngToSoftwareImage,
      scheduleInterval: timers.scheduleInterval,
      clearIntervalFn: timers.clearIntervalFn,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
      autoStart: false,
    });
    assert.equal(gatedController.isRunning(), false);

    // Open Project Alpha -> must restore Alpha's state and trigger ZERO inference!
    const openA = await coordinator.requestSwitchProject(projA.id);
    assert.equal(openA.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(h.app.paletteStore.globalPrompt, 'project alpha crimson sword prop');
    assert.equal(generationSettings.strengthOverride, 0.42);
    assert.equal(spy.generateCalls.length, 0, 'Opening Project Alpha never auto-starts inference');

    // Draw while gatedController has autoStart: false -> 0 live HTTP calls!
    const layerA = h.app.layerStore.getLayer('layer_01');
    gatedController.notifyStrokeStart({ layerId: layerA.id, tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#EF4444';
    layerA.drawingCtx.fillRect(2, 2, 6, 6);
    h.app.layerStore.incrementEditRevision(layerA.id);
    const endWhileAutoStartFalse = gatedController.notifyStrokeEnd({ layerId: layerA.id, tool: 'brush' });
    assert.equal(endWhileAutoStartFalse.dispatched, false);
    assert.equal(endWhileAutoStartFalse.reason, 'stopped');
    assert.equal(spy.generateCalls.length, 0, 'autoStart: false strictly blocks live dispatches');
    gatedController.destroy();
    gatedController = null;

    // 4c. Activate Condition B on Project Alpha, start a real in-flight live request,
    //     then return to Main Menu + editor.stop()!
    selectDomOption(selectPreviewMode, 'low_latency_sdxl');
    assert.equal(streamPreview.isRunning(), true);
    assert.equal(autoPreview.isRunning(), false);

    streamPreview.notifyStrokeStart({ layerId: layerA.id, strokeId: 'alpha-live', tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#DC2626';
    layerA.drawingCtx.fillRect(4, 4, 8, 8);
    h.app.layerStore.incrementEditRevision(layerA.id);
    assert.equal(streamPreview.getState().inFlightCount, 1, 'Live request in-flight on Project Alpha');

    // Return to Main Menu & stop preview controllers (GPU connection stays ALIVE per #93!)
    const menuRes = await coordinator.returnToMenu({ flushPendingAutoSave: false });
    assert.equal(menuRes.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.MENU);
    h.editor.stop();
    await h.editor.cancelPendingRequests();
    await streamPreview.waitForIdle();

    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(timers.intervals.size, 0, '0 interval timers after returnToMenu + stop()');
    assert.equal(timers.timeouts.size, 0, '0 timeout timers after returnToMenu + stop()');
    assert.equal(manager.isConnected(), true, '#93: shared GPU connection stays alive in Main Menu');
    assert.equal(layerA.previewCanvas, null, 'Cancelled Project Alpha preview never leaked in Main Menu');

    // Attempting edits/pen-up while in Main Menu sends ZERO live HTTP requests
    const callsInMenuBefore = spy.generateCalls.length;
    const endInMenu = streamPreview.notifyStrokeEnd({ layerId: layerA.id, tool: 'brush' });
    assert.equal(endInMenu.dispatched, false);
    assert.equal(spy.generateCalls.length, callsInMenuBefore, 'Zero live dispatches while in Main Menu');

    // 4d. Direct live cross-project switch: return to Project Alpha, start a live in-flight request,
    //     and switch straight to Project Beta (identical `layer_01`) -> 0 cross-project leak!
    const resumeA = coordinator.returnToEditor();
    assert.equal(resumeA.ok, true);
    assert.equal(streamPreview.start(), true);
    streamPreview.notifyStrokeStart({ layerId: layerA.id, strokeId: 'alpha-switch-race', tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#B91C1C';
    layerA.drawingCtx.fillRect(6, 6, 6, 6);
    h.app.layerStore.incrementEditRevision(layerA.id);
    assert.equal(streamPreview.getState().inFlightCount, 1, 'Live request in-flight immediately before project switch');

    const switchB = await coordinator.requestSwitchProject(projB.id, { unsavedDecision: 'discard' });
    assert.equal(switchB.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(manager.isConnected(), true, '#93: shared GPU connection stays alive across project switch');
    assert.equal(h.app.paletteStore.globalPrompt, 'project beta emerald potion prop');
    assert.equal(generationSettings.strengthOverride, 0.78);
    assert.equal(generationSettings.getPreviewMode(), 'low_latency_sdxl', 'Preview Mode preserved across switch');
    assert.equal(selectPreviewMode.value, 'low_latency_sdxl');
    await streamPreview.waitForIdle();

    const layerB = h.app.layerStore.getLayer('layer_01');
    assert.ok(layerB, 'Project Beta also uses layer_01');
    assert.equal(layerB.previewCanvas, null, 'Zero cross-project preview leak onto Project Beta');

    // Configure #76/#77 settings via ConnectionPanel DOM, round-trip `.assetink.json`, and verify live stroke payload!
    selectDomOption(selectSynth, 'standard');
    selectDomOption(selectCrop, 'force');
    selectDomOption(selectAlpha, 'lace_mesh');
    const betaDocJson = serializeProjectToJson(h.app);
    const reloadBeta = await loadProjectIntoApp(h.app, betaDocJson, {
      decodePng: decodePngToSoftwareImage,
    });
    assert.equal(reloadBeta.ok, true);
    assert.equal(selectSynth.value, 'standard');
    assert.equal(selectCrop.value, 'force');
    assert.equal(selectAlpha.value, 'lace_mesh');
    assert.equal(selectPreviewMode.value, 'low_latency_sdxl');

    const activeLayerB = h.app.layerStore.getLayer('layer_01');
    streamPreview.notifyStrokeStart({ layerId: activeLayerB.id, strokeId: 'beta-live', tool: 'brush' });
    const betaEnd = streamPreview.commitStrokeEnd({
      layerId: activeLayerB.id,
      strokeId: 'beta-live',
      tool: 'brush',
      draw: () => {
        activeLayerB.drawingCtx.fillStyle = '#16A34A';
        activeLayerB.drawingCtx.fillRect(6, 42, 6, 6);
        h.app.layerStore.incrementEditRevision(activeLayerB.id);
      },
    });
    assert.equal(betaEnd.dispatched, true);
    await streamPreview.waitForIdle();

    const betaCall = spy.generateCalls.at(-1);
    assert.equal(betaCall.status, 200);
    assert.deepEqual(betaCall.req.settings, {
      strength: 0.78,
      interior_alpha_mode: 'lace_mesh',
      crop_detail_mode: 'force',
    });
    assert.equal(betaCall.res.applied_settings.crop_detail_applied, true);
    assert.equal(betaCall.res.applied_settings.crop_detail_rois_processed, 3);
    assert.equal(betaCall.res.applied_settings.interior_alpha_mode, 'lace_mesh');
    assertValidRgbaPngBase64(betaCall.res.image_png_base64, 64, 64);
    assert.equal(activeLayerB.previewRevision, activeLayerB.editRevision);

    // 4e. Explicit stop() + resetForProjectSwitch() clears pending throttle timers & halts dispatches
    streamPreview.minStreamIntervalMs = 60_000;
    streamPreview.notifyStrokeStart({ layerId: activeLayerB.id, strokeId: 'beta-throttle', tool: 'brush' });
    activeLayerB.drawingCtx.fillStyle = '#0F766E';
    activeLayerB.drawingCtx.fillRect(10, 44, 4, 4);
    h.app.layerStore.incrementEditRevision(activeLayerB.id);
    assert.equal(timers.timeouts.size, 1, 'Pending throttle timeout exists before stop()');

    h.editor.stop();
    await h.editor.resetForProjectSwitch();
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(timers.intervals.size, 0);
    assert.equal(timers.timeouts.size, 0, 'stop() + resetForProjectSwitch() clears pending throttle timeout');

    const callsAfterStop = spy.generateCalls.length;
    activeLayerB.drawingCtx.fillStyle = '#000000';
    activeLayerB.drawingCtx.fillRect(8, 44, 4, 4);
    h.app.layerStore.incrementEditRevision(activeLayerB.id);
    const endAfterStop = streamPreview.notifyStrokeEnd({ layerId: activeLayerB.id, tool: 'brush' });
    assert.equal(endAfterStop.dispatched, false);
    assert.equal(endAfterStop.reason, 'stopped');
    assert.equal(spy.generateCalls.length, callsAfterStop, 'stop() strictly prevents further live HTTP calls');

    assert.equal(streamPreview.getMetricsSnapshot().summary.cross_layer_or_project_leak_count, 0);
    assert.equal(streamPreview.getMetricsSnapshot().summary.final_frame_missing_count, 0);
  } finally {
    if (gatedController) gatedController.destroy();
    if (coordinator) coordinator.destroy();
    libraryStore.close();
    h.cleanup();
    await server.stop();
    assert.equal(timers.intervals.size, 0, 'Zero leaked interval timers on teardown');
    assert.equal(timers.timeouts.size, 0, 'Zero leaked timeout timers on teardown');
  }
});

test('5. Runtime hygiene: zero ReferenceError/uncaught errors, zero unhandled rejections, zero leaked subprocesses', () => {
  // Drain any remaining tracked RAF timers cleanly
  for (const id of Array.from(rafMap.keys())) {
    trackedCancelRaf(id);
  }
  assert.equal(activeRafTimers.size, 0, 'Zero hanging RAF timers');
  assert.equal(uncaughtErrors.length, 0, `Zero uncaught exceptions: ${uncaughtErrors.map(String).join('; ')}`);
  assert.equal(
    unhandledRejections.length,
    0,
    `Zero unhandled rejections: ${unhandledRejections.map(String).join('; ')}`
  );
  assert.equal(liveServerProcs.size, 0, 'Zero live gpu_server subprocess references remaining');
  assert.ok(spawnedPids.length >= 4, `Spawned and tore down ${spawnedPids.length} ephemeral gpu_server processes`);

  for (const pid of spawnedPids) {
    let alive = false;
    try {
      process.kill(pid, 0);
      alive = true;
    } catch (err) {
      alive = err && err.code !== 'ESRCH';
    }
    assert.equal(alive, false, `Subprocess PID ${pid} must be completely exited (0 leaked processes)`);
  }

  process.off('uncaughtException', onUncaughtException);
  process.off('unhandledRejection', onUnhandledRejection);
});
