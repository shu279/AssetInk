/**
 * Live-HTTP Node <-> Python `server.gpu_server --backend stub` E2E Test Suite for Issue #108
 * (PR #136 UI + PR #151 Server API).
 *
 * Verifies full client-to-server integration over real loopback HTTP against both
 * `--enable-stream-preview` and default-off `server.gpu_server --backend stub` subprocesses:
 * 1. Capabilities parity (`features.stream_diffusion: true` vs `false`), default-off HTTP 422
 *    rejection of direct stream requests, and automatic ConnectionPanel UI + StreamPreviewController
 *    + GenerationSettingsStore fallback when `stream_diffusion` is `false`.
 * 2. Continuous drawing frames (`pen_down` -> `pen_move` x5 -> `pen_up` final) through real
 *    `StreamPreviewController` + `ConnectionPanel` (`phase="stroke_stream"`,
 *    `stream_mode="stream_diffusion"`, `phase="pen_up_final"`) AND direct `mode="stream_preview"`:
 *    monotonic `edit_revision`, valid 200 RGBA PNGs, `similarity_skip_enabled: false`, and zero
 *    dropped final pen-up frames (including rapid unawaited burst supersede).
 * 3. `POST /stream/reset` & automatic session resets on layer switch, mode switch
 *    (`stream_diffusion` <-> `low_latency_sdxl` <-> `poll_5s` <-> `finish`), and mid-flight
 *    cancellation (`POST /jobs/{id}/cancel`), plus `/stream/reset` validation edge cases.
 * 4. `#93` Main Menu (`autoStart: false` + `view === 'menu'`) & project switch isolation with
 *    `ProjectSessionCoordinator` + `ProjectLibraryStore` + `POST /stream/reset` (0 background
 *    frames on main menu, 0 cross-project leaks even with identical `layer_01`).
 * 5. Multi-material, global reference, per-material reference, and lasso (`region_mask_png_base64`)
 *    graceful Condition C -> B fallback without HTTP errors, plus bit-for-bit outside-lasso pixel
 *    invariance across both direct `mode="stream_preview"` and `ManualFinishController` commit/undo.
 *
 * Run with:
 *   node --test tests/web/test_stream_server_reset_live_e2e.mjs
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
// 1. Minimal Spec-Compliant 8-bit RGBA PNG Codec + Headless Canvas & DOM Harness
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

function crc32(bytes, start, len) {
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

function encodeRgbaPng(rgba, width, height) {
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 6; // RGBA color type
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
  const total = chunks.reduce((s, c) => s + c.length, 0);
  const out = new Uint8Array(total);
  let p = 0;
  for (const c of chunks) {
    out.set(c, p);
    p += c.length;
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

function decodePngToRgba(bytes) {
  assert.ok(bytes.length >= 33, 'PNG byte buffer too short');
  for (let i = 0; i < PNG_SIG.length; i += 1) {
    assert.equal(bytes[i], PNG_SIG[i], `Invalid PNG signature at byte ${i}`);
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 6;
  const idats = [];
  let sawIend = false;
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(
      bytes[off + 4],
      bytes[off + 5],
      bytes[off + 6],
      bytes[off + 7]
    );
    const data = bytes.subarray(off + 8, off + 8 + len);
    const expectedCrc = readU32BE(bytes, off + 8 + len);
    const actualCrc = crc32(bytes, off + 4, 4 + len);
    assert.equal(actualCrc, expectedCrc, `CRC mismatch in PNG chunk ${type}`);
    if (type === 'IHDR') {
      width = readU32BE(data, 0);
      height = readU32BE(data, 4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idats.push(data);
    } else if (type === 'IEND') {
      sawIend = true;
      break;
    }
    off += 12 + len;
  }
  assert.equal(sawIend, true, 'PNG must terminate with IEND chunk');
  assert.ok(width > 0 && height > 0, `Invalid PNG dimensions ${width}x${height}`);
  assert.equal(bitDepth, 8, `Expected 8-bit PNG, got ${bitDepth}-bit`);

  const total = idats.reduce((s, c) => s + c.length, 0);
  const joined = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    joined.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(joined);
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
  return { width, height, bitDepth, colorType, pixels };
}

function assertValidRgbaPngBase64(b64, expectedWidth, expectedHeight) {
  assert.equal(typeof b64, 'string', 'image_png_base64 must be a string');
  assert.ok(b64.length > 32, 'image_png_base64 must be non-empty');
  assert.equal(b64.startsWith('data:'), false, 'image_png_base64 must be raw Base64');
  const bytes = new Uint8Array(Buffer.from(b64, 'base64'));
  const decoded = decodePngToRgba(bytes);
  assert.equal(decoded.colorType, 6, 'Server must return 8-bit RGBA PNG (colorType 6)');
  if (expectedWidth !== undefined) {
    assert.equal(decoded.width, expectedWidth, `Expected PNG width ${expectedWidth}`);
  }
  if (expectedHeight !== undefined) {
    assert.equal(decoded.height, expectedHeight, `Expected PNG height ${expectedHeight}`);
  }
  return decoded;
}

function makeSolidPngBase64(width, height, rgba) {
  const buf = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    buf[i * 4] = rgba[0];
    buf[i * 4 + 1] = rgba[1];
    buf[i * 4 + 2] = rgba[2];
    buf[i * 4 + 3] = rgba[3];
  }
  return Buffer.from(encodeRgbaPng(buf, width, height)).toString('base64');
}

function parseColor(style) {
  const s = String(style || '#000000').trim();
  if (s.startsWith('#')) {
    let hex = s.slice(1);
    if (hex.length === 3) hex = hex[0] + hex[0] + hex[1] + hex[1] + hex[2] + hex[2];
    const n = parseInt(hex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255, 255];
  }
  const m = s.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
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
  clip() {}
  strokeRect() {}
  fillText() {}
  strokeText() {}
  measureText() { return { width: 0 }; }
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }
  rect(x, y, w, h) {
    this._path = [
      { x, y },
      { x: x + w, y },
      { x: x + w, y: y + h },
      { x, y: y + h },
    ];
  }
  arc() {}
  stroke() {}

  beginPath() {
    this._path = [];
  }

  moveTo(x, y) {
    this._path = [{ x: Number(x), y: Number(y) }];
  }

  lineTo(x, y) {
    this._path.push({ x: Number(x), y: Number(y) });
  }

  closePath() {}

  fill() {
    if (this._path.length < 3) return;
    const [r, g, b, a] = parseColor(this.fillStyle);
    const sa = Math.round(a * this.globalAlpha);
    let minX = this.canvas.width;
    let minY = this.canvas.height;
    let maxX = 0;
    let maxY = 0;
    for (const pt of this._path) {
      if (pt.x < minX) minX = pt.x;
      if (pt.y < minY) minY = pt.y;
      if (pt.x > maxX) maxX = pt.x;
      if (pt.y > maxY) maxY = pt.y;
    }
    const x0 = Math.max(0, Math.floor(minX));
    const y0 = Math.max(0, Math.floor(minY));
    const x1 = Math.min(this.canvas.width, Math.ceil(maxX));
    const y1 = Math.min(this.canvas.height, Math.ceil(maxY));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        if (pointInPolygonNonZero(px + 0.5, py + 0.5, this._path)) {
          this._blend((py * this.canvas.width + px) * 4, r, g, b, sa);
        }
      }
    }
  }

  createImageData(w, h) {
    return new SoftwareImageData(w, h);
  }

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
    const [r, g, b, a] = parseColor(this.fillStyle);
    const sa = Math.round(a * this.globalAlpha);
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
        this._blend(
          (ty * this.canvas.width + tx) * 4,
          src._pixels[sidx],
          src._pixels[sidx + 1],
          src._pixels[sidx + 2],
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

  _syncFromClassName(str) {
    this._set.clear();
    for (const part of String(str || '').trim().split(/\s+/)) {
      if (part) this._set.add(part);
    }
  }

  add(...names) {
    for (const n of names) if (n) this._set.add(n);
    this._el._className = Array.from(this._set).join(' ');
  }

  remove(...names) {
    for (const n of names) this._set.delete(n);
    this._el._className = Array.from(this._set).join(' ');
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
    this._el._className = Array.from(this._set).join(' ');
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
    this.parentNode = null;
    this.children = [];
    this._attrs = new Map();
    this._listeners = new Map();
    this._className = '';
    this.classList = new MockClassList(this);
    this._id = '';
    this._textContent = '';
    this._value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.open = false;
    this.style = {};
    this.dataset = {};
  }

  get id() { return this._id; }
  set id(v) {
    this._id = String(v || '');
    if (this._id && this.ownerDocument) {
      this.ownerDocument._byId.set(this._id, this);
    }
  }

  get className() { return this._className; }
  set className(v) {
    this._className = String(v || '');
    this.classList._syncFromClassName(this._className);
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
    this._textContent = '';
    this.children = [];
    if (v) this._textContent = String(v);
  }

  get value() {
    if (this.tagName === 'SELECT' && !this._value && this.children.length > 0) {
      return this.children[0].getAttribute('value') || this.children[0].textContent;
    }
    return this._value;
  }
  set value(v) {
    this._value = String(v ?? '');
  }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  setAttribute(name, val) {
    const k = String(name);
    const s = String(val);
    this._attrs.set(k, s);
    if (k === 'id') this.id = s;
    else if (k === 'class') this.className = s;
    else if (k === 'value') this._value = s;
    else if (k === 'disabled') this.disabled = true;
    else if (k === 'checked') this.checked = true;
    else if (k.startsWith('data-')) {
      const prop = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
      this.dataset[prop] = s;
    }
  }

  getAttribute(name) {
    const k = String(name);
    if (this._attrs.has(k)) return this._attrs.get(k);
    if (k === 'id') return this._id || null;
    if (k === 'class') return this._className || null;
    return null;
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
      preventDefault() { this.defaultPrevented = true; },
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
        const decoded = decodePngToRgba(new Uint8Array(Buffer.from(b64, 'base64')));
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

// Install headless DOM/Canvas globals before importing real frontend modules
const globalDoc = new MockDocument();
globalThis.document = globalDoc;
globalThis.window = {
  devicePixelRatio: 1,
  addEventListener() {},
  removeEventListener() {},
  requestAnimationFrame: (fn) => setTimeout(() => fn(performance.now()), 0),
  cancelAnimationFrame: (id) => clearTimeout(id),
  localStorage: (() => {
    const map = new Map();
    return {
      getItem: (k) => (map.has(k) ? map.get(k) : null),
      setItem: (k, v) => map.set(k, String(v)),
      removeItem: (k) => map.delete(k),
    };
  })(),
};
globalThis.requestAnimationFrame = globalThis.window.requestAnimationFrame;
globalThis.cancelAnimationFrame = globalThis.window.cancelAnimationFrame;
globalThis.ImageData = SoftwareImageData;
globalThis.Image = MockImage;

const { CanvasEngine } = await import('../../web/src/canvas/engine.js');
const { SemanticMaskBuffer } = await import('../../web/src/canvas/semanticMask.js');
const {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
} = await import('../../web/src/storage/projectFormat.js');
const {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} = await import('../../web/src/storage/projectLibraryStore.js');
const {
  GenerationSettingsStore,
  StreamPreviewController,
  ProjectSessionCoordinator,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
  rasterizePolygonToBinaryMask,
  initEditorConnection,
} = await import('../../web/src/editor/index.js');

// =============================================================================
// 2. Live Python `server.gpu_server --backend stub` Subprocess Lifecycle Helpers
// =============================================================================

const ACTIVE_CHILDREN = new Set();

process.on('exit', () => {
  for (const child of ACTIVE_CHILDREN) {
    if (child.exitCode === null && child.signalCode === null) {
      try {
        child.kill('SIGKILL');
      } catch {
        // Ignore
      }
    }
  }
});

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

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err && err.code !== 'ESRCH';
  }
}

async function waitForServerReady(baseUrl, proc, stderrChunks, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null || proc.signalCode !== null) {
      throw new Error(
        `gpu_server exited prematurely (code=${proc.exitCode}, signal=${proc.signalCode}): ` +
          stderrChunks.join('')
      );
    }
    try {
      const res = await fetch(`${baseUrl}/health`);
      if (res.status === 200) {
        const body = await res.json();
        if (body.status === 'ready' || body.status === 'busy') {
          return body;
        }
      }
    } catch {
      // Server still binding / initializing
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  throw new Error(
    `Timed out waiting for gpu_server stub at ${baseUrl}. stderr:\n${stderrChunks.join('')}`
  );
}

async function startLiveGpuServer({
  enableStreamPreview = true,
  stubStepDelayMs = 0,
} = {}) {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const args = [
    '-B',
    '-m',
    'server.gpu_server',
    '--backend',
    'stub',
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--quiet',
  ];
  if (enableStreamPreview) {
    args.push('--enable-stream-preview');
  }
  if (stubStepDelayMs > 0) {
    args.push('--stub-step-delay-ms', String(stubStepDelayMs));
  }

  const proc = spawn('python3', args, {
    cwd: REPO_ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  ACTIVE_CHILDREN.add(proc);

  const stderrChunks = [];
  proc.stderr.on('data', (chunk) => stderrChunks.push(chunk.toString('utf8')));
  proc.stdout.resume();

  const stop = async () => {
    try {
      if (proc.exitCode === null && proc.signalCode === null) {
        const exited = new Promise((resolve) => proc.once('exit', resolve));
        proc.kill('SIGTERM');
        const timeout = new Promise((resolve) => setTimeout(() => resolve('timeout'), 3000));
        const winner = await Promise.race([exited, timeout]);
        if (winner === 'timeout' && proc.exitCode === null && proc.signalCode === null) {
          const killed = new Promise((resolve) => proc.once('exit', resolve));
          proc.kill('SIGKILL');
          await killed;
        }
      }
    } finally {
      ACTIVE_CHILDREN.delete(proc);
    }
  };

  try {
    const health = await waitForServerReady(baseUrl, proc, stderrChunks);
    return {
      pid: proc.pid,
      port,
      baseUrl,
      health,
      proc,
      stop,
    };
  } catch (err) {
    await stop();
    throw err;
  }
}

async function httpJson(baseUrl, method, endpointPath, body = undefined) {
  const init = {
    method,
    headers: {},
  };
  if (body !== undefined) {
    init.headers['Content-Type'] = 'application/json';
    init.body = typeof body === 'string' ? body : JSON.stringify(body);
  }
  const res = await fetch(`${baseUrl}${endpointPath}`, init);
  const text = await res.text();
  return {
    status: res.status,
    body: text ? JSON.parse(text) : null,
  };
}

// =============================================================================
// 3. Headless Editor + Live HTTP Capture Harness
// =============================================================================

function createMemoryStorage() {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => m.set(k, String(v)),
    removeItem: (k) => m.delete(k),
  };
}

function createLiveEditorHarness({
  width = 64,
  height = 64,
  autoStartAutoPreview = false,
  projectSessionCoordinator = null,
  streamPreviewOptions = undefined,
} = {}) {
  const doc = new MockDocument();
  const vpEl = doc.createElement('div');
  const displayCanvas = doc.createElement('canvas');
  vpEl.appendChild(displayCanvas);

  const topbarSlot = doc.createElement('div');
  const toolRailSlot = doc.createElement('div');
  const generationSlot = doc.createElement('div');
  doc.body.appendChild(vpEl);
  doc.body.appendChild(topbarSlot);
  doc.body.appendChild(toolRailSlot);
  doc.body.appendChild(generationSlot);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const httpLog = {
    all: [],
    capabilities: [],
    generate: [],
    cancel: [],
  };

  const wrappedFetch = async (url, init = {}) => {
    const u = String(url);
    const method = (init && init.method) || 'GET';
    let reqBody = null;
    if (init && typeof init.body === 'string' && init.body.length > 0) {
      try {
        reqBody = JSON.parse(init.body);
      } catch {
        reqBody = init.body;
      }
    }
    const res = await fetch(url, init);
    const text = await res.clone().text();
    let resBody = null;
    try {
      resBody = text ? JSON.parse(text) : null;
    } catch {
      resBody = text;
    }
    const entry = { url: u, method, status: res.status, req: reqBody, res: resBody };
    httpLog.all.push(entry);
    if (u.endsWith('/capabilities')) httpLog.capabilities.push(entry);
    if (u.endsWith('/generate')) httpLog.generate.push(entry);
    if (u.includes('/jobs/') && u.endsWith('/cancel')) httpLog.cancel.push(entry);
    return res;
  };

  const decodePng = async (b64) => {
    const decoded = assertValidRgbaPngBase64(b64, width, height);
    return {
      width: decoded.width,
      height: decoded.height,
      naturalWidth: decoded.width,
      naturalHeight: decoded.height,
      _pixels: decoded.pixels,
    };
  };

  const decodePngToCanvas = async (b64) => {
    const decoded = assertValidRgbaPngBase64(b64);
    const c = doc.createElement('canvas');
    c.width = decoded.width;
    c.height = decoded.height;
    c._pixels.set(decoded.pixels);
    return c;
  };

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    projectSession: projectSessionCoordinator,
    slots: {
      topbar: topbarSlot,
      toolRail: toolRailSlot,
      generation: generationSlot,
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
    fetchImpl: wrappedFetch,
    storage: createMemoryStorage(),
    autoStartAutoPreview,
    projectSessionCoordinator,
    decodePng,
    decodePngToCanvas,
    streamPreviewOptions,
  });

  function paintRectWithOptionalMaterial(layer, { x, y, w, h, color, maskIndex = 0 }) {
    layer.drawingCtx.fillStyle = color;
    layer.drawingCtx.fillRect(x, y, w, h);
    if (maskIndex > 0) {
      for (let py = y; py < y + h; py += 1) {
        for (let px = x; px < x + w; px += 1) {
          layer.semanticMask.set(px, py, maskIndex);
        }
      }
    }
  }

  return {
    doc,
    app,
    engine,
    editor,
    httpLog,
    decodePng,
    paintRectWithOptionalMaterial,
    cleanup() {
      editor.destroy();
      engine.destroy();
    },
  };
}

function buildProjectFixture({ layerId = 'layer_01', pixelRgba, globalPrompt }) {
  const drawingPng = makeSolidPngBase64(64, 64, pixelRgba);
  const committedPng = makeSolidPngBase64(64, 64, [0, 0, 0, 0]);
  const mask = new SemanticMaskBuffer(64, 64);
  return {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: '2026-06-01T00:00:00.000Z',
    canvas: { width: 64, height: 64 },
    active_layer_id: layerId,
    layer_seq: 1,
    layers: [
      {
        layer_id: layerId,
        name: 'Layer 1',
        visible: true,
        opacity: 1.0,
        auto_preview_enabled: true,
        edit_revision: 1,
        drawing_png_base64: drawingPng,
        committed_png_base64: committedPng,
        semantic_mask_u16_base64: mask.toBase64(),
      },
    ],
    region_mask_png_base64: null,
    palette: {
      version: 1,
      idSeq: 1,
      maskIndexSeq: 1,
      globalPrompt,
      negativePrompt: '',
      referenceImage: null,
      activeMaterialId: 'mat_01',
      materials: [
        {
          id: 'mat_01',
          maskIndex: 1,
          name: 'Base',
          prompt: globalPrompt,
          color: '#3B82F6',
          palette_colors: ['#3B82F6'],
          opacity: 1.0,
        },
      ],
    },
    settings: {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      generation_strength: 0.55,
      show_previews: true,
      show_semantic_overlay: false,
      brush: { size: 12, opacity: 1.0, color: '#3B82F6', pressure_affects_size: false },
    },
  };
}

// =============================================================================
// 4. Live End-to-End Test Cases
// =============================================================================

test('1. Live capabilities parity & automatic UI/controller fallback: enabled (--enable-stream-preview) vs default-off gpu_server', async () => {
  let enabledSrv = null;
  let defaultOffSrv = null;
  let harness = null;

  try {
    [enabledSrv, defaultOffSrv] = await Promise.all([
      startLiveGpuServer({ enableStreamPreview: true }),
      startLiveGpuServer({ enableStreamPreview: false }),
    ]);

    // 1a. Verify raw GET /capabilities on both real Python subprocesses
    const capOffRes = await httpJson(defaultOffSrv.baseUrl, 'GET', '/capabilities');
    assert.equal(capOffRes.status, 200);
    assert.equal(capOffRes.body.features.stream_diffusion, false);
    assert.equal(capOffRes.body.stream_preview, undefined);
    assert.equal(capOffRes.body.modes.stream_preview, undefined);

    const capOnRes = await httpJson(enabledSrv.baseUrl, 'GET', '/capabilities');
    assert.equal(capOnRes.status, 200);
    assert.equal(capOnRes.body.features.stream_diffusion, true);
    assert.equal(capOnRes.body.stream_preview.supported, true);
    assert.equal(capOnRes.body.stream_preview.supports_reset, true);
    assert.equal(capOnRes.body.stream_preview.similarity_skip_enabled, false);
    assert.equal(capOnRes.body.stream_preview.reset_endpoint, '/stream/reset');
    assert.equal(capOnRes.body.modes.stream_preview.supported, true);
    assert.equal(capOnRes.body.modes.stream_preview.accepts_stream_tags, true);
    assert.equal(capOnRes.body.modes.stream_preview.similarity_skip_enabled, false);

    // 1b. Verify default-off server strictly rejects mode="stream_preview" and stream tags with HTTP 422
    const samplePng = makeSolidPngBase64(64, 64, [139, 90, 43, 255]);
    const offDirectMode = await httpJson(defaultOffSrv.baseUrl, 'POST', '/generate', {
      request_id: 'off-direct-mode-1',
      layer_id: 'layer_01',
      edit_revision: 1,
      mode: 'stream_preview',
      image_png_base64: samplePng,
      global_prompt: 'carved oak wood',
    });
    assert.equal(offDirectMode.status, 422);
    assert.equal(offDirectMode.body.error_code, 'UNSUPPORTED_MODE');

    const offDirectTags = await httpJson(defaultOffSrv.baseUrl, 'POST', '/generate', {
      request_id: 'off-direct-tags-1',
      layer_id: 'layer_01',
      edit_revision: 1,
      mode: 'preview',
      phase: 'stroke_stream',
      stream_mode: 'stream_diffusion',
      image_png_base64: samplePng,
      global_prompt: 'carved oak wood',
    });
    assert.equal(offDirectTags.status, 422);
    assert.equal(offDirectTags.body.error_code, 'UNSUPPORTED_SETTING');

    // 1c. Real ConnectionPanel + GenerationSettingsStore + StreamPreviewController against default-off server
    harness = createLiveEditorHarness({ autoStartAutoPreview: false });
    const { doc, editor, engine, httpLog } = harness;
    const { manager, generationSettings, streamPreview } = editor;

    const selectPreviewMode = doc.getElementById('editor-select-preview-mode');
    const fallbackNote = doc.getElementById('editor-preview-mode-fallback-note');
    const capChips = doc.getElementById('editor-cap-chips');
    const statusEl = doc.getElementById('editor-autopreview-status');
    assert.ok(selectPreviewMode && fallbackNote && capChips && statusEl);

    const srvOffProfile = manager.registerServer({
      name: 'Live Stub Default-Off',
      url: defaultOffSrv.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const srvOnProfile = manager.registerServer({
      name: 'Live Stub Stream-Enabled',
      url: enabledSrv.baseUrl,
      kindHint: 'gpu',
      select: false,
    });

    const connOff = await manager.connect();
    assert.equal(connOff.ok, true);
    assert.equal(generationSettings.supportsStreamDiffusion(), false);
    assert.ok(capChips.textContent.includes('StreamDiffusion: No'));

    // Select Mode C via real UI dropdown -> UI displays fallback note & controller falls back cleanly to B
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(generationSettings.getPreviewMode(), 'stream_diffusion');
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    assert.equal(fallbackNote.classList.contains('is-hidden'), false, 'Fallback note visible when stream_diffusion=false');
    assert.ok(statusEl.textContent.includes('StreamDiffusion (C->B)'));

    const compatOff = streamPreview.getCompatibility();
    assert.equal(compatOff.compatible, false);
    assert.equal(compatOff.effectiveMode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    assert.equal(compatOff.fallbackReason, 'capability_unsupported');
    assert.equal(compatOff.acceptsStreamTags, false);

    // Draw stroke + pen-up against default-off server -> MUST succeed with HTTP 200 and ZERO 422 errors
    const layer = engine.layerStore.getActiveLayer();
    engine.paletteStore.setGlobalPrompt('stylized carved cedar wood');
    streamPreview.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#8B5A2B';
    layer.drawingCtx.fillRect(10, 10, 24, 24);
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();

    streamPreview.commitStrokeEnd({
      layerId: layer.id,
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#D97706';
        layer.drawingCtx.fillRect(34, 14, 4, 12);
        engine.layerStore.incrementEditRevision(layer.id);
      },
    });
    await streamPreview.waitForIdle();

    assert.ok(httpLog.generate.length >= 2, 'Expected during-stroke + pen-up fallback requests');
    for (const call of httpLog.generate) {
      assert.equal(call.status, 200, `Default-off fallback must not return HTTP ${call.status}`);
      assert.equal(call.req.mode, 'preview');
      assert.equal(call.req.phase, undefined, 'Fallback must omit phase tag on unsupported server');
      assert.equal(call.req.stream_mode, undefined, 'Fallback must omit stream_mode tag on unsupported server');
      assert.equal(call.res.applied_settings.stream_preview_applied, false);
      assert.equal(call.res.applied_settings.similarity_skip_enabled, false);
      assertValidRgbaPngBase64(call.res.image_png_base64, 64, 64);
    }
    const offSnap = streamPreview.getMetricsSnapshot();
    assert.ok(offSnap.counters.fallback_to_b >= 1, 'Controller must record C->B fallback');
    assert.equal(offSnap.summary.final_frame_missing_count, 0);
    assert.equal(layer.previewRevision, layer.editRevision);

    // 1d. Switch ConnectionManager to the live --enable-stream-preview server
    const connOn = await manager.selectServer(srvOnProfile.id, { autoConnect: true });
    assert.equal(connOn.ok, true);
    assert.equal(generationSettings.supportsStreamDiffusion(), true);
    assert.equal(
      fallbackNote.classList.contains('is-hidden'),
      true,
      'Fallback note hides when server advertises features.stream_diffusion=true'
    );
    assert.ok(capChips.textContent.includes('StreamDiffusion: Yes'));
    assert.ok(statusEl.textContent.includes('StreamDiffusion (C)'));
    assert.equal(statusEl.textContent.includes('C->B'), false);

    const compatOn = streamPreview.getCompatibility();
    assert.equal(compatOn.compatible, true);
    assert.equal(compatOn.effectiveMode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    assert.equal(compatOn.fallbackReason, null);
    assert.equal(compatOn.acceptsStreamTags, true);
    assert.equal(manager.getSelectedServer().id, srvOnProfile.id);
    assert.notEqual(srvOffProfile.id, srvOnProfile.id);
  } finally {
    if (harness) harness.cleanup();
    const pids = [enabledSrv?.pid, defaultOffSrv?.pid].filter(Boolean);
    await Promise.all([enabledSrv?.stop(), defaultOffSrv?.stop()]);
    for (const pid of pids) {
      assert.equal(isPidAlive(pid), false, `Subprocess PID ${pid} leaked after teardown`);
    }
  }
});

test('2. Continuous drawing frames (pen_down -> pen_move x5 -> pen_up final) + direct mode="stream_preview" over live HTTP', async () => {
  let srv = null;
  let harness = null;

  try {
    srv = await startLiveGpuServer({ enableStreamPreview: true });
    harness = createLiveEditorHarness({ autoStartAutoPreview: false });
    const { doc, editor, engine, httpLog } = harness;
    const { manager, streamPreview } = editor;

    manager.registerServer({
      name: 'Live Stream Stub',
      url: srv.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const connRes = await manager.connect();
    assert.equal(connRes.ok, true);

    const selectPreviewMode = doc.getElementById('editor-select-preview-mode');
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });

    const layer = engine.layerStore.getActiveLayer();
    engine.paletteStore.setGlobalPrompt('hand-painted stylized oak wood lantern');

    // 2a. pen_down -> 5 incremental pen_move frames (incl. 1px thin stroke & eraser nibble) -> pen_up final
    streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: 'stroke-c-1', tool: 'brush' });

    const moves = [
      () => { layer.drawingCtx.fillStyle = '#8B5A2B'; layer.drawingCtx.fillRect(10, 12, 16, 20); },
      () => { layer.drawingCtx.fillStyle = '#9C6644'; layer.drawingCtx.fillRect(26, 12, 12, 20); },
      () => { layer.drawingCtx.fillStyle = '#B08968'; layer.drawingCtx.fillRect(14, 32, 20, 8); },
      // Subtle 1px highlight stroke: must NEVER be skipped (similarity_skip_enabled: false)
      () => { layer.drawingCtx.fillStyle = '#FFF8DC'; layer.drawingCtx.fillRect(20, 20, 1, 1); },
      // Subtle eraser nibble: must NEVER be skipped
      () => { layer.drawingCtx.clearRect(10, 12, 2, 2); },
    ];

    for (let i = 0; i < moves.length; i += 1) {
      moves[i]();
      const rev = engine.layerStore.incrementEditRevision(layer.id);
      assert.equal(rev, i + 1);
      await streamPreview.waitForIdle();
    }

    // pen_up final stroke
    const endRes = streamPreview.commitStrokeEnd({
      layerId: layer.id,
      strokeId: 'stroke-c-1',
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#F59E0B';
        layer.drawingCtx.fillRect(38, 16, 3, 10);
        engine.layerStore.incrementEditRevision(layer.id);
      },
    });
    assert.equal(endRes.dispatched, true);
    await streamPreview.waitForIdle();

    assert.equal(layer.editRevision, 6);
    assert.equal(layer.previewRevision, 6, 'Final pen-up revision must be displayed on previewCanvas');
    assert.ok(layer.previewCanvas, 'Display-only previewCanvas must be populated');

    // Verify all 6 live HTTP requests (5 stroke_stream + 1 pen_up_final)
    assert.equal(httpLog.generate.length, 6, `Expected 5 stroke_stream + 1 pen_up_final, got ${httpLog.generate.length}`);

    const strokeCalls = httpLog.generate.slice(0, 5);
    let prevRev = 0;
    let prevEmittedRev = 0;
    let streamEpoch = null;
    for (let i = 0; i < strokeCalls.length; i += 1) {
      const c = strokeCalls[i];
      assert.equal(c.status, 200);
      assert.equal(c.req.mode, 'preview');
      assert.equal(c.req.phase, STREAM_PHASES.STROKE_STREAM);
      assert.equal(c.req.stream_mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
      assert.ok(c.req.edit_revision > prevRev, 'edit_revision must be strictly monotonic');
      assert.equal(c.res.edit_revision, c.req.edit_revision);
      prevRev = c.req.edit_revision;

      const decoded = assertValidRgbaPngBase64(c.res.image_png_base64, 64, 64);
      // Unpainted corner (0,0) preserves straight alpha === 0
      assert.equal(decoded.pixels[3], 0, 'Transparent background must remain alpha=0');

      const applied = c.res.applied_settings;
      assert.equal(applied.stream_preview_applied, true, `Frame ${i + 1} must execute in Condition C`);
      assert.equal(applied.stream_fallback_reason, null);
      assert.equal(applied.similarity_skip_enabled, false);
      assert.equal(applied.stream_skipped, false, 'Thin/eraser frames must never be skipped');
      assert.equal(applied.stream_unet_calls, 1);
      assert.ok(
        applied.stream_emitted_edit_revision >= prevEmittedRev &&
          applied.stream_emitted_edit_revision <= c.req.edit_revision,
        'Pipelined Stream Batch emitted edit_revision must be monotonic and <= current edit_revision'
      );
      prevEmittedRev = applied.stream_emitted_edit_revision;
      if (streamEpoch === null) {
        streamEpoch = applied.stream_epoch;
      } else {
        assert.equal(applied.stream_epoch, streamEpoch, 'Same-layer continuous stroke shares stream_epoch');
      }
    }
    assert.ok(prevEmittedRev >= 2, 'Stream Batch pipeline must advance emitted revisions across 5 frames');

    const finalCall = httpLog.generate[5];
    assert.equal(finalCall.status, 200);
    assert.equal(finalCall.req.phase, STREAM_PHASES.PEN_UP_FINAL);
    assert.equal(finalCall.req.edit_revision, 6);
    assertValidRgbaPngBase64(finalCall.res.image_png_base64, 64, 64);
    assert.equal(finalCall.res.applied_settings.stream_preview_applied, false);
    assert.equal(finalCall.res.applied_settings.stream_phase, 'pen_up_final');
    assert.equal(finalCall.res.applied_settings.similarity_skip_enabled, false);
    assert.ok(
      finalCall.res.applied_settings.stream_epoch > streamEpoch,
      'pen_up_final must auto-reset server stream state and advance stream_epoch'
    );

    // Verify ConnectionPanel live telemetry DOM updated cleanly
    const statusText = doc.getElementById('editor-autopreview-status').textContent;
    const summaryText = doc.getElementById('editor-metrics-summary').textContent;
    const logText = doc.getElementById('editor-metrics-log').textContent;
    assert.ok(statusText.includes('StreamDiffusion (C)'));
    assert.ok(/edit->display \d+\.\d+ms/.test(statusText), `Expected edit->display in status: ${statusText}`);
    assert.ok(/pen-up->final \d+\.\d+ms/.test(statusText), `Expected pen-up->final in status: ${statusText}`);
    assert.ok(summaryText.includes('Mode stream_diffusion (effective stream_diffusion)'));
    assert.ok(logText.includes('pen_up_final'));

    // 2b. Rapid unawaited burst (5 pen_move edits back-to-back -> immediate pen_up final)
    const beforeBurstLen = httpLog.generate.length;
    streamPreview.notifyStrokeStart({ layerId: layer.id, strokeId: 'stroke-burst', tool: 'brush' });
    for (let k = 0; k < 5; k += 1) {
      layer.drawingCtx.fillStyle = '#D97706';
      layer.drawingCtx.fillRect(12 + k * 3, 44, 2, 2);
      engine.layerStore.incrementEditRevision(layer.id);
    }
    const burstEnd = streamPreview.commitStrokeEnd({
      layerId: layer.id,
      strokeId: 'stroke-burst',
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#FEF08A';
        layer.drawingCtx.fillRect(30, 44, 2, 2);
        engine.layerStore.incrementEditRevision(layer.id);
      },
    });
    assert.equal(burstEnd.dispatched, true);
    await streamPreview.waitForIdle();

    const burstCalls = httpLog.generate.slice(beforeBurstLen);
    assert.equal(
      burstCalls.filter((c) => c.status >= 400 && c.status !== 409).length,
      0,
      'Rapid burst must trigger zero HTTP 400/422/500 errors'
    );
    assert.equal(layer.previewRevision, layer.editRevision, 'Rapid burst must NEVER drop final pen-up frame');
    const snapAfterBurst = streamPreview.getMetricsSnapshot();
    assert.equal(snapAfterBurst.similarity_skip_enabled, false);
    assert.equal(snapAfterBurst.summary.final_frame_missing_count, 0);
    assert.equal(snapAfterBurst.summary.cross_layer_or_project_leak_count, 0);

    // 2c. Direct HTTP `mode="stream_preview"` sequence (5 frames + pen_up_final)
    let directEpoch = null;
    let prevDirectEmitted = 0;
    for (let seq = 1; seq <= 5; seq += 1) {
      const frameImg = makeSolidPngBase64(64, 64, [100 + seq * 10, 80 + seq * 5, 50, 255]);
      const resp = await httpJson(srv.baseUrl, 'POST', '/generate', {
        request_id: `direct-stream-seq-${seq}`,
        layer_id: 'layer_direct_01',
        edit_revision: 100 + seq,
        mode: 'stream_preview',
        image_png_base64: frameImg,
        global_prompt: 'stylized carved wood amulet',
        settings: { steps: 4, strength: 0.55, guidance_scale: 1.5, seed: 42 },
      });
      assert.equal(resp.status, 200);
      assert.equal(resp.body.mode, 'stream_preview');
      assert.equal(resp.body.edit_revision, 100 + seq);
      assertValidRgbaPngBase64(resp.body.image_png_base64, 64, 64);
      assert.equal(resp.body.applied_settings.stream_preview_applied, true);
      assert.equal(resp.body.applied_settings.stream_fallback_reason, null);
      assert.equal(resp.body.applied_settings.similarity_skip_enabled, false);
      assert.equal(resp.body.applied_settings.stream_skipped, false);
      assert.ok(
        resp.body.applied_settings.stream_emitted_edit_revision >= prevDirectEmitted &&
          resp.body.applied_settings.stream_emitted_edit_revision <= 100 + seq
      );
      prevDirectEmitted = resp.body.applied_settings.stream_emitted_edit_revision;
      if (directEpoch === null) {
        directEpoch = resp.body.applied_settings.stream_epoch;
      } else {
        assert.equal(resp.body.applied_settings.stream_epoch, directEpoch);
      }
    }
    assert.ok(prevDirectEmitted >= 102, 'Direct stream_preview pipeline must advance emitted revisions');

    const directFinal = await httpJson(srv.baseUrl, 'POST', '/generate', {
      request_id: 'direct-stream-pen-up-final',
      layer_id: 'layer_direct_01',
      edit_revision: 106,
      mode: 'preview',
      phase: 'pen_up_final',
      image_png_base64: makeSolidPngBase64(64, 64, [160, 110, 60, 255]),
      global_prompt: 'stylized carved wood amulet',
      settings: { steps: 6, strength: 0.55, guidance_scale: 1.5, seed: 42 },
    });
    assert.equal(directFinal.status, 200);
    assertValidRgbaPngBase64(directFinal.body.image_png_base64, 64, 64);
    assert.equal(directFinal.body.applied_settings.stream_preview_applied, false);
    assert.equal(directFinal.body.applied_settings.stream_phase, 'pen_up_final');
    assert.equal(directFinal.body.applied_settings.similarity_skip_enabled, false);
    assert.ok(directFinal.body.applied_settings.stream_epoch > directEpoch);
  } finally {
    if (harness) harness.cleanup();
    const pid = srv?.pid;
    await srv?.stop();
    if (pid) assert.equal(isPidAlive(pid), false, `Subprocess PID ${pid} leaked after teardown`);
  }
});

test('3. POST /stream/reset & automatic resets on layer switch, mode switch, and mid-flight cancellation', async () => {
  let srv = null;
  let harness = null;

  try {
    srv = await startLiveGpuServer({ enableStreamPreview: true, stubStepDelayMs: 60 });
    harness = createLiveEditorHarness({ autoStartAutoPreview: true });
    const { doc, editor, engine, httpLog } = harness;
    const { manager, autoPreview, streamPreview, manualFinish } = editor;

    assert.equal(autoPreview.isRunning(), true, 'AutoPreviewScheduler starts running in Mode A');
    assert.equal(streamPreview.isRunning(), false, 'StreamPreviewController starts stopped in Mode A');

    manager.registerServer({
      name: 'Live Reset Stub',
      url: srv.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const connRes = await manager.connect();
    assert.equal(connRes.ok, true);

    const selectPreviewMode = doc.getElementById('editor-select-preview-mode');
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });

    const layer1 = engine.layerStore.getActiveLayer();
    engine.paletteStore.setGlobalPrompt('stylized carved cedar wood');

    // 3a. Run Condition C stroke on layer1 -> warm server stream queue
    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#8B5A2B';
    layer1.drawingCtx.fillRect(10, 10, 20, 20);
    engine.layerStore.incrementEditRevision(layer1.id);
    await streamPreview.waitForIdle();

    const firstCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(firstCall.status, 200);
    assert.equal(firstCall.res.applied_settings.stream_preview_applied, true);
    const epochL1 = firstCall.res.applied_settings.stream_epoch;

    // 3b. Layer switch: create layer2, switch active layer, verify explicit POST /stream/reset & zero cross-layer leaks
    const addLayerRes = engine.layerStore.addLayer({ name: 'Layer 2', autoPreviewEnabled: true });
    assert.equal(addLayerRes.ok, true);
    const layer2 = addLayerRes.layer;
    engine.layerStore.setActiveLayer(layer2.id);

    const resetLayerRes = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: 'layer_switch',
      clear_prompt_cache: false,
    });
    assert.equal(resetLayerRes.status, 200);
    assert.equal(resetLayerRes.body.api_version, '0.1.0');
    assert.equal(resetLayerRes.body.status, 'reset');
    assert.equal(resetLayerRes.body.reason, 'layer_switch');
    assert.ok(resetLayerRes.body.stream_epoch > epochL1, 'POST /stream/reset must advance stream_epoch');
    assert.ok(resetLayerRes.body.cleared_slots >= 1, 'POST /stream/reset must clear active latent slots');
    const epochAfterLayerReset = resetLayerRes.body.stream_epoch;

    // Draw on layer2 in Condition C
    streamPreview.notifyStrokeStart({ layerId: layer2.id, tool: 'brush' });
    layer2.drawingCtx.fillStyle = '#4A5568';
    layer2.drawingCtx.fillRect(20, 20, 20, 20);
    engine.layerStore.incrementEditRevision(layer2.id);
    await streamPreview.waitForIdle();

    const l2Call = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(l2Call.status, 200);
    assert.equal(l2Call.req.layer_id, layer2.id);
    assert.equal(l2Call.res.applied_settings.stream_preview_applied, true);
    assert.equal(l2Call.res.applied_settings.stream_epoch, epochAfterLayerReset);

    // Switch directly back to layer1 WITHOUT explicit reset -> server MUST auto-reset stream_epoch on layer_id change!
    engine.layerStore.setActiveLayer(layer1.id);
    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#B7791F';
    layer1.drawingCtx.fillRect(14, 14, 10, 10);
    engine.layerStore.incrementEditRevision(layer1.id);
    await streamPreview.waitForIdle();

    const backToL1Call = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(backToL1Call.status, 200);
    assert.equal(backToL1Call.res.applied_settings.stream_preview_applied, true);
    assert.ok(
      backToL1Call.res.applied_settings.stream_epoch > epochAfterLayerReset,
      'Layer switch on server must auto-reset stream state and increment stream_epoch'
    );
    const epochBeforeModeSwitch = backToL1Call.res.applied_settings.stream_epoch;

    // 3c. Mode switch: stream_diffusion -> low_latency_sdxl (Mode B) + explicit POST /stream/reset
    selectPreviewMode.value = 'low_latency_sdxl';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(streamPreview.mode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);

    const resetModeRes = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: 'mode_switch',
      clear_prompt_cache: false,
    });
    assert.equal(resetModeRes.status, 200);
    assert.equal(resetModeRes.body.status, 'reset');
    assert.equal(resetModeRes.body.reason, 'mode_switch');
    assert.ok(resetModeRes.body.stream_epoch > epochBeforeModeSwitch);

    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#C05621';
    layer1.drawingCtx.fillRect(16, 16, 8, 8);
    engine.layerStore.incrementEditRevision(layer1.id);
    await streamPreview.waitForIdle();
    const modeBCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(modeBCall.status, 200);
    assert.equal(modeBCall.req.phase, undefined);
    assert.equal(modeBCall.res.applied_settings.stream_preview_applied, false);

    // 3d. Mode switch: stream_diffusion -> ManualFinishController (mode="finish") auto-resets server stream state
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });

    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#975A16';
    layer1.drawingCtx.fillRect(18, 18, 8, 8);
    engine.layerStore.incrementEditRevision(layer1.id);
    await streamPreview.waitForIdle();
    const beforeFinishCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(beforeFinishCall.res.applied_settings.stream_preview_applied, true);
    const epochBeforeFinish = beforeFinishCall.res.applied_settings.stream_epoch;

    const finishRes = await manualFinish.generateFinish({ scope: 'whole' });
    assert.equal(finishRes.status, 'ready');
    const finishHttp = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(finishHttp.status, 200);
    assert.equal(finishHttp.req.mode, 'finish');
    assert.equal(finishHttp.res.applied_settings.stream_preview_applied, false);
    assert.ok(
      finishHttp.res.applied_settings.stream_epoch > epochBeforeFinish,
      'Switching from stream_preview -> finish must auto-reset server stream state'
    );
    await manualFinish.cancelCandidate();

    // 3e. Mode switch to poll_5s (Mode A): mutual exclusion (streamPreview stops, autoPreview runs)
    selectPreviewMode.value = 'poll_5s';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(streamPreview.isRunning(), false);
    assert.equal(autoPreview.isRunning(), true);

    // 3f. Mid-flight cancellation resets server stream state cleanly and recovers on next stroke
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(autoPreview.isRunning(), false);
    assert.equal(streamPreview.isRunning(), true);

    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#744210';
    layer1.drawingCtx.fillRect(20, 20, 6, 6);
    engine.layerStore.incrementEditRevision(layer1.id);
    assert.ok(manager.getActiveJobs().length >= 1, 'Expected active in-flight stream job before stopGeneration()');
    const healthDeadline = Date.now() + 500;
    while (Date.now() < healthDeadline) {
      const h = await httpJson(srv.baseUrl, 'GET', '/health');
      if (h.status === 200 && h.body.status === 'busy') break;
      await new Promise((r) => setTimeout(r, 10));
    }
    const stopRes = await manager.stopGeneration();
    await streamPreview.waitForIdle();
    assert.ok(stopRes.count >= 1, 'stopGeneration() must cancel the active in-flight stream job');
    assert.ok(httpLog.cancel.length >= 1, 'Cancel endpoint POST /jobs/{id}/cancel must be called');
    assert.equal(httpLog.cancel[httpLog.cancel.length - 1].status, 200, 'Live cancel must return HTTP 200');

    // Next stroke MUST recover cleanly with HTTP 200 Condition C
    const countBeforeRecover = httpLog.generate.length;
    streamPreview.notifyStrokeStart({ layerId: layer1.id, tool: 'brush' });
    layer1.drawingCtx.fillStyle = '#D69E2E';
    layer1.drawingCtx.fillRect(22, 22, 6, 6);
    engine.layerStore.incrementEditRevision(layer1.id);
    await streamPreview.waitForIdle();
    assert.ok(httpLog.generate.length > countBeforeRecover);
    const recoverCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(recoverCall.status, 200);
    assert.equal(recoverCall.res.applied_settings.stream_preview_applied, true);
    assertValidRgbaPngBase64(recoverCall.res.image_png_base64, 64, 64);

    // 3g. Explicit POST /stream/reset edge cases (empty body, clear_prompt_cache=true, invalid 400)
    const emptyReset = await fetch(`${srv.baseUrl}/stream/reset`, { method: 'POST' });
    assert.equal(emptyReset.status, 200);
    const emptyResetBody = await emptyReset.json();
    assert.equal(emptyResetBody.status, 'reset');
    assert.equal(emptyResetBody.reason, 'http_reset');

    const fullReset = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: 'full_cache_flush',
      clear_prompt_cache: true,
    });
    assert.equal(fullReset.status, 200);
    assert.equal(fullReset.body.status, 'reset');
    assert.equal(fullReset.body.reason, 'full_cache_flush');
    assert.ok(fullReset.body.stream_epoch > emptyResetBody.stream_epoch);

    const invalidReset = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: '',
      clear_prompt_cache: 'not-a-bool',
    });
    assert.equal(invalidReset.status, 400);
    assert.equal(invalidReset.body.error_code, 'INVALID_FIELD_TYPE');
    assert.equal(streamPreview.getMetricsSnapshot().summary.cross_layer_or_project_leak_count, 0);
  } finally {
    if (harness) harness.cleanup();
    const pid = srv?.pid;
    await srv?.stop();
    if (pid) assert.equal(isPidAlive(pid), false, `Subprocess PID ${pid} leaked after teardown`);
  }
});

test('4. #93 Main Menu (autoStart: false) & Project Switch isolation + POST /stream/reset (0 background frames, 0 cross-project leaks)', async () => {
  let srv = null;
  let harness = null;
  let coordinator = null;
  let libraryStore = null;
  let standaloneCtrl = null;

  try {
    srv = await startLiveGpuServer({ enableStreamPreview: true, stubStepDelayMs: 35 });

    // 4a. Prepare real #93 ProjectLibraryStore + two projects sharing IDENTICAL layer ID `layer_01`
    libraryStore = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter(),
    });
    const projA = await libraryStore.createProject({
      name: 'Potion Project A',
      projectData: buildProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [220, 40, 80, 255],
        globalPrompt: 'ruby crystal potion bottle',
      }),
    });
    const projB = await libraryStore.createProject({
      name: 'Sapphire Project B',
      projectData: buildProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [40, 120, 240, 255],
        globalPrompt: 'sapphire ice gem shard',
      }),
    });

    // 4b. Mount full editor starting on Main Menu with autoStartAutoPreview: false
    harness = createLiveEditorHarness({ autoStartAutoPreview: false });
    const { doc, app, editor, engine, httpLog, decodePng } = harness;
    const { manager, generationSettings, autoPreview, streamPreview } = editor;

    coordinator = new ProjectSessionCoordinator({
      libraryStore,
      app,
      connectionManager: manager,
      generationSettings,
      autoPreview,
      manualFinish: editor.manualFinish,
      initialView: 'menu',
      decodePng,
      autoSaveEnabled: false,
    });
    app.projectSession = coordinator;

    // Also verify a standalone StreamPreviewController with autoStart: false blocks background frames until start()
    standaloneCtrl = new StreamPreviewController({
      engine,
      layerStore: engine.layerStore,
      paletteStore: engine.paletteStore,
      connectionManager: manager,
      generationSettings,
      projectSessionCoordinator: coordinator,
      mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
      decodePng,
      autoStart: false,
    });
    assert.equal(standaloneCtrl.isRunning(), false, 'autoStart: false must keep controller stopped');

    manager.registerServer({
      name: 'Live #93 Stream Stub',
      url: srv.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const connRes = await manager.connect();
    assert.equal(connRes.ok, true);
    assert.equal(generationSettings.supportsStreamDiffusion(), true);
    assert.equal(coordinator.view, 'menu');
    assert.equal(autoPreview.isRunning(), false);

    // Select stream_diffusion while on Main Menu -> ZERO background frames allowed on Main Menu!
    const selectPreviewMode = doc.getElementById('editor-select-preview-mode');
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });

    const menuLayer = engine.layerStore.getActiveLayer();
    menuLayer.drawingCtx.fillStyle = '#FF0000';
    menuLayer.drawingCtx.fillRect(5, 5, 8, 8);
    engine.layerStore.incrementEditRevision(menuLayer.id);
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(
      httpLog.generate.length,
      0,
      'autoStart: false and Main Menu view must prevent ALL background /generate frames'
    );

    // Destroy standaloneCtrl so only the main editor streamPreview dispatches once inside a project
    standaloneCtrl.destroy();
    standaloneCtrl = null;

    // 4c. Open Project A from Main Menu -> STILL zero auto-dispatched frames on project load!
    const openA = await coordinator.requestSwitchProject(projA.id);
    assert.equal(openA.ok, true);
    assert.equal(coordinator.view, 'editor');
    assert.equal(coordinator.activeProjectId, projA.id);
    await editor.resetForProjectSwitch();
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(httpLog.generate.length, 0, 'Opening Project A must NOT auto-start background inference');

    // Draw Condition C stroke on Project A's layer_01 -> HTTP 200 stream_preview_applied=true
    const layerA = engine.layerStore.getLayer('layer_01');
    assert.ok(layerA);
    streamPreview.notifyStrokeStart({ layerId: 'layer_01', tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#DC2626';
    layerA.drawingCtx.fillRect(10, 10, 20, 20);
    engine.layerStore.incrementEditRevision('layer_01');
    await streamPreview.waitForIdle();

    assert.equal(httpLog.generate.length, 1);
    assert.equal(httpLog.generate[0].status, 200);
    assert.equal(httpLog.generate[0].res.applied_settings.stream_preview_applied, true);
    const epochProjA = httpLog.generate[0].res.applied_settings.stream_epoch;

    // 4d. Kick off an in-flight stroke on Project A, then switch mid-flight to Project B (also `layer_01`) + POST /stream/reset
    streamPreview.notifyStrokeStart({ layerId: 'layer_01', tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#991B1B';
    layerA.drawingCtx.fillRect(30, 30, 12, 12);
    engine.layerStore.incrementEditRevision('layer_01');
    assert.ok(manager.getActiveJobs().length >= 1, 'Project A stream request must be actively in-flight before switch');
    // Immediately switch to Project B while Project A frame is in-flight!
    const switchB = await coordinator.requestSwitchProject(projB.id, { unsavedDecision: 'discard' });
    assert.equal(switchB.ok, true);
    assert.equal(coordinator.activeProjectId, projB.id);
    await editor.resetForProjectSwitch();
    assert.ok(httpLog.cancel.length >= 1, 'In-flight Project A request must be cancelled on project switch');

    const resetProjRes = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: 'project_switch',
      clear_prompt_cache: true,
    });
    assert.equal(resetProjRes.status, 200);
    assert.equal(resetProjRes.body.status, 'reset');
    assert.equal(resetProjRes.body.reason, 'project_switch');
    assert.ok(resetProjRes.body.stream_epoch > epochProjA);
    const epochAfterProjSwitch = resetProjRes.body.stream_epoch;

    // Wait for any cancelled in-flight Project A promise to settle cleanly
    await streamPreview.waitForIdle();

    // Shared GPU connection MUST remain alive across #93 project switches!
    assert.equal(manager.isConnected(), true, 'Shared GPU connection stays connected across project switch');
    const layerB = engine.layerStore.getLayer('layer_01');
    assert.ok(layerB, 'Project B also owns layer_01');
    assert.equal(
      layerB.previewCanvas,
      null,
      'Project A response must NEVER leak onto Project B even with identical layer_01'
    );

    const genCountBeforeProjBDraw = httpLog.generate.length;

    // Draw a fresh Condition C stroke on Project B -> succeeds cleanly at new post-reset stream_epoch
    streamPreview.notifyStrokeStart({ layerId: 'layer_01', tool: 'brush' });
    layerB.drawingCtx.fillStyle = '#2563EB';
    layerB.drawingCtx.fillRect(14, 14, 18, 18);
    engine.layerStore.incrementEditRevision('layer_01');
    await streamPreview.waitForIdle();

    assert.equal(httpLog.generate.length, genCountBeforeProjBDraw + 1);
    const projBCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(projBCall.status, 200);
    assert.equal(projBCall.res.applied_settings.stream_preview_applied, true);
    assert.equal(projBCall.res.applied_settings.stream_epoch, epochAfterProjSwitch);
    assertValidRgbaPngBase64(projBCall.res.image_png_base64, 64, 64);

    // 4e. Return to Main Menu + POST /stream/reset -> zero background frames while on Main Menu
    const backMenu = await coordinator.returnToMenu({ unsavedDecision: 'discard' });
    assert.equal(backMenu.ok, true);
    assert.equal(coordinator.view, 'menu');
    const menuResetRes = await httpJson(srv.baseUrl, 'POST', '/stream/reset', {
      reason: 'return_to_menu',
      clear_prompt_cache: false,
    });
    assert.equal(menuResetRes.status, 200);
    assert.ok(menuResetRes.body.stream_epoch > epochAfterProjSwitch);

    const genCountAtMenu = httpLog.generate.length;
    layerB.drawingCtx.fillStyle = '#60A5FA';
    layerB.drawingCtx.fillRect(2, 2, 4, 4);
    engine.layerStore.incrementEditRevision('layer_01');
    await new Promise((r) => setTimeout(r, 80));
    assert.equal(httpLog.generate.length, genCountAtMenu, 'Zero background frames after returning to Main Menu');
    assert.equal(streamPreview.getMetricsSnapshot().summary.cross_layer_or_project_leak_count, 0);
  } finally {
    if (standaloneCtrl) standaloneCtrl.destroy();
    if (coordinator) coordinator.destroy();
    if (harness) harness.cleanup();
    if (libraryStore) libraryStore.close();
    const pid = srv?.pid;
    await srv?.stop();
    if (pid) assert.equal(isPidAlive(pid), false, `Subprocess PID ${pid} leaked after teardown`);
  }
});

test('5. Multi-material / reference-attached Condition C -> B fallback without HTTP errors & bit-for-bit outside-lasso pixel invariance', async () => {
  let srv = null;
  let harness = null;

  try {
    srv = await startLiveGpuServer({ enableStreamPreview: true });
    harness = createLiveEditorHarness({ autoStartAutoPreview: false });
    const { doc, editor, engine, httpLog, paintRectWithOptionalMaterial } = harness;
    const { manager, streamPreview, manualFinish } = editor;

    manager.registerServer({
      name: 'Live Fallback & Lasso Stub',
      url: srv.baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const connRes = await manager.connect();
    assert.equal(connRes.ok, true);

    const selectPreviewMode = doc.getElementById('editor-select-preview-mode');
    selectPreviewMode.value = 'stream_diffusion';
    selectPreviewMode.dispatchEvent({ type: 'change', bubbles: true });

    const layer = engine.layerStore.getActiveLayer();
    const ps = engine.paletteStore;
    ps.setGlobalPrompt('stylized RPG sword handle');

    // Ensure at least two distinct materials exist in PaletteStore
    const mats = ps.getMaterials();
    const matWood = mats[0];
    const matMetal =
      mats.length >= 2
        ? mats[1]
        : ps.addMaterial({
            name: 'Metal',
            prompt: 'brushed silver steel',
            color: '#94A3B8',
          });

    // 5a. Multi-material (>=2 painted materials) -> graceful Condition C -> B fallback (frontend + server)
    paintRectWithOptionalMaterial(layer, {
      x: 8,
      y: 12,
      w: 24,
      h: 40,
      color: matWood.color,
      maskIndex: matWood.maskIndex,
    });
    paintRectWithOptionalMaterial(layer, {
      x: 32,
      y: 12,
      w: 24,
      h: 40,
      color: matMetal.color,
      maskIndex: matMetal.maskIndex,
    });

    const multiCompat = streamPreview.getCompatibility(layer);
    assert.equal(multiCompat.compatible, false);
    assert.equal(multiCompat.effectiveMode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    assert.equal(multiCompat.fallbackReason, 'multi_material_unsupported');

    streamPreview.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();
    streamPreview.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
    await streamPreview.waitForIdle();

    const multiClientCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(multiClientCall.status, 200);
    assert.equal(multiClientCall.res.applied_settings.stream_preview_applied, false);
    assert.equal(
      multiClientCall.res.applied_settings.regional_conditioning_strategy,
      'regional_multidiffusion'
    );
    assert.equal(multiClientCall.res.applied_settings.similarity_skip_enabled, false);
    assertValidRgbaPngBase64(multiClientCall.res.image_png_base64, 64, 64);

    // Also verify server-side Condition C -> B fallback when sending direct mode="stream_preview" with 2 materials
    const multiApiInput = engine.layerStore.exportLayerApiInput(layer.id);
    const multiDirectRes = await httpJson(srv.baseUrl, 'POST', '/generate', {
      request_id: 'direct-fb-multi-1',
      layer_id: multiApiInput.layer_id,
      edit_revision: multiApiInput.edit_revision,
      mode: 'stream_preview',
      image_png_base64: multiApiInput.image_png_base64,
      global_prompt: multiApiInput.global_prompt,
      materials: multiApiInput.materials,
    });
    assert.equal(multiDirectRes.status, 200);
    assert.equal(multiDirectRes.body.applied_settings.stream_preview_applied, false);
    assert.equal(
      multiDirectRes.body.applied_settings.stream_fallback_reason,
      'UNSUPPORTED_MULTI_MATERIAL_IN_STREAM_BATCH'
    );
    assert.equal(multiDirectRes.body.applied_settings.stream_phase, 'condition_b_fallback');
    assert.equal(multiDirectRes.body.applied_settings.similarity_skip_enabled, false);
    assertValidRgbaPngBase64(multiDirectRes.body.image_png_base64, 64, 64);

    // 5b. Global Reference Image attached on single-material layer -> graceful C -> B fallback
    layer.drawingCtx.clearRect(0, 0, 64, 64);
    layer.semanticMask.clear();
    paintRectWithOptionalMaterial(layer, {
      x: 10,
      y: 10,
      w: 44,
      h: 44,
      color: matWood.color,
      maskIndex: matWood.maskIndex,
    });
    const refPngB64 = makeSolidPngBase64(64, 64, [210, 140, 50, 255]);
    ps.setReferenceImage({
      image_png_base64: refPngB64,
      mode: 'style',
      weight: 0.65,
    });

    const refCompat = streamPreview.getCompatibility(layer);
    assert.equal(refCompat.compatible, false);
    assert.equal(refCompat.fallbackReason, 'reference_image_unsupported');

    streamPreview.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();
    streamPreview.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
    await streamPreview.waitForIdle();

    const refClientCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(refClientCall.status, 200);
    assert.equal(refClientCall.res.applied_settings.stream_preview_applied, false);
    assert.equal(refClientCall.res.applied_settings.reference_image_applied, true);
    assertValidRgbaPngBase64(refClientCall.res.image_png_base64, 64, 64);

    // Direct server-side fallback for global reference in mode="stream_preview"
    const refApiInput = engine.layerStore.exportLayerApiInput(layer.id);
    const refDirectRes = await httpJson(srv.baseUrl, 'POST', '/generate', {
      request_id: 'direct-fb-gref-1',
      layer_id: refApiInput.layer_id,
      edit_revision: refApiInput.edit_revision,
      mode: 'stream_preview',
      image_png_base64: refApiInput.image_png_base64,
      global_prompt: refApiInput.global_prompt,
      materials: refApiInput.materials,
      reference_image: refApiInput.reference_image,
    });
    assert.equal(refDirectRes.status, 200);
    assert.equal(refDirectRes.body.applied_settings.stream_preview_applied, false);
    assert.equal(
      refDirectRes.body.applied_settings.stream_fallback_reason,
      'UNSUPPORTED_GLOBAL_REFERENCE_IMAGE_IN_STREAM_BATCH'
    );
    assert.equal(refDirectRes.body.applied_settings.reference_image_applied, true);
    assertValidRgbaPngBase64(refDirectRes.body.image_png_base64, 64, 64);

    // 5c. Legacy saved Per-Material Reference in PaletteStore -> client keeps Condition C compatible & never transmits it (#156),
    // while raw direct server API mode="stream_preview" with materials[].reference still falls back cleanly on server.
    ps.setReferenceImage(null);
    const legacyMatRefPng = makeSolidPngBase64(64, 64, [180, 90, 40, 255]);
    ps.setMaterialReference(matWood.id, {
      image_png_base64: legacyMatRefPng,
      mode: 'texture',
      weight: 0.7,
    });

    const matRefCompat = streamPreview.getCompatibility(layer);
    assert.equal(matRefCompat.compatible, true);
    assert.equal(matRefCompat.fallbackReason, null);
    assert.equal(matRefCompat.effectiveMode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);

    streamPreview.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();
    const matRefDuringCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(matRefDuringCall.status, 200);
    assert.equal(matRefDuringCall.res.applied_settings.stream_preview_applied, true);
    assert.equal(matRefDuringCall.res.applied_settings.reference_image_applied, false);
    for (const m of matRefDuringCall.req.materials || []) {
      assert.equal('reference' in m, false);
      assert.equal('reference_image' in m, false);
    }

    streamPreview.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
    await streamPreview.waitForIdle();

    const matRefClientCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(matRefClientCall.status, 200);
    assert.equal(matRefClientCall.res.applied_settings.stream_preview_applied, false);
    assert.equal(matRefClientCall.res.applied_settings.reference_image_applied, false);
    for (const m of matRefClientCall.req.materials || []) {
      assert.equal('reference' in m, false);
      assert.equal('reference_image' in m, false);
    }

    // Client payload helper strips per-material references (#156)
    const matRefInput = engine.layerStore.exportLayerApiInput(layer.id);
    const matRefOverlay = manager.applyMaterialReferencesToPayload({
      request_id: 'client-strip-mref-1',
      layer_id: matRefInput.layer_id,
      edit_revision: matRefInput.edit_revision,
      mode: 'stream_preview',
      image_png_base64: matRefInput.image_png_base64,
      global_prompt: matRefInput.global_prompt,
      materials: matRefInput.materials,
    });
    for (const m of matRefOverlay.payload.materials || []) {
      assert.equal('reference' in m, false);
      assert.equal('reference_image' in m, false);
    }

    // Direct raw server-side fallback test for per-material reference in mode="stream_preview"
    const rawMaterialsWithRef = matRefInput.materials.map((m) =>
      m.id === matWood.id
        ? { ...m, reference: { image_png_base64: legacyMatRefPng, mode: 'texture', weight: 0.7 } }
        : m
    );
    const matRefDirectRes = await httpJson(srv.baseUrl, 'POST', '/generate', {
      request_id: 'direct-fb-mref-1',
      layer_id: matRefInput.layer_id,
      edit_revision: matRefInput.edit_revision,
      mode: 'stream_preview',
      image_png_base64: matRefInput.image_png_base64,
      global_prompt: matRefInput.global_prompt,
      materials: rawMaterialsWithRef,
    });
    assert.equal(matRefDirectRes.status, 200);
    assert.equal(matRefDirectRes.body.applied_settings.stream_preview_applied, false);
    assert.equal(
      matRefDirectRes.body.applied_settings.stream_fallback_reason,
      'UNSUPPORTED_PER_MATERIAL_REFERENCE_IMAGE_IN_STREAM_BATCH'
    );
    assert.equal(matRefDirectRes.body.applied_settings.reference_image_applied, true);
    assertValidRgbaPngBase64(matRefDirectRes.body.image_png_base64, 64, 64);

    // Zero HTTP 4xx/5xx errors across ALL controller calls so far
    assert.equal(
      httpLog.generate.filter((c) => c.status >= 400).length,
      0,
      'All fallback requests must succeed cleanly with zero HTTP errors'
    );
    assert.ok(streamPreview.getMetricsSnapshot().counters.fallback_to_b >= 2);

    // 5d. Lasso selection (`region_mask_png_base64`): C -> B fallback + bit-for-bit outside-lasso pixel invariance
    ps.clearMaterialReference(matWood.id);
    layer.drawingCtx.clearRect(0, 0, 64, 64);
    layer.semanticMask.clear();
    // Paint a broad textured block across [8..56, 8..56] so both inside-lasso and outside-lasso have painted pixels
    paintRectWithOptionalMaterial(layer, {
      x: 8,
      y: 8,
      w: 48,
      h: 48,
      color: '#8B5A2B',
      maskIndex: 0,
    });
    layer.drawingCtx.fillStyle = '#3B82F6';
    layer.drawingCtx.fillRect(10, 10, 10, 10); // painted landmark strictly outside lasso [20..44]
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();

    // Rasterize a canonical binary lasso mask strictly covering [20..44, 20..44]
    const lassoPoly = [
      { x: 20, y: 20 },
      { x: 44, y: 20 },
      { x: 44, y: 44 },
      { x: 20, y: 44 },
    ];
    const { canvas: lassoMaskCanvas, pixelCount } = rasterizePolygonToBinaryMask(
      lassoPoly,
      64,
      64,
      { createCanvas: (w, h) => { const c = doc.createElement('canvas'); c.width = w; c.height = h; return c; } }
    );
    assert.ok(pixelCount > 400, `Expected non-empty lasso polygon mask, got ${pixelCount} px`);

    const beforeSketchPixels = new Uint8ClampedArray(
      engine.layerStore.getLayerCompositeCanvas(layer.id)._pixels
    );
    const maskPixels = lassoMaskCanvas._pixels;
    const lassoInput = engine.layerStore.exportLayerApiInput(layer.id, {
      regionMaskCanvas: lassoMaskCanvas,
    });
    assert.ok(lassoInput.region_mask_png_base64, 'Lasso mask PNG must be exported');

    // Direct mode="stream_preview" with lasso region_mask_png_base64 -> server C -> B fallback + 0px outside drift!
    const lassoStreamRes = await httpJson(srv.baseUrl, 'POST', '/generate', {
      request_id: 'direct-fb-lasso-1',
      layer_id: lassoInput.layer_id,
      edit_revision: lassoInput.edit_revision,
      mode: 'stream_preview',
      image_png_base64: lassoInput.image_png_base64,
      global_prompt: 'ornate gilded golden filigree wood carving',
      region_mask_png_base64: lassoInput.region_mask_png_base64,
      settings: { steps: 4, strength: 0.75, guidance_scale: 1.5, seed: 42 },
    });
    assert.equal(lassoStreamRes.status, 200);
    assert.equal(lassoStreamRes.body.applied_settings.stream_preview_applied, false);
    assert.equal(
      lassoStreamRes.body.applied_settings.stream_fallback_reason,
      'UNSUPPORTED_REGION_MASK_IN_STREAM_BATCH'
    );
    assert.equal(lassoStreamRes.body.applied_settings.region_mask_applied, true);
    assert.equal(lassoStreamRes.body.applied_settings.similarity_skip_enabled, false);

    const lassoDecoded = assertValidRgbaPngBase64(lassoStreamRes.body.image_png_base64, 64, 64);
    let outsideChangedServer = 0;
    let insideChangedServer = 0;
    for (let i = 0; i < 64 * 64; i += 1) {
      const o = i * 4;
      const inLasso = maskPixels[o + 3] > 0;
      const diff =
        lassoDecoded.pixels[o] !== beforeSketchPixels[o] ||
        lassoDecoded.pixels[o + 1] !== beforeSketchPixels[o + 1] ||
        lassoDecoded.pixels[o + 2] !== beforeSketchPixels[o + 2] ||
        lassoDecoded.pixels[o + 3] !== beforeSketchPixels[o + 3];
      if (!inLasso && diff) outsideChangedServer += 1;
      if (inLasso && diff) insideChangedServer += 1;
    }
    assert.equal(outsideChangedServer, 0, 'Direct stream_preview lasso fallback must keep 100% of outside-lasso pixels unchanged');
    assert.ok(insideChangedServer > 0, 'Inside-lasso pixels must be stylized');

    // Also verify real ManualFinishController (scope="lasso") + confirmCandidate() + 1-step Undo against live server
    const finishLassoRes = await manualFinish.generateFinish({
      layerId: layer.id,
      scope: 'lasso',
      regionMaskCanvas: lassoMaskCanvas,
      globalPrompt: 'ornate gilded golden filigree wood carving',
      settings: { strength: 0.8 },
    });
    assert.equal(finishLassoRes.status, 'ready');
    const commitRes = manualFinish.confirmCandidate();
    assert.equal(commitRes.ok, true);

    const afterCommitPixels = new Uint8ClampedArray(
      engine.layerStore.getLayerCompositeCanvas(layer.id)._pixels
    );
    let outsideChangedCommit = 0;
    let insideChangedCommit = 0;
    for (let i = 0; i < 64 * 64; i += 1) {
      const o = i * 4;
      const inLasso = maskPixels[o + 3] > 0;
      const diff =
        afterCommitPixels[o] !== beforeSketchPixels[o] ||
        afterCommitPixels[o + 1] !== beforeSketchPixels[o + 1] ||
        afterCommitPixels[o + 2] !== beforeSketchPixels[o + 2] ||
        afterCommitPixels[o + 3] !== beforeSketchPixels[o + 3];
      if (!inLasso && diff) outsideChangedCommit += 1;
      if (inLasso && diff) insideChangedCommit += 1;
    }
    assert.equal(outsideChangedCommit, 0, 'Committed lasso finish must keep outside-lasso pixels bit-for-bit identical');
    assert.ok(insideChangedCommit > 0, 'Committed lasso finish must update inside-lasso pixels');

    // 1-step Undo restores exact pre-commit artwork bit-for-bit
    const undoEntry = engine.history.undo();
    assert.ok(undoEntry && undoEntry.type === 'commit', '1-step Undo must revert the lasso commit entry');
    const afterUndoPixels = engine.layerStore.getLayerCompositeCanvas(layer.id)._pixels;
    let undoDiff = 0;
    for (let i = 0; i < beforeSketchPixels.length; i += 1) {
      if (afterUndoPixels[i] !== beforeSketchPixels[i]) undoDiff += 1;
    }
    assert.equal(undoDiff, 0, '1-step Undo must restore pre-commit canvas bit-for-bit');

    // 5e. After clearing multi-material / references / lasso, Condition C resumes cleanly on live server
    assert.equal(streamPreview.getCompatibility(layer).compatible, true);
    streamPreview.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#F59E0B';
    layer.drawingCtx.fillRect(28, 28, 4, 4);
    engine.layerStore.incrementEditRevision(layer.id);
    await streamPreview.waitForIdle();
    const resumedCall = httpLog.generate[httpLog.generate.length - 1];
    assert.equal(resumedCall.status, 200);
    assert.equal(resumedCall.res.applied_settings.stream_preview_applied, true);
    assert.equal(resumedCall.res.applied_settings.stream_fallback_reason, null);
    assert.equal(resumedCall.res.applied_settings.similarity_skip_enabled, false);
  } finally {
    if (harness) harness.cleanup();
    const pid = srv?.pid;
    await srv?.stop();
    if (pid) assert.equal(isPidAlive(pid), false, `Subprocess PID ${pid} leaked after teardown`);
  }
});
