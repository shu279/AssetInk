/**
 * Comprehensive E2E test suite for Issue #251:
 * Unified `Export` Studio Tab (Quality + Target + 1-Click Auto-Save PNG / ZIP).
 *
 * Covers:
 * 1. Single unified `Export` dock tab (replaces split `Final Render` + `Save & Export`),
 *    exact icon / aria-label / tooltip / header parity, zero `.assetink.json` card in editor
 *    sidebar, intact auto-save & save-failure recovery download, and responsive CSS rules.
 * 2. Offline `Original` Composite 1-click Export -> auto transparent RGBA PNG download
 *    with bottom-to-top stacking, opacity preservation, hidden/preview/selection exclusion,
 *    fallback link, zero server calls, and zero mutation to canvas/history/masks.
 * 3. Offline `Original` Individual Layers 1-click Export -> Select All / Deselect All toggle,
 *    0-layer guard, single-layer PNG auto-download, multi-layer ZIP archive auto-download
 *    verified with Python `zipfile` (CRC-32, UTF-8, case-insensitive deduplicated filenames,
 *    aligned origins, isolated pixels), and fallback ZIP + per-PNG re-download links.
 * 4. Connected AI `Standard (1024)` & tiled `Max (4096)` targeted 1-click Export ->
 *    aspect-ratio output dimensions, strict no-silent-downgrade when capabilities change or
 *    disconnect, live progress + Cancel button state, and targeted-layer-only server requests.
 * 5. Abort & safety guards: Cancel, server error, mid-render edit, project switch, and active
 *    transform NEVER auto-download partial or stale files and cleanly revoke fallback URLs.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { createAssetInkApp } from '../../web/src/app.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} from '../../web/src/storage/projectLibraryStore.js';
import { WORKSPACE_VIEWS } from '../../web/src/editor/projectSessionCoordinator.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');
const EDITOR_CSS_PATH = path.join(REPO_ROOT, 'web', 'src', 'editor', 'editor.css');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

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
    const rowOff = y * (stride + 1);
    raw[rowOff] = 0;
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), rowOff + 1);
  }
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const cIend = makePngChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(PNG_SIG.length + cIhdr.length + cIdat.length + cIend.length);
  let p = 0;
  for (const part of [PNG_SIG, cIhdr, cIdat, cIend]) {
    out.set(part, p);
    p += part.length;
  }
  return out;
}

function decodePngToRgba(bytes) {
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('Invalid PNG signature');
  }
  let off = 8;
  let width = 0;
  let height = 0;
  const idats = [];
  while (off < bytes.length) {
    const len = readU32BE(bytes, off);
    const type = String.fromCharCode(bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]);
    const payload = bytes.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
    } else if (type === 'IDAT') {
      idats.push(payload);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  const total = idats.reduce((s, c) => s + c.length, 0);
  const joined = new Uint8Array(total);
  let p = 0;
  for (const c of idats) {
    joined.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(joined);
  const stride = width * 4;
  const pixels = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * (stride + 1) + 1;
    pixels.set(inflated.subarray(srcOff, srcOff + stride), y * stride);
  }
  return { width, height, pixels };
}

function inspectZipWithPython(zipBytes) {
  const pyScript = [
    'import base64, io, json, sys, zipfile',
    'raw = sys.stdin.buffer.read()',
    'with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:',
    '    bad = zf.testzip()',
    '    entries = []',
    '    for info in zf.infolist():',
    '        entries.append({',
    '            "filename": info.filename,',
    '            "compress_type": info.compress_type,',
    '            "flag_bits": info.flag_bits,',
    '            "CRC": info.CRC,',
    '            "file_size": info.file_size,',
    '            "data_b64": base64.b64encode(zf.read(info.filename)).decode("ascii"),',
    '        })',
    '    print(json.dumps({"bad": bad, "entries": entries}))',
  ].join('\n');
  const stdout = execFileSync('python3', ['-c', pyScript], {
    input: Buffer.from(zipBytes),
    encoding: 'utf8',
  });
  return JSON.parse(stdout);
}

// =============================================================================
// 2. Faithful Software 2D Canvas + Mock DOM Harness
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
  const s = colorStr.trim().toLowerCase();
  if (!s || s === 'transparent') return [0, 0, 0, 0];
  if (s === 'black') return [0, 0, 0, 255];
  if (s === 'white') return [255, 255, 255, 255];
  if (s.startsWith('#')) {
    const hex = s.slice(1);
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
  const m = s.match(/^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)$/);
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

class SoftLinearGradient {
  constructor(x0, y0, x1, y1) {
    this.x0 = x0;
    this.y0 = y0;
    this.x1 = x1;
    this.y1 = y1;
    this.stops = [];
  }
  addColorStop(offset, color) {
    this.stops.push({ offset: Number(offset), rgba: parseColor(color) });
    this.stops.sort((a, b) => a.offset - b.offset);
  }
  sample(x, y) {
    const dx = this.x1 - this.x0;
    const dy = this.y1 - this.y0;
    const len2 = dx * dx + dy * dy;
    let t = len2 > 0 ? ((x - this.x0) * dx + (y - this.y0) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    if (this.stops.length === 0) return [0, 0, 0, 0];
    if (t <= this.stops[0].offset) return this.stops[0].rgba;
    const last = this.stops[this.stops.length - 1];
    if (t >= last.offset) return last.rgba;
    for (let i = 0; i < this.stops.length - 1; i += 1) {
      const a = this.stops[i];
      const b = this.stops[i + 1];
      if (t >= a.offset && t <= b.offset) {
        const u = b.offset > a.offset ? (t - a.offset) / (b.offset - a.offset) : 0;
        return [
          Math.round(a.rgba[0] + (b.rgba[0] - a.rgba[0]) * u),
          Math.round(a.rgba[1] + (b.rgba[1] - a.rgba[1]) * u),
          Math.round(a.rgba[2] + (b.rgba[2] - a.rgba[2]) * u),
          Math.round(a.rgba[3] + (b.rgba[3] - a.rgba[3]) * u),
        ];
      }
    }
    return last.rgba;
  }
}

function blendPixel(dst, idx, sr, sg, sb, sa, op) {
  const sA = Math.max(0, Math.min(1, sa / 255));
  if (op === 'copy') {
    dst[idx] = sr;
    dst[idx + 1] = sg;
    dst[idx + 2] = sb;
    dst[idx + 3] = Math.round(sA * 255);
    return;
  }
  if (op === 'destination-in') {
    dst[idx + 3] = Math.round(dst[idx + 3] * sA);
    return;
  }
  if (op === 'lighter') {
    const dA = dst[idx + 3] / 255;
    const outA = Math.min(1, dA + sA);
    if (outA <= 0) return;
    const pr = Math.min(1, (dst[idx] / 255) * dA + (sr / 255) * sA);
    const pg = Math.min(1, (dst[idx + 1] / 255) * dA + (sg / 255) * sA);
    const pb = Math.min(1, (dst[idx + 2] / 255) * dA + (sb / 255) * sA);
    dst[idx] = Math.round(Math.min(255, (pr / outA) * 255));
    dst[idx + 1] = Math.round(Math.min(255, (pg / outA) * 255));
    dst[idx + 2] = Math.round(Math.min(255, (pb / outA) * 255));
    dst[idx + 3] = Math.round(outA * 255);
    return;
  }
  // source-over
  if (sA <= 0) return;
  const dA = dst[idx + 3] / 255;
  const outA = sA + dA * (1 - sA);
  if (outA <= 0) return;
  dst[idx] = Math.round((sr * sA + dst[idx] * dA * (1 - sA)) / outA);
  dst[idx + 1] = Math.round((sg * sA + dst[idx + 1] * dA * (1 - sA)) / outA);
  dst[idx + 2] = Math.round((sb * sA + dst[idx + 2] * dA * (1 - sA)) / outA);
  dst[idx + 3] = Math.round(outA * 255);
}

class Soft2dContext {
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
  }
  save() {
    this._stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      globalAlpha: this.globalAlpha,
      globalCompositeOperation: this.globalCompositeOperation,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
    });
  }
  restore() {
    const prev = this._stack.pop();
    if (!prev) return;
    this.fillStyle = prev.fillStyle;
    this.strokeStyle = prev.strokeStyle;
    this.globalAlpha = prev.globalAlpha;
    this.globalCompositeOperation = prev.globalCompositeOperation;
    this.imageSmoothingEnabled = prev.imageSmoothingEnabled;
  }
  setTransform() {}
  resetTransform() {}
  scale() {}
  translate() {}
  rotate() {}
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  rect() {}
  arc() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  fill() {}
  stroke() {}
  clip() {}
  setLineDash() {}
  fillText() {}
  strokeText() {}
  measureText() {
    return { width: 0 };
  }
  createLinearGradient(x0, y0, x1, y1) {
    return new SoftLinearGradient(x0, y0, x1, y1);
  }
  createRadialGradient() {
    return new SoftLinearGradient(0, 0, 1, 1);
  }
  createPattern() {
    return '#ffffff';
  }
  createImageData(w, h) {
    return new SoftImageData(w, h);
  }
  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const i = (py * cw + px) * 4;
        buf[i] = 0;
        buf[i + 1] = 0;
        buf[i + 2] = 0;
        buf[i + 3] = 0;
      }
    }
  }
  fillRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const buf = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    const isGrad = this.fillStyle instanceof SoftLinearGradient;
    const solid = isGrad ? null : parseColor(this.fillStyle);
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const [r, g, b, a] = isGrad ? this.fillStyle.sample(px + 0.5, py + 0.5) : solid;
        blendPixel(buf, (py * cw + px) * 4, r, g, b, Math.round(a * this.globalAlpha), op);
      }
    }
  }
  strokeRect() {}
  getImageData(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const out = new Uint8ClampedArray(w * h * 4);
    const buf = this.canvas._pixels;
    for (let py = 0; py < h; py += 1) {
      const sy = y + py;
      if (sy < 0 || sy >= ch) continue;
      for (let px = 0; px < w; px += 1) {
        const sx = x + px;
        if (sx < 0 || sx >= cw) continue;
        const si = (sy * cw + sx) * 4;
        const di = (py * w + px) * 4;
        out[di] = buf[si];
        out[di + 1] = buf[si + 1];
        out[di + 2] = buf[si + 2];
        out[di + 3] = buf[si + 3];
      }
    }
    return new SoftImageData(out, w, h);
  }
  putImageData(imgData, dx, dy) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    for (let py = 0; py < imgData.height; py += 1) {
      const ty = dy + py;
      if (ty < 0 || ty >= ch) continue;
      for (let px = 0; px < imgData.width; px += 1) {
        const tx = dx + px;
        if (tx < 0 || tx >= cw) continue;
        const si = (py * imgData.width + px) * 4;
        const di = (ty * cw + tx) * 4;
        buf[di] = imgData.data[si];
        buf[di + 1] = imgData.data[si + 1];
        buf[di + 2] = imgData.data[si + 2];
        buf[di + 3] = imgData.data[si + 3];
      }
    }
  }
  drawImage(src, ...args) {
    if (!src || !src._pixels) return;
    const sw0 = src.width || src.naturalWidth || 0;
    const sh0 = src.height || src.naturalHeight || 0;
    if (sw0 <= 0 || sh0 <= 0) return;

    let sx = 0;
    let sy = 0;
    let sw = sw0;
    let sh = sh0;
    let dx = 0;
    let dy = 0;
    let dw = sw0;
    let dh = sh0;
    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dw, dh] = args;
    } else if (args.length === 8) {
      [sx, sy, sw, sh, dx, dy, dw, dh] = args;
    }

    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    const srcBuf = src._pixels;
    const op = this.globalCompositeOperation;
    const ga = this.globalAlpha;

    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dw));
    const y1 = Math.min(ch, Math.ceil(dy + dh));
    if (dw <= 0 || dh <= 0) return;

    for (let py = y0; py < y1; py += 1) {
      const fy = Math.floor(sy + ((py - dy + 0.5) * sh) / dh);
      if (fy < 0 || fy >= sh0) continue;
      for (let px = x0; px < x1; px += 1) {
        const fx = Math.floor(sx + ((px - dx + 0.5) * sw) / dw);
        if (fx < 0 || fx >= sw0) continue;
        const si = (fy * sw0 + fx) * 4;
        const sa = Math.round(srcBuf[si + 3] * ga);
        blendPixel(dst, (py * cw + px) * 4, srcBuf[si], srcBuf[si + 1], srcBuf[si + 2], sa, op);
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

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName || 'div').toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.ownerDocument = ownerDocument;
    this.parentNode = null;
    this.children = [];
    this._attrs = new Map();
    this._listeners = new Map();
    this._textContent = '';
    this.style = {};
    this.disabled = false;
    this.checked = false;
    this.hidden = false;
    this.open = false;
    this.value = '';
    this.type = '';
    this.download = '';
    this.href = '';
    this.rel = '';
    this.files = [];
    this.scrollTop = 0;

    for (const [k, v] of Object.entries(attrs)) {
      this._attrs.set(k.toLowerCase(), String(v));
    }
    this.classList = createMockClassList(this);
    if (this._attrs.has('disabled')) this.disabled = true;
    if (this._attrs.has('checked')) this.checked = true;
    if (this._attrs.has('hidden')) this.hidden = true;
    if (this._attrs.has('value')) this.value = this._attrs.get('value');
    if (this._attrs.has('type')) this.type = this._attrs.get('type');

    this.dataset = new Proxy(
      {},
      {
        get: (_t, prop) => {
          const attr = 'data-' + String(prop).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase());
          return this._attrs.get(attr);
        },
        set: (_t, prop, val) => {
          const attr = 'data-' + String(prop).replace(/[A-Z]/g, (m) => '-' + m.toLowerCase());
          this._attrs.set(attr, String(val));
          return true;
        },
      }
    );

    if (this.tagName === 'CANVAS') {
      this._w = 300;
      this._h = 150;
      this._pixels = new Uint8ClampedArray(this._w * this._h * 4);
      this._ctx = new Soft2dContext(this);
    }
  }

  get width() {
    return this._w ?? 0;
  }
  set width(val) {
    const next = Math.max(0, Math.floor(Number(val) || 0));
    this._w = next;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._w * this._h * 4);
    }
  }
  get height() {
    return this._h ?? 0;
  }
  set height(val) {
    const next = Math.max(0, Math.floor(Number(val) || 0));
    this._h = next;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._w * this._h * 4);
    }
  }

  getContext() {
    return this._ctx || null;
  }

  toDataURL() {
    const png = encodeRgbaPng(this._pixels, this._w, this._h);
    return `data:image/png;base64,${Buffer.from(png).toString('base64')}`;
  }

  toBlob(cb, mime = 'image/png') {
    const png = encodeRgbaPng(this._pixels, this._w, this._h);
    const blob = new Blob([png], { type: mime });
    queueMicrotask(() => cb(blob));
  }

  get id() {
    return this._attrs.get('id') || '';
  }
  set id(v) {
    this._attrs.set('id', String(v));
  }
  get className() {
    return this._attrs.get('class') || '';
  }
  set className(v) {
    this.classList._resetFromString(v);
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this.children = [];
    this._textContent = String(v ?? '');
  }
  get innerHTML() {
    return this._textContent;
  }
  set innerHTML(v) {
    this.children = [];
    this._textContent = String(v ?? '');
  }

  setAttribute(name, val) {
    const k = String(name).toLowerCase();
    const s = String(val);
    this._attrs.set(k, s);
    if (k === 'class') this.classList._resetFromString(s);
    if (k === 'disabled') this.disabled = true;
    if (k === 'hidden') this.hidden = true;
    if (k === 'type') this.type = s;
    if (k === 'download') this.download = s;
    if (k === 'href') this.href = s;
  }
  getAttribute(name) {
    const k = String(name).toLowerCase();
    if (k === 'class') return this.classList.toString() || null;
    if (k === 'download' && this.download) return this.download;
    if (k === 'href' && this.href) return this.href;
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }
  removeAttribute(name) {
    const k = String(name).toLowerCase();
    this._attrs.delete(k);
    if (k === 'disabled') this.disabled = false;
    if (k === 'hidden') this.hidden = false;
  }
  hasAttribute(name) {
    return this._attrs.has(String(name).toLowerCase());
  }

  appendChild(child) {
    if (child.tagName === 'FRAGMENT') {
      for (const ch of Array.from(child.children)) {
        this.appendChild(ch);
      }
      return child;
    }
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...nodes) {
    for (const node of nodes) {
      if (typeof node === 'string') {
        this._textContent += node;
      } else if (node) {
        this.appendChild(node);
      }
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this._textContent = '';
    this.append(...nodes);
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
    const event = {
      type: ev.type,
      target: ev.target || this,
      currentTarget: this,
      bubbles: Boolean(ev.bubbles),
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
      stopPropagation() {
        this._stopped = true;
      },
      ...ev,
    };
    const set = this._listeners.get(event.type);
    if (set) {
      for (const fn of Array.from(set)) fn.call(this, event);
    }
    if (event.bubbles && !event._stopped && this.parentNode) {
      this.parentNode.dispatchEvent(event);
    }
    return !event.defaultPrevented;
  }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'A' && this.download && this.ownerDocument._onAnchorDownload) {
      this.ownerDocument._onAnchorDownload(this);
    }
    if (this.tagName === 'INPUT' && this.type === 'checkbox') {
      this.checked = !this.checked;
      this.dispatchEvent({ type: 'change', bubbles: true });
    }
    this.dispatchEvent({ type: 'click', bubbles: true });
  }
  focus() {
    this.ownerDocument.activeElement = this;
  }
  blur() {
    if (this.ownerDocument.activeElement === this) this.ownerDocument.activeElement = null;
  }
  showModal() {
    this.open = true;
  }
  close() {
    this.open = false;
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480 };
  }
  matches(selector) {
    for (const part of String(selector).split(',')) {
      const s = part.trim();
      if (!s) continue;
      if (this._matchesSimple(s)) return true;
    }
    return false;
  }
  _matchesSimple(s) {
    let rest = s;
    const tagMatch = rest.match(/^([a-zA-Z][a-zA-Z0-9-]*)/);
    if (tagMatch) {
      if (this.tagName !== tagMatch[1].toUpperCase()) return false;
      rest = rest.slice(tagMatch[0].length);
    }
    const idMatches = [...rest.matchAll(/#([A-Za-z0-9_-]+)/g)];
    for (const m of idMatches) if (this.id !== m[1]) return false;
    rest = rest.replace(/#[A-Za-z0-9_-]+/g, '');
    const attrMatches = [...rest.matchAll(/\[([^=\]]+)(?:="([^"]*)")?\]/g)];
    for (const m of attrMatches) {
      const val = this.getAttribute(m[1]);
      if (m[2] !== undefined) {
        if (val !== m[2]) return false;
      } else if (val === null) {
        return false;
      }
    }
    rest = rest.replace(/\[[^\]]+\]/g, '');
    const classMatches = [...rest.matchAll(/\.([A-Za-z0-9_-]+)/g)];
    for (const m of classMatches) if (!this.classList.contains(m[1])) return false;
    return true;
  }
  closest(selector) {
    let cur = this;
    while (cur && cur.nodeType === 1) {
      if (cur.matches(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
  querySelectorAll(selector) {
    const results = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (ch.matches(selector)) results.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return results;
  }
  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
  getElementById(id) {
    let found = null;
    const walk = (node) => {
      for (const ch of node.children) {
        if (found) return;
        if (ch.id === id) {
          found = ch;
          return;
        }
        walk(ch);
      }
    };
    walk(this);
    return found;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    nodeType: 9,
    activeElement: null,
    _listeners: new Map(),
    _onAnchorDownload: null,
    createElement(tag) {
      return new MockElement(tag, doc);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, doc);
    },
    createDocumentFragment() {
      return new MockElement('fragment', doc);
    },
    createTextNode(text) {
      const el = new MockElement('#text', doc);
      el._textContent = String(text ?? '');
      return el;
    },
    addEventListener(type, fn) {
      if (!doc._listeners.has(type)) doc._listeners.set(type, new Set());
      doc._listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = doc._listeners.get(type);
      if (set) set.delete(fn);
    },
    getElementById(id) {
      return doc.documentElement.getElementById(id);
    },
    querySelector(sel) {
      return doc.documentElement.querySelector(sel);
    },
    querySelectorAll(sel) {
      return doc.documentElement.querySelectorAll(sel);
    },
  };
  doc.documentElement = new MockElement('html', doc);
  doc.body = new MockElement('body', doc);
  doc.documentElement.appendChild(doc.body);

  const cleaned = html
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/<head[\s\S]*?<\/head>/i, '')
    .replace(/<script[\s\S]*?<\/script>/gi, '');
  const bodyMatch = cleaned.match(/<body[^>]*>([\s\S]*?)<\/body>/i);
  const inner = bodyMatch ? bodyMatch[1] : cleaned;

  const voidTags = new Set(['input', 'img', 'br', 'hr', 'meta', 'link', 'line', 'circle', 'rect', 'polygon', 'polyline', 'path']);
  const stack = [doc.body];
  const tokenRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let match;
  while ((match = tokenRe.exec(inner)) !== null) {
    if (match[4] !== undefined) {
      const text = match[4].replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>');
      if (text.trim()) {
        const parent = stack[stack.length - 1];
        parent._textContent += text;
      }
      continue;
    }
    const isClose = match[1] === '/';
    const tag = match[2].toLowerCase();
    const rawAttrs = match[3] || '';
    if (isClose) {
      for (let i = stack.length - 1; i >= 1; i -= 1) {
        if (stack[i].tagName.toLowerCase() === tag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    const attrs = {};
    const attrRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*"([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      attrs[am[1]] = am[2] !== undefined ? am[2].replace(/&amp;/g, '&') : '';
    }
    const el = new MockElement(tag, doc, attrs);
    stack[stack.length - 1].appendChild(el);
    const selfClosing = rawAttrs.trim().endsWith('/') || voidTags.has(tag);
    if (!selfClosing) stack.push(el);
  }
  return doc;
}

async function flushMicrotasks(turns = 12) {
  for (let i = 0; i < turns; i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

async function withUnifiedExportApp({ width = 1069, height = 744, initialView = WORKSPACE_VIEWS.EDITOR } = {}, fn) {
  const html = readText(INDEX_HTML_PATH);
  const doc = buildMockDocumentFromHtml(html);

  const blobRegistry = new Map();
  const revokedUrls = [];
  const downloads = [];
  let urlSeq = 0;

  const mockUrlApi = {
    createObjectURL(blob) {
      urlSeq += 1;
      const url = `blob:mock-export-${urlSeq}`;
      blobRegistry.set(url, blob);
      return url;
    },
    revokeObjectURL(url) {
      revokedUrls.push(url);
      blobRegistry.delete(url);
    },
  };

  doc._onAnchorDownload = (anchor) => {
    const blob = blobRegistry.get(anchor.href) || null;
    downloads.push({
      filename: anchor.download,
      href: anchor.href,
      blob,
      type: blob ? blob.type : '',
      size: blob ? blob.size : 0,
    });
  };

  const storageMap = new Map();
  const winListeners = new Map();
  const win = {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: 2,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, listener) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(listener);
    },
    removeEventListener(type, listener) {
      const set = winListeners.get(type);
      if (set) set.delete(listener);
    },
    matchMedia(query) {
      const m = query.match(/max-width:\s*(\d+)px/);
      return {
        media: query,
        matches: m ? win.innerWidth <= Number(m[1]) : false,
        addEventListener() {},
        removeEventListener() {},
      };
    },
  };

  class MockImage {
    set src(val) {
      this._src = val;
      const prefix = 'data:image/png;base64,';
      if (typeof val === 'string' && val.startsWith(prefix)) {
        const bytes = new Uint8Array(Buffer.from(val.slice(prefix.length), 'base64'));
        const decoded = decodePngToRgba(bytes);
        this.width = decoded.width;
        this.height = decoded.height;
        this.naturalWidth = decoded.width;
        this.naturalHeight = decoded.height;
        this._pixels = decoded.pixels;
      } else {
        this.width = 64;
        this.height = 64;
        this.naturalWidth = 64;
        this.naturalHeight = 64;
        this._pixels = new Uint8ClampedArray(64 * 64 * 4);
      }
      queueMicrotask(() => {
        if (typeof this.onload === 'function') this.onload();
      });
    }
    get src() {
      return this._src;
    }
  }

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    Image: globalThis.Image,
    URL: globalThis.URL,
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = class {
    observe() {}
    disconnect() {}
  };
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;
  globalThis.Image = MockImage;
  globalThis.URL = Object.assign(Object.create(saved.URL), mockUrlApi);

  const adapter = createMemoryProjectLibraryAdapter();
  const libraryStore = new ProjectLibraryStore({ adapter });
  const backupDownloads = [];

  const app = createAssetInkApp(doc, {
    libraryStore,
    initialView,
    autoSaveEnabled: true,
    autoSaveDebounceMs: 10,
    downloadImpl: (jsonText, filename) => {
      backupDownloads.push({ jsonText, filename });
      return { filename, byteLength: jsonText.length };
    },
    exportOptions: {
      revokeDelayMs: 0,
    },
  });

  try {
    await fn({
      app,
      doc,
      win,
      adapter,
      libraryStore,
      downloads,
      backupDownloads,
      blobRegistry,
      revokedUrls,
    });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function paintRect(layerStore, layerId, x, y, w, h, color, { committed = false } = {}) {
  const layer = layerStore.getLayer(layerId);
  assert.ok(layer, `Layer ${layerId} must exist`);
  const ctx = committed ? layer.committedCtx : layer.drawingCtx;
  ctx.fillStyle = color;
  ctx.fillRect(x, y, w, h);
  layerStore.incrementEditRevision(layerId);
}

function pixelAt(decoded, x, y) {
  const i = (y * decoded.width + x) * 4;
  return [decoded.pixels[i], decoded.pixels[i + 1], decoded.pixels[i + 2], decoded.pixels[i + 3]];
}

// =============================================================================
// Test 1: Unified Export Dock Tab, No Editor Project-File Card, & Recovery Intact
// =============================================================================

test('Issue #251: Single unified Export dock tab, clean editor separation, intact auto-save recovery, and compact responsive CSS', async () => {
  const stylesCss = readText(STYLES_CSS_PATH);
  const editorCss = readText(EDITOR_CSS_PATH);
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;

  // Compact responsive CSS rules for Sidecar (1069x744) and narrow (768x600) viewports
  assert.match(stylesCss, /#inspector-sidebar\[data-studio-tab="export"\]\s+#layers-panel-slot/);
  assert.match(stylesCss, /#inspector-sidebar\[data-studio-tab="export"\]\s+#palette-panel-slot/);
  assert.doesNotMatch(stylesCss, /data-studio-tab="render"/);
  assert.doesNotMatch(stylesCss, /data-studio-tab="storage"/);
  assert.match(editorCss, /\.export-panel\s*\{[\s\S]*?min-width:\s*0;[\s\S]*?max-width:\s*100%;/);
  assert.match(editorCss, /\.export-layer-list\s*\{[\s\S]*?max-height:\s*\d+px;[\s\S]*?overflow-y:\s*auto;/);
  assert.equal(jpRe.test(editorCss), false);

  await withUnifiedExportApp({ width: 1069, height: 744 }, async ({ app, doc, adapter, backupDownloads }) => {
    // 1. Exactly 5 right-dock tabs ending with unified Export
    const dockBtns = doc.querySelectorAll('.studio-dock-btn[data-studio-tab]');
    assert.equal(dockBtns.length, 5);
    assert.deepEqual(
      dockBtns.map((b) => b.getAttribute('data-studio-tab')),
      ['essentials', 'layers', 'ai', 'reference', 'export']
    );
    assert.equal(doc.getElementById('dock-tab-render'), null);
    assert.equal(doc.getElementById('dock-tab-storage'), null);

    // 2. Single SVG icon & 100% matching Export label / tooltip / header
    const exportTab = doc.getElementById('dock-tab-export');
    assert.ok(exportTab);
    assert.equal(exportTab.querySelectorAll('svg').length, 1);
    assert.equal(exportTab.getAttribute('aria-label'), 'Export');
    assert.equal(exportTab.getAttribute('data-tooltip-title'), 'Export');

    exportTab.click();
    assert.equal(app.getStudioTab(), 'export');
    assert.equal(doc.getElementById('inspector-sidebar').getAttribute('data-studio-tab'), 'export');
    assert.equal(doc.getElementById('studio-panel-header-title').textContent, 'Export');

    // 3. Old .assetink.json Project Save/Load card & 2-step buttons are strictly absent from editor sidebar
    for (const removedId of [
      'storage-panel-slot',
      'storage-panel',
      'storage-btn-save-project',
      'storage-btn-load-project',
      'btn-render-download',
      'render-result',
      'export-btn-direct-layer',
      'export-btn-direct-all',
      'export-btn-pending-confirm',
    ]) {
      assert.equal(doc.getElementById(removedId), null, `#${removedId} must not exist in editor`);
    }

    // 4. Primary button is single "Export" (never "Render Visible Layers" / "Download PNG")
    const runBtn = doc.getElementById('btn-final-render');
    assert.equal(runBtn.textContent, 'Export');
    assert.equal(jpRe.test(doc.body.textContent), false, 'Zero Japanese strings in rendered UI');

    // 5. Auto-save failure recovery backup download in topbar remains 100% intact
    const origPut = adapter.put;
    adapter.put = async () => {
      throw new Error('QuotaExceededError');
    };
    paintRect(app.layerStore, app.layerStore.activeLayerId, 4, 4, 16, 16, '#ef4444');
    await flushMicrotasks(20);
    const saveStatus = doc.getElementById('topbar-save-status');
    const retryBtn = doc.getElementById('btn-topbar-save-retry');
    const backupBtn = doc.getElementById('btn-topbar-save-backup');
    assert.equal(saveStatus.classList.contains('is-hidden'), false, 'Save failure pill visible');
    assert.equal(retryBtn.classList.contains('is-hidden'), false, 'Retry button visible');
    assert.equal(backupBtn.classList.contains('is-hidden'), false, 'Recovery backup button visible');

    backupBtn.click();
    assert.equal(backupDownloads.length, 1, 'Recovery backup downloads .assetink.json cleanly');
    assert.match(backupDownloads[0].filename, /\.assetink\.json$/);
    adapter.put = origPut;
  });
});

// =============================================================================
// Test 2: Offline Original Composite 1-Click Export (0 Server Calls)
// =============================================================================

test('Issue #251: Offline Original Composite 1-click Export auto-downloads exact transparent PNG with 0 server calls and 0 mutations', async () => {
  await withUnifiedExportApp({ width: 1069, height: 744 }, async ({ app, doc, downloads }) => {
    app.engine.newDocument(128, 72);
    app.projectSession.attachActiveProject({
      id: 'proj_potion',
      name: 'Potion Shelf',
      isDirty: false,
      view: WORKSPACE_VIEWS.EDITOR,
    });

    let serverCalls = 0;
    app.connectionManager.submitGeneration = async () => {
      serverCalls += 1;
      throw new Error('Offline export must never contact server');
    };

    const bottom = app.layerStore.getActiveLayer();
    bottom.name = 'Shelf';
    paintRect(app.layerStore, bottom.id, 10, 10, 40, 40, '#ff0000');

    const middle = app.layerStore.getLayers()[1];
    app.engine.renameLayer(middle.id, 'Bottle');
    app.engine.setActiveLayer(middle.id);
    paintRect(app.layerStore, middle.id, 30, 20, 40, 30, 'rgba(0, 128, 255, 0.5)');
    paintRect(app.layerStore, middle.id, 80, 10, 20, 20, '#00cc44', { committed: true });

    const hiddenTop = app.layerStore.getLayers()[2];
    app.engine.renameLayer(hiddenTop.id, 'Secret Notes');
    app.engine.setActiveLayer(hiddenTop.id);
    paintRect(app.layerStore, hiddenTop.id, 0, 0, 128, 72, '#ffff00');
    app.engine.setLayerVisible(hiddenTop.id, false);

    // Attach uncommitted preview & active selection -> neither may contaminate export!
    const fakePreview = doc.createElement('canvas');
    fakePreview.width = 128;
    fakePreview.height = 72;
    fakePreview.getContext('2d').fillStyle = '#ff00ff';
    fakePreview.getContext('2d').fillRect(0, 0, 128, 72);
    app.engine.applyLayerPreview(middle.id, middle.editRevision, fakePreview, { requestId: 'pv_1' });
    app.lassoTool.setRect({ x: 0, y: 0, width: 128, height: 72 });

    doc.getElementById('dock-tab-export').click();

    // Disconnected defaults cleanly to Original (128 x 72 px), AI buttons disabled
    assert.equal(doc.getElementById('render-size-original').getAttribute('aria-pressed'), 'true');
    assert.equal(doc.getElementById('render-size-original').disabled, false);
    for (const sz of [1024, 1536, 2048, 4096]) {
      assert.equal(doc.getElementById(`render-size-${sz}`).disabled, true);
    }
    assert.equal(doc.getElementById('render-dimensions').textContent, '128 × 72 px');
    assert.equal(doc.getElementById('export-target-composite').getAttribute('aria-pressed'), 'true');

    const undoBefore = app.history.undoCount;
    const revSnapshot = app.layerStore.getLayers().map((l) => [l.id, l.editRevision]);

    // 1-click Export!
    const runBtn = doc.getElementById('btn-final-render');
    assert.equal(runBtn.disabled, false);
    runBtn.click();
    await flushMicrotasks(20);

    assert.equal(serverCalls, 0, 'Original export makes 0 server calls');
    assert.equal(downloads.length, 1, 'Automatically triggers 1 PNG download');
    assert.equal(downloads[0].filename, 'Potion-Shelf-128x72.png');
    assert.equal(downloads[0].type, 'image/png');

    const pngBytes = new Uint8Array(await downloads[0].blob.arrayBuffer());
    const decoded = decodePngToRgba(pngBytes);
    assert.deepEqual([decoded.width, decoded.height], [128, 72]);

    // Transparent background preserved (hidden yellow & magenta preview excluded!)
    assert.deepEqual(pixelAt(decoded, 2, 2), [0, 0, 0, 0]);
    // Bottom opaque red visible
    assert.deepEqual(pixelAt(decoded, 15, 15), [255, 0, 0, 255]);
    // Middle semi-transparent blue over transparent background preserves alpha (~128)
    const semi = pixelAt(decoded, 60, 30);
    assert.equal(semi[0], 0);
    assert.equal(semi[1], 128);
    assert.equal(semi[2], 255);
    assert.ok(semi[3] >= 125 && semi[3] <= 131, `Semi-transparent alpha preserved: ${semi[3]}`);
    // Overlap of semi-transparent blue over opaque red blends cleanly
    const overlap = pixelAt(decoded, 40, 30);
    assert.equal(overlap[3], 255);
    assert.ok(overlap[0] > 100 && overlap[2] > 100);
    // Committed green pixel on middle layer included
    assert.deepEqual(pixelAt(decoded, 85, 15), [0, 204, 68, 255]);

    // Fallback re-download link rendered
    const fallbackBox = doc.getElementById('export-fallback-downloads');
    assert.equal(fallbackBox.classList.contains('is-hidden'), false);
    const links = fallbackBox.querySelectorAll('a.export-save-link');
    assert.equal(links.length, 1);
    assert.equal(links[0].download, 'Potion-Shelf-128x72.png');

    // Zero mutations to Undo history or edit revisions
    assert.equal(app.history.undoCount, undoBefore);
    assert.deepEqual(
      app.layerStore.getLayers().map((l) => [l.id, l.editRevision]),
      revSnapshot
    );
  });
});

// =============================================================================
// Test 3: Offline Original Individual Layers (Single PNG + Multi-Layer ZIP)
// =============================================================================

test('Issue #251: Offline Original Individual Layers supports Select All toggle, 0-checked guard, 1-layer PNG, and multi-layer deduplicated ZIP', async () => {
  await withUnifiedExportApp({ width: 1069, height: 744 }, async ({ app, doc, downloads }) => {
    app.engine.newDocument(96, 64);
    app.projectSession.attachActiveProject({
      id: 'proj_pack',
      name: 'Alchemy',
      isDirty: false,
      view: WORKSPACE_VIEWS.EDITOR,
    });

    // Keep exact 5-layer fixture for deduplicated ZIP test
    while (app.layerStore.getLayers().length > 5) {
      app.layerStore.deleteLayer(app.layerStore.getLayers().at(-1).id);
    }
    const [l1, l2, l3, l4, l5] = app.layerStore.getLayers();
    app.layerStore.renameLayer(l1.id, 'Layer 1');
    paintRect(app.layerStore, l1.id, 4, 4, 16, 16, '#ef4444');

    app.layerStore.renameLayer(l2.id, 'Layer 1');
    paintRect(app.layerStore, l2.id, 28, 4, 16, 16, '#22c55e');

    app.layerStore.renameLayer(l3.id, 'bottle');
    paintRect(app.layerStore, l3.id, 52, 4, 16, 16, '#3b82f6');

    app.layerStore.renameLayer(l4.id, 'Bottle');
    paintRect(app.layerStore, l4.id, 74, 4, 16, 16, '#f59e0b');

    app.layerStore.renameLayer(l5.id, '薬瓶');
    app.engine.setActiveLayer(l5.id);
    paintRect(app.layerStore, l5.id, 4, 36, 20, 20, 'rgba(168, 85, 247, 0.5)');
    app.engine.setLayerVisible(l5.id, false); // hidden, but individually selectable!

    doc.getElementById('dock-tab-export').click();
    const individualBtn = doc.getElementById('export-target-individual');
    const picker = doc.getElementById('export-layer-picker');
    const selectAllBtn = doc.getElementById('btn-export-select-all');
    const runBtn = doc.getElementById('btn-final-render');

    assert.equal(picker.classList.contains('is-hidden'), true);
    individualBtn.click();
    assert.equal(picker.classList.contains('is-hidden'), false);

    // Checklist displays layers top-to-bottom by name; active layer (l5 '薬瓶') checked by default
    const checkboxes = () => doc.getElementById('export-layer-list').querySelectorAll('.export-layer-checkbox');
    assert.equal(checkboxes().length, 5);
    assert.equal(checkboxes()[0].dataset.layerId, l5.id);
    assert.equal(checkboxes()[0].checked, true);
    assert.equal(doc.getElementById('export-layer-count').textContent, '1 / 5 selected');
    assert.equal(selectAllBtn.textContent, 'Select All');

    // A) Single selected individual layer (even though hidden!) -> auto-saves 1 transparent PNG
    runBtn.click();
    await flushMicrotasks(20);
    assert.equal(downloads.length, 1);
    assert.equal(downloads[0].filename, 'Alchemy_薬瓶.png');
    assert.equal(downloads[0].type, 'image/png');
    const singleDecoded = decodePngToRgba(new Uint8Array(await downloads[0].blob.arrayBuffer()));
    assert.deepEqual([singleDecoded.width, singleDecoded.height], [96, 64]);
    assert.deepEqual(pixelAt(singleDecoded, 10, 10), [0, 0, 0, 0], 'Other layers excluded');
    const singlePx = pixelAt(singleDecoded, 10, 44);
    assert.equal(singlePx[0], 168);
    assert.ok(singlePx[3] >= 125 && singlePx[3] <= 131, 'Semi-transparency preserved');

    // B) Select All -> checks all 5; click again -> Deselect All -> 0 checked disables Export!
    selectAllBtn.click();
    assert.equal(doc.getElementById('export-layer-count').textContent, '5 / 5 selected');
    assert.equal(selectAllBtn.textContent, 'Deselect All');
    assert.equal(runBtn.disabled, false);

    selectAllBtn.click();
    assert.equal(doc.getElementById('export-layer-count').textContent, '0 / 5 selected');
    assert.equal(selectAllBtn.textContent, 'Select All');
    assert.equal(runBtn.disabled, true, 'Export disabled when 0 layers checked');

    // C) Select All again -> 1-click Export packages all 5 layers into ONE deduplicated ZIP archive!
    selectAllBtn.click();
    assert.equal(runBtn.disabled, false);
    runBtn.click();
    await flushMicrotasks(30);

    assert.equal(downloads.length, 2);
    const zipDl = downloads[1];
    assert.equal(zipDl.filename, 'Alchemy-layers-96x64.zip');
    assert.equal(zipDl.type, 'application/zip');

    const zipBytes = new Uint8Array(await zipDl.blob.arrayBuffer());
    const inspected = inspectZipWithPython(zipBytes);
    assert.equal(inspected.bad, null, 'Python zipfile CRC-32 & header validation must pass');
    assert.deepEqual(
      inspected.entries.map((e) => e.filename),
      [
        'Alchemy_Layer-1.png',
        'Alchemy_Layer-1_2.png',
        'Alchemy_bottle.png',
        'Alchemy_Bottle_2.png',
        'Alchemy_薬瓶.png',
      ]
    );

    // Verify each extracted PNG has exact aligned 96x64 dimensions & zero cross-layer bleed
    const expectedChecks = [
      { name: 'Alchemy_Layer-1.png', hit: [10, 10, [239, 68, 68, 255]], miss: [34, 10] },
      { name: 'Alchemy_Layer-1_2.png', hit: [34, 10, [34, 197, 94, 255]], miss: [10, 10] },
      { name: 'Alchemy_bottle.png', hit: [58, 10, [59, 130, 246, 255]], miss: [80, 10] },
      { name: 'Alchemy_Bottle_2.png', hit: [80, 10, [245, 158, 11, 255]], miss: [58, 10] },
    ];
    for (const check of expectedChecks) {
      const entry = inspected.entries.find((e) => e.filename === check.name);
      const png = decodePngToRgba(new Uint8Array(Buffer.from(entry.data_b64, 'base64')));
      assert.deepEqual([png.width, png.height], [96, 64]);
      assert.deepEqual(pixelAt(png, check.hit[0], check.hit[1]), check.hit[2]);
      assert.deepEqual(pixelAt(png, check.miss[0], check.miss[1]), [0, 0, 0, 0]);
    }

    // Fallback re-download box exposes ZIP link + all 5 individual PNG links without regeneration
    const fallbackLinks = doc.getElementById('export-fallback-downloads').querySelectorAll('a.export-save-link');
    assert.equal(fallbackLinks.length, 6, '1 ZIP link + 5 individual PNG fallback links');
    assert.equal(fallbackLinks[0].download, 'Alchemy-layers-96x64.zip');
    assert.deepEqual(
      fallbackLinks.slice(1).map((a) => a.download),
      inspected.entries.map((e) => e.filename)
    );
  });
});

// =============================================================================
// Test 4: AI 1024 & Tiled 4096 Targeted Export + No Silent Downgrade
// =============================================================================

test('Issue #251: AI 1024 & 4096 tiled targeted Export sends only selected layers, shows Cancel/progress, auto-downloads, and never silently downgrades', async () => {
  await withUnifiedExportApp({ width: 1069, height: 744 }, async ({ app, doc, downloads }) => {
    // Portrait 2:3 canvas for preset ratio & cap checks
    app.engine.newDocument(128, 192);
    app.projectSession.attachActiveProject({
      id: 'proj_ai',
      name: 'Relic',
      isDirty: false,
      view: WORKSPACE_VIEWS.EDITOR,
    });

    while (app.layerStore.getLayers().length > 2) {
      app.layerStore.deleteLayer(app.layerStore.getLayers().at(-1).id);
    }
    const [l1, l2] = app.layerStore.getLayers();
    app.layerStore.renameLayer(l1.id, 'Base');
    paintRect(app.layerStore, l1.id, 10, 10, 40, 40, '#ff4444');

    app.layerStore.renameLayer(l2.id, 'Gem');
    app.engine.setActiveLayer(l2.id);
    paintRect(app.layerStore, l2.id, 60, 80, 40, 40, '#38bdf8');

    const manager = app.connectionManager;
    app.autoPreview.stop();
    manager.setAutoPreviewPaused(true);
    manager.isGeneratable = () => true;
    manager.capabilities = {
      modes: { finish: { supported: true } },
      resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    };
    const submitted = [];
    manager.submitGeneration = async (payload) => {
      submitted.push(payload);
      // Echo back the input PNG at exact requested input dimensions (transparent RGBA!)
      const inputBytes = new Uint8Array(Buffer.from(payload.image_png_base64, 'base64'));
      const decoded = decodePngToRgba(inputBytes);
      // Mark non-transparent pixels as distinct AI green tint so we verify AI output was used
      for (let i = 0; i < decoded.pixels.length; i += 4) {
        if (decoded.pixels[i + 3] > 0) {
          decoded.pixels[i] = 16;
          decoded.pixels[i + 1] = 185;
          decoded.pixels[i + 2] = 129;
        }
      }
      const outB64 = Buffer.from(encodeRgbaPng(decoded.pixels, decoded.width, decoded.height)).toString('base64');
      return {
        status: 'completed',
        data: {
          request_id: payload.request_id,
          layer_id: payload.layer_id,
          edit_revision: payload.edit_revision,
          mode: 'finish',
          image_png_base64: outB64,
        },
      };
    };
    manager.stopGeneration = async () => ({ count: 1 });
    manager._emitState();

    doc.getElementById('dock-tab-export').click();

    // Connected defaults cleanly to Standard (1024 px -> 683 x 1024 px for 2:3)
    const btn1024 = doc.getElementById('render-size-1024');
    const btn1536 = doc.getElementById('render-size-1536');
    const btn2048 = doc.getElementById('render-size-2048');
    const btn4096 = doc.getElementById('render-size-4096');
    const btnOrig = doc.getElementById('render-size-original');
    const runBtn = doc.getElementById('btn-final-render');

    assert.equal(btn1024.getAttribute('aria-pressed'), 'true');
    assert.equal(doc.getElementById('render-dimensions').textContent, '683 × 1024 px');

    // Select Ultra (2048 px), then lower server caps to 1536 -> MUST NOT silently downgrade!
    btn2048.click();
    assert.equal(btn2048.getAttribute('aria-pressed'), 'true');
    assert.equal(doc.getElementById('render-dimensions').textContent, '1365 × 2048 px');

    manager.capabilities = {
      modes: { finish: { supported: true } },
      resolution: { min_width: 64, min_height: 64, max_width: 1536, max_height: 1536 },
    };
    manager._emitState();
    assert.equal(btn2048.disabled, true);
    assert.equal(btn4096.disabled, true);
    assert.equal(btn1536.getAttribute('aria-pressed'), 'false', 'Never silently downgrade to High');
    assert.equal(btn1024.getAttribute('aria-pressed'), 'false', 'Never silently downgrade to Standard');
    assert.equal(btnOrig.getAttribute('aria-pressed'), 'false', 'Never silently downgrade to Original');
    assert.equal(runBtn.disabled, true, 'Export disabled while chosen quality is unsupported');

    // Disconnecting while an AI quality is explicitly chosen also MUST NOT silently downgrade to Original
    manager.isGeneratable = () => false;
    manager._emitState();
    assert.equal(btnOrig.disabled, false);
    assert.equal(btnOrig.getAttribute('aria-pressed'), 'false', 'Never silently switch to Original on disconnect');
    assert.equal(runBtn.disabled, true);
    assert.match(doc.getElementById('render-status').textContent, /Connect in Server.*Original/i);

    // Reconnect with 2048 caps and select Standard (1024) + Individual Layers (ONLY Gem l2 checked!)
    manager.isGeneratable = () => true;
    manager.capabilities = {
      modes: { finish: { supported: true } },
      resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    };
    manager._emitState();
    btn1024.click();
    doc.getElementById('export-target-individual').click();
    assert.equal(doc.getElementById('export-layer-count').textContent, '1 / 2 selected');

    runBtn.click();
    await flushMicrotasks(25);

    assert.equal(submitted.length, 1, 'Only the 1 selected layer sent to server');
    assert.equal(submitted[0].layer_id, l2.id);
    assert.equal(submitted[0].mode, 'finish');
    assert.equal(downloads.length, 1);
    assert.equal(downloads[0].filename, 'Relic_Gem.png');
    const ai1024 = decodePngToRgba(new Uint8Array(await downloads[0].blob.arrayBuffer()));
    assert.deepEqual([ai1024.width, ai1024.height], [683, 1024]);
    assert.deepEqual(pixelAt(ai1024, 5, 5), [0, 0, 0, 0], 'Background stays transparent');

    // Tiled 4096 px targeted export on wide 2048x64 canvas (4096 x 128 -> 3 tiles, ONLY selected layer!)
    submitted.length = 0;
    app.engine.newDocument(2048, 64);
    while (app.layerStore.getLayers().length > 2) {
      app.layerStore.deleteLayer(app.layerStore.getLayers().at(-1).id);
    }
    const [wBase, wIcon] = app.layerStore.getLayers();
    app.layerStore.renameLayer(wBase.id, 'BannerBg');
    paintRect(app.layerStore, wBase.id, 0, 0, 2048, 64, '#ef4444');
    app.layerStore.renameLayer(wIcon.id, 'BannerIcon');
    app.engine.setActiveLayer(wIcon.id);
    paintRect(app.layerStore, wIcon.id, 0, 0, 2048, 64, '#3b82f6');

    btn4096.click();
    assert.equal(doc.getElementById('render-dimensions').textContent, '4096 × 128 px');
    // Still in Individual Layers mode; active layer wIcon is checked by default after document:reset
    assert.equal(doc.getElementById('export-layer-count').textContent, '1 / 2 selected');

    runBtn.click();
    await flushMicrotasks(40);

    assert.equal(submitted.length, 3, '4096x128 tiled render sends exactly 3 tiles for ONLY selected layer');
    assert.ok(submitted.every((req) => req.layer_id === wIcon.id), 'Unselected layer sent 0 requests');
    assert.equal(downloads.length, 2);
    assert.equal(downloads[1].filename, 'Relic_BannerIcon.png');
    const ai4096 = decodePngToRgba(new Uint8Array(await downloads[1].blob.arrayBuffer()));
    assert.deepEqual([ai4096.width, ai4096.height], [4096, 128]);
  });
});

// =============================================================================
// Test 5: Cancel, Error, Mid-Render Edit, Project Switch & Transform Guards
// =============================================================================

test('Issue #251: Cancel, error, mid-render edit, project switch, and active transform prevent auto-downloads cleanly', async () => {
  await withUnifiedExportApp({ width: 768, height: 600 }, async ({ app, doc, downloads, revokedUrls }) => {
    app.engine.newDocument(64, 64);
    const layer = app.layerStore.getActiveLayer();
    paintRect(app.layerStore, layer.id, 8, 8, 32, 32, '#2563eb');

    const manager = app.connectionManager;
    app.autoPreview.stop();
    manager.setAutoPreviewPaused(true);
    manager.isGeneratable = () => true;
    manager.capabilities = {
      modes: { finish: { supported: true } },
      resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    };

    let resolvePending = null;
    let stopCalls = 0;
    manager.stopGeneration = async () => {
      stopCalls += 1;
      return { count: 1 };
    };
    manager.submitGeneration = (payload) =>
      new Promise((resolve) => {
        resolvePending = (result) => resolve(result || {
          status: 'completed',
          data: {
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'finish',
            image_png_base64: payload.image_png_base64,
          },
        });
      });
    manager._emitState();

    doc.getElementById('dock-tab-export').click();
    const runBtn = doc.getElementById('btn-final-render');
    const statusEl = doc.getElementById('render-status');
    const errorEl = doc.getElementById('export-error');

    // A) Cancel mid-flight -> switches to Cancel, aborts immediately, 0 downloads!
    runBtn.click();
    assert.equal(runBtn.textContent, 'Cancel');
    assert.equal(runBtn.disabled, false);
    runBtn.click(); // Cancel!
    resolvePending();
    await flushMicrotasks(20);
    assert.equal(stopCalls, 1);
    assert.equal(downloads.length, 0, 'Cancel must never download');
    assert.equal(errorEl.classList.contains('is-hidden'), true);
    assert.equal(statusEl.textContent, 'Export cancelled.');
    assert.equal(runBtn.textContent, 'Export');

    // B) Server error -> shows #export-error and 0 downloads!
    runBtn.click();
    resolvePending({ status: 'error', error: { userMessage: 'GPU out of memory.' } });
    await flushMicrotasks(20);
    assert.equal(downloads.length, 0, 'Error must never download');
    assert.equal(errorEl.classList.contains('is-hidden'), false);
    assert.equal(errorEl.textContent, 'GPU out of memory.');

    // C) Mid-render artwork edit -> immediately cancels and NEVER downloads late response!
    runBtn.click();
    assert.equal(runBtn.textContent, 'Cancel');
    paintRect(app.layerStore, layer.id, 40, 40, 12, 12, '#f97316');
    resolvePending();
    await flushMicrotasks(20);
    assert.equal(downloads.length, 0, 'Mid-render edit must never download stale image');
    assert.match(statusEl.textContent, /Artwork changed/i);
    assert.equal(runBtn.textContent, 'Export');

    // D) First complete a valid offline Original export so fallback URLs exist, then start AI export & switch projects!
    doc.getElementById('render-size-original').click();
    runBtn.click();
    await flushMicrotasks(20);
    assert.equal(downloads.length, 1);
    assert.equal(doc.getElementById('export-fallback-downloads').classList.contains('is-hidden'), false);
    const revokedBeforeSwitch = revokedUrls.length;

    doc.getElementById('render-size-1024').click();
    runBtn.click();
    assert.equal(runBtn.textContent, 'Cancel');
    app.projectSession.attachActiveProject({
      id: 'proj_other',
      name: 'Other Project',
      isDirty: false,
      view: WORKSPACE_VIEWS.EDITOR,
    });
    app.projectSession._emit('project:switched', { projectId: 'proj_other', projectName: 'Other Project' });
    resolvePending();
    await flushMicrotasks(20);
    assert.equal(downloads.length, 1, 'Project switch must never auto-download stale output');
    assert.equal(doc.getElementById('export-fallback-downloads').classList.contains('is-hidden'), true);
    assert.ok(revokedUrls.length > revokedBeforeSwitch, 'Fallback Object URLs revoked on project switch');

    // E) Active transform disables Export cleanly
    app.engine.setTool('move');
    app.engine.beginTransform();
    assert.equal(runBtn.disabled, true, 'Export disabled while transform session is active');
    assert.match(statusEl.textContent, /transform/i);
    app.engine.cancelTransform();
    assert.equal(runBtn.disabled, false, 'Export re-enabled after cancelling transform');
  });
});
