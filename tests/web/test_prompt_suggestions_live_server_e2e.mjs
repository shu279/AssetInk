/**
 * Real Live-HTTP Node <-> Python `server.gpu_server --backend stub` E2E Test Suite
 * verifying Issue #158 end-to-end across PR #180 (prompt suggester core + GpuShareArbitrator),
 * PR #186 (PromptSuggestionController + PalettePanel / ConnectionPanel UI + typing hold),
 * and PR #187 (`POST /suggest-prompts` & `features.prompt_suggestions` server API).
 *
 * Spawns real ephemeral `python3 -B -m server.gpu_server --backend stub --host 127.0.0.1 --port 0`
 * subprocesses (BOTH default-off and `--enable-prompt-suggestions`, including `--stub-step-delay-ms 40`)
 * with strict `try/finally` + exit-hook teardown and explicit `ESRCH` PID checks (0 leaked processes).
 *
 * Verifies end-to-end through real `ConnectionManager`, `ConnectionPanel`, `PalettePanel`,
 * `PromptSuggestionController`, `AutoPreviewScheduler`, and `ManualFinishController` over live HTTP:
 * 1. Default-off server reports `features.prompt_suggestions: false`, UI hides chips cleanly with 0
 *    errors, and direct `POST /suggest-prompts` returns HTTP 422 `UNSUPPORTED_FEATURE`.
 * 2. Enabled server reports `features.prompt_suggestions: true`; naming an object `薬瓶` populates
 *    3 real JP chips from the live server -> tapping chip 1 appends cleanly once and fetches 3
 *    distinct follow-up chips -> manually editing to `すりガラス` fetches 3 frosted-consistent chips
 *    (Negative Prompt remains completely excluded; IME composition stays gated).
 * 3. Opening empty Global Prompt populates 3 real distinct art-style chips from the live server ->
 *    tapping chip 1 appends cleanly once and fetches 3 deepening follow-up chips.
 * 4. Typing hold/release over live HTTP (`--stub-step-delay-ms 40`): holds new auto-previews while
 *    typing, NEVER cancels an in-flight live `ManualFinishController` `finish` job, coalesces to
 *    latest per-layer edit on draw resume, and respects user-disabled auto-preview.
 * 5. Runtime hygiene: < 15s total runtime, 0 uncaught errors / unhandled rejections / hanging timers /
 *    leaked PIDs (`ESRCH` verified for every spawned subprocess).
 *
 * Run with:
 *   node --test tests/web/test_prompt_suggestions_live_server_e2e.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { createAssetInkApp } from '../../web/src/app.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} from '../../web/src/storage/projectLibraryStore.js';
import { WORKSPACE_VIEWS } from '../../web/src/editor/projectSessionCoordinator.js';
import {
  PROMPT_SUGGESTION_STATUS,
  containsJapaneseText,
  normalizeSuggestionClause,
} from '../../web/src/editor/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const SUITE_START_MS = Date.now();

// =============================================================================
// 1. Global Runtime Error, Timer & Subprocess Leak Trackers
// =============================================================================

const uncaughtErrors = [];
const unhandledRejections = [];
const liveServerProcs = new Set();
const spawnedPids = [];
const activeTrackedTimeouts = new Set();
const activeTrackedIntervals = new Set();
const activeRafTimers = new Set();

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

function assertPidExitedEsrch(pid, label = 'gpu_server') {
  assert.ok(Number.isInteger(pid) && pid > 0, `${label} must have a valid PID`);
  let errCode = null;
  try {
    process.kill(pid, 0);
  } catch (err) {
    errCode = err && err.code ? err.code : String(err);
  }
  assert.equal(
    errCode,
    'ESRCH',
    `${label} PID ${pid} must be completely exited with ESRCH (got ${String(errCode)})`
  );
}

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
  const w = Math.max(1, Math.floor(width || 1));
  const h = Math.max(1, Math.floor(height || 1));
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, w);
  writeU32BE(ihdr, 4, h);
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 6; // color type 6 = straight RGBA
  const stride = w * 4;
  const raw = new Uint8Array((stride + 1) * h);
  for (let y = 0; y < h; y += 1) {
    raw[y * (stride + 1)] = 0;
    const rowStart = y * stride;
    const rowEnd = Math.min(rgba.length, rowStart + stride);
    if (rowEnd > rowStart) {
      raw.set(rgba.subarray(rowStart, rowEnd), y * (stride + 1) + 1);
    }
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
// 3. Headless Software Canvas & Real `web/index.html` DOM Harness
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
      this.width = Math.max(1, Math.floor(a || 1));
      this.height = Math.max(1, Math.floor(b || 1));
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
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
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  quadraticCurveTo() {}
  bezierCurveTo() {}
  rect() {}
  arc() {}
  fill() {}
  stroke() {}

  _blend(idx, sr, sg, sb, sa) {
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    const effSa = (sa / 255) * this.globalAlpha;
    if (op === 'destination-out') {
      const keep = 1 - effSa;
      dst[idx + 3] = Math.round(dst[idx + 3] * keep);
      if (dst[idx + 3] === 0) {
        dst[idx] = 0;
        dst[idx + 1] = 0;
        dst[idx + 2] = 0;
      }
      return;
    }
    if (op === 'destination-in') {
      dst[idx + 3] = Math.round(dst[idx + 3] * effSa);
      if (dst[idx + 3] === 0) {
        dst[idx] = 0;
        dst[idx + 1] = 0;
        dst[idx + 2] = 0;
      }
      return;
    }
    if (op === 'copy') {
      dst[idx] = sr;
      dst[idx + 1] = sg;
      dst[idx + 2] = sb;
      dst[idx + 3] = Math.round(effSa * 255);
      return;
    }
    if (effSa <= 0) return;
    const da = dst[idx + 3] / 255;
    const outA = effSa + da * (1 - effSa);
    if (outA <= 0) {
      dst[idx] = 0;
      dst[idx + 1] = 0;
      dst[idx + 2] = 0;
      dst[idx + 3] = 0;
      return;
    }
    dst[idx] = Math.round((sr * effSa + dst[idx] * da * (1 - effSa)) / outA);
    dst[idx + 1] = Math.round((sg * effSa + dst[idx + 1] * da * (1 - effSa)) / outA);
    dst[idx + 2] = Math.round((sb * effSa + dst[idx + 2] * da * (1 - effSa)) / outA);
    dst[idx + 3] = Math.round(outA * 255);
  }

  clearRect(x, y, w, h) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    const dst = this.canvas._pixels;
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        const idx = (py * cw + px) * 4;
        dst[idx] = 0;
        dst[idx + 1] = 0;
        dst[idx + 2] = 0;
        dst[idx + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const [sr, sg, sb, sa] = parseColor(this.fillStyle);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      for (let px = x0; px < x1; px += 1) {
        this._blend((py * cw + px) * 4, sr, sg, sb, sa);
      }
    }
  }

  drawImage(src, ...args) {
    if (!src || !src._pixels) return;
    const sw = src.naturalWidth || src.width;
    const sh = src.naturalHeight || src.height;
    if (!sw || !sh) return;

    let sx = 0;
    let sy = 0;
    let sWidth = sw;
    let sHeight = sh;
    let dx = 0;
    let dy = 0;
    let dWidth = sw;
    let dHeight = sh;
    if (args.length === 2) {
      [dx, dy] = args;
    } else if (args.length === 4) {
      [dx, dy, dWidth, dHeight] = args;
    } else if (args.length === 8) {
      [sx, sy, sWidth, sHeight, dx, dy, dWidth, dHeight] = args;
    }

    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(dx));
    const y0 = Math.max(0, Math.floor(dy));
    const x1 = Math.min(cw, Math.ceil(dx + dWidth));
    const y1 = Math.min(ch, Math.ceil(dy + dHeight));
    for (let py = y0; py < y1; py += 1) {
      const syf = sy + ((py - dy) * sHeight) / Math.max(1, dHeight);
      const spy = Math.max(0, Math.min(sh - 1, Math.floor(syf)));
      for (let px = x0; px < x1; px += 1) {
        const sxf = sx + ((px - dx) * sWidth) / Math.max(1, dWidth);
        const spx = Math.max(0, Math.min(sw - 1, Math.floor(sxf)));
        const sIdx = (spy * sw + spx) * 4;
        this._blend(
          (py * cw + px) * 4,
          src._pixels[sIdx],
          src._pixels[sIdx + 1],
          src._pixels[sIdx + 2],
          src._pixels[sIdx + 3]
        );
      }
    }
  }

  createImageData(w, h) {
    return new SoftwareImageData(w, h);
  }

  getImageData(x = 0, y = 0, w = this.canvas.width, h = this.canvas.height) {
    const rw = Math.max(1, Math.floor(w || this.canvas.width || 1));
    const rh = Math.max(1, Math.floor(h || this.canvas.height || 1));
    const out = new Uint8ClampedArray(rw * rh * 4);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.floor(x || 0);
    const y0 = Math.floor(y || 0);
    for (let py = 0; py < rh; py += 1) {
      const sy = y0 + py;
      if (sy < 0 || sy >= ch) continue;
      for (let px = 0; px < rw; px += 1) {
        const sx = x0 + px;
        if (sx < 0 || sx >= cw) continue;
        const sIdx = (sy * cw + sx) * 4;
        const dIdx = (py * rw + px) * 4;
        out[dIdx] = this.canvas._pixels[sIdx];
        out[dIdx + 1] = this.canvas._pixels[sIdx + 1];
        out[dIdx + 2] = this.canvas._pixels[sIdx + 2];
        out[dIdx + 3] = this.canvas._pixels[sIdx + 3];
      }
    }
    return new SoftwareImageData(out, rw, rh);
  }

  putImageData(imgData, dx = 0, dy = 0) {
    if (!imgData || !imgData.data) return;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.floor(dx || 0);
    const y0 = Math.floor(dy || 0);
    for (let py = 0; py < imgData.height; py += 1) {
      const ty = y0 + py;
      if (ty < 0 || ty >= ch) continue;
      for (let px = 0; px < imgData.width; px += 1) {
        const tx = x0 + px;
        if (tx < 0 || tx >= cw) continue;
        const sIdx = (py * imgData.width + px) * 4;
        const dIdx = (ty * cw + tx) * 4;
        this.canvas._pixels[dIdx] = imgData.data[sIdx];
        this.canvas._pixels[dIdx + 1] = imgData.data[sIdx + 1];
        this.canvas._pixels[dIdx + 2] = imgData.data[sIdx + 2];
        this.canvas._pixels[dIdx + 3] = imgData.data[sIdx + 3];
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
      for (const n of String(str || '').split(/\s+/)) {
        if (n) set.add(n);
      }
      sync();
    },
    toString() {
      return [...set].join(' ');
    },
  };
}

function matchesSimpleSelector(el, selector) {
  const s = selector.trim();
  if (s.startsWith('#')) return el.id === s.slice(1);
  const attrMatch = s.match(/^([A-Za-z0-9_-]+)?(\.[A-Za-z0-9_-]+)?\[([A-Za-z0-9_-]+)(?:="([^"]+)")?\]$/);
  if (attrMatch) {
    const [, tag, cls, attr, val] = attrMatch;
    if (tag && el.tagName !== tag.toUpperCase()) return false;
    if (cls && !el.classList.contains(cls.slice(1))) return false;
    if (!el._attrs.has(attr)) return false;
    if (val !== undefined && el._attrs.get(attr) !== val) return false;
    return true;
  }
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  return el.tagName === s.toUpperCase();
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDocument;
    this._attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) {
      this._attrs.set(k, String(v));
    }
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.dataset = {};
    this._listeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.isContentEditable = this._attrs.get('contenteditable') === 'true';
    this._textContent = '';
    this._innerHTML = '';
    this.scrollTop = 0;
    this._width = Math.max(1, Number(this._attrs.get('width') || 300));
    this._height = Math.max(1, Number(this._attrs.get('height') || 150));
    this._pixels =
      this.tagName === 'CANVAS'
        ? new Uint8ClampedArray(this._width * this._height * 4)
        : null;
    this._rect = { left: 40, top: 40, width: 220, height: 110, right: 260, bottom: 150 };

    for (const [k, v] of this._attrs.entries()) {
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[camel] = v;
      }
    }
  }

  get width() {
    return this._width;
  }
  set width(val) {
    const next = Math.max(1, Math.floor(Number(val) || 1));
    this._width = next;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    }
  }

  get height() {
    return this._height;
  }
  set height(val) {
    const next = Math.max(1, Math.floor(Number(val) || 1));
    this._height = next;
    if (this.tagName === 'CANVAS') {
      this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    }
  }

  get options() {
    return this.children.filter((c) => c.tagName === 'OPTION');
  }

  get id() {
    return this._attrs.get('id') || '';
  }
  set id(val) {
    this._attrs.set('id', String(val));
    if (this.ownerDocument) this.ownerDocument._indexId(this);
  }

  get className() {
    return this.classList.toString();
  }
  set className(val) {
    this.classList._resetFromString(val);
  }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(val) {
    this._textContent = String(val);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }

  get innerHTML() {
    return this._innerHTML;
  }
  set innerHTML(val) {
    this._innerHTML = String(val);
    if (val === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }

  get clientWidth() {
    return this._rect.width;
  }
  get clientHeight() {
    return this._rect.height;
  }

  setAttribute(name, value) {
    const str = String(value);
    this._attrs.set(name, str);
    if (name === 'id') this.id = str;
    else if (name === 'class') this.className = str;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'hidden') this.hidden = true;
    else if (name === 'title') this.title = str;
    else if (name === 'value') this.value = str;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = str;
    }
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'hidden') this.hidden = false;
    if (name === 'open') this.open = false;
    if (name === 'title') this.title = '';
    if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      delete this.dataset[camel];
    }
  }

  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._registerSubtree(child);
    return child;
  }

  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx !== -1) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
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
      event.preventDefault = () => {
        event.defaultPrevented = true;
      };
    }
    if (!event.stopPropagation) {
      event.stopPropagation = () => {
        event._stopped = true;
      };
    }
    let cur = this;
    while (cur && !event._stopped) {
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of [...set]) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  focus() {
    if (this.ownerDocument) {
      this.ownerDocument.activeElement = this;
    }
    this.dispatchEvent({ type: 'focusin', target: this, bubbles: true });
  }

  blur(relatedTarget = null) {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = relatedTarget || null;
    }
    this.dispatchEvent({ type: 'focusout', target: this, relatedTarget, bubbles: true });
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this, bubbles: true });
  }

  setPointerCapture() {}
  releasePointerCapture() {}

  closest(selector) {
    let cur = this;
    while (cur) {
      if (matchesSimpleSelector(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (matchesSimpleSelector(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  getContext(kind) {
    if (kind === '2d') {
      if (!this._ctx2d) this._ctx2d = new SoftwareContext2D(this);
      return this._ctx2d;
    }
    return null;
  }

  toDataURL() {
    const pixels = this._pixels || new Uint8ClampedArray(this._width * this._height * 4);
    const pngBytes = encodeRgbaPng(pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(pngBytes).toString('base64')}`;
  }

  getBoundingClientRect() {
    return this._rect;
  }

  showModal() {
    this.open = true;
  }

  close() {
    this.open = false;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    _byId: new Map(),
    _listeners: new Map(),
    hidden: false,
    activeElement: null,
    head: null,
    body: null,
    _indexId(el) {
      if (el.id) this._byId.set(el.id, el);
    },
    _registerSubtree(el) {
      this._indexId(el);
      for (const c of el.children) this._registerSubtree(c);
    },
    createElement(tag) {
      return new MockElement(tag, this);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, this);
    },
    getElementById(id) {
      return this._byId.get(id) || null;
    },
    querySelectorAll(sel) {
      const fromHead = this.head ? this.head.querySelectorAll(sel) : [];
      const fromBody = this.body ? this.body.querySelectorAll(sel) : [];
      return [...fromHead, ...fromBody];
    },
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    },
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    },
  };

  doc.head = new MockElement('head', doc);
  doc.body = new MockElement('body', doc);
  const bodyMatch = html.match(/<body>([\s\S]*?)<\/body>/i);
  assert.ok(bodyMatch, 'web/index.html must contain <body>...</body>');

  const voidTags = new Set(['input', 'path', 'br', 'hr', 'img', 'meta', 'link']);
  const cleaned = bodyMatch[1].replace(/<!--[\s\S]*?-->/g, '');
  const tagRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>/g;

  const stack = [doc.body];
  let match;
  while ((match = tagRe.exec(cleaned)) !== null) {
    const [, isClose, rawTag, rawAttrs] = match;
    const tag = rawTag.toLowerCase();
    if (tag === 'script') continue;

    if (isClose) {
      while (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() !== tag) {
        stack.pop();
      }
      if (stack.length > 1) stack.pop();
      continue;
    }

    const attrs = {};
    const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      if (am[1] === '/') continue;
      attrs[am[1]] = am[2] !== undefined ? am[2] : '';
    }
    const el = new MockElement(tag, doc, attrs);
    stack[stack.length - 1].appendChild(el);
    const selfClosing = rawAttrs.trim().endsWith('/') || voidTags.has(tag);
    if (!selfClosing) {
      stack.push(el);
    }
  }

  return doc;
}

// =============================================================================
// 4. Ephemeral Live `server.gpu_server --backend stub --port 0` Subprocess Helper
// =============================================================================

async function startLiveStubServer({
  enablePromptSuggestions = false,
  stubStepDelayMs = 0,
} = {}) {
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
  if (enablePromptSuggestions) {
    args.push('--enable-prompt-suggestions');
  }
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
          try {
            proc.kill('SIGKILL');
          } catch {
            // Process already exited.
          }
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
    if (proc.pid) {
      assertPidExitedEsrch(proc.pid, 'gpu_server');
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
          // Server socket still initializing.
        }
      }
      await new Promise((r) => setTimeout(r, 20));
    }
    throw new Error(`Timed out waiting for gpu_server --port 0: stdout=${stdout} stderr=${stderr}`);
  } catch (err) {
    await stop();
    throw err;
  }
}

// =============================================================================
// 5. Shared Live App Harness, Real Tracked Timers & Live HTTP Spy
// =============================================================================

function createTrackedTimers() {
  let nextIntervalId = 1;
  const intervals = new Map();

  function scheduleTimeout(fn, ms) {
    const id = setTimeout(() => {
      activeTrackedTimeouts.delete(id);
      fn();
    }, ms);
    activeTrackedTimeouts.add(id);
    return id;
  }

  function clearTimeoutFn(id) {
    activeTrackedTimeouts.delete(id);
    clearTimeout(id);
  }

  function scheduleInterval(fn, ms) {
    const id = nextIntervalId++;
    intervals.set(id, { fn, ms });
    activeTrackedIntervals.add(id);
    return id;
  }

  function clearIntervalFn(id) {
    intervals.delete(id);
    activeTrackedIntervals.delete(id);
  }

  return {
    intervals,
    scheduleTimeout,
    clearTimeoutFn,
    scheduleInterval,
    clearIntervalFn,
    fireAllIntervals() {
      for (const entry of Array.from(intervals.values())) {
        entry.fn();
      }
    },
  };
}

function createLiveHttpSpy() {
  const allUrls = [];
  const suggestCalls = [];
  const generateCalls = [];
  const cancelCalls = [];
  let inFlightCount = 0;

  const fetchImpl = async (url, init = {}) => {
    const urlStr = String(url);
    allUrls.push(urlStr);
    const parsedBody = typeof init.body === 'string' && init.body ? JSON.parse(init.body) : null;
    if (urlStr.includes('/jobs/') && urlStr.endsWith('/cancel')) {
      cancelCalls.push({ url: urlStr });
    }
    inFlightCount += 1;
    try {
      const response = await globalThis.fetch(url, init);
      if (urlStr.endsWith('/suggest-prompts')) {
        let resJson = null;
        try {
          resJson = JSON.parse(await response.clone().text());
        } catch {
          resJson = null;
        }
        suggestCalls.push({
          url: urlStr,
          status: response.status,
          req: parsedBody,
          res: resJson,
        });
      } else if (urlStr.endsWith('/generate')) {
        let resJson = null;
        try {
          resJson = JSON.parse(await response.clone().text());
        } catch {
          resJson = null;
        }
        generateCalls.push({
          url: urlStr,
          status: response.status,
          req: parsedBody,
          res: resJson,
        });
      }
      return response;
    } finally {
      inFlightCount -= 1;
    }
  };

  return {
    fetchImpl,
    allUrls,
    suggestCalls,
    generateCalls,
    cancelCalls,
    getInFlightCount: () => inFlightCount,
  };
}

async function waitForCondition(predicate, { timeoutMs = 5000, pollMs = 10, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const val = predicate();
    if (val) return val;
    await new Promise((r) => setTimeout(r, pollMs));
  }
  throw new Error(`Timed out after ${timeoutMs}ms waiting for: ${label}`);
}

function editObjectName(doc, name) {
  const list = doc.getElementById('material-list');
  list.querySelector('.is-active').querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
  const input = list.querySelector('.is-active').querySelector('#input-material-name');
  assert.ok(input, 'Double-click opens the name editor in the active object row');
  input.value = name;
  input.dispatchEvent({ type: 'input', isComposing: false });
  return input;
}

function getVisibleChips(doc, containerId) {
  const container = doc.getElementById(containerId);
  if (!container || container.classList.contains('is-hidden') || container.hidden) {
    return [];
  }
  return container.querySelectorAll('.prompt-suggestion-chip');
}

function decodeDataUrlOrB64ToImage(src) {
  const raw = String(src || '');
  const b64 = raw.startsWith('data:') ? raw.slice(raw.indexOf(',') + 1) : raw;
  const decoded = decodePngBytesStrict(new Uint8Array(Buffer.from(b64, 'base64')));
  return {
    width: decoded.width,
    height: decoded.height,
    naturalWidth: decoded.width,
    naturalHeight: decoded.height,
    _pixels: decoded.pixels,
  };
}

async function withLiveApp(
  {
    autoStartAutoPreview = false,
    autoPreviewIntervalMs = 5000,
    promptSuggestionOptions = {},
    canvasSize = 64,
  } = {},
  fn
) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);
  const spy = createLiveHttpSpy();
  const timers = createTrackedTimers();

  const winListeners = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: 1069,
    innerHeight: 744,
    devicePixelRatio: 1,
    location: { hostname: 'localhost', search: '' },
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
      const maxW = query.match(/max-width:\s*(\d+)px/);
      const matches = maxW ? win.innerWidth <= Number(maxW[1]) : false;
      return {
        media: query,
        matches,
        addEventListener() {},
        removeEventListener() {},
      };
    },
  };

  class MockResizeObserver {
    observe() {}
    disconnect() {}
  }

  let nextRafId = 1;
  const rafTimers = new Map();
  const trackedRaf = (cb) => {
    const id = nextRafId++;
    const handle = setTimeout(() => {
      rafTimers.delete(id);
      activeRafTimers.delete(id);
      cb(performance.now());
    }, 0);
    rafTimers.set(id, handle);
    activeRafTimers.add(id);
    return id;
  };
  const trackedCancelRaf = (id) => {
    const handle = rafTimers.get(id);
    if (handle !== undefined) {
      clearTimeout(handle);
      rafTimers.delete(id);
    }
    activeRafTimers.delete(id);
  };

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    Image: globalThis.Image,
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = MockResizeObserver;
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = trackedRaf;
  globalThis.cancelAnimationFrame = trackedCancelRaf;
  globalThis.ImageData = SoftwareImageData;
  globalThis.Image = class SoftwareMockImage {
    set src(val) {
      this._src = val;
      try {
        const decoded = decodeDataUrlOrB64ToImage(val);
        this.width = decoded.width;
        this.height = decoded.height;
        this.naturalWidth = decoded.naturalWidth;
        this.naturalHeight = decoded.naturalHeight;
        this._pixels = decoded._pixels;
        if (typeof this.onload === 'function') this.onload();
      } catch (err) {
        if (typeof this.onerror === 'function') this.onerror(err);
      }
    }
    get src() {
      return this._src;
    }
  };

  const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });
  const decodePng = async (b64) => decodeDataUrlOrB64ToImage(b64);

  const app = createAssetInkApp(doc, {
    initialView: WORKSPACE_VIEWS.EDITOR,
    libraryStore: store,
    autoSaveEnabled: false,
    decodePng,
    editorOptions: {
      fetchImpl: spy.fetchImpl,
      decodePng,
      autoStartAutoPreview,
      autoPreviewIntervalMs,
      scheduleInterval: timers.scheduleInterval,
      clearIntervalFn: timers.clearIntervalFn,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
      promptSuggestionOptions: {
        debounceMs: 30,
        requestTimeoutMs: 4000,
        holdIdleTimeoutMs: 3000,
        ...promptSuggestionOptions,
      },
    },
  });

  app.engine.newDocument(canvasSize, canvasSize);

  async function connectToLiveServer(baseUrl, name = 'Live Stub GPU') {
    app.connectionManager.registerServer({
      name,
      url: baseUrl,
      kindHint: 'gpu',
      select: true,
    });
    const res = await app.connectionManager.connect();
    assert.equal(res.ok, true, `Connected cleanly to ${baseUrl}`);
    return res;
  }

  try {
    await fn({ app, doc, win, spy, timers, connectToLiveServer });
  } finally {
    app.destroy();
    for (const id of Array.from(rafTimers.keys())) {
      trackedCancelRaf(id);
    }
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function paintLayerSwatch(app, layer, x0, y0, w, h, hex, maskIndex) {
  layer.drawingCtx.fillStyle = hex;
  layer.drawingCtx.fillRect(x0, y0, w, h);
  const cw = app.layerStore.width;
  for (let y = y0; y < y0 + h; y += 1) {
    for (let x = x0; x < x0 + w; x += 1) {
      layer.semanticMask.data[y * cw + x] = maskIndex;
    }
  }
  app.layerStore.incrementEditRevision(layer.id);
}

// =============================================================================
// Test 1: Default-Off Live `gpu_server` (`features.prompt_suggestions: false`)
// =============================================================================

test('1. Default-off live gpu_server: reports features.prompt_suggestions=false, UI hides chips cleanly with 0 errors, and direct POST /suggest-prompts returns HTTP 422 UNSUPPORTED_FEATURE', async () => {
  const server = await startLiveStubServer({ enablePromptSuggestions: false });

  try {
    // 1a. Live GET /capabilities reports features.prompt_suggestions === false
    const capRes = await globalThis.fetch(`${server.baseUrl}/capabilities`);
    assert.equal(capRes.status, 200);
    const caps = await capRes.json();
    assert.equal(caps.features.prompt_suggestions, false);
    assert.equal(caps.prompt_suggestions, undefined);

    // 1b. Real ConnectionManager + ConnectionPanel + PalettePanel + PromptSuggestionController
    await withLiveApp({}, async ({ app, doc, spy, connectToLiveServer }) => {
      await connectToLiveServer(server.baseUrl, 'Default-Off Stub GPU');

      assert.equal(app.connectionManager.capabilities.features.prompt_suggestions, false);
      const capChips = doc.getElementById('editor-cap-chips');
      assert.ok(
        capChips.textContent.includes('Prompt Suggestions: No'),
        `ConnectionPanel must show Prompt Suggestions: No (got: ${capChips.textContent})`
      );

      const matPromptInput = doc.getElementById('input-material-prompt');
      const globalPromptInput = doc.getElementById('input-global-prompt');

      // Naming object 薬瓶, focusing/editing Material Prompt, opening/editing Global Prompt -> 0 UI requests, chips hidden, 0 errors
      const matNameInput = editObjectName(doc, '薬瓶');
      matNameInput.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: false });
      matNameInput.blur();

      matPromptInput.focus();
      matPromptInput.value = '厚手のガラス';
      matPromptInput.dispatchEvent({ type: 'input', isComposing: false });
      matPromptInput.blur();

      doc.getElementById('dock-tab-reference').click();
      globalPromptInput.focus();
      globalPromptInput.value = '淡い水彩画';
      globalPromptInput.dispatchEvent({ type: 'input', isComposing: false });
      globalPromptInput.blur();

      await new Promise((r) => setTimeout(r, 80));

      assert.equal(
        spy.suggestCalls.length,
        0,
        'UI must NOT send POST /suggest-prompts when features.prompt_suggestions is false'
      );
      assert.equal(app.connectionManager.lastError, null, 'Zero connection/generation errors');
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);
      assert.equal(getVisibleChips(doc, 'global-prompt-suggestions').length, 0);
      assert.equal(doc.getElementById('material-prompt-suggestions').hidden, true);
      assert.equal(doc.getElementById('global-prompt-suggestions').hidden, true);
      assert.equal(app.paletteStore.getActiveMaterial().name, '薬瓶');
      assert.equal(app.paletteStore.getActiveMaterial().prompt, '厚手のガラス');
      assert.equal(app.paletteStore.globalPrompt, '淡い水彩画');
    });

    // 1c. Direct POST /suggest-prompts against default-off server returns HTTP 422 UNSUPPORTED_FEATURE
    const directRes = await globalThis.fetch(`${server.baseUrl}/suggest-prompts`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({
        request_id: 'direct-default-off-01',
        field_kind: 'material',
        material_name: '薬瓶',
        current_text: '',
        user_language: 'ja',
      }),
    });
    assert.equal(directRes.status, 422, 'Default-off server must reject POST /suggest-prompts with HTTP 422');
    const errBody = await directRes.json();
    assert.equal(errBody.error_code, 'UNSUPPORTED_FEATURE');
    assert.equal(errBody.retryable, false);
    assert.equal(errBody.details.feature, 'prompt_suggestions');
    assert.equal(errBody.details.endpoint, '/suggest-prompts');
    assert.equal(errBody.request_id, 'direct-default-off-01');
  } finally {
    await server.stop();
  }
});

// =============================================================================
// Test 2: Enabled Live `gpu_server`: Material Prompt (`薬瓶` -> tap -> `すりガラス`) & Negative Prompt Excluded
// =============================================================================

test('2. Enabled live gpu_server: Material Prompt 薬瓶 -> 3 real JP chips -> tap chip 1 appends once + 3 distinct follow-ups -> manual edit すりガラス fetches 3 frosted-consistent chips (Negative Prompt excluded)', async () => {
  const server = await startLiveStubServer({ enablePromptSuggestions: true });

  try {
    await withLiveApp({}, async ({ app, doc, spy, connectToLiveServer }) => {
      await connectToLiveServer(server.baseUrl, 'Prompt Suggestions Stub GPU');

      // Verify capabilities parity & ConnectionPanel chip
      const caps = app.connectionManager.capabilities;
      assert.equal(caps.features.prompt_suggestions, true);
      assert.equal(caps.prompt_suggestions.supported, true);
      assert.equal(caps.prompt_suggestions.endpoint, '/suggest-prompts');
      assert.equal(caps.prompt_suggestions.suggestion_count, 3);
      assert.ok(
        doc.getElementById('editor-cap-chips').textContent.includes('Prompt Suggestions: Yes'),
        'ConnectionPanel must report Prompt Suggestions: Yes'
      );

      // Start with empty material prompt and empty global prompt
      const activeMat = app.paletteStore.getActiveMaterial();
      app.engine.updateMaterial(activeMat.id, { prompt: '' });
      app.paletteStore.setGlobalPrompt('');

      const promptInput = doc.getElementById('input-material-prompt');
      const negPromptInput = doc.getElementById('input-negative-prompt');
      const editorEl = doc.querySelector('.material-editor');
      const matSuggestEl = doc.getElementById('material-prompt-suggestions');
      assert.equal(
        editorEl.children.indexOf(matSuggestEl),
        editorEl.children.indexOf(promptInput.parentNode) + 1,
        'Material suggestion chips sit directly below Material Prompt'
      );
      assert.equal(promptInput.value, '');

      // 2a. Name object `薬瓶` and confirm with Enter -> 3 real JP chips from live server
      const nameInput = editObjectName(doc, '薬瓶');
      assert.equal(spy.suggestCalls.length, 0, 'Typing material name does not query until confirmed');

      nameInput.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: false });
      nameInput.blur();
      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 1 &&
          getVisibleChips(doc, 'material-prompt-suggestions').length === 3,
        { label: '3 JP chips for 薬瓶' }
      );

      assert.equal(spy.suggestCalls.length, 1, 'Enter followed by blur must request suggestions only once');
      const firstCall = spy.suggestCalls[0];
      assert.equal(firstCall.status, 200);
      assert.equal(firstCall.req.field_kind, 'material');
      assert.equal(firstCall.req.material_name, '薬瓶');
      assert.equal(firstCall.req.current_text, '');
      assert.equal(firstCall.res.language, 'ja');
      assert.equal(firstCall.res.backend, 'heuristic');
      assert.equal(firstCall.res.suggestions.length, 3);

      const firstChips = getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent);
      assert.equal(firstChips.length, 3);
      assert.equal(new Set(firstChips.map(normalizeSuggestionClause)).size, 3, 'All 3 JP chips are distinct');
      for (const phrase of firstChips) {
        assert.equal(containsJapaneseText(phrase), true, `Expected JP chip for 薬瓶, got: ${phrase}`);
      }
      assert.equal(promptInput.value, '', 'Displaying chips must NEVER modify Material Prompt text');
      assert.equal(app.paletteStore.getActiveMaterial().prompt, '');
      assert.equal(spy.generateCalls.length, 0, 'Displaying chips must NEVER trigger /generate');

      // 2b. Tap chip 1 -> appends cleanly once and fetches 3 distinct JP follow-up chips
      const chip1Text = firstChips[0];
      getVisibleChips(doc, 'material-prompt-suggestions')[0].click();

      assert.equal(promptInput.value, chip1Text, 'Tapping chip 1 appends phrase cleanly once');
      assert.equal(app.paletteStore.getActiveMaterial().prompt, chip1Text);

      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 2 &&
          getVisibleChips(doc, 'material-prompt-suggestions').length === 3 &&
          getVisibleChips(doc, 'material-prompt-suggestions')[0].textContent !== chip1Text,
        { label: '3 distinct follow-up JP chips after tapping chip 1' }
      );

      const followUpCall = spy.suggestCalls[1];
      assert.equal(followUpCall.status, 200);
      assert.equal(followUpCall.req.field_kind, 'material');
      assert.equal(followUpCall.req.material_name, '薬瓶');
      assert.equal(followUpCall.req.current_text, chip1Text);
      assert.deepEqual(followUpCall.req.previous_suggestions, firstChips);
      assert.equal(followUpCall.res.language, 'ja');

      const followUpChips = getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent);
      assert.equal(followUpChips.length, 3);
      assert.equal(new Set(followUpChips.map(normalizeSuggestionClause)).size, 3, 'All 3 follow-ups are distinct');
      const firstChipKeys = new Set(firstChips.map(normalizeSuggestionClause));
      for (const phrase of followUpChips) {
        assert.equal(containsJapaneseText(phrase), true, `Expected JP follow-up chip, got: ${phrase}`);
        assert.equal(
          firstChipKeys.has(normalizeSuggestionClause(phrase)),
          false,
          `Follow-up chip "${phrase}" must not repeat prior suggestions`
        );
      }

      // Tapping a follow-up JP chip appends cleanly once with natural JP delimiter (`、`)
      const followUpChip1 = followUpChips[0];
      getVisibleChips(doc, 'material-prompt-suggestions')[0].click();
      assert.equal(
        promptInput.value,
        `${chip1Text}、${followUpChip1}`,
        'Tapping second JP chip appends cleanly once with Japanese ideographic comma'
      );
      assert.equal(app.paletteStore.getActiveMaterial().prompt, `${chip1Text}、${followUpChip1}`);
      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 3 &&
          getVisibleChips(doc, 'material-prompt-suggestions').length === 3,
        { label: 'third-round JP follow-up chips' }
      );
      assert.equal(spy.suggestCalls[2].status, 200);
      assert.equal(spy.suggestCalls[2].req.current_text, `${chip1Text}、${followUpChip1}`);

      // 2c. Manually edit Material Prompt to `すりガラス` -> fetches 3 frosted-consistent JP chips
      const callsBeforeEdit = spy.suggestCalls.length;
      promptInput.focus();
      promptInput.value = 'すりガラス';
      promptInput.dispatchEvent({ type: 'input', isComposing: false });

      await waitForCondition(
        () =>
          spy.suggestCalls.length > callsBeforeEdit &&
          app.promptSuggestions.getState().status === PROMPT_SUGGESTION_STATUS.READY &&
          getVisibleChips(doc, 'material-prompt-suggestions').length === 3,
        { label: '3 frosted-consistent JP chips after editing to すりガラス' }
      );

      const frostedCall = spy.suggestCalls.at(-1);
      assert.equal(frostedCall.status, 200);
      assert.equal(frostedCall.req.field_kind, 'material');
      assert.equal(frostedCall.req.material_name, '薬瓶');
      assert.equal(frostedCall.req.current_text, 'すりガラス');
      assert.equal(frostedCall.res.language, 'ja');

      const frostedChips = getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent);
      assert.equal(frostedChips.length, 3);
      assert.equal(new Set(frostedChips.map(normalizeSuggestionClause)).size, 3, 'All 3 frosted chips distinct');
      const contradictoryClearTerms = [
        '透明なガラス',
        '透き通ったガラス',
        '澄んだガラス',
        'クリアガラス',
        '鏡のような',
        '鏡面',
        'clear glass',
        'crystal clear',
        'transparent glass',
      ];
      for (const phrase of frostedChips) {
        assert.equal(containsJapaneseText(phrase), true, `Expected JP frosted chip, got: ${phrase}`);
        assert.notEqual(
          normalizeSuggestionClause(phrase),
          normalizeSuggestionClause('すりガラス'),
          'Frosted chip must not repeat すりガラス'
        );
        for (const bad of contradictoryClearTerms) {
          assert.equal(
            phrase.toLowerCase().includes(bad),
            false,
            `Frosted chip "${phrase}" must not contradict すりガラス with "${bad}"`
          );
        }
      }
      // Verify live frosted pool traits are present (e.g., matte/frosted surface, diffused glow/liquid, soft reflection)
      assert.ok(
        frostedChips.some((p) => /凹凸|ぼんやり|淡い反射|コルク|かすれた|曇り|微細な傷/.test(p)),
        `Expected frosted-glass consistent JP suggestions, got: ${JSON.stringify(frostedChips)}`
      );

      // 2d. IME composition gating over live HTTP: 0 requests while composing, 1 request after compositionend
      const callsBeforeIme = spy.suggestCalls.length;
      promptInput.dispatchEvent({ type: 'compositionstart' });
      promptInput.value = 'すりガラス、くも';
      promptInput.dispatchEvent({ type: 'input', isComposing: true });
      await new Promise((r) => setTimeout(r, 70));
      assert.equal(spy.suggestCalls.length, callsBeforeIme, 'Zero live requests during active IME composition');
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);

      promptInput.value = 'すりガラス、乾いた質感';
      promptInput.dispatchEvent({ type: 'compositionend' });
      await waitForCondition(
        () =>
          spy.suggestCalls.length > callsBeforeIme &&
          getVisibleChips(doc, 'material-prompt-suggestions').length === 3,
        { label: 'live suggestions after IME compositionend' }
      );
      assert.equal(spy.suggestCalls.at(-1).status, 200);
      assert.equal(spy.suggestCalls.at(-1).req.current_text, 'すりガラス、乾いた質感');

      // 2e. Negative Prompt remains STRICTLY excluded (no DOM chip container, 0 live requests)
      assert.equal(
        negPromptInput.parentNode.querySelector('.prompt-suggestions'),
        null,
        'Negative Prompt wrapper must have ZERO suggestion containers'
      );
      const callsBeforeNeg = spy.suggestCalls.length;
      negPromptInput.focus();
      negPromptInput.dispatchEvent({ type: 'compositionstart' });
      negPromptInput.value = 'ぼけ';
      negPromptInput.dispatchEvent({ type: 'input', isComposing: true });
      negPromptInput.value = 'blurry, lowres, watermark';
      negPromptInput.dispatchEvent({ type: 'compositionend' });
      negPromptInput.dispatchEvent({ type: 'input', isComposing: false });
      negPromptInput.blur();
      await new Promise((r) => setTimeout(r, 70));

      assert.equal(spy.suggestCalls.length, callsBeforeNeg, 'Negative Prompt must NEVER query /suggest-prompts');
      assert.equal(app.paletteStore.negativePrompt, 'blurry, lowres, watermark');

      // Verify 100% of HTTP traffic targeted strictly the local ephemeral stub server (0 external LLM calls)
      for (const reqUrl of spy.allUrls) {
        assert.ok(
          reqUrl.startsWith(`${server.baseUrl}/`),
          `All requests must stay on local server (${server.baseUrl}), got: ${reqUrl}`
        );
      }
    });
  } finally {
    await server.stop();
  }
});

// =============================================================================
// Test 3: Enabled Live `gpu_server`: Empty Global Prompt -> 3 Art Styles -> Tap Chip 1 -> Deepening Follow-Ups
// =============================================================================

test('3. Enabled live gpu_server: Opening empty Global Prompt populates 3 real distinct art-style chips -> tapping chip 1 appends cleanly once and fetches 3 deepening follow-up chips', async () => {
  const server = await startLiveStubServer({ enablePromptSuggestions: true });

  try {
    await withLiveApp({}, async ({ app, doc, spy, connectToLiveServer }) => {
      await connectToLiveServer(server.baseUrl, 'Global Prompt Stub GPU');

      const globalInput = doc.getElementById('input-global-prompt');
      app.paletteStore.setGlobalPrompt('');
      assert.equal(globalInput.value, '');

      // Verify Global Prompt chips container sits directly below Global Prompt and above Negative Prompt
      const globalPanel = doc.getElementById('global-prompt-panel');
      const globalSuggestEl = doc.getElementById('global-prompt-suggestions');
      const negInput = doc.getElementById('input-negative-prompt');
      assert.equal(
        globalPanel.children.indexOf(globalSuggestEl),
        globalPanel.children.indexOf(globalInput.parentNode) + 1
      );
      assert.ok(
        globalPanel.children.indexOf(globalSuggestEl) <
          globalPanel.children.indexOf(negInput.parentNode)
      );

      // 3a. Open empty Global Prompt tab -> populates 3 real distinct art-style chips from live server
      doc.getElementById('dock-tab-reference').click();
      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 1 &&
          getVisibleChips(doc, 'global-prompt-suggestions').length === 3,
        { label: '3 distinct art-style chips on empty Global Prompt open' }
      );

      const styleCall = spy.suggestCalls[0];
      assert.equal(styleCall.status, 200);
      assert.equal(styleCall.req.field_kind, 'global');
      assert.equal(styleCall.req.current_text, '');
      assert.equal(styleCall.req.material_name, '');
      assert.equal(styleCall.res.suggestions.length, 3);

      const styleChips = getVisibleChips(doc, 'global-prompt-suggestions').map((c) => c.textContent);
      assert.equal(styleChips.length, 3);
      assert.equal(new Set(styleChips.map(normalizeSuggestionClause)).size, 3, 'All 3 art-style chips distinct');
      assert.equal(globalInput.value, '', 'Showing Global Prompt chips must NEVER alter empty input');
      assert.equal(spy.generateCalls.length, 0, 'Showing Global Prompt chips must NEVER trigger /generate');

      // Empty Global Prompt chips must NOT leak concrete objects/scenes
      const forbiddenNouns = [
        'bottle',
        'potion',
        'sword',
        'castle',
        'forest',
        'cat',
        'character',
        'portrait',
        '薬瓶',
        '剣',
        '城',
        '森',
        '猫',
        '人物',
      ];
      for (const phrase of styleChips) {
        const lower = phrase.toLowerCase();
        for (const noun of forbiddenNouns) {
          assert.equal(
            lower.includes(noun),
            false,
            `Empty Global Prompt style chip "${phrase}" must not include object/scene "${noun}"`
          );
        }
      }

      // 3b. Tap chip 1 -> appends cleanly once and fetches 3 deepening follow-up chips
      const selectedStyle = styleChips[0];
      getVisibleChips(doc, 'global-prompt-suggestions')[0].click();

      assert.equal(globalInput.value, selectedStyle, 'Tapping Global Prompt chip 1 appends cleanly once');
      assert.equal(app.paletteStore.globalPrompt, selectedStyle);

      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 2 &&
          getVisibleChips(doc, 'global-prompt-suggestions').length === 3 &&
          getVisibleChips(doc, 'global-prompt-suggestions')[0].textContent !== selectedStyle,
        { label: '3 deepening follow-up Global Prompt chips' }
      );

      const deepenCall = spy.suggestCalls[1];
      assert.equal(deepenCall.status, 200);
      assert.equal(deepenCall.req.field_kind, 'global');
      assert.equal(deepenCall.req.current_text, selectedStyle);
      assert.deepEqual(deepenCall.req.previous_suggestions, styleChips);

      const deepenChips = getVisibleChips(doc, 'global-prompt-suggestions').map((c) => c.textContent);
      assert.equal(deepenChips.length, 3);
      assert.equal(new Set(deepenChips.map(normalizeSuggestionClause)).size, 3, 'All 3 deepening chips distinct');
      const styleKeys = new Set(styleChips.map(normalizeSuggestionClause));
      const contradictingStyles = selectedStyle.toLowerCase().includes('watercolor')
        ? ['oil painting', 'oil brushwork', 'cel-shaded', 'pixel art']
        : [];
      for (const phrase of deepenChips) {
        assert.equal(
          styleKeys.has(normalizeSuggestionClause(phrase)),
          false,
          `Deepening chip "${phrase}" must not repeat prior art-style chips`
        );
        for (const conflict of contradictingStyles) {
          assert.equal(
            phrase.toLowerCase().includes(conflict),
            false,
            `Deepening chip "${phrase}" must stay consistent with "${selectedStyle}" (no "${conflict}")`
          );
        }
      }

      // Tap deepening chip 1 -> appends cleanly once with natural delimiter and no duplication
      const selectedDeepen = deepenChips[0];
      getVisibleChips(doc, 'global-prompt-suggestions')[0].click();
      assert.equal(globalInput.value, `${selectedStyle}, ${selectedDeepen}`);
      assert.equal(app.paletteStore.globalPrompt, `${selectedStyle}, ${selectedDeepen}`);

      await waitForCondition(
        () =>
          spy.suggestCalls.length >= 3 &&
          getVisibleChips(doc, 'global-prompt-suggestions').length === 3,
        { label: 'third-round Global Prompt deepening chips' }
      );
      assert.equal(spy.suggestCalls[2].status, 200);
      assert.equal(spy.suggestCalls[2].req.current_text, `${selectedStyle}, ${selectedDeepen}`);

      // Verify 100% local traffic (0 external LLM calls)
      for (const reqUrl of spy.allUrls) {
        assert.ok(
          reqUrl.startsWith(`${server.baseUrl}/`),
          `All requests must stay on local server (${server.baseUrl}), got: ${reqUrl}`
        );
      }
    });
  } finally {
    await server.stop();
  }
});

// =============================================================================
// Test 4: Typing Hold/Release Over Live HTTP (`--stub-step-delay-ms 40`)
// =============================================================================

test('4. Live typing hold/release (--stub-step-delay-ms 40): holds new auto-previews while typing, NEVER cancels in-flight live ManualFinishController finish job, coalesces to latest per-layer edit on draw resume, and respects user-disabled auto-preview', async () => {
  const server = await startLiveStubServer({
    enablePromptSuggestions: true,
    stubStepDelayMs: 40,
  });

  try {
    await withLiveApp(
      {
        autoStartAutoPreview: true,
        autoPreviewIntervalMs: 5000,
        canvasSize: 64,
        promptSuggestionOptions: {
          debounceMs: 35,
          requestTimeoutMs: 5000,
          holdIdleTimeoutMs: 4000,
        },
      },
      async ({ app, doc, spy, connectToLiveServer }) => {
        await connectToLiveServer(server.baseUrl, 'Delayed Stub GPU (40ms/step)');

        const activeMat = app.paletteStore.getActiveMaterial();
        app.engine.updateMaterial(activeMat.id, { name: 'Potion Bottle', prompt: 'initial glass' });

        // Configure 3 layers: layer_01 (autoPreview ON), layer_02 (autoPreview ON), layer_03 (autoPreview OFF)
        const [layer1, layer2, layer3] = app.layerStore.getLayers();
        app.engine.renameLayer(layer2.id, 'Accent Layer');
        app.engine.renameLayer(layer3.id, 'Disabled Layer');
        app.layerStore.setLayerAutoPreview(layer1.id, true);
        app.layerStore.setLayerAutoPreview(layer2.id, true);
        app.layerStore.setLayerAutoPreview(layer3.id, false);
        app.engine.setActiveLayer(layer1.id);

        paintLayerSwatch(app, layer1, 8, 8, 20, 20, '#38BDF8', activeMat.maskIndex);
        paintLayerSwatch(app, layer2, 34, 8, 18, 18, '#F59E0B', activeMat.maskIndex);
        paintLayerSwatch(app, layer3, 12, 36, 20, 16, '#8B5A2B', activeMat.maskIndex);

        // Baseline auto-preview tick dispatches live previews for layer1 & layer2 (skips layer3)
        const baseTick = app.autoPreview.tick({ reason: 'interval' });
        assert.equal(baseTick.dispatched.length, 2);
        const baseOutcomes = await Promise.all(baseTick.promises);
        assert.deepEqual(
          baseOutcomes.map((o) => o.outcome),
          ['applied', 'applied']
        );
        assert.equal(spy.generateCalls.length, 2);
        for (const call of spy.generateCalls) {
          assert.equal(call.status, 200);
          assert.equal(call.req.mode, 'preview');
          assertValidRgbaPngBase64(call.res.image_png_base64, 64, 64);
        }

        const matPrompt = doc.getElementById('input-material-prompt');

        // 4a. Start typing -> engages typing hold and postpones new auto-preview ticks
        matPrompt.focus();
        matPrompt.value = 'thick blown glass';
        matPrompt.dispatchEvent({ type: 'input', isComposing: false });
        assert.equal(app.autoPreview.isInputSuggestionHeld(), true, 'Typing engages auto-preview hold');

        const heldTick1 = app.autoPreview.tick({ reason: 'interval' });
        assert.equal(heldTick1.dispatched.length, 0);
        assert.equal(heldTick1.skipped[0].reason, 'input_suggestion_hold');
        assert.equal(spy.generateCalls.length, 2, 'ZERO new auto-preview HTTP calls while typing hold is active');

        // 4b. Start a real live ManualFinishController `finish` job (~800ms+ with --stub-step-delay-ms 40)
        //     and keep typing + firing auto-preview ticks + editing layer2 while finish is genuinely in-flight!
        const finishPromise = app.manualFinish.generateFinish({ layerId: layer1.id });
        await waitForCondition(() => Boolean(app.manualFinish.activeRequest), {
          label: 'live manual finish request active',
        });
        const finishReqId = app.manualFinish.activeRequest.requestId;

        // Wait briefly so the live HTTP finish job is mid-execution inside stub_engine's step loop
        await new Promise((r) => setTimeout(r, 80));
        assert.ok(
          app.manualFinish.activeRequest && app.manualFinish.activeRequest.requestId === finishReqId,
          'Live ManualFinishController finish job must still be in-flight on server'
        );

        // Multiple prompt edits + multiple layer2 revisions + periodic ticks WHILE finish is in-flight
        matPrompt.value = 'thick blown glass, cork stopper';
        matPrompt.dispatchEvent({ type: 'input', isComposing: false });
        app.layerStore.incrementEditRevision(layer2.id); // rev 2
        app.layerStore.incrementEditRevision(layer2.id); // rev 3

        const heldTick2 = app.autoPreview.tick({ reason: 'interval' });
        assert.equal(heldTick2.dispatched.length, 0);
        assert.equal(heldTick2.skipped[0].reason, 'input_suggestion_hold');

        matPrompt.value = 'thick blown glass, cork stopper, red wax seal';
        matPrompt.dispatchEvent({ type: 'input', isComposing: false });
        paintLayerSwatch(app, layer2, 36, 12, 14, 14, '#EF4444', activeMat.maskIndex); // rev 4 (latest)

        const heldTick3 = app.autoPreview.tick({ reason: 'interval' });
        assert.equal(heldTick3.dispatched.length, 0);
        assert.equal(heldTick3.skipped[0].reason, 'input_suggestion_hold');

        // Typing hold MUST NEVER cancel the in-flight manual finish job!
        assert.equal(spy.cancelCalls.length, 0, 'ZERO /jobs/{id}/cancel calls during typing hold');
        assert.ok(
          app.manualFinish.activeRequest && app.manualFinish.activeRequest.requestId === finishReqId,
          'Manual finish remains uninterrupted while typing hold is active'
        );

        // Live manual finish completes cleanly with HTTP 200 & valid 64x64 RGBA PNG
        const finishRes = await finishPromise;
        assert.equal(finishRes.status, 'ready', 'Live manual finish must succeed uninterrupted');
        assert.equal(app.manualFinish.canConfirm(), true, 'Finish candidate is valid and confirmable');
        assert.equal(spy.cancelCalls.length, 0, 'ZERO cancellations throughout finish lifecycle');

        const finishCall = spy.generateCalls.find((c) => c.req.request_id === finishReqId);
        assert.ok(finishCall, 'Recorded live HTTP finish call');
        assert.equal(finishCall.status, 200);
        assert.equal(finishCall.req.mode, 'finish');
        assert.ok(
          finishCall.res.timings.gpu_ms >= 300,
          `Delayed stub finish must actually execute delayed steps (got gpu_ms=${finishCall.res.timings.gpu_ms})`
        );
        assertValidRgbaPngBase64(finishCall.res.image_png_base64, 64, 64);

        // Wait for queued debounced live /suggest-prompts response to settle behind finish
        await waitForCondition(
          () =>
            app.promptSuggestions.getState().status === PROMPT_SUGGESTION_STATUS.READY &&
            getVisibleChips(doc, 'material-prompt-suggestions').length === 3,
          { label: 'queued live prompt suggestions completed after finish' }
        );

        // Confirm ZERO preview requests ran while hold remained active (only baseline 2 previews + 1 finish = 3)
        assert.equal(spy.generateCalls.length, 3, 'No auto-previews dispatched before hold release');
        assert.equal(app.autoPreview.isInputSuggestionHeld(), true, 'Hold stays active until draw resume');

        // 4c. Resume drawing on canvas (`pointerdown`) -> releases hold and coalesces to ONLY latest per-layer edit!
        const genCountBeforeResume = spy.generateCalls.length;
        const displayCanvas = doc.getElementById('display-canvas');
        displayCanvas.dispatchEvent({
          type: 'pointerdown',
          pointerId: 1,
          pointerType: 'pen',
          isPrimary: true,
          button: 0,
          clientX: 60,
          clientY: 60,
        });

        assert.equal(
          app.autoPreview.isInputSuggestionHeld(),
          false,
          'Draw resume immediately releases typing hold'
        );

        await waitForCondition(
          () =>
            spy.generateCalls.length >= genCountBeforeResume + 2 &&
            app.autoPreview.getState().inFlightCount === 0,
          { label: 'coalesced per-layer live previews completed after draw resume' }
        );

        // End pointer gesture cleanly
        displayCanvas.dispatchEvent({
          type: 'pointerup',
          pointerId: 1,
          pointerType: 'pen',
          isPrimary: true,
          button: 0,
          clientX: 60,
          clientY: 60,
        });

        const resumeCalls = spy.generateCalls.slice(genCountBeforeResume);
        assert.equal(
          resumeCalls.length,
          2,
          'Exactly ONE coalesced preview per enabled dirty layer (layer1 & layer2; layer3 skipped)'
        );
        const byLayer = new Map(resumeCalls.map((c) => [c.req.layer_id, c]));
        assert.ok(byLayer.has(layer1.id), 'Coalesced preview dispatched for layer1');
        assert.ok(byLayer.has(layer2.id), 'Coalesced preview dispatched for layer2');
        assert.equal(byLayer.has(layer3.id), false, 'Disabled layer3 must NEVER be dispatched');

        const l1Call = byLayer.get(layer1.id);
        assert.equal(l1Call.status, 200);
        assert.equal(l1Call.req.mode, 'preview');
        assert.equal(
          l1Call.req.materials.find((m) => m.id === activeMat.id).prompt,
          'thick blown glass, cork stopper, red wax seal',
          'layer1 coalesced preview carries ONLY the latest Material Prompt'
        );
        assertValidRgbaPngBase64(l1Call.res.image_png_base64, 64, 64);

        const l2Call = byLayer.get(layer2.id);
        assert.equal(l2Call.status, 200);
        assert.equal(l2Call.req.mode, 'preview');
        assert.equal(layer2.editRevision, 4);
        assert.equal(
          l2Call.req.edit_revision,
          4,
          'layer2 coalesced preview carries ONLY latest edit_revision (4), skipping intermediate rev 2 & 3'
        );
        assertValidRgbaPngBase64(l2Call.res.image_png_base64, 64, 64);

        // Verify ZERO intermediate revisions (2, 3) or intermediate layer1 prompts were ever sent as previews
        const l2PreviewRevs = spy.generateCalls
          .filter((c) => c.req.mode === 'preview' && c.req.layer_id === layer2.id)
          .map((c) => c.req.edit_revision);
        assert.deepEqual(l2PreviewRevs, [1, 4], 'Only baseline rev 1 and coalesced latest rev 4 dispatched for layer2');
        const l1PreviewPrompts = spy.generateCalls
          .filter((c) => c.req.mode === 'preview' && c.req.layer_id === layer1.id)
          .map((c) => c.req.materials.find((m) => m.id === activeMat.id).prompt);
        assert.deepEqual(
          l1PreviewPrompts,
          ['initial glass', 'thick blown glass, cork stopper, red wax seal'],
          'Intermediate typed prompts were strictly held and coalesced to latest prompt on draw resume'
        );

        // 4d. Respects user-disabled auto-preview (both paused during hold AND already paused before typing)
        matPrompt.focus();
        matPrompt.value = 'smoked frosted bottle';
        matPrompt.dispatchEvent({ type: 'input', isComposing: false });
        assert.equal(app.autoPreview.isInputSuggestionHeld(), true);

        const genCountBeforePause = spy.generateCalls.length;
        app.connectionManager.setAutoPreviewPaused(true);
        assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'User pause releases hold cleanly');
        assert.equal(app.connectionManager.isAutoPreviewPaused(), true, 'Auto-preview remains user-paused');

        // Typing, blurring, draw resume, and interval tick while user-paused must NEVER re-enable or dispatch!
        matPrompt.value = 'smoked frosted bottle, brass cap';
        matPrompt.dispatchEvent({ type: 'input', isComposing: false });
        assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Do not acquire hold while user-paused');
        matPrompt.blur();
        displayCanvas.dispatchEvent({
          type: 'pointerdown',
          pointerId: 2,
          pointerType: 'pen',
          isPrimary: true,
          button: 0,
          clientX: 64,
          clientY: 64,
        });
        displayCanvas.dispatchEvent({
          type: 'pointerup',
          pointerId: 2,
          pointerType: 'pen',
          isPrimary: true,
          button: 0,
          clientX: 64,
          clientY: 64,
        });
        const pausedTick = app.autoPreview.tick({ reason: 'interval' });
        assert.equal(pausedTick.dispatched.length, 0);
        assert.equal(pausedTick.skipped[0].reason, 'auto_preview_paused');

        // Wait for any debounced suggestion call to finish before teardown, then assert 0 generate calls
        await waitForCondition(() => spy.getInFlightCount() === 0, {
          label: 'all live HTTP requests settled before cleanup',
        });

        assert.equal(app.connectionManager.isAutoPreviewPaused(), true, 'Must NEVER auto-resume user-disabled auto-preview');
        assert.equal(
          spy.generateCalls.length,
          genCountBeforePause,
          'ZERO auto-preview HTTP dispatches while user-paused'
        );
        assert.equal(
          spy.generateCalls.filter((c) => c.req.layer_id === layer3.id).length,
          0,
          'Per-layer disabled layer3 received ZERO /generate calls across entire test'
        );
      }
    );
  } finally {
    await server.stop();
  }
});

// =============================================================================
// Test 5: Runtime Hygiene & Zero Leaked Subprocesses (`ESRCH` Verified)
// =============================================================================

test('5. Runtime hygiene: < 15s runtime, 0 uncaught errors, 0 unhandled rejections, 0 hanging timers, and explicit ESRCH verification for every spawned gpu_server PID', () => {
  const elapsedMs = Date.now() - SUITE_START_MS;
  assert.ok(elapsedMs < 15_000, `Suite runtime must be < 15s (actual: ${elapsedMs}ms)`);
  assert.equal(
    uncaughtErrors.length,
    0,
    `Zero uncaught exceptions: ${uncaughtErrors.map(String).join('; ')}`
  );
  assert.equal(
    unhandledRejections.length,
    0,
    `Zero unhandled rejections: ${unhandledRejections.map(String).join('; ')}`
  );
  assert.equal(activeTrackedTimeouts.size, 0, 'Zero hanging tracked timeouts');
  assert.equal(activeTrackedIntervals.size, 0, 'Zero hanging tracked intervals');
  assert.equal(activeRafTimers.size, 0, 'Zero hanging RAF timers');
  assert.equal(liveServerProcs.size, 0, 'Zero remaining live gpu_server subprocess handles');
  assert.ok(
    spawnedPids.length >= 4,
    `Spawned and tore down ${spawnedPids.length} ephemeral gpu_server processes`
  );

  for (const pid of spawnedPids) {
    assertPidExitedEsrch(pid, 'ephemeral gpu_server');
  }

  process.off('uncaughtException', onUncaughtException);
  process.off('unhandledRejection', onUnhandledRejection);
});
