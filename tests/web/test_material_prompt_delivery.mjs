/**
 * End-to-End Browser Material Prompt & Mask Delivery Audit for Issue #73 (parent #72).
 *
 * Audits the exact browser pipeline:
 *   PalettePanel (#input-material-prompt / #input-material-name / #btn-material-add /
 *                 #input-show-semantic-overlay)
 *     -> CanvasEngine (brush strokes + semanticMask + updateMaterial)
 *     -> PaletteStore
 *     -> LayerStore (exportLayerApiInput / exportLayerMaterials)
 *     -> AutoPreviewScheduler (settingsVersion / computeLayerSettingsFingerprint / tick)
 *     -> ConnectionManager -> HTTP POST /generate -> live server.gpu_server (--backend stub)
 *
 * Verifies:
 * 1. Painting Wood (#8B5A2B), Metal (#B0B8C1), and Pink Lace Band (#FFD4D4) on a 512x512
 *    transparent layer with blank global_prompt / negative_prompt and no reference image
 *    yields non-empty, strictly disjoint 512x512 semantic masks + working mask overlay.
 * 2. Editing ONLY the lace material's `prompt` increments AutoPreviewScheduler settingsVersion
 *    and dispatches a fresh /generate carrying the exact Japanese prompt and exact 512x512
 *    binary mask matching the painted pink band (even though edit_revision is unchanged).
 * 3. Swapping ONLY the lace prompt to plain control "無地のピンクの布" dispatches cleanly with
 *    identical wood/metal prompts and byte-identical 512x512 masks.
 * 4. Renaming ONLY the material's `name` keeps id/maskIndex immutable, increments
 *    settingsVersion, and dispatches updated `name` + intact 512x512 mask.
 * 5. Japanese IME composition (compositionstart -> input[isComposing] -> compositionend)
 *    and change-only commits work safely without premature half-composed triggers.
 * 6. Switching/adding a material while #input-material-prompt holds focus (macOS WebKit
 *    button click behavior) syncs the selected row and prompt immediately.
 * 7. In-flight prompt edits discard stale previews and trigger immediate coalesced follow-up.
 * 8. Live HTTP correlation against real `python3 -m server.gpu_server --backend stub` verifies
 *    matching `request_id`, `applied_settings.active_material_ids`, `material_prompts_applied`,
 *    and `regional_conditioning_strategy === 'regional_multidiffusion'`.
 *
 * Run with: /usr/local/bin/node --test tests/web/test_material_prompt_delivery.mjs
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

const JP_FLORAL_LACE = '美しいふんわりしたレース。装飾感のある花柄がある。';
const JP_PLAIN_CLOTH = '無地のピンクの布';
const JP_LACE_NAME = '花柄のレース';

// =============================================================================
// 1. Minimal Spec-Compliant 8-bit Straight-Alpha PNG Encoder & Decoder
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
  if (colorType === 6) rgba.set(raw);
  return { width, height, data: rgba };
}

// =============================================================================
// 2. Pixel-Backed Software 2D Canvas + Faithful Headless DOM Harness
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
  fill() {
    const parsed = parseColor(this.fillStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    for (const op of this._ops) {
      if (op.type !== 'arc') continue;
      const cx = this._t[0] * op.x + this._t[4];
      const cy = this._t[3] * op.y + this._t[5];
      const rad = op.r * Math.abs(this._t[0]);
      const r2 = rad * rad;
      const x0 = Math.max(0, Math.floor(cx - rad));
      const y0 = Math.max(0, Math.floor(cy - rad));
      const x1 = Math.min(cw - 1, Math.ceil(cx + rad));
      const y1 = Math.min(ch - 1, Math.ceil(cy + rad));
      for (let py = y0; py <= y1; py += 1) {
        const dy = py + 0.5 - cy;
        const row = py * cw * 4;
        for (let px = x0; px <= x1; px += 1) {
          const dx = px + 0.5 - cx;
          if (dx * dx + dy * dy <= r2) {
            blendPx(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
          }
        }
      }
    }
  }
  stroke() {
    const parsed = parseColor(this.strokeStyle);
    if (!parsed) return;
    const [r, g, b, a] = parsed;
    const effA = Math.round(a * this.globalAlpha);
    const rad = Math.max(0.5, (this.lineWidth * Math.abs(this._t[0])) / 2);
    const r2 = rad * rad;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const buf = this.canvas._pixels;
    let cur = null;
    for (const op of this._ops) {
      if (op.type === 'moveTo') {
        cur = { x: this._t[0] * op.x + this._t[4], y: this._t[3] * op.y + this._t[5] };
      } else if (op.type === 'lineTo' && cur) {
        const x2 = this._t[0] * op.x + this._t[4];
        const y2 = this._t[3] * op.y + this._t[5];
        const dx = x2 - cur.x;
        const dy = y2 - cur.y;
        const len2 = dx * dx + dy * dy;
        const x0 = Math.max(0, Math.floor(Math.min(cur.x, x2) - rad));
        const x1 = Math.min(cw - 1, Math.ceil(Math.max(cur.x, x2) + rad));
        const y0 = Math.max(0, Math.floor(Math.min(cur.y, y2) - rad));
        const y1 = Math.min(ch - 1, Math.ceil(Math.max(cur.y, y2) + rad));
        for (let py = y0; py <= y1; py += 1) {
          const pcy = py + 0.5;
          const row = py * cw * 4;
          for (let px = x0; px <= x1; px += 1) {
            const pcx = px + 0.5;
            const t = len2 > 1e-9 ? Math.max(0, Math.min(1, ((pcx - cur.x) * dx + (pcy - cur.y) * dy) / len2)) : 0;
            const ddx = pcx - (cur.x + t * dx);
            const ddy = pcy - (cur.y + t * dy);
            if (ddx * ddx + ddy * ddy <= r2) {
              blendPx(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
            }
          }
        }
        cur = { x: x2, y: y2 };
      }
    }
  }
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
          if (sa === 0) continue;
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
        if (sa === 0) continue;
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
  toggle(n, force) {
    if (force === undefined) {
      if (this._set.has(n)) {
        this._set.delete(n);
        return false;
      }
      this._set.add(n);
      return true;
    }
    if (force) this._set.add(n);
    else this._set.delete(n);
    return Boolean(force);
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
    this.className = '';
    this.classList = new MiniClassList();
    this.style = {};
    this.dataset = {};
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.textContent = '';
    this._rect = { left: 0, top: 0, width: 600, height: 600 };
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
  removeChild(child) {
    const index = this.children.indexOf(child);
    if (index < 0) throw new Error('Not a child');
    this.children.splice(index, 1);
    child.parentNode = null;
    return child;
  }
  setAttribute(k, v) {
    this.attributes.set(k, String(v));
    if (k === 'id') this.id = String(v);
  }
  getAttribute(k) {
    return this.attributes.has(k) ? this.attributes.get(k) : null;
  }
  removeAttribute(k) {
    this.attributes.delete(k);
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
  focus() {
    this.ownerDocument.activeElement = this;
  }
  blur() {
    if (this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = this.ownerDocument.body;
    }
  }
  click() {
    this.dispatchEvent({ type: 'click' });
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
    if (sel.startsWith('#') || sel.startsWith('.')) {
      const target = sel.slice(1);
      const matches = sel.startsWith('#')
        ? (node) => node.id === target
        : (node) => node.classList.contains(target) || node.className.split(/\s+/).includes(target);
      const walk = (node) => {
        if (matches(node)) return node;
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
    this._width = 300;
    this._height = 150;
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
  doc.createElementNS = (_ns, tag) => doc.createElement(tag);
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

// Import real AssetInk ES modules AFTER headless DOM globals are installed
const { CanvasEngine, TOOLS } = await import('../../web/src/canvas/engine.js');
const { buildFinalRenderInput } = await import('../../web/src/canvas/finalRenderInput.js');
const { LayerStore } = await import('../../web/src/canvas/layerStore.js');
const { PaletteStore } = await import('../../web/src/canvas/paletteStore.js');
const { createPalettePanel } = await import('../../web/src/canvas/palettePanel.js');
const { ConnectionManager } = await import('../../web/src/editor/connectionManager.js');
const { AutoPreviewScheduler } = await import('../../web/src/editor/autoPreviewScheduler.js');

// =============================================================================
// 3. Shared Test Helpers
// =============================================================================

function create512EngineWithPanel() {
  const viewportEl = document.createElement('div');
  viewportEl._rect = { left: 0, top: 0, width: 600, height: 600 };
  const displayCanvas = document.createElement('canvas');
  displayCanvas._rect = { left: 0, top: 0, width: 600, height: 600 };
  document.body.innerHTML = '';
  document.body.appendChild(viewportEl);
  viewportEl.appendChild(displayCanvas);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: viewportEl,
    width: 512,
    height: 512,
    dprProvider: () => 1,
  });
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);
  // Exact 1:1 viewport transform (pan=0, zoom=1) for deterministic canvas-pixel strokes
  engine.viewport.zoom = 1;
  engine.viewport.panX = 0;
  engine.viewport.panY = 0;
  engine.setTool(TOOLS.BRUSH);
  engine.setBrushSize(36);

  const panel = createPalettePanel(engine);
  document.body.appendChild(panel.element);

  return { engine, panel, displayCanvas };
}

function paintHorizontalStroke(engine, displayCanvas, y, x0, x1, pointerId = 1) {
  const send = (type, x, buttons) => {
    displayCanvas.dispatchEvent({
      type,
      pointerId,
      pointerType: 'mouse',
      isPrimary: true,
      button: type === 'pointermove' ? -1 : 0,
      buttons,
      clientX: x,
      clientY: y,
      pressure: buttons > 0 ? 0.5 : 0,
      tiltX: 0,
      tiltY: 0,
      timeStamp: performance.now(),
    });
  };
  send('pointerdown', x0, 1);
  for (let x = x0 + 24; x < x1; x += 24) {
    send('pointermove', x, 1);
  }
  send('pointermove', x1, 1);
  send('pointerup', x1, 0);
}

/**
 * Paint the exact Issue #72/#73 3-material scene on a 512x512 layer with blank
 * global_prompt / negative_prompt and no reference image.
 */
function buildIssue73Scene(engine, panel, displayCanvas) {
  // Confirm blank global_prompt & negative_prompt and no reference image (#72)
  assert.equal(engine.paletteStore.globalPrompt, '');
  assert.equal(engine.paletteStore.negativePrompt, '');
  assert.equal(engine.paletteStore.referenceImage, null);

  // 1. Paint Wood (#8B5A2B) upper band
  engine.selectMaterial('mat_wood');
  paintHorizontalStroke(engine, displayCanvas, 120, 80, 430, 1);

  // 2. Paint Metal (#B0B8C1) lower band
  engine.selectMaterial('mat_metal');
  paintHorizontalStroke(engine, displayCanvas, 380, 80, 430, 2);

  // 3. Add 3rd material via PalettePanel "+" button, set pink #FFD4D4, paint middle band
  const addBtn = panel.element.querySelector('#btn-material-add');
  addBtn.click();
  const laceMat = engine.paletteStore.getActiveMaterial();
  assert.ok(laceMat && laceMat.id !== 'mat_wood' && laceMat.id !== 'mat_metal');
  engine.updateMaterial(laceMat.id, { color: '#FFD4D4', prompt: '' });
  paintHorizontalStroke(engine, displayCanvas, 250, 80, 430, 3);

  return { laceMatId: laceMat.id, laceMaskIndex: laceMat.maskIndex };
}

function makeFakeFetchCapturingPayloads({ delayMs = 0 } = {}) {
  const captured = [];
  const caps = {
    api_version: '0.1.0',
    server_kind: 'gpu',
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    modes: {
      preview: { supported: true, supports_negative_prompt: true },
      finish: { supported: true, supports_negative_prompt: true },
    },
    reference_image: { supported: true, modes: ['style'], default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
  };
  const health = {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'gpu',
    gpu: { available: true, device_name: 'NVIDIA A100-SXM4-40GB' },
  };

  const pendingResolvers = [];

  const fetchImpl = async (url, init = {}) => {
    if (url.endsWith('/health')) {
      return { status: 200, text: async () => JSON.stringify(health) };
    }
    if (url.endsWith('/capabilities')) {
      return { status: 200, text: async () => JSON.stringify(caps) };
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      captured.push(payload);
      if (delayMs === 'manual') {
        await new Promise((resolve) => pendingResolvers.push(resolve));
      } else if (delayMs > 0) {
        await new Promise((resolve) => setTimeout(resolve, delayMs));
      }
      const response = {
        api_version: '0.1.0',
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode,
        status: 'completed',
        width: 512,
        height: 512,
        image_png_base64: payload.image_png_base64,
        applied_settings: {
          mode: payload.mode,
          active_material_ids: (payload.materials || []).map((m) => m.id),
          material_prompts_applied: Object.fromEntries(
            (payload.materials || []).map((m) => [m.id, m.prompt || m.name])
          ),
          regional_conditioning_strategy:
            (payload.materials || []).length >= 2 ? 'regional_multidiffusion' : 'single_pass',
        },
        timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 15, encode_ms: 2, total_ms: 20 },
        warnings: [],
      };
      return { status: 200, text: async () => JSON.stringify(response) };
    }
    if (url.includes('/cancel')) {
      return {
        status: 200,
        text: async () => JSON.stringify({ cancelled: true, status: 'cancelled', previous_state: 'running' }),
      };
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  return {
    fetchImpl,
    captured,
    releaseNext() {
      const fn = pendingResolvers.shift();
      if (fn) fn();
    },
  };
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

async function waitForHealth(baseUrl, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(`${baseUrl}/health`);
      if (r.status === 200) {
        const body = await r.json();
        if (body.status === 'ready') return body;
      }
    } catch {
      // keep waiting
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for ${baseUrl}/health`);
}

// =============================================================================
// 4. Test Cases
// =============================================================================

test('Final render scales committed and drawn pixels and disjoint material masks without editing the layer', () => {
  const store = new LayerStore({ width: 96, height: 64 });
  const palette = new PaletteStore();
  store.setPaletteStore(palette);
  const layer = store.getActiveLayer();
  const preview = document.createElement('canvas');
  preview.width = 96;
  preview.height = 64;
  preview.getContext('2d').fillRect(0, 0, 96, 64);
  assert.ok(store.applyPreview(layer.id, layer.editRevision, preview).accepted);
  assert.equal(buildFinalRenderInput(store, layer.id, { width: 144, height: 96 }), null);

  palette.setGlobalPrompt('game prop');
  palette.setNegativePrompt('blur');
  palette.setReferenceImage({ image_png_base64: store.exportLayerPngBase64(), mode: 'style', weight: 0.8 });
  const [wood, metal] = palette.getMaterials();
  layer.committedCtx.fillStyle = wood.color;
  layer.committedCtx.fillRect(0, 0, 41, 63);
  layer.drawingCtx.fillStyle = metal.color;
  layer.drawingCtx.fillRect(41, 0, 55, 63);
  for (let y = 0; y < 63; y += 1) {
    for (let x = 0; x < 96; x += 1) {
      layer.semanticMask.set(x, y, x < 41 ? wood.maskIndex : metal.maskIndex);
    }
  }

  const before = store.exportLayerApiInput(layer.id);
  assert.deepEqual(buildFinalRenderInput(store, layer.id, { width: 96, height: 64 }), before);
  const result = buildFinalRenderInput(store, layer.id, { width: 144, height: 96 });
  const image = decodePngBase64ToRgba(result.image_png_base64);
  assert.deepEqual([result.width, result.height], [144, 96]);
  assert.deepEqual([image.width, image.height], [144, 96]);
  assert.deepEqual([...image.data.slice(0, 4)], [139, 90, 43, 255]);
  assert.deepEqual([...image.data.slice(143 * 4, 144 * 4)], [176, 184, 193, 255]);
  assert.equal(image.data.at(-1), 0, 'the display-only preview is excluded');

  const metadata = ({ width, height, image_png_base64, materials, ...rest }) => ({
    ...rest, materials: materials.map(({ mask_png_base64, ...material }) => material),
  });
  assert.deepEqual(metadata(result), metadata(before));
  const masks = result.materials.map((mat) => decodePngBase64ToRgba(mat.mask_png_base64));
  assert.deepEqual(masks.map(({ width, height }) => [width, height]), [[144, 96], [144, 96]]);
  // At 1.5×, pixel centers x=61 and y=94 land on the source boundaries x=41 and y=63.
  for (let y = 0; y < 96; y += 1) {
    for (let x = 0; x < 144; x += 1) {
      const offset = (y * 144 + x) * 4;
      for (let c = 0; c < 4; c += 1) {
        assert.equal(masks[0].data[offset + c], y < 94 && x < 61 ? 255 : 0);
        assert.equal(masks[1].data[offset + c], y < 94 && x >= 61 ? 255 : 0);
      }
    }
  }
  assert.deepEqual(store.exportLayerApiInput(layer.id), before);
  assert.ok(store.hasFreshPreview(layer.id));
});

test('Overlapping render tiles sample image and material masks in full output coordinates', () => {
  const store = new LayerStore({ width: 96, height: 80 });
  const palette = new PaletteStore();
  store.setPaletteStore(palette);
  const layer = store.getActiveLayer();
  const [wood, metal] = palette.getMaterials();
  layer.drawingCtx.fillStyle = wood.color;
  layer.drawingCtx.fillRect(18, 10, 31, 60);
  layer.committedCtx.fillStyle = metal.color;
  layer.committedCtx.fillRect(49, 10, 29, 60);
  for (let y = 10; y < 70; y += 1) {
    for (let x = 18; x < 78; x += 1) {
      layer.semanticMask.set(x, y, x < 49 ? wood.maskIndex : metal.maskIndex);
    }
  }
  const size = { width: 157, height: 131 };
  const decode = (input) => [input.image_png_base64, ...input.materials.map(m => m.mask_png_base64)]
    .map(decodePngBase64ToRgba);
  const full = decode(buildFinalRenderInput(store, layer.id, size));
  assert.equal(full.length, 3);
  for (const tile of [{ x: 0, y: 0, width: 96, height: 92 }, { x: 61, y: 39, width: 96, height: 92 }]) {
    const input = buildFinalRenderInput(store, layer.id, size, tile);
    assert.deepEqual([input.width, input.height], [tile.width, tile.height]);
    const images = decode(input);
    assert.equal(images.length, full.length);
    for (const [index, { width, height, data }] of images.entries()) {
      assert.deepEqual([width, height], [tile.width, tile.height]);
      for (let row = 0; row < height; row++) {
        const offset = ((row + tile.y) * size.width + tile.x) * 4;
        assert.deepEqual(data.subarray(row * width * 4, (row + 1) * width * 4),
          full[index].data.subarray(offset, offset + width * 4));
      }
    }
  }

  const tile = { x: 0, y: 0, width: 64, height: 64 };
  const createCanvas = store._createCanvas;
  store._createCanvas = (w, h) => {
    assert.deepEqual([w, h], [64, 64], 'no full-resolution intermediate canvas');
    return createCanvas(w, h);
  };
  const large = { width: 4096, height: 3413 };
  assert.equal(buildFinalRenderInput(store, layer.id, large, tile), null);
  assert.throws(() => buildFinalRenderInput(store, layer.id, large, { ...tile, width: 2049 }), RangeError);
  assert.throws(() => buildFinalRenderInput(store, layer.id, large, { ...tile, height: 63 }), RangeError);
  assert.throws(() => buildFinalRenderInput(store, layer.id, size, { ...tile, x: 94 }), RangeError);
});

test('1. 512x512 3-material #72/#73 strokes build strictly disjoint masks and semantic overlay', () => {
  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  try {
    const { laceMatId, laceMaskIndex } = buildIssue73Scene(engine, panel, displayCanvas);
    const layer = engine.layerStore.getActiveLayer();
    const woodMat = engine.paletteStore.getMaterial('mat_wood');
    const metalMat = engine.paletteStore.getMaterial('mat_metal');

    const woodCount = layer.semanticMask.countPixels(woodMat.maskIndex);
    const metalCount = layer.semanticMask.countPixels(metalMat.maskIndex);
    const laceCount = layer.semanticMask.countPixels(laceMaskIndex);

    assert.ok(woodCount > 5000, `Expected painted wood pixels, got ${woodCount}`);
    assert.ok(metalCount > 5000, `Expected painted metal pixels, got ${metalCount}`);
    assert.ok(laceCount > 5000, `Expected painted pink lace pixels, got ${laceCount}`);

    // Pink band center pixel maps to laceMatId; wood/metal centers map to their own indices
    assert.equal(layer.semanticMask.get(256, 120), woodMat.maskIndex);
    assert.equal(layer.semanticMask.get(256, 250), laceMaskIndex);
    assert.equal(layer.semanticMask.get(256, 380), metalMat.maskIndex);

    // Toggle "Masks" diagnostic overlay via PalettePanel checkbox (#73 investigation item 1)
    const overlayCb = panel.element.querySelector('#input-show-semantic-overlay');
    overlayCb.checked = true;
    overlayCb.dispatchEvent({ type: 'change' });
    assert.equal(engine.showSemanticOverlay, true);

    const ovPixels = engine.semanticOverlayCanvas._pixels;
    const at = (x, y) => {
      const o = (y * 512 + x) * 4;
      return [ovPixels[o], ovPixels[o + 1], ovPixels[o + 2], ovPixels[o + 3]];
    };
    const woodTint = at(256, 120);
    const laceTint = at(256, 250);
    const metalTint = at(256, 380);
    assert.equal(woodTint[3], 115);
    assert.equal(laceTint[3], 115);
    assert.equal(metalTint[3], 115);
    assert.notDeepEqual(laceTint, woodTint, 'Lace overlay hue differs from wood');
    assert.notDeepEqual(laceTint, metalTint, 'Lace overlay hue differs from metal');

    const exported = engine.layerStore.exportLayerApiInput(layer.id);
    assert.equal(exported.width, 512);
    assert.equal(exported.height, 512);
    assert.equal(exported.global_prompt, '');
    assert.equal(exported.negative_prompt, '');
    assert.equal(exported.materials.length, 3);
    assert.equal(exported.materials[2].id, laceMatId);
    assert.equal(exported.materials[2].color, '#FFD4D4');
  } finally {
    panel.destroy();
    engine.destroy();
  }
});

test('2. Editing ONLY lace prompt via PalettePanel bumps settingsVersion and sends exact JP description + 512x512 mask', async () => {
  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  const { fetchImpl, captured } = makeFakeFetchCapturingPayloads();
  const conn = new ConnectionManager({ engine, fetchImpl, storage: null });
  const scheduler = new AutoPreviewScheduler({
    engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    await conn.connect();
    const { laceMatId, laceMaskIndex } = buildIssue73Scene(engine, panel, displayCanvas);
    const layer = engine.layerStore.getActiveLayer();

    // Tick 1: initial auto-preview for painted 3-material layer
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 1);
    const r1 = await Promise.all(t1.promises);
    assert.equal(r1[0].outcome, 'applied');
    assert.equal(captured.length, 1);
    const revAfterPaint = layer.editRevision;
    const settingsVerBeforeEdit = scheduler.settingsVersion;

    // Tick 1b: unchanged -> must skip cleanly
    const tSkip = scheduler.tick({ reason: 'interval' });
    assert.equal(tSkip.dispatched.length, 0);

    // Edit ONLY lace prompt via PalettePanel #input-material-prompt (no pixel edits!)
    const promptInput = panel.element.querySelector('#input-material-prompt');
    promptInput.value = JP_FLORAL_LACE;
    promptInput.dispatchEvent({ type: 'input', isComposing: false });

    assert.equal(layer.editRevision, revAfterPaint, 'Prompt-only edit does not mutate editRevision');
    assert.equal(
      scheduler.settingsVersion,
      settingsVerBeforeEdit + 1,
      'AutoPreviewScheduler must increment settingsVersion on prompt-only edit'
    );

    // Tick 2: MUST dispatch a fresh /generate request for layer_01!
    const t2 = scheduler.tick({ reason: 'interval' });
    assert.equal(t2.dispatched.length, 1, 'Prompt-only edit must trigger auto-preview dispatch');
    assert.equal(t2.dispatched[0].settingsVersion, settingsVerBeforeEdit + 1);
    const r2 = await Promise.all(t2.promises);
    assert.equal(r2[0].outcome, 'applied');
    assert.equal(captured.length, 2);

    const payload2 = captured[1];
    assert.equal(payload2.layer_id, layer.id);
    assert.equal(payload2.edit_revision, revAfterPaint);
    assert.equal(payload2.global_prompt, '');
    assert.equal(payload2.negative_prompt, '');
    assert.equal(payload2.reference_image, undefined);
    assert.equal(payload2.materials.length, 3);

    const woodEntry = payload2.materials.find((m) => m.id === 'mat_wood');
    const metalEntry = payload2.materials.find((m) => m.id === 'mat_metal');
    const laceEntry = payload2.materials.find((m) => m.id === laceMatId);
    assert.ok(woodEntry && metalEntry && laceEntry);
    assert.equal(laceEntry.prompt, JP_FLORAL_LACE);
    assert.equal(laceEntry.color, '#FFD4D4');

    // Decode all three 512x512 masks and verify exact pixel match & strict disjointness
    const woodMask = decodePngBase64ToRgba(woodEntry.mask_png_base64);
    const metalMask = decodePngBase64ToRgba(metalEntry.mask_png_base64);
    const laceMask = decodePngBase64ToRgba(laceEntry.mask_png_base64);
    assert.deepEqual([woodMask.width, woodMask.height], [512, 512]);
    assert.deepEqual([metalMask.width, metalMask.height], [512, 512]);
    assert.deepEqual([laceMask.width, laceMask.height], [512, 512]);

    let laceWhitePx = 0;
    let overlapPx = 0;
    let mismatchPx = 0;
    for (let i = 0; i < 512 * 512; i += 1) {
      const wOn = woodMask.data[i * 4 + 3] === 255;
      const mOn = metalMask.data[i * 4 + 3] === 255;
      const lOn = laceMask.data[i * 4 + 3] === 255;
      if ((wOn ? 1 : 0) + (mOn ? 1 : 0) + (lOn ? 1 : 0) > 1) overlapPx += 1;
      if (lOn) laceWhitePx += 1;
      const expectedLace = layer.semanticMask.data[i] === laceMaskIndex;
      if (lOn !== expectedLace) mismatchPx += 1;
    }
    assert.ok(laceWhitePx > 5000, `Expected non-empty lace mask, got ${laceWhitePx}`);
    assert.equal(overlapPx, 0, 'Exported wood/metal/lace masks must be strictly disjoint');
    assert.equal(mismatchPx, 0, 'Exported lace PNG mask must match SemanticMaskBuffer bit-for-bit');

    // Now swap ONLY lace prompt to plain pink cloth control "無地のピンクの布"
    promptInput.value = JP_PLAIN_CLOTH;
    promptInput.dispatchEvent({ type: 'input', isComposing: false });
    const t3 = scheduler.tick({ reason: 'interval' });
    assert.equal(t3.dispatched.length, 1);
    const r3 = await Promise.all(t3.promises);
    assert.equal(r3[0].outcome, 'applied');
    assert.equal(captured.length, 3);

    const payload3 = captured[2];
    const laceEntry3 = payload3.materials.find((m) => m.id === laceMatId);
    assert.equal(laceEntry3.prompt, JP_PLAIN_CLOTH);
    assert.equal(laceEntry3.mask_png_base64, laceEntry.mask_png_base64, 'Mask stays byte-identical');
    assert.equal(
      payload3.materials.find((m) => m.id === 'mat_wood').prompt,
      woodEntry.prompt
    );
    assert.equal(
      payload3.materials.find((m) => m.id === 'mat_metal').prompt,
      metalEntry.prompt
    );
  } finally {
    scheduler.destroy();
    conn.destroy();
    panel.destroy();
    engine.destroy();
  }
});

test('3. Renaming ONLY material name via PalettePanel keeps id/maskIndex immutable and dispatches update', async () => {
  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  const { fetchImpl, captured } = makeFakeFetchCapturingPayloads();
  const conn = new ConnectionManager({ engine, fetchImpl, storage: null });
  const scheduler = new AutoPreviewScheduler({
    engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    await conn.connect();
    const { laceMatId, laceMaskIndex } = buildIssue73Scene(engine, panel, displayCanvas);

    // Baseline tick
    const t1 = scheduler.tick({ reason: 'interval' });
    await Promise.all(t1.promises);
    const baselineMaskB64 = captured[0].materials.find((m) => m.id === laceMatId).mask_png_base64;
    const svBefore = scheduler.settingsVersion;

    // The inline draft must not trigger an intermediate preview request.
    const list = panel.element.querySelector('#material-list');
    const row = list.querySelector('.is-active');
    assert.equal(row.dataset.materialId, laceMatId);
    row.querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
    const nameInput = row.querySelector('#input-material-name');
    assert.ok(nameInput, 'Double-click must open the name editor in the lace row');
    nameInput.value = JP_LACE_NAME;
    nameInput.dispatchEvent({ type: 'input', isComposing: false });
    assert.equal(scheduler.settingsVersion, svBefore);
    nameInput.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.equal(list.querySelector('.is-active').querySelector('.material-name').textContent, JP_LACE_NAME);

    const matAfter = engine.paletteStore.getMaterial(laceMatId);
    assert.equal(matAfter.id, laceMatId);
    assert.equal(matAfter.maskIndex, laceMaskIndex);
    assert.equal(matAfter.name, JP_LACE_NAME);
    assert.equal(scheduler.settingsVersion, svBefore + 1);

    const t2 = scheduler.tick({ reason: 'interval' });
    assert.equal(t2.dispatched.length, 1);
    await Promise.all(t2.promises);

    const sentLace = captured[1].materials.find((m) => m.id === laceMatId);
    assert.equal(sentLace.name, JP_LACE_NAME);
    assert.equal(sentLace.mask_png_base64, baselineMaskB64);
  } finally {
    scheduler.destroy();
    conn.destroy();
    panel.destroy();
    engine.destroy();
  }
});

test('4. PalettePanel Japanese IME composition (compositionstart/end + change) and focus-switch regression', () => {
  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  const { fetchImpl } = makeFakeFetchCapturingPayloads();
  const conn = new ConnectionManager({ engine, fetchImpl, storage: null });
  const scheduler = new AutoPreviewScheduler({
    engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    const { laceMatId } = buildIssue73Scene(engine, panel, displayCanvas);
    const promptInput = panel.element.querySelector('#input-material-prompt');
    const sv0 = scheduler.settingsVersion;

    // Simulate Mac Chrome Japanese IME composition: intermediate kana must NOT bump settingsVersion
    promptInput.focus();
    promptInput.dispatchEvent({ type: 'compositionstart' });
    promptInput.value = 'うつくしい';
    promptInput.dispatchEvent({ type: 'input', isComposing: true });
    assert.equal(engine.paletteStore.getMaterial(laceMatId).prompt, '');
    assert.equal(scheduler.settingsVersion, sv0);

    // Commit IME text via compositionend -> MUST immediately sync store & bump settingsVersion
    promptInput.value = JP_FLORAL_LACE;
    promptInput.dispatchEvent({ type: 'compositionend' });
    assert.equal(engine.paletteStore.getMaterial(laceMatId).prompt, JP_FLORAL_LACE);
    assert.equal(scheduler.settingsVersion, sv0 + 1);

    // Simulate change-only commit without trailing input
    promptInput.value = JP_PLAIN_CLOTH;
    promptInput.dispatchEvent({ type: 'change' });
    assert.equal(engine.paletteStore.getMaterial(laceMatId).prompt, JP_PLAIN_CLOTH);
    assert.equal(scheduler.settingsVersion, sv0 + 2);

    // Regression: switching/adding a material while promptInput keeps focus (macOS WebKit button click!)
    engine.selectMaterial('mat_wood');
    promptInput.focus();
    assert.equal(document.activeElement, promptInput);
    assert.equal(promptInput.value, engine.paletteStore.getMaterial('mat_wood').prompt);

    const addBtn = panel.element.querySelector('#btn-material-add');
    addBtn.click(); // In macOS Safari/WebKit, button click does NOT blur promptInput!
    const newest = engine.paletteStore.getActiveMaterial();
    assert.notEqual(newest.id, 'mat_wood');
    assert.equal(promptInput.value, '', 'promptInput must sync to newly added material even while focused');
    const row = panel.element.querySelector('#material-list').querySelector('.is-active');
    assert.equal(row.dataset.materialId, newest.id);
    assert.equal(row.querySelector('.material-name').textContent, newest.name);

    // Switching back to laceMatId while still focused must show lace prompt immediately
    engine.selectMaterial(laceMatId);
    assert.equal(promptInput.value, JP_PLAIN_CLOTH);
  } finally {
    scheduler.destroy();
    conn.destroy();
    panel.destroy();
    engine.destroy();
  }
});

test('5. Mid-flight prompt edit discards stale preview and immediately coalesces latest JP prompt', async () => {
  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  const { fetchImpl, captured, releaseNext } = makeFakeFetchCapturingPayloads({ delayMs: 'manual' });
  const conn = new ConnectionManager({ engine, fetchImpl, storage: null });
  const scheduler = new AutoPreviewScheduler({
    engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    await conn.connect();
    const { laceMatId } = buildIssue73Scene(engine, panel, displayCanvas);

    // Start preview #1 with blank lace prompt
    const t1 = scheduler.tick({ reason: 'interval' });
    assert.equal(t1.dispatched.length, 1);
    assert.equal(captured.length, 1);

    // While preview #1 is STILL in-flight, user edits lace prompt to floral Japanese description
    const promptInput = panel.element.querySelector('#input-material-prompt');
    promptInput.value = JP_FLORAL_LACE;
    promptInput.dispatchEvent({ type: 'input', isComposing: false });

    // Release preview #1 -> MUST be discarded as stale_settings and auto-dispatch follow-up #2!
    releaseNext();
    const [res1] = await Promise.all(t1.promises);
    assert.equal(res1.outcome, 'discarded_stale');
    assert.equal(res1.reason, 'stale_settings');

    // Coalesced follow-up #2 should already be dispatched with the updated Japanese prompt!
    assert.equal(captured.length, 2);
    assert.equal(captured[1].materials.find((m) => m.id === laceMatId).prompt, JP_FLORAL_LACE);

    releaseNext();
    await new Promise((r) => setTimeout(r, 20));
    const snap = scheduler.getMetricsSnapshot();
    assert.equal(snap.counters.discarded_stale, 1);
    assert.equal(snap.counters.applied, 1);
  } finally {
    scheduler.destroy();
    conn.destroy();
    panel.destroy();
    engine.destroy();
  }
});

test('6. Live HTTP correlation against real gpu_server (--backend stub) confirms request_id + applied_settings match', async () => {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const proc = spawn(
    'python3',
    ['-B', '-m', 'server.gpu_server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'stub', '--quiet'],
    { cwd: REPO_ROOT, stdio: ['ignore', 'pipe', 'pipe'] }
  );

  const { engine, panel, displayCanvas } = create512EngineWithPanel();
  const liveObserved = [];
  const wrappedFetch = async (url, init) => {
    const res = await fetch(url, init);
    if (String(url).endsWith('/generate')) {
      const reqBody = JSON.parse(init.body);
      const cloneText = await res.clone().text();
      liveObserved.push({ req: reqBody, status: res.status, res: JSON.parse(cloneText) });
    }
    return res;
  };

  const conn = new ConnectionManager({ engine, fetchImpl: wrappedFetch, storage: null });
  const scheduler = new AutoPreviewScheduler({
    engine,
    connectionManager: conn,
    autoStart: false,
  });

  try {
    await waitForHealth(baseUrl);
    const srv = conn.registerServer({ name: 'Live Stub', url: baseUrl, kindHint: 'gpu', select: true });
    await conn.selectServer(srv.id);
    const cRes = await conn.connect();
    assert.equal(cRes.ok, true);

    const { laceMatId } = buildIssue73Scene(engine, panel, displayCanvas);

    // Edit lace prompt to exact Issue #72/#73 Japanese text before dispatching
    const promptInput = panel.element.querySelector('#input-material-prompt');
    promptInput.value = JP_FLORAL_LACE;
    promptInput.dispatchEvent({ type: 'input', isComposing: false });

    const tick1 = scheduler.tick({ reason: 'interval' });
    assert.equal(tick1.dispatched.length, 1);
    const [out1] = await Promise.all(tick1.promises);
    assert.equal(out1.outcome, 'applied');
    assert.equal(liveObserved.length, 1);

    const { req, status, res } = liveObserved[0];
    assert.equal(status, 200);
    assert.equal(res.request_id, req.request_id, 'Response request_id matches browser request_id');
    assert.deepEqual(res.applied_settings.active_material_ids, ['mat_wood', 'mat_metal', laceMatId]);
    assert.equal(res.applied_settings.regional_conditioning_strategy, 'regional_multidiffusion');
    const laceApplied1 = res.applied_settings.material_prompts_applied[laceMatId].toLowerCase();
    assert.ok(
      laceApplied1.includes('lace') && laceApplied1.includes('floral'),
      `Expected server applied_settings to translate JP floral lace prompt to English, got: ${res.applied_settings.material_prompts_applied[laceMatId]}`
    );
    assert.equal(
      res.applied_settings.prompt_i18n?.materials?.[laceMatId]?.original,
      JP_FLORAL_LACE,
      'Expected prompt_i18n telemetry to record exact original JP floral lace prompt'
    );
    assert.equal(res.applied_settings.prompt_i18n?.materials?.[laceMatId]?.translated, true);

    // Edit ONLY lace prompt to plain cloth and verify live server receives and translates the new prompt
    promptInput.value = JP_PLAIN_CLOTH;
    promptInput.dispatchEvent({ type: 'input', isComposing: false });
    const tick2 = scheduler.tick({ reason: 'interval' });
    const [out2] = await Promise.all(tick2.promises);
    assert.equal(out2.outcome, 'applied');
    assert.equal(liveObserved.length, 2);

    const obs2 = liveObserved[1];
    assert.equal(obs2.res.request_id, obs2.req.request_id);
    assert.deepEqual(obs2.res.applied_settings.active_material_ids, ['mat_wood', 'mat_metal', laceMatId]);
    const laceApplied2 = obs2.res.applied_settings.material_prompts_applied[laceMatId].toLowerCase();
    assert.ok(
      laceApplied2.includes('unpatterned') && laceApplied2.includes('pink'),
      `Expected server applied_settings to translate JP plain cloth prompt to English, got: ${obs2.res.applied_settings.material_prompts_applied[laceMatId]}`
    );
    assert.equal(
      obs2.res.applied_settings.prompt_i18n?.materials?.[laceMatId]?.original,
      JP_PLAIN_CLOTH,
      'Expected prompt_i18n telemetry to record exact original JP plain cloth prompt'
    );
    assert.notEqual(
      obs2.res.image_png_base64,
      liveObserved[0].res.image_png_base64,
      'Swapping lace prompt must produce distinct output image from server'
    );
  } finally {
    scheduler.destroy();
    conn.destroy();
    panel.destroy();
    engine.destroy();
    proc.kill('SIGTERM');
    await new Promise((r) => proc.once('exit', r));
  }
});
