/**
 * Comprehensive headless Node.js (v24+) test suite for Issue #251 multi-target
 * final rendering & offline Original PNG export (`web/src/editor/finalRender.js`):
 *
 * - `ORIGINAL_QUALITY`, `EXPORT_QUALITIES`, `exportQualityOptions()`, and
 *   backward compatibility of `RENDER_SIZES`, `renderOptions()`, `renderVisibleLayers()`.
 * - Offline `Original` composite (bottom-to-top stacking order, opacity blending,
 *   hidden/0-opacity exclusion, committed + drawing inclusion, preview/selection/mask
 *   exclusion, 0 server calls when disconnected or null connectionManager).
 * - Offline `Original` individual layers (single & multi-layer, exact canvas dimensions
 *   & origin alignment, pixel-exact re-stacking parity, alpha & semi-transparency preservation,
 *   deduplication & stacking order, hidden layer explicit selection, 0 server calls).
 * - AI Finish `1024`/`1536`/`2048`/`4096` tiled composite & individual targets:
 *   only selected layer(s) trigger server requests, unselected layers make 0 requests
 *   and never contaminate individual outputs, 4096 px tiling tiles ONLY target layers.
 * - Strict no-silent-downgrade & disconnected/unsupported rejection (0 server calls).
 * - Cancellation (`AbortError`) before/between layers & tiles, mid-render re-edit,
 *   document reset / project switch, connection epoch switch, and zero-mutation
 *   invariants on `drawingCanvas`, `committedCanvas`, `semanticMask`, `editRevision`,
 *   and Undo/Redo history.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';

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
  ihdrData[8] = 8;
  ihdrData[9] = 6;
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

  const ihdr = makePngChunk('IHDR', ihdrData);
  const idat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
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

function decodePngToRgba(bytes) {
  for (let i = 0; i < 8; i += 1) {
    if (bytes[i] !== PNG_SIG[i]) throw new Error('Invalid PNG signature');
  }
  let offset = 8;
  let width = 0;
  let height = 0;
  const idatChunks = [];
  while (offset < bytes.length) {
    const len = readU32BE(bytes, offset);
    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7]
    );
    const payload = bytes.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = readU32BE(payload, 0);
      height = readU32BE(payload, 4);
    } else if (type === 'IDAT') {
      idatChunks.push(payload);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const total = idatChunks.reduce((acc, c) => acc + c.length, 0);
  const joined = new Uint8Array(total);
  let p = 0;
  for (const c of idatChunks) {
    joined.set(c, p);
    p += c.length;
  }
  const inflated = zlib.inflateSync(joined);
  const stride = width * 4;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * (stride + 1) + 1;
    rgba.set(inflated.subarray(srcOff, srcOff + stride), y * stride);
  }
  return { width, height, pixels: rgba };
}

// =============================================================================
// 2. Faithful Software 2D Canvas (supporting source-over, destination-in,
//    premultiplied lighter accumulation, and linear alpha gradients for tiles)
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

class SoftLinearGradient {
  constructor(x0, y0, x1, y1) {
    this.x0 = x0;
    this.y0 = y0;
    this.x1 = x1;
    this.y1 = y1;
    this.stops = [];
  }

  addColorStop(offset, color) {
    this.stops.push({ offset: Math.max(0, Math.min(1, Number(offset))), rgba: parseColor(color) });
    this.stops.sort((a, b) => a.offset - b.offset);
  }

  sample(px, py) {
    const dx = this.x1 - this.x0;
    const dy = this.y1 - this.y0;
    const len2 = dx * dx + dy * dy;
    const t = len2 > 0 ? Math.max(0, Math.min(1, ((px - this.x0) * dx + (py - this.y0) * dy) / len2)) : 0;
    if (this.stops.length === 0) return [0, 0, 0, 0];
    if (t <= this.stops[0].offset) return this.stops[0].rgba;
    const last = this.stops[this.stops.length - 1];
    if (t >= last.offset) return last.rgba;
    for (let i = 0; i < this.stops.length - 1; i += 1) {
      const a = this.stops[i];
      const b = this.stops[i + 1];
      if (t >= a.offset && t <= b.offset) {
        const span = b.offset - a.offset;
        const f = span > 0 ? (t - a.offset) / span : 0;
        return [
          Math.round(a.rgba[0] + (b.rgba[0] - a.rgba[0]) * f),
          Math.round(a.rgba[1] + (b.rgba[1] - a.rgba[1]) * f),
          Math.round(a.rgba[2] + (b.rgba[2] - a.rgba[2]) * f),
          Math.round(a.rgba[3] + (b.rgba[3] - a.rgba[3]) * f),
        ];
      }
    }
    return last.rgba;
  }
}

function blendPixel(buf, idx, sr, sg, sb, sa, op) {
  if (op === 'destination-in') {
    const outA = Math.round((buf[idx + 3] * sa) / 255);
    if (outA <= 0) {
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
    } else {
      buf[idx + 3] = outA;
    }
    return;
  }

  if (op === 'lighter') {
    if (sa <= 0) return;
    const saF = sa / 255;
    const daF = buf[idx + 3] / 255;
    const outAF = Math.min(1, saF + daF);
    if (outAF <= 0) {
      buf[idx] = buf[idx + 1] = buf[idx + 2] = buf[idx + 3] = 0;
      return;
    }
    const pr = Math.min(255, sr * saF + buf[idx] * daF);
    const pg = Math.min(255, sg * saF + buf[idx + 1] * daF);
    const pb = Math.min(255, sb * saF + buf[idx + 2] * daF);
    buf[idx] = Math.min(255, Math.round(pr / outAF));
    buf[idx + 1] = Math.min(255, Math.round(pg / outAF));
    buf[idx + 2] = Math.min(255, Math.round(pb / outAF));
    buf[idx + 3] = Math.min(255, Math.round(outAF * 255));
    return;
  }

  // source-over (exact straight alpha)
  if (sa <= 0) return;
  const da = buf[idx + 3];
  if (sa >= 255 || da === 0) {
    buf[idx] = sr;
    buf[idx + 1] = sg;
    buf[idx + 2] = sb;
    buf[idx + 3] = sa;
    return;
  }
  const saF = sa / 255;
  const daF = da / 255;
  const outAF = saF + daF * (1 - saF);
  const inv = 1 / outAF;
  const dw = daF * (1 - saF);
  buf[idx] = Math.round((sr * saF + buf[idx] * dw) * inv);
  buf[idx + 1] = Math.round((sg * saF + buf[idx + 1] * dw) * inv);
  buf[idx + 2] = Math.round((sb * saF + buf[idx + 2] * dw) * inv);
  buf[idx + 3] = Math.round(outAF * 255);
}

class Soft2DContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this.imageSmoothingQuality = 'high';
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
    const st = this._stack.pop();
    if (!st) return;
    Object.assign(this, st);
  }

  setTransform() {}
  resetTransform() {}
  scale() {}
  translate() {}
  setLineDash() {}
  beginPath() {}
  closePath() {}
  moveTo() {}
  lineTo() {}
  rect() {}
  arc() {}
  clip() {}
  stroke() {}
  strokeRect() {}
  fill() {}

  createLinearGradient(x0, y0, x1, y1) {
    return new SoftLinearGradient(x0, y0, x1, y1);
  }

  clearRect(x, y, w, h) {
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        const p = row + px * 4;
        buf[p] = buf[p + 1] = buf[p + 2] = buf[p + 3] = 0;
      }
    }
  }

  fillRect(x, y, w, h) {
    const buf = this.canvas._pixels;
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const x0 = Math.max(0, Math.floor(x));
    const y0 = Math.max(0, Math.floor(y));
    const x1 = Math.min(cw, Math.ceil(x + w));
    const y1 = Math.min(ch, Math.ceil(y + h));
    if (this.fillStyle instanceof SoftLinearGradient) {
      for (let py = y0; py < y1; py += 1) {
        const row = py * cw * 4;
        for (let px = x0; px < x1; px += 1) {
          const [r, g, b, a] = this.fillStyle.sample(px + 0.5, py + 0.5);
          const effA = Math.round(a * this.globalAlpha);
          blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
        }
      }
      return;
    }
    if (typeof this.fillStyle !== 'string') return;
    const [r, g, b, a] = parseColor(this.fillStyle);
    const effA = Math.round(a * this.globalAlpha);
    for (let py = y0; py < y1; py += 1) {
      const row = py * cw * 4;
      for (let px = x0; px < x1; px += 1) {
        blendPixel(buf, row + px * 4, r, g, b, effA, this.globalCompositeOperation);
      }
    }
  }

  drawImage(source, ...args) {
    if (!source || !source._pixels) return;
    const swFull = source.width;
    const shFull = source.height;
    let dx = 0;
    let dy = 0;
    let dw = swFull;
    let dh = shFull;
    if (args.length === 2) [dx, dy] = args;
    else if (args.length === 4) [dx, dy, dw, dh] = args;
    if (dw <= 0 || dh <= 0) return;

    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = source._pixels;
    const dst = this.canvas._pixels;
    const op = this.globalCompositeOperation;
    const gA = this.globalAlpha;

    const isIdentity =
      dw === swFull &&
      dh === shFull &&
      Number.isInteger(dx) &&
      Number.isInteger(dy);

    if (isIdentity) {
      const xStart = Math.max(0, dx);
      const yStart = Math.max(0, dy);
      const xEnd = Math.min(cw, dx + swFull);
      const yEnd = Math.min(ch, dy + shFull);
      for (let py = yStart; py < yEnd; py += 1) {
        const srcRow = (py - dy) * swFull * 4;
        const dstRow = py * cw * 4;
        for (let px = xStart; px < xEnd; px += 1) {
          const sIdx = srcRow + (px - dx) * 4;
          const sa = gA === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gA);
          if (sa === 0) continue;
          blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
        }
      }
      return;
    }

    const xStart = Math.max(0, Math.floor(dx));
    const yStart = Math.max(0, Math.floor(dy));
    const xEnd = Math.min(cw, Math.ceil(dx + dw));
    const yEnd = Math.min(ch, Math.ceil(dy + dh));
    for (let py = yStart; py < yEnd; py += 1) {
      const v = (py + 0.5 - dy) / dh;
      if (v < 0 || v >= 1) continue;
      const srcY = Math.min(shFull - 1, Math.floor(v * shFull));
      const srcRow = srcY * swFull * 4;
      const dstRow = py * cw * 4;
      for (let px = xStart; px < xEnd; px += 1) {
        const u = (px + 0.5 - dx) / dw;
        if (u < 0 || u >= 1) continue;
        const srcX = Math.min(swFull - 1, Math.floor(u * swFull));
        const sIdx = srcRow + srcX * 4;
        const sa = gA === 1 ? src[sIdx + 3] : Math.round(src[sIdx + 3] * gA);
        if (sa === 0) continue;
        blendPixel(dst, dstRow + px * 4, src[sIdx], src[sIdx + 1], src[sIdx + 2], sa, op);
      }
    }
  }

  createImageData(w, h) {
    return new SoftImageData(w, h);
  }

  getImageData(x, y, w, h) {
    const out = new SoftImageData(w, h);
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const src = this.canvas._pixels;
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= ch) continue;
      const srcRow = sy * cw * 4;
      const dstRow = row * w * 4;
      for (let col = 0; col < w; col += 1) {
        const sx = x + col;
        if (sx < 0 || sx >= cw) continue;
        const si = srcRow + sx * 4;
        const di = dstRow + col * 4;
        out.data[di] = src[si];
        out.data[di + 1] = src[si + 1];
        out.data[di + 2] = src[si + 2];
        out.data[di + 3] = src[si + 3];
      }
    }
    return out;
  }

  putImageData(imgData, dx = 0, dy = 0) {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    const dst = this.canvas._pixels;
    for (let row = 0; row < imgData.height; row += 1) {
      const ty = dy + row;
      if (ty < 0 || ty >= ch) continue;
      const srcRow = row * imgData.width * 4;
      const dstRow = ty * cw * 4;
      for (let col = 0; col < imgData.width; col += 1) {
        const tx = dx + col;
        if (tx < 0 || tx >= cw) continue;
        const si = srcRow + col * 4;
        const di = dstRow + tx * 4;
        dst[di] = imgData.data[si];
        dst[di + 1] = imgData.data[si + 1];
        dst[di + 2] = imgData.data[si + 2];
        dst[di + 3] = imgData.data[si + 3];
      }
    }
  }
}

class SoftCanvas {
  constructor(width = 64, height = 64) {
    this._width = width;
    this._height = height;
    this._pixels = new Uint8ClampedArray(width * height * 4);
    this._ctx = new Soft2DContext(this);
  }

  get width() {
    return this._width;
  }

  set width(val) {
    const w = Math.max(0, Math.trunc(Number(val) || 0));
    this._width = w;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    this._ctx = new Soft2DContext(this);
  }

  get height() {
    return this._height;
  }

  set height(val) {
    const h = Math.max(0, Math.trunc(Number(val) || 0));
    this._height = h;
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
    this._ctx = new Soft2DContext(this);
  }

  getContext(type) {
    return type === '2d' ? this._ctx : null;
  }

  toDataURL() {
    const bytes = encodeRgbaPng(this._pixels, this._width, this._height);
    return `data:image/png;base64,${Buffer.from(bytes).toString('base64')}`;
  }

  toBlob(cb, mime = 'image/png') {
    const bytes = encodeRgbaPng(this._pixels, this._width, this._height);
    cb(new Blob([bytes], { type: mime }));
  }
}

class SoftImage {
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
        const prefix = 'data:image/png;base64,';
        const b64 = val.startsWith(prefix) ? val.slice(prefix.length) : val;
        const decoded = decodePngToRgba(new Uint8Array(Buffer.from(b64, 'base64')));
        this.width = this.naturalWidth = decoded.width;
        this.height = this.naturalHeight = decoded.height;
        this._pixels = decoded.pixels;
        if (this.onload) this.onload();
      } catch (err) {
        if (this.onerror) this.onerror(err);
      }
    });
  }
}

function createSoftCanvas(width, height) {
  return new SoftCanvas(width, height);
}

const origImage = globalThis.Image;
const origImageData = globalThis.ImageData;
globalThis.Image = SoftImage;
globalThis.ImageData = SoftImageData;

test.after(() => {
  if (origImage === undefined) delete globalThis.Image;
  else globalThis.Image = origImage;
  if (origImageData === undefined) delete globalThis.ImageData;
  else globalThis.ImageData = origImageData;
});

// Import production modules under test AFTER SoftImage/SoftImageData are installed
const {
  RENDER_SIZES,
  ORIGINAL_QUALITY,
  EXPORT_QUALITIES,
  EXPORT_TARGET_MODES,
  renderOptions,
  exportQualityOptions,
  renderExportTargets,
  renderVisibleLayers,
} = await import('../../web/src/editor/finalRender.js');
const { LayerStore } = await import('../../web/src/canvas/layerStore.js');
const { PaletteStore } = await import('../../web/src/canvas/paletteStore.js');
const { HistoryManager } = await import('../../web/src/canvas/history.js');
const { ASPECT_RATIOS, fitLongEdge } = await import('../../web/src/canvas/renderDimensions.js');

// =============================================================================
// 3. Test Helpers & Deterministic AI ConnectionManager Double
// =============================================================================

function createDocument(width = 64, height = 64) {
  const layerStore = new LayerStore({ width, height, createCanvas: createSoftCanvas });
  // Start each export fixture from a single base layer so tests build exact custom stacks.
  while (layerStore.layers.length > 1) {
    layerStore.deleteLayer(layerStore.layers[layerStore.layers.length - 1].id);
  }
  layerStore._layerSeq = 1;
  const paletteStore = new PaletteStore();
  layerStore.setPaletteStore(paletteStore);
  return { layerStore, paletteStore };
}

function paintDrawingRect(layerStore, layerId, x, y, w, h, color, { maskIndex = null, bump = true } = {}) {
  const layer = layerStore.getLayer(layerId);
  layer.drawingCtx.fillStyle = color;
  layer.drawingCtx.fillRect(x, y, w, h);
  if (maskIndex !== null && maskIndex > 0) {
    for (let py = y; py < y + h; py += 1) {
      for (let px = x; px < x + w; px += 1) {
        layer.semanticMask.data[py * layerStore.width + px] = maskIndex;
      }
    }
  }
  return bump ? layerStore.incrementEditRevision(layerId) : layer.editRevision;
}

function paintCommittedRect(layerStore, layerId, x, y, w, h, color, { bump = true } = {}) {
  const layer = layerStore.getLayer(layerId);
  layer.committedCtx.fillStyle = color;
  layer.committedCtx.fillRect(x, y, w, h);
  return bump ? layerStore.incrementEditRevision(layerId) : layer.editRevision;
}

function getPixel(canvas, x, y) {
  const i = (y * canvas.width + x) * 4;
  return [
    canvas._pixels[i],
    canvas._pixels[i + 1],
    canvas._pixels[i + 2],
    canvas._pixels[i + 3],
  ];
}

function snapshotStoreState(layerStore) {
  return {
    documentEpoch: layerStore.documentEpoch,
    width: layerStore.width,
    height: layerStore.height,
    layers: layerStore.getLayers().map(layer => ({
      id: layer.id,
      name: layer.name,
      visible: layer.visible,
      opacity: layer.opacity,
      editRevision: layer.editRevision,
      drawing: Array.from(layer.drawingCanvas._pixels),
      committed: Array.from(layer.committedCanvas._pixels),
      semanticMask: Array.from(layer.semanticMask.data),
      hasPreview: layerStore.hasFreshPreview(layer.id),
      previewPixels: layer.previewCanvas ? Array.from(layer.previewCanvas._pixels) : null,
    })),
  };
}

/**
 * Deterministic mock ConnectionManager for AI finish requests.
 * Decodes each submitted PNG and either echoes exact pixels or applies a
 * per-layer tint/marker so tests can prove zero cross-layer contamination,
 * exact tile assembly, exact dimensions, cancellation, and mid-flight hooks.
 */
function createMockConnectionManager({
  capabilities = {
    resolution: { min_width: 64, max_width: 2048, min_height: 64, max_height: 2048 },
    modes: { finish: { supported: true } },
    reference_image: { supported: true },
  },
  generatable = true,
  transformPixel = null,
  onSubmit = null,
  overrideResponseSize = null,
} = {}) {
  let epoch = 1;
  let isGen = generatable;
  const requests = [];
  const cancelledRequestIds = [];
  const pendingResolvers = new Map();

  return {
    capabilities,
    lastPreview: {
      previewCanvas: (() => {
        const c = createSoftCanvas(64, 64);
        c.getContext('2d').fillStyle = '#00FFFF';
        c.getContext('2d').fillRect(0, 0, 64, 64);
        return c;
      })(),
    },
    requests,
    cancelledRequestIds,
    setGeneratable(next) {
      isGen = Boolean(next);
    },
    bumpEpoch() {
      epoch += 1;
    },
    isGeneratable() {
      return isGen;
    },
    getConnectionEpoch() {
      return epoch;
    },
    resolveGenerationSettings() {
      return { steps: 16, strength: 0.7 };
    },
    async stopGeneration(requestId) {
      cancelledRequestIds.push(requestId);
      const cancelPending = pendingResolvers.get(requestId);
      if (cancelPending) {
        pendingResolvers.delete(requestId);
        cancelPending({ status: 'cancelled', requestId, epoch });
      }
      return { count: 1 };
    },
    async submitGeneration(payload, meta = {}) {
      const decoded = decodePngToRgba(new Uint8Array(Buffer.from(payload.image_png_base64, 'base64')));
      const record = {
        requestId: payload.request_id,
        layerId: payload.layer_id,
        editRevision: payload.edit_revision,
        mode: payload.mode,
        trigger: meta.trigger,
        width: decoded.width,
        height: decoded.height,
        materialsCount: Array.isArray(payload.materials) ? payload.materials.length : 0,
      };
      requests.push(record);

      const buildCompleted = () => {
        const outW = overrideResponseSize ? overrideResponseSize.width : decoded.width;
        const outH = overrideResponseSize ? overrideResponseSize.height : decoded.height;
        const outPixels = new Uint8ClampedArray(outW * outH * 4);
        if (outW === decoded.width && outH === decoded.height) {
          outPixels.set(decoded.pixels);
          if (typeof transformPixel === 'function') {
            for (let i = 0; i < outPixels.length; i += 4) {
              if (outPixels[i + 3] === 0) continue;
              const [r, g, b, a] = transformPixel(
                [outPixels[i], outPixels[i + 1], outPixels[i + 2], outPixels[i + 3]],
                record
              );
              outPixels[i] = r;
              outPixels[i + 1] = g;
              outPixels[i + 2] = b;
              outPixels[i + 3] = a;
            }
          }
        }
        const pngBase64 = Buffer.from(encodeRgbaPng(outPixels, outW, outH)).toString('base64');
        return {
          status: 'completed',
          requestId: payload.request_id,
          epoch,
          data: {
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: payload.mode,
            width: outW,
            height: outH,
            image_png_base64: pngBase64,
          },
        };
      };

      if (typeof onSubmit === 'function') {
        const custom = await onSubmit(record, {
          buildCompleted,
          registerPending: () => new Promise(resolve => {
            pendingResolvers.set(payload.request_id, resolve);
          }),
        });
        pendingResolvers.delete(payload.request_id);
        if (custom !== undefined) return custom;
      }

      if (cancelledRequestIds.includes(payload.request_id)) {
        return { status: 'cancelled', requestId: payload.request_id, epoch };
      }
      return buildCompleted();
    },
  };
}

// =============================================================================
// 4. Quality Options & Backward Compatibility Tests
// =============================================================================

test('exportQualityOptions always keeps Original offline & supported while gating AI presets by connection and server caps', () => {
  assert.equal(ORIGINAL_QUALITY, 'original');
  assert.deepEqual(RENDER_SIZES, [1024, 1536, 2048, 4096]);
  assert.deepEqual(EXPORT_QUALITIES, ['original', 1024, 1536, 2048, 4096]);
  assert.equal(Object.isFrozen(EXPORT_QUALITIES), true);

  // Disconnected: Original stays supported & offline, AI presets show exact dimensions but supported=false
  const portrait = fitLongEdge(2, 3); // 683 x 1024
  const offlineOpts = exportQualityOptions(portrait, null, { isGeneratable: false });
  assert.deepEqual(offlineOpts.map(o => o.quality), ['original', 1024, 1536, 2048, 4096]);
  assert.deepEqual(offlineOpts[0], {
    quality: 'original',
    edge: null,
    width: portrait.width,
    height: portrait.height,
    supported: true,
    offline: true,
    tiles: null,
  });
  for (const aiOpt of offlineOpts.slice(1)) {
    assert.equal(aiOpt.offline, false);
    assert.equal(aiOpt.supported, false);
    assert.equal(Math.max(aiOpt.width, aiOpt.height), aiOpt.edge);
  }

  // Connected with tight server limits: Original still supported, only fitting AI sizes supported
  const tightCaps = { resolution: { max_width: 1536, max_height: 1024 } };
  const landscape = fitLongEdge(3, 2); // 1024 x 683
  const cappedOpts = exportQualityOptions(landscape, tightCaps, { isGeneratable: true });
  assert.deepEqual(cappedOpts.map(o => o.supported), [true, true, true, false, false]);
  assert.equal(cappedOpts[0].offline, true);

  // Finish mode explicitly unsupported by server: Original STILL supported, all AI presets unsupported
  const noFinishCaps = { modes: { finish: { supported: false } } };
  const noFinishOpts = exportQualityOptions({ width: 512, height: 512 }, noFinishCaps, { isGeneratable: true });
  assert.deepEqual(noFinishOpts.map(o => o.supported), [true, false, false, false, false]);

  // Aspect ratios preserved accurately across all preset ratios
  for (const { w, h } of ASPECT_RATIOS) {
    const editing = fitLongEdge(w, h);
    const opts = exportQualityOptions(editing, null, { isGeneratable: true });
    assert.equal(opts[0].width, editing.width);
    assert.equal(opts[0].height, editing.height);
    for (const opt of opts.slice(1)) {
      assert.equal(Math.max(opt.width, opt.height), opt.edge);
      assert.ok(Math.abs(opt.width - (w * opt.edge) / Math.max(w, h)) <= 0.5);
      assert.ok(Math.abs(opt.height - (h * opt.edge) / Math.max(w, h)) <= 0.5);
    }
  }

  // Backward compatibility: renderOptions returns exact original property keys
  const native4k = { resolution: { max_width: 4096, max_height: 4096 } };
  assert.deepEqual(renderOptions(fitLongEdge(1, 1), native4k).at(-1), {
    width: 4096,
    height: 4096,
    edge: 4096,
    tiles: null,
    supported: true,
  });
});

// =============================================================================
// 5. Offline Original Composite Export Tests
// =============================================================================

test('Original offline composite blends visible layers bottom-to-top with opacity, excludes preview/hidden/masks, and makes 0 server calls', async () => {
  const { layerStore } = createDocument(64, 64);

  // Bottom layer (layer_01): committed red (4..24) + drawing green (16..36) + fresh cyan preview + semanticMask
  const bottom = layerStore.getActiveLayer();
  bottom.opacity = 1.0;
  paintCommittedRect(layerStore, bottom.id, 4, 4, 20, 20, '#FF0000');
  paintDrawingRect(layerStore, bottom.id, 16, 4, 20, 20, '#00FF00', { maskIndex: 1 });

  // Attach an unconfirmed fresh display-only preview (bright cyan) covering entire canvas!
  const previewCanvas = createSoftCanvas(64, 64);
  previewCanvas.getContext('2d').fillStyle = '#00FFFF';
  previewCanvas.getContext('2d').fillRect(0, 0, 64, 64);
  const previewRes = layerStore.applyPreview(bottom.id, bottom.editRevision, previewCanvas);
  assert.equal(previewRes.accepted, true);
  assert.equal(layerStore.hasFreshPreview(bottom.id), true);

  // Middle layer (layer_02): visible, opacity 0.5, blue rect overlapping bottom red + semi-transparent pixel
  const middle = layerStore.addLayer({ name: 'Glass Tint' }).layer;
  middle.opacity = 0.5;
  paintDrawingRect(layerStore, middle.id, 8, 8, 12, 12, '#0000FF', { maskIndex: 2 });
  paintDrawingRect(layerStore, middle.id, 40, 40, 10, 10, 'rgba(200, 100, 50, 0.5)');

  // Hidden layer (layer_03): visible=false, magenta — MUST NOT appear in composite!
  const hidden = layerStore.addLayer({ name: 'Hidden Guide' }).layer;
  layerStore.setLayerVisible(hidden.id, false);
  paintDrawingRect(layerStore, hidden.id, 0, 0, 64, 64, '#FF00FF');

  // Zero-opacity layer (layer_04): visible=true, opacity=0 — MUST NOT appear!
  const zeroOp = layerStore.addLayer({ name: 'Zero Opacity' }).layer;
  zeroOp.opacity = 0;
  paintDrawingRect(layerStore, zeroOp.id, 0, 0, 64, 64, '#FFFF00');

  // Throwing proxy proves Original export NEVER touches connectionManager!
  const forbiddenManager = new Proxy({}, {
    get(_target, prop) {
      throw new Error(`Original export must not access connectionManager.${String(prop)}`);
    },
  });

  const before = snapshotStoreState(layerStore);
  const progress = [];
  const result = await renderExportTargets(
    { layerStore, connectionManager: forbiddenManager },
    {
      quality: ORIGINAL_QUALITY,
      targetMode: EXPORT_TARGET_MODES.COMPOSITE,
      onProgress: (...args) => progress.push(args),
    }
  );

  assert.equal(result.quality, 'original');
  assert.equal(result.targetMode, 'composite');
  assert.equal(result.offline, true);
  assert.equal(result.width, 64);
  assert.equal(result.height, 64);
  assert.ok(result.compositeCanvas);
  assert.deepEqual(result.layers, []);
  assert.equal(progress.length, 3); // 3 visible layers (bottom, middle, zeroOp)

  // Background stays completely transparent (preview cyan & hidden magenta excluded!)
  assert.deepEqual(getPixel(result.compositeCanvas, 0, 0), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(result.compositeCanvas, 60, 60), [0, 0, 0, 0]);

  // Committed red only region (5, 5)
  assert.deepEqual(getPixel(result.compositeCanvas, 5, 5), [255, 0, 0, 255]);

  // Drawing green over committed red inside layer_01 (18, 5)
  assert.deepEqual(getPixel(result.compositeCanvas, 18, 5), [0, 255, 0, 255]);

  // Layer stacking & opacity: middle blue (opacity 0.5 -> alpha 128) blended over bottom red (255, 0, 0, 255)
  const overlap = getPixel(result.compositeCanvas, 10, 10);
  assert.equal(overlap[3], 255);
  assert.ok(overlap[0] >= 126 && overlap[0] <= 129, `Expected ~127 red channel, got ${overlap[0]}`);
  assert.equal(overlap[1], 0);
  assert.ok(overlap[2] >= 127 && overlap[2] <= 130, `Expected ~128 blue channel, got ${overlap[2]}`);

  // Semi-transparent stroke on 0.5-opacity middle layer over transparent background: 128 * 0.5 = 64 alpha
  const semi = getPixel(result.compositeCanvas, 42, 42);
  assert.deepEqual(semi.slice(0, 3), [200, 100, 50]);
  assert.ok(semi[3] >= 63 && semi[3] <= 65, `Expected ~64 combined alpha, got ${semi[3]}`);

  // Works with connectionManager omitted/null too
  const nullMgrResult = await renderExportTargets(
    { layerStore, connectionManager: null },
    { quality: 'original', targetMode: 'composite' }
  );
  assert.deepEqual(nullMgrResult.compositeCanvas._pixels, result.compositeCanvas._pixels);

  // Zero mutation to layerStore pixels, previews, semantic masks, or revisions
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

// =============================================================================
// 6. Offline Original Individual Layer Export Tests
// =============================================================================

test('Original offline individual export isolates selected layers with aligned origin, preserved semi-transparency, and 0 server calls', async () => {
  const { layerStore } = createDocument(96, 64);

  const bottle = layerStore.getActiveLayer();
  layerStore.renameLayer(bottle.id, 'Potion Bottle');
  bottle.opacity = 0.8;
  paintCommittedRect(layerStore, bottle.id, 10, 12, 20, 30, '#33AAFF');
  paintDrawingRect(layerStore, bottle.id, 14, 16, 12, 12, 'rgba(255, 255, 255, 0.5)', { maskIndex: 1 });

  // Preview on bottle MUST NOT leak into individual export
  const bottlePreview = createSoftCanvas(96, 64);
  bottlePreview.getContext('2d').fillStyle = '#FF0000';
  bottlePreview.getContext('2d').fillRect(0, 0, 96, 64);
  assert.equal(layerStore.applyPreview(bottle.id, bottle.editRevision, bottlePreview).accepted, true);

  const shelf = layerStore.addLayer({ name: 'Wooden Shelf' }).layer;
  paintDrawingRect(layerStore, shelf.id, 0, 44, 96, 16, '#8B5A2B', { maskIndex: 2 });

  const hiddenCork = layerStore.addLayer({ name: 'Hidden Cork' }).layer;
  layerStore.setLayerVisible(hiddenCork.id, false);
  paintDrawingRect(layerStore, hiddenCork.id, 15, 6, 10, 6, 'rgba(180, 120, 60, 0.75)');

  const before = snapshotStoreState(layerStore);

  // 1. Single-layer export (bottle only): shelf & cork must NEVER contaminate!
  const single = await renderExportTargets(
    { layerStore, connectionManager: null },
    { quality: 'original', targetMode: 'individual', layerIds: [bottle.id] }
  );
  assert.equal(single.quality, 'original');
  assert.equal(single.targetMode, 'individual');
  assert.equal(single.offline, true);
  assert.equal(single.compositeCanvas, null);
  assert.equal(single.width, 96);
  assert.equal(single.height, 64);
  assert.equal(single.layers.length, 1);
  assert.equal(single.layers[0].layerId, bottle.id);
  assert.equal(single.layers[0].layerName, 'Potion Bottle');
  assert.equal(single.layers[0].width, 96);
  assert.equal(single.layers[0].height, 64);
  assert.equal(single.layers[0].opacity, 0.8);

  // Exact bottle origin (10,12), shelf area (10,50) transparent, preview red excluded
  assert.deepEqual(getPixel(single.layers[0].canvas, 0, 0), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(single.layers[0].canvas, 11, 13), [51, 170, 255, 255]);
  assert.deepEqual(getPixel(single.layers[0].canvas, 10, 50), [0, 0, 0, 0]);

  // 2. Multi-layer export passed out of order with duplicates, including explicitly selected hidden layer
  const multi = await renderExportTargets(
    { layerStore, connectionManager: null },
    {
      quality: 'original',
      targetMode: 'individual',
      layerIds: [hiddenCork.id, bottle.id, hiddenCork.id, 'nonexistent_layer'],
    }
  );
  assert.equal(multi.layers.length, 2);
  // Preserves bottom-to-top stacking order (bottle bottom, hiddenCork top)
  assert.deepEqual(multi.layers.map(l => l.layerId), [bottle.id, hiddenCork.id]);
  for (const item of multi.layers) {
    assert.equal(item.width, 96);
    assert.equal(item.height, 64);
    assert.equal(item.canvas.width, 96);
    assert.equal(item.canvas.height, 64);
    // Unselected shelf area is strictly transparent in every individual layer
    assert.deepEqual(getPixel(item.canvas, 50, 50), [0, 0, 0, 0]);
  }
  // Semi-transparent cork alpha (0.75 -> 191) preserved intact at exact origin (15, 6)
  assert.deepEqual(getPixel(multi.layers[1].canvas, 16, 8), [180, 120, 60, 191]);
  assert.deepEqual(getPixel(multi.layers[1].canvas, 11, 13), [0, 0, 0, 0]); // zero bottle bleed!

  // 3. Pixel-exact re-stacking parity: re-stacking individual visible layers with their opacity matches composite!
  const allVisible = await renderExportTargets(
    { layerStore, connectionManager: null },
    { quality: 'original', targetMode: 'individual', layerIds: [bottle.id, shelf.id] }
  );
  const comp = await renderExportTargets(
    { layerStore, connectionManager: null },
    { quality: 'original', targetMode: 'composite' }
  );
  const restacked = createSoftCanvas(96, 64);
  const rctx = restacked.getContext('2d');
  for (const item of allVisible.layers) {
    rctx.globalAlpha = item.opacity;
    rctx.drawImage(item.canvas, 0, 0);
  }
  assert.deepEqual(restacked._pixels, comp.compositeCanvas._pixels);

  // Zero mutation to layerStore
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

// =============================================================================
// 7. AI Finish Export: 1024 / 2048 Targeted Composite & Individual Isolation
// =============================================================================

test('AI 1024/2048 individual export sends ONLY selected layers to server with zero cross-layer contamination', async () => {
  const { layerStore } = createDocument(128, 64);

  const l1 = layerStore.getActiveLayer();
  layerStore.renameLayer(l1.id, 'Bottle');
  l1.opacity = 0.75;
  paintDrawingRect(layerStore, l1.id, 8, 8, 24, 24, '#FF4422', { maskIndex: 1 });

  const l2 = layerStore.addLayer({ name: 'Unselected Shelf' }).layer;
  paintDrawingRect(layerStore, l2.id, 48, 8, 24, 24, '#22AA44', { maskIndex: 2 });

  const l3 = layerStore.addLayer({ name: 'Hidden Label' }).layer;
  layerStore.setLayerVisible(l3.id, false);
  paintDrawingRect(layerStore, l3.id, 88, 8, 24, 24, 'rgba(34, 102, 255, 0.5)');

  const l4 = layerStore.addLayer({ name: 'Unselected Background' }).layer;
  paintDrawingRect(layerStore, l4.id, 0, 40, 128, 24, '#EEEEEE');

  // Distinctive deterministic per-layer transform so any leak would immediately fail pixel checks
  const manager = createMockConnectionManager({
    transformPixel: ([r, g, b, a], req) => {
      if (req.layerId === l1.id) return [250, 20, 10, a];
      if (req.layerId === l3.id) return [10, 40, 240, a];
      return [r, g, b, a];
    },
  });

  const before = snapshotStoreState(layerStore);
  const progress = [];

  // Export ONLY l1 and l3 at 1024px (1024 x 512)
  const res = await renderExportTargets(
    { layerStore, connectionManager: manager },
    {
      quality: 1024,
      targetMode: 'individual',
      layerIds: [l3.id, l1.id],
      onProgress: (...args) => progress.push(args),
    }
  );

  // Server requests: STRICTLY l1 then l3 (bottom-to-top); l2 and l4 NEVER sent!
  assert.deepEqual(manager.requests.map(r => r.layerId), [l1.id, l3.id]);
  assert.deepEqual(manager.requests.map(r => [r.width, r.height, r.mode]), [
    [1024, 512, 'finish'],
    [1024, 512, 'finish'],
  ]);
  assert.deepEqual(progress, [[1, 2, 1, 1], [2, 2, 1, 1]]);

  assert.equal(res.quality, 1024);
  assert.equal(res.targetMode, 'individual');
  assert.equal(res.offline, false);
  assert.equal(res.compositeCanvas, null);
  assert.equal(res.width, 1024);
  assert.equal(res.height, 512);
  assert.equal(res.layers.length, 2);

  const [outL1, outL3] = res.layers;
  assert.equal(outL1.layerId, l1.id);
  assert.equal(outL1.layerName, 'Bottle');
  assert.equal(outL1.opacity, 0.75);
  assert.equal(outL3.layerId, l3.id);
  assert.equal(outL3.layerName, 'Hidden Label');

  // Scale factor 128x64 -> 1024x512 is 8x.
  // l1 artwork sits at [64..256, 64..256]; l2 [384..576] and l3 [704..896] MUST be transparent on outL1!
  assert.deepEqual(getPixel(outL1.canvas, 120, 120), [250, 20, 10, 255]);
  assert.deepEqual(getPixel(outL1.canvas, 450, 120), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(outL1.canvas, 760, 120), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(outL1.canvas, 120, 400), [0, 0, 0, 0]);

  // l3 artwork sits at [704..896, 64..256] with semi-transparency (~128 alpha) preserved; l1 & l2 transparent!
  const l3Px = getPixel(outL3.canvas, 760, 120);
  assert.deepEqual(l3Px.slice(0, 3), [10, 40, 240]);
  assert.ok(l3Px[3] >= 127 && l3Px[3] <= 129, `Expected semi-transparent alpha ~128, got ${l3Px[3]}`);
  assert.deepEqual(getPixel(outL3.canvas, 120, 120), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(outL3.canvas, 450, 120), [0, 0, 0, 0]);

  // Also test 2048px composite honoring opacity & skipping hidden l3
  manager.requests.length = 0;
  const comp2k = await renderExportTargets(
    { layerStore, connectionManager: manager },
    { quality: 2048, targetMode: 'composite' }
  );
  assert.equal(comp2k.width, 2048);
  assert.equal(comp2k.height, 1024);
  assert.deepEqual(manager.requests.map(r => r.layerId), [l1.id, l2.id, l4.id]); // hidden l3 skipped!
  assert.deepEqual(comp2k.layers, []);
  // l1 has opacity 0.75 over transparent background -> alpha ~191 at (200, 200)
  const l1CompPx = getPixel(comp2k.compositeCanvas, 200, 200);
  assert.deepEqual(l1CompPx.slice(0, 3), [250, 20, 10]);
  assert.ok(l1CompPx[3] >= 190 && l1CompPx[3] <= 192, `Expected 0.75 opacity (~191), got ${l1CompPx[3]}`);
  // Hidden l3 region [1408..1792, 128..512] stays transparent
  assert.deepEqual(getPixel(comp2k.compositeCanvas, 1520, 240), [0, 0, 0, 0]);

  // Zero mutation to layerStore
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

// =============================================================================
// 8. Targeted 4096 px Tiled Rendering (Composite & Individual)
// =============================================================================

test('AI 4096 px tiled individual export tiles ONLY selected layers and preserves aligned 4096 px coordinates', async () => {
  // 2048x64 -> 4096x128 splits into 3 horizontal tiles <= 2048px with 256px overlap
  const { layerStore } = createDocument(2048, 64);

  const l1 = layerStore.getActiveLayer();
  layerStore.renameLayer(l1.id, 'Spanning Layer');
  // Spans tile 1 (left) and tile 3 (right), leaving middle tile 2 completely empty!
  paintDrawingRect(layerStore, l1.id, 10, 10, 200, 40, '#EE3311');
  paintDrawingRect(layerStore, l1.id, 1800, 10, 200, 40, '#EE3311');

  const l2 = layerStore.addLayer({ name: 'Unselected Full Layer' }).layer;
  // Covers ALL 3 tiles — MUST trigger 0 requests when unselected!
  paintDrawingRect(layerStore, l2.id, 0, 0, 2048, 64, '#00FF00');

  const l3 = layerStore.addLayer({ name: 'Center Only Layer' }).layer;
  // Occupies ONLY center tile 2 (x = 900..1100 -> 1800..2200 in 4096 coords)
  paintDrawingRect(layerStore, l3.id, 900, 10, 200, 40, '#1166EE');

  const manager = createMockConnectionManager();
  const before = snapshotStoreState(layerStore);
  const progress = [];

  const res = await renderExportTargets(
    { layerStore, connectionManager: manager },
    {
      quality: 4096,
      targetMode: 'individual',
      layerIds: [l1.id, l3.id],
      onProgress: (...args) => progress.push(args),
    }
  );

  // Unselected l2 made ZERO requests!
  assert.equal(manager.requests.some(r => r.layerId === l2.id), false);
  // l1 hit tiles 1 & 3 (skipping empty tile 2); l3 hit ONLY tile 2!
  assert.deepEqual(manager.requests.map(r => r.layerId), [l1.id, l1.id, l3.id]);
  for (const req of manager.requests) {
    assert.ok(req.width <= 2048 && req.height <= 2048);
  }
  assert.deepEqual(progress, [
    [1, 2, 1, 3],
    [1, 2, 3, 3],
    [2, 2, 2, 3],
  ]);

  assert.equal(res.width, 4096);
  assert.equal(res.height, 128);
  assert.equal(res.layers.length, 2);

  const [outL1, outL3] = res.layers;
  // l1 has art at left (x=100) and right (x=3700), transparent at center (x=2000)
  assert.deepEqual(getPixel(outL1.canvas, 100, 50), [238, 51, 17, 255]);
  assert.deepEqual(getPixel(outL1.canvas, 3700, 50), [238, 51, 17, 255]);
  assert.deepEqual(getPixel(outL1.canvas, 2000, 50), [0, 0, 0, 0]);

  // l3 has art ONLY at center (x=2000), transparent at left (x=100) and right (x=3700)
  assert.deepEqual(getPixel(outL3.canvas, 2000, 50), [17, 102, 238, 255]);
  assert.deepEqual(getPixel(outL3.canvas, 100, 50), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(outL3.canvas, 3700, 50), [0, 0, 0, 0]);

  // Zero mutation
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

// =============================================================================
// 9. Validation & Strict No-Silent-Downgrade Rejection Tests
// =============================================================================

test('Rejects unsupported qualities, disconnected AI requests, invalid targets, and server dimension mismatches without silent downgrade', async () => {
  const { layerStore } = createDocument(128, 64);
  const l1 = layerStore.getActiveLayer();
  paintDrawingRect(layerStore, l1.id, 10, 10, 30, 30, '#FF8800');

  // 1. Restricted server (max 1024x1024): 2048 & 4096 MUST reject with 0 server requests!
  const cappedManager = createMockConnectionManager({
    capabilities: {
      resolution: { min_width: 64, max_width: 1024, min_height: 64, max_height: 1024 },
      modes: { finish: { supported: true } },
    },
  });
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: cappedManager }, { quality: 2048, targetMode: 'composite' }),
    /unavailable/i
  );
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: cappedManager }, { quality: 4096, targetMode: 'individual', layerIds: [l1.id] }),
    /unavailable/i
  );
  assert.equal(cappedManager.requests.length, 0, 'Unsupported resolution must make 0 server requests');

  // 2. Disconnected server: AI quality MUST reject (never fall back to original)
  const offlineManager = createMockConnectionManager({ generatable: false });
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: offlineManager }, { quality: 1024, targetMode: 'composite' }),
    /connection is required/i
  );
  assert.equal(offlineManager.requests.length, 0);

  // 3. Server silently returns downgraded 512x256 when 1024x512 was requested -> MUST reject!
  const sneakyManager = createMockConnectionManager({
    overrideResponseSize: { width: 512, height: 256 },
  });
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: sneakyManager }, { quality: 1024, targetMode: 'composite' }),
    /unexpected image size/i
  );

  // 4. Invalid targetMode, quality, and empty/invalid layerIds
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 'original', targetMode: 'invalid' }),
    RangeError
  );
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 512, targetMode: 'composite' }),
    RangeError
  );
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 'original', targetMode: 'individual', layerIds: [] }),
    /at least one/i
  );
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 'original', targetMode: 'individual', layerIds: null }),
    /at least one/i
  );
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 'original', targetMode: 'individual', layerIds: ['does_not_exist'] }),
    /at least one valid layer/i
  );

  // 5. All layers hidden in Original composite -> rejects cleanly
  layerStore.setLayerVisible(l1.id, false);
  await assert.rejects(
    renderExportTargets({ layerStore, connectionManager: null }, { quality: 'original', targetMode: 'composite' }),
    /No visible layers/i
  );
});

// =============================================================================
// 10. Cancellation (AbortError), Mid-Render Stale Guards, & Non-Mutation Tests
// =============================================================================

test('Abort stops remaining tiles and layers immediately with AbortError and leaves document untouched', async () => {
  const { layerStore } = createDocument(2048, 64);
  const l1 = layerStore.getActiveLayer();
  const l2 = layerStore.addLayer({ name: 'Layer 2' }).layer;
  paintDrawingRect(layerStore, l1.id, 0, 0, 2048, 64, '#FF5522');
  paintDrawingRect(layerStore, l2.id, 0, 0, 2048, 64, '#2255FF');

  const manager = createMockConnectionManager();
  const before = snapshotStoreState(layerStore);

  // 1. Pre-aborted signal -> rejects immediately with AbortError (0 server requests)
  const preAborted = new AbortController();
  preAborted.abort();
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: manager },
      { quality: 4096, targetMode: 'individual', layerIds: [l1.id, l2.id], signal: preAborted.signal }
    ),
    { name: 'AbortError' }
  );
  assert.equal(manager.requests.length, 0);

  // Also pre-aborted in Original offline mode
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: null },
      { quality: 'original', targetMode: 'composite', signal: preAborted.signal }
    ),
    { name: 'AbortError' }
  );

  // 2. Abort between tile 1 and tile 2 on 4096px individual multi-layer render
  const midTileController = new AbortController();
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: manager },
      {
        quality: 4096,
        targetMode: 'individual',
        layerIds: [l1.id, l2.id],
        signal: midTileController.signal,
        onProgress(_layerIdx, _totalLayers, part) {
          if (part === 2) midTileController.abort();
        },
      }
    ),
    { name: 'AbortError' }
  );
  // Only tile 1 of l1 ran; tiles 2 & 3 of l1 and ALL 3 tiles of l2 were skipped!
  assert.equal(manager.requests.length, 1);
  assert.equal(manager.requests[0].layerId, l1.id);

  // 3. Abort while a request is actively in-flight -> calls stopGeneration, skips layer 2, rejects with AbortError
  const inflightController = new AbortController();
  const inflightManager = createMockConnectionManager({
    async onSubmit(_rec, { registerPending }) {
      const pending = registerPending();
      queueMicrotask(() => inflightController.abort());
      return pending;
    },
  });
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: inflightManager },
      { quality: 2048, targetMode: 'individual', layerIds: [l1.id, l2.id], signal: inflightController.signal }
    ),
    { name: 'AbortError' }
  );
  assert.equal(inflightManager.requests.length, 1);
  assert.equal(inflightManager.requests[0].layerId, l1.id);
  assert.deepEqual(inflightManager.cancelledRequestIds, [inflightManager.requests[0].requestId]);

  // 4. Abort while a 4096px tile request is actively in-flight -> stops active tile & remaining tiles/layers
  const inflightTileController = new AbortController();
  const inflightTileManager = createMockConnectionManager({
    async onSubmit(_rec, { registerPending }) {
      const pending = registerPending();
      queueMicrotask(() => inflightTileController.abort());
      return pending;
    },
  });
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: inflightTileManager },
      { quality: 4096, targetMode: 'composite', signal: inflightTileController.signal }
    ),
    { name: 'AbortError' }
  );
  assert.equal(inflightTileManager.requests.length, 1);
  assert.deepEqual(inflightTileManager.cancelledRequestIds, [inflightTileManager.requests[0].requestId]);

  // Document completely untouched after all cancellations
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

test('Mid-render re-edit, document switch, and server connection change reject stale outputs and stop remaining requests', async () => {
  // 1. Mid-render re-edit (editRevision increments while layer 1 is in flight)
  {
    const { layerStore } = createDocument(128, 64);
    const l1 = layerStore.getActiveLayer();
    const l2 = layerStore.addLayer({ name: 'Layer 2' }).layer;
    paintDrawingRect(layerStore, l1.id, 4, 4, 24, 24, '#FF0000');
    paintDrawingRect(layerStore, l2.id, 40, 4, 24, 24, '#0000FF');

    const manager = createMockConnectionManager({
      async onSubmit(_rec, { registerPending }) {
        const pending = registerPending();
        queueMicrotask(() => {
          paintDrawingRect(layerStore, l1.id, 8, 8, 4, 4, '#FFFFFF');
        });
        return pending;
      },
    });

    await assert.rejects(
      renderExportTargets(
        { layerStore, connectionManager: manager },
        { quality: 1024, targetMode: 'individual', layerIds: [l1.id, l2.id] }
      ),
      /Artwork changed during export/i
    );
    // Layer 2 MUST NOT be sent; layer 1's in-flight request was immediately stopped!
    assert.equal(manager.requests.length, 1);
    assert.equal(manager.cancelledRequestIds.length, 1);
  }

  // 2. Mid-render project switch (`resetDocument` bumps documentEpoch)
  {
    const { layerStore } = createDocument(128, 64);
    const l1 = layerStore.getActiveLayer();
    paintDrawingRect(layerStore, l1.id, 4, 4, 24, 24, '#FF0000');

    const manager = createMockConnectionManager({
      async onSubmit(_rec, { registerPending }) {
        const pending = registerPending();
        queueMicrotask(() => {
          layerStore.resetDocument(64, 64);
        });
        return pending;
      },
    });

    await assert.rejects(
      renderExportTargets(
        { layerStore, connectionManager: manager },
        { quality: 1024, targetMode: 'composite' }
      ),
      /Document changed during export/i
    );
    assert.equal(manager.requests.length, 1);
    assert.equal(manager.cancelledRequestIds.length, 1);
  }

  // 3. Mid-render server connection change (`connectionEpoch` advances)
  {
    const { layerStore } = createDocument(128, 64);
    const l1 = layerStore.getActiveLayer();
    const l2 = layerStore.addLayer({ name: 'Layer 2' }).layer;
    paintDrawingRect(layerStore, l1.id, 4, 4, 24, 24, '#FF0000');
    paintDrawingRect(layerStore, l2.id, 40, 4, 24, 24, '#0000FF');

    const manager = createMockConnectionManager({
      onSubmit(_rec, { buildCompleted }) {
        manager.bumpEpoch();
        return buildCompleted();
      },
    });

    await assert.rejects(
      renderExportTargets(
        { layerStore, connectionManager: manager },
        { quality: 1024, targetMode: 'individual', layerIds: [l1.id, l2.id] }
      ),
      /Server connection changed/i
    );
    assert.equal(manager.requests.length, 1);
  }
});

// =============================================================================
// 11. Backward Compatibility of renderVisibleLayers()
// =============================================================================

test('Legacy renderVisibleLayers() remains 100% compatible and encodes a transparent PNG Blob', async () => {
  const { layerStore } = createDocument(128, 64);
  const l1 = layerStore.getActiveLayer();
  paintDrawingRect(layerStore, l1.id, 10, 10, 30, 30, '#FF8844');
  const manager = createMockConnectionManager();
  const before = snapshotStoreState(layerStore);

  const { canvas, blob, width, height } = await renderVisibleLayers(
    { layerStore, connectionManager: manager },
    1024,
    { signal: new AbortController().signal }
  );
  assert.equal(width, 1024);
  assert.equal(height, 512);
  assert.ok(canvas);
  assert.ok(blob instanceof Blob);
  const png = decodePngToRgba(new Uint8Array(await blob.arrayBuffer()));
  assert.deepEqual([png.width, png.height], [1024, 512]);
  assert.equal(png.pixels[3], 0); // top-left transparent
  assert.deepEqual(snapshotStoreState(layerStore), before);
});

test('Portrait 4096 px vertical tiled rendering blends seams cleanly and isolates target layers', async () => {
  // 64x2048 -> 128x4096 splits into 3 vertical tiles <= 2048px tall with 256px overlap
  const { layerStore } = createDocument(64, 2048);
  const topArt = layerStore.getActiveLayer();
  topArt.opacity = 1.0;
  // Continuous vertical bar spanning across both vertical tile seams (y = 0..2048 -> 0..4096)
  paintDrawingRect(layerStore, topArt.id, 16, 0, 32, 2048, '#2288DD');

  const unselected = layerStore.addLayer({ name: 'Unselected Banner' }).layer;
  paintDrawingRect(layerStore, unselected.id, 0, 0, 64, 2048, '#FF00AA');

  const manager = createMockConnectionManager();
  const res = await renderExportTargets(
    { layerStore, connectionManager: manager },
    { quality: 4096, targetMode: 'individual', layerIds: [topArt.id] }
  );

  assert.equal(res.width, 128);
  assert.equal(res.height, 4096);
  assert.equal(res.layers.length, 1);
  // Only topArt requested (3 vertical tiles); unselected made 0 requests
  assert.equal(manager.requests.length, 3);
  assert.ok(manager.requests.every(r => r.layerId === topArt.id && r.width === 128 && r.height <= 2048));

  const out = res.layers[0].canvas;
  // Verify pixels across top, first vertical seam (~1368), middle (~2048), second vertical seam (~2736), and bottom
  for (const y of [10, 1300, 1368, 1430, 2048, 2670, 2736, 2800, 4080]) {
    const inside = getPixel(out, 64, y);
    assert.ok(
      Math.abs(inside[0] - 34) <= 2 &&
      Math.abs(inside[1] - 136) <= 2 &&
      Math.abs(inside[2] - 221) <= 2 &&
      inside[3] >= 253,
      `Expected clean vertical seam blend at y=${y}, got ${JSON.stringify(inside)}`
    );
    // Margin outside x=[32..96] remains strictly transparent (no magenta leak from unselected)
    assert.deepEqual(getPixel(out, 4, y), [0, 0, 0, 0]);
  }
});

test('AI individual export skips server calls for blank selected layers and rejects when all selected layers are blank', async () => {
  const { layerStore } = createDocument(128, 64);
  const drawn = layerStore.getActiveLayer();
  paintDrawingRect(layerStore, drawn.id, 10, 10, 20, 20, '#33CC66');
  const blank = layerStore.addLayer({ name: 'Blank Layer' }).layer;

  const manager = createMockConnectionManager();

  // Selecting [drawn, blank]: only drawn hits the server; blank returns an aligned transparent canvas
  const res = await renderExportTargets(
    { layerStore, connectionManager: manager },
    { quality: 1024, targetMode: 'individual', layerIds: [drawn.id, blank.id] }
  );
  assert.deepEqual(manager.requests.map(r => r.layerId), [drawn.id]);
  assert.equal(res.layers.length, 2);
  assert.equal(res.layers[1].layerId, blank.id);
  assert.equal(res.layers[1].width, 1024);
  assert.equal(res.layers[1].height, 512);
  assert.equal(res.layers[1].canvas._pixels.every(v => v === 0), true);

  // Selecting ONLY [blank] in AI mode rejects cleanly with 0 additional server calls
  manager.requests.length = 0;
  await assert.rejects(
    renderExportTargets(
      { layerStore, connectionManager: manager },
      { quality: 1024, targetMode: 'individual', layerIds: [blank.id] }
    ),
    /No artwork in selected layers/i
  );
  assert.equal(manager.requests.length, 0);
});

test('Original and AI exports exclude active selection/preview overlays and never mutate Undo/Redo history or semanticMask', async () => {
  const { layerStore } = createDocument(128, 64);
  const history = new HistoryManager();
  const l1 = layerStore.getActiveLayer();
  paintDrawingRect(layerStore, l1.id, 10, 10, 20, 20, '#CC5500', { maskIndex: 3 });

  // Populate Undo and Redo stacks to verify 0 mutations
  history.push({ type: 'stroke', label: 'Stroke 1', layerId: l1.id, undo() {}, redo() {} });
  history.push({ type: 'stroke', label: 'Stroke 2', layerId: l1.id, undo() {}, redo() {} });
  history.undo();
  assert.equal(history.undoCount, 1);
  assert.equal(history.redoCount, 1);

  // Attach both layer previewCanvas AND connectionManager.lastPreview AND simulate a selection overlay canvas
  const preview = createSoftCanvas(128, 64);
  preview.getContext('2d').fillStyle = '#00FFCC';
  preview.getContext('2d').fillRect(0, 0, 128, 64);
  assert.equal(layerStore.applyPreview(l1.id, l1.editRevision, preview).accepted, true);

  const selectionOverlay = createSoftCanvas(128, 64);
  selectionOverlay.getContext('2d').fillStyle = '#FF00EE';
  selectionOverlay.getContext('2d').fillRect(60, 0, 68, 64);

  const manager = createMockConnectionManager();
  const before = snapshotStoreState(layerStore);

  // 1. Original offline export
  const orig = await renderExportTargets(
    { layerStore, connectionManager: manager, history, selectionOverlay },
    { quality: 'original', targetMode: 'individual', layerIds: [l1.id] }
  );
  assert.equal(manager.requests.length, 0);
  assert.deepEqual(getPixel(orig.layers[0].canvas, 15, 15), [204, 85, 0, 255]);
  assert.deepEqual(getPixel(orig.layers[0].canvas, 80, 15), [0, 0, 0, 0]);

  // 2. AI 1024 export
  const ai = await renderExportTargets(
    { layerStore, connectionManager: manager, history, selectionOverlay },
    { quality: 1024, targetMode: 'composite' }
  );
  assert.equal(manager.requests.length, 1);
  assert.deepEqual(getPixel(ai.compositeCanvas, 640, 120), [0, 0, 0, 0]);

  // Verify history, pixels, previews, semanticMask, and revisions are completely untouched
  assert.equal(history.undoCount, 1);
  assert.equal(history.redoCount, 1);
  assert.deepEqual(snapshotStoreState(layerStore), before);
});
