/**
 * Comprehensive Node.js test suite & monotonic-clock stroke-replay benchmark for Issue #108:
 * `web/src/editor/streamPreviewController.js`
 *
 * Covers:
 * 1. Real stroke history (`experiments/assets/stroke_history_wood_metal.json`) + synthetic
 *    Wood & Metal, Floral Lace, and Potion Bottle stroke/eraser histories replayed >= 3 times
 *    across Conditions A (`poll_5s`), B (`low_latency_sdxl`), and C (`stream_diffusion`)
 *    with a deterministic virtual monotonic clock (~660 ms SDXL / ~150 ms StreamDiffusion).
 * 2. Proof that Condition B slashes `edit_to_send_ms`, `edit_to_display_ms`, and
 *    `pen_up_to_final_ms` vs Condition A (5s poll), and Condition C further reduces
 *    during-stroke `edit_to_display_ms` and `frame_staleness_ms` with `final_frame_missing_count === 0`.
 * 3. Thin final stroke (Frames 6 & 7: 0.25% / 0.08% changed pixels, cosine similarity 0.999942)
 *    and eraser stroke retention (`similaritySkipEnabled === false`), out-of-order slower
 *    during-stroke overwrite defense, and single automatic `pen_up_final` retry on mid-stroke
 *    cancellation race.
 * 4. Strict isolation invariants: `#93` project switch (identical `layer_01` + `editRevision === 1`),
 *    Main Menu navigation, layer switch, Stop, Disconnect/Reconnect, Manual Finish generation &
 *    commit, and idle pause (0 leaks, 0 background inference once user stops drawing).
 * 5. Condition C -> B automatic fallback for unsupported `/capabilities` and incompatible
 *    conditioning (multi-material, global reference image, per-material reference, negative prompt).
 * 6. Live HTTP integration against real `python3 -B -m server.gpu_server --backend stub`.
 * 7. Zero Japanese strings in `web/src/editor/streamPreviewController.js`.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import zlib from 'node:zlib';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { LayerStore } from '../../web/src/canvas/layerStore.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { ConnectionManager } from '../../web/src/editor/connectionManager.js';
import { GenerationSettingsStore } from '../../web/src/editor/generationSettingsStore.js';
import { ManualFinishController } from '../../web/src/editor/manualFinishController.js';
import { ApiClientError, ERROR_KINDS } from '../../web/src/api/client.js';
import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
} from '../../web/src/storage/projectFormat.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
} from '../../web/src/storage/projectLibraryStore.js';
import { ProjectSessionCoordinator } from '../../web/src/editor/projectSessionCoordinator.js';
import {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
  normalizePreviewMode,
  evaluateStreamDiffusionCompatibility,
  summarizeTimingSeries,
} from '../../web/src/editor/streamPreviewController.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');
const STROKE_HISTORY_JSON_PATH = path.join(
  REPO_ROOT,
  'experiments/assets/stroke_history_wood_metal.json'
);
const CONTROLLER_SOURCE_PATH = path.join(
  REPO_ROOT,
  'web/src/editor/streamPreviewController.js'
);

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class ImageData {
    constructor(dataOrWidth, widthOrHeight, maybeHeight) {
      if (dataOrWidth instanceof Uint8ClampedArray) {
        this.data = dataOrWidth;
        this.width = widthOrHeight;
        this.height = maybeHeight;
      } else {
        this.width = dataOrWidth;
        this.height = widthOrHeight;
        this.data = new Uint8ClampedArray(this.width * this.height * 4);
      }
    }
  };
}

// =============================================================================
// Pure-Node Spec-Compliant RGBA PNG Codec + Minimal Mock Canvas Harness
// =============================================================================

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes, start = 0, len = bytes.length - start) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i += 1) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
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

function decodePngBase64ToMockImage(b64) {
  const clean = b64.startsWith('data:image/png;base64,')
    ? b64.slice('data:image/png;base64,'.length)
    : b64;
  const bytes = Uint8Array.from(Buffer.from(clean, 'base64'));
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
  const inflated = zlib.inflateSync(Buffer.concat(idats));
  const stride = width * 4;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    const filter = inflated[y * (stride + 1)];
    const row = inflated.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    if (filter === 0) {
      rgba.set(row, y * stride);
    } else if (filter === 1) {
      for (let x = 0; x < stride; x += 1) {
        const left = x >= 4 ? rgba[y * stride + x - 4] : 0;
        rgba[y * stride + x] = (row[x] + left) & 0xff;
      }
    } else if (filter === 2) {
      for (let x = 0; x < stride; x += 1) {
        const up = y > 0 ? rgba[(y - 1) * stride + x] : 0;
        rgba[y * stride + x] = (row[x] + up) & 0xff;
      }
    } else if (filter === 3) {
      for (let x = 0; x < stride; x += 1) {
        const left = x >= 4 ? rgba[y * stride + x - 4] : 0;
        const up = y > 0 ? rgba[(y - 1) * stride + x] : 0;
        rgba[y * stride + x] = (row[x] + ((left + up) >> 1)) & 0xff;
      }
    } else if (filter === 4) {
      for (let x = 0; x < stride; x += 1) {
        const a = x >= 4 ? rgba[y * stride + x - 4] : 0;
        const b = y > 0 ? rgba[(y - 1) * stride + x] : 0;
        const c = x >= 4 && y > 0 ? rgba[(y - 1) * stride + x - 4] : 0;
        const pVal = a + b - c;
        const pa = Math.abs(pVal - a);
        const pb = Math.abs(pVal - b);
        const pc = Math.abs(pVal - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        rgba[y * stride + x] = (row[x] + pr) & 0xff;
      }
    }
  }
  return { width, height, naturalWidth: width, naturalHeight: height, _rgba: rgba };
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

function makeMockCanvas(width, height) {
  const canvas = {
    width,
    height,
    _rgba: new Uint8ClampedArray(width * height * 4),
    getContext() {
      return ctx;
    },
    toDataURL() {
      return `data:image/png;base64,${encodeRgbaPngBase64(canvas._rgba, canvas.width, canvas.height)}`;
    },
  };
  const ctx = {
    fillStyle: '#000000',
    globalCompositeOperation: 'source-over',
    globalAlpha: 1,
    imageSmoothingEnabled: true,
    save() {},
    restore() {},
    setTransform() {},
    clearRect(x, y, w, h) {
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(canvas.width, Math.ceil(x + w));
      const y1 = Math.min(canvas.height, Math.ceil(y + h));
      for (let py = y0; py < y1; py += 1) {
        for (let px = x0; px < x1; px += 1) {
          const i = (py * canvas.width + px) * 4;
          canvas._rgba[i] = 0;
          canvas._rgba[i + 1] = 0;
          canvas._rgba[i + 2] = 0;
          canvas._rgba[i + 3] = 0;
        }
      }
    },
    fillRect(x, y, w, h) {
      const m = /^#([0-9a-fA-F]{6})$/.exec(String(this.fillStyle || '#000000'));
      const r = m ? parseInt(m[1].slice(0, 2), 16) : 0;
      const g = m ? parseInt(m[1].slice(2, 4), 16) : 0;
      const b = m ? parseInt(m[1].slice(4, 6), 16) : 0;
      const a = Math.round(255 * (Number.isFinite(this.globalAlpha) ? this.globalAlpha : 1));
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(canvas.width, Math.ceil(x + w));
      const y1 = Math.min(canvas.height, Math.ceil(y + h));
      for (let py = y0; py < y1; py += 1) {
        for (let px = x0; px < x1; px += 1) {
          const i = (py * canvas.width + px) * 4;
          if (this.globalCompositeOperation === 'destination-out') {
            canvas._rgba[i] = 0;
            canvas._rgba[i + 1] = 0;
            canvas._rgba[i + 2] = 0;
            canvas._rgba[i + 3] = 0;
          } else {
            canvas._rgba[i] = r;
            canvas._rgba[i + 1] = g;
            canvas._rgba[i + 2] = b;
            canvas._rgba[i + 3] = a;
          }
        }
      }
    },
    drawImage(src) {
      if (!src || !src._rgba) return;
      const len = Math.min(canvas._rgba.length, src._rgba.length);
      if (this.globalCompositeOperation === 'destination-out') {
        for (let i = 0; i < len; i += 4) {
          if (src._rgba[i + 3] > 0) {
            canvas._rgba[i] = 0;
            canvas._rgba[i + 1] = 0;
            canvas._rgba[i + 2] = 0;
            canvas._rgba[i + 3] = 0;
          }
        }
      } else if (this.globalCompositeOperation === 'destination-in') {
        for (let i = 0; i < len; i += 4) {
          if (src._rgba[i + 3] === 0) {
            canvas._rgba[i] = 0;
            canvas._rgba[i + 1] = 0;
            canvas._rgba[i + 2] = 0;
            canvas._rgba[i + 3] = 0;
          }
        }
      } else {
        for (let i = 0; i < len; i += 4) {
          const sa = src._rgba[i + 3];
          if (sa === 255) {
            canvas._rgba[i] = src._rgba[i];
            canvas._rgba[i + 1] = src._rgba[i + 1];
            canvas._rgba[i + 2] = src._rgba[i + 2];
            canvas._rgba[i + 3] = 255;
          } else if (sa > 0) {
            const alpha = sa / 255;
            const inv = 1 - alpha;
            canvas._rgba[i] = Math.round(src._rgba[i] * alpha + canvas._rgba[i] * inv);
            canvas._rgba[i + 1] = Math.round(src._rgba[i + 1] * alpha + canvas._rgba[i + 1] * inv);
            canvas._rgba[i + 2] = Math.round(src._rgba[i + 2] * alpha + canvas._rgba[i + 2] * inv);
            canvas._rgba[i + 3] = Math.min(255, Math.round(sa + canvas._rgba[i + 3] * inv));
          }
        }
      }
    },
    getImageData(x, y, w, h) {
      const out = new Uint8ClampedArray(w * h * 4);
      for (let py = 0; py < h; py += 1) {
        const srcRow = ((y + py) * canvas.width + x) * 4;
        out.set(canvas._rgba.subarray(srcRow, srcRow + w * 4), py * w * 4);
      }
      return new globalThis.ImageData(out, w, h);
    },
    putImageData(imgData) {
      canvas._rgba.set(imgData.data.subarray(0, canvas._rgba.length));
    },
  };
  return canvas;
}

function getCanvasPixel(canvas, x, y) {
  const i = (y * canvas.width + x) * 4;
  return [canvas._rgba[i], canvas._rgba[i + 1], canvas._rgba[i + 2], canvas._rgba[i + 3]];
}

// =============================================================================
// Deterministic Virtual Monotonic Clock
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

  nowMs() {
    return this._now;
  }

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
    const task = this._tasks.get(id);
    if (task) {
      task.cancelled = true;
      this._tasks.delete(id);
    }
  }

  setInterval(fn, intervalMs) {
    this._seq += 1;
    const id = this._seq;
    const step = Math.max(1, Number(intervalMs) || 1);
    this._tasks.set(id, {
      id,
      fn,
      at: this._now + step,
      interval: step,
      cancelled: false,
    });
    return id;
  }

  clearInterval(id) {
    this.clearTimeout(id);
  }

  hasPendingOneShotTasks() {
    for (const task of this._tasks.values()) {
      if (!task.cancelled && task.interval === null) return true;
    }
    return false;
  }

  _nextDueTask(limitMs) {
    let best = null;
    for (const task of this._tasks.values()) {
      if (task.cancelled) continue;
      if (task.at > limitMs) continue;
      if (!best || task.at < best.at || (task.at === best.at && task.id < best.id)) {
        best = task;
      }
    }
    return best;
  }

  async advanceTo(targetMs) {
    const limit = Math.max(this._now, targetMs);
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

  async advanceBy(deltaMs) {
    return this.advanceTo(this._now + Math.max(0, Number(deltaMs) || 0));
  }

  async drainOneShotTasks(maxAdvanceMs = 60_000) {
    const limit = this._now + maxAdvanceMs;
    await flushMicrotasks();
    while (this.hasPendingOneShotTasks()) {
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
    await flushMicrotasks();
  }
}

// =============================================================================
// Shared Headless App & Simulated GPU Server Harness
// =============================================================================

function createStreamTestHarness({
  clock = new VirtualClock(1000),
  width = 64,
  height = 64,
  capabilities = null,
  gpuLatencyBMs = 660,
  gpuLatencyCMs = 150,
  decodeLatencyMs = 15,
  customGenerate = null,
  initialMaterials = null,
} = {}) {
  const layerStore = new LayerStore({ width, height, createCanvas: makeMockCanvas });
  while (layerStore.layers.length > 1) {
    layerStore.deleteLayer(layerStore.layers[layerStore.layers.length - 1].id);
  }
  layerStore._layerSeq = 1;
  layerStore.setLayerAutoPreview(layerStore.activeLayerId, true);
  const paletteStore = new PaletteStore({ initialMaterials });
  layerStore.setPaletteStore(paletteStore);

  const listeners = new Map();
  const overlays = new Map();
  const history = {
    entries: [],
    push(entry) {
      this.entries.push(entry);
    },
    clear() {
      this.entries = [];
    },
  };

  const engine = {
    layerStore,
    paletteStore,
    history,
    showPreviews: true,
    showSemanticOverlay: false,
    brushSize: 12,
    brushOpacity: 1.0,
    brushColor: '#8B5A2B',
    pressureAffectsSize: false,
    interruptActiveStroke() {},
    newDocument(w, h) {
      layerStore.resetDocument(w, h);
      layerStore.setLayerAutoPreview(layerStore.activeLayerId, true);
      history.clear();
    },
    setShowPreviews(v) { this.showPreviews = Boolean(v); },
    setShowSemanticOverlay(v) { this.showSemanticOverlay = Boolean(v); },
    setBrushSize(v) { this.brushSize = v; },
    setBrushOpacity(v) { this.brushOpacity = v; },
    setBrushColor(v) { this.brushColor = v; },
    setPressureAffectsSize(v) { this.pressureAffectsSize = Boolean(v); },
    exportPaletteAndMasks() {
      return {
        version: 1,
        width: layerStore.width,
        height: layerStore.height,
        palette: paletteStore.serialize(),
        layerMasks: layerStore.getLayers().map((l) => ({
          layerId: l.id,
          maskBase64: l.semanticMask.toBase64(),
        })),
      };
    },
    importPaletteAndMasks(bundle) {
      paletteStore.deserialize(bundle.palette);
      for (const entry of bundle.layerMasks || []) {
        const layer = layerStore.getLayer(entry.layerId);
        if (layer) {
          layer.semanticMask = SemanticMaskBuffer.fromBase64(entry.maskBase64, bundle.width, bundle.height);
        }
      }
    },
    applyLayerPreview(layerId, editRevision, source, meta) {
      return layerStore.applyPreview(layerId, editRevision, source, meta);
    },
    clearAllPreviews() {
      return layerStore.clearAllPreviews();
    },
    commitLayerGeneration(layerId, source, { label = 'Commit Finish' } = {}) {
      const layer = layerStore.getLayer(layerId);
      if (!layer) return { ok: false, reason: 'layer_deleted' };
      layer.committedCtx.clearRect(0, 0, layerStore.width, layerStore.height);
      layer.committedCtx.drawImage(source, 0, 0);
      layer.drawingCtx.clearRect(0, 0, layerStore.width, layerStore.height);
      const editRevision = layerStore.incrementEditRevision(layer.id);
      history.push({ type: 'commit', label, layerId: layer.id });
      this._emit('layer:commit', { layerId: layer.id, editRevision, masked: false });
      return { ok: true, layerId: layer.id, editRevision };
    },
    setOverlayRenderer(id, fn) {
      if (fn) overlays.set(id, fn);
      else overlays.delete(id);
    },
    scheduleRender() {},
    render() {},
    getState() { return { isDrawing: false }; },
    on(evt, fn) {
      if (!listeners.has(evt)) listeners.set(evt, new Set());
      listeners.get(evt).add(fn);
      return () => listeners.get(evt)?.delete(fn);
    },
    _emit(evt, payload) {
      for (const fn of listeners.get(evt) || []) fn(payload);
    },
  };

  const serverCalls = {
    generate: [],
    cancelJob: [],
  };

  const defaultCaps = capabilities || {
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
    },
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    reference_image: { supported: true, per_material_supported: true },
    features: { supports_per_material_reference: true, stream_diffusion: true },
    stream_diffusion: {
      supported: true,
      supports_multi_material: false,
      supports_reference_image: false,
      supports_per_material_reference: false,
      supports_negative_prompt: true,
      accepts_stream_tags: true,
    },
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
      return { data: defaultCaps };
    },
    async generate(serverUrl, payload, opts = {}) {
      serverCalls.generate.push({
        serverUrl,
        payload: structuredClone(payload),
        atMs: clock.nowMs(),
      });
      if (customGenerate) {
        return customGenerate(serverUrl, payload, opts, clock);
      }
      const isStreamC =
        payload.stream_mode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION &&
        payload.phase === STREAM_PHASES.STROKE_STREAM;
      const gpuMs = isStreamC ? gpuLatencyCMs : gpuLatencyBMs;
      return new Promise((resolve, reject) => {
        const timerId = clock.setTimeout(() => {
          // Encode deterministic revision color into output PNG so tests can verify exact frame content
          const rev = payload.edit_revision;
          const r = (rev * 31) % 256;
          const g = isStreamC ? 200 : 120;
          const b = payload.phase === STREAM_PHASES.PEN_UP_FINAL ? 250 : 80;
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: rev,
            mode: payload.mode || 'preview',
            width,
            height,
            image_png_base64: makeSolidPngBase64(width, height, [r, g, b, 255]),
            timings: {
              queue_ms: 2,
              preprocess_ms: 8,
              gpu_ms: gpuMs,
              encode_ms: 10,
              total_ms: gpuMs + 20,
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
          if (opts.signal.aborted) {
            onAbort();
          } else {
            opts.signal.addEventListener('abort', onAbort, { once: true });
          }
        }
      });
    },
    async cancelJob(serverUrl, requestId) {
      serverCalls.cancelJob.push({ serverUrl, requestId, atMs: clock.nowMs() });
      return {
        cancelled: true,
        alreadyFinished: false,
        notFound: false,
        previousState: 'running',
      };
    },
  };

  const generationSettings = new GenerationSettingsStore();
  const connectionManager = new ConnectionManager({
    engine,
    layerStore,
    paletteStore,
    generationSettings,
    apiClient,
    storage: null,
    decodePngToCanvas: async (b64) => {
      const img = decodePngBase64ToMockImage(b64);
      const c = makeMockCanvas(img.width, img.height);
      c._rgba.set(img._rgba);
      return c;
    },
  });

  const decodePng = (b64) =>
    new Promise((resolve) => {
      if (decodeLatencyMs <= 0) {
        resolve(decodePngBase64ToMockImage(b64));
        return;
      }
      clock.setTimeout(() => {
        resolve(decodePngBase64ToMockImage(b64));
      }, decodeLatencyMs);
    });

  return {
    clock,
    engine,
    layerStore,
    paletteStore,
    generationSettings,
    connectionManager,
    serverCalls,
    decodePng,
    async connect() {
      const res = await connectionManager.connect();
      assert.equal(res.ok, true, 'Expected mock GPU server connection to succeed');
      return res;
    },
    cleanup() {
      connectionManager.destroy();
      generationSettings.destroy();
    },
  };
}

// =============================================================================
// Real + Synthetic Stroke Histories (Wood & Metal, Floral Lace, Potion Bottle)
// =============================================================================

function loadRealWoodMetalStrokeHistory() {
  const raw = JSON.parse(fs.readFileSync(STROKE_HISTORY_JSON_PATH, 'utf8'));
  assert.equal(raw.frame_count, 7);
  assert.deepEqual(raw.small_incremental_frame_indices, [6, 7]);
  return raw;
}

function buildReplayHistories() {
  const realWoodMetal = loadRealWoodMetalStrokeHistory();
  // Map all 7 real frames from experiments/assets/stroke_history_wood_metal.json + 1 eraser stroke
  const woodMetalEvents = realWoodMetal.frames.map((frame, idx) => ({
    stepId: frame.step_id,
    deltaMs: idx === 0 ? 0 : 350,
    tool: 'brush',
    color: idx < 2 ? '#8B5A2B' : '#B0B8C1',
    rect: [8 + idx * 4, 8 + idx * 3, frame.is_small_incremental_edit ? 2 : 10, frame.is_small_incremental_edit ? 2 : 10],
    cosineSimilarity: frame.cosine_similarity_vs_prev,
    changedPixelRatio: frame.changed_pixel_ratio_vs_prev,
    isSmallIncrementalEdit: frame.is_small_incremental_edit,
    isFinalPenUp: idx === realWoodMetal.frames.length - 1,
  }));
  // Follow-up second stroke: eraser cleanup on wood+metal edge
  woodMetalEvents.push({
    stepId: '08_eraser_edge_cleanup',
    deltaMs: 800,
    startNewStroke: true,
    tool: 'eraser',
    color: '#000000',
    rect: [8, 8, 4, 4],
    cosineSimilarity: 0.9997,
    changedPixelRatio: 0.001,
    isSmallIncrementalEdit: true,
    isFinalPenUp: true,
  });

  const floralLaceEvents = [
    { stepId: 'lace_01_base_ribbon', deltaMs: 0, tool: 'brush', color: '#F7F3EE', rect: [10, 12, 40, 16], cosineSimilarity: null, changedPixelRatio: null },
    { stepId: 'lace_02_scallop_arch', deltaMs: 320, tool: 'brush', color: '#F7F3EE', rect: [12, 28, 36, 10], cosineSimilarity: 0.997, changedPixelRatio: 0.025 },
    { stepId: 'lace_03_petal_loop_left', deltaMs: 320, tool: 'brush', color: '#FFFFFF', rect: [16, 16, 8, 8], cosineSimilarity: 0.9985, changedPixelRatio: 0.012 },
    { stepId: 'lace_04_petal_loop_right', deltaMs: 320, tool: 'brush', color: '#FFFFFF', rect: [36, 16, 8, 8], cosineSimilarity: 0.9988, changedPixelRatio: 0.011 },
    { stepId: 'lace_05_thin_eyelet_stitch', deltaMs: 320, tool: 'brush', color: '#FFFDF9', rect: [28, 18, 2, 2], cosineSimilarity: 0.99993, changedPixelRatio: 0.0009, isSmallIncrementalEdit: true, isFinalPenUp: true },
    { stepId: 'lace_06_eraser_mesh_cutout', deltaMs: 800, startNewStroke: true, tool: 'eraser', color: '#000000', rect: [20, 20, 4, 4], cosineSimilarity: 0.9996, changedPixelRatio: 0.002, isSmallIncrementalEdit: true, isFinalPenUp: true },
  ];

  const potionBottleEvents = [
    { stepId: 'potion_01_glass_silhouette', deltaMs: 0, tool: 'brush', color: '#7DD3FC', rect: [18, 20, 28, 34], cosineSimilarity: null, changedPixelRatio: null },
    { stepId: 'potion_02_emerald_liquid', deltaMs: 360, tool: 'brush', color: '#10B981', rect: [20, 32, 24, 20], cosineSimilarity: 0.994, changedPixelRatio: 0.042 },
    { stepId: 'potion_03_bottle_neck', deltaMs: 360, tool: 'brush', color: '#BAE6FD', rect: [26, 10, 12, 10], cosineSimilarity: 0.998, changedPixelRatio: 0.018 },
    { stepId: 'potion_04_cork_stopper', deltaMs: 360, tool: 'brush', color: '#A16207', rect: [27, 6, 10, 5], cosineSimilarity: 0.9989, changedPixelRatio: 0.009 },
    { stepId: 'potion_05_thin_specular_rim', deltaMs: 360, tool: 'brush', color: '#FFFFFF', rect: [21, 24, 1, 14], cosineSimilarity: 0.99995, changedPixelRatio: 0.0007, isSmallIncrementalEdit: true, isFinalPenUp: true },
    { stepId: 'potion_06_eraser_neck_trim', deltaMs: 800, startNewStroke: true, tool: 'eraser', color: '#000000', rect: [26, 10, 2, 4], cosineSimilarity: 0.9998, changedPixelRatio: 0.0008, isSmallIncrementalEdit: true, isFinalPenUp: true },
  ];

  return [
    { id: 'wood_metal', label: 'Wood & Metal (real 7f JSON + eraser)', events: woodMetalEvents },
    { id: 'floral_lace', label: 'Floral Lace (thin stitch + cutout eraser)', events: floralLaceEvents },
    { id: 'potion_bottle', label: 'Potion Bottle (specular rim + neck eraser)', events: potionBottleEvents },
  ];
}

async function runStrokeReplay({ historySpec, mode, trialIndex = 0 }) {
  // Deterministic slight per-trial variation (+/- 10 ms) so median & p95 reflect multi-trial runs
  const jitterMs = (trialIndex - 1) * 10;
  const clock = new VirtualClock(1000);
  const harness = createStreamTestHarness({
    clock,
    gpuLatencyBMs: 660 + jitterMs,
    gpuLatencyCMs: 150 + Math.round(jitterMs / 2),
    decodeLatencyMs: 15,
    initialMaterials: [
      {
        id: 'mat_single',
        name: 'Primary Material',
        prompt: `stylized ${historySpec.id} asset material`,
        color: '#8B5A2B',
        paletteColors: ['#8B5A2B', '#E6ECF2'],
        opacity: 1.0,
      },
    ],
  });

  await harness.connect();

  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
    mode,
    pollIntervalMs: 5000,
    similaritySkipEnabled: false,
    nowMs: () => clock.nowMs(),
    scheduleInterval: (fn, ms) => clock.setInterval(fn, ms),
    clearIntervalFn: (id) => clock.clearInterval(id),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: harness.decodePng,
    autoStart: true,
  });

  try {
    const layer = harness.layerStore.getActiveLayer();
    // Paint semantic mask for single material so Condition C executes natively
    for (let y = 0; y < 16; y += 1) {
      for (let x = 0; x < 16; x += 1) {
        layer.semanticMask.set(x, y, 1);
      }
    }

    const applyDraw = (ev) => {
      const [x, y, w, h] = ev.rect;
      if (ev.tool === 'eraser') {
        layer.drawingCtx.clearRect(x, y, w, h);
        layer.committedCtx.clearRect(x, y, w, h);
      } else {
        layer.drawingCtx.fillStyle = ev.color;
        layer.drawingCtx.fillRect(x, y, w, h);
      }
      harness.layerStore.incrementEditRevision(layer.id);
    };

    controller.notifyStrokeStart({ layerId: layer.id, strokeId: `${historySpec.id}-s1`, tool: 'brush' });

    for (let i = 0; i < historySpec.events.length; i += 1) {
      const ev = historySpec.events[i];
      if (ev.deltaMs > 0) {
        await clock.advanceBy(ev.deltaMs);
      }
      if (ev.startNewStroke) {
        controller.notifyStrokeStart({
          layerId: layer.id,
          strokeId: `${historySpec.id}-s-${i}`,
          tool: ev.tool,
        });
      }

      if (ev.isFinalPenUp) {
        controller.commitStrokeEnd({
          layerId: layer.id,
          tool: ev.tool,
          cosineSimilarity: ev.cosineSimilarity,
          changedPixelRatio: ev.changedPixelRatio,
          draw: () => applyDraw(ev),
        });
      } else {
        applyDraw(ev);
        controller.notifyStrokeMove({
          layerId: layer.id,
          editRevision: layer.editRevision,
          tool: ev.tool,
          cosineSimilarity: ev.cosineSimilarity,
          changedPixelRatio: ev.changedPixelRatio,
        });
      }
    }

    // Advance enough virtual time so Condition A's 5s poll AND B/C's pen-up final all complete cleanly
    if (mode === STREAM_PREVIEW_MODES.POLL_5S) {
      await clock.advanceBy(6500);
    } else {
      await clock.drainOneShotTasks(5000);
    }
    await controller.waitForIdle();

    const snap = controller.getMetricsSnapshot();
    const expectedFinalRev = historySpec.events.length;
    assert.equal(
      layer.editRevision,
      expectedFinalRev,
      `${historySpec.id} (${mode}): layer editRevision must equal replayed frame count`
    );
    assert.equal(
      layer.previewRevision,
      expectedFinalRev,
      `${historySpec.id} (${mode}): final previewCanvas must reflect final editRevision`
    );
    assert.equal(
      snap.summary.final_frame_missing_count,
      0,
      `${historySpec.id} (${mode}): final_frame_missing_count must be 0`
    );
    assert.equal(
      snap.summary.cross_layer_or_project_leak_count,
      0,
      `${historySpec.id} (${mode}): cross_layer_or_project_leak_count must be 0`
    );
    assert.equal(snap.similarity_skip_enabled, false);
    assert.equal(snap.counters.skipped_similarity, 0);

    return {
      snapshot: snap,
      generateCalls: harness.serverCalls.generate.slice(),
    };
  } finally {
    controller.destroy();
    harness.cleanup();
  }
}

// =============================================================================
// 1. Condition A vs B vs C Multi-History Multi-Trial Replay Benchmark
// =============================================================================

test('1. Condition A vs B vs C replay across Wood/Metal (real JSON), Floral Lace, and Potion Bottle (>=3 trials each)', async () => {
  const histories = buildReplayHistories();
  const modes = [
    STREAM_PREVIEW_MODES.POLL_5S,
    STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
  ];
  const TRIALS = 3;

  const aggregated = {
    poll_5s: { editToSend: [], editToDisplay: [], sendToDisplay: [], penUpToFinal: [], staleness: [], fps: [], dropped: 0 },
    low_latency_sdxl: { editToSend: [], editToDisplay: [], sendToDisplay: [], penUpToFinal: [], staleness: [], fps: [], dropped: 0 },
    stream_diffusion: { editToSend: [], editToDisplay: [], sendToDisplay: [], penUpToFinal: [], staleness: [], fps: [], dropped: 0 },
  };

  for (const historySpec of histories) {
    for (const mode of modes) {
      for (let t = 0; t < TRIALS; t += 1) {
        const { snapshot, generateCalls } = await runStrokeReplay({
          historySpec,
          mode,
          trialIndex: t,
        });

        const applied = snapshot.records.filter((r) => r.outcome === 'applied');
        assert.ok(applied.length >= 1, `${historySpec.id} (${mode}): must apply >= 1 frame`);

        for (const r of applied) {
          aggregated[mode].editToSend.push(r.edit_to_send_ms);
          aggregated[mode].editToDisplay.push(r.edit_to_display_ms);
          aggregated[mode].sendToDisplay.push(r.send_to_display_ms);
          aggregated[mode].staleness.push(r.frame_staleness_ms);
          if (Number.isFinite(r.pen_up_to_final_ms)) {
            aggregated[mode].penUpToFinal.push(r.pen_up_to_final_ms);
          }
        }
        aggregated[mode].fps.push(snapshot.summary.displayed_fps);
        aggregated[mode].dropped += snapshot.counters.dropped_frames;

        if (mode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION) {
          const streamCalls = generateCalls.filter(
            (c) =>
              c.payload.phase === STREAM_PHASES.STROKE_STREAM &&
              c.payload.stream_mode === STREAM_PREVIEW_MODES.STREAM_DIFFUSION
          );
          const finalCalls = generateCalls.filter(
            (c) => c.payload.phase === STREAM_PHASES.PEN_UP_FINAL
          );
          assert.ok(
            streamCalls.length >= 2,
            `${historySpec.id} (C): expected during-stroke calls tagged with phase=stroke_stream & stream_mode=stream_diffusion`
          );
          assert.ok(
            finalCalls.length >= 2,
            `${historySpec.id} (C): expected pen_up_final calls for both brush final & eraser strokes`
          );
          assert.equal(snapshot.counters.fallback_to_b, 0);
        }
      }
    }
  }

  const sumA = {
    editToSend: summarizeTimingSeries(aggregated.poll_5s.editToSend),
    editToDisplay: summarizeTimingSeries(aggregated.poll_5s.editToDisplay),
    sendToDisplay: summarizeTimingSeries(aggregated.poll_5s.sendToDisplay),
    penUpToFinal: summarizeTimingSeries(aggregated.poll_5s.penUpToFinal),
    staleness: summarizeTimingSeries(aggregated.poll_5s.staleness),
    fps: summarizeTimingSeries(aggregated.poll_5s.fps),
  };
  const sumB = {
    editToSend: summarizeTimingSeries(aggregated.low_latency_sdxl.editToSend),
    editToDisplay: summarizeTimingSeries(aggregated.low_latency_sdxl.editToDisplay),
    sendToDisplay: summarizeTimingSeries(aggregated.low_latency_sdxl.sendToDisplay),
    penUpToFinal: summarizeTimingSeries(aggregated.low_latency_sdxl.penUpToFinal),
    staleness: summarizeTimingSeries(aggregated.low_latency_sdxl.staleness),
    fps: summarizeTimingSeries(aggregated.low_latency_sdxl.fps),
  };
  const sumC = {
    editToSend: summarizeTimingSeries(aggregated.stream_diffusion.editToSend),
    editToDisplay: summarizeTimingSeries(aggregated.stream_diffusion.editToDisplay),
    sendToDisplay: summarizeTimingSeries(aggregated.stream_diffusion.sendToDisplay),
    penUpToFinal: summarizeTimingSeries(aggregated.stream_diffusion.penUpToFinal),
    staleness: summarizeTimingSeries(aggregated.stream_diffusion.staleness),
    fps: summarizeTimingSeries(aggregated.stream_diffusion.fps),
  };

  console.log('\n[Issue #108 CPU Virtual-Clock Replay Summary (3 histories x 3 trials = 9 runs/mode)]');
  console.log(
    `  A (poll_5s)          : edit->send med=${sumA.editToSend.median}ms p95=${sumA.editToSend.p95}ms | edit->display med=${sumA.editToDisplay.median}ms p95=${sumA.editToDisplay.p95}ms | pen_up->final med=${sumA.penUpToFinal.median}ms | fps med=${sumA.fps.median}`
  );
  console.log(
    `  B (low_latency_sdxl) : edit->send med=${sumB.editToSend.median}ms p95=${sumB.editToSend.p95}ms | edit->display med=${sumB.editToDisplay.median}ms p95=${sumB.editToDisplay.p95}ms | pen_up->final med=${sumB.penUpToFinal.median}ms | staleness med=${sumB.staleness.median}ms | fps med=${sumB.fps.median}`
  );
  console.log(
    `  C (stream_diffusion) : edit->send med=${sumC.editToSend.median}ms p95=${sumC.editToSend.p95}ms | edit->display med=${sumC.editToDisplay.median}ms p95=${sumC.editToDisplay.p95}ms | pen_up->final med=${sumC.penUpToFinal.median}ms | staleness med=${sumC.staleness.median}ms | fps med=${sumC.fps.median}`
  );

  // Core quantitative proofs for Issue #108:
  // 1. Condition B slashes edit_to_send_ms & edit_to_display_ms & pen_up_to_final_ms vs Condition A
  assert.ok(
    sumB.editToSend.median < sumA.editToSend.median * 0.2,
    `Expected B edit_to_send median (${sumB.editToSend.median}) << A (${sumA.editToSend.median})`
  );
  assert.ok(
    sumB.editToDisplay.median < sumA.editToDisplay.median * 0.45,
    `Expected B edit_to_display median (${sumB.editToDisplay.median}) << A (${sumA.editToDisplay.median})`
  );
  assert.ok(
    sumB.penUpToFinal.median < sumA.penUpToFinal.median * 0.45,
    `Expected B pen_up_to_final median (${sumB.penUpToFinal.median}) << A (${sumA.penUpToFinal.median})`
  );
  assert.ok(
    sumB.fps.median > sumA.fps.median * 3,
    `Expected B displayed_fps (${sumB.fps.median}) >> A (${sumA.fps.median})`
  );

  // 2. Condition C further reduces edit_to_display_ms and frame_staleness_ms vs Condition B
  assert.ok(
    sumC.editToDisplay.median < sumB.editToDisplay.median * 0.45,
    `Expected C edit_to_display median (${sumC.editToDisplay.median}) << B (${sumB.editToDisplay.median})`
  );
  assert.ok(
    sumC.staleness.p95 <= sumB.staleness.p95,
    `Expected C frame_staleness p95 (${sumC.staleness.p95}) <= B (${sumB.staleness.p95})`
  );
  assert.ok(
    sumC.fps.median > sumB.fps.median,
    `Expected C displayed_fps (${sumC.fps.median}) > B (${sumB.fps.median})`
  );
});

// =============================================================================
// 2. Thin Final Stroke, Eraser Stroke, Out-of-Order Defense & Pen-Up Retry
// =============================================================================

test('2. Thin final strokes (0.08% pixels) & eraser strokes are never dropped; slower during-stroke never overwrites pen_up_final', async () => {
  const clock = new VirtualClock(2000);
  const realWoodMetal = loadRealWoodMetalStrokeHistory();
  const frame6 = realWoodMetal.frames[5];
  const frame7 = realWoodMetal.frames[6];
  assert.equal(frame6.is_small_incremental_edit, true);
  assert.equal(frame7.is_small_incremental_edit, true);
  assert.ok(frame7.cosine_similarity_vs_prev > 0.9999);
  assert.ok(frame7.changed_pixel_ratio_vs_prev < 0.001);

  // Custom server that ignores abort on rev 1 so rev 1 returns LATE AFTER rev 7 pen_up_final!
  const deferredResolvers = new Map();
  const harness = createStreamTestHarness({
    clock,
    customGenerate: (_url, payload, _opts, clk) =>
      new Promise((resolve) => {
        if (payload.edit_revision === 1) {
          // Deliberately hang rev 1 and resolve AFTER rev 7 pen_up_final finishes
          deferredResolvers.set(1, () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: 1,
              mode: 'preview',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [255, 0, 0, 255]), // bright red STALE frame
              timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 1500, encode_ms: 3, total_ms: 1506 },
            })
          );
          return;
        }
        clk.setTimeout(() => {
          const color =
            payload.edit_revision === 7
              ? [20, 240, 220, 255] // cyan FINAL thin stroke frame
              : payload.edit_revision === 8
                ? [40, 60, 255, 255] // blue ERASER final frame
                : [100, 100, 100, 255];
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, color),
            timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 120, encode_ms: 3, total_ms: 126 },
          });
        }, 120);
      }),
  });

  await harness.connect();

  // Disable cancelInFlightOnPenUp to prove freshness gate ALONE rejects out-of-order late stroke_stream!
  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    cancelInFlightOnPenUp: false,
    similaritySkipEnabled: false,
    nowMs: () => clock.nowMs(),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: harness.decodePng,
    autoStart: true,
  });

  try {
    const layer = harness.layerStore.getActiveLayer();
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });

    // Frame 1 (starts slow in-flight stroke_stream)
    layer.drawingCtx.fillStyle = '#8B5A2B';
    layer.drawingCtx.fillRect(10, 10, 20, 20);
    harness.layerStore.incrementEditRevision(layer.id);
    assert.equal(harness.serverCalls.generate.length, 1);

    // Frames 2..6 (including thin filigree frame 6) while Frame 1 is still hung
    for (let rev = 2; rev <= 6; rev += 1) {
      await clock.advanceBy(100);
      layer.drawingCtx.fillStyle = '#B0B8C1';
      layer.drawingCtx.fillRect(10 + rev, 10, 2, 2);
      harness.layerStore.incrementEditRevision(layer.id);
    }

    // Frame 7 (tiny 0.08% pixel highlight) + pen-up final
    await clock.advanceBy(100);
    controller.commitStrokeEnd({
      layerId: layer.id,
      tool: 'brush',
      cosineSimilarity: frame7.cosine_similarity_vs_prev,
      changedPixelRatio: frame7.changed_pixel_ratio_vs_prev,
      draw: () => {
        layer.drawingCtx.fillStyle = '#FFFFFF';
        layer.drawingCtx.fillRect(30, 12, 1, 1);
        harness.layerStore.incrementEditRevision(layer.id);
      },
    });

    await clock.advanceBy(200);
    assert.equal(layer.editRevision, 7);
    assert.equal(layer.previewRevision, 7);
    assert.deepEqual(
      getCanvasPixel(layer.previewCanvas, 5, 5),
      [20, 240, 220, 255],
      'Thin final stroke (rev 7) must be applied immediately on pen-up'
    );

    // Now the slower out-of-order rev 1 response finally arrives!
    deferredResolvers.get(1)();
    await clock.advanceBy(50);

    // Rev 1 MUST be rejected and NEVER overwrite rev 7!
    assert.equal(layer.previewRevision, 7);
    assert.deepEqual(
      getCanvasPixel(layer.previewCanvas, 5, 5),
      [20, 240, 220, 255],
      'Slower out-of-order during-stroke response must NEVER overwrite pen_up_final'
    );
    const snapAfterThin = controller.getMetricsSnapshot();
    assert.ok(snapAfterThin.counters.stale_rejected_frames >= 1);
    assert.equal(snapAfterThin.summary.final_frame_missing_count, 0);
    assert.ok(snapAfterThin.counters.dropped_frames >= 4, 'Intermediate unsent frames must be dropped cleanly without queue buildup');

    // Now test an eraser stroke clearing drawn pixels
    await clock.advanceBy(200);
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'eraser' });
    controller.commitStrokeEnd({
      layerId: layer.id,
      tool: 'eraser',
      cosineSimilarity: 0.9999,
      changedPixelRatio: 0.0005,
      draw: () => {
        layer.drawingCtx.clearRect(10, 10, 22, 22);
        harness.layerStore.incrementEditRevision(layer.id);
      },
    });

    await clock.advanceBy(200);
    await controller.waitForIdle();
    assert.equal(layer.editRevision, 8);
    assert.equal(layer.previewRevision, 8);
    assert.deepEqual(
      getCanvasPixel(layer.previewCanvas, 5, 5),
      [40, 60, 255, 255],
      'Eraser stroke pen_up_final must be reflected immediately without silent drop'
    );
    const finalSnap = controller.getMetricsSnapshot();
    assert.equal(finalSnap.summary.final_frame_missing_count, 0);
    assert.equal(finalSnap.summary.cross_layer_or_project_leak_count, 0);
  } finally {
    controller.destroy();
    harness.cleanup();
  }
});

test('3. pen_up_final automatically retries once if cancelled by a mid-stroke cancellation race', async () => {
  const clock = new VirtualClock(3000);
  let finalAttempts = 0;

  const harness = createStreamTestHarness({
    clock,
    customGenerate: (serverUrl, payload, _opts, clk) =>
      new Promise((resolve, reject) => {
        clk.setTimeout(() => {
          finalAttempts += 1;
          if (finalAttempts === 1) {
            // Simulate a mid-stroke server/transport cancel race hitting the first pen_up_final
            reject(
              new ApiClientError({
                kind: ERROR_KINDS.CANCELLED,
                errorCode: 'JOB_CANCELLED',
                httpStatus: 409,
                message: 'Cancelled by racing mid-stroke cleanup.',
                requestId: payload.request_id,
                serverUrl,
              })
            );
            return;
          }
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [30, 210, 90, 255]),
            timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 100, encode_ms: 2, total_ms: 105 },
          });
        }, 100);
      }),
  });

  await harness.connect();

  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    nowMs: () => clock.nowMs(),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: harness.decodePng,
    autoStart: true,
  });

  try {
    const layer = harness.layerStore.getActiveLayer();
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    const endRes = controller.commitStrokeEnd({
      layerId: layer.id,
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#8B5A2B';
        layer.drawingCtx.fillRect(4, 4, 8, 8);
        harness.layerStore.incrementEditRevision(layer.id);
      },
    });
    assert.equal(endRes.dispatched, true);

    await clock.drainOneShotTasks(2000);
    const outcome = await endRes.promise;

    assert.equal(finalAttempts, 2, 'pen_up_final must retry once after mid-stroke cancel race');
    assert.equal(outcome.outcome, 'applied');
    assert.equal(outcome.retried, true);
    assert.equal(layer.previewRevision, 1);
    assert.deepEqual(getCanvasPixel(layer.previewCanvas, 0, 0), [30, 210, 90, 255]);

    const snap = controller.getMetricsSnapshot();
    assert.equal(snap.counters.pen_up_final_retries, 1);
    assert.equal(snap.counters.cancelled_frames, 1);
    assert.equal(snap.summary.final_frame_missing_count, 0);

    // Also verify bounded retry: if BOTH initial pen_up_final AND its single retry cancel,
    // controller stops after 1 retry (no infinite loop) and honestly reports final_frame_missing_count === 1.
    finalAttempts = -100; // ensures next 2 calls both reject with JOB_CANCELLED
    let doubleCancelCalls = 0;
    const clock2 = new VirtualClock(3500);
    const h2 = createStreamTestHarness({
      clock: clock2,
      customGenerate: (serverUrl, payload, _opts, clk) =>
        new Promise((_resolve, reject) => {
          clk.setTimeout(() => {
            doubleCancelCalls += 1;
            reject(
              new ApiClientError({
                kind: ERROR_KINDS.CANCELLED,
                errorCode: 'JOB_CANCELLED',
                httpStatus: 409,
                message: 'Persistent cancel race.',
                requestId: payload.request_id,
                serverUrl,
              })
            );
          }, 50);
        }),
    });
    await h2.connect();
    const ctrl2 = new StreamPreviewController({
      engine: h2.engine,
      connectionManager: h2.connectionManager,
      mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
      nowMs: () => clock2.nowMs(),
      scheduleTimeout: (fn, ms) => clock2.setTimeout(fn, ms),
      clearTimeoutFn: (id) => clock2.clearTimeout(id),
      decodePng: h2.decodePng,
      autoStart: true,
    });
    try {
      const l2 = h2.layerStore.getActiveLayer();
      ctrl2.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
      const res2 = ctrl2.commitStrokeEnd({
        layerId: l2.id,
        tool: 'brush',
        draw: () => {
          l2.drawingCtx.fillStyle = '#8B5A2B';
          l2.drawingCtx.fillRect(0, 0, 4, 4);
          h2.layerStore.incrementEditRevision(l2.id);
        },
      });
      await clock2.drainOneShotTasks(2000);
      const out2 = await res2.promise;
      assert.equal(out2.outcome, 'cancelled');
      assert.equal(doubleCancelCalls, 2, 'Must attempt initial + at most 1 retry (no infinite loop)');
      const snap2 = ctrl2.getMetricsSnapshot();
      assert.equal(snap2.counters.pen_up_final_retries, 1);
      assert.equal(
        snap2.summary.final_frame_missing_count,
        1,
        'Honest integrity counter must report missing final frame when retry also fails'
      );
    } finally {
      ctrl2.destroy();
      h2.cleanup();
    }
  } finally {
    controller.destroy();
    harness.cleanup();
  }
});

// =============================================================================
// 3. Strict Isolation Invariants (#93 Project Switch, Layer Switch, Stop,
//    Disconnect, Manual Finish, Idle Stop Discipline)
// =============================================================================

function buildProjectFixtureForSwitch({ layerId = 'layer_01', pixelRgba, globalPrompt }) {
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
      negativePrompt: 'blurry',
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

test('4. #93 project switch (identical layer_01 + editRevision=1) produces 0 cross-project leaks & 0 auto-inference on load', async () => {
  const clock = new VirtualClock(4000);
  let resolveSlowProjectA = null;

  const harness = createStreamTestHarness({
    clock,
    customGenerate: (_url, payload) =>
      new Promise((resolve) => {
        // Deliberately ignore abort signal to test controller-side projectSwitchEpoch isolation!
        resolveSlowProjectA = () =>
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [255, 10, 10, 255]), // unmistakable Project A red
            timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 500, encode_ms: 3, total_ms: 506 },
          });
      }),
  });

  await harness.connect();

  const libraryStore = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter(),
  });
  const potionProj = await libraryStore.createProject({
    name: 'Potion',
    projectData: buildProjectFixtureForSwitch({
      layerId: 'layer_01',
      pixelRgba: [220, 40, 80, 255],
      globalPrompt: 'healing potion',
    }),
  });
  const gemProj = await libraryStore.createProject({
    name: 'Gem',
    projectData: buildProjectFixtureForSwitch({
      layerId: 'layer_01',
      pixelRgba: [40, 120, 240, 255],
      globalPrompt: 'sapphire gem',
    }),
  });

  const app = {
    engine: harness.engine,
    layerStore: harness.layerStore,
    paletteStore: harness.paletteStore,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
  };

  const coordinator = new ProjectSessionCoordinator({
    libraryStore,
    app,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
    decodePng: async (b64) => decodePngBase64ToMockImage(b64),
    autoSaveEnabled: false,
    now: () => clock.nowMs(),
  });

  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
    projectSessionCoordinator: coordinator,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    nowMs: () => clock.nowMs(),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: harness.decodePng,
    autoStart: true,
  });

  try {
    // Open Project A (Potion) -> must NOT auto-trigger inference!
    const openA = await coordinator.requestSwitchProject(potionProj.id);
    assert.equal(openA.ok, true);
    assert.equal(harness.serverCalls.generate.length, 0, 'Opening Project A must not auto-start inference');

    // Draw on Project A's layer_01 -> starts slow in-flight preview (editRevision becomes 2)
    const layerA = harness.layerStore.getLayer('layer_01');
    controller.notifyStrokeStart({ layerId: 'layer_01', tool: 'brush' });
    layerA.drawingCtx.fillStyle = '#FF0000';
    layerA.drawingCtx.fillRect(0, 0, 8, 8);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(harness.serverCalls.generate.length, 1);

    // Switch to Project B (Gem) which ALSO has `layer_01`!
    const switchB = await coordinator.requestSwitchProject(gemProj.id, { unsavedDecision: 'discard' });
    assert.equal(switchB.ok, true);
    assert.equal(harness.connectionManager.isConnected(), true, 'Shared GPU connection stays alive across project switch');
    assert.equal(harness.serverCalls.generate.length, 1, 'Switching to Project B must NOT auto-start inference');

    const layerB = harness.layerStore.getLayer('layer_01');
    assert.ok(layerB, 'Project B also uses layer_01');
    // Force Project B's layer_01 editRevision to match Project A's in-flight revision (2) to prove epoch isolation!
    layerB.editRevision = 2;

    // Now Project A's slow red preview resolves AFTER switch to Project B!
    assert.ok(resolveSlowProjectA);
    resolveSlowProjectA();
    await clock.advanceBy(100);
    await controller.waitForIdle();

    assert.equal(
      layerB.previewCanvas,
      null,
      'Project A response must NEVER leak onto Project B even with identical layer_01 & editRevision'
    );

    // Return to Main Menu -> zero inference while browsing menu
    await coordinator.returnToMenu();
    await clock.advanceBy(10_000);
    assert.equal(harness.serverCalls.generate.length, 1, 'Zero inference while in Main Menu');

    const snap = controller.getMetricsSnapshot();
    assert.equal(snap.summary.cross_layer_or_project_leak_count, 0);
    assert.equal(snap.summary.final_frame_missing_count, 0);
    assert.ok(
      snap.counters.stale_rejected_frames >= 1 || snap.counters.cancelled_frames >= 1,
      'Stale Project A request must be rejected or cancelled cleanly'
    );
  } finally {
    controller.destroy();
    coordinator.destroy();
    libraryStore.close();
    harness.cleanup();
  }
});

test('4b. Post-decode freshness gate blocks #93 project switch & superseded stroke_stream arriving mid-PNG-decode', async () => {
  const clock = new VirtualClock(4500);
  let releaseDecode = null;

  const harness = createStreamTestHarness({
    clock,
    gpuLatencyBMs: 20,
    decodeLatencyMs: 0,
  });
  await harness.connect();

  let projId = 'proj-potion';
  let projEpoch = 1;
  let holdNextDecode = true;
  const controlledDecodePng = (b64) =>
    new Promise((resolve) => {
      if (holdNextDecode) {
        holdNextDecode = false;
        releaseDecode = () => resolve(decodePngBase64ToMockImage(b64));
      } else {
        resolve(decodePngBase64ToMockImage(b64));
      }
    });

  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    getProjectContext: () => ({ projectId: projId, projectSwitchEpoch: projEpoch, view: 'editor' }),
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    nowMs: () => clock.nowMs(),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: controlledDecodePng,
    autoStart: true,
  });

  try {
    const layer = harness.layerStore.getActiveLayer();
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#FF0000';
    layer.drawingCtx.fillRect(2, 2, 8, 8);
    harness.layerStore.incrementEditRevision(layer.id);

    // Let GPU respond so controller enters async PNG decode (passing pre-decode check)
    await clock.advanceBy(30);
    assert.ok(releaseDecode, 'Response should now be paused inside async decodePng');

    // Switch project MID-DECODE (while keeping identical layer_01 & identical editRevision=1!)
    projId = 'proj-gem';
    projEpoch = 2;

    releaseDecode();
    await flushMicrotasks();
    await controller.waitForIdle();

    assert.equal(layer.previewCanvas, null, 'Post-decode gate must block cross-project leak mid-decode');
    const snap = controller.getMetricsSnapshot();
    assert.equal(snap.summary.cross_layer_or_project_leak_count, 0);
    assert.equal(snap.counters.blocked_cross_layer_or_project_leaks, 1);
    assert.equal(snap.counters.stale_rejected_frames, 1);
    assert.equal(snap.records[0].discard_reason, 'stale_project_epoch');
  } finally {
    controller.destroy();
    harness.cleanup();
  }
});

test('5. Layer switch, Stop, Disconnect, Manual Finish, and Idle Pause produce 0 leaks and stop inference immediately', async () => {
  const clock = new VirtualClock(5000);
  const pendingByRev = new Map();

  const harness = createStreamTestHarness({
    clock,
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
              image_png_base64: makeSolidPngBase64(64, 64, [240, 200, 30, 255]),
              timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 300, encode_ms: 3, total_ms: 306 },
            });
          }, 300);
          return;
        }
        const key = `${payload.layer_id}:${payload.edit_revision}:${payload.request_id}`;
        const timerId = clk.setTimeout(() => {
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'preview',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [50, 180, 220, 255]),
            timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 250, encode_ms: 3, total_ms: 256 },
          });
        }, 250);
        pendingByRev.set(key, { resolve, timerId });
        if (opts && opts.signal) {
          opts.signal.addEventListener(
            'abort',
            () => {
              clk.clearTimeout(timerId);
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

  await harness.connect();

  const manualFinish = new ManualFinishController({
    engine: harness.engine,
    layerStore: harness.layerStore,
    paletteStore: harness.paletteStore,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
    decodePng: harness.decodePng,
    createCanvas: makeMockCanvas,
  });

  const controller = new StreamPreviewController({
    engine: harness.engine,
    connectionManager: harness.connectionManager,
    generationSettings: harness.generationSettings,
    manualFinishController: manualFinish,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    nowMs: () => clock.nowMs(),
    scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock.clearTimeout(id),
    decodePng: harness.decodePng,
    autoStart: true,
  });

  try {
    // --- (a) Layer Switch isolation ---
    const l1 = harness.layerStore.getActiveLayer();
    const l2 = harness.layerStore.addLayer({ name: 'Layer 2', autoPreviewEnabled: true }).layer;
    harness.layerStore.setActiveLayer(l1.id);

    controller.notifyStrokeStart({ layerId: l1.id, tool: 'brush' });
    l1.drawingCtx.fillStyle = '#FF0000';
    l1.drawingCtx.fillRect(0, 0, 10, 10);
    harness.layerStore.incrementEditRevision(l1.id);

    // Switch to Layer 2 while Layer 1 preview is in-flight
    harness.layerStore.setActiveLayer(l2.id);
    await clock.advanceBy(400);
    assert.equal(l1.previewCanvas, null, 'Cancelled Layer 1 preview must not apply after layer switch');
    assert.equal(l2.previewCanvas, null, 'Layer 1 preview must never leak onto Layer 2');

    // Draw & finish on Layer 2 -> applies cleanly to Layer 2 only
    controller.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
    controller.commitStrokeEnd({
      layerId: l2.id,
      tool: 'brush',
      draw: () => {
        l2.drawingCtx.fillStyle = '#00FF00';
        l2.drawingCtx.fillRect(20, 20, 10, 10);
        harness.layerStore.incrementEditRevision(l2.id);
      },
    });
    await clock.drainOneShotTasks(2000);
    assert.equal(l2.previewRevision, 1);
    assert.equal(l1.previewCanvas, null);

    // --- (b) Idle Pause Discipline (user stops drawing -> zero extra inference for 60s!) ---
    const callsAfterPenUp = harness.serverCalls.generate.length;
    await clock.advanceBy(60_000);
    assert.equal(
      harness.serverCalls.generate.length,
      callsAfterPenUp,
      'Controller must send ZERO inference requests once user stops drawing'
    );

    // --- (c) Explicit Stop Generation ---
    controller.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
    l2.drawingCtx.fillStyle = '#0000FF';
    l2.drawingCtx.fillRect(30, 30, 6, 6);
    harness.layerStore.incrementEditRevision(l2.id);
    await harness.connectionManager.stopGeneration();
    const callsAfterStop = harness.serverCalls.generate.length;
    await clock.advanceBy(30_000);
    assert.equal(
      harness.serverCalls.generate.length,
      callsAfterStop,
      'Stopped generation must never resurrect'
    );

    // --- (d) Manual Finish suppression + commit isolation ---
    controller.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
    l2.drawingCtx.fillStyle = '#AA44FF';
    l2.drawingCtx.fillRect(34, 34, 6, 6);
    harness.layerStore.incrementEditRevision(l2.id);

    const finishPromise = manualFinish.generateFinish({ layerId: l2.id });
    // While manual finish is running, stream preview must be suppressed
    const callsDuringFinish = harness.serverCalls.generate.length;
    controller.notifyStrokeMove({ layerId: l2.id, editRevision: l2.editRevision });
    assert.equal(
      harness.serverCalls.generate.length,
      callsDuringFinish,
      'Stream preview must be suppressed while Manual Finish is generating'
    );
    await clock.drainOneShotTasks(2000);
    const finishRes = await finishPromise;
    assert.equal(finishRes.status, 'ready');

    const confirmRes = manualFinish.confirmCandidate();
    assert.equal(confirmRes.ok, true);
    const callsAfterCommit = harness.serverCalls.generate.length;
    await clock.advanceBy(10_000);
    assert.equal(
      harness.serverCalls.generate.length,
      callsAfterCommit,
      'Committed manual finish must stay clean without auto-resurrecting old previews'
    );

    // --- (e) Disconnect isolation ---
    controller.notifyStrokeStart({ layerId: l2.id, tool: 'brush' });
    l2.drawingCtx.fillStyle = '#FFFFFF';
    l2.drawingCtx.fillRect(40, 40, 4, 4);
    harness.layerStore.incrementEditRevision(l2.id);
    harness.connectionManager.disconnect();
    const callsAfterDisconnect = harness.serverCalls.generate.length;
    l2.drawingCtx.fillRect(44, 44, 4, 4);
    harness.layerStore.incrementEditRevision(l2.id);
    await clock.advanceBy(10_000);
    assert.equal(
      harness.serverCalls.generate.length,
      callsAfterDisconnect,
      'Zero inference requests while disconnected'
    );

    // --- (f) Settings version change triggers fresh preview once reconnected ---
    await harness.connect();
    const prevSettingsVer = controller.settingsVersion;
    harness.paletteStore.setGlobalPrompt('vivid watercolor fantasy prop');
    assert.equal(controller.settingsVersion, prevSettingsVer + 1);
    await clock.drainOneShotTasks(2000);
    await controller.waitForIdle();
    assert.ok(harness.serverCalls.generate.length > callsAfterDisconnect);

    const snap = controller.getMetricsSnapshot();
    assert.equal(snap.summary.cross_layer_or_project_leak_count, 0);
    assert.equal(snap.summary.final_frame_missing_count, 0);
  } finally {
    controller.destroy();
    manualFinish.destroy();
    harness.cleanup();
  }
});

// =============================================================================
// 4. Condition C -> B Automatic Fallback (Capabilities + Conditioning Matrix)
// =============================================================================

test('6. Condition C cleanly falls back to Condition B when /capabilities or conditioning is incompatible', async () => {
  // Unit check of exported pure helper
  assert.equal(normalizePreviewMode('A'), STREAM_PREVIEW_MODES.POLL_5S);
  assert.equal(normalizePreviewMode('B'), STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
  assert.equal(normalizePreviewMode('C'), STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
  assert.throws(() => normalizePreviewMode('invalid_mode'), TypeError);

  const noSd = evaluateStreamDiffusionCompatibility({ modes: { preview: { supported: true } } }, {});
  assert.equal(noSd.supported, false);
  assert.equal(noSd.effectiveMode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
  assert.equal(noSd.fallbackReason, 'capability_unsupported');

  // Case A: Server does NOT advertise StreamDiffusion in /capabilities
  const clock1 = new VirtualClock(6000);
  const harnessNoSd = createStreamTestHarness({
    clock: clock1,
    capabilities: {
      modes: { preview: { supported: true, defaults: { steps: 4, strength: 0.55 } } },
      resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
      reference_image: { supported: true },
      features: { cancellation: true },
    },
  });
  await harnessNoSd.connect();
  const ctrlNoSd = new StreamPreviewController({
    engine: harnessNoSd.engine,
    connectionManager: harnessNoSd.connectionManager,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    nowMs: () => clock1.nowMs(),
    scheduleTimeout: (fn, ms) => clock1.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock1.clearTimeout(id),
    decodePng: harnessNoSd.decodePng,
    autoStart: true,
  });

  const fallbackEvents = [];
  ctrlNoSd.on('stream:fallback', (ev) => fallbackEvents.push(ev));

  try {
    const layer = harnessNoSd.layerStore.getActiveLayer();
    ctrlNoSd.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#8B5A2B';
    layer.drawingCtx.fillRect(4, 4, 12, 12);
    harnessNoSd.layerStore.incrementEditRevision(layer.id);
    await clock1.drainOneShotTasks(2000);

    assert.equal(fallbackEvents.length, 1);
    assert.equal(fallbackEvents[0].effectiveMode, STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    assert.equal(fallbackEvents[0].fallbackReason, 'capability_unsupported');
    // Payload sent to unsupported server must NOT contain unknown top-level stream_mode/phase keys
    const sentPayload = harnessNoSd.serverCalls.generate[0].payload;
    assert.equal('stream_mode' in sentPayload, false);
    assert.equal('phase' in sentPayload, false);
    assert.equal(ctrlNoSd.getMetricsSnapshot().counters.fallback_to_b, 1);
  } finally {
    ctrlNoSd.destroy();
    harnessNoSd.cleanup();
  }

  // Case B: Server supports single-material StreamDiffusion ONLY (multi-material & reference fall back to B)
  const clock2 = new VirtualClock(7000);
  const harnessCond = createStreamTestHarness({
    clock: clock2,
    capabilities: {
      modes: { preview: { supported: true, defaults: { steps: 4, strength: 0.55 } } },
      resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
      reference_image: { supported: true, per_material_supported: true },
      features: { stream_diffusion: true, supports_per_material_reference: true },
      stream_diffusion: {
        supported: true,
        supports_multi_material: false,
        supports_reference_image: false,
        supports_per_material_reference: false,
        supports_negative_prompt: false,
        accepts_stream_tags: true,
      },
    },
  });
  await harnessCond.connect();
  const ctrlCond = new StreamPreviewController({
    engine: harnessCond.engine,
    connectionManager: harnessCond.connectionManager,
    mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
    nowMs: () => clock2.nowMs(),
    scheduleTimeout: (fn, ms) => clock2.setTimeout(fn, ms),
    clearTimeoutFn: (id) => clock2.clearTimeout(id),
    decodePng: harnessCond.decodePng,
    autoStart: true,
  });

  try {
    const layer = harnessCond.layerStore.getActiveLayer();
    const mats = harnessCond.paletteStore.getMaterials();
    assert.ok(mats.length >= 2);

    // 1) Single material, no reference, no negative prompt -> Condition C ACTIVE!
    layer.semanticMask.set(2, 2, mats[0].maskIndex);
    assert.equal(ctrlCond.getCompatibility(layer).compatible, true);
    assert.equal(ctrlCond.getEffectiveMode(layer), STREAM_PREVIEW_MODES.STREAM_DIFFUSION);

    ctrlCond.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#8B5A2B';
    layer.drawingCtx.fillRect(2, 2, 4, 4);
    harnessCond.layerStore.incrementEditRevision(layer.id);
    await clock2.drainOneShotTasks(2000);
    assert.equal(harnessCond.serverCalls.generate[0].payload.stream_mode, STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    assert.equal(harnessCond.serverCalls.generate[0].payload.phase, STREAM_PHASES.STROKE_STREAM);

    // 2) Add 2nd material -> automatic fallback to Condition B (multi_material_unsupported)
    layer.semanticMask.set(10, 10, mats[1].maskIndex);
    const compatMulti = ctrlCond.getCompatibility(layer);
    assert.equal(compatMulti.compatible, false);
    assert.equal(compatMulti.fallbackReason, 'multi_material_unsupported');

    layer.drawingCtx.fillStyle = '#B0B8C1';
    layer.drawingCtx.fillRect(10, 10, 4, 4);
    harnessCond.layerStore.incrementEditRevision(layer.id);
    await clock2.drainOneShotTasks(2000);
    assert.equal('stream_mode' in harnessCond.serverCalls.generate[1].payload, false);

    // 3) Remove 2nd material, add global reference image -> fallback (reference_image_unsupported)
    layer.semanticMask.set(10, 10, 0);
    harnessCond.paletteStore.setReferenceImage({
      image_png_base64: makeSolidPngBase64(64, 64, [200, 150, 100, 255]),
      mode: 'style',
      weight: 0.6,
    });
    assert.equal(ctrlCond.getCompatibility(layer).fallbackReason, 'reference_image_unsupported');

    // 4) Clear global reference, add legacy per-material reference -> stays compatible with Condition C (Issue #156)
    harnessCond.paletteStore.setReferenceImage(null);
    harnessCond.paletteStore.setMaterialReference(mats[0].id, {
      image_png_base64: makeSolidPngBase64(64, 64, [150, 100, 60, 255]),
      mode: 'texture',
      weight: 0.7,
    });
    const compatLegacyMatRef = ctrlCond.getCompatibility(layer);
    assert.equal(compatLegacyMatRef.compatible, true);
    assert.equal(compatLegacyMatRef.fallbackReason, null);
    assert.equal(ctrlCond.getEffectiveMode(layer), STREAM_PREVIEW_MODES.STREAM_DIFFUSION);

    // 5) Clear legacy per-material reference, set negative prompt -> fallback (negative_prompt_unsupported)
    harnessCond.paletteStore.clearMaterialReference(mats[0].id);
    harnessCond.paletteStore.setNegativePrompt('blurry, watermark');
    assert.equal(ctrlCond.getCompatibility(layer).fallbackReason, 'negative_prompt_unsupported');

    // 6) Clear negative prompt -> Condition C active again!
    harnessCond.paletteStore.setNegativePrompt('');
    assert.equal(ctrlCond.getCompatibility(layer).compatible, true);
  } finally {
    ctrlCond.destroy();
    harnessCond.cleanup();
  }
});

// =============================================================================
// 5. Live Local `server.gpu_server --backend stub` End-to-End Integration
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
      // Server still starting
    }
    await new Promise((r) => setTimeout(r, 100));
  }
  throw new Error(`Timed out waiting for gpu_server stub at ${baseUrl}`);
}

test('7. Live HTTP integration against real `python3 -B -m server.gpu_server --backend stub` (Condition B & C->B fallback)', async () => {
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const proc = spawn(
    'python3',
    ['-B', '-m', 'server.gpu_server', '--host', '127.0.0.1', '--port', String(port), '--backend', 'stub', '--quiet'],
    { cwd: REPO_ROOT, stdio: ['ignore', 'pipe', 'pipe'] }
  );

  const liveRequests = [];
  const wrappedFetch = async (url, init) => {
    const res = await fetch(url, init);
    if (String(url).endsWith('/generate')) {
      const reqBody = JSON.parse(init.body);
      const text = await res.clone().text();
      liveRequests.push({ status: res.status, req: reqBody, res: JSON.parse(text) });
    }
    return res;
  };

  const layerStore = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  layerStore.setLayerAutoPreview(layerStore.activeLayerId, true);
  const paletteStore = new PaletteStore();
  layerStore.setPaletteStore(paletteStore);

  const engine = {
    layerStore,
    paletteStore,
    applyLayerPreview(layerId, rev, source, meta) {
      return layerStore.applyPreview(layerId, rev, source, meta);
    },
    clearAllPreviews() {
      return layerStore.clearAllPreviews();
    },
    setOverlayRenderer() {},
    scheduleRender() {},
    render() {},
    getState() { return { isDrawing: false }; },
    on() { return () => {}; },
  };

  const generationSettings = new GenerationSettingsStore();
  const conn = new ConnectionManager({
    engine,
    layerStore,
    paletteStore,
    generationSettings,
    fetchImpl: wrappedFetch,
    storage: null,
    decodePngToCanvas: async (b64) => {
      const img = decodePngBase64ToMockImage(b64);
      const c = makeMockCanvas(img.width, img.height);
      c._rgba.set(img._rgba);
      return c;
    },
  });

  const controller = new StreamPreviewController({
    engine,
    layerStore,
    paletteStore,
    connectionManager: conn,
    generationSettings,
    mode: STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL,
    decodePng: async (b64) => decodePngBase64ToMockImage(b64),
    autoStart: true,
  });

  try {
    await waitForServerReady(baseUrl);
    const srv = conn.registerServer({ name: 'Live GPU Stub', url: baseUrl, kindHint: 'gpu', select: true });
    await conn.selectServer(srv.id);
    const cRes = await conn.connect();
    assert.equal(cRes.ok, true);

    const layer = layerStore.getActiveLayer();
    paletteStore.setGlobalPrompt('stylized wooden handle with brushed metal guard');

    // Replay strokes in Condition B against live gpu_server --backend stub
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#8B5A2B';
    layer.drawingCtx.fillRect(10, 14, 18, 36);
    layerStore.incrementEditRevision(layer.id);

    // Wait briefly so first during-stroke frame finishes on stub, then draw final thin highlight & pen-up
    await controller.waitForIdle();
    const endRes = controller.commitStrokeEnd({
      layerId: layer.id,
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#E6ECF2';
        layer.drawingCtx.fillRect(28, 16, 2, 12);
        layerStore.incrementEditRevision(layer.id);
      },
    });
    assert.equal(endRes.dispatched, true);
    await controller.waitForIdle();

    assert.equal(layer.editRevision, 2);
    assert.equal(layer.previewRevision, 2);
    assert.ok(layer.previewCanvas, 'Live stub preview must populate display-only previewCanvas');

    // Verify Condition C automatically falls back cleanly to B against live stub (zero HTTP 422!)
    controller.setMode(STREAM_PREVIEW_MODES.STREAM_DIFFUSION);
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    layer.drawingCtx.fillStyle = '#FFFFFF';
    layer.drawingCtx.fillRect(30, 18, 2, 2);
    layerStore.incrementEditRevision(layer.id);
    await controller.waitForIdle();
    controller.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
    await controller.waitForIdle();

    // Rapid multi-stroke burst + immediate pen_up_final supersede against live stub
    controller.setMode(STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL);
    controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
    for (let k = 0; k < 3; k += 1) {
      layer.drawingCtx.fillStyle = '#D97706';
      layer.drawingCtx.fillRect(12 + k * 2, 20, 2, 2);
      layerStore.incrementEditRevision(layer.id);
    }
    controller.commitStrokeEnd({
      layerId: layer.id,
      tool: 'brush',
      draw: () => {
        layer.drawingCtx.fillStyle = '#FEF08A';
        layer.drawingCtx.fillRect(20, 20, 2, 2);
        layerStore.incrementEditRevision(layer.id);
      },
    });
    await controller.waitForIdle();
    assert.equal(layer.previewRevision, layer.editRevision, 'Rapid burst must end with exact final revision displayed');

    const completedLive = liveRequests.filter((item) => item.status === 200);
    const badSchemaLive = liveRequests.filter((item) => item.status === 422 || item.status === 400);
    assert.equal(badSchemaLive.length, 0, `Expected 0 HTTP 400/422 errors against live stub, got ${badSchemaLive.length}`);
    assert.ok(completedLive.length >= 4, `Expected >= 4 HTTP 200 live stub responses, got ${completedLive.length}`);
    for (const item of completedLive) {
      assert.equal(item.res.request_id, item.req.request_id);
    }

    const snap = controller.getMetricsSnapshot();
    assert.equal(snap.summary.final_frame_missing_count, 0);
    assert.equal(snap.summary.cross_layer_or_project_leak_count, 0);
    assert.ok(snap.counters.fallback_to_b >= 1, 'Condition C must fall back cleanly on stub server');
    assert.ok(snap.summary.edit_to_send_ms.median >= 0);
    assert.ok(snap.summary.edit_to_display_ms.median >= snap.summary.send_to_display_ms.median);
    assert.ok(snap.summary.pen_up_to_final_ms.median >= 0);
    assert.ok(controller.formatMetricsMarkdown().includes('Stream Preview Telemetry'));
  } finally {
    controller.destroy();
    conn.destroy();
    generationSettings.destroy();
    proc.kill('SIGTERM');
    await new Promise((resolve) => proc.once('exit', resolve));
  }
});

// =============================================================================
// 6. Lifecycle Gating: autoStart: false and stop() / start() in Modes B & C
// =============================================================================

test('8. autoStart: false and stop() strictly halt Modes B & C dispatches until start() resumes cleanly', async () => {
  for (const mode of [STREAM_PREVIEW_MODES.LOW_LATENCY_SDXL, STREAM_PREVIEW_MODES.STREAM_DIFFUSION]) {
    const clock = new VirtualClock(8000);
    const harness = createStreamTestHarness({ clock, gpuLatencyBMs: 60, gpuLatencyCMs: 30, decodeLatencyMs: 5 });
    await harness.connect();

    const controller = new StreamPreviewController({
      engine: harness.engine,
      connectionManager: harness.connectionManager,
      generationSettings: harness.generationSettings,
      mode,
      nowMs: () => clock.nowMs(),
      scheduleInterval: (fn, ms) => clock.setInterval(fn, ms),
      clearIntervalFn: (id) => clock.clearInterval(id),
      scheduleTimeout: (fn, ms) => clock.setTimeout(fn, ms),
      clearTimeoutFn: (id) => clock.clearTimeout(id),
      decodePng: harness.decodePng,
      autoStart: false,
    });

    try {
      const layer = harness.layerStore.getActiveLayer();
      assert.equal(controller.isRunning(), false);

      // With autoStart: false -> strokes, revisions, pen-up, settings edits, and pause/resume send 0 dispatches
      controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
      layer.drawingCtx.fillStyle = '#8B5A2B';
      layer.drawingCtx.fillRect(4, 4, 8, 8);
      harness.layerStore.incrementEditRevision(layer.id);
      const endWhileStopped = controller.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
      assert.equal(endWhileStopped.dispatched, false);
      assert.equal(endWhileStopped.reason, 'stopped');

      harness.paletteStore.setGlobalPrompt('prompt edit while stopped');
      harness.connectionManager.setAutoPreviewPaused(true);
      harness.connectionManager.setAutoPreviewPaused(false);
      await clock.advanceBy(2000);
      assert.equal(
        harness.serverCalls.generate.length,
        0,
        `${mode}: autoStart:false must send 0 automatic dispatches`
      );

      // Explicit manual tick() still works when stopped (parity with AutoPreviewScheduler)
      const manualTick = controller.tick({ reason: 'manual_probe' });
      assert.equal(manualTick.dispatched.length, 1);
      await clock.drainOneShotTasks(1000);
      await controller.waitForIdle();
      assert.equal(harness.serverCalls.generate.length, 1);

      // start() resumes automatic continuous & pen-up dispatches cleanly
      assert.equal(controller.start(), true);
      assert.equal(controller.isRunning(), true);
      controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
      controller.commitStrokeEnd({
        layerId: layer.id,
        tool: 'brush',
        draw: () => {
          layer.drawingCtx.fillStyle = '#B0B8C1';
          layer.drawingCtx.fillRect(14, 4, 8, 8);
          harness.layerStore.incrementEditRevision(layer.id);
        },
      });
      await clock.drainOneShotTasks(1000);
      await controller.waitForIdle();
      assert.equal(harness.serverCalls.generate.length, 2);
      assert.equal(layer.previewRevision, layer.editRevision);

      // stop() immediately halts subsequent strokes, settings changes, and resume events
      assert.equal(controller.stop(), true);
      assert.equal(controller.isRunning(), false);
      controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
      layer.drawingCtx.fillStyle = '#FFFFFF';
      layer.drawingCtx.fillRect(24, 4, 4, 4);
      harness.layerStore.incrementEditRevision(layer.id);
      const endAfterStop = controller.notifyStrokeEnd({ layerId: layer.id, tool: 'brush' });
      assert.equal(endAfterStop.dispatched, false);
      assert.equal(endAfterStop.reason, 'stopped');

      harness.paletteStore.setGlobalPrompt('second prompt edit after stop');
      harness.connectionManager.setAutoPreviewPaused(true);
      harness.connectionManager.setAutoPreviewPaused(false);
      await clock.advanceBy(5000);
      assert.equal(
        harness.serverCalls.generate.length,
        2,
        `${mode}: stop() must strictly halt all automatic dispatches`
      );

      // start() again resumes cleanly on next edit
      assert.equal(controller.start(), true);
      controller.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
      controller.commitStrokeEnd({
        layerId: layer.id,
        tool: 'brush',
        draw: () => {
          layer.drawingCtx.fillStyle = '#10B981';
          layer.drawingCtx.fillRect(30, 4, 6, 6);
          harness.layerStore.incrementEditRevision(layer.id);
        },
      });
      await clock.drainOneShotTasks(1000);
      await controller.waitForIdle();
      assert.equal(harness.serverCalls.generate.length, 3);
      assert.equal(layer.previewRevision, layer.editRevision);
      assert.equal(controller.getMetricsSnapshot().summary.final_frame_missing_count, 0);
    } finally {
      controller.destroy();
      harness.cleanup();
    }
  }
});

// =============================================================================
// 7. Zero Japanese Strings Static Audit
// =============================================================================

test('9. web/src/editor/streamPreviewController.js contains 0 Japanese runtime strings', () => {
  const src = fs.readFileSync(CONTROLLER_SOURCE_PATH, 'utf8');
  const jpPattern = /[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]/g;
  const matches = src.match(jpPattern);
  assert.equal(
    matches,
    null,
    `Expected 0 Japanese characters in streamPreviewController.js, found: ${JSON.stringify(matches)}`
  );
});
