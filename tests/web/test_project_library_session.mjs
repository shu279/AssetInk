/**
 * Comprehensive Node.js test suite for Issue #93:
 * - `web/src/storage/projectLibraryStore.js`
 * - `web/src/editor/projectSessionCoordinator.js`
 *
 * Covers:
 * 1. CRUD persistence across simulated browser restarts + IndexedDB adapter & atomic write rollback
 * 2. Strict security invariant (zero GPU server URLs, auth/session tokens, or credentials stored)
 * 3. `.assetink.json` import/export interop & delete confirmation metadata
 * 4. Shared GPU session preservation across `Potion -> Menu -> Potion` AND `Potion -> Menu -> Gem`
 *    (0 disconnect, 0 stop, 0 start/restart, 0 reconnect, 0 auto-inference on menu/load)
 * 5. Cross-project stale response guard when two projects share identical `layer-1` ID & revision
 * 6. Unsaved changes dialog flows (`save` / `discard` / `cancel`), corrupt project rollback,
 *    and return-to-editor preserving unsaved drawing
 * 7. Auto-save from first edit (debounced), unconfirmed preview/candidate exclusion, simulated
 *    browser restart resume without manual save/download
 * 8. Last-stroke flush on `returnToMenu()` & `requestSwitchProject(...)` (`Potion -> Menu -> Gem -> Potion`)
 *    with thumbnail + `updatedAt` updates & mid-write stroke coalescing
 * 9. Auto-save failure protection (`QuotaExceededError`): never reports `"saved"`, preserves prior
 *    stored snapshot + live editor artwork, supports `retryAutoSave()` & backup `.assetink.json` export
 * 10. Menu & Editor idle-timer distinction (neither health polling nor auto-save ticks extend 30-min
 *     idle deadline), manual stop & auto-stop synced across both views without auto-restarting GPU,
 *     and 100% offline operation with zero GPU calls
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';

import { LayerStore } from '../../web/src/canvas/layerStore.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { ConnectionManager, CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';
import { GenerationSettingsStore } from '../../web/src/editor/generationSettingsStore.js';
import { AutoPreviewScheduler } from '../../web/src/editor/autoPreviewScheduler.js';
import { ManualFinishController } from '../../web/src/editor/manualFinishController.js';
import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  validateAndParseProject,
} from '../../web/src/storage/projectFormat.js';
import {
  ProjectLibraryStore,
  ProjectLibraryError,
  createMemoryProjectLibraryAdapter,
  createIndexedDbProjectLibraryAdapter,
  inspectForForbiddenSecrets,
  importProjectFileJson,
  exportProjectFileJson,
} from '../../web/src/storage/projectLibraryStore.js';
import {
  ProjectSessionCoordinator,
  WORKSPACE_VIEWS,
  UNSAVED_DECISIONS,
  SAVE_STATUSES,
  DEFAULT_IDLE_TIMEOUT_MS,
} from '../../web/src/editor/projectSessionCoordinator.js';

// Polyfill ImageData for headless Node.js execution when SemanticMaskBuffer exports PNG masks.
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
  const clean = b64.startsWith('data:image/png;base64,') ? b64.slice('data:image/png;base64,'.length) : b64;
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
  const joined = Buffer.concat(idats);
  const inflated = zlib.inflateSync(joined);
  const stride = width * 4;
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    rgba.set(inflated.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y * stride);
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
          canvas._rgba[i] = r;
          canvas._rgba[i + 1] = g;
          canvas._rgba[i + 2] = b;
          canvas._rgba[i + 3] = a;
        }
      }
    },
    drawImage(src) {
      if (!src || !src._rgba) return;
      const len = Math.min(canvas._rgba.length, src._rgba.length);
      if (this.globalCompositeOperation === 'source-over') {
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

function getImagePixel(img, x, y) {
  const i = (y * img.width + x) * 4;
  return [img._rgba[i], img._rgba[i + 1], img._rgba[i + 2], img._rgba[i + 3]];
}

function buildValidProjectFixture({
  width = 64,
  height = 64,
  layerId = 'layer-1',
  layerName = 'Layer 1',
  editRevision = 1,
  pixelRgba = [200, 40, 40, 255],
  globalPrompt = 'stylized game prop',
  negativePrompt = 'blurry',
  referenceImage = null,
  extraLayers = [],
} = {}) {
  const drawingPng = makeSolidPngBase64(width, height, pixelRgba);
  const committedPng = makeSolidPngBase64(width, height, [0, 0, 0, 0]);
  const mask = new SemanticMaskBuffer(width, height);
  for (let y = 0; y < 8; y += 1) {
    for (let x = 0; x < 8; x += 1) {
      mask.set(x, y, 1);
    }
  }

  const layers = [
    {
      layer_id: layerId,
      name: layerName,
      visible: true,
      opacity: 1.0,
      auto_preview_enabled: true,
      edit_revision: editRevision,
      drawing_png_base64: drawingPng,
      committed_png_base64: committedPng,
      semantic_mask_u16_base64: mask.toBase64(),
    },
    ...extraLayers,
  ];

  return {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: '2026-06-01T00:00:00.000Z',
    canvas: { width, height },
    active_layer_id: layers[0].layer_id,
    layer_seq: layers.length,
    layers,
    region_mask_png_base64: null,
    palette: {
      version: 1,
      idSeq: 1,
      maskIndexSeq: 1,
      globalPrompt,
      negativePrompt,
      referenceImage,
      activeMaterialId: 'mat_glass',
      materials: [
        {
          id: 'mat_glass',
          maskIndex: 1,
          name: 'Glass',
          prompt: 'translucent glossy glass',
          color: '#3B82F6',
          palette_colors: ['#3B82F6', '#93C5FD'],
          opacity: 0.9,
        },
      ],
    },
    settings: {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      generation_strength: 0.65,
      show_previews: true,
      show_semantic_overlay: false,
      brush: {
        size: 12,
        opacity: 1.0,
        color: '#3B82F6',
        pressure_affects_size: false,
      },
    },
  };
}

/**
 * Create a lightweight live AssetInk app harness with real LayerStore, PaletteStore,
 * ConnectionManager, AutoPreviewScheduler, and ManualFinishController for headless Node tests.
 */
function createLiveAppHarness({ apiClient = null, generateHandler = null } = {}) {
  const layerStore = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  const paletteStore = new PaletteStore();
  layerStore.setPaletteStore(paletteStore);

  const listeners = new Map();
  const overlays = new Map();
  const history = {
    entries: [],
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
    brushColor: '#3B82F6',
    pressureAffectsSize: false,
    interruptActiveStroke() {},
    newDocument(w, h) {
      layerStore.resetDocument(w, h);
      history.clear();
    },
    setShowPreviews(v) {
      this.showPreviews = Boolean(v);
    },
    setShowSemanticOverlay(v) {
      this.showSemanticOverlay = Boolean(v);
    },
    setBrushSize(v) {
      this.brushSize = v;
    },
    setBrushOpacity(v) {
      this.brushOpacity = v;
    },
    setBrushColor(v) {
      this.brushColor = v;
    },
    setPressureAffectsSize(v) {
      this.pressureAffectsSize = Boolean(v);
    },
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
    setOverlayRenderer(id, fn) {
      if (fn) overlays.set(id, fn);
      else overlays.delete(id);
    },
    scheduleRender() {},
    render() {},
    getState() {
      return { isDrawing: false };
    },
    on(evt, fn) {
      if (!listeners.has(evt)) listeners.set(evt, new Set());
      listeners.get(evt).add(fn);
      return () => listeners.get(evt)?.delete(fn);
    },
    _emit(evt, payload) {
      for (const fn of listeners.get(evt) || []) fn(payload);
    },
  };

  const apiCalls = {
    checkHealth: 0,
    getCapabilities: 0,
    generate: [],
    cancelJob: [],
  };

  const defaultApiClient = apiClient || {
    async checkHealth() {
      apiCalls.checkHealth += 1;
      return {
        status: 'ready',
        data: { server_kind: 'gpu', status: 'ready', gpu: { available: true, device_name: 'NVIDIA A100' } },
      };
    },
    async getCapabilities() {
      apiCalls.getCapabilities += 1;
      return { data: { reference_image: { supported: true } } };
    },
    async generate(serverUrl, payload, opts) {
      apiCalls.generate.push({ serverUrl, payload, opts });
      if (generateHandler) {
        return generateHandler(serverUrl, payload, opts);
      }
      return {
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode || 'preview',
        width: layerStore.width,
        height: layerStore.height,
        image_png_base64: makeSolidPngBase64(layerStore.width, layerStore.height, [10, 220, 120, 255]),
        timings: { total_ms: 42, gpu_ms: 25 },
      };
    },
    async cancelJob(serverUrl, requestId) {
      apiCalls.cancelJob.push({ serverUrl, requestId });
      return { cancelled: true, alreadyFinished: false, notFound: false, previousState: 'running' };
    },
  };

  const generationSettings = new GenerationSettingsStore();

  const connectionManager = new ConnectionManager({
    engine,
    layerStore,
    generationSettings,
    apiClient: defaultApiClient,
    storage: null,
    decodePngToCanvas: async (b64) => {
      const img = decodePngBase64ToMockImage(b64);
      const c = makeMockCanvas(img.width, img.height);
      c._rgba.set(img._rgba);
      return c;
    },
  });

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    decodePng: async (b64) => decodePngBase64ToMockImage(b64),
    autoStart: false,
  });

  const manualFinish = new ManualFinishController({
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    decodePng: async (b64) => decodePngBase64ToMockImage(b64),
    createCanvas: makeMockCanvas,
  });

  const app = {
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    autoPreview,
    manualFinish,
  };

  return {
    app,
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    autoPreview,
    manualFinish,
    apiCalls,
    decodePng: async (b64) => decodePngBase64ToMockImage(b64),
    cleanup() {
      manualFinish.destroy();
      autoPreview.destroy();
      connectionManager.destroy();
      generationSettings.destroy();
    },
  };
}

function createFakeTimerHarness() {
  let seq = 0;
  const pending = new Map();
  return {
    scheduleTimeout(fn, ms) {
      seq += 1;
      const id = seq;
      pending.set(id, { fn, ms });
      return id;
    },
    clearTimeoutFn(id) {
      pending.delete(id);
    },
    get pendingCount() {
      return pending.size;
    },
    async runAll() {
      const entries = Array.from(pending.entries());
      pending.clear();
      for (const [, item] of entries) {
        item.fn();
      }
      await new Promise((r) => setImmediate(r));
      await new Promise((r) => setImmediate(r));
    },
  };
}

/**
 * Create a faithful fake IndexedDB implementation to test `createIndexedDbProjectLibraryAdapter`
 * including `onupgradeneeded`, atomic transaction abort on QuotaExceededError, and persistence.
 */
function createFakeIndexedDb({ failNextPutError = null } = {}) {
  const databases = new Map();
  let nextPutError = failNextPutError;

  function schedule(fn) {
    queueMicrotask(fn);
  }

  return {
    setNextPutError(err) {
      nextPutError = err;
    },
    open(dbName) {
      const req = { result: null, error: null, onupgradeneeded: null, onsuccess: null, onerror: null };
      schedule(() => {
        let dbData = databases.get(dbName);
        const isNew = !dbData;
        if (isNew) {
          dbData = new Map();
          databases.set(dbName, dbData);
        }

        const db = {
          objectStoreNames: {
            contains(name) {
              return dbData.has(name);
            },
          },
          createObjectStore(name) {
            const storeMap = new Map();
            dbData.set(name, storeMap);
            return { createIndex() {} };
          },
          transaction(storeName) {
            const storeMap = dbData.get(storeName);
            const tx = { error: null, oncomplete: null, onerror: null, onabort: null, abort() {} };
            let failed = false;
            const finishTx = () => {
              schedule(() => {
                if (failed) tx.onerror?.();
                else tx.oncomplete?.();
              });
            };
            tx.objectStore = () => ({
              getAll() {
                const r = { result: null, onsuccess: null, onerror: null };
                schedule(() => {
                  r.result = Array.from(storeMap.values()).map((v) => JSON.parse(v));
                  r.onsuccess?.();
                  finishTx();
                });
                return r;
              },
              get(id) {
                const r = { result: null, onsuccess: null, onerror: null };
                schedule(() => {
                  r.result = storeMap.has(id) ? JSON.parse(storeMap.get(id)) : undefined;
                  r.onsuccess?.();
                  finishTx();
                });
                return r;
              },
              put(record) {
                const r = { result: null, onsuccess: null, onerror: null };
                schedule(() => {
                  if (nextPutError) {
                    const err = nextPutError;
                    nextPutError = null;
                    failed = true;
                    tx.error = err;
                    r.onerror?.();
                    finishTx();
                    return;
                  }
                  storeMap.set(record.id, JSON.stringify(record));
                  r.result = record.id;
                  r.onsuccess?.();
                  finishTx();
                });
                return r;
              },
              delete(id) {
                const r = { result: undefined, onsuccess: null, onerror: null };
                schedule(() => {
                  storeMap.delete(id);
                  r.onsuccess?.();
                  finishTx();
                });
                return r;
              },
              clear() {
                const r = { result: undefined, onsuccess: null, onerror: null };
                schedule(() => {
                  storeMap.clear();
                  r.onsuccess?.();
                  finishTx();
                });
                return r;
              },
            });
            return tx;
          },
          close() {},
        };

        req.result = db;
        if (isNew) req.onupgradeneeded?.();
        req.onsuccess?.();
      });
      return req;
    },
  };
}

// =============================================================================
// 1. ProjectLibraryStore CRUD, Simulated Browser Restart & IndexedDB Tests
// =============================================================================

test('ProjectLibraryStore: CRUD, newest-first sorting, isolation, and simulated browser restart', async () => {
  const backingMap = new Map();
  let tickMs = Date.parse('2026-06-01T10:00:00.000Z');
  const clock = () => {
    tickMs += 60_000;
    return new Date(tickMs);
  };

  const thumbPotion = `data:image/png;base64,${makeSolidPngBase64(8, 8, [220, 40, 80, 255])}`;
  const thumbGem = `data:image/png;base64,${makeSolidPngBase64(8, 8, [40, 120, 240, 255])}`;

  const store1 = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
    now: clock,
  });

  const potion = await store1.createProject({
    name: 'Potion',
    projectData: buildValidProjectFixture({ pixelRgba: [220, 40, 80, 255], globalPrompt: 'healing potion' }),
    thumbnailDataUrl: thumbPotion,
  });

  const gem = await store1.createProject({
    name: 'Gem',
    projectData: buildValidProjectFixture({ width: 128, height: 64, pixelRgba: [40, 120, 240, 255], globalPrompt: 'sapphire gem' }),
    thumbnailDataUrl: thumbGem,
  });

  let list = await store1.listProjects();
  assert.deepEqual(list.map((p) => p.name), ['Gem', 'Potion']);
  assert.equal(list[0].width, 128);
  assert.equal(list[0].height, 64);
  assert.equal(list[0].thumbnailDataUrl, thumbGem);
  assert.equal(list[1].layerCount, 1);

  const updatedPotion = await store1.saveProject(potion.id, {
    projectData: buildValidProjectFixture({ pixelRgba: [250, 90, 90, 255], globalPrompt: 'healing potion v2' }),
  });
  assert.equal(updatedPotion.createdAt, potion.createdAt);
  assert.notEqual(updatedPotion.updatedAt, potion.updatedAt);

  // Simulate full browser restart: discard store1, mount fresh adapter & store on same backingMap
  store1.close();
  const store2 = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
    now: clock,
  });

  list = await store2.listProjects();
  assert.deepEqual(list.map((p) => p.name), ['Potion', 'Gem']);

  const reloadedPotion = await store2.getProject(potion.id);
  assert.equal(reloadedPotion.project.palette.globalPrompt, 'healing potion v2');
  assert.equal(reloadedPotion.thumbnailDataUrl, thumbPotion);

  // Rename Gem only -> Potion stays untouched
  await assert.rejects(() => store2.renameProject(gem.id, '   '), { code: 'INVALID_PROJECT_NAME' });
  const renamedGem = await store2.renameProject(gem.id, 'Blue Sapphire');
  assert.equal(renamedGem.name, 'Blue Sapphire');
  const potionAfterRename = await store2.getProject(potion.id);
  assert.equal(potionAfterRename.name, 'Potion');
  assert.equal(potionAfterRename.updatedAt, updatedPotion.updatedAt);

  // Reimport an exported project under a fresh ID. Edits must not affect the original.
  const exported = await store2.exportProjectFileJson(potion.id);
  const imported = await store2.importProjectFileJson(exported.jsonText, { name: 'Potion Variant' });
  assert.notEqual(imported.id, potion.id);
  assert.equal(imported.name, 'Potion Variant');
  await store2.saveProject(imported.id, {
    projectData: buildValidProjectFixture({ pixelRgba: [0, 255, 0, 255], globalPrompt: 'poison variant' }),
  });
  const originalAfterImportEdit = await store2.getProject(potion.id);
  assert.equal(originalAfterImportEdit.project.palette.globalPrompt, 'healing potion v2');

  // Delete confirmation metadata & isolated deletion
  const prompt = await store2.prepareDeleteConfirmation(imported.id);
  assert.equal(prompt.projectName, 'Potion Variant');
  assert.ok(prompt.title.includes('Potion Variant'));
  assert.ok(prompt.message.includes('.assetink.json'));

  const cancelledDel = await store2.deleteProject(imported.id, {
    onConfirmDelete: async (p) => {
      assert.equal(p.projectName, 'Potion Variant');
      return false;
    },
  });
  assert.equal(cancelledDel.deleted, false);
  assert.equal(cancelledDel.cancelled, true);

  await assert.rejects(
    () => store2.deleteProject(imported.id, { expectedName: 'Wrong Name' }),
    { code: 'DELETE_CONFIRMATION_MISMATCH' }
  );

  const confirmedDel = await store2.deleteProject(imported.id, {
    confirmation: prompt.confirmationToken,
  });
  assert.equal(confirmedDel.deleted, true);
  assert.equal(confirmedDel.externalFilesTouched, false);

  const remaining = await store2.listProjects();
  assert.deepEqual(remaining.map((p) => p.id).sort(), [potion.id, gem.id].sort());
  store2.close();
});

test('ProjectLibraryStore: IndexedDB adapter persists records & atomic write failure preserves previous data', async () => {
  const fakeIdb = createFakeIndexedDb();
  const store = new ProjectLibraryStore({
    adapter: createIndexedDbProjectLibraryAdapter({ indexedDB: fakeIdb }),
  });

  const created = await store.createProject({
    name: 'Crystal',
    projectData: buildValidProjectFixture({ globalPrompt: 'v1 intact crystal' }),
  });

  const quotaErr = new Error('Storage quota exceeded');
  quotaErr.name = 'QuotaExceededError';
  fakeIdb.setNextPutError(quotaErr);

  await assert.rejects(
    () =>
      store.saveProject(created.id, {
        name: 'Crystal v2',
        projectData: buildValidProjectFixture({ globalPrompt: 'v2 failed write' }),
      }),
    { code: 'STORAGE_QUOTA_EXCEEDED' }
  );

  const stillIntact = await store.getProject(created.id);
  assert.equal(stillIntact.name, 'Crystal');
  assert.equal(stillIntact.project.palette.globalPrompt, 'v1 intact crystal');

  store.close();
  const storeReopened = new ProjectLibraryStore({
    adapter: createIndexedDbProjectLibraryAdapter({ indexedDB: fakeIdb }),
  });
  const list = await storeReopened.listProjects();
  assert.equal(list.length, 1);
  assert.equal(list[0].name, 'Crystal');
  storeReopened.close();
});

test('ProjectLibraryStore: strict security invariant strips GPU URLs, auth/session tokens & credentials', async () => {
  const backingMap = new Map();
  const store = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
  });

  const taintedProject = {
    ...buildValidProjectFixture({ globalPrompt: 'safe art prompt' }),
    serverUrl: 'http://127.0.0.1:18008',
    server_url: 'https://gpu.internal.example/v1',
    gpuServerUrl: 'http://10.0.0.5:8000',
    authToken: 'secret-auth-token-999',
    sessionToken: 'studio-session-xyz',
    studioNonce: 'nonce-abc',
    'X-AssetInk-Token': 'header-secret',
    credentials: { user: 'admin', password: 'super-secret-password' },
    previewCanvas: 'transient-preview-data',
    activeJobs: [{ id: 'job-1' }],
    settings: {
      manual_finish_scope: 'whole',
      auth_token: 'nested-secret',
      serverUrl: 'http://nested-gpu:18000',
    },
  };

  const created = await store.createProject({
    name: 'Sanitized Project',
    projectData: taintedProject,
    serverUrl: 'http://127.0.0.1:18008',
    authToken: 'outer-token',
    sessionToken: 'outer-session',
  });

  const rawStoredStr = backingMap.get(created.id);
  for (const forbiddenNeedle of [
    '127.0.0.1:18008',
    'gpu.internal.example',
    '10.0.0.5',
    'secret-auth-token-999',
    'studio-session-xyz',
    'nonce-abc',
    'header-secret',
    'super-secret-password',
    'nested-secret',
    'outer-token',
    'outer-session',
    'serverUrl',
    'authToken',
    'sessionToken',
    'credentials',
    'previewCanvas',
  ]) {
    assert.equal(rawStoredStr.includes(forbiddenNeedle), false, `Found leaked string: ${forbiddenNeedle}`);
  }

  const loaded = await store.getProject(created.id);
  assert.deepEqual(inspectForForbiddenSecrets(loaded.project), { clean: true, violations: [] });

  await assert.rejects(
    () => store.saveProject(created.id, { thumbnailDataUrl: 'http://127.0.0.1:18008/thumb.png' }),
    { code: 'INVALID_THUMBNAIL' }
  );

  const exportedJson = exportProjectFileJson(taintedProject);
  assert.equal(exportedJson.includes('secret-auth-token-999'), false);
  assert.equal(exportedJson.includes('127.0.0.1:18008'), false);
  assert.equal(validateAndParseProject(exportedJson).ok, true);

  const imported = await store.importProjectFileJson(exportedJson, { name: 'potion-export.assetink.json' });
  assert.equal(imported.name, 'potion-export');
  const exportedFromStore = await store.exportProjectFileJson(imported.id);
  assert.equal(exportedFromStore.filename, 'potion-export.assetink.json');
  assert.equal(validateAndParseProject(exportedFromStore.jsonText).ok, true);

  assert.throws(() => importProjectFileJson('{corrupt json'), { code: 'CORRUPT_PROJECT_FILE' });
  store.close();
});

test('ProjectLibraryStore: corrupt project record throws typed error without mutating other projects', async () => {
  const backingMap = new Map();
  const store = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
  });

  const healthy = await store.createProject({
    name: 'Healthy Project',
    projectData: buildValidProjectFixture({ globalPrompt: 'intact healthy' }),
  });
  const doomed = await store.createProject({
    name: 'Corrupt Project',
    projectData: buildValidProjectFixture({ globalPrompt: 'will corrupt' }),
  });

  const doomedRaw = JSON.parse(backingMap.get(doomed.id));
  doomedRaw.projectJson = '{"format":"assetink-project","schema_version":1,"broken":';
  backingMap.set(doomed.id, JSON.stringify(doomedRaw));

  await assert.rejects(
    () => store.getProject(doomed.id),
    (err) => err instanceof ProjectLibraryError && err.code === 'CORRUPT_PROJECT_RECORD'
  );

  const healthyReloaded = await store.getProject(healthy.id);
  assert.equal(healthyReloaded.project.palette.globalPrompt, 'intact healthy');
  store.close();
});

// =============================================================================
// 2. Shared GPU Session Preservation: Potion -> Menu -> Potion AND Potion -> Menu -> Gem
// =============================================================================

test('ProjectSessionCoordinator: keeps shared GPU session completely alive across Potion -> Menu -> Potion and Potion -> Menu -> Gem', async () => {
  const harness = createLiveAppHarness();
  try {
    const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });

    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [220, 30, 30, 255],
        globalPrompt: 'red healing potion',
      }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [30, 90, 230, 255],
        globalPrompt: 'blue faceted gem',
      }),
    });

    const gpuCalls = {
      connect: 0,
      disconnect: 0,
      reconnect: 0,
      studioStart: 0,
      studioStop: 0,
      studioActivity: [],
    };
    const origConnect = harness.connectionManager.connect.bind(harness.connectionManager);
    const origDisconnect = harness.connectionManager.disconnect.bind(harness.connectionManager);
    const origReconnect = harness.connectionManager.reconnect.bind(harness.connectionManager);
    harness.connectionManager.connect = (...args) => {
      gpuCalls.connect += 1;
      return origConnect(...args);
    };
    harness.connectionManager.disconnect = (...args) => {
      gpuCalls.disconnect += 1;
      return origDisconnect(...args);
    };
    harness.connectionManager.reconnect = (...args) => {
      gpuCalls.reconnect += 1;
      return origReconnect(...args);
    };

    const studioSession = {
      state: {
        state: 'ready',
        session: 'sess-a100-1',
        seconds: 120,
        hourlyUsd: 4.05,
        diskMonthlyUsd: 13,
        remaining: 1800,
        maxMinutes: 120,
      },
      getState() {
        return { ...this.state };
      },
      async start() {
        gpuCalls.studioStart += 1;
        return this.getState();
      },
      async stop() {
        gpuCalls.studioStop += 1;
        this.state = { ...this.state, state: 'off', session: null };
        return this.getState();
      },
      reportActivity(source) {
        gpuCalls.studioActivity.push(source);
      },
    };

    const connRes = await harness.connectionManager.connect();
    assert.equal(connRes.ok, true);
    const initialConnEpoch = harness.connectionManager.getConnectionEpoch();
    gpuCalls.connect = 0;

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      studioSession,
      decodePng: harness.decodePng,
      autoSaveEnabled: false, // Also explicitly verify unsaved-in-memory preservation here
    });

    const openPotion = await coordinator.requestSwitchProject(potion.id);
    assert.equal(openPotion.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.equal(coordinator.isDirty, false);
    assert.equal(harness.apiCalls.generate.length, 0);

    // Loading a project must NEVER auto-trigger inference
    const postLoadTick = harness.autoPreview.tick({ reason: 'interval' });
    assert.equal(postLoadTick.dispatched.length, 0);
    assert.equal(harness.apiCalls.generate.length, 0);

    // Draw stroke on Potion -> generates preview over active GPU session
    const potionLayer = harness.layerStore.getLayer('layer_01');
    potionLayer.drawingCtx.fillStyle = '#00FF00';
    potionLayer.drawingCtx.fillRect(10, 10, 4, 4);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(coordinator.isDirty, true);

    const tick1 = harness.autoPreview.tick({ reason: 'interval' });
    await Promise.all(tick1.promises);
    assert.equal(harness.apiCalls.generate.length, 1);

    // Add unsaved yellow stroke without saving
    potionLayer.drawingCtx.fillStyle = '#FFFF00';
    potionLayer.drawingCtx.fillRect(20, 20, 2, 2);
    harness.layerStore.incrementEditRevision('layer_01');

    // --- Journey A: Potion -> Menu -> Potion ---
    const menuRes = await coordinator.returnToMenu();
    assert.equal(menuRes.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.MENU);
    assert.equal(coordinator.isDirty, true);
    assert.equal(harness.apiCalls.generate.length, 1);

    const resumeRes = coordinator.returnToEditor();
    assert.equal(resumeRes.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 20, 20), [255, 255, 0, 255]);
    assert.equal(coordinator.isDirty, true);

    await coordinator.returnToMenu();
    const clickSameRes = await coordinator.requestSwitchProject(potion.id);
    assert.equal(clickSameRes.ok, true);
    assert.equal(clickSameRes.resumedActive, true);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 20, 20), [255, 255, 0, 255]);

    // --- Journey B: Potion -> Menu -> Gem ---
    await coordinator.returnToMenu();
    const switchGem = await coordinator.requestSwitchProject(gem.id, {
      onConfirmUnsaved: async () => UNSAVED_DECISIONS.SAVE,
    });
    assert.equal(switchGem.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(coordinator.activeProjectId, gem.id);
    assert.equal(coordinator.isDirty, false);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 0, 0), [30, 90, 230, 255]);

    // Zero inference triggered merely from switching/loading Gem!
    const gemPostLoadTick = harness.autoPreview.tick({ reason: 'interval' });
    assert.equal(gemPostLoadTick.dispatched.length, 0);
    assert.equal(harness.apiCalls.generate.length, 1);

    // Assert ZERO disconnect, ZERO stop, ZERO start/restart, ZERO reconnect!
    assert.equal(gpuCalls.disconnect, 0);
    assert.equal(gpuCalls.studioStop, 0);
    assert.equal(gpuCalls.studioStart, 0);
    assert.equal(gpuCalls.connect, 0);
    assert.equal(gpuCalls.reconnect, 0);
    assert.equal(harness.connectionManager.isConnected(), true);
    assert.equal(harness.connectionManager.getConnectionEpoch(), initialConnEpoch);

    // Draw on Gem -> immediately generates on the SAME live GPU session with zero reconnect!
    const gemLayer = harness.layerStore.getLayer('layer_01');
    gemLayer.drawingCtx.fillStyle = '#FFFFFF';
    gemLayer.drawingCtx.fillRect(4, 4, 4, 4);
    harness.layerStore.incrementEditRevision('layer_01');

    const gemTick = harness.autoPreview.tick({ reason: 'interval' });
    assert.equal(gemTick.dispatched.length, 1);
    const [gemOutcome] = await Promise.all(gemTick.promises);
    assert.equal(gemOutcome.outcome, 'applied');
    assert.equal(harness.apiCalls.generate.length, 2);
    assert.equal(harness.connectionManager.getConnectionEpoch(), initialConnEpoch);

    // Verify Potion's yellow pixel was persisted when user chose "save"
    const savedPotion = await store.getProject(potion.id);
    const savedPotionImg = decodePngBase64ToMockImage(savedPotion.project.layers[0].drawing_png_base64);
    assert.deepEqual(getImagePixel(savedPotionImg, 20, 20), [255, 255, 0, 255]);

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

// =============================================================================
// 3. Cross-Project Stale Response Guard with Identical `layer-1` ID
// =============================================================================

test('ProjectSessionCoordinator: rejects late responses from Project A even when Project B uses identical layer-1 ID', async () => {
  let resolveSlowPotionPreview;
  let resolveSlowPotionFinish;
  const cancelledIds = [];

  const harness = createLiveAppHarness({
    generateHandler: async (_url, payload) => {
      if (payload.mode === 'preview') {
        return new Promise((resolve) => {
          resolveSlowPotionPreview = () =>
            resolve({
              request_id: payload.request_id,
              layer_id: payload.layer_id,
              edit_revision: payload.edit_revision,
              mode: 'preview',
              width: 64,
              height: 64,
              image_png_base64: makeSolidPngBase64(64, 64, [255, 0, 255, 255]),
            });
        });
      }
      return new Promise((resolve) => {
        resolveSlowPotionFinish = () =>
          resolve({
            request_id: payload.request_id,
            layer_id: payload.layer_id,
            edit_revision: payload.edit_revision,
            mode: 'finish',
            width: 64,
            height: 64,
            image_png_base64: makeSolidPngBase64(64, 64, [255, 0, 255, 255]),
          });
      });
    },
  });

  try {
    await harness.connectionManager.connect();
    const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });

    // BOTH projects deliberately use identical `layer-1` ID and `edit_revision: 1`!
    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({
        layerId: 'layer-1',
        editRevision: 1,
        pixelRgba: [210, 30, 30, 255],
      }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({
        layerId: 'layer-1',
        editRevision: 1,
        pixelRgba: [20, 80, 220, 255],
      }),
    });

    const staleDiscards = [];
    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: false,
      onStaleResultDiscarded: (info) => staleDiscards.push(info),
    });

    await coordinator.requestSwitchProject(potion.id);
    const potionEpoch = coordinator.projectSwitchEpoch;
    assert.equal(harness.layerStore.getLayer('layer-1').editRevision, 1);

    // Draw on Potion so auto-preview dispatches & also kick off manual finish + tracked request
    harness.layerStore.incrementEditRevision('layer-1'); // rev 2
    const previewTick = harness.autoPreview.tick({ reason: 'interval' });
    assert.equal(previewTick.dispatched.length, 1);
    const finishPromise = harness.manualFinish.generateFinish({ layerId: 'layer-1', scope: 'whole' });

    const tracked = coordinator.trackInFlightRequest({
      requestId: 'tracked-potion-layer-1',
      layerId: 'layer-1',
      editRevision: 2,
      cancel: () => {
        cancelledIds.push('tracked-potion-layer-1');
      },
    });
    const potionGuard = tracked.guard;
    assert.equal(coordinator.isResultValidForActiveProject(potionGuard.epoch, potion.id), true);

    // Switch to Gem (which ALSO has `layer-1`!) while Potion's requests are still in-flight
    const switchRes = await coordinator.requestSwitchProject(gem.id, {
      unsavedDecision: UNSAVED_DECISIONS.DISCARD,
    });
    assert.equal(switchRes.ok, true);
    assert.equal(coordinator.projectSwitchEpoch, potionEpoch + 1);
    assert.deepEqual(cancelledIds, ['tracked-potion-layer-1']);
    assert.ok(harness.apiCalls.cancelJob.length >= 2);

    // Make Gem's `layer-1` ALSO reach `editRevision === 2` so even layerId AND editRevision collide!
    harness.layerStore.incrementEditRevision('layer-1');
    assert.equal(harness.layerStore.getLayer('layer-1').id, 'layer-1');
    assert.equal(harness.layerStore.getLayer('layer-1').editRevision, 2);

    // Resolve BOTH slow Potion responses late (simulating network race ignoring AbortController)
    resolveSlowPotionPreview();
    resolveSlowPotionFinish();
    const [previewOutcome] = await Promise.all(previewTick.promises);
    const finishOutcome = await finishPromise;

    assert.notEqual(previewOutcome.outcome, 'applied');
    assert.notEqual(finishOutcome.status, 'ready');
    assert.equal(harness.manualFinish.candidate, null);

    // Direct cross-project guard & guarded apply with colliding `layer-1` and `editRevision: 2`
    assert.equal(coordinator.isResultValidForActiveProject(potionEpoch, potion.id), false);
    assert.equal(coordinator.isResultValidForActiveProject(potionEpoch, gem.id), false);
    assert.equal(coordinator.isResultValidForActiveProject(coordinator.projectSwitchEpoch, potion.id), false);
    assert.equal(coordinator.isResultValidForActiveProject(coordinator.projectSwitchEpoch, gem.id), true);

    const magentaCanvas = makeMockCanvas(64, 64);
    magentaCanvas.getContext('2d').fillStyle = '#FF00FF';
    magentaCanvas.getContext('2d').fillRect(0, 0, 64, 64);

    const applyStale = coordinator.applyPreviewIfValid({
      epoch: potionGuard.epoch,
      projectId: potionGuard.projectId,
      layerId: 'layer-1',
      editRevision: 2,
      previewSource: magentaCanvas,
      requestId: potionGuard.requestId,
    });
    assert.equal(applyStale.accepted, false);
    assert.equal(applyStale.reason, 'stale_project_epoch');
    assert.equal(staleDiscards.length, 1);

    // Gem's `layer-1` has ZERO contamination
    const gemLayer = harness.layerStore.getLayer('layer-1');
    assert.equal(gemLayer.previewCanvas, null);
    assert.deepEqual(getCanvasPixel(gemLayer.drawingCanvas, 0, 0), [20, 80, 220, 255]);

    // Switching BACK to Potion still rejects epoch-1 results
    await coordinator.requestSwitchProject(potion.id, { unsavedDecision: UNSAVED_DECISIONS.DISCARD });
    assert.equal(coordinator.isResultValidForActiveProject(potionEpoch, potion.id), false);
    assert.equal(coordinator.isResultValidForActiveProject(coordinator.projectSwitchEpoch, potion.id), true);
    assert.equal(harness.connectionManager.isConnected(), true);
    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

// =============================================================================
// 4. Unsaved Dialog Flows (save / discard / cancel) & Corrupt Project Rollback
// =============================================================================

test('ProjectSessionCoordinator: unsaved flows (save/discard/cancel), save failure, and corrupt target rollback preserve artwork', async () => {
  const backingMap = new Map();
  const baseAdapter = createMemoryProjectLibraryAdapter({ backingMap });
  let failNextPut = false;
  const faultAdapter = {
    ...baseAdapter,
    async put(record) {
      if (failNextPut) {
        failNextPut = false;
        const err = new Error('Simulated quota error');
        err.name = 'QuotaExceededError';
        throw err;
      }
      return baseAdapter.put(record);
    },
  };

  const harness = createLiveAppHarness();
  try {
    const store = new ProjectLibraryStore({ adapter: faultAdapter });

    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [200, 10, 10, 255] }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [10, 10, 200, 255] }),
    });
    const corrupt = await store.createProject({
      name: 'Corrupt',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [10, 200, 10, 255] }),
    });

    const corruptRaw = JSON.parse(backingMap.get(corrupt.id));
    corruptRaw.projectJson = '{"format":"assetink-project","schema_version":1,"layers":"bad"}';
    backingMap.set(corrupt.id, JSON.stringify(corruptRaw));

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: false,
    });

    await coordinator.requestSwitchProject(potion.id);

    const drawLayer = harness.layerStore.getLayer('layer_01');
    drawLayer.drawingCtx.fillStyle = '#00FF00';
    drawLayer.drawingCtx.fillRect(5, 5, 4, 4);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(coordinator.isDirty, true);

    // 1. Missing callback refuses silently discarding unsaved work
    const noConfirmRes = await coordinator.requestSwitchProject(gem.id);
    assert.equal(noConfirmRes.ok, false);
    assert.equal(noConfirmRes.reason, 'unsaved_confirmation_required');
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.equal(coordinator.isDirty, true);

    // 2. "cancel" preserves active project, dirty flag, epoch, and unsaved pixels
    const epochBeforeCancel = coordinator.projectSwitchEpoch;
    const cancelRes = await coordinator.requestSwitchProject(gem.id, {
      onConfirmUnsaved: async (ctx) => {
        assert.equal(ctx.activeProjectId, potion.id);
        assert.equal(ctx.targetProjectId, gem.id);
        return UNSAVED_DECISIONS.CANCEL;
      },
    });
    assert.equal(cancelRes.ok, false);
    assert.equal(cancelRes.cancelled, true);
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.equal(coordinator.isDirty, true);
    assert.equal(coordinator.projectSwitchEpoch, epochBeforeCancel);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 5, 5), [0, 255, 0, 255]);

    // 3. Save failure during "save" decision aborts switch with zero artwork loss
    failNextPut = true;
    const saveFailRes = await coordinator.requestSwitchProject(gem.id, {
      onConfirmUnsaved: async () => UNSAVED_DECISIONS.SAVE,
    });
    assert.equal(saveFailRes.ok, false);
    assert.equal(saveFailRes.reason, 'save_failed');
    assert.equal(saveFailRes.error.code, 'STORAGE_QUOTA_EXCEEDED');
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.FAILED);
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.equal(coordinator.isDirty, true);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 5, 5), [0, 255, 0, 255]);

    // 4. Corrupt target project during "discard" aborts BEFORE touching active canvas!
    const corruptRes = await coordinator.requestSwitchProject(corrupt.id, {
      onConfirmUnsaved: async () => UNSAVED_DECISIONS.DISCARD,
    });
    assert.equal(corruptRes.ok, false);
    assert.equal(corruptRes.reason, 'load_failed');
    assert.equal(corruptRes.error.code, 'CORRUPT_PROJECT_RECORD');
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.equal(coordinator.isDirty, true);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 5, 5), [0, 255, 0, 255]);

    // 5. "discard" onto healthy Gem switches cleanly without saving Potion's green stroke
    const discardRes = await coordinator.requestSwitchProject(gem.id, {
      onConfirmUnsaved: async () => UNSAVED_DECISIONS.DISCARD,
    });
    assert.equal(discardRes.ok, true);
    assert.equal(coordinator.activeProjectId, gem.id);
    assert.equal(coordinator.isDirty, false);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 5, 5), [10, 10, 200, 255]);

    const potionOnDisk = await store.getProject(potion.id);
    const potionDiskImg = decodePngBase64ToMockImage(potionOnDisk.project.layers[0].drawing_png_base64);
    assert.deepEqual(getImagePixel(potionDiskImg, 5, 5), [200, 10, 10, 255]);

    // 6. Returning to Menu -> returning to Editor preserves unsaved drawing on Gem
    harness.layerStore.getLayer('layer_01').drawingCtx.fillStyle = '#FFAA00';
    harness.layerStore.getLayer('layer_01').drawingCtx.fillRect(12, 12, 3, 3);
    harness.layerStore.incrementEditRevision('layer_01');
    await coordinator.returnToMenu();
    assert.equal(coordinator.view, WORKSPACE_VIEWS.MENU);
    assert.equal(coordinator.getMenuViewState().canReturnToEditor, true);
    assert.equal(coordinator.getMenuViewState().hasUnsavedChanges, true);

    coordinator.returnToEditor();
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 12, 12), [255, 170, 0, 255]);

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

// =============================================================================
// 5. Auto-Save From First Edit, Restart Resume, & Unconfirmed Preview Exclusion
// =============================================================================

test('Auto-save: debounced save from first edit persists confirmed data + masks + prompts + reference, excludes temporary previews/candidates, and resumes after simulated restart', async () => {
  const backingMap = new Map();
  let clockMs = Date.parse('2026-06-02T09:00:00.000Z');
  const clock = () => {
    clockMs += 5_000;
    return new Date(clockMs);
  };
  const timers = createFakeTimerHarness();

  const harness1 = createLiveAppHarness();
  try {
    const store1 = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter({ backingMap }),
      now: clock,
    });
    const statusHistory = [];
    const coordinator1 = new ProjectSessionCoordinator({
      libraryStore: store1,
      app: harness1.app,
      decodePng: harness1.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 800,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });
    coordinator1.subscribe((st) => statusHistory.push(st.saveStatus));

    // Create brand-new project (no manual save button ever pressed!)
    const refPng = makeSolidPngBase64(16, 16, [12, 34, 56, 255]);
    const created = await coordinator1.createAndOpenProject({
      name: 'Fresh Bottle',
      projectData: buildValidProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [0, 0, 0, 0],
        globalPrompt: 'initial prompt',
        referenceImage: { image_png_base64: refPng, mode: 'style', weight: 0.7 },
      }),
    });
    assert.equal(created.ok, true);
    const createdUpdatedAt = created.project.updatedAt;
    assert.equal(coordinator1.saveStatus, SAVE_STATUSES.IDLE);

    // Very first edit: draw confirmed stroke + update global prompt + semantic mask
    const layer1 = harness1.layerStore.getLayer('layer_01');
    layer1.drawingCtx.fillStyle = '#00CC88';
    layer1.drawingCtx.fillRect(16, 16, 8, 8);
    layer1.semanticMask.set(18, 18, 1);
    harness1.layerStore.incrementEditRevision('layer_01');
    harness1.paletteStore.setGlobalPrompt('emerald bottle with brass stopper');
    assert.equal(timers.pendingCount, 1);

    // Attach unmistakable bright-magenta unconfirmed temporary preview AND fake unconfirmed candidate
    const magentaPreview = makeMockCanvas(64, 64);
    magentaPreview.getContext('2d').fillStyle = '#FF00FF';
    magentaPreview.getContext('2d').fillRect(0, 0, 64, 64);
    harness1.engine.applyLayerPreview('layer_01', layer1.editRevision, magentaPreview, {
      documentEpoch: harness1.layerStore.documentEpoch,
      requestId: 'temp-preview-1',
    });
    harness1.manualFinish.candidate = {
      requestId: 'temp-cand-1',
      layerId: 'layer_01',
      candidateCanvas: magentaPreview,
      stale: false,
    };

    // Debounce fires -> auto-saves automatically without any manual save or download!
    await timers.runAll();

    assert.equal(coordinator1.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(coordinator1.isDirty, false);
    assert.ok(statusHistory.includes(SAVE_STATUSES.SAVING));
    assert.equal(statusHistory.at(-1), SAVE_STATUSES.SAVED);

    // Verify thumbnail and updatedAt were updated and ZERO magenta preview leaked into thumbnail or JSON!
    const menuList = await store1.listProjects();
    assert.equal(menuList.length, 1);
    assert.notEqual(menuList[0].updatedAt, createdUpdatedAt);
    assert.ok(menuList[0].thumbnailDataUrl.startsWith('data:image/png;base64,'));
    const thumbImg = decodePngBase64ToMockImage(menuList[0].thumbnailDataUrl);
    assert.deepEqual(getImagePixel(thumbImg, 18, 18), [0, 204, 136, 255]); // Confirmed emerald stroke
    assert.deepEqual(getImagePixel(thumbImg, 0, 0), [0, 0, 0, 0]); // NOT magenta preview!

    coordinator1.destroy();
    store1.close();

    // Simulate full browser restart with brand-new app, store, and coordinator on same backingMap
    const harness2 = createLiveAppHarness();
    try {
      const store2 = new ProjectLibraryStore({
        adapter: createMemoryProjectLibraryAdapter({ backingMap }),
        now: clock,
      });
      const coordinator2 = new ProjectSessionCoordinator({
        libraryStore: store2,
        app: harness2.app,
        decodePng: harness2.decodePng,
      });

      const projectsAfterRestart = await coordinator2.listProjects();
      assert.equal(projectsAfterRestart.length, 1);
      assert.equal(projectsAfterRestart[0].name, 'Fresh Bottle');

      const opened = await coordinator2.requestSwitchProject(projectsAfterRestart[0].id);
      assert.equal(opened.ok, true);
      assert.equal(harness2.paletteStore.globalPrompt, 'emerald bottle with brass stopper');
      assert.equal(harness2.paletteStore.referenceImage.image_png_base64, refPng);
      const restoredLayer = harness2.layerStore.getLayer('layer_01');
      assert.deepEqual(getCanvasPixel(restoredLayer.drawingCanvas, 18, 18), [0, 204, 136, 255]);
      assert.deepEqual(getCanvasPixel(restoredLayer.drawingCanvas, 0, 0), [0, 0, 0, 0]); // Zero preview leak!
      assert.equal(restoredLayer.semanticMask.get(18, 18), 1);
      assert.equal(restoredLayer.previewCanvas, null);
      assert.equal(harness2.manualFinish.candidate, null);

      coordinator2.destroy();
      store2.close();
    } finally {
      harness2.cleanup();
    }
  } finally {
    harness1.cleanup();
  }
});

// =============================================================================
// 6. Last-Stroke Flush on returnToMenu() & requestSwitchProject(...)
// =============================================================================

test('Auto-save flush: Potion (last stroke) -> Menu -> Gem (last stroke) -> Potion preserves very last stroke and updates thumbnail + updatedAt', async () => {
  const backingMap = new Map();
  let clockMs = Date.parse('2026-06-02T12:00:00.000Z');
  const clock = () => {
    clockMs += 10_000;
    return new Date(clockMs);
  };
  const timers = createFakeTimerHarness();
  const harness = createLiveAppHarness();

  try {
    const store = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter({ backingMap }),
      now: clock,
    });
    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [200, 30, 30, 255] }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [30, 60, 210, 255] }),
    });

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 5_000, // Long debounce so timer has NOT fired before navigation!
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });

    await coordinator.requestSwitchProject(potion.id);
    const potionInitialUpdatedAt = potion.updatedAt;

    // Draw the VERY LAST cyan stroke right before clicking Menu (debounce still pending!)
    const pLayer = harness.layerStore.getLayer('layer_01');
    pLayer.drawingCtx.fillStyle = '#00FFFF';
    pLayer.drawingCtx.fillRect(32, 32, 6, 6);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(timers.pendingCount, 1);

    // Immediately returnToMenu() -> flushes pending last-stroke auto-save BEFORE menu renders!
    const menuRes = await coordinator.returnToMenu();
    assert.equal(menuRes.ok, true);
    assert.equal(menuRes.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(timers.pendingCount, 0);

    const listInMenu = await store.listProjects();
    assert.equal(listInMenu[0].id, potion.id); // Potion moved to top with new updatedAt!
    assert.notEqual(listInMenu[0].updatedAt, potionInitialUpdatedAt);
    const updatedThumb = decodePngBase64ToMockImage(listInMenu[0].thumbnailDataUrl);
    assert.deepEqual(getImagePixel(updatedThumb, 34, 34), [0, 255, 255, 255]);

    // Switch to Gem from Menu (zero unsaved dialog needed because Potion was already auto-saved!)
    const openGem = await coordinator.requestSwitchProject(gem.id);
    assert.equal(openGem.ok, true);
    assert.equal(coordinator.activeProjectId, gem.id);

    // Draw the VERY LAST orange stroke on Gem and IMMEDIATELY switch back to Potion without going via Menu!
    const gLayer = harness.layerStore.getLayer('layer_01');
    gLayer.drawingCtx.fillStyle = '#FF8800';
    gLayer.drawingCtx.fillRect(40, 40, 6, 6);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(timers.pendingCount, 1);

    // requestSwitchProject flushes Gem's last stroke BEFORE loading Potion!
    const backToPotion = await coordinator.requestSwitchProject(potion.id);
    assert.equal(backToPotion.ok, true);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 34, 34), [0, 255, 255, 255]);

    // Switch back to Gem to verify Gem's last orange stroke was ALSO persisted!
    const backToGem = await coordinator.requestSwitchProject(gem.id);
    assert.equal(backToGem.ok, true);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 42, 42), [255, 136, 0, 255]);

    coordinator.destroy();
    store.close();
  } finally {
    harness.cleanup();
  }
});

test('Auto-save coalescing: stroke arriving mid-write is flushed before switching or reporting "saved"', async () => {
  const backingMap = new Map();
  const baseAdapter = createMemoryProjectLibraryAdapter({ backingMap });
  let releaseFirstSave = null;
  let putCount = 0;
  const slowAdapter = {
    ...baseAdapter,
    async put(record) {
      putCount += 1;
      if (putCount === 3) {
        // 1=create Potion, 2=create Gem, 3=first auto-save of Potion (hold open!)
        await new Promise((resolve) => {
          releaseFirstSave = resolve;
        });
      }
      return baseAdapter.put(record);
    },
  };

  const harness = createLiveAppHarness();
  try {
    const store = new ProjectLibraryStore({ adapter: slowAdapter });
    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [200, 30, 30, 255] }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [30, 60, 210, 255] }),
    });

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 60_000,
    });

    await coordinator.requestSwitchProject(potion.id);

    // Stroke #1 starts an async auto-save write (held on put #3)
    const pLayer = harness.layerStore.getLayer('layer_01');
    pLayer.drawingCtx.fillStyle = '#00FF00';
    pLayer.drawingCtx.fillRect(4, 4, 4, 4);
    harness.layerStore.incrementEditRevision('layer_01');
    const firstFlush = coordinator.flushAutoSave({ trigger: 'debounce' });
    await new Promise((r) => setImmediate(r));
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVING);

    // Stroke #2 arrives WHILE write #1 is still in-flight, and user immediately switches to Gem!
    pLayer.drawingCtx.fillStyle = '#FFFFFF';
    pLayer.drawingCtx.fillRect(28, 28, 4, 4);
    harness.layerStore.incrementEditRevision('layer_01');
    const switchPromise = coordinator.requestSwitchProject(gem.id);

    // Release write #1 -> coordinator must automatically coalesce and write Stroke #2 before switching!
    releaseFirstSave();
    const [flushRes, switchRes] = await Promise.all([firstFlush, switchPromise]);
    assert.equal(flushRes.ok, true);
    assert.equal(switchRes.ok, true);
    assert.equal(coordinator.activeProjectId, gem.id);

    // Verify BOTH Stroke #1 (green at 4,4) AND Stroke #2 (white at 28,28) survived on Potion!
    const storedPotion = await store.getProject(potion.id);
    const storedImg = decodePngBase64ToMockImage(storedPotion.project.layers[0].drawing_png_base64);
    assert.deepEqual(getImagePixel(storedImg, 4, 4), [0, 255, 0, 255]);
    assert.deepEqual(getImagePixel(storedImg, 28, 28), [255, 255, 255, 255]);

    coordinator.destroy();
    store.close();
  } finally {
    harness.cleanup();
  }
});

// =============================================================================
// 7. Failed Auto-Save Protection, Never Reporting "saved", Retry, & Backup Export
// =============================================================================

test('Auto-save failure: QuotaExceededError never reports "saved", preserves stored snapshot + live canvas, allows backup export and retry without data loss', async () => {
  const backingMap = new Map();
  const baseAdapter = createMemoryProjectLibraryAdapter({ backingMap });
  let shouldFailPut = false;
  const faultAdapter = {
    ...baseAdapter,
    async put(record) {
      if (shouldFailPut) {
        const err = new Error('Quota exceeded');
        err.name = 'QuotaExceededError';
        throw err;
      }
      return baseAdapter.put(record);
    },
  };

  const timers = createFakeTimerHarness();
  const harness = createLiveAppHarness();

  try {
    const store = new ProjectLibraryStore({ adapter: faultAdapter });
    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [180, 20, 20, 255] }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [20, 20, 180, 255] }),
    });

    const observedStatuses = [];
    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 500,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });
    coordinator.subscribe((st) => observedStatuses.push(st.saveStatus));

    await coordinator.requestSwitchProject(potion.id);
    observedStatuses.length = 0;

    // Trigger storage quota failure BEFORE user draws new gold stroke
    shouldFailPut = true;
    const layer = harness.layerStore.getLayer('layer_01');
    layer.drawingCtx.fillStyle = '#FFD700';
    layer.drawingCtx.fillRect(10, 10, 8, 8);
    harness.layerStore.incrementEditRevision('layer_01');

    // Debounce fires -> auto-save fails cleanly
    await timers.runAll();

    // STRICT INVARIANT: NEVER reported "saved" when save failed!
    assert.equal(observedStatuses.includes(SAVE_STATUSES.SAVED), false);
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.FAILED);
    assert.equal(coordinator.lastSaveError.code, 'STORAGE_QUOTA_EXCEEDED');
    assert.equal(coordinator.isDirty, true);

    // 1. Live in-editor artwork is 100% preserved
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 12, 12), [255, 215, 0, 255]);

    // 2. Previous stored snapshot in browser library is ALSO 100% preserved!
    const storedBeforeRetry = await store.getProject(potion.id);
    const storedImgBefore = decodePngBase64ToMockImage(storedBeforeRetry.project.layers[0].drawing_png_base64);
    assert.deepEqual(getImagePixel(storedImgBefore, 12, 12), [180, 20, 20, 255]);

    // 3. Attempting to switch away while storage is failing aborts safely without losing edits
    const blockedSwitch = await coordinator.requestSwitchProject(gem.id);
    assert.equal(blockedSwitch.ok, false);
    assert.equal(blockedSwitch.reason, 'save_failed');
    assert.equal(blockedSwitch.saveStatus, SAVE_STATUSES.FAILED);
    assert.equal(blockedSwitch.canRetry, true);
    assert.equal(blockedSwitch.canExportBackup, true);
    assert.equal(coordinator.activeProjectId, potion.id);
    assert.deepEqual(getCanvasPixel(harness.layerStore.getLayer('layer_01').drawingCanvas, 12, 12), [255, 215, 0, 255]);

    // 4. Backup `.assetink.json` export succeeds EVEN while storage is full & contains the live gold stroke!
    const backup = coordinator.exportActiveProjectBackupJson();
    assert.equal(backup.ok, true);
    assert.equal(backup.filename, 'Potion.assetink.json');
    const parsedBackup = validateAndParseProject(backup.jsonText);
    assert.equal(parsedBackup.ok, true);
    const backupImg = decodePngBase64ToMockImage(parsedBackup.project.layers[0].drawingPngBase64);
    assert.deepEqual(getImagePixel(backupImg, 12, 12), [255, 215, 0, 255]);

    // 5. Storage space frees up -> retryAutoSave() succeeds without data loss!
    shouldFailPut = false;
    const retryRes = await coordinator.retryAutoSave();
    assert.equal(retryRes.ok, true);
    assert.equal(retryRes.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(coordinator.lastSaveError, null);
    assert.equal(coordinator.isDirty, false);

    const storedAfterRetry = await store.getProject(potion.id);
    const storedImgAfter = decodePngBase64ToMockImage(storedAfterRetry.project.layers[0].drawing_png_base64);
    assert.deepEqual(getImagePixel(storedImgAfter, 12, 12), [255, 215, 0, 255]);

    coordinator.destroy();
    store.close();
  } finally {
    harness.cleanup();
  }
});

test('Auto-save: generationSettings strength-only change triggers debounced auto-save and persists across reload while passive capabilities sync does not', async () => {
  const backingMap = new Map();
  const timers = createFakeTimerHarness();
  const harness1 = createLiveAppHarness();

  try {
    const store1 = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter({ backingMap }),
    });
    const coordinator1 = new ProjectSessionCoordinator({
      libraryStore: store1,
      app: harness1.app,
      decodePng: harness1.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 600,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });

    const created = await coordinator1.createAndOpenProject({
      name: 'Strength Tune',
      projectData: buildValidProjectFixture({ layerId: 'layer_01' }),
    });
    assert.equal(created.ok, true);
    assert.equal(harness1.generationSettings.getStrengthOverride(), 0.65);
    assert.equal(coordinator1.isDirty, false);
    assert.equal(timers.pendingCount, 0);

    // Passive capabilities sync where strengthChanged === false must NOT mark dirty or schedule auto-save
    harness1.generationSettings.syncCapabilities({
      modes: {
        preview: { supported: true, defaults: { steps: 8, strength: 0.5 }, limits: { strength: { min: 0.1, max: 0.95 } } },
        finish: { supported: true, defaults: { steps: 24, strength: 0.55 }, limits: { strength: { min: 0.1, max: 0.95 } } },
      },
    });
    assert.equal(coordinator1.isDirty, false);
    assert.equal(timers.pendingCount, 0);

    // Strength-only change (NO strokes drawn!) MUST mark dirty and trigger debounced auto-save
    harness1.generationSettings.setStrength(0.82);
    assert.equal(coordinator1.isDirty, true);
    assert.equal(timers.pendingCount, 1);

    await timers.runAll();
    assert.equal(coordinator1.isDirty, false);
    assert.equal(coordinator1.saveStatus, SAVE_STATUSES.SAVED);

    // Reload in a brand-new harness + store -> persisted strength (0.82) is restored cleanly
    const harness2 = createLiveAppHarness();
    try {
      const store2 = new ProjectLibraryStore({
        adapter: createMemoryProjectLibraryAdapter({ backingMap }),
      });
      const coordinator2 = new ProjectSessionCoordinator({
        libraryStore: store2,
        app: harness2.app,
        decodePng: harness2.decodePng,
        autoSaveEnabled: true,
        autoSaveDebounceMs: 600,
        scheduleTimeout: timers.scheduleTimeout,
        clearTimeoutFn: timers.clearTimeoutFn,
      });

      const reopened = await coordinator2.requestSwitchProject(created.projectId);
      assert.equal(reopened.ok, true);
      assert.equal(harness2.generationSettings.getStrengthOverride(), 0.82);
      assert.equal(coordinator2.isDirty, false);

      // Resetting back to Default mode (null) ALSO triggers debounced auto-save and persists
      harness2.generationSettings.reset();
      assert.equal(coordinator2.isDirty, true);
      assert.equal(timers.pendingCount, 1);
      await timers.runAll();
      assert.equal(coordinator2.saveStatus, SAVE_STATUSES.SAVED);

      const reloadedRaw = await store2.getProject(created.projectId);
      assert.equal(reloadedRaw.project.settings.generation_strength, null);

      coordinator2.destroy();
      store2.close();
    } finally {
      harness2.cleanup();
    }

    coordinator1.destroy();
    store1.close();
  } finally {
    harness1.cleanup();
  }
});

// =============================================================================
// 8. Idle Timer Distinction (Health Polling + Auto-Save), Manual/Auto Stop & Offline Mode
// =============================================================================

test('ProjectSessionCoordinator: neither health polling nor auto-save ticks extend 30-min idle deadline; manual/auto stop syncs both views without auto-restarting GPU', async () => {
  const harness = createLiveAppHarness();
  const timers = createFakeTimerHarness();
  try {
    let nowMs = 1_000_000;
    const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });
    const potion = await store.createProject({
      name: 'Potion',
      projectData: buildValidProjectFixture({ layerId: 'layer_01' }),
    });
    const gem = await store.createProject({
      name: 'Gem',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [20, 40, 200, 255] }),
    });

    const studioLog = { start: 0, stop: [], activity: [] };
    const studioSession = {
      state: {
        state: 'ready',
        session: 'sess-idle-test',
        seconds: 0,
        hourlyUsd: 4.05,
        diskMonthlyUsd: 13,
        remaining: 1800,
        maxMinutes: 120,
      },
      getState() {
        return { ...this.state };
      },
      async start() {
        studioLog.start += 1;
        this.state = { ...this.state, state: 'ready', session: 'sess-restarted', remaining: 1800 };
        return this.getState();
      },
      async stop({ reason }) {
        studioLog.stop.push(reason);
        this.state = { ...this.state, state: 'off', session: null, reason };
        return this.getState();
      },
      reportActivity(source) {
        studioLog.activity.push(source);
      },
    };

    await harness.connectionManager.connect();
    let connectCallsAfterInit = 0;
    const origConnect = harness.connectionManager.connect.bind(harness.connectionManager);
    harness.connectionManager.connect = (...args) => {
      connectCallsAfterInit += 1;
      return origConnect(...args);
    };

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      studioSession,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 500,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
      idleTimeoutMs: DEFAULT_IDLE_TIMEOUT_MS,
      now: () => nowMs,
    });

    await coordinator.requestSwitchProject(potion.id);
    const initialDeadline = coordinator.getSharedGpuStatus().idleDeadlineMs;
    assert.equal(initialDeadline, nowMs + DEFAULT_IDLE_TIMEOUT_MS);

    // Advance 10 minutes -> real user menu action extends idle deadline by 30 min from t+10m
    nowMs += 10 * 60 * 1000;
    await coordinator.returnToMenu();
    const extendedDeadline = coordinator.getSharedGpuStatus().idleDeadlineMs;
    assert.equal(extendedDeadline, nowMs + DEFAULT_IDLE_TIMEOUT_MS);
    assert.ok(studioLog.activity.includes('menu-action'));

    // Menu and Editor views share identical GPU status, elapsed time, cost, and stop control
    const menuGpu = coordinator.getMenuViewState().gpu;
    const editorGpu = coordinator.getEditorViewState().gpu;
    assert.deepEqual(menuGpu, editorGpu);
    assert.equal(menuGpu.elapsedSeconds, 600);
    assert.equal(menuGpu.formattedElapsed, '00:10:00');
    assert.equal(menuGpu.estimatedUsd, 0.675);
    assert.equal(menuGpu.canStop, true);

    // Trigger pending edit + auto-save flush at t+25m -> AUTO-SAVE TICK MUST NEVER EXTEND IDLE DEADLINE!
    const activityCountBeforePassive = studioLog.activity.length;
    nowMs += 15 * 60 * 1000;
    coordinator.markEdited();
    await timers.runAll(); // Debounced auto-save completes!
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(coordinator.getSharedGpuStatus().idleDeadlineMs, extendedDeadline);
    assert.equal(studioLog.activity.length, activityCountBeforePassive);

    // Explicit flushAutoSave() MUST ALSO NEVER extend idle deadline!
    coordinator.markEdited({ scheduleAutoSave: false });
    await coordinator.flushAutoSave({ trigger: 'debounce' });
    assert.equal(coordinator.getSharedGpuStatus().idleDeadlineMs, extendedDeadline);
    assert.equal(studioLog.activity.length, activityCountBeforePassive);

    // Passive health polls MUST NEVER extend idle deadline!
    let pollRes = await coordinator.recordHealthPoll();
    assert.equal(pollRes.extended, false);
    assert.equal(pollRes.autoStopped, false);
    assert.equal(coordinator.getSharedGpuStatus().idleDeadlineMs, extendedDeadline);
    assert.equal(studioLog.activity.length, activityCountBeforePassive);

    // Invalid activity source like 'health-poll' or 'auto-save' is rejected by recordUserActivity
    assert.equal(coordinator.recordUserActivity('health-poll').extended, false);
    assert.equal(coordinator.recordUserActivity('auto-save').extended, false);
    assert.equal(coordinator.getSharedGpuStatus().idleDeadlineMs, extendedDeadline);

    nowMs += 14 * 60 * 1000;
    pollRes = await coordinator.recordHealthPoll();
    assert.equal(pollRes.autoStopped, false);
    assert.equal(coordinator.getSharedGpuStatus().idleRemainingSeconds, 60);

    // Cross the exact 30-minute idle threshold -> passive health poll triggers idle auto-stop!
    nowMs += 60 * 1000;
    pollRes = await coordinator.recordHealthPoll();
    assert.equal(pollRes.autoStopped, true);
    assert.equal(pollRes.reason, 'idle');
    assert.deepEqual(studioLog.stop, ['idle']);
    assert.equal(harness.connectionManager.isConnected(), false);

    // Both Menu and Editor views reflect the exact stopped state
    assert.equal(coordinator.getMenuViewState().gpu.sessionState, 'off');
    assert.equal(coordinator.getMenuViewState().gpu.isStopped, true);
    assert.equal(coordinator.getMenuViewState().gpu.stopReason, 'idle');
    assert.equal(coordinator.getEditorViewState().gpu.sessionState, 'off');
    assert.equal(coordinator.getEditorViewState().gpu.isStopped, true);
    assert.equal(coordinator.getEditorViewState().gpu.stopReason, 'idle');

    // Opening a project or switching views after auto-stop NEVER auto-restarts paid GPU!
    const openOfflineRes = await coordinator.requestSwitchProject(gem.id);
    assert.equal(openOfflineRes.ok, true);
    await coordinator.returnToMenu();
    coordinator.returnToEditor();
    coordinator.recordUserActivity('draw');

    assert.equal(studioLog.start, 0);
    assert.equal(connectCallsAfterInit, 0);
    assert.equal(coordinator.getSharedGpuStatus().isStopped, true);
    assert.equal(harness.connectionManager.isConnected(), false);

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

test('ProjectSessionCoordinator: manual stop in Menu syncs Editor and full offline workflow runs with zero GPU calls', async () => {
  const harness = createLiveAppHarness();
  try {
    let nowMs = 5_000_000;
    const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });

    const studioLog = { start: 0, stop: [], activity: [] };
    const studioSession = {
      state: {
        state: 'ready',
        session: 'sess-manual-1',
        seconds: 300,
        hourlyUsd: 4.05,
        diskMonthlyUsd: 13,
        remaining: 1800,
        maxMinutes: 120,
      },
      getState() {
        return { ...this.state };
      },
      async start() {
        studioLog.start += 1;
        return this.getState();
      },
      async stop({ reason }) {
        studioLog.stop.push(reason);
        this.state = { ...this.state, state: 'off', session: null, reason };
        return this.getState();
      },
      reportActivity(source) {
        studioLog.activity.push(source);
      },
    };

    await harness.connectionManager.connect();
    let connectCalls = 0;
    const origConnect = harness.connectionManager.connect.bind(harness.connectionManager);
    harness.connectionManager.connect = (...args) => {
      connectCalls += 1;
      return origConnect(...args);
    };

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      studioSession,
      decodePng: harness.decodePng,
      now: () => nowMs,
    });

    // Stop GPU manually from Main Menu
    assert.equal(coordinator.view, WORKSPACE_VIEWS.MENU);
    const stopRes = await coordinator.stopGpuSession({ reason: 'manual' });
    assert.equal(stopRes.ok, true);
    assert.equal(stopRes.stopped, true);
    assert.deepEqual(studioLog.stop, ['manual']);
    assert.equal(coordinator.getMenuViewState().gpu.isStopped, true);
    assert.equal(coordinator.getEditorViewState().gpu.isStopped, true);
    assert.equal(coordinator.getEditorViewState().gpu.stopReason, 'manual');
    assert.equal(harness.connectionManager.connectionState, CONNECTION_STATES.DISCONNECTED);

    // Execute FULL offline workflow (create, open, draw, auto-save on returnToMenu, rename, export, import, delete)
    const activityBeforeOffline = studioLog.activity.length;
    const created = await coordinator.createAndOpenProject({
      name: 'Offline Sketch',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [80, 160, 80, 255] }),
    });
    assert.equal(created.ok, true);
    assert.equal(coordinator.view, WORKSPACE_VIEWS.EDITOR);

    harness.layerStore.getLayer('layer_01').drawingCtx.fillStyle = '#112233';
    harness.layerStore.getLayer('layer_01').drawingCtx.fillRect(0, 0, 8, 8);
    harness.layerStore.incrementEditRevision('layer_01');
    assert.equal(coordinator.isDirty, true);

    await coordinator.returnToMenu();
    assert.equal(coordinator.isDirty, false);
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVED);

    const renamed = await coordinator.renameProject(created.projectId, 'Offline Sketch Final');
    assert.equal(renamed.name, 'Offline Sketch Final');
    assert.equal(coordinator.activeProjectName, 'Offline Sketch Final');

    const backup = coordinator.exportActiveProjectBackupJson();
    const imported = await store.importProjectFileJson(backup.jsonText, { name: 'Imported Sketch' });
    assert.notEqual(imported.id, created.projectId);

    const delPrompt = await coordinator.prepareDeleteConfirmation(imported.id);
    assert.equal(delPrompt.projectName, 'Imported Sketch');
    const delRes = await coordinator.deleteProject(imported.id, {
      confirmation: delPrompt.confirmationToken,
    });
    assert.equal(delRes.deleted, true);

    const list = await coordinator.listProjects();
    assert.equal(list.length, 1);
    assert.equal(list[0].name, 'Offline Sketch Final');

    // ZERO GPU calls happened throughout the entire offline workflow!
    assert.equal(studioLog.start, 0);
    assert.equal(connectCalls, 0);
    assert.equal(harness.apiCalls.generate.length, 0);
    assert.equal(studioLog.activity.length, activityBeforeOffline);
    assert.equal(coordinator.getSharedGpuStatus().isStopped, true);

    const unconfirmedStart = await coordinator.startGpuSession({ confirmed: false });
    assert.equal(unconfirmedStart.ok, false);
    assert.equal(studioLog.start, 0);

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

test('ProjectSessionCoordinator: enforces continuous max session time limit even with ongoing user activity', async () => {
  const harness = createLiveAppHarness();
  try {
    let nowMs = 10_000;
    const store = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });
    const stopReasons = [];
    const studioSession = {
      getState: () => ({
        state: 'ready',
        session: 'sess-limit',
        seconds: 0,
        hourlyUsd: 4.05,
        diskMonthlyUsd: 13,
        remaining: 1800,
        maxMinutes: 60,
      }),
      async stop({ reason }) {
        stopReasons.push(reason);
        return { state: 'off', session: null, reason };
      },
      reportActivity() {},
    };

    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      studioSession,
      now: () => nowMs,
    });

    nowMs += 20 * 60 * 1000;
    assert.equal(coordinator.recordUserActivity('draw').extended, true);
    nowMs += 20 * 60 * 1000;
    assert.equal(coordinator.recordUserActivity('menu-action').extended, true);

    nowMs += 20 * 60 * 1000;
    const actAtLimit = coordinator.recordUserActivity('draw');
    assert.equal(actAtLimit.extended, false);
    assert.equal(actAtLimit.autoStopped, true);
    assert.equal(actAtLimit.reason, 'limit');
    await new Promise((r) => setImmediate(r));
    assert.deepEqual(stopReasons, ['limit']);
    assert.equal(coordinator.getSharedGpuStatus().isStopped, true);
    assert.equal(coordinator.getSharedGpuStatus().stopReason, 'limit');

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});

test('ProjectSessionCoordinator: per-material reference changes auto-save and persist across reload (#79 + #93)', async () => {
  const harness = createLiveAppHarness();
  try {
    const backingMap = new Map();
    const store1 = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter({ backingMap }) });
    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store1,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 15,
    });

    const created = await coordinator.createAndOpenProject({
      name: 'Material Ref Autosave',
      projectData: buildValidProjectFixture({ layerId: 'layer_01', pixelRgba: [0, 0, 0, 0] }),
    });
    assert.equal(created.ok, true);
    assert.equal(coordinator.isDirty, false);

    // Passive server capability sync must NOT mark dirty or trigger auto-save.
    harness.paletteStore.setServerPerMaterialReferenceSupport(true);
    assert.equal(coordinator.isDirty, false);

    const activeMat = harness.paletteStore.getActiveMaterial();
    const pngBase64 = makeSolidPngBase64(16, 16, [255, 180, 210, 255]);
    const setRes = harness.paletteStore.setMaterialReference(activeMat.id, {
      image_png_base64: pngBase64,
      mode: 'pattern',
      weight: 0.72,
    });
    assert.equal(setRes.ok, true);
    assert.equal(coordinator.isDirty, true);

    await new Promise((r) => setTimeout(r, 45));
    await coordinator.flushAutoSave({ trigger: 'verify_mat_ref' });
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVED);
    assert.equal(coordinator.isDirty, false);

    // Simulate reload into a fresh store from the same backing storage.
    const store2 = new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter({ backingMap }) });
    const loaded = await store2.getProject(created.project.id);
    const savedRef = loaded.project.palette.materialReferences.byMaterialId[activeMat.id];
    assert.equal(savedRef.image_png_base64, pngBase64);
    assert.equal(savedRef.mode, 'pattern');
    assert.equal(savedRef.weight, 0.72);

    // Clearing the per-material reference also triggers auto-save cleanly.
    harness.paletteStore.clearMaterialReference(activeMat.id);
    assert.equal(coordinator.isDirty, true);
    await coordinator.flushAutoSave({ trigger: 'verify_mat_ref_clear' });
    assert.equal(coordinator.saveStatus, SAVE_STATUSES.SAVED);

    const reloadedAfterClear = await store2.getProject(created.project.id);
    assert.equal(
      reloadedAfterClear.project.palette.materialReferences?.byMaterialId?.[activeMat.id],
      undefined
    );

    coordinator.destroy();
  } finally {
    harness.cleanup();
  }
});
