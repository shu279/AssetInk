/**
 * Focused regression tests for Issue #93 settings persistence & dirty-tracking sync:
 * - `web/src/storage/projectLibraryStore.js` (`buildCanonicalProjectObject` preserving &
 *   normalizing `interior_alpha_mode`, `crop_detail_mode`, `synthesis_mode`)
 * - `web/src/editor/projectSessionCoordinator.js` (marking active sessions dirty on
 *   `interiorAlphaChanged`, `cropDetailChanged`, `synthesisModeChanged` in addition to
 *   `strengthChanged`)
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';

import { LayerStore } from '../../web/src/canvas/layerStore.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { ConnectionManager } from '../../web/src/editor/connectionManager.js';
import {
  GenerationSettingsStore,
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
  VALID_CROP_DETAIL_MODES,
  DEFAULT_CROP_DETAIL_MODE,
  VALID_SYNTHESIS_MODES,
  DEFAULT_SYNTHESIS_MODE,
} from '../../web/src/editor/generationSettingsStore.js';
import { AutoPreviewScheduler } from '../../web/src/editor/autoPreviewScheduler.js';
import { ManualFinishController } from '../../web/src/editor/manualFinishController.js';
import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
} from '../../web/src/storage/projectFormat.js';
import {
  ProjectLibraryStore,
  ProjectLibraryError,
  createMemoryProjectLibraryAdapter,
  inspectForForbiddenSecrets,
  importProjectFileJson,
  exportProjectFileJson,
} from '../../web/src/storage/projectLibraryStore.js';
import {
  ProjectSessionCoordinator,
  UNSAVED_DECISIONS,
  SAVE_STATUSES,
} from '../../web/src/editor/projectSessionCoordinator.js';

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
// Minimal Headless RGBA PNG + Live App Harness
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
    drawImage(src) {
      if (!src || !src._rgba) return;
      const len = Math.min(canvas._rgba.length, src._rgba.length);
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

function createFakeTimerHarness() {
  let nextId = 1;
  const tasks = new Map();
  return {
    scheduleTimeout(fn, ms) {
      const id = nextId++;
      tasks.set(id, { id, fn, ms });
      return id;
    },
    clearTimeoutFn(id) {
      tasks.delete(id);
    },
    get pendingCount() {
      return tasks.size;
    },
    async runAll() {
      while (tasks.size > 0) {
        const entries = Array.from(tasks.values());
        tasks.clear();
        for (const item of entries) {
          item.fn();
        }
        await new Promise((r) => setImmediate(r));
        await new Promise((r) => setImmediate(r));
      }
    },
  };
}

function buildProjectFixture({
  width = 64,
  height = 64,
  layerId = 'layer_01',
  pixelRgba = [180, 70, 90, 255],
  settings = undefined,
  omitSettings = false,
} = {}) {
  const drawingPng = makeSolidPngBase64(width, height, pixelRgba);
  const committedPng = makeSolidPngBase64(width, height, [0, 0, 0, 0]);
  const mask = new SemanticMaskBuffer(width, height);
  for (let y = 0; y < 8; y += 1) {
    for (let x = 0; x < 8; x += 1) {
      mask.set(x, y, 1);
    }
  }

  const project = {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: '2026-06-01T00:00:00.000Z',
    canvas: { width, height },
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
      globalPrompt: 'ornate potion bottle with lace trim',
      negativePrompt: 'blurry',
      referenceImage: null,
      activeMaterialId: 'mat_glass',
      materials: [
        {
          id: 'mat_glass',
          maskIndex: 1,
          name: 'Glass',
          prompt: 'tinted crystal glass',
          color: '#3B82F6',
          palette_colors: ['#3B82F6', '#93C5FD'],
          opacity: 0.9,
        },
      ],
    },
  };

  if (!omitSettings) {
    project.settings = {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      generation_strength: 0.65,
      interior_alpha_mode: DEFAULT_INTERIOR_ALPHA_MODE,
      crop_detail_mode: DEFAULT_CROP_DETAIL_MODE,
      synthesis_mode: DEFAULT_SYNTHESIS_MODE,
      show_previews: true,
      show_semantic_overlay: false,
      brush: {
        size: 12,
        opacity: 1.0,
        color: '#3B82F6',
        pressure_affects_size: false,
      },
      ...(settings || {}),
    };
  }

  return project;
}

function createLiveAppHarness() {
  const layerStore = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  const paletteStore = new PaletteStore();
  layerStore.setPaletteStore(paletteStore);

  const listeners = new Map();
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
          layer.semanticMask = SemanticMaskBuffer.fromBase64(
            entry.maskBase64,
            bundle.width,
            bundle.height
          );
        }
      }
    },
    applyLayerPreview(layerId, editRevision, source, meta) {
      return layerStore.applyPreview(layerId, editRevision, source, meta);
    },
    clearAllPreviews() {
      return layerStore.clearAllPreviews();
    },
    setOverlayRenderer() {},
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

  const generationSettings = new GenerationSettingsStore();
  const apiClient = {
    async checkHealth() {
      return { status: 'ready', data: { status: 'ready' } };
    },
    async getCapabilities() {
      return { data: {} };
    },
    async generate() {
      throw new Error('Unexpected generate call in offline settings sync test');
    },
    async cancelJob() {
      return { cancelled: true };
    },
  };

  const connectionManager = new ConnectionManager({
    engine,
    layerStore,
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

  const decodePng = async (b64) => decodePngBase64ToMockImage(b64);

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    decodePng,
    autoStart: false,
  });

  const manualFinish = new ManualFinishController({
    engine,
    layerStore,
    paletteStore,
    connectionManager,
    generationSettings,
    decodePng,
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
    generationSettings,
    autoPreview,
    decodePng,
    cleanup() {
      autoPreview.destroy();
      manualFinish.destroy();
      connectionManager.destroy();
      generationSettings.destroy();
    },
  };
}

// =============================================================================
// 1. ProjectLibraryStore Round-Trip Persistence (Create / Get / Save / Duplicate / Interop)
// =============================================================================

test('ProjectLibraryStore: preserves interior_alpha_mode, crop_detail_mode, and synthesis_mode across create, get, save, duplicate, restart, and .assetink.json interop', async () => {
  const backingMap = new Map();
  let clockMs = Date.parse('2026-06-01T10:00:00.000Z');
  const nextNow = () => {
    clockMs += 1000;
    return new Date(clockMs);
  };

  const store1 = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
    now: nextNow,
  });

  try {
    // 1a. Verify every valid enum value round-trips cleanly through canonical storage
    for (const interiorMode of VALID_INTERIOR_ALPHA_MODES) {
      const created = await store1.createProject({
        name: `Interior-${interiorMode}`,
        projectData: buildProjectFixture({
          settings: {
            interior_alpha_mode: interiorMode,
            crop_detail_mode: 'auto',
            synthesis_mode: 'layout_guided',
          },
        }),
      });
      const rawSettings = JSON.parse(created.projectJson).settings;
      assert.equal(rawSettings.interior_alpha_mode, interiorMode);
      assert.equal(rawSettings.crop_detail_mode, 'auto');
      assert.equal(rawSettings.synthesis_mode, 'layout_guided');

      const loaded = await store1.getProject(created.id);
      assert.equal(loaded.project.settings.interior_alpha_mode, interiorMode);
      assert.equal(loaded.validatedProject.settings.interiorAlphaMode, interiorMode);
      assert.equal(inspectForForbiddenSecrets(loaded.project).clean, true);
    }

    for (const cropMode of VALID_CROP_DETAIL_MODES) {
      const created = await store1.createProject({
        name: `Crop-${cropMode}`,
        projectData: buildProjectFixture({
          settings: {
            interior_alpha_mode: 'tinted_glass',
            crop_detail_mode: cropMode,
            synthesis_mode: 'standard',
          },
        }),
      });
      const loaded = await store1.getProject(created.id);
      assert.equal(JSON.parse(created.projectJson).settings.crop_detail_mode, cropMode);
      assert.equal(loaded.project.settings.crop_detail_mode, cropMode);
      assert.equal(loaded.validatedProject.settings.cropDetailMode, cropMode);
    }

    for (const synthMode of VALID_SYNTHESIS_MODES) {
      const created = await store1.createProject({
        name: `Synth-${synthMode}`,
        projectData: buildProjectFixture({
          settings: {
            interior_alpha_mode: 'lace_mesh',
            crop_detail_mode: 'force',
            synthesis_mode: synthMode,
          },
        }),
      });
      const loaded = await store1.getProject(created.id);
      assert.equal(JSON.parse(created.projectJson).settings.synthesis_mode, synthMode);
      assert.equal(loaded.project.settings.synthesis_mode, synthMode);
      assert.equal(loaded.validatedProject.settings.synthesisMode, synthMode);
    }

    // 1b. Combined non-default settings survive metadata-only save, duplicate, export/import, and browser restart
    const hero = await store1.createProject({
      name: 'Crystal Lace Potion',
      projectData: buildProjectFixture({
        settings: {
          generation_strength: 0.42,
          interior_alpha_mode: 'lace_mesh',
          crop_detail_mode: 'force',
          synthesis_mode: 'layout_guided',
        },
      }),
    });

    // Metadata-only saveProject re-validates existing projectJson -> must preserve all 3 settings
    const renamedSave = await store1.saveProject(hero.id, { name: 'Crystal Lace Potion v2' });
    const afterMetaSave = JSON.parse(renamedSave.projectJson).settings;
    assert.equal(afterMetaSave.generation_strength, 0.42);
    assert.equal(afterMetaSave.interior_alpha_mode, 'lace_mesh');
    assert.equal(afterMetaSave.crop_detail_mode, 'force');
    assert.equal(afterMetaSave.synthesis_mode, 'layout_guided');

    // duplicateProject preserves all 3 settings independently
    const dup = await store1.duplicateProject(hero.id);
    const dupSettings = JSON.parse(dup.projectJson).settings;
    assert.equal(dupSettings.interior_alpha_mode, 'lace_mesh');
    assert.equal(dupSettings.crop_detail_mode, 'force');
    assert.equal(dupSettings.synthesis_mode, 'layout_guided');

    // exportProjectFileJson + importProjectFileJson interop preserves all 3 settings
    const exported = await store1.exportProjectFileJson(hero.id);
    const exportedParsed = JSON.parse(exported.jsonText);
    assert.equal(exportedParsed.settings.interior_alpha_mode, 'lace_mesh');
    assert.equal(exportedParsed.settings.crop_detail_mode, 'force');
    assert.equal(exportedParsed.settings.synthesis_mode, 'layout_guided');

    const importedPreview = importProjectFileJson(exported.jsonText, { name: 'Imported Copy' });
    assert.equal(importedPreview.project.settings.interior_alpha_mode, 'lace_mesh');
    assert.equal(importedPreview.project.settings.crop_detail_mode, 'force');
    assert.equal(importedPreview.project.settings.synthesis_mode, 'layout_guided');

    const standaloneExport = JSON.parse(exportProjectFileJson(importedPreview.project));
    assert.equal(standaloneExport.settings.interior_alpha_mode, 'lace_mesh');
    assert.equal(standaloneExport.settings.crop_detail_mode, 'force');
    assert.equal(standaloneExport.settings.synthesis_mode, 'layout_guided');

    // Invalid setting values are rejected cleanly without mutating the stored record
    for (const [key, badValue] of [
      ['interior_alpha_mode', 'opaque'],
      ['crop_detail_mode', 'ultra'],
      ['synthesis_mode', 'magic'],
    ]) {
      const badData = buildProjectFixture({
        settings: {
          interior_alpha_mode: 'lace_mesh',
          crop_detail_mode: 'force',
          synthesis_mode: 'layout_guided',
          [key]: badValue,
        },
      });
      await assert.rejects(
        () => store1.saveProject(hero.id, { projectData: badData }),
        (err) =>
          err instanceof ProjectLibraryError &&
          err.code === 'INVALID_PROJECT_DATA' &&
          err.details?.validationCode === 'INVALID_SETTINGS'
      );
    }

    // Simulated browser restart -> fresh ProjectLibraryStore reading same backingMap
    const store2 = new ProjectLibraryStore({
      adapter: createMemoryProjectLibraryAdapter({ backingMap }),
      now: nextNow,
    });
    try {
      const reopened = await store2.getProject(hero.id);
      assert.equal(reopened.project.settings.generation_strength, 0.42);
      assert.equal(reopened.project.settings.interior_alpha_mode, 'lace_mesh');
      assert.equal(reopened.project.settings.crop_detail_mode, 'force');
      assert.equal(reopened.project.settings.synthesis_mode, 'layout_guided');
      assert.equal(reopened.validatedProject.settings.interiorAlphaMode, 'lace_mesh');
      assert.equal(reopened.validatedProject.settings.cropDetailMode, 'force');
      assert.equal(reopened.validatedProject.settings.synthesisMode, 'layout_guided');
    } finally {
      store2.close();
    }
  } finally {
    store1.close();
  }
});

// =============================================================================
// 2. Backward Compatibility for Legacy Projects Without the 3 Settings Keys
// =============================================================================

test('Backward compatibility: opening legacy library records missing interior_alpha_mode, crop_detail_mode, synthesis_mode (or missing settings entirely) normalizes cleanly to defaults', async () => {
  const backingMap = new Map();

  // Construct two legacy records directly in backingMap (as if stored before this fix)
  const legacyWithSettings = buildProjectFixture({ layerId: 'layer_01' });
  delete legacyWithSettings.settings.interior_alpha_mode;
  delete legacyWithSettings.settings.crop_detail_mode;
  delete legacyWithSettings.settings.synthesis_mode;
  assert.equal('interior_alpha_mode' in legacyWithSettings.settings, false);
  assert.equal('crop_detail_mode' in legacyWithSettings.settings, false);
  assert.equal('synthesis_mode' in legacyWithSettings.settings, false);

  const legacyWithoutSettings = buildProjectFixture({ layerId: 'layer_01', omitSettings: true });
  assert.equal('settings' in legacyWithoutSettings, false);

  backingMap.set(
    'proj_legacy_partial',
    JSON.stringify({
      id: 'proj_legacy_partial',
      name: 'Legacy Partial Settings',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:00.000Z',
      thumbnailDataUrl: null,
      width: 64,
      height: 64,
      layerCount: 1,
      projectJson: JSON.stringify(legacyWithSettings),
    })
  );

  backingMap.set(
    'proj_legacy_no_settings',
    JSON.stringify({
      id: 'proj_legacy_no_settings',
      name: 'Legacy No Settings',
      createdAt: '2026-01-01T00:00:00.000Z',
      updatedAt: '2026-01-01T00:00:00.000Z',
      thumbnailDataUrl: null,
      width: 64,
      height: 64,
      layerCount: 1,
      projectJson: JSON.stringify(legacyWithoutSettings),
    })
  );

  const store = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
  });
  const harness = createLiveAppHarness();
  const timers = createFakeTimerHarness();

  try {
    // 2a. ProjectLibraryStore.getProject normalizes legacy partial settings to defaults
    const loadedPartial = await store.getProject('proj_legacy_partial');
    assert.equal(loadedPartial.project.settings.generation_strength, 0.65);
    assert.equal(loadedPartial.project.settings.interior_alpha_mode, 'preserve');
    assert.equal(loadedPartial.project.settings.crop_detail_mode, 'off');
    assert.equal(loadedPartial.project.settings.synthesis_mode, 'standard');

    // Creating a new project from legacy JSON without the 3 keys normalizes them into canonical projectJson
    const importedLegacy = await store.createProject({
      name: 'Imported Legacy',
      projectData: legacyWithSettings,
    });
    const canonicalSettings = JSON.parse(importedLegacy.projectJson).settings;
    assert.equal(canonicalSettings.interior_alpha_mode, 'preserve');
    assert.equal(canonicalSettings.crop_detail_mode, 'off');
    assert.equal(canonicalSettings.synthesis_mode, 'standard');

    // 2b. Opening both legacy projects via ProjectSessionCoordinator resets non-default live settings cleanly
    const coordinator = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 500,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });

    try {
      harness.generationSettings.setStrength(0.9);
      harness.generationSettings.setInteriorAlphaMode('lace_mesh');
      harness.generationSettings.setCropDetailMode('force');
      harness.generationSettings.setSynthesisMode('layout_guided');

      const openPartial = await coordinator.requestSwitchProject('proj_legacy_partial');
      assert.equal(openPartial.ok, true);
      assert.equal(harness.generationSettings.getStrengthOverride(), 0.65);
      assert.equal(harness.generationSettings.getInteriorAlphaMode(), 'preserve');
      assert.equal(harness.generationSettings.getCropDetailMode(), 'off');
      assert.equal(harness.generationSettings.getSynthesisMode(), 'standard');
      assert.equal(coordinator.isDirty, false);
      assert.equal(timers.pendingCount, 0);
      assert.equal(harness.autoPreview.tick({ reason: 'interval' }).dispatched.length, 0);

      // Mutate live settings again (without marking dirty by using silent) then open project with NO settings block
      harness.generationSettings.setInteriorAlphaMode('tinted_glass', { silent: true });
      harness.generationSettings.setCropDetailMode('auto', { silent: true });
      harness.generationSettings.setSynthesisMode('layout_guided', { silent: true });

      const openNoSettings = await coordinator.requestSwitchProject('proj_legacy_no_settings');
      assert.equal(openNoSettings.ok, true);
      assert.equal(harness.generationSettings.getStrengthOverride(), null);
      assert.equal(harness.generationSettings.getInteriorAlphaMode(), 'preserve');
      assert.equal(harness.generationSettings.getCropDetailMode(), 'off');
      assert.equal(harness.generationSettings.getSynthesisMode(), 'standard');
      assert.equal(coordinator.isDirty, false);
      assert.equal(timers.pendingCount, 0);
    } finally {
      coordinator.destroy();
    }
  } finally {
    harness.cleanup();
    store.close();
  }
});

// =============================================================================
// 3. ProjectSessionCoordinator Dirty-Flag & Debounced Auto-Save for All 3 Modes
// =============================================================================

test('ProjectSessionCoordinator: changing or resetting interior_alpha_mode, crop_detail_mode, or synthesis_mode marks dirty and auto-saves across reload while passive/non-persisted events do not', async () => {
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

    try {
      const created = await coordinator1.createAndOpenProject({
        name: 'Mode Sync Session',
        projectData: buildProjectFixture({ layerId: 'layer_01' }),
      });
      assert.equal(created.ok, true);
      assert.equal(coordinator1.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      // Non-persisted events MUST NOT mark dirty or schedule auto-save:
      // (a) Passive capabilities sync announcing #76/#77/#86/#108 support
      harness1.generationSettings.syncCapabilities({
        modes: {
          preview: {
            supported: true,
            defaults: { steps: 6, strength: 0.55 },
            limits: { strength: { min: 0.05, max: 1.0 } },
          },
          finish: {
            supported: true,
            defaults: { steps: 25, strength: 0.55 },
            limits: { strength: { min: 0.05, max: 1.0 } },
          },
        },
        features: {
          interior_alpha_translucency: true,
          crop_detail_refinement: true,
          layout_guided_synthesis: true,
          stream_diffusion: true,
        },
      });
      assert.equal(coordinator1.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      // (b) Session-only previewMode changes MUST NOT mark project dirty
      harness1.generationSettings.setPreviewMode('low_latency_sdxl');
      harness1.generationSettings.setPreviewMode('stream_diffusion');
      harness1.generationSettings.resetPreviewMode();
      assert.equal(coordinator1.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      // (c) No-op / invalid setters MUST NOT mark dirty
      harness1.generationSettings.setInteriorAlphaMode('preserve');
      harness1.generationSettings.setInteriorAlphaMode('invalid_mode');
      harness1.generationSettings.setCropDetailMode('off');
      harness1.generationSettings.setCropDetailMode('invalid_crop');
      harness1.generationSettings.setSynthesisMode('standard');
      harness1.generationSettings.setSynthesisMode('invalid_synth');
      assert.equal(coordinator1.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      // (d) settings:restore via fromJSON MUST NOT mark dirty
      harness1.generationSettings.fromJSON({
        generation_strength: 0.65,
        interior_alpha_mode: 'auto',
        crop_detail_mode: 'auto',
        synthesis_mode: 'layout_guided',
      });
      assert.equal(coordinator1.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      // Reset silently back to defaults before testing each persisted setting trigger individually
      harness1.generationSettings.fromJSON(
        {
          generation_strength: 0.65,
          interior_alpha_mode: 'preserve',
          crop_detail_mode: 'off',
          synthesis_mode: 'standard',
        },
        { silent: true }
      );

      // 3a. interiorAlphaChanged (change -> auto-save)
      harness1.generationSettings.setInteriorAlphaMode('lace_mesh');
      assert.equal(coordinator1.isDirty, true);
      assert.equal(timers.pendingCount, 1);
      await timers.runAll();
      assert.equal(coordinator1.isDirty, false);
      assert.equal(coordinator1.saveStatus, SAVE_STATUSES.SAVED);
      assert.equal(
        (await store1.getProject(created.projectId)).project.settings.interior_alpha_mode,
        'lace_mesh'
      );

      // 3b. cropDetailChanged (change -> auto-save; status leaves SAVED -> IDLE -> SAVED)
      harness1.generationSettings.setCropDetailMode('force');
      assert.equal(coordinator1.isDirty, true);
      assert.equal(coordinator1.saveStatus, SAVE_STATUSES.IDLE);
      assert.equal(timers.pendingCount, 1);
      await timers.runAll();
      assert.equal(coordinator1.isDirty, false);
      assert.equal(coordinator1.saveStatus, SAVE_STATUSES.SAVED);
      assert.equal(
        (await store1.getProject(created.projectId)).project.settings.crop_detail_mode,
        'force'
      );

      // 3c. synthesisModeChanged (change -> auto-save)
      harness1.generationSettings.setSynthesisMode('layout_guided');
      assert.equal(coordinator1.isDirty, true);
      assert.equal(coordinator1.saveStatus, SAVE_STATUSES.IDLE);
      assert.equal(timers.pendingCount, 1);
      await timers.runAll();
      assert.equal(coordinator1.isDirty, false);
      assert.equal(coordinator1.saveStatus, SAVE_STATUSES.SAVED);
      assert.equal(
        (await store1.getProject(created.projectId)).project.settings.synthesis_mode,
        'layout_guided'
      );

      // 3d. Reopen in a brand-new harness + store -> all 3 persisted modes restore cleanly
      const harness2 = createLiveAppHarness();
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

      try {
        const reopened = await coordinator2.requestSwitchProject(created.projectId);
        assert.equal(reopened.ok, true);
        assert.equal(harness2.generationSettings.getInteriorAlphaMode(), 'lace_mesh');
        assert.equal(harness2.generationSettings.getCropDetailMode(), 'force');
        assert.equal(harness2.generationSettings.getSynthesisMode(), 'layout_guided');
        assert.equal(coordinator2.isDirty, false);
        assert.equal(timers.pendingCount, 0);

        // 3e. Resetting each mode back to default ALSO marks dirty and persists back to library
        harness2.generationSettings.resetInteriorAlphaMode();
        assert.equal(coordinator2.isDirty, true);
        assert.equal(timers.pendingCount, 1);
        await timers.runAll();
        assert.equal(
          (await store2.getProject(created.projectId)).project.settings.interior_alpha_mode,
          'preserve'
        );

        harness2.generationSettings.resetCropDetailMode();
        assert.equal(coordinator2.isDirty, true);
        assert.equal(timers.pendingCount, 1);
        await timers.runAll();
        assert.equal(
          (await store2.getProject(created.projectId)).project.settings.crop_detail_mode,
          'off'
        );

        harness2.generationSettings.resetSynthesisMode();
        assert.equal(coordinator2.isDirty, true);
        assert.equal(timers.pendingCount, 1);
        await timers.runAll();
        assert.equal(
          (await store2.getProject(created.projectId)).project.settings.synthesis_mode,
          'standard'
        );
      } finally {
        coordinator2.destroy();
        store2.close();
        harness2.cleanup();
      }
    } finally {
      coordinator1.destroy();
      store1.close();
    }
  } finally {
    harness1.cleanup();
  }
});

// =============================================================================
// 4. Flush-on-Navigate/Switch & Unsaved Changes Prompts (Save / Discard / Cancel)
// =============================================================================

test('ProjectSessionCoordinator: returnToMenu() and requestSwitchProject() flush pending mode changes before debounce, and unsaved prompts honor save/discard/cancel', async () => {
  const backingMap = new Map();
  const timers = createFakeTimerHarness();
  const harness = createLiveAppHarness();

  const store = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter({ backingMap }),
  });

  try {
    const projectA = await store.createProject({
      name: 'Project A',
      projectData: buildProjectFixture({
        layerId: 'layer_01',
        settings: {
          interior_alpha_mode: 'preserve',
          crop_detail_mode: 'off',
          synthesis_mode: 'standard',
        },
      }),
    });
    const projectB = await store.createProject({
      name: 'Project B',
      projectData: buildProjectFixture({
        layerId: 'layer_01',
        pixelRgba: [40, 140, 220, 255],
        settings: {
          interior_alpha_mode: 'tinted_glass',
          crop_detail_mode: 'auto',
          synthesis_mode: 'standard',
        },
      }),
    });

    // 4a. Auto-save enabled: returnToMenu() and direct project switch flush pending setting changes
    const autoCoord = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: true,
      autoSaveDebounceMs: 1200,
      scheduleTimeout: timers.scheduleTimeout,
      clearTimeoutFn: timers.clearTimeoutFn,
    });

    try {
      await autoCoord.requestSwitchProject(projectA.id);
      harness.generationSettings.setInteriorAlphaMode('lace_mesh');
      harness.generationSettings.setCropDetailMode('force');
      harness.generationSettings.setSynthesisMode('layout_guided');
      assert.equal(autoCoord.isDirty, true);
      assert.equal(timers.pendingCount, 1);

      // Return to Main Menu BEFORE debounce timer runs -> flushes all 3 changes immediately!
      const menuRes = await autoCoord.returnToMenu();
      assert.equal(menuRes.ok, true);
      assert.equal(menuRes.autoSaveResult.ok, true);
      assert.equal(autoCoord.isDirty, false);
      assert.equal(timers.pendingCount, 0);

      const savedA = await store.getProject(projectA.id);
      assert.equal(savedA.project.settings.interior_alpha_mode, 'lace_mesh');
      assert.equal(savedA.project.settings.crop_detail_mode, 'force');
      assert.equal(savedA.project.settings.synthesis_mode, 'layout_guided');

      // Switch to Project B -> loads Project B's distinct settings cleanly
      const openB = await autoCoord.requestSwitchProject(projectB.id);
      assert.equal(openB.ok, true);
      assert.equal(harness.generationSettings.getInteriorAlphaMode(), 'tinted_glass');
      assert.equal(harness.generationSettings.getCropDetailMode(), 'auto');
      assert.equal(harness.generationSettings.getSynthesisMode(), 'standard');
      assert.equal(autoCoord.isDirty, false);

      // Modify ONLY crop_detail_mode on Project B and immediately switch back to Project A
      harness.generationSettings.setCropDetailMode('force');
      assert.equal(autoCoord.isDirty, true);
      const switchBackA = await autoCoord.requestSwitchProject(projectA.id);
      assert.equal(switchBackA.ok, true);
      assert.equal(harness.generationSettings.getInteriorAlphaMode(), 'lace_mesh');
      assert.equal(harness.generationSettings.getCropDetailMode(), 'force');
      assert.equal(harness.generationSettings.getSynthesisMode(), 'layout_guided');

      // Confirm Project B's crop_detail_mode change was flushed prior to switching
      const savedB = await store.getProject(projectB.id);
      assert.equal(savedB.project.settings.crop_detail_mode, 'force');
    } finally {
      autoCoord.destroy();
    }

    // 4b. Auto-save disabled: unsaved confirmation dialog triggers on setting-only changes
    const manualCoord = new ProjectSessionCoordinator({
      libraryStore: store,
      app: harness.app,
      decodePng: harness.decodePng,
      autoSaveEnabled: false,
    });

    try {
      await manualCoord.requestSwitchProject(projectB.id);
      assert.equal(manualCoord.isDirty, false);

      // Setting-only change (synthesis_mode) marks dirty and blocks unconfirmed switch
      harness.generationSettings.setSynthesisMode('layout_guided');
      assert.equal(manualCoord.isDirty, true);

      const blocked = await manualCoord.requestSwitchProject(projectA.id);
      assert.equal(blocked.ok, false);
      assert.equal(blocked.reason, 'unsaved_confirmation_required');
      assert.equal(manualCoord.activeProjectId, projectB.id);

      // Cancel keeps Project B active, dirty, and preserves modified setting in memory
      let promptCalls = 0;
      const cancelled = await manualCoord.requestSwitchProject(projectA.id, {
        onConfirmUnsaved: async (ctx) => {
          promptCalls += 1;
          assert.equal(ctx.activeProjectId, projectB.id);
          assert.equal(ctx.targetProjectId, projectA.id);
          return UNSAVED_DECISIONS.CANCEL;
        },
      });
      assert.equal(promptCalls, 1);
      assert.equal(cancelled.ok, false);
      assert.equal(cancelled.cancelled, true);
      assert.equal(manualCoord.activeProjectId, projectB.id);
      assert.equal(manualCoord.isDirty, true);
      assert.equal(harness.generationSettings.getSynthesisMode(), 'layout_guided');

      // Discard switches to Project A without persisting Project B's synthesis_mode change
      const discarded = await manualCoord.requestSwitchProject(projectA.id, {
        onConfirmUnsaved: async () => UNSAVED_DECISIONS.DISCARD,
      });
      assert.equal(discarded.ok, true);
      assert.equal(manualCoord.activeProjectId, projectA.id);
      assert.equal(
        (await store.getProject(projectB.id)).project.settings.synthesis_mode,
        'standard'
      );

      // Change ONLY interior_alpha_mode on Project A -> confirm SAVE persists it before switch
      harness.generationSettings.setInteriorAlphaMode('auto');
      assert.equal(manualCoord.isDirty, true);
      const savedAndSwitched = await manualCoord.requestSwitchProject(projectB.id, {
        onConfirmUnsaved: async () => UNSAVED_DECISIONS.SAVE,
      });
      assert.equal(savedAndSwitched.ok, true);
      assert.equal(manualCoord.activeProjectId, projectB.id);
      assert.equal(
        (await store.getProject(projectA.id)).project.settings.interior_alpha_mode,
        'auto'
      );
    } finally {
      manualCoord.destroy();
    }
  } finally {
    harness.cleanup();
    store.close();
  }
});
