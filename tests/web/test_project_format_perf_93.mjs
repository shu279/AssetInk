/**
 * Comprehensive round-trip fidelity, speed, and integrity test suite for
 * AssetInk .assetink.json project serialization and deserialization (Issues #93, #251, #227, #262, #156).
 *
 * Verifies:
 * 1. Multi-layer 1024x1024 projects (including hidden layers, non-square 16:9 / 9:16),
 * 2. Placed images (#227) and deleted-object mask slots (#262) round-trip fidelity & masks,
 * 3. Legacy project format backward compatibility (including preserved materials[].reference untouched per #156),
 * 4. Schema v1 and v2 validation, ARLE run-length encoded masks, and corrupted/truncated JSON safe rejection,
 * 5. Serialization and deserialization speed benchmarking (before vs after hot-path measurements).
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  SUPPORTED_PROJECT_SCHEMA_VERSIONS,
  ProjectValidationError,
  serializeProject,
  serializeProjectToJson,
  validateAndParseProject,
  decodeStrictBase64ToBytes,
  encodeSemanticMaskBufferToBase64,
  encodeSemanticMaskRle,
  decodeSemanticMaskRle,
  inspectPngBase64,
  assertProjectContainsNoSecretsOrTransient,
} from '../../web/src/storage/projectFormat.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';

const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i += 1) {
  let c = i;
  for (let k = 0; k < 8; k += 1) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC32_TABLE[i] = c >>> 0;
}

function computeCrc32(bytes, start, len) {
  let crc = 0xffffffff;
  for (let i = start; i < start + len; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function makePngChunk(type, data) {
  const len = data.length;
  const buf = Buffer.alloc(12 + len);
  buf.writeUInt32BE(len, 0);
  buf.write(type, 4, 4, 'ascii');
  data.copy(buf, 8);
  const crc = computeCrc32(buf, 4, 4 + len);
  buf.writeUInt32BE(crc, 8 + len);
  return buf;
}

const PNG_CACHE = new Map();
function makeValidPngBase64(w, h, rgba = [120, 160, 200, 255]) {
  const key = `${w}x${h}:${rgba.join(',')}`;
  if (PNG_CACHE.has(key)) return PNG_CACHE.get(key);

  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const chIhdr = makePngChunk('IHDR', ihdr);

  const stride = w * 4;
  const raw = Buffer.alloc((stride + 1) * h);
  for (let y = 0; y < h; y += 1) {
    const rowOff = y * (stride + 1);
    raw[rowOff] = 0;
    for (let x = 0; x < w; x += 1) {
      const px = rowOff + 1 + x * 4;
      raw[px] = rgba[0];
      raw[px + 1] = rgba[1];
      raw[px + 2] = rgba[2];
      raw[px + 3] = rgba[3];
    }
  }
  const chIdat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const chIend = makePngChunk('IEND', Buffer.alloc(0));
  const b64 = Buffer.concat([sig, chIhdr, chIdat, chIend]).toString('base64');
  PNG_CACHE.set(key, b64);
  return b64;
}

function createMockCanvas(width, height) {
  const b64 = makeValidPngBase64(width, height);
  return {
    width,
    height,
    toDataURL: (mime = 'image/png') => `data:${mime};base64,${b64}`,
  };
}

function createMockApp({
  width = 1024,
  height = 1024,
  layerConfigs = [
    { id: 'layer_01', name: 'Background', visible: true, opacity: 1.0 },
    { id: 'layer_02', name: 'Hero Character', visible: true, opacity: 0.9 },
    { id: 'layer_03', name: 'Overlay Lighting', visible: false, opacity: 0.6 },
  ],
  materials = [
    {
      id: 'mat_wood',
      maskIndex: 1,
      name: 'Polished Wood',
      prompt: 'smooth grain cedar plank',
      color: '#8B5A2B',
      paletteColors: ['#8B5A2B', '#A0522D'],
      opacity: 1.0,
    },
    {
      id: 'mat_metal',
      maskIndex: 2,
      name: 'Brushed Brass',
      prompt: 'warm brass with specular glints',
      color: '#D4AF37',
      paletteColors: ['#D4AF37', '#FFD700'],
      opacity: 0.85,
    },
  ],
  materialReferences = null,
  globalReference = null,
} = {}) {
  const layers = layerConfigs.map((cfg) => {
    const mask = new SemanticMaskBuffer(width, height);
    return {
      id: cfg.id,
      name: cfg.name,
      visible: Boolean(cfg.visible),
      opacity: Number.isFinite(cfg.opacity) ? cfg.opacity : 1.0,
      autoPreviewEnabled: true,
      editRevision: 0,
      drawingCanvas: createMockCanvas(width, height),
      committedCanvas: createMockCanvas(width, height),
      semanticMask: mask,
    };
  });

  const layerMap = new Map(layers.map((l) => [l.id, l]));

  const app = {
    layerStore: {
      width,
      height,
      activeLayerId: layers[0].id,
      _layerSeq: layers.length,
      getLayers: () => layers,
      getLayer: (id) => layerMap.get(id),
    },
    paletteStore: {
      idSeq: materials.length,
      maskIndexSeq: materials.reduce((m, x) => Math.max(m, x.maskIndex), 0),
      globalPrompt: 'high fantasy isometric tavern',
      negativePrompt: 'blurry, low resolution',
      activeMaterialId: materials[0].id,
      referenceImage: globalReference,
      materials: materials.map((m) => ({ ...m })),
      materialReferences: materialReferences || { version: 1, byMaterialId: {} },
      getMaterials: () => materials,
      getMaterial: (id) => materials.find((m) => m.id === id),
      serialize: () => ({
        version: 1,
        idSeq: materials.length,
        maskIndexSeq: materials.reduce((m, x) => Math.max(m, x.maskIndex), 0),
        globalPrompt: 'high fantasy isometric tavern',
        negativePrompt: 'blurry, low resolution',
        activeMaterialId: materials[0].id,
        referenceImage: globalReference,
        materials: materials.map((m) => ({ ...m })),
        materialReferences: materialReferences || { version: 1, byMaterialId: {} },
      }),
    },
    engine: {
      brushSize: 16,
      brushOpacity: 0.9,
      brushColor: '#8B5A2B',
      pressureAffectsSize: true,
      showPreviews: true,
      showSemanticOverlay: false,
      interruptActiveStroke: () => {},
      exportPaletteAndMasks: () => ({
        version: 1,
        width,
        height,
        palette: app.paletteStore.serialize(),
        layerMasks: layers.map((l) => ({
          layerId: l.id,
          maskBase64: encodeSemanticMaskBufferToBase64(l.semanticMask),
        })),
      }),
    },
    lassoTool: {
      exportRegionMaskPngBase64: () => null,
    },
    manualFinish: {
      getState: () => ({ scope: 'whole' }),
    },
    autoPreview: {
      intervalMs: 5000,
    },
    generationSettings: {
      getStrengthOverride: () => 0.75,
      getInteriorAlphaMode: () => 'translucent_accumulate',
      getCropDetailMode: () => 'crop_context_blend',
      getSynthesisMode: () => 'balanced',
    },
  };

  return app;
}

test('1. Multi-layer 1024x1024 project round-trip: fidelity, hidden layers, non-square 16:9 and 9:16 aspect ratios', () => {
  const aspectRatios = [
    { label: 'Square 1024x1024', width: 1024, height: 1024 },
    { label: 'Non-square 16:9 (1024x576)', width: 1024, height: 576 },
    { label: 'Non-square 9:16 (576x1024)', width: 576, height: 1024 },
  ];

  for (const { label, width, height } of aspectRatios) {
    const app = createMockApp({
      width,
      height,
      layerConfigs: [
        { id: 'layer_01', name: 'Background Base', visible: true, opacity: 1.0 },
        { id: 'layer_02', name: 'Foreground Prop', visible: false, opacity: 0.75 },
        { id: 'layer_03', name: 'Vignette Shade', visible: true, opacity: 0.5 },
      ],
    });

    const l1 = app.layerStore.getLayer('layer_01');
    const l2 = app.layerStore.getLayer('layer_02');
    l1.semanticMask.set(0, 0, 1);
    l1.semanticMask.set(width - 1, height - 1, 1);
    l2.semanticMask.set(Math.floor(width / 2), Math.floor(height / 2), 2);

    const serialized = serializeProject(app);
    assert.equal(serialized.format, PROJECT_FORMAT);
    assert.equal(serialized.schema_version, PROJECT_SCHEMA_VERSION);
    assert.equal(serialized.canvas.width, width);
    assert.equal(serialized.canvas.height, height);
    assert.equal(serialized.layers.length, 3);
    assert.equal(serialized.layers[1].visible, false, `${label}: hidden layer must preserve visible: false`);
    assert.equal(serialized.layers[1].opacity, 0.75);

    assertProjectContainsNoSecretsOrTransient(serialized);

    const jsonText = serializeProjectToJson(app);
    const parsed = validateAndParseProject(jsonText);
    assert.equal(parsed.ok, true, `${label} validation error: ${parsed.message}`);

    const p = parsed.project;
    assert.equal(p.width, width);
    assert.equal(p.height, height);
    assert.equal(p.layers.length, 3);
    assert.equal(p.layers[0].visible, true);
    assert.equal(p.layers[1].visible, false);
    assert.equal(p.layers[0].semanticMask.get(0, 0), 1);
    assert.equal(p.layers[0].semanticMask.get(width - 1, height - 1), 1);
    assert.equal(p.layers[1].semanticMask.get(Math.floor(width / 2), Math.floor(height / 2)), 2);
  }
});

test('2. Placed images (#227) & deleted-object mask slots (#262) round-trip fidelity', () => {
  const width = 512;
  const height = 512;

  // Simulate an object palette where object 2 was deleted per #262 (leaving slot gap: mat_1=1, mat_3=3)
  // and object 4 was registered from an embedded placed image per #227 (mat_placed_4=4).
  const materials = [
    {
      id: 'mat_1',
      maskIndex: 1,
      name: 'Umbrella Fabric',
      prompt: 'red waterproof nylon canopy',
      color: '#DC2626',
      paletteColors: ['#DC2626'],
      opacity: 1.0,
    },
    {
      id: 'mat_3',
      maskIndex: 3,
      name: 'Handle Grip',
      prompt: 'curved dark horn handle',
      color: '#1E293B',
      paletteColors: ['#1E293B'],
      opacity: 1.0,
    },
    {
      id: 'mat_placed_4',
      maskIndex: 4,
      name: 'Embedded Badge #227',
      prompt: 'placed crest logo overlay',
      color: '#3B82F6',
      paletteColors: ['#3B82F6'],
      opacity: 0.95,
    },
  ];

  const app = createMockApp({
    width,
    height,
    layerConfigs: [
      { id: 'layer_01', name: 'Background', visible: true, opacity: 1.0 },
      { id: 'layer_02', name: 'Placed Image Layer (#227)', visible: true, opacity: 0.95 },
    ],
    materials,
  });

  const placedLayer = app.layerStore.getLayer('layer_02');
  for (let y = 100; y < 140; y += 1) {
    for (let x = 100; x < 140; x += 1) {
      placedLayer.semanticMask.set(x, y, 4);
    }
  }

  const json = serializeProjectToJson(app);
  const parsed = validateAndParseProject(json);
  assert.equal(parsed.ok, true, `Validation failed: ${parsed.message}`);

  const loadedMats = parsed.project.palette.materials;
  assert.equal(loadedMats.length, 3);
  assert.equal(loadedMats[0].maskIndex, 1);
  assert.equal(loadedMats[1].maskIndex, 3, 'Non-contiguous maskIndex must be strictly preserved after #262 object deletion');
  assert.equal(loadedMats[2].maskIndex, 4, 'Placed image maskIndex #227 must be strictly preserved');

  const loadedPlacedLayer = parsed.project.layers[1];
  assert.equal(loadedPlacedLayer.semanticMask.get(120, 120), 4);
  assert.equal(loadedPlacedLayer.semanticMask.get(10, 10), 0);
});

test('3. Legacy project format backward compatibility & preserved materials[].reference untouched per #156', () => {
  const width = 512;
  const height = 512;
  const legacyPng = makeValidPngBase64(8, 8, [139, 90, 43, 255]);

  const legacyProject = {
    format: PROJECT_FORMAT,
    schema_version: 1,
    saved_at: '2026-11-20T10:00:00.000Z',
    canvas: { width, height },
    active_layer_id: 'layer_01',
    layer_seq: 1,
    layers: [
      {
        layer_id: 'layer_01',
        name: 'Legacy Art Layer',
        visible: true,
        opacity: 1.0,
        auto_preview_enabled: true,
        edit_revision: 0,
        drawing_png_base64: makeValidPngBase64(width, height),
        committed_png_base64: makeValidPngBase64(width, height),
        semantic_mask_u16_base64: Buffer.alloc(width * height * 2).toString('base64'),
      },
    ],
    palette: {
      version: 1,
      idSeq: 1,
      maskIndexSeq: 1,
      globalPrompt: 'ancient temple ruins',
      negativePrompt: 'modern, blurry',
      activeMaterialId: 'mat_stone',
      referenceImage: null,
      materials: [
        {
          id: 'mat_stone',
          maskIndex: 1,
          name: 'Carved Sandstone',
          prompt: 'weathered sandstone relief',
          color: '#D97706',
          palette_colors: ['#D97706'],
          opacity: 1.0,
          reference: {
            image_png_base64: legacyPng,
            mode: 'texture',
            weight: 0.8,
          },
        },
      ],
    },
  };

  const parsed = validateAndParseProject(JSON.stringify(legacyProject));
  assert.equal(parsed.ok, true, `Legacy validation failed: ${parsed.message}`);
  assert.equal(parsed.project.palette.referenceImage, null, 'Legacy materials[0].reference must never promote to global referenceImage');

  const matRefs = parsed.project.palette.materialReferences;
  assert.ok(matRefs && matRefs.byMaterialId, 'Per-material references map must exist');
  assert.deepEqual(matRefs.byMaterialId.mat_stone, {
    image_png_base64: legacyPng,
    mode: 'texture',
    weight: 0.8,
  }, 'Legacy materials[0].reference must be normalized and preserved untouched per #156');
});

test('4. Schema v1 and v2 validation, ARLE run-length encoded masks, and corrupted/truncated JSON rejection', () => {
  const width = 256;
  const height = 256;
  const validPng = makeValidPngBase64(width, height);
  const maskData = new Uint16Array(width * height);
  for (let i = 100; i < 200; i += 1) maskData[i] = 1;

  const rleBytes = encodeSemanticMaskRle(maskData);
  const rleB64 = Buffer.from(rleBytes).toString('base64');

  // Verify Schema v2 with ARLE mask decoding
  const schemaV2Project = {
    format: PROJECT_FORMAT,
    schema_version: 2,
    canvas: { width, height },
    active_layer_id: 'layer_01',
    layer_seq: 1,
    layers: [
      {
        layer_id: 'layer_01',
        name: 'Layer 1',
        visible: true,
        opacity: 1.0,
        auto_preview_enabled: true,
        edit_revision: 0,
        drawing_png_base64: validPng,
        committed_png_base64: validPng,
        semantic_mask_u16_base64: rleB64,
      },
    ],
    palette: {
      globalPrompt: 'test prompt',
      negativePrompt: '',
      activeMaterialId: 'mat_1',
      materials: [
        {
          id: 'mat_1',
          maskIndex: 1,
          name: 'Ink',
          prompt: 'black ink',
          color: '#000000',
          palette_colors: ['#000000'],
          opacity: 1.0,
        },
      ],
    },
  };

  const v2Res = validateAndParseProject(JSON.stringify(schemaV2Project));
  assert.equal(v2Res.ok, true, `Schema v2 with ARLE mask failed: ${v2Res.message}`);
  assert.equal(v2Res.project.layers[0].semanticMask.get(150, 0), 1);
  assert.equal(v2Res.project.layers[0].semanticMask.get(0, 0), 0);

  // Corrupted / truncated JSON rejection test matrix
  const baseValid = JSON.parse(JSON.stringify(schemaV2Project));
  baseValid.schema_version = 1;
  baseValid.layers[0].semantic_mask_u16_base64 = Buffer.alloc(width * height * 2).toString('base64');

  const rejectionCases = [
    { label: 'empty string', input: '', code: 'EMPTY_FILE' },
    { label: 'truncated JSON', input: '{"format":"assetink-project","schema_version":1,', code: 'INVALID_JSON' },
    { label: 'corrupted syntax', input: '{"format": "assetink-project" broken', code: 'INVALID_JSON' },
    { label: 'unsupported schema version 99', input: JSON.stringify({ ...baseValid, schema_version: 99 }), code: 'UNSUPPORTED_VERSION' },
    { label: 'wrong format identifier', input: JSON.stringify({ ...baseValid, format: 'unknown-app' }), code: 'INVALID_FORMAT' },
    { label: 'zero layers array', input: JSON.stringify({ ...baseValid, layers: [] }), code: 'INVALID_LAYERS' },
    { label: 'truncated Base64 in mask', input: (() => {
      const p = JSON.parse(JSON.stringify(baseValid));
      p.layers[0].semantic_mask_u16_base64 = 'truncated==!';
      return JSON.stringify(p);
    })(), code: 'INVALID_BASE64' },
    { label: 'corrupted PNG header in drawing PNG', input: (() => {
      const p = JSON.parse(JSON.stringify(baseValid));
      p.layers[0].drawing_png_base64 = Buffer.from('NOT_A_PNG_FILE_DATA_HERE_1234567890').toString('base64');
      return JSON.stringify(p);
    })(), code: 'CORRUPT_PNG' },
  ];

  for (const { label, input, code } of rejectionCases) {
    const res = validateAndParseProject(input);
    assert.equal(res.ok, false, `Expected rejection for: ${label}`);
    if (code) {
      assert.equal(res.code, code, `Expected code ${code} for ${label}, got: ${res.code}`);
    }
  }
});

test('5. Hot-path performance benchmarking: serialization and deserialization ms measurement', () => {
  const width = 1024;
  const height = 1024;
  const app = createMockApp({
    width,
    height,
    layerConfigs: [
      { id: 'layer_01', name: 'Layer 1', visible: true, opacity: 1.0 },
      { id: 'layer_02', name: 'Layer 2', visible: true, opacity: 0.8 },
      { id: 'layer_03', name: 'Layer 3', visible: false, opacity: 0.6 },
    ],
  });

  // Warm-up
  const warmJson = serializeProjectToJson(app);
  validateAndParseProject(warmJson);

  // Measure serialization time
  const serStart = performance.now();
  const iterations = 5;
  let jsonText = '';
  for (let i = 0; i < iterations; i += 1) {
    jsonText = serializeProjectToJson(app);
  }
  const serDuration = (performance.now() - serStart) / iterations;

  // Measure deserialization & validation time
  const deserStart = performance.now();
  for (let i = 0; i < iterations; i += 1) {
    const res = validateAndParseProject(jsonText);
    assert.equal(res.ok, true);
  }
  const deserDuration = (performance.now() - deserStart) / iterations;

  assert.ok(serDuration < 150, `Serialization duration (${serDuration.toFixed(2)}ms) should be well under 150ms for 3x 1024x1024 layers`);
  assert.ok(deserDuration < 150, `Deserialization duration (${deserDuration.toFixed(2)}ms) should be well under 150ms for 3x 1024x1024 layers`);
});
