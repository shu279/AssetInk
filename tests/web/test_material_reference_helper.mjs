import assert from 'node:assert/strict';
import test from 'node:test';
import zlib from 'node:zlib';

import {
  DEFAULT_MATERIAL_REFERENCE_MODE,
  DEFAULT_MATERIAL_REFERENCE_WEIGHT,
  MaterialReferenceRegistry,
  VALID_MATERIAL_REFERENCE_MODES,
  computeMaterialReferenceFingerprint,
  inspectMaterialReferencePngBase64,
  normalizeMaterialReference,
} from '../../web/src/canvas/materialReferenceHelper.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const CRC_TABLE = (() => {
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

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i += 1) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function packChunk(typeStr, dataBuf) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(dataBuf.length, 0);
  const type = Buffer.from(typeStr, 'ascii');
  const crcInput = Buffer.concat([type, dataBuf]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([len, type, dataBuf, crcBuf]);
}

function makePngBase64(width, height, pixelBytes, { colorType = 6, bitDepth = 8 } = {}) {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = bitDepth;
  ihdr[9] = colorType;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 1;
  const rowLen = width * bpp;
  const raw = Buffer.alloc((rowLen + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const dst = y * (rowLen + 1);
    raw[dst] = 0;
    for (let x = 0; x < width; x += 1) {
      for (let c = 0; c < bpp; c += 1) {
        raw[dst + 1 + x * bpp + c] = pixelBytes[c];
      }
    }
  }

  const idat = zlib.deflateSync(raw);
  const png = Buffer.concat([
    PNG_SIG,
    packChunk('IHDR', ihdr),
    packChunk('IDAT', idat),
    packChunk('IEND', Buffer.alloc(0)),
  ]);
  return png.toString('base64');
}

const WOOD_PNG = makePngBase64(4, 4, [139, 90, 43, 255]);
const METAL_PNG = makePngBase64(4, 4, [186, 196, 208, 255]);
const LACE_A_PNG = makePngBase64(4, 4, [255, 212, 212, 255]);
const LACE_B_PNG = makePngBase64(4, 4, [255, 164, 196, 220]);
const GLOBAL_PNG = makePngBase64(4, 4, [40, 60, 110, 255]);

test('normalizeMaterialReference validates raw 8-bit RGBA PNG, mode, and clamps weight', () => {
  assert.deepEqual([...VALID_MATERIAL_REFERENCE_MODES], ['style', 'texture', 'pattern']);

  // Cleared states return null
  assert.equal(normalizeMaterialReference(null), null);
  assert.equal(normalizeMaterialReference(undefined), null);
  assert.equal(normalizeMaterialReference({ image_png_base64: '' }), null);
  assert.equal(normalizeMaterialReference({ image_png_base64: null }), null);

  // Defaults & clamping
  const defaults = normalizeMaterialReference({ image_png_base64: WOOD_PNG });
  assert.deepEqual(defaults, {
    image_png_base64: WOOD_PNG,
    mode: DEFAULT_MATERIAL_REFERENCE_MODE,
    weight: DEFAULT_MATERIAL_REFERENCE_WEIGHT,
  });

  assert.equal(
    normalizeMaterialReference({ image_png_base64: WOOD_PNG, mode: 'PATTERN', weight: 1.8 }).weight,
    1
  );
  assert.equal(
    normalizeMaterialReference({ image_png_base64: WOOD_PNG, mode: 'PATTERN', weight: 1.8 }).mode,
    'pattern'
  );
  assert.equal(
    normalizeMaterialReference({ image_png_base64: WOOD_PNG, mode: 'style', weight: -0.4 }).weight,
    0
  );
  assert.equal(
    normalizeMaterialReference({ image_png_base64: WOOD_PNG, mode: 'unknown', weight: Number.NaN }).mode,
    DEFAULT_MATERIAL_REFERENCE_MODE
  );
  assert.equal(
    normalizeMaterialReference({ image_png_base64: WOOD_PNG, mode: 'style', weight: true }).weight,
    DEFAULT_MATERIAL_REFERENCE_WEIGHT
  );

  // Rejects data: URI prefix, malformed Base64, bad CRC, trailing bytes, and non-RGBA PNG
  assert.equal(
    normalizeMaterialReference({ image_png_base64: `data:image/png;base64,${WOOD_PNG}`, mode: 'texture', weight: 0.5 }),
    null
  );
  assert.equal(
    normalizeMaterialReference({ image_png_base64: '!!!invalid-b64!!!', mode: 'texture', weight: 0.5 }),
    null
  );

  const corruptBuf = Buffer.from(WOOD_PNG, 'base64');
  corruptBuf[corruptBuf.length - 1] ^= 0xff;
  assert.equal(inspectMaterialReferencePngBase64(corruptBuf.toString('base64')).reason, 'crc_mismatch');
  assert.equal(normalizeMaterialReference({ image_png_base64: corruptBuf.toString('base64') }), null);

  const trailingBuf = Buffer.concat([Buffer.from(WOOD_PNG, 'base64'), Buffer.from([1, 2, 3])]);
  assert.equal(inspectMaterialReferencePngBase64(trailingBuf.toString('base64')).reason, 'trailing_bytes');
  assert.equal(normalizeMaterialReference({ image_png_base64: trailingBuf.toString('base64') }), null);

  const rgbPng = makePngBase64(4, 4, [139, 90, 43], { colorType: 2, bitDepth: 8 });
  assert.equal(inspectMaterialReferencePngBase64(rgbPng).reason, 'not_rgba_8bit');
  assert.equal(normalizeMaterialReference({ image_png_base64: rgbPng }), null);
});

test('3-material independent references: replace, weight edit, clear without mutating others', () => {
  const reg = new MaterialReferenceRegistry();
  const events = [];
  const unsubscribe = reg.subscribe((ev) => events.push(ev.type));

  const rWood = reg.set('mat_wood', { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.75 });
  const rMetal = reg.set('mat_metal', { image_png_base64: METAL_PNG, mode: 'style', weight: 0.5 });
  const rLace = reg.set('mat_lace', { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.85 });

  assert.equal(rWood.ok, true);
  assert.equal(rMetal.ok, true);
  assert.equal(rLace.ok, true);
  assert.equal(reg.getRevision('mat_wood'), 1);
  assert.equal(reg.getRevision('mat_metal'), 1);
  assert.equal(reg.getRevision('mat_lace'), 1);

  // Returned object is a defensive clone
  const woodCopy = reg.get('mat_wood');
  woodCopy.weight = 0.01;
  assert.equal(reg.get('mat_wood').weight, 0.75);

  // Replace mat_lace image & adjust weight -> wood & metal stay identical
  const rLace2 = reg.set('mat_lace', { image_png_base64: LACE_B_PNG, mode: 'pattern', weight: 0.9 });
  assert.equal(rLace2.changed, true);
  assert.equal(reg.getRevision('mat_lace'), 2);
  assert.equal(reg.getRevision('mat_wood'), 1);
  assert.equal(reg.getRevision('mat_metal'), 1);

  const wRes = reg.setWeight('mat_lace', 0.42);
  assert.equal(wRes.ok, true);
  assert.equal(wRes.changed, true);
  assert.equal(reg.get('mat_lace').weight, 0.42);
  assert.equal(reg.getRevision('mat_lace'), 3);
  assert.equal(reg.get('mat_wood').weight, 0.75);
  assert.equal(reg.get('mat_metal').weight, 0.5);

  // Invalid set does not corrupt existing mat_lace entry
  const badRes = reg.set('mat_lace', { image_png_base64: 'not-png' });
  assert.equal(badRes.ok, false);
  assert.equal(reg.get('mat_lace').image_png_base64, LACE_B_PNG);
  assert.equal(reg.getRevision('mat_lace'), 3);

  // Clear mat_lace -> monotonically bumps revision and leaves wood & metal intact
  const clearRes = reg.clear('mat_lace');
  assert.equal(clearRes.ok, true);
  assert.equal(clearRes.changed, true);
  assert.equal(reg.get('mat_lace'), null);
  assert.equal(reg.getRevision('mat_lace'), 4);
  assert.equal(reg.get('mat_wood').image_png_base64, WOOD_PNG);
  assert.equal(reg.get('mat_metal').image_png_base64, METAL_PNG);

  // Clearing an already-cleared material is a no-op
  const clearAgain = reg.clear('mat_lace');
  assert.equal(clearAgain.changed, false);
  assert.equal(reg.getRevision('mat_lace'), 4);

  unsubscribe();
  assert.ok(events.includes('material:reference:set'));
  assert.ok(events.includes('material:reference:weight'));
  assert.ok(events.includes('material:reference:clear'));
});

test('same-color collision immunity, rename immunity, and cross-layer sharing by material.id', () => {
  const reg = new MaterialReferenceRegistry();
  const matWoodA = { id: 'mat_wood_a', name: 'Oak Wood', color: '#8B5A2B' };
  const matLeatherB = { id: 'mat_leather_b', name: 'Brown Leather', color: '#8B5A2B' };

  reg.set(matWoodA.id, { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 });
  reg.set(matLeatherB.id, { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.4 });

  // Same #8B5A2B hex color, zero collision
  assert.equal(reg.get(matWoodA.id).image_png_base64, WOOD_PNG);
  assert.equal(reg.get(matLeatherB.id).image_png_base64, LACE_A_PNG);
  assert.equal(reg.get(matWoodA.id).weight, 0.7);
  assert.equal(reg.get(matLeatherB.id).weight, 0.4);

  // Rename immunity: changing material.name preserves reference, revision, and fingerprint
  const fpBeforeRename = computeMaterialReferenceFingerprint([matWoodA], reg);
  const revBeforeRename = reg.getRevision(matWoodA.id);
  const matWoodRenamed = { ...matWoodA, name: 'Aged Cedar Handle' };
  assert.equal(reg.get(matWoodRenamed.id).image_png_base64, WOOD_PNG);
  assert.equal(reg.getRevision(matWoodRenamed.id), revBeforeRename);
  assert.equal(computeMaterialReferenceFingerprint([matWoodRenamed], reg), fpBeforeRename);

  // Cross-layer sharing: two layers referencing mat_wood_a share its reference automatically
  const layer1Materials = [matWoodRenamed];
  const layer2Materials = [matWoodRenamed, matLeatherB];

  const layer1FieldBefore = reg.buildApiMaterialField(layer1Materials[0].id);
  const layer2FieldBefore = reg.buildApiMaterialField(layer2Materials[0].id);
  assert.deepEqual(layer1FieldBefore.reference_image, layer2FieldBefore.reference_image);

  const fpLayer1Before = computeMaterialReferenceFingerprint(layer1Materials, reg);
  const fpLayer2Before = computeMaterialReferenceFingerprint(layer2Materials, reg);

  reg.setWeight('mat_wood_a', 0.95);
  assert.equal(reg.buildApiMaterialField(layer1Materials[0].id).reference_image.weight, 0.95);
  assert.equal(reg.buildApiMaterialField(layer2Materials[0].id).reference_image.weight, 0.95);
  assert.notEqual(computeMaterialReferenceFingerprint(layer1Materials, reg), fpLayer1Before);
  assert.notEqual(computeMaterialReferenceFingerprint(layer2Materials, reg), fpLayer2Before);
});

test('selective fingerprint invalidation: updating lace does NOT invalidate wood-only or metal-only layers', () => {
  const reg = new MaterialReferenceRegistry();
  const matWood = { id: 'mat_wood', name: 'Wood', color: '#8B5A2B' };
  const matMetal = { id: 'mat_metal', name: 'Metal', color: '#B0B8C1' };
  const matLace = { id: 'mat_lace', name: 'Lace', color: '#FFD4D4' };

  reg.set('mat_wood', { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 });
  reg.set('mat_metal', { image_png_base64: METAL_PNG, mode: 'style', weight: 0.5 });
  reg.set('mat_lace', { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.8 });

  const woodLayer = [matWood];
  const metalLayer = [matMetal];
  const mixedLayer = [matWood, matLace];
  const mixedLayerReversed = [matLace, matWood];
  const emptyLayer = [];

  const fpWood0 = computeMaterialReferenceFingerprint(woodLayer, reg);
  const fpMetal0 = computeMaterialReferenceFingerprint(metalLayer, reg);
  const fpMixed0 = computeMaterialReferenceFingerprint(mixedLayer, reg);
  const fpEmpty0 = computeMaterialReferenceFingerprint(emptyLayer, reg);

  // Order-independent & zero raw Base64 in fingerprint string
  assert.equal(fpMixed0, computeMaterialReferenceFingerprint(mixedLayerReversed, reg));
  assert.ok(!fpMixed0.includes(WOOD_PNG));
  assert.ok(!fpMixed0.includes(LACE_A_PNG));

  // 1) Replace lace image -> ONLY mixedLayer changes
  reg.set('mat_lace', { image_png_base64: LACE_B_PNG, mode: 'pattern', weight: 0.8 });
  const fpMixed1 = computeMaterialReferenceFingerprint(mixedLayer, reg);
  assert.equal(computeMaterialReferenceFingerprint(woodLayer, reg), fpWood0);
  assert.equal(computeMaterialReferenceFingerprint(metalLayer, reg), fpMetal0);
  assert.equal(computeMaterialReferenceFingerprint(emptyLayer, reg), fpEmpty0);
  assert.notEqual(fpMixed1, fpMixed0);

  // 2) Change lace weight -> ONLY mixedLayer changes
  reg.setWeight('mat_lace', 0.35);
  const fpMixed2 = computeMaterialReferenceFingerprint(mixedLayer, reg);
  assert.equal(computeMaterialReferenceFingerprint(woodLayer, reg), fpWood0);
  assert.equal(computeMaterialReferenceFingerprint(metalLayer, reg), fpMetal0);
  assert.notEqual(fpMixed2, fpMixed1);

  // 3) Clear lace reference -> ONLY mixedLayer changes
  reg.clear('mat_lace');
  const fpMixed3 = computeMaterialReferenceFingerprint(mixedLayer, reg);
  assert.equal(computeMaterialReferenceFingerprint(woodLayer, reg), fpWood0);
  assert.equal(computeMaterialReferenceFingerprint(metalLayer, reg), fpMetal0);
  assert.notEqual(fpMixed3, fpMixed2);
});

test('unsupported-server guard blocks per-material references and NEVER promotes globally', () => {
  const reg = new MaterialReferenceRegistry();
  reg.set('mat_wood', { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 });
  reg.set('mat_lace', { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.85 });

  // Supported server passes through cleanly
  const okField = reg.buildApiMaterialField('mat_lace', { serverSupportsReference: true });
  assert.equal(okField.applied, true);
  assert.equal(okField.blocked, false);
  assert.equal(okField.warning, null);
  assert.equal(okField.promotesToGlobal, false);
  assert.deepEqual(okField.reference_image, {
    image_png_base64: LACE_A_PNG,
    mode: 'pattern',
    weight: 0.85,
  });

  // Unsupported server via boolean flag
  const blockedFlag = reg.buildApiMaterialField('mat_lace', { serverSupportsReference: false });
  assert.equal(blockedFlag.reference_image, null);
  assert.equal(blockedFlag.applied, false);
  assert.equal(blockedFlag.blocked, true);
  assert.equal(blockedFlag.promotesToGlobal, false);
  assert.match(blockedFlag.warning, /mat_lace/);
  assert.match(blockedFlag.warning, /not applied globally/i);

  // Unsupported server via /capabilities document
  const capsUnsupported = { reference_image: { supported: false } };
  const overlay = reg.buildApiMaterialsOverlay(
    [
      { id: 'mat_wood', name: 'Wood', color: '#8B5A2B' },
      { id: 'mat_metal', name: 'Metal', color: '#B0B8C1' },
      { id: 'mat_lace', name: 'Lace', color: '#FFD4D4' },
    ],
    { capabilities: capsUnsupported }
  );
  assert.equal(overlay.promotesToGlobal, false);
  assert.deepEqual(overlay.blockedMaterialIds, ['mat_wood', 'mat_lace']);
  assert.equal(overlay.warnings.length, 2);
  for (const mat of overlay.materials) {
    assert.equal(mat.reference_image, null);
  }
});

test('lossless JSON round-trip and legacy v1 .assetink.json backward compatibility', () => {
  const reg = new MaterialReferenceRegistry();
  reg.set('mat_wood', { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.72 });
  reg.set('mat_metal', { image_png_base64: METAL_PNG, mode: 'style', weight: 0.45 });
  reg.set('mat_lace', { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.88 });

  // 1) Direct toJSON() -> JSON string -> fromJSON() round-trip
  const serialized = JSON.stringify(reg.toJSON());
  const restored = MaterialReferenceRegistry.fromJSON(JSON.parse(serialized));
  assert.deepEqual(restored.listMaterialIds(), ['mat_lace', 'mat_metal', 'mat_wood']);
  assert.deepEqual(restored.get('mat_wood'), {
    image_png_base64: WOOD_PNG,
    mode: 'texture',
    weight: 0.72,
  });
  assert.deepEqual(restored.get('mat_metal'), {
    image_png_base64: METAL_PNG,
    mode: 'style',
    weight: 0.45,
  });
  assert.deepEqual(restored.get('mat_lace'), {
    image_png_base64: LACE_A_PNG,
    mode: 'pattern',
    weight: 0.88,
  });

  // 2) Legacy v1 .assetink.json project lacking per-material `referenceImage` loads cleanly
  const legacyV1Project = {
    format: 'assetink-project',
    schema_version: 1,
    palette: {
      version: 1,
      globalPrompt: 'pop dark game asset',
      negativePrompt: 'blurry',
      referenceImage: { image_png_base64: GLOBAL_PNG, mode: 'style', weight: 0.6 },
      activeMaterialId: 'mat_wood',
      materials: [
        { id: 'mat_wood', maskIndex: 1, name: 'Wood', prompt: 'oak', color: '#8B5A2B', palette_colors: ['#8B5A2B'], opacity: 1.0 },
        { id: 'mat_metal', maskIndex: 2, name: 'Metal', prompt: 'silver', color: '#B0B8C1', palette_colors: ['#B0B8C1'], opacity: 1.0 },
      ],
    },
  };
  const fromLegacyFull = MaterialReferenceRegistry.fromJSON(legacyV1Project);
  assert.deepEqual(fromLegacyFull.listMaterialIds(), []);
  assert.equal(fromLegacyFull.get('mat_wood'), null);
  assert.equal(fromLegacyFull.get('mat_metal'), null);
  // Global style reference in legacy project is untouched and NOT imported as a material ref
  assert.equal(legacyV1Project.palette.referenceImage.image_png_base64, GLOBAL_PNG);

  const fromLegacyPalette = MaterialReferenceRegistry.fromJSON(legacyV1Project.palette);
  assert.deepEqual(fromLegacyPalette.listMaterialIds(), []);
  assert.deepEqual(MaterialReferenceRegistry.fromJSON(null).listMaterialIds(), []);
  assert.deepEqual(MaterialReferenceRegistry.fromJSON({}).listMaterialIds(), []);

  // 3) Mixed per-material embedded `referenceImage` / `reference_image` restores & bumps revisions
  const v2Palette = {
    materials: [
      {
        id: 'mat_wood',
        referenceImage: { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.65 },
      },
      {
        id: 'mat_metal',
        // omitted referenceImage
      },
      {
        id: 'mat_lace',
        reference_image: { image_png_base64: LACE_B_PNG, mode: 'pattern', weight: 0.9 },
      },
    ],
  };
  const revLaceBefore = reg.getRevision('mat_lace');
  const revMetalBefore = reg.getRevision('mat_metal');
  reg.fromJSON(v2Palette);
  assert.equal(reg.get('mat_wood').weight, 0.65);
  assert.equal(reg.get('mat_metal'), null);
  assert.equal(reg.get('mat_lace').image_png_base64, LACE_B_PNG);
  assert.ok(reg.getRevision('mat_lace') > revLaceBefore);
  assert.ok(reg.getRevision('mat_metal') > revMetalBefore);
});

test('integration with PaletteStore: same-color materials, rename, setMode, set(id, null), and Set fingerprint', () => {
  const palette = new PaletteStore();
  const addRes = palette.addMaterial({
    id: 'mat_wood_clone',
    name: 'Secondary Brown Wood',
    prompt: 'carved walnut bark',
    color: '#8B5A2B', // Exact same hex color as default mat_wood
  });
  assert.equal(addRes.ok, true);

  const reg = new MaterialReferenceRegistry();
  reg.set('mat_wood', { image_png_base64: WOOD_PNG, mode: 'texture', weight: 0.7 });
  reg.set('mat_wood_clone', { image_png_base64: LACE_A_PNG, mode: 'pattern', weight: 0.5 });

  // Verify same-color PaletteStore entries do not collide
  assert.equal(palette.getMaterial('mat_wood').color, palette.getMaterial('mat_wood_clone').color);
  assert.equal(reg.get('mat_wood').image_png_base64, WOOD_PNG);
  assert.equal(reg.get('mat_wood_clone').image_png_base64, LACE_A_PNG);

  // Rename via PaletteStore.updateMaterial -> id immutable, reference & fingerprint preserved
  const fpBefore = computeMaterialReferenceFingerprint(
    [palette.getMaterial('mat_wood')],
    reg
  );
  palette.updateMaterial('mat_wood', { name: 'Polished Cedar Handle' });
  assert.equal(palette.getMaterial('mat_wood').name, 'Polished Cedar Handle');
  assert.equal(reg.get('mat_wood').image_png_base64, WOOD_PNG);
  assert.equal(
    computeMaterialReferenceFingerprint([palette.getMaterial('mat_wood')], reg),
    fpBefore
  );

  // setMode validation & update + set(id, null) clearing + Set<string> fingerprint
  assert.equal(reg.setMode('mat_wood', 'invalid').ok, false);
  assert.equal(reg.setMode('mat_wood', 'style').changed, true);
  assert.equal(reg.get('mat_wood').mode, 'style');
  assert.equal(reg.setWeight('mat_wood', Number.NaN).ok, false);
  assert.equal(reg.setWeight('mat_wood', 1.9).reference.weight, 1);

  const fpSetBeforeClear = computeMaterialReferenceFingerprint(new Set(['mat_wood']), reg);
  const clearViaSetNull = reg.set('mat_wood', null);
  assert.equal(clearViaSetNull.ok, true);
  assert.equal(clearViaSetNull.changed, true);
  assert.equal(reg.get('mat_wood'), null);
  assert.notEqual(
    computeMaterialReferenceFingerprint(new Set(['mat_wood']), reg),
    fpSetBeforeClear
  );
  // Secondary same-color material remains completely unaffected
  assert.equal(reg.get('mat_wood_clone').image_png_base64, LACE_A_PNG);
});

