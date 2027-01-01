/**
 * Unit test suite for PaletteStore and SemanticMaskBuffer embedded limits & contracts (Issue #227).
 *
 * Covers:
 * 1. 16-material limit enforcement: adding up to 16 succeeds with strictly unique id and maskIndex;
 *    attempting to add a 17th cleanly fails/returns null without mutating existing entries or active selection.
 * 2. Removing and adding materials preserves existing entries' maskIndex values without recycling conflicts.
 * 3. Multi-color pixels sharing a single maskIndex vs an existing material with the exact same RGB color
 *    remain completely separate in SemanticMaskBuffer (mask-ID separation, NOT color matching).
 * 4. Painting with the same maskIndex, repainting with another maskIndex, and erasing (0) update
 *    SemanticMaskBuffer cleanly while leaving transparent holes (0) untouched.
 * 5. .serialize() -> .deserialize() round-trip preserves every material's exact id, name, prompt, color,
 *    paletteColors, opacity, maskIndex, and active material ID.
 */

import assert from 'node:assert/strict';
import test from 'node:test';

import { MAX_MATERIALS, PaletteStore } from '../../web/src/canvas/paletteStore.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';

test('PaletteStore: MAX_MATERIALS constant is 16', () => {
  assert.equal(MAX_MATERIALS, 16);
});

test('PaletteStore: Enforces 16-material maximum limit and strictly unique id and maskIndex values', () => {
  const store = new PaletteStore({ initialMaterials: [] });
  assert.equal(store.getMaterials().length, 0);

  const seenIds = new Set();
  const seenMaskIndices = new Set();

  for (let i = 1; i <= 16; i += 1) {
    const res = store.addMaterial({
      name: `Material ${i}`,
      prompt: `Prompt description ${i}`,
      color: `#${(i * 15).toString(16).padStart(2, '0')}0000`,
    });

    assert.equal(res.ok, true, `Material ${i} should be added successfully`);
    assert.ok(res.material);
    assert.ok(typeof res.material.id === 'string' && res.material.id.length > 0);
    assert.ok(Number.isInteger(res.material.maskIndex) && res.material.maskIndex >= 1);

    assert.ok(!seenIds.has(res.material.id), `id ${res.material.id} must be strictly unique`);
    assert.ok(!seenMaskIndices.has(res.material.maskIndex), `maskIndex ${res.material.maskIndex} must be strictly unique`);

    seenIds.add(res.material.id);
    seenMaskIndices.add(res.material.maskIndex);
  }

  assert.equal(store.getMaterials().length, 16);
  const activeIdBefore17th = store.activeMaterialId;
  assert.ok(activeIdBefore17th);

  // Snapshot before 17th addition attempt
  const snapshotBefore = JSON.parse(JSON.stringify(store.getMaterials()));

  // Attempting to add a 17th material must cleanly fail without mutating existing entries or active selection
  const failRes = store.addMaterial({
    name: 'Overflow 17th Material',
    prompt: 'Should not be added',
    color: '#FFFFFF',
  });

  assert.equal(failRes.ok, false);
  assert.equal(failRes.reason, 'max_materials_reached');
  assert.equal(failRes.maxMaterials, 16);
  assert.equal(store.getMaterials().length, 16);
  assert.equal(store.activeMaterialId, activeIdBefore17th);
  assert.deepEqual(store.getMaterials(), snapshotBefore);
});

test('PaletteStore: Removing and adding materials preserves existing entries maskIndex values without recycling conflicts', () => {
  const store = new PaletteStore({ initialMaterials: [] });

  // Add 4 materials
  for (let i = 1; i <= 4; i += 1) {
    store.addMaterial({ name: `Mat ${i}`, color: '#112233' });
  }

  const materials0 = store.getMaterials();
  assert.equal(materials0.length, 4);
  const m1 = materials0[0];
  const m2 = materials0[1];
  const m3 = materials0[2];
  const m4 = materials0[3];

  const m2MaskIndex = m2.maskIndex;
  const m3MaskIndex = m3.maskIndex;
  const m4MaskIndex = m4.maskIndex;

  // Delete m2 (the second material)
  const delRes = store.deleteMaterial(m2.id);
  assert.equal(delRes.ok, true);
  assert.equal(delRes.removed.id, m2.id);
  assert.equal(delRes.removed.maskIndex, m2MaskIndex);
  assert.equal(store.getMaterials().length, 3);

  // Existing materials must retain their exact maskIndex
  assert.equal(store.getMaterial(m1.id).maskIndex, m1.maskIndex);
  assert.equal(store.getMaterial(m3.id).maskIndex, m3MaskIndex);
  assert.equal(store.getMaterial(m4.id).maskIndex, m4MaskIndex);

  // Add a new material (m5)
  const addRes5 = store.addMaterial({ name: 'Mat 5', color: '#445566' });
  assert.equal(addRes5.ok, true);
  const m5 = addRes5.material;

  // The new maskIndex must NOT recycle m2's deleted maskIndex
  assert.notEqual(m5.maskIndex, m2MaskIndex);
  assert.ok(m5.maskIndex > m4MaskIndex, 'maskIndex sequence must be monotonic and strictly greater than earlier assigned mask indices');
  assert.notEqual(m5.id, m2.id);

  // Existing materials remain untouched
  assert.equal(store.getMaterial(m1.id).maskIndex, m1.maskIndex);
  assert.equal(store.getMaterial(m3.id).maskIndex, m3MaskIndex);
  assert.equal(store.getMaterial(m4.id).maskIndex, m4MaskIndex);
});

test('SemanticMaskBuffer: Multi-color pixels sharing a single maskIndex vs identical RGB material are strictly separated by mask-ID', () => {
  const width = 8;
  const height = 8;
  const maskBuf = new SemanticMaskBuffer(width, height);

  // Material A has maskIndex 1 and color #8B5A2B (Wood)
  // Material B has maskIndex 2 and ALSO color #8B5A2B (Brown Metal or Leather sharing the same RGB!)
  const matA_maskIndex = 1;
  const matB_maskIndex = 2;

  // Paint Material A on top half: y=0..3, x=0..7
  for (let y = 0; y < 4; y += 1) {
    for (let x = 0; x < width; x += 1) {
      maskBuf.set(x, y, matA_maskIndex);
    }
  }

  // Paint Material B on bottom half: y=4..7, x=0..7
  for (let y = 4; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      maskBuf.set(x, y, matB_maskIndex);
    }
  }

  // Verify that even though both materials share the identical visible RGB #8B5A2B,
  // the mask buffer separates them purely by maskIndex
  assert.equal(maskBuf.countPixels(matA_maskIndex), 32);
  assert.equal(maskBuf.countPixels(matB_maskIndex), 32);

  const maskA = maskBuf.buildBinaryMaskRgba(matA_maskIndex);
  const maskB = maskBuf.buildBinaryMaskRgba(matB_maskIndex);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = (y * width + x) * 4;
      if (y < 4) {
        // Material A area: maskA is 255, maskB is 0
        assert.equal(maskA[idx + 3], 255, `(x=${x}, y=${y}) should be masked in Material A`);
        assert.equal(maskB[idx + 3], 0, `(x=${x}, y=${y}) should NOT be masked in Material B`);
      } else {
        // Material B area: maskA is 0, maskB is 255
        assert.equal(maskA[idx + 3], 0, `(x=${x}, y=${y}) should NOT be masked in Material A`);
        assert.equal(maskB[idx + 3], 255, `(x=${x}, y=${y}) should be masked in Material B`);
      }
    }
  }
});

test('SemanticMaskBuffer: Painting, repainting, and erasing update SemanticMaskBuffer cleanly leaving transparent holes (0) untouched', () => {
  const width = 10;
  const height = 10;
  const maskBuf = new SemanticMaskBuffer(width, height);

  // Initially all 0
  assert.equal(maskBuf.hasAnyAssigned(), false);
  assert.deepEqual(Array.from(maskBuf.getPresentMaskIndices()), []);

  // Stroke 1: Paint a 4x4 box at (x=2, y=2) with maskIndex 10
  // Simulate stroke footprint with a transparent hole at relative (1, 1) -> absolute (3, 3)
  const rect1 = { x: 2, y: 2, width: 4, height: 4 };
  const strokeData1 = { data: new Uint8ClampedArray(4 * 4 * 4) };
  for (let row = 0; row < 4; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      const p = (row * 4 + col) * 4;
      if (row === 1 && col === 1) {
        // Transparent hole in brush footprint
        strokeData1.data[p + 3] = 0;
      } else {
        strokeData1.data[p] = 200;
        strokeData1.data[p + 1] = 100;
        strokeData1.data[p + 2] = 50;
        strokeData1.data[p + 3] = 255;
      }
    }
  }

  maskBuf.applyBrushFootprint(rect1, strokeData1, 10);

  assert.equal(maskBuf.hasAnyAssigned(), true);
  assert.deepEqual(Array.from(maskBuf.getPresentMaskIndices()), [10]);
  // 16 pixels minus 1 hole = 15 pixels tagged with 10
  assert.equal(maskBuf.countPixels(10), 15);
  // Transparent hole (3, 3) must be untouched (0)
  assert.equal(maskBuf.get(3, 3), 0);
  // Outside pixels untouched (0)
  assert.equal(maskBuf.get(0, 0), 0);
  assert.equal(maskBuf.get(2, 2), 10);

  // Stroke 2: Repaint an overlapping 4x4 box at (x=4, y=2) with maskIndex 20
  const rect2 = { x: 4, y: 2, width: 4, height: 4 };
  const strokeData2 = { data: new Uint8ClampedArray(4 * 4 * 4) };
  for (let row = 0; row < 4; row += 1) {
    for (let col = 0; col < 4; col += 1) {
      const p = (row * 4 + col) * 4;
      strokeData2.data[p + 3] = 255; // solid
    }
  }

  maskBuf.applyBrushFootprint(rect2, strokeData2, 20);

  // In the overlap columns (x=4, 5 and y=2..5):
  // (x=4, y=2) was 10, now repainted to 20
  assert.equal(maskBuf.get(4, 2), 20);
  // (x=2, y=2) was outside rect2, remains 10
  assert.equal(maskBuf.get(2, 2), 10);
  // Hole at (3, 3) was outside rect2, remains 0
  assert.equal(maskBuf.get(3, 3), 0);
  // rect2 size is 16 pixels tagged with 20
  assert.equal(maskBuf.countPixels(20), 16);
  // rect1 had 15 pixels, 8 of which were overlapped by rect2 (cols x=4, 5; rows y=2..5, except hole was x=3 which is col 1 of rect1)
  // cols in rect1: col 0 is x=2, col 1 is x=3, col 2 is x=4, col 3 is x=5. Overlap is cols 2 and 3 (8 pixels, none was hole)
  // So rect1 retains 15 - 8 = 7 pixels
  assert.equal(maskBuf.countPixels(10), 7);
  assert.deepEqual(Array.from(maskBuf.getPresentMaskIndices()).sort((a, b) => a - b), [10, 20]);

  // Stroke 3: Erase over rect1 (including x=2, y=2) using applyEraseComposite
  // postCompositeImageData has alpha=0 where erased
  const eraseRect = { x: 2, y: 2, width: 2, height: 2 }; // covers (2,2), (3,2), (2,3), (3,3)
  const eraseComposite = { data: new Uint8ClampedArray(2 * 2 * 4) };
  // Erase (2,2) and (2,3) to 0 alpha, leave (3,2) with alpha > 0
  eraseComposite.data[(0 * 2 + 0) * 4 + 3] = 0; // (2, 2) erased
  eraseComposite.data[(0 * 2 + 1) * 4 + 3] = 255; // (3, 2) kept
  eraseComposite.data[(1 * 2 + 0) * 4 + 3] = 0; // (2, 3) erased
  eraseComposite.data[(1 * 2 + 1) * 4 + 3] = 0; // (3, 3) was hole anyway

  maskBuf.applyEraseComposite(eraseRect, eraseComposite);

  assert.equal(maskBuf.get(2, 2), 0, 'Erased pixel (2, 2) should be cleared to 0');
  assert.equal(maskBuf.get(2, 3), 0, 'Erased pixel (2, 3) should be cleared to 0');
  assert.equal(maskBuf.get(3, 2), 10, 'Unerased pixel (3, 2) should retain maskIndex 10');
  assert.equal(maskBuf.get(3, 3), 0, 'Transparent hole remains 0');
});

test('PaletteStore: serialize() -> deserialize() round-trip preserves all material properties and active material ID', () => {
  const store = new PaletteStore({ initialMaterials: [] });
  store.setGlobalPrompt('cinematic fantasy armor, highly detailed');
  store.setNegativePrompt('blur, bad anatomy, deformed');

  const added1 = store.addMaterial({
    id: 'mat_custom_gold',
    name: 'Dragon Gold',
    prompt: 'shiny polished gold with dragon engravings',
    color: '#FFD700',
    paletteColors: ['#FFD700', '#DAA520', '#B8860B'],
    opacity: 0.85,
  }, { select: false });

  const added2 = store.addMaterial({
    id: 'mat_custom_obsidian',
    name: 'Deep Obsidian',
    prompt: 'glossy black obsidian shard, purple specular reflection',
    color: '#1C1917',
    paletteColors: ['#1C1917', '#292524', '#44403C'],
    opacity: 0.95,
  }, { select: true });

  assert.equal(store.activeMaterialId, 'mat_custom_obsidian');
  assert.equal(added1.material.maskIndex, 1);
  assert.equal(added2.material.maskIndex, 2);

  const serialized = store.serialize();
  assert.equal(serialized.version, 1);
  assert.equal(serialized.activeMaterialId, 'mat_custom_obsidian');
  assert.equal(serialized.globalPrompt, 'cinematic fantasy armor, highly detailed');
  assert.equal(serialized.negativePrompt, 'blur, bad anatomy, deformed');
  assert.equal(serialized.materials.length, 2);

  // Restore into a brand-new store
  const restoredStore = new PaletteStore({ initialMaterials: [] });
  restoredStore.deserialize(serialized);

  assert.equal(restoredStore.activeMaterialId, 'mat_custom_obsidian');
  assert.equal(restoredStore.globalPrompt, 'cinematic fantasy armor, highly detailed');
  assert.equal(restoredStore.negativePrompt, 'blur, bad anatomy, deformed');
  assert.equal(restoredStore.materials.length, 2);

  const gold = restoredStore.getMaterial('mat_custom_gold');
  assert.ok(gold);
  assert.equal(gold.id, 'mat_custom_gold');
  assert.equal(gold.name, 'Dragon Gold');
  assert.equal(gold.prompt, 'shiny polished gold with dragon engravings');
  assert.equal(gold.color, '#FFD700');
  assert.deepEqual(gold.paletteColors, ['#FFD700', '#DAA520', '#B8860B']);
  assert.equal(gold.opacity, 0.85);
  assert.equal(gold.maskIndex, 1);

  const obsidian = restoredStore.getMaterial('mat_custom_obsidian');
  assert.ok(obsidian);
  assert.equal(obsidian.id, 'mat_custom_obsidian');
  assert.equal(obsidian.name, 'Deep Obsidian');
  assert.equal(obsidian.prompt, 'glossy black obsidian shard, purple specular reflection');
  assert.equal(obsidian.color, '#1C1917');
  assert.deepEqual(obsidian.paletteColors, ['#1C1917', '#292524', '#44403C']);
  assert.equal(obsidian.opacity, 0.95);
  assert.equal(obsidian.maskIndex, 2);

  // Serialization of restored store matches original serialization
  const reserialized = restoredStore.serialize();
  assert.deepEqual(reserialized, serialized);
});
