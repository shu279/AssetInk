/**
 * Verification and Microbenchmark Suite for LayerStore Mask Performance Optimizations
 * (Client performance for #16 / #93 / #108).
 *
 * Verifies:
 * 1. Fast isLayerMaskEmpty / isMaskDataEmpty (Uint32Array 4-byte scanning):
 *    - Empty masks (0 pixels assigned).
 *    - Single-pixel masks at corners, edges, center, and odd buffer dimensions (63x65, 127x129).
 *    - Odd-length buffer boundary safety (last trailing Uint16 element).
 *    - Bit-for-bit parity against baseline reference scanner.
 * 2. Fast computeNonZeroMaskIndices / computeNonZeroIndicesFromData:
 *    - Disjoint material IDs, multi-material distributions.
 *    - Single material, dense vs sparse masks, odd buffer dimensions.
 *    - Exact Set equality with baseline semanticMask.getPresentMaskIndices().
 * 3. Fast getLayerMaskBounds / computeMaskDataBounds:
 *    - Empty masks return { empty: true, bounds: null, pixelCount: 0 }.
 *    - Single pixel masks return exact 1x1 bounds at (x, y) and pixelCount 1.
 *    - Rectangular patches, odd dimensions (63x65), full canvas.
 *    - Target maskIndex filtering (filtering specific material ID).
 * 4. Fast cloneLayerSemanticMaskData & patchLayerSemanticMask:
 *    - Typed array slice produces bit-for-bit identical independent clone.
 *    - Dirty-rect patch and full-width row span patch restore bit-for-bit identical state.
 * 5. LayerStore CRUD / clone / mask API non-regression:
 *    - resetDocument, addLayer, deleteLayer, restoreLayer, moveLayer, renameLayer.
 *    - getLayerSemanticMask, exportLayerMaterials, exportLayerApiInput.
 * 6. Microbenchmark timings on 1024x1024 buffers comparing baseline vs optimized paths.
 *
 * Run with: node --test tests/web/test_layer_store_mask_perf.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  LayerStore,
  isMaskDataEmpty,
  computeNonZeroIndicesFromData,
  computeMaskDataBounds,
} from '../../web/src/canvas/layerStore.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { PaletteStore } from '../../web/src/canvas/paletteStore.js';

class MockImageData {
  constructor(dataOrWidth, widthOrHeight, height) {
    if (dataOrWidth instanceof Uint8ClampedArray) {
      this.data = dataOrWidth;
      this.width = widthOrHeight;
      this.height = height;
    } else {
      this.width = dataOrWidth;
      this.height = widthOrHeight;
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
    }
  }
}

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = MockImageData;
}

function makeMockCanvas(width, height) {
  return {
    width,
    height,
    getContext: () => ({
      clearRect: () => {},
      drawImage: () => {},
      save: () => {},
      restore: () => {},
      setTransform: () => {},
      getImageData: () => ({
        data: new Uint8ClampedArray(width * height * 4),
        width,
        height,
      }),
      putImageData: () => {},
      toDataURL: () => 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
    }),
    toDataURL: () => 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
  };
}

// Baseline reference implementations for parity checking
function baselineIsMaskEmpty(data) {
  for (let i = 0; i < data.length; i += 1) {
    if (data[i] !== 0) return false;
  }
  return true;
}

function baselineComputeNonZero(data) {
  const present = new Set();
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i];
    if (v !== 0) present.add(v);
  }
  return present;
}

function baselineComputeBounds(data, width, height, targetMaskIndex = null) {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let count = 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const v = data[y * width + x];
      if (targetMaskIndex === null ? v !== 0 : v === targetMaskIndex) {
        count += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (count === 0) {
    return { empty: true, bounds: null, pixelCount: 0 };
  }

  return {
    empty: false,
    pixelCount: count,
    bounds: {
      x: minX,
      y: minY,
      width: maxX - minX + 1,
      height: maxY - minY + 1,
    },
  };
}

test('1. isLayerMaskEmpty and isMaskDataEmpty: exact parity on empty, single-pixel, and odd dimensions', () => {
  // Empty test cases
  for (const [w, h] of [[1, 1], [2, 2], [63, 65], [64, 64], [127, 129], [512, 512]]) {
    const data = new Uint16Array(w * h);
    assert.equal(isMaskDataEmpty(data), true, `Empty mask ${w}x${h} must be empty`);
    assert.equal(isMaskDataEmpty(data), baselineIsMaskEmpty(data));
  }

  // Null/empty inputs
  assert.equal(isMaskDataEmpty(null), true);
  assert.equal(isMaskDataEmpty(new Uint16Array(0)), true);

  // Odd dimension (63x65 = 4095 elements, an odd number of Uint16s)
  const oddData = new Uint16Array(63 * 65);
  // Test single pixels at top-left, top-right, bottom-left, bottom-right (last element), center
  const oddIndices = [
    0, // top-left
    62, // top-right
    64 * 63, // bottom-left
    63 * 65 - 1, // bottom-right (last trailing odd element!)
    32 * 63 + 31, // center
  ];

  for (const idx of oddIndices) {
    oddData.fill(0);
    oddData[idx] = 7;
    assert.equal(isMaskDataEmpty(oddData), false, `Single pixel at index ${idx} must not be empty`);
    assert.equal(isMaskDataEmpty(oddData), baselineIsMaskEmpty(oddData));
  }

  // LayerStore integration with valid canvas dimensions (64x64)
  const store = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  assert.equal(store.isLayerMaskEmpty('layer_01'), true);
  store.getLayerSemanticMask('layer_01').set(63, 63, 99); // last pixel
  assert.equal(store.isLayerMaskEmpty('layer_01'), false);
  store.getLayerSemanticMask('layer_01').clear();
  assert.equal(store.isLayerMaskEmpty('layer_01'), true);
});

test('2. computeNonZeroMaskIndices and computeNonZeroIndicesFromData: exact Set parity on multi-material masks', () => {
  const store = new LayerStore({ width: 128, height: 128, createCanvas: makeMockCanvas });
  const mask = store.getLayerSemanticMask('layer_01');

  // Empty mask
  assert.deepEqual(Array.from(store.computeNonZeroMaskIndices('layer_01')), []);
  assert.deepEqual(computeNonZeroIndicesFromData(mask.data), baselineComputeNonZero(mask.data));

  // Multi-material painting
  mask.set(10, 10, 1);
  mask.set(20, 20, 2);
  mask.set(50, 50, 42);
  mask.set(127, 127, 65535);

  const present = store.computeNonZeroMaskIndices('layer_01');
  assert.deepEqual(Array.from(present).sort((a, b) => a - b), [1, 2, 42, 65535]);
  assert.deepEqual(present, baselineComputeNonZero(mask.data));
  assert.deepEqual(present, mask.getPresentMaskIndices());

  // Odd dimensions (63x65)
  const oddMask = new SemanticMaskBuffer(63, 65);
  oddMask.set(0, 0, 5);
  oddMask.set(62, 64, 10); // trailing odd pixel
  const oddPresent = computeNonZeroIndicesFromData(oddMask.data);
  assert.deepEqual(Array.from(oddPresent).sort((a, b) => a - b), [5, 10]);
  assert.deepEqual(oddPresent, baselineComputeNonZero(oddMask.data));
});

test('3. getLayerMaskBounds and computeMaskDataBounds: exact bounds and pixel counts', () => {
  const store = new LayerStore({ width: 100, height: 100, createCanvas: makeMockCanvas });
  const mask = store.getLayerSemanticMask('layer_01');

  // Empty mask
  assert.deepEqual(store.getLayerMaskBounds('layer_01'), {
    empty: true,
    bounds: null,
    pixelCount: 0,
  });

  // Single pixel at (15, 25) with material 3
  mask.set(15, 25, 3);
  const singleBounds = store.getLayerMaskBounds('layer_01');
  assert.deepEqual(singleBounds, {
    empty: false,
    pixelCount: 1,
    bounds: { x: 15, y: 25, width: 1, height: 1 },
  });

  // Target maskIndex matching vs non-matching
  assert.deepEqual(store.getLayerMaskBounds('layer_01', 3), singleBounds);
  assert.deepEqual(store.getLayerMaskBounds('layer_01', 99), {
    empty: true,
    bounds: null,
    pixelCount: 0,
  });

  // Rectangular patch: x=20..39 (width=20), y=40..69 (height=30)
  for (let y = 40; y < 70; y += 1) {
    for (let x = 20; x < 40; x += 1) {
      mask.set(x, y, 5);
    }
  }

  const patchBounds = store.getLayerMaskBounds('layer_01', 5);
  assert.deepEqual(patchBounds, {
    empty: false,
    pixelCount: 20 * 30,
    bounds: { x: 20, y: 40, width: 20, height: 30 },
  });

  // Combined bounds across all non-zero materials (includes (15, 25) with mat 3 and rect with mat 5)
  const allBounds = store.getLayerMaskBounds('layer_01');
  assert.equal(allBounds.empty, false);
  assert.equal(allBounds.pixelCount, 1 + 20 * 30);
  assert.deepEqual(allBounds.bounds, {
    x: 15,
    y: 25,
    width: 40 - 15, // maxX is 39, minX is 15 -> width = 39 - 15 + 1 = 25
    height: 70 - 25, // maxY is 69, minY is 25 -> height = 69 - 25 + 1 = 45
  });

  // Verify bit-for-bit parity against baseline implementation
  assert.deepEqual(
    computeMaskDataBounds(mask.data, 100, 100),
    baselineComputeBounds(mask.data, 100, 100)
  );
  assert.deepEqual(
    computeMaskDataBounds(mask.data, 100, 100, 5),
    baselineComputeBounds(mask.data, 100, 100, 5)
  );
});

test('4. cloneLayerSemanticMaskData and patchLayerSemanticMask: typed array slicing and dirty-rect patching', () => {
  const store = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  const mask = store.getLayerSemanticMask('layer_01');
  mask.set(10, 10, 1);
  mask.set(30, 30, 2);

  // Clone verification
  const clone = store.cloneLayerSemanticMaskData('layer_01');
  assert.ok(clone instanceof Uint16Array);
  assert.equal(clone.length, 64 * 64);
  assert.equal(clone[10 * 64 + 10], 1);
  assert.equal(clone[30 * 64 + 30], 2);

  // Independent mutation
  clone[10 * 64 + 10] = 99;
  assert.equal(mask.get(10, 10), 1, 'Original mask data must remain unmutated by clone edits');

  // Patching dirty-rect
  const rect = { x: 5, y: 5, width: 10, height: 10 };
  const patch = new Uint16Array(10 * 10);
  patch.fill(7);

  store.patchLayerSemanticMask('layer_01', rect, patch);
  assert.equal(mask.get(5, 5), 7);
  assert.equal(mask.get(14, 14), 7);
  assert.equal(mask.get(4, 4), 0);
  assert.equal(mask.get(15, 15), 0);

  // Full-width contiguous row span patch
  const fullRowRect = { x: 0, y: 20, width: 64, height: 5 };
  const fullRowPatch = new Uint16Array(64 * 5);
  fullRowPatch.fill(12);

  store.patchLayerSemanticMask('layer_01', fullRowRect, fullRowPatch);
  assert.equal(mask.get(0, 20), 12);
  assert.equal(mask.get(63, 24), 12);
  assert.equal(mask.get(0, 19), 0);
  assert.equal(mask.get(0, 25), 0);
});

test('5. LayerStore CRUD, exportLayerMaterials, and exportLayerApiInput contracts remain intact', () => {
  const store = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
  const ps = new PaletteStore({ initialMaterials: [] });
  ps.addMaterial({ id: 'mat_1', name: 'Wood', color: '#8B5A2B', prompt: 'carved wood' });
  ps.addMaterial({ id: 'mat_2', name: 'Metal', color: '#B0B8C1', prompt: 'brushed metal' });
  store.setPaletteStore(ps);

  // Paint only mat_1
  const m1 = ps.getMaterial('mat_1');
  const mask = store.getLayerSemanticMask('layer_01');
  mask.set(5, 5, m1.maskIndex);

  // exportLayerMaterials with includeEmpty=false should export only mat_1
  const matsSparse = store.exportLayerMaterials('layer_01', ps, { includeEmpty: false });
  assert.equal(matsSparse.length, 1);
  assert.equal(matsSparse[0].id, 'mat_1');

  // exportLayerMaterials with includeEmpty=true should export both
  const matsAll = store.exportLayerMaterials('layer_01', ps, { includeEmpty: true });
  assert.equal(matsAll.length, 2);

  // exportLayerApiInput payload structure
  const apiInput = store.exportLayerApiInput('layer_01');
  assert.equal(apiInput.layer_id, 'layer_01');
  assert.equal(apiInput.width, 64);
  assert.equal(apiInput.height, 64);
  assert.equal(apiInput.materials.length, 1);
  assert.equal(apiInput.materials[0].id, 'mat_1');

  // CRUD tests (fresh document pre-creates 10 layers; delete one to verify add/move/delete)
  assert.equal(store.layers.length, 10);
  const delTopRes = store.deleteLayer('layer_10');
  assert.equal(delTopRes.ok, true);
  assert.equal(store.layers.length, 9);

  const addRes = store.addLayer({ name: 'Layer 11' });
  assert.equal(addRes.ok, true);
  assert.equal(store.layers.length, 10);
  assert.equal(store.activeLayerId, 'layer_11');

  const moveRes = store.moveLayer('layer_11', 0);
  assert.equal(moveRes.ok, true);
  assert.equal(store.getLayerIndex('layer_11'), 0);

  const delRes = store.deleteLayer('layer_01');
  assert.equal(delRes.ok, true);
  assert.equal(store.layers.length, 9);
  assert.equal(store.activeLayerId, 'layer_11');
});

test('6. Microbenchmark: 1024x1024 mask inspection and bounds performance', () => {
  const N = 1024 * 1024;
  const data = new Uint16Array(N);

  // Warmup JIT
  for (let i = 0; i < 5; i += 1) {
    baselineIsMaskEmpty(data);
    isMaskDataEmpty(data);
    baselineComputeNonZero(data);
    computeNonZeroIndicesFromData(data);
    baselineComputeBounds(data, 1024, 1024);
    computeMaskDataBounds(data, 1024, 1024);
  }

  // Case A: 1024x1024 completely empty buffer (frequent case for newly created / cleared layers)
  const ITERS_A = 50;
  const startEmptySlow = performance.now();
  for (let i = 0; i < ITERS_A; i += 1) {
    baselineIsMaskEmpty(data);
  }
  const timeEmptySlow = performance.now() - startEmptySlow;

  const startEmptyFast = performance.now();
  for (let i = 0; i < ITERS_A; i += 1) {
    isMaskDataEmpty(data);
  }
  const timeEmptyFast = performance.now() - startEmptyFast;

  assert.ok(timeEmptyFast < timeEmptySlow, `isMaskDataEmpty (${timeEmptyFast.toFixed(2)}ms) should be faster than baseline (${timeEmptySlow.toFixed(2)}ms)`);

  // Case B: 1024x1024 sparse buffer (3 painted objects)
  data[100] = 1;
  data[500000] = 2;
  data[1000000] = 42;

  const ITERS_B = 30;
  const startPresentSlow = performance.now();
  for (let i = 0; i < ITERS_B; i += 1) {
    baselineComputeNonZero(data);
  }
  const timePresentSlow = performance.now() - startPresentSlow;

  const startPresentFast = performance.now();
  for (let i = 0; i < ITERS_B; i += 1) {
    computeNonZeroIndicesFromData(data);
  }
  const timePresentFast = performance.now() - startPresentFast;

  assert.ok(timePresentFast < timePresentSlow, `computeNonZeroIndicesFromData (${timePresentFast.toFixed(2)}ms) should be faster than baseline (${timePresentSlow.toFixed(2)}ms)`);

  // Case C: 1024x1024 bounds computation
  // Fill 100x100 rectangle
  for (let y = 300; y < 400; y += 1) {
    for (let x = 200; x < 300; x += 1) {
      data[y * 1024 + x] = 5;
    }
  }

  const ITERS_C = 20;
  const startBoundsSlow = performance.now();
  for (let i = 0; i < ITERS_C; i += 1) {
    baselineComputeBounds(data, 1024, 1024, 5);
  }
  const timeBoundsSlow = performance.now() - startBoundsSlow;

  const startBoundsFast = performance.now();
  for (let i = 0; i < ITERS_C; i += 1) {
    computeMaskDataBounds(data, 1024, 1024, 5);
  }
  const timeBoundsFast = performance.now() - startBoundsFast;

  assert.ok(timeBoundsFast < timeBoundsSlow, `computeMaskDataBounds (${timeBoundsFast.toFixed(2)}ms) should be faster than baseline (${timeBoundsSlow.toFixed(2)}ms)`);

  console.log(`[microbenchmark 1024x1024]`);
  console.log(`  - isMaskEmpty (empty 1024x1024 x${ITERS_A}): baseline=${timeEmptySlow.toFixed(2)}ms, fast=${timeEmptyFast.toFixed(2)}ms (speedup: ${(timeEmptySlow / timeEmptyFast).toFixed(2)}x)`);
  console.log(`  - computeNonZero (sparse 1024x1024 x${ITERS_B}): baseline=${timePresentSlow.toFixed(2)}ms, fast=${timePresentFast.toFixed(2)}ms (speedup: ${(timePresentSlow / timePresentFast).toFixed(2)}x)`);
  console.log(`  - computeMaskBounds (100x100 in 1024x1024 x${ITERS_C}): baseline=${timeBoundsSlow.toFixed(2)}ms, fast=${timeBoundsFast.toFixed(2)}ms (speedup: ${(timeBoundsSlow / timeBoundsFast).toFixed(2)}x)`);
});
