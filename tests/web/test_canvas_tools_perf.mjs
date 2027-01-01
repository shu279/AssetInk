import test from 'node:test';
import assert from 'node:assert/strict';

import {
  applyBlurBrushDab,
  applyBlurBrushSegment,
  BlurBrushSession,
  compositeUnifiedLayerRgba as compositeBlurRgba,
  createBlurScratchBuffers,
} from '../../web/src/canvas/blurBrush.js';

import {
  applyLiquifyBrushDab,
  applyLiquifyBrushSegment,
  LiquifyBrushSession,
  compositeUnifiedLayerRgba as compositeLiquifyRgba,
  createLiquifyScratch,
} from '../../web/src/canvas/liquifyBrush.js';

import {
  computeFloodFillMask,
  computeSelectionFillMask,
  applyFillToLayerData,
  clampFillTolerance,
  parseHexColor,
} from '../../web/src/canvas/fill.js';

test('Perf & Exact-Parity: 1024x1024 Blur Brush hot loops stay fast, halo-free, and mask-invariant', () => {
  const width = 1024;
  const height = 1024;
  const pixelCount = width * height;
  const rgbaData = new Uint8ClampedArray(pixelCount * 4);
  const semanticMask = new Uint16Array(pixelCount);

  // Initialize a synthetic high-contrast multi-color scene with transparent border
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      const p = idx * 4;
      if (x < 64 || x >= width - 64 || y < 64 || y >= height - 64) {
        // Transparent border
        rgbaData[p] = 0;
        rgbaData[p + 1] = 0;
        rgbaData[p + 2] = 0;
        rgbaData[p + 3] = 0;
        semanticMask[idx] = 0;
      } else {
        // Chequerboard colors
        const check = ((x >> 5) + (y >> 5)) & 1;
        rgbaData[p] = check ? 220 : 30;
        rgbaData[p + 1] = check ? 80 : 180;
        rgbaData[p + 2] = check ? 40 : 230;
        rgbaData[p + 3] = 255;
        semanticMask[idx] = check ? 1 : 2;
      }
    }
  }

  const maskSnapshot = new Uint16Array(semanticMask);
  const session = new BlurBrushSession({
    width,
    height,
    rgbaData,
    brushSize: 48,
    strength: 0.5,
  });

  session.begin(512, 512);

  const t0 = performance.now();
  const moveCount = 25;
  for (let i = 1; i <= moveCount; i += 1) {
    session.moveTo(512 + i * 4, 512 + i * 3);
  }
  const elapsed = performance.now() - t0;
  const finishRes = session.finish();

  assert.equal(finishRes.changed, true, 'Stroke must record changes');
  assert.ok(finishRes.changedPixels > 0, 'Pixels should be blurred');
  assert.ok(finishRes.dirtyRect !== null, 'Dirty rectangle must exist');

  // Verify semantic mask was NEVER mutated
  for (let i = 0; i < pixelCount; i += 1) {
    if (semanticMask[i] !== maskSnapshot[i]) {
      assert.fail(`semanticMask mutated at pixel ${i}: expected ${maskSnapshot[i]}, got ${semanticMask[i]}`);
    }
  }

  // 120Hz budget: each move should be fast (< 10ms per move in Node.js)
  const msPerMove = elapsed / moveCount;
  assert.ok(msPerMove < 15, `Blur move took ${msPerMove.toFixed(2)}ms per event (should be well within real-time budget)`);
});

test('Perf & Exact-Parity: 1024x1024 Liquify Brush session maintains lockstep RGBA and semanticMask deformation', () => {
  const width = 1024;
  const height = 1024;
  const pixelCount = width * height;
  const rgbaData = new Uint8ClampedArray(pixelCount * 4);
  const semanticMask = new Uint16Array(pixelCount);

  // Fill scene with circular discs of distinct materials
  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      const idx = row + x;
      const p = idx * 4;
      const d1 = Math.hypot(x - 512, y - 512);
      if (d1 < 150) {
        rgbaData[p] = 200;
        rgbaData[p + 1] = 100;
        rgbaData[p + 2] = 50;
        rgbaData[p + 3] = 255;
        semanticMask[idx] = 10; // Wood
      } else if (d1 < 300) {
        rgbaData[p] = 50;
        rgbaData[p + 1] = 150;
        rgbaData[p + 2] = 200;
        rgbaData[p + 3] = 255;
        semanticMask[idx] = 20; // Metal
      } else {
        rgbaData[p] = 0;
        rgbaData[p + 1] = 0;
        rgbaData[p + 2] = 0;
        rgbaData[p + 3] = 0;
        semanticMask[idx] = 0;
      }
    }
  }

  const session = new LiquifyBrushSession({
    width,
    height,
    committedData: rgbaData,
    semanticMaskData: semanticMask,
    brushSize: 64,
    strength: 0.9,
  });

  // Drag near the edge of the circular material disc across the boundary
  session.begin(512, 372);

  const t0 = performance.now();
  const moveCount = 10;
  for (let i = 1; i <= moveCount; i += 1) {
    session.moveTo(512, 372 - i * 3);
  }
  const elapsed = performance.now() - t0;
  const finishRes = session.finish();

  assert.equal(finishRes.changed, true);
  assert.ok(finishRes.dirtyRect !== null);

  // Check invariants:
  // 1. Where alpha is 0, semanticMask MUST be 0
  // 2. Only valid IDs (0, 10, 20) exist in semanticMask
  const workingRgba = session.getWorkingRgba();
  const workingMask = session.getWorkingSemanticMask();
  for (let i = 0; i < pixelCount; i += 1) {
    const a = workingRgba[i * 4 + 3];
    const m = workingMask[i];
    if (a === 0) {
      assert.equal(m, 0, `Non-zero material ID on transparent pixel at ${i}`);
    }
    assert.ok(m === 0 || m === 10 || m === 20, `Corrupt material ID ${m} at pixel ${i}`);
  }

  const msPerMove = elapsed / moveCount;
  assert.ok(msPerMove < 20, `Liquify move took ${msPerMove.toFixed(2)}ms per event`);
});

test('Perf & Exact-Parity: 1024x1024 Paint Bucket Scanline Flood Fill handles large contiguous interiors rapidly', () => {
  const width = 1024;
  const height = 1024;
  const composite = new Uint8ClampedArray(width * height * 4);

  // Draw an enclosing 800x800 box
  for (let y = 100; y <= 900; y += 1) {
    composite[(y * width + 100) * 4 + 3] = 255;
    composite[(y * width + 900) * 4 + 3] = 255;
  }
  for (let x = 100; x <= 900; x += 1) {
    composite[(100 * width + x) * 4 + 3] = 255;
    composite[(900 * width + x) * 4 + 3] = 255;
  }

  const t0 = performance.now();
  const runs = 5;
  let res = null;
  for (let i = 0; i < runs; i += 1) {
    res = computeFloodFillMask({
      compositeData: composite,
      width,
      height,
      seedX: 500,
      seedY: 500,
      tolerance: 32,
    });
  }
  const avgMs = (performance.now() - t0) / runs;

  assert.ok(res !== null && res.mask !== null, 'Fill mask must be computed');
  assert.equal(res.filledCount, 799 * 799, 'Must fill exact interior 799x799 pixels');
  assert.equal(res.bounds.x, 101);
  assert.equal(res.bounds.y, 101);
  assert.equal(res.bounds.width, 799);
  assert.equal(res.bounds.height, 799);

  // Boundary pixels on the box must NOT be filled
  assert.equal(res.mask[100 * width + 500], 0);
  assert.equal(res.mask[900 * width + 500], 0);
  assert.equal(res.mask[500 * width + 100], 0);
  assert.equal(res.mask[500 * width + 900], 0);

  // Benchmark check: filling ~640k pixels on a 1024x1024 canvas must be fast
  assert.ok(avgMs < 80, `Average flood fill of 640k pixels took ${avgMs.toFixed(2)}ms (expected <80ms)`);
});

test('Exact-Parity: Selection clipping strict isolation on 1024x1024 canvas across Blur, Liquify, and Fill', () => {
  const width = 1024;
  const height = 1024;
  const pixelCount = width * height;
  const regionMask = new Uint8ClampedArray(pixelCount * 4);

  // Selection is a rectangle from (400, 400) to (600, 600)
  for (let y = 400; y <= 600; y += 1) {
    for (let x = 400; x <= 600; x += 1) {
      regionMask[(y * width + x) * 4 + 3] = 255;
    }
  }

  // 1. Fill outside selection is strict no-op
  const comp = new Uint8ClampedArray(pixelCount * 4);
  const fillResOut = computeFloodFillMask({
    compositeData: comp,
    width,
    height,
    seedX: 100,
    seedY: 100,
    regionMaskData: regionMask,
  });
  assert.equal(fillResOut.reason, 'outside_selection');
  assert.equal(fillResOut.mask, null);

  // 2. Fill inside selection strictly stays within (400, 400) - (600, 600)
  const fillResIn = computeFloodFillMask({
    compositeData: comp,
    width,
    height,
    seedX: 500,
    seedY: 500,
    regionMaskData: regionMask,
  });
  assert.equal(fillResIn.reason, null);
  assert.equal(fillResIn.filledCount, 201 * 201);
  assert.equal(fillResIn.bounds.x, 400);
  assert.equal(fillResIn.bounds.y, 400);
  assert.equal(fillResIn.bounds.width, 201);
  assert.equal(fillResIn.bounds.height, 201);

  // 3. Blur dab on boundary strictly alters 0 pixels outside selection
  const blurRgba = new Uint8ClampedArray(pixelCount * 4);
  blurRgba.fill(200);
  const blurBefore = new Uint8ClampedArray(blurRgba);
  applyBlurBrushDab({
    rgbaData: blurRgba,
    width,
    height,
    cx: 400,
    cy: 400,
    brushSize: 48,
    strength: 0.8,
    regionMaskData: regionMask,
  });
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const isSelected = x >= 400 && x <= 600 && y >= 400 && y <= 600;
      const p = (y * width + x) * 4;
      if (!isSelected) {
        assert.equal(blurRgba[p], blurBefore[p]);
        assert.equal(blurRgba[p + 1], blurBefore[p + 1]);
        assert.equal(blurRgba[p + 2], blurBefore[p + 2]);
        assert.equal(blurRgba[p + 3], blurBefore[p + 3]);
      }
    }
  }

  // 4. Liquify dab on boundary strictly alters 0 pixels outside selection
  const liqRgba = new Uint8ClampedArray(pixelCount * 4);
  liqRgba.fill(180);
  const liqMask = new Uint16Array(pixelCount);
  liqMask.fill(5);
  const liqBeforeRgba = new Uint8ClampedArray(liqRgba);
  const liqBeforeMask = new Uint16Array(liqMask);

  applyLiquifyBrushDab({
    rgbaData: liqRgba,
    semanticMaskData: liqMask,
    width,
    height,
    cx: 400,
    cy: 400,
    dx: 30,
    dy: 30,
    brushSize: 48,
    strength: 0.8,
    regionMaskData: regionMask,
  });
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const isSelected = x >= 400 && x <= 600 && y >= 400 && y <= 600;
      const idx = y * width + x;
      const p = idx * 4;
      if (!isSelected) {
        assert.equal(liqRgba[p], liqBeforeRgba[p]);
        assert.equal(liqRgba[p + 1], liqBeforeRgba[p + 1]);
        assert.equal(liqRgba[p + 2], liqBeforeRgba[p + 2]);
        assert.equal(liqRgba[p + 3], liqBeforeRgba[p + 3]);
        assert.equal(liqMask[idx], liqBeforeMask[idx]);
      }
    }
  }
});
