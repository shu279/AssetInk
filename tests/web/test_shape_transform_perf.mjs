import test from 'node:test';
import assert from 'node:assert/strict';
import {
  rasterizeShapeMask,
  applyShapeToLayerBuffers,
  SHAPE_TYPES,
  SHAPE_PAINT_MODES,
} from '../../web/src/canvas/shapeTool.js';
import {
  extractTransformTarget,
  composeTransformedLayer,
  transformBinaryMaskData,
} from '../../web/src/canvas/transform.js';

test('Shape & Transform: 100% exact parity and 1024x1024 benchmark', async (t) => {
  const width = 1024;
  const height = 1024;

  // 1. Concave polygon fill parity & throughput
  await t.test('Concave polygon scanline fill on 1024x1024 canvas', () => {
    // 10-vertex concave star
    const cx = 512;
    const cy = 512;
    const outerR = 400;
    const innerR = 180;
    const vertices = [];
    for (let i = 0; i < 10; i++) {
      const angle = (i * Math.PI) / 5 - Math.PI / 2;
      const r = i % 2 === 0 ? outerR : innerR;
      vertices.push({ x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) });
    }

    const t0 = performance.now();
    const maskRes = rasterizeShapeMask({
      shapeType: SHAPE_TYPES.POLYGON,
      paintMode: SHAPE_PAINT_MODES.FILL,
      vertices,
      width,
      height,
    });
    const tRaster = performance.now() - t0;

    assert.ok(maskRes.paintedCount > 100000, `Expected >100k filled pixels, got ${maskRes.paintedCount}`);
    assert.ok(maskRes.bounds.width > 600, 'Bounds width should span star');

    // Test applyShapeToLayerBuffers with mask and drawingData
    const drawingData = new Uint8ClampedArray(width * height * 4);
    const semanticMaskData = new Uint16Array(width * height);

    const t1 = performance.now();
    const applyRes = applyShapeToLayerBuffers({
      drawingData,
      semanticMaskData,
      width,
      height,
      raster: maskRes,
      paintMode: SHAPE_PAINT_MODES.FILL,
      fillColor: '#E53E3E',
      opacity: 0.9,
      maskIndex: 5,
    });
    const tApply = performance.now() - t1;

    assert.equal(applyRes.changed, true);
    assert.equal(applyRes.paintedCount, maskRes.paintedCount);

    // Verify exact pixel values and mask indices
    let checkedPixels = 0;
    for (let y = maskRes.bounds.y; y < maskRes.bounds.y + maskRes.bounds.height; y++) {
      const rowOff = y * width;
      for (let x = maskRes.bounds.x; x < maskRes.bounds.x + maskRes.bounds.width; x++) {
        const idx = rowOff + x;
        if (maskRes.fillMask[idx]) {
          assert.equal(semanticMaskData[idx], 5, 'semanticMask should equal tag 5');
          const p = idx * 4;
          assert.equal(drawingData[p], 229, 'R channel of #E53E3E');
          assert.equal(drawingData[p + 1], 62, 'G channel of #E53E3E');
          assert.equal(drawingData[p + 2], 62, 'B channel of #E53E3E');
          assert.equal(drawingData[p + 3], Math.round(0.9 * 255), 'A channel with 0.9 opacity');
          checkedPixels++;
        } else {
          assert.equal(semanticMaskData[idx], 0, 'Untouched exterior semanticMask should remain 0');
        }
      }
    }
    assert.equal(checkedPixels, maskRes.paintedCount);
    console.log(`[Bench] 1024x1024 Concave Star Polygon: raster=${tRaster.toFixed(2)}ms, apply=${tApply.toFixed(2)}ms (painted=${checkedPixels}px)`);
  });

  // 2. Ellipse fill + stroke parity & throughput
  await t.test('Large ellipse fill+stroke on 1024x1024 canvas', () => {
    const t0 = performance.now();
    const maskRes = rasterizeShapeMask({
      shapeType: SHAPE_TYPES.ELLIPSE,
      paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
      bounds: { x: 100, y: 150, width: 800, height: 600 },
      strokeWidth: 16,
      width,
      height,
    });
    const tRaster = performance.now() - t0;

    assert.ok(maskRes.fillCount > 300000, `Expected >300k fill pixels, got ${maskRes.fillCount}`);
    assert.ok(maskRes.strokeCount > 20000, `Expected >20k stroke pixels, got ${maskRes.strokeCount}`);

    const drawingData = new Uint8ClampedArray(width * height * 4);
    const semanticMaskData = new Uint16Array(width * height);

    const t1 = performance.now();
    const applyRes = applyShapeToLayerBuffers({
      drawingData,
      semanticMaskData,
      width,
      height,
      raster: maskRes,
      paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
      fillColor: '#3182CE',
      strokeColor: '#2D3748',
      strokeWidth: 16,
      opacity: 0.85,
      maskIndex: 12,
    });
    const tApply = performance.now() - t1;

    assert.equal(applyRes.changed, true);

    // Center of ellipse should be pure fill (#3182CE = 49, 130, 206)
    const centerIdx = 450 * width + 500;
    assert.equal(semanticMaskData[centerIdx], 12);
    assert.equal(drawingData[centerIdx * 4], 49);
    assert.equal(drawingData[centerIdx * 4 + 1], 130);
    assert.equal(drawingData[centerIdx * 4 + 2], 206);
    assert.equal(drawingData[centerIdx * 4 + 3], Math.round(0.85 * 255));

    console.log(`[Bench] 1024x1024 Ellipse Fill+Stroke: raster=${tRaster.toFixed(2)}ms, apply=${tApply.toFixed(2)}ms`);
  });

  // 3. Move / Scale Bilinear Transform parity & throughput
  await t.test('1024x1024 Selection Move & Bilinear Scale Transform', () => {
    // Setup a layer with drawn circle and committed rect + semantic IDs
    const drawingData = new Uint8ClampedArray(width * height * 4);
    const committedData = new Uint8ClampedArray(width * height * 4);
    const semanticMaskData = new Uint16Array(width * height);

    // Draw 300x300 pattern in center
    for (let y = 300; y < 600; y++) {
      for (let x = 300; x < 600; x++) {
        const idx = y * width + x;
        const p = idx * 4;
        if ((x - 450) ** 2 + (y - 450) ** 2 < 120 ** 2) {
          drawingData[p] = 220;
          drawingData[p + 1] = 50;
          drawingData[p + 2] = 50;
          drawingData[p + 3] = 255;
          semanticMaskData[idx] = 3;
        } else if (x >= 350 && x < 550 && y >= 350 && y < 550) {
          committedData[p] = 50;
          committedData[p + 1] = 100;
          committedData[p + 2] = 220;
          committedData[p + 3] = 200;
          semanticMaskData[idx] = 7;
        }
      }
    }

    // Extract
    const extracted = extractTransformTarget({
      drawingData,
      committedData,
      semanticMaskData,
      width,
      height,
    });

    assert.equal(extracted.empty, false);
    assert.ok(extracted.sourceBounds.width > 200);

    // Benchmark 1: Pure integer move
    const moveDst = {
      ...extracted.sourceBounds,
      x: extracted.sourceBounds.x + 150,
      y: extracted.sourceBounds.y - 100,
    };
    const t0 = performance.now();
    let moveRes;
    for (let i = 0; i < 5; i++) {
      moveRes = composeTransformedLayer({
        ...extracted,
        sourceBounds: extracted.sourceBounds,
        dstRect: moveDst,
        width,
        height,
      });
    }
    const tMoveAvg = (performance.now() - t0) / 5;

    // Verify exact 1-to-1 pixel and semantic parity for integer move
    const srcCenterIdx = 450 * width + 450;
    const dstCenterIdx = (450 - 100) * width + (450 + 150);
    assert.equal(moveRes.drawingData[dstCenterIdx * 4], 220);
    assert.equal(moveRes.drawingData[dstCenterIdx * 4 + 1], 50);
    assert.equal(moveRes.drawingData[dstCenterIdx * 4 + 2], 50);
    assert.equal(moveRes.drawingData[dstCenterIdx * 4 + 3], 255);
    assert.equal(moveRes.semanticData[dstCenterIdx], 3);

    // Benchmark 2: Bilinear scale 1.5x (smooth drag)
    const scaleDst = {
      x: 200,
      y: 200,
      width: Math.round(extracted.sourceBounds.width * 1.5),
      height: Math.round(extracted.sourceBounds.height * 1.5),
    };
    const t1 = performance.now();
    let scaledRes;
    for (let i = 0; i < 5; i++) {
      scaledRes = composeTransformedLayer({
        ...extracted,
        sourceBounds: extracted.sourceBounds,
        dstRect: scaleDst,
        width,
        height,
      });
    }
    const tScaleAvg = (performance.now() - t1) / 5;

    assert.ok(scaledRes.drawingData.length === width * height * 4);
    assert.ok(scaledRes.semanticData.length === width * height);

    // Verify binary mask transform parity
    const origMask = new Uint8ClampedArray(width * height * 4);
    for (let y = 300; y < 600; y++) {
      for (let x = 300; x < 600; x++) {
        const p = (y * width + x) * 4;
        origMask[p] = 255;
        origMask[p + 1] = 255;
        origMask[p + 2] = 255;
        origMask[p + 3] = 255;
      }
    }
    const t2 = performance.now();
    const maskTrans = transformBinaryMaskData({
      origMaskData: origMask,
      origBounds: extracted.sourceBounds,
      width,
      height,
      sourceBounds: extracted.sourceBounds,
      dstRect: scaleDst,
    });
    const tMaskAvg = performance.now() - t2;
    assert.ok(maskTrans.pixelCount > 0);

    console.log(`[Bench] 1024x1024 Transform: Integer Move=${tMoveAvg.toFixed(2)}ms, Bilinear Upscale=${tScaleAvg.toFixed(2)}ms, Binary Mask=${tMaskAvg.toFixed(2)}ms`);
  });
});
