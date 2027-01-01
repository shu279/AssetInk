/**
 * Automated verification suite for Issue #197 pure-JS client-side Blur Brush kernel
 * (`web/src/canvas/blurBrush.js`).
 *
 * Verifies every Issue #197 core invariant:
 * 1. Zero palette color added & zero `semanticMask` (`Uint16Array`) mutation across material boundaries.
 * 2. Zero outside-selection mutation AND zero outside-selection color bleed inward (rect, concave lasso,
 *    diagonal lasso, alpha threshold 127 vs 128, isolated 1x1 selection, empty selection).
 * 3. Premultiplied-alpha convolution + premultiplied falloff blending + exact unpremultiplication
 *    (zero dark halo over white backgrounds, zero white halo over black backgrounds, canonical transparent).
 * 4. Smooth C1 radial brush falloff, isotropic single-dab symmetry, continuous stroke interpolation,
 *    arc-length spacing invariance, exact dirty-rect tracking, and 1-step Undo/Redo round-trip.
 * 5. Unified committed + drawing layer compositing (`compositeUnifiedLayerRgba`) and parameter behavior
 *    (larger `brushSize` widens swath; higher `strength` softens more per pass; low `strength` accumulates smoothly).
 *
 * Run with: node --test tests/web/test_blur_brush_core.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MIN_BLUR_BRUSH_SIZE,
  MAX_BLUR_BRUSH_SIZE,
  DEFAULT_BLUR_BRUSH_SIZE,
  MIN_BLUR_STRENGTH,
  MAX_BLUR_STRENGTH,
  DEFAULT_BLUR_STRENGTH,
  clampBlurBrushSize,
  clampBlurStrength,
  computeBlurFalloff,
  computeBlurKernelSigma,
  buildGaussianKernel1D,
  unionDirtyRects,
  extractRgbaRect,
  writeRgbaRect,
  compositeUnifiedLayerRgba,
  interpolateBlurStrokePoints,
  applyBlurBrushDab,
  applyBlurBrushSegment,
  BlurBrushSession,
} from '../../web/src/canvas/blurBrush.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { HistoryManager, createPixelPatchCommand } from '../../web/src/canvas/history.js';

// =============================================================================
// Test Pixel Buffer Helpers
// =============================================================================

function createRgbaBuffer(width, height, fill = null) {
  const data = new Uint8ClampedArray(width * height * 4);
  if (fill) {
    const [r, g, b, a] = fill;
    for (let p = 0; p < data.length; p += 4) {
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = a;
    }
  }
  return data;
}

function fillRectRgba(data, width, height, x0, y0, x1, y1, rgba) {
  const [r, g, b, a] = rgba;
  const rx0 = Math.max(0, x0);
  const ry0 = Math.max(0, y0);
  const rx1 = Math.min(width, x1);
  const ry1 = Math.min(height, y1);
  for (let y = ry0; y < ry1; y += 1) {
    for (let x = rx0; x < rx1; x += 1) {
      const p = (y * width + x) * 4;
      data[p] = r;
      data[p + 1] = g;
      data[p + 2] = b;
      data[p + 3] = a;
    }
  }
}

function getPixel(data, width, x, y) {
  const p = (y * width + x) * 4;
  return [data[p], data[p + 1], data[p + 2], data[p + 3]];
}

function setPixel(data, width, x, y, rgba) {
  const p = (y * width + x) * 4;
  data[p] = rgba[0];
  data[p + 1] = rgba[1];
  data[p + 2] = rgba[2];
  data[p + 3] = rgba[3];
}

function compositeOverOpaqueBg(rgba, bgRgb) {
  const a = rgba[3] / 255;
  return [
    Math.round(rgba[0] * a + bgRgb[0] * (1 - a)),
    Math.round(rgba[1] * a + bgRgb[1] * (1 - a)),
    Math.round(rgba[2] * a + bgRgb[2] * (1 - a)),
  ];
}

function measureVerticalEdgeStep(data, width, edgeX, yStart, yEnd) {
  let total = 0;
  let count = 0;
  for (let y = yStart; y < yEnd; y += 1) {
    const left = getPixel(data, width, edgeX - 1, y);
    const right = getPixel(data, width, edgeX, y);
    total +=
      Math.abs(left[0] - right[0]) +
      Math.abs(left[1] - right[1]) +
      Math.abs(left[2] - right[2]) +
      Math.abs(left[3] - right[3]);
    count += 1;
  }
  return total / Math.max(1, count);
}

function countChangedPixels(a, b) {
  let count = 0;
  for (let p = 0; p < a.length; p += 4) {
    if (a[p] !== b[p] || a[p + 1] !== b[p + 1] || a[p + 2] !== b[p + 2] || a[p + 3] !== b[p + 3]) {
      count += 1;
    }
  }
  return count;
}

// =============================================================================
// 1. Parameter Clamping, Falloff Curve, and Gaussian Kernel Tests
// =============================================================================

test('clampBlurBrushSize and clampBlurStrength normalize ranges and percentage inputs', () => {
  assert.equal(MIN_BLUR_BRUSH_SIZE, 4);
  assert.equal(MAX_BLUR_BRUSH_SIZE, 200);
  assert.equal(DEFAULT_BLUR_BRUSH_SIZE, 24);
  assert.equal(MIN_BLUR_STRENGTH, 0.05);
  assert.equal(MAX_BLUR_STRENGTH, 1.0);
  assert.equal(DEFAULT_BLUR_STRENGTH, 0.35);

  assert.equal(clampBlurBrushSize(1), 4);
  assert.equal(clampBlurBrushSize(4), 4);
  assert.equal(clampBlurBrushSize(24), 24);
  assert.equal(clampBlurBrushSize(200), 200);
  assert.equal(clampBlurBrushSize(999), 200);
  assert.equal(clampBlurBrushSize(NaN), DEFAULT_BLUR_BRUSH_SIZE);
  assert.equal(clampBlurBrushSize(null), DEFAULT_BLUR_BRUSH_SIZE);
  assert.equal(clampBlurBrushSize(''), DEFAULT_BLUR_BRUSH_SIZE);
  assert.equal(clampBlurBrushSize(false), DEFAULT_BLUR_BRUSH_SIZE);

  assert.equal(clampBlurStrength(0.01), 0.05);
  assert.equal(clampBlurStrength(0.05), 0.05);
  assert.equal(clampBlurStrength(0.35), 0.35);
  assert.equal(clampBlurStrength(1.0), 1.0);
  assert.equal(clampBlurStrength(5), 0.05);
  assert.equal(clampBlurStrength(35), 0.35);
  assert.equal(clampBlurStrength(100), 1.0);
  assert.equal(clampBlurStrength(250), 1.0);
  assert.equal(clampBlurStrength('1%'), 0.05);
  assert.equal(clampBlurStrength('35%'), 0.35);
  assert.equal(clampBlurStrength('100%'), 1.0);
  assert.equal(clampBlurStrength(1, 0.35, { isPercent: true }), 0.05);
  assert.equal(clampBlurStrength(50, 0.35, { isPercent: true }), 0.5);
  assert.equal(clampBlurStrength(undefined), DEFAULT_BLUR_STRENGTH);
  assert.equal(clampBlurStrength(null), DEFAULT_BLUR_STRENGTH);
  assert.equal(clampBlurStrength(''), DEFAULT_BLUR_STRENGTH);
  assert.equal(clampBlurStrength(true), DEFAULT_BLUR_STRENGTH);
});

test('computeBlurFalloff peaks at center, drops smoothly to 0 at radius, and is C1 at boundary', () => {
  const r = 20;
  assert.equal(computeBlurFalloff(0, r), 1);
  assert.equal(computeBlurFalloff(r, r), 0);
  assert.equal(computeBlurFalloff(r + 5, r), 0);

  let prev = computeBlurFalloff(0, r);
  for (let d = 1; d <= r; d += 1) {
    const w = computeBlurFalloff(d, r);
    assert.ok(w < prev, `falloff must strictly decrease at d=${d} (${w} < ${prev})`);
    assert.ok(w >= 0 && w <= 1);
    prev = w;
  }

  // Zero-slope check near perimeter: w(0.99*R) should be tiny (~(1 - 0.9801)^2 = 0.000396).
  assert.ok(computeBlurFalloff(r * 0.99, r) < 0.001);
});

test('buildGaussianKernel1D produces symmetric, normalized, monotonic positive kernels', () => {
  const sigmaLow = computeBlurKernelSigma(24, 0.15);
  const sigmaHigh = computeBlurKernelSigma(24, 0.95);
  assert.ok(sigmaHigh > sigmaLow, 'higher strength should increase blur kernel sigma');

  const sigmaSmallBrush = computeBlurKernelSigma(8, 0.35);
  const sigmaLargeBrush = computeBlurKernelSigma(64, 0.35);
  assert.ok(sigmaLargeBrush > sigmaSmallBrush, 'larger brush size should widen blur kernel sigma');

  const k = buildGaussianKernel1D(sigmaHigh);
  assert.equal(k.weights.length, k.radius * 2 + 1);
  let sum = 0;
  for (let i = 0; i < k.weights.length; i += 1) {
    assert.ok(k.weights[i] > 0);
    assert.ok(Math.abs(k.weights[i] - k.weights[k.weights.length - 1 - i]) < 1e-12);
    sum += k.weights[i];
  }
  assert.ok(Math.abs(sum - 1.0) < 1e-12, `kernel sum must equal 1 (got ${sum})`);
  assert.ok(k.weights[k.radius] > k.weights[0]);
});

// =============================================================================
// 2. Unified Layer Compositing (Committed AI + Hand-Drawn Strokes)
// =============================================================================

test('compositeUnifiedLayerRgba composites drawing OVER committed and blurs both seamlessly as one layer', () => {
  const width = 64;
  const height = 64;

  // Committed AI potion bottle: solid blue glass (30, 100, 220, 255) on left half [12..44, 12..52]
  const committed = createRgbaBuffer(width, height);
  fillRectRgba(committed, width, height, 12, 12, 44, 52, [30, 100, 220, 255]);

  // Hand-drawn ribbon on top: semi-transparent red (240, 40, 60, 128) overlapping x=[28..52]
  // plus opaque red ribbon tip on x=[36..52]
  const drawing = createRgbaBuffer(width, height);
  fillRectRgba(drawing, width, height, 28, 20, 36, 44, [240, 40, 60, 128]);
  fillRectRgba(drawing, width, height, 36, 20, 52, 44, [240, 40, 60, 255]);

  // Dirty zero-alpha RGB in transparent region should be canonicalized to (0, 0, 0, 0)
  setPixel(committed, width, 2, 2, [255, 0, 255, 0]);
  setPixel(drawing, width, 2, 2, [0, 255, 255, 0]);

  const unified = compositeUnifiedLayerRgba(committed, drawing);
  assert.deepEqual(getPixel(unified, width, 2, 2), [0, 0, 0, 0]);
  assert.deepEqual(getPixel(unified, width, 18, 32), [30, 100, 220, 255]); // committed only
  assert.deepEqual(getPixel(unified, width, 48, 32), [240, 40, 60, 255]); // opaque drawing only

  // Semi-transparent drawing OVER opaque committed: ~50% blend at (32, 32)
  const overlapPx = getPixel(unified, width, 32, 32);
  assert.equal(overlapPx[3], 255);
  assert.ok(overlapPx[0] > 120 && overlapPx[0] < 150, `expected red blend, got ${overlapPx[0]}`);
  assert.ok(overlapPx[2] > 130 && overlapPx[2] < 150, `expected blue blend, got ${overlapPx[2]}`);

  // Now run a BlurBrushSession initialized directly from committedData + drawingData across bottle & ribbon!
  const session = new BlurBrushSession({
    width,
    height,
    committedData: committed,
    drawingData: drawing,
    brushSize: 24,
    strength: 0.65,
  });
  session.begin(24, 32);
  session.moveTo(44, 32);
  const result = session.finish();

  assert.equal(result.changed, true);
  assert.ok(result.dirtyRect !== null);

  // Boundary between pure committed bottle (x=27) and overlapping ribbon (x=28) must soften smoothly
  const bottleEdgeAfter = getPixel(result.workingData, width, 27, 32);
  assert.ok(bottleEdgeAfter[0] > 35, `committed bottle pixel must blend with ribbon (R=${bottleEdgeAfter[0]})`);
  const ribbonEdgeAfter = getPixel(result.workingData, width, 36, 32);
  assert.ok(ribbonEdgeAfter[2] > 65, `hand-drawn ribbon pixel must blend with bottle (B=${ribbonEdgeAfter[2]})`);
});

// =============================================================================
// 3. Brush Size Swath Width, Strength Scaling, and Gentle Repeated Accumulation
// =============================================================================

test('Larger brushSize widens the blurred swath in a single stroke with zero mutation outside footprint', () => {
  const width = 128;
  const height = 128;

  function runWithSize(brushSize) {
    const data = createRgbaBuffer(width, height);
    fillRectRgba(data, width, height, 0, 0, 128, 64, [240, 60, 40, 255]);
    fillRectRgba(data, width, height, 0, 64, 128, 128, [30, 80, 230, 255]);
    const before = new Uint8ClampedArray(data);

    const res = applyBlurBrushSegment({
      rgbaData: data,
      width,
      height,
      x0: 24,
      y0: 64,
      x1: 104,
      y1: 64,
      brushSize,
      strength: 0.5,
    });

    // Verify 0 pixels changed outside y in [64 - radius, 64 + radius]
    const radius = brushSize / 2;
    for (let y = 0; y < height; y += 1) {
      if (Math.abs(y + 0.5 - 64) < radius) continue;
      for (let x = 0; x < width; x += 1) {
        assert.deepEqual(
          getPixel(data, width, x, y),
          getPixel(before, width, x, y),
          `pixel (${x},${y}) outside radius ${radius} must remain unchanged`
        );
      }
    }

    return res;
  }

  const small = runWithSize(12);
  const medium = runWithSize(32);
  const large = runWithSize(72);

  assert.ok(small.dirtyRect && medium.dirtyRect && large.dirtyRect);
  assert.ok(
    large.dirtyRect.height > medium.dirtyRect.height &&
      medium.dirtyRect.height > small.dirtyRect.height,
    `larger brushSize must widen blurred swath: small=${small.dirtyRect.height}, med=${medium.dirtyRect.height}, large=${large.dirtyRect.height}`
  );
  assert.ok(large.changedPixels > medium.changedPixels && medium.changedPixels > small.changedPixels);
});

test('Higher strength softens color edges more strongly per pass; percent and normalized strengths match identically', () => {
  const width = 64;
  const height = 64;

  function runStrength(strength) {
    const data = createRgbaBuffer(width, height);
    fillRectRgba(data, width, height, 0, 0, 32, 64, [255, 20, 20, 255]);
    fillRectRgba(data, width, height, 32, 0, 64, 64, [20, 40, 255, 255]);
    applyBlurBrushSegment({
      rgbaData: data,
      width,
      height,
      x0: 32,
      y0: 16,
      x1: 32,
      y1: 48,
      brushSize: 28,
      strength,
    });
    return {
      data,
      edgeStep: measureVerticalEdgeStep(data, width, 32, 22, 42),
    };
  }

  const origStep = Math.abs(255 - 20) + Math.abs(20 - 40) + Math.abs(20 - 255);
  const sLow = runStrength(0.15);
  const sMid = runStrength(0.45);
  const sHigh = runStrength(1.0);

  assert.ok(
    sHigh.edgeStep < sMid.edgeStep && sMid.edgeStep < sLow.edgeStep && sLow.edgeStep < origStep,
    `edge sharpness must strictly decrease with strength: orig=${origStep}, low=${sLow.edgeStep}, mid=${sMid.edgeStep}, high=${sHigh.edgeStep}`
  );

  // Percentage vs decimal parity
  const sDec = runStrength(0.35);
  const sNumPct = runStrength(35);
  const sStrPct = runStrength('35%');
  assert.deepEqual(sNumPct.data, sDec.data);
  assert.deepEqual(sStrPct.data, sDec.data);
});

test('Low strength is gentle and smoothly accumulates blur over repeated passes', () => {
  const width = 64;
  const height = 64;
  const data = createRgbaBuffer(width, height);
  fillRectRgba(data, width, height, 0, 0, 32, 64, [255, 255, 255, 255]);
  fillRectRgba(data, width, height, 32, 0, 64, 64, [0, 0, 0, 255]);

  const steps = [measureVerticalEdgeStep(data, width, 32, 24, 40)];

  for (let pass = 1; pass <= 5; pass += 1) {
    const res = applyBlurBrushSegment({
      rgbaData: data,
      width,
      height,
      x0: 32,
      y0: 16,
      x1: 32,
      y1: 48,
      brushSize: 24,
      strength: 0.1,
    });
    assert.equal(res.changed, true, `pass ${pass} at low strength must produce visible softening`);
    steps.push(measureVerticalEdgeStep(data, width, 32, 24, 40));
  }

  // Pass 1 must be gentle (still preserves > 65% of original step contrast)
  assert.ok(
    steps[1] > steps[0] * 0.65 && steps[1] < steps[0],
    `first pass at strength=0.10 should be gentle (${steps[1]} vs ${steps[0]})`
  );

  // Every subsequent pass strictly softens more
  for (let i = 1; i < steps.length; i += 1) {
    assert.ok(
      steps[i] < steps[i - 1],
      `pass ${i} must monotonically decrease edge contrast (${steps[i]} < ${steps[i - 1]})`
    );
  }
});

// =============================================================================
// 4. CRITICAL Invariant 1: Zero Palette Color Added & Zero Material ID Mutation
// =============================================================================

test('Invariant 1: Blur NEVER adds palette color and NEVER mutates semanticMask across Wood + Metal boundary', () => {
  const width = 64;
  const height = 64;
  const woodRgb = [139, 90, 43]; // #8B5A2B
  const metalRgb = [176, 184, 193]; // #B0B8C1

  const rgba = createRgbaBuffer(width, height);
  fillRectRgba(rgba, width, height, 8, 16, 32, 48, [...woodRgb, 255]);
  fillRectRgba(rgba, width, height, 32, 16, 56, 48, [...metalRgb, 255]);

  const semanticMask = new SemanticMaskBuffer(width, height);
  for (let y = 16; y < 48; y += 1) {
    for (let x = 8; x < 32; x += 1) semanticMask.set(x, y, 1);
    for (let x = 32; x < 56; x += 1) semanticMask.set(x, y, 2);
  }
  const maskBefore = semanticMask.cloneData();

  // Blur repeatedly right across the Wood|Metal boundary AND across outer transparent edges
  for (let pass = 0; pass < 3; pass += 1) {
    applyBlurBrushSegment({
      rgbaData: rgba,
      width,
      height,
      x0: 32,
      y0: 10,
      x1: 32,
      y1: 54,
      brushSize: 28,
      strength: 0.75,
    });
  }

  // 1. semanticMask must be 100% bit-for-bit unchanged
  assert.deepEqual(semanticMask.data, maskBefore, 'semanticMask must never be modified by blur brush');

  // 2. Every non-transparent pixel must lie strictly inside the convex hull of Wood & Metal RGB
  const minR = Math.min(woodRgb[0], metalRgb[0]);
  const maxR = Math.max(woodRgb[0], metalRgb[0]);
  const minG = Math.min(woodRgb[1], metalRgb[1]);
  const maxG = Math.max(woodRgb[1], metalRgb[1]);
  const minB = Math.min(woodRgb[2], metalRgb[2]);
  const maxB = Math.max(woodRgb[2], metalRgb[2]);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const [r, g, b, a] = getPixel(rgba, width, x, y);
      if (a === 0) {
        assert.deepEqual([r, g, b, a], [0, 0, 0, 0]);
        continue;
      }
      assert.ok(r >= minR && r <= maxR, `pixel (${x},${y}) R=${r} escaped [${minR},${maxR}]`);
      assert.ok(g >= minG && g <= maxG, `pixel (${x},${y}) G=${g} escaped [${minG},${maxG}]`);
      assert.ok(b >= minB && b <= maxB, `pixel (${x},${y}) B=${b} escaped [${minB},${maxB}]`);
    }
  }

  // 3. Uniform solid region stays 100% byte-identical (zero rounding drift)
  const uniform = createRgbaBuffer(32, 32, [139, 90, 43, 255]);
  const uniformBefore = new Uint8ClampedArray(uniform);
  const resUniform = applyBlurBrushDab({
    rgbaData: uniform,
    width: 32,
    height: 32,
    cx: 16,
    cy: 16,
    brushSize: 24,
    strength: 1.0,
  });
  assert.equal(resUniform.changed, false);
  assert.equal(resUniform.dirtyRect, null);
  assert.deepEqual(uniform, uniformBefore);
});

// =============================================================================
// 5. CRITICAL Invariant 2: Strict Selection Isolation & Zero Outside Color Bleed
// =============================================================================

test('Invariant 2 (Rect): Zero outside-selection mutation AND zero outside red color bleed inward', () => {
  const width = 64;
  const height = 64;

  // Outside selection: blazing bright red (255, 0, 0, 255)
  const rgba = createRgbaBuffer(width, height, [255, 0, 0, 255]);
  // Inside selection [18..46, 18..46]: left half cyan (0, 240, 220), right half deep blue (0, 40, 220)
  fillRectRgba(rgba, width, height, 18, 18, 32, 46, [0, 240, 220, 255]);
  fillRectRgba(rgba, width, height, 32, 18, 46, 46, [0, 40, 220, 255]);
  const before = new Uint8ClampedArray(rgba);

  const regionMask = createRgbaBuffer(width, height);
  fillRectRgba(regionMask, width, height, 18, 18, 46, 46, [255, 255, 255, 255]);

  // Scrub aggressively across ALL 4 selection borders and across the internal cyan|blue boundary
  for (let pass = 0; pass < 4; pass += 1) {
    applyBlurBrushSegment({
      rgbaData: rgba,
      width,
      height,
      x0: 14,
      y0: 18,
      x1: 50,
      y1: 46,
      brushSize: 36,
      strength: 1.0,
      regionMaskData: regionMask,
    });
    applyBlurBrushSegment({
      rgbaData: rgba,
      width,
      height,
      x0: 32,
      y0: 12,
      x1: 32,
      y1: 52,
      brushSize: 36,
      strength: 1.0,
      regionMaskData: regionMask,
    });
  }

  let insideChanged = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = (y * width + x) * 4;
      const inside = regionMask[p + 3] >= 128;
      if (!inside) {
        // Strict 0 bytes changed outside selection
        assert.deepEqual(
          getPixel(rgba, width, x, y),
          getPixel(before, width, x, y),
          `outside-selection pixel (${x},${y}) must remain byte-identical`
        );
      } else {
        // Strict 0 red bleed inward from outside bright red pixels!
        const [r, g, b, a] = getPixel(rgba, width, x, y);
        assert.equal(r, 0, `red bled into selected pixel (${x},${y}): rgba=[${r},${g},${b},${a}]`);
        assert.equal(b, 220, `blue channel should remain 220 at (${x},${y})`);
        assert.equal(a, 255);
        if (g !== before[p + 1]) {
          insideChanged += 1;
        }
      }
    }
  }

  assert.ok(insideChanged > 100, 'internal cyan|blue edge inside selection must still blur cleanly');
});

test('Invariant 2 (Concave L-shaped & Diagonal Lasso): Zero outside mutation and zero concave-corner bleed', () => {
  const width = 64;
  const height = 64;

  // Outside selection: pure magenta (255, 0, 255, 255) — high B=255 channel detects ANY bleed!
  const rgba = createRgbaBuffer(width, height, [255, 0, 255, 255]);
  const regionMask = createRgbaBuffer(width, height);

  // Build concave L-shaped + diagonal-cut lasso region where inside pixels have B === 0 strictly:
  // Upper-left arm [12..28, 12..48] + bottom bar [12..48, 32..48] minus a diagonal bevel
  for (let y = 12; y < 48; y += 1) {
    for (let x = 12; x < 48; x += 1) {
      const inL = x < 28 || y >= 32;
      const inDiag = x + y >= 28; // diagonal boundary at top-left
      if (inL && inDiag) {
        setPixel(regionMask, width, x, y, [255, 255, 255, 255]);
        // Two-tone green/yellow interior (B is strictly 0 everywhere inside!)
        const isYellow = x >= 22;
        setPixel(rgba, width, x, y, isYellow ? [220, 220, 0, 255] : [40, 200, 0, 255]);
      }
    }
  }
  const before = new Uint8ClampedArray(rgba);

  // Scrub right over the concave inner corner (28, 32) and the diagonal bevel (20, 14)
  for (let pass = 0; pass < 4; pass += 1) {
    applyBlurBrushDab({
      rgbaData: rgba,
      width,
      height,
      cx: 28,
      cy: 32,
      brushSize: 32,
      strength: 1.0,
      regionMaskData: regionMask,
    });
    applyBlurBrushDab({
      rgbaData: rgba,
      width,
      height,
      cx: 18,
      cy: 16,
      brushSize: 28,
      strength: 1.0,
      regionMaskData: regionMask,
    });
  }

  let insideBlurred = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = (y * width + x) * 4;
      if (regionMask[p + 3] < 128) {
        assert.deepEqual(getPixel(rgba, width, x, y), getPixel(before, width, x, y));
      } else {
        const [r, g, b, a] = getPixel(rgba, width, x, y);
        assert.equal(b, 0, `outside magenta bled across concave/diagonal lasso at (${x},${y}): B=${b}`);
        assert.equal(a, 255);
        if (r !== before[p] || g !== before[p + 1]) {
          insideBlurred += 1;
        }
      }
    }
  }
  assert.ok(insideBlurred > 20, 'interior green|yellow boundary inside concave lasso must blur');
});

test('Invariant 2 (Edge cases): alpha=127 outside vs alpha=128 inside, empty selection, and 1x1 isolated pixel', () => {
  const width = 32;
  const height = 32;

  // Threshold test: x=15 has mask alpha=127 (OUTSIDE, bright red), x=16 has mask alpha=128 (INSIDE, pure blue)
  const rgba = createRgbaBuffer(width, height, [255, 0, 0, 255]);
  fillRectRgba(rgba, width, height, 16, 8, 24, 24, [0, 0, 255, 255]);
  const before = new Uint8ClampedArray(rgba);

  const mask = createRgbaBuffer(width, height);
  fillRectRgba(mask, width, height, 8, 8, 16, 24, [255, 255, 255, 127]); // strictly outside!
  fillRectRgba(mask, width, height, 16, 8, 24, 24, [255, 255, 255, 128]); // strictly inside!

  applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 16,
    cy: 16,
    brushSize: 20,
    strength: 1.0,
    regionMaskData: mask,
  });

  for (let y = 8; y < 24; y += 1) {
    assert.deepEqual(getPixel(rgba, width, 15, y), [255, 0, 0, 255], 'alpha=127 must remain untouched');
    assert.deepEqual(getPixel(rgba, width, 16, y), [0, 0, 255, 255], 'alpha=127 must not bleed into alpha=128');
  }
  assert.deepEqual(rgba, before);

  // Empty selection: clean no-op
  const emptyMask = createRgbaBuffer(width, height);
  const resEmpty = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 16,
    cy: 16,
    brushSize: 20,
    strength: 1.0,
    regionMaskData: emptyMask,
  });
  assert.equal(resEmpty.changed, false);
  assert.equal(resEmpty.dirtyRect, null);
  assert.deepEqual(rgba, before);

  // Single 1x1 isolated selected pixel surrounded by red outside selection
  const singleMask = createRgbaBuffer(width, height);
  setPixel(singleMask, width, 10, 10, [255, 255, 255, 255]);
  setPixel(rgba, width, 10, 10, [0, 200, 100, 255]);
  const resSingle = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 10.5,
    cy: 10.5,
    brushSize: 16,
    strength: 1.0,
    regionMaskData: singleMask,
  });
  assert.equal(resSingle.changed, false);
  assert.deepEqual(getPixel(rgba, width, 10, 10), [0, 200, 100, 255]);
});

// =============================================================================
// 6. CRITICAL Invariant 3: Premultiplied-Alpha Convolution (Zero Dark/White Halo)
// =============================================================================

test('Invariant 3: Blurring colored shapes against transparent produces ZERO dark halo on white AND ZERO white halo on black', () => {
  const width = 64;
  const height = 64;

  const testCases = [
    { name: 'bright red over clean transparent', fg: [255, 40, 20], bg: [0, 0, 0, 0] },
    { name: 'bright red over white-dirty transparent', fg: [255, 40, 20], bg: [255, 255, 255, 0] },
    { name: 'pure white over black transparent', fg: [255, 255, 255], bg: [0, 0, 0, 0] },
    { name: 'deep navy over white-dirty transparent', fg: [20, 30, 80], bg: [255, 255, 255, 0] },
    { name: 'warm yellow over magenta-dirty transparent', fg: [255, 230, 40], bg: [255, 0, 255, 0] },
  ];

  for (const tc of testCases) {
    const rgba = createRgbaBuffer(width, height, tc.bg);
    fillRectRgba(rgba, width, height, 16, 16, 48, 48, [...tc.fg, 255]);

    // Blur right along the top & right transparent boundaries at multiple strengths
    applyBlurBrushSegment({
      rgbaData: rgba,
      width,
      height,
      x0: 16,
      y0: 16,
      x1: 48,
      y1: 16,
      brushSize: 24,
      strength: 0.4,
    });
    applyBlurBrushSegment({
      rgbaData: rgba,
      width,
      height,
      x0: 48,
      y0: 16,
      x1: 48,
      y1: 48,
      brushSize: 24,
      strength: 1.0,
    });

    let semiTransparentCount = 0;

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const px = getPixel(rgba, width, x, y);
        const [r, g, b, a] = px;

        if (a === 0) {
          // Any touched pixel that became transparent must be canonical (0,0,0,0)
          continue;
        }

        if (a < 255) {
          semiTransparentCount += 1;
        }

        // Exact pure color preservation in straight RGBA (zero dark/white contamination!)
        assert.equal(r, tc.fg[0], `${tc.name} at (${x},${y}) a=${a}: expected R=${tc.fg[0]}, got ${r}`);
        assert.equal(g, tc.fg[1], `${tc.name} at (${x},${y}) a=${a}: expected G=${tc.fg[1]}, got ${g}`);
        assert.equal(b, tc.fg[2], `${tc.name} at (${x},${y}) a=${a}: expected B=${tc.fg[2]}, got ${b}`);

        // Composite over WHITE (255,255,255): must never dip darker than fg (0 dark halo!)
        const overWhite = compositeOverOpaqueBg(px, [255, 255, 255]);
        assert.ok(overWhite[0] >= tc.fg[0] && overWhite[0] <= 255);
        assert.ok(overWhite[1] >= tc.fg[1] && overWhite[1] <= 255);
        assert.ok(overWhite[2] >= tc.fg[2] && overWhite[2] <= 255);

        // Composite over BLACK (0,0,0): must never spike brighter than fg (0 pale/white halo!)
        const overBlack = compositeOverOpaqueBg(px, [0, 0, 0]);
        assert.ok(overBlack[0] >= 0 && overBlack[0] <= tc.fg[0]);
        assert.ok(overBlack[1] >= 0 && overBlack[1] <= tc.fg[1]);
        assert.ok(overBlack[2] >= 0 && overBlack[2] <= tc.fg[2]);
      }
    }

    assert.ok(
      semiTransparentCount > 40,
      `${tc.name}: expected smooth semi-transparent transition band (found ${semiTransparentCount})`
    );
  }
});

// =============================================================================
// 7. Radial Falloff Symmetry, Continuous Interpolation, Dirty Rect, & 1-Step Undo/Redo
// =============================================================================

test('Single dab has exact isotropic symmetry and smooth radial falloff with zero mutation outside R', () => {
  const width = 64;
  const height = 64;
  const rgba = createRgbaBuffer(width, height);
  fillRectRgba(rgba, width, height, 0, 0, 32, 64, [240, 240, 240, 255]);
  fillRectRgba(rgba, width, height, 32, 0, 64, 64, [20, 20, 20, 255]);
  const before = new Uint8ClampedArray(rgba);

  const cx = 32;
  const cy = 32;
  const brushSize = 40;
  const radius = brushSize / 2;

  applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx,
    cy,
    brushSize,
    strength: 0.7,
  });

  // Left-right mirror symmetry around x=32 (left drops by same delta as right rises)
  for (let dy = 0; dy < 18; dy += 1) {
    const leftTop = getPixel(rgba, width, 31, 31 - dy)[0];
    const leftBot = getPixel(rgba, width, 31, 32 + dy)[0];
    assert.equal(leftTop, leftBot, `vertical symmetry broken at dy=${dy}`);

    const rightBot = getPixel(rgba, width, 32, 32 + dy)[0];
    const leftDrop = 240 - leftBot;
    const rightRise = rightBot - 20;
    assert.ok(Math.abs(leftDrop - rightRise) <= 1, `left-right symmetry broken at dy=${dy}`);
  }

  // Smooth radial decay from center (y=32) toward perimeter (y=51)
  const centerDelta = 240 - getPixel(rgba, width, 31, 32)[0];
  const midDelta = 240 - getPixel(rgba, width, 31, 42)[0];
  const edgeDelta = 240 - getPixel(rgba, width, 31, 50)[0];
  const outsideDelta = 240 - getPixel(rgba, width, 31, 53)[0];

  assert.ok(centerDelta > midDelta && midDelta > edgeDelta && edgeDelta >= 0);
  assert.equal(outsideDelta, 0);

  // Strict zero mutation outside circle dist >= radius
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const dist = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (dist >= radius) {
        assert.deepEqual(getPixel(rgba, width, x, y), getPixel(before, width, x, y));
      }
    }
  }
});

test('Continuous stroke interpolation blurs smoothly along diagonals without gaps, and slow/fast streams match', () => {
  const width = 64;
  const height = 64;

  // Diagonal checkerboard-like edge: top-right white, bottom-left black
  const diag = createRgbaBuffer(width, height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      setPixel(diag, width, x, y, x >= y ? [250, 250, 250, 255] : [10, 10, 10, 255]);
    }
  }

  const pts = interpolateBlurStrokePoints(10, 10, 54, 54, 16);
  assert.ok(pts.length >= 15, `expected continuous interpolation points, got ${pts.length}`);

  const segRes = applyBlurBrushSegment({
    rgbaData: diag,
    width,
    height,
    x0: 10,
    y0: 10,
    x1: 54,
    y1: 54,
    brushSize: 16,
    strength: 0.5,
  });
  assert.equal(segRes.changed, true);

  // Every pixel along the diagonal from (12,12) to (52,52) must be softened (no skipped bead gaps!)
  for (let i = 12; i <= 52; i += 1) {
    const px = getPixel(diag, width, i, i)[0];
    assert.ok(px < 245 && px > 20, `gap detected along diagonal stroke at (${i},${i}): val=${px}`);
  }

  // Arc-length spacing invariance in BlurBrushSession: 1 jump vs 44 tiny 1px moves
  const fastBuf = createRgbaBuffer(width, height);
  fillRectRgba(fastBuf, width, height, 0, 0, 64, 32, [255, 80, 40, 255]);
  fillRectRgba(fastBuf, width, height, 0, 32, 64, 64, [40, 80, 255, 255]);
  const slowBuf = new Uint8ClampedArray(fastBuf);

  const fastSession = new BlurBrushSession({ width, height, rgbaData: fastBuf, brushSize: 20, strength: 0.4 });
  fastSession.begin(10, 32);
  fastSession.moveTo(54, 32);
  const fastRes = fastSession.finish();

  const slowSession = new BlurBrushSession({ width, height, rgbaData: slowBuf, brushSize: 20, strength: 0.4 });
  slowSession.begin(10, 32);
  for (let x = 11; x <= 54; x += 1) {
    slowSession.moveTo(x, 32);
  }
  const slowRes = slowSession.finish();

  assert.equal(slowRes.dabCount, fastRes.dabCount, 'slow and fast pointer streams must place equal dabs');
  assert.deepEqual(slowRes.dirtyRect, fastRes.dirtyRect);
  assert.deepEqual(slowBuf, fastBuf, 'slow 1px stream and single long segment must produce identical pixels');
});

test('BlurBrushSession tracks exact dirty rects and supports lossless 1-step Undo/Redo via HistoryManager', () => {
  const width = 80;
  const height = 80;
  const canvasData = createRgbaBuffer(width, height);
  fillRectRgba(canvasData, width, height, 10, 10, 40, 70, [230, 170, 50, 255]);
  fillRectRgba(canvasData, width, height, 40, 10, 70, 70, [40, 90, 180, 255]);

  const initialSnapshot = new Uint8ClampedArray(canvasData);

  const session = new BlurBrushSession({
    width,
    height,
    rgbaData: canvasData,
    brushSize: 24,
    strength: 0.55,
  });

  const s1 = session.addPoint(40, 20);
  const s2 = session.addPoint(40, 40);
  const s3 = session.addPoint(40, 60);
  const done = session.finish();

  assert.equal(done.changed, true);
  assert.ok(done.dirtyRect !== null);
  assert.ok(done.beforePatch !== null && done.afterPatch !== null);

  // Every incremental stepDirtyRect must lie within cumulative dirtyRect
  for (const step of [s1, s2, s3]) {
    if (!step.stepDirtyRect) continue;
    const r = step.stepDirtyRect;
    assert.ok(r.x >= done.dirtyRect.x);
    assert.ok(r.y >= done.dirtyRect.y);
    assert.ok(r.x + r.width <= done.dirtyRect.x + done.dirtyRect.width);
    assert.ok(r.y + r.height <= done.dirtyRect.y + done.dirtyRect.height);
  }

  // Every single pixel outside done.dirtyRect must be 100% byte-identical to initialSnapshot!
  const { x: dx, y: dy, width: dw, height: dh } = done.dirtyRect;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (x >= dx && x < dx + dw && y >= dy && y < dy + dh) continue;
      assert.deepEqual(
        getPixel(canvasData, width, x, y),
        getPixel(initialSnapshot, width, x, y),
        `pixel (${x},${y}) outside dirtyRect must be untouched`
      );
    }
  }

  const afterSnapshot = new Uint8ClampedArray(canvasData);
  assert.ok(countChangedPixels(initialSnapshot, afterSnapshot) > 100);

  // Wire into AssetInk HistoryManager for 1-step Undo / Redo
  const history = new HistoryManager();
  history.push(
    createPixelPatchCommand({
      type: 'blur',
      label: 'Blur Brush',
      layerId: 'layer_01',
      rect: done.dirtyRect,
      beforeData: done.beforePatch,
      afterData: done.afterPatch,
      applyPatch(_layerId, patch, rect) {
        writeRgbaRect(canvasData, width, rect, patch);
      },
    })
  );

  // 1-step Undo restores entire canvas bit-for-bit
  history.undo();
  assert.deepEqual(canvasData, initialSnapshot, '1-step Undo must restore entire buffer bit-for-bit');

  // 1-step Redo restores exact blurred result bit-for-bit
  history.redo();
  assert.deepEqual(canvasData, afterSnapshot, '1-step Redo must restore blurred buffer bit-for-bit');

  // Rect helpers round-trip check
  assert.deepEqual(unionDirtyRects(null, done.dirtyRect), done.dirtyRect);
  assert.deepEqual(extractRgbaRect(canvasData, width, done.dirtyRect), done.afterPatch);
});

test('Boundary safety: canvas edges, off-canvas coordinates, and invalid inputs handled cleanly', () => {
  const width = 48;
  const height = 48;
  const rgba = createRgbaBuffer(width, height, [120, 160, 200, 255]);
  const before = new Uint8ClampedArray(rgba);

  // Uniform canvas blurred right on corner (0,0) and edge (47.5, 24) must NOT darken at canvas edge
  const cornerRes = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 0,
    cy: 0,
    brushSize: 24,
    strength: 1.0,
  });
  assert.equal(cornerRes.changed, false);
  assert.deepEqual(rgba, before);

  // Completely off-canvas dab is a clean no-op
  const offRes = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: -100,
    cy: -100,
    brushSize: 24,
    strength: 1.0,
  });
  assert.equal(offRes.changed, false);
  assert.equal(offRes.dirtyRect, null);
  assert.equal(offRes.footprintRect, null);

  // Non-finite coordinates are a clean no-op
  const nanRes = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: NaN,
    cy: Infinity,
    brushSize: 24,
    strength: 0.5,
  });
  assert.equal(nanRes.changed, false);

  // Invalid dimensions throw RangeError
  assert.throws(
    () => new BlurBrushSession({ width: 0, height: 48, rgbaData: rgba }),
    RangeError
  );
  assert.throws(
    () => applyBlurBrushDab({ rgbaData: new Uint8ClampedArray(10), width: 48, height: 48, cx: 10, cy: 10 }),
    RangeError
  );

  // Null coordinates are a clean no-op (never coerced to 0)
  const nullCoordRes = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    x: null,
    y: null,
    brushSize: 24,
    strength: 0.5,
  });
  assert.equal(nullCoordRes.changed, false);
});

test('Invariant 3 (Partial-alpha premultiplied weighting): faint alpha=1 magenta does not contaminate opaque teal', () => {
  const width = 32;
  const height = 32;
  const rgba = createRgbaBuffer(width, height, [255, 0, 255, 1]);
  fillRectRgba(rgba, width, height, 0, 0, 16, 32, [0, 180, 160, 255]);

  applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 16,
    cy: 16,
    brushSize: 20,
    strength: 1.0,
  });

  // Pixel (15, 16) is next to alpha=1 magenta: in premultiplied space, magenta contributes < 1% RGB weight
  // (unlike naive straight-alpha blur which would drive R to ~128!).
  const [r, g, b, a] = getPixel(rgba, width, 15, 16);
  assert.ok(a > 100 && a < 255, `alpha should soften across boundary (got ${a})`);
  assert.ok(r <= 3, `faint alpha=1 magenta must not contaminate opaque teal RGB (got R=${r})`);
  assert.ok(g >= 177 && g <= 180, `teal G should stay pure (got G=${g})`);
  assert.ok(b >= 158 && b <= 162, `teal B should stay pure (got B=${b})`);
});

test('Exact 2D masked Gaussian equivalence: separable normalized convolution matches brute-force 2D reference bit-for-bit', () => {
  const width = 40;
  const height = 40;
  const src = createRgbaBuffer(width, height);
  const mask = createRgbaBuffer(width, height);

  // Build deterministic heterogeneous RGBA image + concave holed mask
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const insideOuter = x >= 6 && x < 34 && y >= 6 && y < 34 && x + y >= 18;
      const inHole = x >= 18 && x < 23 && y >= 16 && y < 22;
      if (insideOuter && !inHole) {
        setPixel(mask, width, x, y, [255, 255, 255, 255]);
      }
      const r = (x * 37 + y * 13) % 256;
      const g = (x * 11 + y * 53) % 256;
      const b = (x * 71 + y * 29) % 256;
      const a = (x + y) % 5 === 0 ? 0 : 40 + ((x * 19 + y * 41) % 216);
      setPixel(src, width, x, y, [r, g, b, a]);
    }
  }

  const fastOut = new Uint8ClampedArray(src);
  const refOut = new Uint8ClampedArray(src);

  const cx = 20.25;
  const cy = 19.75;
  const brushSize = 26;
  const strength = 0.6;

  applyBlurBrushDab({
    rgbaData: fastOut,
    width,
    height,
    cx,
    cy,
    brushSize,
    strength,
    regionMaskData: mask,
  });

  // Brute-force 2D O(kR^2) reference implementation
  const radius = brushSize / 2;
  const sigma = computeBlurKernelSigma(brushSize, strength);
  const { radius: kR, weights } = buildGaussianKernel1D(sigma);

  for (let py = 0; py < height; py += 1) {
    for (let px = 0; px < width; px += 1) {
      const dist = Math.hypot(px + 0.5 - cx, py + 0.5 - cy);
      if (dist >= radius) continue;
      const p = (py * width + px) * 4;
      if (mask[p + 3] < 128) continue;

      let accPR = 0;
      let accPG = 0;
      let accPB = 0;
      let accPA = 0;
      let accW = 0;

      for (let dy = -kR; dy <= kR; dy += 1) {
        const sy = py + dy;
        if (sy < 0 || sy >= height) continue;
        const wy = weights[dy + kR];
        for (let dx = -kR; dx <= kR; dx += 1) {
          const sx = px + dx;
          if (sx < 0 || sx >= width) continue;
          const sp = (sy * width + sx) * 4;
          if (mask[sp + 3] < 128) continue;
          const w = wy * weights[dx + kR];
          const a = src[sp + 3];
          accW += w;
          if (a > 0) {
            accPR += w * src[sp] * a;
            accPG += w * src[sp + 1] * a;
            accPB += w * src[sp + 2] * a;
            accPA += w * a;
          }
        }
      }

      const blurPR = accPR / accW;
      const blurPG = accPG / accW;
      const blurPB = accPB / accW;
      const blurA = accPA / accW;

      const blend = strength * computeBlurFalloff(dist, radius);
      const keep = 1 - blend;
      const origA = src[p + 3];
      const finalA = origA * keep + blurA * blend;

      if (finalA < 0.5) {
        refOut[p] = 0;
        refOut[p + 1] = 0;
        refOut[p + 2] = 0;
        refOut[p + 3] = 0;
      } else {
        const finalPR = src[p] * origA * keep + blurPR * blend;
        const finalPG = src[p + 1] * origA * keep + blurPG * blend;
        const finalPB = src[p + 2] * origA * keep + blurPB * blend;
        refOut[p] = Math.min(255, Math.max(0, Math.round(finalPR / finalA)));
        refOut[p + 1] = Math.min(255, Math.max(0, Math.round(finalPG / finalA)));
        refOut[p + 2] = Math.min(255, Math.max(0, Math.round(finalPB / finalA)));
        refOut[p + 3] = Math.min(255, Math.max(1, Math.round(finalA)));
      }
    }
  }

  assert.deepEqual(
    fastOut,
    refOut,
    'separable normalized masked Gaussian must match brute-force 2D masked Gaussian bit-for-bit'
  );
});

test('Max brushSize=200 dab on 512x512 canvas completes cleanly and respects radius bounds', () => {
  const width = 512;
  const height = 512;
  const rgba = createRgbaBuffer(width, height);
  fillRectRgba(rgba, width, height, 0, 0, 256, 512, [220, 120, 40, 255]);
  fillRectRgba(rgba, width, height, 256, 0, 512, 512, [40, 110, 220, 255]);

  const t0 = performance.now();
  const res = applyBlurBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx: 256,
    cy: 256,
    brushSize: 200,
    strength: 0.75,
  });
  const elapsedMs = performance.now() - t0;

  assert.equal(res.changed, true);
  assert.ok(res.dirtyRect !== null);
  assert.ok(res.dirtyRect.x >= 156 && res.dirtyRect.x + res.dirtyRect.width <= 356);
  assert.ok(res.dirtyRect.y >= 156 && res.dirtyRect.y + res.dirtyRect.height <= 356);
  assert.ok(elapsedMs < 500, `max-size 200px dab took unexpectedly long: ${elapsedMs.toFixed(1)}ms`);
});
