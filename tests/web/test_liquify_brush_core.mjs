/**
 * Automated Node.js unit & invariant verification suite for Issue #199:
 * Pure-JS Client-Side Liquify / Warp Brush Kernel (`web/src/canvas/liquifyBrush.js`).
 *
 * Verifies every Issue #199 invariant at exact pixel & Uint16 material-ID level:
 * 1. C1-smooth radial push/pull falloff f(r) = (1 - (r/R)^2)^2 (f(R) = 0, f'(R) = 0),
 *    zero circular cutout step seam, zero holes (inverse mapping), bottle neck stretch
 *    and bottle waist pinch.
 * 2. Premultiplied-alpha bilinear RGBA sampling (zero dark/white edge halos on transparent
 *    contours, canonical (0, 0, 0, 0) when alpha === 0) + exact nearest-neighbor
 *    `semanticMask` (`Uint16Array`) warp with zero intermediate/corrupted material IDs
 *    and `maskIndex = 0` wherever resulting alpha becomes `0`.
 * 3. Unified layer editing (`committedData` + `drawingData` composited together) so
 *    committed AI pixels and hand-drawn strokes warp together with zero misalignment.
 * 4. Strict active selection boundary protection (`regionMaskData`, alpha >= 128):
 *    0 bytes changed outside selection (including alpha === 127) AND 0 color/material
 *    bleed inward across rectangular, circular, and concave U-shaped lasso boundaries.
 * 5. Continuous `LiquifyBrushSession` subdivision (`step <= max(1, radius * 0.25)`),
 *    live per-pointermove updates, exact dirty bounding box, zero mutation outside
 *    brush footprint, clean `cancel()`, and atomic 1-step Undo/Redo via `HistoryManager`
 *    restoring BOTH RGBA and `semanticMask` bit-for-bit.
 *
 * Run with: node --test tests/web/test_liquify_brush_core.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MIN_LIQUIFY_SIZE,
  MAX_LIQUIFY_SIZE,
  DEFAULT_LIQUIFY_SIZE,
  MIN_LIQUIFY_STRENGTH,
  MAX_LIQUIFY_STRENGTH,
  DEFAULT_LIQUIFY_STRENGTH,
  clampLiquifySize,
  clampLiquifyStrength,
  computeLiquifyFalloff,
  unionDirtyRects,
  compositeUnifiedLayerRgba,
  extractRgbaRect,
  writeRgbaRect,
  extractSemanticRect,
  writeSemanticRect,
  samplePremulBilinearRgba,
  applyLiquifyBrushDab,
  applyLiquifyBrushSegment,
  createLiquifyHistoryCommand,
  LiquifyBrushSession,
} from '../../web/src/canvas/liquifyBrush.js';
import { HistoryManager } from '../../web/src/canvas/history.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';

// =============================================================================
// Pixel & Mask Test Helpers
// =============================================================================

function createRgba(width, height, fill = null) {
  const data = new Uint8ClampedArray(width * height * 4);
  if (fill) {
    for (let i = 0; i < data.length; i += 4) {
      data[i] = fill[0];
      data[i + 1] = fill[1];
      data[i + 2] = fill[2];
      data[i + 3] = fill[3];
    }
  }
  return data;
}

function fillRectRgba(rgba, width, height, x0, y0, w, h, color, semanticMask = null, maskId = 0) {
  const xStart = Math.max(0, x0);
  const yStart = Math.max(0, y0);
  const xEnd = Math.min(width, x0 + w);
  const yEnd = Math.min(height, y0 + h);
  for (let y = yStart; y < yEnd; y += 1) {
    for (let x = xStart; x < xEnd; x += 1) {
      const idx = y * width + x;
      const p = idx * 4;
      rgba[p] = color[0];
      rgba[p + 1] = color[1];
      rgba[p + 2] = color[2];
      rgba[p + 3] = color[3];
      if (semanticMask) {
        semanticMask[idx] = maskId;
      }
    }
  }
}

function getPixel(rgba, width, x, y) {
  const p = (y * width + x) * 4;
  return [rgba[p], rgba[p + 1], rgba[p + 2], rgba[p + 3]];
}

function countDiffPixels(aRgba, bRgba, aMask = null, bMask = null) {
  let rgbaDiffs = 0;
  let maskDiffs = 0;
  const total = aRgba.length / 4;
  for (let i = 0; i < total; i += 1) {
    const p = i * 4;
    if (
      aRgba[p] !== bRgba[p] ||
      aRgba[p + 1] !== bRgba[p + 1] ||
      aRgba[p + 2] !== bRgba[p + 2] ||
      aRgba[p + 3] !== bRgba[p + 3]
    ) {
      rgbaDiffs += 1;
    }
    if (aMask && bMask && aMask[i] !== bMask[i]) {
      maskDiffs += 1;
    }
  }
  return { rgbaDiffs, maskDiffs };
}

function distancePointToSegment(px, py, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x0, py - y0);
  const t = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / lenSq));
  return Math.hypot(px - (x0 + t * dx), py - (y0 + t * dy));
}

function createPotionBottleScene(width = 128, height = 128) {
  const committed = createRgba(width, height);
  const drawing = createRgba(width, height);
  const semantic = new Uint16Array(width * height);

  const GLASS_ID = 1;
  const RIBBON_ID = 2;
  const GLASS_RGBA = [64, 180, 235, 255];
  const RIBBON_RGBA = [225, 48, 72, 255];

  // Committed AI glass potion bottle: body x=44..83, y=64..103; neck x=56..71, y=44..63
  fillRectRgba(committed, width, height, 44, 64, 40, 40, GLASS_RGBA, semantic, GLASS_ID);
  fillRectRgba(committed, width, height, 56, 44, 16, 20, GLASS_RGBA, semantic, GLASS_ID);

  // Hand-drawn ribbon tied across lower neck / collar: x=52..75, y=58..63
  fillRectRgba(drawing, width, height, 52, 58, 24, 6, RIBBON_RGBA, semantic, RIBBON_ID);

  return {
    width,
    height,
    committed,
    drawing,
    semantic,
    GLASS_ID,
    RIBBON_ID,
    GLASS_RGBA,
    RIBBON_RGBA,
  };
}

// =============================================================================
// 1. Parameter Clamping & C1 Smooth Radial Falloff Mathematics
// =============================================================================

test('clampLiquifySize, clampLiquifyStrength, and computeLiquifyFalloff satisfy exact C1 math invariants', () => {
  assert.equal(clampLiquifySize(1), MIN_LIQUIFY_SIZE);
  assert.equal(clampLiquifySize(999), MAX_LIQUIFY_SIZE);
  assert.equal(clampLiquifySize(40), 40);
  assert.equal(clampLiquifySize(NaN), DEFAULT_LIQUIFY_SIZE);
  assert.equal(clampLiquifySize(Infinity), DEFAULT_LIQUIFY_SIZE);

  assert.equal(clampLiquifyStrength(0), MIN_LIQUIFY_STRENGTH);
  assert.equal(clampLiquifyStrength(2.5), MAX_LIQUIFY_STRENGTH);
  assert.equal(clampLiquifyStrength(0.45), 0.45);
  assert.equal(clampLiquifyStrength(NaN), DEFAULT_LIQUIFY_STRENGTH);

  const R = 20;
  // Exact boundary and peak values
  assert.equal(computeLiquifyFalloff(0, R), 1);
  assert.equal(computeLiquifyFalloff(R, R), 0);
  assert.equal(computeLiquifyFalloff(R + 0.001, R), 0);
  assert.equal(computeLiquifyFalloff(100, R), 0);
  assert.equal(computeLiquifyFalloff(-5, R), computeLiquifyFalloff(5, R));
  assert.equal(computeLiquifyFalloff(5, 0), 0);
  assert.equal(computeLiquifyFalloff(NaN, R), 0);
  assert.equal(computeLiquifyFalloff(5, NaN), 0);

  // Exact analytical values f(r) = (1 - (r/R)^2)^2 and strict monotonic decrease on [0, R]
  let prev = Infinity;
  for (const frac of [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]) {
    const val = computeLiquifyFalloff(frac * R, R);
    const expected = frac >= 1 ? 0 : (1 - frac * frac) ** 2;
    assert.ok(Math.abs(val - expected) < 1e-12, `Expected ${expected} at frac=${frac}, got ${val}`);
    assert.ok(val < prev, `Falloff must decrease strictly with radius (frac=${frac})`);
    prev = val;
  }

  // Numerical derivative checks: f'(0) = 0 and f'(R) = 0 (zero cutout step AND zero slope kink)
  const eps = 1e-4;
  const slopeAtZero = (computeLiquifyFalloff(eps, R) - computeLiquifyFalloff(0, R)) / eps;
  const slopeAtEdge = (computeLiquifyFalloff(R, R) - computeLiquifyFalloff(R - eps, R)) / eps;
  assert.ok(Math.abs(slopeAtZero) < 1e-5, `Expected f'(0) ~ 0, got ${slopeAtZero}`);
  assert.ok(Math.abs(slopeAtEdge) < 1e-6, `Expected f'(R) ~ 0, got ${slopeAtEdge}`);
});

// =============================================================================
// 2. Unified Layer Compositing (committedData + drawingData)
// =============================================================================

test('compositeUnifiedLayerRgba unifies committed + drawing layers with exact Porter-Duff source-over and canonical transparent pixels', () => {
  const w = 4;
  const h = 1;
  const committed = new Uint8ClampedArray([
    255, 128, 64, 0,    // pixel 0: dirty transparent
    10, 20, 30, 255,    // pixel 1: opaque committed only
    0, 0, 200, 255,     // pixel 2: committed under semi-transparent drawing
    100, 100, 100, 255, // pixel 3: committed under opaque drawing
  ]);
  const drawing = new Uint8ClampedArray([
    12, 34, 56, 0,      // pixel 0: dirty transparent
    0, 0, 0, 0,         // pixel 1: transparent drawing
    200, 0, 0, 128,     // pixel 2: ~50% red OVER blue
    50, 220, 80, 255,   // pixel 3: opaque drawing
  ]);

  const out = compositeUnifiedLayerRgba(committed, drawing);
  assert.equal(out.length, w * h * 4);

  // Pixel 0: canonical (0, 0, 0, 0)
  assert.deepEqual(Array.from(out.subarray(0, 4)), [0, 0, 0, 0]);
  // Pixel 1: exact committed pixel
  assert.deepEqual(Array.from(out.subarray(4, 8)), [10, 20, 30, 255]);
  // Pixel 2: semi-transparent red (128/255) OVER opaque blue -> ~100 R, 0 G, ~100 B, 255 A
  assert.ok(Math.abs(out[8] - 100) <= 1, `Expected R~100, got ${out[8]}`);
  assert.equal(out[9], 0);
  assert.ok(Math.abs(out[10] - 100) <= 1, `Expected B~100, got ${out[10]}`);
  assert.equal(out[11], 255);
  // Pixel 3: opaque drawing wins
  assert.deepEqual(Array.from(out.subarray(12, 16)), [50, 220, 80, 255]);

  // Works with drawing-only or committed-only
  const drawOnly = compositeUnifiedLayerRgba(null, drawing);
  assert.deepEqual(Array.from(drawOnly.subarray(0, 4)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(drawOnly.subarray(12, 16)), [50, 220, 80, 255]);

  const commOnly = compositeUnifiedLayerRgba(committed, null);
  assert.deepEqual(Array.from(commOnly.subarray(0, 4)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(commOnly.subarray(4, 8)), [10, 20, 30, 255]);

  // Validates errors cleanly
  assert.throws(() => compositeUnifiedLayerRgba(null, null), RangeError);
  assert.throws(() => compositeUnifiedLayerRgba(new Uint8ClampedArray(8), new Uint8ClampedArray(12)), RangeError);
});

// =============================================================================
// 3. Smooth Radial Push/Pull Falloff: Bottle Neck Stretch, Waist Pinch, Zero Seam/Hole
// =============================================================================

test('Potion bottle neck stretch & waist pinch: smooth taffy push/pull with zero holes and zero mutation outside footprint', () => {
  const scene = createPotionBottleScene(128, 128);
  const { width, height, committed, drawing, semantic, GLASS_ID, RIBBON_ID } = scene;
  const unifiedBefore = compositeUnifiedLayerRgba(committed, drawing);

  // --- Stroke 1: Drag UP from bottle mouth (64, 46) -> (64, 28) to lengthen neck ---
  const neckSession = new LiquifyBrushSession({
    width,
    height,
    committedData: committed,
    drawingData: drawing,
    semanticMaskData: semantic,
    brushSize: 32, // R = 16
    strength: 0.9,
  });
  neckSession.begin(64, 46);
  neckSession.moveTo(64, 28);
  const neckRes = neckSession.finish();

  assert.equal(neckRes.changed, true);
  assert.ok(neckRes.dirtyRect !== null);

  // Measure highest opaque pixel along neck centerline x = 64
  let origTopY = height;
  for (let y = 0; y < height; y += 1) {
    if (getPixel(unifiedBefore, width, 64, y)[3] > 0) {
      origTopY = y;
      break;
    }
  }
  let newTopY = height;
  for (let y = 0; y < height; y += 1) {
    if (getPixel(neckRes.workingRgba, width, 64, y)[3] >= 128) {
      newTopY = y;
      break;
    }
  }
  assert.equal(origTopY, 44);
  assert.ok(
    newTopY <= origTopY - 10,
    `Expected bottle neck to stretch upward by >=10px (origTopY=${origTopY}, newTopY=${newTopY})`
  );

  // Zero internal holes along the entire stretched neck + body centerline!
  for (let y = newTopY + 1; y <= 103; y += 1) {
    const [, , , a] = getPixel(neckRes.workingRgba, width, 64, y);
    assert.equal(a, 255, `Found hole/gap along bottle centerline at y=${y} (alpha=${a})`);
  }

  // Smooth radial peak: center x=64 stretches further upward than off-center flank x=57
  let flankTopY = height;
  for (let y = 0; y < height; y += 1) {
    if (getPixel(neckRes.workingRgba, width, 57, y)[3] >= 128) {
      flankTopY = y;
      break;
    }
  }
  assert.ok(
    newTopY < flankTopY,
    `Expected smooth radial peak at center (centerTopY=${newTopY} < flankTopY=${flankTopY})`
  );

  // Synchronized semanticMask stretched upward in exact lockstep with glass RGBA
  assert.equal(neckRes.workingSemanticMask[newTopY * width + 64], GLASS_ID);

  // Bottom of bottle (outside stroke footprint y >= 65) is 100% untouched
  for (let y = 65; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x;
      const p = idx * 4;
      assert.equal(neckRes.workingRgba[p], unifiedBefore[p]);
      assert.equal(neckRes.workingRgba[p + 1], unifiedBefore[p + 1]);
      assert.equal(neckRes.workingRgba[p + 2], unifiedBefore[p + 2]);
      assert.equal(neckRes.workingRgba[p + 3], unifiedBefore[p + 3]);
      assert.equal(neckRes.workingSemanticMask[idx], semantic[idx]);
    }
  }

  // --- Stroke 2 & 3: Push left & right walls inward at y=84 to pinch a waist ---
  const waistRgba = new Uint8ClampedArray(neckRes.workingRgba);
  const waistMask = new Uint16Array(neckRes.workingSemanticMask);

  // Push left wall inward (rightward)
  applyLiquifyBrushSegment({
    rgbaData: waistRgba,
    semanticMaskData: waistMask,
    width,
    height,
    x0: 42,
    y0: 84,
    x1: 52,
    y1: 84,
    brushSize: 28, // R = 14
    strength: 0.9,
  });
  // Push right wall inward (leftward)
  applyLiquifyBrushSegment({
    rgbaData: waistRgba,
    semanticMaskData: waistMask,
    width,
    height,
    x0: 85,
    y0: 84,
    x1: 75,
    y1: 84,
    brushSize: 28, // R = 14
    strength: 0.9,
  });

  const measureRowWidth = (rgbaBuf, rowY) => {
    let minX = width;
    let maxX = -1;
    for (let x = 0; x < width; x += 1) {
      if (getPixel(rgbaBuf, width, x, rowY)[3] >= 128) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
      }
    }
    return maxX >= minX ? maxX - minX + 1 : 0;
  };

  const waistWidth = measureRowWidth(waistRgba, 84);
  const bottomWidth = measureRowWidth(waistRgba, 102);
  assert.equal(bottomWidth, 40, 'Bottom of bottle outside waist strokes must stay full 40px wide');
  assert.ok(
    waistWidth <= 30,
    `Expected bottle waist to pinch inward from 40px to <=30px (got ${waistWidth}px)`
  );

  // Zero internal holes across the pinched waist
  let minWx = width;
  let maxWx = -1;
  for (let x = 0; x < width; x += 1) {
    if (getPixel(waistRgba, width, x, 84)[3] >= 128) {
      if (x < minWx) minWx = x;
      if (x > maxWx) maxWx = x;
    }
  }
  for (let x = minWx + 1; x <= maxWx - 1; x += 1) {
    assert.equal(getPixel(waistRgba, width, x, 84)[3], 255, `Hole inside pinched waist at x=${x}`);
    assert.equal(waistMask[84 * width + x], GLASS_ID);
  }

  // Every pixel pushed to transparent at the waist has maskIndex === 0 and canonical (0,0,0,0)
  for (let i = 0; i < width * height; i += 1) {
    const p = i * 4;
    if (waistRgba[p + 3] === 0) {
      assert.equal(waistRgba[p], 0);
      assert.equal(waistRgba[p + 1], 0);
      assert.equal(waistRgba[p + 2], 0);
      assert.equal(waistMask[i], 0, `Ghost semantic mask ${waistMask[i]} found on transparent pixel ${i}`);
    } else {
      assert.ok(
        waistMask[i] === GLASS_ID || waistMask[i] === RIBBON_ID || waistMask[i] === 0,
        `Unexpected material ID ${waistMask[i]}`
      );
    }
  }
});

test('Zero circular cutout seam and zero holes across brush boundary r = R on smooth gradient', () => {
  const width = 96;
  const height = 96;
  const rgba = createRgba(width, height);
  // Smooth continuous linear gradient: R = 2*x, G = 2*y, B = 128, A = 255
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = (y * width + x) * 4;
      rgba[p] = x * 2;
      rgba[p + 1] = y * 2;
      rgba[p + 2] = 128;
      rgba[p + 3] = 255;
    }
  }
  const before = new Uint8ClampedArray(rgba);

  const cx = 48;
  const cy = 48;
  const R = 24;
  // Single smooth dab at center with displacement 5px (within diffeomorphic limit 0.25*R = 6)
  const res = applyLiquifyBrushDab({
    rgbaData: rgba,
    width,
    height,
    cx,
    cy,
    dx: 5,
    dy: 0,
    radius: R,
    strength: 1.0,
  });
  assert.equal(res.changed, true);

  // 1. Zero holes anywhere: every single pixel retains alpha === 255
  for (let i = 0; i < width * height; i += 1) {
    assert.equal(rgba[i * 4 + 3], 255, `Unexpected alpha drop at pixel ${i}`);
  }

  // 2. Zero mutation strictly outside brush circle (r >= R)
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const r = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (r >= R) {
        assert.deepEqual(
          getPixel(rgba, width, x, y),
          getPixel(before, width, x, y),
          `Pixel (${x},${y}) at r=${r} >= R=${R} must remain 100% unchanged`
        );
      }
    }
  }

  // 3. Zero circular cutout step at boundary ring r in [R - 2, R + 2]:
  //    A sharp cutout would jump by 2*5 = 10+ in R across 1 pixel; C1 falloff stays <= 3!
  let maxBoundaryStep = 0;
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const r = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (r >= R - 2 && r <= R + 2) {
        const curR = rgba[(y * width + x) * 4];
        const leftR = rgba[(y * width + (x - 1)) * 4];
        const upR = rgba[((y - 1) * width + x) * 4];
        maxBoundaryStep = Math.max(maxBoundaryStep, Math.abs(curR - leftR), Math.abs(curR - upR));
      }
    }
  }
  assert.ok(
    maxBoundaryStep <= 3,
    `Expected smooth C1 transition across r=R (maxStep <= 3, got ${maxBoundaryStep})`
  );

  // 4. Center pixel genuinely displaced by ~5px (R decreased by ~10)
  const centerRBefore = before[(48 * width + 48) * 4];
  const centerRAfter = rgba[(48 * width + 48) * 4];
  assert.ok(
    Math.abs((centerRBefore - centerRAfter) - 10) <= 1,
    `Expected center R delta ~10, got ${centerRBefore - centerRAfter}`
  );
});

// =============================================================================
// 4. Premultiplied Bilinear RGBA Sampling: Zero Dark/White Edge Halo
// =============================================================================

test('Premultiplied bilinear RGBA sampling produces zero black/white edge halos and canonical transparent (0,0,0,0)', () => {
  // Direct unit check of samplePremulBilinearRgba against both black-transparent and white-transparent
  {
    const buf = new Uint8ClampedArray([
      255, 40, 20, 255,   0, 0, 0, 0,
      255, 40, 20, 255,   255, 255, 255, 0,
    ]);
    const out = samplePremulBilinearRgba(buf, 2, 2, 0.5, 0.5);
    assert.deepEqual(Array.from(out), [255, 40, 20, 128]);

    // Pure transparent sample -> canonical (0, 0, 0, 0)
    const dirtyTransparent = new Uint8ClampedArray([
      255, 255, 255, 0,   200, 100, 50, 0,
      10, 20, 30, 0,      255, 0, 255, 0,
    ]);
    const outZero = samplePremulBilinearRgba(dirtyTransparent, 2, 2, 0.5, 0.5);
    assert.deepEqual(Array.from(outZero), [0, 0, 0, 0]);
  }

  // Case A: Bright red shape on (0, 0, 0, 0) transparent background -> ZERO dark/black halo!
  {
    const w = 64;
    const h = 64;
    const rgba = createRgba(w, h, [0, 0, 0, 0]);
    fillRectRgba(rgba, w, h, 20, 20, 24, 24, [255, 40, 20, 255]);

    applyLiquifyBrushSegment({
      rgbaData: rgba,
      width: w,
      height: h,
      x0: 42,
      y0: 32,
      x1: 50.3,
      y1: 35.7,
      brushSize: 28,
      strength: 0.85,
    });

    let semiTransparentCount = 0;
    for (let i = 0; i < w * h; i += 1) {
      const p = i * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const a = rgba[p + 3];
      if (a === 0) {
        assert.deepEqual([r, g, b, a], [0, 0, 0, 0], 'Transparent pixel must be canonical (0,0,0,0)');
      } else {
        if (a < 255) semiTransparentCount += 1;
        assert.ok(
          Math.abs(r - 255) <= 1 && Math.abs(g - 40) <= 1 && Math.abs(b - 20) <= 1,
          `Dark halo detected on contour pixel (r=${r}, g=${g}, b=${b}, a=${a})`
        );
      }
    }
    assert.ok(semiTransparentCount > 0, 'Expected anti-aliased contour pixels to be tested');
  }

  // Case B: Dark navy shape on dirty (255, 255, 255, 0) transparent background -> ZERO white halo!
  {
    const w = 64;
    const h = 64;
    const rgba = createRgba(w, h, [255, 255, 255, 0]);
    fillRectRgba(rgba, w, h, 20, 20, 24, 24, [20, 30, 60, 255]);

    applyLiquifyBrushSegment({
      rgbaData: rgba,
      width: w,
      height: h,
      x0: 42,
      y0: 32,
      x1: 49.4,
      y1: 28.6,
      brushSize: 28,
      strength: 0.85,
    });

    let semiTransparentCount = 0;
    for (let i = 0; i < w * h; i += 1) {
      const p = i * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const a = rgba[p + 3];
      if (a > 0) {
        if (a < 255) semiTransparentCount += 1;
        assert.ok(
          Math.abs(r - 20) <= 1 && Math.abs(g - 30) <= 1 && Math.abs(b - 60) <= 1,
          `White halo detected on contour pixel (r=${r}, g=${g}, b=${b}, a=${a})`
        );
      }
    }
    assert.ok(semiTransparentCount > 0, 'Expected anti-aliased contour pixels to be tested');
  }
});

// =============================================================================
// 5. Exact Nearest-Neighbor Semantic Mask Warp (Zero Corrupted/Averaged IDs)
// =============================================================================

test('Nearest-neighbor semanticMask warps in strict lockstep with Wood/Metal/Gem shapes without bogus intermediate IDs', () => {
  const w = 96;
  const h = 96;
  const rgba = createRgba(w, h);
  const maskBuf = new SemanticMaskBuffer(w, h);

  // Deliberately non-consecutive material IDs so ANY averaging produces an invalid ID!
  const WOOD_ID = 3;
  const METAL_ID = 17;
  const GEM_ID = 42;
  const VALID_IDS = new Set([0, WOOD_ID, METAL_ID, GEM_ID]);

  fillRectRgba(rgba, w, h, 16, 24, 24, 48, [139, 90, 43, 255], maskBuf.data, WOOD_ID);
  fillRectRgba(rgba, w, h, 40, 24, 24, 48, [176, 184, 193, 255], maskBuf.data, METAL_ID);
  fillRectRgba(rgba, w, h, 64, 24, 16, 48, [34, 204, 170, 255], maskBuf.data, GEM_ID);

  // Stroke 1: Push Wood rightward into Metal across the x=40 boundary
  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMask: maskBuf,
    brushSize: 32,
    strength: 0.9,
    mutateInPlace: true,
  });
  session.begin(36, 48);
  session.moveTo(50, 48);
  const result1 = session.finish();
  assert.equal(result1.changed, true);

  // Stroke 2: Pull Metal/Gem contour upward above y=24
  const session2 = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMask: maskBuf,
    brushSize: 32,
    strength: 0.9,
    mutateInPlace: true,
  });
  session2.begin(60, 26);
  session2.moveTo(60, 14);
  const result = session2.finish();
  assert.equal(result.changed, true);

  const colorDistSq = (px, ref) =>
    (px[0] - ref[0]) ** 2 + (px[1] - ref[1]) ** 2 + (px[2] - ref[2]) ** 2;
  const MAT_COLORS = [
    [WOOD_ID, [139, 90, 43]],
    [METAL_ID, [176, 184, 193]],
    [GEM_ID, [34, 204, 170]],
  ];

  // 1. Every single semanticMask entry is either 0 or an exact original ID (ZERO averaging!)
  //    and every opaque pixel's mask matches its closest visual material color (ZERO drift!).
  for (let i = 0; i < w * h; i += 1) {
    const id = maskBuf.data[i];
    const p = i * 4;
    const alpha = rgba[p + 3];
    assert.ok(VALID_IDS.has(id), `Corrupted/averaged material ID ${id} found at pixel ${i}`);
    if (alpha === 0) {
      assert.equal(id, 0, `Non-zero mask ${id} left on transparent pixel ${i}`);
    } else if (alpha === 255) {
      const px = [rgba[p], rgba[p + 1], rgba[p + 2]];
      let bestId = 0;
      let bestDist = Infinity;
      for (const [mId, ref] of MAT_COLORS) {
        const d = colorDistSq(px, ref);
        if (d < bestDist) {
          bestDist = d;
          bestId = mId;
        }
      }
      assert.equal(
        id,
        bestId,
        `Opaque pixel ${i} RGB=${JSON.stringify(px)} expected nearest material ${bestId}, got ${id}`
      );
    }
  }

  // 2. Wood visually pushed across x=40 -> x=46 carries WOOD_ID (3), NOT METAL_ID (17)
  const woodPushedPx = getPixel(rgba, w, 46, 48);
  assert.ok(
    woodPushedPx[0] < 155 && woodPushedPx[1] < 110 && woodPushedPx[2] < 70 && woodPushedPx[3] === 255,
    `Expected Wood color pushed to (46, 48), got ${JSON.stringify(woodPushedPx)}`
  );
  assert.equal(maskBuf.get(46, 48), WOOD_ID, 'Semantic mask at (46, 48) must move with Wood shape');

  // 3. Pulled upper contour (above original y=24) carries exact Metal/Gem ID matching its warped RGBA
  let foundStretchedTop = false;
  for (let y = 14; y < 23; y += 1) {
    for (let x = 50; x < 72; x += 1) {
      const a = getPixel(rgba, w, x, y)[3];
      if (a >= 200) {
        foundStretchedTop = true;
        const m = maskBuf.get(x, y);
        assert.ok(
          m === METAL_ID || m === GEM_ID,
          `Expected Metal/Gem mask on pulled upper contour (${x},${y}), got ${m}`
        );
      }
    }
  }
  assert.equal(foundStretchedTop, true, 'Expected upper Metal/Gem contour to pull above y=24');

  // 4. SemanticMaskBuffer binary mask exports remain mutually disjoint and match RGBA
  const present = maskBuf.getPresentMaskIndices();
  assert.deepEqual([...present].sort((a, b) => a - b), [WOOD_ID, METAL_ID, GEM_ID]);
});

test('Low-strength multi-step Liquify has zero semanticMask rounding freeze or drift relative to RGBA', () => {
  const w = 96;
  const h = 64;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  const MAT_A = 5;
  const MAT_B = 19;
  fillRectRgba(rgba, w, h, 8, 12, 32, 40, [220, 40, 40, 255], mask, MAT_A);
  fillRectRgba(rgba, w, h, 40, 12, 32, 40, [40, 80, 220, 255], mask, MAT_B);

  // Gentle low-strength stroke (strength = 0.25, stepRatio = 0.08 -> effStepDx = 0.40px < 0.5px!)
  // Naive per-step nearest-neighbor would freeze the mask at 0px movement (x=39);
  // our continuous displacement field advances BOTH RGBA and semanticMask cleanly with 0px drift!
  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMaskData: mask,
    brushSize: 40, // R = 20 -> maxStep = 1.6px -> effStepDx = 0.40px < 0.5px
    strength: 0.25,
    stepRatio: 0.08,
    mutateInPlace: true,
  });
  session.begin(38, 32);
  session.moveTo(78, 32);
  const res = session.finish();
  assert.equal(res.changed, true);

  // Measure seam x-position along centerline y=32 in RGBA vs semanticMask (original seam: x=39)
  let rgbaSeamX = -1;
  let maskSeamX = -1;
  for (let x = 8; x < 72; x += 1) {
    const [r, , b] = getPixel(rgba, w, x, 32);
    if (r > b) rgbaSeamX = x;
    if (mask[32 * w + x] === MAT_A) maskSeamX = x;
  }
  assert.ok(rgbaSeamX >= 42, `Expected low-strength warp to advance RGBA seam from 39 to >=42 (got ${rgbaSeamX})`);
  assert.equal(
    maskSeamX,
    rgbaSeamX,
    `semanticMask seam (${maskSeamX}) must track RGBA seam (${rgbaSeamX}) with 0px drift even at sub-0.5px steps`
  );
});

test('Unified committed AI bottle + hand-drawn ribbon warp together with zero separation or drift', () => {
  const scene = createPotionBottleScene(128, 128);
  const { width, height, committed, drawing, semantic, GLASS_ID, RIBBON_ID } = scene;

  // Drag diagonally right & up directly across the ribbon-on-bottle collar (x=64, y=60 -> 78, 52)
  const session = new LiquifyBrushSession({
    width,
    height,
    committedData: committed,
    drawingData: drawing,
    semanticMaskData: semantic,
    brushSize: 36,
    strength: 0.9,
  });
  session.begin(64, 60);
  session.moveTo(78, 52);
  const res = session.finish();
  assert.equal(res.changed, true);

  // Ribbon originally ended at x=75, y=58..63. After dragging to (78, 52), ribbon must extend right & up!
  const { GLASS_RGBA, RIBBON_RGBA } = scene;
  const distSq = (p, ref) => (p[0] - ref[0]) ** 2 + (p[1] - ref[1]) ** 2 + (p[2] - ref[2]) ** 2;
  let maxRibbonX = -1;
  let minRibbonY = height;
  let maskSumX = 0;
  let maskSumY = 0;
  let maskCount = 0;
  let rgbaSumX = 0;
  let rgbaSumY = 0;
  let rgbaCount = 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const px = getPixel(res.workingRgba, width, x, y);
      const isRibbonRgba = px[3] >= 128 && distSq(px, RIBBON_RGBA) < distSq(px, GLASS_RGBA);
      if (isRibbonRgba) {
        rgbaSumX += x;
        rgbaSumY += y;
        rgbaCount += 1;
      }
      if (res.workingSemanticMask[y * width + x] === RIBBON_ID) {
        if (x > maxRibbonX) maxRibbonX = x;
        if (y < minRibbonY) minRibbonY = y;
        maskSumX += x;
        maskSumY += y;
        maskCount += 1;
        assert.ok(px[3] > 0, `Ribbon mask pixel (${x},${y}) must have alpha > 0`);
      }
    }
  }
  assert.ok(maxRibbonX >= 79, `Expected ribbon to stretch right past x=75 (got maxRibbonX=${maxRibbonX})`);
  assert.ok(minRibbonY <= 55, `Expected ribbon to lift up above y=58 (got minRibbonY=${minRibbonY})`);
  assert.ok(maskCount > 0 && rgbaCount > 0);
  const centroidDrift = Math.hypot(
    maskSumX / maskCount - rgbaSumX / rgbaCount,
    maskSumY / maskCount - rgbaSumY / rgbaCount
  );
  assert.ok(
    centroidDrift < 0.25,
    `Expected <0.25px centroid drift between ribbon RGBA and semanticMask (got ${centroidDrift.toFixed(4)}px)`
  );

  // Glass bottle neck immediately above the ribbon must also bend rightward in lockstep (x > 71)
  let maxNeckGlassX = -1;
  for (let y = 48; y <= 57; y += 1) {
    for (let x = 0; x < width; x += 1) {
      if (res.workingSemanticMask[y * width + x] === GLASS_ID && x > maxNeckGlassX) {
        maxNeckGlassX = x;
      }
    }
  }
  assert.ok(
    maxNeckGlassX >= 75,
    `Expected committed glass neck to bend right together with hand-drawn ribbon (got ${maxNeckGlassX})`
  );
});

test('Semi-transparent painted shapes retain their material ID while clearing to 0 when alpha reaches 0', () => {
  const w = 48;
  const h = 48;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  const MAT_TINTED = 7;

  fillRectRgba(rgba, w, h, 14, 14, 20, 20, [120, 210, 240, 80], mask, MAT_TINTED);

  applyLiquifyBrushSegment({
    rgbaData: rgba,
    semanticMaskData: mask,
    width: w,
    height: h,
    x0: 24,
    y0: 24,
    x1: 30,
    y1: 24,
    brushSize: 20,
    strength: 0.9,
  });

  // Interior shifted semi-transparent pixel preserves MAT_TINTED
  assert.ok(getPixel(rgba, w, 28, 24)[3] > 0);
  assert.equal(mask[24 * w + 28], MAT_TINTED);

  // Every pixel with alpha === 0 has mask === 0
  for (let i = 0; i < w * h; i += 1) {
    if (rgba[i * 4 + 3] === 0) {
      assert.equal(mask[i], 0);
    } else {
      assert.ok(mask[i] === 0 || mask[i] === MAT_TINTED);
    }
  }
});

// =============================================================================
// 6. Strict Active Selection Boundary Protection (0px Outside + 0 Bleed Inward)
// =============================================================================

test('Strict active selection protection: 0 bytes changed outside (incl. alpha=127) and 0 color/material bleed inward', () => {
  const w = 80;
  const h = 80;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  const regionMask = createRgba(w, h);

  const OUTSIDE_ID = 11;
  const INSIDE_ID = 22;

  // Outside (x < 40): screaming bright RED (255, 0, 0, 255), mask = 11
  fillRectRgba(rgba, w, h, 0, 0, 40, h, [255, 0, 0, 255], mask, OUTSIDE_ID);
  // Inside (x >= 40): blue gradient (0, 0..200, 255, 255), mask = 22 (zero red channel!)
  for (let y = 0; y < h; y += 1) {
    for (let x = 40; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      rgba[p] = 0;
      rgba[p + 1] = Math.min(200, (x - 40) * 5);
      rgba[p + 2] = 255;
      rgba[p + 3] = 255;
      mask[idx] = INSIDE_ID;
    }
  }

  // Rectangular selection: x in [40..69], y in [15..64]
  // Put threshold edge values: x = 39 has alpha = 127 (MUST BE OUTSIDE!), x = 40 has alpha = 128 (INSIDE!)
  for (let y = 15; y < 65; y += 1) {
    regionMask[(y * w + 39) * 4 + 3] = 127;
    regionMask[(y * w + 40) * 4 + 3] = 128;
    for (let x = 41; x < 70; x += 1) {
      const p = (y * w + x) * 4;
      regionMask[p] = 255;
      regionMask[p + 1] = 255;
      regionMask[p + 2] = 255;
      regionMask[p + 3] = 255;
    }
  }

  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMaskData: mask,
    regionMaskData: regionMask,
    brushSize: 32,
    strength: 0.95,
    mutateInPlace: true,
  });

  // 1. Pull rightward right along the boundary (tries to drag outside red into selection!)
  session.begin(40, 40);
  session.moveTo(56, 40);
  // 2. Push leftward across boundary into unselected red region
  session.moveTo(28, 40);
  // 3. Drag vertically across top boundary y=15
  session.moveTo(48, 18);
  session.moveTo(48, 6);
  const res = session.finish();

  assert.equal(res.changed, true);
  assert.ok(res.dirtyRect !== null);
  assert.ok(res.dirtyRect.x >= 40, `dirtyRect leaked left of selection: x=${res.dirtyRect.x}`);
  assert.ok(res.dirtyRect.y >= 15, `dirtyRect leaked above selection: y=${res.dirtyRect.y}`);
  assert.ok(res.dirtyRect.x + res.dirtyRect.width <= 70, 'dirtyRect leaked right of selection');
  assert.ok(res.dirtyRect.y + res.dirtyRect.height <= 65, 'dirtyRect leaked below selection');

  let insideModified = 0;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      const selected = regionMask[p + 3] >= 128;

      if (!selected) {
        // 0 bytes changed outside selection (including alpha === 127 column!)
        assert.equal(rgba[p], beforeRgba[p], `Outside pixel (${x},${y}) R changed`);
        assert.equal(rgba[p + 1], beforeRgba[p + 1], `Outside pixel (${x},${y}) G changed`);
        assert.equal(rgba[p + 2], beforeRgba[p + 2], `Outside pixel (${x},${y}) B changed`);
        assert.equal(rgba[p + 3], beforeRgba[p + 3], `Outside pixel (${x},${y}) A changed`);
        assert.equal(mask[idx], beforeMask[idx], `Outside pixel (${x},${y}) mask changed`);
      } else {
        // Inside selection: ZERO red bleed and ZERO OUTSIDE_ID material bleed!
        assert.equal(rgba[p], 0, `Outside red bled into selected pixel (${x},${y}): R=${rgba[p]}`);
        assert.equal(mask[idx], INSIDE_ID, `Outside material ID bled into selected pixel (${x},${y}): mask=${mask[idx]}`);
        if (rgba[p + 1] !== beforeRgba[p + 1]) {
          insideModified += 1;
        }
      }
    }
  }
  assert.ok(insideModified > 20, `Expected substantial warp inside selection (got ${insideModified} changed pixels)`);
});

test('Concave U-shaped lasso selection blocks cross-moat bleed and teleportation', () => {
  const w = 64;
  const h = 64;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  const regionMask = createRgba(w, h);

  const LEFT_ID = 5;
  const MOAT_ID = 99;
  const RIGHT_ID = 8;

  // Left prong (x=10..27, y=12..51): blue, selected
  fillRectRgba(rgba, w, h, 10, 12, 18, 40, [0, 0, 240, 255], mask, LEFT_ID);
  fillRectRgba(regionMask, w, h, 10, 12, 18, 40, [255, 255, 255, 255]);

  // Narrow 2px unselected moat (x=28..29, y=12..51): bright GREEN (0, 255, 0, 255), mask=99
  fillRectRgba(rgba, w, h, 28, 12, 2, 40, [0, 255, 0, 255], mask, MOAT_ID);

  // Right prong (x=30..47, y=12..51): purple-red (240, 0, 120, 255), selected
  fillRectRgba(rgba, w, h, 30, 12, 18, 40, [240, 0, 120, 255], mask, RIGHT_ID);
  fillRectRgba(regionMask, w, h, 30, 12, 18, 40, [255, 255, 255, 255]);

  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  // Drag a large brush straight across the 2px unselected moat from left prong into right prong!
  applyLiquifyBrushSegment({
    rgbaData: rgba,
    semanticMaskData: mask,
    regionMaskData: regionMask,
    width: w,
    height: h,
    x0: 20,
    y0: 32,
    x1: 42,
    y1: 32,
    brushSize: 32,
    strength: 1.0,
  });

  // 1. Moat is 100% untouched
  for (let y = 12; y < 52; y += 1) {
    for (let x = 28; x < 30; x += 1) {
      assert.deepEqual(getPixel(rgba, w, x, y), getPixel(beforeRgba, w, x, y));
      assert.equal(mask[y * w + x], beforeMask[y * w + x]);
    }
  }

  // 2. Right prong has ZERO green moat bleed AND ZERO left-prong blue teleportation!
  for (let y = 12; y < 52; y += 1) {
    for (let x = 30; x < 48; x += 1) {
      const [r, g, b, a] = getPixel(rgba, w, x, y);
      assert.equal(g, 0, `Green moat bled into right prong at (${x},${y})`);
      assert.equal(r, 240, `Left prong teleported across moat into (${x},${y}): R=${r}`);
      assert.equal(b, 120, `Left prong teleported across moat into (${x},${y}): B=${b}`);
      assert.equal(a, 255);
      assert.equal(mask[y * w + x], RIGHT_ID, `Foreign mask ${mask[y * w + x]} crossed moat into (${x},${y})`);
    }
  }
});

test('Dragging completely outside active selection is a pure no-op with 0 bytes changed', () => {
  const w = 64;
  const h = 64;
  const rgba = createRgba(w, h, [80, 120, 200, 255]);
  const mask = new Uint16Array(w * h).fill(4);
  const regionMask = createRgba(w, h);
  fillRectRgba(regionMask, w, h, 44, 44, 16, 16, [255, 255, 255, 255]);

  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  const res = applyLiquifyBrushSegment({
    rgbaData: rgba,
    semanticMaskData: mask,
    regionMaskData: regionMask,
    width: w,
    height: h,
    x0: 8,
    y0: 8,
    x1: 20,
    y1: 20,
    brushSize: 16,
    strength: 0.9,
  });

  assert.equal(res.changed, false);
  assert.equal(res.dirtyRect, null);
  assert.equal(res.pixelsModified, 0);
  assert.deepEqual(countDiffPixels(rgba, beforeRgba, mask, beforeMask), { rgbaDiffs: 0, maskDiffs: 0 });
});

// =============================================================================
// 7. Continuous Stroke Session, Subdivision, Live Updates, Cancel, & 1-Step Undo/Redo
// =============================================================================

test('LiquifyBrushSession subdivides long fast drags (step <= max(1, radius * 0.25)) with live feedback and strict footprint bounds', () => {
  const w = 128;
  const h = 96;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  fillRectRgba(rgba, w, h, 10, 24, 30, 48, [230, 150, 40, 255], mask, 6);

  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  const R = 16; // brushSize = 32 -> maxStep = max(1, 16 * 0.25) = 4
  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMaskData: mask,
    brushSize: R * 2,
    strength: 0.9,
  });

  session.begin(26, 48);
  // Single fast jump of 64px in one moveTo call!
  const step1 = session.moveTo(90, 48);
  assert.equal(step1.steps, Math.ceil(64 / 4), 'Must subdivide 64px drag into ceil(64 / 4) = 16 steps');
  assert.equal(step1.changed, true);
  assert.ok(step1.stepDirtyRect !== null);
  assert.ok(step1.dirtyRect !== null);

  // Live feedback check: workingRgba & workingSemanticMask ALREADY updated before finish()!
  assert.ok(getPixel(session.workingRgba, w, 72, 48)[3] === 255, 'Working RGBA must update live during fast drag');
  assert.equal(session.workingSemanticMask[48 * w + 72], 6, 'Working semanticMask must update live during fast drag');

  // Verify continuous stretch with zero holes from original box through pulled tip
  for (let x = 26; x <= 76; x += 1) {
    assert.equal(getPixel(session.workingRgba, w, x, 48)[3], 255, `Gap/stepping hole found at x=${x}`);
    assert.equal(session.workingSemanticMask[48 * w + x], 6, `Missing mask along pulled stroke at x=${x}`);
  }

  const res = session.finish();
  assert.equal(res.changed, true);
  assert.equal(res.steps, 16);

  // Strict zero mutation outside brush footprint (distance >= R from segment) AND outside dirtyRect
  const dr = res.dirtyRect;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      const sameRgba =
        res.workingRgba[p] === beforeRgba[p] &&
        res.workingRgba[p + 1] === beforeRgba[p + 1] &&
        res.workingRgba[p + 2] === beforeRgba[p + 2] &&
        res.workingRgba[p + 3] === beforeRgba[p + 3];
      const sameMask = res.workingSemanticMask[idx] === beforeMask[idx];

      const distToSeg = distancePointToSegment(x + 0.5, y + 0.5, 26, 48, 90, 48);
      if (distToSeg >= R) {
        assert.equal(sameRgba && sameMask, true, `Pixel (${x},${y}) at dist=${distToSeg} >= R=${R} was mutated`);
      }
      const inDirty = x >= dr.x && x < dr.x + dr.width && y >= dr.y && y < dr.y + dr.height;
      if (!inDirty) {
        assert.equal(sameRgba && sameMask, true, `Pixel (${x},${y}) outside dirtyRect was mutated`);
      }
    }
  }

  // Tiny brush radius=2 -> maxStep = max(1, 2 * 0.25) = 1 -> 10px drag subdivides into 10 steps
  const tinyRes = applyLiquifyBrushSegment({
    rgbaData: createRgba(32, 32, [100, 100, 100, 255]),
    width: 32,
    height: 32,
    x0: 8,
    y0: 16,
    x1: 18,
    y1: 16,
    brushSize: 4,
    strength: 0.8,
  });
  assert.equal(tinyRes.steps, 10);
});

test('1-step Undo/Redo via HistoryManager restores BOTH full RGBA and semanticMask bit-for-bit', () => {
  const w = 96;
  const h = 96;
  const layerRgba = createRgba(w, h);
  const layerMask = new Uint16Array(w * h);

  fillRectRgba(layerRgba, w, h, 16, 20, 32, 56, [139, 90, 43, 255], layerMask, 1);
  fillRectRgba(layerRgba, w, h, 48, 20, 32, 56, [176, 184, 193, 255], layerMask, 2);

  const preStrokeRgba = new Uint8ClampedArray(layerRgba);
  const preStrokeMask = new Uint16Array(layerMask);

  // Multi-point stroke inside one LiquifyBrushSession
  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: layerRgba,
    semanticMaskData: layerMask,
    brushSize: 32,
    strength: 0.85,
    mutateInPlace: true,
  });
  session.begin(48, 48);
  session.moveTo(58, 42);
  session.moveTo(64, 30);
  const res = session.finish();

  assert.equal(res.changed, true);
  assert.ok(res.dirtyRect !== null);
  const postStrokeRgba = new Uint8ClampedArray(layerRgba);
  const postStrokeMask = new Uint16Array(layerMask);
  const diffAfterStroke = countDiffPixels(preStrokeRgba, postStrokeRgba, preStrokeMask, postStrokeMask);
  assert.ok(diffAfterStroke.rgbaDiffs > 50);
  assert.ok(diffAfterStroke.maskDiffs > 20);

  // Register ONE atomic HistoryManager command using dirty-rect patches
  const history = new HistoryManager();
  const cmd = createLiquifyHistoryCommand({
    layerId: 'layer_01',
    label: 'Liquify',
    dirtyRect: res.dirtyRect,
    beforeRgba: res.beforeRgba,
    afterRgba: res.afterRgba,
    beforeSemanticMask: res.beforeSemanticMask,
    afterSemanticMask: res.afterSemanticMask,
    applyRgbaPatch: (patch, rect) => writeRgbaRect(layerRgba, w, rect, patch),
    applySemanticPatch: (patch, rect) => writeSemanticRect(layerMask, w, rect, patch),
  });
  history.push(cmd);
  assert.equal(history.undoCount, 1);

  // Undo -> 100% bit-for-bit pre-stroke parity in BOTH RGBA and semanticMask!
  history.undo();
  assert.deepEqual(
    countDiffPixels(layerRgba, preStrokeRgba, layerMask, preStrokeMask),
    { rgbaDiffs: 0, maskDiffs: 0 },
    'Undo must restore both RGBA and semanticMask bit-for-bit'
  );

  // Redo -> 100% bit-for-bit post-stroke parity in BOTH RGBA and semanticMask!
  history.redo();
  assert.deepEqual(
    countDiffPixels(layerRgba, postStrokeRgba, layerMask, postStrokeMask),
    { rgbaDiffs: 0, maskDiffs: 0 },
    'Redo must reapply both RGBA and semanticMask bit-for-bit'
  );

  // Second Undo/Redo round-trip stays idempotent
  history.undo();
  assert.deepEqual(countDiffPixels(layerRgba, preStrokeRgba, layerMask, preStrokeMask), {
    rgbaDiffs: 0,
    maskDiffs: 0,
  });
  history.redo();
  assert.deepEqual(countDiffPixels(layerRgba, postStrokeRgba, layerMask, postStrokeMask), {
    rgbaDiffs: 0,
    maskDiffs: 0,
  });
});

test('LiquifyBrushSession.cancel() restores working buffers completely (including mutateInPlace=true)', () => {
  const w = 64;
  const h = 64;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  fillRectRgba(rgba, w, h, 16, 16, 32, 32, [200, 90, 40, 255], mask, 3);
  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMaskData: mask,
    brushSize: 28,
    strength: 0.9,
    mutateInPlace: true,
  });
  session.begin(32, 32);
  session.moveTo(46, 32);
  assert.equal(session.isDirty(), true);
  assert.ok(countDiffPixels(rgba, beforeRgba, mask, beforeMask).rgbaDiffs > 0);

  const cancelRes = session.cancel();
  assert.deepEqual(cancelRes, { cancelled: true, hadChanges: true });
  assert.equal(session.isDirty(), false);
  assert.equal(session.getDirtyRect(), null);
  assert.deepEqual(countDiffPixels(rgba, beforeRgba, mask, beforeMask), {
    rgbaDiffs: 0,
    maskDiffs: 0,
  });

  // Further moveTo calls on a cancelled session are ignored
  const afterCancel = session.moveTo(50, 50);
  assert.equal(afterCancel.changed, false);
  assert.deepEqual(countDiffPixels(rgba, beforeRgba, mask, beforeMask), {
    rgbaDiffs: 0,
    maskDiffs: 0,
  });
});

// =============================================================================
// 8. Parameter Monotonicity, Edge Cases, & Buffer Validation
// =============================================================================

test('Strength and brushSize scale displacement monotonically, and canvas edges / no-op inputs stay safe', () => {
  const w = 80;
  const h = 80;

  // Higher strength moves a vertical edge further than lower strength
  const makeVerticalEdge = () => {
    const buf = createRgba(w, h);
    fillRectRgba(buf, w, h, 10, 10, 30, 60, [255, 100, 50, 255]); // right edge at x = 39
    return buf;
  };
  const weakBuf = makeVerticalEdge();
  const strongBuf = makeVerticalEdge();

  applyLiquifyBrushSegment({
    rgbaData: weakBuf,
    width: w,
    height: h,
    x0: 38,
    y0: 40,
    x1: 54,
    y1: 40,
    brushSize: 32,
    strength: 0.25,
  });
  applyLiquifyBrushSegment({
    rgbaData: strongBuf,
    width: w,
    height: h,
    x0: 38,
    y0: 40,
    x1: 54,
    y1: 40,
    brushSize: 32,
    strength: 0.9,
  });

  const findRightmostX = (buf, rowY) => {
    let maxX = -1;
    for (let x = 0; x < w; x += 1) {
      if (getPixel(buf, w, x, rowY)[3] >= 128) maxX = x;
    }
    return maxX;
  };
  const weakRight = findRightmostX(weakBuf, 40);
  const strongRight = findRightmostX(strongBuf, 40);
  assert.ok(weakRight > 39, `Weak warp should still advance right edge (got ${weakRight})`);
  assert.ok(
    strongRight > weakRight + 4,
    `Strong warp (${strongRight}) must advance significantly further than weak warp (${weakRight})`
  );

  // Larger brushSize widens the vertical warped swath compared to smaller brushSize
  const smallBrushBuf = makeVerticalEdge();
  const largeBrushBuf = makeVerticalEdge();
  applyLiquifyBrushSegment({
    rgbaData: smallBrushBuf,
    width: w,
    height: h,
    x0: 38,
    y0: 40,
    x1: 52,
    y1: 40,
    brushSize: 16,
    strength: 0.85,
  });
  applyLiquifyBrushSegment({
    rgbaData: largeBrushBuf,
    width: w,
    height: h,
    x0: 38,
    y0: 40,
    x1: 52,
    y1: 40,
    brushSize: 56,
    strength: 0.85,
  });

  const countWarpedRows = (buf) => {
    let rows = 0;
    for (let y = 10; y < 70; y += 1) {
      if (findRightmostX(buf, y) > 39) rows += 1;
    }
    return rows;
  };
  assert.ok(
    countWarpedRows(largeBrushBuf) > countWarpedRows(smallBrushBuf) * 2,
    'Larger brushSize must deform a significantly wider swath'
  );

  // Canvas-edge and partially-outside drags never throw or produce holes on an opaque canvas
  const edgeBuf = createRgba(w, h, [120, 160, 200, 255]);
  const edgeMask = new Uint16Array(w * h).fill(9);
  for (const [x0, y0, x1, y1] of [
    [0, 0, 8, 8],
    [w - 1, h - 1, w - 9, h - 9],
    [-6, 40, 10, 40],
    [-50, -50, -40, -40],
  ]) {
    applyLiquifyBrushSegment({
      rgbaData: edgeBuf,
      semanticMaskData: edgeMask,
      width: w,
      height: h,
      x0,
      y0,
      x1,
      y1,
      brushSize: 24,
      strength: 0.9,
    });
  }
  for (let i = 0; i < w * h; i += 1) {
    assert.equal(edgeBuf[i * 4 + 3], 255, 'Edge warp must never tear holes into opaque canvas');
    assert.equal(edgeMask[i], 9);
  }

  // No-op cases: empty transparent canvas, zero movement, NaN coords
  const emptyBuf = createRgba(32, 32);
  const emptyMask = new Uint16Array(32 * 32);
  const emptyRes = applyLiquifyBrushSegment({
    rgbaData: emptyBuf,
    semanticMaskData: emptyMask,
    width: 32,
    height: 32,
    x0: 8,
    y0: 16,
    x1: 24,
    y1: 16,
    brushSize: 16,
    strength: 0.9,
  });
  assert.equal(emptyRes.changed, false);
  assert.equal(emptyRes.dirtyRect, null);

  const nanRes = applyLiquifyBrushDab({
    rgbaData: emptyBuf,
    width: 32,
    height: 32,
    cx: NaN,
    cy: 10,
    dx: 5,
    dy: 0,
  });
  assert.equal(nanRes.changed, false);
  assert.equal(nanRes.dirtyRect, null);

  // unionDirtyRects & rect helpers round-trip cleanly
  assert.deepEqual(
    unionDirtyRects({ x: 10, y: 20, width: 5, height: 5 }, { x: 12, y: 18, width: 10, height: 12 }),
    { x: 10, y: 18, width: 12, height: 12 }
  );
  assert.equal(unionDirtyRects(null, null), null);
  const patchRgba = extractRgbaRect(strongBuf, w, { x: 20, y: 20, width: 10, height: 10 });
  const patchMask = extractSemanticRect(edgeMask, w, { x: 20, y: 20, width: 10, height: 10 });
  assert.equal(patchRgba.length, 400);
  assert.equal(patchMask.length, 100);

  // Buffer validation throws RangeError on mismatched dimensions
  assert.throws(
    () =>
      applyLiquifyBrushDab({
        rgbaData: new Uint8ClampedArray(10),
        width: 8,
        height: 8,
        cx: 4,
        cy: 4,
        dx: 2,
        dy: 0,
      }),
    RangeError
  );
});

test('Circular curved selection boundary and RGBA-only (null semanticMask) session work cleanly', () => {
  const w = 80;
  const h = 80;
  const rgba = createRgba(w, h);
  const mask = new Uint16Array(w * h);
  const regionMask = createRgba(w, h);

  const OUT_MAT = 13;
  const IN_MAT = 29;
  const cx = 40;
  const cy = 40;
  const selR = 20;

  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = y * w + x;
      const p = idx * 4;
      const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
      if (d <= selR) {
        regionMask[p] = 255;
        regionMask[p + 1] = 255;
        regionMask[p + 2] = 255;
        regionMask[p + 3] = 255;
        rgba[p] = 0;
        rgba[p + 1] = clampVal(Math.round((x - 20) * 6));
        rgba[p + 2] = 240;
        rgba[p + 3] = 255;
        mask[idx] = IN_MAT;
      } else {
        rgba[p] = 255;
        rgba[p + 1] = 0;
        rgba[p + 2] = 0;
        rgba[p + 3] = 255;
        mask[idx] = OUT_MAT;
      }
    }
  }
  function clampVal(v) {
    return Math.max(0, Math.min(255, v));
  }

  const beforeRgba = new Uint8ClampedArray(rgba);
  const beforeMask = new Uint16Array(mask);

  // Diagonal strokes crossing the curved circular selection boundary in multiple directions
  const session = new LiquifyBrushSession({
    width: w,
    height: h,
    rgbaData: rgba,
    semanticMaskData: mask,
    regionMaskData: regionMask,
    brushSize: 32,
    strength: 0.9,
    mutateInPlace: true,
  });
  session.begin(26, 26);
  session.moveTo(52, 52);
  session.moveTo(22, 50);
  session.moveTo(56, 24);
  const res = session.finish();
  assert.equal(res.changed, true);

  for (let i = 0; i < w * h; i += 1) {
    const p = i * 4;
    if (regionMask[p + 3] < 128) {
      assert.equal(rgba[p], beforeRgba[p]);
      assert.equal(rgba[p + 1], beforeRgba[p + 1]);
      assert.equal(rgba[p + 2], beforeRgba[p + 2]);
      assert.equal(rgba[p + 3], beforeRgba[p + 3]);
      assert.equal(mask[i], beforeMask[i]);
    } else {
      assert.equal(rgba[p], 0, `Red outside circular selection bled into pixel ${i}`);
      assert.equal(mask[i], IN_MAT, `Outside material bled into circular selection at pixel ${i}`);
    }
  }

  // RGBA-only session (semanticMaskData = null) + HistoryManager undo/redo
  const rgbaOnly = createRgba(48, 48);
  fillRectRgba(rgbaOnly, 48, 48, 12, 12, 24, 24, [40, 200, 120, 255]);
  const rgbaOnlyBefore = new Uint8ClampedArray(rgbaOnly);

  const s2 = new LiquifyBrushSession({
    width: 48,
    height: 48,
    rgbaData: rgbaOnly,
    brushSize: 20,
    strength: 0.8,
    mutateInPlace: true,
  });
  s2.addPoint(24, 24);
  s2.addPoint(34, 24);
  const r2 = s2.finish();
  assert.equal(r2.changed, true);
  assert.equal(r2.workingSemanticMask, null);
  assert.equal(r2.beforeSemanticMask, null);
  assert.equal(r2.afterSemanticMask, null);

  const rgbaOnlyAfter = new Uint8ClampedArray(rgbaOnly);
  const hist = new HistoryManager();
  hist.push(
    createLiquifyHistoryCommand({
      dirtyRect: r2.dirtyRect,
      beforeRgba: r2.beforeRgba,
      afterRgba: r2.afterRgba,
      applyRgbaPatch: (patch, rect) => writeRgbaRect(rgbaOnly, 48, rect, patch),
    })
  );
  hist.undo();
  assert.deepEqual(countDiffPixels(rgbaOnly, rgbaOnlyBefore), { rgbaDiffs: 0, maskDiffs: 0 });
  hist.redo();
  assert.deepEqual(countDiffPixels(rgbaOnly, rgbaOnlyAfter), { rgbaDiffs: 0, maskDiffs: 0 });
});
