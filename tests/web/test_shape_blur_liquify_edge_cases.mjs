/**
 * Focused edge-case & non-square aspect-ratio stress test suite for AssetInk's
 * three core canvas tools (Issue #196 Shape Tool, Issue #197 Blur Brush, Issue #199 Liquify Brush).
 *
 * Requirements covered:
 * 1. Non-square canvases (160x90 for 16:9, 90x160 for 9:16):
 *    Shape rect/ellipse/polygon, Blur strokes, and Liquify strokes maintain accurate X/Y geometry
 *    without distortion, stride mismatch, or buffer overflow.
 * 2. Out-of-bounds drags (x = -25..width+25, y = -25..height+25):
 *    Zero exceptions, zero out-of-range indexing, clean edge clamping.
 * 3. Extreme parameter bounds:
 *    size=4 and size=256 (or tool max), strength=0.05 and strength=1.0, strokeWidth=1 and strokeWidth=64.
 * 4. Complex polygons:
 *    60-vertex star/concave polygon, self-intersecting bowtie polygon, collinear/duplicate vertices,
 *    and 0/1/2-vertex no-op handling.
 * 5. Iterative Blur:
 *    15 weak passes (strength=0.15) over the exact same spot stay monotonic & halo-free with
 *    0 semanticMask mutation.
 * 6. Iterative Liquify:
 *    10 sequential strokes back-and-forth produce 0 NaN, 0 corrupt transparent pixels
 *    (alpha === 0 && (r || g || b || mask) !== 0), and 100% valid original material IDs only.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SHAPE_TYPES,
  SHAPE_PAINT_MODES,
  SHAPE_DRAFT_STATES,
  clampShapeStrokeWidth,
  normalizeShapeOpacity,
  ShapeDraftSession,
  rasterizeShapeMask,
  applyShapeToLayerBuffers,
} from '../../web/src/canvas/shapeTool.js';

import {
  MIN_BLUR_BRUSH_SIZE,
  MAX_BLUR_BRUSH_SIZE,
  MIN_BLUR_STRENGTH,
  MAX_BLUR_STRENGTH,
  clampBlurBrushSize,
  clampBlurStrength,
  applyBlurBrushDab,
  applyBlurBrushSegment,
  BlurBrushSession,
} from '../../web/src/canvas/blurBrush.js';

import {
  MIN_LIQUIFY_SIZE,
  MAX_LIQUIFY_SIZE,
  MIN_LIQUIFY_STRENGTH,
  MAX_LIQUIFY_STRENGTH,
  clampLiquifySize,
  clampLiquifyStrength,
  applyLiquifyBrushDab,
  applyLiquifyBrushSegment,
  LiquifyBrushSession,
} from '../../web/src/canvas/liquifyBrush.js';

import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';

// =============================================================================
// Helpers
// =============================================================================

function createRgbaBuffer(width, height, fill = null) {
  const buf = new Uint8ClampedArray(width * height * 4);
  if (fill) {
    const [r, g, b, a] = fill;
    for (let i = 0; i < buf.length; i += 4) {
      buf[i] = r;
      buf[i + 1] = g;
      buf[i + 2] = b;
      buf[i + 3] = a;
    }
  }
  return buf;
}

function getPixelRgba(buf, width, x, y) {
  const p = (y * width + x) * 4;
  return [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]];
}

function fillRectRgba(buf, width, height, x0, y0, w, h, [r, g, b, a], mask = null, maskId = 0) {
  const xStart = Math.max(0, x0);
  const yStart = Math.max(0, y0);
  const xEnd = Math.min(width, x0 + w);
  const yEnd = Math.min(height, y0 + h);
  for (let y = yStart; y < yEnd; y += 1) {
    for (let x = xStart; x < xEnd; x += 1) {
      const idx = y * width + x;
      const p = idx * 4;
      buf[p] = r;
      buf[p + 1] = g;
      buf[p + 2] = b;
      buf[p + 3] = a;
      if (mask) {
        mask[idx] = maskId;
      }
    }
  }
}

// =============================================================================
// 1. Non-square aspect ratio stress tests (160x90 for 16:9, 90x160 for 9:16)
// =============================================================================

test('Non-square canvas (160x90 16:9 and 90x160 9:16): Shape rect/ellipse/polygon maintain accurate X/Y geometry', () => {
  const aspects = [
    { width: 160, height: 90, label: '16:9 landscape' },
    { width: 90, height: 160, label: '9:16 portrait' },
  ];

  for (const { width, height, label } of aspects) {
    const drawingData = createRgbaBuffer(width, height);
    const semanticMask = new Uint16Array(width * height);

    // 1.1 Rect in non-square canvas: exact coordinates (20, 15) to (60, 45)
    const rectRes = applyShapeToLayerBuffers({
      drawingData,
      semanticMask,
      width,
      height,
      shapeType: SHAPE_TYPES.RECT,
      paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
      bounds: { x: 20, y: 15, width: 40, height: 30 },
      strokeWidth: 2,
      fillColor: '#FF0000',
      strokeColor: '#00FF00',
      opacity: 1.0,
      maskIndex: 10,
    });

    assert.equal(rectRes.changed, true, `${label}: Rect should change buffer`);
    assert.ok(rectRes.dirtyRect, `${label}: dirtyRect exists`);
    assert.equal(rectRes.dirtyRect.x >= 18 && rectRes.dirtyRect.x <= 20, true);
    assert.equal(rectRes.dirtyRect.y >= 13 && rectRes.dirtyRect.y <= 15, true);

    // Check interior fill pixel
    const centerRectPixel = getPixelRgba(drawingData, width, 40, 30);
    assert.equal(centerRectPixel[0], 255, `${label}: Rect center R`);
    assert.equal(centerRectPixel[3], 255, `${label}: Rect center Alpha`);
    assert.equal(semanticMask[30 * width + 40], 10, `${label}: Rect center semanticMask ID`);

    // Outside rect should remain 0
    assert.equal(semanticMask[5 * width + 5], 0, `${label}: Outside rect semanticMask ID`);

    // 1.2 Ellipse in non-square canvas: center (width/2, height/2), rx = 25, ry = 15
    const cx = Math.floor(width / 2);
    const cy = Math.floor(height / 2);
    const rx = 25;
    const ry = 15;
    const ellipseDrawing = createRgbaBuffer(width, height);
    const ellipseMask = new Uint16Array(width * height);

    const ellipseRes = applyShapeToLayerBuffers({
      drawingData: ellipseDrawing,
      semanticMask: ellipseMask,
      width,
      height,
      shapeType: SHAPE_TYPES.ELLIPSE,
      paintMode: SHAPE_PAINT_MODES.FILL,
      bounds: { x: cx - rx, y: cy - ry, width: rx * 2, height: ry * 2 },
      fillColor: '#0000FF',
      maskIndex: 20,
    });

    assert.equal(ellipseRes.changed, true, `${label}: Ellipse painted`);
    // Exact center must be filled
    assert.equal(ellipseMask[cy * width + cx], 20, `${label}: Ellipse center mask`);
    // Points at (cx + rx - 2, cy) inside, (cx + rx + 3, cy) outside
    assert.equal(ellipseMask[cy * width + (cx + rx - 2)], 20, `${label}: Ellipse X-interior`);
    assert.equal(ellipseMask[cy * width + (cx + rx + 4)], 0, `${label}: Ellipse X-exterior`);
    // Points at (cx, cy + ry - 2) inside, (cx, cy + ry + 3) outside
    assert.equal(ellipseMask[(cy + ry - 2) * width + cx], 20, `${label}: Ellipse Y-interior`);
    assert.equal(ellipseMask[(cy + ry + 4) * width + cx], 0, `${label}: Ellipse Y-exterior`);

    // 1.3 Polygon in non-square canvas: triangle spanning across dimensions
    const polyDrawing = createRgbaBuffer(width, height);
    const polyMask = new Uint16Array(width * height);
    const vertices = [
      { x: 10, y: 10 },
      { x: width - 15, y: Math.floor(height / 2) },
      { x: 10, y: height - 15 },
    ];
    const polyRes = applyShapeToLayerBuffers({
      drawingData: polyDrawing,
      semanticMask: polyMask,
      width,
      height,
      shapeType: SHAPE_TYPES.POLYGON,
      paintMode: SHAPE_PAINT_MODES.FILL,
      vertices,
      fillColor: '#FFFF00',
      maskIndex: 30,
    });
    assert.equal(polyRes.changed, true, `${label}: Polygon painted`);
    // Check interior near centroid: x = (10 + (width-15) + 10) / 3, y = (10 + height/2 + height-15)/3
    const centroidX = Math.floor((10 + (width - 15) + 10) / 3);
    const centroidY = Math.floor((10 + Math.floor(height / 2) + (height - 15)) / 3);
    assert.equal(polyMask[centroidY * width + centroidX], 30, `${label}: Polygon centroid painted`);
    // Far corner outside
    assert.equal(polyMask[0], 0, `${label}: Poly outside remains 0`);
  }
});

test('Non-square canvas (160x90 and 90x160): Blur and Liquify maintain stride & geometry without memory overflow', () => {
  for (const [w, h] of [
    [160, 90],
    [90, 160],
  ]) {
    const rgba = createRgbaBuffer(w, h, [50, 50, 50, 255]);
    const mask = new Uint16Array(w * h);
    // Draw a distinct vertical stripe at x in [40..50]
    fillRectRgba(rgba, w, h, 40, 0, 10, h, [200, 200, 200, 255], mask, 42);

    // Apply horizontal blur stroke crossing the stripe
    const blurSession = new BlurBrushSession({
      rgbaData: rgba,
      width: w,
      height: h,
      brushSize: 16,
      strength: 0.5,
    });
    blurSession.begin(30, Math.floor(h / 2));
    blurSession.moveTo(60, Math.floor(h / 2));
    const blurCommit = blurSession.finish();
    assert.equal(blurCommit.changed, true, `${w}x${h} blur commit changed`);
    // Blur must never mutate semanticMask
    assert.equal(mask[Math.floor(h / 2) * w + 45], 42, `${w}x${h} mask untouched by blur`);
    assert.equal(mask[Math.floor(h / 2) * w + 20], 0, `${w}x${h} outside mask untouched by blur`);

    // Apply liquify stroke on non-square canvas
    const liquifySession = new LiquifyBrushSession({
      rgbaData: rgba,
      semanticMaskData: mask,
      width: w,
      height: h,
      brushSize: 24,
      strength: 0.6,
      mutateInPlace: true,
    });
    liquifySession.begin(45, Math.floor(h / 2));
    liquifySession.moveTo(45, Math.floor(h / 2) + 15);
    const liqCommit = liquifySession.finish();
    assert.equal(liqCommit.changed, true, `${w}x${h} liquify commit changed`);
    // Check that dirty rect is clamped within bounds
    assert.ok(liqCommit.dirtyRect.x >= 0 && liqCommit.dirtyRect.x + liqCommit.dirtyRect.width <= w);
    assert.ok(liqCommit.dirtyRect.y >= 0 && liqCommit.dirtyRect.y + liqCommit.dirtyRect.height <= h);
    // Buffer length intact
    assert.equal(rgba.length, w * h * 4);
    assert.equal(mask.length, w * h);
  }
});

// =============================================================================
// 2. Out-of-bounds drags (x = -25..width+25, y = -25..height+25)
// =============================================================================

test('Out-of-bounds drags: Shape Tool handles out-of-bounds start & end points cleanly', () => {
  const width = 100;
  const height = 80;

  // 2.1 Drag starting far off-canvas and ending inside canvas
  const session1 = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.FILL,
    fillColor: '#FF0000',
  });
  session1.pointerDown({ x: -25, y: -25 });
  session1.pointerMove({ x: 50, y: 40 });
  const commit1 = session1.commit();
  assert.equal(commit1.committed, true);

  const drawingData = createRgbaBuffer(width, height);
  const res1 = applyShapeToLayerBuffers({
    drawingData,
    width,
    height,
    shapeType: SHAPE_TYPES.RECT,
    bounds: commit1.geometry.bounds,
    fillColor: '#FF0000',
  });
  assert.equal(res1.changed, true);
  // Clamped dirty rect must be strictly within canvas bounds
  assert.ok(res1.dirtyRect.x >= 0);
  assert.ok(res1.dirtyRect.y >= 0);
  assert.ok(res1.dirtyRect.x + res1.dirtyRect.width <= width);
  assert.ok(res1.dirtyRect.y + res1.dirtyRect.height <= height);

  // 2.2 Drag starting inside and ending outside (width + 25, height + 25)
  const session2 = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.ELLIPSE,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 4,
  });
  session2.pointerDown({ x: 50, y: 40 });
  session2.pointerMove({ x: width + 25, y: height + 25 });
  const commit2 = session2.commit();
  assert.equal(commit2.committed, true);

  const res2 = applyShapeToLayerBuffers({
    drawingData,
    width,
    height,
    shapeType: SHAPE_TYPES.ELLIPSE,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    bounds: commit2.geometry.bounds,
    strokeWidth: 4,
    strokeColor: '#00FF00',
  });
  assert.equal(res2.changed, true);
  assert.ok(res2.dirtyRect.x + res2.dirtyRect.width <= width);
  assert.ok(res2.dirtyRect.y + res2.dirtyRect.height <= height);

  // 2.3 Entirely out-of-bounds drag: -50 to -10 (zero visible pixels painted)
  const session3 = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.RECT,
  });
  session3.pointerDown({ x: -50, y: -50 });
  session3.pointerMove({ x: -10, y: -10 });
  const commit3 = session3.commit();
  assert.equal(commit3.committed, true);

  const res3 = applyShapeToLayerBuffers({
    drawingData,
    width,
    height,
    shapeType: SHAPE_TYPES.RECT,
    bounds: commit3.geometry.bounds,
    fillColor: '#0000FF',
  });
  assert.equal(res3.changed, false, 'Completely offscreen shape paints 0 pixels');
  assert.equal(res3.dirtyRect, null);
});

test('Out-of-bounds drags: Blur & Liquify brushes handle -25..width+25 pointer moves cleanly without exceptions', () => {
  const width = 80;
  const height = 60;
  const rgba = createRgbaBuffer(width, height, [128, 128, 128, 255]);
  const mask = new Uint16Array(width * height);

  // Blur drag crossing entire canvas from (-25, -25) to (width + 25, height + 25)
  const blurSession = new BlurBrushSession({
    rgbaData: rgba,
    width,
    height,
    brushSize: 20,
    strength: 0.5,
  });
  assert.doesNotThrow(() => {
    blurSession.begin(-25, -25);
    blurSession.moveTo(0, 0);
    blurSession.moveTo(40, 30);
    blurSession.moveTo(width + 25, height + 25);
    blurSession.finish();
  });

  // Liquify drag crossing entire canvas from (width + 25, -25) to (-25, height + 25)
  const liqSession = new LiquifyBrushSession({
    rgbaData: rgba,
    semanticMaskData: mask,
    width,
    height,
    brushSize: 24,
    strength: 0.5,
    mutateInPlace: true,
  });
  assert.doesNotThrow(() => {
    liqSession.begin(width + 25, -25);
    liqSession.moveTo(width, 0);
    liqSession.moveTo(40, 30);
    liqSession.moveTo(-25, height + 25);
    liqSession.finish();
  });

  // Verify memory integrity: no NaNs, no out-of-range RGBA values
  for (let i = 0; i < rgba.length; i += 1) {
    assert.equal(Number.isFinite(rgba[i]), true, `rgba[${i}] is finite`);
    assert.ok(rgba[i] >= 0 && rgba[i] <= 255, `rgba[${i}] within 0..255`);
  }
});

// =============================================================================
// 3. Extreme parameter bounds tests
// =============================================================================

test('Extreme parameter bounds: size=4 and size=256, strength=0.05 and strength=1.0, strokeWidth=1 and strokeWidth=64', () => {
  // 3.1 Shape Tool stroke width clamping & rendering
  assert.equal(clampShapeStrokeWidth(1), 1);
  assert.equal(clampShapeStrokeWidth(64), 64);
  assert.equal(clampShapeStrokeWidth(0), 1);
  assert.equal(clampShapeStrokeWidth(999), 64);
  assert.equal(clampShapeStrokeWidth(NaN), 4);

  const w = 120;
  const h = 120;
  const drawing = createRgbaBuffer(w, h);

  // Stroke width = 1
  const stroke1Res = applyShapeToLayerBuffers({
    drawingData: drawing,
    width: w,
    height: h,
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    bounds: { x: 20, y: 20, width: 30, height: 30 },
    strokeWidth: 1,
    strokeColor: '#FFFFFF',
  });
  assert.equal(stroke1Res.changed, true);
  assert.equal(stroke1Res.strokeCount > 0, true);

  // Stroke width = 64
  const stroke64Res = applyShapeToLayerBuffers({
    drawingData: drawing,
    width: w,
    height: h,
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    bounds: { x: 40, y: 40, width: 40, height: 40 },
    strokeWidth: 64,
    strokeColor: '#FFFFFF',
  });
  assert.equal(stroke64Res.changed, true);
  assert.equal(stroke64Res.strokeCount > stroke1Res.strokeCount, true);

  // 3.2 Blur brush size & strength bounds
  assert.equal(clampBlurBrushSize(4), 4);
  assert.equal(clampBlurBrushSize(200), 200);
  assert.equal(clampBlurBrushSize(1), 4);
  assert.equal(clampBlurBrushSize(500), 200);

  assert.equal(clampBlurStrength(0.05), 0.05);
  assert.equal(clampBlurStrength(1.0), 1.0);
  assert.equal(clampBlurStrength(0.001), 0.05);
  // Note: clampBlurStrength treats values > 1 as percentage (e.g. 100 -> 1.0, 50 -> 0.5).
  // 5% -> 0.05, 100% -> 1.0
  assert.equal(clampBlurStrength('5%'), 0.05);
  assert.equal(clampBlurStrength('100%'), 1.0);
  assert.equal(clampBlurStrength(100), 1.0);
  assert.equal(clampBlurStrength(5), 0.05);

  // Apply minimum size (4) and minimum strength (0.05) across high-contrast color step edge (x < 25 white, x >= 25 black)
  const blurBufMin = createRgbaBuffer(50, 50);
  for (let y = 0; y < 50; y += 1) {
    for (let x = 0; x < 50; x += 1) {
      const p = (y * 50 + x) * 4;
      const val = x < 25 ? 255 : 0;
      blurBufMin[p] = val;
      blurBufMin[p + 1] = val;
      blurBufMin[p + 2] = val;
      blurBufMin[p + 3] = 255;
    }
  }
  const blurMinRes = applyBlurBrushDab({
    rgbaData: blurBufMin,
    width: 50,
    height: 50,
    cx: 25,
    cy: 25,
    brushSize: 4,
    strength: 0.05,
  });
  assert.equal(blurMinRes.changed, true);
  assert.ok(blurMinRes.footprintRect.width <= 6);

  // Apply maximum size (200) and maximum strength (1.0) on 256x256 buffer
  const blurBufMax = createRgbaBuffer(256, 256, [10, 20, 30, 255]);
  fillRectRgba(blurBufMax, 256, 256, 100, 100, 56, 56, [200, 210, 220, 255]);
  const blurMaxRes = applyBlurBrushDab({
    rgbaData: blurBufMax,
    width: 256,
    height: 256,
    cx: 128,
    cy: 128,
    brushSize: 200,
    strength: 1.0,
  });
  assert.equal(blurMaxRes.changed, true);
  assert.ok(blurMaxRes.changedPixels > 1000);

  // 3.3 Liquify brush size & strength bounds
  assert.equal(clampLiquifySize(4), 4);
  assert.equal(clampLiquifySize(256), 256);
  assert.equal(clampLiquifySize(1), 4);
  assert.equal(clampLiquifySize(1000), 256);

  assert.equal(clampLiquifyStrength(0.05), 0.05);
  assert.equal(clampLiquifyStrength(1.0), 1.0);
  assert.equal(clampLiquifyStrength(0.001), 0.05);
  assert.equal(clampLiquifyStrength(5.0), 1.0);

  // Size 4 liquify dab
  const liqBufMin = createRgbaBuffer(40, 40, [80, 80, 80, 255]);
  const liqMaskMin = new Uint16Array(40 * 40);
  fillRectRgba(liqBufMin, 40, 40, 18, 18, 4, 4, [255, 0, 0, 255], liqMaskMin, 1);
  const liqMinRes = applyLiquifyBrushDab({
    rgbaData: liqBufMin,
    semanticMaskData: liqMaskMin,
    width: 40,
    height: 40,
    cx: 20,
    cy: 20,
    dx: 1,
    dy: 1,
    brushSize: 4,
    strength: 0.05,
  });
  assert.equal(liqMinRes.changed, true);
  assert.ok(liqMinRes.dirtyRect.width <= 6);

  // Size 256 liquify dab
  const liqBufMax = createRgbaBuffer(256, 256, [50, 50, 50, 255]);
  const liqMaskMax = new Uint16Array(256 * 256);
  fillRectRgba(liqBufMax, 256, 256, 100, 100, 50, 50, [0, 255, 0, 255], liqMaskMax, 2);
  const liqMaxRes = applyLiquifyBrushDab({
    rgbaData: liqBufMax,
    semanticMaskData: liqMaskMax,
    width: 256,
    height: 256,
    cx: 128,
    cy: 128,
    dx: 20,
    dy: 0,
    brushSize: 256,
    strength: 1.0,
  });
  assert.equal(liqMaxRes.changed, true);
});

// =============================================================================
// 4. Complex polygons
// =============================================================================

test('Complex polygons: 60-vertex star, self-intersecting bowtie, duplicate/collinear vertices, and 0/1/2 vertex no-ops', () => {
  const width = 160;
  const height = 160;

  // 4.1 60-vertex star/concave polygon (30 points outer, 30 points inner)
  const starVertices = [];
  const cx = 80;
  const cy = 80;
  const rOuter = 60;
  const rInner = 25;
  for (let i = 0; i < 60; i += 1) {
    const angle = (i * Math.PI * 2) / 60;
    const r = i % 2 === 0 ? rOuter : rInner;
    starVertices.push({
      x: cx + r * Math.cos(angle),
      y: cy + r * Math.sin(angle),
    });
  }

  const starDrawing = createRgbaBuffer(width, height);
  const starMask = new Uint16Array(width * height);
  const starRes = applyShapeToLayerBuffers({
    drawingData: starDrawing,
    semanticMask: starMask,
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    strokeWidth: 2,
    vertices: starVertices,
    fillColor: '#FFCC00',
    strokeColor: '#333333',
    maskIndex: 7,
  });
  assert.equal(starRes.changed, true, '60-vertex star rasterized successfully');
  // Center is strictly inside star
  assert.equal(starMask[cy * width + cx], 7, 'Center of star filled');
  // Points far outside
  assert.equal(starMask[5 * width + 5], 0, 'Outside star remains 0');

  // 4.2 Self-intersecting 5-pointed star / pentagram: even-odd rule leaves inner pentagon hollow!
  const pentaOuterR = 50;
  const pentagramVertices = [];
  for (let k = 0; k < 5; k += 1) {
    const idx = (k * 2) % 5;
    const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / 5;
    pentagramVertices.push({
      x: cx + pentaOuterR * Math.cos(angle),
      y: cy + pentaOuterR * Math.sin(angle),
    });
  }
  const pentaMask = new Uint16Array(width * height);
  const pentaDrawing = createRgbaBuffer(width, height);
  const pentaRes = applyShapeToLayerBuffers({
    drawingData: pentaDrawing,
    semanticMask: pentaMask,
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    paintMode: SHAPE_PAINT_MODES.FILL,
    vertices: pentagramVertices,
    fillColor: '#00FFFF',
    maskIndex: 9,
  });
  assert.equal(pentaRes.changed, true, 'Pentagram even-odd fill succeeds');
  // Center pentagon must be hollow (maskIndex === 0) under even-odd rule
  assert.equal(pentaMask[cy * width + cx], 0, 'Even-odd pentagram center is hollow');
  // All 5 tips must be filled
  for (let k = 0; k < 5; k += 1) {
    const angle = -Math.PI / 2 + (k * 2 * Math.PI) / 5;
    const tx = Math.floor(cx + 36 * Math.cos(angle));
    const ty = Math.floor(cy + 36 * Math.sin(angle));
    assert.equal(pentaMask[ty * width + tx], 9, `Pentagram tip ${k} is filled`);
  }

  // 4.3 Collinear and duplicate vertices: duplicate points should be handled or ignored without hanging
  const dupVertices = [
    { x: 20, y: 20 },
    { x: 20, y: 20 }, // duplicate
    { x: 40, y: 20 }, // collinear on y=20
    { x: 60, y: 20 },
    { x: 60, y: 60 },
    { x: 20, y: 60 },
  ];
  const dupDrawing = createRgbaBuffer(width, height);
  const dupRes = applyShapeToLayerBuffers({
    drawingData: dupDrawing,
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    paintMode: SHAPE_PAINT_MODES.FILL,
    vertices: dupVertices,
    fillColor: '#00FF00',
  });
  assert.equal(dupRes.changed, true, 'Polygon with duplicates/collinear vertices rasterizes');

  // ShapeDraftSession polygon duplicate rejection check
  const polySession = new ShapeDraftSession({ shapeType: SHAPE_TYPES.POLYGON });
  polySession.pointerDown({ x: 10, y: 10 });
  const dupAdd = polySession.addVertex({ x: 10, y: 10.1 });
  assert.equal(dupAdd.reason, 'duplicate_vertex', 'Session rejects micro-distance duplicate vertex');

  // 4.4 0, 1, 2 vertex polygon no-ops
  const zeroVertRes = rasterizeShapeMask({
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: [],
  });
  assert.equal(zeroVertRes.paintedCount, 0);
  assert.equal(zeroVertRes.reason, 'insufficient_vertices');

  const oneVertRes = rasterizeShapeMask({
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: [{ x: 10, y: 10 }],
  });
  assert.equal(oneVertRes.paintedCount, 0);
  assert.equal(oneVertRes.reason, 'insufficient_vertices');

  const twoVertRes = rasterizeShapeMask({
    width,
    height,
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: [
      { x: 10, y: 10 },
      { x: 20, y: 20 },
    ],
  });
  assert.equal(twoVertRes.paintedCount, 0);
  assert.equal(twoVertRes.reason, 'insufficient_vertices');

  // Session closing with < 3 vertices
  const abortSession = new ShapeDraftSession({ shapeType: SHAPE_TYPES.POLYGON });
  abortSession.pointerDown({ x: 10, y: 10 });
  abortSession.addVertex({ x: 20, y: 20 });
  const abortClose = abortSession.close();
  assert.equal(abortClose.committed, false);
  assert.equal(abortClose.reason, 'insufficient_vertices');
});

// =============================================================================
// 5. Iterative Blur stress test
// =============================================================================

test('Iterative Blur: 15 weak passes (strength=0.15) stay monotonic & halo-free with 0 semanticMask mutation', () => {
  const width = 80;
  const height = 80;
  const rgba = createRgbaBuffer(width, height, [0, 0, 0, 0]); // transparent background
  const mask = new Uint16Array(width * height);

  // Place a sharp white square (alpha=255) on transparent background
  // and give it material ID 105
  fillRectRgba(rgba, width, height, 30, 30, 20, 20, [255, 255, 255, 255], mask, 105);

  const initialMaskSnapshot = new Uint16Array(mask);

  let prevCenterAlpha = rgba[(40 * width + 40) * 4 + 3];
  let prevEdgeAlpha = rgba[(30 * width + 40) * 4 + 3];

  // Run 15 sequential blur passes over the center (x=40, y=40)
  for (let pass = 1; pass <= 15; pass += 1) {
    const dabRes = applyBlurBrushDab({
      rgbaData: rgba,
      width,
      height,
      cx: 40,
      cy: 40,
      brushSize: 24,
      strength: 0.15,
    });
    assert.equal(dabRes.changed, true, `Pass ${pass} changed buffer`);

    // Verify halo-free contract: transparent pixels (alpha === 0) must NEVER have non-zero RGB
    for (let p = 0; p < rgba.length; p += 4) {
      const a = rgba[p + 3];
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      if (a === 0) {
        assert.equal(r, 0, `Pixel ${p / 4} r=0 when alpha=0 at pass ${pass}`);
        assert.equal(g, 0, `Pixel ${p / 4} g=0 when alpha=0 at pass ${pass}`);
        assert.equal(b, 0, `Pixel ${p / 4} b=0 when alpha=0 at pass ${pass}`);
      } else {
        // Pre-multiplied / unpremultiplied white square should stay white (r === g && g === b)
        // No strange colored fringing / chromatic aberration on grayscale
        assert.equal(r, g, `Pass ${pass}: grayscale balance R===G`);
        assert.equal(g, b, `Pass ${pass}: grayscale balance G===B`);
      }
    }

    const currentEdgeAlpha = rgba[(30 * width + 40) * 4 + 3];
    // Edge alpha should softly decrease monotonically or plateau
    assert.ok(
      currentEdgeAlpha <= prevEdgeAlpha,
      `Pass ${pass}: Edge alpha monotonically softening (${currentEdgeAlpha} <= ${prevEdgeAlpha})`
    );
    prevEdgeAlpha = currentEdgeAlpha;
  }

  // Verify Invariant 1: semanticMask was NEVER passed or mutated (0 bytes changed)
  for (let i = 0; i < mask.length; i += 1) {
    assert.equal(mask[i], initialMaskSnapshot[i], `semanticMask at ${i} strictly untouched`);
  }
});

// =============================================================================
// 6. Iterative Liquify stress test
// =============================================================================

test('Iterative Liquify: 10 sequential strokes back-and-forth produce 0 NaN, 0 corrupt transparent pixels, and 100% valid material IDs', () => {
  const width = 100;
  const height = 100;
  const rgba = createRgbaBuffer(width, height, [0, 0, 0, 0]);
  const mask = new Uint16Array(width * height);

  // Paint two distinct material regions with non-zero IDs:
  // Region 1: Wood (id=1, red [220, 50, 50, 255])
  fillRectRgba(rgba, width, height, 20, 20, 30, 60, [220, 50, 50, 255], mask, 1);
  // Region 2: Metal (id=2, blue [50, 50, 220, 255])
  fillRectRgba(rgba, width, height, 50, 20, 30, 60, [50, 50, 220, 255], mask, 2);

  const allowedMaterialIds = new Set([0, 1, 2]);

  // Execute 10 back-and-forth horizontal liquify strokes crossing the boundary at x=50
  for (let stroke = 0; stroke < 10; stroke += 1) {
    const session = new LiquifyBrushSession({
      rgbaData: rgba,
      semanticMaskData: mask,
      width,
      height,
      brushSize: 32,
      strength: 0.4,
      mutateInPlace: true,
    });

    const y = 50 + (stroke % 3) * 5;
    if (stroke % 2 === 0) {
      session.begin(35, y);
      session.moveTo(50, y);
      session.moveTo(65, y);
    } else {
      session.begin(65, y);
      session.moveTo(50, y);
      session.moveTo(35, y);
    }

    const commitRes = session.finish();
    assert.equal(commitRes.changed, true, `Stroke ${stroke + 1} produced warp changes`);

    // Invariant check across entire canvas after every stroke:
    for (let i = 0; i < width * height; i += 1) {
      const p = i * 4;
      const r = rgba[p];
      const g = rgba[p + 1];
      const b = rgba[p + 2];
      const a = rgba[p + 3];
      const m = mask[i];

      // 1. Zero NaNs
      assert.equal(Number.isNaN(r), false, `r is NaN at ${i}`);
      assert.equal(Number.isNaN(g), false, `g is NaN at ${i}`);
      assert.equal(Number.isNaN(b), false, `b is NaN at ${i}`);
      assert.equal(Number.isNaN(a), false, `a is NaN at ${i}`);
      assert.equal(Number.isNaN(m), false, `mask is NaN at ${i}`);

      // 2. Canonical transparent pixel invariant: alpha === 0 => r === 0 && g === 0 && b === 0 && mask === 0
      if (a === 0) {
        assert.equal(
          r === 0 && g === 0 && b === 0 && m === 0,
          true,
          `Corrupt transparent pixel at ${i} (stroke ${stroke + 1}): r=${r}, g=${g}, b=${b}, a=${a}, mask=${m}`
        );
      }

      // 3. 100% valid original material IDs only (no phantom IDs interpolated)
      assert.ok(
        allowedMaterialIds.has(m),
        `Corrupt material ID ${m} at pixel ${i} (stroke ${stroke + 1})`
      );
    }
  }
});
