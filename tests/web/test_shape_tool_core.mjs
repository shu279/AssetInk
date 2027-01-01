/**
 * Automated Node.js unit & invariant test suite for Issue #196:
 * Pure-JS Shape Tool rasterization, interaction state machine, selection clipping,
 * semantic mask isolation, premultiplied compositing, and 1-step Undo/Redo.
 *
 * Run with: node --test tests/web/test_shape_tool_core.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SHAPE_TYPES,
  SHAPE_PAINT_MODES,
  SHAPE_DRAFT_STATES,
  DEFAULT_SHAPE_TYPE,
  DEFAULT_SHAPE_PAINT_MODE,
  MIN_SHAPE_STROKE_WIDTH,
  MAX_SHAPE_STROKE_WIDTH,
  DEFAULT_SHAPE_STROKE_WIDTH,
  DEFAULT_SHAPE_STROKE_COLOR,
  normalizeShapeType,
  normalizeShapePaintMode,
  clampShapeStrokeWidth,
  normalizeShapeOpacity,
  paintModeUsesFill,
  paintModeUsesStroke,
  createShapeSettings,
  computeShapeBoundsFromPoints,
  distanceToEllipse,
  isPointInPolygonEvenOdd,
  ShapeDraftSession,
  rasterizeShapeMask,
  applyShapeToLayerBuffers,
  readRgbaRect,
  writeRgbaRect,
} from '../../web/src/canvas/shapeTool.js';
import {
  createViewportState,
  screenToCanvas,
  canvasToScreen,
  panViewport,
  zoomAtPoint,
} from '../../web/src/canvas/coordinates.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { HistoryManager, createPixelPatchCommand } from '../../web/src/canvas/history.js';

// =============================================================================
// Test Helpers
// =============================================================================

function createRgbaBuffer(width, height, fillRgba = null) {
  const buf = new Uint8ClampedArray(width * height * 4);
  if (fillRgba) {
    const [r, g, b, a] = fillRgba;
    for (let i = 0; i < width * height; i += 1) {
      const p = i * 4;
      buf[p] = r;
      buf[p + 1] = g;
      buf[p + 2] = b;
      buf[p + 3] = a;
    }
  }
  return buf;
}

function getPixel(rgba, width, x, y) {
  const p = (y * width + x) * 4;
  return [rgba[p], rgba[p + 1], rgba[p + 2], rgba[p + 3]];
}

function createRectRegionMask(width, height, rect, alphaInside = 255, alphaOutside = 0) {
  const mask = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const inside =
        x >= rect.x && x < rect.x + rect.width && y >= rect.y && y < rect.y + rect.height;
      const p = (y * width + x) * 4;
      const a = inside ? alphaInside : alphaOutside;
      mask[p] = a > 0 ? 255 : 0;
      mask[p + 1] = a > 0 ? 255 : 0;
      mask[p + 2] = a > 0 ? 255 : 0;
      mask[p + 3] = a;
    }
  }
  return mask;
}

function createCircleRegionMask(width, height, cx, cy, radius) {
  const mask = new Uint8ClampedArray(width * height * 4);
  const rSq = radius * radius;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const dx = x + 0.5 - cx;
      const dy = y + 0.5 - cy;
      if (dx * dx + dy * dy <= rSq) {
        const p = (y * width + x) * 4;
        mask[p] = 255;
        mask[p + 1] = 255;
        mask[p + 2] = 255;
        mask[p + 3] = 255;
      }
    }
  }
  return mask;
}

function assertBuffersEqual(actual, expected, message) {
  assert.equal(actual.length, expected.length, `${message}: length mismatch`);
  for (let i = 0; i < actual.length; i += 1) {
    if (actual[i] !== expected[i]) {
      assert.fail(`${message}: first difference at index ${i} (actual=${actual[i]}, expected=${expected[i]})`);
    }
  }
}

// =============================================================================
// 1. Constants, Defaults, & Settings Normalization
// =============================================================================

test('Constants, defaults, and settings normalization enforce Issue #196 contract', () => {
  assert.deepEqual(SHAPE_TYPES, {
    RECT: 'rect',
    ELLIPSE: 'ellipse',
    POLYGON: 'polygon',
  });
  assert.deepEqual(SHAPE_PAINT_MODES, {
    FILL: 'fill',
    FILL_STROKE: 'fill_stroke',
    STROKE: 'stroke',
  });
  assert.equal(DEFAULT_SHAPE_TYPE, 'rect');
  assert.equal(DEFAULT_SHAPE_PAINT_MODE, 'fill');
  assert.equal(MIN_SHAPE_STROKE_WIDTH, 1);
  assert.equal(MAX_SHAPE_STROKE_WIDTH, 64);
  assert.equal(DEFAULT_SHAPE_STROKE_WIDTH, 4);

  assert.equal(normalizeShapeType('ELLIPSE'), 'ellipse');
  assert.equal(normalizeShapeType('polygon'), 'polygon');
  assert.equal(normalizeShapeType('triangle'), 'rect');
  assert.equal(normalizeShapePaintMode('FILL_STROKE'), 'fill_stroke');
  assert.equal(normalizeShapePaintMode('stroke'), 'stroke');
  assert.equal(normalizeShapePaintMode('unknown'), 'fill');

  assert.equal(clampShapeStrokeWidth(0), 1);
  assert.equal(clampShapeStrokeWidth(-10), 1);
  assert.equal(clampShapeStrokeWidth(1), 1);
  assert.equal(clampShapeStrokeWidth(64), 64);
  assert.equal(clampShapeStrokeWidth(200), 64);
  assert.equal(clampShapeStrokeWidth(NaN), 4);
  assert.equal(clampShapeStrokeWidth(7.6), 8);

  assert.equal(normalizeShapeOpacity(-0.5), 0);
  assert.equal(normalizeShapeOpacity(0), 0);
  assert.equal(normalizeShapeOpacity(0.5), 0.5);
  assert.equal(normalizeShapeOpacity(2.5), 1);
  assert.equal(normalizeShapeOpacity(NaN, 0.75), 0.75);

  assert.equal(paintModeUsesFill('fill'), true);
  assert.equal(paintModeUsesStroke('fill'), false);
  assert.equal(paintModeUsesFill('fill_stroke'), true);
  assert.equal(paintModeUsesStroke('fill_stroke'), true);
  assert.equal(paintModeUsesFill('stroke'), false);
  assert.equal(paintModeUsesStroke('stroke'), true);

  const settings = createShapeSettings({
    shapeType: 'polygon',
    paintMode: 'fill_stroke',
    strokeWidth: 99,
    strokeColor: '#AA2233',
  });
  assert.deepEqual(settings, {
    shapeType: 'polygon',
    paintMode: 'fill_stroke',
    strokeWidth: 64,
    strokeColor: '#AA2233',
  });

  const defaults = createShapeSettings();
  assert.deepEqual(defaults, {
    shapeType: 'rect',
    paintMode: 'fill',
    strokeWidth: 4,
    strokeColor: DEFAULT_SHAPE_STROKE_COLOR,
  });
});

// =============================================================================
// 2. All 3 Shapes x All 3 Paint Modes (9 Combinations)
// =============================================================================

test('All 9 combinations (rect/ellipse/polygon x fill/fill_stroke/stroke) rasterize and paint accurately', () => {
  const W = 80;
  const H = 80;
  const fillColor = '#3366CC';
  const strokeColor = '#EE2244';

  const geometries = {
    [SHAPE_TYPES.RECT]: {
      shapeType: SHAPE_TYPES.RECT,
      bounds: { x: 20, y: 20, width: 40, height: 40 },
      interiorPt: [40, 40],
      borderPt: [20, 40],
      exteriorPt: [5, 5],
    },
    [SHAPE_TYPES.ELLIPSE]: {
      shapeType: SHAPE_TYPES.ELLIPSE,
      bounds: { x: 16, y: 20, width: 48, height: 40 },
      interiorPt: [40, 40],
      borderPt: [16, 40],
      exteriorPt: [5, 5],
    },
    [SHAPE_TYPES.POLYGON]: {
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: [
        { x: 40, y: 16 },
        { x: 64, y: 40 },
        { x: 40, y: 64 },
        { x: 16, y: 40 },
      ],
      interiorPt: [40, 40],
      borderPt: [40, 16],
      exteriorPt: [5, 5],
    },
  };

  for (const shapeType of Object.values(SHAPE_TYPES)) {
    const geom = geometries[shapeType];
    for (const paintMode of Object.values(SHAPE_PAINT_MODES)) {
      const drawingData = createRgbaBuffer(W, H);
      const mask = new SemanticMaskBuffer(W, H);

      const res = applyShapeToLayerBuffers({
        drawingData,
        semanticMask: mask,
        width: W,
        height: H,
        shapeType,
        bounds: geom.bounds,
        vertices: geom.vertices,
        paintMode,
        fillColor,
        strokeColor,
        strokeWidth: 4,
        opacity: 1.0,
        maskIndex: 7,
      });

      assert.equal(res.changed, true, `${shapeType}/${paintMode} must mutate layer`);
      assert.ok(res.dirtyRect && res.dirtyRect.width > 0 && res.dirtyRect.height > 0);

      const [ix, iy] = geom.interiorPt;
      const [bx, by] = geom.borderPt;
      const [ox, oy] = geom.exteriorPt;

      // Exterior pixel is always untouched
      assert.deepEqual(
        getPixel(drawingData, W, ox, oy),
        [0, 0, 0, 0],
        `${shapeType}/${paintMode} exterior pixel must stay transparent`
      );
      assert.equal(mask.get(ox, oy), 0, `${shapeType}/${paintMode} exterior maskIndex must stay 0`);

      if (paintMode === SHAPE_PAINT_MODES.FILL) {
        assert.ok(res.fillCount > 0 && res.strokeCount === 0);
        assert.deepEqual(
          getPixel(drawingData, W, ix, iy),
          [0x33, 0x66, 0xcc, 255],
          `${shapeType}/fill interior must have fillColor`
        );
        assert.equal(mask.get(ix, iy), 7);
        // Stroke color MUST NOT appear anywhere in fill-only mode
        for (let i = 0; i < W * H; i += 1) {
          const p = i * 4;
          if (drawingData[p + 3] > 0) {
            assert.deepEqual(
              [drawingData[p], drawingData[p + 1], drawingData[p + 2]],
              [0x33, 0x66, 0xcc],
              `${shapeType}/fill must never leak strokeColor`
            );
          }
        }
      } else if (paintMode === SHAPE_PAINT_MODES.STROKE) {
        assert.ok(res.fillCount === 0 && res.strokeCount > 0);
        assert.deepEqual(
          getPixel(drawingData, W, ix, iy),
          [0, 0, 0, 0],
          `${shapeType}/stroke interior pixel must stay untouched`
        );
        assert.equal(mask.get(ix, iy), 0, `${shapeType}/stroke interior maskIndex must stay 0`);
        assert.deepEqual(
          getPixel(drawingData, W, bx, by),
          [0xee, 0x22, 0x44, 255],
          `${shapeType}/stroke border pixel must have strokeColor`
        );
        assert.equal(mask.get(bx, by), 7);
        // Fill color MUST NOT appear anywhere in stroke-only mode
        for (let i = 0; i < W * H; i += 1) {
          const p = i * 4;
          if (drawingData[p + 3] > 0) {
            assert.deepEqual(
              [drawingData[p], drawingData[p + 1], drawingData[p + 2]],
              [0xee, 0x22, 0x44],
              `${shapeType}/stroke must never leak fillColor`
            );
          }
        }
      } else if (paintMode === SHAPE_PAINT_MODES.FILL_STROKE) {
        assert.ok(res.fillCount > 0 && res.strokeCount > 0);
        assert.deepEqual(
          getPixel(drawingData, W, ix, iy),
          [0x33, 0x66, 0xcc, 255],
          `${shapeType}/fill_stroke interior must have fillColor`
        );
        assert.deepEqual(
          getPixel(drawingData, W, bx, by),
          [0xee, 0x22, 0x44, 255],
          `${shapeType}/fill_stroke border must have strokeColor over fill`
        );
        assert.equal(mask.get(ix, iy), 7);
        assert.equal(mask.get(bx, by), 7);
      }
    }
  }
});

// =============================================================================
// 3. Concave Polygon Scanline Even-Odd Fill (L-Shape, C-Shape, Star, Pentagram)
// =============================================================================

test('Concave L-shape and C-shape polygons fill strictly closed interior and keep concave bays empty', () => {
  const W = 80;
  const H = 80;

  // L-shape: vertical stem x=[10..30], y=[10..70]; horizontal foot x=[10..70], y=[50..70]
  // Concave outer notch: x=[31..69], y=[10..49] -> MUST stay unfilled
  const lVertices = [
    { x: 10, y: 10 },
    { x: 30, y: 10 },
    { x: 30, y: 50 },
    { x: 70, y: 50 },
    { x: 70, y: 70 },
    { x: 10, y: 70 },
  ];
  const lRes = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: lVertices,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });
  // Exact area = 20*60 + 40*20 = 1200 + 800 = 2000 px
  assert.equal(lRes.fillCount, 2000);
  assert.equal(lRes.fillMask[20 * W + 20], 1, 'L vertical stem interior must be filled');
  assert.equal(lRes.fillMask[60 * W + 50], 1, 'L horizontal foot interior must be filled');
  assert.equal(lRes.fillMask[25 * W + 50], 0, 'L concave notch must remain strictly unfilled');
  assert.equal(lRes.fillMask[45 * W + 45], 0, 'L concave notch near corner must remain strictly unfilled');

  // C-shape: outer [10..70] x [10..70], bay cutout x=[30..70], y=[25..55]
  // Exact area = 60*60 - 40*30 = 3600 - 1200 = 2400 px
  const cVertices = [
    { x: 10, y: 10 },
    { x: 70, y: 10 },
    { x: 70, y: 25 },
    { x: 30, y: 25 },
    { x: 30, y: 55 },
    { x: 70, y: 55 },
    { x: 70, y: 70 },
    { x: 10, y: 70 },
  ];
  const cRes = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: cVertices,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });
  assert.equal(cRes.fillCount, 2400);
  assert.equal(cRes.fillMask[17 * W + 50], 1, 'C top arm must be filled');
  assert.equal(cRes.fillMask[40 * W + 20], 1, 'C spine must be filled');
  assert.equal(cRes.fillMask[62 * W + 50], 1, 'C bottom arm must be filled');
  assert.equal(cRes.fillMask[40 * W + 50], 0, 'C central concave bay must remain unfilled');
  assert.equal(cRes.fillMask[40 * W + 68], 0, 'C bay entrance must remain unfilled');
});

test('Concave 10-vertex star and self-intersecting 5-vertex pentagram obey exact even-odd fill', () => {
  const W = 120;
  const H = 120;
  const cx = 60;
  const cy = 60;
  const outerR = 48;
  const innerR = 19;

  // 10-vertex non-self-intersecting concave 5-pointed star
  const star10 = [];
  for (let i = 0; i < 10; i += 1) {
    const angle = -Math.PI / 2 + (i * Math.PI) / 5;
    const r = i % 2 === 0 ? outerR : innerR;
    star10.push({ x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) });
  }
  const starRes = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: star10,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });

  // Verify every pixel matches exact point-in-polygon even-odd ground truth
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const expected = isPointInPolygonEvenOdd(x + 0.5, y + 0.5, star10) ? 1 : 0;
      assert.equal(
        starRes.fillMask[y * W + x],
        expected,
        `Star scanline mismatch at (${x}, ${y})`
      );
    }
  }
  // Center is filled; all 5 star tips (at radius 36) are filled; all 5 concave bays (at radius 30) are empty
  assert.equal(starRes.fillMask[cy * W + cx], 1, 'Star center must be filled');
  for (let k = 0; k < 5; k += 1) {
    const tipAngle = -Math.PI / 2 + (k * 2 * Math.PI) / 5;
    const tx = Math.floor(cx + 36 * Math.cos(tipAngle));
    const ty = Math.floor(cy + 36 * Math.sin(tipAngle));
    assert.equal(starRes.fillMask[ty * W + tx], 1, `Star arm ${k} must be filled`);

    const bayAngle = tipAngle + Math.PI / 5;
    const bx = Math.floor(cx + 30 * Math.cos(bayAngle));
    const by = Math.floor(cy + 30 * Math.sin(bayAngle));
    assert.equal(starRes.fillMask[by * W + bx], 0, `Star concave bay ${k} must be empty`);
  }

  // Self-intersecting 5-vertex pentagram: even-odd rule leaves inner pentagon hollow!
  const pentagram = [];
  for (let k = 0; k < 5; k += 1) {
    const idx = (k * 2) % 5;
    const angle = -Math.PI / 2 + (idx * 2 * Math.PI) / 5;
    pentagram.push({ x: cx + outerR * Math.cos(angle), y: cy + outerR * Math.sin(angle) });
  }
  const pentaRes = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: pentagram,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });
  assert.equal(pentaRes.fillMask[cy * W + cx], 0, 'Even-odd pentagram inner pentagon must be hollow');
  for (let k = 0; k < 5; k += 1) {
    const angle = -Math.PI / 2 + (k * 2 * Math.PI) / 5;
    const tx = Math.floor(cx + 36 * Math.cos(angle));
    const ty = Math.floor(cy + 36 * Math.sin(angle));
    assert.equal(pentaRes.fillMask[ty * W + tx], 1, `Pentagram tip ${k} must be filled`);
  }
});

test('Polygon scanline fill handles vertices lying exactly on scanline pixel centers (y = k + 0.5)', () => {
  const W = 64;
  const H = 64;
  // Diamond whose vertices land exactly on pixel centers y = 10.5, 30.5, 50.5
  const diamond = [
    { x: 32.5, y: 10.5 },
    { x: 52.5, y: 30.5 },
    { x: 32.5, y: 50.5 },
    { x: 12.5, y: 30.5 },
  ];
  const res = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: diamond,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });

  // Row y=30 (py=30.5) passes through both left & right vertices: must fill cleanly from x=12..51, never leak to x=63
  assert.equal(res.fillMask[30 * W + 11], 0, 'Left of vertex must stay unfilled');
  assert.equal(res.fillMask[30 * W + 32], 1, 'Center of diamond on vertex scanline must be filled');
  assert.equal(res.fillMask[30 * W + 53], 0, 'Right of vertex must stay unfilled (no parity spike)');
  assert.equal(res.fillMask[10 * W + 50], 0, 'Top vertex scanline must not spike horizontally');
  assert.equal(res.fillMask[50 * W + 50], 0, 'Bottom vertex scanline must not spike horizontally');
});

// =============================================================================
// 4. Rectangle & Ellipse Accuracy, Drag Directions, Eccentricity, & Clipping
// =============================================================================

test('All 4 diagonal drag directions produce identical rect and ellipse masks, and Shift constrains 1:1', () => {
  const W = 64;
  const H = 64;
  const corners = [
    [
      { x: 10, y: 14 },
      { x: 46, y: 50 },
    ],
    [
      { x: 46, y: 50 },
      { x: 10, y: 14 },
    ],
    [
      { x: 46, y: 14 },
      { x: 10, y: 50 },
    ],
    [
      { x: 10, y: 50 },
      { x: 46, y: 14 },
    ],
  ];

  for (const shapeType of [SHAPE_TYPES.RECT, SHAPE_TYPES.ELLIPSE]) {
    let baseline = null;
    for (const [p0, p1] of corners) {
      const bounds = computeShapeBoundsFromPoints(p0, p1);
      const res = rasterizeShapeMask({
        shapeType,
        bounds,
        width: W,
        height: H,
        paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
        strokeWidth: 4,
      });
      if (!baseline) {
        baseline = res;
      } else {
        assertBuffersEqual(res.fillMask, baseline.fillMask, `${shapeType} fill direction invariance`);
        assertBuffersEqual(res.strokeMask, baseline.strokeMask, `${shapeType} stroke direction invariance`);
      }
    }
  }

  // Constrained 1:1 drag anchored at start
  const sq = computeShapeBoundsFromPoints({ x: 30, y: 30 }, { x: 10, y: 20 }, { constrain: true });
  assert.deepEqual(sq, { x: 10, y: 10, width: 20, height: 20 });
});

test('Exact ellipse distance solver matches brute-force Euclidean distance across eccentric ellipses', () => {
  const cases = [
    { rx: 48, ry: 10 },
    { rx: 10, ry: 48 },
    { rx: 25, ry: 25 },
    { rx: 60, ry: 6 },
  ];

  for (const { rx, ry } of cases) {
    // Sample test points including axes, center, evolute interior, and exterior
    const testPoints = [
      [0, 0],
      [rx * 0.5, 0],
      [rx * 1.2, 0],
      [0, ry * 0.5],
      [0, ry * 1.5],
      [rx * 0.7, ry * 0.7],
      [-rx * 0.3, ry * 0.2],
      [rx * 0.25, -ry * 0.1],
      [rx * 1.1, ry * 1.1],
    ];
    for (const [dx, dy] of testPoints) {
      const analytic = distanceToEllipse(dx, dy, rx, ry);
      // Brute-force minimum distance across 20000 perimeter samples
      let brute = Infinity;
      const steps = 20000;
      for (let i = 0; i < steps; i += 1) {
        const theta = (i / steps) * Math.PI * 2;
        const ex = rx * Math.cos(theta);
        const ey = ry * Math.sin(theta);
        const d = Math.hypot(dx - ex, dy - ey);
        if (d < brute) brute = d;
      }
      assert.ok(
        Math.abs(analytic - brute) < 1e-3,
        `distanceToEllipse(${dx}, ${dy}, ${rx}, ${ry}): analytic=${analytic}, brute=${brute}`
      );
    }
  }

  // Verify transpose symmetry between horizontal (rx=40, ry=10) and vertical (rx=10, ry=40) ellipse strokes
  const S = 100;
  const horiz = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.ELLIPSE,
    bounds: { x: 10, y: 40, width: 80, height: 20 },
    width: S,
    height: S,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 6,
  });
  const vert = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.ELLIPSE,
    bounds: { x: 40, y: 10, width: 20, height: 80 },
    width: S,
    height: S,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 6,
  });
  assert.equal(horiz.strokeCount, vert.strokeCount);
  for (let y = 0; y < S; y += 1) {
    for (let x = 0; x < S; x += 1) {
      assert.equal(horiz.strokeMask[y * S + x], vert.strokeMask[x * S + y]);
    }
  }
});

test('Rect & polygon stroke widths 1..64 have exact thickness and clip cleanly at canvas boundaries', () => {
  const W = 64;
  const H = 64;

  // Test strokeWidth = 1 at origin (0, 0) stays visible on top & left borders
  const originRect = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 0, y: 0, width: 20, height: 20 },
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 1,
  });
  assert.equal(originRect.strokeMask[0 * W + 10], 1, 'Top border at y=0 must be stroked');
  assert.equal(originRect.strokeMask[10 * W + 0], 1, 'Left border at x=0 must be stroked');
  assert.equal(originRect.strokeMask[10 * W + 10], 0, 'Interior of origin stroke rect must stay hollow');

  // Verify exact left-edge thickness for strokeWidth = 1, 2, 3, 4, 7 on [20..50] x [20..50]
  for (const sw of [1, 2, 3, 4, 7]) {
    const res = rasterizeShapeMask({
      shapeType: SHAPE_TYPES.RECT,
      bounds: { x: 20, y: 20, width: 30, height: 30 },
      width: W,
      height: H,
      paintMode: SHAPE_PAINT_MODES.STROKE,
      strokeWidth: sw,
    });
    let leftBandCount = 0;
    let rightBandCount = 0;
    for (let x = 0; x < 35; x += 1) {
      if (res.strokeMask[35 * W + x]) leftBandCount += 1;
    }
    for (let x = 35; x < W; x += 1) {
      if (res.strokeMask[35 * W + x]) rightBandCount += 1;
    }
    assert.equal(leftBandCount, sw, `Rect left stroke thickness must equal ${sw}`);
    assert.equal(rightBandCount, sw, `Rect right stroke thickness must equal ${sw}`);
  }

  // Shape partially outside canvas clips cleanly without OOB errors
  const partial = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: -10, y: -10, width: 25, height: 25 },
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });
  assert.equal(partial.fillCount, 15 * 15);
  assert.deepEqual(partial.bounds, { x: 0, y: 0, width: 15, height: 15 });

  // Shape completely outside canvas returns empty cleanly
  const offCanvas = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: -50, y: -50, width: 20, height: 20 },
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    strokeWidth: 4,
  });
  assert.equal(offCanvas.paintedCount, 0);
  assert.equal(offCanvas.bounds, null);

  // Thick stroke exceeding small shape size collapses inner cutout cleanly without error
  const thickSmall = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.ELLIPSE,
    bounds: { x: 26, y: 26, width: 12, height: 12 },
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 32,
  });
  assert.ok(thickSmall.strokeCount > 0);
  assert.equal(thickSmall.strokeMask[32 * W + 32], 1);
});

// =============================================================================
// 5. ShapeDraftSession Interaction State Machine
// =============================================================================

test('ShapeDraftSession handles rect/ellipse drag preview, commit, tap-without-drag rejection, and Esc cancel', () => {
  const session = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.FILL,
    fillColor: '#44AA66',
    strokeColor: '#FF0000',
    strokeWidth: 6,
    opacity: 0.9,
    maskIndex: 3,
  });

  assert.equal(session.status, SHAPE_DRAFT_STATES.IDLE);
  assert.equal(session.getPreviewGeometry(), null);

  // 1) Normal drag with live preview
  const d1 = session.pointerDown({ x: 10, y: 12 });
  assert.equal(d1.status, SHAPE_DRAFT_STATES.DRAWING);
  assert.equal(d1.preview.isDegenerate, true);
  // Fill mode must NOT expose active strokeColor
  assert.equal(d1.preview.strokeColor, null);
  assert.equal(d1.preview.strokeWidth, 0);

  const m1 = session.pointerMove({ x: 40, y: 32 });
  assert.equal(m1.preview.isDegenerate, false);
  assert.deepEqual(m1.preview.bounds, { x: 10, y: 12, width: 30, height: 20 });

  const u1 = session.pointerUp({ x: 42, y: 36 });
  assert.equal(u1.committed, true);
  assert.equal(session.status, SHAPE_DRAFT_STATES.COMMITTED);
  assert.deepEqual(u1.geometry, {
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 10, y: 12, width: 32, height: 24 },
  });
  assert.equal(u1.style.paintMode, 'fill');
  assert.equal(u1.style.fillColor, '#44AA66');
  assert.equal(u1.style.strokeColor, null);

  // 2) Tap-without-drag (exact tap, micro-jitter < 1px, and 0-height thin drag)
  for (const [start, end] of [
    [{ x: 20, y: 20 }, { x: 20, y: 20 }],
    [{ x: 20, y: 20 }, { x: 20.4, y: 20.3 }],
    [{ x: 10, y: 20 }, { x: 45, y: 20.5 }],
    [{ x: 20, y: 10 }, { x: 20.5, y: 45 }],
  ]) {
    session.pointerDown(start);
    session.pointerMove(end);
    const res = session.pointerUp(end);
    assert.equal(res.committed, false, `Degenerate drag ${JSON.stringify([start, end])} must not commit`);
    assert.equal(res.reason, 'degenerate_shape');
    assert.equal(res.geometry, null);
  }

  // 3) Ellipse drag + Esc cancel discards cleanly with zero changes
  session.configure({ shapeType: SHAPE_TYPES.ELLIPSE, paintMode: SHAPE_PAINT_MODES.FILL_STROKE });
  session.pointerDown({ x: 5, y: 5 });
  const em = session.pointerMove({ x: 55, y: 35 });
  assert.equal(em.preview.shapeType, SHAPE_TYPES.ELLIPSE);
  assert.equal(em.preview.cx, 30);
  assert.equal(em.preview.cy, 20);
  assert.equal(em.preview.rx, 25);
  assert.equal(em.preview.ry, 15);
  assert.equal(em.preview.strokeColor, '#FF0000');
  assert.equal(em.preview.strokeWidth, 6);

  const cancelled = session.cancel();
  assert.equal(cancelled.committed, false);
  assert.equal(cancelled.cancelled, true);
  assert.equal(session.status, SHAPE_DRAFT_STATES.CANCELLED);
  assert.equal(session.getPreviewGeometry(), null);
  // PointerUp after cancel must not commit
  assert.equal(session.pointerUp({ x: 55, y: 35 }).committed, false);
});

test('ShapeDraftSession polygon supports vertex taps, zoom-aware close threshold, explicit close(), < 3 rejection, and Esc cancel', () => {
  const session = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.POLYGON,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeColor: '#112233',
    strokeWidth: 3,
    closeThresholdPx: 12,
    maskIndex: 4,
  });

  // Fewer than 3 vertices: tapping near vertex 0 MUST NOT commit, and explicit close() MUST reject
  const v0 = session.pointerDown({ x: 10, y: 10 });
  assert.equal(v0.committed, false);
  assert.equal(v0.vertexCount, 1);
  assert.equal(v0.preview.canClose, false);

  const v1 = session.pointerDown({ x: 50, y: 10 });
  assert.equal(v1.committed, false);
  assert.equal(v1.vertexCount, 2);
  assert.equal(v1.preview.canClose, false);

  // Tapping near vertex 0 with only 2 vertices still does not close
  const nearTooEarly = session.isNearFirstVertex({ x: 11, y: 11 });
  assert.equal(nearTooEarly, false);

  const failedClose = session.close();
  assert.equal(failedClose.committed, false);
  assert.equal(failedClose.reason, 'insufficient_vertices');
  assert.equal(failedClose.geometry, null);

  // 3+ vertices closed by tapping near vertex 0 at zoom = 2 (canvas close radius = 12 / 2 = 6 px)
  session.pointerDown({ x: 20, y: 20 }, { zoom: 2 });
  session.pointerUp({ x: 20, y: 20 }, { zoom: 2 });
  session.pointerDown({ x: 60, y: 20 }, { zoom: 2 });
  session.pointerUp({ x: 60, y: 20 }, { zoom: 2 });
  session.pointerDown({ x: 40, y: 55 }, { zoom: 2 });
  session.pointerUp({ x: 40, y: 55 }, { zoom: 2 });

  // Hover 8px away in canvas coords (> 6px at zoom=2) -> NOT near first vertex
  const hoverFar = session.pointerMove({ x: 28, y: 20 }, { zoom: 2 });
  assert.equal(hoverFar.nearFirstVertex, false);
  assert.equal(hoverFar.preview.canClose, true);

  // Hover 4px away in canvas coords (<= 6px at zoom=2) -> near first vertex!
  const hoverNear = session.pointerMove({ x: 24, y: 20 }, { zoom: 2 });
  assert.equal(hoverNear.nearFirstVertex, true);

  // Tap 4px away from vertex 0 -> closes and commits!
  const closedOnTap = session.pointerDown({ x: 24, y: 20 }, { zoom: 2 });
  assert.equal(closedOnTap.committed, true);
  assert.equal(closedOnTap.closed, true);
  assert.equal(closedOnTap.geometry.vertices.length, 3);
  assert.equal(closedOnTap.style.fillColor, null);
  assert.equal(closedOnTap.style.strokeColor, '#112233');

  // Matching pointerUp after close-on-tap must NOT double-commit
  const trailingUp = session.pointerUp({ x: 24, y: 20 }, { zoom: 2 });
  assert.equal(trailingUp.committed, false);
  assert.equal(trailingUp.alreadyCommitted, true);

  // Explicit close() with 4 vertices (consecutive polygon retains previous settings!)
  session.addVertex({ x: 10, y: 10 });
  session.addVertex({ x: 50, y: 10 });
  session.addVertex({ x: 50, y: 50 });
  session.addVertex({ x: 10, y: 50 });
  const explicitClosed = session.close();
  assert.equal(explicitClosed.committed, true);
  assert.equal(explicitClosed.geometry.vertices.length, 4);
  assert.deepEqual(session.getSettings(), {
    shapeType: SHAPE_TYPES.POLYGON,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeWidth: 3,
    strokeColor: '#112233',
  });

  // Esc cancel mid-polygon with 3 vertices discards draft completely
  session.addVertex({ x: 5, y: 5 });
  session.addVertex({ x: 25, y: 5 });
  session.addVertex({ x: 15, y: 25 });
  const esc = session.cancel();
  assert.equal(esc.committed, false);
  assert.equal(esc.cancelled, true);
  assert.equal(session.getPreviewGeometry(), null);
  assert.equal(session.close().committed, false);
});

// =============================================================================
// 6. Strict Active Selection Intersection (regionMaskData alpha >= 128)
// =============================================================================

test('Active selection intersects both fill and stroke masks strictly before any pixel or mask write', () => {
  const W = 64;
  const H = 64;

  // Pre-populate canvas with baseline pixel & semanticMask values to verify zero outside mutation
  const drawingData = createRgbaBuffer(W, H, [10, 20, 30, 255]);
  const beforeDrawing = new Uint8ClampedArray(drawingData);
  const mask = new SemanticMaskBuffer(W, H);
  mask.data.fill(1);
  const beforeMask = mask.cloneData();

  // Rectangular selection [24..44) x [24..44) with alpha=128 inside, alpha=127 outside (boundary check!)
  const rectSel = createRectRegionMask(W, H, { x: 24, y: 24, width: 20, height: 20 }, 128, 127);

  // Draw large fill_stroke rect [10..54] x [10..54] spanning far outside the selection
  const res = applyShapeToLayerBuffers({
    drawingData,
    semanticMask: mask,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 10, y: 10, width: 44, height: 44 },
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#FFAA00',
    strokeColor: '#00FF88',
    strokeWidth: 8,
    opacity: 1.0,
    maskIndex: 5,
    regionMaskData: rectSel,
  });

  assert.equal(res.changed, true);
  assert.ok(res.dirtyRect.x >= 24 && res.dirtyRect.y >= 24);
  assert.ok(res.dirtyRect.x + res.dirtyRect.width <= 44);
  assert.ok(res.dirtyRect.y + res.dirtyRect.height <= 44);

  // Verify EVERY pixel outside selection (alpha === 127 < 128) is 100% byte-identical
  for (let y = 0; y < H; y += 1) {
    for (let x = 0; x < W; x += 1) {
      const idx = y * W + x;
      const insideSel = rectSel[idx * 4 + 3] >= 128;
      if (!insideSel) {
        const p = idx * 4;
        assert.deepEqual(
          [drawingData[p], drawingData[p + 1], drawingData[p + 2], drawingData[p + 3]],
          [beforeDrawing[p], beforeDrawing[p + 1], beforeDrawing[p + 2], beforeDrawing[p + 3]],
          `Outside selection pixel (${x}, ${y}) must be untouched`
        );
        assert.equal(
          mask.data[idx],
          beforeMask[idx],
          `Outside selection semanticMask (${x}, ${y}) must be untouched`
        );
      } else {
        assert.equal(mask.data[idx], 5, `Inside selection pixel (${x}, ${y}) must be tagged with maskIndex 5`);
      }
    }
  }

  // Circular (lasso-style) selection clipping an ellipse stroke
  const draw2 = createRgbaBuffer(W, H);
  const mask2 = new SemanticMaskBuffer(W, H);
  const circleSel = createCircleRegionMask(W, H, 20, 32, 12);
  const res2 = applyShapeToLayerBuffers({
    drawingData: draw2,
    semanticMask: mask2,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.ELLIPSE,
    bounds: { x: 16, y: 12, width: 36, height: 40 },
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeColor: '#9922FF',
    strokeWidth: 6,
    opacity: 1.0,
    maskIndex: 9,
    regionMaskData: circleSel,
  });
  assert.equal(res2.changed, true);
  for (let i = 0; i < W * H; i += 1) {
    if (circleSel[i * 4 + 3] < 128) {
      assert.equal(draw2[i * 4 + 3], 0, 'Unselected pixel must remain transparent');
      assert.equal(mask2.data[i], 0, 'Unselected semanticMask must remain 0');
    }
  }

  // Shape completely outside selection -> zero mutations
  const draw3 = createRgbaBuffer(W, H, [50, 60, 70, 255]);
  const snap3 = new Uint8ClampedArray(draw3);
  const mask3 = new SemanticMaskBuffer(W, H);
  mask3.data.fill(2);
  const snapMask3 = mask3.cloneData();
  const res3 = applyShapeToLayerBuffers({
    drawingData: draw3,
    semanticMask: mask3,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 2, y: 2, width: 12, height: 12 },
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#FFFFFF',
    strokeColor: '#000000',
    strokeWidth: 4,
    opacity: 1.0,
    maskIndex: 8,
    regionMaskData: rectSel,
  });
  assert.equal(res3.changed, false);
  assert.equal(res3.dirtyRect, null);
  assert.equal(res3.reason, 'outside_selection');
  assertBuffersEqual(draw3, snap3, 'Completely outside selection must leave RGBA identical');
  assertBuffersEqual(mask3.data, snapMask3, 'Completely outside selection must leave semanticMask identical');
});

// =============================================================================
// 7. Strict Stroke-Only Contract & Same-RGB Material ID Separation
// =============================================================================

test('Stroke-only mode leaves interior RGBA and material IDs 100% untouched, even when two materials share identical RGB', () => {
  const W = 64;
  const H = 64;
  const SHARED_RGB_HEX = '#8B5A2B'; // Same RGB for Wood (maskIndex=1) and Metal (maskIndex=2)
  const SHARED_RGBA = [0x8b, 0x5a, 0x2b, 255];

  for (const shapeSpec of [
    {
      label: 'rect',
      shapeType: SHAPE_TYPES.RECT,
      bounds: { x: 14, y: 14, width: 36, height: 36 },
      interiorCheck: [32, 32],
      strokeCheck: [14, 32],
      exteriorCheck: [4, 4],
    },
    {
      label: 'ellipse',
      shapeType: SHAPE_TYPES.ELLIPSE,
      bounds: { x: 14, y: 14, width: 36, height: 36 },
      interiorCheck: [32, 32],
      strokeCheck: [14, 32],
      exteriorCheck: [4, 4],
    },
    {
      label: 'polygon',
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: [
        { x: 14, y: 14 },
        { x: 50, y: 14 },
        { x: 50, y: 50 },
        { x: 14, y: 50 },
      ],
      interiorCheck: [32, 32],
      strokeCheck: [14, 32],
      exteriorCheck: [4, 4],
    },
  ]) {
    const drawingData = createRgbaBuffer(W, H, SHARED_RGBA);
    const beforeDrawing = new Uint8ClampedArray(drawingData);
    const semanticMaskData = new Uint16Array(W * H);
    semanticMaskData.fill(1); // Wood

    // Paint Metal (maskIndex=2) stroke-only using the EXACT SAME RGB color as Wood!
    const raster = rasterizeShapeMask({
      shapeType: shapeSpec.shapeType,
      bounds: shapeSpec.bounds,
      vertices: shapeSpec.vertices,
      width: W,
      height: H,
      paintMode: SHAPE_PAINT_MODES.STROKE,
      strokeWidth: 4,
    });

    const res = applyShapeToLayerBuffers({
      drawingData,
      semanticMaskData,
      width: W,
      height: H,
      raster,
      paintMode: SHAPE_PAINT_MODES.STROKE,
      fillColor: '#00FF00', // Must be ignored in stroke-only mode
      strokeColor: SHARED_RGB_HEX,
      strokeWidth: 4,
      opacity: 1.0,
      maskIndex: 2, // Metal
    });

    // Visible RGB was identical, yet semanticMask MUST record Metal (2) ONLY on stroked pixels!
    assert.equal(res.changed, true, `${shapeSpec.label}: semanticMask change must mark changed=true`);
    assert.equal(res.drawingChanged, false, `${shapeSpec.label}: identical RGB leaves drawingChanged=false`);
    assert.equal(res.maskChanged, true, `${shapeSpec.label}: maskChanged must be true`);
    assertBuffersEqual(drawingData, beforeDrawing, `${shapeSpec.label}: RGB unchanged`);

    const [ix, iy] = shapeSpec.interiorCheck;
    const [sx, sy] = shapeSpec.strokeCheck;
    const [ox, oy] = shapeSpec.exteriorCheck;
    assert.equal(semanticMaskData[iy * W + ix], 1, `${shapeSpec.label}: interior material ID must stay Wood (1)`);
    assert.equal(semanticMaskData[sy * W + sx], 2, `${shapeSpec.label}: stroke material ID must become Metal (2)`);
    assert.equal(semanticMaskData[oy * W + ox], 1, `${shapeSpec.label}: exterior material ID must stay Wood (1)`);

    // Exhaustive pixel-by-pixel check: mask === 2 iff strokeMask[i] === 1
    for (let i = 0; i < W * H; i += 1) {
      assert.equal(raster.fillMask[i], 0, `${shapeSpec.label}: stroke-only fillMask must be all 0`);
      const expectedTag = raster.strokeMask[i] ? 2 : 1;
      assert.equal(
        semanticMaskData[i],
        expectedTag,
        `${shapeSpec.label}: mismatch at pixel ${i}`
      );
    }
  }
});

// =============================================================================
// 8. Premultiplied Source-Over Blending, Opacity, & Dirty-Rect Buffer Parity
// =============================================================================

test('Premultiplied source-over blending honors opacity (Fill first, then Stroke over Fill) and dirty-rect mode', () => {
  const W = 40;
  const H = 40;

  // Test 1: fill_stroke at opacity = 0.5 on transparent canvas
  const drawTransparent = createRgbaBuffer(W, H);
  const res1 = applyShapeToLayerBuffers({
    drawingData: drawTransparent,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 10, y: 10, width: 20, height: 20 },
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#0000FF', // (0, 0, 255)
    strokeColor: '#FF0000', // (255, 0, 0)
    strokeWidth: 4, // outer [8..31], fill [10..29], inner [12..27]
    opacity: 0.5,
    maskIndex: 1,
  });
  assert.equal(res1.changed, true);

  // Interior fill-only pixel (20, 20): (0, 0, 255, round(0.5*255)=128)
  assert.deepEqual(getPixel(drawTransparent, W, 20, 20), [0, 0, 255, 128]);
  // Outer stroke-only pixel (8, 20): (255, 0, 0, 128)
  assert.deepEqual(getPixel(drawTransparent, W, 8, 20), [255, 0, 0, 128]);
  // Overlap pixel (10, 20): Fill (0,0,255)@0.5 then Stroke (255,0,0)@0.5 over Fill:
  // outA = 0.5 + 0.5*0.5 = 0.75 -> 191
  // outR = (255*0.5 + 0*0.25) / 0.75 = 170
  // outB = (0*0.5 + 255*0.25) / 0.75 = 85
  assert.deepEqual(getPixel(drawTransparent, W, 10, 20), [170, 0, 85, 191]);

  // Test 2: Semi-transparent fill over semi-transparent background (exact premultiplied Porter-Duff)
  const drawSemi = createRgbaBuffer(W, H, [0, 200, 0, 128]); // dstA = 128/255
  applyShapeToLayerBuffers({
    drawingData: drawSemi,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 10, y: 10, width: 10, height: 10 },
    paintMode: SHAPE_PAINT_MODES.FILL,
    fillColor: '#C80000', // (200, 0, 0)
    opacity: 0.5,
  });
  const dstA = 128 / 255;
  const outA = 0.5 + dstA * 0.5;
  const expR = Math.round((200 * 0.5) / outA);
  const expG = Math.round((200 * dstA * 0.5) / outA);
  const expA = Math.round(outA * 255);
  assert.deepEqual(getPixel(drawSemi, W, 15, 15), [expR, expG, 0, expA]);

  // Test 3: opacity === 0 leaves buffers completely untouched
  const drawZero = createRgbaBuffer(W, H, [11, 22, 33, 255]);
  const snapZero = new Uint8ClampedArray(drawZero);
  const maskZero = new SemanticMaskBuffer(W, H);
  const resZero = applyShapeToLayerBuffers({
    drawingData: drawZero,
    semanticMask: maskZero,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 5, y: 5, width: 20, height: 20 },
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#FFFFFF',
    strokeColor: '#000000',
    strokeWidth: 4,
    opacity: 0,
    maskIndex: 4,
  });
  assert.equal(resZero.changed, false);
  assert.equal(resZero.reason, 'zero_opacity');
  assertBuffersEqual(drawZero, snapZero, 'opacity=0 must not touch RGBA');
  assert.equal(maskZero.hasAnyAssigned(), false, 'opacity=0 must not touch semanticMask');

  // Test 4: Dirty-rect buffer mode produces byte-identical result to full-canvas mode
  const fullBuf = createRgbaBuffer(W, H, [40, 50, 60, 200]);
  const fullMask = new SemanticMaskBuffer(W, H);
  const raster = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.ELLIPSE,
    bounds: { x: 8, y: 10, width: 22, height: 18 },
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    strokeWidth: 4,
  });
  const rectBuf = readRgbaRect(fullBuf, W, raster.bounds);
  const rectMask = new SemanticMaskBuffer(W, H);

  applyShapeToLayerBuffers({
    drawingData: fullBuf,
    semanticMask: fullMask,
    width: W,
    height: H,
    raster,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#33AAFF',
    strokeColor: '#221100',
    strokeWidth: 4,
    opacity: 0.75,
    maskIndex: 6,
  });

  const rectApply = applyShapeToLayerBuffers({
    drawingData: rectBuf,
    semanticMask: rectMask,
    width: W,
    height: H,
    raster,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#33AAFF',
    strokeColor: '#221100',
    strokeWidth: 4,
    opacity: 0.75,
    maskIndex: 6,
  });

  const fullSlice = readRgbaRect(fullBuf, W, raster.bounds);
  assertBuffersEqual(rectBuf, fullSlice, 'Dirty-rect buffer mode must match full-canvas mode');
  assertBuffersEqual(rectMask.data, fullMask.data, 'Dirty-rect semanticMask must match full-canvas mode');
  assert.deepEqual(rectApply.dirtyRect, raster.bounds);
});

// =============================================================================
// 9. Single Atomic 1-Step Undo/Redo, Layer Isolation, & Zoom/Pan Alignment
// =============================================================================

test('Fill + Stroke commits as 1 atomic Undo/Redo step restoring both RGBA and semanticMask without touching other layers', () => {
  const W = 64;
  const H = 64;
  const history = new HistoryManager();

  // Active layer 1 (with existing Wood background) + untouched layer 2
  const layer1Rgba = createRgbaBuffer(W, H, [139, 90, 43, 255]);
  const layer1Mask = new SemanticMaskBuffer(W, H);
  layer1Mask.data.fill(1);
  const initialL1Rgba = new Uint8ClampedArray(layer1Rgba);
  const initialL1Mask = layer1Mask.cloneData();

  const layer2Rgba = createRgbaBuffer(W, H, [20, 40, 80, 255]);
  const layer2Mask = new SemanticMaskBuffer(W, H);
  layer2Mask.data.fill(3);
  const initialL2Rgba = new Uint8ClampedArray(layer2Rgba);
  const initialL2Mask = layer2Mask.cloneData();

  // Draft via ShapeDraftSession
  const session = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    fillColor: '#2299DD',
    strokeColor: '#111111',
    strokeWidth: 4,
    opacity: 0.85,
    maskIndex: 2,
  });
  session.pointerDown({ x: 16, y: 16 });
  session.pointerMove({ x: 48, y: 44 });
  const commit = session.pointerUp({ x: 48, y: 44 });
  assert.equal(commit.committed, true);

  // Rasterize first to snapshot exact dirty rect BEFORE mutation, then apply atomically
  const raster = rasterizeShapeMask({
    geometry: commit.geometry,
    width: W,
    height: H,
    paintMode: commit.style.paintMode,
    strokeWidth: commit.style.strokeWidth,
  });
  const rect = raster.bounds;
  const beforeRgbaPatch = readRgbaRect(layer1Rgba, W, rect);
  const beforeMaskPatch = layer1Mask.readRect(rect);

  const applyRes = applyShapeToLayerBuffers({
    drawingData: layer1Rgba,
    semanticMask: layer1Mask,
    width: W,
    height: H,
    raster,
    paintMode: commit.style.paintMode,
    fillColor: commit.style.fillColor,
    strokeColor: commit.style.strokeColor,
    strokeWidth: commit.style.strokeWidth,
    opacity: commit.style.opacity,
    maskIndex: commit.style.maskIndex,
  });
  assert.equal(applyRes.changed, true);

  const afterRgbaPatch = readRgbaRect(layer1Rgba, W, rect);
  const afterMaskPatch = layer1Mask.readRect(rect);
  const committedL1Rgba = new Uint8ClampedArray(layer1Rgba);
  const committedL1Mask = layer1Mask.cloneData();

  history.push(
    createPixelPatchCommand({
      type: 'shape',
      label: 'Shape (Rect)',
      layerId: 'layer_1',
      rect,
      beforeData: beforeRgbaPatch,
      afterData: afterRgbaPatch,
      applyPatch: (_id, patch, patchRect) => {
        writeRgbaRect(layer1Rgba, W, patchRect, patch);
      },
      onUndoExtra: () => layer1Mask.writeRect(rect, beforeMaskPatch),
      onRedoExtra: () => layer1Mask.writeRect(rect, afterMaskPatch),
    })
  );

  // Only 1 history entry for BOTH fill and stroke!
  assert.equal(history.undoCount, 1);

  // 1 Undo restores BOTH fill & stroke RGBA AND semanticMask byte-for-byte
  history.undo();
  assertBuffersEqual(layer1Rgba, initialL1Rgba, '1-step undo must restore RGBA byte-for-byte');
  assertBuffersEqual(layer1Mask.data, initialL1Mask, '1-step undo must restore semanticMask byte-for-byte');
  assert.equal(history.undoCount, 0);
  assert.equal(history.redoCount, 1);

  // 1 Redo restores BOTH fill & stroke RGBA AND semanticMask byte-for-byte
  history.redo();
  assertBuffersEqual(layer1Rgba, committedL1Rgba, '1-step redo must reapply RGBA byte-for-byte');
  assertBuffersEqual(layer1Mask.data, committedL1Mask, '1-step redo must reapply semanticMask byte-for-byte');

  // Other layer remained 100% untouched throughout
  assertBuffersEqual(layer2Rgba, initialL2Rgba, 'Other layer RGBA must stay untouched');
  assertBuffersEqual(layer2Mask.data, initialL2Mask, 'Other layer semanticMask must stay untouched');
});

test('Zoomed and panned screen-to-canvas draft coordinates match committed rasterized pixel bounds exactly', () => {
  const W = 128;
  const H = 128;
  const rect = { left: 40, top: 60 };
  let viewport = createViewportState({
    canvasWidth: W,
    canvasHeight: H,
    viewportWidth: 800,
    viewportHeight: 600,
    dpr: 2,
  });
  viewport = zoomAtPoint(viewport, 2.75, 320, 240);
  viewport = panViewport(viewport, -73.5, 41.25);

  const expectedStart = { x: 24, y: 30 };
  const expectedEnd = { x: 88, y: 94 };
  const screenStart = canvasToScreen(expectedStart.x, expectedStart.y, rect, viewport);
  const screenEnd = canvasToScreen(expectedEnd.x, expectedEnd.y, rect, viewport);

  const canvasStart = screenToCanvas(screenStart.clientX, screenStart.clientY, rect, viewport);
  const canvasEnd = screenToCanvas(screenEnd.clientX, screenEnd.clientY, rect, viewport);

  const session = new ShapeDraftSession({
    shapeType: SHAPE_TYPES.RECT,
    paintMode: SHAPE_PAINT_MODES.FILL,
    fillColor: '#2B6CB0',
    opacity: 1.0,
    maskIndex: 1,
  });
  session.pointerDown(canvasStart);
  const preview = session.pointerMove(canvasEnd).preview;
  const commit = session.pointerUp(canvasEnd);

  assert.equal(commit.committed, true);
  assert.ok(Math.abs(preview.bounds.x - expectedStart.x) < 1e-9);
  assert.ok(Math.abs(preview.bounds.y - expectedStart.y) < 1e-9);
  assert.ok(Math.abs(preview.bounds.width - (expectedEnd.x - expectedStart.x)) < 1e-9);
  assert.ok(Math.abs(preview.bounds.height - (expectedEnd.y - expectedStart.y)) < 1e-9);

  const raster = rasterizeShapeMask({
    geometry: commit.geometry,
    width: W,
    height: H,
    paintMode: SHAPE_PAINT_MODES.FILL,
  });
  assert.deepEqual(raster.bounds, { x: 24, y: 30, width: 64, height: 64 });
  assert.equal(raster.fillCount, 64 * 64);
});

// =============================================================================
// 10. Concave Polygon Stroke Modes, Polygon Thickness, Error Guards, & Large Canvas
// =============================================================================

test('Concave C-shape polygon stroke-only & fill_stroke preserve interior/bay isolation and exact edge thickness', () => {
  const W = 80;
  const H = 80;
  const cVertices = [
    { x: 10, y: 10 },
    { x: 70, y: 10 },
    { x: 70, y: 26 },
    { x: 30, y: 26 },
    { x: 30, y: 54 },
    { x: 70, y: 54 },
    { x: 70, y: 70 },
    { x: 10, y: 70 },
  ];

  // Stroke-only on pre-filled Wood background: BOTH C interior AND central concave bay stay Wood (1)
  const draw = createRgbaBuffer(W, H, [139, 90, 43, 255]);
  const mask = new SemanticMaskBuffer(W, H);
  mask.data.fill(1);
  const res = applyShapeToLayerBuffers({
    drawingData: draw,
    semanticMask: mask,
    width: W,
    height: H,
    shapeType: SHAPE_TYPES.POLYGON,
    vertices: cVertices,
    paintMode: SHAPE_PAINT_MODES.STROKE,
    strokeColor: '#112233',
    strokeWidth: 4,
    opacity: 1.0,
    maskIndex: 2,
  });
  assert.equal(res.changed, true);
  assert.equal(res.fillCount, 0);
  assert.ok(res.strokeCount > 0);
  // Spine interior (20, 40) stays Wood
  assert.deepEqual(getPixel(draw, W, 20, 40), [139, 90, 43, 255]);
  assert.equal(mask.get(20, 40), 1);
  // Central concave bay (50, 40) stays Wood
  assert.deepEqual(getPixel(draw, W, 50, 40), [139, 90, 43, 255]);
  assert.equal(mask.get(50, 40), 1);
  // Top edge (40, 10) is stroked with Metal
  assert.deepEqual(getPixel(draw, W, 40, 10), [0x11, 0x22, 0x33, 255]);
  assert.equal(mask.get(40, 10), 2);
  // Inner bay vertical edge (30, 40) is stroked with Metal
  assert.deepEqual(getPixel(draw, W, 30, 40), [0x11, 0x22, 0x33, 255]);
  assert.equal(mask.get(30, 40), 2);

  // Verify exact horizontal edge thickness for polygon strokeWidth = 1, 2, 3, 4
  const sqPoly = [
    { x: 20, y: 20 },
    { x: 60, y: 20 },
    { x: 60, y: 60 },
    { x: 20, y: 60 },
  ];
  for (const sw of [1, 2, 3, 4]) {
    const r = rasterizeShapeMask({
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: sqPoly,
      width: W,
      height: H,
      paintMode: SHAPE_PAINT_MODES.STROKE,
      strokeWidth: sw,
    });
    let topThickness = 0;
    for (let y = 10; y < 30; y += 1) {
      if (r.strokeMask[y * W + 40]) topThickness += 1;
    }
    assert.equal(topThickness, sw, `Polygon horizontal edge stroke thickness must equal ${sw}`);
  }
});

test('Invalid inputs, dimension mismatches, and large 1024x1024 canvas small-shape bounds behave safely', () => {
  // Invalid dimensions
  assert.equal(rasterizeShapeMask({ width: 0, height: 64 }).reason, 'invalid_input');
  assert.equal(
    applyShapeToLayerBuffers({ drawingData: null, width: 64, height: 64 }).reason,
    'invalid_input'
  );

  // Degenerate rect & insufficient polygon vertices
  assert.equal(
    rasterizeShapeMask({
      shapeType: SHAPE_TYPES.RECT,
      bounds: { x: 10, y: 10, width: 0.5, height: 20 },
      width: 64,
      height: 64,
    }).reason,
    'degenerate_shape'
  );
  assert.equal(
    rasterizeShapeMask({
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: [
        { x: 10, y: 10 },
        { x: 30, y: 30 },
      ],
      width: 64,
      height: 64,
    }).reason,
    'insufficient_vertices'
  );

  // Mismatched regionMaskData / semanticMaskData lengths throw RangeError
  assert.throws(
    () =>
      rasterizeShapeMask({
        shapeType: SHAPE_TYPES.RECT,
        bounds: { x: 5, y: 5, width: 10, height: 10 },
        width: 32,
        height: 32,
        regionMaskData: new Uint8ClampedArray(16),
      }),
    RangeError
  );
  assert.throws(
    () =>
      applyShapeToLayerBuffers({
        drawingData: createRgbaBuffer(32, 32),
        semanticMaskData: new Uint16Array(16),
        width: 32,
        height: 32,
        shapeType: SHAPE_TYPES.RECT,
        bounds: { x: 5, y: 5, width: 10, height: 10 },
      }),
    RangeError
  );

  // Large 1024x1024 canvas small shape executes accurately and cleanly
  const big = rasterizeShapeMask({
    shapeType: SHAPE_TYPES.RECT,
    bounds: { x: 500, y: 500, width: 20, height: 30 },
    width: 1024,
    height: 1024,
    paintMode: SHAPE_PAINT_MODES.FILL_STROKE,
    strokeWidth: 4,
  });
  assert.equal(big.fillCount, 600);
  assert.deepEqual(big.bounds, { x: 498, y: 498, width: 24, height: 34 });
});
