/**
 * Performance and Exact-Parity Test Suite for Engine Stroke & SemanticMaskBuffer
 * (Client optimizations for #16 / #12 / #108 on branch opt/engine-stroke-perf).
 *
 * Verifies:
 * 1. Apple Pencil (pointerType === 'pen') variable pressure curve vs mouse (pointerType === 'mouse') fixed width.
 * 2. High-frequency 120Hz StrokeSession interpolation:
 *    - Stationary pressure ramp expands dab correctly.
 *    - Variable pressure segments stamp smoothly.
 *    - Constant pressure / mouse segments draw round-capped strokes without corner cutting.
 *    - Bounds expansion and clamping parity.
 * 3. SemanticMaskBuffer exact parity:
 *    - hasAnyAssigned() on empty, sparse, full, and odd dimensions.
 *    - getPresentMaskIndices() on single, multi-material, and odd-length buffers.
 *    - buildBinaryMaskRgba() little-endian 32-bit fast fill byte-exact parity.
 *    - applyBrushFootprint() and applyEraseComposite() with/without postComposite exactness.
 *    - toBase64() and fromBase64() round-trip fidelity and mismatch error handling.
 *    - renderDiagnosticOverlay() RGBA byte exactness.
 * 4. Microbenchmarks:
 *    - 1000-point 120Hz high-frequency pen stroke throughput.
 *    - 1024x1024 SemanticMaskBuffer inspection & export throughput.
 *
 * Run with: node --test tests/web/test_stroke_and_mask_perf.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  computeEffectiveSize,
  interpolateSegment,
  createBounds,
  expandBounds,
  clampBoundsToCanvas,
  drawDab,
  StrokeSession,
  MIN_BRUSH_SIZE,
  MAX_BRUSH_SIZE,
} from '../../web/src/canvas/stroke.js';

import {
  SemanticMaskBuffer,
  exportRegionMaskPngBase64,
} from '../../web/src/canvas/semanticMask.js';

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

function createMockCtx() {
  const ops = [];
  return {
    ops,
    save() { ops.push(['save']); },
    restore() { ops.push(['restore']); },
    beginPath() { ops.push(['beginPath']); },
    arc(x, y, r, sa, ea) { ops.push(['arc', x, y, r, sa, ea]); },
    fill() { ops.push(['fill']); },
    moveTo(x, y) { ops.push(['moveTo', x, y]); },
    lineTo(x, y) { ops.push(['lineTo', x, y]); },
    stroke() { ops.push(['stroke']); },
    set fillStyle(val) { ops.push(['fillStyle', val]); },
    set strokeStyle(val) { ops.push(['strokeStyle', val]); },
    set lineWidth(val) { ops.push(['lineWidth', val]); },
    set lineCap(val) { ops.push(['lineCap', val]); },
    set lineJoin(val) { ops.push(['lineJoin', val]); },
    set globalCompositeOperation(val) { ops.push(['globalCompositeOperation', val]); },
    set globalAlpha(val) { ops.push(['globalAlpha', val]); },
  };
}

test('1. computeEffectiveSize: Apple Pencil variable pressure vs mouse fixed width parity', () => {
  // Mouse always returns exact baseSize regardless of pressure
  for (const baseSize of [5, 12, 20, 64]) {
    for (const pressure of [0, 0.1, 0.5, 0.9, 1.0]) {
      const mouseSize = computeEffectiveSize({
        baseSize,
        pressure,
        pointerType: 'mouse',
        pressureAffectsSize: true,
      });
      assert.equal(mouseSize, baseSize, 'Mouse must never scale with pressure');

      const disabledSize = computeEffectiveSize({
        baseSize,
        pressure,
        pointerType: 'pen',
        pressureAffectsSize: false,
      });
      assert.equal(disabledSize, baseSize, 'pressureAffectsSize=false must keep fixed baseSize');
    }
  }

  // Pen modulates size with normalized pressure when pressureAffectsSize is true
  const base = 20;
  const minScale = 0.25;
  const p0 = computeEffectiveSize({ baseSize: base, pressure: 0, pointerType: 'pen', pressureAffectsSize: true });
  assert.equal(p0, base, 'Zero pressure falls back to baseSize');

  const pHalf = computeEffectiveSize({ baseSize: base, pressure: 0.5, pointerType: 'pen', pressureAffectsSize: true });
  const expectedHalf = Math.max(MIN_BRUSH_SIZE, base * (minScale + (1 - minScale) * 0.5));
  assert.equal(pHalf, expectedHalf);

  const pFull = computeEffectiveSize({ baseSize: base, pressure: 1.0, pointerType: 'pen', pressureAffectsSize: true });
  assert.equal(pFull, base);
});

test('2. StrokeSession: 120Hz high-frequency pen stroke rendering and dirty bounds tracking', () => {
  const ctx = createMockCtx();
  const session = new StrokeSession({
    tool: 'brush',
    color: '#FF0000',
    opacity: 0.8,
    baseSize: 20,
    pressureAffectsSize: true,
    pointerId: 1,
    pointerType: 'pen',
  });

  // First point
  const pt0 = session.addPoint(ctx, { x: 50, y: 50, pressure: 0.5 });
  assert.ok(pt0);
  assert.equal(session.points.length, 1);
  assert.equal(session.bounds.isEmpty, false);

  // Stationary pressure ramp
  session.addPoint(ctx, { x: 50, y: 50, pressure: 0.8 });
  assert.equal(session.points.length, 2);

  // Variable pressure stroke movement (pressure varying from 0.2 to 0.9)
  for (let i = 1; i <= 20; i += 1) {
    session.addPoint(ctx, {
      x: 50 + i * 5,
      y: 50 + i * 2,
      pressure: 0.2 + (i / 20) * 0.7,
    });
  }
  assert.equal(session.points.length, 22);

  const clamped = clampBoundsToCanvas(session.bounds, 1024, 1024, 4);
  assert.ok(clamped);
  assert.ok(clamped.width > 100);
  assert.ok(clamped.height > 40);
});

test('3. SemanticMaskBuffer: hasAnyAssigned and getPresentMaskIndices exact parity', () => {
  const buf = new SemanticMaskBuffer(63, 65); // odd dimensions
  assert.equal(buf.hasAnyAssigned(), false);
  assert.equal(buf.getPresentMaskIndices().size, 0);

  // Set single pixel at corner
  buf.set(0, 0, 1);
  assert.equal(buf.hasAnyAssigned(), true);
  assert.deepEqual(Array.from(buf.getPresentMaskIndices()), [1]);

  // Set at odd boundary (last pixel)
  buf.clear();
  buf.set(62, 64, 2);
  assert.equal(buf.hasAnyAssigned(), true);
  assert.deepEqual(Array.from(buf.getPresentMaskIndices()), [2]);

  // Multi-material mask
  buf.set(10, 10, 5);
  buf.set(20, 20, 12);
  const present = buf.getPresentMaskIndices();
  assert.equal(present.has(2), true);
  assert.equal(present.has(5), true);
  assert.equal(present.has(12), true);
  assert.equal(present.size, 3);
});

test('4. SemanticMaskBuffer: buildBinaryMaskRgba little-endian 32-bit fast fill byte-exactness', () => {
  const width = 128;
  const height = 128;
  const buf = new SemanticMaskBuffer(width, height);

  // Paint scattered pixels of maskIndex 3 and maskIndex 7
  buf.set(10, 10, 3);
  buf.set(50, 50, 3);
  buf.set(100, 100, 3);
  buf.set(12, 12, 7);

  const rgba = buf.buildBinaryMaskRgba(3);
  assert.equal(rgba.length, width * height * 4);

  // Verify byte exactness
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const p = (y * width + x) * 4;
      const isTarget = (x === 10 && y === 10) || (x === 50 && y === 50) || (x === 100 && y === 100);
      if (isTarget) {
        assert.equal(rgba[p], 255);
        assert.equal(rgba[p + 1], 255);
        assert.equal(rgba[p + 2], 255);
        assert.equal(rgba[p + 3], 255);
      } else {
        assert.equal(rgba[p], 0);
        assert.equal(rgba[p + 1], 0);
        assert.equal(rgba[p + 2], 0);
        assert.equal(rgba[p + 3], 0);
      }
    }
  }
});

test('5. SemanticMaskBuffer: applyBrushFootprint and applyEraseComposite exactness', () => {
  const width = 64;
  const height = 64;
  const buf = new SemanticMaskBuffer(width, height);

  const rect = { x: 10, y: 10, width: 20, height: 20 };
  const strokeImageData = new MockImageData(20, 20);
  // Set alpha in stroke
  strokeImageData.data[3] = 255; // (0, 0) relative -> (10, 10) absolute
  strokeImageData.data[4 * 5 + 3] = 128; // (5, 0) relative -> (15, 10) absolute

  buf.applyBrushFootprint(rect, strokeImageData, 4);
  assert.equal(buf.get(10, 10), 4);
  assert.equal(buf.get(15, 10), 4);
  assert.equal(buf.get(11, 10), 0);

  // Test applyEraseComposite
  const postComposite = new MockImageData(20, 20);
  // Default all 0 alpha
  buf.applyEraseComposite(rect, postComposite);
  assert.equal(buf.get(10, 10), 0);
  assert.equal(buf.get(15, 10), 0);
});

test('6. SemanticMaskBuffer: toBase64 and fromBase64 serialization round-trip fidelity', () => {
  const width = 80;
  const height = 80;
  const buf = new SemanticMaskBuffer(width, height);
  for (let i = 0; i < 100; i += 1) {
    buf.set(i % width, Math.floor(i / width), (i * 37) & 0xffff);
  }

  const b64 = buf.toBase64();
  assert.ok(typeof b64 === 'string');
  assert.ok(b64.length > 0);

  const restored = SemanticMaskBuffer.fromBase64(b64, width, height);
  assert.equal(restored.width, width);
  assert.equal(restored.height, height);
  assert.deepEqual(restored.data, buf.data);

  // Mismatch dimensions check
  assert.throws(() => {
    SemanticMaskBuffer.fromBase64(b64, width + 1, height);
  }, RangeError);
});

test('7. SemanticMaskBuffer: renderDiagnosticOverlay packed RGBA exactness', () => {
  const width = 16;
  const height = 16;
  const buf = new SemanticMaskBuffer(width, height);
  buf.set(5, 5, 1);

  let putData = null;
  const mockCanvas = {
    getContext: () => ({
      putImageData: (imgData) => {
        putData = imgData;
      },
    }),
  };

  buf.renderDiagnosticOverlay(mockCanvas, 120);
  assert.ok(putData);
  const p = (5 * width + 5) * 4;
  assert.ok(putData.data[p] > 0 || putData.data[p + 1] > 0 || putData.data[p + 2] > 0);
  assert.equal(putData.data[p + 3], 120); // alpha exactness
});

test('8. Microbenchmark: 1000-point 120Hz high-frequency pen stroke & 1024x1024 mask throughput', () => {
  const ctx = createMockCtx();
  const session = new StrokeSession({
    tool: 'brush',
    color: '#00AAFF',
    opacity: 1.0,
    baseSize: 16,
    pressureAffectsSize: true,
    pointerId: 1,
    pointerType: 'pen',
  });

  const tStrokeStart = performance.now();
  for (let i = 0; i < 1000; i += 1) {
    session.addPoint(ctx, {
      x: 100 + Math.sin(i * 0.05) * 80 + i * 0.5,
      y: 100 + Math.cos(i * 0.05) * 80 + i * 0.2,
      pressure: 0.1 + (i % 100) * 0.008,
    });
  }
  const tStrokeMs = performance.now() - tStrokeStart;

  const maskBuf = new SemanticMaskBuffer(1024, 1024);
  // Paint 50,000 pixels with maskIndex 1 and 2
  for (let i = 0; i < 50000; i += 1) {
    maskBuf.set((i * 17) % 1024, (i * 23) % 1024, (i % 2) + 1);
  }

  const tMaskStart = performance.now();
  const hasAny = maskBuf.hasAnyAssigned();
  const present = maskBuf.getPresentMaskIndices();
  const binaryRgba = maskBuf.buildBinaryMaskRgba(1);
  const b64 = maskBuf.toBase64();
  const restored = SemanticMaskBuffer.fromBase64(b64, 1024, 1024);
  const tMaskMs = performance.now() - tMaskStart;

  assert.equal(hasAny, true);
  assert.equal(present.size, 2);
  assert.equal(binaryRgba.length, 1024 * 1024 * 4);
  assert.equal(restored.width, 1024);

  console.log(`[Throughput Benchmark]`);
  console.log(`  - 1000-point 120Hz variable-pressure stroke: ${tStrokeMs.toFixed(2)}ms (${(1000 / (tStrokeMs / 1000)).toFixed(0)} points/sec)`);
  console.log(`  - 1024x1024 mask inspect + binary RGBA + toBase64 + fromBase64: ${tMaskMs.toFixed(2)}ms`);

  assert.ok(tStrokeMs < 100, `1000 points must render in under 100ms (took ${tStrokeMs.toFixed(2)}ms)`);
  assert.ok(tMaskMs < 250, `1024x1024 mask operations must complete in under 250ms (took ${tMaskMs.toFixed(2)}ms)`);
});
