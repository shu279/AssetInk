/**
 * In-browser ES Module test suite for AssetInk Issue #3.
 *
 * Verifies:
 * 1. Coordinate transforms across zoom, pan, bounding rect offset, resize, and DPR changes.
 * 2. Pressure fallback and stroke interpolation math.
 * 3. Transparent canvas creation and raw Base64 8-bit RGBA PNG export (IHDR verification).
 * 4. Smooth continuous brush strokes (color, size, opacity) & pixel-accurate eraser.
 * 5. PointerEvent support: pen + getCoalescedEvents, Sidecar-as-mouse, constant pressure 0/0.5,
 *    and PointerDiagnosticsTracker telemetry.
 * 6. Pen-tip alignment under zoom + pan + viewport resize + DPR transitions without altering image size.
 * 7. Stroke interruption resilience (pointercancel, lostpointercapture, window blur, Sidecar disconnect).
 * 8. Exact pixel-for-pixel Undo/Redo (2 strokes -> erase 1 -> undo x3 -> redo x3).
 * 9. Extension hooks for #5/#6/#10 (atomic stroke commit hook + API payload export).
 */

import {
  createViewportState,
  screenToCanvas,
  canvasToScreen,
  zoomAtPoint,
  panViewport,
  resizeViewport,
  getDisplayBackingSize,
  validateCanvasDimensions,
} from '../src/canvas/coordinates.js';
import { computeEffectiveSize, interpolateSegment, clampBoundsToCanvas, createBounds, expandBounds } from '../src/canvas/stroke.js';
import { HistoryManager } from '../src/canvas/history.js';
import { PointerDiagnosticsTracker } from '../src/canvas/diagnostics.js';
import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { registerLayerTests } from './layers.test.js';
import { registerMaterialTests } from './materials.test.js';
import {
  makePointerEvent,
  installPointerCaptureMock,
  enqueueTestSuite,
} from './pointerTestHelper.js';

function assert(condition, message) {
  if (!condition) {
    throw new Error(message || 'Assertion failed');
  }
}

function assertEqual(actual, expected, message) {
  if (actual !== expected) {
    throw new Error(`${message || 'assertEqual'}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}

function assertNear(actual, expected, epsilon = 1e-6, message = 'assertNear') {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > epsilon) {
    throw new Error(`${message}: expected ${expected} (+/- ${epsilon}), got ${actual}`);
  }
}

function assertImageDataEqual(actual, expected, message = 'ImageData mismatch') {
  assertEqual(actual.width, expected.width, `${message} (width)`);
  assertEqual(actual.height, expected.height, `${message} (height)`);
  assertEqual(actual.data.length, expected.data.length, `${message} (byte length)`);
  for (let i = 0; i < actual.data.length; i += 1) {
    if (actual.data[i] !== expected.data[i]) {
      const px = Math.floor(i / 4);
      const x = px % actual.width;
      const y = Math.floor(px / actual.width);
      const ch = ['R', 'G', 'B', 'A'][i % 4];
      throw new Error(
        `${message} at (${x}, ${y}) channel ${ch}: expected ${expected.data[i]}, got ${actual.data[i]}`
      );
    }
  }
}

function cloneImageData(img) {
  return new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
}

function getPixel(img, x, y) {
  const idx = (y * img.width + x) * 4;
  return [img.data[idx], img.data[idx + 1], img.data[idx + 2], img.data[idx + 3]];
}

function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

function readUint32BE(bytes, offset) {
  return (
    ((bytes[offset] << 24) >>> 0) +
    (bytes[offset + 1] << 16) +
    (bytes[offset + 2] << 8) +
    bytes[offset + 3]
  );
}

function createTestEngine({ width = 160, height = 160, viewportWidth = 400, viewportHeight = 320, initialDpr = 2 } = {}) {
  const sandbox = document.getElementById('test-sandbox');
  const vpEl = document.createElement('div');
  vpEl.style.width = `${viewportWidth}px`;
  vpEl.style.height = `${viewportHeight}px`;
  vpEl.style.position = 'relative';

  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.width = '100%';
  displayCanvas.style.height = '100%';
  vpEl.appendChild(displayCanvas);
  sandbox.appendChild(vpEl);

  let currentDpr = initialDpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => currentDpr,
  });

  return {
    engine,
    vpEl,
    displayCanvas,
    setDpr(nextDpr) {
      currentDpr = nextDpr;
    },
    cleanup() {
      engine.destroy();
      vpEl.remove();
    },
  };
}

function dispatchStroke(engine, points, options = {}) {
  const {
    pointerId = 1,
    pointerType = 'pen',
    pressure = 0.5,
    tiltX = 0,
    tiltY = 0,
    interrupt = null, // null | 'pointercancel' | 'lostpointercapture' | 'blur'
  } = options;

  assert(points.length >= 1, 'dispatchStroke requires at least one canvas point');
  const startScreen = engine.canvasToScreen(points[0].x, points[0].y);
  engine.displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', {
      clientX: startScreen.clientX,
      clientY: startScreen.clientY,
      pointerId,
      pointerType,
      pressure: points[0].pressure ?? pressure,
      tiltX: points[0].tiltX ?? tiltX,
      tiltY: points[0].tiltY ?? tiltY,
      button: 0,
      buttons: 1,
    })
  );

  for (let i = 1; i < points.length; i += 1) {
    const p = points[i];
    const scr = engine.canvasToScreen(p.x, p.y);
    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: scr.clientX,
        clientY: scr.clientY,
        pointerId,
        pointerType,
        pressure: p.pressure ?? pressure,
        tiltX: p.tiltX ?? tiltX,
        tiltY: p.tiltY ?? tiltY,
        button: 0,
        buttons: 1,
      })
    );
  }

  const last = points[points.length - 1];
  const lastScr = engine.canvasToScreen(last.x, last.y);

  if (interrupt === 'pointercancel') {
    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointercancel', {
        clientX: lastScr.clientX,
        clientY: lastScr.clientY,
        pointerId,
        pointerType,
        pressure: 0,
        buttons: 0,
      })
    );
  } else if (interrupt === 'lostpointercapture') {
    engine.displayCanvas.dispatchEvent(
      makePointerEvent('lostpointercapture', {
        clientX: lastScr.clientX,
        clientY: lastScr.clientY,
        pointerId,
        pointerType,
        pressure: 0,
        buttons: 0,
      })
    );
  } else if (interrupt === 'blur') {
    window.dispatchEvent(new Event('blur'));
  } else {
    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', {
        clientX: lastScr.clientX,
        clientY: lastScr.clientY,
        pointerId,
        pointerType,
        pressure: 0,
        button: 0,
        buttons: 0,
      })
    );
  }
}

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

test('1. Coordinate transforms round-trip accurately across zoom, pan, rect offset, and DPR', () => {
  const rect = { left: 74, top: 52 };
  let vp = createViewportState({
    canvasWidth: 1024,
    canvasHeight: 768,
    viewportWidth: 900,
    viewportHeight: 640,
    dpr: 2,
    zoom: 1.5,
    panX: 80,
    panY: -40,
  });

  // Top-left origin check
  const originScreen = canvasToScreen(0, 0, rect, vp);
  assertNear(originScreen.clientX, 74 + 80, 1e-9, 'origin clientX');
  assertNear(originScreen.clientY, 52 - 40, 1e-9, 'origin clientY');

  // Round-trip at arbitrary canvas coordinates
  for (const [cx, cy] of [
    [0, 0],
    [0.5, 0.5],
    [512.25, 384.75],
    [1023.9, 767.9],
  ]) {
    const scr = canvasToScreen(cx, cy, rect, vp);
    const back = screenToCanvas(scr.clientX, scr.clientY, rect, vp);
    assertNear(back.x, cx, 1e-9, `round-trip x (${cx})`);
    assertNear(back.y, cy, 1e-9, `round-trip y (${cy})`);
    assertEqual(back.pixelX, Math.floor(cx), 'pixelX floor');
    assertEqual(back.pixelY, Math.floor(cy), 'pixelY floor');
    assert(back.inBounds, 'point should be inBounds');
  }

  // Zoom anchored at cursor keeps exact canvas coordinate under anchor
  const anchorX = 310;
  const anchorY = 220;
  const before = screenToCanvas(anchorX + rect.left, anchorY + rect.top, rect, vp);
  vp = zoomAtPoint(vp, 2.5, anchorX, anchorY);
  const after = screenToCanvas(anchorX + rect.left, anchorY + rect.top, rect, vp);
  assertNear(after.x, before.x, 1e-9, 'anchored zoom x');
  assertNear(after.y, before.y, 1e-9, 'anchored zoom y');

  // Pan + Resize + DPR change (Mac Retina 2 -> iPad Sidecar 1 -> 2) never alters image size
  vp = panViewport(vp, -35, 22);
  vp = resizeViewport(vp, 1180, 820, 1);
  assertEqual(vp.canvasWidth, 1024, 'canvasWidth invariant on resize/DPR change');
  assertEqual(vp.canvasHeight, 768, 'canvasHeight invariant on resize/DPR change');
  assertEqual(getDisplayBackingSize(vp).width, 1180, 'backing width at DPR 1');

  vp = resizeViewport(vp, 1180, 820, 2);
  assertEqual(getDisplayBackingSize(vp).width, 2360, 'backing width at DPR 2');

  const checkPt = canvasToScreen(400, 300, rect, vp);
  const backPt = screenToCanvas(checkPt.clientX, checkPt.clientY, rect, vp);
  assertNear(backPt.x, 400, 1e-9, 'post-DPR round-trip x');
  assertNear(backPt.y, 300, 1e-9, 'post-DPR round-trip y');

  // Validation checks
  let threw = false;
  try {
    validateCanvasDimensions(32, 512);
  } catch {
    threw = true;
  }
  assert(threw, 'validateCanvasDimensions must reject width < 64');
});

test('2. Pressure fallback & stroke interpolation handle mouse, constant/zero pressure, and pen', () => {
  // Default off: always exact chosen brush size regardless of pressure or pointerType
  assertEqual(
    computeEffectiveSize({ baseSize: 18, pressure: 0, pointerType: 'pen', pressureAffectsSize: false }),
    18
  );
  assertEqual(
    computeEffectiveSize({ baseSize: 18, pressure: 0.5, pointerType: 'mouse', pressureAffectsSize: false }),
    18
  );
  assertEqual(
    computeEffectiveSize({ baseSize: 18, pressure: NaN, pointerType: 'pen', pressureAffectsSize: false }),
    18
  );

  // Enabled: mouse and zero-pressure pen safely fall back to baseSize; active pen pressure modulates
  assertEqual(
    computeEffectiveSize({ baseSize: 20, pressure: 0.2, pointerType: 'mouse', pressureAffectsSize: true }),
    20,
    'mouse must not shrink when pressureAffectsSize is true'
  );
  assertEqual(
    computeEffectiveSize({ baseSize: 20, pressure: 0, pointerType: 'pen', pressureAffectsSize: true }),
    20,
    'zero pressure pen must fall back to baseSize'
  );
  const lightPen = computeEffectiveSize({ baseSize: 20, pressure: 0.2, pointerType: 'pen', pressureAffectsSize: true });
  const heavyPen = computeEffectiveSize({ baseSize: 20, pressure: 1.0, pointerType: 'pen', pressureAffectsSize: true });
  assert(lightPen < heavyPen && heavyPen === 20, `pen pressure should modulate smoothly (${lightPen} < ${heavyPen})`);

  // Segment interpolation continuity
  const pts = interpolateSegment({ x: 0, y: 0, size: 10 }, { x: 50, y: 0, size: 10 }, { spacingRatio: 0.2 });
  assert(pts.length >= 25, `expected dense interpolation >= 25, got ${pts.length}`);
  assertNear(pts[pts.length - 1].x, 50, 1e-9, 'interpolation reaches exact end');

  // Dirty bounds clamping
  const b = createBounds();
  expandBounds(b, 10, 10, 12);
  const rect = clampBoundsToCanvas(b, 100, 100, 4);
  assertEqual(rect.x, 0);
  assertEqual(rect.y, 0);
  assertEqual(rect.width, 20);
  assertEqual(rect.height, 20);
});

test('3. New transparent canvas has exact pixel size, all RGBA=(0,0,0,0), and valid raw-Base64 RGBA PNG export', () => {
  const ctx = createTestEngine({ width: 128, height: 96 });
  try {
    const { engine } = ctx;
    engine.newDocument(200, 150);

    assertEqual(engine.layerStore.width, 200, 'newDocument width');
    assertEqual(engine.layerStore.height, 150, 'newDocument height');
    assertEqual(engine.getState().activeEditRevision, 0, 'initial editRevision');

    const img = engine.getActiveLayerImageData();
    assertEqual(img.width, 200);
    assertEqual(img.height, 150);
    for (let i = 0; i < img.data.length; i += 1) {
      if (img.data[i] !== 0) {
        throw new Error(`Expected transparent pixel byte 0 at index ${i}, got ${img.data[i]}`);
      }
    }

    // Export raw Base64 PNG matching #4 contract (no data: prefix, exact 8-bit RGBA IHDR)
    const b64 = engine.exportActiveLayerPngBase64();
    assert(!b64.startsWith('data:'), 'export must be raw standard Base64 without data: URI prefix');
    const bytes = decodeBase64Bytes(b64);
    // PNG magic signature
    assertEqual(bytes[0], 0x89, 'PNG magic[0]');
    assertEqual(bytes[1], 0x50, 'PNG magic[1] P');
    assertEqual(bytes[2], 0x4e, 'PNG magic[2] N');
    assertEqual(bytes[3], 0x47, 'PNG magic[3] G');
    // IHDR width/height/bitDepth/colorType
    assertEqual(readUint32BE(bytes, 16), 200, 'PNG IHDR width');
    assertEqual(readUint32BE(bytes, 20), 150, 'PNG IHDR height');
    assertEqual(bytes[24], 8, 'PNG bit depth = 8');
    assertEqual(bytes[25], 6, 'PNG color type = 6 (RGBA)');
  } finally {
    ctx.cleanup();
  }
});

test('4. Continuous brush strokes (color, size, uniform opacity) & pixel-accurate eraser (destination-out)', () => {
  const ctx = createTestEngine({ width: 160, height: 140 });
  try {
    const { engine } = ctx;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#FF0000');
    engine.setBrushSize(16);
    engine.setBrushOpacity(1.0);

    // Opaque red horizontal stroke
    dispatchStroke(engine, [
      { x: 20, y: 40 },
      { x: 60, y: 40 },
      { x: 100, y: 40 },
      { x: 140, y: 40 },
    ]);

    let img = engine.getActiveLayerImageData();
    for (const x of [20, 50, 80, 110, 140]) {
      const [r, g, b, a] = getPixel(img, x, 40);
      assertEqual(r, 255, `red stroke R at x=${x}`);
      assertEqual(g, 0, `red stroke G at x=${x}`);
      assertEqual(b, 0, `red stroke B at x=${x}`);
      assertEqual(a, 255, `red stroke A at x=${x}`);
    }
    // Untouched background pixel remains completely transparent
    assertEqual(getPixel(img, 10, 10)[3], 0, 'unpainted background alpha');

    // Semi-transparent green stroke with many overlapping points: alpha must remain uniform (~50%)
    engine.setBrushColor('#00FF00');
    engine.setBrushSize(16);
    engine.setBrushOpacity(0.5);
    const semiPoints = [];
    for (let x = 20; x <= 140; x += 4) {
      semiPoints.push({ x, y: 95 });
    }
    dispatchStroke(engine, semiPoints);

    img = engine.getActiveLayerImageData();
    const [, gMid, , aMid] = getPixel(img, 80, 95);
    assert(gMid >= 250, `semi-transparent green G should stay bright, got ${gMid}`);
    assert(aMid >= 120 && aMid <= 136, `uniform 50% opacity expected ~128 without stamp stacking, got ${aMid}`);

    // Eraser cuts strictly through the center (x=80) without touching x=35 or x=125
    engine.setTool(TOOLS.ERASER);
    engine.setBrushSize(20);
    dispatchStroke(engine, [
      { x: 80, y: 15 },
      { x: 80, y: 70 },
      { x: 80, y: 125 },
    ]);

    img = engine.getActiveLayerImageData();
    const erasedRed = getPixel(img, 80, 40);
    assertEqual(erasedRed[3], 0, 'erased red pixel alpha must be 0');
    assertEqual(erasedRed[0], 0, 'erased red pixel R must be 0');
    assertEqual(getPixel(img, 80, 95)[3], 0, 'erased semi-transparent pixel alpha must be 0');

    // Non-erased regions remain untouched
    assertEqual(getPixel(img, 35, 40)[3], 255, 'left red stroke untouched');
    assertEqual(getPixel(img, 125, 40)[3], 255, 'right red stroke untouched');
    assert(getPixel(img, 35, 95)[3] >= 120, 'left semi-transparent stroke untouched');
  } finally {
    ctx.cleanup();
  }
});

test('5. PointerEvent pen + getCoalescedEvents + Sidecar-as-mouse + Diagnostics telemetry', () => {
  const ctx = createTestEngine({ width: 160, height: 160 });
  try {
    const { engine } = ctx;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#3B82F6');
    engine.setBrushSize(10);

    // Pen stroke with coalesced intermediate points and varying pressure/tilt
    const p0 = engine.canvasToScreen(20, 30);
    const pMid = engine.canvasToScreen(60, 70);
    const pEnd = engine.canvasToScreen(100, 30);

    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', {
        clientX: p0.clientX,
        clientY: p0.clientY,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.25,
        tiltX: -12,
        tiltY: 8,
      })
    );

    const coalescedList = [
      makePointerEvent('pointermove', {
        clientX: pMid.clientX,
        clientY: pMid.clientY,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.65,
        tiltX: 5,
        tiltY: 16,
      }),
      makePointerEvent('pointermove', {
        clientX: pEnd.clientX,
        clientY: pEnd.clientY,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.9,
        tiltX: 18,
        tiltY: 22,
      }),
    ];

    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: pEnd.clientX,
        clientY: pEnd.clientY,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.9,
        tiltX: 18,
        tiltY: 22,
        coalesced: coalescedList,
      })
    );

    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', {
        clientX: pEnd.clientX,
        clientY: pEnd.clientY,
        pointerId: 10,
        pointerType: 'pen',
        pressure: 0.9,
        tiltX: 18,
        tiltY: 22,
        buttons: 0,
      })
    );

    // Coalesced midpoint (60, 70) must be painted (proves getCoalescedEvents was consumed!)
    let img = engine.getActiveLayerImageData();
    assert(getPixel(img, 60, 70)[3] > 200, 'coalesced intermediate point (60, 70) must be drawn');

    // W3C-realistic mouse / Sidecar-as-mouse: pressure=0.5 on down/move, pressure=0 on pointerup
    dispatchStroke(
      engine,
      [
        { x: 20, y: 120, pressure: 0.5 },
        { x: 120, y: 120, pressure: 0.5 },
      ],
      { pointerId: 2, pointerType: 'mouse', pressure: 0.5 }
    );
    img = engine.getActiveLayerImageData();
    assertEqual(getPixel(img, 70, 120)[3], 255, 'mouse with constant pressure=0.5 must draw cleanly');

    // Verify Diagnostics telemetry: pointerup pressure=0 must NOT pollute mouse min..max or varies!
    const snap = engine.diagnostics.getSnapshot();
    assert(snap.pointerStats.pen, 'pen stats recorded');
    assert(snap.pointerStats.pen.pressure.varies, 'pen pressure variation detected');
    assert(snap.pointerStats.pen.tiltX.varies, 'pen tiltX variation detected');
    assert(snap.pointerStats.pen.tiltY.varies, 'pen tiltY variation detected');
    assertEqual(snap.pointerStats.pen.maxCoalesced, 2, 'coalesced count recorded');

    assert(snap.pointerStats.mouse, 'mouse stats recorded');
    assertNear(snap.pointerStats.mouse.pressure.min, 0.5, 1e-6, 'mouse pressure min stays 0.5');
    assertNear(snap.pointerStats.mouse.pressure.max, 0.5, 1e-6, 'mouse pressure max stays 0.5');
    assertEqual(snap.pointerStats.mouse.pressure.varies, false, 'W3C mouse (0.5 -> 0 up) flagged as non-varying');

    // Constant zero-pressure input also draws cleanly at chosen brush size
    dispatchStroke(
      engine,
      [
        { x: 20, y: 140, pressure: 0 },
        { x: 120, y: 140, pressure: 0 },
      ],
      { pointerId: 3, pointerType: 'touch', pressure: 0 }
    );
    img = engine.getActiveLayerImageData();
    assertEqual(getPixel(img, 70, 140)[3], 255, 'zero-pressure input must draw cleanly');

    const md = engine.diagnostics.formatMarkdownReport(engine.viewport);
    assert(md.includes('`pen`') && md.includes('`mouse`'), 'Markdown report includes pen and mouse rows');
  } finally {
    ctx.cleanup();
  }
});

test('5b. Pressure-size dual check (pressureAffectsSize=true): Chrome-style pen modulates width & Safari-style Sidecar mouse keeps fixed width', () => {
  const ctx = createTestEngine({ width: 160, height: 160 });
  try {
    const { engine } = ctx;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#2563EB');
    engine.setBrushSize(24);
    engine.setBrushOpacity(1.0);
    engine.setPressureAffectsSize(true);

    // (a) Chrome-style Apple Pencil pen input with varying pressure (0.1 -> 0.55 -> 1.0) & tilt
    // At baseSize=24:
    // - pressure=0.1 => effective diameter 24 * (0.25 + 0.75 * 0.1) = 7.8px (radius 3.9px)
    // - pressure=1.0 => effective diameter 24px (radius 12px)
    dispatchStroke(
      engine,
      [
        { x: 24, y: 40, pressure: 0.1, tiltX: 41, tiltY: -9 },
        { x: 80, y: 40, pressure: 0.55, tiltX: 54, tiltY: 18 },
        { x: 136, y: 40, pressure: 1.0, tiltX: 66, tiltY: 47 },
      ],
      { pointerId: 21, pointerType: 'pen' }
    );

    // (b) Safari-style Sidecar mouse input (pointerType='mouse', constant 0.5 down/move -> 0 up)
    // Even with pressureAffectsSize=true, mouse MUST retain exact fixed 24px width (radius 12px)!
    dispatchStroke(
      engine,
      [
        { x: 24, y: 112, pressure: 0.5, tiltX: 0, tiltY: 0 },
        { x: 80, y: 112, pressure: 0.5, tiltX: 0, tiltY: 0 },
        { x: 136, y: 112, pressure: 0.5, tiltX: 0, tiltY: 0 },
      ],
      { pointerId: 22, pointerType: 'mouse', pressure: 0.5, tiltX: 0, tiltY: 0 }
    );

    const img = engine.getActiveLayerImageData();

    // Chrome-style pen: light start (24, 40) is thin (9px offset transparent), heavy end (136, 40) is full 24px wide
    assertEqual(getPixel(img, 24, 40)[3], 255, 'pen light start center painted');
    assertEqual(getPixel(img, 24, 49)[3], 0, 'pen light start stays narrow (9px offset transparent)');
    assertEqual(getPixel(img, 136, 40)[3], 255, 'pen heavy end center painted');
    assertEqual(getPixel(img, 136, 49)[3], 255, 'pen heavy end reaches full 24px width (9px offset painted)');

    // Safari-style Sidecar mouse: full 24px fixed width across start, middle, and end (9px offset painted everywhere)
    for (const x of [24, 80, 136]) {
      assertEqual(getPixel(img, x, 112)[3], 255, `mouse fixed-width center painted at x=${x}`);
      assertEqual(getPixel(img, x, 121)[3], 255, `mouse keeps exact 24px width (9px offset painted) at x=${x}`);
    }

    // Diagnostics tracks both Chrome pen variation and Safari Sidecar constant mouse accurately
    const snap = engine.diagnostics.getSnapshot();
    assert(snap.pointerStats.pen && snap.pointerStats.pen.pressure.varies === true, 'pen pressure varies=true');
    assert(snap.pointerStats.pen.tiltX.varies === true && snap.pointerStats.pen.tiltY.varies === true, 'pen tilt varies=true');
    assert(snap.pointerStats.mouse, 'mouse stats recorded');
    assertNear(snap.pointerStats.mouse.pressure.min, 0.5, 1e-6, 'Safari mouse pressure min=0.5');
    assertNear(snap.pointerStats.mouse.pressure.max, 0.5, 1e-6, 'Safari mouse pressure max=0.5');
    assertEqual(snap.pointerStats.mouse.pressure.varies, false, 'Safari mouse pressure varies=false');
    assertEqual(snap.pointerStats.mouse.tiltX.varies, false, 'Safari mouse tiltX varies=false');
    assertEqual(snap.pointerStats.mouse.tiltY.varies, false, 'Safari mouse tiltY varies=false');
  } finally {
    ctx.cleanup();
  }
});

test('6. Zoom, pan, resize, and DPR transitions hit exact pen-tip coordinates without altering image dimensions', () => {
  const ctx = createTestEngine({ width: 200, height: 150, viewportWidth: 400, viewportHeight: 300, initialDpr: 2 });
  try {
    const { engine, setDpr } = ctx;

    // Zoom to 2.5x, pan, then simulate moving window from Mac Retina (DPR 2) to another display (DPR 1 -> 2)
    engine.setZoom(2.5, 180, 140);
    engine.panBy(47, -33);
    setDpr(1);
    engine.syncViewportSize('sidecar-move-1', { viewportWidth: 520, viewportHeight: 380, dpr: 1 });
    setDpr(2);
    engine.syncViewportSize('sidecar-move-2', { viewportWidth: 480, viewportHeight: 340, dpr: 2 });

    // Image dimensions must never change
    assertEqual(engine.layerStore.width, 200, 'image width unchanged after zoom/pan/DPR');
    assertEqual(engine.layerStore.height, 150, 'image height unchanged after zoom/pan/DPR');

    // Draw at exact canvas target (123, 87) via screen coordinates
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#DC2626');
    engine.setBrushSize(8);
    dispatchStroke(engine, [{ x: 123, y: 87 }, { x: 123, y: 87 }]);

    let img = engine.getActiveLayerImageData();
    const [r, g, b, a] = getPixel(img, 123, 87);
    assertEqual(r, 220, 'drawn pixel R at exact target');
    assertEqual(g, 38, 'drawn pixel G at exact target');
    assertEqual(b, 38, 'drawn pixel B at exact target');
    assertEqual(a, 255, 'drawn pixel A at exact target');
    assertEqual(getPixel(img, 123, 60)[3], 0, 'unrelated pixel untouched');

    // Zoom again and erase the exact same coordinate
    engine.setZoom(1.25);
    engine.panBy(-25, 18);
    engine.setTool(TOOLS.ERASER);
    engine.setBrushSize(12);
    dispatchStroke(engine, [{ x: 123, y: 87 }, { x: 123, y: 87 }]);

    img = engine.getActiveLayerImageData();
    assertEqual(getPixel(img, 123, 87)[3], 0, 'erased exact same target pixel after re-zoom/pan');
    assertEqual(engine.layerStore.width, 200, 'image width still 200');
    assertEqual(engine.layerStore.height, 150, 'image height still 150');
  } finally {
    ctx.cleanup();
  }
});

test('7. Stroke interruption (pointercancel, lostpointercapture, blur, Sidecar disconnect) never connects next stroke', () => {
  const ctx = createTestEngine({ width: 160, height: 160 });
  try {
    const { engine, setDpr } = ctx;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#111827');
    engine.setBrushSize(8);

    // (a) pointercancel interruption
    dispatchStroke(engine, [{ x: 20, y: 20 }, { x: 80, y: 20 }], {
      pointerId: 1,
      pointerType: 'pen',
      interrupt: 'pointercancel',
    });
    assertEqual(engine.getState().isDrawing, false, 'stroke finalized after pointercancel');

    // Next stroke far below must NOT connect from (80, 20) to (20, 80)
    dispatchStroke(engine, [{ x: 20, y: 80 }, { x: 80, y: 80 }], {
      pointerId: 2,
      pointerType: 'pen',
    });

    let img = engine.getActiveLayerImageData();
    assertEqual(getPixel(img, 50, 20)[3], 255, 'stroke 1 present');
    assertEqual(getPixel(img, 50, 80)[3], 255, 'stroke 2 present');
    assertEqual(getPixel(img, 50, 50)[3], 0, 'no connecting line after pointercancel');

    // (b) window blur + Sidecar disconnect (DPR/viewport shift) -> continue editing with Mac mouse
    dispatchStroke(engine, [{ x: 20, y: 110 }, { x: 80, y: 110 }], {
      pointerId: 3,
      pointerType: 'pen',
      interrupt: 'blur',
    });
    assertEqual(engine.getState().isDrawing, false, 'stroke finalized after blur');

    setDpr(1);
    engine.syncViewportSize('sidecar-disconnect', { viewportWidth: 460, viewportHeight: 360, dpr: 1 });

    // (c) lostpointercapture interruption followed by Mac mouse stroke
    dispatchStroke(engine, [{ x: 20, y: 145 }, { x: 80, y: 145 }], {
      pointerId: 4,
      pointerType: 'mouse',
      interrupt: 'lostpointercapture',
    });
    assertEqual(engine.getState().isDrawing, false, 'stroke finalized after lostpointercapture');

    dispatchStroke(engine, [{ x: 120, y: 20 }, { x: 140, y: 20 }], {
      pointerId: 5,
      pointerType: 'mouse',
    });

    img = engine.getActiveLayerImageData();
    assertEqual(getPixel(img, 50, 127)[3], 0, 'no connecting line after blur');
    assertEqual(getPixel(img, 100, 82)[3], 0, 'no connecting line after lostpointercapture');
    assertEqual(getPixel(img, 130, 20)[3], 255, 'Mac mouse edit works cleanly after Sidecar disconnect');
  } finally {
    ctx.cleanup();
  }
});

test('8. Exact pixel-for-pixel Undo/Redo: 2 strokes -> erase 1 -> undo x3 -> redo x3', () => {
  const ctx = createTestEngine({ width: 140, height: 140 });
  try {
    const { engine } = ctx;

    // S0: blank transparent canvas
    const s0 = cloneImageData(engine.getActiveLayerImageData());

    // Stroke 1: opaque blue horizontal line
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#2563EB');
    engine.setBrushSize(12);
    engine.setBrushOpacity(1.0);
    dispatchStroke(engine, [{ x: 20, y: 35 }, { x: 120, y: 35 }]);
    const s1 = cloneImageData(engine.getActiveLayerImageData());
    assertEqual(engine.getState().activeEditRevision, 1, 'rev after stroke 1');

    // Stroke 2: semi-transparent orange diagonal crossing stroke 1
    engine.setBrushColor('#EA580C');
    engine.setBrushSize(14);
    engine.setBrushOpacity(0.55);
    dispatchStroke(engine, [{ x: 30, y: 100 }, { x: 110, y: 25 }]);
    const s2 = cloneImageData(engine.getActiveLayerImageData());
    assertEqual(engine.getState().activeEditRevision, 2, 'rev after stroke 2');

    // Erase Stroke 1 region
    engine.setTool(TOOLS.ERASER);
    engine.setBrushSize(20);
    dispatchStroke(engine, [{ x: 15, y: 35 }, { x: 125, y: 35 }]);
    const s3 = cloneImageData(engine.getActiveLayerImageData());
    assertEqual(engine.getState().activeEditRevision, 3, 'rev after erase');
    assertEqual(getPixel(s3, 40, 35)[3], 0, 'stroke 1 erased');

    // Undo in reverse order: S3 -> S2 -> S1 -> S0 (exact byte-by-byte match!)
    engine.undo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s2, 'Undo 1 must match S2 pixel-for-pixel');

    engine.undo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s1, 'Undo 2 must match S1 pixel-for-pixel');

    engine.undo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s0, 'Undo 3 must match S0 (all transparent)');
    assertEqual(engine.history.canUndo(), false, 'no more undos');

    // Redo in forward order: S0 -> S1 -> S2 -> S3 (exact byte-by-byte match!)
    engine.redo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s1, 'Redo 1 must match S1 pixel-for-pixel');

    engine.redo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s2, 'Redo 2 must match S2 pixel-for-pixel');

    engine.redo();
    assertImageDataEqual(engine.getActiveLayerImageData(), s3, 'Redo 3 must match S3 pixel-for-pixel');
    assertEqual(engine.history.canRedo(), false, 'no more redos');
  } finally {
    ctx.cleanup();
  }
});

test('9. Extension hooks (#5/#6/#10): atomic stroke commit hook & API payload contract', () => {
  const ctx = createTestEngine({ width: 64, height: 64 });
  try {
    const { engine } = ctx;
    let semanticTagCount = 0;

    const unsub = engine.registerStrokeCommitHook(({ layerId, tool, rect }) => {
      assertEqual(layerId, 'layer_01');
      assertEqual(tool, TOOLS.BRUSH);
      assert(rect.width > 0 && rect.height > 0, 'hook receives non-empty dirty rect');
      semanticTagCount += 1;
      return {
        undo() {
          semanticTagCount -= 1;
        },
        redo() {
          semanticTagCount += 1;
        },
      };
    });

    dispatchStroke(engine, [{ x: 16, y: 16 }, { x: 48, y: 48 }]);
    assertEqual(semanticTagCount, 1, 'hook applied on commit');

    engine.undo();
    assertEqual(semanticTagCount, 0, 'hook undone atomically with stroke');

    engine.redo();
    assertEqual(semanticTagCount, 1, 'hook redone atomically with stroke');
    unsub();

    const apiInput = engine.layerStore.exportLayerApiInput();
    assertEqual(apiInput.layer_id, 'layer_01');
    assertEqual(apiInput.width, 64);
    assertEqual(apiInput.height, 64);
    assert(Number.isInteger(apiInput.edit_revision) && apiInput.edit_revision >= 3, 'edit_revision incremented on commit/undo/redo');
    assert(typeof apiInput.image_png_base64 === 'string' && apiInput.image_png_base64.length > 20, 'valid base64 PNG');
  } finally {
    ctx.cleanup();
  }
});

test('10. HistoryManager enforces maxEntries and clears redo stack on new edit', () => {
  const history = new HistoryManager({ maxEntries: 2 });
  let value = 0;
  const pushAdd = (delta) => {
    const before = value;
    value += delta;
    const after = value;
    history.push({
      type: 'add',
      label: `+${delta}`,
      undo() {
        value = before;
      },
      redo() {
        value = after;
      },
    });
  };

  pushAdd(1);
  pushAdd(2);
  pushAdd(3);
  assertEqual(history.undoCount, 2, 'maxEntries evicted oldest');
  history.undo();
  assertEqual(value, 3);
  assert(history.canRedo());
  pushAdd(10);
  assertEqual(history.canRedo(), false, 'push clears redoStack');
  assertEqual(value, 13);
});

test('11. Light pen pointerup (pressure=0) avoids full-size tail blob & sync lostpointercapture on release is not an interruption', () => {
  const ctx = createTestEngine({ width: 160, height: 120 });
  try {
    const { engine, displayCanvas } = ctx;
    engine.setTool(TOOLS.BRUSH);
    engine.setBrushColor('#1D4ED8');
    engine.setBrushSize(24);
    engine.setPressureAffectsSize(true);

    // Simulate a browser (such as Safari/WebKit) that rejects setPointerCapture on synthetic
    // pointerIds with NotFoundError and dispatches lostpointercapture synchronously inside releasePointerCapture.
    let captureReleased = false;
    const restoreCapture = installPointerCaptureMock(displayCanvas, {
      setPointerCapture: () => {
        throw new DOMException('No active pointer with the given id is found.', 'NotFoundError');
      },
      hasPointerCapture: () => true,
      releasePointerCapture: (pid) => {
        captureReleased = true;
        displayCanvas.dispatchEvent(
          makePointerEvent('lostpointercapture', {
            clientX: 0,
            clientY: 0,
            pointerId: pid,
            pointerType: 'pen',
            pressure: 0,
            buttons: 0,
          })
        );
      },
    });
    try {

    const p0 = engine.canvasToScreen(30, 60);
    const p1 = engine.canvasToScreen(90, 60);
    const pLift = engine.canvasToScreen(94, 60);

    displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', {
        clientX: p0.clientX,
        clientY: p0.clientY,
        pointerId: 77,
        pointerType: 'pen',
        pressure: 0.1,
      })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: p1.clientX,
        clientY: p1.clientY,
        pointerId: 77,
        pointerType: 'pen',
        pressure: 0.1,
      })
    );
    displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', {
        clientX: pLift.clientX,
        clientY: pLift.clientY,
        pointerId: 77,
        pointerType: 'pen',
        pressure: 0,
        buttons: 0,
      })
    );

    const img = engine.getActiveLayerImageData();
    // At baseSize=24 and pressure=0.1, effective diameter is 24 * (0.25 + 0.75 * 0.1) = 7.8px (radius 3.9px).
    // Center at (94, 60) must be painted, while (94, 69) (9px away) must stay transparent (would be painted by a 24px blob!).
    assertEqual(getPixel(img, 94, 60)[3], 255, 'light pen lift center painted');
    assertEqual(getPixel(img, 94, 69)[3], 0, 'no full-size tail blob on pointerup with pressure=0');

    // Synchronous lostpointercapture during normal release must NOT record an interruption
    assert(captureReleased, 'releasePointerCapture called');
    assertEqual(engine.diagnostics.getSnapshot().interruptions.length, 0, 'normal pointerup must not log interruption');
    } finally {
      restoreCapture();
    }
  } finally {
    ctx.cleanup();
  }
});

registerLayerTests(test);
registerMaterialTests(test);

async function runAll() {
  const summaryEl = document.getElementById('test-summary');
  const resultsEl = document.getElementById('test-results');
  const report = { passed: 0, failed: 0, total: tests.length, details: [] };

  for (const t of tests) {
    const li = document.createElement('li');
    li.className = 'result-item';
    const title = document.createElement('div');
    title.className = 'result-title';

    try {
      await t.fn();
      report.passed += 1;
      report.details.push({ name: t.name, status: 'pass' });
      li.classList.add('pass');
      title.textContent = `PASS — ${t.name}`;
      li.appendChild(title);
    } catch (err) {
      report.failed += 1;
      const errMsg = err && err.stack ? err.stack : String(err);
      report.details.push({ name: t.name, status: 'fail', error: errMsg });
      li.classList.add('fail');
      title.textContent = `FAIL — ${t.name}`;
      li.appendChild(title);
      const pre = document.createElement('pre');
      pre.className = 'result-error';
      pre.textContent = errMsg;
      li.appendChild(pre);
    }
    resultsEl.appendChild(li);
  }

  summaryEl.textContent = `結果: ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_TEST_RESULTS__ = report;
}

enqueueTestSuite(runAll);
