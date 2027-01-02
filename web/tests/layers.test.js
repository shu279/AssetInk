/**
 * Browser test suite for AssetInk Issue #5 (up to 10 layers, immutable layer IDs,
 * separate drawing + committed vs display-only preview, edit revisions, stale rejection,
 * and multi-layer undo/redo).
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { createLayersPanel } from '../src/canvas/layersPanel.js';
import { makePointerEvent } from './pointerTestHelper.js';

function assert(condition, message) {
  if (!condition) throw new Error(message || 'Assertion failed');
}

function assertEqual(actual, expected, message) {
  if (actual !== expected) {
    throw new Error(`${message || 'assertEqual'}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}

function assertImageDataEqual(actual, expected, message = 'ImageData mismatch') {
  assertEqual(actual.width, expected.width, `${message} (width)`);
  assertEqual(actual.height, expected.height, `${message} (height)`);
  assertEqual(actual.data.length, expected.data.length, `${message} (length)`);
  for (let i = 0; i < actual.data.length; i += 1) {
    if (actual.data[i] !== expected.data[i]) {
      const px = Math.floor(i / 4);
      const x = px % actual.width;
      const y = Math.floor(px / actual.width);
      const ch = ['R', 'G', 'B', 'A'][i % 4];
      throw new Error(
        `${message} at (${x}, ${y}) ${ch}: expected ${expected.data[i]}, got ${actual.data[i]}`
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

function makeFilledCanvas(width, height, fillRects) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  for (const r of fillRects) {
    ctx.fillStyle = r.color;
    ctx.fillRect(r.x, r.y, r.w, r.h);
  }
  return canvas;
}

function createLayerTestEngine({ width = 120, height = 120 } = {}) {
  const sandbox = document.getElementById('test-sandbox');
  const vpEl = document.createElement('div');
  vpEl.style.width = '360px';
  vpEl.style.height = '360px';
  vpEl.style.position = 'relative';

  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.width = '100%';
  displayCanvas.style.height = '100%';
  vpEl.appendChild(displayCanvas);
  sandbox.appendChild(vpEl);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 1,
  });
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;

  return {
    engine,
    vpEl,
    displayCanvas,
    cleanup() {
      engine.destroy();
      vpEl.remove();
    },
  };
}

function drawLine(engine, points, pointerId = 1) {
  const first = engine.canvasToScreen(points[0].x, points[0].y);
  engine.displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', {
      pointerId,
      pointerType: 'pen',
      clientX: first.clientX,
      clientY: first.clientY,
      pressure: 0.5,
      button: 0,
      buttons: 1,
    })
  );
  for (let i = 1; i < points.length; i += 1) {
    const scr = engine.canvasToScreen(points[i].x, points[i].y);
    engine.displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        pointerId,
        pointerType: 'pen',
        clientX: scr.clientX,
        clientY: scr.clientY,
        pressure: 0.5,
        button: 0,
        buttons: 1,
      })
    );
  }
  const last = engine.canvasToScreen(points[points.length - 1].x, points[points.length - 1].y);
  engine.displayCanvas.dispatchEvent(
    makePointerEvent('pointerup', {
      pointerId,
      pointerType: 'pen',
      clientX: last.clientX,
      clientY: last.clientY,
      pressure: 0,
      button: 0,
      buttons: 0,
    })
  );
}

export function registerLayerTests(test) {
  test('12. (#5) Up to 10 layers: 11th add rejected without corrupting existing art; deleted IDs never reused; last layer protected', () => {
    const ctx = createLayerTestEngine({ width: 100, height: 100 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(10);
      engine.setBrushColor('#DC2626');
      drawLine(engine, [{ x: 20, y: 20 }, { x: 40, y: 20 }]);
      const layer1Snap = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_01'));

      // Add 9 more layers -> total 10
      for (let i = 2; i <= 10; i += 1) {
        const res = engine.addLayer({ name: `レイヤー ${i}` });
        assert(res.ok, `addLayer ${i} should succeed`);
      }
      assertEqual(engine.layerStore.getLayers().length, 10, 'should have 10 layers');

      // Draw on layer_10
      engine.setBrushColor('#16A34A');
      drawLine(engine, [{ x: 60, y: 60 }, { x: 80, y: 60 }]);
      const layer10Snap = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_10'));

      // Attempting 11th layer must fail cleanly and leave all 10 layers intact
      const eleventh = engine.addLayer({ name: '11枚目' });
      assertEqual(eleventh.ok, false, '11th layer add rejected');
      assertEqual(eleventh.reason, 'max_layers_reached', 'reason max_layers_reached');
      assertEqual(engine.layerStore.getLayers().length, 10, 'layer count still 10');
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        layer1Snap,
        'layer_01 untouched after failed 11th add'
      );
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_10'),
        layer10Snap,
        'layer_10 untouched after failed 11th add'
      );

      // Delete layer_05 and add a new layer: immutable ID must be layer_11 (never reuse layer_05!)
      const del = engine.deleteLayer('layer_05');
      assert(del.ok, 'delete layer_05 succeeds');
      assertEqual(engine.layerStore.getLayer('layer_05'), null, 'layer_05 removed');
      const added = engine.addLayer();
      assert(added.ok, 'add after delete succeeds');
      assertEqual(added.layer.id, 'layer_11', 'immutable layer ID must never reuse deleted ID');

      // Delete down to 1 layer: deleting the last remaining layer must be rejected safely
      while (engine.layerStore.getLayers().length > 1) {
        const lastId = engine.layerStore.getLayers()[engine.layerStore.getLayers().length - 1].id;
        assert(engine.deleteLayer(lastId).ok);
      }
      const delLast = engine.deleteLayer(engine.layerStore.getLayers()[0].id);
      assertEqual(delLast.ok, false, 'deleting last remaining layer rejected');
      assertEqual(delLast.reason, 'min_layers_reached');
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        layer1Snap,
        'last remaining layer art intact'
      );
    } finally {
      ctx.cleanup();
    }
  });

  test('13. (#5) Layer isolation & visibility toggle: drawing on one layer never mutates another layer', () => {
    const ctx = createLayerTestEngine({ width: 120, height: 120 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(16);

      // Layer 1 (wood handle): red at (40, 60)
      engine.setBrushColor('#FF0000');
      drawLine(engine, [{ x: 30, y: 60 }, { x: 50, y: 60 }]);

      // Layer 2 (metal ornament): blue overlapping (40, 60) and extending to (90, 60)
      engine.addLayer({ name: '金属の飾り' });
      engine.setBrushColor('#0000FF');
      drawLine(engine, [{ x: 30, y: 60 }, { x: 90, y: 60 }]);

      const l1 = engine.layerStore.getLayerCompositeImageData('layer_01');
      const l2 = engine.layerStore.getLayerCompositeImageData('layer_02');
      assertEqual(getPixel(l1, 40, 60)[0], 255, 'layer_01 still red at overlap');
      assertEqual(getPixel(l1, 40, 60)[2], 0, 'layer_01 has no blue bleed');
      assertEqual(getPixel(l1, 90, 60)[3], 0, 'layer_01 transparent where only layer_02 drew');
      assertEqual(getPixel(l2, 40, 60)[2], 255, 'layer_02 blue at overlap');
      assertEqual(getPixel(l2, 90, 60)[2], 255, 'layer_02 blue at (90, 60)');

      // Display check: with layer_02 visible, display at (40, 60) is blue; hidden -> red!
      const screenPt = engine.canvasToScreen(40, 60);
      const readDisplayPx = () => {
        const d = engine.displayCtx.getImageData(
          Math.round(screenPt.localX * engine.viewport.dpr),
          Math.round(screenPt.localY * engine.viewport.dpr),
          1,
          1
        ).data;
        return [d[0], d[1], d[2], d[3]];
      };

      engine.render();
      assert(readDisplayPx()[2] > 200 && readDisplayPx()[0] < 30, 'visible top layer_02 shows blue');

      engine.setLayerVisible('layer_02', false);
      assert(readDisplayPx()[0] > 200 && readDisplayPx()[2] < 30, 'hidden layer_02 reveals layer_01 red');

      // Hiding layer_02 does not alter its backing pixels
      const l2AfterHide = engine.layerStore.getLayerCompositeImageData('layer_02');
      assertImageDataEqual(l2AfterHide, l2, 'hiding layer preserves backing pixels');
    } finally {
      ctx.cleanup();
    }
  });

  test('14. (#5) Overlapping eraser erases ONLY active layer drawing+committed together; Undo/Redo restores both bit-for-bit', () => {
    const ctx = createLayerTestEngine({ width: 120, height: 120 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(16);

      // Layer 1 (bottom, unselected during erase): red horizontal bar
      engine.setBrushColor('#FF0000');
      drawLine(engine, [{ x: 20, y: 60 }, { x: 100, y: 60 }]);
      const l1Orig = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_01'));

      // Layer 2 (top, active): commit cyan AI art + add green user drawing on top
      engine.addLayer({ name: '金属の飾り' });
      const aiArt = makeFilledCanvas(120, 120, [{ x: 30, y: 40, w: 60, h: 40, color: '#00AAFF' }]);
      const commitRes = engine.commitLayerGeneration('layer_02', aiArt);
      assert(commitRes.ok, 'commitLayerGeneration succeeds');

      // Verify committed AI pixel is on committedCanvas and user drawing is empty after whole commit
      assertEqual(
        getPixel(engine.layerStore.getLayerCommittedImageData('layer_02'), 60, 60)[2],
        255,
        'committed AI art present on committedCanvas'
      );
      assertEqual(
        getPixel(engine.layerStore.getLayerDrawingImageData('layer_02'), 60, 60)[3],
        0,
        'drawingCanvas cleared on whole-canvas commit'
      );

      // Draw green user stroke over the committed AI art on layer_02
      engine.setBrushColor('#00FF00');
      engine.setBrushSize(14);
      drawLine(engine, [{ x: 50, y: 20 }, { x: 50, y: 100 }]);

      const l2DrawBefore = cloneImageData(engine.layerStore.getLayerDrawingImageData('layer_02'));
      const l2CommitBefore = cloneImageData(engine.layerStore.getLayerCommittedImageData('layer_02'));
      const l2CompBefore = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_02'));

      // Erase overlapping region across BOTH drawing (x=50) and committed (x=50..70) on active layer_02
      engine.setTool(TOOLS.ERASER);
      engine.setBrushSize(22);
      drawLine(engine, [{ x: 45, y: 60 }, { x: 75, y: 60 }]);

      const l2DrawAfter = cloneImageData(engine.layerStore.getLayerDrawingImageData('layer_02'));
      const l2CommitAfter = cloneImageData(engine.layerStore.getLayerCommittedImageData('layer_02'));
      const l2CompAfter = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_02'));

      // Active layer_02: BOTH user drawing AND committed AI pixels are erased to A=0
      assertEqual(getPixel(l2DrawAfter, 50, 60)[3], 0, 'active layer user drawing erased');
      assertEqual(getPixel(l2CommitAfter, 50, 60)[3], 0, 'active layer committed art erased at (50,60)');
      assertEqual(getPixel(l2CommitAfter, 70, 60)[3], 0, 'active layer committed art erased at (70,60)');
      assertEqual(getPixel(l2CompAfter, 50, 60)[3], 0, 'active layer composite transparent at erased spot');
      // Non-erased parts of layer_02 remain intact
      assertEqual(getPixel(l2DrawAfter, 50, 25)[1], 255, 'non-erased user drawing intact');
      assertEqual(getPixel(l2CommitAfter, 35, 45)[2], 255, 'non-erased committed art intact');

      // Inactive layer_01 directly underneath is 100% untouched!
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        l1Orig,
        'inactive layer_01 must remain untouched when erasing layer_02'
      );

      // Undo restores BOTH drawingCanvas AND committedCanvas on layer_02 pixel-for-pixel
      engine.undo();
      assertImageDataEqual(
        engine.layerStore.getLayerDrawingImageData('layer_02'),
        l2DrawBefore,
        'Undo restores layer_02 drawingCanvas bit-for-bit'
      );
      assertImageDataEqual(
        engine.layerStore.getLayerCommittedImageData('layer_02'),
        l2CommitBefore,
        'Undo restores layer_02 committedCanvas bit-for-bit'
      );
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_02'),
        l2CompBefore,
        'Undo restores layer_02 composite bit-for-bit'
      );
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        l1Orig,
        'layer_01 still untouched after Undo'
      );

      // Redo re-erases BOTH drawingCanvas AND committedCanvas pixel-for-pixel
      engine.redo();
      assertImageDataEqual(
        engine.layerStore.getLayerDrawingImageData('layer_02'),
        l2DrawAfter,
        'Redo re-erases layer_02 drawingCanvas bit-for-bit'
      );
      assertImageDataEqual(
        engine.layerStore.getLayerCommittedImageData('layer_02'),
        l2CommitAfter,
        'Redo re-erases layer_02 committedCanvas bit-for-bit'
      );
    } finally {
      ctx.cleanup();
    }
  });

  test('15. (#5) Masked (lasso) commit updates only masked region and is undoable/redoable', () => {
    const ctx = createLayerTestEngine({ width: 120, height: 120 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(16);
      engine.setBrushColor('#FF0000');
      drawLine(engine, [{ x: 20, y: 60 }, { x: 40, y: 60 }]);
      drawLine(engine, [{ x: 80, y: 60 }, { x: 100, y: 60 }]);

      const beforeComp = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_01'));
      const mask = makeFilledCanvas(120, 120, [{ x: 65, y: 0, w: 55, h: 120, color: '#FFFFFF' }]);
      const genImg = makeFilledCanvas(120, 120, [{ x: 0, y: 0, w: 120, h: 120, color: '#00CC66' }]);

      const res = engine.commitLayerGeneration('layer_01', genImg, { regionMaskCanvas: mask });
      assert(res.ok, 'masked commit succeeds');

      const afterComp = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_01'));
      // Left side outside mask stays red user drawing; right side inside mask becomes green committed art
      assertEqual(getPixel(afterComp, 30, 60)[0], 255, 'outside mask stays red');
      assertEqual(getPixel(afterComp, 30, 60)[1], 0, 'outside mask untouched by green');
      assertEqual(getPixel(afterComp, 90, 60)[1], 204, 'inside mask updated to green');
      assertEqual(
        getPixel(engine.layerStore.getLayerDrawingImageData('layer_01'), 90, 60)[3],
        0,
        'user sketch cleared inside committed mask region'
      );

      engine.undo();
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        beforeComp,
        'Undo restores pre-masked-commit pixels'
      );
      engine.redo();
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        afterComp,
        'Redo restores post-masked-commit pixels'
      );
    } finally {
      ctx.cleanup();
    }
  });

  test('16. (#5) Temporary preview never enters generation input, PNG export, editRevision, or undo history', () => {
    const ctx = createLayerTestEngine({ width: 100, height: 100 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushColor('#FF0000');
      engine.setBrushSize(20);
      drawLine(engine, [{ x: 30, y: 50 }, { x: 70, y: 50 }]);

      const revBefore = engine.layerStore.getLayer('layer_01').editRevision;
      const undoBefore = engine.history.undoCount;
      const compBefore = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_01'));
      const apiInputBefore = engine.layerStore.exportLayerApiInput('layer_01');

      // Show a full-canvas bright magenta temporary preview
      const previewCanvas = makeFilledCanvas(100, 100, [{ x: 0, y: 0, w: 100, h: 100, color: '#FF00FF' }]);
      const applied = engine.applyLayerPreview('layer_01', revBefore, previewCanvas, {
        requestId: 'req_preview_1',
      });
      assertEqual(applied.accepted, true, 'fresh preview accepted');
      assert(engine.layerStore.hasFreshPreview('layer_01'), 'hasFreshPreview true');

      // Must NOT bump editRevision, add history entry, or alter next generation input!
      assertEqual(engine.layerStore.getLayer('layer_01').editRevision, revBefore, 'editRevision unchanged');
      assertEqual(engine.history.undoCount, undoBefore, 'undo history unchanged');
      assertImageDataEqual(
        engine.layerStore.getLayerCompositeImageData('layer_01'),
        compBefore,
        'composite generation input excludes preview'
      );
      const apiInputDuring = engine.layerStore.exportLayerApiInput('layer_01');
      assertEqual(
        apiInputDuring.image_png_base64,
        apiInputBefore.image_png_base64,
        'exportLayerApiInput PNG identical while preview shown'
      );

      // Display canvas shows preview while enabled, and returns to user red stroke when cleared
      const screenCenter = engine.canvasToScreen(50, 50);
      const readCenter = () => {
        const d = engine.displayCtx.getImageData(
          Math.round(screenCenter.localX),
          Math.round(screenCenter.localY),
          1,
          1
        ).data;
        return [d[0], d[1], d[2], d[3]];
      };
      assert(readCenter()[0] > 200 && readCenter()[2] > 200, 'display shows magenta preview');

      engine.clearLayerPreview('layer_01');
      assertEqual(engine.layerStore.hasFreshPreview('layer_01'), false, 'preview cleared');
      assert(readCenter()[0] > 200 && readCenter()[2] < 30, 'clearing preview restores user drawing display');
      assertEqual(engine.history.undoCount, undoBefore, 'clearing preview adds no undo entry');
      assertEqual(engine.layerStore.getLayer('layer_01').editRevision, revBefore, 'clearing preview keeps editRevision');
    } finally {
      ctx.cleanup();
    }
  });

  test('17. (#5) Stale responses after reorder, edit, delete, or delete+undo never appear on another layer', () => {
    const ctx = createLayerTestEngine({ width: 96, height: 96 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushColor('#8B5A2B');
      engine.setBrushSize(12);
      drawLine(engine, [{ x: 20, y: 48 }, { x: 40, y: 48 }]); // layer_01 rev=1

      engine.addLayer({ name: '金属' });
      engine.setBrushColor('#B0B8C1');
      drawLine(engine, [{ x: 56, y: 48 }, { x: 76, y: 48 }]); // layer_02 rev=1

      const pvImg = makeFilledCanvas(96, 96, [{ x: 0, y: 0, w: 96, h: 96, color: '#FACC15' }]);

      // (a) Reorder layer_01 above layer_02 -> [layer_02, layer_01]
      assert(engine.moveLayerUp('layer_01').ok, 'reorder layer_01 up');
      assertEqual(engine.layerStore.getLayers()[0].id, 'layer_02');
      assertEqual(engine.layerStore.getLayers()[1].id, 'layer_01');

      // Matching response for layer_01 rev=1 lands strictly on layer_01, NEVER on layer_02 (old index 0)
      const okAfterReorder = engine.applyLayerPreview('layer_01', 1, pvImg, { requestId: 'r1' });
      assertEqual(okAfterReorder.accepted, true, 'valid rev after reorder lands on exact layer_id');
      assertEqual(engine.layerStore.hasFreshPreview('layer_01'), true, 'layer_01 has preview');
      assertEqual(engine.layerStore.hasFreshPreview('layer_02'), false, 'layer_02 untouched');

      // (b) Edit layer_01 (rev 1 -> 2), then deliver stale rev=1 response -> REJECTED
      engine.setActiveLayer('layer_01');
      drawLine(engine, [{ x: 20, y: 70 }, { x: 40, y: 70 }]);
      assertEqual(engine.layerStore.getLayer('layer_01').editRevision, 2);
      assertEqual(engine.layerStore.hasFreshPreview('layer_01'), false, 'edit invalidates old preview');

      const staleRev = engine.applyLayerPreview('layer_01', 1, pvImg, { requestId: 'r_stale' });
      assertEqual(staleRev.accepted, false, 'stale revision rejected');
      assertEqual(staleRev.reason, 'stale_revision');
      assertEqual(engine.layerStore.hasFreshPreview('layer_01'), false);
      assertEqual(engine.layerStore.hasFreshPreview('layer_02'), false);

      // (c) Delete layer_02, add layer_03 -> late response for deleted layer_02 MUST be rejected
      assert(engine.deleteLayer('layer_02').ok);
      assert(engine.addLayer({ name: '新規' }).ok); // layer_03
      const deletedResp = engine.applyLayerPreview('layer_02', 1, pvImg, { requestId: 'r_deleted' });
      assertEqual(deletedResp.accepted, false, 'deleted layer response rejected');
      assertEqual(deletedResp.reason, 'layer_deleted');
      assertEqual(engine.layerStore.hasFreshPreview('layer_01'), false);
      assertEqual(engine.layerStore.hasFreshPreview('layer_03'), false);

      // (d) Undo add(layer_03) and Undo delete(layer_02): restored layer_02 bumped rev -> old rev=1 STILL rejected!
      engine.undo(); // removes layer_03
      engine.undo(); // restores layer_02 with bumped editRevision=2
      assert(engine.layerStore.getLayer('layer_02') !== null, 'layer_02 restored by undo');
      const preDeleteResp = engine.applyLayerPreview('layer_02', 1, pvImg, { requestId: 'r_pre_del' });
      assertEqual(preDeleteResp.accepted, false, 'pre-delete rev rejected even after undo restore');
      assertEqual(preDeleteResp.reason, 'stale_revision');

      // (e) Dimension mismatch preview rejected cleanly
      const badSize = makeFilledCanvas(32, 32, [{ x: 0, y: 0, w: 32, h: 32, color: '#FFFFFF' }]);
      const badRes = engine.applyLayerPreview('layer_01', 2, badSize);
      assertEqual(badRes.accepted, false, 'wrong-size preview rejected');
      assertEqual(badRes.reason, 'dimension_mismatch');
    } finally {
      ctx.cleanup();
    }
  });

  test('18. (#5) Multi-layer Undo/Redo consistency across draw, add, draw, reorder, and delete', () => {
    const ctx = createLayerTestEngine({ width: 96, height: 96 });
    try {
      const { engine } = ctx;
      engine.setTool(TOOLS.BRUSH);
      engine.setBrushSize(10);

      // 1. Draw on layer_01
      engine.setBrushColor('#EF4444');
      drawLine(engine, [{ x: 16, y: 20 }, { x: 40, y: 20 }]);

      // 2. Add layer_02
      engine.addLayer({ name: 'レイヤー 2' });
      // 3. Draw on layer_02
      engine.setBrushColor('#3B82F6');
      drawLine(engine, [{ x: 50, y: 60 }, { x: 80, y: 60 }]);
      const l2Snap = cloneImageData(engine.layerStore.getLayerCompositeImageData('layer_02'));

      // 4. Reorder layer_02 down -> [layer_02, layer_01]
      engine.moveLayerDown('layer_02');
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_02,layer_01');

      // 5. Delete layer_02 -> [layer_01]
      engine.deleteLayer('layer_02');
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_01');

      // Undo delete -> [layer_02, layer_01] with exact pixels
      engine.undo();
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_02,layer_01');
      assertImageDataEqual(engine.layerStore.getLayerCompositeImageData('layer_02'), l2Snap, 'layer_02 pixels restored');

      // Undo reorder -> [layer_01, layer_02]
      engine.undo();
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_01,layer_02');

      // Undo stroke on layer_02 -> layer_02 transparent
      engine.undo();
      assertEqual(getPixel(engine.layerStore.getLayerCompositeImageData('layer_02'), 65, 60)[3], 0, 'layer_02 stroke undone');

      // Undo add layer_02 -> [layer_01]
      engine.undo();
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_01');

      // Redo all 4 steps back to deleted state
      engine.redo(); // add layer_02
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_01,layer_02');
      engine.redo(); // stroke on layer_02
      assertImageDataEqual(engine.layerStore.getLayerCompositeImageData('layer_02'), l2Snap, 'layer_02 stroke redone');
      engine.redo(); // reorder
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_02,layer_01');
      engine.redo(); // delete
      assertEqual(engine.layerStore.getLayers().map((l) => l.id).join(','), 'layer_01');
    } finally {
      ctx.cleanup();
    }
  });

  test('19. (#5/#351) LayersPanel UI mounts cleanly with 10 pre-created layers, top-down order, no +/Show previews/heading, and Generate unchecked by default', () => {
    const ctx = createLayerTestEngine({ width: 64, height: 64 });
    // Restore default fresh document (10 pre-created layers)
    ctx.engine.newDocument(64, 64);
    const panelHost = document.createElement('div');
    document.getElementById('test-sandbox').appendChild(panelHost);
    const panel = createLayersPanel(ctx.engine);
    panelHost.appendChild(panel.element);

    try {
      const listEl = panel.element.querySelector('#layers-list');

      // Issue #351: streamlined Layers panel omits +, Show previews, Clear Previews, and duplicate heading
      assertEqual(panel.element.querySelector('#btn-layer-add'), null, 'no + Add Layer button');
      assertEqual(panel.element.querySelector('#input-show-previews'), null, 'no Show previews toggle');
      assertEqual(panel.element.querySelector('#btn-clear-previews'), null, 'Clear Previews moved to topbar');
      assertEqual(panel.element.querySelector('.panel-title'), null, 'no duplicate Layers heading');

      // Fresh document starts with 10 pre-created layers
      assertEqual(ctx.engine.layerStore.getLayers().length, 10, 'fresh document has 10 layers');
      assertEqual(listEl.children.length, 10, 'UI renders 10 layer rows');

      // Top-most layer (layer_10) appears first in UI list
      assertEqual(listEl.firstElementChild.dataset.layerId, 'layer_10', 'top-most layer rendered first');
      assertEqual(ctx.engine.layerStore.activeLayerId, 'layer_01', 'Layer 1 active by default');

      // Toggle Generate (autoPreviewEnabled) checkbox on layer_10: defaults to false
      const autoLabel = listEl.firstElementChild.querySelector('.layer-auto-toggle');
      assertEqual(autoLabel.querySelector('span').textContent, 'Generate', 'label renamed to Generate');
      const autoCb = autoLabel.querySelector('input');
      assertEqual(autoCb.checked, false, 'autoPreviewEnabled defaults to false');
      autoCb.checked = true;
      autoCb.dispatchEvent(new Event('change', { bubbles: true }));
      assertEqual(ctx.engine.layerStore.getLayer('layer_10').autoPreviewEnabled, true, 'Generate toggled on');
    } finally {
      panel.destroy();
      panelHost.remove();
      ctx.cleanup();
    }
  });
}
