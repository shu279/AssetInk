/**
 * Browser test suite for AssetInk Issue #6:
 * - SV+Hue color picker & object palette (including 2 distinct materials sharing the exact same color)
 * - Per-layer semantic material mask in exact canvas-pixel coordinates across zoom/pan/DPR
 * - Repainting with another material (strictly disjoint masks), erasing, and atomic Undo/Redo
 * - Per-layer independence at identical (x, y) coordinates & rename/prompt edit isolation
 * - Full docs/api/spec.md generation payload export & separation from region_mask_png_base64
 * - Lossless palette + mask serialization/deserialization for #14
 * - documentEpoch stale-document preview rejection (#29 review note)
 * - PalettePanel interactive DOM + SV/Hue PointerEvent verification
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { hsvToHex, hexToHsv, hsvToRgb, rgbToHsv } from '../src/canvas/paletteStore.js';
import { SemanticMaskBuffer, createWoodMetalSample } from '../src/canvas/semanticMask.js';
import { createPalettePanel } from '../src/canvas/palettePanel.js';
import { makePointerEvent } from './pointerTestHelper.js';

function assert(condition, message) {
  if (!condition) throw new Error(message || 'Assertion failed');
}

function assertEqual(actual, expected, message) {
  if (actual !== expected) {
    throw new Error(`${message || 'assertEqual'}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
}

function assertUint16Equal(actual, expected, message = 'SemanticMask mismatch') {
  assertEqual(actual.length, expected.length, `${message} (length)`);
  for (let i = 0; i < actual.length; i += 1) {
    if (actual[i] !== expected[i]) {
      throw new Error(`${message} at pixel ${i}: expected ${expected[i]}, got ${actual[i]}`);
    }
  }
}

function assertImageDataEqual(actual, expected, message = 'ImageData mismatch') {
  assertEqual(actual.width, expected.width, `${message} (width)`);
  assertEqual(actual.height, expected.height, `${message} (height)`);
  for (let i = 0; i < actual.data.length; i += 1) {
    if (actual.data[i] !== expected.data[i]) {
      throw new Error(`${message} at byte ${i}: expected ${expected.data[i]}, got ${actual.data[i]}`);
    }
  }
}

function cloneImageData(img) {
  return new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
}

function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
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

function createMatTestEngine({ width = 120, height = 120, dpr = 2 } = {}) {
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

  let currentDpr = dpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => currentDpr,
  });
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;

  return {
    engine,
    vpEl,
    displayCanvas,
    setDpr(next) {
      currentDpr = next;
    },
    cleanup() {
      engine.destroy();
      vpEl.remove();
    },
  };
}

function drawPenStroke(engine, points, pointerId = 1) {
  const start = engine.canvasToScreen(points[0].x, points[0].y);
  engine.displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', {
      pointerId,
      pointerType: 'pen',
      clientX: start.clientX,
      clientY: start.clientY,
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
  const end = engine.canvasToScreen(points[points.length - 1].x, points[points.length - 1].y);
  engine.displayCanvas.dispatchEvent(
    makePointerEvent('pointerup', {
      pointerId,
      pointerType: 'pen',
      clientX: end.clientX,
      clientY: end.clientY,
      pressure: 0,
      button: 0,
      buttons: 0,
    })
  );
}

export function registerMaterialTests(test) {
  test('20. (#6) HSV color math & two distinct materials sharing the exact same #RRGGBB color apply settings and separate masks', () => {
    // HSV round-trip checks
    const brownHex = hsvToHex(29, 0.69, 0.545);
    const brownHsv = hexToHsv(brownHex);
    const backRgb = hsvToRgb(brownHsv.h, brownHsv.s, brownHsv.v);
    const backHsv = rgbToHsv(backRgb.r, backRgb.g, backRgb.b);
    assert(Math.abs(backHsv.h - brownHsv.h) < 2, 'HSV hue round-trip');
    assert(Math.abs(backHsv.s - brownHsv.s) < 0.02, 'HSV sat round-trip');
    assert(Math.abs(backHsv.v - brownHsv.v) < 0.02, 'HSV val round-trip');

    const ctx = createMatTestEngine({ width: 120, height: 120 });
    try {
      const { engine } = ctx;
      const sameBrown = '#8B5A2B';

      // Configure two materials with the EXACT SAME #8B5A2B color, different opacity & prompt
      engine.updateMaterial('mat_wood', {
        name: '茶色の木',
        prompt: 'carved brown wood grain',
        color: sameBrown,
        opacity: 1.0,
      });
      const addBronze = engine.addMaterial({
        id: 'mat_bronze',
        name: '茶色の金属',
        prompt: 'oxidized dark brown bronze metal',
        color: sameBrown,
        opacity: 0.7,
      });
      assert(addBronze.ok, 'can register second material with identical color');

      const woodMat = engine.paletteStore.getMaterial('mat_wood');
      const bronzeMat = engine.paletteStore.getMaterial('mat_bronze');
      assertEqual(woodMat.color, bronzeMat.color, 'both materials share identical hex color');
      assert(woodMat.maskIndex !== bronzeMat.maskIndex, 'mask indices are strictly distinct');

      // Select wood -> brush adopts wood color & opacity 1.0
      engine.selectMaterial('mat_wood');
      assertEqual(engine.brushColor, sameBrown);
      assertEqual(engine.brushOpacity, 1.0);
      engine.setBrushSize(16);
      drawPenStroke(engine, [{ x: 25, y: 50 }, { x: 45, y: 50 }]);

      // Switch to bronze -> brush adopts bronze color & opacity 0.7
      engine.selectMaterial('mat_bronze');
      assertEqual(engine.brushColor, sameBrown);
      assertEqual(engine.brushOpacity, 0.7);
      drawPenStroke(engine, [{ x: 75, y: 50 }, { x: 95, y: 50 }]);

      const mask = engine.layerStore.getLayerSemanticMask('layer_01');
      assertEqual(mask.get(35, 50), woodMat.maskIndex, 'left brown stroke tagged as wood');
      assertEqual(mask.get(85, 50), bronzeMat.maskIndex, 'right brown stroke tagged as bronze metal');
      assertEqual(mask.get(60, 50), 0, 'unpainted gap remains unassigned');

      // Both regions export as separate materials with disjoint masks
      const mats = engine.layerStore.exportLayerMaterials('layer_01');
      assertEqual(mats.length, 2, '2 distinct materials exported despite identical RGB color');
      assertEqual(mats[0].id, 'mat_wood');
      assertEqual(mats[1].id, 'mat_bronze');
      assertEqual(mats[0].color, sameBrown);
      assertEqual(mats[1].color, sameBrown);
      assertEqual(mats[1].opacity, 0.7);
    } finally {
      ctx.cleanup();
    }
  });

  test('21. (#6) Zoomed-in Sidecar/Apple Pencil boundary tracing keeps painted pixels and semantic mask 100% aligned after zooming back', () => {
    const ctx = createMatTestEngine({ width: 120, height: 120, dpr: 2 });
    try {
      const { engine, setDpr } = ctx;

      // Simulate Sidecar iPad zoomed in 4x and panned
      engine.setZoom(4.0, 180, 180);
      engine.panBy(-42, 28);
      engine.setBrushSize(12);

      engine.selectMaterial('mat_wood');
      drawPenStroke(engine, [{ x: 40, y: 30 }, { x: 54, y: 30 }, { x: 54, y: 90 }]);

      engine.selectMaterial('mat_metal');
      drawPenStroke(engine, [{ x: 66, y: 30 }, { x: 66, y: 90 }, { x: 85, y: 90 }]);

      // Reset zoom to 100% and switch DPR (iPad Sidecar -> Mac display)
      engine.resetZoom100();
      setDpr(1);
      engine.syncViewportSize('zoom-reset-dpr', { viewportWidth: 420, viewportHeight: 380, dpr: 1 });

      const comp = engine.layerStore.getLayerCompositeImageData('layer_01');
      const mask = engine.layerStore.getLayerSemanticMask('layer_01');
      const woodIdx = engine.paletteStore.getMaterial('mat_wood').maskIndex;
      const metalIdx = engine.paletteStore.getMaterial('mat_metal').maskIndex;

      // Every visible painted pixel (A > 0) MUST have a semantic tag, and every transparent pixel (A === 0) MUST have tag 0!
      let woodCount = 0;
      let metalCount = 0;
      for (let y = 0; y < 120; y += 1) {
        for (let x = 0; x < 120; x += 1) {
          const a = comp.data[(y * 120 + x) * 4 + 3];
          const tag = mask.get(x, y);
          if (a > 0) {
            assert(tag === woodIdx || tag === metalIdx, `Painted pixel (${x},${y}) missing semantic tag (got ${tag})`);
            if (tag === woodIdx) woodCount += 1;
            if (tag === metalIdx) metalCount += 1;
          } else {
            assertEqual(tag, 0, `Transparent pixel (${x},${y}) must have semantic tag 0`);
          }
        }
      }
      assert(woodCount > 200 && metalCount > 200, `Expected substantial wood (${woodCount}) & metal (${metalCount}) regions`);
    } finally {
      ctx.cleanup();
    }
  });

  test('22. (#6) Repainting with another material, erasing, Undo, and Redo keep visible shape and semantic mask in exact lockstep', () => {
    const ctx = createMatTestEngine({ width: 120, height: 120 });
    try {
      const { engine } = ctx;
      const woodIdx = engine.paletteStore.getMaterial('mat_wood').maskIndex;
      const metalIdx = engine.paletteStore.getMaterial('mat_metal').maskIndex;
      const mask = engine.layerStore.getLayerSemanticMask('layer_01');

      // S0: blank
      const img0 = cloneImageData(engine.getActiveLayerImageData());
      const mask0 = mask.cloneData();

      // S1: Paint wide wood bar (x=20..100, y=60)
      engine.selectMaterial('mat_wood');
      engine.setBrushSize(20);
      drawPenStroke(engine, [{ x: 20, y: 60 }, { x: 100, y: 60 }]);
      const img1 = cloneImageData(engine.getActiveLayerImageData());
      const mask1 = mask.cloneData();
      assertEqual(mask.get(30, 60), woodIdx);
      assertEqual(mask.get(60, 60), woodIdx);

      // S2: Repaint center (x=55..75, y=60) with metal -> strictly disjoint reassignment
      engine.selectMaterial('mat_metal');
      engine.setBrushSize(20);
      drawPenStroke(engine, [{ x: 55, y: 60 }, { x: 75, y: 60 }]);
      const img2 = cloneImageData(engine.getActiveLayerImageData());
      const mask2 = mask.cloneData();
      assertEqual(mask.get(30, 60), woodIdx, 'left wood untouched');
      assertEqual(mask.get(65, 60), metalIdx, 'repainted center reassigned to metal');
      assertEqual(mask.get(95, 60), woodIdx, 'right wood untouched');

      // S3: Erase across wood+metal boundary (x=40..68, y=60)
      engine.setTool(TOOLS.ERASER);
      engine.setBrushSize(26);
      drawPenStroke(engine, [{ x: 40, y: 60 }, { x: 68, y: 60 }]);
      const img3 = cloneImageData(engine.getActiveLayerImageData());
      const mask3 = mask.cloneData();
      assertEqual(mask.get(55, 60), 0, 'erased boundary mask cleared to 0');
      assertEqual(img3.data[(60 * 120 + 55) * 4 + 3], 0, 'erased boundary pixel alpha 0');
      assertEqual(mask.get(20, 60), woodIdx, 'non-erased left wood still wood');
      assertEqual(mask.get(82, 60), metalIdx, 'non-erased right metal still metal');

      // Undo S3 -> S2 -> S1 -> S0 (exact lockstep!)
      engine.undo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img2, 'Undo 1 image == S2');
      assertUint16Equal(mask.data, mask2, 'Undo 1 mask == S2');

      engine.undo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img1, 'Undo 2 image == S1');
      assertUint16Equal(mask.data, mask1, 'Undo 2 mask == S1');

      engine.undo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img0, 'Undo 3 image == S0');
      assertUint16Equal(mask.data, mask0, 'Undo 3 mask == S0');

      // Redo S0 -> S1 -> S2 -> S3 (exact lockstep!)
      engine.redo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img1, 'Redo 1 image == S1');
      assertUint16Equal(mask.data, mask1, 'Redo 1 mask == S1');

      engine.redo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img2, 'Redo 2 image == S2');
      assertUint16Equal(mask.data, mask2, 'Redo 2 mask == S2');

      engine.redo();
      assertImageDataEqual(engine.getActiveLayerImageData(), img3, 'Redo 3 image == S3');
      assertUint16Equal(mask.data, mask3, 'Redo 3 mask == S3');
    } finally {
      ctx.cleanup();
    }
  });

  test('23. (#6) Different layers assign different materials at identical (x, y); renaming a material leaves masks & other materials intact', () => {
    const ctx = createMatTestEngine({ width: 100, height: 100 });
    try {
      const { engine } = ctx;
      const woodIdx = engine.paletteStore.getMaterial('mat_wood').maskIndex;
      const metalIdx = engine.paletteStore.getMaterial('mat_metal').maskIndex;

      engine.setBrushSize(16);
      engine.selectMaterial('mat_wood');
      drawPenStroke(engine, [{ x: 40, y: 50 }, { x: 60, y: 50 }]);

      engine.addLayer({ name: '飾りレイヤー' });
      engine.selectMaterial('mat_metal');
      drawPenStroke(engine, [{ x: 40, y: 50 }, { x: 60, y: 50 }]);

      const m1 = engine.layerStore.getLayerSemanticMask('layer_01');
      const m2 = engine.layerStore.getLayerSemanticMask('layer_02');
      assertEqual(m1.get(50, 50), woodIdx, 'layer_01 (50,50) is wood');
      assertEqual(m2.get(50, 50), metalIdx, 'layer_02 (50,50) is metal');

      const m1Before = m1.cloneData();
      const m2Before = m2.cloneData();
      const metalBefore = engine.paletteStore.getMaterial('mat_metal');

      // Rename mat_wood and change its prompt
      engine.updateMaterial('mat_wood', {
        name: '古い杉材',
        prompt: 'aged dark cedar wood with fine scratches',
      });

      assertUint16Equal(m1.data, m1Before, 'renaming wood must not change layer_01 mask');
      assertUint16Equal(m2.data, m2Before, 'renaming wood must not change layer_02 mask');

      const metalAfter = engine.paletteStore.getMaterial('mat_metal');
      assertEqual(metalAfter.name, metalBefore.name, 'metal name untouched');
      assertEqual(metalAfter.prompt, metalBefore.prompt, 'metal prompt untouched');
      assertEqual(metalAfter.maskIndex, metalBefore.maskIndex, 'metal maskIndex untouched');

      const l1Export = engine.layerStore.exportLayerMaterials('layer_01');
      const l2Export = engine.layerStore.exportLayerMaterials('layer_02');
      assertEqual(l1Export.length, 1);
      assertEqual(l1Export[0].id, 'mat_wood');
      assertEqual(l1Export[0].name, '古い杉材');
      assertEqual(l2Export.length, 1);
      assertEqual(l2Export[0].id, 'mat_metal');
      assertEqual(l2Export[0].name, metalBefore.name);
    } finally {
      ctx.cleanup();
    }
  });

  test('24. (#6) API export matches docs/api/spec.md (global/negative/materials/PNG IHDR) and keeps region_mask_png_base64 distinct', () => {
    const ctx = createMatTestEngine({ width: 64, height: 64 });
    try {
      const { engine } = ctx;
      const sample = createWoodMetalSample(engine, { sameColor: true, withLassoRegion: true });
      const payload = sample.apiPayload;

      assertEqual(payload.layer_id, 'layer_01');
      assertEqual(payload.width, 64);
      assertEqual(payload.height, 64);
      assert(payload.global_prompt.includes('pop dark illustration'), 'global_prompt exported');
      assert(payload.negative_prompt.includes('watermark'), 'negative_prompt exported');
      assertEqual(payload.materials.length, 2, 'wood and metal exported');

      // Validate canonical 64x64 8-bit RGBA PNG IHDR for both material masks and separate region mask
      const verifyPng64 = (b64, label) => {
        assert(typeof b64 === 'string' && b64.length > 20 && !b64.startsWith('data:'), `${label}: raw Base64`);
        const bytes = decodeBase64Bytes(b64);
        assertEqual(bytes[0], 0x89, `${label}: PNG magic`);
        assertEqual(readUint32BE(bytes, 16), 64, `${label}: width=64`);
        assertEqual(readUint32BE(bytes, 20), 64, `${label}: height=64`);
        assertEqual(bytes[24], 8, `${label}: bitDepth=8`);
        assertEqual(bytes[25], 6, `${label}: colorType=6 RGBA`);
      };

      verifyPng64(payload.image_png_base64, 'image');
      verifyPng64(payload.materials[0].mask_png_base64, 'mat_wood mask');
      verifyPng64(payload.materials[1].mask_png_base64, 'mat_metal mask');
      verifyPng64(payload.region_mask_png_base64, 'region mask');

      // Verify disjoint binary RGBA values directly from SemanticMaskBuffer
      const mask = engine.layerStore.getLayerSemanticMask('layer_01');
      const woodIdx = engine.paletteStore.getMaterial('mat_wood').maskIndex;
      const metalIdx = engine.paletteStore.getMaterial('mat_metal').maskIndex;
      const woodRgba = mask.buildBinaryMaskRgba(woodIdx);
      const metalRgba = mask.buildBinaryMaskRgba(metalIdx);
      let overlap = 0;
      let woodPx = 0;
      let metalPx = 0;
      for (let i = 0; i < 64 * 64; i += 1) {
        const wIn = woodRgba[i * 4 + 3] === 255;
        const mIn = metalRgba[i * 4 + 3] === 255;
        if (wIn) {
          assertEqual(woodRgba[i * 4], 255, 'canonical inside R=255');
          woodPx += 1;
        }
        if (mIn) metalPx += 1;
        if (wIn && mIn) overlap += 1;
      }
      assertEqual(woodPx, 768, 'wood mask exact 24x32=768 px');
      assertEqual(metalPx, 768, 'metal mask exact 24x32=768 px');
      assertEqual(overlap, 0, 'material masks strictly disjoint');

      // Without lasso mask, region_mask_png_base64 is null while materials[] remain intact
      const wholePayload = engine.layerStore.exportLayerApiInput('layer_01');
      assertEqual(wholePayload.region_mask_png_base64, null, 'whole canvas region_mask is null');
      assertEqual(wholePayload.materials.length, 2, 'materials still exported when region_mask is null');

      // Mismatched region mask size throws RangeError
      const badMask = document.createElement('canvas');
      badMask.width = 32;
      badMask.height = 32;
      let threw = false;
      try {
        engine.layerStore.exportLayerApiInput('layer_01', { regionMaskCanvas: badMask });
      } catch {
        threw = true;
      }
      assert(threw, 'mismatched regionMaskCanvas dimensions must throw');
    } finally {
      ctx.cleanup();
    }
  });

  test('25. (#6) Lossless palette & semantic mask serialization round-trip for #14 save/reload', () => {
    const ctx = createMatTestEngine({ width: 64, height: 64 });
    try {
      const { engine } = ctx;
      const sample = createWoodMetalSample(engine, { sameColor: true });
      const origJson = JSON.stringify(sample.persistenceSnapshot);
      const origMask = engine.layerStore.getLayerSemanticMask('layer_01').cloneData();

      // Simulate closing & reopening into a brand-new blank document with different palette state
      engine.newDocument(64, 64);
      engine.paletteStore.setGlobalPrompt('wiped');
      engine.paletteStore.setNegativePrompt('wiped');
      engine.paletteStore.updateMaterial('mat_wood', { name: 'wiped', color: '#000000' });

      // Restore from JSON
      engine.importPaletteAndMasks(JSON.parse(origJson));

      assertEqual(
        engine.paletteStore.globalPrompt,
        'pop dark illustration, clean vector shading, game prop asset',
        'globalPrompt restored'
      );
      assertEqual(
        engine.paletteStore.negativePrompt,
        'photorealistic, blurry, watermark, text, lowres',
        'negativePrompt restored'
      );
      assertEqual(engine.paletteStore.getMaterial('mat_wood').name, 'Wood Handle');
      assertEqual(engine.paletteStore.getMaterial('mat_metal').name, 'Metal Ornament');
      assertEqual(engine.paletteStore.getMaterial('mat_metal').color, '#8B5A2B');
      assertUint16Equal(
        engine.layerStore.getLayerSemanticMask('layer_01').data,
        origMask,
        'semantic mask restored bit-for-bit after JSON reload'
      );
    } finally {
      ctx.cleanup();
    }
  });

  test('26. (#6 / #29 note) documentEpoch rejects pre-newDocument() preview responses at identical layer_01 / rev 0', () => {
    const ctx = createMatTestEngine({ width: 64, height: 64 });
    try {
      const { engine } = ctx;
      const epoch1 = engine.layerStore.documentEpoch;
      assertEqual(epoch1, 1, 'initial documentEpoch is 1');

      // Reset to a brand-new 64x64 document -> layer_01 is back at editRevision 0, but documentEpoch is 2!
      engine.newDocument(64, 64);
      const epoch2 = engine.layerStore.documentEpoch;
      assertEqual(epoch2, 2, 'newDocument increments documentEpoch');

      const pv = document.createElement('canvas');
      pv.width = 64;
      pv.height = 64;

      const stale = engine.applyLayerPreview('layer_01', 0, pv, { documentEpoch: epoch1 });
      assertEqual(stale.accepted, false, 'pre-reset preview rejected');
      assertEqual(stale.reason, 'stale_document_epoch');

      const fresh = engine.applyLayerPreview('layer_01', 0, pv, { documentEpoch: epoch2 });
      assertEqual(fresh.accepted, true, 'current documentEpoch preview accepted');
    } finally {
      ctx.cleanup();
    }
  });

  test('27. (#6) PalettePanel interactive SV+Hue PointerEvent picker, global prompts, and material switching', () => {
    const ctx = createMatTestEngine({ width: 64, height: 64 });
    const host = document.createElement('div');
    document.getElementById('test-sandbox').appendChild(host);
    const panel = createPalettePanel(ctx.engine);
    host.appendChild(panel.element);

    try {
      const globalInput = panel.element.querySelector('#input-global-prompt');
      const negInput = panel.element.querySelector('#input-negative-prompt');
      const hueSlider = panel.element.querySelector('#input-hue-slider');
      const svCanvas = panel.element.querySelector('#sv-picker-canvas');
      const addBtn = panel.element.querySelector('#btn-material-add');
      const overlayCb = panel.element.querySelector('#input-show-semantic-overlay');

      // Edit global & negative prompts separately
      globalInput.value = 'vector cel shading';
      globalInput.dispatchEvent(new Event('input', { bubbles: true }));
      negInput.value = 'blurry, text';
      negInput.dispatchEvent(new Event('input', { bubbles: true }));
      assertEqual(ctx.engine.paletteStore.globalPrompt, 'vector cel shading');
      assertEqual(ctx.engine.paletteStore.negativePrompt, 'blurry, text');

      // Pick pure green via Hue=120 + top-right of SV canvas (S=1, V=1)
      hueSlider.value = '120';
      hueSlider.dispatchEvent(new Event('input', { bubbles: true }));
      const rect = svCanvas.getBoundingClientRect();
      svCanvas.dispatchEvent(
        makePointerEvent('pointerdown', {
          pointerId: 11,
          pointerType: 'pen',
          clientX: rect.left + (rect.width || 220),
          clientY: rect.top,
          pressure: 0.5,
          buttons: 1,
        })
      );
      svCanvas.dispatchEvent(
        makePointerEvent('pointerup', {
          pointerId: 11,
          pointerType: 'pen',
          clientX: rect.left + (rect.width || 220),
          clientY: rect.top,
          pressure: 0,
          buttons: 0,
        })
      );
      assertEqual(ctx.engine.paletteStore.getActiveMaterial().color, '#00FF00', 'SV+Hue picker updates active material color');
      assertEqual(ctx.engine.brushColor, '#00FF00', 'brush color synced with SV+Hue picker');

      // Add a new material with the exact same #00FF00 color via button
      const beforeLen = ctx.engine.paletteStore.getMaterials().length;
      addBtn.click();
      assertEqual(ctx.engine.paletteStore.getMaterials().length, beforeLen + 1, 'material added via UI');
      assertEqual(ctx.engine.paletteStore.getActiveMaterial().color, '#00FF00', 'new material keeps selected SV+Hue color');

      // Toggle semantic overlay checkbox
      overlayCb.checked = true;
      overlayCb.dispatchEvent(new Event('change', { bubbles: true }));
      assertEqual(ctx.engine.showSemanticOverlay, true, 'semantic mask overlay toggled on');
    } finally {
      panel.destroy();
      host.remove();
      ctx.cleanup();
    }
  });
}
