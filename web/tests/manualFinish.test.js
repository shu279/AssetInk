/**
 * In-browser ES Module test suite for AssetInk Issue #13
 * (Whole-canvas & Lasso Manual Finish Generation, Zoom/Pan/DPR-invariant Lasso Mask,
 * Non-Destructive Candidate Review & Compare, Mid-Generation Stale Guard,
 * Single-Step Undo/Redo Masked Commit, Post-Commit Draw/Erase & Next-Generation Composite,
 * Reference Image Select/Clear UI, and #14/#15 Handoff Hooks/Sample).
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import { checkHealth, getCapabilities, normalizeServerUrl } from '../src/api/client.js';
import { ConnectionManager } from '../src/editor/connectionManager.js';
import { AutoPreviewScheduler } from '../src/editor/autoPreviewScheduler.js';
import { LassoTool, mountLassoToolButton } from '../src/editor/lassoTool.js';
import {
  ManualFinishController,
  FINISH_SCOPES,
  COMPARE_MODES,
  createBeforeAfterCommitSample,
} from '../src/editor/manualFinishController.js';
import { mountEditorPanels } from '../src/editor/connectionPanel.js';
import {
  makePointerEvent,
  createOffscreenSandbox,
  enqueueTestSuite,
} from './pointerTestHelper.js';

function assert(condition, message) {
  if (!condition) {
    throw new Error(message || 'Assertion failed');
  }
}

function assertEqual(actual, expected, message) {
  if (actual !== expected) {
    throw new Error(
      `${message || 'assertEqual'}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`
    );
  }
}

function cloneImageData(img) {
  return new ImageData(new Uint8ClampedArray(img.data), img.width, img.height);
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
        `${message} at (${x}, ${y}) ch=${ch}: expected ${expected.data[i]}, got ${actual.data[i]}`
      );
    }
  }
}

function getPixel(img, x, y) {
  const idx = (y * img.width + x) * 4;
  return [img.data[idx], img.data[idx + 1], img.data[idx + 2], img.data[idx + 3]];
}

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
  };
}

function makeCanvasWithRect(width, height, rect, fillStyle) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = fillStyle;
  ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
  return canvas;
}

function makePngWithRectBase64(width, height, rect, fillStyle) {
  return stripPngDataUrlPrefix(makeCanvasWithRect(width, height, rect, fillStyle).toDataURL('image/png'));
}

function makeJsonResponse(status, bodyObj) {
  const textBody = JSON.stringify(bodyObj);
  return {
    status,
    ok: status >= 200 && status < 300,
    async text() {
      return textBody;
    },
    async json() {
      return JSON.parse(textBody);
    },
  };
}

function makeHealthBody() {
  return {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'mock',
    server_name: 'assetink-mock-server',
    model_loaded: true,
    active_jobs: 0,
    queued_jobs: 0,
    gpu: { available: false, device_name: 'CPU (mock)', vram_total_mb: null, vram_used_mb: null },
    uptime_ms: 800,
    error: null,
  };
}

function makeCapabilitiesBody() {
  return {
    api_version: '0.1.0',
    server_kind: 'mock',
    coordinate_system: {
      origin: 'top_left',
      pixel_center_offset: 0.5,
      alpha_mode: 'straight',
      image_format: 'png_rgba_8bit',
      mask_format: 'png_rgba_white_alpha_or_gray_8bit',
    },
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048, recommended_multiple: 8 },
    modes: {
      preview: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 4, strength: 0.55, guidance_scale: 1.5, seed: 42 },
        limits: {
          steps: { min: 1, max: 20 },
          strength: { min: 0.05, max: 1.0 },
          guidance_scale: { min: 0.0, max: 15.0 },
        },
      },
      finish: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 24, strength: 0.65, guidance_scale: 7.0, seed: 42 },
        limits: {
          steps: { min: 1, max: 60 },
          strength: { min: 0.05, max: 1.0 },
          guidance_scale: { min: 0.0, max: 20.0 },
        },
      },
    },
    reference_image: { supported: true, modes: ['style'], weight_min: 0.0, weight_max: 1.0, default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features: { cancellation: true, stage_timings: true, mock_fault_injection: true },
  };
}

function makeFinishSuccess(reqPayload, pngBase64, { width = 64, height = 64 } = {}) {
  return {
    api_version: '0.1.0',
    request_id: reqPayload.request_id,
    layer_id: reqPayload.layer_id,
    edit_revision: reqPayload.edit_revision,
    mode: reqPayload.mode,
    status: 'completed',
    width,
    height,
    image_png_base64: pngBase64,
    applied_settings: {
      mode: reqPayload.mode,
      steps: 24,
      strength: 0.65,
      guidance_scale: 7.0,
      seed: 42,
      negative_prompt_applied: Boolean(reqPayload.negative_prompt),
      reference_image_applied: Boolean(reqPayload.reference_image),
      region_mask_applied: Boolean(reqPayload.region_mask_png_base64),
      material_ids_applied: Array.isArray(reqPayload.materials) ? reqPayload.materials.map((m) => m.id) : [],
      model_id: 'mock-stylizer-v1',
    },
    timings: { queue_ms: 0.3, preprocess_ms: 1.2, gpu_ms: 35.0, encode_ms: 1.5, total_ms: 38.0 },
    warnings: [],
  };
}

function dispatchCanvasPath(engine, displayCanvas, canvasPoints, { pointerType = 'pen', pointerId = 51 } = {}) {
  const first = engine.canvasToScreen(canvasPoints[0][0], canvasPoints[0][1]);
  displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', { clientX: first.clientX, clientY: first.clientY, pointerId, pointerType })
  );
  for (let i = 1; i < canvasPoints.length; i += 1) {
    const pt = engine.canvasToScreen(canvasPoints[i][0], canvasPoints[i][1]);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: pt.clientX, clientY: pt.clientY, pointerId, pointerType })
    );
  }
  const last = engine.canvasToScreen(
    canvasPoints[canvasPoints.length - 1][0],
    canvasPoints[canvasPoints.length - 1][1]
  );
  displayCanvas.dispatchEvent(
    makePointerEvent('pointerup', {
      clientX: last.clientX,
      clientY: last.clientY,
      pointerId,
      pointerType,
      pressure: 0,
    })
  );
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function createManualFinishHarness({ width = 64, height = 64, fetchImpl = null, initialDpr = 2 } = {}) {
  const sandbox = createOffscreenSandbox('manual-finish-test-sandbox', { width: 480, height: 400 });

  const host = document.createElement('div');
  const vpEl = document.createElement('div');
  vpEl.style.width = '320px';
  vpEl.style.height = '240px';
  vpEl.style.position = 'relative';

  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.width = '100%';
  displayCanvas.style.height = '100%';
  vpEl.appendChild(displayCanvas);

  const topbarSlot = document.createElement('div');
  const toolRailSlot = document.createElement('div');
  const generationSlot = document.createElement('div');
  // Mirror app.js core brush tool button + updateUI state listener registered before mountLassoToolButton
  const mockBrushBtn = document.createElement('button');
  mockBrushBtn.type = 'button';
  mockBrushBtn.className = 'tool-btn is-active';
  mockBrushBtn.dataset.tool = TOOLS.BRUSH;
  host.appendChild(mockBrushBtn);
  host.appendChild(vpEl);
  host.appendChild(topbarSlot);
  host.appendChild(toolRailSlot);
  host.appendChild(generationSlot);
  sandbox.appendChild(host);

  let currentDpr = initialDpr;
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
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const unsubMockAppUi = engine.on('state', (st) => {
    mockBrushBtn.classList.toggle('is-active', st.tool === TOOLS.BRUSH);
  });

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    slots: { topbar: topbarSlot, toolRail: toolRailSlot, generation: generationSlot },
    registerPanel(slotName, el) {
      const target = this.slots[slotName];
      target.appendChild(el);
      return () => {
        if (el.parentNode === target) target.removeChild(el);
      };
    },
  };

  const manager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    fetchImpl,
    storage: createMemoryStorage(),
  });

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager: manager,
    autoStart: false,
  });

  const lassoTool = new LassoTool({
    engine,
    layerStore: engine.layerStore,
    root: host,
  });

  const manualFinish = new ManualFinishController({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager: manager,
    lassoTool,
  });

  const lassoBtn = mountLassoToolButton({ app, lassoTool, root: host });
  const panels = mountEditorPanels({
    app,
    manager,
    autoPreview,
    lassoTool,
    manualFinish,
    paletteStore: engine.paletteStore,
    root: host,
  });

  return {
    host,
    engine,
    displayCanvas,
    manager,
    autoPreview,
    lassoTool,
    manualFinish,
    lassoBtn,
    panels,
    toolRailSlot,
    generationSlot,
    mockBrushBtn,
    setDpr(next) {
      currentDpr = next;
    },
    cleanup() {
      unsubMockAppUi();
      manualFinish.destroy();
      lassoBtn.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      panels.destroy();
      manager.destroy();
      engine.destroy();
      host.remove();
    },
  };
}

const mfTests = [];
function test(name, fn) {
  mfTests.push({ name, fn });
}

test('1. 全体生成と投げ縄部分生成の候補表示・比較・キャンセル・停止・通信失敗で元絵が不変', async () => {
  let behavior = 'ok';
  let slowDeferred = null;
  const finishPng = makePngWithRectBase64(64, 64, { x: 0, y: 0, width: 64, height: 64 }, 'rgba(220, 90, 170, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.includes('/jobs/') && url.endsWith('/cancel')) {
      return makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: 'stopped',
        status: 'cancelled',
        previous_state: 'running',
        cancelled: true,
      });
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      if (behavior === 'net_fail') throw new TypeError('Failed to fetch');
      if (behavior === 'oom') {
        return makeJsonResponse(503, {
          api_version: '0.1.0',
          error_code: 'GPU_OUT_OF_MEMORY',
          message: 'Simulated OOM',
          retryable: true,
          request_id: payload.request_id,
          details: {},
        });
      }
      if (behavior === 'slow') {
        slowDeferred = createDeferred();
        return slowDeferred.promise;
      }
      return makeJsonResponse(200, makeFinishSuccess(payload, finishPng, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    // Pause auto-preview to verify manual finish still runs cleanly while paused!
    h.manager.setAutoPreviewPaused(true);

    // Draw initial wood + metal sketch
    h.engine.setBrushColor('#8B5A2B');
    h.engine.setBrushSize(8);
    dispatchCanvasPath(h.engine, h.displayCanvas, [[10, 32], [54, 32]]);
    const origImg = cloneImageData(h.engine.getActiveLayerImageData());
    const origRev = h.engine.layerStore.getActiveLayer().editRevision;
    const origUndo = h.engine.history.getState().undoCount;

    // A) Whole-canvas candidate displayed + compare toggle + cancel -> original untouched!
    const wholeRes = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(wholeRes.status, 'ready', 'whole candidate ready');
    assertEqual(h.manualFinish.canConfirm(), true, 'candidate confirmable');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'showing whole candidate must not change original');
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, origRev, 'editRevision unchanged');
    assertEqual(h.engine.history.getState().undoCount, origUndo, 'undo history unchanged');

    // Toggle before/after compare mode
    assertEqual(h.manualFinish.toggleCompareOriginal(), COMPARE_MODES.ORIGINAL, 'compare toggled to original');
    assertEqual(h.manualFinish.toggleCompareOriginal(), COMPARE_MODES.CANDIDATE, 'compare toggled back to candidate');

    await h.manualFinish.cancelCandidate();
    assertEqual(h.manualFinish.candidate, null, 'candidate discarded');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'cancel leaves original identical');

    // B) Lasso partial candidate displayed + cancel -> original untouched!
    h.lassoTool.setPolygon([[32, 16], [56, 16], [56, 48], [32, 48]]);
    const lassoRes = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.LASSO });
    assertEqual(lassoRes.status, 'ready', 'lasso candidate ready');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'showing lasso candidate must not change original');
    await h.manualFinish.cancelCandidate();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'cancelling lasso candidate keeps original intact');

    // C) Mid-flight stop -> original untouched!
    behavior = 'slow';
    const slowP = h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    await Promise.resolve();
    await h.manager.stopGeneration();
    slowDeferred.resolve(makeJsonResponse(200, makeFinishSuccess({ request_id: 'late', layer_id: 'layer_01', edit_revision: origRev, mode: 'finish' }, finishPng)));
    const stopOut = await slowP;
    assert(stopOut.status === 'cancelled' || stopOut.status === 'stale', `stopped cleanly (${stopOut.status})`);
    assertEqual(h.manualFinish.candidate, null, 'stopped request produced no candidate');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'stop leaves original identical');

    // D) Server OOM & network disconnect -> original untouched!
    behavior = 'oom';
    const oomOut = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(oomOut.status, 'error', 'OOM fails cleanly');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'OOM leaves original identical');

    behavior = 'net_fail';
    const netOut = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(netOut.status, 'error', 'network drop fails cleanly');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), origImg, 'network drop leaves original identical');
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, origRev, 'editRevision still unchanged');
  } finally {
    h.cleanup();
  }
});

test('2. ズーム・パン・DPR変化中の Apple Pencil 投げ縄輪郭が元倍率・通常表示と完全一致（座標不変性）', async () => {
  const h = createManualFinishHarness({ width: 64, height: 64, initialDpr: 2 });
  try {
    const revBefore = h.engine.layerStore.getActiveLayer().editRevision;

    // Simulate Sidecar zoomed-in + panned + DPR changed viewport
    h.engine.setZoom(2.5);
    h.engine.panBy(36, -22);
    h.setDpr(1);
    h.engine.syncViewportSize('sidecar-dpr-change');

    // Activate Lasso tool and trace ornament bounds (x=32..56, y=16..48) using Apple Pencil PointerEvents
    h.lassoTool.activate();
    assertEqual(h.lassoTool.isActive(), true, 'lasso tool activated');
    assertEqual(h.lassoBtn.btnLasso.classList.contains('is-active'), true, 'lasso button highlighted');
    assertEqual(h.mockBrushBtn.classList.contains('is-active'), false, 'brush button unhighlighted while lasso active');

    // Zoom & pan while Lasso is active must NOT re-highlight the underlying brush button (#16 finding)
    h.engine.setZoom(3.0);
    h.engine.panBy(-8, 12);
    assertEqual(h.lassoBtn.btnLasso.classList.contains('is-active'), true, 'lasso button stays highlighted after zoom/pan');
    assertEqual(h.mockBrushBtn.classList.contains('is-active'), false, 'brush button stays unhighlighted after zoom/pan');
    h.engine.setZoom(2.5);
    h.engine.panBy(8, -12);

    dispatchCanvasPath(
      h.engine,
      h.displayCanvas,
      [
        [32, 16],
        [56, 16],
        [56, 48],
        [32, 48],
        [32, 16],
      ],
      { pointerType: 'pen', pointerId: 61 }
    );

    // Tracing with lasso MUST NOT draw onto drawingCanvas or bump editRevision!
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, revBefore, 'lasso did not paint brush stroke');
    assertEqual(h.lassoTool.hasSelection(), true, 'lasso mask created');

    // Reset zoom to 100% and restore DPR=2 (simulating returning to normal view)
    h.setDpr(2);
    h.engine.syncViewportSize('sidecar-return');
    h.engine.resetZoom100();
    h.engine.fitToViewport();

    // Verify canonical binary RGBA mask aligns with exact canvas pixels (32..55, 16..47)!
    const maskCanvas = h.lassoTool.getRegionMaskCanvas();
    assertEqual(maskCanvas.width, 64, 'mask width matches canvas');
    assertEqual(maskCanvas.height, 64, 'mask height matches canvas');
    const maskImg = maskCanvas.getContext('2d').getImageData(0, 0, 64, 64);

    // Every single pixel must be strictly canonical binary (255,255,255,255) or (0,0,0,0)
    for (let i = 0; i < maskImg.data.length; i += 4) {
      const a = maskImg.data[i + 3];
      assert(a === 0 || a === 255, `canonical binary alpha expected, got ${a}`);
      if (a === 255) {
        assertEqual(maskImg.data[i], 255, 'inside R=255');
        assertEqual(maskImg.data[i + 1], 255, 'inside G=255');
        assertEqual(maskImg.data[i + 2], 255, 'inside B=255');
      }
    }

    // Center of ornament inside (44, 32) is selected; wooden handle (16, 32) & outside (4, 4) are unselected
    assertEqual(getPixel(maskImg, 44, 32)[3], 255, 'ornament center selected');
    assertEqual(getPixel(maskImg, 33, 17)[3], 255, 'ornament top-left corner selected');
    assertEqual(getPixel(maskImg, 54, 46)[3], 255, 'ornament bottom-right corner selected');
    assertEqual(getPixel(maskImg, 16, 32)[3], 0, 'wood handle outside lasso unselected');
    assertEqual(getPixel(maskImg, 4, 4)[3], 0, 'transparent background outside lasso unselected');

    // Verify lossless #14 mask PNG Base64 export -> import round-trip
    const maskB64 = h.lassoTool.exportRegionMaskPngBase64();
    assert(typeof maskB64 === 'string' && !maskB64.startsWith('data:'), 'raw Base64 region mask');
    h.lassoTool.clearSelection();
    assertEqual(h.lassoTool.hasSelection(), false, 'selection cleared');
    const restored = await h.lassoTool.importRegionMaskFromPngBase64(maskB64);
    assertEqual(restored.ok, true, 'mask imported');
    const restoredImg = h.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64);
    assertImageDataEqual(restoredImg, maskImg, 'imported lasso mask matches exported mask bit-for-bit');

    // Deactivating Lasso restores highlight to underlying brush tool button
    h.lassoTool.deactivate();
    assertEqual(h.lassoBtn.btnLasso.classList.contains('is-active'), false, 'lasso unhighlighted on deactivate');
    assertEqual(h.mockBrushBtn.classList.contains('is-active'), true, 'brush button re-highlighted on deactivate');
  } finally {
    h.cleanup();
  }
});

test('3. 投げ縄部分確定で範囲外画素・透明部分・別レイヤーが確定前と完全一致', async () => {
  let capturedPayload = null;

  // Server returns stylized silver-gold ornament ONLY where ornament had pixels (leaving transparent pixels transparent)
  const stylizedMetalCanvas = document.createElement('canvas');
  stylizedMetalCanvas.width = 64;
  stylizedMetalCanvas.height = 64;
  const sctx = stylizedMetalCanvas.getContext('2d');
  // Paint bright green outside lasso too — client masked commit MUST clip strictly to lasso!
  sctx.fillStyle = '#00FF00';
  sctx.fillRect(0, 0, 32, 64);
  // Paint stylized metal strictly on ornament shape inside lasso (x=34..53, y=18..45) leaving margin (32..33) transparent!
  sctx.fillStyle = '#E6ECF2';
  sctx.fillRect(34, 18, 20, 28);
  const stylizedMetalB64 = stripPngDataUrlPrefix(stylizedMetalCanvas.toDataURL('image/png'));

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      capturedPayload = JSON.parse(init.body);
      return makeJsonResponse(200, makeFinishSuccess(capturedPayload, stylizedMetalB64, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ width: 64, height: 64, fetchImpl: mockFetch });
  try {
    await h.manager.connect();

    // Layer 1: wooden handle with semi-transparent edge (x=8..9 A=128) + opaque wood (x=10..31) + metal ornament (x=34..53)
    const l1 = h.engine.layerStore.getActiveLayer();
    l1.drawingCtx.fillStyle = 'rgba(139, 90, 43, 0.5)';
    l1.drawingCtx.fillRect(8, 18, 2, 28);
    l1.drawingCtx.fillStyle = '#8B5A2B';
    l1.drawingCtx.fillRect(10, 18, 22, 28);
    l1.drawingCtx.fillStyle = '#B0B8C1';
    l1.drawingCtx.fillRect(34, 18, 20, 28);
    h.engine.layerStore.incrementEditRevision(l1.id);

    // Layer 2: independent shape
    const add2 = h.engine.addLayer({ name: '別レイヤー' });
    const l2 = add2.layer;
    l2.drawingCtx.fillStyle = '#65BBE9';
    l2.drawingCtx.fillRect(4, 4, 56, 8);
    h.engine.layerStore.incrementEditRevision(l2.id);

    const l1Before = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
    const l2Before = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l2.id));

    // Switch back to layer_01 and lasso ONLY the right half (x=32..56, y=16..48)
    h.engine.setActiveLayer(l1.id);
    h.lassoTool.setPolygon([[32, 16], [56, 16], [56, 48], [32, 48]]);

    // Regenerate must preserve the visible preview outside the mask, even if the
    // server paints the whole image. A newly transparent pixel must clear the old one.
    const previous = document.createElement('canvas');
    previous.width = previous.height = 64;
    const previousCtx = previous.getContext('2d');
    previousCtx.fillStyle = '#113355';
    previousCtx.fillRect(0, 0, 64, 64);
    h.engine.applyLayerPreview(l1.id, l1.editRevision, previous, { requestId: 'preview' });
    const retry = await h.manualFinish.generateFinish({
      scope: FINISH_SCOPES.LASSO, previewOnly: true, settings: { seed: 9123 },
    });
    assertEqual(retry.status, 'ready', 'toolbar regeneration ready');
    assertEqual(capturedPayload.settings.seed, 9123, 'new seed reaches server');
    assertEqual(h.manualFinish.candidate, null, 'no second overlay candidate');
    const pixels = retry.previewCanvas.getContext('2d').getImageData(0, 0, 64, 64);
    assertEqual(getPixel(pixels, 16, 30)[0], 0x11, 'unchanged preview outside lasso');
    assertEqual(getPixel(pixels, 44, 30)[0], 0xe6, 'new result inside lasso');
    assertEqual(getPixel(pixels, 33, 30)[3], 0, 'transparent result replaces old preview');
    assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id), l1Before, 'retry does not commit');
    h.engine.clearLayerPreview(l1.id);

    const res = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.LASSO });
    assertEqual(res.status, 'ready', 'lasso finish candidate ready');
    assert(
      typeof capturedPayload.region_mask_png_base64 === 'string' && capturedPayload.region_mask_png_base64.length > 0,
      'region_mask_png_base64 sent to server'
    );

    const confirmRes = h.manualFinish.confirmCandidate();
    assertEqual(confirmRes.ok, true, 'lasso candidate confirmed');

    const l1After = h.engine.layerStore.getLayerCompositeImageData(l1.id);
    const l2After = h.engine.layerStore.getLayerCompositeImageData(l2.id);
    const maskImg = h.lassoTool.getRegionMaskCanvas().getContext('2d').getImageData(0, 0, 64, 64);

    // 1) Inside lasso ornament updated to #E6ECF2
    assertEqual(getPixel(l1After, 44, 30)[0], 0xe6, 'inside lasso R updated');
    assertEqual(getPixel(l1After, 44, 30)[1], 0xec, 'inside lasso G updated');
    assertEqual(getPixel(l1After, 44, 30)[2], 0xf2, 'inside lasso B updated');
    // 2) Transparent margin inside lasso stays (0,0,0,0)
    assertEqual(getPixel(l1After, 33, 30)[3], 0, 'transparent pixels inside lasso stay transparent');
    // 3) EVERY pixel outside lasso (including wood & semi-transparent A=128 edge & background) is byte-for-byte identical!
    for (let y = 0; y < 64; y += 1) {
      for (let x = 0; x < 64; x += 1) {
        if (getPixel(maskImg, x, y)[3] === 0) {
          const b = getPixel(l1Before, x, y);
          const a = getPixel(l1After, x, y);
          if (a[0] !== b[0] || a[1] !== b[1] || a[2] !== b[2] || a[3] !== b[3]) {
            throw new Error(`Outside-lasso pixel changed at (${x},${y}): before=${b} after=${a}`);
          }
        }
      }
    }
    // 4) Other layer (layer_02) is 100% bit-for-bit identical!
    assertImageDataEqual(l2After, l2Before, 'other layer untouched by lasso commit');
  } finally {
    h.cleanup();
  }
});

test('3b. 投げ縄の確定を取り消すと半透明の境界も元の合成画素に戻る', () => {
  const size = 256;
  const h = createManualFinishHarness({ width: size, height: size });
  try {
    const store = h.engine.layerStore;
    const layer = store.getActiveLayer();
    // Exercise rounding at every opacity, including pixels outside the selection.
    const pixels = new ImageData(new Uint8ClampedArray(size * size * 4), size, size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        pixels.data.set([x, 184, 193, y], (y * size + x) * 4);
      }
    }
    layer.drawingCtx.putImageData(pixels, 0, 0);
    const before = store.getLayerCompositeImageData(layer.id);
    const mask = document.createElement('canvas');
    mask.width = mask.height = size;
    mask.getContext('2d', { willReadFrequently: true }).fillRect(0, 0, size / 2, size);
    const source = document.createElement('canvas');
    source.width = source.height = size;
    source.getContext('2d', { willReadFrequently: true }).fillRect(0, 0, size, size);
    assert(h.engine.commitLayerGeneration(layer.id, source, { regionMaskCanvas: mask }).ok);
    const after = store.getLayerCompositeImageData(layer.id);
    assertEqual(getPixel(after, 0, 0)[3], 255, 'selected pixel committed');
    h.engine.undo();
    assertImageDataEqual(store.getLayerCompositeImageData(layer.id), before, 'semi-transparent undo');
    h.engine.redo();
    assertImageDataEqual(store.getLayerCompositeImageData(layer.id), after, 'semi-transparent redo');
  } finally {
    h.cleanup();
  }
});

test('4. 確定の1回Undo/Redo、確定後の描き足し、および消しゴムによる線と確定部分の同時消去', async () => {
  const finishPng = makePngWithRectBase64(64, 64, { x: 10, y: 10, width: 44, height: 44 }, 'rgba(180, 140, 90, 1)');
  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      return makeJsonResponse(200, makeFinishSuccess(JSON.parse(init.body), finishPng, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ width: 64, height: 64, fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    h.engine.setBrushColor('#2B6CB0');
    h.engine.setBrushSize(8);
    dispatchCanvasPath(h.engine, h.displayCanvas, [[14, 32], [50, 32]]);

    const beforeCommit = cloneImageData(h.engine.getActiveLayerImageData());
    const undoBefore = h.engine.history.getState().undoCount;

    await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    const cRes = h.manualFinish.confirmCandidate();
    assertEqual(cRes.ok, true, 'confirmed whole finish');

    // Confirm MUST be exactly 1 undo step!
    assertEqual(h.engine.history.getState().undoCount, undoBefore + 1, 'commit pushed exactly 1 undo entry');
    const afterCommit = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(getPixel(afterCommit, 20, 20)[0], 180, 'committed finish pixel present');

    // Single Undo restores pre-commit bit-for-bit; single Redo restores post-commit bit-for-bit!
    h.engine.undo();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), beforeCommit, 'single undo restores pre-commit');
    h.engine.redo();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), afterCommit, 'single redo restores committed finish');

    // Draw a new red stroke on top of committed pixels
    h.engine.setTool(TOOLS.BRUSH);
    h.engine.setBrushColor('#DC2626');
    h.engine.setBrushSize(6);
    dispatchCanvasPath(h.engine, h.displayCanvas, [[16, 44], [48, 44]]);
    const afterDrawOnTop = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(getPixel(afterDrawOnTop, 32, 44)[0], 0xdc, 'new stroke painted over committed art');
    assertEqual(getPixel(afterDrawOnTop, 32, 20)[0], 180, 'committed art remains alongside new stroke');

    // Erase across BOTH committed finish (y=20) AND new stroke (y=44) simultaneously!
    h.engine.setTool(TOOLS.ERASER);
    h.engine.setBrushSize(10);
    dispatchCanvasPath(h.engine, h.displayCanvas, [[32, 16], [32, 50]]);
    const afterErase = h.engine.getActiveLayerImageData();
    assertEqual(getPixel(afterErase, 32, 20)[3], 0, 'eraser removed committed AI pixels');
    assertEqual(getPixel(afterErase, 32, 44)[3], 0, 'eraser removed newly drawn stroke simultaneously');

    // Undo erase restores BOTH committed AI pixels and newly drawn stroke!
    h.engine.undo();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), afterDrawOnTop, 'undo erase restores both committed & drawing');
  } finally {
    h.cleanup();
  }
});

test('5. 生成中・確定前の元絵編集・レイヤー削除による古い候補の確定拒否 (stale_revision / layer_deleted)', async () => {
  const finishPng = makePngWithRectBase64(64, 64, { x: 8, y: 8, width: 48, height: 48 }, 'rgba(200, 60, 120, 1)');
  let inflight = null;

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.includes('/jobs/') && url.endsWith('/cancel')) {
      return makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: 'cancelled',
        status: 'cancelled',
        previous_state: 'running',
        cancelled: true,
      });
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      if (payload.global_prompt === 'slow') {
        const d = createDeferred();
        inflight = { d, payload };
        return d.promise;
      }
      return makeJsonResponse(200, makeFinishSuccess(payload, finishPng, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ width: 64, height: 64, fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    dispatchCanvasPath(h.engine, h.displayCanvas, [[12, 20], [48, 20]]); // rev 1

    // Case A: User edits canvas WHILE manual finish is in-flight!
    const slowPromise = h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE, globalPrompt: 'slow' });
    await Promise.resolve();
    assert(inflight !== null, 'finish request in flight');

    // Draw a new stroke (rev -> 2) while server is still processing rev 1!
    dispatchCanvasPath(h.engine, h.displayCanvas, [[12, 44], [48, 44]]);
    const rev2Snapshot = cloneImageData(h.engine.getActiveLayerImageData());

    inflight.d.resolve(makeJsonResponse(200, makeFinishSuccess(inflight.payload, finishPng, { width: 64, height: 64 })));
    const slowRes = await slowPromise;
    assertEqual(slowRes.status, 'stale_candidate', 'mid-generation edit marks candidate stale');
    assertEqual(h.manualFinish.canConfirm(), false, 'stale candidate cannot be confirmed');
    assertEqual(
      h.generationSlot.querySelector('#editor-btn-finish-confirm'),
      null,
      'Server does not include the old Manual Finish controls'
    );
    const badConfirm = h.manualFinish.confirmCandidate();
    assertEqual(badConfirm.ok, false, 'confirmCandidate refuses stale candidate');
    assertEqual(badConfirm.reason, 'stale_revision', 'refusal reason is stale_revision');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), rev2Snapshot, 'newer rev 2 drawing untouched');

    // Case B: Candidate arrives fresh, THEN user edits before confirming!
    const freshRes = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE, globalPrompt: 'fast' });
    assertEqual(freshRes.status, 'ready', 'fresh candidate ready');
    assertEqual(h.manualFinish.canConfirm(), true, 'fresh candidate confirmable initially');

    dispatchCanvasPath(h.engine, h.displayCanvas, [[20, 12], [20, 52]]); // rev -> 3
    const rev3Snapshot = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(h.manualFinish.canConfirm(), false, 'post-arrival edit invalidates candidate immediately');
    assertEqual(h.manualFinish.confirmCandidate().reason, 'stale_revision', 'confirm refused after post-arrival edit');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), rev3Snapshot, 'rev 3 drawing untouched');

    // Case C: Target layer deleted while candidate is awaiting confirmation!
    const l2 = h.engine.addLayer({ name: '一時レイヤー' });
    dispatchCanvasPath(h.engine, h.displayCanvas, [[14, 30], [50, 30]]);
    const l2Res = await h.manualFinish.generateFinish({ layerId: l2.layer.id, scope: FINISH_SCOPES.WHOLE });
    assertEqual(l2Res.status, 'ready');
    h.engine.deleteLayer(l2.layer.id);
    assertEqual(h.manualFinish.canConfirm(), false, 'deleted layer candidate cannot confirm');
    assertEqual(h.manualFinish.confirmCandidate().reason, 'layer_deleted', 'reason is layer_deleted');
  } finally {
    h.cleanup();
  }
});

test('6. 確定後の次生成に「確定済みの絵＋描き足し線」が両方入り、古い候補や遅れたプレビューが混ざらない', async () => {
  const sentPayloads = [];
  let slowPreviewDeferred = null;
  const finishPng1 = makePngWithRectBase64(64, 64, { x: 8, y: 8, width: 48, height: 48 }, 'rgba(100, 170, 210, 1)');
  const stalePreviewPng = makePngWithRectBase64(64, 64, { x: 0, y: 0, width: 64, height: 64 }, 'rgba(255, 0, 255, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.includes('/jobs/') && url.endsWith('/cancel')) {
      return makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: 'cancelled',
        status: 'cancelled',
        previous_state: 'running',
        cancelled: true,
      });
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      sentPayloads.push(payload);
      if (payload.mode === 'preview') {
        slowPreviewDeferred = createDeferred();
        return slowPreviewDeferred.promise;
      }
      return makeJsonResponse(200, makeFinishSuccess(payload, finishPng1, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ width: 64, height: 64, fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    dispatchCanvasPath(h.engine, h.displayCanvas, [[14, 24], [50, 24]]); // rev 1

    // Start a slow auto-preview for rev 1 before manual finish commit
    const prevTick = h.autoPreview.tick();
    assertEqual(prevTick.dispatched.length, 1, 'auto-preview for rev 1 in-flight');

    // Run & confirm manual finish (rev -> 2)
    await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(h.manualFinish.confirmCandidate().ok, true, 'confirmed finish #1');

    // Late auto-preview from rev 1 arrives AFTER commit -> MUST be discarded!
    slowPreviewDeferred.resolve(
      makeJsonResponse(200, makeFinishSuccess(sentPayloads[0], stalePreviewPng, { width: 64, height: 64 }))
    );
    await prevTick.promises[0];
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'late pre-commit preview never applied');

    // Draw a new stroke on top of committed finish #1 (rev -> 3)
    h.engine.setBrushColor('#DC2626');
    dispatchCanvasPath(h.engine, h.displayCanvas, [[16, 48], [48, 48]]);
    const expectedNextInputB64 = h.engine.layerStore.exportLayerPngBase64('layer_01');
    const compImg = h.engine.getActiveLayerImageData();
    assertEqual(getPixel(compImg, 20, 20)[0], 100, 'composite contains committed finish #1');
    assertEqual(getPixel(compImg, 32, 48)[0], 0xdc, 'composite contains newly drawn stroke');

    // Run next generation -> sent image MUST equal exact composite of committed + new stroke!
    const nextRes = await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(nextRes.status, 'ready', 'next finish generation succeeded');
    const lastPayload = sentPayloads[sentPayloads.length - 1];
    assertEqual(lastPayload.edit_revision, 3, 'sent latest edit_revision 3');
    assertEqual(
      lastPayload.image_png_base64,
      expectedNextInputB64,
      'next generation input includes BOTH committed result and newly added stroke with zero stale preview'
    );
  } finally {
    h.cleanup();
  }
});

test('7. 参考画像UI（設定・重み変更・解除で文章のみ復帰）と #14/#15 引き継ぎフック・作例', async () => {
  const sentPayloads = [];
  const finishPng = makePngWithRectBase64(64, 64, { x: 8, y: 8, width: 48, height: 48 }, 'rgba(70, 190, 150, 1)');
  const refPng = makePngWithRectBase64(32, 32, { x: 0, y: 0, width: 32, height: 32 }, 'rgba(240, 200, 80, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      sentPayloads.push(payload);
      return makeJsonResponse(200, makeFinishSuccess(payload, finishPng, { width: 64, height: 64 }));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createManualFinishHarness({ width: 64, height: 64, fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    dispatchCanvasPath(h.engine, h.displayCanvas, [[14, 32], [50, 32]]);

    // Set reference image + adjust weight slider via UI
    h.engine.paletteStore.setReferenceImage({ image_png_base64: refPng, mode: 'style', weight: 0.6 });
    const weightSlider = h.generationSlot.querySelector('#editor-input-ref-weight');
    weightSlider.value = '75';
    weightSlider.dispatchEvent(new Event('input', { bubbles: true }));
    assertEqual(h.engine.paletteStore.referenceImage.weight, 0.75, 'reference weight updated via UI');

    // Run finish via #15 reusable hook runFinishForLayer() -> reference_image included
    const hookRun = await h.manualFinish.runFinishForLayer('layer_01', { scope: FINISH_SCOPES.WHOLE });
    assertEqual(hookRun.status, 'ready', '#15 runFinishForLayer returned ready candidate');
    assert(sentPayloads[0].reference_image && sentPayloads[0].reference_image.weight === 0.75, 'reference_image sent');
    assertEqual(hookRun.confirm().ok, true, '#15 hook confirm() succeeded');

    // Click Clear Reference Image button -> next generation omits reference_image (text-only!)
    h.generationSlot.querySelector('#editor-btn-ref-clear').click();
    assertEqual(h.engine.paletteStore.referenceImage, null, 'reference image cleared to null');
    await h.manualFinish.generateFinish({ scope: FINISH_SCOPES.WHOLE });
    assertEqual(sentPayloads[1].reference_image, undefined, 'cleared reference image returns to text-only generation');

    // Verify #14/#15 deterministic before/after commit handoff sample
    const sample = createBeforeAfterCommitSample(h.engine);
    assertEqual(sample.width, 64);
    assertEqual(sample.height, 64);
    assertEqual(sample.layer2Unchanged, true, 'sample layer_02 preserved untouched');
    assertEqual(sample.unconfirmedPreviewPresent, true, 'sample has active unconfirmed preview');
    assert(
      sample.beforeCommitPngBase64 !== sample.afterCommitPngBase64,
      'sample before vs after commit differ'
    );
    // Crucial for #14/#15: exported layer PNG MUST NOT contain the bright-magenta unconfirmed preview!
    const exportedNow = h.engine.layerStore.exportLayerPngBase64(sample.layer1Id);
    assertEqual(exportedNow, sample.afterCommitPngBase64, 'unconfirmed preview excluded from PNG export');
  } finally {
    h.cleanup();
  }
});

// --- Optional Live Server Test (works with mock_server AND #11 gpu_server --backend stub!) ---
function getLiveUrl() {
  try {
    const p = new URLSearchParams(window.location.search).get('liveMock');
    if (p && p !== '1' && p !== 'true') return normalizeServerUrl(p);
  } catch {
    // Fallback
  }
  return 'http://127.0.0.1:18000';
}

function isLiveRequired() {
  try {
    const p = new URLSearchParams(window.location.search).get('requireLiveMock');
    return p === '1' || p === 'true';
  } catch {
    return false;
  }
}

async function probeLive(url) {
  try {
    await checkHealth(url, { timeoutMs: 1200 });
    await getCapabilities(url, { timeoutMs: 1200 });
    return true;
  } catch {
    return false;
  }
}

function buildLiveTests(liveUrl) {
  return [
    {
      name: `Live-MF-1. 実サーバー (${liveUrl}) 投げ縄部分仕上げ確定・範囲外不変・1回Undo/Redo`,
      async fn() {
        const h = createManualFinishHarness({ width: 64, height: 64 });
        try {
          const existing = h.manager.getServers().find((s) => s.url === liveUrl);
          const srv =
            existing || h.manager.registerServer({ name: 'Live Server', url: liveUrl, kindHint: 'mock' });
          await h.manager.selectServer(srv.id, { autoConnect: true });

          const l1 = h.engine.layerStore.getActiveLayer();
          l1.drawingCtx.fillStyle = '#8B5A2B';
          l1.drawingCtx.fillRect(8, 16, 24, 32);
          l1.drawingCtx.fillStyle = '#B0B8C1';
          l1.drawingCtx.fillRect(32, 16, 24, 32);
          h.engine.layerStore.incrementEditRevision(l1.id);
          const before = cloneImageData(h.engine.getActiveLayerImageData());

          h.lassoTool.setPolygon([[32, 16], [56, 16], [56, 48], [32, 48]]);
          const gen = await h.manualFinish.generateFinish({
            scope: FINISH_SCOPES.LASSO,
            globalPrompt: 'pop dark game asset illustration',
          });
          assertEqual(gen.status, 'ready', 'live lasso finish candidate ready');
          assertImageDataEqual(h.engine.getActiveLayerImageData(), before, 'live candidate review non-destructive');

          assertEqual(h.manualFinish.confirmCandidate().ok, true, 'live lasso candidate confirmed');
          const after = h.engine.getActiveLayerImageData();
          // Outside-lasso wood pixel (16, 32) and transparent corner (2, 2) must stay identical
          assertEqual(getPixel(after, 16, 32)[0], 0x8b, 'outside wood R preserved');
          assertEqual(getPixel(after, 16, 32)[1], 0x5a, 'outside wood G preserved');
          assertEqual(getPixel(after, 16, 32)[2], 0x2b, 'outside wood B preserved');
          assertEqual(getPixel(after, 2, 2)[3], 0, 'transparent background preserved');

          h.engine.undo();
          assertImageDataEqual(h.engine.getActiveLayerImageData(), before, 'live commit undone in 1 step');
        } finally {
          h.cleanup();
        }
      },
    },
  ];
}

function ensureSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('manual-finish-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'manual-finish-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk 手動仕上げ・投げ縄確定 テストスイート（Issue #13）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'manual-finish-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'manual-finish-test-results';
  resultsEl.className = 'results';

  const liveSummaryEl = document.createElement('div');
  liveSummaryEl.id = 'manual-finish-live-summary';
  liveSummaryEl.className = 'summary';
  liveSummaryEl.style.marginTop = '12px';
  liveSummaryEl.textContent = 'ライブサーバーを確認中...';

  const liveResultsEl = document.createElement('ul');
  liveResultsEl.id = 'manual-finish-live-results';
  liveResultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  section.appendChild(liveSummaryEl);
  section.appendChild(liveResultsEl);
  container.appendChild(section);
  return section;
}

async function executeList(list, resultsEl) {
  resultsEl.innerHTML = '';
  const report = { passed: 0, failed: 0, total: list.length, details: [] };
  for (const t of list) {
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
  return report;
}

async function runManualFinishTests() {
  ensureSection();
  const summaryEl = document.getElementById('manual-finish-test-summary');
  const resultsEl = document.getElementById('manual-finish-test-results');

  const report = await executeList(mfTests, resultsEl);
  summaryEl.textContent = `結果 (Issue #13 モック検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_MANUAL_FINISH_TEST_RESULTS__ = report;

  const liveSummaryEl = document.getElementById('manual-finish-live-summary');
  const liveResultsEl = document.getElementById('manual-finish-live-results');
  const liveUrl = getLiveUrl();
  const reachable = await probeLive(liveUrl);

  if (!reachable) {
    if (isLiveRequired()) {
      liveSummaryEl.classList.add('is-fail');
      liveSummaryEl.textContent = `FAIL — ライブサーバー (${liveUrl}) に接続できません（requireLiveMock=1 指定）`;
      window.__ASSETINK_MANUAL_FINISH_LIVE_TEST_RESULTS__ = { passed: 0, failed: 1, skipped: 0, total: 1, liveUrl };
    } else {
      liveSummaryEl.textContent = `SKIP — ${liveUrl} が未起動のため省略しました（起動コマンド: python3 -m server.mock_server --host 127.0.0.1 --port 18000）`;
      window.__ASSETINK_MANUAL_FINISH_LIVE_TEST_RESULTS__ = { passed: 0, failed: 0, skipped: 1, total: 0, liveUrl };
    }
    return;
  }

  const liveReport = await executeList(buildLiveTests(liveUrl), liveResultsEl);
  liveSummaryEl.textContent = `ライブ結果 (Issue #13 · ${liveUrl}): ${liveReport.passed} / ${liveReport.total} 成功（失敗: ${liveReport.failed}）`;
  liveSummaryEl.classList.add(liveReport.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_MANUAL_FINISH_LIVE_TEST_RESULTS__ = { ...liveReport, skipped: 0, liveUrl };
}

enqueueTestSuite(runManualFinishTests);
