/**
 * In-browser ES Module test suite for AssetInk Issue #14
 * (Lossless Project Save/Load, Separate Drawing & Committed RGBA Straight-Alpha Restoration,
 * Semantic Masks, Lasso Region Mask, Palette/Prompts/Reference Image, Secret & Transient
 * Exclusion, Offline & Connected Zero Auto-Generation on Load, Post-Load Re-Edit & Re-Save,
 * Corrupted-File Atomic Preservation, Zoom/Pan/DPR Sidecar Invariance, and Storage Panel UI).
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import { ConnectionManager } from '../src/editor/connectionManager.js';
import { AutoPreviewScheduler } from '../src/editor/autoPreviewScheduler.js';
import { LassoTool } from '../src/editor/lassoTool.js';
import {
  ManualFinishController,
  FINISH_SCOPES,
  createBeforeAfterCommitSample,
} from '../src/editor/manualFinishController.js';
import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  PROJECT_FILE_EXTENSION,
  assertProjectContainsNoSecretsOrTransient,
  serializeProject,
  serializeProjectToJson,
  validateAndParseProject,
  loadProjectIntoApp,
  initStorage,
} from '../src/storage/index.js';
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

function assertDeepEqual(actual, expected, message) {
  const a = JSON.stringify(actual);
  const b = JSON.stringify(expected);
  if (a !== b) {
    throw new Error(`${message || 'assertDeepEqual'}:\nexpected: ${b}\nactual:   ${a}`);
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

function assertUint16Equal(actual, expected, message = 'Uint16Array mismatch') {
  assertEqual(actual.length, expected.length, `${message} (length)`);
  for (let i = 0; i < actual.length; i += 1) {
    if (actual[i] !== expected[i]) {
      throw new Error(`${message} at index ${i}: expected ${expected[i]}, got ${actual[i]}`);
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

function makePngBase64(width, height, fillStyle = '#336699') {
  const cv = makeCanvasWithRect(width, height, { x: 2, y: 2, width: width - 4, height: height - 4 }, fillStyle);
  return stripPngDataUrlPrefix(cv.toDataURL('image/png'));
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

function dispatchCanvasStroke(engine, displayCanvas, canvasPoints, { pointerType = 'pen', pointerId = 71 } = {}) {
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

function captureFullDocumentSnapshot(app) {
  const ls = app.layerStore;
  const ps = app.paletteStore;
  return {
    width: ls.width,
    height: ls.height,
    activeLayerId: ls.activeLayerId,
    historyState: app.engine.history.getState(),
    layers: ls.getLayers().map((layer) => ({
      id: layer.id,
      name: layer.name,
      visible: layer.visible,
      opacity: layer.opacity,
      autoPreviewEnabled: layer.autoPreviewEnabled,
      editRevision: layer.editRevision,
      drawing: cloneImageData(ls.getLayerDrawingImageData(layer.id)),
      committed: cloneImageData(ls.getLayerCommittedImageData(layer.id)),
      composite: cloneImageData(ls.getLayerCompositeImageData(layer.id)),
      semanticMask: layer.semanticMask.cloneData(),
    })),
    regionMaskBase64: app.lassoTool ? app.lassoTool.exportRegionMaskPngBase64() : null,
    regionMaskImageData:
      app.lassoTool && app.lassoTool.getRegionMaskCanvas()
        ? cloneImageData(
            app.lassoTool
              .getRegionMaskCanvas()
              .getContext('2d', { willReadFrequently: true })
              .getImageData(0, 0, ls.width, ls.height)
          )
        : null,
    paletteState: ps.getState(),
    manualFinishScope: app.manualFinish ? app.manualFinish.getState().scope : null,
    brush: {
      size: app.engine.brushSize,
      opacity: app.engine.brushOpacity,
      color: app.engine.brushColor,
      pressureAffectsSize: app.engine.pressureAffectsSize,
    },
    showPreviews: app.engine.showPreviews,
    showSemanticOverlay: app.engine.showSemanticOverlay,
  };
}

function assertFullDocumentSnapshotEqual(actual, expected, label = 'snapshot') {
  assertEqual(actual.width, expected.width, `${label}: width`);
  assertEqual(actual.height, expected.height, `${label}: height`);
  assertEqual(actual.activeLayerId, expected.activeLayerId, `${label}: activeLayerId`);
  assertEqual(actual.layers.length, expected.layers.length, `${label}: layer count`);

  for (let i = 0; i < expected.layers.length; i += 1) {
    const a = actual.layers[i];
    const e = expected.layers[i];
    assertEqual(a.id, e.id, `${label}: layer[${i}] id`);
    assertEqual(a.name, e.name, `${label}: layer[${i}] name`);
    assertEqual(a.visible, e.visible, `${label}: layer[${i}] visible`);
    assertEqual(a.opacity, e.opacity, `${label}: layer[${i}] opacity`);
    assertEqual(a.autoPreviewEnabled, e.autoPreviewEnabled, `${label}: layer[${i}] autoPreviewEnabled`);
    assertEqual(a.editRevision, e.editRevision, `${label}: layer[${i}] editRevision`);
    assertImageDataEqual(a.drawing, e.drawing, `${label}: ${e.id} drawingCanvas`);
    assertImageDataEqual(a.committed, e.committed, `${label}: ${e.id} committedCanvas`);
    assertImageDataEqual(a.composite, e.composite, `${label}: ${e.id} compositeCanvas`);
    assertUint16Equal(a.semanticMask, e.semanticMask, `${label}: ${e.id} semanticMask`);
  }

  assertEqual(actual.regionMaskBase64, expected.regionMaskBase64, `${label}: regionMaskBase64`);
  if (expected.regionMaskImageData) {
    assert(actual.regionMaskImageData, `${label}: regionMaskImageData present`);
    assertImageDataEqual(actual.regionMaskImageData, expected.regionMaskImageData, `${label}: regionMask pixels`);
  } else {
    assertEqual(actual.regionMaskImageData, null, `${label}: regionMaskImageData absent`);
  }

  assertDeepEqual(actual.paletteState, expected.paletteState, `${label}: paletteState`);
  assertEqual(actual.manualFinishScope, expected.manualFinishScope, `${label}: manualFinishScope`);
  assertDeepEqual(actual.brush, expected.brush, `${label}: brush`);
  assertEqual(actual.showPreviews, expected.showPreviews, `${label}: showPreviews`);
  assertEqual(actual.showSemanticOverlay, expected.showSemanticOverlay, `${label}: showSemanticOverlay`);
}

function createStorageHarness({ width = 64, height = 64, fetchImpl = null, initialDpr = 2 } = {}) {
  const sandbox = createOffscreenSandbox('storage-test-sandbox', { width: 480, height: 360 });
  sandbox.innerHTML = '';

  const viewportElement = document.createElement('div');
  viewportElement.style.cssText = 'width:400px;height:300px;position:relative;';
  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.cssText = 'width:100%;height:100%;display:block;';
  viewportElement.appendChild(displayCanvas);

  const storageSlot = document.createElement('div');
  storageSlot.id = 'storage-test-panel-slot';

  sandbox.appendChild(viewportElement);
  sandbox.appendChild(storageSlot);

  let currentDpr = initialDpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width,
    height,
    dprProvider: () => currentDpr,
  });

  const fetchCalls = [];
  const wrappedFetch = async (url, init = {}) => {
    fetchCalls.push({ url: String(url), method: init.method || 'GET', body: init.body || null });
    if (fetchImpl) {
      return fetchImpl(url, init);
    }
    throw new Error(`Unexpected network fetch while offline: ${url}`);
  };

  const memoryStorage = createMemoryStorage();
  const connectionManager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    fetchImpl: wrappedFetch,
    storage: memoryStorage,
  });

  const autoPreview = new AutoPreviewScheduler({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    intervalMs: 5000,
    autoStart: false,
  });

  const lassoTool = new LassoTool({
    engine,
    layerStore: engine.layerStore,
    root: sandbox,
  });

  const manualFinish = new ManualFinishController({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager,
    lassoTool,
  });

  const downloads = [];
  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    history: engine.history,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    slots: { storage: storageSlot },
    registerPanel(slotName, element) {
      if (slotName !== 'storage') throw new Error(`Unexpected slot ${slotName}`);
      storageSlot.appendChild(element);
      return () => {
        if (element.parentNode === storageSlot) storageSlot.removeChild(element);
      };
    },
  };

  const storageHandle = initStorage(app, {
    root: sandbox,
    downloadImpl: (jsonText, filename) => {
      const entry = { filename, jsonText, byteLength: new Blob([jsonText]).size };
      downloads.push(entry);
      return entry;
    },
  });

  return {
    app,
    engine,
    displayCanvas,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    storageHandle,
    fetchCalls,
    downloads,
    setDpr(nextDpr) {
      currentDpr = nextDpr;
      engine.syncViewportSize('test-dpr-change');
    },
    cleanup() {
      storageHandle.destroy();
      manualFinish.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      connectionManager.destroy();
      engine.destroy();
      sandbox.innerHTML = '';
    },
  };
}

function populateRichSampleProject(h) {
  const { engine, lassoTool, manualFinish, connectionManager } = h;
  const sample = createBeforeAfterCommitSample(engine);

  // Add semi-transparent pixels on layer_01 drawingCanvas AND committedCanvas to verify straight alpha
  const l1 = engine.layerStore.getLayer(sample.layer1Id);
  const l2 = engine.layerStore.getLayer(sample.layer2Id);

  l1.drawingCtx.save();
  l1.drawingCtx.fillStyle = 'rgba(220, 38, 38, 0.45)';
  l1.drawingCtx.fillRect(10, 4, 12, 8);
  l1.drawingCtx.restore();

  l1.committedCtx.save();
  l1.committedCtx.fillStyle = 'rgba(43, 108, 176, 0.6)';
  l1.committedCtx.fillRect(4, 52, 16, 8);
  l1.committedCtx.restore();

  // Assign distinct semantic masks on BOTH layers (including wood + metal on layer_01, and a 3rd material on layer_02)
  const woodMat = engine.paletteStore.getMaterial('mat_wood');
  const metalMat = engine.paletteStore.getMaterial('mat_metal');
  const gemAdd = engine.addMaterial({
    id: 'mat_gem',
    name: '宝石パーツ',
    prompt: 'translucent sapphire crystal gem, crisp facet highlights',
    color: '#2563EB',
    paletteColors: ['#2563EB', '#60A5FA', '#1E3A8A'],
    opacity: 0.85,
  });
  assertEqual(gemAdd.ok, true, 'added mat_gem');
  const gemMat = engine.paletteStore.getMaterial('mat_gem');
  // Select second swatch on mat_gem to verify exact swatch order preservation too!
  engine.selectMaterialPaletteColor('mat_gem', '#60A5FA');

  for (let y = 16; y < 48; y += 1) {
    for (let x = 8; x < 32; x += 1) l1.semanticMask.set(x, y, woodMat.maskIndex);
    for (let x = 32; x < 56; x += 1) l1.semanticMask.set(x, y, metalMat.maskIndex);
  }
  for (let y = 4; y < 12; y += 1) {
    for (let x = 10; x < 54; x += 1) l2.semanticMask.set(x, y, gemMat.maskIndex);
  }

  engine.layerStore.incrementEditRevision(l1.id);
  engine.layerStore.incrementEditRevision(l2.id);

  // Customize layer ordering, visibility, autoPreviewEnabled, and active layer
  engine.setLayerAutoPreview(l1.id, true);
  engine.setLayerVisible(l2.id, false);
  engine.setLayerAutoPreview(l2.id, false);
  engine.moveLayer(l2.id, 0); // layer_02 bottom, layer_01 top!
  engine.setActiveLayer(l1.id);

  // Re-attach unmistakable bright-magenta unconfirmed display-only preview on layer_01
  const previewCanvas = makeCanvasWithRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#FF00FF');
  const prevRes = engine.applyLayerPreview(l1.id, l1.editRevision, previewCanvas, {
    documentEpoch: engine.layerStore.documentEpoch,
    requestId: 'sample-unconfirmed-preview-req',
  });
  assertEqual(prevRes.accepted, true, 'unconfirmed preview attached');

  // Attach unmistakable bright-green unconfirmed manual-finish candidate AND connection overlay preview
  const candidateCanvas = makeCanvasWithRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#00FF00');
  manualFinish.candidate = {
    requestId: 'unconfirmed-finish-req-999',
    layerId: l1.id,
    baseEditRevision: l1.editRevision,
    documentEpoch: engine.layerStore.documentEpoch,
    connectionEpoch: connectionManager.getConnectionEpoch(),
    scope: FINISH_SCOPES.LASSO,
    regionMaskCanvas: null,
    width: 64,
    height: 64,
    imagePngBase64: stripPngDataUrlPrefix(candidateCanvas.toDataURL('image/png')),
    candidateCanvas,
    maskedPreviewCanvas: null,
    timings: { total_ms: 42 },
    appliedSettings: null,
    warnings: [],
    stale: false,
    staleReason: null,
    receivedAt: Date.now(),
  };
  connectionManager.lastPreview = {
    requestId: 'conn-preview-req-777',
    layerId: l1.id,
    editRevision: l1.editRevision,
    mode: 'preview',
    width: 64,
    height: 64,
    imagePngBase64: stripPngDataUrlPrefix(previewCanvas.toDataURL('image/png')),
    previewCanvas,
  };

  // Set active lasso selection polygon
  const polyRes = lassoTool.setPolygon([
    { x: 32, y: 16 },
    { x: 56, y: 16 },
    { x: 56, y: 48 },
    { x: 32, y: 48 },
  ]);
  assertEqual(polyRes.ok, true, 'lasso polygon set');

  // Set reference image (different dimensions 48x32 from 64x64 canvas!)
  const refPng = makePngBase64(48, 32, '#F59E0B');
  engine.paletteStore.setReferenceImage({
    image_png_base64: refPng,
    mode: 'style',
    weight: 0.72,
  });

  // Set non-secret UI settings
  manualFinish.setScope(FINISH_SCOPES.LASSO);
  engine.setBrushSize(18);
  engine.setBrushOpacity(0.75);
  engine.setBrushColor('#DC2626');
  engine.setPressureAffectsSize(true);
  engine.setShowSemanticOverlay(true);
  engine.render();

  return sample;
}

const storageTests = [
  {
    name: 'ST-1. createBeforeAfterCommitSample 完全往復（オフライン・描画/確定分離・透過α・マスク・投げ縄・パレット・参考画像・未確定/機密除外）',
    async fn() {
      const h = createStorageHarness({ width: 64, height: 64, initialDpr: 2 });
      try {
        populateRichSampleProject(h);
        // A live picker color is independent from the saved swatches, even across reloads.
        const wood = h.engine.paletteStore.getMaterial('mat_wood');
        const swatches = [...wood.paletteColors, '#86423A', '#FFEFCF'];
        h.engine.addMaterialPaletteColor(wood.id, '#86423A');
        h.engine.addMaterialPaletteColor(wood.id, '#FFEFCF');
        h.engine.updateMaterial(wood.id, { color: '#123456' });
        assertDeepEqual(wood.paletteColors, swatches, 'picker preserves the five saved colors');
        const beforeSnap = captureFullDocumentSnapshot(h.app);

        // Verify unconfirmed preview & candidate exist BEFORE save
        assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), true, 'preview present before save');
        assert(h.manualFinish.getState().candidate !== null, 'candidate present before save');
        assertEqual(h.connectionManager.isConnected(), false, 'server disconnected (offline)');

        // Serialize project
        const jsonText = serializeProjectToJson(h.app, { savedAt: '2026-12-31T05:30:00.000Z' });
        const rawObj = JSON.parse(jsonText);

        assertEqual(rawObj.format, PROJECT_FORMAT, 'format identifier');
        assertEqual(rawObj.schema_version, PROJECT_SCHEMA_VERSION, 'schema version');
        assertProjectContainsNoSecretsOrTransient(rawObj);

        // Confirm zero transient / secret leaks in JSON text
        assert(!jsonText.includes('127.0.0.1:18000'), 'server URL excluded');
        assert(!jsonText.includes('sample-unconfirmed-preview-req'), 'preview requestId excluded');
        assert(!jsonText.includes('unconfirmed-finish-req-999'), 'candidate requestId excluded');
        assert(!jsonText.includes('conn-preview-req-777'), 'connection overlay requestId excluded');

        // Reset to completely different blank document (simulating browser close & reopen!)
        h.setDpr(1);
        h.engine.newDocument(128, 96);
        h.engine.paletteStore.setGlobalPrompt('');
        h.engine.paletteStore.setNegativePrompt('');
        h.engine.paletteStore.setReferenceImage(null);
        h.lassoTool.clearSelection();
        h.engine.setBrushSize(6);

        // Load offline
        const loadRes = await loadProjectIntoApp(h.app, jsonText);
        assertEqual(loadRes.ok, true, `offline load succeeded: ${loadRes.message || ''}`);
        assertEqual(h.fetchCalls.length, 0, 'ZERO network calls during offline save & load');

        // Verify zero leaked previews/candidates and clean Undo/Redo stack
        assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'no preview restored');
        assertEqual(h.engine.layerStore.hasFreshPreview('layer_02'), false, 'no preview on layer_02');
        assertEqual(h.manualFinish.getState().candidate, null, 'no candidate restored');
        assertEqual(h.connectionManager.lastPreview, null, 'no connection overlay restored');
        assertEqual(h.engine.history.canUndo(), false, 'undo stack reset on load');
        assertEqual(h.engine.history.canRedo(), false, 'redo stack reset on load');

        // Verify pixel-for-pixel equality across EVERY layer (drawing, committed, composite, semanticMask),
        // lasso regionMask, layer z-order/visibility/autoPreview, palette, prompts, referenceImage, settings!
        const afterSnap = captureFullDocumentSnapshot(h.app);
        assertFullDocumentSnapshotEqual(afterSnap, beforeSnap, 'ST-1 roundtrip');

        // Explicitly double-check no magenta (#FF00FF) or green (#00FF00) leaked at transparent corner (2, 2)
        const l1Comp = h.engine.layerStore.getLayerCompositeImageData('layer_01');
        assertDeepEqual(getPixel(l1Comp, 2, 2), [0, 0, 0, 0], 'transparent corner stays transparent');
        // Semi-transparent drawing pixel (12, 6) preserved
        const semiDraw = getPixel(h.engine.layerStore.getLayerDrawingImageData('layer_01'), 12, 6);
        assert(semiDraw[3] > 0 && semiDraw[3] < 255, `semi-transparent alpha preserved: ${semiDraw[3]}`);
        // Semi-transparent committed pixel (8, 54) preserved
        const semiComm = getPixel(h.engine.layerStore.getLayerCommittedImageData('layer_01'), 8, 54);
        assert(semiComm[3] > 0 && semiComm[3] < 255, `semi-transparent committed alpha preserved: ${semiComm[3]}`);
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'ST-2. サーバー接続＆自動プレビュー有効状態でも読み込み直後は生成APIを一切呼ばず、再編集時のみ再開する',
    async fn() {
      let generateCalls = [];
      const mockFetch = async (url, init = {}) => {
        const u = String(url);
        if (u.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
        if (u.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
        if (u.endsWith('/generate')) {
          const body = JSON.parse(init.body);
          generateCalls.push(body);
          return makeJsonResponse(200, {
            api_version: '0.1.0',
            request_id: body.request_id,
            layer_id: body.layer_id,
            edit_revision: body.edit_revision,
            mode: body.mode,
            status: 'completed',
            width: 64,
            height: 64,
            image_png_base64: body.image_png_base64,
            applied_settings: { mode: body.mode },
            timings: { queue_ms: 0.1, preprocess_ms: 0.2, gpu_ms: 5.0, encode_ms: 0.3, total_ms: 5.6 },
            warnings: [],
          });
        }
        return makeJsonResponse(404, { error_code: 'NOT_FOUND' });
      };

      const h = createStorageHarness({ width: 64, height: 64, fetchImpl: mockFetch });
      try {
        populateRichSampleProject(h);
        const jsonText = serializeProjectToJson(h.app);

        // Connect to mock server with auto-preview ACTIVE (not paused!)
        const connRes = await h.connectionManager.connect();
        assertEqual(connRes.ok, true, 'connected to mock server');
        h.connectionManager.setAutoPreviewPaused(false);
        assertEqual(h.connectionManager.isGeneratable(), true, 'server is generatable');

        generateCalls = [];
        const loadRes = await loadProjectIntoApp(h.app, jsonText);
        assertEqual(loadRes.ok, true, 'loaded while connected');

        // Run multiple auto-preview ticks immediately after load -> MUST dispatch ZERO requests!
        const tick1 = h.autoPreview.tick({ reason: 'interval' });
        const tick2 = h.autoPreview.tick({ reason: 'interval' });
        assertEqual(tick1.dispatched.length, 0, 'tick1 dispatched 0 after load');
        assertEqual(tick2.dispatched.length, 0, 'tick2 dispatched 0 after load');
        assertEqual(generateCalls.length, 0, 'ZERO /generate calls on project load');

        // Now edit a material prompt used on layer_01 (without drawing!) -> auto-preview detects change!
        h.engine.updateMaterial('mat_wood', { prompt: 'weathered dark oak wood grain' });
        const tickPrompt = h.autoPreview.tick({ reason: 'interval' });
        assertEqual(tickPrompt.dispatched.length, 1, 'prompt edit on loaded layer_01 triggers preview');
        assertEqual(tickPrompt.dispatched[0].layerId, 'layer_01', 'only affected ON layer dispatched');
        await Promise.all(tickPrompt.promises);
        assertEqual(generateCalls.length, 1, '1 /generate call after prompt edit');

        // Next tick without further edits -> skipped again
        const tickClean = h.autoPreview.tick({ reason: 'interval' });
        assertEqual(tickClean.dispatched.length, 0, 'subsequent tick skipped when unchanged');

        // Draw a new stroke on layer_01 -> auto-preview detects stroke!
        h.engine.setTool(TOOLS.BRUSH);
        h.engine.setActiveLayer('layer_01');
        dispatchCanvasStroke(h.engine, h.displayCanvas, [[14, 22], [26, 22]]);
        const tickStroke = h.autoPreview.tick({ reason: 'interval' });
        assertEqual(tickStroke.dispatched.length, 1, 'new stroke after load triggers preview');
        await Promise.all(tickStroke.promises);
        assertEqual(generateCalls.length, 2, '2nd /generate call after new stroke');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'ST-3. 読み込み後の描き足し・両キャンバス同時消しゴム＋Undo・レイヤー追加ID非衝突・素材変更・再保存/再読込',
    async fn() {
      const h = createStorageHarness({ width: 64, height: 64 });
      try {
        populateRichSampleProject(h);
        // Add layer_03 and layer_04, then delete layer_02 and layer_03 so saved IDs are non-contiguous [layer_01, layer_04]
        const l3 = h.engine.addLayer({ name: '一時3' });
        const l4 = h.engine.addLayer({ name: '残す4' });
        l4.layer.drawingCtx.fillStyle = '#10B981';
        l4.layer.drawingCtx.fillRect(4, 4, 10, 10);
        h.engine.layerStore.incrementEditRevision(l4.layer.id);
        h.engine.deleteLayer('layer_02');
        h.engine.deleteLayer(l3.layer.id);
        h.engine.setActiveLayer('layer_01');

        const firstJson = serializeProjectToJson(h.app);
        h.engine.newDocument(64, 64);

        const load1 = await loadProjectIntoApp(h.app, firstJson);
        assertEqual(load1.ok, true, 'first reload succeeded');

        // 1. Add a new layer after reload -> ID must be monotonic ("layer_05", never colliding with layer_04!)
        const added = h.engine.addLayer({ name: '追記レイヤー' });
        assertEqual(added.ok, true, 'addLayer after reload succeeded');
        assertEqual(added.layer.id, 'layer_05', 'monotonic layer_id preserved across save/load');

        // 2. Switch back to layer_01, draw a new stroke with a new material
        h.engine.setActiveLayer('layer_01');
        const addMat = h.engine.addMaterial({
          name: '革ベルト',
          prompt: 'stitched dark leather strap, matte texture',
          color: '#7C2D12',
          paletteColors: ['#7C2D12', '#9A3412'],
          opacity: 1.0,
        });
        assertEqual(addMat.ok, true, 'added new material after reload');
        h.engine.setTool(TOOLS.BRUSH);
        h.engine.setBrushSize(6);
        dispatchCanvasStroke(h.engine, h.displayCanvas, [[10, 10], [24, 10]]);

        // 3. Erase across BOTH committed metal pixels (42, 26) AND drawing highlight (42, 26) simultaneously!
        const beforeEraseDraw = cloneImageData(h.engine.layerStore.getLayerDrawingImageData('layer_01'));
        const beforeEraseComm = cloneImageData(h.engine.layerStore.getLayerCommittedImageData('layer_01'));
        const beforeEraseMask = h.engine.layerStore.getLayer('layer_01').semanticMask.cloneData();
        assert(getPixel(beforeEraseDraw, 42, 26)[3] > 0, 'drawing pixel present at (42,26) before erase');
        assert(getPixel(beforeEraseComm, 42, 26)[3] > 0, 'committed pixel present at (42,26) before erase');

        h.engine.setTool(TOOLS.ERASER);
        h.engine.setBrushSize(8);
        dispatchCanvasStroke(h.engine, h.displayCanvas, [[40, 26], [46, 26]]);

        assertEqual(
          getPixel(h.engine.layerStore.getLayerDrawingImageData('layer_01'), 42, 26)[3],
          0,
          'eraser cleared restored drawingCanvas at (42,26)'
        );
        assertEqual(
          getPixel(h.engine.layerStore.getLayerCommittedImageData('layer_01'), 42, 26)[3],
          0,
          'eraser cleared restored committedCanvas simultaneously at (42,26)'
        );
        assertEqual(
          h.engine.layerStore.getLayer('layer_01').semanticMask.get(42, 26),
          0,
          'eraser cleared semanticMask at (42,26)'
        );

        // Undo eraser -> BOTH drawing and committed + semantic mask restored bit-for-bit!
        h.engine.undo();
        assertImageDataEqual(
          h.engine.layerStore.getLayerDrawingImageData('layer_01'),
          beforeEraseDraw,
          'undo restored drawingCanvas after reload'
        );
        assertImageDataEqual(
          h.engine.layerStore.getLayerCommittedImageData('layer_01'),
          beforeEraseComm,
          'undo restored committedCanvas after reload'
        );
        assertUint16Equal(
          h.engine.layerStore.getLayer('layer_01').semanticMask.cloneData(),
          beforeEraseMask,
          'undo restored semanticMask after reload'
        );
        // Redo eraser so the erase is included in re-save!
        h.engine.redo();

        // 4. Modify existing material + reference image weight, then re-save and re-load
        h.engine.updateMaterial('mat_wood', { name: '濃い杉の木', prompt: 'aged dark cedar wood' });
        h.engine.paletteStore.setReferenceImage({
          ...h.engine.paletteStore.referenceImage,
          weight: 0.45,
        });

        const secondSnap = captureFullDocumentSnapshot(h.app);
        const secondJson = serializeProjectToJson(h.app);

        h.engine.newDocument(64, 64);
        const load2 = await loadProjectIntoApp(h.app, secondJson);
        assertEqual(load2.ok, true, 'second reload succeeded');

        const afterSecondSnap = captureFullDocumentSnapshot(h.app);
        assertFullDocumentSnapshotEqual(afterSecondSnap, secondSnap, 'ST-3 post-edit re-save/re-load');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'ST-4. 破損・不正ファイル（10種以上）は日本語理由を返し、編集中のキャンバス・履歴・設定を1ピクセルも壊さない',
    async fn() {
      const h = createStorageHarness({ width: 64, height: 64 });
      try {
        populateRichSampleProject(h);
        // Draw one real stroke so Undo stack is non-empty (verify history isn't cleared on failed load!)
        h.engine.setTool(TOOLS.BRUSH);
        dispatchCanvasStroke(h.engine, h.displayCanvas, [[20, 56], [40, 56]]);
        assert(h.engine.history.undoCount >= 1, 'undo stack non-empty before corrupted load attempts');

        const validProject = serializeProject(h.app);
        const beforeSnap = captureFullDocumentSnapshot(h.app);
        const wrongSizePng = makePngBase64(32, 32, '#FF0000');

        // Flip a byte inside a valid PNG to trigger CRC32 corruption
        const validPngStr = validProject.layers[0].drawing_png_base64;
        const bin = atob(validPngStr);
        const corruptedBytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i += 1) corruptedBytes[i] = bin.charCodeAt(i);
        corruptedBytes[corruptedBytes.length - 18] ^= 0xff;
        let corruptBin = '';
        for (let i = 0; i < corruptedBytes.length; i += 1) corruptBin += String.fromCharCode(corruptedBytes[i]);
        const flippedCrcPng = btoa(corruptBin);

        const cloneValid = () => JSON.parse(JSON.stringify(validProject));

        const badCases = [
          { label: 'empty string', input: '' },
          { label: 'truncated JSON', input: '{"format":"assetink-project","schema_version":1,' },
          { label: 'wrong format', input: JSON.stringify({ ...cloneValid(), format: 'not-assetink' }) },
          { label: 'unsupported schema_version', input: JSON.stringify({ ...cloneValid(), schema_version: 99 }) },
          { label: 'invalid canvas dimensions (too small)', input: JSON.stringify({ ...cloneValid(), canvas: { width: 16, height: 64 } }) },
          { label: 'non-integer canvas dimensions', input: JSON.stringify({ ...cloneValid(), canvas: { width: 64.5, height: 64 } }) },
          { label: 'empty layers array', input: JSON.stringify({ ...cloneValid(), layers: [] }) },
          {
            label: 'duplicate layer_id',
            input: (() => {
              const p = cloneValid();
              p.layers[1].layer_id = p.layers[0].layer_id;
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'unknown active_layer_id',
            input: JSON.stringify({ ...cloneValid(), active_layer_id: 'layer_99' }),
          },
          {
            label: 'mismatched drawing PNG dimensions',
            input: (() => {
              const p = cloneValid();
              p.layers[0].drawing_png_base64 = wrongSizePng;
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'mismatched region mask dimensions',
            input: JSON.stringify({ ...cloneValid(), region_mask_png_base64: wrongSizePng }),
          },
          {
            label: 'corrupt PNG CRC32',
            input: (() => {
              const p = cloneValid();
              p.layers[0].drawing_png_base64 = flippedCrcPng;
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'corrupt Base64 string',
            input: (() => {
              const p = cloneValid();
              p.layers[0].committed_png_base64 = '!!!not-base64!!!';
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'truncated semantic mask bytes',
            input: (() => {
              const p = cloneValid();
              p.layers[0].semantic_mask_u16_base64 = btoa('short');
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'duplicate material maskIndex',
            input: (() => {
              const p = cloneValid();
              p.palette.materials[1].maskIndex = p.palette.materials[0].maskIndex;
              return JSON.stringify(p);
            })(),
          },
          {
            label: 'corrupt referenceImage PNG',
            input: (() => {
              const p = cloneValid();
              p.palette.referenceImage.image_png_base64 = flippedCrcPng;
              return JSON.stringify(p);
            })(),
          },
        ];

        for (const tc of badCases) {
          const res = await loadProjectIntoApp(h.app, tc.input);
          assertEqual(res.ok, false, `expected failure for [${tc.label}]`);
          assert(typeof res.message === 'string' && res.message.length > 0, `error message present for [${tc.label}]`);

          // Live canvas, layers, masks, palette, AND history MUST remain 100% untouched!
          const currentSnap = captureFullDocumentSnapshot(h.app);
          assertFullDocumentSnapshotEqual(currentSnap, beforeSnap, `preserved after [${tc.label}]`);
          assertEqual(
            currentSnap.historyState.undoCount,
            beforeSnap.historyState.undoCount,
            `undo history untouched after [${tc.label}]`
          );
        }

        // Also test async decode failure (corrupt zlib stream / image onerror) BEFORE mutation!
        const decodeFailRes = await loadProjectIntoApp(h.app, JSON.stringify(validProject), {
          decodePng: () => Promise.reject(new Error('Simulated corrupt IDAT stream')),
        });
        assertEqual(decodeFailRes.ok, false, 'async PNG decode failure rejected cleanly');
        assertEqual(decodeFailRes.code, 'PNG_DECODE_FAILED', 'PNG_DECODE_FAILED code returned');
        assertFullDocumentSnapshotEqual(
          captureFullDocumentSnapshot(h.app),
          beforeSnap,
          'preserved after async PNG decode failure'
        );
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'ST-5. Storage UIパネル（保存ダウンロード・File読込・破損Fileエラー表示と元絵保持・#15書き出しスロット）',
    async fn() {
      const h = createStorageHarness({ width: 64, height: 64 });
      try {
        populateRichSampleProject(h);
        const beforeSnap = captureFullDocumentSnapshot(h.app);
        const panel = h.storageHandle.panel;

        // Verify #15 export slot exists right below save/load controls
        assert(panel.exportSlot && panel.exportSlot.id === 'storage-export-slot', '#15 export slot mounted');

        // 1. Trigger offline save via UI button with custom filename
        panel.inputProjectName.value = 'wood metal / prop';
        panel.btnSave.click();
        assertEqual(h.downloads.length, 1, 'download triggered offline');
        assertEqual(
          h.downloads[0].filename,
          `wood-metal-prop${PROJECT_FILE_EXTENSION}`,
          'sanitized .assetink.json filename'
        );
        assert(!panel.statusEl.classList.contains('is-hidden'), 'save status shown');
        assert(panel.errorBanner.classList.contains('is-hidden'), 'error banner hidden on save');
        // A browser can still be asking for permission or block the download.
        const notice = panel.statusEl.textContent;
        assert(notice.includes(h.downloads[0].filename), 'identify the requested file');
        assert(!notice.includes('Saved to disk'), 'download request does not confirm a disk write');
        assert(notice.includes('Downloads history'), 'tell the user where to check before closing');

        const savedJson = h.downloads[0].jsonText;

        // 2. Load corrupted File through UI panel -> error shown, live canvas untouched!
        const corruptFile = new File(['{broken json'], 'broken.assetink.json', { type: 'application/json' });
        const badRes = await panel.loadProjectFile(corruptFile);
        assertEqual(badRes.ok, false, 'UI rejected corrupt File');
        assert(!panel.errorBanner.classList.contains('is-hidden'), 'UI displayed error banner');
        assert(panel.errorMsgEl.textContent.includes('JSON'), 'UI showed JSON error reason');
        assertFullDocumentSnapshotEqual(
          captureFullDocumentSnapshot(h.app),
          beforeSnap,
          'UI kept canvas intact after corrupt File'
        );

        // 3. Reset canvas and load valid File through UI panel -> status shown, error cleared, pixels match!
        h.engine.newDocument(128, 128);
        const validFile = new File([savedJson], 'wood-metal-prop.assetink.json', { type: 'application/json' });
        const okRes = await panel.loadProjectFile(validFile);
        assertEqual(okRes.ok, true, 'UI loaded valid File');
        assert(panel.errorBanner.classList.contains('is-hidden'), 'error banner hidden after valid load');
        assert(!panel.statusEl.classList.contains('is-hidden'), 'status banner shown after valid load');
        assertEqual(panel.inputProjectName.value, 'wood-metal-prop', 'project name input synced from filename');
        assertFullDocumentSnapshotEqual(
          captureFullDocumentSnapshot(h.app),
          beforeSnap,
          'UI File roundtrip pixel-exact'
        );
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'ST-6. 非正方形キャンバス（96×64）・Sidecar拡大パン/DPR変化不変・参考画像なし復元',
    async fn() {
      const h = createStorageHarness({ width: 96, height: 64, initialDpr: 2 });
      try {
        // Simulate zoomed & panned iPad Sidecar (DPR=2, zoom=3.5x)
        h.engine.setZoom(3.5);
        h.engine.panBy(-45, 28);
        h.engine.paletteStore.setGlobalPrompt('clean cel-shaded prop');
        h.engine.paletteStore.setNegativePrompt('blurry');
        h.engine.paletteStore.setReferenceImage(null);

        const l1 = h.engine.layerStore.getActiveLayer();
        l1.drawingCtx.fillStyle = '#0F5474';
        l1.drawingCtx.fillRect(60, 12, 24, 40);
        h.engine.layerStore.incrementEditRevision(l1.id);

        const beforeSnap = captureFullDocumentSnapshot(h.app);
        const jsonText = serializeProjectToJson(h.app);
        const parsedCheck = validateAndParseProject(jsonText);
        assertEqual(parsedCheck.ok, true, 'non-square project validated');
        assertEqual(parsedCheck.project.width, 96, 'exact 96 width preserved regardless of zoom/DPR');
        assertEqual(parsedCheck.project.height, 64, 'exact 64 height preserved regardless of zoom/DPR');

        // Simulate disconnecting Sidecar (DPR=1), opening a different doc with a reference image set
        h.setDpr(1);
        h.engine.newDocument(64, 64);
        h.engine.paletteStore.setReferenceImage({
          image_png_base64: makePngBase64(32, 32, '#111111'),
          mode: 'style',
          weight: 0.9,
        });

        const loadRes = await loadProjectIntoApp(h.app, jsonText);
        assertEqual(loadRes.ok, true, 'reloaded non-square project at DPR=1');
        assertEqual(h.engine.paletteStore.referenceImage, null, 'absent referenceImage cleared prior ref');

        const afterSnap = captureFullDocumentSnapshot(h.app);
        assertFullDocumentSnapshotEqual(afterSnap, beforeSnap, 'ST-6 non-square Sidecar->Mac roundtrip');
      } finally {
        h.cleanup();
      }
    },
  },
];

function ensureSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('storage-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'storage-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk プロジェクト保存・読み込み テストスイート（Issue #14）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'storage-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'storage-test-results';
  resultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  container.appendChild(section);
  return section;
}

async function runStorageTests() {
  ensureSection();
  const summaryEl = document.getElementById('storage-test-summary');
  const resultsEl = document.getElementById('storage-test-results');
  resultsEl.innerHTML = '';

  const report = { passed: 0, failed: 0, total: storageTests.length, details: [] };
  for (const t of storageTests) {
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

  summaryEl.textContent = `結果 (Issue #14 保存・読み込み検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_STORAGE_TEST_RESULTS__ = report;
}

enqueueTestSuite(runStorageTests);
