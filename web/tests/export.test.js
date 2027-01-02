/**
 * In-browser ES Module test suite for AssetInk Issue #15
 * (Offline Direct Per-Layer Transparent PNG Export, Exclusion of Other Layers / Lasso /
 * Unconfirmed Previews / Candidates / Semantic Overlay / Checkerboard, Zoom/Pan/DPR Sidecar
 * Invariance, Overlapping Layer Separation & Read-Back with Multi-Background Edge Check,
 * Regenerate-and-Export Confirm Gate / Cancel / Stale / Failure Safety, Export UI Panel,
 * and #14 Save/Load x #15 Export End-to-End Pixel Equality for #16 Handoff).
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import { ConnectionManager } from '../src/editor/connectionManager.js';
import { AutoPreviewScheduler } from '../src/editor/autoPreviewScheduler.js';
import { LassoTool } from '../src/editor/lassoTool.js';
import {
  ManualFinishController,
  FINISH_SCOPES,
  COMPARE_MODES,
  createBeforeAfterCommitSample,
} from '../src/editor/manualFinishController.js';
import {
  serializeProjectToJson,
  loadProjectIntoApp,
  exportLayerDirect,
  exportAllLayersDirect,
  decodePngToImageData,
  compareLayerToExportedPng,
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

function makePngBase64(width, height, rect, fillStyle) {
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
    timings: { queue_ms: 0.2, preprocess_ms: 0.8, gpu_ms: 25.0, encode_ms: 1.0, total_ms: 27.0 },
    warnings: [],
  };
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

async function waitFor(predicate, { timeoutMs = 2000, intervalMs = 10, label = 'condition' } = {}) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (predicate()) return true;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs} ms`);
}

function dispatchCanvasStroke(engine, displayCanvas, canvasPoints, { pointerType = 'pen', pointerId = 81 } = {}) {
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

function createExportHarness({ width = 64, height = 64, fetchImpl = null, initialDpr = 1 } = {}) {
  const sandbox = createOffscreenSandbox('export-test-sandbox', { width: 480, height: 360 });
  sandbox.innerHTML = '';

  const viewportElement = document.createElement('div');
  viewportElement.style.cssText = 'width:400px;height:300px;position:relative;';
  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.cssText = 'width:100%;height:100%;display:block;';
  viewportElement.appendChild(displayCanvas);

  const storageSlot = document.createElement('div');
  storageSlot.id = 'export-test-storage-slot';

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
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;

  const fetchCalls = [];
  const wrappedFetch = async (url, init = {}) => {
    fetchCalls.push({ url: String(url), method: init.method || 'GET', body: init.body || null });
    if (fetchImpl) {
      return fetchImpl(url, init);
    }
    throw new Error(`Unexpected network fetch while offline: ${url}`);
  };

  const connectionManager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    fetchImpl: wrappedFetch,
    storage: createMemoryStorage(),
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

  const pngDownloads = [];
  const projectDownloads = [];
  const storageHandle = initStorage(app, {
    root: sandbox,
    exportStaggerDelayMs: 0,
    revokeDelayMs: 0,
    downloadImpl: (jsonText, filename) => {
      const entry = { filename, jsonText, byteLength: new Blob([jsonText]).size };
      projectDownloads.push(entry);
      return entry;
    },
    pngDownloadImpl: (blob, filename, meta) => {
      const entry = { filename, blob, meta, byteLength: blob.size, downloaded: true };
      pngDownloads.push(entry);
      return entry;
    },
  });

  return {
    app,
    engine,
    viewportElement,
    displayCanvas,
    connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    storageHandle,
    exportPanel: storageHandle.exportPanel,
    exportController: storageHandle.exportController,
    fetchCalls,
    pngDownloads,
    projectDownloads,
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

const exportTests = [
  {
    name: 'EX-1. オフライン「そのまま書き出す」（単体・全レイヤー）— API 呼出ゼロ＆他レイヤー/選択枠/仮プレビュー/未確定候補/意味マスク/背景模様を完全除外',
    async fn() {
      const h = createExportHarness({ width: 64, height: 64, initialDpr: 1 });
      try {
        const sample = createBeforeAfterCommitSample(h.engine);
        assertEqual(h.connectionManager.isConnected(), false, 'server disconnected');
        assertEqual(h.engine.layerStore.hasFreshPreview(sample.layer1Id), true, 'magenta preview attached on layer_01');

        // Turn ON every display-only visual artifact to prove NONE of them leak into exported PNG!
        h.lassoTool.setPolygon([[8, 16], [56, 16], [56, 48], [8, 48]]);
        h.engine.setShowSemanticOverlay(true);
        const l1 = h.engine.layerStore.getLayer(sample.layer1Id);
        const woodMat = h.engine.paletteStore.getMaterial('mat_wood');
        for (let y = 16; y < 48; y += 1) {
          for (let x = 8; x < 32; x += 1) l1.semanticMask.set(x, y, woodMat.maskIndex);
        }

        // Attach unmistakable bright-green manual-finish candidate & bright-cyan connection overlay
        const candCanvas = makeCanvasWithRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#00FF00');
        h.manualFinish.candidate = {
          requestId: 'unconfirmed-cand-leak-check',
          layerId: sample.layer1Id,
          baseEditRevision: l1.editRevision,
          documentEpoch: h.engine.layerStore.documentEpoch,
          scope: FINISH_SCOPES.WHOLE,
          width: 64,
          height: 64,
          candidateCanvas: candCanvas,
          stale: false,
        };
        const connOverlay = makeCanvasWithRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#00FFFF');
        h.connectionManager.lastPreview = {
          requestId: 'conn-overlay-leak-check',
          layerId: sample.layer1Id,
          editRevision: l1.editRevision,
          width: 64,
          height: 64,
          previewCanvas: connOverlay,
        };
        h.engine.render();

        // 1. Export single layer offline
        const singleOut = [];
        const r1 = await exportLayerDirect(h.app, {
          layerId: sample.layer1Id,
          downloadImpl: (blob, filename) => {
            singleOut.push({ blob, filename, downloaded: true });
            return { downloaded: true };
          },
        });
        assertEqual(r1.ok, true, 'single offline export ok');
        assertEqual(singleOut.length, 1, '1 PNG downloaded');
        assert(singleOut[0].filename.startsWith('assetink_layer_01_'), `clean filename: ${singleOut[0].filename}`);
        assert(singleOut[0].filename.endsWith('.png'), 'ends with .png');

        // 2. Export ALL layers individually offline
        const allOut = [];
        const rAll = await exportAllLayersDirect(h.app, {
          staggerDelayMs: 0,
          downloadImpl: (blob, filename, meta) => {
            allOut.push({ blob, filename, meta, downloaded: true });
            return { downloaded: true };
          },
        });
        assertEqual(rAll.ok, true, 'all-layers offline export ok');
        assertEqual(rAll.count, 2, 'exported 2 separate PNGs');
        assertEqual(allOut.length, 2, '2 PNG downloads triggered');
        assertEqual(h.fetchCalls.length, 0, 'ZERO generation API / fetch calls');

        // 3. Read back BOTH exported PNGs and verify exact pixel equality & strict isolation!
        const cmp1 = await compareLayerToExportedPng(h.engine.layerStore, sample.layer1Id, allOut[0].blob);
        const cmp2 = await compareLayerToExportedPng(h.engine.layerStore, sample.layer2Id, allOut[1].blob);
        assertEqual(cmp1.exactMatch, true, `layer_01 exact match: ${JSON.stringify(cmp1.firstMismatch)}`);
        assertEqual(cmp2.exactMatch, true, `layer_02 exact match: ${JSON.stringify(cmp2.firstMismatch)}`);

        const dec1 = await decodePngToImageData(allOut[0].blob);
        const dec2 = await decodePngToImageData(allOut[1].blob);

        // Transparent corner (2, 2) must be pure (0,0,0,0) — no checkerboard, no #FF00FF, no #00FF00, no #00FFFF!
        assertDeepEqual(getPixel(dec1.imageData, 2, 2), [0, 0, 0, 0], 'layer_01 transparent corner pure alpha=0');
        assertDeepEqual(getPixel(dec2.imageData, 2, 2), [0, 0, 0, 0], 'layer_02 transparent corner pure alpha=0');

        // Layer isolation: layer_02 paints #65BBE9 at (20, 6); layer_01 must be transparent there!
        assertDeepEqual(getPixel(dec1.imageData, 20, 6), [0, 0, 0, 0], 'layer_01 excludes layer_02 pixels');
        assertDeepEqual(getPixel(dec2.imageData, 20, 6), [0x65, 0xbb, 0xe9, 255], 'layer_02 has its own pixels');
        // Layer isolation: layer_01 paints wood #8B5A2B at (16, 30); layer_02 must be transparent there!
        assertDeepEqual(getPixel(dec1.imageData, 16, 30), [0x8b, 0x5a, 0x2b, 255], 'layer_01 has committed/drawing wood');
        assertDeepEqual(getPixel(dec2.imageData, 16, 30), [0, 0, 0, 0], 'layer_02 excludes layer_01 pixels');
        // Layer_01 committed metal + drawing highlight (42, 26) preserved cleanly!
        assertDeepEqual(getPixel(dec1.imageData, 42, 26), [0xff, 0xfe, 0xf2, 255], 'layer_01 highlight on top of committed metal');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-2. Mac (100% / DPR=1) と Sidecar iPad 拡大表示・パン・DPR=2 での書き出し PNG の寸法・全画素が完全一致',
    async fn() {
      const h = createExportHarness({ width: 96, height: 64, initialDpr: 1 });
      try {
        const l1 = h.engine.layerStore.getActiveLayer();
        l1.committedCtx.fillStyle = '#0F5474';
        l1.committedCtx.fillRect(10, 8, 40, 44);
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(46, 12, 36, 32);
        l1.drawingCtx.fillStyle = 'rgba(220, 38, 38, 0.5)';
        l1.drawingCtx.fillRect(30, 20, 28, 24);
        h.engine.layerStore.incrementEditRevision(l1.id);
        h.engine.resetZoom100();
        h.engine.render();

        // Export on "Mac" (DPR=1, zoom=1.0, 400x300 viewport)
        const macRes = await exportLayerDirect(h.app, {
          layerId: l1.id,
          downloadImpl: () => ({ downloaded: true }),
        });

        // Move to "Sidecar iPad" (DPR=2, zoom=3.5x, panned off-center, resized viewport!)
        h.viewportElement.style.width = '320px';
        h.viewportElement.style.height = '240px';
        h.setDpr(2);
        h.engine.setZoom(3.5);
        h.engine.panBy(-84, 53);
        h.engine.render();

        const ipadRes = await exportLayerDirect(h.app, {
          layerId: l1.id,
          downloadImpl: () => ({ downloaded: true }),
        });

        assertEqual(macRes.width, 96, 'Mac PNG width = 96');
        assertEqual(macRes.height, 64, 'Mac PNG height = 64');
        assertEqual(ipadRes.width, 96, 'Sidecar zoomed PNG width = 96');
        assertEqual(ipadRes.height, 64, 'Sidecar zoomed PNG height = 64');

        const macDec = await decodePngToImageData(macRes.blob);
        const ipadDec = await decodePngToImageData(ipadRes.blob);
        assertImageDataEqual(ipadDec.imageData, macDec.imageData, 'Mac vs Sidecar zoomed/panned/DPR=2 PNG pixels');

        const cmp = await compareLayerToExportedPng(h.engine.layerStore, l1.id, ipadRes.blob);
        assertEqual(cmp.exactMatch, true, 'Sidecar exported PNG matches source layer byte-for-byte');
        assertEqual(h.fetchCalls.length, 0, 'no API calls during Mac/Sidecar export');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-3. 重なる 2 レイヤーの個別書き出しと読み戻し（寸法・位置・色・透明/半透明画素一致＋白/黒/緑背景での縁ズレ検証）',
    async fn() {
      const h = createExportHarness({ width: 80, height: 64, initialDpr: 1 });
      try {
        // Layer 1 (bottom): wooden handle + semi-transparent edge shadow
        const l1 = h.engine.layerStore.getActiveLayer();
        h.engine.renameLayer(l1.id, '木の柄');
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(16, 16, 32, 32);
        l1.drawingCtx.fillStyle = 'rgba(92, 58, 30, 0.5)';
        l1.drawingCtx.fillRect(12, 48, 40, 8);
        h.engine.layerStore.incrementEditRevision(l1.id);

        // Layer 2 (top, overlapping Layer 1 on x=32..47, y=20..43!): metal ornament + semi-transparent glow
        const add2 = h.engine.addLayer({ name: '金属の飾り' });
        const l2 = add2.layer;
        l2.committedCtx.fillStyle = '#B0B8C1';
        l2.committedCtx.fillRect(32, 20, 32, 24);
        l2.drawingCtx.fillStyle = 'rgba(230, 236, 242, 0.42)';
        l2.drawingCtx.fillRect(28, 16, 40, 32);
        h.engine.layerStore.incrementEditRevision(l2.id);

        const exported = [];
        const allRes = await exportAllLayersDirect(h.app, {
          staggerDelayMs: 0,
          downloadImpl: (blob, filename, meta) => {
            exported.push({ blob, filename, meta, downloaded: true });
            return { downloaded: true };
          },
        });
        assertEqual(allRes.ok, true, 'overlapping layers exported');
        assertEqual(exported.length, 2, '2 overlapping layers exported separately');

        for (const item of exported) {
          const cmp = await compareLayerToExportedPng(
            h.engine.layerStore,
            item.meta.layerId,
            item.blob,
            { backgrounds: ['#FFFFFF', '#111827', '#22C55E'] }
          );
          assertEqual(cmp.expectedWidth, 80, `${item.meta.layerId} width 80`);
          assertEqual(cmp.expectedHeight, 64, `${item.meta.layerId} height 64`);
          assertEqual(cmp.exactMatch, true, `${item.meta.layerId} read-back exact match: ${JSON.stringify(cmp.firstMismatch)}`);
          assert(cmp.opaquePixels > 0, `${item.meta.layerId} has opaque pixels`);
          assert(cmp.semiTransparentPixels > 0, `${item.meta.layerId} has semi-transparent pixels`);
          assert(cmp.transparentPixels > 0, `${item.meta.layerId} has transparent pixels`);
          assertEqual(cmp.backgroundChecks.length, 3, '3 background edge checks run');
          for (const bg of cmp.backgroundChecks) {
            assertEqual(bg.exactMatch, true, `${item.meta.layerId} edge match on ${bg.color} (maxDiff=${bg.maxChannelDiff})`);
            assertEqual(bg.maxChannelDiff, 0, `${item.meta.layerId} zero channel diff on ${bg.color}`);
          }
        }

        // Verify the overlap coordinate (36, 28) has DIFFERENT exact colors in the two separate PNGs!
        const dec1 = await decodePngToImageData(exported[0].blob);
        const dec2 = await decodePngToImageData(exported[1].blob);
        assertDeepEqual(getPixel(dec1.imageData, 36, 28), [0x8b, 0x5a, 0x2b, 255], 'overlap pixel on layer_01 is pure wood');
        const l2Overlap = getPixel(dec2.imageData, 36, 28);
        assert(l2Overlap[0] > 180 && l2Overlap[3] === 255, `overlap pixel on layer_02 is metal+highlight: ${l2Overlap}`);
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-4. 「再生成して書き出す」正常フロー — mode=finish・確定前は元絵とファイル不変・確定後に 1 回だけ書き出し＋1 回 Undo',
    async fn() {
      const finishRequests = [];
      const stylizedPng = makePngBase64(64, 64, { x: 8, y: 16, width: 48, height: 32 }, '#10B981');
      const mockFetch = async (url, init = {}) => {
        const u = String(url);
        if (u.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
        if (u.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
        if (u.endsWith('/generate')) {
          const body = JSON.parse(init.body);
          finishRequests.push(body);
          return makeJsonResponse(200, makeFinishSuccess(body, stylizedPng, { width: 64, height: 64 }));
        }
        return makeJsonResponse(404, { error_code: 'NOT_FOUND' });
      };

      const h = createExportHarness({ width: 64, height: 64, fetchImpl: mockFetch });
      try {
        const l1 = h.engine.layerStore.getActiveLayer();
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(8, 16, 48, 32);
        h.engine.layerStore.incrementEditRevision(l1.id);
        const beforePixels = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
        const beforeRev = l1.editRevision;

        const connRes = await h.connectionManager.connect();
        assertEqual(connRes.ok, true, 'connected to mock GPU server');

        // Step 1: Start regenerate-and-export -> candidate ready, NOT yet committed or downloaded!
        const startRes = await h.exportController.startRegenerateAndExport({
          layerId: l1.id,
          scope: FINISH_SCOPES.WHOLE,
          prefix: 'sword',
        });
        assertEqual(startRes.ok, true, 'regenerate start ok');
        assertEqual(startRes.status, 'awaiting_confirm', 'awaiting user confirm');
        assertEqual(finishRequests.length, 1, '1 finish API request sent');
        assertEqual(finishRequests[0].mode, 'finish', 'used highest-quality finish mode');
        assertEqual(h.pngDownloads.length, 0, 'ZERO files downloaded before confirm');
        assertEqual(l1.editRevision, beforeRev, 'editRevision unchanged before confirm');
        assertImageDataEqual(
          h.engine.layerStore.getLayerCompositeImageData(l1.id),
          beforePixels,
          'original pixels untouched before confirm'
        );

        // User can toggle compare mode non-destructively while reviewing
        h.manualFinish.toggleCompareOriginal();
        assertEqual(h.exportController.getState().compareMode, COMPARE_MODES.ORIGINAL, 'compare toggle synced');
        h.manualFinish.toggleCompareOriginal();

        // Step 2: Confirm -> commits AND writes exactly 1 PNG matching confirmed pixels!
        const confirmOut = await startRes.confirmAndExport();
        assertEqual(confirmOut.ok, true, 'confirmAndExport succeeded');
        assertEqual(confirmOut.status, 'exported', 'status exported');
        assertEqual(h.pngDownloads.length, 1, 'exactly 1 PNG downloaded (no duplicate)');
        assert(h.pngDownloads[0].filename.startsWith('sword_layer_01_'), `custom prefix applied: ${h.pngDownloads[0].filename}`);
        assertEqual(l1.editRevision, beforeRev + 1, 'editRevision incremented once on commit');

        const cmp = await compareLayerToExportedPng(h.engine.layerStore, l1.id, h.pngDownloads[0].blob);
        assertEqual(cmp.exactMatch, true, 'exported PNG matches newly confirmed finish result pixel-for-pixel');
        const dec = await decodePngToImageData(h.pngDownloads[0].blob);
        assertDeepEqual(getPixel(dec.imageData, 20, 30), [0x10, 0xb9, 0x81, 255], 'confirmed stylized green present in PNG');

        // 1-step Undo restores exact pre-finish art
        h.engine.undo();
        assertImageDataEqual(
          h.engine.layerStore.getLayerCompositeImageData(l1.id),
          beforePixels,
          '1-step undo reverts regenerate-and-export commit'
        );

        // Also verify confirming via #13's own manualFinish.confirmCandidate() button exports exactly once!
        const startRes2 = await h.exportController.startRegenerateAndExport({
          layerId: l1.id,
          scope: FINISH_SCOPES.WHOLE,
          prefix: 'via13',
        });
        assertEqual(startRes2.status, 'awaiting_confirm', '2nd session awaiting confirm');
        assertEqual(h.pngDownloads.length, 1, 'still 1 download before #13 confirm');
        const c13 = h.manualFinish.confirmCandidate();
        assertEqual(c13.ok, true, '#13 confirmCandidate succeeded');
        await waitFor(() => h.pngDownloads.length === 2, { label: '#13 confirm PNG export' });
        assertEqual(h.pngDownloads.length, 2, 'confirming via #13 button completed PNG export exactly once');
        assert(h.pngDownloads[1].filename.startsWith('via13_layer_01_'), 'via13 prefix exported');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-5. 「再生成して書き出す」キャンセル・生成中編集(stale)・サーバー失敗・未接続では元絵とファイルを一切上書きしない',
    async fn() {
      let modeBehavior = 'ok';
      let slowDeferred = null;
      const stylizedPng = makePngBase64(64, 64, { x: 8, y: 16, width: 48, height: 32 }, '#F59E0B');

      const mockFetch = async (url, init = {}) => {
        const u = String(url);
        if (u.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
        if (u.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
        if (u.includes('/cancel')) {
          return makeJsonResponse(200, {
            api_version: '0.1.0',
            request_id: 'req',
            status: 'cancelled',
            cancelled: true,
            previous_state: 'running',
          });
        }
        if (u.endsWith('/generate')) {
          const body = JSON.parse(init.body);
          if (modeBehavior === 'error500') {
            return makeJsonResponse(500, {
              api_version: '0.1.0',
              error_code: 'INFERENCE_FAILED',
              message: 'GPU OOM simulated',
              retryable: true,
              request_id: body.request_id,
            });
          }
          if (modeBehavior === 'slow') {
            slowDeferred = createDeferred();
            const res = await slowDeferred.promise;
            return makeJsonResponse(200, makeFinishSuccess(body, res, { width: 64, height: 64 }));
          }
          return makeJsonResponse(200, makeFinishSuccess(body, stylizedPng, { width: 64, height: 64 }));
        }
        return makeJsonResponse(404, { error_code: 'NOT_FOUND' });
      };

      const h = createExportHarness({ width: 64, height: 64, fetchImpl: mockFetch });
      try {
        const l1 = h.engine.layerStore.getActiveLayer();
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(8, 16, 48, 32);
        h.engine.layerStore.incrementEditRevision(l1.id);
        const origPixels = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
        const origRev = l1.editRevision;
        const origUndoCount = h.engine.history.undoCount;

        await h.connectionManager.connect();

        // A. Cancel after candidate arrives -> 0 downloads, original art intact!
        modeBehavior = 'ok';
        const rCancel = await h.exportController.startRegenerateAndExport({ layerId: l1.id });
        assertEqual(rCancel.status, 'awaiting_confirm', 'candidate arrived for cancel test');
        await rCancel.cancel();
        assertEqual(h.pngDownloads.length, 0, 'cancel produced 0 downloads');
        assertEqual(l1.editRevision, origRev, 'cancel left editRevision untouched');
        assertEqual(h.engine.history.undoCount, origUndoCount, 'cancel left history untouched');
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id), origPixels, 'cancel preserved original art');

        // B. Server 500 failure -> 0 downloads, original art intact!
        modeBehavior = 'error500';
        const rFail = await h.exportController.startRegenerateAndExport({ layerId: l1.id });
        assertEqual(rFail.ok, false, '500 failure returned ok=false');
        assertEqual(rFail.status, 'error', '500 failure status=error');
        assertEqual(h.pngDownloads.length, 0, '500 failure produced 0 downloads');
        assertEqual(l1.editRevision, origRev, '500 failure left editRevision untouched');
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id), origPixels, '500 failure preserved original art');

        // C. Mid-generation edit -> stale candidate cannot confirm or export, newer stroke preserved!
        modeBehavior = 'slow';
        const slowPromise = h.exportController.startRegenerateAndExport({ layerId: l1.id });
        await new Promise((r) => setTimeout(r, 20));
        h.engine.setTool(TOOLS.BRUSH);
        h.engine.setBrushColor('#DC2626');
        h.engine.setBrushSize(6);
        dispatchCanvasStroke(h.engine, h.displayCanvas, [[14, 52], [44, 52]]);
        const editedPixels = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
        const editedRev = l1.editRevision;
        assert(editedRev > origRev, 'layer edited mid-generation');

        slowDeferred.resolve(stylizedPng);
        const rStale = await slowPromise;
        assertEqual(rStale.ok, false, 'stale mid-generation candidate rejected');
        assertEqual(rStale.status, 'stale_candidate', 'status stale_candidate');
        assertEqual(h.pngDownloads.length, 0, 'stale candidate produced 0 downloads');
        assertImageDataEqual(
          h.engine.layerStore.getLayerCompositeImageData(l1.id),
          editedPixels,
          'newer mid-generation stroke preserved'
        );

        // D. Disconnected / offline -> regenerate refused cleanly with 0 downloads; direct export still works!
        h.connectionManager.disconnect();
        const rOff = await h.exportController.startRegenerateAndExport({ layerId: l1.id });
        assertEqual(rOff.ok, false, 'offline regenerate refused');
        assertEqual(rOff.status, 'not_connected', 'offline status not_connected');
        assertEqual(h.pngDownloads.length, 0, 'offline regenerate produced 0 downloads');
        assertImageDataEqual(
          h.engine.layerStore.getLayerCompositeImageData(l1.id),
          editedPixels,
          'offline regenerate left art untouched'
        );

        const directOffline = await exportLayerDirect(h.app, {
          layerId: l1.id,
          downloadImpl: () => ({ downloaded: true }),
        });
        assertEqual(directOffline.ok, true, 'direct export remains available offline');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-6. Export UIパネル（#storage-export-slot 統合・未接続時UI制御・ボタン経由の直接書き出しと再生成確認/キャンセル）',
    async fn() {
      const stylizedPng = makePngBase64(64, 64, { x: 12, y: 12, width: 40, height: 40 }, '#3B82F6');
      const mockFetch = async (url, init = {}) => {
        const u = String(url);
        if (u.endsWith('/health')) return makeJsonResponse(200, makeHealthBody());
        if (u.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
        if (u.endsWith('/generate')) {
          const body = JSON.parse(init.body);
          return makeJsonResponse(200, makeFinishSuccess(body, stylizedPng, { width: 64, height: 64 }));
        }
        return makeJsonResponse(404, { error_code: 'NOT_FOUND' });
      };

      const h = createExportHarness({ width: 64, height: 64, fetchImpl: mockFetch });
      try {
        const ep = h.exportPanel;
        assert(ep.element.parentNode === h.storageHandle.exportSlot, 'export panel mounted inside #storage-export-slot');

        const l1 = h.engine.layerStore.getActiveLayer();
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(10, 10, 20, 20);
        h.engine.layerStore.incrementEditRevision(l1.id);

        // Disconnected state: direct buttons enabled, regenerate button disabled!
        assertEqual(ep.btnDirectLayer.disabled, false, 'direct layer button enabled offline');
        assertEqual(ep.btnDirectAll.disabled, false, 'direct all button enabled offline');
        assertEqual(ep.btnRegenStart.disabled, true, 'regenerate button disabled offline');

        // Direct export via UI helper
        const dirRes = await ep.runDirectLayerExport();
        assertEqual(dirRes.ok, true, 'UI direct export succeeded offline');
        assertEqual(h.pngDownloads.length, 1, '1 direct PNG downloaded via UI');
        assert(!ep.statusEl.classList.contains('is-hidden'), 'export status banner shown');
        assertEqual(ep.statusEl.querySelectorAll('a').length, 1, 'single PNG has a fallback link');
        assertEqual(ep.statusEl.querySelector('a').download, dirRes.filename, 'link preserves filename');

        // Connect server -> regenerate button becomes enabled -> run & confirm via DOM buttons!
        await h.connectionManager.connect();
        assertEqual(ep.btnRegenStart.disabled, false, 'regenerate button enabled when connected');

        ep.btnRegenStart.click();
        await waitFor(() => !ep.pendingCard.classList.contains('is-hidden'), { label: 'pending review card shown' });
        assertEqual(ep.btnPendingConfirm.disabled, false, 'confirm-and-export button enabled');

        ep.btnPendingConfirm.click();
        await waitFor(() => h.pngDownloads.length === 2, { label: '2nd PNG downloaded after DOM confirm' });
        assert(ep.pendingCard.classList.contains('is-hidden'), 'pending card hidden after confirm');
        assertEqual(ep.statusEl.querySelectorAll('a').length, 1, 'confirmed PNG has a fallback link');

        // Run again and cancel via DOM button -> 0 additional downloads & original pixels intact!
        const beforeCancelSnap = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
        ep.btnRegenStart.click();
        await waitFor(() => !ep.pendingCard.classList.contains('is-hidden'), { label: 'pending card for cancel' });
        ep.btnPendingCancel.click();
        await waitFor(() => ep.pendingCard.classList.contains('is-hidden'), { label: 'pending card hidden on cancel' });
        assertEqual(h.pngDownloads.length, 2, 'cancel button produced 0 additional downloads');
        assertEqual(ep.statusEl.querySelectorAll('a').length, 0, 'cancel cannot expose a stale PNG');
        assertImageDataEqual(
          h.engine.layerStore.getLayerCompositeImageData(l1.id),
          beforeCancelSnap,
          'cancel button kept layer pixels intact'
        );

        // A browser can block the second automatic download without throwing.
        h.engine.addLayer({ name: 'Metal' });
        const all = await ep.runDirectAllExport({
          staggerDelayMs: 0,
          downloadImpl: () => ({ downloaded: false }),
        });
        const links = ep.statusEl.querySelectorAll('a');
        assertEqual(links.length, 2, 'each PNG is independently retrievable');
        assert(ep.statusEl.textContent.includes('Downloads history'), 'ask user to verify browser downloads');
        for (const [i, item] of all.items.entries()) {
          assertEqual(links[i].download, item.filename, 'per-layer filename');
          assert(links[i].href.startsWith('blob:'), 'link uses the original local PNG blob');
        }
        assert(links[0].href !== links[1].href, 'separate layers have distinct links');
        await ep.runDirectLayerExport();
        assertEqual(ep.statusEl.querySelectorAll('a').length, 1, 'new export replaces previous links');
        h.engine.layerStore.resetDocument(64, 64);
        assertEqual(ep.statusEl.querySelectorAll('a').length, 0, 'reset clears links');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'EX-7. #14 保存・読み込み × #15 書き出し 統合テスト（保存前と読み込み後に書き出したレイヤー別PNGの寸法・全画素が完全一致）',
    async fn() {
      const h = createExportHarness({ width: 64, height: 64, initialDpr: 2 });
      try {
        const sample = createBeforeAfterCommitSample(h.engine);
        const l1 = h.engine.layerStore.getLayer(sample.layer1Id);
        // Add semi-transparent stroke on layer_01 and re-attach an unmistakable #FF00FF unconfirmed preview
        l1.drawingCtx.fillStyle = 'rgba(220, 38, 38, 0.45)';
        l1.drawingCtx.fillRect(4, 4, 14, 10);
        h.engine.layerStore.incrementEditRevision(l1.id);
        const unconfirmed = makeCanvasWithRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#FF00FF');
        h.engine.applyLayerPreview(l1.id, l1.editRevision, unconfirmed, {
          documentEpoch: h.engine.layerStore.documentEpoch,
          requestId: 'ex7-unconfirmed-preview',
        });
        assertEqual(h.engine.layerStore.hasFreshPreview(l1.id), true, 'unconfirmed preview present before pre-save export');

        // 1. Export both layers BEFORE saving (#15)
        const preSave = await exportAllLayersDirect(h.app, {
          staggerDelayMs: 0,
          downloadImpl: () => ({ downloaded: true }),
        });
        assertEqual(preSave.ok, true, 'pre-save export succeeded');
        assertEqual(preSave.count, 2, '2 layers exported pre-save');

        // 2. Save project (#14), simulate closing browser & disconnecting Sidecar (DPR=1, blank 128x128), then reload offline
        const savedJson = serializeProjectToJson(h.app);
        h.setDpr(1);
        h.engine.newDocument(128, 128);

        const loadRes = await loadProjectIntoApp(h.app, savedJson);
        assertEqual(loadRes.ok, true, 'offline reload succeeded');

        // 3. Export both layers AFTER reload (#15)
        const postLoad = await exportAllLayersDirect(h.app, {
          staggerDelayMs: 0,
          downloadImpl: () => ({ downloaded: true }),
        });
        assertEqual(postLoad.ok, true, 'post-load export succeeded');
        assertEqual(postLoad.count, 2, '2 layers exported post-load');
        assertEqual(h.fetchCalls.length, 0, 'ZERO API calls across full save -> reload -> export workflow');

        // 4. Compare pre-save PNG vs post-load PNG pixel-for-pixel for EVERY layer!
        for (let i = 0; i < 2; i += 1) {
          const preDec = await decodePngToImageData(preSave.items[i].blob);
          const postDec = await decodePngToImageData(postLoad.items[i].blob);
          assertImageDataEqual(
            postDec.imageData,
            preDec.imageData,
            `pre-save vs post-load exported PNG (${preSave.items[i].layerId})`
          );

          const cmp = await compareLayerToExportedPng(
            h.engine.layerStore,
            postLoad.items[i].layerId,
            postLoad.items[i].blob
          );
          assertEqual(cmp.exactMatch, true, `post-load PNG matches reloaded ${postLoad.items[i].layerId}`);
        }
      } finally {
        h.cleanup();
      }
    },
  },
];

function ensureSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('export-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'export-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk レイヤー別透過 PNG 書き出し テストスイート（Issue #15）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'export-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'export-test-results';
  resultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  container.appendChild(section);
  return section;
}

async function runExportTests() {
  ensureSection();
  const summaryEl = document.getElementById('export-test-summary');
  const resultsEl = document.getElementById('export-test-results');
  resultsEl.innerHTML = '';

  const report = { passed: 0, failed: 0, total: exportTests.length, details: [] };
  for (const t of exportTests) {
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

  summaryEl.textContent = `結果 (Issue #15 透過 PNG 書き出し検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_EXPORT_TEST_RESULTS__ = report;
}

enqueueTestSuite(runExportTests);
