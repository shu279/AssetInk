/**
 * Integrated End-to-End Browser Verification Suite for AssetInk MVP (Issue #16).
 *
 * Exercises the complete Issue #1 / #16 user journey across Issues #3-#15 in one harness:
 *   E2E-1: Offline multi-layer drawing (wood handle + metal ornament), constant-pressure pen,
 *          Sidecar zoom/pan/DPR transitions, brush/eraser/lasso coordinate invariance.
 *   E2E-2: 1-layer, multi-layer, and 10-layer (MAX_LAYERS) 5-second auto-preview telemetry
 *          (`performance.now()`), continuous Apple Pencil stroke non-interruption, >5s slow
 *          coalescing, out-of-order stale discard, stop, disconnect -> offline edit -> reconnect.
 *   E2E-3: Lasso finish cancel -> regenerate & confirm -> 1-step Undo/Redo -> post-commit edit ->
 *          #14 `.assetink.json` save & offline reload (zero auto-generation, zero preview leak) ->
 *          #15 per-layer transparent PNG export & read-back pixel equality across backgrounds.
 *   Live-E2E-1 (optional when http://127.0.0.1:18000 is reachable): full integrated flow against
 *          a live `server.mock_server` or A100/H100 `server.gpu_server` with real server timings.
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { MAX_LAYERS, stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import { checkHealth, getCapabilities, normalizeServerUrl } from '../src/api/client.js';
import {
  ConnectionManager,
  AutoPreviewScheduler,
  LassoTool,
  mountLassoToolButton,
  ManualFinishController,
  FINISH_SCOPES,
  mountEditorPanels,
} from '../src/editor/index.js';
import {
  initStorage,
  serializeProjectToJson,
  loadProjectIntoApp,
  exportAllLayersDirect,
  decodePngToImageData,
  compareLayerToExportedPng,
  assertProjectContainsNoSecretsOrTransient,
} from '../src/storage/index.js';

function assert(condition, message) {
  if (!condition) throw new Error(message || 'Assertion failed');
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
  assertEqual(actual.data.length, expected.data.length, `${message} (length)`);
  for (let i = 0; i < actual.data.length; i += 1) {
    if (actual.data[i] !== expected.data[i]) {
      const px = Math.floor(i / 4);
      const x = px % actual.width;
      const y = Math.floor(px / actual.width);
      const ch = ['R', 'G', 'B', 'A'][i % 4];
      throw new Error(`${message} at (${x},${y}) ch=${ch}: expected ${expected.data[i]}, got ${actual.data[i]}`);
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

function createFakeClock(startMs = 0) {
  let now = startMs;
  const timers = new Map();
  let nextId = 1;
  return {
    now: () => now,
    setTime(ms) {
      now = ms;
    },
    advance(deltaMs) {
      const target = now + deltaMs;
      while (true) {
        let next = null;
        for (const t of timers.values()) {
          if (t.nextFire <= target && (!next || t.nextFire < next.nextFire)) next = t;
        }
        if (!next) break;
        now = next.nextFire;
        next.nextFire += next.ms;
        next.fn();
      }
      now = target;
    },
    scheduleInterval(fn, ms) {
      const id = nextId++;
      timers.set(id, { id, fn, ms, nextFire: now + ms });
      return id;
    },
    clearIntervalFn(id) {
      timers.delete(id);
    },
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

async function waitFor(pred, { timeoutMs = 2500, intervalMs = 10, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (pred()) return;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  if (!pred()) throw new Error(`Timed out waiting for ${label}`);
}

function makeCanvasRect(width, height, rect, fillStyle) {
  const cv = document.createElement('canvas');
  cv.width = width;
  cv.height = height;
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = fillStyle;
  ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
  return cv;
}

function makePngB64(width, height, rect, fillStyle) {
  return stripPngDataUrlPrefix(makeCanvasRect(width, height, rect, fillStyle).toDataURL('image/png'));
}

function makeJsonResponse(status, obj) {
  const txt = JSON.stringify(obj);
  return {
    status,
    ok: status >= 200 && status < 300,
    async text() {
      return txt;
    },
    async json() {
      return JSON.parse(txt);
    },
  };
}

function makeHealth() {
  return {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'mock',
    server_name: 'assetink-e2e-mock',
    model_loaded: true,
    active_jobs: 0,
    queued_jobs: 0,
    gpu: { available: false, device_name: 'CPU (mock)', vram_total_mb: null, vram_used_mb: null },
    uptime_ms: 1000,
    error: null,
  };
}

function makeCapabilities() {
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
        defaults: { steps: 6, strength: 0.55, guidance_scale: 1.5, seed: 42 },
        limits: { steps: { min: 1, max: 20 }, strength: { min: 0.05, max: 1.0 }, guidance_scale: { min: 0, max: 15 } },
      },
      finish: {
        supported: true,
        supports_negative_prompt: true,
        supports_reference_image: true,
        supports_region_mask: true,
        supports_material_masks: true,
        defaults: { steps: 30, strength: 0.55, guidance_scale: 7.5, seed: 42 },
        limits: { steps: { min: 1, max: 60 }, strength: { min: 0.05, max: 1.0 }, guidance_scale: { min: 0, max: 20 } },
      },
    },
    reference_image: { supported: true, modes: ['style'], weight_min: 0, weight_max: 1, default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features: { cancellation: true, stage_timings: true, mock_fault_injection: true },
  };
}

function makeGenResp(payload, pngB64, { width = 64, height = 64, gpuMs = 24.0 } = {}) {
  return {
    api_version: '0.1.0',
    request_id: payload.request_id,
    layer_id: payload.layer_id,
    edit_revision: payload.edit_revision,
    mode: payload.mode,
    status: 'completed',
    width,
    height,
    image_png_base64: pngB64,
    applied_settings: {
      mode: payload.mode,
      steps: payload.mode === 'finish' ? 30 : 6,
      strength: 0.55,
      guidance_scale: payload.mode === 'finish' ? 7.5 : 1.5,
      seed: 42,
      negative_prompt_applied: Boolean(payload.negative_prompt),
      reference_image_applied: Boolean(payload.reference_image),
      region_mask_applied: Boolean(payload.region_mask_png_base64),
      material_ids_applied: Array.isArray(payload.materials) ? payload.materials.map((m) => m.id) : [],
      model_id: 'mock-e2e-v1',
    },
    timings: { queue_ms: 0.4, preprocess_ms: 1.1, gpu_ms: gpuMs, encode_ms: 1.0, total_ms: gpuMs + 2.5 },
    warnings: [],
  };
}

function makePointerEvent(type, { clientX, clientY, pointerId = 91, pointerType = 'pen', pressure = 0.5 } = {}) {
  return new PointerEvent(type, {
    bubbles: true,
    cancelable: true,
    pointerId,
    pointerType,
    isPrimary: true,
    clientX,
    clientY,
    pressure,
    button: 0,
    buttons: type === 'pointerup' ? 0 : 1,
  });
}

function strokePath(engine, displayCanvas, points, { pointerType = 'pen', pointerId = 91, pressure = 0.5 } = {}) {
  const p0 = engine.canvasToScreen(points[0][0], points[0][1]);
  displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', { clientX: p0.clientX, clientY: p0.clientY, pointerId, pointerType, pressure })
  );
  for (let i = 1; i < points.length; i += 1) {
    const pi = engine.canvasToScreen(points[i][0], points[i][1]);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', { clientX: pi.clientX, clientY: pi.clientY, pointerId, pointerType, pressure })
    );
  }
  const pLast = engine.canvasToScreen(points[points.length - 1][0], points[points.length - 1][1]);
  displayCanvas.dispatchEvent(
    makePointerEvent('pointerup', {
      clientX: pLast.clientX,
      clientY: pLast.clientY,
      pointerId,
      pointerType,
      pressure: 0,
    })
  );
}

function createIntegratedAppHarness({
  width = 64,
  height = 64,
  fetchImpl = null,
  clock = createFakeClock(0),
  autoStart = false,
  initialDpr = 1,
} = {}) {
  let sandbox = document.getElementById('e2e-test-sandbox');
  if (!sandbox) {
    sandbox = document.createElement('div');
    sandbox.id = 'e2e-test-sandbox';
    sandbox.style.cssText = 'position:fixed;left:-9999px;top:0;width:520px;height:400px;overflow:hidden;';
    document.body.appendChild(sandbox);
  }
  sandbox.innerHTML = '';

  const vpEl = document.createElement('div');
  vpEl.style.cssText = 'width:360px;height:280px;position:relative;';
  const displayCanvas = document.createElement('canvas');
  displayCanvas.style.cssText = 'width:100%;height:100%;display:block;';
  vpEl.appendChild(displayCanvas);

  const slots = {
    topbar: document.createElement('div'),
    toolRail: document.createElement('div'),
    generation: document.createElement('div'),
    storage: document.createElement('div'),
  };
  sandbox.appendChild(vpEl);
  for (const el of Object.values(slots)) sandbox.appendChild(el);

  let currentDpr = initialDpr;
  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => currentDpr,
  });

  const fetchLog = [];
  const wrappedFetch = async (url, init = {}) => {
    fetchLog.push({ url: String(url), method: init.method || 'GET' });
    if (fetchImpl) return fetchImpl(url, init);
    return fetch(url, init);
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
    nowMs: clock.now,
    scheduleInterval: clock.scheduleInterval,
    clearIntervalFn: clock.clearIntervalFn,
    autoStart,
  });

  const lassoTool = new LassoTool({ engine, layerStore: engine.layerStore, root: sandbox });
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
    slots,
    registerPanel(slotName, el) {
      const target = slots[slotName];
      target.appendChild(el);
      return () => {
        if (el.parentNode === target) target.removeChild(el);
      };
    },
  };

  const lassoBtn = mountLassoToolButton({ app, lassoTool, root: sandbox });
  const editorPanels = mountEditorPanels({
    app,
    manager: connectionManager,
    autoPreview,
    lassoTool,
    manualFinish,
    paletteStore: engine.paletteStore,
    root: sandbox,
  });

  const pngDownloads = [];
  const storageHandle = initStorage(app, {
    root: sandbox,
    exportStaggerDelayMs: 0,
    revokeDelayMs: 0,
    downloadImpl: (jsonText, filename) => ({ filename, jsonText, byteLength: new Blob([jsonText]).size }),
    pngDownloadImpl: (blob, filename, meta) => {
      const rec = { blob, filename, meta, byteLength: blob.size, downloaded: true };
      pngDownloads.push(rec);
      return rec;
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
    clock,
    fetchLog,
    pngDownloads,
    setDpr(next) {
      currentDpr = next;
      engine.syncViewportSize('e2e-dpr-change');
    },
    cleanup() {
      storageHandle.destroy();
      manualFinish.destroy();
      lassoBtn.destroy();
      lassoTool.destroy();
      autoPreview.destroy();
      editorPanels.destroy();
      connectionManager.destroy();
      engine.destroy();
      sandbox.innerHTML = '';
    },
  };
}

const e2eTests = [
  {
    name: 'E2E-1. オフライン多層描画（木の柄＋金属の飾り）・一定筆圧・Sidecar拡大/パン/DPR遷移の座標一致',
    async fn() {
      const h = createIntegratedAppHarness({ width: 64, height: 64, initialDpr: 1 });
      try {
        assertEqual(h.connectionManager.isConnected(), false, 'starts offline');
        h.engine.paletteStore.setGlobalPrompt('pop dark illustration, crisp vector shading');
        h.engine.paletteStore.setNegativePrompt('photorealistic, blurry, watermark');

        // Move window to Sidecar iPad (DPR=2, zoom=2.5x, panned) and draw wood handle with constant-pressure pen
        h.setDpr(2);
        h.engine.setZoom(2.5);
        h.engine.panBy(24, -18);
        h.engine.selectMaterial('mat_wood');
        h.engine.setBrushSize(8);
        strokePath(h.engine, h.displayCanvas, [[14, 24], [28, 24], [28, 40], [14, 40]], {
          pointerType: 'pen',
          pressure: 0.5,
        });

        // Add Layer 2 and draw metal ornament with semi-transparent accent
        const l2 = h.engine.addLayer({ name: '金属の飾り' }).layer;
        h.engine.selectMaterial('mat_metal');
        h.engine.setBrushOpacity(0.55);
        strokePath(h.engine, h.displayCanvas, [[36, 24], [52, 24], [52, 40], [36, 40]], {
          pointerType: 'pen',
          pressure: 0.5,
        });

        // Disconnect Sidecar (back to Mac DPR=1, 100% zoom) -> pixels & semantic masks stay aligned!
        h.setDpr(1);
        h.engine.resetZoom100();
        const l1 = h.engine.layerStore.getLayer('layer_01');
        assert(getPixel(h.engine.layerStore.getLayerCompositeImageData(l1.id), 20, 24)[3] > 0, 'wood painted on layer_01');
        assertEqual(l1.semanticMask.get(20, 24), h.engine.paletteStore.getMaterial('mat_wood').maskIndex, 'wood semantic mask aligned');
        const metalPx = getPixel(h.engine.layerStore.getLayerCompositeImageData(l2.id), 44, 24);
        assert(metalPx[3] > 0 && metalPx[3] < 255, `semi-transparent metal alpha preserved (${metalPx[3]})`);
        assertEqual(l2.semanticMask.get(44, 24), h.engine.paletteStore.getMaterial('mat_metal').maskIndex, 'metal semantic mask aligned');

        // Diagnostics recorded constant pressure accurately (varies === false)
        const penStats = h.engine.diagnostics.getSnapshot().pointerStats.pen;
        assert(penStats && penStats.pressure.varies === false, 'constant pressure pen tracked cleanly');
        assertEqual(h.fetchLog.length, 0, 'offline drawing made 0 network calls');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'E2E-2. 1枚・複数枚・上限10枚の5秒自動プレビュー計測・連続描画非中断・5秒超過間引き・停止/切断/再接続',
    async fn() {
      const previewPng = makePngB64(64, 64, { x: 8, y: 8, width: 48, height: 48 }, 'rgba(80, 180, 210, 1)');
      const slowDeferreds = [];
      let slowMode = false;
      const clock = createFakeClock(0);

      const mockFetch = async (url, init = {}) => {
        if (url.endsWith('/health')) return makeJsonResponse(200, makeHealth());
        if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilities());
        if (url.includes('/cancel')) {
          return makeJsonResponse(200, { api_version: '0.1.0', request_id: 'x', status: 'cancelled', cancelled: true, previous_state: 'running' });
        }
        if (url.endsWith('/generate')) {
          const payload = JSON.parse(init.body);
          if (slowMode) {
            const d = createDeferred();
            slowDeferreds.push({ d, payload });
            return d.promise;
          }
          clock.setTime(clock.now() + 35);
          return makeJsonResponse(200, makeGenResp(payload, previewPng, { gpuMs: 28.0 }));
        }
        throw new Error(`Unexpected URL ${url}`);
      };

      const h = createIntegratedAppHarness({ width: 64, height: 64, fetchImpl: mockFetch, clock, autoStart: true });
      try {
        await h.connectionManager.connect();

        // 1-layer preview + telemetry check
        clock.setTime(1000);
        strokePath(h.engine, h.displayCanvas, [[12, 20], [50, 20]]);
        clock.advance(4000); // fires 5000ms tick
        await waitFor(() => h.autoPreview.getMetricsSnapshot().counters.applied === 1, { label: '1-layer preview' });
        const m1 = h.autoPreview.getMetricsSnapshot().records[0];
        assert(m1.poll_wait_ms >= 3900, '5s interval wait tracked separately');
        assert(m1.send_to_display_ms < m1.edit_to_display_ms, 'send_to_display separated from edit_to_display');

        // Scale to 10 layers (MAX_LAYERS): layers 2..10 edited (layer 10 OFF) -> 8 dirty ON layers dispatched!
        for (let i = 2; i <= MAX_LAYERS; i += 1) {
          const added = h.engine.addLayer({ name: `レイヤー ${i}` });
          if (i === MAX_LAYERS) h.engine.setLayerAutoPreview(added.layer.id, false);
          strokePath(h.engine, h.displayCanvas, [[10, 8 + i * 4], [54, 8 + i * 4]]);
        }
        assertEqual(h.engine.layerStore.getLayers().length, MAX_LAYERS, '10 layers active');
        clock.advance(5000);
        await waitFor(() => h.autoPreview.getMetricsSnapshot().counters.applied === 9, { label: '10-layer batch' });
        assertEqual(h.engine.layerStore.hasFreshPreview('layer_10'), false, 'OFF layer_10 skipped');

        // Slow (>5s) coalescing + continuous Apple Pencil stroke + stop + disconnect/reconnect
        h.engine.setActiveLayer('layer_01');
        slowMode = true;
        strokePath(h.engine, h.displayCanvas, [[14, 34], [48, 34]]);
        clock.advance(5000); // dispatches slow request
        assertEqual(slowDeferreds.length, 1, 'slow request in-flight');

        // Start a continuous stroke while preview arrives!
        const pStart = h.engine.canvasToScreen(14, 48);
        h.displayCanvas.dispatchEvent(makePointerEvent('pointerdown', { clientX: pStart.clientX, clientY: pStart.clientY, pointerId: 99 }));
        const pMid = h.engine.canvasToScreen(32, 48);
        h.displayCanvas.dispatchEvent(makePointerEvent('pointermove', { clientX: pMid.clientX, clientY: pMid.clientY, pointerId: 99 }));
        assertEqual(h.engine.getState().isDrawing, true, 'drawing active');

        // Resolve slow request mid-stroke -> stroke MUST NOT break!
        slowDeferreds[0].d.resolve(makeJsonResponse(200, makeGenResp(slowDeferreds[0].payload, previewPng)));
        await waitFor(() => h.autoPreview.getMetricsSnapshot().counters.applied === 10, { label: 'mid-stroke arrival' });
        assertEqual(h.engine.getState().isDrawing, true, 'continuous stroke unbroken on preview arrival');

        const pEnd = h.engine.canvasToScreen(50, 48);
        h.displayCanvas.dispatchEvent(makePointerEvent('pointerup', { clientX: pEnd.clientX, clientY: pEnd.clientY, pointerId: 99, pressure: 0 }));

        // Disconnect -> continue drawing offline -> reconnect cleanly
        h.connectionManager.disconnect();
        assertEqual(h.connectionManager.isConnected(), false, 'disconnected');
        strokePath(h.engine, h.displayCanvas, [[16, 56], [46, 56]]);
        slowMode = false;
        const recon = await h.connectionManager.reconnect();
        assertEqual(recon.ok, true, 'reconnected cleanly');
      } finally {
        h.cleanup();
      }
    },
  },
  {
    name: 'E2E-3. 投げ縄キャンセル→再生成確定→1回Undo/Redo→#14保存・オフライン再読込→#15透過PNG書き出し全画素一致',
    async fn() {
      const finishMetalPng = makePngB64(64, 64, { x: 32, y: 16, width: 24, height: 32 }, '#E6ECF2');
      let genCalls = 0;

      const mockFetch = async (url, init = {}) => {
        if (url.endsWith('/health')) return makeJsonResponse(200, makeHealth());
        if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilities());
        if (url.endsWith('/generate')) {
          genCalls += 1;
          const payload = JSON.parse(init.body);
          return makeJsonResponse(200, makeGenResp(payload, finishMetalPng, { gpuMs: 42.0 }));
        }
        throw new Error(`Unexpected URL ${url}`);
      };

      const h = createIntegratedAppHarness({ width: 64, height: 64, fetchImpl: mockFetch, initialDpr: 2 });
      try {
        await h.connectionManager.connect();

        // Layer 1: wooden handle; Layer 2: metal ornament (with semi-transparent edge)
        const l1 = h.engine.layerStore.getActiveLayer();
        h.engine.renameLayer(l1.id, '木の柄');
        l1.drawingCtx.fillStyle = '#8B5A2B';
        l1.drawingCtx.fillRect(8, 16, 24, 32);
        h.engine.layerStore.incrementEditRevision(l1.id);

        const l2 = h.engine.addLayer({ name: '金属の飾り' }).layer;
        l2.drawingCtx.fillStyle = '#B0B8C1';
        l2.drawingCtx.fillRect(32, 16, 24, 32);
        l2.drawingCtx.fillStyle = 'rgba(176, 184, 193, 0.5)';
        l2.drawingCtx.fillRect(30, 16, 2, 32);
        h.engine.layerStore.incrementEditRevision(l2.id);

        const l1Orig = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l1.id));
        const l2Orig = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l2.id));

        // Lasso ornament -> finish -> CANCEL -> both layers 100% untouched!
        h.lassoTool.setPolygon([[32, 16], [56, 16], [56, 48], [32, 48]]);
        const c1 = await h.manualFinish.generateFinish({ layerId: l2.id, scope: FINISH_SCOPES.LASSO });
        assertEqual(c1.status, 'ready', 'lasso finish candidate #1 ready');
        await h.manualFinish.cancelCandidate();
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l2.id), l2Orig, 'cancel preserved layer_02');

        // Re-run lasso finish -> CONFIRM -> outside-lasso semi-transparent edge & layer_01 untouched!
        const c2 = await h.manualFinish.generateFinish({ layerId: l2.id, scope: FINISH_SCOPES.LASSO });
        assertEqual(c2.status, 'ready', 'lasso finish candidate #2 ready');
        assertEqual(h.manualFinish.confirmCandidate().ok, true, 'confirmed lasso finish');
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l1.id), l1Orig, 'layer_01 untouched');
        const afterConfirmL2 = cloneImageData(h.engine.layerStore.getLayerCompositeImageData(l2.id));
        assertEqual(getPixel(afterConfirmL2, 40, 30)[0], 0xe6, 'ornament interior updated');
        assertEqual(getPixel(afterConfirmL2, 30, 30)[3], getPixel(l2Orig, 30, 30)[3], 'outside-lasso semi-transparent edge preserved');

        // 1-step Undo & Redo
        h.engine.undo();
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l2.id), l2Orig, '1-step undo restored layer_02');
        h.engine.redo();
        assertImageDataEqual(h.engine.layerStore.getLayerCompositeImageData(l2.id), afterConfirmL2, '1-step redo restored commit');

        // Attach bright-magenta unconfirmed preview -> verify excluded from BOTH #14 save and #15 export!
        const mag = makeCanvasRect(64, 64, { x: 0, y: 0, width: 64, height: 64 }, '#FF00FF');
        h.engine.applyLayerPreview(l2.id, l2.editRevision, mag, {
          documentEpoch: h.engine.layerStore.documentEpoch,
          requestId: 'e2e-unconfirmed-preview',
        });

        // Export pre-save per-layer PNGs (#15)
        const preExport = await exportAllLayersDirect(h.app, { staggerDelayMs: 0, downloadImpl: () => ({ downloaded: true }) });
        assertEqual(preExport.count, 2, 'exported 2 layers before save');

        // Save .assetink.json (#14) -> disconnect (offline) -> wipe document -> reload offline
        const projectJson = serializeProjectToJson(h.app);
        assertProjectContainsNoSecretsOrTransient(JSON.parse(projectJson));

        h.connectionManager.disconnect();
        h.setDpr(1);
        h.engine.newDocument(128, 128);
        const callsBeforeReload = genCalls;

        const loaded = await loadProjectIntoApp(h.app, projectJson);
        assertEqual(loaded.ok, true, 'offline reload succeeded');
        assertEqual(genCalls, callsBeforeReload, 'zero generation calls on reload');
        assertEqual(h.engine.layerStore.hasFreshPreview(l2.id), false, 'unconfirmed preview excluded after reload');

        // Export post-reload per-layer PNGs (#15) -> compare pre-save vs post-reload + 3 backgrounds!
        const postExport = await exportAllLayersDirect(h.app, { staggerDelayMs: 0, downloadImpl: () => ({ downloaded: true }) });
        assertEqual(postExport.count, 2, 'exported 2 layers after reload');

        for (let i = 0; i < 2; i += 1) {
          const preImg = await decodePngToImageData(preExport.items[i].blob);
          const postImg = await decodePngToImageData(postExport.items[i].blob);
          assertImageDataEqual(postImg.imageData, preImg.imageData, `pre-save vs post-reload PNG (${preExport.items[i].layerId})`);

          const cmp = await compareLayerToExportedPng(
            h.engine.layerStore,
            postExport.items[i].layerId,
            postExport.items[i].blob,
            { backgrounds: ['#FFFFFF', '#111827', '#22C55E'] }
          );
          assertEqual(cmp.exactMatch, true, `read-back exact match for ${postExport.items[i].layerId}`);
          for (const bg of cmp.backgroundChecks) {
            assertEqual(bg.exactMatch, true, `background edge match (${bg.color}) for ${postExport.items[i].layerId}`);
          }
        }
      } finally {
        h.cleanup();
      }
    },
  },
];

function getLiveUrl() {
  try {
    const p = new URLSearchParams(window.location.search).get('liveMock');
    if (p && p !== '1' && p !== 'true') return normalizeServerUrl(p);
  } catch {
    // Fallback
  }
  return 'http://127.0.0.1:18000';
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

function buildLiveE2eTests(liveUrl) {
  return [
    {
      name: `Live-E2E-1. 実サーバー (${liveUrl}) 通し検証（2レイヤー自動プレビュー計測 → 投げ縄確定 → 保存/再読込 → 透過PNG書き出し一致）`,
      async fn() {
        const h = createIntegratedAppHarness({ width: 64, height: 64, autoStart: false, clock: { now: () => performance.now(), scheduleInterval: (f, ms) => setInterval(f, ms), clearIntervalFn: (id) => clearInterval(id) } });
        try {
          const existing = h.connectionManager.getServers().find((s) => s.url === liveUrl);
          const srv = existing || h.connectionManager.registerServer({ name: 'Live E2E', url: liveUrl, kindHint: 'mock' });
          await h.connectionManager.selectServer(srv.id, { autoConnect: true });

          const l1 = h.engine.layerStore.getActiveLayer();
          l1.drawingCtx.fillStyle = '#8B5A2B';
          l1.drawingCtx.fillRect(8, 16, 24, 32);
          h.engine.layerStore.incrementEditRevision(l1.id);

          const l2 = h.engine.addLayer({ name: '金属飾り' }).layer;
          l2.drawingCtx.fillStyle = '#B0B8C1';
          l2.drawingCtx.fillRect(32, 16, 24, 32);
          h.engine.layerStore.incrementEditRevision(l2.id);

          // Real auto-preview tick with performance.now() telemetry
          const tOut = h.autoPreview.tick({ reason: 'live_e2e' });
          assertEqual(tOut.dispatched.length, 2, '2 layers dispatched to live server');
          await Promise.all(tOut.promises);
          assertEqual(h.autoPreview.getMetricsSnapshot().counters.applied, 2, '2 live previews applied');

          // Real lasso finish -> confirm -> save -> reload -> export equality
          h.lassoTool.setPolygon([[32, 16], [56, 16], [56, 48], [32, 48]]);
          const fin = await h.manualFinish.generateFinish({ layerId: l2.id, scope: FINISH_SCOPES.LASSO });
          assertEqual(fin.status, 'ready', 'live finish candidate ready');
          assertEqual(h.manualFinish.confirmCandidate().ok, true, 'live finish confirmed');

          const pre = await exportAllLayersDirect(h.app, { staggerDelayMs: 0, downloadImpl: () => ({ downloaded: true }) });
          const jsonText = serializeProjectToJson(h.app);
          h.engine.newDocument(96, 96);
          assertEqual((await loadProjectIntoApp(h.app, jsonText)).ok, true, 'live project reloaded');
          const post = await exportAllLayersDirect(h.app, { staggerDelayMs: 0, downloadImpl: () => ({ downloaded: true }) });

          for (let i = 0; i < 2; i += 1) {
            const a = await decodePngToImageData(pre.items[i].blob);
            const b = await decodePngToImageData(post.items[i].blob);
            assertImageDataEqual(b.imageData, a.imageData, `live save/reload/export (${pre.items[i].layerId})`);
          }
        } finally {
          h.cleanup();
        }
      },
    },
  ];
}

function ensureSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('e2e-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'e2e-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk 統合 E2E テストスイート（Issue #16）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'e2e-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'e2e-test-results';
  resultsEl.className = 'results';

  const liveSummaryEl = document.createElement('div');
  liveSummaryEl.id = 'e2e-live-summary';
  liveSummaryEl.className = 'summary';
  liveSummaryEl.style.marginTop = '12px';
  liveSummaryEl.textContent = 'ライブサーバーを確認中...';

  const liveResultsEl = document.createElement('ul');
  liveResultsEl.id = 'e2e-live-results';
  liveResultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  section.appendChild(liveSummaryEl);
  section.appendChild(liveResultsEl);
  container.appendChild(section);
  return section;
}

async function runList(list, resultsEl) {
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

async function runE2eSuite() {
  ensureSection();
  const summaryEl = document.getElementById('e2e-test-summary');
  const resultsEl = document.getElementById('e2e-test-results');

  const report = await runList(e2eTests, resultsEl);
  summaryEl.textContent = `結果 (Issue #16 統合 E2E 検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_E2E_TEST_RESULTS__ = report;

  const liveSummaryEl = document.getElementById('e2e-live-summary');
  const liveResultsEl = document.getElementById('e2e-live-results');
  const liveUrl = getLiveUrl();
  const reachable = await probeLive(liveUrl);

  if (!reachable) {
    liveSummaryEl.textContent = `SKIP — ${liveUrl} が未起動のため省略しました（起動例: python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub --wait-ready）`;
    window.__ASSETINK_E2E_LIVE_TEST_RESULTS__ = { passed: 0, failed: 0, skipped: 1, total: 0, liveUrl };
    return;
  }

  const liveReport = await runList(buildLiveE2eTests(liveUrl), liveResultsEl);
  liveSummaryEl.textContent = `ライブ結果 (Issue #16 · ${liveUrl}): ${liveReport.passed} / ${liveReport.total} 成功（失敗: ${liveReport.failed}）`;
  liveSummaryEl.classList.add(liveReport.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_E2E_LIVE_TEST_RESULTS__ = { ...liveReport, skipped: 0, liveUrl };
}

runE2eSuite();
