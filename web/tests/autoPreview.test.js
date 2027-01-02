/**
 * In-browser ES Module test suite for AssetInk Issue #12
 * (5-second per-layer auto-preview scheduler, 1..10 layer concurrency,
 * non-blocking continuous strokes, >5s coalescing, strict stale/deleted/stop/commit
 * rejection, pause/resume, non-destructive preview close, and #16 monotonic telemetry).
 *
 * Mounts its own section in web/tests/index.html without mutating #3/#5/#6/#10 sections.
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { MAX_LAYERS, stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import { checkHealth, getCapabilities, normalizeServerUrl } from '../src/api/client.js';
import { ConnectionManager } from '../src/editor/connectionManager.js';
import {
  AutoPreviewScheduler,
  DEFAULT_INTERVAL_MS,
} from '../src/editor/autoPreviewScheduler.js';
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

function createFakeClock(startMs = 0) {
  let currentMs = startMs;
  const intervals = new Map();
  let nextId = 1;
  return {
    now: () => currentMs,
    setTime(ms) {
      currentMs = ms;
    },
    advance(deltaMs) {
      const target = currentMs + deltaMs;
      while (true) {
        let nextTimer = null;
        for (const entry of intervals.values()) {
          if (entry.nextFire <= target && (!nextTimer || entry.nextFire < nextTimer.nextFire)) {
            nextTimer = entry;
          }
        }
        if (!nextTimer) break;
        currentMs = nextTimer.nextFire;
        nextTimer.nextFire += nextTimer.ms;
        nextTimer.fn();
      }
      currentMs = target;
    },
    scheduleInterval(fn, ms) {
      const id = nextId++;
      intervals.set(id, { id, fn, ms, nextFire: currentMs + ms });
      return id;
    },
    clearIntervalFn(id) {
      intervals.delete(id);
    },
    activeTimerCount() {
      return intervals.size;
    },
  };
}

function makeSolidCanvas(width, height, fillStyle) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = fillStyle;
  ctx.fillRect(0, 0, width, height);
  return canvas;
}

function makeSolidPngBase64(width, height, fillStyle) {
  return stripPngDataUrlPrefix(makeSolidCanvas(width, height, fillStyle).toDataURL('image/png'));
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

function makeHealthBody(status = 'ready') {
  return {
    api_version: '0.1.0',
    status,
    server_kind: 'mock',
    server_name: 'assetink-mock-server',
    model_loaded: status === 'ready' || status === 'busy',
    active_jobs: 0,
    queued_jobs: 0,
    gpu: { available: false, device_name: 'CPU (mock)', vram_total_mb: null, vram_used_mb: null },
    uptime_ms: 500,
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

function makeGenerateResponse(reqPayload, pngBase64, { width = 96, height = 96, timings = null } = {}) {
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
      steps: 4,
      strength: 0.55,
      guidance_scale: 1.5,
      seed: 42,
      negative_prompt_applied: Boolean(reqPayload.negative_prompt),
      reference_image_applied: Boolean(reqPayload.reference_image),
      region_mask_applied: false,
      material_ids_applied: Array.isArray(reqPayload.materials) ? reqPayload.materials.map((m) => m.id) : [],
      model_id: 'mock-stylizer-v1',
    },
    timings: timings || {
      queue_ms: 0.5,
      preprocess_ms: 1.2,
      gpu_ms: 18.3,
      encode_ms: 1.0,
      total_ms: 21.0,
    },
    warnings: [],
  };
}

function drawCanvasStroke(engine, displayCanvas, canvasPoints, { pointerType = 'pen', pointerId = 31 } = {}) {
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

async function waitFor(predicate, { timeoutMs = 2000, intervalMs = 8, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  if (!predicate()) {
    throw new Error(`Timed out waiting for ${label} (${timeoutMs}ms)`);
  }
}

function createAutoPreviewHarness({
  width = 96,
  height = 96,
  fetchImpl = null,
  clock = createFakeClock(0),
  intervalMs = DEFAULT_INTERVAL_MS,
  autoStart = true,
  decodePng = undefined,
  mockOptionsProvider = null,
} = {}) {
  const sandbox = createOffscreenSandbox('autopreview-test-sandbox', { width: 480, height: 400 });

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
  const generationSlot = document.createElement('div');
  host.appendChild(vpEl);
  host.appendChild(topbarSlot);
  host.appendChild(generationSlot);
  sandbox.appendChild(host);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement: vpEl,
    width,
    height,
    dprProvider: () => 2,
  });
  while (engine.layerStore.layers.length > 1) {
    engine.layerStore.deleteLayer(engine.layerStore.layers[engine.layerStore.layers.length - 1].id);
  }
  engine.layerStore._layerSeq = 1;
  engine.setLayerAutoPreview(engine.layerStore.activeLayerId, true);

  const app = {
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    slots: { topbar: topbarSlot, generation: generationSlot },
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

  const scheduler = new AutoPreviewScheduler({
    engine,
    layerStore: engine.layerStore,
    paletteStore: engine.paletteStore,
    connectionManager: manager,
    intervalMs,
    nowMs: clock.now,
    scheduleInterval: clock.scheduleInterval,
    clearIntervalFn: clock.clearIntervalFn,
    decodePng,
    mockOptionsProvider,
    autoStart,
  });

  const panels = mountEditorPanels({ app, manager, autoPreview: scheduler, root: host });

  return {
    host,
    engine,
    displayCanvas,
    manager,
    scheduler,
    panels,
    clock,
    topbarSlot,
    generationSlot,
    cleanup() {
      scheduler.destroy();
      panels.destroy();
      manager.destroy();
      engine.destroy();
      host.remove();
    },
  };
}

const apUnitTests = [];
function test(name, fn) {
  apUnitTests.push({ name, fn });
}

test('1. 1枚・複数枚・上限10枚の5秒間隔更新と、自動OFF・未変更レイヤーへの不要送信ゼロ保証', async () => {
  const sentRequests = [];
  const previewPng = makeSolidPngBase64(96, 96, 'rgba(60, 180, 140, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      sentRequests.push(payload);
      return makeJsonResponse(200, makeGenerateResponse(payload, previewPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, intervalMs: 5000 });
  try {
    await h.manager.connect();

    // Untouched initial layer (rev 0) sends ZERO requests on 5s tick
    h.clock.advance(5000);
    assertEqual(sentRequests.length, 0, 'untouched layer sends 0 requests');

    // A) Single layer edited -> updated on next 5s tick
    h.engine.selectMaterial('mat_wood');
    drawCanvasStroke(h.engine, h.displayCanvas, [[14, 20], [50, 20]]);
    h.clock.advance(5000);
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 1, { label: '1-layer applied' });
    assertEqual(sentRequests.length, 1, '1 edited layer sent 1 request');
    assertEqual(sentRequests[0].layer_id, 'layer_01', 'sent layer_01');
    assertEqual(sentRequests[0].mode, 'preview', 'mode is preview');
    assert(h.engine.layerStore.hasFreshPreview('layer_01'), 'layer_01 has fresh preview');

    // Next 5s tick with NO changes -> sends ZERO redundant requests!
    h.clock.advance(5000);
    assertEqual(sentRequests.length, 1, 'unchanged layer_01 sends 0 redundant requests');

    // B) Multi-layer (3 layers): layer_02 ON+edited (metal), layer_03 OFF+edited
    const add2 = h.engine.addLayer({ name: '金属飾り', autoPreviewEnabled: true });
    assertEqual(add2.ok, true);
    h.engine.selectMaterial('mat_metal');
    drawCanvasStroke(h.engine, h.displayCanvas, [[20, 50], [70, 50]]);

    const add3 = h.engine.addLayer({ name: '下書き (自動OFF)' });
    assertEqual(add3.ok, true);
    h.engine.setLayerAutoPreview(add3.layer.id, false);
    drawCanvasStroke(h.engine, h.displayCanvas, [[20, 75], [70, 75]]);

    h.clock.advance(5000);
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 2, { label: 'layer_02 applied' });
    assertEqual(sentRequests.length, 2, 'only layer_02 sent (layer_01 unchanged, layer_03 OFF)');
    assertEqual(sentRequests[1].layer_id, 'layer_02', 'sent layer_02');
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_03'), false, 'OFF layer has no preview');

    // Material prompt change on mat_wood ONLY dirties layer_01 (which uses mat_wood), NOT layer_02 (metal)!
    h.engine.updateMaterial('mat_wood', { prompt: 'dark glossy walnut wood handle' });
    h.clock.advance(5000);
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 3, { label: 'wood material update' });
    assertEqual(sentRequests.length, 3, 'only wood layer updated on mat_wood prompt edit');
    assertEqual(sentRequests[2].layer_id, 'layer_01', 'layer_01 refreshed for mat_wood prompt');

    // Global prompt change dirties BOTH ON edited layers (layer_01 & layer_02), still skips OFF layer_03!
    h.engine.paletteStore.setGlobalPrompt('pop dark vector cel shading');
    h.clock.advance(5000);
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 5, { label: 'global prompt 2 layers' });
    assertEqual(sentRequests.length, 5, 'global prompt updated both ON layers only');

    // C) Scale up to MAX_LAYERS (10 layers): add 7 more (layer_04..layer_10), draw on layer_04..layer_09,
    // leave layer_10 untouched, keep layer_03 OFF -> exactly 6 new dirty layers dispatched!
    for (let i = 4; i <= MAX_LAYERS; i += 1) {
      const added = h.engine.addLayer({ name: `レイヤー ${i}`, autoPreviewEnabled: true });
      assertEqual(added.ok, true, `added layer ${i}`);
      if (i < MAX_LAYERS) {
        drawCanvasStroke(h.engine, h.displayCanvas, [[10 + i * 4, 15], [10 + i * 4, 80]]);
      }
    }
    assertEqual(h.engine.layerStore.getLayers().length, MAX_LAYERS, 'at MAX_LAYERS = 10');

    const before10Count = sentRequests.length;
    h.clock.advance(5000);
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 11, {
      label: '10-layer tick (6 newly edited layers)',
    });
    assertEqual(sentRequests.length - before10Count, 6, 'dispatched exactly 6 dirty ON layers out of 10');
    const dispatchedIds = new Set(sentRequests.slice(before10Count).map((r) => r.layer_id));
    assert(!dispatchedIds.has('layer_01'), 'unchanged layer_01 skipped');
    assert(!dispatchedIds.has('layer_02'), 'unchanged layer_02 skipped');
    assert(!dispatchedIds.has('layer_03'), 'OFF layer_03 skipped');
    assert(!dispatchedIds.has('layer_10'), 'untouched layer_10 skipped');
  } finally {
    h.cleanup();
  }
});

test('2. 連続描画（Apple Pencil pointerdown〜move中）のプレビュー到着で線が途切れず非破壊', async () => {
  const previewPng = makeSolidPngBase64(96, 96, 'rgba(210, 80, 160, 1)');
  let pendingGen = null;

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      const d = createDeferred();
      pendingGen = { d, payload };
      return d.promise;
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, autoStart: false });
  try {
    await h.manager.connect();

    // Draw stroke 1 (rev 1) and dispatch preview request
    h.engine.setBrushColor('#8B5A2B');
    h.engine.setBrushSize(8);
    drawCanvasStroke(h.engine, h.displayCanvas, [[12, 20], [80, 20]], { pointerId: 40 });
    const undoCountAfterStroke1 = h.engine.history.getState().undoCount;

    const tickOut = h.scheduler.tick({ reason: 'interval' });
    assertEqual(tickOut.dispatched.length, 1, 'dispatched preview for rev 1');
    assert(pendingGen !== null, 'preview request in flight');

    // Start a CONTINUOUS Apple Pencil stroke 2 along y=60 from x=12..84
    const pStart = h.engine.canvasToScreen(12, 60);
    h.displayCanvas.dispatchEvent(
      makePointerEvent('pointerdown', { clientX: pStart.clientX, clientY: pStart.clientY, pointerId: 41, pointerType: 'pen' })
    );
    for (let x = 20; x <= 44; x += 6) {
      const p = h.engine.canvasToScreen(x, 60);
      h.displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', { clientX: p.clientX, clientY: p.clientY, pointerId: 41, pointerType: 'pen' })
      );
    }
    assertEqual(h.engine.getState().isDrawing, true, 'actively drawing before preview arrives');

    // Preview response for rev 1 arrives RIGHT IN THE MIDDLE of the Apple Pencil stroke!
    pendingGen.d.resolve(makeJsonResponse(200, makeGenerateResponse(pendingGen.payload, previewPng)));
    await tickOut.promises[0];

    // Active stroke MUST NOT be interrupted or dropped!
    assertEqual(h.engine.getState().isDrawing, true, 'still drawing without interruption after preview arrives');
    assertEqual(h.engine.diagnostics.getSnapshot().interruptions.length, 0, 'zero stroke interruptions');

    // Continue stroke smoothly to x=84 and lift
    for (let x = 50; x <= 84; x += 6) {
      const p = h.engine.canvasToScreen(x, 60);
      h.displayCanvas.dispatchEvent(
        makePointerEvent('pointermove', { clientX: p.clientX, clientY: p.clientY, pointerId: 41, pointerType: 'pen' })
      );
    }
    const pEnd = h.engine.canvasToScreen(84, 60);
    h.displayCanvas.dispatchEvent(
      makePointerEvent('pointerup', { clientX: pEnd.clientX, clientY: pEnd.clientY, pointerId: 41, pointerType: 'pen', pressure: 0 })
    );

    // Every point along stroke 2 (x=14..82 at y=60) must be solidly painted with NO break!
    const img = h.engine.getActiveLayerImageData();
    for (let x = 14; x <= 82; x += 4) {
      assertEqual(getPixel(img, x, 60)[3], 255, `continuous stroke pixel intact at (${x}, 60)`);
    }
    // Undo history incremented ONLY by stroke 2 (never by preview arrival!)
    assertEqual(
      h.engine.history.getState().undoCount,
      undoCountAfterStroke1 + 1,
      'preview added zero undo entries'
    );
  } finally {
    h.cleanup();
  }
});

test('3. 処理が5秒を超過したときの中間入力間引き（最新のみ送信）と古いrev/設定応答の破棄', async () => {
  const sentRevisions = [];
  const sentPrompts = [];
  const deferreds = [];
  const pngRev1 = makeSolidPngBase64(96, 96, 'rgba(220, 40, 40, 1)');
  const pngRev4 = makeSolidPngBase64(96, 96, 'rgba(40, 200, 90, 1)');
  const pngPromptB = makeSolidPngBase64(96, 96, 'rgba(60, 120, 240, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      sentRevisions.push(payload.edit_revision);
      sentPrompts.push(payload.global_prompt);
      const d = createDeferred();
      deferreds.push({ d, payload });
      return d.promise;
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const clock = createFakeClock(0);
  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, clock, intervalMs: 5000 });
  try {
    await h.manager.connect();

    // t=0: stroke 1 (rev 1)
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 20], [50, 20]]);
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, 1);

    // t=5000: Tick 1 sends rev 1 (which will take >5s!)
    clock.advance(5000);
    assertEqual(sentRevisions.length, 1, 'Tick 1 dispatched rev 1');
    assertEqual(sentRevisions[0], 1);

    // t=6000..7000: User keeps drawing rev 2 and rev 3 while rev 1 is still running!
    clock.advance(1000);
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 35], [50, 35]]);
    clock.advance(1000);
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 50], [50, 50]]);
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, 3);

    // t=10000: Tick 2 fires while rev 1 is STILL in-flight -> MUST coalesce, NOT queue rev 2 or rev 3!
    clock.advance(3000);
    assertEqual(sentRevisions.length, 1, 'Tick 2 must NOT stack a second request while rev 1 is busy');
    assertEqual(h.scheduler.getMetricsSnapshot().counters.coalesced_ticks, 1, 'coalesced tick recorded');

    // t=11000: User draws rev 4 before rev 1 finishes
    clock.advance(1000);
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 65], [50, 65]]);
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, 4);

    // t=13000: Slow rev 1 finally returns! It MUST be discarded and ONLY latest rev 4 dispatched next!
    clock.advance(2000);
    deferreds[0].d.resolve(makeJsonResponse(200, makeGenerateResponse(deferreds[0].payload, pngRev1)));
    await waitFor(() => sentRevisions.length === 2, { label: 'coalesced latest rev 4 dispatched' });

    assertEqual(sentRevisions[0], 1, 'first request was rev 1');
    assertEqual(sentRevisions[1], 4, 'second request skipped rev 2 & rev 3 and sent ONLY latest rev 4!');
    assertEqual(h.scheduler.getMetricsSnapshot().counters.discarded_stale, 1, 'old rev 1 discarded');
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'rev 1 was never applied');

    // Resolve rev 4 -> applied cleanly!
    deferreds[1].d.resolve(makeJsonResponse(200, makeGenerateResponse(deferreds[1].payload, pngRev4)));
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 1, { label: 'rev 4 applied' });
    assertEqual(h.engine.layerStore.getLayer('layer_01').previewRequestId, deferreds[1].payload.request_id);

    // Settings-change stale rejection (same editRevision=4, different globalPrompt!)
    h.engine.paletteStore.setGlobalPrompt('style A');
    clock.advance(5000);
    assertEqual(deferreds.length, 3, 'dispatched style A for rev 4');

    // User changes prompt to style B while style A is still in-flight (editRevision stays 4!)
    h.engine.paletteStore.setGlobalPrompt('style B');
    deferreds[2].d.resolve(makeJsonResponse(200, makeGenerateResponse(deferreds[2].payload, pngRev1)));
    await waitFor(() => deferreds.length === 4, { label: 'follow-up style B dispatched' });
    assertEqual(sentPrompts[3], 'style B', 'follow-up sent latest style B');
    assertEqual(h.scheduler.getMetricsSnapshot().counters.discarded_stale, 2, 'stale style A discarded');

    deferreds[3].d.resolve(makeJsonResponse(200, makeGenerateResponse(deferreds[3].payload, pngPromptB)));
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 2, { label: 'style B applied' });
    assertEqual(h.engine.layerStore.getLayer('layer_01').previewRequestId, deferreds[3].payload.request_id);
  } finally {
    h.cleanup();
  }
});

test('4. 逆順応答（新応答の後に届いた旧応答）・削除済みレイヤー・新規キャンバス・サーバー切替の遅延応答破棄', async () => {
  const pngOld = makeSolidPngBase64(96, 96, 'rgba(240, 30, 30, 1)');
  const pngNew = makeSolidPngBase64(96, 96, 'rgba(30, 210, 80, 1)');
  const inFlight = [];

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.includes('/jobs/') && url.endsWith('/cancel')) {
      return makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: 'ignored',
        status: 'cancelled',
        previous_state: 'running',
        cancelled: true,
      });
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      const d = createDeferred();
      // Ignore abort signal on purpose to verify post-decode / epoch / layer-delete guards
      inFlight.push({ d, payload });
      return d.promise;
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, autoStart: false });
  try {
    await h.manager.connect();

    // A) Deleted layer late response must NEVER apply or bleed onto another layer
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 25], [60, 25]]);
    const add2 = h.engine.addLayer({ name: '削除対象', autoPreviewEnabled: true });
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 55], [60, 55]]);
    const tick1 = h.scheduler.tick();
    assertEqual(tick1.dispatched.length, 2, 'dispatched layer_01 and layer_02');

    // Delete layer_02 while its request is in-flight!
    h.engine.deleteLayer(add2.layer.id);
    assertEqual(h.engine.layerStore.getLayer('layer_02'), null, 'layer_02 deleted');

    // Resolve layer_01 cleanly, then resolve deleted layer_02 late
    inFlight[0].d.resolve(makeJsonResponse(200, makeGenerateResponse(inFlight[0].payload, pngNew)));
    inFlight[1].d.resolve(makeJsonResponse(200, makeGenerateResponse(inFlight[1].payload, pngOld)));
    await Promise.all(tick1.promises);

    assertEqual(h.engine.layerStore.getLayer('layer_01').previewRequestId, inFlight[0].payload.request_id);
    assertEqual(h.engine.layerStore.getLayer('layer_02'), null, 'deleted layer stays deleted');
    const l1PreviewPx = getPixel(
      h.engine.layerStore.getLayer('layer_01').previewCtx.getImageData(0, 0, 96, 96),
      10,
      10
    );
    assertEqual(l1PreviewPx[1], 210, 'layer_01 kept its own green preview (deleted layer_02 never bled)');

    // B) Out-of-order: rev=1 (late) arrives AFTER rev=2 (fast) via reconnect/overlapping response
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 70], [60, 70]]); // rev 2
    const tick2 = h.scheduler.tick();
    const slowRev2Req = inFlight[2];

    // Reconnect and draw rev 3 -> rev 3 arrives & displays FIRST!
    await h.manager.reconnect();
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 80], [60, 80]]); // rev 3
    const tick3 = h.scheduler.tick();
    const fastRev3Req = inFlight[3];

    fastRev3Req.d.resolve(makeJsonResponse(200, makeGenerateResponse(fastRev3Req.payload, pngNew)));
    await tick3.promises[0];
    assertEqual(h.engine.layerStore.getLayer('layer_01').previewRequestId, fastRev3Req.payload.request_id);

    // Now older rev 2 resolves late -> MUST be discarded!
    slowRev2Req.d.resolve(makeJsonResponse(200, makeGenerateResponse(slowRev2Req.payload, pngOld)));
    await tick2.promises[0];
    assertEqual(
      h.engine.layerStore.getLayer('layer_01').previewRequestId,
      fastRev3Req.payload.request_id,
      'late old response must NEVER overwrite newer preview'
    );

    // C) newDocument() (documentEpoch) mid-flight discards old-document response even if new doc has layer_01 rev 1!
    drawCanvasStroke(h.engine, h.displayCanvas, [[20, 20], [50, 20]]); // rev 4
    const tickOldDoc = h.scheduler.tick();
    const oldDocReq = inFlight[4];

    h.engine.newDocument(96, 96); // documentEpoch++ -> brand-new layer_01 rev 0
    oldDocReq.d.resolve(makeJsonResponse(200, makeGenerateResponse(oldDocReq.payload, pngOld)));
    await tickOldDoc.promises[0];
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'pre-newDocument preview discarded');
  } finally {
    h.cleanup();
  }
});

test('5. 自動更新の一時停止・再開、および生成停止・手動確定後に古いプレビューが復活しないこと', async () => {
  const pngOld = makeSolidPngBase64(96, 96, 'rgba(230, 50, 50, 1)');
  const pngLatest = makeSolidPngBase64(96, 96, 'rgba(50, 180, 230, 1)');
  const deferreds = [];

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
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
      const d = createDeferred();
      deferreds.push({ d, payload });
      return d.promise;
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const clock = createFakeClock(0);
  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, clock, intervalMs: 5000 });
  try {
    await h.manager.connect();

    // A) Pause stops new dispatches; resume immediately sends latest drawing!
    h.manager.setAutoPreviewPaused(true);
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 20], [55, 20]]); // rev 1
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 35], [55, 35]]); // rev 2
    clock.advance(15000); // 3 full 5s ticks while paused
    assertEqual(deferreds.length, 0, 'paused scheduler sends 0 requests');

    // Resume -> immediately dispatches ONLY latest rev 2!
    h.manager.setAutoPreviewPaused(false);
    assertEqual(deferreds.length, 1, 'resume immediately dispatches latest dirty layer');
    assertEqual(deferreds[0].payload.edit_revision, 2, 'resume sent latest rev 2');
    deferreds[0].d.resolve(makeJsonResponse(200, makeGenerateResponse(deferreds[0].payload, pngLatest)));
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.applied === 1, { label: 'resume applied' });

    // B) Stop generation -> old preview MUST NOT resurrect, and next tick does not auto-resurrect stopped rev!
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 50], [55, 50]]); // rev 3
    clock.advance(5000);
    assertEqual(deferreds.length, 2, 'dispatched rev 3');
    const stoppedReq = deferreds[1];

    await h.manager.stopGeneration();
    // Even if server/transport resolves the stopped request late with HTTP 200 -> discarded!
    stoppedReq.d.resolve(makeJsonResponse(200, makeGenerateResponse(stoppedReq.payload, pngOld)));
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.cancelled >= 1, {
      label: 'stopped request settled as cancelled',
    });
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'stopped preview did not resurrect');

    clock.advance(5000);
    assertEqual(deferreds.length, 2, 'next tick does not resurrect stopped snapshot without a new edit');

    // C) Manual commit (commitLayerGeneration) while auto-preview is in-flight -> old preview NEVER resurrects!
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 65], [55, 65]]); // rev 4
    clock.advance(5000);
    assertEqual(deferreds.length, 3, 'dispatched rev 4');
    const preCommitReq = deferreds[2];

    const finishCanvas = makeSolidCanvas(96, 96, 'rgba(90, 150, 220, 1)');
    const commitRes = h.engine.commitLayerGeneration('layer_01', finishCanvas);
    assertEqual(commitRes.ok, true, 'manual commit succeeded (rev 5)');

    // Old rev 4 preview arrives after manual commit -> MUST NOT resurrect!
    preCommitReq.d.resolve(makeJsonResponse(200, makeGenerateResponse(preCommitReq.payload, pngOld)));
    await waitFor(() => h.scheduler.getMetricsSnapshot().counters.cancelled >= 2, {
      label: 'pre-commit request cancelled cleanly',
    });
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'old preview did not resurrect after commit');

    // Next tick right after commit -> does NOT overwrite freshly committed art with a preview
    clock.advance(5000);
    assertEqual(deferreds.length, 3, 'no redundant preview right after manual commit');

    // User draws a new stroke AFTER commit (rev 6) -> next tick sends composite (committed + new stroke)!
    drawCanvasStroke(h.engine, h.displayCanvas, [[15, 80], [55, 80]]);
    clock.advance(5000);
    assertEqual(deferreds.length, 4, 'post-commit edit triggers fresh preview');
    assertEqual(deferreds[3].payload.edit_revision, 6, 'sent rev 6');
  } finally {
    h.cleanup();
  }

  // D) Stop invoked DURING async PNG decode (after HTTP 200 already returned) MUST still reject preview!
  const decodeGate = createDeferred();
  const decodedCanvas = makeSolidCanvas(96, 96, 'rgba(220, 40, 40, 1)');
  const decodePngB64 = stripPngDataUrlPrefix(decodedCanvas.toDataURL('image/png'));
  const hDecode = createAutoPreviewHarness({
    autoStart: false,
    decodePng: async () => {
      await decodeGate.promise;
      return decodedCanvas;
    },
    fetchImpl: async (url, init = {}) => {
      if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
      if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
      if (url.endsWith('/generate')) {
        return makeJsonResponse(200, makeGenerateResponse(JSON.parse(init.body), decodePngB64));
      }
      throw new Error(`Unexpected URL: ${url}`);
    },
  });
  try {
    await hDecode.manager.connect();
    drawCanvasStroke(hDecode.engine, hDecode.displayCanvas, [[15, 30], [65, 30]]);
    const tDecode = hDecode.scheduler.tick();
    // Wait until HTTP 200 finished and scheduler is awaiting decodeGate
    await waitFor(() => hDecode.manager.getActiveJobs().length === 0, {
      label: 'HTTP finished and entered async PNG decode',
    });
    // User presses Stop while PNG decode is in progress
    await hDecode.manager.stopGeneration();
    decodeGate.resolve();
    const resDecode = await tDecode.promises[0];
    assertEqual(resDecode.outcome, 'discarded_stale', 'mid-decode stopped preview discarded');
    assertEqual(resDecode.reason, 'stopped', 'discard reason is stopped');
    assertEqual(hDecode.engine.layerStore.hasFreshPreview('layer_01'), false, 'mid-decode preview never displayed');
  } finally {
    hDecode.cleanup();
  }
});

test('6. プレビューを閉じると描画と確定済みの絵が元のまま残り、取り消し履歴が増えない', async () => {
  const pngA = makeSolidPngBase64(96, 96, 'rgba(200, 60, 180, 1)');
  const pngB = makeSolidPngBase64(96, 96, 'rgba(60, 200, 200, 1)');
  let callNum = 0;

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      callNum += 1;
      const payload = JSON.parse(init.body);
      return makeJsonResponse(200, makeGenerateResponse(payload, callNum === 1 ? pngA : pngB));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createAutoPreviewHarness({ fetchImpl: mockFetch, autoStart: false });
  try {
    await h.manager.connect();

    // Commit an AI base + draw a hand-drawn stroke on top
    const committedArt = makeSolidCanvas(96, 96, 'rgba(120, 90, 60, 1)');
    h.engine.commitLayerGeneration('layer_01', committedArt);
    h.engine.setBrushColor('#2B6CB0');
    drawCanvasStroke(h.engine, h.displayCanvas, [[20, 48], [76, 48]]);

    const expectedComposite = cloneImageData(h.engine.getActiveLayerImageData());
    const expectedUndoCount = h.engine.history.getState().undoCount;
    const expectedRev = h.engine.layerStore.getActiveLayer().editRevision;

    // Run 2 auto-preview updates (via prompt change)
    await Promise.all(h.scheduler.tick().promises);
    h.engine.paletteStore.setGlobalPrompt('vivid illustration');
    await Promise.all(h.scheduler.tick().promises);

    assertEqual(h.scheduler.getMetricsSnapshot().counters.applied, 2, '2 previews applied');
    assertEqual(h.engine.history.getState().undoCount, expectedUndoCount, 'undo history count unchanged');
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, expectedRev, 'editRevision unchanged');

    // Hide & close previews -> committed + drawing pixels remain bit-for-bit identical!
    h.engine.setShowPreviews(false);
    assertImageDataEqual(h.engine.getActiveLayerImageData(), expectedComposite, 'hiding preview preserves committed+drawing');
    h.engine.clearAllPreviews();
    assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), false, 'preview cleared');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), expectedComposite, 'closing preview preserves committed+drawing');
    assertEqual(h.engine.history.getState().undoCount, expectedUndoCount, 'closing preview adds 0 undo entries');
  } finally {
    h.cleanup();
  }
});

test('7. #16 引き継ぎ用の単調時計計測ログ（request_id / layer_id / edit_revision / 5秒待機と送信→表示の分離）', async () => {
  const clock = createFakeClock(1000);
  const previewCanvas = makeSolidCanvas(96, 96, 'rgba(80, 170, 220, 1)');
  const previewPng = stripPngDataUrlPrefix(previewCanvas.toDataURL('image/png'));

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      // Advance fake monotonic clock by 320 ms to simulate network + server processing
      clock.setTime(clock.now() + 320);
      return makeJsonResponse(
        200,
        makeGenerateResponse(payload, previewPng, {
          timings: {
            queue_ms: 2.5,
            preprocess_ms: 5.0,
            gpu_ms: 290.0,
            encode_ms: 12.5,
            total_ms: 310.0,
          },
        })
      );
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  // Custom decodePng advancing fake clock by 25 ms to verify decode+render separation deterministically
  const fakeDecodePng = async () => {
    clock.setTime(clock.now() + 25);
    return previewCanvas;
  };

  const h = createAutoPreviewHarness({
    fetchImpl: mockFetch,
    clock,
    autoStart: false,
    decodePng: fakeDecodePng,
  });
  try {
    await h.manager.connect();

    // Edit occurs at t = 1000 ms
    clock.setTime(1000);
    drawCanvasStroke(h.engine, h.displayCanvas, [[18, 40], [72, 40]]);

    // 5s polling tick occurs 4000 ms later at t = 5000 ms
    clock.setTime(5000);
    const out = h.scheduler.tick({ reason: 'interval' });
    await Promise.all(out.promises);

    const snap = h.scheduler.getMetricsSnapshot();
    assertEqual(snap.counters.applied, 1, '1 applied record');
    assertEqual(snap.records.length, 1, '1 telemetry record');

    const rec = snap.records[0];
    assertEqual(rec.layer_id, 'layer_01', 'layer_id tracked');
    assertEqual(rec.edit_revision, 1, 'edit_revision tracked');
    assert(typeof rec.request_id === 'string' && rec.request_id.length > 0, 'request_id tracked');
    assertEqual(rec.edit_at_ms, 1000, 'edit_at_ms recorded on monotonic clock');
    assertEqual(rec.sent_at_ms, 5000, 'sent_at_ms recorded');
    assertEqual(rec.response_at_ms, 5320, 'response_at_ms recorded');
    assertEqual(rec.displayed_at_ms, 5345, 'displayed_at_ms recorded after decode & render');
    assertEqual(rec.poll_wait_ms, 4000, '5s interval wait separated cleanly');
    assertEqual(rec.send_to_display_ms, 345, 'send_to_display_ms excludes 5s interval wait');
    assertEqual(rec.edit_to_display_ms, 4345, 'edit_to_display_ms includes 5s interval wait');
    assertEqual(rec.server_timings.gpu_ms, 290.0, 'server gpu_ms recorded separately');
    assertEqual(rec.server_is_test, true, 'mock origin recorded with request');
    assertEqual(snap.summary.server_gpu_ms.count, 0, 'mock timing excluded from GPU stats');
    assertEqual(snap.summary.send_to_display_ms.median, 345, 'summary send_to_display median');
    assertEqual(snap.summary.edit_to_display_ms.median, 4345, 'summary edit_to_display median');

    const md = h.scheduler.formatMetricsMarkdown();
    assert(md.includes(rec.request_id), 'Markdown report includes request_id');
    assert(md.includes('layer_01'), 'Markdown report includes layer_id');
    assert(md.includes('345.0'), 'Markdown report includes send_to_display_ms');
    assert(md.includes('test (simulated)') && !md.includes('290.0'), 'Markdown identifies simulated timing');

    // UI panel telemetry box updated cleanly
    const logText = h.generationSlot.querySelector('#editor-metrics-log').textContent;
    assert(logText.includes(rec.request_id), 'UI metrics log shows request_id');
    assert(logText.includes('simulated=') && !logText.includes('gpu='), 'test timing is labelled');
  } finally {
    h.cleanup();
  }
});

// --- Optional Live Mock Server Integration Tests ---
function getLiveMockUrl() {
  try {
    const params = new URLSearchParams(window.location.search);
    const param = params.get('liveMock');
    if (param && param !== '1' && param !== 'true') {
      return normalizeServerUrl(param);
    }
  } catch {
    // Fallback
  }
  return 'http://127.0.0.1:18000';
}

function isLiveMockRequired() {
  try {
    const params = new URLSearchParams(window.location.search);
    return params.get('requireLiveMock') === '1' || params.get('requireLiveMock') === 'true';
  } catch {
    return false;
  }
}

async function probeLiveServer(liveUrl) {
  try {
    await checkHealth(liveUrl, { timeoutMs: 1200 });
    const caps = await getCapabilities(liveUrl, { timeoutMs: 1200 });
    return {
      reachable: true,
      hasFaultInjection: Boolean(caps.data && caps.data.features && caps.data.features.mock_fault_injection),
    };
  } catch {
    return { reachable: false };
  }
}

function buildLiveAutoPreviewTests(liveUrl, probe) {
  const list = [
    {
      name: `Live-AP-1. 実サーバー (${liveUrl}) 複数レイヤー自動プレビュー更新と #16 計測記録`,
      async fn() {
        const h = createAutoPreviewHarness({ width: 96, height: 96, autoStart: false });
        try {
          const existing = h.manager.getServers().find((s) => s.url === liveUrl);
          const srv =
            existing || h.manager.registerServer({ name: 'Live Server', url: liveUrl, kindHint: 'mock' });
          await h.manager.selectServer(srv.id, { autoConnect: true });

          drawCanvasStroke(h.engine, h.displayCanvas, [[14, 30], [74, 30]]);
          const l2 = h.engine.addLayer({ name: 'レイヤー 2', autoPreviewEnabled: true });
          drawCanvasStroke(h.engine, h.displayCanvas, [[14, 60], [74, 60]]);
          const l3 = h.engine.addLayer({ name: '自動OFF' });
          h.engine.setLayerAutoPreview(l3.layer.id, false);
          drawCanvasStroke(h.engine, h.displayCanvas, [[14, 80], [74, 80]]);

          const out = h.scheduler.tick({ reason: 'live_test' });
          assertEqual(out.dispatched.length, 2, '2 ON layers dispatched');
          await Promise.all(out.promises);

          assertEqual(h.engine.layerStore.hasFreshPreview('layer_01'), true, 'layer_01 preview applied');
          assertEqual(h.engine.layerStore.hasFreshPreview(l2.layer.id), true, 'layer_02 preview applied');
          assertEqual(h.engine.layerStore.hasFreshPreview(l3.layer.id), false, 'OFF layer skipped');

          const snap = h.scheduler.getMetricsSnapshot();
          assertEqual(snap.counters.applied, 2, '2 live records applied');
          assert(snap.records[0].server_timings && Number.isFinite(snap.records[0].server_timings.gpu_ms), 'real server gpu_ms captured');
        } finally {
          h.cleanup();
        }
      },
    },
  ];

  if (probe.hasFaultInjection) {
    list.push({
      name: `Live-AP-2. 実 mock_server の遅延応答・途中停止・古い応答破棄`,
      async fn() {
        const h = createAutoPreviewHarness({
          width: 96,
          height: 96,
          autoStart: false,
          mockOptionsProvider: ({ editRevision }) => ({
            mock: { delay_ms: editRevision === 1 ? 600 : 40 },
          }),
        });
        try {
          const existing = h.manager.getServers().find((s) => s.url === liveUrl);
          const srv =
            existing || h.manager.registerServer({ name: 'Live Mock', url: liveUrl, kindHint: 'mock' });
          await h.manager.selectServer(srv.id, { autoConnect: true });

          drawCanvasStroke(h.engine, h.displayCanvas, [[14, 30], [74, 30]]); // rev 1 (600ms slow)
          const t1 = h.scheduler.tick();
          await new Promise((r) => setTimeout(r, 80));

          // Edit to rev 2 while rev 1 is running -> rev 1 discarded on arrival and rev 2 applied!
          drawCanvasStroke(h.engine, h.displayCanvas, [[14, 60], [74, 60]]); // rev 2 (40ms fast)
          await Promise.all(t1.promises);
          await waitFor(() => h.engine.layerStore.hasFreshPreview('layer_01'), {
            timeoutMs: 3000,
            label: 'live coalesced rev 2 applied',
          });
          assertEqual(h.engine.layerStore.getLayer('layer_01').previewRevision, 2, 'applied rev 2, discarded rev 1');
          assert(h.scheduler.getMetricsSnapshot().counters.discarded_stale >= 1, 'live rev 1 discarded as stale');
        } finally {
          h.cleanup();
        }
      },
    });
  }

  return list;
}

function ensureSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('autopreview-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'autopreview-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk 5秒自動プレビュー テストスイート（Issue #12）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'autopreview-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'autopreview-test-results';
  resultsEl.className = 'results';

  const liveSummaryEl = document.createElement('div');
  liveSummaryEl.id = 'autopreview-live-summary';
  liveSummaryEl.className = 'summary';
  liveSummaryEl.style.marginTop = '12px';
  liveSummaryEl.textContent = 'ライブサーバーを確認中...';

  const liveResultsEl = document.createElement('ul');
  liveResultsEl.id = 'autopreview-live-results';
  liveResultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  section.appendChild(liveSummaryEl);
  section.appendChild(liveResultsEl);
  container.appendChild(section);
  return section;
}

async function executeTests(list, resultsEl) {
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

async function runAutoPreviewTests() {
  ensureSection();
  const summaryEl = document.getElementById('autopreview-test-summary');
  const resultsEl = document.getElementById('autopreview-test-results');

  const report = await executeTests(apUnitTests, resultsEl);
  summaryEl.textContent = `結果 (Issue #12 モック検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_AUTOPREVIEW_TEST_RESULTS__ = report;

  const liveSummaryEl = document.getElementById('autopreview-live-summary');
  const liveResultsEl = document.getElementById('autopreview-live-results');
  const liveUrl = getLiveMockUrl();
  const probe = await probeLiveServer(liveUrl);

  if (!probe.reachable) {
    if (isLiveMockRequired()) {
      liveSummaryEl.classList.add('is-fail');
      liveSummaryEl.textContent = `FAIL — ライブサーバー (${liveUrl}) に接続できません（requireLiveMock=1 指定）`;
      window.__ASSETINK_AUTOPREVIEW_LIVE_TEST_RESULTS__ = { passed: 0, failed: 1, skipped: 0, total: 1, liveUrl };
    } else {
      liveSummaryEl.textContent = `SKIP — ${liveUrl} が未起動のため省略しました（起動コマンド: python3 -m server.mock_server --host 127.0.0.1 --port 18000）`;
      window.__ASSETINK_AUTOPREVIEW_LIVE_TEST_RESULTS__ = { passed: 0, failed: 0, skipped: 1, total: 0, liveUrl };
    }
    return;
  }

  const liveTests = buildLiveAutoPreviewTests(liveUrl, probe);
  const liveReport = await executeTests(liveTests, liveResultsEl);
  liveSummaryEl.textContent = `ライブ結果 (Issue #12 · ${liveUrl}): ${liveReport.passed} / ${liveReport.total} 成功（失敗: ${liveReport.failed}）`;
  liveSummaryEl.classList.add(liveReport.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_AUTOPREVIEW_LIVE_TEST_RESULTS__ = { ...liveReport, skipped: 0, liveUrl };
}

enqueueTestSuite(runAutoPreviewTests);
