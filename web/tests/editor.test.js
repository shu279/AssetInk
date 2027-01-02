/**
 * In-browser ES Module test suite for AssetInk Issue #10
 * (GPU Server Connection, Session Epoch Isolation, Offline Resilience, Error Classification,
 * Auto-Preview Pause vs Active Stop, and Single-Sketch Test Send).
 *
 * Runs cleanly alongside canvas.test.js inside web/tests/index.html without mutating
 * Issue #3's summary/results DOM, plus an optional live mock server integration section
 * targeting http://127.0.0.1:18000 (or ?liveMock=<url>).
 */

import { CanvasEngine, TOOLS } from '../src/canvas/engine.js';
import { stripPngDataUrlPrefix } from '../src/canvas/layerStore.js';
import {
  ERROR_KINDS,
  validateServerUrl,
  normalizeServerUrl,
  redactUrlForLog,
  checkHealth,
  getCapabilities,
} from '../src/api/client.js';
import {
  ConnectionManager,
  CONNECTION_STATES,
} from '../src/editor/connectionManager.js';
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
    getItem(key) {
      return map.has(key) ? map.get(key) : null;
    },
    setItem(key, value) {
      map.set(key, String(value));
    },
    removeItem(key) {
      map.delete(key);
    },
    dump() {
      return Object.fromEntries(map.entries());
    },
  };
}

function makeSolidPngBase64(width, height, fillStyle = 'rgba(40, 180, 120, 1)') {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = fillStyle;
  ctx.fillRect(0, 0, width, height);
  return stripPngDataUrlPrefix(canvas.toDataURL('image/png'));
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

function makeHealthBody(status = 'ready', { serverKind = 'mock', error = null } = {}) {
  return {
    api_version: '0.1.0',
    status,
    server_kind: serverKind,
    server_name: `assetink-${serverKind}-server`,
    model_loaded: status === 'ready' || status === 'busy',
    active_jobs: status === 'busy' ? 1 : 0,
    queued_jobs: 0,
    gpu: {
      available: serverKind === 'gpu',
      device_name: serverKind === 'gpu' ? 'NVIDIA A100-SXM4-40GB' : 'CPU (mock)',
      vram_total_mb: serverKind === 'gpu' ? 40960 : null,
      vram_used_mb: serverKind === 'gpu' ? 12000 : null,
    },
    uptime_ms: 1234.5,
    error,
  };
}

function makeCapabilitiesBody({
  serverKind = 'mock',
  previewSupportsNegative = true,
  mockFaultInjection = true,
} = {}) {
  return {
    api_version: '0.1.0',
    server_kind: serverKind,
    coordinate_system: {
      origin: 'top_left',
      pixel_center_offset: 0.5,
      alpha_mode: 'straight',
      image_format: 'png_rgba_8bit',
      mask_format: 'png_rgba_white_alpha_or_gray_8bit',
    },
    resolution: {
      min_width: 64,
      min_height: 64,
      max_width: 2048,
      max_height: 2048,
      recommended_multiple: 8,
    },
    modes: {
      preview: {
        supported: true,
        supports_negative_prompt: previewSupportsNegative,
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
    reference_image: {
      supported: true,
      modes: ['style'],
      weight_min: 0.0,
      weight_max: 1.0,
      default_weight: 0.6,
    },
    materials: { supported: true, max_materials: 16 },
    limits: { max_layers_recommended: 10, max_request_bytes: 33554432 },
    features: {
      cancellation: true,
      stage_timings: true,
      mock_fault_injection: mockFaultInjection,
    },
  };
}

function makeGenerateSuccessBody(reqPayload, outputBase64, { width = 96, height = 96, totalMs = 12.4 } = {}) {
  return {
    api_version: '0.1.0',
    request_id: reqPayload.request_id,
    layer_id: reqPayload.layer_id,
    edit_revision: reqPayload.edit_revision,
    mode: reqPayload.mode,
    status: 'completed',
    width,
    height,
    image_png_base64: outputBase64,
    applied_settings: {
      mode: reqPayload.mode,
      steps: 4,
      strength: 0.55,
      guidance_scale: 1.5,
      seed: 42,
      negative_prompt_applied: Boolean(reqPayload.negative_prompt),
      reference_image_applied: false,
      region_mask_applied: false,
      material_ids_applied: [],
      model_id: 'mock-stylizer-v1',
    },
    timings: {
      queue_ms: 0.2,
      preprocess_ms: 1.1,
      gpu_ms: Math.max(1, totalMs - 2.0),
      encode_ms: 0.7,
      total_ms: totalMs,
    },
    warnings: [],
  };
}

function drawCanvasStroke(engine, displayCanvas, canvasPoints, { pointerType = 'pen', pointerId = 11 } = {}) {
  assert(canvasPoints.length >= 2, 'drawCanvasStroke requires at least 2 points');
  const first = engine.canvasToScreen(canvasPoints[0][0], canvasPoints[0][1]);
  displayCanvas.dispatchEvent(
    makePointerEvent('pointerdown', {
      clientX: first.clientX,
      clientY: first.clientY,
      pointerId,
      pointerType,
    })
  );
  for (let i = 1; i < canvasPoints.length; i += 1) {
    const pt = engine.canvasToScreen(canvasPoints[i][0], canvasPoints[i][1]);
    displayCanvas.dispatchEvent(
      makePointerEvent('pointermove', {
        clientX: pt.clientX,
        clientY: pt.clientY,
        pointerId,
        pointerType,
      })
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

function createEditorTestHarness({ width = 96, height = 96, fetchImpl, storage = createMemoryStorage() } = {}) {
  const sandbox = createOffscreenSandbox('editor-test-sandbox', { width: 480, height: 400 });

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

  const app = {
    engine,
    layerStore: engine.layerStore,
    slots: { topbar: topbarSlot, generation: generationSlot },
    registerPanel(slotName, element) {
      const target = this.slots[slotName];
      target.appendChild(element);
      return () => {
        if (element.parentNode === target) target.removeChild(element);
      };
    },
  };

  const manager = new ConnectionManager({
    engine,
    layerStore: engine.layerStore,
    fetchImpl,
    storage,
  });

  const panels = mountEditorPanels({ app, manager, root: host });

  return {
    host,
    engine,
    displayCanvas,
    app,
    manager,
    panels,
    storage,
    topbarSlot,
    generationSlot,
    cleanup() {
      panels.destroy();
      manager.destroy();
      engine.destroy();
      host.remove();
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

async function waitFor(predicate, { timeoutMs = 1500, intervalMs = 10, label = 'condition' } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (predicate()) return;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  if (!predicate()) {
    throw new Error(`Timed out waiting for ${label} (${timeoutMs}ms)`);
  }
}

const unitTests = [];
function test(name, fn) {
  unitTests.push({ name, fn });
}

test('1. URL検証・正規化・認証情報拒否と localStorage 永続化（機密非保存）', async () => {
  assertEqual(
    normalizeServerUrl('  http://127.0.0.1:18000///  '),
    'http://127.0.0.1:18000',
    'trailing slashes stripped'
  );
  assertEqual(
    normalizeServerUrl('https://gpu.example.local/api/v1/'),
    'https://gpu.example.local/api/v1',
    'path trailing slash stripped'
  );

  // Reject non-http(s), credentials, and query/hash tokens
  for (const bad of [
    '',
    'ftp://127.0.0.1:18000',
    'javascript:alert(1)',
    'http://user:secretpass@127.0.0.1:18000',
    'https://token@gpu.example.local:8443',
    'http://127.0.0.1:18000/?api_key=supersecret',
    'http://127.0.0.1:18000/#secret-fragment',
  ]) {
    const res = validateServerUrl(bad);
    assertEqual(res.valid, false, `must reject unsafe URL: ${bad}`);
  }

  assertEqual(
    redactUrlForLog('http://alice:topsecret@127.0.0.1:18000/sub/?token=abc#frag'),
    'http://127.0.0.1:18000/sub',
    'redactUrlForLog removes credentials, query, and hash'
  );

  const storage = createMemoryStorage();
  const mgr1 = new ConnectionManager({ storage, fetchImpl: async () => makeJsonResponse(200, {}) });
  try {
    const added = mgr1.registerServer({
      name: '自宅 A100 SSH転送',
      url: 'http://127.0.0.1:18001/',
      kindHint: 'gpu',
      select: true,
    });
    assertEqual(added.url, 'http://127.0.0.1:18001', 'normalized stored URL');
    const serialized = JSON.stringify(storage.dump());
    assert(!serialized.includes('secret'), 'no secrets persisted');
    assert(serialized.includes('http://127.0.0.1:18001'), 'server URL persisted');

    // Reload in a fresh manager instance
    const mgr2 = new ConnectionManager({ storage, fetchImpl: async () => makeJsonResponse(200, {}) });
    try {
      assertEqual(mgr2.getServers().length, 2, 'default + newly registered server reloaded');
      assertEqual(mgr2.getSelectedServer().url, 'http://127.0.0.1:18001', 'selected server restored');
    } finally {
      mgr2.destroy();
    }
  } finally {
    mgr1.destroy();
  }
});

test('2. 複数サーバーURLの登録・選択・編集・削除と「選択先のみ送信」保証', async () => {
  const seenUrls = [];
  const previewPng = makeSolidPngBase64(96, 96, 'rgba(100, 140, 220, 1)');

  const mockFetch = async (url, init = {}) => {
    seenUrls.push(url);
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready', { serverKind: 'gpu' }));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody({ serverKind: 'gpu' }));
    if (url.endsWith('/generate')) {
      const reqPayload = JSON.parse(init.body);
      return makeJsonResponse(200, makeGenerateSuccessBody(reqPayload, previewPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    const srvB = h.manager.registerServer({
      name: 'GPU Server B',
      url: 'http://127.0.0.1:18001/',
      kindHint: 'gpu',
    });

    await h.manager.selectServer(srvB.id);
    const connRes = await h.manager.connect();
    assertEqual(connRes.ok, true, 'connected to Server B');

    const genRes = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'wood' });
    assertEqual(genRes.status, 'completed', 'test sketch succeeded on Server B');

    assert(seenUrls.length >= 3, 'health, capabilities, and generate were called');
    for (const u of seenUrls) {
      assert(u.startsWith('http://127.0.0.1:18001/'), `must send ONLY to selected Server B, saw ${u}`);
      assert(!u.startsWith('http://127.0.0.1:18000/'), `must NEVER send to unselected Server A, saw ${u}`);
    }

    // Edit active server URL -> advances epoch & disconnects cleanly
    const epochBeforeEdit = h.manager.getConnectionEpoch();
    h.manager.updateServer(srvB.id, { name: 'GPU Server B2', url: 'http://127.0.0.1:18002' });
    assert(h.manager.getConnectionEpoch() > epochBeforeEdit, 'epoch incremented when active URL changed');
    assertEqual(h.manager.connectionState, CONNECTION_STATES.DISCONNECTED, 'disconnected after URL edit');

    // Remove server B -> falls back cleanly to default server
    assertEqual(h.manager.removeServer(srvB.id), true, 'server B removed');
    assertEqual(h.manager.getSelectedServer().url, 'http://127.0.0.1:18000', 'fallback selection');
  } finally {
    h.cleanup();
  }
});

test('3. /health 4状態遷移 (starting / ready / busy / error) と /capabilities 表示', async () => {
  let currentHealthStatus = 'starting';
  const mockFetch = async (url) => {
    if (url.endsWith('/health')) {
      const httpStatus = currentHealthStatus === 'ready' || currentHealthStatus === 'busy' ? 200 : 503;
      const errObj =
        currentHealthStatus === 'error'
          ? { code: 'SERVER_UNAVAILABLE', message: 'CUDA init failed' }
          : null;
      return makeJsonResponse(httpStatus, makeHealthBody(currentHealthStatus, { serverKind: 'gpu', error: errObj }));
    }
    if (url.endsWith('/capabilities')) {
      return makeJsonResponse(
        200,
        makeCapabilitiesBody({ serverKind: 'gpu', previewSupportsNegative: false, mockFaultInjection: false })
      );
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    // 1) starting (HTTP 503 valid health JSON)
    const rStart = await h.manager.connect();
    assertEqual(rStart.ok, true, 'starting health JSON is treated as reachable server');
    assertEqual(h.manager.serverStatus, 'starting', 'serverStatus is starting');
    assertEqual(h.manager.isGeneratable(), false, 'not generatable while starting');
    assert(
      h.generationSlot.querySelector('#editor-info-health').textContent.includes('Starting'),
      'UI shows starting state'
    );

    // 2) ready (HTTP 200) + negative_prompt unsupported warning in preview mode
    currentHealthStatus = 'ready';
    await h.manager.refreshHealth();
    assertEqual(h.manager.serverStatus, 'ready', 'transitioned to ready');
    assertEqual(h.topbarSlot.querySelector('#editor-topbar-status-text').textContent,
      'Connected', 'real GPU detected even on the default mock URL');
    assertEqual(h.manager.isGeneratable(), true, 'generatable when ready');
    assert(
      !h.generationSlot.querySelector('#editor-neg-prompt-note').classList.contains('is-hidden'),
      'preview negative_prompt=false warning shown'
    );

    // 3) busy (HTTP 200)
    currentHealthStatus = 'busy';
    await h.manager.refreshHealth();
    assertEqual(h.manager.serverStatus, 'busy', 'transitioned to busy');
    assertEqual(h.manager.isGeneratable(), true, 'still connected & generatable while busy');

    // 4) error (HTTP 503 valid health JSON)
    currentHealthStatus = 'error';
    await h.manager.refreshHealth();
    assertEqual(h.manager.serverStatus, 'error', 'transitioned to error');
    assertEqual(h.manager.isGeneratable(), false, 'not generatable when server is in error');
    assert(
      h.generationSlot.querySelector('#editor-info-health').textContent.includes('CUDA init failed'),
      'server error message displayed'
    );
  } finally {
    h.cleanup();
  }
});

test('4. 通信切断中のオフライン描画・消去・Undo/Redo と再接続後の画素保持', async () => {
  let networkOnline = true;
  let lastGeneratedPayload = null;
  const previewPng = makeSolidPngBase64(96, 96, 'rgba(200, 180, 90, 1)');

  const mockFetch = async (url, init = {}) => {
    if (!networkOnline) {
      throw new TypeError('Failed to fetch (simulated TCP disconnect)');
    }
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      lastGeneratedPayload = JSON.parse(init.body);
      return makeJsonResponse(200, makeGenerateSuccessBody(lastGeneratedPayload, previewPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    await h.manager.connect();
    assertEqual(h.manager.connectionState, CONNECTION_STATES.CONNECTED, 'initially connected');

    // Simulate network drop mid-session
    networkOnline = false;
    const droppedRes = await h.manager.sendTestSketch({ mode: 'preview' });
    assertEqual(droppedRes.status, 'error', 'send fails on disconnect');
    assertEqual(droppedRes.error.category, ERROR_KINDS.CONNECTION, 'classified as connection_error');
    assertEqual(h.manager.connectionState, CONNECTION_STATES.ERROR, 'connectionState is error');

    // While offline, draw 2 strokes, erase across stroke 1, undo and redo!
    h.engine.setTool(TOOLS.BRUSH);
    h.engine.setBrushColor('#8B5A2B');
    h.engine.setBrushSize(10);
    drawCanvasStroke(h.engine, h.displayCanvas, [[18, 30], [72, 30]], { pointerId: 21 });
    const afterStroke1 = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(getPixel(afterStroke1, 45, 30)[3], 255, 'stroke 1 drawn offline');

    h.engine.setBrushColor('#B0B8C1');
    drawCanvasStroke(h.engine, h.displayCanvas, [[18, 64], [72, 64]], { pointerId: 22 });
    const afterStroke2 = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(getPixel(afterStroke2, 45, 64)[3], 255, 'stroke 2 drawn offline');

    h.engine.setTool(TOOLS.ERASER);
    h.engine.setBrushSize(14);
    drawCanvasStroke(h.engine, h.displayCanvas, [[45, 20], [45, 42]], { pointerId: 23 });
    const afterErase = cloneImageData(h.engine.getActiveLayerImageData());
    assertEqual(getPixel(afterErase, 45, 30)[3], 0, 'erased offline cleanly');
    assertEqual(getPixel(afterErase, 45, 64)[3], 255, 'stroke 2 untouched by erase');

    // Undo erase -> stroke 1 pixel restored; Redo erase -> erased again
    h.engine.undo();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), afterStroke2, 'offline undo restores stroke 1');
    h.engine.redo();
    assertImageDataEqual(h.engine.getActiveLayerImageData(), afterErase, 'offline redo re-applies erase');

    const revisionBeforeReconnect = h.engine.layerStore.getActiveLayer().editRevision;
    const expectedBase64 = h.engine.layerStore.exportLayerPngBase64();

    // Bring network back & reconnect
    networkOnline = true;
    const reconn = await h.manager.reconnect();
    assertEqual(reconn.ok, true, 'reconnected cleanly');

    // Offline lines MUST remain identical pixel-for-pixel after reconnect
    assertImageDataEqual(h.engine.getActiveLayerImageData(), afterErase, 'offline drawing preserved after reconnect');
    assertEqual(h.engine.layerStore.getActiveLayer().editRevision, revisionBeforeReconnect, 'editRevision preserved');

    // Sending a test sketch now transmits the offline-drawn image
    const resAfterReconn = await h.manager.sendTestSketch({ mode: 'preview' });
    assertEqual(resAfterReconn.status, 'completed', 'send succeeds after reconnect');
    assertEqual(lastGeneratedPayload.edit_revision, revisionBeforeReconnect, 'sent latest offline edit_revision');
    assertEqual(lastGeneratedPayload.image_png_base64, expectedBase64, 'sent exact offline-drawn PNG');
  } finally {
    h.cleanup();
  }
});

test('5. 1枚生成テストの非破壊プレビュー表示（drawingCanvas / editRevision / 履歴を不変維持）', async () => {
  const distinctPreviewPng = makeSolidPngBase64(96, 96, 'rgba(230, 60, 140, 1)');
  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      return makeJsonResponse(200, makeGenerateSuccessBody(payload, distinctPreviewPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    h.engine.setBrushColor('#2B6CB0');
    h.engine.setBrushSize(12);
    drawCanvasStroke(h.engine, h.displayCanvas, [[20, 48], [76, 48]]);

    const snapshotBefore = cloneImageData(h.engine.getActiveLayerImageData());
    const revBefore = h.engine.layerStore.getActiveLayer().editRevision;
    const histBefore = h.engine.history.getState();

    await h.manager.connect();
    const res = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'vector illustration' });
    assertEqual(res.status, 'completed', 'test sketch completed');
    assert(h.manager.lastPreview && h.manager.lastPreview.previewCanvas, 'previewCanvas created');
    assert(
      !h.generationSlot.querySelector('#editor-preview-card').classList.contains('is-hidden'),
      'preview card visible'
    );

    // Drawing canvas, editRevision, and Undo/Redo history MUST remain completely unchanged!
    assertImageDataEqual(
      h.engine.getActiveLayerImageData(),
      snapshotBefore,
      'preview must never overwrite user drawingCanvas'
    );
    assertEqual(
      h.engine.layerStore.getActiveLayer().editRevision,
      revBefore,
      'preview must never increment editRevision'
    );
    assertEqual(
      h.engine.history.getState().undoCount,
      histBefore.undoCount,
      'preview must never push undo history'
    );

    // Closing preview hides card and keeps user drawing intact
    h.manager.clearPreview();
    assertEqual(h.manager.lastPreview, null, 'preview cleared');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), snapshotBefore, 'drawing intact after closing preview');
  } finally {
    h.cleanup();
  }
});

test('6. 接続エラー (connection_error) と生成エラー (generation_error) の明確な区別表示と再試行', async () => {
  let mode = 'conn_fail';
  const sentRequestIds = [];
  const successPng = makeSolidPngBase64(96, 96, 'rgba(60, 200, 160, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) {
      if (mode === 'conn_fail') throw new TypeError('Failed to fetch');
      return makeJsonResponse(200, makeHealthBody('ready'));
    }
    if (url.endsWith('/capabilities')) {
      return makeJsonResponse(200, makeCapabilitiesBody());
    }
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      sentRequestIds.push(payload.request_id);
      if (mode === 'gen_oom') {
        return makeJsonResponse(503, {
          api_version: '0.1.0',
          error_code: 'GPU_OUT_OF_MEMORY',
          message: 'Simulated CUDA out-of-memory error',
          retryable: true,
          request_id: payload.request_id,
          details: {},
        });
      }
      if (mode === 'gen_422') {
        return makeJsonResponse(422, {
          api_version: '0.1.0',
          error_code: 'UNSUPPORTED_SETTING',
          message: 'steps out of range',
          retryable: false,
          request_id: payload.request_id,
          details: { field: 'settings.steps' },
        });
      }
      return makeJsonResponse(200, makeGenerateSuccessBody(payload, successPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    h.engine.setBrushColor('#DC2626');
    drawCanvasStroke(h.engine, h.displayCanvas, [[24, 24], [72, 72]]);
    const preserved = cloneImageData(h.engine.getActiveLayerImageData());

    // A) Connection failure
    const connFail = await h.manager.connect();
    assertEqual(connFail.ok, false, 'connect fails');
    assertEqual(h.manager.lastError.category, ERROR_KINDS.CONNECTION, 'connection_error recorded');
    const connBanner = h.generationSlot.querySelector('#editor-error-connection');
    const genBanner = h.generationSlot.querySelector('#editor-error-generation');
    assert(!connBanner.classList.contains('is-hidden'), 'connection error banner visible');
    assert(genBanner.classList.contains('is-hidden'), 'generation error banner hidden');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), preserved, 'canvas preserved on connection failure');

    // B) Connect OK, then generation failure (503 GPU_OUT_OF_MEMORY)
    mode = 'gen_oom';
    await h.manager.reconnect();
    assert(connBanner.classList.contains('is-hidden'), 'connection error cleared after reconnect');

    const oomRes = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'metal' });
    assertEqual(oomRes.status, 'error', 'OOM fails generation');
    assertEqual(h.manager.connectionState, CONNECTION_STATES.CONNECTED, 'stays connected on generation error');
    assertEqual(h.manager.lastError.category, ERROR_KINDS.GENERATION, 'classified as generation_error');
    assertEqual(h.manager.lastError.errorCode, 'GPU_OUT_OF_MEMORY', 'OOM error code preserved');
    assert(connBanner.classList.contains('is-hidden'), 'connection error banner stays hidden on generation error');
    assert(!genBanner.classList.contains('is-hidden'), 'generation error banner visible');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), preserved, 'canvas preserved on OOM');

    // C) Generation failure (422 validation)
    mode = 'gen_422';
    const valRes = await h.manager.retryLastGeneration();
    assertEqual(valRes.status, 'error', '422 fails generation');
    assertEqual(h.manager.lastError.errorCode, 'UNSUPPORTED_SETTING', '422 error code preserved');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), preserved, 'canvas preserved on 422');

    // D) Retry succeeds with a brand-new request_id and preserved drawing!
    mode = 'ok';
    const retryRes = await h.manager.retryLastGeneration();
    assertEqual(retryRes.status, 'completed', 'retry succeeded');
    assertEqual(sentRequestIds.length, 3, 'three generation attempts recorded');
    assert(sentRequestIds[2] !== sentRequestIds[1], 'retry allocated a fresh request_id');
    assert(genBanner.classList.contains('is-hidden'), 'generation error banner cleared on retry success');
    assertImageDataEqual(h.engine.getActiveLayerImageData(), preserved, 'canvas pixels intact after retry');
  } finally {
    h.cleanup();
  }
});

test('7. 自動プレビュー一時停止と手動生成の独立性、および実行中・待機中ジョブの request_id 指定停止', async () => {
  const cancelCalls = [];
  const generateDeferreds = new Map();
  let nextCancelPrevState = 'running';
  const successPng = makeSolidPngBase64(96, 96, 'rgba(90, 170, 240, 1)');

  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody('ready'));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      if (payload.global_prompt === 'instant') {
        return makeJsonResponse(200, makeGenerateSuccessBody(payload, successPng));
      }
      const d = createDeferred();
      generateDeferreds.set(payload.request_id, { d, signal: init.signal, payload });
      return d.promise;
    }
    const cancelMatch = url.match(/\/jobs\/([^/]+)\/cancel$/);
    if (cancelMatch) {
      const reqId = decodeURIComponent(cancelMatch[1]);
      cancelCalls.push({ url, reqId });
      const prevState = nextCancelPrevState;
      const entry = generateDeferreds.get(reqId);
      if (entry) {
        entry.d.resolve(
          makeJsonResponse(409, {
            api_version: '0.1.0',
            error_code: 'JOB_CANCELLED',
            message: `Cancelled while ${prevState}`,
            retryable: false,
            request_id: reqId,
            details: { status: 'cancelled', cancelled_from: prevState },
          })
        );
      }
      return makeJsonResponse(200, {
        api_version: '0.1.0',
        request_id: reqId,
        status: 'cancelled',
        previous_state: prevState,
        cancelled: true,
      });
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    await h.manager.connect();

    // Pause auto-preview
    h.manager.setAutoPreviewPaused(true);
    assertEqual(h.manager.isAutoPreviewPaused(), true, 'autoPreviewPaused is true');

    // Auto-preview trigger MUST be skipped without sending fetch
    const autoSkip = await h.manager.submitGeneration(
      {
        layer_id: 'layer_01',
        edit_revision: 0,
        mode: 'preview',
        image_png_base64: h.engine.layerStore.exportLayerPngBase64(),
      },
      { trigger: 'auto_preview' }
    );
    assertEqual(autoSkip.status, 'skipped', 'auto_preview skipped while paused');
    assertEqual(autoSkip.reason, 'auto_preview_paused', 'skip reason reported');

    // Manual generation MUST still work while auto-preview is paused!
    assertEqual(
      h.generationSlot.querySelector('#editor-btn-test-send').disabled,
      false,
      'manual test send button remains enabled while auto-preview paused'
    );
    const manualRes = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'instant' });
    assertEqual(manualRes.status, 'completed', 'manual generation succeeds while auto-preview paused');

    // Stop an active RUNNING generation -> sends POST /jobs/{exact_request_id}/cancel & aborts local signal
    nextCancelPrevState = 'running';
    const runningPromise = h.manager.sendTestSketch({ mode: 'finish', globalPrompt: 'slow-running' });
    await Promise.resolve();
    const activeRunning = h.manager.getActiveJobs();
    assertEqual(activeRunning.length, 1, 'one running job tracked');
    const runningReqId = activeRunning[0].requestId;

    const stopRunningRes = await h.manager.stopGeneration(runningReqId);
    const runningOutcome = await runningPromise;
    assertEqual(stopRunningRes.count, 1, 'stopped 1 running job');
    assertEqual(stopRunningRes.results[0].previousState, 'running', 'server confirmed running cancel');
    assertEqual(runningOutcome.status, 'cancelled', 'generate promise resolved as cancelled');
    assertEqual(cancelCalls[0].reqId, runningReqId, 'cancel sent for exact running request_id');
    assertEqual(generateDeferreds.get(runningReqId).signal.aborted, true, 'local AbortSignal aborted');
    assertEqual(h.manager.lastError, null, 'cancellation must not raise an error banner');

    // Stop a QUEUED generation -> server confirms previousState === 'queued'
    nextCancelPrevState = 'queued';
    const queuedPromise = h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'slow-queued' });
    await Promise.resolve();
    const queuedReqId = h.manager.getActiveJobs()[0].requestId;
    const stopQueuedRes = await h.manager.stopGeneration();
    const queuedOutcome = await queuedPromise;
    assertEqual(stopQueuedRes.results[0].previousState, 'queued', 'server confirmed queued cancel');
    assertEqual(queuedOutcome.status, 'cancelled', 'queued job resolved as cancelled');
    assertEqual(cancelCalls[1].reqId, queuedReqId, 'cancel sent for exact queued request_id');
  } finally {
    h.cleanup();
  }
});

test('8. サーバー切替・再接続・切断後の接続世代 (connectionEpoch) 隔離による遅延旧応答の破棄', async () => {
  const pngA = makeSolidPngBase64(96, 96, 'rgba(220, 40, 40, 1)');
  const pngB = makeSolidPngBase64(96, 96, 'rgba(40, 200, 80, 1)');
  const pngEpoch2 = makeSolidPngBase64(96, 96, 'rgba(60, 120, 240, 1)');

  const delayedRequests = [];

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
      if (payload.global_prompt.startsWith('delay:')) {
        // Deliberately IGNORE init.signal to prove epoch isolation rejects late responses
        // even if a proxy/transport delivers a completed HTTP 200 after abort!
        const d = createDeferred();
        delayedRequests.push({ url, payload, d });
        return d.promise;
      }
      const img = url.includes('18001') ? pngB : pngEpoch2;
      return makeJsonResponse(200, makeGenerateSuccessBody(payload, img));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    const srvB = h.manager.registerServer({
      name: 'Server B',
      url: 'http://127.0.0.1:18001',
      kindHint: 'gpu',
    });

    // Case A: Switch from Server A -> Server B while Server A has an in-flight response
    await h.manager.connect();
    const epochA = h.manager.getConnectionEpoch();
    const staleFromAPromise = h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'delay:serverA' });
    await Promise.resolve();
    assertEqual(delayedRequests.length, 1, 'Server A request in-flight');

    await h.manager.selectServer(srvB.id, { autoConnect: true });
    assert(h.manager.getConnectionEpoch() > epochA, 'epoch incremented on server switch');
    assertEqual(h.manager.lastPreview, null, 'no preview displayed before Server B generates');

    // Late response from Server A arrives AFTER switching to Server B
    const reqA = delayedRequests[0];
    reqA.d.resolve(makeJsonResponse(200, makeGenerateSuccessBody(reqA.payload, pngA)));
    const staleARes = await staleFromAPromise;
    assert(
      staleARes.status === 'stale' || staleARes.status === 'cancelled',
      `Server A late response rejected (${staleARes.status})`
    );
    assertEqual(h.manager.lastPreview, null, 'Server A result MUST NOT appear after switch to Server B');
    assert(h.manager.discardedStaleResponses >= 1, 'stale discard counter incremented');

    // Now Server B generates -> displayed normally
    const resB = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'fastB' });
    assertEqual(resB.status, 'completed', 'Server B generation succeeded');
    assertEqual(h.manager.lastPreview.imagePngBase64, pngB, 'Server B preview displayed');

    // Case B: Reconnect to same Server B while an old epoch generation is in-flight
    const epochB1 = h.manager.getConnectionEpoch();
    const staleReconnectPromise = h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'delay:oldEpochB' });
    await Promise.resolve();
    const reqOldB = delayedRequests[1];

    await h.manager.reconnect();
    assert(h.manager.getConnectionEpoch() > epochB1, 'epoch incremented on reconnect');
    const freshAfterReconnect = await h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'freshB' });
    assertEqual(freshAfterReconnect.status, 'completed', 'new epoch generation succeeded');
    const freshReqId = h.manager.lastPreview.requestId;

    // Late response from pre-reconnect epoch arrives now -> MUST be discarded!
    reqOldB.d.resolve(makeJsonResponse(200, makeGenerateSuccessBody(reqOldB.payload, pngA)));
    await staleReconnectPromise;
    assertEqual(
      h.manager.lastPreview.requestId,
      freshReqId,
      'pre-reconnect response must never overwrite post-reconnect preview'
    );

    // Case C: Disconnect mid-flight -> late response discarded
    const staleDisconnectPromise = h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'delay:disc' });
    await Promise.resolve();
    const reqDisc = delayedRequests[2];
    h.manager.disconnect();
    reqDisc.d.resolve(makeJsonResponse(200, makeGenerateSuccessBody(reqDisc.payload, pngA)));
    await staleDisconnectPromise;
    assertEqual(h.manager.lastPreview, null, 'response arriving after disconnect never displayed');

    // Case D: newDocument() mid-flight -> discards old-document response while staying connected
    await h.manager.connect();
    const docEpochBefore = h.manager.documentEpoch;
    const staleDocPromise = h.manager.sendTestSketch({ mode: 'preview', globalPrompt: 'delay:docreset' });
    await Promise.resolve();
    const reqDoc = delayedRequests[3];
    h.engine.newDocument(96, 96);
    assert(h.manager.documentEpoch > docEpochBefore, 'documentEpoch incremented on newDocument');
    assertEqual(h.manager.connectionState, CONNECTION_STATES.CONNECTED, 'still connected after newDocument');
    reqDoc.d.resolve(makeJsonResponse(200, makeGenerateSuccessBody(reqDoc.payload, pngA)));
    const docOut = await staleDocPromise;
    assert(
      docOut.status === 'stale' || docOut.status === 'cancelled',
      `pre-newDocument response discarded (${docOut.status})`
    );
    assertEqual(h.manager.lastPreview, null, 'pre-newDocument response never shown on new canvas');
  } finally {
    h.cleanup();
  }
});

test('9. UIパネル操作統合テスト（登録フォーム・エラーバナー切替・停止/再開・プレビュー開閉）', async () => {
  const previewPng = makeSolidPngBase64(96, 96, 'rgba(130, 110, 230, 1)');
  let mockStatus = 'ready';
  const mockFetch = async (url, init = {}) => {
    if (url.endsWith('/health')) return makeJsonResponse(200, makeHealthBody(mockStatus, { serverKind: 'mock' }));
    if (url.endsWith('/capabilities')) return makeJsonResponse(200, makeCapabilitiesBody());
    if (url.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      return makeJsonResponse(200, makeGenerateSuccessBody(payload, previewPng));
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const h = createEditorTestHarness({ fetchImpl: mockFetch });
  try {
    const form = h.generationSlot.querySelector('#editor-server-form');
    const nameIn = h.generationSlot.querySelector('#editor-input-server-name');
    const urlIn = h.generationSlot.querySelector('#editor-input-server-url');
    const urlErr = h.generationSlot.querySelector('#editor-url-error');

    // Submitting a credential-bearing URL shows validation error and does not add server
    nameIn.value = 'Bad URL';
    urlIn.value = 'http://admin:pass@127.0.0.1:19999';
    form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    assert(urlErr.textContent.toLowerCase().includes('credentials'), 'UI rejects credentialed URL with message');
    assertEqual(h.manager.getServers().length, 1, 'bad server not added');

    // Submitting a valid URL adds & selects it
    nameIn.value = 'Test 2';
    urlIn.value = 'http://127.0.0.1:18055/';
    form.dispatchEvent(new Event('submit', { bubbles: true, cancelable: true }));
    assertEqual(urlErr.textContent, '', 'error cleared on valid submit');
    assertEqual(h.manager.getSelectedServer().url, 'http://127.0.0.1:18055', 'new server selected');

    // Click topbar pause toggle & panel connect button
    const topbarPause = h.topbarSlot.querySelector('#editor-btn-topbar-pause');
    topbarPause.click();
    assertEqual(h.manager.isAutoPreviewPaused(), true, 'topbar pause button toggles pause');
    assert(topbarPause.textContent.includes('Resume Generate'), 'topbar pause label updated');
    assertEqual(topbarPause.getAttribute('aria-label'), 'Resume Generate', 'topbar pause aria-label updated');
    assert(topbarPause.classList.contains('is-paused'), 'topbar pause button shows paused state');

    const btnConnect = h.generationSlot.querySelector('#editor-btn-connect');
    btnConnect.click();
    await waitFor(() => h.manager.connectionState === CONNECTION_STATES.CONNECTED, {
      label: 'UI connect button completion',
    });
    assert(
      h.topbarSlot.querySelector('#editor-topbar-status').classList.contains('is-ready'),
      'topbar status pill reflects ready state'
    );

    const badge = h.topbarSlot.querySelector('#editor-topbar-status-text');
    assert(badge.textContent.includes('No AI'), 'custom URL serving mock warns that AI is off');

    mockStatus = 'busy';
    await h.manager.refreshHealth();
    assert(badge.textContent.includes('No AI'), 'test warning remains visible while busy');
    mockStatus = 'ready';
    await h.manager.refreshHealth();

    // Click manual test send even while auto-preview is paused
    h.generationSlot.querySelector('#editor-btn-test-send').click();
    await waitFor(() => h.manager.lastPreview !== null, {
      label: 'UI test send preview decode',
    });
    assert(
      !h.generationSlot.querySelector('#editor-preview-card').classList.contains('is-hidden'),
      'preview card displayed'
    );

    const meta = h.generationSlot.querySelector('#editor-preview-meta').textContent;
    assert(meta.includes('No AI') && !meta.includes('gpu '), 'mock processing is not GPU time');

    // Click close preview button
    h.generationSlot.querySelector('#editor-btn-clear-preview').click();
    assertEqual(h.manager.lastPreview, null, 'clear preview button cleared preview');
  } finally {
    h.cleanup();
  }
});

// --- Optional Live Mock Server Integration Suite (http://127.0.0.1:18000) ---
function getLiveMockUrl() {
  try {
    const params = new URLSearchParams(window.location.search);
    const param = params.get('liveMock');
    if (param && param !== '1' && param !== 'true') {
      return normalizeServerUrl(param);
    }
  } catch {
    // Fall back to default local mock URL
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

async function probeLiveMockServer(liveUrl) {
  try {
    const health = await checkHealth(liveUrl, { timeoutMs: 1200 });
    const caps = await getCapabilities(liveUrl, { timeoutMs: 1200 });
    return {
      reachable: true,
      health: health.data,
      capabilities: caps.data,
      hasFaultInjection: Boolean(caps.data && caps.data.features && caps.data.features.mock_fault_injection),
    };
  } catch {
    return { reachable: false };
  }
}

function buildLiveTests(liveUrl, probe) {
  const list = [
    {
      name: `Live-1. 実サーバー (${liveUrl}) への接続 (/health + /capabilities)`,
      async fn() {
        const h = createEditorTestHarness();
        try {
          const existing = h.manager.getServers().find((s) => s.url === liveUrl);
          const srv =
            existing || h.manager.registerServer({ name: 'Live Server', url: liveUrl, kindHint: 'mock' });
          await h.manager.selectServer(srv.id);
          const res = await h.manager.connect();
          assertEqual(res.ok, true, 'connected to live server');
          assert(
            res.serverStatus === 'ready' || res.serverStatus === 'busy',
            `expected ready/busy, got ${res.serverStatus}`
          );
          assert(Boolean(h.manager.capabilities.modes.preview), 'capabilities.modes.preview present');
        } finally {
          h.cleanup();
        }
      },
    },
    {
      name: `Live-2. 実サーバー (${liveUrl}) との 1枚生成テスト往復と非破壊プレビュー`,
      async fn() {
        const h = createEditorTestHarness({ width: 128, height: 128 });
        try {
          const existing = h.manager.getServers().find((s) => s.url === liveUrl);
          const srv =
            existing || h.manager.registerServer({ name: 'Live Server', url: liveUrl, kindHint: 'mock' });
          await h.manager.selectServer(srv.id, { autoConnect: true });

          h.engine.setBrushColor('#8B5A2B');
          h.engine.setBrushSize(16);
          drawCanvasStroke(h.engine, h.displayCanvas, [[24, 64], [104, 64]]);
          const before = cloneImageData(h.engine.getActiveLayerImageData());
          const revBefore = h.engine.layerStore.getActiveLayer().editRevision;

          const res = await h.manager.sendTestSketch({
            mode: 'preview',
            globalPrompt: 'pop dark game asset illustration',
          });
          assertEqual(res.status, 'completed', 'live 1-shot test sketch succeeded');
          assertEqual(res.data.width, 128, 'returned width matches canvas');
          assertEqual(res.data.height, 128, 'returned height matches canvas');
          assert(h.manager.lastPreview && h.manager.lastPreview.previewCanvas, 'decoded previewCanvas ready');
          assertImageDataEqual(h.engine.getActiveLayerImageData(), before, 'live preview never mutates drawingCanvas');
          assertEqual(h.engine.layerStore.getActiveLayer().editRevision, revBefore, 'editRevision unchanged');
        } finally {
          h.cleanup();
        }
      },
    },
  ];

  if (probe.hasFaultInjection) {
    list.push(
      {
        name: `Live-3. 実 mock_server 実行中ジョブ停止 (POST /jobs/{request_id}/cancel)`,
        async fn() {
          const h = createEditorTestHarness({ width: 96, height: 96 });
          try {
            const existing = h.manager.getServers().find((s) => s.url === liveUrl);
            const srv =
              existing || h.manager.registerServer({ name: 'Live Mock', url: liveUrl, kindHint: 'mock' });
            await h.manager.selectServer(srv.id, { autoConnect: true });

            const genPromise = h.manager.sendTestSketch({
              mode: 'preview',
              mock: { delay_ms: 3000 },
            });
            await new Promise((r) => setTimeout(r, 120));
            const active = h.manager.getActiveJobs();
            assertEqual(active.length, 1, 'live job active');
            const stopRes = await h.manager.stopGeneration(active[0].requestId);
            const genOut = await genPromise;
            assertEqual(stopRes.count, 1, 'stopped live job');
            assertEqual(stopRes.results[0].cancelled, true, 'server confirmed cancellation');
            assertEqual(genOut.status, 'cancelled', 'live generate cancelled');
          } finally {
            h.cleanup();
          }
        },
      },
      {
        name: `Live-4. 実 mock_server の切断 (drop_connection) と OOM 判別＋再試行`,
        async fn() {
          const h = createEditorTestHarness({ width: 96, height: 96 });
          try {
            const existing = h.manager.getServers().find((s) => s.url === liveUrl);
            const srv =
              existing || h.manager.registerServer({ name: 'Live Mock', url: liveUrl, kindHint: 'mock' });
            await h.manager.selectServer(srv.id, { autoConnect: true });

            drawCanvasStroke(h.engine, h.displayCanvas, [[20, 48], [76, 48]]);
            const preserved = cloneImageData(h.engine.getActiveLayerImageData());

            const dropRes = await h.manager.sendTestSketch({
              mode: 'preview',
              mock: { fault: 'drop_connection' },
            });
            assertEqual(dropRes.status, 'error', 'drop_connection fails');
            assertEqual(dropRes.error.category, ERROR_KINDS.CONNECTION, 'drop_connection -> connection_error');

            await h.manager.reconnect();
            const oomRes = await h.manager.sendTestSketch({
              mode: 'preview',
              mock: { fault: 'oom' },
            });
            assertEqual(oomRes.status, 'error', 'oom fails');
            assertEqual(oomRes.error.category, ERROR_KINDS.GENERATION, 'oom -> generation_error');
            assertEqual(oomRes.error.errorCode, 'GPU_OUT_OF_MEMORY', 'oom error code matches');

            const retryRes = await h.manager.retryLastGeneration();
            assertEqual(retryRes.status, 'completed', 'retry clears mock fault and succeeds');
            assertImageDataEqual(h.engine.getActiveLayerImageData(), preserved, 'drawing preserved across live faults');
          } finally {
            h.cleanup();
          }
        },
      },
      {
        name: `Live-5. 実 mock_server 遅延応答に対する再接続エポック隔離`,
        async fn() {
          const h = createEditorTestHarness({ width: 96, height: 96 });
          try {
            const existing = h.manager.getServers().find((s) => s.url === liveUrl);
            const srv =
              existing || h.manager.registerServer({ name: 'Live Mock', url: liveUrl, kindHint: 'mock' });
            await h.manager.selectServer(srv.id, { autoConnect: true });

            const slowOld = h.manager.sendTestSketch({
              mode: 'preview',
              mock: { delay_ms: 450 },
            });
            await new Promise((r) => setTimeout(r, 60));
            await h.manager.reconnect();
            const out = await slowOld;
            assert(
              out.status === 'stale' || out.status === 'cancelled',
              `old live request rejected after reconnect (${out.status})`
            );
            assertEqual(h.manager.lastPreview, null, 'old live response never shown after reconnect');
          } finally {
            h.cleanup();
          }
        },
      }
    );
  }

  return list;
}

function ensureEditorSection() {
  const container = document.querySelector('.container') || document.body;
  let section = document.getElementById('editor-test-section');
  if (section) return section;

  section = document.createElement('section');
  section.id = 'editor-test-section';
  section.style.marginTop = '28px';

  const h2 = document.createElement('h2');
  h2.textContent = 'AssetInk サーバー接続・生成画面 テストスイート（Issue #10）';
  h2.style.fontSize = '18px';
  h2.style.margin = '0 0 8px';

  const summaryEl = document.createElement('div');
  summaryEl.id = 'editor-test-summary';
  summaryEl.className = 'summary';
  summaryEl.textContent = 'テストを実行中...';

  const resultsEl = document.createElement('ul');
  resultsEl.id = 'editor-test-results';
  resultsEl.className = 'results';

  const liveHeaderRow = document.createElement('div');
  liveHeaderRow.style.display = 'flex';
  liveHeaderRow.style.alignItems = 'center';
  liveHeaderRow.style.justifyContent = 'space-between';
  liveHeaderRow.style.marginTop = '16px';
  liveHeaderRow.style.marginBottom = '8px';

  const liveTitle = document.createElement('div');
  liveTitle.textContent = '任意ライブ連携テスト（起動中の mock_server / GPU サーバー向け）';
  liveTitle.style.fontWeight = '600';

  const btnRunLive = document.createElement('button');
  btnRunLive.id = 'editor-btn-run-live-tests';
  btnRunLive.type = 'button';
  btnRunLive.textContent = 'ライブテストを再実行';
  btnRunLive.style.padding = '4px 10px';
  btnRunLive.style.cursor = 'pointer';

  liveHeaderRow.appendChild(liveTitle);
  liveHeaderRow.appendChild(btnRunLive);

  const liveSummaryEl = document.createElement('div');
  liveSummaryEl.id = 'editor-live-summary';
  liveSummaryEl.className = 'summary';
  liveSummaryEl.textContent = 'ライブサーバーを確認中...';

  const liveResultsEl = document.createElement('ul');
  liveResultsEl.id = 'editor-live-results';
  liveResultsEl.className = 'results';

  section.appendChild(h2);
  section.appendChild(summaryEl);
  section.appendChild(resultsEl);
  section.appendChild(liveHeaderRow);
  section.appendChild(liveSummaryEl);
  section.appendChild(liveResultsEl);
  container.appendChild(section);

  btnRunLive.addEventListener('click', () => {
    runLiveSuite();
  });

  return section;
}

async function executeTestList(list, resultsEl) {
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

async function runLiveSuite() {
  ensureEditorSection();
  const liveSummaryEl = document.getElementById('editor-live-summary');
  const liveResultsEl = document.getElementById('editor-live-results');
  const liveUrl = getLiveMockUrl();
  const requireLive = isLiveMockRequired();

  liveSummaryEl.className = 'summary';
  liveSummaryEl.textContent = `ライブサーバー (${liveUrl}) を確認中...`;
  liveResultsEl.innerHTML = '';

  const probe = await probeLiveMockServer(liveUrl);
  if (!probe.reachable) {
    if (requireLive) {
      liveSummaryEl.classList.add('is-fail');
      liveSummaryEl.textContent = `FAIL — ライブサーバー (${liveUrl}) に接続できません（requireLiveMock=1 指定）`;
      window.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__ = { passed: 0, failed: 1, skipped: 0, total: 1, liveUrl };
    } else {
      liveSummaryEl.textContent = `SKIP — ${liveUrl} が未起動のため省略しました（起動コマンド: python3 -m server.mock_server --host 127.0.0.1 --port 18000）`;
      window.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__ = { passed: 0, failed: 0, skipped: 1, total: 0, liveUrl };
    }
    return window.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__;
  }

  const liveTests = buildLiveTests(liveUrl, probe);
  const report = await executeTestList(liveTests, liveResultsEl);
  liveSummaryEl.textContent = `ライブ結果 (${liveUrl}): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  liveSummaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__ = { ...report, skipped: 0, liveUrl };
  return window.__ASSETINK_EDITOR_LIVE_TEST_RESULTS__;
}

async function runEditorTests() {
  ensureEditorSection();
  const summaryEl = document.getElementById('editor-test-summary');
  const resultsEl = document.getElementById('editor-test-results');

  const report = await executeTestList(unitTests, resultsEl);
  summaryEl.textContent = `結果 (Issue #10 モック検証): ${report.passed} / ${report.total} 成功（失敗: ${report.failed}）`;
  summaryEl.classList.add(report.failed === 0 ? 'is-pass' : 'is-fail');
  window.__ASSETINK_EDITOR_TEST_RESULTS__ = report;

  await runLiveSuite();
}

enqueueTestSuite(runEditorTests);
