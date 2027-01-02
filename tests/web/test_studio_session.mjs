import assert from 'node:assert/strict';
import test from 'node:test';

import { ConnectionManager } from '../../web/src/editor/connectionManager.js';
import { createStudioSessionBridge, ProjectSessionCoordinator } from '../../web/src/editor/index.js';
import { confirmation, duration, mountStudio } from '../../web/src/editor/studioSession.js';

const off = {
  project: 'test-project', state: 'off', seconds: 0, hourlyUsd: 4.05, maxMinutes: 120,
  estimatedUsd: 0, diskMonthlyUsd: 13, session: null, nonce: 'local', cached: false,
};
const ready = {
  ...off, state: 'ready', session: 'new', remaining: 1800, url: 'http://127.0.0.1:18008',
};
const flush = () => new Promise(resolve => setImmediate(resolve));

function editor(t, { initial = off, confirm = true, gpu = true } = {}) {
  const elements = new Map(), events = new Map(), requests = [], ticks = [];
  const find = selector => {
    if (!elements.has(selector)) elements.set(selector, {});
    return elements.get(selector);
  };
  const box = { dataset: {}, querySelector: find, contains: x => x === box, remove() {} };
  const panel = {
    prepend() {},
    ownerDocument: {
      createElement: () => box,
      addEventListener: (type, handler) => events.set(type, handler),
    },
  };
  const storage = new Map();
  globalThis.window = {
    location: { hostname: '127.0.0.1' }, confirm: () => confirm,
    fetch: async (url, options) => {
      requests.push({ url, options });
      if (!initial) return { status: 404 };
      const value = url.endsWith('/status') ? initial : url.endsWith('/stop') ? off : ready;
      return { ok: true, json: async () => value };
    },
  };
  const manager = new ConnectionManager({
    apiClient: {
      checkHealth: async () => ({
        status: 'ready',
        data: { server_kind: 'gpu', gpu: { available: gpu, device_name: 'NVIDIA A100' } },
      }),
      getCapabilities: async () => ({ data: {} }),
    },
    storage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value) },
  });
  const dispose = mountStudio({
    panel, manager, autoPreview: { tick: options => ticks.push(options) },
    layerStore: { activeLayerId: 'layer_02' },
  });
  t.after(() => {
    dispose();
    manager.destroy();
    delete globalThis.window;
  });
  return {
    start: find('#studio-start'), stop: find('#studio-stop'), state: find('[data-state]'),
    box, events, requests, ticks, manager, storage,
  };
}

test('Studio estimates account for setup and continuing disk charges', () => {
  assert.equal(duration(3601), '01:00:01');
  const text = confirmation(off);
  for (const part of ['test-project', '$8.10', '$13/month', '30 minutes', 'Enabled layers']) {
    assert.ok(text.includes(part));
  }
});

for (const [scenario, overrides, note] of [
  ['first setup', { cached: false }, 'First setup takes about 10 minutes.'],
  ['saved model disk', {}, ''],
  ['idle stop', { reason: 'idle' }, 'Stopped after 30 minutes idle.'],
  ['time limit', { reason: 'limit' }, 'Session time limit reached.'],
  ['startup error', { state: 'error', message: 'Quota unavailable.' }, 'Quota unavailable.'],
]) {
  test(`Studio keeps prices separate from the status note for ${scenario}`, async t => {
    const e = editor(t, { initial: { ...off, cached: true, ...overrides } });
    await flush();
    assert.equal(e.box.querySelector('[data-note]').textContent, note);
    assert.equal(e.box.querySelector('[data-prices]').textContent, 'GPU ≈ $4.05/h · Disk ≈ $13/mo');
  });
}

test('Studio is hidden when cloud control is off', async t => {
  const e = editor(t, { initial: null });
  await flush();
  assert.equal(e.box.hidden, true);
  assert.equal(e.requests.length, 1);
});

test('Project library receives the Studio stop reason independently of the status wording', async t => {
  const library = new ProjectSessionCoordinator({ libraryStore: {} });
  t.after(() => library.destroy());
  const e = editor(t, { initial: { ...off, cached: true, seconds: 2249, reason: 'idle' } });
  await flush();
  e.box.querySelector('[data-note]').textContent = 'Changed display text';
  const bridge = createStudioSessionBridge({ panelEl: { querySelector: () => e.box } });
  t.after(() => bridge.destroy());
  bridge.subscribe(snapshot => library.syncStudioSnapshot(snapshot));
  assert.equal(library.getMenuViewState().gpu.stopReason, 'idle');
  assert.equal(library.getEditorViewState().gpu.stopReason, 'idle');
  assert.equal(bridge.getState().seconds, 2249);
  for (const reason of ['limit', 'manual', '']) {
    e.box.dataset.stopReason = reason;
    library.syncStudioSnapshot(bridge.getState());
    assert.equal(library.getMenuViewState().gpu.stopReason, reason || null);
  }
  assert.deepEqual(e.requests.map(r => r.url), ['/studio/status']);
});

test('Cancelling the price dialog makes no paid request', async t => {
  const e = editor(t, { confirm: false });
  await flush();
  e.start.onclick();
  await flush();
  assert.deepEqual(e.requests.map(r => r.url), ['/studio/status']);
});

test('Start connects once, refreshes only the active layer and preserves manual profiles', async t => {
  const e = editor(t);
  await flush();
  const before = e.manager.getSelectedServer();
  e.start.onclick();
  e.start.onclick();
  await flush();
  assert.equal(e.state.textContent, 'Connected');
  assert.equal(e.manager.getSelectedServer().url, ready.url);
  const saved = JSON.parse([...e.storage.values()][0]);
  assert.equal(saved.selectedServerId, before.id);
  assert.deepEqual(saved.servers, [before]);
  assert.deepEqual(e.ticks, [{ reason: 'studio_connect', onlyLayer: 'layer_02', forceLayers: true }]);
  assert.equal(e.requests[1].options.headers['X-AssetInk-Token'], off.nonce);
  e.events.get('pointermove')({ type: 'pointermove', buttons: 0, isTrusted: true });
  e.events.get('pointerdown')({ isTrusted: false });
  e.events.get('pointerdown')({ target: e.box, isTrusted: true });
  assert.equal(e.requests.length, 2);
  e.events.get('pointerdown')({ isTrusted: true });
  await flush();
  e.events.get('pointerdown')({ isTrusted: true });
  e.stop.onclick();
  await flush();
  assert.deepEqual(e.requests.map(r => r.url), [
    '/studio/status', '/studio/start', '/studio/activity', '/studio/stop',
  ]);
  assert.equal(e.requests[3].options.headers['X-AssetInk-Session'], 'new');
  assert.equal(e.manager.isConnected(), false);
  assert.deepEqual(e.manager.getServers(), [before]);
});

test('An unrelated tab must opt in before its drawing is sent to an active session', async t => {
  const e = editor(t, { initial: ready });
  await flush();
  assert.equal(e.start.textContent, 'Connect canvas');
  assert.equal(e.ticks.length, 0);
  e.start.onclick();
  await flush();
  assert.equal(e.ticks.length, 1);
  assert.equal(e.requests.length, 1);
});

test('A CPU stub cannot receive automatic Studio previews', async t => {
  const e = editor(t, { gpu: false });
  await flush();
  e.start.onclick();
  await flush();
  assert.equal(e.ticks.length, 0);
  assert.equal(e.manager.isConnected(), false);
  assert.equal(e.stop.hidden, false);
});
