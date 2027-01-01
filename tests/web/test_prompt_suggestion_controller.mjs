/**
 * Unit tests for `web/src/editor/promptSuggestionController.js` (Issue #158).
 *
 * Covers:
 * - Natural delimiter appending (`appendSuggestionText`) for JP (`、`) & EN (`, `),
 *   existing trailing punctuation, and strict duplicate prevention.
 * - Language detection matching Issue #158 rules.
 * - Debounced POST `/suggest-prompts` collapsing rapid edits.
 * - IME composition awareness (`compositionstart` / `compositionend` -> 0 queries mid-composition).
 * - Strict stale-response discarding across request seq, text edits, material switches,
 *   project switches, and disconnects.
 * - Auto-preview hold/release hooks: never re-enables user-disabled auto-preview,
 *   auto-releases on draw resume, idle timeout, request error, timeout, unsupported, and disconnect.
 * - Graceful offline / unsupported / timeout fallback with ZERO GPU auto-start requests.
 * - 100% English runtime status & fallback messages.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  PROMPT_SUGGESTION_MESSAGES,
  PROMPT_SUGGESTION_STATUS,
  PromptSuggestionController,
  appendSuggestionText,
  detectPromptLanguage,
  hasSuggestionPhrase,
  sanitizeSuggestionList,
} from '../../web/src/editor/promptSuggestionController.js';

function createFakeClockAndTimers(startMs = 1000) {
  let now = startMs;
  let nextId = 1;
  const timers = new Map();

  function setTimeoutFn(fn, ms) {
    const id = nextId++;
    timers.set(id, { id, fn, runAt: now + Math.max(0, Number(ms) || 0) });
    return id;
  }

  function clearTimeoutFn(id) {
    timers.delete(id);
  }

  function advanceBy(deltaMs) {
    const target = now + deltaMs;
    while (true) {
      let earliest = null;
      for (const entry of timers.values()) {
        if (entry.runAt <= target && (!earliest || entry.runAt < earliest.runAt)) {
          earliest = entry;
        }
      }
      if (!earliest) break;
      now = earliest.runAt;
      timers.delete(earliest.id);
      earliest.fn();
    }
    now = target;
  }

  return {
    nowMs: () => now,
    setTimeoutFn,
    clearTimeoutFn,
    advanceBy,
    pendingCount: () => timers.size,
  };
}

function makeJsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return body;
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

async function flushMicrotasks() {
  for (let i = 0; i < 6; i += 1) {
    await Promise.resolve();
  }
}

// =============================================================================
// 1. Pure Helpers: appendSuggestionText, detectPromptLanguage, sanitizeSuggestionList
// =============================================================================

test('appendSuggestionText handles JP ideographic comma, EN comma, trailing punctuation, and duplicate prevention', () => {
  // Empty base
  assert.equal(appendSuggestionText('', '厚手のガラス'), '厚手のガラス');
  assert.equal(appendSuggestionText('   ', 'thick blown glass'), 'thick blown glass');

  // Natural JP delimiter (U+3001)
  assert.equal(
    appendSuggestionText('厚手のガラス', '底に小さな気泡'),
    '厚手のガラス、底に小さな気泡'
  );
  // Existing trailing JP comma / period does not double-delimit
  assert.equal(
    appendSuggestionText('厚手のガラス、', '底に小さな気泡'),
    '厚手のガラス、底に小さな気泡'
  );
  assert.equal(
    appendSuggestionText('厚手のガラス。', '底に小さな気泡'),
    '厚手のガラス。底に小さな気泡'
  );

  // Natural EN delimiter (', ')
  assert.equal(
    appendSuggestionText('thick blown glass', 'tiny trapped air bubbles'),
    'thick blown glass, tiny trapped air bubbles'
  );
  assert.equal(
    appendSuggestionText('thick blown glass,', 'tiny trapped air bubbles'),
    'thick blown glass, tiny trapped air bubbles'
  );

  // Duplicate prevention (case-insensitive / whitespace-insensitive / clause-aware)
  assert.equal(
    appendSuggestionText('厚手のガラス、底に小さな気泡', '厚手のガラス'),
    '厚手のガラス、底に小さな気泡'
  );
  assert.equal(
    appendSuggestionText('厚手のガラス、底に小さな気泡', '底に小さな気泡'),
    '厚手のガラス、底に小さな気泡'
  );
  assert.equal(
    appendSuggestionText('thick blown glass, tiny air bubbles', 'Thick Blown Glass'),
    'thick blown glass, tiny air bubbles'
  );
  assert.equal(hasSuggestionPhrase('厚手のガラス、コルクの栓', 'コルクの栓'), true);
  assert.equal(hasSuggestionPhrase('厚手のガラス、コルクの栓', '手書きのラベル'), false);
});

test('detectPromptLanguage follows Issue #158 priority rules', () => {
  assert.equal(detectPromptLanguage('すりガラス', 'bottle', 'en', 'material'), 'ja');
  assert.equal(detectPromptLanguage('frosted glass', '薬瓶', 'ja', 'material'), 'en');
  assert.equal(detectPromptLanguage('', '薬瓶', 'en', 'material'), 'ja');
  assert.equal(detectPromptLanguage('', 'potion bottle', 'ja', 'material'), 'en');
  assert.equal(detectPromptLanguage('', '', 'en-US', 'global'), 'en');
  assert.equal(detectPromptLanguage('', '', 'ja-JP', 'global'), 'ja');
});

test('sanitizeSuggestionList requires exactly 3 distinct non-empty strings', () => {
  assert.deepEqual(
    sanitizeSuggestionList([' thick glass ', 'cork stopper', 'parchment label']),
    ['thick glass', 'cork stopper', 'parchment label']
  );
  assert.equal(sanitizeSuggestionList(['a', 'a', 'b']), null);
  assert.equal(sanitizeSuggestionList(['a', 'b']), null);
  assert.equal(sanitizeSuggestionList('not-an-array'), null);
});

test('Runtime status messages are strictly 100% English (zero Japanese characters)', () => {
  const jpRe = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;
  for (const [key, msg] of Object.entries(PROMPT_SUGGESTION_MESSAGES)) {
    assert.equal(jpRe.test(msg), false, `PROMPT_SUGGESTION_MESSAGES.${key} must be English-only`);
  }
});

// =============================================================================
// 2. Debounce, IME Composition, & Tap-to-Append Flow
// =============================================================================

test('Debounced input collapses rapid edits and IME composition prevents mid-composition queries', async () => {
  const clock = createFakeClockAndTimers();
  const requests = [];

  const controller = new PromptSuggestionController({
    debounceMs: 300,
    holdIdleTimeoutMs: 4000,
    nowMs: clock.nowMs,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    getConnectionState: () => ({
      connected: true,
      serverUrl: 'http://127.0.0.1:18000',
      capabilities: { prompt_suggestions: { supported: true } },
      connectionEpoch: 1,
    }),
    fetchImpl: async (url, init) => {
      requests.push({ url, body: JSON.parse(init.body) });
      return makeJsonResponse({
        suggestions: ['底に小さな気泡', '瓶口の丸い縁', '光が屈折する厚い底'],
        language: 'ja',
        backend: 'heuristic',
      });
    },
  });

  // IME composition start + intermediate updates MUST NOT fire any fetch!
  controller.handleCompositionStart({
    fieldKind: 'material',
    materialId: 'mat-1',
    materialName: '薬瓶',
    currentText: '',
  });
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'mat-1',
    materialName: '薬瓶',
    currentText: 'あつでのが',
  });
  clock.advanceBy(1000);
  await flushMicrotasks();
  assert.equal(requests.length, 0);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.COMPOSING);
  assert.equal(controller.getState().stats.skippedComposing, 1);

  // Composition end schedules debounced request; rapid edit collapses into latest text
  controller.handleCompositionEnd({
    fieldKind: 'material',
    materialId: 'mat-1',
    materialName: '薬瓶',
    currentText: '厚手',
  });
  clock.advanceBy(150);
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'mat-1',
    materialName: '薬瓶',
    currentText: '厚手のガラス',
  });
  clock.advanceBy(299);
  await flushMicrotasks();
  assert.equal(requests.length, 0);

  clock.advanceBy(1);
  await flushMicrotasks();
  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, 'http://127.0.0.1:18000/suggest-prompts');
  assert.equal(requests[0].body.current_text, '厚手のガラス');
  assert.equal(requests[0].body.material_name, '薬瓶');
  assert.equal(requests[0].body.detected_language, 'ja');
  assert.deepEqual(controller.getState().suggestions, [
    '底に小さな気泡',
    '瓶口の丸い縁',
    '光が屈折する厚い底',
  ]);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.READY);

  // Tapping chip 0 appends once and requests follow-up with previous_suggestions
  const tap = controller.selectSuggestion(0, { currentText: '厚手のガラス' });
  assert.equal(tap.applied, true);
  assert.equal(tap.phrase, '底に小さな気泡');
  assert.equal(tap.nextText, '厚手のガラス、底に小さな気泡');
  await flushMicrotasks();
  assert.equal(requests.length, 2);
  assert.equal(requests[1].body.current_text, '厚手のガラス、底に小さな気泡');
  assert.deepEqual(requests[1].body.previous_suggestions, [
    '底に小さな気泡',
    '瓶口の丸い縁',
    '光が屈折する厚い底',
  ]);

  // Double-tapping the already-appended phrase is strictly idempotent (no duplicate, no extra request)
  const tapDup = controller.selectSuggestion('底に小さな気泡', {
    currentText: '厚手のガラス、底に小さな気泡',
  });
  assert.equal(tapDup.applied, false);
  assert.equal(tapDup.nextText, '厚手のガラス、底に小さな気泡');
  assert.equal(requests.length, 2);

  controller.destroy();
});

// =============================================================================
// 3. Stale-Response Discarding (Seq, Edit, Material Switch, Project Switch)
// =============================================================================

test('Stale responses from slower earlier requests, material switches, and project switches are strictly discarded', async () => {
  const clock = createFakeClockAndTimers();
  const deferreds = [];
  let activeProject = { projectId: 'proj-A', projectSwitchEpoch: 1 };

  const controller = new PromptSuggestionController({
    debounceMs: 0,
    nowMs: clock.nowMs,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    getProjectContext: () => activeProject,
    getConnectionState: () => ({
      connected: true,
      serverUrl: 'http://127.0.0.1:18000',
      capabilities: { prompt_suggestions: { supported: true } },
      connectionEpoch: 1,
    }),
    fetchImpl: () => {
      const d = createDeferred();
      deferreds.push(d);
      return d.promise;
    },
  });

  // Request 1 for mat-A (slow)
  controller.handleMaterialNameCommitted({
    materialId: 'mat-A',
    materialName: '薬瓶',
    currentText: '',
  });
  assert.equal(deferreds.length, 1);

  // Switch to mat-B and fire Request 2
  controller.handleMaterialSwitch('mat-B', { materialName: '木箱', currentText: '' });
  controller.handleMaterialNameCommitted({
    materialId: 'mat-B',
    materialName: '木箱',
    currentText: '',
  });
  assert.equal(deferreds.length, 2);

  // Request 2 resolves first with wood suggestions
  deferreds[1].resolve(
    makeJsonResponse({
      suggestions: ['流れる自然な木目', '面取りの輪郭', '艶のあるニス'],
      language: 'ja',
      backend: 'heuristic',
    })
  );
  await flushMicrotasks();
  assert.deepEqual(controller.getState().suggestions, [
    '流れる自然な木目',
    '面取りの輪郭',
    '艶のあるニス',
  ]);

  // Slow Request 1 arrives late -> MUST be discarded!
  deferreds[0].resolve(
    makeJsonResponse({
      suggestions: ['厚手のガラス', 'コルクの栓', '手書きのラベル'],
      language: 'ja',
      backend: 'heuristic',
    })
  );
  await flushMicrotasks();
  assert.deepEqual(controller.getState().suggestions, [
    '流れる自然な木目',
    '面取りの輪郭',
    '艶のあるニス',
  ]);
  assert.equal(controller.getState().stats.discardedStale, 1);

  // Request 3 started in proj-A, then project switches to proj-B before response arrives
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'mat-B',
    materialName: '木箱',
    currentText: '流れる自然な木目',
  });
  assert.equal(deferreds.length, 3);

  activeProject = { projectId: 'proj-B', projectSwitchEpoch: 2 };
  controller.handleProjectSwitch('proj-B', 2);

  deferreds[2].resolve(
    makeJsonResponse({
      suggestions: ['角の擦れ', '彫りの飾り溝', '木釘の継ぎ目'],
      language: 'ja',
      backend: 'heuristic',
    })
  );
  await flushMicrotasks();
  assert.deepEqual(controller.getState().suggestions, []);
  assert.equal(controller.getState().stats.discardedStale, 2);

  controller.destroy();
});

// =============================================================================
// 4. Auto-Preview Hold & Release Safety (User-Disabled + Timeout + Error + Disconnect)
// =============================================================================

test('Auto-preview hold never re-enables user-disabled auto-preview and auto-releases on draw resume, idle timeout, and errors', async () => {
  const clock = createFakeClockAndTimers();
  let autoPreviewEnabled = true;
  const holdEvents = [];
  const releaseEvents = [];
  let fetchMode = 'ok';

  const controller = new PromptSuggestionController({
    debounceMs: 100,
    requestTimeoutMs: 500,
    holdIdleTimeoutMs: 1200,
    nowMs: clock.nowMs,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    getAutoPreviewEnabled: () => autoPreviewEnabled,
    onHoldAutoPreview: (ev) => holdEvents.push(ev),
    onReleaseAutoPreview: (ev) => releaseEvents.push(ev),
    getConnectionState: () => ({
      connected: true,
      serverUrl: 'http://127.0.0.1:18000',
      capabilities: { prompt_suggestions: { supported: true } },
      connectionEpoch: 1,
    }),
    fetchImpl: (_url, init) => {
      if (fetchMode === 'hang') {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            const err = new Error('Aborted');
            err.name = 'AbortError';
            reject(err);
          });
        });
      }
      if (fetchMode === 'error500') {
        return Promise.resolve(makeJsonResponse({ error: 'boom' }, 500));
      }
      return Promise.resolve(
        makeJsonResponse({
          suggestions: ['thick glass', 'cork stopper', 'parchment label'],
          language: 'en',
          backend: 'heuristic',
        })
      );
    },
  });

  // Case A: Typing engages hold, draw resume releases with shouldResumeAutoPreview: true
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'thick',
  });
  assert.equal(controller.getState().holdActive, true);
  assert.equal(holdEvents.length, 1);

  controller.handleDrawResume();
  assert.equal(controller.getState().holdActive, false);
  assert.equal(releaseEvents.length, 1);
  assert.equal(releaseEvents[0].reason, 'draw_resume');
  assert.equal(releaseEvents[0].shouldResumeAutoPreview, true);

  // Case B: User disables auto-preview DURING an active hold -> MUST release with shouldResumeAutoPreview: false!
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'thick glass',
  });
  assert.equal(controller.getState().holdActive, true);
  autoPreviewEnabled = false;
  controller.notifyUserAutoPreviewChanged(false);
  assert.equal(controller.getState().holdActive, false);
  assert.equal(releaseEvents.length, 2);
  assert.equal(releaseEvents[1].shouldResumeAutoPreview, false);

  // Case C: Typing while auto-preview is ALREADY disabled MUST NOT acquire hold or resume it!
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'frosted glass',
  });
  assert.equal(controller.getState().holdActive, false);
  assert.equal(holdEvents.length, 2); // unchanged

  // Re-enable auto-preview for timeout & error tests
  autoPreviewEnabled = true;

  // Case D: Idle timeout auto-releases hold if user stops interacting
  controller.handleCompositionStart({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'frosted',
  });
  assert.equal(controller.getState().holdActive, true);
  clock.advanceBy(1200);
  assert.equal(controller.getState().holdActive, false);
  assert.equal(releaseEvents[releaseEvents.length - 1].reason, 'idle_timeout');
  assert.equal(controller.getState().stats.holdsAutoReleasedTimeout, 1);

  // Case E: Request timeout aborts cleanly & releases hold
  fetchMode = 'hang';
  controller.handleCompositionEnd({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'frosted glass',
  });
  clock.advanceBy(100); // fires debounced fetch
  await flushMicrotasks();
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.LOADING);
  clock.advanceBy(500); // triggers requestTimeoutMs
  await flushMicrotasks();
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.ERROR);
  assert.equal(controller.getState().lastError.code, 'REQUEST_TIMEOUT');
  assert.equal(controller.getState().holdActive, false);
  assert.equal(releaseEvents[releaseEvents.length - 1].reason, 'request_timeout');

  // Case F: Server HTTP 500 releases hold cleanly without throwing
  fetchMode = 'error500';
  controller.handleInputChange({
    fieldKind: 'material',
    materialId: 'm1',
    materialName: 'potion bottle',
    currentText: 'frosted glass, matte',
  });
  clock.advanceBy(100);
  await flushMicrotasks();
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.ERROR);
  assert.equal(controller.getState().holdActive, false);
  assert.equal(releaseEvents[releaseEvents.length - 1].reason, 'request_error');

  controller.destroy();
});

// =============================================================================
// 5. Offline, Unsupported Server, Disconnect & Zero GPU Auto-Start
// =============================================================================

test('Offline and unsupported servers degrade gracefully without auto-starting GPU or sending external calls', async () => {
  const clock = createFakeClockAndTimers();
  let fetchCalls = 0;
  let connState = {
    connected: false,
    serverUrl: null,
    capabilities: null,
    connectionEpoch: 0,
  };
  let httpStatus = 404;

  const controller = new PromptSuggestionController({
    debounceMs: 0,
    nowMs: clock.nowMs,
    setTimeoutFn: clock.setTimeoutFn,
    clearTimeoutFn: clock.clearTimeoutFn,
    getConnectionState: () => connState,
    fetchImpl: async () => {
      fetchCalls += 1;
      if (httpStatus === 404) {
        return makeJsonResponse({ error: 'not found' }, 404);
      }
      return makeJsonResponse({
        suggestions: ['soft watercolor painting', 'crisp cel-shaded animation', 'painterly oil brushwork'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  // Offline: ZERO fetch calls (never auto-starts GPU!)
  controller.handleFieldOpen({ fieldKind: 'global', currentText: '' });
  await flushMicrotasks();
  assert.equal(fetchCalls, 0);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.UNAVAILABLE);
  assert.equal(controller.getState().stats.skippedOffline, 1);

  // Connected to older server returning 404 -> marks unsupported for connectionEpoch 1
  connState = {
    connected: true,
    serverUrl: 'http://127.0.0.1:18000',
    capabilities: {},
    connectionEpoch: 1,
  };
  controller.handleFieldOpen({ fieldKind: 'global', currentText: '' });
  await flushMicrotasks();
  assert.equal(fetchCalls, 1);
  assert.equal(controller.getState().supported, false);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.UNAVAILABLE);

  // Subsequent edit on same unsupported connectionEpoch does NOT spam 404s
  controller.handleInputChange({ fieldKind: 'global', currentText: 'watercolor' });
  await flushMicrotasks();
  assert.equal(fetchCalls, 1);

  // Reconnect on new connectionEpoch 2 with supported server -> recovers automatically!
  httpStatus = 200;
  connState = {
    connected: true,
    serverUrl: 'http://127.0.0.1:18000',
    capabilities: { prompt_suggestions: { supported: true } },
    connectionEpoch: 2,
  };
  controller.handleFieldOpen({ fieldKind: 'global', currentText: '' });
  await flushMicrotasks();
  assert.equal(fetchCalls, 2);
  assert.equal(controller.getState().supported, true);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.READY);
  assert.equal(controller.getState().suggestions.length, 3);

  // Disconnect clears chips and releases hold cleanly
  controller.handleDisconnect();
  assert.deepEqual(controller.getState().suggestions, []);
  assert.equal(controller.getState().status, PROMPT_SUGGESTION_STATUS.UNAVAILABLE);
  assert.equal(controller.getState().holdActive, false);

  controller.destroy();
});
