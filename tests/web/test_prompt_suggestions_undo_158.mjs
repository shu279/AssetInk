/**
 * Regression & E2E tests for Issue #158: Prompt suggestion chip insertion
 * preserving native 1-step Undo (Cmd+Z / document.execCommand('undo')) in
 * Chrome 159 & Safari 27.3.1 for BOTH Material Prompt and Global Prompt, plus
 * fallback Undo when execCommand('insertText') is unavailable.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { PaletteStore } from '../../web/src/canvas/paletteStore.js';
import {
  createPalettePanel,
  createGlobalPromptPanel,
  attachPalettePromptSuggestions,
} from '../../web/src/canvas/palettePanel.js';
import {
  PromptSuggestionController,
  applyUndoableTextareaReplacement,
  computeMinimalTextReplacement,
} from '../../web/src/editor/promptSuggestionController.js';
import { mountEditorPanels } from '../../web/src/editor/connectionPanel.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');

// =============================================================================
// Minimal Mock DOM with Native Undo Stack (Chrome / Safari simulation)
// =============================================================================

function createMockClassList() {
  const set = new Set();
  return {
    add(...names) {
      for (const n of names) if (n) set.add(n);
    },
    remove(...names) {
      for (const n of names) set.delete(n);
    },
    toggle(name, force) {
      if (force === undefined) {
        if (set.has(name)) {
          set.delete(name);
          return false;
        }
        set.add(name);
        return true;
      }
      if (force) set.add(name);
      else set.delete(name);
      return Boolean(force);
    },
    contains(name) {
      return set.has(name);
    },
  };
}

function createUndoMockDom({ supportsExecCommand = true, supportsSetRangeText = true } = {}) {
  const byId = new Map();

  function makeElement(tag) {
    const tagName = String(tag || 'div').toUpperCase();
    const listeners = new Map();
    const attrs = new Map();
    const children = [];
    let value = '';
    let selectionStart = 0;
    let selectionEnd = 0;

    const el = {
      tagName,
      nodeType: 1,
      style: {},
      dataset: {},
      classList: createMockClassList(),
      children,
      parentNode: null,
      ownerDocument: null,
      hidden: false,
      disabled: false,
      type: '',
      rows: 2,
      placeholder: '',
      _nativeUndoStack: [],
      _focusCalls: 0,
      _selectionCalls: [],
      get id() {
        return attrs.get('id') || '';
      },
      set id(v) {
        const prev = attrs.get('id');
        if (prev && byId.get(prev) === el) byId.delete(prev);
        attrs.set('id', String(v));
        if (v) byId.set(String(v), el);
      },
      get className() {
        return attrs.get('class') || '';
      },
      set className(v) {
        attrs.set('class', String(v));
      },
      get textContent() {
        return el._text || '';
      },
      set textContent(v) {
        el._text = String(v ?? '');
      },
      get value() {
        return value;
      },
      set value(v) {
        value = String(v ?? '');
      },
      get selectionStart() {
        return selectionStart;
      },
      set selectionStart(v) {
        selectionStart = Math.max(0, Math.min(value.length, Number(v) || 0));
      },
      get selectionEnd() {
        return selectionEnd;
      },
      set selectionEnd(v) {
        selectionEnd = Math.max(0, Math.min(value.length, Number(v) || 0));
      },
      get innerHTML() {
        return el._innerHTML || '';
      },
      set innerHTML(v) {
        el._innerHTML = String(v ?? '');
        if (!el._innerHTML) el.replaceChildren();
      },
      setAttribute(k, v) {
        attrs.set(String(k), String(v));
        if (k === 'id') el.id = v;
      },
      removeAttribute(k) {
        attrs.delete(String(k));
      },
      getAttribute(k) {
        return attrs.has(String(k)) ? attrs.get(String(k)) : null;
      },
      appendChild(child) {
        if (!child) return child;
        if (child.parentNode && typeof child.parentNode.removeChild === 'function') {
          child.parentNode.removeChild(child);
        }
        child.parentNode = el;
        children.push(child);
        return child;
      },
      removeChild(child) {
        const idx = children.indexOf(child);
        if (idx >= 0) {
          children.splice(idx, 1);
          child.parentNode = null;
        }
        return child;
      },
      replaceChildren(...nodes) {
        for (const c of children) c.parentNode = null;
        children.length = 0;
        for (const n of nodes) el.appendChild(n);
      },
      contains(target) {
        if (!target) return false;
        if (target === el) return true;
        return children.some((c) => typeof c.contains === 'function' && c.contains(target));
      },
      focus() {
        el._focusCalls += 1;
        const prevActive = doc.activeElement;
        if (prevActive && prevActive !== el) {
          prevActive.dispatchEvent({ type: 'blur', relatedTarget: el });
          prevActive.dispatchEvent({ type: 'focusout', relatedTarget: el });
        }
        doc.activeElement = el;
        el.dispatchEvent({ type: 'focus', relatedTarget: prevActive });
        el.dispatchEvent({ type: 'focusin', relatedTarget: prevActive });
      },
      setSelectionRange(start, end) {
        selectionStart = Math.max(0, Math.min(value.length, Number(start) || 0));
        selectionEnd = Math.max(0, Math.min(value.length, Number(end) || 0));
        el._selectionCalls.push([selectionStart, selectionEnd]);
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, new Set());
        listeners.get(type).add(fn);
      },
      removeEventListener(type, fn) {
        listeners.get(type)?.delete(fn);
      },
      dispatchEvent(evt) {
        const event = typeof evt === 'string' ? { type: evt } : evt;
        if (!event.target) {
          try {
            event.target = el;
          } catch {
            // Native Event has read-only target getter.
          }
        }
        if (!event.currentTarget) {
          try {
            event.currentTarget = el;
          } catch {
            // Native Event has read-only currentTarget getter.
          }
        }
        let defaultPrevented = false;
        if (typeof event.preventDefault !== 'function') {
          event.preventDefault = () => {
            defaultPrevented = true;
            event.defaultPrevented = true;
          };
        } else {
          const origPrevent = event.preventDefault.bind(event);
          event.preventDefault = () => {
            defaultPrevented = true;
            origPrevent();
          };
        }
        if (typeof event.stopPropagation !== 'function') {
          event.stopPropagation = () => {};
        }
        const set = listeners.get(event.type);
        if (set) {
          for (const fn of [...set]) {
            fn(event);
          }
        }
        return !defaultPrevented && !event.defaultPrevented;
      },
      click() {
        el.focus();
        el.dispatchEvent({ type: 'click' });
      },
      querySelector(selector) {
        if (selector.startsWith('#')) return doc.getElementById(selector.slice(1));
        return null;
      },
      querySelectorAll() {
        return [];
      },
      ...(tagName === 'CANVAS'
        ? {
            width: 128,
            height: 128,
            getContext() {
              const noop = () => {};
              return {
                fillStyle: '#000',
                strokeStyle: '#000',
                lineWidth: 1,
                createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
                createLinearGradient: () => ({ addColorStop: noop }),
                putImageData: noop,
                getImageData: (_x, _y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
                fillRect: noop,
                clearRect: noop,
                beginPath: noop,
                arc: noop,
                fill: noop,
                stroke: noop,
                drawImage: noop,
                save: noop,
                restore: noop,
              };
            },
          }
        : {}),
    };

    if (supportsSetRangeText) {
      el.setRangeText = (replacement, start, end, selectMode = 'preserve') => {
        const s = Math.max(0, Math.min(value.length, Number(start) || 0));
        const e = Math.max(s, Math.min(value.length, Number(end) || 0));
        const rep = String(replacement ?? '');
        value = value.slice(0, s) + rep + value.slice(e);
        if (selectMode === 'end') {
          selectionStart = s + rep.length;
          selectionEnd = s + rep.length;
        } else {
          selectionStart = s;
          selectionEnd = s + rep.length;
        }
      };
    }

    el.ownerDocument = doc;
    return el;
  }

  const execLog = [];
  const doc = {
    activeElement: null,
    head: null,
    body: null,
    documentElement: null,
    createElement(tag) {
      return makeElement(tag);
    },
    createElementNS(_ns, tag) {
      return makeElement(tag);
    },
    getElementById(id) {
      return byId.get(String(id)) || null;
    },
    execCommand(command, showUI, arg) {
      execLog.push({ command, showUI, arg, targetId: doc.activeElement?.id || null });
      if (!supportsExecCommand) return false;
      const target = doc.activeElement;
      if (!target || target.tagName !== 'TEXTAREA') return false;

      if (command === 'insertText') {
        const prevValue = target.value;
        const start = target.selectionStart;
        const end = target.selectionEnd;
        const text = String(arg ?? '');
        const nextValue = prevValue.slice(0, start) + text + prevValue.slice(end);
        target._nativeUndoStack.push({
          prevValue,
          nextValue,
          caretAfterUndo: start,
        });
        target.value = nextValue;
        target.setSelectionRange(start + text.length, start + text.length);
        target.dispatchEvent({ type: 'input', isComposing: false });
        return true;
      }

      if (command === 'undo') {
        const entry = target._nativeUndoStack.pop();
        if (!entry) return false;
        target.value = entry.prevValue;
        target.setSelectionRange(entry.caretAfterUndo, entry.caretAfterUndo);
        target.dispatchEvent({ type: 'input', isComposing: false });
        return true;
      }

      return false;
    },
  };

  doc.head = makeElement('head');
  doc.body = makeElement('body');
  doc.documentElement = makeElement('html');
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);

  function simulateUserTyping(textarea, text) {
    textarea.focus();
    const prevValue = textarea.value;
    if (supportsExecCommand) {
      textarea._nativeUndoStack.push({
        prevValue,
        nextValue: text,
        caretAfterUndo: prevValue.length,
      });
    }
    textarea.value = text;
    textarea.setSelectionRange(text.length, text.length);
    textarea.dispatchEvent({ type: 'input', isComposing: false });
  }

  function simulateCmdOrCtrlZ(textarea, { metaKey = true, ctrlKey = false } = {}) {
    textarea.focus();
    const notPrevented = textarea.dispatchEvent({
      type: 'keydown',
      key: 'z',
      metaKey,
      ctrlKey,
      shiftKey: false,
      altKey: false,
      isComposing: false,
    });
    // In a real browser, if keydown wasn't prevented by JS, native undo runs.
    if (notPrevented && supportsExecCommand) {
      doc.execCommand('undo');
    }
  }

  return {
    doc,
    execLog,
    simulateUserTyping,
    simulateCmdOrCtrlZ,
  };
}

async function withMockDocument(doc, fn) {
  const prevDoc = globalThis.document;
  globalThis.document = doc;
  try {
    return await fn();
  } finally {
    if (prevDoc === undefined) {
      delete globalThis.document;
    } else {
      globalThis.document = prevDoc;
    }
  }
}

function makeFakeEngine(paletteStore) {
  return {
    paletteStore,
    getActiveMaterial() {
      return paletteStore.getActiveMaterial();
    },
    updateMaterial(id, patch) {
      return paletteStore.updateMaterial(id, patch);
    },
    selectMaterial(id) {
      return paletteStore.selectMaterial(id);
    },
    addMaterial(mat) {
      return paletteStore.addMaterial(mat);
    },
    setShowSemanticOverlay() {},
    on() {
      return () => {};
    },
    subscribe() {
      return () => {};
    },
  };
}

function makeMockConnManager() {
  const listeners = new Set();
  const state = {
    connected: true,
    status: 'connected',
    connectionState: 'connected',
    serverUrl: 'http://127.0.0.1:8000',
    servers: [{ id: 'srv-1', name: 'Mock', url: 'http://127.0.0.1:8000' }],
    activeServerId: 'srv-1',
    capabilities: { features: { prompt_suggestions: true } },
    health: { status: 'ready' },
    connectionEpoch: 1,
    activeJobs: 0,
    hasActiveJobs: false,
    autoPreviewPaused: false,
    lastError: null,
  };
  return {
    connectionState: 'connected',
    connectionEpoch: 1,
    capabilities: state.capabilities,
    isConnected: () => true,
    getState: () => state,
    getSelectedServer: () => state.servers[0],
    getServerUrl: () => state.serverUrl,
    getConnectionEpoch: () => 1,
    getSavedUrls: () => ['http://127.0.0.1:8000'],
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

async function flushMicrotasks(rounds = 20) {
  for (let i = 0; i < rounds; i += 1) {
    await Promise.resolve();
  }
}

// =============================================================================
// 1. Unit Tests: Minimal Replacement & applyUndoableTextareaReplacement
// =============================================================================

test('computeMinimalTextReplacement computes exact minimal diff for JP/EN/trim/surrogates', () => {
  assert.deepEqual(
    computeMinimalTextReplacement('すりガラス', 'すりガラス、表面の細かな凹凸'),
    {
      replaceStart: 5,
      replaceEnd: 5,
      insertedText: '、表面の細かな凹凸',
    }
  );

  assert.deepEqual(
    computeMinimalTextReplacement('すりガラス  ', 'すりガラス、表面の細かな凹凸'),
    {
      replaceStart: 5,
      replaceEnd: 7,
      insertedText: '、表面の細かな凹凸',
    }
  );

  assert.deepEqual(
    computeMinimalTextReplacement('frosted glass', 'frosted glass, subtle surface grain'),
    {
      replaceStart: 13,
      replaceEnd: 13,
      insertedText: ', subtle surface grain',
    }
  );

  assert.deepEqual(computeMinimalTextReplacement('', '表面の細かな凹凸'), {
    replaceStart: 0,
    replaceEnd: 0,
    insertedText: '表面の細かな凹凸',
  });
});

test('applyUndoableTextareaReplacement uses execCommand(insertText) without double-undoing', () => {
  const { doc, execLog, simulateCmdOrCtrlZ } = createUndoMockDom({ supportsExecCommand: true });
  const textarea = doc.createElement('textarea');
  textarea.id = 'test-ta';
  textarea.value = 'すりガラス';

  const res = applyUndoableTextareaReplacement(textarea, 'すりガラス、表面の細かな凹凸', { doc });
  assert.equal(res.applied, true);
  assert.equal(res.method, 'execCommand');
  assert.equal(res.replaceStart, 5);
  assert.equal(res.replaceEnd, 5);
  assert.equal(res.insertedText, '、表面の細かな凹凸');
  assert.equal(textarea._focusCalls, 1);
  assert.deepEqual(textarea._selectionCalls[0], [5, 5]);
  assert.equal(execLog.length, 1);
  assert.deepEqual(execLog[0], {
    command: 'insertText',
    showUI: false,
    arg: '、表面の細かな凹凸',
    targetId: 'test-ta',
  });
  assert.equal(textarea.value, 'すりガラス、表面の細かな凹凸');

  // Native Cmd+Z undoes in 1 step and does NOT double-undo.
  simulateCmdOrCtrlZ(textarea, { metaKey: true });
  assert.equal(textarea.value, 'すりガラス');
  simulateCmdOrCtrlZ(textarea, { metaKey: true });
  assert.equal(textarea.value, 'すりガラス');
});

test('applyUndoableTextareaReplacement fallback path handles Cmd+Z / Ctrl+Z in 1 step without double-undo', () => {
  const { doc, simulateCmdOrCtrlZ } = createUndoMockDom({
    supportsExecCommand: false,
    supportsSetRangeText: false,
  });
  const textarea = doc.createElement('textarea');
  textarea.value = 'すりガラス';
  let inputEvents = 0;
  textarea.addEventListener('input', () => {
    inputEvents += 1;
  });

  const res1 = applyUndoableTextareaReplacement(textarea, 'すりガラス、表面の細かな凹凸', { doc });
  assert.equal(res1.applied, true);
  assert.equal(res1.method, 'value');
  assert.equal(textarea.value, 'すりガラス、表面の細かな凹凸');
  assert.equal(inputEvents, 1);

  const res2 = applyUndoableTextareaReplacement(
    textarea,
    'すりガラス、表面の細かな凹凸、柔らかな光沢',
    { doc }
  );
  assert.equal(res2.applied, true);
  assert.equal(textarea.value, 'すりガラス、表面の細かな凹凸、柔らかな光沢');
  assert.equal(inputEvents, 2);

  // Step-by-step Undo with Cmd+Z then Ctrl+Z
  simulateCmdOrCtrlZ(textarea, { metaKey: true });
  assert.equal(textarea.value, 'すりガラス、表面の細かな凹凸');
  assert.equal(inputEvents, 3);

  simulateCmdOrCtrlZ(textarea, { metaKey: false, ctrlKey: true });
  assert.equal(textarea.value, 'すりガラス');
  assert.equal(inputEvents, 4);

  // Extra Cmd+Z must be a no-op (no double-undo)
  simulateCmdOrCtrlZ(textarea, { metaKey: true });
  assert.equal(textarea.value, 'すりガラス');
  assert.equal(inputEvents, 4);
});

// =============================================================================
// 2. Material Prompt E2E: Mac Codex Repro + Multi-Chip Undo + Fallback
// =============================================================================

test('Issue #158 Material Prompt: Mac Codex repro (execCommand undo & Cmd+Z) + multi-chip chain + paletteStore sync', async () => {
  const { doc, execLog, simulateUserTyping, simulateCmdOrCtrlZ } = createUndoMockDom({
    supportsExecCommand: true,
  });
  await withMockDocument(doc, async () => {
    const paletteStore = new PaletteStore();
    const active = paletteStore.getActiveMaterial();
    const engine = makeFakeEngine(paletteStore);
    const connManager = makeMockConnManager();

    const suggestCalls = [];
    const controller = new PromptSuggestionController({
      connectionManager: connManager,
      debounceMs: 10,
      fetchImpl: async (_url, init) => {
        const payload = JSON.parse(init.body);
        suggestCalls.push(payload.current_text);
        const suggestions =
          payload.current_text === 'すりガラス'
            ? ['表面の細かな凹凸', '柔らかな光沢', '淡い透過光']
            : ['柔らかな光沢', '淡い透過光', '繊細なエッジ'];
        return {
          ok: true,
          status: 200,
          json: async () => ({ suggestions, language: 'ja', backend: 'mock' }),
        };
      },
    });

    const panel = createPalettePanel(engine, { doc });
    doc.body.appendChild(panel.panelEl);
    attachPalettePromptSuggestions(doc, {
      promptSuggestions: controller,
      connectionManager: connManager,
    });

    const promptInput = doc.getElementById('input-material-prompt');
    const chipsEl = doc.getElementById('material-prompt-suggestions-chips');
    assert.ok(promptInput, 'Material prompt textarea must exist');
    assert.ok(chipsEl, 'Material prompt chips container must exist');

    // Step 1: Type "すりガラス"
    simulateUserTyping(promptInput, 'すりガラス');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス');

    // Trigger suggestion fetch
    controller.scheduleSuggestions(
      {
        fieldKind: 'material',
        materialId: active.id,
        materialName: active.name,
        currentText: 'すりガラス',
      },
      { immediate: true }
    );
    await flushMicrotasks();
    assert.equal(
      chipsEl.children.length,
      3,
      `Expected 3 global chips, got state=${JSON.stringify(controller.getState())}`
    );

    // Step 2: Click first chip ("表面の細かな凹凸")
    execLog.length = 0;
    chipsEl.children[0].click();
    assert.equal(promptInput.value, 'すりガラス、表面の細かな凹凸');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス、表面の細かな凹凸');
    assert.equal(execLog[0].command, 'insertText');
    assert.equal(execLog[0].arg, '、表面の細かな凹凸');

    // Wait for follow-up chips
    await flushMicrotasks();
    assert.equal(
      chipsEl.children.length,
      3,
      `Expected 3 global chips, got state=${JSON.stringify(controller.getState())}`
    );

    // Step 3a: Safari execCommand('undo') restores "すりガラス" in 1 step and syncs paletteStore!
    promptInput.focus();
    assert.equal(doc.execCommand('undo'), true);
    assert.equal(promptInput.value, 'すりガラス');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス');

    // Step 4: Multi-chip chain Undo with Cmd+Z
    controller.scheduleSuggestions(
      {
        fieldKind: 'material',
        materialId: active.id,
        materialName: active.name,
        currentText: 'すりガラス',
      },
      { immediate: true }
    );
    await flushMicrotasks();
    chipsEl.children[0].click();
    await flushMicrotasks();
    const afterChip1 = promptInput.value;
    chipsEl.children[0].click();
    await flushMicrotasks();
    const afterChip2 = promptInput.value;
    assert.notEqual(afterChip2, afterChip1);

    simulateCmdOrCtrlZ(promptInput, { metaKey: true });
    assert.equal(promptInput.value, afterChip1);
    assert.equal(paletteStore.getMaterial(active.id).prompt, afterChip1);

    simulateCmdOrCtrlZ(promptInput, { metaKey: true });
    assert.equal(promptInput.value, 'すりガラス');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス');

    controller.destroy();
    panel.destroy();
  });
});

test('Issue #158 Material Prompt fallback path (execCommand unavailable): Cmd+Z reverts in 1 step & syncs paletteStore', async () => {
  const { doc, simulateUserTyping, simulateCmdOrCtrlZ } = createUndoMockDom({
    supportsExecCommand: false,
  });
  await withMockDocument(doc, async () => {
    const paletteStore = new PaletteStore();
    const active = paletteStore.getActiveMaterial();
    const engine = makeFakeEngine(paletteStore);
    const connManager = makeMockConnManager();

    const controller = new PromptSuggestionController({
      connectionManager: connManager,
      debounceMs: 10,
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          suggestions: ['表面の細かな凹凸', '柔らかな光沢', '淡い透過光'],
          language: 'ja',
          backend: 'mock',
        }),
      }),
    });

    const panel = createPalettePanel(engine, { doc });
    doc.body.appendChild(panel.panelEl);
    attachPalettePromptSuggestions(doc, {
      promptSuggestions: controller,
      connectionManager: connManager,
    });

    const promptInput = doc.getElementById('input-material-prompt');
    const chipsEl = doc.getElementById('material-prompt-suggestions-chips');

    simulateUserTyping(promptInput, 'すりガラス');
    controller.scheduleSuggestions(
      {
        fieldKind: 'material',
        materialId: active.id,
        materialName: active.name,
        currentText: 'すりガラス',
      },
      { immediate: true }
    );
    await flushMicrotasks();

    chipsEl.children[0].click();
    assert.equal(promptInput.value, 'すりガラス、表面の細かな凹凸');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス、表面の細かな凹凸');

    // Cmd+Z reverts in 1 step without double-undo
    simulateCmdOrCtrlZ(promptInput, { metaKey: true });
    assert.equal(promptInput.value, 'すりガラス');
    assert.equal(paletteStore.getMaterial(active.id).prompt, 'すりガラス');

    simulateCmdOrCtrlZ(promptInput, { metaKey: true });
    assert.equal(promptInput.value, 'すりガラス');

    controller.destroy();
    panel.destroy();
  });
});

// =============================================================================
// 3. Global Prompt E2E: Mac Codex Repro + Multi-Chip Undo + Fallback
// =============================================================================

function mountGlobalPromptAndConnection({ doc, paletteStore, connManager, controller }) {
  const globalPanel = createGlobalPromptPanel(makeFakeEngine(paletteStore), { doc });
  doc.body.appendChild(globalPanel.panelEl);

  const connPanel = mountEditorPanels({
    root: doc,
    app: {
      slots: {
        topbar: doc.createElement('div'),
        generation: doc.createElement('div'),
        reference: doc.createElement('div'),
      },
      registerPanel() {
        return () => {};
      },
    },
    manager: connManager,
    paletteStore,
    promptSuggestions: controller,
  });

  return { globalPanel, connPanel };
}

test('Issue #158 Global Prompt: Mac Codex repro (execCommand undo & Cmd+Z) + multi-chip chain + paletteStore sync', async () => {
  const { doc, execLog, simulateUserTyping, simulateCmdOrCtrlZ } = createUndoMockDom({
    supportsExecCommand: true,
  });
  await withMockDocument(doc, async () => {
    const paletteStore = new PaletteStore();
    const connManager = makeMockConnManager();

    const controller = new PromptSuggestionController({
      connectionManager: connManager,
      debounceMs: 10,
      fetchImpl: async (_url, init) => {
        const payload = JSON.parse(init.body);
        const suggestions =
          payload.current_text === 'すりガラス'
            ? ['表面の細かな凹凸', '柔らかな光沢', '淡い透過光']
            : ['柔らかな光沢', '淡い透過光', '繊細なエッジ'];
        return {
          ok: true,
          status: 200,
          json: async () => ({ suggestions, language: 'ja', backend: 'mock' }),
        };
      },
    });

    const { globalPanel, connPanel } = mountGlobalPromptAndConnection({
      doc,
      paletteStore,
      connManager,
      controller,
    });

    const globalInput = doc.getElementById('input-global-prompt');
    const chipsEl = doc.getElementById('global-prompt-suggestions-chips');
    assert.ok(globalInput, 'Global prompt textarea must exist');
    assert.ok(chipsEl, 'Global prompt chips container must exist');

    // Step 1: Type "すりガラス"
    simulateUserTyping(globalInput, 'すりガラス');
    assert.equal(paletteStore.globalPrompt, 'すりガラス');

    controller.scheduleSuggestions(
      { fieldKind: 'global', currentText: 'すりガラス' },
      { immediate: true }
    );
    await flushMicrotasks();
    assert.equal(
      chipsEl.children.length,
      3,
      `Expected 3 global chips, got state=${JSON.stringify(controller.getState())}`
    );

    // Step 2: Click first chip ("表面の細かな凹凸")
    execLog.length = 0;
    chipsEl.children[0].click();
    assert.equal(globalInput.value, 'すりガラス、表面の細かな凹凸');
    assert.equal(paletteStore.globalPrompt, 'すりガラス、表面の細かな凹凸');
    assert.equal(execLog[0].command, 'insertText');
    assert.equal(execLog[0].arg, '、表面の細かな凹凸');

    await flushMicrotasks();

    // Step 3: Safari execCommand('undo') restores "すりガラス" in 1 step and syncs paletteStore!
    globalInput.focus();
    assert.equal(doc.execCommand('undo'), true);
    assert.equal(globalInput.value, 'すりガラス');
    assert.equal(paletteStore.globalPrompt, 'すりガラス');

    // Step 4: Multi-chip chain Undo with Cmd+Z
    controller.scheduleSuggestions(
      { fieldKind: 'global', currentText: 'すりガラス' },
      { immediate: true }
    );
    await flushMicrotasks();
    chipsEl.children[0].click();
    await flushMicrotasks();
    const afterChip1 = globalInput.value;
    chipsEl.children[0].click();
    await flushMicrotasks();
    const afterChip2 = globalInput.value;
    assert.notEqual(afterChip2, afterChip1);

    simulateCmdOrCtrlZ(globalInput, { metaKey: true });
    assert.equal(globalInput.value, afterChip1);
    assert.equal(paletteStore.globalPrompt, afterChip1);

    simulateCmdOrCtrlZ(globalInput, { metaKey: true });
    assert.equal(globalInput.value, 'すりガラス');
    assert.equal(paletteStore.globalPrompt, 'すりガラス');

    controller.destroy();
    connPanel.destroy();
    globalPanel.destroy();
  });
});

test('Issue #158 Global Prompt fallback path (execCommand unavailable): Cmd+Z reverts in 1 step & syncs paletteStore', async () => {
  const { doc, simulateUserTyping, simulateCmdOrCtrlZ } = createUndoMockDom({
    supportsExecCommand: false,
  });
  await withMockDocument(doc, async () => {
    const paletteStore = new PaletteStore();
    const connManager = makeMockConnManager();

    const controller = new PromptSuggestionController({
      connectionManager: connManager,
      debounceMs: 10,
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          suggestions: ['表面の細かな凹凸', '柔らかな光沢', '淡い透過光'],
          language: 'ja',
          backend: 'mock',
        }),
      }),
    });

    const { globalPanel, connPanel } = mountGlobalPromptAndConnection({
      doc,
      paletteStore,
      connManager,
      controller,
    });

    const globalInput = doc.getElementById('input-global-prompt');
    const chipsEl = doc.getElementById('global-prompt-suggestions-chips');

    simulateUserTyping(globalInput, 'すりガラス');
    controller.scheduleSuggestions(
      { fieldKind: 'global', currentText: 'すりガラス' },
      { immediate: true }
    );
    await flushMicrotasks();

    chipsEl.children[0].click();
    assert.equal(globalInput.value, 'すりガラス、表面の細かな凹凸');
    assert.equal(paletteStore.globalPrompt, 'すりガラス、表面の細かな凹凸');

    simulateCmdOrCtrlZ(globalInput, { metaKey: true });
    assert.equal(globalInput.value, 'すりガラス');
    assert.equal(paletteStore.globalPrompt, 'すりガラス');

    simulateCmdOrCtrlZ(globalInput, { metaKey: true });
    assert.equal(globalInput.value, 'すりガラス');

    controller.destroy();
    connPanel.destroy();
    globalPanel.destroy();
  });
});

// =============================================================================
// 4. Modified web/src/ files remain 100% ASCII (0 Japanese runtime UI strings)
// =============================================================================

test('Issue #158 modified web/src/ files contain zero Japanese characters', () => {
  const jpRegex = /[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf\uff00-\uffef]/;
  const files = [
    path.join(REPO_ROOT, 'web', 'src', 'editor', 'promptSuggestionController.js'),
    path.join(REPO_ROOT, 'web', 'src', 'canvas', 'palettePanel.js'),
    path.join(REPO_ROOT, 'web', 'src', 'editor', 'connectionPanel.js'),
  ];
  for (const filePath of files) {
    const src = fs.readFileSync(filePath, 'utf8');
    assert.equal(jpRegex.test(src), false, `Unexpected Japanese characters in ${filePath}`);
  }
});
