/**
 * Performance and Data Parity Verification for:
 * - HistoryManager (web/src/canvas/history.js)
 * - PaletteStore (web/src/canvas/paletteStore.js)
 * - ProjectStorage (web/src/storage/projectStorage.js)
 *
 * Requirements:
 * - 100% Behavioral & data parity with all existing APIs and invariants.
 * - Benchmarks and correctness tests for Undo/Redo cycles and bounded stack limits.
 * - O(1) synchronized lookup by ID and maskIndex in PaletteStore across add/update/delete/restore/deserialize.
 * - Project storage byte calculation and download trigger safety without redundant allocations.
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { HistoryManager, createPixelPatchCommand } from '../../web/src/canvas/history.js';
import { PaletteStore, MAX_MATERIALS } from '../../web/src/canvas/paletteStore.js';
import {
  buildProjectFilename,
  triggerJsonDownload,
  saveProjectFile,
} from '../../web/src/storage/projectStorage.js';

test('HistoryManager: Rapid Undo/Redo cycles maintain exact stack state and maxEntries boundary', () => {
  const maxEntries = 50;
  const history = new HistoryManager({ maxEntries });

  assert.equal(history.canUndo(), false);
  assert.equal(history.canRedo(), false);
  assert.equal(history.undoCount, 0);
  assert.equal(history.redoCount, 0);

  let stateVal = 0;
  const createCmd = (val) => ({
    type: 'test_edit',
    label: `Edit ${val}`,
    undo: () => { stateVal -= val; },
    redo: () => { stateVal += val; },
  });

  // Push 200 commands (exceeding maxEntries=50)
  const pushStart = performance.now();
  for (let i = 1; i <= 200; i += 1) {
    stateVal += i;
    history.push(createCmd(i));
  }
  const pushDuration = performance.now() - pushStart;

  assert.equal(history.undoCount, maxEntries, 'Undo stack must be capped at maxEntries');
  assert.equal(history.redoCount, 0);
  assert.equal(history.canUndo(), true);
  assert.equal(history.canRedo(), false);

  // Undo all 50 entries
  const undoStart = performance.now();
  for (let i = 0; i < maxEntries; i += 1) {
    const entry = history.undo();
    assert.ok(entry);
  }
  const undoDuration = performance.now() - undoStart;

  assert.equal(history.undoCount, 0);
  assert.equal(history.redoCount, maxEntries);
  assert.equal(history.canUndo(), false);
  assert.equal(history.canRedo(), true);

  // Redo all 50 entries
  const redoStart = performance.now();
  for (let i = 0; i < maxEntries; i += 1) {
    const entry = history.redo();
    assert.ok(entry);
  }
  const redoDuration = performance.now() - redoStart;

  assert.equal(history.undoCount, maxEntries);
  assert.equal(history.redoCount, 0);

  // Benchmarks check: 200 pushes, 50 undos, 50 redos should take well under 100ms
  assert.ok(pushDuration < 100, `Push duration too slow: ${pushDuration.toFixed(2)}ms`);
  assert.ok(undoDuration < 50, `Undo duration too slow: ${undoDuration.toFixed(2)}ms`);
  assert.ok(redoDuration < 50, `Redo duration too slow: ${redoDuration.toFixed(2)}ms`);

  // Clear works as expected
  history.clear();
  assert.equal(history.undoCount, 0);
  assert.equal(history.redoCount, 0);
  assert.equal(history.canUndo(), false);
  assert.equal(history.canRedo(), false);
});

test('HistoryManager: createPixelPatchCommand parity and atomic extra hooks', () => {
  let patchApplied = null;
  let undoExtraCalled = false;
  let redoExtraCalled = false;

  const rect = { x: 10, y: 20, width: 30, height: 40 };
  const before = new Uint8Array([1, 2, 3, 4]);
  const after = new Uint8Array([5, 6, 7, 8]);

  const cmd = createPixelPatchCommand({
    type: 'stroke',
    label: 'Brush Stroke',
    layerId: 'layer_01',
    rect,
    beforeData: before,
    afterData: after,
    applyPatch: (layerId, data, r) => {
      patchApplied = { layerId, data, rect: r };
    },
    onUndoExtra: () => { undoExtraCalled = true; },
    onRedoExtra: () => { redoExtraCalled = true; },
    meta: { tool: 'brush' },
  });

  assert.equal(cmd.type, 'stroke');
  assert.equal(cmd.label, 'Brush Stroke');
  assert.equal(cmd.layerId, 'layer_01');
  assert.deepEqual(cmd.meta.rect, rect);
  assert.equal(cmd.meta.tool, 'brush');

  cmd.undo();
  assert.deepEqual(patchApplied, { layerId: 'layer_01', data: before, rect });
  assert.equal(undoExtraCalled, true);

  cmd.redo();
  assert.deepEqual(patchApplied, { layerId: 'layer_01', data: after, rect });
  assert.equal(redoExtraCalled, true);
});

test('PaletteStore: O(1) indexed lookups by ID and maskIndex stay strictly in sync across all operations', () => {
  const store = new PaletteStore({ initialMaterials: [] });

  assert.equal(store.getMaterials().length, 0);
  assert.equal(store.getMaterial('non_existent'), null);
  assert.equal(store.getMaterialByMaskIndex(999), null);

  // Fill up to MAX_MATERIALS (16)
  const added = [];
  for (let i = 1; i <= MAX_MATERIALS; i += 1) {
    const res = store.addMaterial({
      id: `obj_${i}`,
      maskIndex: i * 10,
      name: `Object ${i}`,
      color: '#AABBCC',
    });
    assert.equal(res.ok, true);
    added.push(res.material);
  }

  // 17th material must fail
  const overflowRes = store.addMaterial({ name: 'Overflow' });
  assert.equal(overflowRes.ok, false);
  assert.equal(overflowRes.reason, 'max_materials_reached');

  // Verify fast O(1) lookup parity for all 16 materials
  for (const m of added) {
    assert.equal(store.getMaterial(m.id), store.getMaterials().find((x) => x.id === m.id));
    assert.equal(store.getMaterialByMaskIndex(m.maskIndex), store.getMaterials().find((x) => x.maskIndex === m.maskIndex));
  }

  // Benchmark 10,000 lookups
  const t0 = performance.now();
  for (let k = 0; k < 10000; k += 1) {
    const id = `obj_${(k % MAX_MATERIALS) + 1}`;
    const mask = ((k % MAX_MATERIALS) + 1) * 10;
    store.getMaterial(id);
    store.getMaterialByMaskIndex(mask);
  }
  const lookupDuration = performance.now() - t0;
  assert.ok(lookupDuration < 50, `10,000 palette lookups took ${lookupDuration.toFixed(2)}ms (expected < 50ms)`);

  // Delete middle material
  const targetToDelete = added[5];
  const delRes = store.deleteMaterial(targetToDelete.id);
  assert.equal(delRes.ok, true);
  assert.equal(store.getMaterial(targetToDelete.id), null);
  assert.equal(store.getMaterialByMaskIndex(targetToDelete.maskIndex), null);

  // Restore middle material
  const restoreRes = store.restoreMaterial(delRes.removed, delRes.removedIndex);
  assert.equal(restoreRes.ok, true);
  assert.equal(store.getMaterial(targetToDelete.id)?.id, targetToDelete.id);
  assert.equal(store.getMaterialByMaskIndex(targetToDelete.maskIndex)?.maskIndex, targetToDelete.maskIndex);

  // Update material metadata
  const updRes = store.updateMaterial(targetToDelete.id, { name: 'Renamed Object' });
  assert.equal(updRes.ok, true);
  assert.equal(store.getMaterial(targetToDelete.id)?.name, 'Renamed Object');
  assert.equal(store.getMaterialByMaskIndex(targetToDelete.maskIndex)?.name, 'Renamed Object');

  // Serialization & Deserialization round-trip preserves index synchronicity
  const serialized = store.serialize();
  const restoredStore = PaletteStore.fromJSON(serialized);

  assert.equal(restoredStore.getMaterials().length, store.getMaterials().length);
  for (const m of store.getMaterials()) {
    assert.equal(restoredStore.getMaterial(m.id)?.name, m.name);
    assert.equal(restoredStore.getMaterialByMaskIndex(m.maskIndex)?.id, m.id);
  }
});

test('ProjectStorage: buildProjectFilename and triggerJsonDownload parity and memory efficiency', () => {
  const filename = buildProjectFilename('My Project');
  assert.equal(filename, 'My-Project.assetink.json');

  const defaultFilename = buildProjectFilename('');
  assert.ok(/^assetink-project-\d{8}-\d{6}\.assetink\.json$/.test(defaultFilename));

  // triggerJsonDownload without browser environment
  const json = JSON.stringify({ hello: 'world', unicode: 'こんにちは' });
  const res = triggerJsonDownload(json, 'test.assetink.json');
  assert.equal(res.filename, 'test.assetink.json');
  assert.equal(res.downloaded, false);
  assert.equal(res.byteLength, Buffer.byteLength(json, 'utf8'));

  // triggerJsonDownload with mock DOM & URL
  let createdUrl = null;
  let revokedUrl = null;
  let clicked = false;
  const mockDoc = {
    createElement: (tag) => ({
      tagName: tag,
      style: {},
      click: () => { clicked = true; },
      parentNode: null,
    }),
    body: {
      appendChild: (el) => { el.parentNode = mockDoc.body; },
      removeChild: (el) => { el.parentNode = null; },
    },
  };
  const mockUrlApi = {
    createObjectURL: (blob) => {
      createdUrl = `blob:test/${blob.size}`;
      return createdUrl;
    },
    revokeObjectURL: (url) => {
      revokedUrl = url;
    },
  };

  const browserRes = triggerJsonDownload(json, 'browser.assetink.json', {
    doc: mockDoc,
    urlApi: mockUrlApi,
    revokeDelayMs: 0,
  });

  assert.equal(browserRes.downloaded, true);
  assert.equal(browserRes.filename, 'browser.assetink.json');
  assert.equal(browserRes.byteLength, Buffer.byteLength(json, 'utf8'));
  assert.equal(clicked, true);
  assert.equal(revokedUrl, createdUrl);
});
