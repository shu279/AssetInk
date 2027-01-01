/**
 * Unit tests for Lasso / Rectangular Marquee compatibility with
 * Shape (`U` / 'shape'), Blur (`R` / 'blur'), and Liquify (`W` / 'liquify') (#196, #197, #199).
 *
 * Run with: node --test tests/web/test_lasso_tools_196_197_199_compat.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';

import { LassoTool, SELECTION_MODES } from '../../web/src/editor/lassoTool.js';

function createFakeCanvas(width, height) {
  const data = new Uint8ClampedArray(width * height * 4);
  const canvas = {
    width,
    height,
    _data: data,
    setPointerCapture() {},
    releasePointerCapture() {},
    hasPointerCapture() {
      return false;
    },
    getContext() {
      return {
        fillStyle: '#000000',
        globalCompositeOperation: 'source-over',
        save() {},
        restore() {},
        clearRect() {
          data.fill(0);
        },
        fillRect() {},
        beginPath() {},
        moveTo() {},
        lineTo() {},
        closePath() {},
        fill() {},
        drawImage() {},
        createImageData(w, h) {
          return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
        },
        putImageData(img) {
          data.set(img.data);
        },
        getImageData(x, y, w, h) {
          const out = new Uint8ClampedArray(w * h * 4);
          for (let row = 0; row < h; row += 1) {
            const srcStart = ((y + row) * width + x) * 4;
            out.set(data.subarray(srcStart, srcStart + w * 4), row * w * 4);
          }
          return { width: w, height: h, data: out };
        },
      };
    },
  };
  return canvas;
}

function createEventTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    dispatchEvent(event) {
      for (const fn of listeners.get(event.type) || []) {
        fn(event);
      }
    },
  };
}

function createMockHarness(t) {
  const prevWindow = globalThis.window;
  const mockWindow = createEventTarget();
  globalThis.window = mockWindow;

  const mockDoc = {
    activeElement: null,
    querySelector() {
      return null;
    },
  };

  let shapeDraftActive = false;
  let transformActive = false;
  const stateListeners = new Set();

  const engine = {
    tool: 'brush',
    showCursorPreview: true,
    viewportElement: createEventTarget(),
    displayCanvas: createFakeCanvas(64, 64),
    layerStore: {
      width: 64,
      height: 64,
      subscribe() {
        return () => {};
      },
    },
    on(event, fn) {
      if (event === 'state') {
        stateListeners.add(fn);
        return () => stateListeners.delete(fn);
      }
      return () => {};
    },
    setTool(nextTool) {
      if (this.tool === nextTool) return;
      this.tool = nextTool;
      const st = this.getState();
      for (const fn of stateListeners) fn(st);
    },
    getState() {
      return { tool: this.tool, spacePan: false };
    },
    setOverlayRenderer() {},
    interruptActiveStroke() {},
    scheduleRender() {},
    render() {},
    syncViewportSize() {},
    screenToCanvas(x, y) {
      return { x, y };
    },
    hasActiveTransform() {
      return transformActive;
    },
    hasActiveShapeDraft() {
      return shapeDraftActive;
    },
  };

  const lassoTool = new LassoTool({
    engine,
    createCanvas: createFakeCanvas,
    root: mockDoc,
  });

  t.after(() => {
    lassoTool.destroy();
    globalThis.window = prevWindow;
  });

  return {
    engine,
    lassoTool,
    dispatchKey(key, extra = {}) {
      mockWindow.dispatchEvent({
        type: 'keydown',
        key,
        metaKey: false,
        ctrlKey: false,
        altKey: false,
        shiftKey: false,
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
        ...extra,
      });
    },
    setShapeDraftActive(val) {
      shapeDraftActive = Boolean(val);
    },
    setTransformActive(val) {
      transformActive = Boolean(val);
    },
  };
}

test('Pressing U, R, W deactivates active Lasso and Rect tools while preserving selection mask', (t) => {
  const { lassoTool, dispatchKey } = createMockHarness(t);

  for (const mode of [SELECTION_MODES.LASSO, SELECTION_MODES.RECT]) {
    for (const key of ['u', 'U', 'r', 'R', 'w', 'W']) {
      lassoTool.activate(mode);
      const res = lassoTool.setRect({ x: 8, y: 10, width: 20, height: 16 });
      assert.equal(res.ok, true);
      assert.equal(lassoTool.isActive(), true);
      assert.equal(lassoTool.hasSelection(), true);
      const savedMask = lassoTool.getRegionMaskCanvas();
      const savedPixelCount = lassoTool.maskPixelCount;

      dispatchKey(key);

      assert.equal(lassoTool.isActive(), false, `key=${key} should deactivate ${mode}`);
      assert.equal(lassoTool.hasSelection(), true, `key=${key} must preserve selection`);
      assert.equal(lassoTool.getRegionMaskCanvas(), savedMask);
      assert.equal(lassoTool.maskPixelCount, savedPixelCount);
      assert.deepEqual(lassoTool.maskBounds, { x: 8, y: 10, width: 20, height: 16 });
    }
  }

  // Modifier chords (Cmd/Ctrl/Alt) should not deactivate lassoTool
  lassoTool.activate(SELECTION_MODES.LASSO);
  dispatchKey('u', { metaKey: true });
  assert.equal(lassoTool.isActive(), true);
  dispatchKey('r', { ctrlKey: true });
  assert.equal(lassoTool.isActive(), true);
  dispatchKey('w', { altKey: true });
  assert.equal(lassoTool.isActive(), true);
});

test('Switching engine.setTool("shape"|"blur"|"liquify") deactivates lasso drawing mode and keeps selection mask active', (t) => {
  const { engine, lassoTool } = createMockHarness(t);

  for (const targetTool of ['shape', 'blur', 'liquify']) {
    engine.setTool('brush');
    lassoTool.activate(SELECTION_MODES.RECT);
    lassoTool.setRect({ x: 4, y: 6, width: 12, height: 14 });
    const savedMask = lassoTool.getRegionMaskCanvas();
    const savedCount = lassoTool.maskPixelCount;

    assert.equal(lassoTool.isActive(), true);
    assert.equal(lassoTool.hasSelection(), true);

    engine.setTool(targetTool);

    assert.equal(lassoTool.isActive(), false, `setTool(${targetTool}) should deactivate lasso`);
    assert.equal(lassoTool.hasSelection(), true, `setTool(${targetTool}) must keep selection mask`);
    assert.equal(lassoTool.getRegionMaskCanvas(), savedMask);
    assert.equal(lassoTool.maskPixelCount, savedCount);
    assert.deepEqual(lassoTool.maskBounds, { x: 4, y: 6, width: 12, height: 14 });
  }
});

test('Escape does not clear active selection while engine.hasActiveShapeDraft() is true', (t) => {
  const { lassoTool, dispatchKey, setShapeDraftActive } = createMockHarness(t);

  lassoTool.activate(SELECTION_MODES.RECT);
  lassoTool.setRect({ x: 10, y: 12, width: 18, height: 22 });
  const savedMask = lassoTool.getRegionMaskCanvas();
  assert.equal(lassoTool.hasSelection(), true);

  // Shape draft active -> Escape must let the shape draft cancel first without clearing selection
  setShapeDraftActive(true);
  dispatchKey('Escape');

  assert.equal(lassoTool.hasSelection(), true);
  assert.equal(lassoTool.getRegionMaskCanvas(), savedMask);
  assert.equal(lassoTool.maskPixelCount, 18 * 22);
  assert.equal(lassoTool.isActive(), true);

  // Once shape draft is no longer active -> Escape clears the selection
  setShapeDraftActive(false);
  dispatchKey('Escape');

  assert.equal(lassoTool.hasSelection(), false);
  assert.equal(lassoTool.getRegionMaskCanvas(), null);
});

test('Escape while isTracing is true still cancels tracing even if hasActiveShapeDraft() is true', (t) => {
  const { engine, lassoTool, dispatchKey, setShapeDraftActive } = createMockHarness(t);

  lassoTool.activate(SELECTION_MODES.RECT);
  engine.viewportElement.dispatchEvent({
    type: 'pointerdown',
    pointerId: 1,
    pointerType: 'mouse',
    button: 0,
    clientX: 5,
    clientY: 5,
    target: engine.displayCanvas,
    preventDefault() {},
    stopPropagation() {},
  });
  assert.equal(lassoTool.isTracing, true);

  setShapeDraftActive(true);
  dispatchKey('Escape');

  assert.equal(lassoTool.isTracing, false);
});
