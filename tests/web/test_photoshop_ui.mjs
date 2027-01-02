/**
 * Executable Node.js (v24+) automated verification suite for AssetInk's
 * Photoshop-style modern studio UI (Issues #59, #60, #61):
 *
 * 1. Compact SVG arrow/icon contract & tooltip metadata coverage across all major controls.
 * 2. Undo/Redo arrows, regeneration, and one-step rasterization of the active layer's preview.
 * 3. Rich hover & focus tooltip controller (#ui-tooltip): show/hide, disabled-button hover,
 *    shortcut badge, and strict viewport clamping at Sidecar (1069x744) & narrow (768x600).
 * 4. Panel hide/toggle removal verification (Tab / Shift+Tab pass through without hijacking focus).
 * 5. Far-right Studio Dock icon tabs, status-pill AI jump, live layer count badge, active tool highlighting,
 *    and CSS z-index / tab-filtering invariants.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import { computeLayerSettingsFingerprint, STREAM_PHASES } from '../../web/src/editor/index.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

function createMockClassList(el) {
  const set = new Set((el._attrs.get('class') || '').split(/\s+/).filter(Boolean));
  const sync = () => el._attrs.set('class', [...set].join(' '));
  return {
    add(...names) {
      for (const n of names) if (n) set.add(n);
      sync();
    },
    remove(...names) {
      for (const n of names) set.delete(n);
      sync();
    },
    toggle(name, force) {
      if (force === undefined) {
        if (set.has(name)) {
          set.delete(name);
          sync();
          return false;
        }
        set.add(name);
        sync();
        return true;
      }
      if (force) set.add(name);
      else set.delete(name);
      sync();
      return Boolean(force);
    },
    contains(name) {
      return set.has(name);
    },
    _resetFromString(str) {
      set.clear();
      for (const n of String(str || '').split(/\s+/)) {
        if (n) set.add(n);
      }
      sync();
    },
    toString() {
      return [...set].join(' ');
    },
  };
}

function createFake2dContext(canvas) {
  const noop = () => {};
  return {
    canvas,
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    lineCap: 'round',
    lineJoin: 'round',
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    imageSmoothingEnabled: true,
    save: noop,
    restore: noop,
    scale: noop,
    translate: noop,
    setTransform: noop,
    resetTransform: noop,
    clearRect: noop,
    fillRect: noop,
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    rect: noop,
    arc: noop,
    quadraticCurveTo: noop,
    bezierCurveTo: noop,
    fill: noop,
    stroke: noop,
    clip: noop,
    setLineDash: noop,
    drawImage: noop,
    fillText: noop,
    strokeText: noop,
    measureText: () => ({ width: 0 }),
    createPattern: () => ({}),
    createLinearGradient: () => ({ addColorStop: noop }),
    createImageData(w, h) {
      const width = Math.max(1, Math.floor(w || 1));
      const height = Math.max(1, Math.floor(h || 1));
      return { width, height, data: new Uint8ClampedArray(width * height * 4) };
    },
    getImageData(_x, _y, w, h) {
      const width = Math.max(1, Math.floor(w || canvas.width || 1));
      const height = Math.max(1, Math.floor(h || canvas.height || 1));
      return { width, height, data: new Uint8ClampedArray(width * height * 4) };
    },
    putImageData: noop,
  };
}

function matchesSimpleSelector(el, selector) {
  const s = selector.trim();
  if (s.startsWith('#')) return el.id === s.slice(1);
  const attrMatch = s.match(/^(\.[A-Za-z0-9_-]+)?\[([A-Za-z0-9_-]+)(?:="([^"]+)")?\]$/);
  if (attrMatch) {
    const [, cls, attr, val] = attrMatch;
    if (cls && !el.classList.contains(cls.slice(1))) return false;
    if (!el._attrs.has(attr)) return false;
    if (val !== undefined && el._attrs.get(attr) !== val) return false;
    return true;
  }
  if (s.startsWith('.')) return el.classList.contains(s.slice(1));
  return el.tagName === s.toUpperCase();
}

class MockElement {
  constructor(tagName, ownerDocument, attrs = {}) {
    this.tagName = String(tagName).toUpperCase();
    this.ownerDocument = ownerDocument;
    this._attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) {
      this._attrs.set(k, String(v));
    }
    this.children = [];
    this.parentNode = null;
    this.style = {
      setProperty(name, value) { this[name] = String(value); },
      getPropertyValue(name) { return this[name] ?? ''; },
    };
    this.dataset = {};
    this._listeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.isContentEditable = this._attrs.get('contenteditable') === 'true';
    this._textContent = '';
    this._innerHTML = '';
    this.scrollTop = 0;
    this.width = Number(this._attrs.get('width') || 300);
    this.height = Number(this._attrs.get('height') || 150);
    this._rect = { left: 40, top: 40, width: 32, height: 32, right: 72, bottom: 72 };
    this._rectProvider = null;

    for (const [k, v] of this._attrs.entries()) {
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
        this.dataset[camel] = v;
      }
    }
  }

  get id() {
    return this._attrs.get('id') || '';
  }
  set id(val) {
    this._attrs.set('id', String(val));
    if (this.ownerDocument) this.ownerDocument._indexId(this);
  }

  get className() {
    return this.classList.toString();
  }
  set className(val) {
    this.classList._resetFromString(val);
  }

  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(val) {
    this._textContent = String(val);
    for (const c of this.children) c.parentNode = null;
    this.children = [];
  }

  get innerHTML() {
    return this._innerHTML;
  }
  set innerHTML(val) {
    this._innerHTML = String(val);
    if (val === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }

  get clientWidth() {
    return this.getBoundingClientRect().width;
  }
  get clientHeight() {
    return this.getBoundingClientRect().height;
  }

  setAttribute(name, value) {
    const str = String(value);
    this._attrs.set(name, str);
    if (name === 'id') this.id = str;
    else if (name === 'class') this.className = str;
    else if (name === 'disabled') this.disabled = true;
    else if (name === 'title') this.title = str;
    else if (name === 'value') this.value = str;
    else if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      this.dataset[camel] = str;
    }
  }

  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }

  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'open') this.open = false;
    if (name === 'title') this.title = '';
    if (name.startsWith('data-')) {
      const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
      delete this.dataset[camel];
    }
  }

  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument._registerSubtree(child);
    return child;
  }

  prepend(child) {
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
    if (this.ownerDocument) this.ownerDocument._registerSubtree(child);
  }

  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx !== -1) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }

  removeEventListener(type, fn) {
    const set = this._listeners.get(type);
    if (set) set.delete(fn);
  }

  dispatchEvent(ev) {
    const event = { bubbles: true, defaultPrevented: false, ...ev };
    if (!event.target) event.target = this;
    if (!event.preventDefault) {
      event.preventDefault = () => {
        event.defaultPrevented = true;
      };
    }
    if (!event.stopPropagation) {
      event.stopPropagation = () => {
        event._stopped = true;
      };
    }

    let cur = this;
    while (cur && !event._stopped) {
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of [...set]) fn(event);
      }
      if (!event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }

  focus() {
    if (this.ownerDocument) {
      this.ownerDocument.activeElement = this;
    }
    this.dispatchEvent({ type: 'focusin', target: this, bubbles: true });
  }

  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
    this.dispatchEvent({ type: 'focusout', target: this, bubbles: true });
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this, bubbles: true });
  }

  closest(selector) {
    let cur = this;
    while (cur) {
      if (matchesSimpleSelector(cur, selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const c of node.children) {
        if (matchesSimpleSelector(c, selector)) out.push(c);
        walk(c);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  getContext(kind) {
    if (kind === '2d') {
      if (!this._ctx2d) this._ctx2d = createFake2dContext(this);
      return this._ctx2d;
    }
    return null;
  }

  toDataURL() {
    return 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  }

  getBoundingClientRect() {
    if (typeof this._rectProvider === 'function') {
      return this._rectProvider();
    }
    return this._rect;
  }

  showModal() {
    this.open = true;
  }

  close() {
    this.open = false;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    _byId: new Map(),
    _listeners: new Map(),
    hidden: false,
    activeElement: null,
    body: null,
    _indexId(el) {
      if (el.id) this._byId.set(el.id, el);
    },
    _registerSubtree(el) {
      this._indexId(el);
      for (const c of el.children) this._registerSubtree(c);
    },
    createElement(tag) {
      return new MockElement(tag, this);
    },
    createElementNS(_ns, tag) {
      return new MockElement(tag, this);
    },
    getElementById(id) {
      return this._byId.get(id) || null;
    },
    querySelectorAll(sel) {
      return this.body ? this.body.querySelectorAll(sel) : [];
    },
    querySelector(sel) {
      return this.body ? this.body.querySelector(sel) : null;
    },
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, new Set());
      this._listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = this._listeners.get(type);
      if (set) set.delete(fn);
    },
  };

  doc.body = new MockElement('body', doc);
  const bodyMatch = html.match(/<body>([\s\S]*?)<\/body>/i);
  assert.ok(bodyMatch, 'web/index.html must contain <body>...</body>');

  const voidTags = new Set(['input', 'path', 'br', 'hr', 'img', 'meta', 'link']);
  const cleaned = bodyMatch[1].replace(/<!--[\s\S]*?-->/g, '');
  const tagRe = /<(\/?)([a-zA-Z0-9-]+)([^>]*)>/g;

  const stack = [doc.body];
  let match;
  while ((match = tagRe.exec(cleaned)) !== null) {
    const [, isClose, rawTag, rawAttrs] = match;
    const tag = rawTag.toLowerCase();
    if (tag === 'script') continue;

    if (isClose) {
      while (stack.length > 1 && stack[stack.length - 1].tagName.toLowerCase() !== tag) {
        stack.pop();
      }
      if (stack.length > 1) stack.pop();
      continue;
    }

    const attrs = {};
    const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      if (am[1] === '/') continue;
      attrs[am[1]] = am[2] !== undefined ? am[2] : '';
    }
    const el = new MockElement(tag, doc, attrs);
    stack[stack.length - 1].appendChild(el);
    const selfClosing = rawAttrs.trim().endsWith('/') || voidTags.has(tag);
    if (!selfClosing) {
      stack.push(el);
    }
  }

  return doc;
}

async function withMockStudioApp({ width = 1069, height = 744, dpr = 2 } = {}, fn) {
  const html = readText(INDEX_HTML_PATH);
  const doc = buildMockDocumentFromHtml(html);

  const winListeners = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: dpr,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, fnListener) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fnListener);
    },
    removeEventListener(type, fnListener) {
      const set = winListeners.get(type);
      if (set) set.delete(fnListener);
    },
    dispatchKeyDown(init) {
      const ev = {
        type: 'keydown',
        key: '',
        code: '',
        shiftKey: false,
        ctrlKey: false,
        metaKey: false,
        altKey: false,
        repeat: false,
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
        ...init,
      };
      const set = winListeners.get('keydown');
      if (set) {
        for (const l of [...set]) l(ev);
      }
      return ev;
    },
    matchMedia(query) {
      const maxW = query.match(/max-width:\s*(\d+)px/);
      const matches = maxW ? win.innerWidth <= Number(maxW[1]) : false;
      return {
        media: query,
        matches,
        addEventListener() {},
        removeEventListener() {},
      };
    },
  };

  class MockResizeObserver {
    observe() {}
    disconnect() {}
  }

  const viewportEl = doc.getElementById('canvas-viewport');
  const sidebarEl = doc.getElementById('inspector-sidebar');
  viewportEl._rectProvider = () => {
    const railW = win.innerWidth <= 900 ? 44 : win.innerWidth <= 1080 ? 46 : 48;
    const dockW = win.innerWidth <= 900 ? 36 : win.innerWidth <= 1080 ? 38 : 40;
    const isDrawer = win.innerWidth <= 960;
    const sidebarCollapsed = sidebarEl.classList.contains('is-collapsed');
    const inlineSidebarW = isDrawer || sidebarCollapsed ? 0 : win.innerWidth <= 1180 ? 252 : 288;
    const topbarH = 40;
    const statusH = 26;
    const w = Math.max(1, win.innerWidth - railW - dockW - inlineSidebarW);
    const h = Math.max(1, win.innerHeight - topbarH - statusH);
    return { left: railW, top: topbarH, width: w, height: h, right: railW + w, bottom: topbarH + h };
  };

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = MockResizeObserver;
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = class MockImageData {
    constructor(dataOrW, wOrH, maybeH) {
      if (dataOrW instanceof Uint8ClampedArray) {
        this.data = dataOrW;
        this.width = wOrH;
        this.height = maybeH;
      } else {
        this.width = dataOrW;
        this.height = wOrH;
        this.data = new Uint8ClampedArray(dataOrW * wOrH * 4);
      }
    }
  };

  const app = createAssetInkApp(doc);
  try {
    await fn({ app, doc, win });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

// =============================================================================
// 1. Compact SVG Icons & Rich Tooltip Metadata Coverage
// =============================================================================

test('Topbar, tool-rail, studio-dock, and extension buttons with hints carry SVG icons and rich tooltip metadata', async () => {
  await withMockStudioApp({ width: 1440, height: 900 }, async ({ doc }) => {
    const iconButtonIds = [
      'btn-transform-cancel',
      'btn-transform-apply',
      'btn-help',
      'tool-brush',
      'tool-eraser',
      'tool-fill',
      'tool-eyedropper',
      'tool-move',
      'tool-rect-select',
      'tool-lasso',
      'editor-btn-topbar-pause',
      'editor-btn-topbar-stop',
      'dock-tab-essentials',
      'dock-tab-layers',
      'dock-tab-ai',
      'dock-tab-reference',
      'dock-tab-export',
    ];

    for (const id of iconButtonIds) {
      const btn = doc.getElementById(id);
      assert.ok(btn, `Missing icon button #${id}`);
      assert.ok(btn.querySelector('svg'), `Button #${id} must render an inline <svg> icon`);
      assert.ok(
        (btn.getAttribute('data-tooltip-title') || '').trim().length > 0,
        `Button #${id} must define non-empty data-tooltip-title`
      );
      const description = btn.getAttribute('data-tooltip-desc');
      if (id === 'btn-help') {
        assert.equal(description, null, 'Help uses a title-only tooltip');
      } else {
        assert.ok(description?.trim(), `Button #${id} must define non-empty data-tooltip-desc`);
      }
      assert.ok(
        (btn.getAttribute('aria-label') || '').trim().length > 0,
        `Button #${id} must define aria-label`
      );
      assert.equal(
        btn.getAttribute('title'),
        null,
        `Button #${id} must not leave a duplicate native title attribute alongside custom tooltip`
      );
    }

    assert.equal(doc.getElementById('btn-clear'), null, 'The toolbar must not offer Clear Layer');
    assert.equal(
      doc.getElementById('btn-lasso-clear'),
      null,
      'Clear Selection button (#btn-lasso-clear) must not be mounted in the tool rail (Issue #71)'
    );

    const status = doc.getElementById('editor-topbar-status');
    assert.ok(status.getAttribute('data-tooltip-title')?.trim());
    assert.ok(status.getAttribute('data-tooltip-desc')?.trim());
  });
});

test('Palette ends with a text-only Diagnostics button that toggles the pen panel', async () => {
  await withMockStudioApp({}, async ({ doc }) => {
    const button = doc.getElementById('btn-toggle-diagnostics');
    assert.equal(doc.querySelectorAll('#btn-toggle-diagnostics').length, 1);
    assert.equal(doc.getElementById('brush-panel').children.at(-1).id, button.id);
    // The mock HTML parser skips text nodes, so check the visible label in the markup.
    assert.match(
      readText(INDEX_HTML_PATH),
      /<button\b[^>]*\bid="btn-toggle-diagnostics"[^>]*>\s*Diagnostics\s*<\/button>/
    );
    assert.equal(button.querySelector('svg'), null);

    button.click();
    assert.equal(button.getAttribute('aria-expanded'), 'true');
    button.click();
    assert.equal(button.getAttribute('aria-expanded'), 'false');
  });
});

test('Zoom feedback appears over the canvas only while zooming, never for a pan', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc, win }) => {
    for (const id of ['btn-zoom-out', 'btn-zoom-in', 'btn-zoom-reset', 'btn-zoom-fit']) {
      assert.equal(doc.getElementById(id), null);
    }
    const zoom = doc.getElementById('zoom-indicator');
    assert.equal(zoom.parentNode, doc.getElementById('canvas-viewport'));
    assert.equal(zoom.hidden, true);
    const fitted = `${Math.round(app.engine.viewport.zoom * 100)}%`;
    win.dispatchKeyDown({ key: '1' });
    assert.equal(zoom.hidden, false);
    assert.equal(zoom.textContent, '100%');
    win.dispatchKeyDown({ key: '+' });
    assert.equal(zoom.textContent, '125%');
    win.dispatchKeyDown({ key: '-' });
    assert.equal(zoom.textContent, '100%');
    win.dispatchKeyDown({ key: '0' });
    assert.equal(zoom.textContent, fitted);

    t.mock.timers.tick(600);
    assert.equal(zoom.hidden, true);
    app.engine.panBy(10, 20);
    assert.equal(zoom.hidden, true);

    const wheel = () => doc.getElementById('display-canvas').dispatchEvent({
      type: 'wheel', clientX: 150, clientY: 100, deltaY: -100,
    });
    wheel();
    assert.equal(zoom.hidden, false);
    assert.notEqual(zoom.textContent, fitted);
    assert.equal(zoom.textContent, `${Math.round(app.engine.viewport.zoom * 100)}%`);
    t.mock.timers.tick(400);
    wheel();
    t.mock.timers.tick(400);
    assert.equal(zoom.hidden, false, 'Zooming restarts the idle timer');
    app.engine.panBy(20, 10);
    t.mock.timers.tick(200);
    assert.equal(zoom.hidden, true, 'Panning does not extend the idle timer');
  });
});

test('Object remembers opacity per object and shares brush size across objects and shortcuts', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc, win }) => {
    for (const selector of [
      '.stage-statusbar', '#canvas-status-chip', '#rail-swatch-widget', '#rail-size-indicator',
      '#topbar-color-btn', '#topbar-color-swatch', '#topbar-tool-name', '#topbar-size-readout',
      '#btn-size-dec', '#btn-size-inc', '#topbar-opacity-readout',
    ]) {
      assert.ok(!doc.querySelector(selector), selector);
    }

    const size = doc.getElementById('input-size');
    const sizeNum = doc.getElementById('input-size-num');
    const opacity = doc.getElementById('input-material-opacity');
    const opacityNum = doc.getElementById('input-material-opacity-num');
    const swatches = doc.getElementById('material-swatches');
    const wood = [...app.paletteStore.getMaterial('mat_wood').paletteColors];
    const metal = [...app.paletteStore.getMaterial('mat_metal').paletteColors];
    function checkSwatches(alphas, colors) {
      assert.equal(swatches.style.getPropertyValue('--swatch-opacity'), '');
      assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, colors);
      assert.deepEqual(app.paletteStore.getActiveMaterial().paletteOpacities, alphas);
      const buttons = swatches.querySelectorAll('.material-swatch-btn');
      assert.deepEqual(buttons.map((btn) => btn.style.backgroundColor), colors);
      assert.deepEqual(
        buttons.map((btn) => btn.style.getPropertyValue('--swatch-opacity')),
        alphas.map(String)
      );
    }
    checkSwatches([1, 1, 1], wood);
    // Older projects can restore a separate brush opacity after the palette.
    app.engine.setBrushOpacity(0.75);
    checkSwatches([1, 1, 1], wood);
    assert.equal(opacity.value, '75');
    assert.equal(opacityNum.value, '75');
    assert.equal(app.paletteStore.getActiveMaterial().opacity, 1);
    size.value = '24';
    size.dispatchEvent({ type: 'input' });
    opacity.value = '45';
    opacity.dispatchEvent({ type: 'input' });
    checkSwatches([0.45, 1, 1], wood);
    assert.equal(app.engine.brushSize, 24);
    assert.equal(sizeNum.value, '24');
    assert.equal(app.engine.brushOpacity, 0.45);
    assert.equal(opacityNum.value, '45');
    assert.equal(app.paletteStore.getActiveMaterial().opacity, 0.45);

    app.engine.selectMaterial('mat_metal');
    checkSwatches([1, 1, 1], metal);
    assert.equal(opacity.value, '100');
    assert.equal(opacityNum.value, '100');
    assert.equal(app.engine.brushOpacity, 1);
    assert.equal(size.value, '24');
    opacityNum.value = '65';
    opacityNum.dispatchEvent({ type: 'change' });
    checkSwatches([0.65, 1, 1], metal);
    assert.equal(opacity.value, '65');
    assert.equal(app.engine.brushOpacity, 0.65);
    assert.equal(app.paletteStore.getActiveMaterial().opacity, 0.65);
    sizeNum.value = '16';
    sizeNum.dispatchEvent({ type: 'change' });
    assert.equal(size.value, '16');
    assert.equal(app.engine.brushSize, 16);

    app.engine.selectMaterial('mat_wood');
    checkSwatches([0.45, 1, 1], wood);
    assert.equal(app.engine.brushOpacity, 0.45);
    assert.equal(opacity.value, '45');
    assert.equal(opacityNum.value, '45');
    assert.equal(size.value, '16');

    win.dispatchKeyDown({ key: ']' });
    assert.equal(size.value, '18');
    win.dispatchKeyDown({ key: '[' });
    assert.equal(sizeNum.value, '16');
  });
});

test('Only the swatch color fades over the checkerboard, preserving the selection outline and + button', () => {
  const css = readText(STYLES_CSS_PATH);
  assert.match(css, /\.material-swatch-btn\s*\{[^}]*repeating-conic-gradient\(/);
  const fill = css.match(/\.material-swatch-btn::before\s*\{([^}]*)\}/)?.[1] ?? '';
  assert.match(fill, /background-color:\s*inherit/);
  assert.match(fill, /opacity:\s*var\(--swatch-opacity,\s*1\)/);
  assert.doesNotMatch(css, /\.material-(?:swatches|swatch-(?:add-)?btn(?:\.is-selected)?)\s*\{[^}]*\bopacity:/);
});

test('Object Palette owns brush and fill colors and uses a trailing + swatch button (#154)', async () => {
  const css = readText(STYLES_CSS_PATH);
  assert.match(css, /\.material-swatches\s*\{[^}]*display:\s*flex;[^}]*flex-wrap:\s*wrap;[^}]*gap:\s*7px;/);
  assert.match(css, /\.material-swatch-btn\s*\{[^}]*width:\s*26px;[^}]*height:\s*26px;[^}]*border-radius:\s*5px;/);
  assert.match(
    css,
    /\.material-swatch-add-btn\s*\{[^}]*width:\s*26px;[^}]*height:\s*26px;[^}]*border-radius:\s*5px;[^}]*background:\s*var\(--bg-surface-2\);/
  );
  assert.doesNotMatch(css, /\.material-swatch-add-btn\.is-selected/);

  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const byId = (id) => doc.getElementById(id);
    assert.equal(byId('input-color'), null);
    assert.equal(byId('color-swatches'), null);
    assert.ok(byId('input-size'));
    assert.ok(byId('input-fill-tolerance'));

    const picker = byId('input-material-color');
    const matSwatches = byId('material-swatches');
    const add = byId('btn-add-material-color');
    const swatches = () => matSwatches.querySelectorAll('.material-swatch-btn');
    const colors = () => swatches().map((btn) => btn.style.backgroundColor);

    // 1. Only the trailing '+' opens the native picker. No separate chip or hex readout.
    assert.equal(doc.querySelector('.hsv-info-row'), null);
    assert.equal(byId('hsv-hex-readout'), null);
    assert.equal(picker.hidden, true);
    assert.equal(doc.querySelectorAll('#btn-add-material-color').length, 1);
    assert.equal(matSwatches.querySelectorAll('#btn-add-material-color').length, 1);
    assert.equal(matSwatches.querySelectorAll('.material-swatch-add-btn').length, 1);
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);
    assert.equal(add.textContent, '+');
    assert.equal(add.classList.contains('material-swatch-btn'), false);
    assert.equal(add.classList.contains('is-selected'), false);
    assert.equal(add.getAttribute('aria-pressed'), null);
    assert.equal(add.getAttribute('aria-label'), 'Add Color');
    assert.equal(add.getAttribute('data-tooltip-title'), 'Add Color');
    assert.equal(add.disabled, false, 'Trailing + button stays enabled even when current color is already registered');

    // Tooltip shows 'Add Color' on hover
    add._rect = { left: 900, top: 320, width: 26, height: 26, right: 926, bottom: 346 };
    add.dispatchEvent({ type: 'pointerover', target: add, bubbles: true });
    assert.equal(app.tooltip.isVisible(), true);
    assert.equal(doc.getElementById('ui-tooltip-title').textContent, 'Add Color');
    add.dispatchEvent({ type: 'pointerout', target: add, bubbles: true });

    const initial = colors();
    assert.equal(initial.length, 3);
    assert.equal(matSwatches.children.length, 4);
    assert.equal(matSwatches.querySelectorAll('.is-selected').length, 1);
    assert.equal(swatches()[0].classList.contains('is-selected'), true);

    byId('dock-tab-layers').click();
    byId('dock-tab-essentials').click();
    assert.equal(app.getStudioTab(), 'essentials');

    // 2. Mid-adjustment on Hue slider does NOT add swatches; 1 click on '+' adds unregistered color & moves '+' to end
    app.engine.setTool('fill');
    app.engine.setBrushOpacity(0.45);
    const hue = byId('input-hue-slider');
    for (const value of ['110', '150', '170']) {
      hue.value = value;
      hue.dispatchEvent({ type: 'input' });
      assert.deepEqual(colors(), initial);
    }
    const fourth = app.engine.brushColor;
    assert.equal(add.disabled, false);

    let pickerClickCount = 0;
    const origPickerClick = picker.click.bind(picker);
    picker.click = () => {
      pickerClickCount += 1;
      origPickerClick();
    };

    add.click();
    assert.equal(pickerClickCount, 0, 'Unregistered color adds in 1 click without opening color picker');
    assert.deepEqual(colors(), [...initial, fourth]);
    assert.equal(matSwatches.children.length, 5);
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);
    assert.equal(swatches()[3].classList.contains('is-selected'), true);
    assert.equal(swatches()[3].getAttribute('aria-pressed'), 'true');
    assert.equal(add.classList.contains('is-selected'), false);
    assert.equal(add.disabled, false);

    // 3. Direct color chip input does NOT add swatches mid-adjustment; 1 click on '+' adds it without altering tool/opacity
    picker.value = '#128abc';
    picker.dispatchEvent({ type: 'input' });
    assert.equal(app.engine.brushColor, '#128ABC');
    assert.equal(app.engine.tool, 'fill');
    assert.equal(app.engine.brushOpacity, 0.45);
    assert.deepEqual(colors(), [...initial, fourth]);
    add.click();
    assert.equal(pickerClickCount, 0);
    const afterFifth = [...initial, fourth, '#128ABC'];
    assert.deepEqual(colors(), afterFifth);
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);
    assert.equal(app.engine.tool, 'fill');
    assert.equal(app.engine.brushOpacity, 0.45);

    // 4. Current color IS ALREADY registered -> clicking '+' opens color picker
    // 4a. Scrubbing input mid-adjustment & cancelling keeps previous selection without adding anything
    assert.equal(app.engine.brushColor, '#128ABC');
    add.click();
    assert.equal(pickerClickCount, 1, 'Registered color opens color picker on + click');
    for (const dragHex of ['#334455', '#667788', '#99aabb']) {
      picker.value = dragHex;
      picker.dispatchEvent({ type: 'input' });
      assert.deepEqual(colors(), afterFifth, 'Must not add swatches while dragging picker');
      assert.equal(app.engine.brushColor, '#128ABC', 'Previous selection preserved during uncommitted drag');
    }
    picker.dispatchEvent({ type: 'cancel' });
    assert.deepEqual(colors(), afterFifth);
    assert.equal(app.engine.brushColor, '#128ABC');
    assert.equal(picker.value.toUpperCase(), '#128ABC');

    // 4b. Clicking '+' again -> scrubbing -> confirming a NEW color adds it at end & selects it
    add.click();
    assert.equal(pickerClickCount, 2);
    picker.value = '#445566';
    picker.dispatchEvent({ type: 'input' });
    assert.deepEqual(colors(), afterFifth);
    picker.value = '#2a9d8f';
    picker.dispatchEvent({ type: 'change' });
    const afterSixth = [...afterFifth, '#2A9D8F'];
    assert.deepEqual(colors(), afterSixth);
    assert.equal(app.engine.brushColor, '#2A9D8F');
    assert.equal(swatches()[5].classList.contains('is-selected'), true);
    assert.equal(swatches()[5].getAttribute('aria-pressed'), 'true');
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);
    assert.equal(app.engine.tool, 'fill');
    assert.equal(app.engine.brushOpacity, 0.45);

    // 4c. Clicking '+' again -> confirming an ALREADY-REGISTERED color selects that swatch with zero duplicates
    add.click();
    assert.equal(pickerClickCount, 3);
    picker.value = initial[1].toLowerCase();
    picker.dispatchEvent({ type: 'change' });
    assert.deepEqual(colors(), afterSixth, 'Confirming registered color must not create a duplicate');
    assert.equal(app.engine.brushColor, initial[1]);
    assert.equal(swatches()[1].classList.contains('is-selected'), true);
    assert.equal(swatches()[1].getAttribute('aria-pressed'), 'true');
    assert.equal(picker.value.toUpperCase(), initial[1]);

    // 5. Keyboard (Enter & Space) and Pen interaction + wrapped row at Sidecar width (1069x744 -> 6 items/row)
    // 5a. Keyboard Enter adds an unregistered color on the wrapped 2nd row without losing focus
    picker.click(); // direct picker click cancels any pending add
    picker.value = '#e76f51';
    picker.dispatchEvent({ type: 'input' });
    add.focus();
    add.dispatchEvent({ type: 'keydown', key: 'Enter', code: 'Enter', repeat: false });
    const afterSeventh = [...afterSixth, '#E76F51'];
    assert.deepEqual(colors(), afterSeventh);
    assert.equal(app.engine.brushColor, '#E76F51');
    assert.equal(doc.activeElement, add, 'Keyboard focus remains on + after Enter add');

    // 5b. Keyboard Space on registered color opens picker WITHOUT triggering canvas Space-pan
    const clicksBeforeSpace = pickerClickCount;
    add.focus();
    let spaceBubbledToBody = false;
    const bodySpaceSpy = () => {
      spaceBubbledToBody = true;
    };
    doc.body.addEventListener('keydown', bodySpaceSpy);
    const spaceAllowed = add.dispatchEvent({ type: 'keydown', key: ' ', code: 'Space', repeat: false });
    doc.body.removeEventListener('keydown', bodySpaceSpy);
    assert.equal(spaceAllowed, false, 'Space keydown must call preventDefault()');
    assert.equal(spaceBubbledToBody, false, 'Space on focused + stops propagation before window pan shortcut');
    assert.equal(app.engine.getState().spacePan, false, 'Space on focused + must not activate canvas pan');
    assert.equal(pickerClickCount, clicksBeforeSpace + 1);
    picker.value = '#264653';
    picker.dispatchEvent({ type: 'change' });
    const afterEighth = [...afterSeventh, '#264653'];
    assert.deepEqual(colors(), afterEighth);
    assert.equal(app.engine.brushColor, '#264653');

    // 5c. Apple Pencil / Pen tap on wrapped-row '+' adds color cleanly
    picker.value = '#f4a261';
    picker.dispatchEvent({ type: 'input' });
    add.dispatchEvent({ type: 'pointerdown', pointerType: 'pen', pointerId: 7 });
    add.dispatchEvent({ type: 'pointerup', pointerType: 'pen', pointerId: 7 });
    add.click();
    const expectedAll = [...afterEighth, '#F4A261'];
    assert.deepEqual(colors(), expectedAll);
    assert.equal(matSwatches.querySelectorAll('#btn-add-material-color').length, 1);
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);
    assert.equal(matSwatches.querySelectorAll('.is-selected').length, 1);
    assert.equal(add.classList.contains('is-selected'), false);

    // 6. Click-to-select restores each swatch's saved opacity, other-object isolation, right-click-to-delete, and save/reload preservation
    swatches()[4].click();
    assert.equal(app.engine.brushColor, '#128ABC');
    assert.equal(app.engine.brushOpacity, 0.45);
    assert.equal(app.engine.tool, 'fill');

    swatches()[1].click();
    assert.equal(app.engine.brushColor, initial[1]);
    assert.equal(app.engine.brushOpacity, 1);
    assert.equal(app.engine.tool, 'fill');

    app.engine.selectMaterial('mat_metal');
    assert.equal(colors().length, 3, 'Other object swatches remain completely untouched');
    assert.equal(matSwatches.children[matSwatches.children.length - 1], add);

    app.engine.selectMaterial('mat_wood');
    assert.deepEqual(colors(), expectedAll);
    assert.equal(app.engine.brushColor, initial[1]);

    // Right-click removes target swatch cleanly
    swatches()[3].dispatchEvent({ type: 'contextmenu' });
    const afterDelete = expectedAll.filter((c) => c !== fourth);
    const expectedOpacitiesAfterDelete = [1, 1, 1, 0.45, 0.45, 1, 1, 1];
    assert.deepEqual(colors(), afterDelete);
    assert.deepEqual(
      app.paletteStore.getActiveMaterial().paletteOpacities,
      expectedOpacitiesAfterDelete
    );

    // Save -> wipe -> reload preserves exact swatch colors, per-swatch opacities, order, active selection, and trailing '+'
    const savedJson = serializeProjectToJson(app, { savedAt: '2027-01-01T00:00:00.000Z' });
    const parsedSaved = JSON.parse(savedJson);
    const savedWood = parsedSaved.palette.materials.find((m) => m.id === 'mat_wood');
    assert.deepEqual(savedWood.palette_colors || savedWood.paletteColors, afterDelete);
    assert.deepEqual(
      savedWood.palette_opacities || savedWood.paletteOpacities,
      expectedOpacitiesAfterDelete
    );
    assert.equal(savedWood.color, initial[1]);

    app.paletteStore.updateMaterial('mat_wood', { paletteColors: ['#111111'], color: '#111111' });
    assert.deepEqual(colors(), ['#111111']);

    app.paletteStore.deserialize(parsedSaved.palette);
    app.engine.selectMaterial(parsedSaved.palette.activeMaterialId, { switchToBrush: false });
    assert.deepEqual(colors(), afterDelete);
    assert.deepEqual(
      app.paletteStore.getActiveMaterial().paletteOpacities,
      expectedOpacitiesAfterDelete
    );
    assert.equal(app.engine.brushColor, initial[1]);
    assert.equal(app.engine.brushOpacity, 1);
    assert.equal(swatches()[1].classList.contains('is-selected'), true);
    assert.equal(matSwatches.querySelectorAll('#btn-add-material-color').length, 1);
    assert.equal(matSwatches.children[matSwatches.children.length - 1], byId('btn-add-material-color'));
  });
});

test('Layer changes stay in Layers and leave the project title unchanged', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const title = doc.getElementById('active-project-name');
    const projectName = title.textContent;
    const first = app.layerStore.activeLayerId;
    assert.equal(doc.getElementById('layer-badge'), null);
    app.engine.addLayer();
    const second = app.layerStore.activeLayerId;
    app.engine.renameLayer(second, 'Glass');
    assert.equal(doc.querySelector('.layer-name').textContent, 'Glass');
    assert.equal(title.textContent, projectName);
    app.engine.setActiveLayer(first);
    assert.equal(doc.getElementById('layer-badge'), null);
    assert.equal(title.textContent, projectName);
  });
});

// =============================================================================
// 2. Undo/Redo, Rasterize and Regenerate controls
// =============================================================================

test('Undo and Redo show arrows without counts or tooltips and stay in sync with edits', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc, win }) => {
    const undo = doc.getElementById('btn-undo');
    const redo = doc.getElementById('btn-redo');
    function checkButtons(canUndo, canRedo) {
      assert.equal(undo.disabled, !canUndo);
      assert.equal(redo.disabled, !canRedo);
      for (const [button, label] of [[undo, 'Undo (⌘Z)'], [redo, 'Redo (⇧⌘Z)']]) {
        assert.ok(button.querySelector('svg'));
        assert.equal(button.querySelector('.icon-count-badge'), null);
        assert.equal(button.textContent.trim(), '');
        assert.equal(button.getAttribute('aria-label'), label);
        for (const attr of ['title', 'data-tooltip-title', 'data-tooltip-desc', 'data-tooltip-disabled-desc', 'data-tooltip-shortcut']) {
          assert.equal(button.getAttribute(attr), null);
        }
        button.dispatchEvent({ type: 'pointerover', target: button, bubbles: true });
        if (!button.disabled) button.focus();
        assert.equal(app.tooltip.isVisible(), false);
      }
    }

    checkButtons(false, false);
    assert.ok(app.engine.addLayer().ok);
    assert.ok(app.engine.addLayer().ok);
    checkButtons(true, false);
    undo.click();
    checkButtons(true, true);
    win.dispatchKeyDown({ key: 'z', metaKey: true });
    checkButtons(false, true);
    win.dispatchKeyDown({ key: 'Z', metaKey: true, shiftKey: true });
    checkButtons(true, true);
    redo.click();
    checkButtons(true, false);
    assert.equal(app.layerStore.getLayers().length, 3);
  });
});

test('Export selects Original offline and supported AI sizes when connected without resizing the project or starting a job', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    app.engine.newDocument(683, 1024);
    const size = doc.getElementById('render-dimensions');
    const original = doc.getElementById('render-size-original');
    const standard = doc.getElementById('render-size-1024');
    const high = doc.getElementById('render-size-1536');
    const ultra = doc.getElementById('render-size-2048');
    const max = doc.getElementById('render-size-4096');
    const run = doc.getElementById('btn-final-render');

    // Disconnected: defaults to Original (enabled), disables AI presets
    assert.equal(original.getAttribute('aria-pressed'), 'true');
    assert.equal(original.disabled, false);
    assert.equal(standard.disabled, true);
    assert.equal(ultra.disabled, true);
    assert.equal(max.disabled, true);
    assert.equal(size.textContent, '683 × 1024 px');
    assert.equal(run.disabled, false);
    assert.equal(run.textContent, 'Export');

    // Connected: AI presets become selectable without mutating canvas dimensions or history
    const manager = app.connectionManager;
    manager.isGeneratable = () => true;
    manager.setAutoPreviewPaused(!manager.isAutoPreviewPaused());
    assert.equal(standard.getAttribute('aria-pressed'), 'true');
    assert.equal(ultra.disabled, false);
    ultra.click();
    assert.equal(ultra.getAttribute('aria-pressed'), 'true');
    assert.equal(size.textContent, '1365 × 2048 px');
    max.click();
    assert.equal(max.getAttribute('aria-pressed'), 'true');
    assert.equal(size.textContent, '2731 × 4096 px');

    // Server cap reduction disables unsupported presets without silently downgrading selection
    manager.capabilities = { resolution: { max_width: 1536, max_height: 1536 } };
    manager.setAutoPreviewPaused(!manager.isAutoPreviewPaused());
    assert.equal(ultra.disabled, true);
    assert.equal(max.disabled, true);
    assert.equal(high.getAttribute('aria-pressed'), 'false');
    assert.equal(standard.getAttribute('aria-pressed'), 'false');
    assert.equal(run.disabled, true);

    high.click();
    assert.equal(high.getAttribute('aria-pressed'), 'true');
    assert.equal(size.textContent, '1024 × 1536 px');
    assert.equal(run.disabled, false);
    assert.deepEqual([app.layerStore.width, app.layerStore.height], [683, 1024]);
    assert.equal(app.history.undoCount, 0);
    assert.equal(manager.getActiveJobs().length, 0);
  });
});

test('Rasterize explains the whole-layer action on disabled hover and keyboard focus', async () => {
  await withMockStudioApp({}, async ({ app, doc, win }) => {
    const button = doc.getElementById('btn-rasterize');
    const checkTooltip = () => {
      assert.ok(app.tooltip.isVisible());
      assert.equal(doc.getElementById('ui-tooltip-title').textContent, 'Rasterize');
      const text = doc.getElementById('ui-tooltip-desc').textContent;
      assert.match(text, /preview.*entire active layer.*editable pixels/i);
      assert.equal(button.getAttribute('aria-description'), text);
    };
    assert.equal(button.disabled, true);
    button.dispatchEvent({ type: 'pointerover', target: button, bubbles: true });
    checkTooltip();
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(app.tooltip.isVisible(), false);

    const layer = app.layerStore.getActiveLayer();
    app.connectionManager.connectionState = 'connected';
    app.connectionManager._emitState();
    app.engine.setLayerAutoPreview(layer.id, true);
    app.engine.applyLayerPreview(layer.id, layer.editRevision, layer.drawingCanvas, { requestId: 'tip' });
    assert.equal(button.disabled, false);
    button.focus();
    checkTooltip();
  });
});

test('Rasterize ignores intermediate frames and previews from an earlier prompt', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const button = doc.getElementById('btn-rasterize');
    const layer = app.layerStore.getActiveLayer();
    app.connectionManager.connectionState = 'connected';
    app.connectionManager._emitState();
    app.engine.setLayerAutoPreview(layer.id, true);
    function preview(meta = {}) {
      const settingsFingerprint = computeLayerSettingsFingerprint(layer, app.paletteStore, app.generationSettings);
      app.engine.applyLayerPreview(layer.id, layer.editRevision, layer.drawingCanvas, { settingsFingerprint, ...meta });
    }
    preview({ progressive: true });
    assert.equal(button.disabled, true);
    preview({ phase: STREAM_PHASES.STROKE_STREAM });
    assert.equal(button.disabled, true);
    preview();
    assert.equal(button.disabled, false);
    app.paletteStore.setGlobalPrompt('Blue glass');
    assert.equal(button.disabled, true);
    preview();
    assert.equal(button.disabled, false);
    app.generationSettings.setStrength(0.45);
    assert.equal(button.disabled, true);
    preview();
    assert.equal(button.disabled, false);
  });
});

test('Regenerate follows Rasterize and requires a connected server and a current, visible preview', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const button = doc.getElementById('btn-regenerate');
    const [brand, brandDivider, primary] = doc.querySelector('.topbar-pill').children;
    assert.ok(brandDivider.classList.contains('btn-divider'));
    assert.ok(primary.classList.contains('topbar-actions'));
    assert.ok(brand.classList.contains('topbar-brand'));
    const utilities = doc.querySelector('.topbar-utilities');
    const [previewSlot, statusSlot, divider, help] = utilities.children;
    assert.equal(previewSlot.id, 'topbar-ext-slot');
    assert.equal(statusSlot.id, 'topbar-status-slot');
    assert.ok(divider.classList.contains('btn-divider'));
    assert.equal(help.id, 'btn-help');
    const status = statusSlot.querySelector('#editor-topbar-status');
    assert.ok(status.classList.contains('btn'));
    assert.equal(status.querySelector('#editor-topbar-status-text').textContent, 'Offline');
    const actions = doc.querySelector('.topbar-actions');
    assert.deepEqual(actions.children.map(child => child.id), ['btn-undo', 'btn-redo']);
    const widget = doc.getElementById('editor-topbar-widget');
    assert.equal(widget.parentNode, previewSlot);
    assert.deepEqual(widget.children.map(child => child.id), [
      'btn-rasterize', 'btn-clear-previews', 'btn-regenerate',
      'editor-btn-topbar-pause', 'editor-btn-topbar-stop',
    ]);
    const clearBtn = doc.getElementById('btn-clear-previews');
    assert.equal(clearBtn.getAttribute('aria-label'), 'Clear Previews');
    assert.equal(clearBtn.disabled, true);
    assert.equal(button.getAttribute('aria-label'), 'Regenerate');
    assert.equal(button.querySelector('svg').getAttribute('aria-hidden'), 'true');
    assert.equal(button.disabled, true);

    const { engine, connectionManager: manager, paletteStore, generationSettings } = app;
    const layer = app.layerStore.getActiveLayer();
    const preview = (meta = {}) => engine.applyLayerPreview(layer.id, layer.editRevision, layer.drawingCanvas, {
      settingsFingerprint: computeLayerSettingsFingerprint(layer, paletteStore, generationSettings), ...meta,
    });
    engine.setLayerAutoPreview(layer.id, true);
    preview();
    assert.equal(button.disabled, true, 'offline');
    assert.equal(clearBtn.disabled, false, 'clear previews enabled whenever any layer has preview');
    manager.connectionState = 'connected';
    manager.isGeneratable = () => true;
    manager.capabilities = { modes: { finish: { supported: false } } };
    manager._emitState();
    preview();
    assert.equal(button.disabled, true, 'finish unsupported');
    manager.capabilities.modes.finish.supported = true;
    preview({ progressive: true });
    assert.equal(button.disabled, true);
    preview({ phase: STREAM_PHASES.STROKE_STREAM });
    assert.equal(button.disabled, true);
    preview();
    assert.equal(button.disabled, false);
    engine.setLayerPreviewVisible(layer.id, false);
    assert.equal(button.disabled, true);
    engine.setLayerPreviewVisible(layer.id, true);
    assert.equal(button.disabled, false);
    manager.capabilities.modes.finish.supports_region_mask = false;
    app.lassoTool.setRect({ x: 0, y: 0, width: 10, height: 10 });
    assert.equal(button.disabled, true, 'selection cannot fall back to whole-layer generation');
    app.lassoTool.clearSelection();
    assert.equal(button.disabled, false);
    paletteStore.setGlobalPrompt('Polished brass');
    assert.equal(button.disabled, true, 'old prompt');
    preview();
    assert.equal(button.disabled, false);
    app.layerStore.incrementEditRevision(layer.id);
    assert.equal(button.disabled, true, 'edited since preview');
  });
});

test('Regenerate targets the current layer or selection, blocks double sends and preserves edits on failure', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const { engine, connectionManager: manager, history, manualFinish, lassoTool } = app;
    const button = doc.getElementById('btn-regenerate');
    manager.connectionState = 'connected';
    manager.isGeneratable = () => true;
    manager.capabilities = { modes: { finish: { supported: true } } };
    manager._emitState();
    const { layer } = engine.addLayer({ autoPreviewEnabled: true });
    const revision = layer.editRevision;
    engine.applyLayerPreview(layer.id, revision, layer.drawingCanvas, { requestId: 'ready' });
    const before = history.undoCount;
    const calls = [];
    let finish;
    manualFinish.generateFinish = options => new Promise(resolve => {
      calls.push(options);
      finish = resolve;
    });

    for (const [scope, status] of [['whole', 'error'], ['lasso', 'cancelled']]) {
      if (scope === 'lasso') lassoTool.setRect({ x: 4, y: 8, width: 30, height: 20 });
      assert.equal(button.disabled, false);
      button.click();
      assert.equal(button.disabled, true);
      assert.equal(doc.getElementById('btn-rasterize').disabled, true);
      button.click();
      const request = calls.at(-1);
      assert.equal(request.layerId, layer.id);
      assert.equal(request.scope, scope);
      assert.equal(request.previewOnly, true);
      assert.equal(request.regionMaskCanvas, lassoTool.getRegionMaskCanvas());
      assert.ok(Number.isInteger(request.settings.seed));
      assert.ok(request.settings.seed >= 0 && request.settings.seed <= 0xffffffff);
      finish({ status });
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(button.disabled, false);
      assert.equal(layer.previewRequestId, 'ready');
      assert.equal(layer.editRevision, revision);
      assert.equal(history.undoCount, before);
    }
    assert.equal(calls.length, 2);
    assert.notEqual(calls[0].settings.seed, calls[1].settings.seed);

    button.click();
    lassoTool.clearSelection();
    finish({ status: 'ready', requestId: 'stale-selection', previewCanvas: layer.drawingCanvas });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(layer.previewRequestId, 'ready', 'old selection response discarded');
    button.click();
    finish({ status: 'ready', requestId: 'new', previewCanvas: layer.drawingCanvas });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(layer.previewRequestId, 'new');
    assert.equal(layer.editRevision, revision);
    assert.equal(history.undoCount, before);
  });
});

test('Rasterize commits the visible, current preview of the active layer in one undoable step', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const { engine, layerStore, history } = app;
    const button = doc.getElementById('btn-rasterize');
    assert.ok(button?.closest('.topbar'));
    assert.ok(button.classList.contains('btn-icon'));
    assert.equal(button.classList.contains('btn-primary'), false);
    assert.equal(button.getAttribute('aria-label'), 'Rasterize');
    assert.equal(button.querySelector('svg').getAttribute('aria-hidden'), 'true');
    assert.equal(button.textContent.trim(), '');
    assert.equal(button.disabled, true);

    const layer = layerStore.getActiveLayer();
    app.connectionManager.connectionState = 'connected';
    app.connectionManager._emitState();
    engine.setLayerAutoPreview(layer.id, true);
    const revision = layer.editRevision;
    const apply = () => engine.applyLayerPreview(layer.id, revision, layer.drawingCanvas, { requestId: 'test-1' });
    assert.ok(apply().accepted);
    assert.equal(button.disabled, false);
    for (const toggle of [
      (show) => engine.setShowPreviews(show),
      (show) => engine.setLayerPreviewVisible(layer.id, show),
      (show) => engine.setLayerVisible(layer.id, show),
    ]) {
      toggle(false);
      assert.equal(button.disabled, true);
      toggle(true);
      assert.equal(button.disabled, false);
    }
    engine.addLayer();
    const other = layerStore.getActiveLayer();
    const otherRevision = other.editRevision;
    assert.equal(button.disabled, true);
    engine.setActiveLayer(layer.id);
    assert.equal(button.disabled, false);

    const preview = layer.previewCanvas;
    const before = history.undoCount;
    const draws = [];
    layer.committedCtx.drawImage = (source) => draws.push(source);
    button.click();
    assert.equal(draws.length, 1);
    assert.equal(draws[0], preview);
    assert.equal(layer.previewCanvas, null);
    assert.equal(button.disabled, true);
    assert.equal(history.undoCount, before + 1);
    assert.equal(layer.editRevision, revision + 1);
    assert.equal(apply().accepted, false, 'a late response cannot re-enable Rasterize');
    assert.equal(button.disabled, true);
    doc.getElementById('btn-undo').click();
    assert.equal(history.undoCount, before);
    doc.getElementById('btn-redo').click();
    assert.equal(history.undoCount, before + 1);
    assert.equal(other.editRevision, otherRevision);
  });
});

// =============================================================================
// 3. Rich Hover & Focus Tooltip Display, Disabled Buttons, & Viewport Clamping
// =============================================================================

test('Hovering and focusing icons displays #ui-tooltip with title, desc, shortcut, disabled-state hint, and clamps inside narrow viewports', async () => {
  await withMockStudioApp({ width: 768, height: 600 }, async ({ app, doc, win }) => {
    const tipEl = doc.getElementById('ui-tooltip');
    const tipTitle = doc.getElementById('ui-tooltip-title');
    const tipShortcut = doc.getElementById('ui-tooltip-shortcut');
    const tipDesc = doc.getElementById('ui-tooltip-desc');
    assert.ok(tipEl, '#ui-tooltip mounted in document');
    assert.equal(tipEl.classList.contains('is-hidden'), true);

    // 1. Hover Brush tool on left rail
    const brushBtn = doc.getElementById('tool-brush');
    brushBtn._rect = { left: 6, top: 52, width: 34, height: 34, right: 40, bottom: 86 };
    brushBtn.dispatchEvent({ type: 'pointerover', target: brushBtn, bubbles: true });

    assert.equal(app.tooltip.isVisible(), true);
    assert.equal(tipEl.classList.contains('is-hidden'), false);
    assert.equal(tipEl.getAttribute('aria-hidden'), 'false');
    assert.equal(tipTitle.textContent, 'Brush');
    assert.equal(tipShortcut.textContent, 'B');
    assert.equal(tipShortcut.classList.contains('is-hidden'), false);
    assert.match(tipDesc.textContent, /layer|strokes/i);

    // 2. Focus Eraser near bottom-right -> verify clamping inside 768x600
    const eraserBtn = doc.getElementById('tool-eraser');
    eraserBtn._rect = { left: 730, top: 560, width: 28, height: 28, right: 758, bottom: 588 };
    tipEl._rect = { left: 0, top: 0, width: 220, height: 56, right: 220, bottom: 56 };
    eraserBtn.focus();

    assert.equal(tipTitle.textContent, 'Eraser');
    assert.equal(tipShortcut.textContent, 'E');
    const clampedLeft = parseInt(tipEl.style.left, 10);
    const clampedTop = parseInt(tipEl.style.top, 10);
    assert.ok(clampedLeft >= 8 && clampedLeft + 220 <= 768 - 8, `Tooltip left (${clampedLeft}) clamped inside 768px viewport`);
    assert.ok(clampedTop >= 8 && clampedTop + 56 <= 600 - 8, `Tooltip top (${clampedTop}) clamped inside 600px viewport`);

    // 3. Disabled Stop Generation still explains why it is unavailable on parent pointermove.
    const stop = doc.getElementById('editor-btn-topbar-stop');
    assert.equal(stop.disabled, true);
    stop._rect = { left: 260, top: 6, width: 28, height: 28, right: 288, bottom: 34 };
    const actionsGroup = stop.parentNode;
    actionsGroup.dispatchEvent({
      type: 'pointermove',
      target: actionsGroup,
      clientX: 274,
      clientY: 20,
      bubbles: true,
    });
    assert.equal(app.tooltip.isVisible(), true);
    assert.equal(tipTitle.textContent, 'Stop Generation');
    assert.equal(tipShortcut.classList.contains('is-hidden'), true);
    assert.match(tipDesc.textContent, /No active generation jobs/i);

    // 4. Escape hides tooltip cleanly
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(app.tooltip.isVisible(), false);
    assert.equal(tipEl.classList.contains('is-hidden'), true);
    assert.equal(tipEl.getAttribute('aria-hidden'), 'true');
  });
});

// =============================================================================
// 4. Hide All Panels / Toggle Studio Panels Removal & Native Tab Pass-Through
// =============================================================================

test('Hide All Panels and Toggle Studio Panels controls are removed and Tab / Shift+Tab do not hijack focus', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc, win }) => {
    const sidebarEl = doc.getElementById('inspector-sidebar');

    for (const removedId of [
      'btn-toggle-chrome',
      'btn-toggle-sidebar',
      'btn-studio-collapse',
      'btn-status-tab-hint',
      'btn-restore-ui',
    ]) {
      assert.equal(doc.getElementById(removedId), null, `#${removedId} must be removed from DOM`);
    }

    assert.equal(app.isSidebarOpen(), true);
    assert.equal(sidebarEl.classList.contains('is-collapsed'), false);

    // Tab and Shift+Tab pass through cleanly to native browser navigation
    const evTab = win.dispatchKeyDown({ key: 'Tab' });
    assert.equal(evTab.defaultPrevented, false, 'Tab must not be hijacked by panel hide mode');
    assert.equal(app.isSidebarOpen(), true);

    const evShiftTab = win.dispatchKeyDown({ key: 'Tab', shiftKey: true });
    assert.equal(evShiftTab.defaultPrevented, false, 'Shift+Tab must not collapse studio panels');
    assert.equal(app.isSidebarOpen(), true);
    assert.equal(sidebarEl.classList.contains('is-collapsed'), false);
  });
});

// =============================================================================
// 5. Studio Dock Tabs, AI Status Jump, Live Badges, Lasso Sync, & CSS Invariants
// =============================================================================

test('Photoshop Studio Dock switches tabs cleanly, syncs Lasso & layer badges, and keeps all slots mounted', async () => {
  await withMockStudioApp({ width: 1440, height: 900 }, async ({ app, doc, win }) => {
    const sidebarEl = doc.getElementById('inspector-sidebar');
    const headerTitle = doc.getElementById('studio-panel-header-title');
    const dockLayers = doc.getElementById('dock-tab-layers');
    const dockAi = doc.getElementById('dock-tab-ai');
    const dockRef = doc.getElementById('dock-tab-reference');
    const dockExport = doc.getElementById('dock-tab-export');
    const dockAll = doc.getElementById('dock-tab-all');
    const dockLayersBadge = doc.getElementById('dock-layers-badge');
    const topbarStatus = doc.getElementById('editor-topbar-status');

    // All Panels and old split render/storage dock tabs are removed; unified studio tabs exist in exact order
    assert.equal(dockAll, null, '#dock-tab-all must be removed from the studio dock');
    assert.equal(doc.getElementById('dock-tab-render'), null, '#dock-tab-render must be unified into #dock-tab-export');
    assert.equal(doc.getElementById('dock-tab-storage'), null, '#dock-tab-storage must be unified into #dock-tab-export');
    const dockBtns = doc.querySelectorAll('.studio-dock-btn[data-studio-tab]');
    assert.equal(dockBtns.length, 5);
    assert.deepEqual(
      dockBtns.map((b) => b.getAttribute('data-studio-tab')),
      ['essentials', 'layers', 'ai', 'reference', 'export']
    );
    assert.ok(dockRef, '#dock-tab-reference image icon tab must exist');
    assert.ok(dockExport, '#dock-tab-export tab must exist');

    // Starts on essentials tab (Palette: Object Palette above Brush & Fill, no Layers or Global Prompts)
    assert.equal(app.getStudioTab(), 'essentials');
    assert.equal(sidebarEl.getAttribute('data-studio-tab'), 'essentials');
    assert.equal(headerTitle.textContent, 'Palette');

    // Switching tabs updates attribute, header title, and keeps all slots mounted
    dockLayers.click();
    assert.equal(app.getStudioTab(), 'layers');
    assert.equal(sidebarEl.getAttribute('data-studio-tab'), 'layers');
    assert.equal(headerTitle.textContent, 'Layers');

    // Dedicated Global Prompt image tab (Global Style Prompts + Style Reference)
    dockRef.click();
    assert.equal(app.getStudioTab(), 'reference');
    assert.equal(sidebarEl.getAttribute('data-studio-tab'), 'reference');
    assert.equal(headerTitle.textContent, 'Global Prompt');
    assert.equal(dockRef.classList.contains('is-active'), true);

    // Desktop clicks toggle the same panel as narrow viewports without losing its active tab.
    dockRef.click();
    assert.equal(app.isSidebarOpen(), false);
    assert.equal(dockRef.getAttribute('aria-pressed'), 'false');
    assert.equal(app.getStudioTab(), 'reference');
    dockRef.click();
    assert.equal(app.isSidebarOpen(), true);
    assert.equal(dockRef.getAttribute('aria-pressed'), 'true');
    dockRef.click();
    assert.equal(app.isSidebarOpen(), false);
    dockExport.click();
    assert.equal(app.getStudioTab(), 'export');
    assert.equal(headerTitle.textContent, 'Export');
    assert.equal(dockExport.getAttribute('aria-pressed'), 'true');
    assert.equal(app.isSidebarOpen(), true);

    // Clicking topbar Server status pill jumps directly to Server tab
    topbarStatus.click();
    assert.equal(dockExport.getAttribute('aria-pressed'), 'false');
    assert.equal(app.isSidebarOpen(), true);
    assert.equal(app.getStudioTab(), 'ai');
    assert.equal(dockAi.classList.contains('is-active'), true);
    assert.equal(headerTitle.textContent, 'Server');

    // Attempting to select removed 'all' / 'render' / 'storage' tabs is ignored cleanly
    for (const removedTab of ['all', 'render', 'storage']) {
      app.setStudioTab(removedTab);
      assert.equal(app.getStudioTab(), 'ai');
      assert.equal(headerTitle.textContent, 'Server');
    }

    // All extension mount slots remain mounted in DOM
    for (const slotId of ['layers-panel-slot', 'palette-panel-slot', 'generation-panel-slot', 'reference-panel-slot', 'export-panel-slot']) {
      const slot = doc.getElementById(slotId);
      assert.ok(slot && slot.children.length > 0, `#${slotId} remains mounted across tab switches`);
    }

    // Adding a layer updates live dock badge
    assert.equal(dockLayersBadge.classList.contains('is-hidden'), true);
    app.engine.addLayer();
    assert.equal(dockLayersBadge.textContent, '2');
    assert.equal(dockLayersBadge.classList.contains('is-hidden'), false);

    // Only the active tool is highlighted on the rail, including selection tools.
    const railToolIds = doc.querySelector('.tool-rail').querySelectorAll('.tool-btn').map((btn) => btn.id);
    assert.deepEqual(railToolIds, [
      'tool-brush',
      'tool-eraser',
      'tool-fill',
      'tool-eyedropper',
      'tool-shape',
      'tool-blur',
      'tool-liquify',
      'tool-move',
      'tool-rect-select',
      'tool-lasso',
      'btn-place-image',
    ]);
    for (const [key, tool] of [['m', 'rect-select'], ['l', 'lasso'], ['g', 'fill'], ['i', 'eyedropper'], ['v', 'move'], ['b', 'brush']]) {
      win.dispatchKeyDown({ key });
      assert.equal(app.lassoTool.isActive(), key === 'm' || key === 'l');
      const active = doc.querySelectorAll('.tool-btn').filter((btn) => btn.classList.contains('is-active'));
      assert.deepEqual(active.map((btn) => btn.id), [`tool-${tool}`]);
    }
  });
});

test('CSS defines studio tab filtering, omits removed panel-hide rules, and maintains overlay z-index hierarchy', () => {
  const css = readText(STYLES_CSS_PATH);

  // Removed Hide All Panels / Restore UI Pill rules are absent
  assert.doesNotMatch(css, /\.app-shell\.is-ui-hidden/);
  assert.doesNotMatch(css, /\.restore-ui-pill/);
  assert.doesNotMatch(css, /\.status-tab-hint/);

  // Studio tab filtering rules exist for all specialized tabs, and Layers is excluded from essentials
  for (const tab of ['essentials', 'layers', 'ai', 'reference', 'export']) {
    assert.match(css, new RegExp(`#inspector-sidebar\\[data-studio-tab="${tab}"\\]`));
  }
  assert.match(css, /#inspector-sidebar\[data-studio-tab="essentials"\]\s+#layers-panel-slot/);

  // z-index layering: diagnostics (40) < project-menu (60) < ui-tooltip (70)
  const zDiag = Number((css.match(/\.diagnostics-panel\s*\{[\s\S]*?z-index:\s*(\d+)/) || [])[1]);
  const zTooltip = Number((css.match(/\.ui-tooltip\s*\{[\s\S]*?z-index:\s*(\d+)/) || [])[1]);
  assert.ok(zDiag > 0 && zTooltip > zDiag, `Expected z-index order diag(${zDiag}) < tooltip(${zTooltip})`);
});

test('White studio theme, Antigravity font stack (Google Sans Flex / Code), and 100% English UI', async () => {
  const html = readText(INDEX_HTML_PATH);
  const css = readText(STYLES_CSS_PATH);
  const engineJs = readText(path.join(REPO_ROOT, 'web', 'src', 'canvas', 'engine.js'));

  // 1. HTML language & Google Sans Flex + Google Sans Code font links
  assert.match(html, /<html\s+lang="en"/);
  assert.match(html, /Google\+Sans\+Flex/);
  assert.match(html, /Google\+Sans\+Code/);

  // 2. White studio theme CSS tokens & light canvas surround
  assert.match(css, /--bg-surface:\s*#ffffff\b/i);
  assert.match(css, /--bg-app:\s*#f6f7f9\b/i);
  assert.match(css, /--text:\s*#111827\b/i);
  assert.match(css, /--font-sans:\s*"Google Sans Flex"/);
  assert.match(css, /--font-mono:\s*"Google Sans Code"/);
  assert.match(engineJs, /ctx\.fillStyle\s*=\s*'#eceef2'/);

  // 3. Zero Japanese characters in HTML or rendered DOM UI text/tooltips
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
  assert.equal(jpRe.test(html), false, 'web/index.html must be 100% English');

  await withMockStudioApp({ width: 1440, height: 900 }, async ({ doc }) => {
    const allWithTooltips = doc.querySelectorAll('[data-tooltip-title]');
    assert.ok(allWithTooltips.length >= 25, 'Expected >= 25 tooltip controls');
    for (const el of allWithTooltips) {
      const t = el.getAttribute('data-tooltip-title') || '';
      const d = el.getAttribute('data-tooltip-desc') || '';
      assert.equal(jpRe.test(t), false, `Non-English tooltip title on #${el.id}: ${t}`);
      assert.equal(jpRe.test(d), false, `Non-English tooltip desc on #${el.id}: ${d}`);
    }
    assert.equal(jpRe.test(doc.body.textContent), false, 'Rendered UI DOM must contain zero Japanese characters');
  });
});

test('The studio and help page share the gear mark and load the app icons', () => {
  const web = path.dirname(INDEX_HTML_PATH);
  const studio = readText(INDEX_HTML_PATH);
  const help = readText(path.join(web, 'help.html'));
  const brand = buildMockDocumentFromHtml(studio).querySelector('.topbar-brand');
  const logo = brand.querySelector('img');
  assert.equal(logo.getAttribute('alt'), 'AssetInk');
  assert.equal(brand.querySelector('.brand-name'), null);
  assert.equal(logo.getAttribute('src'), './assets/assetink-gear.svg');
  assert.ok(fs.existsSync(path.join(web, logo.getAttribute('src'))));
  const helpLink = buildMockDocumentFromHtml(help).querySelector('.help-brand');
  assert.equal(helpLink.querySelector('img').getAttribute('src'), logo.getAttribute('src'));

  for (const html of [studio, help]) {
    for (const rel of ['icon', 'apple-touch-icon', 'manifest']) {
      const href = html.match(new RegExp('<link rel="' + rel + '"[^>]*href="([^"]+)"'))?.[1];
      assert.ok(href && fs.existsSync(path.join(web, href)), 'Missing resource for ' + rel);
    }
  }
  const manifest = JSON.parse(readText(path.join(web, 'manifest.webmanifest')));
  assert.equal(manifest.name, 'AssetInk');
  for (const icon of manifest.icons) {
    const png = fs.readFileSync(path.join(web, icon.src));
    assert.equal(icon.sizes, png.readUInt32BE(16) + 'x' + png.readUInt32BE(20));
  }
});

test('Circular ? help button links to English white-theme web/help.html and panels omit verbose hint copy', async () => {
  const helpHtmlPath = path.join(REPO_ROOT, 'web', 'help.html');
  assert.equal(fs.existsSync(helpHtmlPath), true, 'web/help.html must exist');

  const helpHtml = readText(helpHtmlPath);
  const css = readText(STYLES_CSS_PATH);
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;

  // Help page matches white theme, AGY fonts, English copy, back link, and houses moved explanations
  assert.match(helpHtml, /<html\s+lang="en"/);
  assert.ok(helpHtml.includes('<title>Help</title>'));
  assert.ok(helpHtml.includes('<h1>Help</h1>'));
  assert.match(helpHtml, /Google\+Sans\+Flex/);
  assert.match(helpHtml, /Google\+Sans\+Code/);
  assert.match(helpHtml, /--bg-surface:\s*#ffffff\b/i);
  assert.match(helpHtml, /href="\.\/index\.html"/);
  assert.equal(jpRe.test(helpHtml), false, 'web/help.html must be 100% English');
  for (const topic of ['Move / Transform', 'Eraser', 'Paint Bucket', 'Rectangular Marquee', 'Palette Tab', 'Server Tab', 'Global Prompt Tab', 'Style Reference', 'Alt+Backspace', 'Delete', 'Ctrl+D', 'Pen Pressure Size', 'Renaming a material', 'Works Offline', '.assetink.json', 'Export Studio Tab', 'Original', 'Individual Layers', 'ZIP archive']) {
    assert.ok(helpHtml.includes(topic), `web/help.html must document "${topic}"`);
  }
  assert.equal(helpHtml.includes('Canvas Focus Mode'), false, 'web/help.html must not document removed Canvas Focus Mode');
  assert.equal(helpHtml.includes('Shift+Tab'), false, 'web/help.html must not document removed Shift+Tab toggle');
  assert.equal(helpHtml.includes('AI Generate &amp; Server'), false, 'web/help.html must not contain stale AI Generate & Server tab name');

  // Circular help button CSS uses 999px radius
  assert.match(css, /\.btn-help-circle\s*\{[\s\S]*?border-radius:\s*999px/);

  // Mounted studio app has circular #btn-help opening ./help.html in new tab, and omits verbose panel hints
  await withMockStudioApp({ width: 1440, height: 900 }, async ({ app, doc }) => {
    const helpBtn = doc.getElementById('btn-help');
    assert.ok(helpBtn, 'Circular help link #btn-help must exist');
    assert.equal(helpBtn.tagName, 'A');
    assert.equal(helpBtn.getAttribute('aria-label'), 'Help');
    assert.equal(helpBtn.classList.contains('btn-help-circle'), true);
    assert.equal(helpBtn.getAttribute('href'), './help.html');
    assert.equal(helpBtn.getAttribute('target'), '_blank');
    assert.match(helpBtn.getAttribute('rel') || '', /noopener/);
    assert.ok(helpBtn.querySelector('svg'), '#btn-help renders an SVG question mark');

    // Hovering #btn-help displays tooltip
    helpBtn._rect = { left: 1380, top: 6, width: 30, height: 30, right: 1410, bottom: 36 };
    helpBtn.dispatchEvent({ type: 'pointerover', target: helpBtn, bubbles: true });
    assert.equal(app.tooltip.isVisible(), true);
    assert.equal(doc.getElementById('ui-tooltip-title').textContent, 'Help');
    assert.ok(doc.getElementById('ui-tooltip-desc').classList.contains('is-hidden'));

    // Verbose prose paragraphs removed from main studio UI
    const bodyText = doc.body.textContent;
    assert.equal(doc.getElementById('editor-pause-hint'), null, '#editor-pause-hint removed');
    for (const verbose of [
      'Eraser always clears pixels to full transparency',
      'Never embed credentials or tokens in the URL',
      'You can keep drawing, erasing, and undoing while offline',
      'Works offline. Unconfirmed previews',
      'Excludes other layers, selection outlines',
      'renaming keeps masks intact',
    ]) {
      assert.equal(bodyText.includes(verbose), false, `Main studio UI must omit verbose copy: "${verbose}"`);
    }
  });
});

// =============================================================================
// 6. Issues #80 & #91: Global Prompt Tab (Global Style Prompts + Style Reference) & Slimmed Server Tab
// =============================================================================

test('Server keeps everyday controls visible and folds developer tools below the generation settings', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const server = doc.getElementById('editor-connection-panel');
    const developer = doc.getElementById('editor-developer-tools');
    assert.equal(server.children.at(-1), developer);
    assert.equal(developer.querySelector('summary').textContent, 'Developer Tools');
    for (const id of [
      'editor-epoch-badge', 'editor-btn-refresh-health', 'editor-server-mgmt', 'editor-server-info-details',
      'editor-select-preview-mode', 'editor-autopreview-status', 'editor-btn-autopreview-tick',
      'editor-metrics-details', 'editor-active-jobs', 'editor-gen-strength-steps', 'editor-test-details',
    ]) {
      assert.ok(developer.querySelector('#' + id), id);
    }
    const connect = doc.getElementById('editor-btn-connect');
    assert.equal(connect.closest('details'), null);
    app.editor.panels.onStudioAvailable();
    assert.equal(developer.querySelector('#editor-btn-connect'), connect);
    assert.ok(developer.querySelector('#editor-server-select'));
    for (const id of ['editor-input-gen-strength', 'editor-error-connection', 'editor-error-generation']) {
      assert.equal(doc.getElementById(id).closest('details'), null, id);
    }
    for (const detailsId of [
      'editor-advanced-settings',
      'editor-developer-tools',
      'editor-server-info-details',
      'editor-server-mgmt',
      'editor-test-details',
      'editor-metrics-details',
    ]) {
      const det = doc.getElementById(detailsId);
      assert.ok(det && det.tagName === 'DETAILS', `#${detailsId} must be a <details> disclosure`);
      assert.equal(det.open, false, `#${detailsId} must start collapsed in Server`);
    }
    assert.ok(doc.getElementById('editor-server-info-details').querySelector('#editor-server-info'));
    assert.ok(doc.getElementById('editor-test-details').querySelector('#editor-btn-test-send'));
    assert.ok(doc.getElementById('editor-test-details').querySelector('#editor-preview-card'));
  });
});

test('Global Prompt tab mounts #global-prompt-panel above #editor-ref-panel with dropzone, syncs #dock-ref-dot, and keeps the reference image out of Server', async () => {
  const savedFileReader = globalThis.FileReader;
  const savedImage = globalThis.Image;

  globalThis.FileReader = class MockFileReader {
    readAsDataURL(file) {
      this.result = `data:${file.type || 'image/png'};base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==`;
      if (typeof this.onload === 'function') this.onload();
    }
  };
  globalThis.Image = class MockImage {
    set src(val) {
      this._src = val;
      this.naturalWidth = 64;
      this.naturalHeight = 64;
      this.width = 64;
      this.height = 64;
      if (typeof this.onload === 'function') this.onload();
    }
    get src() {
      return this._src;
    }
  };

  try {
    await withMockStudioApp({ width: 1440, height: 900 }, async ({ app, doc }) => {
      const genSlot = doc.getElementById('generation-panel-slot');
      const refSlot = doc.getElementById('reference-panel-slot');
      const paletteSlot = doc.getElementById('palette-panel-slot');
      const globalPromptPanel = doc.getElementById('global-prompt-panel');
      const refPanel = doc.getElementById('editor-ref-panel');
      const dropzone = doc.getElementById('editor-ref-dropzone');
      const dockRefDot = doc.getElementById('dock-ref-dot');
      const btnRefClear = doc.getElementById('editor-btn-ref-clear');

      // Global Style Prompts + Style Reference live in #reference-panel-slot in that exact order,
      // NOT inside #palette-panel-slot or #generation-panel-slot
      assert.ok(globalPromptPanel, '#global-prompt-panel must exist');
      assert.ok(refPanel, '#editor-ref-panel must exist');
      assert.equal(paletteSlot.querySelector('#global-prompt-panel'), null, 'Global Style Prompts moved out of Palette');
      assert.ok(refSlot.querySelector('#global-prompt-panel'), '#global-prompt-panel must be mounted inside #reference-panel-slot');
      assert.ok(refSlot.querySelector('#editor-ref-panel'), '#editor-ref-panel must be mounted inside #reference-panel-slot');
      assert.ok(
        refSlot.children.indexOf(globalPromptPanel) < refSlot.children.indexOf(refPanel),
        'Global Style Prompts must appear BEFORE Style Reference in Global Prompt tab'
      );
      assert.equal(genSlot.querySelector('#editor-ref-section'), null, 'Reference section moved out of Server tab');

      // Drag-and-drop onto #editor-ref-dropzone highlights border, loads PNG into paletteStore, and lights up #dock-ref-dot
      assert.ok(dropzone, '#editor-ref-dropzone must exist');
      assert.equal(dockRefDot.classList.contains('is-hidden'), true, '#dock-ref-dot hidden when no reference image');

      const dragOverEv = { type: 'dragover', dataTransfer: { dropEffect: '' }, bubbles: true };
      dropzone.dispatchEvent(dragOverEv);
      assert.equal(dropzone.classList.contains('is-dragover'), true);
      assert.equal(dragOverEv.dataTransfer.dropEffect, 'copy');

      dropzone.dispatchEvent({ type: 'dragleave', bubbles: true });
      assert.equal(dropzone.classList.contains('is-dragover'), false);

      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'style.png', type: 'image/png' }] },
        bubbles: true,
      });
      assert.equal(dropzone.classList.contains('is-dragover'), false);
      assert.ok(app.paletteStore.referenceImage && app.paletteStore.referenceImage.image_png_base64, 'Dropped PNG stored in paletteStore.referenceImage');
      assert.equal(dockRefDot.classList.contains('is-hidden'), false, '#dock-ref-dot lights up when reference image is active');
      assert.equal(btnRefClear.disabled, false);

      // Clearing reference image hides #dock-ref-dot again
      btnRefClear.click();
      assert.equal(app.paletteStore.referenceImage, null);
      assert.equal(dockRefDot.classList.contains('is-hidden'), true);
      assert.equal(btnRefClear.disabled, true);
    });
  } finally {
    if (savedFileReader === undefined) delete globalThis.FileReader;
    else globalThis.FileReader = savedFileReader;
    if (savedImage === undefined) delete globalThis.Image;
    else globalThis.Image = savedImage;
  }
});

test('Topbar GPU idle badge shows Connected without (gpu) while preserving test, offline, busy, and error states (#360)', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const manager = app.connectionManager;
    const pill = doc.getElementById('editor-topbar-status');
    const text = doc.getElementById('editor-topbar-status-text');

    assert.equal(text.textContent, 'Offline');
    assert.ok(pill.classList.contains('is-disconnected'));

    manager.connectionState = 'error';
    manager._emitState();
    assert.equal(text.textContent, 'Connection Error');
    assert.ok(pill.classList.contains('is-error'));

    manager.connectionState = 'connected';
    manager.serverStatus = 'error';
    manager.health = { status: 'error', server_kind: 'gpu', gpu: { available: true } };
    manager._emitState();
    assert.equal(text.textContent, 'Server Error');
    assert.ok(pill.classList.contains('is-error'));

    manager.serverStatus = 'ready';
    manager.health = { status: 'ready', server_kind: 'gpu', gpu: { available: true } };
    manager._emitState();
    assert.equal(text.textContent, 'Connected');
    assert.ok(pill.classList.contains('is-ready'));

    manager._activeJobs.set('job-1', { requestId: 'job-1', state: 'running' });
    manager._emitState();
    assert.equal(text.textContent, 'Generating (1)');
    assert.ok(pill.classList.contains('is-busy'));

    manager._activeJobs.clear();
    manager.serverStatus = 'busy';
    manager._emitState();
    assert.equal(text.textContent, 'Connected · Busy');
    assert.ok(pill.classList.contains('is-busy'));

    manager.serverStatus = 'ready';
    manager.health = { status: 'ready', server_kind: 'mock', gpu: { available: false } };
    manager._emitState();
    assert.equal(text.textContent, 'No AI (Test)');
    assert.ok(pill.classList.contains('is-test'));

    manager.serverStatus = 'busy';
    manager._emitState();
    assert.equal(text.textContent, 'No AI · Busy');
    assert.ok(pill.classList.contains('is-busy'));
  });
});

test('Regenerate stays disabled, static, and dimmed while busy and restores enabled state on completion, cancel, or error (#360)', async () => {
  const css = fs.readFileSync(path.join(REPO_ROOT, 'web/styles.css'), 'utf8');
  assert.equal(css.includes('#btn-regenerate[aria-busy="true"]'), false, 'no blue/opacity override while busy');
  assert.equal(css.includes('regenerate-spin'), false, 'no spin animation keyframes or rule');
  assert.match(css, /\.btn:disabled\s*\{[^}]*opacity:\s*0\.4/);

  await withMockStudioApp({}, async ({ app, doc }) => {
    const { engine, connectionManager: manager, manualFinish } = app;
    const button = doc.getElementById('btn-regenerate');
    manager.connectionState = 'connected';
    manager.isGeneratable = () => true;
    manager.capabilities = { modes: { finish: { supported: true } } };
    manager._emitState();

    const { layer } = engine.addLayer({ autoPreviewEnabled: true });
    engine.applyLayerPreview(layer.id, layer.editRevision, layer.drawingCanvas, { requestId: 'init' });
    assert.equal(button.disabled, false);
    assert.equal(button.getAttribute('aria-busy'), null);

    let finish;
    let calls = 0;
    manualFinish.generateFinish = () => new Promise((resolve, reject) => {
      calls += 1;
      finish = { resolve, reject };
    });

    for (const outcome of [
      () => finish.resolve({ status: 'ready', requestId: 'ok', previewCanvas: layer.drawingCanvas }),
      () => finish.resolve({ status: 'cancelled' }),
      () => finish.resolve({ status: 'error' }),
      () => finish.reject(new Error('network fail')),
    ]) {
      button.click();
      assert.equal(button.disabled, true);
      assert.equal(button.getAttribute('aria-busy'), 'true');
      button.click();
      assert.equal(calls, 1, 'duplicate taps ignored while regenerating');
      calls = 0;
      outcome();
      await new Promise(resolve => setImmediate(resolve));
      assert.equal(button.disabled, false);
      assert.equal(button.getAttribute('aria-busy'), null);
    }
  });
});
