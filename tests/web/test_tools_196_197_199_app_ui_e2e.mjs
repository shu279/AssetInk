/**
 * Full UI-to-Engine Integration Tests for Shape (#196), Blur (#197), and Liquify (#199)
 * wired in web/src/app.js against web/index.html and CanvasEngine.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import { TOOLS } from '../../web/src/canvas/engine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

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
  let buf = null;
  let bufW = 0;
  let bufH = 0;
  function ensureBuf() {
    const w = Math.max(1, Math.floor(canvas.width || 1));
    const h = Math.max(1, Math.floor(canvas.height || 1));
    if (!buf || bufW !== w || bufH !== h) {
      buf = new Uint8ClampedArray(w * h * 4);
      bufW = w;
      bufH = h;
    }
    return buf;
  }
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
    clearRect(x = 0, y = 0, w = canvas.width, h = canvas.height) {
      const data = ensureBuf();
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(bufW, Math.ceil(x + w));
      const y1 = Math.min(bufH, Math.ceil(y + h));
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const i = (py * bufW + px) * 4;
          data[i] = data[i + 1] = data[i + 2] = data[i + 3] = 0;
        }
      }
    },
    fillRect(x, y, w, h) {
      const data = ensureBuf();
      const x0 = Math.max(0, Math.floor(x));
      const y0 = Math.max(0, Math.floor(y));
      const x1 = Math.min(bufW, Math.ceil(x + w));
      const y1 = Math.min(bufH, Math.ceil(y + h));
      const a = Math.round(Math.max(0, Math.min(1, this.globalAlpha ?? 1)) * 255);
      for (let py = y0; py < y1; py++) {
        for (let px = x0; px < x1; px++) {
          const i = (py * bufW + px) * 4;
          data[i] = 255;
          data[i + 1] = 255;
          data[i + 2] = 255;
          data[i + 3] = a;
        }
      }
    },
    strokeRect: noop,
    beginPath: noop,
    closePath: noop,
    moveTo: noop,
    lineTo: noop,
    rect: noop,
    arc: noop,
    ellipse: noop,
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
    getImageData(sx = 0, sy = 0, w, h) {
      const data = ensureBuf();
      const width = Math.max(1, Math.floor(w || bufW));
      const height = Math.max(1, Math.floor(h || bufH));
      const out = new Uint8ClampedArray(width * height * 4);
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      for (let py = 0; py < height; py++) {
        const iy = y0 + py;
        if (iy < 0 || iy >= bufH) continue;
        for (let px = 0; px < width; px++) {
          const ix = x0 + px;
          if (ix < 0 || ix >= bufW) continue;
          const si = (iy * bufW + ix) * 4;
          const di = (py * width + px) * 4;
          out[di] = data[si];
          out[di + 1] = data[si + 1];
          out[di + 2] = data[si + 2];
          out[di + 3] = data[si + 3];
        }
      }
      return { width, height, data: out };
    },
    putImageData(imgData, dx = 0, dy = 0) {
      if (!imgData || !imgData.data) return;
      const data = ensureBuf();
      const x0 = Math.floor(dx);
      const y0 = Math.floor(dy);
      for (let py = 0; py < imgData.height; py++) {
        const iy = y0 + py;
        if (iy < 0 || iy >= bufH) continue;
        for (let px = 0; px < imgData.width; px++) {
          const ix = x0 + px;
          if (ix < 0 || ix >= bufW) continue;
          const si = (py * imgData.width + px) * 4;
          const di = (iy * bufW + ix) * 4;
          data[di] = imgData.data[si];
          data[di + 1] = imgData.data[si + 1];
          data[di + 2] = imgData.data[si + 2];
          data[di + 3] = imgData.data[si + 3];
        }
      }
    },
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
      setProperty(name, value) {
        this[name] = String(value);
      },
      getPropertyValue(name) {
        return this[name] ?? '';
      },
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

  click() {
    this.dispatchEvent({ type: 'click' });
  }

  focus() {
    if (this.ownerDocument) {
      this.ownerDocument.activeElement = this;
    }
  }

  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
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
    const visit = (node) => {
      for (const c of node.children) {
        if (matchesSimpleSelector(c, selector)) out.push(c);
        visit(c);
      }
    };
    visit(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }

  getBoundingClientRect() {
    if (this._rectProvider) return this._rectProvider();
    return { ...this._rect };
  }

  getContext(type) {
    if (type !== '2d') return null;
    if (!this._ctx2d) this._ctx2d = createFake2dContext(this);
    return this._ctx2d;
  }

  setPointerCapture() {}
  releasePointerCapture() {}
  toDataURL() {
    return 'data:image/png;base64,';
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

async function withMockApp(fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const winListeners = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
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
  const displayCanvas = doc.getElementById('display-canvas');
  const viewportRect = { left: 48, top: 40, width: 904, height: 734, right: 952, bottom: 774 };
  viewportEl._rectProvider = () => viewportRect;
  displayCanvas._rectProvider = () => viewportRect;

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

  const app = createAssetInkApp(doc, { initialView: 'editor' });
  try {
    await fn({ app, doc, win, displayCanvas });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function setRangeValue(el, val) {
  el.value = String(val);
  el.dispatchEvent({ type: 'input' });
}

function setNumValue(el, val) {
  el.value = String(val);
  el.dispatchEvent({ type: 'change' });
}

function tapCanvas(displayCanvas, engine, cx, cy, pointerId = 1, pointerType = 'mouse') {
  const vp = engine.viewport;
  const rect = displayCanvas.getBoundingClientRect();
  const clientX = rect.left + vp.panX + cx * vp.zoom;
  const clientY = rect.top + vp.panY + cy * vp.zoom;
  const base = {
    pointerId,
    pointerType,
    isPrimary: true,
    button: 0,
    clientX,
    clientY,
    pressure: 0.5,
  };
  displayCanvas.dispatchEvent({ ...base, type: 'pointerdown', buttons: 1 });
  displayCanvas.dispatchEvent({ ...base, type: 'pointerup', buttons: 0 });
}

test('Tool rail clicks & U/R/W shortcuts activate Shape/Blur/Liquify, sync .is-active & aria-pressed, and toggle contextual options with zero topbar clutter', async () => {
  await withMockApp(async ({ app, doc, win }) => {
    const { engine } = app;
    const btnBrush = doc.getElementById('tool-brush');
    const btnShape = doc.getElementById('tool-shape');
    const btnBlur = doc.getElementById('tool-blur');
    const btnLiquify = doc.getElementById('tool-liquify');
    const shapeOpts = doc.getElementById('shape-tool-options');
    const blurOpts = doc.getElementById('blur-tool-options');
    const liquifyOpts = doc.getElementById('liquify-tool-options');
    const topbarExt = doc.getElementById('topbar-ext-slot');
    const topbarTransform = doc.getElementById('topbar-transform-actions');

    // Initial state: Brush active, all contextual sections hidden
    assert.equal(engine.getState().tool, TOOLS.BRUSH);
    assert.equal(btnBrush.classList.contains('is-active'), true);
    assert.equal(btnBrush.getAttribute('aria-pressed'), 'true');
    assert.equal(btnShape.getAttribute('aria-pressed'), 'false');
    assert.equal(shapeOpts.classList.contains('is-hidden'), true);
    assert.equal(blurOpts.classList.contains('is-hidden'), true);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), true);

    const topbarExtCount = topbarExt.children.length;

    // Click #tool-shape -> activates Shape and opens #shape-type-flyout beside the tool rail
    const shapeFlyout = doc.getElementById('shape-type-flyout');
    assert.ok(shapeFlyout, '#shape-type-flyout must exist');
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true);
    btnShape.click();
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(btnShape.classList.contains('is-active'), true);
    assert.equal(btnShape.getAttribute('aria-pressed'), 'true');
    assert.equal(btnShape.getAttribute('aria-expanded'), 'true');
    assert.equal(shapeFlyout.classList.contains('is-hidden'), false);
    assert.equal(btnBrush.classList.contains('is-active'), false);
    assert.equal(btnBrush.getAttribute('aria-pressed'), 'false');
    assert.equal(shapeOpts.classList.contains('is-hidden'), false);
    assert.equal(blurOpts.classList.contains('is-hidden'), true);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), true);
    assert.equal(topbarExt.children.length, topbarExtCount);
    assert.equal(topbarTransform.classList.contains('is-hidden'), true);

    // Clicking #tool-shape again toggles the flyout closed and back open while staying on Shape
    btnShape.click();
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true);
    assert.equal(btnShape.getAttribute('aria-expanded'), 'false');
    btnShape.click();
    assert.equal(shapeFlyout.classList.contains('is-hidden'), false);

    // Click #tool-blur -> closes #shape-type-flyout automatically
    btnBlur.click();
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true);
    assert.equal(btnShape.getAttribute('aria-expanded'), 'false');
    assert.equal(engine.getState().tool, TOOLS.BLUR);
    assert.equal(btnBlur.classList.contains('is-active'), true);
    assert.equal(btnBlur.getAttribute('aria-pressed'), 'true');
    assert.equal(btnShape.classList.contains('is-active'), false);
    assert.equal(btnShape.getAttribute('aria-pressed'), 'false');
    assert.equal(shapeOpts.classList.contains('is-hidden'), true);
    assert.equal(blurOpts.classList.contains('is-hidden'), false);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), true);

    // Click #tool-liquify
    btnLiquify.click();
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
    assert.equal(btnLiquify.classList.contains('is-active'), true);
    assert.equal(btnLiquify.getAttribute('aria-pressed'), 'true');
    assert.equal(btnBlur.classList.contains('is-active'), false);
    assert.equal(shapeOpts.classList.contains('is-hidden'), true);
    assert.equal(blurOpts.classList.contains('is-hidden'), true);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), false);

    // Keyboard shortcuts: u / r / w
    win.dispatchKeyDown({ key: 'u' });
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(shapeOpts.classList.contains('is-hidden'), false);

    win.dispatchKeyDown({ key: 'r' });
    assert.equal(engine.getState().tool, TOOLS.BLUR);
    assert.equal(blurOpts.classList.contains('is-hidden'), false);

    win.dispatchKeyDown({ key: 'w' });
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
    assert.equal(liquifyOpts.classList.contains('is-hidden'), false);

    // Text input focus blocks U/R/W shortcuts
    const sizeNum = doc.getElementById('input-size-num');
    sizeNum.focus();
    win.dispatchKeyDown({ key: 'u' });
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
    sizeNum.blur();

    // Modifier keys block U/R/W shortcuts
    win.dispatchKeyDown({ key: 'u', ctrlKey: true });
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
    win.dispatchKeyDown({ key: 'r', altKey: true });
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
  });
});

test('Shape, Blur, and Liquify Palette options sync bidirectionally with CanvasEngine and remember settings across tool switches', async () => {
  await withMockApp(async ({ app, doc, win }) => {
    const { engine } = app;

    // 1. Shape options & conditional #shape-stroke-options + #shape-type-flyout selection/dismissal
    const btnShape = doc.getElementById('tool-shape');
    const shapeFlyout = doc.getElementById('shape-type-flyout');
    const appEl = doc.getElementById('app');
    const workspace = doc.querySelector('.workspace');
    const toolRail = doc.querySelector('.tool-rail');
    workspace._rectProvider = () => ({ left: 0, top: 0, width: 1069, height: 744, right: 1069, bottom: 744 });
    toolRail._rectProvider = () => ({ left: 9, top: 177, width: 46, height: 390, right: 55, bottom: 567 });
    btnShape._rectProvider = () => ({ left: 14, top: 299, width: 34, height: 34, right: 48, bottom: 333 });
    shapeFlyout._rectProvider = () => ({ left: 63, top: 294, width: 120, height: 44, right: 183, bottom: 338 });

    btnShape.click();
    assert.equal(shapeFlyout.classList.contains('is-hidden'), false);
    assert.equal(appEl.style.getPropertyValue('--shape-flyout-left'), '63px');
    assert.equal(appEl.style.getPropertyValue('--shape-flyout-top'), '294px');

    const btnRect = doc.getElementById('shape-type-rect');
    const btnEllipse = doc.getElementById('shape-type-ellipse');
    const btnPolygon = doc.getElementById('shape-type-polygon');
    const btnFill = doc.getElementById('shape-mode-fill');
    const btnFillStroke = doc.getElementById('shape-mode-fill-stroke');
    const btnStroke = doc.getElementById('shape-mode-stroke');
    const strokeOpts = doc.getElementById('shape-stroke-options');
    const strokeWidthRange = doc.getElementById('input-shape-stroke-width');
    const strokeWidthNum = doc.getElementById('input-shape-stroke-width-num');
    const strokeColor = doc.getElementById('input-shape-stroke-color');

    assert.equal(btnRect.getAttribute('aria-pressed'), 'true');
    assert.equal(btnRect.classList.contains('is-active'), true);
    assert.equal(btnFill.getAttribute('aria-pressed'), 'true');
    assert.equal(strokeOpts.classList.contains('is-hidden'), true);

    btnEllipse.click();
    assert.equal(engine.getState().shapeType, 'ellipse');
    assert.equal(btnEllipse.getAttribute('aria-pressed'), 'true');
    assert.equal(btnEllipse.classList.contains('is-active'), true);
    assert.equal(btnRect.getAttribute('aria-pressed'), 'false');
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true, 'Picking a shape icon closes the flyout');

    // Reopen flyout -> Escape closes it cleanly; reopen again -> outside canvas pointerdown closes it
    btnShape.click();
    assert.equal(shapeFlyout.classList.contains('is-hidden'), false);
    win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true);

    btnShape.click();
    assert.equal(shapeFlyout.classList.contains('is-hidden'), false);
    doc.getElementById('display-canvas').dispatchEvent({ type: 'pointerdown', bubbles: true });
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true, 'Pointerdown on canvas dismisses flyout');

    btnShape.click();
    btnPolygon.click();
    assert.equal(engine.getState().shapeType, 'polygon');
    assert.equal(btnPolygon.getAttribute('aria-pressed'), 'true');
    assert.equal(shapeFlyout.classList.contains('is-hidden'), true);

    btnFillStroke.click();
    assert.equal(engine.getState().shapePaintMode, 'fill_stroke');
    assert.equal(btnFillStroke.getAttribute('aria-pressed'), 'true');
    assert.equal(strokeOpts.classList.contains('is-hidden'), false);

    btnStroke.click();
    assert.equal(engine.getState().shapePaintMode, 'stroke');
    assert.equal(btnStroke.getAttribute('aria-pressed'), 'true');
    assert.equal(strokeOpts.classList.contains('is-hidden'), false);

    btnFill.click();
    assert.equal(strokeOpts.classList.contains('is-hidden'), true);

    btnFillStroke.click();
    assert.equal(strokeOpts.classList.contains('is-hidden'), false);

    setRangeValue(strokeWidthRange, 14);
    assert.equal(engine.getState().shapeStrokeWidth, 14);
    assert.equal(strokeWidthNum.value, '14');

    setNumValue(strokeWidthNum, 22);
    assert.equal(engine.getState().shapeStrokeWidth, 22);
    assert.equal(strokeWidthRange.value, '22');

    strokeColor.value = '#22c55e';
    strokeColor.dispatchEvent({ type: 'input' });
    assert.equal(engine.getState().shapeStrokeColor, '#22c55e');

    // 2. Blur options (shares Brush Size #input-size / [ ] shortcuts, plus Blur Strength 5..100% <-> 0.05..1.0)
    win.dispatchKeyDown({ key: 'r' });
    const sizeRange = doc.getElementById('input-size');
    const sizeNum = doc.getElementById('input-size-num');
    const blurStrRange = doc.getElementById('input-blur-strength');
    const blurStrNum = doc.getElementById('input-blur-strength-num');
    assert.equal(doc.getElementById('input-blur-size'), null);
    assert.equal(doc.getElementById('input-liquify-size'), null);

    setRangeValue(sizeRange, 72);
    assert.equal(engine.getState().brushSize, 72);
    assert.equal(engine.getState().blurSize, 72);
    assert.equal(engine.getState().liquifySize, 72);
    assert.equal(sizeNum.value, '72');

    setNumValue(sizeNum, 96);
    assert.equal(engine.getState().brushSize, 96);
    assert.equal(engine.getState().blurSize, 96);
    assert.equal(engine.getState().liquifySize, 96);
    assert.equal(sizeRange.value, '96');

    win.dispatchKeyDown({ key: ']' });
    assert.equal(engine.getState().brushSize, 98);
    assert.equal(engine.getState().blurSize, 98);
    assert.equal(engine.getState().liquifySize, 98);
    win.dispatchKeyDown({ key: '[' });
    assert.equal(engine.getState().brushSize, 96);
    assert.equal(engine.getState().blurSize, 96);
    assert.equal(engine.getState().liquifySize, 96);

    setRangeValue(blurStrRange, 80);
    assert.ok(Math.abs(engine.getState().blurStrength - 0.8) < 1e-6);
    assert.equal(blurStrNum.value, '80');

    setNumValue(blurStrNum, 45);
    assert.ok(Math.abs(engine.getState().blurStrength - 0.45) < 1e-6);
    assert.equal(blurStrRange.value, '45');

    // 3. Liquify options (shares Brush Size #input-size, plus Liquify Strength 5..100% <-> 0.05..1.0)
    win.dispatchKeyDown({ key: 'w' });
    const liqStrRange = doc.getElementById('input-liquify-strength');
    const liqStrNum = doc.getElementById('input-liquify-strength-num');

    setRangeValue(sizeRange, 88);
    assert.equal(engine.getState().brushSize, 88);
    assert.equal(engine.getState().blurSize, 88);
    assert.equal(engine.getState().liquifySize, 88);
    assert.equal(sizeNum.value, '88');

    setNumValue(sizeNum, 120);
    assert.equal(engine.getState().brushSize, 120);
    assert.equal(engine.getState().blurSize, 120);
    assert.equal(engine.getState().liquifySize, 120);
    assert.equal(sizeRange.value, '120');

    setRangeValue(liqStrRange, 75);
    assert.ok(Math.abs(engine.getState().liquifyStrength - 0.75) < 1e-6);
    assert.equal(liqStrNum.value, '75');

    setNumValue(liqStrNum, 30);
    assert.ok(Math.abs(engine.getState().liquifyStrength - 0.3) < 1e-6);
    assert.equal(liqStrRange.value, '30');

    // 4. Switch away to Brush, Eraser, Lasso and return -> shared size & tool strengths remembered
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.getState().tool, TOOLS.BRUSH);
    assert.equal(engine.getState().brushSize, 120);
    win.dispatchKeyDown({ key: 'e' });
    assert.equal(engine.getState().tool, TOOLS.ERASER);
    win.dispatchKeyDown({ key: 'l' });
    assert.equal(app.lassoTool.isActive(), true);

    win.dispatchKeyDown({ key: 'u' });
    assert.equal(app.lassoTool.isActive(), false);
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(engine.getState().shapeType, 'polygon');
    assert.equal(engine.getState().shapePaintMode, 'fill_stroke');
    assert.equal(engine.getState().shapeStrokeWidth, 22);
    assert.equal(engine.getState().shapeStrokeColor, '#22c55e');
    assert.equal(strokeOpts.classList.contains('is-hidden'), false);
    assert.equal(strokeWidthRange.value, '22');

    win.dispatchKeyDown({ key: 'r' });
    assert.equal(engine.getState().blurSize, 120);
    assert.ok(Math.abs(engine.getState().blurStrength - 0.45) < 1e-6);
    assert.equal(sizeRange.value, '120');
    assert.equal(blurStrRange.value, '45');

    win.dispatchKeyDown({ key: 'w' });
    assert.equal(engine.getState().liquifySize, 120);
    assert.ok(Math.abs(engine.getState().liquifyStrength - 0.3) < 1e-6);
    assert.equal(sizeRange.value, '120');
    assert.equal(liqStrRange.value, '30');
  });
});

test('Palette zoom preserves the current tool, polygon draft and selection', async () => {
  await withMockApp(async ({ app, doc, displayCanvas, win }) => {
    const { engine, history, lassoTool } = app;
    const byId = id => doc.getElementById(id);
    const tap = id => byId(id).click();
    tap('tool-shape');
    tap('shape-type-polygon');
    tapCanvas(displayCanvas, engine, 12, 12);
    tap('view-actual');
    assert.equal(engine.viewport.zoom, 1);
    tap('view-in');
    assert.equal(engine.viewport.zoom, 1.25);
    tap('view-out');
    assert.equal(engine.viewport.zoom, 1);
    tap('view-fit');
    assert.equal(byId('btn-view'), null);
    assert.equal(engine.polygonVertexCount, 1);
    tap('btn-polygon-cancel');

    lassoTool.activate('rect');
    lassoTool.setRect({ x: 10, y: 10, width: 12, height: 12 });
    const mask = lassoTool.getRegionMaskCanvas();
    tap('view-in');
    assert.equal(lassoTool.getRegionMaskCanvas(), mask);
    assert.equal(history.undoCount, 0);
    win.dispatchKeyDown({ key: 'b' });
    assert.equal(engine.tool, TOOLS.BRUSH);
    assert.equal(engine.getState().spacePan, false);
    tap('tool-fill');
    assert.equal(byId('fill-area').textContent, 'Fill Selection');
    tap('fill-area');
    assert.equal(history.undoCount, 1);
    lassoTool.clearSelection();
    assert.equal(byId('fill-area').textContent, 'Fill Layer');
    tap('tool-brush');
    assert.equal(byId('fill-area').hidden, true);
  });
});

test('Polygon replaces the preview buttons with cancel and finish only while placing vertices', async () => {
  await withMockApp(async ({ app, doc, displayCanvas }) => {
    const { engine, history } = app;
    const byId = id => doc.getElementById(id);
    const finish = byId('btn-polygon-apply');
    const cancel = byId('btn-polygon-cancel');
    const checkActions = (active, ready) => {
      assert.equal(byId('polygon-actions').hidden, !active);
      assert.equal(byId('btn-rasterize').hidden, active);
      assert.equal(byId('btn-clear-previews').hidden, active);
      assert.equal(byId('btn-regenerate').hidden, active);
      assert.equal(finish.disabled, !ready);
    };
    const tap = (x, y) => tapCanvas(displayCanvas, engine, x, y, 77, 'pen');
    byId('tool-shape').click();
    byId('shape-type-polygon').click();
    const layer = app.layerStore.getActiveLayer();
    app.connectionManager.connectionState = 'connected';
    app.connectionManager._emitState();
    engine.setLayerAutoPreview(layer.id, true);
    engine.applyLayerPreview(layer.id, layer.editRevision, layer.drawingCanvas, { requestId: 'draft' });
    checkActions(false, false);
    assert.equal(byId('btn-rasterize').disabled, false);
    tap(12, 12);
    checkActions(true, false);
    tap(60, 12);
    finish.click();
    assert.equal(engine.polygonVertexCount, 2);
    assert.equal(byId('btn-rasterize').disabled, true);
    cancel.click();
    checkActions(false, false);
    assert.equal(history.undoCount, 0);
    assert.equal(byId('btn-rasterize').disabled, false);

    tap(12, 12);
    tap(60, 12);
    tap(36, 60);
    checkActions(true, true);
    finish.click();
    checkActions(false, false);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(history.undoCount, 1);
    assert.equal(layer.editRevision, 1);
    byId('btn-undo').click();
    assert.equal(history.undoCount, 0);
    tap(12, 12);
    byId('tool-brush').click();
    checkActions(false, false);
  });
});

test('Enter commits active Polygon draft, Escape cancels active Shape draft without clearing Lasso selection, and U/R/W preserve active Lasso selection', async () => {
  await withMockApp(async ({ app, doc, win, displayCanvas }) => {
    const { engine } = app;

    // Create an active Lasso selection via selection controller
    const lasso = app.lassoTool;
    assert.ok(lasso, 'app.lassoTool must exist');
    lasso.activate('rect');
    lasso.setRect({ x: 10, y: 10, width: 60, height: 60 });
    assert.equal(lasso.hasSelection(), true);

    // Switching to U / R / W via keyboard preserves the active selection
    win.dispatchKeyDown({ key: 'u' });
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(lasso.isActive(), false);
    assert.equal(lasso.hasSelection(), true);

    win.dispatchKeyDown({ key: 'r' });
    assert.equal(engine.getState().tool, TOOLS.BLUR);
    assert.equal(lasso.hasSelection(), true);

    win.dispatchKeyDown({ key: 'w' });
    assert.equal(engine.getState().tool, TOOLS.LIQUIFY);
    assert.equal(lasso.hasSelection(), true);

    // Clicking #tool-shape also preserves the active selection
    doc.getElementById('tool-shape').click();
    assert.equal(engine.getState().tool, TOOLS.SHAPE);
    assert.equal(lasso.hasSelection(), true);

    // Start a Polygon draft with 3 vertices and commit via Enter
    doc.getElementById('shape-type-polygon').click();
    const revBeforeCommit = engine.getState().activeEditRevision;
    tapCanvas(displayCanvas, engine, 20, 20, 10);
    tapCanvas(displayCanvas, engine, 50, 20, 11);
    tapCanvas(displayCanvas, engine, 35, 50, 12);
    assert.equal(engine.hasActiveShapeDraft(), true);

    const enterEv = win.dispatchKeyDown({ key: 'Enter' });
    assert.equal(enterEv.defaultPrevented, true);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(engine.getState().activeEditRevision, revBeforeCommit + 1);
    assert.equal(lasso.hasSelection(), true);

    // Start another Polygon draft and cancel via Escape -> cancels draft AND preserves Lasso selection
    const revBeforeEsc = engine.getState().activeEditRevision;
    tapCanvas(displayCanvas, engine, 20, 20, 20);
    tapCanvas(displayCanvas, engine, 50, 20, 21);
    assert.equal(engine.hasActiveShapeDraft(), true);

    const escEv = win.dispatchKeyDown({ key: 'Escape' });
    assert.equal(escEv.defaultPrevented, true);
    assert.equal(engine.hasActiveShapeDraft(), false);
    assert.equal(engine.getState().activeEditRevision, revBeforeEsc);
    assert.equal(lasso.hasSelection(), true, 'Escape cancelling shape draft must NOT clear Lasso selection');
  });
});

test('Issue #350: #size-tool-options and #fill-tool-options toggle strictly per active tool across every tool, shortcut, and selection mode', async () => {
  await withMockApp(async ({ app, doc, win }) => {
    const { engine, lassoTool } = app;
    const sizeOpts = doc.getElementById('size-tool-options');
    const fillOpts = doc.getElementById('fill-tool-options');
    const shapeOpts = doc.getElementById('shape-tool-options');
    const blurOpts = doc.getElementById('blur-tool-options');
    const liquifyOpts = doc.getElementById('liquify-tool-options');

    const sizeRange = doc.getElementById('input-size');
    const sizeNum = doc.getElementById('input-size-num');
    const tolRange = doc.getElementById('input-fill-tolerance');
    const tolNum = doc.getElementById('input-fill-tolerance-num');

    assert.ok(sizeOpts && fillOpts, '#size-tool-options and #fill-tool-options must exist');
    assert.equal(doc.getElementById('brush-panel').querySelector('#size-tool-options'), sizeOpts);
    assert.equal(doc.getElementById('brush-panel').querySelector('#fill-tool-options'), fillOpts);

    function assertVisibility(expected, label) {
      assert.equal(sizeOpts.classList.contains('is-hidden'), !expected.size, `${label}: #size-tool-options`);
      assert.equal(fillOpts.classList.contains('is-hidden'), !expected.fill, `${label}: #fill-tool-options`);
      assert.equal(shapeOpts.classList.contains('is-hidden'), !expected.shape, `${label}: #shape-tool-options`);
      assert.equal(blurOpts.classList.contains('is-hidden'), !expected.blur, `${label}: #blur-tool-options`);
      assert.equal(liquifyOpts.classList.contains('is-hidden'), !expected.liquify, `${label}: #liquify-tool-options`);
    }

    // 1. Default active tool: Brush -> Size visible, Fill Tolerance hidden
    assert.equal(engine.getState().tool, TOOLS.BRUSH);
    assertVisibility({ size: true, fill: false, shape: false, blur: false, liquify: false }, 'initial brush');

    // 2. Click every toolbar button in sequence and verify exact show/hide matrix
    const clickTransitions = [
      ['tool-eraser', { size: true, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-fill', { size: false, fill: true, shape: false, blur: false, liquify: false }],
      ['tool-eyedropper', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-shape', { size: false, fill: false, shape: true, blur: false, liquify: false }],
      ['tool-blur', { size: true, fill: false, shape: false, blur: true, liquify: false }],
      ['tool-liquify', { size: true, fill: false, shape: false, blur: false, liquify: true }],
      ['tool-move', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-rect-select', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-lasso', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-brush', { size: true, fill: false, shape: false, blur: false, liquify: false }],
    ];
    for (const [btnId, expected] of clickTransitions) {
      doc.getElementById(btnId).click();
      assertVisibility(expected, `click #${btnId}`);
    }

    // 3. Selection modes activated directly from Brush, Blur, Liquify, and Paint Bucket hide ALL contextual options,
    //    and toggling the selection button off restores the underlying tool's options cleanly
    for (const [toolBtn, selBtn, expectedAfterRestore] of [
      ['tool-brush', 'tool-lasso', { size: true, fill: false, shape: false, blur: false, liquify: false }],
      ['tool-blur', 'tool-rect-select', { size: true, fill: false, shape: false, blur: true, liquify: false }],
      ['tool-liquify', 'tool-lasso', { size: true, fill: false, shape: false, blur: false, liquify: true }],
      ['tool-fill', 'tool-rect-select', { size: false, fill: true, shape: false, blur: false, liquify: false }],
    ]) {
      doc.getElementById(toolBtn).click();
      assertVisibility(expectedAfterRestore, `before selection from ${toolBtn}`);
      doc.getElementById(selBtn).click();
      assert.equal(lassoTool.isActive(), true);
      assertVisibility({ size: false, fill: false, shape: false, blur: false, liquify: false }, `${selBtn} from ${toolBtn}`);
      doc.getElementById(selBtn).click();
      assert.equal(lassoTool.isActive(), false);
      assertVisibility(expectedAfterRestore, `toggle off ${selBtn} restores ${toolBtn}`);
    }

    // 4. Pan tool hides both Size and Fill Tolerance; temporary Space-pan keeps the selected tool's options visible
    engine.setTool(TOOLS.PAN);
    assertVisibility({ size: false, fill: false, shape: false, blur: false, liquify: false }, 'TOOLS.PAN');

    doc.getElementById('tool-fill').click();
    assertVisibility({ size: false, fill: true, shape: false, blur: false, liquify: false }, 'fill before spacePan');
    engine.setSpacePan(true);
    assertVisibility({ size: false, fill: true, shape: false, blur: false, liquify: false }, 'fill during spacePan');
    engine.setSpacePan(false);

    // 5. Keyboard shortcuts cover every tool cleanly
    const keyTransitions = [
      ['b', { size: true, fill: false, shape: false, blur: false, liquify: false }],
      ['g', { size: false, fill: true, shape: false, blur: false, liquify: false }],
      ['e', { size: true, fill: false, shape: false, blur: false, liquify: false }],
      ['u', { size: false, fill: false, shape: true, blur: false, liquify: false }],
      ['r', { size: true, fill: false, shape: false, blur: true, liquify: false }],
      ['w', { size: true, fill: false, shape: false, blur: false, liquify: true }],
      ['v', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['m', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['l', { size: false, fill: false, shape: false, blur: false, liquify: false }],
      ['g', { size: false, fill: true, shape: false, blur: false, liquify: false }],
      ['b', { size: true, fill: false, shape: false, blur: false, liquify: false }],
    ];
    for (const [key, expected] of keyTransitions) {
      win.dispatchKeyDown({ key });
      assertVisibility(expected, `shortcut "${key}"`);
    }

    // 6. Bidirectional sync, clamping, empty-string fallback, and [ / ] shortcuts for Size & Fill Tolerance
    setRangeValue(sizeRange, 50);
    assert.equal(engine.brushSize, 50);
    assert.equal(sizeNum.value, '50');
    win.dispatchKeyDown({ key: ']' });
    assert.equal(engine.brushSize, 52);
    assert.equal(sizeRange.value, '52');
    assert.equal(sizeNum.value, '52');
    win.dispatchKeyDown({ key: '[' });
    assert.equal(engine.brushSize, 50);
    assert.equal(sizeRange.value, '50');
    assert.equal(sizeNum.value, '50');

    setNumValue(sizeNum, 999);
    assert.equal(engine.brushSize, 128);
    assert.equal(sizeRange.value, '128');
    assert.equal(sizeNum.value, '128');
    // Out-of-bounds value when already clamped snaps input back cleanly
    setNumValue(sizeNum, 500);
    assert.equal(sizeNum.value, '128');
    sizeNum.value = '';
    sizeNum.dispatchEvent({ type: 'change' });
    assert.equal(sizeNum.value, '128');

    win.dispatchKeyDown({ key: 'g' });
    setRangeValue(tolRange, 90);
    assert.equal(engine.fillTolerance, 90);
    assert.equal(tolNum.value, '90');
    setNumValue(tolNum, 0);
    assert.equal(engine.fillTolerance, 0);
    assert.equal(tolRange.value, '0');
    setNumValue(tolNum, -10);
    assert.equal(engine.fillTolerance, 0);
    assert.equal(tolNum.value, '0');
    setNumValue(tolNum, 400);
    assert.equal(engine.fillTolerance, 255);
    assert.equal(tolRange.value, '255');
    assert.equal(tolNum.value, '255');
    tolNum.value = '';
    tolNum.dispatchEvent({ type: 'change' });
    assert.equal(tolNum.value, '255');
  });
});
