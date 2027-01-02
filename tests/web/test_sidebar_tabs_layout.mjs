/**
 * Automated verification suite for Issue #91:
 *   "Object Palette を最上段に置き、レイヤー操作と全体の画風設定を専用タブにまとめる"
 *
 * Verifies:
 * 1. Right-dock tabs in exact positions with unified English labels, tooltips,
 *    aria-labels, panel headings, and topbar status pill prompt (zero stale strings).
 * 2. Front-facing rack-mounted Server SVG icon (2 stacked horizontal units + left LED dots,
 *    matching stroke style) positioned cleanly without overlapping #dock-ai-dot at desktop,
 *    Sidecar 1069px, and narrow <= 900px viewports.
 * 3. Palette tab groups object, brush and fill controls in a single panel,
 *    with Layers and Global Style Prompts strictly removed, while preserving Material Prompt
 *    IME composition and Safari focus-retained material switching (#73).
 * 4. Layers panel appears ONLY in the Layers tab and retains all layer actions.
 * 5. Global Prompt tab displays Global Style Prompts (Global Prompt + Negative Prompt) above
 *    Style Reference (dropzone, replace/clear, Strength slider) with zero duplicate inputs.
 * 6. Switching tabs & collapsing/reopening sidebar preserves draft prompts, active material,
 *    active layer, reference image, reference strength, and generation strength; saving and
 *    reloading .assetink.json restores every prompt, material, layer, reference, and strength.
 * 7. Responsive Sidecar 1069px CSS invariants, updated web/help.html, and 0 Japanese strings
 *    in runtime web/ files.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_DIR = path.join(REPO_ROOT, 'web');
const INDEX_HTML_PATH = path.join(WEB_DIR, 'index.html');
const HELP_HTML_PATH = path.join(WEB_DIR, 'help.html');
const STYLES_CSS_PATH = path.join(WEB_DIR, 'styles.css');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

// Minimal valid 1x1 straight-alpha RGBA PNG encoder for lossless save/load round-trip checks
const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes, start, len) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i += 1) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function writeU32BE(buf, off, val) {
  buf[off] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

function makePngChunk(type, data) {
  const out = new Uint8Array(12 + data.length);
  writeU32BE(out, 0, data.length);
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  writeU32BE(out, 8 + data.length, crc32(out, 4, 4 + data.length));
  return out;
}

function encodeSolidPngBase64(width, height, rgba = [0, 0, 0, 0]) {
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, width);
  writeU32BE(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const rowOff = y * (stride + 1);
    raw[rowOff] = 0;
    for (let x = 0; x < width; x += 1) {
      const px = rowOff + 1 + x * 4;
      raw[px] = rgba[0];
      raw[px + 1] = rgba[1];
      raw[px + 2] = rgba[2];
      raw[px + 3] = rgba[3];
    }
  }
  const cIhdr = makePngChunk('IHDR', ihdr);
  const cIdat = makePngChunk('IDAT', zlib.deflateSync(raw, { level: 1 }));
  const cIend = makePngChunk('IEND', new Uint8Array(0));
  const out = new Uint8Array(PNG_SIG.length + cIhdr.length + cIdat.length + cIend.length);
  let p = 0;
  for (const part of [PNG_SIG, cIhdr, cIdat, cIend]) {
    out.set(part, p);
    p += part.length;
  }
  return Buffer.from(out).toString('base64');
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
    this.style = {};
    this.dataset = {};
    this._listeners = new Map();
    this.classList = createMockClassList(this);
    this.value = this._attrs.get('value') || '';
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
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
    this.dispatchEvent({ type: 'blur', target: this, bubbles: false });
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
    return `data:image/png;base64,${encodeSolidPngBase64(this.width || 1, this.height || 1)}`;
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

function getHiddenSlotIdsForTab(cssText, tabName) {
  const hidden = new Set();
  const stripped = cssText.replace(/\/\*[\s\S]*?\*\//g, '');
  const re = /([^{}]+)\{([^}]*)\}/g;
  let m;
  while ((m = re.exec(stripped)) !== null) {
    const selectors = m[1];
    const body = m[2];
    if (!/display\s*:\s*none\b/.test(body)) continue;
    for (const sel of selectors.split(',')) {
      const hit = sel.trim().match(
        new RegExp(`^#inspector-sidebar\\[data-studio-tab="${tabName}"\\]\\s+#([A-Za-z0-9_-]+)$`)
      );
      if (hit) hidden.add(hit[1]);
    }
  }
  return hidden;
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

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    ResizeObserver: globalThis.ResizeObserver,
    localStorage: globalThis.localStorage,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
    Image: globalThis.Image,
    FileReader: globalThis.FileReader,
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
  globalThis.FileReader = class MockFileReader {
    readAsDataURL(file) {
      const b64 = encodeSolidPngBase64(16, 16, [200, 120, 80, 255]);
      this.result = `data:${file.type || 'image/png'};base64,${b64}`;
      if (typeof this.onload === 'function') this.onload();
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
// 1. Tab Structure, Order, Unified Labels, Tooltips & Topbar Prompt
// =============================================================================

test('Right-dock tabs keep their order, labels and tooltips without stale copy', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const dockBtns = doc.querySelectorAll('.studio-dock-btn[data-studio-tab]');

    const expected = [
      { id: 'dock-tab-essentials', tab: 'essentials', label: 'Palette' },
      { id: 'dock-tab-layers', tab: 'layers', label: 'Layers' },
      { id: 'dock-tab-ai', tab: 'ai', label: 'Server' },
      { id: 'dock-tab-reference', tab: 'reference', label: 'Global Prompt' },
      { id: 'dock-tab-export', tab: 'export', label: 'Export' },
    ];

    assert.equal(dockBtns.length, expected.length);
    const headerTitle = doc.getElementById('studio-panel-header-title');
    for (let i = 0; i < expected.length; i += 1) {
      const btn = dockBtns[i];
      const exp = expected[i];
      assert.equal(btn.id, exp.id);
      assert.equal(btn.getAttribute('data-studio-tab'), exp.tab);
      assert.equal(btn.getAttribute('aria-label'), exp.label);
      assert.equal(btn.getAttribute('data-tooltip-title'), exp.label);

      app.setStudioTab(exp.tab, { openSidebar: true, toggleIfSame: false });
      assert.equal(headerTitle.textContent, exp.label);
    }

    // Palette tooltip replaces stale "Show Brush settings, Object Palette, and Layers together"
    const essentialsDesc = doc.getElementById('dock-tab-essentials').getAttribute('data-tooltip-desc') || '';
    assert.equal(essentialsDesc.includes('Layers'), false, 'Palette tooltip must not mention Layers');
    assert.match(essentialsDesc, /\bObject\b/);
    assert.doesNotMatch(essentialsDesc, /Object Palette/i);
    assert.match(essentialsDesc, /Brush/i);

    // Server panel heading, aria-label, and topbar status pill all unify on "Server"
    const serverPanel = doc.getElementById('editor-connection-panel');
    assert.equal(serverPanel.getAttribute('aria-label'), 'Server');
    assert.equal(serverPanel.querySelector('.panel-title').textContent, 'Server');

    const statusPill = doc.getElementById('editor-topbar-status');
    assert.match(statusPill.getAttribute('data-tooltip-title') || '', /Server/i);
    assert.match(statusPill.getAttribute('data-tooltip-desc') || '', /Click to open Server/i);
    assert.equal((statusPill.getAttribute('data-tooltip-desc') || '').includes('AI Generate'), false);

    // Global Prompt tooltip describes both Global Style Prompts and Style Reference
    const globalTabDesc = doc.getElementById('dock-tab-reference').getAttribute('data-tooltip-desc') || '';
    assert.match(globalTabDesc, /Global Style Prompts/i);
    assert.match(globalTabDesc, /Style Reference/i);

    // Ensure zero stale strings remain in index.html or help.html
    const indexHtml = readText(INDEX_HTML_PATH);
    const helpHtml = readText(HELP_HTML_PATH);
    for (const stale of [
      'Show Brush settings, Object Palette, and Layers together',
      'Brush &amp; Fill',
      'Show Object Areas',
      'Layers together',
      'AI Generate & Server',
      'AI Generate &amp; Server',
      'GPU Server & Generation',
      'Click to open AI Generate',
    ]) {
      assert.equal(indexHtml.includes(stale), false, `index.html must not contain stale copy "${stale}"`);
      assert.equal(helpHtml.includes(stale), false, `help.html must not contain stale copy "${stale}"`);
    }
  });
});

// =============================================================================
// 2. Rack-Mounted Server SVG Icon & Non-Overlapping Connection Status Dot
// =============================================================================

test('Server tab uses a 2-unit front-facing rack server SVG with left status LEDs that never overlaps #dock-ai-dot', async () => {
  const css = readText(STYLES_CSS_PATH);

  await withMockStudioApp({ width: 1069, height: 744 }, async ({ doc }) => {
    const serverBtn = doc.getElementById('dock-tab-ai');
    const svg = serverBtn.querySelector('svg');
    const dot = doc.getElementById('dock-ai-dot');
    assert.ok(svg, '#dock-tab-ai must contain an SVG icon');
    assert.ok(dot, '#dock-ai-dot status indicator must exist inside #dock-tab-ai');

    // Matches stroke style of sibling dock icons
    assert.equal(svg.getAttribute('viewBox'), '0 0 24 24');
    assert.equal(svg.getAttribute('width'), '17');
    assert.equal(svg.getAttribute('height'), '17');
    assert.equal(svg.getAttribute('stroke'), 'currentColor');
    assert.equal(svg.getAttribute('stroke-width'), '1.85');
    assert.equal(svg.querySelectorAll('path').length, 0, 'Star <path> must be replaced by rack server geometry');

    // Two stacked horizontal rack units
    const rects = svg.querySelectorAll('rect');
    assert.equal(rects.length, 2, 'Rack server icon must have 2 stacked horizontal rack units');
    const r0 = {
      x: Number(rects[0].getAttribute('x')),
      y: Number(rects[0].getAttribute('y')),
      w: Number(rects[0].getAttribute('width')),
      h: Number(rects[0].getAttribute('height')),
    };
    const r1 = {
      x: Number(rects[1].getAttribute('x')),
      y: Number(rects[1].getAttribute('y')),
      w: Number(rects[1].getAttribute('width')),
      h: Number(rects[1].getAttribute('height')),
    };
    assert.ok(r0.w > r0.h && r1.w > r1.h, 'Both rack server units must be horizontal bars (width > height)');
    assert.ok(r1.y > r0.y + r0.h, 'Bottom rack unit must sit cleanly below top rack unit');

    // Left-side status lamp / LED dot on each unit
    const circles = svg.querySelectorAll('circle');
    assert.equal(circles.length, 2, 'Each rack unit must have a status lamp LED circle');
    const c0 = { cx: Number(circles[0].getAttribute('cx')), cy: Number(circles[0].getAttribute('cy')) };
    const c1 = { cx: Number(circles[1].getAttribute('cx')), cy: Number(circles[1].getAttribute('cy')) };
    assert.ok(c0.cx > r0.x && c0.cx < r0.x + r0.w / 2, 'Top LED must sit on the left side of top rack unit');
    assert.ok(c0.cy > r0.y && c0.cy < r0.y + r0.h, 'Top LED must sit vertically inside top rack unit');
    assert.ok(c1.cx > r1.x && c1.cx < r1.x + r1.w / 2, 'Bottom LED must sit on the left side of bottom rack unit');
    assert.ok(c1.cy > r1.y && c1.cy < r1.y + r1.h, 'Bottom LED must sit vertically inside bottom rack unit');

    // Exact bounding-box clearance check between top rack unit and .dock-status-dot
    const dotBlock = (css.match(/\.dock-status-dot\s*\{([^}]*)\}/) || [])[1] || '';
    const dotTop = Number((dotBlock.match(/top:\s*(\d+(?:\.\d+)?)px/) || [])[1]);
    const dotRight = Number((dotBlock.match(/right:\s*(\d+(?:\.\d+)?)px/) || [])[1]);
    const dotSize = Number((dotBlock.match(/width:\s*(\d+(?:\.\d+)?)px/) || [])[1]);
    assert.ok(Number.isFinite(dotTop) && Number.isFinite(dotRight) && Number.isFinite(dotSize));

    const strokeHalf = Number(svg.getAttribute('stroke-width')) / 2;
    for (const { label, btnSize, svgSize } of [
      { label: 'Desktop / Sidecar 1069px (32x32)', btnSize: 32, svgSize: 17 },
      { label: 'Compact <= 900px (28x28)', btnSize: 28, svgSize: 15 },
    ]) {
      const offset = (btnSize - svgSize) / 2;
      const scale = svgSize / 24;
      const svgTopPx = offset + (r0.y - strokeHalf) * scale;
      const svgRightPx = offset + (r0.x + r0.w + strokeHalf) * scale;
      const dotLeftPx = btnSize - dotRight - dotSize;
      const dotBottomPx = dotTop + dotSize;

      const overlaps = svgRightPx > dotLeftPx && svgTopPx < dotBottomPx;
      assert.equal(
        overlaps,
        false,
        `${label}: rack SVG (top=${svgTopPx.toFixed(2)}, right=${svgRightPx.toFixed(2)}) must not overlap status dot (left=${dotLeftPx}, bottom=${dotBottomPx})`
      );
    }
  });
});

// =============================================================================
// 3. Panel Order, Tab Isolation, Zero Duplicate Inputs, & Layers Actions
// =============================================================================

test('The object list scrolls with its add button and Layers has a labelled add button below the list', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ doc }) => {
    const header = doc.getElementById('object-palette-panel').querySelector('.panel-header-row');
    const title = header.querySelector('.panel-title');
    const countLabel = header.querySelector('.object-count');
    assert.equal(title.textContent, 'Object');
    assert.equal(countLabel.tagName, 'SPAN');
    assert.equal(header.children[0], title);
    assert.equal(header.children[1], countLabel);
    assert.equal(countLabel.textContent, '2 / 16');

    const matList = doc.getElementById('material-list');
    const matAdd = doc.getElementById('btn-material-add');
    const matSiblings = Array.from(matList.parentNode.children);
    assert.ok(matList.parentNode.classList.contains('material-list-scroll'));
    assert.equal(matSiblings.at(-1), matAdd);
    const scrollRule = readText(STYLES_CSS_PATH).match(/\.material-list-scroll\s*\{([^}]*)\}/)[1];
    assert.match(scrollRule, /flex:\s*0 0 110px/);
    assert.match(scrollRule, /overflow-y:\s*auto\b/);
    assert.match(scrollRule, /overscroll-behavior-y:\s*contain\b/);
    assert.equal(matSiblings[matSiblings.indexOf(matList) + 1], matAdd);
    assert.equal(matAdd.textContent, '+');
    assert.equal(matAdd.getAttribute('aria-label'), 'Add Material');
    assert.equal(matAdd.getAttribute('data-tooltip-title'), 'Add Material');
    const matCount = matList.children.length;
    matAdd.click();
    assert.equal(matList.children.length, matCount + 1);
    assert.equal(title.textContent, 'Object');
    assert.equal(countLabel.textContent, '3 / 16');

    // The add button is outside the reorderable list.
    const layersPanel = doc.getElementById('layers-panel');
    const layersList = doc.getElementById('layers-list');
    assert.equal(layersPanel.querySelector('.panel-title'), null);
    const add = doc.getElementById('btn-layer-add');
    assert.equal(add.getAttribute('aria-label'), 'Add Layer');
    const siblings = Array.from(layersPanel.children);
    assert.equal(siblings[siblings.indexOf(layersList) + 1], add);
    assert.equal(doc.getElementById('input-show-previews'), null);
    assert.equal(layersPanel.querySelector('#btn-clear-previews'), null);
    assert.equal(layersList.children.length, 1);
    add.click();
    assert.equal(layersList.children.length, 2);
    const firstAutoToggle = layersList.children[0].querySelector('.layer-auto-toggle');
    assert.equal(firstAutoToggle.querySelector('span').textContent, 'Generate');
    assert.equal(firstAutoToggle.querySelector('input').checked, false);
  });
});

test('Adding an object reveals its row without scrolling to the trailing plus or moving the sidebar', async () => {
  await withMockStudioApp({}, async ({ doc }) => {
    const sidebar = doc.getElementById('inspector-sidebar');
    const list = doc.getElementById('material-list');
    const scroller = list.parentNode;
    const add = doc.getElementById('btn-material-add');
    sidebar.scrollTop = 15;
    scroller._rect.height = 110;
    list._rectProvider = () => ({ height: list.children.length * 38 - 4 });
    for (const top of [0, 38, 76]) {
      add.focus();
      add.click();
      assert.equal(scroller.scrollTop, top);
      assert.equal(sidebar.scrollTop, 15);
      assert.equal(doc.activeElement, list.children.at(-1).querySelector('.material-name'));
    }
  });
});

test('Object rows omit metadata and the editor keeps Description without a separate Name field', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const rows = doc.getElementById('material-list').children;
    const { materials } = app.paletteStore.getState();
    assert.equal(rows.length, materials.length);
    for (const [index, material] of materials.entries()) {
      const row = rows[index];
      const swatch = row.querySelector('.material-color-dot');
      assert.equal(swatch.style.backgroundColor, material.color);
      assert.equal(swatch.style.opacity, String(material.opacity));
      assert.equal(row.querySelector('.material-name').textContent, material.name);
      const remove = row.querySelector('.material-delete-btn');
      assert.equal(remove?.tagName, 'BUTTON');
      assert.ok(remove.querySelector('svg'));
      assert.equal(remove.textContent, '');
      assert.ok(remove.getAttribute('aria-label').includes(material.name));
      assert.equal(row.textContent, material.name, 'Hide the ID, hex code and opacity');
    }
    const editor = doc.querySelector('.material-editor');
    assert.ok(!doc.querySelector('#input-material-name'));
    assert.ok(!editor.querySelectorAll('label').some((label) => label.textContent.trim() === 'Name'));
    const description = editor.querySelector('#input-material-prompt').parentNode;
    assert.equal(description.tagName, 'LABEL');
    assert.equal(description.querySelector('span').textContent, 'Description');
  });
});

test('Object names edit in place after double-click, with IME-safe Enter and blur to commit', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const list = doc.getElementById('material-list');
    const [wood, metal] = app.paletteStore.getState().materials;
    list.children[1].querySelector('.material-name').click();
    assert.equal(app.paletteStore.activeMaterialId, metal.id);
    assert.ok(!list.querySelector('#input-material-name'));

    list.children[0].querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
    assert.equal(app.paletteStore.activeMaterialId, wood.id);
    const input = list.children[0].querySelector('#input-material-name');
    assert.ok(input && doc.activeElement === input);
    assert.equal(input.value, wood.name);
    input.dispatchEvent({ type: 'compositionstart' });
    input.value = 'かさ';
    input.dispatchEvent({ type: 'input', isComposing: true });
    input.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: true });
    assert.equal(app.paletteStore.getActiveMaterial().name, wood.name);
    assert.ok(list.querySelector('#input-material-name') === input);
    input.value = '傘';
    input.dispatchEvent({ type: 'compositionend' });
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.ok(!list.querySelector('#input-material-name'));
    assert.equal(list.children[0].querySelector('.material-name').textContent, '傘');
    assert.equal(app.paletteStore.getMaterial(wood.id).name, '傘');
    assert.equal(app.paletteStore.getMaterial(metal.id).name, metal.name);

    list.children[0].querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
    const draft = list.children[0].querySelector('#input-material-name');
    draft.value = 'Brown umbrella';
    draft.dispatchEvent({ type: 'input' });
    assert.equal(app.paletteStore.getActiveMaterial().name, '傘');
    draft.blur();
    assert.ok(!list.querySelector('#input-material-name'));
    assert.equal(app.paletteStore.getActiveMaterial().name, 'Brown umbrella');
  });
});

test('Object rename ignores Escape, blank names and late blur after switching objects', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const list = doc.getElementById('material-list');
    const [wood, metal] = app.paletteStore.getState().materials;
    for (const [value, key] of [['Discard', 'Escape'], ['   ', 'Enter']]) {
      list.children[0].querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
      const input = list.querySelector('#input-material-name');
      input.value = value;
      input.dispatchEvent({ type: 'input' });
      input.dispatchEvent({ type: 'keydown', key });
      assert.ok(!list.querySelector('#input-material-name'));
      assert.equal(app.paletteStore.getActiveMaterial().name, wood.name);
    }
    list.children[0].querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
    const pending = list.querySelector('#input-material-name');
    pending.value = 'Stale input';
    app.engine.selectMaterial(metal.id);
    pending.blur();
    assert.equal(app.paletteStore.getActiveMaterial().name, metal.name);
    assert.ok(!list.querySelector('#input-material-name'));
  });
});

test('Object trash removes only the targeted row without selecting it and protects the last object', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const list = doc.getElementById('material-list');
    const [wood, metal] = list.children;
    const { paletteStore } = app;
    assert.equal(paletteStore.activeMaterialId, wood.dataset.materialId);
    let rowClicked = false;
    metal.addEventListener('click', () => { rowClicked = true; });
    const remove = metal.querySelector('.material-delete-btn');
    assert.ok(remove);
    remove.click();
    assert.equal(rowClicked, false, 'The trash click must not bubble to the object row');
    assert.equal(paletteStore.activeMaterialId, wood.dataset.materialId);
    assert.equal(paletteStore.getMaterial(metal.dataset.materialId), null);
    assert.equal(list.children.length, 1);
    assert.equal(list.querySelector('.material-delete-btn').disabled, true);
    doc.getElementById('btn-material-add').click();
    assert.equal(list.children.length, 2);
    assert.equal(list.querySelector('.material-delete-btn').disabled, false);
  });
});

test('Object groups brush and fill controls in order and keeps them synchronized with the engine', async () => {
  await withMockStudioApp({}, async ({ app, doc }) => {
    const panel = doc.getElementById('object-palette-panel');
    const editor = panel.querySelector('.material-editor');
    const picker = editor.querySelector('.hsv-picker');
    const description = editor.querySelector('#input-material-prompt')?.parentNode;
    const suggestions = editor.querySelector('#material-prompt-suggestions');
    const opacity = editor.querySelector('#input-material-opacity')?.parentNode;
    const toggle = editor.querySelector('.palette-overlay-toggle');
    const brush = editor.querySelector('#brush-panel');
    const sizeSection = brush.querySelector('#size-tool-options');
    const fillSection = brush.querySelector('#fill-tool-options');
    const blurSection = brush.querySelector('#blur-tool-options');
    const liquifySection = brush.querySelector('#liquify-tool-options');
    assert.ok(sizeSection, 'Size (px) contextual section must live inside #brush-panel');
    assert.ok(fillSection, 'Fill Tolerance contextual section must live inside #brush-panel');
    assert.equal(sizeSection.classList.contains('is-hidden'), false, 'Size is visible for default Brush tool');
    assert.equal(fillSection.classList.contains('is-hidden'), true, 'Fill Tolerance starts hidden for Brush tool');
    const size = sizeSection.querySelector('#input-size')?.parentNode;
    const tolerance = fillSection.querySelector('#input-fill-tolerance');
    assert.ok(tolerance, 'Fill Tolerance must be inside #fill-tool-options');
    const toleranceBlock = tolerance.parentNode;
    const toleranceNum = toleranceBlock.querySelector('#input-fill-tolerance-num');
    const controls = Array.from(editor.children);
    assert.ok(controls.includes(picker) && picker.querySelector('#material-swatches'));
    const afterPicker = [description, suggestions, opacity, toggle, brush];
    for (const [i, control] of afterPicker.entries()) {
      assert.equal(controls.indexOf(control), controls.indexOf(picker) + 1 + i);
    }
    const brushChildren = Array.from(brush.children);
    assert.ok(
      brushChildren.indexOf(sizeSection) + 1 === brushChildren.indexOf(blurSection),
      '#size-tool-options must sit immediately above #blur-tool-options'
    );
    assert.ok(
      brushChildren.indexOf(blurSection) + 1 === brushChildren.indexOf(liquifySection),
      '#blur-tool-options must sit immediately above #liquify-tool-options'
    );
    assert.ok(!brush.classList.contains('panel'));
    assert.ok(!brush.querySelector('.panel-title'));
    assert.doesNotMatch(panel.textContent, /Brush &(?:amp;)? Fill/);
    const contiguous = brush.querySelector('#input-fill-contiguous');
    const pressure = brush.querySelector('#input-pressure-size');
    assert.ok(brush.children[0] === contiguous.parentNode);
    assert.ok(brush.children[1] === pressure.parentNode);
    assert.equal(brush.children[brush.children.length - 1].id, 'btn-toggle-diagnostics');
    assert.ok(opacity.querySelector('#input-material-opacity-num'));
    const sizeHeader = size.querySelector('.control-header');
    const sizeNum = size.querySelector('#input-size-num');
    assert.deepEqual(Array.from(sizeHeader.children, el => el.tagName), ['LABEL', 'INPUT']);
    assert.equal(sizeHeader.children[1], sizeNum);
    assert.equal(size.querySelector('#size-preview-dot'), null);
    sizeNum.value = '70';
    sizeNum.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(app.engine.brushSize, 70);
    assert.equal(size.querySelector('#input-size').value, '70');
    for (const id of [
      'input-material-opacity', 'input-material-opacity-num', 'input-size', 'input-size-num',
      'input-fill-tolerance', 'input-fill-tolerance-num', 'input-show-semantic-overlay',
      'input-fill-contiguous', 'input-pressure-size',
    ]) {
      assert.equal(doc.querySelectorAll('#' + id).length, 1, id);
    }
    assert.equal(doc.getElementById('input-opacity'), null);
    assert.equal(doc.getElementById('input-opacity-num'), null);
    assert.equal(toggle.tagName, 'LABEL');
    assert.equal(toggle.textContent.trim(), 'Highlight Objects');
    tolerance.value = '77';
    tolerance.dispatchEvent({ type: 'input', bubbles: true });
    assert.equal(app.engine.fillTolerance, 77);
    assert.equal(toleranceNum.value, '77');
    toleranceNum.value = '12';
    toleranceNum.dispatchEvent({ type: 'change', bubbles: true });
    assert.equal(app.engine.fillTolerance, 12);
    assert.equal(tolerance.value, '12');
    for (const [checkbox, property] of [
      [toggle.querySelector('#input-show-semantic-overlay'), 'showSemanticOverlay'],
      [contiguous, 'fillContiguous'],
      [pressure, 'pressureAffectsSize'],
    ]) {
      const initial = app.engine[property];
      for (const enabled of [!initial, initial]) {
        checkbox.checked = enabled;
        checkbox.dispatchEvent({ type: 'change', bubbles: true });
        assert.equal(app.engine[property], enabled, property);
      }
    }
  });
});

test('Dragging the left handle reorders top-first rows once and preserves the selected layer', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const list = doc.getElementById('layers-list');
    const handle = (i) => list.children[i].querySelector('.layer-drag-handle');
    const order = () => Array.from(list.children, (row) => row.dataset.layerId);
    assert.ok(handle(0).disabled);
    for (let i = 0; i < 3; i++) app.engine.addLayer();
    assert.equal(list.querySelector('.layer-order-btn'), null);
    assert.equal(list.querySelector('.layer-meta'), null);
    assert.equal(list.children[0].children[0], handle(0));
    assert.equal(handle(0).querySelectorAll('path').length, 3);
    const before = order();
    const active = app.layerStore.activeLayerId;
    const history = () => app.engine.history.undoCount;
    const initial = history();

    function begin(i) {
      Array.from(list.children).forEach((row, n) => {
        row._rect = { top: 50 * n, bottom: 50 * n + 46 };
      });
      const grip = handle(i);
      const send = (type, clientY, pointerId = 7) =>
        grip.dispatchEvent({ type, pointerId, pointerType: 'pen', button: 0, clientY });
      send('pointerdown', 50 * i + 23);
      return send;
    }

    const drag = begin(3);
    drag('pointermove', 23);
    assert.deepEqual(order(), before, 'dragging only previews the drop');
    assert.equal(history(), initial);
    const captured = handle(3);
    app.engine.setBrushSize(17);
    assert.equal(handle(3), captured, 'state updates must not detach the captured handle');
    drag('pointerup', 23, 8);
    assert.equal(history(), initial, 'another pointer cannot finish the gesture');
    drag('pointerup', 23);
    assert.deepEqual(order(), [before[3], ...before.slice(0, 3)]);
    assert.equal(app.layerStore.activeLayerId, active);
    assert.equal(history(), initial + 1);
    app.engine.undo();
    assert.deepEqual(order(), before);
    app.engine.redo();
    const drop = order();
    assert.equal(drop[0], before[3]);

    for (const end of ['pointercancel', 'lostpointercapture']) {
      const cancel = begin(0);
      cancel('pointermove', 173);
      cancel(end, 173);
      cancel('pointerup', 173);
      assert.deepEqual(order(), drop);
      assert.equal(list.classList.contains('is-reordering'), false);
    }
    begin(0)('pointerup', 24);
    handle(0).click();
    assert.equal(history(), initial + 1);
    assert.equal(app.layerStore.activeLayerId, active);

    const down = begin(0);
    down('pointermove', 127);
    down('pointerup', 127);
    assert.deepEqual(order(), [drop[1], drop[2], drop[0], drop[3]]);
    assert.equal(history(), initial + 2);
  });
});

test('Palette uses one Object panel; Layers tab is isolated; Global Prompt puts Global Style Prompts above Style Reference with 0 duplicates', async () => {
  const css = readText(STYLES_CSS_PATH);

  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const sidebar = doc.getElementById('inspector-sidebar');
    const paletteSlot = doc.getElementById('palette-panel-slot');
    const brushPanel = doc.getElementById('brush-panel');
    const layersSlot = doc.getElementById('layers-panel-slot');
    const genSlot = doc.getElementById('generation-panel-slot');
    const refSlot = doc.getElementById('reference-panel-slot');
    const exportSlot = doc.getElementById('export-panel-slot');

    // 1. The first slot contains Object and its brush controls.
    const directIds = sidebar.children.map((c) => c.id || c.className);
    const headerIdx = directIds.indexOf('studio-sidebar-header');
    const paletteIdx = directIds.indexOf('palette-panel-slot');
    assert.ok(headerIdx >= 0 && paletteIdx === headerIdx + 1, 'Object Palette slot must be the very first panel in Palette');
    assert.ok(!directIds.includes('brush-panel'));
    assert.ok(brushPanel && paletteSlot.querySelector('#brush-panel') === brushPanel);

    // Inside Palette slot: Object Palette present, Global Style Prompts & Layers absent
    assert.ok(paletteSlot.querySelector('#object-palette-panel'));
    assert.ok(paletteSlot.querySelector('#material-list'));
    assert.ok(paletteSlot.querySelector('#input-material-prompt'));
    assert.equal(paletteSlot.querySelector('#global-prompt-panel'), null);
    assert.equal(paletteSlot.querySelector('#layers-panel'), null);

    // 2. CSS visibility matrix for all tabs
    const allSlots = [
      'palette-panel-slot',
      'layers-panel-slot',
      'generation-panel-slot',
      'reference-panel-slot',
      'export-panel-slot',
    ];
    const expectedVisibleByTab = {
      essentials: ['palette-panel-slot'],
      layers: ['layers-panel-slot'],
      ai: ['generation-panel-slot'],
      reference: ['reference-panel-slot'],
      export: ['export-panel-slot'],
    };
    for (const [tab, expectedVisible] of Object.entries(expectedVisibleByTab)) {
      const hidden = getHiddenSlotIdsForTab(css, tab);
      const visible = allSlots.filter((id) => !hidden.has(id));
      assert.deepEqual(visible, expectedVisible, `Tab "${tab}" visible slots must match exact spec`);
    }

    // 3. Layers panel lives ONLY inside #layers-panel-slot and retains full actions
    assert.equal(doc.querySelectorAll('#layers-panel').length, 1);
    assert.ok(layersSlot.querySelector('#layers-panel'));
    assert.equal(paletteSlot.querySelector('#layers-panel'), null);
    assert.equal(brushPanel.querySelector('#layers-panel'), null);

    doc.getElementById('btn-layer-add').click();
    assert.equal(app.layerStore.getLayers().length, 2);
    let items = layersSlot.querySelectorAll('.layer-item');
    assert.equal(items.length, 2);
    assert.equal(items[0].classList.contains('is-active'), true, 'Newly added top layer is highlighted active');
    items[0].querySelector('.layer-vis-btn').click();
    assert.equal(app.layerStore.getActiveLayer().visible, false, 'Visibility toggle works in Layers tab');
    items = layersSlot.querySelectorAll('.layer-item');
    items[0].querySelector('.layer-vis-btn').click();
    assert.equal(app.layerStore.getActiveLayer().visible, true);

    // Reorder (move down) & delete layer actions work in Layers tab
    const topLayerId = app.layerStore.getActiveLayer().id;
    items = layersSlot.querySelectorAll('.layer-item');
    items[0].querySelector('.layer-drag-handle').dispatchEvent({ type: 'keydown', key: 'ArrowDown' });
    assert.equal(doc.activeElement, layersSlot.querySelectorAll('.layer-drag-handle')[1]);
    assert.equal(app.layerStore.getLayers()[0].id, topLayerId, 'Reorder down works in Layers tab');
    items = layersSlot.querySelectorAll('.layer-item');
    items[1].querySelector('.layer-del-btn').click();
    assert.equal(app.layerStore.getLayers().length, 1, 'Delete layer works in Layers tab');

    // 4. Global Prompt tab: Global Style Prompts BEFORE Style Reference, with ZERO duplicate inputs
    const globalPanel = doc.getElementById('global-prompt-panel');
    const refPanel = doc.getElementById('editor-ref-panel');
    assert.equal(doc.querySelectorAll('#global-prompt-panel').length, 1);
    assert.equal(doc.querySelectorAll('#input-global-prompt').length, 1);
    assert.equal(doc.querySelectorAll('#input-negative-prompt').length, 1);
    assert.equal(doc.querySelectorAll('#object-palette-panel').length, 1);
    assert.equal(refSlot.children[0], globalPanel, 'Global Style Prompts must be child 0 of Global Prompt tab');
    assert.equal(refSlot.children[1], refPanel, 'Style Reference must be child 1 of Global Prompt tab');
    assert.ok(genSlot.querySelector('#editor-connection-panel'));
    assert.ok(exportSlot.querySelector('#final-render-panel'));
    assert.equal(doc.getElementById('storage-panel'), null, 'Legacy .assetink.json storage panel is not mounted in editor');

    // 5. Material Prompt IME composition + Safari focus-retained switch (#73) still intact inside Palette
    const matPromptInput = doc.getElementById('input-material-prompt');
    matPromptInput.focus();
    matPromptInput.dispatchEvent({ type: 'compositionstart' });
    matPromptInput.value = 'かれは';
    matPromptInput.dispatchEvent({ type: 'input', isComposing: true });
    assert.notEqual(app.paletteStore.getActiveMaterial().prompt, 'かれは', 'In-progress IME text must not commit prematurely');
    matPromptInput.value = '枯葉のテクスチャ';
    matPromptInput.dispatchEvent({ type: 'compositionend' });
    assert.equal(app.paletteStore.getActiveMaterial().prompt, '枯葉のテクスチャ');

    // Safari focus retention: adding a material while prompt input keeps focus syncs inputs immediately
    doc.getElementById('btn-material-add').click();
    assert.equal(matPromptInput.value, '');
    const activeRow = doc.getElementById('material-list').querySelector('.is-active');
    assert.equal(activeRow.querySelector('.material-name').textContent, app.paletteStore.getActiveMaterial().name);
  });
});

test('Issue #359: Global Prompt tab removes duplicate Global Style Prompts sub-heading and visible Global Prompt label while preserving aria-label, placeholder, Negative Prompt, and Style Reference', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    doc.getElementById('dock-tab-reference').click();
    assert.equal(doc.getElementById('studio-panel-header-title').textContent, 'Global Prompt');

    const globalPanel = doc.getElementById('global-prompt-panel');
    const refPanel = doc.getElementById('editor-ref-panel');
    const globalInput = doc.getElementById('input-global-prompt');
    const negInput = doc.getElementById('input-negative-prompt');

    assert.equal(globalPanel.querySelector('.panel-title'), null, 'Duplicate Global Style Prompts sub-heading must be removed');
    assert.equal(globalPanel.textContent.includes('Global Style Prompts'), false, 'Global Style Prompts text must not appear');
    assert.equal(globalPanel.textContent.includes('Global Prompt'), false, 'Visible Global Prompt label must not appear');
    assert.equal(globalInput.getAttribute('aria-label'), 'Global Prompt', 'Textarea must preserve accessible name');
    assert.equal(globalInput.placeholder, 'Stylized game prop, clean shading...');
    assert.ok(globalPanel.textContent.includes('Negative Prompt'), 'Negative Prompt label remains intact');
    assert.ok(refPanel.textContent.includes('Style Reference'), 'Style Reference remains intact');
    assert.ok(globalPanel.querySelector('#global-prompt-suggestions'), 'Prompt suggestions container remains mounted');

    globalInput.value = 'crisp cel shading';
    globalInput.dispatchEvent({ type: 'input', isComposing: false });
    assert.equal(app.paletteStore.globalPrompt, 'crisp cel shading');
    assert.ok(negInput);
  });
});

// =============================================================================
// 4. Tab Switching State Preservation & .assetink.json Save/Reload Round-Trip
// =============================================================================

test('Tab switching preserves prompts, material, layer, reference image & strength; .assetink.json save/reload restores all state cleanly', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const globalInput = doc.getElementById('input-global-prompt');
    const negInput = doc.getElementById('input-negative-prompt');
    const activeName = () => doc.getElementById('material-list').querySelector('.is-active').querySelector('.material-name');
    const matPromptInput = doc.getElementById('input-material-prompt');
    const dropzone = doc.getElementById('editor-ref-dropzone');
    const refWeightInput = doc.getElementById('editor-input-ref-weight');
    const genStrengthInput = doc.getElementById('editor-input-gen-strength');

    // 1. Edit Global Prompt & Negative Prompt inside Global Prompt tab (including IME composition)
    doc.getElementById('dock-tab-reference').click();
    globalInput.focus();
    globalInput.dispatchEvent({ type: 'compositionstart' });
    globalInput.value = 'すたいらいず';
    globalInput.dispatchEvent({ type: 'input', isComposing: true });
    assert.equal(app.paletteStore.globalPrompt, '');
    globalInput.value = 'hand-painted RPG icon, soft studio light';
    globalInput.dispatchEvent({ type: 'compositionend' });
    globalInput.blur();

    negInput.value = 'blurry, photorealistic, text';
    negInput.dispatchEvent({ type: 'input', isComposing: false });

    // Attach Style Reference image, replace it, adjust strength to 0.75, verify clear & re-attach
    const refInput = doc.getElementById('editor-input-ref-file');
    const btnRefClear = doc.getElementById('editor-btn-ref-clear');
    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [{ name: 'ref-a.png', type: 'image/png' }] },
      bubbles: true,
    });
    assert.ok(app.paletteStore.referenceImage && app.paletteStore.referenceImage.image_png_base64);
    assert.equal(btnRefClear.disabled, false);

    // Replace via file input
    refInput.files = [{ name: 'ref-b.webp', type: 'image/webp' }];
    refInput.dispatchEvent({ type: 'change' });
    assert.ok(app.paletteStore.referenceImage && app.paletteStore.referenceImage.image_png_base64);

    // Clear and re-drop to verify full add/replace/clear lifecycle inside Global Prompt tab
    btnRefClear.click();
    assert.equal(app.paletteStore.referenceImage, null);
    assert.equal(btnRefClear.disabled, true);

    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [{ name: 'ref-final.png', type: 'image/png' }] },
      bubbles: true,
    });
    assert.ok(app.paletteStore.referenceImage && app.paletteStore.referenceImage.image_png_base64);
    const refB64Before = app.paletteStore.referenceImage.image_png_base64;
    refWeightInput.value = '75';
    refWeightInput.dispatchEvent({ type: 'input' });
    assert.equal(app.paletteStore.referenceImage.weight, 0.75);

    // 2. Add & select a 2nd layer in Layers tab
    doc.getElementById('dock-tab-layers').click();
    doc.getElementById('btn-layer-add').click();
    const activeLayerId = app.layerStore.activeLayerId;
    assert.equal(app.layerStore.getLayers().length, 2);

    // 3. Add & configure a 3rd material in Palette tab
    doc.getElementById('dock-tab-essentials').click();
    doc.getElementById('btn-material-add').click();
    const activeMatId = app.paletteStore.activeMaterialId;
    activeName().dispatchEvent({ type: 'dblclick' });
    const matNameInput = doc.querySelector('#input-material-name');
    matNameInput.value = 'Silk Ribbon';
    matNameInput.dispatchEvent({ type: 'input', isComposing: false });
    matNameInput.dispatchEvent({ type: 'keydown', key: 'Enter' });
    matPromptInput.value = 'glossy crimson silk ribbon with stitched hem';
    matPromptInput.dispatchEvent({ type: 'input', isComposing: false });

    // 4. Customize Generation Strength in Server tab
    doc.getElementById('dock-tab-ai').click();
    genStrengthInput.value = '0.42';
    genStrengthInput.dispatchEvent({ type: 'input' });
    assert.equal(app.generationSettings.getStrengthOverride(), 0.42);

    // 5. Cycle through ALL tabs + collapse/reopen sidebar and verify zero state reset!
    for (const tabId of [
      'dock-tab-essentials',
      'dock-tab-layers',
      'dock-tab-ai',
      'dock-tab-reference',
      'dock-tab-export',
      'dock-tab-reference',
      'dock-tab-reference', // collapse sidebar
      'dock-tab-essentials', // reopen sidebar
    ]) {
      doc.getElementById(tabId).click();
    }

    assert.equal(app.paletteStore.globalPrompt, 'hand-painted RPG icon, soft studio light');
    assert.equal(app.paletteStore.negativePrompt, 'blurry, photorealistic, text');
    assert.equal(globalInput.value, 'hand-painted RPG icon, soft studio light');
    assert.equal(negInput.value, 'blurry, photorealistic, text');
    assert.equal(app.paletteStore.activeMaterialId, activeMatId);
    assert.equal(activeName().textContent, 'Silk Ribbon');
    assert.equal(matPromptInput.value, 'glossy crimson silk ribbon with stitched hem');
    assert.equal(app.layerStore.activeLayerId, activeLayerId);
    assert.equal(app.paletteStore.referenceImage.image_png_base64, refB64Before);
    assert.equal(app.paletteStore.referenceImage.weight, 0.75);
    assert.equal(app.generationSettings.getStrengthOverride(), 0.42);

    // 6. Save .assetink.json -> wipe/reset live studio -> reload -> verify full DOM & store restoration!
    const savedJson = app.storage.serializeProjectToJson();
    app.engine.newDocument(256, 256);
    app.paletteStore.setGlobalPrompt('');
    app.paletteStore.setNegativePrompt('');
    app.paletteStore.setReferenceImage(null);
    app.generationSettings.reset();
    assert.equal(globalInput.value, '');
    assert.equal(app.paletteStore.referenceImage, null);

    // Keep globalInput focused across loadProject to verify Safari focus-retained reload sync!
    globalInput.focus();
    const decodePng = async () => ({ width: 512, height: 512, naturalWidth: 512, naturalHeight: 512 });
    const loadRes = await app.storage.loadProject(savedJson, { decodePng });
    assert.equal(loadRes.ok, true, `loadProject failed: ${loadRes.code || ''} ${loadRes.message || ''}`);

    assert.equal(app.paletteStore.globalPrompt, 'hand-painted RPG icon, soft studio light');
    assert.equal(app.paletteStore.negativePrompt, 'blurry, photorealistic, text');
    assert.equal(globalInput.value, 'hand-painted RPG icon, soft studio light');
    assert.equal(negInput.value, 'blurry, photorealistic, text');
    assert.equal(app.paletteStore.activeMaterialId, activeMatId);
    assert.equal(activeName().textContent, 'Silk Ribbon');
    assert.equal(matPromptInput.value, 'glossy crimson silk ribbon with stitched hem');
    assert.equal(app.layerStore.activeLayerId, activeLayerId);
    assert.equal(app.layerStore.getLayers().length, 2);
    assert.equal(app.paletteStore.referenceImage.image_png_base64, refB64Before);
    assert.equal(app.paletteStore.referenceImage.weight, 0.75);
    assert.equal(app.generationSettings.getStrengthOverride(), 0.42);
    assert.equal(doc.getElementById('dock-ref-dot').classList.contains('is-hidden'), false);
  });
});

// =============================================================================
// 5. Help Page, Sidecar 1069px Layout, & 0 Japanese Runtime Strings in web/
// =============================================================================

test('web/help.html documents updated Server & Global Prompt tabs, Sidecar 1069px panels stay shrink-safe, and runtime web/ contains 0 Japanese strings', () => {
  const helpHtml = readText(HELP_HTML_PATH);
  const css = readText(STYLES_CSS_PATH);

  // Help page covers new tab layout
  for (const needle of [
    '<strong>Palette Tab</strong>',
    '<strong>Object</strong>',
    'Highlight Objects',
    'Fill Tolerance',
    'Contiguous fill',
    'Layers Tab',
    'Server Tab (Rack Icon)',
    'Global Prompt Tab (Image Icon)',
    'Global Style Prompts',
    'Style Reference',
  ]) {
    assert.ok(helpHtml.includes(needle), `web/help.html must include "${needle}"`);
  }

  // Palette stack and panels stay overflow-safe inside 252px Sidecar sidebar at 1069px
  assert.match(css, /\.palette-stack\s*\{[\s\S]*?min-width:\s*0;[\s\S]*?max-width:\s*100%;/);
  assert.match(css, /\.sidebar\s*\{[\s\S]*?overflow-y:\s*auto;[\s\S]*?overflow-x:\s*hidden;/);

  // Zero Japanese characters in all runtime UI files touched or rendering studio chrome
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;
  const runtimeUiFiles = [
    INDEX_HTML_PATH,
    HELP_HTML_PATH,
    STYLES_CSS_PATH,
    path.join(WEB_DIR, 'src', 'app.js'),
    path.join(WEB_DIR, 'src', 'ui', 'workspaceChrome.js'),
    path.join(WEB_DIR, 'src', 'ui', 'tooltip.js'),
    path.join(WEB_DIR, 'src', 'canvas', 'palettePanel.js'),
    path.join(WEB_DIR, 'src', 'canvas', 'layersPanel.js'),
    path.join(WEB_DIR, 'src', 'editor', 'connectionPanel.js'),
    path.join(WEB_DIR, 'src', 'editor', 'index.js'),
    path.join(WEB_DIR, 'src', 'storage', 'storagePanel.js'),
  ];

  for (const filePath of runtimeUiFiles) {
    const content = readText(filePath);
    assert.equal(
      jpRe.test(content),
      false,
      `Runtime UI file ${path.relative(REPO_ROOT, filePath)} must contain zero Japanese characters`
    );
  }
});
