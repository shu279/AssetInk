/**
 * Automated Node.js UI verification suite for Issue #93:
 * Live Main Menu Project Library overlay, Auto-Save failure recovery,
 * GPU-preserving view/project switching, shared GPU controls, and English-only discipline.
 *
 * Covers:
 * 1. Startup Main Menu mount (with Editor mounted cleanly underneath), newest-first project cards
 *    (thumbnail, project name, last updated timestamp), New / Open / Inline Rename /
 *    Delete-with-exact-name-confirmation (preserving disk `.assetink.json` files), and
 *    `.assetink.json` import/export + corrupt file error safety.
 * 2. Top-left AssetInk brand button (#btn-project-menu) -> Main Menu -> project card
 *    preserving live canvas pixels/layers/prompts, flushing pending edits, and triggering
 *    0 GPU disconnects, 0 stops, and 0 starts/reconnects across Menu <-> Editor & project switches.
 * 3. Silent auto-save in the editor and library, with Retry and Export Project on failure.
 * 4. Shared GPU / Studio status (connected / starting / stopped, elapsed time, estimated cost)
 *    & manual Stop GPU button synced identically across Main Menu and Editor's Server tab,
 *    with zero auto-restart on project open or view switch.
 * 5. `web/src/editor/index.js` project-switch hooks (`cancelPendingRequests()`,
 *    `resetForProjectSwitch()`) preserving ConnectionManager + safe idempotent `destroy()`.
 * 6. Zero Japanese runtime strings across `web/` runtime UI files (`index.html`, `help.html`,
 *    `styles.css`, and `web/src/**`).
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

import { createAssetInkApp } from '../../web/src/app.js';
import {
  ProjectLibraryStore,
  createMemoryProjectLibraryAdapter,
  inspectForForbiddenSecrets,
} from '../../web/src/storage/projectLibraryStore.js';
import { WORKSPACE_VIEWS, SAVE_STATUSES } from '../../web/src/editor/projectSessionCoordinator.js';
import { CONNECTION_STATES } from '../../web/src/editor/connectionManager.js';
import {
  describeSharedGpuStatus,
  formatProjectTimestamp,
} from '../../web/src/ui/projectMenuView.js';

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

// =============================================================================
// Minimal Valid RGBA PNG Encoder & Mock DOM Harness (Matches Real web/index.html)
// =============================================================================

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

const PNG_CACHE = new Map();
function encodeSolidPngBase64(width, height, rgba = [0, 0, 0, 0]) {
  const key = `${width}x${height}:${rgba.join(',')}`;
  if (PNG_CACHE.has(key)) return PNG_CACHE.get(key);
  const w = Math.max(1, Math.floor(width || 1));
  const h = Math.max(1, Math.floor(height || 1));
  const ihdr = new Uint8Array(13);
  writeU32BE(ihdr, 0, w);
  writeU32BE(ihdr, 4, h);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = w * 4;
  const raw = new Uint8Array((stride + 1) * h);
  for (let y = 0; y < h; y += 1) {
    const rowOff = y * (stride + 1);
    raw[rowOff] = 0;
    if (rgba[0] || rgba[1] || rgba[2] || rgba[3]) {
      for (let x = 0; x < w; x += 1) {
        const px = rowOff + 1 + x * 4;
        raw[px] = rgba[0];
        raw[px + 1] = rgba[1];
        raw[px + 2] = rgba[2];
        raw[px + 3] = rgba[3];
      }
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
  const b64 = Buffer.from(out).toString('base64');
  PNG_CACHE.set(key, b64);
  return b64;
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
    this.hidden = this._attrs.has('hidden');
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
    else if (name === 'open') this.open = true;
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

  before(child) {
    const parent = this.parentNode;
    child.parentNode = parent;
    parent.children.splice(parent.children.indexOf(this), 0, child);
  }

  prepend(child) {
    if (child.parentNode && child.parentNode !== this) {
      child.parentNode.removeChild(child);
    }
    child.parentNode = this;
    this.children.unshift(child);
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

  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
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
    this._attrs.set('open', 'open');
  }

  close() {
    this.open = false;
    this._attrs.delete('open');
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

const flushMicrotasks = () => new Promise((resolve) => setTimeout(resolve, 10));

function createMockDecodePng() {
  return async (b64) => {
    const clean = b64.startsWith('data:image/png;base64,') ? b64.slice(22) : b64;
    const buf = Buffer.from(clean, 'base64');
    const width = buf.readUInt32BE(16);
    const height = buf.readUInt32BE(20);
    return { width, height, naturalWidth: width, naturalHeight: height };
  };
}

async function withMockProjectMenuApp(
  {
    width = 1280,
    height = 800,
    dpr = 2,
    libraryAdapter = null,
    studioSession = null,
    editorOptions = {},
    autoSaveDebounceMs = 30,
    now = null,
  } = {},
  fn
) {
  const html = readText(INDEX_HTML_PATH);
  const doc = buildMockDocumentFromHtml(html);

  const winListeners = new Map();
  const storageMap = new Map();
  const downloads = [];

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

  let clockMs = Date.parse('2027-01-01T09:00:00.000Z');
  const nowFn = now || (() => clockMs);
  const advanceClockMs = (deltaMs) => {
    clockMs += deltaMs;
    return clockMs;
  };

  const adapter = libraryAdapter || createMemoryProjectLibraryAdapter();
  const libraryStore = new ProjectLibraryStore({
    adapter,
    now: () => new Date(nowFn()),
  });

  const app = createAssetInkApp(doc, {
    libraryStore,
    studioSession,
    autoSaveDebounceMs,
    decodePng: createMockDecodePng(),
    downloadImpl: (jsonText, filename) => {
      downloads.push({ jsonText, filename });
      return { filename, byteLength: jsonText.length, downloaded: true };
    },
    editorOptions: {
      autoStartAutoPreview: false,
      ...editorOptions,
    },
    now: nowFn,
  });

  await flushMicrotasks();

  try {
    await fn({ app, doc, win, libraryStore, adapter, downloads, advanceClockMs });
  } finally {
    app.destroy();
    libraryStore.close();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

// =============================================================================
// 1. Main Menu Mount, Project Cards, CRUD, Delete Confirmation, & Import/Export
// =============================================================================

function assertCurrentCard(grid, current = grid.querySelector('.project-card')) {
  assert.ok(current);
  assert.equal(grid.querySelector('.project-card-active-badge'), null);
  for (const card of grid.querySelectorAll('.project-card')) {
    assert.equal(card.classList.contains('is-active'), card === current);
    assert.equal(card.getAttribute('aria-current'), card === current ? 'true' : null);
  }
}

test('New Project uses aspect ratios and resets orientation without changing the current project', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc }) => {
    app.projectMenu.openNewProjectDialog();
    const picker = doc.getElementById('menu-new-project-presets');
    const portrait = doc.getElementById('btn-new-project-portrait');
    const landscape = doc.getElementById('btn-new-project-landscape');
    const buttons = picker.querySelectorAll('button');
    const labels = () => buttons.map((button) => button.textContent);
    const selected = () => buttons.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.textContent);
    assert.equal(doc.getElementById('input-new-project-width'), null);
    assert.equal(doc.getElementById('input-new-project-height'), null);
    assert.deepEqual(labels(), ['1:1', '1:2', '2:3', '3:4', '4:5', '9:16', 'A4']);
    assert.deepEqual(selected(), ['1:1']);
    assert.equal(portrait.getAttribute('aria-pressed'), 'true');

    picker.querySelector('[data-ratio="2:3"]').querySelector('.project-ratio-shape').click();
    landscape.click();
    assert.equal(portrait.getAttribute('aria-pressed'), 'false');
    assert.equal(landscape.getAttribute('aria-pressed'), 'true');
    assert.deepEqual(labels(), ['1:1', '2:1', '3:2', '4:3', '5:4', '16:9', 'A4']);
    assert.deepEqual(selected(), ['3:2']);
    portrait.click();
    assert.deepEqual(selected(), ['2:3']);

    picker.querySelector('[data-ratio="A4"]').click();
    landscape.click();
    assert.ok((await app.projectMenu.submitNewProject()).ok);
    assert.deepEqual([app.layerStore.width, app.layerStore.height], [1024, 724]);
    await app.returnToProjectMenu();
    app.projectMenu.openNewProjectDialog();
    assert.deepEqual(selected(), ['1:1']);
    assert.equal(portrait.getAttribute('aria-pressed'), 'true');
    doc.getElementById('btn-cancel-new-project').click();
    assert.deepEqual([app.layerStore.width, app.layerStore.height], [1024, 724]);
  });
});

test('Main Menu mounts over the editor and supports thumbnail open, inline rename, confirmed delete and .assetink.json import/export', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore, downloads, advanceClockMs }) => {
    const menuView = doc.getElementById('project-menu-view');
    const cardGrid = doc.getElementById('project-card-grid');
    const emptyState = doc.getElementById('project-menu-empty');

    // Starts on Main Menu while Editor workspace remains mounted underneath
    assert.ok(menuView, '#project-menu-view mounted');
    const brand = menuView.querySelector('.project-menu-brand');
    assert.ok(brand.querySelector('.project-menu-logo'));
    assert.equal(brand.querySelector('.project-menu-title').textContent, 'AssetInk');
    assert.equal(brand.querySelector('.project-menu-subtitle'), null);
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(menuView.classList.contains('is-hidden'), false);
    assert.ok(doc.getElementById('display-canvas'), 'Editor canvas remains mounted underneath');
    assert.ok(doc.getElementById('inspector-sidebar'), 'Editor sidebar remains mounted underneath');
    assert.equal(emptyState.classList.contains('is-hidden'), false, 'Empty state shown when 0 projects');

    for (const id of ['btn-menu-import', 'btn-empty-import-project']) {
      assert.equal(doc.getElementById(id).textContent, 'Import Project', id);
    }
    assert.equal(doc.getElementById('btn-menu-save-backup').textContent, 'Export Project');
    assert.equal(doc.getElementById('btn-topbar-save-backup').getAttribute('aria-label'), 'Export Project');
    assert.equal(doc.getElementById('storage-btn-load-project'), null, 'Project import lives on Home screen, not editor sidebar');
    assert.equal(doc.getElementById('storage-btn-save-project'), null, 'Project export lives on Home screen, not editor sidebar');

    // 1. Create Project "Potion" via New Project dialog
    doc.getElementById('btn-menu-new-project').click();
    const newDialog = doc.getElementById('menu-new-project-dialog');
    assert.equal(newDialog.open, true);
    doc.getElementById('input-new-project-name').value = 'Potion';
    await app.projectMenu.submitNewProject();

    assert.equal(newDialog.open, false);
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(menuView.classList.contains('is-hidden'), true);
    assert.equal(doc.getElementById('active-project-name').textContent, 'Potion');

    // The library sets the canvas size without adding a dimension badge to the editor.
    assert.equal(doc.getElementById('btn-new-canvas'), null);
    assert.equal(doc.getElementById('new-canvas-dialog'), null);
    assert.equal(doc.getElementById('doc-badge'), null);
    assert.equal(app.layerStore.width, 1024);
    assert.equal(app.layerStore.height, 1024);
    assert.equal(app.projectSession.activeProjectId, (await libraryStore.listProjects())[0].id);
    assert.equal(app.projectMenu.isAnyModalOpen(), false);

    // Edit Potion prompt & add a 2nd layer, then return to Main Menu via top-left brand button
    app.paletteStore.setGlobalPrompt('magical glass potion bottle');
    app.engine.addLayer();
    advanceClockMs(60_000);
    doc.getElementById('btn-project-menu').click();
    await flushMicrotasks();

    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(menuView.classList.contains('is-hidden'), false);

    // 2. Create a 2nd project "Gem" so newest-first order puts Gem before Potion
    advanceClockMs(60_000);
    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Gem';
    newDialog.querySelector('[data-ratio="1:2"]').click();
    await app.projectMenu.submitNewProject();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(doc.getElementById('doc-badge'), null);
    assert.equal(app.layerStore.width, 512);
    assert.equal(app.layerStore.height, 1024);
    assert.equal(app.layerStore.getLayers().length, 1);
    assert.equal(app.paletteStore.globalPrompt, '');

    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();

    const cards = cardGrid.querySelectorAll('.project-card');
    assert.equal(cards.length, 2, 'Two project cards rendered');
    assert.equal(doc.getElementById('menu-project-count'), null);
    assertCurrentCard(cardGrid, cards[0]);
    assert.equal(cards[0].querySelector('.project-card-name').textContent, 'Gem', 'Newest project sorted first');
    assert.equal(cards[1].querySelector('.project-card-name').textContent, 'Potion');

    // Every card renders thumbnail <img>, project name, and last updated timestamp
    for (const card of cards) {
      assert.equal(card.querySelector('.project-card-dims'), null);
      const thumb = card.querySelector('.project-card-thumb');
      const updated = card.querySelector('.project-card-updated');
      assert.ok(thumb && (thumb.getAttribute('src') || '').startsWith('data:image/png;base64,'), 'Card renders inline PNG thumbnail');
      assert.ok(updated && updated.textContent.trim().length > 0, 'Card renders formatted updated timestamp');
      assert.ok((updated.getAttribute('data-updated-at') || '').includes('2027-'), 'Card stores ISO timestamp');
      const name = card.querySelector('.project-card-name').textContent;
      assert.equal(card.textContent, name + updated.textContent + 'ExportDelete');
      const actions = card.querySelector('.project-card-actions').querySelectorAll('button');
      assert.deepEqual(actions.map((button) => button.textContent), ['Export', 'Delete']);
      assert.equal(card.querySelector('[data-action="duplicate"]'), null);
      assert.equal(card.querySelector('[data-action="rename"]'), null);
    }

    // 3. Open "Potion" from its card -> restores 1024x1024, 2 layers, and prompt cleanly
    const potionId = cards[1].getAttribute('data-project-id');
    cards[1].querySelector('.project-card-thumb-btn').click();
    await flushMicrotasks();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(app.layerStore.width, 1024);
    assert.equal(app.layerStore.getLayers().length, 2);
    assert.equal(app.paletteStore.globalPrompt, 'magical glass potion bottle');
    assert.equal(doc.getElementById('active-project-name').textContent, 'Potion');

    // Return to Menu for Rename / Export / Import / Delete checks
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();

    // 4. Rename "Potion" -> "Healing Potion"
    const potionCard = cardGrid.querySelector(`[data-project-id="${potionId}"]`);
    assertCurrentCard(cardGrid, potionCard);
    potionCard.querySelector('.project-card-name').dispatchEvent({ type: 'dblclick' });
    const input = potionCard.querySelector('.project-card-name-input');
    assert.equal(input.value, 'Potion');
    assert.equal(doc.activeElement, input);
    assert.equal(app.projectMenu.isAnyModalOpen(), false);
    input.value = 'Healing Potion';
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    await flushMicrotasks();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(doc.getElementById('active-project-name').textContent, 'Healing Potion');
    assert.equal((await libraryStore.getProject(potionId)).name, 'Healing Potion');
    assert.equal((await libraryStore.listProjects()).length, 2);

    // 5. Export `.assetink.json` from card and re-import via Import handler (verify zero secrets)
    const exportBtn = cardGrid.querySelector(`[data-project-id="${potionId}"]`).querySelector('[data-action="export"]');
    assert.equal(exportBtn.textContent, 'Export');
    assert.equal(exportBtn.getAttribute('aria-label'), 'Export — Healing Potion');
    exportBtn.click();
    await flushMicrotasks();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(downloads.length, 1);
    assert.match(downloads[0].filename, /\.assetink\.json$/);
    const parsedExport = JSON.parse(downloads[0].jsonText);
    assert.equal(inspectForForbiddenSecrets(parsedExport).clean, true);
    assert.equal(parsedExport.layers.length, 2);

    const impRes = await app.projectMenu.handleImportFile(downloads[0].jsonText, {
      name: 'Imported Potion.assetink.json',
    });
    assert.equal(impRes.ok, true);
    assert.equal(impRes.project.name, 'Imported Potion');
    assert.equal((await libraryStore.listProjects()).length, 3);

    // Corrupt `.assetink.json` import shows error banner without mutating library
    const badImp = await app.projectMenu.handleImportFile('{broken json', { name: 'corrupt.assetink.json' });
    assert.equal(badImp.ok, false);
    assert.equal(doc.getElementById('menu-feedback-banner').classList.contains('is-error'), true);
    assert.equal((await libraryStore.listProjects()).length, 3);

    // 6. Delete with explicit project name confirmation dialog (cancel preserves; confirm deletes ONLY target)
    const gemRecord = (await libraryStore.listProjects()).find((p) => p.name === 'Gem');
    const delPrompt = await app.projectMenu.openDeleteDialog(gemRecord.id);
    const deleteDialog = doc.getElementById('menu-delete-dialog');
    assert.equal(deleteDialog.open, true);
    assert.equal(delPrompt.projectName, 'Gem');
    assert.equal(doc.getElementById('delete-dialog-project-name').textContent, 'Gem');
    assert.match(doc.getElementById('delete-dialog-title').textContent, /Gem/);
    assert.match(
      doc.getElementById('delete-dialog-message').textContent,
      /\.assetink\.json.*not be deleted/i,
      'Delete dialog must clearly state exported .assetink.json files on disk are not deleted'
    );

    // Cancel first -> Gem stays intact
    doc.getElementById('btn-cancel-delete-project').click();
    assert.equal(deleteDialog.open, false);
    assert.equal((await libraryStore.listProjects()).length, 3);

    // Re-open and confirm delete -> removes ONLY Gem
    await app.projectMenu.openDeleteDialog(gemRecord.id);
    const delRes = await app.projectMenu.confirmDeleteProject();
    assert.equal(delRes.deleted, true);
    assert.equal(delRes.externalFilesTouched, false);
    assert.equal(deleteDialog.open, false);
    const remaining = await libraryStore.listProjects();
    assert.equal(remaining.length, 2);
    assert.equal(remaining.some((p) => p.id === gemRecord.id), false);
    assert.equal(remaining.some((p) => p.id === potionId), true);
  });
});

test('Double-tapping a project name supports IME input, cancel, blank names and saving on focus loss', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore }) => {
    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Crystal';
    await app.projectMenu.submitNewProject();
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    const grid = doc.getElementById('project-card-grid');
    const title = grid.querySelector('.project-card-name');
    const tap = (timeStamp) => title.dispatchEvent({ type: 'click', detail: 1, pointerType: 'touch', timeStamp });
    tap(100);
    assert.equal(grid.querySelector('.project-card-name-input'), null);
    tap(250);
    const input = grid.querySelector('.project-card-name-input');
    assert.equal(doc.activeElement, input);
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    input.value = 'Gem';
    await app.projectMenu.refreshProjects();
    assert.equal(grid.querySelector('.project-card-name-input'), input, 'Refreshing cards preserves the draft');
    assert.equal(input.value, 'Gem');
    input.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: true });
    await flushMicrotasks();
    assert.equal(grid.querySelector('.project-card-name-input'), input);
    input.dispatchEvent({ type: 'keydown', key: 'Escape' });
    await flushMicrotasks();
    assert.equal(grid.querySelector('.project-card-name-input'), null);
    assert.equal(grid.querySelector('.project-card-name').textContent, 'Crystal');

    // Keyboard activation generates a click without a pointer click count.
    for (const [value, expected] of [['   ', 'Crystal'], ['  Blue Crystal  ', 'Blue Crystal']]) {
      grid.querySelector('.project-card-name').dispatchEvent({ type: 'click', detail: 0 });
      const edit = grid.querySelector('.project-card-name-input');
      edit.value = value;
      edit.blur();
      await flushMicrotasks();
      assert.equal(grid.querySelector('.project-card-name-input'), null);
      assert.equal(grid.querySelector('.project-card-name').textContent, expected);
      assert.equal((await libraryStore.getProject(app.projectSession.activeProjectId)).name, expected);
    }
  });
});

// =============================================================================
// 2. Top-Left Brand Button -> Main Menu -> project card + 0 GPU Disconnects
// =============================================================================

function assertSilentAutoSave(doc) {
  for (const id of ['topbar-save-status', 'menu-save-bar']) {
    assert.ok(doc.getElementById(id).classList.contains('is-hidden'), id);
  }
  for (const id of ['topbar-save-text', 'menu-save-text']) {
    assert.equal(doc.getElementById(id).textContent, '', id);
  }
}

test('A visited canvas has a card without a save label or a blank project in storage', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore }) => {
    const grid = doc.getElementById('project-card-grid');
    assert.equal(doc.getElementById('menu-project-count'), null);
    assert.equal(doc.getElementById('btn-menu-return-editor'), null);
    assert.equal(doc.getElementById('btn-menu-export-backup'), null);
    assert.equal(grid.querySelectorAll('.project-card').length, 0);
    assert.ok(doc.getElementById('menu-save-bar').classList.contains('is-hidden'));
    app.projectSession.captureCurrentThumbnail = () => null;
    app.returnToEditor();
    assertSilentAutoSave(doc);
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assert.equal(grid.querySelectorAll('.project-card').length, 1);
    assertCurrentCard(grid);
    assert.equal(grid.querySelector('.project-card-name').textContent, 'Untitled Project');
    assert.equal(grid.querySelector('.project-card-thumb-btn').getAttribute('aria-label'), 'Open Untitled Project');
    assert.equal(grid.querySelector('.project-card-thumb-btn').textContent, '', 'Missing thumbnails have no size label');
    assert.equal(grid.querySelector('.project-card-meta'), null);
    assert.equal(grid.querySelector('.project-card-updated'), null);
    assert.ok(doc.getElementById('project-menu-empty').classList.contains('is-hidden'));
    assert.equal((await libraryStore.listProjects()).length, 0);
    assert.equal(grid.querySelector('.project-card-actions'), null);
    grid.querySelector('.project-card-thumb-btn').click();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    app.engine.addLayer();
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assert.equal((await libraryStore.listProjects()).length, 1);
    assert.equal(grid.querySelectorAll('.project-card').length, 1);
    assertCurrentCard(grid);
    assert.ok(grid.querySelector('[data-action="export"]'));
  });
});

test('Only the icon needs a library hint; project names and labeled buttons speak for themselves', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc }) => {
    const icon = doc.getElementById('btn-project-menu');
    assert.equal(icon.getAttribute('data-tooltip-title'), 'Return to Library');
    assert.equal(icon.getAttribute('aria-label'), 'Return to Library');
    assert.equal(icon.getAttribute('data-tooltip-desc'), null);

    for (const id of [
      'active-project-name', 'btn-menu-new-project',
      'btn-menu-import', 'topbar-save-pill', 'menu-save-pill',
    ]) {
      const control = doc.getElementById(id);
      for (const attr of ['title', 'data-tooltip-title', 'data-tooltip-desc']) {
        assert.equal(control.getAttribute(attr), null, id + ' should not repeat its label');
      }
    }

    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Crystal Sword';
    await app.projectMenu.submitNewProject();
    const name = doc.getElementById('active-project-name');
    assert.equal(name.textContent, 'Crystal Sword');
    assert.ok(name.classList.contains('project-title'));
    assert.equal(name.classList.contains('badge'), false);
    assert.equal(name.getAttribute('aria-label'), null);
    assert.equal(name.getAttribute('aria-description'), 'Double-click to rename');
    name.dispatchEvent({ type: 'click', detail: 1, pointerType: 'mouse' });
    await flushMicrotasks();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(name.hidden, false);
    icon.click();
    await flushMicrotasks();
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(doc.querySelector('.project-card-name').textContent, 'Crystal Sword');
    assert.ok(doc.getElementById('menu-save-bar').classList.contains('is-hidden'));
  });
});

test('Editor title changes in place without losing artwork or edits during autosave', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore, adapter }) => {
    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Sword';
    await app.projectMenu.submitNewProject();
    const id = app.projectSession.activeProjectId;
    const name = doc.getElementById('active-project-name');
    const edit = () => {
      name.dispatchEvent({ type: 'dblclick' });
      const input = doc.activeElement;
      assert.equal(input.tagName, 'INPUT');
      assert.equal(input.value, 'Sword');
      assert.equal(input.getAttribute('maxlength'), '120');
      return input;
    };
    const draft = edit();
    draft.value = 'Shield';
    app.engine.addLayer();
    const layer = app.layerStore.activeLayerId;
    const save = app.projectSession.flushAutoSave();
    assert.equal(draft.value, 'Shield');
    draft.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: true });
    assert.equal(name.hidden, true);
    draft.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(name.textContent, 'Sword');
    assert.equal(name.hidden, false);
    await save;
    const blank = edit();
    blank.value = '   ';
    blank.blur();
    assert.equal(name.textContent, 'Sword');
    const input = edit();
    input.value = '  Crystal Sword  ';
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    await flushMicrotasks();
    assert.equal(name.textContent, 'Crystal Sword');
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(app.projectSession.activeProjectId, id);
    assert.equal(app.layerStore.activeLayerId, layer);
    assert.equal((await libraryStore.getProject(id)).name, 'Crystal Sword');
    assert.equal(app.projectSession.activeProjectName, 'Crystal Sword');
    assert.equal(app.storage.panel, null, 'Editor sidebar omits legacy .assetink.json storage panel');

    const tap = timeStamp => name.dispatchEvent({ type: 'click', pointerType: 'touch', timeStamp, detail: 1 });
    tap(500);
    assert.equal(name.hidden, false);
    tap(650);
    doc.activeElement.value = 'New Sword';
    doc.activeElement.blur();
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assert.equal(doc.querySelector('.project-card-name').textContent, 'New Sword');
    assert.equal((await libraryStore.listProjects()).length, 1);

    app.returnToEditor();
    const put = adapter.put;
    adapter.put = async () => { throw new Error('write failed'); };
    name.dispatchEvent({ type: 'click', detail: 0 });
    doc.activeElement.value = 'Not saved';
    doc.activeElement.blur();
    await flushMicrotasks();
    adapter.put = put;
    assert.equal(doc.getElementById('project-name-error').hidden, false);
    assert.equal(name.textContent, 'New Sword');
    assert.equal((await libraryStore.getProject(id)).name, 'New Sword');
    name.dispatchEvent({ type: 'dblclick' });
    doc.activeElement.value = 'Saved again';
    doc.activeElement.blur();
    await app.returnToProjectMenu();
    assert.equal((await libraryStore.getProject(id)).name, 'Saved again');
  });
});

test('A canvas press commits a scratch title without needing a focus change', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore }) => {
    app.returnToEditor();
    const title = doc.getElementById('active-project-name');
    title.dispatchEvent({ type: 'dblclick' });
    doc.activeElement.value = 'Scratch';
    doc.getElementById('display-canvas').dispatchEvent({ type: 'pointerdown', button: 1, pointerId: 3 });
    assert.equal(title.hidden, false);
    await app.returnToProjectMenu();
    assert.deepEqual((await libraryStore.listProjects()).map(p => p.name), ['Scratch']);
  });
});

test('A title rename during autosave preserves both updates in the library', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, adapter, libraryStore }) => {
    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Sword';
    await app.projectMenu.submitNewProject();
    const id = app.projectSession.activeProjectId;
    const title = doc.getElementById('active-project-name');
    const put = adapter.put.bind(adapter);
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    adapter.put = async record => {
      if (record.name === 'Sword') await gate;
      return put(record);
    };
    app.engine.addLayer();
    const save = app.projectSession.flushAutoSave();
    await flushMicrotasks();
    title.dispatchEvent({ type: 'dblclick' });
    doc.activeElement.value = 'Dagger';
    doc.activeElement.blur();
    await flushMicrotasks();
    release();
    await save;
    await app.returnToProjectMenu();
    const saved = await libraryStore.getProject(id);
    assert.equal(saved.name, 'Dagger');
    assert.equal(saved.layerCount, 2);
    assert.equal(title.textContent, saved.name);
  });
});

test('Top-left AssetInk brand icon -> Main Menu -> project card preserves live artwork and triggers 0 GPU disconnects/stops/starts', async () => {
  let connectCount = 0;
  let disconnectCount = 0;
  let stopGenCount = 0;
  let studioStopCount = 0;
  let studioStartCount = 0;

  const mockStudio = {
    _state: {
      state: 'ready',
      session: 'sess-gpu-01',
      seconds: 90,
      estimatedUsd: 0.10,
      hourlyUsd: 4.05,
      diskMonthlyUsd: 13.0,
      remaining: 1710,
      maxMinutes: 120,
      message: '',
    },
    getState() {
      return { ...this._state };
    },
    async start() {
      studioStartCount += 1;
      return this.getState();
    },
    async stop() {
      studioStopCount += 1;
      this._state = { ...this._state, state: 'off', session: null };
      return this.getState();
    },
  };

  await withMockProjectMenuApp(
    {
      studioSession: mockStudio,
      editorOptions: {
        apiClient: {
          checkHealth: async () => ({
            status: 'ready',
            data: { server_kind: 'gpu', gpu: { available: true, device_name: 'NVIDIA A100' } },
          }),
          getCapabilities: async () => ({ data: {} }),
        },
      },
    },
    async ({ app, doc }) => {
      const conn = app.connectionManager;
      const origConnect = conn.connect.bind(conn);
      const origDisconnect = conn.disconnect.bind(conn);
      const origStopGen = conn.stopGeneration.bind(conn);

      await origConnect();
      assert.equal(conn.isConnected(), true);

      conn.connect = async (...args) => {
        connectCount += 1;
        return origConnect(...args);
      };
      conn.disconnect = (...args) => {
        disconnectCount += 1;
        return origDisconnect(...args);
      };
      conn.stopGeneration = async (...args) => {
        stopGenCount += 1;
        return origStopGen(...args);
      };

      // Create & open a project, edit it, and leave an edit in progress
      doc.getElementById('btn-menu-new-project').click();
      doc.getElementById('input-new-project-name').value = 'Crystal Sword';
      await app.projectMenu.submitNewProject();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);

      app.paletteStore.setGlobalPrompt('enchanted crystal sword');
      app.engine.addLayer();
      const layerCountBefore = app.layerStore.getLayers().length;
      const epochBefore = conn.getConnectionEpoch();

      // Click top-left AssetInk brand icon -> flushes auto-save & opens Main Menu WITHOUT touching GPU
      doc.getElementById('btn-project-menu').click();
      await flushMicrotasks();

      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
      assert.equal(doc.getElementById('project-menu-view').classList.contains('is-hidden'), false);
      assert.equal(conn.isConnected(), true, 'GPU connection remains live on Main Menu');
      assert.equal(conn.getConnectionEpoch(), epochBefore);

      // Click the thumbnail -> resumes live artwork with zero data loss and 0 GPU transitions
      doc.querySelector('.project-card-thumb-btn').click();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
      assert.equal(doc.getElementById('project-menu-view').classList.contains('is-hidden'), true);
      assert.equal(app.layerStore.getLayers().length, layerCountBefore);
      assert.equal(app.paletteStore.globalPrompt, 'enchanted crystal sword');

      assert.equal(connectCount, 0, '0 GPU starts/reconnects during Menu <-> Editor');
      assert.equal(disconnectCount, 0, '0 GPU disconnects during Menu <-> Editor');
      assert.equal(stopGenCount, 0, '0 generation stops when no jobs were running');
      assert.equal(studioStartCount, 0, '0 Studio VM starts');
      assert.equal(studioStopCount, 0, '0 Studio VM stops');
    }
  );
});

// =============================================================================
// 3. Silent auto-save and failure recovery
// =============================================================================

test('Auto-save stays silent and only shows Retry and Export Project on failure', async () => {
  const baseAdapter = createMemoryProjectLibraryAdapter();
  let shouldFailPut = false;
  let putPauseGate = null;

  const controlledAdapter = {
    ...baseAdapter,
    async put(record) {
      if (putPauseGate) {
        const gate = putPauseGate;
        putPauseGate = null;
        gate.notifyEntered();
        await gate.waitForRelease;
      }
      if (shouldFailPut) {
        const err = new Error('Storage quota exceeded');
        err.name = 'QuotaExceededError';
        throw err;
      }
      return baseAdapter.put(record);
    },
  };

  await withMockProjectMenuApp(
    { libraryAdapter: controlledAdapter, autoSaveDebounceMs: 25 },
    async ({ app, doc, downloads }) => {
      // Create & open a project
      doc.getElementById('btn-menu-new-project').click();
      doc.getElementById('input-new-project-name').value = 'Shield';
      const createRes = await app.projectMenu.submitNewProject();
      assert.equal(createRes.ok, true, `Create Shield failed: ${createRes.error?.message || createRes.reason}`);

      const topbarSavePill = doc.getElementById('topbar-save-pill');
      const topbarSaveText = doc.getElementById('topbar-save-text');
      const btnTopbarRetry = doc.getElementById('btn-topbar-save-retry');
      const btnTopbarBackup = doc.getElementById('btn-topbar-save-backup');
      const menuSaveText = doc.getElementById('menu-save-text');
      const btnMenuRetry = doc.getElementById('btn-menu-save-retry');
      const btnMenuBackup = doc.getElementById('btn-menu-save-backup');

      // 1. Pause a write and check the toolbar before, during, and after saving.
      let notifyEntered;
      let releasePut;
      const enteredPromise = new Promise((r) => {
        notifyEntered = r;
      });
      const waitForRelease = new Promise((r) => {
        releasePut = r;
      });
      putPauseGate = { notifyEntered, waitForRelease };

      app.paletteStore.setGlobalPrompt('ornate heraldic shield');
      assertSilentAutoSave(doc);
      const flushPromise = app.projectSession.flushAutoSave({ trigger: 'test_saving_state' });
      await enteredPromise;

      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.SAVING);
      assertSilentAutoSave(doc);
      assert.equal(topbarSavePill.getAttribute('data-save-status'), 'saving');

      // Release write -> transitions to "Saved"
      releasePut();
      await flushPromise;

      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.SAVED);
      assertSilentAutoSave(doc);
      assert.equal(topbarSavePill.getAttribute('data-save-status'), 'saved');
      assert.equal(btnTopbarRetry.classList.contains('is-hidden'), true);
      assert.equal(btnTopbarBackup.classList.contains('is-hidden'), true);

      // 2. Simulate QuotaExceededError on next edit -> NEVER show "Saved", show Retry + Export backup
      shouldFailPut = true;
      app.paletteStore.setGlobalPrompt('golden phoenix crest shield');
      app.engine.addLayer();
      const failRes = await app.projectSession.flushAutoSave({ trigger: 'test_quota_failure' });
      assert.equal(failRes.ok, false);
      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.FAILED);

      assert.equal(topbarSaveText.textContent, 'Save failed');
      assert.ok(!doc.getElementById('topbar-save-status').classList.contains('is-hidden'));
      assert.equal(topbarSavePill.getAttribute('data-save-status'), 'failed');
      assert.match(topbarSavePill.getAttribute('data-tooltip-title'), /quota|storage/i);
      assert.equal(doc.getElementById('menu-save-pill').getAttribute('data-tooltip-title'), null);
      assert.equal(btnTopbarRetry.classList.contains('is-hidden'), false, 'Topbar Retry button visible on failure');
      assert.equal(btnTopbarBackup.classList.contains('is-hidden'), false, 'Topbar Export backup button visible on failure');

      assert.equal(menuSaveText.textContent, 'Save failed');
      assert.ok(!doc.getElementById('menu-save-bar').classList.contains('is-hidden'));
      assert.equal(btnMenuRetry.classList.contains('is-hidden'), false, 'Main Menu Retry button visible on failure');
      assert.equal(btnMenuBackup.classList.contains('is-hidden'), false, 'Main Menu Export backup button visible on failure');

      // Live canvas artwork & prompt remain 100% preserved
      assert.equal(app.paletteStore.globalPrompt, 'golden phoenix crest shield');
      assert.equal(app.layerStore.getLayers().length, 2);

      // Clicking topbar Export Project downloads live artwork backup cleanly even while storage fails
      btnTopbarBackup.click();
      assert.equal(downloads.length, 1);
      assert.match(downloads[0].filename, /Shield\.assetink\.json$/);
      const backupObj = JSON.parse(downloads[0].jsonText);
      assert.equal(backupObj.palette.globalPrompt, 'golden phoenix crest shield');
      assert.equal(backupObj.layers.length, 2);
      assert.equal(inspectForForbiddenSecrets(backupObj).clean, true);

      // One live card replaces the older stored version until the write succeeds.
      const activeId = app.projectSession.activeProjectId;
      await app.returnToProjectMenu();
      await app.projectMenu.refreshProjects();
      const grid = doc.getElementById('project-card-grid');
      assert.equal(grid.querySelectorAll('.project-card').length, 1);
      assert.equal(grid.querySelector('.project-card').getAttribute('data-project-id'), activeId);
      assertCurrentCard(grid);
      assert.equal(grid.querySelector('.project-card-dims'), null);
      assert.equal(grid.querySelector('.project-card-meta'), null);
      assert.equal(grid.querySelector('.project-card-actions'), null);
      assert.equal(grid.querySelector('[data-action="export"]'), null);
      grid.querySelector('.project-card-thumb-btn').click();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
      assert.equal(app.paletteStore.globalPrompt, 'golden phoenix crest shield');
      assert.equal(app.layerStore.getLayers().length, 2);

      // 3. Free storage and click Retry -> recovers cleanly to "Saved" and hides recovery buttons
      shouldFailPut = false;
      btnTopbarRetry.click();
      await flushMicrotasks();

      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.SAVED);
      assertSilentAutoSave(doc);
      assert.equal(topbarSavePill.getAttribute('data-tooltip-title'), null);
      assert.equal(topbarSavePill.getAttribute('aria-description'), null);
      assert.equal(btnTopbarRetry.classList.contains('is-hidden'), true);
      assert.equal(btnTopbarBackup.classList.contains('is-hidden'), true);
      assert.equal(btnMenuRetry.classList.contains('is-hidden'), true);
      assert.equal(btnMenuBackup.classList.contains('is-hidden'), true);
    }
  );
});

// =============================================================================
// 4. Shared GPU Status & Manual Stop Synced Across Main Menu & Editor Server Tab
// =============================================================================

test('Shared GPU status (starting / connected / stopped, elapsed, no cost or manual-stop note) and Stop GPU button stay synced across Menu and Editor with zero auto-restart', async () => {
  const studioListeners = new Set();
  let startCalls = 0;
  let stopCalls = 0;
  let studioState = {
    state: 'starting',
    session: 'sess-a100',
    seconds: 120,
    estimatedUsd: 0.14,
    hourlyUsd: 4.05,
    diskMonthlyUsd: 13.0,
    remaining: 1800,
    maxMinutes: 120,
    message: 'Starting the saved A100…',
  };

  const emitStudio = (next) => {
    studioState = { ...studioState, ...next };
    for (const fn of studioListeners) fn({ ...studioState });
  };

  const mockStudio = {
    getState: () => ({ ...studioState }),
    subscribe(fn) {
      studioListeners.add(fn);
      return () => studioListeners.delete(fn);
    },
    async start() {
      startCalls += 1;
      emitStudio({ state: 'ready', session: 'sess-a100-new' });
      return this.getState();
    },
    async stop({ reason = 'manual' } = {}) {
      stopCalls += 1;
      emitStudio({ state: 'off', session: null, reason, message: '' });
      return this.getState();
    },
  };

  await withMockProjectMenuApp(
    {
      studioSession: mockStudio,
      editorOptions: {
        apiClient: {
          checkHealth: async () => ({
            status: 'ready',
            data: { server_kind: 'gpu', gpu: { available: true, device_name: 'NVIDIA A100' } },
          }),
          getCapabilities: async () => ({ data: {} }),
        },
      },
    },
    async ({ app, doc }) => {
      const gpuBar = doc.getElementById('menu-gpu-bar');
      const gpuStatusText = doc.getElementById('menu-gpu-status-text');
      const gpuElapsed = doc.getElementById('menu-gpu-elapsed');
      const gpuNote = doc.getElementById('menu-gpu-note');
      const btnMenuGpuStop = doc.getElementById('btn-menu-gpu-stop');
      const editorTopbarStatusText = doc.getElementById('editor-topbar-status-text');
      const editorInfoConn = doc.getElementById('editor-info-conn');

      const menu = doc.getElementById('project-menu-view');
      const footer = menu.querySelector('.project-menu-footer');
      const body = menu.querySelector('.project-menu-body');
      assert.equal(footer.parentNode, menu);
      assert.ok([...menu.children].indexOf(footer) > [...menu.children].indexOf(body));
      assert.equal(gpuBar.parentNode, footer);
      assert.equal(doc.getElementById('btn-menu-server-settings'), null);
      assert.ok(doc.getElementById('dock-tab-ai'), 'Server settings remain in the editor');
      assert.equal(footer.querySelector('#btn-menu-gpu-stop'), btnMenuGpuStop);
      assert.equal(btnMenuGpuStop.getAttribute('data-tooltip-placement'), 'top');

      // 1. Starting phase reflected in the library footer (no estimated cost)
      assert.equal(gpuStatusText.textContent, 'Starting GPU...');
      assert.equal(gpuBar.classList.contains('is-starting'), true);
      assert.equal(gpuElapsed.textContent, '00:02:00');
      assert.equal(doc.getElementById('menu-gpu-cost'), null);
      assert.doesNotMatch(gpuBar.textContent, /≈|\$/);
      assert.equal(btnMenuGpuStop.disabled, false);
      assert.equal(btnMenuGpuStop.classList.contains('is-hidden'), false);

      // 2. Transition to Ready + Connected on ConnectionManager
      await app.connectionManager.connect();
      emitStudio({
        state: 'ready',
        seconds: 360,
        estimatedUsd: 0.41,
        remaining: 1740,
        message: '',
      });

      assert.equal(gpuStatusText.textContent, 'GPU Connected');
      assert.equal(gpuBar.classList.contains('is-ready'), true);
      assert.equal(gpuElapsed.textContent, '00:06:00');
      assert.equal(doc.getElementById('menu-gpu-cost'), null);
      assert.doesNotMatch(gpuBar.textContent, /≈|\$/);
      assert.equal(btnMenuGpuStop.disabled, false);
      assert.match(editorTopbarStatusText.textContent, /Connected/);

      // 3. Click Stop GPU from Main Menu -> immediately stops Studio AND disconnects Editor Server tab!
      btnMenuGpuStop.click();
      await flushMicrotasks();

      assert.equal(stopCalls, 1);
      assert.equal(gpuStatusText.textContent, 'GPU Stopped');
      assert.equal(gpuBar.classList.contains('is-stopped'), true);
      assert.equal(gpuNote.textContent, '');
      assert.equal(gpuNote.classList.contains('is-hidden'), true);
      assert.doesNotMatch(gpuBar.textContent, /Stopped manually|≈|\$/);
      assert.equal(btnMenuGpuStop.disabled, true);
      assert.equal(btnMenuGpuStop.classList.contains('is-hidden'), true);
      assert.equal(app.connectionManager.connectionState, CONNECTION_STATES.DISCONNECTED);
      assert.equal(editorTopbarStatusText.textContent, 'Offline');
      assert.equal(editorInfoConn.textContent, 'Offline');

      // 4. Creating/opening a project or switching views NEVER auto-restarts paid GPU!
      doc.getElementById('btn-menu-new-project').click();
      doc.getElementById('input-new-project-name').value = 'Offline Gem';
      await app.projectMenu.submitNewProject();
      await app.returnToProjectMenu();
      doc.querySelector('.project-card-thumb-btn').click();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);

      assert.equal(startCalls, 0, 'Opening projects & switching views must NEVER auto-restart GPU');
      assert.equal(app.connectionManager.connectionState, CONNECTION_STATES.DISCONNECTED);
      assert.equal(gpuStatusText.textContent, 'GPU Stopped');
    }
  );
});

// =============================================================================
// 5. Editor Project-Switch Hooks & Safe Idempotent destroy()
// =============================================================================

test('web/src/editor/index.js exposes cancelPendingRequests() & resetForProjectSwitch() without disconnecting GPU and keeps destroy() idempotent', async () => {
  let stopGenerationCalls = 0;
  let disconnectCalls = 0;

  await withMockProjectMenuApp(
    {
      editorOptions: {
        apiClient: {
          checkHealth: async () => ({
            status: 'ready',
            data: { server_kind: 'gpu', gpu: { available: true, device_name: 'NVIDIA A100' } },
          }),
          getCapabilities: async () => ({ data: {} }),
        },
      },
    },
    async ({ app }) => {
      assert.equal(typeof app.editor.cancelPendingRequests, 'function');
      assert.equal(typeof app.editor.resetForProjectSwitch, 'function');

      await app.connectionManager.connect();
      assert.equal(app.connectionManager.isConnected(), true);

      const origDisconnect = app.connectionManager.disconnect.bind(app.connectionManager);
      app.connectionManager.disconnect = (...args) => {
        disconnectCalls += 1;
        return origDisconnect(...args);
      };
      app.connectionManager.getActiveJobs = () => [{ requestId: 'req-inflight-1' }];
      app.connectionManager.stopGeneration = async () => {
        stopGenerationCalls += 1;
        return { count: 1 };
      };

      // Activate selection to confirm resetForProjectSwitch clears project-scoped selection
      app.lassoTool.activate();
      assert.equal(app.lassoTool.isActive(), true);

      const res = await app.editor.resetForProjectSwitch();
      assert.equal(res.ok, true);
      assert.equal(res.cancelledJobCount, 1);
      assert.equal(app.lassoTool.isActive(), false, 'Lasso mode deactivated on project switch');
      assert.equal(stopGenerationCalls, 1, 'Pending requests cancelled cleanly');
      assert.equal(disconnectCalls, 0, 'ConnectionManager MUST NOT disconnect on project switch');
      assert.equal(app.connectionManager.isConnected(), true);

      // destroy() is safe and idempotent
      app.editor.destroy();
      app.editor.destroy();
    }
  );
});

// =============================================================================
// 6. Startup Scratch Canvas Auto-Create, Cross-Project Guard, & Manual GPU Sync
// =============================================================================

test('Startup scratch canvas auto-persists first edit on Menu return, isolates identical layer_01 across Potion -> Gem switch, and syncs manual ConnectionManager Stop GPU', async () => {
  await withMockProjectMenuApp(
    {
      studioSession: null,
      editorOptions: {
        apiClient: {
          checkHealth: async () => ({
            status: 'ready',
            data: { server_kind: 'gpu', gpu: { available: true, device_name: 'NVIDIA A100' } },
          }),
          getCapabilities: async () => ({ data: {} }),
        },
      },
    },
    async ({ app, doc, libraryStore, advanceClockMs }) => {
      // Edit the scratch canvas and return to the library.
      assert.equal((await libraryStore.listProjects()).length, 0);
      app.returnToEditor();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);

      app.paletteStore.setGlobalPrompt('initial scratch sketch');
      await flushMicrotasks();
      await app.returnToProjectMenu();
      await app.projectMenu.refreshProjects();

      const listAfterScratch = await libraryStore.listProjects();
      assert.equal(listAfterScratch.length, 1);
      assert.equal(listAfterScratch[0].name, 'Untitled Project');

      // 2. Connect manual ConnectionManager (no studioSession) -> verify Menu GPU bar & elapsed/cost sync
      await app.connectionManager.connect();
      assert.equal(doc.getElementById('menu-gpu-status-text').textContent, 'GPU Connected');
      assert.equal(doc.getElementById('btn-menu-gpu-stop').disabled, false);

      // Create "Gem" project while connected -> verify Potion/Untitled vs Gem identical layer_01 isolation
      const firstId = listAfterScratch[0].id;
      await app.projectMenu.handleOpenProject(firstId);
      const staleGuard = app.projectSession.createGenerationGuard({
        layerId: 'layer_01',
        editRevision: app.layerStore.getLayer('layer_01').editRevision,
        requestId: 'req-old-project-layer-01',
      });

      await app.returnToProjectMenu();
      doc.getElementById('btn-menu-new-project').click();
      doc.getElementById('input-new-project-name').value = 'Gem';
      await app.projectMenu.submitNewProject();

      // Late preview response for identical layer_01 from previous project MUST be discarded
      const applyRes = app.projectSession.applyPreviewIfValid({
        epoch: staleGuard.epoch,
        projectId: staleGuard.projectId,
        layerId: 'layer_01',
        editRevision: staleGuard.editRevision,
        requestId: staleGuard.requestId,
        previewSource: { width: 512, height: 512 },
      });
      assert.equal(applyRes.accepted, false, 'Stale layer_01 response from previous project must be rejected');
      assert.equal(app.connectionManager.isConnected(), true, 'GPU stayed connected across project switch');

      // Advance 10 minutes -> return to menu -> click Stop GPU -> disconnects manual ConnectionManager immediately
      advanceClockMs(10 * 60 * 1000);
      await app.returnToProjectMenu();
      assert.equal(doc.getElementById('menu-gpu-elapsed').textContent, '00:10:00');
      assert.equal(doc.getElementById('menu-gpu-cost'), null);
      assert.doesNotMatch(doc.getElementById('menu-gpu-bar').textContent, /≈|\$/);

      doc.getElementById('btn-menu-gpu-stop').click();
      await flushMicrotasks();

      assert.equal(app.connectionManager.connectionState, CONNECTION_STATES.DISCONNECTED);
      assert.equal(doc.getElementById('menu-gpu-status-text').textContent, 'GPU Stopped');
      assert.equal(doc.getElementById('menu-gpu-note').textContent, '');
      assert.equal(doc.getElementById('menu-gpu-note').classList.contains('is-hidden'), true);
      assert.doesNotMatch(doc.getElementById('menu-gpu-bar').textContent, /Stopped manually|≈|\$/);
      assert.equal(doc.getElementById('editor-topbar-status-text').textContent, 'Offline');
      assert.equal(doc.getElementById('editor-info-conn').textContent, 'Offline');
    }
  );
});

// =============================================================================
// 7. Regression: Startup Scratch Mid-Flight Edit Coalescing & Quota Recovery
// =============================================================================

test('Startup scratch auto-persistence coalesces mid-flight edits during async createProject and reaches "Saved"', async () => {
  const baseAdapter = createMemoryProjectLibraryAdapter();
  let firstPutGate = null;
  let putCount = 0;

  const controlledAdapter = {
    ...baseAdapter,
    async put(record) {
      putCount += 1;
      if (putCount === 1 && firstPutGate) {
        const gate = firstPutGate;
        firstPutGate = null;
        gate.notifyEntered();
        await gate.waitForRelease;
      }
      return baseAdapter.put(record);
    },
  };

  await withMockProjectMenuApp(
    { libraryAdapter: controlledAdapter, autoSaveDebounceMs: 25 },
    async ({ app, doc, libraryStore }) => {
      let notifyEntered;
      let releaseFirstPut;
      const enteredPromise = new Promise((r) => {
        notifyEntered = r;
      });
      const waitForRelease = new Promise((r) => {
        releaseFirstPut = r;
      });
      firstPutGate = { notifyEntered, waitForRelease };

      // Enter Editor on fresh startup scratch canvas (activeProjectId === null)
      app.returnToEditor();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
      assert.equal(app.projectSession.activeProjectId, null);

      // Edit #1 triggers initial scratch createProject() and pauses inside adapter.put
      app.paletteStore.setGlobalPrompt('first stroke prompt');
      await enteredPromise;
      assertSilentAutoSave(doc);

      // Edit #2 arrives mid-flight while createProject() is still awaiting IndexedDB I/O!
      app.paletteStore.setGlobalPrompt('second stroke mid-flight prompt');
      app.engine.addLayer();

      // Release createProject() -> attachActiveProject(isDirty: true) + flushAutoSave() MUST save edit #2!
      releaseFirstPut();
      await flushMicrotasks();

      assert.ok(app.projectSession.activeProjectId, 'Scratch project attached with persisted ID');
      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.SAVED);
      assertSilentAutoSave(doc);

      const stored = await libraryStore.getProject(app.projectSession.activeProjectId);
      assert.equal(
        stored.project.palette.globalPrompt,
        'second stroke mid-flight prompt',
        'Mid-flight edit #2 must be persisted rather than silently dropped'
      );
      assert.equal(stored.project.layers.length, 2, 'Mid-flight 2nd layer must be persisted');
    }
  );
});

test('Startup scratch QuotaExceededError surfaces "Save failed" (never "Saved") with Retry + Backup on Topbar & Menu, focuses Menu to block hidden shortcuts, and recovers on Retry', async () => {
  const baseAdapter = createMemoryProjectLibraryAdapter();
  let shouldFailPut = true;
  let putAttempts = 0;

  const controlledAdapter = {
    ...baseAdapter,
    async put(record) {
      putAttempts += 1;
      if (shouldFailPut) {
        const err = new Error('Storage quota exceeded');
        err.name = 'QuotaExceededError';
        throw err;
      }
      return baseAdapter.put(record);
    },
  };

  await withMockProjectMenuApp(
    { libraryAdapter: controlledAdapter, autoSaveDebounceMs: 25 },
    async ({ app, doc, win, libraryStore, downloads }) => {
      const topbarSaveText = doc.getElementById('topbar-save-text');
      const topbarSavePill = doc.getElementById('topbar-save-pill');
      const btnTopbarRetry = doc.getElementById('btn-topbar-save-retry');
      const btnTopbarBackup = doc.getElementById('btn-topbar-save-backup');
      const menuSaveText = doc.getElementById('menu-save-text');
      const menuSavePill = doc.getElementById('menu-save-pill');
      const btnMenuRetry = doc.getElementById('btn-menu-save-retry');
      const btnMenuBackup = doc.getElementById('btn-menu-save-backup');

      // 1. Enter Editor on startup scratch canvas and edit while storage throws QuotaExceededError
      app.returnToEditor();
      app.paletteStore.setGlobalPrompt('unsaved scratch artwork');
      await flushMicrotasks();

      assert.equal(app.projectSession.activeProjectId, null);
      assert.equal(topbarSaveText.textContent, 'Save failed');
      assert.notEqual(topbarSaveText.textContent, 'Saved');
      assert.equal(topbarSavePill.getAttribute('data-save-status'), 'failed');
      assert.equal(btnTopbarRetry.classList.contains('is-hidden'), false);
      assert.equal(btnTopbarBackup.classList.contains('is-hidden'), false);
      assert.equal(menuSaveText.textContent, 'Save failed');
      assert.equal(menuSavePill.getAttribute('data-save-status'), 'failed');
      assert.equal(btnMenuRetry.classList.contains('is-hidden'), false);
      assert.equal(btnMenuBackup.classList.contains('is-hidden'), false);

      // Additional edit while failed must NOT spam infinite failing createProject() retries
      const attemptsAfterFirstFail = putAttempts;
      app.engine.addLayer();
      await flushMicrotasks();
      assert.equal(putAttempts, attemptsAfterFirstFail, 'No auto-retry loop while scratch save is failed');
      assert.equal(topbarSaveText.textContent, 'Save failed');

      // Backup export succeeds offline even while activeProjectId is null and storage fails
      btnTopbarBackup.click();
      assert.equal(downloads.length, 1);
      const backupObj = JSON.parse(downloads[0].jsonText);
      assert.equal(backupObj.palette.globalPrompt, 'unsaved scratch artwork');
      assert.equal(backupObj.layers.length, 2);

      // 2. Click top-left brand icon -> opens Main Menu, keeps Save failed visible, focuses #project-menu-view
      //    so hidden Editor shortcuts (like Tab) do NOT fire behind the Main Menu!
      const returnRes = await app.returnToProjectMenu();
      assert.equal(returnRes.saveStatus, SAVE_STATUSES.FAILED);
      assert.equal(doc.activeElement, doc.getElementById('project-menu-view'));
      assert.equal(menuSaveText.textContent, 'Save failed');
      assert.equal(btnMenuRetry.classList.contains('is-hidden'), false);
      assert.equal(btnMenuBackup.classList.contains('is-hidden'), false);

      // Dispatch tool shortcut while focused inside #project-menu-view -> Editor tool MUST NOT switch underneath
      const prevTool = app.engine.activeTool;
      const toolEv = win.dispatchKeyDown({ key: 'e', code: 'KeyE' });
      assert.equal(toolEv.defaultPrevented, false, 'Editor shortcuts must not fire when Main Menu has focus');
      assert.equal(app.engine.activeTool, prevTool);

      const grid = doc.getElementById('project-card-grid');
      assert.equal((await libraryStore.listProjects()).length, 0);
      assert.equal(grid.querySelectorAll('.project-card').length, 1);
      assertCurrentCard(grid);
      assert.match(grid.querySelector('.project-card-thumb').getAttribute('src'), /^data:image\/png/);
      assert.equal(grid.querySelector('[data-action="delete"]'), null);
      grid.querySelector('.project-card-thumb-btn').click();
      assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
      assert.equal(app.projectSession.activeProjectId, null);
      assert.equal(app.paletteStore.globalPrompt, 'unsaved scratch artwork');
      assert.equal(app.layerStore.getLayers().length, 2);
      await app.returnToProjectMenu();
      assert.equal(putAttempts, attemptsAfterFirstFail);
      btnMenuBackup.click();
      assert.equal(JSON.parse(downloads.at(-1).jsonText).layers.length, 2);

      // 3. Free storage and click Main Menu Retry -> saves scratch project, transitions to Saved, renders card!
      shouldFailPut = false;
      btnMenuRetry.click();
      await flushMicrotasks();

      assert.ok(app.projectSession.activeProjectId, 'Retry persisted scratch project with real ID');
      assert.equal(app.projectSession.saveStatus, SAVE_STATUSES.SAVED);
      assertSilentAutoSave(doc);
      assert.ok(doc.getElementById('menu-feedback-banner').classList.contains('is-hidden'));
      assert.equal(btnTopbarRetry.classList.contains('is-hidden'), true);
      assert.equal(btnTopbarBackup.classList.contains('is-hidden'), true);
      assert.equal(btnMenuRetry.classList.contains('is-hidden'), true);
      assert.equal(btnMenuBackup.classList.contains('is-hidden'), true);

      const list = await libraryStore.listProjects();
      assert.equal(list.length, 1);
      assert.equal(list[0].name, 'Untitled Project');
      const stored = await libraryStore.getProject(list[0].id);
      assert.equal(stored.project.palette.globalPrompt, 'unsaved scratch artwork');
      assert.equal(stored.project.layers.length, 2);
      assert.equal(grid.querySelectorAll('.project-card').length, 1);
      assertCurrentCard(grid);
    }
  );
});

// =============================================================================
// 7b. Issue #365: Project Card Date-Only Formatting & Same-Day Ordering
// =============================================================================

test('formatProjectTimestamp formats month, day, and year only under normal Intl and fallback paths', () => {
  const sampleIso = new Date(2027, 0, 2, 16, 32, 0).toISOString();
  const assertDateOnly = (label, value) => {
    assert.equal(value, 'Jan 2, 2027', label);
    assert.doesNotMatch(value, /\d{1,2}:\d{2}/, `${label}: must omit time`);
    assert.doesNotMatch(value, /\b(AM|PM)\b/i, `${label}: must omit AM/PM`);
    assert.doesNotMatch(value, /,\s*$/, `${label}: must have no trailing comma`);
  };

  assertDateOnly('normal Intl path', formatProjectTimestamp(sampleIso));
  assert.equal(formatProjectTimestamp(''), 'Unknown');
  assert.equal(formatProjectTimestamp('not-a-date'), 'Unknown');

  const OrigDateTimeFormat = Intl.DateTimeFormat;
  Intl.DateTimeFormat = function ThrowingDateTimeFormat() {
    throw new Error('Intl unavailable');
  };
  try {
    assertDateOnly('fallback path when Intl throws', formatProjectTimestamp(sampleIso));
  } finally {
    Intl.DateTimeFormat = OrigDateTimeFormat;
  }
});

test('Project cards render date-only text while preserving full updatedAt/data-updated-at for same-day newest-first sorting', async () => {
  await withMockProjectMenuApp({}, async ({ app, doc, libraryStore, advanceClockMs }) => {
    // Advance to Jan 2, 2027 and create two projects on the same calendar day
    advanceClockMs(24 * 60 * 60 * 1000);

    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Dawn';
    await app.projectMenu.submitNewProject();

    advanceClockMs(60 * 60 * 1000);
    await app.returnToProjectMenu();
    doc.getElementById('btn-menu-new-project').click();
    doc.getElementById('input-new-project-name').value = 'Dusk';
    await app.projectMenu.submitNewProject();

    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();

    const stored = await libraryStore.listProjects();
    assert.equal(stored.length, 2);
    assert.equal(stored[0].name, 'Dusk', 'Same-day projects stay sorted newest-first in storage');
    assert.equal(stored[1].name, 'Dawn');
    assert.match(stored[0].updatedAt, /T\d{2}:\d{2}:\d{2}/, 'stored updatedAt keeps full time');
    assert.match(stored[1].updatedAt, /T\d{2}:\d{2}:\d{2}/, 'stored updatedAt keeps full time');
    assert.notEqual(stored[0].updatedAt, stored[1].updatedAt);

    const grid = doc.getElementById('project-card-grid');
    const cards = grid.querySelectorAll('.project-card');
    assert.equal(cards.length, 2);
    assert.equal(cards[0].querySelector('.project-card-name').textContent, 'Dusk', 'Newest same-day card rendered first');
    assert.equal(cards[1].querySelector('.project-card-name').textContent, 'Dawn');

    for (const card of cards) {
      const updated = card.querySelector('.project-card-updated');
      const text = updated.textContent;
      const isoAttr = updated.getAttribute('data-updated-at') || '';
      assert.match(text, /^[A-Z][a-z]{2} \d{1,2}, \d{4}$/, 'Card displays abbreviated month, day, and 4-digit year only');
      assert.doesNotMatch(text, /\d{1,2}:\d{2}/, 'Card must not display time');
      assert.doesNotMatch(text, /\b(AM|PM)\b/i, 'Card must not display AM/PM');
      assert.doesNotMatch(text, /,\s*$/, 'Card must not have trailing comma');
      assert.match(isoAttr, /T\d{2}:\d{2}:\d{2}/, 'data-updated-at keeps full ISO timestamp');
    }

    // Verify rendered card also omits time under Intl fallback
    const OrigDateTimeFormat = Intl.DateTimeFormat;
    Intl.DateTimeFormat = function ThrowingDateTimeFormat() {
      throw new Error('Intl unavailable');
    };
    try {
      await app.projectMenu.refreshProjects();
      const fallbackText = grid.querySelector('.project-card-updated').textContent;
      assert.match(fallbackText, /^[A-Z][a-z]{2} \d{1,2}, \d{4}$/, 'Fallback card displays date-only text');
      assert.doesNotMatch(fallbackText, /\d{1,2}:\d{2}/);
    } finally {
      Intl.DateTimeFormat = OrigDateTimeFormat;
    }
  });
});

// =============================================================================
// 8. Zero Japanese Runtime Strings Across web/
// =============================================================================

test('All runtime web/ files (HTML, CSS, JS) and rendered Main Menu DOM contain zero Japanese runtime strings', async () => {
  const jpRe = /[\u3040-\u30ff\u4e00-\u9fff]/;

  // 1. Strict whole-file check on all UI / Issue #93 files (0 Japanese even in comments)
  const strictUiFiles = [
    INDEX_HTML_PATH,
    HELP_HTML_PATH,
    STYLES_CSS_PATH,
    path.join(WEB_DIR, 'src', 'app.js'),
    path.join(WEB_DIR, 'src', 'ui', 'projectMenuView.js'),
    path.join(WEB_DIR, 'src', 'ui', 'workspaceChrome.js'),
    path.join(WEB_DIR, 'src', 'ui', 'tooltip.js'),
    path.join(WEB_DIR, 'src', 'editor', 'index.js'),
    path.join(WEB_DIR, 'src', 'editor', 'projectSessionCoordinator.js'),
    path.join(WEB_DIR, 'src', 'storage', 'projectLibraryStore.js'),
  ];
  for (const filePath of strictUiFiles) {
    assert.equal(
      jpRe.test(readText(filePath)),
      false,
      `UI file ${path.relative(REPO_ROOT, filePath)} must contain zero Japanese characters`
    );
  }

  // 2. Non-comment runtime string check across ALL web/src/** .js & .css files
  const allSrcFiles = [];
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith('.js') || entry.name.endsWith('.css')) allSrcFiles.push(full);
    }
  };
  walk(path.join(WEB_DIR, 'src'));

  for (const filePath of allSrcFiles) {
    const stripped = readText(filePath)
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/(^|[^:])\/\/.*$/gm, '$1');
    assert.equal(
      jpRe.test(stripped),
      false,
      `Runtime code/strings in ${path.relative(REPO_ROOT, filePath)} must contain zero Japanese characters`
    );
  }

  // 3. Rendered DOM check
  await withMockProjectMenuApp({}, async ({ doc }) => {
    assert.equal(
      jpRe.test(doc.body.textContent),
      false,
      'Rendered Main Menu + Editor DOM must contain zero Japanese characters'
    );
  });
});

// =============================================================================
// 10. Issue #364: Library GPU Footer Never Shows Estimated Cost or "Stopped manually"
// =============================================================================

test('describeSharedGpuStatus omits costText and "Stopped manually" across all states while preserving timer, notices, and errors', () => {
  const states = [
    { sessionState: 'starting', formattedElapsed: '00:01:05', estimatedUsd: 0.12, canStop: true },
    { sessionState: 'stopping', formattedElapsed: '00:04:10', estimatedUsd: 0.45 },
    { sessionState: 'ready', isConnected: true, formattedElapsed: '00:12:34', estimatedUsd: 1.62, idleRemainingSeconds: 600 },
    { sessionState: 'off', stopReason: 'manual', formattedElapsed: '00:23:59', estimatedUsd: 1.62 },
    { sessionState: 'off', stopReason: 'idle', formattedElapsed: '00:30:00', estimatedUsd: 2.01 },
    { sessionState: 'off', stopReason: 'limit', formattedElapsed: '02:00:00', estimatedUsd: 8.10 },
    { sessionState: 'error', stopReason: 'error', formattedElapsed: '00:00:42', estimatedUsd: 0.05, message: 'Pod terminated unexpectedly' },
    { sessionState: 'off', formattedElapsed: '00:00:00', estimatedUsd: 0 },
  ];

  for (const gpu of states) {
    const info = describeSharedGpuStatus(gpu);
    assert.equal('costText' in info, false, `costText must not exist for ${gpu.sessionState}/${gpu.stopReason}`);
    assert.doesNotMatch(info.label, /≈|\$/);
    assert.doesNotMatch(info.note, /≈|\$|Stopped manually/);
  }

  const manual = describeSharedGpuStatus({
    sessionState: 'off',
    stopReason: 'manual',
    formattedElapsed: '00:23:59',
    estimatedUsd: 1.62,
  });
  assert.equal(manual.label, 'GPU Stopped');
  assert.equal(manual.elapsed, '00:23:59');
  assert.equal(manual.note, '');
  assert.equal(manual.canStop, false);

  assert.equal(
    describeSharedGpuStatus({ sessionState: 'off', stopReason: 'idle', formattedElapsed: '00:30:00' }).note,
    'Auto-stopped (idle)'
  );
  assert.equal(
    describeSharedGpuStatus({ sessionState: 'off', stopReason: 'limit', formattedElapsed: '02:00:00' }).note,
    'Stopped (session limit)'
  );
  assert.equal(
    describeSharedGpuStatus({ sessionState: 'error', stopReason: 'error', message: 'Pod terminated unexpectedly' }).note,
    'Pod terminated unexpectedly'
  );
});

test('Project Library footer never renders estimated cost or "Stopped manually" across all states, library reopen, and auto-refresh ticks', async () => {
  const studioListeners = new Set();
  let studioState = {
    state: 'starting',
    session: 'sess-364',
    seconds: 65,
    estimatedUsd: 1.62,
    hourlyUsd: 4.05,
    diskMonthlyUsd: 13.0,
    remaining: 1800,
    maxMinutes: 120,
    message: 'Preparing GPU session',
  };

  const emitStudio = (next) => {
    studioState = { ...studioState, ...next };
    for (const fn of studioListeners) fn({ ...studioState });
  };

  const mockStudio = {
    getState: () => ({ ...studioState }),
    subscribe(fn) {
      studioListeners.add(fn);
      return () => studioListeners.delete(fn);
    },
    async start() {
      emitStudio({ state: 'ready', session: 'sess-364' });
      return this.getState();
    },
    async stop({ reason = 'manual' } = {}) {
      emitStudio({ state: 'off', session: null, reason, message: '' });
      return this.getState();
    },
  };

  const intervalCallbacks = [];
  const origSetInterval = globalThis.setInterval;
  const origClearInterval = globalThis.clearInterval;
  globalThis.setInterval = (fn) => {
    const id = intervalCallbacks.length + 1;
    intervalCallbacks.push(fn);
    return id;
  };
  globalThis.clearInterval = () => {};

  try {
    await withMockProjectMenuApp(
      {
        studioSession: mockStudio,
        editorOptions: {
          apiClient: {
            checkHealth: async () => ({
              status: 'ready',
              data: { server_kind: 'gpu', gpu: { available: true, device_name: 'NVIDIA A100' } },
            }),
            getCapabilities: async () => ({ data: {} }),
          },
        },
      },
      async ({ app, doc, advanceClockMs }) => {
        const gpuBar = doc.getElementById('menu-gpu-bar');
        const gpuStatusText = doc.getElementById('menu-gpu-status-text');
        const gpuElapsed = doc.getElementById('menu-gpu-elapsed');
        const gpuNote = doc.getElementById('menu-gpu-note');
        const btnStop = doc.getElementById('btn-menu-gpu-stop');

        const assertNoCostOrManualNote = (context) => {
          assert.equal(doc.getElementById('menu-gpu-cost'), null, `${context}: #menu-gpu-cost must not exist`);
          assert.doesNotMatch(gpuBar.textContent, /≈|\$/, `${context}: footer must not show cost`);
          assert.doesNotMatch(gpuBar.textContent, /Stopped manually/, `${context}: footer must not show Stopped manually`);
        };

        // Starting
        assert.equal(gpuStatusText.textContent, 'Starting GPU...');
        assert.equal(gpuElapsed.textContent, '00:01:05');
        assertNoCostOrManualNote('starting');

        // Ready / connected + auto-refresh tick
        await app.connectionManager.connect();
        emitStudio({ state: 'ready', seconds: 1439, estimatedUsd: 1.62, remaining: 1200, message: '' });
        assert.equal(gpuStatusText.textContent, 'GPU Connected');
        assert.equal(gpuElapsed.textContent, '00:23:59');
        assert.equal(gpuNote.textContent, 'Idle auto-stop in 20m');
        assert.equal(gpuNote.classList.contains('is-hidden'), false);
        assert.equal(btnStop.disabled, false);
        assertNoCostOrManualNote('ready');

        // Auto-refresh tick updates elapsed time without reintroducing cost
        advanceClockMs(1000);
        for (const cb of intervalCallbacks) cb();
        assert.equal(gpuElapsed.textContent, '00:24:00');
        assertNoCostOrManualNote('auto-refresh tick');

        // Stopping phase
        emitStudio({ state: 'stopping', seconds: 1440, estimatedUsd: 1.62, message: '' });
        assert.equal(gpuStatusText.textContent, 'Stopping GPU...');
        assert.equal(gpuNote.textContent, 'Waiting for shutdown confirmation');
        assertNoCostOrManualNote('stopping');

        // Manual stop -> status dot + GPU Stopped + elapsed only (no note text, no hidden filler)
        emitStudio({ state: 'ready', seconds: 1439, estimatedUsd: 1.62, remaining: 1200, message: '' });
        btnStop.click();
        await flushMicrotasks();
        assert.equal(gpuStatusText.textContent, 'GPU Stopped');
        assert.equal(gpuElapsed.textContent, '00:23:59');
        assert.equal(gpuNote.textContent, '');
        assert.equal(gpuNote.classList.contains('is-hidden'), true);
        assert.equal(btnStop.classList.contains('is-hidden'), true);
        assertNoCostOrManualNote('manual stop');

        // Reopen library after visiting editor -> still clean
        app.returnToEditor();
        await app.returnToProjectMenu();
        assert.equal(gpuStatusText.textContent, 'GPU Stopped');
        assert.equal(gpuElapsed.textContent, '00:23:59');
        assert.equal(gpuNote.textContent, '');
        assert.equal(gpuNote.classList.contains('is-hidden'), true);
        assertNoCostOrManualNote('reopen library');

        // Idle auto-stop notice preserved
        emitStudio({ state: 'off', reason: 'idle', seconds: 1800, estimatedUsd: 2.03, message: '' });
        assert.equal(gpuStatusText.textContent, 'GPU Stopped');
        assert.equal(gpuNote.textContent, 'Auto-stopped (idle)');
        assert.equal(gpuNote.classList.contains('is-hidden'), false);
        assertNoCostOrManualNote('idle auto-stop');

        // Session limit notice preserved
        emitStudio({ state: 'off', reason: 'limit', seconds: 7200, estimatedUsd: 8.10, message: '' });
        assert.equal(gpuStatusText.textContent, 'GPU Stopped');
        assert.equal(gpuNote.textContent, 'Stopped (session limit)');
        assert.equal(gpuNote.classList.contains('is-hidden'), false);
        assertNoCostOrManualNote('limit auto-stop');

        // Error notice preserved
        emitStudio({ state: 'error', reason: 'error', seconds: 42, estimatedUsd: 0.05, message: 'Pod failed to start' });
        assert.equal(gpuStatusText.textContent, 'GPU Stopped');
        assert.equal(gpuBar.classList.contains('is-error'), true);
        assert.equal(gpuNote.textContent, 'Pod failed to start');
        assert.equal(gpuNote.classList.contains('is-hidden'), false);
        assertNoCostOrManualNote('error');
      }
    );
  } finally {
    globalThis.setInterval = origSetInterval;
    globalThis.clearInterval = origClearInterval;
  }
});
