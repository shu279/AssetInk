/**
 * Comprehensive verification suite for Issue #155:
 *   "Global Prompt tab Style Reference unified '+' empty slot / clickable replacement
 *    thumbnail / top-right '×' remove button"
 *
 * Covers every acceptance criterion:
 * 1. Unified single interactive frame (#editor-ref-dropzone) with empty light-gray '+' slot,
 *    clickable replacement thumbnail (#editor-ref-thumb inside #editor-ref-thumb-stage),
 *    compact top-right '×' remove button (#editor-btn-ref-clear) hidden when empty,
 *    and ZERO external Choose Image / Clear buttons outside the frame.
 * 2. Click hygiene & safety: single file-picker open per click/key, '×' calls stopPropagation()
 *    and never opens the file picker, drag-and-drop add & replace (with child dragleave stability),
 *    and clean strength / mode / server-capability readout preservation.
 * 3. Cancel & error resilience: file-picker cancel, unsupported file types (including spoofed MIME),
 *    FileReader errors, and Image decode errors all preserve the previous image & settings
 *    and display clean English error feedback.
 * 4. Strict Object Palette isolation: adding, replacing, erroring, or clearing the global
 *    Style Reference never alters any object's name, description/prompt, colors, swatches,
 *    opacity, global/negative prompts, or per-material references.
 * 5. Async project-switch guard (#93) & stale-load race prevention: switching projects
 *    (FileReader pending, Image decode pending, Image error pending, stale thumbnail render),
 *    slow-vs-fast file races, clear-during-load races, and newDocument / loadProject mid-load
 *    all discard stale results with zero cross-project leakage.
 * 6. Accessibility, mouse/pen/keyboard (Enter & Space), rich tooltip & aria-label format
 *    surfacing (PNG, JPEG, WebP), narrow Sidecar hit-target geometry (>= 24x24px with
 *    zero thumbnail/'×' overlap), and 100% English runtime strings (0 Japanese chars).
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
} from '../../web/src/storage/projectLibraryStore.js';
import { WORKSPACE_VIEWS } from '../../web/src/editor/projectSessionCoordinator.js';
import { serializeProject } from '../../web/src/storage/projectFormat.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_DIR = path.join(REPO_ROOT, 'web');
const INDEX_HTML_PATH = path.join(WEB_DIR, 'index.html');
const CONNECTION_PANEL_PATH = path.join(WEB_DIR, 'src', 'editor', 'connectionPanel.js');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

// =============================================================================
// Minimal Deterministic RGBA PNG Encoder & Mock DOM Harness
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
  const ctx = {
    canvas,
    fillStyle: '#000000',
    strokeStyle: '#000000',
    lineWidth: 1,
    lineCap: 'round',
    lineJoin: 'round',
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    imageSmoothingEnabled: true,
    _lastDrawnSrc: null,
    _drawCount: 0,
    _clearCount: 0,
    save: noop,
    restore: noop,
    scale: noop,
    translate: noop,
    setTransform: noop,
    resetTransform: noop,
    clearRect() {
      ctx._clearCount += 1;
      ctx._lastDrawnSrc = null;
    },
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
    drawImage(src) {
      ctx._drawCount += 1;
      ctx._lastDrawnSrc = src && src.src ? src.src : src;
      if (src && src._mockColorTag) {
        canvas._mockColorTag = src._mockColorTag;
      } else if (src && src.src) {
        canvas._mockSrcDataUrl = src.src;
      }
    },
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
  return ctx;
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
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.isContentEditable = this._attrs.get('contenteditable') === 'true';
    this._textContent = '';
    this._innerHTML = '';
    this.scrollTop = 0;
    this.width = Number(this._attrs.get('width') || 300);
    this.height = Number(this._attrs.get('height') || 150);
    this._rect = { left: 40, top: 40, width: 216, height: 112, right: 256, bottom: 152 };
    this._rectProvider = null;
    this._mockColorTag = null;
    this._mockSrcDataUrl = null;
    this.files = [];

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
    else if (name === 'hidden') this.hidden = true;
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
    if (name === 'hidden') this.hidden = false;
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
    if (this._mockSrcDataUrl && this._mockSrcDataUrl.startsWith('data:image/png;base64,')) {
      return this._mockSrcDataUrl;
    }
    const rgba = this._mockColorTag || [120, 160, 200, 255];
    return `data:image/png;base64,${encodeSolidPngBase64(this.width || 1, this.height || 1, rgba)}`;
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
    head: null,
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
      const fromHead = this.head ? this.head.querySelectorAll(sel) : [];
      const fromBody = this.body ? this.body.querySelectorAll(sel) : [];
      return [...fromHead, ...fromBody];
    },
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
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

  doc.head = new MockElement('head', doc);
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

/**
 * Deterministic PNG data-URL generator keyed by filename so distinct dropped files
 * produce distinct base64 payloads for strict replace / project-switch assertions.
 */
function colorForFileName(name) {
  let hash = 17;
  for (const ch of String(name || 'ref')) {
    hash = (hash * 31 + ch.charCodeAt(0)) & 0xffffff;
  }
  return [(hash >>> 16) & 0xff, (hash >>> 8) & 0xff, hash & 0xff, 255];
}

async function withMockStudioApp(
  {
    width = 1069,
    height = 744,
    dpr = 2,
    initialView = WORKSPACE_VIEWS.EDITOR,
    fileReaderFactory = null,
    imageFactory = null,
    editorOptions = {},
    libraryStore = null,
    autoSaveEnabled = false,
  } = {},
  fn
) {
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

  globalThis.Image =
    imageFactory ||
    class DefaultMockImage {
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

  globalThis.FileReader =
    fileReaderFactory ||
    class DefaultMockFileReader {
      readAsDataURL(file) {
        const rgba = file._mockRgba || colorForFileName(file.name);
        const b64 = encodeSolidPngBase64(16, 16, rgba);
        this.result = `data:image/png;base64,${b64}`;
        if (typeof this.onload === 'function') this.onload();
      }
    };

  const store =
    libraryStore ||
    new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });

  const decodePng = async () => ({ width: 512, height: 512, naturalWidth: 512, naturalHeight: 512 });

  const app = createAssetInkApp(doc, {
    initialView,
    libraryStore: store,
    autoSaveEnabled,
    decodePng,
    editorOptions: { autoStartAutoPreview: false, ...editorOptions },
  });

  try {
    await fn({ app, doc, win, libraryStore: store, decodePng });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

// =============================================================================
// 1. Unified '+' Empty Slot & Zero External Choose Image / Clear Buttons
// =============================================================================

test('Global Prompt Style Reference starts as a unified empty "+" slot with no external Choose Image/Clear buttons and no visible "×"', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    app.setStudioTab('reference', { openSidebar: true, toggleIfSame: false });

    const refSlot = doc.getElementById('reference-panel-slot');
    const refPanel = doc.getElementById('editor-ref-panel');
    const refSection = doc.getElementById('editor-ref-section');
    const dropzone = doc.getElementById('editor-ref-dropzone');
    const emptyEl = doc.getElementById('editor-ref-empty');
    const thumbStage = doc.getElementById('editor-ref-thumb-stage');
    const thumbCanvas = doc.getElementById('editor-ref-thumb');
    const clearBtn = doc.getElementById('editor-btn-ref-clear');
    const fileInput = doc.getElementById('editor-input-ref-file');
    const statusEl = doc.getElementById('editor-ref-status');
    const weightRow = doc.getElementById('editor-ref-weight-row');
    const dockRefDot = doc.getElementById('dock-ref-dot');

    assert.ok(refSlot.querySelector('#editor-ref-panel'), '#editor-ref-panel mounted in Global Prompt tab');
    assert.ok(dropzone, '#editor-ref-dropzone must exist');
    assert.equal(dropzone.getAttribute('role'), 'button');
    assert.equal(dropzone.getAttribute('tabindex'), '0');
    assert.equal(dropzone.classList.contains('editor-ref-slot'), true);
    assert.equal(dropzone.classList.contains('is-empty'), true);
    assert.equal(dropzone.classList.contains('has-image'), false);

    // Centered '+' visible when empty
    assert.ok(emptyEl && dropzone.querySelector('#editor-ref-empty') === emptyEl);
    assert.equal(emptyEl.classList.contains('is-hidden'), false);
    const plusGlyph = emptyEl.querySelector('.editor-ref-plus');
    assert.ok(plusGlyph, 'Empty slot must show centered "+" glyph');
    assert.equal(plusGlyph.textContent.trim(), '+');

    // Thumbnail stage & canvas live inside the EXACT same #editor-ref-dropzone frame
    assert.equal(dropzone.querySelector('#editor-ref-thumb-stage'), thumbStage);
    assert.equal(dropzone.querySelector('#editor-ref-thumb'), thumbCanvas);
    assert.equal(thumbStage.classList.contains('is-hidden'), true, 'Thumbnail stage hidden when empty');

    // Top-right '×' button lives inside #editor-ref-dropzone and is completely hidden when empty
    assert.equal(dropzone.querySelector('#editor-btn-ref-clear'), clearBtn);
    assert.equal(clearBtn.textContent.trim(), '×');
    assert.equal(clearBtn.classList.contains('is-hidden'), true, '"×" must be hidden when empty');
    assert.equal(clearBtn.disabled, true, '"×" must be disabled when empty');
    assert.equal(clearBtn.hidden, true, '"×" hidden attribute set when empty');
    assert.equal(clearBtn.getAttribute('aria-hidden'), 'true');
    assert.equal(clearBtn.getAttribute('tabindex'), '-1');

    // ZERO stacked Choose Image / Clear buttons outside the frame
    assert.equal(doc.getElementById('editor-btn-ref-select'), null, 'External Choose Image button must be removed');
    const allButtonsInRefPanel = refPanel.querySelectorAll('button');
    assert.deepEqual(
      allButtonsInRefPanel.map((b) => b.id),
      ['editor-btn-ref-clear'],
      'Only the compact internal "×" button may exist inside #editor-ref-panel'
    );
    for (const btn of allButtonsInRefPanel) {
      assert.equal(btn.textContent.includes('Choose Image'), false);
      assert.equal(btn.textContent.includes('Clear'), false);
      assert.equal(btn.parentNode, dropzone, 'Remove button must sit inside #editor-ref-dropzone, not outside');
    }

    // File input stays a hidden sibling outside #editor-ref-dropzone so programmatic .click() never bubbles back
    assert.equal(fileInput.parentNode, refSection);
    assert.equal(dropzone.querySelector('#editor-input-ref-file'), null);
    assert.equal(fileInput.getAttribute('accept'), 'image/png,image/jpeg,image/webp');

    // Status, strength slider, & dock dot reflect empty state
    assert.equal(statusEl.textContent, 'None');
    assert.equal(weightRow.classList.contains('is-hidden'), true);
    assert.equal(dockRefDot.classList.contains('is-hidden'), true);

    // Scoped CSS injected cleanly into document with light-gray empty frame
    const styleEl = doc.getElementById('assetink-global-ref-slot-styles');
    assert.ok(styleEl && styleEl.tagName === 'STYLE', 'Scoped CSS style element must be mounted');
    assert.match(styleEl.textContent, /background:\s*var\(--bg-surface-2,\s*#f1f3f7\)/);
    assert.equal(
      (styleEl.textContent.match(/\{/g) || []).length,
      (styleEl.textContent.match(/\}/g) || []).length,
      'Injected scoped CSS must have balanced braces'
    );
  });
});

// =============================================================================
// 2. Single File-Picker Open, Thumbnail Click Replace, Drag-and-Drop, & '×' Clear
// =============================================================================

test('Clicking empty "+", thumbnail, or dropping loads/replaces once; clicking "×" calls stopPropagation and never opens picker', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const dropzone = doc.getElementById('editor-ref-dropzone');
    const emptyEl = doc.getElementById('editor-ref-empty');
    const plusGlyph = emptyEl.querySelector('.editor-ref-plus');
    const thumbStage = doc.getElementById('editor-ref-thumb-stage');
    const thumbCanvas = doc.getElementById('editor-ref-thumb');
    const clearBtn = doc.getElementById('editor-btn-ref-clear');
    const fileInput = doc.getElementById('editor-input-ref-file');
    const statusEl = doc.getElementById('editor-ref-status');
    const weightRow = doc.getElementById('editor-ref-weight-row');
    const weightInput = doc.getElementById('editor-input-ref-weight');
    const weightLabel = doc.getElementById('editor-ref-weight-label');
    const dockRefDot = doc.getElementById('dock-ref-dot');

    let pickerOpens = 0;
    const origClick = fileInput.click.bind(fileInput);
    fileInput.click = () => {
      pickerOpens += 1;
      origClick();
    };

    // 1. Clicking empty frame or '+' opens file picker EXACTLY ONCE per click
    dropzone.click();
    assert.equal(pickerOpens, 1, 'Clicking #editor-ref-dropzone opens file picker once');
    plusGlyph.click();
    assert.equal(pickerOpens, 2, 'Clicking "+" inside frame bubbles once and opens picker once');

    // 2. Selecting image A via file input switches unified frame to thumbnail state
    fileInput.files = [{ name: 'style-a.png', type: 'image/png', _mockRgba: [220, 40, 40, 255] }];
    fileInput.dispatchEvent({ type: 'change' });
    assert.equal(fileInput.value, '', 'File input value resets after change so same filename can be reselected');

    const refA = app.paletteStore.referenceImage;
    assert.ok(refA && refA.image_png_base64, 'Image A stored in paletteStore.referenceImage');
    assert.equal(refA.mode, 'style');
    assert.equal(refA.weight, 0.6);
    assert.equal(dropzone.classList.contains('has-image'), true);
    assert.equal(dropzone.classList.contains('is-empty'), false);
    assert.equal(emptyEl.classList.contains('is-hidden'), true);
    assert.equal(thumbStage.classList.contains('is-hidden'), false);
    assert.equal(clearBtn.classList.contains('is-hidden'), false);
    assert.equal(clearBtn.disabled, false);
    assert.equal(clearBtn.hidden, false);
    assert.equal(clearBtn.getAttribute('aria-hidden'), 'false');
    assert.equal(clearBtn.getAttribute('tabindex'), '0');
    assert.equal(weightRow.classList.contains('is-hidden'), false);
    assert.equal(dockRefDot.classList.contains('is-hidden'), false);
    assert.equal(statusEl.textContent, 'Active (style · strength 0.60)');
    assert.equal(thumbCanvas.getContext('2d')._drawCount, 1);

    // Adjust strength to 0.80 and verify replacement preserves strength & mode
    weightInput.value = '80';
    weightInput.dispatchEvent({ type: 'input' });
    assert.equal(app.paletteStore.referenceImage.weight, 0.8);
    assert.equal(weightLabel.textContent, '0.80');
    assert.equal(statusEl.textContent, 'Active (style · strength 0.80)');

    // 3. Clicking the thumbnail itself opens file picker ONCE to replace
    thumbCanvas.click();
    assert.equal(pickerOpens, 3, 'Clicking thumbnail opens file picker exactly once');

    fileInput.files = [{ name: 'style-b.jpg', type: 'image/jpeg', _mockRgba: [40, 180, 90, 255] }];
    fileInput.dispatchEvent({ type: 'change' });
    const refB = app.paletteStore.referenceImage;
    assert.ok(refB && refB.image_png_base64);
    assert.notEqual(refB.image_png_base64, refA.image_png_base64, 'Thumbnail click replaced image A with image B');
    assert.equal(refB.weight, 0.8, 'Replacing image preserves existing strength');
    assert.equal(refB.mode, 'style', 'Replacing image preserves existing mode');
    assert.equal(thumbCanvas.getContext('2d')._drawCount, 2, 'Thumbnail canvas redrawn for image B');

    // 4. Drag-and-drop onto filled frame highlights, stays highlighted across child dragleave, and replaces
    const dragOverEv = { type: 'dragover', dataTransfer: { dropEffect: '' }, bubbles: true };
    dropzone.dispatchEvent(dragOverEv);
    assert.equal(dropzone.classList.contains('is-dragover'), true);
    assert.equal(dragOverEv.dataTransfer.dropEffect, 'copy');

    // Moving onto child thumbnail must NOT flicker off is-dragover
    dropzone.dispatchEvent({ type: 'dragleave', relatedTarget: thumbCanvas, bubbles: true });
    assert.equal(dropzone.classList.contains('is-dragover'), true);

    // Dropping a WebP file (even with empty MIME falling back to extension) replaces image B
    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: {
        files: [{ name: 'style-c.webp', type: '', _mockRgba: [40, 90, 230, 255] }],
      },
      bubbles: true,
    });
    assert.equal(dropzone.classList.contains('is-dragover'), false);
    const refC = app.paletteStore.referenceImage;
    assert.ok(refC && refC.image_png_base64);
    assert.notEqual(refC.image_png_base64, refB.image_png_base64, 'Drop replaced image B with image C');
    assert.equal(refC.weight, 0.8);

    // 5. Clicking '×' calls stopPropagation(), removes ONLY the global reference, and NEVER opens picker!
    let stopPropCalled = false;
    let preventDefCalled = false;
    const clearClickEv = {
      type: 'click',
      target: clearBtn,
      bubbles: true,
      stopPropagation() {
        stopPropCalled = true;
        this._stopped = true;
      },
      preventDefault() {
        preventDefCalled = true;
        this.defaultPrevented = true;
      },
    };
    const pickerCountBeforeClear = pickerOpens;
    clearBtn.dispatchEvent(clearClickEv);

    assert.equal(stopPropCalled, true, '"×" click must call stopPropagation()');
    assert.equal(preventDefCalled, true, '"×" click must call preventDefault()');
    assert.equal(pickerOpens, pickerCountBeforeClear, 'Clicking "×" must NEVER open file picker');
    assert.equal(app.paletteStore.referenceImage, null, 'Global reference image removed');
    assert.equal(dropzone.classList.contains('is-empty'), true);
    assert.equal(dropzone.classList.contains('has-image'), false);
    assert.equal(emptyEl.classList.contains('is-hidden'), false);
    assert.equal(thumbStage.classList.contains('is-hidden'), true);
    assert.equal(clearBtn.classList.contains('is-hidden'), true);
    assert.equal(clearBtn.disabled, true);
    assert.equal(clearBtn.hidden, true);
    assert.equal(weightRow.classList.contains('is-hidden'), true);
    assert.equal(dockRefDot.classList.contains('is-hidden'), true);
    assert.equal(statusEl.textContent, 'None');
    assert.equal(thumbCanvas.getContext('2d')._lastDrawnSrc, null, 'Thumbnail canvas cleared on remove');

    // Even a synthetic click routed from disabled '×' while empty must never open file picker
    dropzone.dispatchEvent({ type: 'click', target: clearBtn, bubbles: true });
    assert.equal(pickerOpens, pickerCountBeforeClear, 'Events targeting "×" never trigger file picker');
  });
});

// =============================================================================
// 3. Cancel & Load-Error Safety Keep Previous Image & Settings Intact
// =============================================================================

test('Cancelling selection, unsupported formats, FileReader errors, and Image decode errors preserve prior image & settings with clean English feedback', async () => {
  let readerBehavior = 'ok';
  let imageBehavior = 'ok';

  class ControllableFileReader {
    readAsDataURL(file) {
      if (readerBehavior === 'error') {
        if (typeof this.onerror === 'function') this.onerror(new Error('read failed'));
        return;
      }
      if (readerBehavior === 'empty') {
        this.result = '';
        if (typeof this.onload === 'function') this.onload();
        return;
      }
      const rgba = file._mockRgba || colorForFileName(file.name);
      this.result = `data:image/png;base64,${encodeSolidPngBase64(16, 16, rgba)}`;
      if (typeof this.onload === 'function') this.onload();
    }
  }

  class ControllableImage {
    set src(val) {
      this._src = val;
      if (imageBehavior === 'error') {
        if (typeof this.onerror === 'function') this.onerror(new Error('decode failed'));
        return;
      }
      if (imageBehavior === 'zero-dim') {
        this.naturalWidth = 0;
        this.naturalHeight = 0;
        this.width = 0;
        this.height = 0;
        if (typeof this.onload === 'function') this.onload();
        return;
      }
      this.naturalWidth = 64;
      this.naturalHeight = 64;
      this.width = 64;
      this.height = 64;
      if (typeof this.onload === 'function') this.onload();
    }
    get src() {
      return this._src;
    }
  }

  await withMockStudioApp(
    {
      width: 1069,
      height: 744,
      fileReaderFactory: ControllableFileReader,
      imageFactory: ControllableImage,
    },
    async ({ app, doc }) => {
      const dropzone = doc.getElementById('editor-ref-dropzone');
      const fileInput = doc.getElementById('editor-input-ref-file');
      const weightInput = doc.getElementById('editor-input-ref-weight');
      const statusEl = doc.getElementById('editor-ref-status');
      const clearBtn = doc.getElementById('editor-btn-ref-clear');

      // Seed valid initial image with custom strength 0.85
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'good-initial.png', type: 'image/png', _mockRgba: [180, 120, 40, 255] }] },
        bubbles: true,
      });
      weightInput.value = '85';
      weightInput.dispatchEvent({ type: 'input' });
      const priorRef = { ...app.paletteStore.referenceImage };
      assert.equal(priorRef.weight, 0.85);
      assert.equal(priorRef.mode, 'style');

      // 1. Cancel file selection (empty file list change event) -> zero mutation, zero error
      fileInput.files = [];
      fileInput.dispatchEvent({ type: 'change' });
      assert.deepEqual(app.paletteStore.referenceImage, priorRef);
      assert.equal(statusEl.classList.contains('is-error'), false);
      assert.equal(statusEl.textContent, 'Active (style · strength 0.85)');

      // 2. Unsupported formats (txt, gif, svg, spoofed .png with text/plain MIME)
      for (const badFile of [
        { name: 'notes.txt', type: 'text/plain' },
        { name: 'anim.gif', type: 'image/gif' },
        { name: 'vector.svg', type: 'image/svg+xml' },
        { name: 'spoof.png', type: 'text/plain' },
      ]) {
        dropzone.dispatchEvent({
          type: 'drop',
          dataTransfer: { files: [badFile] },
          bubbles: true,
        });
        assert.deepEqual(app.paletteStore.referenceImage, priorRef, `Bad file ${badFile.name} must keep prior image`);
        assert.equal(clearBtn.disabled, false, 'Previous image remains clearable');
        assert.equal(statusEl.classList.contains('is-error'), true);
        assert.equal(statusEl.getAttribute('role'), 'alert');
        assert.match(statusEl.textContent, /Unsupported file type.*PNG, JPEG, or WebP/i);
      }

      // Unrelated connectionManager state updates must NOT wipe out the visible error feedback
      app.connectionManager.toggleAutoPreviewPaused();
      assert.equal(statusEl.classList.contains('is-error'), true);
      assert.match(statusEl.textContent, /Unsupported file type/i);

      // 3. FileReader error keeps prior image & settings
      readerBehavior = 'error';
      fileInput.files = [{ name: 'unreadable.png', type: 'image/png' }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.deepEqual(app.paletteStore.referenceImage, priorRef);
      assert.equal(statusEl.classList.contains('is-error'), true);
      assert.match(statusEl.textContent, /Could not read reference image.*PNG, JPEG, or WebP/i);

      // 4. Empty FileReader result keeps prior image & settings
      readerBehavior = 'empty';
      fileInput.files = [{ name: 'empty.png', type: 'image/png' }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.deepEqual(app.paletteStore.referenceImage, priorRef);
      assert.equal(statusEl.classList.contains('is-error'), true);
      assert.match(statusEl.textContent, /Could not load reference image/i);

      // 5. Image decode error & zero-dimension image keep prior image & settings
      readerBehavior = 'ok';
      imageBehavior = 'error';
      fileInput.files = [{ name: 'corrupt.webp', type: 'image/webp' }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.deepEqual(app.paletteStore.referenceImage, priorRef);
      assert.equal(statusEl.classList.contains('is-error'), true);
      assert.match(statusEl.textContent, /Could not load reference image.*PNG, JPEG, or WebP/i);

      imageBehavior = 'zero-dim';
      fileInput.files = [{ name: 'zero.jpg', type: 'image/jpeg' }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.deepEqual(app.paletteStore.referenceImage, priorRef);
      assert.equal(statusEl.classList.contains('is-error'), true);

      // 6. Subsequent valid load clears error state and updates image while preserving strength 0.85
      imageBehavior = 'ok';
      fileInput.files = [{ name: 'recovered.png', type: 'image/png', _mockRgba: [30, 200, 210, 255] }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.notEqual(app.paletteStore.referenceImage.image_png_base64, priorRef.image_png_base64);
      assert.equal(app.paletteStore.referenceImage.weight, 0.85);
      assert.equal(statusEl.classList.contains('is-error'), false);
      assert.equal(statusEl.getAttribute('role'), 'status');
      assert.equal(statusEl.textContent, 'Active (style · strength 0.85)');
    }
  );
});

// =============================================================================
// 4. Object Palette Isolation (Materials, Names, Descriptions, Colors Untouched)
// =============================================================================

test('Adding, replacing, erroring, and removing global Style Reference never alters any object name, description, colors, or prompts', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const ps = app.paletteStore;
    ps.setGlobalPrompt('hand-painted RPG prop, soft ambient light');
    ps.setNegativePrompt('photorealistic, text, watermark');
    ps.updateMaterial('mat_wood', {
      name: 'Ancient Cedar',
      prompt: 'weathered dark cedar planks with carved runes',
      color: '#6E4427',
      paletteColors: ['#6E4427', '#9C6B3F', '#3E2514'],
      opacity: 0.92,
    });
    ps.addMaterial({
      id: 'mat_gem',
      name: 'Emerald Gem',
      prompt: 'faceted glowing emerald crystal',
      color: '#10B981',
      paletteColors: ['#10B981', '#047857', '#6EE7B7'],
      opacity: 0.85,
    });
    const hasMatRefApi =
      typeof ps.setMaterialReference === 'function' &&
      typeof ps.getMaterialReference === 'function';
    if (hasMatRefApi) {
      const matRefB64 = encodeSolidPngBase64(8, 8, [16, 185, 129, 255]);
      ps.setMaterialReference('mat_gem', {
        image_png_base64: matRefB64,
        mode: 'texture',
        weight: 0.5,
      });
    }

    const snapshotBefore = {
      activeMaterialId: ps.activeMaterialId,
      globalPrompt: ps.globalPrompt,
      negativePrompt: ps.negativePrompt,
      materials: structuredClone(ps.getState().materials),
      gemRef: hasMatRefApi ? structuredClone(ps.getMaterialReference('mat_gem')) : null,
    };

    const dropzone = doc.getElementById('editor-ref-dropzone');
    const fileInput = doc.getElementById('editor-input-ref-file');
    const weightInput = doc.getElementById('editor-input-ref-weight');
    const clearBtn = doc.getElementById('editor-btn-ref-clear');

    // Add -> Replace via picker -> Replace via drop -> Adjust weight -> Invalid drop -> Clear via '×'
    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [{ name: 'global-1.png', type: 'image/png', _mockRgba: [240, 80, 60, 255] }] },
      bubbles: true,
    });
    fileInput.files = [{ name: 'global-2.webp', type: 'image/webp', _mockRgba: [60, 120, 240, 255] }];
    fileInput.dispatchEvent({ type: 'change' });
    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [{ name: 'global-3.jpeg', type: 'image/jpeg', _mockRgba: [90, 200, 110, 255] }] },
      bubbles: true,
    });
    weightInput.value = '45';
    weightInput.dispatchEvent({ type: 'input' });
    dropzone.dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [{ name: 'bad.gif', type: 'image/gif' }] },
      bubbles: true,
    });
    clearBtn.click();

    assert.equal(ps.referenceImage, null);
    assert.equal(ps.activeMaterialId, snapshotBefore.activeMaterialId);
    assert.equal(ps.globalPrompt, snapshotBefore.globalPrompt);
    assert.equal(ps.negativePrompt, snapshotBefore.negativePrompt);
    assert.deepEqual(ps.getState().materials, snapshotBefore.materials);
    if (hasMatRefApi) {
      assert.deepEqual(ps.getMaterialReference('mat_gem'), snapshotBefore.gemRef);
    }
  });
});

// =============================================================================
// 5. Async Project-Switch Guard (#93) & Stale-Load Race Prevention
// =============================================================================

test('Async project-switch guard (#93) discards stale FileReader, Image decode, Image error, and thumbnail renders across project switches and races', async () => {
  const pendingReaders = [];
  const pendingImages = [];
  let deferReaders = false;
  let deferImages = false;

  class DeferredFileReader {
    readAsDataURL(file) {
      const rgba = file._mockRgba || colorForFileName(file.name);
      const dataUrl = `data:image/png;base64,${encodeSolidPngBase64(16, 16, rgba)}`;
      const complete = () => {
        this.result = dataUrl;
        if (typeof this.onload === 'function') this.onload();
      };
      const fail = () => {
        if (typeof this.onerror === 'function') this.onerror(new Error('late read error'));
      };
      if (deferReaders) {
        pendingReaders.push({ file, complete, fail });
      } else {
        complete();
      }
    }
  }

  class DeferredImage {
    set src(val) {
      this._src = val;
      const complete = () => {
        this.naturalWidth = 48;
        this.naturalHeight = 48;
        this.width = 48;
        this.height = 48;
        if (typeof this.onload === 'function') this.onload();
      };
      const fail = () => {
        if (typeof this.onerror === 'function') this.onerror(new Error('late decode error'));
      };
      if (deferImages) {
        pendingImages.push({ src: val, complete, fail });
      } else {
        complete();
      }
    }
    get src() {
      return this._src;
    }
  }

  await withMockStudioApp(
    {
      width: 1069,
      height: 744,
      fileReaderFactory: DeferredFileReader,
      imageFactory: DeferredImage,
    },
    async ({ app, doc, libraryStore }) => {
      const dropzone = doc.getElementById('editor-ref-dropzone');
      const clearBtn = doc.getElementById('editor-btn-ref-clear');
      const thumbCanvas = doc.getElementById('editor-ref-thumb');
      const statusEl = doc.getElementById('editor-ref-status');

      // Build Project A (no reference image) and Project B (distinct reference image B, weight 0.40)
      app.paletteStore.setGlobalPrompt('Project A global prompt');
      app.paletteStore.setReferenceImage(null);
      const projAData = serializeProject(app);
      const projA = await libraryStore.createProject({ name: 'Project A', projectData: projAData });

      const refBB64 = encodeSolidPngBase64(16, 16, [25, 195, 145, 255]);
      app.paletteStore.setGlobalPrompt('Project B global prompt');
      app.paletteStore.setReferenceImage({
        image_png_base64: refBB64,
        mode: 'style',
        weight: 0.4,
      });
      const projBData = serializeProject(app);
      const projB = await libraryStore.createProject({ name: 'Project B', projectData: projBData });

      // Open Project A
      const openA = await app.projectSession.requestSwitchProject(projA.id, { unsavedDecision: 'discard' });
      assert.equal(openA.ok, true);
      assert.equal(app.paletteStore.referenceImage, null);

      // --- Stage 1: Switch Project A -> Project B while FileReader is still pending ---
      deferReaders = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-from-a-reader.png', type: 'image/png', _mockRgba: [250, 10, 10, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingReaders.length, 1);

      const switchToB1 = await app.projectSession.requestSwitchProject(projB.id, { unsavedDecision: 'discard' });
      assert.equal(switchToB1.ok, true);
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);
      assert.equal(app.paletteStore.referenceImage.weight, 0.4);

      // Late FileReader completion from Project A must be discarded completely!
      pendingReaders.shift().complete();
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64, 'Stale Project A FileReader must NOT leak into Project B');
      assert.equal(app.paletteStore.referenceImage.weight, 0.4);
      assert.equal(statusEl.classList.contains('is-error'), false);

      // --- Stage 2: Switch Project A -> Project B while Image decode is pending (both onload & onerror) ---
      deferReaders = false;
      await app.projectSession.requestSwitchProject(projA.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage, null);

      deferImages = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-from-a-decode.png', type: 'image/png', _mockRgba: [255, 200, 0, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingImages.length, 1);
      const staleDecodeImg = pendingImages.shift();

      // Switch to Project B (note: Project B's thumbnail render also queues an Image)
      await app.projectSession.requestSwitchProject(projB.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);
      const projBThumbImg = pendingImages.shift();
      assert.ok(projBThumbImg, 'Project B queued its own thumbnail decode');

      // Stale decode onload & onerror from Project A must both be ignored!
      staleDecodeImg.complete();
      staleDecodeImg.fail();
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64, 'Stale Project A Image.onload must NOT leak into Project B');
      assert.equal(statusEl.classList.contains('is-error'), false, 'Stale Project A Image.onerror must NOT pollute Project B');

      // --- Stage 3: Switch back to Project A (empty) before Project B's thumbnail Image finishes ---
      await app.projectSession.requestSwitchProject(projA.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage, null);
      const drawCountBeforeStaleThumb = thumbCanvas.getContext('2d')._drawCount;
      projBThumbImg.complete();
      assert.equal(
        thumbCanvas.getContext('2d')._drawCount,
        drawCountBeforeStaleThumb,
        'Stale thumbnail decode from Project B must NOT draw onto Project A canvas'
      );

      // --- Stage 4: Same-project slow-vs-fast file race & clear-during-load race ---
      deferImages = false;
      deferReaders = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'slow-1.png', type: 'image/png', _mockRgba: [11, 22, 33, 255] }] },
        bubbles: true,
      });
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'fast-2.png', type: 'image/png', _mockRgba: [44, 210, 88, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingReaders.length, 2);
      const slowJob = pendingReaders.shift();
      const fastJob = pendingReaders.shift();

      fastJob.complete();
      const fastB64 = app.paletteStore.referenceImage.image_png_base64;
      assert.ok(fastB64);

      slowJob.complete();
      assert.equal(app.paletteStore.referenceImage.image_png_base64, fastB64, 'Slow older load must not overwrite newer fast load');

      // Clear while a third load is in-flight -> late load must NOT resurrect reference image!
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'slow-3.png', type: 'image/png', _mockRgba: [99, 88, 77, 255] }] },
        bubbles: true,
      });
      const clearedMidFlightJob = pendingReaders.shift();
      clearBtn.click();
      assert.equal(app.paletteStore.referenceImage, null);
      clearedMidFlightJob.complete();
      assert.equal(app.paletteStore.referenceImage, null, 'Load cancelled by "×" clear must not resurrect image');

      // --- Stage 5: newDocument() mid-load bumps documentEpoch and discards stale load ---
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'before-new-doc.png', type: 'image/png', _mockRgba: [150, 50, 190, 255] }] },
        bubbles: true,
      });
      const preNewDocJob = pendingReaders.shift();
      app.engine.newDocument(256, 256);
      preNewDocJob.complete();
      assert.equal(app.paletteStore.referenceImage, null, 'Load started before newDocument must be discarded');
    }
  );
});

// =============================================================================
// 6. Keyboard, Pen, Tooltips (PNG/JPEG/WebP), Narrow Sidecar Hit Targets, & i18n
// =============================================================================

test('Keyboard (Enter/Space), Apple Pencil pen taps, rich tooltips with supported formats, server unsupported note, narrow Sidecar hit targets, and 0 Japanese strings', async () => {
  await withMockStudioApp({ width: 1069, height: 744 }, async ({ app, doc }) => {
    const dropzone = doc.getElementById('editor-ref-dropzone');
    const clearBtn = doc.getElementById('editor-btn-ref-clear');
    const fileInput = doc.getElementById('editor-input-ref-file');
    const unsupportedNote = doc.getElementById('editor-ref-unsupported-note');
    const tipTitle = doc.getElementById('ui-tooltip-title');
    const tipDesc = doc.getElementById('ui-tooltip-desc');

    let pickerOpens = 0;
    const origClick = fileInput.click.bind(fileInput);
    fileInput.click = () => {
      pickerOpens += 1;
      origClick();
    };

    // 1. Empty-state tooltip & aria-label surface PNG, JPEG, WebP formats
    assert.match(dropzone.getAttribute('aria-label') || '', /Add style reference.*PNG.*JPEG.*WebP/i);
    assert.match(dropzone.getAttribute('data-tooltip-title') || '', /Add Style Reference/i);
    assert.match(dropzone.getAttribute('data-tooltip-desc') || '', /PNG,\s*JPEG,\s*or\s*WebP/i);

    dropzone.focus();
    assert.equal(app.tooltip.isVisible(), true);
    assert.match(tipTitle.textContent, /Add Style Reference/i);
    assert.match(tipDesc.textContent, /PNG,\s*JPEG,\s*or\s*WebP/i);

    // 2. Keyboard Enter & Space open picker once each (key repeat ignored)
    dropzone.dispatchEvent({ type: 'keydown', key: 'Enter', repeat: false, bubbles: true });
    assert.equal(pickerOpens, 1);
    dropzone.dispatchEvent({ type: 'keydown', key: 'Enter', repeat: true, bubbles: true });
    assert.equal(pickerOpens, 1, 'Held key repeat must not re-open file picker');
    dropzone.dispatchEvent({ type: 'keydown', key: ' ', repeat: false, bubbles: true });
    assert.equal(pickerOpens, 2);

    // Load an image
    fileInput.files = [{ name: 'pen-ref.png', type: 'image/png', _mockRgba: [75, 130, 210, 255] }];
    fileInput.dispatchEvent({ type: 'change' });

    // Filled-state tooltip & aria-label update to Replace with supported formats
    assert.match(dropzone.getAttribute('aria-label') || '', /Replace style reference.*PNG.*JPEG.*WebP/i);
    assert.match(dropzone.getAttribute('data-tooltip-title') || '', /Replace Style Reference/i);
    assert.match(dropzone.getAttribute('data-tooltip-desc') || '', /PNG,\s*JPEG,\s*or\s*WebP/i);
    assert.match(tipTitle.textContent, /Replace Style Reference/i, 'Visible tooltip refreshes automatically on state change');

    // '×' button tooltip & aria-label identify clear action
    assert.match(clearBtn.getAttribute('aria-label') || '', /Remove style reference/i);
    assert.match(clearBtn.getAttribute('data-tooltip-title') || '', /Remove Style Reference/i);
    clearBtn.focus();
    assert.equal(app.tooltip.getActiveTarget(), clearBtn);
    assert.match(tipTitle.textContent, /Remove Style Reference/i);

    // 3. Keyboard Enter on '×' clears image, does NOT open picker, and restores focus to dropzone
    clearBtn.dispatchEvent({ type: 'keydown', key: 'Enter', repeat: false, bubbles: true });
    assert.equal(app.paletteStore.referenceImage, null);
    assert.equal(pickerOpens, 2, 'Keyboard Enter on "×" must NOT open file picker');
    assert.equal(doc.activeElement, dropzone, 'Focus returns to empty slot after keyboard remove');

    // Reload and test Space on '×'
    fileInput.files = [{ name: 'space-ref.webp', type: 'image/webp', _mockRgba: [190, 90, 140, 255] }];
    fileInput.dispatchEvent({ type: 'change' });
    clearBtn.focus();
    clearBtn.dispatchEvent({ type: 'keydown', key: ' ', repeat: false, bubbles: true });
    assert.equal(app.paletteStore.referenceImage, null);
    assert.equal(pickerOpens, 2, 'Keyboard Space on "×" must NOT open file picker');

    // 4. Apple Pencil / Pen tap flow (pointerType: 'pen')
    dropzone.dispatchEvent({ type: 'pointerdown', pointerType: 'pen', button: 0, bubbles: true });
    dropzone.dispatchEvent({ type: 'pointerup', pointerType: 'pen', button: 0, bubbles: true });
    dropzone.dispatchEvent({ type: 'click', pointerType: 'pen', bubbles: true });
    assert.equal(pickerOpens, 3, 'Pen tap on slot opens picker once');

    fileInput.files = [{ name: 'pencil-loaded.png', type: 'image/png', _mockRgba: [60, 200, 160, 255] }];
    fileInput.dispatchEvent({ type: 'change' });

    // Pen pointerdown & click on '×' stop propagation and clear cleanly without opening picker
    let parentSawPenDown = false;
    const onParentPenDown = () => {
      parentSawPenDown = true;
    };
    dropzone.addEventListener('pointerdown', onParentPenDown);
    clearBtn.dispatchEvent({ type: 'pointerdown', pointerType: 'pen', button: 0, bubbles: true });
    clearBtn.dispatchEvent({ type: 'pointerup', pointerType: 'pen', button: 0, bubbles: true });
    clearBtn.dispatchEvent({ type: 'click', pointerType: 'pen', bubbles: true });
    dropzone.removeEventListener('pointerdown', onParentPenDown);

    assert.equal(parentSawPenDown, false, 'Pen pointerdown on "×" must stopPropagation');
    assert.equal(pickerOpens, 3, 'Pen tap on "×" must not open picker');
    assert.equal(app.paletteStore.referenceImage, null);

    // 5. Server capability unsupported note still toggles cleanly
    app.connectionManager.capabilities = { reference_image: { supported: false } };
    fileInput.files = [{ name: 'cap-check.png', type: 'image/png', _mockRgba: [220, 140, 20, 255] }];
    fileInput.dispatchEvent({ type: 'change' });
    assert.equal(unsupportedNote.classList.contains('is-hidden'), false, 'Unsupported server note shown when ref active');
    clearBtn.click();
    assert.equal(unsupportedNote.classList.contains('is-hidden'), true, 'Unsupported server note hidden after "×" clear');

    // 6. Narrow Sidecar hit-target geometry & non-overlapping thumbnail vs '×' separation
    const styleText = doc.getElementById('assetink-global-ref-slot-styles').textContent;
    const removeBlock = (styleText.match(/\.editor-ref-remove-btn\s*\{([^}]*)\}/) || [])[1] || '';
    const removeW = Number((removeBlock.match(/\bwidth:\s*(\d+)px/) || [])[1]);
    const removeH = Number((removeBlock.match(/\bheight:\s*(\d+)px/) || [])[1]);
    const removeTop = Number((removeBlock.match(/\btop:\s*(\d+)px/) || [])[1]);
    const removeRight = Number((removeBlock.match(/\bright:\s*(\d+)px/) || [])[1]);
    assert.ok(removeW >= 24 && removeH >= 24, `Desktop "×" target must be >= 24x24px (got ${removeW}x${removeH})`);
    assert.match(removeBlock, /position:\s*absolute/);
    assert.match(removeBlock, /touch-action:\s*manipulation/);

    // Narrow Sidecar <= 1180px block expands '×' target and keeps horizontal clearance from thumbnail
    const mediaBlock = (styleText.match(/@media\s*\(max-width:\s*1180px\)\s*\{([\s\S]*?)\n\}/) || [])[1] || '';
    const sidecarRemoveW = Number((mediaBlock.match(/\.editor-ref-remove-btn[\s\S]*?\bwidth:\s*(\d+)px/) || [])[1]);
    const sidecarRemoveH = Number((mediaBlock.match(/\.editor-ref-remove-btn[\s\S]*?\bheight:\s*(\d+)px/) || [])[1]);
    const sidecarStagePadX = Number((mediaBlock.match(/\.editor-ref-thumb-stage[\s\S]*?padding:\s*\d+px\s+(\d+)px/) || [])[1]);
    assert.ok(sidecarRemoveW >= 24 && sidecarRemoveH >= 24, `Sidecar "×" target must be >= 24x24px (got ${sidecarRemoveW}x${sidecarRemoveH})`);

    const slotPad = 6;
    for (const panelWidth of [216, 160]) {
      const thumbRight = panelWidth - slotPad - sidecarStagePadX;
      const removeLeft = panelWidth - removeRight - sidecarRemoveW;
      assert.ok(
        removeLeft > thumbRight,
        `At narrow width ${panelWidth}px, "×" left (${removeLeft}px) must sit cleanly to the right of thumbnail (${thumbRight}px)`
      );
      assert.ok(removeTop >= 4 && removeRight >= 4, 'Top-right offset stays inside frame cleanly');
    }

    // 7. 100% English strings: zero Japanese characters in connectionPanel.js or rendered DOM
    const jpRe = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;
    assert.equal(jpRe.test(readText(CONNECTION_PANEL_PATH)), false, 'connectionPanel.js must have 0 Japanese chars');
    assert.equal(jpRe.test(doc.body.textContent), false, 'Rendered DOM must have 0 Japanese chars');
  });
});
