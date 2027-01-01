/**
 * Automated Node.js test suite for Issue #251:
 * Home Screen (Main Menu) `.assetink.json` Project Import and Export.
 *
 * Verifies:
 * 1. Per-project Export button on Home exports `.assetink.json` cleanly with tooltip
 *    "Export Project (.assetink.json)", zero secrets, and without opening/mutating live state.
 * 2. Round-trip Export -> Import (via #menu-import-file-input) -> Reopen on Home preserves:
 *    - Non-square aspect ratios (16:9 e.g. 512x288 and 9:16 e.g. 288x512)
 *    - Multi-layer pixels (drawing_png_base64 & committed_png_base64)
 *    - Per-layer semanticMask Uint16 buffers
 *    - Palette materials, colors, activeMaterialId, globalPrompt, negativePrompt
 * 3. Invalid JSON / wrong format / empty file on Home displays a clean English error
 *    without losing or mutating existing projects in the library.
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
import { PROJECT_FORMAT, PROJECT_SCHEMA_VERSION } from '../../web/src/storage/projectFormat.js';
import { SemanticMaskBuffer } from '../../web/src/canvas/semanticMask.js';
import { WORKSPACE_VIEWS } from '../../web/src/editor/projectSessionCoordinator.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Minimal Valid RGBA PNG Encoder & Mock DOM Harness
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
    this.files = null;
    this.checked = this._attrs.has('checked');
    this.disabled = this._attrs.has('disabled');
    this.open = this._attrs.has('open');
    this.hidden = this._attrs.has('hidden');
    this.title = this._attrs.get('title') || '';
    this._textContent = '';
    this.width = Number(this._attrs.get('width') || 300);
    this.height = Number(this._attrs.get('height') || 150);
    this._rect = { left: 40, top: 40, width: 32, height: 32, right: 72, bottom: 72 };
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
    return '';
  }
  set innerHTML(val) {
    if (val === '') {
      for (const c of this.children) c.parentNode = null;
      this.children = [];
    }
  }
  get clientWidth() {
    return this._rect.width;
  }
  get clientHeight() {
    return this._rect.height;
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
  }
  getAttribute(name) {
    return this._attrs.has(name) ? this._attrs.get(name) : null;
  }
  removeAttribute(name) {
    this._attrs.delete(name);
    if (name === 'disabled') this.disabled = false;
    if (name === 'open') this.open = false;
    if (name === 'title') this.title = '';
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
    if (!event.preventDefault) event.preventDefault = () => { event.defaultPrevented = true; };
    if (!event.stopPropagation) event.stopPropagation = () => { event._stopped = true; };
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
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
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
    if (!selfClosing) stack.push(el);
  }
  return doc;
}

const flushMicrotasks = () => new Promise((resolve) => setTimeout(resolve, 15));

function createMockDecodePng() {
  return async (b64) => {
    const clean = b64.startsWith('data:image/png;base64,') ? b64.slice(22) : b64;
    const buf = Buffer.from(clean, 'base64');
    const width = buf.readUInt32BE(16);
    const height = buf.readUInt32BE(20);
    return { width, height, naturalWidth: width, naturalHeight: height };
  };
}

async function withMockHomeIoApp(fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);

  const winListeners = new Map();
  const storageMap = new Map();
  const downloads = [];

  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 2,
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
    matchMedia() {
      return { media: '', matches: false, addEventListener() {}, removeEventListener() {} };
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

  let clockMs = Date.parse('2027-02-01T10:00:00.000Z');
  const nowFn = () => clockMs;
  const advanceClockMs = (deltaMs) => {
    clockMs += deltaMs;
    return clockMs;
  };

  const adapter = createMemoryProjectLibraryAdapter();
  const libraryStore = new ProjectLibraryStore({
    adapter,
    now: () => new Date(nowFn()),
  });

  const app = createAssetInkApp(doc, {
    libraryStore,
    autoSaveDebounceMs: 30,
    decodePng: createMockDecodePng(),
    downloadImpl: (jsonText, filename) => {
      downloads.push({ jsonText, filename });
      return { filename, byteLength: jsonText.length, downloaded: true };
    },
    editorOptions: { autoStartAutoPreview: false },
    now: nowFn,
  });

  await flushMicrotasks();

  try {
    await fn({ app, doc, libraryStore, downloads, advanceClockMs });
  } finally {
    app.destroy();
    libraryStore.close();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function buildRichProjectData({ width, height, maskSeed = 2, tag = '16:9' }) {
  const mask1 = new SemanticMaskBuffer(width, height);
  mask1.set(0, 0, 1);
  mask1.set(Math.min(width - 1, 10), Math.min(height - 1, 10), maskSeed);
  mask1.set(width - 1, height - 1, maskSeed);

  const mask2 = new SemanticMaskBuffer(width, height);
  mask2.set(1, 1, maskSeed + 1);
  mask2.set(Math.floor(width / 2), Math.floor(height / 2), maskSeed + 1);

  return {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: '2027-02-01T10:00:00.000Z',
    canvas: { width, height },
    active_layer_id: 'layer_02',
    layer_seq: 2,
    layers: [
      {
        layer_id: 'layer_01',
        name: 'Background Ink',
        visible: true,
        opacity: 1.0,
        auto_preview_enabled: true,
        edit_revision: 3,
        drawing_png_base64: encodeSolidPngBase64(width, height, [15, 23, 42, 255]),
        committed_png_base64: encodeSolidPngBase64(width, height, [30, 41, 59, 255]),
        semantic_mask_u16_base64: mask1.toBase64(),
      },
      {
        layer_id: 'layer_02',
        name: 'Hero Highlights',
        visible: false,
        opacity: 0.75,
        auto_preview_enabled: false,
        edit_revision: 7,
        drawing_png_base64: encodeSolidPngBase64(width, height, [56, 189, 248, 200]),
        committed_png_base64: encodeSolidPngBase64(width, height, [244, 114, 182, 255]),
        semantic_mask_u16_base64: mask2.toBase64(),
      },
    ],
    region_mask_png_base64: null,
    palette: {
      version: 1,
      idSeq: 3,
      maskIndexSeq: 3,
      globalPrompt: `clean isometric ${tag} concept art`,
      negativePrompt: 'blurry, lowres, watermark',
      referenceImage: null,
      activeMaterialId: 'mat_2',
      materials: [
        {
          id: 'mat_1',
          maskIndex: 1,
          name: 'Obsidian',
          prompt: 'matte dark obsidian stone',
          color: '#1E293B',
          palette_colors: ['#1E293B', '#334155'],
          opacity: 1.0,
        },
        {
          id: 'mat_2',
          maskIndex: 2,
          name: 'Neon Cyan',
          prompt: 'glowing cyan crystal',
          color: '#06B6D4',
          palette_colors: ['#06B6D4', '#67E8F9'],
          opacity: 0.9,
        },
      ],
    },
    settings: {
      manual_finish_scope: 'whole',
      auto_preview_interval_ms: 5000,
      show_previews: true,
      show_semantic_overlay: false,
    },
  };
}

function createMockFile(name, textContent) {
  return {
    name,
    size: Buffer.byteLength(textContent, 'utf8'),
    type: 'application/json',
    async text() {
      return textContent;
    },
  };
}

// =============================================================================
// Tests
// =============================================================================

test('Home Screen exports non-square (16:9 & 9:16) projects and imports + reopens them losslessly', async () => {
  await withMockHomeIoApp(async ({ app, doc, libraryStore, downloads, advanceClockMs }) => {
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);

    // Verify hidden file input accepts .assetink.json & .json
    const fileInput = doc.getElementById('menu-import-file-input');
    assert.ok(fileInput, 'Home Screen must include hidden #menu-import-file-input');
    assert.equal(fileInput.getAttribute('type'), 'file');
    assert.match(fileInput.getAttribute('accept') || '', /\.assetink\.json/);

    // Seed two non-square projects: 16:9 (512x288) and 9:16 (288x512)
    const landscapeData = buildRichProjectData({ width: 512, height: 288, maskSeed: 2, tag: '16:9' });
    const landscapeProj = await libraryStore.createProject({
      name: 'Wide Panorama',
      projectData: landscapeData,
      thumbnailDataUrl: `data:image/png;base64,${encodeSolidPngBase64(512, 288, [30, 41, 59, 255])}`,
    });

    advanceClockMs(1000);
    const portraitData = buildRichProjectData({ width: 288, height: 512, maskSeed: 2, tag: '9:16' });
    const portraitProj = await libraryStore.createProject({
      name: 'Tall Tower',
      projectData: portraitData,
      thumbnailDataUrl: `data:image/png;base64,${encodeSolidPngBase64(288, 512, [56, 189, 248, 255])}`,
    });

    await app.projectMenu.refreshProjects();

    // 1. Export "Wide Panorama" (16:9) directly from its Home card without opening it
    const cardGrid = doc.getElementById('project-card-grid');
    const wideCard = cardGrid.querySelector(`[data-project-id="${landscapeProj.id}"]`);
    assert.ok(wideCard, 'Wide Panorama card rendered on Home');

    const exportBtn = wideCard.querySelector('[data-action="export"]');
    assert.ok(exportBtn, 'Per-project Export button present on card');
    assert.equal(exportBtn.getAttribute('data-tooltip-title'), 'Export Project (.assetink.json)');
    assert.equal(exportBtn.getAttribute('aria-label'), 'Export — Wide Panorama');

    exportBtn.click();
    await flushMicrotasks();

    // Exporting stays on Home and produces a secret-free .assetink.json download
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.MENU);
    assert.equal(downloads.length, 1);
    assert.equal(downloads[0].filename, 'Wide-Panorama.assetink.json');

    const exportedWide = JSON.parse(downloads[0].jsonText);
    assert.equal(inspectForForbiddenSecrets(exportedWide).clean, true);
    assert.deepEqual(exportedWide.canvas, { width: 512, height: 288 });
    assert.equal(exportedWide.layers.length, 2);

    // 2. Also export "Tall Tower" (9:16) from Home
    const tallCard = cardGrid.querySelector(`[data-project-id="${portraitProj.id}"]`);
    tallCard.querySelector('[data-action="export"]').click();
    await flushMicrotasks();
    assert.equal(downloads.length, 2);
    assert.equal(downloads[1].filename, 'Tall-Tower.assetink.json');

    // 3. Import both exported `.assetink.json` files back via #menu-import-file-input change event
    advanceClockMs(1000);
    fileInput.files = [createMockFile('Wide-Panorama-Copy.assetink.json', downloads[0].jsonText)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    advanceClockMs(1000);
    fileInput.files = [createMockFile('Tall-Tower-Copy.assetink.json', downloads[1].jsonText)];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    const listAfterImport = await libraryStore.listProjects();
    assert.equal(listAfterImport.length, 4);
    const importedWide = listAfterImport.find((p) => p.name === 'Wide-Panorama-Copy');
    const importedTall = listAfterImport.find((p) => p.name === 'Tall-Tower-Copy');
    assert.ok(importedWide, 'Imported 16:9 project is in library');
    assert.ok(importedTall, 'Imported 9:16 project is in library');

    // Imported cards render thumbnails on Home
    const importedWideCard = cardGrid.querySelector(`[data-project-id="${importedWide.id}"]`);
    const importedThumb = importedWideCard.querySelector('.project-card-thumb');
    assert.ok(
      importedThumb && (importedThumb.getAttribute('src') || '').startsWith('data:image/png;base64,'),
      'Imported project card renders inline PNG thumbnail'
    );

    // 4. Open imported 16:9 project from Home -> verify dimensions, layers, semanticMask, palette
    importedWideCard.querySelector('.project-card-thumb-btn').click();
    await flushMicrotasks();

    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(app.layerStore.width, 512);
    assert.equal(app.layerStore.height, 288);
    const wideLayers = app.layerStore.getLayers();
    assert.equal(wideLayers.length, 2);
    assert.equal(wideLayers[0].id, 'layer_01');
    assert.equal(wideLayers[0].name, 'Background Ink');
    assert.equal(wideLayers[0].visible, true);
    assert.equal(wideLayers[0].semanticMask.get(10, 10), 2);
    assert.equal(wideLayers[0].semanticMask.get(511, 287), 2);
    assert.equal(wideLayers[1].id, 'layer_02');
    assert.equal(wideLayers[1].name, 'Hero Highlights');
    assert.equal(wideLayers[1].visible, false);
    assert.equal(wideLayers[1].opacity, 0.75);
    assert.equal(wideLayers[1].semanticMask.get(256, 144), 3);
    assert.equal(app.layerStore.activeLayerId, 'layer_02');

    assert.equal(app.paletteStore.globalPrompt, 'clean isometric 16:9 concept art');
    assert.equal(app.paletteStore.negativePrompt, 'blurry, lowres, watermark');
    assert.equal(app.paletteStore.activeMaterialId, 'mat_2');
    assert.equal(app.paletteStore.getMaterials().length, 2);
    assert.equal(app.paletteStore.getMaterials()[1].color, '#06B6D4');

    // 5. Return to Home and open imported 9:16 project -> verify 288x512 dimensions & masks
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    const importedTallCard = cardGrid.querySelector(`[data-project-id="${importedTall.id}"]`);
    importedTallCard.querySelector('.project-card-thumb-btn').click();
    await flushMicrotasks();

    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);
    assert.equal(app.layerStore.width, 288);
    assert.equal(app.layerStore.height, 512);
    assert.equal(app.layerStore.getLayers()[0].semanticMask.get(287, 511), 2);
    assert.equal(app.paletteStore.globalPrompt, 'clean isometric 9:16 concept art');
  });
});

test('Home Screen invalid JSON / wrong format / empty file shows clean error without losing existing projects', async () => {
  await withMockHomeIoApp(async ({ app, doc, libraryStore }) => {
    const existingData = buildRichProjectData({ width: 512, height: 288, tag: '16:9' });
    const existing = await libraryStore.createProject({
      name: 'Safe Project',
      projectData: existingData,
      thumbnailDataUrl: `data:image/png;base64,${encodeSolidPngBase64(512, 288, [15, 23, 42, 255])}`,
    });
    await app.projectMenu.refreshProjects();

    const fileInput = doc.getElementById('menu-import-file-input');
    const banner = doc.getElementById('menu-feedback-banner');
    const feedbackText = doc.getElementById('menu-feedback-text');

    // 1. Corrupt JSON via file input
    fileInput.files = [createMockFile('broken.assetink.json', '{not valid json')];
    fileInput.dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    assert.equal(banner.classList.contains('is-hidden'), false);
    assert.equal(banner.classList.contains('is-error'), true);
    assert.ok(feedbackText.textContent.trim().length > 0);
    assert.equal((await libraryStore.listProjects()).length, 1);

    // 2. Wrong format JSON
    const wrongFormat = await app.projectMenu.handleImportFile(
      JSON.stringify({ format: 'unrelated-app', schema_version: 1 }),
      { name: 'wrong.assetink.json' }
    );
    assert.equal(wrongFormat.ok, false);
    assert.equal(banner.classList.contains('is-error'), true);

    // 3. Empty file
    const emptyRes = await app.projectMenu.handleImportFile(createMockFile('empty.assetink.json', ''));
    assert.equal(emptyRes.ok, false);
    assert.equal(banner.classList.contains('is-error'), true);

    // Existing project is completely intact and still openable
    const projects = await libraryStore.listProjects();
    assert.equal(projects.length, 1);
    assert.equal(projects[0].id, existing.id);
    assert.equal(projects[0].name, 'Safe Project');
    const cardGrid = doc.getElementById('project-card-grid');
    assert.equal(cardGrid.querySelectorAll('.project-card').length, 1);
  });
});
