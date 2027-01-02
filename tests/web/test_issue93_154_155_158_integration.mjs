/**
 * Comprehensive Cross-Issue Web Integration Regression Suite:
 *   Issues #93 (PR #193 active card blue border + aria-current, no "Active" badge)
 *        + #154 (Trailing '+' 26x26 swatch button in #material-swatches)
 *        + #155 (Unified single-frame Global Style Reference '+' slot / thumbnail / '×' + async switch guard)
 *        + #156 (Zero per-material reference UI/transmission + lossless legacy materials[0].reference preservation)
 *        + #158 (3-chip Material & Global Prompt suggestions, Negative Prompt exclusion, IME guard, stale discard)
 *
 * Exercises all five features together through the real mounted `createAssetInkApp`,
 * `mountProjectMenuView`, `ProjectSessionCoordinator`, `ProjectLibraryStore`,
 * `projectFormat.js`, `palettePanel.js`, `connectionPanel.js`, `ConnectionManager`,
 * `AutoPreviewScheduler`, `ManualFinishController`, and `PromptSuggestionController`
 * across live project switches and `.assetink.json` export/import round-trips.
 *
 * Run with:
 *   node --test tests/web/test_issue93_154_155_158_integration.mjs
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
import { serializeProject, validateAndParseProject } from '../../web/src/storage/projectFormat.js';
import { WORKSPACE_VIEWS, PROMPT_SUGGESTION_STATUS } from '../../web/src/editor/index.js';
import { buildBlankProjectBundle } from '../../web/src/ui/projectMenuView.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_DIR = path.join(REPO_ROOT, 'web');
const INDEX_HTML_PATH = path.join(WEB_DIR, 'index.html');
const STYLES_CSS_PATH = path.join(WEB_DIR, 'styles.css');

const JAPANESE_RE = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

// =============================================================================
// Deterministic Fake Clock, Deferred Helpers & 8-bit Straight-Alpha PNG Codec
// =============================================================================

function createFakeClock(startMs = Date.parse('2027-01-01T09:00:00.000Z')) {
  let now = startMs;
  let nextId = 1;
  const timers = new Map();

  function setTimeoutFn(fn, ms) {
    const id = nextId++;
    timers.set(id, { id, fn, runAt: now + Math.max(0, Number(ms) || 0), interval: null });
    return id;
  }

  function clearTimeoutFn(id) {
    timers.delete(id);
  }

  function setIntervalFn(fn, ms) {
    const id = nextId++;
    const step = Math.max(10, Number(ms) || 10);
    timers.set(id, { id, fn, runAt: now + step, interval: step });
    return id;
  }

  function clearIntervalFn(id) {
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
      if (earliest.interval !== null) {
        earliest.runAt = now + earliest.interval;
      } else {
        timers.delete(earliest.id);
      }
      earliest.fn();
    }
    now = target;
  }

  return {
    nowMs: () => now,
    setTimeoutFn,
    clearTimeoutFn,
    setIntervalFn,
    clearIntervalFn,
    advanceBy,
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

async function flushMicrotasks(rounds = 80) {
  const count = Math.max(rounds, 80);
  for (let i = 0; i < count; i += 1) {
    await Promise.resolve();
  }
}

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
function encodeSolidPngBase64(width, height, rgba = [120, 160, 200, 255]) {
  const w = Math.max(1, Math.floor(width || 1));
  const h = Math.max(1, Math.floor(height || 1));
  const key = `${w}x${h}:${rgba.join(',')}`;
  if (PNG_CACHE.has(key)) return PNG_CACHE.get(key);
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

function readPngDimensionsFromDataUrlOrBase64(input, fallbackW = 64, fallbackH = 64) {
  if (typeof input !== 'string') return { width: fallbackW, height: fallbackH };
  const clean = input.startsWith('data:image/png;base64,') ? input.slice(22) : input;
  try {
    const buf = Buffer.from(clean, 'base64');
    if (buf.length >= 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
      return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
    }
  } catch {
    // Fall back when input is non-PNG or malformed.
  }
  return { width: fallbackW, height: fallbackH };
}

function colorForFileName(name) {
  let hash = 17;
  for (const ch of String(name || 'ref')) {
    hash = (hash * 31 + ch.charCodeAt(0)) & 0xffffff;
  }
  return [(hash >>> 16) & 0xff, (hash >>> 8) & 0xff, hash & 0xff, 255];
}

// =============================================================================
// Unified Headless Studio DOM Harness (Supports #93, #154, #155, #156, #158)
// =============================================================================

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
  if (!s) return false;
  let rest = s;

  // Tag prefix (optional)
  const tagMatch = rest.match(/^([a-zA-Z][a-zA-Z0-9-]*)/);
  if (tagMatch) {
    if (el.tagName !== tagMatch[1].toUpperCase()) return false;
    rest = rest.slice(tagMatch[0].length);
  }

  // Remaining #id, .class, and [attr="val"] tokens
  while (rest.length > 0) {
    if (rest.startsWith('#')) {
      const m = rest.match(/^#([A-Za-z0-9_-]+)/);
      if (!m || el.id !== m[1]) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('.')) {
      const m = rest.match(/^\.([A-Za-z0-9_-]+)/);
      if (!m || !el.classList.contains(m[1])) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('[')) {
      const m = rest.match(/^\[([A-Za-z0-9_-]+)(?:="([^"]*)")?\]/);
      if (!m) return false;
      const [, attr, val] = m;
      if (!el._attrs.has(attr)) return false;
      if (val !== undefined && el._attrs.get(attr) !== val) return false;
      rest = rest.slice(m[0].length);
    } else {
      return false;
    }
  }
  return true;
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
    this._rect = { left: 40, top: 40, width: 220, height: 112, right: 260, bottom: 152 };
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
    if (this.parentNode) {
      this.parentNode.removeChild(this);
    }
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
      const prev = this.ownerDocument.activeElement;
      if (prev && prev !== this) {
        this.ownerDocument.activeElement = this;
        prev.dispatchEvent({ type: 'focusout', target: prev, relatedTarget: this, bubbles: true });
      } else {
        this.ownerDocument.activeElement = this;
      }
    }
    this.dispatchEvent({ type: 'focusin', target: this, bubbles: true });
  }

  blur(relatedTarget = null) {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = relatedTarget || null;
    }
    this.dispatchEvent({ type: 'focusout', target: this, relatedTarget, bubbles: true });
  }

  select() {}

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
    const groups = selector.split(',').map((p) => p.trim()).filter(Boolean);
    const out = [];
    const seen = new Set();
    const matchesDescendantChain = (el, chain) => {
      if (!matchesSimpleSelector(el, chain[chain.length - 1])) return false;
      let idx = chain.length - 2;
      let cur = el.parentNode;
      while (idx >= 0 && cur && cur !== this.parentNode) {
        if (matchesSimpleSelector(cur, chain[idx])) {
          idx -= 1;
        }
        cur = cur.parentNode;
      }
      return idx < 0;
    };
    const chains = groups.map((g) => g.split(/\s+/).filter(Boolean));
    const walk = (node) => {
      for (const c of node.children) {
        if (chains.some((chain) => matchesDescendantChain(c, chain)) && !seen.has(c)) {
          seen.add(c);
          out.push(c);
        }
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

function makeHttpResponse(body, status = 200) {
  const textBody = JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    async text() {
      return textBody;
    },
    async json() {
      return body;
    },
  };
}

function createMockGpuServer({
  promptSuggestionsSupported = true,
  advertiseLegacyPerMaterialRef = true,
  onSuggest = null,
  onGenerate = null,
} = {}) {
  const log = {
    allUrls: [],
    suggestRequests: [],
    generateRequests: [],
    cancelRequests: [],
  };

  const health = {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'gpu',
    gpu: { available: true, device_name: 'NVIDIA A100-SXM4-40GB' },
  };

  const capabilities = {
    api_version: '0.1.0',
    server_kind: 'gpu',
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    modes: {
      preview: { supported: true, supports_negative_prompt: true },
      finish: {
        supported: true,
        supports_negative_prompt: true,
        supports_region_mask: true,
        supports_material_masks: true,
      },
    },
    reference_image: { supported: true, modes: ['style'], default_weight: 0.6 },
    materials: {
      supported: true,
      max_materials: 16,
      ...(advertiseLegacyPerMaterialRef ? { supports_per_material_reference: true } : {}),
    },
    features: {
      cancellation: true,
      stage_timings: true,
      prompt_suggestions: promptSuggestionsSupported,
      ...(advertiseLegacyPerMaterialRef ? { per_material_reference: true } : {}),
    },
  };

  const fetchImpl = async (url, init = {}) => {
    const u = String(url);
    log.allUrls.push(u);

    if (u.endsWith('/health')) {
      return makeHttpResponse(health, 200);
    }
    if (u.endsWith('/capabilities')) {
      return makeHttpResponse(capabilities, 200);
    }
    if (u.endsWith('/suggest-prompts')) {
      const payload = JSON.parse(init.body);
      log.suggestRequests.push({ url: u, payload, signal: init.signal });
      if (typeof onSuggest === 'function') {
        return onSuggest(payload, init);
      }
      if (payload.field_kind === 'global') {
        return makeHttpResponse({
          suggestions: ['crisp cel-shaded RPG prop', 'warm rim lighting', 'clean studio shadows'],
          language: payload.detected_language || 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['weathered grain', 'brass rivets', 'subtle satin sheen'],
        language: payload.detected_language || 'en',
        backend: 'heuristic',
      });
    }
    if (u.endsWith('/generate')) {
      const payload = JSON.parse(init.body);
      log.generateRequests.push({ url: u, payload, signal: init.signal });
      if (typeof onGenerate === 'function') {
        return onGenerate(payload, init);
      }
      const dims = readPngDimensionsFromDataUrlOrBase64(payload.image_png_base64, 512, 512);
      return makeHttpResponse({
        api_version: '0.1.0',
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode || 'preview',
        status: 'completed',
        width: dims.width,
        height: dims.height,
        image_png_base64: encodeSolidPngBase64(dims.width, dims.height, [90, 140, 210, 255]),
        applied_settings: { mode: payload.mode || 'preview' },
        timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 10, encode_ms: 2, total_ms: 15 },
        warnings: [],
      });
    }
    if (u.includes('/cancel')) {
      log.cancelRequests.push(u);
      return makeHttpResponse({ cancelled: true, status: 'cancelled' }, 200);
    }
    return makeHttpResponse({ error_code: 'NOT_FOUND', message: `Unhandled URL ${u}` }, 404);
  };

  return { fetchImpl, log, capabilities };
}

function paintMaterialRect(layerStore, layerId, mat, x = 4, y = 4, w = 24, h = 24) {
  const layer = layerStore.getLayer(layerId);
  assert.ok(layer, `Layer "${layerId}" must exist`);
  layer.drawingCtx.fillStyle = mat.color;
  layer.drawingCtx.fillRect(x, y, w, h);
  for (let py = y; py < y + h; py += 1) {
    for (let px = x; px < x + w; px += 1) {
      layer.semanticMask.set(px, py, mat.maskIndex);
    }
  }
  layerStore.incrementEditRevision(layer.id);
}

function assertActiveProjectCard(grid, expectedProjectId) {
  const cards = grid.querySelectorAll('.project-card');
  assert.ok(cards.length >= 1, 'At least one project card must be rendered');
  assert.equal(
    grid.querySelector('.project-card-active-badge'),
    null,
    'Stale .project-card-active-badge element must NEVER be rendered (PR #193)'
  );
  let matched = 0;
  for (const card of cards) {
    const isExpected = card.getAttribute('data-project-id') === expectedProjectId;
    assert.equal(
      card.classList.contains('is-active'),
      isExpected,
      `Card ${card.getAttribute('data-project-id')} .is-active mismatch`
    );
    assert.equal(
      card.getAttribute('aria-current'),
      isExpected ? 'true' : null,
      `Card ${card.getAttribute('data-project-id')} aria-current mismatch (PR #193)`
    );
    // Ensure no stale standalone "Active" badge text appears inside any card
    for (const child of card.querySelectorAll('span, div, button')) {
      assert.notEqual(
        child.textContent.trim(),
        'Active',
        'No card element may display a stale "Active" badge label (PR #193)'
      );
    }
    if (isExpected) matched += 1;
  }
  assert.equal(matched, 1, `Expected exactly 1 active card for project "${expectedProjectId}"`);
}

function createMockDecodePng() {
  return async (b64) => {
    const { width, height } = readPngDimensionsFromDataUrlOrBase64(b64, 512, 512);
    return { width, height, naturalWidth: width, naturalHeight: height };
  };
}

async function withIntegratedStudioApp(
  {
    width = 1280,
    height = 800,
    dpr = 2,
    initialView = WORKSPACE_VIEWS.MENU,
    autoSaveEnabled = true,
    autoSaveDebounceMs = 20,
    fileReaderFactory = null,
    imageFactory = null,
    server = null,
    editorOptions = {},
  } = {},
  fn
) {
  const html = readText(INDEX_HTML_PATH);
  const doc = buildMockDocumentFromHtml(html);
  const clock = createFakeClock();
  const downloads = [];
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
        const dims = readPngDimensionsFromDataUrlOrBase64(val, 64, 64);
        this.naturalWidth = dims.width;
        this.naturalHeight = dims.height;
        this.width = dims.width;
        this.height = dims.height;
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

  const libraryStore = new ProjectLibraryStore({
    adapter: createMemoryProjectLibraryAdapter(),
    now: () => new Date(clock.nowMs()),
  });

  const decodePng = createMockDecodePng();
  const mockServer = server || createMockGpuServer();

  const app = createAssetInkApp(doc, {
    initialView,
    libraryStore,
    autoSaveEnabled,
    autoSaveDebounceMs,
    decodePng,
    now: clock.nowMs,
    downloadImpl: (jsonText, filename) => {
      downloads.push({ jsonText, filename });
      return { filename, byteLength: jsonText.length, downloaded: true };
    },
    editorOptions: {
      autoStartAutoPreview: false,
      fetchImpl: mockServer.fetchImpl,
      nowMs: clock.nowMs,
      scheduleTimeout: clock.setTimeoutFn,
      clearTimeoutFn: clock.clearTimeoutFn,
      scheduleInterval: clock.setIntervalFn,
      clearIntervalFn: clock.clearIntervalFn,
      decodePng,
      promptSuggestionOptions: {
        debounceMs: 250,
        requestTimeoutMs: 4500,
        holdIdleTimeoutMs: 4000,
      },
      ...editorOptions,
    },
  });

  await flushMicrotasks();

  try {
    await fn({ app, doc, win, clock, libraryStore, downloads, server: mockServer });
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
// 1. PR #193 Project Menu Active Card (#93): Blue Border + aria-current, No "Active" Badge
// =============================================================================

test('1. PR #193 (#93): Project Menu marks active card with .is-active blue border + aria-current="true", zero "Active" badge, and moves cleanly on A <-> B switch', async () => {
  // Verify CSS contract in web/styles.css directly
  const css = readText(STYLES_CSS_PATH);
  const activeCardRule = css.match(/\.project-card\.is-active\s*\{([^}]*)\}/);
  assert.ok(activeCardRule, 'web/styles.css must define .project-card.is-active');
  assert.match(activeCardRule[1], /border-color:\s*var\(--accent\)/, '.project-card.is-active must apply blue accent border');
  assert.match(activeCardRule[1], /box-shadow:[^;]*rgba\(37,\s*99,\s*235/, '.project-card.is-active must apply blue ring box-shadow');
  assert.equal(
    css.includes('.project-card-active-badge'),
    false,
    'web/styles.css must not retain removed .project-card-active-badge rule (PR #193)'
  );

  await withIntegratedStudioApp({ initialView: WORKSPACE_VIEWS.MENU }, async ({ app, doc, clock, libraryStore }) => {
    const grid = doc.getElementById('project-card-grid');

    // Verify unsaved live canvas card (before creating saved projects) also has .is-active + aria-current="true" & no "Active" badge
    app.returnToEditor();
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assert.equal(grid.querySelectorAll('.project-card').length, 1);
    assertActiveProjectCard(grid, null);

    const bundleA = buildBlankProjectBundle({ width: 512, height: 512 });
    const bundleB = buildBlankProjectBundle({ width: 256, height: 256 });

    const createdA = await app.projectSession.createAndOpenProject({
      name: 'Project A',
      projectData: bundleA.projectData,
      thumbnailDataUrl: bundleA.thumbnailDataUrl,
    });
    assert.equal(createdA.ok, true);
    clock.advanceBy(60_000);

    const createdB = await app.projectSession.createAndOpenProject({
      name: 'Project B',
      projectData: bundleB.projectData,
      thumbnailDataUrl: bundleB.thumbnailDataUrl,
    });
    assert.equal(createdB.ok, true);

    // Return to Project Menu -> Project B is active
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assert.equal(grid.querySelectorAll('.project-card').length, 2);
    assertActiveProjectCard(grid, createdB.projectId);

    // Click Project A's thumbnail card to switch from Project B -> Project A
    const cardA = grid.querySelector(`.project-card[data-project-id="${createdA.projectId}"]`);
    assert.ok(cardA);
    cardA.querySelector('.project-card-thumb-btn').click();
    await flushMicrotasks(20);
    assert.equal(app.projectSession.activeProjectId, createdA.projectId);
    assert.equal(app.projectSession.view, WORKSPACE_VIEWS.EDITOR);

    // Return to Project Menu -> active indicator moved cleanly to Project A
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assertActiveProjectCard(grid, createdA.projectId);

    // Switch back from Project A -> Project B via card click
    const cardB = grid.querySelector(`.project-card[data-project-id="${createdB.projectId}"]`);
    assert.ok(cardB);
    cardB.querySelector('.project-card-thumb-btn').click();
    await flushMicrotasks(20);
    assert.equal(app.projectSession.activeProjectId, createdB.projectId);

    // Return to menu & rename Project B inline -> active card stays on Project B with zero "Active" badge
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();
    assertActiveProjectCard(grid, createdB.projectId);

    const activeCardB = grid.querySelector(`.project-card[data-project-id="${createdB.projectId}"]`);
    activeCardB.querySelector('.project-card-name').dispatchEvent({ type: 'dblclick' });
    const renameInput = activeCardB.querySelector('.project-card-name-input');
    assert.ok(renameInput, 'Double-click starts inline rename on active card');
    renameInput.value = 'Project B Renamed';
    renameInput.dispatchEvent({ type: 'keydown', key: 'Enter' });
    await flushMicrotasks(20);

    assertActiveProjectCard(grid, createdB.projectId);
    assert.equal(
      grid.querySelector(`.project-card[data-project-id="${createdB.projectId}"] .project-card-name`)
        .textContent,
      'Project B Renamed'
    );
    assert.equal((await libraryStore.listProjects()).length, 2);
  });
});

// =============================================================================
// 2. #154 Trailing '+' Swatch (26x26) + Project A -> B -> A & .assetink.json Round-Trip
// =============================================================================

test('2. #154: #material-swatches ends with 26x26 "+" button, adds unregistered color once, and preserves swatches across A -> B -> A switch & round-trip', async () => {
  // Verify CSS geometry in web/styles.css: 26x26 trailing '+' matching .material-swatch-btn
  const css = readText(STYLES_CSS_PATH);
  const swatchRule = css.match(/\.material-swatch-btn\s*\{([^}]*)\}/);
  const addRule = css.match(/\.material-swatch-add-btn\s*\{([^}]*)\}/);
  assert.ok(swatchRule && addRule, 'Both .material-swatch-btn and .material-swatch-add-btn must exist in web/styles.css');
  assert.match(swatchRule[1], /width:\s*26px/);
  assert.match(swatchRule[1], /height:\s*26px/);
  assert.match(addRule[1], /width:\s*26px/);
  assert.match(addRule[1], /height:\s*26px/);
  assert.match(addRule[1], /flex:\s*0 0 26px/);

  await withIntegratedStudioApp({ initialView: WORKSPACE_VIEWS.EDITOR }, async ({ app, doc, libraryStore }) => {
    const swatchesEl = doc.getElementById('material-swatches');
    const colorChip = doc.getElementById('input-material-color');
    const addBtn = doc.getElementById('btn-add-material-color');

    assert.ok(swatchesEl && colorChip && addBtn);
    assert.equal(addBtn.textContent, '+');
    assert.equal(addBtn.classList.contains('material-swatch-add-btn'), true);
    assert.equal(addBtn.getAttribute('data-tooltip-title'), 'Add Color');
    assert.equal(
      swatchesEl.children[swatchesEl.children.length - 1],
      addBtn,
      'Trailing "+" button must be the last child of #material-swatches'
    );
    // Zero legacy "+ Add Color" button
    for (const btn of doc.getElementById('object-palette-panel').querySelectorAll('button')) {
      assert.equal(btn.textContent.includes('+ Add Color'), false);
    }

    // Create Project A & open it
    const projA = await app.projectSession.createAndOpenProject({
      name: 'Swatch Project A',
      projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
    });
    assert.equal(projA.ok, true);

    // Pick unregistered color #2A9D8F via color input (does NOT auto-add swatch)
    const initialCount = app.paletteStore.getActiveMaterial().paletteColors.length;
    colorChip.value = '#2A9D8F';
    colorChip.dispatchEvent({ type: 'input' });
    assert.equal(app.paletteStore.getActiveMaterial().color, '#2A9D8F');
    assert.equal(
      app.paletteStore.getActiveMaterial().paletteColors.length,
      initialCount,
      'Picking a new color must not auto-add a swatch before clicking "+"'
    );

    // Click trailing "+" -> adds #2A9D8F ONCE
    addBtn.click();
    const afterFirstAdd = app.paletteStore.getActiveMaterial().paletteColors.slice();
    assert.equal(afterFirstAdd.length, initialCount + 1);
    assert.equal(afterFirstAdd[afterFirstAdd.length - 1], '#2A9D8F');
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);

    // Clicking "+" again while #2A9D8F is ALREADY registered opens picker instead of duplicating
    let pickerOpens = 0;
    colorChip.showPicker = () => {
      pickerOpens += 1;
    };
    addBtn.click();
    assert.equal(pickerOpens, 1, 'Clicking "+" on an already-saved color opens picker');
    assert.deepEqual(
      app.paletteStore.getActiveMaterial().paletteColors,
      afterFirstAdd,
      'Clicking "+" on an already-saved color must not duplicate swatches'
    );

    // Mid-pick input does NOT add; confirming via change adds #E76F51 ONCE
    colorChip.value = '#112233';
    colorChip.dispatchEvent({ type: 'input' });
    assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, afterFirstAdd);
    colorChip.value = '#E76F51';
    colorChip.dispatchEvent({ type: 'change' });
    const expectedASwatches = [...afterFirstAdd, '#E76F51'];
    assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, expectedASwatches);
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);

    // Switching between materials within Project A preserves mat_wood swatches & keeps '+' trailing
    app.engine.selectMaterial('mat_metal');
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);
    app.engine.selectMaterial('mat_wood');
    assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, expectedASwatches);
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);

    // Save Project A
    const savedA = await app.projectSession.saveActiveProject();
    assert.equal(savedA.ok, true);

    // Create & switch to Project B with its own distinct swatch #7C3AED
    const projB = await app.projectSession.createAndOpenProject({
      name: 'Swatch Project B',
      projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
    });
    assert.equal(projB.ok, true);
    colorChip.value = '#7C3AED';
    colorChip.dispatchEvent({ type: 'input' });
    addBtn.click();
    const expectedBSwatches = app.paletteStore.getActiveMaterial().paletteColors.slice();
    assert.equal(expectedBSwatches.includes('#7C3AED'), true);
    assert.equal(expectedBSwatches.includes('#2A9D8F'), false);
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);
    assert.equal((await app.projectSession.saveActiveProject()).ok, true);

    // Switch Project B -> Project A: Project A's registered swatches & trailing "+" intact
    const backToA = await app.projectSession.openProject(projA.projectId);
    assert.equal(backToA.ok, true);
    assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, expectedASwatches);
    const renderedSwatchColors = swatchesEl
      .querySelectorAll('.material-swatch-btn')
      .map((btn) => btn.style.backgroundColor);
    assert.deepEqual(renderedSwatchColors, expectedASwatches);
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);

    // Export Project A -> Import -> Open copy -> swatches & trailing "+" survive round-trip
    const exported = await libraryStore.exportProjectFileJson(projA.projectId);
    const imported = await libraryStore.importProjectFileJson(exported.jsonText, {
      name: 'Swatch Project A Copy',
    });
    const openedCopy = await app.projectSession.openProject(imported.id);
    assert.equal(openedCopy.ok, true);
    assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, expectedASwatches);
    assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addBtn);
  });
});

// =============================================================================
// 3. #155 Single-Frame Global Reference '+' Slot + Async Project-Switch Guard
// =============================================================================

test('3. #155: Single-frame "+" slot (zero external buttons), thumbnail + top-right "×", and async switch guard prevents Project A -> B leakage', async () => {
  const pendingReaders = [];
  const pendingImages = [];
  let deferReaders = false;
  let deferImages = false;

  class ControllableFileReader {
    readAsDataURL(file) {
      const rgba = file._mockRgba || colorForFileName(file.name);
      const dataUrl = `data:image/png;base64,${encodeSolidPngBase64(16, 16, rgba)}`;
      const complete = () => {
        this.result = dataUrl;
        if (typeof this.onload === 'function') this.onload();
      };
      const fail = () => {
        if (typeof this.onerror === 'function') this.onerror(new Error('reader error'));
      };
      if (deferReaders) pendingReaders.push({ file, complete, fail });
      else complete();
    }
  }

  class ControllableImage {
    set src(val) {
      this._src = val;
      const dims = readPngDimensionsFromDataUrlOrBase64(val, 48, 48);
      const complete = () => {
        this.naturalWidth = dims.width;
        this.naturalHeight = dims.height;
        this.width = dims.width;
        this.height = dims.height;
        if (typeof this.onload === 'function') this.onload();
      };
      const fail = () => {
        if (typeof this.onerror === 'function') this.onerror(new Error('decode error'));
      };
      if (deferImages) pendingImages.push({ src: val, complete, fail });
      else complete();
    }
    get src() {
      return this._src;
    }
  }

  await withIntegratedStudioApp(
    {
      initialView: WORKSPACE_VIEWS.EDITOR,
      autoSaveEnabled: false,
      fileReaderFactory: ControllableFileReader,
      imageFactory: ControllableImage,
    },
    async ({ app, doc, libraryStore }) => {
      app.setStudioTab('reference', { openSidebar: true, toggleIfSame: false });

      const refPanel = doc.getElementById('editor-ref-panel');
      const dropzone = doc.getElementById('editor-ref-dropzone');
      const emptyEl = doc.getElementById('editor-ref-empty');
      const thumbStage = doc.getElementById('editor-ref-thumb-stage');
      const thumbCanvas = doc.getElementById('editor-ref-thumb');
      const clearBtn = doc.getElementById('editor-btn-ref-clear');
      const fileInput = doc.getElementById('editor-input-ref-file');
      const statusEl = doc.getElementById('editor-ref-status');

      // 3a. Empty state: single '+' slot, ZERO external Choose Image / Clear buttons
      assert.ok(dropzone && emptyEl && thumbStage && thumbCanvas && clearBtn && fileInput);
      assert.equal(dropzone.classList.contains('editor-ref-slot'), true);
      assert.equal(dropzone.classList.contains('is-empty'), true);
      assert.equal(dropzone.classList.contains('has-image'), false);
      assert.equal(emptyEl.querySelector('.editor-ref-plus').textContent.trim(), '+');
      assert.equal(thumbStage.classList.contains('is-hidden'), true);
      assert.equal(clearBtn.parentNode, dropzone);
      assert.equal(clearBtn.textContent.trim(), '×');
      assert.equal(clearBtn.classList.contains('is-hidden'), true);
      assert.equal(clearBtn.disabled, true);
      assert.equal(doc.getElementById('editor-btn-ref-select'), null);
      assert.deepEqual(
        refPanel.querySelectorAll('button').map((b) => b.id),
        ['editor-btn-ref-clear'],
        'Only internal top-right "×" button may exist inside #editor-ref-panel'
      );

      // 3b. Attached state: thumbnail + top-right '×', and '×' stops propagation without opening picker
      let pickerOpens = 0;
      const origClick = fileInput.click.bind(fileInput);
      fileInput.click = () => {
        pickerOpens += 1;
        origClick();
      };

      fileInput.files = [{ name: 'attached-style.png', type: 'image/png', _mockRgba: [210, 60, 45, 255] }];
      fileInput.dispatchEvent({ type: 'change' });
      assert.ok(app.paletteStore.referenceImage?.image_png_base64);
      assert.equal(dropzone.classList.contains('has-image'), true);
      assert.equal(dropzone.classList.contains('is-empty'), false);
      assert.equal(emptyEl.classList.contains('is-hidden'), true);
      assert.equal(thumbStage.classList.contains('is-hidden'), false);
      assert.equal(clearBtn.classList.contains('is-hidden'), false);
      assert.equal(clearBtn.disabled, false);
      assert.ok(thumbCanvas.getContext('2d')._drawCount >= 1);

      let stopPropCalled = false;
      clearBtn.dispatchEvent({
        type: 'click',
        target: clearBtn,
        bubbles: true,
        stopPropagation() {
          stopPropCalled = true;
          this._stopped = true;
        },
      });
      assert.equal(stopPropCalled, true, '"×" click must call stopPropagation()');
      assert.equal(pickerOpens, 0, 'Clicking "×" must never open file picker');
      assert.equal(app.paletteStore.referenceImage, null);
      assert.equal(dropzone.classList.contains('is-empty'), true);
      assert.equal(clearBtn.classList.contains('is-hidden'), true);

      // Prepare Project A (no global ref), Project B (ref B, weight 0.45), Project C (no global ref)
      const refBB64 = encodeSolidPngBase64(16, 16, [25, 190, 140, 255]);
      app.paletteStore.setReferenceImage(null);
      const projA = await libraryStore.createProject({
        name: 'Ref Guard A',
        projectData: serializeProject(app),
      });

      app.paletteStore.setReferenceImage({ image_png_base64: refBB64, mode: 'style', weight: 0.45 });
      const projB = await libraryStore.createProject({
        name: 'Ref Guard B',
        projectData: serializeProject(app),
      });

      app.paletteStore.setReferenceImage(null);
      const projC = await libraryStore.createProject({
        name: 'Ref Guard C',
        projectData: serializeProject(app),
      });

      // 3c. Async Switch Guard Stage 1: switch A -> B mid-FileReader
      await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage, null);

      deferReaders = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-a-reader.png', type: 'image/png', _mockRgba: [240, 10, 10, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingReaders.length, 1);

      await app.projectSession.openProject(projB.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);
      assert.equal(app.paletteStore.referenceImage.weight, 0.45);

      // Resolve stale FileReader from Project A AFTER Project B is open -> must NEVER leak into Project B
      pendingReaders.shift().complete();
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);
      assert.equal(app.paletteStore.referenceImage.weight, 0.45);
      assert.equal(dropzone.classList.contains('has-image'), true);

      // 3d. Async Switch Guard Stage 2: switch A -> B mid-Image decode (both onload & late onerror)
      deferReaders = false;
      deferImages = true;
      await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' });
      pendingImages.length = 0;

      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-a-img-ok.png', type: 'image/png', _mockRgba: [250, 140, 10, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingImages.length, 1);
      const staleImgOk = pendingImages.shift();

      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-a-img-err.png', type: 'image/png', _mockRgba: [180, 10, 220, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingImages.length, 1);
      const staleImgErr = pendingImages.shift();

      // Switch to Project B (let Project B's own thumbnail image decode synchronously)
      deferImages = false;
      await app.projectSession.openProject(projB.id, { unsavedDecision: 'discard' });
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);

      // Now fire BOTH stale Project A onload AND stale onerror -> Project B remains 100% clean!
      staleImgOk.complete();
      staleImgErr.fail();
      assert.equal(app.paletteStore.referenceImage.image_png_base64, refBB64);
      assert.equal(app.paletteStore.referenceImage.weight, 0.45);
      assert.equal(statusEl.classList.contains('is-error'), false);

      // 3e. Async Switch Guard Stage 3: switch A -> empty Project C mid-FileReader -> C stays empty '+'
      await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' });
      deferReaders = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-into-empty.png', type: 'image/png', _mockRgba: [255, 0, 128, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingReaders.length, 1);
      await app.projectSession.openProject(projC.id, { unsavedDecision: 'discard' });
      deferReaders = false;
      pendingReaders.shift().complete();
      assert.equal(app.paletteStore.referenceImage, null);
      assert.equal(dropzone.classList.contains('is-empty'), true);
      assert.equal(clearBtn.classList.contains('is-hidden'), true);
    }
  );
});

// =============================================================================
// 4. #156 Zero Material Reference Transmission + Legacy materials[0].reference Preservation
// =============================================================================

test('4. #156: Legacy .assetink.json with materials[0].reference preserves data in storage across switches & re-export while sending ZERO materials[].reference in /generate', async () => {
  const LEGACY_WOOD_PNG = encodeSolidPngBase64(8, 8, [139, 90, 43, 255]);
  const GLOBAL_B_PNG = encodeSolidPngBase64(8, 8, [45, 95, 215, 255]);
  const server = createMockGpuServer({ advertiseLegacyPerMaterialRef: true });

  await withIntegratedStudioApp(
    { initialView: WORKSPACE_VIEWS.EDITOR, server },
    async ({ app, doc, libraryStore }) => {
      // Zero per-material reference UI in Object Palette
      assert.equal(doc.getElementById('material-ref-block'), null);
      assert.equal(doc.getElementById('assetink-material-ref-styles'), null);

      // Build a legacy .assetink.json containing inline `materials[0].reference` and NO global referenceImage
      const legacyBundle = buildBlankProjectBundle({ width: 512, height: 512 }).projectData;
      legacyBundle.palette.materials[0].reference = {
        image_png_base64: LEGACY_WOOD_PNG,
        mode: 'texture',
        weight: 0.75,
      };
      legacyBundle.palette.referenceImage = null;

      // Validate & import legacy .assetink.json into ProjectLibraryStore
      const legacyJsonText = JSON.stringify(legacyBundle, null, 2);
      const parsedCheck = validateAndParseProject(legacyJsonText);
      assert.equal(parsedCheck.ok, true, `Legacy project should validate cleanly: ${parsedCheck.message || ''}`);

      const importedLegacy = await libraryStore.importProjectFileJson(legacyJsonText, {
        name: 'Legacy Wood Ref Prop',
      });

      // Also create Project B with a global Style Reference and NO per-material references
      const bundleB = buildBlankProjectBundle({ width: 512, height: 512 }).projectData;
      bundleB.palette.referenceImage = {
        image_png_base64: GLOBAL_B_PNG,
        mode: 'style',
        weight: 0.65,
      };
      const projB = await libraryStore.createProject({
        name: 'Global Ref Project B',
        projectData: bundleB,
      });

      // Connect to mock GPU server (even though it advertises legacy per_material_reference support!)
      await app.connectionManager.connect();
      assert.equal(app.connectionManager.isConnected(), true);
      assert.equal(app.connectionManager.supportsPerMaterialReference(), false);

      // Open Legacy project
      const openLegacy = await app.projectSession.openProject(importedLegacy.id, { unsavedDecision: 'discard' });
      assert.equal(openLegacy.ok, true);
      assert.equal(doc.getElementById('material-ref-block'), null, 'Legacy load must never mount per-material ref UI');
      assert.deepEqual(
        app.paletteStore.getMaterialReference('mat_wood'),
        { image_png_base64: LEGACY_WOOD_PNG, mode: 'texture', weight: 0.75 },
        'Legacy materials[0].reference must be preserved in PaletteStore'
      );
      assert.equal(
        app.paletteStore.referenceImage,
        null,
        'Legacy materials[0].reference must NEVER be promoted to global Style Reference'
      );

      // Paint mat_wood on Layer 1 -> trigger Auto-Preview AND Manual Finish
      const matWood = app.paletteStore.getMaterial('mat_wood');
      app.engine.setLayerAutoPreview(app.layerStore.activeLayerId, true);
      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, matWood);

      server.log.generateRequests.length = 0;
      const tickRes = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(tickRes.dispatched.length, 1, 'Auto-preview dispatches for edited layer');
      await Promise.all(tickRes.promises);

      const finishRes = await app.manualFinish.generateFinish({ scope: 'whole' });
      assert.equal(finishRes.status, 'ready', `Manual finish failed: ${finishRes.error?.message || finishRes.reason || ''}`);

      assert.equal(server.log.generateRequests.length, 2, 'Captured both preview and finish /generate payloads');
      for (const req of server.log.generateRequests) {
        assert.ok(Array.isArray(req.payload.materials) && req.payload.materials.length >= 1);
        assert.equal(
          req.payload.materials.some((m) => m.id === 'mat_wood'),
          true,
          'mat_wood (which holds legacy materials[0].reference in storage) must be present in payload.materials'
        );
        assert.equal(
          req.payload.reference_image,
          undefined,
          'Legacy material ref must never populate top-level reference_image'
        );
        for (const m of req.payload.materials) {
          assert.equal('reference' in m, false, 'materials[].reference must NEVER be transmitted');
          assert.equal('reference_image' in m, false, 'materials[].reference_image must NEVER be transmitted');
        }
      }

      // Cancel candidate & clear previews before switching so canvas stays clean, then save Legacy project
      await app.manualFinish.cancelCandidate();
      app.engine.clearAllPreviews();
      assert.equal((await app.projectSession.saveActiveProject()).ok, true);

      // Switch to Project B (has global Style Reference, zero material references) & generate
      const openB = await app.projectSession.openProject(projB.id);
      assert.equal(openB.ok, true);
      assert.equal(app.paletteStore.getMaterialReference('mat_wood'), null);
      assert.equal(app.paletteStore.referenceImage?.image_png_base64, GLOBAL_B_PNG);

      app.engine.setLayerAutoPreview(app.layerStore.activeLayerId, true);
      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, app.paletteStore.getMaterial('mat_wood'));
      server.log.generateRequests.length = 0;
      const tickB = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(tickB.dispatched.length, 1);
      await Promise.all(tickB.promises);
      assert.equal(server.log.generateRequests.length, 1);
      assert.equal(
        server.log.generateRequests[0].payload.reference_image?.image_png_base64,
        GLOBAL_B_PNG,
        'Global Style Reference must still be transmitted for Project B'
      );
      for (const m of server.log.generateRequests[0].payload.materials) {
        assert.equal('reference' in m, false);
        assert.equal('reference_image' in m, false);
      }

      // Switch BACK to Legacy project -> verify legacy ref STILL preserved & STILL ZERO transmission
      app.engine.clearAllPreviews();
      const backToLegacy = await app.projectSession.openProject(importedLegacy.id);
      assert.equal(backToLegacy.ok, true);
      assert.deepEqual(app.paletteStore.getMaterialReference('mat_wood'), {
        image_png_base64: LEGACY_WOOD_PNG,
        mode: 'texture',
        weight: 0.75,
      });
      assert.equal(app.paletteStore.referenceImage, null);

      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, app.paletteStore.getMaterial('mat_wood'), 16, 16, 16, 16);
      server.log.generateRequests.length = 0;
      const tickLegacy2 = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(tickLegacy2.dispatched.length, 1);
      await Promise.all(tickLegacy2.promises);
      assert.equal(server.log.generateRequests.length, 1);
      assert.equal(server.log.generateRequests[0].payload.reference_image, undefined);
      for (const m of server.log.generateRequests[0].payload.materials) {
        assert.equal('reference' in m, false);
        assert.equal('reference_image' in m, false);
      }

      // Save, re-export `.assetink.json`, re-import, open copy, and generate once more
      assert.equal((await app.projectSession.saveActiveProject()).ok, true);
      const reExported = await libraryStore.exportProjectFileJson(importedLegacy.id, { pretty: true });
      const reExportedObj = JSON.parse(reExported.jsonText);
      assert.deepEqual(
        reExportedObj.palette.materialReferences.byMaterialId.mat_wood,
        { image_png_base64: LEGACY_WOOD_PNG, mode: 'texture', weight: 0.75 },
        'Re-exported .assetink.json must preserve legacy per-material reference untouched'
      );
      assert.equal(reExportedObj.palette.referenceImage, null);

      const reImported = await libraryStore.importProjectFileJson(reExported.jsonText, {
        name: 'Legacy Re-Imported Copy',
      });
      app.engine.clearAllPreviews();
      assert.equal((await app.projectSession.openProject(reImported.id)).ok, true);
      assert.deepEqual(app.paletteStore.getMaterialReference('mat_wood'), {
        image_png_base64: LEGACY_WOOD_PNG,
        mode: 'texture',
        weight: 0.75,
      });

      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, app.paletteStore.getMaterial('mat_wood'), 32, 32, 12, 12);
      server.log.generateRequests.length = 0;
      const tickReImported = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(tickReImported.dispatched.length, 1);
      await Promise.all(tickReImported.promises);
      assert.equal(server.log.generateRequests.length, 1);
      assert.equal(server.log.generateRequests[0].payload.reference_image, undefined);
      for (const m of server.log.generateRequests[0].payload.materials) {
        assert.equal('reference' in m, false);
        assert.equal('reference_image' in m, false);
      }
    }
  );
});

// =============================================================================
// 5. #158 3-Chip Prompt Suggestions Across Material & Project Switch + IME Guard
// =============================================================================

test('5. #158: 3 tappable chips under Material & Global Prompt (never Negative Prompt), IME isComposing guard, and stale async discard on material/project switch', async () => {
  let nextDeferredSuggest = null;
  let suggestSeq = 0;

  const server = createMockGpuServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      suggestSeq += 1;
      if (nextDeferredSuggest) {
        const d = nextDeferredSuggest;
        nextDeferredSuggest = null;
        return d.promise;
      }
      if (payload.field_kind === 'global') {
        return makeHttpResponse({
          suggestions: [
            `global chip A${suggestSeq}`,
            `global chip B${suggestSeq}`,
            `global chip C${suggestSeq}`,
          ],
          language: 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: [
          `mat chip A${suggestSeq}`,
          `mat chip B${suggestSeq}`,
          `mat chip C${suggestSeq}`,
        ],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withIntegratedStudioApp(
    { initialView: WORKSPACE_VIEWS.EDITOR, server },
    async ({ app, doc, clock, libraryStore }) => {
      await app.connectionManager.connect();
      assert.equal(app.connectionManager.isConnected(), true);

      const projA = await libraryStore.createProject({
        name: 'Suggest Project A',
        projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
      });
      const projB = await libraryStore.createProject({
        name: 'Suggest Project B',
        projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
      });
      assert.equal((await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' })).ok, true);

      const matPromptInput = doc.getElementById('input-material-prompt');
      const matSuggestBox = doc.getElementById('material-prompt-suggestions');
      const matChipsEl = doc.getElementById('material-prompt-suggestions-chips');
      const globalPromptInput = doc.getElementById('input-global-prompt');
      const globalSuggestBox = doc.getElementById('global-prompt-suggestions');
      const globalChipsEl = doc.getElementById('global-prompt-suggestions-chips');
      const negPromptInput = doc.getElementById('input-negative-prompt');
      const globalPanel = doc.getElementById('global-prompt-panel');

      // 5a. Negative Prompt strictly excluded: zero suggestion container under Negative Prompt
      const allSuggestRegions = globalPanel.querySelectorAll('.prompt-suggestions');
      assert.deepEqual(
        allSuggestRegions.map((el) => el.id),
        ['global-prompt-suggestions'],
        'Only Global Prompt may have a suggestion container inside #global-prompt-panel (never Negative Prompt)'
      );
      server.log.suggestRequests.length = 0;
      negPromptInput.focus();
      negPromptInput.value = 'blurry, low quality, extra limbs';
      negPromptInput.dispatchEvent({ type: 'input' });
      clock.advanceBy(1000);
      await flushMicrotasks();
      assert.equal(server.log.suggestRequests.length, 0, 'Typing in Negative Prompt must send 0 suggestion requests');

      // 5b. Material Prompt: 3 tappable chips + append on tap
      matPromptInput.focus();
      await flushMicrotasks();
      assert.equal(matSuggestBox.classList.contains('is-hidden'), false);
      const matChips = matChipsEl.querySelectorAll('.prompt-suggestion-chip');
      assert.equal(matChips.length, 3, 'Material Prompt must render exactly 3 chips');

      const promptBeforeTap = matPromptInput.value;
      const tappedMatPhrase = matChips[0].textContent;
      matChips[0].click();
      await flushMicrotasks();
      assert.equal(
        matPromptInput.value,
        promptBeforeTap ? `${promptBeforeTap}, ${tappedMatPhrase}` : tappedMatPhrase
      );
      assert.equal(app.paletteStore.getActiveMaterial().prompt, matPromptInput.value);

      // 5c. Global Prompt: 3 tappable chips + append on tap
      app.setStudioTab('reference', { openSidebar: true, toggleIfSame: false });
      globalPromptInput.focus();
      await flushMicrotasks();
      assert.equal(globalSuggestBox.classList.contains('is-hidden'), false);
      const globalChips = globalChipsEl.querySelectorAll('.prompt-suggestion-chip');
      assert.equal(globalChips.length, 3, 'Global Prompt must render exactly 3 chips');

      const tappedGlobalPhrase = globalChips[1].textContent;
      globalChips[1].click();
      await flushMicrotasks();
      assert.equal(globalPromptInput.value, tappedGlobalPhrase);
      assert.equal(app.paletteStore.globalPrompt, tappedGlobalPhrase);

      // 5d. IME composition guard (`isComposing`) on BOTH Material Prompt and Global Prompt
      app.setStudioTab('essentials', { openSidebar: true, toggleIfSame: false });
      server.log.suggestRequests.length = 0;

      // Standalone input with isComposing: true -> 0 requests
      matPromptInput.value = 'ki';
      matPromptInput.dispatchEvent({ type: 'input', isComposing: true });
      clock.advanceBy(600);
      await flushMicrotasks();
      assert.equal(server.log.suggestRequests.length, 0, 'input(isComposing=true) on Material Prompt sends 0 requests');

      // Full compositionstart -> interim input(isComposing=true) -> compositionend flow on Material Prompt
      matPromptInput.dispatchEvent({ type: 'compositionstart' });
      assert.equal(app.promptSuggestions.getState().status, PROMPT_SUGGESTION_STATUS.COMPOSING);
      assert.equal(matSuggestBox.classList.contains('is-hidden'), true);
      matPromptInput.value = 'mokume';
      matPromptInput.dispatchEvent({ type: 'input', isComposing: true });
      clock.advanceBy(600);
      await flushMicrotasks();
      assert.equal(server.log.suggestRequests.length, 0, 'Mid-composition on Material Prompt sends 0 requests');

      matPromptInput.value = 'carved oak';
      matPromptInput.dispatchEvent({ type: 'compositionend' });
      clock.advanceBy(300);
      await flushMicrotasks();
      assert.equal(server.log.suggestRequests.length, 1, 'compositionend resumes debounced Material suggestion');
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);

      // Same IME composition guard on Global Prompt
      server.log.suggestRequests.length = 0;
      globalPromptInput.focus();
      await flushMicrotasks();
      const countBeforeGlobalIme = server.log.suggestRequests.length;
      globalPromptInput.dispatchEvent({ type: 'compositionstart' });
      globalPromptInput.value = 'suisai';
      globalPromptInput.dispatchEvent({ type: 'input', isComposing: true });
      clock.advanceBy(600);
      await flushMicrotasks();
      assert.equal(
        server.log.suggestRequests.length,
        countBeforeGlobalIme,
        'Mid-composition on Global Prompt sends 0 requests'
      );
      globalPromptInput.value = 'soft watercolor wash';
      globalPromptInput.dispatchEvent({ type: 'compositionend' });
      clock.advanceBy(300);
      await flushMicrotasks();
      assert.equal(server.log.suggestRequests.length, countBeforeGlobalIme + 1);
      assert.equal(globalChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);

      // 5e. Stale async suggestion response discarded across MATERIAL switch
      const staleBeforeMatSwitch = app.promptSuggestions.getState().stats.discardedStale;
      const deferredMatSwitch = createDeferred();
      nextDeferredSuggest = deferredMatSwitch;
      matPromptInput.value = 'aged cedar plank';
      matPromptInput.dispatchEvent({ type: 'input' });
      clock.advanceBy(300);
      await flushMicrotasks();
      const matSwitchSignal = server.log.suggestRequests[server.log.suggestRequests.length - 1].signal;

      // Switch active material mat_wood -> mat_metal while request is in-flight
      app.engine.selectMaterial('mat_metal');
      assert.equal(matSwitchSignal.aborted, true, 'Switching materials must abort in-flight suggestion request');
      const metalPromptBefore = app.paletteStore.getMaterial('mat_metal').prompt;

      // Late stale response for mat_wood arrives AFTER switching to mat_metal
      deferredMatSwitch.resolve(
        makeHttpResponse({
          suggestions: ['STALE WOOD 1', 'STALE WOOD 2', 'STALE WOOD 3'],
          language: 'en',
          backend: 'heuristic',
        })
      );
      await flushMicrotasks();

      assert.equal(
        app.promptSuggestions.getState().stats.discardedStale > staleBeforeMatSwitch,
        true,
        'Late response after material switch must be counted as discardedStale'
      );
      assert.equal(matSuggestBox.classList.contains('is-hidden'), true, 'Stale wood chips must not show on mat_metal');
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 0);
      assert.equal(app.paletteStore.getMaterial('mat_metal').prompt, metalPromptBefore);

      // 5f. Stale async suggestion responses discarded across PROJECT switch (both Material & Global)
      const staleBeforeProjMat = app.promptSuggestions.getState().stats.discardedStale;
      const deferredProjMat = createDeferred();
      nextDeferredSuggest = deferredProjMat;
      matPromptInput.value = 'project A hammered steel';
      matPromptInput.dispatchEvent({ type: 'input' });
      clock.advanceBy(300);
      await flushMicrotasks();
      const projMatSignal = server.log.suggestRequests[server.log.suggestRequests.length - 1].signal;

      // Switch Project A -> Project B mid-flight
      assert.equal((await app.projectSession.openProject(projB.id, { unsavedDecision: 'discard' })).ok, true);
      assert.equal(projMatSignal.aborted, true, 'Switching projects must abort in-flight material suggestion');
      deferredProjMat.resolve(
        makeHttpResponse({
          suggestions: ['STALE PROJ A MAT 1', 'STALE PROJ A MAT 2', 'STALE PROJ A MAT 3'],
          language: 'en',
          backend: 'heuristic',
        })
      );
      await flushMicrotasks();
      assert.equal(
        app.promptSuggestions.getState().stats.discardedStale > staleBeforeProjMat,
        true,
        'Late material suggestion response after project switch must be counted as discardedStale'
      );
      assert.equal(matSuggestBox.classList.contains('is-hidden'), true, 'Stale Project A material chips must be discarded');
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 0);

      // Now test Global Prompt stale response across Project B -> Project A switch
      const staleBeforeProjGlobal = app.promptSuggestions.getState().stats.discardedStale;
      const deferredProjGlobal = createDeferred();
      nextDeferredSuggest = deferredProjGlobal;
      globalPromptInput.value = 'project B isometric shrine';
      globalPromptInput.dispatchEvent({ type: 'input' });
      clock.advanceBy(300);
      await flushMicrotasks();
      const projGlobalSignal = server.log.suggestRequests[server.log.suggestRequests.length - 1].signal;

      assert.equal((await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' })).ok, true);
      assert.equal(projGlobalSignal.aborted, true, 'Switching projects must abort in-flight global suggestion');
      deferredProjGlobal.resolve(
        makeHttpResponse({
          suggestions: ['STALE PROJ B GLOBAL 1', 'STALE PROJ B GLOBAL 2', 'STALE PROJ B GLOBAL 3'],
          language: 'en',
          backend: 'heuristic',
        })
      );
      await flushMicrotasks();
      assert.equal(
        app.promptSuggestions.getState().stats.discardedStale > staleBeforeProjGlobal,
        true,
        'Late global suggestion response after project switch must be counted as discardedStale'
      );
      assert.equal(
        globalSuggestBox.classList.contains('is-hidden'),
        true,
        'Stale Project B global chips must be discarded after switching to Project A'
      );
      assert.equal(globalChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 0);

      // Fresh suggestion in Project A works cleanly after stale discards
      matPromptInput.focus();
      await flushMicrotasks();
      assert.equal(matSuggestBox.classList.contains('is-hidden'), false);
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);
    }
  );
});

// =============================================================================
// 6. Full Cross-Issue Session (#93 + #154 + #155 + #156 + #158) Across Switch & Round-Trip
// =============================================================================

test('6. Full Cross-Issue Regression: #93 + #154 + #155 + #156 + #158 stay mutually consistent across live project switches and .assetink.json export/import round-trips', async () => {
  const LEGACY_MAT_PNG = encodeSolidPngBase64(8, 8, [160, 95, 50, 255]);
  const pendingReaders = [];
  let deferReaders = false;
  let nextDeferredSuggest = null;

  class DeferredFileReader {
    readAsDataURL(file) {
      const rgba = file._mockRgba || colorForFileName(file.name);
      const dataUrl = `data:image/png;base64,${encodeSolidPngBase64(16, 16, rgba)}`;
      const complete = () => {
        this.result = dataUrl;
        if (typeof this.onload === 'function') this.onload();
      };
      if (deferReaders) pendingReaders.push({ file, complete });
      else complete();
    }
  }

  const server = createMockGpuServer({
    promptSuggestionsSupported: true,
    advertiseLegacyPerMaterialRef: true,
    onSuggest: (payload) => {
      if (nextDeferredSuggest) {
        const d = nextDeferredSuggest;
        nextDeferredSuggest = null;
        return d.promise;
      }
      return makeHttpResponse({
        suggestions:
          payload.field_kind === 'global'
            ? ['painted tavern prop', 'soft bounce light', 'crisp silhouette']
            : ['oiled walnut grain', 'iron band trim', 'matte lacquer'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withIntegratedStudioApp(
    {
      initialView: WORKSPACE_VIEWS.MENU,
      fileReaderFactory: DeferredFileReader,
      server,
    },
    async ({ app, doc, clock, libraryStore, downloads }) => {
      await app.connectionManager.connect();
      assert.equal(app.connectionManager.isConnected(), true);

      // Seed Project A from a legacy .assetink.json carrying inline materials[0].reference
      const legacyAData = buildBlankProjectBundle({ width: 512, height: 512 }).projectData;
      legacyAData.palette.materials[0].reference = {
        image_png_base64: LEGACY_MAT_PNG,
        mode: 'texture',
        weight: 0.8,
      };
      const importedA = await libraryStore.importProjectFileJson(JSON.stringify(legacyAData), {
        name: 'Cross-Feature A',
      });
      clock.advanceBy(30_000);
      const projB = await libraryStore.createProject({
        name: 'Cross-Feature B',
        projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
      });

      const grid = doc.getElementById('project-card-grid');
      const swatchesEl = doc.getElementById('material-swatches');
      const addSwatchBtn = doc.getElementById('btn-add-material-color');
      const colorChip = doc.getElementById('input-material-color');
      const dropzone = doc.getElementById('editor-ref-dropzone');
      const refFileInput = doc.getElementById('editor-input-ref-file');
      const refClearBtn = doc.getElementById('editor-btn-ref-clear');
      const matPromptInput = doc.getElementById('input-material-prompt');
      const matSuggestBox = doc.getElementById('material-prompt-suggestions');
      const matChipsEl = doc.getElementById('material-prompt-suggestions-chips');
      const globalPromptInput = doc.getElementById('input-global-prompt');
      const globalChipsEl = doc.getElementById('global-prompt-suggestions-chips');

      // Open Project A from Project Menu
      await app.projectMenu.refreshProjects();
      grid
        .querySelector(`.project-card[data-project-id="${importedA.id}"] .project-card-thumb-btn`)
        .click();
      await flushMicrotasks(20);
      assert.equal(app.projectSession.activeProjectId, importedA.id);

      // #154: Add unregistered swatch #0EA5E9 via trailing '+'
      colorChip.value = '#0EA5E9';
      colorChip.dispatchEvent({ type: 'input' });
      addSwatchBtn.click();
      const projectASwatches = app.paletteStore.getActiveMaterial().paletteColors.slice();
      assert.equal(projectASwatches[projectASwatches.length - 1], '#0EA5E9');
      assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addSwatchBtn);

      // #155: Attach global Style Reference via unified '+' slot
      app.setStudioTab('reference', { openSidebar: true, toggleIfSame: false });
      refFileInput.files = [{ name: 'project-a-style.png', type: 'image/png', _mockRgba: [65, 190, 230, 255] }];
      refFileInput.dispatchEvent({ type: 'change' });
      const projectAGlobalRefB64 = app.paletteStore.referenceImage?.image_png_base64;
      assert.ok(projectAGlobalRefB64);
      assert.equal(dropzone.classList.contains('has-image'), true);
      assert.equal(refClearBtn.classList.contains('is-hidden'), false);

      // #158: Tap a Global chip and a Material chip
      globalPromptInput.focus();
      await flushMicrotasks();
      assert.equal(globalChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);
      globalChipsEl.querySelectorAll('.prompt-suggestion-chip')[0].click();
      await flushMicrotasks();
      const projectAGlobalPrompt = app.paletteStore.globalPrompt;
      assert.equal(projectAGlobalPrompt, 'painted tavern prop');

      app.setStudioTab('essentials', { openSidebar: true, toggleIfSame: false });
      matPromptInput.focus();
      await flushMicrotasks();
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);
      matChipsEl.querySelectorAll('.prompt-suggestion-chip')[0].click();
      await flushMicrotasks();

      // #158 typing hold + #156 generation payload check on Project A:
      // While prompt suggestion hold is active, interval ticks hold new auto-preview dispatches.
      app.engine.setLayerAutoPreview(app.layerStore.activeLayerId, true);
      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, app.paletteStore.getMaterial('mat_wood'));
      server.log.generateRequests.length = 0;
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true, '#158 holds auto-preview right after chip tap');
      const heldTick = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(heldTick.dispatched.length, 0, 'Interval tick must hold while #158 typing hold is active');

      // Resuming drawing on canvas releases #158 hold and flushes a single /generate with #155 global ref & ZERO #156 mat refs
      doc.getElementById('display-canvas').dispatchEvent({ type: 'pointerdown', pointerId: 1 });
      await flushMicrotasks(20);
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Canvas draw resume releases #158 typing hold');
      if (server.log.generateRequests.length === 0) {
        const tickA = app.autoPreview.tick({ reason: 'interval' });
        await Promise.all(tickA.promises);
      }
      assert.equal(server.log.generateRequests.length, 1);
      assert.equal(server.log.generateRequests[0].payload.reference_image?.image_png_base64, projectAGlobalRefB64);
      for (const m of server.log.generateRequests[0].payload.materials) {
        assert.equal('reference' in m, false);
        assert.equal('reference_image' in m, false);
      }
      assert.deepEqual(app.paletteStore.getMaterialReference('mat_wood'), {
        image_png_base64: LEGACY_MAT_PNG,
        mode: 'texture',
        weight: 0.8,
      });

      // Save Project A cleanly before testing mid-flight async switch guards
      assert.equal((await app.projectSession.saveActiveProject()).ok, true);

      // Queue BOTH a deferred #155 Global Ref load AND a deferred #158 Prompt Suggestion on Project A
      deferReaders = true;
      dropzone.dispatchEvent({
        type: 'drop',
        dataTransfer: { files: [{ name: 'stale-a-bleed.png', type: 'image/png', _mockRgba: [255, 10, 10, 255] }] },
        bubbles: true,
      });
      assert.equal(pendingReaders.length, 1);

      const staleSuggest = createDeferred();
      nextDeferredSuggest = staleSuggest;
      matPromptInput.value = 'in-flight project A prompt';
      matPromptInput.dispatchEvent({ type: 'input' });
      clock.advanceBy(300);
      await flushMicrotasks();

      // Return to Project Menu (#93 active card is Project A) & click Project B
      app.engine.clearAllPreviews();
      await app.returnToProjectMenu();
      await app.projectMenu.refreshProjects();
      assertActiveProjectCard(grid, importedA.id);

      grid
        .querySelector(`.project-card[data-project-id="${projB.id}"] .project-card-thumb-btn`)
        .click();
      await flushMicrotasks(25);
      assert.equal(app.projectSession.activeProjectId, projB.id);

      // Resolve BOTH stale Project A async ops after Project B is active -> ZERO bleed!
      deferReaders = false;
      pendingReaders.shift().complete();
      staleSuggest.resolve(
        makeHttpResponse({
          suggestions: ['LEAK 1', 'LEAK 2', 'LEAK 3'],
          language: 'en',
          backend: 'heuristic',
        })
      );
      await flushMicrotasks();

      assert.equal(app.paletteStore.referenceImage, null, 'Project A ref must never leak into Project B');
      assert.equal(dropzone.classList.contains('is-empty'), true);
      assert.equal(matSuggestBox.classList.contains('is-hidden'), true);
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 0);
      assert.equal(app.paletteStore.getActiveMaterial().paletteColors.includes('#0EA5E9'), false);
      assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addSwatchBtn);

      // Return to Menu -> #93 active card moved cleanly to Project B -> export Project A via card Export button
      await app.returnToProjectMenu();
      await app.projectMenu.refreshProjects();
      assertActiveProjectCard(grid, projB.id);

      grid
        .querySelector(`.project-card[data-project-id="${importedA.id}"] [data-action="export"]`)
        .click();
      await flushMicrotasks(20);
      assert.equal(downloads.length, 1, 'Project Menu Export button downloaded Project A .assetink.json');

      // Re-import exported Project A & open it -> verify ALL 5 features survive the round-trip!
      const reImportedA = await libraryStore.importProjectFileJson(downloads[0].jsonText, {
        name: 'Cross-Feature A RoundTrip',
      });
      await app.projectMenu.refreshProjects();
      grid
        .querySelector(`.project-card[data-project-id="${reImportedA.id}"] .project-card-thumb-btn`)
        .click();
      await flushMicrotasks(25);
      assert.equal(app.projectSession.activeProjectId, reImportedA.id);

      // #154 swatches + trailing '+' preserved
      assert.deepEqual(app.paletteStore.getActiveMaterial().paletteColors, projectASwatches);
      assert.equal(swatchesEl.children[swatchesEl.children.length - 1], addSwatchBtn);
      // #155 global Style Reference preserved & rendered with thumbnail + '×'
      assert.equal(app.paletteStore.referenceImage?.image_png_base64, projectAGlobalRefB64);
      assert.equal(dropzone.classList.contains('has-image'), true);
      assert.equal(refClearBtn.classList.contains('is-hidden'), false);
      // #156 legacy mat_wood ref preserved in storage, zero UI, zero /generate transmission
      assert.equal(doc.getElementById('material-ref-block'), null);
      assert.deepEqual(app.paletteStore.getMaterialReference('mat_wood'), {
        image_png_base64: LEGACY_MAT_PNG,
        mode: 'texture',
        weight: 0.8,
      });
      assert.equal(app.paletteStore.globalPrompt, projectAGlobalPrompt);

      paintMaterialRect(app.layerStore, app.layerStore.activeLayerId, app.paletteStore.getMaterial('mat_wood'), 40, 40, 12, 12);
      server.log.generateRequests.length = 0;
      const tickRoundTrip = app.autoPreview.tick({ reason: 'interval' });
      await Promise.all(tickRoundTrip.promises);
      assert.equal(server.log.generateRequests.length, 1);
      assert.equal(server.log.generateRequests[0].payload.reference_image?.image_png_base64, projectAGlobalRefB64);
      for (const m of server.log.generateRequests[0].payload.materials) {
        assert.equal('reference' in m, false);
        assert.equal('reference_image' in m, false);
      }

      // #158 live suggestions work on round-tripped copy
      matPromptInput.focus();
      await flushMicrotasks();
      assert.equal(matSuggestBox.classList.contains('is-hidden'), false);
      assert.equal(matChipsEl.querySelectorAll('.prompt-suggestion-chip').length, 3);

      // #93 menu active card reflects the round-tripped copy cleanly (blue border + aria-current, no "Active" badge)
      app.engine.clearAllPreviews();
      await app.returnToProjectMenu();
      await app.projectMenu.refreshProjects();
      assertActiveProjectCard(grid, reImportedA.id);
    }
  );
});

// =============================================================================
// 7. Zero Japanese Runtime Strings (Rendered DOM + Runtime JS Literals / HTML / CSS)
// =============================================================================

function extractJsStringLiterals(code) {
  const literals = [];
  const n = code.length;
  let i = 0;
  let line = 1;
  let prevKind = 'expr';
  const templateDepthStack = [];
  const regexPrefixKw = new Set([
    'return', 'case', 'throw', 'delete', 'void', 'typeof',
    'yield', 'await', 'in', 'instanceof', 'of', 'new', 'do', 'else',
  ]);

  function scanQuoted(quote) {
    const startLine = line;
    i += 1;
    let val = '';
    while (i < n && code[i] !== quote) {
      if (code[i] === '\\') {
        const nxt = code[i + 1] || '';
        val += code[i] + nxt;
        if (nxt === '\n') line += 1;
        i += 2;
        continue;
      }
      if (code[i] === '\n') line += 1;
      val += code[i];
      i += 1;
    }
    if (i < n) i += 1;
    literals.push({ line: startLine, text: val });
    prevKind = 'value';
  }

  function scanTemplate() {
    const startLine = line;
    i += 1;
    let val = '';
    while (i < n) {
      const ch = code[i];
      if (ch === '\\') {
        const nxt = code[i + 1] || '';
        val += ch + nxt;
        if (nxt === '\n') line += 1;
        i += 2;
        continue;
      }
      if (ch === '`') {
        if (val) literals.push({ line: startLine, text: val });
        i += 1;
        prevKind = 'value';
        return;
      }
      if (ch === '$' && code[i + 1] === '{') {
        if (val) literals.push({ line: startLine, text: val });
        i += 2;
        templateDepthStack.push(0);
        prevKind = 'expr';
        return;
      }
      if (ch === '\n') line += 1;
      val += ch;
      i += 1;
    }
    if (val) literals.push({ line: startLine, text: val });
  }

  function scanRegex() {
    i += 1;
    let inClass = false;
    while (i < n) {
      const ch = code[i];
      if (ch === '\\') {
        if (code[i + 1] === '\n') line += 1;
        i += 2;
        continue;
      }
      if (ch === '[') inClass = true;
      else if (ch === ']') inClass = false;
      else if (ch === '/' && !inClass) {
        i += 1;
        while (i < n && /[a-z]/i.test(code[i])) i += 1;
        prevKind = 'value';
        return;
      } else if (ch === '\n') {
        line += 1;
        i += 1;
        prevKind = 'expr';
        return;
      }
      i += 1;
    }
    prevKind = 'value';
  }

  while (i < n) {
    const ch = code[i];
    const nxt = code[i + 1];
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      if (ch === '\n') line += 1;
      i += 1;
      continue;
    }
    if (ch === '/' && nxt === '/') {
      i += 2;
      while (i < n && code[i] !== '\n') i += 1;
      continue;
    }
    if (ch === '/' && nxt === '*') {
      i += 2;
      while (i < n && !(code[i] === '*' && code[i + 1] === '/')) {
        if (code[i] === '\n') line += 1;
        i += 1;
      }
      if (i + 1 < n) i += 2;
      continue;
    }
    if (ch === '"' || ch === "'") {
      scanQuoted(ch);
      continue;
    }
    if (ch === '`') {
      scanTemplate();
      continue;
    }
    if (ch === '{') {
      if (templateDepthStack.length > 0) templateDepthStack[templateDepthStack.length - 1] += 1;
      i += 1;
      prevKind = 'expr';
      continue;
    }
    if (ch === '}') {
      if (templateDepthStack.length > 0) {
        const top = templateDepthStack[templateDepthStack.length - 1];
        if (top === 0) {
          templateDepthStack.pop();
          scanTemplate();
          continue;
        }
        templateDepthStack[templateDepthStack.length - 1] = top - 1;
      }
      i += 1;
      prevKind = 'expr';
      continue;
    }
    if (ch === '/') {
      if (prevKind === 'expr') scanRegex();
      else {
        i += 1;
        prevKind = 'expr';
      }
      continue;
    }
    if (/[A-Za-z_$]/.test(ch)) {
      const start = i;
      i += 1;
      while (i < n && /[A-Za-z0-9_$]/.test(code[i])) i += 1;
      prevKind = regexPrefixKw.has(code.slice(start, i)) ? 'expr' : 'value';
      continue;
    }
    if (/[0-9]/.test(ch)) {
      i += 1;
      while (i < n && /[0-9a-zA-Z._]/.test(code[i])) i += 1;
      prevKind = 'value';
      continue;
    }
    if (ch === ')' || ch === ']') {
      i += 1;
      prevKind = 'value';
      continue;
    }
    i += 1;
    prevKind = 'expr';
  }
  return literals;
}

test('7. Zero Japanese runtime strings across rendered #93/#154/#155/#156/#158 DOM and core web/ runtime files', async () => {
  // 7a. Static check across runtime JS literals, HTML, and CSS for all covered feature modules
  const jsFiles = [
    path.join(WEB_DIR, 'src', 'ui', 'projectMenuView.js'),
    path.join(WEB_DIR, 'src', 'canvas', 'palettePanel.js'),
    path.join(WEB_DIR, 'src', 'canvas', 'paletteStore.js'),
    path.join(WEB_DIR, 'src', 'editor', 'connectionPanel.js'),
    path.join(WEB_DIR, 'src', 'editor', 'connectionManager.js'),
    path.join(WEB_DIR, 'src', 'editor', 'promptSuggestionController.js'),
    path.join(WEB_DIR, 'src', 'editor', 'projectSessionCoordinator.js'),
    path.join(WEB_DIR, 'src', 'storage', 'projectFormat.js'),
  ];

  const violations = [];
  for (const file of jsFiles) {
    const rel = path.relative(REPO_ROOT, file);
    for (const lit of extractJsStringLiterals(readText(file))) {
      if (JAPANESE_RE.test(lit.text)) {
        violations.push(`${rel}:${lit.line}: ${lit.text.slice(0, 80)}`);
      }
    }
  }
  const htmlNoComments = readText(INDEX_HTML_PATH).replace(/<!--[\s\S]*?-->/g, '');
  if (JAPANESE_RE.test(htmlNoComments)) {
    violations.push('web/index.html contains Japanese characters');
  }
  const cssNoComments = readText(STYLES_CSS_PATH).replace(/\/\*[\s\S]*?\*\//g, '');
  if (JAPANESE_RE.test(cssNoComments)) {
    violations.push('web/styles.css contains Japanese characters');
  }
  assert.deepEqual(violations, [], `Found Japanese runtime strings:\n${violations.join('\n')}`);

  // 7b. Live rendered DOM check across Project Menu, Palette, Global Prompt, Style Ref, and Suggestion Chips
  await withIntegratedStudioApp({ initialView: WORKSPACE_VIEWS.MENU }, async ({ app, doc }) => {
    await app.connectionManager.connect();
    await app.projectSession.createAndOpenProject({
      name: 'English UI Audit Prop',
      projectData: buildBlankProjectBundle({ width: 512, height: 512 }).projectData,
    });

    // Trigger both suggestion surfaces + attached Style Reference
    const refInput = doc.getElementById('editor-input-ref-file');
    refInput.files = [{ name: 'audit-ref.png', type: 'image/png', _mockRgba: [80, 140, 200, 255] }];
    refInput.dispatchEvent({ type: 'change' });

    doc.getElementById('input-material-prompt').focus();
    await flushMicrotasks();
    app.setStudioTab('reference', { openSidebar: true, toggleIfSame: false });
    doc.getElementById('input-global-prompt').focus();
    await flushMicrotasks();
    await app.returnToProjectMenu();
    await app.projectMenu.refreshProjects();

    const inspectedRoots = [
      doc.getElementById('project-menu-view'),
      doc.getElementById('object-palette-panel'),
      doc.getElementById('global-prompt-panel'),
      doc.getElementById('editor-ref-panel'),
    ];

    for (const rootEl of inspectedRoots) {
      assert.ok(rootEl, 'Inspected DOM root must be mounted');
      const domViolations = [];
      const walk = (el) => {
        if (el._textContent && JAPANESE_RE.test(el._textContent)) {
          domViolations.push(`text(${el.id || el.className}): ${el._textContent}`);
        }
        for (const attr of ['aria-label', 'placeholder', 'title', 'data-tooltip-title', 'data-tooltip-desc']) {
          const val = el.getAttribute(attr);
          if (val && JAPANESE_RE.test(val)) {
            domViolations.push(`${attr}(${el.id || el.className}): ${val}`);
          }
        }
        for (const c of el.children) walk(c);
      };
      walk(rootEl);
      assert.deepEqual(domViolations, [], `Japanese DOM strings in #${rootEl.id}: ${domViolations.join(', ')}`);
    }
  });
});
