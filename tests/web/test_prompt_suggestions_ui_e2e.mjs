/**
 * Comprehensive E2E verification suite for Issue #158 Prompt Suggestions UI wiring:
 *   - Material Prompt 3-chip display directly below Material Prompt (`palettePanel.js`)
 *   - Global Prompt 3-chip display directly below Global Prompt (`connectionPanel.js`)
 *   - Strict exclusion of Negative Prompt
 *   - Auto-preview typing hold/release (`AutoPreviewScheduler.setInputSuggestionHold`)
 *   - Full `initEditorConnection` & `createAssetInkApp` integration (`web/src/editor/index.js`)
 *
 * Covers every Issue #158 UI acceptance criterion:
 * 1. DOM placement, idempotent scoped `<style>` injection, hidden-by-default & non-mutating
 *    preview display (showing chips never alters prompt text or triggers `/generate`), and
 *    strict exclusion of Negative Prompt.
 * 2. Material Prompt triggers: confirming object name (`Enter`, `change`, `blur`), focusing
 *    Material Prompt, manual edit refresh, tap-to-append (EN & JP delimiters, single-phrase
 *    append, duplicate prevention) + 3 next-step follow-up chips.
 * 3. Global Prompt triggers: opening Global Prompt tab when empty, focusing Global Prompt,
 *    manual edit refresh, tap-to-append + follow-up refresh.
 * 4. Japanese IME composition gating (`compositionstart` / `input(isComposing)` /
 *    `compositionend`) on both Material Prompt & Global Prompt (0 mid-composition requests).
 * 5. Stale-response discard on text change, active material switch, and `#93` project switch.
 * 6. Auto-preview typing hold & release: postpones new auto-preview dispatches while typing,
 *    coalesces pending edits to ONLY the latest per-layer state on draw resume / blur / idle /
 *    timeout / error, strictly respects user-paused & per-layer disabled auto-preview, and
 *    NEVER cancels an in-flight Manual Finish job.
 * 7. Offline, unsupported (`capabilities.features.prompt_suggestions !== true`), timeout,
 *    HTTP 500, and disconnect graceful degradation: manual typing & drawing continue smoothly,
 *    ZERO Studio GPU auto-starts, ZERO external LLM calls.
 * 8. Keyboard (`Enter`, `Space` without Space-pan hijack) and pen tap accessibility, plus
 *    100% English runtime UI strings verification.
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
import { PROMPT_SUGGESTION_STATUS } from '../../web/src/editor/index.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');

// =============================================================================
// Deterministic Fake Clock, PNG Codec & Mock Studio DOM Harness
// =============================================================================

function createFakeClock(startMs = 1000) {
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

async function flushMicrotasks(rounds = 8) {
  for (let i = 0; i < rounds; i += 1) {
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
  const raw = new Uint8Array((w * 4 + 1) * h);
  for (let y = 0; y < h; y += 1) {
    const off = y * (w * 4 + 1);
    raw[off] = 0;
    for (let x = 0; x < w; x += 1) {
      const p = off + 1 + x * 4;
      raw[p] = rgba[0];
      raw[p + 1] = rgba[1];
      raw[p + 2] = rgba[2];
      raw[p + 3] = rgba[3];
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
const SOLID_PNG_B64 = encodeSolidPngBase64(512, 512);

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
    this.hidden = this._attrs.has('hidden');
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.isContentEditable = this._attrs.get('contenteditable') === 'true';
    this._textContent = '';
    this._innerHTML = '';
    this.scrollTop = 0;
    this.width = Number(this._attrs.get('width') || 300);
    this.height = Number(this._attrs.get('height') || 150);
    this._rect = { left: 40, top: 40, width: 220, height: 110, right: 260, bottom: 150 };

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

  blur(relatedTarget = null) {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = relatedTarget || null;
    }
    this.dispatchEvent({ type: 'focusout', target: this, relatedTarget, bubbles: true });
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

function createMockServer({
  promptSuggestionsSupported = true,
  includePromptSuggestionsFeature = true,
  onSuggest = null,
  onGenerate = null,
  onCancel = null,
} = {}) {
  const log = {
    allUrls: [],
    suggestRequests: [],
    generateRequests: [],
    cancelRequests: [],
    studioStartRequests: [],
  };

  const health = {
    api_version: '0.1.0',
    status: 'ready',
    server_kind: 'gpu',
    gpu: { available: true, device_name: 'NVIDIA A100-SXM4-40GB' },
  };

  const features = {
    cancellation: true,
    stage_timings: true,
    mock_fault_injection: false,
  };
  if (includePromptSuggestionsFeature) {
    features.prompt_suggestions = promptSuggestionsSupported;
  }

  const capabilities = {
    api_version: '0.1.0',
    server_kind: 'gpu',
    resolution: { min_width: 64, min_height: 64, max_width: 2048, max_height: 2048 },
    modes: {
      preview: { supported: true, supports_negative_prompt: true },
      finish: { supported: true, supports_negative_prompt: true, supports_region_mask: true, supports_material_masks: true },
    },
    reference_image: { supported: true, modes: ['style'], default_weight: 0.6 },
    materials: { supported: true, max_materials: 16 },
    features,
  };

  const fetchImpl = async (url, init = {}) => {
    log.allUrls.push(String(url));
    const u = String(url);

    if (u.includes('/studio/start')) {
      log.studioStartRequests.push(u);
      return makeHttpResponse({ error: 'must_never_auto_start' }, 500);
    }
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
          suggestions: ['soft watercolor illustration', 'crisp cel-shaded anime', 'painterly oil brushwork'],
          language: payload.detected_language || 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['thick blown glass', 'cork stopper', 'handwritten parchment label'],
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
      return makeHttpResponse({
        api_version: '0.1.0',
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode || 'preview',
        status: 'completed',
        width: 512,
        height: 512,
        image_png_base64: SOLID_PNG_B64,
        applied_settings: { mode: payload.mode || 'preview' },
        timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 12, encode_ms: 2, total_ms: 17 },
        warnings: [],
      });
    }
    if (u.includes('/cancel')) {
      log.cancelRequests.push(u);
      if (typeof onCancel === 'function') {
        return onCancel(u, init);
      }
      return makeHttpResponse({
        cancelled: true,
        already_finished: false,
        previous_state: 'running',
      });
    }
    return makeHttpResponse({ error: 'not_found' }, 404);
  };

  return { fetchImpl, log, health, capabilities };
}

async function withMockApp(
  {
    server = null,
    clock = null,
    autoStartAutoPreview = false,
    autoPreviewIntervalMs = 5000,
    promptSuggestionOptions = {},
    libraryStore = null,
    width = 1069,
    height = 744,
  } = {},
  fn
) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);
  const fakeClock = clock || createFakeClock(1000);
  const srv = server || createMockServer();

  const winListeners = new Map();
  const storageMap = new Map();
  const win = {
    innerWidth: width,
    innerHeight: height,
    devicePixelRatio: 2,
    location: { hostname: 'localhost', search: '' },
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
    dispatchKeyDown(ev) {
      const event = {
        type: 'keydown',
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
        ...ev,
      };
      const set = winListeners.get('keydown');
      if (set) {
        for (const fnListener of [...set]) fnListener(event);
      }
      return event;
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
  };

  globalThis.window = win;
  globalThis.document = doc;
  globalThis.ResizeObserver = MockResizeObserver;
  globalThis.localStorage = win.localStorage;
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.Image = class MockImage {
    set src(val) {
      this._src = val;
      this.naturalWidth = 512;
      this.naturalHeight = 512;
      this.width = 512;
      this.height = 512;
      if (typeof this.onload === 'function') this.onload();
    }
    get src() {
      return this._src;
    }
  };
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

  const store =
    libraryStore ||
    new ProjectLibraryStore({ adapter: createMemoryProjectLibraryAdapter() });

  const decodePng = async () => ({
    width: 512,
    height: 512,
    naturalWidth: 512,
    naturalHeight: 512,
  });

  const app = createAssetInkApp(doc, {
    initialView: WORKSPACE_VIEWS.EDITOR,
    libraryStore: store,
    autoSaveEnabled: false,
    decodePng,
    editorOptions: {
      fetchImpl: srv.fetchImpl,
      decodePng,
      autoStartAutoPreview,
      autoPreviewIntervalMs,
      nowMs: fakeClock.nowMs,
      scheduleInterval: fakeClock.setIntervalFn,
      clearIntervalFn: fakeClock.clearIntervalFn,
      scheduleTimeout: fakeClock.setTimeoutFn,
      clearTimeoutFn: fakeClock.clearTimeoutFn,
      promptSuggestionOptions: {
        debounceMs: 250,
        requestTimeoutMs: 1000,
        holdIdleTimeoutMs: 2000,
        ...promptSuggestionOptions,
      },
    },
  });

  try {
    await fn({ app, doc, win, clock: fakeClock, server: srv, libraryStore: store });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function editObjectName(doc, name) {
  const list = doc.getElementById('material-list');
  list.querySelector('.is-active').querySelector('.material-name').dispatchEvent({ type: 'dblclick' });
  const input = list.querySelector('.is-active').querySelector('#input-material-name');
  assert.ok(input, 'Double-click opens the name editor in the active object row');
  input.value = name;
  input.dispatchEvent({ type: 'input', isComposing: false });
  return input;
}

function getVisibleChips(doc, containerId) {
  const container = doc.getElementById(containerId);
  if (!container || container.classList.contains('is-hidden') || container.hidden) {
    return [];
  }
  return container.querySelectorAll('.prompt-suggestion-chip');
}

// =============================================================================
// 1. DOM Placement, Idempotent Scoped Style, Hidden-by-Default & Negative Prompt Exclusion
// =============================================================================

test('Suggestion containers mount directly below Material Prompt and Global Prompt, inject idempotent scoped CSS, stay hidden offline, and strictly exclude Negative Prompt', async () => {
  const srv = createMockServer({ promptSuggestionsSupported: true });
  await withMockApp({ server: srv }, async ({ app, doc }) => {
    // Scoped <style> injected exactly once
    const styles = doc.querySelectorAll('#assetink-prompt-suggestions-styles');
    assert.equal(styles.length, 1, 'Scoped prompt suggestions <style> injected idempotently once');
    assert.match(styles[0].textContent, /\.prompt-suggestion-chip/);

    // Material Prompt container positioned immediately after Material Prompt field inside .material-editor
    const editorEl = doc.querySelector('.material-editor');
    const matPromptInput = doc.getElementById('input-material-prompt');
    const matPromptField = matPromptInput.parentNode;
    const matSuggestContainer = doc.getElementById('material-prompt-suggestions');
    assert.ok(matSuggestContainer, '#material-prompt-suggestions exists');
    const matPromptIdx = editorEl.children.indexOf(matPromptField);
    const matSuggestIdx = editorEl.children.indexOf(matSuggestContainer);
    assert.equal(matSuggestIdx, matPromptIdx + 1, 'Material suggestions sit directly below Material Prompt');
    assert.equal(matSuggestContainer.classList.contains('is-hidden'), true);
    assert.equal(matSuggestContainer.hidden, true);
    assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);

    // Global Prompt container positioned immediately after Global Prompt field and BEFORE Negative Prompt
    const globalPanel = doc.getElementById('global-prompt-panel');
    const globalPromptInput = doc.getElementById('input-global-prompt');
    const negPromptInput = doc.getElementById('input-negative-prompt');
    const globalSuggestContainer = doc.getElementById('global-prompt-suggestions');
    assert.ok(globalSuggestContainer, '#global-prompt-suggestions exists');
    assert.equal(globalPanel.textContent.includes('Global Style Prompts'), false);
    assert.equal(globalPanel.textContent.includes('Global Prompt'), false);
    assert.equal(globalPromptInput.getAttribute('aria-label'), 'Global Prompt');
    const globalFieldIdx = globalPanel.children.indexOf(globalPromptInput.parentNode);
    const globalSuggestIdx = globalPanel.children.indexOf(globalSuggestContainer);
    const negFieldIdx = globalPanel.children.indexOf(negPromptInput.parentNode);
    assert.equal(globalSuggestIdx, globalFieldIdx + 1, 'Global suggestions sit directly below Global Prompt');
    assert.ok(globalSuggestIdx < negFieldIdx, 'Global suggestions sit above Negative Prompt');
    assert.equal(globalSuggestContainer.classList.contains('is-hidden'), true);

    // Connect to supported server and verify Negative Prompt NEVER gets suggestion chips or fires requests
    const conn = await app.connectionManager.connect();
    assert.equal(conn.ok, true);

    const capChips = doc.getElementById('editor-cap-chips');
    assert.ok(capChips.textContent.includes('Prompt Suggestions: Yes'));

    negPromptInput.focus();
    negPromptInput.dispatchEvent({ type: 'compositionstart' });
    negPromptInput.value = 'ぼけ';
    negPromptInput.dispatchEvent({ type: 'input', isComposing: true });
    negPromptInput.value = 'blurry, watermark';
    negPromptInput.dispatchEvent({ type: 'compositionend' });
    negPromptInput.dispatchEvent({ type: 'input', isComposing: false });
    negPromptInput.blur();
    await flushMicrotasks();

    assert.equal(srv.log.suggestRequests.length, 0, 'Negative Prompt must NEVER trigger /suggest-prompts');
    assert.equal(
      negPromptInput.parentNode.querySelector('.prompt-suggestions'),
      null,
      'Negative Prompt must have ZERO suggestion containers'
    );
    assert.equal(getVisibleChips(doc, 'global-prompt-suggestions').length, 0);
    assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);
  });
});

// =============================================================================
// 2. Material Prompt: Name Confirm (Enter / change / blur), Focus, Tap-to-Append & Follow-up
// =============================================================================

test('Material Prompt shows 3 chips on object name confirm (Enter/change/blur), never alters text until tapped, appends cleanly once, and refreshes 3 follow-up chips', async () => {
  let callIndex = 0;
  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      callIndex += 1;
      if (payload.current_text.includes('thick blown glass')) {
        return makeHttpResponse({
          suggestions: ['tiny trapped air bubbles', 'beveled rim highlight', 'warm amber tint'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      if (payload.material_name === 'Glass Jar') {
        return makeHttpResponse({
          suggestions: ['frosted glass body', 'brass screw lid', 'etched botanical motif'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      if (payload.material_name === 'Wooden Crate') {
        return makeHttpResponse({
          suggestions: ['weathered pine planks', 'iron corner brackets', 'stamped cargo stencil'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['thick blown glass', 'cork stopper', 'parchment label'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withMockApp({ server: srv }, async ({ app, doc }) => {
    await app.connectionManager.connect();

    const promptInput = doc.getElementById('input-material-prompt');

    // Clear active material prompt so we test empty prompt + object name confirm
    const activeMat = app.paletteStore.getActiveMaterial();
    app.engine.updateMaterial(activeMat.id, { prompt: '' });
    assert.equal(promptInput.value, '');

    // Cancelling a draft must not generate suggestions, even if blur follows Escape.
    const originalName = activeMat.name;
    const cancelled = editObjectName(doc, 'Discarded draft');
    cancelled.dispatchEvent({ type: 'keydown', key: 'Escape' });
    cancelled.blur();
    await flushMicrotasks();
    assert.equal(app.paletteStore.getActiveMaterial().name, originalName);
    assert.equal(srv.log.suggestRequests.length, 0);

    // 1. Confirm object name via Enter key
    const nameInput = editObjectName(doc, 'Potion Bottle');
    // Typing alone does NOT fire /suggest-prompts before confirm
    assert.equal(srv.log.suggestRequests.length, 0);

    nameInput.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: false });
    await flushMicrotasks();

    assert.equal(srv.log.suggestRequests.length, 1);
    assert.equal(srv.log.suggestRequests[0].payload.field_kind, 'material');
    assert.equal(srv.log.suggestRequests[0].payload.material_name, 'Potion Bottle');
    assert.equal(srv.log.suggestRequests[0].payload.current_text, '');

    // 3 chips displayed, and showing chips NEVER alters text or triggers /generate!
    let chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(chips.length, 3);
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['thick blown glass', 'cork stopper', 'parchment label']
    );
    assert.equal(promptInput.value, '', 'Displaying chips must NEVER alter Material Prompt text');
    assert.equal(app.paletteStore.getActiveMaterial().prompt, '');
    assert.equal(srv.log.generateRequests.length, 0, 'Displaying chips must NEVER trigger /generate');

    // Subsequent blur after Enter with unchanged name must NOT double-fire
    nameInput.blur();
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, 1);

    // 2. Tap chip 0 -> appends ONLY tapped phrase cleanly once + requests 3 next-step follow-up chips!
    chips[0].click();
    assert.equal(promptInput.value, 'thick blown glass');
    assert.equal(app.paletteStore.getActiveMaterial().prompt, 'thick blown glass');

    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, 2);
    assert.equal(srv.log.suggestRequests[1].payload.current_text, 'thick blown glass');
    assert.deepEqual(srv.log.suggestRequests[1].payload.previous_suggestions, [
      'thick blown glass',
      'cork stopper',
      'parchment label',
    ]);

    chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(chips.length, 3);
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['tiny trapped air bubbles', 'beveled rim highlight', 'warm amber tint']
    );

    // Tap second chip -> appends with natural EN ", " delimiter
    chips[0].click();
    assert.equal(promptInput.value, 'thick blown glass, tiny trapped air bubbles');
    assert.equal(app.paletteStore.getActiveMaterial().prompt, 'thick blown glass, tiny trapped air bubbles');
    await flushMicrotasks();

    // Duplicate-phrase tap protection via controller selectSuggestion is strictly idempotent
    const beforeDupCount = srv.log.suggestRequests.length;
    const dupRes = app.promptSuggestions.selectSuggestion('thick blown glass', {
      fieldKind: 'material',
      materialId: activeMat.id,
      materialName: 'Potion Bottle',
      currentText: promptInput.value,
    });
    assert.equal(dupRes.applied, false);
    assert.equal(dupRes.nextText, 'thick blown glass, tiny trapped air bubbles');
    assert.equal(srv.log.suggestRequests.length, beforeDupCount);

    // 3. Confirming object name via `change` event works
    app.engine.updateMaterial(activeMat.id, { prompt: '' });
    const changed = editObjectName(doc, 'Glass Jar');
    changed.dispatchEvent({ type: 'change' });
    changed.blur();
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, beforeDupCount + 1);

    chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['frosted glass body', 'brass screw lid', 'etched botanical motif']
    );

    // 4. Confirming object name via `blur` event works
    editObjectName(doc, 'Wooden Crate').blur();
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, beforeDupCount + 2);

    chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['weathered pine planks', 'iron corner brackets', 'stamped cargo stencil']
    );
    assert.ok(callIndex >= 4);
  });
});

// =============================================================================
// 3. Global Prompt: Open Tab When Empty, Focus, Edit Refresh & Tap-to-Append
// =============================================================================

test('Global Prompt shows 3 chips on opening empty Global Prompt tab, refreshes on manual edit, and appends cleanly with follow-up chips', async () => {
  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      assert.equal(payload.field_kind, 'global');
      if (payload.current_text.includes('soft watercolor')) {
        return makeHttpResponse({
          suggestions: ['warm golden hour rim light', 'textured cotton paper grain', 'gentle pastel shadows'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      if (payload.current_text.includes('isometric pixel')) {
        return makeHttpResponse({
          suggestions: ['crisp 1px dark outlines', 'vibrant retro palette', 'dithered soft shading'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['soft watercolor illustration', 'crisp cel-shaded anime', 'painterly oil brushwork'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withMockApp({ server: srv }, async ({ app, doc, clock }) => {
    await app.connectionManager.connect();
    const globalInput = doc.getElementById('input-global-prompt');
    assert.equal(globalInput.value, '');

    // 1. Open Global Prompt tab when empty -> immediately fetches 3 global style chips
    doc.getElementById('dock-tab-reference').click();
    await flushMicrotasks();

    assert.equal(srv.log.suggestRequests.length, 1);
    assert.equal(srv.log.suggestRequests[0].payload.field_kind, 'global');
    assert.equal(srv.log.suggestRequests[0].payload.current_text, '');
    assert.equal(globalInput.value, '', 'Showing Global Prompt chips must never alter text');

    let chips = getVisibleChips(doc, 'global-prompt-suggestions');
    assert.equal(chips.length, 3);
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['soft watercolor illustration', 'crisp cel-shaded anime', 'painterly oil brushwork']
    );
    assert.equal(srv.log.generateRequests.length, 0);

    // 2. Tap chip 0 -> appends cleanly + requests 3 follow-up chips
    chips[0].click();
    assert.equal(globalInput.value, 'soft watercolor illustration');
    assert.equal(app.paletteStore.globalPrompt, 'soft watercolor illustration');
    await flushMicrotasks();

    assert.equal(srv.log.suggestRequests.length, 2);
    chips = getVisibleChips(doc, 'global-prompt-suggestions');
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['warm golden hour rim light', 'textured cotton paper grain', 'gentle pastel shadows']
    );

    // 3. Manual edit immediately hides stale chips, debounces rapid edits, and loads fresh 3 chips
    globalInput.focus();
    globalInput.value = 'isometric';
    globalInput.dispatchEvent({ type: 'input', isComposing: false });
    assert.equal(
      getVisibleChips(doc, 'global-prompt-suggestions').length,
      0,
      'Stale chips must hide immediately when user edits Global Prompt'
    );
    clock.advanceBy(100);
    globalInput.value = 'isometric pixel art';
    globalInput.dispatchEvent({ type: 'input', isComposing: false });
    clock.advanceBy(249);
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, 2, 'Debounced edits must not fire early');

    clock.advanceBy(1);
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, 3);
    assert.equal(srv.log.suggestRequests[2].payload.current_text, 'isometric pixel art');

    chips = getVisibleChips(doc, 'global-prompt-suggestions');
    assert.deepEqual(
      chips.map((c) => c.textContent),
      ['crisp 1px dark outlines', 'vibrant retro palette', 'dithered soft shading']
    );
  });
});

// =============================================================================
// 4. Japanese IME Composition Gating (Material Prompt & Global Prompt) + JP Delimiter Append
// =============================================================================

test('Japanese IME composition gates network queries mid-composition and appends JP suggestions with ideographic comma', async () => {
  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      if (payload.field_kind === 'global') {
        return makeHttpResponse({
          suggestions: ['やわらかい水彩塗り', '繊細な主線', '淡い逆光の光'],
          language: 'ja',
          backend: 'heuristic',
        });
      }
      if (payload.current_text.includes('底に小さな気泡')) {
        return makeHttpResponse({
          suggestions: ['瓶口の丸い縁', 'コルクの栓', '光が屈折する厚い底'],
          language: 'ja',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['底に小さな気泡', '手書きのラベル', '淡い緑の色ガラス'],
        language: 'ja',
        backend: 'heuristic',
      });
    },
  });

  await withMockApp({ server: srv }, async ({ app, doc, clock }) => {
    await app.connectionManager.connect();
    const matPrompt = doc.getElementById('input-material-prompt');
    const globalPrompt = doc.getElementById('input-global-prompt');

    // A. Material Prompt Japanese IME composition
    app.engine.updateMaterial(app.paletteStore.getActiveMaterial().id, { name: '薬瓶', prompt: '' });
    matPrompt.focus();
    // Initial focus request settles
    await flushMicrotasks();
    const beforeCompCount = srv.log.suggestRequests.length;

    matPrompt.dispatchEvent({ type: 'compositionstart' });
    assert.equal(
      getVisibleChips(doc, 'material-prompt-suggestions').length,
      0,
      'Chips hide while IME composition is active'
    );
    matPrompt.value = 'あつでのが';
    matPrompt.dispatchEvent({ type: 'input', isComposing: true });
    clock.advanceBy(1000);
    await flushMicrotasks();
    assert.equal(
      srv.log.suggestRequests.length,
      beforeCompCount,
      'ZERO /suggest-prompts queries while composing Japanese IME in Material Prompt'
    );
    assert.equal(app.paletteStore.getActiveMaterial().prompt, '');

    // Commit kanji via compositionend -> debounced query fires with JP text
    matPrompt.value = '厚手のガラス';
    matPrompt.dispatchEvent({ type: 'compositionend' });
    assert.equal(app.paletteStore.getActiveMaterial().prompt, '厚手のガラス');
    clock.advanceBy(250);
    await flushMicrotasks();

    assert.equal(srv.log.suggestRequests.length, beforeCompCount + 1);
    const req = srv.log.suggestRequests[srv.log.suggestRequests.length - 1].payload;
    assert.equal(req.current_text, '厚手のガラス');
    assert.equal(req.detected_language, 'ja');

    const jpChips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(jpChips.length, 3);
    assert.equal(jpChips[0].textContent, '底に小さな気泡');

    // Tap JP chip -> appends cleanly using Japanese ideographic comma (U+3001)
    jpChips[0].click();
    assert.equal(matPrompt.value, '厚手のガラス、底に小さな気泡');
    assert.equal(app.paletteStore.getActiveMaterial().prompt, '厚手のガラス、底に小さな気泡');
    await flushMicrotasks();

    const followUpChips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(followUpChips.length, 3);
    assert.deepEqual(
      followUpChips.map((c) => c.textContent),
      ['瓶口の丸い縁', 'コルクの栓', '光が屈折する厚い底']
    );

    // B. Global Prompt Japanese IME composition
    const countBeforeGlobalIme = srv.log.suggestRequests.length;
    globalPrompt.focus();
    await flushMicrotasks();
    const afterGlobalFocus = srv.log.suggestRequests.length;
    assert.equal(afterGlobalFocus, countBeforeGlobalIme + 1);

    globalPrompt.dispatchEvent({ type: 'compositionstart' });
    globalPrompt.value = 'あにめふう';
    globalPrompt.dispatchEvent({ type: 'input', isComposing: true });
    clock.advanceBy(1000);
    await flushMicrotasks();
    assert.equal(
      srv.log.suggestRequests.length,
      afterGlobalFocus,
      'ZERO /suggest-prompts queries while composing Japanese IME in Global Prompt'
    );
    assert.equal(app.paletteStore.globalPrompt, '');

    globalPrompt.value = 'アニメ風のゲーム素材';
    globalPrompt.dispatchEvent({ type: 'compositionend' });
    clock.advanceBy(250);
    await flushMicrotasks();
    assert.equal(srv.log.suggestRequests.length, afterGlobalFocus + 1);
    const gChips = getVisibleChips(doc, 'global-prompt-suggestions');
    assert.equal(gChips.length, 3);
    gChips[0].click();
    assert.equal(globalPrompt.value, 'アニメ風のゲーム素材、やわらかい水彩塗り');
  });
});

// =============================================================================
// 5. Stale-Response Discard on Text Edit, Active Material Switch, and #93 Project Switch
// =============================================================================

test('Stale responses arriving late after text change, active material switch, or #93 project switch are strictly discarded', async () => {
  const deferreds = [];
  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      const d = createDeferred();
      deferreds.push({ payload, deferred: d });
      return d.promise;
    },
  });

  await withMockApp({ server: srv, promptSuggestionOptions: { debounceMs: 0 } }, async ({ app, doc, libraryStore }) => {
    await app.connectionManager.connect();
    const matPrompt = doc.getElementById('input-material-prompt');

    // Create two saved projects in #93 Project Library
    const projA = await libraryStore.createProject({
      name: 'Project A',
      projectData: serializeProject(app),
    });
    const projB = await libraryStore.createProject({
      name: 'Project B',
      projectData: serializeProject(app),
    });
    const openA = await app.projectSession.openProject(projA.id, { unsavedDecision: 'discard' });
    assert.equal(openA.ok, true);

    // 5a. Text edit race: Req 1 for "old" resolves AFTER Req 2 for "new" -> Req 1 discarded!
    matPrompt.focus();
    matPrompt.value = 'old wood';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    assert.equal(deferreds.length, 2); // focus + input

    matPrompt.value = 'new iron';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    assert.equal(deferreds.length, 3);

    deferreds[2].deferred.resolve(
      makeHttpResponse({
        suggestions: ['forged iron rivets', 'matte hammered patina', 'beveled steel edge'],
        language: 'en',
        backend: 'heuristic',
      })
    );
    await flushMicrotasks();
    assert.deepEqual(
      getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent),
      ['forged iron rivets', 'matte hammered patina', 'beveled steel edge']
    );

    // Late Req 1 resolves -> MUST NOT overwrite new chips!
    deferreds[1].deferred.resolve(
      makeHttpResponse({
        suggestions: ['stale wood 1', 'stale wood 2', 'stale wood 3'],
        language: 'en',
        backend: 'heuristic',
      })
    );
    await flushMicrotasks();
    assert.deepEqual(
      getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent),
      ['forged iron rivets', 'matte hammered patina', 'beveled steel edge']
    );
    assert.ok(app.promptSuggestions.getState().stats.discardedStale >= 1);

    // 5b. Active material switch: Req 4 started on mat_wood, user switches to mat_metal -> discarded!
    matPrompt.value = 'polished oak';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    const woodReqIdx = deferreds.length - 1;
    assert.equal(deferreds[woodReqIdx].payload.current_text, 'polished oak');

    app.engine.selectMaterial('mat_metal');
    assert.equal(
      getVisibleChips(doc, 'material-prompt-suggestions').length,
      0,
      'Switching material must clear previous material chips immediately'
    );

    deferreds[woodReqIdx].deferred.resolve(
      makeHttpResponse({
        suggestions: ['oak grain', 'carved bevel', 'warm oil finish'],
        language: 'en',
        backend: 'heuristic',
      })
    );
    await flushMicrotasks();
    assert.equal(
      getVisibleChips(doc, 'material-prompt-suggestions').length,
      0,
      'Late response for previous material must never render on switched material'
    );

    // 5c. #93 Project switch: Req 5 started in Project A, user switches to Project B -> discarded!
    matPrompt.value = 'brushed bronze';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    const projAReqIdx = deferreds.length - 1;

    const openB = await app.projectSession.openProject(projB.id, { unsavedDecision: 'discard' });
    assert.equal(openB.ok, true);
    assert.equal(app.projectSession.activeProjectId, projB.id);
    assert.equal(
      getVisibleChips(doc, 'material-prompt-suggestions').length,
      0,
      'Project switch must clear previous project chips immediately'
    );

    deferreds[projAReqIdx].deferred.resolve(
      makeHttpResponse({
        suggestions: ['projA chip 1', 'projA chip 2', 'projA chip 3'],
        language: 'en',
        backend: 'heuristic',
      })
    );
    await flushMicrotasks();
    assert.equal(
      getVisibleChips(doc, 'material-prompt-suggestions').length,
      0,
      'Late response from Project A must be discarded after switching to Project B'
    );

    // Fresh suggestions in Project B work cleanly after the switch!
    matPrompt.value = 'silver filigree';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    const projBReqIdx = deferreds.length - 1;
    deferreds[projBReqIdx].deferred.resolve(
      makeHttpResponse({
        suggestions: ['delicate silver scroll', 'polished cabochon bezel', 'soft metallic sheen'],
        language: 'en',
        backend: 'heuristic',
      })
    );
    await flushMicrotasks();
    assert.deepEqual(
      getVisibleChips(doc, 'material-prompt-suggestions').map((c) => c.textContent),
      ['delicate silver scroll', 'polished cabochon bezel', 'soft metallic sheen']
    );
  });
});

// =============================================================================
// 6. Auto-Preview Hold & Release During Typing (Coalesce Latest, Respect Paused, Never Cancel Finish)
// =============================================================================

test('AutoPreviewScheduler holds new auto-preview dispatches while typing, coalesces to latest per-layer state on release, respects user-paused/disabled auto-preview, and NEVER cancels manual finish', async () => {
  const finishDeferred = createDeferred();
  let nextFinishGate = null;
  let nextPreviewGate = null;

  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onGenerate: (payload) => {
      if (payload.mode === 'finish' && nextFinishGate) {
        return nextFinishGate.promise;
      }
      if (payload.mode === 'preview' && nextPreviewGate) {
        const gate = nextPreviewGate;
        nextPreviewGate = null;
        return gate.promise;
      }
      return makeHttpResponse({
        api_version: '0.1.0',
        request_id: payload.request_id,
        layer_id: payload.layer_id,
        edit_revision: payload.edit_revision,
        mode: payload.mode || 'preview',
        status: 'completed',
        width: 512,
        height: 512,
        image_png_base64: SOLID_PNG_B64,
        applied_settings: { mode: payload.mode || 'preview' },
        timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 10, encode_ms: 2, total_ms: 15 },
        warnings: [],
      });
    },
  });

  await withMockApp(
    {
      server: srv,
      autoStartAutoPreview: true,
      autoPreviewIntervalMs: 5000,
      promptSuggestionOptions: { debounceMs: 250, holdIdleTimeoutMs: 1500 },
    },
    async ({ app, doc, clock }) => {
      await app.connectionManager.connect();

      const layer1 = app.layerStore.getActiveLayer();
      app.layerStore.setLayerAutoPreview(layer1.id, true);
      const layer2 = app.engine.addLayer({ name: 'Disabled Preview Layer' }).layer;
      app.layerStore.setLayerAutoPreview(layer2.id, false);
      app.engine.setActiveLayer(layer1.id);

      // Paint active material mask on layer1 + bump revisions so layer1 is dirty (layer2 has autoPreview off)
      const activeMat = app.paletteStore.getActiveMaterial();
      layer1.semanticMask.set(10, 10, activeMat.maskIndex);
      app.layerStore.incrementEditRevision(layer1.id);
      app.layerStore.incrementEditRevision(layer2.id);

      // Baseline initial preview tick applies cleanly
      const baseTick = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(baseTick.dispatched.length, 1);
      assert.equal(baseTick.dispatched[0].layerId, layer1.id);
      await Promise.all(baseTick.promises);
      assert.equal(srv.log.generateRequests.length, 1);

      const matPrompt = doc.getElementById('input-material-prompt');

      // 6a. Start typing in Material Prompt -> engages hold, postpones 5s ticks!
      matPrompt.focus();
      matPrompt.value = 'carved oak';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);

      // Multiple rapid edits & 5s interval ticks while typing -> ZERO intermediate /generate requests!
      const heldTick1 = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(heldTick1.dispatched.length, 0);
      assert.equal(heldTick1.skipped[0].reason, 'input_suggestion_hold');

      matPrompt.value = 'carved oak, warm varnish';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      app.layerStore.incrementEditRevision(layer1.id); // edit rev 2
      app.layerStore.incrementEditRevision(layer1.id); // edit rev 3

      const heldTick2 = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(heldTick2.dispatched.length, 0);
      assert.equal(srv.log.generateRequests.length, 1, 'ZERO auto-preview dispatches while typing hold is active');

      // 6b. In-flight Manual Finish MUST NEVER be cancelled by typing hold or release!
      nextFinishGate = finishDeferred;
      const finishPromise = app.manualFinish.generateFinish({ layerId: layer1.id });
      await flushMicrotasks();
      assert.ok(app.manualFinish.activeRequest, 'Manual finish job is in-flight');
      const finishReqId = app.manualFinish.activeRequest.requestId;

      matPrompt.value = 'carved oak, warm varnish, brass rivets';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(srv.log.cancelRequests.length, 0, 'Typing hold must NEVER cancel in-flight manual finish');
      assert.ok(app.manualFinish.activeRequest && app.manualFinish.activeRequest.requestId === finishReqId);

      // Resolve manual finish cleanly
      finishDeferred.resolve(
        makeHttpResponse({
          api_version: '0.1.0',
          request_id: finishReqId,
          layer_id: layer1.id,
          edit_revision: layer1.editRevision,
          mode: 'finish',
          status: 'completed',
          width: 512,
          height: 512,
          image_png_base64: SOLID_PNG_B64,
          applied_settings: { mode: 'finish' },
          timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 30, encode_ms: 2, total_ms: 35 },
          warnings: [],
        })
      );
      nextFinishGate = null;
      const finishRes = await finishPromise;
      assert.equal(finishRes.status, 'ready', 'Manual finish completes uninterrupted during typing hold');
      assert.equal(app.manualFinish.canConfirm(), true, 'Manual finish candidate is valid and confirmable');
      assert.equal(srv.log.cancelRequests.length, 0);

      // 6c. Resume drawing on canvas -> releases hold and coalesces to ONLY the latest per-layer state!
      const genCountBeforeRelease = srv.log.generateRequests.length;
      doc.getElementById('display-canvas').dispatchEvent({ type: 'pointerdown', pointerId: 1, button: 0 });
      await flushMicrotasks();

      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Draw resume releases typing hold');
      assert.equal(
        srv.log.generateRequests.length,
        genCountBeforeRelease + 1,
        'Exactly ONE coalesced preview dispatched for layer1 on release (layer2 stays skipped)'
      );
      const coalescedReq = srv.log.generateRequests[srv.log.generateRequests.length - 1].payload;
      assert.equal(coalescedReq.layer_id, layer1.id);
      assert.equal(coalescedReq.edit_revision, layer1.editRevision);
      const sentWood = coalescedReq.materials.find((m) => m.id === activeMat.id);
      assert.equal(sentWood.prompt, 'carved oak, warm varnish, brass rivets');

      // 6c-2. Slow in-flight preview completing DURING typing hold defers coalesced follow-up until blur release
      const slowPreviewGate = createDeferred();
      nextPreviewGate = slowPreviewGate;
      app.layerStore.incrementEditRevision(layer1.id);
      const slowTick = app.autoPreview.tick({ reason: 'interval' });
      assert.equal(slowTick.dispatched.length, 1);
      const slowReqId = slowTick.dispatched[0].requestId;
      const slowRev = slowTick.dispatched[0].editRevision;

      // Acquire typing hold and edit prompt twice while slow preview is in-flight
      matPrompt.focus();
      matPrompt.value = 'blur test prompt 1';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);
      matPrompt.value = 'blur test prompt 2';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });

      // Slow preview completes while STILL held -> coalesced follow-up MUST wait for release!
      const genCountWhileSlowHeld = srv.log.generateRequests.length;
      slowPreviewGate.resolve(
        makeHttpResponse({
          api_version: '0.1.0',
          request_id: slowReqId,
          layer_id: layer1.id,
          edit_revision: slowRev,
          mode: 'preview',
          status: 'completed',
          width: 512,
          height: 512,
          image_png_base64: SOLID_PNG_B64,
          applied_settings: { mode: 'preview' },
          timings: { queue_ms: 1, preprocess_ms: 2, gpu_ms: 10, encode_ms: 2, total_ms: 15 },
          warnings: [],
        })
      );
      await Promise.all(slowTick.promises);
      await flushMicrotasks();
      assert.equal(
        srv.log.generateRequests.length,
        genCountWhileSlowHeld,
        'Coalesced follow-up must remain deferred while typing hold is active'
      );

      // Field blur releases typing hold -> dispatches single coalesced preview for latest prompt
      matPrompt.blur();
      await flushMicrotasks();
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Field blur releases typing hold');
      assert.equal(
        srv.log.generateRequests.length,
        genCountWhileSlowHeld + 1,
        'Field blur dispatches single coalesced preview for latest prompt'
      );
      const blurReq = srv.log.generateRequests[srv.log.generateRequests.length - 1].payload;
      assert.equal(
        blurReq.materials.find((m) => m.id === activeMat.id).prompt,
        'blur test prompt 2'
      );

      // 6d. Idle timeout auto-releases hold and flushes coalesced latest edit
      matPrompt.focus();
      matPrompt.value = 'aged walnut, matte finish';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);
      const genBeforeIdle = srv.log.generateRequests.length;
      clock.advanceBy(1500);
      await flushMicrotasks();
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Idle timeout auto-releases typing hold');
      assert.equal(srv.log.generateRequests.length, genBeforeIdle + 1);

      // 6e. User manually pauses auto-preview DURING typing hold -> releases WITHOUT resuming or dispatching!
      matPrompt.focus();
      matPrompt.value = 'paused during hold';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);
      const genBeforePause = srv.log.generateRequests.length;

      app.connectionManager.setAutoPreviewPaused(true);
      await flushMicrotasks();
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false);
      assert.equal(app.connectionManager.isAutoPreviewPaused(), true, 'Must stay paused');
      assert.equal(srv.log.generateRequests.length, genBeforePause, 'ZERO dispatches when user paused during hold');

      // 6f. Typing and blurring while auto-preview is ALREADY manually paused NEVER auto-resumes!
      matPrompt.value = 'paused before hold';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false);
      matPrompt.blur();
      clock.advanceBy(5000);
      await flushMicrotasks();
      assert.equal(app.connectionManager.isAutoPreviewPaused(), true, 'Must NEVER auto-resume user-paused auto-preview');
      assert.equal(srv.log.generateRequests.length, genBeforePause, 'ZERO dispatches while user-paused');
    }
  );
});

// =============================================================================
// 7. Offline, Unsupported Server, Timeout, HTTP 500 & Disconnect Graceful Degradation
// =============================================================================

test('Offline, unsupported server (features.prompt_suggestions !== true), timeout, HTTP 500, and disconnect degrade gracefully without starting Studio GPU or calling external LLMs', async () => {
  // 7a. Unsupported server (features.prompt_suggestions omitted)
  const unsupportedSrv = createMockServer({ includePromptSuggestionsFeature: false });
  await withMockApp({ server: unsupportedSrv }, async ({ app, doc, clock }) => {
    const matPrompt = doc.getElementById('input-material-prompt');
    const globalPrompt = doc.getElementById('input-global-prompt');

    // Offline before connect: ZERO requests, ZERO Studio GPU start, manual typing works smoothly
    matPrompt.focus();
    matPrompt.value = 'offline manual wood';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    doc.getElementById('dock-tab-reference').click();
    globalPrompt.focus();
    globalPrompt.value = 'offline manual style';
    globalPrompt.dispatchEvent({ type: 'input', isComposing: false });
    clock.advanceBy(1000);
    await flushMicrotasks();

    assert.equal(app.paletteStore.getActiveMaterial().prompt, 'offline manual wood');
    assert.equal(app.paletteStore.globalPrompt, 'offline manual style');
    assert.equal(unsupportedSrv.log.suggestRequests.length, 0, 'ZERO /suggest-prompts calls while offline');
    assert.equal(unsupportedSrv.log.studioStartRequests.length, 0, 'NEVER auto-starts Studio GPU');
    assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);
    assert.equal(getVisibleChips(doc, 'global-prompt-suggestions').length, 0);

    // Connect to unsupported server -> capabilities.features.prompt_suggestions !== true -> chips stay hidden, 0 suggest requests!
    await app.connectionManager.connect();
    const capChips = doc.getElementById('editor-cap-chips');
    assert.ok(capChips.textContent.includes('Prompt Suggestions: No'));

    matPrompt.value = 'unsupported server prompt';
    matPrompt.dispatchEvent({ type: 'input', isComposing: false });
    globalPrompt.value = 'unsupported global prompt';
    globalPrompt.dispatchEvent({ type: 'input', isComposing: false });
    clock.advanceBy(1000);
    await flushMicrotasks();

    assert.equal(unsupportedSrv.log.suggestRequests.length, 0, 'ZERO /suggest-prompts calls when capability is unsupported');
    assert.equal(unsupportedSrv.log.studioStartRequests.length, 0);
    assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);
    assert.equal(getVisibleChips(doc, 'global-prompt-suggestions').length, 0);
    // Manual typing still commits cleanly
    assert.equal(app.paletteStore.getActiveMaterial().prompt, 'unsupported server prompt');
    assert.equal(app.paletteStore.globalPrompt, 'unsupported global prompt');
  });

  // 7b. Timeout, HTTP 500, and Disconnect release typing hold and hide chips cleanly
  let mode = 'timeout';
  const flakySrv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (_payload, init) => {
      if (mode === 'timeout') {
        return new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () => {
            const err = new Error('Aborted');
            err.name = 'AbortError';
            reject(err);
          });
        });
      }
      if (mode === 'error500') {
        return makeHttpResponse({ error: 'internal' }, 500);
      }
      return makeHttpResponse({
        suggestions: ['weathered copper', 'verdigris patina', 'riveted seam'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withMockApp(
    {
      server: flakySrv,
      promptSuggestionOptions: { debounceMs: 50, requestTimeoutMs: 300, holdIdleTimeoutMs: 3000 },
    },
    async ({ app, doc, clock }) => {
      await app.connectionManager.connect();
      const matPrompt = doc.getElementById('input-material-prompt');

      // Timeout case
      matPrompt.focus();
      matPrompt.value = 'copper';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);
      clock.advanceBy(50); // fire fetch
      await flushMicrotasks();
      clock.advanceBy(300); // trigger timeout
      await flushMicrotasks();

      assert.equal(app.promptSuggestions.getState().status, PROMPT_SUGGESTION_STATUS.ERROR);
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'Timeout auto-releases typing hold');
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);

      // HTTP 500 case
      mode = 'error500';
      matPrompt.value = 'copper pipe';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      assert.equal(app.autoPreview.isInputSuggestionHeld(), true);
      clock.advanceBy(50);
      await flushMicrotasks();

      assert.equal(app.promptSuggestions.getState().status, PROMPT_SUGGESTION_STATUS.ERROR);
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false, 'HTTP 500 auto-releases typing hold');
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0);

      // Recovery -> then Disconnect clears chips and releases hold
      mode = 'ok';
      matPrompt.value = 'copper lantern';
      matPrompt.dispatchEvent({ type: 'input', isComposing: false });
      clock.advanceBy(50);
      await flushMicrotasks();
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 3);

      // Verify ZERO external LLM URLs: every request targeted strictly the selected local server
      for (const reqUrl of flakySrv.log.allUrls) {
        assert.ok(
          reqUrl.startsWith('http://127.0.0.1:18000/'),
          `All requests must stay on selected local server, got: ${reqUrl}`
        );
      }

      app.connectionManager.disconnect();
      assert.equal(getVisibleChips(doc, 'material-prompt-suggestions').length, 0, 'Disconnect hides chips immediately');
      assert.equal(app.autoPreview.isInputSuggestionHeld(), false);
      assert.equal(flakySrv.log.studioStartRequests.length, 0);
    }
  );
});

// =============================================================================
// 8. Keyboard (Enter / Space without Space-pan), Pen Tap Accessibility & 100% English UI Strings
// =============================================================================

test('Suggestion chips support keyboard Enter/Space (without Space-pan hijack), Apple Pencil pen taps, ARIA attributes, and 100% English UI labels', async () => {
  const srv = createMockServer({
    promptSuggestionsSupported: true,
    onSuggest: (payload) => {
      if (payload.current_text.includes('chiseled stone')) {
        return makeHttpResponse({
          suggestions: ['moss in crevices', 'weathered bevels', 'rough granite grain'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      if (payload.current_text.includes('soft watercolor')) {
        return makeHttpResponse({
          suggestions: ['clean ink outlines', 'warm ambient light', 'subtle paper texture'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      if (payload.field_kind === 'global') {
        return makeHttpResponse({
          suggestions: ['soft watercolor', 'crisp cel-shading', 'painterly gouache'],
          language: 'en',
          backend: 'heuristic',
        });
      }
      return makeHttpResponse({
        suggestions: ['chiseled stone', 'carved rune groove', 'chipped corner'],
        language: 'en',
        backend: 'heuristic',
      });
    },
  });

  await withMockApp({ server: srv }, async ({ app, doc }) => {
    await app.connectionManager.connect();
    const matPrompt = doc.getElementById('input-material-prompt');
    const activeMat = app.paletteStore.getActiveMaterial();
    app.engine.updateMaterial(activeMat.id, { prompt: '' });

    matPrompt.focus();
    await flushMicrotasks();

    let chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(chips.length, 3);

    // ARIA & English-only UI labels check
    const jpRe = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;
    const matContainer = doc.getElementById('material-prompt-suggestions');
    const globalContainer = doc.getElementById('global-prompt-suggestions');
    assert.equal(matContainer.getAttribute('role'), 'region');
    assert.equal(jpRe.test(matContainer.getAttribute('aria-label') || ''), false);
    assert.equal(jpRe.test(globalContainer.getAttribute('aria-label') || ''), false);
    for (const chip of chips) {
      assert.equal(chip.tagName, 'BUTTON');
      assert.equal(jpRe.test(chip.getAttribute('aria-label') || ''), false);
      assert.equal(jpRe.test(chip.getAttribute('data-tooltip-title') || ''), false);
    }

    // Keyboard Enter activates chip 0
    chips[0].focus();
    const enterAllowed = chips[0].dispatchEvent({ type: 'keydown', key: 'Enter', code: 'Enter', repeat: false });
    assert.equal(enterAllowed, false, 'Enter calls preventDefault()');
    assert.equal(matPrompt.value, 'chiseled stone');
    await flushMicrotasks();

    // Keyboard Space activates follow-up chip 0 WITHOUT bubbling Space-pan to canvas!
    chips = getVisibleChips(doc, 'material-prompt-suggestions');
    assert.equal(chips.length, 3);
    chips[0].focus();
    let spaceBubbled = false;
    const bodySpy = () => {
      spaceBubbled = true;
    };
    doc.body.addEventListener('keydown', bodySpy);
    const spaceAllowed = chips[0].dispatchEvent({ type: 'keydown', key: ' ', code: 'Space', repeat: false });
    doc.body.removeEventListener('keydown', bodySpy);
    assert.equal(spaceAllowed, false, 'Space on chip calls preventDefault()');
    assert.equal(spaceBubbled, false, 'Space stops propagation so canvas Space-pan is never activated');
    assert.equal(app.engine.getState().spacePan, false);
    assert.equal(matPrompt.value, 'chiseled stone, moss in crevices');

    // Apple Pencil / Pen tap on Global Prompt chip
    doc.getElementById('dock-tab-reference').click();
    await flushMicrotasks();
    const globalInput = doc.getElementById('input-global-prompt');
    const gChips = getVisibleChips(doc, 'global-prompt-suggestions');
    assert.equal(gChips.length, 3);

    gChips[0].dispatchEvent({ type: 'pointerdown', pointerType: 'pen', pointerId: 9 });
    gChips[0].dispatchEvent({ type: 'pointerup', pointerType: 'pen', pointerId: 9 });
    gChips[0].click();
    assert.equal(globalInput.value, 'soft watercolor');
    assert.equal(app.paletteStore.globalPrompt, 'soft watercolor');
  });
});
