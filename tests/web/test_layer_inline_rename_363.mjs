/**
 * Automated verification suite for Issue #363:
 *   Inline layer renaming in `web/src/canvas/layersPanel.js` (replacing `window.prompt`).
 *
 * Acceptance criteria covered:
 *   1. Single click selects the layer without opening an inline `<input>`.
 *   2. Double-click (Mac mouse) OR double-tap (iPad Sidecar Apple Pencil / touch) on the
 *      layer name opens an inline blue-bordered `<input type="text">` directly in place of
 *      the layer name, with the current name fully selected. Zero `window.prompt` calls and
 *      zero permanent edit buttons.
 *   3. Pressing `Enter` (outside IME composition) or blurring/focusout commits via
 *      `engine.renameLayer(layer.id, trimmed)`. Pressing `Escape` or submitting
 *      whitespace-only restores the original name cleanly. IME composition `Enter`
 *      (`isComposing`, `compositionstart`..`compositionend`, `keyCode === 229`) does NOT finish editing.
 *   4. Incoming preview updates or `engine` `'state'` re-renders while editing do NOT destroy
 *      the active `<input>`, lose focus, or overwrite typed text, while surrounding rows and
 *      `PV` badge update cleanly.
 *   5. Renaming does NOT alter row buttons/structure (`drag handle`, `eye`, `Generate`, `delete`),
 *      matches compact blue-ring styling in `web/styles.css`, and does NOT affect any other
 *      layer's name, pixels, or `Generate` checkbox.
 *   6. New layer name persists across autosave / serialization + project reload.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';
import { serializeProjectToJson } from '../../web/src/storage/projectFormat.js';
import { loadProjectIntoApp } from '../../web/src/storage/projectStorage.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const LAYERS_PANEL_PATH = path.join(REPO_ROOT, 'web', 'src', 'canvas', 'layersPanel.js');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

const PNG_SIG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(bytes, start, len) {
  let c = 0xffffffff;
  for (let i = start; i < start + len; i += 1) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function encodePngBase64(pixels, width, height) {
  const writeU32 = (buf, off, val) => {
    buf[off] = (val >>> 24) & 0xff;
    buf[off + 1] = (val >>> 16) & 0xff;
    buf[off + 2] = (val >>> 8) & 0xff;
    buf[off + 3] = val & 0xff;
  };
  const chunk = (type, data) => {
    const out = new Uint8Array(12 + data.length);
    writeU32(out, 0, data.length);
    for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    writeU32(out, 8 + data.length, crc32(out, 4, 4 + data.length));
    return out;
  };
  const ihdr = new Uint8Array(13);
  writeU32(ihdr, 0, width);
  writeU32(ihdr, 4, height);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const stride = width * 4;
  const raw = new Uint8Array((stride + 1) * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * (stride + 1)] = 0;
    raw.set(pixels.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  }
  const parts = [
    PNG_SIG,
    chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw, { level: 1 })),
    chunk('IEND', new Uint8Array(0)),
  ];
  const total = parts.reduce((acc, p) => acc + p.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return Buffer.from(out).toString('base64');
}

class SoftImageData {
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
}

class Soft2DContext {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = '#000000';
    this.strokeStyle = '#000000';
    this.lineWidth = 1;
    this.lineCap = 'round';
    this.lineJoin = 'round';
    this.globalAlpha = 1;
    this.globalCompositeOperation = 'source-over';
    this.imageSmoothingEnabled = true;
    this._stack = [];
  }
  save() { this._stack.push({ globalAlpha: this.globalAlpha }); }
  restore() { const s = this._stack.pop(); if (s) this.globalAlpha = s.globalAlpha; }
  setTransform() {}
  scale() {}
  translate() {}
  beginPath() {}
  moveTo() {}
  lineTo() {}
  stroke() {}
  fill() {}
  rect() {}
  arc() {}
  ellipse() {}
  closePath() {}
  clip() {}
  clearRect() { this.canvas._pixels.fill(0); }
  fillRect() {}
  strokeRect() {}
  setLineDash() {}
  drawImage() {}
  createPattern() { return {}; }
  createLinearGradient() { return { addColorStop() {} }; }
  createImageData(w, h) { return new SoftImageData(w, h); }
  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    const cw = this.canvas._width;
    const ch = this.canvas._height;
    for (let row = 0; row < h; row += 1) {
      const sy = y + row;
      if (sy < 0 || sy >= ch) continue;
      for (let col = 0; col < w; col += 1) {
        const sx = x + col;
        if (sx < 0 || sx >= cw) continue;
        const src = (sy * cw + sx) * 4;
        const dst = (row * w + col) * 4;
        out[dst] = this.canvas._pixels[src];
        out[dst + 1] = this.canvas._pixels[src + 1];
        out[dst + 2] = this.canvas._pixels[src + 2];
        out[dst + 3] = this.canvas._pixels[src + 3];
      }
    }
    return new SoftImageData(out, w, h);
  }
  putImageData(img, x = 0, y = 0) {
    const cw = this.canvas._width;
    const ch = this.canvas._height;
    for (let row = 0; row < img.height; row += 1) {
      const dy = y + row;
      if (dy < 0 || dy >= ch) continue;
      for (let col = 0; col < img.width; col += 1) {
        const dx = x + col;
        if (dx < 0 || dx >= cw) continue;
        const src = (row * img.width + col) * 4;
        const dst = (dy * cw + dx) * 4;
        this.canvas._pixels[dst] = img.data[src];
        this.canvas._pixels[dst + 1] = img.data[src + 1];
        this.canvas._pixels[dst + 2] = img.data[src + 2];
        this.canvas._pixels[dst + 3] = img.data[src + 3];
      }
    }
  }
}

class FakeClassList {
  constructor(el) { this.el = el; this.set = new Set(); }
  _sync(str) {
    this.set = new Set(String(str || '').split(/\s+/).filter(Boolean));
  }
  add(...tokens) { for (const t of tokens) if (t) this.set.add(t); }
  remove(...tokens) { for (const t of tokens) this.set.delete(t); }
  toggle(token, force) {
    const has = this.set.has(token);
    const next = force !== undefined ? Boolean(force) : !has;
    if (next) this.set.add(token);
    else this.set.delete(token);
    return next;
  }
  contains(token) { return this.set.has(token); }
  toString() { return [...this.set].join(' '); }
}

class FakeElement {
  constructor(tagName, ownerDocument = null) {
    this.tagName = String(tagName || 'div').toUpperCase();
    this.ownerDocument = ownerDocument;
    this.id = '';
    this.type = '';
    this.value = '';
    this.checked = false;
    this.disabled = false;
    this.hidden = false;
    this.selectionStart = 0;
    this.selectionEnd = 0;
    this.selectCount = 0;
    this._textContent = '';
    this.children = [];
    this.parentNode = null;
    this.dataset = {};
    this.style = {};
    this._attrs = new Map();
    this._listeners = new Map();
    this.classList = new FakeClassList(this);
    this._width = 64;
    this._height = 64;
    this._pixels = new Uint8ClampedArray(64 * 64 * 4);
    this._ctx = this.tagName === 'CANVAS' ? new Soft2DContext(this) : null;
  }
  get className() { return this.classList.toString(); }
  set className(v) { this.classList._sync(v); }
  get width() { return this._width; }
  set width(v) {
    this._width = Math.max(1, Number(v) || 1);
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  get height() { return this._height; }
  set height(v) {
    this._height = Math.max(1, Number(v) || 1);
    this._pixels = new Uint8ClampedArray(this._width * this._height * 4);
  }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map((c) => c.textContent).join('');
  }
  set textContent(v) {
    this._textContent = String(v ?? '');
    this.children = [];
  }
  set innerHTML(v) {
    this._textContent = '';
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    if (v) this._textContent = String(v);
  }
  get innerHTML() { return this._textContent; }
  getAttribute(k) {
    if (k === 'id') return this.id || null;
    if (k === 'class') return this.className || null;
    return this._attrs.has(k) ? this._attrs.get(k) : null;
  }
  setAttribute(k, v) {
    const s = String(v);
    this._attrs.set(k, s);
    if (k === 'id') this.id = s;
    if (k === 'class') this.className = s;
    if (k === 'disabled') this.disabled = true;
    if (k === 'hidden') this.hidden = true;
    if (k === 'checked') this.checked = true;
    if (k.startsWith('data-')) {
      this.dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = s;
    }
  }
  removeAttribute(k) {
    this._attrs.delete(k);
    if (k === 'disabled') this.disabled = false;
    if (k === 'hidden') this.hidden = false;
    if (k === 'checked') this.checked = false;
  }
  appendChild(child) {
    if (!child) return child;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  insertBefore(child, ref) {
    if (!child) return child;
    if (!ref) return this.appendChild(child);
    if (child.parentNode) child.parentNode.removeChild(child);
    const idx = this.children.indexOf(ref);
    if (idx < 0) return this.appendChild(child);
    child.parentNode = this;
    this.children.splice(idx, 0, child);
    return child;
  }
  prepend(child) {
    if (!child) return;
    if (child.parentNode) child.parentNode.removeChild(child);
    child.parentNode = this;
    this.children.unshift(child);
  }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) {
      this.children.splice(idx, 1);
      child.parentNode = null;
    }
    return child;
  }
  remove() {
    if (this.parentNode) this.parentNode.removeChild(this);
  }
  getBoundingClientRect() {
    return { left: 0, top: 0, width: 640, height: 480, right: 640, bottom: 480 };
  }
  getContext() { return this._ctx || new Soft2DContext(this); }
  toDataURL() {
    return `data:image/png;base64,${encodePngBase64(this._pixels, this._width, this._height)}`;
  }
  focus() {
    if (this.ownerDocument) this.ownerDocument.activeElement = this;
  }
  blur() {
    if (this.ownerDocument && this.ownerDocument.activeElement === this) {
      this.ownerDocument.activeElement = null;
    }
    this.dispatchEvent({ type: 'blur' });
  }
  select() {
    this.selectCount += 1;
    this.selectionStart = 0;
    this.selectionEnd = String(this.value || '').length;
  }
  click(extra = {}) {
    this.dispatchEvent({ type: 'click', bubbles: true, ...extra });
  }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, new Set());
    this._listeners.get(type).add(fn);
  }
  removeEventListener(type, fn) {
    this._listeners.get(type)?.delete(fn);
  }
  dispatchEvent(ev) {
    const event = {
      bubbles: ev.type === 'click' || ev.type === 'dblclick' || ev.type === 'focusout' || ev.type === 'keydown',
      defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this._stopped = true; },
      stopImmediatePropagation() { this._stopped = true; },
      ...ev,
      target: ev.target || this,
    };
    let cur = this;
    while (cur) {
      const set = cur._listeners.get(event.type);
      if (set) {
        for (const fn of [...set]) {
          fn(event);
          if (event._stopped) break;
        }
      }
      if (event._stopped || !event.bubbles) break;
      cur = cur.parentNode;
    }
    return !event.defaultPrevented;
  }
  matches(selector) {
    if (!selector) return false;
    if (selector.startsWith('#')) return this.id === selector.slice(1);
    if (selector.startsWith('.')) return this.classList.contains(selector.slice(1));
    return this.tagName === selector.toUpperCase();
  }
  querySelector(selector) {
    for (const child of this.children) {
      if (child.matches(selector)) return child;
      const found = child.querySelector(selector);
      if (found) return found;
    }
    return null;
  }
  querySelectorAll(selector) {
    const out = [];
    for (const child of this.children) {
      if (child.matches(selector)) out.push(child);
      out.push(...child.querySelectorAll(selector));
    }
    return out;
  }
  closest(selector) {
    let cur = this;
    while (cur) {
      if (cur.matches?.(selector)) return cur;
      cur = cur.parentNode;
    }
    return null;
  }
}

function buildMockDocumentFromHtml(html) {
  const doc = {
    body: null,
    head: null,
    documentElement: null,
    activeElement: null,
    createElement(tag) { return new FakeElement(tag, doc); },
    createElementNS(_ns, tag) { return new FakeElement(tag, doc); },
    getElementById(id) { return doc.body.querySelector(`#${id}`); },
    querySelector(sel) { return doc.body.querySelector(sel); },
    querySelectorAll(sel) { return doc.body.querySelectorAll(sel); },
    addEventListener() {},
    removeEventListener() {},
  };
  doc.body = new FakeElement('body', doc);
  doc.head = new FakeElement('head', doc);
  doc.documentElement = new FakeElement('html', doc);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);

  const tagRe = /<([a-zA-Z0-9-]+)([^>]*)>|<\/([a-zA-Z0-9-]+)>/g;
  const voidTags = new Set(['input', 'meta', 'link', 'img', 'br', 'hr', 'source']);
  const stack = [doc.body];
  let m;
  while ((m = tagRe.exec(html)) !== null) {
    if (m[3]) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    const tag = m[1].toLowerCase();
    const attrs = m[2] || '';
    if (tag === 'script' || tag === 'style' || tag === 'title') continue;
    const el = new FakeElement(tag, doc);
    const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(attrs)) !== null) {
      el.setAttribute(am[1], am[2] !== undefined ? am[2] : '');
    }
    stack[stack.length - 1].appendChild(el);
    if (!voidTags.has(tag) && !attrs.trim().endsWith('/')) {
      stack.push(el);
    }
  }
  return doc;
}

async function withMockApp({ canvasW = 64, canvasH = 64 } = {}, fn) {
  const html = fs.readFileSync(INDEX_HTML_PATH, 'utf8');
  const doc = buildMockDocumentFromHtml(html);
  const storageMap = new Map();
  const winListeners = new Map();
  let promptCalls = 0;
  const win = {
    innerWidth: 1280,
    innerHeight: 800,
    devicePixelRatio: 1,
    prompt() {
      promptCalls += 1;
      throw new Error('window.prompt must never be called for layer rename (#363)');
    },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    addEventListener(type, fnListener) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fnListener);
    },
    removeEventListener(type, fnListener) { winListeners.get(type)?.delete(fnListener); },
    matchMedia() { return { matches: false, addEventListener() {}, removeEventListener() {} }; },
  };
  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    localStorage: globalThis.localStorage,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    ImageData: globalThis.ImageData,
  };
  globalThis.window = win;
  globalThis.document = doc;
  globalThis.localStorage = win.localStorage;
  globalThis.ResizeObserver = class { observe() {} disconnect() {} };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.ImageData = SoftImageData;

  const app = createAssetInkApp(doc, {
    editorOptions: { autoStartAutoPreview: false },
  });
  app.engine.newDocument(canvasW, canvasH);
  try {
    await fn({ app, doc, win, getPromptCalls: () => promptCalls });
  } finally {
    app.destroy();
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

function getRowByLayerId(listEl, layerId) {
  return listEl.children.find((li) => li.dataset.layerId === layerId);
}

test('Issue #363: layersPanel.js contains zero window.prompt references and styles.css defines compact blue-ring .layer-name-input', () => {
  const layersPanelSrc = fs.readFileSync(LAYERS_PANEL_PATH, 'utf8');
  assert.equal(/window\.prompt/.test(layersPanelSrc), false, 'window.prompt must be completely removed from layersPanel.js');

  const cssSrc = fs.readFileSync(STYLES_CSS_PATH, 'utf8');
  assert.match(cssSrc, /\.layer-name-input\s*\{[^}]*border:\s*1px solid var\(--accent\)/s);
  assert.match(cssSrc, /\.layer-name-input:focus\s*\{[^}]*outline:\s*2px solid var\(--accent-ring\)/s);
});

test('Issue #363 (AC 1 & 2): single click selects layer; double-click opens selected inline input with zero window.prompt or permanent edit buttons', async () => {
  await withMockApp({}, async ({ app, doc, getPromptCalls }) => {
    const l1 = app.layerStore.getLayers()[0];
    const added = app.engine.addLayer();
    assert.equal(added.ok, true);
    const l2 = app.layerStore.getLayers()[1];
    assert.equal(app.layerStore.activeLayerId, l2.id);

    const listEl = doc.getElementById('layers-list');
    const row1 = getRowByLayerId(listEl, l1.id);
    assert.ok(row1);

    // Zero permanent edit buttons
    assert.equal(row1.querySelectorAll('.layer-edit-btn').length, 0);
    assert.equal(row1.querySelectorAll('input[type="text"]').length, 0);

    // Single click on layer name selects layer without opening inline input
    row1.querySelector('.layer-name').click({ pointerType: 'mouse' });
    assert.equal(app.layerStore.activeLayerId, l1.id);
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);

    // Double-click opens inline <input type="text"> in place of .layer-name, focused & fully selected
    const updatedRow1 = getRowByLayerId(listEl, l1.id);
    const nameSpan = updatedRow1.querySelector('.layer-name');
    nameSpan.dispatchEvent({ type: 'dblclick' });

    const input = updatedRow1.querySelector('.layer-name-input');
    assert.ok(input, 'inline .layer-name-input should be mounted');
    assert.equal(input.type, 'text');
    assert.equal(nameSpan.hidden, true);
    assert.equal(doc.activeElement, input);
    assert.equal(input.value, l1.name);
    assert.equal(input.selectionStart, 0);
    assert.equal(input.selectionEnd, l1.name.length);
    assert.equal(getPromptCalls(), 0);
  });
});

test('Issue #363 (AC 2): Apple Pencil / touch double-tap opens inline editor even across active-layer re-render', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const l1 = app.layerStore.getLayers()[0];
    app.engine.addLayer();
    const l2 = app.layerStore.getLayers()[1];
    assert.equal(app.layerStore.activeLayerId, l2.id);

    const listEl = doc.getElementById('layers-list');

    // First pen tap on inactive l1 selects l1 (triggers renderList)
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').click({ pointerType: 'pen', timeStamp: 1000 });
    assert.equal(app.layerStore.activeLayerId, l1.id);
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);

    // Slow second tap (>400ms) should NOT open editor
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').click({ pointerType: 'pen', timeStamp: 1500 });
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);

    // Fast second tap (<400ms) on the newly rendered row's .layer-name SHOULD open editor
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').click({ pointerType: 'pen', timeStamp: 1700 });
    const row1 = getRowByLayerId(listEl, l1.id);
    const input = row1.querySelector('.layer-name-input');
    assert.ok(input, 'double-tap with pen should open inline rename input');
    assert.equal(doc.activeElement, input);
  });
});

test('Issue #363 (AC 3): Enter/blur commit trimmed name; Escape & whitespace-only restore; IME Enter does not finish editing', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const l1 = app.layerStore.getLayers()[0];
    const originalName = l1.name;
    const listEl = doc.getElementById('layers-list');

    // 1) IME composition Enter (compositionstart..compositionend, isComposing, keyCode 229) must NOT commit
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    let input = getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input');
    input.dispatchEvent({ type: 'compositionstart' });
    input.value = 'はいけい';
    input.dispatchEvent({ type: 'keydown', key: 'Enter', isComposing: true });
    assert.ok(getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input'), 'editor must remain open during compositionstart');
    assert.equal(app.layerStore.getLayer(l1.id).name, originalName);

    input.dispatchEvent({ type: 'compositionend' });
    input.dispatchEvent({ type: 'keydown', key: 'Enter', keyCode: 229 });
    assert.ok(getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input'), 'keyCode 229 must not finish editing');
    assert.equal(app.layerStore.getLayer(l1.id).name, originalName);

    // Real Enter outside IME commits trimmed name
    input.value = '  背景レイヤー  ';
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);
    assert.equal(app.layerStore.getLayer(l1.id).name, '背景レイヤー');
    assert.equal(getRowByLayerId(listEl, l1.id).querySelector('.layer-name').textContent, '背景レイヤー');

    // 2) Escape restores original name
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    input = getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input');
    input.value = 'Should Discard';
    input.dispatchEvent({ type: 'keydown', key: 'Escape' });
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);
    assert.equal(app.layerStore.getLayer(l1.id).name, '背景レイヤー');
    assert.equal(getRowByLayerId(listEl, l1.id).querySelector('.layer-name').hidden, false);

    // 3) Whitespace-only Enter restores original name
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    input = getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input');
    input.value = '   \t  ';
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);
    assert.equal(app.layerStore.getLayer(l1.id).name, '背景レイヤー');

    // 4) Blur commits trimmed name
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    input = getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input');
    input.value = '  Lineart  ';
    input.blur();
    assert.equal(listEl.querySelectorAll('.layer-name-input').length, 0);
    assert.equal(app.layerStore.getLayer(l1.id).name, 'Lineart');
  });
});

test('Issue #363 (AC 4): preview updates & engine state re-renders preserve mounted input, focus, and typed text while updating rows', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const l1 = app.layerStore.getLayers()[0];
    app.engine.addLayer();
    const l2 = app.layerStore.getLayers()[1];
    const listEl = doc.getElementById('layers-list');

    // Start editing l1
    getRowByLayerId(listEl, l1.id).querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    const row1 = getRowByLayerId(listEl, l1.id);
    const input = row1.querySelector('.layer-name-input');
    input.value = 'Draft Name In Progress';
    assert.equal(doc.activeElement, input);

    // Trigger incoming preview update on l1 and state changes on l2
    const previewCanvas = doc.createElement('canvas');
    previewCanvas.width = 64;
    previewCanvas.height = 64;
    previewCanvas._pixels[3] = 200;
    const rev = app.layerStore.getLayer(l1.id).editRevision;
    app.layerStore.applyPreview(l1.id, rev, previewCanvas);
    app.engine.setLayerAutoPreview(l2.id, true);
    app.engine.setLayerVisible(l2.id, false);
    app.engine._emit('state', app.engine.getState());

    // Active input must be the exact same DOM node, still focused, with typed text intact
    const row1After = getRowByLayerId(listEl, l1.id);
    assert.equal(row1After, row1);
    assert.equal(row1After.querySelector('.layer-name-input'), input);
    assert.equal(doc.activeElement, input);
    assert.equal(input.value, 'Draft Name In Progress');
    // Issue #358: PV badge is removed, while preview state exists without clobbering input
    assert.equal(row1After.querySelector('.layer-pv-badge'), null);
    assert.equal(app.layerStore.hasFreshPreview(l1.id), true);
    // Surrounding row l2 should reflect updated Generate & visibility
    const row2After = getRowByLayerId(listEl, l2.id);
    assert.equal(row2After.querySelector('.layer-auto-toggle').querySelector('input').checked, true);
    assert.equal(row2After.classList.contains('is-hidden-layer'), true);
    // Top-down order preserved: l2 above l1
    assert.equal(listEl.children[0].dataset.layerId, l2.id);
    assert.equal(listEl.children[1].dataset.layerId, l1.id);

    // Commit via Enter
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });
    assert.equal(app.layerStore.getLayer(l1.id).name, 'Draft Name In Progress');
  });
});

test('Issue #363 (AC 5 & 6): renaming leaves other layers untouched, keeps row controls intact, and persists across save + reload', async () => {
  await withMockApp({}, async ({ app, doc }) => {
    const l1 = app.layerStore.getLayers()[0];
    app.engine.addLayer();
    const l2 = app.layerStore.getLayers()[1];

    // Paint distinct pixel on l2 and enable Generate on l2
    const img2 = app.layerStore.getLayerDrawingImageData(l2.id);
    img2.data[0] = 42;
    img2.data[1] = 128;
    img2.data[2] = 255;
    img2.data[3] = 255;
    app.layerStore.putLayerDrawingImageData(l2.id, img2, 0, 0);
    app.engine.setLayerAutoPreview(l2.id, true);
    const l2OriginalName = l2.name;

    const listEl = doc.getElementById('layers-list');
    const row1Before = getRowByLayerId(listEl, l1.id);
    assert.ok(row1Before.querySelector('.layer-drag-handle'));
    assert.ok(row1Before.querySelector('.layer-vis-btn'));
    assert.ok(row1Before.querySelector('.layer-auto-toggle'));
    assert.ok(row1Before.querySelector('.layer-del-btn'));

    // Rename l1 inline
    row1Before.querySelector('.layer-name').dispatchEvent({ type: 'dblclick' });
    const input = getRowByLayerId(listEl, l1.id).querySelector('.layer-name-input');
    input.value = 'Character Ink';
    input.dispatchEvent({ type: 'keydown', key: 'Enter' });

    const row1After = getRowByLayerId(listEl, l1.id);
    assert.ok(row1After.querySelector('.layer-drag-handle'));
    assert.ok(row1After.querySelector('.layer-vis-btn'));
    assert.ok(row1After.querySelector('.layer-auto-toggle'));
    assert.ok(row1After.querySelector('.layer-del-btn'));

    // Other layer l2 name, pixels, and Generate checkbox untouched
    assert.equal(app.layerStore.getLayer(l2.id).name, l2OriginalName);
    assert.equal(app.layerStore.getLayer(l2.id).autoPreviewEnabled, true);
    const img2After = app.layerStore.getLayerDrawingImageData(l2.id);
    assert.deepEqual([...img2After.data.slice(0, 4)], [42, 128, 255, 255]);

    // Persist via project serialization + reload into app
    const json = serializeProjectToJson(app);
    app.engine.newDocument(64, 64);
    assert.notEqual(app.layerStore.getLayers()[0].name, 'Character Ink');

    const loadRes = await loadProjectIntoApp(app, json, {
      decodePng: async () => doc.createElement('canvas'),
    });
    assert.equal(loadRes.ok, true);
    const reloadedLayers = app.layerStore.getLayers();
    assert.equal(reloadedLayers[0].name, 'Character Ink');
    assert.equal(reloadedLayers[1].name, l2OriginalName);
    assert.equal(reloadedLayers[1].autoPreviewEnabled, true);
  });
});
