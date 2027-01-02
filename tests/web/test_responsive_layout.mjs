/**
 * Executable Node.js (v24+) responsive layout verification suite for AssetInk.
 *
 * Verifies:
 * 1. CSS layout invariants across web/styles.css, web/src/editor/editor.css, and
 *    web/src/storage/storage.css (wrappable .topbar with zero clipping, flex:1 + min-height:0
 *    .workspace without brittle calc(100vh - 52px), scrollable .tool-rail, viewport-clamped
 *    floating .diagnostics-panel, compact responsive rules for 1069x744 Sidecar and narrower
 *    Mac windows 1024x700, 900x650, 768x600).
 * 2. HTML/JS DOM ID parity between web/index.html and web/src/app.js, including floating
 *    #diagnostics-panel independence from #inspector-sidebar and ARIA attributes.
 * 3. Programmatic execution of createAssetInkApp() from web/src/app.js verifying sidebar
 *    toggle (aria-expanded, classes, backdrop, matchMedia breakpoint, syncViewportSize)
 *    with strict invariance of underlying canvas pixel dimensions (width, height).
 * 4. Complete ES module import/export integrity across web/.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createAssetInkApp } from '../../web/src/app.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_DIR = path.join(REPO_ROOT, 'web');

const INDEX_HTML_PATH = path.join(WEB_DIR, 'index.html');
const STYLES_CSS_PATH = path.join(WEB_DIR, 'styles.css');
const EDITOR_CSS_PATH = path.join(WEB_DIR, 'src', 'editor', 'editor.css');
const STORAGE_CSS_PATH = path.join(WEB_DIR, 'src', 'storage', 'storage.css');
const APP_JS_PATH = path.join(WEB_DIR, 'src', 'app.js');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

function stripCssComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, '');
}

/**
 * Parse CSS into top-level rules and @media-scoped rules:
 *   [{ media: string|null, selector: string, declarations: Map<string, string[]> }]
 */
function parseCssRules(rawCss) {
  const css = stripCssComments(rawCss);
  const rules = [];

  function parseDeclarations(body) {
    const map = new Map();
    for (const part of body.split(';')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const colon = trimmed.indexOf(':');
      if (colon === -1) continue;
      const prop = trimmed.slice(0, colon).trim().toLowerCase();
      const val = trimmed.slice(colon + 1).trim();
      if (!map.has(prop)) map.set(prop, []);
      map.get(prop).push(val);
    }
    return map;
  }

  function walkBlock(src, mediaContext) {
    let i = 0;
    while (i < src.length) {
      while (i < src.length && /\s/.test(src[i])) i += 1;
      if (i >= src.length) break;

      const openBrace = src.indexOf('{', i);
      if (openBrace === -1) break;
      const header = src.slice(i, openBrace).trim();

      // Match balanced closing brace
      let depth = 0;
      let j = openBrace;
      for (; j < src.length; j += 1) {
        if (src[j] === '{') depth += 1;
        else if (src[j] === '}') {
          depth -= 1;
          if (depth === 0) break;
        }
      }
      assert.equal(depth, 0, `Unbalanced braces near "${header.slice(0, 60)}"`);

      const inner = src.slice(openBrace + 1, j);
      if (header.startsWith('@media')) {
        const cond = header.replace(/^@media\s+/, '').trim();
        walkBlock(inner, mediaContext ? `${mediaContext} and ${cond}` : cond);
      } else if (header.startsWith('@')) {
        // Skip @keyframes etc.
      } else {
        const declarations = parseDeclarations(inner);
        for (const sel of header.split(',')) {
          const cleanSel = sel.trim().replace(/\s+/g, ' ');
          if (cleanSel) {
            rules.push({ media: mediaContext, selector: cleanSel, declarations });
          }
        }
      }
      i = j + 1;
    }
  }

  walkBlock(css, null);
  return rules;
}

/**
 * Evaluate a simple CSS @media query list (supporting max-width, min-width, max-height, min-height,
 * comma-separated OR branches and `and` clauses) against a given viewport { width, height }.
 */
function matchesMediaQuery(mediaStr, viewport) {
  if (!mediaStr) return true;
  const branches = mediaStr.split(',').map((b) => b.trim());
  return branches.some((branch) => {
    const clauses = [...branch.matchAll(/\(\s*(max-width|min-width|max-height|min-height)\s*:\s*(\d+(?:\.\d+)?)px\s*\)/g)];
    if (clauses.length === 0) return false;
    return clauses.every(([, feat, numStr]) => {
      const limit = Number(numStr);
      if (feat === 'max-width') return viewport.width <= limit;
      if (feat === 'min-width') return viewport.width >= limit;
      if (feat === 'max-height') return viewport.height <= limit;
      if (feat === 'min-height') return viewport.height >= limit;
      return false;
    });
  });
}

function getEffectiveDeclarations(allRules, selector, viewport = null) {
  const merged = new Map();
  for (const r of allRules) {
    if (r.selector !== selector) continue;
    if (viewport === null) {
      if (r.media !== null) continue;
    } else if (!matchesMediaQuery(r.media, viewport)) {
      continue;
    }
    for (const [prop, values] of r.declarations.entries()) {
      merged.set(prop, values[values.length - 1]);
    }
  }
  return merged;
}

function getAllDeclaredValues(allRules, selector, prop) {
  const out = [];
  for (const r of allRules) {
    if (r.selector !== selector) continue;
    const vals = r.declarations.get(prop);
    if (vals) {
      for (const v of vals) out.push({ media: r.media, value: v });
    }
  }
  return out;
}

function parsePx(value, fallback = 0) {
  if (!value) return fallback;
  const m = String(value).match(/^(\d+(?:\.\d+)?)px$/);
  return m ? Number(m[1]) : fallback;
}

// =============================================================================
// 1. CSS Layout Invariants & Viewport Matrix Checks
// =============================================================================

test('CSS stylesheets have balanced braces and zero brittle calc(100vh - <px>) rules', () => {
  for (const cssPath of [STYLES_CSS_PATH, EDITOR_CSS_PATH, STORAGE_CSS_PATH]) {
    const text = stripCssComments(readText(cssPath));
    const opens = (text.match(/\{/g) || []).length;
    const closes = (text.match(/\}/g) || []).length;
    assert.equal(opens, closes, `Unbalanced braces in ${path.relative(REPO_ROOT, cssPath)}`);
    assert.doesNotMatch(
      text,
      /calc\(\s*100vh\s*-\s*\d+px\s*\)/i,
      `Found brittle calc(100vh - <px>) layout assumption in ${path.relative(REPO_ROOT, cssPath)}`
    );
  }
});

test('Floating studio controls keep their icons opaque and respect reduced transparency', () => {
  const rules = parseCssRules(readText(STYLES_CSS_PATH));
  const style = selector => getEffectiveDeclarations(rules, selector);
  assert.equal(style('.app-shell').get('background'), 'var(--bg-stage)');
  assert.equal(style('.sidebar .panel').get('border'), '0');
  assert.equal(style('.sidebar .panel').get('background'), 'transparent');
  for (const selector of ['.tool-rail', '.sidebar', '.studio-dock-rail']) {
    const group = style(selector);
    assert.equal(group.get('align-self'), 'center', selector);
    assert.equal(group.get('background'), 'var(--studio-glass)', selector);
    assert.equal(group.get('backdrop-filter'), 'var(--studio-blur)', selector);
    assert.equal(group.has('opacity'), false, selector);
    assert.equal(group.get('overflow-y'), 'auto', selector);
  }
  const reduced = rules.filter(r => r.media === '(prefers-reduced-transparency: reduce)');
  const fallback = getEffectiveDeclarations(reduced.map(r => ({ ...r, media: null })), '.app-shell');
  assert.equal(fallback.get('--studio-blur'), 'none');
  assert.match(fallback.get('--studio-glass'), /^#[a-f0-9]{6}$/i);
});

test('Core layout CSS invariants (.app-shell, .topbar, .workspace, .tool-rail, .sidebar, .diagnostics-panel)', () => {
  const combinedRules = [
    ...parseCssRules(readText(STYLES_CSS_PATH)),
    ...parseCssRules(readText(EDITOR_CSS_PATH)),
    ...parseCssRules(readText(STORAGE_CSS_PATH)),
  ];

  // .app-shell: flex-column full dynamic viewport without clipping topbar
  const appShell = getEffectiveDeclarations(combinedRules, '.app-shell');
  assert.equal(appShell.get('display'), 'flex');
  assert.equal(appShell.get('flex-direction'), 'column');
  assert.equal(appShell.get('height'), '100dvh');
  assert.equal(appShell.get('overflow'), 'hidden');

  // .topbar: centered controls, auto height, wrapping fallback on very small screens
  const topbar = getEffectiveDeclarations(combinedRules, '.topbar');
  assert.equal(topbar.get('display'), 'grid');
  const small = { width: 480, height: 600 };
  assert.equal(getEffectiveDeclarations(combinedRules, '.topbar-pill', small).get('flex-wrap'), 'wrap');
  assert.equal(getEffectiveDeclarations(combinedRules, '.sidebar-backdrop', small).get('display'), 'block');
  assert.equal(topbar.get('height'), 'auto');
  assert.equal(topbar.get('flex-shrink'), '0');
  for (const ov of getAllDeclaredValues(combinedRules, '.topbar', 'overflow')) {
    assert.notEqual(ov.value, 'hidden', `.topbar must never clip controls with overflow: hidden (${ov.media || 'base'})`);
  }
  for (const h of getAllDeclaredValues(combinedRules, '.topbar', 'height')) {
    assert.equal(h.value, 'auto', `.topbar must not use a fixed single-row height (${h.value})`);
  }

  // .topbar-group, .ext-slot-inline, .editor-topbar-widget: all wrappable & shrink-safe
  for (const sel of ['.topbar-group', '.ext-slot-inline', '.editor-topbar-widget']) {
    const decls = getEffectiveDeclarations(combinedRules, sel);
    assert.equal(decls.get('flex-wrap'), 'wrap', `${sel} must allow flex-wrap: wrap`);
    assert.equal(decls.get('min-width'), '0', `${sel} must set min-width: 0`);
  }

  // Status and project title truncate before crowding the toolbar
  const statusPill = getEffectiveDeclarations(combinedRules, '.editor-status-pill');
  assert.ok(parsePx(statusPill.get('max-width')) > 0, '.editor-status-pill must have bounded max-width');
  assert.equal(statusPill.get('overflow'), 'hidden');

  const statusText = getEffectiveDeclarations(combinedRules, '.editor-status-text');
  assert.equal(statusText.get('text-overflow'), 'ellipsis');
  assert.equal(statusText.get('overflow'), 'hidden');

  const projectTitle = getEffectiveDeclarations(combinedRules, '.project-title');
  assert.ok(parsePx(projectTitle.get('max-width')) > 0, '.project-title must have bounded max-width');
  assert.equal(projectTitle.get('text-overflow'), 'ellipsis');
  assert.equal(projectTitle.get('overflow'), 'hidden');
  assert.equal(projectTitle.get('white-space'), 'nowrap');
  const brandTitle = getEffectiveDeclarations(combinedRules, '.project-menu-title');
  for (const prop of ['font-family', 'font-size', 'font-weight', 'letter-spacing']) {
    assert.ok(brandTitle.has(prop));
    assert.equal(projectTitle.get(prop), brandTitle.get(prop), 'Project title must match AssetInk: ' + prop);
  }

  // .workspace: flex: 1 1 auto + min-height: 0 so wrapping .topbar never pushes canvas off-screen
  const workspace = getEffectiveDeclarations(combinedRules, '.workspace');
  assert.equal(workspace.get('display'), 'flex');
  assert.match(workspace.get('flex') || '', /^1(\s+1\s+auto)?$/);
  assert.equal(workspace.get('min-height'), '0');

  // .tool-rail: scrollable vertically, never overflow: hidden
  const toolRail = getEffectiveDeclarations(combinedRules, '.tool-rail');
  assert.equal(toolRail.get('overflow-y'), 'auto');
  assert.equal(toolRail.get('min-height'), '0');
  for (const ov of getAllDeclaredValues(combinedRules, '.tool-rail', 'overflow')) {
    assert.notEqual(ov.value, 'hidden', '.tool-rail must never clip #tool-rail-ext-slot with overflow: hidden');
  }
  for (const ovY of getAllDeclaredValues(combinedRules, '.tool-rail', 'overflow-y')) {
    assert.notEqual(ovY.value, 'hidden', '.tool-rail overflow-y must not be hidden');
  }

  // .sidebar & .sidebar.is-collapsed
  const sidebar = getEffectiveDeclarations(combinedRules, '.sidebar');
  assert.equal(sidebar.get('overflow-y'), 'auto');
  assert.equal(sidebar.get('min-height'), '0');
  const sidebarCollapsed = getEffectiveDeclarations(combinedRules, '.sidebar.is-collapsed');
  assert.equal(sidebarCollapsed.get('display'), 'none');

  // .diagnostics-panel: viewport-clamped floating HUD
  const diag = getEffectiveDeclarations(combinedRules, '.diagnostics-panel');
  assert.equal(diag.get('position'), 'fixed');
  assert.equal(diag.get('max-width'), 'calc(100vw - 24px)');
  assert.equal(diag.get('max-height'), 'calc(100dvh - 110px)');
  assert.equal(diag.get('overflow'), 'auto');

  // Panels inside sidebar prevent horizontal blowout
  for (const sel of ['.panel', '.editor-panel', '.storage-panel']) {
    const decls = getEffectiveDeclarations(combinedRules, sel);
    assert.equal(decls.get('min-width'), '0', `${sel} must set min-width: 0`);
    assert.equal(decls.get('max-width'), '100%', `${sel} must set max-width: 100%`);
  }
  const panelHeaderRow = getEffectiveDeclarations(combinedRules, '.panel-header-row');
  assert.equal(panelHeaderRow.get('flex-wrap'), 'wrap');
});

test('Responsive media queries cover Sidecar (1069x744) and narrow windows (1024x700, 900x650, 768x600)', () => {
  const combinedRules = [
    ...parseCssRules(readText(STYLES_CSS_PATH)),
    ...parseCssRules(readText(EDITOR_CSS_PATH)),
    ...parseCssRules(readText(STORAGE_CSS_PATH)),
  ];

  const targetViewports = [
    { name: 'iPad Sidecar @ 100% zoom', width: 1069, height: 744, expectDrawer: false },
    { name: 'Narrow Mac 1024x700', width: 1024, height: 700, expectDrawer: false },
    { name: 'Narrow Mac 900x650', width: 900, height: 650, expectDrawer: true },
    { name: 'Narrow Mac 768x600', width: 768, height: 600, expectDrawer: true },
  ];

  for (const vp of targetViewports) {
    const rootVars = getEffectiveDeclarations(combinedRules, ':root', vp);
    const topbarBtn = getEffectiveDeclarations(combinedRules, '.topbar .btn', vp);
    const statusPill = getEffectiveDeclarations(combinedRules, '.editor-status-pill', vp);
    const projectTitle = getEffectiveDeclarations(combinedRules, '.project-title', vp);
    const toolRail = getEffectiveDeclarations(combinedRules, '.tool-rail', vp);
    const toolBtn = getEffectiveDeclarations(combinedRules, '.tool-btn', vp);
    const sidebar = getEffectiveDeclarations(combinedRules, '.sidebar', vp);
    const dockRail = getEffectiveDeclarations(combinedRules, '.studio-dock-rail', vp);
    const diag = getEffectiveDeclarations(combinedRules, '.diagnostics-panel', vp);

    // Compact topbar & bounded badges/pills activate at all 4 viewports
    const btnMinH = parsePx(topbarBtn.get('min-height'));
    assert.ok(btnMinH >= 26 && btnMinH <= 32, `${vp.name}: topbar .btn min-height (${btnMinH}px) should be compact and touch-friendly`);

    const pillMaxW = parsePx(statusPill.get('max-width'));
    assert.ok(pillMaxW > 0 && pillMaxW <= 150, `${vp.name}: .editor-status-pill max-width (${pillMaxW}px) must be compact`);

    const titleMaxW = parsePx(projectTitle.get('max-width'));
    assert.ok(titleMaxW > 0 && titleMaxW <= 140, `${vp.name}: .project-title max-width (${titleMaxW}px) must be compact`);

    // Compact sidebar width (<= 256px inline at Sidecar/1024) or overlay drawer at <= 960px
    const sidebarWidthVar = parsePx(rootVars.get('--sidebar-width'));
    assert.ok(sidebarWidthVar <= 256, `${vp.name}: compact --sidebar-width should be <= 256px, got ${sidebarWidthVar}px`);

    const dockWidthVar = parsePx(rootVars.get('--studio-dock-width'));
    assert.ok(dockWidthVar >= 36 && dockWidthVar <= 44, `${vp.name}: compact --studio-dock-width should be 36-44px, got ${dockWidthVar}px`);
    assert.equal(dockRail.get('flex-direction'), 'column', `${vp.name}: .studio-dock-rail stays vertical`);

    if (vp.expectDrawer) {
      assert.equal(sidebar.get('position'), 'absolute', `${vp.name}: .sidebar should switch to overlay drawer`);
      assert.equal(sidebar.get('inset-block'), '0');
      assert.equal(sidebar.get('margin-block'), 'auto');
      assert.equal(sidebar.get('height'), 'fit-content');
      assert.equal(
        sidebar.get('max-height'),
        vp.width <= 820
          ? 'calc(100% - 2 * (var(--topbar-height) + var(--studio-inset)))'
          : dockRail.get('max-height'),
        `${vp.name}: the drawer leaves equal clearance above and below`
      );
      assert.equal(
        sidebar.get('right'),
        'calc(var(--studio-dock-width) + 2 * var(--studio-inset))',
        `${vp.name}: overlay .sidebar opens left of the right-edge dock rail`
      );
      const backdrop = getEffectiveDeclarations(combinedRules, '.sidebar-backdrop', vp);
      assert.equal(backdrop.get('display'), 'none', `${vp.name}: drawer must leave the canvas interactive`);
    } else {
      assert.notEqual(sidebar.get('position'), 'absolute', `${vp.name}: .sidebar stays inline beside canvas`);
      const railW = parsePx(rootVars.get('--tool-rail-width'), 68);
      const stageW = vp.width - railW - sidebarWidthVar - dockWidthVar;
      assert.ok(stageW >= 680, `${vp.name}: canvas stage width (${stageW}px) should stay spacious (>= 680px)`);
    }

    // Short tool groups fit below the toolbar without vertical scrolling.
    const toolBtnH = parsePx(toolBtn.get('min-height'), 36);
    const railGap = parsePx(toolRail.get('gap'), 4);
    const estimatedTopbarTwoRows = 80;
    const availableWorkspaceH = vp.height - estimatedTopbarTwoRows;
    const totalToolRailContentH = 16 + toolBtnH * 6 + railGap * 6 + 12;
    assert.ok(
      totalToolRailContentH < availableWorkspaceH,
      `${vp.name}: tool-rail content (${totalToolRailContentH}px) must fit in workspace (${availableWorkspaceH}px)`
    );

    // Diagnostics panel remains viewport-clamped
    assert.equal(diag.get('max-height'), 'calc(100dvh - 110px)', `${vp.name}: .diagnostics-panel max-height clamped`);
    assert.equal(diag.get('overflow'), 'auto', `${vp.name}: .diagnostics-panel overflow auto`);
  }
});

// =============================================================================
// 2. HTML & JS DOM ID Contract Verification
// =============================================================================

test('web/index.html IDs are unique, match every getElementById in web/src/app.js, and keep #diagnostics-panel outside #inspector-sidebar', () => {
  const html = readText(INDEX_HTML_PATH);
  const appJs = readText(APP_JS_PATH);

  // Extract all HTML ids and ensure uniqueness
  const idMatches = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
  const htmlIdSet = new Set();
  for (const id of idMatches) {
    assert.equal(htmlIdSet.has(id), false, `Duplicate DOM id="${id}" in web/index.html`);
    htmlIdSet.add(id);
  }

  // Every root.getElementById('...') in web/src/app.js must exist in web/index.html
  const jsIds = [...appJs.matchAll(/\b(?:root|document)\.getElementById\(\s*['"]([^'"]+)['"]\s*\)/g)].map(
    (m) => m[1]
  );
  assert.ok(jsIds.length >= 25, `Expected >= 25 getElementById calls in app.js, found ${jsIds.length}`);
  for (const id of jsIds) {
    assert.ok(htmlIdSet.has(id), `web/src/app.js references #${id}, which is missing from web/index.html`);
  }

  // Required extension mount slots
  for (const slotId of [
    'topbar-ext-slot',
    'tool-rail-ext-slot',
    'layers-panel-slot',
    'palette-panel-slot',
    'generation-panel-slot',
    'reference-panel-slot',
    'export-panel-slot',
  ]) {
    assert.ok(htmlIdSet.has(slotId), `Missing extension mount slot #${slotId}`);
  }

  // Topbar omits removed panel-hide/toggle buttons; Studio dock rail provides tab switching
  const topbarMatch = html.match(/<header\b[^>]*class="topbar"[^>]*>([\s\S]*?)<\/header>/);
  assert.ok(topbarMatch, 'Missing <header class="topbar"> in web/index.html');
  assert.doesNotMatch(topbarMatch[1], /id="btn-toggle-chrome"/, '#btn-toggle-chrome must be removed from .topbar');
  assert.doesNotMatch(topbarMatch[1], /id="btn-toggle-sidebar"/, '#btn-toggle-sidebar must be removed from .topbar');
  assert.ok(htmlIdSet.has('studio-dock-rail'), 'Missing #studio-dock-rail');

  // Floating #diagnostics-panel must NOT be trapped inside <aside id="inspector-sidebar">
  const sidebarMatch = html.match(/<aside\b[^>]*id="inspector-sidebar"[^>]*>([\s\S]*?)<\/aside>/);
  assert.ok(sidebarMatch, 'Missing <aside id="inspector-sidebar"> in web/index.html');
  assert.doesNotMatch(
    sidebarMatch[1],
    /id="diagnostics-panel"/,
    '#diagnostics-panel must live outside #inspector-sidebar so collapsing the sidebar never hides the floating HUD'
  );
  assert.ok(htmlIdSet.has('diagnostics-panel'), 'Missing #diagnostics-panel');
  assert.ok(htmlIdSet.has('btn-diag-close'), 'Missing #btn-diag-close inside #diagnostics-panel');
});

// =============================================================================
// 3. Programmatic DOM & JS Verification of Sidebar Toggle & syncViewportSize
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
    this.open = this._attrs.has('open');
    this.title = this._attrs.get('title') || '';
    this.textContent = '';
    this._innerHTML = '';
    this.width = Number(this._attrs.get('width') || 300);
    this.height = Number(this._attrs.get('height') || 150);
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
    const event = ev || { type: '' };
    if (!event.target) event.target = this;
    if (!event.preventDefault) event.preventDefault = () => {};
    if (!event.stopPropagation) event.stopPropagation = () => {};
    const set = this._listeners.get(event.type);
    if (set) {
      for (const fn of [...set]) fn(event);
    }
    return true;
  }

  click() {
    if (this.disabled) return;
    this.dispatchEvent({ type: 'click', target: this });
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
    return { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
  }

  showModal() {
    this.open = true;
  }

  close() {
    this.open = false;
  }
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

/**
 * Parse real web/index.html into a lightweight MockDocument tree so tests run against
 * the actual markup rather than hand-duplicated fixtures.
 */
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

function createMockWindowEnv({ width, height, dpr = 2 }) {
  const winListeners = new Map();
  const mediaQueries = [];
  let currentWidth = width;
  let currentHeight = height;

  const evalMedia = (query) => {
    const maxW = query.match(/max-width:\s*(\d+)px/);
    if (maxW) return currentWidth <= Number(maxW[1]);
    return false;
  };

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
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      const set = winListeners.get(type);
      if (set) set.delete(fn);
    },
    matchMedia(query) {
      const listeners = new Set();
      const mql = {
        media: query,
        get matches() {
          return evalMedia(query);
        },
        addEventListener(type, fn) {
          if (type === 'change') listeners.add(fn);
        },
        removeEventListener(type, fn) {
          if (type === 'change') listeners.delete(fn);
        },
        _notify() {
          const ev = { matches: mql.matches, media: query };
          for (const fn of [...listeners]) fn(ev);
        },
      };
      mediaQueries.push(mql);
      return mql;
    },
    _resizeTo(nextW, nextH) {
      const prevMatches = mediaQueries.map((m) => m.matches);
      currentWidth = nextW;
      currentHeight = nextH;
      win.innerWidth = nextW;
      win.innerHeight = nextH;
      mediaQueries.forEach((m, idx) => {
        if (m.matches !== prevMatches[idx]) {
          m._notify();
        }
      });
    },
  };

  const observedElements = [];
  class MockResizeObserver {
    constructor(cb) {
      this._cb = cb;
    }
    observe(el) {
      observedElements.push({ el, cb: this._cb });
    }
    disconnect() {}
  }

  return { win, MockResizeObserver, observedElements };
}

async function withMockBrowser({ width, height, dpr = 2 }, fn) {
  const html = readText(INDEX_HTML_PATH);
  const doc = buildMockDocumentFromHtml(html);
  const { win, MockResizeObserver, observedElements } = createMockWindowEnv({ width, height, dpr });

  // Simulate dynamic #canvas-viewport rect reflecting sidebar inline collapse vs overlay drawer
  const viewportEl = doc.getElementById('canvas-viewport');
  const sidebarEl = doc.getElementById('inspector-sidebar');
  viewportEl._rectProvider = () => {
    const railW = win.innerWidth <= 900 ? 56 : win.innerWidth <= 1080 ? 60 : 68;
    const isDrawer = win.innerWidth <= 960;
    const sidebarCollapsed = sidebarEl.classList.contains('is-collapsed');
    const inlineSidebarW = isDrawer || sidebarCollapsed ? 0 : win.innerWidth <= 1180 ? 256 : 288;
    const topbarH = win.innerWidth <= 1200 ? 72 : 48;
    return {
      left: railW,
      top: topbarH,
      width: Math.max(1, win.innerWidth - railW - inlineSidebarW),
      height: Math.max(1, win.innerHeight - topbarH),
    };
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

  try {
    await fn({ doc, win, observedElements, createAssetInkApp });
  } finally {
    for (const [k, v] of Object.entries(saved)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }
}

test('Programmatic DOM: iPad Sidecar (1069x744 @ 2x) inline studio sidebar, syncViewportSize, floating diagnostics HUD, and canvas pixel invariance', async () => {
  await withMockBrowser({ width: 1069, height: 744, dpr: 2 }, async ({ doc, observedElements, createAssetInkApp }) => {
    const app = createAssetInkApp(doc);
    try {
      const sidebar = doc.getElementById('inspector-sidebar');
      const workspace = doc.querySelector('.workspace');
      const btnDiag = doc.getElementById('btn-toggle-diagnostics');
      const diagPanel = doc.getElementById('diagnostics-panel');
      const btnDiagClose = doc.getElementById('btn-diag-close');

      // 1. Extension widgets mounted into topbar & tool-rail slots
      assert.ok(doc.getElementById('editor-topbar-widget'), 'Topbar connection widget mounted');
      assert.ok(
        doc.getElementById('editor-topbar-status-text').classList.contains('editor-status-text'),
        'Status pill text has .editor-status-text for ellipsis truncation'
      );
      assert.ok(doc.getElementById('editor-btn-topbar-pause'), 'Topbar auto-pause button mounted');
      assert.ok(doc.getElementById('editor-btn-topbar-stop'), 'Topbar stop button mounted');
      assert.ok(doc.getElementById('tool-lasso'), 'Lasso tool mounted in #tool-rail-ext-slot');
      assert.equal(doc.getElementById('btn-lasso-delete'), null, 'No separate delete button on the tool rail');
      assert.equal(doc.getElementById('btn-lasso-clear'), null, 'Clear Selection button must not be mounted in #tool-rail-ext-slot');

      // 2. ResizeObservers stay attached to #canvas-viewport, .workspace, and .tool-rail for live alignment
      assert.ok(
        observedElements.some((o) => o.el === doc.getElementById('canvas-viewport')),
        'CanvasEngine must keep ResizeObserver on #canvas-viewport'
      );
      const toolRailEl = doc.querySelector('.tool-rail');
      const appEl = doc.getElementById('app');
      assert.ok(
        observedElements.some((o) => o.el === toolRailEl),
        'app.js must observe .tool-rail to reposition the shape flyout'
      );
      assert.ok(
        observedElements.some((o) => o.el === workspace),
        'app.js must observe .workspace to reposition the shape flyout'
      );

      // Resizing the left rail must not position the right dock.
      workspace._rectProvider = () => ({ left: 0, top: 0, width: 1069, height: 744, right: 1069, bottom: 744 });
      toolRailEl._rectProvider = () => ({ left: 9, top: 177, width: 46, height: 390, right: 55, bottom: 567 });
      const railObs = observedElements.find((o) => o.el === toolRailEl);
      railObs.cb();
      const wsObs = observedElements.find((o) => o.el === workspace);
      wsObs.cb();
      assert.equal(appEl.style.getPropertyValue('--tool-rail-top'), '');

      // 3. On Sidecar (1069px > 960px), sidebar starts open inline
      assert.equal(doc.getElementById('btn-toggle-sidebar'), null);
      assert.equal(app.isSidebarOpen(), true);
      assert.equal(sidebar.classList.contains('is-collapsed'), false);
      assert.equal(app.engine.viewport.viewportWidth, 1069 - 60 - 256);

      // Record syncViewportSize calls & verify canvas pixel dimensions stay strictly 512x512
      const syncReasons = [];
      const origSync = app.engine.syncViewportSize.bind(app.engine);
      app.engine.syncViewportSize = (reason, overrides) => {
        syncReasons.push(reason);
        return origSync(reason, overrides);
      };

      assert.equal(app.layerStore.width, 512);
      assert.equal(app.layerStore.height, 512);

      // 4. Programmatic setSidebarOpen(false) still widens stage without altering 512x512 pixels
      app.setSidebarOpen(false, { reason: 'sidebar-toggle' });
      assert.equal(app.isSidebarOpen(), false);
      assert.equal(sidebar.classList.contains('is-collapsed'), true);
      assert.equal(workspace.classList.contains('is-sidebar-collapsed'), true);
      assert.ok(syncReasons.includes('sidebar-toggle'), 'Collapsing sidebar triggers syncViewportSize("sidebar-toggle")');
      assert.equal(app.engine.viewport.viewportWidth, 1069 - 60);
      assert.equal(app.layerStore.width, 512, 'Canvas pixel width must never change on sidebar collapse');
      assert.equal(app.layerStore.height, 512, 'Canvas pixel height must never change on sidebar collapse');

      // 5. Opening diagnostics HUD while sidebar is collapsed still displays floating HUD & close button works
      btnDiag.click();
      assert.equal(diagPanel.classList.contains('is-hidden'), false);
      assert.equal(btnDiag.getAttribute('aria-expanded'), 'true');
      btnDiagClose.click();
      assert.equal(diagPanel.classList.contains('is-hidden'), true);
      assert.equal(btnDiag.getAttribute('aria-expanded'), 'false');

      // 6. Re-open sidebar -> stage shrinks back cleanly, pixel canvas untouched
      app.setSidebarOpen(true, { reason: 'sidebar-toggle' });
      assert.equal(app.isSidebarOpen(), true);
      assert.equal(sidebar.classList.contains('is-collapsed'), false);
      assert.equal(app.engine.viewport.viewportWidth, 1069 - 60 - 256);
      assert.equal(app.layerStore.width, 512);
      assert.equal(app.layerStore.height, 512);
    } finally {
      app.destroy();
    }
  });
});

test('Sidecar diagnostics distinguish finished, active and interrupted strokes from pointer events', async () => {
  await withMockBrowser({ width: 1069, height: 744, dpr: 2 }, async ({ doc, createAssetInkApp }) => {
    const app = createAssetInkApp(doc);
    try {
      const tracker = app.diagnostics;
      const table = doc.getElementById('diag-stats-table');
      const stroke = { pointerId: 7, pointerType: 'pen' };
      tracker.recordStrokeStart({ ...stroke, strokeId: 1 });
      tracker.recordStrokeEnd({ ...stroke, strokeId: 1 });
      doc.getElementById('btn-toggle-diagnostics').click();
      const summary = () => table.children[0].textContent;
      assert.match(summary(), /started:1 normal:1 interrupted:0/);

      tracker.recordStrokeStart({ ...stroke, strokeId: 2 });
      assert.match(summary(), /started:2 normal:1 interrupted:0 active:1/);
      tracker.recordStrokeEnd({ ...stroke, strokeId: 2, interrupted: true, reason: 'pointercancel' });
      assert.match(summary(), /started:2 normal:1 interrupted:1 .*pointercancel:1/);
      assert.doesNotMatch(summary(), /active:/);
      assert.match(tracker.formatMarkdownReport(), /2\/1\/1 \(pointercancel:1\)/);

      doc.getElementById('btn-diag-reset').click();
      assert.equal(table.children.length, 1);
      assert.ok(table.children[0].classList.contains('diag-empty'));
    } finally {
      app.destroy();
    }
  });
});

test('Programmatic DOM: Narrow viewport (768x600) starts collapsed as overlay drawer and responds to dock icon, backdrop & resize', async () => {
  await withMockBrowser({ width: 768, height: 600, dpr: 2 }, async ({ doc, win, createAssetInkApp }) => {
    const app = createAssetInkApp(doc);
    try {
      const dockEssentials = doc.getElementById('dock-tab-essentials');
      const sidebar = doc.getElementById('inspector-sidebar');
      const backdrop = doc.getElementById('sidebar-backdrop');

      // Starts collapsed on <= 960px so canvas gets maximum room immediately
      assert.equal(app.isSidebarOpen(), false);
      assert.equal(sidebar.classList.contains('is-collapsed'), true);
      assert.equal(backdrop.classList.contains('is-hidden'), true);

      // Resizing wider (> 960px) before manual user toggle auto-opens inline sidebar
      win._resizeTo(1069, 744);
      assert.equal(app.isSidebarOpen(), true);
      assert.equal(sidebar.classList.contains('is-collapsed'), false);

      // Resizing back narrow (<= 960px) auto-collapses again
      win._resizeTo(900, 650);
      assert.equal(app.isSidebarOpen(), false);
      assert.equal(sidebar.classList.contains('is-collapsed'), true);

      // User taps dock icon to open overlay drawer -> backdrop becomes active
      dockEssentials.click();
      assert.equal(app.isSidebarOpen(), true);
      assert.equal(sidebar.classList.contains('is-collapsed'), false);
      assert.equal(backdrop.classList.contains('is-hidden'), false);

      // Tapping backdrop dismisses drawer cleanly
      backdrop.click();
      assert.equal(app.isSidebarOpen(), false);
      assert.equal(sidebar.classList.contains('is-collapsed'), true);
      assert.equal(backdrop.classList.contains('is-hidden'), true);

      // Re-opening and tapping the active dock icon on narrow viewport closes the overlay drawer
      dockEssentials.click();
      assert.equal(app.isSidebarOpen(), true);
      dockEssentials.click();
      assert.equal(app.isSidebarOpen(), false);
    } finally {
      app.destroy();
    }
  });
});

// =============================================================================
// 4. Zero Broken ES Imports & HTML Asset Links Across web/
// =============================================================================

test('All ES module imports/exports and local HTML links across web/ resolve cleanly', () => {
  const jsFiles = [];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.name.endsWith('.js')) jsFiles.push(full);
    }
  }
  walk(WEB_DIR);
  assert.ok(jsFiles.length >= 20, `Expected >= 20 JS files under web/, found ${jsFiles.length}`);

  const exportDeclRe =
    /export\s+(?:default\s+)?(?:const|let|var|function|async\s+function|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)|export\s*\{([^}]+)\}(?:\s*from\s*['"]([^'"]+)['"])?/g;
  const specRe = /(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]/g;
  const namedImportRe = /import\s*\{([^}]+)\}\s*from\s*['"]([^'"]+)['"]/g;

  const exportsByFile = new Map();
  for (const file of jsFiles) {
    const src = readText(file);
    const names = new Set();
    let m;
    while ((m = exportDeclRe.exec(src)) !== null) {
      if (m[1]) {
        names.add(m[1]);
      } else if (m[2]) {
        for (const raw of m[2].split(',')) {
          const item = raw.trim();
          if (!item) continue;
          names.add(item.includes(' as ') ? item.split(' as ').pop().trim() : item);
        }
      }
    }
    exportsByFile.set(path.resolve(file), names);
  }

  for (const file of jsFiles) {
    const src = readText(file);
    const rel = path.relative(REPO_ROOT, file);

    if (rel.startsWith('web/src/editor/') || rel.startsWith('web/src/storage/')) {
      assert.equal(src.includes('console.log('), false, `Forbidden console.log() in ${rel}`);
    }

    let m;
    while ((m = specRe.exec(src)) !== null) {
      const spec = m[1];
      assert.ok(spec.startsWith('.'), `${rel}: non-relative import "${spec}"`);
      const target = path.resolve(path.dirname(file), spec);
      assert.ok(fs.existsSync(target) && fs.statSync(target).isFile(), `${rel}: broken import "${spec}"`);
    }

    while ((m = namedImportRe.exec(src)) !== null) {
      const target = path.resolve(path.dirname(file), m[2]);
      const exported = exportsByFile.get(target);
      assert.ok(exported, `${rel}: missing export map for ${m[2]}`);
      for (const raw of m[1].split(',')) {
        const item = raw.trim();
        if (!item) continue;
        const sym = item.split(' as ')[0].trim();
        assert.ok(exported.has(sym), `${rel}: symbol "${sym}" not exported by ${m[2]}`);
      }
    }
  }

  // HTML local <link href> / <script src> checks
  for (const htmlFile of [INDEX_HTML_PATH, path.join(WEB_DIR, 'tests', 'index.html')]) {
    const src = readText(htmlFile);
    for (const m of src.matchAll(/(?:src|href)=["'](\.[^"']+)["']/g)) {
      const target = path.resolve(path.dirname(htmlFile), m[1]);
      assert.ok(fs.existsSync(target) && fs.statSync(target).isFile(), `${path.relative(REPO_ROOT, htmlFile)}: missing "${m[1]}"`);
    }
  }
});
