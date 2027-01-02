/**
 * Automated verification suite for Issue #323:
 * Full-bleed canvas behind translucent Liquid Glass floating chrome.
 *
 * Verifies:
 * 1. Full-bleed `.stage` (`position: fixed; inset: 0; z-index: 0`) sits behind every floating
 *    topbar capsule, left tool rail, right sidebar inspector, and far-right vertical tab dock.
 * 2. Pointer passthrough (`pointer-events: none` on `.topbar` and `.workspace`, `pointer-events: auto`
 *    on `.stage`, floating chrome capsules/panels, and narrow `.sidebar-backdrop`) so open margins
 *    stay directly drawable/pannable/zoomable.
 * 3. Liquid Glass design tokens & accessibility invariants (`-webkit-backdrop-filter`, `backdrop-filter`,
 *    vivid `saturate(...)`, specular inset rim shadows, shared title and actions capsule, and solid
 *    `@media (prefers-reduced-transparency: reduce)` fallback).
 * 4. `fitCanvasInViewport()` and `CanvasEngine` safe-inset framing keeps initial fit & `0` clear
 *    of floating chrome while zooming/panning expands canvas pixels directly behind every tab & panel.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createViewportState,
  fitCanvasInViewport,
  normalizeSafeInsets,
  screenToCanvas,
  canvasToScreen,
} from '../../web/src/canvas/coordinates.js';
import { CanvasEngine } from '../../web/src/canvas/engine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

function stripCssComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, '');
}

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

  function splitTopLevelSelectors(header) {
    const out = [];
    let parenDepth = 0;
    let start = 0;
    for (let k = 0; k < header.length; k += 1) {
      const ch = header[k];
      if (ch === '(') parenDepth += 1;
      else if (ch === ')') parenDepth = Math.max(0, parenDepth - 1);
      else if (ch === ',' && parenDepth === 0) {
        const part = header.slice(start, k).trim().replace(/\s+/g, ' ');
        if (part) out.push(part);
        start = k + 1;
      }
    }
    const tail = header.slice(start).trim().replace(/\s+/g, ' ');
    if (tail) out.push(tail);
    return out;
  }

  function walkBlock(src, mediaContext) {
    let i = 0;
    while (i < src.length) {
      while (i < src.length && /\s/.test(src[i])) i += 1;
      if (i >= src.length) break;
      const openBrace = src.indexOf('{', i);
      if (openBrace === -1) break;
      const header = src.slice(i, openBrace).trim();
      let depth = 0;
      let j = openBrace;
      for (; j < src.length; j += 1) {
        if (src[j] === '{') depth += 1;
        else if (src[j] === '}') {
          depth -= 1;
          if (depth === 0) break;
        }
      }
      assert.equal(depth, 0, `Unbalanced braces near "${header.slice(0, 50)}"`);
      const inner = src.slice(openBrace + 1, j);
      if (header.startsWith('@media')) {
        const cond = header.replace(/^@media\s+/, '').trim();
        walkBlock(inner, mediaContext ? `${mediaContext} and ${cond}` : cond);
      } else if (!header.startsWith('@')) {
        const declarations = parseDeclarations(inner);
        for (const cleanSel of splitTopLevelSelectors(header)) {
          rules.push({ media: mediaContext, selector: cleanSel, declarations });
        }
      }
      i = j + 1;
    }
  }

  walkBlock(css, null);
  return rules;
}

function getEffectiveDeclarations(allRules, selector, mediaFilter = null) {
  const merged = new Map();
  for (const r of allRules) {
    if (r.selector !== selector) continue;
    if (r.media !== mediaFilter) continue;
    for (const [prop, values] of r.declarations.entries()) {
      merged.set(prop, values[values.length - 1]);
    }
  }
  return merged;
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
    createPattern: () => ({}),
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

function createHeadlessCanvas(width, height) {
  const canvas = {
    width,
    height,
    style: {},
    clientWidth: width,
    clientHeight: height,
    addEventListener() {},
    removeEventListener() {},
    getBoundingClientRect() {
      return { left: 0, top: 0, width, height, right: width, bottom: height };
    },
    getContext(kind) {
      if (kind !== '2d') return null;
      if (!this._ctx) this._ctx = createFake2dContext(this);
      return this._ctx;
    },
  };
  return canvas;
}

test('CSS full-bleed stage sits at z-index 0 behind all floating Liquid Glass chrome with pointer passthrough', () => {
  const rules = parseCssRules(readText(STYLES_CSS_PATH));
  const base = (sel) => getEffectiveDeclarations(rules, sel, null);

  // .app-shell creates the backdrop/stacking root
  const appShell = base('.app-shell');
  assert.equal(appShell.get('position'), 'relative');
  assert.equal(appShell.get('isolation'), 'isolate');

  // .stage fills the entire viewport behind all floating chrome
  const stage = base('.stage');
  assert.equal(stage.get('position'), 'fixed');
  assert.equal(stage.get('inset'), '0');
  assert.equal(Number(stage.get('z-index')), 0);
  assert.equal(stage.get('pointer-events'), 'auto');

  // Structural overlay wrappers pass pointer events through empty gaps to the canvas
  assert.equal(base('.topbar').get('pointer-events'), 'none');
  assert.equal(base('.workspace').get('pointer-events'), 'none');
  assert.equal(base('.workspace').get('overflow'), 'visible');

  // .tool-rail stays left and pushes right chrome (.sidebar + .studio-dock-rail) flush right
  const toolRail = base('.tool-rail');
  assert.equal(toolRail.get('margin-right'), 'auto');

  // All interactive floating chrome paints above .stage (z-index > 0) and accepts pointer events
  const zTopbar = Number(base('.topbar').get('z-index'));
  const zRail = Number(toolRail.get('z-index'));
  const zSidebar = Number(base('.sidebar').get('z-index'));
  const zDock = Number(base('.studio-dock-rail').get('z-index'));
  assert.ok(zTopbar > 0, `Expected .topbar z-index > 0, got ${zTopbar}`);
  assert.ok(zRail > 0, `Expected .tool-rail z-index > 0, got ${zRail}`);
  assert.ok(zSidebar > 0, `Expected .sidebar z-index > 0, got ${zSidebar}`);
  assert.ok(zDock > zSidebar, `Expected .studio-dock-rail z-index (${zDock}) > .sidebar (${zSidebar})`);

  for (const sel of [
    '.topbar-pill',
    '.topbar-transform-actions',
    '.tool-rail',
    '.tool-flyout',
    '.sidebar',
    '.studio-dock-rail',
  ]) {
    const decls = base(sel);
    assert.equal(decls.get('pointer-events'), 'auto', `${sel} must accept pointer events`);
    assert.equal(decls.get('background'), 'var(--studio-glass)', `${sel} uses Liquid Glass fill`);
    assert.equal(decls.get('backdrop-filter'), 'var(--studio-blur)', `${sel} applies backdrop-filter`);
    assert.equal(
      decls.get('-webkit-backdrop-filter'),
      'var(--studio-blur)',
      `${sel} applies Safari -webkit-backdrop-filter`
    );
    assert.equal(
      decls.get('border'),
      '1px solid var(--studio-glass-border)',
      `${sel} applies Liquid Glass specular rim border`
    );
  }

  // Only the smallest modal drawer blocks the canvas. At 768 and 900px gaps stay interactive.
  assert.equal(base('.sidebar-backdrop').get('display'), 'none');
  const compactBackdrop = getEffectiveDeclarations(rules, '.sidebar-backdrop', '(max-width: 960px)');
  assert.equal(compactBackdrop.has('display'), false);
  const narrowBackdrop = getEffectiveDeclarations(rules, '.sidebar-backdrop', '(max-width: 719px)');
  assert.equal(narrowBackdrop.get('display'), 'block');
  assert.equal(narrowBackdrop.get('pointer-events'), 'auto');

  // Zoom indicator clears the floating topbar pills cleanly
  const zoomIndicator = base('.zoom-indicator');
  assert.match(zoomIndicator.get('top') || '', /var\(--topbar-height\)/);
  assert.ok(Number(zoomIndicator.get('z-index')) > 0);
});

test('Toolbars and the active panel center independently on their respective axes (#325, #347)', () => {
  const html = readText(INDEX_HTML_PATH);
  const rules = parseCssRules(readText(STYLES_CSS_PATH));
  const base = (sel) => getEffectiveDeclarations(rules, sel, null);

  // HTML structure: .topbar-stack wraps unified .topbar-pill containing .topbar-actions + divider + .topbar-utilities
  const stackMatch = html.match(/<div\s+class="topbar-stack">([\s\S]*?)<\/header>/);
  assert.ok(stackMatch, 'web/index.html must wrap topbar controls in .topbar-stack');
  const stackHtml = stackMatch[1];
  const pillPos = stackHtml.indexOf('class="topbar-group topbar-pill"');
  const actionsPos = stackHtml.indexOf('class="topbar-group topbar-actions"');
  const utilitiesPos = stackHtml.indexOf('class="topbar-group topbar-utilities"');
  const transformPos = stackHtml.indexOf('id="topbar-transform-actions"');
  assert.ok(pillPos !== -1, 'Unified .topbar-pill must exist inside .topbar-stack');
  assert.ok(actionsPos > pillPos && utilitiesPos > actionsPos, '.topbar-actions and .topbar-utilities sit side by side inside .topbar-pill');
  assert.ok(
    stackHtml.slice(actionsPos, utilitiesPos).includes('class="btn-divider"'),
    'A subtle divider separates Undo/Redo from preview/status controls inside the unified pill'
  );
  assert.ok(transformPos > utilitiesPos, '#topbar-transform-actions stays inside .topbar-stack');

  // The title and controls share a surface between two equal, bounded tracks.
  const titlePos = stackHtml.indexOf('id="active-project-name"');
  assert.ok(titlePos > pillPos && titlePos < actionsPos);
  assert.equal(base('.topbar-brand').has('backdrop-filter'), false);
  const topbar = base('.topbar');
  assert.equal(topbar.get('position'), 'absolute');
  assert.equal(topbar.get('top'), '0');
  assert.equal(topbar.get('left'), '0');
  assert.equal(topbar.get('right'), '0');
  assert.equal(topbar.get('--left-clearance'), 'calc(var(--tool-rail-width) + var(--studio-inset))');
  assert.equal(
    topbar.get('--right-clearance'),
    'calc(var(--sidebar-width) + var(--studio-dock-width) + 2 * var(--studio-inset))'
  );
  assert.equal(
    base('.app-shell.is-sidebar-collapsed .topbar').get('--right-clearance'),
    'calc(var(--studio-dock-width) + var(--studio-inset))'
  );
  assert.equal(topbar.get('grid-template-columns'),
    'minmax(var(--left-clearance), 1fr) minmax(0, max-content) minmax(var(--right-clearance), 1fr)');
  assert.equal(topbar.get('padding'), 'var(--studio-inset) var(--studio-inset) 0');
  assert.equal(getEffectiveDeclarations(rules, '.topbar', '(max-width: 960px)').has('--right-clearance'), false);
  assert.equal(
    getEffectiveDeclarations(rules, '.topbar', '(max-width: 820px)').get('--right-clearance'),
    'calc(var(--studio-dock-width) + var(--studio-inset))'
  );
  assert.equal(getEffectiveDeclarations(rules, '.topbar', '(max-width: 719px)').get('--right-clearance'), '0px');
  assert.equal(
    getEffectiveDeclarations(rules, '.app-shell.is-sidebar-collapsed .topbar', '(max-width: 719px)').get('--right-clearance'),
    '0px'
  );

  const topbarStack = base('.topbar-stack');
  assert.equal(topbarStack.get('grid-column'), '2');
  assert.equal(topbarStack.get('align-items'), 'center');
  assert.equal(topbarStack.get('flex-direction'), 'column');
  assert.equal(topbarStack.get('pointer-events'), 'none');

  for (const innerSel of ['.topbar-actions', '.topbar-utilities']) {
    const inner = base(innerSel);
    assert.equal(inner.get('background'), 'transparent', `${innerSel} must stay seamless inside .topbar-pill`);
    assert.equal(inner.get('border'), '0', `${innerSel} must not draw a nested pill border`);
    assert.equal(inner.get('margin-left'), '0', `${innerSel} must not push away from its sibling group`);
  }

  // Right sidebar sits beside the standalone vertical far-right studio dock rail.
  const sidebar = base('.sidebar');
  assert.equal(sidebar.get('align-self'), 'center');
  assert.equal(sidebar.get('margin-block'), 'var(--studio-inset)');
  assert.equal(sidebar.get('max-height'), 'calc(100% - 2 * var(--studio-inset))');
  assert.equal(sidebar.get('overflow-y'), 'auto');
  assert.equal(sidebar.get('width'), 'var(--sidebar-width)');

  const dockRail = base('.studio-dock-rail');
  assert.equal(dockRail.get('flex-direction'), 'column');
  assert.equal(dockRail.get('align-self'), 'center');
  assert.equal(dockRail.get('flex-shrink'), '0');
  assert.equal(dockRail.get('width'), 'var(--studio-dock-width)');
  assert.equal(dockRail.get('margin-block'), sidebar.get('margin-block'));
  assert.equal(dockRail.get('max-height'), sidebar.get('max-height'));
  assert.equal(dockRail.has('margin-top'), false);
  assert.equal(dockRail.has('margin-bottom'), false);
  assert.equal(dockRail.get('margin-right'), 'var(--studio-inset)');
  assert.equal(dockRail.get('border-radius'), '22px');
  assert.equal(dockRail.get('overflow-y'), 'auto');

  // HTML places #inspector-sidebar directly before far-right #studio-dock-rail with left-facing tooltips
  assert.equal(html.includes('class="studio-inspector"'), false, '.studio-inspector wrapper must be removed');
  assert.match(html, /<\/aside>\s*<nav id="studio-dock-rail" class="studio-dock-rail"/);
  const dockBlock = html.match(/<nav id="studio-dock-rail"[\s\S]*?<\/nav>/)?.[0] || '';
  const placements = [...dockBlock.matchAll(/data-tooltip-placement="([^"]+)"/g)].map((m) => m[1]);
  assert.deepEqual(placements, ['left', 'left', 'left', 'left', 'left']);

  const toolRail = base('.tool-rail');
  assert.equal(toolRail.get('align-self'), 'center');
  assert.equal(toolRail.get('margin-block'), sidebar.get('margin-block'));
  assert.equal(toolRail.get('max-height'), sidebar.get('max-height'));
});

test('Liquid Glass tokens define vivid blur, specular rim highlights, and solid reduced-transparency fallback', () => {
  const rules = parseCssRules(readText(STYLES_CSS_PATH));
  const appShell = getEffectiveDeclarations(rules, '.app-shell', null);

  const blur = appShell.get('--studio-blur') || '';
  assert.match(blur, /blur\(\d+px\)/, '--studio-blur must apply Gaussian blur');
  assert.match(blur, /saturate\(\d+%\)/, '--studio-blur must boost backdrop saturation for Liquid Glass');

  const glass = appShell.get('--studio-glass') || '';
  assert.match(glass, /linear-gradient\(/, '--studio-glass must use layered translucent sheen');
  assert.match(glass, /radial-gradient\(/, '--studio-glass must include subtle top specular sheen');

  const shadow = appShell.get('--studio-shadow') || '';
  assert.match(shadow, /inset\s+0\s+1px\s+(?:0(?:\.\d+px)?)\b/, '--studio-shadow must include top specular inner rim');

  const pillShadow = appShell.get('--studio-pill-shadow') || '';
  assert.match(pillShadow, /inset\s+0\s+1px\s+(?:0(?:\.\d+px)?)\b/, '--studio-pill-shadow must include top specular inner rim');

  const reduced = getEffectiveDeclarations(rules, '.app-shell', '(prefers-reduced-transparency: reduce)');
  assert.equal(reduced.get('--studio-blur'), 'none');
  assert.match(reduced.get('--studio-glass') || '', /^#[0-9a-f]{6}$/i);
  assert.match(reduced.get('--studio-drawer') || '', /^#[0-9a-f]{6}$/i);
  assert.match(reduced.get('--studio-glass-border') || '', /^#[0-9a-f]{6}$/i);
});

test('fitCanvasInViewport centers inside safe insets on initial fit and expands full-bleed behind chrome when zoomed', () => {
  const safeInsets = { top: 56, right: 352, bottom: 0, left: 60 };

  // 1. Default behavior without safeInsets stays unchanged
  const legacy = createViewportState({
    canvasWidth: 512,
    canvasHeight: 512,
    viewportWidth: 1440,
    viewportHeight: 900,
    dpr: 2,
  });
  const legacyW = legacy.canvasWidth * legacy.zoom;
  const legacyH = legacy.canvasHeight * legacy.zoom;
  assert.ok(Math.abs(legacy.panX - (1440 - legacyW) / 2) < 1e-6);
  assert.ok(Math.abs(legacy.panY - (900 - legacyH) / 2) < 1e-6);

  // 2. With safeInsets, initial fit centers strictly inside unobstructed clear zone
  const fitted = createViewportState({
    canvasWidth: 512,
    canvasHeight: 512,
    viewportWidth: 1440,
    viewportHeight: 900,
    dpr: 2,
    safeInsets,
  });
  const fitW = fitted.canvasWidth * fitted.zoom;
  const fitH = fitted.canvasHeight * fitted.zoom;
  assert.ok(fitted.panX >= safeInsets.left + 32 - 1e-6, 'Initial fit clears left tool rail');
  assert.ok(
    fitted.panX + fitW <= 1440 - safeInsets.right - 32 + 1e-6,
    'Initial fit clears right sidebar and studio dock rail'
  );
  assert.ok(fitted.panY >= safeInsets.top + 32 - 1e-6, 'Initial fit clears floating topbar');
  assert.ok(fitted.panY + fitH <= 900 - 32 + 1e-6, 'Initial fit clears bottom viewport edge');

  const safeCenterX = safeInsets.left + (1440 - safeInsets.left - safeInsets.right) / 2;
  const safeCenterY = safeInsets.top + (900 - safeInsets.top - safeInsets.bottom) / 2;
  assert.ok(Math.abs(fitted.panX + fitW / 2 - safeCenterX) < 1e-6, 'Canvas centered horizontally in safe zone');
  assert.ok(Math.abs(fitted.panY + fitH / 2 - safeCenterY) < 1e-6, 'Canvas centered vertically in safe zone');

  // 3. Degenerate oversized insets safely fall back to full viewport without NaN or zero zoom
  const fallback = fitCanvasInViewport(
    { canvasWidth: 512, canvasHeight: 512, viewportWidth: 400, viewportHeight: 300, dpr: 1, zoom: 1, panX: 0, panY: 0 },
    { safeInsets: { top: 200, right: 200, bottom: 200, left: 200 } }
  );
  assert.ok(Number.isFinite(fallback.zoom) && fallback.zoom > 0);
  assert.ok(Number.isFinite(fallback.panX) && Number.isFinite(fallback.panY));

  assert.deepEqual(normalizeSafeInsets(null), { top: 0, right: 0, bottom: 0, left: 0 });
  assert.deepEqual(normalizeSafeInsets({ top: -10, right: NaN, left: 48 }), {
    top: 0,
    right: 0,
    bottom: 0,
    left: 48,
  });
});

test('CanvasEngine full-bleed viewport frames inside safe insets and extends seamlessly behind chrome on zoom-in', () => {
  const savedDoc = globalThis.document;
  const savedImageData = globalThis.ImageData;
  const savedRaf = globalThis.requestAnimationFrame;
  const savedCancelRaf = globalThis.cancelAnimationFrame;

  globalThis.document = {
    hidden: false,
    addEventListener() {},
    removeEventListener() {},
    createElement(tag) {
      if (tag === 'canvas') return createHeadlessCanvas(512, 512);
      return {};
    },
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
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};

  const safeInsets = { top: 56, right: 352, bottom: 0, left: 60 };
  const displayCanvas = createHeadlessCanvas(1440, 900);
  const viewportElement = createHeadlessCanvas(1440, 900);

  const engine = new CanvasEngine({
    displayCanvas,
    viewportElement,
    width: 512,
    height: 512,
    dprProvider: () => 2,
    safeInsetsProvider: () => safeInsets,
  });

  try {
    // Full-bleed display backing store spans entire 1440x900 @ 2x DPR
    assert.equal(engine.viewport.viewportWidth, 1440);
    assert.equal(engine.viewport.viewportHeight, 900);
    assert.equal(displayCanvas.width, 2880);
    assert.equal(displayCanvas.height, 1800);

    // Initial fit clears all floating Liquid Glass chrome
    const initVp = engine.viewport;
    assert.ok(initVp.panX >= safeInsets.left + 32 - 1e-6);
    assert.ok(initVp.panX + 512 * initVp.zoom <= 1440 - safeInsets.right - 32 + 1e-6);
    assert.ok(initVp.panY >= safeInsets.top + 32 - 1e-6);

    // Zoom in to fill screen -> canvas extends behind topbar, left rail, right sidebar & dock tabs!
    engine.setZoom(3.5);
    const zoomed = engine.viewport;
    assert.ok(zoomed.panX < safeInsets.left, 'Zoomed canvas extends behind left tool rail');
    assert.ok(
      zoomed.panX + 512 * zoomed.zoom > 1440 - safeInsets.right,
      'Zoomed canvas extends behind right sidebar and studio dock tabs'
    );
    assert.ok(zoomed.panY < safeInsets.top, 'Zoomed canvas extends behind floating topbar');
    assert.ok(zoomed.panY + 512 * zoomed.zoom > 900, 'Zoomed canvas extends to bottom edge');

    // Screen <-> canvas coordinate round-trip stays exact even under chrome regions (e.g. clientX=1380 behind dock)
    const rect = displayCanvas.getBoundingClientRect();
    for (const [cx, cy] of [
      [24, 24],
      [720, 450],
      [1390, 220],
    ]) {
      const mapped = screenToCanvas(cx, cy, rect, zoomed);
      const back = canvasToScreen(mapped.x, mapped.y, rect, zoomed);
      assert.ok(Math.abs(back.clientX - cx) < 1e-6);
      assert.ok(Math.abs(back.clientY - cy) < 1e-6);
    }

    // fitToViewport() returns cleanly to the unobstructed safe center
    engine.fitToViewport();
    assert.ok(Math.abs(engine.viewport.zoom - initVp.zoom) < 1e-6);
    assert.ok(Math.abs(engine.viewport.panX - initVp.panX) < 1e-6);
    assert.ok(Math.abs(engine.viewport.panY - initVp.panY) < 1e-6);
  } finally {
    engine.destroy();
    if (savedDoc === undefined) delete globalThis.document;
    else globalThis.document = savedDoc;
    if (savedImageData === undefined) delete globalThis.ImageData;
    else globalThis.ImageData = savedImageData;
    if (savedRaf === undefined) delete globalThis.requestAnimationFrame;
    else globalThis.requestAnimationFrame = savedRaf;
    if (savedCancelRaf === undefined) delete globalThis.cancelAnimationFrame;
    else globalThis.cancelAnimationFrame = savedCancelRaf;
  }
});

test('Fit clears topbar only for top inset and accounts for sidebar or far-right vertical dock on right (#323, #325, #331)', () => {
  const original = globalThis.window;
  const rect = (left, top, width, height) => ({
    left,
    top,
    width,
    height,
    right: left + width,
    bottom: top + height,
  });
  const elements = {
    '.topbar': { getBoundingClientRect: () => rect(0, 0, 768, 45) },
    '.tool-rail': { getBoundingClientRect: () => rect(7, 105, 44, 390) },
    '.sidebar': { getBoundingClientRect: () => rect(464, 52, 252, 540) },
    '.studio-dock-rail': { getBoundingClientRect: () => rect(723, 105, 38, 168) },
  };
  const viewportElement = {
    getBoundingClientRect: () => rect(0, 0, 768, 600),
    ownerDocument: { querySelector: (selector) => elements[selector] },
  };
  try {
    globalThis.window = { getComputedStyle: (element) => element };
    for (const [display, boundary] of [['flex', 464], ['none', 723]]) {
      elements['.sidebar'].display = display;
      const safeInsets = CanvasEngine.prototype._measureChromeSafeInsets.call({ viewportElement });
      assert.equal(safeInsets.right, 768 - boundary);
      assert.equal(
        safeInsets.top,
        45,
        'Vertical right-edge .studio-dock-rail bottom (273px) must never inflate top safe inset'
      );
      assert.equal(safeInsets.left, 51);
      const view = createViewportState({
        canvasWidth: 1024, canvasHeight: 1024, viewportWidth: 768, viewportHeight: 600, dpr: 2, safeInsets,
      });
      const width = view.canvasWidth * view.zoom;
      assert.ok(view.panX + width < boundary);
      assert.ok(Math.abs(view.panX + width / 2 - (51 + boundary) / 2) < 1e-6);
    }
  } finally {
    if (original === undefined) delete globalThis.window;
    else globalThis.window = original;
  }
});
