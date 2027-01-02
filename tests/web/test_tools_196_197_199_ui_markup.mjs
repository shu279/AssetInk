/**
 * DOM & CSS contract verification suite for Shape (#196), Blur (#197), and Liquify (#199)
 * UI markup across web/index.html and web/styles.css.
 *
 * Enforces:
 * 1. .tool-rail contains #tool-shape (U), #tool-blur (R), and #tool-liquify (W)
 *    with SVG icons, English aria-label, and required data-tooltip-* attributes.
 * 2. Strict Issue #196 requirement: Zero permanent shape, blur, or liquify controls
 *    exist inside <header class="topbar">.
 * 3. #shape-tool-options, #blur-tool-options, and #liquify-tool-options live inside
 *    #brush-panel and initialize with .is-hidden.
 * 4. #shape-stroke-options starts with .is-hidden because default paint mode
 *    #shape-mode-fill has aria-pressed="true". Shape type defaults to Rect.
 * 5. Exact input IDs, types, and min/max/value bounds exist for:
 *    - Shape Stroke Width (1..64, default 4)
 *    - Shape Stroke Color (color input, default #1f2937)
 *    - Blur Strength (5..100, default 35; size shares Palette Brush Size #335)
 *    - Liquify Strength (5..100, default 60; size shares Palette Brush Size #335)
 * 6. web/styles.css defines .tool-options-section, .tool-sub-options, .segmented-group,
 *    .segmented-btn, .color-swatch-input, and ensures .tool-rail is scrollable
 *    (overflow-y: auto) on compact viewports.
 * 7. Zero Japanese / CJK characters appear in any new labels, titles, or tooltips.
 *
 * Run with: node --test tests/web/test_tools_196_197_199_ui_markup.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const INDEX_HTML_PATH = path.join(REPO_ROOT, 'web', 'index.html');
const STYLES_CSS_PATH = path.join(REPO_ROOT, 'web', 'styles.css');

// Matches CJK punctuation, Hiragana, Katakana, CJK Unified Ideographs, and Fullwidth/Halfwidth forms.
const JAPANESE_RE = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

/**
 * Lightweight attribute extractor for HTML element tags.
 */
function parseAttributes(tagHtml) {
  const attrs = {};
  const attrRe = /([a-zA-Z0-9:-]+)(?:="([^"]*)")?/g;
  let match;
  while ((match = attrRe.exec(tagHtml)) !== null) {
    if (match[1] === '/') continue;
    attrs[match[1]] = match[2] !== undefined ? match[2] : '';
  }
  return attrs;
}

/**
 * Extract an opening tag and its inner HTML block by ID.
 */
function extractElementById(html, id) {
  const idAttr = `id="${id}"`;
  const idIdx = html.indexOf(idAttr);
  if (idIdx === -1) return null;

  const tagStart = html.lastIndexOf('<', idIdx);
  const tagEnd = html.indexOf('>', idIdx);
  if (tagStart === -1 || tagEnd === -1) return null;

  const openTag = html.slice(tagStart, tagEnd + 1);
  const tagNameMatch = openTag.match(/^<([a-zA-Z0-9-]+)/);
  if (!tagNameMatch) return null;
  const tagName = tagNameMatch[1].toLowerCase();

  const isSelfClosing = openTag.endsWith('/>') || ['input', 'img', 'br', 'hr', 'meta', 'link'].includes(tagName);
  if (isSelfClosing) {
    return {
      id,
      tagName,
      openTag,
      innerHtml: '',
      fullHtml: openTag,
      attrs: parseAttributes(openTag),
    };
  }

  // Find matching closing tag handling nesting
  const closeTag = `</${tagName}>`;
  const openTagPrefix = `<${tagName}`;
  let depth = 1;
  let searchIdx = tagEnd + 1;

  while (depth > 0 && searchIdx < html.length) {
    const nextOpen = html.indexOf(openTagPrefix, searchIdx);
    const nextClose = html.indexOf(closeTag, searchIdx);

    if (nextClose === -1) break;

    if (nextOpen !== -1 && nextOpen < nextClose) {
      depth += 1;
      searchIdx = nextOpen + openTagPrefix.length;
    } else {
      depth -= 1;
      if (depth === 0) {
        const innerHtml = html.slice(tagEnd + 1, nextClose);
        const fullHtml = html.slice(tagStart, nextClose + closeTag.length);
        return {
          id,
          tagName,
          openTag,
          innerHtml,
          fullHtml,
          attrs: parseAttributes(openTag),
        };
      }
      searchIdx = nextClose + closeTag.length;
    }
  }

  return {
    id,
    tagName,
    openTag,
    innerHtml: '',
    fullHtml: openTag,
    attrs: parseAttributes(openTag),
  };
}

test('Tool rail contains Shape, Blur, and Liquify buttons with valid tool attributes, shortcuts, and SVG icons', () => {
  const html = readText(INDEX_HTML_PATH);

  // Extract .tool-rail section
  const toolRailMatch = html.match(/<aside\s+class="[^"]*\btool-rail\b[^"]*"[^>]*>([\s\S]*?)<\/aside>/i);
  assert.ok(toolRailMatch, '<aside class="tool-rail"> must exist in web/index.html');
  const toolRailHtml = toolRailMatch[1];

  const tools = [
    {
      id: 'tool-shape',
      dataTool: 'shape',
      shortcut: 'U',
      ariaLabel: 'Shape (U)',
      title: 'Shape',
      descSubstring: 'Rectangle, Ellipse, or Polygon',
    },
    {
      id: 'tool-blur',
      dataTool: 'blur',
      shortcut: 'R',
      ariaLabel: 'Blur (R)',
      title: 'Blur',
      descSubstring: 'Soften only the traced area',
    },
    {
      id: 'tool-liquify',
      dataTool: 'liquify',
      shortcut: 'W',
      ariaLabel: 'Liquify (W)',
      title: 'Liquify',
      descSubstring: 'Push and pull silhouettes',
    },
  ];

  for (const tool of tools) {
    assert.ok(
      toolRailHtml.includes(`id="${tool.id}"`),
      `#${tool.id} must be placed inside <aside class="tool-rail">`
    );

    const btn = extractElementById(toolRailHtml, tool.id);
    assert.ok(btn, `Failed to parse button #${tool.id}`);
    assert.equal(btn.tagName, 'button', `#${tool.id} must be a <button> tag`);

    const classes = (btn.attrs.class || '').split(/\s+/);
    assert.ok(classes.includes('tool-btn'), `#${tool.id} must carry .tool-btn class`);
    assert.equal(btn.attrs.type, 'button', `#${tool.id} must have type="button"`);
    assert.equal(btn.attrs['data-tool'], tool.dataTool, `#${tool.id} must have data-tool="${tool.dataTool}"`);
    assert.equal(btn.attrs['aria-label'], tool.ariaLabel, `#${tool.id} must have aria-label="${tool.ariaLabel}"`);
    assert.equal(btn.attrs['data-tooltip-title'], tool.title, `#${tool.id} must have data-tooltip-title="${tool.title}"`);
    assert.ok(
      (btn.attrs['data-tooltip-desc'] || '').includes(tool.descSubstring),
      `#${tool.id} data-tooltip-desc must describe functionality containing "${tool.descSubstring}"`
    );
    assert.equal(
      btn.attrs['data-tooltip-shortcut'],
      tool.shortcut,
      `#${tool.id} must have data-tooltip-shortcut="${tool.shortcut}"`
    );
    assert.equal(
      btn.attrs['data-tooltip-placement'],
      'right',
      `#${tool.id} must have data-tooltip-placement="right"`
    );

    // SVG icon verification
    const hasSvg = /<svg\b[^>]*>[\s\S]*?<\/svg>/i.test(btn.innerHtml);
    assert.ok(hasSvg, `#${tool.id} must contain an inline SVG icon element`);
  }

  // Liquify (#333) uses the pointing-finger-pushing-curve SVG (2 paths: warped curve + closed hand), not 3 wave lines
  const liquifyBtn = extractElementById(toolRailHtml, 'tool-liquify');
  const liquifyPaths = [...liquifyBtn.innerHtml.matchAll(/<path\b[^>]*\bd="([^"]+)"/gi)].map((m) => m[1]);
  assert.equal(liquifyPaths.length, 2, '#tool-liquify icon must consist of 2 paths (warped curve + pushing hand)');
  assert.ok(
    liquifyPaths.some((d) => /Z$/i.test(d.trim())),
    '#tool-liquify icon must include a closed pointing-hand silhouette path'
  );
  assert.ok(
    liquifyPaths.some((d) => !/Z$/i.test(d.trim())),
    '#tool-liquify icon must include an open warped-curve path'
  );

  // Move / Transform (#333) sits directly above #tool-rail-ext-slot (Rectangular Marquee / Lasso), grouped below a divider
  const liquifyIdx = toolRailHtml.indexOf('id="tool-liquify"');
  const dividerIdx = toolRailHtml.indexOf('class="tool-rail-divider"');
  const moveIdx = toolRailHtml.indexOf('id="tool-move"');
  const extSlotIdx = toolRailHtml.indexOf('id="tool-rail-ext-slot"');
  assert.ok(
    liquifyIdx > 0 && dividerIdx > liquifyIdx && moveIdx > dividerIdx && extSlotIdx > moveIdx,
    'Tool rail order must place .tool-rail-divider after #tool-liquify, then #tool-move directly above #tool-rail-ext-slot'
  );
});

test('Zero permanent Shape, Blur, or Liquify controls exist inside <header class="topbar"> (strict Issue #196 requirement)', () => {
  const html = readText(INDEX_HTML_PATH);

  const topbarMatch = html.match(/<header\s+class="[^"]*\btopbar\b[^"]*"[^>]*>([\s\S]*?)<\/header>/i);
  assert.ok(topbarMatch, '<header class="topbar"> must exist in web/index.html');
  const topbarHtml = topbarMatch[1];

  // Must not have tool-shape, tool-blur, tool-liquify or any shape/blur/liquify option controls
  assert.equal(topbarHtml.includes('shape'), false, 'Top action bar must contain zero references to shape');
  assert.equal(topbarHtml.includes('blur'), false, 'Top action bar must contain zero references to blur');
  assert.equal(topbarHtml.includes('liquify'), false, 'Top action bar must contain zero references to liquify');
  assert.equal(
    /id="[^"]*(?:shape|blur|liquify)[^"]*"/i.test(topbarHtml),
    false,
    'Top action bar must not contain any shape, blur, or liquify element IDs'
  );
});

test('#shape-tool-options, #fill-tool-options, #size-tool-options, #blur-tool-options, and #liquify-tool-options live inside #brush-panel with exact initial visibility and order', () => {
  const html = readText(INDEX_HTML_PATH);

  const brushPanel = extractElementById(html, 'brush-panel');
  assert.ok(brushPanel, '#brush-panel must exist in web/index.html');
  assert.equal(brushPanel.tagName, 'section', '#brush-panel must be a <section>');

  const hiddenSectionIds = [
    'shape-tool-options',
    'fill-tool-options',
    'blur-tool-options',
    'liquify-tool-options',
  ];

  for (const id of hiddenSectionIds) {
    assert.ok(
      brushPanel.innerHtml.includes(`id="${id}"`),
      `#${id} must be placed inside #brush-panel`
    );

    const section = extractElementById(brushPanel.innerHtml, id);
    assert.ok(section, `Failed to parse #${id} inside #brush-panel`);
    const classes = (section.attrs.class || '').split(/\s+/);
    assert.ok(
      classes.includes('tool-options-section'),
      `#${id} must carry .tool-options-section class`
    );
    assert.ok(
      classes.includes('control-divider-top'),
      `#${id} must carry .control-divider-top class`
    );
    assert.ok(
      classes.includes('is-hidden'),
      `#${id} must start with .is-hidden class by default`
    );
  }

  // #size-tool-options lives inside #brush-panel right above #blur-tool-options and starts visible for default Brush tool
  const sizeSection = extractElementById(brushPanel.innerHtml, 'size-tool-options');
  assert.ok(sizeSection, '#size-tool-options must be placed inside #brush-panel');
  const sizeClasses = (sizeSection.attrs.class || '').split(/\s+/);
  assert.ok(
    sizeClasses.includes('tool-options-section'),
    '#size-tool-options must carry .tool-options-section class'
  );
  assert.ok(
    sizeClasses.includes('control-divider-top'),
    '#size-tool-options must carry .control-divider-top class'
  );
  assert.equal(
    sizeClasses.includes('is-hidden'),
    false,
    '#size-tool-options must start visible because default active tool is Brush'
  );

  const sizeIdx = brushPanel.innerHtml.indexOf('id="size-tool-options"');
  const blurIdx = brushPanel.innerHtml.indexOf('id="blur-tool-options"');
  const liquifyIdx = brushPanel.innerHtml.indexOf('id="liquify-tool-options"');
  assert.ok(sizeIdx >= 0 && blurIdx > sizeIdx && liquifyIdx > blurIdx, '#size-tool-options must precede #blur-tool-options and #liquify-tool-options');

  // Fill Tolerance label carries its tooltip metadata matching the previous palettePanel tooltip
  const fillSection = extractElementById(brushPanel.innerHtml, 'fill-tool-options');
  assert.match(
    fillSection.innerHtml,
    /<label\b[^>]*for="input-fill-tolerance"[^>]*data-tooltip-title="Fill Tolerance"[^>]*data-tooltip-desc="Color and alpha similarity range \(0–255\) for Paint Bucket fills"[^>]*data-tooltip-placement="left"[^>]*>\s*Fill Tolerance\s*<\/label>/
  );
});

test('#shape-type-flyout houses icon buttons for Rect/Ellipse/Polygon beside .tool-rail, and #shape-tool-options initializes with Fill active and #shape-stroke-options .is-hidden', () => {
  const html = readText(INDEX_HTML_PATH);

  // #tool-shape advertises popup controls for #shape-type-flyout
  const toolShape = extractElementById(html, 'tool-shape');
  assert.ok(toolShape, '#tool-shape must exist');
  assert.equal(toolShape.attrs['aria-haspopup'], 'true');
  assert.equal(toolShape.attrs['aria-expanded'], 'false');
  assert.equal(toolShape.attrs['aria-controls'], 'shape-type-flyout');

  // #shape-type-flyout sits outside .tool-rail, starts hidden, and contains icon buttons for Rect, Ellipse, Polygon
  const flyout = extractElementById(html, 'shape-type-flyout');
  assert.ok(flyout, '#shape-type-flyout must exist in web/index.html');
  const flyoutClasses = (flyout.attrs.class || '').split(/\s+/);
  assert.ok(flyoutClasses.includes('tool-flyout'), '#shape-type-flyout must carry .tool-flyout class');
  assert.ok(flyoutClasses.includes('is-hidden'), '#shape-type-flyout must start with .is-hidden');

  const toolRailMatch = html.match(/<aside\s+class="[^"]*\btool-rail\b[^"]*"[^>]*>([\s\S]*?)<\/aside>/i);
  assert.equal(
    toolRailMatch[1].includes('id="shape-type-flyout"'),
    false,
    '#shape-type-flyout must sit outside overflow-x:hidden .tool-rail so it is never clipped'
  );

  for (const [id, type, pressed, title] of [
    ['shape-type-rect', 'rect', 'true', 'Rectangle'],
    ['shape-type-ellipse', 'ellipse', 'false', 'Ellipse'],
    ['shape-type-polygon', 'polygon', 'false', 'Polygon'],
  ]) {
    const btn = extractElementById(flyout.innerHtml, id);
    assert.ok(btn, `#${id} must exist inside #shape-type-flyout`);
    assert.equal(btn.attrs['data-shape-type'], type);
    assert.equal(btn.attrs['aria-pressed'], pressed);
    assert.equal(btn.attrs['data-tooltip-title'], title);
    assert.ok(/<svg\b[^>]*>[\s\S]*?<\/svg>/i.test(btn.innerHtml), `#${id} must render an inline SVG icon`);
  }

  // #shape-tool-options in Palette omits duplicate Shape type buttons and keeps Paint Mode + Stroke options
  const shapeSection = extractElementById(html, 'shape-tool-options');
  assert.ok(shapeSection, '#shape-tool-options must exist in web/index.html');
  assert.equal(extractElementById(shapeSection.innerHtml, 'shape-type-rect'), null);
  assert.equal(extractElementById(shapeSection.innerHtml, 'shape-type-ellipse'), null);
  assert.equal(extractElementById(shapeSection.innerHtml, 'shape-type-polygon'), null);

  // Paint Modes: Fill, Fill + Stroke, Stroke
  const fillBtn = extractElementById(shapeSection.innerHtml, 'shape-mode-fill');
  assert.ok(fillBtn, '#shape-mode-fill must exist');
  assert.equal(fillBtn.attrs['data-shape-mode'], 'fill');
  assert.equal(fillBtn.attrs['aria-pressed'], 'true', '#shape-mode-fill must start active (aria-pressed="true")');

  const fillStrokeBtn = extractElementById(shapeSection.innerHtml, 'shape-mode-fill-stroke');
  assert.ok(fillStrokeBtn, '#shape-mode-fill-stroke must exist');
  assert.equal(fillStrokeBtn.attrs['data-shape-mode'], 'fill_stroke');
  assert.equal(fillStrokeBtn.attrs['aria-pressed'], 'false');

  const strokeBtn = extractElementById(shapeSection.innerHtml, 'shape-mode-stroke');
  assert.ok(strokeBtn, '#shape-mode-stroke must exist');
  assert.equal(strokeBtn.attrs['data-shape-mode'], 'stroke');
  assert.equal(strokeBtn.attrs['aria-pressed'], 'false');

  // #shape-stroke-options sub-section
  const strokeOptions = extractElementById(shapeSection.innerHtml, 'shape-stroke-options');
  assert.ok(strokeOptions, '#shape-stroke-options must exist inside #shape-tool-options');
  const strokeClasses = (strokeOptions.attrs.class || '').split(/\s+/);
  assert.ok(
    strokeClasses.includes('tool-sub-options'),
    '#shape-stroke-options must carry .tool-sub-options class'
  );
  assert.ok(
    strokeClasses.includes('is-hidden'),
    '#shape-stroke-options must start with .is-hidden because default mode is Fill'
  );
});

test('Shape, Blur, and Liquify option controls define exact input IDs, types, and min/max/value bounds', () => {
  const html = readText(INDEX_HTML_PATH);

  const inputContracts = [
    // Shape Stroke Width: 1..64, default 4
    {
      id: 'input-shape-stroke-width-num',
      type: 'number',
      min: '1',
      max: '64',
      value: '4',
      classIncludes: 'num-input',
    },
    {
      id: 'input-shape-stroke-width',
      type: 'range',
      min: '1',
      max: '64',
      value: '4',
    },
    // Shape Stroke Color
    {
      id: 'input-shape-stroke-color',
      type: 'color',
      value: '#1f2937',
      classIncludes: 'color-swatch-input',
    },
    // Fill Tolerance: 0..255, default 32 (contextual for Paint Bucket #350)
    {
      id: 'input-fill-tolerance-num',
      type: 'number',
      min: '0',
      max: '255',
      value: '32',
      classIncludes: 'num-input',
    },
    {
      id: 'input-fill-tolerance',
      type: 'range',
      min: '0',
      max: '255',
      value: '32',
    },
    // Size (px): 1..128, default 12 (contextual for Brush, Eraser, Blur, Liquify #350)
    {
      id: 'input-size-num',
      type: 'number',
      min: '1',
      max: '128',
      value: '12',
      classIncludes: 'num-input',
    },
    {
      id: 'input-size',
      type: 'range',
      min: '1',
      max: '128',
      value: '12',
    },
    // Blur Strength: 5..100, default 35 (Blur shares Palette Brush Size #335)
    {
      id: 'input-blur-strength-num',
      type: 'number',
      min: '5',
      max: '100',
      value: '35',
      classIncludes: 'num-input',
    },
    {
      id: 'input-blur-strength',
      type: 'range',
      min: '5',
      max: '100',
      value: '35',
    },
    // Liquify Strength: 5..100, default 60 (Liquify shares Palette Brush Size #335)
    {
      id: 'input-liquify-strength-num',
      type: 'number',
      min: '5',
      max: '100',
      value: '60',
      classIncludes: 'num-input',
    },
    {
      id: 'input-liquify-strength',
      type: 'range',
      min: '5',
      max: '100',
      value: '60',
    },
  ];

  // Duplicate Blur Size / Liquify Size inputs are omitted in favor of shared Palette Size (#335)
  for (const removedId of [
    'input-blur-size',
    'input-blur-size-num',
    'input-liquify-size',
    'input-liquify-size-num',
  ]) {
    assert.equal(extractElementById(html, removedId), null, `#${removedId} must be removed when linked to Brush Size`);
  }

  for (const contract of inputContracts) {
    const el = extractElementById(html, contract.id);
    assert.ok(el, `Expected input #${contract.id} to exist in web/index.html`);
    assert.equal(el.tagName, 'input', `#${contract.id} must be an <input>`);
    assert.equal(el.attrs.type, contract.type, `#${contract.id} must have type="${contract.type}"`);

    if (contract.min !== undefined) {
      assert.equal(el.attrs.min, contract.min, `#${contract.id} must have min="${contract.min}"`);
    }
    if (contract.max !== undefined) {
      assert.equal(el.attrs.max, contract.max, `#${contract.id} must have max="${contract.max}"`);
    }
    if (contract.value !== undefined) {
      assert.equal(el.attrs.value, contract.value, `#${contract.id} must have value="${contract.value}"`);
    }
    if (contract.classIncludes) {
      const classes = (el.attrs.class || '').split(/\s+/);
      assert.ok(
        classes.includes(contract.classIncludes),
        `#${contract.id} must include class "${contract.classIncludes}"`
      );
    }
  }
});

test('web/styles.css defines tool-options-section, tool-sub-options, segmented buttons, color swatches, and scrollable tool-rail', () => {
  const css = readText(STYLES_CSS_PATH);

  // Required CSS classes
  const requiredSelectors = [
    '.tool-options-section',
    '.tool-sub-options',
    '.segmented-group',
    '.segmented-btn',
    '.color-swatch-input',
  ];

  for (const sel of requiredSelectors) {
    const escaped = sel.replace('.', '\\.');
    const re = new RegExp(`${escaped}\\b`);
    assert.ok(re.test(css), `web/styles.css must define rule for ${sel}`);
  }

  // Hidden state support for tool options sections
  assert.ok(
    /\.tool-options-section\.is-hidden/.test(css),
    'web/styles.css must define .tool-options-section.is-hidden { display: none; }'
  );
  assert.ok(
    /\.tool-sub-options\.is-hidden/.test(css),
    'web/styles.css must define .tool-sub-options.is-hidden { display: none; }'
  );

  // Tool rail scrollable contract
  // .tool-rail must specify overflow-y: auto to stay scrollable on compact viewports
  assert.ok(
    /\.tool-rail\s*\{[^}]*overflow-y:\s*auto/m.test(css),
    '.tool-rail base style must set overflow-y: auto'
  );
});

test('Zero Japanese or CJK characters appear in any new tool labels, titles, or tooltips', () => {
  const html = readText(INDEX_HTML_PATH);

  const inspectedIds = [
    'tool-shape',
    'tool-blur',
    'tool-liquify',
    'shape-type-flyout',
    'shape-tool-options',
    'fill-tool-options',
    'size-tool-options',
    'blur-tool-options',
    'liquify-tool-options',
    'shape-stroke-options',
  ];

  for (const id of inspectedIds) {
    const el = extractElementById(html, id);
    assert.ok(el, `#${id} must exist in web/index.html`);

    assert.equal(
      JAPANESE_RE.test(el.fullHtml),
      false,
      `#${id} snippet must not contain any Japanese/CJK characters: ${el.fullHtml.slice(0, 100)}...`
    );
  }
});
