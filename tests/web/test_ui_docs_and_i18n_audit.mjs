/**
 * Full Web UI Documentation, English-Only i18n, Removed-Controls, Asset Link,
 * ES Module Integrity, and Live HTTP Audit for AssetInk.
 *
 * Enforces:
 * 1. Zero Japanese characters in visible HTML (`web/index.html`, `web/help.html`),
 *    CSS (`web/styles.css`, `web/src/**\/*.css`), `web/manifest.webmanifest`, and
 *    ALL JS runtime string/template literals across `web/src/**\/*.js`.
 * 2. Zero stale references to removed controls (`#btn-toggle-chrome`,
 *    `#btn-toggle-sidebar`, `#btn-restore-ui`, `#btn-clear`, `#btn-lasso-clear`,
 *    `#btn-lasso-delete`, `#btn-zoom-in`, `#btn-zoom-out`, `#editor-btn-ref-choose`,
 *    `Material Reference`, `+ Add Color`, `Choose Image`, `Clear Layer`,
 *    `Paint & Palette`, `Clear Selection`, `All Panels`, `Hide All Panels`,
 *    `Toggle Studio Panels`, removed canvas status bar, etc.) across
 *    `web/index.html`, `web/help.html`, `web/styles.css`, and `web/src/`.
 * 3. `web/help.html` accurately documents current `main` UI controls, tools,
 *    Studio tabs, list `+` add buttons, trailing `+` swatch add button (#154),
 *    unified Style Reference `+` slot / thumbnail / `×` button (#155),
 *    scene lighting & cohesion via Global Prompt + safe legacy reload (#156),
 *    local Prompt Suggestions chips below Material & Global Prompt (#158),
 *    transform rotation above frame (#153), wheel/pinch/shortcut zoom without
 *    magnifiers (#161), Brush & Fill + Diagnostics inside Palette (#162/#165),
 *    Undo/Redo tooltip removal (#168), double-tap project rename (#172),
 *    Layers `≡` drag-reorder handle, Eraser selection deletion, Preview Mode
 *    (A/B/C), Generation Strength, Interior Translucency, Synthesis Mode,
 *    Small-Region Detail, Project Library, Import/Export Project, Google Sans
 *    Flex/Code fonts, and white theme tokens.
 * 4. Every relative `<script>`, `<link>`, `<a href>`, and `<img src>` asset and
 *    `#fragment` anchor referenced in `web/index.html` and `web/help.html`
 *    exists on disk (with exact filename case match) and has zero duplicate IDs.
 * 5. Every `web/src/**\/*.js` file passes `node --check`, has zero unresolved
 *    relative static ES imports/re-exports, and exports every named symbol
 *    imported by sibling modules.
 * 6. Live `server.web_server.AssetInkWebServer` serves `web/` files with HTTP 200,
 *    exact byte parity, and valid MIME types.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..', '..');
const WEB_DIR = path.join(REPO_ROOT, 'web');
const WEB_SRC_DIR = path.join(WEB_DIR, 'src');
const INDEX_HTML_PATH = path.join(WEB_DIR, 'index.html');
const HELP_HTML_PATH = path.join(WEB_DIR, 'help.html');
const STYLES_CSS_PATH = path.join(WEB_DIR, 'styles.css');
const MANIFEST_PATH = path.join(WEB_DIR, 'manifest.webmanifest');

// Matches CJK punctuation, Hiragana, Katakana, CJK Unified Ideographs, and Fullwidth/Halfwidth forms.
const JAPANESE_RE = /[\u3000-\u303F\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF\uFF00-\uFFEF]/;

const REGEX_PREFIX_KEYWORDS = new Set([
  'return',
  'case',
  'throw',
  'delete',
  'void',
  'typeof',
  'yield',
  'await',
  'in',
  'instanceof',
  'of',
  'new',
  'do',
  'else',
]);

function readText(filePath) {
  return fs.readFileSync(filePath, 'utf8');
}

function walkFiles(dir, predicate = () => true) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...walkFiles(full, predicate));
    } else if (predicate(full)) {
      results.push(full);
    }
  }
  return results.sort();
}

function existsExactCase(targetPath) {
  const resolved = path.resolve(targetPath);
  if (!fs.existsSync(resolved)) return false;
  const rel = path.relative(REPO_ROOT, resolved);
  if (rel.startsWith('..') || path.isAbsolute(rel)) return false;
  let cur = REPO_ROOT;
  for (const part of rel.split(path.sep)) {
    if (!part) continue;
    const entries = fs.readdirSync(cur);
    if (!entries.includes(part)) return false;
    cur = path.join(cur, part);
  }
  return fs.statSync(resolved).isFile();
}

function isIdentStart(ch) {
  return Boolean(ch) && /[A-Za-z_$]/.test(ch);
}

function isIdentPart(ch) {
  return Boolean(ch) && /[A-Za-z0-9_$]/.test(ch);
}

/**
 * Lexical JS scanner that accurately distinguishes comments, RegExp literals
 * (including character classes containing quotes/slashes), quoted string literals,
 * and template literals (including arbitrarily nested `${...}` expressions).
 *
 * Returns `{ literals: Array<{ line: number, text: string }>, codeWithoutComments: string }`.
 */
function scanJsSource(code) {
  const literals = [];
  const out = [];
  const n = code.length;
  let i = 0;
  let line = 1;
  // prevKind: 'expr' (regex allowed after '/') | 'value' (division after '/')
  let prevKind = 'expr';
  // Stack tracking open `${` template expression brace depths so `}` resumes template scanning.
  const templateBraceDepthStack = [];
  let unterminated = false;

  function pushSpaces(ch) {
    out.push(ch === '\n' ? '\n' : ' ');
  }

  function scanQuotedString(quote) {
    const startLine = line;
    out.push(code[i]);
    i += 1;
    let val = '';
    while (i < n && code[i] !== quote) {
      const ch = code[i];
      if (ch === '\\') {
        const next = code[i + 1] || '';
        val += ch + next;
        out.push(ch, next);
        if (next === '\n') line += 1;
        i += 2;
        continue;
      }
      if (ch === '\n') line += 1;
      val += ch;
      out.push(ch);
      i += 1;
    }
    if (i < n && code[i] === quote) {
      out.push(quote);
      i += 1;
    } else {
      unterminated = true;
    }
    literals.push({ line: startLine, text: val });
    prevKind = 'value';
  }

  function scanTemplateChunk(openingChar) {
    const startLine = line;
    out.push(openingChar);
    i += 1;
    let val = '';
    while (i < n) {
      const ch = code[i];
      if (ch === '\\') {
        const next = code[i + 1] || '';
        val += ch + next;
        out.push(ch, next);
        if (next === '\n') line += 1;
        i += 2;
        continue;
      }
      if (ch === '`') {
        if (val.length > 0) {
          literals.push({ line: startLine, text: val });
        }
        out.push('`');
        i += 1;
        prevKind = 'value';
        return;
      }
      if (ch === '$' && code[i + 1] === '{') {
        if (val.length > 0) {
          literals.push({ line: startLine, text: val });
        }
        out.push('$', '{');
        i += 2;
        templateBraceDepthStack.push(0);
        prevKind = 'expr';
        return;
      }
      if (ch === '\n') line += 1;
      val += ch;
      out.push(ch);
      i += 1;
    }
    if (val.length > 0) {
      literals.push({ line: startLine, text: val });
    }
    unterminated = true;
  }

  function scanRegexLiteral() {
    out.push('/');
    i += 1;
    let inCharClass = false;
    while (i < n) {
      const ch = code[i];
      if (ch === '\\') {
        const next = code[i + 1] || '';
        out.push(ch, next);
        if (next === '\n') line += 1;
        i += 2;
        continue;
      }
      if (ch === '[') {
        inCharClass = true;
        out.push(ch);
        i += 1;
        continue;
      }
      if (ch === ']') {
        inCharClass = false;
        out.push(ch);
        i += 1;
        continue;
      }
      if (ch === '/' && !inCharClass) {
        out.push('/');
        i += 1;
        while (i < n && /[a-z]/i.test(code[i])) {
          out.push(code[i]);
          i += 1;
        }
        prevKind = 'value';
        return;
      }
      if (ch === '\n') {
        line += 1;
        out.push(ch);
        i += 1;
        prevKind = 'expr';
        return;
      }
      out.push(ch);
      i += 1;
    }
    prevKind = 'value';
  }

  while (i < n) {
    const ch = code[i];
    const next = code[i + 1];

    // Whitespace
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
      if (ch === '\n') line += 1;
      out.push(ch);
      i += 1;
      continue;
    }

    // Single-line comment
    if (ch === '/' && next === '/') {
      pushSpaces(ch);
      pushSpaces(next);
      i += 2;
      while (i < n && code[i] !== '\n') {
        pushSpaces(code[i]);
        i += 1;
      }
      continue;
    }

    // Block comment
    if (ch === '/' && next === '*') {
      pushSpaces(ch);
      pushSpaces(next);
      i += 2;
      while (i < n && !(code[i] === '*' && code[i + 1] === '/')) {
        if (code[i] === '\n') line += 1;
        pushSpaces(code[i]);
        i += 1;
      }
      if (i + 1 < n) {
        pushSpaces('*');
        pushSpaces('/');
        i += 2;
      }
      continue;
    }

    // Quoted string literal
    if (ch === '"' || ch === "'") {
      scanQuotedString(ch);
      continue;
    }

    // Template literal
    if (ch === '`') {
      scanTemplateChunk('`');
      continue;
    }

    // Brace tracking for nested `${ ... }` inside template literals
    if (ch === '{') {
      if (templateBraceDepthStack.length > 0) {
        templateBraceDepthStack[templateBraceDepthStack.length - 1] += 1;
      }
      out.push(ch);
      i += 1;
      prevKind = 'expr';
      continue;
    }

    if (ch === '}') {
      if (templateBraceDepthStack.length > 0) {
        const top = templateBraceDepthStack[templateBraceDepthStack.length - 1];
        if (top === 0) {
          templateBraceDepthStack.pop();
          scanTemplateChunk('}');
          continue;
        }
        templateBraceDepthStack[templateBraceDepthStack.length - 1] = top - 1;
      }
      out.push(ch);
      i += 1;
      prevKind = 'expr';
      continue;
    }

    // RegExp literal vs division operator
    if (ch === '/') {
      if (prevKind === 'expr') {
        scanRegexLiteral();
      } else {
        out.push(ch);
        i += 1;
        prevKind = 'expr';
      }
      continue;
    }

    // Identifier or keyword
    if (isIdentStart(ch)) {
      let start = i;
      i += 1;
      while (i < n && isIdentPart(code[i])) i += 1;
      const ident = code.slice(start, i);
      out.push(ident);
      prevKind = REGEX_PREFIX_KEYWORDS.has(ident) ? 'expr' : 'value';
      continue;
    }

    // Number literal
    if (/[0-9]/.test(ch)) {
      let start = i;
      i += 1;
      while (i < n && /[0-9a-zA-Z._]/.test(code[i])) i += 1;
      out.push(code.slice(start, i));
      prevKind = 'value';
      continue;
    }

    // Punctuation / operators
    if (ch === ')' || ch === ']') {
      out.push(ch);
      i += 1;
      prevKind = 'value';
      continue;
    }

    if ((ch === '+' && next === '+') || (ch === '-' && next === '-')) {
      out.push(ch, next);
      i += 2;
      prevKind = 'value';
      continue;
    }

    out.push(ch);
    i += 1;
    prevKind = 'expr';
  }

  return {
    literals,
    codeWithoutComments: out.join(''),
    balanced: !unterminated && templateBraceDepthStack.length === 0,
  };
}

function stripHtmlComments(html) {
  return html.replace(/<!--[\s\S]*?-->/g, '');
}

function stripCssComments(css) {
  return css.replace(/\/\*[\s\S]*?\*\//g, '');
}

function extractCssVar(css, varName) {
  const re = new RegExp(`${varName.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*:\\s*([^;]+);`);
  const match = css.match(re);
  return match ? match[1].trim() : null;
}

/**
 * Parse direct & re-exported static ES module imports/exports from comment-stripped JS.
 */
function parseStaticEsModuleMeta(codeWithoutComments) {
  const imports = [];
  const namedImports = [];
  const directExports = new Set();
  const reExportSpecs = [];
  const starReExports = [];

  // Match static `import ... from 'spec'` and side-effect `import 'spec'`
  const importStmtRe =
    /(?:^|[;\n])\s*import\s+(?:([\s\S]*?)\s+from\s+)?['"]([^'"]+)['"]\s*;?/g;
  for (const m of codeWithoutComments.matchAll(importStmtRe)) {
    const clause = (m[1] || '').trim();
    const spec = m[2];
    imports.push(spec);

    // Extract named `{ A, B as C }` bindings if present
    const braceMatch = clause.match(/\{([\s\S]*?)\}/);
    if (braceMatch) {
      const symbols = braceMatch[1]
        .split(',')
        .map((part) => part.trim())
        .filter(Boolean)
        .map((part) => part.split(/\s+as\s+/)[0].trim());
      namedImports.push({ spec, symbols });
    }
  }

  // Match `export { A, B as C } from 'spec'` and `export * [as ns] from 'spec'`
  const reExportFromRe =
    /(?:^|[;\n])\s*export\s+(?:(\*(?:\s+as\s+[A-Za-z_$][A-Za-z0-9_$]*)?)|\{([\s\S]*?)\})\s+from\s+['"]([^'"]+)['"]\s*;?/g;
  for (const m of codeWithoutComments.matchAll(reExportFromRe)) {
    const starClause = m[1];
    const braceClause = m[2];
    const spec = m[3];
    imports.push(spec);
    if (starClause) {
      const nsMatch = starClause.match(/^\*\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*)$/);
      if (nsMatch) {
        directExports.add(nsMatch[1]);
      } else {
        starReExports.push(spec);
      }
    } else if (braceClause) {
      const entries = braceClause
        .split(',')
        .map((part) => part.trim())
        .filter(Boolean);
      const localSymbols = [];
      for (const entry of entries) {
        const parts = entry.split(/\s+as\s+/);
        const orig = parts[0].trim();
        const exported = (parts[1] || parts[0]).trim();
        directExports.add(exported);
        localSymbols.push(orig);
      }
      reExportSpecs.push({ spec, symbols: localSymbols });
    }
  }

  // Match direct declarations: `export [default] (const|let|var|function|async function|class) Name`
  const declExportRe =
    /(?:^|[;\n])\s*export\s+(?:(default)\s+)?(?:async\s+)?(?:const|let|var|function\*?|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)/g;
  for (const m of codeWithoutComments.matchAll(declExportRe)) {
    if (m[1] === 'default') directExports.add('default');
    directExports.add(m[2]);
  }

  if (/(?:^|[;\n])\s*export\s+default\b/.test(codeWithoutComments)) {
    directExports.add('default');
  }

  // Match local `export { A, B as C };` (without `from`)
  const localExportRe = /(?:^|[;\n])\s*export\s*\{([\s\S]*?)\}(?!\s*from\b)/g;
  for (const m of codeWithoutComments.matchAll(localExportRe)) {
    for (const part of m[1].split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const parts = trimmed.split(/\s+as\s+/);
      directExports.add((parts[1] || parts[0]).trim());
    }
  }

  return {
    imports,
    namedImports,
    directExports,
    reExportSpecs,
    starReExports,
  };
}

// =============================================================================
// 1. JS Lexical Scanner Self-Check
// =============================================================================

test('JS lexical scanner catches Japanese runtime literals while skipping comments and regexes', () => {
  const sample = `
    // 日本語コメントは無視
    /* ブロックコメント: テスト */
    const sanitize = (s) => s.replace(/[\\\\/:*?"<>|\\u0000-\\u001f]+/g, '-');
    // 次のコメントも安全 ("そのまま書き出す")
    const ratio = 100 / 2;
    const ok = "English UI label";
    const bad1 = '日本語ラベル';
    const bad2 = \`prefix \${ok ? "木材" : 'stone'} suffix\`;
  `;
  const { literals } = scanJsSource(sample);
  const jpHits = literals.filter((l) => JAPANESE_RE.test(l.text)).map((l) => l.text);
  assert.deepEqual(jpHits, ['日本語ラベル', '木材']);
});

// =============================================================================
// 2. Zero Japanese Characters in Visible HTML, CSS, Manifest, & JS Runtime Strings
// =============================================================================

test('Zero Japanese characters in visible HTML, CSS, manifest, and all web/src/**/*.js runtime string literals', () => {
  // 2a. HTML files (visible DOM text + attributes + lang="en")
  for (const htmlPath of [INDEX_HTML_PATH, HELP_HTML_PATH]) {
    const rel = path.relative(REPO_ROOT, htmlPath);
    const raw = readText(htmlPath);
    const visible = stripHtmlComments(raw);
    assert.match(raw, /<html\s+lang="en"/, `${rel} must declare <html lang="en">`);
    assert.equal(
      JAPANESE_RE.test(visible),
      false,
      `${rel} visible HTML must contain zero Japanese characters`
    );
    assert.equal(
      JAPANESE_RE.test(raw),
      false,
      `${rel} must contain zero Japanese characters`
    );
  }

  // 2b. Manifest & CSS files
  assert.equal(
    JAPANESE_RE.test(readText(MANIFEST_PATH)),
    false,
    'web/manifest.webmanifest must contain zero Japanese characters'
  );

  const cssFiles = [STYLES_CSS_PATH, ...walkFiles(WEB_SRC_DIR, (f) => f.endsWith('.css'))];
  assert.ok(cssFiles.length >= 3, 'Expected web/styles.css + editor.css + storage.css');
  for (const cssPath of cssFiles) {
    const rel = path.relative(REPO_ROOT, cssPath);
    const raw = readText(cssPath);
    const stripped = stripCssComments(raw);
    assert.equal(
      JAPANESE_RE.test(stripped),
      false,
      `${rel} CSS rules/content must contain zero Japanese characters`
    );
    assert.equal(
      (stripped.match(/\{/g) || []).length,
      (stripped.match(/\}/g) || []).length,
      `${rel} must have balanced CSS braces`
    );
  }

  // 2c. Every JS file under web/src/**/*.js — zero Japanese runtime string literals
  const jsFiles = walkFiles(WEB_SRC_DIR, (f) => f.endsWith('.js'));
  assert.ok(jsFiles.length >= 30, `Expected >= 30 JS modules under web/src/, found ${jsFiles.length}`);

  const violations = [];
  for (const jsPath of jsFiles) {
    const rel = path.relative(REPO_ROOT, jsPath);
    const code = readText(jsPath);
    const { literals, balanced } = scanJsSource(code);
    assert.equal(balanced, true, `JS lexical scanner failed to stay balanced on ${rel}`);
    for (const lit of literals) {
      if (JAPANESE_RE.test(lit.text)) {
        violations.push(`${rel}:${lit.line}: ${JSON.stringify(lit.text)}`);
      }
    }
  }
  assert.deepEqual(
    violations,
    [],
    `Found Japanese runtime string literals in web/src/**/*.js:\n${violations.join('\n')}`
  );
});

// =============================================================================
// 3. Zero Stale References to Removed Controls Across web/index.html, web/help.html, web/styles.css, web/src/
// =============================================================================

test('Zero stale references to removed panel-toggle controls, status bar, or obsolete UI copy across web/', () => {
  const globalForbidden = [
    '#btn-toggle-chrome',
    'btn-toggle-chrome',
    '#btn-toggle-sidebar',
    'btn-toggle-sidebar',
    '#btn-restore-ui',
    'btn-restore-ui',
    '#btn-lasso-clear',
    'btn-lasso-clear',
    '#btn-lasso-delete',
    'btn-lasso-delete',
    'btn-zoom-in',
    'btn-zoom-out',
    'btn-zoom-reset',
    'btn-zoom-fit',
    'editor-btn-ref-choose',
    'btn-ref-choose',
    'btn-material-ref',
    'input-material-ref',
    'material-ref-dropzone',
    '+ Add Color',
    'Choose Image',
    'Clear Selection',
    'Paint & Palette',
    'Paint &amp; Palette',
    'All Panels',
    'Hide All Panels',
    'Toggle Studio Panels',
    'Canvas Focus Mode',
    'Shift+Tab',
    'canvas-status',
    'status-bar',
    'AI Generate & Server',
    'AI Generate &amp; Server',
    'GPU Server & Generation',
  ];
  const standaloneBtnClearRe = /(?<![A-Za-z0-9_-])btn-clear(?![A-Za-z0-9_-])/i;

  const auditTargets = [
    INDEX_HTML_PATH,
    HELP_HTML_PATH,
    STYLES_CSS_PATH,
    ...walkFiles(WEB_SRC_DIR, (f) => f.endsWith('.js') || f.endsWith('.css')),
  ];

  const hits = [];
  for (const filePath of auditTargets) {
    const rel = path.relative(REPO_ROOT, filePath);
    const content = readText(filePath);
    const lines = content.split(/\r?\n/);
    lines.forEach((lineText, idx) => {
      const lower = lineText.toLowerCase();
      for (const term of globalForbidden) {
        if (lower.includes(term.toLowerCase())) {
          hits.push(`[${term}] ${rel}:${idx + 1}: ${lineText.trim()}`);
        }
      }
      if (standaloneBtnClearRe.test(lineText)) {
        hits.push(`[btn-clear] ${rel}:${idx + 1}: ${lineText.trim()}`);
      }
    });
  }
  assert.deepEqual(
    hits,
    [],
    `Stale references to removed controls found in web/:\n${hits.join('\n')}`
  );

  // Additional doc/UI-specific stale copy checks on index.html & help.html
  const htmlForbidden = [
    '<kbd>Tab</kbd>',
    'status bar',
    'Material Reference',
    'per-material reference',
    '+ Add Color',
    'Choose Image',
    'Clear Layer',
    'Paint & Palette',
    'Paint &amp; Palette',
    'Clear Selection',
    'All Panels',
    'Hide All Panels',
    'Save Project',
    'Load Project',
    'New Canvas',
    '+ Save Swatch',
    'Click to open AI Generate',
  ];
  const htmlHits = [];
  for (const htmlPath of [INDEX_HTML_PATH, HELP_HTML_PATH]) {
    const rel = path.relative(REPO_ROOT, htmlPath);
    const visible = stripHtmlComments(readText(htmlPath));
    const lower = visible.toLowerCase();
    for (const term of htmlForbidden) {
      if (lower.includes(term.toLowerCase())) {
        htmlHits.push(`[${term}] ${rel}`);
      }
    }
  }
  assert.deepEqual(
    htmlHits,
    [],
    `Stale UI copy found in HTML files:\n${htmlHits.join('\n')}`
  );

  // Palette UI module must also contain zero removed Material Reference UI phrasing (#156)
  const palettePanelCode = readText(path.join(WEB_SRC_DIR, 'canvas', 'palettePanel.js'));
  assert.equal(
    /material reference/i.test(palettePanelCode),
    false,
    'web/src/canvas/palettePanel.js must not contain removed Material Reference UI copy'
  );
});

// =============================================================================
// 4. web/help.html Accuracy, Font Imports, & Clean White Theme Parity
// =============================================================================

test('web/help.html documents current main tools, Studio tabs, #153-#172 UI updates, generation modes, Project Library, fonts, and white theme with zero stale control references', () => {
  const indexHtml = readText(INDEX_HTML_PATH);
  const helpHtml = readText(HELP_HTML_PATH);
  const stylesCss = readText(STYLES_CSS_PATH);
  const palettePanelJs = readText(path.join(WEB_SRC_DIR, 'canvas', 'palettePanel.js'));
  const connectionPanelJs = readText(path.join(WEB_SRC_DIR, 'editor', 'connectionPanel.js'));
  const projectMenuViewJs = readText(path.join(WEB_SRC_DIR, 'ui', 'projectMenuView.js'));
  const visibleHelp = stripHtmlComments(helpHtml);
  const visibleHelpLower = visibleHelp.toLowerCase();

  // Required current UI topics on main (PRs #110–#180, incl. #153, #154, #155, #156, #161, #162, #165, #168, #172)
  const requiredHelpTopics = [
    // Project Library, renamed Import/Export Project (#117), & double-tap rename (#172)
    'Project Library',
    'Import Project',
    'Export Project',
    'Double-click the project name in the editor or library to rename',
    // Current tools & selection workflows (#130, #147, #153, #161, #162, #165)
    'Brush',
    'Eraser',
    'Paint Bucket',
    'Freehand Lasso',
    'Rectangular Marquee',
    'Move / Transform',
    'above the transform frame',
    '15°',
    'trackpad pinch',
    '<kbd>0</kbd> for Fit to Screen',
    'zoom percentage appears briefly',
    'Selection Delete',
    'click the <strong>Eraser</strong> button',
    'without dragging to deselect',
    'Brush controls are grouped inside <strong>Palette</strong>',
    '<strong>Diagnostics</strong>',
    'at the bottom of <strong>Palette</strong>',
    // Studio tabs (#143)
    '<strong>Palette Tab</strong>',
    'Layers Tab',
    'Global Prompt Tab',
    'Server Tab',
    'Save &amp; Export',
    // Trailing '+' color swatch add (#154), list '+' add buttons (#145), & layer drag-reorder handle (#141)
    'Object Colors',
    'single light-gray <strong>+</strong> (<strong>Add Color</strong>) button',
    'unregistered color in one click',
    'open the color picker',
    'right-click a swatch to remove it',
    '<strong>+</strong> button below the material list',
    '<strong>+</strong> button below the layer list',
    '<code>≡</code> handle on the left of each layer row',
    'arrow key',
    // Unified Global Prompt Style Reference frame (#155) & scene cohesion / legacy reload (#156)
    'Style Reference',
    'one unified frame',
    'empty <strong>+</strong> slot',
    'thumbnail to replace',
    'top-right <strong>×</strong> button',
    'scene lighting, style, and cohesive texture',
    'legacy <code>.assetink.json</code> files still open safely',
    // Local Prompt Suggestions (#158)
    '<strong>Prompt Suggestions</strong>',
    '<code>Description</code> (Material Prompt)',
    '<code>Global Prompt</code>',
    '<code>Negative Prompt</code> is excluded',
    '3 tappable suggestion chips',
    '3 follow-up ideas',
    'pauses new auto-previews',
    'never turning on auto-preview if you paused it',
    'never auto-starts a GPU for suggestions',
    'never sends your text to external LLMs',
    'inserts only the appended phrase',
    'reverts the chip in a single step for both Material Prompt and Global Prompt',
    // Wave 6 Object deletion across all layers (#262)
    'Deleting an object via the trash button removes its pixels &amp; semantic mask across all layers (visible and hidden) with 1-step Undo/Redo',
    // Wave 6 Unified Export tab (#251)
    '<strong>Original</strong>: Offline export of hand-drawn strokes and committed pixels at exact original canvas resolution without needing any server connection.',
    'Composite',
    'Multi-Layer ZIP export',
    'Importing and exporting project files (<code>.assetink.json</code>) lives on the <strong>Home (Main Menu)</strong> screen project library.',
    // Generation features (#74, #76, #77, #79, #86, #108 / PRs #122, #136, #140)
    '<strong>Preview / Stream Preview</strong>',
    'Live Stroke Preview (StreamDiffusion) renders continuously while drawing',
    'Preview Mode',
    '5s Interval (A)',
    'Low-Latency SDXL (B)',
    'StreamDiffusion Live (C)',
    'pen-up',
    'live mid-stroke frames stream during drags before pen-up finalization',
    'Generation Strength',
    'Interior Translucency',
    'Preserve (Opaque / Input Alpha)',
    'Auto (Lace &amp; Glass by Material)',
    'Lace Mesh (Openwork)',
    'Tinted Glass (Translucent)',
    'Synthesis Mode',
    'Standard (Regional)',
    'Layout-Guided Objects',
    'Small-Region Detail',
    'Off',
    'Auto (Small Masks)',
    'Force (All Masks)',
  ];

  for (const topic of requiredHelpTopics) {
    assert.ok(
      helpHtml.includes(topic),
      `web/help.html must document current UI feature/control: "${topic}"`
    );
  }

  // Live parity checks with current web/index.html & UI modules (#153–#172)
  // Studio Dock tabs
  const dockTabTitles = Array.from(
    indexHtml.matchAll(/class="studio-dock-btn[^"]*"[^>]*data-tooltip-title="([^"]+)"/g),
    (m) => m[1]
  );
  assert.deepEqual(
    dockTabTitles,
    ['Palette', 'Layers', 'Server', 'Global Prompt', 'Export'],
    'Studio Dock tabs in web/index.html must match the current tabs'
  );
  for (const tabTitle of dockTabTitles) {
    const escaped = tabTitle.replace(/&/g, '&amp;');
    assert.ok(
      helpHtml.includes(tabTitle) || helpHtml.includes(escaped),
      `web/help.html must document Studio Dock tab "${tabTitle}"`
    );
  }

  // #153: Move / Transform tooltip mentions rotating above the box and 15° Shift snap
  assert.match(
    indexHtml,
    /id="tool-move"[^>]*data-tooltip-desc="[^"]*above the box to rotate[^"]*15°/i,
    'web/index.html #tool-move must advertise above-box rotation and 15° Shift snap (#153)'
  );

  // #154: Object Palette swatch strip ends with single trailing '+' Add Color button
  assert.match(
    palettePanelJs,
    /addSwatchBtn\.id\s*=\s*'btn-add-material-color'/,
    'palettePanel.js must wire #btn-add-material-color (#154)'
  );
  assert.match(
    palettePanelJs,
    /addSwatchBtn\.className\s*=\s*'material-swatch-add-btn'/,
    'palettePanel.js must style #btn-add-material-color as .material-swatch-add-btn (#154)'
  );
  assert.match(
    palettePanelJs,
    /addSwatchBtn\.textContent\s*=\s*'\+'/,
    'palettePanel.js #btn-add-material-color must display "+" (#154)'
  );
  assert.match(
    palettePanelJs,
    /title:\s*'Add Color'/,
    'palettePanel.js #btn-add-material-color tooltip must be "Add Color" (#154)'
  );

  // #155: Global Prompt Style Reference uses unified '+' slot, thumbnail stage, and top-right '×' button
  for (const id of ['editor-ref-dropzone', 'editor-ref-empty', 'editor-ref-thumb-stage', 'editor-btn-ref-clear']) {
    assert.ok(
      connectionPanelJs.includes(`'${id}'`),
      `connectionPanel.js must define unified Style Reference element #${id} (#155)`
    );
  }
  assert.match(
    connectionPanelJs,
    /id:\s*'editor-btn-ref-clear'[\s\S]*?text:\s*'×'/,
    'connectionPanel.js #editor-btn-ref-clear must render top-right "×" button (#155)'
  );

  // Zoom feedback belongs to the viewport, not the toolbar.
  assert.doesNotMatch(indexHtml, /id="btn-zoom-(?:in|out|reset|fit)"/);
  assert.match(indexHtml, /id="canvas-viewport"[^>]*>\s*<canvas[^>]*><\/canvas>\s*<span id="zoom-indicator"[^>]*hidden/);

  // #162 & #165: Brush & Fill and Diagnostics button live inside #inspector-sidebar (Palette), not .topbar
  const topbarSection = indexHtml.match(/<header class="topbar"[\s\S]*?<\/header>/)?.[0] || '';
  const sidebarSection = indexHtml.match(/<aside id="inspector-sidebar"[\s\S]*?<\/aside>/)?.[0] || '';
  assert.match(sidebarSection, /id="brush-panel"/, '#brush-panel must be grouped inside Palette sidebar (#162)');
  assert.match(
    sidebarSection,
    /<button id="btn-toggle-diagnostics"[^>]*>Diagnostics<\/button>/,
    'Diagnostics button must live inside Palette Brush & Fill panel (#165)'
  );
  assert.equal(topbarSection.includes('btn-toggle-diagnostics'), false, '.topbar must not contain #btn-toggle-diagnostics (#165)');
  assert.match(topbarSection, /id="topbar-transform-actions"/, '.topbar must keep #topbar-transform-actions (#162)');

  // #168: Undo and Redo buttons keep aria-label without hover tooltip attributes
  const undoBtnTag = indexHtml.match(/<button id="btn-undo"[^>]*>/)?.[0] || '';
  const redoBtnTag = indexHtml.match(/<button id="btn-redo"[^>]*>/)?.[0] || '';
  assert.match(undoBtnTag, /aria-label="Undo \(⌘Z\)"/, '#btn-undo must keep accessible aria-label (#168)');
  assert.match(redoBtnTag, /aria-label="Redo \(⇧⌘Z\)"/, '#btn-redo must keep accessible aria-label (#168)');
  assert.equal(undoBtnTag.includes('data-tooltip-'), false, '#btn-undo must not show hover tooltip (#168)');
  assert.equal(redoBtnTag.includes('data-tooltip-'), false, '#btn-redo must not show hover tooltip (#168)');

  // #172: Main Menu supports double-tap / double-click inline project rename
  assert.match(projectMenuViewJs, /addEventListener\('dblclick',\s*start\)/, 'projectMenuView.js must support double-click project rename (#172)');
  assert.match(projectMenuViewJs, /const doubleTap\s*=/, 'projectMenuView.js must support touch double-tap project rename (#172)');

  // #158: Local Prompt Suggestions mount below Material & Global Prompt (never Negative Prompt) + Server capability chip
  assert.ok(
    palettePanelJs.includes("id: 'material-prompt-suggestions'"),
    'palettePanel.js must mount #material-prompt-suggestions (#158)'
  );
  assert.ok(
    palettePanelJs.includes("id: 'global-prompt-suggestions'"),
    'palettePanel.js must mount #global-prompt-suggestions (#158)'
  );
  assert.equal(
    palettePanelJs.includes('negative-prompt-suggestions'),
    false,
    'palettePanel.js must exclude Negative Prompt from prompt suggestions (#158)'
  );
  assert.match(
    connectionPanelJs,
    /createCapChip\(doc,\s*'Prompt Suggestions'/,
    'connectionPanel.js must display the Prompt Suggestions capability chip (#158)'
  );

  // Explicit zero-stale-references check on web/help.html for removed controls
  const forbiddenHelpRefs = [
    'Material Reference',
    'per-material reference',
    '+ Add Color',
    'Choose Image',
    'Clear Layer',
    'Paint & Palette',
    'Paint &amp; Palette',
    'Clear Selection',
    'All Panels',
    'Hide All Panels',
    'btn-clear',
    'btn-lasso-clear',
    'btn-lasso-delete',
    'btn-zoom-in',
    'btn-zoom-out',
    'btn-zoom-reset',
    'btn-zoom-fit',
    'editor-btn-ref-choose',
  ];
  for (const stale of forbiddenHelpRefs) {
    assert.equal(
      visibleHelpLower.includes(stale.toLowerCase()),
      false,
      `web/help.html must not contain stale reference to removed control "${stale}"`
    );
  }

  // Fonts: both index.html and help.html load Google Sans Flex & Google Sans Code
  for (const [name, html] of [
    ['web/index.html', indexHtml],
    ['web/help.html', helpHtml],
  ]) {
    assert.match(html, /fonts\.googleapis\.com\/css2\?[^"]*Google\+Sans\+Flex/, `${name} must import Google Sans Flex`);
    assert.match(html, /fonts\.googleapis\.com\/css2\?[^"]*Google\+Sans\+Code/, `${name} must import Google Sans Code`);
  }

  // White theme & font stack tokens in web/help.html match web/styles.css
  for (const varName of ['--bg-app', '--bg-surface', '--bg-panel', '--border', '--text', '--accent', '--font-sans', '--font-mono']) {
    const expected = extractCssVar(stylesCss, varName);
    const actual = extractCssVar(helpHtml, varName);
    assert.ok(expected, `web/styles.css must define ${varName}`);
    assert.equal(
      actual,
      expected,
      `web/help.html ${varName} (${actual}) must match web/styles.css (${expected})`
    );
  }
});

// =============================================================================
// 5. Relative Asset Links, Fragment Anchors, & Unique DOM IDs in HTML & Manifest
// =============================================================================

test('Every relative <script>, <link>, <a href>, <img src>, and #anchor in web/index.html and web/help.html resolves on disk', () => {
  const htmlFiles = [INDEX_HTML_PATH, HELP_HTML_PATH];
  const idsByFile = new Map();

  // First pass: collect IDs and verify uniqueness + ARIA/label references
  for (const htmlPath of htmlFiles) {
    const rel = path.relative(REPO_ROOT, htmlPath);
    const visible = stripHtmlComments(readText(htmlPath));
    const ids = new Set();
    const dupes = [];
    for (const m of visible.matchAll(/\bid="([^"]+)"/g)) {
      const id = m[1];
      if (ids.has(id)) dupes.push(id);
      ids.add(id);
    }
    assert.deepEqual(dupes, [], `${rel} contains duplicate element IDs: ${dupes.join(', ')}`);
    idsByFile.set(htmlPath, ids);

    for (const attr of ['aria-controls', 'aria-labelledby', 'for']) {
      const attrRe = new RegExp(`\\b${attr}="([^"]+)"`, 'g');
      for (const m of visible.matchAll(attrRe)) {
        assert.ok(
          ids.has(m[1]),
          `${rel} references missing id="${m[1]}" via ${attr}`
        );
      }
    }
  }

  // Second pass: verify every <script src>, <link href>, <a href>, <img src>
  const tagAttrRe = /<(script|link|a|img)\b([^>]*?)>/gi;
  const attrValRe = /\b(src|href)="([^"]+)"/gi;
  const checkedAssets = [];

  for (const htmlPath of htmlFiles) {
    const rel = path.relative(REPO_ROOT, htmlPath);
    const visible = stripHtmlComments(readText(htmlPath));
    const dir = path.dirname(htmlPath);

    for (const tagMatch of visible.matchAll(tagAttrRe)) {
      const tag = tagMatch[1].toLowerCase();
      const attrs = tagMatch[2];
      for (const attrMatch of attrs.matchAll(attrValRe)) {
        const attrName = attrMatch[1].toLowerCase();
        const rawUrl = attrMatch[2].trim();

        // Only check relevant attribute per tag
        if ((tag === 'script' || tag === 'img') && attrName !== 'src') continue;
        if ((tag === 'link' || tag === 'a') && attrName !== 'href') continue;

        // Ignore external protocols
        if (/^(https?:|mailto:|data:|javascript:|blob:)/i.test(rawUrl)) continue;

        // Internal fragment-only link (#section-id)
        if (rawUrl.startsWith('#')) {
          const frag = rawUrl.slice(1);
          assert.ok(
            idsByFile.get(htmlPath).has(frag),
            `${rel} <${tag} ${attrName}="${rawUrl}"> points to missing anchor id="${frag}"`
          );
          continue;
        }

        const [pathAndQuery, frag] = rawUrl.split('#');
        const cleanRelPath = pathAndQuery.split('?')[0];
        const targetPath = path.resolve(dir, cleanRelPath);

        assert.ok(
          targetPath.startsWith(WEB_DIR + path.sep),
          `${rel} <${tag} ${attrName}="${rawUrl}"> resolves outside web/: ${targetPath}`
        );
        assert.equal(
          existsExactCase(targetPath),
          true,
          `${rel} <${tag} ${attrName}="${rawUrl}"> does not exist on disk (${path.relative(REPO_ROOT, targetPath)})`
        );
        checkedAssets.push(`${rel} -> ${cleanRelPath}`);

        if (frag && idsByFile.has(targetPath)) {
          assert.ok(
            idsByFile.get(targetPath).has(frag),
            `${rel} <${tag} ${attrName}="${rawUrl}"> targets missing anchor #${frag} in ${cleanRelPath}`
          );
        }
      }
    }
  }

  assert.ok(checkedAssets.length >= 12, `Expected >= 12 relative assets checked, got ${checkedAssets.length}`);

  // Verify web/manifest.webmanifest icon assets exist on disk
  const manifest = JSON.parse(readText(MANIFEST_PATH));
  assert.ok(Array.isArray(manifest.icons) && manifest.icons.length > 0, 'manifest.webmanifest must list icons');
  for (const icon of manifest.icons) {
    const iconPath = path.resolve(WEB_DIR, icon.src);
    assert.equal(
      existsExactCase(iconPath),
      true,
      `manifest.webmanifest icon missing on disk: ${icon.src}`
    );
  }
});

// =============================================================================
// 6. All web/src/**/*.js Pass `node --check` & Have Zero Unresolved Static ES Imports
// =============================================================================

test('All web/src/**/*.js files pass node --check with zero unresolved relative ES imports or missing named exports', () => {
  const jsFiles = walkFiles(WEB_SRC_DIR, (f) => f.endsWith('.js'));
  assert.ok(jsFiles.length >= 30, `Expected >= 30 JS files under web/src/, found ${jsFiles.length}`);

  const metaByFile = new Map();

  for (const jsPath of jsFiles) {
    const rel = path.relative(REPO_ROOT, jsPath);
    // 6a. Syntax check via `node --check`
    try {
      execFileSync(process.execPath, ['--check', jsPath], { stdio: 'pipe' });
    } catch (err) {
      const stderr = err && err.stderr ? err.stderr.toString('utf8') : String(err);
      assert.fail(`node --check failed for ${rel}:\n${stderr}`);
    }

    const { codeWithoutComments } = scanJsSource(readText(jsPath));
    metaByFile.set(jsPath, parseStaticEsModuleMeta(codeWithoutComments));
  }

  // Helper to resolve full export set including `export * from` recursively
  function getAllExports(filePath, visited = new Set()) {
    if (visited.has(filePath)) return new Set();
    visited.add(filePath);
    const meta = metaByFile.get(filePath);
    if (!meta) return new Set();
    const exportsSet = new Set(meta.directExports);
    for (const starSpec of meta.starReExports) {
      const target = path.resolve(path.dirname(filePath), starSpec);
      for (const sym of getAllExports(target, visited)) {
        exportsSet.add(sym);
      }
    }
    return exportsSet;
  }

  const importErrors = [];
  for (const jsPath of jsFiles) {
    const rel = path.relative(REPO_ROOT, jsPath);
    const meta = metaByFile.get(jsPath);

    // 6b. Every static import/re-export must be relative and resolve to an existing file on disk
    for (const spec of meta.imports) {
      if (!spec.startsWith('./') && !spec.startsWith('../')) {
        importErrors.push(`${rel}: non-relative static ES import "${spec}"`);
        continue;
      }
      const target = path.resolve(path.dirname(jsPath), spec);
      if (!target.startsWith(WEB_SRC_DIR + path.sep) || !existsExactCase(target)) {
        importErrors.push(`${rel}: unresolved relative ES import "${spec}"`);
      }
    }

    // 6c. Every named import / named re-export symbol must exist on the target module
    for (const { spec, symbols } of [...meta.namedImports, ...meta.reExportSpecs]) {
      const target = path.resolve(path.dirname(jsPath), spec);
      if (!metaByFile.has(target)) continue;
      const targetExports = getAllExports(target);
      for (const sym of symbols) {
        if (!targetExports.has(sym)) {
          importErrors.push(`${rel}: imported symbol "${sym}" is not exported by "${spec}"`);
        }
      }
    }
  }

  assert.deepEqual(
    importErrors,
    [],
    `Unresolved static ES imports or missing exports in web/src/:\n${importErrors.join('\n')}`
  );
});

// =============================================================================
// 7. Live HTTP Integrity via server.web_server.AssetInkWebServer
// =============================================================================

test('Live server.web_server serves web/index.html, web/help.html, CSS, manifest, assets, and all web/src/**/*.js with HTTP 200 and valid MIME types', async () => {
  const pyCode = [
    'import functools, json, sys',
    'from pathlib import Path',
    'from server import web_server',
    'class QuietHandler(web_server.AssetInkWebHandler):',
    '    def log_message(self, format, *args): pass',
    'srv = web_server.AssetInkWebServer(("127.0.0.1", 0), functools.partial(QuietHandler, directory=sys.argv[1]))',
    'print(json.dumps({"port": srv.server_address[1]}), flush=True)',
    'try:',
    '    srv.serve_forever()',
    'except KeyboardInterrupt:',
    '    pass',
    'finally:',
    '    srv.server_close()',
  ].join('\n');

  const proc = spawn('python3', ['-B', '-c', pyCode, WEB_DIR], {
    cwd: REPO_ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let stderrBuf = '';
  proc.stderr.on('data', (chunk) => {
    stderrBuf += chunk.toString('utf8');
  });

  try {
    const port = await new Promise((resolve, reject) => {
      let stdoutBuf = '';
      const timer = setTimeout(() => {
        reject(new Error(`Timed out starting AssetInkWebServer. stderr: ${stderrBuf}`));
      }, 10000);

      proc.stdout.on('data', (chunk) => {
        stdoutBuf += chunk.toString('utf8');
        const nl = stdoutBuf.indexOf('\n');
        if (nl >= 0) {
          clearTimeout(timer);
          try {
            const parsed = JSON.parse(stdoutBuf.slice(0, nl));
            resolve(parsed.port);
          } catch (err) {
            reject(err);
          }
        }
      });

      proc.once('exit', (code) => {
        clearTimeout(timer);
        reject(new Error(`AssetInkWebServer exited early (${code}). stderr: ${stderrBuf}`));
      });
    });

    const baseUrl = `http://127.0.0.1:${port}`;
    const targetFiles = [
      INDEX_HTML_PATH,
      HELP_HTML_PATH,
      STYLES_CSS_PATH,
      MANIFEST_PATH,
      ...walkFiles(path.join(WEB_DIR, 'assets')),
      ...walkFiles(WEB_SRC_DIR),
    ];

    // Check root `/` serves index.html
    const rootResp = await fetch(`${baseUrl}/`);
    assert.equal(rootResp.status, 200, 'GET / must return HTTP 200');
    assert.match(rootResp.headers.get('content-type') || '', /text\/html/i);

    for (const filePath of targetFiles) {
      const relUrl = '/' + path.relative(WEB_DIR, filePath).split(path.sep).join('/');
      const resp = await fetch(`${baseUrl}${relUrl}`);
      assert.equal(resp.status, 200, `GET ${relUrl} must return HTTP 200`);
      const bodyBuf = Buffer.from(await resp.arrayBuffer());
      const diskBuf = fs.readFileSync(filePath);
      assert.equal(bodyBuf.equals(diskBuf), true, `GET ${relUrl} body must match file on disk byte-for-byte`);

      const ct = resp.headers.get('content-type') || '';
      if (relUrl.endsWith('.js')) {
        assert.match(ct, /javascript/i, `GET ${relUrl} must serve a JavaScript MIME type (got ${ct})`);
      } else if (relUrl.endsWith('.html')) {
        assert.match(ct, /text\/html/i, `GET ${relUrl} must serve text/html (got ${ct})`);
      } else if (relUrl.endsWith('.css')) {
        assert.match(ct, /text\/css/i, `GET ${relUrl} must serve text/css (got ${ct})`);
      }
    }
  } finally {
    proc.kill('SIGTERM');
    await new Promise((resolve) => {
      const t = setTimeout(() => {
        try {
          proc.kill('SIGKILL');
        } catch {
          // Ignore
        }
        resolve();
      }, 2000);
      proc.once('exit', () => {
        clearTimeout(t);
        resolve();
      });
    });
  }
});
