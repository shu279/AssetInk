/**
 * Self-contained Object Palette, SV+Hue Color Picker, and Global Style Prompts UI (Issues #6, #91, #154, #156).
 *
 * `createGlobalPromptPanel(engine)` mounts `#global-prompt-panel` (Global Prompt + Negative Prompt)
 * independently into the Global Prompt studio tab so Palette opens directly on Object Palette
 * without duplicating inputs or resetting prompt state across tab switches.
 *
 * Uses PointerEvent on the SV color canvas so Apple Pencil over Sidecar and Mac trackpad/mouse
 * can smoothly pick Saturation & Value alongside the Hue slider.
 */

import { clamp } from './coordinates.js';
import { TOOLS } from './engine.js';
import { MIN_BRUSH_SIZE, MAX_BRUSH_SIZE } from './stroke.js';
import { hexToHsv, hsvToHex } from './paletteStore.js';
import { setTooltipAttrs } from '../ui/tooltip.js';
import { PROMPT_SUGGESTION_STATUS } from '../editor/promptSuggestionController.js';

const PROMPT_SUGGESTIONS_STYLE_ID = 'assetink-prompt-suggestions-styles';
const PROMPT_SUGGESTIONS_CSS = `
.prompt-suggestions {
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin: 4px 0 6px;
}

.prompt-suggestions.is-hidden,
.prompt-suggestions[hidden] {
  display: none !important;
}

.prompt-suggestions-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: stretch;
}

.prompt-suggestion-chip {
  display: inline-flex;
  align-items: center;
  justify-content: flex-start;
  min-height: 28px;
  max-width: 100%;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid var(--border-strong, #c8cfd9);
  background: var(--bg-surface-2, #f1f3f7);
  color: var(--text, #111827);
  font-family: inherit;
  font-size: 11.5px;
  font-weight: 500;
  line-height: 1.3;
  text-align: left;
  white-space: normal;
  word-break: break-word;
  cursor: pointer;
  touch-action: manipulation;
  transition: background-color 0.12s ease, border-color 0.12s ease, color 0.12s ease, transform 0.08s ease;
}

.prompt-suggestion-chip:hover:not(:disabled) {
  background: var(--accent-soft, rgba(37, 99, 235, 0.11));
  border-color: var(--accent, #2563eb);
  color: var(--accent-hover, #1d4ed8);
}

.prompt-suggestion-chip:focus-visible {
  background: var(--accent-soft, rgba(37, 99, 235, 0.11));
  border-color: var(--accent, #2563eb);
  color: var(--accent-hover, #1d4ed8);
  outline: 2px solid var(--accent-ring, #2563eb);
  outline-offset: 1px;
}

.prompt-suggestion-chip:active:not(:disabled) {
  transform: scale(0.97);
}

.prompt-suggestion-chip:disabled {
  opacity: 0.55;
  cursor: default;
}

@media (max-width: 1180px) {
  .prompt-suggestion-chip {
    min-height: 30px;
    padding: 5px 11px;
  }
}
`;

export function ensurePromptSuggestionStyles(doc) {
  if (!doc || typeof doc.createElement !== 'function') return;
  if (typeof doc.getElementById === 'function' && doc.getElementById(PROMPT_SUGGESTIONS_STYLE_ID)) {
    return;
  }
  const host = doc.head || doc.body || doc.documentElement;
  if (!host || typeof host.appendChild !== 'function') return;
  const styleEl = doc.createElement('style');
  styleEl.id = PROMPT_SUGGESTIONS_STYLE_ID;
  styleEl.textContent = PROMPT_SUGGESTIONS_CSS;
  host.appendChild(styleEl);
}

export function isPromptSuggestionsSupported(capabilities) {
  return Boolean(
    capabilities &&
    typeof capabilities === 'object' &&
    capabilities.features &&
    capabilities.features.prompt_suggestions === true &&
    !(
      capabilities.prompt_suggestions &&
      typeof capabilities.prompt_suggestions === 'object' &&
      capabilities.prompt_suggestions.supported === false
    )
  );
}

function isDescendantNode(parent, node) {
  let cur = node;
  while (cur) {
    if (cur === parent) return true;
    cur = cur.parentNode;
  }
  return false;
}

export function createSuggestionChipsContainer(
  doc,
  { id, fieldKind, ariaLabel, groupAriaLabel }
) {
  const container = doc.createElement('div');
  container.id = id;
  container.className = 'prompt-suggestions is-hidden';
  container.setAttribute('data-field-kind', fieldKind);
  container.setAttribute('role', 'region');
  container.setAttribute('aria-label', ariaLabel);
  container.hidden = true;
  container.setAttribute('hidden', '');
  container.setAttribute('aria-hidden', 'true');

  const chipsEl = doc.createElement('div');
  chipsEl.id = `${id}-chips`;
  chipsEl.className = 'prompt-suggestions-chips';
  chipsEl.setAttribute('role', 'group');
  chipsEl.setAttribute('aria-label', groupAriaLabel);
  container.appendChild(chipsEl);

  return { container, chipsEl };
}

export function renderSuggestionChips(
  containerEl,
  chipsEl,
  doc,
  { suggestions = [], fieldKind = 'material', visible = false, onSelect = null } = {}
) {
  if (!containerEl || !chipsEl) return;
  const cleanItems = Array.isArray(suggestions)
    ? suggestions.filter((s) => typeof s === 'string' && s.trim().length > 0)
    : [];

  if (!visible || cleanItems.length === 0) {
    if (chipsEl.dataset) {
      chipsEl.dataset.sig = '';
    }
    chipsEl.innerHTML = '';
    containerEl.classList.add('is-hidden');
    containerEl.hidden = true;
    containerEl.setAttribute('hidden', '');
    containerEl.setAttribute('aria-hidden', 'true');
    return;
  }

  containerEl.classList.remove('is-hidden');
  containerEl.hidden = false;
  containerEl.removeAttribute('hidden');
  containerEl.setAttribute('aria-hidden', 'false');

  const nextSig = `${fieldKind}|${cleanItems.join('\u0000')}`;
  if (chipsEl.dataset && chipsEl.dataset.sig === nextSig && chipsEl.children.length === cleanItems.length) {
    return;
  }

  chipsEl.innerHTML = '';
  if (chipsEl.dataset) {
    chipsEl.dataset.sig = nextSig;
  }

  cleanItems.forEach((phrase, index) => {
    const btn = doc.createElement('button');
    btn.type = 'button';
    btn.className = 'prompt-suggestion-chip';
    btn.textContent = phrase;
    btn.setAttribute('data-field-kind', fieldKind);
    btn.setAttribute('data-suggestion-index', String(index));
    btn.setAttribute('aria-label', `Append suggestion: ${phrase}`);
    setTooltipAttrs(btn, {
      title: 'Append Suggestion',
      desc: `Tap to append "${phrase}" to the prompt`,
      placement: 'top',
    });

    btn.addEventListener('pointerdown', (e) => {
      if (e && typeof e.preventDefault === 'function') {
        e.preventDefault();
      }
    });

    btn.addEventListener('click', (e) => {
      if (e && typeof e.preventDefault === 'function') e.preventDefault();
      if (typeof onSelect === 'function') {
        onSelect(index, phrase);
      }
    });

    btn.addEventListener('keydown', (e) => {
      if (!e) return;
      if (e.key === 'Enter' || e.key === ' ' || e.code === 'Space') {
        if (typeof e.preventDefault === 'function') e.preventDefault();
        if (typeof e.stopPropagation === 'function') e.stopPropagation();
        if (!e.repeat && typeof onSelect === 'function') {
          onSelect(index, phrase);
        }
      }
    });

    btn.addEventListener('keyup', (e) => {
      if (!e) return;
      if (e.key === ' ' || e.code === 'Space') {
        if (typeof e.preventDefault === 'function') e.preventDefault();
        if (typeof e.stopPropagation === 'function') e.stopPropagation();
      }
    });

    chipsEl.appendChild(btn);
  });
}

export function attachPalettePromptSuggestions(root, options = {}) {
  if (!root || typeof root.getElementById !== 'function') {
    return () => {};
  }
  const section = root.getElementById('object-palette-panel');
  if (section && typeof section._assetInkAttachPromptSuggestions === 'function') {
    return section._assetInkAttachPromptSuggestions(options);
  }
  return () => {};
}

export function createGlobalPromptPanel(engine) {
  const paletteStore = engine.paletteStore;
  const doc = (engine && engine.displayCanvas && engine.displayCanvas.ownerDocument) || document;
  ensurePromptSuggestionStyles(doc);

  const globalSection = doc.createElement('section');
  globalSection.className = 'panel palette-global-panel';
  globalSection.id = 'global-prompt-panel';
  globalSection.setAttribute('aria-label', 'Global style prompts');

  const globalTitle = doc.createElement('h2');
  globalTitle.className = 'panel-title';
  globalTitle.textContent = 'Global Style Prompts';

  const globalPromptWrap = doc.createElement('label');
  globalPromptWrap.className = 'palette-field';
  const globalPromptLabel = doc.createElement('span');
  globalPromptLabel.textContent = 'Global Prompt';
  const globalPromptInput = doc.createElement('textarea');
  globalPromptInput.id = 'input-global-prompt';
  globalPromptInput.className = 'palette-textarea';
  globalPromptInput.rows = 2;
  globalPromptInput.placeholder = 'Stylized game prop, clean shading...';
  globalPromptWrap.appendChild(globalPromptLabel);
  globalPromptWrap.appendChild(globalPromptInput);

  const globalSuggest = createSuggestionChipsContainer(doc, {
    id: 'global-prompt-suggestions',
    fieldKind: 'global',
    ariaLabel: 'Global prompt suggestions',
    groupAriaLabel: 'Global prompt suggestion chips',
  });

  const negPromptWrap = doc.createElement('label');
  negPromptWrap.className = 'palette-field';
  const negPromptLabel = doc.createElement('span');
  negPromptLabel.textContent = 'Negative Prompt';
  const negPromptInput = doc.createElement('textarea');
  negPromptInput.id = 'input-negative-prompt';
  negPromptInput.className = 'palette-textarea';
  negPromptInput.rows = 2;
  negPromptInput.placeholder = 'blurry, watermark, text...';
  negPromptWrap.appendChild(negPromptLabel);
  negPromptWrap.appendChild(negPromptInput);

  globalSection.appendChild(globalTitle);
  globalSection.appendChild(globalPromptWrap);
  globalSection.appendChild(globalSuggest.container);
  globalSection.appendChild(negPromptWrap);

  // Japanese IME composition-safe + change fallback text wiring
  let globalComposing = false;
  let negComposing = false;

  const commitGlobalPrompt = () => {
    paletteStore.setGlobalPrompt(globalPromptInput.value);
  };
  const commitNegPrompt = () => {
    paletteStore.setNegativePrompt(negPromptInput.value);
  };

  globalPromptInput.addEventListener('compositionstart', () => {
    globalComposing = true;
  });
  globalPromptInput.addEventListener('compositionend', () => {
    globalComposing = false;
    commitGlobalPrompt();
  });
  globalPromptInput.addEventListener('input', (e) => {
    if (globalComposing || (e && e.isComposing)) return;
    commitGlobalPrompt();
  });
  globalPromptInput.addEventListener('change', commitGlobalPrompt);

  negPromptInput.addEventListener('compositionstart', () => {
    negComposing = true;
  });
  negPromptInput.addEventListener('compositionend', () => {
    negComposing = false;
    commitNegPrompt();
  });
  negPromptInput.addEventListener('input', (e) => {
    if (negComposing || (e && e.isComposing)) return;
    commitNegPrompt();
  });
  negPromptInput.addEventListener('change', commitNegPrompt);

  function render(event) {
    const state = paletteStore.getState();
    const forceSync = Boolean(event && event.type === 'palette:restore');
    if (
      (forceSync || doc.activeElement !== globalPromptInput) &&
      globalPromptInput.value !== state.globalPrompt
    ) {
      globalPromptInput.value = state.globalPrompt;
    }
    if (
      (forceSync || doc.activeElement !== negPromptInput) &&
      negPromptInput.value !== state.negativePrompt
    ) {
      negPromptInput.value = state.negativePrompt;
    }
  }

  const unsubPalette = paletteStore.subscribe(render);
  render({ type: 'palette:restore' });

  return {
    element: globalSection,
    destroy() {
      unsubPalette();
    },
  };
}

function createBrushControl(doc, { id, label, min, max, preview, description, onChange }) {
  const block = doc.createElement('div');
  block.className = 'control-block';
  const header = doc.createElement('div');
  header.className = 'control-header';
  const caption = doc.createElement('label');
  caption.htmlFor = id;
  caption.textContent = label;
  if (description) setTooltipAttrs(caption, { title: label, desc: description, placement: 'left' });
  header.appendChild(caption);

  const slider = doc.createElement('input');
  slider.type = 'range';
  slider.id = id;
  const number = doc.createElement('input');
  number.type = 'number';
  number.id = `${id}-num`;
  number.className = 'num-input';
  number.setAttribute('aria-label', label);
  for (const input of [slider, number]) {
    input.min = String(min);
    input.max = String(max);
    input.step = '1';
  }

  if (preview) {
    const inline = doc.createElement('div');
    inline.className = 'size-inline';
    inline.appendChild(preview);
    inline.appendChild(number);
    header.appendChild(inline);
  } else {
    header.appendChild(number);
  }
  block.appendChild(header);
  block.appendChild(slider);

  slider.addEventListener('input', () => onChange(Number(slider.value)));
  number.addEventListener('change', () => {
    const value = number.value === '' ? Number(slider.value) : clamp(Number(number.value), min, max);
    number.value = String(Math.round(value));
    onChange(Number(number.value));
  });

  let lastValue;
  function sync(value) {
    const rounded = Math.round(value);
    if (lastValue === rounded) return;
    lastValue = rounded;
    slider.value = String(rounded);
    number.value = slider.value;
  }
  return { block, sync };
}

function createTrashIcon(doc) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = doc.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '15');
  svg.setAttribute('height', '15');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  const path = doc.createElementNS(ns, 'path');
  path.setAttribute('d', 'M3 6h18M9 6V3h6v3M5 6l1 13a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2l1-13M10 10v7m4-7v7');
  svg.appendChild(path);
  return svg;
}

export function createPalettePanel(
  engine,
  {
    includeGlobalPrompts = true,
    brushPanel = null,
    promptSuggestions = null,
    connectionManager = null,
    getProjectContext = null,
  } = {}
) {
  const paletteStore = engine.paletteStore;
  const doc = (engine && engine.displayCanvas && engine.displayCanvas.ownerDocument) || document;
  ensurePromptSuggestionStyles(doc);

  const wrapper = doc.createElement('div');
  wrapper.className = 'palette-stack';

  const globalPanel = includeGlobalPrompts ? createGlobalPromptPanel(engine) : null;

  // --- Object Palette & SV+Hue Color Picker ---
  const section = doc.createElement('section');
  section.className = 'panel palette-panel';
  section.id = 'object-palette-panel';
  section.setAttribute('aria-label', 'Object');

  const header = doc.createElement('div');
  header.className = 'panel-header-row';

  const title = doc.createElement('h2');
  title.className = 'panel-title';
  title.textContent = 'Object';
  const count = doc.createElement('span');
  count.className = 'object-count';
  header.appendChild(title);
  header.appendChild(count);

  const addBtn = doc.createElement('button');
  addBtn.type = 'button';
  addBtn.className = 'btn list-add-btn';
  addBtn.id = 'btn-material-add';
  addBtn.textContent = '+';
  setTooltipAttrs(addBtn, {
    title: 'Add Material',
    desc: 'Create a new object material using the current color (up to 16)',
    placement: 'left',
  });

  const feedbackEl = doc.createElement('div');
  feedbackEl.className = 'layers-feedback';
  feedbackEl.id = 'palette-feedback';
  feedbackEl.setAttribute('role', 'status');

  const listEl = doc.createElement('ul');
  listEl.className = 'material-list';
  listEl.id = 'material-list';

  // Active Material Editor
  const editor = doc.createElement('div');
  editor.className = 'material-editor';

  const promptField = doc.createElement('label');
  promptField.className = 'palette-field';
  const promptLabel = doc.createElement('span');
  promptLabel.textContent = 'Description';
  const promptInput = doc.createElement('textarea');
  promptInput.id = 'input-material-prompt';
  promptInput.className = 'palette-textarea';
  promptInput.rows = 2;
  promptField.appendChild(promptLabel);
  promptField.appendChild(promptInput);

  const matSuggest = createSuggestionChipsContainer(doc, {
    id: 'material-prompt-suggestions',
    fieldKind: 'material',
    ariaLabel: 'Material prompt suggestions',
    groupAriaLabel: 'Material prompt suggestion chips',
  });

  // Interactive SV Panel + Hue Slider
  const pickerBlock = doc.createElement('div');
  pickerBlock.className = 'hsv-picker';

  const svWrap = doc.createElement('div');
  svWrap.className = 'sv-canvas-wrap';
  const svCanvas = doc.createElement('canvas');
  svCanvas.id = 'sv-picker-canvas';
  svCanvas.className = 'sv-canvas';
  svCanvas.width = 220;
  svCanvas.height = 110;
  svWrap.appendChild(svCanvas);

  const hueRow = doc.createElement('div');
  hueRow.className = 'hue-row';
  const hueLabel = doc.createElement('label');
  hueLabel.htmlFor = 'input-hue-slider';
  hueLabel.textContent = 'Hue';
  const hueSlider = doc.createElement('input');
  hueSlider.type = 'range';
  hueSlider.id = 'input-hue-slider';
  hueSlider.className = 'hue-slider';
  hueSlider.min = '0';
  hueSlider.max = '359';
  hueSlider.step = '1';
  hueSlider.value = '28';
  hueRow.appendChild(hueLabel);
  hueRow.appendChild(hueSlider);

  const colorInfoRow = doc.createElement('div');
  colorInfoRow.className = 'hsv-info-row';
  const colorChip = doc.createElement('input');
  colorChip.type = 'color';
  colorChip.id = 'input-material-color';
  colorChip.className = 'hsv-color-chip';
  colorChip.setAttribute('aria-label', 'Object color');
  const hsvReadout = doc.createElement('code');
  hsvReadout.id = 'hsv-hex-readout';
  hsvReadout.textContent = '#8B5A2B';
  colorInfoRow.appendChild(colorChip);
  colorInfoRow.appendChild(hsvReadout);

  const addSwatchBtn = doc.createElement('button');
  addSwatchBtn.type = 'button';
  addSwatchBtn.id = 'btn-add-material-color';
  addSwatchBtn.className = 'material-swatch-add-btn';
  addSwatchBtn.textContent = '+';
  setTooltipAttrs(addSwatchBtn, {
    title: 'Add Color',
    placement: 'top',
  });

  const matSwatches = doc.createElement('div');
  matSwatches.className = 'material-swatches';
  matSwatches.id = 'material-swatches';
  matSwatches.setAttribute('role', 'group');
  matSwatches.setAttribute('aria-label', 'Saved object colors');

  pickerBlock.appendChild(svWrap);
  pickerBlock.appendChild(hueRow);
  pickerBlock.appendChild(colorInfoRow);
  pickerBlock.appendChild(matSwatches);

  const opacity = createBrushControl(doc, {
    id: 'input-material-opacity',
    label: 'Opacity (%)',
    min: 1,
    max: 100,
    onChange(percent) {
      const active = paletteStore.getActiveMaterial();
      if (active) engine.updateMaterial(active.id, { opacity: percent / 100 });
    },
  });

  const sizeDot = doc.createElement('span');
  sizeDot.id = 'size-preview-dot';
  sizeDot.className = 'size-preview-dot';
  sizeDot.setAttribute('aria-hidden', 'true');
  const size = createBrushControl(doc, {
    id: 'input-size',
    label: 'Size (px)',
    min: MIN_BRUSH_SIZE,
    max: MAX_BRUSH_SIZE,
    preview: sizeDot,
    onChange: (px) => engine.setBrushSize(px),
  });

  const tolerance = createBrushControl(doc, {
    id: 'input-fill-tolerance',
    label: 'Fill Tolerance',
    description: 'Color and alpha similarity range (0–255) for Paint Bucket fills',
    min: 0,
    max: 255,
    onChange: (value) => engine.setFillTolerance(value),
  });

  const overlayLabel = doc.createElement('label');
  overlayLabel.className = 'checkbox-row palette-overlay-toggle';
  const overlayCb = doc.createElement('input');
  overlayCb.type = 'checkbox';
  overlayCb.id = 'input-show-semantic-overlay';
  const overlayText = doc.createElement('span');
  overlayText.textContent = 'Highlight Objects';
  setTooltipAttrs(overlayLabel, {
    title: overlayText.textContent,
    desc: 'Highlight each object on the active layer in a different color without changing your artwork.',
    placement: 'left',
  });
  overlayLabel.appendChild(overlayCb);
  overlayLabel.appendChild(overlayText);

  editor.appendChild(pickerBlock);
  editor.appendChild(promptField);
  editor.appendChild(matSuggest.container);
  editor.appendChild(opacity.block);
  editor.appendChild(size.block);
  editor.appendChild(tolerance.block);
  editor.appendChild(overlayLabel);
  if (brushPanel) editor.appendChild(brushPanel);

  const listScroll = doc.createElement('div');
  listScroll.className = 'material-list-scroll';
  listScroll.appendChild(listEl);
  listScroll.appendChild(addBtn);

  section.appendChild(header);
  section.appendChild(listScroll);
  section.appendChild(feedbackEl);
  section.appendChild(editor);

  if (globalPanel) {
    wrapper.appendChild(globalPanel.element);
  }
  wrapper.appendChild(section);

  // Local HSV state (preserves Hue cleanly when S=0 or V=0!)
  let currentHsv = { h: 28, s: 0.69, v: 0.55 };
  let lastMaterialId = null;
  let lastColorHex = null;
  let svDraggingPointerId = null;
  let pendingAddFromPicker = null;
  let openingPickerFromAdd = false;

  const svCtx = svCanvas.getContext('2d');

  function drawSvCanvas() {
    const w = svCanvas.width;
    const h = svCanvas.height;
    svCtx.clearRect(0, 0, w, h);

    // Base hue fill
    svCtx.fillStyle = hsvToHex(currentHsv.h, 1, 1);
    svCtx.fillRect(0, 0, w, h);

    // Horizontal white -> transparent saturation gradient
    const satGrad = svCtx.createLinearGradient(0, 0, w, 0);
    satGrad.addColorStop(0, 'rgba(255,255,255,1)');
    satGrad.addColorStop(1, 'rgba(255,255,255,0)');
    svCtx.fillStyle = satGrad;
    svCtx.fillRect(0, 0, w, h);

    // Vertical transparent -> black value gradient
    const valGrad = svCtx.createLinearGradient(0, 0, 0, h);
    valGrad.addColorStop(0, 'rgba(0,0,0,0)');
    valGrad.addColorStop(1, 'rgba(0,0,0,1)');
    svCtx.fillStyle = valGrad;
    svCtx.fillRect(0, 0, w, h);

    // Indicator circle
    const cx = clamp(currentHsv.s, 0, 1) * w;
    const cy = (1 - clamp(currentHsv.v, 0, 1)) * h;
    svCtx.save();
    svCtx.beginPath();
    svCtx.arc(cx, cy, 6, 0, Math.PI * 2);
    svCtx.strokeStyle = '#000000';
    svCtx.lineWidth = 2.5;
    svCtx.stroke();
    svCtx.beginPath();
    svCtx.arc(cx, cy, 6, 0, Math.PI * 2);
    svCtx.strokeStyle = '#ffffff';
    svCtx.lineWidth = 1.5;
    svCtx.stroke();
    svCtx.restore();
  }

  function applyHsvToActiveMaterial() {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    const hex = hsvToHex(currentHsv.h, currentHsv.s, currentHsv.v);
    lastColorHex = hex;
    engine.updateMaterial(active.id, { color: hex });
  }

  function updateSvFromPointerEvent(e) {
    const rect = svCanvas.getBoundingClientRect();
    const width = Math.max(1, rect.width || svCanvas.width);
    const height = Math.max(1, rect.height || svCanvas.height);
    const s = clamp((e.clientX - rect.left) / width, 0, 1);
    const v = clamp(1 - (e.clientY - rect.top) / height, 0, 1);
    currentHsv = { h: currentHsv.h, s, v };
    drawSvCanvas();
    applyHsvToActiveMaterial();
  }

  svCanvas.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    pendingAddFromPicker = null;
    svDraggingPointerId = e.pointerId;
    if (typeof svCanvas.setPointerCapture === 'function') {
      try {
        svCanvas.setPointerCapture(e.pointerId);
      } catch {
        // Ignore on synthetic events.
      }
    }
    updateSvFromPointerEvent(e);
  });

  svCanvas.addEventListener('pointermove', (e) => {
    if (svDraggingPointerId !== e.pointerId) return;
    e.preventDefault();
    updateSvFromPointerEvent(e);
  });

  const endSvDrag = (e) => {
    if (svDraggingPointerId !== e.pointerId) return;
    svDraggingPointerId = null;
    if (typeof svCanvas.releasePointerCapture === 'function') {
      try {
        svCanvas.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore.
      }
    }
  };
  svCanvas.addEventListener('pointerup', endSvDrag);
  svCanvas.addEventListener('pointercancel', endSvDrag);

  hueSlider.addEventListener('input', () => {
    pendingAddFromPicker = null;
    currentHsv = { ...currentHsv, h: clamp(Number(hueSlider.value) || 0, 0, 359) };
    drawSvCanvas();
    applyHsvToActiveMaterial();
  });

  function openColorPicker(inputEl) {
    openingPickerFromAdd = true;
    try {
      if (typeof inputEl.showPicker === 'function') {
        try {
          inputEl.showPicker();
          return;
        } catch {
          // Fall back to click() when showPicker is unsupported or blocked.
        }
      }
      inputEl.click();
    } finally {
      openingPickerFromAdd = false;
    }
  }

  function handleAddSwatchAction() {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    if (!active.paletteColors.includes(active.color)) {
      pendingAddFromPicker = null;
      engine.addMaterialPaletteColor(active.id, active.color);
      return;
    }
    pendingAddFromPicker = {
      materialId: active.id,
      previousColor: active.color,
    };
    if (colorChip.value.toUpperCase() !== active.color) {
      colorChip.value = active.color;
    }
    openColorPicker(colorChip);
  }

  const cancelPendingPickerIfDirect = () => {
    if (!openingPickerFromAdd) {
      pendingAddFromPicker = null;
    }
  };
  colorChip.addEventListener('pointerdown', cancelPendingPickerIfDirect);
  colorChip.addEventListener('mousedown', cancelPendingPickerIfDirect);
  colorChip.addEventListener('keydown', cancelPendingPickerIfDirect);
  colorChip.addEventListener('click', cancelPendingPickerIfDirect);

  colorChip.addEventListener('input', () => {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    if (pendingAddFromPicker && pendingAddFromPicker.materialId === active.id) {
      // Mid-adjustment inside picker opened via '+': never add swatches or clobber selection until confirmed.
      return;
    }
    pendingAddFromPicker = null;
    engine.updateMaterial(active.id, { color: colorChip.value });
  });

  colorChip.addEventListener('change', () => {
    const active = paletteStore.getActiveMaterial();
    const pending = pendingAddFromPicker;
    pendingAddFromPicker = null;
    if (!active) return;
    if (pending && pending.materialId === active.id) {
      engine.addMaterialPaletteColor(active.id, colorChip.value);
      return;
    }
    engine.updateMaterial(active.id, { color: colorChip.value });
  });

  colorChip.addEventListener('cancel', () => {
    pendingAddFromPicker = null;
    const active = paletteStore.getActiveMaterial();
    if (active && colorChip.value.toUpperCase() !== active.color) {
      colorChip.value = active.color;
    }
  });

  addSwatchBtn.addEventListener('click', handleAddSwatchAction);
  addSwatchBtn.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ' || e.code === 'Space') {
      e.preventDefault();
      e.stopPropagation();
      if (!e.repeat) {
        handleAddSwatchAction();
      }
    }
  });
  addSwatchBtn.addEventListener('keyup', (e) => {
    if (e.key === ' ' || e.code === 'Space') {
      e.preventDefault();
      e.stopPropagation();
    }
  });

  // Material text input wiring (Japanese IME composition-safe + change fallback)
  let nameEdit = null;
  let promptComposing = false;
  let promptFocused = false;
  let suggestionController = null;
  let suggestionConnManager = null;
  let suggestionGetProjectContext = null;
  let unsubSuggestionController = null;
  let unsubSuggestionConn = null;
  let lastCommittedNameTriggerKey = null;
  let lastReadyMaterialSnapshot = null;
  let lastMaterialAppliedCount = -1;

  function isMaterialSuggestionsEnabled() {
    if (!suggestionController) return false;
    if (suggestionConnManager) {
      return (
        Boolean(
          typeof suggestionConnManager.isConnected === 'function' &&
            suggestionConnManager.isConnected()
        ) && isPromptSuggestionsSupported(suggestionConnManager.capabilities)
      );
    }
    return true;
  }

  function readLiveProjectContext(fallbackState = null) {
    if (typeof suggestionGetProjectContext === 'function') {
      const ctx = suggestionGetProjectContext();
      if (ctx && typeof ctx === 'object') {
        return {
          projectId: ctx.projectId ?? null,
          projectSwitchEpoch: Number.isInteger(ctx.projectSwitchEpoch) ? ctx.projectSwitchEpoch : 0,
        };
      }
    }
    return {
      projectId: fallbackState ? fallbackState.projectId ?? null : null,
      projectSwitchEpoch:
        fallbackState && Number.isInteger(fallbackState.projectSwitchEpoch)
          ? fallbackState.projectSwitchEpoch
          : 0,
    };
  }

  function buildMaterialSuggestionContext() {
    const active = paletteStore.getActiveMaterial();
    const state = suggestionController ? suggestionController.getState() : null;
    const proj = readLiveProjectContext(state);
    return {
      fieldKind: 'material',
      materialId: active ? active.id : null,
      materialName: active?.name || '',
      currentText: promptInput.value,
      globalStyle: paletteStore.globalPrompt || '',
      projectId: proj.projectId,
      projectSwitchEpoch: proj.projectSwitchEpoch,
    };
  }

  function handleMaterialChipSelect(index) {
    if (!suggestionController || !isMaterialSuggestionsEnabled()) return;
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    const ctx = buildMaterialSuggestionContext();
    const res = suggestionController.selectSuggestion(index, ctx);
    if (res && res.applied) {
      lastReadyMaterialSnapshot = null;
      promptInput.value = res.nextText;
      engine.updateMaterial(active.id, { prompt: res.nextText });
    }
  }

  function renderMaterialSuggestions(stateInput = null) {
    const state =
      stateInput || (suggestionController ? suggestionController.getState() : null);
    const active = paletteStore.getActiveMaterial();
    const enabled = isMaterialSuggestionsEnabled();
    const proj = readLiveProjectContext(state);

    if (
      state &&
      state.status === PROMPT_SUGGESTION_STATUS.READY &&
      state.fieldKind === 'material' &&
      active &&
      state.materialId === active.id &&
      state.stats &&
      state.stats.responsesApplied !== lastMaterialAppliedCount
    ) {
      lastMaterialAppliedCount = state.stats.responsesApplied;
      lastReadyMaterialSnapshot = {
        materialId: active.id,
        materialName: active.name,
        text: promptInput.value,
        projectId: proj.projectId,
        projectSwitchEpoch: proj.projectSwitchEpoch,
      };
    }

    const projectMatches = Boolean(
      state &&
        state.projectId === proj.projectId &&
        state.projectSwitchEpoch === proj.projectSwitchEpoch
    );
    const snapshotMatches = Boolean(
      lastReadyMaterialSnapshot &&
        active &&
        lastReadyMaterialSnapshot.materialId === active.id &&
        lastReadyMaterialSnapshot.materialName === active.name &&
        lastReadyMaterialSnapshot.text === promptInput.value &&
        lastReadyMaterialSnapshot.projectId === proj.projectId &&
        lastReadyMaterialSnapshot.projectSwitchEpoch === proj.projectSwitchEpoch
    );

    const visible = Boolean(
      enabled &&
        state &&
        state.supported !== false &&
        state.status === PROMPT_SUGGESTION_STATUS.READY &&
        state.fieldKind === 'material' &&
        active &&
        state.materialId === active.id &&
        !promptComposing &&
        !state.isComposing &&
        projectMatches &&
        snapshotMatches &&
        Array.isArray(state.suggestions) &&
        state.suggestions.length === 3
    );

    renderSuggestionChips(matSuggest.container, matSuggest.chipsEl, doc, {
      suggestions: visible ? state.suggestions : [],
      fieldKind: 'material',
      visible,
      onSelect: handleMaterialChipSelect,
    });
  }

  function detachPromptSuggestions() {
    if (unsubSuggestionController) {
      unsubSuggestionController();
      unsubSuggestionController = null;
    }
    if (unsubSuggestionConn) {
      unsubSuggestionConn();
      unsubSuggestionConn = null;
    }
    suggestionController = null;
    suggestionConnManager = null;
    suggestionGetProjectContext = null;
    lastCommittedNameTriggerKey = null;
    lastReadyMaterialSnapshot = null;
    lastMaterialAppliedCount = -1;
    renderMaterialSuggestions(null);
  }

  function attachPromptSuggestions({
    promptSuggestions: nextController = null,
    connectionManager: nextConnManager = null,
    getProjectContext: nextGetProjectContext = null,
  } = {}) {
    detachPromptSuggestions();
    suggestionController = nextController || null;
    suggestionConnManager = nextConnManager || null;
    suggestionGetProjectContext =
      typeof nextGetProjectContext === 'function' ? nextGetProjectContext : null;

    if (suggestionController && typeof suggestionController.subscribe === 'function') {
      unsubSuggestionController = suggestionController.subscribe((st) => {
        renderMaterialSuggestions(st);
      });
    }
    if (suggestionConnManager && typeof suggestionConnManager.subscribe === 'function') {
      unsubSuggestionConn = suggestionConnManager.subscribe(() => {
        if (!isMaterialSuggestionsEnabled()) {
          lastCommittedNameTriggerKey = null;
          lastReadyMaterialSnapshot = null;
        }
        renderMaterialSuggestions();
      });
    }
    renderMaterialSuggestions();
    return detachPromptSuggestions;
  }

  section._assetInkAttachPromptSuggestions = attachPromptSuggestions;

  const commitMaterialPrompt = () => {
    const active = paletteStore.getActiveMaterial();
    if (active) {
      engine.updateMaterial(active.id, { prompt: promptInput.value });
    }
  };

  function triggerMaterialNameSuggestions() {
    if (!suggestionController || !isMaterialSuggestionsEnabled()) {
      renderMaterialSuggestions();
      return;
    }
    const ctx = buildMaterialSuggestionContext();
    const connEpoch =
      suggestionConnManager && typeof suggestionConnManager.getConnectionEpoch === 'function'
        ? suggestionConnManager.getConnectionEpoch()
        : 0;
    const key = `${connEpoch}|${ctx.projectSwitchEpoch}|${ctx.materialId}|${ctx.materialName}|${ctx.currentText}`;
    const st = suggestionController.getState();
    if (
      lastCommittedNameTriggerKey === key &&
      st.fieldKind === 'material' &&
      st.materialId === ctx.materialId &&
      (st.status === PROMPT_SUGGESTION_STATUS.LOADING ||
        st.status === PROMPT_SUGGESTION_STATUS.READY)
    ) {
      return;
    }
    lastCommittedNameTriggerKey = key;
    lastReadyMaterialSnapshot = null;
    suggestionController.handleMaterialNameCommitted(ctx, { immediate: true });
  }

  const handlePromptFocus = () => {
    if (promptFocused) return;
    promptFocused = true;
    if (!suggestionController || !isMaterialSuggestionsEnabled()) {
      renderMaterialSuggestions();
      return;
    }
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    const ctx = buildMaterialSuggestionContext();
    const st = suggestionController.getState();
    const alreadyCurrent =
      st.fieldKind === 'material' &&
      st.materialId === ctx.materialId &&
      (st.status === PROMPT_SUGGESTION_STATUS.READY ||
        st.status === PROMPT_SUGGESTION_STATUS.LOADING) &&
      lastReadyMaterialSnapshot &&
      lastReadyMaterialSnapshot.materialId === ctx.materialId &&
      lastReadyMaterialSnapshot.text === ctx.currentText &&
      lastReadyMaterialSnapshot.materialName === ctx.materialName &&
      lastReadyMaterialSnapshot.projectSwitchEpoch === ctx.projectSwitchEpoch;
    if (alreadyCurrent) return;
    suggestionController.handleFieldOpen(ctx, { immediate: true });
  };

  const handlePromptBlur = (e) => {
    if (!promptFocused) return;
    promptFocused = false;
    if (!suggestionController) return;
    const related = e && e.relatedTarget;
    if (related && isDescendantNode(matSuggest.container, related)) {
      return;
    }
    suggestionController.handleFieldBlur();
  };

  promptInput.addEventListener('focus', handlePromptFocus);
  promptInput.addEventListener('focusin', handlePromptFocus);
  promptInput.addEventListener('blur', handlePromptBlur);
  promptInput.addEventListener('focusout', handlePromptBlur);

  promptInput.addEventListener('compositionstart', () => {
    promptComposing = true;
    lastReadyMaterialSnapshot = null;
    if (suggestionController && isMaterialSuggestionsEnabled()) {
      suggestionController.handleCompositionStart(buildMaterialSuggestionContext());
    } else {
      renderMaterialSuggestions();
    }
  });
  promptInput.addEventListener('compositionend', () => {
    promptComposing = false;
    commitMaterialPrompt();
    lastReadyMaterialSnapshot = null;
    if (suggestionController && isMaterialSuggestionsEnabled()) {
      suggestionController.handleCompositionEnd(buildMaterialSuggestionContext());
    } else {
      renderMaterialSuggestions();
    }
  });
  promptInput.addEventListener('input', (e) => {
    if (promptComposing) {
      if (suggestionController && isMaterialSuggestionsEnabled()) {
        suggestionController.handleInputChange(buildMaterialSuggestionContext());
      }
      return;
    }
    if (e && e.isComposing) return;
    commitMaterialPrompt();
    lastReadyMaterialSnapshot = null;
    if (suggestionController && isMaterialSuggestionsEnabled()) {
      suggestionController.handleInputChange(buildMaterialSuggestionContext());
    } else {
      renderMaterialSuggestions();
    }
  });
  promptInput.addEventListener('change', commitMaterialPrompt);

  overlayCb.addEventListener('change', () => {
    engine.setShowSemanticOverlay(overlayCb.checked);
  });

  let feedbackTimer = null;
  function showFeedback(msg, isError = false) {
    feedbackEl.textContent = msg;
    feedbackEl.classList.toggle('is-error', isError);
    if (feedbackTimer) clearTimeout(feedbackTimer);
    if (msg) {
      feedbackTimer = setTimeout(() => {
        feedbackEl.textContent = '';
        feedbackEl.classList.remove('is-error');
      }, 4000);
    }
  }

  addBtn.addEventListener('click', () => {
    const hex = hsvToHex(currentHsv.h, currentHsv.s, currentHsv.v);
    const res = engine.addMaterial({
      name: `Material ${paletteStore.getMaterials().length + 1}`,
      prompt: '',
      color: hex,
      opacity: 1.0,
    });
    if (!res.ok && res.reason === 'max_materials_reached') {
      showFeedback(`Maximum of ${res.maxMaterials} materials reached.`, true);
    } else if (res.ok) {
      showFeedback('');
      // Reveal the new row without pulling the trailing add button back into view.
      listScroll.scrollTop = Math.max(0, listEl.clientHeight - listScroll.clientHeight);
      if (doc.activeElement === addBtn) rows[rows.length - 1].name.focus({ preventScroll: true });
    }
  });

  function startRename(id, button) {
    if (nameEdit?.id === id) return;
    nameEdit?.cancel();
    if (paletteStore.activeMaterialId !== id) engine.selectMaterial(id);
    const material = paletteStore.getMaterial(id);
    if (!material || paletteStore.activeMaterialId !== id) return;

    const input = doc.createElement('input');
    input.type = 'text';
    input.id = 'input-material-name';
    input.className = 'palette-text-input material-name-input';
    input.setAttribute('aria-label', 'Object name');
    input.setAttribute('autocomplete', 'off');
    input.value = material.name;
    let composing = false;

    function finish(save, restoreFocus = false) {
      // Removing the focused input can fire blur again, even after Escape.
      if (nameEdit?.input !== input) return;
      nameEdit = null;
      const name = input.value.trim();
      button.parentNode.removeChild(input);
      button.hidden = false;
      if (restoreFocus) button.focus();
      if (!save || !name || name === material.name || paletteStore.activeMaterialId !== id) return;
      engine.updateMaterial(id, { name });
      triggerMaterialNameSuggestions();
    }

    nameEdit = { id, input, cancel: () => finish(false) };
    input.addEventListener('click', (e) => e.stopPropagation());
    input.addEventListener('compositionstart', () => { composing = true; });
    input.addEventListener('compositionend', () => { composing = false; });
    input.addEventListener('keydown', (e) => {
      if (composing || e.isComposing || e.keyCode === 229) return;
      if (e.key !== 'Enter' && e.key !== 'Escape') return;
      e.preventDefault();
      e.stopPropagation();
      finish(e.key === 'Enter', true);
    });
    input.addEventListener('change', () => { if (!composing) finish(true); });
    input.addEventListener('blur', () => finish(!composing));
    input.addEventListener('focusout', () => finish(!composing));
    button.hidden = true;
    button.parentNode.appendChild(input);
    input.focus();
    input.select?.();
  }

  function createMaterialRow(id) {
    const li = doc.createElement('li');
    li.className = 'material-item';
    li.dataset.materialId = id;
    const dot = doc.createElement('span');
    dot.className = 'material-color-dot';

    const slot = doc.createElement('span');
    slot.className = 'material-name-slot';
    const name = doc.createElement('button');
    name.type = 'button';
    name.className = 'material-name';
    slot.appendChild(name);
    let lastTap = null;
    const rename = () => {
      lastTap = null;
      startRename(id, name);
    };
    name.addEventListener('dblclick', rename);
    name.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== 'F2') return;
      e.preventDefault();
      e.stopPropagation();
      rename();
    });
    name.addEventListener('click', (e) => {
      // Stylus and touch taps may not produce a native dblclick.
      if (e.pointerType !== 'pen' && e.pointerType !== 'touch') return;
      if (lastTap !== null && e.timeStamp - lastTap < 400) {
        e.stopPropagation();
        rename();
      } else {
        lastTap = e.timeStamp;
      }
    });

    const delBtn = doc.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'material-delete-btn';
    delBtn.appendChild(createTrashIcon(doc));
    setTooltipAttrs(delBtn, {
      title: 'Delete Object',
      disabledDesc: 'At least one object is required',
      placement: 'left',
    });
    delBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      engine.deleteMaterial(id);
    });
    li.appendChild(dot);
    li.appendChild(slot);
    li.appendChild(delBtn);
    li.addEventListener('click', () => engine.selectMaterial(id));
    listEl.appendChild(li);
    return { id, li, dot, name, delBtn };
  }

  let rows = [];
  function render(event) {
    const state = paletteStore.getState();
    const forceSync = Boolean(event && event.type === 'palette:restore');
    count.textContent = `${state.materials.length} / ${state.maxMaterials}`;
    overlayCb.checked = engine.showSemanticOverlay;

    // Preserve the click target between the first click (selection) and dblclick.
    const { materials, activeMaterialId } = state;
    const rebuild = forceSync || rows.length !== materials.length ||
      materials.some((mat, index) => rows[index].id !== mat.id);
    if (rebuild || nameEdit?.id !== activeMaterialId) nameEdit?.cancel();
    if (rebuild) {
      listEl.innerHTML = '';
      rows = materials.map((mat) => createMaterialRow(mat.id));
    }
    materials.forEach((mat, index) => {
      const { li, dot, name, delBtn } = rows[index];
      li.classList.toggle('is-active', mat.id === activeMaterialId);
      dot.style.backgroundColor = mat.color;
      dot.style.opacity = String(mat.opacity);
      name.textContent = mat.name;
      delBtn.disabled = materials.length <= 1;
      delBtn.setAttribute('aria-label', `Delete ${mat.name}`);
    });

    const active = paletteStore.getActiveMaterial();
    if (!active) return;

    const materialSwitched = active.id !== lastMaterialId;
    if (materialSwitched || forceSync) {
      pendingAddFromPicker = null;
      lastCommittedNameTriggerKey = null;
      lastReadyMaterialSnapshot = null;
    }
    if ((materialSwitched || forceSync || doc.activeElement !== promptInput) && promptInput.value !== active.prompt) {
      promptInput.value = active.prompt;
    }
    if (
      materialSwitched &&
      lastMaterialId !== null &&
      suggestionController &&
      !forceSync &&
      suggestionController.getState().fieldKind === 'material'
    ) {
      suggestionController.handleMaterialSwitch(active.id, {
        materialName: active.name,
        currentText: active.prompt,
        globalStyle: paletteStore.globalPrompt || '',
      });
    } else if (suggestionController) {
      renderMaterialSuggestions();
    }

    if (materialSwitched || active.color !== lastColorHex) {
      const hsv = hexToHsv(active.color);
      // Preserve hue when dragging in grayscale unless switching materials
      if (materialSwitched || hsv.s > 1e-4) {
        currentHsv = hsv;
      } else {
        currentHsv = { h: currentHsv.h, s: hsv.s, v: hsv.v };
      }
      lastMaterialId = active.id;
      lastColorHex = active.color;
    }

    hueSlider.value = String(Math.round(currentHsv.h) % 360);
    if (!pendingAddFromPicker && colorChip.value.toUpperCase() !== active.color) {
      colorChip.value = active.color;
    }
    hsvReadout.textContent = active.color;
    addSwatchBtn.disabled = false;
    drawSvCanvas();

    // Multi-color swatches for the active object + single trailing '+' add button
    const hadAddFocus = doc.activeElement === addSwatchBtn;
    matSwatches.innerHTML = '';
    for (const hex of active.paletteColors) {
      const btn = doc.createElement('button');
      btn.type = 'button';
      btn.className = 'material-swatch-btn';
      btn.setAttribute('aria-pressed', String(hex === active.color));
      if (hex === active.color) btn.classList.add('is-selected');
      btn.style.backgroundColor = hex;
      setTooltipAttrs(btn, {
        title: `Saved Swatch ${hex}`,
        desc: 'Click to select, right-click to remove',
        placement: 'top',
      });
      btn.addEventListener('click', () => {
        pendingAddFromPicker = null;
        engine.selectMaterialPaletteColor(active.id, hex);
      });
      btn.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        pendingAddFromPicker = null;
        engine.removeMaterialPaletteColor(active.id, hex);
      });
      matSwatches.appendChild(btn);
    }
    matSwatches.appendChild(addSwatchBtn);
    if (hadAddFocus && !pendingAddFromPicker && typeof addSwatchBtn.focus === 'function') {
      addSwatchBtn.focus();
    }
  }

  function syncBrushControls() {
    // Older projects can restore a brush opacity override after the palette.
    opacity.sync(engine.brushOpacity * 100);
    matSwatches.style.setProperty?.('--swatch-opacity', String(engine.brushOpacity));
    size.sync(engine.brushSize);
    tolerance.sync(engine.fillTolerance);
    const dotPx = clamp(engine.brushSize, 4, 24);
    sizeDot.style.width = sizeDot.style.height = `${dotPx}px`;
    sizeDot.style.backgroundColor = engine.tool === TOOLS.ERASER ? '#dc2626' : engine.brushColor;
    overlayCb.checked = engine.showSemanticOverlay;
  }

  const unsubPalette = paletteStore.subscribe(render);
  const unsubEngine = engine.on('state', syncBrushControls);
  render();
  syncBrushControls();

  if (promptSuggestions) {
    attachPromptSuggestions({
      promptSuggestions,
      connectionManager,
      getProjectContext,
    });
  }

  return {
    element: wrapper,
    attachPromptSuggestions,
    destroy() {
      pendingAddFromPicker = null;
      detachPromptSuggestions();
      delete section._assetInkAttachPromptSuggestions;
      nameEdit?.cancel();
      if (feedbackTimer) clearTimeout(feedbackTimer);
      unsubPalette();
      unsubEngine();
      if (globalPanel) globalPanel.destroy();
    },
  };
}
