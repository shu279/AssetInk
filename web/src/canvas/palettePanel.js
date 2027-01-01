/**
 * Self-contained Object Palette, SV+Hue Color Picker, and Global Style Prompts UI (Issues #6, #91).
 *
 * `createGlobalPromptPanel(engine)` mounts `#global-prompt-panel` (Global Prompt + Negative Prompt)
 * independently into the Global Prompt studio tab so Paint & Palette opens directly on Object Palette
 * without duplicating inputs or resetting prompt state across tab switches.
 *
 * Uses PointerEvent on the SV color canvas so Apple Pencil over Sidecar and Mac trackpad/mouse
 * can smoothly pick Saturation & Value alongside the Hue slider.
 */

import { clamp } from './coordinates.js';
import { stripPngDataUrlPrefix } from './layerStore.js';
import {
  DEFAULT_MATERIAL_REFERENCE_MODE,
  DEFAULT_MATERIAL_REFERENCE_WEIGHT,
  VALID_MATERIAL_REFERENCE_MODES,
  inspectMaterialReferencePngBase64,
} from './materialReferenceHelper.js';
import { hexToHsv, hsvToHex } from './paletteStore.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

const MATERIAL_REF_STYLE_ID = 'assetink-material-ref-styles';
const MATERIAL_REF_MAX_SIDE = 1024;
const MATERIAL_REF_CSS = `
.material-ref-block {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding-top: 8px;
  border-top: 1px solid var(--border, #e5e7eb);
}
.material-ref-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11px;
}
.material-ref-title {
  font-weight: 600;
  color: var(--text-primary, #1f2937);
}
.material-ref-status {
  color: var(--text-muted, #6b7280);
  font-family: var(--font-mono, monospace);
  font-size: 10px;
}
.material-ref-warning {
  padding: 5px 7px;
  border-radius: 6px;
  border: 1px solid #f59e0b;
  background: #fffbeb;
  color: #92400e;
  font-size: 10.5px;
  line-height: 1.35;
}
.material-ref-body {
  display: flex;
  align-items: center;
  gap: 8px;
}
.material-ref-thumb-wrap {
  width: 40px;
  height: 40px;
  flex: 0 0 40px;
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid var(--border, #e5e7eb);
  background: #f8f9fa;
}
.material-ref-thumb {
  width: 100%;
  height: 100%;
  display: block;
  object-fit: cover;
}
.material-ref-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  flex: 1 1 auto;
  min-width: 0;
}
.material-ref-actions .btn {
  flex: 1 1 auto;
  white-space: nowrap;
}
.material-ref-controls {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.material-ref-strength-row,
.material-ref-mode-row {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: var(--text-secondary, #4b5563);
}
.material-ref-strength-row input[type="range"] {
  flex: 1 1 auto;
  min-width: 0;
}
.material-ref-weight-value {
  min-width: 30px;
  text-align: right;
  font-family: var(--font-mono, monospace);
  font-size: 11px;
  color: var(--text-primary, #1f2937);
}
.material-ref-mode-select {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 11px;
  padding: 2px 6px;
  border-radius: 6px;
  border: 1px solid var(--border, #d1d5db);
  background: #ffffff;
  color: var(--text-primary, #1f2937);
}
`;

function ensureMaterialRefStyles(doc) {
  if (!doc || typeof doc.createElement !== 'function') return;
  if (typeof doc.getElementById === 'function' && doc.getElementById(MATERIAL_REF_STYLE_ID)) {
    return;
  }
  const host = doc.head || doc.body || doc.documentElement;
  if (!host || typeof host.appendChild !== 'function') return;
  const styleEl = doc.createElement('style');
  styleEl.id = MATERIAL_REF_STYLE_ID;
  styleEl.textContent = MATERIAL_REF_CSS;
  host.appendChild(styleEl);
}

function bytesToBase64(bytes) {
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('base64');
  }
  let bin = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return globalThis.btoa(bin);
}

function isSupportedMaterialRefFile(file) {
  if (!file || typeof file !== 'object') return false;
  const type = String(file.type || '').toLowerCase();
  if (type === 'image/png' || type === 'image/jpeg' || type === 'image/webp') {
    return true;
  }
  const name = String(file.name || '').toLowerCase();
  return /\.(png|jpe?g|webp)$/.test(name);
}

export function createGlobalPromptPanel(engine) {
  const paletteStore = engine.paletteStore;
  const doc = (engine && engine.displayCanvas && engine.displayCanvas.ownerDocument) || document;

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

export function createPalettePanel(
  engine,
  { includeGlobalPrompts = true, connectionManager = null } = {}
) {
  const paletteStore = engine.paletteStore;
  const doc = (engine && engine.displayCanvas && engine.displayCanvas.ownerDocument) || document;
  ensureMaterialRefStyles(doc);

  const wrapper = doc.createElement('div');
  wrapper.className = 'palette-stack';

  const globalPanel = includeGlobalPrompts ? createGlobalPromptPanel(engine) : null;

  // --- Object Palette & SV+Hue Color Picker ---
  const section = doc.createElement('section');
  section.className = 'panel palette-panel';
  section.id = 'object-palette-panel';
  section.setAttribute('aria-label', 'Object palette');

  const header = doc.createElement('div');
  header.className = 'panel-header-row';

  const title = doc.createElement('h2');
  title.className = 'panel-title';
  title.textContent = 'Object Palette (2 / 16)';

  const headerActions = doc.createElement('div');
  headerActions.className = 'palette-header-actions';

  const overlayLabel = doc.createElement('label');
  overlayLabel.className = 'palette-overlay-toggle';
  setTooltipAttrs(overlayLabel, {
    title: 'Show Material Masks',
    desc: 'Overlay color-coded semantic material masks on the active layer',
    placement: 'left',
  });
  const overlayCb = doc.createElement('input');
  overlayCb.type = 'checkbox';
  overlayCb.id = 'input-show-semantic-overlay';
  overlayCb.checked = engine.showSemanticOverlay;
  const overlayText = doc.createElement('span');
  overlayText.textContent = 'Masks';
  overlayLabel.appendChild(overlayCb);
  overlayLabel.appendChild(overlayText);

  const addBtn = doc.createElement('button');
  addBtn.type = 'button';
  addBtn.className = 'btn btn-xs btn-primary';
  addBtn.id = 'btn-material-add';
  addBtn.textContent = '+ Material';
  setTooltipAttrs(addBtn, {
    title: 'Add Material',
    desc: 'Create a new object material using the current color (up to 16)',
    placement: 'left',
  });

  headerActions.appendChild(overlayLabel);
  headerActions.appendChild(addBtn);
  header.appendChild(title);
  header.appendChild(headerActions);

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

  const nameField = doc.createElement('label');
  nameField.className = 'palette-field';
  const nameLabel = doc.createElement('span');
  nameLabel.textContent = 'Material Name';
  const nameInput = doc.createElement('input');
  nameInput.type = 'text';
  nameInput.id = 'input-material-name';
  nameInput.className = 'palette-text-input';
  nameField.appendChild(nameLabel);
  nameField.appendChild(nameInput);

  const promptField = doc.createElement('label');
  promptField.className = 'palette-field';
  const promptLabel = doc.createElement('span');
  promptLabel.textContent = 'Material Prompt';
  const promptInput = doc.createElement('textarea');
  promptInput.id = 'input-material-prompt';
  promptInput.className = 'palette-textarea';
  promptInput.rows = 2;
  promptField.appendChild(promptLabel);
  promptField.appendChild(promptInput);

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
  const addSwatchBtn = doc.createElement('button');
  addSwatchBtn.type = 'button';
  addSwatchBtn.id = 'btn-add-material-color';
  addSwatchBtn.className = 'btn btn-xs';
  addSwatchBtn.textContent = '+ Add Color';
  setTooltipAttrs(addSwatchBtn, {
    title: 'Add Color',
    disabledDesc: 'Pick a new color first',
    placement: 'top',
  });
  colorInfoRow.appendChild(colorChip);
  colorInfoRow.appendChild(hsvReadout);
  colorInfoRow.appendChild(addSwatchBtn);

  const matSwatches = doc.createElement('div');
  matSwatches.className = 'material-swatches';
  matSwatches.id = 'material-swatches';
  matSwatches.setAttribute('role', 'group');
  matSwatches.setAttribute('aria-label', 'Saved object colors');

  pickerBlock.appendChild(svWrap);
  pickerBlock.appendChild(hueRow);
  pickerBlock.appendChild(colorInfoRow);
  pickerBlock.appendChild(matSwatches);

  // Material Opacity slider
  const opacityBlock = doc.createElement('div');
  opacityBlock.className = 'control-block';
  const opacityHead = doc.createElement('div');
  opacityHead.className = 'control-header';
  const opacityLabel = doc.createElement('label');
  opacityLabel.htmlFor = 'input-material-opacity';
  opacityLabel.textContent = 'Opacity (%)';
  const opacityNum = doc.createElement('input');
  opacityNum.type = 'number';
  opacityNum.id = 'input-material-opacity-num';
  opacityNum.className = 'num-input';
  opacityNum.min = '1';
  opacityNum.max = '100';
  opacityNum.value = '100';
  opacityHead.appendChild(opacityLabel);
  opacityHead.appendChild(opacityNum);

  const opacitySlider = doc.createElement('input');
  opacitySlider.type = 'range';
  opacitySlider.id = 'input-material-opacity';
  opacitySlider.min = '1';
  opacitySlider.max = '100';
  opacitySlider.step = '1';
  opacitySlider.value = '100';
  opacityBlock.appendChild(opacityHead);
  opacityBlock.appendChild(opacitySlider);

  // Per-Material Reference Image Block (Issue #79)
  const refBlock = doc.createElement('div');
  refBlock.className = 'material-ref-block';
  refBlock.id = 'material-ref-block';

  const refHeader = doc.createElement('div');
  refHeader.className = 'material-ref-header';
  const refTitle = doc.createElement('span');
  refTitle.className = 'material-ref-title';
  refTitle.textContent = 'Material Reference';
  const refStatus = doc.createElement('span');
  refStatus.className = 'material-ref-status';
  refStatus.id = 'material-ref-status';
  refStatus.textContent = 'None';
  refHeader.appendChild(refTitle);
  refHeader.appendChild(refStatus);

  const refUnsupportedBadge = doc.createElement('div');
  refUnsupportedBadge.className = 'material-ref-warning is-hidden';
  refUnsupportedBadge.id = 'material-ref-unsupported-badge';
  refUnsupportedBadge.setAttribute('role', 'status');
  refUnsupportedBadge.setAttribute('aria-live', 'polite');
  refUnsupportedBadge.textContent =
    'Per-material reference unsupported by this server (not applied globally).';

  const refFileInput = doc.createElement('input');
  refFileInput.type = 'file';
  refFileInput.id = 'input-material-ref-file';
  refFileInput.className = 'is-hidden';
  refFileInput.setAttribute('accept', 'image/png,image/jpeg,image/webp');

  const refBody = doc.createElement('div');
  refBody.className = 'material-ref-body';

  const refThumbWrap = doc.createElement('div');
  refThumbWrap.className = 'material-ref-thumb-wrap is-hidden';
  refThumbWrap.id = 'material-ref-thumb-wrap';
  const refThumbImg = doc.createElement('img');
  refThumbImg.id = 'material-ref-thumb';
  refThumbImg.className = 'material-ref-thumb';
  refThumbImg.setAttribute('alt', 'Material reference preview');
  refThumbWrap.appendChild(refThumbImg);

  const refActions = doc.createElement('div');
  refActions.className = 'material-ref-actions';
  const refUploadBtn = doc.createElement('button');
  refUploadBtn.type = 'button';
  refUploadBtn.id = 'btn-material-ref-upload';
  refUploadBtn.className = 'btn btn-xs';
  refUploadBtn.textContent = 'Upload Image';
  setTooltipAttrs(refUploadBtn, {
    title: 'Material Reference Image',
    desc: 'Assign or replace a texture/pattern reference image for this material only',
    placement: 'left',
  });
  const refClearBtn = doc.createElement('button');
  refClearBtn.type = 'button';
  refClearBtn.id = 'btn-material-ref-clear';
  refClearBtn.className = 'btn btn-xs btn-subtle';
  refClearBtn.textContent = 'Clear';
  refClearBtn.disabled = true;
  refActions.appendChild(refUploadBtn);
  refActions.appendChild(refClearBtn);

  refBody.appendChild(refThumbWrap);
  refBody.appendChild(refActions);

  const refControls = doc.createElement('div');
  refControls.className = 'material-ref-controls is-hidden';
  refControls.id = 'material-ref-controls';

  const refStrengthRow = doc.createElement('div');
  refStrengthRow.className = 'material-ref-strength-row';
  const refStrengthLabel = doc.createElement('label');
  refStrengthLabel.htmlFor = 'input-material-ref-weight';
  refStrengthLabel.textContent = 'Strength';
  const refWeightSlider = doc.createElement('input');
  refWeightSlider.type = 'range';
  refWeightSlider.id = 'input-material-ref-weight';
  refWeightSlider.min = '0';
  refWeightSlider.max = '1';
  refWeightSlider.step = '0.01';
  refWeightSlider.value = DEFAULT_MATERIAL_REFERENCE_WEIGHT.toFixed(2);
  refWeightSlider.disabled = true;
  refWeightSlider.setAttribute('aria-label', 'Material reference strength');
  const refWeightValue = doc.createElement('span');
  refWeightValue.id = 'material-ref-weight-value';
  refWeightValue.className = 'material-ref-weight-value';
  refWeightValue.textContent = DEFAULT_MATERIAL_REFERENCE_WEIGHT.toFixed(2);
  refStrengthRow.appendChild(refStrengthLabel);
  refStrengthRow.appendChild(refWeightSlider);
  refStrengthRow.appendChild(refWeightValue);

  const refModeRow = doc.createElement('div');
  refModeRow.className = 'material-ref-mode-row';
  const refModeLabel = doc.createElement('label');
  refModeLabel.htmlFor = 'input-material-ref-mode';
  refModeLabel.textContent = 'Mode';
  const refModeSelect = doc.createElement('select');
  refModeSelect.id = 'input-material-ref-mode';
  refModeSelect.className = 'material-ref-mode-select';
  refModeSelect.disabled = true;
  refModeSelect.setAttribute('aria-label', 'Material reference mode');
  for (const modeOpt of VALID_MATERIAL_REFERENCE_MODES) {
    const opt = doc.createElement('option');
    opt.value = modeOpt;
    opt.textContent = modeOpt.charAt(0).toUpperCase() + modeOpt.slice(1);
    refModeSelect.appendChild(opt);
  }
  refModeSelect.value = DEFAULT_MATERIAL_REFERENCE_MODE;
  refModeRow.appendChild(refModeLabel);
  refModeRow.appendChild(refModeSelect);

  refControls.appendChild(refStrengthRow);
  refControls.appendChild(refModeRow);

  refBlock.appendChild(refHeader);
  refBlock.appendChild(refUnsupportedBadge);
  refBlock.appendChild(refFileInput);
  refBlock.appendChild(refBody);
  refBlock.appendChild(refControls);

  editor.appendChild(nameField);
  editor.appendChild(promptField);
  editor.appendChild(pickerBlock);
  editor.appendChild(opacityBlock);
  editor.appendChild(refBlock);

  section.appendChild(header);
  section.appendChild(feedbackEl);
  section.appendChild(listEl);
  section.appendChild(editor);

  if (globalPanel) {
    wrapper.appendChild(globalPanel.element);
  }
  wrapper.appendChild(section);

  // Local HSV state (preserves Hue cleanly when S=0 or V=0!)
  let currentHsv = { h: 28, s: 0.69, v: 0.55 };
  let lastMaterialId = null;
  let lastColorHex = null;
  let lastRenderedMatRefSrc = '';
  let svDraggingPointerId = null;
  let destroyed = false;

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
    currentHsv = { ...currentHsv, h: clamp(Number(hueSlider.value) || 0, 0, 359) };
    drawSvCanvas();
    applyHsvToActiveMaterial();
  });

  colorChip.addEventListener('input', () => {
    const active = paletteStore.getActiveMaterial();
    if (active) engine.updateMaterial(active.id, { color: colorChip.value });
  });

  addSwatchBtn.addEventListener('click', () => {
    const active = paletteStore.getActiveMaterial();
    if (active) engine.addMaterialPaletteColor(active.id, active.color);
  });

  // Material text input wiring (Japanese IME composition-safe + change fallback)
  let nameComposing = false;
  let promptComposing = false;

  const commitMaterialName = () => {
    const active = paletteStore.getActiveMaterial();
    if (active && nameInput.value.trim()) {
      engine.updateMaterial(active.id, { name: nameInput.value });
    }
  };
  const commitMaterialPrompt = () => {
    const active = paletteStore.getActiveMaterial();
    if (active) {
      engine.updateMaterial(active.id, { prompt: promptInput.value });
    }
  };

  nameInput.addEventListener('compositionstart', () => {
    nameComposing = true;
  });
  nameInput.addEventListener('compositionend', () => {
    nameComposing = false;
    commitMaterialName();
  });
  nameInput.addEventListener('input', (e) => {
    if (nameComposing || (e && e.isComposing)) return;
    commitMaterialName();
  });
  nameInput.addEventListener('change', commitMaterialName);

  promptInput.addEventListener('compositionstart', () => {
    promptComposing = true;
  });
  promptInput.addEventListener('compositionend', () => {
    promptComposing = false;
    commitMaterialPrompt();
  });
  promptInput.addEventListener('input', (e) => {
    if (promptComposing || (e && e.isComposing)) return;
    commitMaterialPrompt();
  });
  promptInput.addEventListener('change', commitMaterialPrompt);

  opacitySlider.addEventListener('input', () => {
    const active = paletteStore.getActiveMaterial();
    if (active) {
      engine.updateMaterial(active.id, { opacity: Number(opacitySlider.value) / 100 });
    }
  });
  opacityNum.addEventListener('change', () => {
    const active = paletteStore.getActiveMaterial();
    if (active) {
      engine.updateMaterial(active.id, { opacity: clamp(Number(opacityNum.value), 1, 100) / 100 });
    }
  });

  overlayCb.addEventListener('change', () => {
    engine.setShowSemanticOverlay(overlayCb.checked);
  });

  // Per-Material Reference Image handlers (strictly scoped by active material.id)
  function applyMaterialReferenceBase64(targetMaterialId, rawB64) {
    if (destroyed) return { ok: false, reason: 'destroyed' };
    const existing = paletteStore.getMaterialReference(targetMaterialId);
    const mode = existing ? existing.mode : DEFAULT_MATERIAL_REFERENCE_MODE;
    const weight = existing ? existing.weight : DEFAULT_MATERIAL_REFERENCE_WEIGHT;
    const res = paletteStore.setMaterialReference(targetMaterialId, {
      image_png_base64: rawB64,
      mode,
      weight,
    });
    if (!res.ok) {
      showFeedback('Could not attach reference image. Use a valid PNG, JPEG, or WebP file.', true);
    } else {
      showFeedback('');
    }
    return res;
  }

  function decodeDataUrlToRgbaPngBase64(dataUrl) {
    return new Promise((resolve, reject) => {
      if (typeof dataUrl !== 'string' || !dataUrl) {
        reject(new Error('Empty image data URL.'));
        return;
      }
      if (dataUrl.startsWith('data:image/png;base64,')) {
        const directB64 = stripPngDataUrlPrefix(dataUrl);
        const check = inspectMaterialReferencePngBase64(directB64, {
          minSize: 1,
          maxSize: MATERIAL_REF_MAX_SIDE,
          requireRgba8Bit: true,
        });
        if (check.ok) {
          resolve(directB64);
          return;
        }
      }
      if (typeof Image === 'undefined') {
        reject(new Error('Image decoding is unavailable in this environment.'));
        return;
      }
      const img = new Image();
      img.onload = () => {
        try {
          const nw = Math.max(1, Number(img.naturalWidth || img.width || 1));
          const nh = Math.max(1, Number(img.naturalHeight || img.height || 1));
          const scale = Math.min(1, MATERIAL_REF_MAX_SIDE / Math.max(nw, nh));
          const w = Math.max(1, Math.round(nw * scale));
          const h = Math.max(1, Math.round(nh * scale));
          const cv = doc.createElement('canvas');
          cv.width = w;
          cv.height = h;
          const ctx = cv.getContext('2d');
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(img, 0, 0, w, h);
          const pngB64 = stripPngDataUrlPrefix(cv.toDataURL('image/png'));
          resolve(pngB64);
        } catch (err) {
          reject(err);
        }
      };
      img.onerror = () => reject(new Error('Failed to decode selected image.'));
      img.src = dataUrl;
    });
  }

  async function loadMaterialReferenceFile(file, targetMaterialId) {
    if (!file || !targetMaterialId) return;
    if (!isSupportedMaterialRefFile(file)) {
      showFeedback('Unsupported file type. Choose a PNG, JPEG, or WebP image.', true);
      return;
    }

    const type = String(file.type || '').toLowerCase();
    const isPng = type === 'image/png' || /\.png$/i.test(String(file.name || ''));

    // Fast path: direct 8-bit RGBA PNG bytes avoid unnecessary re-encoding and work headless.
    if (isPng && typeof file.arrayBuffer === 'function') {
      try {
        const buf = await file.arrayBuffer();
        const rawB64 = bytesToBase64(new Uint8Array(buf));
        const check = inspectMaterialReferencePngBase64(rawB64, {
          minSize: 1,
          maxSize: MATERIAL_REF_MAX_SIDE,
          requireRgba8Bit: true,
        });
        if (check.ok) {
          applyMaterialReferenceBase64(targetMaterialId, rawB64);
          return;
        }
      } catch {
        // Fall through to FileReader + canvas conversion below.
      }
    }

    if (typeof FileReader !== 'undefined') {
      const reader = new FileReader();
      reader.onload = async () => {
        const dataUrl = typeof reader.result === 'string' ? reader.result : '';
        try {
          const pngB64 = await decodeDataUrlToRgbaPngBase64(dataUrl);
          applyMaterialReferenceBase64(targetMaterialId, pngB64);
        } catch {
          showFeedback('Could not load reference image. Choose a PNG, JPEG, or WebP file.', true);
        }
      };
      reader.onerror = () => {
        showFeedback('Could not read reference image file.', true);
      };
      reader.readAsDataURL(file);
      return;
    }

    showFeedback('File reading is not available in this environment.', true);
  }

  refUploadBtn.addEventListener('click', () => {
    refFileInput.click();
  });

  refFileInput.addEventListener('change', () => {
    const active = paletteStore.getActiveMaterial();
    const file = refFileInput.files && refFileInput.files[0];
    if (active && file) {
      void loadMaterialReferenceFile(file, active.id);
    }
    refFileInput.value = '';
  });

  refClearBtn.addEventListener('click', () => {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    paletteStore.clearMaterialReference(active.id);
  });

  const commitRefWeight = () => {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    const val = clamp(Number(refWeightSlider.value), 0, 1);
    if (Number.isFinite(val)) {
      paletteStore.setMaterialReferenceWeight(active.id, Math.round(val * 100) / 100);
    }
  };
  refWeightSlider.addEventListener('input', commitRefWeight);
  refWeightSlider.addEventListener('change', commitRefWeight);

  refModeSelect.addEventListener('change', () => {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    paletteStore.setMaterialReferenceMode(active.id, refModeSelect.value);
  });

  function resolveServerPerMaterialSupport() {
    if (connectionManager) {
      const connected =
        typeof connectionManager.isConnected === 'function'
          ? connectionManager.isConnected()
          : Boolean(connectionManager.capabilities);
      if (connected && connectionManager.capabilities) {
        return typeof connectionManager.supportsPerMaterialReference === 'function'
          ? connectionManager.supportsPerMaterialReference()
          : false;
      }
      return null;
    }
    if (typeof paletteStore.getServerPerMaterialReferenceSupport === 'function') {
      return paletteStore.getServerPerMaterialReferenceSupport();
    }
    return null;
  }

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
    }
  });

  function render(event) {
    const state = paletteStore.getState();
    const forceSync = Boolean(event && event.type === 'palette:restore');
    title.textContent = `Object Palette (${state.materials.length} / ${state.maxMaterials})`;
    overlayCb.checked = engine.showSemanticOverlay;

    // Material list
    listEl.innerHTML = '';
    for (const mat of state.materials) {
      const li = doc.createElement('li');
      li.className = 'material-item';
      li.dataset.materialId = mat.id;
      if (mat.id === state.activeMaterialId) li.classList.add('is-active');

      const dot = doc.createElement('span');
      dot.className = 'material-color-dot';
      dot.style.backgroundColor = mat.color;
      dot.style.opacity = String(mat.opacity);

      const info = doc.createElement('div');
      info.className = 'material-info';
      const mName = doc.createElement('span');
      mName.className = 'material-name';
      mName.textContent = mat.name;
      const mMeta = doc.createElement('span');
      mMeta.className = 'material-meta';
      const hasMatRef =
        typeof paletteStore.getMaterialReference === 'function' &&
        Boolean(paletteStore.getMaterialReference(mat.id));
      mMeta.textContent = hasMatRef
        ? `${mat.id} · ${mat.color} · ${Math.round(mat.opacity * 100)}% · Ref`
        : `${mat.id} · ${mat.color} · ${Math.round(mat.opacity * 100)}%`;
      info.appendChild(mName);
      info.appendChild(mMeta);

      const delBtn = doc.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn btn-xs layer-del-btn';
      delBtn.textContent = '×';
      setTooltipAttrs(delBtn, {
        title: state.materials.length <= 1 ? 'Cannot Delete' : 'Delete Material',
        desc: state.materials.length <= 1 ? 'At least 1 material is required' : 'Remove this material from the palette',
        placement: 'left',
      });
      delBtn.disabled = state.materials.length <= 1;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        engine.deleteMaterial(mat.id);
      });

      li.appendChild(dot);
      li.appendChild(info);
      li.appendChild(delBtn);
      li.addEventListener('click', () => {
        engine.selectMaterial(mat.id);
      });
      listEl.appendChild(li);
    }

    const active = paletteStore.getActiveMaterial();
    if (!active) return;

    const materialSwitched = active.id !== lastMaterialId;
    if ((materialSwitched || forceSync || doc.activeElement !== nameInput) && nameInput.value !== active.name) {
      nameInput.value = active.name;
    }
    if ((materialSwitched || forceSync || doc.activeElement !== promptInput) && promptInput.value !== active.prompt) {
      promptInput.value = active.prompt;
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
    if (colorChip.value.toUpperCase() !== active.color) colorChip.value = active.color;
    hsvReadout.textContent = active.color;
    addSwatchBtn.disabled = active.paletteColors.includes(active.color);
    drawSvCanvas();

    const opPct = Math.round(active.opacity * 100);
    opacitySlider.value = String(opPct);
    opacityNum.value = String(opPct);

    // Multi-color swatches for the active object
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
        engine.selectMaterialPaletteColor(active.id, hex);
      });
      btn.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        engine.removeMaterialPaletteColor(active.id, hex);
      });
      matSwatches.appendChild(btn);
    }

    // Per-Material Reference Image UI synced strictly to active.id
    const matRef =
      typeof paletteStore.getMaterialReference === 'function'
        ? paletteStore.getMaterialReference(active.id)
        : null;
    const serverSupport = resolveServerPerMaterialSupport();
    refUnsupportedBadge.classList.toggle('is-hidden', serverSupport !== false);

    if (matRef && matRef.image_png_base64) {
      const nextSrc = `data:image/png;base64,${matRef.image_png_base64}`;
      if (lastRenderedMatRefSrc !== nextSrc) {
        lastRenderedMatRefSrc = nextSrc;
        refThumbImg.setAttribute('src', nextSrc);
        refThumbImg.src = nextSrc;
      }
      refThumbWrap.classList.remove('is-hidden');
      refControls.classList.remove('is-hidden');
      refUploadBtn.textContent = 'Replace Image';
      refClearBtn.disabled = false;
      refWeightSlider.disabled = false;
      const formattedWeight = matRef.weight.toFixed(2);
      refWeightSlider.value = formattedWeight;
      refWeightValue.textContent = formattedWeight;
      refModeSelect.disabled = false;
      refModeSelect.value = matRef.mode;
      refStatus.textContent = `${matRef.mode} · ${formattedWeight}`;
    } else {
      if (lastRenderedMatRefSrc !== '') {
        lastRenderedMatRefSrc = '';
        refThumbImg.removeAttribute('src');
      }
      refThumbWrap.classList.add('is-hidden');
      refControls.classList.add('is-hidden');
      refUploadBtn.textContent = 'Upload Image';
      refClearBtn.disabled = true;
      refWeightSlider.disabled = true;
      const defaultWeight = DEFAULT_MATERIAL_REFERENCE_WEIGHT.toFixed(2);
      refWeightSlider.value = defaultWeight;
      refWeightValue.textContent = defaultWeight;
      refModeSelect.disabled = true;
      refModeSelect.value = DEFAULT_MATERIAL_REFERENCE_MODE;
      refStatus.textContent = 'None';
    }
  }

  const unsubPalette = paletteStore.subscribe(render);
  const unsubEngine = engine.on('state', () => {
    overlayCb.checked = engine.showSemanticOverlay;
  });
  const unsubConn =
    connectionManager && typeof connectionManager.on === 'function'
      ? connectionManager.on('state', () => render())
      : null;
  render();

  return {
    element: wrapper,
    focusColorPicker() {
      colorChip.focus();
      colorInfoRow.scrollIntoView?.({ block: 'center' });
    },
    destroy() {
      destroyed = true;
      if (feedbackTimer) clearTimeout(feedbackTimer);
      unsubPalette();
      unsubEngine();
      if (unsubConn) unsubConn();
      if (globalPanel) globalPanel.destroy();
    },
  };
}
