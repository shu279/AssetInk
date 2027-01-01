/**
 * Self-contained Object Palette, SV+Hue Color Picker, and Global Style Prompt UI (Issue #6).
 *
 * Mounted cleanly into the `palette` extension slot without modifying `web/index.html`.
 * Uses PointerEvent on the SV color canvas so Apple Pencil over Sidecar and Mac trackpad/mouse
 * can smoothly pick Saturation & Value alongside the Hue slider.
 */

import { clamp } from './coordinates.js';
import { hexToHsv, hsvToHex } from './paletteStore.js';
import { setTooltipAttrs } from '../ui/tooltip.js';

export function createPalettePanel(engine) {
  const paletteStore = engine.paletteStore;

  const wrapper = document.createElement('div');
  wrapper.className = 'palette-stack';

  // --- Section 1: Global Style & Negative Prompts (shared across all layers) ---
  const globalSection = document.createElement('section');
  globalSection.className = 'panel palette-global-panel';
  globalSection.id = 'global-prompt-panel';
  globalSection.setAttribute('aria-label', 'Global style prompts');

  const globalTitle = document.createElement('h2');
  globalTitle.className = 'panel-title';
  globalTitle.textContent = 'Global Style Prompts';

  const globalPromptWrap = document.createElement('label');
  globalPromptWrap.className = 'palette-field';
  const globalPromptLabel = document.createElement('span');
  globalPromptLabel.textContent = 'Global Prompt';
  const globalPromptInput = document.createElement('textarea');
  globalPromptInput.id = 'input-global-prompt';
  globalPromptInput.className = 'palette-textarea';
  globalPromptInput.rows = 2;
  globalPromptInput.placeholder = 'Stylized game prop, clean shading...';
  globalPromptWrap.appendChild(globalPromptLabel);
  globalPromptWrap.appendChild(globalPromptInput);

  const negPromptWrap = document.createElement('label');
  negPromptWrap.className = 'palette-field';
  const negPromptLabel = document.createElement('span');
  negPromptLabel.textContent = 'Negative Prompt';
  const negPromptInput = document.createElement('textarea');
  negPromptInput.id = 'input-negative-prompt';
  negPromptInput.className = 'palette-textarea';
  negPromptInput.rows = 2;
  negPromptInput.placeholder = 'blurry, watermark, text...';
  negPromptWrap.appendChild(negPromptLabel);
  negPromptWrap.appendChild(negPromptInput);

  globalSection.appendChild(globalTitle);
  globalSection.appendChild(globalPromptWrap);
  globalSection.appendChild(negPromptWrap);

  // --- Section 2: Object Palette & SV+Hue Color Picker ---
  const section = document.createElement('section');
  section.className = 'panel palette-panel';
  section.id = 'object-palette-panel';
  section.setAttribute('aria-label', 'Object palette');

  const header = document.createElement('div');
  header.className = 'panel-header-row';

  const title = document.createElement('h2');
  title.className = 'panel-title';
  title.textContent = 'Object Palette (2 / 16)';

  const headerActions = document.createElement('div');
  headerActions.className = 'palette-header-actions';

  const overlayLabel = document.createElement('label');
  overlayLabel.className = 'palette-overlay-toggle';
  setTooltipAttrs(overlayLabel, {
    title: 'Show Material Masks',
    desc: 'Overlay color-coded semantic material masks on the active layer',
    placement: 'left',
  });
  const overlayCb = document.createElement('input');
  overlayCb.type = 'checkbox';
  overlayCb.id = 'input-show-semantic-overlay';
  overlayCb.checked = engine.showSemanticOverlay;
  const overlayText = document.createElement('span');
  overlayText.textContent = 'Masks';
  overlayLabel.appendChild(overlayCb);
  overlayLabel.appendChild(overlayText);

  const addBtn = document.createElement('button');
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

  const feedbackEl = document.createElement('div');
  feedbackEl.className = 'layers-feedback';
  feedbackEl.id = 'palette-feedback';
  feedbackEl.setAttribute('role', 'status');

  const listEl = document.createElement('ul');
  listEl.className = 'material-list';
  listEl.id = 'material-list';

  // Active Material Editor
  const editor = document.createElement('div');
  editor.className = 'material-editor';

  const nameField = document.createElement('label');
  nameField.className = 'palette-field';
  const nameLabel = document.createElement('span');
  nameLabel.textContent = 'Material Name';
  const nameInput = document.createElement('input');
  nameInput.type = 'text';
  nameInput.id = 'input-material-name';
  nameInput.className = 'palette-text-input';
  nameField.appendChild(nameLabel);
  nameField.appendChild(nameInput);

  const promptField = document.createElement('label');
  promptField.className = 'palette-field';
  const promptLabel = document.createElement('span');
  promptLabel.textContent = 'Material Prompt';
  const promptInput = document.createElement('textarea');
  promptInput.id = 'input-material-prompt';
  promptInput.className = 'palette-textarea';
  promptInput.rows = 2;
  promptField.appendChild(promptLabel);
  promptField.appendChild(promptInput);

  // Interactive SV Panel + Hue Slider
  const pickerBlock = document.createElement('div');
  pickerBlock.className = 'hsv-picker';

  const svWrap = document.createElement('div');
  svWrap.className = 'sv-canvas-wrap';
  const svCanvas = document.createElement('canvas');
  svCanvas.id = 'sv-picker-canvas';
  svCanvas.className = 'sv-canvas';
  svCanvas.width = 220;
  svCanvas.height = 110;
  svWrap.appendChild(svCanvas);

  const hueRow = document.createElement('div');
  hueRow.className = 'hue-row';
  const hueLabel = document.createElement('label');
  hueLabel.htmlFor = 'input-hue-slider';
  hueLabel.textContent = 'Hue';
  const hueSlider = document.createElement('input');
  hueSlider.type = 'range';
  hueSlider.id = 'input-hue-slider';
  hueSlider.className = 'hue-slider';
  hueSlider.min = '0';
  hueSlider.max = '359';
  hueSlider.step = '1';
  hueSlider.value = '28';
  hueRow.appendChild(hueLabel);
  hueRow.appendChild(hueSlider);

  const colorInfoRow = document.createElement('div');
  colorInfoRow.className = 'hsv-info-row';
  const colorChip = document.createElement('span');
  colorChip.className = 'hsv-color-chip';
  const hsvReadout = document.createElement('code');
  hsvReadout.id = 'hsv-hex-readout';
  hsvReadout.textContent = '#8B5A2B';
  const addSwatchBtn = document.createElement('button');
  addSwatchBtn.type = 'button';
  addSwatchBtn.id = 'btn-add-material-color';
  addSwatchBtn.className = 'btn btn-xs';
  addSwatchBtn.textContent = '+ Save Swatch';
  colorInfoRow.appendChild(colorChip);
  colorInfoRow.appendChild(hsvReadout);
  colorInfoRow.appendChild(addSwatchBtn);

  const matSwatches = document.createElement('div');
  matSwatches.className = 'material-swatches';
  matSwatches.id = 'material-swatches';

  pickerBlock.appendChild(svWrap);
  pickerBlock.appendChild(hueRow);
  pickerBlock.appendChild(colorInfoRow);
  pickerBlock.appendChild(matSwatches);

  // Material Opacity slider
  const opacityBlock = document.createElement('div');
  opacityBlock.className = 'control-block';
  const opacityHead = document.createElement('div');
  opacityHead.className = 'control-header';
  const opacityLabel = document.createElement('label');
  opacityLabel.htmlFor = 'input-material-opacity';
  opacityLabel.textContent = 'Opacity (%)';
  const opacityNum = document.createElement('input');
  opacityNum.type = 'number';
  opacityNum.id = 'input-material-opacity-num';
  opacityNum.className = 'num-input';
  opacityNum.min = '1';
  opacityNum.max = '100';
  opacityNum.value = '100';
  opacityHead.appendChild(opacityLabel);
  opacityHead.appendChild(opacityNum);

  const opacitySlider = document.createElement('input');
  opacitySlider.type = 'range';
  opacitySlider.id = 'input-material-opacity';
  opacitySlider.min = '1';
  opacitySlider.max = '100';
  opacitySlider.step = '1';
  opacitySlider.value = '100';
  opacityBlock.appendChild(opacityHead);
  opacityBlock.appendChild(opacitySlider);

  editor.appendChild(nameField);
  editor.appendChild(promptField);
  editor.appendChild(pickerBlock);
  editor.appendChild(opacityBlock);

  section.appendChild(header);
  section.appendChild(feedbackEl);
  section.appendChild(listEl);
  section.appendChild(editor);

  wrapper.appendChild(globalSection);
  wrapper.appendChild(section);

  // Local HSV state (preserves Hue cleanly when S=0 or V=0!)
  let currentHsv = { h: 28, s: 0.69, v: 0.55 };
  let lastMaterialId = null;
  let lastColorHex = null;
  let svDraggingPointerId = null;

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

  addSwatchBtn.addEventListener('click', () => {
    const active = paletteStore.getActiveMaterial();
    if (!active) return;
    const hex = hsvToHex(currentHsv.h, currentHsv.s, currentHsv.v);
    engine.addMaterialPaletteColor(active.id, hex);
  });

  // Global & material text input wiring (Japanese IME composition-safe + change fallback)
  let globalComposing = false;
  let negComposing = false;
  let nameComposing = false;
  let promptComposing = false;

  const commitGlobalPrompt = () => {
    paletteStore.setGlobalPrompt(globalPromptInput.value);
  };
  const commitNegPrompt = () => {
    paletteStore.setNegativePrompt(negPromptInput.value);
  };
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

  function render() {
    const state = paletteStore.getState();
    title.textContent = `Object Palette (${state.materials.length} / ${state.maxMaterials})`;
    overlayCb.checked = engine.showSemanticOverlay;

    if (document.activeElement !== globalPromptInput && globalPromptInput.value !== state.globalPrompt) {
      globalPromptInput.value = state.globalPrompt;
    }
    if (document.activeElement !== negPromptInput && negPromptInput.value !== state.negativePrompt) {
      negPromptInput.value = state.negativePrompt;
    }

    // Material list
    listEl.innerHTML = '';
    for (const mat of state.materials) {
      const li = document.createElement('li');
      li.className = 'material-item';
      li.dataset.materialId = mat.id;
      if (mat.id === state.activeMaterialId) li.classList.add('is-active');

      const dot = document.createElement('span');
      dot.className = 'material-color-dot';
      dot.style.backgroundColor = mat.color;
      dot.style.opacity = String(mat.opacity);

      const info = document.createElement('div');
      info.className = 'material-info';
      const mName = document.createElement('span');
      mName.className = 'material-name';
      mName.textContent = mat.name;
      const mMeta = document.createElement('span');
      mMeta.className = 'material-meta';
      mMeta.textContent = `${mat.id} · ${mat.color} · ${Math.round(mat.opacity * 100)}%`;
      info.appendChild(mName);
      info.appendChild(mMeta);

      const delBtn = document.createElement('button');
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
    if ((materialSwitched || document.activeElement !== nameInput) && nameInput.value !== active.name) {
      nameInput.value = active.name;
    }
    if ((materialSwitched || document.activeElement !== promptInput) && promptInput.value !== active.prompt) {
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
    colorChip.style.backgroundColor = active.color;
    hsvReadout.textContent = `${active.color} (H:${Math.round(currentHsv.h)} S:${Math.round(currentHsv.s * 100)} V:${Math.round(currentHsv.v * 100)})`;
    drawSvCanvas();

    const opPct = Math.round(active.opacity * 100);
    opacitySlider.value = String(opPct);
    opacityNum.value = String(opPct);

    // Multi-color swatches for the active object
    matSwatches.innerHTML = '';
    for (const hex of active.paletteColors) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'material-swatch-btn';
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
  }

  const unsubPalette = paletteStore.subscribe(render);
  const unsubEngine = engine.on('state', () => {
    overlayCb.checked = engine.showSemanticOverlay;
  });
  render();

  return {
    element: wrapper,
    destroy() {
      if (feedbackTimer) clearTimeout(feedbackTimer);
      unsubPalette();
      unsubEngine();
    },
  };
}
