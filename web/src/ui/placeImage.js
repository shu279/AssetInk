import { setTooltipAttrs } from './tooltip.js';

const formats = ['image/png', 'image/jpeg', 'image/webp'];

export function mountPlaceImage(app, root) {
  const { engine, projectSession } = app;
  const button = root.getElementById('btn-place-image');
  const input = root.getElementById('place-image-file');
  const error = root.getElementById('place-image-error');
  const actions = [
    root.querySelector('.topbar-actions'),
    app.editor.panels.rasterizeButton,
    app.editor.panels.clearPreviewsButton,
    app.editor.panels.regenerateButton,
  ].filter(Boolean);
  const apply = root.getElementById('btn-transform-apply');
  const cancel = root.getElementById('btn-transform-cancel');
  const originalHint = (element) => ({
    title: element.getAttribute('data-tooltip-title'),
    desc: element.getAttribute('data-tooltip-desc'),
    shortcut: element.getAttribute('data-tooltip-shortcut'),
  });
  const applyHint = originalHint(apply);
  const cancelHint = originalHint(cancel);
  let pending = null;
  let placing = false;
  let timeout;

  function showError(reason) {
    clearTimeout(timeout);
    if (reason === 'max_layers_reached') {
      error.textContent = 'Layer limit reached. Remove a layer to place an image.';
    } else if (reason === 'max_materials_reached') {
      error.textContent = 'Object palette limit reached. Remove an object to place an image.';
    } else if (reason === 'busy') {
      error.textContent = 'Finish the current edit before placing an image.';
    } else if (reason === 'empty_image') {
      error.textContent = 'No visible pixels on the canvas. Image not placed.';
    } else {
      error.textContent = 'Could not open this image. Choose a PNG, JPEG or WebP file.';
    }
    error.hidden = false;
    timeout = setTimeout(() => { error.hidden = true; }, 4000);
  }

  function sync(state) {
    const layersFull =
      state.hasPlaceableLayer === undefined
        ? state.layerCount >= state.maxLayers
        : !state.hasPlaceableLayer;
    const materialsFull = state.materialCount >= state.maxMaterials;
    const disabled = Boolean(
      pending || layersFull || materialsFull || state.transform.active || state.isDrawing
    );
    if (button.disabled !== disabled) {
      button.disabled = disabled;
    }
    const hint = layersFull
      ? 'Layer limit reached'
      : materialsFull
        ? 'Object palette limit reached'
        : '';
    if (button.getAttribute('data-tooltip-disabled-desc') !== hint) {
      button.setAttribute('data-tooltip-disabled-desc', hint);
    }
    const next = Boolean(state.transform.placingImage);
    if (next === placing) return;
    placing = next;
    // Only show the active checkmark during placement, never the separate AI rasterize action.
    for (const action of actions) action.classList.toggle('is-hidden', placing);
    setTooltipAttrs(apply, placing ? {
      title: 'Place Image', desc: 'Add editable pixels on a new layer', shortcut: 'Enter',
    } : applyHint);
    setTooltipAttrs(cancel, placing ? {
      title: 'Cancel Placement', desc: 'Discard the image', shortcut: 'Esc',
    } : cancelHint);
  }

  function choose() {
    const openPicker = () => {
      error.hidden = true;
      input.value = '';
      input.click();
    };
    const guard = app.unconfirmedPreviewGuard;
    const activeId = engine.layerStore.activeLayerId;
    if (guard && activeId && guard.hasActionableUnconfirmed([activeId])) {
      void guard.guardPlaceImage(openPicker);
      return;
    }
    openPicker();
  }

  async function load() {
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    if (!formats.includes(file.type)) {
      showError('invalid_image');
      return;
    }
    const request = {};
    pending = request;
    sync(engine.getState());
    let bitmap;
    try {
      bitmap = await createImageBitmap(file);
      if (pending !== request) return;
      const name = file.name.replace(/\.[^.]+$/, '').trim() || 'Image';
      const guard = app.unconfirmedPreviewGuard;
      const activeId = engine.layerStore.activeLayerId;
      let result;
      if (guard && activeId && guard.hasActionableUnconfirmed([activeId])) {
        const guardRes = await guard.guardPlaceImage(() => {
          if (pending !== request) return { ok: false, reason: 'cancelled' };
          return engine.beginImagePlacement(bitmap, name);
        });
        if (!guardRes.ok) {
          return;
        }
        result = guardRes.result;
      } else {
        result = engine.beginImagePlacement(bitmap, name);
      }
      if (result && result.ok) bitmap = null; // The transform now owns the decoded source.
      else if (result) showError(result.reason);
    } catch {
      if (pending === request) showError('invalid_image');
    } finally {
      bitmap?.close();
      if (pending === request) {
        pending = null;
        sync(engine.getState());
      }
    }
  }

  function reset() {
    pending = null;
    clearTimeout(timeout);
    error.hidden = true;
    if (placing) engine.cancelTransform();
    sync(engine.getState());
  }

  const unsubscribe = [
    engine.on('state', sync),
    engine.on('document', reset),
    engine.on('placement:error', ({ reason }) => showError(reason)),
    projectSession.on('view:change', reset),
  ];
  button.addEventListener('click', choose);
  input.addEventListener('change', load);
  sync(engine.getState());
  return () => {
    pending = null;
    clearTimeout(timeout);
    button.removeEventListener('click', choose);
    input.removeEventListener('change', load);
    for (const off of unsubscribe) off();
  };
}
