/**
 * Self-contained Layers Panel UI for Issues #5 and #351, mounted into the `layers` extension slot.
 *
 * Displays up to 10 layers top-to-bottom (top-most z-order first) with:
 * - Active layer selection, rename (double-click), compact eye visibility icon, drag handles, delete
 * - Per-layer `Generate` (`autoPreviewEnabled`) toggle (unchecked by default)
 */

import { setTooltipAttrs } from '../ui/tooltip.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

function makeSvg(paths, size = 14) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  for (const d of paths) {
    const p = document.createElementNS(SVG_NS, 'path');
    p.setAttribute('d', d);
    svg.appendChild(p);
  }
  return svg;
}

export function createLayersPanel(engine) {
  const section = document.createElement('section');
  section.className = 'panel layers-panel';
  section.id = 'layers-panel';
  section.setAttribute('aria-label', 'Layers');

  const feedbackEl = document.createElement('div');
  feedbackEl.className = 'layers-feedback';
  feedbackEl.id = 'layers-feedback';
  feedbackEl.setAttribute('role', 'status');
  feedbackEl.setAttribute('aria-live', 'polite');

  const listEl = document.createElement('ul');
  listEl.className = 'layers-list';
  listEl.id = 'layers-list';

  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.id = 'btn-layer-add';
  addBtn.className = 'btn layer-add-btn';
  addBtn.appendChild(makeSvg(['M5 12h14', 'M12 5v14'], 18));
  setTooltipAttrs(addBtn, {
    title: 'Add Layer',
    desc: 'Add a transparent layer above the selected layer',
    disabledDesc: 'Layer limit reached',
    placement: 'left',
  });
  addBtn.addEventListener('click', () => {
    if (addBtn.disabled) return;
    const result = engine.addLayer();
    if (result.ok) {
      listEl.querySelector('.is-active')?.scrollIntoView?.({ block: 'nearest' });
    }
  });

  section.appendChild(listEl);
  section.appendChild(addBtn);
  section.appendChild(feedbackEl);

  let feedbackTimer = null;
  function showFeedback(message, isError = false) {
    feedbackEl.textContent = message;
    feedbackEl.classList.toggle('is-error', isError);
    if (feedbackTimer) clearTimeout(feedbackTimer);
    if (message) {
      feedbackTimer = setTimeout(() => {
        feedbackEl.textContent = '';
        feedbackEl.classList.remove('is-error');
      }, 4000);
    }
  }

  // Keep the captured handle mounted while previews refresh. Only the drop changes history.
  let drag = null;
  // Keep an active inline layer name editor mounted across state/preview re-renders.
  let nameEdit = null;
  let lastTap = null;

  function startRename(layer, nameSpan, nameRow, li, refs) {
    if (nameEdit?.layerId === layer.id) return;
    nameEdit?.commit();
    lastTap = null;

    const doc = nameSpan.ownerDocument || document;
    const input = doc.createElement('input');
    input.type = 'text';
    input.className = 'layer-name-input';
    input.setAttribute('aria-label', 'Layer name');
    input.setAttribute('autocomplete', 'off');
    input.value = layer.name;
    let composing = false;

    function finish(save) {
      if (nameEdit?.input !== input) return;
      nameEdit = null;
      const trimmed = input.value.trim();
      if (input.parentNode) input.parentNode.removeChild(input);
      nameSpan.hidden = false;
      if (!save || !trimmed || trimmed === layer.name) return;
      engine.renameLayer(layer.id, trimmed);
    }

    nameEdit = {
      layerId: layer.id,
      input,
      li,
      nameRow,
      nameSpan,
      ...refs,
      commit: () => finish(true),
      cancel: () => finish(false),
    };

    input.addEventListener('click', (e) => e.stopPropagation());
    input.addEventListener('dblclick', (e) => e.stopPropagation());
    input.addEventListener('pointerdown', (e) => e.stopPropagation());
    input.addEventListener('compositionstart', () => { composing = true; });
    input.addEventListener('compositionend', () => { composing = false; });
    input.addEventListener('keydown', (e) => {
      if (composing || e.isComposing || e.keyCode === 229) return;
      if (e.key !== 'Enter' && e.key !== 'Escape') return;
      e.preventDefault();
      e.stopPropagation();
      finish(e.key === 'Enter');
    });
    input.addEventListener('change', () => { if (!composing) finish(true); });
    input.addEventListener('blur', () => finish(!composing));
    input.addEventListener('focusout', () => finish(!composing));

    nameSpan.hidden = true;
    if (refs.pvBadge && typeof nameRow.insertBefore === 'function') {
      nameRow.insertBefore(input, refs.pvBadge);
    } else {
      nameRow.appendChild(input);
    }
    input.focus();
    input.select?.();
  }

  function positionRows(y) {
    const d = drag;
    d.y = y;
    if (!d.moved && Math.abs(y - d.startY) < 4) return;
    if (!d.moved) {
      d.moved = true;
      d.rows[d.from].el.classList.add('is-dragging');
      listEl.classList.add('is-reordering');
    }

    const { rows, from } = d;
    const source = rows[from];
    const delta = y - d.startY + (listEl.scrollTop - d.scrollTop);
    const shift = Math.max(rows[0].top - source.top,
      Math.min(rows[rows.length - 1].bottom - source.bottom, delta));
    // Cross the midpoint of each neighbor with the leading edge of the dragged row.
    let to = from;
    while (to > 0 && source.top + shift < rows[to - 1].middle) to--;
    while (to < rows.length - 1 && source.bottom + shift > rows[to + 1].middle) to++;
    d.to = to;
    rows.forEach(({ el }, i) => {
      let offset = 0;
      if (i === from) offset = shift;
      else if (i >= to && i < from) offset = d.pitch;
      else if (i <= to && i > from) offset = -d.pitch;
      el.style.transform = offset ? `translateY(${offset}px)` : '';
    });
  }

  function scrollAtEdge() {
    const d = drag;
    d.frame = 0;
    const { top, bottom } = listEl.getBoundingClientRect();
    const edge = 28;
    const distance = Math.min(0, d.y - top - edge) + Math.max(0, d.y - bottom + edge);
    if (!distance) return;
    const before = listEl.scrollTop;
    listEl.scrollTop += Math.sign(distance) * Math.min(10, Math.ceil(Math.abs(distance) / 3));
    if (listEl.scrollTop !== before) {
      positionRows(d.y);
      d.frame = requestAnimationFrame(scrollAtEdge);
    }
  }

  function clearDrag() {
    const d = drag;
    drag = null;
    cancelAnimationFrame(d.frame);
    window.removeEventListener('keydown', cancelOnEscape, true);
    window.removeEventListener('blur', cancelDrag);
    if (d.handle.hasPointerCapture?.(d.pointer)) d.handle.releasePointerCapture(d.pointer);
    d.rows.forEach(({ el }) => {
      el.classList.remove('is-dragging');
      el.style.transform = '';
    });
    listEl.classList.remove('is-reordering');
  }

  function cancelDrag() {
    if (!drag) return;
    const pending = drag.pending;
    clearDrag();
    if (pending) renderList(pending);
  }

  function cancelOnEscape(e) {
    if (e.key !== 'Escape') return;
    e.preventDefault();
    e.stopImmediatePropagation();
    cancelDrag();
  }

  function makeDragHandle(layer, count) {
    const handle = document.createElement('button');
    handle.type = 'button';
    handle.className = 'btn btn-icon btn-subtle layer-drag-handle';
    handle.appendChild(makeSvg(['M4 6h16', 'M4 12h16', 'M4 18h16'], 16));
    handle.disabled = count < 2;
    setTooltipAttrs(handle, {
      title: 'Reorder Layer',
      desc: 'Drag or use the up and down arrow keys',
      placement: 'left',
    });
    handle.setAttribute('aria-label', `Reorder ${layer.name}`);
    handle.setAttribute('aria-keyshortcuts', 'ArrowUp ArrowDown');
    handle.addEventListener('click', (e) => e.stopPropagation());
    handle.addEventListener('keydown', (e) => {
      if (drag || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
      e.preventDefault();
      e.stopPropagation();
      const target = layer.index + (e.key === 'ArrowUp' ? 1 : -1);
      if (target < 0 || target >= count) return;
      engine.moveLayer(layer.id, target);
      const moved = listEl.children[count - 1 - target];
      moved.querySelector('.layer-drag-handle').focus();
      moved.scrollIntoView?.({ block: 'nearest' });
    });

    handle.addEventListener('pointerdown', (e) => {
      if (drag || handle.disabled || e.button !== 0 || e.isPrimary === false) return;
      e.preventDefault();
      handle.setPointerCapture?.(e.pointerId);
      const rows = Array.from(listEl.children, (el) => {
        const { top, bottom } = el.getBoundingClientRect();
        return { el, top, bottom, middle: (top + bottom) / 2 };
      });
      const from = count - 1 - layer.index;
      drag = {
        handle, pointer: e.pointerId, startY: e.clientY, scrollTop: listEl.scrollTop,
        rows, from, to: from, pitch: rows[from].bottom - rows[from].top + rows[1].top - rows[0].bottom,
        epoch: engine.layerStore.documentEpoch, moved: false, frame: 0,
      };
      window.addEventListener('keydown', cancelOnEscape, true);
      window.addEventListener('blur', cancelDrag);
    });
    handle.addEventListener('pointermove', (e) => {
      if (drag?.pointer !== e.pointerId) return;
      e.stopPropagation();
      positionRows(e.clientY);
      if (drag.moved && !drag.frame) {
        drag.frame = requestAnimationFrame(scrollAtEdge);
      }
    });
    handle.addEventListener('pointerup', (e) => {
      if (drag?.pointer !== e.pointerId) return;
      positionRows(e.clientY);
      if (drag.to === drag.from) return cancelDrag();
      const target = count - 1 - drag.to;
      clearDrag();
      engine.moveLayer(layer.id, target);
    });
    const cancel = (e) => {
      if (drag?.pointer === e.pointerId) cancelDrag();
    };
    handle.addEventListener('pointercancel', cancel);
    handle.addEventListener('lostpointercapture', cancel);
    return handle;
  }

  function renderList(state) {
    if (drag) {
      const { rows, epoch } = drag;
      if (epoch === engine.layerStore.documentEpoch && state.layers.length === rows.length &&
          state.layers.every((l, i) => l.id === rows[rows.length - 1 - i].el.dataset.layerId)) {
        drag.pending = state;
        return;
      }
      // A project switch or external change invalidates the original drop positions.
      clearDrag();
    }
    const count = state.layerCount;
    addBtn.disabled = count >= state.maxLayers;

    if (nameEdit && !state.layers.some((l) => l.id === nameEdit.layerId)) {
      nameEdit.cancel();
    }

    const editingLi = nameEdit ? nameEdit.li : null;
    if (editingLi) {
      for (const child of Array.from(listEl.children)) {
        if (child !== editingLi) {
          listEl.removeChild(child);
        }
      }
    } else {
      listEl.innerHTML = '';
    }

    // Display top-most layer first (highest z-order at top of UI list)
    const topDown = state.layers.slice().reverse();
    let seenEditing = false;
    for (const layer of topDown) {
      if (nameEdit && layer.id === nameEdit.layerId) {
        seenEditing = true;
        editingLi.classList.toggle('is-active', Boolean(layer.isActive));
        editingLi.classList.toggle('is-hidden-layer', !layer.visible);
        nameEdit.visBtn.setAttribute('aria-pressed', String(layer.visible));
        nameEdit.autoCb.checked = layer.autoPreviewEnabled;
        nameEdit.delBtn.disabled = count <= 1;
        if (layer.hasPreview && !nameEdit.pvBadge) {
          const pvBadge = document.createElement('span');
          pvBadge.className = 'layer-pv-badge';
          pvBadge.textContent = 'PV';
          setTooltipAttrs(pvBadge, {
            title: 'Preview Active',
            desc: 'Showing an uncommitted auto-preview overlay',
            placement: 'top',
          });
          nameEdit.nameRow.appendChild(pvBadge);
          nameEdit.pvBadge = pvBadge;
        } else if (!layer.hasPreview && nameEdit.pvBadge) {
          if (nameEdit.pvBadge.parentNode) {
            nameEdit.pvBadge.parentNode.removeChild(nameEdit.pvBadge);
          }
          nameEdit.pvBadge = null;
        }
        continue;
      }

      const li = document.createElement('li');
      li.className = 'layer-item';
      li.dataset.layerId = layer.id;
      if (layer.isActive) li.classList.add('is-active');
      if (!layer.visible) li.classList.add('is-hidden-layer');

      const visBtn = document.createElement('button');
      visBtn.type = 'button';
      visBtn.className = 'btn btn-icon btn-xs layer-vis-btn';
      visBtn.setAttribute('aria-pressed', String(layer.visible));
      visBtn.appendChild(
        layer.visible
          ? makeSvg([
              'M1 12s4-7 11-7 11 7 11 7-4 7-11 7-11-7-11-7z',
              'M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z',
            ], 14)
          : makeSvg([
              'M17.94 17.94A10.94 10.94 0 0 1 12 19c-7 0-11-7-11-7a21.77 21.77 0 0 1 5.06-5.94',
              'M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19',
              'M1 1l22 22',
            ], 14)
      );
      const visSr = document.createElement('span');
      visSr.className = 'sr-only';
      visSr.textContent = layer.visible ? 'Visible' : 'Hidden';
      visBtn.appendChild(visSr);
      setTooltipAttrs(visBtn, {
        title: layer.visible ? 'Hide Layer' : 'Show Layer',
        desc: layer.visible ? 'Hide this layer on the canvas' : 'Show this hidden layer on the canvas',
        placement: 'left',
      });
      visBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        engine.setLayerVisible(layer.id, !layer.visible);
      });

      const info = document.createElement('div');
      info.className = 'layer-info';

      const nameRow = document.createElement('div');
      nameRow.className = 'layer-name-row';

      const nameSpan = document.createElement('span');
      nameSpan.className = 'layer-name';
      nameSpan.textContent = layer.name;
      setTooltipAttrs(nameSpan, {
        title: layer.name,
        desc: 'Double-click to rename this layer',
        placement: 'top',
      });

      nameRow.appendChild(nameSpan);
      let pvBadge = null;
      if (layer.hasPreview) {
        pvBadge = document.createElement('span');
        pvBadge.className = 'layer-pv-badge';
        pvBadge.textContent = 'PV';
        setTooltipAttrs(pvBadge, {
          title: 'Preview Active',
          desc: 'Showing an uncommitted auto-preview overlay',
          placement: 'top',
        });
        nameRow.appendChild(pvBadge);
      }

      info.appendChild(nameRow);

      const controls = document.createElement('div');
      controls.className = 'layer-controls';

      const autoLabel = document.createElement('label');
      autoLabel.className = 'layer-auto-toggle';
      setTooltipAttrs(autoLabel, {
        title: 'Generate Preview',
        desc: 'Enable automatic AI preview generation for this layer when connected to the server',
        placement: 'left',
      });
      autoLabel.addEventListener('click', (e) => e.stopPropagation());
      const autoCb = document.createElement('input');
      autoCb.type = 'checkbox';
      autoCb.checked = layer.autoPreviewEnabled;
      autoCb.addEventListener('change', (e) => {
        e.stopPropagation();
        engine.setLayerAutoPreview(layer.id, autoCb.checked);
      });
      const autoText = document.createElement('span');
      autoText.textContent = 'Generate';
      autoLabel.appendChild(autoCb);
      autoLabel.appendChild(autoText);

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn btn-icon btn-xs layer-del-btn';
      delBtn.appendChild(makeSvg(['M18 6L6 18', 'M6 6l12 12'], 12));
      setTooltipAttrs(delBtn, {
        title: count <= 1 ? 'Cannot Delete' : 'Delete Layer',
        desc: count <= 1 ? 'At least 1 layer is required' : 'Delete this layer and its artwork',
        placement: 'left',
      });
      delBtn.disabled = count <= 1;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const res = engine.deleteLayer(layer.id);
        if (!res.ok && res.reason === 'min_layers_reached') {
          showFeedback('At least 1 layer is required.', true);
        }
      });

      const refs = { visBtn, autoCb, delBtn, pvBadge };
      nameSpan.addEventListener('dblclick', (e) => {
        e.stopPropagation();
        startRename(layer, nameSpan, nameRow, li, refs);
      });
      nameSpan.addEventListener('click', (e) => {
        // Stylus and touch taps may not produce a native dblclick.
        if (e.pointerType !== 'pen' && e.pointerType !== 'touch') return;
        const now = Number.isFinite(e.timeStamp) ? e.timeStamp : Date.now();
        if (lastTap && lastTap.layerId === layer.id && now - lastTap.time < 400) {
          e.stopPropagation();
          lastTap = null;
          startRename(layer, nameSpan, nameRow, li, refs);
        } else {
          lastTap = { layerId: layer.id, time: now };
        }
      });

      controls.appendChild(autoLabel);
      controls.appendChild(delBtn);

      li.appendChild(makeDragHandle(layer, count));
      li.appendChild(visBtn);
      li.appendChild(info);
      li.appendChild(controls);

      li.addEventListener('click', () => {
        engine.setActiveLayer(layer.id);
      });

      if (!seenEditing && editingLi && typeof listEl.insertBefore === 'function') {
        listEl.insertBefore(li, editingLi);
      } else {
        listEl.appendChild(li);
      }
    }
  }

  const unsub = engine.on('state', renderList);
  renderList(engine.getState());

  return {
    element: section,
    destroy() {
      if (drag) clearDrag();
      if (nameEdit) nameEdit.cancel();
      if (feedbackTimer) clearTimeout(feedbackTimer);
      unsub();
    },
  };
}
