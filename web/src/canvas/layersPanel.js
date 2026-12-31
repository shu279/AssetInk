/**
 * Self-contained Layers Panel UI for Issue #5, mounted into the `layers` extension slot.
 *
 * Displays up to 10 layers top-to-bottom (top-most z-order first) with:
 * - Add layer (with clear non-destructive feedback at 10/10 limit)
 * - Active layer selection, rename (double-click), visibility toggle, z-order up/down, delete
 * - Per-layer autoPreviewEnabled toggle (for #12)
 * - Global preview display toggle & clear-all-previews button
 */

export function createLayersPanel(engine) {
  const section = document.createElement('section');
  section.className = 'panel layers-panel';
  section.id = 'layers-panel';
  section.setAttribute('aria-label', 'レイヤー一覧');

  const header = document.createElement('div');
  header.className = 'panel-header-row';

  const title = document.createElement('h2');
  title.className = 'panel-title';
  title.textContent = 'レイヤー (1 / 10)';

  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.className = 'btn btn-xs btn-primary';
  addBtn.id = 'btn-layer-add';
  addBtn.textContent = '+ 追加';

  header.appendChild(title);
  header.appendChild(addBtn);

  // Preview visibility controls
  const previewBar = document.createElement('div');
  previewBar.className = 'layers-preview-bar';

  const previewToggleLabel = document.createElement('label');
  previewToggleLabel.className = 'checkbox-row layers-preview-toggle';
  const previewToggle = document.createElement('input');
  previewToggle.type = 'checkbox';
  previewToggle.id = 'input-show-previews';
  previewToggle.checked = engine.showPreviews;
  const previewToggleText = document.createElement('span');
  previewToggleText.textContent = '仮プレビュー表示';
  previewToggleLabel.appendChild(previewToggle);
  previewToggleLabel.appendChild(previewToggleText);

  const clearPreviewBtn = document.createElement('button');
  clearPreviewBtn.type = 'button';
  clearPreviewBtn.className = 'btn btn-xs btn-subtle';
  clearPreviewBtn.id = 'btn-clear-previews';
  clearPreviewBtn.textContent = 'プレビュー消去';

  previewBar.appendChild(previewToggleLabel);
  previewBar.appendChild(clearPreviewBtn);

  const feedbackEl = document.createElement('div');
  feedbackEl.className = 'layers-feedback';
  feedbackEl.id = 'layers-feedback';
  feedbackEl.setAttribute('role', 'status');
  feedbackEl.setAttribute('aria-live', 'polite');

  const listEl = document.createElement('ul');
  listEl.className = 'layers-list';
  listEl.id = 'layers-list';

  section.appendChild(header);
  section.appendChild(previewBar);
  section.appendChild(feedbackEl);
  section.appendChild(listEl);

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

  addBtn.addEventListener('click', () => {
    const res = engine.addLayer();
    if (!res.ok && res.reason === 'max_layers_reached') {
      showFeedback(`レイヤーは最大 ${res.maxLayers} 枚までです。既存の描画はそのまま保持されます。`, true);
    } else if (res.ok) {
      showFeedback('');
    }
  });

  previewToggle.addEventListener('change', () => {
    engine.setShowPreviews(previewToggle.checked);
  });

  clearPreviewBtn.addEventListener('click', () => {
    const count = engine.clearAllPreviews();
    showFeedback(count > 0 ? `${count} 枚の仮プレビューを消去しました。` : '表示中の仮プレビューはありません。');
  });

  function renderList(state) {
    const count = state.layerCount;
    const max = state.maxLayers;
    title.textContent = `レイヤー (${count} / ${max})`;
    previewToggle.checked = state.showPreviews;

    const anyPreview = state.layers.some((l) => l.hasPreview);
    clearPreviewBtn.disabled = !anyPreview;

    listEl.innerHTML = '';

    // Display top-most layer first (highest z-order at top of UI list)
    const topDown = state.layers.slice().reverse();
    for (const layer of topDown) {
      const li = document.createElement('li');
      li.className = 'layer-item';
      li.dataset.layerId = layer.id;
      if (layer.isActive) li.classList.add('is-active');
      if (!layer.visible) li.classList.add('is-hidden-layer');

      const visBtn = document.createElement('button');
      visBtn.type = 'button';
      visBtn.className = 'btn btn-xs layer-vis-btn';
      visBtn.title = layer.visible ? 'レイヤーを非表示にする' : 'レイヤーを表示する';
      visBtn.setAttribute('aria-pressed', String(layer.visible));
      visBtn.textContent = layer.visible ? '表示' : '非表示';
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
      nameSpan.title = 'ダブルクリックでレイヤー名を変更';
      nameSpan.addEventListener('dblclick', (e) => {
        e.stopPropagation();
        if (typeof window !== 'undefined' && typeof window.prompt === 'function') {
          const next = window.prompt('レイヤー名を入力', layer.name);
          if (next && next.trim()) {
            engine.renameLayer(layer.id, next.trim());
          }
        }
      });

      nameRow.appendChild(nameSpan);
      if (layer.hasPreview) {
        const pvBadge = document.createElement('span');
        pvBadge.className = 'layer-pv-badge';
        pvBadge.textContent = '仮';
        pvBadge.title = '未確定の仮プレビューを表示中';
        nameRow.appendChild(pvBadge);
      }

      const metaRow = document.createElement('div');
      metaRow.className = 'layer-meta';
      metaRow.textContent = `${layer.id} · rev ${layer.editRevision}`;

      info.appendChild(nameRow);
      info.appendChild(metaRow);

      const controls = document.createElement('div');
      controls.className = 'layer-controls';

      const autoLabel = document.createElement('label');
      autoLabel.className = 'layer-auto-toggle';
      autoLabel.title = 'このレイヤーの自動プレビュー ON/OFF (#12)';
      autoLabel.addEventListener('click', (e) => e.stopPropagation());
      const autoCb = document.createElement('input');
      autoCb.type = 'checkbox';
      autoCb.checked = layer.autoPreviewEnabled;
      autoCb.addEventListener('change', (e) => {
        e.stopPropagation();
        engine.setLayerAutoPreview(layer.id, autoCb.checked);
      });
      const autoText = document.createElement('span');
      autoText.textContent = '自動';
      autoLabel.appendChild(autoCb);
      autoLabel.appendChild(autoText);

      const upBtn = document.createElement('button');
      upBtn.type = 'button';
      upBtn.className = 'btn btn-xs layer-order-btn';
      upBtn.textContent = '↑';
      upBtn.title = '前面（上）へ移動';
      upBtn.disabled = layer.index >= count - 1;
      upBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        engine.moveLayerUp(layer.id);
      });

      const downBtn = document.createElement('button');
      downBtn.type = 'button';
      downBtn.className = 'btn btn-xs layer-order-btn';
      downBtn.textContent = '↓';
      downBtn.title = '背面（下）へ移動';
      downBtn.disabled = layer.index <= 0;
      downBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        engine.moveLayerDown(layer.id);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn btn-xs layer-del-btn';
      delBtn.textContent = '×';
      delBtn.title = count <= 1 ? '最後の1枚は削除できません' : 'このレイヤーを削除';
      delBtn.disabled = count <= 1;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const res = engine.deleteLayer(layer.id);
        if (!res.ok && res.reason === 'min_layers_reached') {
          showFeedback('レイヤーは最低 1 枚必要です。', true);
        }
      });

      controls.appendChild(autoLabel);
      controls.appendChild(upBtn);
      controls.appendChild(downBtn);
      controls.appendChild(delBtn);

      li.appendChild(visBtn);
      li.appendChild(info);
      li.appendChild(controls);

      li.addEventListener('click', () => {
        engine.setActiveLayer(layer.id);
      });

      listEl.appendChild(li);
    }
  }

  const unsub = engine.on('state', renderList);
  renderList(engine.getState());

  return {
    element: section,
    destroy() {
      if (feedbackTimer) clearTimeout(feedbackTimer);
      unsub();
    },
  };
}
