import { isTestServer } from './connectionManager.js';
import { RENDER_SIZES, renderOptions, renderVisibleLayers } from './finalRender.js';
import { triggerPngDownload } from '../storage/pngExport.js';
import { WORKSPACE_VIEWS } from './projectSessionCoordinator.js';

const ARTWORK_EVENTS = new Set(['layer:revision', 'layer:visibility', 'layers:change', 'document:reset']);
const PROMPT_EVENTS = new Set([
  'global:prompt', 'global:negative', 'global:reference', 'material:add', 'material:update',
  'material:delete', 'palette:material-reference', 'palette:restore',
]);

export function mountFinalRender(app, root) {
  const { connectionManager: manager, projectSession, layerStore, paletteStore, generationSettings, engine } = app;
  const run = root.getElementById('btn-final-render');
  const download = root.getElementById('btn-render-download');
  const status = root.getElementById('render-status');
  const dimensions = root.getElementById('render-dimensions');
  const result = root.getElementById('render-result');
  const buttons = RENDER_SIZES.map(size => root.getElementById(`render-size-${size}`));
  let edge = RENDER_SIZES[0];
  let current = null;
  let rendered = null;
  let message = '';
  let transforming = engine.hasActiveTransform();

  function clearResult() {
    if (!rendered) return;
    result.removeChild(rendered.canvas);
    rendered.canvas.width = 0;
    rendered = null;
  }

  function refresh() {
    const sizes = renderOptions(layerStore, manager.capabilities);
    const selected = sizes.find(option => option.edge === edge && option.supported)
      || sizes.find(option => option.supported);
    if (selected?.edge !== edge) clearResult();
    if (selected) edge = selected.edge;
    for (const [i, button] of buttons.entries()) {
      button.disabled = !sizes[i].supported || !!current;
      button.setAttribute('aria-pressed', String(sizes[i] === selected));
    }
    dimensions.textContent = selected ? `${selected.width} × ${selected.height} px` : '';
    run.disabled = !current && (!selected || !manager.isGeneratable() || engine.hasActiveTransform());
    run.textContent = current ? 'Cancel' : 'Render Visible Layers';
    run.classList.toggle('btn-primary', !rendered && !current);
    download.classList.toggle('is-hidden', !rendered);
    let hint = '';
    if (rendered) hint = rendered.testServer ? 'Test render · No AI' : '';
    else if (!selected) hint = 'No supported render size.';
    else if (!manager.isGeneratable()) hint = 'Connect in Server to render.';
    else if (engine.hasActiveTransform()) hint = 'Apply or cancel the transform first.';
    else if (isTestServer(manager.health)) hint = 'Test server · No AI';
    if (!rendered && selected?.tiles && manager.isGeneratable() && !engine.hasActiveTransform()) {
      hint = [hint, `Up to ${selected.tiles.length} tiles per layer`].filter(Boolean).join(' · ');
    }
    status.textContent = message || hint;
  }

  function reset(reason = '') {
    const previous = current;
    current = null;
    previous?.abort();
    clearResult();
    message = reason;
    refresh();
  }

  async function runOrCancel() {
    if (current) {
      reset();
      return;
    }
    if (run.disabled || engine.getState().isDrawing) return;
    reset();
    const job = new AbortController();
    current = job;
    const testServer = isTestServer(manager.health);
    projectSession.recordUserActivity('final-render');
    refresh();
    try {
      const output = await renderVisibleLayers(app, edge, {
        signal: job.signal,
        onProgress(index, total, part, parts) {
          message = parts > 1
            ? `Layer ${index}/${total} · Tile ${part}/${parts}`
            : total > 1 ? `Rendering layer ${index} of ${total}…` : 'Rendering…';
          refresh();
        },
      });
      if (current !== job) return;
      rendered = { ...output, testServer };
      result.appendChild(output.canvas);
      message = '';
    } catch (err) {
      if (current === job) message = err.message || 'Render failed.';
    } finally {
      if (current === job) {
        current = null;
        refresh();
      }
    }
  }

  function save() {
    if (!rendered) return;
    const name = (projectSession.activeProjectName || 'AssetInk').replace(/[\\/:*?"<>|]/g, '-');
    triggerPngDownload(rendered.blob, `${name}-${rendered.width}x${rendered.height}.png`);
  }

  const choose = buttons.map((button, i) => {
    const onClick = () => {
      if (edge === RENDER_SIZES[i] || button.disabled) return;
      edge = RENDER_SIZES[i];
      reset();
    };
    button.addEventListener('click', onClick);
    return () => button.removeEventListener('click', onClick);
  });
  run.addEventListener('click', runOrCancel);
  download.addEventListener('click', save);
  const invalidate = () => reset(current ? 'Artwork changed. Render again.' : '');
  const unsubs = [
    ...choose,
    layerStore.subscribe(event => { if (ARTWORK_EVENTS.has(event.type)) invalidate(); }),
    paletteStore.subscribe(event => { if (PROMPT_EVENTS.has(event.type)) invalidate(); }),
    generationSettings.subscribe((_, event) => {
      if (event?.strengthChanged || event?.interiorAlphaChanged || event?.cropDetailChanged ||
          event?.synthesisModeChanged || event?.type === 'settings:restore') invalidate();
    }),
    engine.on('state', state => {
      // A no-op transform still ends the session, without a commit or cancel event.
      if (transforming !== state.transform.active) {
        transforming = state.transform.active;
        refresh();
      }
    }),
    manager.subscribe(refresh),
    projectSession.on('project:switched', () => reset()),
    projectSession.on('view:change', ({ to }) => {
      if (current && to === WORKSPACE_VIEWS.MENU) reset();
    }),
  ];
  refresh();
  return () => {
    for (const unsubscribe of unsubs) unsubscribe();
    run.removeEventListener('click', runOrCancel);
    download.removeEventListener('click', save);
    reset();
  };
}
