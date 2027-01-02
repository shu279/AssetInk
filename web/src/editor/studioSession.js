/** Opt-in local GPU control, separate from the manual server list and the mock. */
const phases = {
  checking: 'Checking quota and billing…', creating: 'Creating the A100…',
  starting: 'Starting the saved A100…', ssh: 'Opening the secure connection…',
  driver: 'Installing NVIDIA drivers…', reboot: 'Restarting after driver setup…',
  packages: 'Preparing the GPU environment…', model: 'Loading SDXL…',
  ready: 'GPU ready', stopping: 'Stopping the GPU…', unconfirmed: 'Check shutdown',
  error: 'Startup or connection failed', off: 'GPU off',
};

export function duration(seconds) {
  return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
    .map(n => String(n).padStart(2, '0')).join(':');
}

export function confirmation(s) {
  const limit = (s.hourlyUsd * s.maxMinutes / 60).toFixed(2);
  return [
    `Start one A100 in Tokyo for ${s.project}?`,
    `About $${s.hourlyUsd.toFixed(2)}/hour while running, including setup. The ${s.maxMinutes}-minute limit costs about $${limit} at this rate.`,
    `Keep 100 GiB for models at about $${s.diskMonthlyUsd}/month, even when stopped. Network, external IP and taxes are extra.`,
    'Auto-stop after 30 minutes without input. Enabled layers will be sent to this GPU for previews.',
  ].join('\n\n');
}

export function mountStudio({ panel, manager, autoPreview, layerStore, onAvailable }) {
  // Only the bundled, local Python server can opt in to cloud control.
  if (typeof window === 'undefined' || window.location?.hostname !== '127.0.0.1'
      || !panel?.prepend || !window.fetch) return () => {};
  const doc = panel.ownerDocument;
  const box = doc.createElement('section');
  box.className = 'studio-session';
  box.id = 'studio-session';
  box.hidden = true;
  box.innerHTML = `
    <div class="studio-session-heading"><strong>A100 · Tokyo</strong><span data-state role="status"></span></div>
    <div class="studio-session-meter"><span data-time></span><strong data-cost></strong></div>
    <div data-prices></div>
    <div data-note></div>
    <div class="studio-session-controls">
      <button type="button" class="btn btn-primary" id="studio-start">Connect AI</button>
      <button type="button" class="btn" id="studio-stop">Stop GPU</button>
    </div>`;
  panel.prepend(box);
  const by = selector => box.querySelector(selector);
  const start = by('#studio-start');
  const stop = by('#studio-stop');
  const state = by('[data-state]');
  const note = by('[data-note]');
  const prices = by('[data-prices]');
  const key = 'assetink.studio.session';
  let latest, timer, endpoint, previous, ownedEntry;
  let desired = null, attaching = false, connecting = false, pending = false, disposed = false;
  let lastEvent = -Infinity, warned = false, sequence = 0;
  const listeners = new AbortController();
  try { desired = window.sessionStorage.getItem(key); } catch { /* optional */ }

  function selectSession(id) {
    desired = id;
    try {
      if (id) window.sessionStorage.setItem(key, id);
      else window.sessionStorage.removeItem(key);
    } catch { /* optional */ }
  }

  function release() {
    if (endpoint && manager.getSelectedServer()?.id === endpoint) {
      manager.disconnect();
      if (previous && manager.getServers().some(s => s.id === previous)) manager.selectServer(previous);
    }
    if (ownedEntry && manager.getServers().some(s => s.id === ownedEntry)) manager.removeServer(ownedEntry);
    endpoint = previous = ownedEntry = null;
    connecting = false;
    selectSession(null);
  }

  function linked() {
    const selected = manager.getSelectedServer();
    return endpoint && selected?.id === endpoint && selected.url === latest?.url && manager.isConnected();
  }

  function display(s) {
    const off = ['off', 'error'].includes(s.state);
    const stopping = ['stopping', 'unconfirmed'].includes(s.state);
    const ready = s.state === 'ready';
    box.hidden = false;
    box.dataset.phase = s.state;
    box.dataset.stopReason = s.state === 'off' ? (s.reason || '') : '';
    state.textContent = linked() && ready ? 'Connected' : phases[s.state];
    by('[data-time]').textContent = (off && s.seconds ? 'Last ' : '') + duration(s.seconds);
    by('[data-cost]').textContent = `≈ $${s.estimatedUsd.toFixed(2)}`;
    prices.textContent = `GPU ≈ $${s.hourlyUsd.toFixed(2)}/h · Disk ≈ $${s.diskMonthlyUsd}/mo`;
    let hint = s.cached ? '' : 'First setup takes about 10 minutes.';
    if (s.reason === 'idle') hint = 'Stopped after 30 minutes idle.';
    if (s.reason === 'limit') hint = 'Session time limit reached.';
    if (!off) hint = 'You can keep drawing during setup.';
    if (ready) hint = `Idle stop in ${duration(s.remaining)} · Limit ${duration(Math.max(0, s.maxMinutes * 60 - s.seconds))}`;
    if (ready && !linked()) hint = attaching ? 'Connecting this canvas…' : 'GPU is running. Connect this canvas or stop the GPU.';
    if (stopping) hint = 'Waiting for shutdown confirmation…';
    note.textContent = s.message || hint;
    start.hidden = !off && (!ready || Boolean(linked()));
    start.textContent = ready ? 'Connect canvas' : 'Connect AI';
    start.disabled = pending || attaching;
    stop.hidden = off;
    stop.disabled = pending || stopping;
    stop.textContent = ready || stopping ? 'Stop GPU' : 'Cancel startup';
  }

  async function attach(s) {
    if (attaching || disposed) return;
    attaching = true;
    connecting = false;
    try {
      if (endpoint && !manager.getServers().some(x => x.id === endpoint && x.url === s.url)) {
        if (ownedEntry) manager.removeServer(ownedEntry);
        endpoint = ownedEntry = null;
      }
      if (!endpoint) {
        previous = manager.getSelectedServer()?.id;
        let entry = manager.getServers().find(x => x.url === s.url);
        if (!entry) {
          entry = manager.registerServer({ url: s.url, name: 'Studio A100', kindHint: 'gpu', transient: true });
          ownedEntry = entry.id;
        }
        endpoint = entry.id;
      }
      manager.selectServer(endpoint);
      const result = await manager.connect();
      if (disposed || !endpoint || desired !== s.session || latest.state !== 'ready') return;
      if (result.ok && result.health?.server_kind === 'gpu' && result.health.gpu?.available
          && result.health.gpu.device_name?.includes('A100')) {
        manager.setAutoPreviewPaused(false);
        // Show an existing sketch immediately, even if the mock already handled this revision.
        autoPreview.tick({ reason: 'studio_connect', forceLayers: true, onlyLayer: layerStore.activeLayerId });
      } else if (manager.getSelectedServer()?.id === endpoint) {
        manager.disconnect();
      }
    } finally {
      attaching = false;
      if (!disposed) display(latest);
    }
  }

  async function sync(action = 'status') {
    if (disposed) return;
    const ticket = ++sequence;
    clearTimeout(timer);
    if (action !== 'status') pending = true;
    try {
      const options = { cache: 'no-store', signal: AbortSignal.timeout(12000) };
      if (action !== 'status') {
        options.method = 'POST';
        options.headers = { 'X-AssetInk-Token': latest.nonce, 'X-AssetInk-Session': latest.session || '' };
      }
      const response = await window.fetch('/studio/' + action, options);
      if (response.status === 404 && !latest) return;
      if (!response.ok && response.status !== 409) throw new Error('Studio unavailable');
      const s = await response.json();
      if (disposed || ticket !== sequence) return;
      const first = !latest;
      latest = s;
      warned = false;
      if (action === 'start' && response.ok) selectSession(s.session);
      if (first || action === 'start') connecting = Boolean(s.session && s.session === desired);
      if (!s.session || desired !== s.session || ['stopping', 'unconfirmed'].includes(s.state)) {
        if (desired || endpoint) release();
      }
      display(s);
      if (first) onAvailable?.();
      if (s.state === 'ready' && connecting) await attach(s);
    } catch {
      if (!disposed && latest) {
        warned = true;
        note.textContent = 'Status unavailable. Check Compute Engine before assuming the GPU has stopped.';
      }
    } finally {
      if (!disposed && ticket === sequence) {
        pending = false;
        if (latest && !warned) display(latest);
        if (latest) timer = setTimeout(sync, ['off', 'error'].includes(latest.state) ? 8000 : 2000);
      }
    }
  }

  start.onclick = () => {
    if (!latest || pending || attaching || start.hidden) return;
    if (latest.state === 'ready') {
      selectSession(latest.session);
      void attach(latest);
    } else if (window.confirm(confirmation(latest))) {
      manager.disconnect();
      start.disabled = true;
      void sync('start');
    }
  };
  stop.onclick = () => {
    if (pending || stop.disabled || stop.hidden) return;
    release();
    stop.disabled = true;
    void sync('stop');
  };
  function onInput(event) {
    if (box.contains(event.target) || !event.isTrusted || pending || !linked() || latest?.state !== 'ready') return;
    if (event.type === 'pointermove' && !event.buttons) return;
    const now = performance.now();
    if (now - lastEvent < 10000) return;
    lastEvent = now;
    void sync('activity');
  }
  for (const type of ['pointerdown', 'pointermove', 'keydown', 'wheel', 'input']) {
    doc.addEventListener(type, onInput, { capture: true, passive: true, signal: listeners.signal });
  }
  void sync();
  return () => {
    disposed = true;
    clearTimeout(timer);
    listeners.abort();
    box.remove();
  };
}
