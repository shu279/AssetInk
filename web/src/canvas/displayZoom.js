// Sidecar forwards pinches as Ctrl+wheel in Chrome. An ordinary wheel event
// there is a two-finger slide. The Mac trackpad keeps both gestures.
export function watchDisplayZoom(canvas) {
  const win = canvas.ownerDocument?.defaultView;
  if (!win?.screen || !['127.0.0.1', 'localhost'].includes(win.location?.hostname)) {
    return { pinchOnly: () => false, destroy() {} };
  }
  const screenSize = () => `${win.screen.width}x${win.screen.height}`;
  let size;
  let sidecar = false;
  let pending;
  async function refresh(force = false) {
    const next = screenSize();
    if (next === size && (!force || pending)) return;
    if (size !== next) sidecar = false;
    size = next;
    const ticket = {};
    pending = ticket;
    try {
      const result = await win.fetch('/canvas/sidecar', {
        headers: { 'X-AssetInk-Screen': size }, cache: 'no-store', signal: AbortSignal.timeout(2000),
      });
      const match = result.ok && (await result.json()).sidecar === true;
      if (ticket === pending) sidecar = match;
    } catch {
      if (ticket === pending) sidecar = false;
    } finally {
      if (ticket === pending) pending = null;
    }
  }
  const check = () => refresh();
  const focus = () => refresh(true);
  win.addEventListener('focus', focus);
  win.addEventListener('resize', check);
  canvas.addEventListener('pointerenter', check);
  check();
  return {
    pinchOnly() {
      // Moving a window between displays does not always produce a resize.
      if (size !== screenSize()) check();
      return sidecar;
    },
    destroy() {
      win.removeEventListener('focus', focus);
      win.removeEventListener('resize', check);
      canvas.removeEventListener('pointerenter', check);
    },
  };
}
