/**
 * Pure coordinate transformation and viewport math for AssetInk canvas.
 *
 * Shared contract (#3/#4/#5/#6/#9/#11):
 * - Origin (0, 0) is top-left; +x goes right [0, width), +y goes down [0, height).
 * - Integer pixel (x, y) spans [x, x + 1) x [y, y + 1) with center (x + 0.5, y + 0.5).
 * - Canvas dimensions (canvasWidth, canvasHeight) are positive integers in image pixels.
 * - Zoom, pan, CSS viewport size, and devicePixelRatio affect display rendering only
 *   and never mutate underlying image pixel dimensions.
 */

export const MIN_CANVAS_SIZE = 64;
export const MAX_CANVAS_SIZE = 4096;
export const MIN_ZOOM = 0.1;
export const MAX_ZOOM = 32;

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

export function clampZoom(zoom) {
  return clamp(zoom, MIN_ZOOM, MAX_ZOOM);
}

/**
 * Validate positive integer canvas pixel dimensions.
 */
export function validateCanvasDimensions(width, height) {
  const w = Number(width);
  const h = Number(height);
  if (!Number.isInteger(w) || !Number.isInteger(h)) {
    throw new RangeError(`Canvas dimensions must be integers (got ${width} x ${height}).`);
  }
  if (w < MIN_CANVAS_SIZE || w > MAX_CANVAS_SIZE || h < MIN_CANVAS_SIZE || h > MAX_CANVAS_SIZE) {
    throw new RangeError(
      `Canvas dimensions must be between ${MIN_CANVAS_SIZE} and ${MAX_CANVAS_SIZE} pixels (got ${w} x ${h}).`
    );
  }
  return { width: w, height: h };
}

/**
 * Normalize optional safe insets (CSS pixels occluded by floating chrome around the viewport).
 */
export function normalizeSafeInsets(safeInsets) {
  if (!safeInsets || typeof safeInsets !== 'object') {
    return { top: 0, right: 0, bottom: 0, left: 0 };
  }
  return {
    top: Number.isFinite(safeInsets.top) ? Math.max(0, safeInsets.top) : 0,
    right: Number.isFinite(safeInsets.right) ? Math.max(0, safeInsets.right) : 0,
    bottom: Number.isFinite(safeInsets.bottom) ? Math.max(0, safeInsets.bottom) : 0,
    left: Number.isFinite(safeInsets.left) ? Math.max(0, safeInsets.left) : 0,
  };
}

/**
 * Compute zoom and pan that center the full canvas inside the unobstructed viewport area.
 * Optional `safeInsets` keeps initial framing clear of floating chrome while allowing zoom
 * and pan to expand the canvas full-bleed behind all translucent toolbars and panels.
 */
export function fitCanvasInViewport(viewport, options = {}) {
  const padding = Number.isFinite(options.padding) ? Math.max(0, options.padding) : 32;
  const maxFitZoom = Number.isFinite(options.maxZoom) ? options.maxZoom : 4;

  const vw = Math.max(1, viewport.viewportWidth);
  const vh = Math.max(1, viewport.viewportHeight);
  const rawInsets = normalizeSafeInsets(options.safeInsets);
  const usableW = vw - rawInsets.left - rawInsets.right;
  const usableH = vh - rawInsets.top - rawInsets.bottom;
  const useInsets = usableW > 120 && usableH > 120;
  const insetLeft = useInsets ? rawInsets.left : 0;
  const insetRight = useInsets ? rawInsets.right : 0;
  const insetTop = useInsets ? rawInsets.top : 0;
  const insetBottom = useInsets ? rawInsets.bottom : 0;

  const regionW = vw - insetLeft - insetRight;
  const regionH = vh - insetTop - insetBottom;
  const availW = Math.max(1, regionW - padding * 2);
  const availH = Math.max(1, regionH - padding * 2);

  const rawZoom = Math.min(availW / viewport.canvasWidth, availH / viewport.canvasHeight);
  const zoom = clampZoom(Math.min(rawZoom, maxFitZoom));

  const panX = insetLeft + (regionW - viewport.canvasWidth * zoom) / 2;
  const panY = insetTop + (regionH - viewport.canvasHeight * zoom) / 2;

  return {
    ...viewport,
    zoom,
    panX,
    panY,
  };
}

/**
 * Create an initial viewport state. Auto-fits if zoom/pan are omitted.
 */
export function createViewportState({
  canvasWidth,
  canvasHeight,
  viewportWidth = 800,
  viewportHeight = 600,
  dpr = 1,
  zoom,
  panX,
  panY,
  padding = 32,
  safeInsets = null,
}) {
  const { width, height } = validateCanvasDimensions(canvasWidth, canvasHeight);
  const safeVw = Math.max(1, Number.isFinite(viewportWidth) ? viewportWidth : 800);
  const safeVh = Math.max(1, Number.isFinite(viewportHeight) ? viewportHeight : 600);
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;

  const base = {
    canvasWidth: width,
    canvasHeight: height,
    viewportWidth: safeVw,
    viewportHeight: safeVh,
    dpr: safeDpr,
    zoom: 1,
    panX: 0,
    panY: 0,
  };

  if (Number.isFinite(zoom) && Number.isFinite(panX) && Number.isFinite(panY)) {
    return {
      ...base,
      zoom: clampZoom(zoom),
      panX,
      panY,
    };
  }

  return fitCanvasInViewport(base, { padding, safeInsets });
}

/**
 * Set zoom level while keeping the canvas pixel under (anchorLocalX, anchorLocalY) stationary.
 */
export function setViewportZoom(viewport, nextZoom, anchorLocalX, anchorLocalY) {
  const anchorX = Number.isFinite(anchorLocalX) ? anchorLocalX : viewport.viewportWidth / 2;
  const anchorY = Number.isFinite(anchorLocalY) ? anchorLocalY : viewport.viewportHeight / 2;

  const clamped = clampZoom(nextZoom);
  const canvasX = (anchorX - viewport.panX) / viewport.zoom;
  const canvasY = (anchorY - viewport.panY) / viewport.zoom;

  return {
    ...viewport,
    zoom: clamped,
    panX: anchorX - canvasX * clamped,
    panY: anchorY - canvasY * clamped,
  };
}

/**
 * Multiply current zoom by zoomFactor around a viewport-local CSS anchor point.
 */
export function zoomAtPoint(viewport, zoomFactor, anchorLocalX, anchorLocalY) {
  if (!Number.isFinite(zoomFactor) || zoomFactor <= 0) {
    return viewport;
  }
  return setViewportZoom(viewport, viewport.zoom * zoomFactor, anchorLocalX, anchorLocalY);
}

/**
 * Translate viewport pan by CSS pixel delta.
 */
export function panViewport(viewport, deltaLocalX, deltaLocalY) {
  const dx = Number.isFinite(deltaLocalX) ? deltaLocalX : 0;
  const dy = Number.isFinite(deltaLocalY) ? deltaLocalY : 0;
  return {
    ...viewport,
    panX: viewport.panX + dx,
    panY: viewport.panY + dy,
  };
}

/**
 * Update viewport CSS dimensions and/or devicePixelRatio (e.g., window resize or
 * moving window between Mac Retina and iPad Sidecar) without changing image dimensions
 * or zoom level. Keeps the canvas centered relative to the viewport delta.
 */
export function resizeViewport(viewport, nextViewportWidth, nextViewportHeight, nextDpr = viewport.dpr) {
  const vw = Math.max(1, Number.isFinite(nextViewportWidth) ? nextViewportWidth : viewport.viewportWidth);
  const vh = Math.max(1, Number.isFinite(nextViewportHeight) ? nextViewportHeight : viewport.viewportHeight);
  const dpr = Number.isFinite(nextDpr) && nextDpr > 0 ? nextDpr : viewport.dpr;

  const dx = (vw - viewport.viewportWidth) / 2;
  const dy = (vh - viewport.viewportHeight) / 2;

  return {
    ...viewport,
    viewportWidth: vw,
    viewportHeight: vh,
    dpr,
    panX: viewport.panX + dx,
    panY: viewport.panY + dy,
  };
}

/**
 * Convert browser client coordinates (clientX, clientY) to image canvas pixel coordinates.
 *
 * @param {number} clientX - PointerEvent.clientX
 * @param {number} clientY - PointerEvent.clientY
 * @param {{ left: number, top: number }} rect - Viewport element getBoundingClientRect()
 * @param {object} viewport - Viewport state
 * @returns {{ x: number, y: number, pixelX: number, pixelY: number, localX: number, localY: number, inBounds: boolean }}
 */
export function screenToCanvas(clientX, clientY, rect, viewport) {
  const left = rect ? rect.left : 0;
  const top = rect ? rect.top : 0;
  const localX = clientX - left;
  const localY = clientY - top;
  const x = (localX - viewport.panX) / viewport.zoom;
  const y = (localY - viewport.panY) / viewport.zoom;
  const pixelX = Math.floor(x);
  const pixelY = Math.floor(y);
  const inBounds = x >= 0 && x < viewport.canvasWidth && y >= 0 && y < viewport.canvasHeight;

  return { x, y, pixelX, pixelY, localX, localY, inBounds };
}

/**
 * Convert image canvas pixel coordinates to browser viewport-local and client CSS coordinates.
 */
export function canvasToScreen(canvasX, canvasY, rect, viewport) {
  const left = rect ? rect.left : 0;
  const top = rect ? rect.top : 0;
  const localX = canvasX * viewport.zoom + viewport.panX;
  const localY = canvasY * viewport.zoom + viewport.panY;

  return {
    localX,
    localY,
    clientX: localX + left,
    clientY: localY + top,
  };
}

/**
 * Physical backing store pixel dimensions for the display canvas element.
 */
export function getDisplayBackingSize(viewport) {
  return {
    width: Math.max(1, Math.round(viewport.viewportWidth * viewport.dpr)),
    height: Math.max(1, Math.round(viewport.viewportHeight * viewport.dpr)),
  };
}

/**
 * Map a rectangle in canvas image coordinates to viewport-local CSS coordinates.
 */
export function canvasRectToScreenRect(x, y, width, height, viewport) {
  return {
    x: x * viewport.zoom + viewport.panX,
    y: y * viewport.zoom + viewport.panY,
    width: width * viewport.zoom,
    height: height * viewport.zoom,
  };
}
