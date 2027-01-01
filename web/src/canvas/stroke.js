/**
 * Stroke interpolation, pressure fallback, dirty-bounds tracking, and Canvas 2D rendering.
 *
 * Strokes are rasterized at full alpha onto an offscreen stroke scratch canvas, then
 * composited once onto the active drawing layer (source-over at stroke opacity for brush,
 * destination-out at 1.0 alpha for eraser). This guarantees uniform stroke opacity without
 * stamp accumulation and gives #6 an exact per-stroke footprint for semantic mask sync.
 */

import { clamp } from './coordinates.js';

export const MIN_BRUSH_SIZE = 1;
export const MAX_BRUSH_SIZE = 128;

/**
 * Compute effective brush/eraser diameter in canvas pixels.
 *
 * By default (pressureAffectsSize === false), always returns exact baseSize so mouse,
 * trackpad, Sidecar-as-mouse, and constant/zero pressure inputs draw cleanly at the
 * user-selected thickness. When pressureAffectsSize is enabled, modulates size only for
 * pen inputs reporting positive pressure; otherwise falls back safely to baseSize.
 */
export function computeEffectiveSize({
  baseSize,
  pressure,
  pointerType = 'mouse',
  pressureAffectsSize = false,
  minScale = 0.25,
}) {
  const safeBase = clamp(Number(baseSize) || 1, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE);
  if (!pressureAffectsSize) {
    return safeBase;
  }
  if (pointerType !== 'pen') {
    return safeBase;
  }
  if (!Number.isFinite(pressure) || pressure <= 0) {
    return safeBase;
  }
  const normalized = clamp(pressure, 0, 1);
  const scale = minScale + (1 - minScale) * normalized;
  return Math.max(MIN_BRUSH_SIZE, safeBase * scale);
}

/**
 * Interpolate evenly spaced dab points along segment p0 -> p1.
 */
export function interpolateSegment(p0, p1, options = {}) {
  const spacingRatio = Number.isFinite(options.spacingRatio) ? Math.max(0.05, options.spacingRatio) : 0.18;
  const includeStart = Boolean(options.includeStart);

  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const dist = Math.hypot(dx, dy);

  const minSize = Math.max(MIN_BRUSH_SIZE, Math.min(p0.size, p1.size));
  const step = Math.max(0.5, minSize * spacingRatio);
  const steps = Math.max(1, Math.ceil(dist / step));

  const points = [];
  if (includeStart) {
    points.push({ x: p0.x, y: p0.y, size: p0.size });
  }
  if (dist === 0) {
    if (!includeStart) {
      points.push({ x: p1.x, y: p1.y, size: p1.size });
    }
    return points;
  }

  for (let i = 1; i <= steps; i += 1) {
    const t = i / steps;
    points.push({
      x: p0.x + dx * t,
      y: p0.y + dy * t,
      size: p0.size + (p1.size - p0.size) * t,
    });
  }
  return points;
}

/**
 * Create an empty axis-aligned bounding box tracker.
 */
export function createBounds() {
  return {
    minX: Infinity,
    minY: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
    maxSize: 0,
    isEmpty: true,
  };
}

/**
 * Expand bounds in place to include a circle centered at (x, y) with given diameter.
 */
export function expandBounds(bounds, x, y, diameter) {
  const radius = Math.max(0.5, diameter / 2);
  bounds.minX = Math.min(bounds.minX, x - radius);
  bounds.minY = Math.min(bounds.minY, y - radius);
  bounds.maxX = Math.max(bounds.maxX, x + radius);
  bounds.maxY = Math.max(bounds.maxY, y + radius);
  bounds.maxSize = Math.max(bounds.maxSize, diameter);
  bounds.isEmpty = false;
  return bounds;
}

/**
 * Convert floating-point stroke bounds into a clamped integer pixel rectangle.
 * Returns null if the stroke never intersected the canvas bounds.
 */
export function clampBoundsToCanvas(bounds, canvasWidth, canvasHeight, pad = 4) {
  if (!bounds || bounds.isEmpty) {
    return null;
  }
  const x0 = Math.max(0, Math.floor(bounds.minX - pad));
  const y0 = Math.max(0, Math.floor(bounds.minY - pad));
  const x1 = Math.min(canvasWidth, Math.ceil(bounds.maxX + pad));
  const y1 = Math.min(canvasHeight, Math.ceil(bounds.maxY + pad));

  const width = x1 - x0;
  const height = y1 - y0;
  if (width <= 0 || height <= 0) {
    return null;
  }
  return { x: x0, y: y0, width, height };
}

/**
 * Stamp a circular dab onto a Canvas 2D context at full alpha.
 */
export function drawDab(ctx, x, y, diameter, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0.5, diameter / 2), 0, Math.PI * 2);
  ctx.fill();
}

/**
 * Active stroke session that smoothly rasterizes continuous input points onto a
 * dedicated full-alpha scratch canvas and tracks the dirty bounding rectangle.
 */
export class StrokeSession {
  constructor({ tool, color, opacity, baseSize, pressureAffectsSize, pointerId, pointerType }) {
    this.tool = tool;
    this.color = tool === 'eraser' ? '#000000' : color;
    this.opacity = tool === 'eraser' ? 1.0 : clamp(opacity, 0.01, 1.0);
    this.baseSize = clamp(baseSize, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE);
    this.pressureAffectsSize = Boolean(pressureAffectsSize);
    this.pointerId = pointerId;
    this.pointerType = pointerType;
    this.points = [];
    this.lastMidpoint = null;
    this.lastSize = null;
    this.bounds = createBounds();
    this.startedAt = Date.now();
  }

  /**
   * Append a new canvas-space point and render the incremental stroke segment onto ctx.
   */
  addPoint(ctx, { x, y, pressure = 0.5, pointerType = this.pointerType, isLift = false }) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return null;
    }
    const keepPrevSizeOnLift =
      isLift && this.lastSize !== null && (!Number.isFinite(pressure) || pressure <= 0);
    const size = keepPrevSizeOnLift
      ? this.lastSize
      : computeEffectiveSize({
          baseSize: this.baseSize,
          pressure,
          pointerType,
          pressureAffectsSize: this.pressureAffectsSize,
        });
    this.lastSize = size;
    const pt = { x, y, size };
    expandBounds(this.bounds, x, y, size);

    const prevCount = this.points.length;
    this.points.push(pt);

    ctx.save();
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1.0;

    if (prevCount === 0) {
      drawDab(ctx, pt.x, pt.y, pt.size, this.color);
      this.lastMidpoint = { x: pt.x, y: pt.y };
      ctx.restore();
      return pt;
    }

    const prev = this.points[prevCount - 1];
    const dist = Math.hypot(pt.x - prev.x, pt.y - prev.y);
    if (dist < 0.01) {
      // Stationary pressure ramp (e.g. pressing Apple Pencil harder in place) still expands dab.
      if (pt.size > prev.size + 0.25) {
        drawDab(ctx, pt.x, pt.y, pt.size, this.color);
      }
      ctx.restore();
      return pt;
    }

    const variableSize = Math.abs(pt.size - prev.size) > 0.25;
    if (variableSize) {
      // Smooth variable-diameter stamps for pressure-sensitive strokes.
      const minSize = Math.max(MIN_BRUSH_SIZE, Math.min(prev.size, pt.size));
      const step = Math.max(0.5, minSize * 0.15);
      const steps = Math.max(1, Math.ceil(dist / step));
      const dx = pt.x - prev.x;
      const dy = pt.y - prev.y;
      const dSize = pt.size - prev.size;
      for (let i = 1; i <= steps; i += 1) {
        const t = i / steps;
        drawDab(ctx, prev.x + dx * t, prev.y + dy * t, prev.size + dSize * t, this.color);
      }
    } else {
      // Exact round-capped segment connecting every coalesced pointer sample without corner cutting.
      ctx.strokeStyle = this.color;
      ctx.lineWidth = pt.size;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      ctx.moveTo(prev.x, prev.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
    }
    this.lastMidpoint = { x: pt.x, y: pt.y };

    ctx.restore();
    return pt;
  }

  /**
   * Finalize hook (retained for session lifecycle consistency).
   */
  finish() {
    // All points are rendered directly through their exact coordinates in addPoint().
  }
}
