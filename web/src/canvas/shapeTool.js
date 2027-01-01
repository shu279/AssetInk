/**
 * Pure-JS Shape Tool interaction state machine, typed-array rasterizer,
 * and atomic layer-buffer compositor for AssetInk (Issue #196).
 *
 * Design guarantees:
 * - Zero DOM and zero Canvas2D dependency: runs identically in headless Node.js
 *   tests and browser runtime on exact `(width, height)` canvas pixel coordinates.
 * - Supports 3 shape types (`rect`, `ellipse`, `polygon`) and 3 paint modes
 *   (`fill` default, `fill_stroke`, `stroke`).
 * - Concave polygon scanline even-odd rasterizer fills strictly the closed interior
 *   of concave shapes (L-shape, C-shape, stars, self-intersecting polygons).
 * - Exact Euclidean ellipse distance solver guarantees uniform stroke thickness
 *   even on high-eccentricity ellipses.
 * - Strict active selection intersection (`regionMaskData` RGBA alpha >= 128)
 *   clips both fill and stroke masks before a single pixel is written.
 * - Strict `stroke`-only contract: interior pixels and interior `semanticMask`
 *   material IDs remain 100% untouched.
 * - Premultiplied source-over blending (Fill first, then Stroke over Fill in
 *   `fill_stroke` mode) mutates buffers atomically and returns the exact dirty
 *   rect for 1-step Undo/Redo.
 */

import { clamp } from './coordinates.js';
import { parseHexColor } from './fill.js';

export const SHAPE_TYPES = Object.freeze({
  RECT: 'rect',
  ELLIPSE: 'ellipse',
  POLYGON: 'polygon',
});

export const SHAPE_PAINT_MODES = Object.freeze({
  FILL: 'fill',
  FILL_STROKE: 'fill_stroke',
  STROKE: 'stroke',
});

export const SHAPE_DRAFT_STATES = Object.freeze({
  IDLE: 'idle',
  DRAWING: 'drawing',
  COMMITTED: 'committed',
  CANCELLED: 'cancelled',
});

export const DEFAULT_SHAPE_TYPE = SHAPE_TYPES.RECT;
export const DEFAULT_SHAPE_PAINT_MODE = SHAPE_PAINT_MODES.FILL;
export const MIN_SHAPE_STROKE_WIDTH = 1;
export const MAX_SHAPE_STROKE_WIDTH = 64;
export const DEFAULT_SHAPE_STROKE_WIDTH = 4;
export const DEFAULT_SHAPE_STROKE_COLOR = '#1F2937';
export const DEFAULT_SHAPE_FILL_COLOR = '#2B6CB0';
export const DEFAULT_POLYGON_CLOSE_RADIUS = 12;
export const MIN_SHAPE_DRAG_PX = 1;

const VALID_SHAPE_TYPES = new Set(Object.values(SHAPE_TYPES));
const VALID_PAINT_MODES = new Set(Object.values(SHAPE_PAINT_MODES));
const HEX_COLOR_RE = /^#(?:[0-9a-f]{3}|[0-9a-f]{4}|[0-9a-f]{6}|[0-9a-f]{8})$/i;
const RGB_COLOR_RE = /^rgba?\(\s*\d+\s*,\s*\d+\s*,\s*\d+(?:\s*,\s*[\d.]+)?\s*\)$/i;
const DUPLICATE_VERTEX_EPS_SQ = 0.25;
const BOUNDARY_TIE_EPS = 1e-9;

function isFinitePoint(pt) {
  return Boolean(pt && Number.isFinite(Number(pt.x)) && Number.isFinite(Number(pt.y)));
}

function toPoint(pt) {
  return { x: Number(pt.x), y: Number(pt.y) };
}

/**
 * Normalize a shape type string to one of `SHAPE_TYPES`.
 */
export function normalizeShapeType(value, fallback = DEFAULT_SHAPE_TYPE) {
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase();
    if (VALID_SHAPE_TYPES.has(normalized)) {
      return normalized;
    }
  }
  return fallback;
}

/**
 * Normalize a shape paint mode string to one of `SHAPE_PAINT_MODES`.
 */
export function normalizeShapePaintMode(value, fallback = DEFAULT_SHAPE_PAINT_MODE) {
  if (typeof value === 'string') {
    const normalized = value.trim().toLowerCase();
    if (VALID_PAINT_MODES.has(normalized)) {
      return normalized;
    }
  }
  return fallback;
}

/**
 * Clamp stroke width to integer `1..64`, falling back safely on non-finite input.
 */
export function clampShapeStrokeWidth(value, fallback = DEFAULT_SHAPE_STROKE_WIDTH) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  return clamp(Math.round(num), MIN_SHAPE_STROKE_WIDTH, MAX_SHAPE_STROKE_WIDTH);
}

/**
 * Normalize opacity into `[0, 1]`.
 */
export function normalizeShapeOpacity(value, fallback = 1.0) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return clamp(Number(fallback), 0, 1);
  }
  return clamp(num, 0, 1);
}

/**
 * Normalize a hex or rgb() color string, falling back cleanly if invalid.
 */
export function normalizeShapeColor(value, fallback = DEFAULT_SHAPE_STROKE_COLOR) {
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (HEX_COLOR_RE.test(trimmed) || RGB_COLOR_RE.test(trimmed)) {
      return trimmed;
    }
  }
  return fallback;
}

export function paintModeUsesFill(paintMode) {
  const mode = normalizeShapePaintMode(paintMode);
  return mode === SHAPE_PAINT_MODES.FILL || mode === SHAPE_PAINT_MODES.FILL_STROKE;
}

export function paintModeUsesStroke(paintMode) {
  const mode = normalizeShapePaintMode(paintMode);
  return mode === SHAPE_PAINT_MODES.FILL_STROKE || mode === SHAPE_PAINT_MODES.STROKE;
}

/**
 * Create a normalized shape settings object suitable for persisting last-used
 * tool options across consecutive shapes.
 */
export function createShapeSettings(overrides = {}) {
  const src = overrides && typeof overrides === 'object' ? overrides : {};
  return {
    shapeType: normalizeShapeType(src.shapeType, DEFAULT_SHAPE_TYPE),
    paintMode: normalizeShapePaintMode(src.paintMode, DEFAULT_SHAPE_PAINT_MODE),
    strokeWidth: clampShapeStrokeWidth(src.strokeWidth, DEFAULT_SHAPE_STROKE_WIDTH),
    strokeColor: normalizeShapeColor(src.strokeColor, DEFAULT_SHAPE_STROKE_COLOR),
  };
}

/**
 * Compute normalized axis-aligned bounding box `{ x, y, width, height }` from
 * two diagonal points. When `constrain` is true, locks aspect ratio to 1:1
 * (square / circle) anchored at `start`.
 */
export function computeShapeBoundsFromPoints(start, end, { constrain = false } = {}) {
  if (!isFinitePoint(start) || !isFinitePoint(end)) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const sx = Number(start.x);
  const sy = Number(start.y);
  let dx = Number(end.x) - sx;
  let dy = Number(end.y) - sy;

  if (constrain) {
    const side = Math.max(Math.abs(dx), Math.abs(dy));
    dx = (dx < 0 ? -1 : 1) * side;
    dy = (dy < 0 ? -1 : 1) * side;
  }

  const ex = sx + dx;
  const ey = sy + dy;
  const x0 = Math.min(sx, ex);
  const y0 = Math.min(sy, ey);
  const x1 = Math.max(sx, ex);
  const y1 = Math.max(sy, ey);
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/**
 * Compute exact Euclidean distance from offset `(dx, dy)` (relative to center)
 * to the perimeter of an axis-aligned ellipse with semi-axes `(rx, ry)`.
 *
 * Uses Dave Eberly's safeguarded 1D root-finder on the strictly decreasing,
 * strictly convex rational function `F(u)` for exact accuracy across all
 * aspect ratios and evolute interiors.
 */
export function distanceToEllipse(dx, dy, rx, ry) {
  const ax = Math.abs(dx);
  const ay = Math.abs(dy);
  if (rx <= 0 || ry <= 0) {
    return Math.hypot(ax, ay);
  }
  if (Math.abs(rx - ry) <= 1e-7) {
    return Math.abs(Math.hypot(ax, ay) - rx);
  }

  let e0;
  let e1;
  let y0;
  let y1;
  if (rx >= ry) {
    e0 = rx;
    e1 = ry;
    y0 = ax;
    y1 = ay;
  } else {
    e0 = ry;
    e1 = rx;
    y0 = ay;
    y1 = ax;
  }

  if (y1 <= 1e-12) {
    const numer0 = e0 * y0;
    const denom = e0 * e0 - e1 * e1;
    if (numer0 < denom) {
      const xde0 = numer0 / denom;
      const x0 = e0 * xde0;
      const x1 = e1 * Math.sqrt(Math.max(0, 1 - xde0 * xde0));
      return Math.hypot(x0 - y0, x1);
    }
    return Math.abs(y0 - e0);
  }

  if (y0 <= 1e-12) {
    return Math.abs(y1 - e1);
  }

  const ratio = e0 / e1;
  const r = ratio * ratio;
  const z0 = y0 / e0;
  const z1 = y1 / e1;
  const rz0 = r * z0;
  const fAt1 = z0 * z0 + z1 * z1 - 1;
  if (Math.abs(fAt1) <= 1e-12) {
    return 0;
  }

  let uLo = z1;
  let uHi = Math.hypot(rz0, z1);
  if (fAt1 < 0) {
    uHi = Math.min(uHi, 1);
  } else {
    uLo = Math.max(uLo, 1);
  }

  let u = 0.5 * (uLo + uHi);
  const rMinus1 = r - 1;
  const rz0Sq = rz0 * rz0;
  const z1Sq = z1 * z1;

  for (let iter = 0; iter < 32; iter += 1) {
    const denom0 = u + rMinus1;
    const g0 = rz0 / denom0;
    const g1 = z1 / u;
    const f = g0 * g0 + g1 * g1 - 1;
    if (Math.abs(f) <= 1e-12 || uHi - uLo <= 1e-12) {
      break;
    }
    if (f > 0) {
      uLo = u;
    } else {
      uHi = u;
    }
    const df = -2 * (rz0Sq / (denom0 * denom0 * denom0) + z1Sq / (u * u * u));
    const candidate = df !== 0 ? u - f / df : 0.5 * (uLo + uHi);
    if (candidate > uLo && candidate < uHi) {
      u = candidate;
    } else {
      u = 0.5 * (uLo + uHi);
    }
  }

  const closestX0 = (r * y0) / (u + rMinus1);
  const closestX1 = y1 / u;
  return Math.hypot(closestX0 - y0, closestX1 - y1);
}

/**
 * Compute squared Euclidean distance and closest point from `(px, py)` to segment `A -> B`.
 */
export function closestPointOnSegment(px, py, ax, ay, bx, by) {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  let t = 0;
  if (lenSq > 0) {
    t = ((px - ax) * abx + (py - ay) * aby) / lenSq;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
  }
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  const dx = px - cx;
  const dy = py - cy;
  return { cx, cy, dx, dy, distSq: dx * dx + dy * dy };
}

/**
 * Squared Euclidean distance from `(px, py)` to segment `A -> B`.
 */
export function distancePointToSegmentSq(px, py, ax, ay, bx, by) {
  return closestPointOnSegment(px, py, ax, ay, bx, by).distSq;
}

/**
 * Even-odd point-in-polygon test at continuous coordinate `(px, py)`.
 */
export function isPointInPolygonEvenOdd(px, py, vertices) {
  if (!Array.isArray(vertices) || vertices.length < 3) {
    return false;
  }
  let inside = false;
  const n = vertices.length;
  for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
    const xi = vertices[i].x;
    const yi = vertices[i].y;
    const xj = vertices[j].x;
    const yj = vertices[j].y;
    if ((yi <= py && yj > py) || (yj <= py && yi > py)) {
      const xCross = xi + ((py - yi) * (xj - xi)) / (yj - yi);
      if (px < xCross) {
        inside = !inside;
      }
    }
  }
  return inside;
}

/**
 * Interactive state machine for drafting rectangles, ellipses, and polygons
 * in exact canvas pixel coordinates.
 *
 * - `rect` / `ellipse`: `pointerDown` starts drag, `pointerMove` updates live
 *   preview geometry, `pointerUp` commits (or rejects degenerate `< 1px` taps).
 * - `polygon`: `pointerDown` (or `addVertex`) places vertices, `pointerMove`
 *   updates hover preview and start-vertex snap state, tapping near vertex 0
 *   with `>= 3` vertices OR calling `close()` commits; `< 3` vertices rejects
 *   cleanly with `{ committed: false }`.
 * - `cancel()` (Esc) discards any in-progress draft with zero mutations.
 */
export class ShapeDraftSession {
  constructor(options = {}) {
    this.shapeType = normalizeShapeType(options.shapeType, DEFAULT_SHAPE_TYPE);
    this.paintMode = normalizeShapePaintMode(options.paintMode, DEFAULT_SHAPE_PAINT_MODE);
    this.fillColor = normalizeShapeColor(
      options.fillColor !== undefined ? options.fillColor : options.color,
      DEFAULT_SHAPE_FILL_COLOR
    );
    this.strokeColor = normalizeShapeColor(options.strokeColor, DEFAULT_SHAPE_STROKE_COLOR);
    this.strokeWidth = clampShapeStrokeWidth(options.strokeWidth, DEFAULT_SHAPE_STROKE_WIDTH);
    this.opacity = normalizeShapeOpacity(options.opacity, 1.0);
    this.maskIndex = Number.isInteger(options.maskIndex) ? options.maskIndex & 0xffff : 0;
    this.closeThresholdPx =
      Number.isFinite(Number(options.closeThresholdPx)) && Number(options.closeThresholdPx) > 0
        ? Number(options.closeThresholdPx)
        : DEFAULT_POLYGON_CLOSE_RADIUS;
    this.minDragPx =
      Number.isFinite(Number(options.minDragPx)) && Number(options.minDragPx) > 0
        ? Number(options.minDragPx)
        : MIN_SHAPE_DRAG_PX;

    this.status = SHAPE_DRAFT_STATES.IDLE;
    this.startPoint = null;
    this.currentPoint = null;
    this.constrainAspect = false;
    this.vertices = [];
    this.hoverPoint = null;
    this.lastCommittedGeometry = null;
  }

  get isActive() {
    return this.status === SHAPE_DRAFT_STATES.DRAWING;
  }

  /**
   * Return the active style snapshot. `strokeColor` and `strokeWidth` are only
   * exposed as active when `paintMode` uses stroke (`fill_stroke` or `stroke`).
   */
  getStyle() {
    const usesStroke = paintModeUsesStroke(this.paintMode);
    const usesFill = paintModeUsesFill(this.paintMode);
    return {
      paintMode: this.paintMode,
      fillColor: usesFill ? this.fillColor : null,
      strokeColor: usesStroke ? this.strokeColor : null,
      strokeWidth: usesStroke ? this.strokeWidth : 0,
      opacity: this.opacity,
      maskIndex: this.maskIndex,
    };
  }

  /**
   * Return the reusable persistent settings slice (shapeType, paintMode, strokeWidth, strokeColor).
   */
  getSettings() {
    return {
      shapeType: this.shapeType,
      paintMode: this.paintMode,
      strokeWidth: this.strokeWidth,
      strokeColor: this.strokeColor,
    };
  }

  /**
   * Update tool configuration while preserving existing values for omitted fields.
   * Resets any active draft if `shapeType` changes.
   */
  configure(updates = {}) {
    if (!updates || typeof updates !== 'object') {
      return this.getSettings();
    }
    const prevType = this.shapeType;
    if (updates.shapeType !== undefined) {
      this.shapeType = normalizeShapeType(updates.shapeType, this.shapeType);
    }
    if (updates.paintMode !== undefined) {
      this.paintMode = normalizeShapePaintMode(updates.paintMode, this.paintMode);
    }
    if (updates.fillColor !== undefined || updates.color !== undefined) {
      const nextFill = updates.fillColor !== undefined ? updates.fillColor : updates.color;
      this.fillColor = normalizeShapeColor(nextFill, this.fillColor);
    }
    if (updates.strokeColor !== undefined) {
      this.strokeColor = normalizeShapeColor(updates.strokeColor, this.strokeColor);
    }
    if (updates.strokeWidth !== undefined) {
      this.strokeWidth = clampShapeStrokeWidth(updates.strokeWidth, this.strokeWidth);
    }
    if (updates.opacity !== undefined) {
      this.opacity = normalizeShapeOpacity(updates.opacity, this.opacity);
    }
    if (updates.maskIndex !== undefined && Number.isFinite(Number(updates.maskIndex))) {
      this.maskIndex = Math.round(Number(updates.maskIndex)) & 0xffff;
    }
    if (updates.closeThresholdPx !== undefined) {
      const val = Number(updates.closeThresholdPx);
      if (Number.isFinite(val) && val > 0) {
        this.closeThresholdPx = val;
      }
    }
    if (this.shapeType !== prevType && this.status === SHAPE_DRAFT_STATES.DRAWING) {
      this.cancel();
    }
    return this.getSettings();
  }

  /**
   * Reset draft geometry back to `idle` while keeping tool settings intact.
   */
  reset(overrides = null) {
    if (overrides) {
      this.configure(overrides);
    }
    this.status = SHAPE_DRAFT_STATES.IDLE;
    this.startPoint = null;
    this.currentPoint = null;
    this.constrainAspect = false;
    this.vertices = [];
    this.hoverPoint = null;
    this.lastCommittedGeometry = null;
    return this;
  }

  /**
   * Compute polygon close threshold in canvas pixels, accounting for viewport zoom
   * when screen-pixel tolerance is desired.
   */
  getPolygonCloseRadiusCanvas({ zoom = 1, closeThresholdPx = null, closeRadiusCanvas = null } = {}) {
    if (Number.isFinite(Number(closeRadiusCanvas)) && Number(closeRadiusCanvas) > 0) {
      return Number(closeRadiusCanvas);
    }
    const basePx =
      Number.isFinite(Number(closeThresholdPx)) && Number(closeThresholdPx) > 0
        ? Number(closeThresholdPx)
        : this.closeThresholdPx;
    const safeZoom = Number.isFinite(Number(zoom)) && Number(zoom) > 0 ? Number(zoom) : 1;
    return basePx / safeZoom;
  }

  /**
   * Check whether `point` is close enough to vertex 0 to close the polygon
   * (requires at least 3 placed vertices).
   */
  isNearFirstVertex(point, options = {}) {
    if (this.shapeType !== SHAPE_TYPES.POLYGON || this.vertices.length < 3 || !isFinitePoint(point)) {
      return false;
    }
    const radius = this.getPolygonCloseRadiusCanvas(options);
    const first = this.vertices[0];
    const dx = Number(point.x) - first.x;
    const dy = Number(point.y) - first.y;
    return dx * dx + dy * dy <= radius * radius;
  }

  /**
   * Handle pointer press at canvas coordinates `point`.
   * - For `rect`/`ellipse`: starts a 2-point drag draft.
   * - For `polygon`: places a vertex, or closes and commits if `>= 3` vertices
   *   already exist and `point` is within the close threshold of vertex 0.
   */
  pointerDown(point, options = {}) {
    if (!isFinitePoint(point)) {
      return {
        status: this.status,
        committed: false,
        reason: 'invalid_point',
        preview: this.getPreviewGeometry(options),
      };
    }

    const pt = toPoint(point);

    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      return this.addVertex(pt, options);
    }

    this.status = SHAPE_DRAFT_STATES.DRAWING;
    this.startPoint = pt;
    this.currentPoint = { ...pt };
    this.constrainAspect = Boolean(options.constrain);
    this.lastCommittedGeometry = null;

    return {
      status: this.status,
      committed: false,
      reason: null,
      preview: this.getPreviewGeometry(options),
    };
  }

  /**
   * Handle pointer movement at canvas coordinates `point` to update live preview geometry.
   */
  pointerMove(point, options = {}) {
    if (this.status !== SHAPE_DRAFT_STATES.DRAWING) {
      return {
        status: this.status,
        committed: false,
        nearFirstVertex: false,
        preview: null,
      };
    }
    if (!isFinitePoint(point)) {
      return {
        status: this.status,
        committed: false,
        nearFirstVertex: false,
        preview: this.getPreviewGeometry(options),
      };
    }

    const pt = toPoint(point);
    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      this.hoverPoint = pt;
      const nearFirstVertex = this.isNearFirstVertex(pt, options);
      return {
        status: this.status,
        committed: false,
        nearFirstVertex,
        preview: this.getPreviewGeometry(options),
      };
    }

    this.currentPoint = pt;
    if (options.constrain !== undefined) {
      this.constrainAspect = Boolean(options.constrain);
    }
    return {
      status: this.status,
      committed: false,
      nearFirstVertex: false,
      preview: this.getPreviewGeometry(options),
    };
  }

  /**
   * Handle pointer release.
   * - For `rect` / `ellipse`: validates drag size and commits (or discards degenerate taps).
   * - For `polygon`: keeps draft active (vertices are placed on tap / closed near vertex 0).
   */
  pointerUp(point = null, options = {}) {
    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      if (this.status === SHAPE_DRAFT_STATES.COMMITTED) {
        return {
          status: this.status,
          committed: false,
          alreadyCommitted: true,
          reason: 'already_committed',
          geometry: null,
        };
      }
      if (this.status === SHAPE_DRAFT_STATES.DRAWING && isFinitePoint(point)) {
        this.hoverPoint = toPoint(point);
      }
      return {
        status: this.status,
        committed: false,
        reason: null,
        geometry: null,
        preview: this.getPreviewGeometry(options),
      };
    }

    if (this.status !== SHAPE_DRAFT_STATES.DRAWING) {
      return {
        status: this.status,
        committed: false,
        reason: 'not_active',
        geometry: null,
      };
    }

    if (isFinitePoint(point)) {
      this.currentPoint = toPoint(point);
    }
    if (options.constrain !== undefined) {
      this.constrainAspect = Boolean(options.constrain);
    }

    return this.commit();
  }

  /**
   * Place a polygon vertex (or close & commit when tapping near vertex 0 with >= 3 vertices).
   */
  addVertex(point, options = {}) {
    if (this.shapeType !== SHAPE_TYPES.POLYGON) {
      return {
        status: this.status,
        committed: false,
        closed: false,
        reason: 'not_polygon',
        geometry: null,
      };
    }
    if (!isFinitePoint(point)) {
      return {
        status: this.status,
        committed: false,
        closed: false,
        reason: 'invalid_point',
        geometry: null,
      };
    }

    const pt = toPoint(point);

    if (this.status !== SHAPE_DRAFT_STATES.DRAWING) {
      this.status = SHAPE_DRAFT_STATES.DRAWING;
      this.vertices = [pt];
      this.hoverPoint = { ...pt };
      this.lastCommittedGeometry = null;
      return {
        status: this.status,
        committed: false,
        closed: false,
        vertexCount: 1,
        reason: null,
        preview: this.getPreviewGeometry(options),
      };
    }

    if (this.vertices.length >= 3 && this.isNearFirstVertex(pt, options)) {
      return this.close();
    }

    const prev = this.vertices[this.vertices.length - 1];
    const dx = pt.x - prev.x;
    const dy = pt.y - prev.y;
    if (dx * dx + dy * dy < DUPLICATE_VERTEX_EPS_SQ) {
      this.hoverPoint = pt;
      return {
        status: this.status,
        committed: false,
        closed: false,
        vertexCount: this.vertices.length,
        reason: 'duplicate_vertex',
        preview: this.getPreviewGeometry(options),
      };
    }

    this.vertices.push(pt);
    this.hoverPoint = { ...pt };
    return {
      status: this.status,
      committed: false,
      closed: false,
      vertexCount: this.vertices.length,
      reason: null,
      preview: this.getPreviewGeometry(options),
    };
  }

  /**
   * Explicitly close and commit an active polygon draft.
   * Rejects cleanly with `{ committed: false }` when fewer than 3 vertices exist.
   */
  close() {
    if (this.shapeType !== SHAPE_TYPES.POLYGON) {
      return this.commit();
    }
    if (this.status !== SHAPE_DRAFT_STATES.DRAWING) {
      return {
        status: this.status,
        committed: false,
        closed: false,
        reason: 'not_active',
        geometry: null,
      };
    }
    if (this.vertices.length < 3) {
      this.status = SHAPE_DRAFT_STATES.CANCELLED;
      this.vertices = [];
      this.hoverPoint = null;
      return {
        status: this.status,
        committed: false,
        closed: false,
        reason: 'insufficient_vertices',
        geometry: null,
      };
    }

    const committedVertices = this.vertices.map((v) => ({ x: v.x, y: v.y }));
    const bounds = computePolygonBounds(committedVertices);
    const geometry = {
      shapeType: SHAPE_TYPES.POLYGON,
      vertices: committedVertices,
      bounds,
    };

    this.status = SHAPE_DRAFT_STATES.COMMITTED;
    this.hoverPoint = null;
    this.lastCommittedGeometry = geometry;

    return {
      status: this.status,
      committed: true,
      closed: true,
      reason: null,
      geometry,
      style: this.getStyle(),
    };
  }

  /**
   * Commit the active shape draft.
   * - For `rect` / `ellipse`: returns `{ committed: false, reason: 'degenerate_shape' }`
   *   if drag distance `< minDragPx` or `width < 1 || height < 1`.
   * - For `polygon`: delegates to `close()`.
   */
  commit() {
    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      return this.close();
    }
    if (this.status !== SHAPE_DRAFT_STATES.DRAWING || !this.startPoint || !this.currentPoint) {
      return {
        status: this.status,
        committed: false,
        reason: 'not_active',
        geometry: null,
      };
    }

    const dx = this.currentPoint.x - this.startPoint.x;
    const dy = this.currentPoint.y - this.startPoint.y;
    const dist = Math.hypot(dx, dy);
    const bounds = computeShapeBoundsFromPoints(this.startPoint, this.currentPoint, {
      constrain: this.constrainAspect,
    });

    if (dist < this.minDragPx || bounds.width < 1 || bounds.height < 1) {
      this.status = SHAPE_DRAFT_STATES.CANCELLED;
      this.startPoint = null;
      this.currentPoint = null;
      this.constrainAspect = false;
      return {
        status: this.status,
        committed: false,
        reason: 'degenerate_shape',
        geometry: null,
      };
    }

    const geometry =
      this.shapeType === SHAPE_TYPES.ELLIPSE
        ? {
            shapeType: SHAPE_TYPES.ELLIPSE,
            bounds,
            cx: bounds.x + bounds.width / 2,
            cy: bounds.y + bounds.height / 2,
            rx: bounds.width / 2,
            ry: bounds.height / 2,
          }
        : {
            shapeType: SHAPE_TYPES.RECT,
            bounds,
          };

    this.status = SHAPE_DRAFT_STATES.COMMITTED;
    this.lastCommittedGeometry = geometry;

    return {
      status: this.status,
      committed: true,
      reason: null,
      geometry,
      style: this.getStyle(),
    };
  }

  /**
   * Cancel any active draft cleanly (e.g. on `Esc` key), producing zero pixel or history mutations.
   */
  cancel() {
    this.status = SHAPE_DRAFT_STATES.CANCELLED;
    this.startPoint = null;
    this.currentPoint = null;
    this.constrainAspect = false;
    this.vertices = [];
    this.hoverPoint = null;
    return {
      status: this.status,
      committed: false,
      cancelled: true,
      reason: 'cancelled',
      geometry: null,
    };
  }

  /**
   * Return an immutable snapshot of live preview geometry while drafting, or `null` when inactive.
   */
  getPreviewGeometry(options = {}) {
    if (this.status !== SHAPE_DRAFT_STATES.DRAWING) {
      return null;
    }

    const style = this.getStyle();

    if (this.shapeType === SHAPE_TYPES.POLYGON) {
      const hoverPoint = this.hoverPoint ? { ...this.hoverPoint } : null;
      const nearFirstVertex = hoverPoint ? this.isNearFirstVertex(hoverPoint, options) : false;
      return {
        shapeType: SHAPE_TYPES.POLYGON,
        vertices: this.vertices.map((v) => ({ x: v.x, y: v.y })),
        hoverPoint,
        canClose: this.vertices.length >= 3,
        nearFirstVertex,
        closeThresholdCanvas: this.getPolygonCloseRadiusCanvas(options),
        ...style,
      };
    }

    if (!this.startPoint || !this.currentPoint) {
      return null;
    }

    const bounds = computeShapeBoundsFromPoints(this.startPoint, this.currentPoint, {
      constrain: this.constrainAspect,
    });
    const dist = Math.hypot(
      this.currentPoint.x - this.startPoint.x,
      this.currentPoint.y - this.startPoint.y
    );
    const isDegenerate = dist < this.minDragPx || bounds.width < 1 || bounds.height < 1;

    if (this.shapeType === SHAPE_TYPES.ELLIPSE) {
      return {
        shapeType: SHAPE_TYPES.ELLIPSE,
        bounds,
        cx: bounds.x + bounds.width / 2,
        cy: bounds.y + bounds.height / 2,
        rx: bounds.width / 2,
        ry: bounds.height / 2,
        startPoint: { ...this.startPoint },
        currentPoint: { ...this.currentPoint },
        isDegenerate,
        ...style,
      };
    }

    return {
      shapeType: SHAPE_TYPES.RECT,
      bounds,
      startPoint: { ...this.startPoint },
      currentPoint: { ...this.currentPoint },
      isDegenerate,
      ...style,
    };
  }
}

function computePolygonBounds(vertices) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < vertices.length; i += 1) {
    const v = vertices[i];
    if (v.x < minX) minX = v.x;
    if (v.x > maxX) maxX = v.x;
    if (v.y < minY) minY = v.y;
    if (v.y > maxY) maxY = v.y;
  }
  return {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

function extractNormalizedBounds(source) {
  if (!source || typeof source !== 'object') {
    return null;
  }
  if (
    Number.isFinite(Number(source.x0)) &&
    Number.isFinite(Number(source.y0)) &&
    Number.isFinite(Number(source.x1)) &&
    Number.isFinite(Number(source.y1))
  ) {
    const x0 = Math.min(Number(source.x0), Number(source.x1));
    const y0 = Math.min(Number(source.y0), Number(source.y1));
    const x1 = Math.max(Number(source.x0), Number(source.x1));
    const y1 = Math.max(Number(source.y0), Number(source.y1));
    return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  }
  if (
    Number.isFinite(Number(source.x)) &&
    Number.isFinite(Number(source.y)) &&
    Number.isFinite(Number(source.width)) &&
    Number.isFinite(Number(source.height))
  ) {
    const rawX = Number(source.x);
    const rawY = Number(source.y);
    const rawW = Number(source.width);
    const rawH = Number(source.height);
    const x0 = Math.min(rawX, rawX + rawW);
    const y0 = Math.min(rawY, rawY + rawH);
    const x1 = Math.max(rawX, rawX + rawW);
    const y1 = Math.max(rawY, rawY + rawH);
    return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  }
  if (
    Number.isFinite(Number(source.cx)) &&
    Number.isFinite(Number(source.cy)) &&
    Number.isFinite(Number(source.rx)) &&
    Number.isFinite(Number(source.ry))
  ) {
    const rx = Math.abs(Number(source.rx));
    const ry = Math.abs(Number(source.ry));
    return {
      x: Number(source.cx) - rx,
      y: Number(source.cy) - ry,
      width: rx * 2,
      height: ry * 2,
    };
  }
  return null;
}

function resolveRasterGeometry(options) {
  const geom = options.geometry && typeof options.geometry === 'object' ? options.geometry : null;
  const shapeType = normalizeShapeType(
    options.shapeType !== undefined ? options.shapeType : geom && geom.shapeType,
    DEFAULT_SHAPE_TYPE
  );

  if (shapeType === SHAPE_TYPES.POLYGON) {
    const rawVerts = Array.isArray(options.vertices)
      ? options.vertices
      : geom && Array.isArray(geom.vertices)
        ? geom.vertices
        : null;
    if (!rawVerts || rawVerts.length < 3) {
      return { shapeType, valid: false, reason: 'insufficient_vertices' };
    }
    const vertices = [];
    for (let i = 0; i < rawVerts.length; i += 1) {
      if (!isFinitePoint(rawVerts[i])) {
        return { shapeType, valid: false, reason: 'invalid_input' };
      }
      vertices.push(toPoint(rawVerts[i]));
    }
    return {
      shapeType,
      valid: true,
      vertices,
      bounds: computePolygonBounds(vertices),
    };
  }

  const bounds =
    extractNormalizedBounds(options.bounds) ||
    extractNormalizedBounds(geom && geom.bounds) ||
    extractNormalizedBounds(geom) ||
    extractNormalizedBounds(options);

  if (!bounds) {
    return { shapeType, valid: false, reason: 'invalid_input' };
  }
  if (bounds.width < 1 || bounds.height < 1) {
    return { shapeType, valid: false, reason: 'degenerate_shape' };
  }

  return { shapeType, valid: true, bounds };
}

function validateRegionMaskData(regionMaskData, width, height) {
  if (!regionMaskData) {
    return null;
  }
  const expectedLength = width * height * 4;
  if (regionMaskData.length !== expectedLength) {
    throw new RangeError(
      `Region mask byte length (${regionMaskData.length}) does not match canvas (${width}x${height}x4 = ${expectedLength}).`
    );
  }
  return regionMaskData;
}

function rasterizeRectMasks({ bounds, width, height, doFill, doStroke, strokeWidth, fillMask, strokeMask }) {
  const minX = bounds.x;
  const minY = bounds.y;
  const maxX = bounds.x + bounds.width;
  const maxY = bounds.y + bounds.height;

  if (doFill) {
    const x0 = Math.max(0, Math.ceil(minX - 0.5));
    const x1 = Math.min(width, Math.ceil(maxX - 0.5));
    const y0 = Math.max(0, Math.ceil(minY - 0.5));
    const y1 = Math.min(height, Math.ceil(maxY - 0.5));
    for (let y = y0; y < y1; y += 1) {
      const rowOff = y * width;
      for (let x = x0; x < x1; x += 1) {
        fillMask[rowOff + x] = 1;
      }
    }
  }

  if (doStroke) {
    const hw = strokeWidth / 2;
    const oMinX = minX - hw;
    const oMaxX = maxX + hw;
    const oMinY = minY - hw;
    const oMaxY = maxY + hw;
    const iMinX = minX + hw;
    const iMaxX = maxX - hw;
    const iMinY = minY + hw;
    const iMaxY = maxY - hw;
    const hasInnerCutout = iMaxX > iMinX && iMaxY > iMinY;

    const x0 = Math.max(0, Math.floor(oMinX));
    const x1 = Math.min(width - 1, Math.ceil(oMaxX));
    const y0 = Math.max(0, Math.floor(oMinY));
    const y1 = Math.min(height - 1, Math.ceil(oMaxY));

    for (let y = y0; y <= y1; y += 1) {
      const py = y + 0.5;
      if (!(py > oMinY && py < oMaxY)) continue;
      const inInnerY = hasInnerCutout && py > iMinY && py < iMaxY;
      const rowOff = y * width;
      for (let x = x0; x <= x1; x += 1) {
        const px = x + 0.5;
        if (!(px > oMinX && px < oMaxX)) continue;
        if (inInnerY && px > iMinX && px < iMaxX) continue;
        strokeMask[rowOff + x] = 1;
      }
    }
  }
}

function rasterizeEllipseMasks({
  bounds,
  width,
  height,
  doFill,
  doStroke,
  strokeWidth,
  fillMask,
  strokeMask,
}) {
  const rx = bounds.width / 2;
  const ry = bounds.height / 2;
  const cx = bounds.x + rx;
  const cy = bounds.y + ry;
  const invRx = 1 / rx;
  const invRy = 1 / ry;

  if (doFill) {
    const x0 = Math.max(0, Math.floor(bounds.x));
    const x1 = Math.min(width - 1, Math.ceil(bounds.x + bounds.width));
    const y0 = Math.max(0, Math.floor(bounds.y));
    const y1 = Math.min(height - 1, Math.ceil(bounds.y + bounds.height));

    for (let y = y0; y <= y1; y += 1) {
      const ny = (y + 0.5 - cy) * invRy;
      const nySq = ny * ny;
      if (nySq > 1) continue;
      const rowOff = y * width;
      for (let x = x0; x <= x1; x += 1) {
        const nx = (x + 0.5 - cx) * invRx;
        if (nx * nx + nySq <= 1) {
          fillMask[rowOff + x] = 1;
        }
      }
    }
  }

  if (doStroke) {
    const hw = strokeWidth / 2;
    const outerRx = rx + hw + 1;
    const outerRy = ry + hw + 1;
    const invOuterRx = 1 / outerRx;
    const invOuterRy = 1 / outerRy;
    const canInnerReject = rx > hw + 1 && ry > hw + 1;
    const invInnerRx = canInnerReject ? 1 / (rx - hw - 1) : 0;
    const invInnerRy = canInnerReject ? 1 / (ry - hw - 1) : 0;

    const x0 = Math.max(0, Math.floor(bounds.x - hw - 1));
    const x1 = Math.min(width - 1, Math.ceil(bounds.x + bounds.width + hw + 1));
    const y0 = Math.max(0, Math.floor(bounds.y - hw - 1));
    const y1 = Math.min(height - 1, Math.ceil(bounds.y + bounds.height + hw + 1));

    for (let y = y0; y <= y1; y += 1) {
      const dy = y + 0.5 - cy;
      const oNy = dy * invOuterRy;
      const oNySq = oNy * oNy;
      if (oNySq > 1) continue;
      const iNySq = canInnerReject ? (dy * invInnerRy) * (dy * invInnerRy) : 2;
      const rowOff = y * width;

      for (let x = x0; x <= x1; x += 1) {
        const dx = x + 0.5 - cx;
        const oNx = dx * invOuterRx;
        if (oNx * oNx + oNySq > 1) continue;
        if (canInnerReject && iNySq < 1) {
          const iNx = dx * invInnerRx;
          if (iNx * iNx + iNySq < 1) continue;
        }
        const dist = distanceToEllipse(dx, dy, rx, ry);
        if (dist <= hw) {
          strokeMask[rowOff + x] = 1;
        }
      }
    }
  }
}

function rasterizePolygonMasks({
  vertices,
  bounds,
  width,
  height,
  doFill,
  doStroke,
  strokeWidth,
  fillMask,
  strokeMask,
}) {
  const n = vertices.length;

  if (doFill) {
    const y0 = Math.max(0, Math.floor(bounds.y));
    const y1 = Math.min(height - 1, Math.ceil(bounds.y + bounds.height));
    const intersections = [];

    // Pre-extract vertex coordinates into flat Float64Arrays for cache-friendly access
    const vx = new Float64Array(n);
    const vy = new Float64Array(n);
    for (let i = 0; i < n; i += 1) {
      vx[i] = vertices[i].x;
      vy[i] = vertices[i].y;
    }

    for (let y = y0; y <= y1; y += 1) {
      const py = y + 0.5;
      intersections.length = 0;

      for (let i = 0, j = n - 1; i < n; j = i, i += 1) {
        const ay = vy[j];
        const by = vy[i];
        if ((ay <= py && by > py) || (by <= py && ay > py)) {
          intersections.push(vx[j] + ((py - ay) * (vx[i] - vx[j])) / (by - ay));
        }
      }

      const numIntersections = intersections.length;
      if (numIntersections < 2) continue;
      intersections.sort((u, v) => u - v);

      const rowOff = y * width;
      for (let k = 0; k + 1 < numIntersections; k += 2) {
        const spanStart = Math.max(0, Math.ceil(intersections[k] - 0.5));
        const spanEnd = Math.min(width, Math.ceil(intersections[k + 1] - 0.5));
        if (spanStart < spanEnd) {
          fillMask.fill(1, rowOff + spanStart, rowOff + spanEnd);
        }
      }
    }
  }

  if (doStroke) {
    const hw = strokeWidth / 2;
    const hwSq = hw * hw;

    for (let i = 0; i < n; i += 1) {
      const a = vertices[i];
      const b = vertices[(i + 1) % n];
      const ax = a.x;
      const ay = a.y;
      const bx = b.x;
      const by = b.y;
      const abx = bx - ax;
      const aby = by - ay;
      const lenSq = abx * abx + aby * aby;
      const invLenSq = lenSq > 0 ? 1 / lenSq : 0;

      const ex0 = Math.max(0, Math.floor(Math.min(ax, bx) - hw - 1));
      const ex1 = Math.min(width - 1, Math.ceil(Math.max(ax, bx) + hw + 1));
      const ey0 = Math.max(0, Math.floor(Math.min(ay, by) - hw - 1));
      const ey1 = Math.min(height - 1, Math.ceil(Math.max(ay, by) + hw + 1));

      for (let y = ey0; y <= ey1; y += 1) {
        const py = y + 0.5;
        const rowOff = y * width;
        const pyMinusAy = py - ay;
        for (let x = ex0; x <= ex1; x += 1) {
          const idx = rowOff + x;
          if (strokeMask[idx]) continue;
          const px = x + 0.5;
          const pxMinusAx = px - ax;

          let t = (pxMinusAx * abx + pyMinusAy * aby) * invLenSq;
          if (t < 0) t = 0;
          else if (t > 1) t = 1;

          const cx = ax + abx * t;
          const cy = ay + aby * t;
          const dx = px - cx;
          const dy = py - cy;
          const distSq = dx * dx + dy * dy;

          if (distSq < hwSq - BOUNDARY_TIE_EPS) {
            strokeMask[idx] = 1;
          } else if (distSq <= hwSq + BOUNDARY_TIE_EPS) {
            if (dx > 0 || (Math.abs(dx) <= BOUNDARY_TIE_EPS && dy >= 0)) {
              strokeMask[idx] = 1;
            }
          }
        }
      }
    }
  }
}

/**
 * Pure-JS typed-array shape rasterizer producing exact `(width, height)` `Uint8Array`
 * `fillMask` and `strokeMask` buffers, optionally intersected with `regionMaskData`.
 */
export function rasterizeShapeMask(options = {}) {
  const width = Number(options.width);
  const height = Number(options.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return {
      fillMask: null,
      strokeMask: null,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      bounds: null,
      reason: 'invalid_input',
    };
  }

  const regionMaskData = validateRegionMaskData(options.regionMaskData || null, width, height);
  const totalPixels = width * height;
  const fillMask = new Uint8Array(totalPixels);
  const strokeMask = new Uint8Array(totalPixels);

  const resolved = resolveRasterGeometry(options);
  if (!resolved.valid) {
    return {
      fillMask,
      strokeMask,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      bounds: null,
      reason: resolved.reason,
    };
  }

  const paintMode = normalizeShapePaintMode(options.paintMode, DEFAULT_SHAPE_PAINT_MODE);
  const doFill = paintModeUsesFill(paintMode);
  const doStroke = paintModeUsesStroke(paintMode);
  const strokeWidth = clampShapeStrokeWidth(options.strokeWidth, DEFAULT_SHAPE_STROKE_WIDTH);

  if (resolved.shapeType === SHAPE_TYPES.RECT) {
    rasterizeRectMasks({
      bounds: resolved.bounds,
      width,
      height,
      doFill,
      doStroke,
      strokeWidth,
      fillMask,
      strokeMask,
    });
  } else if (resolved.shapeType === SHAPE_TYPES.ELLIPSE) {
    rasterizeEllipseMasks({
      bounds: resolved.bounds,
      width,
      height,
      doFill,
      doStroke,
      strokeWidth,
      fillMask,
      strokeMask,
    });
  } else if (resolved.shapeType === SHAPE_TYPES.POLYGON) {
    rasterizePolygonMasks({
      vertices: resolved.vertices,
      bounds: resolved.bounds,
      width,
      height,
      doFill,
      doStroke,
      strokeWidth,
      fillMask,
      strokeMask,
    });
  }

  const scanPad = doStroke ? Math.ceil(strokeWidth / 2) + 2 : 2;
  const scanX0 = Math.max(0, Math.floor(resolved.bounds.x - scanPad));
  const scanX1 = Math.min(width - 1, Math.ceil(resolved.bounds.x + resolved.bounds.width + scanPad));
  const scanY0 = Math.max(0, Math.floor(resolved.bounds.y - scanPad));
  const scanY1 = Math.min(height - 1, Math.ceil(resolved.bounds.y + resolved.bounds.height + scanPad));

  let preClipCount = 0;
  let fillCount = 0;
  let strokeCount = 0;
  let paintedCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = scanY0; y <= scanY1; y += 1) {
    const rowOff = y * width;
    for (let x = scanX0; x <= scanX1; x += 1) {
      const idx = rowOff + x;
      const f = fillMask[idx];
      const s = strokeMask[idx];
      if (!f && !s) continue;

      preClipCount += 1;
      if (regionMaskData && regionMaskData[idx * 4 + 3] < 128) {
        fillMask[idx] = 0;
        strokeMask[idx] = 0;
        continue;
      }

      if (f) fillCount += 1;
      if (s) strokeCount += 1;
      paintedCount += 1;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }

  if (paintedCount === 0) {
    return {
      fillMask,
      strokeMask,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      bounds: null,
      reason: preClipCount > 0 && regionMaskData ? 'outside_selection' : 'empty',
    };
  }

  return {
    fillMask,
    strokeMask,
    fillCount,
    strokeCount,
    paintedCount,
    bounds: { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 },
    reason: null,
  };
}

/**
 * Copy a rectangular RGBA patch from a full-canvas `Uint8ClampedArray` for Undo/Redo.
 */
export function readRgbaRect(rgbaData, width, rect) {
  const patch = new Uint8ClampedArray(rect.width * rect.height * 4);
  for (let row = 0; row < rect.height; row += 1) {
    const srcStart = ((rect.y + row) * width + rect.x) * 4;
    const srcEnd = srcStart + rect.width * 4;
    patch.set(rgbaData.subarray(srcStart, srcEnd), row * rect.width * 4);
  }
  return patch;
}

/**
 * Restore a rectangular RGBA patch into a full-canvas `Uint8ClampedArray`.
 */
export function writeRgbaRect(rgbaData, width, rect, patch) {
  const expected = rect.width * rect.height * 4;
  if (!patch || patch.length !== expected) {
    throw new RangeError(`RGBA patch length mismatch (expected ${expected}, got ${patch ? patch.length : 0}).`);
  }
  for (let row = 0; row < rect.height; row += 1) {
    const dstStart = ((rect.y + row) * width + rect.x) * 4;
    const patchStart = row * rect.width * 4;
    rgbaData.set(patch.subarray(patchStart, patchStart + rect.width * 4), dstStart);
  }
}

function resolveSemanticMaskArray(semanticMask, semanticMaskData, width, height) {
  const arr =
    semanticMaskData instanceof Uint16Array
      ? semanticMaskData
      : semanticMask instanceof Uint16Array
        ? semanticMask
        : semanticMask && semanticMask.data instanceof Uint16Array
          ? semanticMask.data
          : null;
  if (!arr) return null;
  const expected = width * height;
  if (arr.length !== expected) {
    throw new RangeError(
      `Semantic mask length (${arr.length}) does not match canvas (${width}x${height} = ${expected}).`
    );
  }
  return arr;
}

/**
 * Composite a rasterized (or directly specified) shape atomically onto `drawingData`
 * and optional `semanticMask` (`SemanticMaskBuffer` or `Uint16Array`).
 *
 * - Supports both full-canvas `drawingData` (`width * height * 4`) and dirty-rect
 *   `drawingData` (`bounds.width * bounds.height * 4`, matching `fill.js`).
 * - Applies Fill first, then Stroke over Fill in `fill_stroke` mode using
 *   premultiplied Porter-Duff `source-over` blending honoring `opacity`.
 * - Intersects strictly with `regionMaskData` (`alpha >= 128`) before writing any pixel.
 * - Never touches interior pixels or interior material IDs in `stroke`-only mode.
 * - Tags only actually painted pixels with `maskIndex`, even when visible RGB matches
 *   an existing pixel's color.
 */
export function applyShapeToLayerBuffers(options = {}) {
  const width = Number(options.width);
  const height = Number(options.height);
  const drawingData = options.drawingData;

  if (
    !drawingData ||
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    width <= 0 ||
    height <= 0
  ) {
    return {
      changed: false,
      drawingChanged: false,
      maskChanged: false,
      dirtyRect: null,
      bounds: null,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      reason: 'invalid_input',
    };
  }

  const opacity = normalizeShapeOpacity(options.opacity, 1.0);
  if (opacity <= 0) {
    return {
      changed: false,
      drawingChanged: false,
      maskChanged: false,
      dirtyRect: null,
      bounds: null,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      reason: 'zero_opacity',
    };
  }

  const regionMaskData = validateRegionMaskData(options.regionMaskData || null, width, height);
  const maskArr = resolveSemanticMaskArray(
    options.semanticMask,
    options.semanticMaskData,
    width,
    height
  );

  const paintMode = normalizeShapePaintMode(options.paintMode, DEFAULT_SHAPE_PAINT_MODE);
  const usesFill = paintModeUsesFill(paintMode);
  const usesStroke = paintModeUsesStroke(paintMode);

  let raster = options.raster || null;
  if (!raster) {
    if (options.fillMask || options.strokeMask) {
      const bounds = options.bounds || { x: 0, y: 0, width, height };
      raster = {
        fillMask: options.fillMask || null,
        strokeMask: options.strokeMask || null,
        bounds,
        fillCount: options.fillCount || 0,
        strokeCount: options.strokeCount || 0,
        paintedCount: options.paintedCount || 0,
        reason: null,
      };
    } else {
      raster = rasterizeShapeMask({
        ...options,
        width,
        height,
        paintMode,
        regionMaskData,
      });
    }
  }

  if (!raster || !raster.bounds) {
    return {
      changed: false,
      drawingChanged: false,
      maskChanged: false,
      dirtyRect: null,
      bounds: null,
      fillCount: 0,
      strokeCount: 0,
      paintedCount: 0,
      reason: (raster && raster.reason) || 'empty',
    };
  }

  const rect = raster.bounds;
  const bx = rect.x;
  const by = rect.y;
  const bw = rect.width;
  const bh = rect.height;

  const fullByteLength = width * height * 4;
  const rectByteLength = bw * bh * 4;
  let isDirtyRectBuffer = false;
  if (drawingData.length === fullByteLength) {
    isDirtyRectBuffer = false;
  } else if (drawingData.length === rectByteLength) {
    isDirtyRectBuffer = true;
  } else {
    throw new RangeError(
      `drawingData byte length (${drawingData.length}) matches neither full canvas (${fullByteLength}) nor dirty rect (${rectByteLength}).`
    );
  }

  const fillColorRaw = options.fillColor !== undefined ? options.fillColor : options.color;
  const fillRgb = usesFill
    ? parseHexColor(normalizeShapeColor(fillColorRaw, DEFAULT_SHAPE_FILL_COLOR))
    : null;
  const strokeRgb = usesStroke
    ? parseHexColor(normalizeShapeColor(options.strokeColor, DEFAULT_SHAPE_STROKE_COLOR))
    : null;

  const fillMask = usesFill ? raster.fillMask : null;
  const strokeMask = usesStroke ? raster.strokeMask : null;
  const tag = Number.isFinite(Number(options.maskIndex)) ? Math.round(Number(options.maskIndex)) & 0xffff : 0;

  // Pre-hoist color and opacity multipliers
  const invSrcA = 1 - opacity;
  const fillPR = fillRgb ? fillRgb.r * opacity : 0;
  const fillPG = fillRgb ? fillRgb.g * opacity : 0;
  const fillPB = fillRgb ? fillRgb.b * opacity : 0;
  const strokePR = strokeRgb ? strokeRgb.r * opacity : 0;
  const strokePG = strokeRgb ? strokeRgb.g * opacity : 0;
  const strokePB = strokeRgb ? strokeRgb.b * opacity : 0;

  // Fast-path: Opaque stroke-only onto transparent
  const isOpaque = opacity === 1.0;

  let drawingChanged = false;
  let maskChanged = false;
  let fillCount = 0;
  let strokeCount = 0;
  let paintedCount = 0;

  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let row = 0; row < bh; row += 1) {
    const y = by + row;
    if (y < 0 || y >= height) continue;
    const fullRow = y * width;
    const rectRow = row * bw;

    for (let col = 0; col < bw; col += 1) {
      const x = bx + col;
      if (x < 0 || x >= width) continue;
      const fullIdx = fullRow + x;

      const hasFill = Boolean(fillMask && fillMask[fullIdx]);
      const hasStroke = Boolean(strokeMask && strokeMask[fullIdx]);
      if (!hasFill && !hasStroke) continue;

      if (regionMaskData && regionMaskData[fullIdx * 4 + 3] < 128) continue;

      if (hasFill) fillCount += 1;
      if (hasStroke) strokeCount += 1;
      paintedCount += 1;

      const p = isDirtyRectBuffer ? (rectRow + col) * 4 : fullIdx * 4;
      const prevR = drawingData[p];
      const prevG = drawingData[p + 1];
      const prevB = drawingData[p + 2];
      const prevA = drawingData[p + 3];

      let nextR = prevR;
      let nextG = prevG;
      let nextB = prevB;
      let nextA = prevA;

      // Fast-path: Opaque single-source onto transparent destination pixel
      if (isOpaque && prevA === 0) {
        if (hasFill && !hasStroke && fillRgb) {
          nextR = fillRgb.r;
          nextG = fillRgb.g;
          nextB = fillRgb.b;
          nextA = 255;
        } else if (hasStroke && !hasFill && strokeRgb) {
          nextR = strokeRgb.r;
          nextG = strokeRgb.g;
          nextB = strokeRgb.b;
          nextA = 255;
        } else if (hasStroke && strokeRgb) {
          // When both are present and stroke is opaque (opacity=1.0), Stroke sits over Fill completely!
          nextR = strokeRgb.r;
          nextG = strokeRgb.g;
          nextB = strokeRgb.b;
          nextA = 255;
        }
      } else {
        // Premultiplied Porter-Duff source-over: Fill first, then Stroke over Fill.
        let curA = prevA * (1 / 255);
        let curPR = prevR * curA;
        let curPG = prevG * curA;
        let curPB = prevB * curA;

        if (hasFill && fillRgb) {
          curPR = fillPR + curPR * invSrcA;
          curPG = fillPG + curPG * invSrcA;
          curPB = fillPB + curPB * invSrcA;
          curA = opacity + curA * invSrcA;
        }

        if (hasStroke && strokeRgb) {
          curPR = strokePR + curPR * invSrcA;
          curPG = strokePG + curPG * invSrcA;
          curPB = strokePB + curPB * invSrcA;
          curA = opacity + curA * invSrcA;
        }

        nextA = clamp(Math.round(curA * 255), 0, 255);
        if (nextA > 0 && curA > 0) {
          const invOutA = 1 / curA;
          nextR = clamp(Math.round(curPR * invOutA), 0, 255);
          nextG = clamp(Math.round(curPG * invOutA), 0, 255);
          nextB = clamp(Math.round(curPB * invOutA), 0, 255);
        } else {
          nextR = 0;
          nextG = 0;
          nextB = 0;
        }
      }

      let pixelMutated = false;
      if (nextR !== prevR || nextG !== prevG || nextB !== prevB || nextA !== prevA) {
        drawingData[p] = nextR;
        drawingData[p + 1] = nextG;
        drawingData[p + 2] = nextB;
        drawingData[p + 3] = nextA;
        drawingChanged = true;
        pixelMutated = true;
      }

      if (maskArr && tag > 0 && nextA > 0) {
        if (maskArr[fullIdx] !== tag) {
          maskArr[fullIdx] = tag;
          maskChanged = true;
          pixelMutated = true;
        }
      }

      if (pixelMutated) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const changed = drawingChanged || maskChanged;
  const dirtyRect =
    changed && maxX >= minX && maxY >= minY
      ? { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }
      : null;

  return {
    changed,
    drawingChanged,
    maskChanged,
    dirtyRect,
    bounds: dirtyRect ? { ...dirtyRect } : null,
    fillCount,
    strokeCount,
    paintedCount,
    reason: changed ? null : paintedCount === 0 && regionMaskData ? 'outside_selection' : 'no_change',
  };
}
