/**
 * Pure Pixel & Semantic-Mask Move / Aspect-Ratio-Scale Engine for AssetInk (Issue #89).
 *
 * Guarantees:
 * - Selection target rules:
 *     1. No active selection (`regionMaskData === null`): targets all non-transparent pixels
 *        (`drawingA > 0 || committedA > 0`) on the active layer as one group preserving relative
 *        positions across disconnected objects.
 *     2. Active selection (`regionMaskData !== null`): targets ONLY non-transparent pixels inside
 *        the selection mask (`regionMaskData[p + 3] >= 128`).
 *     3. Active selection containing 0 non-transparent pixels: returns `{ empty: true }` and NEVER
 *        falls back to the whole layer.
 * - Cut-and-paste semantics:
 *     - Lifted source pixels are cleared from both RGBA buffers and `semanticMask` (no ghost copy).
 *     - Transparent gaps inside `sourceBounds` NEVER erase underlying destination pixels or
 *       destination `semanticMask` values.
 *     - Alpha-over compositing preserves `drawingCanvas` / `committedCanvas` separation whenever
 *       there is no layer-order conflict, and maintains exact Porter-Duff associativity
 *       (`liftedComposite OVER baseComposite`) when a lifted committed pixel lands over an
 *       untouched hand-drawn pixel.
 * - Resampling:
 *     - Pure integer translation (`dstWidth === srcWidth && dstHeight === srcHeight` at integer
 *       offsets): exact lossless 1-to-1 copy for RGBA and `semanticMask` (0 blur, 0 drift).
 *     - Upscaling: premultiplied-alpha bilinear interpolation (zero dark fringe halos).
 *     - Downscaling: premultiplied-alpha area-box averaging (preserves thin strokes smoothly).
 *     - `semanticMask`: strict nearest-neighbor sampling (with highest-contributing neighbor fallback
 *       on AA fringe pixels) so material IDs are NEVER interpolated into invalid numbers.
 * - Canvas-edge clipping happens strictly in canvas pixel space `[0..width, 0..height)`, completely
 *   independent of viewport zoom, pan, or DPR.
 */

import { clamp } from './coordinates.js';

export const TRANSFORM_HANDLES = Object.freeze({
  NW: 'nw',
  NE: 'ne',
  SE: 'se',
  SW: 'sw',
});

export const MAX_TRANSFORM_SCALE = 32;
export const HANDLE_HIT_RADIUS_CSS_PX = 12;
export const MIN_BOX_HIT_PAD_CSS_PX = 6;
const EPSILON = 1e-4;

/**
 * Compute the tight bounding box of non-transparent pixels (`drawingA > 0 || committedA > 0`)
 * on the target layer, optionally restricted strictly to `regionMaskData`.
 */
export function computeTargetBounds({
  drawingData,
  committedData,
  width,
  height,
  regionMaskData = null,
}) {
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let pixelCount = 0;

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width;
    for (let x = 0; x < width; x += 1) {
      const p = (rowOff + x) * 4;
      if (regionMaskData && regionMaskData[p + 3] < 128) continue;
      if (drawingData[p + 3] > 0 || committedData[p + 3] > 0) {
        pixelCount += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (pixelCount === 0) {
    return { empty: true, pixelCount: 0, bounds: null };
  }

  return {
    empty: false,
    pixelCount,
    bounds: {
      x: minX,
      y: minY,
      width: maxX - minX + 1,
      height: maxY - minY + 1,
    },
  };
}

/**
 * Lift target pixels (both drawing and committed RGBA + semanticMask) into tight-bounds buffers
 * while clearing ONLY the lifted source pixels in the base (remaining) buffers.
 */
export function extractTransformTarget({
  drawingData,
  committedData,
  semanticMaskData,
  width,
  height,
  regionMaskData = null,
}) {
  const { empty, pixelCount, bounds } = computeTargetBounds({
    drawingData,
    committedData,
    width,
    height,
    regionMaskData,
  });

  if (empty || !bounds) {
    return {
      empty: true,
      pixelCount: 0,
      sourceBounds: null,
      baseDrawingData: null,
      baseCommittedData: null,
      baseSemanticData: null,
      liftedDrawingData: null,
      liftedCommittedData: null,
      liftedSemanticData: null,
    };
  }

  const bw = bounds.width;
  const bh = bounds.height;
  const bx = bounds.x;
  const by = bounds.y;

  const baseDrawingData = new Uint8ClampedArray(drawingData);
  const baseCommittedData = new Uint8ClampedArray(committedData);
  const baseSemanticData = new Uint16Array(semanticMaskData);

  const liftedDrawingData = new Uint8ClampedArray(bw * bh * 4);
  const liftedCommittedData = new Uint8ClampedArray(bw * bh * 4);
  const liftedSemanticData = new Uint16Array(bw * bh);

  for (let row = 0; row < bh; row += 1) {
    const sy = by + row;
    const srcRowIdx = sy * width + bx;
    const liftRowIdx = row * bw;
    for (let col = 0; col < bw; col += 1) {
      const idx = srcRowIdx + col;
      const p = idx * 4;
      if (regionMaskData && regionMaskData[p + 3] < 128) continue;

      const da = drawingData[p + 3];
      const ca = committedData[p + 3];
      if (da === 0 && ca === 0) continue;

      const lIdx = liftRowIdx + col;
      const lp = lIdx * 4;

      if (da > 0) {
        liftedDrawingData[lp] = drawingData[p];
        liftedDrawingData[lp + 1] = drawingData[p + 1];
        liftedDrawingData[lp + 2] = drawingData[p + 2];
        liftedDrawingData[lp + 3] = da;
        baseDrawingData[p] = 0;
        baseDrawingData[p + 1] = 0;
        baseDrawingData[p + 2] = 0;
        baseDrawingData[p + 3] = 0;
      }

      if (ca > 0) {
        liftedCommittedData[lp] = committedData[p];
        liftedCommittedData[lp + 1] = committedData[p + 1];
        liftedCommittedData[lp + 2] = committedData[p + 2];
        liftedCommittedData[lp + 3] = ca;
        baseCommittedData[p] = 0;
        baseCommittedData[p + 1] = 0;
        baseCommittedData[p + 2] = 0;
        baseCommittedData[p + 3] = 0;
      }

      liftedSemanticData[lIdx] = semanticMaskData[idx];
      baseSemanticData[idx] = 0;
    }
  }

  return {
    empty: false,
    pixelCount,
    sourceBounds: { ...bounds },
    baseDrawingData,
    baseCommittedData,
    baseSemanticData,
    liftedDrawingData,
    liftedCommittedData,
    liftedSemanticData,
  };
}

/**
 * Compute minimum safe uniform scale factor so neither dimension collapses below 1px
 * (and larger artwork stays at least 2px on its major axis) while preserving exact aspect ratio.
 */
export function computeMinTransformScale(sourceBounds) {
  const sw = Math.max(1, Number(sourceBounds?.width) || 1);
  const sh = Math.max(1, Number(sourceBounds?.height) || 1);
  const minDim = Math.min(sw, sh);
  const maxDim = Math.max(sw, sh);
  return Math.min(1, Math.max(2 / maxDim, 1 / minDim));
}

/**
 * Compute a moved bounding rectangle from drag start/current canvas coordinates.
 * Pure translation snaps offsets to integer canvas pixels for 100% lossless moves.
 */
export function computeMovedRect(startRect, startPointer, currentPointer, { snapToInteger = true } = {}) {
  const rawDx = Number(currentPointer.x) - Number(startPointer.x);
  const rawDy = Number(currentPointer.y) - Number(startPointer.y);
  const dx = Number.isFinite(rawDx) ? rawDx : 0;
  const dy = Number.isFinite(rawDy) ? rawDy : 0;
  const nextX = startRect.x + dx;
  const nextY = startRect.y + dy;
  return {
    x: snapToInteger ? Math.round(nextX) : nextX,
    y: snapToInteger ? Math.round(nextY) : nextY,
    width: startRect.width,
    height: startRect.height,
  };
}

/**
 * Compute an aspect-ratio-preserving scaled bounding rectangle when dragging one of the
 * 4 corner handles (`nw`, `ne`, `se`, `sw`), anchored strictly at the opposite corner.
 * Clamps safely to `[minScale, MAX_TRANSFORM_SCALE]` so dimensions never collapse to 0 or NaN.
 */
export function computeScaledRect(sourceBounds, startRect, handle, pointerPos) {
  const sw = Math.max(1, Number(sourceBounds.width));
  const sh = Math.max(1, Number(sourceBounds.height));
  const rw = Math.max(1e-6, Number(startRect.width));
  const rh = Math.max(1e-6, Number(startRect.height));
  const px = Number(pointerPos.x);
  const py = Number(pointerPos.y);

  if (!Number.isFinite(px) || !Number.isFinite(py)) {
    return {
      x: startRect.x,
      y: startRect.y,
      width: startRect.width,
      height: startRect.height,
      scale: rw / sw,
    };
  }

  let anchorX;
  let anchorY;
  let dx;
  let dy;

  switch (handle) {
    case TRANSFORM_HANDLES.SE:
      anchorX = startRect.x;
      anchorY = startRect.y;
      dx = px - anchorX;
      dy = py - anchorY;
      break;
    case TRANSFORM_HANDLES.NW:
      anchorX = startRect.x + rw;
      anchorY = startRect.y + rh;
      dx = anchorX - px;
      dy = anchorY - py;
      break;
    case TRANSFORM_HANDLES.NE:
      anchorX = startRect.x;
      anchorY = startRect.y + rh;
      dx = px - anchorX;
      dy = anchorY - py;
      break;
    case TRANSFORM_HANDLES.SW:
      anchorX = startRect.x + rw;
      anchorY = startRect.y;
      dx = anchorX - px;
      dy = py - anchorY;
      break;
    default:
      return {
        x: startRect.x,
        y: startRect.y,
        width: startRect.width,
        height: startRect.height,
        scale: rw / sw,
      };
  }

  // Project drag vector onto startRect's diagonal for smooth, monotonic uniform scaling.
  const diagLenSq = rw * rw + rh * rh;
  const relScale = diagLenSq > 0 ? (dx * rw + dy * rh) / diagLenSq : 1;
  const minScale = computeMinTransformScale(sourceBounds);
  const rawTotalScale = (rw * relScale) / sw;
  const totalScale = clamp(rawTotalScale, minScale, MAX_TRANSFORM_SCALE);

  const nextW = sw * totalScale;
  const nextH = sh * totalScale;

  let nextX;
  let nextY;
  switch (handle) {
    case TRANSFORM_HANDLES.SE:
      nextX = anchorX;
      nextY = anchorY;
      break;
    case TRANSFORM_HANDLES.NW:
      nextX = anchorX - nextW;
      nextY = anchorY - nextH;
      break;
    case TRANSFORM_HANDLES.NE:
      nextX = anchorX;
      nextY = anchorY - nextH;
      break;
    case TRANSFORM_HANDLES.SW:
      nextX = anchorX - nextW;
      nextY = anchorY;
      break;
    default:
      nextX = startRect.x;
      nextY = startRect.y;
      break;
  }

  return {
    x: nextX,
    y: nextY,
    width: nextW,
    height: nextH,
    scale: totalScale,
  };
}

/**
 * Return the 4 corner handle positions in canvas pixel coordinates for `boxRect`.
 */
export function getTransformHandlePositions(boxRect) {
  if (!boxRect) return null;
  const x0 = boxRect.x;
  const y0 = boxRect.y;
  const x1 = boxRect.x + boxRect.width;
  const y1 = boxRect.y + boxRect.height;
  return {
    [TRANSFORM_HANDLES.NW]: { x: x0, y: y0 },
    [TRANSFORM_HANDLES.NE]: { x: x1, y: y0 },
    [TRANSFORM_HANDLES.SE]: { x: x1, y: y1 },
    [TRANSFORM_HANDLES.SW]: { x: x0, y: y1 },
  };
}

/**
 * Hit-test a canvas-space pointer position against the 4 corner handles (priority)
 * and the interior of `boxRect`, using zoom-invariant screen-space hit tolerances.
 */
export function hitTestTransformBox(canvasPos, boxRect, zoom = 1) {
  if (!canvasPos || !boxRect) return null;
  const safeZoom = Math.max(0.1, Number(zoom) || 1);
  const handleRadius = HANDLE_HIT_RADIUS_CSS_PX / safeZoom;
  const corners = getTransformHandlePositions(boxRect);

  let bestHandle = null;
  let bestDistSq = handleRadius * handleRadius;

  for (const key of [
    TRANSFORM_HANDLES.NW,
    TRANSFORM_HANDLES.NE,
    TRANSFORM_HANDLES.SE,
    TRANSFORM_HANDLES.SW,
  ]) {
    const pt = corners[key];
    const dx = canvasPos.x - pt.x;
    const dy = canvasPos.y - pt.y;
    const distSq = dx * dx + dy * dy;
    if (distSq <= bestDistSq) {
      bestDistSq = distSq;
      bestHandle = key;
    }
  }

  if (bestHandle) {
    return bestHandle;
  }

  // Provide small minimum hit padding for tiny 1–4px strokes so they remain easy to grab.
  const padX = boxRect.width * safeZoom < 16 ? MIN_BOX_HIT_PAD_CSS_PX / safeZoom : 0;
  const padY = boxRect.height * safeZoom < 16 ? MIN_BOX_HIT_PAD_CSS_PX / safeZoom : 0;

  if (
    canvasPos.x >= boxRect.x - padX &&
    canvasPos.x <= boxRect.x + boxRect.width + padX &&
    canvasPos.y >= boxRect.y - padY &&
    canvasPos.y <= boxRect.y + boxRect.height + padY
  ) {
    return 'move';
  }

  return null;
}

/**
 * Check whether `currentBounds` differs meaningfully from `sourceBounds`.
 */
export function isTransformDirty(sourceBounds, currentBounds) {
  if (!sourceBounds || !currentBounds) return false;
  return (
    Math.abs(currentBounds.x - sourceBounds.x) > EPSILON ||
    Math.abs(currentBounds.y - sourceBounds.y) > EPSILON ||
    Math.abs(currentBounds.width - sourceBounds.width) > EPSILON ||
    Math.abs(currentBounds.height - sourceBounds.height) > EPSILON
  );
}

/**
 * Compute the minimal integer dirty rectangle inside `[0..canvasWidth, 0..canvasHeight)`
 * covering both the cleared `sourceBounds` and the clipped `dstRect`.
 */
export function computeTransformDirtyRect(sourceBounds, dstRect, canvasWidth, canvasHeight) {
  if (!sourceBounds || !dstRect) return null;

  let minX = Math.max(0, Math.floor(sourceBounds.x));
  let minY = Math.max(0, Math.floor(sourceBounds.y));
  let maxX = Math.min(canvasWidth, Math.ceil(sourceBounds.x + sourceBounds.width));
  let maxY = Math.min(canvasHeight, Math.ceil(sourceBounds.y + sourceBounds.height));

  const dstX0 = Math.max(0, Math.floor(dstRect.x));
  const dstY0 = Math.max(0, Math.floor(dstRect.y));
  const dstX1 = Math.min(canvasWidth, Math.ceil(dstRect.x + dstRect.width));
  const dstY1 = Math.min(canvasHeight, Math.ceil(dstRect.y + dstRect.height));

  if (dstX1 > dstX0 && dstY1 > dstY0) {
    if (dstX0 < minX) minX = dstX0;
    if (dstY0 < minY) minY = dstY0;
    if (dstX1 > maxX) maxX = dstX1;
    if (dstY1 > maxY) maxY = dstY1;
  }

  const rw = maxX - minX;
  const rh = maxY - minY;
  if (rw <= 0 || rh <= 0) return null;
  return { x: minX, y: minY, width: rw, height: rh };
}

/**
 * Straight-alpha Porter-Duff `source-over` compositing: `src OVER dst`.
 */
function alphaOverRgba(sr, sg, sb, saByte, dr, dg, db, daByte, out, outOffset) {
  if (saByte <= 0) {
    out[outOffset] = dr;
    out[outOffset + 1] = dg;
    out[outOffset + 2] = db;
    out[outOffset + 3] = daByte;
    return;
  }
  if (saByte >= 255 || daByte <= 0) {
    out[outOffset] = sr;
    out[outOffset + 1] = sg;
    out[outOffset + 2] = sb;
    out[outOffset + 3] = saByte;
    return;
  }
  const sa = saByte / 255;
  const da = daByte / 255;
  const invSa = 1 - sa;
  const outA = sa + da * invSa;
  if (outA <= 0) {
    out[outOffset] = 0;
    out[outOffset + 1] = 0;
    out[outOffset + 2] = 0;
    out[outOffset + 3] = 0;
    return;
  }
  const invOut = 1 / outA;
  const dw = da * invSa;
  out[outOffset] = Math.round((sr * sa + dr * dw) * invOut);
  out[outOffset + 1] = Math.round((sg * sa + dg * dw) * invOut);
  out[outOffset + 2] = Math.round((sb * sa + db * dw) * invOut);
  out[outOffset + 3] = Math.round(outA * 255);
}

/**
 * Premultiplied-alpha bilinear sample of a tight-bounds RGBA buffer at continuous source
 * coordinate `(fx, fy)` where pixel `(ix, iy)` has center `(ix, iy)` (i.e. `fx = u * bw - 0.5`).
 */
function sampleBilinearPremul(data, bw, bh, fx, fy, outRgba) {
  const cfx = clamp(fx, 0, bw - 1);
  const cfy = clamp(fy, 0, bh - 1);
  const ix0 = Math.floor(cfx);
  const iy0 = Math.floor(cfy);
  const ix1 = Math.min(bw - 1, ix0 + 1);
  const iy1 = Math.min(bh - 1, iy0 + 1);
  const tx = cfx - ix0;
  const ty = cfy - iy0;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  const p00 = (iy0 * bw + ix0) * 4;
  const p10 = (iy0 * bw + ix1) * 4;
  const p01 = (iy1 * bw + ix0) * 4;
  const p11 = (iy1 * bw + ix1) * 4;

  const a00 = data[p00 + 3];
  const a10 = data[p10 + 3];
  const a01 = data[p01 + 3];
  const a11 = data[p11 + 3];

  const sumA = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
  const outA = Math.round(sumA);
  if (outA <= 0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return;
  }

  const pR =
    w00 * data[p00] * a00 +
    w10 * data[p10] * a10 +
    w01 * data[p01] * a01 +
    w11 * data[p11] * a11;
  const pG =
    w00 * data[p00 + 1] * a00 +
    w10 * data[p10 + 1] * a10 +
    w01 * data[p01 + 1] * a01 +
    w11 * data[p11 + 1] * a11;
  const pB =
    w00 * data[p00 + 2] * a00 +
    w10 * data[p10 + 2] * a10 +
    w01 * data[p01 + 2] * a01 +
    w11 * data[p11 + 2] * a11;

  outRgba[0] = clamp(Math.round(pR / sumA), 0, 255);
  outRgba[1] = clamp(Math.round(pG / sumA), 0, 255);
  outRgba[2] = clamp(Math.round(pB / sumA), 0, 255);
  outRgba[3] = clamp(outA, 0, 255);
}

/**
 * Premultiplied-alpha area-box average of a tight-bounds RGBA buffer over source footprint
 * `[sx0, sx1] x [sy0, sy1]` (used during downscaling to preserve crisp lines without aliasing).
 */
function sampleAreaBoxPremul(data, bw, bh, sx0, sx1, sy0, sy1, outRgba) {
  const cx0 = clamp(sx0, 0, bw);
  const cx1 = clamp(sx1, 0, bw);
  const cy0 = clamp(sy0, 0, bh);
  const cy1 = clamp(sy1, 0, bh);

  if (cx1 <= cx0 || cy1 <= cy0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return;
  }

  const ixStart = Math.max(0, Math.floor(cx0));
  const ixEnd = Math.min(bw - 1, Math.ceil(cx1) - 1);
  const iyStart = Math.max(0, Math.floor(cy0));
  const iyEnd = Math.min(bh - 1, Math.ceil(cy1) - 1);

  let totalW = 0;
  let sumA = 0;
  let sumPR = 0;
  let sumPG = 0;
  let sumPB = 0;

  for (let iy = iyStart; iy <= iyEnd; iy += 1) {
    const wy = Math.min(iy + 1, cy1) - Math.max(iy, cy0);
    if (wy <= 0) continue;
    const rowOff = iy * bw;
    for (let ix = ixStart; ix <= ixEnd; ix += 1) {
      const wx = Math.min(ix + 1, cx1) - Math.max(ix, cx0);
      if (wx <= 0) continue;
      const w = wx * wy;
      totalW += w;
      const p = (rowOff + ix) * 4;
      const a = data[p + 3];
      if (a > 0) {
        const wa = w * a;
        sumA += wa;
        sumPR += wa * data[p];
        sumPG += wa * data[p + 1];
        sumPB += wa * data[p + 2];
      }
    }
  }

  if (totalW <= 0 || sumA <= 0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return;
  }

  const outA = Math.round(sumA / totalW);
  if (outA <= 0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return;
  }

  outRgba[0] = clamp(Math.round(sumPR / sumA), 0, 255);
  outRgba[1] = clamp(Math.round(sumPG / sumA), 0, 255);
  outRgba[2] = clamp(Math.round(sumPB / sumA), 0, 255);
  outRgba[3] = clamp(outA, 0, 255);
}

/**
 * Nearest-neighbor material ID sampling in lockstep with lifted RGBA.
 * If the exact nearest cell has material 0 on an anti-aliased edge where lifted RGBA has alpha > 0,
 * picks the non-zero material ID from the highest-alpha contributing neighbor cell (never interpolates!).
 */
function sampleSemanticNearest({
  liftedSemanticData,
  liftedDrawingData,
  liftedCommittedData,
  bw,
  bh,
  u,
  v,
  isDownscale,
  sx0,
  sx1,
  sy0,
  sy1,
}) {
  const nx = clamp(Math.floor(u * bw), 0, bw - 1);
  const ny = clamp(Math.floor(v * bh), 0, bh - 1);
  const direct = liftedSemanticData[ny * bw + nx];
  if (direct > 0) return direct;

  // Fallback to strongest contributing neighbor cell (strictly exact existing integer ID).
  let bestMat = 0;
  let bestScore = 0;

  const checkCell = (cx, cy, weight) => {
    const idx = cy * bw + cx;
    const mat = liftedSemanticData[idx];
    if (mat === 0) return;
    const p = idx * 4;
    const a = Math.max(liftedDrawingData[p + 3], liftedCommittedData[p + 3]);
    const score = weight * a;
    if (score > bestScore) {
      bestScore = score;
      bestMat = mat;
    }
  };

  if (isDownscale) {
    const cx0 = clamp(sx0, 0, bw);
    const cx1 = clamp(sx1, 0, bw);
    const cy0 = clamp(sy0, 0, bh);
    const cy1 = clamp(sy1, 0, bh);
    const ixStart = Math.max(0, Math.floor(cx0));
    const ixEnd = Math.min(bw - 1, Math.ceil(cx1) - 1);
    const iyStart = Math.max(0, Math.floor(cy0));
    const iyEnd = Math.min(bh - 1, Math.ceil(cy1) - 1);
    for (let iy = iyStart; iy <= iyEnd; iy += 1) {
      const wy = Math.min(iy + 1, cy1) - Math.max(iy, cy0);
      if (wy <= 0) continue;
      for (let ix = ixStart; ix <= ixEnd; ix += 1) {
        const wx = Math.min(ix + 1, cx1) - Math.max(ix, cx0);
        if (wx > 0) checkCell(ix, iy, wx * wy);
      }
    }
  } else {
    const cfx = clamp(u * bw - 0.5, 0, bw - 1);
    const cfy = clamp(v * bh - 0.5, 0, bh - 1);
    const ix0 = Math.floor(cfx);
    const iy0 = Math.floor(cfy);
    const ix1 = Math.min(bw - 1, ix0 + 1);
    const iy1 = Math.min(bh - 1, iy0 + 1);
    const tx = cfx - ix0;
    const ty = cfy - iy0;
    checkCell(ix0, iy0, (1 - tx) * (1 - ty));
    checkCell(ix1, iy0, tx * (1 - ty));
    checkCell(ix0, iy1, (1 - tx) * ty);
    checkCell(ix1, iy1, tx * ty);
  }

  return bestMat;
}

/**
 * Composite a lifted pixel `(drawRgba, commRgba, matId)` onto `(outDrawing, outCommitted, outSemantic)`
 * at linear index `dstIdx` (byte offset `p = dstIdx * 4`), preserving `drawing`/`committed` separation
 * when unconflicted and exact Porter-Duff associativity (`liftedComposite OVER baseComposite`) when a
 * lifted committed pixel lands over an untouched destination hand-drawn pixel.
 */
function compositeLiftedPixelAt(
  outDrawing,
  outCommitted,
  outSemantic,
  dstIdx,
  drawRgba,
  commRgba,
  matId,
  tmpComp
) {
  const laDraw = drawRgba[3];
  const laComm = commRgba[3];
  if (laDraw === 0 && laComm === 0) {
    // Transparent gap inside bounding box: NEVER erase or alter destination pixels or semanticMask!
    return;
  }

  const p = dstIdx * 4;
  const baseDrawA = outDrawing[p + 3];

  if (baseDrawA > 0 && laComm > 0) {
    // Lifted committed AI pixel lands over an existing destination hand-drawn pixel:
    // composite (liftedDraw OVER liftedComm) OVER baseDraw on drawingCanvas so moved artwork
    // sits properly ON TOP of untouched destination pixels with exact associative alpha-over!
    alphaOverRgba(
      drawRgba[0],
      drawRgba[1],
      drawRgba[2],
      laDraw,
      commRgba[0],
      commRgba[1],
      commRgba[2],
      laComm,
      tmpComp,
      0
    );
    alphaOverRgba(
      tmpComp[0],
      tmpComp[1],
      tmpComp[2],
      tmpComp[3],
      outDrawing[p],
      outDrawing[p + 1],
      outDrawing[p + 2],
      baseDrawA,
      outDrawing,
      p
    );
  } else {
    if (laComm > 0) {
      alphaOverRgba(
        commRgba[0],
        commRgba[1],
        commRgba[2],
        laComm,
        outCommitted[p],
        outCommitted[p + 1],
        outCommitted[p + 2],
        outCommitted[p + 3],
        outCommitted,
        p
      );
    }
    if (laDraw > 0) {
      alphaOverRgba(
        drawRgba[0],
        drawRgba[1],
        drawRgba[2],
        laDraw,
        outDrawing[p],
        outDrawing[p + 1],
        outDrawing[p + 2],
        baseDrawA,
        outDrawing,
        p
      );
    }
  }

  const liftedMaxA = laDraw > laComm ? laDraw : laComm;
  if (matId > 0) {
    outSemantic[dstIdx] = matId;
  } else if (liftedMaxA >= 128) {
    outSemantic[dstIdx] = 0;
  }
}

/**
 * Produce the exact composited full-canvas `drawingData`, `committedData`, and `semanticData`
 * after moving/scaling lifted pixels from `sourceBounds` to `dstRect`.
 */
export function composeTransformedLayer({
  baseDrawingData,
  baseCommittedData,
  baseSemanticData,
  liftedDrawingData,
  liftedCommittedData,
  liftedSemanticData,
  sourceBounds,
  dstRect,
  width,
  height,
}) {
  const outDrawing = new Uint8ClampedArray(baseDrawingData);
  const outCommitted = new Uint8ClampedArray(baseCommittedData);
  const outSemantic = new Uint16Array(baseSemanticData);

  const bw = sourceBounds.width;
  const bh = sourceBounds.height;
  const rw = dstRect.width;
  const rh = dstRect.height;

  if (bw <= 0 || bh <= 0 || rw <= 0 || rh <= 0) {
    return { drawingData: outDrawing, committedData: outCommitted, semanticData: outSemantic };
  }

  const drawRgba = new Uint8ClampedArray(4);
  const commRgba = new Uint8ClampedArray(4);
  const tmpComp = new Uint8ClampedArray(4);

  // Fast, 100% lossless path for pure integer translation (no scaling).
  const isPureIntMove =
    Math.abs(rw - bw) < EPSILON &&
    Math.abs(rh - bh) < EPSILON &&
    Math.abs(dstRect.x - Math.round(dstRect.x)) < EPSILON &&
    Math.abs(dstRect.y - Math.round(dstRect.y)) < EPSILON;

  if (isPureIntMove) {
    const ox = Math.round(dstRect.x);
    const oy = Math.round(dstRect.y);
    const rowStart = Math.max(0, -oy);
    const rowEnd = Math.min(bh, height - oy);
    const colStart = Math.max(0, -ox);
    const colEnd = Math.min(bw, width - ox);

    for (let row = rowStart; row < rowEnd; row += 1) {
      const dy = oy + row;
      const dstRowOff = dy * width;
      const liftRowOff = row * bw;
      for (let col = colStart; col < colEnd; col += 1) {
        const lIdx = liftRowOff + col;
        const lp = lIdx * 4;
        const da = liftedDrawingData[lp + 3];
        const ca = liftedCommittedData[lp + 3];
        if (da === 0 && ca === 0) continue;

        drawRgba[0] = liftedDrawingData[lp];
        drawRgba[1] = liftedDrawingData[lp + 1];
        drawRgba[2] = liftedDrawingData[lp + 2];
        drawRgba[3] = da;

        commRgba[0] = liftedCommittedData[lp];
        commRgba[1] = liftedCommittedData[lp + 1];
        commRgba[2] = liftedCommittedData[lp + 2];
        commRgba[3] = ca;

        compositeLiftedPixelAt(
          outDrawing,
          outCommitted,
          outSemantic,
          dstRowOff + (ox + col),
          drawRgba,
          commRgba,
          liftedSemanticData[lIdx],
          tmpComp
        );
      }
    }

    return { drawingData: outDrawing, committedData: outCommitted, semanticData: outSemantic };
  }

  // Scaled (or sub-pixel) transform path: clipped strictly to canvas pixel bounds [0..w, 0..h).
  const x0 = Math.max(0, Math.floor(dstRect.x));
  const y0 = Math.max(0, Math.floor(dstRect.y));
  const x1 = Math.min(width, Math.ceil(dstRect.x + rw));
  const y1 = Math.min(height, Math.ceil(dstRect.y + rh));

  const isDownscale = rw < bw - EPSILON || rh < bh - EPSILON;
  const invRw = 1 / rw;
  const invRh = 1 / rh;

  for (let dy = y0; dy < y1; dy += 1) {
    const v = (dy + 0.5 - dstRect.y) * invRh;
    if (v < 0 || v >= 1) continue;

    const sy0 = (dy - dstRect.y) * invRh * bh;
    const sy1 = (dy + 1 - dstRect.y) * invRh * bh;
    const fy = v * bh - 0.5;
    const dstRowOff = dy * width;

    for (let dx = x0; dx < x1; dx += 1) {
      const u = (dx + 0.5 - dstRect.x) * invRw;
      if (u < 0 || u >= 1) continue;

      const sx0 = (dx - dstRect.x) * invRw * bw;
      const sx1 = (dx + 1 - dstRect.x) * invRw * bw;
      const fx = u * bw - 0.5;

      if (isDownscale) {
        sampleAreaBoxPremul(liftedDrawingData, bw, bh, sx0, sx1, sy0, sy1, drawRgba);
        sampleAreaBoxPremul(liftedCommittedData, bw, bh, sx0, sx1, sy0, sy1, commRgba);
      } else {
        sampleBilinearPremul(liftedDrawingData, bw, bh, fx, fy, drawRgba);
        sampleBilinearPremul(liftedCommittedData, bw, bh, fx, fy, commRgba);
      }

      if (drawRgba[3] === 0 && commRgba[3] === 0) continue;

      const matId = sampleSemanticNearest({
        liftedSemanticData,
        liftedDrawingData,
        liftedCommittedData,
        bw,
        bh,
        u,
        v,
        isDownscale,
        sx0,
        sx1,
        sy0,
        sy1,
      });

      compositeLiftedPixelAt(
        outDrawing,
        outCommitted,
        outSemantic,
        dstRowOff + dx,
        drawRgba,
        commRgba,
        matId,
        tmpComp
      );
    }
  }

  return { drawingData: outDrawing, committedData: outCommitted, semanticData: outSemantic };
}

/**
 * Transform an array of polygon vertices `{ x, y }` using the affine mapping `sourceBounds -> dstRect`.
 */
export function transformPolygonPoints(points, sourceBounds, dstRect) {
  if (!Array.isArray(points) || points.length === 0 || !sourceBounds || !dstRect) {
    return [];
  }
  const scaleX = dstRect.width / Math.max(1e-6, sourceBounds.width);
  const scaleY = dstRect.height / Math.max(1e-6, sourceBounds.height);
  return points.map((p) => ({
    x: dstRect.x + (p.x - sourceBounds.x) * scaleX,
    y: dstRect.y + (p.y - sourceBounds.y) * scaleY,
  }));
}

/**
 * Transform a canonical binary RGBA selection mask (`(255,255,255,255)` inside, `(0,0,0,0)` outside)
 * using the exact inverse affine mapping `dstRect -> sourceBounds` (nearest-neighbor, clipped to canvas).
 */
export function transformBinaryMaskData({
  origMaskData,
  origBounds = null,
  width,
  height,
  sourceBounds,
  dstRect,
}) {
  const out = new Uint8ClampedArray(width * height * 4);
  if (!origMaskData || !sourceBounds || !dstRect || sourceBounds.width <= 0 || sourceBounds.height <= 0 || dstRect.width <= 0 || dstRect.height <= 0) {
    return { data: out, pixelCount: 0, bounds: null };
  }

  const scaleX = dstRect.width / sourceBounds.width;
  const scaleY = dstRect.height / sourceBounds.height;
  const invScaleX = 1 / scaleX;
  const invScaleY = 1 / scaleY;

  // Narrow destination loop using transformed origBounds when available (exact same result, faster).
  let y0 = 0;
  let y1 = height;
  let x0 = 0;
  let x1 = width;
  if (origBounds) {
    const tx0 = dstRect.x + (origBounds.x - sourceBounds.x) * scaleX;
    const ty0 = dstRect.y + (origBounds.y - sourceBounds.y) * scaleY;
    const tx1 = dstRect.x + (origBounds.x + origBounds.width - sourceBounds.x) * scaleX;
    const ty1 = dstRect.y + (origBounds.y + origBounds.height - sourceBounds.y) * scaleY;
    x0 = Math.max(0, Math.floor(Math.min(tx0, tx1)) - 1);
    y0 = Math.max(0, Math.floor(Math.min(ty0, ty1)) - 1);
    x1 = Math.min(width, Math.ceil(Math.max(tx0, tx1)) + 1);
    y1 = Math.min(height, Math.ceil(Math.max(ty0, ty1)) + 1);
  }

  let pixelCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let py = y0; py < y1; py += 1) {
    const origY = sourceBounds.y + (py + 0.5 - dstRect.y) * invScaleY;
    const oy = Math.floor(origY);
    if (oy < 0 || oy >= height) continue;
    const dstRowOff = py * width;
    const origRowOff = oy * width;

    for (let px = x0; px < x1; px += 1) {
      const origX = sourceBounds.x + (px + 0.5 - dstRect.x) * invScaleX;
      const ox = Math.floor(origX);
      if (ox < 0 || ox >= width) continue;

      if (origMaskData[(origRowOff + ox) * 4 + 3] >= 128) {
        const dp = (dstRowOff + px) * 4;
        out[dp] = 255;
        out[dp + 1] = 255;
        out[dp + 2] = 255;
        out[dp + 3] = 255;
        pixelCount += 1;
        if (px < minX) minX = px;
        if (px > maxX) maxX = px;
        if (py < minY) minY = py;
        if (py > maxY) maxY = py;
      }
    }
  }

  const bounds =
    pixelCount > 0
      ? { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }
      : null;

  return { data: out, pixelCount, bounds };
}
