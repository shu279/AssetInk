/**
 * Pure client-side Blur Brush kernel for AssetInk (Issue #197).
 *
 * Design guarantees:
 * - Zero GPU dependency; works offline and identically in Node.js unit tests and browser Canvas 2D.
 * - Operates on the active layer's unified committed RGBA buffer (`drawingData` composited over
 *   `committedData`), blurring hand-drawn strokes and confirmed AI generation pixels together.
 * - Premultiplied-alpha normalized Gaussian convolution `(G * (M * pRGBA)) / (G * M)` plus
 *   premultiplied falloff blending and exact unpremultiplication (`round(pC / A)` when `A >= 0.5`,
 *   canonical `(0, 0, 0, 0)` when `A < 0.5`) eliminates dark halos over light backgrounds and pale
 *   halos over dark backgrounds on transparent edges.
 * - Strict selection isolation: when `regionMaskData` (RGBA, inside iff `alpha >= 128`) is active,
 *   pixels outside the selection are never modified AND receive strictly zero kernel weight during
 *   convolution (renormalizing over in-selection neighbors) so outside colors never bleed inward.
 * - Zero palette color injection and zero `semanticMask` mutation: only softens existing RGBA
 *   pixels without altering material IDs.
 * - Smooth C1 radial falloff `w(r) = (1 - (r / R)^2)^2`, continuous stroke interpolation, and
 *   exact dirty bounding-box tracking for 1-step Undo/Redo.
 */

import { clamp } from './coordinates.js';

export const MIN_BLUR_BRUSH_SIZE = 4;
export const MAX_BLUR_BRUSH_SIZE = 200;
export const DEFAULT_BLUR_BRUSH_SIZE = 24;

export const MIN_BLUR_STRENGTH = 0.05;
export const MAX_BLUR_STRENGTH = 1.0;
export const DEFAULT_BLUR_STRENGTH = 0.35;

export const DEFAULT_BLUR_SPACING_RATIO = 0.25;
export const SELECTION_ALPHA_THRESHOLD = 128;

const MIN_KERNEL_SIGMA = 0.75;
const MAX_KERNEL_SIGMA = 5.5;
const MAX_KERNEL_RADIUS = 12;

function toFiniteNumber(value) {
  if (value === null || value === undefined || typeof value === 'boolean') {
    return NaN;
  }
  if (typeof value === 'string' && value.trim().length === 0) {
    return NaN;
  }
  const num = Number(value);
  return Number.isFinite(num) ? num : NaN;
}

/**
 * Clamp blur brush diameter in canvas pixels to `[4, 200]`.
 */
export function clampBlurBrushSize(value, fallback = DEFAULT_BLUR_BRUSH_SIZE) {
  const num = toFiniteNumber(value);
  if (!Number.isFinite(num)) {
    return fallback;
  }
  return clamp(num, MIN_BLUR_BRUSH_SIZE, MAX_BLUR_BRUSH_SIZE);
}

/**
 * Normalize blur strength to `[0.05, 1.0]`.
 *
 * Accepts either normalized `[0.05..1.0]` values or percentage values (`> 1` such as `5..100`,
 * strings ending in `'%'`, or `{ isPercent: true }` for `1..100%`).
 */
export function clampBlurStrength(value, fallback = DEFAULT_BLUR_STRENGTH, options = {}) {
  let num;
  let treatAsPercent = Boolean(options && options.isPercent);

  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (trimmed.endsWith('%')) {
      treatAsPercent = true;
      num = toFiniteNumber(trimmed.slice(0, -1).trim());
    } else {
      num = toFiniteNumber(trimmed);
    }
  } else {
    num = toFiniteNumber(value);
  }

  if (!Number.isFinite(num)) {
    return fallback;
  }

  if (treatAsPercent || num > 1) {
    num /= 100;
  }

  return clamp(num, MIN_BLUR_STRENGTH, MAX_BLUR_STRENGTH);
}

/**
 * Smooth C1 radial brush falloff:
 *   `w(r) = (1 - (r / R)^2)^2` for `0 <= r < R`, `0` for `r >= R`.
 *
 * Peaks smoothly at center (`w(0) = 1`, `w'(0) = 0`) and reaches zero with zero slope
 * at the brush perimeter (`w(R) = 0`, `w'(R) = 0`).
 */
export function computeBlurFalloff(distance, radius) {
  if (!Number.isFinite(distance) || !Number.isFinite(radius) || radius <= 0) {
    return 0;
  }
  if (distance <= 0) {
    return 1;
  }
  if (distance >= radius) {
    return 0;
  }
  const u = distance / radius;
  const oneMinusU2 = 1 - u * u;
  return oneMinusU2 * oneMinusU2;
}

/**
 * Derive Gaussian kernel standard deviation (in canvas pixels) from brush diameter and strength.
 */
export function computeBlurKernelSigma(brushSize, strength) {
  const size = clampBlurBrushSize(brushSize, DEFAULT_BLUR_BRUSH_SIZE);
  const s = clampBlurStrength(strength, DEFAULT_BLUR_STRENGTH);
  const radius = size * 0.5;
  return clamp((0.85 + 0.12 * radius) * (0.65 + 0.7 * s), MIN_KERNEL_SIGMA, MAX_KERNEL_SIGMA);
}

/**
 * Build a normalized, symmetric 1D Gaussian kernel (`length = 2 * radius + 1`).
 */
export function buildGaussianKernel1D(sigma) {
  const safeSigma = clamp(Number(sigma) || MIN_KERNEL_SIGMA, MIN_KERNEL_SIGMA, MAX_KERNEL_SIGMA);
  const radius = clamp(Math.ceil(safeSigma * 2.2), 1, MAX_KERNEL_RADIUS);
  const size = radius * 2 + 1;
  const weights = new Float64Array(size);
  const invTwoSigmaSq = 1 / (2 * safeSigma * safeSigma);

  let sum = 0;
  for (let i = -radius; i <= radius; i += 1) {
    const w = Math.exp(-(i * i) * invTwoSigmaSq);
    weights[i + radius] = w;
    sum += w;
  }

  const invSum = 1 / sum;
  for (let i = 0; i < size; i += 1) {
    weights[i] *= invSum;
  }

  return {
    sigma: safeSigma,
    radius,
    weights,
  };
}

/**
 * Create a reusable scratch pool for separable dab convolution.
 */
export function createBlurScratchBuffers() {
  return {
    capacity: 0,
    hPR: null,
    hPG: null,
    hPB: null,
    hPA: null,
    hW: null,
  };
}

function ensureScratchCapacity(scratch, needed) {
  if (scratch.capacity >= needed) {
    return scratch;
  }
  const nextCap = Math.max(needed, scratch.capacity > 0 ? scratch.capacity * 2 : 1024);
  scratch.hPR = new Float64Array(nextCap);
  scratch.hPG = new Float64Array(nextCap);
  scratch.hPB = new Float64Array(nextCap);
  scratch.hPA = new Float64Array(nextCap);
  scratch.hW = new Float64Array(nextCap);
  scratch.capacity = nextCap;
  return scratch;
}

/**
 * Return the minimal integer bounding rectangle covering both `a` and `b`.
 */
export function unionDirtyRects(a, b) {
  if (!a) return b ? { x: b.x, y: b.y, width: b.width, height: b.height } : null;
  if (!b) return { x: a.x, y: a.y, width: a.width, height: a.height };

  const minX = Math.min(a.x, b.x);
  const minY = Math.min(a.y, b.y);
  const maxX = Math.max(a.x + a.width, b.x + b.width);
  const maxY = Math.max(a.y + a.height, b.y + b.height);
  return {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

/**
 * Extract an exact RGBA sub-rectangle (`rect.width * rect.height * 4`) from a full-canvas buffer.
 */
export function extractRgbaRect(rgbaData, width, rect) {
  if (!rgbaData || !rect || rect.width <= 0 || rect.height <= 0) {
    return null;
  }
  const patch = new Uint8ClampedArray(rect.width * rect.height * 4);
  const rowBytes = rect.width * 4;
  for (let row = 0; row < rect.height; row += 1) {
    const srcStart = ((rect.y + row) * width + rect.x) * 4;
    patch.set(rgbaData.subarray(srcStart, srcStart + rowBytes), row * rowBytes);
  }
  return patch;
}

/**
 * Write a rectangular RGBA patch back into a full-canvas buffer in-place (for 1-step Undo/Redo).
 */
export function writeRgbaRect(targetData, width, rect, patchData) {
  if (!targetData || !rect || !patchData || rect.width <= 0 || rect.height <= 0) {
    return false;
  }
  const expectedLength = rect.width * rect.height * 4;
  if (patchData.length !== expectedLength) {
    throw new RangeError(
      `RGBA patch length mismatch: expected ${expectedLength} bytes, received ${patchData.length}.`
    );
  }
  const rowBytes = rect.width * 4;
  for (let row = 0; row < rect.height; row += 1) {
    const dstStart = ((rect.y + row) * width + rect.x) * 4;
    const srcStart = row * rowBytes;
    targetData.set(patchData.subarray(srcStart, srcStart + rowBytes), dstStart);
  }
  return true;
}

/**
 * Composite a layer's `committedData` (AI confirmed pixels) and `drawingData` (hand-drawn strokes)
 * into a unified straight-alpha RGBA buffer using Porter-Duff `source-over` (`drawing OVER committed`).
 *
 * Matches `LayerStore.getLayerCompositeCanvas()` pixel-for-pixel and canonicalizes transparent
 * pixels (`alpha === 0`) to `(0, 0, 0, 0)`.
 */
export function compositeUnifiedLayerRgba(committedData, drawingData, outData = null) {
  if (!committedData && !drawingData) {
    throw new TypeError('At least one of committedData or drawingData must be provided.');
  }

  const ref = committedData || drawingData;
  const len = ref.length;
  if (len % 4 !== 0) {
    throw new RangeError(`RGBA buffer length must be a multiple of 4 (received ${len}).`);
  }
  if (committedData && drawingData && committedData.length !== drawingData.length) {
    throw new RangeError(
      `Layer buffer length mismatch: committedData (${committedData.length}) vs drawingData (${drawingData.length}).`
    );
  }

  let out = outData;
  if (!out) {
    out = new Uint8ClampedArray(len);
  } else if (out.length !== len) {
    throw new RangeError(
      `Output buffer length mismatch: expected ${len} bytes, received ${out.length}.`
    );
  }

  if (!committedData) {
    for (let p = 0; p < len; p += 4) {
      const da = drawingData[p + 3];
      if (da === 0) {
        out[p] = 0;
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 0;
      } else {
        out[p] = drawingData[p];
        out[p + 1] = drawingData[p + 1];
        out[p + 2] = drawingData[p + 2];
        out[p + 3] = da;
      }
    }
    return out;
  }

  if (!drawingData) {
    for (let p = 0; p < len; p += 4) {
      const ca = committedData[p + 3];
      if (ca === 0) {
        out[p] = 0;
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 0;
      } else {
        out[p] = committedData[p];
        out[p + 1] = committedData[p + 1];
        out[p + 2] = committedData[p + 2];
        out[p + 3] = ca;
      }
    }
    return out;
  }

  for (let p = 0; p < len; p += 4) {
    const cr = committedData[p];
    const cg = committedData[p + 1];
    const cb = committedData[p + 2];
    const ca = committedData[p + 3];

    const dr = drawingData[p];
    const dg = drawingData[p + 1];
    const db = drawingData[p + 2];
    const da = drawingData[p + 3];

    if (da === 0) {
      if (ca === 0) {
        out[p] = 0;
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 0;
      } else {
        out[p] = cr;
        out[p + 1] = cg;
        out[p + 2] = cb;
        out[p + 3] = ca;
      }
      continue;
    }

    if (da === 255 || ca === 0) {
      out[p] = dr;
      out[p + 1] = dg;
      out[p + 2] = db;
      out[p + 3] = da;
      continue;
    }

    const sa = da / 255;
    const ba = ca / 255;
    const bw = ba * (1 - sa);
    const outA = sa + bw;
    if (outA <= 0) {
      out[p] = 0;
      out[p + 1] = 0;
      out[p + 2] = 0;
      out[p + 3] = 0;
      continue;
    }

    const invOut = 1 / outA;
    out[p] = Math.round((dr * sa + cr * bw) * invOut);
    out[p + 1] = Math.round((dg * sa + cg * bw) * invOut);
    out[p + 2] = Math.round((db * sa + cb * bw) * invOut);
    out[p + 3] = Math.round(outA * 255);
  }

  return out;
}

function validateCanvasInputs(rgbaData, width, height, regionMaskData) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`Invalid canvas dimensions: ${width} x ${height}.`);
  }
  const expectedLength = width * height * 4;
  if (!rgbaData || rgbaData.length !== expectedLength) {
    throw new RangeError(
      `rgbaData length mismatch: expected ${expectedLength} bytes for ${width}x${height} canvas.`
    );
  }
  if (regionMaskData && regionMaskData.length !== expectedLength) {
    throw new RangeError(
      `regionMaskData length mismatch: expected ${expectedLength} bytes for ${width}x${height} canvas.`
    );
  }
}

/**
 * Apply a single circular Blur Brush dab in-place onto `rgbaData`.
 *
 * Uses exact separable normalized 2D Gaussian convolution in premultiplied RGBA space:
 *   `blur_pRGBA(x, y) = (G * (M * pRGBA))(x, y) / (G * M)(x, y)`
 * where `M(u, v) = 1` iff `(u, v)` is within canvas bounds AND inside `regionMaskData` (when active),
 * otherwise `M(u, v) = 0`. Every sample outside `regionMaskData` therefore carries exact weight `0`,
 * preventing any outside-selection color bleed across rectangular, lasso, or concave boundaries.
 */
export function applyBlurBrushDab({
  rgbaData,
  width,
  height,
  cx,
  cy,
  x,
  y,
  brushSize = DEFAULT_BLUR_BRUSH_SIZE,
  strength = DEFAULT_BLUR_STRENGTH,
  regionMaskData = null,
  scratch = null,
} = {}) {
  validateCanvasInputs(rgbaData, width, height, regionMaskData);

  const centerX = toFiniteNumber(cx !== undefined ? cx : x);
  const centerY = toFiniteNumber(cy !== undefined ? cy : y);
  const size = clampBlurBrushSize(brushSize, DEFAULT_BLUR_BRUSH_SIZE);
  const s = clampBlurStrength(strength, DEFAULT_BLUR_STRENGTH);
  const sigma = computeBlurKernelSigma(size, s);
  const kernel = buildGaussianKernel1D(sigma);

  if (!Number.isFinite(centerX) || !Number.isFinite(centerY)) {
    return {
      changed: false,
      changedPixels: 0,
      dirtyRect: null,
      footprintRect: null,
      sigma,
      kernelRadius: kernel.radius,
    };
  }

  const radius = size * 0.5;
  const radiusSq = radius * radius;
  const invRadiusSq = 1 / radiusSq;

  const minX = Math.max(0, Math.floor(centerX - radius));
  const maxX = Math.min(width - 1, Math.ceil(centerX + radius) - 1);
  const minY = Math.max(0, Math.floor(centerY - radius));
  const maxY = Math.min(height - 1, Math.ceil(centerY + radius) - 1);

  if (maxX < minX || maxY < minY) {
    return {
      changed: false,
      changedPixels: 0,
      dirtyRect: null,
      footprintRect: null,
      sigma,
      kernelRadius: kernel.radius,
    };
  }

  const kR = kernel.radius;
  const weights = kernel.weights;
  const roiW = maxX - minX + 1;
  const hy0 = Math.max(0, minY - kR);
  const hy1 = Math.min(height - 1, maxY + kR);
  const hRows = hy1 - hy0 + 1;
  const needed = roiW * hRows;

  const pool = ensureScratchCapacity(scratch || createBlurScratchBuffers(), needed);
  const hPR = pool.hPR;
  const hPG = pool.hPG;
  const hPB = pool.hPB;
  const hPA = pool.hPA;
  const hW = pool.hW;

  // Pass 1: Horizontal masked premultiplied-alpha Gaussian accumulation.
  // Source samples outside canvas bounds or outside regionMaskData (alpha < 128) get exact weight 0.
  if (!regionMaskData) {
    for (let row = 0; row < hRows; row += 1) {
      const sy = hy0 + row;
      const srcRowBase = sy * width;
      const dstRowBase = row * roiW;

      for (let col = 0; col < roiW; col += 1) {
        const px = minX + col;
        const sxStart = Math.max(0, px - kR);
        const sxEnd = Math.min(width - 1, px + kR);

        let accPR = 0;
        let accPG = 0;
        let accPB = 0;
        let accPA = 0;
        let accW = 0;

        let p = (srcRowBase + sxStart) << 2;
        let wIdx = sxStart - px + kR;
        for (let sx = sxStart; sx <= sxEnd; sx += 1) {
          const w = weights[wIdx++];
          const a = rgbaData[p + 3];
          accW += w;
          if (a > 0) {
            const wa = w * a;
            accPR += rgbaData[p] * wa;
            accPG += rgbaData[p + 1] * wa;
            accPB += rgbaData[p + 2] * wa;
            accPA += wa;
          }
          p += 4;
        }

        const outIdx = dstRowBase + col;
        hPR[outIdx] = accPR;
        hPG[outIdx] = accPG;
        hPB[outIdx] = accPB;
        hPA[outIdx] = accPA;
        hW[outIdx] = accW;
      }
    }
  } else {
    for (let row = 0; row < hRows; row += 1) {
      const sy = hy0 + row;
      const srcRowBase = sy * width;
      const dstRowBase = row * roiW;

      for (let col = 0; col < roiW; col += 1) {
        const px = minX + col;
        const sxStart = Math.max(0, px - kR);
        const sxEnd = Math.min(width - 1, px + kR);

        let accPR = 0;
        let accPG = 0;
        let accPB = 0;
        let accPA = 0;
        let accW = 0;

        let p = (srcRowBase + sxStart) << 2;
        let wIdx = sxStart - px + kR;
        for (let sx = sxStart; sx <= sxEnd; sx += 1) {
          if (regionMaskData[p + 3] >= SELECTION_ALPHA_THRESHOLD) {
            const w = weights[wIdx];
            const a = rgbaData[p + 3];
            accW += w;
            if (a > 0) {
              const wa = w * a;
              accPR += rgbaData[p] * wa;
              accPG += rgbaData[p + 1] * wa;
              accPB += rgbaData[p + 2] * wa;
              accPA += wa;
            }
          }
          wIdx += 1;
          p += 4;
        }

        const outIdx = dstRowBase + col;
        hPR[outIdx] = accPR;
        hPG[outIdx] = accPG;
        hPB[outIdx] = accPB;
        hPA[outIdx] = accPA;
        hW[outIdx] = accW;
      }
    }
  }

  // Pass 2: Vertical normalized accumulation, smooth radial falloff premultiplied blending,
  // exact unpremultiplication, and tight dirty-rect tracking.
  let changedPixels = 0;
  let dirtyMinX = width;
  let dirtyMinY = height;
  let dirtyMaxX = -1;
  let dirtyMaxY = -1;

  let footMinX = width;
  let footMinY = height;
  let footMaxX = -1;
  let footMaxY = -1;

  for (let py = minY; py <= maxY; py += 1) {
    const dy = py + 0.5 - centerY;
    const dySq = dy * dy;
    if (dySq >= radiusSq) continue;

    const dstRowBase = py * width;
    const vyStart = Math.max(hy0, py - kR);
    const vyEnd = Math.min(hy1, py + kR);
    const vyStartMinusHy0 = vyStart - hy0;
    const vyEndMinusHy0 = vyEnd - hy0;

    for (let px = minX; px <= maxX; px += 1) {
      const dx = px + 0.5 - centerX;
      const distSq = dx * dx + dySq;
      if (distSq >= radiusSq) continue;

      const p = (dstRowBase + px) << 2;
      if (regionMaskData && regionMaskData[p + 3] < SELECTION_ALPHA_THRESHOLD) {
        continue;
      }

      if (px < footMinX) footMinX = px;
      if (px > footMaxX) footMaxX = px;
      if (py < footMinY) footMinY = py;
      if (py > footMaxY) footMaxY = py;

      const oneMinusU2 = 1 - distSq * invRadiusSq;
      const blend = s * oneMinusU2 * oneMinusU2;
      if (blend <= 0) continue;

      const col = px - minX;
      let accPR = 0;
      let accPG = 0;
      let accPB = 0;
      let accPA = 0;
      let accW = 0;

      let wIdx = vyStart - py + kR;
      let hIdx = vyStartMinusHy0 * roiW + col;
      for (let r = vyStartMinusHy0; r <= vyEndMinusHy0; r += 1) {
        const hw = hW[hIdx];
        if (hw !== 0) {
          const w = weights[wIdx];
          accPR += w * hPR[hIdx];
          accPG += w * hPG[hIdx];
          accPB += w * hPB[hIdx];
          accPA += w * hPA[hIdx];
          accW += w * hw;
        }
        wIdx += 1;
        hIdx += roiW;
      }

      if (accW <= 0) continue;

      const invAccW = 1 / accW;
      const blurPR = accPR * invAccW;
      const blurPG = accPG * invAccW;
      const blurPB = accPB * invAccW;
      const blurA = accPA * invAccW;

      const origR = rgbaData[p];
      const origG = rgbaData[p + 1];
      const origB = rgbaData[p + 2];
      const origA = rgbaData[p + 3];

      const keep = 1 - blend;
      const finalA = origA * keep + blurA * blend;

      let outR;
      let outG;
      let outB;
      let outA;

      if (finalA < 0.5) {
        if (origA === 0 && origR === 0 && origG === 0 && origB === 0) {
          continue;
        }
        outR = 0;
        outG = 0;
        outB = 0;
        outA = 0;
      } else {
        const finalPR = origR * origA * keep + blurPR * blend;
        const finalPG = origG * origA * keep + blurPG * blend;
        const finalPB = origB * origA * keep + blurPB * blend;
        const invFinalA = 1 / finalA;

        outA = clamp(Math.round(finalA), 1, 255);
        outR = clamp(Math.round(finalPR * invFinalA), 0, 255);
        outG = clamp(Math.round(finalPG * invFinalA), 0, 255);
        outB = clamp(Math.round(finalPB * invFinalA), 0, 255);
      }

      if (outR !== origR || outG !== origG || outB !== origB || outA !== origA) {
        rgbaData[p] = outR;
        rgbaData[p + 1] = outG;
        rgbaData[p + 2] = outB;
        rgbaData[p + 3] = outA;
        changedPixels += 1;

        if (px < dirtyMinX) dirtyMinX = px;
        if (px > dirtyMaxX) dirtyMaxX = px;
        if (py < dirtyMinY) dirtyMinY = py;
        if (py > dirtyMaxY) dirtyMaxY = py;
      }
    }
  }

  const dirtyRect =
    changedPixels > 0
      ? {
          x: dirtyMinX,
          y: dirtyMinY,
          width: dirtyMaxX - dirtyMinX + 1,
          height: dirtyMaxY - dirtyMinY + 1,
        }
      : null;

  const footprintRect =
    footMaxX >= footMinX
      ? {
          x: footMinX,
          y: footMinY,
          width: footMaxX - footMinX + 1,
          height: footMaxY - footMinY + 1,
        }
      : null;

  return {
    changed: changedPixels > 0,
    changedPixels,
    dirtyRect,
    footprintRect,
    sigma,
    kernelRadius: kR,
  };
}

/**
 * Interpolate evenly spaced dab coordinates along segment `(x0, y0) -> (x1, y1)`.
 */
export function interpolateBlurStrokePoints(x0, y0, x1, y1, brushSize, options = {}) {
  const sx0 = toFiniteNumber(x0);
  const sy0 = toFiniteNumber(y0);
  const sx1 = toFiniteNumber(x1);
  const sy1 = toFiniteNumber(y1);
  if (!Number.isFinite(sx0) || !Number.isFinite(sy0) || !Number.isFinite(sx1) || !Number.isFinite(sy1)) {
    return [];
  }

  const size = clampBlurBrushSize(brushSize, DEFAULT_BLUR_BRUSH_SIZE);
  const spacingRatio = Number.isFinite(options.spacingRatio)
    ? clamp(options.spacingRatio, 0.05, 1.0)
    : DEFAULT_BLUR_SPACING_RATIO;
  const includeStart = options.includeStart !== false;

  const dx = sx1 - sx0;
  const dy = sy1 - sy0;
  const dist = Math.hypot(dx, dy);

  const points = [];
  if (includeStart) {
    points.push({ x: sx0, y: sy0 });
  }
  if (dist === 0) {
    if (!includeStart) {
      points.push({ x: sx1, y: sy1 });
    }
    return points;
  }

  const step = Math.max(0.5, size * spacingRatio);
  const steps = Math.max(1, Math.ceil(dist / step));
  for (let i = 1; i <= steps; i += 1) {
    const t = i / steps;
    points.push({
      x: sx0 + dx * t,
      y: sy0 + dy * t,
    });
  }
  return points;
}

/**
 * Apply a continuous Blur Brush stroke segment `(x0, y0) -> (x1, y1)` in-place onto `rgbaData`.
 */
export function applyBlurBrushSegment({
  rgbaData,
  width,
  height,
  x0,
  y0,
  x1,
  y1,
  brushSize = DEFAULT_BLUR_BRUSH_SIZE,
  strength = DEFAULT_BLUR_STRENGTH,
  regionMaskData = null,
  includeStart = true,
  spacingRatio = DEFAULT_BLUR_SPACING_RATIO,
  scratch = null,
} = {}) {
  validateCanvasInputs(rgbaData, width, height, regionMaskData);

  const points = interpolateBlurStrokePoints(x0, y0, x1, y1, brushSize, {
    includeStart,
    spacingRatio,
  });
  if (points.length === 0) {
    return {
      changed: false,
      changedPixels: 0,
      dabCount: 0,
      dirtyRect: null,
      footprintRect: null,
    };
  }

  const pool = scratch || createBlurScratchBuffers();
  let dirtyRect = null;
  let footprintRect = null;
  let changedPixels = 0;

  for (let i = 0; i < points.length; i += 1) {
    const pt = points[i];
    const res = applyBlurBrushDab({
      rgbaData,
      width,
      height,
      cx: pt.x,
      cy: pt.y,
      brushSize,
      strength,
      regionMaskData,
      scratch: pool,
    });
    if (res.changed) {
      changedPixels += res.changedPixels;
      dirtyRect = unionDirtyRects(dirtyRect, res.dirtyRect);
    }
    if (res.footprintRect) {
      footprintRect = unionDirtyRects(footprintRect, res.footprintRect);
    }
  }

  return {
    changed: changedPixels > 0,
    changedPixels,
    dabCount: points.length,
    dirtyRect,
    footprintRect,
  };
}

/**
 * Stateful live Blur Brush stroke session supporting:
 * - Unified `committedData + drawingData` compositing (or direct `rgbaData` mutation).
 * - Arc-length spacing accumulation so slow and fast pointer streams produce uniform blur density.
 * - Live incremental `stepDirtyRect` updates for 60fps partial canvas uploads.
 * - Exact cumulative `dirtyRect` + before/after patch extraction for 1-step Undo/Redo.
 * - Zero mutation of `semanticMask` and zero mutation outside active selection.
 */
export class BlurBrushSession {
  constructor({
    width,
    height,
    rgbaData = null,
    committedData = null,
    drawingData = null,
    regionMaskData = null,
    brushSize = DEFAULT_BLUR_BRUSH_SIZE,
    strength = DEFAULT_BLUR_STRENGTH,
    spacingRatio = DEFAULT_BLUR_SPACING_RATIO,
    captureBeforeSnapshot = true,
  } = {}) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new RangeError(`Invalid BlurBrushSession dimensions: ${width} x ${height}.`);
    }

    const expectedLength = width * height * 4;
    let workingData;
    if (rgbaData) {
      if (rgbaData.length !== expectedLength) {
        throw new RangeError(
          `rgbaData length mismatch: expected ${expectedLength} bytes for ${width}x${height} canvas.`
        );
      }
      workingData = rgbaData;
    } else if (committedData || drawingData) {
      workingData = compositeUnifiedLayerRgba(committedData, drawingData);
      if (workingData.length !== expectedLength) {
        throw new RangeError(
          `Unified layer buffer length mismatch: expected ${expectedLength} bytes for ${width}x${height} canvas.`
        );
      }
    } else {
      throw new TypeError(
        'BlurBrushSession requires either rgbaData or committedData/drawingData.'
      );
    }

    if (regionMaskData && regionMaskData.length !== expectedLength) {
      throw new RangeError(
        `regionMaskData length mismatch: expected ${expectedLength} bytes for ${width}x${height} canvas.`
      );
    }

    this.width = width;
    this.height = height;
    this.workingData = workingData;
    this.beforeData = captureBeforeSnapshot ? new Uint8ClampedArray(workingData) : null;
    this.regionMaskData = regionMaskData || null;
    this.brushSize = clampBlurBrushSize(brushSize, DEFAULT_BLUR_BRUSH_SIZE);
    this.strength = clampBlurStrength(strength, DEFAULT_BLUR_STRENGTH);
    this.spacingRatio = Number.isFinite(spacingRatio)
      ? clamp(spacingRatio, 0.05, 1.0)
      : DEFAULT_BLUR_SPACING_RATIO;

    this._scratch = createBlurScratchBuffers();
    this._lastPoint = null;
    this._carryDistance = 0;
    this._dirtyRect = null;
    this._footprintRect = null;
    this.dabCount = 0;
    this.totalChangedPixels = 0;
    this.changed = false;
    this.finished = false;
  }

  /**
   * Begin a stroke at `(x, y)` with an initial blur dab.
   */
  begin(x, y) {
    if (this.finished) {
      return {
        changed: false,
        changedPixels: 0,
        dabCount: 0,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
      };
    }
    const px = toFiniteNumber(x);
    const py = toFiniteNumber(y);
    if (!Number.isFinite(px) || !Number.isFinite(py)) {
      return {
        changed: false,
        changedPixels: 0,
        dabCount: 0,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
      };
    }

    this._lastPoint = { x: px, y: py };
    this._carryDistance = 0;

    const res = applyBlurBrushDab({
      rgbaData: this.workingData,
      width: this.width,
      height: this.height,
      cx: px,
      cy: py,
      brushSize: this.brushSize,
      strength: this.strength,
      regionMaskData: this.regionMaskData,
      scratch: this._scratch,
    });

    this.dabCount += 1;
    if (res.changed) {
      this.changed = true;
      this.totalChangedPixels += res.changedPixels;
      this._dirtyRect = unionDirtyRects(this._dirtyRect, res.dirtyRect);
    }
    if (res.footprintRect) {
      this._footprintRect = unionDirtyRects(this._footprintRect, res.footprintRect);
    }

    return {
      changed: res.changed,
      changedPixels: res.changedPixels,
      dabCount: 1,
      stepDirtyRect: res.dirtyRect,
      dirtyRect: this.getDirtyRect(),
    };
  }

  /**
   * Advance the live stroke to `(x, y)` using arc-length spacing accumulation.
   */
  moveTo(x, y) {
    if (this.finished) {
      return {
        changed: false,
        changedPixels: 0,
        dabCount: 0,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
      };
    }
    if (!this._lastPoint) {
      return this.begin(x, y);
    }

    const px = toFiniteNumber(x);
    const py = toFiniteNumber(y);
    if (!Number.isFinite(px) || !Number.isFinite(py)) {
      return {
        changed: false,
        changedPixels: 0,
        dabCount: 0,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
      };
    }

    const prevX = this._lastPoint.x;
    const prevY = this._lastPoint.y;
    const dx = px - prevX;
    const dy = py - prevY;
    const segLen = Math.hypot(dx, dy);

    this._lastPoint = { x: px, y: py };

    if (segLen <= 1e-6) {
      return {
        changed: false,
        changedPixels: 0,
        dabCount: 0,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
      };
    }

    const step = Math.max(0.5, this.brushSize * this.spacingRatio);
    let distAlong = step - this._carryDistance;
    let stepDirtyRect = null;
    let stepChangedPixels = 0;
    let stepDabCount = 0;

    while (distAlong <= segLen + 1e-9) {
      const t = clamp(distAlong / segLen, 0, 1);
      const dabX = prevX + dx * t;
      const dabY = prevY + dy * t;

      const res = applyBlurBrushDab({
        rgbaData: this.workingData,
        width: this.width,
        height: this.height,
        cx: dabX,
        cy: dabY,
        brushSize: this.brushSize,
        strength: this.strength,
        regionMaskData: this.regionMaskData,
        scratch: this._scratch,
      });

      stepDabCount += 1;
      this.dabCount += 1;
      if (res.changed) {
        this.changed = true;
        stepChangedPixels += res.changedPixels;
        this.totalChangedPixels += res.changedPixels;
        stepDirtyRect = unionDirtyRects(stepDirtyRect, res.dirtyRect);
        this._dirtyRect = unionDirtyRects(this._dirtyRect, res.dirtyRect);
      }
      if (res.footprintRect) {
        this._footprintRect = unionDirtyRects(this._footprintRect, res.footprintRect);
      }

      distAlong += step;
    }

    const lastDabDist = distAlong - step;
    this._carryDistance = stepDabCount > 0 ? Math.max(0, segLen - lastDabDist) : this._carryDistance + segLen;

    return {
      changed: stepChangedPixels > 0,
      changedPixels: stepChangedPixels,
      dabCount: stepDabCount,
      stepDirtyRect,
      dirtyRect: this.getDirtyRect(),
    };
  }

  /**
   * Unified point ingestion helper (`begin` on first point, `moveTo` on subsequent points).
   */
  addPoint(x, y) {
    return this._lastPoint ? this.moveTo(x, y) : this.begin(x, y);
  }

  getWorkingData() {
    return this.workingData;
  }

  getBeforeData() {
    return this.beforeData;
  }

  getDirtyRect() {
    return this._dirtyRect ? { ...this._dirtyRect } : null;
  }

  getFootprintRect() {
    return this._footprintRect ? { ...this._footprintRect } : null;
  }

  /**
   * Extract exact before/after RGBA patches restricted to the cumulative dirty bounding box
   * for atomic 1-step Undo/Redo commands.
   */
  extractDirtyPatches() {
    const dirtyRect = this.getDirtyRect();
    if (!dirtyRect) {
      return null;
    }
    return {
      dirtyRect,
      beforePatch: this.beforeData ? extractRgbaRect(this.beforeData, this.width, dirtyRect) : null,
      afterPatch: extractRgbaRect(this.workingData, this.width, dirtyRect),
    };
  }

  /**
   * Finalize the stroke session and return summary metrics + exact Undo/Redo patches.
   */
  finish() {
    this.finished = true;
    const patches = this.extractDirtyPatches();
    return {
      changed: this.changed,
      changedPixels: this.totalChangedPixels,
      dabCount: this.dabCount,
      dirtyRect: patches ? patches.dirtyRect : null,
      footprintRect: this.getFootprintRect(),
      workingData: this.workingData,
      beforePatch: patches ? patches.beforePatch : null,
      afterPatch: patches ? patches.afterPatch : null,
    };
  }
}
