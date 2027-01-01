/**
 * Pure-JS client-side Liquify / Warp Brush kernel for AssetInk (Issue #199).
 *
 * Operates uniformly on an active layer's unified committed RGBA buffer
 * (`committedCanvas` + `drawingCanvas` composited together) and its synchronized
 * `semanticMask` (`Uint16Array`) so hand-drawn strokes, confirmed AI results,
 * transparent contours, and material IDs deform together with zero misalignment.
 *
 * Core mathematical invariants:
 * 1. C1-smooth radial push/pull falloff:
 *      f(r) = (1 - (r / R)^2)^2   for 0 <= r < R
 *      f(r) = 0                   for r >= R
 *    Both f(R) = 0 and f'(R) = 0, eliminating circular cutout seams and slope kinks.
 *    Inverse mapping (`src = dst - disp(dst)`) fills every destination pixel smoothly
 *    with zero holes or missing pixels.
 * 2. Continuous floating-point inverse displacement field across subdivided stroke steps:
 *    - Multi-step segments and `LiquifyBrushSession` compose smooth sub-step warps onto
 *      a continuous `Float32Array` inverse displacement field (`offX`, `offY`), then
 *      sample the pre-stroke RGBA and `semanticMask` ONCE per materialized pixel.
 *    - Eliminates cumulative multi-step bilinear blur AND eliminates nearest-neighbor
 *      sub-pixel rounding drift/freezing between RGBA and `semanticMask`!
 * 3. Premultiplied-alpha bilinear RGBA sampling + exact nearest-neighbor `semanticMask`:
 *    - Premultiplied bilinear interpolation prevents dark/white edge halos on
 *      transparent contours and canonicalizes `alpha === 0` pixels to `(0, 0, 0, 0)`.
 *    - `semanticMask` uses exact nearest-neighbor inverse mapping (with majority-alpha
 *      contributing neighbor fallback only on empty-nearest diagonal AA edges) and
 *      clears `maskIndex = 0` wherever resulting alpha becomes `0`, so material IDs
 *      never average or corrupt into bogus intermediate values.
 * 4. Strict active selection boundary protection (`regionMaskData`, inside when `alpha >= 128`):
 *    - Pixels with `regionMaskData[i * 4 + 3] < 128` never change (0 bytes mutated in
 *      both RGBA and `semanticMask`).
 *    - Inverse rays are clamped inside the selection and bilinear/mask weights strictly
 *      zero out unselected corners so outside colors and material IDs never bleed inward
 *      or teleport across concave lasso boundaries.
 * 5. Continuous stroke session (`LiquifyBrushSession`):
 *    - Subdivides pointer drags into steps `<= max(1, radius * 0.25)` so fast strokes
 *      stay diffeomorphic (`det(J) > 0`) and smooth without stepping artifacts.
 *    - Updates working RGBA and working `Uint16Array` live on each pointermove and
 *      tracks the exact dirty bounding box for 1-step Undo/Redo of both buffers.
 */

import { clamp } from './coordinates.js';

export const MIN_LIQUIFY_SIZE = 4;
export const MAX_LIQUIFY_SIZE = 256;
export const DEFAULT_LIQUIFY_SIZE = 48;

export const MIN_LIQUIFY_STRENGTH = 0.05;
export const MAX_LIQUIFY_STRENGTH = 1.0;
export const DEFAULT_LIQUIFY_STRENGTH = 0.6;

export const MIN_LIQUIFY_STEP_RATIO = 0.05;
export const MAX_LIQUIFY_STEP_RATIO = 0.25;
export const DEFAULT_LIQUIFY_STEP_RATIO = 0.25;

export const SELECTION_ALPHA_THRESHOLD = 128;

const MIN_DISPLACEMENT_EPS = 1e-7;

/**
 * Clamp a Liquify brush diameter in canvas pixels to `[MIN_LIQUIFY_SIZE, MAX_LIQUIFY_SIZE]`.
 */
export function clampLiquifySize(value, fallback = DEFAULT_LIQUIFY_SIZE) {
  const num = Number(value);
  if (!Number.isFinite(num)) return clamp(fallback, MIN_LIQUIFY_SIZE, MAX_LIQUIFY_SIZE);
  return clamp(num, MIN_LIQUIFY_SIZE, MAX_LIQUIFY_SIZE);
}

/**
 * Clamp a normalized Liquify brush strength to `[MIN_LIQUIFY_STRENGTH, MAX_LIQUIFY_STRENGTH]`.
 */
export function clampLiquifyStrength(value, fallback = DEFAULT_LIQUIFY_STRENGTH) {
  const num = Number(value);
  if (!Number.isFinite(num)) return clamp(fallback, MIN_LIQUIFY_STRENGTH, MAX_LIQUIFY_STRENGTH);
  return clamp(num, MIN_LIQUIFY_STRENGTH, MAX_LIQUIFY_STRENGTH);
}

/**
 * Resolve effective brush radius from either explicit `radius` or `brushSize` (diameter).
 */
function resolveRadius(brushSize, radius) {
  const minR = MIN_LIQUIFY_SIZE / 2;
  const maxR = MAX_LIQUIFY_SIZE / 2;
  if (radius !== null && radius !== undefined) {
    const r = Number(radius);
    if (Number.isFinite(r) && r > 0) {
      return clamp(r, minR, maxR);
    }
  }
  return clampLiquifySize(brushSize, DEFAULT_LIQUIFY_SIZE) / 2;
}

/**
 * Resolve raw Uint16Array from either `semanticMaskData` or a `SemanticMaskBuffer`-like object.
 */
function resolveSemanticMaskArray(semanticMaskData, semanticMask) {
  if (semanticMaskData instanceof Uint16Array) return semanticMaskData;
  if (semanticMask && semanticMask.data instanceof Uint16Array) return semanticMask.data;
  if (semanticMaskData !== null && semanticMaskData !== undefined) {
    throw new RangeError('semanticMaskData must be a Uint16Array or null.');
  }
  return null;
}

/**
 * Validate canvas dimensions and pixel/mask buffer lengths.
 */
function validateBuffers(width, height, rgbaData, maskArr, regionMaskData) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`Invalid canvas dimensions for Liquify brush: ${width} x ${height}.`);
  }
  const pixelCount = width * height;
  const rgbaLen = pixelCount * 4;
  if (
    !(rgbaData instanceof Uint8ClampedArray || rgbaData instanceof Uint8Array) ||
    rgbaData.length !== rgbaLen
  ) {
    throw new RangeError(
      `Invalid rgbaData buffer length (expected ${rgbaLen}, got ${rgbaData ? rgbaData.length : 'null'}).`
    );
  }
  if (maskArr && maskArr.length !== pixelCount) {
    throw new RangeError(
      `Invalid semanticMaskData length (expected ${pixelCount}, got ${maskArr.length}).`
    );
  }
  if (regionMaskData !== null && regionMaskData !== undefined) {
    if (
      !(regionMaskData instanceof Uint8ClampedArray || regionMaskData instanceof Uint8Array) ||
      regionMaskData.length !== rgbaLen
    ) {
      throw new RangeError(
        `Invalid regionMaskData length (expected ${rgbaLen}, got ${regionMaskData ? regionMaskData.length : 'null'}).`
      );
    }
  }
}

/**
 * Smooth C1 radial push/pull displacement falloff:
 *   f(r) = (1 - (r / R)^2)^2  for 0 <= r < R
 *   f(r) = 0                  for r >= R
 *
 * Satisfies f(0) = 1, f'(0) = 0, f(R) = 0, and f'(R) = 0.
 */
export function computeLiquifyFalloff(distance, radius) {
  if (!Number.isFinite(distance) || !Number.isFinite(radius) || radius <= 0) {
    return 0;
  }
  const r = Math.abs(distance);
  if (r >= radius) return 0;
  const u = r / radius;
  const t = 1 - u * u;
  return t * t;
}

/**
 * Compute the minimal enclosing union of two dirty rectangles `{ x, y, width, height }`.
 */
export function unionDirtyRects(a, b) {
  if (!a || a.width <= 0 || a.height <= 0) {
    return b && b.width > 0 && b.height > 0 ? { x: b.x, y: b.y, width: b.width, height: b.height } : null;
  }
  if (!b || b.width <= 0 || b.height <= 0) {
    return { x: a.x, y: a.y, width: a.width, height: a.height };
  }
  const x0 = Math.min(a.x, b.x);
  const y0 = Math.min(a.y, b.y);
  const x1 = Math.max(a.x + a.width, b.x + b.width);
  const y1 = Math.max(a.y + a.height, b.y + b.height);
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/**
 * Composite `committedData` and `drawingData` (`drawing OVER committed`) into a single
 * unified straight-alpha RGBA buffer matching `LayerStore.getLayerCompositeCanvas()`.
 * Produces canonical `(0, 0, 0, 0)` wherever resulting alpha is `0`.
 */
export function compositeUnifiedLayerRgba(committedData, drawingData, outData = null) {
  if (!committedData && !drawingData) {
    throw new RangeError('compositeUnifiedLayerRgba requires at least one of committedData or drawingData.');
  }
  const len = committedData ? committedData.length : drawingData.length;
  if (len % 4 !== 0) {
    throw new RangeError(`RGBA buffer length must be a multiple of 4 (got ${len}).`);
  }
  if (committedData && drawingData && committedData.length !== drawingData.length) {
    throw new RangeError(
      `committedData (${committedData.length}) and drawingData (${drawingData.length}) length mismatch.`
    );
  }
  const out = outData || new Uint8ClampedArray(len);
  if (out.length !== len) {
    throw new RangeError(`outData length (${out.length}) does not match expected length (${len}).`);
  }

  for (let p = 0; p < len; p += 4) {
    const da = drawingData ? drawingData[p + 3] : 0;
    const ca = committedData ? committedData[p + 3] : 0;

    if (da === 0 && ca === 0) {
      out[p] = 0;
      out[p + 1] = 0;
      out[p + 2] = 0;
      out[p + 3] = 0;
      continue;
    }

    if (da === 0) {
      out[p] = committedData[p];
      out[p + 1] = committedData[p + 1];
      out[p + 2] = committedData[p + 2];
      out[p + 3] = ca;
      continue;
    }

    if (da === 255 || ca === 0) {
      out[p] = drawingData[p];
      out[p + 1] = drawingData[p + 1];
      out[p + 2] = drawingData[p + 2];
      out[p + 3] = da;
      continue;
    }

    const sa = da / 255;
    const ba = ca / 255;
    const bw = ba * (1 - sa);
    const outA = sa + bw;
    const outAByte = Math.round(outA * 255);
    if (outAByte <= 0) {
      out[p] = 0;
      out[p + 1] = 0;
      out[p + 2] = 0;
      out[p + 3] = 0;
      continue;
    }
    const invOut = 1 / outA;
    out[p] = clamp(Math.round((drawingData[p] * sa + committedData[p] * bw) * invOut), 0, 255);
    out[p + 1] = clamp(Math.round((drawingData[p + 1] * sa + committedData[p + 1] * bw) * invOut), 0, 255);
    out[p + 2] = clamp(Math.round((drawingData[p + 2] * sa + committedData[p + 2] * bw) * invOut), 0, 255);
    out[p + 3] = clamp(outAByte, 0, 255);
  }

  return out;
}

/**
 * Copy a rectangular RGBA patch from a full-canvas buffer for dirty-rect Undo/Redo.
 */
export function extractRgbaRect(rgbaData, width, rect) {
  const rowBytes = rect.width * 4;
  const patch = new Uint8ClampedArray(rowBytes * rect.height);
  for (let row = 0; row < rect.height; row += 1) {
    const srcOff = ((rect.y + row) * width + rect.x) * 4;
    patch.set(rgbaData.subarray(srcOff, srcOff + rowBytes), row * rowBytes);
  }
  return patch;
}

/**
 * Write a rectangular RGBA patch back into a full-canvas buffer.
 */
export function writeRgbaRect(rgbaData, width, rect, patch) {
  const rowBytes = rect.width * 4;
  if (patch.length !== rowBytes * rect.height) {
    throw new RangeError('RGBA patch size mismatch.');
  }
  for (let row = 0; row < rect.height; row += 1) {
    const dstOff = ((rect.y + row) * width + rect.x) * 4;
    rgbaData.set(patch.subarray(row * rowBytes, (row + 1) * rowBytes), dstOff);
  }
}

/**
 * Copy a rectangular `Uint16Array` semantic mask patch for dirty-rect Undo/Redo.
 */
export function extractSemanticRect(semanticMaskData, width, rect) {
  const patch = new Uint16Array(rect.width * rect.height);
  for (let row = 0; row < rect.height; row += 1) {
    const srcOff = (rect.y + row) * width + rect.x;
    patch.set(semanticMaskData.subarray(srcOff, srcOff + rect.width), row * rect.width);
  }
  return patch;
}

/**
 * Write a rectangular `Uint16Array` semantic mask patch back into a full-canvas mask buffer.
 */
export function writeSemanticRect(semanticMaskData, width, rect, patch) {
  if (!(patch instanceof Uint16Array) || patch.length !== rect.width * rect.height) {
    throw new RangeError('Semantic mask patch size mismatch.');
  }
  for (let row = 0; row < rect.height; row += 1) {
    const dstOff = (rect.y + row) * width + rect.x;
    semanticMaskData.set(patch.subarray(row * rect.width, (row + 1) * rect.width), dstOff);
  }
}

/**
 * Allocate a reusable local-ROI scratch object for zero-GC repeated dabs.
 */
export function createLiquifyScratch() {
  return {
    rgba: new Uint8ClampedArray(0),
    mask: new Uint16Array(0),
    offX: new Float32Array(0),
    offY: new Float32Array(0),
    fieldOffX: new Float32Array(0),
    fieldOffY: new Float32Array(0),
    sampleRgba: new Uint8ClampedArray(4),
  };
}

function ensureRgbaMaskScratch(scratch, pixelCount, needMask) {
  const neededRgba = pixelCount * 4;
  if (scratch.rgba.length < neededRgba) {
    scratch.rgba = new Uint8ClampedArray(neededRgba);
  }
  if (needMask && scratch.mask.length < pixelCount) {
    scratch.mask = new Uint16Array(pixelCount);
  }
}

function ensureOffsetScratch(scratch, pixelCount) {
  if (scratch.offX.length < pixelCount) {
    scratch.offX = new Float32Array(pixelCount);
    scratch.offY = new Float32Array(pixelCount);
  }
}

function ensureFieldScratch(scratch, pixelCount) {
  if (scratch.fieldOffX.length < pixelCount) {
    scratch.fieldOffX = new Float32Array(pixelCount);
    scratch.fieldOffY = new Float32Array(pixelCount);
  }
}

/**
 * Premultiplied-alpha bilinear RGBA sampling at continuous pixel-center coordinates `(fx, fy)`
 * where integer pixel `(ix, iy)` sits at `(ix, iy)`.
 *
 * When `regionMaskData` is provided, unselected corners (`alpha < 128`) strictly receive
 * weight `0` and weights renormalize across selected corners so unselected colors never
 * bleed across selection boundaries.
 *
 * Canonicalizes `outA === 0` to `(0, 0, 0, 0)`.
 */
export function samplePremulBilinearRgba(
  rgbaData,
  width,
  height,
  fx,
  fy,
  outRgba = new Uint8ClampedArray(4),
  regionMaskData = null
) {
  const cfx = clamp(fx, 0, width - 1);
  const cfy = clamp(fy, 0, height - 1);
  const ix0 = Math.floor(cfx);
  const iy0 = Math.floor(cfy);
  const ix1 = Math.min(width - 1, ix0 + 1);
  const iy1 = Math.min(height - 1, iy0 + 1);
  const tx = cfx - ix0;
  const ty = cfy - iy0;

  let w00 = (1 - tx) * (1 - ty);
  let w10 = tx * (1 - ty);
  let w01 = (1 - tx) * ty;
  let w11 = tx * ty;

  const idx00 = iy0 * width + ix0;
  const idx10 = iy0 * width + ix1;
  const idx01 = iy1 * width + ix0;
  const idx11 = iy1 * width + ix1;

  if (regionMaskData) {
    if (regionMaskData[idx00 * 4 + 3] < SELECTION_ALPHA_THRESHOLD) w00 = 0;
    if (regionMaskData[idx10 * 4 + 3] < SELECTION_ALPHA_THRESHOLD) w10 = 0;
    if (regionMaskData[idx01 * 4 + 3] < SELECTION_ALPHA_THRESHOLD) w01 = 0;
    if (regionMaskData[idx11 * 4 + 3] < SELECTION_ALPHA_THRESHOLD) w11 = 0;
    const sumW = w00 + w10 + w01 + w11;
    if (sumW <= 0) {
      outRgba[0] = 0;
      outRgba[1] = 0;
      outRgba[2] = 0;
      outRgba[3] = 0;
      return outRgba;
    }
    const invW = 1 / sumW;
    w00 *= invW;
    w10 *= invW;
    w01 *= invW;
    w11 *= invW;
  }

  const p00 = idx00 * 4;
  const p10 = idx10 * 4;
  const p01 = idx01 * 4;
  const p11 = idx11 * 4;

  const a00 = rgbaData[p00 + 3];
  const a10 = rgbaData[p10 + 3];
  const a01 = rgbaData[p01 + 3];
  const a11 = rgbaData[p11 + 3];

  const sumA = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
  const outA = Math.round(sumA);
  if (outA <= 0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return outRgba;
  }

  const wa00 = w00 * a00;
  const wa10 = w10 * a10;
  const wa01 = w01 * a01;
  const wa11 = w11 * a11;

  const invSumA = 1 / sumA;
  outRgba[0] = clamp(
    Math.round(
      (wa00 * rgbaData[p00] + wa10 * rgbaData[p10] + wa01 * rgbaData[p01] + wa11 * rgbaData[p11]) *
        invSumA
    ),
    0,
    255
  );
  outRgba[1] = clamp(
    Math.round(
      (wa00 * rgbaData[p00 + 1] +
        wa10 * rgbaData[p10 + 1] +
        wa01 * rgbaData[p01 + 1] +
        wa11 * rgbaData[p11 + 1]) *
        invSumA
    ),
    0,
    255
  );
  outRgba[2] = clamp(
    Math.round(
      (wa00 * rgbaData[p00 + 2] +
        wa10 * rgbaData[p10 + 2] +
        wa01 * rgbaData[p01 + 2] +
        wa11 * rgbaData[p11 + 2]) *
        invSumA
    ),
    0,
    255
  );
  outRgba[3] = clamp(outA, 0, 255);
  return outRgba;
}

/**
 * Sample ROI-local RGBA (premultiplied bilinear) and optional `semanticMask` (nearest-neighbor)
 * without selection masking (fast path).
 */
function sampleRoiUnmasked(
  roiRgba,
  roiMask,
  roiW,
  roiH,
  srcX0,
  srcY0,
  fx,
  fy,
  outRgba
) {
  const lfx = clamp(fx - srcX0, 0, roiW - 1);
  const lfy = clamp(fy - srcY0, 0, roiH - 1);
  const ix0 = Math.floor(lfx);
  const iy0 = Math.floor(lfy);
  const tx = lfx - ix0;
  const ty = lfy - iy0;
  const ix1 = Math.min(roiW - 1, ix0 + 1);
  const iy1 = Math.min(roiH - 1, iy0 + 1);

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  const row0 = iy0 * roiW;
  const row1 = iy1 * roiW;
  const idx00 = row0 + ix0;
  const idx10 = row0 + ix1;
  const idx01 = row1 + ix0;
  const idx11 = row1 + ix1;

  const p00 = idx00 * 4;
  const p10 = idx10 * 4;
  const p01 = idx01 * 4;
  const p11 = idx11 * 4;

  const a00 = roiRgba[p00 + 3];
  const a10 = roiRgba[p10 + 3];
  const a01 = roiRgba[p01 + 3];
  const a11 = roiRgba[p11 + 3];

  let outA;
  let wa00, wa10, wa01, wa11;

  if (a00 === 255 && a10 === 255 && a01 === 255 && a11 === 255) {
    outRgba[0] = clamp(Math.round(w00 * roiRgba[p00] + w10 * roiRgba[p10] + w01 * roiRgba[p01] + w11 * roiRgba[p11]), 0, 255);
    outRgba[1] = clamp(Math.round(w00 * roiRgba[p00 + 1] + w10 * roiRgba[p10 + 1] + w01 * roiRgba[p01 + 1] + w11 * roiRgba[p11 + 1]), 0, 255);
    outRgba[2] = clamp(Math.round(w00 * roiRgba[p00 + 2] + w10 * roiRgba[p10 + 2] + w01 * roiRgba[p01 + 2] + w11 * roiRgba[p11 + 2]), 0, 255);
    outRgba[3] = 255;
    outA = 255;
    wa00 = w00 * 255;
    wa10 = w10 * 255;
    wa01 = w01 * 255;
    wa11 = w11 * 255;
  } else {
    const sumA = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
    outA = Math.round(sumA);
    if (outA <= 0) {
      outRgba[0] = 0;
      outRgba[1] = 0;
      outRgba[2] = 0;
      outRgba[3] = 0;
      return 0;
    }

    wa00 = w00 * a00;
    wa10 = w10 * a10;
    wa01 = w01 * a01;
    wa11 = w11 * a11;

    const invSumA = 1 / sumA;
    outRgba[0] = clamp(
      Math.round(
        (wa00 * roiRgba[p00] + wa10 * roiRgba[p10] + wa01 * roiRgba[p01] + wa11 * roiRgba[p11]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[1] = clamp(
      Math.round(
        (wa00 * roiRgba[p00 + 1] +
          wa10 * roiRgba[p10 + 1] +
          wa01 * roiRgba[p01 + 1] +
          wa11 * roiRgba[p11 + 1]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[2] = clamp(
      Math.round(
        (wa00 * roiRgba[p00 + 2] +
          wa10 * roiRgba[p10 + 2] +
          wa01 * roiRgba[p01 + 2] +
          wa11 * roiRgba[p11 + 2]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[3] = clamp(outA, 0, 255);
  }

  if (!roiMask) return 0;

  // Strict nearest-neighbor material ID lookup.
  const nx = tx >= 0.5 ? ix1 : ix0;
  const ny = ty >= 0.5 ? iy1 : iy0;
  const nIdx = ny * roiW + nx;
  const direct = roiMask[nIdx];
  if (direct > 0) return direct;

  // On majority-opaque diagonal/contour AA edges where the nearest texel is empty/faint
  // (alpha < 128), inherit the exact integer ID of the highest-contributing visible neighbor.
  if (outA >= 128 && roiRgba[nIdx * 4 + 3] < 128) {
    let bestMat = 0;
    let bestScore = 0;
    const m00 = roiMask[idx00];
    if (m00 > 0 && wa00 > bestScore) {
      bestScore = wa00;
      bestMat = m00;
    }
    const m10 = roiMask[idx10];
    if (m10 > 0 && wa10 > bestScore) {
      bestScore = wa10;
      bestMat = m10;
    }
    const m01 = roiMask[idx01];
    if (m01 > 0 && wa01 > bestScore) {
      bestScore = wa01;
      bestMat = m01;
    }
    const m11 = roiMask[idx11];
    if (m11 > 0 && wa11 > bestScore) {
      bestScore = wa11;
      bestMat = m11;
    }
    return bestMat;
  }

  return 0;
}

/**
 * Clamp inverse-mapped source coordinate `(targetFx, targetFy)` along the ray from a
 * guaranteed-selected anchor `(anchorX, anchorY)` so the warp never crosses or pulls
 * across an active selection boundary.
 */
function clampSourceRayToSelection(regionMaskData, width, height, anchorX, anchorY, targetFx, targetFy) {
  const rdx = targetFx - anchorX;
  const rdy = targetFy - anchorY;
  const dist = Math.hypot(rdx, rdy);
  if (dist < 1e-6) {
    return { x: anchorX, y: anchorY };
  }

  const maxX = width - 1;
  const maxY = height - 1;
  const steps = Math.max(1, Math.ceil(dist * 2));
  let goodX = anchorX;
  let goodY = anchorY;

  for (let s = 1; s <= steps; s += 1) {
    const t = s / steps;
    const cx = anchorX + rdx * t;
    const cy = anchorY + rdy * t;
    const nx = clamp(Math.round(cx), 0, maxX);
    const ny = clamp(Math.round(cy), 0, maxY);
    if (regionMaskData[(ny * width + nx) * 4 + 3] < SELECTION_ALPHA_THRESHOLD) {
      break;
    }
    goodX = cx;
    goodY = cy;
  }

  return { x: goodX, y: goodY };
}

/**
 * Sample ROI-local RGBA (selection-masked premultiplied bilinear) and optional `semanticMask`
 * (selection-masked nearest-neighbor). Unselected corners strictly receive weight `0`.
 */
function sampleRoiMasked(
  roiRgba,
  roiMask,
  roiW,
  roiH,
  srcX0,
  srcY0,
  regionMaskData,
  width,
  fx,
  fy,
  outRgba
) {
  const lfx = clamp(fx - srcX0, 0, roiW - 1);
  const lfy = clamp(fy - srcY0, 0, roiH - 1);
  const ix0 = Math.floor(lfx);
  const iy0 = Math.floor(lfy);
  const tx = lfx - ix0;
  const ty = lfy - iy0;
  const ix1 = Math.min(roiW - 1, ix0 + 1);
  const iy1 = Math.min(roiH - 1, iy0 + 1);

  const gx0 = srcX0 + ix0;
  const gy0 = srcY0 + iy0;
  const gx1 = srcX0 + ix1;
  const gy1 = srcY0 + iy1;

  const sel00 = regionMaskData[(gy0 * width + gx0) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
  const sel10 = regionMaskData[(gy0 * width + gx1) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
  const sel01 = regionMaskData[(gy1 * width + gx0) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
  const sel11 = regionMaskData[(gy1 * width + gx1) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;

  let w00 = sel00 ? (1 - tx) * (1 - ty) : 0;
  let w10 = sel10 ? tx * (1 - ty) : 0;
  let w01 = sel01 ? (1 - tx) * ty : 0;
  let w11 = sel11 ? tx * ty : 0;

  const sumW = w00 + w10 + w01 + w11;
  if (sumW <= 0) {
    outRgba[0] = 0;
    outRgba[1] = 0;
    outRgba[2] = 0;
    outRgba[3] = 0;
    return 0;
  }

  const invW = 1 / sumW;
  w00 *= invW;
  w10 *= invW;
  w01 *= invW;
  w11 *= invW;

  const row0 = iy0 * roiW;
  const row1 = iy1 * roiW;
  const idx00 = row0 + ix0;
  const idx10 = row0 + ix1;
  const idx01 = row1 + ix0;
  const idx11 = row1 + ix1;

  const p00 = idx00 * 4;
  const p10 = idx10 * 4;
  const p01 = idx01 * 4;
  const p11 = idx11 * 4;

  const a00 = roiRgba[p00 + 3];
  const a10 = roiRgba[p10 + 3];
  const a01 = roiRgba[p01 + 3];
  const a11 = roiRgba[p11 + 3];

  let outA;
  let wa00, wa10, wa01, wa11;

  if (a00 === 255 && a10 === 255 && a01 === 255 && a11 === 255) {
    outRgba[0] = clamp(Math.round(w00 * roiRgba[p00] + w10 * roiRgba[p10] + w01 * roiRgba[p01] + w11 * roiRgba[p11]), 0, 255);
    outRgba[1] = clamp(Math.round(w00 * roiRgba[p00 + 1] + w10 * roiRgba[p10 + 1] + w01 * roiRgba[p01 + 1] + w11 * roiRgba[p11 + 1]), 0, 255);
    outRgba[2] = clamp(Math.round(w00 * roiRgba[p00 + 2] + w10 * roiRgba[p10 + 2] + w01 * roiRgba[p01 + 2] + w11 * roiRgba[p11 + 2]), 0, 255);
    outRgba[3] = 255;
    outA = 255;
    wa00 = w00 * 255;
    wa10 = w10 * 255;
    wa01 = w01 * 255;
    wa11 = w11 * 255;
  } else {
    const sumA = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11;
    outA = Math.round(sumA);
    if (outA <= 0) {
      outRgba[0] = 0;
      outRgba[1] = 0;
      outRgba[2] = 0;
      outRgba[3] = 0;
      return 0;
    }

    wa00 = w00 * a00;
    wa10 = w10 * a10;
    wa01 = w01 * a01;
    wa11 = w11 * a11;

    const invSumA = 1 / sumA;
    outRgba[0] = clamp(
      Math.round(
        (wa00 * roiRgba[p00] + wa10 * roiRgba[p10] + wa01 * roiRgba[p01] + wa11 * roiRgba[p11]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[1] = clamp(
      Math.round(
        (wa00 * roiRgba[p00 + 1] +
          wa10 * roiRgba[p10 + 1] +
          wa01 * roiRgba[p01 + 1] +
          wa11 * roiRgba[p11 + 1]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[2] = clamp(
      Math.round(
        (wa00 * roiRgba[p00 + 2] +
          wa10 * roiRgba[p10 + 2] +
          wa01 * roiRgba[p01 + 2] +
          wa11 * roiRgba[p11 + 2]) *
          invSumA
      ),
      0,
      255
    );
    outRgba[3] = clamp(outA, 0, 255);
  }

  if (!roiMask) return 0;

  // Pick exact nearest selected corner (highest spatial weight among selected corners).
  let nearIdx = -1;
  let nearW = -1;
  if (sel00 && w00 > nearW) {
    nearW = w00;
    nearIdx = idx00;
  }
  if (sel10 && w10 > nearW) {
    nearW = w10;
    nearIdx = idx10;
  }
  if (sel01 && w01 > nearW) {
    nearW = w01;
    nearIdx = idx01;
  }
  if (sel11 && w11 > nearW) {
    nearW = w11;
    nearIdx = idx11;
  }

  if (nearIdx < 0) return 0;
  const direct = roiMask[nearIdx];
  if (direct > 0) return direct;

  // Majority-opaque diagonal/contour AA edge fallback restricted strictly to selected corners.
  if (outA >= 128 && roiRgba[nearIdx * 4 + 3] < 128) {
    let bestMat = 0;
    let bestScore = 0;
    if (sel00 && roiMask[idx00] > 0 && wa00 > bestScore) {
      bestScore = wa00;
      bestMat = roiMask[idx00];
    }
    if (sel10 && roiMask[idx10] > 0 && wa10 > bestScore) {
      bestScore = wa10;
      bestMat = roiMask[idx10];
    }
    if (sel01 && roiMask[idx01] > 0 && wa01 > bestScore) {
      bestScore = wa01;
      bestMat = roiMask[idx01];
    }
    if (sel11 && roiMask[idx11] > 0 && wa11 > bestScore) {
      bestScore = wa11;
      bestMat = roiMask[idx11];
    }
    return bestMat;
  }

  return 0;
}

/**
 * Inspect whether a destination box intersects `regionMaskData` and whether the source ROI
 * straddles any unselected pixels (allowing fully-selected ROIs to take the fast path).
 */
function inspectSelectionOverlap(regionMaskData, width, dstX0, dstY0, dstX1, dstY1, srcX0, srcY0, srcX1, srcY1) {
  if (!regionMaskData) {
    return { anySelected: true, needsSelectionMask: false };
  }

  let anySelected = false;
  for (let y = dstY0; y <= dstY1; y += 1) {
    const rowOff = y * width;
    for (let x = dstX0; x <= dstX1; x += 1) {
      if (regionMaskData[(rowOff + x) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD) {
        anySelected = true;
        break;
      }
    }
    if (anySelected) break;
  }
  if (!anySelected) {
    return { anySelected: false, needsSelectionMask: false };
  }

  for (let y = srcY0; y <= srcY1; y += 1) {
    const rowOff = y * width;
    for (let x = srcX0; x <= srcX1; x += 1) {
      if (regionMaskData[(rowOff + x) * 4 + 3] < SELECTION_ALPHA_THRESHOLD) {
        return { anySelected: true, needsSelectionMask: true };
      }
    }
  }
  return { anySelected: true, needsSelectionMask: false };
}

/**
 * Compose one smooth radial push/pull inverse dab `(cx, cy, effDx, effDy, effRadius)` onto
 * a continuous inverse displacement field `(fieldOffX, fieldOffY)` covering
 * `[fieldX0, fieldX0 + fieldW) x [fieldY0, fieldY0 + fieldH)`.
 *
 * Outside `[fieldX0..fieldX1] x [fieldY0..fieldY1]`, field offsets are implicitly `0`.
 * Returns the touched destination box `{ x, y, width, height }` or `null` if no pixels intersected.
 */
function composeDabOntoField({
  fieldOffX,
  fieldOffY,
  fieldX0,
  fieldY0,
  fieldW,
  fieldH,
  width,
  height,
  cx,
  cy,
  effDx,
  effDy,
  effRadius,
  regionMaskData,
  scratch,
}) {
  const fieldX1 = fieldX0 + fieldW - 1;
  const fieldY1 = fieldY0 + fieldH - 1;

  const dstX0 = Math.max(fieldX0, Math.floor(cx - effRadius - 0.5));
  const dstY0 = Math.max(fieldY0, Math.floor(cy - effRadius - 0.5));
  const dstX1 = Math.min(fieldX1, Math.ceil(cx + effRadius - 0.5));
  const dstY1 = Math.min(fieldY1, Math.ceil(cy + effRadius - 0.5));

  if (dstX1 < dstX0 || dstY1 < dstY0) {
    return null;
  }

  const padX = Math.ceil(Math.abs(effDx)) + 1;
  const padY = Math.ceil(Math.abs(effDy)) + 1;
  const srcX0 = Math.max(0, dstX0 - padX);
  const srcY0 = Math.max(0, dstY0 - padY);
  const srcX1 = Math.min(width - 1, dstX1 + padX);
  const srcY1 = Math.min(height - 1, dstY1 + padY);
  const srcW = srcX1 - srcX0 + 1;
  const srcH = srcY1 - srcY0 + 1;

  const { anySelected, needsSelectionMask } = inspectSelectionOverlap(
    regionMaskData,
    width,
    dstX0,
    dstY0,
    dstX1,
    dstY1,
    srcX0,
    srcY0,
    srcX1,
    srcY1
  );
  if (!anySelected) {
    return null;
  }

  // Snapshot previous displacement offsets inside [srcX0..srcX1] x [srcY0..srcY1]
  ensureOffsetScratch(scratch, srcW * srcH);
  const roiOffX = scratch.offX;
  const roiOffY = scratch.offY;

  for (let row = 0; row < srcH; row += 1) {
    const gy = srcY0 + row;
    const dstRow = row * srcW;
    if (gy < fieldY0 || gy > fieldY1) {
      roiOffX.fill(0, dstRow, dstRow + srcW);
      roiOffY.fill(0, dstRow, dstRow + srcW);
      continue;
    }
    if (srcX0 >= fieldX0 && srcX1 <= fieldX1) {
      const fStart = (gy - fieldY0) * fieldW + (srcX0 - fieldX0);
      roiOffX.set(fieldOffX.subarray(fStart, fStart + srcW), dstRow);
      roiOffY.set(fieldOffY.subarray(fStart, fStart + srcW), dstRow);
      continue;
    }
    const fRow = (gy - fieldY0) * fieldW;
    for (let col = 0; col < srcW; col += 1) {
      const gx = srcX0 + col;
      if (gx < fieldX0 || gx > fieldX1) {
        roiOffX[dstRow + col] = 0;
        roiOffY[dstRow + col] = 0;
      } else {
        const fIdx = fRow + (gx - fieldX0);
        roiOffX[dstRow + col] = fieldOffX[fIdx];
        roiOffY[dstRow + col] = fieldOffY[fIdx];
      }
    }
  }

  const radiusSq = effRadius * effRadius;
  const invRadiusSq = 1 / radiusSq;
  const maxX = width - 1;
  const maxY = height - 1;

  for (let y = dstY0; y <= dstY1; y += 1) {
    const ry = y + 0.5 - cy;
    const rySq = ry * ry;
    if (rySq >= radiusSq) continue;

    const fullRowOff = y * width;
    const fRowOff = (y - fieldY0) * fieldW - fieldX0;

    for (let x = dstX0; x <= dstX1; x += 1) {
      const rx = x + 0.5 - cx;
      const rSq = rx * rx + rySq;
      if (rSq >= radiusSq) continue;

      if (needsSelectionMask && regionMaskData[(fullRowOff + x) * 4 + 3] < SELECTION_ALPHA_THRESHOLD) {
        continue;
      }

      const t = 1 - rSq * invRadiusSq;
      const falloff = t * t;
      const dispX = effDx * falloff;
      const dispY = effDy * falloff;
      if (Math.abs(dispX) < MIN_DISPLACEMENT_EPS && Math.abs(dispY) < MIN_DISPLACEMENT_EPS) {
        continue;
      }

      let prevX = clamp(x - dispX, 0, maxX);
      let prevY = clamp(y - dispY, 0, maxY);

      if (needsSelectionMask) {
        const clamped = clampSourceRayToSelection(regionMaskData, width, height, x, y, prevX, prevY);
        prevX = clamped.x;
        prevY = clamped.y;
      }

      const lfx = clamp(prevX - srcX0, 0, srcW - 1);
      const lfy = clamp(prevY - srcY0, 0, srcH - 1);
      const ix0 = Math.floor(lfx);
      const iy0 = Math.floor(lfy);
      const tx = lfx - ix0;
      const ty = lfy - iy0;
      const ix1 = Math.min(srcW - 1, ix0 + 1);
      const iy1 = Math.min(srcH - 1, iy0 + 1);

      const r0 = iy0 * srcW;
      const r1 = iy1 * srcW;
      const i00 = r0 + ix0;
      const i10 = r0 + ix1;
      const i01 = r1 + ix0;
      const i11 = r1 + ix1;

      let newSrcX;
      let newSrcY;

      if (!needsSelectionMask) {
        const w00 = (1 - tx) * (1 - ty);
        const w10 = tx * (1 - ty);
        const w01 = (1 - tx) * ty;
        const w11 = tx * ty;
        newSrcX = prevX + (w00 * roiOffX[i00] + w10 * roiOffX[i10] + w01 * roiOffX[i01] + w11 * roiOffX[i11]);
        newSrcY = prevY + (w00 * roiOffY[i00] + w10 * roiOffY[i10] + w01 * roiOffY[i01] + w11 * roiOffY[i11]);
      } else {
        const gx0 = srcX0 + ix0;
        const gy0 = srcY0 + iy0;
        const gx1 = srcX0 + ix1;
        const gy1 = srcY0 + iy1;

        const sel00 = regionMaskData[(gy0 * width + gx0) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
        const sel10 = regionMaskData[(gy0 * width + gx1) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
        const sel01 = regionMaskData[(gy1 * width + gx0) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;
        const sel11 = regionMaskData[(gy1 * width + gx1) * 4 + 3] >= SELECTION_ALPHA_THRESHOLD;

        let w00 = sel00 ? (1 - tx) * (1 - ty) : 0;
        let w10 = sel10 ? tx * (1 - ty) : 0;
        let w01 = sel01 ? (1 - tx) * ty : 0;
        let w11 = sel11 ? tx * ty : 0;
        const sumW = w00 + w10 + w01 + w11;

        if (sumW <= 0) {
          continue;
        }
        const invW = 1 / sumW;
        w00 *= invW;
        w10 *= invW;
        w01 *= invW;
        w11 *= invW;

        const sx00 = gx0 + roiOffX[i00];
        const sy00 = gy0 + roiOffY[i00];
        const sx10 = gx1 + roiOffX[i10];
        const sy10 = gy0 + roiOffY[i10];
        const sx01 = gx0 + roiOffX[i01];
        const sy01 = gy1 + roiOffY[i01];
        const sx11 = gx1 + roiOffX[i11];
        const sy11 = gy1 + roiOffY[i11];

        newSrcX = w00 * sx00 + w10 * sx10 + w01 * sx01 + w11 * sx11;
        newSrcY = w00 * sy00 + w10 * sy10 + w01 * sy01 + w11 * sy11;

        // Inductive safety guard for sharp concave lasso corners: guarantee newSrc stays selected.
        const rnx = clamp(Math.round(newSrcX), 0, maxX);
        const rny = clamp(Math.round(newSrcY), 0, maxY);
        if (regionMaskData[(rny * width + rnx) * 4 + 3] < SELECTION_ALPHA_THRESHOLD) {
          let anchorX = x;
          let anchorY = y;
          let bestW = -1;
          if (sel00 && w00 > bestW) {
            bestW = w00;
            anchorX = sx00;
            anchorY = sy00;
          }
          if (sel10 && w10 > bestW) {
            bestW = w10;
            anchorX = sx10;
            anchorY = sy10;
          }
          if (sel01 && w01 > bestW) {
            bestW = w01;
            anchorX = sx01;
            anchorY = sy01;
          }
          if (sel11 && w11 > bestW) {
            bestW = w11;
            anchorX = sx11;
            anchorY = sy11;
          }
          const safe = clampSourceRayToSelection(
            regionMaskData,
            width,
            height,
            anchorX,
            anchorY,
            newSrcX,
            newSrcY
          );
          newSrcX = safe.x;
          newSrcY = safe.y;
        }
      }

      const fIdx = fRowOff + x;
      fieldOffX[fIdx] = clamp(newSrcX, 0, maxX) - x;
      fieldOffY[fIdx] = clamp(newSrcY, 0, maxY) - y;
    }
  }

  return { x: dstX0, y: dstY0, width: dstX1 - dstX0 + 1, height: dstY1 - dstY0 + 1 };
}

/**
 * Materialize `workingRgba` (and optional `workingMask`) inside `touchedRect` by sampling
 * `(sourceRgba, sourceMask)` ONCE at each pixel's continuous inverse coordinate
 * `(x + fieldOffX, y + fieldOffY)`.
 */
function materializeFieldRegion({
  sourceRgba,
  sourceMask,
  sourceX0,
  sourceY0,
  sourceW,
  sourceH,
  workingRgba,
  workingMask,
  fieldOffX,
  fieldOffY,
  fieldX0,
  fieldY0,
  fieldW,
  touchedRect,
  width,
  height,
  regionMaskData,
  sampleRgba,
  skipZeroOffset = false,
}) {
  const x0 = touchedRect.x;
  const y0 = touchedRect.y;
  const x1 = touchedRect.x + touchedRect.width - 1;
  const y1 = touchedRect.y + touchedRect.height - 1;
  const maxX = width - 1;
  const maxY = height - 1;

  let minDirtyX = width;
  let minDirtyY = height;
  let maxDirtyX = -1;
  let maxDirtyY = -1;
  let pixelsModified = 0;

  for (let y = y0; y <= y1; y += 1) {
    const fullRow = y * width;
    const fRow = (y - fieldY0) * fieldW - fieldX0;

    for (let x = x0; x <= x1; x += 1) {
      const idx = fullRow + x;
      const p = idx * 4;
      if (regionMaskData && regionMaskData[p + 3] < SELECTION_ALPHA_THRESHOLD) {
        continue;
      }

      const fIdx = fRow + x;
      const ox = fieldOffX[fIdx];
      const oy = fieldOffY[fIdx];
      let outR;
      let outG;
      let outB;
      let outA;
      let finalMask;

      if (ox === 0 && oy === 0) {
        if (skipZeroOffset) {
          continue;
        }
        const sIdx = (y - sourceY0) * sourceW + (x - sourceX0);
        const sp = sIdx * 4;
        outR = sourceRgba[sp];
        outG = sourceRgba[sp + 1];
        outB = sourceRgba[sp + 2];
        outA = sourceRgba[sp + 3];
        finalMask = sourceMask ? sourceMask[sIdx] : 0;
      } else {
        const srcX = clamp(x + ox, 0, maxX);
        const srcY = clamp(y + oy, 0, maxY);

        const outMask = regionMaskData
          ? sampleRoiMasked(
              sourceRgba,
              sourceMask,
              sourceW,
              sourceH,
              sourceX0,
              sourceY0,
              regionMaskData,
              width,
              srcX,
              srcY,
              sampleRgba
            )
          : sampleRoiUnmasked(
              sourceRgba,
              sourceMask,
              sourceW,
              sourceH,
              sourceX0,
              sourceY0,
              srcX,
              srcY,
              sampleRgba
            );

        outR = sampleRgba[0];
        outG = sampleRgba[1];
        outB = sampleRgba[2];
        outA = sampleRgba[3];
        finalMask = outA === 0 ? 0 : outMask;
      }

      const rgbaChanged =
        workingRgba[p] !== outR ||
        workingRgba[p + 1] !== outG ||
        workingRgba[p + 2] !== outB ||
        workingRgba[p + 3] !== outA;
      const maskChanged = Boolean(workingMask && workingMask[idx] !== finalMask);

      if (rgbaChanged || maskChanged) {
        if (rgbaChanged) {
          workingRgba[p] = outR;
          workingRgba[p + 1] = outG;
          workingRgba[p + 2] = outB;
          workingRgba[p + 3] = outA;
        }
        if (maskChanged) {
          workingMask[idx] = finalMask;
        }
        pixelsModified += 1;
        if (x < minDirtyX) minDirtyX = x;
        if (x > maxDirtyX) maxDirtyX = x;
        if (y < minDirtyY) minDirtyY = y;
        if (y > maxDirtyY) maxDirtyY = y;
      }
    }
  }

  if (pixelsModified === 0) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }
  return {
    changed: true,
    dirtyRect: {
      x: minDirtyX,
      y: minDirtyY,
      width: maxDirtyX - minDirtyX + 1,
      height: maxDirtyY - minDirtyY + 1,
    },
    pixelsModified,
  };
}

/**
 * Apply a single inverse-mapped smooth radial push/pull Liquify dab centered at `(cx, cy)`
 * with displacement vector `(dx, dy)` in-place onto `rgbaData` (and optional `semanticMaskData`).
 *
 * Only pixels strictly inside `r < R` (and inside `regionMaskData` when active) can be modified.
 * Returns `{ changed, dirtyRect, pixelsModified }`.
 */
export function applyLiquifyBrushDab({
  rgbaData,
  semanticMaskData = null,
  semanticMask = null,
  width,
  height,
  cx,
  cy,
  dx,
  dy,
  brushSize = DEFAULT_LIQUIFY_SIZE,
  radius = null,
  strength = DEFAULT_LIQUIFY_STRENGTH,
  regionMaskData = null,
  scratch = null,
}) {
  const maskArr = resolveSemanticMaskArray(semanticMaskData, semanticMask);
  validateBuffers(width, height, rgbaData, maskArr, regionMaskData);

  if (
    !Number.isFinite(cx) ||
    !Number.isFinite(cy) ||
    !Number.isFinite(dx) ||
    !Number.isFinite(dy)
  ) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }

  const effStrength = clampLiquifyStrength(strength, DEFAULT_LIQUIFY_STRENGTH);
  const effDx = dx * effStrength;
  const effDy = dy * effStrength;
  if (Math.abs(effDx) < MIN_DISPLACEMENT_EPS && Math.abs(effDy) < MIN_DISPLACEMENT_EPS) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }

  const effRadius = resolveRadius(brushSize, radius);
  const radiusSq = effRadius * effRadius;
  const invRadiusSq = 1 / radiusSq;

  const dstX0 = Math.max(0, Math.floor(cx - effRadius - 0.5));
  const dstY0 = Math.max(0, Math.floor(cy - effRadius - 0.5));
  const dstX1 = Math.min(width - 1, Math.ceil(cx + effRadius - 0.5));
  const dstY1 = Math.min(height - 1, Math.ceil(cy + effRadius - 0.5));

  if (dstX1 < dstX0 || dstY1 < dstY0) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }

  const padX = Math.ceil(Math.abs(effDx)) + 1;
  const padY = Math.ceil(Math.abs(effDy)) + 1;
  const srcX0 = Math.max(0, dstX0 - padX);
  const srcY0 = Math.max(0, dstY0 - padY);
  const srcX1 = Math.min(width - 1, dstX1 + padX);
  const srcY1 = Math.min(height - 1, dstY1 + padY);
  const srcW = srcX1 - srcX0 + 1;
  const srcH = srcY1 - srcY0 + 1;

  const { anySelected, needsSelectionMask } = inspectSelectionOverlap(
    regionMaskData,
    width,
    dstX0,
    dstY0,
    dstX1,
    dstY1,
    srcX0,
    srcY0,
    srcX1,
    srcY1
  );
  if (!anySelected) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }

  const workScratch = scratch || createLiquifyScratch();
  ensureRgbaMaskScratch(workScratch, srcW * srcH, Boolean(maskArr));
  const roiRgba = workScratch.rgba;
  const roiMask = maskArr ? workScratch.mask : null;
  const sampleRgba = workScratch.sampleRgba;

  const srcRowBytes = srcW * 4;
  for (let row = 0; row < srcH; row += 1) {
    const fullIdx = (srcY0 + row) * width + srcX0;
    const fullByte = fullIdx * 4;
    roiRgba.set(rgbaData.subarray(fullByte, fullByte + srcRowBytes), row * srcRowBytes);
    if (roiMask) {
      roiMask.set(maskArr.subarray(fullIdx, fullIdx + srcW), row * srcW);
    }
  }

  const maxX = width - 1;
  const maxY = height - 1;

  let minDirtyX = width;
  let minDirtyY = height;
  let maxDirtyX = -1;
  let maxDirtyY = -1;
  let pixelsModified = 0;

  for (let y = dstY0; y <= dstY1; y += 1) {
    const ry = y + 0.5 - cy;
    const rySq = ry * ry;
    if (rySq >= radiusSq) continue;

    const rowOff = y * width;

    for (let x = dstX0; x <= dstX1; x += 1) {
      const rx = x + 0.5 - cx;
      const rSq = rx * rx + rySq;
      if (rSq >= radiusSq) continue;

      const idx = rowOff + x;
      const p = idx * 4;
      if (needsSelectionMask && regionMaskData[p + 3] < SELECTION_ALPHA_THRESHOLD) {
        continue;
      }

      const t = 1 - rSq * invRadiusSq;
      const falloff = t * t;
      const dispX = effDx * falloff;
      const dispY = effDy * falloff;
      if (Math.abs(dispX) < MIN_DISPLACEMENT_EPS && Math.abs(dispY) < MIN_DISPLACEMENT_EPS) {
        continue;
      }

      const rawFx = clamp(x - dispX, 0, maxX);
      const rawFy = clamp(y - dispY, 0, maxY);

      let outMask;
      if (needsSelectionMask) {
        const clamped = clampSourceRayToSelection(
          regionMaskData,
          width,
          height,
          x,
          y,
          rawFx,
          rawFy
        );
        outMask = sampleRoiMasked(
          roiRgba,
          roiMask,
          srcW,
          srcH,
          srcX0,
          srcY0,
          regionMaskData,
          width,
          clamped.x,
          clamped.y,
          sampleRgba
        );
      } else {
        outMask = sampleRoiUnmasked(
          roiRgba,
          roiMask,
          srcW,
          srcH,
          srcX0,
          srcY0,
          rawFx,
          rawFy,
          sampleRgba
        );
      }

      const outR = sampleRgba[0];
      const outG = sampleRgba[1];
      const outB = sampleRgba[2];
      const outA = sampleRgba[3];
      const finalMask = outA === 0 ? 0 : outMask;

      const rgbaChanged =
        rgbaData[p] !== outR ||
        rgbaData[p + 1] !== outG ||
        rgbaData[p + 2] !== outB ||
        rgbaData[p + 3] !== outA;
      const maskChanged = Boolean(maskArr && maskArr[idx] !== finalMask);

      if (rgbaChanged || maskChanged) {
        if (rgbaChanged) {
          rgbaData[p] = outR;
          rgbaData[p + 1] = outG;
          rgbaData[p + 2] = outB;
          rgbaData[p + 3] = outA;
        }
        if (maskChanged) {
          maskArr[idx] = finalMask;
        }
        pixelsModified += 1;
        if (x < minDirtyX) minDirtyX = x;
        if (x > maxDirtyX) maxDirtyX = x;
        if (y < minDirtyY) minDirtyY = y;
        if (y > maxDirtyY) maxDirtyY = y;
      }
    }
  }

  if (pixelsModified === 0) {
    return { changed: false, dirtyRect: null, pixelsModified: 0 };
  }

  return {
    changed: true,
    dirtyRect: {
      x: minDirtyX,
      y: minDirtyY,
      width: maxDirtyX - minDirtyX + 1,
      height: maxDirtyY - minDirtyY + 1,
    },
    pixelsModified,
  };
}

/**
 * Apply a continuous Liquify brush drag from `(x0, y0)` to `(x1, y1)`, automatically
 * subdividing long drags into steps `<= max(1, radius * stepRatio)` (default `stepRatio = 0.25`).
 *
 * Uses a local continuous inverse displacement field so RGBA and `semanticMask` are sampled
 * ONCE from pre-segment pixels with zero cumulative multi-step blur and zero mask drift.
 */
export function applyLiquifyBrushSegment({
  rgbaData,
  semanticMaskData = null,
  semanticMask = null,
  width,
  height,
  x0,
  y0,
  x1,
  y1,
  brushSize = DEFAULT_LIQUIFY_SIZE,
  radius = null,
  strength = DEFAULT_LIQUIFY_STRENGTH,
  regionMaskData = null,
  stepRatio = DEFAULT_LIQUIFY_STEP_RATIO,
  scratch = null,
}) {
  const maskArr = resolveSemanticMaskArray(semanticMaskData, semanticMask);
  validateBuffers(width, height, rgbaData, maskArr, regionMaskData);

  if (
    !Number.isFinite(x0) ||
    !Number.isFinite(y0) ||
    !Number.isFinite(x1) ||
    !Number.isFinite(y1)
  ) {
    return { changed: false, dirtyRect: null, steps: 0, pixelsModified: 0 };
  }

  const totalDx = x1 - x0;
  const totalDy = y1 - y0;
  const dist = Math.hypot(totalDx, totalDy);
  if (dist < 1e-6) {
    return { changed: false, dirtyRect: null, steps: 0, pixelsModified: 0 };
  }

  const effRadius = resolveRadius(brushSize, radius);
  const effStrength = clampLiquifyStrength(strength, DEFAULT_LIQUIFY_STRENGTH);
  const safeRatio = clamp(
    Number.isFinite(Number(stepRatio)) ? Number(stepRatio) : DEFAULT_LIQUIFY_STEP_RATIO,
    MIN_LIQUIFY_STEP_RATIO,
    MAX_LIQUIFY_STEP_RATIO
  );
  const maxStep = Math.max(1, effRadius * safeRatio);
  const steps = Math.max(1, Math.ceil(dist / maxStep));

  const workScratch = scratch || createLiquifyScratch();

  // Single-step fast path avoids allocating a displacement field.
  if (steps === 1) {
    const res = applyLiquifyBrushDab({
      rgbaData,
      semanticMaskData: maskArr,
      width,
      height,
      cx: x1,
      cy: y1,
      dx: totalDx,
      dy: totalDy,
      radius: effRadius,
      strength: effStrength,
      regionMaskData,
      scratch: workScratch,
    });
    return {
      changed: res.changed,
      dirtyRect: res.dirtyRect,
      steps: 1,
      pixelsModified: res.pixelsModified,
    };
  }

  // Local displacement field bounding the entire segment's brush footprint.
  const fieldX0 = Math.max(0, Math.floor(Math.min(x0, x1) - effRadius - 0.5));
  const fieldY0 = Math.max(0, Math.floor(Math.min(y0, y1) - effRadius - 0.5));
  const fieldX1 = Math.min(width - 1, Math.ceil(Math.max(x0, x1) + effRadius - 0.5));
  const fieldY1 = Math.min(height - 1, Math.ceil(Math.max(y0, y1) + effRadius - 0.5));
  if (fieldX1 < fieldX0 || fieldY1 < fieldY0) {
    return { changed: false, dirtyRect: null, steps, pixelsModified: 0 };
  }

  const fieldW = fieldX1 - fieldX0 + 1;
  const fieldH = fieldY1 - fieldY0 + 1;
  const fieldCount = fieldW * fieldH;
  ensureFieldScratch(workScratch, fieldCount);
  const fieldOffX = workScratch.fieldOffX;
  const fieldOffY = workScratch.fieldOffY;
  fieldOffX.fill(0, 0, fieldCount);
  fieldOffY.fill(0, 0, fieldCount);

  const stepDx = totalDx / steps;
  const stepDy = totalDy / steps;
  const effStepDx = stepDx * effStrength;
  const effStepDy = stepDy * effStrength;

  let touchedRect = null;
  for (let k = 1; k <= steps; k += 1) {
    const cx = x0 + stepDx * k;
    const cy = y0 + stepDy * k;
    const dabBox = composeDabOntoField({
      fieldOffX,
      fieldOffY,
      fieldX0,
      fieldY0,
      fieldW,
      fieldH,
      width,
      height,
      cx,
      cy,
      effDx: effStepDx,
      effDy: effStepDy,
      effRadius,
      regionMaskData,
      scratch: workScratch,
    });
    if (dabBox) {
      touchedRect = unionDirtyRects(touchedRect, dabBox);
    }
  }

  if (!touchedRect) {
    return { changed: false, dirtyRect: null, steps, pixelsModified: 0 };
  }

  // Compute exact tight source bounds required to materialize touchedRect.
  const maxX = width - 1;
  const maxY = height - 1;
  let srcX0 = maxX;
  let srcY0 = maxY;
  let srcX1 = 0;
  let srcY1 = 0;
  let hasNonZeroOffset = false;

  const tx0 = touchedRect.x;
  const ty0 = touchedRect.y;
  const tx1 = touchedRect.x + touchedRect.width - 1;
  const ty1 = touchedRect.y + touchedRect.height - 1;

  for (let y = ty0; y <= ty1; y += 1) {
    const fRow = (y - fieldY0) * fieldW - fieldX0;
    for (let x = tx0; x <= tx1; x += 1) {
      const fIdx = fRow + x;
      const ox = fieldOffX[fIdx];
      const oy = fieldOffY[fIdx];
      if (ox === 0 && oy === 0) continue;
      hasNonZeroOffset = true;
      const sx = clamp(x + ox, 0, maxX);
      const sy = clamp(y + oy, 0, maxY);
      const fx0 = Math.floor(sx);
      const fy0 = Math.floor(sy);
      const fx1 = Math.min(maxX, fx0 + 1);
      const fy1 = Math.min(maxY, fy0 + 1);
      if (fx0 < srcX0) srcX0 = fx0;
      if (fy0 < srcY0) srcY0 = fy0;
      if (fx1 > srcX1) srcX1 = fx1;
      if (fy1 > srcY1) srcY1 = fy1;
    }
  }

  if (!hasNonZeroOffset || srcX1 < srcX0 || srcY1 < srcY0) {
    return { changed: false, dirtyRect: null, steps, pixelsModified: 0 };
  }

  const srcW = srcX1 - srcX0 + 1;
  const srcH = srcY1 - srcY0 + 1;
  ensureRgbaMaskScratch(workScratch, srcW * srcH, Boolean(maskArr));
  const roiRgba = workScratch.rgba;
  const roiMask = maskArr ? workScratch.mask : null;

  const srcRowBytes = srcW * 4;
  for (let row = 0; row < srcH; row += 1) {
    const fullIdx = (srcY0 + row) * width + srcX0;
    const fullByte = fullIdx * 4;
    roiRgba.set(rgbaData.subarray(fullByte, fullByte + srcRowBytes), row * srcRowBytes);
    if (roiMask) {
      roiMask.set(maskArr.subarray(fullIdx, fullIdx + srcW), row * srcW);
    }
  }

  const matRes = materializeFieldRegion({
    sourceRgba: roiRgba,
    sourceMask: roiMask,
    sourceX0: srcX0,
    sourceY0: srcY0,
    sourceW: srcW,
    sourceH: srcH,
    workingRgba: rgbaData,
    workingMask: maskArr,
    fieldOffX,
    fieldOffY,
    fieldX0,
    fieldY0,
    fieldW,
    touchedRect,
    width,
    height,
    regionMaskData,
    sampleRgba: workScratch.sampleRgba,
    skipZeroOffset: true,
  });

  return {
    changed: matRes.changed,
    dirtyRect: matRes.dirtyRect,
    steps,
    pixelsModified: matRes.pixelsModified,
  };
}

/**
 * Create a HistoryManager-compatible atomic 1-step Undo/Redo command that restores BOTH
 * the layer's RGBA pixels and synchronized `semanticMask` inside `dirtyRect`.
 */
export function createLiquifyHistoryCommand({
  layerId = null,
  label = 'Liquify',
  dirtyRect,
  beforeRgba,
  afterRgba,
  beforeSemanticMask = null,
  afterSemanticMask = null,
  applyRgbaPatch,
  applySemanticPatch = null,
  onAfterApply = null,
  meta = {},
}) {
  if (!dirtyRect || !beforeRgba || !afterRgba || typeof applyRgbaPatch !== 'function') {
    throw new TypeError(
      'createLiquifyHistoryCommand requires dirtyRect, beforeRgba, afterRgba, and applyRgbaPatch.'
    );
  }
  const rect = { x: dirtyRect.x, y: dirtyRect.y, width: dirtyRect.width, height: dirtyRect.height };
  return {
    type: 'liquify',
    label,
    layerId,
    meta: { ...meta, rect: { ...rect } },
    undo() {
      applyRgbaPatch(beforeRgba, rect, layerId);
      if (beforeSemanticMask && typeof applySemanticPatch === 'function') {
        applySemanticPatch(beforeSemanticMask, rect, layerId);
      }
      if (typeof onAfterApply === 'function') {
        onAfterApply('undo', rect, layerId);
      }
    },
    redo() {
      applyRgbaPatch(afterRgba, rect, layerId);
      if (afterSemanticMask && typeof applySemanticPatch === 'function') {
        applySemanticPatch(afterSemanticMask, rect, layerId);
      }
      if (typeof onAfterApply === 'function') {
        onAfterApply('redo', rect, layerId);
      }
    },
  };
}

/**
 * Stateful interactive Liquify brush stroke session.
 *
 * - Accepts either a pre-composited `rgbaData` buffer or separate `committedData` + `drawingData`
 *   (automatically unified via `compositeUnifiedLayerRgba`) alongside an optional synchronized
 *   `semanticMaskData` (`Uint16Array`) and optional `regionMaskData` selection mask.
 * - Maintains a continuous floating-point inverse displacement field across the entire stroke so
 *   both RGBA and `semanticMask` sample the crisp pre-stroke state once with zero cumulative blur
 *   and zero nearest-neighbor material-ID drift, while updating `workingRgba` and
 *   `workingSemanticMask` live on every `moveTo(x, y)` for instant visual feedback.
 */
export class LiquifyBrushSession {
  constructor({
    width,
    height,
    rgbaData = null,
    committedData = null,
    drawingData = null,
    semanticMaskData = null,
    semanticMask = null,
    regionMaskData = null,
    brushSize = DEFAULT_LIQUIFY_SIZE,
    radius = null,
    strength = DEFAULT_LIQUIFY_STRENGTH,
    stepRatio = DEFAULT_LIQUIFY_STEP_RATIO,
    mutateInPlace = false,
  }) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new RangeError(`Invalid LiquifyBrushSession dimensions: ${width} x ${height}.`);
    }

    let unifiedSource;
    if (rgbaData) {
      unifiedSource = rgbaData;
    } else if (committedData || drawingData) {
      unifiedSource = compositeUnifiedLayerRgba(committedData, drawingData);
    } else {
      throw new RangeError(
        'LiquifyBrushSession requires rgbaData or at least one of committedData / drawingData.'
      );
    }

    const maskArr = resolveSemanticMaskArray(semanticMaskData, semanticMask);
    validateBuffers(width, height, unifiedSource, maskArr, regionMaskData);

    this.width = width;
    this.height = height;
    this.brushSize =
      radius !== null && radius !== undefined
        ? resolveRadius(brushSize, radius) * 2
        : clampLiquifySize(brushSize);
    this.radius = this.brushSize / 2;
    this.strength = clampLiquifyStrength(strength);
    this.stepRatio = clamp(
      Number.isFinite(Number(stepRatio)) ? Number(stepRatio) : DEFAULT_LIQUIFY_STEP_RATIO,
      MIN_LIQUIFY_STEP_RATIO,
      MAX_LIQUIFY_STEP_RATIO
    );
    this.regionMaskData = regionMaskData || null;

    // Exact pre-stroke snapshots for crisp single-pass sampling, cancel(), and 1-step Undo/Redo.
    this._initialRgba = new Uint8ClampedArray(unifiedSource);
    this._initialSemanticMask = maskArr ? new Uint16Array(maskArr) : null;

    // Continuous inverse displacement field (0 = identity).
    const pixelCount = width * height;
    this._offX = new Float32Array(pixelCount);
    this._offY = new Float32Array(pixelCount);

    const canMutateRgba = Boolean(mutateInPlace && rgbaData);
    this.workingRgba = canMutateRgba ? rgbaData : new Uint8ClampedArray(unifiedSource);
    this.workingSemanticMask = maskArr
      ? mutateInPlace
        ? maskArr
        : new Uint16Array(maskArr)
      : null;

    this._scratch = createLiquifyScratch();
    this.points = [];
    this.lastPoint = null;
    this.dirtyRect = null;
    this.totalSteps = 0;
    this.totalPixelsModified = 0;
    this.active = true;
    this.finished = false;
    this.cancelled = false;
  }

  /**
   * Set the initial pointerdown anchor `(x, y)` for the Liquify drag.
   */
  begin(x, y) {
    if (!this.active) {
      return { ok: false, reason: 'session_inactive' };
    }
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return { ok: false, reason: 'invalid_coordinates' };
    }
    const pt = { x, y };
    this.points.push(pt);
    this.lastPoint = pt;
    return { ok: true, point: { ...pt } };
  }

  /**
   * Advance the Liquify stroke to `(x, y)`, composing subdivided dabs onto the continuous
   * displacement field and updating `workingRgba` + `workingSemanticMask` live.
   */
  moveTo(x, y, options = {}) {
    if (!this.active) {
      return {
        changed: false,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
        steps: 0,
        pixelsModified: 0,
      };
    }
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      return {
        changed: false,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
        steps: 0,
        pixelsModified: 0,
      };
    }

    if (!this.lastPoint) {
      this.begin(x, y);
      return {
        changed: false,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
        steps: 0,
        pixelsModified: 0,
      };
    }

    const prev = this.lastPoint;
    const totalDx = x - prev.x;
    const totalDy = y - prev.y;
    const dist = Math.hypot(totalDx, totalDy);

    const pt = { x, y };
    this.points.push(pt);
    this.lastPoint = pt;

    if (dist < 1e-6) {
      return {
        changed: false,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
        steps: 0,
        pixelsModified: 0,
      };
    }

    const stepRadius =
      options.radius !== undefined || options.brushSize !== undefined
        ? resolveRadius(options.brushSize ?? this.brushSize, options.radius ?? null)
        : this.radius;
    const stepStrength =
      options.strength !== undefined
        ? clampLiquifyStrength(options.strength, this.strength)
        : this.strength;

    const maxStep = Math.max(1, stepRadius * this.stepRatio);
    const steps = Math.max(1, Math.ceil(dist / maxStep));
    const stepDx = totalDx / steps;
    const stepDy = totalDy / steps;
    const effStepDx = stepDx * stepStrength;
    const effStepDy = stepDy * stepStrength;

    let touchedRect = null;
    for (let k = 1; k <= steps; k += 1) {
      const cx = prev.x + stepDx * k;
      const cy = prev.y + stepDy * k;
      const dabBox = composeDabOntoField({
        fieldOffX: this._offX,
        fieldOffY: this._offY,
        fieldX0: 0,
        fieldY0: 0,
        fieldW: this.width,
        fieldH: this.height,
        width: this.width,
        height: this.height,
        cx,
        cy,
        effDx: effStepDx,
        effDy: effStepDy,
        effRadius: stepRadius,
        regionMaskData: this.regionMaskData,
        scratch: this._scratch,
      });
      if (dabBox) {
        touchedRect = unionDirtyRects(touchedRect, dabBox);
      }
    }

    this.totalSteps += steps;
    if (!touchedRect) {
      return {
        changed: false,
        stepDirtyRect: null,
        dirtyRect: this.getDirtyRect(),
        steps,
        pixelsModified: 0,
      };
    }

    const matRes = materializeFieldRegion({
      sourceRgba: this._initialRgba,
      sourceMask: this._initialSemanticMask,
      sourceX0: 0,
      sourceY0: 0,
      sourceW: this.width,
      sourceH: this.height,
      workingRgba: this.workingRgba,
      workingMask: this.workingSemanticMask,
      fieldOffX: this._offX,
      fieldOffY: this._offY,
      fieldX0: 0,
      fieldY0: 0,
      fieldW: this.width,
      touchedRect,
      width: this.width,
      height: this.height,
      regionMaskData: this.regionMaskData,
      sampleRgba: this._scratch.sampleRgba,
    });

    if (matRes.changed) {
      this.dirtyRect = unionDirtyRects(this.dirtyRect, matRes.dirtyRect);
      this.totalPixelsModified += matRes.pixelsModified;
    }

    return {
      changed: matRes.changed,
      stepDirtyRect: matRes.dirtyRect ? { ...matRes.dirtyRect } : null,
      dirtyRect: this.getDirtyRect(),
      steps,
      pixelsModified: matRes.pixelsModified,
    };
  }

  /**
   * Alias of `moveTo(x, y, options)` for API symmetry with `StrokeSession`.
   */
  addPoint(x, y, options = {}) {
    return this.moveTo(x, y, options);
  }

  getDirtyRect() {
    return this.dirtyRect ? { ...this.dirtyRect } : null;
  }

  isDirty() {
    return Boolean(this.dirtyRect);
  }

  getWorkingRgba() {
    return this.workingRgba;
  }

  getWorkingSemanticMask() {
    return this.workingSemanticMask;
  }

  /**
   * Cancel the active stroke, restoring working RGBA and semanticMask back to their exact
   * pre-stroke state.
   */
  cancel() {
    const hadChanges = Boolean(this.dirtyRect);
    this.workingRgba.set(this._initialRgba);
    if (this.workingSemanticMask && this._initialSemanticMask) {
      this.workingSemanticMask.set(this._initialSemanticMask);
    }
    this._offX.fill(0);
    this._offY.fill(0);
    this.dirtyRect = null;
    this.active = false;
    this.cancelled = true;
    return { cancelled: true, hadChanges };
  }

  /**
   * Finalize the stroke and extract minimal dirty-rect before/after patches for atomic
   * 1-step Undo/Redo restoring BOTH RGBA pixels and `semanticMask`.
   */
  finish() {
    this.active = false;
    this.finished = true;
    const dirtyRect = this.getDirtyRect();
    if (!dirtyRect) {
      return {
        changed: false,
        dirtyRect: null,
        workingRgba: this.workingRgba,
        workingSemanticMask: this.workingSemanticMask,
        beforeRgba: null,
        afterRgba: null,
        beforeSemanticMask: null,
        afterSemanticMask: null,
        steps: this.totalSteps,
        pointsCount: this.points.length,
      };
    }

    return {
      changed: true,
      dirtyRect,
      workingRgba: this.workingRgba,
      workingSemanticMask: this.workingSemanticMask,
      beforeRgba: extractRgbaRect(this._initialRgba, this.width, dirtyRect),
      afterRgba: extractRgbaRect(this.workingRgba, this.width, dirtyRect),
      beforeSemanticMask: this._initialSemanticMask
        ? extractSemanticRect(this._initialSemanticMask, this.width, dirtyRect)
        : null,
      afterSemanticMask: this.workingSemanticMask
        ? extractSemanticRect(this.workingSemanticMask, this.width, dirtyRect)
        : null,
      steps: this.totalSteps,
      pointsCount: this.points.length,
    };
  }
}
