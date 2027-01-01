/**
 * Photoshop-behavior scanline flood-fill & selection fill engine for AssetInk (Issue #71).
 *
 * Design guarantees:
 * - Pure, non-recursive iterative scanline flood-fill (`Uint8Array` mask + growable `Int32Array`
 *   stack) safe up to 4096x4096 without stack overflow.
 * - Samples boundaries from the active layer's straight-alpha RGBA composite (`committed + drawing`)
 *   so both hand-drawn strokes and committed AI shapes enclose fills cleanly.
 * - Uses Photoshop-accurate premultiplied-RGBA tolerance:
 *     max(|pR1 - pR2|, |pG1 - pG2|, |pB1 - pB2|, |A1 - A2|) <= tolerance  (default 32)
 *   computed in exact integer arithmetic (`|R1*A1 - R2*A2| <= tolerance * 255`).
 * - When filling transparent interiors (`seedA <= tolerance && tolerance > 0`), seals the 1px
 *   inner anti-aliased stroke fringe (`0 < A < 255`) behind the existing stroke (`destination-over`)
 *   so anti-aliased colored strokes never show a 1px semi-transparent halo gap, while stopping
 *   strictly at the stroke body and strictly clipped to `regionMask` when a selection is active.
 */

import { clamp } from './coordinates.js';

export const DEFAULT_FILL_TOLERANCE = 32;
export const MIN_FILL_TOLERANCE = 0;
export const MAX_FILL_TOLERANCE = 255;

/**
 * Clamp a Paint Bucket tolerance value to integer 0..255, preserving 0 cleanly.
 */
export function clampFillTolerance(value, fallback = DEFAULT_FILL_TOLERANCE) {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return clamp(Math.round(num), MIN_FILL_TOLERANCE, MAX_FILL_TOLERANCE);
}

/**
 * Parse a CSS hex color (`#RGB`, `#RRGGBB`, `#RRGGBBAA`) or `rgb(r, g, b)` into `{ r, g, b }`.
 */
export function parseHexColor(colorStr) {
  if (typeof colorStr !== 'string') {
    return { r: 0, g: 0, b: 0 };
  }
  const s = colorStr.trim();
  if (s.startsWith('#')) {
    const hex = s.slice(1);
    if (hex.length === 3 || hex.length === 4) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return { r, g, b };
      }
    } else if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        return { r, g, b };
      }
    }
  }
  const rgbMatch = s.match(/^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i);
  if (rgbMatch) {
    return {
      r: clamp(Number(rgbMatch[1]), 0, 255),
      g: clamp(Number(rgbMatch[2]), 0, 255),
      b: clamp(Number(rgbMatch[3]), 0, 255),
    };
  }
  return { r: 0, g: 0, b: 0 };
}

/**
 * Exact integer premultiplied-RGBA tolerance comparison:
 *   max(|pR1 - pR2|, |pG1 - pG2|, |pB1 - pB2|, |A1 - A2|) <= tol
 */
export function pixelMatchesPremultipliedTolerance(
  data,
  pixelIndex,
  seedPR,
  seedPG,
  seedPB,
  seedA,
  tol,
  tol255
) {
  const p = pixelIndex * 4;
  const a = data[p + 3];
  if (Math.abs(a - seedA) > tol) return false;
  if (Math.abs(data[p] * a - seedPR) > tol255) return false;
  if (Math.abs(data[p + 1] * a - seedPG) > tol255) return false;
  if (Math.abs(data[p + 2] * a - seedPB) > tol255) return false;
  return true;
}

/**
 * Build a 1px anti-aliased fringe mask around `mask` pixels strictly on partial-alpha boundary
 * pixels (`0 < A < 255`) inside `regionMaskData` (if active).
 */
function buildAaFringeMask({
  mask,
  compositeData,
  regionMaskData,
  width,
  height,
  minX,
  minY,
  maxX,
  maxY,
}) {
  const fringe = new Uint8Array(width * height);
  let fringeCount = 0;
  let fMinX = minX;
  let fMinY = minY;
  let fMaxX = maxX;
  let fMaxY = maxY;

  const tryMarkFringe = (nx, ny) => {
    const nIdx = ny * width + nx;
    if (mask[nIdx] || fringe[nIdx]) return;
    if (regionMaskData && regionMaskData[nIdx * 4 + 3] < 128) return;
    const nA = compositeData[nIdx * 4 + 3];
    if (nA > 0 && nA < 255) {
      fringe[nIdx] = 1;
      fringeCount += 1;
      if (nx < fMinX) fMinX = nx;
      if (nx > fMaxX) fMaxX = nx;
      if (ny < fMinY) fMinY = ny;
      if (ny > fMaxY) fMaxY = ny;
    }
  };

  for (let y = minY; y <= maxY; y += 1) {
    const rowOff = y * width;
    for (let x = minX; x <= maxX; x += 1) {
      if (!mask[rowOff + x]) continue;
      if (x > 0) tryMarkFringe(x - 1, y);
      if (x + 1 < width) tryMarkFringe(x + 1, y);
      if (y > 0) tryMarkFringe(x, y - 1);
      if (y + 1 < height) tryMarkFringe(x, y + 1);
    }
  }

  return {
    fringe: fringeCount > 0 ? fringe : null,
    fringeCount,
    minX: fMinX,
    minY: fMinY,
    maxX: fMaxX,
    maxY: fMaxY,
  };
}

// Reusable stack buffer for scanline flood-fill across calls to prevent GC pressure.
let sharedFillStack = new Int32Array(16384);

/**
 * Compute the flood-fill mask for a Paint Bucket click at `(seedX, seedY)`.
 *
 * Photoshop behavior matrix:
 * - Active selection (`regionMaskData` provided):
 *   - Click outside selection -> no-op (`reason: 'outside_selection'`).
 *   - Click inside selection, `contiguous === true` -> 4-connected scanline flood fill matching
 *     the clicked pixel within premultiplied-RGBA `tolerance`, strictly clipped to selection.
 *   - Click inside selection, `contiguous === false` -> fills ALL pixels inside selection
 *     (even across internal lines).
 * - No active selection (`regionMaskData === null`):
 *   - `contiguous === true` -> fills enclosed interior when inside a color loop, full background
 *     when unenclosed/blank, or recolors a contiguous existing colored shape.
 *   - `contiguous === false` -> fills all pixels across the canvas matching the clicked pixel
 *     within premultiplied-RGBA `tolerance`.
 */
export function computeFloodFillMask({
  compositeData,
  width,
  height,
  seedX,
  seedY,
  regionMaskData = null,
  tolerance = DEFAULT_FILL_TOLERANCE,
  contiguous = true,
}) {
  if (!compositeData || !Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'invalid_input' };
  }

  const sx = Math.floor(Number(seedX));
  const sy = Math.floor(Number(seedY));
  if (!Number.isFinite(sx) || !Number.isFinite(sy) || sx < 0 || sy < 0 || sx >= width || sy >= height) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'out_of_bounds' };
  }

  const seedIdx = sy * width + sx;
  if (regionMaskData && regionMaskData[seedIdx * 4 + 3] < 128) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'outside_selection' };
  }

  const tol = clampFillTolerance(tolerance, DEFAULT_FILL_TOLERANCE);
  const tol255 = tol * 255;
  const totalPixels = width * height;
  const mask = new Uint8Array(totalPixels);

  let filledCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  // Non-contiguous inside an active selection fills the ENTIRE selection (even across internal lines).
  if (regionMaskData && !contiguous) {
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * width;
      for (let x = 0; x < width; x += 1) {
        const idx = rowOff + x;
        if (regionMaskData[idx * 4 + 3] >= 128) {
          mask[idx] = 1;
          filledCount += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    const bounds =
      filledCount > 0
        ? { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 }
        : null;
    return { mask: filledCount > 0 ? mask : null, fringe: null, filledCount, fringeCount: 0, bounds, reason: null };
  }

  const seedP = seedIdx * 4;
  const seedA = compositeData[seedP + 3];
  const seedPR = compositeData[seedP] * seedA;
  const seedPG = compositeData[seedP + 1] * seedA;
  const seedPB = compositeData[seedP + 2] * seedA;

  if (!contiguous) {
    // Global non-contiguous match across the canvas (no active selection).
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * width;
      for (let x = 0; x < width; x += 1) {
        const idx = rowOff + x;
        const p = idx << 2;
        const a = compositeData[p + 3];
        if (Math.abs(a - seedA) <= tol &&
            Math.abs(compositeData[p] * a - seedPR) <= tol255 &&
            Math.abs(compositeData[p + 1] * a - seedPG) <= tol255 &&
            Math.abs(compositeData[p + 2] * a - seedPB) <= tol255) {
          mask[idx] = 1;
          filledCount += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
  } else {
    // Fast iterative 4-connected scanline flood-fill with reusable Int32Array stack.
    let stack = sharedFillStack;
    let sp = 0;

    stack[0] = sx;
    stack[1] = sy;
    sp = 2;

    if (regionMaskData) {
      while (sp > 0) {
        const y = stack[--sp];
        let x = stack[--sp];

        const rowOff = y * width;
        let idx = rowOff + x;
        if (mask[idx] || regionMaskData[(idx << 2) + 3] < 128) continue;

        let p = idx << 2;
        let a = compositeData[p + 3];
        if (Math.abs(a - seedA) > tol ||
            Math.abs(compositeData[p] * a - seedPR) > tol255 ||
            Math.abs(compositeData[p + 1] * a - seedPG) > tol255 ||
            Math.abs(compositeData[p + 2] * a - seedPB) > tol255) {
          continue;
        }

        // Scan left
        while (x > 0) {
          const prevIdx = idx - 1;
          if (mask[prevIdx] || regionMaskData[(prevIdx << 2) + 3] < 128) break;
          const prevP = prevIdx << 2;
          const pa = compositeData[prevP + 3];
          if (Math.abs(pa - seedA) > tol ||
              Math.abs(compositeData[prevP] * pa - seedPR) > tol255 ||
              Math.abs(compositeData[prevP + 1] * pa - seedPG) > tol255 ||
              Math.abs(compositeData[prevP + 2] * pa - seedPB) > tol255) {
            break;
          }
          x -= 1;
          idx -= 1;
        }

        let spanAbove = false;
        let spanBelow = false;
        const aboveRow = rowOff - width;
        const belowRow = rowOff + width;

        while (x < width && !mask[idx] && regionMaskData[(idx << 2) + 3] >= 128) {
          p = idx << 2;
          a = compositeData[p + 3];
          if (Math.abs(a - seedA) > tol ||
              Math.abs(compositeData[p] * a - seedPR) > tol255 ||
              Math.abs(compositeData[p + 1] * a - seedPG) > tol255 ||
              Math.abs(compositeData[p + 2] * a - seedPB) > tol255) {
            break;
          }

          mask[idx] = 1;
          filledCount += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          if (y > 0) {
            const abIdx = aboveRow + x;
            let mAbove = false;
            if (!mask[abIdx] && regionMaskData[(abIdx << 2) + 3] >= 128) {
              const abP = abIdx << 2;
              const abA = compositeData[abP + 3];
              mAbove = (Math.abs(abA - seedA) <= tol &&
                        Math.abs(compositeData[abP] * abA - seedPR) <= tol255 &&
                        Math.abs(compositeData[abP + 1] * abA - seedPG) <= tol255 &&
                        Math.abs(compositeData[abP + 2] * abA - seedPB) <= tol255);
            }
            if (!spanAbove && mAbove) {
              if (sp + 2 > stack.length) {
                const next = new Int32Array(stack.length * 2);
                next.set(stack);
                stack = next;
                sharedFillStack = stack;
              }
              stack[sp++] = x;
              stack[sp++] = y - 1;
              spanAbove = true;
            } else if (spanAbove && !mAbove) {
              spanAbove = false;
            }
          }

          if (y + 1 < height) {
            const blIdx = belowRow + x;
            let mBelow = false;
            if (!mask[blIdx] && regionMaskData[(blIdx << 2) + 3] >= 128) {
              const blP = blIdx << 2;
              const blA = compositeData[blP + 3];
              mBelow = (Math.abs(blA - seedA) <= tol &&
                        Math.abs(compositeData[blP] * blA - seedPR) <= tol255 &&
                        Math.abs(compositeData[blP + 1] * blA - seedPG) <= tol255 &&
                        Math.abs(compositeData[blP + 2] * blA - seedPB) <= tol255);
            }
            if (!spanBelow && mBelow) {
              if (sp + 2 > stack.length) {
                const next = new Int32Array(stack.length * 2);
                next.set(stack);
                stack = next;
                sharedFillStack = stack;
              }
              stack[sp++] = x;
              stack[sp++] = y + 1;
              spanBelow = true;
            } else if (spanBelow && !mBelow) {
              spanBelow = false;
            }
          }

          x += 1;
          idx += 1;
        }
      }
    } else {
      while (sp > 0) {
        const y = stack[--sp];
        let x = stack[--sp];

        const rowOff = y * width;
        let idx = rowOff + x;
        if (mask[idx]) continue;

        let p = idx << 2;
        let a = compositeData[p + 3];
        if (Math.abs(a - seedA) > tol ||
            Math.abs(compositeData[p] * a - seedPR) > tol255 ||
            Math.abs(compositeData[p + 1] * a - seedPG) > tol255 ||
            Math.abs(compositeData[p + 2] * a - seedPB) > tol255) {
          continue;
        }

        // Scan left
        while (x > 0 && !mask[idx - 1]) {
          const prevP = (idx - 1) << 2;
          const pa = compositeData[prevP + 3];
          if (Math.abs(pa - seedA) > tol ||
              Math.abs(compositeData[prevP] * pa - seedPR) > tol255 ||
              Math.abs(compositeData[prevP + 1] * pa - seedPG) > tol255 ||
              Math.abs(compositeData[prevP + 2] * pa - seedPB) > tol255) {
            break;
          }
          x -= 1;
          idx -= 1;
        }

        let spanAbove = false;
        let spanBelow = false;
        const aboveRow = rowOff - width;
        const belowRow = rowOff + width;

        while (x < width && !mask[idx]) {
          p = idx << 2;
          a = compositeData[p + 3];
          if (Math.abs(a - seedA) > tol ||
              Math.abs(compositeData[p] * a - seedPR) > tol255 ||
              Math.abs(compositeData[p + 1] * a - seedPG) > tol255 ||
              Math.abs(compositeData[p + 2] * a - seedPB) > tol255) {
            break;
          }

          mask[idx] = 1;
          filledCount += 1;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;

          if (y > 0) {
            const abIdx = aboveRow + x;
            let mAbove = false;
            if (!mask[abIdx]) {
              const abP = abIdx << 2;
              const abA = compositeData[abP + 3];
              mAbove = (Math.abs(abA - seedA) <= tol &&
                        Math.abs(compositeData[abP] * abA - seedPR) <= tol255 &&
                        Math.abs(compositeData[abP + 1] * abA - seedPG) <= tol255 &&
                        Math.abs(compositeData[abP + 2] * abA - seedPB) <= tol255);
            }
            if (!spanAbove && mAbove) {
              if (sp + 2 > stack.length) {
                const next = new Int32Array(stack.length * 2);
                next.set(stack);
                stack = next;
                sharedFillStack = stack;
              }
              stack[sp++] = x;
              stack[sp++] = y - 1;
              spanAbove = true;
            } else if (spanAbove && !mAbove) {
              spanAbove = false;
            }
          }

          if (y + 1 < height) {
            const blIdx = belowRow + x;
            let mBelow = false;
            if (!mask[blIdx]) {
              const blP = blIdx << 2;
              const blA = compositeData[blP + 3];
              mBelow = (Math.abs(blA - seedA) <= tol &&
                        Math.abs(compositeData[blP] * blA - seedPR) <= tol255 &&
                        Math.abs(compositeData[blP + 1] * blA - seedPG) <= tol255 &&
                        Math.abs(compositeData[blP + 2] * blA - seedPB) <= tol255);
            }
            if (!spanBelow && mBelow) {
              if (sp + 2 > stack.length) {
                const next = new Int32Array(stack.length * 2);
                next.set(stack);
                stack = next;
                sharedFillStack = stack;
              }
              stack[sp++] = x;
              stack[sp++] = y + 1;
              spanBelow = true;
            } else if (spanBelow && !mBelow) {
              spanBelow = false;
            }
          }

          x += 1;
          idx += 1;
        }
      }
    }
  }

  if (filledCount === 0) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'no_match' };
  }

  let fringe = null;
  let fringeCount = 0;
  // When filling a transparent region with tolerance > 0, seal 1px inner AA stroke fringes
  // behind the existing stroke so anti-aliased outlines have zero 1px transparent halo gap.
  if (seedA <= tol && tol > 0) {
    const fringeRes = buildAaFringeMask({
      mask,
      compositeData,
      regionMaskData,
      width,
      height,
      minX,
      minY,
      maxX,
      maxY,
    });
    fringe = fringeRes.fringe;
    fringeCount = fringeRes.fringeCount;
    minX = fringeRes.minX;
    minY = fringeRes.minY;
    maxX = fringeRes.maxX;
    maxY = fringeRes.maxY;
  }

  return {
    mask,
    fringe,
    filledCount,
    fringeCount,
    bounds: { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 },
    reason: null,
  };
}

/**
 * Compute a fill mask covering the entire active selection (`regionMaskData`) or the entire
 * canvas when no selection is active (used by Photoshop's Alt+Backspace / Option+Delete shortcut).
 */
export function computeSelectionFillMask({ width, height, regionMaskData = null }) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'invalid_input' };
  }

  const totalPixels = width * height;
  const mask = new Uint8Array(totalPixels);

  if (!regionMaskData) {
    mask.fill(1);
    return {
      mask,
      fringe: null,
      filledCount: totalPixels,
      fringeCount: 0,
      bounds: { x: 0, y: 0, width, height },
      reason: null,
    };
  }

  let filledCount = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * width;
    for (let x = 0; x < width; x += 1) {
      const idx = rowOff + x;
      if (regionMaskData[idx * 4 + 3] >= 128) {
        mask[idx] = 1;
        filledCount += 1;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (filledCount === 0) {
    return { mask: null, fringe: null, filledCount: 0, fringeCount: 0, bounds: null, reason: 'empty_selection' };
  }

  return {
    mask,
    fringe: null,
    filledCount,
    fringeCount: 0,
    bounds: { x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1 },
    reason: null,
  };
}

/**
 * Composite a computed fill mask (and optional 1px AA fringe mask) in-place onto a dirty-rect
 * `drawingData` buffer (`bounds.width * bounds.height * 4`) using straight-alpha `source-over`
 * (and `destination-over` on 1px AA fringe pixels), while tagging `semanticMask` atomically.
 */
export function applyFillToLayerData({
  drawingData,
  committedData = null,
  mask,
  fringe = null,
  bounds,
  width,
  colorRgb,
  opacity = 1.0,
  semanticMask = null,
  maskIndex = 0,
}) {
  const fR = clamp(Math.round(colorRgb.r), 0, 255);
  const fG = clamp(Math.round(colorRgb.g), 0, 255);
  const fB = clamp(Math.round(colorRgb.b), 0, 255);
  const srcA = clamp(Number(opacity), 0.01, 1.0);
  const tag = maskIndex & 0xffff;

  let drawingChanged = false;
  let maskChanged = false;

  const bw = bounds.width;
  const bh = bounds.height;
  const bx = bounds.x;
  const by = bounds.y;

  for (let row = 0; row < bh; row += 1) {
    const fullRow = (by + row) * width + bx;
    const rectRow = row * bw;

    for (let col = 0; col < bw; col += 1) {
      const fullIdx = fullRow + col;
      const isMain = Boolean(mask && mask[fullIdx]);
      const isFringe = !isMain && Boolean(fringe && fringe[fullIdx]);
      if (!isMain && !isFringe) continue;

      const p = (rectRow + col) * 4;
      const prevR = drawingData[p];
      const prevG = drawingData[p + 1];
      const prevB = drawingData[p + 2];
      const prevA = drawingData[p + 3];

      let nextR = prevR;
      let nextG = prevG;
      let nextB = prevB;
      let nextA = prevA;

      if (isMain) {
        // Normal straight-alpha source-over blend onto drawingCanvas
        if (srcA >= 0.9999) {
          nextR = fR;
          nextG = fG;
          nextB = fB;
          nextA = 255;
        } else {
          const dstA = prevA / 255;
          const outA = srcA + dstA * (1 - srcA);
          if (outA > 0) {
            const invOut = 1 / outA;
            const dstWeight = dstA * (1 - srcA);
            nextR = Math.round((fR * srcA + prevR * dstWeight) * invOut);
            nextG = Math.round((fG * srcA + prevG * dstWeight) * invOut);
            nextB = Math.round((fB * srcA + prevB * dstWeight) * invOut);
            nextA = Math.round(outA * 255);
          }
        }

        if (semanticMask && tag > 0 && nextA > 0) {
          if (semanticMask.data[fullIdx] !== tag) {
            semanticMask.data[fullIdx] = tag;
            maskChanged = true;
          }
        }
      } else if (isFringe) {
        // Seal 1px inner anti-aliased stroke fringe BEHIND the existing stroke (destination-over)
        const commA = committedData ? committedData[p + 3] : 0;
        if (prevA > 0) {
          const dA = prevA / 255;
          const fillWeight = srcA * (1 - dA);
          const outA = dA + fillWeight;
          if (outA > 0) {
            const invOut = 1 / outA;
            nextR = Math.round((prevR * dA + fR * fillWeight) * invOut);
            nextG = Math.round((prevG * dA + fG * fillWeight) * invOut);
            nextB = Math.round((prevB * dA + fB * fillWeight) * invOut);
            nextA = Math.round(outA * 255);
          }
        } else if (commA > 0) {
          const cA = commA / 255;
          if (srcA >= 0.9999) {
            nextR = Math.round(committedData[p] * cA + fR * (1 - cA));
            nextG = Math.round(committedData[p + 1] * cA + fG * (1 - cA));
            nextB = Math.round(committedData[p + 2] * cA + fB * (1 - cA));
            nextA = 255;
          } else {
            nextR = fR;
            nextG = fG;
            nextB = fB;
            nextA = Math.round(srcA * (1 - cA) * 255);
          }
        }

        if (semanticMask && tag > 0 && nextA > 0 && semanticMask.data[fullIdx] === 0) {
          semanticMask.data[fullIdx] = tag;
          maskChanged = true;
        }
      }

      if (nextR !== prevR || nextG !== prevG || nextB !== prevB || nextA !== prevA) {
        drawingData[p] = nextR;
        drawingData[p + 1] = nextG;
        drawingData[p + 2] = nextB;
        drawingData[p + 3] = nextA;
        drawingChanged = true;
      }
    }
  }

  return {
    drawingChanged,
    maskChanged,
    changed: drawingChanged || maskChanged,
  };
}
