/**
 * Per-Layer Semantic Material Mask Buffer & Canonical Mask PNG Codec (Issue #6).
 *
 * Design guarantees:
 * - Each layer owns a Uint16Array(width * height) in exact canvas image pixel coordinates
 *   (0 = unassigned/transparent, 1..65535 = material.maskIndex).
 * - Storing one maskIndex per pixel guarantees all material masks on a layer are strictly
 *   mutually disjoint: painting over a region with another material reassigns only those pixels.
 * - Independent of viewport zoom, pan, CSS layout size, and devicePixelRatio.
 * - Exported material masks match docs/api/spec.md 100%: exact (width, height) 8-bit RGBA PNG
 *   with inside=(255, 255, 255, 255) and outside=(0, 0, 0, 0), raw Base64 (no data: prefix),
 *   strictly separated from `region_mask_png_base64` (lasso generation scope).
 */

import { hsvToRgb } from './paletteStore.js';

function stripPngPrefix(dataUrl) {
  const prefix = 'data:image/png;base64,';
  return dataUrl.startsWith(prefix) ? dataUrl.slice(prefix.length) : dataUrl;
}

function uint8ToBase64(bytes) {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    binary += String.fromCharCode.apply(null, slice);
  }
  return btoa(binary);
}

function base64ToUint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

export class SemanticMaskBuffer {
  constructor(width, height) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new RangeError(`Invalid semantic mask dimensions: ${width} x ${height}`);
    }
    this.width = width;
    this.height = height;
    this.data = new Uint16Array(width * height);
  }

  get(x, y) {
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return 0;
    return this.data[y * this.width + x];
  }

  set(x, y, maskIndex) {
    if (x < 0 || y < 0 || x >= this.width || y >= this.height) return;
    this.data[y * this.width + x] = maskIndex & 0xffff;
  }

  clear() {
    this.data.fill(0);
  }

  hasAnyAssigned() {
    const data = this.data;
    const len = data.length;
    // Align to 32-bit (2-pixel) words for 2x faster scanning of large empty/sparse buffers
    const u32Len = len >>> 1;
    if (u32Len > 0) {
      const u32 = new Uint32Array(data.buffer, data.byteOffset, u32Len);
      for (let i = 0; i < u32Len; i += 1) {
        if (u32[i] !== 0) return true;
      }
    }
    if ((len & 1) !== 0 && data[len - 1] !== 0) {
      return true;
    }
    return false;
  }

  cloneData() {
    return new Uint16Array(this.data);
  }

  restoreData(snapshot) {
    if (!(snapshot instanceof Uint16Array) || snapshot.length !== this.data.length) {
      throw new RangeError('SemanticMaskBuffer snapshot length mismatch.');
    }
    this.data.set(snapshot);
  }

  /**
   * Copy a rectangular patch for dirty-rect undo/redo.
   */
  readRect(rect) {
    const patch = new Uint16Array(rect.width * rect.height);
    for (let row = 0; row < rect.height; row += 1) {
      const srcStart = (rect.y + row) * this.width + rect.x;
      patch.set(this.data.subarray(srcStart, srcStart + rect.width), row * rect.width);
    }
    return patch;
  }

  /**
   * Restore a rectangular patch from undo/redo.
   */
  writeRect(rect, patch) {
    if (!(patch instanceof Uint16Array) || patch.length !== rect.width * rect.height) {
      throw new RangeError('SemanticMaskBuffer patch size mismatch.');
    }
    for (let row = 0; row < rect.height; row += 1) {
      const dstStart = (rect.y + row) * this.width + rect.x;
      this.data.set(patch.subarray(row * rect.width, (row + 1) * rect.width), dstStart);
    }
  }

  /**
   * Assign `maskIndex` to every pixel inside `rect` where the brush stroke footprint has alpha > 0
   * (and, when postCompositeImageData is provided, where the resulting visible pixel also has alpha > 0
   * so faint low-opacity anti-aliased fringe pixels that round to 0 never leave ghost mask tags).
   */
  applyBrushFootprint(rect, strokeImageData, maskIndex, postCompositeImageData = null) {
    const src = strokeImageData.data;
    const comp = postCompositeImageData ? postCompositeImageData.data : null;
    const tag = maskIndex & 0xffff;
    const width = this.width;
    const data = this.data;
    const rectWidth = rect.width;
    const rectHeight = rect.height;
    const rectX = rect.x;
    const rectY = rect.y;

    if (comp) {
      for (let row = 0; row < rectHeight; row += 1) {
        const dstRowOffset = (rectY + row) * width + rectX;
        let aIdx = row * rectWidth * 4 + 3;
        for (let col = 0; col < rectWidth; col += 1) {
          if (src[aIdx] > 0 && comp[aIdx] > 0) {
            data[dstRowOffset + col] = tag;
          }
          aIdx += 4;
        }
      }
    } else {
      for (let row = 0; row < rectHeight; row += 1) {
        const dstRowOffset = (rectY + row) * width + rectX;
        let aIdx = row * rectWidth * 4 + 3;
        for (let col = 0; col < rectWidth; col += 1) {
          if (src[aIdx] > 0) {
            data[dstRowOffset + col] = tag;
          }
          aIdx += 4;
        }
      }
    }
  }

  /**
   * Clear semantic mask pixels inside `rect` wherever the post-erase composite pixel became
   * transparent (alpha === 0), keeping visible shape and semantic mask strictly aligned.
   */
  applyEraseComposite(rect, postCompositeImageData) {
    const src = postCompositeImageData.data;
    const width = this.width;
    const data = this.data;
    const rectWidth = rect.width;
    const rectHeight = rect.height;
    const rectX = rect.x;
    const rectY = rect.y;

    for (let row = 0; row < rectHeight; row += 1) {
      const dstRowOffset = (rectY + row) * width + rectX;
      let aIdx = row * rectWidth * 4 + 3;
      for (let col = 0; col < rectWidth; col += 1) {
        if (src[aIdx] === 0) {
          data[dstRowOffset + col] = 0;
        }
        aIdx += 4;
      }
    }
  }

  /**
   * Return Set of all non-zero maskIndex values currently assigned to at least 1 pixel.
   */
  getPresentMaskIndices() {
    const present = new Set();
    const data = this.data;
    const len = data.length;
    const u32Len = len >>> 1;
    if (u32Len > 0) {
      const u32 = new Uint32Array(data.buffer, data.byteOffset, u32Len);
      for (let i = 0; i < u32Len; i += 1) {
        const val32 = u32[i];
        if (val32 !== 0) {
          const lo = val32 & 0xffff;
          const hi = val32 >>> 16;
          if (lo !== 0) present.add(lo);
          if (hi !== 0) present.add(hi);
        }
      }
    }
    if ((len & 1) !== 0) {
      const v = data[len - 1];
      if (v !== 0) present.add(v);
    }
    return present;
  }

  countPixels(maskIndex) {
    let count = 0;
    for (let i = 0; i < this.data.length; i += 1) {
      if (this.data[i] === maskIndex) count += 1;
    }
    return count;
  }

  /**
   * Build canonical RGBA pixel buffer for a single material mask:
   * inside = (255, 255, 255, 255), outside = (0, 0, 0, 0).
   */
  buildBinaryMaskRgba(maskIndex) {
    const data = this.data;
    const len = data.length;
    const rgba = new Uint8ClampedArray(len * 4);
    // 0xFFFFFFFF in Uint32Array (LE) corresponds to (255, 255, 255, 255) in Uint8ClampedArray
    const rgba32 = new Uint32Array(rgba.buffer);
    const target = maskIndex & 0xffff;

    for (let i = 0; i < len; i += 1) {
      if (data[i] === target) {
        rgba32[i] = 0xffffffff;
      }
    }
    return rgba;
  }

  exportMaterialMaskCanvas(maskIndex, createCanvas) {
    const canvas = createCanvas(this.width, this.height);
    const ctx = canvas.getContext('2d');
    const rgba = this.buildBinaryMaskRgba(maskIndex);
    ctx.putImageData(new ImageData(rgba, this.width, this.height), 0, 0);
    return canvas;
  }

  exportMaterialMaskPngBase64(maskIndex, createCanvas) {
    const canvas = this.exportMaterialMaskCanvas(maskIndex, createCanvas);
    try {
      return stripPngPrefix(canvas.toDataURL('image/png'));
    } finally {
      // A high-resolution render may encode many material masks per layer.
      canvas.width = 0;
    }
  }

  /**
   * Render a display-only diagnostic overlay tinting each distinct maskIndex with a unique
   * distinguishable hue so even two materials sharing the same visible RGB color are visually
   * separable when inspecting semantic masks.
   */
  renderDiagnosticOverlay(canvas, alpha = 115) {
    const ctx = canvas.getContext('2d');
    const data = this.data;
    const len = data.length;
    const rgba = new Uint8ClampedArray(len * 4);
    const rgba32 = new Uint32Array(rgba.buffer);
    const colorCache = new Map();
    const alphaByte = alpha & 0xff;

    for (let i = 0; i < len; i += 1) {
      const idx = data[i];
      if (idx === 0) continue;
      let packed = colorCache.get(idx);
      if (packed === undefined) {
        // Golden-angle hue stepping gives visually distinct overlay tints per material index.
        const hue = ((idx - 1) * 137.508) % 360;
        const rgb = hsvToRgb(hue, 0.85, 0.95);
        // Little-endian RGBA packing: R | (G << 8) | (B << 16) | (A << 24)
        packed = ((rgb.r & 0xff) | ((rgb.g & 0xff) << 8) | ((rgb.b & 0xff) << 16) | (alphaByte << 24)) >>> 0;
        colorCache.set(idx, packed);
      }
      rgba32[i] = packed;
    }
    ctx.putImageData(new ImageData(rgba, this.width, this.height), 0, 0);
    return canvas;
  }

  /**
   * Lossless little-endian Uint16 Base64 encoding for Issue #14 project persistence.
   */
  toBase64() {
    const data = this.data;
    const byteLen = data.byteLength;
    const u8 = new Uint8Array(data.buffer, data.byteOffset, byteLen);

    if (typeof Buffer !== 'undefined') {
      return Buffer.from(u8.buffer, u8.byteOffset, byteLen).toString('base64');
    }
    return uint8ToBase64(u8);
  }

  static fromBase64(b64, width, height) {
    const buf = new SemanticMaskBuffer(width, height);
    if (typeof Buffer !== 'undefined') {
      const nodeBuf = Buffer.from(b64, 'base64');
      const expectedByteLen = width * height * 2;
      if (nodeBuf.length !== expectedByteLen) {
        throw new RangeError(
          `Serialized semantic mask byte length mismatch (expected ${expectedByteLen}, got ${nodeBuf.length}).`
        );
      }
      const u8Dst = new Uint8Array(buf.data.buffer, buf.data.byteOffset, expectedByteLen);
      u8Dst.set(nodeBuf);
      return buf;
    }
    const bytes = base64ToUint8(b64);
    if (bytes.length !== width * height * 2) {
      throw new RangeError(
        `Serialized semantic mask byte length mismatch (expected ${width * height * 2}, got ${bytes.length}).`
      );
    }
    for (let i = 0; i < buf.data.length; i += 1) {
      buf.data[i] = bytes[i * 2] | (bytes[i * 2 + 1] << 8);
    }
    return buf;
  }
}

/**
 * Export an optional lasso/generation-scope canvas as raw Base64 8-bit RGBA PNG,
 * validating exact dimension match with the target layer. Kept strictly separate from
 * `materials[].mask_png_base64`.
 */
export function exportRegionMaskPngBase64(regionMaskCanvas, expectedWidth, expectedHeight) {
  if (!regionMaskCanvas) return null;
  if (regionMaskCanvas.width !== expectedWidth || regionMaskCanvas.height !== expectedHeight) {
    throw new RangeError(
      `Region mask dimensions (${regionMaskCanvas.width}x${regionMaskCanvas.height}) do not match canvas (${expectedWidth}x${expectedHeight}).`
    );
  }
  return stripPngPrefix(regionMaskCanvas.toDataURL('image/png'));
}

/**
 * Reusable adjacent Wood + Metal sample generator for #6 / #11 / #14 handoff & verification.
 * Draws a left wooden handle (x=8..31, y=16..47) adjacent to a right metal ornament
 * (x=32..55, y=16..47) on a 64x64 transparent canvas (matching fixtures/api/ layout).
 * Set `sameColor: true` to test distinguishing two materials painted with identical #8B5A2B.
 */
export function createWoodMetalSample(engine, { sameColor = false, withLassoRegion = false } = {}) {
  engine.newDocument(64, 64);
  const ps = engine.paletteStore;
  ps.setGlobalPrompt('pop dark illustration, clean vector shading, game prop asset');
  ps.setNegativePrompt('photorealistic, blurry, watermark, text, lowres');

  const woodColor = '#8B5A2B';
  const metalColor = sameColor ? '#8B5A2B' : '#B0B8C1';

  ps.updateMaterial('mat_wood', {
    name: 'Wood Handle',
    prompt: 'warm carved cedar wood handle, matte grain, crisp edges',
    color: woodColor,
    paletteColors: ['#8B5A2B', '#C19A6B', '#5C3A1E'],
    opacity: 1.0,
  });
  ps.updateMaterial('mat_metal', {
    name: 'Metal Ornament',
    prompt: 'brushed bronze metal ornament, crisp specular highlights',
    color: metalColor,
    paletteColors: sameColor ? ['#8B5A2B'] : ['#B0B8C1', '#6D7682', '#E6ECF2'],
    opacity: 1.0,
  });

  const layer = engine.layerStore.getActiveLayer();
  const woodMat = ps.getMaterial('mat_wood');
  const metalMat = ps.getMaterial('mat_metal');

  // Paint adjacent wood (x=8..31) and metal (x=32..55), y=16..47 in exact canvas pixels
  const dctx = layer.drawingCtx;
  dctx.clearRect(0, 0, 64, 64);
  dctx.fillStyle = woodMat.color;
  dctx.fillRect(8, 16, 24, 32);
  dctx.fillStyle = metalMat.color;
  dctx.fillRect(32, 16, 24, 32);

  layer.semanticMask.clear();
  for (let y = 16; y < 48; y += 1) {
    for (let x = 8; x < 32; x += 1) layer.semanticMask.set(x, y, woodMat.maskIndex);
    for (let x = 32; x < 56; x += 1) layer.semanticMask.set(x, y, metalMat.maskIndex);
  }
  engine.layerStore.incrementEditRevision(layer.id);
  engine.render();

  let regionMaskCanvas = null;
  if (withLassoRegion) {
    regionMaskCanvas = document.createElement('canvas');
    regionMaskCanvas.width = 64;
    regionMaskCanvas.height = 64;
    const rctx = regionMaskCanvas.getContext('2d');
    rctx.fillStyle = '#FFFFFF';
    rctx.fillRect(32, 16, 24, 32);
  }

  return {
    layerId: layer.id,
    apiPayload: engine.layerStore.exportLayerApiInput(layer.id, { regionMaskCanvas }),
    persistenceSnapshot: engine.exportPaletteAndMasks(),
    regionMaskCanvas,
  };
}
