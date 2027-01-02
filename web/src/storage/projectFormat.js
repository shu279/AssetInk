/**
 * Lossless Project Format, Schema Validation, and PNG Integrity Checker (Issue #14).
 *
 * Guarantees:
 * - Saves ONLY persistent authoring data:
 *   canvas dimensions, active layer ID, monotonic layer sequence, all layers in exact
 *   bottom-to-top z-order (separate 8-bit straight-alpha RGBA PNGs for drawingCanvas and
 *   committedCanvas + lossless Uint16 per-layer semantic mask), active lasso region mask PNG,
 *   object palette (immutable id + maskIndex, name, prompt, color, palette_colors, palette_opacities, opacity),
 *   global/negative prompts, optional reference image (image_png_base64, mode, weight),
 *   and non-secret editor/generation UI settings.
 * - NEVER saves display-only previewCanvas, unconfirmed manual-finish candidates,
 *   in-flight request IDs, active jobs, timing/error logs, server URLs, or auth secrets.
 * - Strictly validates JSON syntax, format, schema_version, dimensions, layer limits,
 *   Base64, PNG signature/IHDR/IDAT/IEND/CRC32, and decoded image dimensions BEFORE
 *   any mutation of the live canvas occurs.
 */

import { validateCanvasDimensions, MIN_CANVAS_SIZE, MAX_CANVAS_SIZE } from '../canvas/coordinates.js';
import { MAX_LAYERS, stripPngDataUrlPrefix, decodePngBase64 } from '../canvas/layerStore.js';
import { MAX_MATERIALS, normalizeHexColor } from '../canvas/paletteStore.js';
import {
  DEFAULT_MATERIAL_REFERENCE_MODE,
  DEFAULT_MATERIAL_REFERENCE_WEIGHT,
  VALID_MATERIAL_REFERENCE_MODES,
  inspectMaterialReferencePngBase64,
} from '../canvas/materialReferenceHelper.js';
import { SemanticMaskBuffer } from '../canvas/semanticMask.js';
import {
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
  VALID_CROP_DETAIL_MODES,
  DEFAULT_CROP_DETAIL_MODE,
  VALID_SYNTHESIS_MODES,
  DEFAULT_SYNTHESIS_MODE,
} from '../editor/generationSettingsStore.js';

export const PROJECT_FORMAT = 'assetink-project';
export const PROJECT_SCHEMA_VERSION = 1;
export const SUPPORTED_PROJECT_SCHEMA_VERSIONS = Object.freeze(new Set([1, 2]));
export const PROJECT_FILE_EXTENSION = '.assetink.json';
export const MAX_PROJECT_BYTES = 128 * 1024 * 1024;
export const MAX_REFERENCE_IMAGE_SIZE = 4096;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const BASE64_PATTERN = /^[A-Za-z0-9+/]+={0,2}$/;
const BASE64_BODY_PATTERN = /^[A-Za-z0-9+/]+$/;
const HEX_COLOR_PATTERN = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$/;
const VALID_PNG_BIT_DEPTHS = new Set([1, 2, 4, 8, 16]);
const VALID_PNG_COLOR_TYPES = new Set([0, 2, 3, 4, 6]);

export const FORBIDDEN_PROJECT_KEYS = Object.freeze(
  new Set([
    'previewCanvas',
    'preview_canvas',
    'preview_png_base64',
    'previewPngBase64',
    'lastPreview',
    'last_preview',
    'candidate',
    'candidateCanvas',
    'candidate_png_base64',
    'activeJobs',
    'active_jobs',
    'activeRequest',
    'active_request',
    'requestId',
    'request_id',
    'lastError',
    'last_error',
    'timings',
    'serverUrl',
    'server_url',
    'servers',
    'selectedServerId',
    'selected_server_id',
    'authToken',
    'auth_token',
    'token',
    'secret',
    'password',
    'apiKey',
    'api_key',
    'credentials',
    'authorization',
  ])
);

export class ProjectValidationError extends Error {
  constructor(code, message, details = null) {
    super(message);
    this.name = 'ProjectValidationError';
    this.code = code;
    this.details = details;
  }
}

// Precomputed standard IEEE 802.3 CRC32 table for PNG chunk integrity validation.
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function computeCrc32(bytes, start, length) {
  let crc = 0xffffffff;
  let i = start;
  const end = start + length;
  const unrolledEnd = start + (length & ~7);
  for (; i < unrolledEnd; i += 8) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 1]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 2]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 3]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 4]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 5]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 6]) & 0xff] ^ (crc >>> 8);
    crc = CRC32_TABLE[(crc ^ bytes[i + 7]) & 0xff] ^ (crc >>> 8);
  }
  for (; i < end; i += 1) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function readUint32BE(bytes, offset) {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Strictly verify raw standard Base64 characters without O(N) regex backtracking on large payloads.
 */
function isStrictBase64String(b64) {
  const len = b64.length;
  if (len === 0 || (len & 3) !== 0) return false;
  if (len <= 4096) return BASE64_PATTERN.test(b64);
  const chunk = 65536;
  const mainEnd = len - 4;
  for (let i = 0; i < mainEnd; i += chunk) {
    const end = Math.min(i + chunk, mainEnd);
    if (!BASE64_BODY_PATTERN.test(b64.slice(i, end))) return false;
  }
  return /^[A-Za-z0-9+/]+={0,2}$/.test(b64.slice(mainEnd));
}

/**
 * Strictly decode a raw standard Base64 string (no data: URI prefix, no whitespace) into bytes.
 */
export function decodeStrictBase64ToBytes(b64, fieldLabel = 'Base64') {
  if (typeof b64 !== 'string' || b64.length === 0) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} data is empty or not a string.`
    );
  }
  if (b64.startsWith('data:')) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} must be raw Base64, not a data: URI.`
    );
  }
  if (!isStrictBase64String(b64)) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} Base64 data is corrupted.`
    );
  }

  // Fast path: use Node.js Buffer when available to avoid per-byte JS string allocation loops.
  if (typeof Buffer !== 'undefined') {
    try {
      const buf = Buffer.from(b64, 'base64');
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
    } catch {
      throw new ProjectValidationError(
        'INVALID_BASE64',
        `Failed to decode Base64 for ${fieldLabel}.`
      );
    }
  }

  let bin;
  try {
    bin = atob(b64);
  } catch {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `Failed to decode Base64 for ${fieldLabel}.`
    );
  }

  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

/**
 * High-performance encoding of a Uint16Array semantic mask buffer to standard Base64 string.
 * Avoids O(N^2) string concatenation and unnecessary intermediate object allocation.
 */
export function encodeSemanticMaskBufferToBase64(semanticMask) {
  if (!semanticMask || !(semanticMask.data instanceof Uint16Array)) {
    return '';
  }
  const u16 = semanticMask.data;
  const byteLen = u16.byteLength;
  const u8 = new Uint8Array(u16.buffer, u16.byteOffset, byteLen);

  if (typeof Buffer !== 'undefined') {
    return Buffer.from(u8.buffer, u8.byteOffset, byteLen).toString('base64');
  }

  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < byteLen; i += chunkSize) {
    const chunk = u8.subarray(i, Math.min(i + chunkSize, byteLen));
    binary += String.fromCharCode.apply(null, chunk);
  }
  return btoa(binary);
}

/**
 * Lossless Run-Length Encoding (RLE) for Uint16 semantic mask buffers.
 * Format: 4-byte magic ('ARLE') + 2-byte version (1) + sequence of [value: uint16 LE, count: uint32 LE].
 */
export function encodeSemanticMaskRle(data) {
  if (!(data instanceof Uint16Array) || data.length === 0) {
    throw new RangeError('encodeSemanticMaskRle requires a non-empty Uint16Array.');
  }
  let runCount = 1;
  for (let i = 1; i < data.length; i += 1) {
    if (data[i] !== data[i - 1]) runCount += 1;
  }

  const bytes = new Uint8Array(6 + runCount * 6);
  bytes[0] = 0x41; // 'A'
  bytes[1] = 0x52; // 'R'
  bytes[2] = 0x4c; // 'L'
  bytes[3] = 0x45; // 'E'
  bytes[4] = 1;
  bytes[5] = 0;

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let off = 6;
  let curVal = data[0];
  let curCount = 1;

  for (let i = 1; i < data.length; i += 1) {
    if (data[i] === curVal) {
      curCount += 1;
    } else {
      view.setUint16(off, curVal, true);
      view.setUint32(off + 2, curCount, true);
      off += 6;
      curVal = data[i];
      curCount = 1;
    }
  }
  view.setUint16(off, curVal, true);
  view.setUint32(off + 2, curCount, true);
  return bytes;
}

/**
 * Decode RLE bytes into a Uint16Array of exact width * height elements.
 * Returns null if the byte buffer is not in valid ARLE format.
 */
export function decodeSemanticMaskRle(bytes, width, height) {
  if (
    !bytes ||
    bytes.length < 6 ||
    bytes[0] !== 0x41 ||
    bytes[1] !== 0x52 ||
    bytes[2] !== 0x4c ||
    bytes[3] !== 0x45
  ) {
    return null;
  }
  const expected = width * height;
  const out = new Uint16Array(expected);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pixelIdx = 0;
  let off = 6;
  while (off + 6 <= bytes.length) {
    const val = view.getUint16(off, true);
    const count = view.getUint32(off + 2, true);
    off += 6;
    if (pixelIdx + count > expected) {
      throw new ProjectValidationError(
        'CORRUPT_SEMANTIC_MASK',
        'Semantic mask RLE stream exceeds canvas pixel count.'
      );
    }
    if (val !== 0) {
      out.fill(val, pixelIdx, pixelIdx + count);
    }
    pixelIdx += count;
  }
  if (pixelIdx !== expected) {
    throw new ProjectValidationError(
      'CORRUPT_SEMANTIC_MASK',
      `Semantic mask RLE stream length (${pixelIdx} pixels) does not match canvas size (${expected} pixels).`
    );
  }
  return out;
}

/**
 * Synchronously validate raw Base64 PNG signature, chunk structure, CRC32 checksums,
 * IHDR dimensions, and IEND termination before browser image decode or canvas mutation.
 */
export function inspectPngBase64(
  b64,
  {
    expectedWidth = null,
    expectedHeight = null,
    minSize = 1,
    maxSize = MAX_CANVAS_SIZE,
    fieldLabel = 'PNG image',
  } = {}
) {
  const bytes = decodeStrictBase64ToBytes(b64, fieldLabel);

  if (bytes.length < 45) {
    throw new ProjectValidationError(
      'CORRUPT_PNG',
      `${fieldLabel} PNG data is truncated or too short.`
    );
  }

  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} has an invalid PNG header signature.`
      );
    }
  }

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let hasIhdr = false;
  let hasIdat = false;
  let hasIend = false;

  while (offset < bytes.length) {
    if (offset + 12 > bytes.length) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} PNG chunk structure is truncated.`
      );
    }

    const chunkLen = readUint32BE(bytes, offset);
    if (chunkLen > 0x7fffffff || offset + 12 + chunkLen > bytes.length) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} has an invalid PNG chunk length or truncated file.`
      );
    }

    const type = String.fromCharCode(
      bytes[offset + 4],
      bytes[offset + 5],
      bytes[offset + 6],
      bytes[offset + 7]
    );
    const expectedCrc = readUint32BE(bytes, offset + 8 + chunkLen);
    const actualCrc = computeCrc32(bytes, offset + 4, 4 + chunkLen);
    if (actualCrc !== expectedCrc) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} PNG chunk (${type}) checksum mismatch (corrupted data).`
      );
    }

    if (!hasIhdr) {
      if (type !== 'IHDR' || chunkLen !== 13) {
        throw new ProjectValidationError(
          'CORRUPT_PNG',
          `${fieldLabel} first chunk is not a valid IHDR.`
        );
      }
      width = readUint32BE(bytes, offset + 8);
      height = readUint32BE(bytes, offset + 12);
      bitDepth = bytes[offset + 16];
      colorType = bytes[offset + 17];
      const compression = bytes[offset + 18];
      const filter = bytes[offset + 19];
      const interlace = bytes[offset + 20];

      if (
        width < minSize ||
        height < minSize ||
        width > maxSize ||
        height > maxSize ||
        !VALID_PNG_BIT_DEPTHS.has(bitDepth) ||
        !VALID_PNG_COLOR_TYPES.has(colorType) ||
        compression !== 0 ||
        filter !== 0 ||
        (interlace !== 0 && interlace !== 1)
      ) {
        throw new ProjectValidationError(
          'CORRUPT_PNG',
          `${fieldLabel} has invalid PNG metadata (IHDR: ${width}×${height}).`
        );
      }
      hasIhdr = true;
    } else if (type === 'IDAT') {
      hasIdat = true;
    } else if (type === 'IEND') {
      if (chunkLen !== 0) {
        throw new ProjectValidationError(
          'CORRUPT_PNG',
          `${fieldLabel} IEND chunk is corrupted.`
        );
      }
      hasIend = true;
      offset += 12 + chunkLen;
      break;
    }

    offset += 12 + chunkLen;
  }

  if (!hasIhdr || !hasIdat || !hasIend) {
    throw new ProjectValidationError(
      'CORRUPT_PNG',
      `${fieldLabel} PNG is missing required image chunks (IDAT/IEND).`
    );
  }
  if (offset !== bytes.length) {
    throw new ProjectValidationError(
      'CORRUPT_PNG',
      `${fieldLabel} PNG has unexpected trailing bytes after IEND.`
    );
  }

  if (expectedWidth !== null && expectedHeight !== null) {
    if (width !== expectedWidth || height !== expectedHeight) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `${fieldLabel} dimensions (${width}×${height}) do not match canvas dimensions (${expectedWidth}×${expectedHeight}).`,
        { expectedWidth, expectedHeight, actualWidth: width, actualHeight: height }
      );
    }
  }

  return { width, height, bitDepth, colorType, byteLength: bytes.length };
}

function encodeCanvasPngBase64(canvas) {
  return stripPngDataUrlPrefix(canvas.toDataURL('image/png'));
}

function parseLayerNumericId(layerId) {
  const m = /^layer_(\d+)$/.exec(String(layerId || ''));
  return m ? parseInt(m[1], 10) : 0;
}

/**
 * Recursively verify that a serialized project object contains NO forbidden transient
 * or secret keys (previews, candidates, request IDs, server URLs, auth tokens).
 */
export function assertProjectContainsNoSecretsOrTransient(projectObj) {
  const found = [];
  const visit = (node, path) => {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
      for (let i = 0; i < node.length; i += 1) {
        visit(node[i], `${path}[${i}]`);
      }
      return;
    }
    for (const key of Object.keys(node)) {
      const nextPath = path ? `${path}.${key}` : key;
      if (FORBIDDEN_PROJECT_KEYS.has(key)) {
        found.push(nextPath);
      }
      visit(node[key], nextPath);
    }
  };
  visit(projectObj, '');
  if (found.length > 0) {
    throw new Error(`Project contains forbidden transient/secret keys: ${found.join(', ')}`);
  }
  return true;
}

/**
 * Serialize the live AssetInk application state into a lossless, secret-free,
 * versioned project bundle (`format: "assetink-project"`, `schema_version: 1`).
 *
 * Strictly excludes:
 * - layer.previewCanvas / connectionManager.lastPreview
 * - manualFinish.candidate / manualFinish.activeRequest
 * - in-flight jobs, request IDs, error banners, timing telemetry
 * - server URLs, credentials, tokens, localStorage state
 */
export function serializeProject(app, { savedAt = null } = {}) {
  if (!app || !app.engine || !app.layerStore || !app.paletteStore) {
    throw new Error('serializeProject requires an initialized AssetInk app instance.');
  }

  const engine = app.engine;
  const layerStore = app.layerStore;

  // Finish any in-progress stroke before snapshotting so no live stroke is lost.
  if (typeof engine.interruptActiveStroke === 'function') {
    engine.interruptActiveStroke('project-save');
  }

  const paletteAndMasks = engine.exportPaletteAndMasks();
  const maskByLayerId = new Map();
  if (Array.isArray(paletteAndMasks.layerMasks)) {
    for (const entry of paletteAndMasks.layerMasks) {
      maskByLayerId.set(entry.layerId, entry.maskBase64);
    }
  }

  const rawPalette = paletteAndMasks.palette;
  const layers = layerStore.getLayers().map((layer) => ({
    layer_id: layer.id,
    name: layer.name,
    visible: Boolean(layer.visible),
    opacity: Number.isFinite(layer.opacity) ? layer.opacity : 1.0,
    auto_preview_enabled: Boolean(layer.autoPreviewEnabled),
    edit_revision: Number.isInteger(layer.editRevision) && layer.editRevision >= 0 ? layer.editRevision : 0,
    drawing_png_base64: encodeCanvasPngBase64(layer.drawingCanvas),
    committed_png_base64: encodeCanvasPngBase64(layer.committedCanvas),
    semantic_mask_u16_base64:
      maskByLayerId.get(layer.id) ||
      encodeSemanticMaskBufferToBase64(layer.semanticMask) ||
      layer.semanticMask.toBase64(),
  }));

  let maxLayerSeq = Number.isInteger(layerStore._layerSeq) ? layerStore._layerSeq : layers.length;
  for (const l of layers) {
    const seqNum = parseLayerNumericId(l.layer_id);
    if (seqNum > maxLayerSeq) maxLayerSeq = seqNum;
  }

  const regionMaskPngBase64 =
    app.lassoTool && typeof app.lassoTool.exportRegionMaskPngBase64 === 'function'
      ? app.lassoTool.exportRegionMaskPngBase64()
      : null;

  const refImg =
    rawPalette.referenceImage && rawPalette.referenceImage.image_png_base64
      ? {
          image_png_base64: String(rawPalette.referenceImage.image_png_base64),
          mode: String(rawPalette.referenceImage.mode || 'style'),
          weight: Number(rawPalette.referenceImage.weight ?? 0.6),
        }
      : null;

  const materials = rawPalette.materials.map((m) => {
    const colors = Array.isArray(m.paletteColors) ? m.paletteColors.slice() : [m.color];
    const opacities =
      Array.isArray(m.paletteOpacities) && m.paletteOpacities.length === colors.length
        ? m.paletteOpacities.slice()
        : colors.map(() => m.opacity);
    return {
      id: m.id,
      maskIndex: m.maskIndex,
      name: m.name,
      prompt: m.prompt,
      color: m.color,
      palette_colors: colors,
      palette_opacities: opacities,
      opacity: m.opacity,
    };
  });

  const materialIdSet = new Set(materials.map((m) => m.id));
  const rawMatRefsById =
    rawPalette.materialReferences &&
    isPlainObject(rawPalette.materialReferences.byMaterialId)
      ? rawPalette.materialReferences.byMaterialId
      : null;
  const serializedMatRefsById = {};
  if (rawMatRefsById) {
    for (const id of Object.keys(rawMatRefsById).sort()) {
      if (!materialIdSet.has(id)) continue;
      const entry = rawMatRefsById[id];
      if (entry && typeof entry.image_png_base64 === 'string' && entry.image_png_base64) {
        serializedMatRefsById[id] = {
          image_png_base64: String(entry.image_png_base64),
          mode: String(entry.mode || DEFAULT_MATERIAL_REFERENCE_MODE),
          weight: Number(entry.weight ?? DEFAULT_MATERIAL_REFERENCE_WEIGHT),
        };
      }
    }
  }
  const serializedMaterialReferences =
    Object.keys(serializedMatRefsById).length > 0
      ? { version: 1, byMaterialId: serializedMatRefsById }
      : null;

  const manualFinishScope =
    app.manualFinish && typeof app.manualFinish.getState === 'function'
      ? app.manualFinish.getState().scope
      : 'whole';

  const autoPreviewIntervalMs =
    app.autoPreview && Number.isFinite(app.autoPreview.intervalMs)
      ? app.autoPreview.intervalMs
      : 5000;

  const generationStrength =
    app.generationSettings && typeof app.generationSettings.getStrengthOverride === 'function'
      ? app.generationSettings.getStrengthOverride()
      : null;

  const rawInteriorAlphaMode =
    app.generationSettings && typeof app.generationSettings.getInteriorAlphaMode === 'function'
      ? app.generationSettings.getInteriorAlphaMode()
      : DEFAULT_INTERIOR_ALPHA_MODE;
  const interiorAlphaMode = VALID_INTERIOR_ALPHA_MODES.includes(rawInteriorAlphaMode)
    ? rawInteriorAlphaMode
    : DEFAULT_INTERIOR_ALPHA_MODE;

  const rawCropDetailMode =
    app.generationSettings && typeof app.generationSettings.getCropDetailMode === 'function'
      ? app.generationSettings.getCropDetailMode()
      : DEFAULT_CROP_DETAIL_MODE;
  const cropDetailMode = VALID_CROP_DETAIL_MODES.includes(rawCropDetailMode)
    ? rawCropDetailMode
    : DEFAULT_CROP_DETAIL_MODE;

  const rawSynthesisMode =
    app.generationSettings && typeof app.generationSettings.getSynthesisMode === 'function'
      ? app.generationSettings.getSynthesisMode()
      : DEFAULT_SYNTHESIS_MODE;
  const synthesisMode = VALID_SYNTHESIS_MODES.includes(rawSynthesisMode)
    ? rawSynthesisMode
    : DEFAULT_SYNTHESIS_MODE;

  const project = {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: savedAt || new Date().toISOString(),
    canvas: {
      width: layerStore.width,
      height: layerStore.height,
    },
    active_layer_id: layerStore.activeLayerId,
    layer_seq: maxLayerSeq,
    layers,
    region_mask_png_base64: regionMaskPngBase64 || null,
    palette: {
      version: 1,
      idSeq: Number.isInteger(rawPalette.idSeq) ? rawPalette.idSeq : materials.length,
      maskIndexSeq: Number.isInteger(rawPalette.maskIndexSeq)
        ? rawPalette.maskIndexSeq
        : materials.reduce((acc, m) => Math.max(acc, m.maskIndex), 0),
      globalPrompt: String(rawPalette.globalPrompt ?? ''),
      negativePrompt: String(rawPalette.negativePrompt ?? ''),
      referenceImage: refImg,
      activeMaterialId: rawPalette.activeMaterialId || (materials[0] ? materials[0].id : null),
      materials,
      ...(serializedMaterialReferences ? { materialReferences: serializedMaterialReferences } : {}),
    },
    settings: {
      manual_finish_scope: manualFinishScope === 'lasso' ? 'lasso' : 'whole',
      auto_preview_interval_ms: autoPreviewIntervalMs,
      generation_strength: generationStrength,
      interior_alpha_mode: interiorAlphaMode,
      crop_detail_mode: cropDetailMode,
      synthesis_mode: synthesisMode,
      show_previews: Boolean(engine.showPreviews),
      show_semantic_overlay: Boolean(engine.showSemanticOverlay),
      brush: {
        size: Number(engine.brushSize),
        opacity: Number(engine.brushOpacity),
        color: normalizeHexColor(engine.brushColor, '#8B5A2B'),
        pressure_affects_size: Boolean(engine.pressureAffectsSize),
      },
    },
  };

  assertProjectContainsNoSecretsOrTransient(project);
  return project;
}

export function serializeProjectToJson(app, options = {}) {
  const project = serializeProject(app, options);
  return JSON.stringify(project, null, 2);
}

function validatePaletteObject(rawPalette) {
  if (!isPlainObject(rawPalette)) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'Palette settings (palette) are missing or invalid.'
    );
  }

  if (typeof rawPalette.globalPrompt !== 'string') {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'Global prompt (palette.globalPrompt) must be a string.'
    );
  }
  if (typeof rawPalette.negativePrompt !== 'string') {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'Negative prompt (palette.negativePrompt) must be a string.'
    );
  }

  if (!Array.isArray(rawPalette.materials) || rawPalette.materials.length < 1) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'Object palette (palette.materials) requires at least 1 material.'
    );
  }
  if (rawPalette.materials.length > MAX_MATERIALS) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      `Object palette exceeds the maximum of ${MAX_MATERIALS} materials.`
    );
  }

  const seenIds = new Set();
  const seenMaskIndices = new Set();
  let maxMaskIndex = 0;
  const normalizedMaterials = [];

  for (let i = 0; i < rawPalette.materials.length; i += 1) {
    const m = rawPalette.materials[i];
    const label = `Material[${i}]`;
    if (!isPlainObject(m)) {
      throw new ProjectValidationError('INVALID_MATERIAL', `${label} has an invalid format.`);
    }
    if (typeof m.id !== 'string' || !m.id.trim() || m.id.length > 128) {
      throw new ProjectValidationError('INVALID_MATERIAL', `${label} has an empty or invalid id.`);
    }
    const id = m.id.trim();
    if (seenIds.has(id)) {
      throw new ProjectValidationError('DUPLICATE_MATERIAL_ID', `Duplicate material id "${id}".`);
    }
    seenIds.add(id);

    if (!Number.isInteger(m.maskIndex) || m.maskIndex < 1 || m.maskIndex > 65535) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `Material "${id}" maskIndex (${m.maskIndex}) is out of range (1–65535).`
      );
    }
    if (seenMaskIndices.has(m.maskIndex)) {
      throw new ProjectValidationError(
        'DUPLICATE_MASK_INDEX',
        `Duplicate material maskIndex (${m.maskIndex}).`
      );
    }
    seenMaskIndices.add(m.maskIndex);
    if (m.maskIndex > maxMaskIndex) maxMaskIndex = m.maskIndex;

    if (typeof m.name !== 'string' || !m.name.trim()) {
      throw new ProjectValidationError('INVALID_MATERIAL', `Material "${id}" has an empty name.`);
    }
    if (typeof m.prompt !== 'string') {
      throw new ProjectValidationError('INVALID_MATERIAL', `Material "${id}" prompt must be a string.`);
    }
    if (typeof m.color !== 'string' || !HEX_COLOR_PATTERN.test(m.color.trim())) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `Material "${id}" color (${String(m.color)}) must be in #RRGGBB format.`
      );
    }
    const normColor = normalizeHexColor(m.color);

    const rawColors = m.palette_colors !== undefined ? m.palette_colors : m.paletteColors;
    if (!Array.isArray(rawColors) || rawColors.length === 0) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `Material "${id}" palette_colors is invalid.`
      );
    }

    if (typeof m.opacity !== 'number' || !Number.isFinite(m.opacity) || m.opacity < 0.01 || m.opacity > 1.0) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `Material "${id}" opacity (${String(m.opacity)}) is out of range (0.01–1.0).`
      );
    }

    const rawOpacities =
      m.palette_opacities !== undefined ? m.palette_opacities : m.paletteOpacities;
    if (rawOpacities !== undefined && rawOpacities !== null) {
      if (!Array.isArray(rawOpacities)) {
        throw new ProjectValidationError(
          'INVALID_MATERIAL',
          `Material "${id}" palette_opacities must be an array.`
        );
      }
      for (let oi = 0; oi < rawOpacities.length; oi += 1) {
        const rawOp = rawOpacities[oi];
        if (typeof rawOp !== 'number' || !Number.isFinite(rawOp) || rawOp < 0.01 || rawOp > 1.0) {
          throw new ProjectValidationError(
            'INVALID_MATERIAL',
            `Material "${id}" swatch opacity (${String(rawOp)}) is out of range (0.01–1.0).`
          );
        }
      }
    }

    const normPaletteColors = [];
    const normPaletteOpacities = [];
    for (let ci = 0; ci < rawColors.length; ci += 1) {
      const hex = rawColors[ci];
      if (typeof hex !== 'string' || !HEX_COLOR_PATTERN.test(hex.trim())) {
        throw new ProjectValidationError(
          'INVALID_MATERIAL',
          `Material "${id}" swatch color (${String(hex)}) must be in #RRGGBB format.`
        );
      }
      const nh = normalizeHexColor(hex);
      const swatchOpacity =
        Array.isArray(rawOpacities) && ci < rawOpacities.length ? rawOpacities[ci] : m.opacity;
      if (!normPaletteColors.includes(nh)) {
        normPaletteColors.push(nh);
        normPaletteOpacities.push(swatchOpacity);
      }
    }

    normalizedMaterials.push({
      id,
      maskIndex: m.maskIndex,
      name: m.name.trim(),
      prompt: m.prompt,
      color: normColor,
      paletteColors: normPaletteColors,
      paletteOpacities: normPaletteOpacities,
      opacity: m.opacity,
    });
  }

  if (
    typeof rawPalette.activeMaterialId !== 'string' ||
    !seenIds.has(rawPalette.activeMaterialId)
  ) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'Active material (activeMaterialId) does not exist in materials list.'
    );
  }

  let normalizedRef = null;
  if (rawPalette.referenceImage !== null && rawPalette.referenceImage !== undefined) {
    const ref = rawPalette.referenceImage;
    if (!isPlainObject(ref)) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        'Reference image (palette.referenceImage) has an invalid format.'
      );
    }
    inspectPngBase64(ref.image_png_base64, {
      minSize: 1,
      maxSize: MAX_REFERENCE_IMAGE_SIZE,
      fieldLabel: 'Reference image',
    });
    if (typeof ref.mode !== 'string' || !ref.mode.trim()) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        'Reference image mode is invalid.'
      );
    }
    if (typeof ref.weight !== 'number' || !Number.isFinite(ref.weight) || ref.weight < 0 || ref.weight > 1) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        'Reference image strength (weight) is out of range (0–1).'
      );
    }
    normalizedRef = {
      image_png_base64: ref.image_png_base64,
      mode: ref.mode.trim(),
      weight: ref.weight,
    };
  }

  const validMatRefModeSet = new Set(VALID_MATERIAL_REFERENCE_MODES);
  const validateSingleMaterialReference = (matId, rawMatRef) => {
    if (rawMatRef === null || rawMatRef === undefined) return null;
    if (!isPlainObject(rawMatRef)) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        `Material "${matId}" reference image has an invalid format.`
      );
    }
    const check = inspectMaterialReferencePngBase64(rawMatRef.image_png_base64, {
      minSize: 1,
      maxSize: MAX_REFERENCE_IMAGE_SIZE,
      requireRgba8Bit: true,
    });
    if (!check.ok) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        `Material "${matId}" reference image PNG is invalid (${check.message}).`
      );
    }
    const mode =
      typeof rawMatRef.mode === 'string'
        ? rawMatRef.mode.trim().toLowerCase()
        : DEFAULT_MATERIAL_REFERENCE_MODE;
    if (!validMatRefModeSet.has(mode)) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        `Material "${matId}" reference image mode (${String(rawMatRef.mode)}) is invalid.`
      );
    }
    const weight =
      rawMatRef.weight === undefined ? DEFAULT_MATERIAL_REFERENCE_WEIGHT : rawMatRef.weight;
    if (typeof weight !== 'number' || !Number.isFinite(weight) || weight < 0 || weight > 1) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        `Material "${matId}" reference image strength (weight) is out of range (0–1).`
      );
    }
    return {
      image_png_base64: rawMatRef.image_png_base64,
      mode,
      weight,
    };
  };

  const normalizedMaterialReferences = {};
  for (const m of rawPalette.materials) {
    if (!isPlainObject(m) || typeof m.id !== 'string') continue;
    const id = m.id.trim();
    const inlineRef =
      m.referenceImage !== undefined
        ? m.referenceImage
        : m.reference_image !== undefined
          ? m.reference_image
          : m.reference;
    if (inlineRef !== null && inlineRef !== undefined) {
      normalizedMaterialReferences[id] = validateSingleMaterialReference(id, inlineRef);
    }
  }

  if (rawPalette.materialReferences !== null && rawPalette.materialReferences !== undefined) {
    const rawMatRefs = rawPalette.materialReferences;
    if (!isPlainObject(rawMatRefs)) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        'Per-material references (palette.materialReferences) have an invalid format.'
      );
    }
    if (rawMatRefs.version !== undefined && rawMatRefs.version !== 1) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        `Unsupported palette.materialReferences version (${String(rawMatRefs.version)}).`
      );
    }
    const byIdSource =
      rawMatRefs.byMaterialId !== undefined ? rawMatRefs.byMaterialId : rawMatRefs;
    if (!isPlainObject(byIdSource)) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL_REFERENCE',
        'palette.materialReferences.byMaterialId must be an object.'
      );
    }
    for (const [rawId, rawMatRef] of Object.entries(byIdSource)) {
      if (rawMatRefs.byMaterialId === undefined && rawId === 'version') continue;
      if (rawMatRef === null || rawMatRef === undefined) continue;
      const matId = String(rawId).trim();
      if (!seenIds.has(matId)) {
        throw new ProjectValidationError(
          'INVALID_MATERIAL_REFERENCE',
          `Material reference "${matId}" does not match any material in palette.materials.`
        );
      }
      normalizedMaterialReferences[matId] = validateSingleMaterialReference(matId, rawMatRef);
    }
  }

  const idSeq =
    Number.isInteger(rawPalette.idSeq) && rawPalette.idSeq >= 0
      ? rawPalette.idSeq
      : normalizedMaterials.length;
  const maskIndexSeq =
    Number.isInteger(rawPalette.maskIndexSeq) && rawPalette.maskIndexSeq >= maxMaskIndex
      ? rawPalette.maskIndexSeq
      : maxMaskIndex;

  return {
    version: 1,
    idSeq,
    maskIndexSeq,
    globalPrompt: rawPalette.globalPrompt,
    negativePrompt: rawPalette.negativePrompt,
    referenceImage: normalizedRef,
    activeMaterialId: rawPalette.activeMaterialId,
    materials: normalizedMaterials,
    materialReferences: {
      version: 1,
      byMaterialId: normalizedMaterialReferences,
    },
  };
}

function validateSettingsObject(rawSettings) {
  if (rawSettings === undefined || rawSettings === null) {
    return null;
  }
  if (!isPlainObject(rawSettings)) {
    throw new ProjectValidationError(
      'INVALID_SETTINGS',
      'Generation/drawing settings (settings) have an invalid format.'
    );
  }

  const out = {};
  if (rawSettings.manual_finish_scope !== undefined) {
    if (rawSettings.manual_finish_scope !== 'whole' && rawSettings.manual_finish_scope !== 'lasso') {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        'Finish scope setting (settings.manual_finish_scope) is invalid.'
      );
    }
    out.manualFinishScope = rawSettings.manual_finish_scope;
  }
  if (rawSettings.auto_preview_interval_ms !== undefined) {
    if (
      typeof rawSettings.auto_preview_interval_ms !== 'number' ||
      !Number.isFinite(rawSettings.auto_preview_interval_ms) ||
      rawSettings.auto_preview_interval_ms < 10
    ) {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        'Auto-preview interval (settings.auto_preview_interval_ms) is invalid.'
      );
    }
    out.autoPreviewIntervalMs = rawSettings.auto_preview_interval_ms;
  }
  if (rawSettings.generation_strength !== undefined) {
    if (rawSettings.generation_strength === null) {
      out.generationStrength = null;
    } else if (
      typeof rawSettings.generation_strength !== 'number' ||
      !Number.isFinite(rawSettings.generation_strength) ||
      rawSettings.generation_strength < 0.01 ||
      rawSettings.generation_strength > 1.0
    ) {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        'Generation strength (settings.generation_strength) is out of range (0.01–1.0).'
      );
    } else {
      out.generationStrength = Math.round(rawSettings.generation_strength * 10000) / 10000;
    }
  }
  if (rawSettings.interior_alpha_mode !== undefined) {
    if (
      typeof rawSettings.interior_alpha_mode !== 'string' ||
      !VALID_INTERIOR_ALPHA_MODES.includes(rawSettings.interior_alpha_mode)
    ) {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        `Interior translucency mode (settings.interior_alpha_mode) must be one of: ${VALID_INTERIOR_ALPHA_MODES.join(', ')}.`
      );
    }
    out.interiorAlphaMode = rawSettings.interior_alpha_mode;
  } else {
    out.interiorAlphaMode = DEFAULT_INTERIOR_ALPHA_MODE;
  }
  if (rawSettings.crop_detail_mode !== undefined) {
    if (
      typeof rawSettings.crop_detail_mode !== 'string' ||
      !VALID_CROP_DETAIL_MODES.includes(rawSettings.crop_detail_mode)
    ) {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        `Small-region detail mode (settings.crop_detail_mode) must be one of: ${VALID_CROP_DETAIL_MODES.join(', ')}.`
      );
    }
    out.cropDetailMode = rawSettings.crop_detail_mode;
  } else {
    out.cropDetailMode = DEFAULT_CROP_DETAIL_MODE;
  }
  if (rawSettings.synthesis_mode !== undefined) {
    if (
      typeof rawSettings.synthesis_mode !== 'string' ||
      !VALID_SYNTHESIS_MODES.includes(rawSettings.synthesis_mode)
    ) {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        `Synthesis mode (settings.synthesis_mode) must be one of: ${VALID_SYNTHESIS_MODES.join(', ')}.`
      );
    }
    out.synthesisMode = rawSettings.synthesis_mode;
  } else {
    out.synthesisMode = DEFAULT_SYNTHESIS_MODE;
  }
  if (rawSettings.show_previews !== undefined) {
    if (typeof rawSettings.show_previews !== 'boolean') {
      throw new ProjectValidationError('INVALID_SETTINGS', 'settings.show_previews must be a boolean.');
    }
    out.showPreviews = rawSettings.show_previews;
  }
  if (rawSettings.show_semantic_overlay !== undefined) {
    if (typeof rawSettings.show_semantic_overlay !== 'boolean') {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        'settings.show_semantic_overlay must be a boolean.'
      );
    }
    out.showSemanticOverlay = rawSettings.show_semantic_overlay;
  }
  if (rawSettings.brush !== undefined) {
    const b = rawSettings.brush;
    if (!isPlainObject(b)) {
      throw new ProjectValidationError('INVALID_SETTINGS', 'Brush settings (settings.brush) have an invalid format.');
    }
    const brush = {};
    if (b.size !== undefined) {
      if (typeof b.size !== 'number' || !Number.isFinite(b.size) || b.size < 1 || b.size > 128) {
        throw new ProjectValidationError('INVALID_SETTINGS', 'Brush size (settings.brush.size) is out of range.');
      }
      brush.size = b.size;
    }
    if (b.opacity !== undefined) {
      if (typeof b.opacity !== 'number' || !Number.isFinite(b.opacity) || b.opacity < 0.01 || b.opacity > 1.0) {
        throw new ProjectValidationError(
          'INVALID_SETTINGS',
          'Brush opacity (settings.brush.opacity) is out of range.'
        );
      }
      brush.opacity = b.opacity;
    }
    if (b.color !== undefined) {
      if (typeof b.color !== 'string' || !HEX_COLOR_PATTERN.test(b.color.trim())) {
        throw new ProjectValidationError('INVALID_SETTINGS', 'Brush color (settings.brush.color) is invalid.');
      }
      brush.color = normalizeHexColor(b.color);
    }
    if (b.pressure_affects_size !== undefined) {
      if (typeof b.pressure_affects_size !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_SETTINGS',
          'settings.brush.pressure_affects_size must be a boolean.'
        );
      }
      brush.pressureAffectsSize = b.pressure_affects_size;
    }
    out.brush = brush;
  }

  return out;
}

/**
 * Strictly parse and validate a project JSON string or plain object without touching live state.
 * Returns `{ ok: true, project }` or `{ ok: false, code, message, details }`.
 */
export function validateAndParseProject(input) {
  try {
    let raw;
    if (typeof input === 'string') {
      if (!input.trim()) {
        throw new ProjectValidationError(
          'EMPTY_FILE',
          'Project file is empty.'
        );
      }
      if (input.length > MAX_PROJECT_BYTES) {
        throw new ProjectValidationError(
          'FILE_TOO_LARGE',
          'Project file exceeds the maximum size limit.'
        );
      }
      try {
        raw = JSON.parse(input);
      } catch {
        throw new ProjectValidationError(
          'INVALID_JSON',
          'Project file JSON is corrupted (truncated or syntax error).'
        );
      }
    } else if (isPlainObject(input)) {
      raw = input;
    } else {
      throw new ProjectValidationError(
        'INVALID_INPUT',
        'Invalid project data format.'
      );
    }

    if (!isPlainObject(raw)) {
      throw new ProjectValidationError(
        'INVALID_ROOT',
        'Project file root must be a JSON object.'
      );
    }

    if (raw.format !== PROJECT_FORMAT) {
      throw new ProjectValidationError(
        'INVALID_FORMAT',
        `Not a valid AssetInk project file (format: ${String(raw.format)}).`
      );
    }

    if (!SUPPORTED_PROJECT_SCHEMA_VERSIONS.has(raw.schema_version)) {
      throw new ProjectValidationError(
        'UNSUPPORTED_VERSION',
        `Unsupported project schema version (schema_version: ${String(raw.schema_version)}, supported: ${PROJECT_SCHEMA_VERSION}).`
      );
    }

    if (!isPlainObject(raw.canvas)) {
      throw new ProjectValidationError(
        'INVALID_DIMENSIONS',
        'Canvas dimensions (canvas.width / canvas.height) are missing.'
      );
    }

    let dims;
    try {
      if (typeof raw.canvas.width !== 'number' || typeof raw.canvas.height !== 'number') {
        throw new RangeError('non-number dimensions');
      }
      dims = validateCanvasDimensions(raw.canvas.width, raw.canvas.height);
    } catch {
      throw new ProjectValidationError(
        'INVALID_DIMENSIONS',
        `Canvas dimensions (${String(raw.canvas.width)}×${String(raw.canvas.height)}) are out of range (${MIN_CANVAS_SIZE}–${MAX_CANVAS_SIZE} integer required).`
      );
    }

    if (!Array.isArray(raw.layers) || raw.layers.length < 1) {
      throw new ProjectValidationError(
        'INVALID_LAYERS',
        'Layers list (layers) requires at least 1 layer.'
      );
    }
    if (raw.layers.length > MAX_LAYERS) {
      throw new ProjectValidationError(
        'TOO_MANY_LAYERS',
        `Layer count (${raw.layers.length}) exceeds maximum (${MAX_LAYERS}).`
      );
    }

    const seenLayerIds = new Set();
    let maxParsedSeq = raw.layers.length;
    const expectedMaskBytes = dims.width * dims.height * 2;
    const validatedLayers = [];

    for (let i = 0; i < raw.layers.length; i += 1) {
      const l = raw.layers[i];
      const idxLabel = `Layer[${i}]`;
      if (!isPlainObject(l)) {
        throw new ProjectValidationError('INVALID_LAYER', `${idxLabel} has an invalid format.`);
      }

      if (typeof l.layer_id !== 'string' || !l.layer_id.trim() || l.layer_id.length > 64) {
        throw new ProjectValidationError('INVALID_LAYER_ID', `${idxLabel} has an empty or invalid layer_id.`);
      }
      const layerId = l.layer_id.trim();
      if (seenLayerIds.has(layerId)) {
        throw new ProjectValidationError(
          'DUPLICATE_LAYER_ID',
          `Duplicate layer ID "${layerId}".`
        );
      }
      seenLayerIds.add(layerId);

      const parsedSeq = parseLayerNumericId(layerId);
      if (parsedSeq > maxParsedSeq) maxParsedSeq = parsedSeq;

      if (typeof l.name !== 'string' || !l.name.trim()) {
        throw new ProjectValidationError('INVALID_LAYER', `Layer "${layerId}" has an empty name.`);
      }
      if (typeof l.visible !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `Layer "${layerId}" visible flag must be a boolean.`
        );
      }
      const opacity = l.opacity === undefined ? 1.0 : l.opacity;
      if (typeof opacity !== 'number' || !Number.isFinite(opacity) || opacity <= 0 || opacity > 1.0) {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `Layer "${layerId}" opacity is out of range.`
        );
      }
      if (typeof l.auto_preview_enabled !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `Layer "${layerId}" auto_preview_enabled flag must be a boolean.`
        );
      }
      const editRevision = l.edit_revision === undefined ? 0 : l.edit_revision;
      if (!Number.isInteger(editRevision) || editRevision < 0) {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `Layer "${layerId}" edit_revision is invalid.`
        );
      }

      inspectPngBase64(l.drawing_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: `Layer "${layerId}" drawing PNG (drawing_png_base64)`,
      });

      inspectPngBase64(l.committed_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: `Layer "${layerId}" committed PNG (committed_png_base64)`,
      });

      const rawMaskStr =
        typeof l.semantic_mask_u16_base64 === 'string' && l.semantic_mask_u16_base64.length > 0
          ? l.semantic_mask_u16_base64
          : typeof l.semantic_mask_rle_base64 === 'string'
            ? l.semantic_mask_rle_base64
            : null;

      if (!rawMaskStr) {
        throw new ProjectValidationError(
          'CORRUPT_SEMANTIC_MASK',
          `Layer "${layerId}" semantic mask data is missing.`
        );
      }

      const maskBytes = decodeStrictBase64ToBytes(
        rawMaskStr,
        `Layer "${layerId}" semantic mask (semantic_mask_u16_base64)`
      );

      let semanticMask;
      // Check for ARLE (AssetInk Run-Length Encoded) semantic mask payload
      if (
        maskBytes.length >= 6 &&
        maskBytes[0] === 0x41 &&
        maskBytes[1] === 0x52 &&
        maskBytes[2] === 0x4c &&
        maskBytes[3] === 0x45
      ) {
        const decodedRleData = decodeSemanticMaskRle(maskBytes, dims.width, dims.height);
        semanticMask = new SemanticMaskBuffer(dims.width, dims.height);
        semanticMask.data.set(decodedRleData);
      } else {
        if (maskBytes.length !== expectedMaskBytes) {
          throw new ProjectValidationError(
            'CORRUPT_SEMANTIC_MASK',
            `Layer "${layerId}" semantic mask size (${maskBytes.length} bytes) does not match canvas size (expected ${expectedMaskBytes} bytes).`,
            { expectedBytes: expectedMaskBytes, actualBytes: maskBytes.length }
          );
        }

        // Fast zero-copy / single-pass Uint16 construction from decoded bytes
        semanticMask = new SemanticMaskBuffer(dims.width, dims.height);
        if (maskBytes.byteOffset % 2 === 0) {
          semanticMask.data.set(
            new Uint16Array(maskBytes.buffer, maskBytes.byteOffset, dims.width * dims.height)
          );
        } else {
          for (let p = 0; p < semanticMask.data.length; p += 1) {
            semanticMask.data[p] = maskBytes[p * 2] | (maskBytes[p * 2 + 1] << 8);
          }
        }
      }

      validatedLayers.push({
        layerId,
        name: l.name.trim(),
        visible: l.visible,
        opacity,
        autoPreviewEnabled: l.auto_preview_enabled,
        editRevision,
        drawingPngBase64: l.drawing_png_base64,
        committedPngBase64: l.committed_png_base64,
        semanticMaskBase64: rawMaskStr,
        semanticMask,
      });
    }

    if (typeof raw.active_layer_id !== 'string' || !seenLayerIds.has(raw.active_layer_id)) {
      throw new ProjectValidationError(
        'INVALID_ACTIVE_LAYER',
        `Active layer ID (active_layer_id: ${String(raw.active_layer_id)}) does not exist in layers list.`
      );
    }

    let regionMaskPngBase64 = null;
    if (raw.region_mask_png_base64 !== null && raw.region_mask_png_base64 !== undefined) {
      inspectPngBase64(raw.region_mask_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: 'Lasso region mask (region_mask_png_base64)',
      });
      regionMaskPngBase64 = raw.region_mask_png_base64;
    }

    const validatedPalette = validatePaletteObject(raw.palette);
    const validatedSettings = validateSettingsObject(raw.settings);

    const layerSeq =
      Number.isInteger(raw.layer_seq) && raw.layer_seq >= maxParsedSeq
        ? raw.layer_seq
        : maxParsedSeq;

    return {
      ok: true,
      project: {
        format: PROJECT_FORMAT,
        schemaVersion: PROJECT_SCHEMA_VERSION,
        savedAt: typeof raw.saved_at === 'string' ? raw.saved_at : null,
        width: dims.width,
        height: dims.height,
        activeLayerId: raw.active_layer_id,
        layerSeq,
        layers: validatedLayers,
        regionMaskPngBase64,
        palette: validatedPalette,
        settings: validatedSettings,
      },
    };
  } catch (err) {
    if (err instanceof ProjectValidationError) {
      return {
        ok: false,
        code: err.code,
        message: err.message,
        details: err.details || null,
      };
    }
    return {
      ok: false,
      code: 'VALIDATION_FAILED',
      message: err && err.message ? err.message : 'Project file validation failed.',
      details: null,
    };
  }
}

function getDecodedDimensions(img) {
  if (!img) return null;
  const width = Number(img.naturalWidth || img.width);
  const height = Number(img.naturalHeight || img.height);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    return null;
  }
  return { width, height };
}

/**
 * Asynchronously decode every PNG inside a validated project BEFORE mutating the live canvas.
 * Ensures corrupted zlib/IDAT streams or unexpected decoded sizes abort cleanly with zero side effects.
 */
export async function decodeValidatedProject(
  validatedProject,
  { decodePng = decodePngBase64 } = {}
) {
  const { width, height } = validatedProject;
  const decodedLayers = [];

  for (const layer of validatedProject.layers) {
    let drawingImage;
    try {
      drawingImage = await decodePng(layer.drawingPngBase64);
    } catch {
      throw new ProjectValidationError(
        'PNG_DECODE_FAILED',
        `Failed to decode drawing PNG for layer "${layer.layerId}".`
      );
    }
    const drawDims = getDecodedDimensions(drawingImage);
    if (!drawDims || drawDims.width !== width || drawDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `Drawing PNG dimensions for layer "${layer.layerId}" do not match canvas (${width}×${height}).`
      );
    }

    let committedImage;
    try {
      committedImage = await decodePng(layer.committedPngBase64);
    } catch {
      throw new ProjectValidationError(
        'PNG_DECODE_FAILED',
        `Failed to decode committed PNG for layer "${layer.layerId}".`
      );
    }
    const commDims = getDecodedDimensions(committedImage);
    if (!commDims || commDims.width !== width || commDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `Committed PNG dimensions for layer "${layer.layerId}" do not match canvas (${width}×${height}).`
      );
    }

    decodedLayers.push({
      ...layer,
      drawingImage,
      committedImage,
    });
  }

  let regionMaskImage = null;
  if (validatedProject.regionMaskPngBase64) {
    try {
      regionMaskImage = await decodePng(validatedProject.regionMaskPngBase64);
    } catch {
      throw new ProjectValidationError(
        'PNG_DECODE_FAILED',
        'Failed to decode lasso region mask PNG.'
      );
    }
    const rDims = getDecodedDimensions(regionMaskImage);
    if (!rDims || rDims.width !== width || rDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `Lasso region mask dimensions do not match canvas (${width}×${height}).`
      );
    }
  }

  if (validatedProject.palette.referenceImage) {
    let refImg;
    try {
      refImg = await decodePng(validatedProject.palette.referenceImage.image_png_base64);
    } catch {
      throw new ProjectValidationError(
        'PNG_DECODE_FAILED',
        'Failed to decode reference image PNG.'
      );
    }
    const refDims = getDecodedDimensions(refImg);
    if (
      !refDims ||
      refDims.width < 1 ||
      refDims.height < 1 ||
      refDims.width > MAX_REFERENCE_IMAGE_SIZE ||
      refDims.height > MAX_REFERENCE_IMAGE_SIZE
    ) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        'Reference image dimensions are invalid.'
      );
    }
  }

  if (
    validatedProject.palette.materialReferences &&
    isPlainObject(validatedProject.palette.materialReferences.byMaterialId)
  ) {
    for (const [matId, matRef] of Object.entries(
      validatedProject.palette.materialReferences.byMaterialId
    )) {
      let decodedMatRefImg;
      try {
        decodedMatRefImg = await decodePng(matRef.image_png_base64);
      } catch {
        throw new ProjectValidationError(
          'PNG_DECODE_FAILED',
          `Failed to decode reference image PNG for material "${matId}".`
        );
      }
      const mDims = getDecodedDimensions(decodedMatRefImg);
      if (
        !mDims ||
        mDims.width < 1 ||
        mDims.height < 1 ||
        mDims.width > MAX_REFERENCE_IMAGE_SIZE ||
        mDims.height > MAX_REFERENCE_IMAGE_SIZE
      ) {
        throw new ProjectValidationError(
          'INVALID_MATERIAL_REFERENCE',
          `Reference image dimensions for material "${matId}" are invalid.`
        );
      }
    }
  }

  return {
    ...validatedProject,
    layers: decodedLayers,
    regionMaskImage,
  };
}
