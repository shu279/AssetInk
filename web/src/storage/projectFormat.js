/**
 * Lossless Project Format, Schema Validation, and PNG Integrity Checker (Issue #14).
 *
 * Guarantees:
 * - Saves ONLY persistent authoring data:
 *   canvas dimensions, active layer ID, monotonic layer sequence, all layers in exact
 *   bottom-to-top z-order (separate 8-bit straight-alpha RGBA PNGs for drawingCanvas and
 *   committedCanvas + lossless Uint16 per-layer semantic mask), active lasso region mask PNG,
 *   object palette (immutable id + maskIndex, name, prompt, color, palette_colors, opacity),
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
import { SemanticMaskBuffer } from '../canvas/semanticMask.js';

export const PROJECT_FORMAT = 'assetink-project';
export const PROJECT_SCHEMA_VERSION = 1;
export const PROJECT_FILE_EXTENSION = '.assetink.json';
export const MAX_PROJECT_BYTES = 128 * 1024 * 1024;
export const MAX_REFERENCE_IMAGE_SIZE = 4096;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const BASE64_PATTERN = /^[A-Za-z0-9+/]+={0,2}$/;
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
  const end = start + length;
  for (let i = start; i < end; i += 1) {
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
 * Strictly decode a raw standard Base64 string (no data: URI prefix, no whitespace) into bytes.
 */
export function decodeStrictBase64ToBytes(b64, fieldLabel = 'Base64') {
  if (typeof b64 !== 'string' || b64.length === 0) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} のデータが空または文字列ではありません。`
    );
  }
  if (b64.startsWith('data:')) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} は data: URI ではなく生の Base64 形式で保存されている必要があります。`
    );
  }
  if (b64.length % 4 !== 0 || !BASE64_PATTERN.test(b64)) {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} の Base64 データが破損しています。`
    );
  }

  let bin;
  try {
    bin = atob(b64);
  } catch {
    throw new ProjectValidationError(
      'INVALID_BASE64',
      `${fieldLabel} の Base64 デコードに失敗しました。`
    );
  }

  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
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
    fieldLabel = 'PNG画像',
  } = {}
) {
  const bytes = decodeStrictBase64ToBytes(b64, fieldLabel);

  if (bytes.length < 45) {
    throw new ProjectValidationError(
      'CORRUPT_PNG',
      `${fieldLabel} の PNG データが短すぎます（途中で途切れています）。`
    );
  }

  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} の PNG ヘッダー署名が不正です。`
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
        `${fieldLabel} の PNG チャンク構造が途中で途切れています。`
      );
    }

    const chunkLen = readUint32BE(bytes, offset);
    if (chunkLen > 0x7fffffff || offset + 12 + chunkLen > bytes.length) {
      throw new ProjectValidationError(
        'CORRUPT_PNG',
        `${fieldLabel} の PNG チャンク長が不正、またはファイルが途切れています。`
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
        `${fieldLabel} の PNG チャンク（${type}）のチェックサムが一致しません（データが破損しています）。`
      );
    }

    if (!hasIhdr) {
      if (type !== 'IHDR' || chunkLen !== 13) {
        throw new ProjectValidationError(
          'CORRUPT_PNG',
          `${fieldLabel} の先頭チャンクが有効な IHDR ではありません。`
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
          `${fieldLabel} の PNG メタデータ（IHDR: ${width}×${height}）が不正です。`
        );
      }
      hasIhdr = true;
    } else if (type === 'IDAT') {
      hasIdat = true;
    } else if (type === 'IEND') {
      if (chunkLen !== 0) {
        throw new ProjectValidationError(
          'CORRUPT_PNG',
          `${fieldLabel} の IEND チャンクが破損しています。`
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
      `${fieldLabel} の PNG に必要な画像データ（IDAT/IEND）が不足しています。`
    );
  }
  if (offset !== bytes.length) {
    throw new ProjectValidationError(
      'CORRUPT_PNG',
      `${fieldLabel} の PNG 終端（IEND）以降に不正な余剰データがあります。`
    );
  }

  if (expectedWidth !== null && expectedHeight !== null) {
    if (width !== expectedWidth || height !== expectedHeight) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `${fieldLabel} の寸法（${width}×${height}）がキャンバス寸法（${expectedWidth}×${expectedHeight}）と一致しません。`,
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
      maskByLayerId.get(layer.id) || layer.semanticMask.toBase64(),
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

  const materials = rawPalette.materials.map((m) => ({
    id: m.id,
    maskIndex: m.maskIndex,
    name: m.name,
    prompt: m.prompt,
    color: m.color,
    palette_colors: Array.isArray(m.paletteColors) ? m.paletteColors.slice() : [m.color],
    opacity: m.opacity,
  }));

  const manualFinishScope =
    app.manualFinish && typeof app.manualFinish.getState === 'function'
      ? app.manualFinish.getState().scope
      : 'whole';

  const autoPreviewIntervalMs =
    app.autoPreview && Number.isFinite(app.autoPreview.intervalMs)
      ? app.autoPreview.intervalMs
      : 5000;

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
    },
    settings: {
      manual_finish_scope: manualFinishScope === 'lasso' ? 'lasso' : 'whole',
      auto_preview_interval_ms: autoPreviewIntervalMs,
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
      'パレット設定（palette）が不足しているか形式が不正です。'
    );
  }

  if (typeof rawPalette.globalPrompt !== 'string') {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      '全体プロンプト（palette.globalPrompt）が文字列ではありません。'
    );
  }
  if (typeof rawPalette.negativePrompt !== 'string') {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      '全体ネガティブプロンプト（palette.negativePrompt）が文字列ではありません。'
    );
  }

  if (!Array.isArray(rawPalette.materials) || rawPalette.materials.length < 1) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      'オブジェクトパレットの素材（palette.materials）が 1 件以上必要です。'
    );
  }
  if (rawPalette.materials.length > MAX_MATERIALS) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      `オブジェクトパレットの素材数が上限（${MAX_MATERIALS} 件）を超えています。`
    );
  }

  const seenIds = new Set();
  const seenMaskIndices = new Set();
  let maxMaskIndex = 0;
  const normalizedMaterials = [];

  for (let i = 0; i < rawPalette.materials.length; i += 1) {
    const m = rawPalette.materials[i];
    const label = `素材[${i}]`;
    if (!isPlainObject(m)) {
      throw new ProjectValidationError('INVALID_MATERIAL', `${label} の形式が不正です。`);
    }
    if (typeof m.id !== 'string' || !m.id.trim() || m.id.length > 128) {
      throw new ProjectValidationError('INVALID_MATERIAL', `${label} の id が空または不正です。`);
    }
    const id = m.id.trim();
    if (seenIds.has(id)) {
      throw new ProjectValidationError('DUPLICATE_MATERIAL_ID', `素材 id "${id}" が重複しています。`);
    }
    seenIds.add(id);

    if (!Number.isInteger(m.maskIndex) || m.maskIndex < 1 || m.maskIndex > 65535) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `素材 "${id}" の maskIndex（${m.maskIndex}）が範囲外（1〜65535）です。`
      );
    }
    if (seenMaskIndices.has(m.maskIndex)) {
      throw new ProjectValidationError(
        'DUPLICATE_MASK_INDEX',
        `素材の maskIndex（${m.maskIndex}）が重複しています。`
      );
    }
    seenMaskIndices.add(m.maskIndex);
    if (m.maskIndex > maxMaskIndex) maxMaskIndex = m.maskIndex;

    if (typeof m.name !== 'string' || !m.name.trim()) {
      throw new ProjectValidationError('INVALID_MATERIAL', `素材 "${id}" の名前が空です。`);
    }
    if (typeof m.prompt !== 'string') {
      throw new ProjectValidationError('INVALID_MATERIAL', `素材 "${id}" の prompt が文字列ではありません。`);
    }
    if (typeof m.color !== 'string' || !HEX_COLOR_PATTERN.test(m.color.trim())) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `素材 "${id}" の色（${String(m.color)}）が #RRGGBB 形式ではありません。`
      );
    }
    const normColor = normalizeHexColor(m.color);

    const rawColors = m.palette_colors !== undefined ? m.palette_colors : m.paletteColors;
    if (!Array.isArray(rawColors) || rawColors.length === 0) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `素材 "${id}" のカラーパレット（palette_colors）が不正です。`
      );
    }
    const normPaletteColors = [];
    for (const hex of rawColors) {
      if (typeof hex !== 'string' || !HEX_COLOR_PATTERN.test(hex.trim())) {
        throw new ProjectValidationError(
          'INVALID_MATERIAL',
          `素材 "${id}" のパレット色（${String(hex)}）が #RRGGBB 形式ではありません。`
        );
      }
      const nh = normalizeHexColor(hex);
      if (!normPaletteColors.includes(nh)) {
        normPaletteColors.push(nh);
      }
    }
    if (!normPaletteColors.includes(normColor)) {
      normPaletteColors.unshift(normColor);
    }

    if (typeof m.opacity !== 'number' || !Number.isFinite(m.opacity) || m.opacity < 0.01 || m.opacity > 1.0) {
      throw new ProjectValidationError(
        'INVALID_MATERIAL',
        `素材 "${id}" の不透明度（${String(m.opacity)}）が範囲外（0.01〜1.0）です。`
      );
    }

    normalizedMaterials.push({
      id,
      maskIndex: m.maskIndex,
      name: m.name.trim(),
      prompt: m.prompt,
      color: normColor,
      paletteColors: normPaletteColors,
      opacity: m.opacity,
    });
  }

  if (
    typeof rawPalette.activeMaterialId !== 'string' ||
    !seenIds.has(rawPalette.activeMaterialId)
  ) {
    throw new ProjectValidationError(
      'INVALID_PALETTE',
      '選択中の素材（activeMaterialId）が素材一覧に存在しません。'
    );
  }

  let normalizedRef = null;
  if (rawPalette.referenceImage !== null && rawPalette.referenceImage !== undefined) {
    const ref = rawPalette.referenceImage;
    if (!isPlainObject(ref)) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        '参考画像（palette.referenceImage）の形式が不正です。'
      );
    }
    inspectPngBase64(ref.image_png_base64, {
      minSize: 1,
      maxSize: MAX_REFERENCE_IMAGE_SIZE,
      fieldLabel: '参考画像',
    });
    if (typeof ref.mode !== 'string' || !ref.mode.trim()) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        '参考画像の適用モード（mode）が不正です。'
      );
    }
    if (typeof ref.weight !== 'number' || !Number.isFinite(ref.weight) || ref.weight < 0 || ref.weight > 1) {
      throw new ProjectValidationError(
        'INVALID_REFERENCE_IMAGE',
        '参考画像の適用強度（weight）が範囲外（0〜1）です。'
      );
    }
    normalizedRef = {
      image_png_base64: ref.image_png_base64,
      mode: ref.mode.trim(),
      weight: ref.weight,
    };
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
  };
}

function validateSettingsObject(rawSettings) {
  if (rawSettings === undefined || rawSettings === null) {
    return null;
  }
  if (!isPlainObject(rawSettings)) {
    throw new ProjectValidationError(
      'INVALID_SETTINGS',
      '生成・描画設定（settings）の形式が不正です。'
    );
  }

  const out = {};
  if (rawSettings.manual_finish_scope !== undefined) {
    if (rawSettings.manual_finish_scope !== 'whole' && rawSettings.manual_finish_scope !== 'lasso') {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        '仕上げ範囲設定（settings.manual_finish_scope）が不正です。'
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
        '自動プレビュー間隔（settings.auto_preview_interval_ms）が不正です。'
      );
    }
    out.autoPreviewIntervalMs = rawSettings.auto_preview_interval_ms;
  }
  if (rawSettings.show_previews !== undefined) {
    if (typeof rawSettings.show_previews !== 'boolean') {
      throw new ProjectValidationError('INVALID_SETTINGS', 'settings.show_previews は真偽値である必要があります。');
    }
    out.showPreviews = rawSettings.show_previews;
  }
  if (rawSettings.show_semantic_overlay !== undefined) {
    if (typeof rawSettings.show_semantic_overlay !== 'boolean') {
      throw new ProjectValidationError(
        'INVALID_SETTINGS',
        'settings.show_semantic_overlay は真偽値である必要があります。'
      );
    }
    out.showSemanticOverlay = rawSettings.show_semantic_overlay;
  }
  if (rawSettings.brush !== undefined) {
    const b = rawSettings.brush;
    if (!isPlainObject(b)) {
      throw new ProjectValidationError('INVALID_SETTINGS', 'ブラシ設定（settings.brush）の形式が不正です。');
    }
    const brush = {};
    if (b.size !== undefined) {
      if (typeof b.size !== 'number' || !Number.isFinite(b.size) || b.size < 1 || b.size > 128) {
        throw new ProjectValidationError('INVALID_SETTINGS', 'ブラシ太さ（settings.brush.size）が範囲外です。');
      }
      brush.size = b.size;
    }
    if (b.opacity !== undefined) {
      if (typeof b.opacity !== 'number' || !Number.isFinite(b.opacity) || b.opacity < 0.01 || b.opacity > 1.0) {
        throw new ProjectValidationError(
          'INVALID_SETTINGS',
          'ブラシ不透明度（settings.brush.opacity）が範囲外です。'
        );
      }
      brush.opacity = b.opacity;
    }
    if (b.color !== undefined) {
      if (typeof b.color !== 'string' || !HEX_COLOR_PATTERN.test(b.color.trim())) {
        throw new ProjectValidationError('INVALID_SETTINGS', 'ブラシ色（settings.brush.color）が不正です。');
      }
      brush.color = normalizeHexColor(b.color);
    }
    if (b.pressure_affects_size !== undefined) {
      if (typeof b.pressure_affects_size !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_SETTINGS',
          'settings.brush.pressure_affects_size は真偽値である必要があります。'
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
          'プロジェクトファイルが空です。'
        );
      }
      if (input.length > MAX_PROJECT_BYTES) {
        throw new ProjectValidationError(
          'FILE_TOO_LARGE',
          'プロジェクトファイルの容量が上限を超えています。'
        );
      }
      try {
        raw = JSON.parse(input);
      } catch {
        throw new ProjectValidationError(
          'INVALID_JSON',
          'プロジェクトファイルの JSON 形式が壊れています（途中で途切れているか構文エラーがあります）。'
        );
      }
    } else if (isPlainObject(input)) {
      raw = input;
    } else {
      throw new ProjectValidationError(
        'INVALID_INPUT',
        'プロジェクトデータの形式が不正です。'
      );
    }

    if (!isPlainObject(raw)) {
      throw new ProjectValidationError(
        'INVALID_ROOT',
        'プロジェクトファイルのルート構造がオブジェクトではありません。'
      );
    }

    if (raw.format !== PROJECT_FORMAT) {
      throw new ProjectValidationError(
        'INVALID_FORMAT',
        `AssetInk のプロジェクトファイルではありません（format: ${String(raw.format)}）。`
      );
    }

    if (raw.schema_version !== PROJECT_SCHEMA_VERSION) {
      throw new ProjectValidationError(
        'UNSUPPORTED_VERSION',
        `対応していないプロジェクト形式のバージョンです（schema_version: ${String(raw.schema_version)}、対応: ${PROJECT_SCHEMA_VERSION}）。`
      );
    }

    if (!isPlainObject(raw.canvas)) {
      throw new ProjectValidationError(
        'INVALID_DIMENSIONS',
        'キャンバス寸法（canvas.width / canvas.height）が不足しています。'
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
        `キャンバス寸法（${String(raw.canvas.width)}×${String(raw.canvas.height)}）が範囲外です（${MIN_CANVAS_SIZE}〜${MAX_CANVAS_SIZE} の整数が必要です）。`
      );
    }

    if (!Array.isArray(raw.layers) || raw.layers.length < 1) {
      throw new ProjectValidationError(
        'INVALID_LAYERS',
        'レイヤー一覧（layers）が 1 枚以上必要です。'
      );
    }
    if (raw.layers.length > MAX_LAYERS) {
      throw new ProjectValidationError(
        'TOO_MANY_LAYERS',
        `レイヤー枚数（${raw.layers.length} 枚）が上限（${MAX_LAYERS} 枚）を超えています。`
      );
    }

    const seenLayerIds = new Set();
    let maxParsedSeq = raw.layers.length;
    const expectedMaskBytes = dims.width * dims.height * 2;
    const validatedLayers = [];

    for (let i = 0; i < raw.layers.length; i += 1) {
      const l = raw.layers[i];
      const idxLabel = `レイヤー[${i}]`;
      if (!isPlainObject(l)) {
        throw new ProjectValidationError('INVALID_LAYER', `${idxLabel} の形式が不正です。`);
      }

      if (typeof l.layer_id !== 'string' || !l.layer_id.trim() || l.layer_id.length > 64) {
        throw new ProjectValidationError('INVALID_LAYER_ID', `${idxLabel} の layer_id が空または不正です。`);
      }
      const layerId = l.layer_id.trim();
      if (seenLayerIds.has(layerId)) {
        throw new ProjectValidationError(
          'DUPLICATE_LAYER_ID',
          `レイヤー ID "${layerId}" が重複しています。`
        );
      }
      seenLayerIds.add(layerId);

      const parsedSeq = parseLayerNumericId(layerId);
      if (parsedSeq > maxParsedSeq) maxParsedSeq = parsedSeq;

      if (typeof l.name !== 'string' || !l.name.trim()) {
        throw new ProjectValidationError('INVALID_LAYER', `レイヤー "${layerId}" の名前が空です。`);
      }
      if (typeof l.visible !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `レイヤー "${layerId}" の表示状態（visible）が真偽値ではありません。`
        );
      }
      const opacity = l.opacity === undefined ? 1.0 : l.opacity;
      if (typeof opacity !== 'number' || !Number.isFinite(opacity) || opacity <= 0 || opacity > 1.0) {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `レイヤー "${layerId}" の不透明度（opacity）が範囲外です。`
        );
      }
      if (typeof l.auto_preview_enabled !== 'boolean') {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `レイヤー "${layerId}" の自動プレビュー設定（auto_preview_enabled）が真偽値ではありません。`
        );
      }
      const editRevision = l.edit_revision === undefined ? 0 : l.edit_revision;
      if (!Number.isInteger(editRevision) || editRevision < 0) {
        throw new ProjectValidationError(
          'INVALID_LAYER',
          `レイヤー "${layerId}" の編集版番号（edit_revision）が不正です。`
        );
      }

      inspectPngBase64(l.drawing_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: `レイヤー "${layerId}" の手描き画像（drawing_png_base64）`,
      });

      inspectPngBase64(l.committed_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: `レイヤー "${layerId}" の確定画像（committed_png_base64）`,
      });

      const maskBytes = decodeStrictBase64ToBytes(
        l.semantic_mask_u16_base64,
        `レイヤー "${layerId}" の素材マスク（semantic_mask_u16_base64）`
      );
      if (maskBytes.length !== expectedMaskBytes) {
        throw new ProjectValidationError(
          'CORRUPT_SEMANTIC_MASK',
          `レイヤー "${layerId}" の素材マスク容量（${maskBytes.length} バイト）がキャンバス寸法（期待: ${expectedMaskBytes} バイト）と一致しません。`,
          { expectedBytes: expectedMaskBytes, actualBytes: maskBytes.length }
        );
      }

      // Construct SemanticMaskBuffer now to verify clean Uint16 decoding before any mutation.
      const semanticMask = SemanticMaskBuffer.fromBase64(
        l.semantic_mask_u16_base64,
        dims.width,
        dims.height
      );

      validatedLayers.push({
        layerId,
        name: l.name.trim(),
        visible: l.visible,
        opacity,
        autoPreviewEnabled: l.auto_preview_enabled,
        editRevision,
        drawingPngBase64: l.drawing_png_base64,
        committedPngBase64: l.committed_png_base64,
        semanticMaskBase64: l.semantic_mask_u16_base64,
        semanticMask,
      });
    }

    if (typeof raw.active_layer_id !== 'string' || !seenLayerIds.has(raw.active_layer_id)) {
      throw new ProjectValidationError(
        'INVALID_ACTIVE_LAYER',
        `選択中のレイヤー ID（active_layer_id: ${String(raw.active_layer_id)}）がレイヤー一覧に存在しません。`
      );
    }

    let regionMaskPngBase64 = null;
    if (raw.region_mask_png_base64 !== null && raw.region_mask_png_base64 !== undefined) {
      inspectPngBase64(raw.region_mask_png_base64, {
        expectedWidth: dims.width,
        expectedHeight: dims.height,
        fieldLabel: '投げ縄生成範囲マスク（region_mask_png_base64）',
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
      message: err && err.message ? err.message : 'プロジェクトファイルの検証に失敗しました。',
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
        `レイヤー "${layer.layerId}" の手描き PNG 画像をデコードできませんでした。`
      );
    }
    const drawDims = getDecodedDimensions(drawingImage);
    if (!drawDims || drawDims.width !== width || drawDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `レイヤー "${layer.layerId}" の手描き PNG 寸法がキャンバス（${width}×${height}）と一致しません。`
      );
    }

    let committedImage;
    try {
      committedImage = await decodePng(layer.committedPngBase64);
    } catch {
      throw new ProjectValidationError(
        'PNG_DECODE_FAILED',
        `レイヤー "${layer.layerId}" の確定 PNG 画像をデコードできませんでした。`
      );
    }
    const commDims = getDecodedDimensions(committedImage);
    if (!commDims || commDims.width !== width || commDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `レイヤー "${layer.layerId}" の確定 PNG 寸法がキャンバス（${width}×${height}）と一致しません。`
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
        '投げ縄生成範囲マスク PNG をデコードできませんでした。'
      );
    }
    const rDims = getDecodedDimensions(regionMaskImage);
    if (!rDims || rDims.width !== width || rDims.height !== height) {
      throw new ProjectValidationError(
        'DIMENSION_MISMATCH',
        `投げ縄生成範囲マスクの寸法がキャンバス（${width}×${height}）と一致しません。`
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
        '参考画像の PNG をデコードできませんでした。'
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
        '参考画像の寸法が不正です。'
      );
    }
  }

  return {
    ...validatedProject,
    layers: decodedLayers,
    regionMaskImage,
  };
}
