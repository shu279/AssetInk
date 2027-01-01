/**
 * Per-Material Reference Image Registry, Validator, and Selective Fingerprint Helper (Issue #79).
 *
 * Key design guarantees:
 * - Strictly bound to immutable `material.id` (never keyed by RGB hex color, display name,
 *   or palette array index):
 *   - Two materials sharing the exact same color never collide.
 *   - Renaming a material preserves its attached reference image, mode, weight, and revision.
 *   - Multiple layers referencing the same `material.id` share its reference image automatically.
 * - Strict raw Base64 8-bit RGBA PNG validation (rejects `data:` URI prefixes, malformed Base64,
 *   invalid signatures, CRC32 mismatches, non-8-bit or non-RGBA PNGs, and truncated chunks).
 * - Unsupported-server guard: when server `/capabilities` reports `reference_image.supported === false`,
 *   omits per-material reference fields, surfaces an English UI notification warning, and NEVER
 *   falls back to applying a per-material image globally.
 * - Selective invalidation: `computeMaterialReferenceFingerprint(materials, registry)` hashes
 *   ONLY the material IDs present on a given layer so changing/clearing one material's reference
 *   image never invalidates layers that do not use that material ID.
 * - Lossless JSON persistence with backward-compatible loading for legacy v1 `.assetink.json`
 *   projects that lack `referenceImage` on materials.
 */

import { clamp } from './coordinates.js';

export const VALID_MATERIAL_REFERENCE_MODES = Object.freeze(['style', 'texture', 'pattern']);
export const DEFAULT_MATERIAL_REFERENCE_MODE = 'texture';
export const DEFAULT_MATERIAL_REFERENCE_WEIGHT = 0.6;
export const MAX_MATERIAL_REFERENCE_SIZE = 4096;

const VALID_MODE_SET = new Set(VALID_MATERIAL_REFERENCE_MODES);
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const RAW_BASE64_PATTERN = /^[A-Za-z0-9+/]+={0,2}$/;

// Precomputed standard IEEE 802.3 CRC32 table for synchronous PNG chunk validation.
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

function decodeBase64Bytes(b64) {
  if (typeof globalThis.atob === 'function') {
    const bin = globalThis.atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  throw new Error('No Base64 decoder available in this runtime.');
}

function fnv1aHex(str) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i += 1) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function djb2XorHex(str) {
  let hash = 5381;
  for (let i = 0; i < str.length; i += 1) {
    hash = (Math.imul(hash, 33) ^ str.charCodeAt(i)) >>> 0;
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function normalizeMaterialId(materialId) {
  if (typeof materialId !== 'string') return '';
  return materialId.trim();
}

function cloneReference(ref) {
  if (!ref) return null;
  return {
    image_png_base64: ref.image_png_base64,
    mode: ref.mode,
    weight: ref.weight,
  };
}

function referencesEqual(a, b) {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.image_png_base64 === b.image_png_base64 &&
    a.mode === b.mode &&
    Math.abs(a.weight - b.weight) <= 1e-9
  );
}

/**
 * Synchronously inspect raw standard Base64 PNG bytes for valid signature, chunk CRCs,
 * IHDR dimensions, 8-bit RGBA format (`colorType === 6 && bitDepth === 8`), IDAT, and IEND.
 *
 * Returns `{ ok: true, width, height, bitDepth, colorType, byteLength }`
 * or `{ ok: false, reason, message }`.
 */
export function inspectMaterialReferencePngBase64(
  b64,
  {
    minSize = 1,
    maxSize = MAX_MATERIAL_REFERENCE_SIZE,
    requireRgba8Bit = true,
  } = {}
) {
  if (typeof b64 !== 'string' || b64.length === 0) {
    return { ok: false, reason: 'empty', message: 'Reference image Base64 string is empty.' };
  }
  if (b64.startsWith('data:')) {
    return {
      ok: false,
      reason: 'data_uri_not_allowed',
      message: 'Reference image must be raw standard Base64 without a data: URI prefix.',
    };
  }
  if (b64.length % 4 !== 0 || !RAW_BASE64_PATTERN.test(b64)) {
    return { ok: false, reason: 'invalid_base64', message: 'Reference image Base64 is malformed.' };
  }

  let bytes;
  try {
    bytes = decodeBase64Bytes(b64);
  } catch {
    return { ok: false, reason: 'invalid_base64', message: 'Failed to decode reference Base64.' };
  }

  if (bytes.length < 45) {
    return { ok: false, reason: 'truncated_png', message: 'Reference PNG data is too short.' };
  }

  for (let i = 0; i < PNG_SIGNATURE.length; i += 1) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      return { ok: false, reason: 'invalid_signature', message: 'Invalid PNG header signature.' };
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
      return { ok: false, reason: 'truncated_chunk', message: 'Truncated PNG chunk header.' };
    }
    const chunkLen = readUint32BE(bytes, offset);
    if (chunkLen > 0x7fffffff || offset + 12 + chunkLen > bytes.length) {
      return { ok: false, reason: 'truncated_chunk', message: 'Truncated PNG chunk body.' };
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
      return {
        ok: false,
        reason: 'crc_mismatch',
        message: `PNG chunk (${type}) CRC32 mismatch.`,
      };
    }

    if (!hasIhdr) {
      if (type !== 'IHDR' || chunkLen !== 13) {
        return { ok: false, reason: 'missing_ihdr', message: 'First PNG chunk must be 13-byte IHDR.' };
      }
      width = readUint32BE(bytes, offset + 8);
      height = readUint32BE(bytes, offset + 12);
      bitDepth = bytes[offset + 16];
      colorType = bytes[offset + 17];
      const compression = bytes[offset + 18];
      const filter = bytes[offset + 19];
      const interlace = bytes[offset + 20];

      if (compression !== 0 || filter !== 0 || interlace !== 0) {
        return {
          ok: false,
          reason: 'unsupported_png_encoding',
          message: 'Unsupported PNG compression, filter, or interlaced format.',
        };
      }
      if (width < minSize || height < minSize || width > maxSize || height > maxSize) {
        return {
          ok: false,
          reason: 'unsupported_dimensions',
          message: `PNG dimensions (${width}x${height}) are outside ${minSize}..${maxSize}.`,
        };
      }
      if (requireRgba8Bit && (bitDepth !== 8 || colorType !== 6)) {
        return {
          ok: false,
          reason: 'not_rgba_8bit',
          message: `Reference PNG must be 8-bit RGBA (got colorType=${colorType}, bitDepth=${bitDepth}).`,
        };
      }
      hasIhdr = true;
    } else if (type === 'IDAT') {
      if (chunkLen > 0) {
        hasIdat = true;
      }
    } else if (type === 'IEND') {
      if (chunkLen !== 0) {
        return { ok: false, reason: 'corrupt_iend', message: 'PNG IEND chunk must be empty.' };
      }
      hasIend = true;
      offset += 12 + chunkLen;
      break;
    }

    offset += 12 + chunkLen;
  }

  if (!hasIhdr || !hasIdat || !hasIend) {
    return { ok: false, reason: 'missing_chunks', message: 'PNG missing required IHDR/IDAT/IEND chunks.' };
  }
  if (offset !== bytes.length) {
    return { ok: false, reason: 'trailing_bytes', message: 'PNG contains trailing bytes after IEND.' };
  }

  return { ok: true, width, height, bitDepth, colorType, byteLength: bytes.length };
}

/**
 * Normalize and validate a per-material reference image object.
 *
 * - Returns `null` when cleared (`null`, `undefined`, or empty `image_png_base64`).
 * - Strictly validates raw Base64 8-bit RGBA PNG data (returns `null` if malformed).
 * - Normalizes `mode` to one of `'style' | 'texture' | 'pattern'` (default `'texture'`).
 * - Clamps finite numeric `weight` into `[0, 1]` (default `0.6`).
 */
export function normalizeMaterialReference(
  raw,
  {
    maxSize = MAX_MATERIAL_REFERENCE_SIZE,
    requireRgba8Bit = true,
    defaultMode = DEFAULT_MATERIAL_REFERENCE_MODE,
    defaultWeight = DEFAULT_MATERIAL_REFERENCE_WEIGHT,
  } = {}
) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }

  const rawB64 =
    raw.image_png_base64 !== undefined ? raw.image_png_base64 : raw.imagePngBase64;
  if (rawB64 === null || rawB64 === undefined || rawB64 === '') {
    return null;
  }
  if (typeof rawB64 !== 'string') {
    return null;
  }

  const inspected = inspectMaterialReferencePngBase64(rawB64, {
    minSize: 1,
    maxSize,
    requireRgba8Bit,
  });
  if (!inspected.ok) {
    return null;
  }

  let mode = VALID_MODE_SET.has(defaultMode) ? defaultMode : DEFAULT_MATERIAL_REFERENCE_MODE;
  if (typeof raw.mode === 'string') {
    const candidate = raw.mode.trim().toLowerCase();
    if (VALID_MODE_SET.has(candidate)) {
      mode = candidate;
    }
  }

  const fallbackWeight = clamp(
    Number.isFinite(Number(defaultWeight)) ? Number(defaultWeight) : DEFAULT_MATERIAL_REFERENCE_WEIGHT,
    0,
    1
  );
  let weight = fallbackWeight;
  if (
    raw.weight !== undefined &&
    raw.weight !== null &&
    raw.weight !== '' &&
    typeof raw.weight !== 'boolean'
  ) {
    const parsed = Number(raw.weight);
    if (Number.isFinite(parsed)) {
      weight = clamp(parsed, 0, 1);
    }
  }

  return {
    image_png_base64: rawB64,
    mode,
    weight,
  };
}

/**
 * Registry of optional per-material reference images strictly keyed by `material.id`.
 *
 * Tracks monotonic per-material revisions (`getRevision(id)`) for auto-preview staleness
 * rejection and enforces the unsupported-server guard in `buildApiMaterialField(...)`.
 */
export class MaterialReferenceRegistry {
  constructor(initialData = null) {
    this._entries = new Map();
    this._revisions = new Map();
    this._globalRevision = 0;
    this._listeners = new Set();

    if (initialData !== null && initialData !== undefined) {
      this.fromJSON(initialData, { silent: true });
    }
  }

  _bumpRevision(id) {
    const next = (this._revisions.get(id) || 0) + 1;
    this._revisions.set(id, next);
    this._globalRevision += 1;
    return next;
  }

  /**
   * Attach or replace a reference image for `materialId`.
   * Passing `null` or `undefined` clears the material's reference cleanly.
   */
  set(materialId, rawRef) {
    const id = normalizeMaterialId(materialId);
    if (!id) {
      return { ok: false, reason: 'invalid_material_id', id: materialId };
    }
    if (rawRef === null || rawRef === undefined) {
      return this.clear(id);
    }

    const normalized = normalizeMaterialReference(rawRef);
    if (!normalized) {
      return {
        ok: false,
        reason: 'invalid_reference',
        id,
        revision: this.getRevision(id),
      };
    }

    const prev = this._entries.get(id) || null;
    if (referencesEqual(prev, normalized)) {
      return {
        ok: true,
        changed: false,
        id,
        reference: cloneReference(prev),
        revision: this.getRevision(id),
      };
    }

    this._entries.set(id, normalized);
    const revision = this._bumpRevision(id);
    const snapshot = cloneReference(normalized);
    this._emit('material:reference:set', { id, reference: snapshot, revision });
    return {
      ok: true,
      changed: true,
      id,
      reference: snapshot,
      revision,
    };
  }

  /**
   * Return a cloned reference `{ image_png_base64, mode, weight }` for `materialId`, or `null`.
   */
  get(materialId) {
    const id = normalizeMaterialId(materialId);
    if (!id) return null;
    return cloneReference(this._entries.get(id) || null);
  }

  has(materialId) {
    const id = normalizeMaterialId(materialId);
    return Boolean(id && this._entries.has(id));
  }

  /**
   * Clear the reference image for `materialId` without affecting any other material.
   * Always bumps `getRevision(id)` when an existing reference is removed.
   */
  clear(materialId) {
    const id = normalizeMaterialId(materialId);
    if (!id) {
      return { ok: false, reason: 'invalid_material_id', id: materialId };
    }
    if (!this._entries.has(id)) {
      return {
        ok: true,
        changed: false,
        id,
        revision: this.getRevision(id),
      };
    }

    this._entries.delete(id);
    const revision = this._bumpRevision(id);
    this._emit('material:reference:clear', { id, revision });
    return {
      ok: true,
      changed: true,
      id,
      revision,
    };
  }

  /**
   * Clear all per-material references, bumping revisions for every cleared material ID.
   */
  clearAll() {
    const clearedIds = Array.from(this._entries.keys()).sort();
    for (const id of clearedIds) {
      this._entries.delete(id);
      this._bumpRevision(id);
    }
    if (clearedIds.length > 0) {
      this._emit('material:reference:clear_all', { clearedIds, globalRevision: this._globalRevision });
    }
    return { ok: true, clearedIds };
  }

  /**
   * Update only the weight (`[0, 1]`) for an existing per-material reference image.
   */
  setWeight(materialId, weight) {
    const id = normalizeMaterialId(materialId);
    if (!id) {
      return { ok: false, reason: 'invalid_material_id', id: materialId };
    }
    const existing = this._entries.get(id);
    if (!existing) {
      return { ok: false, reason: 'not_found', id, revision: this.getRevision(id) };
    }
    if (
      weight === null ||
      weight === undefined ||
      weight === '' ||
      typeof weight === 'boolean' ||
      !Number.isFinite(Number(weight))
    ) {
      return { ok: false, reason: 'invalid_weight', id, revision: this.getRevision(id) };
    }

    const clamped = clamp(Number(weight), 0, 1);
    if (Math.abs(clamped - existing.weight) <= 1e-9) {
      return {
        ok: true,
        changed: false,
        id,
        reference: cloneReference(existing),
        revision: this.getRevision(id),
      };
    }

    const updated = {
      image_png_base64: existing.image_png_base64,
      mode: existing.mode,
      weight: clamped,
    };
    this._entries.set(id, updated);
    const revision = this._bumpRevision(id);
    const snapshot = cloneReference(updated);
    this._emit('material:reference:weight', { id, weight: clamped, reference: snapshot, revision });
    return {
      ok: true,
      changed: true,
      id,
      reference: snapshot,
      revision,
    };
  }

  /**
   * Update only the mode (`'style' | 'texture' | 'pattern'`) for an existing per-material reference.
   */
  setMode(materialId, mode) {
    const id = normalizeMaterialId(materialId);
    if (!id) {
      return { ok: false, reason: 'invalid_material_id', id: materialId };
    }
    const existing = this._entries.get(id);
    if (!existing) {
      return { ok: false, reason: 'not_found', id, revision: this.getRevision(id) };
    }
    const candidate = typeof mode === 'string' ? mode.trim().toLowerCase() : '';
    if (!VALID_MODE_SET.has(candidate)) {
      return { ok: false, reason: 'invalid_mode', id, revision: this.getRevision(id) };
    }
    if (candidate === existing.mode) {
      return {
        ok: true,
        changed: false,
        id,
        reference: cloneReference(existing),
        revision: this.getRevision(id),
      };
    }

    const updated = {
      image_png_base64: existing.image_png_base64,
      mode: candidate,
      weight: existing.weight,
    };
    this._entries.set(id, updated);
    const revision = this._bumpRevision(id);
    const snapshot = cloneReference(updated);
    this._emit('material:reference:mode', { id, mode: candidate, reference: snapshot, revision });
    return {
      ok: true,
      changed: true,
      id,
      reference: snapshot,
      revision,
    };
  }

  /**
   * Strictly monotonic per-material mutation revision for auto-preview staleness tracking.
   */
  getRevision(materialId) {
    const id = normalizeMaterialId(materialId);
    if (!id) return 0;
    return this._revisions.get(id) || 0;
  }

  getGlobalRevision() {
    return this._globalRevision;
  }

  listMaterialIds() {
    return Array.from(this._entries.keys()).sort();
  }

  /**
   * Build the per-material `reference_image` API field with strict unsupported-server protection.
   *
   * When `serverSupportsReference === false` (or `capabilities.reference_image.supported === false`),
   * returns `{ reference_image: null, applied: false, blocked: true, warning, promotesToGlobal: false }`
   * so the UI notifies the user and NEVER falls back to applying a per-material image globally.
   */
  buildApiMaterialField(
    materialId,
    { serverSupportsReference = true, capabilities = null } = {}
  ) {
    const id = normalizeMaterialId(materialId);
    const ref = this.get(id);
    const supportedByCaps = !(
      capabilities &&
      capabilities.reference_image &&
      capabilities.reference_image.supported === false
    );
    const supported = serverSupportsReference !== false && supportedByCaps;

    if (!ref) {
      return {
        reference_image: null,
        applied: false,
        blocked: false,
        warning: null,
        promotesToGlobal: false,
      };
    }

    if (!supported) {
      return {
        reference_image: null,
        applied: false,
        blocked: true,
        warning: `Reference image for material "${id}" cannot be applied because the connected server does not support reference images. It was not applied globally.`,
        promotesToGlobal: false,
      };
    }

    return {
      reference_image: {
        image_png_base64: ref.image_png_base64,
        mode: ref.mode,
        weight: ref.weight,
      },
      applied: true,
      blocked: false,
      warning: null,
      promotesToGlobal: false,
    };
  }

  /**
   * Enrich an exported API materials array with per-material `reference_image` fields while
   * collecting unsupported-server warnings and guaranteeing zero global fallback leakage.
   */
  buildApiMaterialsOverlay(
    materials,
    { serverSupportsReference = true, capabilities = null } = {}
  ) {
    const list = Array.isArray(materials) ? materials : [];
    const warnings = [];
    const blockedMaterialIds = [];
    const enriched = list.map((mat) => {
      const matId = mat && typeof mat.id === 'string' ? mat.id : '';
      const fieldResult = this.buildApiMaterialField(matId, {
        serverSupportsReference,
        capabilities,
      });
      if (fieldResult.blocked) {
        blockedMaterialIds.push(matId);
        if (fieldResult.warning) warnings.push(fieldResult.warning);
      }
      return {
        ...mat,
        reference_image: fieldResult.reference_image,
      };
    });
    return {
      materials: enriched,
      warnings,
      blockedMaterialIds,
      promotesToGlobal: false,
    };
  }

  /**
   * Deterministic, secret-free JSON serialization for `.assetink.json` persistence.
   */
  toJSON() {
    const byMaterialId = {};
    for (const id of this.listMaterialIds()) {
      byMaterialId[id] = cloneReference(this._entries.get(id));
    }
    return {
      version: 1,
      byMaterialId,
    };
  }

  /**
   * Restore registry entries from JSON with full backward compatibility for legacy v1 projects.
   *
   * Accepts:
   * - `null` / `undefined` / `{}` (legacy v1 project without per-material references -> empty)
   * - `{ version: 1, byMaterialId: { [materialId]: ref } }` (output of `toJSON()`)
   * - Palette object `{ materials: [{ id, referenceImage? | reference_image? }, ...], materialReferences? }`
   * - Plain array of material objects `[{ id, referenceImage? | reference_image? }, ...]`
   */
  fromJSON(data, { silent = false } = {}) {
    const nextEntries = new Map();

    const ingestCandidate = (rawId, rawRef) => {
      const id = normalizeMaterialId(rawId);
      if (!id || rawRef === null || rawRef === undefined) return;
      const normalized = normalizeMaterialReference(rawRef);
      if (normalized) {
        nextEntries.set(id, normalized);
      }
    };

    if (Array.isArray(data)) {
      for (const mat of data) {
        if (mat && typeof mat === 'object') {
          const ref = mat.referenceImage !== undefined ? mat.referenceImage : mat.reference_image;
          ingestCandidate(mat.id, ref);
        }
      }
    } else if (data && typeof data === 'object') {
      const source =
        data.palette && typeof data.palette === 'object' && !Array.isArray(data.palette)
          ? data.palette
          : data;
      if (
        source.byMaterialId &&
        typeof source.byMaterialId === 'object' &&
        !Array.isArray(source.byMaterialId)
      ) {
        for (const [id, rawRef] of Object.entries(source.byMaterialId)) {
          ingestCandidate(id, rawRef);
        }
      }
      if (source.materialReferences && typeof source.materialReferences === 'object') {
        const nested = source.materialReferences.byMaterialId || source.materialReferences;
        if (nested && typeof nested === 'object' && !Array.isArray(nested)) {
          for (const [id, rawRef] of Object.entries(nested)) {
            ingestCandidate(id, rawRef);
          }
        }
      }
      if (Array.isArray(source.materials)) {
        for (const mat of source.materials) {
          if (mat && typeof mat === 'object') {
            const ref = mat.referenceImage !== undefined ? mat.referenceImage : mat.reference_image;
            ingestCandidate(mat.id, ref);
          }
        }
      }
    }

    const touchedIds = new Set([...this._entries.keys(), ...nextEntries.keys()]);
    for (const id of touchedIds) {
      const prev = this._entries.get(id) || null;
      const next = nextEntries.get(id) || null;
      if (!referencesEqual(prev, next)) {
        this._bumpRevision(id);
      }
    }

    this._entries = nextEntries;
    if (!silent) {
      this._emit('material:reference:restore', {
        materialIds: this.listMaterialIds(),
        globalRevision: this._globalRevision,
      });
    }
    return this;
  }

  static fromJSON(data) {
    return new MaterialReferenceRegistry(data);
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit(type, detail) {
    for (const listener of this._listeners) {
      listener({ type, detail });
    }
  }
}

/**
 * Compute a deterministic, compact fingerprint of per-material references for ONLY the
 * materials present on a layer.
 *
 * - Accepts an array/Set of material objects (`{ id, ... }`) or material ID strings.
 * - Order-independent, immune to material renames and duplicate RGB colors.
 * - Contains zero raw Base64 image data.
 * - Updating or clearing `mat_lace` changes ONLY layers whose `materials` list includes
 *   `mat_lace`, leaving wood-only or metal-only layers completely unaffected.
 */
export function computeMaterialReferenceFingerprint(materials, registry = null) {
  if (!materials) {
    return 'matref:none';
  }

  const byId = new Map();
  for (const item of materials) {
    if (typeof item === 'string') {
      const id = normalizeMaterialId(item);
      if (id && !byId.has(id)) {
        byId.set(id, null);
      }
    } else if (item && typeof item === 'object') {
      const id = normalizeMaterialId(item.id);
      if (id && !byId.has(id)) {
        const inlineRef =
          item.referenceImage !== undefined ? item.referenceImage : item.reference_image;
        byId.set(id, inlineRef || null);
      }
    }
  }

  if (byId.size === 0) {
    return 'matref:none';
  }

  const sortedIds = Array.from(byId.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const entries = [];
  for (const id of sortedIds) {
    let ref = null;
    if (registry && typeof registry.get === 'function') {
      ref = registry.get(id);
    } else if (byId.get(id)) {
      ref = normalizeMaterialReference(byId.get(id));
    }

    if (!ref) {
      entries.push([id, null]);
    } else {
      const b64 = ref.image_png_base64;
      entries.push([
        id,
        ref.mode,
        Math.round(ref.weight * 1e6) / 1e6,
        b64.length,
        fnv1aHex(b64),
        djb2XorHex(b64),
      ]);
    }
  }

  return `matref:${JSON.stringify(entries)}`;
}
