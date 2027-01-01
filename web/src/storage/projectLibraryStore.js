/**
 * Browser Project Library Storage & `.assetink.json` Interop (Issue #93).
 *
 * Guarantees:
 * - Zero external dependencies; pure ES module compatible with Chrome, Safari, and Node.js.
 * - Pluggable persistence adapters:
 *     1. Browser IndexedDB (`createIndexedDbProjectLibraryAdapter`)
 *     2. Deterministic in-memory / private-mode fallback (`createMemoryProjectLibraryAdapter`)
 * - Strict security invariant: NEVER stores GPU server URLs, auth tokens, session tokens,
 *   Studio nonces, credentials, or transient preview/job state inside saved project records.
 * - Atomic validation & writes: corrupt project records throw a clean typed error without
 *   mutating any other project or active canvas state; failed saves leave prior stored data intact.
 * - Full CRUD (`listProjects`, `createProject`, `getProject`, `saveProject`, `renameProject`,
 *   `duplicateProject`, `deleteProject`) + delete confirmation metadata + `.assetink.json` interop.
 */

import {
  PROJECT_FORMAT,
  PROJECT_SCHEMA_VERSION,
  PROJECT_FILE_EXTENSION,
  FORBIDDEN_PROJECT_KEYS,
  ProjectValidationError,
  assertProjectContainsNoSecretsOrTransient,
  serializeProject,
  validateAndParseProject,
} from './projectFormat.js';
import { buildProjectFilename } from './projectStorage.js';
import {
  VALID_INTERIOR_ALPHA_MODES,
  DEFAULT_INTERIOR_ALPHA_MODE,
  VALID_CROP_DETAIL_MODES,
  DEFAULT_CROP_DETAIL_MODE,
  VALID_SYNTHESIS_MODES,
  DEFAULT_SYNTHESIS_MODE,
} from '../editor/generationSettingsStore.js';

export const PROJECT_LIBRARY_DB_NAME = 'assetink-project-library';
export const PROJECT_LIBRARY_STORE_NAME = 'projects';
export const PROJECT_LIBRARY_DB_VERSION = 1;
export const MAX_PROJECT_NAME_LENGTH = 120;
export const MAX_THUMBNAIL_DATA_URL_BYTES = 4 * 1024 * 1024;

const ALLOWED_RECORD_KEYS = Object.freeze([
  'id',
  'name',
  'createdAt',
  'updatedAt',
  'thumbnailDataUrl',
  'width',
  'height',
  'layerCount',
  'projectJson',
]);

const THUMBNAIL_DATA_URL_PATTERN = /^data:image\/(?:png|jpeg|jpg|webp);base64,[A-Za-z0-9+/]+={0,2}$/;

function normalizeKeyForSecurityCheck(key) {
  return String(key || '')
    .toLowerCase()
    .replace(/[-_\s]/g, '');
}

const EXTRA_FORBIDDEN_LIBRARY_KEYS = [
  'sessionToken',
  'session_token',
  'studioSession',
  'studio_session',
  'studioNonce',
  'studio_nonce',
  'nonce',
  'gpuUrl',
  'gpu_url',
  'gpuServerUrl',
  'gpu_server_url',
  'gpuServer',
  'gpu_server',
  'endpoint',
  'endpointUrl',
  'endpoint_url',
  'hostUrl',
  'host_url',
  'baseUrl',
  'base_url',
  'apiUrl',
  'api_url',
  'tunnelUrl',
  'tunnel_url',
  'sshHost',
  'ssh_host',
  'sshKey',
  'ssh_key',
  'privateKey',
  'private_key',
  'accessToken',
  'access_token',
  'refreshToken',
  'refresh_token',
  'bearer',
  'cookie',
  'cookies',
  'auth',
  'authHeader',
  'auth_header',
  'passwd',
  'xAssetInkToken',
  'x_assetink_token',
  'x-assetink-token',
  'xAssetInkSession',
  'x_assetink_session',
  'x-assetink-session',
  'connection',
  'connectionState',
  'connection_state',
];

export const FORBIDDEN_LIBRARY_KEYS = Object.freeze(
  new Set([...FORBIDDEN_PROJECT_KEYS, ...EXTRA_FORBIDDEN_LIBRARY_KEYS])
);

const NORMALIZED_FORBIDDEN_KEYS = Object.freeze(
  new Set(Array.from(FORBIDDEN_LIBRARY_KEYS, normalizeKeyForSecurityCheck))
);

export class ProjectLibraryError extends Error {
  constructor(code, message, details = null) {
    super(message);
    this.name = 'ProjectLibraryError';
    this.code = code;
    this.details = details;
  }
}

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function isForbiddenKey(key) {
  if (FORBIDDEN_LIBRARY_KEYS.has(key)) return true;
  return NORMALIZED_FORBIDDEN_KEYS.has(normalizeKeyForSecurityCheck(key));
}

function resolveIsoTimestamp(nowFn) {
  const raw = typeof nowFn === 'function' ? nowFn() : new Date();
  if (raw instanceof Date) {
    const ms = raw.getTime();
    if (!Number.isFinite(ms)) {
      throw new ProjectLibraryError('INVALID_TIMESTAMP', 'Clock returned an invalid Date.');
    }
    return raw.toISOString();
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    return new Date(raw).toISOString();
  }
  if (typeof raw === 'string' && raw.trim()) {
    const parsed = Date.parse(raw);
    if (Number.isFinite(parsed)) {
      return new Date(parsed).toISOString();
    }
  }
  return new Date().toISOString();
}

function createDefaultProjectIdFactory() {
  let seq = 0;
  return () => {
    seq += 1;
    const ts = Date.now().toString(36);
    const rand = Math.floor(Math.random() * 0xffffff)
      .toString(16)
      .padStart(6, '0');
    return `proj_${ts}_${seq.toString(36)}_${rand}`;
  };
}

/**
 * Normalize and validate a project display name.
 */
export function normalizeProjectName(name) {
  if (typeof name !== 'string') {
    throw new ProjectLibraryError('INVALID_PROJECT_NAME', 'Project name must be a non-empty string.');
  }
  const trimmed = name.trim();
  if (!trimmed) {
    throw new ProjectLibraryError('INVALID_PROJECT_NAME', 'Project name cannot be empty.');
  }
  if (trimmed.length > MAX_PROJECT_NAME_LENGTH) {
    throw new ProjectLibraryError(
      'INVALID_PROJECT_NAME',
      `Project name must be at most ${MAX_PROJECT_NAME_LENGTH} characters.`
    );
  }
  return trimmed;
}

/**
 * Validate an optional thumbnail data URL. Rejects remote HTTP(S) URLs and non-image schemes
 * so external server URLs or unsafe schemes can never leak into saved library records.
 */
export function validateThumbnailDataUrl(thumbnailDataUrl) {
  if (thumbnailDataUrl === null || thumbnailDataUrl === undefined || thumbnailDataUrl === '') {
    return null;
  }
  if (typeof thumbnailDataUrl !== 'string') {
    throw new ProjectLibraryError(
      'INVALID_THUMBNAIL',
      'Thumbnail must be a data:image/(png|jpeg|webp);base64,... string or null.'
    );
  }
  const trimmed = thumbnailDataUrl.trim();
  if (trimmed.length > MAX_THUMBNAIL_DATA_URL_BYTES) {
    throw new ProjectLibraryError(
      'INVALID_THUMBNAIL',
      'Thumbnail data URL exceeds the maximum allowed size.'
    );
  }
  if (!THUMBNAIL_DATA_URL_PATTERN.test(trimmed)) {
    throw new ProjectLibraryError(
      'INVALID_THUMBNAIL',
      'Thumbnail must be a valid inline image data URL (PNG, JPEG, or WebP) and never a remote URL.'
    );
  }
  return trimmed;
}

/**
 * Recursively strip any forbidden transient, GPU server URL, token, session, or credential keys
 * from an arbitrary object tree without mutating the caller's original object.
 */
export function stripForbiddenKeysDeep(value) {
  if (Array.isArray(value)) {
    return value.map((item) => stripForbiddenKeysDeep(item));
  }
  if (!isPlainObject(value)) {
    return value;
  }
  const out = {};
  for (const key of Object.keys(value)) {
    if (isForbiddenKey(key)) {
      continue;
    }
    out[key] = stripForbiddenKeysDeep(value[key]);
  }
  return out;
}

/**
 * Inspect an object or parsed JSON tree for any forbidden secret, URL, token, or transient keys.
 */
export function inspectForForbiddenSecrets(value) {
  const violations = [];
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
      if (isForbiddenKey(key)) {
        violations.push(nextPath);
      }
      visit(node[key], nextPath);
    }
  };
  visit(value, '');
  return {
    clean: violations.length === 0,
    violations,
  };
}

/**
 * Assert that a library record (both outer metadata and inner projectJson) contains zero
 * GPU server URLs, auth tokens, session tokens, credentials, or forbidden transient keys.
 */
export function assertRecordContainsNoSecrets(record) {
  if (!isPlainObject(record)) {
    throw new ProjectLibraryError('INVALID_RECORD', 'Project record must be a plain object.');
  }
  const allowedSet = new Set(ALLOWED_RECORD_KEYS);
  for (const key of Object.keys(record)) {
    if (isForbiddenKey(key) || !allowedSet.has(key)) {
      throw new ProjectLibraryError(
        'FORBIDDEN_SECRET_DATA',
        `Project library record contains disallowed field "${key}".`,
        { field: key }
      );
    }
  }
  if (record.thumbnailDataUrl !== null && record.thumbnailDataUrl !== undefined) {
    validateThumbnailDataUrl(record.thumbnailDataUrl);
  }

  let parsedProject;
  try {
    parsedProject = JSON.parse(record.projectJson);
  } catch {
    throw new ProjectLibraryError(
      'CORRUPT_PROJECT_RECORD',
      'Stored project JSON is corrupted and could not be parsed.'
    );
  }

  const secretCheck = inspectForForbiddenSecrets(parsedProject);
  if (!secretCheck.clean) {
    throw new ProjectLibraryError(
      'FORBIDDEN_SECRET_DATA',
      `Project contains forbidden secret or transient keys: ${secretCheck.violations.join(', ')}`,
      { violations: secretCheck.violations }
    );
  }
  assertProjectContainsNoSecretsOrTransient(parsedProject);
  return true;
}

/**
 * Reconstruct a canonical, secret-free `assetink-project` v1 plain object strictly from
 * the allowlisted validated output of `validateAndParseProject()`.
 */
function buildCanonicalProjectObject(validated, { savedAt = null } = {}) {
  const rawMatRefsById =
    validated.palette.materialReferences &&
    isPlainObject(validated.palette.materialReferences.byMaterialId)
      ? validated.palette.materialReferences.byMaterialId
      : null;
  const canonicalMatRefsById = {};
  if (rawMatRefsById) {
    for (const matId of Object.keys(rawMatRefsById).sort()) {
      const ref = rawMatRefsById[matId];
      if (ref && typeof ref.image_png_base64 === 'string' && ref.image_png_base64) {
        canonicalMatRefsById[matId] = {
          image_png_base64: ref.image_png_base64,
          mode: ref.mode,
          weight: ref.weight,
        };
      }
    }
  }
  const hasCanonicalMatRefs = Object.keys(canonicalMatRefsById).length > 0;

  const canonical = {
    format: PROJECT_FORMAT,
    schema_version: PROJECT_SCHEMA_VERSION,
    saved_at: savedAt || validated.savedAt || new Date().toISOString(),
    canvas: {
      width: validated.width,
      height: validated.height,
    },
    active_layer_id: validated.activeLayerId,
    layer_seq: validated.layerSeq,
    layers: validated.layers.map((layer) => ({
      layer_id: layer.layerId,
      name: layer.name,
      visible: layer.visible,
      opacity: layer.opacity,
      auto_preview_enabled: layer.autoPreviewEnabled,
      edit_revision: layer.editRevision,
      drawing_png_base64: layer.drawingPngBase64,
      committed_png_base64: layer.committedPngBase64,
      semantic_mask_u16_base64: layer.semanticMaskBase64,
    })),
    region_mask_png_base64: validated.regionMaskPngBase64 || null,
    palette: {
      version: 1,
      idSeq: validated.palette.idSeq,
      maskIndexSeq: validated.palette.maskIndexSeq,
      globalPrompt: validated.palette.globalPrompt,
      negativePrompt: validated.palette.negativePrompt,
      referenceImage: validated.palette.referenceImage
        ? {
            image_png_base64: validated.palette.referenceImage.image_png_base64,
            mode: validated.palette.referenceImage.mode,
            weight: validated.palette.referenceImage.weight,
          }
        : null,
      activeMaterialId: validated.palette.activeMaterialId,
      materials: validated.palette.materials.map((m) => ({
        id: m.id,
        maskIndex: m.maskIndex,
        name: m.name,
        prompt: m.prompt,
        color: m.color,
        palette_colors: m.paletteColors.slice(),
        opacity: m.opacity,
      })),
      ...(hasCanonicalMatRefs
        ? { materialReferences: { version: 1, byMaterialId: canonicalMatRefsById } }
        : {}),
    },
  };

  if (validated.settings) {
    const s = {};
    if (validated.settings.manualFinishScope !== undefined) {
      s.manual_finish_scope = validated.settings.manualFinishScope;
    }
    if (validated.settings.autoPreviewIntervalMs !== undefined) {
      s.auto_preview_interval_ms = validated.settings.autoPreviewIntervalMs;
    }
    if (validated.settings.generationStrength !== undefined) {
      s.generation_strength = validated.settings.generationStrength;
    }
    s.interior_alpha_mode = VALID_INTERIOR_ALPHA_MODES.includes(
      validated.settings.interiorAlphaMode
    )
      ? validated.settings.interiorAlphaMode
      : DEFAULT_INTERIOR_ALPHA_MODE;
    s.crop_detail_mode = VALID_CROP_DETAIL_MODES.includes(
      validated.settings.cropDetailMode
    )
      ? validated.settings.cropDetailMode
      : DEFAULT_CROP_DETAIL_MODE;
    s.synthesis_mode = VALID_SYNTHESIS_MODES.includes(
      validated.settings.synthesisMode
    )
      ? validated.settings.synthesisMode
      : DEFAULT_SYNTHESIS_MODE;
    if (validated.settings.showPreviews !== undefined) {
      s.show_previews = validated.settings.showPreviews;
    }
    if (validated.settings.showSemanticOverlay !== undefined) {
      s.show_semantic_overlay = validated.settings.showSemanticOverlay;
    }
    if (validated.settings.brush) {
      const b = {};
      if (validated.settings.brush.size !== undefined) b.size = validated.settings.brush.size;
      if (validated.settings.brush.opacity !== undefined) b.opacity = validated.settings.brush.opacity;
      if (validated.settings.brush.color !== undefined) b.color = validated.settings.brush.color;
      if (validated.settings.brush.pressureAffectsSize !== undefined) {
        b.pressure_affects_size = validated.settings.brush.pressureAffectsSize;
      }
      s.brush = b;
    }
    canonical.settings = s;
  }

  assertProjectContainsNoSecretsOrTransient(canonical);
  return canonical;
}

function isAssetInkAppInstance(value) {
  return Boolean(
    value &&
      typeof value === 'object' &&
      value.engine &&
      value.layerStore &&
      value.paletteStore &&
      typeof value.layerStore.getLayers === 'function'
  );
}

/**
 * Normalize, sanitize (stripping forbidden secrets/URLs/transient data), and validate
 * project input (plain object, JSON string, library record, or live AssetInk app instance).
 */
export function sanitizeAndValidateProjectData(
  projectData,
  { savedAt = null, rejectForbiddenSecrets = false, errorCode = 'INVALID_PROJECT_DATA' } = {}
) {
  let rawObject;
  if (isAssetInkAppInstance(projectData)) {
    rawObject = serializeProject(projectData, { savedAt });
  } else if (typeof projectData === 'string') {
    if (!projectData.trim()) {
      throw new ProjectLibraryError(errorCode, 'Project JSON is empty.', {
        validationCode: 'EMPTY_FILE',
      });
    }
    try {
      rawObject = JSON.parse(projectData);
    } catch {
      throw new ProjectLibraryError(errorCode, 'Project JSON is corrupted or invalid.', {
        validationCode: 'INVALID_JSON',
      });
    }
  } else if (isPlainObject(projectData)) {
    if (typeof projectData.projectJson === 'string' && projectData.format !== PROJECT_FORMAT) {
      return sanitizeAndValidateProjectData(projectData.projectJson, {
        savedAt,
        rejectForbiddenSecrets,
        errorCode,
      });
    }
    rawObject = projectData;
  } else {
    throw new ProjectLibraryError(errorCode, 'Project data must be a JSON string or plain object.', {
      validationCode: 'INVALID_INPUT',
    });
  }

  if (!isPlainObject(rawObject)) {
    throw new ProjectLibraryError(errorCode, 'Project root must be a JSON object.', {
      validationCode: 'INVALID_ROOT',
    });
  }

  if (rejectForbiddenSecrets) {
    const check = inspectForForbiddenSecrets(rawObject);
    if (!check.clean) {
      throw new ProjectLibraryError(
        'FORBIDDEN_SECRET_DATA',
        `Project contains forbidden secret or transient keys: ${check.violations.join(', ')}`,
        { violations: check.violations }
      );
    }
  }

  const stripped = stripForbiddenKeysDeep(rawObject);
  const parsed = validateAndParseProject(stripped);
  if (!parsed.ok) {
    throw new ProjectLibraryError(errorCode, parsed.message, {
      validationCode: parsed.code,
      validationDetails: parsed.details || null,
    });
  }

  const canonical = buildCanonicalProjectObject(parsed.project, { savedAt });
  const projectJson = JSON.stringify(canonical);

  return {
    canonical,
    validated: parsed.project,
    projectJson,
    width: parsed.project.width,
    height: parsed.project.height,
    layerCount: parsed.project.layers.length,
  };
}

/**
 * Import a `.assetink.json` text bundle, stripping any forbidden secrets/URLs/transient keys
 * and validating full schema + PNG integrity via `projectFormat.js`.
 */
export function importProjectFileJson(jsonText, { name = '', savedAt = null } = {}) {
  if (typeof jsonText !== 'string') {
    throw new ProjectLibraryError(
      'CORRUPT_PROJECT_FILE',
      'Imported project file content must be a JSON string.',
      { validationCode: 'INVALID_INPUT' }
    );
  }
  const normalized = sanitizeAndValidateProjectData(jsonText, {
    savedAt,
    errorCode: 'CORRUPT_PROJECT_FILE',
  });

  const resolvedName =
    typeof name === 'string' && name.trim()
      ? normalizeProjectName(
          name
            .trim()
            .replace(/\.assetink\.json$/i, '')
            .replace(/\.json$/i, '')
        )
      : 'Imported Project';

  return {
    name: resolvedName,
    width: normalized.width,
    height: normalized.height,
    layerCount: normalized.layerCount,
    project: normalized.canonical,
    validatedProject: normalized.validated,
    projectJson: normalized.projectJson,
  };
}

/**
 * Export project data into a lossless, secret-free `.assetink.json` JSON string
 * preserving 100% compatibility with `projectFormat.js` and `projectStorage.js`.
 */
export function exportProjectFileJson(projectData, { pretty = true, savedAt = null } = {}) {
  const normalized = sanitizeAndValidateProjectData(projectData, {
    savedAt,
    errorCode: 'INVALID_PROJECT_DATA',
  });
  return pretty ? JSON.stringify(normalized.canonical, null, 2) : normalized.projectJson;
}

/**
 * Build explicit UI delete-confirmation metadata showing the exact project name and
 * clarifying that exported `.assetink.json` files on disk are never deleted.
 */
export function createDeleteConfirmationPrompt(projectMeta) {
  if (!projectMeta || typeof projectMeta.id !== 'string' || typeof projectMeta.name !== 'string') {
    throw new ProjectLibraryError(
      'INVALID_PROJECT_DATA',
      'Delete confirmation prompt requires a project with id and name.'
    );
  }
  return {
    projectId: projectMeta.id,
    projectName: projectMeta.name,
    title: `Delete "${projectMeta.name}"?`,
    message: `Delete "${projectMeta.name}" from the browser project library? Exported ${PROJECT_FILE_EXTENSION} files on your computer will not be deleted.`,
    confirmLabel: 'Delete Project',
    cancelLabel: 'Cancel',
    externalFilesPreserved: true,
    confirmationToken: Object.freeze({
      projectId: projectMeta.id,
      projectName: projectMeta.name,
      confirmed: true,
    }),
  };
}

function cloneRecord(record) {
  return {
    id: record.id,
    name: record.name,
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
    thumbnailDataUrl: record.thumbnailDataUrl ?? null,
    width: record.width,
    height: record.height,
    layerCount: record.layerCount,
    projectJson: record.projectJson,
  };
}

function toProjectSummary(record, { includeProjectJson = false } = {}) {
  const summary = {
    id: record.id,
    name: record.name,
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
    thumbnailDataUrl: record.thumbnailDataUrl ?? null,
    width: Number.isInteger(record.width) ? record.width : 0,
    height: Number.isInteger(record.height) ? record.height : 0,
    layerCount: Number.isInteger(record.layerCount) ? record.layerCount : 0,
    byteLength: typeof record.projectJson === 'string' ? record.projectJson.length : 0,
  };
  if (includeProjectJson) {
    summary.projectJson = record.projectJson;
  }
  return summary;
}

function compareProjectsNewestFirst(a, b) {
  const aUpdated = Date.parse(a.updatedAt || '') || 0;
  const bUpdated = Date.parse(b.updatedAt || '') || 0;
  if (bUpdated !== aUpdated) return bUpdated - aUpdated;
  const aCreated = Date.parse(a.createdAt || '') || 0;
  const bCreated = Date.parse(b.createdAt || '') || 0;
  if (bCreated !== aCreated) return bCreated - aCreated;
  return String(a.id).localeCompare(String(b.id));
}

/**
 * Deterministic in-memory persistence adapter for Node tests and private-mode browser fallback.
 * Stores serialized JSON strings inside `backingMap` so callers cannot mutate persisted records
 * by reference, and sharing `backingMap` across store instances simulates browser restarts.
 */
export function createMemoryProjectLibraryAdapter({ backingMap = null, initialRecords = null } = {}) {
  const map = backingMap instanceof Map ? backingMap : new Map();

  if (Array.isArray(initialRecords)) {
    for (const rec of initialRecords) {
      if (rec && typeof rec.id === 'string') {
        map.set(rec.id, JSON.stringify(rec));
      }
    }
  }

  return {
    name: 'memory',
    backingMap: map,
    async getAll() {
      const list = [];
      for (const raw of map.values()) {
        try {
          const parsed = typeof raw === 'string' ? JSON.parse(raw) : raw;
          if (parsed && typeof parsed === 'object') {
            list.push({ ...parsed });
          }
        } catch {
          // Skip unparseable outer wrapper while leaving individual records inspectable via get(id).
        }
      }
      return list;
    },
    async get(id) {
      if (!map.has(id)) return null;
      const raw = map.get(id);
      if (typeof raw === 'string') {
        try {
          return JSON.parse(raw);
        } catch {
          throw new ProjectLibraryError(
            'CORRUPT_PROJECT_RECORD',
            `Stored record for project "${id}" is corrupted.`,
            { projectId: id }
          );
        }
      }
      return raw ? { ...raw } : null;
    },
    async put(record) {
      if (!record || typeof record.id !== 'string' || !record.id) {
        throw new ProjectLibraryError('INVALID_RECORD', 'Record must include a valid id.');
      }
      const serialized = JSON.stringify(record);
      map.set(record.id, serialized);
    },
    async delete(id) {
      return map.delete(id);
    },
    async clear() {
      map.clear();
    },
    exportSnapshot() {
      const out = {};
      for (const [k, v] of map.entries()) {
        out[k] = v;
      }
      return out;
    },
    importSnapshot(snapshot) {
      map.clear();
      if (snapshot && typeof snapshot === 'object') {
        for (const [k, v] of Object.entries(snapshot)) {
          map.set(k, typeof v === 'string' ? v : JSON.stringify(v));
        }
      }
    },
    close() {},
  };
}

function mapStorageError(err, fallbackCode, fallbackMessage) {
  if (err instanceof ProjectLibraryError) return err;
  const name = err && err.name ? String(err.name) : '';
  if (name === 'QuotaExceededError') {
    return new ProjectLibraryError(
      'STORAGE_QUOTA_EXCEEDED',
      'Browser storage quota exceeded. Free space or export projects as .assetink.json files.',
      { causeName: name }
    );
  }
  return new ProjectLibraryError(
    fallbackCode,
    err && err.message ? err.message : fallbackMessage,
    { causeName: name || null }
  );
}

/**
 * Browser IndexedDB persistence adapter for Chrome and Safari.
 * Uses atomic readwrite transactions so failed writes preserve the previous stored record.
 */
export function createIndexedDbProjectLibraryAdapter({
  dbName = PROJECT_LIBRARY_DB_NAME,
  storeName = PROJECT_LIBRARY_STORE_NAME,
  dbVersion = PROJECT_LIBRARY_DB_VERSION,
  indexedDB: idbFactory = typeof globalThis !== 'undefined' ? globalThis.indexedDB : null,
} = {}) {
  let dbPromise = null;
  let openDb = null;

  function openDatabase() {
    if (!idbFactory || typeof idbFactory.open !== 'function') {
      return Promise.reject(
        new ProjectLibraryError(
          'STORAGE_UNAVAILABLE',
          'IndexedDB is not available in this environment.'
        )
      );
    }
    if (openDb) return Promise.resolve(openDb);
    if (dbPromise) return dbPromise;

    dbPromise = new Promise((resolve, reject) => {
      let request;
      try {
        request = idbFactory.open(dbName, dbVersion);
      } catch (err) {
        dbPromise = null;
        reject(mapStorageError(err, 'STORAGE_UNAVAILABLE', 'Failed to open IndexedDB.'));
        return;
      }

      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(storeName)) {
          const store = db.createObjectStore(storeName, { keyPath: 'id' });
          store.createIndex('updatedAt', 'updatedAt', { unique: false });
        }
      };

      request.onblocked = () => {
        // Keep waiting; other tabs should close cleanly on versionchange.
      };

      request.onerror = () => {
        dbPromise = null;
        reject(
          mapStorageError(request.error, 'STORAGE_UNAVAILABLE', 'Failed to open IndexedDB database.')
        );
      };

      request.onsuccess = () => {
        const db = request.result;
        openDb = db;
        db.onversionchange = () => {
          db.close();
          if (openDb === db) openDb = null;
          dbPromise = null;
        };
        db.onclose = () => {
          if (openDb === db) openDb = null;
          dbPromise = null;
        };
        resolve(db);
      };
    });

    return dbPromise;
  }

  async function runTransaction(mode, action, fallbackCode, fallbackMessage) {
    const db = await openDatabase();
    return new Promise((resolve, reject) => {
      let settled = false;
      let resultValue;
      let tx;
      try {
        tx = db.transaction(storeName, mode);
      } catch (err) {
        reject(mapStorageError(err, fallbackCode, fallbackMessage));
        return;
      }

      const store = tx.objectStore(storeName);

      tx.oncomplete = () => {
        if (!settled) {
          settled = true;
          resolve(resultValue);
        }
      };
      tx.onerror = () => {
        if (!settled) {
          settled = true;
          reject(mapStorageError(tx.error, fallbackCode, fallbackMessage));
        }
      };
      tx.onabort = () => {
        if (!settled) {
          settled = true;
          reject(mapStorageError(tx.error, fallbackCode, fallbackMessage));
        }
      };

      try {
        const req = action(store);
        if (req) {
          req.onsuccess = () => {
            resultValue = req.result;
          };
          req.onerror = () => {
            // Handled via transaction onerror/onabort for atomic rollback semantics.
          };
        }
      } catch (err) {
        try {
          tx.abort();
        } catch {
          // Ignore secondary abort errors.
        }
        if (!settled) {
          settled = true;
          reject(mapStorageError(err, fallbackCode, fallbackMessage));
        }
      }
    });
  }

  return {
    name: 'indexeddb',
    dbName,
    storeName,
    async getAll() {
      const rows = await runTransaction(
        'readonly',
        (store) => store.getAll(),
        'STORAGE_READ_FAILED',
        'Failed to list projects from IndexedDB.'
      );
      return Array.isArray(rows) ? rows.map((r) => ({ ...r })) : [];
    },
    async get(id) {
      const row = await runTransaction(
        'readonly',
        (store) => store.get(id),
        'STORAGE_READ_FAILED',
        `Failed to read project "${id}" from IndexedDB.`
      );
      return row ? { ...row } : null;
    },
    async put(record) {
      const payload = cloneRecord(record);
      await runTransaction(
        'readwrite',
        (store) => store.put(payload),
        'STORAGE_WRITE_FAILED',
        `Failed to save project "${payload.id}" to IndexedDB.`
      );
    },
    async delete(id) {
      const existed = await this.get(id);
      if (!existed) return false;
      await runTransaction(
        'readwrite',
        (store) => store.delete(id),
        'STORAGE_WRITE_FAILED',
        `Failed to delete project "${id}" from IndexedDB.`
      );
      return true;
    },
    async clear() {
      await runTransaction(
        'readwrite',
        (store) => store.clear(),
        'STORAGE_WRITE_FAILED',
        'Failed to clear project library in IndexedDB.'
      );
    },
    close() {
      if (openDb) {
        openDb.close();
        openDb = null;
      }
      dbPromise = null;
    },
  };
}

/**
 * Create the best persistence adapter for the current runtime:
 * uses IndexedDB when available and falls back cleanly to an in-memory adapter
 * in headless Node environments or restricted private-browsing contexts.
 */
export function createDefaultProjectLibraryAdapter(options = {}) {
  const idb =
    options.indexedDB !== undefined
      ? options.indexedDB
      : typeof globalThis !== 'undefined'
        ? globalThis.indexedDB
        : null;
  if (idb && typeof idb.open === 'function') {
    const primary = createIndexedDbProjectLibraryAdapter({ ...options, indexedDB: idb });
    let fallback = null;
    const withFallback = async (method, ...args) => {
      if (fallback) return fallback[method](...args);
      try {
        return await primary[method](...args);
      } catch (err) {
        if (err instanceof ProjectLibraryError && err.code === 'STORAGE_UNAVAILABLE') {
          fallback = createMemoryProjectLibraryAdapter(options);
          return fallback[method](...args);
        }
        throw err;
      }
    };
    return {
      get name() {
        return fallback ? fallback.name : primary.name;
      },
      getAll: () => withFallback('getAll'),
      get: (id) => withFallback('get', id),
      put: (record) => withFallback('put', record),
      delete: (id) => withFallback('delete', id),
      clear: () => withFallback('clear'),
      close() {
        primary.close();
        if (fallback) fallback.close();
      },
    };
  }
  return createMemoryProjectLibraryAdapter(options);
}

function buildUniqueDuplicateName(baseName, existingNames) {
  const cleanBase = baseName.trim();
  const existingSet = new Set(existingNames.map((n) => String(n).trim().toLowerCase()));
  const firstCandidate = `${cleanBase} Copy`;
  if (!existingSet.has(firstCandidate.toLowerCase())) {
    return firstCandidate.slice(0, MAX_PROJECT_NAME_LENGTH);
  }
  for (let i = 2; i < 1000; i += 1) {
    const candidate = `${cleanBase} Copy ${i}`;
    if (!existingSet.has(candidate.toLowerCase())) {
      return candidate.slice(0, MAX_PROJECT_NAME_LENGTH);
    }
  }
  return `${cleanBase.slice(0, MAX_PROJECT_NAME_LENGTH - 10)} Copy ${Date.now().toString(36)}`;
}

/**
 * Project Library Store managing browser-persisted AssetInk projects with thumbnails,
 * timestamps, strict secret isolation, corrupt-record protection, and `.assetink.json` interop.
 */
export class ProjectLibraryStore {
  constructor({
    adapter = null,
    now = () => new Date(),
    idFactory = null,
  } = {}) {
    this._adapter = adapter || createDefaultProjectLibraryAdapter();
    this._now = now;
    this._idFactory = typeof idFactory === 'function' ? idFactory : createDefaultProjectIdFactory();
    this._listeners = new Set();
  }

  get adapterName() {
    return this._adapter.name || 'custom';
  }

  subscribe(listener) {
    if (typeof listener !== 'function') {
      throw new TypeError('ProjectLibraryStore.subscribe requires a function listener.');
    }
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

  async _allocateUniqueId(preferredId = null) {
    if (preferredId !== null && preferredId !== undefined) {
      if (typeof preferredId !== 'string' || !preferredId.trim()) {
        throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
      }
      const id = preferredId.trim();
      const existing = await this._adapter.get(id);
      if (existing) {
        throw new ProjectLibraryError('DUPLICATE_PROJECT_ID', `Project "${id}" already exists.`);
      }
      return id;
    }

    for (let attempt = 0; attempt < 16; attempt += 1) {
      const candidate = String(this._idFactory()).trim();
      if (!candidate) continue;
      const existing = await this._adapter.get(candidate);
      if (!existing) return candidate;
    }
    throw new ProjectLibraryError('ID_GENERATION_FAILED', 'Failed to allocate a unique project ID.');
  }

  /**
   * List all projects sorted newest `updatedAt` first.
   */
  async listProjects({ includeProjectJson = false } = {}) {
    const records = await this._adapter.getAll();
    const sorted = records
      .filter((r) => r && typeof r.id === 'string' && r.id)
      .sort(compareProjectsNewestFirst);
    return sorted.map((r) => toProjectSummary(r, { includeProjectJson }));
  }

  /**
   * Create and persist a brand-new project record.
   * Strips any GPU URLs, tokens, credentials, or transient fields before saving.
   */
  async createProject({ name, projectData, thumbnailDataUrl = null, id = null } = {}) {
    const cleanName = normalizeProjectName(name);
    const cleanThumb = validateThumbnailDataUrl(thumbnailDataUrl);
    const timestamp = resolveIsoTimestamp(this._now);

    const normalized = sanitizeAndValidateProjectData(projectData, {
      savedAt: timestamp,
      errorCode: 'INVALID_PROJECT_DATA',
    });

    const projectId = await this._allocateUniqueId(id);

    const record = {
      id: projectId,
      name: cleanName,
      createdAt: timestamp,
      updatedAt: timestamp,
      thumbnailDataUrl: cleanThumb,
      width: normalized.width,
      height: normalized.height,
      layerCount: normalized.layerCount,
      projectJson: normalized.projectJson,
    };

    assertRecordContainsNoSecrets(record);

    try {
      await this._adapter.put(record);
    } catch (err) {
      throw mapStorageError(err, 'STORAGE_WRITE_FAILED', `Failed to create project "${cleanName}".`);
    }

    const result = cloneRecord(record);
    this._emit('project:create', { project: toProjectSummary(result) });
    return result;
  }

  /**
   * Load and strictly validate a stored project by ID via `projectFormat.js`.
   * Corrupt records throw a typed `ProjectLibraryError('CORRUPT_PROJECT_RECORD', ...)`
   * without mutating this record, any other project, or active canvas state.
   */
  async getProject(id) {
    if (typeof id !== 'string' || !id.trim()) {
      throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
    }

    let rawRecord;
    try {
      rawRecord = await this._adapter.get(id);
    } catch (err) {
      if (err instanceof ProjectLibraryError) throw err;
      throw mapStorageError(err, 'STORAGE_READ_FAILED', `Failed to load project "${id}".`);
    }

    if (!rawRecord) {
      throw new ProjectLibraryError('PROJECT_NOT_FOUND', `Project "${id}" was not found.`, {
        projectId: id,
      });
    }

    if (!isPlainObject(rawRecord) || typeof rawRecord.projectJson !== 'string') {
      throw new ProjectLibraryError(
        'CORRUPT_PROJECT_RECORD',
        `Project "${id}" is missing valid projectJson data.`,
        { projectId: id, validationCode: 'MISSING_PROJECT_JSON' }
      );
    }

    let parsedJson;
    try {
      parsedJson = JSON.parse(rawRecord.projectJson);
    } catch {
      throw new ProjectLibraryError(
        'CORRUPT_PROJECT_RECORD',
        `Project "${id}" JSON is corrupted (truncated or invalid syntax).`,
        { projectId: id, validationCode: 'INVALID_JSON' }
      );
    }

    const secretCheck = inspectForForbiddenSecrets(parsedJson);
    if (!secretCheck.clean) {
      throw new ProjectLibraryError(
        'FORBIDDEN_SECRET_DATA',
        `Project "${id}" contains disallowed secret or transient fields: ${secretCheck.violations.join(', ')}`,
        { projectId: id, violations: secretCheck.violations }
      );
    }

    const validatedResult = validateAndParseProject(parsedJson);
    if (!validatedResult.ok) {
      throw new ProjectLibraryError(
        'CORRUPT_PROJECT_RECORD',
        `Project "${id}" failed integrity validation: ${validatedResult.message}`,
        {
          projectId: id,
          validationCode: validatedResult.code,
          validationDetails: validatedResult.details || null,
        }
      );
    }

    const cleanRecord = {
      id: rawRecord.id,
      name: typeof rawRecord.name === 'string' && rawRecord.name.trim() ? rawRecord.name.trim() : id,
      createdAt: rawRecord.createdAt,
      updatedAt: rawRecord.updatedAt,
      thumbnailDataUrl:
        rawRecord.thumbnailDataUrl === null || rawRecord.thumbnailDataUrl === undefined
          ? null
          : validateThumbnailDataUrl(rawRecord.thumbnailDataUrl),
      width: validatedResult.project.width,
      height: validatedResult.project.height,
      layerCount: validatedResult.project.layers.length,
      projectJson: rawRecord.projectJson,
    };

    return {
      ...cleanRecord,
      project: buildCanonicalProjectObject(validatedResult.project),
      validatedProject: validatedResult.project,
    };
  }

  /**
   * Atomically update an existing project record.
   * Any validation or storage write failure preserves the previously stored record untouched.
   */
  async saveProject(id, { name = undefined, projectData = undefined, thumbnailDataUrl = undefined } = {}) {
    if (typeof id !== 'string' || !id.trim()) {
      throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
    }

    const existing = await this._adapter.get(id);
    if (!existing) {
      throw new ProjectLibraryError('PROJECT_NOT_FOUND', `Project "${id}" was not found.`, {
        projectId: id,
      });
    }

    const timestamp = resolveIsoTimestamp(this._now);
    const nextName = name !== undefined ? normalizeProjectName(name) : normalizeProjectName(existing.name);
    const nextThumb =
      thumbnailDataUrl !== undefined
        ? validateThumbnailDataUrl(thumbnailDataUrl)
        : existing.thumbnailDataUrl ?? null;

    let nextProjectJson = existing.projectJson;
    let nextWidth = existing.width;
    let nextHeight = existing.height;
    let nextLayerCount = existing.layerCount;

    if (projectData !== undefined) {
      const normalized = sanitizeAndValidateProjectData(projectData, {
        savedAt: timestamp,
        errorCode: 'INVALID_PROJECT_DATA',
      });
      nextProjectJson = normalized.projectJson;
      nextWidth = normalized.width;
      nextHeight = normalized.height;
      nextLayerCount = normalized.layerCount;
    } else {
      // Re-validate existing projectJson when saving metadata-only update so corrupt records aren't silently re-signed.
      const normalized = sanitizeAndValidateProjectData(existing.projectJson, {
        savedAt: timestamp,
        errorCode: 'CORRUPT_PROJECT_RECORD',
      });
      nextProjectJson = normalized.projectJson;
      nextWidth = normalized.width;
      nextHeight = normalized.height;
      nextLayerCount = normalized.layerCount;
    }

    const nextRecord = {
      id: existing.id,
      name: nextName,
      createdAt: existing.createdAt || timestamp,
      updatedAt: timestamp,
      thumbnailDataUrl: nextThumb,
      width: nextWidth,
      height: nextHeight,
      layerCount: nextLayerCount,
      projectJson: nextProjectJson,
    };

    assertRecordContainsNoSecrets(nextRecord);

    try {
      await this._adapter.put(nextRecord);
    } catch (err) {
      throw mapStorageError(err, 'STORAGE_WRITE_FAILED', `Failed to save project "${nextName}".`);
    }

    const result = cloneRecord(nextRecord);
    this._emit('project:save', { project: toProjectSummary(result) });
    return result;
  }

  /**
   * Rename a single project without touching its artwork or any other project.
   */
  async renameProject(id, newName) {
    if (typeof id !== 'string' || !id.trim()) {
      throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
    }
    const cleanName = normalizeProjectName(newName);

    const existing = await this._adapter.get(id);
    if (!existing) {
      throw new ProjectLibraryError('PROJECT_NOT_FOUND', `Project "${id}" was not found.`, {
        projectId: id,
      });
    }

    const timestamp = resolveIsoTimestamp(this._now);
    const updatedRecord = {
      id: existing.id,
      name: cleanName,
      createdAt: existing.createdAt || timestamp,
      updatedAt: timestamp,
      thumbnailDataUrl: existing.thumbnailDataUrl ?? null,
      width: existing.width,
      height: existing.height,
      layerCount: existing.layerCount,
      projectJson: existing.projectJson,
    };

    assertRecordContainsNoSecrets(updatedRecord);

    try {
      await this._adapter.put(updatedRecord);
    } catch (err) {
      throw mapStorageError(err, 'STORAGE_WRITE_FAILED', `Failed to rename project "${id}".`);
    }

    const result = cloneRecord(updatedRecord);
    this._emit('project:rename', { project: toProjectSummary(result), previousName: existing.name });
    return result;
  }

  /**
   * Deep-clone an existing project under a brand-new project ID, completely isolated from the original.
   */
  async duplicateProject(id, { newName = undefined } = {}) {
    const source = await this.getProject(id);
    const existingList = await this.listProjects();
    const resolvedName =
      newName !== undefined
        ? normalizeProjectName(newName)
        : buildUniqueDuplicateName(
            source.name,
            existingList.map((p) => p.name)
          );

    const timestamp = resolveIsoTimestamp(this._now);
    const clonedCanonical = buildCanonicalProjectObject(source.validatedProject, {
      savedAt: timestamp,
    });
    const newId = await this._allocateUniqueId();

    const duplicateRecord = {
      id: newId,
      name: resolvedName,
      createdAt: timestamp,
      updatedAt: timestamp,
      thumbnailDataUrl: source.thumbnailDataUrl,
      width: source.width,
      height: source.height,
      layerCount: source.layerCount,
      projectJson: JSON.stringify(clonedCanonical),
    };

    assertRecordContainsNoSecrets(duplicateRecord);

    try {
      await this._adapter.put(duplicateRecord);
    } catch (err) {
      throw mapStorageError(err, 'STORAGE_WRITE_FAILED', `Failed to duplicate project "${source.name}".`);
    }

    const result = cloneRecord(duplicateRecord);
    this._emit('project:duplicate', {
      sourceId: source.id,
      project: toProjectSummary(result),
    });
    return result;
  }

  /**
   * Prepare explicit UI delete-confirmation metadata displaying the exact project name
   * before deleting a project from the browser library.
   */
  async prepareDeleteConfirmation(id) {
    if (typeof id !== 'string' || !id.trim()) {
      throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
    }
    const existing = await this._adapter.get(id);
    if (!existing) {
      throw new ProjectLibraryError('PROJECT_NOT_FOUND', `Project "${id}" was not found.`, {
        projectId: id,
      });
    }
    return createDeleteConfirmationPrompt({
      id: existing.id,
      name: typeof existing.name === 'string' && existing.name.trim() ? existing.name.trim() : existing.id,
    });
  }

  /**
   * Delete ONLY the target project record from the browser library.
   * Never touches other projects and never touches exported `.assetink.json` files on disk.
   * Supports explicit confirmation token, expectedName check, or async `onConfirmDelete(prompt)` callback.
   */
  async deleteProject(
    id,
    {
      confirmed = undefined,
      confirmation = null,
      expectedName = undefined,
      requireConfirmation = false,
      onConfirmDelete = null,
    } = {}
  ) {
    if (typeof id !== 'string' || !id.trim()) {
      throw new ProjectLibraryError('INVALID_PROJECT_ID', 'Project id must be a non-empty string.');
    }

    const existing = await this._adapter.get(id);
    if (!existing) {
      throw new ProjectLibraryError('PROJECT_NOT_FOUND', `Project "${id}" was not found.`, {
        projectId: id,
      });
    }

    const targetName =
      typeof existing.name === 'string' && existing.name.trim() ? existing.name.trim() : existing.id;
    const prompt = createDeleteConfirmationPrompt({ id: existing.id, name: targetName });

    if (confirmed === false) {
      return {
        deleted: false,
        cancelled: true,
        id: existing.id,
        name: targetName,
        externalFilesTouched: false,
        prompt,
      };
    }

    if (expectedName !== undefined && String(expectedName).trim() !== targetName) {
      throw new ProjectLibraryError(
        'DELETE_CONFIRMATION_MISMATCH',
        `Delete confirmation name did not match project "${targetName}".`,
        { projectId: existing.id, expectedName: targetName }
      );
    }

    if (confirmation !== null && confirmation !== undefined) {
      const validToken =
        isPlainObject(confirmation) &&
        confirmation.confirmed === true &&
        confirmation.projectId === existing.id &&
        confirmation.projectName === targetName;
      if (!validToken) {
        throw new ProjectLibraryError(
          'DELETE_CONFIRMATION_MISMATCH',
          `Delete confirmation metadata does not match project "${targetName}".`,
          { projectId: existing.id, expectedName: targetName }
        );
      }
    }

    if (typeof onConfirmDelete === 'function') {
      const approved = await onConfirmDelete(prompt);
      if (!approved) {
        return {
          deleted: false,
          cancelled: true,
          id: existing.id,
          name: targetName,
          externalFilesTouched: false,
          prompt,
        };
      }
    } else if (requireConfirmation && confirmed !== true && !confirmation) {
      throw new ProjectLibraryError(
        'DELETE_CONFIRMATION_REQUIRED',
        `Explicit confirmation is required before deleting "${targetName}".`,
        { projectId: existing.id, prompt }
      );
    }

    try {
      await this._adapter.delete(id);
    } catch (err) {
      throw mapStorageError(err, 'STORAGE_WRITE_FAILED', `Failed to delete project "${targetName}".`);
    }

    const result = {
      deleted: true,
      cancelled: false,
      id: existing.id,
      name: targetName,
      externalFilesTouched: false,
      prompt,
    };
    this._emit('project:delete', result);
    return result;
  }

  /**
   * Import a `.assetink.json` text bundle directly into the browser project library.
   */
  async importProjectFileJson(jsonText, { name = '', thumbnailDataUrl = null, id = null } = {}) {
    const imported = importProjectFileJson(jsonText, { name });
    return this.createProject({
      id,
      name: imported.name,
      projectData: imported.project,
      thumbnailDataUrl,
    });
  }

  /**
   * Export a library project as a lossless, secret-free `.assetink.json` string with suggested filename.
   */
  async exportProjectFileJson(id, { pretty = true } = {}) {
    const record = await this.getProject(id);
    const jsonText = exportProjectFileJson(record.project, { pretty });
    return {
      id: record.id,
      name: record.name,
      filename: buildProjectFilename(record.name),
      jsonText,
    };
  }

  close() {
    if (this._adapter && typeof this._adapter.close === 'function') {
      this._adapter.close();
    }
    this._listeners.clear();
  }
}
