/**
 * Browser-side `request_id` latency correlation & telemetry tracker for Issue #149.
 *
 * Design guarantees:
 * - Pure, zero-dependency ES module using a monotonic clock (`performance.now()` by default,
 *   or an injectable clock for deterministic tests). Client and server monotonic clocks are
 *   NEVER cross-subtracted.
 * - Tracks per-`request_id` lifecycle timestamps (`editAtMs`, `sendAtMs`, `receiveAtMs`,
 *   `displayAtMs`), `mode` (`preview` | `finish` | `stream_preview`), `referenceMode`
 *   (`none` | `global` | `material` | `multi_material`), correlated `serverTimings`,
 *   and `superseded` (`true` | `false`).
 * - Strictly separates periodic auto-preview wait (`queueWaitBeforeSendMs = sendAtMs - editAtMs`)
 *   from active request latency (`sendToDisplayMs = displayAtMs - sendAtMs`) and total
 *   user-perceived latency (`editToDisplayMs = displayAtMs - editAtMs`).
 * - Computes summary statistics (`first`, `warmMedian`, `warmMax`, `warmP95`, `deltaVsNoRef`)
 *   strictly separated by generation mode (`autoPreview` vs `manualFinish` vs `streamPreview`)
 *   and `referenceMode`.
 * - Never stores raw Base64 image payloads or server credentials.
 */

export const TELEMETRY_MODES = Object.freeze({
  PREVIEW: 'preview',
  FINISH: 'finish',
  STREAM_PREVIEW: 'stream_preview',
});

export const VALID_TELEMETRY_MODES = Object.freeze([
  TELEMETRY_MODES.PREVIEW,
  TELEMETRY_MODES.FINISH,
  TELEMETRY_MODES.STREAM_PREVIEW,
]);

export const REFERENCE_MODES = Object.freeze({
  NONE: 'none',
  GLOBAL: 'global',
  MATERIAL: 'material',
  MULTI_MATERIAL: 'multi_material',
});

export const VALID_REFERENCE_MODES = Object.freeze([
  REFERENCE_MODES.NONE,
  REFERENCE_MODES.GLOBAL,
  REFERENCE_MODES.MATERIAL,
  REFERENCE_MODES.MULTI_MATERIAL,
]);

export const TELEMETRY_OUTCOMES = Object.freeze({
  PENDING: 'pending',
  APPLIED: 'applied',
  SUPERSEDED: 'superseded',
  CANCELLED: 'cancelled',
  FAILED: 'failed',
});

export const DEFAULT_MAX_RECORDS = 500;
export const WARM_TARGET_SEND_TO_DISPLAY_MS = 5000;

const VALID_MODE_SET = new Set(VALID_TELEMETRY_MODES);
const VALID_REF_MODE_SET = new Set(VALID_REFERENCE_MODES);

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function roundMs(value) {
  if (!isFiniteNumber(value)) return null;
  return Math.round(value * 1000) / 1000;
}

function fnv1aHex(text) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function hasNonEmptyBase64(refObj) {
  if (!refObj || typeof refObj !== 'object') return false;
  const b64 =
    typeof refObj.image_png_base64 === 'string'
      ? refObj.image_png_base64
      : typeof refObj.imagePngBase64 === 'string'
        ? refObj.imagePngBase64
        : '';
  return b64.length > 0;
}

function extractRefDigestParts(refObj) {
  if (!hasNonEmptyBase64(refObj)) return null;
  const b64 =
    typeof refObj.image_png_base64 === 'string'
      ? refObj.image_png_base64
      : refObj.imagePngBase64;
  const mode = typeof refObj.mode === 'string' ? refObj.mode : 'style';
  const weight = isFiniteNumber(Number(refObj.weight)) ? Number(refObj.weight).toFixed(3) : '0.600';
  return `${mode}:${weight}:${b64.length}:${fnv1aHex(b64)}`;
}

/**
 * Normalize a generation mode into `'preview' | 'finish' | 'stream_preview'`.
 */
export function normalizeTelemetryMode(mode, fallback = TELEMETRY_MODES.PREVIEW) {
  if (typeof mode === 'string') {
    const trimmed = mode.trim().toLowerCase();
    if (VALID_MODE_SET.has(trimmed)) {
      return trimmed;
    }
    if (trimmed === 'auto_preview' || trimmed === 'poll_5s' || trimmed === 'low_latency_sdxl') {
      return TELEMETRY_MODES.PREVIEW;
    }
    if (trimmed === 'manual_finish') {
      return TELEMETRY_MODES.FINISH;
    }
    if (trimmed === 'stream_diffusion') {
      return TELEMETRY_MODES.STREAM_PREVIEW;
    }
  }
  return VALID_MODE_SET.has(fallback) ? fallback : TELEMETRY_MODES.PREVIEW;
}

/**
 * Normalize a reference mode into `'none' | 'global' | 'material' | 'multi_material'`.
 */
export function normalizeReferenceMode(mode, fallback = REFERENCE_MODES.NONE) {
  if (typeof mode === 'string') {
    const trimmed = mode.trim().toLowerCase();
    if (VALID_REF_MODE_SET.has(trimmed)) {
      return trimmed;
    }
    if (trimmed === 'no_ref' || trimmed === 'noref') {
      return REFERENCE_MODES.NONE;
    }
    if (trimmed === 'global_1ref') {
      return REFERENCE_MODES.GLOBAL;
    }
    if (trimmed === 'material_1ref') {
      return REFERENCE_MODES.MATERIAL;
    }
    if (trimmed === 'multi_material_2ref') {
      return REFERENCE_MODES.MULTI_MATERIAL;
    }
  }
  return VALID_REF_MODE_SET.has(fallback) ? fallback : REFERENCE_MODES.NONE;
}

/**
 * Classify a request payload, server `applied_settings` block, or live `{ layer, paletteStore }`
 * into `'none' | 'global' | 'material' | 'multi_material'` without retaining raw Base64 data.
 */
export function classifyReferenceMode(source) {
  if (!source) return REFERENCE_MODES.NONE;
  if (typeof source === 'string') {
    return normalizeReferenceMode(source, REFERENCE_MODES.NONE);
  }
  if (typeof source !== 'object') {
    return REFERENCE_MODES.NONE;
  }

  // Case 1: Live editor stores `{ layer, paletteStore }`
  if (source.paletteStore && typeof source.paletteStore === 'object') {
    const ps = source.paletteStore;
    const layer = source.layer || null;
    const registry =
      typeof ps.getMaterialReferenceRegistry === 'function'
        ? ps.getMaterialReferenceRegistry()
        : null;
    let perMaterialCount = 0;

    if (registry && typeof registry.has === 'function') {
      let candidateMaterials =
        typeof ps.getMaterials === 'function' ? ps.getMaterials() : [];
      if (
        layer &&
        layer.semanticMask &&
        typeof layer.semanticMask.getPresentMaskIndices === 'function'
      ) {
        const present = layer.semanticMask.getPresentMaskIndices();
        if (present && present.size > 0) {
          candidateMaterials = candidateMaterials.filter((m) => present.has(m.maskIndex));
        } else {
          candidateMaterials = [];
        }
      }
      for (const mat of candidateMaterials) {
        if (mat && typeof mat.id === 'string' && registry.has(mat.id)) {
          perMaterialCount += 1;
        }
      }
    }

    if (perMaterialCount >= 2) return REFERENCE_MODES.MULTI_MATERIAL;
    if (perMaterialCount === 1) return REFERENCE_MODES.MATERIAL;
    if (hasNonEmptyBase64(ps.referenceImage)) return REFERENCE_MODES.GLOBAL;
    return REFERENCE_MODES.NONE;
  }

  // Case 2: Server `applied_settings` telemetry summary
  if (
    typeof source.per_material_reference_count === 'number' ||
    typeof source.global_reference_applied === 'boolean'
  ) {
    const perMatCount = Number(source.per_material_reference_count) || 0;
    if (perMatCount >= 2) return REFERENCE_MODES.MULTI_MATERIAL;
    if (perMatCount === 1) return REFERENCE_MODES.MATERIAL;
    if (source.global_reference_applied === true) return REFERENCE_MODES.GLOBAL;
    return REFERENCE_MODES.NONE;
  }

  // Case 3: POST /generate payload (`reference_image` + `materials[].reference | reference_image`)
  let perMaterialCount = 0;
  if (Array.isArray(source.materials)) {
    for (const mat of source.materials) {
      if (!mat || typeof mat !== 'object') continue;
      if (hasNonEmptyBase64(mat.reference) || hasNonEmptyBase64(mat.reference_image)) {
        perMaterialCount += 1;
      }
    }
  } else if (source.materialReferences && typeof source.materialReferences === 'object') {
    for (const refObj of Object.values(source.materialReferences)) {
      if (hasNonEmptyBase64(refObj)) {
        perMaterialCount += 1;
      }
    }
  }

  if (perMaterialCount >= 2) return REFERENCE_MODES.MULTI_MATERIAL;
  if (perMaterialCount === 1) return REFERENCE_MODES.MATERIAL;
  if (hasNonEmptyBase64(source.reference_image) || hasNonEmptyBase64(source.referenceImage)) {
    return REFERENCE_MODES.GLOBAL;
  }
  return REFERENCE_MODES.NONE;
}

/**
 * Compute a compact, secret-free fingerprint key identifying the active reference image set
 * so cold 1st calls after adding or replacing a reference are distinguished from warm repeats.
 */
export function computeReferenceKey(source) {
  if (!source || typeof source !== 'object') return null;

  const parts = [];

  if (source.paletteStore && typeof source.paletteStore === 'object') {
    const ps = source.paletteStore;
    const layer = source.layer || null;
    const globalSig = extractRefDigestParts(ps.referenceImage);
    if (globalSig) parts.push(`global=${globalSig}`);

    const registry =
      typeof ps.getMaterialReferenceRegistry === 'function'
        ? ps.getMaterialReferenceRegistry()
        : null;
    if (registry && typeof registry.get === 'function') {
      let candidateMaterials =
        typeof ps.getMaterials === 'function' ? ps.getMaterials() : [];
      if (
        layer &&
        layer.semanticMask &&
        typeof layer.semanticMask.getPresentMaskIndices === 'function'
      ) {
        const present = layer.semanticMask.getPresentMaskIndices();
        candidateMaterials =
          present && present.size > 0
            ? candidateMaterials.filter((m) => present.has(m.maskIndex))
            : [];
      }
      const matParts = [];
      for (const mat of candidateMaterials) {
        if (!mat || typeof mat.id !== 'string') continue;
        const sig = extractRefDigestParts(registry.get(mat.id));
        if (sig) matParts.push(`mat:${mat.id}=${sig}`);
      }
      matParts.sort();
      parts.push(...matParts);
    }
    return parts.length > 0 ? parts.join('|') : 'none';
  }

  const globalSig = extractRefDigestParts(source.reference_image || source.referenceImage);
  if (globalSig) parts.push(`global=${globalSig}`);

  if (Array.isArray(source.materials)) {
    const matParts = [];
    for (const mat of source.materials) {
      if (!mat || typeof mat !== 'object' || typeof mat.id !== 'string') continue;
      const sig = extractRefDigestParts(mat.reference || mat.reference_image);
      if (sig) matParts.push(`mat:${mat.id}=${sig}`);
    }
    matParts.sort();
    parts.push(...matParts);
  }

  return parts.length > 0 ? parts.join('|') : 'none';
}

/**
 * Sanitize correlated server timings into a flat, safe dictionary of finite numbers / booleans.
 * Preserves core stage timings (`queue_ms`, `preprocess_ms`, `gpu_ms`, `encode_ms`, `total_ms`)
 * and any forward-compatible IP-Adapter / reference cache timings without retaining strings/blobs.
 */
export function sanitizeServerTimings(timings) {
  if (!timings || typeof timings !== 'object' || Array.isArray(timings)) {
    return null;
  }
  const out = {};
  let hasAny = false;
  for (const [key, value] of Object.entries(timings)) {
    if (typeof key !== 'string' || !key) continue;
    if (isFiniteNumber(value)) {
      out[key] = roundMs(value);
      hasAny = true;
    } else if (typeof value === 'boolean') {
      out[key] = value;
      hasAny = true;
    }
  }
  return hasAny ? out : null;
}

function sanitizeAppliedSettings(appliedSettings) {
  if (!appliedSettings || typeof appliedSettings !== 'object' || Array.isArray(appliedSettings)) {
    return null;
  }
  const out = {};
  const scalarKeys = [
    'mode',
    'backend',
    'reference_image_supported',
    'reference_image_applied',
    'reference_image_method',
    'global_reference_applied',
    'per_material_reference_count',
    'regional_pass_count',
    'stream_preview_applied',
    'stream_fallback_reason',
  ];
  for (const key of scalarKeys) {
    if (appliedSettings[key] !== undefined) {
      out[key] = appliedSettings[key];
    }
  }
  if (
    appliedSettings.material_references_applied &&
    typeof appliedSettings.material_references_applied === 'object' &&
    !Array.isArray(appliedSettings.material_references_applied)
  ) {
    const cleanMatRefs = {};
    for (const [matId, entry] of Object.entries(appliedSettings.material_references_applied)) {
      if (!entry || typeof entry !== 'object') continue;
      cleanMatRefs[matId] = {
        source: typeof entry.source === 'string' ? entry.source : 'none',
        mode: typeof entry.mode === 'string' ? entry.mode : null,
        weight: isFiniteNumber(entry.weight) ? roundMs(entry.weight) : null,
      };
    }
    out.material_references_applied = cleanMatRefs;
  }
  return Object.keys(out).length > 0 ? out : null;
}

/**
 * Compute linear-interpolated percentile matching AssetInk's timing helpers.
 */
export function computePercentile(values, percentile) {
  if (!Array.isArray(values) || values.length === 0) return null;
  const sorted = values.filter(isFiniteNumber).sort((a, b) => a - b);
  if (sorted.length === 0) return null;
  if (sorted.length === 1) return roundMs(sorted[0]);
  const rank = (percentile / 100) * (sorted.length - 1);
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  const frac = rank - low;
  return roundMs(sorted[low] + (sorted[high] - sorted[low]) * frac);
}

/**
 * Summarize a latency series into first (cold) and warm (`warmMedian`, `warmP95`, `warmMax`)
 * statistics plus optional `deltaVsNoRef` relative to a baseline summary.
 */
export function summarizeLatencySeries(
  coldValues,
  warmValues,
  { baseline = null, isBaseline = false } = {}
) {
  const finiteCold = (Array.isArray(coldValues) ? coldValues : []).filter(isFiniteNumber);
  const finiteWarm = (Array.isArray(warmValues) ? warmValues : []).filter(isFiniteNumber);
  const all = [...finiteCold, ...finiteWarm];

  const sortedWarm = finiteWarm.slice().sort((a, b) => a - b);
  const sortedAll = all.slice().sort((a, b) => a - b);

  const first = finiteCold.length > 0 ? roundMs(finiteCold[0]) : sortedAll.length > 0 ? roundMs(sortedAll[0]) : null;
  const warmMedian = sortedWarm.length > 0 ? computePercentile(sortedWarm, 50) : null;
  const warmP95 = sortedWarm.length > 0 ? computePercentile(sortedWarm, 95) : null;
  const warmMax = sortedWarm.length > 0 ? roundMs(sortedWarm[sortedWarm.length - 1]) : null;
  const warmMin = sortedWarm.length > 0 ? roundMs(sortedWarm[0]) : null;

  const overallMedian = sortedAll.length > 0 ? computePercentile(sortedAll, 50) : null;
  const overallP95 = sortedAll.length > 0 ? computePercentile(sortedAll, 95) : null;
  const overallMax = sortedAll.length > 0 ? roundMs(sortedAll[sortedAll.length - 1]) : null;

  let deltaVsNoRef = null;
  let firstDeltaVsNoRef = null;
  if (isBaseline) {
    deltaVsNoRef = warmMedian !== null ? 0 : null;
    firstDeltaVsNoRef = first !== null ? 0 : null;
  } else if (baseline) {
    if (warmMedian !== null && isFiniteNumber(baseline.warmMedian)) {
      deltaVsNoRef = roundMs(warmMedian - baseline.warmMedian);
    }
    if (first !== null && isFiniteNumber(baseline.first)) {
      firstDeltaVsNoRef = roundMs(first - baseline.first);
    }
  }

  return {
    count: all.length,
    coldCount: finiteCold.length,
    warmCount: sortedWarm.length,
    first,
    warmMedian,
    warmP95,
    warmMax,
    warmMin,
    overallMedian,
    overallP95,
    overallMax,
    deltaVsNoRef,
    firstDeltaVsNoRef,
  };
}

function countOutcomes(records) {
  const counts = {
    total: 0,
    applied: 0,
    superseded: 0,
    cancelled: 0,
    failed: 0,
    pending: 0,
  };
  for (const r of records) {
    counts.total += 1;
    if (r.superseded || r.outcome === TELEMETRY_OUTCOMES.SUPERSEDED) {
      counts.superseded += 1;
    } else if (r.outcome === TELEMETRY_OUTCOMES.APPLIED) {
      counts.applied += 1;
    } else if (r.outcome === TELEMETRY_OUTCOMES.CANCELLED) {
      counts.cancelled += 1;
    } else if (r.outcome === TELEMETRY_OUTCOMES.FAILED) {
      counts.failed += 1;
    } else {
      counts.pending += 1;
    }
  }
  return counts;
}

/**
 * Partition applied records chronologically into cold (first call / first call after reference change)
 * and warm (repeated strokes with the same active reference).
 */
function partitionColdAndWarmRecords(appliedRecords) {
  const cold = [];
  const warm = [];
  let prevRefKey = undefined;

  for (let i = 0; i < appliedRecords.length; i += 1) {
    const rec = appliedRecords[i];
    let isCold;
    if (typeof rec.isFirstForReference === 'boolean') {
      isCold = rec.isFirstForReference;
    } else if (i === 0) {
      isCold = true;
    } else if (rec.referenceKey && prevRefKey !== undefined && rec.referenceKey !== prevRefKey) {
      isCold = true;
    } else {
      isCold = false;
    }
    if (isCold) {
      cold.push(rec);
    } else {
      warm.push(rec);
    }
    if (rec.referenceKey) {
      prevRefKey = rec.referenceKey;
    }
  }
  return { cold, warm };
}

function buildMetricBundle(records, { baselineBundle = null, isBaseline = false } = {}) {
  const counts = countOutcomes(records);
  const applied = records.filter(
    (r) => !r.superseded && r.outcome === TELEMETRY_OUTCOMES.APPLIED
  );
  const { cold, warm } = partitionColdAndWarmRecords(applied);

  const pick = (list, extractor) => list.map(extractor).filter(isFiniteNumber);

  const sendToDisplayMs = summarizeLatencySeries(
    pick(cold, (r) => r.sendToDisplayMs),
    pick(warm, (r) => r.sendToDisplayMs),
    { baseline: baselineBundle ? baselineBundle.sendToDisplayMs : null, isBaseline }
  );
  const editToDisplayMs = summarizeLatencySeries(
    pick(cold, (r) => r.editToDisplayMs),
    pick(warm, (r) => r.editToDisplayMs),
    { baseline: baselineBundle ? baselineBundle.editToDisplayMs : null, isBaseline }
  );
  const queueWaitBeforeSendMs = summarizeLatencySeries(
    pick(cold, (r) => r.queueWaitBeforeSendMs),
    pick(warm, (r) => r.queueWaitBeforeSendMs),
    { baseline: baselineBundle ? baselineBundle.queueWaitBeforeSendMs : null, isBaseline }
  );
  const receiveToDisplayMs = summarizeLatencySeries(
    pick(cold, (r) => r.receiveToDisplayMs),
    pick(warm, (r) => r.receiveToDisplayMs),
    { baseline: baselineBundle ? baselineBundle.receiveToDisplayMs : null, isBaseline }
  );
  const serverTotalMs = summarizeLatencySeries(
    pick(cold, (r) => (r.serverTimings ? r.serverTimings.total_ms : null)),
    pick(warm, (r) => (r.serverTimings ? r.serverTimings.total_ms : null)),
    { baseline: baselineBundle ? baselineBundle.serverTotalMs : null, isBaseline }
  );
  const serverGpuMs = summarizeLatencySeries(
    pick(cold, (r) => (!r.serverIsTest && r.serverTimings ? r.serverTimings.gpu_ms : null)),
    pick(warm, (r) => (!r.serverIsTest && r.serverTimings ? r.serverTimings.gpu_ms : null)),
    { baseline: baselineBundle ? baselineBundle.serverGpuMs : null, isBaseline }
  );

  return {
    counts,
    first: sendToDisplayMs.first,
    warmMedian: sendToDisplayMs.warmMedian,
    warmP95: sendToDisplayMs.warmP95,
    warmMax: sendToDisplayMs.warmMax,
    deltaVsNoRef: sendToDisplayMs.deltaVsNoRef,
    firstDeltaVsNoRef: sendToDisplayMs.firstDeltaVsNoRef,
    meetsWarmTargetUnder5s:
      sendToDisplayMs.warmMedian !== null
        ? sendToDisplayMs.warmMedian < WARM_TARGET_SEND_TO_DISPLAY_MS
        : null,
    sendToDisplayMs,
    editToDisplayMs,
    queueWaitBeforeSendMs,
    receiveToDisplayMs,
    serverTotalMs,
    serverGpuMs,
  };
}

function buildModeGroupSummary(mode, modeRecords) {
  const byRefRecords = {
    [REFERENCE_MODES.NONE]: [],
    [REFERENCE_MODES.GLOBAL]: [],
    [REFERENCE_MODES.MATERIAL]: [],
    [REFERENCE_MODES.MULTI_MATERIAL]: [],
  };

  for (const rec of modeRecords) {
    const refMode = normalizeReferenceMode(rec.referenceMode, REFERENCE_MODES.NONE);
    byRefRecords[refMode].push(rec);
  }

  const noneSummary = {
    referenceMode: REFERENCE_MODES.NONE,
    ...buildMetricBundle(byRefRecords[REFERENCE_MODES.NONE], { isBaseline: true }),
  };

  const byReferenceMode = {
    [REFERENCE_MODES.NONE]: noneSummary,
    [REFERENCE_MODES.GLOBAL]: {
      referenceMode: REFERENCE_MODES.GLOBAL,
      ...buildMetricBundle(byRefRecords[REFERENCE_MODES.GLOBAL], { baselineBundle: noneSummary }),
    },
    [REFERENCE_MODES.MATERIAL]: {
      referenceMode: REFERENCE_MODES.MATERIAL,
      ...buildMetricBundle(byRefRecords[REFERENCE_MODES.MATERIAL], { baselineBundle: noneSummary }),
    },
    [REFERENCE_MODES.MULTI_MATERIAL]: {
      referenceMode: REFERENCE_MODES.MULTI_MATERIAL,
      ...buildMetricBundle(byRefRecords[REFERENCE_MODES.MULTI_MATERIAL], {
        baselineBundle: noneSummary,
      }),
    },
  };

  const overall = buildMetricBundle(modeRecords, { baselineBundle: noneSummary });

  return {
    mode,
    ...overall,
    byReferenceMode,
  };
}

/**
 * Pure aggregation over an array of latency records, separating `autoPreview` (`preview`),
 * `manualFinish` (`finish`), and `streamPreview` (`stream_preview`), with per-`referenceMode`
 * breakdowns and `deltaVsNoRef` computed strictly within the same mode group.
 */
export function computeReferenceLatencySummary(records) {
  const list = Array.isArray(records) ? records : [];
  const previewRecords = [];
  const finishRecords = [];
  const streamRecords = [];

  for (const rec of list) {
    if (!rec || typeof rec !== 'object') continue;
    const mode = normalizeTelemetryMode(rec.mode, TELEMETRY_MODES.PREVIEW);
    if (mode === TELEMETRY_MODES.FINISH) {
      finishRecords.push(rec);
    } else if (mode === TELEMETRY_MODES.STREAM_PREVIEW) {
      streamRecords.push(rec);
    } else {
      previewRecords.push(rec);
    }
  }

  const autoPreview = buildModeGroupSummary(TELEMETRY_MODES.PREVIEW, previewRecords);
  const manualFinish = buildModeGroupSummary(TELEMETRY_MODES.FINISH, finishRecords);
  const streamPreview = buildModeGroupSummary(TELEMETRY_MODES.STREAM_PREVIEW, streamRecords);

  return {
    clockSource: 'client:performance.now + server:monotonic (never cross-subtracted)',
    warmTargetSendToDisplayMs: WARM_TARGET_SEND_TO_DISPLAY_MS,
    counts: countOutcomes(list),
    autoPreview,
    manualFinish,
    streamPreview,
    byMode: {
      [TELEMETRY_MODES.PREVIEW]: autoPreview,
      [TELEMETRY_MODES.FINISH]: manualFinish,
      [TELEMETRY_MODES.STREAM_PREVIEW]: streamPreview,
    },
  };
}

function cloneRecord(rec) {
  if (!rec) return null;
  return {
    ...rec,
    serverTimings: rec.serverTimings ? { ...rec.serverTimings } : null,
    serverAppliedSettings: rec.serverAppliedSettings
      ? {
          ...rec.serverAppliedSettings,
          ...(rec.serverAppliedSettings.material_references_applied
            ? {
                material_references_applied: Object.fromEntries(
                  Object.entries(rec.serverAppliedSettings.material_references_applied).map(
                    ([k, v]) => [k, { ...v }]
                  )
                ),
              }
            : {}),
        }
      : null,
  };
}

/**
 * Browser-side per-`request_id` latency correlation & reference telemetry tracker.
 */
export class ReferenceLatencyTracker {
  constructor({ nowMs = defaultNowMs, maxRecords = DEFAULT_MAX_RECORDS } = {}) {
    if (typeof nowMs !== 'function') {
      throw new TypeError('ReferenceLatencyTracker nowMs option must be a function.');
    }
    this._nowMs = nowMs;
    this._maxRecords = Math.max(10, Number(maxRecords) || DEFAULT_MAX_RECORDS);
    this._recordsById = new Map();
    this._recordOrder = [];
    this._lastEditByLayer = new Map();
    this._lastEditGlobalMs = null;
    this._listeners = new Set();
  }

  _recomputeDurations(rec) {
    if (isFiniteNumber(rec.sendAtMs) && isFiniteNumber(rec.editAtMs)) {
      rec.queueWaitBeforeSendMs = roundMs(Math.max(0, rec.sendAtMs - rec.editAtMs));
    } else {
      rec.queueWaitBeforeSendMs = null;
    }

    if (isFiniteNumber(rec.receiveAtMs) && isFiniteNumber(rec.sendAtMs)) {
      rec.sendToReceiveMs = roundMs(Math.max(0, rec.receiveAtMs - rec.sendAtMs));
    } else {
      rec.sendToReceiveMs = null;
    }

    if (rec.superseded || !isFiniteNumber(rec.displayAtMs)) {
      rec.receiveToDisplayMs = null;
      rec.sendToDisplayMs = null;
      rec.editToDisplayMs = null;
      return;
    }

    rec.receiveToDisplayMs = isFiniteNumber(rec.receiveAtMs)
      ? roundMs(Math.max(0, rec.displayAtMs - rec.receiveAtMs))
      : null;
    rec.sendToDisplayMs = isFiniteNumber(rec.sendAtMs)
      ? roundMs(Math.max(0, rec.displayAtMs - rec.sendAtMs))
      : null;
    rec.editToDisplayMs = isFiniteNumber(rec.editAtMs)
      ? roundMs(Math.max(0, rec.displayAtMs - rec.editAtMs))
      : null;
  }

  _enforceRetention() {
    while (this._recordOrder.length > this._maxRecords) {
      const oldestId = this._recordOrder.shift();
      if (oldestId !== undefined) {
        this._recordsById.delete(oldestId);
      }
    }
  }

  _emit(eventType, record) {
    if (this._listeners.size === 0) return;
    const snap = record ? cloneRecord(record) : null;
    for (const listener of this._listeners) {
      listener({ type: eventType, record: snap });
    }
  }

  /**
   * Record the monotonic timestamp of a user edit (stroke, prompt, or reference change)
   * so subsequent `recordSend(...)` calls isolate periodic wait (`queueWaitBeforeSendMs`).
   */
  recordEdit({
    layerId = null,
    editRevision = null,
    editAtMs = this._nowMs(),
    referenceMode = undefined,
    referenceKey = undefined,
    projectId = null,
    projectSwitchEpoch = null,
  } = {}) {
    const ts = isFiniteNumber(editAtMs) ? roundMs(editAtMs) : roundMs(this._nowMs());
    this._lastEditGlobalMs = ts;
    const entry = {
      layerId: typeof layerId === 'string' && layerId ? layerId : null,
      editRevision: Number.isInteger(editRevision) ? editRevision : null,
      editAtMs: ts,
      referenceMode:
        referenceMode !== undefined ? normalizeReferenceMode(referenceMode) : null,
      referenceKey: typeof referenceKey === 'string' ? referenceKey : null,
      projectId: typeof projectId === 'string' ? projectId : null,
      projectSwitchEpoch: Number.isInteger(projectSwitchEpoch) ? projectSwitchEpoch : null,
    };
    if (entry.layerId) {
      this._lastEditByLayer.set(entry.layerId, entry);
    }
    return { ...entry };
  }

  /**
   * Record dispatch of a generation request keyed by `requestId`.
   */
  recordSend({
    requestId,
    mode = TELEMETRY_MODES.PREVIEW,
    referenceMode = undefined,
    referenceKey = undefined,
    payload = null,
    layerId = null,
    editRevision = null,
    projectId = null,
    projectSwitchEpoch = null,
    trigger = null,
    editAtMs = null,
    sendAtMs = this._nowMs(),
    serverIsTest = false,
    isFirstForReference = undefined,
  } = {}) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      throw new TypeError('recordSend requires a non-empty string requestId.');
    }
    const id = requestId.trim();
    const resolvedSendAt = isFiniteNumber(sendAtMs) ? roundMs(sendAtMs) : roundMs(this._nowMs());
    const resolvedLayerId =
      typeof layerId === 'string' && layerId
        ? layerId
        : payload && typeof payload.layer_id === 'string'
          ? payload.layer_id
          : null;
    const layerEdit = resolvedLayerId ? this._lastEditByLayer.get(resolvedLayerId) : null;

    let resolvedEditAt;
    if (isFiniteNumber(editAtMs)) {
      resolvedEditAt = roundMs(Math.min(editAtMs, resolvedSendAt));
    } else if (layerEdit && isFiniteNumber(layerEdit.editAtMs) && layerEdit.editAtMs <= resolvedSendAt) {
      resolvedEditAt = layerEdit.editAtMs;
    } else if (isFiniteNumber(this._lastEditGlobalMs) && this._lastEditGlobalMs <= resolvedSendAt) {
      resolvedEditAt = this._lastEditGlobalMs;
    } else {
      resolvedEditAt = resolvedSendAt;
    }

    const resolvedMode = normalizeTelemetryMode(
      mode || (payload && payload.mode),
      TELEMETRY_MODES.PREVIEW
    );
    const resolvedRefMode =
      referenceMode !== undefined
        ? normalizeReferenceMode(referenceMode)
        : payload
          ? classifyReferenceMode(payload)
          : layerEdit && layerEdit.referenceMode
            ? layerEdit.referenceMode
            : REFERENCE_MODES.NONE;

    const resolvedRefKey =
      typeof referenceKey === 'string' && referenceKey
        ? referenceKey
        : payload
          ? computeReferenceKey(payload)
          : layerEdit && layerEdit.referenceKey
            ? layerEdit.referenceKey
            : null;

    const resolvedEditRevision = Number.isInteger(editRevision)
      ? editRevision
      : payload && Number.isInteger(payload.edit_revision)
        ? payload.edit_revision
        : layerEdit
          ? layerEdit.editRevision
          : null;

    const resolvedTrigger =
      typeof trigger === 'string' && trigger
        ? trigger
        : resolvedMode === TELEMETRY_MODES.FINISH
          ? 'manual_finish'
          : resolvedMode === TELEMETRY_MODES.STREAM_PREVIEW
            ? 'stream_preview'
            : 'auto_preview';

    let rec = this._recordsById.get(id);
    if (!rec) {
      rec = {
        requestId: id,
        layerId: resolvedLayerId,
        editRevision: resolvedEditRevision,
        projectId:
          typeof projectId === 'string'
            ? projectId
            : layerEdit
              ? layerEdit.projectId
              : null,
        projectSwitchEpoch: Number.isInteger(projectSwitchEpoch)
          ? projectSwitchEpoch
          : layerEdit
            ? layerEdit.projectSwitchEpoch
            : null,
        mode: resolvedMode,
        trigger: resolvedTrigger,
        referenceMode: resolvedRefMode,
        referenceKey: resolvedRefKey,
        isFirstForReference:
          typeof isFirstForReference === 'boolean' ? isFirstForReference : null,
        editAtMs: resolvedEditAt,
        sendAtMs: resolvedSendAt,
        receiveAtMs: null,
        displayAtMs: null,
        queueWaitBeforeSendMs: null,
        sendToReceiveMs: null,
        receiveToDisplayMs: null,
        sendToDisplayMs: null,
        editToDisplayMs: null,
        serverTimings: null,
        serverAppliedSettings: null,
        serverIsTest: Boolean(serverIsTest),
        outcome: TELEMETRY_OUTCOMES.PENDING,
        superseded: false,
        supersededByRequestId: null,
        discardReason: null,
        errorCode: null,
      };
      this._recordsById.set(id, rec);
      this._recordOrder.push(id);
      this._enforceRetention();
    } else {
      rec.layerId = resolvedLayerId ?? rec.layerId;
      rec.editRevision = resolvedEditRevision ?? rec.editRevision;
      rec.mode = resolvedMode;
      rec.trigger = resolvedTrigger;
      rec.referenceMode = resolvedRefMode;
      rec.referenceKey = resolvedRefKey ?? rec.referenceKey;
      if (typeof isFirstForReference === 'boolean') {
        rec.isFirstForReference = isFirstForReference;
      }
      rec.editAtMs = resolvedEditAt;
      rec.sendAtMs = resolvedSendAt;
      if (serverIsTest !== undefined) {
        rec.serverIsTest = Boolean(serverIsTest);
      }
    }

    this._recomputeDurations(rec);
    this._emit('send', rec);
    return cloneRecord(rec);
  }

  /**
   * Record HTTP response arrival for `requestId` and correlate server `timings`.
   */
  recordReceive(
    requestId,
    {
      receiveAtMs = this._nowMs(),
      serverTimings = undefined,
      appliedSettings = undefined,
      serverIsTest = undefined,
    } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const id = requestId.trim();
    const rec = this._recordsById.get(id);
    if (!rec) {
      return null;
    }

    if (isFiniteNumber(receiveAtMs)) {
      rec.receiveAtMs = roundMs(receiveAtMs);
    }
    if (serverTimings !== undefined) {
      const cleanTimings = sanitizeServerTimings(serverTimings);
      if (cleanTimings) {
        rec.serverTimings = cleanTimings;
      }
    }
    if (appliedSettings !== undefined) {
      const cleanApplied = sanitizeAppliedSettings(appliedSettings);
      if (cleanApplied) {
        rec.serverAppliedSettings = cleanApplied;
      }
    }
    if (typeof serverIsTest === 'boolean') {
      rec.serverIsTest = serverIsTest;
    }

    this._recomputeDurations(rec);
    this._emit('receive', rec);
    return cloneRecord(rec);
  }

  /**
   * Correlate server stage timings (and optional sanitized `applied_settings`) by `request_id`.
   */
  correlateServerTimings(
    requestId,
    serverTimings,
    { appliedSettings = undefined, serverIsTest = undefined } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const rec = this._recordsById.get(requestId.trim());
    if (!rec) {
      return null;
    }
    const cleanTimings = sanitizeServerTimings(serverTimings);
    if (cleanTimings) {
      rec.serverTimings = cleanTimings;
    }
    if (appliedSettings !== undefined) {
      const cleanApplied = sanitizeAppliedSettings(appliedSettings);
      if (cleanApplied) {
        rec.serverAppliedSettings = cleanApplied;
      }
    }
    if (typeof serverIsTest === 'boolean') {
      rec.serverIsTest = serverIsTest;
    }
    this._emit('correlate', rec);
    return cloneRecord(rec);
  }

  /**
   * Batch-correlate an array of server completion log entries (`{ request_id, timings, ... }`)
   * against browser records by exact `request_id`.
   */
  correlateServerLogEntries(serverLogEntries) {
    const matchedRequestIds = [];
    const unmatchedRequestIds = [];
    if (!Array.isArray(serverLogEntries)) {
      return { matchedCount: 0, matchedRequestIds, unmatchedRequestIds };
    }
    for (const entry of serverLogEntries) {
      if (!entry || typeof entry !== 'object') continue;
      const reqId =
        typeof entry.request_id === 'string'
          ? entry.request_id.trim()
          : typeof entry.requestId === 'string'
            ? entry.requestId.trim()
            : '';
      if (!reqId) continue;
      const updated = this.correlateServerTimings(reqId, entry.timings || entry.server_timings, {
        appliedSettings: entry.applied_settings || entry.appliedSettings,
        serverIsTest:
          typeof entry.server_is_test === 'boolean'
            ? entry.server_is_test
            : typeof entry.serverIsTest === 'boolean'
              ? entry.serverIsTest
              : undefined,
      });
      if (updated) {
        matchedRequestIds.push(reqId);
      } else {
        unmatchedRequestIds.push(reqId);
      }
    }
    return {
      matchedCount: matchedRequestIds.length,
      matchedRequestIds,
      unmatchedRequestIds,
    };
  }

  /**
   * Record that `requestId` has been rendered onto the canvas preview / finish candidate overlay.
   * Refuses to mark an already-superseded request as applied.
   */
  recordDisplay(
    requestId,
    {
      displayAtMs = this._nowMs(),
      receiveAtMs = undefined,
      serverTimings = undefined,
      appliedSettings = undefined,
      superseded = false,
      discardReason = null,
      supersededByRequestId = null,
    } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const id = requestId.trim();
    const rec = this._recordsById.get(id);
    if (!rec) {
      return null;
    }

    if (superseded === true || rec.superseded) {
      return this.markSuperseded(id, {
        reason: discardReason || rec.discardReason || 'superseded',
        supersededByRequestId: supersededByRequestId || rec.supersededByRequestId,
        receiveAtMs,
        serverTimings,
        appliedSettings,
      });
    }

    if (isFiniteNumber(receiveAtMs)) {
      rec.receiveAtMs = roundMs(receiveAtMs);
    }
    if (serverTimings !== undefined) {
      const cleanTimings = sanitizeServerTimings(serverTimings);
      if (cleanTimings) rec.serverTimings = cleanTimings;
    }
    if (appliedSettings !== undefined) {
      const cleanApplied = sanitizeAppliedSettings(appliedSettings);
      if (cleanApplied) rec.serverAppliedSettings = cleanApplied;
    }

    const resolvedDisplayAt = isFiniteNumber(displayAtMs)
      ? roundMs(displayAtMs)
      : roundMs(this._nowMs());
    if (rec.receiveAtMs === null) {
      rec.receiveAtMs = resolvedDisplayAt;
    }
    rec.displayAtMs = resolvedDisplayAt;
    rec.outcome = TELEMETRY_OUTCOMES.APPLIED;
    rec.superseded = false;
    rec.discardReason = null;

    this._recomputeDurations(rec);
    this._emit('display', rec);
    return cloneRecord(rec);
  }

  /**
   * Mark a stale or out-of-order response as superseded (`superseded: true`) so it is
   * excluded from applied display latency stats while preserving its correlated server timings.
   */
  markSuperseded(
    requestId,
    {
      reason = 'superseded',
      supersededByRequestId = null,
      receiveAtMs = undefined,
      serverTimings = undefined,
      appliedSettings = undefined,
    } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const id = requestId.trim();
    const rec = this._recordsById.get(id);
    if (!rec) {
      return null;
    }

    if (isFiniteNumber(receiveAtMs)) {
      rec.receiveAtMs = roundMs(receiveAtMs);
    }
    if (serverTimings !== undefined) {
      const cleanTimings = sanitizeServerTimings(serverTimings);
      if (cleanTimings) rec.serverTimings = cleanTimings;
    }
    if (appliedSettings !== undefined) {
      const cleanApplied = sanitizeAppliedSettings(appliedSettings);
      if (cleanApplied) rec.serverAppliedSettings = cleanApplied;
    }

    rec.superseded = true;
    rec.outcome = TELEMETRY_OUTCOMES.SUPERSEDED;
    rec.discardReason = typeof reason === 'string' && reason ? reason : 'superseded';
    if (typeof supersededByRequestId === 'string' && supersededByRequestId) {
      rec.supersededByRequestId = supersededByRequestId;
    }
    rec.displayAtMs = null;

    this._recomputeDurations(rec);
    this._emit('superseded', rec);
    return cloneRecord(rec);
  }

  /**
   * Mark all older pending requests on `layerId` as superseded when a newer request or edit arrives.
   */
  supersedePendingForLayer(
    layerId,
    {
      exceptRequestId = null,
      supersededByRequestId = null,
      reason = 'superseded_by_newer_edit',
      beforeSendAtMs = null,
      beforeRequestId = null,
    } = {}
  ) {
    const supersededIds = [];
    const cutoffIndex =
      typeof beforeRequestId === 'string' && beforeRequestId
        ? this._recordOrder.indexOf(beforeRequestId)
        : -1;
    for (let idx = 0; idx < this._recordOrder.length; idx += 1) {
      const id = this._recordOrder[idx];
      const rec = this._recordsById.get(id);
      if (!rec || rec.outcome !== TELEMETRY_OUTCOMES.PENDING) continue;
      if (layerId && rec.layerId !== layerId) continue;
      if (exceptRequestId && rec.requestId === exceptRequestId) continue;
      if (cutoffIndex >= 0 && idx >= cutoffIndex) {
        continue;
      }
      if (
        cutoffIndex < 0 &&
        isFiniteNumber(beforeSendAtMs) &&
        isFiniteNumber(rec.sendAtMs) &&
        rec.sendAtMs >= beforeSendAtMs
      ) {
        continue;
      }
      this.markSuperseded(rec.requestId, {
        reason,
        supersededByRequestId,
      });
      supersededIds.push(rec.requestId);
    }
    return supersededIds;
  }

  /**
   * Mark all pending requests as superseded (e.g. on `#93` project switch or document reset).
   */
  supersedeAllPending({ reason = 'project_switch', exceptRequestId = null } = {}) {
    const supersededIds = [];
    for (const rec of this._recordsById.values()) {
      if (rec.outcome !== TELEMETRY_OUTCOMES.PENDING) continue;
      if (exceptRequestId && rec.requestId === exceptRequestId) continue;
      this.markSuperseded(rec.requestId, { reason });
      supersededIds.push(rec.requestId);
    }
    return supersededIds;
  }

  /**
   * Record explicit cancellation of an in-flight request.
   */
  recordCancel(
    requestId,
    { cancelledAtMs = this._nowMs(), reason = 'cancelled', superseded = false } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const rec = this._recordsById.get(requestId.trim());
    if (!rec) {
      return null;
    }
    if (isFiniteNumber(cancelledAtMs) && rec.receiveAtMs === null) {
      rec.receiveAtMs = roundMs(cancelledAtMs);
    }
    rec.superseded = Boolean(superseded);
    rec.outcome = rec.superseded ? TELEMETRY_OUTCOMES.SUPERSEDED : TELEMETRY_OUTCOMES.CANCELLED;
    rec.discardReason = typeof reason === 'string' && reason ? reason : 'cancelled';
    rec.displayAtMs = null;

    this._recomputeDurations(rec);
    this._emit('cancel', rec);
    return cloneRecord(rec);
  }

  /**
   * Record generation or transport failure for `requestId`.
   */
  recordFailure(
    requestId,
    { failedAtMs = this._nowMs(), errorCode = null, reason = 'failed' } = {}
  ) {
    if (typeof requestId !== 'string' || !requestId.trim()) {
      return null;
    }
    const rec = this._recordsById.get(requestId.trim());
    if (!rec) {
      return null;
    }
    if (isFiniteNumber(failedAtMs) && rec.receiveAtMs === null) {
      rec.receiveAtMs = roundMs(failedAtMs);
    }
    rec.outcome = TELEMETRY_OUTCOMES.FAILED;
    rec.errorCode = typeof errorCode === 'string' ? errorCode : null;
    rec.discardReason = typeof reason === 'string' && reason ? reason : 'failed';
    rec.displayAtMs = null;

    this._recomputeDurations(rec);
    this._emit('failure', rec);
    return cloneRecord(rec);
  }

  /**
   * Ingest a complete metric record produced by `AutoPreviewScheduler.getMetricsSnapshot().records`.
   */
  ingestAutoPreviewMetric(
    metric,
    {
      referenceMode = REFERENCE_MODES.NONE,
      referenceKey = null,
      projectId = null,
      projectSwitchEpoch = null,
      isFirstForReference = undefined,
    } = {}
  ) {
    if (!metric || typeof metric !== 'object' || typeof metric.request_id !== 'string') {
      return null;
    }
    this.recordSend({
      requestId: metric.request_id,
      mode: metric.mode || TELEMETRY_MODES.PREVIEW,
      referenceMode,
      referenceKey,
      layerId: metric.layer_id || null,
      editRevision: Number.isInteger(metric.edit_revision) ? metric.edit_revision : null,
      projectId,
      projectSwitchEpoch,
      trigger: 'auto_preview',
      editAtMs: metric.edit_at_ms,
      sendAtMs: metric.sent_at_ms,
      serverIsTest: Boolean(metric.server_is_test),
      isFirstForReference,
    });

    if (metric.outcome === 'applied') {
      return this.recordDisplay(metric.request_id, {
        receiveAtMs: metric.response_at_ms,
        displayAtMs: metric.displayed_at_ms,
        serverTimings: metric.server_timings,
      });
    }
    if (metric.outcome === 'discarded_stale') {
      return this.markSuperseded(metric.request_id, {
        reason: metric.discard_reason || 'discarded_stale',
        receiveAtMs: metric.response_at_ms,
        serverTimings: metric.server_timings,
      });
    }
    if (metric.outcome === 'cancelled') {
      return this.recordCancel(metric.request_id, {
        cancelledAtMs: metric.response_at_ms,
        reason: metric.discard_reason || 'cancelled',
      });
    }
    return this.recordFailure(metric.request_id, {
      failedAtMs: metric.response_at_ms,
      errorCode: metric.error_code || null,
      reason: metric.error_kind || 'failed',
    });
  }

  /**
   * Non-invasively attach this tracker to live AssetInk editor stores and controllers.
   * Returns a single cleanup `unsubscribe()` function.
   */
  attach({
    layerStore = null,
    paletteStore = null,
    connectionManager = null,
    autoPreview = null,
    manualFinish = null,
    projectCoordinator = null,
  } = {}) {
    const unsubs = [];
    const seenAutoPreviewIds = new Set();

    const readProjectMeta = () => {
      if (!projectCoordinator) {
        return { projectId: null, projectSwitchEpoch: null };
      }
      return {
        projectId: projectCoordinator.activeProjectId ?? null,
        projectSwitchEpoch: Number.isInteger(projectCoordinator.projectSwitchEpoch)
          ? projectCoordinator.projectSwitchEpoch
          : null,
      };
    };

    const resolveLayerRefContext = (layerId) => {
      const layer =
        layerStore && typeof layerStore.getLayer === 'function' && layerId
          ? layerStore.getLayer(layerId)
          : null;
      if (!paletteStore) {
        return { referenceMode: REFERENCE_MODES.NONE, referenceKey: 'none' };
      }
      const ctx = { layer, paletteStore };
      return {
        referenceMode: classifyReferenceMode(ctx),
        referenceKey: computeReferenceKey(ctx),
      };
    };

    if (layerStore && typeof layerStore.subscribe === 'function') {
      unsubs.push(
        layerStore.subscribe((event) => {
          if (!event) return;
          const { type, detail } = event;
          if (type === 'document:reset') {
            this.supersedeAllPending({ reason: 'document_reset' });
            this._lastEditByLayer.clear();
            return;
          }
          if (type === 'layer:revision' && detail && detail.layerId) {
            const refCtx = resolveLayerRefContext(detail.layerId);
            const proj = readProjectMeta();
            this.recordEdit({
              layerId: detail.layerId,
              editRevision: detail.editRevision,
              referenceMode: refCtx.referenceMode,
              referenceKey: refCtx.referenceKey,
              projectId: proj.projectId,
              projectSwitchEpoch: proj.projectSwitchEpoch,
            });
            return;
          }
          if (
            type === 'layer:preview' &&
            detail &&
            detail.action === 'apply' &&
            typeof detail.requestId === 'string' &&
            detail.requestId
          ) {
            const existing = this._recordsById.get(detail.requestId);
            if (existing && !existing.superseded) {
              this.recordDisplay(detail.requestId, { displayAtMs: this._nowMs() });
              this.supersedePendingForLayer(detail.layerId, {
                exceptRequestId: detail.requestId,
                supersededByRequestId: detail.requestId,
                reason: 'superseded_by_newer_display',
                beforeRequestId: detail.requestId,
              });
            }
          }
        })
      );
    }

    if (paletteStore && typeof paletteStore.subscribe === 'function') {
      const relevant = new Set([
        'global:prompt',
        'global:negative',
        'global:reference',
        'palette:material-reference',
        'material:update',
        'material:delete',
        'palette:restore',
      ]);
      unsubs.push(
        paletteStore.subscribe((event) => {
          if (!event || !relevant.has(event.type)) return;
          const now = this._nowMs();
          const proj = readProjectMeta();
          if (layerStore && typeof layerStore.getLayers === 'function') {
            for (const layer of layerStore.getLayers()) {
              const refCtx = resolveLayerRefContext(layer.id);
              this.recordEdit({
                layerId: layer.id,
                editRevision: layer.editRevision,
                editAtMs: now,
                referenceMode: refCtx.referenceMode,
                referenceKey: refCtx.referenceKey,
                projectId: proj.projectId,
                projectSwitchEpoch: proj.projectSwitchEpoch,
              });
            }
          } else {
            this.recordEdit({ editAtMs: now });
          }
        })
      );
    }

    if (connectionManager && typeof connectionManager.on === 'function') {
      unsubs.push(
        connectionManager.on('generation:start', (ev) => {
          if (!ev || !ev.requestId) return;
          const refCtx = resolveLayerRefContext(ev.layerId);
          const proj = readProjectMeta();
          const testServer = Boolean(
            connectionManager.health &&
              (connectionManager.health.server_kind === 'mock' ||
                (connectionManager.health.server_kind === 'gpu' &&
                  connectionManager.health.gpu &&
                  connectionManager.health.gpu.available === false))
          );
          const now = this._nowMs();
          const resolvedMode = normalizeTelemetryMode(ev.mode, TELEMETRY_MODES.PREVIEW);
          this.recordSend({
            requestId: ev.requestId,
            mode: resolvedMode,
            referenceMode: refCtx.referenceMode,
            referenceKey: refCtx.referenceKey,
            layerId: ev.layerId || null,
            editRevision: ev.editRevision,
            projectId: proj.projectId,
            projectSwitchEpoch: proj.projectSwitchEpoch,
            trigger: ev.trigger || null,
            editAtMs: resolvedMode === TELEMETRY_MODES.FINISH ? now : null,
            sendAtMs: now,
            serverIsTest: testServer,
          });
        })
      );

      unsubs.push(
        connectionManager.on('generation:success', (ev) => {
          if (!ev || !ev.requestId) return;
          const now = this._nowMs();
          const data = ev.data || null;
          this.recordReceive(ev.requestId, {
            receiveAtMs: now,
            serverTimings: data ? data.timings : null,
            appliedSettings: data ? data.applied_settings : null,
          });
          // When ConnectionManager itself rendered directly onto its preview overlay (`sendTestSketch`)
          if (ev.previewCanvas) {
            const rec = this._recordsById.get(ev.requestId);
            if (rec && !rec.superseded && rec.outcome === TELEMETRY_OUTCOMES.PENDING) {
              this.recordDisplay(ev.requestId, { displayAtMs: now });
              this.supersedePendingForLayer(ev.layerId, {
                exceptRequestId: ev.requestId,
                supersededByRequestId: ev.requestId,
                reason: 'superseded_by_newer_display',
                beforeRequestId: ev.requestId,
              });
            }
          }
        })
      );

      unsubs.push(
        connectionManager.on('stale:discarded', (ev) => {
          if (!ev || !ev.requestId) return;
          this.markSuperseded(ev.requestId, {
            reason: ev.phase || 'stale_discarded',
            receiveAtMs: this._nowMs(),
          });
        })
      );

      unsubs.push(
        connectionManager.on('generation:cancelled', (ev) => {
          if (!ev || !ev.requestId) return;
          const rec = this._recordsById.get(ev.requestId);
          if (rec && !rec.superseded) {
            this.recordCancel(ev.requestId, {
              cancelledAtMs: this._nowMs(),
              reason: ev.previousState ? `cancelled_${ev.previousState}` : 'cancelled',
            });
          }
        })
      );

      unsubs.push(
        connectionManager.on('generation:stop_requested', (ev) => {
          if (!ev || !Array.isArray(ev.requestIds)) return;
          const now = this._nowMs();
          for (const reqId of ev.requestIds) {
            const rec = this._recordsById.get(reqId);
            if (rec && rec.outcome === TELEMETRY_OUTCOMES.PENDING) {
              this.recordCancel(reqId, { cancelledAtMs: now, reason: 'stop_requested' });
            }
          }
        })
      );

      unsubs.push(
        connectionManager.on('generation:error', (ev) => {
          if (!ev || !ev.requestId) return;
          const rec = this._recordsById.get(ev.requestId);
          if (rec && rec.outcome === TELEMETRY_OUTCOMES.PENDING) {
            this.recordFailure(ev.requestId, {
              failedAtMs: this._nowMs(),
              errorCode: ev.errorCode || null,
              reason: ev.category || 'generation_error',
            });
          }
        })
      );
    }

    if (autoPreview && typeof autoPreview.subscribe === 'function') {
      unsubs.push(
        autoPreview.subscribe(() => {
          if (typeof autoPreview.getMetricsSnapshot !== 'function') return;
          const snap = autoPreview.getMetricsSnapshot();
          if (!snap || !Array.isArray(snap.records)) return;
          for (const r of snap.records) {
            if (!r || !r.request_id || seenAutoPreviewIds.has(r.request_id)) continue;
            seenAutoPreviewIds.add(r.request_id);
            const existing = this._recordsById.get(r.request_id);
            if (!existing) continue;
            if (r.server_timings) {
              this.correlateServerTimings(r.request_id, r.server_timings, {
                serverIsTest: Boolean(r.server_is_test),
              });
            }
            if (r.outcome === 'discarded_stale') {
              this.markSuperseded(r.request_id, {
                reason: r.discard_reason || 'discarded_stale',
                receiveAtMs: existing.receiveAtMs ?? this._nowMs(),
                serverTimings: r.server_timings,
              });
            } else if (r.outcome === 'cancelled' && existing.outcome === TELEMETRY_OUTCOMES.PENDING) {
              this.recordCancel(r.request_id, {
                cancelledAtMs: existing.receiveAtMs ?? this._nowMs(),
                reason: r.discard_reason || 'cancelled',
              });
            } else if (r.outcome === 'failed' && existing.outcome === TELEMETRY_OUTCOMES.PENDING) {
              this.recordFailure(r.request_id, {
                failedAtMs: existing.receiveAtMs ?? this._nowMs(),
                errorCode: r.error_code || null,
                reason: r.error_kind || 'failed',
              });
            }
          }
        })
      );
    }

    if (manualFinish && typeof manualFinish.subscribe === 'function') {
      unsubs.push(
        manualFinish.subscribe((state) => {
          if (!state || !state.candidate || !state.candidate.requestId) return;
          const cand = state.candidate;
          const existing = this._recordsById.get(cand.requestId);
          if (!existing) return;
          if (cand.stale) {
            if (!existing.superseded) {
              this.markSuperseded(cand.requestId, {
                reason: cand.staleReason || 'stale_candidate',
                serverTimings: cand.timings,
                appliedSettings: cand.appliedSettings,
              });
            }
          } else if (existing.outcome === TELEMETRY_OUTCOMES.PENDING) {
            this.recordDisplay(cand.requestId, {
              displayAtMs: this._nowMs(),
              serverTimings: cand.timings,
              appliedSettings: cand.appliedSettings,
            });
          }
        })
      );
    }

    if (projectCoordinator && typeof projectCoordinator.on === 'function') {
      unsubs.push(
        projectCoordinator.on('project:switched', () => {
          this.supersedeAllPending({ reason: 'project_switch' });
          this._lastEditByLayer.clear();
        })
      );
      unsubs.push(
        projectCoordinator.on('stale:cross_project_discarded', (ev) => {
          if (ev && ev.requestId) {
            this.markSuperseded(ev.requestId, {
              reason: ev.reason || 'cross_project_stale',
            });
          }
        })
      );
    }

    return () => {
      for (const unsub of unsubs) {
        try {
          unsub();
        } catch {
          // Ignore teardown errors
        }
      }
      unsubs.length = 0;
    };
  }

  getRecord(requestId) {
    if (typeof requestId !== 'string' || !requestId.trim()) return null;
    return cloneRecord(this._recordsById.get(requestId.trim()) || null);
  }

  getRecords({
    mode = null,
    referenceMode = null,
    outcome = null,
    includeSuperseded = true,
  } = {}) {
    const out = [];
    for (const id of this._recordOrder) {
      const rec = this._recordsById.get(id);
      if (!rec) continue;
      if (mode && rec.mode !== normalizeTelemetryMode(mode)) continue;
      if (referenceMode && rec.referenceMode !== normalizeReferenceMode(referenceMode)) continue;
      if (outcome && rec.outcome !== outcome) continue;
      if (!includeSuperseded && rec.superseded) continue;
      out.push(cloneRecord(rec));
    }
    return out;
  }

  getPendingRequests() {
    return this.getRecords({ outcome: TELEMETRY_OUTCOMES.PENDING });
  }

  getSummary() {
    const ordered = this._recordOrder
      .map((id) => this._recordsById.get(id))
      .filter(Boolean);
    return computeReferenceLatencySummary(ordered);
  }

  /**
   * Export a snake_case JSON log snapshot suitable for correlating with server JSON logs.
   */
  exportCorrelatedLog() {
    return this._recordOrder
      .map((id) => this._recordsById.get(id))
      .filter(Boolean)
      .map((rec) => ({
        request_id: rec.requestId,
        layer_id: rec.layerId,
        edit_revision: rec.editRevision,
        project_id: rec.projectId,
        mode: rec.mode,
        trigger: rec.trigger,
        reference_mode: rec.referenceMode,
        reference_key: rec.referenceKey,
        outcome: rec.outcome,
        superseded: rec.superseded,
        superseded_by_request_id: rec.supersededByRequestId,
        discard_reason: rec.discardReason,
        edit_at_ms: rec.editAtMs,
        send_at_ms: rec.sendAtMs,
        receive_at_ms: rec.receiveAtMs,
        display_at_ms: rec.displayAtMs,
        queue_wait_before_send_ms: rec.queueWaitBeforeSendMs,
        send_to_receive_ms: rec.sendToReceiveMs,
        receive_to_display_ms: rec.receiveToDisplayMs,
        send_to_display_ms: rec.sendToDisplayMs,
        edit_to_display_ms: rec.editToDisplayMs,
        server_timings: rec.serverTimings ? { ...rec.serverTimings } : null,
      }));
  }

  /**
   * Format a 100% English Markdown latency report separated by auto-preview vs manual finish
   * and reference mode for Issue #149 verification logs.
   */
  formatMarkdownReport() {
    const summary = this.getSummary();
    const fmt = (v) => (isFiniteNumber(v) ? v.toFixed(1) : '-');
    const fmtDelta = (v) =>
      isFiniteNumber(v) ? `${v >= 0 ? '+' : ''}${v.toFixed(1)}` : '-';

    const lines = [
      '### Reference Latency Telemetry Report (Issue #149)',
      '',
      `- Clock source: ${summary.clockSource}`,
      `- Totals: ${summary.counts.total} tracked / ${summary.counts.applied} applied / ${summary.counts.superseded} superseded / ${summary.counts.cancelled} cancelled / ${summary.counts.failed} failed`,
      '',
      '#### Summary by Mode & Reference Mode (`send_to_display_ms`)',
      '',
      '| mode | reference_mode | applied | first (ms) | warm_median (ms) | warm_p95 (ms) | warm_max (ms) | delta_vs_no_ref (ms) | queue_wait_median (ms) |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ];

    const groups = [
      ['auto_preview', summary.autoPreview],
      ['manual_finish', summary.manualFinish],
      ['stream_preview', summary.streamPreview],
    ];

    for (const [label, group] of groups) {
      if (group.counts.total === 0) continue;
      for (const refMode of VALID_REFERENCE_MODES) {
        const bucket = group.byReferenceMode[refMode];
        if (bucket.counts.total === 0) continue;
        lines.push(
          `| \`${label}\` | \`${refMode}\` | ${bucket.counts.applied} | ${fmt(bucket.first)} | ${fmt(bucket.warmMedian)} | ${fmt(bucket.warmP95)} | ${fmt(bucket.warmMax)} | ${fmtDelta(bucket.deltaVsNoRef)} | ${fmt(bucket.queueWaitBeforeSendMs.overallMedian)} |`
        );
      }
    }

    lines.push(
      '',
      '#### Per-Request Correlated Log',
      '',
      '| request_id | mode | reference_mode | queue_wait (ms) | send->display (ms) | edit->display (ms) | server_total (ms) | server_gpu (ms) | outcome | superseded |',
      '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |'
    );

    for (const rec of this.getRecords()) {
      const srvTotal = rec.serverTimings ? fmt(rec.serverTimings.total_ms) : '-';
      const srvGpu = rec.serverIsTest
        ? 'stub'
        : rec.serverTimings
          ? fmt(rec.serverTimings.gpu_ms)
          : '-';
      const outcomeText = rec.discardReason ? `${rec.outcome} (${rec.discardReason})` : rec.outcome;
      lines.push(
        `| \`${rec.requestId}\` | \`${rec.mode}\` | \`${rec.referenceMode}\` | ${fmt(rec.queueWaitBeforeSendMs)} | ${fmt(rec.sendToDisplayMs)} | ${fmt(rec.editToDisplayMs)} | ${srvTotal} | ${srvGpu} | ${outcomeText} | ${rec.superseded} |`
      );
    }

    return lines.join('\n');
  }

  toJSON() {
    return {
      summary: this.getSummary(),
      records: this.getRecords(),
    };
  }

  subscribe(listener) {
    if (typeof listener !== 'function') return () => {};
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  reset() {
    this._recordsById.clear();
    this._recordOrder = [];
    this._lastEditByLayer.clear();
    this._lastEditGlobalMs = null;
  }
}
