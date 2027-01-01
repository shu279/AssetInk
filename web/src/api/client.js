/**
 * Browser HTTP/JSON API client implementing docs/api/spec.md (v0.1.0).
 *
 * Endpoints:
 * - GET  /health
 * - GET  /capabilities
 * - POST /generate
 * - POST /jobs/{request_id}/cancel
 *
 * Security & classification guarantees:
 * - Only accepts http:// or https:// base URLs without embedded credentials, query, or hash.
 * - Strips trailing slashes before constructing endpoint paths.
 * - Never logs credentials, tokens, or raw image Base64 payloads.
 * - Cleanly distinguishes `connection_error`, `generation_error`, and `cancelled`.
 */

export const API_VERSION = '0.1.0';
export const CLIENT_HEADER_VALUE = 'assetink-web/0.1.0';

export const ERROR_KINDS = Object.freeze({
  CONNECTION: 'connection_error',
  GENERATION: 'generation_error',
  CANCELLED: 'cancelled',
});

export const VALID_HEALTH_STATES = Object.freeze(['starting', 'ready', 'busy', 'error']);
export const REQUEST_ID_PATTERN = /^[A-Za-z0-9._:-]{1,128}$/;

export const DEFAULT_TIMEOUTS = Object.freeze({
  healthMs: 8000,
  capabilitiesMs: 8000,
  generateMs: 120000,
  cancelMs: 5000,
});

const ALLOWED_EXTRA_HEADERS = new Set([
  'x-assetink-mock-delay-ms',
  'x-assetink-mock-queue-delay-ms',
  'x-assetink-mock-fault',
]);

let requestIdCounter = 0;

/**
 * Redact any credentials, query parameters, or fragments before including a URL in messages/logs.
 */
export function redactUrlForLog(rawUrl) {
  if (typeof rawUrl !== 'string' || !rawUrl.trim()) {
    return '<empty-url>';
  }
  try {
    const parsed = new URL(rawUrl.trim());
    const cleanPath = parsed.pathname.replace(/\/+$/, '');
    return `${parsed.origin}${cleanPath}`;
  } catch {
    return '<invalid-url>';
  }
}

/**
 * Validate and normalize a GPU/mock server base URL.
 * Rejects non-http(s) schemes, embedded credentials (user:pass@), query strings, and fragments.
 */
export function validateServerUrl(rawUrl) {
  if (typeof rawUrl !== 'string') {
    return { valid: false, reason: 'Enter a server URL as text.' };
  }
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return { valid: false, reason: 'Enter a server URL.' };
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      reason: 'Invalid URL format (e.g. http://127.0.0.1:18000).',
    };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return {
      valid: false,
      reason: 'Server URL must start with http:// or https://.',
    };
  }

  const afterScheme = trimmed.slice(parsed.protocol.length + 2);
  const rawAuthority = afterScheme.split(/[/?#]/)[0];
  if (parsed.username || parsed.password || rawAuthority.includes('@')) {
    return {
      valid: false,
      reason: 'Do not include credentials (username or password) in the URL.',
    };
  }

  if (!parsed.hostname) {
    return { valid: false, reason: 'URL is missing a hostname.' };
  }

  if (parsed.search || parsed.hash) {
    return {
      valid: false,
      reason: 'Base URL must not include query strings (?) or fragments (#).',
    };
  }

  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  return {
    valid: true,
    url: `${parsed.origin}${cleanPath}`,
  };
}

export function normalizeServerUrl(rawUrl) {
  const result = validateServerUrl(rawUrl);
  if (!result.valid) {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'INVALID_SERVER_URL',
      message: result.reason,
      userMessage: result.reason,
      retryable: false,
      serverUrl: redactUrlForLog(rawUrl),
    });
  }
  return result.url;
}

/**
 * Generate a unique spec-compliant ASCII request_id matching ^[A-Za-z0-9._:-]{1,128}$.
 */
export function generateRequestId(prefix = 'req') {
  const safePrefix = String(prefix || 'req')
    .replace(/[^A-Za-z0-9._:-]/g, '-')
    .slice(0, 32) || 'req';
  requestIdCounter += 1;
  const ts = Date.now().toString(36);
  const rand = Math.floor(Math.random() * 0xffffff)
    .toString(16)
    .padStart(6, '0');
  return `${safePrefix}-${ts}-${requestIdCounter}-${rand}`;
}

/**
 * Format a clear Japanese user-facing message distinguishing connection vs generation failures.
 */
export function formatErrorMessageJa(kind, errorCode, httpStatus, serverMessage = '') {
  if (kind === ERROR_KINDS.CANCELLED) {
    if (errorCode === 'JOB_CANCELLED') {
      return 'Generation job was cancelled on the server.';
    }
    return 'Generation request stopped.';
  }

  if (kind === ERROR_KINDS.CONNECTION) {
    switch (errorCode) {
      case 'INVALID_SERVER_URL':
        return serverMessage || 'Invalid server URL.';
      case 'REQUEST_TIMEOUT':
        return 'Server response timed out. Check server status and SSH port forwarding.';
      case 'ORIGIN_NOT_ALLOWED':
        return 'This browser origin is not allowed by the server CORS policy.';
      case 'BAD_GATEWAY':
        return `Gateway or proxy returned an error (HTTP ${httpStatus}).`;
      case 'INVALID_HEALTH_RESPONSE':
      case 'INVALID_CAPABILITIES_RESPONSE':
        return 'Received an invalid response from the AssetInk API server. Verify URL and port.';
      default:
        return 'Unable to reach server (offline, disconnected, or blocked by CORS). You can keep drawing offline.';
    }
  }

  // ERROR_KINDS.GENERATION
  switch (errorCode) {
    case 'GPU_OUT_OF_MEMORY':
      return 'Generation failed due to GPU out of memory (OOM). Lower resolution or settings and retry.';
    case 'SERVER_STARTING':
      return 'Server is still loading models. Retry once ready.';
    case 'SERVER_UNAVAILABLE':
      return 'Server is temporarily unable to accept generation requests.';
    case 'INTERNAL_ERROR':
      return 'Server internal error during generation. You can retry.';
    case 'UNSUPPORTED_MODE':
      return 'The requested generation mode is not supported by this server.';
    case 'UNSUPPORTED_SETTING':
      return 'One or more generation settings are outside the server supported range.';
    case 'UNSUPPORTED_RESOLUTION':
      return 'Canvas dimensions are outside the server supported resolution range.';
    case 'MASK_DIMENSION_MISMATCH':
      return 'Mask image dimensions do not match the canvas dimensions.';
    case 'INVALID_PNG':
    case 'INVALID_BASE64':
      return 'Server could not decode the submitted PNG image data.';
    case 'PAYLOAD_TOO_LARGE':
      return 'Request payload exceeds the server size limit.';
    case 'DUPLICATE_REQUEST_ID':
      return 'A generation request with the same request ID is already running.';
    default:
      if (httpStatus) {
        return `Generation error (HTTP ${httpStatus}${errorCode ? ` / ${errorCode}` : ''}).`;
      }
      return serverMessage || 'Image generation failed.';
  }
}

export class ApiClientError extends Error {
  constructor({
    kind,
    errorCode = 'UNKNOWN_ERROR',
    message = '',
    userMessage = '',
    httpStatus = null,
    retryable = false,
    requestId = null,
    details = null,
    serverUrl = null,
    cause = null,
  }) {
    const finalUserMessage =
      userMessage || formatErrorMessageJa(kind, errorCode, httpStatus, message);
    super(message || finalUserMessage);
    this.name = 'ApiClientError';
    this.kind = kind;
    this.errorCode = errorCode;
    this.httpStatus = httpStatus;
    this.retryable = Boolean(retryable);
    this.requestId = requestId;
    this.details = details && typeof details === 'object' ? { ...details } : {};
    this.serverUrl = serverUrl ? redactUrlForLog(serverUrl) : null;
    this.userMessage = finalUserMessage;
    if (cause) {
      this.cause = cause;
    }
  }

  get isConnectionError() {
    return this.kind === ERROR_KINDS.CONNECTION;
  }

  get isGenerationError() {
    return this.kind === ERROR_KINDS.GENERATION;
  }

  get isCancelled() {
    return this.kind === ERROR_KINDS.CANCELLED;
  }
}

function parseCallOptions(signalOrOptions) {
  if (!signalOrOptions) return {};
  if (
    typeof signalOrOptions === 'object' &&
    'aborted' in signalOrOptions &&
    typeof signalOrOptions.addEventListener === 'function'
  ) {
    return { signal: signalOrOptions };
  }
  return signalOrOptions;
}

function resolveFetch(fetchImpl) {
  const fn = fetchImpl || (typeof globalThis !== 'undefined' ? globalThis.fetch : null);
  if (typeof fn !== 'function') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'FETCH_UNAVAILABLE',
      message: 'fetch API is not available in this environment.',
      retryable: false,
    });
  }
  return fn;
}

function createLinkedAbort(externalSignal, timeoutMs) {
  const controller = new AbortController();
  let timedOut = false;
  let externallyAborted = false;
  let timerId = null;

  const onExternalAbort = () => {
    externallyAborted = true;
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
    controller.abort();
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      externallyAborted = true;
      controller.abort();
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  if (Number.isFinite(timeoutMs) && timeoutMs > 0 && !externallyAborted) {
    timerId = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
  }

  return {
    signal: controller.signal,
    wasTimedOut: () => timedOut,
    wasExternallyAborted: () => externallyAborted,
    cleanup() {
      if (timerId !== null) {
        clearTimeout(timerId);
        timerId = null;
      }
      if (externalSignal) {
        externalSignal.removeEventListener('abort', onExternalAbort);
      }
    },
  };
}

async function readJsonSafe(response) {
  let text = '';
  try {
    text = await response.text();
  } catch {
    return { parsed: null, okJson: false };
  }
  if (!text) {
    return { parsed: null, okJson: false };
  }
  try {
    const parsed = JSON.parse(text);
    return {
      parsed,
      okJson: parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed),
    };
  } catch {
    return { parsed: null, okJson: false };
  }
}

function classifyFetchException(err, linked, { serverUrl, requestId = null }) {
  if (linked.wasExternallyAborted()) {
    return new ApiClientError({
      kind: ERROR_KINDS.CANCELLED,
      errorCode: 'CLIENT_ABORTED',
      message: 'Request aborted by client.',
      retryable: false,
      requestId,
      serverUrl,
      cause: err,
    });
  }
  if (linked.wasTimedOut()) {
    return new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'REQUEST_TIMEOUT',
      message: 'Request timed out waiting for server response.',
      retryable: true,
      requestId,
      serverUrl,
      cause: err,
    });
  }
  if (err && err.name === 'AbortError') {
    return new ApiClientError({
      kind: ERROR_KINDS.CANCELLED,
      errorCode: 'CLIENT_ABORTED',
      message: 'Request aborted.',
      retryable: false,
      requestId,
      serverUrl,
      cause: err,
    });
  }
  return new ApiClientError({
    kind: ERROR_KINDS.CONNECTION,
    errorCode: 'NETWORK_ERROR',
    message: err && err.message ? err.message : 'Network error communicating with server.',
    retryable: true,
    requestId,
    serverUrl,
    cause: err,
  });
}

function sanitizeExtraHeaders(extraHeaders) {
  const safe = {};
  if (!extraHeaders || typeof extraHeaders !== 'object') {
    return safe;
  }
  for (const [key, value] of Object.entries(extraHeaders)) {
    if (value === undefined || value === null) continue;
    if (ALLOWED_EXTRA_HEADERS.has(key.toLowerCase())) {
      safe[key] = String(value);
    }
  }
  return safe;
}

/**
 * GET /health
 *
 * Per docs/api/spec.md:
 * - HTTP 200 -> status is "ready" or "busy"
 * - HTTP 503 -> status is "starting" or "error" (valid health JSON, NOT a network failure)
 */
export async function checkHealth(baseUrl, signalOrOptions = null) {
  const url = normalizeServerUrl(baseUrl);
  const opts = parseCallOptions(signalOrOptions);
  const fetchFn = resolveFetch(opts.fetchImpl);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUTS.healthMs;
  const linked = createLinkedAbort(opts.signal, timeoutMs);

  let response;
  try {
    response = await fetchFn(`${url}/health`, {
      method: 'GET',
      mode: 'cors',
      cache: 'no-store',
      signal: linked.signal,
    });
  } catch (err) {
    linked.cleanup();
    throw classifyFetchException(err, linked, { serverUrl: url });
  }

  let body;
  try {
    body = await readJsonSafe(response);
  } finally {
    linked.cleanup();
  }

  const { parsed, okJson } = body;

  if (
    okJson &&
    (response.status === 200 || response.status === 503) &&
    VALID_HEALTH_STATES.includes(parsed.status)
  ) {
    return {
      ok: response.status === 200,
      httpStatus: response.status,
      status: parsed.status,
      serverUrl: url,
      data: parsed,
    };
  }

  if (response.status === 403 && okJson && parsed.error_code === 'ORIGIN_NOT_ALLOWED') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'ORIGIN_NOT_ALLOWED',
      message: parsed.message || 'Origin not allowed by server CORS policy.',
      httpStatus: 403,
      retryable: false,
      details: parsed.details,
      serverUrl: url,
    });
  }

  throw new ApiClientError({
    kind: ERROR_KINDS.CONNECTION,
    errorCode: response.status >= 502 && response.status <= 504 ? 'BAD_GATEWAY' : 'INVALID_HEALTH_RESPONSE',
    message:
      (okJson && parsed.message) ||
      `Unexpected /health response (HTTP ${response.status})`,
    httpStatus: response.status,
    retryable: response.status >= 500,
    details: okJson && parsed.details ? parsed.details : {},
    serverUrl: url,
  });
}

/**
 * GET /capabilities
 */
export async function getCapabilities(baseUrl, signalOrOptions = null) {
  const url = normalizeServerUrl(baseUrl);
  const opts = parseCallOptions(signalOrOptions);
  const fetchFn = resolveFetch(opts.fetchImpl);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUTS.capabilitiesMs;
  const linked = createLinkedAbort(opts.signal, timeoutMs);

  let response;
  try {
    response = await fetchFn(`${url}/capabilities`, {
      method: 'GET',
      mode: 'cors',
      cache: 'no-store',
      signal: linked.signal,
    });
  } catch (err) {
    linked.cleanup();
    throw classifyFetchException(err, linked, { serverUrl: url });
  }

  let body;
  try {
    body = await readJsonSafe(response);
  } finally {
    linked.cleanup();
  }

  const { parsed, okJson } = body;
  if (
    response.status === 200 &&
    okJson &&
    parsed.modes &&
    typeof parsed.modes === 'object' &&
    parsed.resolution &&
    typeof parsed.resolution === 'object'
  ) {
    return {
      httpStatus: response.status,
      serverUrl: url,
      data: parsed,
    };
  }

  if (response.status === 403 && okJson && parsed.error_code === 'ORIGIN_NOT_ALLOWED') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'ORIGIN_NOT_ALLOWED',
      message: parsed.message || 'Origin not allowed by server CORS policy.',
      httpStatus: 403,
      retryable: false,
      details: parsed.details,
      serverUrl: url,
    });
  }

  throw new ApiClientError({
    kind: ERROR_KINDS.CONNECTION,
    errorCode:
      response.status >= 502 && response.status <= 504
        ? 'BAD_GATEWAY'
        : 'INVALID_CAPABILITIES_RESPONSE',
    message:
      (okJson && parsed.message) ||
      `Unexpected /capabilities response (HTTP ${response.status})`,
    httpStatus: response.status,
    retryable: response.status >= 500,
    details: okJson && parsed.details ? parsed.details : {},
    serverUrl: url,
  });
}

function validateGeneratePayload(payload, serverUrl) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_FIELD_TYPE',
      message: 'Generate payload must be an object.',
      retryable: false,
      serverUrl,
    });
  }
  const reqId = payload.request_id;
  if (typeof reqId !== 'string' || !REQUEST_ID_PATTERN.test(reqId)) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_FIELD_VALUE',
      message: 'Invalid request_id format.',
      retryable: false,
      requestId: typeof reqId === 'string' ? reqId : null,
      serverUrl,
    });
  }
  if (typeof payload.layer_id !== 'string' || !payload.layer_id.trim()) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'MISSING_FIELD',
      message: 'Missing required layer_id.',
      retryable: false,
      requestId: reqId,
      serverUrl,
    });
  }
  if (!Number.isInteger(payload.edit_revision) || payload.edit_revision < 0) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_FIELD_VALUE',
      message: 'edit_revision must be a non-negative integer.',
      retryable: false,
      requestId: reqId,
      serverUrl,
    });
  }
  if (typeof payload.image_png_base64 !== 'string' || !payload.image_png_base64) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'MISSING_FIELD',
      message: 'Missing required image_png_base64.',
      retryable: false,
      requestId: reqId,
      serverUrl,
    });
  }
  if (payload.image_png_base64.startsWith('data:')) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_BASE64',
      message: 'image_png_base64 must be raw Base64 without a data: URI prefix.',
      retryable: false,
      requestId: reqId,
      serverUrl,
    });
  }
}

/**
 * POST /generate
 */
export async function generate(baseUrl, payload, signalOrOptions = null) {
  const url = normalizeServerUrl(baseUrl);
  validateGeneratePayload(payload, url);

  const opts = parseCallOptions(signalOrOptions);
  const fetchFn = resolveFetch(opts.fetchImpl);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUTS.generateMs;
  const linked = createLinkedAbort(opts.signal, timeoutMs);
  const requestId = payload.request_id;

  const headers = {
    'Content-Type': 'application/json',
    'X-AssetInk-Client': CLIENT_HEADER_VALUE,
    ...sanitizeExtraHeaders(opts.headers),
  };

  let response;
  try {
    response = await fetchFn(`${url}/generate`, {
      method: 'POST',
      mode: 'cors',
      cache: 'no-store',
      headers,
      body: JSON.stringify(payload),
      signal: linked.signal,
    });
  } catch (err) {
    linked.cleanup();
    throw classifyFetchException(err, linked, { serverUrl: url, requestId });
  }

  let body;
  try {
    body = await readJsonSafe(response);
  } finally {
    linked.cleanup();
  }

  const { parsed, okJson } = body;

  if (response.status === 200) {
    if (
      okJson &&
      typeof parsed.image_png_base64 === 'string' &&
      parsed.image_png_base64.length > 0 &&
      typeof parsed.request_id === 'string'
    ) {
      return parsed;
    }
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_GENERATE_RESPONSE',
      message: 'Server returned HTTP 200 without a valid generated PNG payload.',
      httpStatus: 200,
      retryable: true,
      requestId,
      serverUrl: url,
    });
  }

  if (response.status === 409 && okJson && parsed.error_code === 'JOB_CANCELLED') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CANCELLED,
      errorCode: 'JOB_CANCELLED',
      message: parsed.message || 'Generation job was cancelled.',
      httpStatus: 409,
      retryable: false,
      requestId: parsed.request_id || requestId,
      details: parsed.details,
      serverUrl: url,
    });
  }

  if (response.status === 403 && okJson && parsed.error_code === 'ORIGIN_NOT_ALLOWED') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'ORIGIN_NOT_ALLOWED',
      message: parsed.message || 'Origin not allowed by server CORS policy.',
      httpStatus: 403,
      retryable: false,
      requestId,
      details: parsed.details,
      serverUrl: url,
    });
  }

  if (okJson && typeof parsed.error_code === 'string') {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: parsed.error_code,
      message: parsed.message || `Server error (${parsed.error_code})`,
      httpStatus: response.status,
      retryable: Boolean(parsed.retryable),
      requestId: parsed.request_id || requestId,
      details: parsed.details,
      serverUrl: url,
    });
  }

  if (response.status >= 502 && response.status <= 504) {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'BAD_GATEWAY',
      message: `Gateway error (HTTP ${response.status})`,
      httpStatus: response.status,
      retryable: true,
      requestId,
      serverUrl: url,
    });
  }

  throw new ApiClientError({
    kind: ERROR_KINDS.GENERATION,
    errorCode: `HTTP_${response.status}`,
    message: `Generation request failed with HTTP ${response.status}`,
    httpStatus: response.status,
    retryable: response.status >= 500,
    requestId,
    serverUrl: url,
  });
}

/**
 * POST /jobs/{request_id}/cancel
 */
export async function cancelJob(baseUrl, requestId, signalOrOptions = null) {
  const url = normalizeServerUrl(baseUrl);
  if (typeof requestId !== 'string' || !REQUEST_ID_PATTERN.test(requestId)) {
    throw new ApiClientError({
      kind: ERROR_KINDS.GENERATION,
      errorCode: 'INVALID_FIELD_VALUE',
      message: 'Invalid request_id for cancellation.',
      retryable: false,
      requestId: typeof requestId === 'string' ? requestId : null,
      serverUrl: url,
    });
  }

  const opts = parseCallOptions(signalOrOptions);
  const fetchFn = resolveFetch(opts.fetchImpl);
  const timeoutMs = opts.timeoutMs ?? DEFAULT_TIMEOUTS.cancelMs;
  const linked = createLinkedAbort(opts.signal, timeoutMs);

  let response;
  try {
    response = await fetchFn(`${url}/jobs/${encodeURIComponent(requestId)}/cancel`, {
      method: 'POST',
      mode: 'cors',
      cache: 'no-store',
      signal: linked.signal,
    });
  } catch (err) {
    linked.cleanup();
    throw classifyFetchException(err, linked, { serverUrl: url, requestId });
  }

  let body;
  try {
    body = await readJsonSafe(response);
  } finally {
    linked.cleanup();
  }

  const { parsed, okJson } = body;

  if (response.status === 200 && okJson) {
    return {
      cancelled: Boolean(parsed.cancelled ?? true),
      alreadyFinished: false,
      notFound: false,
      requestId: parsed.request_id || requestId,
      status: parsed.status || 'cancelled',
      previousState: parsed.previous_state || 'unknown',
      httpStatus: 200,
      serverUrl: url,
      data: parsed,
    };
  }

  if (response.status === 409 && okJson && parsed.error_code === 'JOB_ALREADY_FINISHED') {
    return {
      cancelled: false,
      alreadyFinished: true,
      notFound: false,
      requestId: parsed.request_id || requestId,
      status: 'finished',
      previousState: 'finished',
      errorCode: 'JOB_ALREADY_FINISHED',
      httpStatus: 409,
      serverUrl: url,
      data: parsed,
    };
  }

  if (response.status === 404 && okJson && parsed.error_code === 'JOB_NOT_FOUND') {
    return {
      cancelled: false,
      alreadyFinished: false,
      notFound: true,
      requestId,
      status: 'not_found',
      previousState: null,
      errorCode: 'JOB_NOT_FOUND',
      httpStatus: 404,
      serverUrl: url,
      data: parsed,
    };
  }

  if (response.status === 403 && okJson && parsed.error_code === 'ORIGIN_NOT_ALLOWED') {
    throw new ApiClientError({
      kind: ERROR_KINDS.CONNECTION,
      errorCode: 'ORIGIN_NOT_ALLOWED',
      message: parsed.message || 'Origin not allowed by server CORS policy.',
      httpStatus: 403,
      retryable: false,
      requestId,
      serverUrl: url,
    });
  }

  throw new ApiClientError({
    kind: response.status >= 502 && response.status <= 504 ? ERROR_KINDS.CONNECTION : ERROR_KINDS.GENERATION,
    errorCode: (okJson && parsed.error_code) || `HTTP_${response.status}`,
    message:
      (okJson && parsed.message) ||
      `Cancel request failed with HTTP ${response.status}`,
    httpStatus: response.status,
    retryable: response.status >= 500,
    requestId,
    details: okJson && parsed.details ? parsed.details : {},
    serverUrl: url,
  });
}

/**
 * Configurable API client instance (handy for injecting custom fetch in tests).
 */
export class AssetInkApiClient {
  constructor({ fetchImpl = null, timeouts = {} } = {}) {
    this._fetchImpl = fetchImpl;
    this._timeouts = { ...DEFAULT_TIMEOUTS, ...timeouts };
  }

  checkHealth(baseUrl, signalOrOptions = null) {
    const opts = parseCallOptions(signalOrOptions);
    return checkHealth(baseUrl, {
      ...opts,
      fetchImpl: opts.fetchImpl || this._fetchImpl,
      timeoutMs: opts.timeoutMs ?? this._timeouts.healthMs,
    });
  }

  getCapabilities(baseUrl, signalOrOptions = null) {
    const opts = parseCallOptions(signalOrOptions);
    return getCapabilities(baseUrl, {
      ...opts,
      fetchImpl: opts.fetchImpl || this._fetchImpl,
      timeoutMs: opts.timeoutMs ?? this._timeouts.capabilitiesMs,
    });
  }

  generate(baseUrl, payload, signalOrOptions = null) {
    const opts = parseCallOptions(signalOrOptions);
    return generate(baseUrl, payload, {
      ...opts,
      fetchImpl: opts.fetchImpl || this._fetchImpl,
      timeoutMs: opts.timeoutMs ?? this._timeouts.generateMs,
    });
  }

  cancelJob(baseUrl, requestId, signalOrOptions = null) {
    const opts = parseCallOptions(signalOrOptions);
    return cancelJob(baseUrl, requestId, {
      ...opts,
      fetchImpl: opts.fetchImpl || this._fetchImpl,
      timeoutMs: opts.timeoutMs ?? this._timeouts.cancelMs,
    });
  }
}
