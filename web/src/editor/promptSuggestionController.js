/**
 * Client-side Prompt Suggestion Controller for Material Prompt and Global Prompt (Issue #158).
 *
 * Guarantees:
 * - Debounced POST /suggest-prompts requests with AbortController cancellation & timeouts.
 * - Full IME composition awareness (compositionstart / compositionend): never queries
 *   the server during unfinished Japanese or CJK IME composition.
 * - Strict stale-response discarding across request sequence, fieldKind, materialId,
 *   projectId, projectSwitchEpoch, connectionEpoch, and live text snapshot so responses
 *   arriving after edits or material/project switches never overwrite current chips.
 * - Auto-preview hold/release hooks that pause new auto-preview dispatches while typing,
 *   never cancel manual finish, never re-enable auto-preview when disabled by the user,
 *   and always auto-release on draw resume, idle timeout, request error/timeout, or disconnect.
 * - Natural delimiter appending via appendSuggestionText(currentText, phrase) handling
 *   Japanese ideographic commas and English commas cleanly without duplicate phrases.
 * - Graceful offline, unsupported-server, and timeout fallback: never auto-starts a GPU
 *   instance and never sends prompt text to any external LLM API.
 */

import {
  CLIENT_HEADER_VALUE,
  generateRequestId,
  validateServerUrl,
} from '../api/client.js';

export const VALID_FIELD_KINDS = Object.freeze(['material', 'global']);

export const PROMPT_SUGGESTION_STATUS = Object.freeze({
  IDLE: 'idle',
  COMPOSING: 'composing',
  DEBOUNCING: 'debouncing',
  LOADING: 'loading',
  READY: 'ready',
  UNAVAILABLE: 'unavailable',
  ERROR: 'error',
});

export const PROMPT_SUGGESTION_MESSAGES = Object.freeze({
  OFFLINE: 'Suggestions are unavailable while offline. Continue typing or drawing.',
  UNSUPPORTED: 'Prompt suggestions are not supported by the connected server.',
  TIMEOUT: 'Prompt suggestion request timed out. Continue typing or drawing.',
  REQUEST_FAILED: 'Unable to load prompt suggestions right now. Continue typing or drawing.',
  INVALID_RESPONSE: 'Received an unexpected prompt suggestion response from the server.',
  INVALID_SERVER_URL: 'Connected server URL is invalid for prompt suggestions.',
});

export const DEFAULT_SUGGESTION_CONFIG = Object.freeze({
  debounceMs: 350,
  requestTimeoutMs: 4500,
  holdIdleTimeoutMs: 4000,
  endpointPath: '/suggest-prompts',
  maxPreviousSuggestions: 12,
  expectedSuggestionCount: 3,
});

// Unicode codepoint constants (pure ASCII source so i18n audit stays strictly English-only).
const CODE_IDEOGRAPHIC_COMMA = 0x3001;
const CODE_IDEOGRAPHIC_PERIOD = 0x3002;
const CODE_KATAKANA_MIDDLE_DOT = 0x30fb;
const CODE_FULLWIDTH_COMMA = 0xff0c;
const CODE_FULLWIDTH_PERIOD = 0xff0e;
const CODE_FULLWIDTH_SLASH = 0xff0f;
const CODE_FULLWIDTH_SEMICOLON = 0xff1b;

const JP_COMMA = String.fromCharCode(CODE_IDEOGRAPHIC_COMMA);
const JP_PERIOD = String.fromCharCode(CODE_IDEOGRAPHIC_PERIOD);
const JP_MIDDLE_DOT = String.fromCharCode(CODE_KATAKANA_MIDDLE_DOT);
const FULLWIDTH_COMMA = String.fromCharCode(CODE_FULLWIDTH_COMMA);
const FULLWIDTH_PERIOD = String.fromCharCode(CODE_FULLWIDTH_PERIOD);
const FULLWIDTH_SLASH = String.fromCharCode(CODE_FULLWIDTH_SLASH);
const FULLWIDTH_SEMICOLON = String.fromCharCode(CODE_FULLWIDTH_SEMICOLON);

const CLAUSE_DELIMITER_CODES = new Set([
  CODE_IDEOGRAPHIC_COMMA,
  CODE_IDEOGRAPHIC_PERIOD,
  CODE_KATAKANA_MIDDLE_DOT,
  CODE_FULLWIDTH_COMMA,
  CODE_FULLWIDTH_PERIOD,
  CODE_FULLWIDTH_SLASH,
  CODE_FULLWIDTH_SEMICOLON,
  0x2c, // ','
  0x2e, // '.'
  0x3b, // ';'
  0x2f, // '/'
  0x0a, // '\n'
  0x0d, // '\r'
]);

const TRAILING_JP_DELIMITERS = new Set([
  JP_COMMA,
  JP_PERIOD,
  JP_MIDDLE_DOT,
  FULLWIDTH_COMMA,
  FULLWIDTH_PERIOD,
]);

const TRAILING_ASCII_DELIMITERS = new Set([',', ';']);

function defaultNowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function roundMs(value) {
  if (!Number.isFinite(value)) return null;
  return Math.round(value * 1000) / 1000;
}

/**
 * Return true if `text` contains Japanese Hiragana, Katakana, or CJK Unified Ideographs.
 */
export function containsJapaneseText(text) {
  if (typeof text !== 'string' || text.length === 0) {
    return false;
  }
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (
      (code >= 0x3040 && code <= 0x309f) ||
      (code >= 0x30a0 && code <= 0x30ff) ||
      (code >= 0x3400 && code <= 0x4dbf) ||
      (code >= 0x4e00 && code <= 0x9fff) ||
      (code >= 0xff65 && code <= 0xff9f)
    ) {
      return true;
    }
  }
  return false;
}

function containsLatinLetters(text) {
  return typeof text === 'string' && /[A-Za-z]/.test(text);
}

/**
 * Resolve prompt suggestion language ('ja' | 'en') following Issue #158 rules:
 * match currentText first; if empty, match materialName (for material fields) or userLanguage.
 */
export function detectPromptLanguage(
  currentText = '',
  materialName = '',
  userLanguage = 'en',
  fieldKind = 'material'
) {
  const trimmedText = typeof currentText === 'string' ? currentText.trim() : '';
  if (trimmedText) {
    if (containsJapaneseText(trimmedText)) return 'ja';
    if (containsLatinLetters(trimmedText)) return 'en';
  }

  if (fieldKind === 'material') {
    const trimmedMat = typeof materialName === 'string' ? materialName.trim() : '';
    if (trimmedMat) {
      if (containsJapaneseText(trimmedMat)) return 'ja';
      if (containsLatinLetters(trimmedMat)) return 'en';
    }
  }

  const lang = typeof userLanguage === 'string' ? userLanguage.trim().toLowerCase() : 'en';
  if (lang.startsWith('ja') || lang === 'jp' || lang === 'japanese') {
    return 'ja';
  }
  return 'en';
}

/**
 * Split prompt text into trimmed non-empty clauses across both Japanese and English delimiters.
 */
export function splitPromptClauses(text) {
  if (typeof text !== 'string' || !text.trim()) {
    return [];
  }
  const clauses = [];
  let start = 0;
  for (let i = 0; i <= text.length; i += 1) {
    const atEnd = i === text.length;
    const isDelim = !atEnd && CLAUSE_DELIMITER_CODES.has(text.charCodeAt(i));
    if (atEnd || isDelim) {
      const piece = text.slice(start, i).trim();
      if (piece) {
        clauses.push(piece);
      }
      start = i + 1;
    }
  }
  return clauses;
}

/**
 * Normalize a clause for case-insensitive, whitespace/punctuation-insensitive duplicate detection.
 */
export function normalizeSuggestionClause(text) {
  if (typeof text !== 'string') return '';
  const nfkc = typeof text.normalize === 'function' ? text.normalize('NFKC') : text;
  let out = '';
  for (let i = 0; i < nfkc.length; i += 1) {
    const code = nfkc.charCodeAt(i);
    if (
      code <= 0x20 ||
      CLAUSE_DELIMITER_CODES.has(code) ||
      code === 0x21 || // '!'
      code === 0x3f || // '?'
      code === 0x3a || // ':'
      code === 0x22 || // '"'
      code === 0x27 || // '\''
      code === 0x2d || // '-'
      code === 0x5f || // '_'
      code === 0x3000 // ideographic space
    ) {
      continue;
    }
    out += nfkc[i].toLowerCase();
  }
  return out;
}

/**
 * Return true if `currentText` already contains `phrase` as a matching clause.
 */
export function hasSuggestionPhrase(currentText, phrase) {
  const targetKey = normalizeSuggestionClause(phrase);
  if (!targetKey) return true;
  const fullKey = normalizeSuggestionClause(currentText);
  if (fullKey && fullKey === targetKey) {
    return true;
  }
  const clauses = splitPromptClauses(currentText);
  for (const clause of clauses) {
    if (normalizeSuggestionClause(clause) === targetKey) {
      return true;
    }
  }
  return false;
}

/**
 * Append a tapped suggestion phrase to `currentText` using a natural delimiter
 * (Japanese ideographic comma vs English ', ') without adding duplicate phrases.
 */
export function appendSuggestionText(currentText, phrase) {
  const base = typeof currentText === 'string' ? currentText : '';
  const cleanPhrase = typeof phrase === 'string' ? phrase.trim() : '';
  if (!cleanPhrase) {
    return base;
  }

  const trimmedBase = base.trim();
  if (!trimmedBase) {
    return cleanPhrase;
  }

  if (hasSuggestionPhrase(trimmedBase, cleanPhrase)) {
    return base;
  }

  const lastChar = trimmedBase[trimmedBase.length - 1];
  if (TRAILING_JP_DELIMITERS.has(lastChar)) {
    return `${trimmedBase}${cleanPhrase}`;
  }
  if (TRAILING_ASCII_DELIMITERS.has(lastChar)) {
    return `${trimmedBase} ${cleanPhrase}`;
  }
  if (lastChar === '.') {
    return `${trimmedBase} ${cleanPhrase}`;
  }

  const useJapaneseDelimiter =
    containsJapaneseText(cleanPhrase) || containsJapaneseText(trimmedBase);
  const delimiter = useJapaneseDelimiter ? JP_COMMA : ', ';
  return `${trimmedBase}${delimiter}${cleanPhrase}`;
}

const fallbackUndoStacks = new WeakMap();
const fallbackUndoBound = new WeakSet();
const MAX_FALLBACK_UNDO_ENTRIES = 50;

function isHighSurrogate(code) {
  return code >= 0xd800 && code <= 0xdbff;
}

function isLowSurrogate(code) {
  return code >= 0xdc00 && code <= 0xdfff;
}

/**
 * Compute the minimal replacement range `(replaceStart, replaceEnd, insertedText)`
 * that transforms `prevValue` into `nextValue`.
 */
export function computeMinimalTextReplacement(prevValue, nextValue) {
  const prev = typeof prevValue === 'string' ? prevValue : '';
  const next = typeof nextValue === 'string' ? nextValue : '';
  const minLen = Math.min(prev.length, next.length);

  let prefixLen = 0;
  while (prefixLen < minLen && prev.charCodeAt(prefixLen) === next.charCodeAt(prefixLen)) {
    prefixLen += 1;
  }
  if (
    prefixLen > 0 &&
    isHighSurrogate(prev.charCodeAt(prefixLen - 1)) &&
    ((prefixLen < prev.length && isLowSurrogate(prev.charCodeAt(prefixLen))) ||
      (prefixLen < next.length && isLowSurrogate(next.charCodeAt(prefixLen))))
  ) {
    prefixLen -= 1;
  }

  let suffixLen = 0;
  const maxSuffix = minLen - prefixLen;
  while (
    suffixLen < maxSuffix &&
    prev.charCodeAt(prev.length - 1 - suffixLen) ===
      next.charCodeAt(next.length - 1 - suffixLen)
  ) {
    suffixLen += 1;
  }
  if (
    suffixLen > 0 &&
    isLowSurrogate(prev.charCodeAt(prev.length - suffixLen)) &&
    isHighSurrogate(prev.charCodeAt(prev.length - 1 - suffixLen))
  ) {
    suffixLen -= 1;
  }

  return {
    replaceStart: prefixLen,
    replaceEnd: prev.length - suffixLen,
    insertedText: next.slice(prefixLen, next.length - suffixLen),
  };
}

function setTextareaSelection(textarea, start, end) {
  if (!textarea) return;
  if (typeof textarea.setSelectionRange === 'function') {
    try {
      textarea.setSelectionRange(start, end);
      return;
    } catch {
      // Fall through to property assignment for minimal mocks.
    }
  }
  if ('selectionStart' in textarea && 'selectionEnd' in textarea) {
    textarea.selectionStart = start;
    textarea.selectionEnd = end;
  }
}

function dispatchTextareaInputEvent(textarea) {
  if (!textarea || typeof textarea.dispatchEvent !== 'function') return;
  let evt = null;
  if (typeof Event === 'function') {
    try {
      evt = new Event('input', { bubbles: true });
    } catch {
      evt = null;
    }
  }
  if (!evt) {
    evt = { type: 'input', bubbles: true, target: textarea, currentTarget: textarea };
  }
  textarea.dispatchEvent(evt);
}

function recordFallbackUndoEntry(textarea, entry) {
  let stack = fallbackUndoStacks.get(textarea);
  if (!stack) {
    stack = [];
    fallbackUndoStacks.set(textarea, stack);
  }
  stack.push(entry);
  if (stack.length > MAX_FALLBACK_UNDO_ENTRIES) {
    stack.shift();
  }

  if (fallbackUndoBound.has(textarea) || typeof textarea.addEventListener !== 'function') {
    return;
  }
  fallbackUndoBound.add(textarea);

  textarea.addEventListener('keydown', (e) => {
    if (!e || e.isComposing || e.shiftKey || e.altKey) return;
    if (!(e.metaKey || e.ctrlKey)) return;
    if (e.key !== 'z' && e.key !== 'Z') return;

    const currentStack = fallbackUndoStacks.get(textarea);
    if (!currentStack || currentStack.length === 0) return;

    const top = currentStack[currentStack.length - 1];
    if (textarea.value !== top.nextValue) return;

    currentStack.pop();
    if (typeof e.preventDefault === 'function') {
      e.preventDefault();
    }
    textarea.value = top.prevValue;
    setTextareaSelection(textarea, top.replaceStart, top.replaceStart);
    dispatchTextareaInputEvent(textarea);
  });
}

/**
 * Replace textarea text through `document.execCommand('insertText', ...)` on the minimal
 * diff range so Chrome & Safari preserve the native 1-step Undo stack (Cmd+Z and
 * `document.execCommand('undo')`), falling back cleanly to `setRangeText` / `.value`
 * with a per-textarea fallback undo stack when `execCommand` is unavailable.
 */
export function applyUndoableTextareaReplacement(textarea, nextText, options = {}) {
  if (!textarea) {
    return {
      applied: false,
      method: 'noop',
      prevValue: '',
      nextText: '',
      replaceStart: 0,
      replaceEnd: 0,
      insertedText: '',
    };
  }

  const prevValue = typeof textarea.value === 'string' ? textarea.value : '';
  const targetText = typeof nextText === 'string' ? nextText : '';
  if (prevValue === targetText) {
    return {
      applied: false,
      method: 'noop',
      prevValue,
      nextText: targetText,
      replaceStart: prevValue.length,
      replaceEnd: prevValue.length,
      insertedText: '',
    };
  }

  const { replaceStart, replaceEnd, insertedText } = computeMinimalTextReplacement(
    prevValue,
    targetText
  );

  if (typeof textarea.focus === 'function') {
    try {
      textarea.focus({ preventScroll: true });
    } catch {
      textarea.focus();
    }
  }
  setTextareaSelection(textarea, replaceStart, replaceEnd);

  const doc =
    (options && options.doc) ||
    textarea.ownerDocument ||
    (typeof document !== 'undefined' ? document : null);

  let execCommandApplied = false;
  if (doc && typeof doc.execCommand === 'function') {
    try {
      const ok = doc.execCommand('insertText', false, insertedText);
      if (ok !== false && textarea.value === targetText) {
        execCommandApplied = true;
      }
    } catch {
      execCommandApplied = false;
    }
  }

  if (execCommandApplied) {
    return {
      applied: true,
      method: 'execCommand',
      prevValue,
      nextText: targetText,
      replaceStart,
      replaceEnd,
      insertedText,
    };
  }

  let method = 'value';
  if (typeof textarea.setRangeText === 'function') {
    try {
      textarea.setRangeText(insertedText, replaceStart, replaceEnd, 'end');
      if (textarea.value === targetText) {
        method = 'setRangeText';
      }
    } catch {
      // Fall through to direct value assignment.
    }
  }
  if (textarea.value !== targetText) {
    textarea.value = targetText;
    method = 'value';
  }

  const caretEnd = replaceStart + insertedText.length;
  setTextareaSelection(textarea, caretEnd, caretEnd);
  recordFallbackUndoEntry(textarea, {
    prevValue,
    nextValue: targetText,
    replaceStart,
    replaceEnd,
    insertedText,
  });
  dispatchTextareaInputEvent(textarea);

  return {
    applied: true,
    method,
    prevValue,
    nextText: targetText,
    replaceStart,
    replaceEnd,
    insertedText,
  };
}

/**
 * Validate and deduplicate a server-returned suggestion list (requires 3 distinct non-empty strings).
 */
export function sanitizeSuggestionList(
  rawList,
  expectedCount = DEFAULT_SUGGESTION_CONFIG.expectedSuggestionCount
) {
  if (!Array.isArray(rawList)) {
    return null;
  }
  const seen = new Set();
  const clean = [];
  for (const item of rawList) {
    if (typeof item !== 'string') continue;
    const trimmed = item.trim();
    const key = normalizeSuggestionClause(trimmed);
    if (!trimmed || !key || seen.has(key)) continue;
    seen.add(key);
    clean.push(trimmed);
    if (clean.length === expectedCount) {
      break;
    }
  }
  return clean.length === expectedCount ? clean : null;
}

function buildConnectionSnapshot(connectionManager, getConnectionState) {
  if (typeof getConnectionState === 'function') {
    const state = getConnectionState() || {};
    return {
      connected: Boolean(state.connected),
      serverUrl: typeof state.serverUrl === 'string' ? state.serverUrl : null,
      capabilities: state.capabilities || null,
      connectionEpoch: Number(state.connectionEpoch || 0),
    };
  }
  if (connectionManager) {
    const selected =
      typeof connectionManager.getSelectedServer === 'function'
        ? connectionManager.getSelectedServer()
        : null;
    return {
      connected: connectionManager.connectionState === 'connected',
      serverUrl: selected && typeof selected.url === 'string' ? selected.url : null,
      capabilities: connectionManager.capabilities || null,
      connectionEpoch: Number(connectionManager.connectionEpoch || 0),
    };
  }
  return {
    connected: false,
    serverUrl: null,
    capabilities: null,
    connectionEpoch: 0,
  };
}

function isSuggestionCapabilitySupported(capabilities) {
  if (!capabilities || typeof capabilities !== 'object') {
    // Unknown capabilities: allow optimistic request and handle 404/405/501 gracefully.
    return true;
  }
  if (
    capabilities.prompt_suggestions &&
    typeof capabilities.prompt_suggestions === 'object' &&
    capabilities.prompt_suggestions.supported === false
  ) {
    return false;
  }
  if (
    capabilities.features &&
    typeof capabilities.features === 'object' &&
    capabilities.features.prompt_suggestions === false
  ) {
    return false;
  }
  return true;
}

export class PromptSuggestionController {
  constructor({
    fetchImpl = null,
    connectionManager = null,
    getConnectionState = null,
    getProjectContext = null,
    getAutoPreviewEnabled = null,
    onHoldAutoPreview = null,
    onReleaseAutoPreview = null,
    debounceMs = DEFAULT_SUGGESTION_CONFIG.debounceMs,
    requestTimeoutMs = DEFAULT_SUGGESTION_CONFIG.requestTimeoutMs,
    holdIdleTimeoutMs = DEFAULT_SUGGESTION_CONFIG.holdIdleTimeoutMs,
    endpointPath = DEFAULT_SUGGESTION_CONFIG.endpointPath,
    maxPreviousSuggestions = DEFAULT_SUGGESTION_CONFIG.maxPreviousSuggestions,
    userLanguage = 'en',
    nowMs = defaultNowMs,
    setTimeoutFn = (fn, ms) => setTimeout(fn, ms),
    clearTimeoutFn = (id) => clearTimeout(id),
    requestIdFactory = generateRequestId,
  } = {}) {
    this._fetch =
      fetchImpl ||
      (typeof globalThis !== 'undefined' && typeof globalThis.fetch === 'function'
        ? globalThis.fetch.bind(globalThis)
        : null);
    this._connectionManager = connectionManager;
    this._getConnectionState = getConnectionState;
    this._getProjectContext =
      typeof getProjectContext === 'function'
        ? getProjectContext
        : () => ({ projectId: this._activeContext.projectId, projectSwitchEpoch: this._activeContext.projectSwitchEpoch });
    this._getAutoPreviewEnabled =
      typeof getAutoPreviewEnabled === 'function'
        ? getAutoPreviewEnabled
        : () => {
            if (this._connectionManager) {
              return !Boolean(this._connectionManager.autoPreviewPaused);
            }
            return true;
          };
    this._onHoldAutoPreview = typeof onHoldAutoPreview === 'function' ? onHoldAutoPreview : null;
    this._onReleaseAutoPreview =
      typeof onReleaseAutoPreview === 'function' ? onReleaseAutoPreview : null;

    this.debounceMs = Math.max(0, Number(debounceMs) || 0);
    this.requestTimeoutMs = Math.max(50, Number(requestTimeoutMs) || DEFAULT_SUGGESTION_CONFIG.requestTimeoutMs);
    this.holdIdleTimeoutMs = Math.max(50, Number(holdIdleTimeoutMs) || DEFAULT_SUGGESTION_CONFIG.holdIdleTimeoutMs);
    this._endpointPath =
      typeof endpointPath === 'string' && endpointPath.startsWith('/')
        ? endpointPath
        : DEFAULT_SUGGESTION_CONFIG.endpointPath;
    this._maxPreviousSuggestions = Math.max(
      3,
      Number(maxPreviousSuggestions) || DEFAULT_SUGGESTION_CONFIG.maxPreviousSuggestions
    );
    this._userLanguage = typeof userLanguage === 'string' && userLanguage.trim() ? userLanguage.trim() : 'en';
    this._nowMs = nowMs;
    this._setTimeout = setTimeoutFn;
    this._clearTimeout = clearTimeoutFn;
    this._requestIdFactory = requestIdFactory;

    this._destroyed = false;
    this._listeners = new Set();

    // Sequence & active target context
    this._seq = 0;
    this._activeContext = {
      fieldKind: 'material',
      materialId: null,
      projectId: null,
      projectSwitchEpoch: 0,
      currentText: '',
      materialName: '',
      globalStyle: '',
    };

    // Runtime state
    this._status = PROMPT_SUGGESTION_STATUS.IDLE;
    this._suggestions = [];
    this._previousSuggestions = [];
    this._isComposing = false;
    this._supported = true;
    this._unsupportedConnectionEpoch = null;
    this._lastError = null;
    this._lastLatencyMs = null;
    this._lastBackend = null;
    this._lastLanguage = null;

    // Auto-preview hold tracking
    this._holdActive = false;
    this._holdToken = 0;
    this._userDisabledAutoPreviewDuringHold = false;
    this._holdIdleTimerId = null;

    // Debounce & in-flight transport tracking
    this._debounceTimerId = null;
    this._inFlightAbort = null;
    this._inFlightRequestId = null;

    // Telemetry counters
    this._stats = {
      requestsSent: 0,
      responsesApplied: 0,
      discardedStale: 0,
      skippedComposing: 0,
      skippedOffline: 0,
      skippedUnsupported: 0,
      timeouts: 0,
      errors: 0,
      holdsAcquired: 0,
      holdsReleased: 0,
      holdsAutoReleasedTimeout: 0,
      suggestionsApplied: 0,
    };
  }

  subscribe(listener) {
    if (typeof listener !== 'function') {
      throw new TypeError('Listener must be a function.');
    }
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit() {
    if (this._destroyed) return;
    const snapshot = this.getState();
    for (const listener of Array.from(this._listeners)) {
      try {
        listener(snapshot);
      } catch {
        // Keep controller isolated from UI subscriber errors.
      }
    }
  }

  getState() {
    return {
      status: this._status,
      suggestions: this._suggestions.slice(),
      fieldKind: this._activeContext.fieldKind,
      materialId: this._activeContext.materialId,
      projectId: this._activeContext.projectId,
      projectSwitchEpoch: this._activeContext.projectSwitchEpoch,
      isComposing: this._isComposing,
      holdActive: this._holdActive,
      supported: this._supported,
      lastError: this._lastError ? { ...this._lastError } : null,
      lastLatencyMs: this._lastLatencyMs,
      lastBackend: this._lastBackend,
      lastLanguage: this._lastLanguage,
      stats: { ...this._stats },
    };
  }

  _readConnection() {
    return buildConnectionSnapshot(this._connectionManager, this._getConnectionState);
  }

  _readProjectContext() {
    const ctx = this._getProjectContext ? this._getProjectContext() : null;
    return {
      projectId:
        ctx && ctx.projectId !== undefined ? ctx.projectId : this._activeContext.projectId,
      projectSwitchEpoch:
        ctx && ctx.projectSwitchEpoch !== undefined
          ? Number(ctx.projectSwitchEpoch)
          : this._activeContext.projectSwitchEpoch,
    };
  }

  _isAutoPreviewCurrentlyEnabled() {
    try {
      return Boolean(this._getAutoPreviewEnabled());
    } catch {
      return false;
    }
  }

  _normalizeContextInput(input = {}) {
    const proj = this._readProjectContext();
    const fieldKind =
      input.fieldKind === 'global' || input.fieldKind === 'material'
        ? input.fieldKind
        : this._activeContext.fieldKind;
    return {
      fieldKind,
      materialId:
        fieldKind === 'global'
          ? null
          : input.materialId !== undefined
            ? input.materialId
            : this._activeContext.materialId,
      projectId: input.projectId !== undefined ? input.projectId : proj.projectId,
      projectSwitchEpoch:
        input.projectSwitchEpoch !== undefined
          ? Number(input.projectSwitchEpoch)
          : proj.projectSwitchEpoch,
      currentText:
        typeof input.currentText === 'string'
          ? input.currentText
          : this._activeContext.currentText,
      materialName:
        fieldKind === 'global'
          ? ''
          : typeof input.materialName === 'string'
            ? input.materialName
            : this._activeContext.materialName,
      globalStyle:
        fieldKind === 'global'
          ? ''
          : typeof input.globalStyle === 'string'
            ? input.globalStyle
            : this._activeContext.globalStyle,
    };
  }

  _clearDebounceTimer() {
    if (this._debounceTimerId !== null) {
      this._clearTimeout(this._debounceTimerId);
      this._debounceTimerId = null;
    }
  }

  _clearHoldIdleTimer() {
    if (this._holdIdleTimerId !== null) {
      this._clearTimeout(this._holdIdleTimerId);
      this._holdIdleTimerId = null;
    }
  }

  _abortInFlight() {
    if (this._inFlightAbort) {
      try {
        this._inFlightAbort.abort();
      } catch {
        // Ignore abort errors on already-settled controllers.
      }
      this._inFlightAbort = null;
      this._inFlightRequestId = null;
    }
  }

  /**
   * Acquire or refresh the auto-preview typing hold.
   * Does nothing if auto-preview is currently disabled by the user.
   */
  _engageOrRefreshHold(reason = 'typing') {
    if (this._destroyed) return false;
    if (!this._isAutoPreviewCurrentlyEnabled()) {
      return false;
    }

    if (!this._holdActive) {
      this._holdActive = true;
      this._holdToken += 1;
      this._userDisabledAutoPreviewDuringHold = false;
      this._stats.holdsAcquired += 1;
      if (this._onHoldAutoPreview) {
        try {
          this._onHoldAutoPreview({
            reason,
            holdToken: this._holdToken,
          });
        } catch {
          // Isolate hook errors.
        }
      }
    }

    this._clearHoldIdleTimer();
    const expectedToken = this._holdToken;
    this._holdIdleTimerId = this._setTimeout(() => {
      this._holdIdleTimerId = null;
      if (this._destroyed || !this._holdActive || this._holdToken !== expectedToken) {
        return;
      }
      this._stats.holdsAutoReleasedTimeout += 1;
      this.releaseAutoPreviewHold('idle_timeout');
    }, this.holdIdleTimeoutMs);

    return true;
  }

  /**
   * Release any active auto-preview typing hold.
   * Guarantees `shouldResumeAutoPreview` is strictly false if the user disabled auto-preview
   * either before or during the hold.
   */
  releaseAutoPreviewHold(reason = 'manual_release') {
    this._clearHoldIdleTimer();
    if (!this._holdActive) {
      return false;
    }
    const token = this._holdToken;
    this._holdActive = false;
    const stillEnabled =
      !this._userDisabledAutoPreviewDuringHold && this._isAutoPreviewCurrentlyEnabled();
    this._userDisabledAutoPreviewDuringHold = false;
    this._stats.holdsReleased += 1;

    if (this._onReleaseAutoPreview) {
      try {
        this._onReleaseAutoPreview({
          reason,
          holdToken: token,
          shouldResumeAutoPreview: stillEnabled,
        });
      } catch {
        // Isolate hook errors.
      }
    }
    this._emit();
    return true;
  }

  /**
   * Notify the controller when the user explicitly toggles auto-preview on/off.
   * If turned off during an active hold, guarantees hold release will never re-enable it.
   */
  notifyUserAutoPreviewChanged(enabled) {
    if (!enabled) {
      if (this._holdActive) {
        this._userDisabledAutoPreviewDuringHold = true;
        this.releaseAutoPreviewHold('user_disabled_auto_preview');
      }
    }
  }

  /**
   * Track active context (field, material, project) and invalidate stale requests on switches.
   */
  setActiveContext(context = {}) {
    const next = this._normalizeContextInput(context);
    const contextChanged =
      next.fieldKind !== this._activeContext.fieldKind ||
      next.materialId !== this._activeContext.materialId ||
      next.projectId !== this._activeContext.projectId ||
      next.projectSwitchEpoch !== this._activeContext.projectSwitchEpoch;

    this._activeContext = next;
    if (contextChanged) {
      this._seq += 1;
      this._clearDebounceTimer();
      this._abortInFlight();
      this._isComposing = false;
      this._suggestions = [];
      this._previousSuggestions = [];
      this._lastError = null;
      this._status = PROMPT_SUGGESTION_STATUS.IDLE;
      this._emit();
    }
    return contextChanged;
  }

  /**
   * IME compositionstart handler: suspends debounced queries and aborts in-flight requests.
   */
  handleCompositionStart(context = {}) {
    if (this._destroyed) return;
    this._activeContext = this._normalizeContextInput(context);
    this._isComposing = true;
    this._seq += 1;
    this._clearDebounceTimer();
    this._abortInFlight();
    this._engageOrRefreshHold('composition_start');
    this._status = PROMPT_SUGGESTION_STATUS.COMPOSING;
    this._emit();
  }

  /**
   * IME compositionend handler: resumes querying for the committed text.
   */
  handleCompositionEnd(context = {}, { immediate = false } = {}) {
    if (this._destroyed) return;
    this._activeContext = this._normalizeContextInput(context);
    this._isComposing = false;
    this._engageOrRefreshHold('composition_end');
    this.scheduleSuggestions(this._activeContext, {
      immediate,
      reason: 'composition_end',
    });
  }

  /**
   * Text input handler: ignores network dispatch while IME composition is active;
   * otherwise holds auto-preview and schedules a debounced suggestion request.
   */
  handleInputChange(context = {}) {
    if (this._destroyed) return;
    this._activeContext = this._normalizeContextInput(context);
    this._engageOrRefreshHold('typing');

    if (this._isComposing) {
      this._stats.skippedComposing += 1;
      this._seq += 1;
      this._clearDebounceTimer();
      this._abortInFlight();
      this._status = PROMPT_SUGGESTION_STATUS.COMPOSING;
      this._emit();
      return;
    }

    this.scheduleSuggestions(this._activeContext, {
      immediate: false,
      reason: 'input_change',
    });
  }

  /**
   * Trigger initial suggestions when opening an empty Global Prompt or committing a material name.
   */
  handleFieldOpen(context = {}, { immediate = true } = {}) {
    if (this._destroyed) return;
    this.setActiveContext(context);
    this.scheduleSuggestions(this._activeContext, {
      immediate,
      reason: 'field_open',
      engageHold: false,
    });
  }

  handleMaterialNameCommitted(context = {}, { immediate = true } = {}) {
    if (this._destroyed) return;
    this.setActiveContext({ ...context, fieldKind: 'material' });
    this.scheduleSuggestions(this._activeContext, {
      immediate,
      reason: 'material_name_committed',
      engageHold: false,
    });
  }

  handleMaterialSwitch(materialId, context = {}) {
    this.setActiveContext({
      ...context,
      fieldKind: 'material',
      materialId,
    });
    this.releaseAutoPreviewHold('material_switch');
  }

  handleProjectSwitch(projectId, projectSwitchEpoch = null, context = {}) {
    const nextEpoch =
      projectSwitchEpoch !== null && projectSwitchEpoch !== undefined
        ? Number(projectSwitchEpoch)
        : this._activeContext.projectSwitchEpoch + 1;
    this.setActiveContext({
      ...context,
      projectId,
      projectSwitchEpoch: nextEpoch,
    });
    this.releaseAutoPreviewHold('project_switch');
  }

  handleDrawResume() {
    if (this._destroyed) return;
    this._clearDebounceTimer();
    this.releaseAutoPreviewHold('draw_resume');
  }

  handleFieldBlur() {
    if (this._destroyed) return;
    this.releaseAutoPreviewHold('field_blur');
  }

  handleDisconnect() {
    if (this._destroyed) return;
    this._seq += 1;
    this._clearDebounceTimer();
    this._abortInFlight();
    this._suggestions = [];
    this._status = PROMPT_SUGGESTION_STATUS.UNAVAILABLE;
    this._lastError = {
      code: 'OFFLINE',
      message: PROMPT_SUGGESTION_MESSAGES.OFFLINE,
    };
    this.releaseAutoPreviewHold('disconnect');
    this._emit();
  }

  /**
   * Append a tapped suggestion chip to `currentText` once with a natural delimiter
   * and optionally request 3 fresh follow-up chips.
   */
  selectSuggestion(indexOrPhrase, options = {}) {
    const phrase =
      typeof indexOrPhrase === 'number'
        ? this._suggestions[indexOrPhrase] || ''
        : typeof indexOrPhrase === 'string'
          ? indexOrPhrase.trim()
          : '';
    const baseText =
      typeof options.currentText === 'string'
        ? options.currentText
        : this._activeContext.currentText;

    if (!phrase) {
      return { applied: false, phrase: null, nextText: baseText };
    }

    const nextText = appendSuggestionText(baseText, phrase);
    const applied = nextText !== baseText;

    if (applied) {
      this._stats.suggestionsApplied += 1;
      this._recordPreviousSuggestions(this._suggestions);
      this._activeContext = this._normalizeContextInput({
        ...options,
        currentText: nextText,
      });
      if (options.requestFollowUp !== false) {
        this._engageOrRefreshHold('suggestion_tap');
        this.scheduleSuggestions(this._activeContext, {
          immediate: true,
          reason: 'suggestion_tap',
        });
      } else {
        this._emit();
      }
    }

    return { applied, phrase, nextText };
  }

  _recordPreviousSuggestions(items) {
    if (!Array.isArray(items) || items.length === 0) return;
    const seen = new Set(this._previousSuggestions.map((s) => normalizeSuggestionClause(s)));
    for (const item of items) {
      const key = normalizeSuggestionClause(item);
      if (key && !seen.has(key)) {
        seen.add(key);
        this._previousSuggestions.push(item);
      }
    }
    if (this._previousSuggestions.length > this._maxPreviousSuggestions) {
      this._previousSuggestions = this._previousSuggestions.slice(
        this._previousSuggestions.length - this._maxPreviousSuggestions
      );
    }
  }

  /**
   * Schedule a debounced or immediate POST /suggest-prompts request for the given context.
   */
  scheduleSuggestions(
    context = {},
    { immediate = false, reason = 'manual', engageHold = true } = {}
  ) {
    if (this._destroyed) return null;
    this._activeContext = this._normalizeContextInput(context);

    if (this._isComposing) {
      this._stats.skippedComposing += 1;
      return null;
    }

    this._seq += 1;
    const targetSeq = this._seq;
    this._clearDebounceTimer();
    this._abortInFlight();

    if (engageHold) {
      this._engageOrRefreshHold(reason);
    }

    const snapshot = {
      ...this._activeContext,
      seq: targetSeq,
      previousSuggestions: this._previousSuggestions.slice(),
    };

    if (immediate || this.debounceMs === 0) {
      return this._executeRequest(snapshot);
    }

    this._status = PROMPT_SUGGESTION_STATUS.DEBOUNCING;
    this._emit();

    this._debounceTimerId = this._setTimeout(() => {
      this._debounceTimerId = null;
      if (this._destroyed || this._isComposing || this._seq !== targetSeq) {
        return;
      }
      this._executeRequest(snapshot);
    }, this.debounceMs);

    return null;
  }

  _isSnapshotFresh(snapshot, connEpochAtSend) {
    if (this._destroyed || this._isComposing) return false;
    if (snapshot.seq !== this._seq) return false;

    const liveConn = this._readConnection();
    if (!liveConn.connected || liveConn.connectionEpoch !== connEpochAtSend) {
      return false;
    }

    const liveProj = this._readProjectContext();
    if (
      liveProj.projectId !== snapshot.projectId ||
      liveProj.projectSwitchEpoch !== snapshot.projectSwitchEpoch
    ) {
      return false;
    }

    const active = this._activeContext;
    if (
      active.fieldKind !== snapshot.fieldKind ||
      active.materialId !== snapshot.materialId ||
      active.currentText !== snapshot.currentText ||
      active.materialName !== snapshot.materialName ||
      active.globalStyle !== snapshot.globalStyle
    ) {
      return false;
    }

    return true;
  }

  async _executeRequest(snapshot) {
    if (this._destroyed || this._isComposing || snapshot.seq !== this._seq) {
      return null;
    }

    const conn = this._readConnection();
    // Never auto-start GPU or query while offline/disconnected.
    if (!conn.connected || !conn.serverUrl) {
      this._stats.skippedOffline += 1;
      this._suggestions = [];
      this._status = PROMPT_SUGGESTION_STATUS.UNAVAILABLE;
      this._lastError = {
        code: 'OFFLINE',
        message: PROMPT_SUGGESTION_MESSAGES.OFFLINE,
      };
      this.releaseAutoPreviewHold('offline');
      this._emit();
      return null;
    }

    const urlCheck = validateServerUrl(conn.serverUrl);
    if (!urlCheck.valid) {
      this._stats.errors += 1;
      this._suggestions = [];
      this._status = PROMPT_SUGGESTION_STATUS.ERROR;
      this._lastError = {
        code: 'INVALID_SERVER_URL',
        message: PROMPT_SUGGESTION_MESSAGES.INVALID_SERVER_URL,
      };
      this.releaseAutoPreviewHold('invalid_server_url');
      this._emit();
      return null;
    }

    if (
      this._unsupportedConnectionEpoch === conn.connectionEpoch ||
      !isSuggestionCapabilitySupported(conn.capabilities)
    ) {
      this._stats.skippedUnsupported += 1;
      this._supported = false;
      this._suggestions = [];
      this._status = PROMPT_SUGGESTION_STATUS.UNAVAILABLE;
      this._lastError = {
        code: 'UNSUPPORTED',
        message: PROMPT_SUGGESTION_MESSAGES.UNSUPPORTED,
      };
      this.releaseAutoPreviewHold('unsupported');
      this._emit();
      return null;
    }

    if (!this._fetch) {
      this._stats.errors += 1;
      this._status = PROMPT_SUGGESTION_STATUS.UNAVAILABLE;
      this._lastError = {
        code: 'FETCH_UNAVAILABLE',
        message: PROMPT_SUGGESTION_MESSAGES.OFFLINE,
      };
      this.releaseAutoPreviewHold('fetch_unavailable');
      this._emit();
      return null;
    }

    const requestId = this._requestIdFactory('suggest');
    const abortController = new AbortController();
    this._inFlightAbort = abortController;
    this._inFlightRequestId = requestId;
    this._supported = true;
    this._status = PROMPT_SUGGESTION_STATUS.LOADING;
    this._lastError = null;
    this._emit();

    let timedOut = false;
    const timeoutId = this._setTimeout(() => {
      timedOut = true;
      try {
        abortController.abort();
      } catch {
        // Ignore abort errors.
      }
    }, this.requestTimeoutMs);

    const payload = {
      request_id: requestId,
      field_kind: snapshot.fieldKind,
      current_text: snapshot.currentText,
      material_name: snapshot.fieldKind === 'material' ? snapshot.materialName : '',
      global_style: snapshot.fieldKind === 'material' ? snapshot.globalStyle : '',
      previous_suggestions: snapshot.previousSuggestions,
      user_language: this._userLanguage,
      detected_language: detectPromptLanguage(
        snapshot.currentText,
        snapshot.materialName,
        this._userLanguage,
        snapshot.fieldKind
      ),
    };

    const t0 = this._nowMs();
    this._stats.requestsSent += 1;

    try {
      const response = await this._fetch(`${urlCheck.url}${this._endpointPath}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'application/json',
          'X-AssetInk-Client': CLIENT_HEADER_VALUE,
          'X-Request-Id': requestId,
        },
        body: JSON.stringify(payload),
        signal: abortController.signal,
      });

      this._clearTimeout(timeoutId);
      if (this._inFlightAbort === abortController) {
        this._inFlightAbort = null;
        this._inFlightRequestId = null;
      }

      if (!this._isSnapshotFresh(snapshot, conn.connectionEpoch)) {
        this._stats.discardedStale += 1;
        return null;
      }

      if (response.status === 404 || response.status === 405 || response.status === 501) {
        this._unsupportedConnectionEpoch = conn.connectionEpoch;
        this._supported = false;
        this._stats.skippedUnsupported += 1;
        this._suggestions = [];
        this._status = PROMPT_SUGGESTION_STATUS.UNAVAILABLE;
        this._lastError = {
          code: 'UNSUPPORTED',
          httpStatus: response.status,
          message: PROMPT_SUGGESTION_MESSAGES.UNSUPPORTED,
        };
        this.releaseAutoPreviewHold('unsupported');
        this._emit();
        return null;
      }

      if (!response.ok) {
        this._stats.errors += 1;
        this._status = PROMPT_SUGGESTION_STATUS.ERROR;
        this._lastError = {
          code: 'HTTP_ERROR',
          httpStatus: response.status,
          message: PROMPT_SUGGESTION_MESSAGES.REQUEST_FAILED,
        };
        this.releaseAutoPreviewHold('request_error');
        this._emit();
        return null;
      }

      let body = null;
      try {
        body = await response.json();
      } catch {
        body = null;
      }

      if (!this._isSnapshotFresh(snapshot, conn.connectionEpoch)) {
        this._stats.discardedStale += 1;
        return null;
      }

      const cleaned = sanitizeSuggestionList(
        body && body.suggestions,
        DEFAULT_SUGGESTION_CONFIG.expectedSuggestionCount
      );
      if (!cleaned) {
        this._stats.errors += 1;
        this._status = PROMPT_SUGGESTION_STATUS.ERROR;
        this._lastError = {
          code: 'INVALID_RESPONSE',
          message: PROMPT_SUGGESTION_MESSAGES.INVALID_RESPONSE,
        };
        this.releaseAutoPreviewHold('invalid_response');
        this._emit();
        return null;
      }

      const latencyMs = roundMs(Math.max(0, this._nowMs() - t0));
      this._suggestions = cleaned;
      this._lastLatencyMs = latencyMs;
      this._lastBackend = body && typeof body.backend === 'string' ? body.backend : null;
      this._lastLanguage = body && typeof body.language === 'string' ? body.language : payload.detected_language;
      this._lastError = null;
      this._status = PROMPT_SUGGESTION_STATUS.READY;
      this._stats.responsesApplied += 1;
      this._emit();
      return cleaned.slice();
    } catch (err) {
      this._clearTimeout(timeoutId);
      if (this._inFlightAbort === abortController) {
        this._inFlightAbort = null;
        this._inFlightRequestId = null;
      }

      if (timedOut) {
        this._stats.timeouts += 1;
        if (!this._isSnapshotFresh(snapshot, conn.connectionEpoch)) {
          this._stats.discardedStale += 1;
          return null;
        }
        this._status = PROMPT_SUGGESTION_STATUS.ERROR;
        this._lastError = {
          code: 'REQUEST_TIMEOUT',
          message: PROMPT_SUGGESTION_MESSAGES.TIMEOUT,
        };
        this.releaseAutoPreviewHold('request_timeout');
        this._emit();
        return null;
      }

      // Aborted intentionally because of a newer request, composition, or context switch.
      if (err && err.name === 'AbortError' && !this._isSnapshotFresh(snapshot, conn.connectionEpoch)) {
        this._stats.discardedStale += 1;
        return null;
      }

      if (!this._isSnapshotFresh(snapshot, conn.connectionEpoch)) {
        this._stats.discardedStale += 1;
        return null;
      }

      this._stats.errors += 1;
      this._status = PROMPT_SUGGESTION_STATUS.ERROR;
      this._lastError = {
        code: 'NETWORK_ERROR',
        message: PROMPT_SUGGESTION_MESSAGES.REQUEST_FAILED,
      };
      this.releaseAutoPreviewHold('request_error');
      this._emit();
      return null;
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._clearDebounceTimer();
    this._clearHoldIdleTimer();
    this._abortInFlight();
    if (this._holdActive) {
      this.releaseAutoPreviewHold('destroy');
    }
    this._destroyed = true;
    this._listeners.clear();
  }
}
