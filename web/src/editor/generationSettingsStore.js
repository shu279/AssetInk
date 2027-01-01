/**
 * Reactive Generation Settings Store for AssetInk (Issues #74 & #77).
 *
 * Manages user-adjustable generation `settings.strength` (how strongly AI reshapes/details
 * vs preserves the original drawing) and opt-in `settings.interior_alpha_mode` (interior
 * material translucency for lace openwork and tinted glass), strictly separate from
 * Reference Image style `weight`.
 *
 * Guarantees:
 * - `strengthOverride === null` means Default mode (omits `settings.strength` so the server
 *   applies `modes.<mode>.defaults.strength`, while exposing the exact resolved default value
 *   and live `effective_steps = Math.floor(steps * strength)`).
 * - `interiorAlphaMode === 'preserve'` is the default (omits `settings.interior_alpha_mode`
 *   so requests stay byte-compatible with existing tests and older servers).
 * - Automatically syncs `modes.<mode>.defaults`, `modes.<mode>.limits.strength`, and
 *   `features.interior_alpha_translucency` from `ConnectionManager.capabilities` with clean
 *   offline fallbacks.
 * - Clamps custom overrides strictly to server-supported `limits.strength` bounds per mode.
 * - Clean JSON round-trip (`toJSON` / `fromJSON`) for `.assetink.json` persistence.
 */

export const HARD_STRENGTH_MIN = 0.01;
export const HARD_STRENGTH_MAX = 1.0;

export const VALID_INTERIOR_ALPHA_MODES = Object.freeze([
  'preserve',
  'auto',
  'lace_mesh',
  'tinted_glass',
]);
export const DEFAULT_INTERIOR_ALPHA_MODE = 'preserve';

export const VALID_PREVIEW_MODES = Object.freeze([
  'poll_5s',
  'low_latency_sdxl',
  'stream_diffusion',
]);
export const DEFAULT_PREVIEW_MODE = 'poll_5s';

export const FALLBACK_MODE_CONFIG = Object.freeze({
  preview: Object.freeze({
    defaultSteps: 6,
    defaultStrength: 0.55,
    minStrength: 0.05,
    maxStrength: 1.0,
  }),
  finish: Object.freeze({
    defaultSteps: 25,
    defaultStrength: 0.55,
    minStrength: 0.05,
    maxStrength: 1.0,
  }),
});

function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function roundStrength(value) {
  return Math.round(value * 10000) / 10000;
}

function normalizeModeKey(mode) {
  return mode === 'finish' ? 'finish' : 'preview';
}

function extractModeConfig(capabilities, modeKey) {
  const fallback = FALLBACK_MODE_CONFIG[modeKey];
  const modeCap =
    capabilities &&
    capabilities.modes &&
    typeof capabilities.modes === 'object' &&
    capabilities.modes[modeKey] &&
    typeof capabilities.modes[modeKey] === 'object'
      ? capabilities.modes[modeKey]
      : null;

  const supported = modeCap ? modeCap.supported !== false : true;
  const rawDefaults = modeCap && modeCap.defaults && typeof modeCap.defaults === 'object'
    ? modeCap.defaults
    : {};
  const rawStrengthLimits =
    modeCap &&
    modeCap.limits &&
    typeof modeCap.limits === 'object' &&
    modeCap.limits.strength &&
    typeof modeCap.limits.strength === 'object'
      ? modeCap.limits.strength
      : {};

  let minStrength = isFiniteNumber(rawStrengthLimits.min)
    ? roundStrength(clamp(rawStrengthLimits.min, HARD_STRENGTH_MIN, HARD_STRENGTH_MAX))
    : fallback.minStrength;
  let maxStrength = isFiniteNumber(rawStrengthLimits.max)
    ? roundStrength(clamp(rawStrengthLimits.max, HARD_STRENGTH_MIN, HARD_STRENGTH_MAX))
    : fallback.maxStrength;

  if (minStrength > maxStrength) {
    minStrength = fallback.minStrength;
    maxStrength = fallback.maxStrength;
  }

  const defaultSteps =
    Number.isInteger(rawDefaults.steps) && rawDefaults.steps >= 1
      ? rawDefaults.steps
      : fallback.defaultSteps;

  const rawDefaultStrength = isFiniteNumber(rawDefaults.strength)
    ? rawDefaults.strength
    : fallback.defaultStrength;
  const defaultStrength = roundStrength(clamp(rawDefaultStrength, minStrength, maxStrength));

  return {
    mode: modeKey,
    supported,
    defaultSteps,
    defaultStrength,
    minStrength,
    maxStrength,
    fromCapabilities: Boolean(modeCap),
  };
}

function modeConfigEqual(a, b) {
  return (
    a.supported === b.supported &&
    a.defaultSteps === b.defaultSteps &&
    a.defaultStrength === b.defaultStrength &&
    a.minStrength === b.minStrength &&
    a.maxStrength === b.maxStrength &&
    a.fromCapabilities === b.fromCapabilities
  );
}

function extractSupportsInteriorAlpha(capabilities) {
  if (!capabilities || typeof capabilities !== 'object') {
    return false;
  }
  if (capabilities.features && typeof capabilities.features === 'object') {
    if (capabilities.features.interior_alpha_translucency === true) {
      return true;
    }
    if (capabilities.features.interior_alpha_translucency === false) {
      return false;
    }
  }
  return (
    Array.isArray(capabilities.interior_alpha_modes) &&
    capabilities.interior_alpha_modes.length > 0
  );
}

function normalizeInteriorAlphaMode(mode) {
  if (typeof mode !== 'string') return null;
  const trimmed = mode.trim();
  return VALID_INTERIOR_ALPHA_MODES.includes(trimmed) ? trimmed : null;
}

function extractSupportsStreamDiffusion(capabilities) {
  if (!capabilities || typeof capabilities !== 'object') {
    return false;
  }
  if (capabilities.features && capabilities.features.stream_diffusion === true) {
    return true;
  }
  if (capabilities.stream_preview && capabilities.stream_preview.supported === true) {
    return true;
  }
  if (capabilities.stream_diffusion && capabilities.stream_diffusion.supported === true) {
    return true;
  }
  if (
    capabilities.modes &&
    capabilities.modes.stream_preview &&
    capabilities.modes.stream_preview.supported === true
  ) {
    return true;
  }
  return false;
}

function normalizePreviewMode(mode) {
  if (typeof mode !== 'string') return null;
  const trimmed = mode.trim();
  return VALID_PREVIEW_MODES.includes(trimmed) ? trimmed : null;
}

export class GenerationSettingsStore {
  constructor({
    connectionManager = null,
    capabilities = null,
    strengthOverride = null,
    interiorAlphaMode = DEFAULT_INTERIOR_ALPHA_MODE,
    previewMode = DEFAULT_PREVIEW_MODE,
  } = {}) {
    this.strengthOverride = null;
    this.interiorAlphaMode = DEFAULT_INTERIOR_ALPHA_MODE;
    this.previewMode = DEFAULT_PREVIEW_MODE;
    this.version = 0;
    this._capabilities = null;
    this._modeConfigs = {
      preview: extractModeConfig(null, 'preview'),
      finish: extractModeConfig(null, 'finish'),
    };
    this._listeners = new Set();
    this._unsubConn = null;
    this._destroyed = false;

    if (capabilities) {
      this.syncCapabilities(capabilities, { silent: true });
    }
    if (connectionManager) {
      this.attachConnectionManager(connectionManager, { silent: true });
    }
    if (strengthOverride !== null && strengthOverride !== undefined) {
      this.setStrength(strengthOverride, { silent: true });
    }
    if (interiorAlphaMode !== null && interiorAlphaMode !== undefined) {
      this.setInteriorAlphaMode(interiorAlphaMode, { silent: true });
    }
    if (previewMode !== null && previewMode !== undefined) {
      this.setPreviewMode(previewMode, { silent: true });
    }
  }

  /**
   * Bind this store to a ConnectionManager so server limits/defaults stay synced
   * across connect, disconnect, reconnect, and server switches.
   */
  attachConnectionManager(connectionManager, { silent = false } = {}) {
    if (this._unsubConn) {
      this._unsubConn();
      this._unsubConn = null;
    }
    if (!connectionManager) return;

    this.syncCapabilities(connectionManager.capabilities || null, { silent });
    if (typeof connectionManager.subscribe === 'function') {
      this._unsubConn = connectionManager.subscribe((state) => {
        if (this._destroyed) return;
        this.syncCapabilities(state ? state.capabilities || null : null);
      });
    }
  }

  /**
   * Sync mode defaults and strength limits from a GET /capabilities document (or null when offline).
   * Clamps any active custom strength override to the newly reported slider limits.
   */
  syncCapabilities(capabilities, { silent = false } = {}) {
    if (this._destroyed) return false;
    const nextCaps = capabilities && typeof capabilities === 'object' ? capabilities : null;
    const nextPreview = extractModeConfig(nextCaps, 'preview');
    const nextFinish = extractModeConfig(nextCaps, 'finish');

    const prevHasCaps = Boolean(this._capabilities);
    const nextHasCaps = Boolean(nextCaps);
    const prevSupportsInteriorAlpha = extractSupportsInteriorAlpha(this._capabilities);
    const nextSupportsInteriorAlpha = extractSupportsInteriorAlpha(nextCaps);
    const prevSupportsStreamDiffusion = extractSupportsStreamDiffusion(this._capabilities);
    const nextSupportsStreamDiffusion = extractSupportsStreamDiffusion(nextCaps);
    const configsChanged =
      prevHasCaps !== nextHasCaps ||
      prevSupportsInteriorAlpha !== nextSupportsInteriorAlpha ||
      prevSupportsStreamDiffusion !== nextSupportsStreamDiffusion ||
      !modeConfigEqual(this._modeConfigs.preview, nextPreview) ||
      !modeConfigEqual(this._modeConfigs.finish, nextFinish);

    this._capabilities = nextCaps;
    this._modeConfigs = {
      preview: nextPreview,
      finish: nextFinish,
    };

    let strengthChanged = false;
    if (this.strengthOverride !== null) {
      const limits = this.getSliderLimits();
      const clamped = roundStrength(clamp(this.strengthOverride, limits.min, limits.max));
      if (clamped !== this.strengthOverride) {
        this.strengthOverride = clamped;
        this.version += 1;
        strengthChanged = true;
      }
    }

    if (!configsChanged && !strengthChanged) {
      return false;
    }

    if (!silent) {
      this._emit({
        type: strengthChanged ? 'strength:change' : 'capabilities:sync',
        capabilitiesChanged: configsChanged,
        strengthChanged,
        interiorAlphaChanged: false,
        previewModeChanged: false,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return true;
  }

  getModeConfig(mode = 'preview') {
    const key = normalizeModeKey(mode);
    return { ...this._modeConfigs[key] };
  }

  getSliderLimits() {
    const prev = this._modeConfigs.preview;
    const fin = this._modeConfigs.finish;
    if (prev.supported && !fin.supported) {
      return { min: prev.minStrength, max: prev.maxStrength };
    }
    if (!prev.supported && fin.supported) {
      return { min: fin.minStrength, max: fin.maxStrength };
    }
    return {
      min: roundStrength(Math.min(prev.minStrength, fin.minStrength)),
      max: roundStrength(Math.max(prev.maxStrength, fin.maxStrength)),
    };
  }

  isDefault() {
    return this.strengthOverride === null;
  }

  getStrengthOverride() {
    return this.strengthOverride;
  }

  /**
   * Set a custom generation strength override (clamped to current slider limits),
   * or pass null/undefined/'' to reset back to server default mode.
   */
  setStrength(value, { silent = false } = {}) {
    if (this._destroyed) return this.strengthOverride;
    if (value === null || value === undefined || value === '') {
      return this.reset({ silent });
    }
    const num = Number(value);
    if (!Number.isFinite(num)) {
      return this.strengthOverride;
    }
    const limits = this.getSliderLimits();
    const next = roundStrength(clamp(num, limits.min, limits.max));
    if (this.strengthOverride === next) {
      return this.strengthOverride;
    }
    this.strengthOverride = next;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'strength:change',
        capabilitiesChanged: false,
        strengthChanged: true,
        interiorAlphaChanged: false,
        previewModeChanged: false,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.strengthOverride;
  }

  /**
   * Reset generation strength back to Default mode (server mode defaults).
   */
  reset({ silent = false } = {}) {
    if (this._destroyed) return null;
    if (this.strengthOverride === null) {
      return null;
    }
    this.strengthOverride = null;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'strength:reset',
        capabilitiesChanged: false,
        strengthChanged: true,
        interiorAlphaChanged: false,
        previewModeChanged: false,
        strengthOverride: null,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return null;
  }

  getInteriorAlphaMode() {
    return this.interiorAlphaMode;
  }

  supportsInteriorAlpha() {
    return extractSupportsInteriorAlpha(this._capabilities);
  }

  /**
   * Set the opt-in Interior Material Translucency mode (`preserve` | `auto` | `lace_mesh` | `tinted_glass`).
   * Passing null/undefined/'' resets back to `'preserve'`. Invalid strings are ignored.
   */
  setInteriorAlphaMode(mode, { silent = false } = {}) {
    if (this._destroyed) return this.interiorAlphaMode;
    if (mode === null || mode === undefined || mode === '') {
      return this.resetInteriorAlphaMode({ silent });
    }
    const normalized = normalizeInteriorAlphaMode(mode);
    if (!normalized) {
      return this.interiorAlphaMode;
    }
    if (this.interiorAlphaMode === normalized) {
      return this.interiorAlphaMode;
    }
    this.interiorAlphaMode = normalized;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'interior_alpha:change',
        capabilitiesChanged: false,
        strengthChanged: false,
        interiorAlphaChanged: true,
        previewModeChanged: false,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.interiorAlphaMode;
  }

  /**
   * Reset Interior Material Translucency back to `'preserve'` (default opaque / input alpha).
   */
  resetInteriorAlphaMode({ silent = false } = {}) {
    if (this._destroyed) return this.interiorAlphaMode;
    if (this.interiorAlphaMode === DEFAULT_INTERIOR_ALPHA_MODE) {
      return this.interiorAlphaMode;
    }
    this.interiorAlphaMode = DEFAULT_INTERIOR_ALPHA_MODE;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'interior_alpha:reset',
        capabilitiesChanged: false,
        strengthChanged: false,
        interiorAlphaChanged: true,
        previewModeChanged: false,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.interiorAlphaMode;
  }

  getPreviewMode() {
    return this.previewMode;
  }

  supportsStreamDiffusion() {
    return extractSupportsStreamDiffusion(this._capabilities);
  }

  /**
   * Set the preview pipeline mode (`poll_5s` | `low_latency_sdxl` | `stream_diffusion`).
   * Passing null/undefined/'' resets back to `'poll_5s'`. Invalid values are ignored.
   */
  setPreviewMode(mode, { silent = false } = {}) {
    if (this._destroyed) return this.previewMode;
    if (mode === null || mode === undefined || mode === '') {
      return this.resetPreviewMode({ silent });
    }
    const normalized = normalizePreviewMode(mode);
    if (!normalized) {
      return this.previewMode;
    }
    if (this.previewMode === normalized) {
      return this.previewMode;
    }
    this.previewMode = normalized;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'preview_mode:change',
        capabilitiesChanged: false,
        strengthChanged: false,
        interiorAlphaChanged: false,
        previewModeChanged: true,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.previewMode;
  }

  /**
   * Reset preview pipeline mode back to `'poll_5s'` (Condition A 5-second baseline).
   */
  resetPreviewMode({ silent = false } = {}) {
    if (this._destroyed) return this.previewMode;
    if (this.previewMode === DEFAULT_PREVIEW_MODE) {
      return this.previewMode;
    }
    this.previewMode = DEFAULT_PREVIEW_MODE;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'preview_mode:reset',
        capabilitiesChanged: false,
        strengthChanged: false,
        interiorAlphaChanged: false,
        previewModeChanged: true,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.previewMode;
  }

  /**
   * Return `interior_alpha_mode` to send in `POST /generate` `settings`, or `null` when
   * in `'preserve'` default mode or connected to a server that does not advertise support.
   */
  getRequestInteriorAlphaMode() {
    if (this.interiorAlphaMode === DEFAULT_INTERIOR_ALPHA_MODE) {
      return null;
    }
    if (this._capabilities && !this.supportsInteriorAlpha()) {
      return null;
    }
    return this.interiorAlphaMode;
  }

  /**
   * Return the effective strength that will be applied for `mode` (`preview` or `finish`),
   * honoring `/capabilities` `modes.<mode>.defaults.strength` and `limits.strength`.
   */
  resolveStrength(mode = 'preview') {
    const cfg = this._modeConfigs[normalizeModeKey(mode)];
    if (this.strengthOverride === null) {
      return cfg.defaultStrength;
    }
    return roundStrength(clamp(this.strengthOverride, cfg.minStrength, cfg.maxStrength));
  }

  /**
   * Return the strength value to send in `POST /generate` `settings.strength`,
   * or `null` when in Default mode so the server applies its mode default.
   */
  getRequestStrength(mode = 'preview') {
    if (this.strengthOverride === null) {
      return null;
    }
    return this.resolveStrength(mode);
  }

  /**
   * Merge resolved generation strength and opt-in interior translucency mode into an optional
   * caller-provided `settings` object without overriding explicit caller-supplied keys.
   * Returns `undefined` when all settings are in default/omitted state and no explicit settings
   * were provided, preserving 100% byte-compatibility with existing requests and older servers.
   */
  buildRequestSettings(mode = 'preview', explicitSettings = undefined) {
    const hasExplicit = Boolean(explicitSettings && typeof explicitSettings === 'object');
    const reqStrength = this.getRequestStrength(mode);
    const reqInteriorAlpha = this.getRequestInteriorAlphaMode();

    if (hasExplicit) {
      const out = { ...explicitSettings };
      if (out.strength === undefined && reqStrength !== null) {
        out.strength = reqStrength;
      }
      if (out.interior_alpha_mode === undefined && reqInteriorAlpha !== null) {
        out.interior_alpha_mode = reqInteriorAlpha;
      }
      return out;
    }

    if (reqStrength === null && reqInteriorAlpha === null) {
      return undefined;
    }
    const out = {};
    if (reqStrength !== null) {
      out.strength = reqStrength;
    }
    if (reqInteriorAlpha !== null) {
      out.interior_alpha_mode = reqInteriorAlpha;
    }
    return out;
  }

  /**
   * Compute live `effective_steps = floor(steps * strength)` matching server img2img scheduling.
   */
  computeEffectiveSteps(mode = 'preview', { steps = null, strength = null } = {}) {
    const cfg = this._modeConfigs[normalizeModeKey(mode)];
    const resolvedSteps =
      Number.isInteger(steps) && steps >= 1 ? steps : cfg.defaultSteps;
    const resolvedStrength = isFiniteNumber(strength)
      ? roundStrength(clamp(strength, cfg.minStrength, cfg.maxStrength))
      : this.resolveStrength(mode);
    return Math.floor(resolvedSteps * resolvedStrength);
  }

  toJSON() {
    const out = {
      generation_strength: this.strengthOverride,
    };
    if (this.interiorAlphaMode !== DEFAULT_INTERIOR_ALPHA_MODE) {
      out.interior_alpha_mode = this.interiorAlphaMode;
    }
    return out;
  }

  fromJSON(data, { silent = false } = {}) {
    if (this._destroyed) return this.strengthOverride;
    let rawStrength = null;
    let nextInteriorAlpha = DEFAULT_INTERIOR_ALPHA_MODE;

    if (typeof data === 'number') {
      rawStrength = data;
    } else if (data && typeof data === 'object') {
      if (data.generation_strength !== undefined) {
        rawStrength = data.generation_strength;
      } else if (data.strength !== undefined) {
        rawStrength = data.strength;
      } else if (data.strengthOverride !== undefined) {
        rawStrength = data.strengthOverride;
      }

      const rawMode =
        data.interior_alpha_mode !== undefined
          ? data.interior_alpha_mode
          : data.interiorAlphaMode;
      const normalizedMode = normalizeInteriorAlphaMode(rawMode);
      if (normalizedMode) {
        nextInteriorAlpha = normalizedMode;
      }
    }

    let nextStrength = null;
    if (rawStrength !== null && rawStrength !== undefined) {
      const num = Number(rawStrength);
      if (Number.isFinite(num)) {
        const limits = this.getSliderLimits();
        nextStrength = roundStrength(clamp(num, limits.min, limits.max));
      }
    }

    const strengthChanged = this.strengthOverride !== nextStrength;
    const interiorAlphaChanged = this.interiorAlphaMode !== nextInteriorAlpha;

    if (!strengthChanged && !interiorAlphaChanged) {
      return this.strengthOverride;
    }

    this.strengthOverride = nextStrength;
    this.interiorAlphaMode = nextInteriorAlpha;
    this.version += 1;
    if (!silent) {
      this._emit({
        type: 'settings:restore',
        capabilitiesChanged: false,
        strengthChanged,
        interiorAlphaChanged,
        previewModeChanged: false,
        strengthOverride: this.strengthOverride,
        interiorAlphaMode: this.interiorAlphaMode,
        previewMode: this.previewMode,
      });
    }
    return this.strengthOverride;
  }

  getState() {
    const prev = this._modeConfigs.preview;
    const fin = this._modeConfigs.finish;
    const prevResolved = this.resolveStrength('preview');
    const finResolved = this.resolveStrength('finish');
    return {
      version: this.version,
      strengthOverride: this.strengthOverride,
      isDefault: this.strengthOverride === null,
      interiorAlphaMode: this.interiorAlphaMode,
      supportsInteriorAlpha: this.supportsInteriorAlpha(),
      previewMode: this.previewMode,
      supportsStreamDiffusion: this.supportsStreamDiffusion(),
      hasCapabilities: Boolean(this._capabilities),
      sliderLimits: this.getSliderLimits(),
      preview: {
        ...prev,
        resolvedStrength: prevResolved,
        effectiveSteps: this.computeEffectiveSteps('preview', { strength: prevResolved }),
      },
      finish: {
        ...fin,
        resolvedStrength: finResolved,
        effectiveSteps: this.computeEffectiveSteps('finish', { strength: finResolved }),
      },
    };
  }

  subscribe(listener) {
    if (typeof listener !== 'function') {
      return () => {};
    }
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit(event) {
    if (this._listeners.size === 0) return;
    const state = this.getState();
    for (const listener of this._listeners) {
      listener(state, event);
    }
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    if (this._unsubConn) {
      this._unsubConn();
      this._unsubConn = null;
    }
    this._listeners.clear();
  }
}
