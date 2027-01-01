/**
 * Reactive Generation Settings Store for AssetInk (Issue #74).
 *
 * Manages user-adjustable generation `settings.strength` (how strongly AI reshapes/details
 * vs preserves the original drawing), strictly separate from Reference Image style `weight`.
 *
 * Guarantees:
 * - `strengthOverride === null` means Default mode (omits `settings.strength` so the server
 *   applies `modes.<mode>.defaults.strength`, while exposing the exact resolved default value
 *   and live `effective_steps = Math.floor(steps * strength)`).
 * - Automatically syncs `modes.<mode>.defaults` and `modes.<mode>.limits.strength` from
 *   `ConnectionManager.capabilities` with clean offline fallbacks.
 * - Clamps custom overrides strictly to server-supported `limits.strength` bounds per mode.
 * - Clean JSON round-trip (`toJSON` / `fromJSON`) for `.assetink.json` persistence.
 */

export const HARD_STRENGTH_MIN = 0.01;
export const HARD_STRENGTH_MAX = 1.0;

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

export class GenerationSettingsStore {
  constructor({
    connectionManager = null,
    capabilities = null,
    strengthOverride = null,
  } = {}) {
    this.strengthOverride = null;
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
    const configsChanged =
      prevHasCaps !== nextHasCaps ||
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
        strengthOverride: this.strengthOverride,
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
        strengthOverride: this.strengthOverride,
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
        strengthOverride: null,
      });
    }
    return null;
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
   * Merge resolved generation strength into an optional caller-provided `settings` object
   * without overriding an explicit caller-supplied `settings.strength`.
   * Returns `undefined` when in Default mode and no explicit settings were provided.
   */
  buildRequestSettings(mode = 'preview', explicitSettings = undefined) {
    const hasExplicit = Boolean(explicitSettings && typeof explicitSettings === 'object');
    if (hasExplicit) {
      if (explicitSettings.strength !== undefined) {
        return { ...explicitSettings };
      }
      const reqStrength = this.getRequestStrength(mode);
      if (reqStrength !== null) {
        return { ...explicitSettings, strength: reqStrength };
      }
      return { ...explicitSettings };
    }
    const reqStrength = this.getRequestStrength(mode);
    if (reqStrength !== null) {
      return { strength: reqStrength };
    }
    return undefined;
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
    return {
      generation_strength: this.strengthOverride,
    };
  }

  fromJSON(data, { silent = false } = {}) {
    if (this._destroyed) return this.strengthOverride;
    let raw = null;
    if (typeof data === 'number') {
      raw = data;
    } else if (data && typeof data === 'object') {
      if (data.generation_strength !== undefined) {
        raw = data.generation_strength;
      } else if (data.strength !== undefined) {
        raw = data.strength;
      } else if (data.strengthOverride !== undefined) {
        raw = data.strengthOverride;
      }
    }

    if (raw === null || raw === undefined) {
      return this.reset({ silent });
    }
    const num = Number(raw);
    if (!Number.isFinite(num)) {
      return this.reset({ silent });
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
        type: 'settings:restore',
        capabilitiesChanged: false,
        strengthChanged: true,
        strengthOverride: this.strengthOverride,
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
