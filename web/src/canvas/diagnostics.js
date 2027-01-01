/**
 * PointerEvent & Sidecar Diagnostics Tracker for Issue #3 and Issue #16.
 *
 * Captures live and aggregate telemetry per pointerType (pen / mouse / touch):
 * - Raw pointer event counts (pointerdown, active pointermove, pointerup, pointercancel,
 *   lostpointercapture), pan counts, ignored non-primary/secondary downs, and trailing
 *   pointerup events arriving after mid-stroke interruption.
 * - Per-stroke lifecycle counts (started, endedNormal, endedInterrupted, active, interruptReasons)
 *   plus a rolling per-stroke log for single-stroke real-device verification.
 * - Active drawing pressure (overall + positive-only range to separate true analog pen pressure
 *   from binary 0/0.5 fallback events such as Safari mouse pointerdown=0 -> move=0.5).
 * - tiltX, tiltY (min, max, current, whether they vary), maxCoalesced, DPR transitions, and
 *   stroke interruption events.
 */

function createRangeStat() {
  return {
    min: null,
    max: null,
    current: null,
    samples: 0,
    varies: false,
  };
}

function updateRangeStat(stat, value) {
  if (!Number.isFinite(value)) return;
  if (stat.min === null || value < stat.min) stat.min = value;
  if (stat.max === null || value > stat.max) stat.max = value;
  stat.current = value;
  stat.samples += 1;
  if (stat.min !== null && stat.max !== null && stat.max - stat.min > 1e-4) {
    stat.varies = true;
  }
}

function cloneRangeStat(stat) {
  return { ...stat };
}

function formatRange(stat, digits = 3) {
  if (!stat || stat.samples === 0 || stat.min === null || stat.max === null) {
    return '-';
  }
  return `${stat.min.toFixed(digits)}..${stat.max.toFixed(digits)} (${stat.varies ? 'varies' : 'fixed'})`;
}

function formatPressureSummary(stat) {
  if (!stat || !stat.pressure || stat.pressure.samples === 0) {
    return '-';
  }
  const raw = `${stat.pressure.min.toFixed(3)}..${stat.pressure.max.toFixed(3)}`;
  const pos = stat.positivePressure;
  if (stat.analogPressure) {
    return stat.zeroPressureSamples > 0 && pos && pos.samples > 0
      ? `${raw} (analog varies / pos:${pos.min.toFixed(3)}..${pos.max.toFixed(3)}, zeros:${stat.zeroPressureSamples})`
      : `${raw} (analog varies)`;
  }
  if (pos && pos.samples > 0 && stat.zeroPressureSamples > 0) {
    return `${raw} (positive only: ${pos.min.toFixed(3)}..${pos.max.toFixed(3)} fixed / zeros:${stat.zeroPressureSamples})`;
  }
  return `${raw} (fixed)`;
}

/**
 * Format a concise multi-line HUD card summary for a single pointerType stats entry.
 */
export function formatPointerStatSummary(s) {
  const fmtBasicRange = (r, digits) =>
    !r || r.samples === 0
      ? '-'
      : `${r.min.toFixed(digits)}..${r.max.toFixed(digits)} [${r.varies ? 'varies' : 'fixed'}]`;

  const strokes = s.strokes || {
    started: 0,
    endedNormal: 0,
    endedInterrupted: 0,
    active: 0,
    interruptReasons: {},
  };
  const reasonParts = Object.entries(strokes.interruptReasons || {}).map(
    ([reason, count]) => `${reason}:${count}`
  );
  if (s.upAfterInterruptCount > 0) {
    reasonParts.push(`postInterruptUp:${s.upAfterInterruptCount}`);
  }
  const reasonSuffix = reasonParts.length > 0 ? ` (${reasonParts.join(', ')})` : '';
  const extraCounts = [];
  if (s.panDownCount > 0 || s.panUpCount > 0) {
    extraCounts.push(`pan:${s.panDownCount}/${s.panUpCount}`);
  }
  if (s.ignoredDownCount > 0) {
    extraCounts.push(`ignoredDown:${s.ignoredDownCount}`);
  }
  const extraSuffix = extraCounts.length > 0 ? `  [${extraCounts.join(' ')}]` : '';

  return [
    `type: ${s.pointerType}  (down:${s.downCount} move:${s.moveCount} up:${s.upCount} cancel:${s.cancelCount} lostCap:${s.lostCaptureCount})${extraSuffix}`,
    `strokes: started:${strokes.started} normal:${strokes.endedNormal} interrupted:${strokes.endedInterrupted}${strokes.active > 0 ? ` active:${strokes.active}` : ''}${reasonSuffix}`,
    `pressure: ${formatPressureSummary(s)}`,
    `tiltX: ${fmtBasicRange(s.tiltX, 1)}  tiltY: ${fmtBasicRange(s.tiltY, 1)}  coalescedMax: ${s.maxCoalesced}`,
  ].join('\n');
}

export function detectBrowserSummary(nav = typeof navigator !== 'undefined' ? navigator : null) {
  if (!nav) {
    return {
      browserName: 'Unknown',
      userAgent: '',
      platform: '',
      maxTouchPoints: 0,
    };
  }
  const ua = String(nav.userAgent || '');
  let browserName = 'Other';
  if (/Edg\//.test(ua)) {
    browserName = 'Edge';
  } else if (/Chrome\//.test(ua) && !/Chromium\//.test(ua)) {
    browserName = 'Chrome';
  } else if (/Safari\//.test(ua) && !/Chrome\//.test(ua)) {
    browserName = 'Safari';
  } else if (/Firefox\//.test(ua)) {
    browserName = 'Firefox';
  }
  return {
    browserName,
    userAgent: ua,
    platform: String(nav.platform || ''),
    maxTouchPoints: Number(nav.maxTouchPoints || 0),
  };
}

export class PointerDiagnosticsTracker {
  constructor({ maxRecentEvents = 40, maxRecentStrokes = 30, navigatorObj } = {}) {
    this.maxRecentEvents = Math.max(5, maxRecentEvents);
    this.maxRecentStrokes = Math.max(5, maxRecentStrokes);
    this.browserInfo = detectBrowserSummary(navigatorObj);
    this._listeners = new Set();
    this.reset();
  }

  reset() {
    this.pointerStats = {};
    this.dprHistory = [];
    this.interruptions = [];
    this.recentEvents = [];
    this.recentStrokes = [];
    this.ignoredDowns = [];
    this.lastEvent = null;
    this._activeStrokesById = new Map();
    this._moveSampleCounter = 0;
    this._emit();
  }

  _ensureTypeStats(pointerType) {
    const key = pointerType || 'unknown';
    if (!this.pointerStats[key]) {
      this.pointerStats[key] = {
        pointerType: key,
        downCount: 0,
        moveCount: 0,
        upCount: 0,
        cancelCount: 0,
        lostCaptureCount: 0,
        panDownCount: 0,
        panUpCount: 0,
        ignoredDownCount: 0,
        upAfterInterruptCount: 0,
        maxCoalesced: 1,
        pressure: createRangeStat(),
        positivePressure: createRangeStat(),
        zeroPressureSamples: 0,
        analogPressure: false,
        tiltX: createRangeStat(),
        tiltY: createRangeStat(),
        strokes: {
          started: 0,
          endedNormal: 0,
          endedInterrupted: 0,
          active: 0,
          interruptReasons: {},
        },
      };
    }
    return this.pointerStats[key];
  }

  recordStrokeStart({ strokeId, pointerId, pointerType, tool = 'brush' }) {
    const key = String(pointerType || 'unknown');
    const stats = this._ensureTypeStats(key);
    stats.strokes.started += 1;
    stats.strokes.active += 1;

    const record = {
      strokeId,
      pointerId: Number.isFinite(pointerId) ? pointerId : -1,
      pointerType: key,
      tool,
      startedAt: new Date().toISOString(),
      endedAt: null,
      endReason: null,
      interrupted: false,
      pointCount: 0,
      moveEvents: 0,
      maxCoalesced: 1,
      pressure: createRangeStat(),
      positivePressure: createRangeStat(),
      zeroPressureSamples: 0,
      analogPressure: false,
      trailingPointerUp: false,
    };
    if (strokeId !== null && strokeId !== undefined) {
      this._activeStrokesById.set(strokeId, record);
    }
    this._emit();
    return record;
  }

  recordStrokeEnd({
    strokeId,
    pointerId,
    pointerType,
    reason = 'pointerup',
    interrupted = false,
    pointCount = 0,
  }) {
    const key = String(pointerType || 'unknown');
    const stats = this._ensureTypeStats(key);
    if (stats.strokes.active > 0) {
      stats.strokes.active -= 1;
    }
    if (interrupted) {
      stats.strokes.endedInterrupted += 1;
      stats.strokes.interruptReasons[reason] = (stats.strokes.interruptReasons[reason] || 0) + 1;
    } else {
      stats.strokes.endedNormal += 1;
    }

    const activeRec =
      strokeId !== null && strokeId !== undefined ? this._activeStrokesById.get(strokeId) : null;
    if (strokeId !== null && strokeId !== undefined) {
      this._activeStrokesById.delete(strokeId);
    }

    const finished = activeRec || {
      strokeId: strokeId ?? null,
      pointerId: Number.isFinite(pointerId) ? pointerId : -1,
      pointerType: key,
      tool: 'brush',
      startedAt: new Date().toISOString(),
      moveEvents: 0,
      maxCoalesced: 1,
      pressure: createRangeStat(),
      positivePressure: createRangeStat(),
      zeroPressureSamples: 0,
      trailingPointerUp: false,
    };

    finished.endedAt = new Date().toISOString();
    finished.endReason = reason;
    finished.interrupted = Boolean(interrupted);
    finished.pointCount = Number.isFinite(pointCount) ? pointCount : 0;
    finished.analogPressure = Boolean(finished.positivePressure.varies);

    this.recentStrokes.push(finished);
    if (this.recentStrokes.length > this.maxRecentStrokes) {
      this.recentStrokes.shift();
    }
    this._emit();
    return finished;
  }

  recordIgnoredPointerDown(pointerEvent, canvasPos = null, reason = 'ignored') {
    const pointerType = String(pointerEvent?.pointerType || 'unknown');
    const stats = this._ensureTypeStats(pointerType);
    stats.ignoredDownCount += 1;

    const entry = {
      timestamp: new Date().toISOString(),
      pointerType,
      pointerId: Number.isFinite(pointerEvent?.pointerId) ? pointerEvent.pointerId : -1,
      isPrimary: Boolean(pointerEvent?.isPrimary),
      button: Number.isFinite(pointerEvent?.button) ? pointerEvent.button : -1,
      buttons: Number.isFinite(pointerEvent?.buttons) ? pointerEvent.buttons : 0,
      reason,
      canvasX: canvasPos ? canvasPos.x : null,
      canvasY: canvasPos ? canvasPos.y : null,
    };
    this.ignoredDowns.push(entry);
    if (this.ignoredDowns.length > 20) {
      this.ignoredDowns.shift();
    }
    this._emit();
    return entry;
  }

  recordPointerEvent(eventType, pointerEvent, canvasPos = null, options = {}) {
    const pointerType = String(pointerEvent?.pointerType || 'unknown');
    const pressure = Number.isFinite(pointerEvent?.pressure) ? pointerEvent.pressure : 0;
    const tiltX = Number.isFinite(pointerEvent?.tiltX) ? pointerEvent.tiltX : 0;
    const tiltY = Number.isFinite(pointerEvent?.tiltY) ? pointerEvent.tiltY : 0;
    const twist = Number.isFinite(pointerEvent?.twist) ? pointerEvent.twist : 0;
    const coalescedCount = Math.max(1, Number(options.coalescedCount) || 1);
    const isDrawing = Boolean(options.isDrawing);
    const role = options.role || (isDrawing ? 'stroke' : 'other');
    const strokeId = options.strokeId ?? null;
    const afterInterruption = options.afterInterruption || null;

    const isPassiveHover = eventType === 'pointermove' && !isDrawing;
    if (!isPassiveHover) {
      const stats = this._ensureTypeStats(pointerType);
      if (eventType === 'pointerdown') {
        stats.downCount += 1;
        if (role === 'pan') stats.panDownCount += 1;
      } else if (eventType === 'pointermove') {
        stats.moveCount += 1;
      } else if (eventType === 'pointerup') {
        stats.upCount += 1;
        if (role === 'pan') stats.panUpCount += 1;
        if (afterInterruption) {
          stats.upAfterInterruptCount += 1;
          if (strokeId !== null) {
            for (let i = this.recentStrokes.length - 1; i >= 0; i -= 1) {
              if (this.recentStrokes[i].strokeId === strokeId) {
                this.recentStrokes[i].trailingPointerUp = true;
                break;
              }
            }
          }
        }
      } else if (eventType === 'pointercancel') {
        stats.cancelCount += 1;
      } else if (eventType === 'lostpointercapture') {
        stats.lostCaptureCount += 1;
      }

      if (coalescedCount > stats.maxCoalesced) {
        stats.maxCoalesced = coalescedCount;
      }

      // Record pressure/tilt stats ONLY during active drawing contact (drawing pointerdown
      // or drawing pointermove). Excludes pan gestures and W3C pointerup (pressure=0) so
      // non-drawing events never pollute pressure min..max or falsely set varies=true.
      const isActiveDrawingContact =
        (eventType === 'pointermove' && isDrawing) ||
        (eventType === 'pointerdown' &&
          (isDrawing || (options.isDrawing === undefined && role !== 'pan')));
      if (isActiveDrawingContact) {
        const samples =
          Array.isArray(options.coalescedSamples) && options.coalescedSamples.length > 0
            ? options.coalescedSamples
            : [pointerEvent];
        const activeStrokeRec =
          strokeId !== null ? this._activeStrokesById.get(strokeId) || null : null;
        if (activeStrokeRec && eventType === 'pointermove') {
          activeStrokeRec.moveEvents += 1;
          if (coalescedCount > activeStrokeRec.maxCoalesced) {
            activeStrokeRec.maxCoalesced = coalescedCount;
          }
        }
        for (const s of samples) {
          const p = Number.isFinite(s?.pressure) ? s.pressure : pressure;
          const tx = Number.isFinite(s?.tiltX) ? s.tiltX : tiltX;
          const ty = Number.isFinite(s?.tiltY) ? s.tiltY : tiltY;

          updateRangeStat(stats.pressure, p);
          if (p > 0) {
            updateRangeStat(stats.positivePressure, p);
            if (stats.positivePressure.varies) {
              stats.analogPressure = true;
            }
          } else {
            stats.zeroPressureSamples += 1;
          }
          updateRangeStat(stats.tiltX, tx);
          updateRangeStat(stats.tiltY, ty);

          if (activeStrokeRec) {
            updateRangeStat(activeStrokeRec.pressure, p);
            if (p > 0) {
              updateRangeStat(activeStrokeRec.positivePressure, p);
            } else {
              activeStrokeRec.zeroPressureSamples += 1;
            }
          }
        }
      }
    }

    const record = {
      timestamp: new Date().toISOString(),
      eventType,
      pointerType,
      pointerId: Number.isFinite(pointerEvent?.pointerId) ? pointerEvent.pointerId : -1,
      isPrimary: Boolean(pointerEvent?.isPrimary),
      buttons: Number.isFinite(pointerEvent?.buttons) ? pointerEvent.buttons : 0,
      pressure,
      tiltX,
      tiltY,
      twist,
      coalescedCount,
      clientX: Number.isFinite(pointerEvent?.clientX) ? pointerEvent.clientX : 0,
      clientY: Number.isFinite(pointerEvent?.clientY) ? pointerEvent.clientY : 0,
      canvasX: canvasPos ? canvasPos.x : null,
      canvasY: canvasPos ? canvasPos.y : null,
      isDrawing,
      role,
      strokeId,
      afterInterruption,
    };

    this.lastEvent = record;

    // Log all non-move events plus every 8th active move to keep recent log readable.
    const shouldPushLog =
      eventType !== 'pointermove' || (isDrawing && this._moveSampleCounter++ % 8 === 0);
    if (shouldPushLog) {
      this._pushRecent(record);
    }
    this._emit();
    return record;
  }

  recordDprChange(dpr, viewportWidth, viewportHeight, reason = 'observe') {
    const safeDpr = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    const prev = this.dprHistory.length > 0 ? this.dprHistory[this.dprHistory.length - 1] : null;
    if (
      prev &&
      Math.abs(prev.dpr - safeDpr) < 1e-4 &&
      prev.viewportWidth === Math.round(viewportWidth) &&
      prev.viewportHeight === Math.round(viewportHeight)
    ) {
      return null;
    }
    const entry = {
      timestamp: new Date().toISOString(),
      dpr: safeDpr,
      viewportWidth: Math.round(viewportWidth),
      viewportHeight: Math.round(viewportHeight),
      reason,
    };
    this.dprHistory.push(entry);
    if (this.dprHistory.length > 20) {
      this.dprHistory.shift();
    }
    this._emit();
    return entry;
  }

  recordInterruption(reason, details = {}) {
    const entry = {
      timestamp: new Date().toISOString(),
      eventType: `interrupt:${reason}`,
      reason,
      ...details,
    };
    this.interruptions.push(entry);
    if (this.interruptions.length > 20) {
      this.interruptions.shift();
    }
    this._pushRecent(entry);
    this._emit();
    return entry;
  }

  _pushRecent(entry) {
    this.recentEvents.push(entry);
    if (this.recentEvents.length > this.maxRecentEvents) {
      this.recentEvents.shift();
    }
  }

  getSnapshot() {
    const statsCopy = {};
    const strokeSummary = {
      started: 0,
      endedNormal: 0,
      endedInterrupted: 0,
      active: 0,
      interruptReasons: {},
    };

    for (const [key, val] of Object.entries(this.pointerStats)) {
      const reasonsCopy = { ...val.strokes.interruptReasons };
      strokeSummary.started += val.strokes.started;
      strokeSummary.endedNormal += val.strokes.endedNormal;
      strokeSummary.endedInterrupted += val.strokes.endedInterrupted;
      strokeSummary.active += val.strokes.active;
      for (const [reason, count] of Object.entries(reasonsCopy)) {
        strokeSummary.interruptReasons[reason] =
          (strokeSummary.interruptReasons[reason] || 0) + count;
      }

      statsCopy[key] = {
        ...val,
        pressure: cloneRangeStat(val.pressure),
        positivePressure: cloneRangeStat(val.positivePressure),
        tiltX: cloneRangeStat(val.tiltX),
        tiltY: cloneRangeStat(val.tiltY),
        strokes: {
          ...val.strokes,
          interruptReasons: reasonsCopy,
        },
      };
    }

    return {
      browserInfo: { ...this.browserInfo },
      lastEvent: this.lastEvent ? { ...this.lastEvent } : null,
      pointerStats: statsCopy,
      strokeSummary,
      recentStrokes: this.recentStrokes.map((s) => ({
        ...s,
        pressure: cloneRangeStat(s.pressure),
        positivePressure: cloneRangeStat(s.positivePressure),
      })),
      ignoredDowns: this.ignoredDowns.map((d) => ({ ...d })),
      dprHistory: this.dprHistory.map((d) => ({ ...d })),
      interruptions: this.interruptions.map((i) => ({ ...i })),
      recentEvents: this.recentEvents.map((e) => ({ ...e })),
    };
  }

  formatPointerStatSummary(pointerTypeOrStat) {
    const stat =
      typeof pointerTypeOrStat === 'string'
        ? this.getSnapshot().pointerStats[pointerTypeOrStat]
        : pointerTypeOrStat;
    if (!stat) return '';
    return formatPointerStatSummary(stat);
  }

  /**
   * Format a clean Markdown summary for Issue #3 / #16 real-device verification logs.
   */
  formatMarkdownReport(viewport = null) {
    const snap = this.getSnapshot();
    const lines = [];
    lines.push(`### Pointer / Sidecar Log (${snap.browserInfo.browserName})`);
    lines.push(`- UA: \`${snap.browserInfo.userAgent || 'N/A'}\``);
    if (viewport) {
      lines.push(
        `- Canvas: ${viewport.canvasWidth}x${viewport.canvasHeight}px / Viewport: ${Math.round(viewport.viewportWidth)}x${Math.round(viewport.viewportHeight)} CSS px / DPR: ${viewport.dpr} / Zoom: ${Math.round(viewport.zoom * 100)}%`
      );
    }
    lines.push('');
    lines.push(
      '| pointerType | down / move / up / cancel / lostCapture | strokes (started / normal / interrupted) | pressure (all / positive) | tiltX (min..max / varies) | tiltY (min..max / varies) | maxCoalesced |'
    );
    lines.push('| --- | --- | --- | --- | --- | --- | --- |');

    const entries = Object.values(snap.pointerStats);
    if (entries.length === 0) {
      lines.push('| (unmeasured) | - | - | - | - | - | - |');
    } else {
      for (const s of entries) {
        const st = s.strokes;
        const reasonList = Object.entries(st.interruptReasons)
          .map(([r, c]) => `${r}:${c}`)
          .join(', ');
        const strokeCell = `${st.started}/${st.endedNormal}/${st.endedInterrupted}${reasonList ? ` (${reasonList})` : ''}`;
        lines.push(
          `| \`${s.pointerType}\` | ${s.downCount}/${s.moveCount}/${s.upCount}/${s.cancelCount}/${s.lostCaptureCount} | ${strokeCell} | ${formatPressureSummary(s)} | ${formatRange(s.tiltX, 1)} | ${formatRange(s.tiltY, 1)} | ${s.maxCoalesced} |`
        );
      }
    }

    if (snap.recentStrokes.length > 0) {
      lines.push('');
      lines.push('#### Per-stroke log (last 10)');
      lines.push('| # | pointerType | pointerId | endReason | points / move | pressure (positive) | trailing pointerup |');
      lines.push('| --- | --- | --- | --- | --- | --- | --- |');
      for (const st of snap.recentStrokes.slice(-10)) {
        const posRange =
          st.positivePressure.samples > 0
            ? `${st.positivePressure.min.toFixed(3)}..${st.positivePressure.max.toFixed(3)}${st.analogPressure ? ' (varies)' : ' (fixed)'}`
            : st.pressure.samples > 0
              ? `${st.pressure.min.toFixed(3)}..${st.pressure.max.toFixed(3)} (zero only)`
              : '-';
        lines.push(
          `| ${st.strokeId ?? '-'} | \`${st.pointerType}\` | ${st.pointerId} | ${st.endReason || 'active'}${st.interrupted ? ' [interrupted]' : ''} | ${st.pointCount} / ${st.moveEvents} | ${posRange} | ${st.trailingPointerUp ? 'yes' : '-'} |`
        );
      }
    }

    if (snap.dprHistory.length > 0) {
      lines.push('');
      lines.push(
        `- DPR history: ${snap.dprHistory.map((d) => `${d.dpr} (${d.viewportWidth}x${d.viewportHeight}, ${d.reason})`).join(' -> ')}`
      );
    }
    if (snap.interruptions.length > 0) {
      lines.push(
        `- Interruption events (${snap.interruptions.length}): ${snap.interruptions.map((i) => i.reason).join(', ')}`
      );
    }
    if (snap.ignoredDowns.length > 0) {
      lines.push(
        `- Ignored pointerdown (${snap.ignoredDowns.length}): ${snap.ignoredDowns.map((d) => `${d.pointerType}:${d.reason}`).join(', ')}`
      );
    }
    return lines.join('\n');
  }

  subscribe(listener) {
    this._listeners.add(listener);
    return () => {
      this._listeners.delete(listener);
    };
  }

  _emit() {
    for (const listener of this._listeners) {
      listener(this);
    }
  }
}
