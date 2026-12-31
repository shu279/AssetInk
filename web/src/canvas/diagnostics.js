/**
 * PointerEvent & Sidecar Diagnostics Tracker for Issue #3 and Issue #16.
 *
 * Captures live and aggregate telemetry per pointerType (pen / mouse / touch):
 * - pressure (min, max, current, whether it varies)
 * - tiltX, tiltY (min, max, current, whether they vary)
 * - coalesced event counts
 * - devicePixelRatio transitions (e.g. moving window between Mac Retina and iPad Sidecar)
 * - stroke interruptions (pointercancel, lostpointercapture, blur, visibilitychange)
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
  constructor({ maxRecentEvents = 40, navigatorObj } = {}) {
    this.maxRecentEvents = Math.max(5, maxRecentEvents);
    this.browserInfo = detectBrowserSummary(navigatorObj);
    this._listeners = new Set();
    this.reset();
  }

  reset() {
    this.pointerStats = {};
    this.dprHistory = [];
    this.interruptions = [];
    this.recentEvents = [];
    this.lastEvent = null;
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
        maxCoalesced: 1,
        pressure: createRangeStat(),
        tiltX: createRangeStat(),
        tiltY: createRangeStat(),
      };
    }
    return this.pointerStats[key];
  }

  recordPointerEvent(eventType, pointerEvent, canvasPos = null, options = {}) {
    const pointerType = String(pointerEvent?.pointerType || 'unknown');
    const pressure = Number.isFinite(pointerEvent?.pressure) ? pointerEvent.pressure : 0;
    const tiltX = Number.isFinite(pointerEvent?.tiltX) ? pointerEvent.tiltX : 0;
    const tiltY = Number.isFinite(pointerEvent?.tiltY) ? pointerEvent.tiltY : 0;
    const twist = Number.isFinite(pointerEvent?.twist) ? pointerEvent.twist : 0;
    const coalescedCount = Math.max(1, Number(options.coalescedCount) || 1);
    const isDrawing = Boolean(options.isDrawing);

    const isPassiveHover = eventType === 'pointermove' && !isDrawing;
    if (!isPassiveHover) {
      const stats = this._ensureTypeStats(pointerType);
      if (eventType === 'pointerdown') stats.downCount += 1;
      else if (eventType === 'pointermove') stats.moveCount += 1;
      else if (eventType === 'pointerup') stats.upCount += 1;
      else if (eventType === 'pointercancel') stats.cancelCount += 1;
      else if (eventType === 'lostpointercapture') stats.lostCaptureCount += 1;

      if (coalescedCount > stats.maxCoalesced) {
        stats.maxCoalesced = coalescedCount;
      }

      // Record pressure/tilt stats ONLY during active contact (pointerdown or drawing
      // pointermove). W3C Pointer Events report pressure=0 on pointerup for mouse/constant-
      // pressure pens, which must not pollute min..max or falsely set varies=true.
      const isActiveContact =
        eventType === 'pointerdown' || (eventType === 'pointermove' && isDrawing);
      if (isActiveContact) {
        const samples = Array.isArray(options.coalescedSamples) && options.coalescedSamples.length > 0
          ? options.coalescedSamples
          : [pointerEvent];
        for (const s of samples) {
          updateRangeStat(stats.pressure, Number.isFinite(s?.pressure) ? s.pressure : pressure);
          updateRangeStat(stats.tiltX, Number.isFinite(s?.tiltX) ? s.tiltX : tiltX);
          updateRangeStat(stats.tiltY, Number.isFinite(s?.tiltY) ? s.tiltY : tiltY);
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
    for (const [key, val] of Object.entries(this.pointerStats)) {
      statsCopy[key] = {
        ...val,
        pressure: cloneRangeStat(val.pressure),
        tiltX: cloneRangeStat(val.tiltX),
        tiltY: cloneRangeStat(val.tiltY),
      };
    }
    return {
      browserInfo: { ...this.browserInfo },
      lastEvent: this.lastEvent ? { ...this.lastEvent } : null,
      pointerStats: statsCopy,
      dprHistory: this.dprHistory.map((d) => ({ ...d })),
      interruptions: this.interruptions.map((i) => ({ ...i })),
      recentEvents: this.recentEvents.map((e) => ({ ...e })),
    };
  }

  /**
   * Format a clean Markdown summary for Issue #3 / #16 real-device verification logs.
   */
  formatMarkdownReport(viewport = null) {
    const snap = this.getSnapshot();
    const lines = [];
    lines.push(`### Pointer / Sidecar 実測ログ (${snap.browserInfo.browserName})`);
    lines.push(`- UA: \`${snap.browserInfo.userAgent || 'N/A'}\``);
    if (viewport) {
      lines.push(
        `- Canvas: ${viewport.canvasWidth}x${viewport.canvasHeight}px / Viewport: ${Math.round(viewport.viewportWidth)}x${Math.round(viewport.viewportHeight)} CSS px / DPR: ${viewport.dpr} / Zoom: ${Math.round(viewport.zoom * 100)}%`
      );
    }
    lines.push('');
    lines.push('| pointerType | down / move / up / cancel | pressure (min..max / varies) | tiltX (min..max / varies) | tiltY (min..max / varies) | maxCoalesced |');
    lines.push('| --- | --- | --- | --- | --- | --- |');

    const entries = Object.values(snap.pointerStats);
    if (entries.length === 0) {
      lines.push('| (未計測) | - | - | - | - | - |');
    } else {
      for (const s of entries) {
        const fmtRange = (r, digits = 3) =>
          r.samples === 0
            ? '-'
            : `${r.min.toFixed(digits)}..${r.max.toFixed(digits)} (${r.varies ? '変化あり' : '一定'})`;
        lines.push(
          `| \`${s.pointerType}\` | ${s.downCount}/${s.moveCount}/${s.upCount}/${s.cancelCount} | ${fmtRange(s.pressure, 3)} | ${fmtRange(s.tiltX, 1)} | ${fmtRange(s.tiltY, 1)} | ${s.maxCoalesced} |`
        );
      }
    }

    if (snap.dprHistory.length > 0) {
      lines.push('');
      lines.push(
        `- DPR履歴: ${snap.dprHistory.map((d) => `${d.dpr} (${d.viewportWidth}x${d.viewportHeight}, ${d.reason})`).join(' -> ')}`
      );
    }
    if (snap.interruptions.length > 0) {
      lines.push(
        `- 入力中断イベント: ${snap.interruptions.map((i) => i.reason).join(', ')}`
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
