/**
 * Blocking confirmation guard & modal dialog for unconfirmed AI results (Issue #358).
 *
 * Responsibilities:
 * - Detects actionable unconfirmed AI results on affected layers (fresh auto-preview overlays
 *   or manual finish candidates — never in-flight requests with no result yet, never stale
 *   or already-applied/discarded results, and never mid-stroke progressive streaming frames).
 * - Opens a blocking modal dialog (`role="dialog"`, `aria-modal="true"`) with exact copy
 *   `Apply the generated result to <Layer Name>?`, `Apply`, `Discard`, and Close (`×`) / Escape.
 * - Blocks all background pointer and keyboard interaction while open.
 * - Supports multi-layer affected sets by prompting per affected layer by name without
 *   bulk-discarding unrelated layers; cancelling any step leaves all layers untouched.
 * - Freezes snapshots while open and fences late-arriving responses on Apply / Discard so
 *   stale responses cannot swap what the user is reviewing, resurrect a discarded preview,
 *   or leak into the destination layer/project.
 * - Runs the requested action ONCE only after Apply or Discard succeeds; on Cancel or Apply
 *   failure, stays on the original layer/project and preserves the preview.
 * - On destructive layer deletion, Apply commits the result (1-step Undoable) and asks an
 *   explicit delete confirmation so Apply never counts as consent to delete if the user aborts.
 */

import { FINISH_SCOPES } from './manualFinishController.js';
import { cloneMaskCanvas } from './lassoTool.js';
import { STREAM_PHASES } from './streamPreviewController.js';

export const GUARD_DECISIONS = Object.freeze({
  APPLY: 'apply',
  DISCARD: 'discard',
  CANCEL: 'cancel',
});

export const GUARD_REASONS = Object.freeze({
  LAYER_SWITCH: 'layer_switch',
  PLACE_IMAGE: 'place_image',
  PROJECT_LEAVE: 'project_leave',
  PROJECT_SWITCH: 'project_switch',
  PROJECT_NEW: 'project_new',
  PROJECT_IMPORT: 'project_import',
  EXPORT_PNG: 'export_png',
  EXPORT_PROJECT: 'export_project',
  LAYER_DELETE: 'layer_delete',
  LAYER_RESET: 'layer_reset',
  DOCUMENT_RESET: 'document_reset',
});

function createEl(doc, tag, { className = '', id = '', text = '', attrs = null } = {}) {
  const el = doc.createElement(tag);
  if (className) el.className = className;
  if (id) el.id = id;
  if (text) el.textContent = text;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) {
        el.setAttribute(k, String(v));
      }
    }
  }
  return el;
}

function getSourceDims(source) {
  if (!source) return null;
  const w = Number(source.naturalWidth || source.videoWidth || source.width);
  const h = Number(source.naturalHeight || source.videoHeight || source.height);
  if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0) return null;
  return { width: w, height: h };
}

function cloneCanvasSnapshot(source, createCanvas) {
  const dims = getSourceDims(source);
  if (!dims) return null;
  const copy = createCanvas(dims.width, dims.height);
  const ctx = copy.getContext('2d', { willReadFrequently: true });
  ctx.clearRect(0, 0, dims.width, dims.height);
  ctx.drawImage(source, 0, 0, dims.width, dims.height);
  return copy;
}

function isNodeInside(node, container) {
  if (!node || !container) return false;
  if (node === container) return true;
  if (typeof container.contains === 'function') {
    try {
      return container.contains(node);
    } catch {
      // Fall through to parent walk for lightweight mock DOM nodes.
    }
  }
  let cur = node;
  while (cur) {
    if (cur === container) return true;
    cur = cur.parentNode || null;
  }
  return false;
}

export function createUnconfirmedPreviewGuard({
  app = null,
  root = typeof document !== 'undefined' ? document : null,
  engine = null,
  layerStore = null,
  manualFinish = null,
  connectionManager = null,
  autoPreview = null,
  streamPreview = null,
  projectSession = null,
  container = null,
} = {}) {
  const doc =
    (root && (root.ownerDocument || root)) ||
    (typeof document !== 'undefined' ? document : null);
  const win = typeof window !== 'undefined' ? window : null;

  const getEngine = () => engine || (app && app.engine) || null;
  const getLayerStore = () => layerStore || (app && app.layerStore) || getEngine()?.layerStore || null;
  const getManualFinish = () => manualFinish || (app && app.manualFinish) || null;
  const getConnectionManager = () => connectionManager || (app && app.connectionManager) || null;
  const getAutoPreview = () => autoPreview || (app && app.autoPreview) || null;
  const getStreamPreview = () => streamPreview || (app && app.streamPreview) || null;
  const getProjectSession = () => projectSession || (app && app.projectSession) || null;

  const makeCanvas = (w, h) => {
    const ls = getLayerStore();
    if (ls && typeof ls._createCanvas === 'function') {
      return ls._createCanvas(w, h);
    }
    const c = doc.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  };

  // --- Blocking Modal DOM ---
  let backdropEl = null;
  let dialogEl = null;
  let titleEl = null;
  let stepEl = null;
  let errorEl = null;
  let closeBtn = null;
  let discardBtn = null;
  let applyBtn = null;

  if (doc) {
    backdropEl = createEl(doc, 'div', {
      id: 'unconfirmed-preview-guard-backdrop',
      className: 'preview-guard-backdrop is-hidden',
      attrs: {
        'aria-hidden': 'true',
      },
    });

    dialogEl = createEl(doc, 'div', {
      id: 'unconfirmed-preview-guard-dialog',
      className: 'preview-guard-dialog',
      attrs: {
        role: 'dialog',
        'aria-modal': 'true',
        'aria-labelledby': 'preview-guard-title',
        tabindex: '-1',
      },
    });

    const headerEl = createEl(doc, 'div', { className: 'preview-guard-header' });
    titleEl = createEl(doc, 'h2', {
      id: 'preview-guard-title',
      className: 'preview-guard-title',
      text: 'Apply the generated result?',
    });
    closeBtn = createEl(doc, 'button', {
      id: 'btn-preview-guard-close',
      className: 'btn btn-icon btn-xs btn-subtle preview-guard-close',
      text: '×',
      attrs: {
        type: 'button',
        'aria-label': 'Cancel',
      },
    });
    headerEl.appendChild(titleEl);
    headerEl.appendChild(closeBtn);

    stepEl = createEl(doc, 'p', {
      id: 'preview-guard-step',
      className: 'preview-guard-step is-hidden',
    });

    errorEl = createEl(doc, 'p', {
      id: 'preview-guard-error',
      className: 'form-error preview-guard-error is-hidden',
      attrs: {
        role: 'alert',
      },
    });

    const actionsEl = createEl(doc, 'div', { className: 'modal-actions preview-guard-actions' });
    discardBtn = createEl(doc, 'button', {
      id: 'btn-preview-guard-discard',
      className: 'btn btn-subtle',
      text: 'Discard',
      attrs: { type: 'button' },
    });
    applyBtn = createEl(doc, 'button', {
      id: 'btn-preview-guard-apply',
      className: 'btn btn-primary',
      text: 'Apply',
      attrs: { type: 'button' },
    });
    actionsEl.appendChild(discardBtn);
    actionsEl.appendChild(applyBtn);

    dialogEl.appendChild(headerEl);
    dialogEl.appendChild(stepEl);
    dialogEl.appendChild(errorEl);
    dialogEl.appendChild(actionsEl);
    backdropEl.appendChild(dialogEl);

    const host = container || doc.body || doc.documentElement;
    if (host && typeof host.appendChild === 'function') {
      host.appendChild(backdropEl);
    }
  }

  let destroyed = false;
  let activeSession = null;
  let lastError = null;
  const listeners = new Set();

  function emitState() {
    if (listeners.size === 0) return;
    const snap = getState();
    for (const fn of listeners) {
      fn(snap);
    }
  }

  function isOpen() {
    return Boolean(activeSession && activeSession.modalOpen);
  }

  function getState() {
    return {
      open: isOpen(),
      phase: activeSession ? activeSession.phase : 'idle',
      reason: activeSession ? activeSession.reason : null,
      currentLayerId: activeSession && activeSession.currentEntry ? activeSession.currentEntry.layerId : null,
      currentLayerName: activeSession && activeSession.currentEntry ? activeSession.currentEntry.layerName : null,
      stepIndex: activeSession ? activeSession.stepIndex : 0,
      stepCount: activeSession ? activeSession.entries.length : 0,
      lastError: lastError ? { ...lastError } : null,
    };
  }

  /**
   * Inspect a single layer and return its actionable unconfirmed result descriptor, or null.
   * Never matches in-flight requests with no result yet, stale revisions, already-applied/discarded
   * results, or mid-stroke progressive streaming frames.
   */
  function getActionableDescriptorForLayer(layerId) {
    const ls = getLayerStore();
    if (!ls || typeof ls.getLayer !== 'function') return null;
    const layer = ls.getLayer(layerId);
    if (!layer) return null;

    const ps = getProjectSession();
    const mf = getManualFinish();
    const cm = getConnectionManager();
    const docEpoch = Number.isInteger(ls.documentEpoch) ? ls.documentEpoch : 0;
    const projEpoch = ps && Number.isInteger(ps.projectSwitchEpoch) ? ps.projectSwitchEpoch : 0;

    // 1. Manual Finish candidate takes precedence on its layer when fresh and ready
    if (mf && mf.candidate && !mf.candidate.stale && mf.candidate.layerId === layer.id) {
      const check =
        typeof mf.validateCandidateFreshness === 'function'
          ? mf.validateCandidateFreshness(mf.candidate)
          : { valid: true };
      const cand = mf.candidate;
      const dims = getSourceDims(cand.candidateCanvas);
      if (
        check.valid &&
        dims &&
        dims.width === ls.width &&
        dims.height === ls.height
      ) {
        const scope =
          cand.scope === FINISH_SCOPES.LASSO ? FINISH_SCOPES.LASSO : FINISH_SCOPES.WHOLE;
        if (scope === FINISH_SCOPES.LASSO && !cand.regionMaskCanvas) {
          return null;
        }
        return {
          kind: 'manual_finish',
          layerId: layer.id,
          layerName: layer.name || layer.id,
          documentEpoch: docEpoch,
          projectSwitchEpoch: projEpoch,
          baseEditRevision: layer.editRevision,
          requestId: cand.requestId || null,
          scope,
          sourceCanvas: cand.candidateCanvas,
          sourceRegionMaskCanvas: scope === FINISH_SCOPES.LASSO ? cand.regionMaskCanvas : null,
        };
      }
    }

    // 2. Per-layer auto-preview overlay (fresh revision, non-progressive, non-mid-stroke)
    if (typeof ls.hasFreshPreview === 'function' && ls.hasFreshPreview(layer.id)) {
      const meta = layer.previewMeta;
      if (meta && (meta.progressive || meta.phase === STREAM_PHASES.STROKE_STREAM)) {
        return null;
      }
      if (layer.previewVisible === false) {
        return null;
      }
      const dims = getSourceDims(layer.previewCanvas);
      if (dims && dims.width === ls.width && dims.height === ls.height) {
        return {
          kind: 'auto_preview',
          layerId: layer.id,
          layerName: layer.name || layer.id,
          documentEpoch: docEpoch,
          projectSwitchEpoch: projEpoch,
          baseEditRevision: layer.editRevision,
          requestId: layer.previewRequestId || null,
          scope: FINISH_SCOPES.WHOLE,
          sourceCanvas: layer.previewCanvas,
          sourceRegionMaskCanvas: null,
        };
      }
    }

    // 3. Legacy ConnectionManager overlay preview for this layer
    if (
      cm &&
      cm.lastPreview &&
      cm.lastPreview.previewCanvas &&
      cm.previewOverlayVisible !== false &&
      cm.lastPreview.layerId === layer.id &&
      cm.lastPreview.editRevision === layer.editRevision
    ) {
      const dims = getSourceDims(cm.lastPreview.previewCanvas);
      if (dims && dims.width === ls.width && dims.height === ls.height) {
        return {
          kind: 'connection_preview',
          layerId: layer.id,
          layerName: layer.name || layer.id,
          documentEpoch: docEpoch,
          projectSwitchEpoch: projEpoch,
          baseEditRevision: layer.editRevision,
          requestId: cm.lastPreview.requestId || null,
          scope: FINISH_SCOPES.WHOLE,
          sourceCanvas: cm.lastPreview.previewCanvas,
          sourceRegionMaskCanvas: null,
        };
      }
    }

    return null;
  }

  /**
   * Collect actionable unconfirmed descriptors for the given affected `layerIds`
   * (or all layers in the document when `layerIds` is null/undefined).
   * Orders the active layer first when included, then remaining layers in layerStore order.
   */
  function collectActionableLayers(layerIds = null) {
    const ls = getLayerStore();
    if (!ls || typeof ls.getLayers !== 'function') return [];

    const allLayers = ls.getLayers();
    let candidateIds;
    if (layerIds === null || layerIds === undefined) {
      candidateIds = allLayers.map((l) => l.id);
    } else {
      const requested = new Set(Array.isArray(layerIds) ? layerIds : Array.from(layerIds));
      candidateIds = allLayers.filter((l) => requested.has(l.id)).map((l) => l.id);
    }

    const activeId = ls.activeLayerId;
    if (activeId && candidateIds.includes(activeId)) {
      candidateIds = [activeId, ...candidateIds.filter((id) => id !== activeId)];
    }

    const out = [];
    for (const id of candidateIds) {
      const desc = getActionableDescriptorForLayer(id);
      if (desc) out.push(desc);
    }
    return out;
  }

  function hasActionableUnconfirmed(layerIds = null) {
    return collectActionableLayers(layerIds).length > 0;
  }

  function freezeSnapshots(descriptors) {
    const ls = getLayerStore();
    const frozenIds = descriptors.map((d) => d.layerId);
    if (ls && typeof ls.freezePreviewLayers === 'function') {
      ls.freezePreviewLayers(frozenIds);
    }

    const frozen = descriptors.map((desc) => {
      const frozenCanvas = cloneCanvasSnapshot(desc.sourceCanvas, makeCanvas);
      const frozenRegionMaskCanvas =
        desc.scope === FINISH_SCOPES.LASSO && desc.sourceRegionMaskCanvas
          ? cloneMaskCanvas(desc.sourceRegionMaskCanvas, { createCanvas: makeCanvas })
          : null;
      return {
        ...desc,
        frozenCanvas,
        frozenRegionMaskCanvas,
      };
    });

    return { frozen, frozenIds };
  }

  function unfreezeIds(frozenIds) {
    const ls = getLayerStore();
    if (ls && typeof ls.unfreezePreviewLayers === 'function') {
      ls.unfreezePreviewLayers(frozenIds);
    }
  }

  function stopInFlightJobsForLayer(layerId) {
    const cm = getConnectionManager();
    if (cm && typeof cm.getActiveJobs === 'function' && typeof cm.stopGeneration === 'function') {
      const jobs = cm.getActiveJobs();
      if (Array.isArray(jobs)) {
        for (const job of jobs) {
          if (job && job.layerId === layerId && job.requestId) {
            cm.stopGeneration(job.requestId).catch(() => {});
          }
        }
      }
    }
  }

  function validateApplyDecisions(decisions) {
    const ls = getLayerStore();
    if (!ls) {
      return { ok: false, reason: 'no_layer_store', message: 'Canvas store is unavailable.' };
    }
    const currentDocEpoch = Number.isInteger(ls.documentEpoch) ? ls.documentEpoch : 0;

    for (const item of decisions) {
      if (item.decision !== GUARD_DECISIONS.APPLY) continue;
      const entry = item.entry;
      if (currentDocEpoch !== entry.documentEpoch) {
        return {
          ok: false,
          reason: 'stale_document_epoch',
          layerId: entry.layerId,
          message: 'Document changed before applying the generated result.',
        };
      }
      const layer = ls.getLayer(entry.layerId);
      if (!layer) {
        return {
          ok: false,
          reason: 'layer_deleted',
          layerId: entry.layerId,
          message: `Layer "${entry.layerName}" is no longer available.`,
        };
      }
      if (layer.editRevision !== entry.baseEditRevision) {
        return {
          ok: false,
          reason: 'stale_revision',
          layerId: entry.layerId,
          message: `Layer "${entry.layerName}" changed before applying the generated result.`,
        };
      }
      const dims = getSourceDims(entry.frozenCanvas);
      if (!dims || dims.width !== ls.width || dims.height !== ls.height) {
        return {
          ok: false,
          reason: 'dimension_mismatch',
          layerId: entry.layerId,
          message: 'Generated result dimensions do not match the canvas.',
        };
      }
      if (entry.scope === FINISH_SCOPES.LASSO) {
        const maskDims = getSourceDims(entry.frozenRegionMaskCanvas);
        if (!maskDims || maskDims.width !== ls.width || maskDims.height !== ls.height) {
          return {
            ok: false,
            reason: 'mask_dimension_mismatch',
            layerId: entry.layerId,
            message: 'Selection mask is no longer valid.',
          };
        }
      }
    }
    return { ok: true };
  }

  function applyFrozenEntry(entry) {
    const eng = getEngine();
    const mf = getManualFinish();
    const cm = getConnectionManager();
    const ap = getAutoPreview();
    const sp = getStreamPreview();

    if (!eng || typeof eng.commitLayerGeneration !== 'function') {
      return {
        ok: false,
        reason: 'engine_unavailable',
        message: 'Could not apply generated result.',
      };
    }

    const label =
      entry.kind === 'manual_finish'
        ? entry.scope === FINISH_SCOPES.LASSO
          ? 'Commit Partial Finish (Lasso)'
          : 'Commit Whole Finish'
        : 'Rasterize';

    let commitRes;
    try {
      commitRes = eng.commitLayerGeneration(entry.layerId, entry.frozenCanvas, {
        regionMaskCanvas:
          entry.scope === FINISH_SCOPES.LASSO ? entry.frozenRegionMaskCanvas : null,
        label,
      });
    } catch (err) {
      return {
        ok: false,
        reason: 'commit_exception',
        message: (err && err.message) || 'Could not apply generated result.',
      };
    }

    if (!commitRes || !commitRes.ok) {
      return {
        ok: false,
        reason: (commitRes && commitRes.reason) || 'commit_failed',
        message: 'Could not apply generated result.',
      };
    }

    if (mf && typeof mf.consumeCandidateAfterExternalCommit === 'function') {
      mf.consumeCandidateAfterExternalCommit(entry.layerId, entry.requestId);
    }
    if (cm && cm.lastPreview && cm.lastPreview.layerId === entry.layerId && typeof cm.clearPreview === 'function') {
      cm.clearPreview();
    }
    if (ap && typeof ap.fenceLayerAfterDiscard === 'function') {
      ap.fenceLayerAfterDiscard(entry.layerId);
    }
    if (sp && typeof sp.fenceLayerAfterDiscard === 'function') {
      sp.fenceLayerAfterDiscard(entry.layerId);
    }
    stopInFlightJobsForLayer(entry.layerId);
    if (typeof eng.render === 'function') {
      eng.render();
    }

    return {
      ok: true,
      layerId: entry.layerId,
      editRevision: commitRes.editRevision,
      scope: entry.scope,
    };
  }

  function discardFrozenEntry(entry) {
    const eng = getEngine();
    const ls = getLayerStore();
    const mf = getManualFinish();
    const cm = getConnectionManager();
    const ap = getAutoPreview();
    const sp = getStreamPreview();

    if (ls && typeof ls.clearPreview === 'function') {
      ls.clearPreview(entry.layerId, { fence: true });
    }
    if (mf && typeof mf.discardCandidateForLayer === 'function') {
      mf.discardCandidateForLayer(entry.layerId);
    }
    if (cm && cm.lastPreview && cm.lastPreview.layerId === entry.layerId && typeof cm.clearPreview === 'function') {
      cm.clearPreview();
    }
    if (ap && typeof ap.fenceLayerAfterDiscard === 'function') {
      ap.fenceLayerAfterDiscard(entry.layerId);
    }
    if (sp && typeof sp.fenceLayerAfterDiscard === 'function') {
      sp.fenceLayerAfterDiscard(entry.layerId);
    }
    stopInFlightJobsForLayer(entry.layerId);
    if (eng && typeof eng.render === 'function') {
      eng.render();
    }
    return { ok: true, layerId: entry.layerId };
  }

  // --- Background Interaction Blockers (Pointer & Keyboard) ---
  const BLOCKED_POINTER_EVENTS = ['pointerdown', 'mousedown', 'touchstart', 'click', 'wheel'];
  let blockersAttached = false;

  function blockPointerEvent(e) {
    if (!isOpen()) return;
    if (isNodeInside(e && e.target, dialogEl)) {
      return;
    }
    e.preventDefault?.();
    e.stopPropagation?.();
    e.stopImmediatePropagation?.();
  }

  function blockKeyEvent(e) {
    if (!isOpen()) return;
    const key = e && e.key;
    const isKeyDown = e && e.type === 'keydown';

    if (isKeyDown && key === 'Escape') {
      e.preventDefault?.();
      e.stopPropagation?.();
      e.stopImmediatePropagation?.();
      handleCancelClick();
      return;
    }

    if (isKeyDown && key === 'Tab' && dialogEl) {
      const focusables = [closeBtn, discardBtn, applyBtn].filter(
        (btn) => btn && !btn.disabled && !btn.hidden
      );
      if (focusables.length > 0) {
        const active = doc && doc.activeElement;
        const idx = focusables.indexOf(active);
        const dir = e.shiftKey ? -1 : 1;
        const nextIdx =
          idx < 0
            ? dir > 0
              ? 0
              : focusables.length - 1
            : (idx + dir + focusables.length) % focusables.length;
        e.preventDefault?.();
        e.stopPropagation?.();
        e.stopImmediatePropagation?.();
        focusables[nextIdx].focus?.();
        return;
      }
    }

    if (isNodeInside(e && e.target, dialogEl)) {
      // Allow Enter/Space on focused dialog buttons, but never let keys bubble to editor shortcuts.
      if (key === 'Enter' || key === ' ') {
        e.stopPropagation?.();
        return;
      }
    }

    e.preventDefault?.();
    e.stopPropagation?.();
    e.stopImmediatePropagation?.();
  }

  function attachBlockers() {
    if (blockersAttached) return;
    blockersAttached = true;
    const targets = [];
    if (win && typeof win.addEventListener === 'function') targets.push(win);
    if (doc && typeof doc.addEventListener === 'function' && doc !== win) targets.push(doc);

    for (const target of targets) {
      for (const evt of BLOCKED_POINTER_EVENTS) {
        target.addEventListener(evt, blockPointerEvent, true);
      }
      target.addEventListener('keydown', blockKeyEvent, true);
      target.addEventListener('keyup', blockKeyEvent, true);
    }
  }

  function detachBlockers() {
    if (!blockersAttached) return;
    blockersAttached = false;
    const targets = [];
    if (win && typeof win.removeEventListener === 'function') targets.push(win);
    if (doc && typeof doc.removeEventListener === 'function' && doc !== win) targets.push(doc);

    for (const target of targets) {
      for (const evt of BLOCKED_POINTER_EVENTS) {
        target.removeEventListener(evt, blockPointerEvent, true);
      }
      target.removeEventListener('keydown', blockKeyEvent, true);
      target.removeEventListener('keyup', blockKeyEvent, true);
    }
  }

  let savedBackgroundStates = [];

  function setBackgroundBlocked(blocked) {
    if (!doc || typeof doc.getElementById !== 'function') return;
    if (blocked) {
      savedBackgroundStates = [];
      for (const id of ['app', 'project-menu-slot']) {
        const el = doc.getElementById(id);
        if (!el || isNodeInside(backdropEl, el)) continue;
        savedBackgroundStates.push({
          el,
          hadInert: Boolean(el.inert),
          prevAriaHidden:
            typeof el.getAttribute === 'function' ? el.getAttribute('aria-hidden') : null,
        });
        el.inert = true;
        el.setAttribute?.('aria-hidden', 'true');
      }
      return;
    }
    for (const item of savedBackgroundStates) {
      item.el.inert = item.hadInert;
      if (item.prevAriaHidden === null) {
        item.el.removeAttribute?.('aria-hidden');
      } else {
        item.el.setAttribute?.('aria-hidden', item.prevAriaHidden);
      }
    }
    savedBackgroundStates = [];
  }

  function showModalUI() {
    if (!backdropEl) return;
    backdropEl.classList.remove('is-hidden');
    backdropEl.setAttribute('aria-hidden', 'false');
    setBackgroundBlocked(true);
    attachBlockers();
    if (applyBtn && typeof applyBtn.focus === 'function') {
      applyBtn.focus();
    } else if (dialogEl && typeof dialogEl.focus === 'function') {
      dialogEl.focus();
    }
  }

  function hideModalUI(restoreEl = null) {
    detachBlockers();
    setBackgroundBlocked(false);
    if (backdropEl) {
      backdropEl.classList.add('is-hidden');
      backdropEl.setAttribute('aria-hidden', 'true');
    }
    if (errorEl) {
      errorEl.textContent = '';
      errorEl.classList.add('is-hidden');
    }
    if (restoreEl && typeof restoreEl.focus === 'function') {
      try {
        restoreEl.focus();
      } catch {
        // Ignore focus restore errors if element detached.
      }
    }
  }

  function renderPreviewPromptStep(session) {
    if (!titleEl) return;
    const entry = session.entries[session.stepIndex];
    session.phase = 'preview_decision';
    session.currentEntry = entry;

    titleEl.textContent = `Apply the generated result to ${entry.layerName}?`;

    if (stepEl) {
      if (session.entries.length > 1) {
        stepEl.textContent = `Layer ${session.stepIndex + 1} of ${session.entries.length} with unconfirmed results`;
        stepEl.classList.remove('is-hidden');
      } else {
        stepEl.textContent = '';
        stepEl.classList.add('is-hidden');
      }
    }

    if (errorEl) {
      errorEl.textContent = '';
      errorEl.classList.add('is-hidden');
    }

    if (discardBtn) {
      discardBtn.textContent = 'Discard';
      discardBtn.className = 'btn btn-subtle';
      discardBtn.disabled = false;
    }
    if (applyBtn) {
      applyBtn.textContent = 'Apply';
      applyBtn.className = 'btn btn-primary';
      applyBtn.disabled = false;
    }
    if (closeBtn) {
      closeBtn.setAttribute('aria-label', 'Cancel');
    }
    emitState();
  }

  function renderDeleteConfirmStep(session) {
    if (!titleEl) return;
    const targetName = session.deleteTargetName || 'this layer';
    session.phase = 'delete_confirm';
    session.currentEntry = null;

    titleEl.textContent = `Delete ${targetName}?`;
    if (stepEl) {
      stepEl.textContent =
        'The generated result has been applied. Do you still want to delete this layer?';
      stepEl.classList.remove('is-hidden');
    }
    if (errorEl) {
      errorEl.textContent = '';
      errorEl.classList.add('is-hidden');
    }
    if (discardBtn) {
      discardBtn.textContent = 'Cancel';
      discardBtn.className = 'btn btn-subtle';
      discardBtn.disabled = false;
    }
    if (applyBtn) {
      applyBtn.textContent = 'Delete Layer';
      applyBtn.className = 'btn btn-danger';
      applyBtn.disabled = false;
    }
    if (discardBtn && typeof discardBtn.focus === 'function') {
      discardBtn.focus();
    }
    emitState();
  }

  function handleApplyClick() {
    if (!activeSession || !activeSession.modalOpen) return;
    if (activeSession.phase === 'delete_confirm') {
      activeSession.resolveDeleteConfirm(true);
      return;
    }
    activeSession.resolveStep(GUARD_DECISIONS.APPLY);
  }

  function handleDiscardClick() {
    if (!activeSession || !activeSession.modalOpen) return;
    if (activeSession.phase === 'delete_confirm') {
      activeSession.resolveDeleteConfirm(false);
      return;
    }
    activeSession.resolveStep(GUARD_DECISIONS.DISCARD);
  }

  function handleCancelClick() {
    if (!activeSession || !activeSession.modalOpen) return;
    if (activeSession.phase === 'delete_confirm') {
      activeSession.resolveDeleteConfirm(false);
      return;
    }
    activeSession.resolveStep(GUARD_DECISIONS.CANCEL);
  }

  function handleBackdropClick(e) {
    if (!isOpen()) return;
    if (e && e.target === backdropEl) {
      e.preventDefault?.();
      e.stopPropagation?.();
      e.stopImmediatePropagation?.();
    }
  }

  if (applyBtn) applyBtn.addEventListener('click', handleApplyClick);
  if (discardBtn) discardBtn.addEventListener('click', handleDiscardClick);
  if (closeBtn) closeBtn.addEventListener('click', handleCancelClick);
  if (backdropEl) backdropEl.addEventListener('click', handleBackdropClick);

  /**
   * Guard an action that may switch away from, export, overwrite, delete, or reset
   * layers with actionable unconfirmed AI results.
   */
  async function guardAction({
    layerIds = null,
    reason = 'action',
    requireDeleteConfirmOnApply = false,
    deleteTargetName = null,
    afterApply = null,
    action = null,
  } = {}) {
    if (destroyed) {
      return { ok: false, status: 'destroyed', reason: 'destroyed' };
    }
    if (activeSession) {
      return { ok: false, status: 'busy', reason: 'dialog_already_open' };
    }

    const descriptors = collectActionableLayers(layerIds);
    if (descriptors.length === 0) {
      const result = typeof action === 'function' ? await action() : undefined;
      return {
        ok: true,
        status: 'no_prompt',
        appliedLayerIds: [],
        discardedLayerIds: [],
        result,
      };
    }

    const previousFocus = doc ? doc.activeElement : null;
    const { frozen, frozenIds } = freezeSnapshots(descriptors);
    const decisions = [];

    const session = {
      reason,
      entries: frozen,
      stepIndex: 0,
      phase: 'preview_decision',
      currentEntry: frozen[0],
      deleteTargetName: deleteTargetName || (frozen[0] ? frozen[0].layerName : 'this layer'),
      modalOpen: true,
      resolveStep: null,
      resolveDeleteConfirm: null,
    };
    activeSession = session;
    lastError = null;

    try {
      // Step 1: Collect individual Apply / Discard decisions for each affected layer
      renderPreviewPromptStep(session);
      showModalUI();

      for (let i = 0; i < frozen.length; i += 1) {
        session.stepIndex = i;
        renderPreviewPromptStep(session);
        const choice = await new Promise((resolve) => {
          session.resolveStep = resolve;
        });
        session.resolveStep = null;

        if (destroyed || choice === GUARD_DECISIONS.CANCEL) {
          return {
            ok: false,
            status: 'cancelled',
            reason: 'cancelled_by_user',
            appliedLayerIds: [],
            discardedLayerIds: [],
          };
        }
        decisions.push({ entry: frozen[i], decision: choice });
      }

      // Step 2: Validate all Apply targets before mutating ANY layer
      const validation = validateApplyDecisions(decisions);
      if (!validation.ok) {
        lastError = { code: validation.reason, message: validation.message };
        return {
          ok: false,
          status: 'apply_failed',
          reason: validation.reason,
          error: validation.message,
          appliedLayerIds: [],
          discardedLayerIds: [],
        };
      }

      // Step 3: Execute individual decisions (Apply commits frozen snapshot; Discard clears & fences)
      const appliedLayerIds = [];
      const discardedLayerIds = [];

      for (const item of decisions) {
        if (item.decision === GUARD_DECISIONS.APPLY) {
          const applyRes = applyFrozenEntry(item.entry);
          if (!applyRes.ok) {
            lastError = { code: applyRes.reason, message: applyRes.message };
            return {
              ok: false,
              status: 'apply_failed',
              reason: applyRes.reason,
              error: applyRes.message,
              appliedLayerIds,
              discardedLayerIds,
            };
          }
          appliedLayerIds.push(item.entry.layerId);
        } else if (item.decision === GUARD_DECISIONS.DISCARD) {
          discardFrozenEntry(item.entry);
          discardedLayerIds.push(item.entry.layerId);
        }
      }

      // Step 4: If this is a destructive layer delete and the user chose Apply,
      // Apply does NOT count as consent to delete — require explicit delete confirmation!
      if (requireDeleteConfirmOnApply && appliedLayerIds.length > 0) {
        renderDeleteConfirmStep(session);
        const confirmedDelete = await new Promise((resolve) => {
          session.resolveDeleteConfirm = resolve;
        });
        session.resolveDeleteConfirm = null;

        if (destroyed || !confirmedDelete) {
          return {
            ok: false,
            status: 'delete_aborted',
            reason: 'delete_aborted_after_apply',
            appliedLayerIds,
            discardedLayerIds,
          };
        }
      }

      // Step 5: Close modal & unfreeze before invoking post-apply persistence and requested action
      session.modalOpen = false;
      hideModalUI(previousFocus);
      unfreezeIds(frozenIds);
      activeSession = null;
      emitState();

      if (appliedLayerIds.length > 0 && typeof afterApply === 'function') {
        const persistRes = await afterApply({ appliedLayerIds, discardedLayerIds });
        if (persistRes && persistRes.ok === false) {
          lastError = persistRes.error || {
            code: persistRes.reason || 'persist_failed',
            message: 'Could not save applied changes.',
          };
          return {
            ok: false,
            status: 'persist_failed',
            reason: persistRes.reason || 'persist_failed',
            error: lastError.message,
            appliedLayerIds,
            discardedLayerIds,
          };
        }
      }

      // Step 6: Run original requested action ONCE
      const result = typeof action === 'function' ? await action() : undefined;
      return {
        ok: true,
        status: 'proceeded',
        appliedLayerIds,
        discardedLayerIds,
        result,
      };
    } finally {
      if (activeSession === session) {
        session.modalOpen = false;
        hideModalUI(previousFocus);
        unfreezeIds(frozenIds);
        activeSession = null;
        emitState();
      } else {
        // Ensure frozen layer entries are always released even if modal closed early.
        unfreezeIds(frozenIds);
      }
      // Release cloned offscreen snapshot canvases
      for (const entry of frozen) {
        if (entry.frozenCanvas) entry.frozenCanvas.width = 0;
        if (entry.frozenRegionMaskCanvas) entry.frozenRegionMaskCanvas.width = 0;
      }
    }
  }

  function guardLayerSwitch(targetLayerId, action) {
    const ls = getLayerStore();
    const currentId = ls ? ls.activeLayerId : null;
    if (!currentId || (targetLayerId && targetLayerId === currentId)) {
      return Promise.resolve(typeof action === 'function' ? action() : undefined).then((result) => ({
        ok: true,
        status: 'no_prompt',
        appliedLayerIds: [],
        discardedLayerIds: [],
        result,
      }));
    }
    return guardAction({
      layerIds: [currentId],
      reason: GUARD_REASONS.LAYER_SWITCH,
      action,
    });
  }

  function guardPlaceImage(action) {
    const ls = getLayerStore();
    const currentId = ls ? ls.activeLayerId : null;
    return guardAction({
      layerIds: currentId ? [currentId] : [],
      reason: GUARD_REASONS.PLACE_IMAGE,
      action,
    });
  }

  function guardLayerDelete(layerId, action) {
    const ls = getLayerStore();
    const targetId = layerId || (ls ? ls.activeLayerId : null);
    const layer = ls && targetId ? ls.getLayer(targetId) : null;
    if (!layer || !ls || ls.layers.length <= 1) {
      return Promise.resolve(typeof action === 'function' ? action() : undefined).then((result) => ({
        ok: true,
        status: 'no_prompt',
        appliedLayerIds: [],
        discardedLayerIds: [],
        result,
      }));
    }
    return guardAction({
      layerIds: [targetId],
      reason: GUARD_REASONS.LAYER_DELETE,
      requireDeleteConfirmOnApply: true,
      deleteTargetName: layer.name || layer.id,
      action,
    });
  }

  function guardLayerReset(layerId, action) {
    const ls = getLayerStore();
    const targetId = layerId || (ls ? ls.activeLayerId : null);
    return guardAction({
      layerIds: targetId ? [targetId] : [],
      reason: GUARD_REASONS.LAYER_RESET,
      action,
    });
  }

  function guardDocumentReset(action) {
    return guardAction({
      layerIds: null,
      reason: GUARD_REASONS.DOCUMENT_RESET,
      action,
    });
  }

  function guardExport(targetLayerIds, action, { reason = GUARD_REASONS.EXPORT_PNG, afterApply = null } = {}) {
    return guardAction({
      layerIds: targetLayerIds,
      reason,
      afterApply,
      action,
    });
  }

  function guardProjectLeave({ reason = GUARD_REASONS.PROJECT_LEAVE, afterApply = null, action = null } = {}) {
    return guardAction({
      layerIds: null,
      reason,
      afterApply,
      action,
    });
  }

  function subscribe(listener) {
    if (typeof listener !== 'function') return () => {};
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (activeSession) {
      if (activeSession.resolveStep) activeSession.resolveStep(GUARD_DECISIONS.CANCEL);
      if (activeSession.resolveDeleteConfirm) activeSession.resolveDeleteConfirm(false);
    }
    detachBlockers();
    if (applyBtn) applyBtn.removeEventListener('click', handleApplyClick);
    if (discardBtn) discardBtn.removeEventListener('click', handleDiscardClick);
    if (closeBtn) closeBtn.removeEventListener('click', handleCancelClick);
    if (backdropEl) backdropEl.removeEventListener('click', handleBackdropClick);
    if (backdropEl && backdropEl.parentNode) {
      backdropEl.parentNode.removeChild(backdropEl);
    }
    listeners.clear();
  }

  return {
    element: backdropEl,
    dialogEl,
    titleEl,
    stepEl,
    errorEl,
    applyBtn,
    discardBtn,
    closeBtn,
    isOpen,
    getState,
    subscribe,
    getActionableDescriptorForLayer,
    collectActionableLayers,
    hasActionableUnconfirmed,
    guardAction,
    guardLayerSwitch,
    guardPlaceImage,
    guardLayerDelete,
    guardLayerReset,
    guardDocumentReset,
    guardExport,
    guardProjectLeave,
    destroy,
  };
}
