/**
 * Rich hover & keyboard-focus tooltip controller for AssetInk's compact icon UI.
 *
 * Usage:
 *   Add `data-tooltip-title`, optional `data-tooltip-desc`, optional `data-tooltip-shortcut`,
 *   and optional `data-tooltip-placement="right|left|top|bottom"` on any interactive control.
 *   Also shows tooltips when hovering disabled buttons (which browsers suppress mouseover on)
 *   by checking pointer coordinates against disabled tooltip controls inside the hovered container.
 */

import { clamp } from '../canvas/coordinates.js';

const TOOLTIP_GAP_PX = 8;
const VIEWPORT_MARGIN_PX = 8;
const FALLBACK_TIP_WIDTH = 216;
const FALLBACK_TIP_HEIGHT = 54;

/**
 * Declaratively attach or update tooltip metadata and accessible label on a DOM element.
 * Removes native `title` to avoid double-rendering browser tooltips alongside `#ui-tooltip`.
 */
export function setTooltipAttrs(
  el,
  { title = '', desc = '', disabledDesc = '', shortcut = '', placement = '' } = {}
) {
  if (!el || typeof el.setAttribute !== 'function') return el;

  if (title) {
    el.setAttribute('data-tooltip-title', title);
  } else if (typeof el.removeAttribute === 'function') {
    el.removeAttribute('data-tooltip-title');
  }

  if (desc) {
    el.setAttribute('data-tooltip-desc', desc);
  } else if (typeof el.removeAttribute === 'function') {
    el.removeAttribute('data-tooltip-desc');
  }

  if (disabledDesc) {
    el.setAttribute('data-tooltip-disabled-desc', disabledDesc);
  } else if (disabledDesc === null && typeof el.removeAttribute === 'function') {
    el.removeAttribute('data-tooltip-disabled-desc');
  }

  if (shortcut) {
    el.setAttribute('data-tooltip-shortcut', shortcut);
  } else if (typeof el.removeAttribute === 'function') {
    el.removeAttribute('data-tooltip-shortcut');
  }

  if (placement) {
    el.setAttribute('data-tooltip-placement', placement);
  }

  if (title) {
    const aria = shortcut ? `${title} (${shortcut})` : title;
    el.setAttribute('aria-label', aria);
    if (typeof el.removeAttribute === 'function') {
      el.removeAttribute('title');
    }
    el.title = '';
  }

  return el;
}

function getTooltipData(el) {
  if (!el || typeof el.getAttribute !== 'function') return null;
  const title = (el.getAttribute('data-tooltip-title') || '').trim();
  const baseDesc = (el.getAttribute('data-tooltip-desc') || '').trim();
  const disabledDesc = (el.getAttribute('data-tooltip-disabled-desc') || '').trim();
  const desc = el.disabled && disabledDesc ? `${baseDesc}${baseDesc ? ' — ' : ''}${disabledDesc}` : baseDesc;
  const shortcut = (el.getAttribute('data-tooltip-shortcut') || '').trim();
  const placement = (el.getAttribute('data-tooltip-placement') || 'bottom').trim().toLowerCase();
  if (!title && !desc) return null;
  return { title, desc, shortcut, placement };
}

function findTooltipHost(node) {
  if (!node || typeof node.closest !== 'function') return null;
  return node.closest('[data-tooltip-title]');
}

function pointInRect(x, y, rect) {
  if (!rect || rect.width <= 0 || rect.height <= 0) return false;
  return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom;
}

/**
 * Create and mount a singleton floating tooltip controller bound via event delegation.
 */
export function createTooltipController({ root = document } = {}) {
  const doc = (root && (root.ownerDocument || root)) || document;
  const container = (doc && doc.body) || root;

  let tooltipEl =
    typeof doc.getElementById === 'function' ? doc.getElementById('ui-tooltip') : null;
  let createdLocally = false;

  if (!tooltipEl) {
    tooltipEl = doc.createElement('div');
    tooltipEl.id = 'ui-tooltip';
    tooltipEl.className = 'ui-tooltip is-hidden';
    tooltipEl.setAttribute('role', 'tooltip');
    tooltipEl.setAttribute('aria-hidden', 'true');

    const headEl = doc.createElement('div');
    headEl.className = 'ui-tooltip-head';

    const titleEl = doc.createElement('span');
    titleEl.id = 'ui-tooltip-title';
    titleEl.className = 'ui-tooltip-title';

    const shortcutEl = doc.createElement('kbd');
    shortcutEl.id = 'ui-tooltip-shortcut';
    shortcutEl.className = 'ui-tooltip-shortcut is-hidden';

    headEl.appendChild(titleEl);
    headEl.appendChild(shortcutEl);

    const descEl = doc.createElement('div');
    descEl.id = 'ui-tooltip-desc';
    descEl.className = 'ui-tooltip-desc is-hidden';

    tooltipEl.appendChild(headEl);
    tooltipEl.appendChild(descEl);

    if (container && typeof container.appendChild === 'function') {
      container.appendChild(tooltipEl);
      createdLocally = true;
    }
  }

  const titleEl =
    (typeof doc.getElementById === 'function' && doc.getElementById('ui-tooltip-title')) ||
    tooltipEl.querySelector('.ui-tooltip-title');
  const shortcutEl =
    (typeof doc.getElementById === 'function' && doc.getElementById('ui-tooltip-shortcut')) ||
    tooltipEl.querySelector('.ui-tooltip-shortcut');
  const descEl =
    (typeof doc.getElementById === 'function' && doc.getElementById('ui-tooltip-desc')) ||
    tooltipEl.querySelector('.ui-tooltip-desc');

  let activeTarget = null;
  let visible = false;
  let destroyed = false;

  function getViewportSize() {
    const vw =
      typeof window !== 'undefined' && Number.isFinite(window.innerWidth) && window.innerWidth > 0
        ? window.innerWidth
        : 1024;
    const vh =
      typeof window !== 'undefined' && Number.isFinite(window.innerHeight) && window.innerHeight > 0
        ? window.innerHeight
        : 744;
    return { vw, vh };
  }

  function positionForTarget(target, preferredPlacement) {
    if (!target || typeof target.getBoundingClientRect !== 'function') return;
    const rect = target.getBoundingClientRect();
    const { vw, vh } = getViewportSize();

    const measured =
      typeof tooltipEl.getBoundingClientRect === 'function'
        ? tooltipEl.getBoundingClientRect()
        : null;
    const tipW =
      measured && Number.isFinite(measured.width) && measured.width > 0 && measured.width < vw
        ? measured.width
        : FALLBACK_TIP_WIDTH;
    const tipH =
      measured && Number.isFinite(measured.height) && measured.height > 0 && measured.height < vh
        ? measured.height
        : FALLBACK_TIP_HEIGHT;

    let placement = preferredPlacement || 'bottom';
    let left = 0;
    let top = 0;

    if (placement === 'right') {
      left = rect.right + TOOLTIP_GAP_PX;
      top = rect.top + (rect.height - tipH) / 2;
      if (left + tipW > vw - VIEWPORT_MARGIN_PX) {
        placement = 'left';
        left = rect.left - TOOLTIP_GAP_PX - tipW;
      }
    } else if (placement === 'left') {
      left = rect.left - TOOLTIP_GAP_PX - tipW;
      top = rect.top + (rect.height - tipH) / 2;
      if (left < VIEWPORT_MARGIN_PX) {
        placement = 'right';
        left = rect.right + TOOLTIP_GAP_PX;
      }
    } else if (placement === 'top') {
      left = rect.left + (rect.width - tipW) / 2;
      top = rect.top - TOOLTIP_GAP_PX - tipH;
      if (top < VIEWPORT_MARGIN_PX) {
        placement = 'bottom';
        top = rect.bottom + TOOLTIP_GAP_PX;
      }
    } else {
      placement = 'bottom';
      left = rect.left + (rect.width - tipW) / 2;
      top = rect.bottom + TOOLTIP_GAP_PX;
      if (top + tipH > vh - VIEWPORT_MARGIN_PX) {
        placement = 'top';
        top = rect.top - TOOLTIP_GAP_PX - tipH;
      }
    }

    const maxLeft = Math.max(VIEWPORT_MARGIN_PX, vw - tipW - VIEWPORT_MARGIN_PX);
    const maxTop = Math.max(VIEWPORT_MARGIN_PX, vh - tipH - VIEWPORT_MARGIN_PX);
    const clampedLeft = Math.round(clamp(left, VIEWPORT_MARGIN_PX, maxLeft));
    const clampedTop = Math.round(clamp(top, VIEWPORT_MARGIN_PX, maxTop));

    tooltipEl.style.left = `${clampedLeft}px`;
    tooltipEl.style.top = `${clampedTop}px`;
    tooltipEl.setAttribute('data-placement', placement);
  }

  function showForElement(target) {
    if (destroyed || !target) return false;
    const data = getTooltipData(target);
    if (!data) {
      hide();
      return false;
    }

    activeTarget = target;
    visible = true;

    if (titleEl) titleEl.textContent = data.title;
    if (shortcutEl) {
      shortcutEl.textContent = data.shortcut;
      shortcutEl.classList.toggle('is-hidden', !data.shortcut);
    }
    if (descEl) {
      descEl.textContent = data.desc;
      descEl.classList.toggle('is-hidden', !data.desc);
    }

    tooltipEl.classList.remove('is-hidden');
    tooltipEl.setAttribute('aria-hidden', 'false');
    positionForTarget(target, data.placement);
    return true;
  }

  function hide() {
    if (!visible && !activeTarget) return;
    activeTarget = null;
    visible = false;
    tooltipEl.classList.add('is-hidden');
    tooltipEl.setAttribute('aria-hidden', 'true');
  }

  function isDescendant(parent, node) {
    let cur = node;
    while (cur) {
      if (cur === parent) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  function findDisabledTooltipTarget(containerNode, clientX, clientY) {
    if (
      !containerNode ||
      typeof containerNode.querySelectorAll !== 'function' ||
      !Number.isFinite(clientX) ||
      !Number.isFinite(clientY)
    ) {
      return null;
    }
    const candidates = containerNode.querySelectorAll('[data-tooltip-title]');
    for (const cand of candidates) {
      if (!cand.disabled) continue;
      if (typeof cand.getBoundingClientRect !== 'function') continue;
      if (pointInRect(clientX, clientY, cand.getBoundingClientRect())) {
        return cand;
      }
    }
    return null;
  }

  const onEnterLike = (e) => {
    const host = findTooltipHost(e.target);
    if (!host) return;
    if (host === activeTarget && visible) {
      const data = getTooltipData(host);
      if (data) positionForTarget(host, data.placement);
      return;
    }
    showForElement(host);
  };

  const onLeaveLike = (e) => {
    if (!activeTarget) return;
    const host = findTooltipHost(e.target);
    if (host && host !== activeTarget) return;
    const next = e.relatedTarget || null;
    if (next && isDescendant(activeTarget, next)) return;
    hide();
  };

  const onPointerMove = (e) => {
    if (destroyed) return;
    const host = findTooltipHost(e.target);
    if (host) {
      if (host !== activeTarget || !visible) {
        showForElement(host);
      }
      return;
    }
    const disabledHost = findDisabledTooltipTarget(e.target, e.clientX, e.clientY);
    if (disabledHost) {
      if (disabledHost !== activeTarget || !visible) {
        showForElement(disabledHost);
      }
    } else if (activeTarget && activeTarget.disabled) {
      hide();
    }
  };

  const onPointerDown = () => {
    hide();
  };

  const onWindowKeyDown = (e) => {
    if (e.key === 'Escape' || e.key === 'Tab') {
      hide();
    }
  };

  const onWindowDismiss = () => {
    hide();
  };

  const eventRoot = (doc && doc.body) || doc;
  if (eventRoot && typeof eventRoot.addEventListener === 'function') {
    eventRoot.addEventListener('pointerover', onEnterLike);
    eventRoot.addEventListener('mouseover', onEnterLike);
    eventRoot.addEventListener('focusin', onEnterLike);
    eventRoot.addEventListener('pointerout', onLeaveLike);
    eventRoot.addEventListener('mouseout', onLeaveLike);
    eventRoot.addEventListener('focusout', onLeaveLike);
    eventRoot.addEventListener('pointermove', onPointerMove);
    eventRoot.addEventListener('pointerdown', onPointerDown);
  }

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('keydown', onWindowKeyDown);
    window.addEventListener('blur', onWindowDismiss);
    window.addEventListener('resize', onWindowDismiss);
    window.addEventListener('scroll', onWindowDismiss, true);
  }

  return {
    element: tooltipEl,
    showForElement,
    hide,
    isVisible: () => visible,
    getActiveTarget: () => activeTarget,
    refresh() {
      if (visible && activeTarget) {
        showForElement(activeTarget);
      }
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      hide();
      if (eventRoot && typeof eventRoot.removeEventListener === 'function') {
        eventRoot.removeEventListener('pointerover', onEnterLike);
        eventRoot.removeEventListener('mouseover', onEnterLike);
        eventRoot.removeEventListener('focusin', onEnterLike);
        eventRoot.removeEventListener('pointerout', onLeaveLike);
        eventRoot.removeEventListener('mouseout', onLeaveLike);
        eventRoot.removeEventListener('focusout', onLeaveLike);
        eventRoot.removeEventListener('pointermove', onPointerMove);
        eventRoot.removeEventListener('pointerdown', onPointerDown);
      }
      if (typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
        window.removeEventListener('keydown', onWindowKeyDown);
        window.removeEventListener('blur', onWindowDismiss);
        window.removeEventListener('resize', onWindowDismiss);
        window.removeEventListener('scroll', onWindowDismiss, true);
      }
      if (createdLocally && tooltipEl.parentNode) {
        tooltipEl.parentNode.removeChild(tooltipEl);
      }
    },
  };
}
