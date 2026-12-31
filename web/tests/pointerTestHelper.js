/**
 * Safari / WebKit-safe synthetic PointerEvent, pointer-capture mock, sandbox layout,
 * and sequential suite scheduling helpers shared across AssetInk browser test suites.
 *
 * Addresses WebKit / Safari 27 quirks without weakening production assertions:
 * 1. Synthetic `new PointerEvent(type, init)` in WebKit can drop or override
 *    `pressure`, `tiltX`, `tiltY`, `pointerType`, `buttons`, `pointerId`, `isPrimary`,
 *    or truncate fractional `clientX`/`clientY` (`long` MouseEventInit cast).
 * 2. `PointerEvent.prototype.getCoalescedEvents` may be absent or defined as a
 *    non-writable / getter-only property where bare assignment throws `TypeError`
 *    in strict ES modules.
 * 3. `setPointerCapture`/`releasePointerCapture` throw `NotFoundError` for synthetic
 *    pointerIds, and mocking capture hooks on DOM elements must use `Object.defineProperty`.
 * 4. Positioning offscreen test sandboxes at `left: -9999px` can trigger WebKit layout
 *    culling or negative-coordinate issues; in-viewport `opacity: 0; pointer-events: none`
 *    preserves exact positive `getBoundingClientRect()` geometry.
 * 5. Serializing `<script type="module">` test suites avoids cross-suite interference
 *    from global `window` events (`blur`, bubbling `pointerup`/`pointercancel`).
 */

const SUITE_QUEUE_KEY = '__ASSETINK_TEST_SUITE_QUEUE__';

/**
 * Construct a synthetic PointerEvent whose requested properties and optional
 * `getCoalescedEvents()` payload are guaranteed intact in Chrome, Safari/WebKit,
 * Firefox, and headless Node mocks.
 */
export function makePointerEvent(
  type,
  {
    clientX = 0,
    clientY = 0,
    pointerId = 1,
    pointerType = 'pen',
    isPrimary = true,
    pressure = 0.5,
    tiltX = 0,
    tiltY = 0,
    twist = 0,
    button = 0,
    buttons = undefined,
    coalesced = null,
    bubbles = true,
    cancelable = true,
  } = {}
) {
  const resolvedButtons =
    buttons !== undefined
      ? buttons
      : type === 'pointerup' || type === 'pointercancel' || type === 'lostpointercapture'
        ? 0
        : 1;

  const init = {
    bubbles,
    cancelable,
    pointerId,
    pointerType,
    isPrimary,
    clientX,
    clientY,
    pressure,
    tiltX,
    tiltY,
    twist,
    button,
    buttons: resolvedButtons,
  };

  let ev;
  if (typeof PointerEvent === 'function') {
    try {
      ev = new PointerEvent(type, init);
    } catch {
      ev =
        typeof Event === 'function'
          ? new Event(type, { bubbles, cancelable })
          : { type, bubbles, cancelable, defaultPrevented: false, preventDefault() { this.defaultPrevented = true; } };
    }
  } else if (typeof Event === 'function') {
    ev = new Event(type, { bubbles, cancelable });
  } else {
    ev = {
      type,
      bubbles,
      cancelable,
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
  }

  const enforcedProps = {
    pointerType,
    pressure,
    tiltX,
    tiltY,
    twist,
    button,
    buttons: resolvedButtons,
    pointerId,
    isPrimary,
    clientX,
    clientY,
  };

  for (const [prop, expected] of Object.entries(enforcedProps)) {
    if (ev[prop] !== expected) {
      const ownDesc = Object.getOwnPropertyDescriptor(ev, prop);
      if (!ownDesc || ownDesc.configurable) {
        Object.defineProperty(ev, prop, {
          configurable: true,
          enumerable: true,
          value: expected,
        });
      }
    }
  }

  if (Array.isArray(coalesced)) {
    Object.defineProperty(ev, 'getCoalescedEvents', {
      configurable: true,
      writable: true,
      value: () => coalesced,
    });
  }

  return ev;
}

/**
 * Safely install mock pointer-capture hooks on an Element/Canvas using
 * `Object.defineProperty` so strict ES modules never fail on non-writable prototypes.
 * Returns a cleanup callback that restores previous own descriptors.
 */
export function installPointerCaptureMock(target, overrides = {}) {
  const saved = new Map();
  for (const methodName of ['setPointerCapture', 'releasePointerCapture', 'hasPointerCapture']) {
    if (typeof overrides[methodName] !== 'function') continue;
    saved.set(methodName, Object.getOwnPropertyDescriptor(target, methodName) || null);
    Object.defineProperty(target, methodName, {
      configurable: true,
      writable: true,
      value: overrides[methodName],
    });
  }

  return function restorePointerCaptureMock() {
    for (const [methodName, prevDesc] of saved.entries()) {
      if (prevDesc) {
        Object.defineProperty(target, methodName, prevDesc);
      } else {
        delete target[methodName];
      }
    }
  };
}

/**
 * Create or reuse an invisible, non-interactive, in-viewport test sandbox so Safari/WebKit
 * computes accurate positive `getBoundingClientRect()` coordinates without offscreen culling.
 */
export function createOffscreenSandbox(id, { width = 480, height = 400 } = {}) {
  let sandbox = document.getElementById(id);
  if (!sandbox) {
    sandbox = document.createElement('div');
    sandbox.id = id;
    sandbox.setAttribute('aria-hidden', 'true');
    sandbox.style.cssText =
      `position:fixed;left:0;top:0;width:${width}px;height:${height}px;` +
      'overflow:hidden;opacity:0;pointer-events:none;z-index:-1;';
    document.body.appendChild(sandbox);
  }
  return sandbox;
}

/**
 * Queue an async test suite to run sequentially on the shared global queue so concurrent
 * `<script type="module">` suites in `web/tests/index.html` never collide on `window`
 * events (`blur`, bubbling `pointerup`/`pointercancel`).
 */
export function enqueueTestSuite(runFn) {
  const prev =
    globalThis[SUITE_QUEUE_KEY] && typeof globalThis[SUITE_QUEUE_KEY].then === 'function'
      ? globalThis[SUITE_QUEUE_KEY]
      : Promise.resolve();
  const next = prev.catch(() => {}).then(() => runFn());
  globalThis[SUITE_QUEUE_KEY] = next;
  return next;
}
