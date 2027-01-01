/**
 * Photoshop-style workspace chrome & studio dock controller for AssetInk.
 *
 * Responsibilities:
 * 1. `Tab` canvas focus mode: hides/restores grouped UI chrome (topbar, left tool rail,
 *    right studio panels, studio dock icon strip, bottom status bar, and floating diagnostics HUD)
 *    while preserving pre-hide panel states, canvas pixels, zoom/pan, and undo history.
 * 2. `Shift+Tab` inspector toggle: hides/restores only the right studio inspector panels while
 *    keeping the top bar, left tool rail, and far-right studio icon strip visible.
 * 3. Studio Dock Tabs (`essentials` | `layers` | `ai` | `reference` | `storage`): keeps every
 *    extension mount slot alive in the DOM while switching which studio panels are displayed.
 */

export const STUDIO_TABS = Object.freeze({
  ESSENTIALS: 'essentials',
  LAYERS: 'layers',
  AI: 'ai',
  REFERENCE: 'reference',
  STORAGE: 'storage',
});

const STUDIO_TAB_LABELS = Object.freeze({
  [STUDIO_TABS.ESSENTIALS]: 'Paint & Palette',
  [STUDIO_TABS.LAYERS]: 'Layers',
  [STUDIO_TABS.AI]: 'AI Generate & Server',
  [STUDIO_TABS.REFERENCE]: 'Style Reference',
  [STUDIO_TABS.STORAGE]: 'Save & Export',
});

const VALID_TABS = new Set(Object.values(STUDIO_TABS));

export function createWorkspaceChrome({
  root = document,
  appEl = null,
  sidebarEl = null,
  studioDockEl = null,
  studioHeaderTitleEl = null,
  btnStudioCollapse = null,
  btnToggleChrome = null,
  btnRestoreUi = null,
  btnStatusTabHint = null,
  isSidebarOpen = () => true,
  setSidebarOpen = () => {},
  isDiagnosticsOpen = () => false,
  setDiagnosticsOpen = () => {},
  onViewportChange = () => {},
  tooltip = null,
  initialTab = STUDIO_TABS.ESSENTIALS,
} = {}) {
  const dockButtons =
    studioDockEl && typeof studioDockEl.querySelectorAll === 'function'
      ? Array.from(studioDockEl.querySelectorAll('.studio-dock-btn[data-studio-tab]'))
      : typeof root.querySelectorAll === 'function'
        ? Array.from(root.querySelectorAll('.studio-dock-btn[data-studio-tab]'))
        : [];

  let chromeHidden = false;
  let diagOpenBeforeHide = false;
  let activeStudioTab = VALID_TABS.has(initialTab) ? initialTab : STUDIO_TABS.ESSENTIALS;
  let destroyed = false;

  function syncDockUi() {
    const sidebarVisible = Boolean(isSidebarOpen()) && !chromeHidden;
    if (sidebarEl) {
      sidebarEl.setAttribute('data-studio-tab', activeStudioTab);
    }
    if (studioHeaderTitleEl) {
      studioHeaderTitleEl.textContent =
        STUDIO_TAB_LABELS[activeStudioTab] || STUDIO_TAB_LABELS[STUDIO_TABS.ESSENTIALS];
    }
    for (const btn of dockButtons) {
      const tab = btn.dataset ? btn.dataset.studioTab : btn.getAttribute('data-studio-tab');
      const isActive = tab === activeStudioTab && sidebarVisible;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', String(isActive));
    }
  }

  function syncChromeUi() {
    if (appEl) {
      appEl.classList.toggle('is-ui-hidden', chromeHidden);
    }
    if (btnToggleChrome) {
      btnToggleChrome.classList.toggle('is-active', chromeHidden);
      btnToggleChrome.setAttribute('aria-pressed', String(chromeHidden));
    }
    if (btnRestoreUi) {
      btnRestoreUi.classList.toggle('is-hidden', !chromeHidden);
      btnRestoreUi.setAttribute('aria-hidden', String(!chromeHidden));
    }
    syncDockUi();
  }

  function setChromeHidden(hidden, { reason = 'chrome-toggle', syncViewport = true } = {}) {
    if (destroyed) return chromeHidden;
    const next = Boolean(hidden);
    if (next === chromeHidden) {
      syncChromeUi();
      return chromeHidden;
    }

    chromeHidden = next;
    if (tooltip && typeof tooltip.hide === 'function') {
      tooltip.hide();
    }

    if (chromeHidden) {
      diagOpenBeforeHide = Boolean(isDiagnosticsOpen());
      if (diagOpenBeforeHide) {
        setDiagnosticsOpen(false);
      }
    } else if (diagOpenBeforeHide) {
      diagOpenBeforeHide = false;
      setDiagnosticsOpen(true);
    }

    syncChromeUi();

    if (syncViewport) {
      onViewportChange(reason);
    }
    return chromeHidden;
  }

  function toggleChromeHidden(opts = {}) {
    return setChromeHidden(!chromeHidden, opts);
  }

  function setStudioTab(tabName, { openSidebar = true, toggleIfSame = false, reason = 'studio-tab' } = {}) {
    if (destroyed || !VALID_TABS.has(tabName)) return activeStudioTab;

    if (chromeHidden) {
      setChromeHidden(false, { reason: 'studio-tab-restore', syncViewport: false });
    }

    const currentlyOpen = Boolean(isSidebarOpen());
    if (toggleIfSame && currentlyOpen && activeStudioTab === tabName) {
      setSidebarOpen(false, { reason });
      syncDockUi();
      return activeStudioTab;
    }

    activeStudioTab = tabName;
    if (openSidebar && !currentlyOpen) {
      setSidebarOpen(true, { reason });
    }
    if (sidebarEl && typeof sidebarEl.scrollTop === 'number') {
      sidebarEl.scrollTop = 0;
    }
    syncDockUi();
    return activeStudioTab;
  }

  function handleShiftTabToggle() {
    if (destroyed) return;
    if (tooltip && typeof tooltip.hide === 'function') {
      tooltip.hide();
    }
    if (chromeHidden) {
      setChromeHidden(false, { reason: 'shift-tab-restore', syncViewport: true });
      return;
    }
    setSidebarOpen(!isSidebarOpen(), { reason: 'shift-tab-toggle' });
    syncDockUi();
  }

  // Wire buttons
  const dockHandlers = [];
  for (const btn of dockButtons) {
    const onClick = () => {
      const tab = btn.dataset ? btn.dataset.studioTab : btn.getAttribute('data-studio-tab');
      setStudioTab(tab, { openSidebar: true, toggleIfSame: true, reason: 'studio-dock-click' });
    };
    btn.addEventListener('click', onClick);
    dockHandlers.push({ btn, onClick });
  }

  const onToggleChromeClick = () => {
    toggleChromeHidden({ reason: 'chrome-button' });
  };
  const onRestoreClick = () => {
    setChromeHidden(false, { reason: 'restore-button' });
  };
  const onStudioCollapseClick = () => {
    setSidebarOpen(false, { reason: 'studio-collapse-button' });
    syncDockUi();
  };

  if (btnToggleChrome) {
    btnToggleChrome.addEventListener('click', onToggleChromeClick);
  }
  if (btnRestoreUi) {
    btnRestoreUi.addEventListener('click', onRestoreClick);
  }
  if (btnStatusTabHint) {
    btnStatusTabHint.addEventListener('click', onToggleChromeClick);
  }
  if (btnStudioCollapse) {
    btnStudioCollapse.addEventListener('click', onStudioCollapseClick);
  }

  syncChromeUi();

  return {
    setChromeHidden,
    toggleChromeHidden,
    isChromeHidden: () => chromeHidden,
    setStudioTab,
    getStudioTab: () => activeStudioTab,
    handleShiftTabToggle,
    syncDockUi,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const { btn, onClick } of dockHandlers) {
        btn.removeEventListener('click', onClick);
      }
      if (btnToggleChrome) {
        btnToggleChrome.removeEventListener('click', onToggleChromeClick);
      }
      if (btnRestoreUi) {
        btnRestoreUi.removeEventListener('click', onRestoreClick);
      }
      if (btnStatusTabHint) {
        btnStatusTabHint.removeEventListener('click', onToggleChromeClick);
      }
      if (btnStudioCollapse) {
        btnStudioCollapse.removeEventListener('click', onStudioCollapseClick);
      }
    },
  };
}
