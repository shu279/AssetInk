/**
 * Studio dock tab controller for AssetInk.
 *
 * Responsibilities:
 * - Studio Dock Tabs (`essentials` | `layers` | `ai` | `reference` | `export`): keeps every
 *   extension mount slot alive in the DOM while switching which studio panels are displayed.
 * - A second click on the active tab hides the panel at every width. The right-edge tab dock stays in place.
 */

export const STUDIO_TABS = Object.freeze({
  ESSENTIALS: 'essentials',
  LAYERS: 'layers',
  AI: 'ai',
  REFERENCE: 'reference',
  EXPORT: 'export',
});

const STUDIO_TAB_LABELS = Object.freeze({
  [STUDIO_TABS.ESSENTIALS]: 'Palette',
  [STUDIO_TABS.LAYERS]: 'Layers',
  [STUDIO_TABS.AI]: 'Server',
  [STUDIO_TABS.REFERENCE]: 'Global Prompt',
  [STUDIO_TABS.EXPORT]: 'Export',
});

const VALID_TABS = new Set(Object.values(STUDIO_TABS));

export function createWorkspaceChrome({
  root = document,
  sidebarEl = null,
  studioDockEl = null,
  studioHeaderTitleEl = null,
  isSidebarOpen = () => true,
  setSidebarOpen = () => {},
  initialTab = STUDIO_TABS.ESSENTIALS,
} = {}) {
  const dockButtons =
    studioDockEl && typeof studioDockEl.querySelectorAll === 'function'
      ? Array.from(studioDockEl.querySelectorAll('.studio-dock-btn[data-studio-tab]'))
      : typeof root.querySelectorAll === 'function'
        ? Array.from(root.querySelectorAll('.studio-dock-btn[data-studio-tab]'))
        : [];

  let activeStudioTab = VALID_TABS.has(initialTab) ? initialTab : STUDIO_TABS.ESSENTIALS;
  let destroyed = false;

  function syncDockUi() {
    const sidebarVisible = Boolean(isSidebarOpen());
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

  function setStudioTab(tabName, { openSidebar = true, toggleIfSame = false, reason = 'studio-tab' } = {}) {
    if (destroyed || !VALID_TABS.has(tabName)) return activeStudioTab;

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

  const dockHandlers = [];
  for (const btn of dockButtons) {
    const onClick = () => {
      const tab = btn.dataset ? btn.dataset.studioTab : btn.getAttribute('data-studio-tab');
      setStudioTab(tab, {
        openSidebar: true,
        toggleIfSame: true,
        reason: 'studio-dock-click',
      });
    };
    btn.addEventListener('click', onClick);
    dockHandlers.push({ btn, onClick });
  }

  syncDockUi();

  return {
    setStudioTab,
    getStudioTab: () => activeStudioTab,
    syncDockUi,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const { btn, onClick } of dockHandlers) {
        btn.removeEventListener('click', onClick);
      }
    },
  };
}
