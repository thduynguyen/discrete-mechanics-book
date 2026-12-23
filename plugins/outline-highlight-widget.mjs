// Runs in the reader's browser: replaces MyST's buggy IntersectionObserver
// outline highlight with an accurate scroll-spy + immediate click highlight.

const TOP_OFFSET = 110; // px below viewport top (clears the sticky header)

function getItems() {
  const list = document.querySelector(".myst-outline-list");
  if (!list) return { list: null, items: [] };
  const items = [];
  list.querySelectorAll(".myst-outline-item").forEach((li) => {
    const link = li.querySelector(":scope > a[href^='#']");
    if (!link) return;
    const id = decodeURIComponent(link.getAttribute("href").slice(1));
    const heading = document.getElementById(id);
    if (heading) items.push({ li, id, heading });
  });
  return { list, items };
}

function applyHighlight(targetId) {
  const { list, items } = getItems();
  if (!list || items.length === 0) return;
  list.classList.add("myst-outline-managed");
  for (const { li, id } of items) {
    li.classList.toggle("myst-outline-item-selected", id === targetId);
  }
}

function computeActiveId() {
  const { items } = getItems();
  if (items.length === 0) return null;

  // Pick the last heading that has scrolled above TOP_OFFSET.
  let active = items[0].id;
  for (const { id, heading } of items) {
    if (heading.getBoundingClientRect().top <= TOP_OFFSET) {
      active = id;
    } else {
      break;
    }
  }
  return active;
}

function render({ el }) {
  const state = (window.__outlineHighlightState ||= {
    installed: false,
    manualId: null,
    clickUntil: 0,
    clickRestY: null,
    raf: 0,
    observer: null,
  });

  const sync = () => {
    state.raf = 0;
    if (state.manualId) {
      if (performance.now() >= state.clickUntil) {
        if (state.clickRestY === null) {
          state.clickRestY = window.scrollY;
        } else if (Math.abs(window.scrollY - state.clickRestY) > 8) {
          state.manualId = null;
          state.clickRestY = null;
        }
      }
    }
    applyHighlight(state.manualId ?? computeActiveId());
  };

  const scheduleSync = () => {
    if (!state.raf) {
      state.raf = window.requestAnimationFrame(sync);
    }
  };

  const clearManual = () => {
    if (state.manualId !== null) {
      state.manualId = null;
      state.clickRestY = null;
      scheduleSync();
    }
  };

  if (!state.installed) {
    state.installed = true;

    document.addEventListener(
      "click",
      (event) => {
        const link = event.target?.closest?.(".myst-outline-item > a[href^='#']");
        if (!link) return;
        const id = decodeURIComponent(link.getAttribute("href").slice(1));
        state.manualId = id;
        state.clickUntil = performance.now() + 900;
        state.clickRestY = null;
        applyHighlight(id);
      },
      true
    );

    window.addEventListener("scroll", scheduleSync, { passive: true });
    window.addEventListener("resize", scheduleSync, { passive: true });

    // Release click-lock as soon as the reader scrolls manually.
    window.addEventListener("wheel", clearManual, { passive: true });
    window.addEventListener("touchmove", clearManual, { passive: true });
    window.addEventListener("keydown", (event) => {
      if (
        ["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(
          event.key
        )
      ) {
        clearManual();
      }
    });

    // MyST populates/rebuilds .myst-outline-list asynchronously (500ms debounce).
    state.observer = new MutationObserver(() => scheduleSync());
    state.observer.observe(document.body, { childList: true, subtree: true });
  }

  state.manualId = null;
  state.clickRestY = null;
  scheduleSync();
  setTimeout(scheduleSync, 600);

  el.textContent = "";
}

export default { render };

