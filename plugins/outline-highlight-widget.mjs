// Runs in the reader's browser: highlights a clicked item in the right-hand
// Contents outline (.myst-outline-list) immediately and restores scroll-spy
// when the reader scrolls manually.

function clearManual() {
  document
    .querySelectorAll(".myst-outline-list.myst-outline-manual")
    .forEach((list) => list.classList.remove("myst-outline-manual"));
  document
    .querySelectorAll(".myst-outline-item.myst-outline-item-selected")
    .forEach((item) => item.classList.remove("myst-outline-item-selected"));
}

function render({ el }) {
  if (!window.__outlineHighlightInstalled) {
    window.__outlineHighlightInstalled = true;

    document.addEventListener(
      "click",
      (event) => {
        const link = event.target?.closest?.(".myst-outline-item > a");
        if (!link) return;
        const item = link.parentElement;
        const list = item?.closest?.(".myst-outline-list");
        if (!item || !list) return;

        clearManual();
        list.classList.add("myst-outline-manual");
        item.classList.add("myst-outline-item-selected");
      },
      true
    );

    const onUserScroll = () => clearManual();
    window.addEventListener("wheel", onUserScroll, { passive: true });
    window.addEventListener("touchmove", onUserScroll, { passive: true });
    window.addEventListener("keydown", (event) => {
      if (
        ["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(
          event.key
        )
      ) {
        clearManual();
      }
    });
  } else {
    clearManual();
  }

  el.textContent = "";
}

export default { render };
