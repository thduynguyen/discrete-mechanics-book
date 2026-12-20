// Runs in the reader's browser: loads the Hypothesis annotation client
// (https://hypothes.is) once per visit, so that readers can comment in the
// margin of the book on the public layer. The plugin hypothesis.mjs puts this
// widget at the end of every page.

function render({ el }) {
  const scriptId = "hypothesis-embed";
  if (!document.getElementById(scriptId)) {
    window.hypothesisConfig = () => ({
      openSidebar: false,
    });
    const script = document.createElement("script");
    script.id = scriptId;
    script.src = "https://hypothes.is/embed.js";
    script.async = true;
    document.head.appendChild(script);
  }
  // The widget itself shows nothing.
  el.textContent = "";
}

export default { render };
