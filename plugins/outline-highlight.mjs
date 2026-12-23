// MyST plugin: highlight the selected item in the right-hand Contents outline
// immediately on click, including headings already in view or near the bottom
// of the page where MyST's IntersectionObserver scroll-spy does not fire.
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WIDGET = fileURLToPath(
  new URL("./outline-highlight-widget.mjs", import.meta.url)
);

const outlineHighlightTransform = {
  name: "outline-highlight",
  stage: "document",
  plugin: () => (mdast, file) => {
    if (!mdast?.children || !file?.path) return mdast;
    const relative = path
      .relative(path.dirname(file.path), WIDGET)
      .replace(/\\/g, "/");
    mdast.children.push({
      type: "anywidget",
      esm: relative.startsWith(".") ? relative : `./${relative}`,
      model: {},
      id: randomUUID(),
    });
    return mdast;
  },
};

export default {
  name: "Outline highlight",
  transforms: [outlineHighlightTransform],
};
