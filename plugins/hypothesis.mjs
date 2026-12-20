// MyST plugin: readers' comments with Hypothesis (https://hypothes.is).
//
// A transform that appends one invisible widget to every page of the site.
// The widget, hypothesis-widget.mjs, loads the Hypothesis client in the
// reader's browser. Modelled on the hypothesis plugin of
// https://github.com/jupyter-book/myst-plugins.
import { randomUUID } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

const WIDGET = fileURLToPath(
  new URL("./hypothesis-widget.mjs", import.meta.url)
);

const hypothesisTransform = {
  name: "hypothesis",
  stage: "document",
  plugin: () => (mdast, file) => {
    if (!mdast?.children || !file?.path) return mdast;
    // MyST resolves the widget relative to the page that uses it.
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
  name: "Hypothesis comments",
  transforms: [hypothesisTransform],
};
