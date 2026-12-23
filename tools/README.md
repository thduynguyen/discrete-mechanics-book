# Book authoring and build tools

The scripts in `tools/` generate, check and assemble the book at the
repository root. They are not part of the published pages listed in
`myst.yml`.

| File | What it does |
|---|---|
| `WRITING_GUIDE.md` | Style rules, chapter skeleton, running examples and formatting conventions. |
| `src/chapterNN_examples.py` | Source of the companion notebook of chapter NN, in percent format. |
| `src/fig_chapterNN.py`, `src/fig_partN.py` | Scripts that generate the SVG figures of chapter NN, or of a whole part from Part II on, in `figures/`. |
| `bookfig.py` | Small SVG figure helper and optional PNG preview generator. |
| `nb.py` | Builds a `.ipynb` from `tools/src/chapterNN_examples.py`, adds the Colab preamble, executes it and checks outputs. |
| `skeleton.py` | Prints the topic-sentence skeleton of a chapter and flags long or compound topic sentences. |
| `lint.py` | Checks a chapter without building the site: title line, KaTeX maths, dropdowns, links, figures, labels and numbered citations. |
| `assemble.py` | Regenerates `myst.yml`, `index.md`, `footer.md`, page numbering front matter, work-in-progress notices, Previous/Next footers and the `README.md` chapter list. |
| `check_site.py` | Checks every HTML page under `_build/html` for KaTeX errors and raw TeX leftovers. |
| `comments.py` | Lists public Hypothesis margin comments on the published book, page by page. |

All commands below are run from the repository root.

## Figures

```bash
python3 tools/src/fig_chapter01.py
python3 tools/src/fig_part4.py                # every figure of Part IV
python3 tools/src/fig_part4.py finger_grasp   # one figure, by function name
```

writes SVGs into `figures/` and, if `rsvg-convert` is available, writes PNG
previews into `tools/png/` (ignored by git). Figures that show simulation
results read `tools/src/fig_chapterNN.npz`, which the notebook of the chapter
writes and git ignores, so build that notebook first.

## Notebooks

Notebooks are generated: edit `tools/src/chapterNN_examples.py`, never the
`.ipynb` directly. With a Python environment containing `nbformat`,
`nbclient`, `ipykernel`, `jax`, `numpy`, `scipy` and `plotly`:

```bash
python3 tools/nb.py chapter01_examples
```

Each notebook asserts every numerical value quoted in its chapter.

## Checking a chapter

Install KaTeX once for `lint.py`:

```bash
npm install --prefix tools
```

Then run the skeleton checker and linter:

```bash
python3 tools/skeleton.py --flagged chapter01.md
python3 tools/lint.py chapter01.md
```

## Building the book locally

```bash
python3 tools/assemble.py
myst build --html
python3 tools/check_site.py
```

For live reload while editing, run `myst start`. If `myst` is not installed
globally, run it with `npx mystmd build --html` or
`pixi exec --spec nodejs --spec mystmd -- myst build --html`.

## Publishing to GitHub Pages

Pushing to `main` triggers `.github/workflows/deploy.yml`, which builds the
MyST site with `BASE_URL=/<repo-name>`, runs `tools/check_site.py`, and
deploys `_build/html` to GitHub Pages. Enable GitHub Pages in the
repository settings with **Source: GitHub Actions**.

## Readers' comments

The MyST plugin `plugins/hypothesis.mjs` loads the public
[Hypothesis](https://hypothes.is) annotation client on every page. To list
public comments from the terminal:

```bash
python3 tools/comments.py              # open comments
python3 tools/comments.py --all        # closed comments as well
python3 tools/comments.py chapter01    # one page
```

A comment is treated as closed when a reply starts with "done", "fixed" or
"resolved", or when the comment or a reply carries one of those words as a
tag. Setting `HYPOTHESIS_TOKEN` is optional for public reads.
