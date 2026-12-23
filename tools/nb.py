"""Build and execute a companion notebook of the book.

Usage, from the repository root, with a Python that has nbformat, nbclient,
ipykernel, jax, numpy and plotly:

    python3 tools/nb.py chapter01_examples

The source is tools/src/chapter01_examples.py in "percent" format:

    # %% [markdown]
    # # Chapter 1 examples: why ordinary integrators drift
    #
    # One or two sentences saying what the notebook runs, with a link to the
    # chapter: [Chapter 1](https://thduynguyen.github.io/discrete-mechanics-book/chapter01).

    # %%
    import numpy as np

    # %% [markdown]
    # ## The harmonic oscillator (Section 2)

    # %%
    ...code...

The first cell must be the markdown title cell and the second the imports.
This script inserts the standard preamble between them (copyright cell and
Colab install cell tagged remove-cell, Colab badge), executes the notebook,
writes it to the book root, and prints every text output and error so the
numbers can be checked.
"""
import os
import re
import sys

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.dirname(HERE) + "/"
REPO, BRANCH = "thduynguyen/discrete-mechanics-book", "main"

COPYRIGHT = """Copyright (c) 2026 Duy Ta
Licensed under the BSD 3-Clause License. See LICENSE.md for details."""

INSTALL_DEPS = """try:
    import google.colab
    # Install the companion package of the book and the plotting library.
    %pip install --quiet plotly "git+https://github.com/thduynguyen/discrete-mechanics-book"
    # Some cells save the data of a figure of the book in this folder.
    %mkdir -p tools/src
except ImportError:
    pass  # Not running on Colab, do nothing"""


def badge(name):
    url = f"https://colab.research.google.com/github/{REPO}/blob/{BRANCH}/{name}"
    return (f'<a href="{url}" target="_parent"><img '
            'src="https://colab.research.google.com/assets/colab-badge.svg" '
            'alt="Open In Colab"/></a>')


def parse(source):
    """Split percent-format source into (kind, text) cells."""
    cells, kind, lines = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(lines).strip("\n")
        if kind == "markdown":
            text = "\n".join(re.sub(r"^# ?", "", line)
                             for line in text.split("\n"))
        if text.strip():
            cells.append((kind, text))

    for line in source.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        else:
            lines.append(line)
    flush()
    return cells


def join_streams(outputs):
    """Merge consecutive pieces of one output stream."""
    joined = []
    for output in outputs:
        if (joined and output.output_type == "stream"
                and joined[-1].output_type == "stream"
                and joined[-1].name == output.name):
            joined[-1]["text"] += output.text
        else:
            joined.append(output)
    return joined


def build(stem):
    source = open(f"{HERE}/src/{stem}.py").read()
    cells = parse(source)
    assert cells[0][0] == "markdown" and cells[0][1].startswith("# "), \
        "the first cell must be the markdown title cell"
    assert cells[1][0] == "code", "the second cell must be the imports"
    name = stem + ".ipynb"
    copyright_cell = new_markdown_cell(COPYRIGHT)
    copyright_cell.metadata["tags"] = ["remove-cell"]
    install = new_code_cell(INSTALL_DEPS)
    install.metadata["tags"] = ["remove-cell"]
    body = [new_markdown_cell(text) if kind == "markdown"
            else new_code_cell(text) for kind, text in cells]
    notebook = new_notebook(cells=[
        body[0], copyright_cell, new_markdown_cell(badge(name)), install,
        *body[1:]])
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata["language_info"] = {"name": "python"}
    for i, cell in enumerate(notebook.cells):
        cell["id"] = f"{name[:9]}-cell-{i:03d}"

    failed = False
    try:
        NotebookClient(notebook, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": DOC}}).execute()
    except Exception as error:  # report below, with the outputs so far
        failed = True
        print("EXECUTION FAILED:", str(error)[-1500:])
    # Drop execution timestamps and join the pieces in which the kernel sends
    # printed text, so that rebuilding does not change the file.
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
        if cell.cell_type == "code":
            cell["outputs"] = join_streams(cell["outputs"])
    nbformat.write(notebook, DOC + name)
    print("=====", name, len(notebook.cells), "cells")
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                print(output.text.rstrip())
            elif output.output_type == "error":
                failed = True
                print("ERROR", output.ename, output.evalue)
            elif "text/plain" in output.get("data", {}) and \
                    len(output["data"]) == 1:
                print(output["data"]["text/plain"])
            else:
                print(f"[{output.output_type}: "
                      f"{', '.join(output.get('data', {}).keys())}]")
    return failed


if __name__ == "__main__":
    results = [build(stem.replace(".py", "").replace(".ipynb", ""))
               for stem in sys.argv[1:]]
    sys.exit(1 if any(results) else 0)
