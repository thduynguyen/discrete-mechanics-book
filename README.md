# Discrete Mechanics and Variational Integrators

An open textbook on physics simulation built from discrete mechanics and
variational integrators: symplectic updates, momentum preservation,
Lie-group rigid-body dynamics, constraints, contact and friction, and
differentiable simulation.

## Read online

The book is published on GitHub Pages at
**https://thduynguyen.github.io/discrete-mechanics-book/**, where equations,
figures, interactive notebook outputs and collapsible proofs are typeset
with [MyST Markdown](https://mystmd.org). Readers can leave public margin
comments on any page with [Hypothesis](https://hypothes.is).

## Contents

<!-- chapters:begin -->
- 0. [Introduction](chapter00.md)

**Part I: Foundations of Discrete Mechanics**

- 1. [Why ordinary integrators drift](chapter01.md) ([notebook](chapter01_examples.ipynb))

**Appendices**

- [Notation](appendix_a.md)
<!-- chapters:end -->

## Build locally

```bash
python3 tools/assemble.py
myst build --html
python3 tools/check_site.py
```

For live editing, run `myst start`. See [`tools/README.md`](tools/README.md)
for notebook execution, KaTeX linting, figure generation and comment tools.

## Deployment

Pushing to `main` automatically builds and publishes the book to GitHub
Pages via [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml).
In the GitHub repository settings, set **Pages → Build and deployment →
Source** to **GitHub Actions**.

## License

Text and figures are licensed under CC BY 4.0; example code and build tools
are under the BSD 3-Clause License. See [`LICENSE.md`](LICENSE.md).
