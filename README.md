# Discrete Mechanics and Variational Integrators

An open textbook that derives a rigid-body simulator from one discrete
variational principle. Variational integrators, Lie group rigid-body
dynamics, joint constraints and contact models appear as special cases, and
each mathematical object is realized as a Python protocol in JAX.

## Read online

The book is published on GitHub Pages at
**https://thduynguyen.github.io/discrete-mechanics-book/**, where equations,
figures, interactive notebook outputs and collapsible proofs are typeset
with [MyST Markdown](https://mystmd.org). Readers can leave public margin
comments on any page with [Hypothesis](https://hypothes.is).

## Contents

<!-- chapters:begin -->
- 0. [The discrete variational principle](chapter00.md)

**Part I: The variational principle in flat coordinates**

- 1. [Hamilton's principle and the Lagrange-d'Alembert principle](chapter01.md) ([notebook](chapter01_examples.ipynb))
- 2. [The discrete variational principle](chapter02.md)
- 3. [Newton's law and the Euler-Lagrange equations](chapter03.md)
- 4. [Integrators as choices of discrete Lagrangian](chapter04.md) ([notebook](chapter04_examples.ipynb))
- 5. [The action as a factor graph](chapter05.md) ([notebook](chapter05_examples.ipynb))
- 6. [Pendulum and double pendulum](chapter06.md) ([notebook](chapter06_examples.ipynb))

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
