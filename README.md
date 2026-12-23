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

**Part II: Symmetry and Lie groups**

- 7. [Velocity and momentum on a Lie group](chapter07.md) ([notebook](chapter07_examples.ipynb))
- 8. [The Euler-Poincaré equations](chapter08.md) ([notebook](chapter08_examples.ipynb))
- 9. [Variational integrators on a Lie group](chapter09.md) ([notebook](chapter09_examples.ipynb))
- 10. [Rigid-body equations and integrators as special cases](chapter10.md) ([notebook](chapter10_examples.ipynb))
- 11. [Lie groups and retractions in code](chapter11.md) ([notebook](chapter11_examples.ipynb))
- 12. [A tumbling block and a body with thrust](chapter12.md) ([notebook](chapter12_examples.ipynb))

**Part III: Constraints**

- 13. [Constraints and Lagrange multipliers](chapter13.md) ([notebook](chapter13_examples.ipynb))
- 14. [Constraint methods and joints as special cases](chapter14.md) ([notebook](chapter14_examples.ipynb))
- 15. [Minimal coordinates and the null-space method](chapter15.md) ([notebook](chapter15_examples.ipynb))
- 16. [Constraints and joints in code](chapter16.md) ([notebook](chapter16_examples.ipynb))
- 17. [A double pendulum with hinges, a robot arm and a linkage](chapter17.md) ([notebook](chapter17_examples.ipynb))

**Part IV: Contact**

- 18. [Contact, impulses and Coulomb friction](chapter18.md) ([notebook](chapter18_examples.ipynb))
- 19. [The contact problem of one time step](chapter19.md) ([notebook](chapter19_examples.ipynb))
- 20. [Contact models as special cases](chapter20.md) ([notebook](chapter20_examples.ipynb))
- 21. [Solvers for the contact problem](chapter21.md) ([notebook](chapter21_examples.ipynb))
- 22. [Contact in code](chapter22.md) ([notebook](chapter22_examples.ipynb))
- 23. [A falling block, a rocking block and a two-finger grasp](chapter23.md) ([notebook](chapter23_examples.ipynb))

**Part V: Batched simulation**

- 24. [Many simulations at once](chapter24.md) ([notebook](chapter24_examples.ipynb))
- 25. [Turning a cube in the hand](chapter25.md) ([notebook](chapter25_examples.ipynb))

**Part VI: Extensions**

- 26. [Integrators of higher order](chapter26.md) ([notebook](chapter26_examples.ipynb))
- 27. [Rolling without slipping](chapter27.md) ([notebook](chapter27_examples.ipynb))
- 28. [Impact times as variables of the action](chapter28.md) ([notebook](chapter28_examples.ipynb))

**Appendices**

- [Notation](appendix_a.md)
- [Formulas for SO(3) and SE(3)](appendix_b.md)
- [Protocols and classes of the code](appendix_c.md)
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
