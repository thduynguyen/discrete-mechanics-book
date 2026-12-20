# Discrete Mechanics and Variational Integrators

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This book builds physics simulators from discrete mechanics and variational
integrators. Instead of discretizing Newton's or Lagrange's equations of
motion directly, a variational integrator discretizes Hamilton's action
principle and derives the time-stepping map from stationarity of the discrete
action.

That shift yields simulators that preserve momentum exactly, keep energy
error bounded over long horizons, respect Lie-group geometry such as
rotations and rigid-body poses, and handle constraints, impacts, and
differentiation cleanly.

Start with the [introduction](chapter00.md): it motivates the variational
approach, maps out the chapters, introduces the running examples, and
explains how to leave margin comments.

0. [Introduction](chapter00.md). Why discrete mechanics matters for simulation, how the book is organized, the running examples, and how to read and comment.

## Part I: Foundations of Discrete Mechanics

Why standard ODE solvers drift in energy, how Hamilton's principle discretizes directly into the discrete Euler-Lagrange equations, and why variational integrators preserve symplectic structure and momentum.

1. [Why ordinary integrators drift](chapter01.md). How explicit and implicit Euler distort energy and phase-space volume on the harmonic oscillator and pendulum, and why Störmer-Verlet avoids long-term drift. [Run the examples](chapter01_examples.ipynb).

## Appendices

- [Appendix A: Notation](appendix_a.md). Every symbol of the book, its meaning, and where it is first introduced.

## Running the examples

Each chapter has a companion notebook with the code of its examples,
executed, with every number quoted in the chapter checked by an assertion.
The notebooks open in Google Colab from the badge at the top of each
chapter and require only `numpy`, `scipy`, and `plotly`.

The sources of the chapters, figures, notebooks, and tools are at
[`thduynguyen/discrete-mechanics-book`](https://github.com/thduynguyen/discrete-mechanics-book).

## Author and license

Copyright © 2026 Duy Ta. The text and figures are licensed under CC BY 4.0, and the
example code and tools are under the BSD 3-Clause license. See
[License and authorship](LICENSE.md).
