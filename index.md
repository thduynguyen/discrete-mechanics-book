# Discrete Mechanics and Variational Integrators

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This book derives a rigid-body simulator from one statement, the discrete
variational principle. A time step is the stationarity condition of a
discrete action, with forces, joint impulses and contact impulses added
through the discrete Lagrange-d'Alembert principle.

Known integrators, constraint methods and contact models appear as special
cases of that statement. Every part of the book gives the general theory
first, then the special cases, then Python protocols that express the theory
in code, then examples.

Start with [Chapter 0](chapter00.md): it states the principle, lists its special
cases, maps the parts of the book, and explains how to leave margin comments.

0. [The discrete variational principle](chapter00.md). The discrete variational principle, the methods it contains as special cases, the parts of the book, and the mapping from mathematics to code.

## Part I: The variational principle in flat coordinates

Hamilton's principle and the Lagrange-d'Alembert principle, their discrete counterparts, and the classical symplectic integrators as special cases.

1. [Hamilton's principle and the Lagrange-d'Alembert principle](chapter01.md). The action, its variation, forces, and Noether's theorem from the boundary term. [Run the examples](chapter01_examples.ipynb).
2. [The discrete variational principle](chapter02.md). The discrete action, the forced discrete Euler-Lagrange equations, discrete momentum, discrete Noether's theorem and symplecticity.
3. [Newton's law and the Euler-Lagrange equations](chapter03.md). The continuous limit of the discrete principle, and why constraint forces drop out of the Euler-Lagrange equations.
4. [Integrators as choices of discrete Lagrangian](chapter04.md). Symplectic Euler, Störmer-Verlet, implicit midpoint and Newmark methods, each from one choice of discrete Lagrangian. [Run the examples](chapter04_examples.ipynb).
5. [The action as a factor graph](chapter05.md). The protocols Lagrangian, Quadrature, DiscreteLagrangian and DiscreteForce, and a time step solved by Newton's method. [Run the examples](chapter05_examples.ipynb).
6. [Pendulum and double pendulum](chapter06.md). Energy and momentum of the simple and double pendulum, compared with the Euler and Runge-Kutta methods. [Run the examples](chapter06_examples.ipynb).

## Appendices

- [Appendix A: Notation](appendix_a.md). Every symbol of the book, its meaning, and where it is first introduced.

## Companion code

The companion code is Python on JAX. Each part defines protocols for its
mathematical objects and runs them on physical systems in a notebook that
asserts every number quoted in the text. The notebooks open in Google Colab
from the badge at the top of each chapter.

The sources of the chapters, figures, code and tools are at
[`thduynguyen/discrete-mechanics-book`](https://github.com/thduynguyen/discrete-mechanics-book).

## Author and license

Copyright © 2026 Duy Ta. The text and figures are licensed under CC BY 4.0, and the
example code and tools are under the BSD 3-Clause license. See
[License and authorship](LICENSE.md).
