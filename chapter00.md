---
numbering:
  enumerator: 0.%s
---
# Chapter 0: Introduction

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This book shows how to build physics simulators from discrete mechanics and
variational integrators. Standard ODE solvers discretize the continuous
equations of motion directly, which breaks the geometric invariants of
mechanics over long horizons. Discretizing Hamilton's action principle
instead produces time-stepping maps that preserve momentum exactly, keep
energy error bounded, and extend naturally to Lie groups, constraints,
contact, and differentiation. This chapter outlines the book's scope, maps
its five parts, introduces the running physical examples, and explains how
readers can leave margin comments.

## 1. Why build simulators from variational principles

*Mechanical systems obey conservation laws that ordinary time steppers break
at every step.*

A robotics or physics simulator advances a mechanical state thousands of
times per second. When a solver adds or removes artificial energy at every
step, trajectories drift away from physical reality, control policies exploit
numerical artifacts, and contact constraints destabilize.

Variational integrators attack the root cause of that drift. Rather than
approximating Newton's or Lagrange's differential equations after taking
variations, a variational integrator defines a discrete action sum directly
on a sequence of configurations and sets its variation to zero. The
resulting discrete Euler-Lagrange equations inherit discrete versions of
symplecticity and Noether's theorem automatically.

## 2. Map of the book

*Five parts take the reader from a single oscillator to a differentiable
rigid-body contact simulator.*

**Part I: Foundations of Discrete Mechanics (Chapters 1 to 5).** Part I derives
discrete mechanics from Hamilton's action principle. Starting from energy drift
on a harmonic oscillator in [Chapter 1](chapter01.md), it reviews continuous
Lagrangian mechanics, constructs the discrete Lagrangian and discrete
Euler-Lagrange equations, proves symplecticity and discrete Noether's theorem,
and connects configuration-level updates to Hamiltonian form.

**Part II: Higher-Order and Forced Systems (Chapters 6 to 9).** Part II extends
variational integrators to higher accuracy and non-conservative forces. It
builds quadrature and Galerkin schemes, incorporates damping and control inputs
via the discrete Lagrange-d'Alembert principle, and treats variable time steps
and stiff multirate dynamics.

**Part III: Geometry, Rigid Bodies, and Constraints (Chapters 10 to 13).**
Part III moves off flat Euclidean spaces. It handles holonomic constraints
with discrete Lagrange multipliers, builds Lie-group variational integrators
directly on $\mathrm{SO}(3)$ and $\mathrm{SE}(3)$, compares maximal and
minimal multibody coordinates, and formulates nonholonomic constraints.

**Part IV: Contact, Impact, and Friction (Chapters 14 to 17).** Part IV adds
unilateral contact and friction to variational simulation. It covers impact
integrators, complementarity formulations for multi-contact scenes, and maximum
dissipation models for Coulomb friction, culminating in a complete rigid-body
contact simulator.

**Part V: Control, Estimation, and Differentiable Simulation (Chapters 18
to 20).** Part V turns the variational simulator into an optimization tool. It
differentiates through variational steps via the implicit function theorem,
formulates direct trajectory optimization with discrete mechanics, and applies
the simulator to system identification and robotics case studies.

## 3. Running examples and companion notebooks

*Five physical systems recur across the book so that every integrator can be
tested and compared directly.*

Each chapter derives new machinery on a concrete example before stating the
general theory. Part I uses the unit harmonic oscillator and the nonlinear
simple pendulum. Parts II through IV add the planar double pendulum, the
three-dimensional rigid body, and a bouncing and sliding block with contact
and friction.

Every chapter pairs with an executable Jupyter notebook whose assertions
verify every numerical claim in the prose. Each notebook opens directly in
Google Colab from the badge at the top of its chapter and depends only on
`numpy`, `scipy`, and `plotly`.

## 4. Reading paths

*Readers can enter at different points depending on their background.*

- **Newcomers to analytical mechanics** should start at
  [Chapter 1](chapter01.md) and read Part I in order.
- **Readers familiar with Lagrangian mechanics** can skim Chapter 2 and go
  from [Chapter 1](chapter01.md) straight to discrete Lagrangians in
  Chapter 3.
- **Robotics engineers building simulators** can follow Part I, then focus
  on Lie-group rigid bodies (Chapter 11), contact and friction (Part IV),
  and differentiable simulation (Chapter 18).

All shared symbols are collected in [Appendix A](appendix_a.md).

## 5. Leaving comments in the margin

*Every page of the online book supports public margin annotations through
Hypothesis.*

Select any passage on a web page and click **Annotate** in the
[Hypothesis](https://hypothes.is) popup to leave a comment. Use margin
annotations to flag a typo, question a derivation step, or suggest an
improvement. Comments appear on the public layer so other readers can see
and join the discussion. You can also open an issue or pull request in the
repository on GitHub.

---

Next: [Chapter 1: Why ordinary integrators drift](chapter01.md).
