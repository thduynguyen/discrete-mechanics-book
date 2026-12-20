---
numbering:
  enumerator: A.%s
---
# Appendix A: Notation

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This appendix collects the shared mathematical symbols used across the book.
Every new chapter defines symbols where they first appear and registers
shared notation here so that no symbol is overloaded across chapters.

| Symbol | Meaning | First introduced |
|---|---|---|
| $Q$ | Configuration manifold of a mechanical system | Chapter 2 |
| $q, q_k$ | Configuration coordinate and its discrete sample at step $k$ | [Chapter 1](chapter01.md) |
| $\dot{q}, v$ | Generalized velocity | [Chapter 1](chapter01.md) |
| $p, p_k$ | Conjugate momentum and its discrete sample at step $k$ | [Chapter 1](chapter01.md) |
| $h$ | Time step size, $t_{k+1} - t_k$ | [Chapter 1](chapter01.md) |
| $T, V$ | Kinetic energy and potential energy | Chapter 2 |
| $L(q, \dot{q})$ | Continuous Lagrangian, $T - V$ | Chapter 2 |
| $H(q, p)$ | Hamiltonian (total mechanical energy for natural systems) | [Chapter 1](chapter01.md) |
| $\tilde{H}(q, p)$ | Modified Hamiltonian conserved by a symplectic integrator | [Chapter 1](chapter01.md) |
| $L_d(q_k, q_{k+1})$ | Discrete Lagrangian approximating $\int_{t_k}^{t_{k+1}} L(q, \dot{q})\,dt$ | Chapter 3 |
| $D_1 L_d, D_2 L_d$ | Partial derivatives of $L_d$ with respect to its first and second slots | Chapter 3 |
| $f_d^-, f_d^+$ | Left and right discrete generalized forces | Chapter 7 |
| $g(q)$ | Holonomic constraint function, $g(q) = 0$ | Chapter 10 |
| $\lambda_k$ | Discrete Lagrange multiplier at step $k$ | Chapter 10 |
| $R \in \mathrm{SO}(3)$ | Rigid-body rotation matrix | Chapter 11 |
| $\phi(q)$ | Unilateral signed-distance gap function, $\phi(q) \ge 0$ | Chapter 14 |

---

Previous: [Chapter 1: Why ordinary integrators drift](chapter01.md).
