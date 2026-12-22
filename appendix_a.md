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
| $Q$ | Configuration space of a mechanical system, a Lie group | [Chapter 0](chapter00.md) |
| $q, q_k$ | Configuration and its discrete sample at step $k$ | [Chapter 0](chapter00.md) |
| $h$ | Time step size, $t_{k+1} - t_k$ | [Chapter 0](chapter00.md) |
| $\dot{q}, v$ | Generalized velocity | [Chapter 1](chapter01.md) |
| $\delta q$ | Virtual displacement or path variation | [Chapter 1](chapter01.md) |
| $F_i, N_i$ | Net applied force and net constraint force on particle $i$ | [Chapter 1](chapter01.md) |
| $T, V$ | Kinetic energy and potential energy | [Chapter 1](chapter01.md) |
| $L(q, \dot{q})$ | Continuous Lagrangian, $T - V$ | [Chapter 1](chapter01.md) |
| $S[q]$ | Action integral $\int_{t_0}^{t_1} L(q, \dot{q})\, dt$ | [Chapter 1](chapter01.md) |
| $f(q, \dot{q}, t)$ | Generalized non-conservative force | [Chapter 1](chapter01.md) |
| $L_d(q_k, q_{k+1})$ | Discrete Lagrangian approximating $\int_{t_k}^{t_{k+1}} L(q, \dot{q})\,dt$ | [Chapter 0](chapter00.md) |
| $D_1 L_d, D_2 L_d$ | Derivatives of $L_d$ with respect to its first and second argument | [Chapter 0](chapter00.md) |
| $f_d^-, f_d^+$ | Left and right discrete forces | [Chapter 2](chapter02.md) |
| $f_k$ | Total discrete force at step $k$ | [Chapter 0](chapter00.md) |
| $p, p_k$ | Conjugate momentum $\frac{\partial L}{\partial \dot{q}}$ and its discrete sample at step $k$ | [Chapter 1](chapter01.md) |
| $\Phi_s, \xi(q)$ | Symmetry map and its infinitesimal generator | [Chapter 1](chapter01.md) |
| $E$ | Mechanical energy, $p \cdot \dot{q} - L$ | [Chapter 1](chapter01.md) |
| $H(q, p)$ | Hamiltonian (total mechanical energy for natural systems) | [Chapter 2](chapter02.md) |
| $\tilde{H}(q, p)$ | Modified Hamiltonian conserved by a symplectic integrator | [Chapter 2](chapter02.md) |
| $R \in \mathrm{SO}(3)$ | Rigid-body rotation matrix | Chapter 7 |
| $\lambda_k$ | Joint and contact impulses at step $k$ | [Chapter 0](chapter00.md) |
| $J_k$ | Jacobian of the constraint and gap functions at step $k$ | [Chapter 0](chapter00.md) |
| $K, K^*$ | Cone of admissible impulses and its dual cone | [Chapter 0](chapter00.md) |
| $w_k$ | Residual that a constraint or contact law pairs with the impulse | [Chapter 0](chapter00.md) |
| $g(q)$ | Holonomic constraint function, $g(q) = 0$ | Chapter 13 |
| $\phi(q)$ | Signed-distance gap function of a contact, $\phi(q) \ge 0$ | Chapter 18 |

---

Previous: [Chapter 6: Pendulum and double pendulum](chapter06.md).
