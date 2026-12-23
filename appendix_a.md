---
numbering:
  enumerator: A.%s
---
# Appendix A: Notation

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

This appendix lists the symbols that several chapters share. Each chapter
defines a symbol where it first needs it, and the last column names this
place. The index $k$ marks the value at the time $t_k$. Section 4 lists the
letters that have a second meaning.

## 1. Motion and energy

Part I introduces the symbols of the variational principle:

| Symbol | Meaning | First introduced |
|---|---|---|
| $Q$ | configuration space of a mechanical system, a Lie group | [Chapter 0](chapter00.md) |
| $q, q_k$ | configuration, and its discrete sample at step $k$ | [Chapter 0](chapter00.md) |
| $h$ | time step size, $t_{k+1} - t_k$ | [Chapter 0](chapter00.md) |
| $\dot{q}, v$ | generalized velocity | [Chapter 1](chapter01.md) |
| $\delta q$ | virtual displacement, or variation of a path | [Chapter 1](chapter01.md) |
| $F_i, N_i$ | net applied force and net constraint force on particle $i$ | [Chapter 1](chapter01.md) |
| $T, V$ | kinetic energy and potential energy | [Chapter 1](chapter01.md) |
| $M(q)$ | mass matrix | [Chapter 1](chapter01.md) |
| $L(q, \dot{q})$ | Lagrangian, $T - V$ | [Chapter 1](chapter01.md) |
| $S[q]$ | action integral $\int_{t_0}^{t_1} L(q, \dot{q})\, dt$ | [Chapter 1](chapter01.md) |
| $f(q, \dot{q}, t)$ | generalized non-conservative force | [Chapter 1](chapter01.md) |
| $p, p_k$ | conjugate momentum $\partial L / \partial \dot{q}$, and its discrete sample | [Chapter 1](chapter01.md) |
| $E$ | mechanical energy, $p \cdot \dot{q} - L$ | [Chapter 1](chapter01.md) |
| $\Phi_s, \xi(q)$ | symmetry map and its infinitesimal generator | [Chapter 1](chapter01.md) |
| $L_d(q_k, q_{k+1})$ | discrete Lagrangian, which approximates the action over one step | [Chapter 0](chapter00.md) |
| $D_1 L_d, D_2 L_d$ | derivatives of $L_d$ with respect to its first and second argument | [Chapter 0](chapter00.md) |
| $f_d^-, f_d^+$ | discrete forces at the start and at the end of a step | [Chapter 3](chapter03.md) |
| $f_k$ | sum of the discrete forces at $q_k$ | [Chapter 0](chapter00.md) |
| $L_d^E$ | exact discrete Lagrangian, the action along the true motion | [Chapter 3](chapter03.md) |

## 2. Lie groups and rigid bodies

Part II replaces velocities, variations and momenta by vectors in the body
frame:

| Symbol | Meaning | First introduced |
|---|---|---|
| $\mathfrak{g}, \mathfrak{g}^*$ | Lie algebra of $Q$, whose elements have $d$ coordinates, and its dual space | [Chapter 8](chapter08.md) |
| $R, x$ | rotation from body axes to world axes, and position of the centre of mass | [Chapter 8](chapter08.md) |
| $\hat{\omega}$ | skew-symmetric matrix with $\hat{\omega}\, x = \omega \times x$ | [Chapter 8](chapter08.md) |
| $v = (\omega, \nu)$ | body velocity $q^{-1} \dot{q}$, with its angular part first | [Chapter 8](chapter08.md) |
| $\eta$ | variation $q^{-1} \delta q$ in the body frame | [Chapter 8](chapter08.md) |
| $\mathrm{Ad}_q, \mathrm{ad}_v$ | adjoint action of the group and of the Lie algebra | [Chapter 8](chapter08.md) |
| $\mathrm{Ad}_q^\top, \mathrm{ad}_v^\top$ | their transposes, which act on momenta and forces | [Chapter 8](chapter08.md) |
| $v^{\mathrm{w}}, p^{\mathrm{w}}$ | velocity and momentum in the world frame | [Chapter 8](chapter08.md) |
| $\Delta_k$ | change of the configuration in one step, $q_k^{-1} q_{k+1}$ | [Chapter 8](chapter08.md) |
| $\chi, e_3$ | centre of mass in body axes, and the upward direction | [Chapter 8](chapter08.md) |
| $\mathcal{I}$ | inertia matrix in body axes | [Chapter 8](chapter08.md) |
| $\zeta$ | fixed motion of the world, the generator of a symmetry | [Chapter 9](chapter09.md) |
| $\psi, \mathrm{d}\psi_w$ | retraction and its tangent matrix | [Chapter 10](chapter10.md) |
| $\exp, \mathrm{cay}$ | exponential map and Cayley map | Chapters 7 and 9 |
| $v_k$ | velocity of one step, $\tfrac{1}{h} \psi^{-1}(\Delta_k)$ | [Chapter 10](chapter10.md) |
| $\tau$ | torque in body axes | [Chapter 11](chapter11.md) |

## 3. Constraints and contact

Parts III to VI use one set of symbols for joints and contacts:

| Symbol | Meaning | First introduced |
|---|---|---|
| $\phi(q)$ | constraint function of a joint, $\phi(q) = 0$ | [Chapter 14](chapter14.md) |
| $\phi(q)$ | gap function of a contact, $\phi(q) \ge 0$ | [Chapter 19](chapter19.md) |
| $J(q), J_k$ | Jacobian of $\phi$, or of the relative velocity at the contacts | [Chapter 14](chapter14.md) |
| $\lambda, \lambda_k$ | Lagrange multipliers, and the impulses of one step | [Chapter 14](chapter14.md) |
| $W$ | Delassus operator $J M^{-1} J^\top$ | [Chapter 14](chapter14.md) |
| $Z$ | minus the derivative of the momentum balance of a step along $q_{k+1}$, close to $M / h$ | [Chapter 14](chapter14.md) |
| $\Gamma, k, d$ | compliance, and the stiffness and damping that it stands for | [Chapter 14](chapter14.md) |
| $b$ | offset of a soft constraint or of a contact | [Chapter 15](chapter15.md) |
| $r, \varphi(r), P(r)$ | joint coordinates, the poses that they determine, and the derivative of the poses | [Chapter 16](chapter16.md) |
| $w = (w_n, w_t)$ | relative velocity at a contact, with its normal part first | [Chapter 19](chapter19.md) |
| $\mu$ | friction coefficient | [Chapter 19](chapter19.md) |
| $e$ | coefficient of restitution | [Chapter 19](chapter19.md) |
| $K, K^*, K_\mu$ | cone of admissible impulses, its dual cone, and the friction cone | [Chapter 19](chapter19.md) |
| $\hat{w}$ | corrected velocity, which lies in the dual cone | [Chapter 19](chapter19.md) |
| $v^*$ | velocity of the step without contact impulses | [Chapter 20](chapter20.md) |
| $\beta$ | switch of the friction correction, 0 or 1 | [Chapter 20](chapter20.md) |
| $P_K$ | projection onto the cone $K$ | [Chapter 22](chapter22.md) |
| $A(q), c(q)$ | matrix of a velocity constraint, and the velocity of its support | [Chapter 28](chapter28.md) |

## 4. Letters with a second meaning

A few letters keep the names that the literature gives them, although another
chapter uses the letter differently:

| Symbol | Second meaning | Where |
|---|---|---|
| $A$ | Jacobian of the step map | [Chapter 3](chapter03.md) |
| $\omega(a, b), \Omega$ | symplectic form and its matrix | [Chapter 3](chapter03.md) |
| $\mu_k$ | multipliers that project the velocity | Chapters 13 and 14 |
| $e, r$ | increment and residual of a Newton iteration | Chapters 13 and 16 |
| $t$ | barrier parameter | Chapters 20, 21 and 23 |
| $S$ | change of the momentum per unit change of the step velocity | Chapters 22 and 24 |
| $\alpha, R, p, r$ | angle, radius, frequency and velocity ratio of a rocking block | [Chapter 24](chapter24.md) |
| $J$ | cost of a plan | [Chapter 26](chapter26.md) |
| $\tau$ | tension of a rod, temperature of a planner, time as a fraction of the step | Chapters 1, 25 and 26 |
| $\xi, \Phi_h$ | path of a step in the Lie algebra, and the map of one step | [Chapter 27](chapter27.md) |
| $\Omega$ | angular velocity of a turntable | [Chapter 28](chapter28.md) |
| $\alpha$ | fraction of a step before an impact | [Chapter 29](chapter29.md) |

---

Previous: [Chapter 29: Impact times as variables of the action](chapter29.md).
Next: [Appendix B: Formulas for SO(3) and SE(3)](appendix_b.md).
