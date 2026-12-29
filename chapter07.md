---
numbering:
  enumerator: 7.%s
---
# Chapter 7: Pendulum and double pendulum

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The conservation theorems of [Chapter 3](chapter03.md) and quadrature
rules of [Chapter 5](chapter05.md) must appear in the simulator output of
[Chapter 6](chapter06.md). Without quantitative tests against standard
ODE solvers, those theoretical guarantees remain unchecked.

This chapter runs the `dmech` simulator on the simple pendulum and the
planar double pendulum. It compares the variational integrators of Chapter
4 against explicit Euler and fourth-order Runge-Kutta on energy stability,
phase-space area, and symmetry momentum, then tests joint damping, motor
torque, and practical failure modes. The chapter assumes Chapters 2, 4 and
5, and the companion notebook
[chapter07_examples.ipynb](chapter07_examples.ipynb) asserts every number
quoted here.

## 1. Systems and parameters

A fair comparison requires identical physical models, initial states and
diagnostics across every integrator. This section fixes the parameters of
both benchmark systems, defines the two non-symplectic ODE baselines, and
states how continuous energy is evaluated from discrete states.

Both systems use the `dmech` classes of Chapter 6 with their default SI
parameters:

| System | Class | Coordinates | Parameters |
|---|---|---|---|
| Pendulum | `Pendulum` | Angle $\theta$ from the downward vertical | $m = 1$, $\ell = 1$, $g = 9.81$ |
| Double pendulum | `DoublePendulum` | Joint angles $q = (q^1, q^2)$ | $m_1 = m_2 = 1$, $\ell_1 = \ell_2 = 1$, $g = 9.81$ |

The second joint angle $q^2$ is measured relative to the first rod.

Two non-symplectic integrators that discretize the Euler-Lagrange
equations directly serve as baselines. Both advance configuration and
velocity using the acceleration defined by [](#chapter01-eq-lagrange-vec), obtained
from the Lagrangian by automatic differentiation. Explicit Euler has order
one, whereas classical Runge-Kutta has order four and evaluates the
acceleration four times per step. Neither method is symplectic.

Every experiment measures energy with the continuous formula
[](#chapter02-eq-energy). For a variational integrator, the simulator
recovers the velocity at step $k$ from the discrete momentum via
$\dot{q}_k = M(q_k)^{-1} p_k$.

## 2. Energy of the pendulum

Backward error analysis in Chapter 3 predicts that a symplectic step keeps
energy error bounded over long runs while non-symplectic methods drift.
Here we test that prediction on 20,000 steps of the simple pendulum and
compare the first half of the run against the second.

All three variational integrators maintain the exact same energy error
bound across both halves of a 375-period run, whereas fourth-order
Runge-Kutta drifts linearly. The pendulum starts from rest at
$\theta_0 = 2$ with energy $E_0 = 4.0824$ and advances for 20,000 steps of
$h = 0.05$:

| Integrator | Order | First half | Second half |
|---|---|---|---|
| `Midpoint` | 2 | 0.0201 | 0.0201 |
| `Trapezoid` (Störmer-Verlet) | 2 | 0.0651 | 0.0651 |
| `LeftRectangle` (symplectic Euler) | 1 | 0.938 | 0.938 |
| Runge-Kutta, order 4 | 4 | 0.0147 | 0.0295 |

Under `Midpoint`, `Trapezoid` and `LeftRectangle`, the energy oscillates
within each swing and returns without accumulating error, matching
backward error analysis [\[1\]](#ch07-hairer2006).

By contrast, the non-symplectic baselines accumulate energy error from the
very first step. Runge-Kutta loses energy at a steady rate: its error
doubles from $-0.0147$ after 10,000 steps to $-0.0295$ after 20,000 steps,
surrendering its short-term accuracy advantage to the second-order
midpoint rule after about 14,000 steps. Explicit Euler diverges far
faster: after just 200 steps, its energy reaches 26.87, or 6.58 times the
initial energy.

## 3. Phase-space area

Section 2 observed bounded energy under variational steps and steady
energy loss under Runge-Kutta, which Chapter 3 attributed to whether the
step preserves phase-space area. To verify that geometric mechanism
directly, we differentiate a single pendulum step with `jax.jacfwd` and
inspect its Jacobian determinant.

Every variational integrator preserves phase-space area to machine
precision, whereas both baselines shrink it on every step. Evaluating the
Jacobian of one step at $(\theta, p) = (2, 0.3)$ yields a determinant
within $10^{-13}$ of 1 for `LeftRectangle`, `Midpoint` and `Trapezoid`, as
[](#chapter04-eq-symplectic) guarantees for $n = 1$.

Both non-symplectic baselines contract phase-space area systematically.
The Jacobian determinant of one explicit Euler step is $1 - 0.0102$, and
the determinant of one Runge-Kutta step is $1 - 2.76 \times 10^{-9}$.
Repeatedly shrinking every set of initial states in phase space is the
geometric signature of the energy drift measured in Section 2.

## 4. Momentum of the double pendulum without gravity

Chapter 3 proved that a variational integrator conserves the momentum of
any symmetry of $L_d$ exactly, independent of the time step $h$. This
section removes gravity from the double pendulum to create a rotational
symmetry and tests whether `Midpoint` conserves the resulting angular
momentum better than fourth-order Runge-Kutta.

With gravity turned off, shifting the first joint angle $q^1$ rotates the
entire mechanism about the pivot without changing the Lagrangian. The
symmetry generator is $\xi = (1, 0)$, so [](#chapter02-eq-noether)
identifies the conserved quantity as the pivot angular momentum $p \cdot
\xi = p_1$. Because `Midpoint` inherits this affine symmetry, the discrete
Noether theorem [](#chapter04-eq-noether) predicts exact conservation of
$p_1$ at every step.

Over 4,000 steps of $h = 0.05$, `Midpoint` conserves $p_1$ to solver
precision while both baselines drift. The system starts at $q_0 = (0.5,
1)$ with $p_0 = (4, 2)$:

| Integrator | Largest deviation of $p_1$ |
|---|---|
| `Midpoint` | $2.2 \times 10^{-11}$ |
| Runge-Kutta, order 4 | $1.6 \times 10^{-5}$ |
| Explicit Euler | $4.8$ |

The tiny deviation of `Midpoint` comes solely from accumulated round-off
across 4,000 Newton solves. Meanwhile, the second momentum $p_2$ has no
associated symmetry and varies freely over $[1.00, 2.12]$ during the same
run.

## 5. Energy of the double pendulum

Because the simple pendulum is periodic and integrable, we also test
bounded energy error on a chaotic system with varying inertia. Here we
integrate the double pendulum under gravity for 100,000 steps and compare
the energy error of `Midpoint` against fourth-order Runge-Kutta.

The double pendulum stays tightly energy-bounded under `Midpoint` despite
chaotic motion. Starting from rest at $q_0 = (2, 1)$ with $E_0 = 17.877$
and step $h = 0.01$, the rods flip repeatedly and nearby trajectories
separate exponentially. Across the five equal fifths of this 100,000-step
run, the largest energy error of `Midpoint` lies between 0.206 and 0.213,
about 1.2% of $E_0$.

Runge-Kutta again exhibits steady linear energy drift that eventually
overtakes `Midpoint`. At the ends of the five fifths, its energy error is
$-0.058$, $-0.111$, $-0.169$, $-0.227$ and $-0.276$, crossing the
variational bound about three quarters of the way through the run
([](#fig-double-pendulum-energy)).

:::{figure} figures/DoublePendulumEnergy.svg
:label: fig-double-pendulum-energy
:alt: Two curves of energy error against time from 0 to 1000. The curve of the midpoint discrete Lagrangian stays near 0.21. The curve of the Runge-Kutta method rises linearly from 0 to 0.28 and crosses the first curve near time 750.

Energy error of the double pendulum over 100,000 steps of $h = 0.01$: the
largest error in each window of 10 time units. The error of the variational
integrator is bounded; the error of the Runge-Kutta method accumulates.
:::

Because the motion is chaotic, neither integrator tracks the exact
individual path over 1,000 time units. The variational integrator still
reproduces the long-time invariants of the dynamics—bounded energy and, by
Section 3, exact phase-space volume.

## 6. Damping and a motor torque

Joint friction and motor torques break energy conservation on real robots,
requiring forced variational steps to track mechanical work accurately.
This section adds viscous damping and a constant motor torque to the
pendulum using `MidpointForce` and checks energy decay, work balance, and
static equilibrium.

The damped pendulum loses energy monotonically under `MidpointForce`. The
force is $f = -c\, \dot{\theta}$ with $c = 0.2$, discretized by
[](#chapter06-eq-force), and the run covers 100 time units at $h = 0.05$
from rest at $\theta_0 = 2$. Energy decreases at every step from $4.082$
to $-9.810$, the rest energy at the bottom equilibrium.

The mismatch between energy change and accumulated discrete work shrinks
at second order in $h$. Over one step, the discrete work of the damper is
$-c\, (q_{k+1} - q_k)^2 / h$. The largest discrepancy between total energy
change and summed work drops from 0.0187 at $h = 0.05$ to 0.0047 at
$h = 0.025$, a ratio of 3.98, confirming the discrete counterpart of
[](#chapter02-eq-energy).

Adding a constant motor torque $u = 1$ alongside damping drives the
pendulum to its exact static equilibrium. The simulated pendulum settles
at $\theta = 0.1022$, matching the analytic torque-gravity balance
$\sin\theta = u / (m g \ell)$, which gives $\theta = 0.1021$.

## 7. Failure modes and trade-offs

Every practical simulator faces accuracy, solver and time-step trade-offs
alongside the conservation gains measured above. This final section
catalogs four limitations of the Part I integrator and points to the
chapters that address them.

First, symplecticity bounds the energy error without making it zero. The
error scales as $O(h^r)$ for an order-$r$ rule, so first-order
`LeftRectangle` still shows an error of 0.938 on $E_0 = 4.08$ at
$h = 0.05$—23% of the total energy. Choosing an adequate order matters as
much as symplecticity.

Second, a higher-order non-symplectic method can win on short horizons. On
the pendulum, fourth-order Runge-Kutta achieves a smaller energy error
than `Midpoint` for the first 14,000 steps. Tasks that run only a few
hundred steps without strict conservation requirements may prefer it.

Third, implicit variational steps can fail to converge when $h$ is too
large. The `step` function of Chapter 6 runs a fixed 12 Newton iterations
from `q1 = q0`, each forming and solving an $n \times n$ linear system.
For overly large steps, the residual equation may have multiple roots or
none near $q_k$, and the fixed loop does not detect divergence;
[Chapter 22](chapter22.md) adds convergence checks and line searches.

Fourth, bounded energy error requires a fixed time step $h$. Backward
error analysis assumes constant $h$, so adaptive time stepping destroys
the modified Hamiltonian and reintroduces drift. [Chapter 29](chapter29.md)
addresses the variational time adaptation needed for collisions.

## 8. Summary

Three things carry forward from this chapter.

- The energy error of a variational integrator stays bounded: 0.0201 on
  the pendulum over 20,000 steps and near 0.21 on the chaotic double
  pendulum over 100,000 steps. The error of the Runge-Kutta method grows
  linearly and overtakes both.
- A variational integrator preserves phase-space area to round-off and
  conserves the momentum of a symmetry to the accuracy of the Newton
  solve.
- With forces, the energy follows the work of the discrete forces to
  second order.

**Where this leads.** Part II replaces the joint angles by rotations and
rigid transformations. [Chapter 8](chapter08.md) describes their velocity and
momentum, and [Chapter 9](chapter09.md) states the variational principle for
a configuration on a Lie group.

(chapter08-references)=
## 9. References

(ch07-hairer2006)=
\[1\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. Long-time energy behaviour of symplectic and
non-symplectic integrators.

---

Previous: [Chapter 6: The action as a factor graph](chapter06.md).
Next: [Chapter 8: Velocity and momentum on a Lie group](chapter08.md).
