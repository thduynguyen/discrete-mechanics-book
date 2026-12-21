---
numbering:
  enumerator: 6.%s
---
# Chapter 6: Pendulum and double pendulum

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The properties that [Chapter 2](chapter02.md) proves must be visible in the
numbers that the code of [Chapter 5](chapter05.md) produces. This chapter
runs that code on the pendulum and the double pendulum. It measures energy,
phase-space area and momentum under the variational integrators of
[Chapter 4](chapter04.md), and under the explicit Euler method and the
Runge-Kutta method of order four for comparison. It then adds damping and a
motor torque. The chapter assumes Chapters 2, 4 and 5. The companion
notebook [chapter06_examples.ipynb](chapter06_examples.ipynb) asserts every
number that this chapter quotes.

## 1. Systems and parameters

*The experiments use the two running examples of Part I and two baseline
integrators.*

The pendulum and the double pendulum are the classes of Chapter 5 with
default parameters:

| System | Class | Coordinates | Parameters |
|---|---|---|---|
| Pendulum | `Pendulum` | Angle $\theta$ from the downward vertical | $m = 1$, $\ell = 1$, $g = 9.81$ |
| Double pendulum | `DoublePendulum` | Joint angles $q = (q^1, q^2)$ | $m_1 = m_2 = 1$, $\ell_1 = \ell_2 = 1$, $g = 9.81$ |

The second joint angle $q^2$ is measured relative to the first rod. All
quantities are in SI units.

Two integrators that discretize the Euler-Lagrange equations serve as
baselines. Both advance a configuration and a velocity with the
acceleration that [](#chapter01-eq-el) defines, which the code obtains from
the Lagrangian by automatic differentiation. The explicit Euler method has
order one. The classical Runge-Kutta method has order four and evaluates
the acceleration four times per step. Neither is symplectic.

Energy is measured with the continuous formula [](#chapter01-eq-energy).
For a variational integrator, the velocity in that formula is recovered
from the state by $\dot{q}_k = M(q_k)^{-1} p_k$.

## 2. Energy of the pendulum

*The energy error of each variational integrator stays bounded over 20,000
steps, and the energy error of each baseline grows.*

The pendulum starts at rest at $\theta_0 = 2$ and runs for 20,000 steps of
$h = 0.05$, about 375 periods. Its energy is $E_0 = 4.0824$. The table
lists the largest energy error in each half of the run:

| Integrator | Order | First half | Second half |
|---|---|---|---|
| `Midpoint` | 2 | 0.0201 | 0.0201 |
| `Trapezoid` (Störmer-Verlet) | 2 | 0.0651 | 0.0651 |
| `LeftRectangle` (symplectic Euler) | 1 | 0.938 | 0.938 |
| Runge-Kutta, order 4 | 4 | 0.0147 | 0.0295 |

The three variational integrators have the same error bound in both
halves. Their energy oscillates within each swing and returns; it does not
accumulate. This is the behaviour that backward error analysis predicts
for a symplectic step [\[1\]](#ch06-hairer2006).

The error of the Runge-Kutta method doubles from the first half to the
second. Its energy decreases at a constant rate: the error is $-0.0147$
after 10,000 steps and $-0.0295$ after 20,000. The method is the most
accurate of the four per step, and it loses that advantage to the midpoint
rule after about 14,000 steps. The explicit Euler method fails much sooner:
after 200 steps, the energy is 26.87, or 6.58 times its initial value.

## 3. Phase-space area

*One step of a variational integrator preserves area in the plane of angle
and momentum to round-off.*

The Jacobian determinant of one step measures the change of area. The
notebook differentiates one step of the pendulum at $(\theta, p) = (2,
0.3)$ with `jax.jacfwd`. For `LeftRectangle`, `Midpoint` and `Trapezoid`,
the determinant differs from 1 by less than $10^{-13}$, as
[](#chapter02-eq-symplectic) requires for $n = 1$.

The baselines change the area at every step. The determinant of one
explicit Euler step is $1 - 0.0102$, and the determinant of one Runge-Kutta
step is $1 - 2.76 \times 10^{-9}$. A set of initial states therefore
shrinks steadily under both methods, which is the geometric form of the
energy loss of Section 2.

## 4. Momentum of the double pendulum without gravity

*The variational integrator conserves the angular momentum of the double
pendulum to the accuracy of the nonlinear solve.*

Without gravity, the Lagrangian of the double pendulum does not depend on
the first joint angle. A shift of $q^1$ rotates the whole system about the
pivot. Its generator is $\xi = (1, 0)$, and the conserved quantity $p \cdot
\xi = p_1$ of [](#chapter01-eq-noether) is the angular momentum about the
pivot. The midpoint discrete Lagrangian inherits the symmetry, so
[](#chapter02-eq-noether) predicts that $p_1$ is constant along the
discrete path.

The system starts at $q_0 = (0.5, 1)$ with $p_0 = (4, 2)$ and runs for
4,000 steps of $h = 0.05$. The table lists the largest deviation of $p_1$
from its initial value:

| Integrator | Largest deviation of $p_1$ |
|---|---|
| `Midpoint` | $2.2 \times 10^{-11}$ |
| Runge-Kutta, order 4 | $1.6 \times 10^{-5}$ |
| Explicit Euler | $4.8$ |

The deviation of the midpoint rule is the accumulated round-off of 4,000
Newton solves. The second momentum $p_2$ has no symmetry behind it and
ranges over $[1.00, 2.12]$ in the same run.

## 5. Energy of the double pendulum

*On a chaotic trajectory of 100,000 steps, the energy error of the midpoint
rule stays near 0.21 and the error of the Runge-Kutta method grows
linearly.*

The double pendulum starts at rest at $q_0 = (2, 1)$ and runs for 100,000
steps of $h = 0.01$. Its energy is $E_0 = 17.877$. The trajectory is
chaotic: the second rod flips over repeatedly, and nearby trajectories
separate exponentially.

The energy error of the midpoint rule has the same bound throughout the
run. Its largest value in each fifth of the run lies between 0.206 and
0.213, about 1.2% of $E_0$.

The energy error of the Runge-Kutta method grows by an almost constant
amount per fifth. At the ends of the five fifths it is $-0.058$, $-0.111$,
$-0.169$, $-0.227$ and $-0.276$. It exceeds the bound of the midpoint rule
after about three quarters of the run, as [](#fig-double-pendulum-energy)
shows.

:::{figure} figures/DoublePendulumEnergy.svg
:label: fig-double-pendulum-energy
:alt: Two curves of energy error against time from 0 to 1000. The curve of the midpoint discrete Lagrangian stays near 0.21. The curve of the Runge-Kutta method rises linearly from 0 to 0.28 and crosses the first curve near time 750.

Energy error of the double pendulum over 100,000 steps of $h = 0.01$: the
largest error in each window of 10 time units. The error of the variational
integrator is bounded; the error of the Runge-Kutta method accumulates.
:::

Neither method reproduces the individual chaotic trajectory over this
time. The variational integrator reproduces the energy and, by Section 3,
the phase-space volume of the trajectory. Both are properties of the motion over long times.

## 6. Damping and a motor torque

*With forces, the energy of the discrete path changes by the discrete work
of the forces, up to an error of second order.*

The pendulum with joint damping loses energy monotonically. The force is
$f = -c\, \dot{\theta}$ with $c = 0.2$, discretized by
[](#chapter04-eq-force), and the run covers 100 time units with $h = 0.05$
from rest at $\theta_0 = 2$. The energy decreases at every step, from
$4.082$ to $-9.810$, the energy of the pendulum at rest at the bottom.

The energy balance holds to second order in the time step. The discrete
work of the force over one step is $-c\, (q_{k+1} - q_k)^2 / h$. The largest
mismatch between the energy change and the accumulated work is 0.0187 at
$h = 0.05$ and 0.0047 at $h = 0.025$, a factor of 3.98. This is the
discrete counterpart of [](#chapter01-eq-energy).

A constant motor torque with damping drives the pendulum to the static
equilibrium. With $u = 1$ added to the force, the pendulum settles at
$\theta = 0.1022$. The balance of torque and gravity, $\sin\theta = u /
(m g \ell)$, gives $\theta = 0.1021$.

## 7. Failure modes and trade-offs

*A variational integrator trades accuracy per step and an implicit solve
for bounded errors over long runs.*

The energy of a variational integrator is not exact. Its error is bounded
and proportional to $h^2$ for the second-order rules, and the first-order
rectangle rule has an error of 0.938 on an energy of 4.08 at $h = 0.05$. That
error is 23% of the energy, so the order of the discrete Lagrangian
matters as much as its symplecticity.

A method of higher order is more accurate over short runs. On the
pendulum, the Runge-Kutta method has the smaller energy error for the
first 14,000 steps. A task that simulates a few hundred steps and does not
depend on conservation may prefer it.

Each step of the midpoint rule solves a nonlinear system. The step of
Chapter 5 runs 12 Newton iterations, each with a Jacobian and a linear
solve of size $n$. For large time steps, the momentum equation can have
several solutions or none near $q_k$, and Newton's method from $q_k$ can
then fail. The step does not detect that failure. Chapter 21 treats convergence
tests and line searches for the solver of a step.

The conservation properties hold for a fixed time step. Backward error
analysis assumes a constant $h$, and a simulator that changes $h$ from step
to step loses the bounded energy error. Chapter 28 treats the time
adaptation that collisions require.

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
rigid transformations. Chapter 7 states the variational principle for a
configuration on a Lie group.

(chapter06-references)=
## 9. References

(ch06-hairer2006)=
\[1\] E. Hairer, C. Lubich, and G. Wanner,
[*Geometric Numerical Integration*](https://doi.org/10.1007/3-540-30666-8),
2nd ed., Springer, 2006. Long-time energy behaviour of symplectic and
non-symplectic integrators.

---

Previous: [Chapter 5: The action as a factor graph](chapter05.md).
Next: [Appendix A: Notation](appendix_a.md).
