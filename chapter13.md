---
numbering:
  enumerator: 13.%s
---
# Chapter 13: A tumbling block and a body with thrust

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

[Chapter 10](chapter10.md) promises that two errors of the simulator never
grow, however long it runs. Training a controller by reinforcement learning
takes millions of simulated steps, so the promise matters most at times that
a short test does not reach. The longest runs of Chapter 10 lasted 50,000
steps and had no exact solution to compare with. They also contained no
applied force, whereas every robot has motors.

In this chapter, we run the code of [Chapter 12](chapter12.md) on two
bodies, a free block and a block with a thruster. Five integrators advance
the free block for up to 100,000 steps, and an exact formula for the time
between two flips measures their accuracy. The block with a thruster tests
the forces and compares the two groups of [Chapter 11](chapter11.md). We assume
Chapters 9 to 11. Every number comes from the companion notebook
[chapter13_examples.ipynb](chapter13_examples.ipynb), which asserts it.
Readers who only want the limits of the method can skip to Section 5.

## 1. Systems and parameters

A fair comparison needs one body, one initial state and one set of error
measures for all integrators. We fix them here.

Both systems use the same block, once free and once with a thruster:

| System | Group | Parameters |
|---|---|---|
| Free block | $\mathrm{SO}(3)$ | 1.2 kg, sides 0.3, 0.2 and 0.1 m, $\mathcal{I} = \mathrm{diag}(0.005, 0.010, 0.013)$ kg m², initial spin $(0.1, 10, 0.1)$ rad/s |
| Block with a thruster | $\mathrm{SE}(3)$ and $\mathrm{SO}(3) \times \mathbb{R}^3$ | the same block, $g = 9.81$ m/s², thrust 17.7 N along the body $z$ axis, torque 0.02 N m about the body $y$ axis, starting at rest |

The free block spins about its middle axis and turns over every 2.6 s, as in
[Chapter 9](chapter09.md).

Five integrators advance the free block, three variational ones and two
common alternatives. The variational steps are those of the exponential map,
the Cayley map and Moser and Veselov, all computed by `group_step`. The
alternatives are the Runge-Kutta method of order four on the entries of $R$
and the semi-implicit Euler method [](#chapter11-eq-semi-implicit). Three
errors measure each run: the relative error of the energy, the relative error
of the angular momentum in the world, and the distance
$\lVert R^\top R - I \rVert$ from the group.

## 2. Energy and momentum over 100,000 steps

Chapter 10 bounded the energy error by backward error analysis, which makes no
statement about its size on a given system. We measure it on the free block
with $h = 0.02$ s for 2,000 s of simulated time, or about 780 flips. An error
that is bounded has the same maximum in both halves of the run.

The variational integrators keep all three errors bounded, whereas the other
two let them grow ([](#fig-block-energy-error)):

| Integrator | Energy error, first half | Energy error, second half | Momentum error | $\lVert R^\top R - I \rVert$ |
|---|---|---|---|---|
| Exponential map | $7.7 \times 10^{-4}$ | $7.7 \times 10^{-4}$ | below $10^{-9}$ | below $10^{-11}$ |
| Cayley map | $2.2 \times 10^{-3}$ | $2.2 \times 10^{-3}$ | below $10^{-9}$ | below $10^{-11}$ |
| Moser-Veselov | below $10^{-11}$ | below $10^{-11}$ | below $10^{-9}$ | below $10^{-11}$ |
| Runge-Kutta, order 4 | $1.1 \times 10^{-4}$ | $2.1 \times 10^{-4}$ | $2.1 \times 10^{-4}$ | 0.14 |
| Semi-implicit Euler | energy $17.9\, E_0$ after 1,000 steps | not finite | – | – |

The variational errors below $10^{-9}$ are the accumulated round-off of
100,000 Newton solves. Newton's method leaves $R$ on the group to the same
precision, because each update multiplies it by a rotation matrix.

:::{figure} figures/BlockEnergyError.svg
:label: fig-block-energy-error
:alt: Three curves of the largest energy error so far against time from 1 to 2,000 seconds, on logarithmic axes. The curves of the two variational integrators become flat after the first flip at about 0.0022 and 0.00077. The curve of the Runge-Kutta method starts below them and rises as a straight line to 0.0002.

The largest energy error of the variational integrators is reached at the
first flip and never exceeded, whereas that of the Runge-Kutta method grows
in proportion to the time.
:::

The Runge-Kutta method has a smaller energy error than the two retractions
here and is still the wrong choice for a long run. Its error doubles from the
first half to the second, and nothing stops it. Its rotation matrix is worse:
after 100,000 steps, $R^\top R$ differs from the identity by 0.14, so the
simulated block is visibly deformed. Bodies in a contact simulation would then
collide with a shape that no longer exists.

The semi-implicit Euler method fails within the first minute. After 1,000
steps, or 20 s, its energy is 17.9 times the initial one, and before 2,000
steps it overflows. The same method with $h = 0.01$ s reached 2.64 times the
initial energy in Chapter 10, so halving the step delays the failure without
preventing it.

## 3. The time between two flips

Section 2 measured conserved quantities, which an integrator can keep while
it runs at the wrong speed. A test of the motion itself needs an exact
solution. The free block has one, and it predicts the instants at which the
block turns over.

The exact motion of a free rigid body is given by elliptic functions, from
which the time between two flips follows:

(chapter14-eq-period)=
$$
T_{\mathrm{flip}} = \frac{2\, K(k)}{a}, \qquad
K(k) = \int_0^{\pi/2} \frac{d\varphi}{\sqrt{1 - k^2 \sin^2 \varphi}} .
$$

Here $K$ is the complete elliptic integral of the first kind, and the rate
$a$ and the modulus $k$ depend on the moments of inertia, the energy and the
momentum [\[1\]](#ch13-landau1976). For the block and its initial spin,
$T_{\mathrm{flip}} = 2.5551$ s. The integral grows without limit as $k$
approaches one, which happens when the initial spin approaches the pure
rotation about the middle axis: the closer the start, the longer the wait.

The three variational integrators flip the block at slightly different rates:

| Integrator | Error of $T_{\mathrm{flip}}$ at $h = 0.02$ s | at $h = 0.01$ s |
|---|---|---|
| Exponential map | −0.05 ms | −0.01 ms |
| Cayley map | +54.1 ms | +13.7 ms |
| Moser-Veselov | −27.8 ms | −6.9 ms |

The errors of the Cayley and Moser-Veselov steps divide by four when the step
is halved, as the order two predicts. Their signs agree with Section 7 of
Chapter 11: the Cayley step turns the block too slowly, so the flips come
late, and the Moser-Veselov step turns it too fast. The Moser-Veselov step,
which conserves the energy exactly, is 500 times less accurate here than the
exponential map. We therefore judge an integrator by the motion that the
task needs and use conserved quantities as a check that it stays correct
over time.

## 4. A block with gravity and thrust

The free block moves on its coadjoint orbit, whereas a flying robot leaves it
under gravity and thrust. We attach a thruster to the block and fly it for
1 s ([](#fig-thrust-flight)). The questions are whether the forces enter with
the right accuracy and what the choice of the group costs.

:::{figure} figures/ThrustFlight.svg
:label: fig-thrust-flight
:alt: A block drawn at five times along a curved path that rises and bends to the right. A red arrow along the short axis of the block shows the thrust and turns with the block.

A thrust that is fixed in the axes of the block turns with it and bends the
path of its centre of mass.
:::

The wrench of the thruster is a class that satisfies the `Force` protocol of
[Chapter 6](chapter06.md):

```python
@dm.model
class BodyWrench:
    """A torque and a force fixed in the body frame."""
    turned: bool = dm.static(False)

    def __call__(self, q, v, u):
        return jnp.concatenate([u[:3], q[0] @ u[3:] if self.turned
                                else u[3:]])
```

The control input $u$ holds the torque and the force in body axes. On
$\mathrm{SE}(3)$, it is the generalized force itself. On
$\mathrm{SO}(3) \times \mathbb{R}^3$, the translation is expressed in world
axes, so the force has to be multiplied by $R$, as in
[](#chapter12-eq-newton-euler). The class `EndpointForce` applies half of its
impulse at each end of the step.

The product group is about fifty times more accurate than $\mathrm{SE}(3)$
at the same order:

| Group | Position error, $h = 0.02$ s | $h = 0.01$ s | $h = 0.005$ s | Order |
|---|---|---|---|---|
| $\mathrm{SE}(3)$ | 24.1 mm | 6.2 mm | 1.6 mm | 1.99 |
| $\mathrm{SO}(3) \times \mathbb{R}^3$ | 0.47 mm | 0.12 mm | 0.03 mm | 2.00 |

The block turns by 1 rad and ends 2.5 m from its start. A reference solution
with $h = 1/6400$ s defines the errors. On $\mathrm{SE}(3)$, each step moves
the centre of mass along an arc, which is wrong for a body whose velocity
does not turn with its axes. The translation also disturbs the rotation: at
$h = 0.005$ s, the final orientation on $\mathrm{SE}(3)$ is wrong by
$3.6 \times 10^{-3}$ rad. On the product group, the orientation is exact to
$10^{-11}$, because a constant torque about a principal axis produces a
quadratic angle, which the trapezoidal rule reproduces.

The momentum in the world changes by exactly the impulses of thrust and
gravity:

$$
p_{x,k+1} - p_{x,k}
 = \tfrac{h}{2} \big( R_k + R_{k+1} \big) f_\nu - h\, m g\, e_3 .
$$

Here $p_x = m \dot{x}$ is the linear momentum in world axes. The two sides
agree to $10^{-13}$ kg m/s in every step, for any step size. Subtracting the
first line of [](#chapter11-eq-step) from the second gives this balance,
because the kinetic terms cancel. A simulated robot therefore cannot gain
momentum from the integrator.

The energy follows the work of the thruster to second order. During the
flight, the thruster adds 45.94 J. The energy of the block differs from the
accumulated discrete work by at most 0.0080 J at $h = 0.02$ s and by 0.0020 J
at $h = 0.01$ s. The mismatch divides by four, as it did for the damped
pendulum in [Chapter 7](chapter07.md).

## 5. Failure modes and trade-offs

The experiments so far used steps in which the block turns by at most 0.2
rad. We now look for the conditions under which the integrators fail and for
the tasks in which another method is better.

First, the angle that a body turns in one step limits the step size. For the
block spinning near its long axis, 12 Newton iterations solve the step of the
exponential map up to 3 rad per step and that of the Cayley map up to 2 rad.
At 3 rad, the Cayley step has a residual of 4%, and at 4 rad the exponential
step fails as well. The fixed iteration count does not report the failure,
so a simulator should check the residual. A body at 100 rad/s with
$h = 0.01$ s turns by 1 rad per step and is within the limit.

Second, a method of higher order is more accurate for a while. After 10 s with
$h = 0.01$ s, the rotation matrix of the Runge-Kutta method differs from the
exact one by $1.3 \times 10^{-4}$, and that of the exponential map by
$6.8 \times 10^{-3}$. A planner that simulates one second ahead and then
discards the result can use either. [Chapter 27](chapter27.md) constructs
variational integrators of higher order.

Third, the errors of a variational integrator concentrate in the phase of the
motion. All three reproduce the shape of the tumbling motion and its flips
for any length of time, yet the instant of the hundredth flip is wrong by a
hundred times the error in the table of Section 3. A comparison with a
recorded motion should therefore use the exponential map or a smaller step.

Fourth, each step solves a small nonlinear system. A Newton iteration for
$\mathrm{SO}(3) \times \mathbb{R}^3$ in the generic code factors a
$6 \times 6$ matrix, although the translation is explicit. The generic code
favours clarity, and [Chapter 25](chapter25.md) replaces it by the closed form
of the Cayley step for simulations of many bodies.

## 6. Summary

Three things carry forward from this chapter.

- Over 100,000 steps, the variational integrators keep the energy error at
  its first maximum and the world momentum to $10^{-9}$, whereas the errors
  of the Runge-Kutta method grow in proportion to the time.
- The accuracy of the motion depends on the retraction. The exponential map
  flips the block at the exact rate to within 0.05 ms, and the Cayley map is
  54 ms late at $h = 0.02$ s.
- With gravity and thrust, the momentum changes by exactly the discrete
  impulses, and $\mathrm{SO}(3) \times \mathbb{R}^3$ is about fifty times more
  accurate than $\mathrm{SE}(3)$ for the same step.

**Where this leads.** A robot consists of several bodies that joints hold
together. In [Chapter 14](chapter14.md), we add to the discrete principle the
constraints that joints impose and the impulses that enforce them.

(chapter14-references)=
## 7. References

(ch13-landau1976)=
\[1\] L. D. Landau and E. M. Lifshitz, *Mechanics*, 3rd ed., Course of
Theoretical Physics, vol. 1, Butterworth-Heinemann, 1976. Section 37 solves
the free motion of an asymmetrical top in elliptic functions.

---

Previous: [Chapter 12: Lie groups and retractions in code](chapter12.md).
Next: [Chapter 14: Constraints and Lagrange multipliers](chapter14.md).
