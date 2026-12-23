---
numbering:
  enumerator: 0.%s
---
# Chapter 0: The discrete variational principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A simulated frictionless pendulum should keep swinging to the same height.
Under a standard integrator it does not, because the integrator adds or
removes energy at every step. A rigid-body simulator inherits this error and
adds others: joints come apart, blocks creep down a slope, and grasped objects
slip through the fingers. A robot that plans or learns in such a simulator
learns its errors as well.

In this chapter, we state the principle from which this book derives a
simulator without these errors. We measure the drift of the energy, state the
discrete variational principle for a system without forces, and add forces,
joints and contacts to it one at a time. We then list the known methods that
the principle contains and map the parts of the book and its code. We assume
Newtonian mechanics and Newton's method. Readers who want to begin with the
mechanics can go to [Chapter 1](chapter01.md) and consult the reading paths in
Section 8 later.

## 1. Energy drift in a simulator

A simulator of a robot takes millions of time steps. An error that adds up in
one direction becomes visible. The energy of a frictionless system is the
simplest test, because its exact value is constant. We want to see how the
standard integrators fail this test and why.

The explicit Euler method multiplies the energy of a frictionless pendulum
by 6.58 in 200 steps. The pendulum starts at rest at an angle of 2 radians,
the time step is 0.05 seconds, and the energy is measured from the height of
the pivot. A real pendulum would return to that angle forever. The simulated
one has enough energy to swing over the top.

A method of higher order delays the drift and does not remove it. The
Runge-Kutta method of order four loses energy at a constant rate on a
double pendulum, as [](#fig-intro-energy) shows. Its energy error passes
that of a second-order variational integrator after 76,000 steps and keeps
growing. [Chapter 6](chapter06.md) runs these experiments.

:::{figure} figures/DoublePendulumEnergy.svg
:label: fig-intro-energy
:alt: Two curves of energy error against time from 0 to 1000. The curve of the variational integrator stays near 0.21. The curve of the Runge-Kutta method rises linearly from 0 to 0.28 and crosses the first curve near time 750.

Energy error of a double pendulum over 100,000 steps. The error of the
variational integrator stays bounded; the error of the Runge-Kutta method
accumulates.
:::

Drift corrupts the tasks that a robot simulator serves. Reinforcement
learning and sampling-based control run millions of steps, and a policy
can learn to exploit energy that the integrator creates.

The drift has one cause. Energy and momentum are conserved because the
equations of motion have a variational structure. The explicit Euler method
and the classical Runge-Kutta method approximate the equations without
regard to this structure, and the approximation loses it. A time step has to
be derived in another way if it is to keep the structure.

## 2. The discrete variational principle

The equations of motion follow from one scalar function. A simulator can
approximate this function instead of the equations. We want a time step that
inherits the structure of mechanics by construction. We first recall the
principle for continuous motion and then apply it to a sequence of
configurations. The result is one equation per time step,
[](#chapter00-eq-del).

The scalar function is the **Lagrangian** $L$, the kinetic energy of the
system minus its potential energy. The **action** of a motion is the integral
of $L$ over time. **Hamilton's principle** states that the true motion makes
the action stationary: a small change of the motion, with both ends held
fixed, does not change the action to first order. Newton's second law follows
from this principle, and so do the conservation laws.
[Chapter 1](chapter01.md) derives all of this from the beginning.

A variational integrator applies the same principle to a sequence of
configurations. The configuration $q_k$ describes the system at time
$t_k = kh$, with time step $h$. A **discrete Lagrangian** $L_d(q_k, q_{k+1})$
approximates the action over one step, and the discrete action is the sum
of $L_d$ over all steps. The simulator requires the discrete action to be
stationary with respect to every $q_k$ between the first and the last.

Stationarity at $q_k$ gives one equation, which involves the two steps that
contain $q_k$:

(chapter00-eq-del)=
$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) = 0 .
$$

Here $D_1$ and $D_2$ denote the derivatives of $L_d$ with respect to its
first and second argument. The first term is the momentum with which the
system arrives at $q_k$, and the second is minus the momentum with which it
leaves. Given $q_{k-1}$ and $q_k$, the simulator solves the equation for
$q_{k+1}$. That is the whole time step of a conservative system. Marsden
and West [\[1\]](#ch00-marsden2001) show that this step conserves the
momentum of every symmetry exactly and is symplectic, which keeps the
energy error bounded. [Chapter 2](chapter02.md) contains the proofs.

A robot is not a conservative system. Its motors do work, its joints transmit
forces, and its hands touch objects.

## 3. Forces, joints and contacts

Equation [](#chapter00-eq-del) moves bodies that nothing drives and nothing
holds. We want to add motors, joints and contacts and to keep the momentum
balance at every configuration. Each of them adds one term, and we add the
terms in the order in which the parts of the book derive them. The complete
equation is [](#chapter00-eq-step).

Motors and dampers add a known force to the balance:

$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) + f_k = 0 .
$$

The **discrete force** $f_k$ collects the impulses of all applied forces near
the time $t_k$. The discrete Lagrange-d'Alembert principle of
[Chapter 2](chapter02.md) defines it.

Joints add an unknown impulse and a condition that determines it:

$$
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) + f_k + J_k^\top \lambda_k = 0,
\qquad w_k = 0 .
$$

The impulse $\lambda_k$ is what the joint has to supply so that the bodies
stay together. The Jacobian $J_k$ gives the directions in which it acts, and
the residual $w_k$ is the gap that the joint must not show at the end of the
step. A joint can push and pull with any strength, so nothing restricts
$\lambda_k$.

Contacts restrict the impulse to the pushes that friction allows:

(chapter00-eq-step)=
$$
\begin{aligned}
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) + f_k + J_k^\top \lambda_k &= 0, \\
\lambda_k \in K, \qquad w_k \in K^*, \qquad \lambda_k^\top w_k &= 0.
\end{aligned}
$$

A contact can push but not pull, and friction limits the force along the
surface. The cone $K$ is the set of these admissible impulses, and $K^*$ is
its dual cone, which [Chapter 18](chapter18.md) introduces. For a contact, the
second line says that the bodies do not penetrate, that the impulse stays
within the limit of friction, and that no impulse acts on bodies that
separate. For a joint, $K$ contains all impulses, $K^*$ contains only zero,
and the line reduces to $w_k = 0$. A joint and a contact therefore differ only
in the cone, and Parts III and IV share their protocols.

Each term of [](#chapter00-eq-step) is the subject of one part of the book:

| Term | Meaning | Derived in |
|---|---|---|
| $D_2 L_d + D_1 L_d$ | Discrete momentum balance of a conservative system | Part I |
| $f_k$ | Discrete forces | Part I |
| $q_k$ in a Lie group | Rotations and rigid transformations as configurations | Part II |
| $\lambda_k$ with $K$ a vector space | Joint impulses | Part III |
| $\lambda_k$ with $K$ a friction cone | Contact impulses | Part IV |

Parts V and VI add no term to [](#chapter00-eq-step).

The discrete action is a factor graph on the configurations. Each discrete
Lagrangian is a factor between $q_k$ and $q_{k+1}$, and the action is
stationary when its derivative at every variable vanishes. Each force, joint
and contact adds a term to this condition at the variables it touches, and
[](#chapter00-eq-step) is the condition at the variable $q_k$. Dellaert and
Kaess [\[2\]](#ch00-dellaert2017) solve estimation problems by variable
elimination on such a graph, and the book uses the same elimination for the
linear systems of a time step. A time step differs from an estimation problem
in two respects. It seeks a stationary point of the action, **NOT** a minimum
of a sum of squares, and the terms of motors, dampers and friction are not
derivatives of a scalar factor.

One equation should contain the methods that existing simulators use. We
check this next.

## 4. Special cases

A reader who knows a simulator wants to know where its method fits. Each
method follows from [](#chapter00-eq-step) by a choice of the configuration
space $Q$, of the discrete Lagrangian $L_d$ and of the cone $K$. The chapters
named in the table derive the methods from these choices.

Each choice recovers a known method:

| Choice | Method recovered | Derived in |
|---|---|---|
| $h \to 0$ | Euler-Lagrange equations; Newton's second law in Cartesian coordinates | [Chapter 3](chapter03.md) |
| $Q = \mathbb{R}^n$, no impulses, rectangle rule for $L_d$ | Symplectic Euler method | [Chapter 4](chapter04.md) |
| $Q = \mathbb{R}^n$, no impulses, trapezoidal rule for $L_d$ | Störmer-Verlet method | [Chapter 4](chapter04.md) |
| $Q = \mathbb{R}^n$, no impulses, midpoint rule for $L_d$ | Implicit midpoint rule | [Chapter 4](chapter04.md) |
| $Q$ a Lie group, $L_d$ invariant under the group | Discrete Euler-Poincaré equations; Moser-Veselov rigid body | [Chapter 9](chapter09.md), [Chapter 10](chapter10.md) |
| $K$ a vector space | SHAKE and RATTLE for joints | [Chapter 14](chapter14.md) |
| $K$ a friction cone, exact Coulomb law | Time-stepping schemes of Moreau-Jean and Stewart-Trinkle | [Chapter 20](chapter20.md) |
| $K$ a friction cone, convex and regularized law | Contact models of MuJoCo and Drake | [Chapter 20](chapter20.md) |

The limit $h \to 0$ recovers the continuous theories that
[](#chapter00-eq-step) discretizes. The first line becomes the
Euler-Lagrange equations on $\mathbb{R}^n$ and the Euler-Poincaré equations
on a Lie group, as presented by Holm, Schmah and Stoica
[\[3\]](#ch00-holm2009). The cone condition becomes the measure differential
inclusion of nonsmooth mechanics, as presented by Acary and Brogliato
[\[4\]](#ch00-acary2008).

## 5. Map of the book

The book follows the terms of [](#chapter00-eq-step) from left to right. Each
part adds one class of systems to the simulator, and a reader can stop after
any part with code that runs. We describe the parts first and then the order
of the chapters within a part.

**Part I: The variational principle in flat coordinates (Chapters 1 to 6).**
Part I states Hamilton's principle and the Lagrange-d'Alembert principle on
$\mathbb{R}^n$, then their discrete counterparts. It derives discrete
momentum, the discrete Noether theorem and symplecticity from the discrete
principle, and recovers Newton's law and the classical symplectic
integrators as special cases.

**Part II: Symmetry and Lie groups (Chapters 7 to 12).** Part II restates
the principle on a Lie group. It introduces adjoint and coadjoint actions,
derives the Euler-Poincaré equations from the principle, and discretizes the
principle into Lie group variational integrators. The rigid body and the
heavy top are its special cases.

**Part III: Constraints (Chapters 13 to 17).** Part III adds holonomic
constraints through Lagrange multipliers. SHAKE, RATTLE, joints between
rigid bodies and minimal coordinates are its special cases.

**Part IV: Contact (Chapters 18 to 23).** Part IV replaces the vector space
of joint impulses by a friction cone. It states the contact law of nonsmooth
mechanics for one time step, then recovers exact Coulomb friction, convex
relaxations and compliant contact as special cases.

**Part V: Batched simulation (Chapters 24 and 25).** Part V rewrites the step
of Parts I to IV with a fixed number of operations. Thousands of simulations
then run at once. A controller uses the step as its model and turns a cube in
a hand by planning over hundreds of simulated futures.

**Part VI: Extensions (Chapters 26 to 28).** Part VI treats higher-order
discrete Lagrangians, constraints on velocities, and impact times as variables
of the action. No earlier part depends on it.

Parts I to IV have the same order of chapters:

| Kind of chapter | Content |
|---|---|
| Theory | The general formulation of the part and its consequences |
| Special cases | Known methods, each recovered by naming the choice that produces it |
| Realization | The protocols and classes that express the theory in code |
| Examples | The code run on physical systems, with an assertion for every quoted number |

## 6. From mathematics to code

A simulator that is written once for each method cannot be compared or
extended. We want code in which a new joint, contact law or solver is one new
class. The code therefore states each mathematical object as a **protocol**,
which lists the operations that an algorithm may use.

Each special case is a class that satisfies a protocol:

| Mathematical object | Protocol | Example of a class that satisfies it |
|---|---|---|
| Configuration space $Q$ | `LieGroup` | `SO3`, `SE3` |
| Lagrangian $L(q, v)$ | `Lagrangian` | `Pendulum`, `RigidBody` |
| Rule that turns $L$ into $L_d$ | `Quadrature` | `Midpoint`, `Trapezoid` |
| Discrete Lagrangian $L_d(q_k, q_{k+1})$ | `DiscreteLagrangian` | `Discretized`, `GroupDiscretized` |
| Discrete force $f_k$ | `DiscreteForce` | `MidpointForce` |
| Constraint with residual $w_k$ | `Constraint` | `Joints` |
| Joint between two bodies | `Joint` | `Rod`, `Hinge` |
| Cone $K$ | `Cone` | `FrictionCone` |
| Contact law | `ContactLaw` | `RigidContact`, `CompliantContact` |

An algorithm written against a protocol runs on every class that satisfies
it. The time step of Part II takes any `DiscreteLagrangian` on any `LieGroup`,
so the pendulum of Part I and the rigid body of Part II use the same function.
The solvers of Part IV use nothing but the contact problem, and a new contact
law works with each of them.

The code is written in JAX, a Python library that compiles and
differentiates functions of arrays. JAX compiles a generic function once for
each combination of classes it is called with, so a protocol costs nothing
when the compiled step runs. JAX differentiates $L_d$ automatically, which
gives $D_1 L_d$, $D_2 L_d$ and the Jacobian that Newton's method needs. JAX
also maps a time step over a batch of states, which Part V uses for parallel
rollouts. [Appendix C](appendix_c.md) lists all protocols and classes.

## 7. Running examples

The claims of the book are tested on a few systems that return in several
parts. A system that appears twice shows what the new part adds.

Each part runs its code on these systems:

| Part | Systems |
|---|---|
| I | Simple pendulum; planar double pendulum with a motor and joint damping |
| II | Free rigid body with three distinct moments of inertia; heavy top; rigid body with gravity and thrust |
| III | Double pendulum as two hinged rigid bodies; four-bar linkage; serial robot arm |
| IV | Block falling, sliding and rocking on a floor; cube held between two fingers |
| V | Cube that four fingers turn on a palm |
| VI | Pendulum and tumbling block again; skate on a slope; ball on a turntable; rocking block again |

The companion notebook of each Examples chapter asserts every number that
the text quotes, except computing times.

## 8. Reading paths

Few readers need every part in order. The following paths reach a goal
without detours:

- **Readers new to Lagrangian mechanics** read Part I in order, beginning with
  [Chapter 1](chapter01.md).
- **Readers who know Lagrangian mechanics** read [Chapter 2](chapter02.md) for
  the discrete principle and Chapters [4](chapter04.md) and
  [5](chapter05.md) for its quadrature rules and its code, then start Part II
  with [Chapter 7](chapter07.md).
- **Readers who simulate spacecraft or aerial vehicles** can stop after
  Part II.
- **Readers who simulate mechanisms without contact** can stop after
  Part III, which begins with [Chapter 13](chapter13.md).
- **Readers who know one contact model** can read [Chapter 19](chapter19.md)
  and [Chapter 20](chapter20.md) to place it among the others.
- **Readers who want fast batches for learning or control** can read [Chapter
  24](chapter24.md) and follow its links to the steps that it combines.

The appendices collect the shared symbols ([Appendix A](appendix_a.md)), the
formulas for rotations and rigid motions ([Appendix B](appendix_b.md)) and the
classes of the code ([Appendix C](appendix_c.md)).

## 9. Leaving comments in the margin

Select any passage on a web page and click **Annotate** in the
[Hypothesis](https://hypothes.is) popup to leave a comment. Use margin
annotations to flag a typo, question a derivation step, or suggest an
improvement. Comments appear on the public layer so other readers can see
and join the discussion. You can also open an issue or pull request in the
repository on GitHub.

(chapter00-references)=
## 10. References

(ch00-marsden2001)=
\[1\] J. E. Marsden and M. West,
["Discrete mechanics and variational
integrators"](https://doi.org/10.1017/S096249290100006X), *Acta Numerica*,
10:357–514, 2001. Derives variational integrators, discrete forces and
discrete constraints from the discrete action.

(ch00-dellaert2017)=
\[2\] F. Dellaert and M. Kaess,
["Factor graphs for robot perception"](https://doi.org/10.1561/2300000043),
*Foundations and Trends in Robotics*, 6(1–2):1–139, 2017. Factor graphs and
variable elimination for estimation problems.

(ch00-holm2009)=
\[3\] D. D. Holm, T. Schmah, and C. Stoica,
*Geometric Mechanics and Symmetry: From Finite to Infinite Dimensions*,
Oxford University Press, 2009. Lagrangian mechanics on Lie groups and
Euler-Poincaré reduction.

(ch00-acary2008)=
\[4\] V. Acary and B. Brogliato,
*Numerical Methods for Nonsmooth Dynamical Systems*, Springer, 2008.
Measure differential inclusions and time-stepping schemes for contact and
friction.

---

Next: [Chapter 1: Hamilton's principle and the Lagrange-d'Alembert principle](chapter01.md).
