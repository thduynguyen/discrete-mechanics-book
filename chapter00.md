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
removes energy at every step. This book
builds a rigid-body simulator that does not, and it derives every part of
that simulator from one principle. This chapter shows the problem, states
the principle in words and then as an equation, and maps the parts of the
book. It assumes Newtonian mechanics and Newton's method; a reader who wants
only the map can read Sections 1 to 4.

## 1. Energy drift in a simulator

*Standard integrators change the energy of a system at every step, and a
variational integrator keeps the energy error bounded.*

The explicit Euler method multiplies the energy of a frictionless pendulum
by 6.58 in 200 steps. The pendulum starts at rest at an angle of 2 radians,
and the time step is 0.05 seconds. A real pendulum would return to that
angle forever. The simulated one has enough energy to swing over the top.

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
equations of motion have a variational structure. Euler and Runge-Kutta
methods approximate the equations term by term, and the structure is lost
in the approximation.

## 2. The discrete variational principle

*A variational integrator discretizes the principle behind the equations of
motion, and forces, joints and contacts each add one term to it.*

Mechanics derives the motion of a system from one scalar function. The
Lagrangian $L$ of a system is its kinetic energy minus its potential
energy. The action of a motion is the integral of $L$ over time. Hamilton's
principle states that the true motion makes the action stationary: a small
change of the motion does not change the action to first order. Newton's
second law follows from this principle, and so do the conservation laws.
[Chapter 1](chapter01.md) derives all of this from the beginning.

A variational integrator applies the same principle to a sequence of
configurations. The configuration $q_k$ describes the system at time
$t_k = kh$, with time step $h$. A discrete Lagrangian $L_d(q_k, q_{k+1})$
approximates the action over one step, and the discrete action is the sum
of $L_d$ over all steps. The simulator requires the discrete action to be
stationary with respect to every $q_k$.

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
energy error bounded.

Forces, joints and contacts each add one term to the equation:

(chapter00-eq-step)=
$$
\begin{aligned}
D_2 L_d(q_{k-1}, q_k) + D_1 L_d(q_k, q_{k+1}) + f_k + J_k^\top \lambda_k &= 0, \\
\lambda_k \in K, \qquad w_k \in K^*, \qquad \lambda_k^\top w_k &= 0.
\end{aligned}
$$

The discrete force $f_k$ collects motors, damping and other applied forces
at step $k$. The impulse $\lambda_k$ collects the impulses of joints and
contacts, and the Jacobian $J_k$ gives the directions in which they act.
The second line states which impulses are admissible. The cone $K$ is the
set of admissible impulses, $K^*$ is its dual cone, and the residual $w_k$
is the quantity that a joint or a contact pairs with its impulse: a
constraint violation for a joint, a gap or a relative velocity for a
contact. No reader needs the second line before Part III; it is shown here
because it completes the equation that the book derives.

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
Lagrangian is a factor between $q_k$ and $q_{k+1}$, and each force,
constraint and contact adds a factor on the variables it touches. Equation
[](#chapter00-eq-step) is the stationarity condition of that graph at the
variable $q_k$. Dellaert and Kaess [\[2\]](#ch00-dellaert2017) solve
estimation problems by variable elimination on such a graph, and the book
uses the same elimination for the linear systems of a time step. A time step
differs from an estimation problem in one respect: it seeks a stationary
point of the action, **NOT** a minimum of a sum of squares.

## 3. Special cases

*Known integrators, constraint methods and contact models are choices of the
configuration space, the discrete Lagrangian and the cone.*

Each choice of the configuration space $Q$, of $L_d$ and of $K$ in
[](#chapter00-eq-step) recovers a known method:

| Choice | Method recovered | Part |
|---|---|---|
| $h \to 0$ | Euler-Lagrange equations; Newton's second law in Cartesian coordinates | I |
| $Q = \mathbb{R}^n$, no impulses, rectangle rule for $L_d$ | Symplectic Euler method | I |
| $Q = \mathbb{R}^n$, no impulses, trapezoidal rule for $L_d$ | Störmer-Verlet method | I |
| $Q = \mathbb{R}^n$, no impulses, midpoint rule for $L_d$ | Implicit midpoint rule | I |
| $Q$ a Lie group, $L_d$ invariant under the group | Discrete Euler-Poincaré equations; Moser-Veselov rigid body | II |
| $K$ a vector space | Holonomic constraints; SHAKE and RATTLE; joints | III |
| $K$ a friction cone, exact Coulomb law | Time-stepping schemes of Moreau-Jean and Stewart-Trinkle | IV |
| $K$ a friction cone, convex and regularized law | Contact models of MuJoCo and Drake | IV |

A Special cases chapter of the named part derives each row.

A joint and a contact differ only in the cone. When $K$ is a vector space,
its dual cone is $\{0\}$, so the cone condition reduces to $w_k = 0$, an
equality constraint. When $K$ is a friction cone, the cone condition is a
complementarity condition between impulse and residual. Parts III and IV
therefore share their protocols and their solver.

The limit $h \to 0$ recovers the continuous theories that
[](#chapter00-eq-step) discretizes. The first line becomes the
Euler-Lagrange equations on $\mathbb{R}^n$ and the Euler-Poincaré equations
on a Lie group, as presented by Holm, Schmah and Stoica
[\[3\]](#ch00-holm2009). The cone condition becomes the measure differential
inclusion of nonsmooth mechanics, as presented by Acary and Brogliato
[\[4\]](#ch00-acary2008).

## 4. Map of the book

*Five parts widen the principle from one system in flat coordinates to a
batched contact simulator.*

**Part I: The variational principle in flat coordinates (Chapters 1 to 6).**
Part I states Hamilton's principle and the Lagrange-d'Alembert principle on
$\mathbb{R}^n$, then their discrete counterparts. It derives discrete
momentum, the discrete Noether theorem and symplecticity from the discrete
principle, and recovers Newton's law and the classical symplectic
integrators as special cases.

**Part II: Symmetry and Lie groups (Chapters 7 to 12).** Part II restates
the principle on a Lie group. It introduces adjoint and coadjoint actions,
derives the Euler-Poincaré equations by reduction, and discretizes them into
Lie group variational integrators. The rigid body and the heavy top are its
special cases.

**Part III: Constraints (Chapters 13 to 17).** Part III adds holonomic
constraints through Lagrange multipliers. SHAKE, RATTLE, joints between
rigid bodies and minimal coordinates are its special cases.

**Part IV: Contact (Chapters 18 to 23).** Part IV replaces the vector space
of joint impulses by a friction cone. It states the contact law of nonsmooth
mechanics for one time step, then recovers exact Coulomb friction, convex
relaxations and compliant contact as special cases.

**Part V: Batched simulation (Chapters 24 and 25).** Part V restructures
the simulator of Parts I to IV for many parallel rollouts on a graphics
processor. Its step then serves as the dynamics model of sampling-based
model predictive control and reinforcement learning.

**Part VI: Extensions (Chapters 26 to 28).** Part VI treats higher-order
discrete Lagrangians, nonholonomic constraints and variational collision
integrators. No earlier part depends on it.

Every part has the same order of chapters:

| Kind of chapter | Content |
|---|---|
| Theory | The general formulation of the part and its consequences |
| Special cases | Known methods, each recovered by naming the choice that produces it |
| Realization | The protocols and classes that express the theory in code |
| Examples | The code run on physical systems, with an assertion for every quoted number |

## 5. From mathematics to code

*Every mathematical object of the book has a Python protocol of the same
name.*

The code states each mathematical object as a protocol and each special case
as a class that satisfies the protocol:

| Mathematical object | Protocol | Example of a class that satisfies it |
|---|---|---|
| Configuration space $Q$ | `LieGroup` | `SO3`, `SE3` |
| Lagrangian $L(q, \dot{q})$ | `Lagrangian` | `Pendulum`, `RigidBody` |
| Rule that turns $L$ into $L_d$ | `Quadrature` | `Midpoint`, `Trapezoid` |
| Discrete Lagrangian $L_d(q_k, q_{k+1})$ | `DiscreteLagrangian` | a `Lagrangian` with a `Quadrature` |
| Discrete force $f_k$ | `DiscreteForce` | `JointDamping` |
| Constraint with residual $w_k$ | `Constraint` | `Hinge` |
| Cone $K$ | `Cone` | `SecondOrderCone` |
| Contact law | `ContactLaw` | `RegularizedConvexContact` |

A protocol lists the operations that an algorithm may use.

An algorithm written against a protocol runs on every class that satisfies
it. The time step of Part I takes a `DiscreteLagrangian` on a `LieGroup`, so
the pendulum of Part I and the rigid body of Part II use the same step. The
solvers of Part IV state the weakest contact protocol they need, so a new
contact law reuses every solver whose requirements it meets.

The code is written in JAX, a Python library that compiles and
differentiates functions of arrays. JAX compiles a generic function once for
each combination of classes it is called with, so a protocol costs nothing
when the compiled step runs. JAX differentiates $L_d$ automatically, which
gives $D_1 L_d$, $D_2 L_d$ and the Jacobian that Newton's method needs. JAX
also maps a time step over a batch of states, which Part V uses for parallel
rollouts.

## 6. Running examples

*Each part realizes its theory on one or two physical systems.*

The Examples chapter of each part runs the code of that part on these
systems:

| Part | Systems |
|---|---|
| I | Simple pendulum; planar double pendulum with a motor and joint damping |
| II | Free rigid body with three distinct moments of inertia; rigid body with gravity and thrust |
| III | Double pendulum as two hinged rigid bodies; serial robot arm |
| IV | Block falling, sliding and rocking on a floor; block held between two fingers |
| V | In-hand reorientation of a block |

The companion notebook of each Examples chapter asserts every number that
the text quotes.

## 7. Reading paths

*A reader can stop after any part with a complete simulator for one class
of systems.*

- **Readers new to Lagrangian mechanics** read Part I in order.
- **Readers who know Lagrangian mechanics** read Chapter 2 for the discrete
  principle, then start at Part II.
- **Readers who simulate spacecraft or aerial vehicles** can stop after
  Part II.
- **Readers who simulate mechanisms without contact** can stop after
  Part III.
- **Readers who know one contact model** can read the Theory and Special
  cases chapters of Part IV to place it among the others.

All shared symbols are collected in [Appendix A](appendix_a.md).

## 8. Leaving comments in the margin

*Every page of the online book supports public margin annotations through
Hypothesis.*

Select any passage on a web page and click **Annotate** in the
[Hypothesis](https://hypothes.is) popup to leave a comment. Use margin
annotations to flag a typo, question a derivation step, or suggest an
improvement. Comments appear on the public layer so other readers can see
and join the discussion. You can also open an issue or pull request in the
repository on GitHub.

(chapter00-references)=
## 9. References

(ch00-marsden2001)=
\[1\] J. E. Marsden and M. West,
["Discrete mechanics and variational integrators"](https://doi.org/10.1017/S096249290100006X),
*Acta Numerica*, 10:357–514, 2001. Derives variational integrators,
discrete forces and discrete constraints from the discrete action.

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
