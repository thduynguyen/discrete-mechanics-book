---
numbering:
  enumerator: 14.%s
---
# Chapter 14: Constraints and Lagrange multipliers

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

The rod of a simulated pendulum grows from 1 m to 1.68 m in 20 s. At every
step of $h = 0.01$ s, the simulator computes the tension that holds the mass
at a constant distance from the pivot, adds it to gravity, and advances the
velocity and the position. The tension is correct at each instant. The
update, however, never compares the position with the length of the rod, so
each small error of the length stays and the next one adds to it. A robot arm
that is simulated in this way comes apart at its joints.

In this chapter, we make the constraint an equation of the time step and its
impulse an unknown. We first measure how constraints on the acceleration and
on the velocity drift. We then add constraint forces to the
Lagrange-d'Alembert principle on a Lie group, discretize the principle, and
study the linear system that determines the impulses. The resulting step keeps
the rod at its length to 15 digits over 100,000 steps, and it keeps the
momentum and energy behaviour of the previous parts. We assume [Chapter
2](chapter03.md) and [Chapter 10](chapter10.md). Readers who know Lagrange
multipliers and variational integrators with constraints can proceed to
[Chapter 15](chapter15.md), which lists the special cases.

## 1. Constraints on the acceleration and on the velocity

Part I described a mechanism by independent coordinates, in which no
constraint force appears. Such coordinates are not always at hand. The joint
angles of a linkage that closes a loop depend on each other, and a block that
a hand grasps has no joint angle at all. A simulator that must handle these
systems stores the pose of every body and treats every joint as an equation.
Below, we compute the force of a joint from Newton's law, as many simulators
do, and measure how far the joint drifts. Readers who know this drift can skip
to Section 2.

A joint is an equation between the configurations of the bodies that it
connects:

(chapter15-eq-constraint)=
$$
\phi(q) = 0, \qquad \phi : Q \to \mathbb{R}^m .
$$

An equation that contains the configuration but no velocity is a
**holonomic constraint**, and the function $\phi$ has one component for each
of its $m$ scalar equations. A rod of length $\ell$ from the origin to a mass
at $x$ has $\phi(x) = \lVert x \rVert - \ell$, with $m = 1$. A hinge between
two rigid bodies has $m = 5$.

The force that maintains the constraint is a combination of the rows of its
Jacobian matrix $J = D\phi$:

(chapter15-eq-force)=
$$
f^c = J(q)^\top \lambda, \qquad \lambda \in \mathbb{R}^m .
$$

The unknown coefficients $\lambda$ are the **Lagrange multipliers**, one for
each scalar equation. For the rod, $J = x^\top / \lVert x \rVert$, so $f^c$
points along the rod and $-\lambda$ is the tension $\tau$ of
[](#chapter01-eq-pendulum-newton). Section 2 shows that an ideal joint admits
no other direction.

Differentiating the constraint twice in time yields an equation for the
multipliers:

(chapter15-eq-acceleration)=
$$
0 = \ddot{\phi} = J \dot{v} + \dot{J} v
\quad \Longrightarrow \quad
J M^{-1} J^\top\, \lambda = - J M^{-1} f - \dot{J} v .
$$

Here $M$ is the mass matrix, $v = \dot{q}$, and $f$ contains the known
forces. The implication substitutes Newton's law
$M \dot{v} = f + J^\top \lambda$. A simulator solves this linear system for
$\lambda$, adds the force to the others, and integrates.

The differentiated constraint admits rods of every length. The equation
$\ddot{\phi} = 0$ is satisfied by $\phi(t) = a + b\, t$ for any numbers $a$
and $b$, so nothing removes an error of the position, and an error of the
velocity makes the position error grow linearly. An integrator commits both
errors at every step, and the rod grows by 0.68 m in 20 s
([](#fig-rod-length)). A more accurate integrator only delays the outcome:
with the Runge-Kutta method of order four, the rod has shrunk to 0.92 m after
1,000 s. For a single rod, replacing $\lVert x \rVert$ by $\ell$ in the
formula for the tension happens to pull the mass back. A general mechanism
offers no such substitution.

:::{figure} figures/RodLength.svg
:label: fig-rod-length
:alt: Left: the path of a pendulum mass over 20 seconds moves outward from an arc of radius 1 metre, swing after swing. Right: the rod length against time rises from 1 to 1.68 metres for the constraint on the acceleration and stays at 1 metre for the constraint on the configuration.

A constraint on the acceleration lets the rod grow at every swing, whereas a
constraint on the configuration fixes its length.
:::

Feedback terms bound the drift without removing it:

| Constraint of one step, $h = 0.01$ s | Largest error of the rod length in 20 s |
|---|---|
| Acceleration: $\ddot{\phi} = 0$ | 0.68 m, growing |
| Acceleration with feedback: $\ddot{\phi} + 2 \alpha \dot{\phi} + \alpha^2 \phi = 0$, $\alpha = 20$/s | 0.005 m |
| Velocity: $J v_{k+1} = 0$ | 0.32 m, growing |
| Velocity with feedback: $J v_{k+1} = -0.2\, \phi / h$ | 0.0022 m |
| Configuration: $\phi(q_{k+1}) = 0$ | below $10^{-14}$ m |

The second row is Baumgarte's stabilization [\[1\]](#ch14-baumgarte1972), and
many physics engines use the fourth. In both, the rod settles at a length
error for which the feedback balances the errors of the integrator. The rate
$\alpha$ is a parameter without physical meaning, and it cannot be raised at
will: with $\alpha = 5$/s, the error is 0.019 m, and with $\alpha = 100$/s,
the simulation diverges. The companion notebook
[chapter14_examples.ipynb](chapter14_examples.ipynb) asserts these numbers.

Only the last row contains the constraint itself. A step that satisfies it
needs an impulse whose size is known only when the new configuration is
known, so the impulse becomes an unknown of the step. Chapters 2 and 9 derive
a step from a variational principle. Section 2 therefore adds the constraint
force to the principle.

## 2. The Lagrange-d'Alembert principle with constraints

Section 1 took the direction $J^\top$ of the constraint force for granted and
inserted the force into Newton's law. The steps of this book come from the
Lagrange-d'Alembert principle of [Chapter 9](chapter09.md), which so far
contains the applied forces only. We want to add constraints to it in a way
that holds for every joint and every configuration space.

A motion with ideal constraints satisfies the principle with one more force
and one more equation:

(chapter15-eq-principle)=
$$
\delta \int_0^T L(q, v)\, dt
 + \int_0^T \big( f + J(q)^\top \lambda \big) \cdot \eta \; dt = 0,
\qquad \phi(q(t)) = 0 .
$$

The first equation holds for all variations $\eta = q^{-1} \delta q$ that
vanish at the two ends. The configuration $q$ is an element of a Lie group
$Q$ of dimension $d$, such as the poses of several bodies, $v$ is its body
velocity, and $\lambda(t) \in \mathbb{R}^m$ is unknown. Below, we define $J$
on a group, derive the form of the constraint force from the condition that
an ideal joint does no work, and state the equations of motion. Readers who
have used Lagrange multipliers in mechanics can skip to Section 3.

On a group, the Jacobian of the constraint is taken along the group:

(chapter15-eq-jacobian)=
$$
J(q)\, \eta = \left. \frac{d}{ds} \phi\big( q \exp(s\, \eta) \big) \right|_{s=0} .
$$

It is an $m \times d$ matrix, whose rows are derivatives
[](#chapter09-eq-gradient) of the components of $\phi$. The rows live in
$\mathfrak{g}^*$, as momenta and forces do. For a ball joint that holds the
point $a$ of a body at a fixed point $c$ of the world, $\phi = x + R a - c$.
Displacing the body by $\eta = (\eta_\omega, \eta_\nu)$ on
$\mathrm{SO}(3) \times \mathbb{R}^3$ moves the point by
$\eta_\nu - R \hat{a}\, \eta_\omega$, hence $J = [\, -R \hat{a} \;\; I \,]$.

An ideal constraint force does no work in any displacement that the
constraint allows:

(chapter15-eq-ideal)=
$$
J(q)\, \eta = 0 \quad \Longrightarrow \quad f^c \cdot \eta = 0 .
$$

This is the definition of an ideal constraint in [Chapter 1](chapter01.md),
written for displacements in the body frame. A displacement with $J \eta = 0$
keeps $\phi$ at zero to first order. The pin of a hinge without friction
satisfies the condition: it resists every relative motion except the rotation
about its axis, and it exerts no torque about that axis.

The condition leaves $m$ unknown numbers. A vector that is perpendicular to
the null space of a matrix is a combination of the rows of that matrix, so
$f^c = J(q)^\top \lambda$ for some $\lambda$. The geometry of the joint fixes
the $m$ directions, and the motion determines the $m$ sizes. A joint with
friction violates the condition. Its friction force is then an applied force
in $f$, or it follows a law of its own, as contact friction does in Part IV.

The equations of motion are those of Chapter 9 with one more force and one
more equation:

(chapter15-eq-motion)=
$$
\dot{p} = \mathrm{ad}_v^\top\, p + \frac{\partial L}{\partial q} + f
 + J(q)^\top \lambda, \qquad
\dot{q} = q\, v, \qquad \phi(q) = 0 .
$$

They follow from [](#chapter15-eq-principle) exactly as
[](#chapter10-eq-euler-poincare) followed from the principle without
constraints, because $J^\top \lambda$ enters as $f$ does. Together with
$p = \partial L / \partial v$, they are $3d + m$ equations for
$(q, v, p, \lambda)$. For one mass on a rod, they reduce to
[](#chapter01-eq-pendulum-newton).

The third equation contains $\phi$ and no derivative of it. A simulator can
use this equation only if it knows how strong an impulse makes it hold at the
end of a step. Section 3 obtains the impulse by discretizing the principle.

## 3. The constrained time step

Section 2 determines the constraint force at every instant, whereas a time
step needs its effect over an interval. In Chapter 3, the applied force
became two impulses, one at each end of the step. The constraint force turns
into impulses in the same way, with one difference: their sizes are unknown.

A constrained step solves its first two lines for the configuration
$q_{k+1}$ and the impulses $\lambda_k$, then evaluates the third:

(chapter15-eq-step)=
$$
\begin{aligned}
p_k + J(q_k)^\top \lambda_k
 &= -D_1 L_d(q_k, q_{k+1}) - f_d^-(q_k, q_{k+1}), \\
0 &= \phi(q_{k+1}), \\
p_{k+1} &= D_2 L_d(q_k, q_{k+1}) + f_d^+(q_k, q_{k+1}) .
\end{aligned}
$$

These are $d + m$ equations in $d + m$ unknowns. The multipliers $\lambda_k$
are now impulses, in N s for a rod, and $\lambda_k / h$ is a force. Without
constraints, the first and the third line are the step [](#chapter11-eq-step)
of Chapter 10. Below, we derive the step from the discrete principle and
explain why the impulse acts at $q_k$ although it serves the constraint at
$q_{k+1}$. Readers who know this derivation can skip to Section 4.

The discrete principle places one impulse at every configuration of the path:

(chapter15-eq-discrete-principle)=
$$
\begin{aligned}
\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1})
 + \sum_{k=0}^{N-1} \Big( f_d^- \cdot \eta_k + f_d^+ \cdot \eta_{k+1} \Big)
 + \sum_{k=1}^{N-1} J(q_k)^\top \lambda_k \cdot \eta_k &= 0, \\
\phi(q_k) &= 0 .
\end{aligned}
$$

The integral of the constraint force in [](#chapter15-eq-principle) becomes a
sum, and the force over the interval around $q_k$ becomes the impulse
$J(q_k)^\top \lambda_k$. Collecting the terms that contain $\eta_k$ gives

$$
\begin{aligned}
&D_2 L_d(q_{k-1}, q_k) + f_d^+(q_{k-1}, q_k) \\
&\quad + J(q_k)^\top \lambda_k
 + D_1 L_d(q_k, q_{k+1}) + f_d^-(q_k, q_{k+1}) = 0 .
\end{aligned}
$$

The first two terms are the momentum $p_k$ with which the previous step ends.
Splitting the equation at this point yields [](#chapter15-eq-step).

The impulse at $q_k$ steers the step so that it ends on the constraint
([](#fig-constraint-step)). Without it, the step would end at the
configuration that $p_k$ and the known forces determine, and this
configuration violates the constraint. The impulse changes the momentum at
the start of the step in the directions of $J(q_k)^\top$, and $\lambda_k$ is
the size for which the end of the step satisfies $\phi(q_{k+1}) = 0$. The
impulse at $q_{k+1}$ is an unknown of the next step.

:::{figure} figures/ConstraintStep.svg
:label: fig-constraint-step
:alt: A green curve marks the allowed configurations. From the point q k on the curve, a dashed grey arrow shows the step without the constraint, which ends above the curve. A red arrow parallel to the normal at q k leads from there back to the curve, to the point q k plus 1.

The impulse acts along the normal at $q_k$, and its size places $q_{k+1}$ on
the constraint.
:::

The impulse divided by $h$ approximates the constraint force. A pendulum of
1 kg and 1 m, released at rest from 1 rad, has its largest tension at the
lowest point, $m g\, (3 - 2 \cos 1) = 18.829$ N. The constrained step yields
18.827 N at $h = 0.02$ s and 18.829 N at $h = 0.01$ s. A user who sizes the
bearing of a robot joint reads the load from $\lambda_k / h$. The first step
is an exception. The impulse $\lambda_k$ covers half an interval on each side
of $t_k$, and $\lambda_0$ covers only the half that follows $t_0$. The load at
the start is therefore $2 \lambda_0 / h$, which gives 5.30 N for the pendulum
at release, its weight times $\cos 1$.

The constrained step is the discrete Euler-Lagrange step of the discrete
Lagrangian restricted to the constraint set:

(chapter15-eq-restricted)=
$$
\begin{aligned}
&\delta \sum_{k=0}^{N-1} L_d(q_k, q_{k+1}) + \dots = 0
\quad \text{for paths and variations in } \mathcal{N}, \\
&\mathcal{N} = \{\, q \in Q : \phi(q) = 0 \,\} .
\end{aligned}
$$

The dots stand for the work of the applied impulses. A variation in
$\mathcal{N}$ satisfies $J(q_k)\, \eta_k = 0$, so the multiplier term of
[](#chapter15-eq-discrete-principle) vanishes for it. Conversely, where the
rank of $J$ does not change, every vector in the null space of $J(q_k)$ is a
variation in $\mathcal{N}$. A sum that is stationary for these variations
leaves at each $q_k$ a residual perpendicular to the null space, which some
$J(q_k)^\top \lambda_k$ cancels. The two formulations therefore have the same
solutions. [Chapter 16](chapter16.md) uses this fact to remove the
multipliers, and Section 5 uses it to transfer the results of Chapter 3. A
simulator must first be able to solve the step, which Section 4 takes up.

## 4. The linear system of the impulses

The step [](#chapter15-eq-step) is a system of nonlinear equations that grows
with the mechanism. An arm of seven bodies and seven hinges has 42
unknowns for the poses and 35 for the impulses. We want to know when the
system has one solution, which part of it determines the impulses, and what
to do when two joints impose the same equation.

One Newton iteration reduces to a linear system for the impulses alone:

(chapter15-eq-schur)=
$$
\big( J_{k+1}\, Z^{-1} J_k^\top \big)\, \Delta\lambda
 = - \phi(q_{k+1}) - J_{k+1} Z^{-1} r, \qquad
e = Z^{-1} \big( r + J_k^\top \Delta\lambda \big) .
$$

Here $q_{k+1}$ and $\lambda_k$ are the current iterates, $r$ is the residual
of the momentum balance, $J_k = J(q_k)$, and $Z$ is minus the derivative of
$r$ with respect to the new configuration, close to $M / h$. The
iteration then updates $q_{k+1} \leftarrow q_{k+1} \exp(e)$ and
$\lambda_k \leftarrow \lambda_k + \Delta\lambda$. Below, we derive the
system, state when it is solvable, and add a compliance for the cases in
which it is not. Readers who know Schur complements and constraint
regularization can skip to Section 5.

Linearizing the first two lines of the step gives a system with a block of
zeros:

(chapter15-eq-saddle)=
$$
\begin{gathered}
\begin{bmatrix} Z & -J_k^\top \\ J_{k+1} & 0 \end{bmatrix}
\begin{bmatrix} e \\ \Delta\lambda \end{bmatrix}
= \begin{bmatrix} r \\ -\phi(q_{k+1}) \end{bmatrix}, \\[4pt]
r = p_k + J_k^\top \lambda_k + D_1 L_d(q_k, q_{k+1}) + f_d^-(q_k, q_{k+1}) .
\end{gathered}
$$

The matrix $Z$ is minus the derivative of $D_1 L_d + f_d^-$ along
$q_{k+1} \exp(e)$. Solving the first row for $e$ and substituting the result
into the second gives [](#chapter15-eq-schur). The matrix
$J_{k+1} Z^{-1} J_k^\top$ is the Schur complement of $Z$. A factor graph
solver performs the same elimination when it removes the poses and keeps the
multipliers.

Up to a factor $h$, the matrix of the impulses is the **Delassus operator**:

(chapter15-eq-delassus)=
$$
W = J M^{-1} J^\top .
$$

It maps impulses at the constraints to the change of velocity that they cause
along the constraints. For one equation, $1 / W$ is the mass that the
constraint has to move. For the rod, $W = 1 / m$. The same matrix appeared on
the left of [](#chapter15-eq-acceleration), and it returns in Part IV, where
it couples the contacts of a grasp.

The impulses are unique exactly when the rows of $J$ are independent. The
matrix $W$ is symmetric, and
$\lambda \cdot W \lambda = (J^\top \lambda) \cdot M^{-1} (J^\top \lambda)$ is
positive unless $J^\top \lambda = 0$. When the rows of $J$ are dependent, some
nonzero $\lambda$ produces no impulse at all, and adding it to a solution
gives another solution.

A door on two hinges has dependent constraints. A ball joint at each hinge
gives six equations, but the door can still turn, so $J$ has rank 5. The
distance between the two hinges is the same on the rigid door and on the rigid
frame, and both joints fix it. In the notebook, the smallest eigenvalue of $W$
is zero to 15 digits. The motion of the door is unique. How the two hinges
share its weight is not, because equal and opposite forces along the line
between them cancel on the door.

A small **compliance** makes the impulses unique:

(chapter15-eq-compliance)=
$$
\phi(q_{k+1}) + \Gamma \lambda_k = 0, \qquad
\Gamma = \frac{1}{h\, k} .
$$

The joint may now open by $\Gamma \lambda_k$, as a real joint does under
load. In force units, the equation reads $\lambda_k / h = -k\, \phi(q_{k+1})$,
the law of a spring of stiffness $k$. The compliance replaces the block of
zeros in [](#chapter15-eq-saddle), and the matrix of the impulses becomes
$J_{k+1} Z^{-1} J_k^\top + \Gamma$, which is invertible for every joint. For a
door of 20 kg, 0.8 m wide, with hinges 1.6 m apart and $k = 10^8$ N/m, each
hinge carries half of the weight, 98.1 N. The upper hinge pulls the door
toward the frame with 49.05 N, and the lower one pushes it away with the same
force. Several joints have one stiffness each, and $\Gamma$ is then a
diagonal matrix.

The linear system of an iteration now has one solution for every mechanism.
Solving it is the main cost of a step, and [Chapter 17](chapter17.md) exploits
its zeros. Whether the step deserves the effort depends on how well it
keeps momentum and energy, which Section 5 examines.

## 5. Momentum, energy and velocity under constraints

A constraint that holds at every step is only one of the properties that a
simulation needs. In Parts I and II, a variational step conserved the momentum
exactly and kept the energy error bounded. We want to know which of these
properties survive the impulses.

An impulse conserves every momentum whose symmetry leaves the constraint
unchanged:

(chapter15-eq-noether)=
$$
\phi\big( \exp(s\, \zeta)\, q \big) = \phi(q)
\quad \Longrightarrow \quad
J(q)\, \xi(q) = 0
\quad \Longrightarrow \quad
J(q)^\top \lambda \cdot \xi(q) = 0 .
$$

Here $\zeta$ is a fixed motion of the world, as in [](#chapter10-eq-noether),
and $\xi(q) = \mathrm{Ad}_{q^{-1}} \zeta$ is the displacement that it causes
in the body frame. Below, we apply the statement to joints between bodies,
compare the energy with its exact value, and explain why the velocity of the
step needs a correction before it is reported. Readers who need only the
algorithm can skip to the summary.

Joints between bodies do not change the total momentum. A closed joint stays
closed when the whole mechanism is translated or rotated, so $\phi$ stays zero
and the impulses drop out of the balance of the total momentum. By the
discrete Noether theorem of Chapter 3, the total linear and angular momentum
are constant. In the notebook, masses of 1 kg and 3 kg fly through empty
space, joined by a rod of 1 m that pulls with 4.2 N. Over 1,000 steps, the
total momentum changes by less than $10^{-11}$, which is the rounding error of
the arithmetic. A joint to the world changes the momentum, as the pivot of a
pendulum does.

The energy error stays bounded because the step is variational on the
constraint set. By [](#chapter15-eq-restricted), the step is a discrete
Euler-Lagrange map on $\mathcal{N}$, and such a map is symplectic
[\[2\]](#ch14-marsden2001), [\[3\]](#ch14-leyendecker2008). For the pendulum
on its rod, the largest energy error over 1,000 s is $5.4 \times 10^{-3}$ J at
$h = 0.02$ s and $1.4 \times 10^{-3}$ J at $h = 0.01$ s. The first half of the
run reaches the same maximum as the whole run. The factor of four between the
two steps, which the position error at 1 s repeats, shows order two.

A configuration on the constraint also restricts the velocity:

(chapter15-eq-hidden)=
$$
\frac{d}{dt}\, \phi(q(t)) = J(q)\, v = 0 .
$$

The momentum $p_{k+1}$ of the step violates this equation by a small amount,
because the impulse at $q_{k+1}$ is not known until the next step. The mass of
the pendulum then appears to move slightly outward along its rod.

A projection adds the missing impulse when the velocity is needed:

(chapter15-eq-projection)=
$$
\bar{p}_k = p_k + J(q_k)^\top \mu_k, \qquad
J(q_k)\, M^{-1} \bar{p}_k = 0 .
$$

The second equation is a linear system with the matrix $W$ for the $m$
numbers $\mu_k$. Without compliance, the projection does not change the
trajectory. The next step contains $p_k$ only in the sum
$p_k + J_k^\top \lambda_k$, so replacing $p_k$ by $\bar{p}_k$ changes
$\lambda_k$ to $\lambda_k - \mu_k$ and leaves every configuration as it was.

The projected momentum serves as output, for a sensor model or an energy test.
The simulation itself carries on with $p_k$. If it carried on with
$\bar{p}_k$, the impulse $\lambda_k - \mu_k$ would no longer measure the load.
For the pendulum, the largest value of $-\lambda_k / h$ would drop from 18.8 N
to 9.4 N. A joint with compliance would yield to the smaller impulse only and
behave like a spring of twice the stiffness.

A step now imposes joints exactly, on any configuration group and for any
discrete Lagrangian. [Chapter 15](chapter15.md) chooses the ingredients.

## 6. Summary

Three things carry forward from this chapter.

- An ideal constraint $\phi(q) = 0$ contributes the force $J(q)^\top \lambda$
  to the Lagrange-d'Alembert principle [](#chapter15-eq-principle). The
  geometry gives the directions $J^\top$, and the motion determines the
  multipliers $\lambda$.
- The constrained step [](#chapter15-eq-step) solves for $q_{k+1}$ and the
  impulses $\lambda_k$ together, with $\phi(q_{k+1}) = 0$ as one of its
  equations. It equals the discrete Euler-Lagrange step restricted to the
  constraint set, so it conserves the total momentum and bounds the energy
  error.
- The impulses solve a linear system with the matrix
  $J_{k+1} Z^{-1} J_k^\top + \Gamma \approx h\, W + \Gamma$. The compliance
  $\Gamma = 1 / (h k)$ makes them unique when joints are redundant.

**Where this leads.** In [Chapter 15](chapter15.md), choices of $L_d$, $\phi$
and $\Gamma$ produce the SHAKE and RATTLE methods, the joints of a robot and
soft constraints. In [Chapter 16](chapter16.md), we parametrize the constraint
set, which removes the multipliers. In [Chapter 17](chapter17.md), the step
becomes code whose cost grows linearly with the number of bodies in a chain.
In Part IV, a contact replaces the equation $\phi = 0$ by the inequality
$\phi \geq 0$, and its impulses may push but not pull.

(chapter15-references)=
## 7. References

(ch14-baumgarte1972)=
\[1\] J. Baumgarte,
[Stabilization of constraints and integrals of motion in dynamical
systems](https://doi.org/10.1016/0045-7825(72)90018-7), *Computer Methods in
Applied Mechanics and Engineering*, 1(1):1-16, 1972. The feedback terms for
constraints on the acceleration.

(ch14-marsden2001)=
\[2\] J. E. Marsden and M. West,
[Discrete mechanics and variational
integrators](https://doi.org/10.1017/S096249290100006X), *Acta Numerica*,
10:357-514, 2001. Part 3 derives the constrained discrete Euler-Lagrange
equations and proves that the constrained map is symplectic.

(ch14-leyendecker2008)=
\[3\] S. Leyendecker, J. E. Marsden, and M. Ortiz,
[Variational integrators for constrained dynamical
systems](https://doi.org/10.1002/zamm.200700173), *ZAMM*, 88(9):677-708, 2008.
Constrained variational integrators for multibody systems, and their reduction
by a discrete null space.

---

Previous: [Chapter 13: A tumbling block and a body with thrust](chapter13.md).
Next: [Chapter 15: Constraint methods and joints as special cases](chapter15.md).
