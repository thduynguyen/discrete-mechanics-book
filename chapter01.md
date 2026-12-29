---
numbering:
  enumerator: 1.%s
---
# Chapter 1: Newton's second law and Lagrange's equations

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A physics simulator uses laws of motion to advance connected bodies, yet
Newton's second law is too mathematically and computationally expensive
for this task. Applying $F = ma$ directly to constrained mechanisms
introduces unknown joint forces and cumbersome coordinate-dependent
accelerations. Eighteenth-century physicists encountered the same
obstacles when analyzing linkages, pendulums and planetary motion, long
before computers existed. In response, d'Alembert and Lagrange developed
virtual work and coordinate-independent scalar energies to eliminate
unknown constraint forces and handle any mechanism uniformly.

In this chapter, we derive Lagrange's equations, the modern robotics
standard that resolves Newton's problems yet can corrupt predicted
states during discrete-time integration. Starting from $F = ma$, virtual
work and potential energy eliminate ideal constraint forces in statics,
and d'Alembert's principle with kinetic energy extends that elimination
to motion in arbitrary independent coordinates. Testing two Euler
schemes on a frictionless pendulum then shows how discretizing
Lagrange's equations directly can break energy conservation and distort
positions and velocities—the problem that [Chapter 2](chapter02.md)
addresses through variational principles. We assume Newton's second law
and multivariable calculus including Jacobians. Readers familiar with
virtual work and Lagrange's equations can proceed to
[Chapter 2](chapter02.md).

## 1. Newton's second law and its two problems

Using Newton's law to simulate connected bodies creates two problems
that complicate the mathematics and increase computational cost: unknown
constraint forces and Cartesian accelerations. In Cartesian coordinates,
enforcing joints introduces extra algebraic equations and unknown forces
that a simulator must solve at every step. Switching to independent
coordinates removes those equations, yet Newton's law still requires
Cartesian accelerations whose chain-rule derivatives grow rapidly with
every added link. We want a general method that
produces compact equations of motion directly in independent coordinates
without solving for constraint forces. Below, we examine both problems
on a simple pendulum before turning to analytical mechanics.

The first problem is that Cartesian coordinates exceed a constrained
system's degrees of freedom, requiring extra constraint equations and
unknown forces. A system's **degrees of freedom** are the minimum number
of coordinates needed to specify every allowed configuration. Because
Cartesian coordinates are not minimal for connected bodies, Newton's law
$F = ma$ has more unknowns than independent motions and cannot determine
the trajectory alone. Each geometric **constraint** restricting where
bodies can move adds an algebraic equation alongside an unknown
**constraint force** that enforces it.

For example, a pendulum moves along a one-dimensional arc, yet Cartesian
coordinates need two positions, a constraint and an unknown tension
([](#fig-pendulum-forces)):

(chapter01-eq-pendulum-newton)=
$$
m \ddot{x} = -\tau\, \frac{x}{\ell}, \qquad
m \ddot{y} = -\tau\, \frac{y}{\ell} - m g, \qquad
x^2 + y^2 = \ell^2 .
$$

Here a rod of length $\ell$ connects the bob of mass $m$ at $(x,y)$ to
the origin, imposing the constraint $x^2 + y^2 = \ell^2$. With $y$
pointing up, gravity supplies the known **applied force**
$F = (0, -mg)$, whereas the rod supplies the unknown constraint force
$N = -\tau(x,y)/\ell$ with tension $\tau$. Newton's law
$m(\ddot{x}, \ddot{y}) = F + N$ gives two equations for three unknowns
$(x,y,\tau)$, and the constraint supplies the third. Differentiating
$x^2 + y^2 = \ell^2$ twice in time gives
$\tau = m\, (\dot{x}^2 + \dot{y}^2 - g y) / \ell$ after substitution
from Newton's law. For a multi-link robot, every hinge adds more unknown
constraint forces and coupled algebraic equations to solve at each step;
Part III develops that approach when constraint forces are kept as
unknowns.

:::{figure} figures/PendulumForces.svg
:label: fig-pendulum-forces
:alt: A mass hangs on a rod from a pivot. A blue arrow marked gravity, known, points straight down from the mass. A red arrow marked tension, unknown, points from the mass along the rod toward the pivot. A dashed circle marks the positions that the rod allows.

Gravity is known in advance, whereas the rod tension $\tau$ is an unknown
constraint force determined together with the motion.
:::

The second problem is that switching to independent generalized
coordinates removes geometric constraints, yet Newton's law loses its
simple Cartesian form. Coordinates that vary freely, with one coordinate
per degree of freedom, are **independent generalized coordinates**,
parametrizing only allowed configurations. However, Newton's law still
relates force to each body's Cartesian acceleration rather than to
coordinate accelerations. Differentiating Cartesian positions twice with
the chain rule produces coupled centrifugal and Coriolis terms that must
be derived again whenever the mechanism changes.

For example, for the pendulum, a single angle $\theta$ completely
describes the system and removes the rod-length constraint, yet the law
of motion is **NOT** $F = m\ddot{\theta}$ anymore
([](#fig-pendulum-coordinates)):

(chapter01-eq-pendulum-theta)=
$$
m \ell^2\, \ddot{\theta} = -m g \ell \sin\theta .
$$

Measured from the downward vertical, every angle $\theta$ puts the bob
exactly one rod length from the pivot. Obtaining
[](#chapter01-eq-pendulum-theta) from [](#chapter01-eq-pendulum-newton)
requires differentiating $(x, y) = (\ell\sin\theta, -\ell\cos\theta)$
twice with the chain rule and projecting along the circular arc to
cancel both the tension $\tau$ and the velocity-squared terms; the
derivation is in the dropdown.

:::{dropdown} Derivation of the pendulum equation in angle coordinates
Writing the Cartesian coordinates in terms of $\theta$ and
differentiating twice with the chain rule gives

(chapter01-eq-pendulum-acceleration)=
$$
\begin{aligned}
x &= \ell \sin\theta, &
y &= -\ell \cos\theta, \\
\ddot{x} &= \ell \cos\theta\, \ddot{\theta} - \ell \sin\theta\, \dot{\theta}^2, &
\ddot{y} &= \ell \sin\theta\, \ddot{\theta} + \ell \cos\theta\, \dot{\theta}^2 .
\end{aligned}
$$

Even when $\ddot{\theta} = 0$, a moving bob accelerates toward the pivot
because its velocity changes direction, producing the $\dot{\theta}^2$
terms. Substituting [](#chapter01-eq-pendulum-acceleration) into
[](#chapter01-eq-pendulum-newton) gives
$m \ell\, (\cos\theta\, \ddot{\theta} - \sin\theta\, \dot{\theta}^2) = -\tau \sin\theta$
and
$m \ell\, (\sin\theta\, \ddot{\theta} + \cos\theta\, \dot{\theta}^2) = \tau \cos\theta - m g$.
Multiplying the first equation by $\cos\theta$, the second by
$\sin\theta$, and adding cancels $\tau$ and $\dot{\theta}^2$, leaving
$m \ell\, \ddot{\theta} = -m g \sin\theta$; multiplying by $\ell$ yields
[](#chapter01-eq-pendulum-theta). The tension drops out for a geometric
reason: the rod pulls perpendicular to the circle of allowed motion, so
dotting Newton's law with the tangent vector $(\cos\theta, \sin\theta)$
eliminates it.
:::

:::{figure} figures/PendulumCoordinates.svg
:label: fig-pendulum-coordinates
:alt: Two drawings of the same pendulum. Left: the position of the mass as Cartesian coordinates x and y, with the note that x squared plus y squared must equal the rod length squared. Right: the position as one angle theta from the downward vertical, with the note that every angle is an allowed position.

Cartesian coordinates $(x, y)$ require a constraint equation, whereas the
angle $\theta$ parametrizes every allowed position directly.
:::

A simulator needs one law of motion independent of coordinate changes so
the same code works for whatever representation the user chooses, yet
Newton's law cannot achieve that. Switching to a different coordinate
representation or adding another link forces us to derive a new set of
equations from scratch. For the pendulum, we found the tangent
projection by inspecting the circle the bob traces, whereas a multi-link
robot arm requires re-deriving both the projections and the coupled
centrifugal and Coriolis terms whenever the mechanism changes.

Eighteenth- and nineteenth-century analytical mechanics solves both
problems systematically without solving for constraint forces
[\[1\]](#ch01-lanczos1970). D'Alembert extended the principle of virtual
work from equilibrium to motion to eliminate ideal constraint forces.
Lagrange used it to derive equations that retain their form in any
independent generalized coordinates. Euler, Lagrange and Hamilton went
further by characterizing a whole path among nearby paths. For a
simulator, that path-based view lets us replace a continuous trajectory
by a sequence of configurations and derive the time step from the same
principle.

## 2. Equilibrium and virtual work

Starting at equilibrium lets us eliminate unknown constraint forces and
rewrite the force balance in independent coordinates before tackling
Cartesian accelerations. In **statics**, the study of equilibrium, every
acceleration vanishes, leaving $F_i + N_i = 0$ for each particle $i$,
where $F_i$ is the net applied force and $N_i$ is the net constraint
force on particle $i$. Isolating the force side of Newton's law first
gives us tools we carry directly into dynamics in Section 3.

Our goal in this section is an equilibrium law for systems at rest in
independent coordinates that contains no constraint forces:

(chapter01-eq-statics)=
$$
\frac{\partial V}{\partial q^j} = 0, \qquad j = 1, \dots, n .
$$

Here $q = (q^1, \dots, q^n) \in \mathbb{R}^n$ is the system's
**configuration** in independent generalized coordinates, such as the
joint angles of a robot arm, and $V(q)$ is its total potential energy.
Superscripts index components of $q$ so subscripts stay free for
particle indices $i$ and time steps $k$. Unlike Newton's Cartesian
equations, [](#chapter01-eq-statics) requires neither unknown constraint
forces nor particle-by-particle force projections: for the pendulum,
$V(\theta) = -mg\ell\cos\theta$ immediately gives
$mg\ell\sin\theta = 0$. Below, we obtain [](#chapter01-eq-statics) in
two steps—first removing constraint forces by virtual work, then
encoding gravity and springs in $V(q)$. Readers who already know how
virtual work and potential energy lead to [](#chapter01-eq-statics) can
skip to Section 3.

### 2.1 Eliminating constraint forces by virtual work

We can remove constraint forces from the equations by noting that their
projections along allowed directions of motion sum to zero. For a
pendulum, the rod pulls perpendicular to the circular arc, so projecting
onto the tangent cancels the tension. Because a system at rest does not
actually move, we need a way to test those allowed directions without
advancing time.

To formalize that projection at rest, we define a hypothetical **virtual
displacement** $\delta x$ and a force's **virtual work**
$F \cdot \delta x$. Holding time fixed, we imagine a small allowed
change in configuration; the resulting first-order change in a
particle's position is $\delta x$. The scalar $F \cdot \delta x$
measures the force's projection along the allowed direction
independently of our choice of coordinates. For the pendulum, the same
allowed displacement changes the angle by $\delta\theta$ and the height
by $\delta y = \ell\sin\theta\,\delta\theta$, so gravity does the same
virtual work $-mg\,\delta y = -mg\ell\sin\theta\,\delta\theta$ in either
description.

We call a constraint **ideal** when its constraint forces do zero total
virtual work, $\sum_i N_i \cdot \delta x_i = 0$, for every allowed
virtual displacement. Frictionless hinges, rigid rods and smooth
surfaces are ideal. A smooth surface pushes perpendicular to every
tangent displacement, so its virtual work is zero. A rigid rod exerts
equal and opposite axial forces on its two ends, which share the same
displacement component along the rod, so their virtual work cancels. By
contrast, rough surfaces with sliding friction and rusty hinges are
non-ideal, because their tangential friction forces oppose allowed
motion and do nonzero virtual work.

For ideal constraints, Johann Bernoulli's **principle of virtual work**
removes every constraint force from the equilibrium condition
[\[1\]](#ch01-lanczos1970):

(chapter01-eq-virtual-work)=
$$
\sum_i F_i \cdot \delta x_i = 0
\qquad \text{for every allowed displacement of the system.}
$$

Taking the dot product of the static force balance $F_i + N_i = 0$ with
each particle's virtual displacement $\delta x_i$ and summing over all
particles gives
$\sum_i F_i \cdot \delta x_i + \sum_i N_i \cdot \delta x_i = 0$. Because
ideal constraints satisfy $\sum_i N_i \cdot \delta x_i = 0$, the
constraint sum drops out and leaves [](#chapter01-eq-virtual-work),
achieving our first goal for systems at rest with ideal constraints. For
a ball in a smooth bowl, the normal push is perpendicular to every
tangent displacement, leaving only gravity to test. On the slope, a
downhill displacement gives positive virtual work and rules out
equilibrium; at the bottom, gravity does zero virtual work in every
tangent direction ([](#fig-ball-in-bowl)).

:::{figure} figures/BallInBowl.svg
:label: fig-ball-in-bowl
:alt: Two drawings of a ball in a bowl. Each shows gravity pointing down in blue, the push of the bowl at a right angle to the surface in red, and an allowed displacement along the surface in green. On the slope, gravity has a component along the displacement. At the bottom, gravity is at a right angle to it.

The push of a smooth bowl is perpendicular to every allowed displacement
$\delta x$, so the ball rests where gravity does no virtual work either.
:::

Non-ideal constraint forces such as sliding friction do nonzero virtual
work and must be retained rather than eliminated. Friction is essential
for grasping, walking and resting on a slope, yet its tangential force
opposes allowed sliding ($\sum_i N_i \cdot \delta x_i \neq 0$) and its
bound depends on the unknown normal force. Eliminating such forces by
virtual work would lose the physics of sticking and slipping. Instead,
known dissipative forces such as viscous joint damping remain among the
applied forces $F_i$, which Sections 3 and 5 handle through generalized
non-conservative forces. Unknown contact and Coulomb friction forces are kept as explicit
unknowns and solved alongside the motion using friction-cone laws in
Part IV.

### 2.2 Switching to independent coordinates through potential energy

Equation [](#chapter01-eq-virtual-work) removes ideal constraint forces,
yet still uses Cartesian forces $F_i$ and displacements $\delta x_i$,
which we remove here using coordinate-independent potential energy $V$
via $\sum_i F_i^{\mathrm{c}} \cdot \delta x_i = -\delta V$, where
$F_i^{\mathrm{c}}$ are conservative forces. **Conservative** forces are
applied forces whose work depends only on the initial and final
configurations, such as gravity and springs. Whereas the vectors
$F_i^{\mathrm{c}}$ and $\delta x_i$ depend on our choice of coordinates,
the scalar **potential energy** $V$ depends only on the system's
configuration. Choosing a fixed reference configuration, $V(x)$ is the
work a conservative force does in moving from $x$ to that reference,
such as $V(z) = mgz$ above a floor. Moving from $x_0$ to $x_1$ therefore
does work $V(x_0) - V(x_1)$, because going from $x_0$ to the reference
via $x_1$ must match going directly. For an infinitesimal virtual
displacement $\delta x_i$, this decrease in total potential energy
equals the total virtual work of all conservative forces:

(chapter01-eq-potential-work)=
$$
\sum_i F_i^{\mathrm{c}} \cdot \delta x_i = -\delta V .
$$

Writing $-\delta V$ in independent coordinates $q$ turns
[](#chapter01-eq-virtual-work) directly into the equilibrium law
[](#chapter01-eq-statics):

$$
0 = \sum_i F_i^{\mathrm{c}} \cdot \delta x_i
  = -\delta V
  = -\sum_{j=1}^{n} \frac{\partial V}{\partial q^j}\, \delta q^j
  \implies \frac{\partial V}{\partial q^j} = 0, \quad j = 1, \dots, n .
$$

The first equality is the principle of virtual work
[](#chapter01-eq-virtual-work) when all applied forces are conservative.
The second substitutes $\sum_i F_i^{\mathrm{c}} \cdot \delta x_i = -\delta V$,
giving the **stationary point** condition $\delta V = 0$. The third
expands $\delta V$ by the chain rule in the independent coordinates
$q = (q^1, \dots, q^n)$. The implication holds because each variation
$\delta q^j$ can be chosen freely while holding the others zero, forcing
every coefficient $\partial V / \partial q^j$ to vanish and establishing
[](#chapter01-eq-statics) without constraint forces or Cartesian
displacements. Both the hanging and upright pendulum satisfy
$dV/d\theta = mg\ell\sin\theta = 0$, because stationarity requires a
zero derivative and does **NOT** require a minimum.

To recover the Cartesian force that a potential energy represents, we
take its negative gradient:

(chapter01-eq-potential)=
$$
F^{\mathrm{c}} = -\nabla V(x), \qquad
\nabla V = \left( \frac{\partial V}{\partial x^1},
 \frac{\partial V}{\partial x^2}, \frac{\partial V}{\partial x^3} \right) .
$$

The **gradient** $\nabla V$ collects the partial derivatives of $V$ with
respect to the Cartesian position components $(x^1, x^2, x^3)$. For an
unconstrained particle, the chain rule gives
$\delta V = \nabla V \cdot \delta x = -F^{\mathrm{c}} \cdot \delta x$
for every Cartesian displacement $\delta x$, so the two vectors agree
component by component. Conservative forces therefore point toward lower
potential energy: gravity $V(z) = mgz$ gives $-dV/dz = -mg$, and a
spring $V(x) = \tfrac{1}{2}kx^2$ gives $-kx$.

Extending [](#chapter01-eq-statics) to motion requires expressing
Cartesian accelerations in independent coordinates. For moving
particles, Newton's law replaces zero with $m_i\ddot{x}_i$. In Section
3, kinetic energy plays the same role for acceleration that potential
energy played here for conservative forces.

## 3. Lagrange's equations

Section 2 eliminated ideal constraint forces and Cartesian coordinates at
rest, yet moving systems reintroduce Cartesian accelerations
$m_i \ddot{x}_i$ and non-conservative forces. When particles accelerate,
Newton's law $F_i + N_i = m_i \ddot{x}_i$ no longer reduces to
$F_i + N_i = 0$, and transforming $\ddot{x}_i$ into independent
coordinates $q$ generates centrifugal and Coriolis terms like the
pendulum acceleration in Section 1. Moreover, real robots also
experience applied forces that have no potential energy, including joint
torques from motors and viscous damping.

The goal of this section is **Lagrange's equations** (derived in Sections 3.1
and 3.2 below), a law of motion without constraint forces in independent
coordinates $q$, built from one scalar, the **Lagrangian** $L = T - V$:

(chapter01-eq-lagrange)=
$$
L(q, \dot{q}) = T(q, \dot{q}) - V(q), \qquad
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
 - \frac{\partial L}{\partial q^j} = f_j, \qquad j = 1, \dots, n .
$$

Besides the potential energy $V(q)$ of Section 2, the Lagrangian contains the
**kinetic energy** $T$, summed over all particles:

(chapter01-eq-kinetic-energy)=
$$
T(q, \dot{q}) \triangleq \sum_i \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2 .
$$

The function $x_i(q)$ gives the Cartesian position of particle $i$ in the
independent coordinates, so its velocity
$\dot{x}_i = \sum_k \frac{\partial x_i}{\partial q^k}\, \dot{q}^k$ depends
only on $q$ and $\dot{q}$.

The right-hand side $f_j$ is the **generalized non-conservative force** along
coordinate $q^j$:

(chapter01-eq-generalized-force)=
$$
f_j \triangleq \sum_i F_i^{\mathrm{nc}} \cdot \frac{\partial x_i}{\partial q^j} .
$$

The force $F_i^{\mathrm{nc}}$ is the **non-conservative** part of the applied
force on particle $i$, the part that has no potential energy: a controller
chooses a motor torque, and the work of friction or damping depends on the
path taken. Thus $f_j$ is the work of these forces per unit change of $q^j$.
For a joint angle, $f_j$ is the net motor minus damping torque at that
joint. The field calls the projection of any force onto $q^j$ a
**generalized force**. The conservative forces also have one,
$-\frac{\partial V}{\partial q^j}$, but it already enters through $V$ in $L$,
so $f_j$ must **NOT** include it.

We derive [](#chapter01-eq-lagrange) from Newton's law
$F_i + N_i = m_i \ddot{x}_i$ in four steps, each removing one Cartesian
quantity:

1. Remove the constraint forces $N_i$ by virtual work, which gives
   d'Alembert's principle (Section 3.1).
2. Remove the displacements $\delta x_i$ by the chain rule, which gives one
   equation per coordinate $q^j$ (Section 3.2).
3. Remove the accelerations $\ddot{x}_i$ by writing them through $T$
   (Section 3.2).
4. Remove the applied forces $F_i$ by writing them through $V$ and $f_j$
   (Section 3.2).

Combining the four steps yields [](#chapter01-eq-lagrange) at the end of
Section 3.2. Readers who already know this derivation can skip to Section 4.

### 3.1 Step 1: d'Alembert's principle

**D'Alembert's principle** eliminates ideal constraint forces during motion
by moving $m_i \ddot{x}_i$ to the force side of Newton's law and applying
virtual work:

(chapter01-eq-dalembert)=
$$
\sum_{i} \big( F_i - m_i \ddot{x}_i \big) \cdot \delta x_i = 0
\qquad \text{for every allowed displacement } \delta x_i .
$$

In 1743, d'Alembert extended virtual work from statics to dynamics by
writing Newton's law for each particle as
$F_i + N_i - m_i \ddot{x}_i = 0$, dotting with an allowed virtual
displacement $\delta x_i$, and summing over all particles $i$. For ideal
constraints, $\sum_i N_i \cdot \delta x_i = 0$, which removes every
constraint force and leaves [](#chapter01-eq-dalembert). With constraints,
$F_i - m_i \ddot{x}_i$ is **NOT** zero individually because it equals $-N_i$; only its projection
onto allowed displacements vanishes.

### 3.2 Steps 2 to 4: from d'Alembert's principle to Lagrange's equations

Equation [](#chapter01-eq-dalembert) contains no constraint forces, yet it
still contains the Cartesian quantities $\delta x_i$, $m_i \ddot{x}_i$ and
$F_i$. Steps 2 to 4 remove them in this order:

- Step 2 removes the displacements $\delta x_i$ by the chain rule, turning
  [](#chapter01-eq-dalembert) into one equation per coordinate $q^j$:

  (chapter01-eq-projected)=
  $$
  \sum_i \big( F_i - m_i \ddot{x}_i \big) \cdot \frac{\partial x_i}{\partial q^j} = 0,
  \qquad j = 1, \dots, n .
  $$

  Following Lagrange in 1788 [\[2\]](#ch01-lagrange1788), we express every
  allowed position $x_i(q)$ in the independent coordinates
  $q = (q^1, \dots, q^n)$, so every allowed displacement takes the form
  $\delta x_i = \sum_j \frac{\partial x_i}{\partial q^j}\, \delta q^j$
  with arbitrary variations $\delta q^j$. Substituting this expansion into
  [](#chapter01-eq-dalembert) and choosing one $\delta q^j$ nonzero at a
  time forces each coordinate's coefficient to vanish.

- Step 3 removes the accelerations $\ddot{x}_i$ from
  [](#chapter01-eq-projected) by writing their projection through the
  kinetic energy $T$:

  (chapter01-eq-identity)=
  $$
  \sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}
   = \frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
   - \frac{\partial T}{\partial q^j} .
  $$

  The proof is in the dropdown. The scalar $T(q, \dot{q})$ of
  [](#chapter01-eq-kinetic-energy) does not depend on Cartesian axes. Instead
  of computing centrifugal and Coriolis terms coordinate by coordinate, we
  write $T$ once and differentiate it.

  :::{dropdown} Proof of the kinetic-energy identity
  Because $\dot{x}_i = \sum_k \frac{\partial x_i}{\partial q^k}\, \dot{q}^k$
  is linear in $\dot{q}$, we have $\frac{\partial \dot{x}_i}{\partial
  \dot{q}^j} = \frac{\partial x_i}{\partial q^j}$. Exchanging time and
  coordinate derivatives gives $\frac{d}{dt} \frac{\partial x_i}{\partial
  q^j} = \frac{\partial \dot{x}_i}{\partial q^j}$. Differentiating $T$ with
  respect to $\dot{q}^j$ and $q^j$ yields

  $$
  \frac{\partial T}{\partial \dot{q}^j}
   = \sum_i m_i \dot{x}_i \cdot \frac{\partial x_i}{\partial q^j}, \qquad
  \frac{\partial T}{\partial q^j}
   = \sum_i m_i \dot{x}_i \cdot \frac{\partial \dot{x}_i}{\partial q^j} .
  $$

  Applying the product rule to the first expression gives

  $$
  \frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
   = \sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}
   + \sum_i m_i \dot{x}_i \cdot \frac{\partial \dot{x}_i}{\partial q^j} .
  $$

  Subtracting $\frac{\partial T}{\partial q^j}$ yields
  [](#chapter01-eq-identity).
  :::

- Step 4 removes the applied forces $F_i$ from [](#chapter01-eq-projected)
  by splitting them into conservative forces from $V$ and non-conservative
  forces $F_i^{\mathrm{nc}}$:

  (chapter01-eq-split)=
  $$
  F_i = -\frac{\partial V}{\partial x_i} + F_i^{\mathrm{nc}}
  \quad \Longrightarrow \quad
  \sum_i F_i \cdot \frac{\partial x_i}{\partial q^j}
   = -\frac{\partial V}{\partial q^j} + f_j .
  $$

  By the chain rule, the conservative forces contribute
  $-\frac{\partial V}{\partial q^j}$ once $V$ is written in terms of $q$,
  just as in Section 2. The non-conservative forces contribute
  $f_j$ by its definition [](#chapter01-eq-generalized-force).

Combining the steps by substituting [](#chapter01-eq-identity) and
[](#chapter01-eq-split) into [](#chapter01-eq-projected) yields Lagrange's
equations [](#chapter01-eq-lagrange):

$$
\begin{aligned}
&\frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 - \frac{\partial T}{\partial q^j}
 = -\frac{\partial V}{\partial q^j} + f_j \\
\Longrightarrow \quad
&\frac{d}{dt} \frac{\partial (T - V)}{\partial \dot{q}^j}
 - \frac{\partial (T - V)}{\partial q^j} = f_j \\
\Longrightarrow \quad
&\frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
 - \frac{\partial L}{\partial q^j} = f_j,
\qquad j = 1, \dots, n .
\end{aligned}
$$

The first line equates the results of Steps 3 and 4. The second line moves
$-\frac{\partial V}{\partial q^j}$ to the left-hand side, which is where the
minus sign in $L = T - V$ comes from. It also replaces
$\frac{\partial T}{\partial \dot{q}^j}$ by
$\frac{\partial (T - V)}{\partial \dot{q}^j}$, which changes nothing because
$V(q)$ does not depend on $\dot{q}$. The third line substitutes $L = T - V$
and completes the derivation of [](#chapter01-eq-lagrange). Together, ideal
virtual work and the coordinate-independent scalars $T$ and $V$ eliminate
both continuous obstacles of Section 1.

Stacking the $n$ component equations of [](#chapter01-eq-lagrange) into vectors
gives the compact form used in the rest of the book:

(chapter01-eq-lagrange-vec)=
$$
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
 - \frac{\partial L}{\partial q} = f .
$$

Here $q = (q^1, \dots, q^n)^\top$, $\dot{q} = (\dot{q}^1, \dots, \dot{q}^n)^\top$
and $f = (f_1, \dots, f_n)^\top$ are column vectors in $\mathbb{R}^n$, and
$\frac{\partial L}{\partial q} = (\frac{\partial L}{\partial q^1}, \dots,
\frac{\partial L}{\partial q^n})^\top$ and $\frac{\partial L}{\partial \dot{q}}
= (\frac{\partial L}{\partial \dot{q}^1}, \dots, \frac{\partial L}{\partial
\dot{q}^n})^\top$ are the gradient vectors of $L$. The field also calls
[](#chapter01-eq-lagrange-vec) the **forced Euler-Lagrange equations**,
honoring Euler, who derived the same stationarity condition for integrals
$\int L\, dt$, with "forced" marking the non-conservative right-hand side $f$.

Unlike Newton's Cartesian equations, Lagrange's equations require neither
unknown constraint forces nor particle-by-particle acceleration
projections. For the pendulum of Section 1,
$T = \tfrac{1}{2} m \ell^2 \dot{\theta}^2$ and $V = -m g \ell \cos\theta$ give
$L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$, and
[](#chapter01-eq-lagrange-vec) with $f = 0$ immediately returns
[](#chapter01-eq-pendulum-theta) without ever writing $\tau$ or
computing $(\ddot{x}, \ddot{y})$. For a robot arm with kinetic energy
$T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$ defined by a symmetric
mass matrix $M(q)$, expanding the left-hand side of
[](#chapter01-eq-lagrange-vec) gives the manipulator equation
$M(q)\, \ddot{q} + C(q, \dot{q})\, \dot{q} + \nabla V(q) = f$, as
derived in Section 4 of [Chapter 4](chapter04.md).

## 4. The computational problem of Lagrange's equations

Lagrange's equations [](#chapter01-eq-lagrange) are the industry standard
in robotics simulators, yet discretizing them directly can corrupt
predicted positions and velocities. A simulator's goal is to predict
accurate positions and velocities over time, not merely to track energy.
Because a computer cannot solve continuous differential equations
directly, engines such as MuJoCo [\[3\]](#ch01-mujoco) and Drake must
discretize [](#chapter01-eq-lagrange), approximating time derivatives
across finite steps of size $h$. Direct ODE discretization gives no
guarantee of preserving conservation laws: explicit schemes can inject
fake energy so positions overshoot and velocities blow up, whereas
implicit schemes can artificially damp motion away. Existing engines
manage these artifacts through small time steps and hand-picked schemes,
yet the differential equation alone offers no systematic rule for
choosing an accurate discretization. Below, we compare two first-order
schemes on the frictionless pendulum [](#chapter01-eq-pendulum-theta)
($f = 0$) that differ by a single variable index, showing why the
differential equation alone cannot guide discretization.

Evaluating both pendulum derivatives at the start of the time step $h$
gives the **explicit Euler method**:

(chapter01-eq-explicit-euler)=
$$
\theta_{k+1} = \theta_k + h\, \omega_k, \qquad
\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k .
$$

Here [](#chapter01-eq-pendulum-theta) is written as the first-order pair
$\dot{\theta} = \omega$ and $\dot{\omega} = -(g/\ell) \sin\theta$, and
$(\theta_k, \omega_k)$ approximates the state at discrete time $t_k = k h$.
Each update evaluates the right-hand side at the start of the step.

Updating the angle with the newly computed velocity instead of the old
one gives the **semi-implicit Euler method**:

(chapter01-eq-semi-implicit-euler)=
$$
\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k, \qquad
\theta_{k+1} = \theta_k + h\, \omega_{k+1} .
$$

Both methods cost the same arithmetic per step and have the same local
first-order truncation error.

Over 2,000 steps, explicit Euler pumps energy into the pendulum while
semi-implicit Euler keeps the swing bounded ([](#fig-two-euler-methods)).
Released from rest at 1 radian with $m = 1$, $\ell = 1$, $g = 9.81$, and
$h = 0.01$ seconds, a frictionless pendulum should return to 1 radian on
every cycle. Under explicit Euler, the energy rises at every step and the
swing grows to 2.22 radians by $t = 20$ seconds; under semi-implicit Euler,
the swing stays at 1.000 radian. The companion notebook
[chapter01_examples.ipynb](chapter01_examples.ipynb) runs both schemes and
asserts these values.

:::{figure} figures/TwoEulerMethods.svg
:label: fig-two-euler-methods
:alt: Two oscillating curves of the angle of a pendulum against time over 20 seconds. The curve of the explicit Euler method grows from a swing of 1 radian to more than 2 radians. The curve of the semi-implicit Euler method keeps a swing of 1 radian.

Starting from 1 radian with $h = 0.01$ seconds, explicit Euler injects
energy at every step whereas semi-implicit Euler keeps the amplitude
bounded.
:::

Because explicit and semi-implicit Euler approximate
[](#chapter01-eq-lagrange) to the same order, the differential equation
alone cannot tell which discretization respects energy and momentum.
Engines such as MuJoCo and Drake rely on hand-picked schemes like
semi-implicit Euler to keep simulations stable, yet trial and error
breaks down for higher-order schemes, rotations, joints and contact. To
derive structure-preserving integrators systematically,
[Chapter 2](chapter02.md) turns to Hamilton's variational principle.

## 5. Summary

This chapter moved from Newton's second law to Lagrange's equations and exposed
the discretization gap:

1. **The two obstacles of Newton's law.** Applying Newton's law to connected
   bodies introduces unknown constraint forces $N_i$ (beside applied forces
   $F_i$) in Cartesian coordinates and coupled accelerations in joint
   coordinates:

   $$
   m_i \ddot{x}_i = F_i + N_i .
   $$

2. **Principle of virtual work and static equilibrium.** At rest
   ($\ddot{x}_i = 0$), projecting $F_i + N_i = 0$ onto allowed displacements
   $\delta x_i$ drops ideal constraint forces
   ($\sum_i N_i \cdot \delta x_i = 0$, [](#chapter01-eq-virtual-work)). When
   all applied forces are conservative ($F_i = F_i^{\mathrm{c}}$), their
   virtual work equals $-\delta V$ ([](#chapter01-eq-potential-work)), giving
   static equilibrium [](#chapter01-eq-statics) in independent coordinates $q$:

   $$
   0 = \sum_i F_i^{\mathrm{c}} \cdot \delta x_i
     = -\delta V
     = -\sum_{j=1}^n \frac{\partial V}{\partial q^j}\, \delta q^j
   \quad \Longrightarrow \quad
   \frac{\partial V}{\partial q^j} = 0 .
   $$

3. **D'Alembert's principle.** During motion, rewriting Newton's law as
   $F_i + N_i - m_i \ddot{x}_i = 0$ and projecting onto allowed displacements
   $\delta x_i$ drops $N_i$ in the same way ([](#chapter01-eq-dalembert)):

   $$
   \sum_i \big( F_i - m_i \ddot{x}_i \big) \cdot \delta x_i = 0 .
   $$

4. **Lagrange's equations.** Expressing $\delta x_i$ in independent coordinates
   $q$ turns d'Alembert's principle into one balance per coordinate $q^j$.
   Kinetic energy $T(q, \dot{q})$ rewrites the acceleration side, while
   splitting $F_i = F_i^{\mathrm{c}} + F_i^{\mathrm{nc}}$ rewrites the force
   side through $V(q)$ and the generalized non-conservative forces $f_j$:

   $$
   \underbrace{\sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}}_{\displaystyle \frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j} - \frac{\partial T}{\partial q^j}}
    = \underbrace{\sum_i F_i \cdot \frac{\partial x_i}{\partial q^j}}_{\displaystyle -\frac{\partial V}{\partial q^j} + f_j},
   \qquad \text{where }
   f_j = \sum_i F_i^{\mathrm{nc}} \cdot \frac{\partial x_i}{\partial q^j} .
   $$

   Moving $-\frac{\partial V}{\partial q^j}$ to the left and defining
   $L = T - V$ yields Lagrange's equations in component
   ([](#chapter01-eq-lagrange)) and vector ([](#chapter01-eq-lagrange-vec))
   form:

   $$
   \frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
    - \frac{\partial L}{\partial q^j} = f_j
   \qquad \Longleftrightarrow \qquad
   \frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
    - \frac{\partial L}{\partial q} = f .
   $$

5. **The discretization problem.** Discretizing those equations directly fails
   to guarantee conservation: explicit Euler
   ([](#chapter01-eq-explicit-euler)) pumps energy into a pendulum while
   semi-implicit Euler ([](#chapter01-eq-semi-implicit-euler)) keeps it
   bounded, despite matching the same ODE to the same local order:

   $$
   \begin{aligned}
   \text{Explicit Euler:}\quad
   &\theta_{k+1} = \theta_k + h\, \omega_k, &
   &\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k, \\
   \text{Semi-implicit Euler:}\quad
   &\omega_{k+1} = \omega_k - h\, \frac{g}{\ell} \sin\theta_k, &
   &\theta_{k+1} = \theta_k + h\, \omega_{k+1} .
   \end{aligned}
   $$

**Where this leads.** In [Chapter 2](chapter02.md), Hamilton's principle
and the Lagrange-d'Alembert principle reformulate mechanics as a
variational principle whose boundary term yields momentum and energy
conservation. In [Chapter 3](chapter03.md), discretizing that principle
directly produces integrators that inherit discrete conservation laws
automatically.

(chapter01-references)=
## 6. References

(ch01-lanczos1970)=
\[1\] C. Lanczos, *The Variational Principles of Mechanics*, 4th ed.,
University of Toronto Press, 1970. The principles of virtual work,
d'Alembert, Lagrange and Hamilton, with their history.

(ch01-lagrange1788)=
\[2\] J. L. Lagrange, *Mécanique analytique*, Paris, 1788. English
translation of the second edition: *Analytical Mechanics*, A. Boissonnade
and V. N. Vagliente, Kluwer, 1997. Mechanics derived from the principle of
virtual velocities in arbitrary coordinates.

(ch01-mujoco)=
\[3\] MuJoCo documentation,
[Computation: numerical integration](https://mujoco.readthedocs.io/en/stable/computation/index.html),
Google DeepMind. The integrators of MuJoCo, among them the semi-implicit
Euler method.

---

Previous: [Chapter 0: The discrete variational principle](chapter00.md).
Next: [Chapter 2: Hamilton's principle and the Lagrange-d'Alembert principle](chapter02.md).
