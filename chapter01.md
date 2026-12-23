---
numbering:
  enumerator: 1.%s
---
# Chapter 1: Hamilton's principle and the Lagrange-d'Alembert principle

:::{div}
:class: in-progress
**This book is a work in progress.** It is still being written and revised: its content is incomplete and may contain errors.
:::

A physics simulator uses laws of motion to advance connected bodies, yet
Newton's second law is too mathematically and computationally expensive
for this task. Applying $F = ma$ directly to constrained mechanisms
introduces unknown joint forces and cumbersome coordinate-dependent
accelerations. Eighteenth- and nineteenth-century physicists encountered
the same obstacles when analyzing linkages, pendulums and planetary
motion, long before computers existed. In response, d'Alembert, Lagrange
and Hamilton developed general scalar principles and
coordinate-independent formulations to eliminate unknown constraint
forces and handle any mechanism uniformly.

In this chapter, we derive Lagrangian mechanics, Hamilton's principle
and the Lagrange-d'Alembert principle to resolve Newton's problems,
setting up the foundation for our simulator. Starting from Newton's law,
virtual work and Lagrange's equations eliminate ideal constraint forces and produce one
equation per independent coordinate from scalar energies alone. Turning
those differential equations directly into a time step still suffers
from the energy drift shown in [Chapter 0](chapter00.md). Hamilton's
principle and the Lagrange-d'Alembert principle avoid this trap by
characterizing motion across nearby paths, yielding the momentum and
energy balances we discretize in [Chapter 2](chapter02.md). We assume
Newton's second law, multivariable calculus including Jacobians, and
integration by parts. Readers familiar with Lagrangian mechanics,
variational principles and Noether's theorem can proceed to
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

### Eliminating constraint forces by virtual work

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
forces. Unknown contact and Coulomb friction forces are kept as explicit
unknowns and solved alongside the motion using friction-cone laws in
Part IV.

### Switching to independent coordinates through potential energy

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
equals the total virtual work of all conservative forces, giving
$\sum_i F_i^{\mathrm{c}} \cdot \delta x_i = -\delta V$.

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

In this section, we derive a constraint-free law of motion in
independent coordinates $q$, built from one scalar **Lagrangian**
$L = T - V$:

(chapter01-eq-lagrange)=
$$
L(q, \dot{q}) = T(q, \dot{q}) - V(q), \qquad
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
 - \frac{\partial L}{\partial q^j} = f_j, \qquad j = 1, \dots, n .
$$

Here $T(q, \dot{q})$ is the system's kinetic energy, $V(q)$ is its
potential energy, and $f_j$ is the generalized non-conservative force
along coordinate $q^j$, such as a net motor minus damping torque at a
robot joint. Unlike Newton's Cartesian equations, **Lagrange's
equations** [](#chapter01-eq-lagrange) require neither unknown
constraint forces nor particle-by-particle acceleration projections: for
the pendulum of Section 1, $T = \tfrac{1}{2} m \ell^2 \dot{\theta}^2$
and $V = -m g \ell \cos\theta$ give
$L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$, and
[](#chapter01-eq-lagrange) with $f = 0$ immediately returns
[](#chapter01-eq-pendulum-theta) without ever writing $\tau$ or
computing $(\ddot{x}, \ddot{y})$. For a robot arm with kinetic energy
$T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$ defined by a symmetric
mass matrix $M(q)$, expanding the left-hand side of
[](#chapter01-eq-lagrange) gives the manipulator equation
$M(q)\, \ddot{q} + C(q, \dot{q})\, \dot{q} + \nabla V(q) = f$, as
derived in Section 4 of [Chapter 3](chapter03.md). Below, we first
derive [](#chapter01-eq-lagrange) in three steps—removing ideal
constraint forces during motion, rewriting Cartesian accelerations via
kinetic energy, and splitting applied forces into conservative and
non-conservative parts—then test what happens when a computer integrates
[](#chapter01-eq-lagrange) directly. Readers who already know how
d'Alembert's principle yields [](#chapter01-eq-lagrange) can skip to
the next subsection on computer integration.

### Deriving Lagrange's equations from d'Alembert's principle

We eliminate ideal constraint forces during motion by moving
$m_i \ddot{x}_i$ to the force side of Newton's law and applying virtual
work:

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
constraint force and leaves **d'Alembert's principle**
[](#chapter01-eq-dalembert). With constraints, $F_i - m_i \ddot{x}_i$ is
**NOT** zero individually because it equals $-N_i$; only its projection
onto allowed displacements vanishes.

Equation [](#chapter01-eq-dalembert) eliminates ideal constraint forces
yet still contains Cartesian terms $\delta x_i$, $m_i \ddot{x}_i$ and
$F_i$, which we remove in three steps:

- To remove Cartesian displacements $\delta x_i$, the chain rule converts
  [](#chapter01-eq-dalembert) into one equation per independent
  coordinate:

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

- To remove Cartesian accelerations $m_i \ddot{x}_i$, we rewrite their
  projection through the coordinate-independent **kinetic energy** $T$:

  (chapter01-eq-identity)=
  $$
  \sum_i m_i \ddot{x}_i \cdot \frac{\partial x_i}{\partial q^j}
   = \frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
   - \frac{\partial T}{\partial q^j},
  \qquad T(q, \dot{q}) = \sum_i \tfrac{1}{2} m_i \lVert \dot{x}_i \rVert^2 .
  $$

  The proof is in the dropdown.
  Here $\dot{x}_i = \sum_k \frac{\partial x_i}{\partial q^k}\, \dot{q}^k$
  expresses $T$ as a scalar function of $(q, \dot{q})$ that does not
  depend on Cartesian axes. Instead of computing centrifugal and Coriolis
  terms coordinate by coordinate, we write $T$ once and differentiate it.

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

- To remove Cartesian applied forces $F_i$, we split them into
  conservative forces from $V$ and **non-conservative** forces
  $F_i^{\mathrm{nc}}$:

  (chapter01-eq-split)=
  $$
  F_i = -\frac{\partial V}{\partial x_i} + F_i^{\mathrm{nc}}
  \quad \Longrightarrow \quad
  \sum_i F_i \cdot \frac{\partial x_i}{\partial q^j}
   = -\frac{\partial V}{\partial q^j} + f_j,
  \qquad f_j = \sum_i F_i^{\mathrm{nc}} \cdot \frac{\partial x_i}{\partial q^j} .
  $$

  By the chain rule, the conservative forces contribute
  $-\frac{\partial V}{\partial q^j}$ once $V$ is written in terms of $q$,
  just as in Section 2. Non-conservative forces have no potential energy:
  a motor torque is chosen by a controller, and friction or damping
  dissipates work depending on the path taken. Their projection $f_j$ is
  the **generalized force** along coordinate $q^j$, giving the work of the
  non-conservative forces per unit change of $q^j$ (for a joint angle, the
  net motor minus friction torque at that joint).

Substituting [](#chapter01-eq-identity) and [](#chapter01-eq-split) into
the coordinate form of d'Alembert's principle and setting $L = T - V$
delivers [](#chapter01-eq-lagrange):

$$
\frac{d}{dt} \frac{\partial T}{\partial \dot{q}^j}
 - \frac{\partial T}{\partial q^j}
 = -\frac{\partial V}{\partial q^j} + f_j
\quad \Longrightarrow \quad
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}^j}
 - \frac{\partial L}{\partial q^j} = f_j,
\qquad j = 1, \dots, n .
$$

Moving $-\frac{\partial V}{\partial q^j}$ to the left-hand side combines
$\frac{\partial T}{\partial q^j} - \frac{\partial V}{\partial q^j}$ into
$\frac{\partial (T - V)}{\partial q^j} = \frac{\partial L}{\partial q^j}$,
which is where the minus sign in $L = T - V$ comes from. Because $V(q)$
does not depend on $\dot{q}$, differentiating $L$ with respect to
$\dot{q}^j$ leaves $\frac{\partial T}{\partial \dot{q}^j}$ unchanged.
Together, ideal virtual work and the coordinate-independent scalars $T$
and $V$ eliminate both continuous obstacles of Section 1.

### Lagrange's equations on a computer

Lagrange's equations [](#chapter01-eq-lagrange) solve both continuous
obstacles of Section 1, yet discretizing them directly in finite time
steps fails to preserve energy. Even for the frictionless pendulum
[](#chapter01-eq-pendulum-theta) with $f = 0$, a simulator must advance
the state across discrete time steps $h$ by approximating time
derivatives. Comparing two first-order schemes that differ by a single
variable index exposes why the differential equation alone cannot guide
discretization.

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

Because both Euler methods approximate [](#chapter01-eq-lagrange) to the
same order, the differential equation cannot tell us which
discretization respects conservation laws. Semi-implicit Euler became
standard in physics engines such as MuJoCo [\[3\]](#ch01-mujoco) largely
through experience, yet trial and error breaks down for higher-order
schemes, rotations, joints and contact. To derive energy-respecting
integrators systematically instead of guessing, a simulator needs a
principle stated over an entire trajectory rather than at a single
instant, which Section 4 introduces.

## 4. Hamilton's principle

Section 3 showed that Lagrange's equations hold at one instant and cannot
tell a stable discretization from an unstable one. To build integrators
that preserve energy without trial and error, a simulator needs a scalar
principle stated over an entire trajectory between times $t_0$ and $t_1$.
Drawing on Fermat's stationary-time principle in optics, Hamilton
published such a trajectory-level principle in 1834 for systems with
conservative forces only [\[1\]](#ch01-lanczos1970).

To capture an entire trajectory in one scalar, we define the **action**
$S[q]$ as the time integral of the Lagrangian:

(chapter01-eq-action)=
$$
S[q] = \int_{t_0}^{t_1} L\big(q(t), \dot{q}(t)\big)\, dt .
$$

The brackets in $S[q]$ emphasize that $S$ takes an entire path $q(t)$ on
$[t_0, t_1]$ as input and returns one number with units of energy times
time. Unlike energy or momentum, the action evaluates a whole trajectory
instead of a state at one instant.

Under **Hamilton's principle**, the true conservative motion makes the
action stationary among paths with fixed endpoints:

(chapter01-eq-hamilton)=
$$
\delta S = 0
\qquad \text{for every variation } \delta q(t)
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
$$

A **variation** $\delta q(t)$ is a small smooth change of the path that
vanishes at both ends, and $\delta S$ is the resulting first-order change
in $S[q]$. Just as a ball rests at a stationary point $\delta V = 0$ of
potential energy, a conservative system moves along a stationary path
$\delta S = 0$ of the action. A stationary path is **NOT** necessarily a
minimum; the traditional phrase "principle of least action" holds only
for sufficiently short intervals. Below, we first prove that
[](#chapter01-eq-hamilton) matches d'Alembert's principle and confirm its
flatness numerically, then discretize [](#chapter01-eq-action) to derive
semi-implicit Euler directly. Readers who already know why
[](#chapter01-eq-hamilton) matches d'Alembert's principle can skip to the
next subsection on building an integrator.

### Equivalence with d'Alembert's principle

To verify that [](#chapter01-eq-hamilton) recovers the conservative
motion of Section 3, we express $\delta S$ as the time integral of
d'Alembert's expression:

(chapter01-eq-delta-s)=
$$
\delta S
 = \int_{t_0}^{t_1} \sum_i \big( m_i \dot{x}_i \cdot \delta \dot{x}_i
   - \nabla_i V \cdot \delta x_i \big)\, dt
 = \int_{t_0}^{t_1} \sum_i \big( F_i^{\mathrm{c}} - m_i \ddot{x}_i \big)
   \cdot \delta x_i\, dt .
$$

Expanding $S[x + \delta x] = \int_{t_0}^{t_1} \big(\sum_i \tfrac{1}{2} m_i
\lVert \dot{x}_i + \delta \dot{x}_i \rVert^2 - V(x + \delta x)\big)\, dt$
to first order in the allowed variation $\delta x_i$ gives the first
integral. Integrating the kinetic term by parts yields $m_i \dot{x}_i \cdot
\delta \dot{x}_i = \frac{d}{dt}(m_i \dot{x}_i \cdot \delta x_i) - m_i
\ddot{x}_i \cdot \delta x_i$. The boundary term $[\sum_i m_i \dot{x}_i
\cdot \delta x_i]_{t_0}^{t_1}$ vanishes because $\delta x_i(t_0) = \delta
x_i(t_1) = 0$, and substituting $F_i^{\mathrm{c}} = -\nabla_i V$ gives the
second integral.

Because the integrand of [](#chapter01-eq-delta-s) is d'Alembert's
expression, Hamilton's principle matches Newton's law with ideal
constraints at every instant. If $\sum_i (F_i^{\mathrm{c}} - m_i
\ddot{x}_i) \cdot \delta x_i = 0$ at every time for every allowed
$\delta x_i$, then $\delta S = 0$. Conversely, if that sum were nonzero
for some allowed displacement at some time, concentrating the variation
around that instant would make $\delta S$ nonzero. Hamilton's principle
requires only that the projection onto allowed displacements vanish,
leaving $F_i^{\mathrm{c}} - m_i \ddot{x}_i = -N_i$ free to balance the
ideal constraint forces.

Computing the action of varied pendulum trajectories confirms this
first-order flatness directly ([](#fig-stationary-action)). For the
pendulum released from 1 radian over $[0, 1]$ seconds, adding a bump
$\varepsilon \sin(\pi t)$ to the true trajectory changes the action from
9.959 by 0.003 at $\varepsilon = 0.1$ and by 0.00003 at $\varepsilon =
0.01$. Shrinking $\varepsilon$ by ten shrinks the change in action by a
hundred, showing that the linear term $\delta S$ vanishes; the companion
notebook asserts these numbers.

:::{figure} figures/StationaryAction.svg
:label: fig-stationary-action
:alt: Left: the true motion of a pendulum over one second as a solid curve, with four dashed varied paths that share its two ends. Right: the action of each path plotted against the size of the variation, a curve whose lowest point, at zero, is flat.

Varying the pendulum path between fixed endpoints changes the action only
at second order, so the curve of $S$ against perturbation size $\varepsilon$
is flat at the true trajectory.
:::

### From the action to an integrator

We now derive the semi-implicit Euler update
[](#chapter01-eq-semi-implicit-euler) directly from
[](#chapter01-eq-hamilton) without guessing from the ODE. Instead of
replacing derivatives in Lagrange's equations by finite differences, a
variational integrator replaces the action integral
[](#chapter01-eq-action) by a finite sum $S_d$ over discrete
configurations and sets every interior partial derivative to zero.

Approximating the pendulum's action integral over discrete time steps $h$
gives the discrete action sum $S_d$:

(chapter01-eq-discrete-action)=
$$
S \approx S_d = \sum_{k=0}^{N-1} h \left[ \tfrac{1}{2} m \ell^2
 \left( \frac{\theta_{k+1} - \theta_k}{h} \right)^2
 + m g \ell \cos\theta_k \right] .
$$

A sequence of angles $\theta_0, \dots, \theta_N$ replaces the continuous
path, and each term evaluates $h L$ with the angle at the start of the step
and the velocity replaced by $\omega_{k+1} = (\theta_{k+1} - \theta_k) /
h$.

Making [](#chapter01-eq-discrete-action) stationary with respect to every
interior angle $\theta_k$ delivers the semi-implicit Euler update:

(chapter01-eq-discrete-stationary)=
$$
\frac{\partial S_d}{\partial \theta_k}
 = m \ell^2 \big( \omega_k - \omega_{k+1} \big) - h\, m g \ell \sin\theta_k
 = 0, \qquad k = 1, \dots, N - 1 .
$$

Each interior angle $\theta_k$ appears in two consecutive terms of
[](#chapter01-eq-discrete-action), while the endpoints $\theta_0$ and
$\theta_N$ stay fixed. Solving [](#chapter01-eq-discrete-stationary) for
$\omega_{k+1}$ gives $\omega_{k+1} = \omega_k - h\, (g/\ell) \sin\theta_k$,
and the definition of $\omega_{k+1}$ gives $\theta_{k+1} = \theta_k + h\,
\omega_{k+1}$. That pair is precisely the semi-implicit Euler method
[](#chapter01-eq-semi-implicit-euler). Discretizing the action thus derives
the stable update order directly instead of guessing it from the ODE. In
[Chapter 2](chapter02.md), the same construction applies to any Lagrangian
and proves why the energy error stays bounded, and in
[Chapter 4](chapter04.md), other quadrature rules yield other classical
integrators.

Hamilton's principle solves the discretization problem for conservative
systems, yet leaves out non-conservative forces such as motor torques,
damping and friction. Because those forces have no potential energy, they
cannot sit inside $L = T - V$, so Section 5 restores them alongside
$\delta S$.

## 5. The Lagrange-d'Alembert principle

Section 4 derived an energy-respecting integrator from Hamilton's
principle, yet left out non-conservative forces such as motor torques and
damping. Because non-conservative forces have no potential energy $V$,
they cannot enter the Lagrangian $L = T - V$. A robotics simulator
therefore needs a variational principle that handles both conservative
and non-conservative forces in arbitrary coordinates $q$.

We restore non-conservative forces through the **Lagrange-d'Alembert
principle**, adding the virtual work of generalized forces $f$ to
$\delta S$:

(chapter01-eq-principle)=
$$
\delta S[q] + \int_{t_0}^{t_1} f\big(q(t), \dot{q}(t), t\big)
 \cdot \delta q(t)\, dt = 0
\qquad \text{for every variation } \delta q
\text{ with } \delta q(t_0) = \delta q(t_1) = 0 .
$$

Conservative forces enter through $L(q, \dot{q})$ inside $S[q]$, whereas
non-conservative forces enter through the virtual-work integral
$f \cdot \delta q$; when $f = 0$, [](#chapter01-eq-principle) reduces to
Hamilton's principle [](#chapter01-eq-hamilton). Marsden and Ratiu
[\[4\]](#ch01-marsden1999) state the same principle on general
configuration manifolds. Below, we deliver three results: we derive
[](#chapter01-eq-principle) from d'Alembert's principle, vary $S[q]$ in
coordinates $q$ to obtain both the boundary term for Section 6 and the
forced Euler-Lagrange equations, and verify that those equations keep
their form under any coordinate change. Readers who already know how
[](#chapter01-eq-principle) yields the forced Euler-Lagrange equations
can skip to Section 6.

Carrying non-conservative forces through the time integral of
d'Alembert's principle [](#chapter01-eq-dalembert) yields
[](#chapter01-eq-principle) directly. Splitting the applied force in
[](#chapter01-eq-dalembert) as $F_i = F_i^{\mathrm{c}} +
F_i^{\mathrm{nc}}$ turns the conservative and inertial terms into
$\delta S$ as in [](#chapter01-eq-delta-s), while the non-conservative
term stays as an integral of virtual work: $\delta S + \int_{t_0}^{t_1}
\sum_i F_i^{\mathrm{nc}} \cdot \delta x_i\, dt = 0$. Writing
$\delta x_i = \sum_j \frac{\partial x_i}{\partial q^j}\, \delta q^j$
converts $\sum_i F_i^{\mathrm{nc}} \cdot \delta x_i$ into $f \cdot \delta
q$, where $f = (f_1, \dots, f_n)$ is the generalized force vector of
[](#chapter01-eq-split).

To extract equations of motion in coordinates $q$ and expose the endpoint
term needed in Section 6, we vary $S[q]$ directly:

(chapter01-eq-variation)=
$$
\delta S[q]
 = \int_{t_0}^{t_1} \left( \frac{\partial L}{\partial q}
 - \frac{d}{dt} \frac{\partial L}{\partial \dot{q}} \right)
 \cdot \delta q\, dt
 + \left[ \frac{\partial L}{\partial \dot{q}} \cdot \delta q \right]_{t_0}^{t_1} .
$$

Varying $q(t)$ to $q(t) + \delta q(t)$ shifts the velocity to $\dot{q}(t) +
\delta \dot{q}(t)$, so the chain rule gives $\delta L = \frac{\partial
L}{\partial q} \cdot \delta q + \frac{\partial L}{\partial \dot{q}} \cdot
\delta \dot{q}$. Applying the product rule $\frac{\partial L}{\partial
\dot{q}} \cdot \delta \dot{q} = \frac{d}{dt}\big(\frac{\partial L}{\partial
\dot{q}} \cdot \delta q\big) - \frac{d}{dt}\frac{\partial L}{\partial
\dot{q}} \cdot \delta q$ and integrating from $t_0$ to $t_1$ yields
[](#chapter01-eq-variation). This identity holds for any smooth variation
$\delta q(t)$, even when its endpoints move, which is the key to deriving
momentum and Noether's theorem in Section 6.

Fixing the endpoints drops the boundary term in
[](#chapter01-eq-variation) and turns [](#chapter01-eq-principle) into
the forced **Euler-Lagrange equations**:

(chapter01-eq-el)=
$$
\frac{d}{dt} \frac{\partial L}{\partial \dot{q}}
 - \frac{\partial L}{\partial q} = f .
$$

With $\delta q(t_0) = \delta q(t_1) = 0$, substituting
[](#chapter01-eq-variation) into [](#chapter01-eq-principle) leaves
$\int_{t_0}^{t_1} \big(\frac{\partial L}{\partial q} -
\frac{d}{dt}\frac{\partial L}{\partial \dot{q}} + f\big) \cdot \delta q\,
dt = 0$ for every smooth $\delta q$ vanishing at the ends. Because $\delta
q(t)$ can be chosen arbitrarily at every interior instant, the bracket must
vanish identically, giving [](#chapter01-eq-el). These are Lagrange's
equations [](#chapter01-eq-lagrange) in vector notation; the double name
honors Euler, who derived the same stationarity condition for general
integrals $\int L\, dt$, and the word forced marks the right-hand side $f$.

Because action and virtual work are coordinate-independent scalars,
[](#chapter01-eq-el) keeps the same form under any smooth change of
coordinates. Let $q = \varphi(r)$ be any smooth change of coordinates and
let $D\varphi(r)$ denote its Jacobian matrix at $r$, so velocities and
variations transform as $\dot{q} = D\varphi(r)\, \dot{r}$ and $\delta q =
D\varphi(r)\, \delta r$. Defining the transformed Lagrangian
$\tilde{L}(r, \dot{r}) = L\big(\varphi(r), D\varphi(r)\, \dot{r}\big)$
and force $\tilde{f} = D\varphi(r)^\top f$ preserves both the action and
the virtual work $\tilde{f} \cdot \delta r = f \cdot D\varphi(r)\, \delta
r = f \cdot \delta q$. Hence [](#chapter01-eq-principle) holds in $r$ if
and only if it holds in $q$, and $r(t)$ satisfies [](#chapter01-eq-el)
with $\tilde{L}$ and $\tilde{f}$ [\[5\]](#ch01-goldstein2002). A
simulator can therefore accept any Lagrangian without knowing what its
coordinates represent.

Equation [](#chapter01-eq-principle) establishes the forced variational
principle for Part I, yet we still must derive momentum and energy
conservation from it. In [Chapter 2](chapter02.md), replacing the action
integral by a sum and the virtual-work integral by a discrete force
pairing turns [](#chapter01-eq-principle) into the discrete variational
principle. First, Section 6 uses the boundary term of
[](#chapter01-eq-variation) to derive momentum and energy balance by
steps that the discrete action can repeat.

## 6. Conservation of momentum and energy

Section 5 derived the forced Euler-Lagrange equations by fixing the
endpoints of [](#chapter01-eq-variation), leaving its boundary term
unused. Explicit Euler violated energy conservation by injecting energy
into a free pendulum, and a floating robot that drifts or spins in empty
space violates momentum conservation. To see how variational integrators
prevent both errors in arbitrary coordinates, we must derive both
conservation laws directly from [](#chapter01-eq-variation) and its
boundary term.

A physical simulator must respect two conservation laws, both of which
follow from [](#chapter01-eq-variation) and its boundary term:

| Quantity | Changes by | Conserved when |
|---|---|---|
| Momentum along a symmetry | work of non-conservative forces along that symmetry | the Lagrangian is invariant and those forces do zero work |
| Mechanical energy | power of non-conservative forces | the Lagrangian has no explicit time dependence and $f = 0$ |

Below, we deliver these two laws in three steps: we identify conjugate
momentum as an endpoint derivative of the action, use that boundary term
to prove Noether's momentum balance for any symmetry of $L$, and derive
the energy balance for any time-independent Lagrangian. Readers who
already know conjugate momentum, Noether's theorem and energy balance in
Lagrangian mechanics can skip to Section 7.

### Conjugate momentum and endpoint derivatives

Allowing endpoints to move turns the boundary term of
[](#chapter01-eq-variation) into a velocity-free momentum definition that
[Chapter 2](chapter02.md) reuses. A discrete simulator stores only
configurations $q_k$ and no continuous velocities $\dot{q}_k$, so it
cannot evaluate $m\dot{x}$ directly. Next, we identify
$\frac{\partial L}{\partial \dot{q}}$ as the conjugate momentum $p$ and
show that it equals the endpoint derivatives $\partial S / \partial q_1$
and $-\partial S / \partial q_0$ of the action.

Along a conservative solution, the interior integral of
[](#chapter01-eq-variation) vanishes and leaves only the boundary term:

(chapter01-eq-boundary)=
$$
\delta S = \left[ \frac{\partial L}{\partial \dot{q}}
 \cdot \delta q \right]_{t_0}^{t_1} .
$$

With $f = 0$, the Euler-Lagrange equations [](#chapter01-eq-el) make the
integrand of [](#chapter01-eq-variation) identically zero. What remains is
the boundary pairing of $\frac{\partial L}{\partial \dot{q}}$ with
$\delta q$ at $t_0$ and $t_1$.

The derivative $\frac{\partial L}{\partial \dot{q}}$ appearing in that
boundary term defines the **conjugate momentum** $p$:

(chapter01-eq-momentum)=
$$
p = \frac{\partial L}{\partial \dot{q}}(q, \dot{q}) .
$$

In Cartesian coordinates with $L = \tfrac{1}{2} m \lVert \dot{x} \rVert^2 -
V(x)$, this formula gives the linear momentum $p = m \dot{x}$. For the
pendulum, $L = \tfrac{1}{2} m \ell^2 \dot{\theta}^2 + m g \ell \cos\theta$
gives the angular momentum $p = m \ell^2 \dot{\theta}$ about the pivot. For
a robot arm with $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$, it gives
$p = M(q)\, \dot{q}$.

Viewed as a function of endpoint configurations, the action of a
conservative solution has partial derivatives equal to the endpoint
momenta:

(chapter01-eq-endpoints)=
$$
\frac{\partial S}{\partial q_1} = p(t_1), \qquad
\frac{\partial S}{\partial q_0} = -p(t_0) .
$$

For a sufficiently short time interval $[t_0, t_1]$, a unique conservative
solution connects $q_0 = q(t_0)$ to $q_1 = q(t_1)$, so evaluating $S[q]$ on
that solution defines a function $S(q_0, q_1)$. Perturbing the endpoints by
$\delta q_0$ and $\delta q_1$ shifts the trajectory to a neighbouring
solution, and [](#chapter01-eq-boundary) becomes $\delta S = p(t_1) \cdot
\delta q_1 - p(t_0) \cdot \delta q_0$, whose coefficients are
[](#chapter01-eq-endpoints). For a free particle of mass $m$ moving at
constant velocity $v = (x_1 - x_0)/(t_1 - t_0)$, the action is $S(x_0, x_1)
= \tfrac{1}{2} m (x_1 - x_0)^2 / (t_1 - t_0)$, and differentiating gives
$\partial S/\partial x_1 = m v$ and $\partial S/\partial x_0 = -m v$.
Because a discrete path stores only configurations $q_k$ and no velocities,
the discrete theory in [Chapter 2](chapter02.md) defines discrete momentum
by taking the exact same endpoint derivatives of the discrete Lagrangian
$L_d(q_k, q_{k+1})$.

Rewriting [](#chapter01-eq-el) in terms of conjugate momentum separates
physical forces from coordinate curvature:

(chapter01-eq-pdot)=
$$
\dot{p} = \frac{\partial L}{\partial q} + f
 = -\frac{\partial V}{\partial q} + \frac{\partial T}{\partial q} + f .
$$

In Cartesian coordinates, $T$ depends only on velocity, so $\frac{\partial
T}{\partial q} = 0$ and [](#chapter01-eq-pdot) reduces to $\dot{p} =
-\nabla V + f$. In curved coordinates, the coordinate basis vectors turn as
the body moves, producing the extra term $\frac{\partial T}{\partial q}$;
in polar coordinates, $T = \tfrac{1}{2} m (\dot{r}^2 + r^2 \dot{\theta}^2)$
yields the radial centrifugal term $\frac{\partial T}{\partial r} = m r
\dot{\theta}^2$. Although individual components of $p$ depend on the
coordinates, the pairing $p \cdot \delta q$ is coordinate-invariant: under
$q = \varphi(r)$, the chain rule gives $\tilde{p} = \frac{\partial
\tilde{L}}{\partial \dot{r}} = D\varphi(r)^\top p$, so $\tilde{p} \cdot
\delta r = p \cdot D\varphi(r)\, \delta r = p \cdot \delta q$.

### Momentum balance and Noether's theorem

The preceding subsection defined conjugate momentum $p$, yet individual
components $p_j$ are not conserved when forces couple coordinates or
coordinates curve. To identify which momentum combinations stay conserved
in arbitrary coordinates—and how non-conservative forces change them—we
turn to Noether's theorem, which links every continuous symmetry of
$L$ to a momentum balance through the boundary term of
[](#chapter01-eq-variation).

A **symmetry** is a smooth family of maps $\Phi_s$ with infinitesimal
**generator** $\xi(q)$ that leaves the Lagrangian $L$ unchanged:

(chapter01-eq-symmetry)=
$$
L\big(\Phi_s(q), D\Phi_s(q)\, \dot{q}\big) = L(q, \dot{q})
\qquad \text{for all } s \in \mathbb{R} .
$$

Here $s$ parametrizes the transformation with $\Phi_0(q) = q$,
$D\Phi_s(q)\, \dot{q}$ is the transformed velocity, and the generator
$\xi(q) = \left.\frac{d}{ds} \Phi_s(q)\right|_{s=0}$ records the
infinitesimal displacement of each coordinate per unit of $s$. The
simplest symmetry is a coordinate $q^j$ absent from $L$
($\frac{\partial L}{\partial q^j} = 0$), where $\Phi_s$ shifts
$q^j \mapsto q^j + s$ and $\xi$ is the $j$-th unit vector; for a thrown
ball with $L = \tfrac{1}{2} m (\dot{x}^2 + \dot{z}^2) - m g z$,
horizontal translation is a symmetry and vertical translation is not.
Symmetries can also move several coordinates together. Two bodies on ice
interacting through a potential $V(x_1 - x_2)$ that depends only on their
separation have $L = \tfrac{1}{2} m_1 \dot{x}_1^2 + \tfrac{1}{2} m_2
\dot{x}_2^2 - V(x_1 - x_2)$, which is invariant under the joint shift
$\Phi_s(x_1, x_2) = (x_1 + s, x_2 + s)$ with generator $\xi = (1, 1)$
([](#fig-momentum-exchange)). Similarly, a particle in the plane under a
central potential $V(x^2 + y^2)$ is invariant under rotations about the
origin, whose generator is $\xi(x, y) = (-y, x)$.

:::{figure} figures/MomentumExchange.svg
:label: fig-momentum-exchange
:alt: Three drawings of a body of 60 kilograms and a body of 20 kilograms on ice. Before, both are at rest. During the push, equal and opposite forces act on them. After, the heavy body moves left at 1 metre per second and the light body moves right at 3 metres per second, so their momenta are equal and opposite.

When two isolated bodies interact through a potential depending only on
their relative position, translation symmetry keeps their total momentum
$p_1 + p_2$ constant.
:::

Varying a solution along the symmetry generator $\xi(q)$ delivers the
integral form of **Noether's theorem** from the boundary term of
[](#chapter01-eq-variation):

(chapter01-eq-noether-int)=
$$
p(t_1) \cdot \xi\big(q(t_1)\big) - p(t_0) \cdot \xi\big(q(t_0)\big)
 = \int_{t_0}^{t_1} f \cdot \xi(q)\, dt .
$$

Because [](#chapter01-eq-symmetry) keeps $L$ constant along the family of
paths $\Phi_s(q(t))$, the action $S[\Phi_s(q)]$ does not depend on $s$, so
its first-order change $\delta S$ is zero for $\delta q(t) = \xi(q(t))$.
Substituting $\frac{\partial L}{\partial q} - \dot{p} = -f$ from
[](#chapter01-eq-el) into [](#chapter01-eq-variation) therefore gives $0 =
-\int_{t_0}^{t_1} f \cdot \xi(q)\, dt + [p \cdot \xi(q)]_{t_0}^{t_1}$,
which rearranges immediately into [](#chapter01-eq-noether-int). The
endpoints of $\delta q = \xi(q)$ do **NOT** vanish; that nonzero boundary
term is what produces the momentum balance.

Differentiating [](#chapter01-eq-noether-int) with respect to the end
time $t_1$ yields the instantaneous momentum balance:

(chapter01-eq-noether)=
$$
\frac{d}{dt} \big( p \cdot \xi(q) \big) = f \cdot \xi(q) .
$$

The scalar $p \cdot \xi(q)$ is the momentum along the symmetry: $p_1 + p_2$
for the two bodies on ice, $m (x \dot{y} - y \dot{x})$ for planar
rotations, and $p_j$ when $\partial L/\partial q^j = 0$. Whenever no
non-conservative force does work along the symmetry ($f \cdot \xi = 0$),
that momentum is conserved. A robot floating in space has a Lagrangian
invariant under all rigid translations and rotations, and its internal
joint motors do zero work on rigid motions of the whole robot, so both
linear and angular momentum stay constant. By contrast, a pendulum's
Lagrangian depends on $\theta$ through $\cos\theta$, so it has no
rotational symmetry and does not conserve angular momentum. In
[Chapter 2](chapter02.md), repeating this boundary-term derivation on a
discrete action proves the exact discrete counterpart of
[](#chapter01-eq-noether-int) at any time step $h$.

### Energy balance

Noether's theorem derived momentum balance from spatial symmetries, yet a
simulator also needs an energy balance valid for any time-independent
Lagrangian $L(q, \dot{q})$. For a natural system $L = T - V$ whose
kinetic energy $T = \tfrac{1}{2}\, \dot{q}^\top M(q)\, \dot{q}$ is
quadratic in $\dot{q}$, the conjugate momentum is $p = M(q)\, \dot{q}$,
so $p \cdot \dot{q} = \dot{q}^\top M(q)\, \dot{q} = 2 T$ and
$p \cdot \dot{q} - L = 2T - (T - V) = T + V$. Using
$E = p \cdot \dot{q} - L$, we extend energy balance to any
time-independent Lagrangian in arbitrary coordinates and show that $E$
changes only by the power of non-conservative forces.

Along any solution of [](#chapter01-eq-el), the mechanical energy $E$
changes solely by the power of non-conservative forces:

(chapter01-eq-energy)=
$$
E = p \cdot \dot{q} - L, \qquad \frac{dE}{dt} = f \cdot \dot{q} .
$$

Differentiating $E$ in time gives $\frac{dE}{dt} = \dot{p} \cdot \dot{q} +
p \cdot \ddot{q} - \frac{\partial L}{\partial q} \cdot \dot{q} -
\frac{\partial L}{\partial \dot{q}} \cdot \ddot{q}$. The second and fourth
terms cancel by [](#chapter01-eq-momentum), and substituting $\dot{p} -
\frac{\partial L}{\partial q} = f$ from [](#chapter01-eq-el) leaves
$f \cdot \dot{q}$. When $f = 0$, conservative forces only transfer energy
between $T$ and $V$ and total energy stays constant; motors add energy when
$f \cdot \dot{q} > 0$, while friction and damping remove it when $f \cdot
\dot{q} < 0$. A proof in the dropdown derives [](#chapter01-eq-energy)
directly from time-shift symmetry of the action.

:::{dropdown} Energy balance from time-shift symmetry of the action
When $L(q, \dot{q})$ does not depend explicitly on $t$, shifting a
trajectory $q(t)$ forward in time by a small constant $\varepsilon$ shifts
both the path and the integration interval:

$$
\int_{t_0}^{t_1} L\big(q(t + \varepsilon), \dot{q}(t + \varepsilon)\big)\, dt
 = \int_{t_0 + \varepsilon}^{t_1 + \varepsilon}
   L\big(q(u), \dot{q}(u)\big)\, du .
$$

Differentiating the right-hand side at $\varepsilon = 0$ gives
$[L]_{t_0}^{t_1}$. Differentiating the left-hand side uses the variation
$\delta q = \dot{q}$ in [](#chapter01-eq-variation), which along a solution
of [](#chapter01-eq-el) equals $-\int_{t_0}^{t_1} f \cdot \dot{q}\, dt +
[p \cdot \dot{q}]_{t_0}^{t_1}$. Equating the two derivatives yields

$$
\big[ p \cdot \dot{q} - L \big]_{t_0}^{t_1}
 = \int_{t_0}^{t_1} f \cdot \dot{q}\, dt ,
$$

and differentiating with respect to $t_1$ recovers
[](#chapter01-eq-energy).
:::

## 7. Summary

Three things carry forward from this chapter.

- The Lagrange-d'Alembert principle [](#chapter01-eq-principle) defines the
  motion from a Lagrangian $L = T - V$ and a non-conservative generalized
  force $f$ in any coordinates, and is equivalent to the forced
  Euler-Lagrange equations [](#chapter01-eq-el).
- Along a conservative solution, the conjugate momentum $p =
  \frac{\partial L}{\partial \dot{q}}$ ([](#chapter01-eq-momentum)) equals
  the derivative of the action with respect to its endpoints
  ([](#chapter01-eq-endpoints)).
- A symmetry of $L$ with generator $\xi$ yields Noether's momentum balance
  $\frac{d}{dt}(p \cdot \xi) = f \cdot \xi$ ([](#chapter01-eq-noether)),
  and time-independence yields the energy balance $\frac{dE}{dt} = f \cdot
  \dot{q}$ ([](#chapter01-eq-energy)).

**Where this leads.** In [Chapter 2](chapter02.md), replacing the action
integral by a sum produces the discrete counterpart of every result in this
chapter. In [Chapter 3](chapter03.md), taking the small-step limit $h \to
0$ recovers Newton's second law, the manipulator equation and the
elimination of ideal constraint forces from the discrete equations, and in
[Chapter 4](chapter04.md), quadrature rules for $L_d$ produce classical
symplectic integrators.

(chapter01-references)=
## 8. References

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

(ch01-marsden1999)=
\[4\] J. E. Marsden and T. S. Ratiu,
[*Introduction to Mechanics and Symmetry*](https://doi.org/10.1007/978-0-387-21792-5),
2nd ed., Springer, 1999. Variational principles, momentum and symmetry on
configuration manifolds.

(ch01-goldstein2002)=
\[5\] H. Goldstein, C. Poole, and J. Safko, *Classical Mechanics*, 3rd ed.,
Addison-Wesley, 2002. Derivation of the Euler-Lagrange equations and their
invariance under changes of coordinates.

---

Previous: [Chapter 0: The discrete variational principle](chapter00.md).
Next: [Chapter 2: The discrete variational principle](chapter02.md).
